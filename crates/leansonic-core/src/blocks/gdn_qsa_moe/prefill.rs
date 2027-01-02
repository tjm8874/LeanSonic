//! `Qwen4-35B-A3B` Batched Blackwell Tensor Core Prefill Suite (`#482`, `#505`).
use core::ffi::c_void;

use crate::cuda_ffi::{check_cu, CUdeviceptr};

use super::spilled::{Q4SpilledPrefillStager, Q4_PF_STAGE_MIN_FREE_BYTES};
use super::*;

#[path = "prefill_helpers.rs"]
pub(crate) mod prefill_helpers;
use prefill_helpers::pf_down_storage;
pub(crate) use prefill_helpers::pf_hc_bq_md_flags;

impl Qwen4GpuEngine {
    /// Batched Blackwell Tensor Core Prefill (`B <= 256` chunks) across all 40 layers.
    /// Amortizes dense weights by `B`, keeps GDN `ssm_state` 100% register-resident across `B`,
    /// and groups Official FP8 MoE experts across tokens. Returns greedy next token when
    /// `compute_last_logits == true`.
    pub fn forward_prefill(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<u32, String> {
        let out = self.forward_prefill_impl(tokens, compute_last_logits, None, false)?;
        Ok(out.into_iter().next().unwrap_or(0))
    }

    pub(crate) fn forward_prefill_impl(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
        ragged: Option<&RaggedWaveRuntime<'_>>,
        allow_tail_only_prefill: bool,
    ) -> Result<Vec<u32>, String> {
        let _nvtx_pf = crate::nvtx_range!("Qwen4::Prefill");
        self.ctx.bind_current()?;
        self.wait_pending_gdn_commit()?;
        if tokens.is_empty() {
            return Err("forward_prefill called with empty token slice".to_string());
        }
        if ragged.is_none() {
            if !crate::generated_low_ir::q4_prefill_ctx_fits_1336_ir(
                self.pos as u64,
                tokens.len() as u64,
                self.max_ctx as u64,
            ) {
                return Err(format!(
                    "ContextLimitReached: pos {} + {} > max_ctx {}",
                    self.pos,
                    tokens.len(),
                    self.max_ctx
                ));
            }
            if !allow_tail_only_prefill && tokens.len() <= 2 {
                let mut next = 0u32;
                for (i, &t) in tokens.iter().enumerate() {
                    next = self.forward_token(t, compute_last_logits && i + 1 == tokens.len())?;
                }
                return Ok(vec![next]);
            }
            self.ensure_canonical_ssm_parity()?;
            if self.bounded_kv.is_none() {
                self.ensure_active_slot_kv_rw(self.pos, self.pos + tokens.len())?;
            }
            self.observe_tok_slice(tokens);
        }

        let hc_bf16_env_allowed = self.hot_env.pf_hc_bf16;
        let is_flist_moe = matches!(self.layers[0].moe, MoeWeightsGpu::Flist { .. });
        let is_nvfp4_moe = matches!(self.layers[0].moe, MoeWeightsGpu::Nvfp4 { .. });
        let compact_16gb = compact_16gb_allowed(
            is_flist_moe,
            self.all_hc_block_quant(),
            self.use_wy_fp8_prefill,
            hc_bf16_env_allowed,
            self.loop_active(),
        );
        let nvfp4_compact_16gb = crate::generated_low_ir::q4_pf_nvfp4_compact_16gb_1442_ir(
            compact_16gb,
            is_nvfp4_moe,
            self.use_mxf4_moe_prefill,
            self.all_hc_block_quant(),
            hc_bf16_env_allowed,
            self.loop_active(),
        );
        let spilled_nvfp4_layers: Vec<usize> = if self.spilled_layers > 0
            && self.use_mxf4_moe_prefill
            && !self.loop_active()
            && ragged.is_none()
        {
            self.layers
                .iter()
                .enumerate()
                .filter(|(_, ly)| {
                    !ly.moe.is_resident() && matches!(ly.moe, MoeWeightsGpu::Nvfp4 { .. })
                })
                .map(|(li, _)| li)
                .collect()
        } else {
            Vec::new()
        };
        let want_spilled_stage = crate::generated_low_ir::q4_pf_spilled_stage_eligible_1442_ir(
            spilled_nvfp4_layers.len() as u64,
            tokens.len() as u64,
            self.hot_env.pf_stage,
        );
        let (raw_free_pf, raw_total_pf) = self.ctx.mem_info().unwrap_or((0, 0));
        let budget_pf = std::env::var("LEANSONIC_VRAM_BUDGET_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024));
        let eff_total_pf = budget_pf.map_or(raw_total_pf, |b| raw_total_pf.min(b));
        let used_pf = raw_total_pf.saturating_sub(raw_free_pf);
        let eff_free_pf =
            budget_pf.map_or(raw_free_pf, |b| raw_free_pf.min(b.saturating_sub(used_pf)));
        let is_16gb_tier =
            self.spilled_layers > 0 || (eff_total_pf > 0 && eff_total_pf < (20usize << 30));
        let allow_32g_pf_expand = !is_16gb_tier
            && !compact_16gb
            && !is_flist_moe
            && !self.loop_active()
            && ragged.is_none()
            && self.bounded_kv.is_none()
            && self.extra_slots.is_empty()
            && tokens.len() > 2048
            && (self.pos & 15) == 0
            && std::env::var("LEANSONIC_Q4_MAX_PF_BATCH").is_err()
            && self.hot_env.pf_chunk_32g;
        let target_32g_b = if allow_32g_pf_expand {
            let old_mib = self.pf_scratch.as_ref().map_or(0u64, |pf| {
                crate::generated_low_ir::q4_pf_std_scratch_mib_1179_ir(pf.max_b as u64)
            });
            let tier_b = crate::generated_low_ir::q4_pf_resident_32g_tier_b_1179_ir(
                (eff_total_pf / (1024 * 1024)) as u64,
                (eff_free_pf / (1024 * 1024)) as u64,
                old_mib,
            ) as usize;
            if tier_b > 2048 && self.pf_scratch.as_ref().is_none_or(|pf| tier_b > pf.max_b) {
                Some(tier_b)
            } else {
                None
            }
        } else {
            None
        };
        // Issue #725 / #768 / #1179 fail-closed guard: drop & reallocate `pf_scratch` if runtime
        // invariants changed, a 16 GB engine has a right-sized short/verify scratch (`max_b < req`),
        // or a resident 32 GiB C=1 engine has >= 3.5 GiB reserve headroom after KV+drafter load.
        let need_scratch_realloc = self.pf_scratch.as_ref().is_some_and(|pf| {
            (pf.is_compact && !compact_16gb)
                || (pf.is_nvfp4_compact && !nvfp4_compact_16gb)
                || (pf.compact_wy_fp8 && !self.use_wy_fp8_prefill)
                || (is_16gb_tier
                    && ragged.is_none()
                    && tokens.len() > pf.max_b
                    && (pf.max_b < 2048
                        || (nvfp4_compact_16gb
                            && self.spilled_layers == self.num_layers
                            && (eff_free_pf >= (4usize << 30)
                                || (self.hot_env.pf_pool_coop
                                    && self.bevy_cache.borrow().as_ref().is_some_and(|bc| {
                                        bc.unified.as_ref().is_some_and(|u| u.is_vmm_backed())
                                    })))
                            && pf.max_b < 16_384)))
                || target_32g_b.is_some_and(|tb| tb > pf.max_b)
        });
        if need_scratch_realloc {
            self.ctx.sync_compute()?;
            self.invalidate_pf_scratch_graphs_1660();
            self.pf_scratch = None;
        }
        let mut dual_pf_coop = if want_spilled_stage {
            self.prepare_dual_pool_for_prefill_1664b(
                tokens.len(),
                &spilled_nvfp4_layers,
                ragged.is_some(),
                self.loop_active(),
            )?
        } else {
            None
        };
        if self.pf_scratch.is_none() {
            // On spilled 16 GB GPUs without VMM pool cooperation (`#1664B`), temporarily release
            // decode `BevyRunaheadCache` so `pf_scratch` + `Q4SpilledPrefillStager` get full VRAM.
            if dual_pf_coop.is_none()
                && crate::generated_low_ir::q4_pf_release_bevy_cache_1442_ir(
                    self.spilled_layers as u64,
                    tokens.len() as u64,
                    ragged.is_some(),
                )
            {
                self.release_bevy_cache_and_graphs_1664()?;
            }
            let reserve_for_stage = if let Some((ref plan, _)) = dual_pf_coop {
                (plan.max_cold_per_layer.max(1) * crate::bevy_cache::Q4_NVFP4_EXPERT_BYTES)
                    + (48 << 20)
            } else if want_spilled_stage {
                Q4_PF_STAGE_MIN_FREE_BYTES
            } else {
                0
            };
            let req_b_opt = if is_16gb_tier && ragged.is_none() {
                Some(tokens.len())
            } else {
                target_32g_b
            };
            let alloc_res = Q4PrefillScratch::alloc_with_cap_override(
                &self.ctx,
                compact_16gb,
                nvfp4_compact_16gb,
                self.use_wy_fp8_prefill,
                reserve_for_stage,
                req_b_opt,
                target_32g_b,
            );
            self.pf_scratch = Some(match (alloc_res, target_32g_b) {
                (Ok(s), _) => s,
                (Err(_), Some(_)) => Q4PrefillScratch::alloc_with_cap_override(
                    &self.ctx,
                    compact_16gb,
                    nvfp4_compact_16gb,
                    self.use_wy_fp8_prefill,
                    reserve_for_stage,
                    None,
                    None,
                )?,
                (Err(e), None) => {
                    if dual_pf_coop.take().is_some() {
                        self.release_bevy_cache_and_graphs_1664()?;
                        Q4PrefillScratch::alloc_with_cap_override(
                            &self.ctx,
                            compact_16gb,
                            nvfp4_compact_16gb,
                            self.use_wy_fp8_prefill,
                            if want_spilled_stage {
                                Q4_PF_STAGE_MIN_FREE_BYTES
                            } else {
                                0
                            },
                            req_b_opt,
                            None,
                        )?
                    } else {
                        return Err(e);
                    }
                }
            });
        }
        let mut spilled_stager = if let Some((plan, pool_ptrs)) = dual_pf_coop {
            match Q4SpilledPrefillStager::try_alloc_dual_1664b(&self.ctx, plan, pool_ptrs)? {
                Some(st) => Some(st),
                None => Q4SpilledPrefillStager::try_alloc(&self.ctx)?,
            }
        } else if want_spilled_stage {
            Q4SpilledPrefillStager::try_alloc(&self.ctx)?
        } else {
            None
        };
        let mut spilled_layer_pos = vec![None::<usize>; self.num_layers];
        for (idx, &li) in spilled_nvfp4_layers.iter().enumerate() {
            spilled_layer_pos[li] = Some(idx);
        }
        let stage_kickoff_layer = spilled_nvfp4_layers
            .first()
            .copied()
            .map(|l0| l0.saturating_sub(2));
        let mut global_spilled_seq: usize = 0;

        if ragged.is_none() && self.dflash2.is_some() {
            let head_ref = self.target_head_ref();
            if let Some(df2) = &mut self.dflash2 {
                df2.note_tokens(tokens, head_ref)?;
            }
        }

        let loop_on = self.loop_active();
        let active_passes = self.active_loop_passes();
        let max_b = {
            let base_b = self.pf_scratch.as_ref().unwrap().max_b;
            // Non-NVFP4 MoE prefill kernels (`pf_quant_act_fp8_blk128`, `pf_moe_bf16_up_swiglu`,
            // `pf_flist_quant_act`) launch `gy = b * Q4_TOP_K`, which must stay `<= 65535` (#629).
            let has_non_nvfp4_moe = self
                .layers
                .first()
                .is_some_and(|l| !matches!(l.moe, MoeWeightsGpu::Nvfp4 { .. }));
            crate::generated_low_ir::q4_prefill_chunk_cap_1336_ir(
                base_b as u64,
                loop_on,
                crate::loop_adapter::q4::Q4_LOOP_PF_CHUNK_CAP as u64,
                self.is_flist || has_non_nvfp4_moe,
            ) as usize
        };
        if loop_on {
            let ctx_arc = Arc::clone(&self.ctx);
            if let Some(ad) = &mut self.loop_adapter {
                ad.ensure_prefill_scratch(&ctx_arc, max_b)?;
            }
        }
        let chunks: Vec<&[u32]> = if ragged.is_some() {
            vec![tokens]
        } else if let Some(ref bkv) = self.bounded_kv {
            let mut out = Vec::new();
            let mut rem = tokens;
            let mut sim_eff = bkv.eff_pos;
            let cap = bkv.frame.capacity();
            let post = bkv.frame.post_compact_occ();
            while !rem.is_empty() {
                let avail = cap.saturating_sub(sim_eff).max(1);
                let take = rem.len().min(max_b).min(avail);
                out.push(&rem[..take]);
                rem = &rem[take..];
                sim_eff += take;
                if sim_eff >= cap {
                    sim_eff = post;
                }
            }
            out
        } else {
            let keep_tail32 = !loop_on && max_b > 2048;
            // Issue #1179 real-GPU boundary finding: on `pos0 % 16 != 0` (e.g. `pos0 = 1, 31`),
            // chunks > 2048 can diverge from the 2048-split trajectory; fall back strictly to
            // `eff_cap = 2048` whenever `ragged.is_none()` and `(self.pos & 15) != 0` (when the
            // 32 GiB expansion toggle is active) so every path stays 100% 0-ULP identical.
            let eff_max_b = crate::generated_low_ir::q4_pf_cap_eff_max_b_unaligned_1442_ir(
                is_16gb_tier,
                max_b as u64,
                self.pos as u64,
                self.hot_env.pf_chunk_32g,
            ) as usize;
            let mut out = Vec::new();
            let mut rem = tokens;
            while !rem.is_empty() {
                let take = crate::generated_low_ir::q4_pf_first_chunk_len_1179_ir(
                    rem.len() as u64,
                    eff_max_b as u64,
                    keep_tail32,
                ) as usize;
                debug_assert!(take > 0 && take <= rem.len() && take <= eff_max_b);
                out.push(&rem[..take]);
                rem = &rem[take..];
            }
            out
        };
        let total_chunks = chunks.len();
        let tail_start = tokens
            .len()
            .saturating_sub(crate::blocks::spec::dflash2_w8_host::Q4_DF2_WINDOW);
        let mut chunk_tok_off = 0usize;
        let mut last_next = 0u32;

        // Issue #1032: Zero-extra-pass 64-aligned ExactFp32 in-prefill snapshot plan.
        let pf_start_pos_all = self.pos;
        let pf_prev1_before = self.ple_prev1;
        let pf_end_pos_all = pf_start_pos_all + tokens.len();
        let align64_target_pos = if ragged.is_none()
            && !loop_on
            && self.bounded_kv.is_none()
            && (pf_start_pos_all & 63) == 0
        {
            let k64 = crate::generated_low_ir::qwen4_aligned_snap_pos_1032_ir(pf_end_pos_all as u64)
                as usize;
            if k64 > pf_start_pos_all && k64 < pf_end_pos_all {
                if self.ensure_align64_snap().unwrap_or(false) {
                    k64
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };
        let mut gdn_layer_idx_map = vec![None::<usize>; self.num_layers];
        {
            let mut gi = 0usize;
            for (li, ly) in self.layers.iter().enumerate() {
                if matches!(ly.attn, AttnLayerGpu::Gdn { .. }) {
                    gdn_layer_idx_map[li] = Some(gi);
                    gi += 1;
                }
            }
        }

        let gather_ple_slot = |sharded: &crate::safetensors::ShardedSafeTensors,
                               ple_l1: &PleGpu,
                               ple_prev1: &mut i64,
                               ple_prev2: &mut i64,
                               h_ple_ptr: *mut f32,
                               h_tok_ptr: *mut i32,
                               chunk_slice: &[u32]|
         -> Result<(), String> {
            let cb = chunk_slice.len();
            let ple_host = unsafe { core::slice::from_raw_parts_mut(h_ple_ptr, cb * Q4_D) };
            let tok_host = unsafe { core::slice::from_raw_parts_mut(h_tok_ptr, cb) };
            let m = ple_l1.multipliers;
            let head_sizes = ple_l1.head_sizes;
            let head_offsets = ple_l1.head_offsets;
            let fp8_lut = ple_l1.fp8_lut;
            let init_prev1 = *ple_prev1;
            let init_prev2 = *ple_prev2;
            if let Some(ssd_store) = ple_l1.ssd_store.as_ref() {
                // Issue #563: Deduplicate, sort by (file, offset), and parallel O_DIRECT prewarm!
                let mut reqs: Vec<(usize, usize)> = Vec::with_capacity(cb * 16);
                for (ti, &tok) in chunk_slice.iter().enumerate() {
                    let s0 = tok as i64;
                    let s1 = if ti >= 1 {
                        chunk_slice[ti - 1] as i64
                    } else {
                        init_prev1
                    };
                    let s2 = if ti >= 2 {
                        chunk_slice[ti - 2] as i64
                    } else if ti == 1 {
                        init_prev1
                    } else {
                        init_prev2
                    };
                    for h in 0..16usize {
                        let mixed = if h < 8 {
                            s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                        } else {
                            s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                        };
                        let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                        reqs.push((
                            (gid / Q4_PLE_SHARD_ROWS) as usize,
                            (gid % Q4_PLE_SHARD_ROWS) as usize,
                        ));
                    }
                }
                ssd_store.prewarm_batch_parallel(&reqs, 8)?;
                for (ti, &tok) in chunk_slice.iter().enumerate() {
                    tok_host[ti] = tok as i32;
                    let dst = &mut ple_host[ti * Q4_D..(ti + 1) * Q4_D];
                    for h in 0..16usize {
                        let (shard_idx, row_idx) = reqs[ti * 16 + h];
                        ple_l1.read_row_f32(
                            sharded,
                            shard_idx,
                            row_idx,
                            &mut dst[h * 128..(h + 1) * 128],
                        )?;
                    }
                }
            } else if let Some(qt) = ple_l1.quant_table.as_ref() {
                let fill_range_q4 = |ple_out: &mut [f32], tok_out: &mut [i32], base_ti: usize| {
                    for (loc, &tok) in chunk_slice[base_ti..base_ti + tok_out.len()]
                        .iter()
                        .enumerate()
                    {
                        let ti = base_ti + loc;
                        tok_out[loc] = tok as i32;
                        let s0 = tok as i64;
                        let s1 = if ti >= 1 {
                            chunk_slice[ti - 1] as i64
                        } else {
                            init_prev1
                        };
                        let s2 = if ti >= 2 {
                            chunk_slice[ti - 2] as i64
                        } else if ti == 1 {
                            init_prev1
                        } else {
                            init_prev2
                        };
                        let dst = &mut ple_out[loc * Q4_D..(loc + 1) * Q4_D];
                        for h in 0..16usize {
                            let mixed = if h < 8 {
                                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                            } else {
                                s0.wrapping_mul(m[0])
                                    ^ s1.wrapping_mul(m[1])
                                    ^ s2.wrapping_mul(m[2])
                            };
                            let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                            let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                            let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                            let _ = qt.read_row_f32(
                                shard_idx,
                                row_idx,
                                &mut dst[h * 128..(h + 1) * 128],
                            );
                        }
                    }
                };
                let n_workers = if cb >= 128 {
                    std::thread::available_parallelism()
                        .map(|n| n.get().clamp(1, 8))
                        .unwrap_or(4)
                } else {
                    1
                };
                if n_workers <= 1 {
                    fill_range_q4(ple_host, tok_host, 0);
                } else {
                    let per_w = cb.div_ceil(n_workers);
                    std::thread::scope(|sc| {
                        let mut rem_ple = &mut ple_host[..];
                        let mut rem_tok = &mut tok_host[..];
                        let mut base_ti = 0usize;
                        while !rem_tok.is_empty() {
                            let take = rem_tok.len().min(per_w);
                            let (cur_ple, nxt_ple) = rem_ple.split_at_mut(take * Q4_D);
                            let (cur_tok, nxt_tok) = rem_tok.split_at_mut(take);
                            rem_ple = nxt_ple;
                            rem_tok = nxt_tok;
                            let b_ti = base_ti;
                            base_ti += take;
                            sc.spawn(move || fill_range_q4(cur_ple, cur_tok, b_ti));
                        }
                    });
                }
            } else {
                let shard_views: Vec<&[u8]> = ple_l1
                    .shard_keys
                    .iter()
                    .map(|k| {
                        sharded
                            .get(k)
                            .map(|tv| tv.data)
                            .ok_or_else(|| format!("missing {k}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let is_fp8_ple = sharded
                    .get(&ple_l1.shard_keys[0])
                    .is_some_and(|tv| tv.dtype == "F8_E4M3");
                let fill_range = |ple_out: &mut [f32], tok_out: &mut [i32], base_ti: usize| {
                    for (loc, &tok) in chunk_slice[base_ti..base_ti + tok_out.len()]
                        .iter()
                        .enumerate()
                    {
                        let ti = base_ti + loc;
                        tok_out[loc] = tok as i32;
                        let s0 = tok as i64;
                        let s1 = if ti >= 1 {
                            chunk_slice[ti - 1] as i64
                        } else {
                            init_prev1
                        };
                        let s2 = if ti >= 2 {
                            chunk_slice[ti - 2] as i64
                        } else if ti == 1 {
                            init_prev1
                        } else {
                            init_prev2
                        };
                        let dst = &mut ple_out[loc * Q4_D..(loc + 1) * Q4_D];
                        for h in 0..16usize {
                            let mixed = if h < 8 {
                                s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                            } else {
                                s0.wrapping_mul(m[0])
                                    ^ s1.wrapping_mul(m[1])
                                    ^ s2.wrapping_mul(m[2])
                            };
                            let gid = mixed.rem_euclid(head_sizes[h]) + head_offsets[h];
                            let shard_idx = (gid / Q4_PLE_SHARD_ROWS) as usize;
                            let row_idx = (gid % Q4_PLE_SHARD_ROWS) as usize;
                            let raw = shard_views[shard_idx];
                            if is_fp8_ple {
                                let row_u8 = &raw[row_idx * 128..(row_idx + 1) * 128];
                                for j in 0..128 {
                                    dst[h * 128 + j] = fp8_lut[row_u8[j] as usize];
                                }
                            } else {
                                let row_u16 = unsafe {
                                    core::slice::from_raw_parts(
                                        raw.as_ptr().add(row_idx * 128 * 2).cast::<u16>(),
                                        128,
                                    )
                                };
                                for j in 0..128 {
                                    dst[h * 128 + j] = f32::from_bits((row_u16[j] as u32) << 16);
                                }
                            }
                        }
                    }
                };
                let n_workers = if cb >= 128 {
                    std::thread::available_parallelism()
                        .map(|n| n.get().clamp(1, 8))
                        .unwrap_or(4)
                } else {
                    1
                };
                if n_workers <= 1 {
                    fill_range(ple_host, tok_host, 0);
                } else {
                    let per_w = cb.div_ceil(n_workers);
                    let shard_ref = &shard_views;
                    std::thread::scope(|sc| {
                        let mut rem_ple = &mut ple_host[..];
                        let mut rem_tok = &mut tok_host[..];
                        let mut base_ti = 0usize;
                        while !rem_tok.is_empty() {
                            let take = rem_tok.len().min(per_w);
                            let (cur_ple, nxt_ple) = rem_ple.split_at_mut(take * Q4_D);
                            let (cur_tok, nxt_tok) = rem_tok.split_at_mut(take);
                            rem_ple = nxt_ple;
                            rem_tok = nxt_tok;
                            let b_ti = base_ti;
                            base_ti += take;
                            let _ = shard_ref;
                            sc.spawn(move || fill_range(cur_ple, cur_tok, b_ti));
                        }
                    });
                }
            }
            if cb >= 2 {
                *ple_prev2 = chunk_slice[cb - 2] as i64;
                *ple_prev1 = chunk_slice[cb - 1] as i64;
            } else if cb == 1 {
                *ple_prev2 = init_prev1;
                *ple_prev1 = chunk_slice[0] as i64;
            }
            Ok(())
        };

        // Prime token IDs for chunk 0 immediately (`4 us`), deferring chunk 0's 8-thread PLE gather
        // to overlap 100% behind GPU Layer 0 execution! (Ragged waves pre-populate `h_tok_ids[0]` & `h_ple_emb[0]`.)
        if ragged.is_none() {
            let pf0 = self.pf_scratch.as_ref().unwrap();
            let tok_host0 = unsafe {
                core::slice::from_raw_parts_mut(
                    pf0.h_tok_ids[0].host_ptr as *mut i32,
                    chunks[0].len(),
                )
            };
            for (ti, &t) in chunks[0].iter().enumerate() {
                tok_host0[ti] = t as i32;
            }
        }

        for (chunk_idx, &chunk) in chunks.iter().enumerate() {
            let b = chunk.len();
            let b_i32 = b as i32;
            let start_pos = self.pos as i32;
            let chunk_start_u = self.pos;
            let chunk_end_u = chunk_start_u + b;
            let in_chunk_snap_local = if align64_target_pos > chunk_start_u
                && align64_target_pos < chunk_end_u
                && ((align64_target_pos - chunk_start_u) & 63) == 0
                && b >= 32
                && self.align64_snap.is_some()
            {
                Some(align64_target_pos - chunk_start_u)
            } else {
                None
            };
            let end_of_chunk_snap = align64_target_pos == chunk_end_u
                && align64_target_pos > chunk_start_u
                && self.align64_snap.is_some();
            let is_last_chunk = chunk_idx + 1 == total_chunks;
            let buf_idx = chunk_idx & 1;
            let df2_tail = if ragged.is_some() {
                if self.dflash2.is_some() {
                    Some((0, b))
                } else {
                    None
                }
            } else if self.dflash2.is_some() && chunk_tok_off + b > tail_start {
                let r0 = tail_start.saturating_sub(chunk_tok_off);
                Some((r0, b - r0))
            } else {
                None
            };

            // Borrow raw device pointers from pf_scratch so we can call &self helpers cleanly
            let pf = self.pf_scratch.as_ref().unwrap();
            pf.x_bf16_src.set(0);
            pf.x_q8_src.set(0);
            pf.x_quant_fmt.set(-1);
            pf.pf_x_q8_fmt.set(-1);
            let h_ple_cur = pf.h_ple_emb[buf_idx].host_ptr;
            let h_tok_cur = pf.h_tok_ids[buf_idx].host_ptr;
            let h2d_ev_cur = pf.h2d_done[buf_idx];
            let pf_tok_ids = pf.tok_ids.ptr;
            let pf_hc = pf.hc.ptr;
            let pf_hc_norm = pf.hc_norm.ptr;
            let pf_hc_low = pf.hc_low.ptr;
            let pf_hc_inj = pf.hc_inj.ptr;
            let pf_hc_inj_tmp = pf.hc_inj_tmp.ptr;
            let pf_x = pf.x.ptr;
            let pf_x_bf16 = pf.x_bf16.ptr;
            let pf_x_q8 = pf.x_q8.ptr;
            let pf_x_sc = pf.x_sc.ptr;
            let pf_branch = pf.branch.ptr;
            let pf_ple_emb = pf.ple_emb.ptr;
            let pf_ple_key = pf.ple_key.ptr;
            let pf_ple_val = pf.ple_val.ptr;
            let pf_qkv = pf.qkv.ptr;
            let pf_qkv_norm = pf.qkv_norm.ptr;
            let pf_z = pf.z.ptr;
            let pf_a = pf.a.ptr;
            let pf_b = pf.b.ptr;
            let pf_attn_raw = pf.attn_raw.ptr;
            let pf_attn_out = pf.attn_out.ptr;
            let pf_q_rot = pf.q_rot.ptr;
            let pf_q_gate = pf.q_gate.ptr;
            let pf_k_tmp = pf.k_tmp.ptr;
            let pf_v_tmp = pf.v_tmp.ptr;
            let pf_router_logits = pf.router_logits.ptr;
            let pf_top8_ids = pf.top8_ids.ptr;
            let pf_top8_w = pf.top8_w.ptr;
            let pf_exp_offsets = pf.exp_offsets.ptr;
            let pf_exp_tok_idx = pf.exp_tok_idx.ptr;
            let pf_exp_slot_idx = pf.exp_slot_idx.ptr;
            let pf_moe_mid = pf.moe_mid.ptr;
            let pf_moe_down_out = pf.moe_down_out.ptr;
            let pf_flist_xq = pf.flist_xq.ptr;
            let pf_flist_xsc = pf.flist_xsc.ptr;
            let pf_sh_g = pf.sh_g.ptr;
            let pf_sh_u = pf.sh_u.ptr;
            let pf_sh_mid = pf.sh_mid.ptr;
            let pf_sh_out = pf.sh_out.ptr;
            let pf_sh_gate = pf.sh_gate.ptr;

            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        pf_tok_ids,
                        h_tok_cur.cast(),
                        b * 4,
                        self.ctx.compute_stream,
                    ),
                    "cuMemcpyHtoDAsync(pf_tok_ids)",
                )?;
                if chunk_idx > 0 || ragged.is_some() {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            pf_ple_emb,
                            h_ple_cur.cast(),
                            b * Q4_D * 4,
                            self.ctx.compute_stream,
                        ),
                        "cuMemcpyHtoDAsync(pf_ple_emb)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuEventRecord)(h2d_ev_cur, self.ctx.compute_stream),
                        "cuEventRecord(pf_h2d_done)",
                    )?;
                }
            }

            let all_hc_pf_w8 = self.pf_layer_w8.iter().all(|w| {
                w.as_ref()
                    .is_some_and(|e| e.attn_hc.is_some() && e.mlp_hc.is_some())
            }) && self.pf_final_hc_w8.is_some();
            let pf_hc_bf16_mode = !loop_on
                && b >= 32
                && (all_hc_pf_w8 || self.all_hc_block_quant())
                && self.hot_env.pf_hc_bf16;
            let pf_hc_flag = if pf_hc_bf16_mode { 0x400i32 } else { 0i32 };

            // 1. Batched Embed -> pf_hc[B, 4, 2048] (`<= CUDA_MAX_GRID_YZ` chunked, `#497`)
            self.launch_pf_embed_hc4_rows_mode(pf_tok_ids, pf_hc, b, pf_hc_bf16_mode)?;
            let mut chunk0_ple_uploaded = chunk_idx > 0 || ragged.is_some();

            let run_pf_hc = |this: &Self,
                             hc: &HyperConnGpu,
                             hc_pf_opt: Option<(bool, &Q4HcPfW8)>,
                             br_ptr: CUdeviceptr,
                             md_ptr: CUdeviceptr,
                             so_ptr: CUdeviceptr,
                             sg_ptr: CUdeviceptr,
                             ij_ptr: CUdeviceptr,
                             next_x_qfmt: i32,
                             need_pf_x_f32: bool,
                             need_pf_x_bf16: bool,
                             br_so_bf16: bool|
             -> Result<(), String> {
                if b >= 32 {
                    if let Some((is_fp8_hc, hc_pf)) = hc_pf_opt {
                        let hc_qfmt = if is_fp8_hc { 3i32 } else { 0i32 };
                        let need_f32_hn = df2_tail.is_some()
                            && this
                                .dflash2
                                .as_ref()
                                .is_some_and(|d| matches!(d.tap_mode.rem_euclid(10), 2 | 3 | 6));
                        let md_is_flist_fp8 = md_ptr != 0
                            && !loop_on
                            && matches!(this.layers[0].moe, MoeWeightsGpu::Flist { .. });
                        let md_is_bf16 = md_ptr != 0
                            && this.use_mxf4_moe_prefill
                            && matches!(this.layers[0].moe, MoeWeightsGpu::Nvfp4 { .. });
                        let md_is_fp8 = (md_is_bf16 && !loop_on) || md_is_flist_fp8;
                        let (bi_w_ptr, bi_out_ptr, io_ptr) = match &hc.block_inj {
                            Some(bi) => (bi.ptr, pf_hc_inj_tmp, pf_hc_inj),
                            None => (0, 0, 0),
                        };
                        let mut st = pf_hc;
                        let mut br = br_ptr;
                        let mut md = md_ptr;
                        let mut so = so_ptr;
                        let mut sg = sg_ptr;
                        let mut ij = ij_ptr;
                        let mut gm = hc.hc_norm.ptr;
                        let mut biw = bi_w_ptr;
                        let mut bio = bi_out_ptr;
                        let mut dst = if need_f32_hn { pf_hc_norm } else { 0 };
                        let mut dst_b: CUdeviceptr = 0;
                        let mut dst_q = pf_flist_xq;
                        let mut dst_sc = pf_flist_xsc;
                        let mut qf = hc_qfmt;
                        let mut zc = this.zero_centered
                            | if md_is_fp8 {
                                0x800
                            } else if md_is_bf16 {
                                0x100
                            } else {
                                0
                            }
                            | if br_so_bf16 { 0x200 } else { 0 }
                            | pf_hc_flag;
                        let mut bb_n = b_i32;
                        let mut a_norm: [*mut c_void; 16] = [
                            (&mut st as *mut CUdeviceptr).cast(),
                            (&mut br as *mut CUdeviceptr).cast(),
                            (&mut md as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut ij as *mut CUdeviceptr).cast(),
                            (&mut gm as *mut CUdeviceptr).cast(),
                            (&mut biw as *mut CUdeviceptr).cast(),
                            (&mut bio as *mut CUdeviceptr).cast(),
                            (&mut dst as *mut CUdeviceptr).cast(),
                            (&mut dst_b as *mut CUdeviceptr).cast(),
                            (&mut dst_q as *mut CUdeviceptr).cast(),
                            (&mut dst_sc as *mut CUdeviceptr).cast(),
                            (&mut qf as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                            (&mut bb_n as *mut i32).cast(),
                        ];
                        this.launch_pdl(
                            this.fns.pf_hc_norm4_fused_inj,
                            (b as u32).div_ceil(4),
                            1,
                            256,
                            &mut a_norm,
                        )?;
                        this.pf_launch_w8a8_streamk(
                            hc_pf.md_w.ptr,
                            hc_pf.md_sc.ptr,
                            pf_flist_xq,
                            pf_flist_xsc,
                            pf_hc_low,
                            0,
                            0,
                            0,
                            b_i32,
                            Q4_HC_D as i32,
                            Q4_HC_LOW as i32,
                            0,
                            0,
                            0,
                            4,
                            if is_fp8_hc { 0x100 } else { 0 },
                        )?;
                        let (low_q_ptr, low_sc_ptr) =
                            this.launch_hc_low_reduce4(pf_hc_low, b, is_fp8_hc)?;
                        let mu_fmt = if is_fp8_hc { 3 } else { 0 };
                        let mut wum = hc_pf.mu_w.ptr;
                        let mut wua: CUdeviceptr = 0;
                        let mut wus = hc_pf.mu_sc.ptr;
                        let mut hlf = low_q_ptr;
                        let mut hqi = pf_flist_xq;
                        let mut hsi = pf_flist_xsc;
                        let mut hno = low_sc_ptr;
                        let mut bi2 = bi_out_ptr;
                        let mut xo = if need_pf_x_f32 { pf_x } else { 0 };
                        let mut xbo = if need_pf_x_bf16 { pf_x_bf16 } else { 0 };
                        let mut xqo = if next_x_qfmt >= 0 { pf_x_q8 } else { 0 };
                        let mut xso = if next_x_qfmt >= 0 { pf_x_sc } else { 0 };
                        let mut io = io_ptr;
                        let mut mm = b_i32;
                        let mut fv = mu_fmt | 0x400 | (((next_x_qfmt + 1) & 0xF) << 12);
                        let mut a_mix: [*mut c_void; 15] = [
                            (&mut wum as *mut CUdeviceptr).cast(),
                            (&mut wua as *mut CUdeviceptr).cast(),
                            (&mut wus as *mut CUdeviceptr).cast(),
                            (&mut hlf as *mut CUdeviceptr).cast(),
                            (&mut hqi as *mut CUdeviceptr).cast(),
                            (&mut hsi as *mut CUdeviceptr).cast(),
                            (&mut hno as *mut CUdeviceptr).cast(),
                            (&mut bi2 as *mut CUdeviceptr).cast(),
                            (&mut xo as *mut CUdeviceptr).cast(),
                            (&mut xbo as *mut CUdeviceptr).cast(),
                            (&mut xqo as *mut CUdeviceptr).cast(),
                            (&mut xso as *mut CUdeviceptr).cast(),
                            (&mut io as *mut CUdeviceptr).cast(),
                            (&mut mm as *mut i32).cast(),
                            (&mut fv as *mut i32).cast(),
                        ];
                        this.launch_pdl(
                            if is_fp8_hc {
                                this.fns.pf_hc_up_mix4_fp8
                            } else {
                                this.fns.pf_hc_up_mix4_w8a8
                            },
                            (Q4_D / 128) as u32,
                            (b as u32).div_ceil(64),
                            256,
                            &mut a_mix,
                        )?;
                        if let Some(pf_ref) = this.pf_scratch.as_ref() {
                            pf_ref.x_bf16_src.set(if need_pf_x_bf16 { pf_x } else { 0 });
                            pf_ref.x_q8_src.set(0);
                            pf_ref.x_quant_fmt.set(-1);
                            pf_ref.pf_x_q8_fmt.set(next_x_qfmt);
                        }
                        return Ok(());
                    }
                }
                if let (DenseWeight::BlockQuant(md_bq), DenseWeight::BlockQuant(mu_bq)) =
                    (&hc.mix_down, &hc.mix_up)
                {
                    if b >= 32 {
                        let hc_qfmt = if md_bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                            3i32
                        } else {
                            0i32
                        };
                        let need_f32_hn = df2_tail.is_some()
                            && this
                                .dflash2
                                .as_ref()
                                .is_some_and(|d| matches!(d.tap_mode.rem_euclid(10), 2 | 3 | 6));
                        let md_is_flist_fp8 = md_ptr != 0
                            && !loop_on
                            && matches!(this.layers[0].moe, MoeWeightsGpu::Flist { .. });
                        let md_is_bf16 = md_ptr != 0
                            && this.use_mxf4_moe_prefill
                            && matches!(this.layers[0].moe, MoeWeightsGpu::Nvfp4 { .. });
                        let (bi_w_ptr, bi_out_ptr, io_ptr) = match &hc.block_inj {
                            Some(bi) => (bi.ptr, pf_hc_inj_tmp, pf_hc_inj),
                            None => (0, 0, 0),
                        };
                        let mut st = pf_hc;
                        let mut br = br_ptr;
                        let mut md = md_ptr;
                        let mut so = so_ptr;
                        let mut sg = sg_ptr;
                        let mut ij = ij_ptr;
                        let mut gm = hc.hc_norm.ptr;
                        let mut biw = bi_w_ptr;
                        let mut bio = bi_out_ptr;
                        let mut dst = if need_f32_hn { pf_hc_norm } else { 0 };
                        let mut dst_b: CUdeviceptr = 0;
                        let mut dst_q = pf_flist_xq;
                        let mut dst_sc = pf_flist_xsc;
                        let mut qf = hc_qfmt;
                        let mut zc = this.zero_centered
                            | pf_hc_bq_md_flags(md_is_bf16, md_is_flist_fp8, loop_on)
                            | if br_so_bf16 { 0x200 } else { 0 }
                            | pf_hc_flag;
                        let mut bb_n = b_i32;
                        let mut a_norm: [*mut c_void; 16] = [
                            (&mut st as *mut CUdeviceptr).cast(),
                            (&mut br as *mut CUdeviceptr).cast(),
                            (&mut md as *mut CUdeviceptr).cast(),
                            (&mut so as *mut CUdeviceptr).cast(),
                            (&mut sg as *mut CUdeviceptr).cast(),
                            (&mut ij as *mut CUdeviceptr).cast(),
                            (&mut gm as *mut CUdeviceptr).cast(),
                            (&mut biw as *mut CUdeviceptr).cast(),
                            (&mut bio as *mut CUdeviceptr).cast(),
                            (&mut dst as *mut CUdeviceptr).cast(),
                            (&mut dst_b as *mut CUdeviceptr).cast(),
                            (&mut dst_q as *mut CUdeviceptr).cast(),
                            (&mut dst_sc as *mut CUdeviceptr).cast(),
                            (&mut qf as *mut i32).cast(),
                            (&mut zc as *mut i32).cast(),
                            (&mut bb_n as *mut i32).cast(),
                        ];
                        this.launch_pdl(
                            this.fns.pf_hc_norm4_fused_inj,
                            (b as u32).div_ceil(4),
                            1,
                            256,
                            &mut a_norm,
                        )?;

                        // Issue #719: Enable `split_k = 4` Stream-K (`q4_pf_fp8_streamk_gemm` on FP8 HC!)
                        // on 16 GB BlockQuant HC as well — identical layout to `Q4HcPfW8`, eliminating
                        // `q4_pf_bq_gemm_tc_64x128` (`40.9 ms`)!
                        let use_split4 = true;
                        if use_split4 {
                            let (wi_ptr, ws_ptr) = if matches!(
                                md_bq.fmt,
                                dense_quant::Q4DenseFmt::Q8 | dense_quant::Q4DenseFmt::Fp8
                            ) {
                                (md_bq.main.ptr, md_bq.scales_f16.ptr)
                            } else {
                                let pf_u = this.pf_scratch.as_ref().unwrap();
                                this.pf_unpack_bq_scratch(
                                    md_bq,
                                    pf_u.unpack_w_i8.ptr,
                                    0,
                                    Q4_HC_LOW,
                                    Q4_HC_D,
                                )?;
                                (pf_u.unpack_w_i8.ptr, md_bq.scales_f16.ptr)
                            };
                            let md_post_op = if md_bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                                0x100
                            } else {
                                0
                            };
                            this.pf_launch_w8a8_streamk(
                                wi_ptr,
                                ws_ptr,
                                pf_flist_xq,
                                pf_flist_xsc,
                                pf_hc_low,
                                0,
                                0,
                                0,
                                b_i32,
                                Q4_HC_D as i32,
                                Q4_HC_LOW as i32,
                                0,
                                0,
                                0,
                                4,
                                md_post_op,
                            )?;
                        } else {
                            if let Some(pf_ref) = this.pf_scratch.as_ref() {
                                pf_ref.x_q8_src.set(pf_hc_norm);
                                pf_ref.x_quant_fmt.set(hc_qfmt);
                            }
                            this.pf_gemm_dense(
                                &hc.mix_down,
                                pf_hc_norm,
                                pf_hc_low,
                                b_i32,
                                Q4_HC_LOW as i32,
                                Q4_HC_D as i32,
                                1,
                            )?;
                        }

                        let mu_fmt = mu_bq.fmt.as_kernel_fmt().unwrap_or(0);
                        let can_use_hc_q =
                            (mu_fmt == 3 && hc_qfmt == 3) || (mu_fmt != 3 && hc_qfmt == 0);
                        let use_low_q4 = use_split4 && can_use_hc_q && (mu_fmt == 3 || mu_fmt == 0);
                        let (hlf_ptr, hno_ptr, low_flag) = if use_low_q4 {
                            let (lq, ls) = this.launch_hc_low_reduce4(pf_hc_low, b, mu_fmt == 3)?;
                            (lq, ls, 0x400i32)
                        } else {
                            (
                                pf_hc_low,
                                pf_hc_norm,
                                if use_split4 { 0x200i32 } else { 0i32 },
                            )
                        };
                        let mut wum = mu_bq.main.ptr;
                        let mut wua = mu_bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                        let mut wus = mu_bq.scales_f16.ptr;
                        let mut hlf = hlf_ptr;
                        let mut hqi = if can_use_hc_q { pf_flist_xq } else { 0 };
                        let mut hsi = if can_use_hc_q { pf_flist_xsc } else { 0 };
                        let mut hno = hno_ptr;
                        let mut bi2 = bi_out_ptr;
                        let mut xo = if need_pf_x_f32 { pf_x } else { 0 };
                        let mut xbo = if need_pf_x_bf16 { pf_x_bf16 } else { 0 };
                        let mut xqo = if next_x_qfmt >= 0 { pf_x_q8 } else { 0 };
                        let mut xso = if next_x_qfmt >= 0 { pf_x_sc } else { 0 };
                        let mut io = io_ptr;
                        let mut mm = b_i32;
                        let mut fv = mu_fmt | low_flag | (((next_x_qfmt + 1) & 0xF) << 12);
                        let mut a_mix: [*mut c_void; 15] = [
                            (&mut wum as *mut CUdeviceptr).cast(),
                            (&mut wua as *mut CUdeviceptr).cast(),
                            (&mut wus as *mut CUdeviceptr).cast(),
                            (&mut hlf as *mut CUdeviceptr).cast(),
                            (&mut hqi as *mut CUdeviceptr).cast(),
                            (&mut hsi as *mut CUdeviceptr).cast(),
                            (&mut hno as *mut CUdeviceptr).cast(),
                            (&mut bi2 as *mut CUdeviceptr).cast(),
                            (&mut xo as *mut CUdeviceptr).cast(),
                            (&mut xbo as *mut CUdeviceptr).cast(),
                            (&mut xqo as *mut CUdeviceptr).cast(),
                            (&mut xso as *mut CUdeviceptr).cast(),
                            (&mut io as *mut CUdeviceptr).cast(),
                            (&mut mm as *mut i32).cast(),
                            (&mut fv as *mut i32).cast(),
                        ];
                        this.launch_pdl(
                            if mu_fmt == 3 && use_low_q4 {
                                this.fns.pf_hc_up_mix4_fp8
                            } else {
                                this.fns.pf_hc_up_mix4_w8a8
                            },
                            (Q4_D / 128) as u32,
                            (b as u32).div_ceil(64),
                            256,
                            &mut a_mix,
                        )?;
                        if let Some(pf_ref) = this.pf_scratch.as_ref() {
                            pf_ref.x_bf16_src.set(if need_pf_x_bf16 { pf_x } else { 0 });
                            pf_ref.x_q8_src.set(0);
                            pf_ref.x_quant_fmt.set(-1);
                            pf_ref.pf_x_q8_fmt.set(next_x_qfmt);
                        }
                        return Ok(());
                    }
                }
                let need_bf16 =
                    matches!(hc.mix_down, DenseWeight::Bf16(_)) || hc.block_inj.is_some();
                let hc_qfmt = match &hc.mix_down {
                    DenseWeight::BlockQuant(bq) => {
                        if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                            3i32
                        } else {
                            0i32
                        }
                    }
                    _ => -1i32,
                };
                let can_fuse_hc_q = hc_qfmt >= 0
                    && this.pf_scratch.as_ref().is_some_and(|pf_ref| {
                        b * Q4_HC_D <= pf_ref.flist_xq.byte_len
                            && b * (Q4_HC_D / 128) * 4 <= pf_ref.flist_xsc.byte_len
                    });
                let use_bf16_hn_only = b >= 32
                    && can_fuse_hc_q
                    && (df2_tail.is_none()
                        || this
                            .dflash2
                            .as_ref()
                            .is_none_or(|d| !matches!(d.tap_mode.rem_euclid(10), 2 | 3 | 6)));
                let md_is_bf16 = md_ptr != 0
                    && this.use_mxf4_moe_prefill
                    && matches!(this.layers[0].moe, MoeWeightsGpu::Nvfp4 { .. });
                let mut st = pf_hc;
                let mut br = br_ptr;
                let mut md = md_ptr;
                let mut so = so_ptr;
                let mut sg = sg_ptr;
                let mut ij = ij_ptr;
                let mut gm = hc.hc_norm.ptr;
                let mut dst = if use_bf16_hn_only { 0 } else { pf_hc_norm };
                let mut dst_b = if use_bf16_hn_only {
                    pf_hc_norm
                } else if need_bf16 {
                    pf_x_bf16
                } else {
                    0
                };
                let mut dst_q = if can_fuse_hc_q { pf_flist_xq } else { 0 };
                let mut dst_sc = if can_fuse_hc_q { pf_flist_xsc } else { 0 };
                let mut qf = if can_fuse_hc_q { hc_qfmt } else { -1 };
                let mut zc = this.zero_centered | if md_is_bf16 { 0x100 } else { 0 };
                let mut a_norm: [*mut c_void; 13] = [
                    (&mut st as *mut CUdeviceptr).cast(),
                    (&mut br as *mut CUdeviceptr).cast(),
                    (&mut md as *mut CUdeviceptr).cast(),
                    (&mut so as *mut CUdeviceptr).cast(),
                    (&mut sg as *mut CUdeviceptr).cast(),
                    (&mut ij as *mut CUdeviceptr).cast(),
                    (&mut gm as *mut CUdeviceptr).cast(),
                    (&mut dst as *mut CUdeviceptr).cast(),
                    (&mut dst_b as *mut CUdeviceptr).cast(),
                    (&mut dst_q as *mut CUdeviceptr).cast(),
                    (&mut dst_sc as *mut CUdeviceptr).cast(),
                    (&mut qf as *mut i32).cast(),
                    (&mut zc as *mut i32).cast(),
                ];
                this.launch(this.fns.pf_hc_norm4, b as u32, 1, 256, &mut a_norm)?;
                if let Some(pf_ref) = this.pf_scratch.as_ref() {
                    pf_ref.x_bf16_src.set(if !use_bf16_hn_only && need_bf16 {
                        pf_hc_norm
                    } else {
                        0
                    });
                    if can_fuse_hc_q {
                        pf_ref.x_q8_src.set(pf_hc_norm);
                        pf_ref.x_quant_fmt.set(hc_qfmt);
                    } else {
                        pf_ref.x_q8_src.set(0);
                        pf_ref.x_quant_fmt.set(-1);
                    }
                }
                // Run `block_inj` first while `pf_hc_norm` (BF16) or `pf_x_bf16` holds `hc_normed`!
                let (bi_ptr, io_ptr) = if let Some(bi) = &hc.block_inj {
                    if use_bf16_hn_only {
                        let mut w = bi.ptr;
                        let mut x_null: CUdeviceptr = 0;
                        let mut xb = pf_hc_norm;
                        let mut y = pf_hc_inj_tmp;
                        let mut m = b_i32;
                        let mut n = 4i32;
                        let mut k = Q4_HC_D as i32;
                        let mut po = 0i32;
                        let mut args: [*mut c_void; 8] = [
                            (&mut w as *mut CUdeviceptr).cast(),
                            (&mut x_null as *mut CUdeviceptr).cast(),
                            (&mut xb as *mut CUdeviceptr).cast(),
                            (&mut y as *mut CUdeviceptr).cast(),
                            (&mut m as *mut i32).cast(),
                            (&mut n as *mut i32).cast(),
                            (&mut k as *mut i32).cast(),
                            (&mut po as *mut i32).cast(),
                        ];
                        this.launch(
                            this.fns.pf_bf16_small_n,
                            1,
                            (b as u32).div_ceil(8),
                            256,
                            &mut args,
                        )?;
                    } else {
                        this.pf_gemm_bf16(
                            bi.ptr,
                            pf_hc_norm,
                            pf_hc_inj_tmp,
                            b_i32,
                            4,
                            Q4_HC_D as i32,
                            0,
                        )?;
                    }
                    (pf_hc_inj_tmp, pf_hc_inj)
                } else {
                    (0, 0)
                };
                match (&hc.mix_down, &hc.mix_up) {
                    (DenseWeight::Bf16(md_buf), DenseWeight::Bf16(mu_buf)) => {
                        let pf_hc_low_bf16 = pf_attn_raw;
                        let _ = pf_hc_low;
                        this.pf_gemm_bf16_ext(
                            md_buf.ptr,
                            pf_hc_norm,
                            0,
                            pf_hc_low_bf16,
                            b_i32,
                            Q4_HC_LOW as i32,
                            Q4_HC_D as i32,
                            1,
                        )?;
                        let mut w_up = mu_buf.ptr;
                        let mut hl_b = pf_hc_low_bf16;
                        let mut hn2 = pf_hc_norm;
                        let mut bi2 = bi_ptr;
                        let mut xo = pf_x;
                        let mut xbo = pf_x_bf16;
                        let mut io = io_ptr;
                        let mut mm = b_i32;
                        let mut a_mix: [*mut c_void; 8] = [
                            (&mut w_up as *mut CUdeviceptr).cast(),
                            (&mut hl_b as *mut CUdeviceptr).cast(),
                            (&mut hn2 as *mut CUdeviceptr).cast(),
                            (&mut bi2 as *mut CUdeviceptr).cast(),
                            (&mut xo as *mut CUdeviceptr).cast(),
                            (&mut xbo as *mut CUdeviceptr).cast(),
                            (&mut io as *mut CUdeviceptr).cast(),
                            (&mut mm as *mut i32).cast(),
                        ];
                        this.launch(
                            this.fns.pf_hc_up_mix4_tc,
                            (Q4_D / 64) as u32,
                            (b as u32).div_ceil(64),
                            128,
                            &mut a_mix,
                        )?;
                    }
                    (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(mu_bq)) => {
                        this.pf_gemm_dense(
                            &hc.mix_down,
                            pf_hc_norm,
                            pf_hc_low,
                            b_i32,
                            Q4_HC_LOW as i32,
                            Q4_HC_D as i32,
                            1,
                        )?;
                        let mut wum = mu_bq.main.ptr;
                        let mut wua = mu_bq.aux.as_ref().map_or(0, |buf| buf.ptr);
                        let mut wus = mu_bq.scales_f16.ptr;
                        let mut hlf = pf_hc_low;
                        let mut hn2 = pf_hc_norm;
                        let mut bi2 = bi_ptr;
                        let mut xo = pf_x;
                        let mut xbo = pf_x_bf16;
                        let mut io = io_ptr;
                        let mut mm = b_i32;
                        let mut fv = mu_bq.fmt.as_kernel_fmt().unwrap_or(0)
                            | if use_bf16_hn_only { 0x100 } else { 0 };
                        let mut a_mix: [*mut c_void; 11] = [
                            (&mut wum as *mut CUdeviceptr).cast(),
                            (&mut wua as *mut CUdeviceptr).cast(),
                            (&mut wus as *mut CUdeviceptr).cast(),
                            (&mut hlf as *mut CUdeviceptr).cast(),
                            (&mut hn2 as *mut CUdeviceptr).cast(),
                            (&mut bi2 as *mut CUdeviceptr).cast(),
                            (&mut xo as *mut CUdeviceptr).cast(),
                            (&mut xbo as *mut CUdeviceptr).cast(),
                            (&mut io as *mut CUdeviceptr).cast(),
                            (&mut mm as *mut i32).cast(),
                            (&mut fv as *mut i32).cast(),
                        ];
                        this.launch(
                            this.fns.pf_hc_up_mix4_bq_tc,
                            (Q4_D / 64) as u32,
                            (b as u32).div_ceil(64),
                            128,
                            &mut a_mix,
                        )?;
                    }
                    _ => return Err("unsupported mixed HyperConnGpu weights in prefill".into()),
                }
                if let Some(pf_ref) = this.pf_scratch.as_ref() {
                    pf_ref.x_bf16_src.set(pf_x);
                    pf_ref.x_q8_src.set(0);
                    pf_ref.x_quant_fmt.set(-1);
                    pf_ref.pf_x_q8_fmt.set(-1);
                }
                Ok(())
            };

            let mut has_prev_branch = false;
            let mut prev_moe_fused = false;
            let mut prev_md_flags = 0;
            let mut prev_sh_out_bf16 = false;
            let schedule = if loop_on {
                crate::loop_adapter::q4::build_q4_loop_schedule(active_passes)
            } else if self.num_layers == Q4_LAYERS {
                crate::loop_adapter::q4::build_q4_loop_schedule(1)
            } else {
                crate::loop_adapter::q4::build_q4_linear_schedule(self.num_layers)
            };
            let (lp_anchor, lp_m_prev, lp_cat, lp_s_hat, lp_rms_a, lp_u, lp_mid128) = if loop_on {
                let ps = self
                    .loop_adapter
                    .as_ref()
                    .and_then(|a| a.prefill_scratch.as_ref())
                    .ok_or("missing loop prefill_scratch")?;
                (
                    ps.anchor.ptr,
                    ps.m_prev.ptr,
                    ps.cat.ptr,
                    ps.s_hat.ptr,
                    ps.rms_a.ptr,
                    ps.u.ptr,
                    ps.mid128.ptr,
                )
            } else {
                (0, 0, 0, 0, 0, 0, 0)
            };

            let chunk_uses_stager = spilled_stager.is_some() && b >= 64;
            for step in &schedule {
                let l = step.physical_layer;
                let p = step.pass_idx;
                if chunk_uses_stager && p == 0 && stage_kickoff_layer == Some(l) {
                    if let (Some(st), Some(&first_sp)) =
                        (spilled_stager.as_mut(), spilled_nvfp4_layers.first())
                    {
                        let slot0 = global_spilled_seq & 1;
                        st.enqueue_gu(first_sp, &self.layers[first_sp].moe, slot0)?;
                        st.enqueue_dn(first_sp, &self.layers[first_sp].moe, slot0)?;
                    }
                }
                if loop_on && p >= 1 && l == crate::loop_adapter::q4::Q4_LOOP_CORE_START {
                    self.run_q4_loop_entry(
                        p, pf_hc, lp_anchor, lp_m_prev, lp_cat, lp_s_hat, lp_rms_a, lp_mid128, b,
                    )?;
                }
                let fold_here = has_prev_branch && self.layers[l].ple.is_some();
                if fold_here {
                    let (br, md, so, sg) = if prev_moe_fused {
                        (0, pf_moe_down_out, pf_sh_out, pf_sh_gate)
                    } else {
                        (pf_branch, 0, 0, 0)
                    };
                    let shared_fmt = if b >= 32 && prev_moe_fused && prev_sh_out_bf16 {
                        0x200
                    } else {
                        0
                    };
                    self.fold_before_ple(
                        pf_hc,
                        br,
                        md,
                        so,
                        sg,
                        pf_hc_inj,
                        pf_hc_flag | prev_md_flags | shared_fmt,
                        b_i32,
                    )?;
                }
                // Layer 1 PLE/Engram 2D token-parallel injection (0 WAR race, 45x faster!)
                if let Some(ple) = &self.layers[l].ple {
                    let _nvtx_ple = crate::nvtx_range!("Qwen4::Prefill::L{:02}::Engram_PLE", l);
                    if !chunk0_ple_uploaded {
                        let pf0 = self.pf_scratch.as_ref().unwrap();
                        gather_ple_slot(
                            &self.sharded,
                            ple,
                            &mut self.ple_prev1,
                            &mut self.ple_prev2,
                            pf0.h_ple_emb[0].host_ptr as *mut f32,
                            pf0.h_tok_ids[0].host_ptr as *mut i32,
                            chunk,
                        )?;
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    pf_ple_emb,
                                    h_ple_cur.cast(),
                                    b * Q4_D * 4,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemcpyHtoDAsync(pf_ple_emb_c0)",
                            )?;
                            check_cu(
                                (self.ctx.api.cuEventRecord)(h2d_ev_cur, self.ctx.compute_stream),
                                "cuEventRecord(pf_h2d_done_c0)",
                            )?;
                        }
                        chunk0_ple_uploaded = true;
                    }
                    // Stage PLE before the attention input is materialized.
                    if b >= 32 {
                        let mut src = pf_ple_emb;
                        let mut dst = pf_qkv;
                        let mut n_f4 = ((b * Q4_D) / 4) as i32;
                        let mut a_cv: [*mut c_void; 3] = [
                            (&mut src as *mut CUdeviceptr).cast(),
                            (&mut dst as *mut CUdeviceptr).cast(),
                            (&mut n_f4 as *mut i32).cast(),
                        ];
                        self.launch_pdl(
                            self.fns.pf_f32_to_bf16_vec,
                            (n_f4 as u32).div_ceil(256),
                            1,
                            256,
                            &mut a_cv,
                        )?;
                        self.pf_gemm_bf16_from_xb(
                            ple.key_proj.ptr,
                            pf_qkv,
                            pf_ple_key,
                            0,
                            b_i32,
                            Q4_HC_D as i32,
                            Q4_D as i32,
                            0,
                        )?;
                        self.pf_gemm_bf16_from_xb(
                            ple.value_proj.ptr,
                            pf_qkv,
                            pf_ple_val,
                            0,
                            b_i32,
                            Q4_D as i32,
                            Q4_D as i32,
                            0,
                        )?;
                    } else {
                        self.pf_gemm_bf16(
                            ple.key_proj.ptr,
                            pf_ple_emb,
                            pf_ple_key,
                            b_i32,
                            Q4_HC_D as i32,
                            Q4_D as i32,
                            0,
                        )?;
                        self.pf_gemm_bf16(
                            ple.value_proj.ptr,
                            pf_ple_emb,
                            pf_ple_val,
                            b_i32,
                            Q4_D as i32,
                            Q4_D as i32,
                            0,
                        )?;
                    }
                    {
                        // pf_a (`[B, 32]`) is dead before Attention -> holds `inv_c [B, 4]`!
                        let mut hc = pf_hc;
                        let mut kg = pf_ple_key;
                        let mut vr = pf_ple_val;
                        let mut nk = ple.norm_key.ptr;
                        let mut nq = ple.norm_query.ptr;
                        let mut ic = pf_a;
                        let mut zc = self.zero_centered | pf_hc_flag;
                        let mut a1: [*mut c_void; 7] = [
                            (&mut hc as *mut CUdeviceptr).cast(),
                            (&mut kg as *mut CUdeviceptr).cast(),
                            (&mut vr as *mut CUdeviceptr).cast(),
                            (&mut nk as *mut CUdeviceptr).cast(),
                            (&mut nq as *mut CUdeviceptr).cast(),
                            (&mut ic as *mut CUdeviceptr).cast(),
                            (&mut zc as *mut i32).cast(),
                        ];
                        self.launch(self.fns.pf_ple_gate_conv, 4, b as u32, 256, &mut a1)?;
                    }
                    if let Some(rw) = ragged {
                        self.prefill_ragged_ple_conv(
                            rw,
                            ple,
                            pf_hc,
                            pf_ple_key,
                            pf_a,
                            pf_hc_bf16_mode,
                            pf_hc_flag,
                        )?;
                    } else {
                        {
                            let mut hc = pf_hc;
                            let mut kg = pf_ple_key;
                            let mut ic = pf_a;
                            let mut nc = ple.norm_conv.ptr;
                            let mut cw = ple.conv_w.ptr;
                            let mut ch = ple.conv_hist4.ptr;
                            let mut sp = start_pos;
                            let mut zc = self.zero_centered | pf_hc_flag;
                            let mut a2: [*mut c_void; 8] = [
                                (&mut hc as *mut CUdeviceptr).cast(),
                                (&mut kg as *mut CUdeviceptr).cast(),
                                (&mut ic as *mut CUdeviceptr).cast(),
                                (&mut nc as *mut CUdeviceptr).cast(),
                                (&mut cw as *mut CUdeviceptr).cast(),
                                (&mut ch as *mut CUdeviceptr).cast(),
                                (&mut sp as *mut i32).cast(),
                                (&mut zc as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_ple_conv_step2, 32, b as u32, 256, &mut a2)?;
                        }
                        if let (Some(local_snap), Some(snap)) =
                            (in_chunk_snap_local, self.align64_snap.as_ref())
                        {
                            let mut kg = pf_ple_key;
                            let mut ch = snap.ple_conv_hist4.ptr;
                            let mut sp = start_pos;
                            let mut bb = local_snap as i32;
                            let mut a3s: [*mut c_void; 4] = [
                                (&mut kg as *mut CUdeviceptr).cast(),
                                (&mut ch as *mut CUdeviceptr).cast(),
                                (&mut sp as *mut i32).cast(),
                                (&mut bb as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_ple_conv_commit, 32, 1, 256, &mut a3s)?;
                        }
                        {
                            let mut kg = pf_ple_key;
                            let mut ch = ple.conv_hist4.ptr;
                            let mut sp = start_pos;
                            let mut bb = b_i32;
                            let mut a3: [*mut c_void; 4] = [
                                (&mut kg as *mut CUdeviceptr).cast(),
                                (&mut ch as *mut CUdeviceptr).cast(),
                                (&mut sp as *mut i32).cast(),
                                (&mut bb as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_ple_conv_commit, 32, 1, 256, &mut a3)?;
                        }
                    }
                }

                {
                    let _nvtx_hc = crate::nvtx_range!("Qwen4::Prefill::L{:02}::HC_Attn", l);
                    let (br_ptr, md_ptr, so_ptr, sg_ptr) = if fold_here {
                        (0, 0, 0, 0)
                    } else if prev_moe_fused {
                        (0, pf_moe_down_out, pf_sh_out, pf_sh_gate)
                    } else if has_prev_branch {
                        (pf_branch, 0, 0, 0)
                    } else {
                        (0, 0, 0, 0)
                    };
                    let ij_ptr = if has_prev_branch && !fold_here {
                        pf_hc_inj
                    } else {
                        0
                    };
                    let attn_x_qfmt = if let Some(w8) = &self.pf_layer_w8[l] {
                        if w8.is_fp8 {
                            3
                        } else {
                            0
                        }
                    } else {
                        match &self.layers[l].attn {
                            AttnLayerGpu::Gdn {
                                in_proj_qkv: DenseWeight::BlockQuant(bq),
                                ..
                            }
                            | AttnLayerGpu::Qsa {
                                q_proj: DenseWeight::BlockQuant(bq),
                                ..
                            } => {
                                if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                                    3
                                } else {
                                    0
                                }
                            }
                            AttnLayerGpu::Gdn {
                                in_proj_qkv: DenseWeight::Q8 { .. },
                                ..
                            }
                            | AttnLayerGpu::Qsa {
                                q_proj: DenseWeight::Q8 { .. },
                                ..
                            } => 0,
                            _ => -1,
                        }
                    };
                    let df2_taps_attn = p == 0 && self.dflash2.is_some() && df2_tail.is_some();
                    let (need_attn_x_f32, need_attn_x_bf16) = if b >= 32 {
                        if let Some(w8) = &self.pf_layer_w8[l] {
                            match &self.layers[l].attn {
                                AttnLayerGpu::Gdn { .. } => (df2_taps_attn, true),
                                AttnLayerGpu::Qsa { index_qk_proj, .. } => (
                                    df2_taps_attn
                                        || (index_qk_proj.is_some() && w8.attn_in_n.3 == 0),
                                    false,
                                ),
                            }
                        } else {
                            (true, true)
                        }
                    } else {
                        (true, true)
                    };
                    run_pf_hc(
                        self,
                        &self.layers[l].attn_hc,
                        self.pf_layer_w8[l]
                            .as_ref()
                            .and_then(|w| w.attn_hc.as_ref().map(|h| (w.is_fp8, h))),
                        br_ptr,
                        md_ptr,
                        so_ptr,
                        sg_ptr,
                        ij_ptr,
                        attn_x_qfmt,
                        need_attn_x_f32,
                        need_attn_x_bf16,
                        prev_moe_fused && prev_sh_out_bf16,
                    )?;
                    if p == 0 {
                        if let (Some(df2), Some((src_r0, cap_rows))) = (&self.dflash2, df2_tail) {
                            df2.maybe_record_layer_tap_mode(
                                l,
                                false,
                                pf_hc,
                                pf_hc_norm,
                                pf_x,
                                src_r0,
                                cap_rows,
                                pf_hc_bf16_mode,
                            )?;
                        }
                    }
                }

                let want_branch_bf16 = !loop_on
                    && b >= 32
                    && self.pf_layer_w8[l]
                        .as_ref()
                        .is_some_and(|w| w.mlp_hc.is_some());
                let snap_gdn = match (
                    in_chunk_snap_local,
                    self.align64_snap.as_ref(),
                    gdn_layer_idx_map[l],
                ) {
                    (Some(local_snap), Some(snap), Some(gi)) if p == 0 => {
                        Some((local_snap, snap.gdn_conv[gi].ptr, snap.gdn_ssm[gi].ptr))
                    }
                    _ => None,
                };
                let branch_is_bf16 = self.prefill_attn_layer_chunk(
                    l,
                    p,
                    b,
                    b_i32,
                    start_pos,
                    pf_x,
                    pf_qkv,
                    pf_qkv_norm,
                    pf_z,
                    pf_a,
                    pf_b,
                    pf_attn_raw,
                    pf_attn_out,
                    pf_q_rot,
                    pf_q_gate,
                    pf_k_tmp,
                    pf_v_tmp,
                    pf_moe_down_out,
                    pf_branch,
                    want_branch_bf16,
                    ragged,
                    snap_gdn,
                )?;

                // Issue `#1348` (`#1262` cross-model rollout): on non-final chunks when MTP/DF2/snap/
                // ragged/loop/calib/stager do not consume final-layer hidden states, break right after
                // L39 QSA attention/KV write (0-ULP bit-exact, skips L39 MoE + shared MLP + HC post).
                if self.hot_env.prefill_early_stop
                    && crate::generated_low_ir::q4_prefill_skip_final_mlp_1348_ir(
                        l as u64,
                        is_last_chunk,
                        self.mtp.is_some(),
                        df2_tail.is_some(),
                        end_of_chunk_snap || in_chunk_snap_local.is_some(),
                        ragged.is_some(),
                        loop_on,
                        self.moe_calib_capture.borrow().is_some(),
                        chunk_uses_stager,
                    )
                {
                    break;
                }

                // MLP HC norm + mix (folding attention branch)
                {
                    let _nvtx_hc = crate::nvtx_range!("Qwen4::Prefill::L{:02}::HC_MLP", l);
                    let mlp_x_qfmt = if let Some(w8) =
                        self.pf_layer_w8[l].as_ref().filter(|w| w.shared.is_some())
                    {
                        if w8.is_fp8 {
                            3
                        } else {
                            0
                        }
                    } else {
                        match &self.layers[l].shared_gate_proj {
                            DenseWeight::BlockQuant(bq) => {
                                if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                                    3
                                } else {
                                    0
                                }
                            }
                            DenseWeight::Q8 { .. } => 0,
                            DenseWeight::Bf16(_) => -1,
                        }
                    };
                    let df2_taps_mlp = p == 0 && self.dflash2.is_some() && df2_tail.is_some();
                    let mlp_up_1t = crate::generated_low_ir::q4_pf_moe_up_1term_1442_ir(
                        self.use_w4a4_1term_prefill,
                        self.hot_env.pf_w4a4_up_1term,
                    );
                    let mlp_can_bf16_x = b >= 32
                        && self.use_mxf4_moe_prefill
                        && mlp_up_1t
                        && matches!(self.layers[l].moe, MoeWeightsGpu::Nvfp4 { .. })
                        && self.pf_layer_w8[l]
                            .as_ref()
                            .is_some_and(|w| w.mlp_hc.is_some() && w.shared.is_some());
                    let calib_on = self.moe_calib_capture.borrow().is_some();
                    let need_mlp_x_f32 = df2_taps_mlp || calib_on || !mlp_can_bf16_x;
                    run_pf_hc(
                        self,
                        &self.layers[l].mlp_hc,
                        self.pf_layer_w8[l]
                            .as_ref()
                            .and_then(|w| w.mlp_hc.as_ref().map(|h| (w.is_fp8, h))),
                        pf_branch,
                        0,
                        0,
                        0,
                        pf_hc_inj,
                        mlp_x_qfmt,
                        need_mlp_x_f32,
                        true,
                        branch_is_bf16,
                    )?;
                    if p == 0 {
                        if let (Some(df2), Some((src_r0, cap_rows))) = (&self.dflash2, df2_tail) {
                            df2.maybe_record_layer_tap_mode(
                                l,
                                true,
                                pf_hc,
                                pf_hc_norm,
                                pf_x,
                                src_r0,
                                cap_rows,
                                pf_hc_bf16_mode,
                            )?;
                        }
                    }
                }

                let moe_tier = if self.layers[l].moe.is_resident() {
                    "Resident"
                } else {
                    "Spilled"
                };
                let _nvtx_moe = crate::nvtx_range!("Qwen4::Prefill::L{:02}::MoE::{}", l, moe_tier);
                // Batched Router + Fused `shared_gate` + Shared Expert (`0` `pf_bf16_small_n` launches!)
                self.pf_gemm_bf16(
                    self.layers[l].router_gate.ptr,
                    pf_x,
                    pf_router_logits,
                    b_i32,
                    Q4_EXP as i32,
                    Q4_D as i32,
                    0,
                )?;
                {
                    let already_have_x_q8 = self
                        .pf_scratch
                        .as_ref()
                        .is_some_and(|pf_ref| pf_ref.pf_x_q8_fmt.get() >= 0);
                    let fuse_r_i8 = b > 1
                        && !already_have_x_q8
                        && matches!(
                            &self.layers[l].shared_gate_proj,
                            DenseWeight::Q8 { .. }
                                | DenseWeight::BlockQuant(dense_quant::BlockQuantGpu {
                                    fmt: dense_quant::Q4DenseFmt::Q8
                                        | dense_quant::Q4DenseFmt::Q6
                                        | dense_quant::Q4DenseFmt::Q4,
                                    ..
                                })
                        );
                    let shgate_use_bf16 = !fuse_r_i8
                        && self
                            .pf_scratch
                            .as_ref()
                            .is_some_and(|pf_ref| pf_ref.x_bf16_src.get() == pf_x);
                    let mut rl = pf_router_logits;
                    let mut ti = pf_top8_ids;
                    let mut tw = pf_top8_w;
                    let mut xf = if shgate_use_bf16 { pf_x_bf16 } else { pf_x };
                    let mut sgw = self.layers[l].shared_gate.ptr;
                    let mut sgo = pf_sh_gate;
                    let mut xq = if fuse_r_i8 { pf_flist_xq } else { 0 };
                    let mut xs = if fuse_r_i8 { pf_flist_xsc } else { 0 };
                    let mut xbf = if shgate_use_bf16 { 1i32 } else { 0i32 };
                    let mut args: [*mut c_void; 9] = [
                        (&mut rl as *mut CUdeviceptr).cast(),
                        (&mut ti as *mut CUdeviceptr).cast(),
                        (&mut tw as *mut CUdeviceptr).cast(),
                        (&mut xf as *mut CUdeviceptr).cast(),
                        (&mut sgw as *mut CUdeviceptr).cast(),
                        (&mut sgo as *mut CUdeviceptr).cast(),
                        (&mut xq as *mut CUdeviceptr).cast(),
                        (&mut xs as *mut CUdeviceptr).cast(),
                        (&mut xbf as *mut i32).cast(),
                    ];
                    self.launch_pdl(
                        self.fns.pf_moe_router_top8_shgate,
                        b as u32,
                        1,
                        256,
                        &mut args,
                    )?;
                    if spilled_stager.is_none() && b < 128 && !self.layers[l].moe.is_resident() {
                        self.prefetch_bevy_router_async(l, pf_top8_ids, b)?;
                    }
                    let _ = self.fns.pf_moe_router_top8;
                    if fuse_r_i8 {
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(pf_x);
                            pf_ref.x_quant_fmt.set(0);
                        }
                    }
                    // Opt-in Per-Expert Hessian-LDLQ-H calibration capture (#622; `None` during normal inference).
                    if p == 0 {
                        if let Some(calib) = self.moe_calib_capture.borrow_mut().as_mut() {
                            self.ctx.sync_compute()?;
                            let mut h_x = vec![0.0f32; b * Q4_D];
                            let mut h_ids = vec![0i32; b * Q4_TOP_K];
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoH_v2)(
                                        h_x.as_mut_ptr().cast(),
                                        pf_x,
                                        b * Q4_D * 4,
                                    ),
                                    "DtoH(q4 calib pf_x)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoH_v2)(
                                        h_ids.as_mut_ptr().cast(),
                                        pf_top8_ids,
                                        b * Q4_TOP_K * 4,
                                    ),
                                    "DtoH(q4 calib pf_top8_ids)",
                                )?;
                            }
                            if let Some(layer_buf) = calib.layers.get_mut(l) {
                                layer_buf.n_tokens += b;
                                layer_buf.x_bf16.reserve(b * Q4_D);
                                for &v in &h_x {
                                    let bits = v.to_bits();
                                    let lsb = (bits >> 16) & 1;
                                    let rounded = bits.wrapping_add(0x7fff + lsb);
                                    layer_buf.x_bf16.push((rounded >> 16) as u16);
                                }
                                layer_buf.topk_ids.reserve(b * Q4_TOP_K);
                                for &id in &h_ids {
                                    layer_buf
                                        .topk_ids
                                        .push(id.clamp(0, (Q4_EXP - 1) as i32) as u16);
                                }
                            }
                        }
                    }
                }

                let next_hc_fuses_norm = if l + 1 < self.layers.len() {
                    self.pf_layer_w8[l + 1]
                        .as_ref()
                        .is_some_and(|w| w.attn_hc.is_some())
                        || matches!(
                            (
                                &self.layers[l + 1].attn_hc.mix_down,
                                &self.layers[l + 1].attn_hc.mix_up,
                            ),
                            (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(_))
                        )
                } else {
                    self.pf_final_hc_w8.is_some()
                        || matches!(
                            (&self.final_hc.mix_down, &self.final_hc.mix_up),
                            (DenseWeight::BlockQuant(_), DenseWeight::BlockQuant(_))
                        )
                };
                let emit_sh_bf16 = !loop_on
                    && b >= 32
                    && next_hc_fuses_norm
                    && !matches!(self.layers[l].moe, MoeWeightsGpu::Bf16 { .. });
                prev_sh_out_bf16 = false;
                let mut x_nvfp4_shared_ready = false;
                let used_fused_shared_w8 = if self.pf_try_shared_nvfp4(
                    l,
                    b,
                    pf_x,
                    pf_x_bf16,
                    pf_qkv,
                    pf_sh_g,
                    pf_sh_u,
                    pf_flist_xq,
                    pf_flist_xsc,
                    pf_sh_out,
                    emit_sh_bf16,
                )? {
                    x_nvfp4_shared_ready = true;
                    prev_sh_out_bf16 = emit_sh_bf16;
                    true
                } else if let Some((is_fp8_sh, sh)) = self.pf_layer_w8[l]
                    .as_ref()
                    .and_then(|w| w.shared.as_ref().map(|s| (w.is_fp8, s)))
                    .filter(|(is_fp8_sh, _)| {
                        b >= 32
                            && self.pf_scratch.as_ref().is_some_and(|pf_ref| {
                                pf_ref.pf_x_q8_fmt.get() == if *is_fp8_sh { 3 } else { 0 }
                            })
                    })
                {
                    let mut wgi = sh.g_w.ptr;
                    let mut wgs = sh.g_sc.ptr;
                    let mut wui = sh.u_w.ptr;
                    let mut wus = sh.u_sc.ptr;
                    let mut xq = pf_x_q8;
                    let mut xs = pf_x_sc;
                    let mut mq = pf_flist_xq;
                    let mut ms = pf_flist_xsc;
                    let mut mv = b_i32;
                    let mut qf = if is_fp8_sh { 0x103i32 } else { 0i32 };
                    let mut args: [*mut c_void; 10] = [
                        (&mut wgi as *mut CUdeviceptr).cast(),
                        (&mut wgs as *mut CUdeviceptr).cast(),
                        (&mut wui as *mut CUdeviceptr).cast(),
                        (&mut wus as *mut CUdeviceptr).cast(),
                        (&mut xq as *mut CUdeviceptr).cast(),
                        (&mut xs as *mut CUdeviceptr).cast(),
                        (&mut mq as *mut CUdeviceptr).cast(),
                        (&mut ms as *mut CUdeviceptr).cast(),
                        (&mut mv as *mut i32).cast(),
                        (&mut qf as *mut i32).cast(),
                    ];
                    self.launch_pdl_dyn(
                        self.fns.pf_shared_gate_up_swiglu_w8a8,
                        4,
                        (b as u32).div_ceil(64),
                        256,
                        51_712,
                        false,
                        &mut args,
                    )?;
                    self.pf_launch_w8a8_streamk(
                        sh.d_w.ptr,
                        sh.d_sc.ptr,
                        pf_flist_xq,
                        pf_flist_xsc,
                        pf_sh_out,
                        0,
                        0,
                        0,
                        b_i32,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        0,
                        0,
                        0,
                        1,
                        (if is_fp8_sh { 0x100 } else { 0 })
                            | (if emit_sh_bf16 { 0x200 } else { 0 }),
                    )?;
                    prev_sh_out_bf16 = emit_sh_bf16;
                    true
                } else {
                    match (
                        &self.layers[l].shared_gate_proj,
                        &self.layers[l].shared_up_proj,
                        &self.layers[l].shared_down_proj,
                    ) {
                        (
                            DenseWeight::BlockQuant(bq_g),
                            DenseWeight::BlockQuant(bq_u),
                            sh_dn_other,
                        ) if b >= 32
                            && bq_g.fmt == dense_quant::Q4DenseFmt::Q8
                            && bq_u.fmt == dense_quant::Q4DenseFmt::Q8
                            && self
                                .pf_scratch
                                .as_ref()
                                .is_some_and(|pf_ref| pf_ref.pf_x_q8_fmt.get() == 0)
                            && !matches!(sh_dn_other, DenseWeight::Bf16(_)) =>
                        {
                            let sh_qfmt = match sh_dn_other {
                                DenseWeight::BlockQuant(bq_d)
                                    if bq_d.fmt == dense_quant::Q4DenseFmt::Fp8 =>
                                {
                                    3i32
                                }
                                _ => 0i32,
                            };
                            let mut wgi = bq_g.main.ptr;
                            let mut wgs = bq_g.scales_f16.ptr;
                            let mut wui = bq_u.main.ptr;
                            let mut wus = bq_u.scales_f16.ptr;
                            let mut xq = pf_x_q8;
                            let mut xs = pf_x_sc;
                            let mut mq = pf_flist_xq;
                            let mut ms = pf_flist_xsc;
                            let mut mv = b_i32;
                            let mut qf = sh_qfmt;
                            let mut args: [*mut c_void; 10] = [
                                (&mut wgi as *mut CUdeviceptr).cast(),
                                (&mut wgs as *mut CUdeviceptr).cast(),
                                (&mut wui as *mut CUdeviceptr).cast(),
                                (&mut wus as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut mq as *mut CUdeviceptr).cast(),
                                (&mut ms as *mut CUdeviceptr).cast(),
                                (&mut mv as *mut i32).cast(),
                                (&mut qf as *mut i32).cast(),
                            ];
                            self.launch_pdl_dyn(
                                self.fns.pf_shared_gate_up_swiglu_w8a8,
                                4,
                                (b as u32).div_ceil(64),
                                256,
                                51_712,
                                false,
                                &mut args,
                            )?;
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                pf_ref.x_q8_src.set(pf_sh_mid);
                                pf_ref.x_quant_fmt.set(sh_qfmt);
                            }
                            self.pf_gemm_dense(
                                sh_dn_other,
                                pf_sh_mid,
                                pf_sh_out,
                                b_i32,
                                Q4_D as i32,
                                Q4_MOE_FF as i32,
                                0,
                            )?;
                            true
                        }
                        _ => false,
                    }
                };
                if !used_fused_shared_w8 {
                    self.pf_gemm_dense(
                        &self.layers[l].shared_gate_proj,
                        pf_x,
                        pf_sh_g,
                        b_i32,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    self.pf_gemm_dense(
                        &self.layers[l].shared_up_proj,
                        pf_x,
                        pf_sh_u,
                        b_i32,
                        Q4_MOE_FF as i32,
                        Q4_D as i32,
                        0,
                    )?;
                    match &self.layers[l].shared_down_proj {
                        DenseWeight::Bf16(sh_dn_buf) => {
                            let mut g = pf_sh_g;
                            let mut u = pf_sh_u;
                            let mut o_null: CUdeviceptr = 0;
                            let mut ob = pf_attn_raw;
                            let mut oq_null: CUdeviceptr = 0;
                            let mut osc_null: CUdeviceptr = 0;
                            let mut qf = -1i32;
                            let mut args: [*mut c_void; 7] = [
                                (&mut g as *mut CUdeviceptr).cast(),
                                (&mut u as *mut CUdeviceptr).cast(),
                                (&mut o_null as *mut CUdeviceptr).cast(),
                                (&mut ob as *mut CUdeviceptr).cast(),
                                (&mut oq_null as *mut CUdeviceptr).cast(),
                                (&mut osc_null as *mut CUdeviceptr).cast(),
                                (&mut qf as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_shared_swiglu, 1, b as u32, 128, &mut args)?;
                            self.pf_gemm_bf16_from_xb(
                                sh_dn_buf.ptr,
                                pf_attn_raw,
                                pf_sh_out,
                                0,
                                b_i32,
                                Q4_D as i32,
                                Q4_MOE_FF as i32,
                                0,
                            )?;
                        }
                        sh_dn_other => {
                            let sh_qfmt = match sh_dn_other {
                                DenseWeight::BlockQuant(bq) => {
                                    if bq.fmt == dense_quant::Q4DenseFmt::Fp8 {
                                        3i32
                                    } else {
                                        0i32
                                    }
                                }
                                DenseWeight::Q8 { .. } => 0i32,
                                DenseWeight::Bf16(_) => -1i32,
                            };
                            let can_fuse_sh_q = sh_qfmt >= 0 && b >= 32;
                            let mut g = pf_sh_g;
                            let mut u = pf_sh_u;
                            let mut o = if can_fuse_sh_q { 0 } else { pf_sh_mid };
                            let mut ob_null: CUdeviceptr = 0;
                            let mut oq = if can_fuse_sh_q { pf_flist_xq } else { 0 };
                            let mut osc = if can_fuse_sh_q { pf_flist_xsc } else { 0 };
                            let mut qf = if can_fuse_sh_q { sh_qfmt } else { -1 };
                            let mut args: [*mut c_void; 7] = [
                                (&mut g as *mut CUdeviceptr).cast(),
                                (&mut u as *mut CUdeviceptr).cast(),
                                (&mut o as *mut CUdeviceptr).cast(),
                                (&mut ob_null as *mut CUdeviceptr).cast(),
                                (&mut oq as *mut CUdeviceptr).cast(),
                                (&mut osc as *mut CUdeviceptr).cast(),
                                (&mut qf as *mut i32).cast(),
                            ];
                            self.launch(self.fns.pf_shared_swiglu, 1, b as u32, 128, &mut args)?;
                            if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                if can_fuse_sh_q {
                                    pf_ref.x_q8_src.set(pf_sh_mid);
                                    pf_ref.x_quant_fmt.set(sh_qfmt);
                                } else {
                                    pf_ref.x_q8_src.set(0);
                                    pf_ref.x_quant_fmt.set(-1);
                                }
                            }
                            self.pf_gemm_dense(
                                sh_dn_other,
                                pf_sh_mid,
                                pf_sh_out,
                                b_i32,
                                Q4_D as i32,
                                Q4_MOE_FF as i32,
                                0,
                            )?;
                        }
                    }
                }

                let up_tile_slots = b.div_ceil(8).clamp(16, 256) as u32;
                let down_tile_slots = b.div_ceil(32).clamp(16, 128) as u32;
                let nvfp4_max_u128 = ((b * Q4_TOP_K).div_ceil(128) + Q4_EXP).min(768) as u32;
                let nvfp4_up_slots = nvfp4_max_u128;
                let nvfp4_down_slots = nvfp4_max_u128;

                // Batched / Grouped Blackwell Tensor Core MoE (Official FP8 / NVFP4 / BF16 / FLIST-v2)
                prev_md_flags = 0;
                match &self.layers[l].moe {
                    MoeWeightsGpu::Fp8 {
                        gate_up,
                        gate_up_sc,
                        down,
                        down_sc,
                    } => {
                        self.pf_launch_moe_group_sort(
                            pf_top8_ids,
                            pf_exp_offsets,
                            pf_exp_tok_idx,
                            pf_exp_slot_idx,
                            pf_moe_mid,
                            b,
                        )?;
                        // Quantize `pf_x [B, 2048]` -> `pf_x_bf16 (E4M3) [B, 2048]` + `pf_flist_xsc [B, 16]`
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_bf16_src.set(0);
                            pf_ref.x_q8_src.set(0);
                        }
                        {
                            let mut xi = pf_x;
                            let mut xq = pf_x_bf16;
                            let mut xs = pf_flist_xsc;
                            let mut cols = Q4_D as i32;
                            let mut args: [*mut c_void; 4] = [
                                (&mut xi as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.pf_quant_act_fp8_blk128,
                                (Q4_D / 128) as u32,
                                b as u32,
                                32,
                                &mut args,
                            )?;
                        }
                        // Native `mxf8f6f4` FP8 Tensor Core Grouped Up+Gate+SwiGLU
                        {
                            let mut gu = gate_up.dev_ptr();
                            let mut gusc = gate_up_sc.dev_ptr();
                            let mut xq = pf_x_bf16;
                            let mut xs = pf_flist_xsc;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut mid = pf_moe_mid;
                            let mut args: [*mut c_void; 8] = [
                                (&mut gu as *mut CUdeviceptr).cast(),
                                (&mut gusc as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xs as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_fp8_up_grouped,
                                (Q4_MOE_FF / 64) as u32,
                                up_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        // Quantize `pf_moe_mid [B*8, 512]` -> `pf_x_bf16 (E4M3) [B*8, 512]` + `pf_flist_xsc [B*8, 4]`
                        {
                            let mut mi = pf_moe_mid;
                            let mut mq = pf_x_bf16;
                            let mut ms = pf_flist_xsc;
                            let mut cols = Q4_MOE_FF as i32;
                            let mut args: [*mut c_void; 4] = [
                                (&mut mi as *mut CUdeviceptr).cast(),
                                (&mut mq as *mut CUdeviceptr).cast(),
                                (&mut ms as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.pf_quant_act_fp8_blk128,
                                (Q4_MOE_FF / 128) as u32,
                                (b * Q4_TOP_K) as u32,
                                32,
                                &mut args,
                            )?;
                        }
                        // Native `mxf8f6f4` FP8 Tensor Core Grouped Down
                        {
                            let mut dn = down.dev_ptr();
                            let mut dnsc = down_sc.dev_ptr();
                            let mut mq = pf_x_bf16;
                            let mut ms = pf_flist_xsc;
                            let mut tw = pf_top8_w;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut bo = pf_moe_down_out;
                            let mut args: [*mut c_void; 9] = [
                                (&mut dn as *mut CUdeviceptr).cast(),
                                (&mut dnsc as *mut CUdeviceptr).cast(),
                                (&mut mq as *mut CUdeviceptr).cast(),
                                (&mut ms as *mut CUdeviceptr).cast(),
                                (&mut tw as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_fp8_down_grouped,
                                (Q4_D / 64) as u32,
                                down_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        prev_moe_fused = true;
                    }
                    MoeWeightsGpu::Nvfp4 {
                        gate_up,
                        gate_up_sc,
                        gate_up_sc2,
                        down,
                        down_sc,
                        down_sc2,
                    } => {
                        self.pf_launch_moe_group_sort(
                            pf_top8_ids,
                            pf_exp_offsets,
                            pf_exp_tok_idx,
                            pf_exp_slot_idx,
                            pf_moe_mid,
                            b,
                        )?;
                        if self.use_mxf4_moe_prefill {
                            // Persistent Expert-Major `BM_tok = 64` `cp.async.cg` Grouped MoE (`#530` Pillar 2):
                            let up_1t = crate::generated_low_ir::q4_pf_moe_up_1term_1442_ir(
                                self.use_w4a4_1term_prefill,
                                self.hot_env.pf_w4a4_up_1term,
                            );
                            let is_2t_up = !up_1t;
                            let is_2t_dn = !self.use_w4a4_1term_prefill;
                            let mut is_2t_up_i32 = if is_2t_up { 1i32 } else { 0i32 };
                            let mut is_2t_dn_i32 = if is_2t_dn { 1i32 } else { 0i32 };
                            let (x_codes, x_sc, x_gs) = if is_2t_up {
                                (
                                    pf_qkv,
                                    pf_qkv + (2048 * b) as u64,
                                    pf_qkv + (2304 * b) as u64,
                                )
                            } else {
                                (
                                    pf_qkv,
                                    pf_qkv + (1024 * b) as u64,
                                    pf_qkv + (1152 * b) as u64,
                                )
                            };
                            let (mid_codes, mid_sc, mid_gs) = if is_2t_dn {
                                (
                                    pf_qkv_norm,
                                    pf_qkv_norm + (4096 * b) as u64,
                                    pf_qkv_norm + (4608 * b) as u64,
                                )
                            } else {
                                (
                                    pf_qkv_norm,
                                    pf_qkv_norm + (2048 * b) as u64,
                                    pf_qkv_norm + (2304 * b) as u64,
                                )
                            };
                            let est_u512 = ((b * Q4_TOP_K).div_ceil(512) + Q4_EXP / 2) as u32;
                            let up_p_ctas = (est_u512 * 8).min(self.sm_count).max(1);
                            let dn_p_ctas =
                                (est_u512 * 16).min(self.sm_count.saturating_mul(2)).max(1);
                            let quant_up_fn = if is_2t_up {
                                self.fns.pf_quant_nvfp4_2term
                            } else {
                                self.fns.pf_quant_nvfp4_1term
                            };
                            let quant_dn_fn = if is_2t_dn {
                                self.fns.pf_quant_nvfp4_2term
                            } else {
                                self.fns.pf_quant_nvfp4_1term
                            };
                            let _ = (
                                self.fns.pf_moe_nvfp4_up_mxf4,
                                self.fns.pf_moe_nvfp4_down_mxf4,
                            );
                            if !x_nvfp4_shared_ready || is_2t_up {
                                let quant_up_bf16 = !is_2t_up
                                    && self
                                        .pf_scratch
                                        .as_ref()
                                        .is_some_and(|pf_ref| pf_ref.x_bf16_src.get() == pf_x);
                                let mut sp = if quant_up_bf16 { pf_x_bf16 } else { pf_x };
                                let mut oc = x_codes;
                                let mut os = x_sc;
                                let mut og = x_gs;
                                let mut nr = b as i32;
                                let mut cl = Q4_D as i32;
                                let mut bf = if quant_up_bf16 { 1i32 } else { 0i32 };
                                let mut args: [*mut c_void; 7] = [
                                    (&mut sp as *mut CUdeviceptr).cast(),
                                    (&mut oc as *mut CUdeviceptr).cast(),
                                    (&mut os as *mut CUdeviceptr).cast(),
                                    (&mut og as *mut CUdeviceptr).cast(),
                                    (&mut nr as *mut i32).cast(),
                                    (&mut cl as *mut i32).cast(),
                                    (&mut bf as *mut i32).cast(),
                                ];
                                self.launch_pdl(quant_up_fn, b as u32, 1, 128, &mut args)?;
                            }
                            let staged_slot = if chunk_uses_stager
                                && !gate_up.is_vram()
                                && spilled_layer_pos[l].is_some()
                            {
                                let sp_idx = spilled_layer_pos[l].unwrap();
                                let cur_slot = global_spilled_seq & 1;
                                Some((sp_idx, cur_slot))
                            } else {
                                None
                            };
                            if let (Some(st), Some((_, cur_slot))) =
                                (spilled_stager.as_ref(), staged_slot)
                            {
                                st.wait_gu_ready(cur_slot)?;
                            }
                            let u_lut = if spilled_stager.is_none() && b < 128 && !gate_up.is_vram()
                            {
                                self.prepare_unified_pf_slots(l, pf_top8_ids, b)?
                            } else {
                                None
                            };
                            let dual_stager_ptrs = match (spilled_stager.as_ref(), staged_slot) {
                                (Some(st), Some(_)) => st.dual_layer_ptrs(l),
                                _ => None,
                            };
                            {
                                let mut xc = x_codes;
                                let mut xs = x_sc;
                                let mut xg = x_gs;
                                let mut eo = pf_exp_offsets;
                                let mut et = pf_exp_tok_idx;
                                let mut es = pf_exp_slot_idx;
                                let mut mb = pf_moe_mid;
                                if let (Some(st), Some((pool_p, mut lut_p))) =
                                    (spilled_stager.as_ref(), dual_stager_ptrs)
                                {
                                    let mut gu = pool_p.gu;
                                    let mut gusc = pool_p.gusc;
                                    let mut gusc2 = pool_p.gusc2;
                                    let mut alt_gu = st.gu.ptr;
                                    let mut alt_gusc = st.gu_sc.ptr;
                                    let mut alt_gusc2 = st.gu_sc2.ptr;
                                    let mut args: [*mut c_void; 15] = [
                                        (&mut gu as *mut CUdeviceptr).cast(),
                                        (&mut gusc as *mut CUdeviceptr).cast(),
                                        (&mut gusc2 as *mut CUdeviceptr).cast(),
                                        (&mut xc as *mut CUdeviceptr).cast(),
                                        (&mut xs as *mut CUdeviceptr).cast(),
                                        (&mut xg as *mut CUdeviceptr).cast(),
                                        (&mut eo as *mut CUdeviceptr).cast(),
                                        (&mut et as *mut CUdeviceptr).cast(),
                                        (&mut es as *mut CUdeviceptr).cast(),
                                        (&mut mb as *mut CUdeviceptr).cast(),
                                        (&mut is_2t_up_i32 as *mut i32).cast(),
                                        (&mut lut_p as *mut CUdeviceptr).cast(),
                                        (&mut alt_gu as *mut CUdeviceptr).cast(),
                                        (&mut alt_gusc as *mut CUdeviceptr).cast(),
                                        (&mut alt_gusc2 as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl_dyn(
                                        self.fns.pf_moe_nvfp4_up_w4a4_bm64_dual_1664b,
                                        up_p_ctas,
                                        1,
                                        512,
                                        55_296,
                                        false,
                                        &mut args,
                                    )?;
                                } else {
                                    let (mut gu, mut gusc, mut gusc2) = if let (Some(st), Some(_)) =
                                        (spilled_stager.as_ref(), staged_slot)
                                    {
                                        (st.gu.ptr, st.gu_sc.ptr, st.gu_sc2.ptr)
                                    } else if let Some(u) = u_lut {
                                        (u.gu, u.gusc, u.gusc2)
                                    } else {
                                        (
                                            gate_up.dev_ptr(),
                                            gate_up_sc.dev_ptr(),
                                            gate_up_sc2.dev_ptr(),
                                        )
                                    };
                                    let mut lut = u_lut.map_or(0, |u| u.lut);
                                    let mut args: [*mut c_void; 12] = [
                                        (&mut gu as *mut CUdeviceptr).cast(),
                                        (&mut gusc as *mut CUdeviceptr).cast(),
                                        (&mut gusc2 as *mut CUdeviceptr).cast(),
                                        (&mut xc as *mut CUdeviceptr).cast(),
                                        (&mut xs as *mut CUdeviceptr).cast(),
                                        (&mut xg as *mut CUdeviceptr).cast(),
                                        (&mut eo as *mut CUdeviceptr).cast(),
                                        (&mut et as *mut CUdeviceptr).cast(),
                                        (&mut es as *mut CUdeviceptr).cast(),
                                        (&mut mb as *mut CUdeviceptr).cast(),
                                        (&mut is_2t_up_i32 as *mut i32).cast(),
                                        (&mut lut as *mut CUdeviceptr).cast(),
                                    ];
                                    if let Some(u) = u_lut {
                                        u.wait_gu(&self.ctx)?;
                                    }
                                    self.launch_pdl_dyn(
                                        self.fns.pf_moe_nvfp4_up_w4a4_bm64,
                                        up_p_ctas,
                                        1,
                                        512,
                                        55_296,
                                        false,
                                        &mut args,
                                    )?;
                                }
                            }
                            if let (Some(st), Some((sp_idx, cur_slot))) =
                                (spilled_stager.as_mut(), staged_slot)
                            {
                                st.record_gu_free(cur_slot)?;
                                if let Some(&nxt_l) = spilled_nvfp4_layers.get(sp_idx + 1) {
                                    st.enqueue_gu(nxt_l, &self.layers[nxt_l].moe, cur_slot ^ 1)?;
                                }
                            }
                            {
                                let n_pairs = (b * Q4_TOP_K) as i32;
                                let mut sp = pf_moe_mid;
                                let mut oc = mid_codes;
                                let mut os = mid_sc;
                                let mut og = mid_gs;
                                let mut nr = n_pairs;
                                let mut cl = Q4_MOE_FF as i32;
                                let mut bf = 1i32;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut sp as *mut CUdeviceptr).cast(),
                                    (&mut oc as *mut CUdeviceptr).cast(),
                                    (&mut os as *mut CUdeviceptr).cast(),
                                    (&mut og as *mut CUdeviceptr).cast(),
                                    (&mut nr as *mut i32).cast(),
                                    (&mut cl as *mut i32).cast(),
                                    (&mut bf as *mut i32).cast(),
                                ];
                                self.launch_pdl(
                                    quant_dn_fn,
                                    (n_pairs as u32).div_ceil(4),
                                    1,
                                    128,
                                    &mut args,
                                )?;
                            }
                            if let (Some(st), Some((_, cur_slot))) =
                                (spilled_stager.as_ref(), staged_slot)
                            {
                                st.wait_dn_ready(cur_slot)?;
                            } else if let Some(u) = u_lut {
                                u.wait_dn(&self.ctx)?;
                            }
                            {
                                let mut mc = mid_codes;
                                let mut ms = mid_sc;
                                let mut mg = mid_gs;
                                let mut tw = pf_top8_w;
                                let mut eo = pf_exp_offsets;
                                let mut et = pf_exp_tok_idx;
                                let mut es = pf_exp_slot_idx;
                                let mut bo = pf_moe_down_out;
                                let (mut bsc, flags) = pf_down_storage(
                                    pf_moe_down_out,
                                    b,
                                    loop_on,
                                    next_hc_fuses_norm,
                                    0x100,
                                );
                                prev_md_flags = flags;
                                if let (Some(st), Some((pool_p, mut lut_p))) =
                                    (spilled_stager.as_ref(), dual_stager_ptrs)
                                {
                                    let mut dn = pool_p.dn;
                                    let mut dnsc = pool_p.dnsc;
                                    let mut dnsc2 = pool_p.dnsc2;
                                    let mut alt_dn = st.dn.ptr;
                                    let mut alt_dnsc = st.dn_sc.ptr;
                                    let mut alt_dnsc2 = st.dn_sc2.ptr;
                                    let mut args: [*mut c_void; 17] = [
                                        (&mut dn as *mut CUdeviceptr).cast(),
                                        (&mut dnsc as *mut CUdeviceptr).cast(),
                                        (&mut dnsc2 as *mut CUdeviceptr).cast(),
                                        (&mut mc as *mut CUdeviceptr).cast(),
                                        (&mut ms as *mut CUdeviceptr).cast(),
                                        (&mut mg as *mut CUdeviceptr).cast(),
                                        (&mut tw as *mut CUdeviceptr).cast(),
                                        (&mut eo as *mut CUdeviceptr).cast(),
                                        (&mut et as *mut CUdeviceptr).cast(),
                                        (&mut es as *mut CUdeviceptr).cast(),
                                        (&mut bo as *mut CUdeviceptr).cast(),
                                        (&mut is_2t_dn_i32 as *mut i32).cast(),
                                        (&mut bsc as *mut CUdeviceptr).cast(),
                                        (&mut lut_p as *mut CUdeviceptr).cast(),
                                        (&mut alt_dn as *mut CUdeviceptr).cast(),
                                        (&mut alt_dnsc as *mut CUdeviceptr).cast(),
                                        (&mut alt_dnsc2 as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.fns.pf_moe_nvfp4_down_w4a4_bm64_dual_1664b,
                                        dn_p_ctas,
                                        1,
                                        256,
                                        &mut args,
                                    )?;
                                } else {
                                    let (mut dn, mut dnsc, mut dnsc2) = if let (Some(st), Some(_)) =
                                        (spilled_stager.as_ref(), staged_slot)
                                    {
                                        (st.dn.ptr, st.dn_sc.ptr, st.dn_sc2.ptr)
                                    } else if let Some(u) = u_lut {
                                        (u.dn, u.dnsc, u.dnsc2)
                                    } else {
                                        (down.dev_ptr(), down_sc.dev_ptr(), down_sc2.dev_ptr())
                                    };
                                    let mut lut = u_lut.map_or(0, |u| u.lut);
                                    let mut args: [*mut c_void; 14] = [
                                        (&mut dn as *mut CUdeviceptr).cast(),
                                        (&mut dnsc as *mut CUdeviceptr).cast(),
                                        (&mut dnsc2 as *mut CUdeviceptr).cast(),
                                        (&mut mc as *mut CUdeviceptr).cast(),
                                        (&mut ms as *mut CUdeviceptr).cast(),
                                        (&mut mg as *mut CUdeviceptr).cast(),
                                        (&mut tw as *mut CUdeviceptr).cast(),
                                        (&mut eo as *mut CUdeviceptr).cast(),
                                        (&mut et as *mut CUdeviceptr).cast(),
                                        (&mut es as *mut CUdeviceptr).cast(),
                                        (&mut bo as *mut CUdeviceptr).cast(),
                                        (&mut is_2t_dn_i32 as *mut i32).cast(),
                                        (&mut bsc as *mut CUdeviceptr).cast(),
                                        (&mut lut as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_pdl(
                                        self.fns.pf_moe_nvfp4_down_w4a4_bm64,
                                        dn_p_ctas,
                                        1,
                                        256,
                                        &mut args,
                                    )?;
                                }
                            }
                            if let (Some(st), Some((sp_idx, cur_slot))) =
                                (spilled_stager.as_mut(), staged_slot)
                            {
                                st.record_dn_free(cur_slot)?;
                                if let Some(&nxt_l) = spilled_nvfp4_layers.get(sp_idx + 1) {
                                    st.enqueue_dn(nxt_l, &self.layers[nxt_l].moe, cur_slot ^ 1)?;
                                }
                                global_spilled_seq += 1;
                            }
                            let _ = (nvfp4_up_slots, nvfp4_down_slots);
                        } else {
                            if self
                                .pf_scratch
                                .as_ref()
                                .is_none_or(|pf_ref| pf_ref.x_bf16_src.get() != pf_x)
                            {
                                let mut src = pf_x;
                                let mut dst = pf_x_bf16;
                                let mut n_f4 = ((b * Q4_D) / 4) as i32;
                                let mut a_cv: [*mut c_void; 3] = [
                                    (&mut src as *mut CUdeviceptr).cast(),
                                    (&mut dst as *mut CUdeviceptr).cast(),
                                    (&mut n_f4 as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_f32_to_bf16_vec,
                                    (n_f4 as u32).div_ceil(256),
                                    1,
                                    256,
                                    &mut a_cv,
                                )?;
                                if let Some(pf_ref) = self.pf_scratch.as_ref() {
                                    pf_ref.x_bf16_src.set(pf_x);
                                }
                            }
                            {
                                // `up_grouped` writes `mid_bf16` directly into `pf_moe_mid` (no overlap with `pf_x_bf16`!)
                                let mut gu = gate_up.dev_ptr();
                                let mut gusc = gate_up_sc.dev_ptr();
                                let mut gusc2 = gate_up_sc2.dev_ptr();
                                let mut xb = pf_x_bf16;
                                let mut eo = pf_exp_offsets;
                                let mut et = pf_exp_tok_idx;
                                let mut es = pf_exp_slot_idx;
                                let mut mb = pf_moe_mid;
                                let mut args: [*mut c_void; 8] = [
                                    (&mut gu as *mut CUdeviceptr).cast(),
                                    (&mut gusc as *mut CUdeviceptr).cast(),
                                    (&mut gusc2 as *mut CUdeviceptr).cast(),
                                    (&mut xb as *mut CUdeviceptr).cast(),
                                    (&mut eo as *mut CUdeviceptr).cast(),
                                    (&mut et as *mut CUdeviceptr).cast(),
                                    (&mut es as *mut CUdeviceptr).cast(),
                                    (&mut mb as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_moe_nvfp4_up_grouped,
                                    (Q4_MOE_FF / 64) as u32,
                                    nvfp4_up_slots,
                                    256,
                                    &mut args,
                                )?;
                            }
                            {
                                let mut dn = down.dev_ptr();
                                let mut dnsc = down_sc.dev_ptr();
                                let mut dnsc2 = down_sc2.dev_ptr();
                                let mut mb = pf_moe_mid;
                                let mut tw = pf_top8_w;
                                let mut eo = pf_exp_offsets;
                                let mut et = pf_exp_tok_idx;
                                let mut es = pf_exp_slot_idx;
                                let mut bo = pf_moe_down_out;
                                let mut args: [*mut c_void; 9] = [
                                    (&mut dn as *mut CUdeviceptr).cast(),
                                    (&mut dnsc as *mut CUdeviceptr).cast(),
                                    (&mut dnsc2 as *mut CUdeviceptr).cast(),
                                    (&mut mb as *mut CUdeviceptr).cast(),
                                    (&mut tw as *mut CUdeviceptr).cast(),
                                    (&mut eo as *mut CUdeviceptr).cast(),
                                    (&mut et as *mut CUdeviceptr).cast(),
                                    (&mut es as *mut CUdeviceptr).cast(),
                                    (&mut bo as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.pf_moe_nvfp4_down_grouped,
                                    (Q4_D / 64) as u32,
                                    nvfp4_down_slots,
                                    256,
                                    &mut args,
                                )?;
                            }
                        }
                        prev_moe_fused = true;
                    }
                    MoeWeightsGpu::Bf16 { gate_up, down } => {
                        {
                            let mut gu = gate_up.dev_ptr();
                            let mut x = pf_x;
                            let mut ti = pf_top8_ids;
                            let mut mid = pf_moe_mid;
                            let mut args: [*mut c_void; 4] = [
                                (&mut gu as *mut CUdeviceptr).cast(),
                                (&mut x as *mut CUdeviceptr).cast(),
                                (&mut ti as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_bf16_up_swiglu,
                                (Q4_MOE_FF / 8) as u32,
                                (b * Q4_TOP_K) as u32,
                                256,
                                &mut args,
                            )?;
                        }
                        {
                            let mut dn = down.dev_ptr();
                            let mut mid = pf_moe_mid;
                            let mut ti = pf_top8_ids;
                            let mut tw = pf_top8_w;
                            let mut so = pf_sh_out;
                            let mut sg = pf_sh_gate;
                            let mut bo = pf_branch;
                            let mut args: [*mut c_void; 7] = [
                                (&mut dn as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                                (&mut ti as *mut CUdeviceptr).cast(),
                                (&mut tw as *mut CUdeviceptr).cast(),
                                (&mut so as *mut CUdeviceptr).cast(),
                                (&mut sg as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.pf_moe_bf16_down_reduce,
                                (Q4_D / 8) as u32,
                                b as u32,
                                256,
                                &mut args,
                            )?;
                        }
                        prev_moe_fused = false;
                    }
                    MoeWeightsGpu::Flist {
                        w13_codes,
                        w13_u8_scales,
                        w13_row_scales,
                        w13_offsets,
                        w2_codes,
                        w2_u8_scales,
                        w2_row_scales,
                        w2_offsets,
                        half_bpws,
                    } => {
                        self.pf_launch_moe_group_sort(
                            pf_top8_ids,
                            pf_exp_offsets,
                            pf_exp_tok_idx,
                            pf_exp_slot_idx,
                            pf_moe_mid,
                            b,
                        )?;
                        if let Some(pf_ref) = self.pf_scratch.as_ref() {
                            pf_ref.x_q8_src.set(0);
                        }
                        {
                            let mut x = pf_x;
                            let mut xq = pf_flist_xq;
                            let mut xsc = pf_flist_xsc;
                            let mut cols = Q4_D as i32;
                            let mut args: [*mut c_void; 4] = [
                                (&mut x as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xsc as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.pf_flist_quant_act,
                                (Q4_D / 128) as u32,
                                b as u32,
                                32,
                                &mut args,
                            )?;
                        }
                        {
                            let mut wc = w13_codes.dev_ptr();
                            let mut wu = w13_u8_scales.dev_ptr();
                            let mut wr = w13_row_scales.dev_ptr();
                            let mut wo = w13_offsets.ptr;
                            let mut hb = half_bpws.ptr;
                            let mut xq = pf_flist_xq;
                            let mut xsc = pf_flist_xsc;
                            let mut lut = self.flist_lut.ptr;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut mid = pf_moe_mid;
                            let mut args: [*mut c_void; 12] = [
                                (&mut wc as *mut CUdeviceptr).cast(),
                                (&mut wu as *mut CUdeviceptr).cast(),
                                (&mut wr as *mut CUdeviceptr).cast(),
                                (&mut wo as *mut CUdeviceptr).cast(),
                                (&mut hb as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xsc as *mut CUdeviceptr).cast(),
                                (&mut lut as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut mid as *mut CUdeviceptr).cast(),
                            ];
                            let flist_up_fn = if b >= 1024 {
                                self.fns.pf_moe_flist_up_grouped_tc_2m
                            } else {
                                self.fns.pf_moe_flist_up_grouped_tc
                            };
                            self.launch_pdl(
                                flist_up_fn,
                                (Q4_MOE_FF / 32) as u32,
                                up_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        {
                            let mut mid = pf_moe_mid;
                            let mut xq = pf_flist_xq;
                            let mut xsc = pf_flist_xsc;
                            let mut cols = (Q4_MOE_FF as i32) | 0x10000;
                            let mut args: [*mut c_void; 4] = [
                                (&mut mid as *mut CUdeviceptr).cast(),
                                (&mut xq as *mut CUdeviceptr).cast(),
                                (&mut xsc as *mut CUdeviceptr).cast(),
                                (&mut cols as *mut i32).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.pf_flist_quant_act,
                                (Q4_MOE_FF / 128) as u32,
                                (b * Q4_TOP_K) as u32,
                                32,
                                &mut args,
                            )?;
                        }
                        {
                            let mut wc = w2_codes.dev_ptr();
                            let mut wu = w2_u8_scales.dev_ptr();
                            let mut wr = w2_row_scales.dev_ptr();
                            let mut wo = w2_offsets.ptr;
                            let mut hb = half_bpws.ptr;
                            let mut mq = pf_flist_xq;
                            let mut msc = pf_flist_xsc;
                            let mut lut = self.flist_lut.ptr;
                            let mut tw = pf_top8_w;
                            let mut eo = pf_exp_offsets;
                            let mut et = pf_exp_tok_idx;
                            let mut es = pf_exp_slot_idx;
                            let mut bo = pf_moe_down_out;
                            let (mut bsc, flags) =
                                pf_down_storage(pf_moe_down_out, b, loop_on, next_hc_fuses_norm, 0);
                            prev_md_flags = flags;
                            let mut args: [*mut c_void; 14] = [
                                (&mut wc as *mut CUdeviceptr).cast(),
                                (&mut wu as *mut CUdeviceptr).cast(),
                                (&mut wr as *mut CUdeviceptr).cast(),
                                (&mut wo as *mut CUdeviceptr).cast(),
                                (&mut hb as *mut CUdeviceptr).cast(),
                                (&mut mq as *mut CUdeviceptr).cast(),
                                (&mut msc as *mut CUdeviceptr).cast(),
                                (&mut lut as *mut CUdeviceptr).cast(),
                                (&mut tw as *mut CUdeviceptr).cast(),
                                (&mut eo as *mut CUdeviceptr).cast(),
                                (&mut et as *mut CUdeviceptr).cast(),
                                (&mut es as *mut CUdeviceptr).cast(),
                                (&mut bo as *mut CUdeviceptr).cast(),
                                (&mut bsc as *mut CUdeviceptr).cast(),
                            ];
                            self.launch_pdl(
                                self.fns.pf_moe_flist_down_grouped_tc,
                                (Q4_D / 64) as u32,
                                down_tile_slots,
                                256,
                                &mut args,
                            )?;
                        }
                        prev_moe_fused = true;
                    }
                }
                has_prev_branch = true;
                if loop_on {
                    let md_bf16_flag = if prev_moe_fused
                        && self.use_mxf4_moe_prefill
                        && matches!(self.layers[0].moe, MoeWeightsGpu::Nvfp4 { .. })
                    {
                        0x100i32
                    } else {
                        0i32
                    };
                    let (f_br, f_md, f_so, f_sg) = if prev_moe_fused {
                        (0, pf_moe_down_out, pf_sh_out, pf_sh_gate)
                    } else {
                        (pf_branch, 0, 0, 0)
                    };
                    if p == 0 && l + 1 == crate::loop_adapter::q4::Q4_LOOP_CORE_START {
                        self.run_q4_loop_fold_branch(
                            pf_hc,
                            f_br,
                            f_md,
                            f_so,
                            f_sg,
                            pf_hc_inj,
                            md_bf16_flag,
                            lp_anchor,
                            b,
                        )?;
                        has_prev_branch = false;
                        prev_moe_fused = false;
                    } else if p == 0 && l + 1 == crate::loop_adapter::q4::Q4_LOOP_CORE_END {
                        self.run_q4_loop_fold_branch(
                            pf_hc,
                            f_br,
                            f_md,
                            f_so,
                            f_sg,
                            pf_hc_inj,
                            md_bf16_flag,
                            lp_m_prev,
                            b,
                        )?;
                        has_prev_branch = false;
                        prev_moe_fused = false;
                    } else if p >= 1 {
                        if let Some(mix_slot) = crate::loop_adapter::q4::q4_mixer_slot_index(l) {
                            self.run_q4_loop_fold_branch(
                                pf_hc,
                                f_br,
                                f_md,
                                f_so,
                                f_sg,
                                pf_hc_inj,
                                md_bf16_flag,
                                0,
                                b,
                            )?;
                            let copy_dst = if l + 1 == crate::loop_adapter::q4::Q4_LOOP_CORE_END {
                                lp_m_prev
                            } else {
                                0
                            };
                            self.run_q4_loop_mixer(
                                p, mix_slot, pf_hc, lp_m_prev, lp_u, lp_mid128, copy_dst, b,
                            )?;
                            has_prev_branch = false;
                            prev_moe_fused = false;
                        }
                    }
                }
            }

            // Final HC norm + mix (folding L39 branch)
            let (f_br, f_md, f_so, f_sg) = if prev_moe_fused {
                (0, pf_moe_down_out, pf_sh_out, pf_sh_gate)
            } else {
                (pf_branch, 0, 0, 0)
            };
            run_pf_hc(
                self,
                &self.final_hc,
                self.pf_final_hc_w8.as_ref().map(|(f, h)| (*f, h)),
                f_br,
                f_md,
                f_so,
                f_sg,
                pf_hc_inj,
                -1,
                is_last_chunk && compute_last_logits,
                false,
                prev_moe_fused && prev_sh_out_bf16,
            )?;
            if let Some(rw) = ragged {
                return self.prefill_ragged_tail_and_logits(
                    rw,
                    pf_hc,
                    pf_x,
                    pf_qkv,
                    pf_hc_bf16_mode,
                );
            }
            if end_of_chunk_snap {
                if let Some(snap) = self.align64_snap.as_ref() {
                    let mut gi = 0usize;
                    for layer in &self.layers {
                        if let Some(ple) = &layer.ple {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        snap.ple_conv_hist4.ptr,
                                        ple.conv_hist4.ptr,
                                        ple.conv_hist4.byte_len,
                                        self.ctx.compute_stream,
                                    ),
                                    "DtoD(align64_snap_ple_end)",
                                )?;
                            }
                        }
                        if let AttnLayerGpu::Gdn {
                            conv_state,
                            ssm_state,
                            ..
                        } = &layer.attn
                        {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        snap.gdn_conv[gi].ptr,
                                        conv_state.ptr,
                                        conv_state.byte_len,
                                        self.ctx.compute_stream,
                                    ),
                                    "DtoD(align64_snap_gdn_conv_end)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        snap.gdn_ssm[gi].ptr,
                                        ssm_state.ptr,
                                        ssm_state.byte_len,
                                        self.ctx.compute_stream,
                                    ),
                                    "DtoD(align64_snap_gdn_ssm_end)",
                                )?;
                            }
                            gi += 1;
                        }
                    }
                }
            }
            if in_chunk_snap_local.is_some() || end_of_chunk_snap {
                let rel = align64_target_pos - pf_start_pos_all;
                let snap_p1 = tokens[rel - 1] as i64;
                let snap_p2 = if rel >= 2 {
                    tokens[rel - 2] as i64
                } else {
                    pf_prev1_before
                };
                let (df2_ctx_end, df2_lo) = self
                    .dflash2
                    .as_ref()
                    .map(|d| {
                        let (_, lo) = d.cur_seq_state();
                        (align64_target_pos, lo.min(align64_target_pos))
                    })
                    .unwrap_or((align64_target_pos, align64_target_pos));
                let mtp_pos = self
                    .mtp
                    .as_ref()
                    .map_or(0, |m| m.committed_pos.min(align64_target_pos));
                self.align64_snap_meta = Some(Q4Align64SnapMeta {
                    slot: self.active_slot,
                    pos: align64_target_pos,
                    ple_prev1: snap_p1,
                    ple_prev2: snap_p2,
                    df2_ctx_end,
                    df2_lo,
                    mtp_pos,
                });
            }
            let chunk_start_pos = start_pos as usize;
            self.pos += b;
            if let Some(ref mut bkv) = self.bounded_kv {
                bkv.eff_pos += b;
            }
            self.compact_bounded_kv_if_full()?;
            chunk_tok_off += b;
            if let Some(df2) = &mut self.dflash2 {
                if let Some((src_r0, cap_rows)) = df2_tail {
                    df2.skip_prefix_positions(src_r0);
                    df2.commit_taps(cap_rows)?;
                } else {
                    df2.skip_prefix_positions(b);
                }
            }
            if self.mtp.is_some() && chunk_start_pos + 1 < tokens.len() {
                let m_mtp = (tokens.len() - 1 - chunk_start_pos).min(b);
                if pf_hc_bf16_mode {
                    let cap_rows = (self.pf_scratch.as_ref().unwrap().moe_down_out.byte_len
                        / (Q4_HC_D * 4))
                        .max(1);
                    let mut off = 0usize;
                    while off < m_mtp {
                        let sub = (m_mtp - off).min(cap_rows);
                        let mut src = pf_hc + ((off * Q4_HC_D * 2) as u64);
                        let mut dst = pf_moe_down_out;
                        let mut n_f4 = -(((sub * Q4_HC_D) / 4) as i32);
                        let mut a_cv: [*mut c_void; 3] = [
                            (&mut src as *mut CUdeviceptr).cast(),
                            (&mut dst as *mut CUdeviceptr).cast(),
                            (&mut n_f4 as *mut i32).cast(),
                        ];
                        self.launch(
                            self.fns.pf_f32_to_bf16_vec,
                            (((sub * Q4_HC_D) / 4) as u32).div_ceil(256),
                            1,
                            256,
                            &mut a_cv,
                        )?;
                        self.commit_mtp_kv_batch(
                            pf_moe_down_out,
                            &tokens[chunk_start_pos + 1 + off..chunk_start_pos + 1 + off + sub],
                            chunk_start_pos + off,
                        )?;
                        off += sub;
                    }
                } else {
                    self.commit_mtp_kv_batch(
                        pf_hc,
                        &tokens[chunk_start_pos + 1..chunk_start_pos + 1 + m_mtp],
                        chunk_start_pos,
                    )?;
                }
            }

            if !is_last_chunk {
                // While the GPU executes `chunk_idx` asynchronously on `compute_stream`,
                // gather `chunks[chunk_idx + 1]`'s PLE embeddings + token IDs into the alternate pinned slot!
                let nxt_idx = chunk_idx + 1;
                let nxt_buf = nxt_idx & 1;
                let pf_nxt = self.pf_scratch.as_ref().unwrap();
                if nxt_idx >= 2 {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuEventSynchronize)(pf_nxt.h2d_done[nxt_buf]),
                            "cuEventSynchronize(pf_h2d_done)",
                        )?;
                    }
                }
                let h_ple_nxt = pf_nxt.h_ple_emb[nxt_buf].host_ptr as *mut f32;
                let h_tok_nxt = pf_nxt.h_tok_ids[nxt_buf].host_ptr as *mut i32;
                let ple_l1 = self.layers[1].ple.as_ref().ok_or("missing L1 PLE")?;
                gather_ple_slot(
                    &self.sharded,
                    ple_l1,
                    &mut self.ple_prev1,
                    &mut self.ple_prev2,
                    h_ple_nxt,
                    h_tok_nxt,
                    chunks[nxt_idx],
                )?;
            } else if compute_last_logits {
                // Keep last token's post-L39 `hc_hidden` in `self.d_hc` for MTP drafter!
                if pf_hc_bf16_mode {
                    let mut src = pf_hc + (((b - 1) * Q4_HC_D * 2) as u64);
                    let mut dst = self.d_hc.ptr;
                    let mut n_f4 = -((Q4_HC_D / 4) as i32);
                    let mut a_cv: [*mut c_void; 3] = [
                        (&mut src as *mut CUdeviceptr).cast(),
                        (&mut dst as *mut CUdeviceptr).cast(),
                        (&mut n_f4 as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.pf_f32_to_bf16_vec,
                        ((Q4_HC_D / 4) as u32).div_ceil(256),
                        1,
                        256,
                        &mut a_cv,
                    )?;
                } else {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                self.d_hc.ptr,
                                pf_hc + (((b - 1) * Q4_HC_D * 4) as u64),
                                Q4_HC_D * 4,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(pf_last_hc)",
                        )?;
                    }
                }
                let last_x_ptr = pf_x + (((b - 1) * Q4_D * 4) as u64);
                self.lm_head_launch(last_x_ptr, self.d_logits.ptr, 1)?;
                self.mask_think_open_if_forbidden(self.d_logits.ptr, 1)?;
                self.logits_dirty.set(false);
                self.logits_dirty_forbid.set(false);
                self.logits_dirty_allow_bitset.set(false);
                if self.sampling_temp > 0.0 && !self.allow_bitset_active {
                    self.enqueue_sample_rows(last_x_ptr, self.d_logits.ptr, 0, 1, true)?;
                    self.ctx.sync_compute()?;
                    last_next = self.sample_row_from_pinned(0, self.pos - 1);
                } else {
                    let mut lg = self.d_logits.ptr;
                    let mut out = self.d_argmax.ptr;
                    let mut args: [*mut c_void; 2] = [
                        (&mut lg as *mut CUdeviceptr).cast(),
                        (&mut out as *mut CUdeviceptr).cast(),
                    ];
                    self.launch(self.fns.argmax_vocab, 1, 1, 256, &mut args)?;
                    let mut next_tok = 0i32;
                    self.ctx.sync_compute()?;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                (&mut next_tok as *mut i32).cast(),
                                self.d_argmax.ptr,
                                4,
                            ),
                            "cuMemcpyDtoH(pf_argmax)",
                        )?;
                    }
                    last_next = next_tok as u32;
                }
            } else {
                if pf_hc_bf16_mode {
                    let mut src = pf_hc + (((b - 1) * Q4_HC_D * 2) as u64);
                    let mut dst = self.d_hc.ptr;
                    let mut n_f4 = -((Q4_HC_D / 4) as i32);
                    let mut a_cv: [*mut c_void; 3] = [
                        (&mut src as *mut CUdeviceptr).cast(),
                        (&mut dst as *mut CUdeviceptr).cast(),
                        (&mut n_f4 as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.pf_f32_to_bf16_vec,
                        ((Q4_HC_D / 4) as u32).div_ceil(256),
                        1,
                        256,
                        &mut a_cv,
                    )?;
                } else {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                self.d_hc.ptr,
                                pf_hc + (((b - 1) * Q4_HC_D * 4) as u64),
                                Q4_HC_D * 4,
                                self.ctx.compute_stream,
                            ),
                            "DtoD(pf_last_hc_nologits)",
                        )?;
                    }
                }
                self.ctx.sync_compute()?;
            }
        }
        drop(spilled_stager);
        // Issue `#768`: On 16 GB GPUs (spilled NVFP4 or `40/40 VRAM` FLIST + DFlash 2), release any
        // large prefill scratch (`max_b > 128`) upon prefill exit so `BevyRunaheadCache` and
        // `DFlash 2` verify buffers (`verify_snap` + `d_logits_c4` + CUDA Graphs) receive full VRAM.
        if (self.spilled_layers > 0 || (is_16gb_tier && self.dflash2.is_some()))
            && ragged.is_none()
            && self
                .pf_scratch
                .as_ref()
                .is_some_and(|pf| pf.max_b > 128 || pf.is_compact || pf.is_nvfp4_compact)
        {
            self.invalidate_pf_scratch_graphs_1660();
            self.pf_scratch = None;
        }
        Ok(vec![last_next])
    }
}

#[cfg(test)]
#[path = "prefill_tests.rs"]
pub(crate) mod tests;
