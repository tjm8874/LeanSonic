//! `Qwen4GpuEngine` speculative decode step orchestration, guided masks, and online tree selection.

use super::*;

impl Qwen4GpuEngine {
    /// Hybrid `Qwen4DFlash2Drafter` (with `CurveK` `#496` / `AdaptiveProseGate` `#495`) +
    /// `Qwen4MtpDrafter` + `SuffixDrafter` speculative decode step (`0-ULP == --spec 0` Solo).
    /// Returns `(emitted_tokens, drafted, accepted, used_suffix)`.
    pub fn spec_decode_step(
        &mut self,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
    ) -> Result<(Vec<u32>, usize, usize, bool), String> {
        self.ctx.bind_current()?;
        self.has_decode_tokens = true;
        // Order solo reads after asynchronous batched GDN and PLE writes.
        self.wait_pending_gdn_commit()?;
        let cap = max_k.min(Q4_VERIFY_MAX_B - 1);
        if !low_ir::df2_nonzero_len_1153_ir(cap as u64) {
            let t = self.forward_token(cur_tok, true)?;
            return Ok((vec![t], 0, 0, false));
        }

        self.spec_windows += 1;

        // 0. Adaptive Copy-Paste (Suffix) Fast-Path (`#788`, `#841`):
        //    Skips GPU drafting (`~0.005 ms` vs `~0.68 ms`) and bursts up to `B = 16` (`15` drafts)
        //    on verified verbatim spans (code_edit / multiturn_refactor / rag_extract), while
        //    gating via `min_match >= 8`, divergence truncation, and reject cooldown so novel
        //    prose/chat stay neutral at `0-ULP`.
        let greedy =
            self.sampling_temp == 0.0 && !self.allow_bitset_active && self.active_slot == 0;
        let adaptive_greedy = greedy && self.dflash2.as_ref().is_some_and(|df| !df.fixed_k);

        let suffix_burst_on = self.hot_env.suffix_burst_enabled;
        let exact_copy = if suffix_burst_on && self.dflash2.is_some() {
            if low_ir::df2_nonzero_len_1153_ir(self.suffix_copy_cooldown as u64) {
                self.suffix_copy_cooldown -= 1;
                self.suffix_cursors.clear_slot(0);
                Vec::new()
            } else {
                let min_m =
                    low_ir::q4_suffix_min_match_1366_ir(self.suffix_copy_streak as u64) as usize;
                let max_burst = effective_suffix_burst_cap_774(cap, self.max_ctx, self.pos);
                let (match_len, burst) = copy_adaptive_burst_912(
                    &mut self.suffix_cursors,
                    0,
                    history,
                    cur_tok,
                    min_m,
                    max_burst,
                );
                // Preserve long-range verbatim copies and successful cursor runs.
                let distance = self
                    .suffix_cursors
                    .get(0)
                    .and_then(|c| c.anchored_n.checked_sub(c.src_pos))
                    .unwrap_or(usize::MAX);
                let (df2_suf_wins, df2_suf_ema_milli) =
                    self.dflash2.as_ref().map_or((0u64, 0u64), |d| {
                        let em = low_ir::q4_vf_select_u64_1366_ir(
                            d.gate.ema_acc.is_finite() && d.gate.ema_acc > 0.0,
                            (d.gate.ema_acc.max(0.0) * 1000.0).floor() as u64,
                            0,
                        );
                        (d.gate.windows, em)
                    });
                if crate::generated_low_ir::dflash2_decline_suffix_ir(
                    adaptive_greedy && self.dflash2.as_ref().is_some_and(|d| d.gate.ema_acc >= 3.1),
                    match_len as u64,
                    burst.len() as u64,
                    self.suffix_copy_streak as u64,
                    distance as u64,
                ) || crate::generated_low_ir::q4_df2_ultra_high_ema_decline_suffix_1663_ir(
                    self.ultra_high_ema_decline_suffix_1663 && adaptive_greedy,
                    df2_suf_wins,
                    df2_suf_ema_milli,
                    match_len as u64,
                    self.suffix_copy_streak as u64,
                ) {
                    self.suffix_cursors.clear_slot(0);
                    Vec::new()
                } else if low_ir::q4_suffix_streak_good_1366_ir(burst.len() as u64) {
                    burst
                } else {
                    Vec::new()
                }
            }
        } else {
            let mut copy = select_exact_copy_draft(
                history,
                cur_tok,
                self.pos,
                cap,
                self.dflash2.is_some(),
                self.mtp.as_ref().map(|m| m.ema_acc),
            );
            // Issue #1297: greedy Repeat / Periodic-Cycle / Constant-Step / Periodic-Step fallback
            // when exact copy misses (strictly bypassed on sampling / grammar / cooldown).
            if !low_ir::df2_nonzero_len_1153_ir(copy.len() as u64)
                && !low_ir::df2_nonzero_len_1153_ir(self.suffix_copy_cooldown as u64)
                && crate::pattern_extrap::pattern_extrap_env_enabled()
            {
                let rem_ctx = self.max_ctx.saturating_sub(self.pos);
                if let Some(prop) = crate::pattern_extrap::extrapolate_pattern_tokens(
                    history,
                    &[cur_tok],
                    cap,
                    Q4_VOCAB,
                    true,
                    false,
                    rem_ctx,
                ) {
                    if low_ir::q4_suffix_burst_valid_1366_ir(prop.tokens.len() as u64, cap as u64) {
                        copy = prop.tokens;
                    }
                }
            }
            copy
        };
        if low_ir::df2_nonzero_len_1153_ir(exact_copy.len() as u64) {
            let d = exact_copy.len();
            let (emitted, acc) = {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_Copy_B{}", 1 + d);
                self.verify_spec_tokens(cur_tok, &exact_copy)?
            };
            if low_ir::q4_suffix_streak_good_1366_ir(acc as u64) {
                self.suffix_copy_streak = self.suffix_copy_streak.saturating_add(1).min(8);
            } else if low_ir::q4_suffix_streak_reset_1366_ir(acc as u64) {
                self.suffix_copy_streak = 0;
                self.suffix_copy_cooldown = 4;
                self.suffix_cursors.clear_slot(0);
            } else {
                self.suffix_copy_streak = 0;
                if low_ir::q4_verify_tree_incomplete_1366_ir(acc as u64, d as u64) {
                    self.suffix_cursors.clear_slot(0);
                }
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * (acc as f32);
            }
            return Ok((emitted, d, acc, true));
        }

        // Keep the existing exact-copy fast path ahead of timed drafting.
        if self.linear_dmtp_mode_1663 == 0
            && adaptive_greedy
            && self.adaptive_q6
            && self.weaver_tree_enabled
            && self.tree_spec_enabled
            && self.tree_spec_tau.is_none()
            && !self.pctree.enabled
            && self.taps_budget_max.is_none()
            && self.mtp.is_some()
            && low_ir::q4_mtp_ctx_admit_1366_ir(self.pos as u64, 8, self.max_ctx as u64)
            && self.ctx.api.cuEventElapsedTime.is_some()
        {
            let mut ctrl = self
                .online_spec
                .take()
                .unwrap_or_else(|| OnlineSpec::new(self.ctx.clone()));
            let cfg = ctrl.feed.choose();
            ctrl.mark(0)?;
            let (_, _, a, c) = self.draft_dflash2_with_step0(cur_tok, cfg.k.min(cap))?;
            let d = self.dflash2.as_ref().unwrap().last_raw_marginals.clone();
            let side = a.into_iter().chain(c).collect::<Vec<_>>();
            let Some(&(_, p)) = d.first() else {
                return Err("missing DFlash2 candidate".to_string());
            };

            let call = p < cfg.mt;
            if call {
                ctrl.mark(1)?;
            }
            let mut pm = [0.; 7];
            let m = if call {
                let p_milli = low_ir::q4_vf_select_u64_1366_ir(
                    p.is_finite() && p > 0.0,
                    (p.max(0.0) * 1000.0).floor() as u64,
                    0,
                );
                let depth = low_ir::q4_mtp_draft_depth_from_prob_1366_ir(p_milli) as usize;
                self.draft_mtp_with_scores(cur_tok, depth.min(cap), Some(&mut pm), cfg.mc)?
            } else {
                Vec::new()
            };
            if call {
                ctrl.mark(2)?;
            }
            let mp = m.into_iter().zip(pm).collect::<Vec<_>>();
            let chains = [d, side, mp];
            let (tokens, parents, depth, lens) = select_tree(
                cur_tok,
                &chains,
                [cfg.dc, cfg.ac, cfg.mc],
                cap,
                cfg.width.min(cap + 1),
            );
            let n = tokens.len() - 1;
            let main = depth[n];
            let branch = n > main;
            let (em, acc) = if !low_ir::df2_nonzero_len_1153_ir(n as u64) {
                (vec![self.forward_token(cur_tok, true)?], 0)
            } else if !branch {
                self.verify_spec_tokens(cur_tok, &tokens[1..])?
            } else {
                let tree = crate::blocks::gdn_qsa_moe::WeaverTreePlan::pack_plan(
                    tokens,
                    parents,
                    depth,
                    n - main,
                )
                .ok_or_else(|| "unsupported route tree".to_owned())?;
                self.mtp_tree_fires += 1;
                let (e, h, rescued, _) = self.verify_weaver_tree_tokens(&tree)?;
                if rescued {
                    self.mtp_tree_rescues += 1;
                }
                (e, h)
            };
            ctrl.mark(3)?;
            let h = [0, 1, 2].map(|j| {
                chains[j]
                    .iter()
                    .take(lens[j])
                    .zip(&em)
                    .take_while(|((id, _), s)| id == *s)
                    .count()
            });
            debug_assert_eq!(h.into_iter().max().unwrap(), acc);
            let unique = route_unique(&chains, lens);
            let us = ctrl.elapsed(0, 3)?;
            let mt = if call { ctrl.elapsed(1, 2)? } else { 0. };
            ctrl.feed.update(n, h, unique, call, lens[1] > 0, us, mt);
            self.online_spec = Some(ctrl);
            return Ok((em, n, acc, false));
        }

        // 1. Native Qwen4 DFlash2 8-token block-diffusion drafter:
        //    Evaluates all 8 block positions in parallel and truncates dynamically per window via calibrated
        //    step/cumulative softmax confidence (`step_tau` / `tau`, falling back to Solo when `d_df2 == 0`!).
        if self.dflash2.is_some() {
            let slot = self.active_slot;
            let eff_spilled_spec = low_ir::q4_eff_spilled_layers_for_spec_1664_ir(
                self.spilled_layers as u64,
                self.is_dual_lut_capable_1664(),
            );
            let k_rec = if let Some(df2) = &mut self.dflash2 {
                let ema_milli = low_ir::q4_vf_select_u64_1366_ir(
                    df2.gate.ema_acc.is_finite() && df2.gate.ema_acc > 0.0,
                    (df2.gate.ema_acc.max(0.0) * 1000.0).floor() as u64,
                    0,
                );
                match low_ir::q4_spec_df2_k_mode_1366_ir(
                    df2.fixed_k,
                    eff_spilled_spec,
                    df2.gate.windows,
                    self.sampling_temp > 0.0,
                    ema_milli,
                ) {
                    1 => df2.gate.recommend_k(cap.min(3)),
                    2 => cap.min(3),
                    3 => cap.min(4),
                    _ => cap.min(7),
                }
            } else {
                cap.min(7)
            };
            if !low_ir::df2_nonzero_len_1153_ir(k_rec as u64) {
                let was_warm_solo = eff_spilled_spec > 0
                    || self.active_slot != 0
                    || self.graph_capture_failed
                    || self.decode_graph_logits[self.ssm_parity as usize].is_some();
                let t_step = Instant::now();
                let t = self.forward_token(cur_tok, true)?;
                if was_warm_solo {
                    let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
                    if let Some(df2) = &mut self.dflash2 {
                        df2.curvek.cost.observe_step_ms(1, 0, step_ms);
                    }
                }
                return Ok((vec![t], 0, 0, false));
            }
            let t_step = Instant::now();
            let (df2_wins, df2_ema) = self
                .dflash2
                .as_ref()
                .map_or((0u64, 0.0f32), |d| (d.gate.windows, d.gate.ema_acc));
            let df2_ema_milli_admit = low_ir::q4_vf_select_u64_1366_ir(
                df2_ema.is_finite() && df2_ema > 0.0,
                (df2_ema.max(0.0) * 1000.0).floor() as u64,
                0,
            );
            if low_ir::q4_linear_dmtp_admit_1663_ir(
                self.linear_dmtp_mode_1663 as u64,
                self.mtp.is_some(),
                true,
                greedy,
                self.pos as u64,
                k_rec as u64,
                df2_wins,
                df2_ema_milli_admit,
            ) {
                if let Some(mut dmtp_drafts) =
                    self.draft_linear_dmtp_1663(cur_tok, k_rec, self.linear_dmtp_mode_1663)?
                {
                    self.mtp_tree_fires += 1;
                    if low_ir::q4_verify_adaptive_cap_ok_1366_ir(adaptive_greedy, cap as u64) {
                        let raw = &self.dflash2.as_ref().unwrap().last_raw_marginals;
                        adjust_json_draft(cur_tok, history, &mut dmtp_drafts, raw);
                    }
                    if low_ir::df2_nonzero_len_1153_ir(dmtp_drafts.len() as u64) {
                        let d_tot = dmtp_drafts.len().min(cap);
                        let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                        let was_warm = self.spilled_layers > 0
                            || self.graph_capture_failed
                            || self
                                .verify_snap
                                .as_ref()
                                .and_then(|vs| {
                                    vs.verify_graphs[self.ssm_parity as usize]
                                        .get(b_ver)
                                        .and_then(|g| g.as_ref())
                                })
                                .is_some();
                        let (emitted, acc) = {
                            let _nvtx =
                                crate::nvtx_range!("Qwen4::Spec::Verify_LinearDmtp_B{}", b_ver);
                            self.verify_spec_tokens(cur_tok, &dmtp_drafts[..d_tot])?
                        };
                        if acc > 0 {
                            self.mtp_tree_rescues += 1;
                        }
                        if let Some(mtp) = &mut self.mtp {
                            mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * (acc as f32);
                        }
                        let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                            * (t_step.elapsed().as_secs_f64() * 1000.0);
                        if let Some(df2) = &mut self.dflash2 {
                            df2.gate.observe(d_tot, acc);
                            df2.curvek
                                .observe_batch_step(&[(slot, d_tot, acc)], d_tot, step_ms);
                        }
                        return Ok((emitted, d_tot, acc, false));
                    }
                }
            }
            let tree_elig = self.linear_dmtp_mode_1663 == 0
                && self.tree_spec_enabled
                && self.sampling_temp == 0.0
                && !self.allow_bitset_active
                && self.active_slot == 0
                && (self.tree_spec_tau.is_some() || !(df2_wins >= 4 && df2_ema >= 3.10));
            let pipe_mtp = false;
            // Issue #898: When `--engram-ssd` is active, launch async NVMe prefetch of the 16
            // anchor (`t = 0`) PLE rows for `(cur_tok, ple_prev1, ple_prev2)` BEFORE GPU `DFlash2`
            // drafting so anchor I/O overlaps with the `~0.68 ms` draft forward!
            if let Some(ple) = self.layers[1].ple.as_ref() {
                if let Some(ssd) = ple.ssd_store.as_ref() {
                    let s0 = cur_tok as i64;
                    let s1 = self.ple_prev1;
                    let s2 = self.ple_prev2;
                    let m = ple.multipliers;
                    let mut anchor_reqs = [(0usize, 0usize); 16];
                    for (h, slot_req) in anchor_reqs.iter_mut().enumerate() {
                        let mixed = if low_ir::q4_verify_anchor_primary_1366_ir(h as u64) {
                            s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1])
                        } else {
                            s0.wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]) ^ s2.wrapping_mul(m[2])
                        };
                        let gid = mixed.rem_euclid(ple.head_sizes[h]) + ple.head_offsets[h];
                        *slot_req = (
                            (gid / Q4_PLE_SHARD_ROWS) as usize,
                            (gid % Q4_PLE_SHARD_ROWS) as usize,
                        );
                    }
                    let _ = ssd.begin_anchor_prefetch(&anchor_reqs);
                }
            }
            let ((df2_drafts, raw_step0, alt_step0, alt_step1), mut mtp_drafts) = if pipe_mtp {
                self.mtp_tree_fires += 1;
                self.draft_dflash2_and_mtp_pipelined(cur_tok, k_rec, cap.min(2))?
            } else {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::DFlash2_Draft");
                (self.draft_dflash2_with_step0(cur_tok, k_rec)?, Vec::new())
            };
            let mut df2_drafts = df2_drafts;
            if low_ir::q4_verify_adaptive_cap_ok_1366_ir(adaptive_greedy, cap as u64) {
                let raw = &self.dflash2.as_ref().unwrap().last_raw_marginals;
                adjust_json_draft(cur_tok, history, &mut df2_drafts, raw);
            }
            let d_df2 = df2_drafts.len();
            let p_d1 = raw_step0.map_or(0.0, |(_, cf)| cf);
            let tree_tau = if self.pctree.enabled {
                self.tree_spec_tau
                    .unwrap_or_else(|| self.pctree.branch_tau())
            } else {
                self.tree_spec_tau.unwrap_or(0.55f32)
            };
            let alt0_strong = self.pctree.enabled && alt_step0.is_some_and(|(_, cf)| cf >= 0.26);
            let can_tree = tree_elig && (p_d1 < tree_tau || alt0_strong);
            // A shifted runner-up chain is an alternative source, like a suffix.
            // Keep it out of the controller's primary-chain acceptance statistics.
            if adaptive_greedy && can_tree && d_df2 == 0 && cap >= 2 {
                if let (Some((alt, p)), Some((next, _)), Some(df)) =
                    (alt_step0, alt_step1, self.dflash2.as_ref())
                {
                    let raw = &df.last_raw_marginals;
                    if p >= 0.30
                        && raw.len() >= 3
                        && raw[0].0 != alt
                        && raw[1].0 == alt
                        && raw[2].0 == next
                    {
                        let count = cap.min(3).min(raw.len() - 1);
                        let proposal: Vec<u32> = raw[1..=count].iter().map(|p| p.0).collect();
                        let (tokens, accepted) = self.verify_spec_tokens(cur_tok, &proposal)?;
                        return Ok((tokens, count, accepted, false));
                    }
                }
            }

            // Fire teacher-forced MTP ONLY when DFlash2 step-0 confidence is ultra-low (`d_df2 == 0`
            // or `p_d1 < 0.22`); on `0.22 <= p_d1 < tree_tau` windows, graft DFlash2's FREE `0.000 ms`
            // `alt_step0` / `alt_step1` runner-ups + context suffix continuations (`#529`, `#532`).
            if can_tree
                && self.mtp.is_some()
                && (!low_ir::df2_nonzero_len_1153_ir(d_df2 as u64) || p_d1 < 0.22)
                && low_ir::q4_vf_bq_non_fp8_batch_1366_ir(cap as u64, false)
            {
                self.mtp_tree_fires += 1;
                let k_mtp = low_ir::q4_vf_select_u64_1366_ir(
                    !low_ir::df2_nonzero_len_1153_ir(d_df2 as u64),
                    cap.min(2) as u64,
                    1,
                ) as usize;
                mtp_drafts = {
                    let _nvtx = crate::nvtx_range!("Qwen4::Spec::MTP_TreeBranch");
                    self.draft_mtp(cur_tok, k_mtp)?
                };
            }

            if can_tree {
                // Keep verify batch `b <= 6` on low/mid-EMA windows so all 40 MoE layers stay on the
                // 2-launch direct PDL NVFP4 GEMV path (`b <= 6` vs 4-launch grouped MoE at `b >= 7`)!
                let df2_ema_milli = low_ir::q4_vf_select_u64_1366_ir(
                    df2_ema.is_finite() && df2_ema > 0.0,
                    (df2_ema.max(0.0) * 1000.0).floor() as u64,
                    0,
                );
                let default_tree_b =
                    low_ir::q4_spec_tree_max_b_1366_ir(df2_ema_milli, cap as u64) as usize;
                let tree_max_b = if self.pctree.enabled {
                    self.pctree
                        .max_b_override
                        .unwrap_or(default_tree_b)
                        .min(cap + 1)
                } else {
                    default_tree_b
                };

                // `#532` / `#533` / `#804` Weaver Rollback-Free Multi-Branch Tree + TAPS / PCTree:
                if self.weaver_tree_enabled {
                    let built_plan = if self.pctree.enabled {
                        let t_pc = std::time::Instant::now();
                        let raw_m: Vec<(u32, f32)> = self
                            .dflash2
                            .as_ref()
                            .map(|d| d.last_raw_marginals.clone())
                            .unwrap_or_default();
                        let plan = crate::blocks::gdn_qsa_moe::WeaverTreePlan::build_pctree(
                            cur_tok,
                            &raw_m,
                            alt_step0,
                            alt_step1,
                            &mtp_drafts,
                            history,
                            tree_max_b,
                            cap,
                            tree_tau,
                            self.pctree.max_depth as usize,
                        );
                        self.pctree.build_us_sum += t_pc.elapsed().as_secs_f64() * 1e6;
                        if plan.is_none() {
                            self.pctree.fallback_windows += 1;
                        }
                        plan
                    } else if let Some(taps_max_b) = self.taps_budget_max {
                        let cost = self
                            .dflash2
                            .as_ref()
                            .map(|d| d.curvek.cost.clone())
                            .unwrap_or_else(|| {
                                crate::spec_curvek::CurveKCostModel::qwen4_dflash2(
                                    eff_spilled_spec > 0,
                                )
                            });
                        crate::blocks::gdn_qsa_moe::WeaverTreePlan::build_taps_pruned(
                            cur_tok,
                            &df2_drafts,
                            p_d1,
                            alt_step0,
                            alt_step1,
                            &mtp_drafts,
                            history,
                            &cost,
                            taps_max_b.min(cap + 1),
                            cap,
                        )
                        .map(|(p, _bk)| p)
                    } else {
                        crate::blocks::gdn_qsa_moe::WeaverTreePlan::build_rollback_free(
                            cur_tok,
                            &df2_drafts,
                            p_d1,
                            alt_step0,
                            alt_step1,
                            &mtp_drafts,
                            history,
                            tree_max_b,
                            cap,
                        )
                    };
                    if let Some(plan) = built_plan {
                        let b_ver = plan.tokens.len();
                        let d_tot = b_ver - 1;
                        let was_warm = self.spilled_layers > 0
                            || self.graph_capture_failed
                            || self
                                .verify_snap
                                .as_ref()
                                .and_then(|vs| {
                                    vs.verify_graphs[self.ssm_parity as usize]
                                        .get(b_ver)
                                        .and_then(|g| g.as_ref())
                                })
                                .is_some();
                        if !low_ir::df2_nonzero_len_1153_ir(mtp_drafts.len() as u64) {
                            self.mtp_tree_fires += 1;
                        }
                        let (emitted, acc, rescued_alt, _rb_free) = {
                            let _nvtx = crate::nvtx_range!("Qwen4::Spec::Weaver_Tree_B{}", b_ver);
                            self.verify_weaver_tree_tokens(&plan)?
                        };
                        if self.pctree.enabled {
                            self.pctree.windows += 1;
                            self.pctree.tree_drafted += d_tot;
                            self.pctree.tree_accepted += acc;
                        }
                        if rescued_alt {
                            self.mtp_tree_rescues += 1;
                        }
                        let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                            * (t_step.elapsed().as_secs_f64() * 1000.0);
                        if let Some(df2) = &mut self.dflash2 {
                            let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                rescued_alt,
                                0,
                                acc.min(d_df2) as u64,
                            ) as usize;
                            df2.gate.observe(d_df2, acc_df2);
                            df2.curvek.observe_batch_step(
                                &[(slot, d_df2, acc_df2)],
                                d_df2,
                                step_ms,
                            );
                        }
                        return Ok((emitted, d_tot, acc, false));
                    }
                }

                if low_ir::df2_nonzero_len_1153_ir(mtp_drafts.len() as u64) {
                    if !low_ir::df2_nonzero_len_1153_ir(d_df2 as u64) {
                        let mtp_cap = mtp_drafts.len().min(tree_max_b.saturating_sub(1)).min(cap);
                        let mtp_sub = &mtp_drafts[..mtp_cap];
                        let (tree_drafts, sp_par, sp_m) = match raw_step0 {
                            Some((raw_d1, cf0))
                                if cf0 >= 0.08
                                    && low_ir::df2_nonzero_len_1153_ir(mtp_sub.len() as u64)
                                    && raw_d1 != mtp_sub[0]
                                    && 1 + mtp_sub.len() < tree_max_b
                                    && mtp_sub.len() < cap =>
                            {
                                let mut td = Vec::with_capacity(1 + mtp_sub.len());
                                td.push(raw_d1);
                                td.extend_from_slice(mtp_sub);
                                (td, 0usize, 2usize)
                            }
                            _ => (mtp_sub.to_vec(), 0usize, 1 + mtp_sub.len()),
                        };
                        if low_ir::df2_nonzero_len_1153_ir(tree_drafts.len() as u64) {
                            let d_tot = tree_drafts.len();
                            let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                            let was_warm = self.spilled_layers > 0
                                || self.graph_capture_failed
                                || self
                                    .verify_snap
                                    .as_ref()
                                    .and_then(|vs| {
                                        vs.verify_graphs[self.ssm_parity as usize]
                                            .get(b_ver)
                                            .and_then(|g| g.as_ref())
                                    })
                                    .is_some();
                            let (emitted, acc, win_m) = {
                                let _nvtx =
                                    crate::nvtx_range!("Qwen4::Spec::Verify_Tree_B{}", b_ver);
                                self.verify_spec_tree_tokens(cur_tok, &tree_drafts, sp_par, sp_m)?
                            };
                            if low_ir::q4_spec_tree_rescue_counted_1366_ir(
                                sp_m as u64,
                                b_ver as u64,
                                win_m,
                                acc as u64,
                            ) {
                                self.mtp_tree_rescues += 1;
                            }
                            if let Some(mtp) = &mut self.mtp {
                                mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * (acc as f32);
                            }
                            let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                                * (t_step.elapsed().as_secs_f64() * 1000.0);
                            if let Some(df2) = &mut self.dflash2 {
                                let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                    sp_m < b_ver && !win_m,
                                    acc.min(1) as u64,
                                    0,
                                ) as usize;
                                df2.gate.observe(0, acc_df2);
                                df2.curvek.observe_batch_step(&[(slot, 0, 0)], 0, step_ms);
                            }
                            return Ok((emitted, d_tot, acc, false));
                        }
                    } else {
                        let shared_p = df2_drafts
                            .iter()
                            .zip(mtp_drafts.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        match low_ir::q4_spec_shared_prefix_split_1366_ir(
                            shared_p as u64,
                            mtp_drafts.len() as u64,
                            d_df2 as u64,
                        ) {
                            1 => {
                                let d_tot =
                                    mtp_drafts.len().min(tree_max_b.saturating_sub(1)).min(cap);
                                // Also try grafting zero-cost `alt_step0` at root if 1 slot remains in `tree_max_b`!
                                if let Some((alt_tok, alt_cf)) = alt_step0 {
                                    if alt_cf >= 0.10
                                        && low_ir::q4_mtp_graph_key_stale_1366_ir(
                                            alt_tok as u64,
                                            mtp_drafts[0] as u64,
                                        )
                                        && low_ir::df2_nonzero_len_1153_ir(d_tot as u64)
                                        && low_ir::q4_mtp_step_has_more_1366_ir(
                                            d_tot as u64,
                                            tree_max_b as u64,
                                        )
                                        && low_ir::q4_mtp_commit_has_more_1366_ir(
                                            d_tot as u64,
                                            cap as u64,
                                        )
                                    {
                                        let mut tree_drafts = Vec::with_capacity(1 + d_tot);
                                        tree_drafts.push(alt_tok);
                                        tree_drafts.extend_from_slice(&mtp_drafts[..d_tot]);
                                        let b_ver = (1 + tree_drafts.len()).min(Q4_VERIFY_MAX_B);
                                        let was_warm = self.spilled_layers > 0
                                            || self.graph_capture_failed
                                            || self
                                                .verify_snap
                                                .as_ref()
                                                .and_then(|vs| {
                                                    vs.verify_graphs[self.ssm_parity as usize]
                                                        .get(b_ver)
                                                        .and_then(|g| g.as_ref())
                                                })
                                                .is_some();
                                        let (emitted, acc, win_m) = {
                                            let _nvtx = crate::nvtx_range!(
                                                "Qwen4::Spec::Verify_Tree_B{}",
                                                b_ver
                                            );
                                            self.verify_spec_tree_tokens(
                                                cur_tok,
                                                &tree_drafts,
                                                0,
                                                2,
                                            )?
                                        };
                                        if (!win_m && low_ir::df2_nonzero_len_1153_ir(acc as u64))
                                            || (win_m
                                                && low_ir::q4_mtp_commit_has_more_1366_ir(
                                                    d_df2 as u64,
                                                    acc as u64,
                                                ))
                                        {
                                            self.mtp_tree_rescues += 1;
                                        }
                                        if let Some(mtp) = &mut self.mtp {
                                            let m_obs = low_ir::q4_vf_select_u64_1366_ir(
                                                win_m, acc as u64, 0,
                                            )
                                                as f32;
                                            mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * m_obs;
                                        }
                                        let step_ms =
                                            (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0)
                                                as f64)
                                                * (t_step.elapsed().as_secs_f64() * 1000.0);
                                        if let Some(df2) = &mut self.dflash2 {
                                            let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                                win_m,
                                                acc.min(d_df2) as u64,
                                                0,
                                            )
                                                as usize;
                                            df2.gate.observe(d_df2, acc_df2);
                                            df2.curvek.observe_batch_step(
                                                &[(slot, d_df2, acc_df2)],
                                                d_df2,
                                                step_ms,
                                            );
                                        }
                                        return Ok((emitted, tree_drafts.len(), acc, false));
                                    }
                                }
                                let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                                let was_warm = self.spilled_layers > 0
                                    || self.graph_capture_failed
                                    || self
                                        .verify_snap
                                        .as_ref()
                                        .and_then(|vs| {
                                            vs.verify_graphs[self.ssm_parity as usize]
                                                .get(b_ver)
                                                .and_then(|g| g.as_ref())
                                        })
                                        .is_some();
                                let (emitted, acc) = {
                                    let _nvtx =
                                        crate::nvtx_range!("Qwen4::Spec::Verify_B{}", b_ver);
                                    self.verify_spec_tokens(cur_tok, &mtp_drafts[..d_tot])?
                                };
                                if low_ir::q4_mtp_commit_has_more_1366_ir(d_df2 as u64, acc as u64)
                                {
                                    self.mtp_tree_rescues += 1;
                                }
                                if let Some(mtp) = &mut self.mtp {
                                    mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * (acc as f32);
                                }
                                let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0)
                                    as f64)
                                    * (t_step.elapsed().as_secs_f64() * 1000.0);
                                if let Some(df2) = &mut self.dflash2 {
                                    let acc_df2 = acc.min(d_df2);
                                    df2.gate.observe(d_df2, acc_df2);
                                    df2.curvek.observe_batch_step(
                                        &[(slot, d_df2, acc_df2)],
                                        d_df2,
                                        step_ms,
                                    );
                                }
                                return Ok((emitted, d_tot, acc, false));
                            }
                            2 => {
                                let m_rem = &mtp_drafts[shared_p..];
                                let max_d_len = tree_max_b
                                    .saturating_sub(1 + m_rem.len())
                                    .max(shared_p + 1)
                                    .min(d_df2)
                                    .min(cap.saturating_sub(m_rem.len()));
                                if low_ir::q4_mtp_commit_has_more_1366_ir(
                                    shared_p as u64,
                                    max_d_len as u64,
                                ) && low_ir::q4_verify_k_keep_valid_1366_ir(
                                    m_rem.len() as u64,
                                    cap as u64,
                                    max_d_len as u64,
                                    cap as u64,
                                ) {
                                    let mut tree_drafts =
                                        Vec::with_capacity(max_d_len + m_rem.len());
                                    tree_drafts.extend_from_slice(&df2_drafts[..max_d_len]);
                                    tree_drafts.extend_from_slice(m_rem);
                                    let sp_m = 1 + max_d_len;
                                    let d_tot = tree_drafts.len();
                                    let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                                    let was_warm = self.spilled_layers > 0
                                        || self.graph_capture_failed
                                        || self
                                            .verify_snap
                                            .as_ref()
                                            .and_then(|vs| {
                                                vs.verify_graphs[self.ssm_parity as usize]
                                                    .get(b_ver)
                                                    .and_then(|g| g.as_ref())
                                            })
                                            .is_some();
                                    let (emitted, acc, win_m) = {
                                        let _nvtx = crate::nvtx_range!(
                                            "Qwen4::Spec::Verify_Tree_B{}",
                                            b_ver
                                        );
                                        self.verify_spec_tree_tokens(
                                            cur_tok,
                                            &tree_drafts,
                                            shared_p,
                                            sp_m,
                                        )?
                                    };
                                    if win_m {
                                        self.mtp_tree_rescues += 1;
                                    }
                                    if let Some(mtp) = &mut self.mtp {
                                        let m_obs = low_ir::q4_vf_select_u64_1366_ir(
                                            win_m,
                                            acc as u64,
                                            shared_p as u64,
                                        )
                                            as f32;
                                        mtp.ema_acc = 0.85 * mtp.ema_acc + 0.15 * m_obs;
                                    }
                                    let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0)
                                        as f64)
                                        * (t_step.elapsed().as_secs_f64() * 1000.0);
                                    if let Some(df2) = &mut self.dflash2 {
                                        let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                            win_m,
                                            shared_p as u64,
                                            acc.min(max_d_len) as u64,
                                        )
                                            as usize;
                                        df2.gate.observe(max_d_len, acc_df2);
                                        df2.curvek.observe_batch_step(
                                            &[(slot, max_d_len, acc_df2)],
                                            max_d_len,
                                            step_ms,
                                        );
                                    }
                                    return Ok((emitted, d_tot, acc, false));
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // Zero-draft-cost `DFlash2` step-0 runner-up (`alt_step0`) sibling branch (`0.000 ms`
                // extra draft latency!) when MTP was skipped or agreed completely with `DFlash2`.
                if low_ir::df2_nonzero_len_1153_ir(d_df2 as u64) && p_d1 < tree_tau {
                    if let Some((alt_tok, alt_cf)) = alt_step0 {
                        let max_d_for_alt = tree_max_b
                            .saturating_sub(2)
                            .min(d_df2)
                            .min(cap.saturating_sub(1));
                        if alt_cf >= 0.10
                            && low_ir::q4_mtp_graph_key_stale_1366_ir(
                                alt_tok as u64,
                                df2_drafts[0] as u64,
                            )
                            && low_ir::df2_nonzero_len_1153_ir(max_d_for_alt as u64)
                        {
                            if !pipe_mtp
                                && !low_ir::df2_nonzero_len_1153_ir(mtp_drafts.len() as u64)
                            {
                                self.mtp_tree_fires += 1;
                            }
                            let mut tree_drafts = Vec::with_capacity(max_d_for_alt + 1);
                            tree_drafts.extend_from_slice(&df2_drafts[..max_d_for_alt]);
                            tree_drafts.push(alt_tok);
                            let sp_m = 1 + max_d_for_alt;
                            let d_tot = tree_drafts.len();
                            let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                            let was_warm = self.spilled_layers > 0
                                || self.graph_capture_failed
                                || self
                                    .verify_snap
                                    .as_ref()
                                    .and_then(|vs| {
                                        vs.verify_graphs[self.ssm_parity as usize]
                                            .get(b_ver)
                                            .and_then(|g| g.as_ref())
                                    })
                                    .is_some();
                            let (emitted, acc, win_m) = {
                                let _nvtx =
                                    crate::nvtx_range!("Qwen4::Spec::Verify_Tree_B{}", b_ver);
                                self.verify_spec_tree_tokens(cur_tok, &tree_drafts, 0, sp_m)?
                            };
                            if win_m {
                                self.mtp_tree_rescues += 1;
                            }
                            let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                                * (t_step.elapsed().as_secs_f64() * 1000.0);
                            if let Some(df2) = &mut self.dflash2 {
                                let acc_df2 = low_ir::q4_vf_select_u64_1366_ir(
                                    win_m,
                                    0,
                                    acc.min(max_d_for_alt) as u64,
                                ) as usize;
                                df2.gate.observe(max_d_for_alt, acc_df2);
                                df2.curvek.observe_batch_step(
                                    &[(slot, max_d_for_alt, acc_df2)],
                                    max_d_for_alt,
                                    step_ms,
                                );
                            }
                            return Ok((emitted, d_tot, acc, false));
                        }
                    }
                }
            }
            if low_ir::df2_nonzero_len_1153_ir(d_df2 as u64) {
                let d_tot = df2_drafts.len();
                let b_ver = (1 + d_tot).min(Q4_VERIFY_MAX_B);
                let was_warm = self.spilled_layers > 0
                    || self.active_slot != 0
                    || self.graph_capture_failed
                    || self
                        .verify_snap
                        .as_ref()
                        .and_then(|vs| {
                            vs.verify_graphs[self.ssm_parity as usize]
                                .get(b_ver)
                                .and_then(|g| g.as_ref())
                        })
                        .is_some();
                let (emitted, acc) = {
                    let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_B{}", b_ver);
                    self.verify_spec_tokens(cur_tok, &df2_drafts)?
                };
                let step_ms = (low_ir::q4_vf_select_u64_1366_ir(was_warm, 1, 0) as f64)
                    * (t_step.elapsed().as_secs_f64() * 1000.0);
                if let Some(df2) = &mut self.dflash2 {
                    let acc_df2 = acc.min(d_df2);
                    df2.gate.observe(d_df2, acc_df2);
                    df2.curvek
                        .observe_batch_step(&[(slot, d_df2, acc_df2)], d_df2, step_ms);
                }
                return Ok((emitted, d_tot, acc, false));
            }
            let t = self.forward_token(cur_tok, true)?;
            let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            if let Some(df2) = &mut self.dflash2 {
                df2.gate.observe(0, 0);
                df2.curvek.observe_batch_step(&[(slot, 0, 0)], 0, step_ms);
            }
            return Ok((vec![t], 0, 0, false));
        }

        // 2. Teacher-forced 1-layer NVFP4 MTP Drafter (`k <= 3` single-sync `B <= 4` neural + `B <= 8` hybrid suffix) when loaded (`#524`)
        let mtp_neural_cap =
            low_ir::q4_spec_mtp_neural_cap_1366_ir(self.pos as u64, cap as u64) as usize;
        let mtp_max_k = match self.mtp.as_ref().map(|m| m.ema_acc) {
            Some(a) if a >= 1.95 => mtp_neural_cap,
            Some(a) if a >= 1.40 => cap.min(3),
            Some(a) if a >= 0.98 => cap.min(3),
            Some(_) => cap.min(2),
            None => mtp_neural_cap,
        };
        let mut mtp_drafts = {
            let _nvtx = crate::nvtx_range!("Qwen4::Spec::MTP_Draft");
            self.draft_mtp(cur_tok, mtp_max_k)?
        };
        if low_ir::df2_nonzero_len_1153_ir(mtp_drafts.len() as u64) {
            let d_neural = mtp_drafts.len();
            let max_hybrid = cap.min(7);
            let mut used_hybrid_suf = false;
            if self.sampling_temp == 0.0
                && low_ir::df2_nonzero_len_1153_ir(d_neural as u64)
                && low_ir::q4_mtp_commit_has_more_1366_ir(d_neural as u64, max_hybrid as u64)
                && self.mtp.as_ref().is_some_and(|m| m.ema_acc >= 2.10)
            {
                let h_tail_start = history.len().saturating_sub(4080);
                let h_slice = &history[h_tail_start..];
                let mut stack_hist = [0u32; 4096];
                let n_base = h_slice.len();
                stack_hist[..n_base].copy_from_slice(h_slice);
                stack_hist[n_base] = cur_tok;
                let extra = d_neural - 1;
                stack_hist[n_base + 1..n_base + 1 + extra].copy_from_slice(&mtp_drafts[..extra]);
                let ext_slice = &stack_hist[..n_base + 1 + extra];
                let last_d = mtp_drafts[d_neural - 1];
                let min_hyb = low_ir::q4_spec_mtp_hybrid_min_1366_ir(d_neural as u64) as usize;
                let tail_copy = SuffixDrafter::copy_consensus(
                    ext_slice,
                    last_d,
                    min_hyb,
                    (cap.min(5)).saturating_sub(d_neural),
                    cap.saturating_sub(d_neural),
                );
                if low_ir::q4_vf_bq_non_fp8_batch_1366_ir(tail_copy.len() as u64, false) {
                    mtp_drafts.extend_from_slice(&tail_copy);
                    used_hybrid_suf = true;
                }
            }
            let d = mtp_drafts.len();
            let (emitted, acc) = {
                let _nvtx = crate::nvtx_range!("Qwen4::Spec::Verify_B{}", 1 + d);
                self.verify_spec_tokens(cur_tok, &mtp_drafts)?
            };
            if let Some(mtp) = &mut self.mtp {
                let obs = (acc as f32)
                    + (low_ir::q4_vf_select_u64_1366_ir(
                        acc == d && d >= 2,
                        125,
                        low_ir::q4_vf_select_u64_1366_ir(used_hybrid_suf && acc >= d_neural, 75, 0),
                    ) as f32)
                        * 0.01;
                mtp.ema_acc = 0.80 * mtp.ema_acc + 0.20 * obs;
            }
            return Ok((emitted, d, acc, used_hybrid_suf));
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.ema_acc = (0.90 * mtp.ema_acc + 0.10 * 0.85).max(0.85);
        }

        // 3. Suffix fallback when neither DFlash2 nor MTP produced drafts, or single-token CUDA Graph decode
        if self.mtp.is_none() {
            let suf = SuffixDrafter::draft_long_context(history, cur_tok, cap);
            if low_ir::df2_nonzero_len_1153_ir(suf.len() as u64) {
                let d = suf.len();
                let (emitted, acc) = self.verify_spec_tokens(cur_tok, &suf)?;
                return Ok((emitted, d, acc, true));
            }
        }
        let t = self.forward_token(cur_tok, true)?;
        Ok((vec![t], 0, 0, false))
    }

    /// Expose single-window DFlash2 drafting for `#942` guided speculative parity/ABBA benchmarks.
    pub fn draft_dflash2_tokens_for_test(
        &mut self,
        cur_tok: u32,
        k: usize,
    ) -> Result<Vec<u32>, String> {
        let (drafts, _, _, _) = self.draft_dflash2_with_step0(cur_tok, k)?;
        Ok(drafts)
    }

    /// Guided speculative decode step with multi-span forced-continuation cursor alignment
    /// (`#942`, `kindlingai/tessera#3325`).
    ///
    /// - Drafts candidate tokens with `DFlash 2` / `MTP` / `Suffix`, aligns the draft cursor
    ///   across deterministic forced spans via `CompiledGrammar::walk_forced_spec_drafts`,
    ///   and verifies the entire mixed forced + draft window in ONE batched target pass
    ///   (`0-ULP` identical to grammar-masked `--spec 0`).
    /// - Strictly excludes `is_forced` tokens from `DFlash 2` `gate` / `CurveK` / `DraftPolicy`
    ///   acceptance counters (`walk_forced_drafts_excludes_forced_from_spec_accepted_942`).
    ///
    /// Returns `(emitted_tokens, non_forced_drafted, non_forced_accepted, forced_accepted)`.
    pub fn spec_decode_step_guided(
        &mut self,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
        grammar: &mut crate::grammar::CompiledGrammar,
    ) -> Result<(Vec<u32>, usize, usize, usize), String> {
        self.ctx.bind_current()?;
        self.has_decode_tokens = true;
        // Order solo reads after asynchronous batched GDN and PLE writes.
        self.wait_pending_gdn_commit()?;
        let cap = max_k.min(Q4_VERIFY_MAX_B - 1).min(7);
        if !low_ir::df2_nonzero_len_1153_ir(cap as u64) {
            let bs = grammar.allow_bitset().clone();
            self.set_allow_bitset(&bs)?;
            let t = self.forward_token(cur_tok, true)?;
            grammar.advance_token(t);
            return Ok((vec![t], 0, 0, 0));
        }

        self.spec_windows += 1;
        let t_step = Instant::now();
        let slot = self.active_slot;

        // 1. Obtain raw speculative drafts from active drafter (`DFlash 2` / `MTP` / `Suffix`).
        let mut used_df2 = false;
        let raw_drafts: Vec<u32> = if self.dflash2.is_some() {
            used_df2 = true;
            let k_rec = cap.min(7);
            let (df2_drafts, _, _, _) = self.draft_dflash2_with_step0(cur_tok, k_rec)?;
            df2_drafts
        } else if self.mtp.is_some() {
            self.draft_mtp(cur_tok, cap.min(3))?
        } else {
            SuffixDrafter::draft_long_context(history, cur_tok, cap)
        };

        // 2. Align draft cursor across multiple deterministic forced spans (non-mutating lookahead).
        let plan = grammar.walk_forced_spec_drafts(&raw_drafts, cap);
        if !low_ir::df2_nonzero_len_1153_ir(plan.len() as u64) {
            let bs = grammar.allow_bitset().clone();
            self.set_allow_bitset(&bs)?;
            let t = self.forward_token(cur_tok, true)?;
            grammar.advance_token(t);
            if used_df2 {
                let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
                if let Some(df2) = &mut self.dflash2 {
                    df2.gate.observe(0, 0);
                    df2.curvek.observe_batch_step(&[(slot, 0, 0)], 0, step_ms);
                }
            }
            return Ok((vec![t], 0, 0, 0));
        }

        // 3. Batch-verify the mixed forced + draft window at `100% 0-ULP` and commit!
        let (emitted, acc) = self.verify_spec_tokens_guided(cur_tok, &plan, grammar)?;
        let non_forced_drafted = plan.count_non_forced_drafted();
        let non_forced_acc = plan.count_non_forced_accepted(acc);
        let forced_acc = acc.saturating_sub(non_forced_acc);
        if used_df2 {
            let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
            if let Some(df2) = &mut self.dflash2 {
                df2.gate.observe(non_forced_drafted, non_forced_acc);
                df2.curvek.observe_batch_step(
                    &[(slot, non_forced_drafted, non_forced_acc)],
                    non_forced_drafted,
                    step_ms,
                );
            }
        }
        Ok((emitted, non_forced_drafted, non_forced_acc, forced_acc))
    }

    /// Enables or disables `#912` stateful `SuffixCursor` continuation (default `true`; toggleable for ABBA).
    pub fn set_suffix_cursor_enabled(&mut self, enabled: bool) {
        self.suffix_cursors.enabled = enabled;
        if !enabled {
            self.suffix_cursors.clear_all();
        }
    }

    /// Multi-Slot wrapper around `spec_decode_step` for slot `slot` (`0..num_slots()`),
    /// preserving per-slot GDN/QSA/PLE/DFlash2 state isolation.
    pub fn spec_decode_slot(
        &mut self,
        slot: usize,
        history: &[u32],
        cur_tok: u32,
        max_k: usize,
    ) -> Result<(Vec<u32>, usize, usize, bool), String> {
        if !low_ir::ms_slot_in_bounds_1115_ir(slot as u64, self.num_slots() as u64) {
            return Err(format!(
                "slot {slot} out of range (num_slots={})",
                self.num_slots()
            ));
        }
        // Order solo reads after asynchronous batched GDN and PLE writes.
        self.wait_pending_gdn_commit()?;
        self.materialize_and_detach_slot_shared_prefix(slot)?;
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(slot);
        }
        self.swap_slot_state(slot);
        let res = self.spec_decode_step(history, cur_tok, max_k);
        self.swap_slot_state(slot);
        if let Some(df2) = &mut self.dflash2 {
            let _ = df2.select_seq(0);
        }
        res
    }
}

/// Window-consistent `SuffixDrafter` bypass threshold (`Issue #788`, proved in
/// `SpecVerify.lean::suffix_fill_threshold_reachable_788`):
/// for verify window `W = 1 + cap`, requires `min(cap, 8)` verbatim proposals to replace a
/// GPU drafter launch (`W = 8 / cap = 7 => 7`, `W >= 9 => 8`, `1 <= cap <= 7 => cap`).
#[inline]
pub const fn suffix_fill_threshold(cap: usize) -> usize {
    low_ir::mtp_suffix_fill_threshold_1116_ir(cap as u64) as usize
}

/// Pure exact-copy `SuffixDrafter` pre-draft selector (`Issue #788`), factored out of
/// `spec_decode_step` for deterministic CPU verification.
pub(crate) fn select_exact_copy_draft(
    history: &[u32],
    cur_tok: u32,
    pos: usize,
    cap: usize,
    has_dflash2: bool,
    mtp_ema_acc: Option<f32>,
) -> Vec<u32> {
    if !low_ir::df2_nonzero_len_1153_ir(cap as u64) {
        return Vec::new();
    }
    if has_dflash2 {
        if low_ir::mtp_pos_ge_df2_window_1116_ir(pos as u64) {
            let c = SuffixDrafter::copy_consensus(history, cur_tok, 10, cap, cap);
            if !low_ir::q4_mtp_commit_has_more_1366_ir(c.len() as u64, 4) {
                c
            } else {
                Vec::new()
            }
        } else {
            let c = SuffixDrafter::copy_run(history, cur_tok, 64, cap);
            if !low_ir::q4_mtp_commit_has_more_1366_ir(
                c.len() as u64,
                low_ir::mtp_suffix_fill_threshold_1116_ir(cap as u64),
            ) {
                c
            } else {
                Vec::new()
            }
        }
    } else if let Some(ema_acc) = mtp_ema_acc {
        if ema_acc >= 2.15 && low_ir::q4_mtp_commit_has_more_1366_ir(pos as u64, 2048) {
            let c = SuffixDrafter::copy_consensus(history, cur_tok, 4, cap.min(5), cap);
            if !low_ir::q4_mtp_commit_has_more_1366_ir(c.len() as u64, 3) {
                c
            } else {
                Vec::new()
            }
        } else {
            let c = SuffixDrafter::copy_consensus(history, cur_tok, 8, cap.min(7), cap);
            if !low_ir::q4_mtp_commit_has_more_1366_ir(c.len() as u64, 4) {
                c
            } else {
                Vec::new()
            }
        }
    } else {
        let c = SuffixDrafter::copy_run(history, cur_tok, 16, cap);
        if !low_ir::q4_mtp_commit_has_more_1366_ir(
            c.len() as u64,
            low_ir::mtp_suffix_fill_threshold_1116_ir(cap as u64),
        ) {
            c
        } else {
            Vec::new()
        }
    }
}

/// Multi-slot high-confidence `SuffixDrafter` bypass (`Issue #788`):
/// returns `Some(per_slot_drafts)` only when EVERY active slot in the batch satisfies
/// `copy_run(min_match = 64, k)` with `len >= suffix_fill_threshold(k)` (for `pos < 2048`)
/// or `copy_consensus(min_match = 10, k, k)` with `len >= 4.min(k)` (for `pos >= 2048`).
/// Fails closed (`None`) on the very first non-matching slot so normal prompts pay ~0 overhead.
pub(crate) fn try_batch_suffix_drafts(
    histories: &[&[u32]],
    cur_toks: &[u32],
    slot_positions: &[usize],
    k: usize,
) -> Option<Vec<Vec<u32>>> {
    if !low_ir::mtp_batch_suffix_args_valid_1116_ir(
        k as u64,
        histories.len() as u64,
        cur_toks.len() as u64,
        slot_positions.len() as u64,
    ) {
        return None;
    }
    let thresh = suffix_fill_threshold(k);
    let long_thresh = low_ir::mtp_batch_suffix_long_thresh_1116_ir(k as u64) as usize;
    let mut out = Vec::with_capacity(histories.len());
    for i in 0..histories.len() {
        let c = if low_ir::mtp_pos_ge_df2_window_1116_ir(slot_positions[i] as u64) {
            let v = SuffixDrafter::copy_consensus(histories[i], cur_toks[i], 10, k, k);
            if v.len() >= long_thresh {
                v
            } else {
                return None;
            }
        } else {
            let v = SuffixDrafter::copy_run(histories[i], cur_toks[i], 64, k);
            if v.len() >= thresh {
                v
            } else {
                return None;
            }
        };
        out.push(c);
    }
    Some(out)
}

/// Adaptive copy-paste suffix matcher (`#841`, TensorFold / SuffixDecoding adaptation).
/// Searches strictly within the intra-request `history + [next_tok]` buffer (last 32K tokens)
/// for the longest exact suffix match (`>= min_match`), truncates at divergence when tied
/// multiple occurrences exist, and returns `(best_match_len, continuation_tokens)` sized via
/// [`SuffixDrafter::adaptive_burst_k`]. Returns `(0, Vec::new())` immediately on novel prose/chat.
pub(crate) const fn effective_suffix_burst_cap_774(
    cap: usize,
    max_ctx: usize,
    pos: usize,
) -> usize {
    crate::generated_low_ir::q4_effective_suffix_burst_cap_r2_ir(
        cap as u64,
        max_ctx as u64,
        pos as u64,
    ) as usize
}

#[cfg(test)]
pub(crate) fn copy_adaptive_burst_841(
    history: &[u32],
    next_tok: u32,
    min_match: usize,
    max_burst_k: usize,
) -> (usize, Vec<u32>) {
    let (m, out, _anchor) =
        copy_adaptive_burst_841_with_anchor(history, next_tok, min_match, max_burst_k, false);
    (m, out)
}

/// Internal anchor-returning variant of [`copy_adaptive_burst_841`] (`#912`):
/// returns `(best_match_len, continuation_tokens, Some(best_end))` so callers can arm the
/// O(1) stateful [`crate::spec_curvek::Q4SlotSuffixBank`] cursor. When `allow_full_history`
/// is true (`> 32K` long-context fallback on cursor miss), searches the entire prefix once to
/// anchor early-prompt spans so subsequent rounds follow in O(1) without scanning.
pub(crate) fn copy_adaptive_burst_841_with_anchor(
    history: &[u32],
    next_tok: u32,
    min_match: usize,
    max_burst_k: usize,
    allow_full_history: bool,
) -> (usize, Vec<u32>, Option<usize>) {
    let n = history.len() + 1;
    if !low_ir::mtp_adaptive_burst_args_valid_1116_ir(
        min_match as u64,
        max_burst_k as u64,
        n as u64,
    ) {
        return (0, Vec::new(), None);
    }
    let at = |i: usize| if i + 1 == n { next_tok } else { history[i] };
    let prev1 = at(n - 2);
    let scan_win =
        low_ir::q4_vf_select_u64_1366_ir(allow_full_history, usize::MAX as u64, 32_768) as usize;
    let min_end = n.saturating_sub(1).saturating_sub(scan_win).max(min_match);

    let mut hits = [(0usize, 0usize); 6];
    let mut n_hits = 0usize;
    for end in (min_end..n).rev() {
        // Fast 2-token pre-filter eliminates >99.9% of positions in 2 loads.
        if at(end - 1) != next_tok || at(end - 2) != prev1 {
            continue;
        }
        if !(3..=min_match).all(|j| at(end - j) == at(n - j)) {
            continue;
        }
        let mut m = min_match;
        while low_ir::q4_suffix_match_can_extend_1366_ir(m as u64, end as u64, n as u64)
            && at(end - m - 1) == at(n - m - 1)
        {
            m += 1;
        }
        hits[n_hits] = (end, m);
        n_hits += 1;
        if !low_ir::q4_mtp_commit_has_more_1366_ir(n_hits as u64, hits.len() as u64) {
            break;
        }
    }
    if !low_ir::df2_nonzero_len_1153_ir(n_hits as u64) {
        return (0, Vec::new(), None);
    }
    let mut best_idx = 0usize;
    for i in 1..n_hits {
        if low_ir::q4_mtp_commit_has_more_1366_ir(hits[best_idx].1 as u64, hits[i].1 as u64) {
            best_idx = i;
        }
    }
    let (best_end, best_m) = hits[best_idx];
    let target_k = SuffixDrafter::adaptive_burst_k(best_m, min_match, max_burst_k, 1, 1);
    if !low_ir::df2_nonzero_len_1153_ir(target_k as u64) {
        return (0, Vec::new(), None);
    }

    let cont = |end: usize, off: usize| -> u32 {
        let span = n - end;
        at(end + (off % span))
    };

    let mut second_m = 0usize;
    let mut max_agree_tied = 0usize;
    if low_ir::df2_nonzero_len_1153_ir(n_hits.saturating_sub(1) as u64) {
        for (i, &(other_end, other_m)) in hits[..n_hits].iter().enumerate() {
            if !low_ir::q4_mtp_graph_key_stale_1366_ir(i as u64, best_idx as u64) {
                continue;
            }
            if low_ir::q4_mtp_commit_has_more_1366_ir(second_m as u64, other_m as u64) {
                second_m = other_m;
            }
            if low_ir::q4_suffix_near_tie_1366_ir(other_m as u64, best_m as u64) {
                let ag = (0..target_k)
                    .take_while(|&k| cont(best_end, k) == cont(other_end, k))
                    .count();
                max_agree_tied = max_agree_tied.max(ag);
            }
        }
    }
    let take_len = low_ir::q4_suffix_disambig_take_1366_ir(
        n_hits as u64,
        best_m as u64,
        second_m as u64,
        max_agree_tied as u64,
        target_k as u64,
    ) as usize;
    if !low_ir::df2_nonzero_len_1153_ir(take_len as u64) {
        return (best_m, Vec::new(), None);
    }

    let mut out = Vec::with_capacity(take_len);
    for i in 0..take_len {
        out.push(cont(best_end, i));
    }
    (best_m, out, Some(best_end))
}

/// Stateful O(1) source-cursor wrapper over [`copy_adaptive_burst_841_with_anchor`] (`#912`):
/// 1. Attempts `bank.peek_continuation(slot, history, next_tok, max_burst_k)` in `O(delta)`.
///    On hit, stays locked onto the original source block (immune to later duplicate n-grams and
///    `> 32K` scan-window limits) and advances the cursor.
/// 2. On miss, resets the cursor and runs `copy_adaptive_burst_841_with_anchor` (with full-history
///    search when `bank.enabled && history.len() >= 32_768` so early blocks in `64K–256K` prompts
///    anchor once and then continue in O(1)).
pub(crate) fn copy_adaptive_burst_912(
    bank: &mut crate::spec_curvek::Q4SlotSuffixBank,
    slot: usize,
    history: &[u32],
    next_tok: u32,
    min_match: usize,
    max_burst_k: usize,
) -> (usize, Vec<u32>) {
    let n = history.len() + 1;
    if let Some((new_src, new_m, draft)) =
        bank.peek_continuation(slot, history, next_tok, max_burst_k)
    {
        let target_k = SuffixDrafter::adaptive_burst_k(new_m, min_match, max_burst_k, 1, 1);
        let take = target_k.min(draft.len());
        if take > 0 {
            bank.arm(slot, new_src, new_m, n);
            return (new_m, draft[..take].to_vec());
        }
    }
    bank.clear_slot(slot);
    let allow_full =
        low_ir::mtp_adaptive_burst_allow_full_1116_ir(bank.enabled, history.len() as u64);
    let (m, out, anchor) =
        copy_adaptive_burst_841_with_anchor(history, next_tok, min_match, max_burst_k, allow_full);
    if !out.is_empty() {
        if let Some(end_pos) = anchor {
            bank.arm(slot, end_pos, m, n);
        }
    }
    (m, out)
}

/// Stateful multi-slot variant of [`try_batch_suffix_overlay_841`] (`#912`):
/// maintains an isolated O(1) source cursor per physical slot `slots[i]`.
pub(crate) fn try_batch_suffix_overlay_912(
    bank: &mut crate::spec_curvek::Q4SlotSuffixBank,
    slots: &[usize],
    histories: &[&[u32]],
    cur_toks: &[u32],
    k: usize,
    max_c: usize,
) -> (bool, Vec<Option<Vec<u32>>>) {
    let c = histories.len();
    if !low_ir::mtp_batch_overlay_args_valid_1116_ir(
        k as u64,
        c as u64,
        max_c as u64,
        cur_toks.len() as u64,
        slots.len() as u64,
    ) {
        return (false, Vec::new());
    }
    let min_keep = low_ir::mtp_batch_suffix_long_thresh_1116_ir(k as u64) as usize;
    let mut per_slot: Vec<Option<Vec<u32>>> = Vec::with_capacity(c);
    let mut all_matched = true;
    let mut any_matched = false;
    for i in 0..c {
        let (_m, v) = copy_adaptive_burst_912(bank, slots[i], histories[i], cur_toks[i], 8, k);
        if v.len() >= min_keep {
            any_matched = true;
            per_slot.push(Some(v));
        } else {
            all_matched = false;
            per_slot.push(None);
        }
    }
    if !any_matched {
        return (false, Vec::new());
    }
    (all_matched, per_slot)
}

/// Adaptive per-slot multi-batch copy-paste suffix selector (`#841`):
/// - Returns `(all_matched, per_slot_options)` when `histories.len() <= max_c`.
/// - When `all_matched == true`, caller skips `DFlash 2` completely (0 ms GPU draft cost).
/// - When `all_matched == false` but some slots matched (`>= 4` verbatim tokens), caller runs
///   `DFlash 2` once and overlays the exact copy-paste tokens onto matching slots (0 extra verify columns!).
#[cfg(test)]
pub(crate) fn try_batch_suffix_overlay_841(
    histories: &[&[u32]],
    cur_toks: &[u32],
    k: usize,
    max_c: usize,
) -> (bool, Vec<Option<Vec<u32>>>) {
    let c = histories.len();
    if k == 0 || c == 0 || c > max_c || c != cur_toks.len() {
        return (false, Vec::new());
    }
    let min_keep = 4usize.min(k);
    let mut per_slot: Vec<Option<Vec<u32>>> = Vec::with_capacity(c);
    let mut all_matched = true;
    let mut any_matched = false;
    for i in 0..c {
        let (_m, v) = copy_adaptive_burst_841(histories[i], cur_toks[i], 8, k);
        if v.len() >= min_keep {
            any_matched = true;
            per_slot.push(Some(v));
        } else {
            all_matched = false;
            per_slot.push(None);
        }
    }
    if !any_matched {
        return (false, Vec::new());
    }
    (all_matched, per_slot)
}

/// Per-row grammar masks + uniquely forced token IDs for one guided verify window (`#958`).
pub(crate) struct GuidedRowMasks {
    pub(crate) row_masks: Vec<Option<crate::grammar::AllowBitset>>,
    pub(crate) forced_toks: Vec<Option<u32>>,
}

/// Explicit guided verify payload (`#958`): keeps `is_guided = true` unambiguous even before
/// deferred row masks are materialized behind an already-captured 40-layer body CUDA Graph.
pub(crate) enum GuidedVerifyInput<'a> {
    None,
    Prepared(GuidedRowMasks),
    Deferred {
        plan: &'a crate::grammar::ForcedDraftPlan,
        grammar: &'a mut crate::grammar::CompiledGrammar,
    },
}

/// Pure-state-semantics row-mask builder for one guided verify window (`#958`):
/// - Clones `grammar`'s logical state into a temporary `sim` (never advances `grammar` itself).
/// - Populates `grammar`'s state->bitset LRU cache as its only side effect.
/// - Depends strictly on `(plan, d_len, grammar)` — completely independent of target 40-layer body outputs.
/// - Preserves `#952` `hUnique` (`count_allowed() == 1`) checks on every forced draft row and the bonus row.
pub(crate) fn build_guided_row_masks_958(
    plan: &crate::grammar::ForcedDraftPlan,
    d_len: usize,
    grammar: &mut crate::grammar::CompiledGrammar,
) -> GuidedRowMasks {
    let b = 1 + d_len;
    let mut sim = grammar.clone_state_snapshot();
    let mut row_masks: Vec<Option<crate::grammar::AllowBitset>> = Vec::with_capacity(b);
    let mut forced_toks: Vec<Option<u32>> = Vec::with_capacity(b);
    for j in 0..b.min(Q4_VERIFY_MAX_B_SSOT) {
        match low_ir::mtp_guided_row_kind_1116_ir(
            j as u64,
            d_len as u64,
            j < d_len && plan.is_forced[j],
        ) {
            0 => {
                // Guard `#952`: only bypass masking when `hUnique` (`count_allowed() == 1` with
                // exact token `plan.tokens[j]`) actually holds; otherwise fail closed to masked argmax!
                if sim.unique_allowed_token_in_state(sim.state(), sim.is_awaiting_control_opener())
                    == Some(plan.tokens[j])
                {
                    row_masks.push(None);
                    forced_toks.push(Some(plan.tokens[j]));
                } else {
                    row_masks.push(Some(
                        grammar
                            .allow_bitset_for_state(sim.state(), sim.is_awaiting_control_opener())
                            .clone(),
                    ));
                    forced_toks.push(None);
                }
                sim.advance_token(plan.tokens[j]);
            }
            1 => {
                // Bonus row (`#952`): force ONLY when `count_allowed() == 1` (`hUnique`)!
                if let Some(f_bonus) =
                    sim.unique_allowed_token_in_state(sim.state(), sim.is_awaiting_control_opener())
                {
                    row_masks.push(None);
                    forced_toks.push(Some(f_bonus));
                } else {
                    row_masks.push(Some(
                        grammar
                            .allow_bitset_for_state(sim.state(), sim.is_awaiting_control_opener())
                            .clone(),
                    ));
                    forced_toks.push(None);
                }
            }
            _ => {
                row_masks.push(Some(
                    grammar
                        .allow_bitset_for_state(sim.state(), sim.is_awaiting_control_opener())
                        .clone(),
                ));
                forced_toks.push(None);
                sim.advance_token(plan.tokens[j]);
            }
        }
    }
    GuidedRowMasks {
        row_masks,
        forced_toks,
    }
}

#[inline]
pub(crate) fn materialize_guided_row_masks_958(
    guided: GuidedVerifyInput<'_>,
    d_len: usize,
) -> GuidedRowMasks {
    match guided {
        GuidedVerifyInput::Prepared(p) => p,
        GuidedVerifyInput::Deferred { plan, grammar } => {
            build_guided_row_masks_958(plan, d_len, grammar)
        }
        GuidedVerifyInput::None => unreachable!("materialize called on unguided input"),
    }
}

/// Gate predicate matching Lean 4 `canOverlapGuidedVerify958` (`spec/LeanSonic/Proofs/GrammarBitset.lean`).
#[inline]
pub(crate) fn can_overlap_guided_verify_958(
    use_graph: bool,
    use_guided_body_graph: bool,
    had_existing_prefix_graph: bool,
    overlap_mode_enabled: bool,
) -> bool {
    low_ir::mtp_can_overlap_guided_verify_1116_ir(
        use_graph,
        use_guided_body_graph,
        had_existing_prefix_graph,
        overlap_mode_enabled,
    )
}

/// Single-source-of-truth decision for whether guided verify uses `CertHead` masked greedy
/// (skipping dense `lm_head_launch` into `logits_b` -> requiring `logits_dirty = true` +
/// `d_logits_dirty_allow_bitset` snapshot for `read_logits()` parity, `#953`).
#[inline]
pub(crate) fn guided_verify_uses_cert_head_953(
    non_forced: usize,
    certified_rounding: bool,
    has_cert_head: bool,
    is_bf16_lm_head: bool,
) -> bool {
    low_ir::mtp_guided_uses_cert_head_1116_ir(
        non_forced as u64,
        certified_rounding,
        has_cert_head,
        is_bf16_lm_head,
    )
}

/// Maximum allowed token IDs per non-forced row for `#969` direct sparse BF16 LM-head evaluation.
pub(crate) const GUIDED_FEW_ALLOWED_MAX_T_969: usize =
    crate::generated_spec::Q4_GUIDED_FEW_ALLOWED_MAX_T_969_SSOT;

/// By-value CUDA kernel parameter struct matching `Q4FewAllowedPlan969` in
/// `kernels/include/qwen4/05_spec_verify_and_mask.cuh` (exact `2,076 B`, `align 4`, `0` padding).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Q4FewAllowedPlan969 {
    pub(crate) ids: [u32; 512],
    pub(crate) row_off: [u16; 9],
    pub(crate) row_idx: [u8; 8],
    pub(crate) _pad: [u8; 2],
}

/// Extract ascending eligible token IDs (excluding `forbid_id`) for every non-forced row in a
/// guided verify window (`b <= 8`, `#969`).
/// Returns `Some((plan, n_rows))` **iff** `n_rows >= 1` AND **every** non-forced row has
/// `2 <= count <= max_per_row`; otherwise returns `None` (fail closed to existing head path).
pub(crate) fn build_guided_few_allowed_plan_969(
    row_masks: &[Option<crate::grammar::AllowBitset>],
    b: usize,
    forbid_id: i32,
    max_per_row: usize,
) -> Option<(Q4FewAllowedPlan969, usize)> {
    if !low_ir::mtp_few_allowed_header_ok_1116_ir(b as u64, max_per_row as u64) {
        return None;
    }
    let mut plan = Q4FewAllowedPlan969 {
        ids: [0u32; 512],
        row_off: [0u16; 9],
        row_idx: [0u8; 8],
        _pad: [0u8; 2],
    };
    let mut n_rows = 0usize;
    let mut cursor = 0usize;
    for (j, m_opt) in row_masks
        .iter()
        .enumerate()
        .take(b.min(Q4_VERIFY_MAX_B_SSOT))
    {
        let Some(bs) = m_opt else { continue };
        let start = cursor;
        let words = bs.as_u32_slice();
        let n_vocab = bs.n_vocab();
        let mut count = 0usize;
        for (wi, &word) in words
            .iter()
            .take(Q4_VOCAB_1336_SSOT.div_ceil(32))
            .enumerate()
        {
            let mut w = word;
            while low_ir::df2_nonzero_len_1153_ir(w as u64) {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let tid = (wi << 5) + bit;
                if !low_ir::q4_mtp_commit_has_more_1366_ir(tid as u64, n_vocab as u64) {
                    break;
                }
                if forbid_id >= 0 && low_ir::df2_dims_match_1153_ir(tid as u64, forbid_id as u64) {
                    continue;
                }
                count += 1;
                if low_ir::mtp_few_allowed_overflow_1116_ir(
                    count as u64,
                    max_per_row as u64,
                    cursor as u64,
                ) {
                    return None;
                }
                plan.ids[cursor] = tid as u32;
                cursor += 1;
            }
        }
        if low_ir::q4_mtp_commit_has_more_1366_ir(count as u64, 2) {
            return None;
        }
        plan.row_idx[n_rows] = j as u8;
        plan.row_off[n_rows] = start as u16;
        n_rows += 1;
        plan.row_off[n_rows] = cursor as u16;
    }
    if !low_ir::df2_nonzero_len_1153_ir(n_rows as u64) {
        None
    } else {
        Some((plan, n_rows))
    }
}

/// Check whether a guided verify window (`2 <= b <= 8`) has ALL `b` rows (including bonus row)
/// non-forced (`Some(bs)`), vocabulary length `Q4_VOCAB`, bit-identical `as_u32_slice()`,
/// and strictly more than 1 eligible token after excluding `forbid_id` (`#1019`).
/// `mode`: `0` = off (Arm A), `1` = `2..=3` (Arm B), `2` = `4..=8` (Arm C), `3` = `2..=8` (Arm D).
pub(crate) fn match_guided_identical_window_mask_1019(
    row_masks: &[Option<crate::grammar::AllowBitset>],
    b: usize,
    forbid_id: i32,
    mode: u8,
) -> Option<&crate::grammar::AllowBitset> {
    if !low_ir::mtp_identical_window_width_ok_1116_ir(mode as u64, b as u64) || row_masks.len() != b
    {
        return None;
    }
    let first = row_masks[0].as_ref()?;
    let expected_words = Q4_VOCAB_1336_SSOT / 32;
    if first.n_vocab() != Q4_VOCAB_1336_SSOT || first.as_u32_slice().len() != expected_words {
        return None;
    }
    let first_words = first.as_u32_slice();
    let mut elig = 0u32;
    for (wi, &word) in first_words.iter().take(Q4_VOCAB_1336_SSOT / 32).enumerate() {
        let mut w = word;
        if low_ir::q4_mtp_tok_in_vocab_1366_ir(forbid_id >= 0, forbid_id.max(0) as u64) {
            let fid = forbid_id as usize;
            if low_ir::df2_dims_match_1153_ir((fid >> 5) as u64, wi as u64) {
                w &= !(1u32 << (fid & 31));
            }
        }
        if low_ir::df2_nonzero_len_1153_ir(w as u64) {
            elig += w.count_ones();
            if !low_ir::q4_mtp_commit_has_more_1366_ir(elig as u64, 2) {
                break;
            }
        }
    }
    if low_ir::q4_mtp_commit_has_more_1366_ir(elig as u64, 2) {
        return None;
    }
    for m_opt in &row_masks[1..b.min(Q4_VERIFY_MAX_B_SSOT)] {
        let bs = m_opt.as_ref()?;
        if bs.n_vocab() != Q4_VOCAB_1336_SSOT || bs.as_u32_slice() != first_words {
            return None;
        }
    }
    Some(first)
}

#[cfg(test)]
pub(crate) mod tests_788 {
    use super::*;

    fn make_verbatim_repeat(span_len: usize, tail_len: usize) -> (Vec<u32>, u32, Vec<u32>) {
        // Unique ascending block of `span_len + tail_len` tokens, followed by a separator,
        // then a second copy of the first `span_len` tokens whose final token is `cur_tok`.
        let block: Vec<u32> = (1000u32..(1000 + (span_len + tail_len) as u32)).collect();
        let mut hist = Vec::with_capacity(block.len() + 1 + span_len);
        hist.extend_from_slice(&block);
        hist.push(999_999);
        hist.extend_from_slice(&block[..span_len - 1]);
        let cur_tok = block[span_len - 1];
        let expected_tail = block[span_len..span_len + tail_len].to_vec();
        (hist, cur_tok, expected_tail)
    }

    #[test]
    fn suffix_fill_threshold_w8_triggers_on_64_token_verbatim_run_788() {
        assert_eq!(suffix_fill_threshold(7), 7);
        assert_eq!(suffix_fill_threshold(8), 8);
        assert_eq!(suffix_fill_threshold(15), 8);
        assert_eq!(suffix_fill_threshold(4), 4);

        let (hist, cur_tok, expected) = make_verbatim_repeat(64, 15);
        // W = 8 (spec_k = 7, cap = 7) with DFlash2 active and pos < 2048:
        // Pre-fix `c.len() >= 8` returned empty (RED); post-fix `>= suffix_fill_threshold(7)`
        // returns all 7 verbatim proposals (GREEN).
        let got_w8 = select_exact_copy_draft(&hist, cur_tok, 256, 7, true, None);
        assert_eq!(
            got_w8,
            expected[..7].to_vec(),
            "W=8 (cap=7) must trigger SuffixDrafter bypass on 64-tok verbatim run"
        );

        // W = 16 (cap = 15) still triggers with all 15 proposals:
        let got_w16 = select_exact_copy_draft(&hist, cur_tok, 256, 15, true, None);
        assert_eq!(got_w16, expected);

        // No-drafter fallback (`min_match = 16`, `cap = 7`) also triggers at W = 8:
        let (hist16, cur16, exp16) = make_verbatim_repeat(16, 7);
        let got_nodraft = select_exact_copy_draft(&hist16, cur16, 128, 7, false, None);
        assert_eq!(got_nodraft, exp16);

        // Non-repeating normal prose/conv has 0 false triggers:
        let normal: Vec<u32> = (10u32..300u32).collect();
        assert!(select_exact_copy_draft(&normal, 300, 290, 7, true, None).is_empty());

        // Multi-slot batch bypass fires when all slots match, and fails closed if any slot misses:
        let hists_all = [hist.as_slice(), hist.as_slice()];
        let curs_all = [cur_tok, cur_tok];
        let pos_all = [256usize, 512usize];
        let batch_ok = try_batch_suffix_drafts(&hists_all, &curs_all, &pos_all, 7)
            .expect("all-matching batch must bypass DFlash2");
        assert_eq!(batch_ok.len(), 2);
        assert_eq!(batch_ok[0], expected[..7].to_vec());
        assert_eq!(batch_ok[1], expected[..7].to_vec());

        let hists_mixed = [hist.as_slice(), normal.as_slice()];
        let curs_mixed = [cur_tok, 300];
        assert!(try_batch_suffix_drafts(&hists_mixed, &curs_mixed, &pos_all, 7).is_none());
    }

    #[test]
    fn adaptive_copy_paste_suffix_burst_and_batch_overlay_841() {
        // 1. Adaptive burst width scales monotonically with match length and respects verify cap & C gate
        assert_eq!(SuffixDrafter::adaptive_burst_k(5, 8, 15, 1, 8), 0);
        assert_eq!(SuffixDrafter::adaptive_burst_k(8, 8, 15, 1, 8), 8);
        assert_eq!(SuffixDrafter::adaptive_burst_k(12, 8, 15, 1, 8), 12);
        assert_eq!(SuffixDrafter::adaptive_burst_k(16, 8, 15, 1, 8), 15);
        assert_eq!(SuffixDrafter::adaptive_burst_k(32, 8, 15, 1, 8), 15);
        assert_eq!(SuffixDrafter::adaptive_burst_k(32, 8, 15, 9, 8), 0);

        // 2. 10-token verbatim match bursts 8 tokens; 20-token verbatim match bursts full 15 tokens (B=16)
        let (h10, c10, e10) = make_verbatim_repeat(10, 15);
        let (m10, d10) = copy_adaptive_burst_841(&h10, c10, 8, 15);
        assert_eq!(m10, 10);
        assert_eq!(d10, e10[..8]);

        let (h20, c20, e20) = make_verbatim_repeat(20, 15);
        let (m20, d20) = copy_adaptive_burst_841(&h20, c20, 8, 15);
        assert_eq!(m20, 20);
        assert_eq!(d20, e20);

        // 3. Novel non-repeating prose returns empty with zero false triggers
        let prose: Vec<u32> = (100u32..500u32).collect();
        let (mp, dp) = copy_adaptive_burst_841(&prose, 500, 8, 15);
        assert_eq!(mp, 0);
        assert!(dp.is_empty());

        // 4. Multi-slot overlay: all-match skips DFlash2; mixed batch overlays only matching slots;
        //    concurrency > max_c returns (false, empty) cleanly!
        let (all_hit, ov_all) = try_batch_suffix_overlay_841(&[&h20, &h10], &[c20, c10], 7, 8);
        assert!(all_hit);
        assert_eq!(ov_all[0].as_deref(), Some(&e20[..7]));
        assert_eq!(ov_all[1].as_deref(), Some(&e10[..7]));

        let (all_mix, ov_mix) = try_batch_suffix_overlay_841(&[&h20, &prose], &[c20, 500], 7, 8);
        assert!(!all_mix);
        assert_eq!(ov_mix[0].as_deref(), Some(&e20[..7]));
        assert!(ov_mix[1].is_none());

        let (gated_hit, gated_ov) = try_batch_suffix_overlay_841(&[&h20, &h10], &[c20, c10], 7, 1);
        assert!(!gated_hit);
        assert!(gated_ov.is_empty());
    }

    #[test]
    fn red_green_774_suffix_burst_respects_caller_cap_and_never_overshoots_rem() {
        // Issue #774 Surprise Audit catch:
        // Previously, `spec_decode_step` clamped `max_burst` only to `(Q4_VERIFY_MAX_B - 1)` and
        // `max_ctx - pos - 1`, ignoring the caller's `max_k` (`rem - 1`). When `rem <= 15` on a
        // repeating prompt, `copy_adaptive_burst_841` emitted up to 16 tokens, overshooting `gen`,
        // advancing `gpu.pos` past the returned token slice, and failing `multiseq` 0-ULP logits parity.
        let (h20, c20, e20) = make_verbatim_repeat(20, 15);
        for rem in 1usize..=16 {
            let max_k = rem - 1;
            let burst_cap = effective_suffix_burst_cap_774(max_k, 8192, 188);
            assert!(
                burst_cap <= max_k,
                "burst_cap ({burst_cap}) must never exceed caller max_k ({max_k}) for rem={rem}"
            );
            let (_m, draft) = copy_adaptive_burst_841(&h20, c20, 8, burst_cap);
            assert!(
                draft.len() <= max_k,
                "suffix burst drafted {} tokens > max_k={max_k} (would overshoot rem={rem})",
                draft.len()
            );
            if max_k >= 8 {
                assert_eq!(draft, e20[..max_k.min(15)]);
            }
        }
        // Context-boundary clamp still holds
        assert_eq!(effective_suffix_burst_cap_774(15, 200, 195), 4);
        assert_eq!(effective_suffix_burst_cap_774(15, 200, 199), 0);
    }

    /// Real Red->Green test for Issue `#912` (`Q4SlotSuffixBank` stateful O(1) cursor):
    /// 1. Duplicate 8-gram `X` in early Block A vs later Block B: stateless `copy_adaptive_burst_841`
    ///    sees a tied divergence (`0` tokens) or jumps to B, while `copy_adaptive_burst_912` stays
    ///    locked onto Block A (`100%` continuation).
    /// 2. `> 32K` (`40,000`-token) long-context early-prompt recall: stateless 32K window misses
    ///    completely (`0` tokens), while `copy_adaptive_burst_912` anchors once and continues in O(1)!
    /// 3. Per-slot isolation in `try_batch_suffix_overlay_912` + idempotent `peek_continuation`.
    #[test]
    fn q4_stateful_suffix_cursor_duplicate_ngram_and_long_ctx_40k_912() {
        use crate::spec_curvek::Q4SlotSuffixBank;

        // Part 1: > 32K (40,000-token) early prompt block recall + O(1) continuation
        let block_a: Vec<u32> = (10_000..10_048).collect();
        let mut hist = Vec::with_capacity(40_100);
        hist.extend_from_slice(&block_a);
        // 40,000 distinct filler tokens push `block_a` strictly outside the 32K scan window.
        for i in 0..40_000u32 {
            hist.push(100_000 + i);
        }
        // Start copying the first 12 tokens of `block_a`.
        hist.extend_from_slice(&block_a[..11]);
        let cur0 = block_a[11];

        // Red baseline (stateless 32K window): returns empty because `block_a` is > 32K back!
        let (_, stateless_draft) = copy_adaptive_burst_841(&hist, cur0, 8, 15);
        assert!(
            stateless_draft.is_empty(),
            "stateless 32K window cannot reach 40K-back block"
        );

        // Green (`#912` stateful cursor): anchors at `block_a[12]` and continues in O(1)!
        let mut bank = Q4SlotSuffixBank::new();
        let (_, d0) = copy_adaptive_burst_912(&mut bank, 0, &hist, cur0, 8, 15);
        assert_eq!(
            d0,
            block_a[12..24],
            "first anchor must capture Block A continuation"
        );
        assert!(bank.get(0).is_some());

        // Advance history by 8 accepted tokens and check idempotent O(1) continuation.
        hist.push(cur0);
        hist.extend_from_slice(&block_a[12..19]);
        let cur1 = block_a[19];
        let p1 = bank
            .peek_continuation(0, &hist, cur1, 15)
            .expect("O(1) peek hit");
        let p2 = bank
            .peek_continuation(0, &hist, cur1, 15)
            .expect("idempotent peek");
        assert_eq!(p1, p2, "peek_continuation must be strictly idempotent");
        let (_, d1) = copy_adaptive_burst_912(&mut bank, 0, &hist, cur1, 8, 15);
        assert_eq!(
            d1,
            block_a[20..35],
            "O(1) continuation must draft next 15 tokens verbatim"
        );

        // Part 2: Duplicate 8-gram jump resistance (Block A vs later Block B)
        let prefix_a: Vec<u32> = (1_000..1_012).collect();
        let shared_x: Vec<u32> = (5_000..5_008).collect();
        let cont_a: Vec<u32> = (2_000..2_016).collect();
        let prefix_b: Vec<u32> = (3_000..3_012).collect();
        let cont_b: Vec<u32> = (4_000..4_016).collect();
        let mut h_dup = Vec::new();
        h_dup.extend_from_slice(&prefix_a);
        h_dup.extend_from_slice(&shared_x);
        h_dup.extend_from_slice(&cont_a);
        h_dup.push(999_991);
        h_dup.extend_from_slice(&prefix_b);
        h_dup.extend_from_slice(&shared_x);
        h_dup.extend_from_slice(&cont_b);
        h_dup.push(999_992);
        h_dup.extend_from_slice(&prefix_a[..11]);
        let c_dup0 = prefix_a[11];

        let mut bank2 = Q4SlotSuffixBank::new();
        let (_, bd0) = copy_adaptive_burst_912(&mut bank2, 1, &h_dup, c_dup0, 8, 8);
        assert_eq!(bd0, shared_x);
        // Commit `shared_x` and verify cursor stays locked in Block A (`cont_a`), never Block B!
        h_dup.push(c_dup0);
        h_dup.extend_from_slice(&shared_x[..7]);
        let c_dup1 = shared_x[7];
        let (_, bd1) = copy_adaptive_burst_912(&mut bank2, 1, &h_dup, c_dup1, 8, 8);
        assert_eq!(bd1, cont_a[..8]);
        assert!(
            bank2.get(0).is_none(),
            "slot 1 cursor must not bleed into slot 0"
        );
    }

    #[test]
    fn red_green_953_guided_cert_head_threshold_and_three_non_forced_rows() {
        use crate::grammar::{CompiledGrammar, GrammarState, JsonSchema};
        // Exact #953 CPU repro: 2 normal rows + 1 bonus row = 3 non-forced rows!
        let schema = JsonSchema::from_json_str(r#"{"type":"string"}"#).unwrap();
        let mut g = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vec![b"\"".to_vec(), b"a".to_vec(), b"b".to_vec(), vec![]],
            vec![3],
            8,
        );
        assert!(g.advance_token(0));
        let p = g.walk_forced_spec_drafts(&[1, 2], 2);
        assert_eq!(p.is_forced, vec![false, false]);
        for &t in &p.tokens {
            assert!(g.advance_token(t));
        }
        assert!(g.unique_forced_span().is_empty());
        // Single-source-of-truth threshold: non_forced = 0, 1, 2, 3 all use CertHead (`logits_dirty = true`);
        // non_forced = 4 uses dense `lm_head_launch` (`logits_dirty = false`); certified_rounding forces dense!
        for nf in 0..=3 {
            assert!(
                guided_verify_uses_cert_head_953(nf, false, true, true),
                "nf={nf} must mark used_cert_head=true (#953)"
            );
        }
        assert!(!guided_verify_uses_cert_head_953(4, false, true, true));
        assert!(!guided_verify_uses_cert_head_953(3, true, true, true));
        assert!(guided_verify_uses_cert_head_953(0, true, false, false));
    }

    #[test]
    fn guided_row_masks_958_helper_and_overlap_gate_safety() {
        use crate::grammar::{CompiledGrammar, GrammarState, JsonSchema};
        // Overlap gate fires ONLY when all 4 invariants hold (existing 40/40 resident Graph hit + mode=2):
        assert!(can_overlap_guided_verify_958(true, true, true, true));
        assert!(!can_overlap_guided_verify_958(false, true, true, true)); // spill / slot!=0 / graph_failed
        assert!(!can_overlap_guided_verify_958(true, false, true, true)); // unguided / 0 resident
        assert!(!can_overlap_guided_verify_958(true, true, false, true)); // first capture / post-2048 clear
        assert!(!can_overlap_guided_verify_958(true, true, true, false)); // mode 0/1

        // Pure-state-semantics check: `build_guided_row_masks_958` does NOT advance `grammar` logical state
        // and produces bit-identical `(row_masks, forced_toks)` across repeated calls (Arm A == Arm B == Arm C)!
        let schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap();
        let vocab = vec![
            b"{\"a\": \"".to_vec(),
            b"hi".to_vec(),
            b"\"}".to_vec(),
            vec![],
        ];
        let mut g_a = CompiledGrammar::new(
            GrammarState::from_json_schema(schema.clone()),
            vocab.clone(),
            vec![3],
            16,
        );
        let mut g_c =
            CompiledGrammar::new(GrammarState::from_json_schema(schema), vocab, vec![3], 16);
        let plan = g_a.walk_forced_spec_drafts(&[0, 1, 2, 3], 4);
        assert!(!plan.is_empty());
        let state_before = g_c.state().clone();
        let m_a = build_guided_row_masks_958(&plan, plan.tokens.len(), &mut g_a);
        let m_c = build_guided_row_masks_958(&plan, plan.tokens.len(), &mut g_c);
        assert_eq!(
            g_c.state(),
            &state_before,
            "build_guided_row_masks_958 must not advance logical grammar state"
        );
        assert_eq!(m_a.forced_toks, m_c.forced_toks);
        assert_eq!(m_a.row_masks.len(), m_c.row_masks.len());
        for (ra, rc) in m_a.row_masks.iter().zip(m_c.row_masks.iter()) {
            assert_eq!(
                ra.as_ref().map(|b| b.as_u32_slice()),
                rc.as_ref().map(|b| b.as_u32_slice())
            );
        }
    }

    #[test]
    fn guided_few_allowed_plan_extraction_and_abi_969() {
        use crate::grammar::AllowBitset;

        // 1. Exact C ABI layout matching `Q4FewAllowedPlan969` in `05_spec_verify_and_mask.cuh`
        assert_eq!(core::mem::size_of::<Q4FewAllowedPlan969>(), 2076);
        assert_eq!(core::mem::align_of::<Q4FewAllowedPlan969>(), 4);
        assert_eq!(core::mem::offset_of!(Q4FewAllowedPlan969, ids), 0);
        assert_eq!(core::mem::offset_of!(Q4FewAllowedPlan969, row_off), 2048);
        assert_eq!(core::mem::offset_of!(Q4FewAllowedPlan969, row_idx), 2066);

        let make_bs = |ids: &[usize]| {
            let mut bs = AllowBitset::new_empty(Q4_VOCAB);
            for &id in ids {
                bs.allow(id);
            }
            bs
        };

        // 2. Boundary counts: 0 -> None, 1 -> None, 2 -> Some, 64 -> Some, 65 -> None
        assert!(build_guided_few_allowed_plan_969(&[Some(make_bs(&[]))], 1, -1, 64).is_none());
        assert!(build_guided_few_allowed_plan_969(&[Some(make_bs(&[42]))], 1, -1, 64).is_none());
        let (p2, n2) =
            build_guided_few_allowed_plan_969(&[Some(make_bs(&[1000, 7]))], 1, -1, 64).unwrap();
        assert_eq!(n2, 1);
        assert_eq!(p2.row_idx[0], 0);
        assert_eq!(&p2.ids[0..2], &[7, 1000]); // strictly ascending!

        // 3. forbid_id reduces count 2 -> 1 -> MUST fail closed to None
        assert!(
            build_guided_few_allowed_plan_969(&[Some(make_bs(&[7, 1000]))], 1, 7, 64).is_none()
        );
        // forbid_id reduces count 3 -> 2 -> Some with forbid_id omitted
        let (pf, nf) =
            build_guided_few_allowed_plan_969(&[Some(make_bs(&[7, 1000, 248_000]))], 1, 1000, 64)
                .unwrap();
        assert_eq!(nf, 1);
        assert_eq!(&pf.ids[0..2], &[7, 248_000]);

        // 4. Exact T=64 passes, T+1=65 rejects, mixed forced (None) + non-forced preserves original row_idx
        let ids64: Vec<usize> = (0..64).map(|k| k * 37 + 3).collect();
        let ids65: Vec<usize> = (0..65).map(|k| k * 37 + 3).collect();
        let masks_ok = vec![
            None,
            Some(make_bs(&ids64)),
            None,
            Some(make_bs(&[5, 9, 13])),
        ];
        let (pm, nm) = build_guided_few_allowed_plan_969(&masks_ok, 4, -1, 64).unwrap();
        assert_eq!(nm, 2);
        assert_eq!(pm.row_idx[0], 1);
        assert_eq!(pm.row_idx[1], 3);
        assert_eq!((pm.row_off[0], pm.row_off[1], pm.row_off[2]), (0, 64, 67));
        assert_eq!(&pm.ids[64..67], &[5, 9, 13]);

        let masks_over = vec![Some(make_bs(&[5, 9])), Some(make_bs(&ids65))];
        assert!(build_guided_few_allowed_plan_969(&masks_over, 2, -1, 64).is_none());

        // 5. All-forced (`n_rows == 0`) or `b > 8` fails closed to None
        assert!(build_guided_few_allowed_plan_969(&[None, None], 2, -1, 64).is_none());
        let nine = vec![Some(make_bs(&[1, 2])); 9];
        assert!(build_guided_few_allowed_plan_969(&nine, 9, -1, 64).is_none());
    }

    #[test]
    fn guided_identical_window_mask_matcher_1019() {
        use crate::grammar::AllowBitset;

        let mut base = AllowBitset::new_empty(Q4_VOCAB);
        for id in [0usize, 17, 1023, 123_456, Q4_VOCAB - 1] {
            base.allow(id);
        }
        // 1. All 7 widths `b = 2..=8` match under mode 3 (Arm D), split cleanly between B (2..=3) & C (4..=8)
        for b in 2..=8 {
            let rows = vec![Some(base.clone()); b];
            assert!(match_guided_identical_window_mask_1019(&rows, b, -1, 0).is_none());
            assert_eq!(
                match_guided_identical_window_mask_1019(&rows, b, -1, 1).is_some(),
                (2..=3).contains(&b)
            );
            assert_eq!(
                match_guided_identical_window_mask_1019(&rows, b, -1, 2).is_some(),
                (4..=8).contains(&b)
            );
            assert!(match_guided_identical_window_mask_1019(&rows, b, -1, 3).is_some());
        }
        // b = 1 and b = 9 rejected
        assert!(match_guided_identical_window_mask_1019(&[Some(base.clone())], 1, -1, 3).is_none());
        let rows9 = vec![Some(base.clone()); 9];
        assert!(match_guided_identical_window_mask_1019(&rows9, 9, -1, 3).is_none());

        // 2. Single-bit difference in ANY row (including bonus row) MUST reject
        for b in [2usize, 4, 8] {
            for flip_row in 1..b {
                for bit_id in [0usize, 31, 32, 123_455, Q4_VOCAB - 2, Q4_VOCAB - 1] {
                    let mut rows = vec![Some(base.clone()); b];
                    let mut mod_bs = base.clone();
                    if mod_bs.is_allowed(bit_id) {
                        mod_bs.disallow(bit_id);
                    } else {
                        mod_bs.allow(bit_id);
                    }
                    rows[flip_row] = Some(mod_bs);
                    assert!(
                        match_guided_identical_window_mask_1019(&rows, b, -1, 3).is_none(),
                        "1-bit diff at row={flip_row} bit={bit_id} must reject"
                    );
                }
            }
            // Mixed forced row (`None`) at ANY position MUST reject
            for none_row in 0..b {
                let mut rows = vec![Some(base.clone()); b];
                rows[none_row] = None;
                assert!(match_guided_identical_window_mask_1019(&rows, b, -1, 3).is_none());
            }
        }

        // 3. Empty set, 1 allowed, and 2 allowed with 1 forbidden -> MUST reject
        let empty = AllowBitset::new_empty(Q4_VOCAB);
        assert!(match_guided_identical_window_mask_1019(
            &[Some(empty.clone()), Some(empty)],
            2,
            -1,
            3
        )
        .is_none());
        let mut one = AllowBitset::new_empty(Q4_VOCAB);
        one.allow(42);
        assert!(
            match_guided_identical_window_mask_1019(&[Some(one.clone()), Some(one)], 2, -1, 3)
                .is_none()
        );
        let mut two = AllowBitset::new_empty(Q4_VOCAB);
        two.allow(42);
        two.allow(99);
        assert!(match_guided_identical_window_mask_1019(
            &[Some(two.clone()), Some(two.clone())],
            2,
            42,
            3
        )
        .is_none());
        assert!(match_guided_identical_window_mask_1019(
            &[Some(two.clone()), Some(two)],
            2,
            100,
            3
        )
        .is_some());
    }
}

// Qwen4 tokenizer punctuation only. Repair a whitespace split after an opening
// array, or combine two punctuation pieces after a confident prefix. These
// are *drafts*: no token enters the history without target verification.
pub(crate) fn adjust_json_draft(
    cur: u32,
    history: &[u32],
    draft: &mut Vec<u32>,
    raw: &[(u32, f32)],
) {
    const ARRAY: u32 = crate::generated_spec::Q4_JSON_TOK_ARRAY_SSOT; // [
    const NEWLINE: u32 = crate::generated_spec::Q4_JSON_TOK_NEWLINE_SSOT;
    const SPACE: u32 = crate::generated_spec::Q4_JSON_TOK_SPACE_SSOT;
    const QUOTE_AFTER_SPACE: u32 = crate::generated_spec::Q4_JSON_TOK_QUOTE_AFTER_SPACE_SSOT;
    const KEY_AFTER_SPACE: u32 = crate::generated_spec::Q4_JSON_TOK_KEY_AFTER_SPACE_SSOT; // ' {"'
    const KEY_OPEN: u32 = crate::generated_spec::Q4_JSON_TOK_KEY_OPEN_SSOT; // '{"'
    const KEY_END: u32 = crate::generated_spec::Q4_JSON_TOK_KEY_END_SSOT; // '":'
    if cur == ARRAY && raw.len() >= 5 && raw[0].0 == NEWLINE && raw[0].1 >= 0.5 {
        let key = if raw[1].0 == SPACE && raw[2].0 == QUOTE_AFTER_SPACE {
            Some(3)
        } else if raw[1].0 == KEY_OPEN {
            Some(2)
        } else {
            None
        };
        if let Some(k) = key {
            if raw[k].1 > 0.70 && raw[k + 1].0 == KEY_END {
                draft.clear();
                draft.extend([NEWLINE, SPACE, KEY_AFTER_SPACE, raw[k].0, KEY_END]);
                return;
            }
        }
    }
    if !low_ir::mtp_json_compact_eligible_1116_ir(draft.len() as u64, raw.len() as u64) {
        return;
    }
    let Some(j) =
        (3..draft.len() - 1).find(|&j| raw[j].1 < 0.70 && raw[..j].iter().all(|p| p.1 > 0.95))
    else {
        return;
    };
    // A compact JSON record boundary can be a single token. Only propose the
    // compact form if the recent prefix has no space-prefixed delimiters.
    if draft[j] == 2069
        && draft[j + 1] == KEY_AFTER_SPACE
        && !history[history.len().saturating_sub(24)..]
            .iter()
            .any(|&t| matches!(t, QUOTE_AFTER_SPACE | KEY_AFTER_SPACE | 313 | 498))
    {
        draft[j] = 35607; // '},{"'
        draft.remove(j + 1);
    }
}

#[cfg(test)]
pub(crate) mod draft_spacing_tests {
    use super::adjust_json_draft;
    #[test]
    fn indentation_keeps_the_predicted_key_and_limits_width() {
        let mut draft = vec![198, 220];
        adjust_json_draft(
            58,
            &[],
            &mut draft,
            &[(198, 0.8), (220, 0.8), (328, 0.4), (42, 0.9), (763, 0.6)],
        );
        assert_eq!(draft, [198, 220, 5046, 42, 763]);
        let mut d = vec![198, 4754, 7];
        adjust_json_draft(
            58,
            &[],
            &mut d,
            &[(198, 0.8), (4754, 0.7), (7, 0.9), (763, 0.8), (123, 0.5)],
        );
        assert_eq!(d, [198, 220, 5046, 7, 763]);
    }
    #[test]
    fn preserve_spacing_unless_compact_and_confident() {
        let raw = [
            (13, 0.99),
            (14, 0.99),
            (15, 0.98),
            (2069, 0.65),
            (5046, 0.7),
            (25, 0.99),
        ];
        let mut d: Vec<_> = raw.iter().map(|p| p.0).collect();
        let orig = d.clone();
        adjust_json_draft(2, &[328], &mut d, &raw);
        assert_eq!(d, orig);
        adjust_json_draft(2, &[], &mut d, &raw[..3]);
        assert_eq!(d, orig);
        adjust_json_draft(2, &[], &mut d, &raw);
        assert_eq!(d, [13, 14, 15, 35607, 25]);
    }
}

// The engine owns one set of events. Its request reset clears only the feedback.
pub(crate) struct OnlineSpec {
    pub(crate) feed: Feedback,
    pub(crate) events: [usize; 4],
    pub(crate) ctx: std::sync::Arc<CudaContextHandle>,
}
impl OnlineSpec {
    pub(crate) fn new(ctx: std::sync::Arc<CudaContextHandle>) -> Self {
        Self {
            feed: Feedback::default(),
            events: [0; 4],
            ctx,
        }
    }
    pub(crate) fn reset(&mut self) {
        self.feed = Feedback::default();
    }
    pub(crate) fn mark(&mut self, i: usize) -> Result<(), String> {
        unsafe {
            if self.events[i] == 0 {
                let mut ev = std::ptr::null_mut();
                check_cu(
                    (self.ctx.api.cuEventCreate)(&mut ev, 0),
                    "spec timing create",
                )?;
                self.events[i] = ev as usize;
            }
            check_cu(
                (self.ctx.api.cuEventRecord)(
                    self.events[i] as *mut c_void,
                    self.ctx.compute_stream,
                ),
                "spec timing record",
            )?;
        }
        Ok(())
    }
    pub(crate) fn elapsed(&self, a: usize, b: usize) -> Result<f32, String> {
        let mut ms = 0.;
        unsafe {
            check_cu(
                (self.ctx.api.cuEventSynchronize)(self.events[b] as *mut c_void),
                "spec timing wait",
            )?;
            let elapsed = self
                .ctx
                .api
                .cuEventElapsedTime
                .ok_or_else(|| "CUDA event timing unavailable".to_owned())?;
            check_cu(
                elapsed(
                    &mut ms,
                    self.events[a] as *mut c_void,
                    self.events[b] as *mut c_void,
                ),
                "spec timing elapsed",
            )?;
        }
        Ok(ms * 1000.)
    }
}
impl Drop for OnlineSpec {
    fn drop(&mut self) {
        for &ev in &self.events {
            if ev != 0 {
                unsafe {
                    let _ = (self.ctx.api.cuEventDestroy_v2)(ev as *mut c_void);
                }
            }
        }
    }
}
// All times in microseconds. A new controller is constructed for each request.
#[derive(Clone, Copy)]
pub(crate) struct Feedback {
    pub(crate) steps: f32,
    pub(crate) us: f32,
    pub(crate) tokens: f32,
    pub(crate) rows: f32,
    pub(crate) accepts: f32,
    pub(crate) cost: f32,
    pub(crate) m: f32,
    pub(crate) a: f32,
    pub(crate) idle: usize,
}
impl Default for Feedback {
    fn default() -> Self {
        Self {
            steps: 6.,
            us: 7. * 6800.,
            tokens: 15.,
            rows: 18.,
            accepts: 9.,
            cost: 510.,
            m: 2500.,
            a: 600.,
            idle: 0,
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Action {
    // Call MTP below mt. dc/ac/mc gate cumulative mass on the primary,
    // alternate and MTP chains, respectively. Width includes the anchor.
    pub(crate) mt: f32,
    pub(crate) dc: f32,
    pub(crate) ac: f32,
    pub(crate) mc: f32,
    pub(crate) width: usize,
    pub(crate) k: usize,
}
impl Feedback {
    pub(crate) fn choose(&self) -> Action {
        let cold = self.m < 0.;
        let hit = self.accepts / self.rows.max(1.);
        let width = low_ir::mtp_feedback_width_1116_ir(cold, hit < 0.35, hit <= 0.56) as usize;
        let mut dc: f32 = if cold {
            0.44
        } else if hit < 0.44 {
            0.25
        } else {
            0.34
        };
        let mut ac: f32 = if self.a < 0. {
            0.36
        } else if cold {
            0.24
        } else {
            0.18
        };
        let mut mc: f32 = if cold { 0.30 } else { 0.26 };
        let mut mt: f32 = if low_ir::mtp_feedback_backoff_active_1116_ir(cold, self.idle as u64) {
            0.
        } else {
            0.8
        };
        // Amortized fixed cost in microseconds per emitted token.
        let tax = 5000. * self.steps / self.tokens;
        if (2650.0..2900.0).contains(&tax) && hit >= 0.42 {
            dc = dc.min(0.22);
            mt = mt.max(0.60);
            ac = ac.min(0.20);
            mc = mc.min(0.18);
        }
        if tax < 2650. && hit >= 0.54 {
            dc = 0.40;
            mt = mt.max(0.15);
            ac = 0.28;
            mc = 0.26;
        }
        Action {
            mt,
            dc,
            ac,
            mc,
            width,
            k: 7,
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update(
        &mut self,
        n: usize,
        h: [usize; 3],
        unique: [usize; 3],
        call: bool,
        side: bool,
        us: f32,
        mtp: f32,
    ) {
        let span = 3.0;
        // Avoid changing a decision on small timing differences.
        let rate = ((self.us / self.tokens) / 500.).round() * 500.;
        let price = (self.cost / 250.).round().max(1.) * 250.;
        let mtp = if call {
            (mtp.clamp(200., 900.) / 200.).round() * 200.
        } else {
            0.
        };
        let acc = *h.iter().max().unwrap();
        // Credit only the extra accepted prefix. Charge only nonshared rows.
        let value = |j: usize| {
            let extra = low_ir::mtp_feedback_extra_acc_1116_ir(
                h[j] as u64,
                h[(j + 1) % 3] as u64,
                h[(j + 2) % 3] as u64,
            ) as usize;
            (extra as f32) * rate - price * (unique[j] as f32)
        };
        if call {
            self.m =
                (self.m * (1. - 1. / span) + value(2) - mtp.clamp(80., 900.)).clamp(-3200., 7500.);
        }
        self.idle = low_ir::mtp_feedback_next_idle_1116_ir(call, self.idle as u64) as usize;
        if side {
            self.a = (self.a * 0.91 + value(1)).clamp(-3500., 5600.);
        }
        let keep = 0.93;
        self.steps = self.steps * keep + 1.;
        self.us = self.us * keep + us.clamp(3800., 11000.);
        self.tokens = self.tokens * keep + (acc + 1) as f32;
        self.rows = self.rows * keep + n as f32;
        self.accepts = self.accepts * keep + acc as f32;
        if low_ir::mtp_feedback_cost_sample_ok_1116_ir(n as u64) {
            let sample = ((us - mtp - 5800.) / (n - 1) as f32).clamp(300., 800.);
            self.cost = self.cost * 0.94 + sample * 0.06;
        }
    }
}
pub(crate) fn route_unique(chains: &[Vec<(u32, f32)>; 3], lens: [usize; 3]) -> [usize; 3] {
    std::array::from_fn(|j| {
        let common = (0..3)
            .filter(|&k| j != k)
            .map(|k| {
                chains[j]
                    .iter()
                    .zip(&chains[k])
                    .take(lens[k])
                    .take_while(|(a, b)| a.0 == b.0)
                    .count()
            })
            .max()
            .unwrap_or(0);
        low_ir::mtp_route_unique_len_1116_ir(lens[j] as u64, common as u64) as usize
    })
}
// Insert shared prefixes only once. The highest-scoring route is emitted last.
#[derive(Default)]
pub(crate) struct SelectNode {
    pub(crate) tok: u32,
    pub(crate) children: Vec<usize>,
}
pub(crate) fn select_dfs(
    nodes: &[SelectNode],
    node: usize,
    from: i32,
    level: usize,
    out: &mut Vec<u32>,
    parent: &mut [i32; Q4_VERIFY_MAX_B],
    depth: &mut [usize; Q4_VERIFY_MAX_B],
) {
    let idx = out.len();
    parent[idx] = from;
    depth[idx] = level;
    out.push(nodes[node].tok);
    for &c in nodes[node].children.iter().rev() {
        select_dfs(nodes, c, idx as i32, level + 1, out, parent, depth);
    }
}
pub(crate) fn select_tree(
    root: u32,
    chains: &[Vec<(u32, f32)>; 3],
    cutoff: [f32; 3],
    cap: usize,
    width: usize,
) -> (
    Vec<u32>,
    [i32; Q4_VERIFY_MAX_B],
    [usize; Q4_VERIFY_MAX_B],
    [usize; 3],
) {
    let width = low_ir::mtp_select_tree_clamp_width_1116_ir(width as u64) as usize;
    let mut nodes = Vec::with_capacity(width);
    nodes.push(SelectNode {
        tok: root,
        children: Vec::new(),
    });
    let mut opts = Vec::with_capacity(16);
    for (h, chain) in chains.iter().enumerate() {
        let same_first = chains[2]
            .first()
            .zip(chains[0].first())
            .is_some_and(|(m, d)| m.0 == d.0);
        if low_ir::mtp_select_tree_skip_alt_1116_ir(h as u64, same_first, same_first) {
            continue;
        }
        let mut prob = 1.0;
        for (j, &(tok, cf)) in chain.iter().take(cap).enumerate() {
            if !cf.is_finite() {
                break;
            }
            prob *= cf.clamp(0., 1.);
            let cutoff = if low_ir::mtp_select_tree_use_min_cutoff_1116_ir(h as u64, j as u64) {
                cutoff[h].min(0.26)
            } else {
                cutoff[h]
            };
            if prob < cutoff {
                break;
            }
            opts.push((prob, h, j, tok));
        }
    }
    opts.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut cursor = [0usize; 3];
    let mut lens = [0usize; 3];
    for (_, h, j, tok) in opts {
        let prev = cursor[h];
        let idx = if let Some(&old) = nodes[prev]
            .children
            .iter()
            .find(|&&ix| nodes[ix].tok == tok)
        {
            old
        } else {
            if !low_ir::mtp_select_tree_can_add_node_1116_ir(nodes.len() as u64, width as u64) {
                break;
            }
            let new = nodes.len();
            nodes.push(SelectNode {
                tok,
                children: Vec::new(),
            });
            nodes[prev].children.push(new);
            new
        };
        lens[h] = j + 1;
        cursor[h] = idx;
    }
    let mut tokens = Vec::with_capacity(nodes.len());
    let mut parent = [-1; Q4_VERIFY_MAX_B];
    let mut depth = [0usize; Q4_VERIFY_MAX_B];
    select_dfs(&nodes, 0, -1, 0, &mut tokens, &mut parent, &mut depth);
    (tokens, parent, depth, lens)
}

#[test]
pub(crate) fn adaptive_q6_deduplicates_prefixes_and_bounds_tree_width() {
    let chains = [
        vec![(1, 0.7), (2, 0.8), (3, 0.7)],
        vec![(4, 0.4)],
        vec![(1, 0.9), (5, 0.5)],
    ];
    let (t, p, d, l) = select_tree(9, &chains, [0.1; 3], 7, 8);
    assert_eq!(l, [3, 0, 2]);
    assert_eq!(route_unique(&chains, l), [2, 0, 1]);
    assert_eq!(t.iter().filter(|&&id| id == 1).count(), 1);
    assert!(WeaverTreePlan::pack_plan(t, p, d, 1).is_some());
    for w in 1..=8 {
        let (t, _, d, _) = select_tree(9, &chains, [0.1; 3], 2, w);
        assert!(t.len() <= w && d.iter().all(|&x| x <= 2));
    }
    let invalid = [vec![(1, f32::NAN)], vec![], vec![]];
    assert_eq!(select_tree(9, &invalid, [0.; 3], 7, 8).0, vec![9]);
}
#[test]
pub(crate) fn adaptive_q6_backs_off_then_retries_unprofitable_mtp() {
    let mut feed = Feedback::default();
    for _ in 0..6 {
        feed.update(6, [0; 3], [2; 3], true, true, 8000., 800.);
    }
    assert_eq!(feed.choose().mt, 0.);
    assert_eq!(feed.choose().width, 4);
    for _ in 0..7 {
        feed.update(3, [0; 3], [1, 2, 0], false, true, 6000., 0.);
    }
    assert!(feed.choose().mt > 0.);
}

#[cfg(test)]
#[test]
pub(crate) fn test_1366_checked_verify_k_keep_fail_closed() {
    assert_eq!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(0, 8, 0, 4096).unwrap(),
        0
    );
    assert_eq!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(1, 1, 0, 4096).unwrap(),
        1
    );
    assert_eq!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(8, 8, 4088, 4096).unwrap(),
        8
    );
    assert!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(9, 8, 0, 4096).is_err(),
        "k_keep > draft_len must fail closed"
    );
    assert!(
        Qwen4GpuEngine::checked_verify_k_keep_1366(8, 8, 4089, 4096).is_err(),
        "pos + k_keep > max_ctx must fail closed"
    );
}
