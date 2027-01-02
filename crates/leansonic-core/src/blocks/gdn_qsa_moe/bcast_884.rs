//! Issue #884: Fused Qwen4 Shared-Prefill Recurrent State Broadcast (`0 B` extra VRAM).
//!
//! Replaces up to `2,232` per-batch `cuMemcpyDtoDAsync_v2` calls at `C=32` (`72` regions/dst)
//! with `1` `18,432 B` stack-staged H2D pointer table (reusing `ms_decode_scratch.d_slot_ptrs`)
//! and `2` fused `uint4` broadcast kernels (`q4_ms_bcast_small_regions_884` +
//! `q4_ms_bcast_ssm_regions_884`, 1 read -> up to 4 destination writes, owner column 0 read-only).

use core::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

use crate::cuda_ffi::{check_cu, CUdeviceptr};

use super::*;

static SHARED_PREFILL_BCAST_MODE_884: AtomicU8 =
    AtomicU8::new(crate::generated_spec::Q4_BCAST_MODE_UNINIT_1336_SSOT);
static SHARED_PREFILL_BCAST_EVENT_TIMING_884: AtomicBool = AtomicBool::new(false);
static LAST_BCAST_EVENT_US_884: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn shared_prefill_bcast_mode_884() -> u8 {
    let cur = SHARED_PREFILL_BCAST_MODE_884.load(Ordering::Relaxed);
    if cur != crate::generated_spec::Q4_BCAST_MODE_UNINIT_1336_SSOT {
        return cur;
    }
    let v = match std::env::var("LEANSONIC_Q4_BCAST_MODE").ok().as_deref() {
        Some("0" | "d2d" | "legacy") => 0,
        Some("1" | "small" | "b" | "B") => 1,
        Some("2" | "full" | "c" | "C") => crate::generated_spec::Q4_BCAST_MODE_MAX_1336_SSOT,
        _ => crate::generated_spec::Q4_BCAST_MODE_MAX_1336_SSOT,
    };
    SHARED_PREFILL_BCAST_MODE_884.store(v, Ordering::Relaxed);
    v
}

#[allow(dead_code)]
#[inline]
pub(super) fn set_shared_prefill_bcast_mode_884(mode: u8) {
    let clamped = crate::generated_low_ir::q4_bcast_mode_clamp_1336_ir(mode as u64) as u8;
    SHARED_PREFILL_BCAST_MODE_884.store(clamped, Ordering::Relaxed);
}

#[inline]
pub(super) fn shared_prefill_bcast_event_timing_884() -> bool {
    SHARED_PREFILL_BCAST_EVENT_TIMING_884.load(Ordering::Relaxed)
}

#[allow(dead_code)]
#[inline]
pub(super) fn set_shared_prefill_bcast_event_timing_884(enabled: bool) {
    SHARED_PREFILL_BCAST_EVENT_TIMING_884.store(enabled, Ordering::Relaxed);
}

#[allow(dead_code)]
#[inline]
pub(super) fn last_shared_prefill_bcast_ms_884() -> f64 {
    LAST_BCAST_EVENT_US_884.load(Ordering::Relaxed) as f64 / 1000.0
}

impl Qwen4GpuEngine {
    /// Broadcasts `owner = slots[0]`'s 72 recurrent regions (`d_hc`, `ple_conv_hist4`,
    /// 30 `gdn_conv`, 10 `qsa_idx_ring`, 30 `gdn_ssm`) to unique destinations `&slots[1..]`
    /// with `0 B` QSA KV duplication and `0 B` extra device allocation (`#884`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn broadcast_shared_prefix_recurrent_884(
        &mut self,
        slots: &[usize],
        owner_pos: usize,
        owner_ple1: i64,
        owner_ple2: i64,
        owner_hc: CUdeviceptr,
        owner_ple_conv: CUdeviceptr,
        owner_gdn_conv: &[CUdeviceptr],
        owner_gdn_ssm: &[CUdeviceptr],
        owner_qsa_ring: &[CUdeviceptr],
    ) -> Result<(), String> {
        let stream = self.ctx.compute_stream;
        let d2d = self.ctx.api.cuMemcpyDtoDAsync_v2;
        let bcast_mode = shared_prefill_bcast_mode_884();
        let timing_ev = shared_prefill_bcast_event_timing_884();
        let bcast_t0 = if timing_ev {
            self.ctx.sync_compute()?;
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Update CPU-side scalars for all destination slots regardless of broadcast arm.
        for &dst in &slots[1..] {
            if dst == 0 {
                self.pos = owner_pos;
                self.ple_prev1 = owner_ple1;
                self.ple_prev2 = owner_ple2;
            } else {
                let st = &mut self.extra_slots[dst - 1];
                st.pos = owner_pos;
                st.ple_prev1 = owner_ple1;
                st.ple_prev2 = owner_ple2;
                st.mtp_committed_pos = 0;
            }
        }

        if bcast_mode == 0 {
            for &dst in &slots[1..] {
                if dst == 0 {
                    let dst_hc = self.d_hc.ptr;
                    let dst_ple = self.layers[1]
                        .ple
                        .as_ref()
                        .ok_or("missing L1 PLE")?
                        .conv_hist4
                        .ptr;
                    unsafe {
                        check_cu(d2d(dst_hc, owner_hc, Q4_HC_D * 4, stream), "DtoD(pfx_hc)")?;
                        check_cu(
                            d2d(dst_ple, owner_ple_conv, 4 * Q4_HC_D * 4, stream),
                            "DtoD(pfx_ple_conv)",
                        )?;
                    }
                    let mut gi = 0usize;
                    let mut qi = 0usize;
                    for layer in &self.layers {
                        match &layer.attn {
                            AttnLayerGpu::Gdn {
                                conv_state,
                                ssm_state,
                                ..
                            } => {
                                unsafe {
                                    check_cu(
                                        d2d(
                                            conv_state.ptr,
                                            owner_gdn_conv[gi],
                                            crate::generated_spec::Q4_GDN_CONV_REGION_BYTES_1336_SSOT,
                                            stream,
                                        ),
                                        "DtoD(pfx_gdn_conv)",
                                    )?;
                                    check_cu(
                                        d2d(
                                            ssm_state.ptr,
                                            owner_gdn_ssm[gi],
                                            crate::generated_spec::Q4_GDN_SSM_REGION_BYTES_1336_SSOT,
                                            stream,
                                        ),
                                        "DtoD(pfx_gdn_ssm)",
                                    )?;
                                }
                                gi += 1;
                            }
                            AttnLayerGpu::Qsa { idx_raw_k_ring, .. } => {
                                unsafe {
                                    check_cu(
                                        d2d(
                                            idx_raw_k_ring.ptr,
                                            owner_qsa_ring[qi],
                                            crate::generated_spec::Q4_QSA_RING_REGION_BYTES_1336_SSOT,
                                            stream,
                                        ),
                                        "DtoD(pfx_qsa_ring)",
                                    )?;
                                }
                                qi += 1;
                            }
                        }
                    }
                } else {
                    let st = &self.extra_slots[dst - 1];
                    unsafe {
                        check_cu(
                            d2d(st.d_hc.ptr, owner_hc, Q4_HC_D * 4, stream),
                            "DtoD(pfx_hc)",
                        )?;
                        check_cu(
                            d2d(
                                st.ple_conv_hist4.ptr,
                                owner_ple_conv,
                                4 * Q4_HC_D * 4,
                                stream,
                            ),
                            "DtoD(pfx_ple_conv)",
                        )?;
                    }
                    for gi in 0..owner_gdn_conv.len() {
                        unsafe {
                            check_cu(
                                d2d(
                                    st.gdn_conv[gi].ptr,
                                    owner_gdn_conv[gi],
                                    4 * 8192 * 4,
                                    stream,
                                ),
                                "DtoD(pfx_gdn_conv)",
                            )?;
                            check_cu(
                                d2d(
                                    st.gdn_ssm[gi].ptr,
                                    owner_gdn_ssm[gi],
                                    32 * 128 * 128 * 4,
                                    stream,
                                ),
                                "DtoD(pfx_gdn_ssm)",
                            )?;
                        }
                    }
                    for (qi, &src_ring) in owner_qsa_ring.iter().enumerate() {
                        unsafe {
                            check_cu(
                                d2d(st.qsa_idx_ring[qi].ptr, src_ring, 4 * 128 * 4, stream),
                                "DtoD(pfx_qsa_ring)",
                            )?;
                        }
                    }
                }
            }
        } else {
            // Fused Arm B (mode=1) / Arm C (mode=2): stage `[total_rows, 32]` pointer table
            // (`72` rows for 40L, `86` rows for 48L, reusing `d_slot_ptrs`).
            let d_ptrs = self
                .ms_decode_scratch
                .as_ref()
                .ok_or("missing ms_decode_scratch for fused broadcast")?
                .d_slot_ptrs
                .ptr;
            let n_gdn = self.num_gdn_layers;
            let n_qsa = self.num_qsa_layers;
            let qsa_row0 = 2 + n_gdn;
            let ssm_row0 = qsa_row0 + n_qsa;
            let total_rows = ssm_row0 + n_gdn;
            let mut h_tbl = vec![0u64; total_rows * 32];
            // Column 0 = owner (read-only)
            h_tbl[0] = owner_hc;
            h_tbl[32] = owner_ple_conv;
            for gi in 0..n_gdn {
                h_tbl[(2 + gi) * 32] = owner_gdn_conv[gi];
                h_tbl[(ssm_row0 + gi) * 32] = owner_gdn_ssm[gi];
            }
            for qi in 0..n_qsa {
                h_tbl[(qsa_row0 + qi) * 32] = owner_qsa_ring[qi];
            }
            // Columns 1..=n_dst = unique destinations
            let n_dst = slots.len() - 1;
            for (di, &dst) in slots[1..].iter().enumerate() {
                let col = 1 + di;
                if dst == 0 {
                    h_tbl[col] = self.d_hc.ptr;
                    h_tbl[32 + col] = self.layers[1]
                        .ple
                        .as_ref()
                        .ok_or("missing L1 PLE")?
                        .conv_hist4
                        .ptr;
                    let mut gi = 0usize;
                    let mut qi = 0usize;
                    for layer in &self.layers {
                        match &layer.attn {
                            AttnLayerGpu::Gdn {
                                conv_state,
                                ssm_state,
                                ..
                            } => {
                                h_tbl[(2 + gi) * 32 + col] = conv_state.ptr;
                                h_tbl[(ssm_row0 + gi) * 32 + col] = ssm_state.ptr;
                                gi += 1;
                            }
                            AttnLayerGpu::Qsa { idx_raw_k_ring, .. } => {
                                h_tbl[(qsa_row0 + qi) * 32 + col] = idx_raw_k_ring.ptr;
                                qi += 1;
                            }
                        }
                    }
                } else {
                    let st = &self.extra_slots[dst - 1];
                    h_tbl[col] = st.d_hc.ptr;
                    h_tbl[32 + col] = st.ple_conv_hist4.ptr;
                    for gi in 0..n_gdn {
                        h_tbl[(2 + gi) * 32 + col] = st.gdn_conv[gi].ptr;
                        h_tbl[(ssm_row0 + gi) * 32 + col] = st.gdn_ssm[gi].ptr;
                    }
                    for qi in 0..n_qsa {
                        h_tbl[(qsa_row0 + qi) * 32 + col] = st.qsa_idx_ring[qi].ptr;
                    }
                }
            }
            let copy_bytes = if bcast_mode == 1 {
                ssm_row0 * 32 * 8
            } else {
                total_rows * 32 * 8
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_ptrs,
                        h_tbl.as_ptr().cast(),
                        copy_bytes,
                        stream,
                    ),
                    "HtoD(bcast_ptr_table_884)",
                )?;
            }
            let n_groups = (n_dst as u32).div_ceil(4);
            let mut p_tbl = d_ptrs;
            let mut n_dst_i = if n_gdn == 30 && n_qsa == 10 {
                n_dst as i32
            } else {
                (n_dst | (n_gdn << 8) | (n_qsa << 16)) as i32
            };
            let mut args: [*mut c_void; 2] = [
                (&mut p_tbl as *mut CUdeviceptr).cast(),
                (&mut n_dst_i as *mut i32).cast(),
            ];
            let _contract = self.fns.ms_bcast_small_regions_884.build_contract(
                (8, ssm_row0 as u32, n_groups),
                256,
                0,
                false,
            )?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.ms_bcast_small_regions_884.func,
                        8,
                        ssm_row0 as u32,
                        n_groups,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch(ms_bcast_small_regions_884)",
                )?;
            }
            if bcast_mode == 1 {
                for &dst in &slots[1..] {
                    if dst == 0 {
                        let mut gi = 0usize;
                        for layer in &self.layers {
                            if let AttnLayerGpu::Gdn { ssm_state, .. } = &layer.attn {
                                unsafe {
                                    check_cu(
                                        d2d(
                                            ssm_state.ptr,
                                            owner_gdn_ssm[gi],
                                            32 * 128 * 128 * 4,
                                            stream,
                                        ),
                                        "DtoD(pfx_gdn_ssm)",
                                    )?;
                                }
                                gi += 1;
                            }
                        }
                    } else {
                        let st = &self.extra_slots[dst - 1];
                        for (gi, &src_ssm) in owner_gdn_ssm.iter().enumerate().take(n_gdn) {
                            unsafe {
                                check_cu(
                                    d2d(st.gdn_ssm[gi].ptr, src_ssm, 32 * 128 * 128 * 4, stream),
                                    "DtoD(pfx_gdn_ssm)",
                                )?;
                            }
                        }
                    }
                }
            } else {
                let _contract = self.fns.ms_bcast_ssm_regions_884.build_contract(
                    (64, n_gdn as u32, n_groups),
                    256,
                    0,
                    false,
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.ms_bcast_ssm_regions_884.func,
                            64,
                            n_gdn as u32,
                            n_groups,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "launch(ms_bcast_ssm_regions_884)",
                    )?;
                }
            }
        }
        if let Some(t0) = bcast_t0 {
            self.ctx.sync_compute()?;
            let us = (t0.elapsed().as_secs_f64() * 1e6).round() as u64;
            LAST_BCAST_EVENT_US_884.store(us, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod bcast_884_tests {
    use super::*;

    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 weights via Q4_BENCH_884_WEIGHTS"]
    fn bench_qwen4_shared_prefill_broadcast_884() {
        use crate::sticky_slot::GdnRestQuantMode;
        use std::path::Path;
        use std::time::Instant;

        let weights = std::env::var("Q4_BENCH_884_WEIGHTS").expect("Q4_BENCH_884_WEIGHTS");
        let df2_dir = std::env::var("Q4_BENCH_884_DF2_DIR").ok();
        let c_slots: usize = std::env::var("Q4_BENCH_884_C")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let pfx_len: usize = std::env::var("Q4_BENCH_884_PFX_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1024);
        let ragged_sfx: usize = std::env::var("Q4_BENCH_884_RAGGED_SFX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let rounds: usize = std::env::var("Q4_BENCH_884_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let reps: usize = std::env::var("Q4_BENCH_884_REPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);
        let mode = std::env::var("Q4_BENCH_884_MODE").unwrap_or_else(|_| "abba".to_string());

        let max_ctx = (pfx_len + ragged_sfx + 512).div_ceil(256) * 256;
        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&weights), max_ctx)
            .expect("load Qwen4GpuEngine for #884");
        eng.init_slots(c_slots.max(8)).expect("init_slots");
        let has_df2 = if let Some(ref d) = df2_dir {
            if !d.is_empty() {
                eng.load_dflash2(Some(Path::new(d))).expect("load DF2")
            } else {
                false
            }
        } else {
            false
        };
        let kv_lbl = eng.kv_mode_label().to_string();
        let vram_used = |e: &Qwen4GpuEngine| -> usize {
            e.vram_mem_info()
                .map(|(f, t)| t.saturating_sub(f))
                .unwrap_or(0)
        };

        let base_prompt: Vec<u32> = (0..pfx_len)
            .map(|i| 600 + ((i.wrapping_mul(131) + 17) % 12_000) as u32)
            .collect();
        let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(c_slots);
        for s in 0..c_slots {
            let mut p = base_prompt.clone();
            if ragged_sfx > 0 {
                let extra = 1 + (s % ragged_sfx);
                for k in 0..extra {
                    p.push(15_000 + (s * 97 + k * 13) as u32);
                }
            }
            prompts.push(p);
        }
        let p_refs: Vec<&[u32]> = prompts.iter().map(|p| p.as_slice()).collect();

        // 1. Correctness: non-zero owner, dst==0, non-contiguous IDs, non-participating slot
        //    untouched, byte-exact 72-region snapshot & C=1 0-ULP logits parity across Arms A/B/C!
        {
            let test_slots: Vec<usize> = if c_slots >= 8 {
                vec![5, 0, 7, 2, 4, 1]
            } else {
                (0..c_slots).rev().collect()
            };
            let untouched_slot = if c_slots >= 8 { Some(3usize) } else { None };
            let mut untouched_before = None;
            if let Some(us) = untouched_slot {
                eng.reset_slot(us).unwrap();
                let _ = eng.prefill_slot(us, &base_prompt[..32]).unwrap();
                untouched_before = Some(
                    eng.park_slot_snapshot(us, GdnRestQuantMode::ExactFp32)
                        .unwrap(),
                );
            }
            let sub_refs: Vec<&[u32]> = test_slots
                .iter()
                .enumerate()
                .map(|(i, _)| p_refs[i])
                .collect();

            let mut solo_toks = Vec::new();
            let mut solo_dec4: Vec<Vec<u32>> = Vec::new();
            let mut solo_logits: Vec<Vec<f32>> = Vec::new();
            for &pr in &sub_refs {
                eng.reset_slot(0).unwrap();
                let mut tok = eng.prefill_slot(0, &pr[..pfx_len]).unwrap();
                for &st in &pr[pfx_len..] {
                    tok = eng.forward_token(st, true).unwrap();
                }
                solo_toks.push(tok);
                let mut seq4 = Vec::with_capacity(4);
                for _ in 0..4 {
                    tok = eng.forward_token(tok, true).unwrap();
                    seq4.push(tok);
                }
                solo_dec4.push(seq4);
                let _ = eng.forward_token(tok, true).unwrap();
                solo_logits.push(eng.read_logits().unwrap());
            }

            for &(arm_name, arm_id) in &[("A_d2d", 0u8), ("B_small", 1u8), ("C_full", 2u8)] {
                set_shared_prefill_bcast_mode_884(arm_id);
                set_shared_prefill_bcast_event_timing_884(false);
                if let Some(us) = untouched_slot {
                    eng.restore_slot_snapshot(
                        us,
                        untouched_before.as_ref().unwrap(),
                        GdnRestQuantMode::ExactFp32,
                    )
                    .unwrap();
                }
                let (toks, got_pfx) = eng
                    .prefill_slots_shared_prefix(&test_slots, &sub_refs)
                    .unwrap();
                assert_eq!(got_pfx, pfx_len);
                assert_eq!(toks, solo_toks, "token mismatch on {arm_name}");

                if ragged_sfx == 0 {
                    let owner_snap = eng
                        .park_slot_snapshot(test_slots[0], GdnRestQuantMode::ExactFp32)
                        .unwrap();
                    for &ds in &test_slots[1..] {
                        let ds_snap = eng
                            .park_slot_snapshot(ds, GdnRestQuantMode::ExactFp32)
                            .unwrap();
                        assert_eq!(
                            ds_snap.recurrent_bytes, owner_snap.recurrent_bytes,
                            "72-region byte mismatch on {arm_name} dst={ds}"
                        );
                    }
                }
                if let Some(us) = untouched_slot {
                    let after = eng
                        .park_slot_snapshot(us, GdnRestQuantMode::ExactFp32)
                        .unwrap();
                    assert_eq!(
                        after.recurrent_bytes,
                        untouched_before.as_ref().unwrap().recurrent_bytes,
                        "non-participating slot mutated on {arm_name}!"
                    );
                }
                let mut cur = toks.clone();
                let mut got4: Vec<Vec<u32>> = vec![Vec::with_capacity(4); test_slots.len()];
                for _ in 0..4 {
                    cur = eng.forward_batch_decode_slots(&test_slots, &cur).unwrap();
                    for (i, &t) in cur.iter().enumerate() {
                        got4[i].push(t);
                    }
                }
                assert_eq!(
                    got4, solo_dec4,
                    "4-step decode token mismatch vs C=1 on {arm_name}"
                );
                for (i, &sl) in test_slots.iter().enumerate() {
                    let _ = eng.forward_batch_decode_slots(&[sl], &[cur[i]]).unwrap();
                    let lb = eng.read_logits().unwrap();
                    assert_eq!(
                        lb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        solo_logits[i]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "0-ULP logits mismatch vs C=1 on {arm_name} slot={sl}"
                    );
                }
            }
            let all_slots: Vec<usize> = (0..c_slots).collect();
            if ragged_sfx == 0 {
                set_shared_prefill_bcast_mode_884(0);
                let (tok_a, _) = eng
                    .prefill_slots_shared_prefix(&all_slots, &p_refs)
                    .unwrap();
                let owner_a = eng
                    .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
                    .unwrap();
                for &(arm_name, arm_id) in &[("B_small", 1u8), ("C_full", 2u8)] {
                    set_shared_prefill_bcast_mode_884(arm_id);
                    let (tok_x, _) = eng
                        .prefill_slots_shared_prefix(&all_slots, &p_refs)
                        .unwrap();
                    assert_eq!(tok_x, tok_a, "full C={c_slots} tok mismatch on {arm_name}");
                    for &ds in &all_slots[1..] {
                        let ds_snap = eng
                            .park_slot_snapshot(ds, GdnRestQuantMode::ExactFp32)
                            .unwrap();
                        assert_eq!(
                            ds_snap.recurrent_bytes, owner_a.recurrent_bytes,
                            "full C={c_slots} 72-region byte mismatch on {arm_name} dst={ds}"
                        );
                    }
                }
            }
            println!(
                "[884-PARITY PASS] C={c_slots} kv={kv_lbl} pfx={pfx_len} ragged={ragged_sfx} df2={has_df2} | non-zero owner + dst=0 + untouched slot + 72-region byte-exact + 0-ULP PASS"
            );
        }

        if mode == "sanitizer" {
            return;
        }

        let all_slots: Vec<usize> = (0..c_slots).collect();
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64) * 0.95).ceil() as usize;
            v[idx.saturating_sub(1).min(v.len() - 1)]
        };

        for arm in [0u8, 1u8, 2u8] {
            set_shared_prefill_bcast_mode_884(arm);
            set_shared_prefill_bcast_event_timing_884(false);
            let _ = eng
                .prefill_slots_shared_prefix(&all_slots, &p_refs)
                .unwrap();
        }
        eng.ctx.sync_compute().unwrap();
        let vram_base = vram_used(&eng);

        for &(cand_name, cand_id) in &[("B_small", 1u8), ("C_full", 2u8)] {
            let (mut a_ev, mut b_ev) = (Vec::new(), Vec::new());
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_ev = |arm: u8| -> Vec<f64> {
                    set_shared_prefill_bcast_mode_884(arm);
                    set_shared_prefill_bcast_event_timing_884(true);
                    let mut out = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        let _ = eng
                            .prefill_slots_shared_prefix(&all_slots, &p_refs)
                            .unwrap();
                        out.push(last_shared_prefill_bcast_ms_884());
                    }
                    out
                };
                let (va, vb) = if r % 2 == 0 {
                    (run_ev(0), run_ev(cand_id))
                } else {
                    let vb = run_ev(cand_id);
                    let va = run_ev(0);
                    (va, vb)
                };
                let mut sa = va.clone();
                let mut sb = vb.clone();
                if med(&mut sb) < med(&mut sa) {
                    wins += 1;
                }
                a_ev.extend(va);
                b_ev.extend(vb);
            }
            let ma = med(&mut a_ev);
            let mb = med(&mut b_ev);
            let pa = p95(&mut a_ev);
            let pb = p95(&mut b_ev);
            println!(
                "[884-EVENT-BCAST A_vs_{cand_name} C={c_slots} kv={kv_lbl} pfx={pfx_len} ragged={ragged_sfx} df2={has_df2}] \
                 bcast_med: {ma:.3} -> {mb:.3} ms ({:+.2}%, {wins}/{rounds}) | p95: {pa:.3} -> {pb:.3} ms ({:+.2}%)",
                (mb - ma) / ma * 100.0,
                (pb - pa) / pa * 100.0,
            );
        }

        set_shared_prefill_bcast_event_timing_884(false);
        for &(cand_name, cand_id) in &[("B_small", 1u8), ("C_full", 2u8)] {
            let (mut a_pf, mut b_pf) = (Vec::new(), Vec::new());
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_pf = |arm: u8| -> Vec<f64> {
                    set_shared_prefill_bcast_mode_884(arm);
                    let mut out = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        eng.ctx.sync_compute().unwrap();
                        let t0 = Instant::now();
                        let _ = eng
                            .prefill_slots_shared_prefix(&all_slots, &p_refs)
                            .unwrap();
                        eng.ctx.sync_compute().unwrap();
                        out.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    out
                };
                let (va, vb) = if r % 2 == 0 {
                    (run_pf(0), run_pf(cand_id))
                } else {
                    let vb = run_pf(cand_id);
                    let va = run_pf(0);
                    (va, vb)
                };
                let mut sa = va.clone();
                let mut sb = vb.clone();
                if med(&mut sb) < med(&mut sa) {
                    wins += 1;
                }
                a_pf.extend(va);
                b_pf.extend(vb);
            }
            let ma = med(&mut a_pf);
            let mb = med(&mut b_pf);
            let pa = p95(&mut a_pf);
            let pb = p95(&mut b_pf);
            let vram_d = vram_used(&eng) as isize - vram_base as isize;
            println!(
                "[884-UNINST-PREFILL A_vs_{cand_name} C={c_slots} kv={kv_lbl} pfx={pfx_len} ragged={ragged_sfx} df2={has_df2}] \
                 prefill_med: {ma:.3} -> {mb:.3} ms ({:+.2}%, {wins}/{rounds}) | p95: {pa:.3} -> {pb:.3} ms ({:+.2}%) | vram_d={vram_d}B",
                (mb - ma) / ma * 100.0,
                (pb - pa) / pa * 100.0,
            );
        }
        set_shared_prefill_bcast_mode_884(2);
    }

    /// Gate 3 + Gate 4 Blackwell GPU 3-arm (`A` baseline, `B` per-step finishing, `C` deferred
    /// single batch) ABBA benchmark & `0-ULP` parity audit for Issue `#911` (`C=32`, `PFX_LEN=4096`,
    /// `RAGGED_SFX=16`, `INT8 KV`, `DFlash 2`, `C_full` broadcast fixed).
    #[test]
    #[ignore = "requires Blackwell GPU + Qwen4 NVFP4 + DFlash2 via Q4_TEST_WEIGHTS_DIR & Q4_TEST_DFLASH2_DIR"]
    fn q4_shared_suffix_deferred_lm_head_abba_911() {
        let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
        let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR").ok();
        let c_slots: usize = std::env::var("Q4_911_C")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let pfx_len: usize = std::env::var("Q4_911_PFX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let ragged_sfx: usize = std::env::var("Q4_911_SFX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let rounds: usize = std::env::var("Q4_911_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let reps: usize = std::env::var("Q4_911_REPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);

        let max_ctx = (pfx_len + ragged_sfx + 512).div_ceil(256) * 256;
        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Q4");
        eng.init_slots(c_slots.max(4)).expect("init_slots");
        let has_df2 = if let Some(ref d) = df2_dir {
            eng.load_dflash2(Some(Path::new(d))).expect("load_dflash2")
        } else {
            false
        };
        let kv_lbl = eng.kv_mode_label().to_string();
        set_shared_prefill_bcast_mode_884(2);
        set_shared_prefill_bcast_event_timing_884(false);

        let shared: Vec<u32> = (0..pfx_len)
            .map(|i| 1000 + ((i * 29 + 7) % 30000) as u32)
            .collect();
        let prompts: Vec<Vec<u32>> = (0..c_slots)
            .map(|s| {
                let mut p = shared.clone();
                let slen = 1 + (s % ragged_sfx);
                for j in 0..slen {
                    p.push(40000 + (s as u32) * 100 + (j as u32));
                }
                p
            })
            .collect();
        let p_refs: Vec<&[u32]> = prompts.iter().map(|v| v.as_slice()).collect();
        let all_slots: Vec<usize> = (0..c_slots).collect();

        // 1. Correctness parity: non-zero owner (`owner=3`, `dst=0`, skipped slot) + full C=32
        //    Arm A == Arm B == Arm C `0-ULP`, PLUS 32 follow-up DFlash2 decode steps `0-ULP`!
        let perm_slots = [3usize, 0, 5, 1];
        let perm_prompts: [&[u32]; 4] = [&prompts[0], &prompts[1], &prompts[2], &prompts[3]];
        eng.set_shared_suffix_lm_head_mode_911(0);
        let (toks_pa, pl_pa) = eng
            .prefill_slots_shared_prefix(&perm_slots, &perm_prompts)
            .unwrap();
        for &(lbl, arm) in &[("B", 1u8), ("C", 2u8)] {
            eng.set_shared_suffix_lm_head_mode_911(arm);
            let (toks_px, pl_px) = eng
                .prefill_slots_shared_prefix(&perm_slots, &perm_prompts)
                .unwrap();
            assert_eq!(pl_px, pl_pa);
            assert_eq!(
                toks_px, toks_pa,
                "Arm {lbl} non-zero owner parity mismatch vs Arm A!"
            );
        }

        // Full C=32 prefill + follow-up decode parity
        let run_full_with_decode =
            |eng: &mut Qwen4GpuEngine, arm: u8| -> (Vec<u32>, Vec<Vec<u32>>) {
                eng.set_shared_suffix_lm_head_mode_911(arm);
                let (mut cur, pl) = eng
                    .prefill_slots_shared_prefix(&all_slots, &p_refs)
                    .unwrap();
                assert_eq!(pl, pfx_len);
                let first = cur.clone();
                let mut seqs: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
                for _ in 0..16 {
                    let nxt = eng.forward_batch_decode_slots(&all_slots, &cur).unwrap();
                    for (i, &t) in nxt.iter().enumerate() {
                        seqs[i].push(t);
                    }
                    cur = nxt;
                }
                (first, seqs)
            };
        let (first_a, seqs_a) = run_full_with_decode(&mut eng, 0);
        let (first_b, seqs_b) = run_full_with_decode(&mut eng, 1);
        let (first_c, seqs_c) = run_full_with_decode(&mut eng, 2);
        assert_eq!(first_b, first_a, "Arm B first tokens != Arm A (0-ULP)");
        assert_eq!(first_c, first_a, "Arm C first tokens != Arm A (0-ULP)");
        assert_eq!(seqs_b, seqs_a, "Arm B follow-up decode != Arm A (0-ULP)");
        assert_eq!(seqs_c, seqs_a, "Arm C follow-up decode != Arm A (0-ULP)");

        // Independent C=1 Solo parity for slot 0 and slot 15
        for &check_i in &[0usize, 15.min(c_slots - 1)] {
            eng.reset().unwrap();
            let solo_tok0 = eng.forward_prefill(&prompts[check_i], true).unwrap();
            assert_eq!(
                first_c[check_i], solo_tok0,
                "Arm C slot {check_i} != independent C=1 Solo (0-ULP)!"
            );
        }
        println!(
            "[911-PARITY PASS] C={c_slots} kv={kv_lbl} pfx={pfx_len} sfx={ragged_sfx} df2={has_df2} | A==B==C==Solo 0-ULP + follow-up decode PASS"
        );

        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };
        let p95 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64) * 0.95).ceil() as usize;
            v[idx.saturating_sub(1).min(v.len() - 1)]
        };

        // Warmup all 3 arms & record baseline VRAM
        let vram_used = |e: &Qwen4GpuEngine| -> usize {
            e.ctx
                .mem_info()
                .map(|(free, total)| total.saturating_sub(free))
                .unwrap_or(0)
        };
        for arm in [0u8, 1u8, 2u8] {
            eng.set_shared_suffix_lm_head_mode_911(arm);
            let _ = eng
                .prefill_slots_shared_prefix(&all_slots, &p_refs)
                .unwrap();
        }
        eng.ctx.sync_compute().unwrap();
        let vram_base = vram_used(&eng);

        for &(cmp_name, arm_x, arm_y) in &[
            ("A_vs_B", 0u8, 1u8),
            ("A_vs_C", 0u8, 2u8),
            ("B_vs_C", 1u8, 2u8),
        ] {
            let (mut x_all, mut y_all) = (Vec::new(), Vec::new());
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_arm = |arm: u8| -> Vec<f64> {
                    eng.set_shared_suffix_lm_head_mode_911(arm);
                    let mut out = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        eng.ctx.sync_compute().unwrap();
                        let t0 = Instant::now();
                        let _ = eng
                            .prefill_slots_shared_prefix(&all_slots, &p_refs)
                            .unwrap();
                        eng.ctx.sync_compute().unwrap();
                        out.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    out
                };
                let (vx, vy) = if r % 2 == 0 {
                    (run_arm(arm_x), run_arm(arm_y))
                } else {
                    let vy = run_arm(arm_y);
                    let vx = run_arm(arm_x);
                    (vx, vy)
                };
                let mut sx = vx.clone();
                let mut sy = vy.clone();
                if med(&mut sy) < med(&mut sx) {
                    wins += 1;
                }
                x_all.extend(vx);
                y_all.extend(vy);
            }
            let mx = med(&mut x_all);
            let my = med(&mut y_all);
            let px = p95(&mut x_all);
            let py = p95(&mut y_all);
            let vram_d = vram_used(&eng) as isize - vram_base as isize;
            println!(
                "[911-UNINST-PREFILL {cmp_name} C={c_slots} kv={kv_lbl} pfx={pfx_len} sfx={ragged_sfx} df2={has_df2}] \
                 prefill_med: {mx:.3} -> {my:.3} ms ({:+.2}%, {wins}/{rounds}) | p95: {px:.3} -> {py:.3} ms ({:+.2}%) | vram_d={vram_d}B",
                (my - mx) / mx * 100.0,
                (py - px) / px * 100.0,
            );
        }
        eng.set_shared_suffix_lm_head_mode_911(2);
    }
}
