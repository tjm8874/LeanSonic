//! Thin `Qwen4-35B-A3B` Composable `ModelBlueprint` Adapter (`#1555` Wave 2B).
//!
//! Model-specific production code is `~95 LOC` (`<< 1,500 LOC`):
//! - Validates `qwen4_blueprint_descriptor()` via Lean 4 `ModelBlueprint.lean` (`BlueprintEngine`).
//! - Injects `kernels/qwen4_sm120.cu` (`01..09`) and `kernels/qwen4_dflash2_sm120.cu`.
//! - Binds `Qwen4GpuEngine` directly to `crate::blocks::gdn_qsa_moe::Qwen4GpuEngine`
//!   (`+0 ns`, `+0 B` VRAM, `100% 0-ULP`).

use std::path::Path;

use crate::blueprint_engine::{qwen4_blueprint_descriptor, BlueprintEngine};

#[cfg(test)]
mod bounded_kv_tests;
#[cfg(test)]
mod cert_head_topk_816_tests;
pub mod dense_quant;
#[cfg(test)]
mod engram_ssd_800_tests;
#[cfg(test)]
mod tests;

pub use crate::blocks::gdn_qsa_moe::*;

pub(crate) const CUDA_QWEN4_SRC: &str = include_str!("../../../../kernels/qwen4_sm120.cu");
const Q4_PART_01_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/01_helpers_and_decode.cuh");
const Q4_PART_02_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh");
const Q4_PART_03_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/03_prefill_moe_and_multiseq.cuh");
const Q4_PART_04_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh");
const Q4_PART_05_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/05_spec_verify_and_mask.cuh");
const Q4_PART_06_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/06_dense_hc_quant.cuh");
const Q4_PART_07_SRC: &str = include_str!("../../../../kernels/include/qwen4/07_loop_adapter.cuh");
const Q4_PART_08_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh");
const Q4_PART_09_SRC: &str =
    include_str!("../../../../kernels/include/qwen4/09_bounded_kv_merge.cuh");

/// Inlines `include/qwen4/01..09_*.cuh` + `include/certified_head_sm120.cuh` + `kernels/blocks/**`.
pub fn inline_qwen4_cuda(source: &str) -> String {
    let verified = include_str!("../../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once\n", "")
        .replace("#include <stdint.h>\n", "");
    let mut s = source.replace(
        "// LeanSonic — Qwen/Qwen4-35B-A3B Native Blackwell (sm_120a / sm_121a) Kernel Suite (#482, #505)\n// Split into logical headers (`include/qwen4/01..05_*.cuh`) with SHA-256 byte-exact preprocessing.\n#ifndef __CUDACC_RTC__\n#include \"include/leansonic_verified.cuh\"\n#endif\n",
        "",
    );
    for (p, body) in [
        ("01_helpers_and_decode", Q4_PART_01_SRC),
        ("02_prefill_dense_gdn_qsa", Q4_PART_02_SRC),
        ("03_prefill_moe_and_multiseq", Q4_PART_03_SRC),
        ("04_mtp_nvfp4_and_qsa_index", Q4_PART_04_SRC),
        ("05_spec_verify_and_mask", Q4_PART_05_SRC),
        ("06_dense_hc_quant", Q4_PART_06_SRC),
        ("07_loop_adapter", Q4_PART_07_SRC),
        ("08_prefill_28k_w8a8_w4a4", Q4_PART_08_SRC),
        ("09_bounded_kv_merge", Q4_PART_09_SRC),
    ] {
        let inc = format!("#include \"include/qwen4/{p}.cuh\"");
        s = s.replace(&format!("{inc}\n"), body).replace(&inc, body);
    }
    s = s
        .replace("#include \"include/leansonic_verified.cuh\"\n", &verified)
        .replace("#include \"include/leansonic_verified.cuh\"", &verified);
    crate::certified_head::inline_cuda(&s)
}

impl Q4Kernels {
    #[cfg(test)]
    pub(crate) fn compile(
        ctx: &std::sync::Arc<crate::cuda_ffi::CudaContextHandle>,
    ) -> Result<Self, String> {
        Self::compile_from_src(ctx, &inline_qwen4_cuda(CUDA_QWEN4_SRC))
    }
}

impl Qwen4GpuEngine {
    /// Validates the declarative `Qwen4-35B-A3B` `ModelBlueprint` via Lean 4 IR and loads the
    /// composable `blocks::gdn_qsa_moe` engine with `kernels/qwen4_sm120.cu`.
    pub fn load_from_dir(dir: impl AsRef<Path>, max_ctx: usize) -> Result<Self, String> {
        let planned_slots = std::env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        Self::load_from_dir_for_slots(dir, max_ctx, planned_slots, true)
    }

    /// Slot- and drafter-aware loader (`#1660`): sizes 16 GB NVFP4 MoE VRAM residency headroom
    /// up front for `planned_slots` (`C in 1..=32`) and `want_drafter` so multi-slot speculative
    /// decoding (`init_slots(C)` + `load_dflash2` + `Q4MsVerifySnap`) runs out of the box (`0 OOM`).
    pub fn load_from_dir_for_slots(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        planned_slots: usize,
        want_drafter: bool,
    ) -> Result<Self, String> {
        let bp_desc =
            qwen4_blueprint_descriptor(planned_slots.clamp(1, 32), max_ctx.max(1), false)?;
        let _bp_validated = BlueprintEngine::<usize>::new(bp_desc, usize::MAX, 16)?;
        Self::load_from_dir_with_slot_options(dir, max_ctx, None, planned_slots, want_drafter)
    }

    #[cfg(test)]
    pub(crate) fn load_from_dir_with_options(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        force_q8_dense: Option<bool>,
    ) -> Result<Self, String> {
        Self::load_from_dir_with_slot_options(dir, max_ctx, force_q8_dense, 1, true)
    }

    pub(crate) fn load_from_dir_with_slot_options(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        force_q8_dense: Option<bool>,
        planned_slots: usize,
        want_drafter: bool,
    ) -> Result<Self, String> {
        let src = inline_qwen4_cuda(CUDA_QWEN4_SRC);
        Self::load_from_dir_with_cuda_and_slots(
            dir,
            max_ctx,
            force_q8_dense,
            planned_slots,
            want_drafter,
            &src,
        )
    }

    /// Auto-discovers or loads an explicit `Qwen4-35B-A3B-Dflash2` drafter (`#495`, `#1555`).
    pub fn load_dflash2(&mut self, explicit_path: Option<&Path>) -> Result<bool, String> {
        let src = crate::qwen4_dflash2::q4_df2_kernel_src_nvrtc();
        self.load_dflash2_with_cuda(explicit_path, &src)
    }

    #[doc(hidden)]
    pub fn set_pf_pool_coop_1664b(&mut self, enable: bool) {
        self.hot_env.pf_pool_coop = enable;
    }

    #[doc(hidden)]
    pub fn bevy_unified_cap_slots_1664b(&self) -> Option<usize> {
        self.bevy_cache
            .borrow()
            .as_ref()
            .and_then(|bc| bc.unified.as_ref())
            .map(|u| u.table.cap_slots)
    }

    #[doc(hidden)]
    pub fn ensure_full_decode_pool_1664b(&mut self) -> Result<Option<usize>, String> {
        let _ = self.ensure_dual_lut_step_1664(1)?;
        Ok(self.bevy_unified_cap_slots_1664b())
    }
}

#[cfg(test)]
mod tests_arena_772 {
    use super::*;

    #[test]
    #[ignore = "requires Blackwell GPU and Qwen4 weights"]
    fn q4_device_arena_vram_and_0ulp_parity_772() {
        let dir = std::env::var("Q4_TEST_MODEL_DIR").expect("set Q4_TEST_MODEL_DIR");
        let max_ctx: usize = std::env::var("Q4_TEST_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let arena_on = crate::cuda_ffi::vram_arena_enabled();
        let mut eng = Qwen4GpuEngine::load_from_dir(&dir, max_ctx).unwrap();
        let (free_base, total_vram) = eng.ctx.mem_info().unwrap();
        let used_base = total_vram.saturating_sub(free_base);
        let (mut free_df2, mut used_df2) = (free_base, 0usize);
        if let Ok(df2) = std::env::var("Q4_TEST_DF2_DIR") {
            if !df2.trim().is_empty() {
                eng.load_dflash2(Some(std::path::Path::new(&df2))).unwrap();
                let (f2, _) = eng.ctx.mem_info().unwrap();
                free_df2 = f2;
                used_df2 = free_base.saturating_sub(f2);
            }
        }
        let prompt: Vec<u32> = (0..128)
            .map(|i| 1000 + ((i * 73 + 19) % 4096) as u32)
            .collect();
        let mut tok = eng.forward_prefill(&prompt, true).unwrap();
        let mut logits = vec![0.0f32; Q4_VOCAB];
        eng.d_logits.copy_to_host_f32(&mut logits).unwrap();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &v in &logits {
            h ^= v.to_bits() as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let mut gen = vec![tok];
        for _ in 0..15 {
            tok = eng.forward_token(tok, true).unwrap();
            gen.push(tok);
        }
        println!(
            "ARENA_772 arena={} resident={}/40 total_mib={:.2} free_base_mib={:.2} used_base_mib={:.2} free_df2_mib={:.2} used_df2_mib={:.2} logits_fnv={:#018x} gen={:?}",
            arena_on as u8,
            eng.resident_layers,
            total_vram as f64 / 1048576.0,
            free_base as f64 / 1048576.0,
            used_base as f64 / 1048576.0,
            free_df2 as f64 / 1048576.0,
            used_df2 as f64 / 1048576.0,
            h,
            gen
        );
    }
}

#[cfg(test)]
mod tests_memcheck_1660 {
    use core::ffi::c_void;

    use super::*;
    use crate::cuda_ffi::{check_cu, CUdeviceptr, CudaContextHandle, DeviceBuf};

    /// Exact-size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` test
    /// for `#1660`: allocates an exact `16 * Q4_VOCAB * 4` (`15,892,480 B`) `d_logits_c4` buffer
    /// (identical to `init_slots(16)` on 16 GB spilled MoE where `cert_head` is `None`), runs
    /// `b = 32` verify rows through `q4_q8_gemv_b8` + `argmax_vocab` using
    /// `ms_lm_head_chunk_rows_1660_ir`, and verifies `0-ULP` bit-exactness against a full `32`-row
    /// (`31,784,960 B`) oracle. Setting `PLANT_FAULT_1660=1` restores legacy
    /// `sub = (b - off).min(32)` to verify `compute-sanitizer` catches the OOB write (`rc == 77`).
    #[test]
    #[ignore = "requires physical Blackwell GPU; run under compute-sanitizer --padding 65536 --error-exitcode 77"]
    fn memcheck_1660_spilled_16slot_logits_chunking() {
        let ctx = CudaContextHandle::init(0).expect("CUDA init");
        let fns = Q4Kernels::compile(&ctx).expect("compile Qwen4 kernels");

        let b = 32usize;
        let rows = Q4_VOCAB;
        let cols = Q4_D;
        let n_blk = cols / 128;
        let plant_fault = std::env::var("PLANT_FAULT_1660").ok().as_deref() == Some("1");

        let mut h_w = vec![0i8; rows * cols];
        for r in 0..rows {
            let base_c = (r * 13) % cols;
            h_w[r * cols + base_c] = (((r % 121) as i32) - 60) as i8;
            h_w[r * cols + ((base_c + 64) % cols)] = (((r * 7 % 113) as i32) - 56) as i8;
        }
        let h_ws = vec![0.03125f32; rows];
        let mut h_xq = vec![0i8; b * cols];
        for bi in 0..b {
            for c in 0..cols {
                h_xq[bi * cols + c] = ((((bi * 31 + c * 17) % 127) as i32) - 63) as i8;
            }
        }
        let h_xs = vec![0.0625f32; b * n_blk];

        let w_bytes: &[u8] = unsafe { core::slice::from_raw_parts(h_w.as_ptr().cast(), h_w.len()) };
        let ws_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(h_ws.as_ptr().cast(), h_ws.len() * 4) };
        let xq_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(h_xq.as_ptr().cast(), h_xq.len()) };
        let xs_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(h_xs.as_ptr().cast(), h_xs.len() * 4) };

        let d_w = DeviceBuf::from_host_bytes(&ctx, w_bytes).expect("alloc d_w");
        let d_ws = DeviceBuf::from_host_bytes(&ctx, ws_bytes).expect("alloc d_ws");
        let d_xq = DeviceBuf::from_host_bytes(&ctx, xq_bytes).expect("alloc d_xq");
        let d_xs = DeviceBuf::from_host_bytes(&ctx, xs_bytes).expect("alloc d_xs");

        // Exact-size 16-slot d_logits_c4 allocation: 16 * 248,320 * 4 = 15,892,480 bytes.
        let exact_16slot_bytes = 16 * rows * 4;
        assert_eq!(exact_16slot_bytes, 15_892_480);
        let d_logits_16 =
            DeviceBuf::alloc_zeroed(&ctx, exact_16slot_bytes).expect("alloc exact 16-slot logits");
        let d_argmax_chunked =
            DeviceBuf::alloc_zeroed(&ctx, b * 4).expect("alloc exact 32-row argmax");

        let launch_pair = |xq_ptr: CUdeviceptr,
                           xs_ptr: CUdeviceptr,
                           logits_ptr: CUdeviceptr,
                           argmax_ptr: CUdeviceptr,
                           sub: usize| {
            let mut wd = d_w.ptr;
            let mut ws = d_ws.ptr;
            let mut xq = xq_ptr;
            let mut xs = xs_ptr;
            let mut y = logits_ptr;
            let mut r = rows as i32;
            let mut c = cols as i32;
            let mut bb = sub as i32;
            let mut po = 0i32;
            let mut args: [*mut c_void; 9] = [
                (&mut wd as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut xq as *mut CUdeviceptr).cast(),
                (&mut xs as *mut CUdeviceptr).cast(),
                (&mut y as *mut CUdeviceptr).cast(),
                (&mut r as *mut i32).cast(),
                (&mut c as *mut i32).cast(),
                (&mut bb as *mut i32).cast(),
                (&mut po as *mut i32).cast(),
            ];
            let gx = (rows as u32).div_ceil(16);
            let gy = (sub as u32).div_ceil(8);
            let _ = fns
                .q8_gemv_b8
                .build_contract((gx, gy, 1), 256, 0, false)
                .expect("q8_gemv_b8 contract");
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.q8_gemv_b8.func,
                        gx,
                        gy,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "q8_gemv_b8",
                )
                .expect("launch q8_gemv_b8");
            }
            let mut lg = logits_ptr;
            let mut out = argmax_ptr;
            let mut a2: [*mut c_void; 2] = [
                (&mut lg as *mut CUdeviceptr).cast(),
                (&mut out as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.argmax_vocab.func,
                        1,
                        sub as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        a2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "argmax_vocab",
                )
                .expect("launch argmax_vocab");
            }
        };

        let mut off = 0usize;
        while off < b {
            let sub = if plant_fault {
                (b - off).min(32)
            } else {
                crate::generated_low_ir::ms_lm_head_chunk_rows_1660_ir(
                    b as u64,
                    off as u64,
                    d_logits_16.byte_len as u64,
                ) as usize
            };
            assert!(sub > 0);
            launch_pair(
                d_xq.ptr + (off * cols) as u64,
                d_xs.ptr + (off * n_blk * 4) as u64,
                d_logits_16.ptr,
                d_argmax_chunked.ptr + (off * 4) as u64,
                sub,
            );
            off += sub;
        }
        ctx.sync_compute().expect("sync chunked");

        // Oracle: full 32-row logits buffer (31,784,960 B) launched in one 32-row shot.
        let d_logits_32 =
            DeviceBuf::alloc_zeroed(&ctx, b * rows * 4).expect("alloc 32-row oracle logits");
        let d_argmax_oracle =
            DeviceBuf::alloc_zeroed(&ctx, b * 4).expect("alloc 32-row oracle argmax");
        launch_pair(d_xq.ptr, d_xs.ptr, d_logits_32.ptr, d_argmax_oracle.ptr, b);
        ctx.sync_compute().expect("sync oracle");

        let mut got = vec![0i32; b];
        let mut exp = vec![0i32; b];
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(got.as_mut_ptr().cast(), d_argmax_chunked.ptr, b * 4),
                "dtoh chunked",
            )
            .expect("dtoh chunked");
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(exp.as_mut_ptr().cast(), d_argmax_oracle.ptr, b * 4),
                "dtoh oracle",
            )
            .expect("dtoh oracle");
        }
        assert_eq!(
            got, exp,
            "chunked 16-row d_logits_c4 must be 0-ULP identical to 32-row oracle"
        );
    }
}
