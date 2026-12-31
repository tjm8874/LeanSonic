//! Thin `Inkling-2-Mini` MemT sidecar adapter injecting `kernels/inkling2_memt_sm120.cu`
//! into shared [`crate::blocks::swa_gqa_routed_moe::memt`].

#[cfg(test)]
use std::fs;
use std::path::Path;
use std::sync::Arc;

pub use crate::blocks::swa_gqa_routed_moe::memt::*;
use crate::cuda_ffi::CudaContextHandle;

const MEMT_CUDA_SRC: &str = include_str!("../../../kernels/inkling2_memt_sm120.cu");

/// Returns `inkling2_memt_sm120.cu` with `leansonic_verified.cuh` inlined after NVRTC typedefs (`#1520`).
#[inline]
pub fn ink2_memt_kernel_src_nvrtc() -> String {
    let verified = include_str!("../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once\n", "")
        .replace("#include <stdint.h>\n", "");
    MEMT_CUDA_SRC
        .replace("#include \"include/leansonic_verified.cuh\"\n", &verified)
        .replace("#include \"include/leansonic_verified.cuh\"", &verified)
}

impl Inkling2MemTSidecarGpu {
    pub fn load(ctx: &Arc<CudaContextHandle>, sidecar_path: &Path) -> Result<Self, String> {
        Self::load_with_cuda(ctx, sidecar_path, &ink2_memt_kernel_src_nvrtc())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memt_slot_mapping_is_bijective_over_global_8() {
        let mut seen = [false; MEMT_NUM_SLOTS];
        let mut count = 0usize;
        for engine_slot in 0..48 {
            if let Some(m) = memt_slot_for_engine_slot(engine_slot) {
                assert!(!seen[m], "duplicate MemT slot {m}");
                seen[m] = true;
                assert_eq!(MEMT_ENGINE_SLOTS[m], engine_slot);
                count += 1;
            }
        }
        assert_eq!(count, MEMT_NUM_SLOTS);
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn memt_state_file_roundtrip_exact_12_58mb() {
        let mut sf = MemTStateFile::zeros(24);
        for (si, slot) in sf.states.iter_mut().enumerate() {
            let last = slot.len() - 1;
            slot[0] = (si as f32) + 0.25;
            slot[last] = -((si as f32) + 0.5);
        }
        let tmp = std::env::temp_dir().join("leansonic_memt_state_roundtrip_test.safetensors");
        sf.save_safetensors(&tmp).expect("save state");
        let meta = fs::metadata(&tmp).expect("metadata");
        // 8 * 24 * 128 * 128 * 4 = 12,582,912 payload bytes + JSON header (~1 KB)
        assert!(meta.len() > 12_582_912 && meta.len() < 12_586_000);

        let loaded = MemTStateFile::load_safetensors(&tmp, Some(24)).expect("load state");
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.mem_heads, 24);
        for si in 0..MEMT_NUM_SLOTS {
            assert_eq!(loaded.states[si][0], sf.states[si][0]);
            assert_eq!(
                loaded.states[si][loaded.states[si].len() - 1],
                sf.states[si][sf.states[si].len() - 1]
            );
        }
    }

    #[test]
    fn memt_cpu_ref_write_read_associative_recall() {
        // Store a clean key-value pair and verify read recovers the value direction.
        let mut state = vec![0.0f32; MEMT_HD * MEMT_HD];
        let mut k = vec![0.0f32; MEMT_HD];
        let mut v = vec![0.0f32; MEMT_HD];
        k[3] = 1.0;
        v[7] = 2.0;
        let b = vec![8.0f32; MEMT_HD]; // sigmoid(8) ~ 1.0 -> strong write
        let w = vec![8.0f32; MEMT_HD];
        let fd = vec![-10.0f32; MEMT_HD];
        let db = vec![-10.0f32; MEMT_HD];
        memt_write_head_cpu_ref(&mut state, &k, &b, &v, &w, &fd, &db, 0.0, 1, 1.0, 0.0);

        let g_proj = vec![4.0f32; MEMT_HD];
        let norm_w = vec![1.0f32; MEMT_HD];
        let out = memt_read_head_cpu_ref(&k, &g_proj, &state, &norm_w);
        assert!(
            out[7] > 1.0,
            "expected strong recall on dim 7, got {}",
            out[7]
        );
        assert!(
            out[0].abs() < 1e-4,
            "expected near-zero noise on dim 0, got {}",
            out[0]
        );
    }
}
