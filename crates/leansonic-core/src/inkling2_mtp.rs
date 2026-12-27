//! Thin `Inkling-2-Mini` DSpark/MTP model adapter delegating host orchestration to
//! [`crate::blocks::spec::dspark_host`] (`#1554` Wave 2A).

use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;

pub use crate::blocks::spec::dspark_host::*;
use crate::cuda_ffi::{CudaContextHandle, PlanarQ8Gpu};
use crate::safetensors::MappedSafeTensors;

struct Ink2DsparkWeightLoader;

impl DsparkWeightLoader for Ink2DsparkWeightLoader {
    fn load_native_q8(
        &self,
        ctx: &Arc<CudaContextHandle>,
        st: &MappedSafeTensors,
        prefix: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<PlanarQ8Gpu>, String> {
        crate::inkling2_gpu::load_native_planar_q8_64(ctx, st, prefix, rows, cols)
    }

    fn read_bf16<'a>(
        &self,
        st: &'a MappedSafeTensors,
        name: &str,
        shape: &[usize],
    ) -> Result<std::borrow::Cow<'a, [u8]>, String> {
        crate::inkling2_gpu::read_bf16_weight(st, name, shape)
    }

    fn unpack_row_exponents(&self, data: &[u8], rows: usize) -> Result<Vec<u8>, String> {
        crate::inkling_bf16_planes::row_exponents::unpack(data, rows)
    }
}

pub struct DsparkDrafterGpu(pub DsparkHostDrafter);

impl Deref for DsparkDrafterGpu {
    type Target = DsparkHostDrafter;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for DsparkDrafterGpu {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl DsparkDrafterGpu {
    pub fn load_from_file(
        ctx: &Arc<CudaContextHandle>,
        fns: MtpKernelFns,
        mtp_path: &Path,
        unembed_q8: &PlanarQ8Gpu,
        max_ctx: usize,
    ) -> Result<Self, String> {
        Ok(Self(DsparkHostDrafter::load_from_file_with_loader(
            ctx,
            fns,
            mtp_path,
            unembed_q8,
            max_ctx,
            &Ink2DsparkWeightLoader,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_index_matches_the_scan_on_growing_histories() {
        // Small alphabets make long repeats, short ones and misses all common.
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for alphabet in [2u64, 3, 5, 50] {
            for min_match in [1usize, 2, 4, 8, 32] {
                let mut hist = Vec::new();
                let mut idx = ContextCopyIndex::new(min_match);
                for _ in 0..600 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let next = (x % alphabet) as u32;
                    assert_eq!(
                        idx.run(&hist, next, 7),
                        SuffixDrafter::copy_run(&hist, next, min_match, 7),
                        "alphabet {alphabet} min_match {min_match} len {}",
                        hist.len()
                    );
                    hist.push(next);
                    // Several accepted tokens can arrive between rounds.
                    if x.is_multiple_of(3) {
                        hist.push(((x >> 8) % alphabet) as u32);
                    }
                }
            }
        }
    }

    #[test]
    fn copy_run_continues_the_latest_earlier_occurrence() {
        let h = [1, 2, 3, 4, 9, 1, 2, 3, 4, 7, 8, 1, 2, 3];
        assert_eq!(SuffixDrafter::copy_run(&h, 4, 4, 7), [7, 8, 1, 2, 3, 4, 7]);
        assert_eq!(SuffixDrafter::copy_run(&h, 4, 4, 2), [7, 8]);
        assert!(SuffixDrafter::copy_run(&h, 5, 4, 7).is_empty());
        assert!(SuffixDrafter::copy_run(&h, 4, 0, 7).is_empty());
        assert!(SuffixDrafter::copy_run(&[1, 2], 3, 4, 7).is_empty());
        // The run being matched never counts as its own earlier occurrence.
        assert!(SuffixDrafter::copy_run(&[5, 5, 5], 5, 4, 7).is_empty());
        assert_eq!(SuffixDrafter::copy_run(&[5, 5, 5, 5], 5, 4, 7), [5; 7]);
        // Period 2: the copy keeps alternating past the current position.
        assert_eq!(
            SuffixDrafter::copy_run(&[1, 2, 1], 2, 2, 5),
            [1, 2, 1, 2, 1]
        );
    }

    #[test]
    fn projection_table_matches_the_drafter_kernel_shapes() {
        let shape = |(_, parts, cols): Projection| (parts.iter().map(|p| p.1).sum::<usize>(), cols);
        let shapes = LAYER_PROJECTIONS.map(shape);
        assert_eq!(
            shapes,
            [(5120, D), (2048, D), (D, 3072), (2 * DFF, D), (D, DFF)]
        );
        assert!(LAYER_PROJECTIONS.iter().all(|&(_, _, cols)| cols % 64 == 0));
        assert_eq!(RNN_J01_COLS + RNN_JCTX_COLS, 5120);
        assert_eq!(RNN_JCTX_COLS % 64, 0);
    }
}
