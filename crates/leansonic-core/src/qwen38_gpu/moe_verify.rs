//! Thin `Qwen3.8-Flash-Next` MoE verify scratch adapter (`#498`, `#1350`, `#1668`).

use super::Qwen38GpuEngine;

impl Qwen38GpuEngine {
    /// Grows wide FLIST verify scratch (`sc.ensure_wide(b_count)`) without freeing `b <= 9` graph slabs.
    #[inline]
    pub fn ensure_wide_flist_verify_scratch(&self, b_count: usize) -> Result<(), String> {
        if let Some(sc) = self.flist_scratch.borrow_mut().as_mut() {
            sc.ensure_wide(b_count)?;
        }
        Ok(())
    }
}
