//! Thin `Qwen3.8-Flash-Next` decode invariants adapter (`#498`, `#1350`, `#1668`).

use super::Qwen38GpuEngine;

impl Qwen38GpuEngine {
    /// Returns `true` when single-row verify (`ckpt.last_b_count < 2`) skips GDN SSM replay.
    #[inline]
    pub fn verify_ckpt_skips_ssm_replay(&self) -> bool {
        self.verify_ckpt
            .as_ref()
            .is_none_or(|ckpt| ckpt.last_b_count < 2)
    }
}
