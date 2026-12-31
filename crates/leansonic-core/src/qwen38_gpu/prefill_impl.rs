//! Thin `Qwen3.8-Flash-Next` prefill adapter (`#1350`, `#1668`).
//!
//! Zero `std::env::var` calls on hot prefill paths; delegates to [`crate::blocks::gdn_qsa_engram_moe`].
