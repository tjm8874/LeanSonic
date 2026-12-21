//! LeanSonic Core Runtime (Phase 1 Vertical Slice)
//!
//! Zero-dependency minimalist Rust runtime governed by Lean 4 formal specifications
//! (`generated_spec.rs`), unifying Looped MoE (`Inkling-2-mini` / `Inkling-2-Mid`)
//! and Hybrid GDN + QSA + Engram MoE (`Qwen3.8-Flash-Next` / `Qwen4`) on NVIDIA Blackwell.

pub mod basin_kv;
pub mod bitexact;
pub mod bounded_kv_merge;
pub mod bytecode;
pub mod cascade_spec;
#[cfg(test)]
mod cert_head_e2e_tests;
pub mod certified_head;
pub mod config;
pub mod cpu_governor;
pub mod cuda_ffi;
pub mod elastic_slot_pool;
pub mod engine;
pub mod engram_ssd;
pub mod episodic_recall;
pub mod flist_quant;
pub mod flist_quant_gpu;
pub mod generated_config_schema;
pub mod generated_feature_contracts;
pub mod generated_low_ir;
pub mod generated_non_interference;
pub mod generated_sku_portability;
pub mod generated_spec;
pub mod grammar;
pub mod host_ram;
pub mod inkling2_dflash2;
pub mod inkling2_flist;
pub mod inkling2_gpu;
pub mod inkling2_memt;
pub mod inkling2_mtp;
pub mod inkling_bf16_planes;
pub mod inkling_embedding;
pub mod inkling_mxfp8;
pub mod inkling_q8_scales;
pub mod inkling_scales;
mod json_string;
pub mod kernels;
pub mod muse_glimmer_gpu;
pub mod nemochonk_gpu;
pub mod non_interference;
pub mod nvme_prefix_cache;
pub mod nvtx;
pub mod offload;
pub mod pattern_extrap;
pub mod plan_executor;
pub mod ple_quant;
mod qwen38_batch_parity;
pub mod qwen38_cpu_moe;
pub mod qwen38_dmtp;
pub mod qwen38_engram;
pub mod qwen38_gpu;
pub mod qwen38_loop_adapter;
pub mod qwen38_mtp;
mod qwen38_norm;
pub mod qwen38_nvfp4_kv;
pub mod qwen38_pack;
pub mod qwen38_suffix_drafter;
pub mod qwen4_dflash2;
pub mod qwen4_gpu;
pub mod qwen4_loop;
pub mod qwen_bpe;
pub mod reap_prune;
pub mod safetensors;
pub mod serving;
pub mod sha256;
pub mod sku_portability;
pub mod spec_curvek;
pub mod spec_sampling;
pub mod state_pool;
pub mod sticky_slot;
pub mod tiktoken;
pub mod vram_admission;
pub mod weights;
