//! Lean 4-Synthesized Optimization Strategy Engine (`Issue #1374`).
//!
//! Derives a deterministic, conflict-free `0-ULP` Blackwell optimization bitmask
//! from `(ModelArchTraits × BlackwellSkuProfile × KvPrecisionMode × RuntimeMode)`
//! via the Lean 4-emitted Layer 2 `LowRustIR` functions:
//! - [`crate::generated_low_ir::synthesize_opt_mask_ir`]
//! - [`crate::generated_low_ir::check_opt_mask_conflict_free_1374_ir`]
//! - [`crate::generated_low_ir::check_backlog_ratchet_1374_ir`]
//!
//! Zero external crates (`std` only), zero hot-path overhead, `+0 B` VRAM.

use std::collections::BTreeMap;
use std::path::Path;

use crate::cuda_ffi::CudaContextHandle;
use crate::generated_low_ir::{
    check_backlog_ratchet_1374_ir, check_opt_mask_conflict_free_1374_ir, synthesize_opt_mask_ir,
};
use crate::generated_opt_strategy::{
    ModelTraitsSpec, OptPassMeta, RefSkuSpec, CERT_HEAD_MIN_VOCAB_1374_SSOT,
    LEAN_60_CELL_PARITY_TABLE, MODEL_TRAITS_CATALOG, OPT_IN_PASS_BASIN_KV_SPARSE,
    OPT_IN_PASS_PLAIN_FP8_MMA, OPT_IN_PASS_RESTING_INT8_RECURRENT_STATE, OPT_PASS_CATALOG,
    OPT_PASS_CAUCHY_SCHWARZ_CERT_HEAD, OPT_PASS_EXACT_FP32_STATE_UNDER_FP4_KV,
    OPT_PASS_GREEDY_PATTERN_EXTRAP_WIDE_VERIFY, OPT_PASS_MXF8F6F4_UNITY_SCALE_ON_HALF_RATE_GEFORCE,
    OPT_PASS_RESIDENT_FIRST_DUAL_BUS_MOE, REFERENCE_4_SKUS_1374, SKU_RESERVE_BYTES_1374_SSOT,
};
use crate::serving::json_escape;

/// Residual-stream topology trait mirroring `ModelOptSynthesis.ResidualTrait`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualTrait {
    Standard,
    MultiStreamHyperConn { streams: u64, rank: u64 },
    WideResidual { streams: u64 },
}

impl ResidualTrait {
    #[inline]
    pub const fn is_multi_stream(self) -> bool {
        match self {
            Self::Standard => false,
            Self::MultiStreamHyperConn { streams, .. } | Self::WideResidual { streams } => {
                streams > 1
            }
        }
    }

    #[inline]
    pub const fn from_spec(kind: u64, streams: u64, rank: u64) -> Self {
        match kind {
            1 => Self::MultiStreamHyperConn { streams, rank },
            2 => Self::WideResidual { streams },
            _ => Self::Standard,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::MultiStreamHyperConn { .. } => "multi_stream_hyper_conn",
            Self::WideResidual { .. } => "wide_residual",
        }
    }
}

/// KV cache precision mode mirroring `ModelOptSynthesis.KvPrecisionMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPrecisionMode {
    Bf16,
    Int8,
    Nvfp4Hadamard,
}

impl KvPrecisionMode {
    #[inline]
    pub const fn to_code(self) -> u64 {
        match self {
            Self::Bf16 => 0,
            Self::Int8 => 1,
            Self::Nvfp4Hadamard => 2,
        }
    }

    #[inline]
    pub const fn from_code(code: u64) -> Option<Self> {
        match code {
            0 => Some(Self::Bf16),
            1 => Some(Self::Int8),
            2 => Some(Self::Nvfp4Hadamard),
            _ => None,
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "fp16" | "dense" => Ok(Self::Bf16),
            "int8" | "i8" | "q8" => Ok(Self::Int8),
            "nvfp4" | "fp4" | "nvfp4_hadamard" | "hadamard" => Ok(Self::Nvfp4Hadamard),
            other => Err(format!(
                "invalid KV mode `{other}` (expected bf16|int8|nvfp4)"
            )),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Nvfp4Hadamard => "nvfp4",
        }
    }
}

/// Structural model traits extracted from Lean SSOT or HuggingFace `config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArchTraits {
    pub display_name: String,
    pub num_layers: u64,
    pub has_recurrent_mixer: bool,
    pub has_sparse_topk_attn: bool,
    pub has_sliding_window_attn: bool,
    pub has_full_global_gqa: bool,
    pub residual: ResidualTrait,
    pub is_routed_moe: bool,
    pub num_experts: u64,
    pub top_k_experts: u64,
    pub vocab_size: u64,
    pub has_ple_engram: bool,
    pub has_native_mtp: bool,
    pub has_dflash2: bool,
    pub total_weight_bytes: u64,
}

impl ModelArchTraits {
    pub fn from_spec(spec: &ModelTraitsSpec) -> Self {
        Self {
            display_name: spec.display_name.to_string(),
            num_layers: spec.num_layers,
            has_recurrent_mixer: spec.has_recurrent_mixer,
            has_sparse_topk_attn: spec.has_sparse_topk_attn,
            has_sliding_window_attn: spec.has_sliding_window_attn,
            has_full_global_gqa: spec.has_full_global_gqa,
            residual: ResidualTrait::from_spec(
                spec.residual_kind,
                spec.residual_streams,
                spec.residual_rank,
            ),
            is_routed_moe: spec.is_routed_moe,
            num_experts: spec.num_experts,
            top_k_experts: spec.top_k_experts,
            vocab_size: spec.vocab_size,
            has_ple_engram: spec.has_ple_engram,
            has_native_mtp: spec.has_native_mtp,
            has_dflash2: spec.has_dflash2,
            total_weight_bytes: spec.total_weight_bytes,
        }
    }

    /// Look up one of the 6 canonical Lean SSOT models by slug or common alias.
    pub fn find_canonical_by_slug(slug: &str) -> Option<&'static ModelTraitsSpec> {
        let norm = slug.trim().to_ascii_lowercase();
        let target = match norm.as_str() {
            "qwen4" | "qwen4-35b" | "qwen4-35b-a3b" | "qwen4_35b" => "qwen4",
            "qwen38" | "qwen3.8" | "qwen38-flash-next" | "qwen3.8-flash-next" => "qwen38",
            "inkling2" | "inkling-2" | "inkling-2-mini" | "inkling2-mini" => "inkling2",
            "muse-glimmer"
            | "muse_glimmer"
            | "muse-glimmer-1.5"
            | "muse-glimmer-1.5-30b"
            | "muse" => "muse-glimmer",
            "mistral-5-nano"
            | "mistral5-nano"
            | "mistral5"
            | "nemochonk"
            | "nemochonk-nano-95b-a7b" => "mistral-5-nano",
            "dory2" | "dory2.0" | "dory2.0-4b" | "dory2-4b" | "nemotron-dory2" => "dory2",
            other => other,
        };
        MODEL_TRAITS_CATALOG.iter().find(|m| m.slug == target)
    }

    /// Extract structural traits from any HuggingFace `config.json` (known 5 models OR unknown 6th+ models).
    pub fn from_config_json_str(
        json: &str,
        model_dir: Option<&Path>,
    ) -> Result<(Self, Option<&'static ModelTraitsSpec>), String> {
        let root = parse_json_value(json)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "config.json root must be a JSON object".to_string())?;
        let text_cfg = obj.get("text_config").and_then(JsonVal::as_object);

        let get_u64 = |keys: &[&str]| -> Option<u64> {
            for k in keys {
                if let Some(v) = text_cfg.and_then(|t| t.get(*k)).and_then(JsonVal::as_u64) {
                    return Some(v);
                }
                if let Some(v) = obj.get(*k).and_then(JsonVal::as_u64) {
                    return Some(v);
                }
            }
            None
        };
        let get_bool = |keys: &[&str]| -> Option<bool> {
            for k in keys {
                if let Some(v) = text_cfg.and_then(|t| t.get(*k)).and_then(JsonVal::as_bool) {
                    return Some(v);
                }
                if let Some(v) = obj.get(*k).and_then(JsonVal::as_bool) {
                    return Some(v);
                }
            }
            None
        };
        let get_str = |keys: &[&str]| -> Option<&str> {
            for k in keys {
                if let Some(v) = text_cfg.and_then(|t| t.get(*k)).and_then(JsonVal::as_str) {
                    return Some(v);
                }
                if let Some(v) = obj.get(*k).and_then(JsonVal::as_str) {
                    return Some(v);
                }
            }
            None
        };
        let get_str_list = |key: &str| -> Vec<String> {
            let arr = text_cfg
                .and_then(|t| t.get(key))
                .or_else(|| obj.get(key))
                .and_then(JsonVal::as_array);
            match arr {
                Some(items) => items
                    .iter()
                    .filter_map(JsonVal::as_str)
                    .map(|s| s.to_ascii_lowercase())
                    .collect(),
                None => Vec::new(),
            }
        };

        let model_type = get_str(&["model_type"]).unwrap_or("").to_ascii_lowercase();
        let architectures = get_str_list("architectures");
        let arch_joined = architectures.join(",");

        let num_layers = get_u64(&["num_hidden_layers", "n_layers", "num_layers"]).unwrap_or(0);
        let vocab_size = get_u64(&["vocab_size"]).unwrap_or(0);
        let num_experts = get_u64(&[
            "num_local_experts",
            "n_routed_experts",
            "num_experts",
            "moe_num_experts",
        ])
        .unwrap_or(0);
        let top_k_experts = get_u64(&[
            "num_experts_per_tok",
            "num_selected_experts",
            "top_k_experts",
            "moe_top_k",
        ])
        .unwrap_or(if num_experts > 1 { 8 } else { 0 });

        // Check if this config matches one of our 5 canonical Lean SSOT families.
        let canonical = detect_canonical_spec(&model_type, &arch_joined, num_layers, num_experts);

        // Extract structural traits directly from JSON fields (falling back to canonical spec only when omitted).
        let layer_types = get_str_list("layer_types");
        let lt_has_recurrent = layer_types.iter().any(|t| {
            t.contains("gdn")
                || t.contains("linear")
                || t.contains("gated_delta")
                || t.contains("mamba")
                || t.contains("gdp")
                || t.contains("ssm")
                || t.contains("recurrent")
        });
        let lt_has_sparse = layer_types
            .iter()
            .any(|t| t.contains("qsa") || t.contains("dsa") || t.contains("sparse"));
        let lt_has_swa = layer_types
            .iter()
            .any(|t| t.contains("sliding") || t.contains("swa") || t.contains("local"));
        let lt_has_full = layer_types
            .iter()
            .any(|t| t.contains("full") || t.contains("global") || t == "attention" || t == "gqa");

        let has_recurrent_mixer = get_bool(&["has_recurrent_mixer"]).unwrap_or_else(|| {
            lt_has_recurrent
                || get_u64(&["linear_conv_kernel_dim", "conv_kernel_size", "state_size"])
                    .unwrap_or(0)
                    > 0
                || canonical.map(|c| c.has_recurrent_mixer).unwrap_or(false)
        });
        let has_sparse_topk_attn = get_bool(&["has_sparse_topk_attn"]).unwrap_or_else(|| {
            lt_has_sparse
                || get_u64(&["index_n_heads", "indexer_heads", "qsa_top_k", "dsa_top_k"])
                    .unwrap_or(0)
                    > 0
                || canonical.map(|c| c.has_sparse_topk_attn).unwrap_or(false)
        });
        let has_sliding_window_attn = get_bool(&["has_sliding_window_attn"]).unwrap_or_else(|| {
            lt_has_swa
                || get_u64(&["sliding_window", "swa_window"]).unwrap_or(0) > 0
                || canonical
                    .map(|c| c.has_sliding_window_attn)
                    .unwrap_or(false)
        });
        let has_full_global_gqa = get_bool(&["has_full_global_gqa"]).unwrap_or(if lt_has_full {
            true
        } else if let Some(c) = canonical {
            c.has_full_global_gqa
        } else {
            !has_recurrent_mixer && !has_sparse_topk_attn
        });

        let hc_streams = get_u64(&[
            "hc_streams",
            "mhc_streams",
            "hyper_connection_streams",
            "num_residual_streams",
            "residual_streams",
        ]);
        let wide_streams = get_u64(&["wide_residual_streams"]);
        let residual = if let Some(s) = wide_streams {
            if s > 1 {
                ResidualTrait::WideResidual { streams: s }
            } else {
                ResidualTrait::Standard
            }
        } else if let Some(s) = hc_streams {
            if s > 1 {
                let rank =
                    get_u64(&["hc_rank", "residual_rank", "hyper_connection_rank"]).unwrap_or(128);
                ResidualTrait::MultiStreamHyperConn { streams: s, rank }
            } else {
                ResidualTrait::Standard
            }
        } else if get_bool(&["has_wide_residual", "wide_residual"]).unwrap_or(false) {
            ResidualTrait::WideResidual { streams: 4 }
        } else if get_bool(&["has_multi_stream_residual", "hyper_connections"]).unwrap_or(false) {
            ResidualTrait::MultiStreamHyperConn {
                streams: 4,
                rank: get_u64(&["hc_rank", "residual_rank"]).unwrap_or(128),
            }
        } else if let Some(c) = canonical {
            ResidualTrait::from_spec(c.residual_kind, c.residual_streams, c.residual_rank)
        } else {
            ResidualTrait::Standard
        };

        let is_routed_moe = get_bool(&["is_routed_moe"]).unwrap_or_else(|| {
            num_experts > 1 || canonical.map(|c| c.is_routed_moe).unwrap_or(false)
        });
        let resolved_num_experts = if num_experts > 0 {
            num_experts
        } else {
            canonical.map(|c| c.num_experts).unwrap_or(0)
        };
        let resolved_top_k = if top_k_experts > 0 {
            top_k_experts
        } else {
            canonical.map(|c| c.top_k_experts).unwrap_or(0)
        };

        let has_ple_engram =
            get_bool(&["has_ple_engram", "has_ple", "has_engram"]).unwrap_or_else(|| {
                get_u64(&[
                    "ple_dim",
                    "engram_dim",
                    "engram_ngram_order",
                    "ple_vocab_size",
                ])
                .unwrap_or(0)
                    > 0
                    || canonical.map(|c| c.has_ple_engram).unwrap_or(false)
            });
        let has_native_mtp = get_bool(&["has_native_mtp", "has_mtp"]).unwrap_or_else(|| {
            get_u64(&[
                "num_nextn_predict_layers",
                "mtp_num_hidden_layers",
                "num_mtp_layers",
            ])
            .unwrap_or(0)
                > 0
                || canonical.map(|c| c.has_native_mtp).unwrap_or(false)
        });
        let dir_has_dflash2 = model_dir.is_some_and(detect_dflash2_in_dir);
        let has_dflash2 = get_bool(&["has_dflash2", "dflash2"]).unwrap_or_else(|| {
            dir_has_dflash2 || canonical.map(|c| c.has_dflash2).unwrap_or(false)
        });

        let resolved_layers = if num_layers > 0 {
            num_layers
        } else {
            canonical.map(|c| c.num_layers).unwrap_or(1)
        };
        let resolved_vocab = if vocab_size > 0 {
            vocab_size
        } else {
            canonical.map(|c| c.vocab_size).unwrap_or(0)
        };

        let total_weight_bytes = get_u64(&["total_weight_bytes"])
            .or_else(|| model_dir.and_then(sum_safetensors_bytes))
            .or_else(|| canonical.map(|c| c.total_weight_bytes))
            .unwrap_or_else(|| {
                estimate_weight_bytes_from_json(
                    resolved_layers,
                    get_u64(&["hidden_size", "d_model"]).unwrap_or(4096),
                    get_u64(&["intermediate_size", "moe_intermediate_size"]).unwrap_or(8192),
                    resolved_num_experts,
                    resolved_vocab,
                )
            });

        let display_name = get_str(&["display_name", "_name_or_path"])
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| canonical.map(|c| c.display_name.to_string()))
            .or_else(|| architectures.first().cloned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if model_type.is_empty() {
                    "custom-model".to_string()
                } else {
                    model_type
                }
            });

        Ok((
            Self {
                display_name,
                num_layers: resolved_layers,
                has_recurrent_mixer,
                has_sparse_topk_attn,
                has_sliding_window_attn,
                has_full_global_gqa,
                residual,
                is_routed_moe,
                num_experts: resolved_num_experts,
                top_k_experts: resolved_top_k,
                vocab_size: resolved_vocab,
                has_ple_engram,
                has_native_mtp,
                has_dflash2,
                total_weight_bytes,
            },
            canonical,
        ))
    }

    /// Resolve a CLI `--model` argument: canonical slug, `config.json` path, or model directory.
    pub fn from_model_arg(
        arg: &str,
    ) -> Result<(Self, Option<&'static ModelTraitsSpec>, String), String> {
        if let Some(spec) = Self::find_canonical_by_slug(arg) {
            return Ok((
                Self::from_spec(spec),
                Some(spec),
                format!("ssot:{}", spec.slug),
            ));
        }
        let path = Path::new(arg);
        let (cfg_path, dir_opt) = if path.is_dir() {
            (path.join("config.json"), Some(path))
        } else {
            (path.to_path_buf(), path.parent())
        };
        let raw = std::fs::read_to_string(&cfg_path).map_err(|e| {
            format!(
                "failed to read `{}` (and `{arg}` is not a canonical slug: qwen4|qwen38|inkling2|muse-glimmer|mistral-5-nano|dory2): {e}",
                cfg_path.display()
            )
        })?;
        let (traits, canonical) = Self::from_config_json_str(&raw, dir_opt)?;
        Ok((traits, canonical, cfg_path.display().to_string()))
    }
}

/// Target Blackwell SKU profile used for synthesis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkuTarget {
    pub name: String,
    pub vram_bytes: u64,
    pub usable_vram_bytes: u64,
    pub is_half_rate_geforce: bool,
}

impl SkuTarget {
    pub fn from_ref_sku(sku: &RefSkuSpec) -> Self {
        Self {
            name: sku.name.to_string(),
            vram_bytes: sku.vram_bytes,
            usable_vram_bytes: sku.usable_vram_bytes,
            is_half_rate_geforce: sku.is_half_rate_geforce,
        }
    }

    pub fn from_vram_gib(vram_gib: u64, is_half_rate_geforce: bool) -> Self {
        let vram_bytes = vram_gib.saturating_mul(1024 * 1024 * 1024);
        let usable_vram_bytes = vram_bytes.saturating_sub(SKU_RESERVE_BYTES_1374_SSOT);
        let name = if is_half_rate_geforce {
            format!("Custom GeForce Blackwell {vram_gib} GiB (0.5x plain MMA)")
        } else {
            format!("Custom Blackwell PRO/Unified {vram_gib} GiB")
        };
        Self {
            name,
            vram_bytes,
            usable_vram_bytes,
            is_half_rate_geforce,
        }
    }

    pub fn from_sku_slug(slug: &str) -> Option<Self> {
        let idx = match slug.trim().to_ascii_lowercase().as_str() {
            "5070ti" | "rtx5070ti" | "16gb" | "geforce16" => 0,
            "pro4500" | "rtxpro4500" | "32gb" => 1,
            "pro5000" | "rtxpro5000" | "72gb" => 2,
            "gb10" | "spark" | "128gb" | "unified" => 3,
            _ => return None,
        };
        REFERENCE_4_SKUS_1374.get(idx).map(Self::from_ref_sku)
    }

    /// Detect live CUDA Blackwell device when available; otherwise fall back to RTX PRO 4500 32GB.
    pub fn detect_host_or_default() -> Self {
        if let Ok(ctx) = CudaContextHandle::init(0) {
            if let Ok((free_vram, total_vram)) = ctx.mem_info() {
                let lower = ctx.device_name.to_ascii_lowercase();
                let is_half_rate_geforce = lower.contains("geforce")
                    || ((lower.contains("5090")
                        || lower.contains("5080")
                        || lower.contains("5070")
                        || lower.contains("5060"))
                        && !lower.contains("pro"));
                let usable = (free_vram as u64).saturating_sub(SKU_RESERVE_BYTES_1374_SSOT);
                return Self {
                    name: ctx.device_name.clone(),
                    vram_bytes: total_vram as u64,
                    usable_vram_bytes: usable,
                    is_half_rate_geforce,
                };
            }
        }
        Self::from_ref_sku(&REFERENCE_4_SKUS_1374[1])
    }
}

/// Active anti-pattern guard enforced by `ModelOptSynthesis`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AntiPatternGuard {
    pub guard_id: &'static str,
    pub status: &'static str,
    pub detail: String,
}

/// Horizontal rollout ratchet summary for canonical models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BacklogRatchetReport {
    pub required_mask_union: u64,
    pub implemented_mask: u64,
    pub known_backlog_mask: u64,
    pub unaccounted_missing_mask: u64,
    pub ratchet_ok: bool,
}

/// Complete synthesized strategy produced by `synthesize_strategy`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesizedStrategy {
    pub traits: ModelArchTraits,
    pub sku: SkuTarget,
    pub kv_mode: KvPrecisionMode,
    pub is_greedy: bool,
    pub has_grammar_conflict: bool,
    pub canonical_spec: Option<&'static ModelTraitsSpec>,
    pub synthesized_mask: u64,
    pub conflict_free: bool,
}

impl SynthesizedStrategy {
    #[inline]
    pub const fn has_pass(&self, pass_mask: u64) -> bool {
        (self.synthesized_mask & pass_mask) != 0
    }

    pub fn enabled_passes(&self) -> Vec<&'static OptPassMeta> {
        OPT_PASS_CATALOG
            .iter()
            .filter(|p| (self.synthesized_mask & p.mask) != 0)
            .collect()
    }

    pub fn guards(&self) -> Vec<AntiPatternGuard> {
        let mut out = Vec::new();
        if self.kv_mode == KvPrecisionMode::Nvfp4Hadamard {
            out.push(AntiPatternGuard {
                guard_id: "FORBID_RESTING_INT8_UNDER_NVFP4_KV",
                status: if (self.synthesized_mask & OPT_IN_PASS_RESTING_INT8_RECURRENT_STATE) == 0
                    && (!self.traits.has_recurrent_mixer
                        || self.has_pass(OPT_PASS_EXACT_FP32_STATE_UNDER_FP4_KV))
                {
                    "ENFORCED"
                } else {
                    "VIOLATED"
                },
                detail: "NVFP4 KV forbids RestingInt8 recurrent state; ExactFp32 forced for recurrent mixers (#1249)".to_string(),
            });
        }
        if !self.is_greedy || self.has_grammar_conflict {
            out.push(AntiPatternGuard {
                guard_id: "DISABLE_GREEDY_ONLY_PASSES_ON_NON_GREEDY_OR_GRAMMAR",
                status: if !self.has_pass(OPT_PASS_CAUCHY_SCHWARZ_CERT_HEAD)
                    && !self.has_pass(OPT_PASS_GREEDY_PATTERN_EXTRAP_WIDE_VERIFY)
                {
                    "ENFORCED"
                } else {
                    "VIOLATED"
                },
                detail: "CertHead and Greedy PatternExtrap disabled under non-greedy or grammar-constrained decoding".to_string(),
            });
        }
        if self.sku.is_half_rate_geforce {
            out.push(AntiPatternGuard {
                guard_id: "GEFORCE_HALF_RATE_PLAIN_MMA_AVOIDANCE",
                status: if self.has_pass(OPT_PASS_MXF8F6F4_UNITY_SCALE_ON_HALF_RATE_GEFORCE)
                    && (self.synthesized_mask & OPT_IN_PASS_PLAIN_FP8_MMA) == 0
                {
                    "ENFORCED"
                } else {
                    "VIOLATED"
                },
                detail: "Half-rate GeForce Blackwell forces mxf8f6f4 unity-scale MMA and forbids plain FP8 MMA".to_string(),
            });
        }
        if self.traits.is_routed_moe && self.sku.usable_vram_bytes < self.traits.total_weight_bytes
        {
            out.push(AntiPatternGuard {
                guard_id: "SPILLED_MOE_RESIDENT_FIRST_DUAL_BUS",
                status: if self.has_pass(OPT_PASS_RESIDENT_FIRST_DUAL_BUS_MOE) {
                    "ENFORCED"
                } else {
                    "VIOLATED"
                },
                detail: format!(
                    "Usable VRAM ({:.2} GiB) < model weights ({:.2} GiB): Resident-First Dual-Bus MoE enabled",
                    self.sku.usable_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    self.traits.total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                ),
            });
        }
        out.push(AntiPatternGuard {
            guard_id: "DEFAULT_RECIPE_EXCLUDES_SEMANTIC_OPT_IN_PASSES",
            status: if (self.synthesized_mask
                & (OPT_IN_PASS_BASIN_KV_SPARSE
                    | OPT_IN_PASS_RESTING_INT8_RECURRENT_STATE
                    | OPT_IN_PASS_PLAIN_FP8_MMA))
                == 0
            {
                "ENFORCED"
            } else {
                "VIOLATED"
            },
            detail: "Default recipe is strictly 0-ULP (BasinKV / RestingInt8 / PlainFp8Mma excluded unless opted in)".to_string(),
        });
        out
    }

    pub fn ratchet_status(&self) -> Option<BacklogRatchetReport> {
        let spec = self.canonical_spec?;
        let covered = spec.implemented_mask | spec.known_backlog_mask;
        let unaccounted = spec.required_mask_union & !covered;
        let ok = check_backlog_ratchet_1374_ir(
            spec.required_mask_union,
            spec.implemented_mask,
            spec.known_backlog_mask,
        );
        Some(BacklogRatchetReport {
            required_mask_union: spec.required_mask_union,
            implemented_mask: spec.implemented_mask,
            known_backlog_mask: spec.known_backlog_mask,
            unaccounted_missing_mask: unaccounted,
            ratchet_ok: ok,
        })
    }

    pub fn to_json(&self) -> String {
        let passes: Vec<String> = self
            .enabled_passes()
            .into_iter()
            .map(|p| {
                format!(
                    "{{\"bit\":{},\"name\":\"{}\",\"summary\":\"{}\"}}",
                    p.bit,
                    json_escape(p.name),
                    json_escape(p.summary)
                )
            })
            .collect();
        let guards: Vec<String> = self
            .guards()
            .into_iter()
            .map(|g| {
                format!(
                    "{{\"id\":\"{}\",\"status\":\"{}\",\"detail\":\"{}\"}}",
                    json_escape(g.guard_id),
                    json_escape(g.status),
                    json_escape(&g.detail)
                )
            })
            .collect();
        let ratchet_json = match self.ratchet_status() {
            Some(r) => {
                let backlog_names: Vec<String> = OPT_PASS_CATALOG
                    .iter()
                    .filter(|p| (r.known_backlog_mask & p.mask) != 0)
                    .map(|p| format!("\"{}\"", json_escape(p.name)))
                    .collect();
                format!(
                    "{{\"canonical_slug\":\"{}\",\"required_mask_union\":{},\"implemented_mask\":{},\"known_backlog_mask\":{},\"unaccounted_missing_mask\":{},\"known_backlog_passes\":[{}],\"ratchet_ok\":{}}}",
                    json_escape(self.canonical_spec.map(|s| s.slug).unwrap_or("")),
                    r.required_mask_union,
                    r.implemented_mask,
                    r.known_backlog_mask,
                    r.unaccounted_missing_mask,
                    backlog_names.join(","),
                    r.ratchet_ok
                )
            }
            None => "null".to_string(),
        };
        format!(
            "{{\"model\":\"{}\",\"traits\":{{\"num_layers\":{},\"has_recurrent_mixer\":{},\"has_sparse_topk_attn\":{},\"has_sliding_window_attn\":{},\"has_full_global_gqa\":{},\"residual\":\"{}\",\"is_multi_stream_residual\":{},\"is_routed_moe\":{},\"num_experts\":{},\"top_k_experts\":{},\"vocab_size\":{},\"cert_head_min_vocab\":{},\"has_ple_engram\":{},\"has_native_mtp\":{},\"has_dflash2\":{},\"total_weight_bytes\":{}}},\"sku\":{{\"name\":\"{}\",\"vram_bytes\":{},\"usable_vram_bytes\":{},\"is_half_rate_geforce\":{}}},\"runtime\":{{\"kv_mode\":\"{}\",\"kv_mode_code\":{},\"is_greedy\":{},\"has_grammar_conflict\":{}}},\"synthesized_mask\":{},\"synthesized_mask_hex\":\"0x{:05x}\",\"enabled_pass_count\":{},\"conflict_free\":{},\"enabled_passes\":[{}],\"guards\":[{}],\"ratchet\":{}}}",
            json_escape(&self.traits.display_name),
            self.traits.num_layers,
            self.traits.has_recurrent_mixer,
            self.traits.has_sparse_topk_attn,
            self.traits.has_sliding_window_attn,
            self.traits.has_full_global_gqa,
            self.traits.residual.label(),
            self.traits.residual.is_multi_stream(),
            self.traits.is_routed_moe,
            self.traits.num_experts,
            self.traits.top_k_experts,
            self.traits.vocab_size,
            CERT_HEAD_MIN_VOCAB_1374_SSOT,
            self.traits.has_ple_engram,
            self.traits.has_native_mtp,
            self.traits.has_dflash2,
            self.traits.total_weight_bytes,
            json_escape(&self.sku.name),
            self.sku.vram_bytes,
            self.sku.usable_vram_bytes,
            self.sku.is_half_rate_geforce,
            self.kv_mode.as_str(),
            self.kv_mode.to_code(),
            self.is_greedy,
            self.has_grammar_conflict,
            self.synthesized_mask,
            self.synthesized_mask,
            passes.len(),
            self.conflict_free,
            passes.join(","),
            guards.join(","),
            ratchet_json,
        )
    }

    pub fn to_human_report(&self) -> String {
        let gib = 1024.0 * 1024.0 * 1024.0;
        let passes = self.enabled_passes();
        let mut lines = Vec::new();
        lines.push("=== LeanSonic ModelOptSynthesis (#1374) ===".to_string());
        lines.push(format!("  Model          : {}", self.traits.display_name));
        lines.push(format!(
            "  SKU            : {} (usable {:.2} / {:.2} GiB, half_rate_geforce={})",
            self.sku.name,
            self.sku.usable_vram_bytes as f64 / gib,
            self.sku.vram_bytes as f64 / gib,
            self.sku.is_half_rate_geforce
        ));
        lines.push(format!(
            "  Runtime Mode   : kv={} | greedy={} | grammar_conflict={}",
            self.kv_mode.as_str(),
            self.is_greedy,
            self.has_grammar_conflict
        ));
        lines.push(format!(
            "  Traits         : layers={}, vocab={}, weights={:.2} GiB, recurrent={}, sparse_topk={}, swa={}, full_gqa={}, moe={}({}x{}), residual={}, ple_engram={}, mtp={}, dflash2={}",
            self.traits.num_layers,
            self.traits.vocab_size,
            self.traits.total_weight_bytes as f64 / gib,
            self.traits.has_recurrent_mixer,
            self.traits.has_sparse_topk_attn,
            self.traits.has_sliding_window_attn,
            self.traits.has_full_global_gqa,
            self.traits.is_routed_moe,
            self.traits.num_experts,
            self.traits.top_k_experts,
            self.traits.residual.label(),
            self.traits.has_ple_engram,
            self.traits.has_native_mtp,
            self.traits.has_dflash2
        ));
        lines.push(format!(
            "  Synthesized    : mask=0x{:05x} ({}) | {} passes | conflict_free={}",
            self.synthesized_mask,
            self.synthesized_mask,
            passes.len(),
            self.conflict_free
        ));
        lines.push("  Enabled 0-ULP Passes:".to_string());
        for p in passes {
            lines.push(format!("    [bit {:02}] {} — {}", p.bit, p.name, p.summary));
        }
        lines.push("  Anti-Pattern Guards:".to_string());
        for g in self.guards() {
            lines.push(format!("    [{}] {} — {}", g.status, g.guard_id, g.detail));
        }
        if let Some(r) = self.ratchet_status() {
            let backlog: Vec<&str> = OPT_PASS_CATALOG
                .iter()
                .filter(|p| (r.known_backlog_mask & p.mask) != 0)
                .map(|p| p.name)
                .collect();
            lines.push(format!(
                "  Rollout Ratchet: ok={} | required=0x{:05x} | implemented=0x{:05x} | known_backlog=0x{:05x} ({})",
                r.ratchet_ok,
                r.required_mask_union,
                r.implemented_mask,
                r.known_backlog_mask,
                if backlog.is_empty() {
                    "none".to_string()
                } else {
                    backlog.join(", ")
                }
            ));
        }
        lines.join("\n")
    }
}

/// Synthesize a Lean 4-verified 0-ULP optimization strategy via Layer 2 `LowRustIR`,
/// attaching an explicit canonical catalog identity only when verified structurally
/// (never inferred from `display_name` / `_name_or_path`, Issue #1407).
pub fn synthesize_strategy_with_canonical(
    traits: &ModelArchTraits,
    canonical_spec: Option<&'static ModelTraitsSpec>,
    sku: &SkuTarget,
    kv_mode: KvPrecisionMode,
    is_greedy: bool,
    has_grammar_conflict: bool,
) -> SynthesizedStrategy {
    let mask = synthesize_opt_mask_ir(
        traits.num_layers,
        traits.has_recurrent_mixer,
        traits.has_sparse_topk_attn,
        traits.has_sliding_window_attn,
        traits.has_full_global_gqa,
        traits.residual.is_multi_stream(),
        traits.is_routed_moe,
        traits.vocab_size,
        traits.has_ple_engram,
        traits.has_native_mtp,
        traits.has_dflash2,
        traits.total_weight_bytes,
        sku.usable_vram_bytes,
        sku.is_half_rate_geforce,
        kv_mode.to_code(),
        is_greedy,
        has_grammar_conflict,
    );
    let conflict_free = validate_opt_mask_conflict_free(
        mask,
        traits,
        sku,
        kv_mode,
        is_greedy,
        has_grammar_conflict,
    );
    SynthesizedStrategy {
        traits: traits.clone(),
        sku: sku.clone(),
        kv_mode,
        is_greedy,
        has_grammar_conflict,
        canonical_spec,
        synthesized_mask: mask,
        conflict_free,
    }
}

/// Synthesize a Lean 4-verified 0-ULP optimization strategy via Layer 2 `LowRustIR`
/// without canonical catalog attribution (fail-closed; use
/// `synthesize_strategy_with_canonical` when canonical identity was structurally resolved).
pub fn synthesize_strategy(
    traits: &ModelArchTraits,
    sku: &SkuTarget,
    kv_mode: KvPrecisionMode,
    is_greedy: bool,
    has_grammar_conflict: bool,
) -> SynthesizedStrategy {
    synthesize_strategy_with_canonical(traits, None, sku, kv_mode, is_greedy, has_grammar_conflict)
}

/// Fail-closed conflict-free check backed directly by Lean 4 `LowRustIR`.
#[inline]
pub fn validate_opt_mask_conflict_free(
    mask: u64,
    traits: &ModelArchTraits,
    sku: &SkuTarget,
    kv_mode: KvPrecisionMode,
    is_greedy: bool,
    has_grammar_conflict: bool,
) -> bool {
    check_opt_mask_conflict_free_1374_ir(
        mask,
        traits.has_recurrent_mixer,
        traits.has_dflash2,
        traits.is_routed_moe,
        sku.is_half_rate_geforce,
        kv_mode.to_code(),
        is_greedy,
        has_grammar_conflict,
    )
}

/// Query the default synthesized strategy for a canonical model slug + host VRAM budget.
pub fn synthesize_canonical_default(
    slug: &str,
    usable_vram_bytes: u64,
    is_half_rate_geforce: bool,
    kv_mode: KvPrecisionMode,
) -> Option<SynthesizedStrategy> {
    let spec = ModelArchTraits::find_canonical_by_slug(slug)?;
    let traits = ModelArchTraits::from_spec(spec);
    let sku = SkuTarget {
        name: if is_half_rate_geforce {
            "Blackwell GeForce".to_string()
        } else {
            "Blackwell PRO/Unified".to_string()
        },
        vram_bytes: usable_vram_bytes.saturating_add(SKU_RESERVE_BYTES_1374_SSOT),
        usable_vram_bytes,
        is_half_rate_geforce,
    };
    Some(synthesize_strategy_with_canonical(
        &traits,
        Some(spec),
        &sku,
        kv_mode,
        true,
        false,
    ))
}

/// Verify all 60 cells (`5 models × 4 SKUs × 3 KV modes`) in `LEAN_60_CELL_PARITY_TABLE`
/// against `synthesize_opt_mask_ir` and `check_opt_mask_conflict_free_1374_ir`.
pub fn check_all_60_cells_parity() -> Result<usize, String> {
    for &(model_idx, sku_idx, kv_code, lean_mask) in LEAN_60_CELL_PARITY_TABLE {
        let spec = MODEL_TRAITS_CATALOG
            .get(model_idx)
            .ok_or_else(|| format!("invalid model_idx {model_idx}"))?;
        let sku_spec = REFERENCE_4_SKUS_1374
            .get(sku_idx)
            .ok_or_else(|| format!("invalid sku_idx {sku_idx}"))?;
        let kv = KvPrecisionMode::from_code(kv_code)
            .ok_or_else(|| format!("invalid kv_code {kv_code}"))?;
        let traits = ModelArchTraits::from_spec(spec);
        let sku = SkuTarget::from_ref_sku(sku_spec);
        let strat = synthesize_strategy_with_canonical(&traits, Some(spec), &sku, kv, true, false);
        if strat.synthesized_mask != lean_mask {
            return Err(format!(
                "60-cell parity mismatch for ({}, {}, {}): rust=0x{:05x} != lean=0x{:05x}",
                spec.slug,
                sku_spec.name,
                kv.as_str(),
                strat.synthesized_mask,
                lean_mask
            ));
        }
        if !strat.conflict_free {
            return Err(format!(
                "60-cell conflict_free failed for ({}, {}, {})",
                spec.slug,
                sku_spec.name,
                kv.as_str()
            ));
        }
    }
    Ok(LEAN_60_CELL_PARITY_TABLE.len())
}

fn detect_canonical_spec(
    model_type: &str,
    arch_joined: &str,
    num_layers: u64,
    num_experts: u64,
) -> Option<&'static ModelTraitsSpec> {
    if model_type.contains("qwen4_exp") || arch_joined.contains("qwen4exp") {
        if num_layers == 40 || num_experts == 256 {
            return ModelArchTraits::find_canonical_by_slug("qwen4");
        }
        return ModelArchTraits::find_canonical_by_slug("qwen38");
    }
    if model_type.contains("qwen4") || arch_joined.contains("qwen4") {
        return ModelArchTraits::find_canonical_by_slug("qwen4");
    }
    if model_type.contains("qwen38") || model_type.contains("qwen3_8") {
        return ModelArchTraits::find_canonical_by_slug("qwen38");
    }
    if model_type.contains("inkling") || arch_joined.contains("inkling") {
        return ModelArchTraits::find_canonical_by_slug("inkling2");
    }
    if model_type.contains("muse")
        || model_type.contains("glimmer")
        || arch_joined.contains("glimmer")
        || arch_joined.contains("muse")
    {
        return ModelArchTraits::find_canonical_by_slug("muse-glimmer");
    }
    if model_type.contains("nemochonk")
        || model_type.contains("mistral5")
        || model_type.contains("mistral_5")
        || arch_joined.contains("nemochonk")
        || arch_joined.contains("mistral5")
    {
        return ModelArchTraits::find_canonical_by_slug("mistral-5-nano");
    }
    if model_type.contains("dory2")
        || model_type.contains("dory_2")
        || arch_joined.contains("dory2")
    {
        return ModelArchTraits::find_canonical_by_slug("dory2");
    }
    None
}

fn detect_dflash2_in_dir(dir: &Path) -> bool {
    let direct = dir.join("dflash2");
    if direct.exists() {
        return true;
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name.contains("dflash") {
                return true;
            }
        }
    }
    false
}

fn sum_safetensors_bytes(dir: &Path) -> Option<u64> {
    let rd = std::fs::read_dir(dir).ok()?;
    let mut total = 0u64;
    let mut found = false;
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
                found = true;
            }
        }
    }
    if found {
        Some(total)
    } else {
        None
    }
}

fn estimate_weight_bytes_from_json(
    num_layers: u64,
    hidden_size: u64,
    intermediate_size: u64,
    num_experts: u64,
    vocab_size: u64,
) -> u64 {
    let expert_mult = if num_experts > 1 { num_experts } else { 1 };
    let mlp_params = num_layers
        .saturating_mul(expert_mult)
        .saturating_mul(3)
        .saturating_mul(hidden_size)
        .saturating_mul(intermediate_size);
    let attn_params = num_layers
        .saturating_mul(4)
        .saturating_mul(hidden_size)
        .saturating_mul(hidden_size);
    let embed_params = vocab_size.saturating_mul(hidden_size).saturating_mul(2);
    // Conservative NVFP4 (~0.55 B/param) estimate for unknown models without safetensors on disk.
    let total_params = mlp_params
        .saturating_add(attn_params)
        .saturating_add(embed_params);
    total_params.saturating_mul(11) / 20
}

// ============================================================================
// Minimal zero-dependency JSON parser for HuggingFace `config.json`
// ============================================================================

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    U64(u64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(n) => Some(*n),
            Self::Num(f) if *f >= 0.0 && f.is_finite() => Some(*f as u64),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            Some(c) => Err(format!(
                "unexpected JSON char '{}' at byte {}",
                c as char, self.pos
            )),
            None => Err("unexpected EOF in JSON".to_string()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "unterminated escape in JSON string".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("truncated \\u escape in JSON".to_string());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
                            let cp = u32::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex in \\u escape".to_string())?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                        other => out.push(other as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
        if let Ok(u) = s.parse::<u64>() {
            return Ok(JsonVal::U64(u));
        }
        let val = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON number `{s}`"))?;
        if !crate::generated_low_ir::json_float_admissible_1718_ir(val.is_finite(), false) {
            return Err(format!("non-finite JSON number `{s}`"));
        }
        Ok(JsonVal::Num(val))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let key = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key `{key}`"));
            }
            self.pos += 1;
            let val = self.parse_val()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
    }
}

fn parse_json_value(s: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(s);
    p.parse_val()
}
