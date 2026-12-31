//! LeanSonic v2.0.0 — Pure-Rust Strict Self-Documented `config.json` Loader (Issue #410).
//!
//! Backed by Lean 4 Single Source of Truth in `spec/LeanSonic/ConfigSchema.lean`
//! (auto-generated into `crate::generated_config_schema` by `lake exe leansonic-gen`):
//! - `config_defaults_in_range`
//! - `config_unique_param_keys`, `config_unique_cli_flags`, `config_unique_legacy_envs`
//! - `config_non_empty_docs`
//! - `config_precedence_associative`, `config_precedence_strict_order` (`CLI > config.json > Default`)
//!
//! Zero external crates (`Gate 0`).

use std::collections::BTreeMap;
use std::path::Path;

use crate::flist_quant::Sha256;
use crate::generated_config_schema::{
    ConfigDefault, ConfigDomain, ConfigParamMeta, CONFIG_SCHEMA, CONFIG_SCHEMA_VERSION,
};

/// Typed runtime scalar value matching `spec/LeanSonic/ConfigSchema.lean::ParamValue`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigVal {
    Nat(u64),
    Bool(bool),
    Str(String),
    Null,
}

impl ConfigVal {
    pub fn from_default(d: ConfigDefault) -> Self {
        match d {
            ConfigDefault::Nat(n) => Self::Nat(n),
            ConfigDefault::Bool(b) => Self::Bool(b),
            ConfigDefault::Str(s) => Self::Str(s.to_string()),
            ConfigDefault::Null => Self::Null,
        }
    }

    pub fn to_json_literal(&self) -> String {
        match self {
            Self::Nat(n) => n.to_string(),
            Self::Bool(true) => "true".to_string(),
            Self::Bool(false) => "false".to_string(),
            Self::Str(s) => format!("\"{}\"", escape_json_str(s)),
            Self::Null => "null".to_string(),
        }
    }
}

/// Validates `val` against a Lean-verified `ConfigDomain`.
pub fn validate_domain(domain: ConfigDomain, val: &ConfigVal) -> bool {
    match (domain, val) {
        (ConfigDomain::NatRange(lo, hi), ConfigVal::Nat(n)) => *n >= lo && *n <= hi,
        (ConfigDomain::NatSet(allowed), ConfigVal::Nat(n)) => allowed.contains(n),
        (ConfigDomain::NatRangeOrAuto(lo, hi), ConfigVal::Nat(n)) => *n >= lo && *n <= hi,
        (ConfigDomain::NatRangeOrAuto(_, _), ConfigVal::Str(s)) => s == "auto",
        (ConfigDomain::Bool, ConfigVal::Bool(_)) => true,
        (ConfigDomain::EnumStr(allowed), ConfigVal::Str(s)) => allowed.contains(&s.as_str()),
        (ConfigDomain::OptPath, ConfigVal::Null) => true,
        (ConfigDomain::OptPath, ConfigVal::Str(s)) => !s.is_empty(),
        (ConfigDomain::NonEmptyStr, ConfigVal::Str(s)) => !s.is_empty(),
        _ => false,
    }
}

/// Resolved, schema-validated LeanSonic v2.0.0 configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeanSonicConfig {
    values: BTreeMap<(&'static str, &'static str), ConfigVal>,
}

impl Default for LeanSonicConfig {
    fn default() -> Self {
        Self::from_defaults()
    }
}

impl LeanSonicConfig {
    /// Initializes every parameter from its Lean-verified `Default`.
    pub fn from_defaults() -> Self {
        let mut values = BTreeMap::new();
        for meta in CONFIG_SCHEMA {
            values.insert(
                (meta.group, meta.name),
                ConfigVal::from_default(meta.default_val),
            );
        }
        Self { values }
    }

    /// Builds a recommended preset configuration (`16gb-qwen4`, `16gb-inkling`, `16gb-dory2`,
    /// `32gb-inkling`, `32gb-muse-glimmer`, `32gb-mistral5`, `72gb-qwen38`, `72gb-mistral5`).
    pub fn from_preset(preset: &str) -> Result<Self, String> {
        let mut cfg = Self::from_defaults();
        match preset {
            "16gb-qwen4" => {
                // RTX 5070 Ti / 16 GB consumer Blackwell preset (#562 + #563):
                // In-Place NVFP4 QSA KV (5,760 B/tok) + BasinKV W=2048 (11.25 MiB/slot)
                // supports up to 512K x 4 = 2M total context on 32 GB RAM with --engram-ssd,
                // and effort="none" curbs Simplified Chinese / English <think> leakage (#520).
                cfg.set("model", "max_context", ConfigVal::Nat(524_288))?;
                cfg.set("model", "effort", ConfigVal::Str("none".into()))?;
                cfg.set("memory", "kv_cache", ConfigVal::Str("nvfp4".into()))?;
                cfg.set("memory", "sparse_kv", ConfigVal::Bool(true))?;
                cfg.set("memory", "sparse_kv_window", ConfigVal::Nat(2_048))?;
                cfg.set(
                    "memory",
                    "sparse_kv_host_format",
                    ConfigVal::Str("wht4".into()),
                )?;
                cfg.set("memory", "prefill_chunk", ConfigVal::Nat(1_024))?;
                cfg.set("memory", "engram_policy", ConfigVal::Str("host".into()))?;
                cfg.set("memory", "prompt_park_gib", ConfigVal::Nat(4))?;
                cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))?;
                cfg.set("serving", "max_slots", ConfigVal::Nat(4))?;
            }
            "16gb-inkling" => {
                cfg.set("model", "max_context", ConfigVal::Nat(16_384))?;
                cfg.set("memory", "sparse_kv", ConfigVal::Bool(true))?;
                cfg.set("memory", "sparse_kv_window", ConfigVal::Nat(2_048))?;
                cfg.set(
                    "memory",
                    "sparse_kv_host_format",
                    ConfigVal::Str("wht4".into()),
                )?;
                cfg.set("memory", "gpu_scales", ConfigVal::Str("packed".into()))?;
                cfg.set("memory", "prefill_chunk", ConfigVal::Nat(512))?;
                cfg.set("memory", "prompt_park_gib", ConfigVal::Nat(4))?;
                cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))?;
                cfg.set("serving", "max_slots", ConfigVal::Nat(4))?;
            }
            "16gb-dory2" => {
                // Dory2.0-4B-Q8 (4.00 GiB weights, ~6.8 GiB @ 24K ctx) with 0-ULP loop_draft:
                // Fits comfortably on 16 GB Blackwell GPUs with full K=1..4 elastic loops.
                cfg.set("model", "max_context", ConfigVal::Nat(32_768))?;
                cfg.set("model", "effort", ConfigVal::Str("none".into()))?;
                cfg.set("memory", "kv_cache", ConfigVal::Str("fp16".into()))?;
                cfg.set("memory", "sparse_kv", ConfigVal::Bool(false))?;
                cfg.set("memory", "prefill_chunk", ConfigVal::Nat(512))?;
                cfg.set("memory", "prompt_park_gib", ConfigVal::Nat(4))?;
                cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))?;
                cfg.set("serving", "max_slots", ConfigVal::Nat(1))?;
            }
            "32gb-inkling" => {
                cfg.set("model", "max_context", ConfigVal::Nat(65_536))?;
                cfg.set("memory", "sparse_kv", ConfigVal::Bool(false))?;
                cfg.set("memory", "gpu_scales", ConfigVal::Str("packed".into()))?;
                cfg.set("memory", "prefill_chunk", ConfigVal::Nat(512))?;
                cfg.set("memory", "prompt_park_gib", ConfigVal::Nat(8))?;
                cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))?;
                cfg.set("serving", "max_slots", ConfigVal::Nat(8))?;
            }
            "32gb-muse-glimmer" => {
                // RTX PRO 4500 32 GB preset for Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2:
                // Unified 14.67 GiB weights + C=1..16 continuous batching + ExpPack PromptParkPool.
                cfg.set("model", "max_context", ConfigVal::Nat(131_072))?;
                cfg.set("model", "effort", ConfigVal::Str("none".into()))?;
                cfg.set("memory", "kv_cache", ConfigVal::Str("fp16".into()))?;
                cfg.set("memory", "sparse_kv", ConfigVal::Bool(false))?;
                cfg.set("memory", "prefill_chunk", ConfigVal::Nat(1_024))?;
                cfg.set("memory", "prompt_park_gib", ConfigVal::Nat(8))?;
                cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))?;
                cfg.set("serving", "max_slots", ConfigVal::Nat(16))?;
            }
            "32gb-mistral5" => {
                // RTX PRO 4500 32 GB preset for Mistral-5-Nano (95B-A7B NVFP4 + Native MTP):
                // ~28.5 GiB resident + Elastic VMM cold experts + INT8 64K DSA KV.
                cfg.set("model", "max_context", ConfigVal::Nat(65_536))?;
                cfg.set("model", "effort", ConfigVal::Str("none".into()))?;
                cfg.set("memory", "kv_cache", ConfigVal::Str("int8".into()))?;
                cfg.set("memory", "sparse_kv", ConfigVal::Bool(false))?;
                cfg.set("memory", "prefill_chunk", ConfigVal::Nat(1_024))?;
                cfg.set("memory", "prompt_park_gib", ConfigVal::Nat(8))?;
                cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))?;
                cfg.set("serving", "max_slots", ConfigVal::Nat(1))?;
            }
            "72gb-qwen38" => {
                cfg.set("model", "max_context", ConfigVal::Nat(65_536))?;
                cfg.set("memory", "kv_cache", ConfigVal::Str("nvfp4".into()))?;
                cfg.set("memory", "sparse_kv", ConfigVal::Bool(true))?;
                cfg.set("memory", "sparse_kv_window", ConfigVal::Nat(1_920))?;
                cfg.set("memory", "engram_policy", ConfigVal::Str("auto".into()))?;
                cfg.set("memory", "engram_headroom_gib", ConfigVal::Nat(12))?;
                cfg.set("memory", "prompt_park_gib", ConfigVal::Nat(16))?;
                cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))?;
                cfg.set("speculative", "mtp_vocab", ConfigVal::Nat(32_768))?;
                cfg.set("serving", "max_slots", ConfigVal::Nat(4))?;
            }
            "72gb-mistral5" => {
                // RTX PRO 5000 72 GB preset for Mistral-5-Nano (95B-A7B NVFP4 + Native MTP):
                // Full ~48.5 GiB resident VRAM + INT8 64K DSA KV + ExpPack PromptParkPool.
                cfg.set("model", "max_context", ConfigVal::Nat(65_536))?;
                cfg.set("model", "effort", ConfigVal::Str("none".into()))?;
                cfg.set("memory", "kv_cache", ConfigVal::Str("int8".into()))?;
                cfg.set("memory", "sparse_kv", ConfigVal::Bool(false))?;
                cfg.set("memory", "prefill_chunk", ConfigVal::Nat(1_024))?;
                cfg.set("memory", "prompt_park_gib", ConfigVal::Nat(16))?;
                cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))?;
                cfg.set("serving", "max_slots", ConfigVal::Nat(1))?;
            }
            other => {
                return Err(format!(
                    "unknown preset `{other}` (expected `16gb-qwen4`, `16gb-inkling`, `16gb-dory2`, `32gb-inkling`, `32gb-muse-glimmer`, `32gb-mistral5`, `72gb-qwen38`, or `72gb-mistral5`)"
                ));
            }
        }
        Ok(cfg)
    }

    /// Loads and strictly validates a Self-Documented `config.json` from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config `{}`: {e}", path.display()))?;
        Self::from_json_str(&src).map_err(|e| format!("invalid config `{}`: {e}", path.display()))
    }

    /// Parses and strictly validates a Self-Documented `config.json` string (`schema_version: "2.0"`).
    pub fn from_json_str(src: &str) -> Result<Self, String> {
        let root = parse_json(src)?;
        let JsonVal::Object(top_entries) = root else {
            return Err("top-level config must be a JSON object".into());
        };

        // Check `schema_version`
        let mut saw_version = false;
        let valid_groups: Vec<&'static str> = {
            let mut g = Vec::new();
            for meta in CONFIG_SCHEMA {
                if !g.contains(&meta.group) {
                    g.push(meta.group);
                }
            }
            g
        };

        let mut cfg = Self::from_defaults();

        for (top_key, top_val) in top_entries {
            if top_key == "schema_version" {
                saw_version = true;
                match top_val {
                    JsonVal::Str(v) if v == CONFIG_SCHEMA_VERSION => continue,
                    JsonVal::Str(v) => {
                        return Err(format!(
                            "unsupported `schema_version`: \"{v}\" (expected \"{CONFIG_SCHEMA_VERSION}\")"
                        ));
                    }
                    _ => {
                        return Err(format!(
                            "`schema_version` must be string \"{CONFIG_SCHEMA_VERSION}\""
                        ));
                    }
                }
            }

            if !valid_groups.contains(&top_key.as_str()) {
                let hint = suggest_closest(&top_key, &valid_groups);
                return Err(format!(
                    "unknown top-level config group `{top_key}`{hint} (valid groups: {})",
                    valid_groups.join(", ")
                ));
            }

            let JsonVal::Object(param_entries) = top_val else {
                return Err(format!("config group `{top_key}` must be a JSON object"));
            };

            let valid_params: Vec<&'static str> = CONFIG_SCHEMA
                .iter()
                .filter(|m| m.group == top_key)
                .map(|m| m.name)
                .collect();

            for (param_key, param_val) in param_entries {
                let Some(meta) = find_param(&top_key, &param_key) else {
                    let hint = suggest_closest(&param_key, &valid_params);
                    return Err(format!(
                        "unknown parameter `{top_key}.{param_key}`{hint} (valid keys in `{top_key}`: {})",
                        valid_params.join(", ")
                    ));
                };

                let JsonVal::Object(leaf_entries) = param_val else {
                    return Err(format!(
                        "parameter `{}.{}` must be a Self-Documented object `{{\"Description\": ..., \"Range\": ..., \"Default\": ..., \"Setting\": ...}}` (Description: {}; Range: {})",
                        meta.group, meta.name, meta.description, meta.range_desc
                    ));
                };

                const VALID_LEAVES: &[&str] = &["Description", "Range", "Default", "Setting"];
                let mut setting_val: Option<JsonVal> = None;
                for (lk, lv) in leaf_entries {
                    if !VALID_LEAVES.contains(&lk.as_str()) {
                        let hint = suggest_closest(&lk, VALID_LEAVES);
                        return Err(format!(
                            "unknown field `{}.{}.{lk}`{hint} (allowed fields: Description, Range, Default, Setting)",
                            meta.group, meta.name
                        ));
                    }
                    if lk == "Setting" {
                        setting_val = Some(lv);
                    }
                }

                // Omitted or `null` Setting adopts Lean-verified Default.
                let resolved = match setting_val {
                    None | Some(JsonVal::Null) => ConfigVal::from_default(meta.default_val),
                    Some(jv) => {
                        let cv = json_to_config_val(jv, meta)?;
                        if !validate_domain(meta.domain, &cv) {
                            return Err(format!(
                                "out-of-range Setting `{}` for `{}.{}` — Description: {} | Allowed Range: {}",
                                cv.to_json_literal(),
                                meta.group,
                                meta.name,
                                meta.description,
                                meta.range_desc
                            ));
                        }
                        cv
                    }
                };
                cfg.values.insert((meta.group, meta.name), resolved);
            }
        }

        if !saw_version {
            return Err(format!(
                "missing required top-level `schema_version` (expected \"{CONFIG_SCHEMA_VERSION}\")"
            ));
        }
        Ok(cfg)
    }

    /// Sets and validates a single parameter (`CLI > config.json > Default`).
    pub fn set(&mut self, group: &str, name: &str, val: ConfigVal) -> Result<(), String> {
        let meta = find_param(group, name)
            .ok_or_else(|| format!("unknown config parameter `{group}.{name}`"))?;
        if !validate_domain(meta.domain, &val) {
            return Err(format!(
                "out-of-range value `{}` for `{}.{}` — Description: {} | Allowed Range: {}",
                val.to_json_literal(),
                meta.group,
                meta.name,
                meta.description,
                meta.range_desc
            ));
        }
        self.values.insert((meta.group, meta.name), val);
        Ok(())
    }

    /// Looks up a parameter's current resolved value.
    pub fn get(&self, group: &str, name: &str) -> Option<&ConfigVal> {
        let meta = find_param(group, name)?;
        self.values.get(&(meta.group, meta.name))
    }

    pub fn get_str(&self, group: &str, name: &str) -> Option<&str> {
        match self.get(group, name) {
            Some(ConfigVal::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_u64(&self, group: &str, name: &str) -> Option<u64> {
        match self.get(group, name) {
            Some(ConfigVal::Nat(n)) => Some(*n),
            _ => None,
        }
    }

    pub fn get_bool(&self, group: &str, name: &str) -> Option<bool> {
        match self.get(group, name) {
            Some(ConfigVal::Bool(b)) => Some(*b),
            _ => None,
        }
    }

    /// Emits the canonical Self-Documented `config.json` string (`schema_version: "2.0"`),
    /// ordered deterministically by Lean's `CONFIG_SCHEMA`.
    pub fn to_self_documented_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"schema_version\": \"{}\",\n",
            CONFIG_SCHEMA_VERSION
        ));

        let mut groups: Vec<&'static str> = Vec::new();
        for meta in CONFIG_SCHEMA {
            if !groups.contains(&meta.group) {
                groups.push(meta.group);
            }
        }

        for (gi, &group) in groups.iter().enumerate() {
            out.push_str(&format!("  \"{group}\": {{\n"));
            let members: Vec<&ConfigParamMeta> =
                CONFIG_SCHEMA.iter().filter(|m| m.group == group).collect();
            for (mi, meta) in members.iter().enumerate() {
                let setting = self
                    .values
                    .get(&(meta.group, meta.name))
                    .cloned()
                    .unwrap_or_else(|| ConfigVal::from_default(meta.default_val));
                let def_lit = ConfigVal::from_default(meta.default_val).to_json_literal();
                let set_lit = setting.to_json_literal();
                out.push_str(&format!("    \"{}\": {{\n", meta.name));
                out.push_str(&format!(
                    "      \"Description\": \"{}\",\n",
                    escape_json_str(meta.description)
                ));
                out.push_str(&format!(
                    "      \"Range\": \"{}\",\n",
                    escape_json_str(meta.range_desc)
                ));
                out.push_str(&format!("      \"Default\": {def_lit},\n"));
                out.push_str(&format!("      \"Setting\": {set_lit}\n"));
                out.push_str(if mi + 1 < members.len() {
                    "    },\n"
                } else {
                    "    }\n"
                });
            }
            out.push_str(if gi + 1 < groups.len() {
                "  },\n"
            } else {
                "  }\n"
            });
        }
        out.push_str("}\n");
        out
    }

    /// Deterministic FIPS-180-4 SHA-256 of the canonical Self-Documented JSON representation.
    pub fn sha256_hex(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.to_self_documented_json().as_bytes());
        h.finalize_hex()
    }

    /// Applies resolved non-default `config.json` values to the process environment for runtime
    /// modules that read `LEANSONIC_*` knobs, ensuring `0-ULP` parity with legacy CLI/env flags.
    /// Explicit environment overrides already set in the process are preserved if `respect_existing`.
    pub fn apply_to_env(&self, respect_existing: bool) {
        let set_env = |var: &str, val: String| {
            if var.is_empty() {
                return;
            }
            if respect_existing && std::env::var_os(var).is_some() {
                return;
            }
            // SAFETY: invoked during single-threaded CLI startup before worker threads spawn.
            unsafe {
                std::env::set_var(var, val);
            }
        };

        for meta in CONFIG_SCHEMA {
            if meta.legacy_env_var.is_empty() {
                continue;
            }
            let Some(val) = self.values.get(&(meta.group, meta.name)) else {
                continue;
            };
            let def = ConfigVal::from_default(meta.default_val);
            if *val == def {
                continue;
            }
            match val {
                ConfigVal::Nat(n) => set_env(meta.legacy_env_var, n.to_string()),
                ConfigVal::Bool(b) => {
                    set_env(meta.legacy_env_var, if *b { "1" } else { "0" }.into())
                }
                ConfigVal::Str(s) => set_env(meta.legacy_env_var, s.clone()),
                ConfigVal::Null => {}
            }
        }
    }
}

fn find_param(group: &str, name: &str) -> Option<&'static ConfigParamMeta> {
    CONFIG_SCHEMA
        .iter()
        .find(|m| m.group == group && m.name == name)
}

fn json_to_config_val(jv: JsonVal, meta: &ConfigParamMeta) -> Result<ConfigVal, String> {
    match jv {
        JsonVal::Null => Ok(ConfigVal::Null),
        JsonVal::Bool(b) => Ok(ConfigVal::Bool(b)),
        JsonVal::Str(s) => Ok(ConfigVal::Str(s)),
        JsonVal::Int(i) if i >= 0 => Ok(ConfigVal::Nat(i as u64)),
        JsonVal::Int(i) => Err(format!(
            "negative integer `{i}` for `{}.{}` — Description: {} | Allowed Range: {}",
            meta.group, meta.name, meta.description, meta.range_desc
        )),
        other => Err(format!(
            "invalid type `{}` for `{}.{}` — Description: {} | Allowed Range: {}",
            other.type_name(),
            meta.group,
            meta.name,
            meta.description,
            meta.range_desc
        )),
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn suggest_closest(unknown: &str, candidates: &[&str]) -> String {
    let best = candidates
        .iter()
        .map(|&c| (c, levenshtein(unknown, c)))
        .min_by_key(|&(_, d)| d);
    match best {
        Some((cand, dist)) if dist <= 3 => format!(" (did you mean `{cand}`?)"),
        _ => String::new(),
    }
}

// ============================================================================
// Minimal Pure-Rust Strict JSON Parser (`0` external crates)
// ============================================================================

#[derive(Debug, Clone)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    #[allow(dead_code)]
    Float(f64),
    Str(String),
    #[allow(dead_code)]
    Array(Vec<JsonVal>),
    Object(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "boolean",
            Self::Int(_) => "integer",
            Self::Float(_) => "float",
            Self::Str(_) => "string",
            Self::Array(_) => "array",
            Self::Object(_) => "object",
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn err(&self, msg: impl Into<String>) -> String {
        format!(
            "JSON parse error at line {}, col {}: {}",
            self.line,
            self.col,
            msg.into()
        )
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.bump();
            } else {
                break;
            }
        }
    }

    fn parse_val(&mut self, depth: usize) -> Result<JsonVal, String> {
        if depth > 64 {
            return Err(self.err("maximum JSON nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(depth + 1),
            Some(b'[') => self.parse_arr(depth + 1),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.parse_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.parse_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.parse_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            Some(c) => Err(self.err(format!("unexpected character `{}`", c as char))),
            None => Err(self.err("unexpected end of input")),
        }
    }

    fn parse_lit(&mut self, expected: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        for &eb in expected {
            if self.bump() != Some(eb) {
                return Err(self.err(format!(
                    "expected `{}`",
                    std::str::from_utf8(expected).unwrap_or("?")
                )));
            }
        }
        Ok(val)
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.bump() != Some(b'"') {
            return Err(self.err("expected `\"`"));
        }
        let mut s = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(s),
                b'\\' => match self.bump() {
                    Some(b'"') => s.push('"'),
                    Some(b'\\') => s.push('\\'),
                    Some(b'/') => s.push('/'),
                    Some(b'b') => s.push('\u{0008}'),
                    Some(b'f') => s.push('\u{000C}'),
                    Some(b'n') => s.push('\n'),
                    Some(b'r') => s.push('\r'),
                    Some(b't') => s.push('\t'),
                    Some(b'u') => {
                        let mut hex = [0u8; 4];
                        for slot in &mut hex {
                            *slot = self
                                .bump()
                                .ok_or_else(|| self.err("truncated \\uXXXX escape"))?;
                        }
                        let hex_s = std::str::from_utf8(&hex)
                            .map_err(|_| self.err("invalid UTF-8 in \\uXXXX"))?;
                        let code = u32::from_str_radix(hex_s, 16)
                            .map_err(|_| self.err("invalid hex in \\uXXXX"))?;
                        let ch = char::from_u32(code)
                            .ok_or_else(|| self.err("invalid Unicode scalar"))?;
                        s.push(ch);
                    }
                    _ => return Err(self.err("invalid escape sequence")),
                },
                b if b < 0x20 => return Err(self.err("unescaped control character in string")),
                b => {
                    // Decode UTF-8 cleanly
                    let start = self.pos - 1;
                    let width = if b < 0x80 {
                        1
                    } else if b & 0xE0 == 0xC0 {
                        2
                    } else if b & 0xF0 == 0xE0 {
                        3
                    } else {
                        4
                    };
                    for _ in 1..width {
                        self.bump()
                            .ok_or_else(|| self.err("truncated UTF-8 sequence"))?;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| self.err("invalid UTF-8 in string"))?;
                    s.push_str(slice);
                }
            }
        }
        Err(self.err("unterminated string literal"))
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.bump();
        }
        let mut is_float = false;
        while let Some(b) = self.peek() {
            match b {
                b'0'..=b'9' => {
                    self.bump();
                }
                b'.' | b'e' | b'E' | b'+' | b'-' => {
                    is_float = true;
                    self.bump();
                }
                _ => break,
            }
        }
        let tok = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid number"))?;
        if is_float {
            let val = tok
                .parse::<f64>()
                .map_err(|_| self.err(format!("invalid float `{tok}`")))?;
            if !crate::generated_low_ir::json_float_admissible_1718_ir(val.is_finite(), false) {
                return Err(self.err(format!("non-finite float `{tok}`")));
            }
            Ok(JsonVal::Float(val))
        } else {
            tok.parse::<i64>()
                .map(JsonVal::Int)
                .map_err(|_| self.err(format!("invalid integer `{tok}`")))
        }
    }

    fn parse_arr(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.bump(); // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(JsonVal::Array(items));
        }
        loop {
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.bump();
                }
                Some(b']') => {
                    self.bump();
                    return Ok(JsonVal::Array(items));
                }
                _ => return Err(self.err("expected `,` or `]` in array")),
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Result<JsonVal, String> {
        self.bump(); // '{'
        self.skip_ws();
        let mut entries: Vec<(String, JsonVal)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(JsonVal::Object(entries));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            if entries.iter().any(|(ek, _)| ek == &k) {
                return Err(self.err(format!("duplicate JSON key `{k}`")));
            }
            self.skip_ws();
            if self.bump() != Some(b':') {
                return Err(self.err("expected `:` after object key"));
            }
            let v = self.parse_val(depth)?;
            entries.push((k, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.bump();
                }
                Some(b'}') => {
                    self.bump();
                    return Ok(JsonVal::Object(entries));
                }
                _ => return Err(self.err("expected `,` or `}` in object")),
            }
        }
    }
}

pub fn parse_json(src: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(src);
    let val = p.parse_val(0)?;
    p.skip_ws();
    if p.peek().is_some() {
        return Err(p.err("trailing characters after root JSON value"));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_satisfy_lean_domains() {
        let cfg = LeanSonicConfig::from_defaults();
        for meta in CONFIG_SCHEMA {
            let val = cfg.get(meta.group, meta.name).expect("missing default");
            assert!(
                validate_domain(meta.domain, val),
                "default for {}.{} failed domain validation",
                meta.group,
                meta.name
            );
        }
    }

    #[test]
    fn presets_roundtrip_self_documented_json_and_sha256() {
        for preset in [
            "16gb-qwen4",
            "16gb-inkling",
            "16gb-dory2",
            "32gb-inkling",
            "32gb-muse-glimmer",
            "32gb-mistral5",
            "72gb-qwen38",
            "72gb-mistral5",
        ] {
            let c1 = LeanSonicConfig::from_preset(preset).expect("valid preset");
            let json = c1.to_self_documented_json();
            assert!(json.contains("\"schema_version\": \"2.0\""));
            assert!(json.contains("\"Description\":"));
            assert!(json.contains("\"Range\":"));
            assert!(json.contains("\"Default\":"));
            assert!(json.contains("\"Setting\":"));

            let c2 = LeanSonicConfig::from_json_str(&json).expect("roundtrip parse");
            assert_eq!(c1, c2, "roundtrip mismatch for preset {preset}");
            assert_eq!(c1.sha256_hex(), c2.sha256_hex());
        }
    }

    #[test]
    fn strict_schema_rejects_unknown_keys_with_typo_suggestions() {
        // Typo in group name
        let bad_group = r#"{"schema_version":"2.0","memroy":{}}"#;
        let err = LeanSonicConfig::from_json_str(bad_group).unwrap_err();
        assert!(err.contains("unknown top-level config group `memroy`"));
        assert!(err.contains("did you mean `memory`"));

        // Typo in parameter name
        let bad_param = r#"{"schema_version":"2.0","speculative":{"spec_dept":{"Setting":4}}}"#;
        let err = LeanSonicConfig::from_json_str(bad_param).unwrap_err();
        assert!(err.contains("unknown parameter `speculative.spec_dept`"));
        assert!(err.contains("did you mean `spec_depth`"));

        // Typo in leaf field
        let bad_leaf = r#"{"schema_version":"2.0","speculative":{"spec_depth":{"Setings":4}}}"#;
        let err = LeanSonicConfig::from_json_str(bad_leaf).unwrap_err();
        assert!(err.contains("unknown field `speculative.spec_depth.Setings`"));
        assert!(err.contains("did you mean `Setting`"));
    }

    #[test]
    fn strict_schema_rejects_out_of_range_with_description_and_range() {
        let bad_val = r#"{"schema_version":"2.0","memory":{"prefill_chunk":{"Setting":300}}}"#;
        let err = LeanSonicConfig::from_json_str(bad_val).unwrap_err();
        assert!(err.contains("out-of-range Setting `300` for `memory.prefill_chunk`"));
        assert!(err.contains("Description:"));
        assert!(err.contains("64 | 128 | 256 | 512 | 1024"));

        let bad_port = r#"{"schema_version":"2.0","serving":{"port":{"Setting":0}}}"#;
        let err = LeanSonicConfig::from_json_str(bad_port).unwrap_err();
        assert!(err.contains("out-of-range Setting `0` for `serving.port`"));
        assert!(err.contains("1 to 65535"));
    }

    #[test]
    fn null_or_omitted_setting_uses_lean_default_and_cli_overrides_config() {
        let src = r#"{
            "schema_version": "2.0",
            "speculative": {
                "spec_depth": { "Setting": 6 },
                "mtp_vocab": { "Setting": null }
            },
            "serving": {
                "port": { "Description": "custom doc" }
            }
        }"#;
        let mut cfg = LeanSonicConfig::from_json_str(src).unwrap();
        assert_eq!(cfg.get_u64("speculative", "spec_depth"), Some(6));
        assert_eq!(cfg.get_u64("speculative", "mtp_vocab"), Some(0)); // Lean default
        assert_eq!(cfg.get_u64("serving", "port"), Some(8080)); // Lean default

        // CLI override takes highest precedence
        cfg.set("speculative", "spec_depth", ConfigVal::Str("auto".into()))
            .unwrap();
        assert_eq!(cfg.get_str("speculative", "spec_depth"), Some("auto"));
    }
}
