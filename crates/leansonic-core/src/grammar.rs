//! Pure-Rust Deterministic JSON Schema / Tool Grammar Engine, Packed `uint32_t`
//! Allow-Bitset LRU Cache, Forced Continuation (Jump-Forward), and Speculative
//! Draft Pruning (`Issue #454`).
//!
//! # Formal Correspondence (`spec/LeanSonic/Proofs/GrammarBitset.lean`)
//! - `AllowBitset`: packed `(n_vocab + 31) / 32` `u32` words (`32x` smaller than `f32[n_vocab]`),
//!   matching `bitset_word_in_bounds`, `bitset_bit_in_bounds`, `bitset_bytes_le_f32_logits`.
//! - `apply_to_logits`: masks bit-0 tokens to `-inf` and preserves bit-1 logits bit-for-bit
//!   (`disallowed_token_masked_out`, `allowed_token_preserves_logit`, `masked_argmax_sound`).
//! - `forced_continuation`: Jump-Forward extraction matching `forced_token_unique_equivalence`.
//! - `prune_spec_draft`: truncates speculative draft sequences (`DFlash 2` / `MTP` / `Suffix`)
//!   at the first grammar-violating token (`prune_draft_all_valid`).
//!
//! Design attribution: Inspired by `jesdga95/basalt` (MIT License, PR #1148 / #1151)
//! end-to-end `uint32_t` bitset masking and forced continuation; clean-room pure Rust
//! implementation with zero external crates (Gate 0).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::generated_low_ir::{
    grammar_byte_is_json_escape_1717_ir, grammar_byte_is_printable_1153_ir,
    grammar_byte_is_unescaped_string_safe_1717_ir, grammar_eq_u64_1153_ir,
    grammar_exceeds_limit_1153_ir, grammar_idx_in_bounds_1153_ir,
    grammar_lit_union_1byte_hoist_eligible_1671_ir, grammar_lit_union_bsearch_eligible_1574_ir,
    grammar_lit_union_second_byte_eligible_1574_ir, grammar_nonzero_len_1153_ir,
    grammar_num_direct_eligible_1584_ir, grammar_num_step_is_delegate_1584_ir,
    grammar_num_step_is_local_1584_ir, grammar_opt_fields_close_allowed_1595_ir,
    grammar_opt_fields_direct_eligible_1595_ir, grammar_opt_fields_key_first_byte_1595_ir,
    grammar_reached_limit_1153_ir, grammar_reject_unsupported_constraint_1337_ir,
    grammar_schema_depth_exceeded_1238_ir, grammar_schema_merge_addl_props_1755_ir,
    grammar_token_admissible_1718_ir, grammar_within_limit_1153_ir,
    json_schema_const_conjunction_ok_1770_ir, json_schema_const_matches_kind_1770_ir,
    json_schema_has_ref_siblings_1756_ir, rfc8259_num_is_accepting_1426_ir,
    rfc8259_num_step_1426_ir,
};

// ---------------------------------------------------------------------------
// 1. Packed `uint32_t` Allow-Bitset (32x smaller than `f32[n_vocab]`)
// ---------------------------------------------------------------------------

/// Number of `u32` words required for `n_vocab` allow bits (`(n_vocab + 31) / 32`).
#[inline]
pub const fn bitset_words(n_vocab: usize) -> usize {
    n_vocab.div_ceil(32)
}

/// Packed `uint32_t` vocabulary allow-bitset ready for direct H2D transfer (~31 KB for 248K vocab).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllowBitset {
    n_vocab: usize,
    words: Vec<u32>,
}

impl AllowBitset {
    /// Allocate an empty bitset (all tokens disallowed).
    pub fn new_empty(n_vocab: usize) -> Self {
        Self {
            n_vocab,
            words: vec![0u32; bitset_words(n_vocab)],
        }
    }

    /// Allocate a full bitset (all tokens `0..n_vocab` allowed; trailing pad bits are 0).
    pub fn new_all(n_vocab: usize) -> Self {
        let mut words = vec![u32::MAX; bitset_words(n_vocab)];
        let rem = n_vocab & 31;
        if grammar_nonzero_len_1153_ir(rem as u64) {
            if let Some(last) = words.last_mut() {
                *last = (1u32 << rem) - 1;
            }
        }
        Self { n_vocab, words }
    }

    #[inline]
    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    #[inline]
    pub fn as_u32_slice(&self) -> &[u32] {
        &self.words
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.words.len() * 4
    }

    #[inline]
    pub fn allow(&mut self, token_id: usize) {
        if grammar_idx_in_bounds_1153_ir(token_id as u64, self.n_vocab as u64) {
            self.words[token_id >> 5] |= 1u32 << (token_id & 31);
        }
    }

    #[inline]
    pub fn disallow(&mut self, token_id: usize) {
        if grammar_idx_in_bounds_1153_ir(token_id as u64, self.n_vocab as u64) {
            self.words[token_id >> 5] &= !(1u32 << (token_id & 31));
        }
    }

    #[inline]
    pub fn is_allowed(&self, token_id: usize) -> bool {
        if grammar_reached_limit_1153_ir(token_id as u64, self.n_vocab as u64) {
            return false;
        }
        ((self.words[token_id >> 5] >> (token_id & 31)) & 1u32) != 0
    }

    /// Count how many tokens are currently allowed.
    pub fn count_allowed(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Returns `true` if at least one token ID is allowed.
    #[inline]
    pub fn has_any_allowed(&self) -> bool {
        self.words
            .iter()
            .any(|&w| grammar_nonzero_len_1153_ir(w as u64))
    }

    /// Intersects `self` with `other` (`self & other`) when at least one token remains allowed;
    /// otherwise preserves `self` unchanged so a strict `response_format` JSON schema literal
    /// (e.g., `const`/`enum`) never deadlocks under an active `ScriptGuard` mask (`#1685`).
    pub fn intersect_if_nonempty(&self, other: &Self) -> Self {
        let n = self.n_vocab.min(other.n_vocab);
        let len = self.words.len().min(other.words.len());
        let mut words = Vec::with_capacity(self.words.len());
        let mut any_nonzero = false;
        for i in 0..len {
            let w = self.words[i] & other.words[i];
            if grammar_nonzero_len_1153_ir(w as u64) {
                any_nonzero = true;
            }
            words.push(w);
        }
        if !any_nonzero || !grammar_nonzero_len_1153_ir(n as u64) {
            return self.clone();
        }
        words.resize(self.words.len(), 0);
        Self {
            n_vocab: self.n_vocab,
            words,
        }
    }

    /// If **exactly one** token is allowed in the entire bitset, return its token ID.
    /// By `forced_token_unique_equivalence` in `GrammarBitset.lean`, Jump-Forward can emit
    /// this token directly with 100% output equivalence to running the model!
    pub fn unique_allowed_token(&self) -> Option<u32> {
        let mut found: Option<u32> = None;
        for (wi, &w) in self.words.iter().enumerate() {
            if !grammar_nonzero_len_1153_ir(w as u64) {
                continue;
            }
            if w.count_ones() > 1 || found.is_some() {
                return None;
            }
            let bit = w.trailing_zeros() as usize;
            let tok = (wi << 5) + bit;
            if grammar_idx_in_bounds_1153_ir(tok as u64, self.n_vocab as u64) {
                found = Some(tok as u32);
            }
        }
        found
    }

    /// Apply packed allow-bitset to a host logit slice: disallowed tokens become `-inf`,
    /// allowed tokens are preserved bit-for-bit (`0-ULP`).
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        let limit = logits.len().min(self.n_vocab);
        for (i, slot) in logits.iter_mut().enumerate().take(limit) {
            if !self.is_allowed(i) {
                *slot = f32::NEG_INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Pure-Rust JSON Schema AST & OpenAI `response_format` Parser
// ---------------------------------------------------------------------------

/// Supported JSON Schema subset for deterministic structured output and tool arguments.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum JsonSchema {
    Object {
        /// Ordered `(property_name, schema, is_required)` list.
        properties: Vec<(String, JsonSchema, bool)>,
        /// Whether undeclared extra properties are permitted (`true` by default for non-strict
        /// OpenAI tools/schemas; `false` only when `strict: true` or explicit
        /// `"additionalProperties": false`, #629).
        additional_properties: bool,
    },
    Array {
        items: Box<JsonSchema>,
    },
    String,
    Integer,
    Number,
    Boolean,
    Null,
    /// Exact serialized JSON literals (e.g., `"\"red\""`, `"1"`, `"true"`).
    Enum(Vec<String>),
    /// Single exact serialized JSON literal.
    Const(String),
    /// Arbitrary valid JSON object (`response_format: {"type": "json_object"}`).
    AnyJsonObject,
    /// Deterministic union of JSON Schema branches (`anyOf` / `oneOf` / `"type": [...]`, `#754`).
    Union(Vec<JsonSchema>),
}

/// Parsed OpenAI `response_format` field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { name: String, schema: JsonSchema },
}

// Minimal recursive-descent JSON value parser (zero external crates).
#[derive(Debug, Clone, PartialEq)]
enum JVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    fn to_canonical_json(&self) -> String {
        match self {
            JVal::Null => "null".to_string(),
            JVal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            JVal::Num(s) => s.clone(),
            JVal::Str(s) => encode_json_string(s),
            JVal::Arr(xs) => {
                let mut out = String::from("[");
                for (i, x) in xs.iter().enumerate() {
                    if grammar_nonzero_len_1153_ir(i as u64) {
                        out.push_str(", ");
                    }
                    out.push_str(&x.to_canonical_json());
                }
                out.push(']');
                out
            }
            JVal::Obj(kvs) => {
                let mut out = String::from("{");
                for (i, (k, v)) in kvs.iter().enumerate() {
                    if grammar_nonzero_len_1153_ir(i as u64) {
                        out.push_str(", ");
                    }
                    out.push_str(&encode_json_string(k));
                    out.push_str(": ");
                    out.push_str(&v.to_canonical_json());
                }
                out.push('}');
                out
            }
        }
    }

    fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(kvs) => kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn encode_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while grammar_idx_in_bounds_1153_ir(self.pos as u64, self.bytes.len() as u64)
            && self.bytes[self.pos].is_ascii_whitespace()
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') | Some(b'[') => {
                if self.depth >= 256 {
                    return Err("JSON nesting exceeded max parser depth (256)".into());
                }
                self.depth += 1;
                let res = if self.peek() == Some(b'{') {
                    self.parse_object()
                } else {
                    self.parse_array()
                };
                self.depth -= 1;
                res
            }
            Some(b'"') => self.parse_string().map(JVal::Str),
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(JVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(JVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(JVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JVal::Num),
            other => Err(format!(
                "unexpected JSON token {:?} at offset {}",
                other.map(|b| b as char),
                self.pos
            )),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at offset {}", lit, self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while grammar_idx_in_bounds_1153_ir(self.pos as u64, self.bytes.len() as u64) {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if grammar_eq_u64_1153_ir(b as u64, b'"' as u64) {
                return Ok(out);
            }
            if grammar_eq_u64_1153_ir(b as u64, b'\\' as u64) {
                if grammar_reached_limit_1153_ir(self.pos as u64, self.bytes.len() as u64) {
                    return Err("unterminated JSON string escape".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    other => out.push(other as char),
                }
            } else {
                // Handle UTF-8 multi-byte characters cleanly.
                let start = self.pos - 1;
                let s = std::str::from_utf8(&self.bytes[start..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = s.chars().next().ok_or("unexpected EOF")?;
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<String, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 in number".into())
    }

    fn parse_array(&mut self) -> Result<JVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JVal, String> {
        self.pos += 1; // '{'
        let mut kvs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JVal::Obj(kvs));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let v = self.parse_value()?;
            kvs.push((k, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JVal::Obj(kvs));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

const MAX_JSON_SCHEMA_REF_DEPTH: usize =
    crate::generated_spec::GRAMMAR_MAX_JSON_SCHEMA_REF_DEPTH_SSOT;

/// Decode RFC 3986 percent-encoding (`%XX`) in a URI fragment identifier, failing closed on
/// truncated escapes, non-hex digits, or invalid UTF-8 sequences (`Issue #817`).
fn percent_decode_uri_fragment(raw: &str) -> Result<String, String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while grammar_idx_in_bounds_1153_ir(i as u64, bytes.len() as u64) {
        if grammar_eq_u64_1153_ir(bytes[i] as u64, b'%' as u64) {
            if grammar_reached_limit_1153_ir((i + 2) as u64, bytes.len() as u64) {
                return Err(format!(
                    "truncated percent-encoding in `$ref` fragment `{raw}`"
                ));
            }
            let hi = (bytes[i + 1] as char).to_digit(16).ok_or_else(|| {
                format!("invalid percent-encoding hex in `$ref` fragment `{raw}`")
            })?;
            let lo = (bytes[i + 2] as char).to_digit(16).ok_or_else(|| {
                format!("invalid percent-encoding hex in `$ref` fragment `{raw}`")
            })?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out)
        .map_err(|_| format!("non-UTF-8 percent-encoded bytes in `$ref` fragment `{raw}`"))
}

/// Unescape a single RFC 6901 JSON Pointer reference token (`~1` -> `/`, `~0` -> `~`),
/// failing closed on malformed `~` escapes (`~2`, trailing `~`).
fn unescape_rfc6901_segment(seg: &str) -> Result<String, String> {
    if !seg.contains('~') {
        return Ok(seg.to_string());
    }
    let mut out = String::with_capacity(seg.len());
    let mut chars = seg.chars();
    while let Some(c) = chars.next() {
        if c == '~' {
            match chars.next() {
                Some('0') => out.push('~'),
                Some('1') => out.push('/'),
                Some(other) => {
                    return Err(format!(
                        "invalid RFC 6901 escape `~{other}` in `$ref` segment `{seg}`"
                    ));
                }
                None => {
                    return Err(format!("trailing `~` in RFC 6901 `$ref` segment `{seg}`"));
                }
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

/// Parse a local JSON Pointer URI fragment (`#` or `#/...`) per RFC 6901 Section 6.
/// External URIs (not starting with `#`), malformed percent-encoding, or invalid `~` escapes
/// fail closed with `Err`.
pub(crate) fn parse_local_json_pointer(ref_str: &str) -> Result<Vec<String>, String> {
    let Some(frag_raw) = ref_str.strip_prefix('#') else {
        return Err(format!(
            "unsupported external JSON Schema `$ref` `{ref_str}` (only local `#/...` pointers are allowed)"
        ));
    };
    if !grammar_nonzero_len_1153_ir(frag_raw.len() as u64) {
        return Ok(Vec::new());
    }
    let decoded = percent_decode_uri_fragment(frag_raw)?;
    let Some(rest) = decoded.strip_prefix('/') else {
        return Err(format!(
            "invalid local JSON Pointer `$ref` `{ref_str}` (fragment must be `#` or start with `#/`)"
        ));
    };
    rest.split('/').map(unescape_rfc6901_segment).collect()
}

/// Parse a strict RFC 6901 array index (`"0"` or `[1-9][0-9]*`). Rejects leading zeros (`"01"`),
/// `"-"` (append sentinel), signs, and non-digit tokens.
pub(crate) fn parse_rfc6901_array_index(seg: &str) -> Result<usize, String> {
    if seg == "0" {
        return Ok(0);
    }
    let bytes = seg.as_bytes();
    if !grammar_nonzero_len_1153_ir(bytes.len() as u64)
        || bytes[0] == b'0'
        || !bytes.iter().all(|b| b.is_ascii_digit())
    {
        return Err(format!("invalid RFC 6901 array index `{seg}` in `$ref`"));
    }
    seg.parse::<usize>()
        .map_err(|_| format!("array index `{seg}` overflows usize in `$ref`"))
}

/// Traverse a parsed JSON document using decoded RFC 6901 pointer segments across both objects
/// and arrays, failing closed on missing keys, out-of-bounds indices, or primitive nodes.
fn resolve_json_pointer<'a>(root: &'a JVal, segments: &[String]) -> Result<&'a JVal, String> {
    let mut cur = root;
    for seg in segments {
        match cur {
            JVal::Obj(kvs) => {
                cur = kvs
                    .iter()
                    .find(|(k, _)| k == seg)
                    .map(|(_, v)| v)
                    .ok_or_else(|| format!("unresolved JSON Schema `$ref` object key `{seg}`"))?;
            }
            JVal::Arr(elems) => {
                let idx = parse_rfc6901_array_index(seg)?;
                cur = elems.get(idx).ok_or_else(|| {
                    format!(
                        "JSON Schema `$ref` array index {idx} out of bounds (len {})",
                        elems.len()
                    )
                })?;
            }
            _ => {
                return Err(format!(
                    "cannot traverse JSON Schema `$ref` segment `{seg}` into primitive value"
                ));
            }
        }
    }
    Ok(cur)
}

impl JsonSchema {
    /// Parse a JSON Schema document into a deterministic `JsonSchema` AST.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let mut p = JsonParser::new(raw);
        let val = p.parse_value()?;
        Self::from_jval(&val)
    }

    fn from_jval(val: &JVal) -> Result<Self, String> {
        Self::from_jval_with_strict(val, false)
    }

    /// Compile a JSON Schema value with explicit OpenAI `strict` mode (`#629`).
    /// When `"additionalProperties"` is omitted: non-strict schemas default to open (`true`)
    /// to avoid infinite tool-call retries, while `strict: true` closes objects (`false`).
    fn from_jval_with_strict(val: &JVal, strict_mode: bool) -> Result<Self, String> {
        let mut active_refs = vec![Vec::new()];
        Self::from_jval_in_root(val, val, strict_mode, &mut active_refs, 0)
    }

    fn from_jval_in_root(
        val: &JVal,
        root: &JVal,
        strict_mode: bool,
        active_refs: &mut Vec<Vec<String>>,
        depth: usize,
    ) -> Result<Self, String> {
        if grammar_schema_depth_exceeded_1238_ir(depth as u64) {
            return Err(format!(
                "JSON Schema nesting exceeded max depth ({})",
                crate::generated_spec::GRAMMAR_MAX_JSON_SCHEMA_DEPTH_SSOT
            ));
        }
        // Issue #1337 (basalt#3897 self-audit): fail closed on unsupported JSON Schema
        // constraint keywords and non-empty `additionalProperties` sub-schema objects
        // instead of silently degrading to `String` or `AnyJsonObject` (HTTP 200).
        let first_unsupported: Option<&str> =
            crate::generated_spec::GRAMMAR_UNSUPPORTED_SCHEMA_CONSTRAINTS_1337_SSOT
                .iter()
                .copied()
                .find(|kw| val.get(kw).is_some());
        let non_empty_addl_props_obj = match val.get("additionalProperties") {
            Some(JVal::Obj(kvs)) => grammar_nonzero_len_1153_ir(kvs.len() as u64),
            _ => false,
        };
        if grammar_reject_unsupported_constraint_1337_ir(
            u64::from(first_unsupported.is_some()),
            non_empty_addl_props_obj,
        ) {
            let detail = first_unsupported.unwrap_or("additionalProperties (sub-schema object)");
            return Err(format!("unsupported JSON Schema constraint `{detail}`"));
        }
        if let Some(ref_val) = val.get("$ref") {
            let ref_str = ref_val
                .as_str()
                .ok_or_else(|| "JSON Schema `$ref` must be a string".to_string())?;
            if grammar_reached_limit_1153_ir(
                depth as u64,
                crate::generated_spec::GRAMMAR_MAX_JSON_SCHEMA_REF_DEPTH_SSOT as u64,
            ) {
                return Err(format!(
                    "JSON Schema `$ref` resolution exceeded max depth ({MAX_JSON_SCHEMA_REF_DEPTH}) at `{ref_str}`"
                ));
            }
            let segments = parse_local_json_pointer(ref_str)?;
            if active_refs.iter().any(|seen| seen == &segments) {
                return Err(format!("cyclic JSON Schema `$ref` detected at `{ref_str}`"));
            }
            let target = resolve_json_pointer(root, &segments)?;
            active_refs.push(segments);
            let base_res =
                Self::from_jval_in_root(target, root, strict_mode, active_refs, depth + 1);
            active_refs.pop();
            let base_schema = base_res?;
            // Issue `#1756` (JSON Schema Draft 2020-12, `TensorFold#13109`):
            // Preserve sibling constraint keywords alongside `$ref` by deterministically
            // conjoining `base_schema` with the compiled sibling schema.
            if let JVal::Obj(kvs) = val {
                let mut meta_keys = 0u64;
                let mut sibling_kvs = Vec::new();
                for (k, v) in kvs {
                    if k == "$ref" {
                        continue;
                    }
                    if matches!(
                        k.as_str(),
                        "title"
                            | "description"
                            | "default"
                            | "examples"
                            | "$comment"
                            | "$defs"
                            | "definitions"
                            | "$id"
                            | "$schema"
                            | "readOnly"
                            | "writeOnly"
                            | "deprecated"
                    ) {
                        meta_keys += 1;
                    } else {
                        sibling_kvs.push((k.clone(), v.clone()));
                    }
                }
                if json_schema_has_ref_siblings_1756_ir(kvs.len() as u64, 1, meta_keys) {
                    let sibling_val = JVal::Obj(sibling_kvs);
                    // Handle object-refinement siblings that only narrow `required` and/or
                    // `additionalProperties` without re-declaring `properties` (`#1756`).
                    let has_only_obj_refinements = sibling_val.get("properties").is_none()
                        && sibling_val.get("type").is_none()
                        && sibling_val.get("const").is_none()
                        && sibling_val.get("enum").is_none()
                        && sibling_val.get("anyOf").is_none()
                        && sibling_val.get("oneOf").is_none()
                        && (sibling_val.get("required").is_some()
                            || sibling_val.get("additionalProperties").is_some());
                    if has_only_obj_refinements {
                        if let JsonSchema::Object {
                            mut properties,
                            mut additional_properties,
                        } = base_schema
                        {
                            if let Some(JVal::Arr(req)) = sibling_val.get("required") {
                                for r in req {
                                    if let Some(rname) = r.as_str() {
                                        if let Some(p) =
                                            properties.iter_mut().find(|(k, _, _)| k == rname)
                                        {
                                            p.2 = true;
                                        }
                                    }
                                }
                            }
                            if let Some(JVal::Bool(sa)) = sibling_val.get("additionalProperties") {
                                additional_properties = grammar_schema_merge_addl_props_1755_ir(
                                    additional_properties,
                                    *sa,
                                );
                            }
                            return Ok(JsonSchema::Object {
                                properties,
                                additional_properties,
                            });
                        }
                    }
                    let sibling_schema = Self::from_jval_in_root(
                        &sibling_val,
                        root,
                        strict_mode,
                        active_refs,
                        depth + 1,
                    )?;
                    return conjoin_json_schemas_1756(base_schema, sibling_schema);
                }
            }
            return Ok(base_schema);
        }
        if let Some(c) = val.get("const") {
            return Ok(JsonSchema::Const(c.to_canonical_json()));
        }
        if let Some(JVal::Arr(variants)) = val.get("enum") {
            if !grammar_nonzero_len_1153_ir(variants.len() as u64) {
                return Err("JSON Schema `enum` must be non-empty".into());
            }
            let lits = variants.iter().map(JVal::to_canonical_json).collect();
            return Ok(JsonSchema::Enum(lits));
        }
        if let Some(union_val) = val.get("anyOf").or_else(|| val.get("oneOf")) {
            let JVal::Arr(branches_raw) = union_val else {
                return Err("JSON Schema `anyOf`/`oneOf` must be an array".into());
            };
            if !grammar_nonzero_len_1153_ir(branches_raw.len() as u64) {
                return Err("JSON Schema `anyOf`/`oneOf` must be non-empty".into());
            }
            let mut branches = Vec::with_capacity(branches_raw.len());
            for br in branches_raw {
                let compiled =
                    Self::from_jval_in_root(br, root, strict_mode, active_refs, depth + 1)?;
                match compiled {
                    JsonSchema::Union(inner) => {
                        for sub in inner {
                            if !branches.contains(&sub) {
                                branches.push(sub);
                            }
                        }
                    }
                    other => {
                        if !branches.contains(&other) {
                            branches.push(other);
                        }
                    }
                }
            }
            return Ok(if branches.len() == 1 {
                branches.pop().unwrap()
            } else {
                JsonSchema::Union(branches)
            });
        }
        if let Some(JVal::Arr(ty_arr)) = val.get("type") {
            if !grammar_nonzero_len_1153_ir(ty_arr.len() as u64) {
                return Err("JSON Schema `type` array must be non-empty".into());
            }
            let mut branches = Vec::with_capacity(ty_arr.len());
            for tv in ty_arr {
                let ty_name = tv.as_str().ok_or_else(|| {
                    "JSON Schema `type` array entries must be strings".to_string()
                })?;
                let compiled =
                    Self::from_typed_jval(ty_name, val, root, strict_mode, active_refs, depth + 1)?;
                if !branches.contains(&compiled) {
                    branches.push(compiled);
                }
            }
            return Ok(if branches.len() == 1 {
                branches.pop().unwrap()
            } else {
                JsonSchema::Union(branches)
            });
        }
        let ty = val.get("type").and_then(JVal::as_str).unwrap_or("object");
        Self::from_typed_jval(ty, val, root, strict_mode, active_refs, depth)
    }
}

fn json_literal_kind_1770(lit: &str) -> u64 {
    let t = lit.trim();
    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        1 // String
    } else if t == "true" || t == "false" {
        4 // Boolean
    } else if t == "null" {
        5 // Null
    } else if t.starts_with('{') && t.ends_with('}') {
        6 // Object
    } else if t.starts_with('[') && t.ends_with(']') {
        7 // Array
    } else if !t.is_empty()
        && (t.starts_with('-') || t.as_bytes()[0].is_ascii_digit())
        && !t.contains('.')
        && !t.contains('e')
        && !t.contains('E')
    {
        2 // Integer
    } else if !t.is_empty() && (t.starts_with('-') || t.as_bytes()[0].is_ascii_digit()) {
        3 // Number
    } else {
        0 // Unknown/Any
    }
}

fn json_schema_kind_1770(schema: &JsonSchema) -> u64 {
    match schema {
        JsonSchema::String => 1,
        JsonSchema::Integer => 2,
        JsonSchema::Number => 3,
        JsonSchema::Boolean => 4,
        JsonSchema::Null => 5,
        JsonSchema::Object { .. } | JsonSchema::AnyJsonObject => 6,
        JsonSchema::Array { .. } => 7,
        JsonSchema::Const(_) | JsonSchema::Enum(_) | JsonSchema::Union(_) => 0,
    }
}

/// Returns `true` iff canonical JSON literal `lit` satisfies `schema` (Issue `#1770`).
fn json_literal_satisfies_schema_1770(lit: &str, schema: &JsonSchema) -> bool {
    match schema {
        JsonSchema::Const(c) => json_schema_const_conjunction_ok_1770_ir(lit == c),
        JsonSchema::Enum(es) => es.iter().any(|e| e == lit),
        JsonSchema::Union(brs) => brs
            .iter()
            .any(|b| json_literal_satisfies_schema_1770(lit, b)),
        other => {
            let vk = json_literal_kind_1770(lit);
            let sk = json_schema_kind_1770(other);
            if !json_schema_const_matches_kind_1770_ir(vk, sk) {
                return false;
            }
            let st = GrammarState::from_json_schema(other.clone());
            st.advance_bytes(lit.as_bytes())
                .is_some_and(|next| next.is_accepting())
        }
    }
}

/// Deterministic JSON Schema Draft 2020-12 conjunction (`#1756`, `#1770`, `TensorFold#13109`) merging a
/// resolved `$ref` target schema (`base`) with sibling constraint keywords (`sibling`).
///
/// Governed by Lean 4 `json_schema_has_ref_siblings_1756_ir` and
/// `grammar_schema_merge_addl_props_1755_ir` (`Wave8AuditHardeningPerf1755_1757.lean`):
/// - For `Object ∩ Object`: preserves field order, merges overlapping property schemas
///   recursively, unions `required` flags (`base_req || sibling_req`), and conjoins
///   `additional_properties = base_addl && sibling_addl`.
/// - For `Enum ∩ Enum`: computes exact literal intersection (rejecting empty intersection).
/// - For `Union ∩ X` / `X ∩ Union`: distributes conjunction across compatible branches.
fn conjoin_json_schemas_1756(base: JsonSchema, sibling: JsonSchema) -> Result<JsonSchema, String> {
    if base == sibling {
        return Ok(base);
    }
    match (base, sibling) {
        (
            JsonSchema::Object {
                properties: mut bp,
                additional_properties: ba,
            },
            JsonSchema::Object {
                properties: sp,
                additional_properties: sa,
            },
        ) => {
            for (k, s_sch, s_req) in sp {
                if let Some(existing) = bp.iter_mut().find(|(ek, _, _)| ek == &k) {
                    let prev = std::mem::replace(&mut existing.1, JsonSchema::AnyJsonObject);
                    existing.1 = conjoin_json_schemas_1756(prev, s_sch)?;
                    existing.2 = existing.2 || s_req;
                } else {
                    bp.push((k, s_sch, s_req));
                }
            }
            Ok(JsonSchema::Object {
                properties: bp,
                additional_properties: grammar_schema_merge_addl_props_1755_ir(ba, sa),
            })
        }
        (JsonSchema::AnyJsonObject, obj @ JsonSchema::Object { .. })
        | (obj @ JsonSchema::Object { .. }, JsonSchema::AnyJsonObject) => Ok(obj),
        (JsonSchema::Array { items: bi }, JsonSchema::Array { items: si }) => {
            Ok(JsonSchema::Array {
                items: Box::new(conjoin_json_schemas_1756(*bi, *si)?),
            })
        }
        (JsonSchema::Enum(be), JsonSchema::Enum(se)) => {
            let inter: Vec<String> = be.into_iter().filter(|x| se.contains(x)).collect();
            if !grammar_nonzero_len_1153_ir(inter.len() as u64) {
                return Err("JSON Schema `$ref` + sibling `enum` intersection is empty".into());
            }
            Ok(JsonSchema::Enum(inter))
        }
        (JsonSchema::Const(c1), JsonSchema::Const(c2)) => {
            if json_schema_const_conjunction_ok_1770_ir(c1 == c2) {
                Ok(JsonSchema::Const(c1))
            } else {
                Err(
                    "JSON Schema `$ref` + sibling `const`/`const` conjunction is unsatisfiable"
                        .into(),
                )
            }
        }
        (JsonSchema::Const(c), JsonSchema::Enum(e))
        | (JsonSchema::Enum(e), JsonSchema::Const(c)) => {
            if e.contains(&c) {
                Ok(JsonSchema::Const(c))
            } else {
                Err(
                    "JSON Schema `$ref` + sibling `const`/`enum` conjunction is unsatisfiable"
                        .into(),
                )
            }
        }
        (JsonSchema::Const(c), other) | (other, JsonSchema::Const(c)) => {
            if json_literal_satisfies_schema_1770(&c, &other) {
                Ok(JsonSchema::Const(c))
            } else {
                Err("JSON Schema `$ref` + sibling `const` conjunction is unsatisfiable".into())
            }
        }
        (JsonSchema::Enum(e), other) | (other, JsonSchema::Enum(e)) => {
            let filtered: Vec<String> = e
                .into_iter()
                .filter(|x| json_literal_satisfies_schema_1770(x, &other))
                .collect();
            if !grammar_nonzero_len_1153_ir(filtered.len() as u64) {
                return Err(
                    "JSON Schema `$ref` + sibling `enum` conjunction is unsatisfiable".into(),
                );
            }
            Ok(JsonSchema::Enum(filtered))
        }
        (JsonSchema::Union(branches), other) | (other, JsonSchema::Union(branches)) => {
            let mut merged = Vec::new();
            for br in branches {
                if let Ok(m) = conjoin_json_schemas_1756(br, other.clone()) {
                    if !merged.contains(&m) {
                        merged.push(m);
                    }
                }
            }
            if !grammar_nonzero_len_1153_ir(merged.len() as u64) {
                return Err("JSON Schema `$ref` + sibling `Union` conjunction is empty".into());
            }
            Ok(if merged.len() == 1 {
                merged.pop().unwrap()
            } else {
                JsonSchema::Union(merged)
            })
        }
        (JsonSchema::Number, JsonSchema::Integer) | (JsonSchema::Integer, JsonSchema::Number) => {
            Ok(JsonSchema::Integer)
        }
        (a, b) => Err(format!(
            "incompatible JSON Schema `$ref` + sibling conjunction: {a:?} vs {b:?}"
        )),
    }
}

impl JsonSchema {
    fn from_typed_jval(
        ty: &str,
        val: &JVal,
        root: &JVal,
        strict_mode: bool,
        active_refs: &mut Vec<Vec<String>>,
        depth: usize,
    ) -> Result<Self, String> {
        match ty {
            "object" => {
                let mut required_names: Vec<String> = Vec::new();
                if let Some(JVal::Arr(req)) = val.get("required") {
                    for r in req {
                        if let Some(s) = r.as_str() {
                            required_names.push(s.to_string());
                        }
                    }
                }
                let mut props = Vec::new();
                if let Some(JVal::Obj(prop_kvs)) = val.get("properties") {
                    for (k, pv) in prop_kvs {
                        let is_req = required_names.iter().any(|r| r == k);
                        props.push((
                            k.clone(),
                            Self::from_jval_in_root(pv, root, strict_mode, active_refs, depth + 1)?,
                            is_req,
                        ));
                    }
                }
                let additional_properties = match val.get("additionalProperties") {
                    Some(JVal::Bool(b)) => *b,
                    Some(JVal::Obj(_)) => true,
                    _ => !strict_mode,
                };
                if !grammar_nonzero_len_1153_ir(props.len() as u64) {
                    Ok(JsonSchema::AnyJsonObject)
                } else {
                    Ok(JsonSchema::Object {
                        properties: props,
                        additional_properties,
                    })
                }
            }
            "array" => {
                let item_schema = match val.get("items") {
                    Some(iv) => {
                        Self::from_jval_in_root(iv, root, strict_mode, active_refs, depth + 1)?
                    }
                    None => JsonSchema::String,
                };
                Ok(JsonSchema::Array {
                    items: Box::new(item_schema),
                })
            }
            "string" => Ok(JsonSchema::String),
            "integer" => Ok(JsonSchema::Integer),
            "number" => Ok(JsonSchema::Number),
            "boolean" => Ok(JsonSchema::Boolean),
            "null" => Ok(JsonSchema::Null),
            other => Err(format!("unsupported JSON Schema type `{other}`")),
        }
    }
}

/// Parse OpenAI `response_format` from a chat completion request body.
pub fn parse_response_format_str(raw_field_json: &str) -> Result<ResponseFormat, String> {
    let mut p = JsonParser::new(raw_field_json);
    let val = p.parse_value()?;
    let ty = val
        .get("type")
        .and_then(JVal::as_str)
        .ok_or("missing `response_format.type`")?;
    match ty {
        "text" => Ok(ResponseFormat::Text),
        "json_object" => Ok(ResponseFormat::JsonObject),
        "json_schema" => {
            let js = val
                .get("json_schema")
                .ok_or("missing `response_format.json_schema`")?;
            let name = js
                .get("name")
                .and_then(JVal::as_str)
                .unwrap_or("response")
                .to_string();
            let strict_mode = matches!(js.get("strict"), Some(JVal::Bool(true)));
            let schema_val = js
                .get("schema")
                .ok_or("missing `response_format.json_schema.schema`")?;
            let schema = JsonSchema::from_jval_with_strict(schema_val, strict_mode)?;
            Ok(ResponseFormat::JsonSchema { name, schema })
        }
        other => Err(format!("unsupported `response_format.type`: `{other}`")),
    }
}

// ---------------------------------------------------------------------------
// 3. Deterministic Byte-Level Grammar Automaton (`GrammarState`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Frame {
    /// Emit exact bytes `bytes[pos..]` (enables 100% deterministic Jump-Forward!).
    Literal {
        bytes: Vec<u8>,
        pos: usize,
    },
    /// Emit one of several exact literals (supports `enum` and multi-tool common prefix Jump-Forward!).
    LiteralUnion {
        alts: Vec<Vec<u8>>,
        pos: usize,
    },
    /// Emit a JSON schema value.
    Schema(JsonSchema),
    /// Inside a JSON string `"..."` after the opening quote.
    StringBody {
        escaped: bool,
    },
    /// Integer grammar (RFC 8259 Section 6): optional `-`, then `0` or `[1-9][0-9]*`.
    IntStart,
    IntAfterMinus,
    IntZero,
    IntDigits,
    /// Number grammar (RFC 8259 Section 6): optional `-`, `0` or `[1-9][0-9]*`, optional `.digits`,
    /// optional `[eE][+-]?digits`.
    NumStart,
    NumAfterMinus,
    NumZero,
    NumDigits,
    NumFracFirst,
    NumFracDigits,
    NumExpStart,
    NumExpFirst,
    NumExpDigits,
    /// Ordered object properties emitter: emits required fields deterministically,
    /// and optionally skips/emits non-required fields.
    /// Issue `#1630`: immutable property table shared via `Arc` across derived states
    /// of the same request (value-based `PartialEq`/`Hash` preserved; 0 deep parent clones).
    ObjectFields {
        properties: Arc<Vec<(String, JsonSchema, bool)>>,
        idx: usize,
        emitted_any: bool,
        additional_properties: bool,
    },
    /// Array items emitter after `[`.
    ArrayNext {
        item: JsonSchema,
        emitted_any: bool,
    },
    /// Generic balanced JSON object `{...}` for `response_format: {"type": "json_object"}`.
    AnyJsonObj {
        depth: usize,
        in_str: bool,
        escaped: bool,
    },
    /// Deterministic active branch set for `JsonSchema::Union` (`anyOf`/`oneOf`/`type: [...]`, `#754`).
    /// Always occupies the sole stack slot of its enclosing `GrammarState` so each branch carries
    /// its full continuation cleanly across open-ended numeric frames (`IntDigits`/`NumDigits`).
    Union(Vec<GrammarState>),
}

/// Deterministic byte-level grammar state.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GrammarState {
    /// Execution stack: top of stack (`stack.last()`) is the active frame.
    stack: Vec<Frame>,
}

impl GrammarState {
    /// Build initial grammar state for a JSON Schema.
    pub fn from_json_schema(schema: JsonSchema) -> Self {
        let mut st = Self {
            stack: vec![Frame::Schema(schema)],
        };
        st.normalize();
        st
    }

    /// Build initial grammar state for a tool-call wrapper around a JSON Schema
    /// (e.g., prefix `"<tool_call>\n<function=get_weather>\n"`, suffix `"\n</tool_call>"`).
    pub fn from_wrapped_schema(prefix: &[u8], schema: JsonSchema, suffix: &[u8]) -> Self {
        let mut stack = Vec::new();
        if grammar_nonzero_len_1153_ir(suffix.len() as u64) {
            stack.push(Frame::Literal {
                bytes: suffix.to_vec(),
                pos: 0,
            });
        }
        stack.push(Frame::Schema(schema));
        if grammar_nonzero_len_1153_ir(prefix.len() as u64) {
            stack.push(Frame::Literal {
                bytes: prefix.to_vec(),
                pos: 0,
            });
        }
        let mut st = Self { stack };
        st.normalize();
        st
    }

    /// Build initial grammar state for an XML tool call whose parameters preserve their exact
    /// declared JSON schema types (`integer`, `number`, `boolean`, `array`, `object`, `string`)
    /// instead of squashing non-string values into quoted strings (Issue `#707` Track 2.3):
    /// ```text
    /// <tool_call>
    /// <function=tool_name>
    /// <parameter=k1>
    /// <typed JSON value matching schema_1>
    /// </parameter>
    /// </function>
    /// </tool_call>
    /// ```
    pub fn from_xml_tool_schema(tool_name: &str, properties: Vec<(String, JsonSchema)>) -> Self {
        let mut stack = Vec::with_capacity(properties.len() * 3 + 2);
        stack.push(Frame::Literal {
            bytes: b"</function>\n</tool_call>".to_vec(),
            pos: 0,
        });
        for (name, schema) in properties.into_iter().rev() {
            stack.push(Frame::Literal {
                bytes: b"\n</parameter>\n".to_vec(),
                pos: 0,
            });
            stack.push(Frame::Schema(schema));
            stack.push(Frame::Literal {
                bytes: format!("<parameter={name}>\n").into_bytes(),
                pos: 0,
            });
        }
        stack.push(Frame::Literal {
            bytes: format!("<tool_call>\n<function={tool_name}>\n").into_bytes(),
            pos: 0,
        });
        let mut st = Self { stack };
        st.normalize();
        st
    }

    /// Build initial grammar state for multiple tools sharing a common prefix
    /// (e.g., `tools = [("get_weather", schema1), ("get_time", schema2)]` with prefix `"{\"tool\": \""`).
    /// Common prefix across all tool names is automatically extracted by Jump-Forward!
    pub fn from_multi_tool_names(prefix: &[u8], tool_names: &[&str]) -> Self {
        let alts: Vec<Vec<u8>> = tool_names
            .iter()
            .map(|n| {
                let mut v = Vec::with_capacity(prefix.len() + n.len());
                v.extend_from_slice(prefix);
                v.extend_from_slice(n.as_bytes());
                v
            })
            .collect();
        let mut st = Self {
            stack: vec![Frame::LiteralUnion { alts, pos: 0 }],
        };
        st.normalize();
        st
    }

    /// True iff the grammar has reached a valid complete state (EOS allowed).
    #[inline]
    pub fn is_accepting(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::IntZero
            | Frame::IntDigits
            | Frame::NumZero
            | Frame::NumDigits
            | Frame::NumFracDigits
            | Frame::NumExpDigits] => true,
            [Frame::Union(branches)] => branches.iter().any(GrammarState::is_accepting),
            _ => false,
        }
    }

    fn push_flattened_branch(dst: &mut Vec<GrammarState>, gs: GrammarState) {
        if grammar_eq_u64_1153_ir(gs.stack.len() as u64, 1) {
            if let Some(Frame::Union(inner)) = gs.stack.first() {
                for sub in inner.iter().cloned() {
                    Self::push_flattened_branch(dst, sub);
                }
                return;
            }
        }
        if !dst.contains(&gs) {
            dst.push(gs);
        }
    }

    /// Expand `Frame::Schema(...)` deterministically so the top frame is ready for byte transitions.
    fn normalize(&mut self) {
        while let Some(top) = self.stack.last() {
            match top {
                Frame::Literal { bytes, pos } if *pos >= bytes.len() => {
                    self.stack.pop();
                }
                Frame::LiteralUnion { alts, pos } if alts.len() == 1 && *pos >= alts[0].len() => {
                    self.stack.pop();
                }
                Frame::Schema(_) => {
                    let Some(Frame::Schema(schema)) = self.stack.pop() else {
                        unreachable!()
                    };
                    match schema {
                        JsonSchema::Object {
                            properties,
                            additional_properties,
                        } => {
                            self.stack.push(Frame::ObjectFields {
                                properties: Arc::new(properties),
                                idx: 0,
                                emitted_any: false,
                                additional_properties,
                            });
                            self.stack.push(Frame::Literal {
                                bytes: b"{".to_vec(),
                                pos: 0,
                            });
                        }
                        JsonSchema::Array { items } => {
                            self.stack.push(Frame::ArrayNext {
                                item: *items,
                                emitted_any: false,
                            });
                            self.stack.push(Frame::Literal {
                                bytes: b"[".to_vec(),
                                pos: 0,
                            });
                        }
                        JsonSchema::String => {
                            self.stack.push(Frame::StringBody { escaped: false });
                            self.stack.push(Frame::Literal {
                                bytes: b"\"".to_vec(),
                                pos: 0,
                            });
                        }
                        JsonSchema::Integer => self.stack.push(Frame::IntStart),
                        JsonSchema::Number => self.stack.push(Frame::NumStart),
                        JsonSchema::Boolean => self.stack.push(Frame::LiteralUnion {
                            alts: vec![b"true".to_vec(), b"false".to_vec()],
                            pos: 0,
                        }),
                        JsonSchema::Null => self.stack.push(Frame::Literal {
                            bytes: b"null".to_vec(),
                            pos: 0,
                        }),
                        JsonSchema::Enum(lits) => self.stack.push(Frame::LiteralUnion {
                            alts: lits.into_iter().map(String::into_bytes).collect(),
                            pos: 0,
                        }),
                        JsonSchema::Const(lit) => self.stack.push(Frame::Literal {
                            bytes: lit.into_bytes(),
                            pos: 0,
                        }),
                        JsonSchema::AnyJsonObject => {
                            self.stack.push(Frame::AnyJsonObj {
                                depth: 1,
                                in_str: false,
                                escaped: false,
                            });
                            self.stack.push(Frame::Literal {
                                bytes: b"{".to_vec(),
                                pos: 0,
                            });
                        }
                        JsonSchema::Union(branches) => {
                            let tail = core::mem::take(&mut self.stack);
                            let mut branch_states = Vec::with_capacity(branches.len());
                            for br in branches {
                                let mut st = tail.clone();
                                st.push(Frame::Schema(br));
                                let mut gs = GrammarState { stack: st };
                                gs.normalize();
                                Self::push_flattened_branch(&mut branch_states, gs);
                            }
                            if grammar_eq_u64_1153_ir(branch_states.len() as u64, 1) {
                                *self = branch_states.pop().unwrap();
                            } else {
                                self.stack.push(Frame::Union(branch_states));
                            }
                            break;
                        }
                    }
                }
                Frame::ObjectFields {
                    properties,
                    idx,
                    emitted_any: _,
                    additional_properties,
                } => {
                    // If next property is required, immediately push its literal key + value schema!
                    if grammar_idx_in_bounds_1153_ir(*idx as u64, properties.len() as u64)
                        && properties[*idx].2
                    {
                        let Some(Frame::ObjectFields {
                            properties,
                            idx,
                            emitted_any,
                            additional_properties,
                        }) = self.stack.pop()
                        else {
                            unreachable!()
                        };
                        let (key, val_schema, _) = properties[idx].clone();
                        let mut key_lit = Vec::new();
                        if emitted_any {
                            key_lit.extend_from_slice(b", ");
                        }
                        key_lit.extend_from_slice(encode_json_string(&key).as_bytes());
                        key_lit.extend_from_slice(b": ");
                        self.stack.push(Frame::ObjectFields {
                            properties,
                            idx: idx + 1,
                            emitted_any: true,
                            additional_properties,
                        });
                        self.stack.push(Frame::Schema(val_schema));
                        self.stack.push(Frame::Literal {
                            bytes: key_lit,
                            pos: 0,
                        });
                    } else if grammar_reached_limit_1153_ir(*idx as u64, properties.len() as u64) {
                        let allow_extra = *additional_properties;
                        self.stack.pop();
                        if allow_extra {
                            self.stack.push(Frame::AnyJsonObj {
                                depth: 1,
                                in_str: false,
                                escaped: false,
                            });
                        } else {
                            self.stack.push(Frame::Literal {
                                bytes: b"}".to_vec(),
                                pos: 0,
                            });
                        }
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
    }

    /// Compute exact 256-bit allowed next-byte mask `[u64; 4]`.
    pub fn allowed_bytes(&self) -> [u64; 4] {
        self.allowed_bytes_with_opt_fields_1595(true)
    }

    /// True when the normalized top frame is an optional `Frame::ObjectFields` with
    /// `additional_properties == false` (`#1595` Arm B / Arm C eligibility).
    #[inline]
    pub fn is_opt_fields_direct_eligible_1595(&self) -> bool {
        match self.stack.last() {
            Some(Frame::ObjectFields {
                properties,
                idx,
                additional_properties,
                ..
            }) => grammar_opt_fields_direct_eligible_1595_ir(
                *idx as u64,
                properties.len() as u64,
                properties.get(*idx).is_none_or(|p| p.2),
                *additional_properties,
            ),
            _ => false,
        }
    }

    /// Issue `#1595`: Compute exact 256-bit allowed next-byte mask with toggleable Arm B
    /// direct `ObjectFields` first-byte calculation (avoids 256x stack clones per optional field).
    pub fn allowed_bytes_with_opt_fields_1595(&self, opt_fields_direct: bool) -> [u64; 4] {
        match self.stack.last() {
            None => return [0u64; 4],
            Some(Frame::Union(branches)) if self.stack.len() == 1 => {
                let mut mask = [0u64; 4];
                for br in branches {
                    let bm = br.allowed_bytes_with_opt_fields_1595(opt_fields_direct);
                    for i in 0..4 {
                        mask[i] |= bm[i];
                    }
                }
                return mask;
            }
            Some(Frame::ObjectFields {
                properties,
                idx,
                emitted_any,
                additional_properties,
            }) if opt_fields_direct
                && grammar_opt_fields_direct_eligible_1595_ir(
                    *idx as u64,
                    properties.len() as u64,
                    properties.get(*idx).is_none_or(|p| p.2),
                    *additional_properties,
                ) =>
            {
                let mut mask = [0u64; 4];
                let kb = grammar_opt_fields_key_first_byte_1595_ir(*emitted_any) as u8;
                mask[(kb >> 6) as usize] |= 1u64 << (kb & 63);
                let any_later_req = properties[*idx..].iter().any(|(_, _, r)| *r);
                if grammar_opt_fields_close_allowed_1595_ir(any_later_req) {
                    mask[(b'}' >> 6) as usize] |= 1u64 << (b'}' & 63);
                }
                return mask;
            }
            Some(Frame::Literal { bytes, pos }) => {
                let mut mask = [0u64; 4];
                if let Some(&b) = bytes.get(*pos) {
                    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
                return mask;
            }
            Some(Frame::LiteralUnion { alts, pos }) => {
                let mut mask = [0u64; 4];
                for a in alts {
                    if let Some(&b) = a.get(*pos) {
                        mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                    }
                }
                return mask;
            }
            Some(Frame::StringBody { escaped: false }) => {
                // Every byte >= 0x20 is allowed (`"` closes string, `\` escapes, others stay in body).
                return [0xFFFF_FFFF_0000_0000u64, u64::MAX, u64::MAX, u64::MAX];
            }
            Some(Frame::StringBody { escaped: true }) => {
                let mut mask = [0u64; 4];
                for &b in b"\"\\/bfnrt" {
                    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
                return mask;
            }
            Some(Frame::IntStart | Frame::NumStart) => {
                let mut mask = [0u64; 4];
                for &b in b"-0123456789" {
                    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
                return mask;
            }
            Some(
                Frame::IntAfterMinus
                | Frame::NumAfterMinus
                | Frame::NumFracFirst
                | Frame::NumExpFirst,
            ) => {
                let mut mask = [0u64; 4];
                for &b in b"0123456789" {
                    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
                return mask;
            }
            Some(Frame::NumExpStart) => {
                let mut mask = [0u64; 4];
                for &b in b"+-0123456789" {
                    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
                return mask;
            }
            _ => {}
        }
        let mut mask = [0u64; 4];
        for b in 0u8..=255u8 {
            if self.advance_byte(b).is_some() {
                mask[(b >> 6) as usize] |= 1u64 << (b & 63);
            }
        }
        mask
    }

    /// True when the active top frame is an unescaped JSON string body (`Frame::StringBody { escaped: false }`),
    /// where every token containing only bytes `>= 0x20` other than `"` and `\` is unconditionally valid
    /// and preserves the exact state (`#942` O(special_tokens) bitset fast path).
    #[inline]
    pub fn is_unescaped_string_body(&self) -> bool {
        matches!(
            self.stack.last(),
            Some(Frame::StringBody { escaped: false })
        )
    }

    /// True when the active top frame is an escaped JSON string body (`Frame::StringBody { escaped: true }`),
    /// where any of the 8 valid JSON escape bytes (`"`, `\`, `/`, `b`, `f`, `n`, `r`, `t`) transitions
    /// to `Frame::StringBody { escaped: false }` (`#986` 1-byte-stripped pre-classified mask fast path).
    #[inline]
    pub fn is_escaped_string_body(&self) -> bool {
        matches!(self.stack.last(), Some(Frame::StringBody { escaped: true }))
    }

    /// True when the state is a non-empty top-level `Frame::Union` whose normalized branches ALL
    /// sit in `Frame::StringBody { escaped: false }` (`#988` mask-only shared suffix fast path).
    #[inline]
    pub fn is_union_all_unescaped_string_body(&self) -> bool {
        matches!(
            self.stack.as_slice(),
            [Frame::Union(branches)]
                if !branches.is_empty()
                    && branches.iter().all(GrammarState::is_unescaped_string_body)
        )
    }

    /// If `self` is a normalized, non-accepting single-frame non-empty `Frame::Union(branches)`
    /// whose branches ALL have top frame `Frame::Literal { bytes, pos }` with **exactly 1
    /// remaining byte** equal to the SAME `b0`, returns `Some(b0)` (`#1002`).
    #[inline]
    pub fn union_shared_one_byte_literal(&self) -> Option<u8> {
        if self.is_accepting() {
            return None;
        }
        let [Frame::Union(branches)] = self.stack.as_slice() else {
            return None;
        };
        let first = branches.first()?;
        let b0 = match first.stack.last() {
            Some(Frame::Literal { bytes, pos }) if bytes.len() == *pos + 1 => bytes[*pos],
            _ => return None,
        };
        for br in &branches[1..] {
            match br.stack.last() {
                Some(Frame::Literal { bytes, pos })
                    if bytes.len() == *pos + 1 && bytes[*pos] == b0 => {}
                _ => return None,
            }
        }
        Some(b0)
    }

    /// If `self` is a normalized, non-accepting single-frame non-empty `Frame::Union(branches)`
    /// whose branches ALL have top frame `Frame::Literal { bytes, pos }` sharing a common prefix
    /// `prefix` of length `>= 2` (either identical remaining literals or a shared multi-byte
    /// prefix such as `", \""` / `" \""` before diverging keys), returns `Some((branches, prefix))`
    /// (`#1018`).
    #[inline]
    pub fn union_shared_multi_byte_literal(&self) -> Option<(&[GrammarState], &[u8])> {
        if self.is_accepting() {
            return None;
        }
        let [Frame::Union(branches)] = self.stack.as_slice() else {
            return None;
        };
        let first = branches.first()?;
        let mut prefix = match first.stack.last() {
            Some(Frame::Literal { bytes, pos }) if bytes.len() >= *pos + 2 => &bytes[*pos..],
            _ => return None,
        };
        for br in &branches[1..] {
            let rem = match br.stack.last() {
                Some(Frame::Literal { bytes, pos }) if bytes.len() >= *pos + 2 => &bytes[*pos..],
                _ => return None,
            };
            let max_l = prefix.len().min(rem.len());
            let mut l = 0usize;
            while grammar_idx_in_bounds_1153_ir(l as u64, max_l as u64) && prefix[l] == rem[l] {
                l += 1;
            }
            if grammar_idx_in_bounds_1153_ir(l as u64, 2) {
                return None;
            }
            prefix = &prefix[..l];
        }
        Some((branches.as_slice(), prefix))
    }

    /// If `self` is a normalized, non-accepting top-level `Frame::Union(branches)` containing
    /// **exactly one** unescaped `Frame::StringBody { escaped: false }` branch (`free_idx`) and
    /// **one or more** remaining branches whose active top frame is `Frame::Literal` or
    /// `Frame::LiteralUnion`, returns `Some((free_idx, branches))` (`#1033`).
    #[inline]
    pub fn union_mixed_unescaped_string_body_and_literals(
        &self,
    ) -> Option<(usize, &[GrammarState])> {
        if self.is_accepting() {
            return None;
        }
        let [Frame::Union(branches)] = self.stack.as_slice() else {
            return None;
        };
        if grammar_idx_in_bounds_1153_ir(branches.len() as u64, 2) {
            return None;
        }
        let mut free_idx: Option<usize> = None;
        for (i, br) in branches.iter().enumerate() {
            if br.is_unescaped_string_body() {
                if free_idx.is_some() {
                    return None;
                }
                free_idx = Some(i);
            } else if !matches!(
                br.stack.last(),
                Some(Frame::Literal { .. } | Frame::LiteralUnion { .. })
            ) {
                return None;
            }
        }
        Some((free_idx?, branches.as_slice()))
    }

    /// Returns the `#987` pre-classification mode (`0` = outside string, `1` = inside unescaped
    /// string, `2` = inside string immediately after `\`) when the active top frame is
    /// `Frame::AnyJsonObj { depth >= 1, .. }`.
    #[inline]
    pub fn any_json_obj_mode(&self) -> Option<usize> {
        match self.stack.last() {
            Some(Frame::AnyJsonObj {
                depth,
                in_str,
                escaped,
            }) if *depth >= 1 => Some(if !*in_str {
                0
            } else if !*escaped {
                1
            } else {
                2
            }),
            _ => None,
        }
    }

    /// Advance the grammar by a single byte `b`. Returns `None` if `b` violates the grammar.
    pub fn advance_byte(&self, b: u8) -> Option<Self> {
        let mut next = self.clone();
        let top = next.stack.pop()?;
        match top {
            Frame::Literal { bytes, pos } => {
                if bytes.get(pos).copied() != Some(b) {
                    return None;
                }
                if grammar_idx_in_bounds_1153_ir((pos + 1) as u64, bytes.len() as u64) {
                    next.stack.push(Frame::Literal {
                        bytes,
                        pos: pos + 1,
                    });
                }
            }
            Frame::LiteralUnion { alts, pos } => {
                let matching: Vec<Vec<u8>> = alts
                    .into_iter()
                    .filter(|a| a.get(pos).copied() == Some(b))
                    .collect();
                if !grammar_nonzero_len_1153_ir(matching.len() as u64) {
                    return None;
                }
                let exact_done = matching.iter().any(|a| a.len() == pos + 1);
                let longer: Vec<Vec<u8>> =
                    matching.into_iter().filter(|a| a.len() > pos + 1).collect();
                if grammar_nonzero_len_1153_ir(longer.len() as u64) {
                    next.stack.push(Frame::LiteralUnion {
                        alts: longer,
                        pos: pos + 1,
                    });
                } else if !exact_done {
                    return None;
                }
            }
            Frame::StringBody { escaped } => {
                if escaped {
                    if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        next.stack.push(Frame::StringBody { escaped: false });
                    } else {
                        return None;
                    }
                } else if grammar_eq_u64_1153_ir(b as u64, b'"' as u64) {
                    // Close string!
                } else if grammar_eq_u64_1153_ir(b as u64, b'\\' as u64) {
                    next.stack.push(Frame::StringBody { escaped: true });
                } else if grammar_byte_is_printable_1153_ir(b as u64) {
                    next.stack.push(Frame::StringBody { escaped: false });
                } else {
                    return None;
                }
            }
            Frame::IntStart
            | Frame::IntAfterMinus
            | Frame::IntZero
            | Frame::IntDigits
            | Frame::NumStart
            | Frame::NumAfterMinus
            | Frame::NumZero
            | Frame::NumDigits
            | Frame::NumFracFirst
            | Frame::NumFracDigits
            | Frame::NumExpStart
            | Frame::NumExpFirst
            | Frame::NumExpDigits => {
                let st_id: u64 = match top {
                    Frame::IntStart => 0,
                    Frame::IntAfterMinus => 1,
                    Frame::IntZero => 2,
                    Frame::IntDigits => 3,
                    Frame::NumStart => 4,
                    Frame::NumAfterMinus => 5,
                    Frame::NumZero => 6,
                    Frame::NumDigits => 7,
                    Frame::NumFracFirst => 8,
                    Frame::NumFracDigits => 9,
                    Frame::NumExpStart => 10,
                    Frame::NumExpFirst => 11,
                    Frame::NumExpDigits => 12,
                    _ => unreachable!(),
                };
                match crate::generated_low_ir::rfc8259_num_step_1426_ir(st_id, b as u64) {
                    0 => next.stack.push(Frame::IntStart),
                    1 => next.stack.push(Frame::IntAfterMinus),
                    2 => next.stack.push(Frame::IntZero),
                    3 => next.stack.push(Frame::IntDigits),
                    4 => next.stack.push(Frame::NumStart),
                    5 => next.stack.push(Frame::NumAfterMinus),
                    6 => next.stack.push(Frame::NumZero),
                    7 => next.stack.push(Frame::NumDigits),
                    8 => next.stack.push(Frame::NumFracFirst),
                    9 => next.stack.push(Frame::NumFracDigits),
                    10 => next.stack.push(Frame::NumExpStart),
                    11 => next.stack.push(Frame::NumExpFirst),
                    12 => next.stack.push(Frame::NumExpDigits),
                    crate::generated_spec::RFC8259_DELEGATE_PARENT_1426_SSOT => {
                        next.normalize();
                        return next.advance_byte(b);
                    }
                    _ => return None,
                }
            }
            Frame::ObjectFields {
                properties,
                idx,
                emitted_any,
                additional_properties,
            } => {
                // Optional property at `idx`: either close `}` (or open additional properties when
                // allowed and none of `idx..` are required) or emit this optional property!
                let any_later_required = properties[idx..].iter().any(|(_, _, r)| *r);
                if grammar_eq_u64_1153_ir(b as u64, b'}' as u64) && !any_later_required {
                    // Object closed!
                } else if additional_properties && b == b',' && !any_later_required {
                    next.stack.push(Frame::AnyJsonObj {
                        depth: 1,
                        in_str: false,
                        escaped: false,
                    });
                } else {
                    let (key, val_schema, _) = properties[idx].clone();
                    let mut key_lit = Vec::new();
                    if emitted_any {
                        key_lit.extend_from_slice(b", ");
                    }
                    key_lit.extend_from_slice(encode_json_string(&key).as_bytes());
                    key_lit.extend_from_slice(b": ");
                    if key_lit.first().copied() != Some(b) {
                        return None;
                    }
                    next.stack.push(Frame::ObjectFields {
                        properties,
                        idx: idx + 1,
                        emitted_any: true,
                        additional_properties,
                    });
                    next.stack.push(Frame::Schema(val_schema));
                    if grammar_exceeds_limit_1153_ir(key_lit.len() as u64, 1) {
                        next.stack.push(Frame::Literal {
                            bytes: key_lit,
                            pos: 1,
                        });
                    }
                }
            }
            Frame::ArrayNext { item, emitted_any } => {
                if grammar_eq_u64_1153_ir(b as u64, b']' as u64) {
                    // Array closed!
                } else if !emitted_any {
                    next.stack.push(Frame::ArrayNext {
                        item: item.clone(),
                        emitted_any: true,
                    });
                    next.stack.push(Frame::Schema(item));
                    next.normalize();
                    return next.advance_byte(b);
                } else if grammar_eq_u64_1153_ir(b as u64, b',' as u64) {
                    next.stack.push(Frame::ArrayNext {
                        item: item.clone(),
                        emitted_any: true,
                    });
                    next.stack.push(Frame::Schema(item));
                    next.stack.push(Frame::Literal {
                        bytes: b" ".to_vec(),
                        pos: 0,
                    });
                } else {
                    return None;
                }
            }
            Frame::AnyJsonObj {
                mut depth,
                mut in_str,
                mut escaped,
            } => {
                if in_str {
                    if escaped {
                        escaped = false;
                    } else if grammar_eq_u64_1153_ir(b as u64, b'\\' as u64) {
                        escaped = true;
                    } else if grammar_eq_u64_1153_ir(b as u64, b'"' as u64) {
                        in_str = false;
                    } else if !grammar_byte_is_printable_1153_ir(b as u64) {
                        return None;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' => depth += 1,
                        b'}' => {
                            depth -= 1;
                            if !grammar_nonzero_len_1153_ir(depth as u64) {
                                next.normalize();
                                return Some(next);
                            }
                        }
                        _ => {}
                    }
                }
                next.stack.push(Frame::AnyJsonObj {
                    depth,
                    in_str,
                    escaped,
                });
            }
            Frame::Union(branches) => {
                let mut next_branches = Vec::with_capacity(branches.len());
                for br in branches {
                    if let Some(nxt) = br.advance_byte(b) {
                        Self::push_flattened_branch(&mut next_branches, nxt);
                    }
                }
                if !grammar_nonzero_len_1153_ir(next_branches.len() as u64) {
                    return None;
                }
                if grammar_eq_u64_1153_ir(next_branches.len() as u64, 1) {
                    return Some(next_branches.pop().unwrap());
                }
                return Some(Self {
                    stack: vec![Frame::Union(next_branches)],
                });
            }
            Frame::Schema(_) => unreachable!("normalized before advance_byte"),
        }
        next.normalize();
        Some(next)
    }

    /// Advance by a slice of bytes, returning `None` if any byte is disallowed.
    pub fn advance_bytes(&self, bytes: &[u8]) -> Option<Self> {
        let mut cur = self.clone();
        for &b in bytes {
            cur = cur.advance_byte(b)?;
        }
        Some(cur)
    }

    /// Zero-allocation fast-path predicate equivalent to `self.advance_bytes(bytes).is_some()` (`#952`).
    /// Eliminates deep `GrammarState` (`Vec<Frame>`) clones on the 99.9%+ rejected tokens in
    /// high-fanout first-byte buckets (such as `' '` with ~95K BPE tokens during `Frame::Literal`).
    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        if !grammar_nonzero_len_1153_ir(bytes.len() as u64) {
            return true;
        }
        match self.stack.last() {
            Some(Frame::Literal { bytes: lit, pos }) => {
                let rem = &lit[*pos..];
                if grammar_idx_in_bounds_1153_ir(bytes.len() as u64, rem.len() as u64) {
                    return rem.starts_with(bytes);
                }
                if !bytes.starts_with(rem) {
                    return false;
                }
                if grammar_eq_u64_1153_ir(bytes.len() as u64, rem.len() as u64) {
                    return true;
                }
                let mut next = self.clone();
                next.stack.pop();
                next.normalize();
                next.can_accept_bytes(&bytes[rem.len()..])
            }
            Some(Frame::StringBody { escaped: false }) => {
                let mut idx = 0usize;
                while grammar_idx_in_bounds_1153_ir(idx as u64, bytes.len() as u64) {
                    let b = bytes[idx];
                    if grammar_eq_u64_1153_ir(b as u64, b'"' as u64) || b == b'\\' {
                        return self.advance_bytes(&bytes[idx..]).is_some();
                    }
                    if !grammar_byte_is_printable_1153_ir(b as u64) {
                        return false;
                    }
                    idx += 1;
                }
                true
            }
            Some(Frame::IntZero) => {
                let mut next = self.clone();
                next.stack.pop();
                next.normalize();
                next.can_accept_bytes(bytes)
            }
            Some(Frame::IntDigits | Frame::NumExpDigits) => {
                let mut idx = 0usize;
                while grammar_idx_in_bounds_1153_ir(idx as u64, bytes.len() as u64)
                    && bytes[idx].is_ascii_digit()
                {
                    idx += 1;
                }
                if grammar_eq_u64_1153_ir(idx as u64, bytes.len() as u64) {
                    return true;
                }
                let mut next = self.clone();
                next.stack.pop();
                next.normalize();
                next.can_accept_bytes(&bytes[idx..])
            }
            Some(Frame::NumDigits | Frame::NumFracDigits) => {
                let mut idx = 0usize;
                while grammar_idx_in_bounds_1153_ir(idx as u64, bytes.len() as u64)
                    && bytes[idx].is_ascii_digit()
                {
                    idx += 1;
                }
                if grammar_eq_u64_1153_ir(idx as u64, bytes.len() as u64) {
                    return true;
                }
                self.advance_bytes(&bytes[idx..]).is_some()
            }
            Some(Frame::LiteralUnion { alts, pos }) => {
                let matching_any = alts.iter().any(|a| {
                    let rem = &a[*pos..];
                    if grammar_within_limit_1153_ir(bytes.len() as u64, rem.len() as u64) {
                        rem.starts_with(bytes)
                    } else {
                        bytes.starts_with(rem)
                    }
                });
                if !matching_any {
                    return false;
                }
                self.advance_bytes(bytes).is_some()
            }
            _ => self.advance_bytes(bytes).is_some(),
        }
    }

    /// Extract the maximal deterministic forced byte prefix (`Jump-Forward`!):
    /// follows consecutive states where **exactly one** byte is allowed and the state
    /// is not yet accepting.
    pub fn forced_prefix_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cur = self.clone();
        for _ in 0..256 {
            if cur.is_accepting() {
                break;
            }
            let mask = cur.allowed_bytes();
            let count: u32 = mask.iter().map(|w| w.count_ones()).sum();
            if !grammar_eq_u64_1153_ir(count as u64, 1) {
                break;
            }
            let mut forced_b = 0u8;
            for (wi, &w) in mask.iter().enumerate() {
                if grammar_nonzero_len_1153_ir(w) {
                    forced_b = ((wi << 6) + w.trailing_zeros() as usize) as u8;
                    break;
                }
            }
            let Some(nxt) = cur.advance_byte(forced_b) else {
                break;
            };
            out.push(forced_b);
            cur = nxt;
        }
        out
    }

    fn state_hash(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }
}

// ---------------------------------------------------------------------------
// 4. Compiled Token-Level Grammar Engine (`CompiledGrammar` + LRU Bitset Cache)
// ---------------------------------------------------------------------------

/// Second-byte CSR sub-index for a high-fanout first-byte bucket (`#957`, clean-room adaptation
/// inspired by `Basalt PR #2528` / `XGrammar` / `DOMINO`).
/// Splits tokens starting with `b0` into:
/// - `len1_tids`: tokens of exact length 1 (`[b0]`), unconditionally accepted when `Frame::Literal`
///   has 1 remaining byte `b0`, preserving duplicate IDs.
/// - `offsets[257]` + `tids`: tokens of length `>= 2` grouped contiguously by `bytes[1]`, so
///   building `AllowBitset` scans ONLY second bytes permitted by the hoisted post-literal state `S'`.
#[derive(Debug, Clone)]
pub struct SecondByteBucket {
    pub len1_tids: Vec<u32>,
    pub offsets: [u32; 257],
    pub tids: Vec<u32>,
}

impl SecondByteBucket {
    fn build(bucket: &[u32], vocab_bytes: &[Vec<u8>]) -> Self {
        let mut len1_tids = Vec::new();
        let mut counts = [0u32; 256];
        let mut total_ge2 = 0usize;
        for &tid in bucket {
            let bytes = &vocab_bytes[tid as usize];
            if grammar_eq_u64_1153_ir(bytes.len() as u64, 1) {
                len1_tids.push(tid);
            } else if grammar_reached_limit_1153_ir(bytes.len() as u64, 2) {
                counts[bytes[1] as usize] += 1;
                total_ge2 += 1;
            }
        }
        let mut offsets = [0u32; 257];
        for b1 in 0..256 {
            offsets[b1 + 1] = offsets[b1] + counts[b1];
        }
        let mut cursor = offsets;
        let mut tids = vec![0u32; total_ge2];
        for &tid in bucket {
            let bytes = &vocab_bytes[tid as usize];
            if grammar_reached_limit_1153_ir(bytes.len() as u64, 2) {
                let b1 = bytes[1] as usize;
                let pos = cursor[b1] as usize;
                tids[pos] = tid;
                cursor[b1] += 1;
            }
        }
        Self {
            len1_tids,
            offsets,
            tids,
        }
    }

    #[inline]
    pub fn slice_for_second_byte(&self, b1: u8) -> &[u32] {
        let start = self.offsets[b1 as usize] as usize;
        let end = self.offsets[b1 as usize + 1] as usize;
        &self.tids[start..end]
    }

    pub fn approx_heap_bytes(&self) -> usize {
        self.len1_tids.len() * 4 + self.tids.len() * 4 + std::mem::size_of::<[u32; 257]>()
    }
}

/// Minimum first-byte bucket size to build a `SecondByteBucket` CSR sub-index (`#957`).
/// Always includes `b' '` (`0x20`) when non-empty; caps total shared host index well under `1 MiB`.
const SECOND_BYTE_INDEX_MIN_BUCKET: usize =
    crate::generated_spec::GRAMMAR_SECOND_BYTE_INDEX_MIN_BUCKET_SSOT;

/// Static vocabulary classification of a token with `b0 >= 0x20` starting from
/// `Frame::StringBody { escaped: false }` (`#968`, matching `GrammarBitset.lean::classifyStringBodyToken968`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StringBodyTokenClass968 {
    InvalidPreClose,
    StayInString,
    CloseAt(usize),
}

#[inline]
fn classify_string_body_token_968(bytes: &[u8]) -> StringBodyTokenClass968 {
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if esc {
            if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                esc = false;
            } else {
                return StringBodyTokenClass968::InvalidPreClose;
            }
        } else if grammar_eq_u64_1153_ir(b as u64, b'"' as u64) {
            return StringBodyTokenClass968::CloseAt(i + 1);
        } else if grammar_eq_u64_1153_ir(b as u64, b'\\' as u64) {
            esc = true;
        } else if !grammar_byte_is_printable_1153_ir(b as u64) {
            return StringBodyTokenClass968::InvalidPreClose;
        }
    }
    StringBodyTokenClass968::StayInString
}

/// Group of vocabulary token IDs that all close an unescaped `Frame::StringBody` and share the
/// exact same non-empty post-quote raw byte suffix `&vocab_bytes[rep_tid][suf_start..]` (`#968`).
#[derive(Debug, Clone)]
pub struct StringBodyCloseGroup {
    pub rep_tid: u32,
    pub suf_start: u32,
    pub tids: Vec<u32>,
}

/// Relative brace-depth classification of a non-empty token starting in `Frame::AnyJsonObj` (`#987`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnyJsonObjTokenClass987 {
    /// Hits an invalid unescaped control byte (`< 0x20`) inside a string before relative depth
    /// ever drops below `0` — rejected for every starting `depth >= 1`.
    Invalid,
    /// Never drops below relative depth `0` (or hits `-1` strictly on the final byte) with zero
    /// invalid control bytes — unconditionally valid for every starting `depth >= 1` and every parent.
    AlwaysAllowed,
    /// Drops to relative depth `-1` strictly before the final byte: remaining bytes may depend on
    /// starting `depth` or the parent frame, so this token is re-evaluated at mask-build time.
    NeedsRecheck,
}

#[inline]
fn classify_any_json_obj_token_987(
    bytes: &[u8],
    mut in_str: bool,
    mut escaped: bool,
) -> AnyJsonObjTokenClass987 {
    let mut rel_depth: usize = 0;
    let len = bytes.len();
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if grammar_eq_u64_1153_ir(b as u64, b'\\' as u64) {
                escaped = true;
            } else if grammar_eq_u64_1153_ir(b as u64, b'"' as u64) {
                in_str = false;
            } else if !grammar_byte_is_printable_1153_ir(b as u64) {
                return AnyJsonObjTokenClass987::Invalid;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => rel_depth += 1,
                b'}' => {
                    if !grammar_nonzero_len_1153_ir(rel_depth as u64) {
                        return if grammar_eq_u64_1153_ir((i + 1) as u64, len as u64) {
                            AnyJsonObjTokenClass987::AlwaysAllowed
                        } else {
                            AnyJsonObjTokenClass987::NeedsRecheck
                        };
                    }
                    rel_depth -= 1;
                }
                _ => {}
            }
        }
    }
    AnyJsonObjTokenClass987::AlwaysAllowed
}

/// Shared read-only vocabulary byte table + first-byte bucket index (`#942`, `#957`, `#968`).
/// Constructed once per server/tokenizer (`Arc`-shared) so per-request `CompiledGrammar`
/// instantiation avoids re-indexing 248K vocabulary tokens on every guided request.
/// Precomputes:
/// - `string_body_safe_mask` + `string_body_special_tids` (`#942`, untouched safe semantics)
/// - `string_body_stay_mask` + `string_body_close_tids` (`#968` Arm B)
/// - `string_body_always_mask` + `string_body_close_groups` (`#968` Arm C: ~10 KiB for 248K vocab)
/// - `second_byte_index` (`#957`)
#[derive(Debug, Clone)]
pub struct SharedGrammarVocab {
    pub vocab_bytes: Arc<Vec<Vec<u8>>>,
    pub first_byte_buckets: Arc<Vec<Vec<u32>>>,
    pub string_body_safe_mask: Arc<AllowBitset>,
    pub string_body_special_tids: Arc<Vec<u32>>,
    pub string_body_stay_mask: Arc<AllowBitset>,
    pub string_body_close_tids: Arc<Vec<u32>>,
    pub string_body_always_mask: Arc<AllowBitset>,
    pub string_body_close_groups: Arc<Vec<Vec<StringBodyCloseGroup>>>,
    /// Pre-classified unconditional allow mask for `Frame::StringBody { escaped: true }` (`#986`):
    /// non-empty tokens starting with one of the 8 valid JSON escape bytes whose tail either stays
    /// in string or closes right at token end.
    pub string_body_escaped_always_mask: Arc<AllowBitset>,
    /// Non-empty post-quote suffix groups for `Frame::StringBody { escaped: true }` (`#986`),
    /// bucketed by `suf[0]` with `suf_start = pos + 1` (accounting for the stripped leading escape byte).
    pub string_body_escaped_close_groups: Arc<Vec<Vec<StringBodyCloseGroup>>>,
    /// Pre-classified unconditional allow masks for `Frame::AnyJsonObj { depth >= 1 }` (`#987`),
    /// indexed by start mode: `0` = outside string, `1` = inside unescaped string, `2` = escaped.
    pub any_json_obj_always_masks: Arc<[AllowBitset; 3]>,
    /// Token IDs that drop to relative brace depth `-1` strictly before their last byte (`#987`)
    /// and must be re-evaluated against the actual `(depth, parent)` on cache miss.
    pub any_json_obj_recheck_tids: Arc<[Vec<u32>; 3]>,
    pub second_byte_index: Arc<Vec<Option<SecondByteBucket>>>,
}

impl SharedGrammarVocab {
    /// Constructs `SharedGrammarVocab` while blanking out every special/control/EOS token ID
    /// via Lean 4 `LowRustIR` `grammar_token_admissible_1718_ir` (`Issue #1718`, clean-room
    /// inspired by `kindlingai/tessera` PR `#5218`, MIT License).
    pub fn from_vocab_with_special_mask<'a>(
        vocab_len: usize,
        is_special: impl Fn(u32) -> bool,
        is_eos: impl Fn(u32) -> bool,
        decode_bytes: impl Fn(u32) -> &'a [u8],
    ) -> Self {
        let mut vocab_bytes = Vec::with_capacity(vocab_len);
        for id in 0..vocab_len {
            let tid = id as u32;
            let raw = decode_bytes(tid);
            if grammar_token_admissible_1718_ir(is_special(tid), is_eos(tid), raw.len() as u64) {
                vocab_bytes.push(raw.to_vec());
            } else {
                vocab_bytes.push(Vec::new());
            }
        }
        Self::from_vocab_bytes(vocab_bytes)
    }

    pub fn from_vocab_bytes(vocab_bytes: Vec<Vec<u8>>) -> Self {
        let mut first_byte_buckets = vec![Vec::new(); 256];
        let mut string_body_safe_mask = AllowBitset::new_empty(vocab_bytes.len());
        let mut string_body_special_tids = Vec::new();
        let mut string_body_stay_mask = AllowBitset::new_empty(vocab_bytes.len());
        let mut string_body_close_tids = Vec::new();
        let mut string_body_always_mask = AllowBitset::new_empty(vocab_bytes.len());
        let mut suffix_map: HashMap<Vec<u8>, (u32, u32, Vec<u32>)> = HashMap::new();
        let mut string_body_escaped_always_mask = AllowBitset::new_empty(vocab_bytes.len());
        let mut escaped_suffix_map: HashMap<Vec<u8>, (u32, u32, Vec<u32>)> = HashMap::new();
        let mut any_json_obj_always_masks = [
            AllowBitset::new_empty(vocab_bytes.len()),
            AllowBitset::new_empty(vocab_bytes.len()),
            AllowBitset::new_empty(vocab_bytes.len()),
        ];
        let mut any_json_obj_recheck_tids: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (tid, bytes) in vocab_bytes.iter().enumerate() {
            if let Some(&b0) = bytes.first() {
                first_byte_buckets[b0 as usize].push(tid as u32);
                for (mode_idx, (in_str, escaped)) in [(false, false), (true, false), (true, true)]
                    .into_iter()
                    .enumerate()
                {
                    match classify_any_json_obj_token_987(bytes, in_str, escaped) {
                        AnyJsonObjTokenClass987::Invalid => {}
                        AnyJsonObjTokenClass987::AlwaysAllowed => {
                            any_json_obj_always_masks[mode_idx].allow(tid);
                        }
                        AnyJsonObjTokenClass987::NeedsRecheck => {
                            any_json_obj_recheck_tids[mode_idx].push(tid as u32);
                        }
                    }
                }
                if grammar_byte_is_json_escape_1717_ir(b0 as u64) {
                    let tail = &bytes[1..];
                    if !grammar_nonzero_len_1153_ir(tail.len() as u64) {
                        string_body_escaped_always_mask.allow(tid);
                    } else {
                        match classify_string_body_token_968(tail) {
                            StringBodyTokenClass968::InvalidPreClose => {}
                            StringBodyTokenClass968::StayInString => {
                                string_body_escaped_always_mask.allow(tid);
                            }
                            StringBodyTokenClass968::CloseAt(pos) => {
                                let suf = &tail[pos..];
                                if !grammar_nonzero_len_1153_ir(suf.len() as u64) {
                                    string_body_escaped_always_mask.allow(tid);
                                } else {
                                    let entry =
                                        escaped_suffix_map.entry(suf.to_vec()).or_insert_with(
                                            || (tid as u32, (pos + 1) as u32, Vec::new()),
                                        );
                                    entry.2.push(tid as u32);
                                }
                            }
                        }
                    }
                }
                if grammar_byte_is_printable_1153_ir(b0 as u64) {
                    if bytes
                        .iter()
                        .all(|&b| grammar_byte_is_unescaped_string_safe_1717_ir(b as u64))
                    {
                        string_body_safe_mask.allow(tid);
                        string_body_stay_mask.allow(tid);
                        string_body_always_mask.allow(tid);
                    } else {
                        string_body_special_tids.push(tid as u32);
                        match classify_string_body_token_968(bytes) {
                            StringBodyTokenClass968::InvalidPreClose => {}
                            StringBodyTokenClass968::StayInString => {
                                string_body_stay_mask.allow(tid);
                                string_body_always_mask.allow(tid);
                            }
                            StringBodyTokenClass968::CloseAt(pos) => {
                                string_body_close_tids.push(tid as u32);
                                let suf = &bytes[pos..];
                                if !grammar_nonzero_len_1153_ir(suf.len() as u64) {
                                    string_body_always_mask.allow(tid);
                                } else {
                                    let entry = suffix_map
                                        .entry(suf.to_vec())
                                        .or_insert_with(|| (tid as u32, pos as u32, Vec::new()));
                                    entry.2.push(tid as u32);
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut string_body_close_groups: Vec<Vec<StringBodyCloseGroup>> = vec![Vec::new(); 256];
        for (suf, (rep_tid, suf_start, tids)) in suffix_map {
            let b0 = suf[0] as usize;
            string_body_close_groups[b0].push(StringBodyCloseGroup {
                rep_tid,
                suf_start,
                tids,
            });
        }
        for bucket in &mut string_body_close_groups {
            bucket.sort_by_key(|g| g.rep_tid);
        }
        let mut string_body_escaped_close_groups: Vec<Vec<StringBodyCloseGroup>> =
            vec![Vec::new(); 256];
        for (suf, (rep_tid, suf_start, tids)) in escaped_suffix_map {
            let b0 = suf[0] as usize;
            string_body_escaped_close_groups[b0].push(StringBodyCloseGroup {
                rep_tid,
                suf_start,
                tids,
            });
        }
        for bucket in &mut string_body_escaped_close_groups {
            bucket.sort_by_key(|g| g.rep_tid);
        }
        let mut second_byte_index: Vec<Option<SecondByteBucket>> = vec![None; 256];
        for (b0, bucket) in first_byte_buckets.iter().enumerate() {
            if !bucket.is_empty()
                && (b0 == b' ' as usize || bucket.len() >= SECOND_BYTE_INDEX_MIN_BUCKET)
            {
                second_byte_index[b0] = Some(SecondByteBucket::build(bucket, &vocab_bytes));
            }
        }
        Self {
            vocab_bytes: Arc::new(vocab_bytes),
            first_byte_buckets: Arc::new(first_byte_buckets),
            string_body_safe_mask: Arc::new(string_body_safe_mask),
            string_body_special_tids: Arc::new(string_body_special_tids),
            string_body_stay_mask: Arc::new(string_body_stay_mask),
            string_body_close_tids: Arc::new(string_body_close_tids),
            string_body_always_mask: Arc::new(string_body_always_mask),
            string_body_close_groups: Arc::new(string_body_close_groups),
            string_body_escaped_always_mask: Arc::new(string_body_escaped_always_mask),
            string_body_escaped_close_groups: Arc::new(string_body_escaped_close_groups),
            any_json_obj_always_masks: Arc::new(any_json_obj_always_masks),
            any_json_obj_recheck_tids: Arc::new(any_json_obj_recheck_tids),
            second_byte_index: Arc::new(second_byte_index),
        }
    }

    /// Total host heap bytes used by the `Arc`-shared `#987` `AnyJsonObj` 3-mode index.
    pub fn any_json_obj_index_bytes(&self) -> usize {
        let mask_bytes: usize = self
            .any_json_obj_always_masks
            .iter()
            .map(AllowBitset::byte_len)
            .sum();
        let recheck_bytes: usize = self
            .any_json_obj_recheck_tids
            .iter()
            .map(|v| v.len() * std::mem::size_of::<u32>())
            .sum();
        mask_bytes + recheck_bytes
    }

    /// Count of recheck token IDs per start mode `[out_of_str, in_str, in_str_escaped]` (`#987`).
    pub fn any_json_obj_recheck_counts(&self) -> [usize; 3] {
        [
            self.any_json_obj_recheck_tids[0].len(),
            self.any_json_obj_recheck_tids[1].len(),
            self.any_json_obj_recheck_tids[2].len(),
        ]
    }

    /// Total host heap bytes used by the `Arc`-shared `#986` `StringBody { escaped: true }` index.
    pub fn string_body_escaped_index_bytes(&self) -> usize {
        let group_bytes: usize = self
            .string_body_escaped_close_groups
            .iter()
            .map(|b| {
                b.len() * std::mem::size_of::<StringBodyCloseGroup>()
                    + b.iter().map(|g| g.tids.len() * 4).sum::<usize>()
            })
            .sum();
        self.string_body_escaped_always_mask.byte_len() + group_bytes
    }

    /// Count of distinct non-empty post-quote suffix groups for `escaped=true` (`#986`).
    pub fn string_body_escaped_close_group_count(&self) -> usize {
        self.string_body_escaped_close_groups
            .iter()
            .map(Vec::len)
            .sum()
    }

    /// Total host heap bytes used by the `Arc`-shared second-byte CSR index (`#957`).
    pub fn second_byte_index_bytes(&self) -> usize {
        self.second_byte_index
            .iter()
            .filter_map(Option::as_ref)
            .map(SecondByteBucket::approx_heap_bytes)
            .sum()
    }

    /// Total host heap bytes used by the `Arc`-shared `#968` `StringBody` post-quote suffix index
    /// (excluding pre-existing `string_body_safe_mask` / `string_body_special_tids`).
    pub fn string_body_close_index_bytes(&self) -> usize {
        let group_bytes: usize = self
            .string_body_close_groups
            .iter()
            .map(|b| {
                b.len() * std::mem::size_of::<StringBodyCloseGroup>()
                    + b.iter().map(|g| g.tids.len() * 4).sum::<usize>()
            })
            .sum();
        self.string_body_always_mask.byte_len() + group_bytes
    }

    /// Count of distinct non-empty post-quote suffix groups (`#968`).
    pub fn string_body_close_group_count(&self) -> usize {
        self.string_body_close_groups.iter().map(Vec::len).sum()
    }
}

/// Plan returned by `CompiledGrammar::walk_forced_spec_drafts` (`#942`, `tessera#3325`).
/// `tokens` and `is_forced` always have equal length `<= max_window`; every token is guaranteed
/// grammar-valid (`GrammarBitset.lean::walk_forced_drafts_all_valid_942`), and `is_forced[i]`
/// marks deterministically forced continuation tokens that MUST be excluded from `spec_accepted`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ForcedDraftPlan {
    pub tokens: Vec<u32>,
    pub is_forced: Vec<bool>,
}

impl ForcedDraftPlan {
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Count accepted non-forced draft tokens (`is_forced[i] == false`) in `0..accepted_total`,
    /// strictly excluding forced-span tokens from `CurveK` / `DraftPolicy` (`#942`).
    #[inline]
    pub fn count_non_forced_accepted(&self, accepted_total: usize) -> usize {
        self.is_forced
            .iter()
            .take(accepted_total.min(self.is_forced.len()))
            .filter(|&&forced| !forced)
            .count()
    }

    /// Count total non-forced drafted tokens in this plan.
    #[inline]
    pub fn count_non_forced_drafted(&self) -> usize {
        self.is_forced.iter().filter(|&&forced| !forced).count()
    }
}

/// Token-level grammar engine with:
/// - Packed `uint32_t` `AllowBitset` LRU cache (`~31 KB`/state for 248K vocab)
/// - Forced Continuation (`Jump-Forward`) token extraction
/// - Multi-span cursor-aligned speculative draft planning (`walk_forced_spec_drafts`, `#942`)
/// - Speculative draft pruning (`DFlash 2` / `MTP` / `Suffix`)
/// - Control-token ID transitions (`#447` empty-byte control tokens)
pub struct CompiledGrammar {
    state: GrammarState,
    vocab_bytes: Arc<Vec<Vec<u8>>>,
    /// First-byte bucket index (`first_byte -> Vec<token_id>`) for O(allowed_tokens) bitset build.
    first_byte_buckets: Arc<Vec<Vec<u32>>>,
    /// Precomputed safe-token bitset for `Frame::StringBody { escaped: false }` (`#942`).
    string_body_safe_mask: Arc<AllowBitset>,
    /// Tokens with `b0 >= 0x20` containing `"`, `\`, or `< 0x20` requiring transition check (`#942`).
    string_body_special_tids: Arc<Vec<u32>>,
    /// Pre-classified `StayInString` mask (`#968` Arm B).
    string_body_stay_mask: Arc<AllowBitset>,
    /// Tokens reaching an unescaped closing `"` (`#968` Arm B).
    string_body_close_tids: Arc<Vec<u32>>,
    /// Pre-classified unconditional allow mask (`safe ∪ stay ∪ empty_close`, `#968` Arm C).
    string_body_always_mask: Arc<AllowBitset>,
    /// Non-empty post-quote suffix groups bucketed by `suf[0]` (`#968` Arm C).
    string_body_close_groups: Arc<Vec<Vec<StringBodyCloseGroup>>>,
    /// `#968` evaluation mode: `0` = legacy Arm A, `1` = pre-classified Arm B, `2` = default Arm C.
    string_body_mode_968: u8,
    /// Pre-classified unconditional allow mask for `Frame::StringBody { escaped: true }` (`#986`).
    string_body_escaped_always_mask: Arc<AllowBitset>,
    /// Non-empty post-quote suffix groups for `Frame::StringBody { escaped: true }` (`#986`).
    string_body_escaped_close_groups: Arc<Vec<Vec<StringBodyCloseGroup>>>,
    /// `#986` toggle for ABBA ablation (`true` = 1-byte-stripped fast path, `false` = legacy scan).
    string_body_escaped_enabled_986: bool,
    /// `#988` `Union` all-`StringBody` mode: `0` = legacy Arm A, `1` = per-branch OR Arm B,
    /// `2` = default shared single-evaluation Arm C (`0 B` extra memory).
    union_string_body_mode_988: u8,
    /// `#1002` `Union` shared 1-byte `Literal` mode: `0` = legacy Arm A, `1` = per-branch `#957`
    /// OR Arm B, `2` = default shared single-`advance_byte` Arm C (`0 B` extra memory).
    union_one_byte_literal_mode_1002: u8,
    /// `#1018` `Union` shared multi-byte `Literal` (`|R| >= 2`) mode: `0` = legacy Arm A,
    /// `1` = direct prefix comparison only Arm B, `2` = default direct prefix + existing
    /// `SecondByteBucket` index Arm C (`0 B` extra memory).
    union_multi_byte_literal_mode_1018: u8,
    /// `#1033` `Union` mixed 1 unescaped `StringBody` + 1+ `Literal`/`LiteralUnion` complement
    /// re-evaluation toggle (`true` = default complement fast path, `false` = legacy general scan).
    union_mixed_string_body_enabled_1033: bool,
    /// `#1574` multi-value JSON `LiteralUnion` (`M >= 8`, non-empty, prefix-free) mask mode:
    /// `0` = legacy Arm A, `1` = binary search only Arm B, `2` = binary search + existing
    /// `SecondByteBucket` index Arm C (`+0 B` resident RAM).
    literal_union_bsearch_mode_1574: u8,
    /// `#1574` independent toggle for `unique_allowed_token_in_state` (`0` = legacy, `1` = B, `2` = C).
    literal_union_unique_mode_1574: u8,
    /// `#1671` single-candidate, 1-remaining-byte `LiteralUnion` parent-hoist mode:
    /// `0` = legacy Arm A, `1` = `allow_bitset` hoist Arm B, `2` = `allow_bitset` + `unique` Arm C.
    literal_union_1byte_mode_1671: u8,
    /// `#1584` direct 13-state RFC 8259 numeric mask toggle (`true` = Arm B direct stepping with
    /// normalized Empty/Literal parent hoisted once per mask; `false` = legacy Arm A).
    num_direct_mask_enabled_1584: bool,
    /// `#1584` independent Arm C toggle for `unique_allowed_token_in_state` early stop on 2nd ID.
    num_direct_unique_enabled_1584: bool,
    /// `#1595` Arm B toggle: direct first-byte calculation for optional `ObjectFields`
    /// (`additional_properties == false`), eliminating 256x stack clones in `allowed_bytes()`.
    opt_fields_arm_b_enabled_1595: bool,
    /// `#1595` Arm C toggle: single `advance_byte(b0)` per first-byte bucket shared by
    /// `allow_bitset_for_state` and `unique_allowed_token_in_state` for optional `ObjectFields`.
    opt_fields_arm_c_enabled_1595: bool,
    /// Pre-classified 3-mode allow masks for `Frame::AnyJsonObj { depth >= 1 }` (`#987`).
    any_json_obj_always_masks: Arc<[AllowBitset; 3]>,
    /// Per-mode exception token IDs requiring `(depth, parent)` re-evaluation (`#987`).
    any_json_obj_recheck_tids: Arc<[Vec<u32>; 3]>,
    /// `#987` toggle for ABBA ablation (`true` = 3-mode relative-depth fast path, `false` = legacy).
    any_json_obj_fast_enabled_987: bool,
    /// Second-byte CSR sub-index for high-fanout first-byte buckets (`#957`, `Arc`-shared).
    second_byte_index: Arc<Vec<Option<SecondByteBucket>>>,
    eos_token_ids: Vec<u32>,
    /// Control token IDs (such as `<|content_invoke_tool_json|>`) that transition from
    /// an initial pre-grammar state into the structured JSON state even with empty byte strings.
    control_token_transitions: Vec<(u32, GrammarState)>,
    /// Waiting for an explicit control-token opener before entering `state` (optional `#447` mode).
    awaiting_control_opener: bool,
    /// LRU cache: `state_hash -> (stamp, AllowBitset)`.
    cache: HashMap<u64, (u64, AllowBitset)>,
    cache_cap: usize,
    clock: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl CompiledGrammar {
    /// Compile a grammar over `vocab_bytes` (`n_vocab` entries) with EOS token IDs and LRU capacity.
    pub fn new(
        initial_state: GrammarState,
        vocab_bytes: Vec<Vec<u8>>,
        eos_token_ids: Vec<u32>,
        cache_cap: usize,
    ) -> Self {
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab_bytes);
        Self::with_shared_vocab(initial_state, &shared, eos_token_ids, cache_cap)
    }

    /// Compile a grammar reusing an `Arc`-shared `SharedGrammarVocab` (`O(1)` startup, `#942`).
    pub fn with_shared_vocab(
        initial_state: GrammarState,
        vocab: &SharedGrammarVocab,
        eos_token_ids: Vec<u32>,
        cache_cap: usize,
    ) -> Self {
        Self {
            state: initial_state,
            vocab_bytes: Arc::clone(&vocab.vocab_bytes),
            first_byte_buckets: Arc::clone(&vocab.first_byte_buckets),
            string_body_safe_mask: Arc::clone(&vocab.string_body_safe_mask),
            string_body_special_tids: Arc::clone(&vocab.string_body_special_tids),
            string_body_stay_mask: Arc::clone(&vocab.string_body_stay_mask),
            string_body_close_tids: Arc::clone(&vocab.string_body_close_tids),
            string_body_always_mask: Arc::clone(&vocab.string_body_always_mask),
            string_body_close_groups: Arc::clone(&vocab.string_body_close_groups),
            string_body_mode_968: 2,
            string_body_escaped_always_mask: Arc::clone(&vocab.string_body_escaped_always_mask),
            string_body_escaped_close_groups: Arc::clone(&vocab.string_body_escaped_close_groups),
            string_body_escaped_enabled_986: true,
            union_string_body_mode_988: 2,
            union_one_byte_literal_mode_1002: 2,
            union_multi_byte_literal_mode_1018: 2,
            union_mixed_string_body_enabled_1033: true,
            literal_union_bsearch_mode_1574: 2,
            literal_union_unique_mode_1574: 2,
            literal_union_1byte_mode_1671: 2,
            num_direct_mask_enabled_1584: true,
            num_direct_unique_enabled_1584: true,
            opt_fields_arm_b_enabled_1595: true,
            opt_fields_arm_c_enabled_1595: true,
            any_json_obj_always_masks: Arc::clone(&vocab.any_json_obj_always_masks),
            any_json_obj_recheck_tids: Arc::clone(&vocab.any_json_obj_recheck_tids),
            any_json_obj_fast_enabled_987: true,
            second_byte_index: Arc::clone(&vocab.second_byte_index),
            eos_token_ids,
            control_token_transitions: Vec::new(),
            awaiting_control_opener: false,
            cache: HashMap::new(),
            cache_cap: cache_cap.max(1),
            clock: 0,
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Compile an OpenAI `ResponseFormat` (`JsonObject` / `JsonSchema`) into a `CompiledGrammar`
    /// reusing `SharedGrammarVocab`. Returns `None` for `ResponseFormat::Text`.
    pub fn from_response_format_shared(
        rf: &ResponseFormat,
        vocab: &SharedGrammarVocab,
        eos_token_ids: Vec<u32>,
        cache_cap: usize,
    ) -> Option<Self> {
        let state = match rf {
            ResponseFormat::Text => return None,
            ResponseFormat::JsonObject => GrammarState::from_json_schema(JsonSchema::AnyJsonObject),
            ResponseFormat::JsonSchema { schema, .. } => {
                GrammarState::from_json_schema(schema.clone())
            }
        };
        Some(Self::with_shared_vocab(
            state,
            vocab,
            eos_token_ids,
            cache_cap,
        ))
    }

    /// Lightweight state-only clone sharing the vocabulary index (for non-mutating lookahead).
    pub fn clone_state_snapshot(&self) -> Self {
        Self {
            state: self.state.clone(),
            vocab_bytes: Arc::clone(&self.vocab_bytes),
            first_byte_buckets: Arc::clone(&self.first_byte_buckets),
            string_body_safe_mask: Arc::clone(&self.string_body_safe_mask),
            string_body_special_tids: Arc::clone(&self.string_body_special_tids),
            string_body_stay_mask: Arc::clone(&self.string_body_stay_mask),
            string_body_close_tids: Arc::clone(&self.string_body_close_tids),
            string_body_always_mask: Arc::clone(&self.string_body_always_mask),
            string_body_close_groups: Arc::clone(&self.string_body_close_groups),
            string_body_mode_968: self.string_body_mode_968,
            string_body_escaped_always_mask: Arc::clone(&self.string_body_escaped_always_mask),
            string_body_escaped_close_groups: Arc::clone(&self.string_body_escaped_close_groups),
            string_body_escaped_enabled_986: self.string_body_escaped_enabled_986,
            union_string_body_mode_988: self.union_string_body_mode_988,
            union_one_byte_literal_mode_1002: self.union_one_byte_literal_mode_1002,
            union_multi_byte_literal_mode_1018: self.union_multi_byte_literal_mode_1018,
            union_mixed_string_body_enabled_1033: self.union_mixed_string_body_enabled_1033,
            literal_union_bsearch_mode_1574: self.literal_union_bsearch_mode_1574,
            literal_union_unique_mode_1574: self.literal_union_unique_mode_1574,
            literal_union_1byte_mode_1671: self.literal_union_1byte_mode_1671,
            num_direct_mask_enabled_1584: self.num_direct_mask_enabled_1584,
            num_direct_unique_enabled_1584: self.num_direct_unique_enabled_1584,
            opt_fields_arm_b_enabled_1595: self.opt_fields_arm_b_enabled_1595,
            opt_fields_arm_c_enabled_1595: self.opt_fields_arm_c_enabled_1595,
            any_json_obj_always_masks: Arc::clone(&self.any_json_obj_always_masks),
            any_json_obj_recheck_tids: Arc::clone(&self.any_json_obj_recheck_tids),
            any_json_obj_fast_enabled_987: self.any_json_obj_fast_enabled_987,
            second_byte_index: Arc::clone(&self.second_byte_index),
            eos_token_ids: self.eos_token_ids.clone(),
            control_token_transitions: self.control_token_transitions.clone(),
            awaiting_control_opener: self.awaiting_control_opener,
            cache: HashMap::new(),
            cache_cap: self.cache_cap,
            clock: 0,
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Register an empty-byte control token opener (e.g. `<|content_invoke_tool_json|>`, `#447`)
    /// that must fire first and transition into `target_state`.
    pub fn with_control_opener(mut self, opener_token_id: u32, target_state: GrammarState) -> Self {
        self.control_token_transitions
            .push((opener_token_id, target_state));
        self.awaiting_control_opener = true;
        self
    }

    #[inline]
    pub fn state(&self) -> &GrammarState {
        &self.state
    }

    #[inline]
    pub fn is_awaiting_control_opener(&self) -> bool {
        self.awaiting_control_opener
    }

    #[inline]
    pub fn is_accepting(&self) -> bool {
        !self.awaiting_control_opener && self.state.is_accepting()
    }

    /// Select `#968` `StringBody` cache-miss mode for ABBA ablation (`0` = legacy Arm A,
    /// `1` = pre-classified Arm B, `2` = default post-quote suffix grouping Arm C).
    pub fn set_string_body_mode_968(&mut self, mode: u8) {
        self.string_body_mode_968 = mode.min(2);
    }

    /// Enable/disable `#986` `StringBody { escaped: true }` 1-byte-stripped fast path for ABBA ablation.
    pub fn set_string_body_escaped_986(&mut self, enabled: bool) {
        self.string_body_escaped_enabled_986 = enabled;
    }

    /// Select `#988` `Union` all-`StringBody` evaluation mode for ABBA ablation (`0` = legacy Arm A,
    /// `1` = per-branch mask OR Arm B, `2` = default shared single evaluation Arm C).
    pub fn set_union_string_body_mode_988(&mut self, mode: u8) {
        self.union_string_body_mode_988 = mode.min(2);
    }

    /// Select `#1002` `Union` shared 1-byte `Literal` evaluation mode for ABBA ablation (`0` = legacy
    /// Arm A, `1` = per-branch `#957` OR Arm B, `2` = default shared single-`advance_byte` Arm C).
    pub fn set_union_one_byte_literal_mode_1002(&mut self, mode: u8) {
        self.union_one_byte_literal_mode_1002 = mode.min(2);
    }

    /// Select `#1018` `Union` shared multi-byte `Literal` (`|R| >= 2`) evaluation mode for ABBA
    /// ablation (`0` = legacy Arm A, `1` = direct prefix only Arm B, `2` = default direct prefix
    /// + existing `SecondByteBucket` index Arm C).
    pub fn set_union_multi_byte_literal_mode_1018(&mut self, mode: u8) {
        self.union_multi_byte_literal_mode_1018 = mode.min(2);
    }

    /// Toggle `#1033` mixed `Union` (1 unescaped `StringBody` + `Literal`/`LiteralUnion`)
    /// complement-filtered mask fast path (`true` = fast path, `false` = legacy scan).
    pub fn set_union_mixed_string_body_enabled_1033(&mut self, enabled: bool) {
        self.union_mixed_string_body_enabled_1033 = enabled;
    }

    /// Issue `#1574`: Select multi-value `LiteralUnion` enum mask mode (`0` = legacy Arm A,
    /// `1` = binary search Arm B, `2` = binary search + existing 2nd-byte index Arm C).
    pub fn set_literal_union_bsearch_mode_1574(&mut self, mode: u8) {
        self.literal_union_bsearch_mode_1574 = mode.min(2);
    }

    /// Issue `#1574`: Independently select multi-value `LiteralUnion` uniqueness-check mode
    /// (`0` = legacy, `1` = Arm B, `2` = Arm C).
    pub fn set_literal_union_unique_mode_1574(&mut self, mode: u8) {
        self.literal_union_unique_mode_1574 = mode.min(2);
    }

    /// Issue `#1671`: Select 1-candidate, 1-remaining-byte `LiteralUnion` parent-hoist mode
    /// (`0` = legacy Arm A, `1` = `allow_bitset` hoist Arm B, `2` = `allow_bitset` + `unique` Arm C).
    pub fn set_literal_union_1byte_mode_1671(&mut self, mode: u8) {
        self.literal_union_1byte_mode_1671 = mode.min(2);
    }

    /// Issue `#1584`: Toggle direct 13-state numeric mask fast path (`true` = Arm B, `false` = Arm A).
    pub fn set_num_direct_mask_enabled_1584(&mut self, enabled: bool) {
        self.num_direct_mask_enabled_1584 = enabled;
    }

    /// Issue `#1584`: Independently toggle direct 13-state numeric uniqueness early-stop (`true` = Arm C).
    pub fn set_num_direct_unique_enabled_1584(&mut self, enabled: bool) {
        self.num_direct_unique_enabled_1584 = enabled;
    }

    /// Issue `#1595`: Toggle Arm B direct first-byte mask for optional `ObjectFields`.
    pub fn set_opt_fields_arm_b_enabled_1595(&mut self, enabled: bool) {
        self.opt_fields_arm_b_enabled_1595 = enabled;
    }

    /// Issue `#1595`: Toggle Arm C single-`advance_byte` bucket scan for optional `ObjectFields`.
    pub fn set_opt_fields_arm_c_enabled_1595(&mut self, enabled: bool) {
        self.opt_fields_arm_c_enabled_1595 = enabled;
    }

    /// Issue `#1595` Arm C: Shared visitor for eligible optional `Frame::ObjectFields` states.
    /// Computes `advance_byte(b0)` ONCE per allowed first byte (at most 2 buckets: `"` / `,` and
    /// optionally `}`), holding only a single `GrammarState` at a time. Checks 1-byte tokens
    /// immediately, rejects multi-byte tokens on empty root close, compares literal prefixes
    /// in-place, and falls back to exact `next_state.can_accept_bytes(rest)` for cross-key /
    /// nested-parent tokens.
    fn visit_opt_fields_direct_allowed_1595<F>(&self, state: &GrammarState, mut on_tid: F)
    where
        F: FnMut(u32) -> bool,
    {
        if state.is_accepting() {
            for &eos in &self.eos_token_ids {
                if !on_tid(eos) {
                    return;
                }
            }
        }
        let allowed_first =
            state.allowed_bytes_with_opt_fields_1595(self.opt_fields_arm_b_enabled_1595);
        for (wi, &word) in allowed_first.iter().enumerate() {
            let mut w = word;
            while grammar_nonzero_len_1153_ir(w) {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let b0 = (wi << 6) + bit;
                let Some(next_state) = state.advance_byte(b0 as u8) else {
                    continue;
                };
                let empty_after = next_state.stack.is_empty();
                let top_lit: Option<&[u8]> = match next_state.stack.last() {
                    Some(Frame::Literal { bytes, pos }) if *pos < bytes.len() => {
                        Some(&bytes[*pos..])
                    }
                    _ => None,
                };
                for &tid in &self.first_byte_buckets[b0] {
                    if self.eos_token_ids.contains(&tid) {
                        continue;
                    }
                    let bytes = &self.vocab_bytes[tid as usize];
                    let rest = &bytes[1..];
                    let ok = if rest.is_empty() {
                        true
                    } else if empty_after {
                        false
                    } else if let Some(lit_rem) = top_lit {
                        if rest.len() <= lit_rem.len() {
                            lit_rem.starts_with(rest)
                        } else {
                            rest.starts_with(lit_rem) && next_state.can_accept_bytes(rest)
                        }
                    } else {
                        next_state.can_accept_bytes(rest)
                    };
                    if ok && !on_tid(tid) {
                        return;
                    }
                }
            }
        }
    }

    #[inline]
    fn numeric_frame_state_id_1584(frame: &Frame) -> Option<u64> {
        match frame {
            Frame::IntStart => Some(0),
            Frame::IntAfterMinus => Some(1),
            Frame::IntZero => Some(2),
            Frame::IntDigits => Some(3),
            Frame::NumStart => Some(4),
            Frame::NumAfterMinus => Some(5),
            Frame::NumZero => Some(6),
            Frame::NumDigits => Some(7),
            Frame::NumFracFirst => Some(8),
            Frame::NumFracDigits => Some(9),
            Frame::NumExpStart => Some(10),
            Frame::NumExpFirst => Some(11),
            Frame::NumExpDigits => Some(12),
            _ => None,
        }
    }

    /// Exact local first-byte bitmask for each of the 13 RFC 8259 numeric DFA states, matching
    /// Lean 4 theorem `rfc8259_local_first_byte_exact_1584` (zero `advance_byte` cloning).
    #[inline]
    fn numeric_local_first_bytes_1584(st_id: u64) -> [u64; 4] {
        let mut mask = [0u64; 4];
        let set = |m: &mut [u64; 4], bytes: &[u8]| {
            for &b in bytes {
                m[(b >> 6) as usize] |= 1u64 << (b & 63);
            }
        };
        match st_id {
            0 | 4 => set(&mut mask, b"-0123456789"),
            1 | 3 | 5 | 8 | 11 | 12 => set(&mut mask, b"0123456789"),
            2 => {}
            6 => set(&mut mask, b".eE"),
            7 => set(&mut mask, b"0123456789.eE"),
            9 => set(&mut mask, b"0123456789eE"),
            10 => set(&mut mask, b"+-0123456789"),
            _ => {}
        }
        mask
    }

    /// Prepare normalized parent ONCE per mask/uniqueness evaluation (`#1584`).
    /// Returns `Some((st_id, parent_state_opt))` iff the top frame is one of the 13 numeric
    /// frames AND the normalized parent after popping it is either `Empty` (`None`) or a
    /// non-empty `Frame::Literal` (`Some(parent)`). All other parents return `None` (fallback).
    fn prepare_numeric_direct_1584(
        state: &GrammarState,
        enabled: bool,
        awaiting_ctrl: bool,
    ) -> Option<(u64, Option<GrammarState>)> {
        let st_id = state
            .stack
            .last()
            .and_then(Self::numeric_frame_state_id_1584)?;
        let mut parent = state.clone();
        parent.stack.pop();
        parent.normalize();
        let (parent_ok, parent_opt) = match parent.stack.last() {
            None => (true, None),
            Some(Frame::Literal { bytes, pos }) if *pos < bytes.len() => (true, Some(parent)),
            _ => (false, None),
        };
        if !grammar_num_direct_eligible_1584_ir(enabled, awaiting_ctrl, parent_ok, st_id) {
            return None;
        }
        Some((st_id, parent_opt))
    }

    /// Issue `#1584` (`GrammarNumericDirect1584.lean`): visit all allowed token IDs for a top-level
    /// numeric state (`0..=12`) with `Empty` or non-empty `Literal` normalized parent without
    /// cloning `Vec<Frame>` per candidate. Stops immediately when `on_tid` returns `false`.
    fn visit_numeric_direct_allowed_1584<F>(
        &self,
        state: &GrammarState,
        st_id: u64,
        parent_opt: Option<&GrammarState>,
        mut on_tid: F,
    ) where
        F: FnMut(u32) -> bool,
    {
        if state.is_accepting() {
            for &eos in &self.eos_token_ids {
                if !on_tid(eos) {
                    return;
                }
            }
        }
        let local_mask = Self::numeric_local_first_bytes_1584(st_id);
        let parent_lit: Option<(&GrammarState, &[u8])> = parent_opt.and_then(|p| {
            if let Some(Frame::Literal { bytes, pos }) = p.stack.last() {
                let rem = &bytes[*pos..];
                if !rem.is_empty() {
                    return Some((p, rem));
                }
            }
            None
        });
        let mut allowed_first = local_mask;
        let is_accepting_num = rfc8259_num_is_accepting_1426_ir(st_id);
        if is_accepting_num {
            if let Some((_, rem)) = parent_lit {
                let b0 = rem[0];
                allowed_first[(b0 >> 6) as usize] |= 1u64 << (b0 & 63);
            }
        }

        let accept_delegated = |tail: &[u8]| -> bool {
            match parent_lit {
                None => false,
                Some((p_state, rem)) => {
                    if tail[0] != rem[0] {
                        false
                    } else if tail.len() < rem.len() {
                        rem.starts_with(tail)
                    } else if tail.len() == rem.len() {
                        tail == rem
                    } else {
                        tail.starts_with(rem) && p_state.can_accept_bytes(tail)
                    }
                }
            }
        };

        for (wi, &word) in allowed_first.iter().enumerate() {
            let mut w = word;
            while grammar_nonzero_len_1153_ir(w) {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let b0 = (wi << 6) + bit;
                let is_local_b0 = ((local_mask[wi] >> bit) & 1) != 0;

                // Parent-only first byte (not in local numeric set): every candidate starting
                // with `b0` delegates immediately at `i = 0`, so reuse existing `second_byte_index`
                // (`+0 B` RAM) to skip non-matching second bytes in O(1).
                if !is_local_b0 {
                    if let Some((p_state, rem)) = parent_lit {
                        if let Some(sb) = &self.second_byte_index[b0] {
                            for &tid in &sb.len1_tids {
                                if !on_tid(tid) {
                                    return;
                                }
                            }
                            if rem.len() >= 2 {
                                for &tid in sb.slice_for_second_byte(rem[1]) {
                                    let bytes = &self.vocab_bytes[tid as usize];
                                    if accept_delegated(bytes) && !on_tid(tid) {
                                        return;
                                    }
                                }
                                continue;
                            } else {
                                // `rem.len() == 1`: any `bytes.len() >= 2` must match `p_after_lit`.
                                let mut p_after = p_state.clone();
                                p_after.stack.pop();
                                p_after.normalize();
                                let p_after_allowed = p_after.allowed_bytes();
                                for (pwi, &pword) in p_after_allowed.iter().enumerate() {
                                    let mut pw = pword;
                                    while grammar_nonzero_len_1153_ir(pw) {
                                        let pbit = pw.trailing_zeros() as usize;
                                        pw &= pw - 1;
                                        let b1 = ((pwi << 6) + pbit) as u8;
                                        for &tid in sb.slice_for_second_byte(b1) {
                                            let bytes = &self.vocab_bytes[tid as usize];
                                            if p_after.can_accept_bytes(&bytes[1..]) && !on_tid(tid)
                                            {
                                                return;
                                            }
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }

                for &tid in &self.first_byte_buckets[b0] {
                    if self.eos_token_ids.contains(&tid) {
                        continue;
                    }
                    let bytes = &self.vocab_bytes[tid as usize];
                    let mut cur_st = st_id;
                    let mut ok = true;
                    for (i, &b) in bytes.iter().enumerate() {
                        let nxt = rfc8259_num_step_1426_ir(cur_st, b as u64);
                        if grammar_num_step_is_local_1584_ir(nxt) {
                            cur_st = nxt;
                        } else if grammar_num_step_is_delegate_1584_ir(nxt) {
                            ok = accept_delegated(&bytes[i..]);
                            break;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok && !on_tid(tid) {
                        return;
                    }
                }
            }
        }
    }

    /// Issue `#1671` (`Step4GpuAndSpecOpt1671_1696.lean::lit_union_single_byte_split_equiv_1671`):
    /// When a non-accepting top-level `Frame::LiteralUnion` has `alts.len() == 1` and exactly `1`
    /// remaining byte `b0`, hoist post-`b0` parent normalization (`pop + normalize + allowed_bytes`)
    /// at most ONCE per enumeration instead of cloning next-field `Vec<String>` schemas per token.
    fn prepare_literal_union_1byte_hoist_1671(
        alts: &[Vec<u8>],
        pos: usize,
        mode: u8,
        min_mode: u8,
        awaiting_ctrl: bool,
        is_accepting: bool,
    ) -> Option<u8> {
        let rem_len = alts
            .first()
            .and_then(|a| a.len().checked_sub(pos))
            .unwrap_or(0);
        if !grammar_lit_union_1byte_hoist_eligible_1671_ir(
            mode as u64,
            min_mode as u64,
            awaiting_ctrl,
            is_accepting,
            alts.len() as u64,
            rem_len as u64,
        ) {
            return None;
        }
        Some(alts[0][pos])
    }

    fn visit_literal_union_1byte_hoist_allowed_1671(
        &self,
        state: &GrammarState,
        b0: u8,
        skip_eos: bool,
        mut on_allowed: impl FnMut(u32) -> bool,
    ) {
        let build_parent = || {
            let mut next_state = state.clone();
            next_state.stack.pop();
            next_state.normalize();
            let next_allowed =
                next_state.allowed_bytes_with_opt_fields_1595(self.opt_fields_arm_b_enabled_1595);
            (next_state, next_allowed)
        };
        let accept_parent_tail = |next_state: &GrammarState, tail: &[u8]| -> bool {
            if let Some(Frame::Literal {
                bytes: plit,
                pos: ppos,
            }) = next_state.stack.last()
            {
                let prem = &plit[*ppos..];
                if grammar_within_limit_1153_ir(tail.len() as u64, prem.len() as u64) {
                    return prem.starts_with(tail);
                }
                if !tail.starts_with(prem) {
                    return false;
                }
            }
            next_state.can_accept_bytes(tail)
        };

        if let Some(sb) = &self.second_byte_index[b0 as usize] {
            for &tid in &sb.len1_tids {
                if skip_eos && self.eos_token_ids.contains(&tid) {
                    continue;
                }
                if !on_allowed(tid) {
                    return;
                }
            }
            let (next_state, next_allowed) = build_parent();
            for (wi, &word) in next_allowed.iter().enumerate() {
                let mut w = word;
                while grammar_nonzero_len_1153_ir(w) {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let b1 = ((wi << 6) + bit) as u8;
                    for &tid in sb.slice_for_second_byte(b1) {
                        if skip_eos && self.eos_token_ids.contains(&tid) {
                            continue;
                        }
                        let tail = &self.vocab_bytes[tid as usize][1..];
                        if accept_parent_tail(&next_state, tail) && !on_allowed(tid) {
                            return;
                        }
                    }
                }
            }
            return;
        }

        let mut parent_cache: Option<(GrammarState, [u64; 4])> = None;
        for &tid in &self.first_byte_buckets[b0 as usize] {
            if skip_eos && self.eos_token_ids.contains(&tid) {
                continue;
            }
            let bytes = &self.vocab_bytes[tid as usize];
            if grammar_eq_u64_1153_ir(bytes.len() as u64, 1) {
                if !on_allowed(tid) {
                    return;
                }
            } else {
                let (next_state, next_allowed) = parent_cache.get_or_insert_with(build_parent);
                let tail = &bytes[1..];
                let b1 = tail[0];
                if ((next_allowed[(b1 >> 6) as usize] >> (b1 & 63)) & 1) != 0
                    && accept_parent_tail(next_state, tail)
                    && !on_allowed(tid)
                {
                    return;
                }
            }
        }
    }

    /// Issue `#1574`: Prepare sorted, deduplicated, non-empty, prefix-free `&alt[pos..]` tails
    /// for a non-accepting top-level `Frame::LiteralUnion` (`M >= 8`). Returns `None` (fail-closed
    /// fallback to legacy) on any empty tail, `< 8` unique tails, or proper-prefix conflict (`[1, 10]`).
    fn prepare_literal_union_sorted_tails_1574<'a>(
        alts: &'a [Vec<u8>],
        pos: usize,
        mode: u8,
        awaiting_ctrl: bool,
        is_accepting: bool,
    ) -> Option<Vec<&'a [u8]>> {
        if !grammar_lit_union_bsearch_eligible_1574_ir(
            mode as u64,
            awaiting_ctrl,
            is_accepting,
            alts.len() as u64,
        ) {
            return None;
        }
        let mut tails: Vec<&'a [u8]> = Vec::with_capacity(alts.len());
        for alt in alts {
            if pos >= alt.len() {
                return None;
            }
            tails.push(&alt[pos..]);
        }
        tails.sort_unstable();
        tails.dedup();
        if !grammar_lit_union_bsearch_eligible_1574_ir(
            mode as u64,
            awaiting_ctrl,
            is_accepting,
            tails.len() as u64,
        ) {
            return None;
        }
        // Adjacent-pair check certifies global prefix-freeness on a strictly sorted slice
        // (`GrammarLiteralUnionBsearch1574.lean::prefix_sandwiched_1574`).
        for pair in tails.windows(2) {
            if pair[1].starts_with(pair[0]) {
                return None;
            }
        }
        Some(tails)
    }

    /// Issue `#1574`: Enumerate every allowed token ID for a verified prefix-free sorted
    /// `LiteralUnion` tail slice using `O(log M)` binary search (Arm B) and optional existing
    /// `SecondByteBucket` index pruning (Arm C) with lazy single-pop parent state construction.
    fn visit_literal_union_bsearch_allowed_1574(
        &self,
        state: &GrammarState,
        tails: &[&[u8]],
        mode: u8,
        mut on_allowed: impl FnMut(u32) -> bool,
    ) {
        let mut parent_cache: Option<(GrammarState, [u64; 4])> = None;
        let check_token =
            |bytes: &[u8], group: &[&[u8]], parent_cache: &mut Option<(GrammarState, [u64; 4])>| {
                let idx = group.partition_point(|s| *s < bytes);
                if idx < group.len() && group[idx].starts_with(bytes) {
                    return true;
                }
                if idx > 0 && bytes.starts_with(group[idx - 1]) {
                    let rem = &bytes[group[idx - 1].len()..];
                    if rem.is_empty() {
                        return true;
                    }
                    let (p_state, p_allowed) = parent_cache.get_or_insert_with(|| {
                        let mut next = state.clone();
                        next.stack.pop();
                        next.normalize();
                        let allowed = next.allowed_bytes();
                        (next, allowed)
                    });
                    let b_next = rem[0];
                    return ((p_allowed[(b_next >> 6) as usize] >> (b_next & 63)) & 1) != 0
                        && p_state.can_accept_bytes(rem);
                }
                false
            };

        let mut g_start = 0usize;
        while g_start < tails.len() {
            let b0 = tails[g_start][0];
            let mut g_end = g_start + 1;
            let mut min_len = tails[g_start].len();
            while g_end < tails.len() && tails[g_end][0] == b0 {
                min_len = min_len.min(tails[g_end].len());
                g_end += 1;
            }
            let group = &tails[g_start..g_end];
            let sb_opt = self.second_byte_index[b0 as usize].as_ref();
            if grammar_lit_union_second_byte_eligible_1574_ir(
                mode as u64,
                min_len as u64,
                sb_opt.is_some(),
            ) {
                let sb = sb_opt.unwrap();
                for &tid in &sb.len1_tids {
                    if !on_allowed(tid) {
                        return;
                    }
                }
                let mut b1_mask = [0u64; 4];
                for s in group {
                    let b1 = s[1];
                    b1_mask[(b1 >> 6) as usize] |= 1u64 << (b1 & 63);
                }
                for (wi, &word) in b1_mask.iter().enumerate() {
                    let mut w = word;
                    while grammar_nonzero_len_1153_ir(w) {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let b1 = ((wi << 6) + bit) as u8;
                        for &tid in sb.slice_for_second_byte(b1) {
                            let bytes = &self.vocab_bytes[tid as usize];
                            if check_token(bytes, group, &mut parent_cache) && !on_allowed(tid) {
                                return;
                            }
                        }
                    }
                }
            } else {
                for &tid in &self.first_byte_buckets[b0 as usize] {
                    let bytes = &self.vocab_bytes[tid as usize];
                    if check_token(bytes, group, &mut parent_cache) && !on_allowed(tid) {
                        return;
                    }
                }
            }
            g_start = g_end;
        }
    }

    /// Shared `#1018` enumerator for a normalized, non-accepting `Frame::Union(branches)` whose
    /// branches ALL share the exact same remaining `Frame::Literal` slice `rem` (`rem.len() >= 2`).
    /// - Short (`|t| < |rem|`) and exact (`|t| == |rem|`) tokens compare directly against `rem`
    ///   with ZERO `GrammarState` clones.
    /// - Crossing (`|t| > |rem|`, `t.starts_with(rem)`) tokens lazily pop + normalize each branch
    ///   ONCE on the first crossing token and check consistent single-branch suffix acceptance.
    /// - When `use_second_byte_index` is true and `second_byte_index[rem[0]]` exists, scans ONLY
    ///   `sb.len1_tids` (unconditionally accepted) and `sb.slice_for_second_byte(rem[1])` (`0 B` extra RAM).
    /// - Calls `on_allowed(tid)` for every accepted token ID (preserving duplicates) and exits early
    ///   when `on_allowed` returns `false` (used by `hUnique`).
    fn visit_union_multi_byte_literal_allowed(
        &self,
        branches: &[GrammarState],
        rem: &[u8],
        use_second_byte_index: bool,
        mut on_allowed: impl FnMut(u32) -> bool,
    ) {
        debug_assert!(rem.len() >= 2);
        let b0 = rem[0];
        let b1 = rem[1];
        type PostUnionCache1018 = (Vec<GrammarState>, [u64; 4], Vec<[u64; 4]>);
        let mut post_cache: Option<PostUnionCache1018> = None;

        let check_crossing = |rest: &[u8], post_cache: &mut Option<PostUnionCache1018>| -> bool {
            let (post_branches, next_allowed, br_allowed) = post_cache.get_or_insert_with(|| {
                let mut pb = Vec::with_capacity(branches.len());
                for br in branches {
                    let mut br_next = br.clone();
                    match br_next.stack.last_mut() {
                        Some(Frame::Literal { bytes, pos }) => {
                            let new_pos = *pos + rem.len();
                            if grammar_idx_in_bounds_1153_ir(new_pos as u64, bytes.len() as u64) {
                                *pos = new_pos;
                            } else {
                                br_next.stack.pop();
                                br_next.normalize();
                            }
                        }
                        _ => unreachable!("guarded by union_shared_multi_byte_literal"),
                    }
                    GrammarState::push_flattened_branch(&mut pb, br_next);
                }
                let mut na = [0u64; 4];
                let mut ba = Vec::with_capacity(pb.len());
                for br in &pb {
                    let m = br.allowed_bytes();
                    for i in 0..4 {
                        na[i] |= m[i];
                    }
                    ba.push(m);
                }
                (pb, na, ba)
            });
            let b_next = rest[0];
            let wi = (b_next >> 6) as usize;
            let bit = (b_next & 63) as usize;
            if ((next_allowed[wi] >> bit) & 1) == 0 {
                return false;
            }
            post_branches.iter().zip(br_allowed.iter()).any(|(br, bm)| {
                ((bm[wi] >> bit) & 1) != 0 && Self::can_accept_post_union_bytes(br, rest)
            })
        };

        if use_second_byte_index {
            if let Some(sb) = &self.second_byte_index[b0 as usize] {
                for &tid in &sb.len1_tids {
                    if !on_allowed(tid) {
                        return;
                    }
                }
                for &tid in sb.slice_for_second_byte(b1) {
                    let bytes = &self.vocab_bytes[tid as usize];
                    let ok = if bytes.len() < rem.len() {
                        rem.starts_with(bytes)
                    } else if grammar_eq_u64_1153_ir(bytes.len() as u64, rem.len() as u64) {
                        bytes.as_slice() == rem
                    } else if bytes.starts_with(rem) {
                        check_crossing(&bytes[rem.len()..], &mut post_cache)
                    } else {
                        false
                    };
                    if ok && !on_allowed(tid) {
                        return;
                    }
                }
                return;
            }
        }

        for &tid in &self.first_byte_buckets[b0 as usize] {
            let bytes = &self.vocab_bytes[tid as usize];
            let ok = if bytes.len() < rem.len() {
                rem.starts_with(bytes)
            } else if grammar_eq_u64_1153_ir(bytes.len() as u64, rem.len() as u64) {
                bytes.as_slice() == rem
            } else if bytes.starts_with(rem) {
                check_crossing(&bytes[rem.len()..], &mut post_cache)
            } else {
                false
            };
            if ok && !on_allowed(tid) {
                return;
            }
        }
    }

    /// Zero-clone check whether `post` (obtained from `state.advance_byte(b0)`) accepts the ENTIRE
    /// remaining slice `rest` along one consistent surviving branch (`#1002`). Never switches
    /// branches mid-token and handles both collapsed single-branch and multi-branch `Union` states.
    #[inline]
    fn can_accept_post_union_bytes(post: &GrammarState, rest: &[u8]) -> bool {
        if !grammar_nonzero_len_1153_ir(rest.len() as u64) {
            return true;
        }
        match post.stack.as_slice() {
            [Frame::Union(post_branches)] => post_branches
                .iter()
                .any(|br| Self::can_accept_post_union_bytes(br, rest)),
            _ => post.can_accept_bytes(rest),
        }
    }

    /// Shared `#1002` Arm C enumeration of all token IDs allowed in a `Union` whose branches all
    /// wait on the same remaining 1-byte `Literal(b0)` with an existing `SecondByteBucket`.
    /// Calls `on_allowed(tid)` for each accepted token ID (preserving duplicate-byte token IDs)
    /// and exits immediately if `on_allowed` returns `false` (used by `hUnique`).
    fn visit_union_one_byte_literal_allowed(
        &self,
        post: &GrammarState,
        sb: &SecondByteBucket,
        mut on_allowed: impl FnMut(u32) -> bool,
    ) {
        for &tid in &sb.len1_tids {
            if !on_allowed(tid) {
                return;
            }
        }
        if let [Frame::Union(post_branches)] = post.stack.as_slice() {
            let mut next_allowed = [0u64; 4];
            let mut br_allowed: Vec<[u64; 4]> = Vec::with_capacity(post_branches.len());
            for br in post_branches {
                let m = br.allowed_bytes();
                for i in 0..4 {
                    next_allowed[i] |= m[i];
                }
                br_allowed.push(m);
            }
            let mut active: Vec<&GrammarState> = Vec::with_capacity(post_branches.len());
            for (wi, &word) in next_allowed.iter().enumerate() {
                let mut w = word;
                while grammar_nonzero_len_1153_ir(w) {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let b1 = ((wi << 6) + bit) as u8;
                    active.clear();
                    for (br, bm) in post_branches.iter().zip(br_allowed.iter()) {
                        if ((bm[wi] >> bit) & 1) != 0 {
                            active.push(br);
                        }
                    }
                    for &tid in sb.slice_for_second_byte(b1) {
                        let bytes = &self.vocab_bytes[tid as usize];
                        if active
                            .iter()
                            .any(|br| Self::can_accept_post_union_bytes(br, &bytes[1..]))
                            && !on_allowed(tid)
                        {
                            return;
                        }
                    }
                }
            }
        } else {
            let next_allowed = post.allowed_bytes();
            for (wi, &word) in next_allowed.iter().enumerate() {
                let mut w = word;
                while grammar_nonzero_len_1153_ir(w) {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let b1 = ((wi << 6) + bit) as u8;
                    for &tid in sb.slice_for_second_byte(b1) {
                        let bytes = &self.vocab_bytes[tid as usize];
                        if post.can_accept_bytes(&bytes[1..]) && !on_allowed(tid) {
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Enable/disable `#987` `Frame::AnyJsonObj` 3-mode relative-depth fast mask for ABBA ablation.
    pub fn set_any_json_obj_fast_987(&mut self, enabled: bool) {
        self.any_json_obj_fast_enabled_987 = enabled;
    }

    /// Zero-allocation exact re-evaluation of a single exception token against an active
    /// `Frame::AnyJsonObj { depth >= 1, .. }` state (`#987`). Clones `state` ONLY if `depth`
    /// actually reaches `0` strictly before the final byte so parent continuation must be checked.
    #[inline]
    fn can_accept_any_json_obj_bytes(state: &GrammarState, bytes: &[u8]) -> bool {
        let Some(&Frame::AnyJsonObj {
            mut depth,
            mut in_str,
            mut escaped,
        }) = state.stack.last()
        else {
            return state.can_accept_bytes(bytes);
        };
        if !grammar_nonzero_len_1153_ir(depth as u64) {
            return state.can_accept_bytes(bytes);
        }
        let len = bytes.len();
        for (i, &b) in bytes.iter().enumerate() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if grammar_eq_u64_1153_ir(b as u64, b'\\' as u64) {
                    escaped = true;
                } else if grammar_eq_u64_1153_ir(b as u64, b'"' as u64) {
                    in_str = false;
                } else if !grammar_byte_is_printable_1153_ir(b as u64) {
                    return false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if !grammar_nonzero_len_1153_ir(depth as u64) {
                            if grammar_eq_u64_1153_ir((i + 1) as u64, len as u64) {
                                return true;
                            }
                            let mut next = state.clone();
                            next.stack.pop();
                            next.normalize();
                            return next.can_accept_bytes(&bytes[i + 1..]);
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    /// Build `AllowBitset` via `#968` Arm C / `#988` Arm C shared post-quote suffix grouping.
    /// Valid for any single-branch `is_unescaped_string_body()` state AND any non-empty
    /// `is_union_all_unescaped_string_body()` state (`union_string_body_grouped_accept_equiv_988`).
    fn build_unescaped_string_body_mask_c(&self, state: &GrammarState) -> AllowBitset {
        let mut bs = (*self.string_body_always_mask).clone();
        if state.is_accepting() {
            for &eos in &self.eos_token_ids {
                bs.allow(eos as usize);
            }
        }
        if let Some(parent) = state.advance_byte(b'"') {
            let parent_allowed =
                parent.allowed_bytes_with_opt_fields_1595(self.opt_fields_arm_b_enabled_1595);
            for (wi, &word) in parent_allowed.iter().enumerate() {
                let mut w = word;
                while grammar_nonzero_len_1153_ir(w) {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let b0 = (wi << 6) + bit;
                    for grp in &self.string_body_close_groups[b0] {
                        let suf = &self.vocab_bytes[grp.rep_tid as usize][grp.suf_start as usize..];
                        let suf_ok = match parent.stack.as_slice() {
                            [Frame::Union(p_branches)] => {
                                p_branches.iter().any(|br| br.can_accept_bytes(suf))
                            }
                            _ => parent.can_accept_bytes(suf),
                        };
                        if suf_ok {
                            for &tid in &grp.tids {
                                bs.allow(tid as usize);
                            }
                        }
                    }
                }
            }
        }
        bs
    }

    /// Return the packed `uint32_t` allow-bitset for an arbitrary `(state, awaiting)` snapshot,
    /// reusing `self`'s persistent LRU cache (`#942`) and `StringBody` O(special_tokens) fast path.
    pub fn allow_bitset_for_state(
        &mut self,
        state: &GrammarState,
        awaiting_control_opener: bool,
    ) -> &AllowBitset {
        let n_vocab = self.vocab_bytes.len();
        if awaiting_control_opener {
            let key = 0xFFFF_FFFF_FFFF_0001u64;
            self.clock += 1;
            let clk = self.clock;
            if let Some(entry) = self.cache.get_mut(&key) {
                entry.0 = clk;
                self.cache_hits += 1;
                return &self.cache.get(&key).unwrap().1;
            }
            self.cache_misses += 1;
            let mut bs = AllowBitset::new_empty(n_vocab);
            for &(tid, _) in &self.control_token_transitions {
                let is_eos = self.eos_token_ids.contains(&tid);
                if crate::generated_low_ir::grammar_token_allowed_eos_priority_1609_ir(
                    false, true, is_eos, true, false,
                ) {
                    bs.allow(tid as usize);
                }
            }
            self.insert_cache(key, bs);
            return &self.cache.get(&key).unwrap().1;
        }

        let key = state.state_hash();
        self.clock += 1;
        let clk = self.clock;
        if let Some(entry) = self.cache.get_mut(&key) {
            entry.0 = clk;
            self.cache_hits += 1;
            return &self.cache.get(&key).unwrap().1;
        }
        self.cache_misses += 1;
        let bs = if state.is_unescaped_string_body() {
            match self.string_body_mode_968 {
                0 => {
                    let mut bs = (*self.string_body_safe_mask).clone();
                    if state.is_accepting() {
                        for &eos in &self.eos_token_ids {
                            bs.allow(eos as usize);
                        }
                    }
                    for &tid in self.string_body_special_tids.iter() {
                        let bytes = &self.vocab_bytes[tid as usize];
                        if state.can_accept_bytes(bytes) {
                            bs.allow(tid as usize);
                        }
                    }
                    bs
                }
                1 => {
                    let mut bs = (*self.string_body_stay_mask).clone();
                    if state.is_accepting() {
                        for &eos in &self.eos_token_ids {
                            bs.allow(eos as usize);
                        }
                    }
                    for &tid in self.string_body_close_tids.iter() {
                        let bytes = &self.vocab_bytes[tid as usize];
                        if state.can_accept_bytes(bytes) {
                            bs.allow(tid as usize);
                        }
                    }
                    bs
                }
                _ => {
                    // Issue #968 (`string_body_grouped_accept_equiv_968` &
                    // `string_body_post_quote_suffix_state_equiv_968`):
                    // Start from `string_body_always_mask` (`safe ∪ stay ∪ empty_close`), close `"`
                    // ONCE to obtain the normalized parent state, filter suffix groups by
                    // `parent.allowed_bytes()`, and evaluate each distinct post-quote suffix ONCE.
                    self.build_unescaped_string_body_mask_c(state)
                }
            }
        } else if state.is_union_all_unescaped_string_body() && self.union_string_body_mode_988 != 0
        {
            // Issue #988 (`union_string_body_grouped_accept_equiv_988`):
            // All branches in top-level `Frame::Union` sit in `Frame::StringBody { escaped: false }`.
            // Arm B (`1`): build per-branch `#968` masks and bitwise-OR them.
            // Arm C (`2`, default): share `#968` index ONCE across the whole union (`0 B` extra RAM).
            if grammar_eq_u64_1153_ir(self.union_string_body_mode_988 as u64, 1) {
                if let [Frame::Union(branches)] = state.stack.as_slice() {
                    let mut bs = AllowBitset::new_empty(n_vocab);
                    if state.is_accepting() {
                        for &eos in &self.eos_token_ids {
                            bs.allow(eos as usize);
                        }
                    }
                    for br in branches {
                        let br_bs = self.build_unescaped_string_body_mask_c(br);
                        for (dst, &src) in bs.words.iter_mut().zip(br_bs.words.iter()) {
                            *dst |= src;
                        }
                    }
                    bs
                } else {
                    unreachable!("guarded by is_union_all_unescaped_string_body")
                }
            } else {
                self.build_unescaped_string_body_mask_c(state)
            }
        } else if state.is_escaped_string_body() && self.string_body_escaped_enabled_986 {
            // Issue #986 (`string_body_escaped_grouped_accept_equiv_986`):
            // Start from `string_body_escaped_always_mask`, consume a valid 1-byte escape (`b'n'`)
            // to clear `escaped = true -> false` and THEN `b'"'` ONCE to reach the parent state
            // (never `advance_byte(b'"')` directly!), then evaluate each distinct non-empty
            // post-quote suffix group filtered by `parent.allowed_bytes()`.
            let mut bs = (*self.string_body_escaped_always_mask).clone();
            if state.is_accepting() {
                for &eos in &self.eos_token_ids {
                    bs.allow(eos as usize);
                }
            }
            if let Some(parent) = state
                .advance_byte(b'n')
                .and_then(|unesc| unesc.advance_byte(b'"'))
            {
                let parent_allowed = parent.allowed_bytes();
                for (wi, &word) in parent_allowed.iter().enumerate() {
                    let mut w = word;
                    while grammar_nonzero_len_1153_ir(w) {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let b0 = (wi << 6) + bit;
                        for grp in &self.string_body_escaped_close_groups[b0] {
                            let suf =
                                &self.vocab_bytes[grp.rep_tid as usize][grp.suf_start as usize..];
                            if parent.can_accept_bytes(suf) {
                                for &tid in &grp.tids {
                                    bs.allow(tid as usize);
                                }
                            }
                        }
                    }
                }
            }
            bs
        } else if self.any_json_obj_fast_enabled_987 && state.any_json_obj_mode().is_some() {
            // Issue #987 (`any_json_obj_fast_mask_equiv_987`):
            // Clone the pre-classified unconditional mask for the active `(in_str, escaped)` mode
            // and re-evaluate ONLY the small exception list of tokens that drop relative brace
            // depth to `-1` strictly before their final byte.
            let mode = state.any_json_obj_mode().unwrap();
            let mut bs = self.any_json_obj_always_masks[mode].clone();
            if state.is_accepting() {
                for &eos in &self.eos_token_ids {
                    bs.allow(eos as usize);
                }
            }
            for &tid in &self.any_json_obj_recheck_tids[mode] {
                let bytes = &self.vocab_bytes[tid as usize];
                if Self::can_accept_any_json_obj_bytes(state, bytes) {
                    bs.allow(tid as usize);
                }
            }
            bs
        } else if let Some((b0, sb, post_opt)) = (self.union_one_byte_literal_mode_1002 != 0)
            .then(|| state.union_shared_one_byte_literal())
            .flatten()
            .and_then(|b0| {
                let sb = self.second_byte_index[b0 as usize].as_ref()?;
                if grammar_eq_u64_1153_ir(self.union_one_byte_literal_mode_1002 as u64, 1) {
                    Some((b0, sb, None))
                } else {
                    let post = state.advance_byte(b0)?;
                    Some((b0, sb, Some(post)))
                }
            })
        {
            // Issue #1002 (`union_one_byte_literal_indexed_equiv_1002`):
            // All branches in top-level non-accepting `Frame::Union` wait on the exact same
            // remaining 1-byte `Literal(b0)` with an existing `SecondByteBucket` (`0 B` extra RAM).
            // Arm B (`1`): run per-branch `#957` evaluation and OR into `bs`.
            // Arm C (`2`, default): compute `post = state.advance_byte(b0)` ONCE, enumerate
            // `post.allowed_bytes()` second bytes ONCE, and check consistent whole-tail branch acceptance.
            let _ = b0;
            let mut bs = AllowBitset::new_empty(n_vocab);
            if let Some(post) = post_opt {
                self.visit_union_one_byte_literal_allowed(&post, sb, |tid| {
                    bs.allow(tid as usize);
                    true
                });
            } else if let [Frame::Union(branches)] = state.stack.as_slice() {
                for &tid in &sb.len1_tids {
                    bs.allow(tid as usize);
                }
                for br in branches {
                    let mut br_next = br.clone();
                    br_next.stack.pop();
                    br_next.normalize();
                    let next_allowed = br_next.allowed_bytes();
                    for (wi, &word) in next_allowed.iter().enumerate() {
                        let mut w = word;
                        while grammar_nonzero_len_1153_ir(w) {
                            let bit = w.trailing_zeros() as usize;
                            w &= w - 1;
                            let b1 = ((wi << 6) + bit) as u8;
                            for &tid in sb.slice_for_second_byte(b1) {
                                let bytes = &self.vocab_bytes[tid as usize];
                                if br_next.can_accept_bytes(&bytes[1..]) {
                                    bs.allow(tid as usize);
                                }
                            }
                        }
                    }
                }
            }
            bs
        } else if let Some((branches, rem)) = (self.union_multi_byte_literal_mode_1018 != 0)
            .then(|| state.union_shared_multi_byte_literal())
            .flatten()
        {
            // Issue #1018 (`union_multi_byte_literal_direct_equiv_1018` &
            // `union_multi_byte_literal_indexed_equiv_1018`):
            // All branches in top-level non-accepting `Frame::Union` wait on the exact same
            // remaining multi-byte `Literal` `rem` (`rem.len() >= 2`, `0 B` extra RAM).
            // Arm B (`1`): direct prefix comparison over `first_byte_buckets[rem[0]]`.
            // Arm C (`2`, default): also reuse existing `second_byte_index[rem[0]]` (`len1_tids` +
            // `slice_for_second_byte(rem[1])`) when present.
            let mut bs = AllowBitset::new_empty(n_vocab);
            self.visit_union_multi_byte_literal_allowed(
                branches,
                rem,
                self.union_multi_byte_literal_mode_1018 >= 2,
                |tid| {
                    bs.allow(tid as usize);
                    true
                },
            );
            bs
        } else if let Some(Frame::LiteralUnion { alts, pos }) = state.stack.last() {
            // Issue #1574 (`GrammarLiteralUnionBsearch1574.lean`):
            // Multi-value JSON enum (`M >= 8`, non-empty, prefix-free) binary search (Arm B)
            // + existing `SecondByteBucket` pruning (Arm C) with lazy single-pop parent state.
            if let Some(tails) = Self::prepare_literal_union_sorted_tails_1574(
                alts,
                *pos,
                self.literal_union_bsearch_mode_1574,
                awaiting_control_opener,
                state.is_accepting(),
            ) {
                let mut bs = AllowBitset::new_empty(n_vocab);
                self.visit_literal_union_bsearch_allowed_1574(
                    state,
                    &tails,
                    self.literal_union_bsearch_mode_1574,
                    |tid| {
                        bs.allow(tid as usize);
                        true
                    },
                );
                bs
            } else if let Some(b0) = Self::prepare_literal_union_1byte_hoist_1671(
                alts,
                *pos,
                self.literal_union_1byte_mode_1671,
                1,
                awaiting_control_opener,
                state.is_accepting(),
            ) {
                let mut bs = AllowBitset::new_empty(n_vocab);
                self.visit_literal_union_1byte_hoist_allowed_1671(state, b0, false, |tid| {
                    bs.allow(tid as usize);
                    true
                });
                bs
            } else {
                let mut bs = AllowBitset::new_empty(n_vocab);
                if state.is_accepting() {
                    for &eos in &self.eos_token_ids {
                        bs.allow(eos as usize);
                    }
                }
                let allowed_first = state.allowed_bytes();
                for (wi, &word) in allowed_first.iter().enumerate() {
                    let mut w = word;
                    while grammar_nonzero_len_1153_ir(w) {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let b0 = (wi << 6) + bit;
                        for &tid in &self.first_byte_buckets[b0] {
                            let bytes = &self.vocab_bytes[tid as usize];
                            if state.can_accept_bytes(bytes) {
                                bs.allow(tid as usize);
                            }
                        }
                    }
                }
                bs
            }
        } else if let Some(Frame::Literal { bytes: lit, pos }) = state.stack.last() {
            // Issue #957 (`literal_one_byte_second_byte_split_equiv_957` &
            // `literal_prefix_shared_next_state_equiv_957`): hoist post-literal state `S'` and
            // `next_allowed = S'.allowed_bytes()` ONCE instead of cloning `GrammarState` per token!
            let mut bs = AllowBitset::new_empty(n_vocab);
            let rem = &lit[*pos..];
            if grammar_nonzero_len_1153_ir(rem.len() as u64) {
                let mut next_state = state.clone();
                next_state.stack.pop();
                next_state.normalize();
                let next_allowed = next_state
                    .allowed_bytes_with_opt_fields_1595(self.opt_fields_arm_b_enabled_1595);
                let b0 = rem[0];
                if grammar_eq_u64_1153_ir(rem.len() as u64, 1) {
                    if let Some(sb) = &self.second_byte_index[b0 as usize] {
                        for &tid in &sb.len1_tids {
                            bs.allow(tid as usize);
                        }
                        for (wi, &word) in next_allowed.iter().enumerate() {
                            let mut w = word;
                            while grammar_nonzero_len_1153_ir(w) {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let b1 = ((wi << 6) + bit) as u8;
                                for &tid in sb.slice_for_second_byte(b1) {
                                    let bytes = &self.vocab_bytes[tid as usize];
                                    if next_state.can_accept_bytes(&bytes[1..]) {
                                        bs.allow(tid as usize);
                                    }
                                }
                            }
                        }
                    } else {
                        for &tid in &self.first_byte_buckets[b0 as usize] {
                            let bytes = &self.vocab_bytes[tid as usize];
                            if grammar_eq_u64_1153_ir(bytes.len() as u64, 1) {
                                bs.allow(tid as usize);
                            } else {
                                let b1 = bytes[1];
                                if ((next_allowed[(b1 >> 6) as usize] >> (b1 & 63)) & 1) != 0
                                    && next_state.can_accept_bytes(&bytes[1..])
                                {
                                    bs.allow(tid as usize);
                                }
                            }
                        }
                    }
                } else {
                    for &tid in &self.first_byte_buckets[b0 as usize] {
                        let bytes = &self.vocab_bytes[tid as usize];
                        if grammar_idx_in_bounds_1153_ir(bytes.len() as u64, rem.len() as u64) {
                            if rem.starts_with(bytes) {
                                bs.allow(tid as usize);
                            }
                        } else if grammar_eq_u64_1153_ir(bytes.len() as u64, rem.len() as u64) {
                            if bytes.as_slice() == rem {
                                bs.allow(tid as usize);
                            }
                        } else if bytes.starts_with(rem) {
                            let b_next = bytes[rem.len()];
                            if ((next_allowed[(b_next >> 6) as usize] >> (b_next & 63)) & 1) != 0
                                && next_state.can_accept_bytes(&bytes[rem.len()..])
                            {
                                bs.allow(tid as usize);
                            }
                        }
                    }
                }
            }
            bs
        } else if let Some((free_idx, branches)) = self
            .union_mixed_string_body_enabled_1033
            .then(|| state.union_mixed_unescaped_string_body_and_literals())
            .flatten()
        {
            // Issue #1033 (`union_mixed_complement_accept_equiv_1033`):
            // Normalized non-accepting `Frame::Union` with exactly 1 unescaped `StringBody` branch
            // and 1+ `Literal`/`LiteralUnion` branches: compute free-text mask `F` via `#968`
            // `build_unescaped_string_body_mask_c`, then re-evaluate ONLY `!F` non-padding non-empty
            // token IDs whose first byte is in `OR(rem.allowed_bytes())` via `can_accept_bytes`.
            let mut bs = self.build_unescaped_string_body_mask_c(&branches[free_idx]);
            let mut rem_allowed = [0u64; 4];
            for (bi, br) in branches.iter().enumerate() {
                if !grammar_eq_u64_1153_ir(bi as u64, free_idx as u64) {
                    let bm = br.allowed_bytes();
                    for k in 0..4 {
                        rem_allowed[k] |= bm[k];
                    }
                }
            }
            let n_words = bs.words.len();
            let tail_rem = n_vocab & 31;
            let tail_mask = if tail_rem == 0 {
                u32::MAX
            } else {
                (1u32 << tail_rem) - 1
            };
            for wi in 0..n_words {
                let mut neg = !bs.words[wi];
                if grammar_eq_u64_1153_ir((wi + 1) as u64, n_words as u64) {
                    neg &= tail_mask;
                }
                while grammar_nonzero_len_1153_ir(neg as u64) {
                    let bit = neg.trailing_zeros() as usize;
                    neg &= neg - 1;
                    let tid = (wi << 5) + bit;
                    let bytes = &self.vocab_bytes[tid];
                    let Some(&b0) = bytes.first() else {
                        continue;
                    };
                    if ((rem_allowed[(b0 >> 6) as usize] >> (b0 & 63)) & 1) == 0 {
                        continue;
                    }
                    if branches
                        .iter()
                        .enumerate()
                        .any(|(bi, br)| bi != free_idx && br.can_accept_bytes(bytes))
                    {
                        bs.allow(tid);
                    }
                }
            }
            bs
        } else if let Some((st_id, parent_opt)) = Self::prepare_numeric_direct_1584(
            state,
            self.num_direct_mask_enabled_1584,
            awaiting_control_opener,
        ) {
            // Issue #1584 (`GrammarNumericDirect1584.lean`): direct 13-state RFC 8259 numeric
            // stepping with normalized Empty/Literal parent hoisted once per mask (0 clones/cand).
            let mut bs = AllowBitset::new_empty(n_vocab);
            self.visit_numeric_direct_allowed_1584(state, st_id, parent_opt.as_ref(), |tid| {
                bs.allow(tid as usize);
                true
            });
            bs
        } else if self.opt_fields_arm_c_enabled_1595
            && !awaiting_control_opener
            && state.is_opt_fields_direct_eligible_1595()
        {
            // Issue #1595 (`GrammarOptionalFields1595.lean`): single `advance_byte(b0)` per
            // allowed first byte (`"` / `,`, plus `}` when no later required fields exist).
            let mut bs = AllowBitset::new_empty(n_vocab);
            self.visit_opt_fields_direct_allowed_1595(state, |tid| {
                bs.allow(tid as usize);
                true
            });
            bs
        } else {
            let mut bs = AllowBitset::new_empty(n_vocab);
            if state.is_accepting() {
                for &eos in &self.eos_token_ids {
                    bs.allow(eos as usize);
                }
            }
            let allowed_first =
                state.allowed_bytes_with_opt_fields_1595(self.opt_fields_arm_b_enabled_1595);
            for (wi, &word) in allowed_first.iter().enumerate() {
                let mut w = word;
                while grammar_nonzero_len_1153_ir(w) {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let b0 = (wi << 6) + bit;
                    for &tid in &self.first_byte_buckets[b0] {
                        let bytes = &self.vocab_bytes[tid as usize];
                        if state.can_accept_bytes(bytes) {
                            bs.allow(tid as usize);
                        }
                    }
                }
            }
            bs
        };
        // Issue `#1609` (`eos_accepts_iff_frame_closed`): Enforce strict EOS priority across
        // ALL fast and reference mask paths so a non-empty EOS token (e.g. `"<|im_end|>"` or
        // a single printable byte) is NEVER admitted via normal character matching when
        // `!state.is_accepting()`, and is ALWAYS admitted iff `state.is_accepting()`.
        let mut bs = bs;
        let is_acc = state.is_accepting();
        for &eos in &self.eos_token_ids {
            if crate::generated_low_ir::grammar_token_allowed_eos_priority_1609_ir(
                is_acc, false, true, false, false,
            ) {
                bs.allow(eos as usize);
            } else {
                bs.disallow(eos as usize);
            }
        }
        self.insert_cache(key, bs);
        &self.cache.get(&key).unwrap().1
    }

    /// Return the packed `uint32_t` allow-bitset for the current state (LRU cached).
    pub fn allow_bitset(&mut self) -> &AllowBitset {
        let key = if self.awaiting_control_opener {
            0xFFFF_FFFF_FFFF_0001u64
        } else {
            self.state.state_hash()
        };
        if let Some(entry) = self.cache.get_mut(&key) {
            self.clock += 1;
            entry.0 = self.clock;
            self.cache_hits += 1;
            return &self.cache.get(&key).unwrap().1;
        }
        let state = self.state.clone();
        let awaiting = self.awaiting_control_opener;
        self.allow_bitset_for_state(&state, awaiting)
    }

    fn insert_cache(&mut self, key: u64, bs: AllowBitset) {
        if grammar_reached_limit_1153_ir(self.cache.len() as u64, self.cache_cap as u64) {
            if let Some((&oldest_k, _)) = self.cache.iter().min_by_key(|(_, (stamp, _))| *stamp) {
                self.cache.remove(&oldest_k);
            }
        }
        self.cache.insert(key, (self.clock, bs));
    }

    /// Advance grammar state by one emitted token ID. Returns `false` if invalid.
    pub fn advance_token(&mut self, token_id: u32) -> bool {
        if self.awaiting_control_opener {
            if self.eos_token_ids.contains(&token_id) {
                return false;
            }
            if let Some((_, target)) = self
                .control_token_transitions
                .iter()
                .find(|(tid, _)| *tid == token_id)
                .cloned()
            {
                self.state = target;
                self.awaiting_control_opener = false;
                return true;
            }
            return false;
        }
        // Issue `#1609` (`eos_accepts_iff_frame_closed`): EOS token IDs take strict priority
        // over ordinary `vocab_bytes` matching so non-empty EOS tokens cannot advance unclosed frames.
        if self.eos_token_ids.contains(&token_id) {
            return crate::generated_low_ir::grammar_token_allowed_eos_priority_1609_ir(
                self.state.is_accepting(),
                false,
                true,
                false,
                false,
            );
        }
        let Some(bytes) = self.vocab_bytes.get(token_id as usize) else {
            return false;
        };
        if !grammar_nonzero_len_1153_ir(bytes.len() as u64) {
            return false;
        }
        let Some(next) = self.state.advance_bytes(bytes) else {
            return false;
        };
        self.state = next;
        true
    }

    /// Forced Continuation (`Jump-Forward`): extract a sequence of deterministically forced
    /// token IDs from the current state (0 model forward passes required!).
    ///
    /// Handles both:
    /// 1. Unique control-token opener (`awaiting_control_opener` with 1 opener ID).
    /// 2. Unique byte-level `forced_prefix_bytes` greedily matched to longest valid vocab tokens.
    pub fn forced_continuation(&mut self) -> Vec<u32> {
        let mut forced = Vec::new();
        if self.awaiting_control_opener {
            if grammar_eq_u64_1153_ir(self.control_token_transitions.len() as u64, 1) {
                let (tid, target) = self.control_token_transitions[0].clone();
                forced.push(tid);
                self.state = target;
                self.awaiting_control_opener = false;
            } else {
                return forced;
            }
        }
        let prefix = self.state.forced_prefix_bytes();
        if !grammar_nonzero_len_1153_ir(prefix.len() as u64) {
            return forced;
        }
        let mut off = 0usize;
        while grammar_idx_in_bounds_1153_ir(off as u64, prefix.len() as u64) {
            let b0 = prefix[off];
            let rem = &prefix[off..];
            // Pick the longest vocabulary token that is an exact prefix of `rem`.
            let mut best: Option<(u32, usize)> = None;
            for &tid in &self.first_byte_buckets[b0 as usize] {
                let tb = &self.vocab_bytes[tid as usize];
                if tb.len() <= rem.len()
                    && rem.starts_with(tb)
                    && best.is_none_or(|(_, blen)| tb.len() > blen)
                {
                    best = Some((tid, tb.len()));
                }
            }
            let Some((tid, len)) = best else {
                break;
            };
            if !self.advance_token(tid) {
                break;
            }
            forced.push(tid);
            off += len;
        }
        forced
    }

    /// Check whether **strictly one** token ID in the entire vocabulary is allowed from `(state, awaiting)`,
    /// matching Lean 4 `GrammarBitset.lean::forced_token_unique_equivalence`'s `hUnique` precondition (`#952`).
    /// Exits early as soon as a 2nd valid token is found (nanoseconds on `StringBody` / multi-byte states).
    pub fn unique_allowed_token_in_state(
        &self,
        state: &GrammarState,
        awaiting_control_opener: bool,
    ) -> Option<u32> {
        if awaiting_control_opener {
            return if self.control_token_transitions.len() == 1 {
                Some(self.control_token_transitions[0].0)
            } else {
                None
            };
        }
        if state.is_unescaped_string_body() && self.string_body_safe_mask.count_allowed() > 1 {
            return None;
        }
        if state.is_union_all_unescaped_string_body()
            && self.string_body_safe_mask.count_allowed() > 1
        {
            return None;
        }
        if state.is_escaped_string_body()
            && self.string_body_escaped_always_mask.count_allowed() > 1
        {
            return None;
        }
        if let Some(mode) = state.any_json_obj_mode() {
            if self.any_json_obj_always_masks[mode].count_allowed() > 1 {
                return None;
            }
        }
        if grammar_nonzero_len_1153_ir(self.union_one_byte_literal_mode_1002 as u64) {
            if let Some(b0) = state.union_shared_one_byte_literal() {
                if let Some(sb) = &self.second_byte_index[b0 as usize] {
                    if grammar_eq_u64_1153_ir(self.union_one_byte_literal_mode_1002 as u64, 1) {
                        if let [Frame::Union(branches)] = state.stack.as_slice() {
                            let mut found: Option<u32> = None;
                            let mut record = |tid: u32| -> bool {
                                if let Some(prev) = found {
                                    if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                                        return false;
                                    }
                                } else {
                                    found = Some(tid);
                                }
                                true
                            };
                            for &tid in &sb.len1_tids {
                                if !record(tid) {
                                    return None;
                                }
                            }
                            for br in branches {
                                let mut br_next = br.clone();
                                br_next.stack.pop();
                                br_next.normalize();
                                let next_allowed = br_next.allowed_bytes();
                                for (wi, &word) in next_allowed.iter().enumerate() {
                                    let mut w = word;
                                    while grammar_nonzero_len_1153_ir(w) {
                                        let bit = w.trailing_zeros() as usize;
                                        w &= w - 1;
                                        let b1 = ((wi << 6) + bit) as u8;
                                        for &tid in sb.slice_for_second_byte(b1) {
                                            let bytes = &self.vocab_bytes[tid as usize];
                                            if br_next.can_accept_bytes(&bytes[1..]) && !record(tid)
                                            {
                                                return None;
                                            }
                                        }
                                    }
                                }
                            }
                            return found;
                        }
                    } else if let Some(post) = state.advance_byte(b0) {
                        let mut found: Option<u32> = None;
                        let mut multiple = false;
                        self.visit_union_one_byte_literal_allowed(&post, sb, |tid| {
                            if let Some(prev) = found {
                                if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                                    multiple = true;
                                    return false;
                                }
                            } else {
                                found = Some(tid);
                            }
                            true
                        });
                        return if multiple { None } else { found };
                    }
                }
            }
        }
        if self.union_multi_byte_literal_mode_1018 != 0 {
            if let Some((branches, rem)) = state.union_shared_multi_byte_literal() {
                let mut found: Option<u32> = None;
                let mut multiple = false;
                self.visit_union_multi_byte_literal_allowed(
                    branches,
                    rem,
                    self.union_multi_byte_literal_mode_1018 >= 2,
                    |tid| {
                        if let Some(prev) = found {
                            if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                                multiple = true;
                                return false;
                            }
                        } else {
                            found = Some(tid);
                        }
                        true
                    },
                );
                return if multiple { None } else { found };
            }
        }
        if let Some(Frame::LiteralUnion { alts, pos }) = state.stack.last() {
            if let Some(tails) = Self::prepare_literal_union_sorted_tails_1574(
                alts,
                *pos,
                self.literal_union_unique_mode_1574,
                awaiting_control_opener,
                state.is_accepting(),
            ) {
                let mut found: Option<u32> = None;
                let mut multiple = false;
                self.visit_literal_union_bsearch_allowed_1574(
                    state,
                    &tails,
                    self.literal_union_unique_mode_1574,
                    |tid| {
                        if let Some(prev) = found {
                            if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                                multiple = true;
                                return false;
                            }
                        } else {
                            found = Some(tid);
                        }
                        true
                    },
                );
                return if multiple { None } else { found };
            }
            if let Some(b0) = Self::prepare_literal_union_1byte_hoist_1671(
                alts,
                *pos,
                self.literal_union_1byte_mode_1671,
                2,
                awaiting_control_opener,
                state.is_accepting(),
            ) {
                let mut found: Option<u32> = None;
                let mut multiple = false;
                self.visit_literal_union_1byte_hoist_allowed_1671(state, b0, true, |tid| {
                    if let Some(prev) = found {
                        if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                            multiple = true;
                            return false;
                        }
                    } else {
                        found = Some(tid);
                    }
                    true
                });
                return if multiple { None } else { found };
            }
        }
        if let Some(Frame::Literal { bytes: lit, pos }) = state.stack.last() {
            let rem = &lit[*pos..];
            if !grammar_nonzero_len_1153_ir(rem.len() as u64) {
                return None;
            }
            let mut next_state = state.clone();
            next_state.stack.pop();
            next_state.normalize();
            let next_allowed =
                next_state.allowed_bytes_with_opt_fields_1595(self.opt_fields_arm_b_enabled_1595);
            let b0 = rem[0];
            let mut found: Option<u32> = None;
            let mut record = |tid: u32| -> bool {
                if let Some(prev) = found {
                    if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                        return false;
                    }
                } else {
                    found = Some(tid);
                }
                true
            };
            if grammar_eq_u64_1153_ir(rem.len() as u64, 1) {
                if let Some(sb) = &self.second_byte_index[b0 as usize] {
                    for &tid in &sb.len1_tids {
                        if !record(tid) {
                            return None;
                        }
                    }
                    for (wi, &word) in next_allowed.iter().enumerate() {
                        let mut w = word;
                        while grammar_nonzero_len_1153_ir(w) {
                            let bit = w.trailing_zeros() as usize;
                            w &= w - 1;
                            let b1 = ((wi << 6) + bit) as u8;
                            for &tid in sb.slice_for_second_byte(b1) {
                                let bytes = &self.vocab_bytes[tid as usize];
                                if next_state.can_accept_bytes(&bytes[1..]) && !record(tid) {
                                    return None;
                                }
                            }
                        }
                    }
                    return found;
                }
            }
            for &tid in &self.first_byte_buckets[b0 as usize] {
                let bytes = &self.vocab_bytes[tid as usize];
                let ok = if bytes.len() < rem.len() {
                    rem.starts_with(bytes)
                } else if grammar_eq_u64_1153_ir(bytes.len() as u64, rem.len() as u64) {
                    bytes.as_slice() == rem
                } else if bytes.starts_with(rem) {
                    let b_next = bytes[rem.len()];
                    ((next_allowed[(b_next >> 6) as usize] >> (b_next & 63)) & 1) != 0
                        && next_state.can_accept_bytes(&bytes[rem.len()..])
                } else {
                    false
                };
                if ok && !record(tid) {
                    return None;
                }
            }
            return found;
        }
        if let Some((st_id, parent_opt)) = Self::prepare_numeric_direct_1584(
            state,
            self.num_direct_unique_enabled_1584,
            awaiting_control_opener,
        ) {
            let mut found: Option<u32> = None;
            let mut multiple = false;
            self.visit_numeric_direct_allowed_1584(state, st_id, parent_opt.as_ref(), |tid| {
                if let Some(prev) = found {
                    if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                        multiple = true;
                        return false;
                    }
                } else {
                    found = Some(tid);
                }
                true
            });
            return if multiple { None } else { found };
        }
        if self.opt_fields_arm_c_enabled_1595
            && !awaiting_control_opener
            && state.is_opt_fields_direct_eligible_1595()
        {
            let mut found: Option<u32> = None;
            let mut multiple = false;
            self.visit_opt_fields_direct_allowed_1595(state, |tid| {
                if let Some(prev) = found {
                    if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                        multiple = true;
                        return false;
                    }
                } else {
                    found = Some(tid);
                }
                true
            });
            return if multiple { None } else { found };
        }
        let mut found: Option<u32> = None;
        if state.is_accepting() {
            for &eos in &self.eos_token_ids {
                if let Some(prev) = found {
                    if prev != eos {
                        return None;
                    }
                } else {
                    found = Some(eos);
                }
            }
        }
        let allowed_first =
            state.allowed_bytes_with_opt_fields_1595(self.opt_fields_arm_b_enabled_1595);
        for (wi, &word) in allowed_first.iter().enumerate() {
            let mut w = word;
            while grammar_nonzero_len_1153_ir(w) {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let b0 = (wi << 6) + bit;
                for &tid in &self.first_byte_buckets[b0] {
                    if self.eos_token_ids.contains(&tid) {
                        continue;
                    }
                    let bytes = &self.vocab_bytes[tid as usize];
                    if state.can_accept_bytes(bytes) {
                        if let Some(prev) = found {
                            if !grammar_eq_u64_1153_ir(prev as u64, tid as u64) {
                                return None;
                            }
                        } else {
                            found = Some(tid);
                        }
                    }
                }
            }
        }
        found
    }

    /// Extract a sequence of strictly unique forced token IDs (`count_allowed() == 1` at EVERY step,
    /// satisfying Lean 4 `forced_token_unique_equivalence`'s `hUnique`, `#952`), advancing `self`.
    pub fn unique_forced_span(&mut self) -> Vec<u32> {
        let mut forced = Vec::new();
        for _ in 0..256 {
            let Some(tid) =
                self.unique_allowed_token_in_state(&self.state, self.awaiting_control_opener)
            else {
                break;
            };
            let was_terminal_eos = !self.awaiting_control_opener
                && self.state.is_accepting()
                && self.eos_token_ids.contains(&tid);
            if !self.advance_token(tid) {
                break;
            }
            forced.push(tid);
            if was_terminal_eos {
                break;
            }
        }
        forced
    }

    /// Multi-span cursor-aligned speculative draft planner (`#942`, `#952`, `kindlingai/tessera#3325`).
    ///
    /// Exact Rust counterpart of Lean 4 `GrammarBitset.lean::walkForcedDrafts942` +
    /// `forced_token_unique_equivalence` (`hUnique`):
    /// - Does NOT mutate `self` until target verification commits.
    /// - Marks a token `is_forced = true` ONLY when `unique_allowed_token_in_state` confirms
    ///   strictly 1 allowed token in the vocabulary (`count_allowed() == 1`, `0-ULP` identical
    ///   to pure grammar-masked `--spec 0` without Jump-Forward BPE re-tokenization, `#952`).
    /// - Whenever a strictly unique forced span `span` is emitted:
    ///   - Splices `span` (up to remaining `max_window`) with `is_forced = true`.
    ///   - If `draft_tokens[di..]` starts with `&span`, advances `di += span.len()` so
    ///     downstream draft tokens stay aligned across multiple forced spans!
    ///   - Otherwise halts drafting cleanly at the forced-span boundary (`0-ULP` fallback).
    /// - Whenever `count_allowed() != 1`, validates `draft_tokens[di]` against the current state;
    ///   if valid, emits `(dt, is_forced = false)` and advances `di += 1`; otherwise halts.
    pub fn walk_forced_spec_drafts(
        &self,
        draft_tokens: &[u32],
        max_window: usize,
    ) -> ForcedDraftPlan {
        if max_window == 0 {
            return ForcedDraftPlan::default();
        }
        let mut plan = ForcedDraftPlan {
            tokens: Vec::with_capacity(max_window),
            is_forced: Vec::with_capacity(max_window),
        };
        let mut sim = self.clone_state_snapshot();
        let mut di = 0usize;

        while grammar_idx_in_bounds_1153_ir(plan.tokens.len() as u64, max_window as u64) {
            let forced_span = sim.unique_forced_span();
            if grammar_nonzero_len_1153_ir(forced_span.len() as u64) {
                let rem = max_window - plan.tokens.len();
                let take = forced_span.len().min(rem);
                plan.tokens.extend_from_slice(&forced_span[..take]);
                plan.is_forced.extend(std::iter::repeat_n(true, take));
                if grammar_idx_in_bounds_1153_ir(take as u64, forced_span.len() as u64) {
                    break;
                }
                if grammar_idx_in_bounds_1153_ir(di as u64, draft_tokens.len() as u64)
                    && draft_tokens[di..].starts_with(&forced_span)
                {
                    di += forced_span.len();
                    continue;
                }
                // Mismatch (or draft list exhausted): forced span is spliced; halt cleanly.
                break;
            }

            let Some(&dt) = draft_tokens.get(di) else {
                break;
            };
            if !sim.advance_token(dt) {
                break;
            }
            plan.tokens.push(dt);
            plan.is_forced.push(false);
            di += 1;
            if sim.is_accepting() && sim.eos_token_ids.contains(&dt) {
                break;
            }
        }
        plan
    }

    /// Issue `#1740` (`basalt#5771`): Non-mutating grammar preview for multi-slot `SpecCopyController`
    /// neural-draft skip. Returns `true` iff `draft_tokens` is non-empty and every token in
    /// `draft_tokens` is accepted verbatim by a cloned snapshot of `self` without requiring any
    /// forced literal insertion (`is_forced[i] == false`), leaving `self`'s state untouched.
    pub fn preview_accepts_unforced_draft_1740(&self, draft_tokens: &[u32]) -> bool {
        if !grammar_nonzero_len_1153_ir(draft_tokens.len() as u64) {
            return false;
        }
        let plan = self.walk_forced_spec_drafts(draft_tokens, draft_tokens.len());
        plan.tokens.len() == draft_tokens.len()
            && plan.tokens == draft_tokens
            && plan.is_forced.iter().all(|&forced| !forced)
    }

    /// Prune a speculative draft sequence (`DFlash 2` / `MTP` / `Suffix`) against the grammar,
    /// returning the exact longest grammar-valid prefix (`prune_draft_all_valid` in `GrammarBitset.lean`).
    pub fn prune_spec_draft(&self, draft_tokens: &[u32]) -> Vec<u32> {
        let mut valid = Vec::with_capacity(draft_tokens.len());
        let mut cur_state = self.state.clone();
        let mut awaiting = self.awaiting_control_opener;
        for &tid in draft_tokens {
            if awaiting {
                if self.eos_token_ids.contains(&tid) {
                    break;
                }
                if let Some((_, target)) = self
                    .control_token_transitions
                    .iter()
                    .find(|(id, _)| *id == tid)
                {
                    cur_state = target.clone();
                    awaiting = false;
                    valid.push(tid);
                    continue;
                }
                break;
            }
            if self.eos_token_ids.contains(&tid) {
                if crate::generated_low_ir::grammar_token_allowed_eos_priority_1609_ir(
                    cur_state.is_accepting(),
                    false,
                    true,
                    false,
                    false,
                ) {
                    valid.push(tid);
                }
                break;
            }
            let Some(bytes) = self.vocab_bytes.get(tid as usize) else {
                break;
            };
            if !grammar_nonzero_len_1153_ir(bytes.len() as u64) {
                break;
            }
            let Some(next) = cur_state.advance_bytes(bytes) else {
                break;
            };
            cur_state = next;
            valid.push(tid);
        }
        valid
    }
}

#[cfg(test)]
#[path = "grammar_tests.rs"]
mod grammar_tests_host;
