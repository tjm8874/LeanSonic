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
    grammar_schema_depth_exceeded_1238_ir, grammar_token_admissible_1718_ir,
    grammar_within_limit_1153_ir, rfc8259_num_is_accepting_1426_ir, rfc8259_num_step_1426_ir,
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
            let res = Self::from_jval_in_root(target, root, strict_mode, active_refs, depth + 1);
            active_refs.pop();
            return res;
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
mod tests {
    use super::*;

    fn test_vocab() -> Vec<Vec<u8>> {
        let mut v: Vec<Vec<u8>> = Vec::new();
        // 0..128: single ASCII bytes
        for b in 0u8..128u8 {
            v.push(vec![b]);
        }
        // Multi-byte common JSON/tool tokens
        for s in [
            "{\"path\": \"",
            "\", \"line\": ",
            "\"status\": ",
            "\"ok\"",
            "\"err\"",
            "true",
            "false",
            "null",
            "<tool_call>\n<function=get_",
            "weather",
            "time",
            "\"}",
            "}",
        ] {
            v.push(s.as_bytes().to_vec());
        }
        // Control token (empty bytes, `#447`) at id = v.len(), EOS at id = v.len() + 1
        v.push(Vec::new()); // control opener
        v.push(Vec::new()); // EOS
        v
    }

    #[test]
    fn allow_bitset_32x_compression_and_0ulp_logit_masking() {
        let n_vocab = 248_320;
        let mut bs = AllowBitset::new_empty(n_vocab);
        assert_eq!(bs.as_u32_slice().len(), n_vocab.div_ceil(32));
        assert_eq!(bs.byte_len(), 31_040); // 31 KB vs 993 KB f32[248320] (32x smaller!)

        bs.allow(42);
        assert_eq!(bs.unique_allowed_token(), Some(42));
        bs.allow(1000);
        assert_eq!(bs.unique_allowed_token(), None);
        assert_eq!(bs.count_allowed(), 2);

        let mut logits = vec![1.5f32; 1024];
        logits[42] = -0.25;
        logits[1000] = 3.75;
        bs.apply_to_logits(&mut logits);
        assert_eq!(logits[42].to_bits(), (-0.25f32).to_bits()); // 0-ULP preserved
        assert_eq!(logits[1000].to_bits(), (3.75f32).to_bits()); // 0-ULP preserved
        assert!(logits[0].is_infinite() && logits[0].is_sign_negative());
        assert!(logits[999].is_infinite() && logits[999].is_sign_negative());
    }

    #[test]
    fn nested_json_schema_enum_required_and_jump_forward() {
        let schema_str = r#"{
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "line": { "type": "integer" },
                "meta": {
                    "type": "object",
                    "properties": {
                        "status": { "type": "string", "enum": ["ok", "err"] }
                    },
                    "required": ["status"],
                    "additionalProperties": false
                }
            },
            "required": ["path", "line", "meta"],
            "additionalProperties": false
        }"#;
        let schema = JsonSchema::from_json_str(schema_str).expect("parse nested schema");
        let vocab = test_vocab();
        let eos = (vocab.len() - 1) as u32;
        let mut cg = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vocab.clone(),
            vec![eos],
            64,
        );

        // Jump-Forward must immediately emit `{"path": "` in 1 token (0 forward passes)!
        let jf1 = cg.forced_continuation();
        let jf1_bytes: Vec<u8> = jf1
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(std::str::from_utf8(&jf1_bytes).unwrap(), "{\"path\": \"");

        // Emit `"a.rs"` + closing quote
        assert!(cg.advance_token(b'a' as u32));
        assert!(cg.advance_token(b'"' as u32));

        // Jump-Forward must immediately emit `, "line": `!
        let jf2 = cg.forced_continuation();
        let jf2_bytes: Vec<u8> = jf2
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(std::str::from_utf8(&jf2_bytes).unwrap(), ", \"line\": ");

        // Bitset must reject letters and allow digits / '-'
        let bs = cg.allow_bitset();
        assert!(bs.is_allowed(b'4' as usize));
        assert!(bs.is_allowed(b'-' as usize));
        assert!(!bs.is_allowed(b'a' as usize));
        assert!(!bs.is_allowed(eos as usize));

        assert!(cg.advance_token(b'7' as u32));
        assert!(cg.advance_token(b',' as u32));

        // Jump-Forward emits ` "meta": {"status": "` (common prefix of `"ok"` and `"err"` includes `"`)!
        let jf3 = cg.forced_continuation();
        let jf3_bytes: Vec<u8> = jf3
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(
            std::str::from_utf8(&jf3_bytes).unwrap(),
            " \"meta\": {\"status\": \""
        );

        // Now only 'o' (ok) or 'e' (err) are allowed!
        let bs2 = cg.allow_bitset();
        assert!(bs2.is_allowed(b'o' as usize));
        assert!(bs2.is_allowed(b'e' as usize));
        assert!(!bs2.is_allowed(b'x' as usize));

        // Choose 'o' -> Jump-Forward completes `k"}}` all the way to accepting!
        assert!(cg.advance_token(b'o' as u32));
        let jf4 = cg.forced_continuation();
        let jf4_bytes: Vec<u8> = jf4
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(std::str::from_utf8(&jf4_bytes).unwrap(), "k\"}}");
        assert!(cg.is_accepting());
        assert_eq!(cg.allow_bitset().unique_allowed_token(), Some(eos));
    }

    #[test]
    fn multi_tool_common_prefix_jump_forward_and_control_opener_447() {
        let vocab = test_vocab();
        let ctrl_opener = (vocab.len() - 2) as u32;
        let eos = (vocab.len() - 1) as u32;

        let target = GrammarState::from_multi_tool_names(
            b"<tool_call>\n<function=",
            &["get_weather", "get_time"],
        );
        let mut cg = CompiledGrammar::new(target.clone(), vocab.clone(), vec![eos], 32)
            .with_control_opener(ctrl_opener, target);

        // Before opener fires, ONLY the empty-byte control token is allowed (#447)
        assert_eq!(cg.allow_bitset().unique_allowed_token(), Some(ctrl_opener));

        // Jump-Forward fires control opener + common prefix `<tool_call>\n<function=get_`!
        let jf = cg.forced_continuation();
        assert_eq!(jf[0], ctrl_opener);
        let text: Vec<u8> = jf[1..]
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(
            std::str::from_utf8(&text).unwrap(),
            "<tool_call>\n<function=get_"
        );

        // Speculative draft pruning: `[b'w', b'e', b'X', b't']` must truncate at `b'X'`!
        let pruned = cg.prune_spec_draft(&[b'w' as u32, b'e' as u32, b'X' as u32, b't' as u32]);
        assert_eq!(pruned, vec![b'w' as u32, b'e' as u32]);
    }

    #[test]
    fn response_format_json_schema_parsing() {
        let rf = parse_response_format_str(
            r#"{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}"#,
        )
        .expect("parse response_format");
        match rf {
            ResponseFormat::JsonSchema { name, schema } => {
                assert_eq!(name, "answer");
                assert!(matches!(schema, JsonSchema::Object { .. }));
            }
            _ => panic!("expected JsonSchema"),
        }
    }

    #[test]
    #[ignore = "requires an SM120 GPU; run under compute-sanitizer --tool memcheck --padding 65536"]
    fn gpu_packed_u32_bitset_mask_0ulp_parity_and_h2d_speedup() {
        use crate::cuda_ffi::{check_cu, compile_cuda_to_ptx_nvrtc, CudaContextHandle, DeviceBuf};
        use std::ffi::{c_void, CString};
        use std::time::Instant;

        let ctx = CudaContextHandle::init(0).expect("CUDA context");
        let src = r#"
        extern "C" __global__ void test_apply_bitset_mask_f32(
            float* __restrict__ logits,
            const unsigned int* __restrict__ allow_bitset,
            int vocab_size) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < vocab_size) {
                const unsigned int word = __ldg(allow_bitset + (idx >> 5));
                if (((word >> (idx & 31)) & 1u) == 0u) {
                    logits[idx] = -__int_as_float(0x7f800000);
                }
            }
        }
        "#;
        let ptx = compile_cuda_to_ptx_nvrtc(src, "sm_120").expect("nvrtc compile");
        let mut module = std::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast::<c_void>()),
                "cuModuleLoadData",
            )
            .expect("load ptx");
        }
        let mut f_mask = std::ptr::null_mut();
        let name = CString::new("test_apply_bitset_mask_f32").unwrap();
        unsafe {
            check_cu(
                (ctx.api.cuModuleGetFunction)(&mut f_mask, module, name.as_ptr()),
                "get test_apply_bitset_mask_f32",
            )
            .expect("get kernel");
        }

        let n_vocab = 248_320usize;
        let mut bs = AllowBitset::new_empty(n_vocab);
        for tok in (0..n_vocab).step_by(7) {
            bs.allow(tok);
        }
        let h_logits: Vec<f32> = (0..n_vocab)
            .map(|i| ((i as f32) * 0.0013).sin() * 12.5)
            .collect();
        let mut ref_logits = h_logits.clone();
        bs.apply_to_logits(&mut ref_logits);

        let logits_bytes = unsafe {
            core::slice::from_raw_parts(h_logits.as_ptr().cast::<u8>(), h_logits.len() * 4)
        };
        let d_logits = DeviceBuf::from_host_bytes(&ctx, logits_bytes).expect("upload logits");
        let words = bs.as_u32_slice();
        let bits_bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        let d_bits = DeviceBuf::from_host_bytes(&ctx, bits_bytes).expect("upload bitset");

        let mut p_logits = d_logits.ptr;
        let mut p_bits = d_bits.ptr;
        let mut v_sz = n_vocab as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_logits as *mut _) as *mut c_void,
            (&mut p_bits as *mut _) as *mut c_void,
            (&mut v_sz as *mut _) as *mut c_void,
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    f_mask,
                    (n_vocab as u32).div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch q38_apply_bitset_mask_f32",
            )
            .expect("launch");
        }
        ctx.sync_compute().expect("sync");

        let mut gpu_out = vec![0.0f32; n_vocab];
        d_logits.copy_to_host_f32(&mut gpu_out).expect("d2h");
        for i in 0..n_vocab {
            assert_eq!(
                gpu_out[i].to_bits(),
                ref_logits[i].to_bits(),
                "0-ULP mismatch at token {i}: gpu={} ref={}",
                gpu_out[i],
                ref_logits[i]
            );
        }

        // Microbenchmark: 200x H2D of 31 KB u32 bitset + GPU mask vs 200x H2D of 993 KB f32[n_vocab]
        let iters = 200;
        let t0 = Instant::now();
        for _ in 0..iters {
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_bits.ptr,
                        bits_bytes.as_ptr().cast::<c_void>(),
                        bits_bytes.len(),
                        ctx.compute_stream,
                    ),
                    "h2d bits",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f_mask,
                        (n_vocab as u32).div_ceil(256),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch mask",
                )
                .unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let bitset_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoDAsync_v2)(
                        d_logits.ptr,
                        h_logits.as_ptr().cast::<c_void>(),
                        h_logits.len() * 4,
                        ctx.compute_stream,
                    ),
                    "h2d f32",
                )
                .unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let f32_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "[#454 GPU Bitset Benchmark] n_vocab={n_vocab} | u32 bitset (31 KB) H2D+mask = {bitset_us:.2} us | f32[n_vocab] (993 KB) H2D = {f32_us:.2} us | speedup = {:.2}x",
            f32_us / bitset_us
        );
    }

    #[test]
    fn nonstrict_tool_allows_additional_properties_and_strict_rejects_them() {
        let nonstrict_rf = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "get_weather",
                "schema": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        }"#;
        let strict_rf = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "get_weather",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        }"#;
        let explicit_closed_rf = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "get_weather",
                "schema": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }"#;

        let accepts = |rf_json: &str, payload: &str| -> bool {
            let ResponseFormat::JsonSchema { schema, .. } =
                parse_response_format_str(rf_json).unwrap()
            else {
                panic!("expected json_schema");
            };
            let mut st = GrammarState::from_json_schema(schema);
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };

        let exact = r#"{"city": "Tokyo"}"#;
        let with_extra = r#"{"city": "Tokyo", "units": "celsius"}"#;

        // Non-strict tool accepts both exact and extra properties (#629)
        assert!(accepts(nonstrict_rf, exact));
        assert!(accepts(nonstrict_rf, with_extra));
        // `strict: true` rejects undeclared extra properties
        assert!(accepts(strict_rf, exact));
        assert!(!accepts(strict_rf, with_extra));
        // Explicit `"additionalProperties": false` rejects extra properties even without `strict`
        assert!(accepts(explicit_closed_rf, exact));
        assert!(!accepts(explicit_closed_rf, with_extra));
    }

    #[test]
    fn xml_tool_call_preserves_declared_parameter_types_707() {
        let props = vec![
            ("limit".to_string(), JsonSchema::Integer),
            ("enabled".to_string(), JsonSchema::Boolean),
            ("ratio".to_string(), JsonSchema::Number),
            (
                "tags".to_string(),
                JsonSchema::Array {
                    items: Box::new(JsonSchema::Integer),
                },
            ),
            ("query".to_string(), JsonSchema::String),
        ];
        let accepts_xml = |payload: &str| -> bool {
            let mut st = GrammarState::from_xml_tool_schema("search_docs", props.clone());
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };

        let valid_typed = "<tool_call>\n<function=search_docs>\n\
<parameter=limit>\n42\n</parameter>\n\
<parameter=enabled>\ntrue\n</parameter>\n\
<parameter=ratio>\n3.14\n</parameter>\n\
<parameter=tags>\n[1, 2, 3]\n</parameter>\n\
<parameter=query>\n\"blackwell\"\n</parameter>\n\
</function>\n</tool_call>";
        assert!(accepts_xml(valid_typed));

        // Declared `integer` must NOT be squashed into a quoted string `"42"`.
        let squashed_int =
            valid_typed.replace("<parameter=limit>\n42\n", "<parameter=limit>\n\"42\"\n");
        assert!(!accepts_xml(&squashed_int));

        // Declared `boolean` must NOT be squashed into `"true"`.
        let squashed_bool = valid_typed.replace(
            "<parameter=enabled>\ntrue\n",
            "<parameter=enabled>\n\"true\"\n",
        );
        assert!(!accepts_xml(&squashed_bool));

        // Declared `array<integer>` must NOT be squashed into `"[1, 2, 3]"`.
        let squashed_arr = valid_typed.replace(
            "<parameter=tags>\n[1, 2, 3]\n",
            "<parameter=tags>\n\"[1, 2, 3]\"\n",
        );
        assert!(!accepts_xml(&squashed_arr));
    }

    #[test]
    fn json_schema_and_xml_union_bare_types_red_to_green_754() {
        let accepts = |schema_json: &str, payload: &str| -> bool {
            let schema = JsonSchema::from_json_str(schema_json).expect("parse union schema");
            let mut st = GrammarState::from_json_schema(schema);
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };

        // 1. `anyOf` bare primitive union: number | string (must NOT fall back to AnyJsonObject `{...}`)
        let any_of = r#"{"anyOf": [{"type": "number"}, {"type": "string"}]}"#;
        assert!(accepts(any_of, "42"), "anyOf must accept integer/number");
        assert!(accepts(any_of, "-3.14"), "anyOf must accept negative float");
        assert!(accepts(any_of, "\"hello\""), "anyOf must accept string");
        assert!(
            !accepts(any_of, "{}"),
            "anyOf [number, string] must reject object `{{}}`"
        );
        assert!(
            !accepts(any_of, "true"),
            "anyOf [number, string] must reject boolean"
        );
        assert!(
            !accepts(any_of, "null"),
            "anyOf [number, string] must reject null"
        );

        // 2. `oneOf` nullable integer: integer | null
        let one_of = r#"{"oneOf": [{"type": "integer"}, {"type": "null"}]}"#;
        assert!(accepts(one_of, "123"));
        assert!(accepts(one_of, "-7"));
        assert!(accepts(one_of, "null"));
        assert!(!accepts(one_of, "3.14"), "integer branch must reject float");
        assert!(!accepts(one_of, "\"123\""));
        assert!(!accepts(one_of, "{}"));

        // 3. `"type": [...]` array union: string | null and string | integer
        let type_arr = r#"{"type": ["string", "null"]}"#;
        assert!(accepts(type_arr, "\"ok\""));
        assert!(accepts(type_arr, "null"));
        assert!(!accepts(type_arr, "42"));
        assert!(!accepts(type_arr, "{}"));

        // 4. Constrained branch preservation (`enum` / `strict` object inside union must NOT loosen)
        let constrained_rf = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "strict_union",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "val": {
                            "anyOf": [
                                {"type": "string", "enum": ["alpha", "beta"]},
                                {"type": "integer"}
                            ]
                        }
                    },
                    "required": ["val"]
                }
            }
        }"#;
        let ResponseFormat::JsonSchema { schema, .. } =
            parse_response_format_str(constrained_rf).expect("parse constrained union")
        else {
            panic!("expected JsonSchema");
        };
        let accepts_schema = |s: &JsonSchema, payload: &str| -> bool {
            let mut st = GrammarState::from_json_schema(s.clone());
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };
        assert!(accepts_schema(&schema, r#"{"val": "alpha"}"#));
        assert!(accepts_schema(&schema, r#"{"val": "beta"}"#));
        assert!(accepts_schema(&schema, r#"{"val": 99}"#));
        assert!(
            !accepts_schema(&schema, r#"{"val": "gamma"}"#),
            "enum constraint inside union must reject unlisted string"
        );
        assert!(
            !accepts_schema(&schema, r#"{"val": 99, "extra": 1}"#),
            "strict: true must propagate into union-containing object"
        );

        // 5. XML tool schema (`from_xml_tool_schema`) with bare-type union parameters
        let xml_val_schema =
            JsonSchema::from_json_str(r#"{"anyOf": [{"type": "number"}, {"type": "string"}]}"#)
                .expect("xml anyOf");
        let xml_id_schema =
            JsonSchema::from_json_str(r#"{"type": ["integer", "null"]}"#).expect("xml type arr");
        let xml_props = vec![
            ("value".to_string(), xml_val_schema),
            ("id".to_string(), xml_id_schema),
        ];
        let accepts_xml = |payload: &str| -> bool {
            let mut st = GrammarState::from_xml_tool_schema("set_metric", xml_props.clone());
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };
        assert!(accepts_xml(
            "<tool_call>\n<function=set_metric>\n<parameter=value>\n3.14\n</parameter>\n<parameter=id>\nnull\n</parameter>\n</function>\n</tool_call>"
        ));
        assert!(accepts_xml(
            "<tool_call>\n<function=set_metric>\n<parameter=value>\n\"fast\"\n</parameter>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call>"
        ));
        assert!(!accepts_xml(
            "<tool_call>\n<function=set_metric>\n<parameter=value>\n{}\n</parameter>\n<parameter=id>\n42\n</parameter>\n</function>\n</tool_call>"
        ));

        // 6. Empty `anyOf`/`oneOf`/`type: []` must fail closed
        assert!(JsonSchema::from_json_str(r#"{"anyOf": []}"#).is_err());
        assert!(JsonSchema::from_json_str(r#"{"oneOf": []}"#).is_err());
        assert!(JsonSchema::from_json_str(r#"{"type": []}"#).is_err());

        // 7. Token-level CompiledGrammar + Jump-Forward + HTTP `parse_chat_request` E2E
        let vocab = test_vocab();
        let eos = (vocab.len() - 1) as u32;
        let union_schema =
            JsonSchema::from_json_str(r#"{"oneOf": [{"type": "integer"}, {"type": "null"}]}"#)
                .expect("oneOf");
        let mut cg = CompiledGrammar::new(
            GrammarState::from_json_schema(union_schema),
            vocab.clone(),
            vec![eos],
            32,
        );
        // At root of integer | null, neither `'n'` nor `'4'` is uniquely forced (no unsafe Jump-Forward)
        assert!(cg.forced_continuation().is_empty());
        let bs0 = cg.allow_bitset();
        assert!(bs0.is_allowed(b'4' as usize));
        assert!(bs0.is_allowed(b'-' as usize));
        assert!(bs0.is_allowed(b'n' as usize));
        assert!(!bs0.is_allowed(b'{' as usize));
        assert!(!bs0.is_allowed(eos as usize));
        // Entering `'n'` disambiguates to `null` -> Jump-Forward completes `"ull"` deterministically!
        assert!(cg.advance_token(b'n' as u32));
        let jf = cg.forced_continuation();
        let jf_bytes: Vec<u8> = jf
            .iter()
            .flat_map(|&id| vocab[id as usize].clone())
            .collect();
        assert_eq!(std::str::from_utf8(&jf_bytes).unwrap(), "ull");
        assert!(cg.is_accepting());
        assert!(cg.allow_bitset().is_allowed(eos as usize));
    }

    #[test]
    fn json_schema_local_ref_defs_pointer_red_to_green_817() {
        let accepts_schema = |s: &JsonSchema, payload: &str| -> bool {
            let mut st = GrammarState::from_json_schema(s.clone());
            for b in payload.bytes() {
                let Some(nxt) = st.advance_byte(b) else {
                    return false;
                };
                st = nxt;
            }
            st.is_accepting()
        };

        // 1. Real Red->Green #1: `#/$defs/Payload` inside OpenAI `response_format` (`strict: true`).
        // Before #817, `$ref` silently degraded to `AnyJsonObject`, wrongly accepting `{"wrong": 1}`!
        let rf_defs = r##"{
            "type": "json_schema",
            "json_schema": {
                "name": "payload_ref",
                "strict": true,
                "schema": {
                    "$defs": {
                        "Payload": {
                            "type": "object",
                            "properties": {
                                "ok": {"type": "boolean"}
                            },
                            "required": ["ok"]
                        }
                    },
                    "$ref": "#/$defs/Payload"
                }
            }
        }"##;
        let ResponseFormat::JsonSchema { schema, .. } =
            parse_response_format_str(rf_defs).expect("parse #/$defs/Payload response_format")
        else {
            panic!("expected JsonSchema");
        };
        assert!(
            accepts_schema(&schema, r#"{"ok": true}"#),
            "#/$defs/Payload must accept valid {{\"ok\": true}}"
        );
        assert!(
            !accepts_schema(&schema, r#"{"wrong": 1}"#),
            "#/$defs/Payload must NOT silently degrade to AnyJsonObject and accept {{\"wrong\": 1}}"
        );
        assert!(
            !accepts_schema(&schema, r#"{"ok": "yes"}"#),
            "#/$defs/Payload must reject wrong field type"
        );

        // 2. Array-index JSON Pointer (`#/$defs/result/oneOf/0`) + URI percent-decoding
        //    (`#/$defs/My%20Type`) + RFC 6901 `~0`/`~1` unescaping (`#/$defs/a~1b~0c`) + DAG reuse.
        let complex_ref = r##"{
            "$defs": {
                "result": {
                    "oneOf": [
                        {"type": "integer"},
                        {"type": "string", "enum": ["done", "fail"]}
                    ]
                },
                "My Type": {
                    "type": "string",
                    "enum": ["alpha", "beta"]
                },
                "a/b~c": {
                    "type": "boolean"
                }
            },
            "type": "object",
            "properties": {
                "code": {"$ref": "#/$defs/result/oneOf/0"},
                "status": {"$ref": "#/$defs/result/oneOf/1"},
                "kind1": {"$ref": "#/$defs/My%20Type"},
                "kind2": {"$ref": "#/$defs/My%20Type"},
                "flag": {"$ref": "#/$defs/a~1b~0c"}
            },
            "required": ["code", "status", "kind1", "kind2", "flag"],
            "additionalProperties": false
        }"##;
        let complex = JsonSchema::from_json_str(complex_ref).expect("parse complex $ref schema");
        assert!(accepts_schema(
            &complex,
            r#"{"code": 42, "status": "done", "kind1": "alpha", "kind2": "beta", "flag": true}"#
        ));
        assert!(
            !accepts_schema(
                &complex,
                r#"{"code": "42", "status": "done", "kind1": "alpha", "kind2": "beta", "flag": true}"#
            ),
            "array-indexed #/$defs/result/oneOf/0 must enforce integer"
        );
        assert!(
            !accepts_schema(
                &complex,
                r#"{"code": 42, "status": "done", "kind1": "gamma", "kind2": "beta", "flag": true}"#
            ),
            "URI-decoded #/$defs/My%20Type must enforce enum"
        );
        assert!(
            !accepts_schema(
                &complex,
                r#"{"code": 42, "status": "done", "kind1": "alpha", "kind2": "beta", "flag": 1}"#
            ),
            "RFC 6901 ~1/~0 unescaped #/$defs/a~1b~0c must enforce boolean"
        );

        // 3. Fail-closed errors (must return `Err`, NEVER silently degrade to `AnyJsonObject`):
        // 3a. Out-of-bounds array index
        let oob_arr = r##"{
            "$defs": {"result": {"oneOf": [{"type": "integer"}]}},
            "$ref": "#/$defs/result/oneOf/99"
        }"##;
        assert!(JsonSchema::from_json_str(oob_arr).is_err());

        // 3b. Leading-zero array index (`01`) is invalid per RFC 6901
        let leading_zero = r##"{
            "$defs": {"result": {"oneOf": [{"type": "integer"}, {"type": "string"}]}},
            "$ref": "#/$defs/result/oneOf/01"
        }"##;
        assert!(JsonSchema::from_json_str(leading_zero).is_err());

        // 3c. Missing definition
        let missing_def = r##"{"$defs": {}, "$ref": "#/$defs/DoesNotExist"}"##;
        assert!(JsonSchema::from_json_str(missing_def).is_err());

        // 3d. Direct & indirect cyclic `$ref` (including percent-encoded alias cycle)
        let direct_cycle = r##"{
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/Node"}},
                    "required": ["next"]
                }
            },
            "$ref": "#/$defs/Node"
        }"##;
        assert!(JsonSchema::from_json_str(direct_cycle).is_err());

        let indirect_cycle = r##"{
            "$defs": {
                "A": {"$ref": "#/$defs/B"},
                "B": {"$ref": "#/$defs/%41"}
            },
            "$ref": "#/$defs/A"
        }"##;
        assert!(JsonSchema::from_json_str(indirect_cycle).is_err());

        // 3e. Root self-reference `"#"`
        let root_cycle = r##"{"$ref": "#"}"##;
        assert!(JsonSchema::from_json_str(root_cycle).is_err());

        // 3f. External URI `$ref`
        let ext_uri = r##"{"$ref": "https://example.com/schema.json#/$defs/Foo"}"##;
        assert!(JsonSchema::from_json_str(ext_uri).is_err());

        // 3g. Malformed percent-encoding & invalid RFC 6901 `~2` escape
        let bad_pct = r##"{"$defs": {"x": {"type": "string"}}, "$ref": "#/$defs/%2"}"##;
        assert!(JsonSchema::from_json_str(bad_pct).is_err());
        let bad_tilde = r##"{"$defs": {"x": {"type": "string"}}, "$ref": "#/$defs/a~2b"}"##;
        assert!(JsonSchema::from_json_str(bad_tilde).is_err());

        // 3h. Non-string `$ref`
        let non_str_ref = r##"{"$ref": 123}"##;
        assert!(JsonSchema::from_json_str(non_str_ref).is_err());

        // 4. OpenAI HTTP Structured Output E2E (`parse_openai_generation_request`):
        //    valid local `$ref` compiles cleanly; unresolved / cyclic `$ref` rejects (HTTP 400).
        let ok_http = format!(
            r#"{{"model":"qwen4-35b-a3b","messages":[{{"role":"user","content":"hi"}}],"response_format":{rf_defs}}}"#
        );
        let parsed = crate::serving::parse_openai_generation_request(&ok_http, "qwen4-35b-a3b")
            .expect("valid $ref response_format must succeed");
        assert!(matches!(
            parsed.response_format,
            Some(ResponseFormat::JsonSchema { .. })
        ));

        let bad_http = r##"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":{"$defs":{"A":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"}}}}"##;
        assert!(
            crate::serving::parse_openai_generation_request(bad_http, "qwen4-35b-a3b").is_err(),
            "cyclic $ref in HTTP response_format must fail closed (HTTP 400)"
        );
    }

    #[test]
    fn red_green_942_walk_forced_spec_drafts_multi_span_cursor_alignment() {
        // Multi-span JSON schema `{"a": integer, "b": boolean, "c": integer}` with strictly unique
        // forced tokens (`count_allowed() == 1`, satisfying `forced_token_unique_equivalence`, #952):
        // - Initial state: only `{"a": ` allowed -> forced!
        // - After `7`: `7`, `9`, or `, "b": ` allowed -> non-forced draft `, "b": `!
        // - After `t`: only `rue` allowed -> forced!
        // - After `true`: only `, "c": ` allowed -> forced!
        let mut vocab: Vec<Vec<u8>> = vec![
            b"7".to_vec(),
            b"9".to_vec(),
            b"t".to_vec(),
            b"f".to_vec(),
            b"}".to_vec(),
        ];
        let tok_7 = 0u32;
        let tok_9 = 1u32;
        let tok_t = 2u32;
        let tok_open_a = vocab.len() as u32;
        vocab.push(b"{\"a\": ".to_vec());
        let tok_comma_b = vocab.len() as u32;
        vocab.push(b", \"b\": ".to_vec());
        let tok_comma_c = vocab.len() as u32;
        vocab.push(b", \"c\": ".to_vec());
        let tok_rue = vocab.len() as u32;
        vocab.push(b"rue".to_vec());
        let eos = vocab.len() as u32;
        vocab.push(Vec::new());

        let schema = JsonSchema::from_json_str(
            r#"{
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "boolean"},
                    "c": {"type": "integer"}
                },
                "required": ["a", "b", "c"],
                "additionalProperties": false
            }"#,
        )
        .expect("schema");
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab);
        let rf = ResponseFormat::JsonSchema {
            name: "multi_span".to_string(),
            schema,
        };
        let mut cg = CompiledGrammar::from_response_format_shared(&rf, &shared, vec![eos], 64)
            .expect("compiled grammar");
        // Verify initial forced token satisfies `hUnique` (`count_allowed() == 1`).
        assert_eq!(cg.allow_bitset().unique_allowed_token(), Some(tok_open_a));

        // 1. Drafter predicts across multiple strictly-unique forced spans (`{"a": `, `rue`, `, "c": `):
        //    `walk_forced_spec_drafts` MUST align the draft cursor across EVERY matching forced
        //    span (`di += span.len()`) instead of halting at the first forced span!
        let drafts = vec![
            tok_open_a,
            tok_7,
            tok_comma_b,
            tok_t,
            tok_rue,
            tok_comma_c,
            tok_9,
        ];
        let plan = cg.walk_forced_spec_drafts(&drafts, 7);
        assert_eq!(plan.tokens, drafts);
        assert_eq!(
            plan.is_forced,
            vec![true, false, false, false, true, true, false],
            "forced spans MUST be flagged is_forced=true while free draft tokens stay false"
        );
        // Must NOT have mutated `cg` during read-only planning!
        assert!(!cg.is_accepting());
        assert_eq!(plan.count_non_forced_drafted(), 4);
        assert_eq!(plan.count_non_forced_accepted(7), 4);
        assert_eq!(plan.count_non_forced_accepted(4), 3);
        assert_eq!(plan.count_non_forced_accepted(1), 0);

        // 2. Mismatch fallback: when draft diverges at a forced span (`t` -> forced `[rue, ", \"c\": "]`,
        //    but drafter wrote `tok_9`), the forced span is still spliced (`is_forced = true`)
        //    and drafting halts cleanly at the boundary!
        let mismatch_at_forced = vec![
            tok_open_a,
            tok_7,
            tok_comma_b,
            tok_t,
            tok_9, // diverges from forced `[tok_rue, tok_comma_c]`
            tok_7, // MUST NOT be consumed after mismatch!
        ];
        let plan_mm = cg.walk_forced_spec_drafts(&mismatch_at_forced, 7);
        assert_eq!(
            plan_mm.tokens,
            vec![tok_open_a, tok_7, tok_comma_b, tok_t, tok_rue, tok_comma_c,]
        );
        assert_eq!(
            plan_mm.is_forced,
            vec![true, false, false, false, true, true],
            "forced span `[rue, \", \\\"c\\\": \"]` MUST still be spliced, and drafting MUST halt at mismatch boundary"
        );

        // 3. Empty drafts still splice the initial unique forced span (`{"a": `)!
        let plan_empty = cg.walk_forced_spec_drafts(&[], 7);
        assert_eq!(plan_empty.tokens, vec![tok_open_a]);
        assert_eq!(plan_empty.is_forced, vec![true]);
        assert_eq!(plan_empty.count_non_forced_accepted(1), 0);
    }

    #[test]
    fn string_body_fast_bitset_matches_bruteforce_0ulp_942() {
        let schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"city":{"type":"string"},"country":{"type":"string"}},"required":["city","country"],"additionalProperties":false}"#,
        )
        .unwrap();
        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        vocab.push(b"Tokyo".to_vec());
        vocab.push(b"Tokyo\", \"country\": \"".to_vec());
        vocab.push(b"Tokyo\\nline".to_vec());
        vocab.push(b"Tokyo\\xbad".to_vec());
        vocab.push(b"Tokyo\nraw".to_vec());
        vocab.push(b"\", \"".to_vec());
        vocab.push(b"\"}\n".to_vec());
        vocab.push("東京".as_bytes().to_vec());
        vocab.push(Vec::new()); // special empty token
        let eos = vocab.len() as u32;
        vocab.push(Vec::new());

        let mut cg = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vocab.clone(),
            vec![eos],
            64,
        );
        // Advance into `"city": "` -> `Frame::StringBody { escaped: false }`
        for &b in b"{\"city\": \"" {
            assert!(cg.advance_token(b as u32));
        }
        assert!(cg.state().is_unescaped_string_body());

        let fast_bs = cg.allow_bitset().clone();
        let mut brute_bs = AllowBitset::new_empty(vocab.len());
        for (tid, bytes) in vocab.iter().enumerate() {
            if !bytes.is_empty() && cg.state().advance_bytes(bytes).is_some() {
                brute_bs.allow(tid);
            }
        }
        assert_eq!(
            fast_bs.as_u32_slice(),
            brute_bs.as_u32_slice(),
            "StringBody fast AllowBitset MUST be 100% bit-exact with brute-force scan"
        );
        // Verify persistent LRU cache hit via `allow_bitset_for_state`
        let st = cg.state().clone();
        let hits_before = cg.cache_hits;
        let cached_bs = cg.allow_bitset_for_state(&st, false).clone();
        assert_eq!(cg.cache_hits, hits_before + 1);
        assert_eq!(cached_bs.as_u32_slice(), brute_bs.as_u32_slice());
    }

    #[test]
    fn red_green_952_non_unique_forced_prefix_must_not_override_masked_argmax() {
        // Issue #952 exact Drift-Audit repro:
        // Both token 0 (`"{"`) and token 1 (`"{\"a\": "`) are valid prefixes of the unique forced
        // byte prefix `"{\"a\": "` -> `count_allowed() == 2`, `unique_allowed_token() == None`.
        // `forced_token_unique_equivalence`'s `hUnique` does NOT hold, so `walk_forced_spec_drafts`
        // MUST NOT force token 1 over token 0 (which has higher masked logit score 2.0 > 1.0)!
        let schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap();
        let mut g = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vec![
                b"{".to_vec(),
                b"{\"a\": ".to_vec(),
                b"1".to_vec(),
                b"}".to_vec(),
                vec![],
            ],
            vec![4],
            8,
        );
        let mut scores = [2.0f32, 1.0, 9.0, 8.0, 7.0];
        let bs = g.allow_bitset();
        bs.apply_to_logits(&mut scores);
        assert_eq!(bs.count_allowed(), 2);
        assert_eq!(bs.unique_allowed_token(), None);
        assert_eq!(
            scores,
            [
                2.0,
                1.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY
            ]
        );
        let plan = g.walk_forced_spec_drafts(&[0], 1);
        assert_eq!(
            (plan.tokens, plan.is_forced),
            (vec![0], vec![false]),
            "when count_allowed() > 1, walk_forced_spec_drafts MUST NOT force longest token 1 over draft 0 (#952)"
        );
    }

    #[test]
    fn literal_second_byte_index_matches_bruteforce_0ulp_957() {
        // Exhaustive #957 CPU equivalence check across trailing-space string (`"`), integer (`-0..9`),
        // boolean (`t`/`f`), multi-byte literals, duplicate byte IDs, boundary-crossing tokens, and EOS.
        let schema = JsonSchema::from_json_str(
            r#"{
                "type": "object",
                "properties": {
                    "s": {"type": "string"},
                    "n": {"type": "integer"},
                    "b": {"type": "boolean"}
                },
                "required": ["s", "n", "b"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();

        let mut vocab: Vec<Vec<u8>> = vec![
            b" ".to_vec(),
            b" ".to_vec(), // duplicate 1-byte ID for space!
            b" \"".to_vec(),
            b" \"Tokyo".to_vec(),
            b" \"Tokyo\", \"n\": ".to_vec(),
            b" \"bad\nctrl".to_vec(),
            b" 42".to_vec(),
            b" -7".to_vec(),
            b" -".to_vec(),
            b" true".to_vec(),
            b" false".to_vec(),
            b" t".to_vec(),
            b" xyz".to_vec(),
            b" \xff".to_vec(),
            b"{\"s\":".to_vec(),
            b"{\"s\": ".to_vec(),
            b"\", \"n\":".to_vec(),
            b", \"b\":".to_vec(),
            b"123".to_vec(),
            b"true".to_vec(),
            b"}".to_vec(),
            vec![], // control / empty
        ];
        // Add 256 ASCII/byte singletons + extra space-prefixed decoys
        for b in 0u8..=127u8 {
            vocab.push(vec![b]);
        }
        for i in 0u8..64u8 {
            vocab.push(vec![b' ', b'a' + (i % 26), b'0' + (i % 10)]);
        }
        let eos = vocab.len() as u32;
        vocab.push(Vec::new());

        let mut cg = CompiledGrammar::new(
            GrammarState::from_json_schema(schema),
            vocab.clone(),
            vec![eos],
            64,
        );
        let check_state_exact = |cg: &mut CompiledGrammar, label: &str| {
            let fast_bs = cg.allow_bitset().clone();
            let mut brute_bs = AllowBitset::new_empty(vocab.len());
            if cg.state().is_accepting() {
                brute_bs.allow(eos as usize);
            }
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && cg.state().advance_bytes(bytes).is_some() {
                    brute_bs.allow(tid);
                }
            }
            assert_eq!(
                fast_bs.as_u32_slice(),
                brute_bs.as_u32_slice(),
                "{label}: fast allow_bitset MUST match advance_bytes brute-force 0-ULP (#957)"
            );
            assert_eq!(
                cg.unique_allowed_token_in_state(cg.state(), cg.is_awaiting_control_opener()),
                brute_bs.unique_allowed_token(),
                "{label}: unique_allowed_token_in_state MUST match brute-force unique_allowed_token (#957)"
            );
        };

        // 1. Initial multi-byte literal `{"s": `
        check_state_exact(&mut cg, "init_literal");
        // 2. Trailing-space literal before string (`"`)
        assert!(cg.advance_token(14)); // `{"s":`
        check_state_exact(&mut cg, "trailing_space_before_string");
        // 3. Advance into string, close quote, reach trailing-space before integer (`-0..9`)
        assert!(cg.advance_token(3)); // ` "Tokyo`
        assert!(cg.advance_token(16)); // `", "n":`
        check_state_exact(&mut cg, "trailing_space_before_int");
        // 4. Advance integer, reach trailing-space before boolean (`t`/`f`)
        assert!(cg.advance_token(6)); // ` 42`
        assert!(cg.advance_token(17)); // `, "b":`
        check_state_exact(&mut cg, "trailing_space_before_bool");
        // 5. Advance boolean, close object, check accepting EOS state
        assert!(cg.advance_token(9)); // ` true`
        check_state_exact(&mut cg, "before_close_brace");
        assert!(cg.advance_token(20)); // `}`
        check_state_exact(&mut cg, "accepting_eos");
    }

    #[test]
    fn string_body_post_quote_suffix_grouping_0ulp_968() {
        // Exhaustive #968 equivalence test covering:
        // - quote followed by multiple delimiters (`", "`, `"}`, `"]`, `", \"b\": 1`)
        // - double/triple escapes (`\\"`, `\\\\"`, `\\\"`), invalid escape (`\\x`), trailing single `\`
        // - split UTF-8 multi-byte sequences (`東京`, raw lead/continuation bytes `0xE6`, `0x9D`, `0xB1`)
        // - duplicate token IDs with identical bytes (`count_allowed` and `hUnique` ID-exact)
        // - identical post-quote suffix evaluated under distinct parent states (mid-object, last-field, array)
        // - empty control tokens, EOS, `escaped=true` start state, and `Union`
        let schema = JsonSchema::from_json_str(
            r#"{
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "array", "items": {"type": "string"}},
                    "c": {"type": "string"}
                },
                "required": ["a", "b", "c"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();

        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        let extras: &[&[u8]] = &[
            b"Tokyo",
            b"Tokyo", // duplicate plain ID
            b"Tokyo\"",
            b"Paris\"",
            b"Tokyo\", ",
            b"Osaka\", ", // same suffix `, ` different prefix
            b"Tokyo\", \"b\": [",
            b"Osaka\", \"b\": [", // same suffix `, "b": [`
            b"Tokyo\", \"c\": \"",
            b"Tokyo\"}",
            b"Paris\"}",
            b"Tokyo\"]",
            b"Tokyo\"], \"c\": \"",
            b"foo\\\"bar",            // valid escaped quote staying in string
            b"foo\\\\\"bar",          // escaped backslash THEN closing quote (suffix `bar`)
            b"foo\\\\\", ",           // escaped backslash THEN closing quote + `, `
            b"foo\\\\\\\"",           // escaped backslash + escaped quote (stays in string)
            b"foo\\", // trailing single backslash (stays in string, ends escaped=true)
            b"bar\\", // second trailing single backslash
            b"foo\\n\\t\\/\\b\\f\\r", // all valid JSON escapes staying in string
            b"foo\\xbad", // invalid escape before close
            b"foo\\x\", ", // invalid escape before quote MUST stay rejected
            b"foo\nbar", // raw control char < 0x20
            b"foo\x1f\", ", // control char before quote MUST stay rejected
            "東京".as_bytes(),
            "東京\", ".as_bytes(),
            "東京\"}".as_bytes(),
            &[0xE6, 0x9D],             // split UTF-8 lead bytes
            &[0xB1, b'"', b',', b' '], // split UTF-8 continuation + close + `, `
            b"",                       // empty special token
        ];
        for e in extras {
            vocab.push(e.to_vec());
        }
        let eos = vocab.len() as u32;
        vocab.push(Vec::new());
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        assert!(shared.string_body_close_index_bytes() < 1024 * 1024);

        let verify_state_all_modes = |st: &GrammarState, label: &str| {
            let mut brute = AllowBitset::new_empty(vocab.len());
            if st.is_accepting() {
                brute.allow(eos as usize);
            }
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    brute.allow(tid);
                }
            }
            for mode in 0u8..=2u8 {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![eos], 16);
                cg.set_string_body_mode_968(mode);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    brute.as_u32_slice(),
                    "{label} mode={mode}: bitset mismatch vs brute-force (#968)"
                );
                assert_eq!(
                    got.count_allowed(),
                    brute.count_allowed(),
                    "{label} mode={mode}: count_allowed mismatch (#968)"
                );
                assert_eq!(
                    cg.unique_allowed_token_in_state(st, false),
                    brute.unique_allowed_token(),
                    "{label} mode={mode}: unique_allowed_token mismatch (#968)"
                );
            }
        };

        // 1. Mid-object string (`"a": "` -> parent expects `, "b": `)
        let st_a = GrammarState::from_json_schema(schema.clone())
            .advance_bytes(b"{\"a\": \"")
            .unwrap();
        assert!(st_a.is_unescaped_string_body());
        verify_state_all_modes(&st_a, "mid_object_string_a");

        // 2. Escaped string body (`"a": "foo\` -> `escaped=true`, must NOT take unescaped path)
        let st_a_esc = st_a.advance_bytes(b"foo\\").unwrap();
        assert!(!st_a_esc.is_unescaped_string_body());
        verify_state_all_modes(&st_a_esc, "escaped_string_a");

        // 3. Array element string (`"b": ["` -> parent expects `, ` or `]`)
        let st_arr = st_a.advance_bytes(b"x\", \"b\": [\"").unwrap();
        assert!(st_arr.is_unescaped_string_body());
        verify_state_all_modes(&st_arr, "array_item_string_b");

        // 4. Final object string (`"c": "` -> parent expects `}`)
        let st_c = st_arr.advance_bytes(b"y\"], \"c\": \"").unwrap();
        assert!(st_c.is_unescaped_string_body());
        verify_state_all_modes(&st_c, "final_object_string_c");

        // 5. Union containing string branch (must stay untouched by unescaped StringBody fast path)
        let union_schema =
            JsonSchema::from_json_str(r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#)
                .unwrap();
        let st_u = GrammarState::from_json_schema(union_schema);
        assert!(!st_u.is_unescaped_string_body());
        verify_state_all_modes(&st_u, "union_root");
    }

    #[test]
    fn string_body_escaped_strip_grouping_0ulp_986() {
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),               // 0: empty (must be rejected!)
            b"\"".to_vec(),             // 1: escaped quote -> StayInString (NOT close!)
            b"\\".to_vec(),             // 2: escaped backslash -> StayInString
            b"/".to_vec(),              // 3: escaped slash -> StayInString
            b"b".to_vec(),              // 4: \b
            b"f".to_vec(),              // 5: \f
            b"n".to_vec(),              // 6: \n
            b"r".to_vec(),              // 7: \r
            b"t".to_vec(),              // 8: \t
            b"u".to_vec(),              // 9: unsupported \u -> invalid
            b"u0041".to_vec(),          // 10: unsupported \u0041 -> invalid
            b"x".to_vec(),              // 11: invalid escape
            b"\"\"".to_vec(),           // 12: escaped quote + closing quote -> empty close
            b"\\\"".to_vec(),           // 13: escaped backslash + closing quote -> empty close
            b"n\"".to_vec(),            // 14: \n + closing quote -> empty close
            b"n\", \"".to_vec(),        // 15: \n + close + `, "`
            b"t\", \"".to_vec(),        // 16: \t + close + `, "` (same suffix as 15!)
            b"\"\", \"".to_vec(),       // 17: \" + close + `, "` (same suffix as 15!)
            b"\\\", \"".to_vec(),       // 18: \\ + close + `, "` (same suffix as 15!)
            b"n\"}".to_vec(),           // 19: \n + close + `}`
            b"r\"}".to_vec(),           // 20: \r + close + `}` (duplicate suffix)
            b"n\"], \"".to_vec(),       // 21: \n + close + `], "`
            b"n\\".to_vec(),            // 22: \n + trailing backslash (StayInString, escaped=true)
            b"n\\\\".to_vec(),          // 23: \n + double backslash (StayInString, escaped=false)
            b"n\\n\"".to_vec(),         // 24: \n + \n + close -> empty close
            b"n\\u0041\"".to_vec(),     // 25: \n + invalid \u -> InvalidPreClose
            b"n\x01\"".to_vec(),        // 26: \n + ctrl byte -> InvalidPreClose
            b"n\"bad".to_vec(),         // 27: \n + close + invalid parent suffix
            b"n\", \"b\": \"".to_vec(), // 28: \n + close + next key
            b"n".to_vec(),              // 29: duplicate byte string for `n` (distinct ID)
            vec![b'n', 0xE3, 0x81],     // 30: \n + partial UTF-8 bytes (>= 0x20)
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        assert!(shared.string_body_escaped_index_bytes() < 128 * 1024);
        assert!(shared.string_body_escaped_close_group_count() >= 4);

        let schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"string"}},"c":{"type":"string"}},"required":["a","b","c"]}"#,
        )
        .unwrap();

        let verify_escaped = |st: &GrammarState, label: &str| {
            assert!(st.is_escaped_string_body(), "{label} must be escaped");
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.can_accept_bytes(bytes) {
                    ref_mask.allow(tid);
                }
            }
            for enabled in [false, true] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_string_body_escaped_986(enabled);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} enabled={enabled} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(cg.unique_allowed_token_in_state(st, false), None);
            }
        };

        let st_a_esc = GrammarState::from_json_schema(schema)
            .advance_bytes(b"{\"a\": \"foo\\")
            .unwrap();
        verify_escaped(&st_a_esc, "mid_obj_a_escaped");

        let st_arr_esc = st_a_esc.advance_bytes(b"n\", \"b\": [\"bar\\").unwrap();
        verify_escaped(&st_arr_esc, "array_item_b_escaped");

        let st_c_esc = st_arr_esc.advance_bytes(b"t\"], \"c\": \"baz\\").unwrap();
        verify_escaped(&st_c_esc, "final_obj_c_escaped");

        // Verify #952 forced unique-token invariant when only 1 token matches in escaped=true
        let tiny_vocab = vec![b"x".to_vec(), b"n".to_vec()];
        let tiny_shared = SharedGrammarVocab::from_vocab_bytes(tiny_vocab);
        let cg_tiny = CompiledGrammar::with_shared_vocab(st_a_esc.clone(), &tiny_shared, vec![], 8);
        assert_eq!(
            cg_tiny.unique_allowed_token_in_state(&st_a_esc, false),
            Some(1)
        );
    }

    #[test]
    fn union_all_string_body_fast_mask_0ulp_988() {
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                       // 0: empty
            b"a".to_vec(),                      // 1: safe ASCII
            b"Street ".to_vec(),                // 2: safe multi-byte
            b"\\n".to_vec(),                    // 3: valid escape stay-in-string
            b"\\".to_vec(),                     // 4: trailing backslash stay-in-string
            b"\\u0041".to_vec(),                // 5: invalid escape
            b"\x07".to_vec(),                   // 6: invalid ctrl byte
            b"\"".to_vec(),                     // 7: bare closing quote
            b"foo\"".to_vec(),                  // 8: text + closing quote
            b"\", \"".to_vec(),                 // 9: close + `, "` (valid for all branches!)
            b"\", \"zip".to_vec(),              // 10: close + partial key branch 0
            b"\", \"zip\": \"".to_vec(),        // 11: close + full key branch 0
            b"\", \"country".to_vec(),          // 12: close + partial key branch 1 ONLY
            b"\", \"country\": \"".to_vec(),    // 13: close + full key branch 1 ONLY
            b"\", \"customs\": \"".to_vec(),    // 14: close + full key branch 3 ONLY
            b"\", \"region7\": \"".to_vec(),    // 15: close + full key branch 7 ONLY
            b"\", \"invalid\": \"".to_vec(),    // 16: close + key matching NO branch
            b"\"}".to_vec(), // 17: close + `}` (valid only when no more required keys)
            b"bar\", \"country\": \"".to_vec(), // 18: duplicate suffix of tid 13
            b"123".to_vec(), // 19: digits (for mixed string|integer control)
            b"null".to_vec(), // 20: null (for mixed string|null control)
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());

        let verify_union = |st: &GrammarState, expect_fast: bool, label: &str| {
            assert_eq!(
                st.is_union_all_unescaped_string_body(),
                expect_fast,
                "{label}: is_union_all_unescaped_string_body mismatch"
            );
            assert!(
                !st.is_unescaped_string_body(),
                "{label}: single-branch predicate must stay untouched for Union"
            );
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    ref_mask.allow(tid);
                }
            }
            for mode in [0u8, 1, 2] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_union_string_body_mode_988(mode);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} mode={mode} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(cg.unique_allowed_token_in_state(st, false), None);
            }
        };

        // 1. 2-branch anyOf sharing first string key "address", diverging on "zip" vs "country"
        let s2 = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"address":{"type":"string"},"zip":{"type":"string"}},"required":["address","zip"],"additionalProperties":false},
                {"type":"object","properties":{"address":{"type":"string"},"country":{"type":"string"}},"required":["address","country"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st2 = GrammarState::from_json_schema(s2)
            .advance_bytes(b"{\"address\": \"123 Main ")
            .unwrap();
        verify_union(&st2, true, "union_2branch");
        // Verify branch-1-only key (`", "country": "`) is allowed (no branch-0-only drop bug!)
        assert!(st2.advance_bytes(&vocab[13]).is_some());
        assert!(st2.advance_bytes(&vocab[16]).is_none());

        // 2. 4-branch and 8-branch anyOf
        let make_n_branch = |n: usize| {
            let branches: Vec<String> = (0..n)
                .map(|i| {
                    let k = match i {
                        0 => "zip".to_string(),
                        1 => "country".to_string(),
                        3 => "customs".to_string(),
                        7 => "region7".to_string(),
                        _ => format!("k{i}"),
                    };
                    format!(
                        r#"{{"type":"object","properties":{{"address":{{"type":"string"}},"{k}":{{"type":"string"}}}},"required":["address","{k}"],"additionalProperties":false}}"#
                    )
                })
                .collect();
            JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
        };
        let st4 = GrammarState::from_json_schema(make_n_branch(4))
            .advance_bytes(b"{\"address\": \"")
            .unwrap();
        verify_union(&st4, true, "union_4branch");
        let st8 = GrammarState::from_json_schema(make_n_branch(8))
            .advance_bytes(b"{\"address\": \"")
            .unwrap();
        verify_union(&st8, true, "union_8branch");

        // 3. Collapse-to-single-parent union: two real `anyOf` branches with distinct `ObjectFields`
        // schemas (`a: string` vs `a: string|integer`) remain a 2-branch `Union` while inside `"a"`,
        // then BOTH normalize to the exact same single `[Literal("}")]` parent upon closing `"`!
        let s_collapse = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false},
                {"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["a"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_collapse = GrammarState::from_json_schema(s_collapse)
            .advance_bytes(b"{\"a\": \"")
            .unwrap();
        assert!(matches!(
            st_collapse.stack.as_slice(),
            [Frame::Union(bs)] if bs.len() == 2
        ));
        assert!(!matches!(
            st_collapse.advance_byte(b'"').unwrap().stack.as_slice(),
            [Frame::Union(_)]
        ));
        verify_union(&st_collapse, true, "union_collapse_to_single_parent");

        // Also check close-brace-or-continue union (`}` vs `, "zip": `)
        let s_close_or_cont = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"address":{"type":"string"}},"required":["address"],"additionalProperties":false},
                {"type":"object","properties":{"address":{"type":"string"},"zip":{"type":"string"}},"required":["address","zip"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_close_brace = GrammarState::from_json_schema(s_close_or_cont)
            .advance_bytes(b"{\"address\": \"")
            .unwrap();
        verify_union(&st_close_brace, true, "union_close_or_continue");

        // 4. Alternating distinct-parent Union states in the SAME CompiledGrammar LRU cache
        let mut cg_lru = CompiledGrammar::with_shared_vocab(st2.clone(), &shared, vec![0], 16);
        let m2_first = cg_lru.allow_bitset_for_state(&st2, false).clone();
        let m4_first = cg_lru.allow_bitset_for_state(&st4, false).clone();
        let m8_first = cg_lru.allow_bitset_for_state(&st8, false).clone();
        let m2_again = cg_lru.allow_bitset_for_state(&st2, false).clone();
        let m4_again = cg_lru.allow_bitset_for_state(&st4, false).clone();
        assert_eq!(m2_first.as_u32_slice(), m2_again.as_u32_slice());
        assert_eq!(m4_first.as_u32_slice(), m4_again.as_u32_slice());
        assert_ne!(m2_first.as_u32_slice(), m4_first.as_u32_slice());
        assert_ne!(m4_first.as_u32_slice(), m8_first.as_u32_slice());

        // 5. Mixed-type controls MUST NOT enter union-all-StringBody fast path
        let s_mixed =
            JsonSchema::from_json_str(r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#)
                .unwrap();
        let st_mixed = GrammarState::from_json_schema(s_mixed);
        verify_union(&st_mixed, false, "mixed_string_or_int");
        let st_esc_union = st2.advance_byte(b'\\').unwrap();
        assert!(
            !st_esc_union.is_union_all_unescaped_string_body(),
            "escaped=true union must NOT enter #988 unescaped fast path"
        );
    }

    #[test]
    fn union_shared_one_byte_literal_fast_mask_0ulp_1002() {
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                            // 0: empty
            b" ".to_vec(),                           // 1: bare space
            b" ".to_vec(),                           // 2: duplicate bare space ID (must preserve!)
            b" \"".to_vec(),                         // 3: space + quote
            b" \"123 Main".to_vec(),                 // 4: space + quote + string body
            b" \"a\", \"zip\": \"1\"".to_vec(),      // 5: branch 0 only
            b" \"a\", \"country\": \"JP\"".to_vec(), // 6: branch 1 only
            b" \"a\", \"region7\": \"X\"".to_vec(),  // 7: branch 7 only
            b" \"a\", \"bad\": \"X\"".to_vec(),      // 8: invalid key
            b" 42".to_vec(),                         // 9: integer branch
            b" null".to_vec(),                       // 10: null branch
            b" true".to_vec(),                       // 11: bool branch
            b" false".to_vec(),                      // 12: bool branch
            b" trull".to_vec(),                      // 13: cross-branch hop trap (`t` vs `null`)
            b" \"bad\x07\"".to_vec(),                // 14: invalid ctrl byte after quote
            b"\"".to_vec(),                          // 15: wrong first byte
            b"a".to_vec(),                           // 16: wrong first byte
            b" \"a\"}".to_vec(),                     // 17: close-brace after string
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());

        let verify_lit_union = |st: &GrammarState, expect_b0: Option<u8>, label: &str| {
            assert_eq!(
                st.union_shared_one_byte_literal(),
                expect_b0,
                "{label}: union_shared_one_byte_literal mismatch"
            );
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            let mut ref_unique: Option<u32> = None;
            let mut ref_multi = false;
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    ref_mask.allow(tid);
                    if ref_unique.is_some() {
                        ref_multi = true;
                    } else {
                        ref_unique = Some(tid as u32);
                    }
                }
            }
            let want_unique = if ref_multi { None } else { ref_unique };
            for mode in [0u8, 1, 2] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_union_one_byte_literal_mode_1002(mode);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} mode={mode} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(
                    cg.unique_allowed_token_in_state(st, false),
                    want_unique,
                    "{label} mode={mode} hUnique mismatch"
                );
            }
        };

        // 1. 2-branch, 4-branch, 8-branch shipping anyOf paused right after `{"address":`
        let make_n_branch = |n: usize| {
            let branches: Vec<String> = (0..n)
                .map(|i| {
                    let k = match i {
                        0 => "zip".to_string(),
                        1 => "country".to_string(),
                        7 => "region7".to_string(),
                        _ => format!("k{i}"),
                    };
                    format!(
                        r#"{{"type":"object","properties":{{"address":{{"type":"string"}},"{k}":{{"type":"string"}}}},"required":["address","{k}"],"additionalProperties":false}}"#
                    )
                })
                .collect();
            JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
        };
        for (n, label) in [(2, "2branch"), (4, "4branch"), (8, "8branch")] {
            let st = GrammarState::from_json_schema(make_n_branch(n))
                .advance_bytes(b"{\"address\":")
                .unwrap();
            verify_lit_union(&st, Some(b' '), label);
        }

        // 2. Divergent value types after shared `: ` (`string` vs `integer` vs `null` vs `boolean`)
        let s_types = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"v":{"type":"string"},"a":{"type":"integer"}},"required":["v","a"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"integer"},"b":{"type":"integer"}},"required":["v","b"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"null"},"c":{"type":"integer"}},"required":["v","c"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"boolean"},"d":{"type":"integer"}},"required":["v","d"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_types = GrammarState::from_json_schema(s_types)
            .advance_bytes(b"{\"v\":")
            .unwrap();
        verify_lit_union(&st_types, Some(b' '), "mixed_post_types");

        // 3. Collapse-to-single-parent after consuming shared `b' '`
        let s_collapse = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false},
                {"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["a"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_col = GrammarState::from_json_schema(s_collapse)
            .advance_bytes(b"{\"a\":")
            .unwrap();
        verify_lit_union(&st_col, Some(b' '), "collapse_after_space");

        // 4. Strictly unique allowed token (`hUnique == Some(1)`) when only 1 token ID matches
        let vocab_uniq: Vec<Vec<u8>> = vec![b"".to_vec(), b" ".to_vec(), b"x".to_vec()];
        let shared_uniq = SharedGrammarVocab::from_vocab_bytes(vocab_uniq);
        let st2 = GrammarState::from_json_schema(make_n_branch(2))
            .advance_bytes(b"{\"address\":")
            .unwrap();
        for mode in [0u8, 1, 2] {
            let mut cg = CompiledGrammar::with_shared_vocab(st2.clone(), &shared_uniq, vec![0], 16);
            cg.set_union_one_byte_literal_mode_1002(mode);
            assert_eq!(cg.unique_allowed_token_in_state(&st2, false), Some(1));
        }

        // 5. Non-trigger controls: rem.len() > 1 (`{"address"`), different key names (`{"`)
        let st_rem2 = GrammarState::from_json_schema(make_n_branch(2))
            .advance_bytes(b"{\"address\"")
            .unwrap();
        verify_lit_union(&st_rem2, None, "rem_len_2_control");
        let s_diff_key = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"alpha":{"type":"string"}},"required":["alpha"],"additionalProperties":false},
                {"type":"object","properties":{"beta":{"type":"string"}},"required":["beta"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_diff = GrammarState::from_json_schema(s_diff_key)
            .advance_bytes(b"{\"")
            .unwrap();
        verify_lit_union(&st_diff, None, "diff_first_byte_control");
    }

    #[test]
    fn any_json_obj_relative_depth_fast_mask_0ulp_987() {
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),               // 0: empty (must be rejected)
            b"a".to_vec(),              // 1: plain ASCII
            b"\"".to_vec(),             // 2: quote toggling in_str
            b"\\".to_vec(),             // 3: backslash
            b"\\\\".to_vec(),           // 4: double backslash
            b"\\\\\"".to_vec(),         // 5: double backslash + quote (leaves string!)
            b"\\\"}".to_vec(),          // 6: escaped quote + `}` (stays in string if in_str)
            b"{".to_vec(),              // 7: open brace (+1)
            b"}".to_vec(),              // 8: close brace on LAST byte (always allowed for d>=1!)
            b"{}".to_vec(),             // 9: balanced +1/-1 (rel_depth=0)
            b"}}".to_vec(), // 10: -1 before last byte (rejected at root d=1, allowed d>=2!)
            b"}]".to_vec(), // 11: close obj + close array (allowed at arr d=1 & root d>=2, rejected at root d=1!)
            b"}, ".to_vec(), // 12: close obj + `, ` (allowed at arr d=1 & root d>=2, rejected at root d=1!)
            b"}, {".to_vec(), // 13: close obj + next array item
            b"\"}".to_vec(), // 14: close str + close obj on LAST byte (always allowed from in_str!)
            b"\"}]".to_vec(), // 15: close str + close obj + `]` (recheck from in_str!)
            b"\"\x01".to_vec(), // 16: close str + ctrl byte (valid outside str, invalid if starts outside str!)
            b"\x01".to_vec(), // 17: ctrl byte (allowed out_of_str & in_str_esc, rejected in_str_unesc!)
            b"\n".to_vec(), // 18: newline (allowed out_of_str & in_str_esc, rejected in_str_unesc!)
            b"\"}\x01".to_vec(), // 19: quote + `}` + ctrl byte
            b"}\"".to_vec(), // 20: close obj + quote (recheck!)
            b"}\"\x01".to_vec(), // 21: close obj + quote + ctrl byte (invalid at d>=2, rejected at root d=1!)
            b"n\"}".to_vec(),    // 22: escaped byte + close str + close obj on LAST byte
            b"n\"}]".to_vec(), // 23: escaped byte + close str + close obj + `]` (recheck from esc!)
            b"\"{\"a\": 1}\"".to_vec(), // 24: braces inside string literal
            vec![0xE3, 0x81],  // 25: split UTF-8 bytes (>= 0x20)
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        assert!(shared.any_json_obj_index_bytes() < 256 * 1024);

        let verify_state = |st: &GrammarState, expect_mode: Option<usize>, label: &str| {
            assert_eq!(st.any_json_obj_mode(), expect_mode, "{label} mode mismatch");
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    ref_mask.allow(tid);
                }
            }
            for enabled in [false, true] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_any_json_obj_fast_987(enabled);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} enabled={enabled} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(cg.unique_allowed_token_in_state(st, false), None);
            }
        };

        // 1. Top-level AnyJsonObject at depths 1, 2, 3, 8 across all 3 modes
        let root = GrammarState::from_json_schema(JsonSchema::AnyJsonObject);
        verify_state(&root.advance_bytes(b"{").unwrap(), Some(0), "root_d1_out");
        verify_state(
            &root.advance_bytes(b"{\"k\": \"").unwrap(),
            Some(1),
            "root_d1_str",
        );
        verify_state(
            &root.advance_bytes(b"{\"k\": \"\\").unwrap(),
            Some(2),
            "root_d1_esc",
        );
        verify_state(
            &root.advance_bytes(b"{\"a\":{").unwrap(),
            Some(0),
            "root_d2_out",
        );
        verify_state(
            &root.advance_bytes(b"{\"a\":{\"k\":\"").unwrap(),
            Some(1),
            "root_d2_str",
        );
        verify_state(
            &root.advance_bytes(b"{\"a\":{\"k\":\"\\").unwrap(),
            Some(2),
            "root_d2_esc",
        );
        verify_state(
            &root.advance_bytes(b"{\"a\":{\"b\":{").unwrap(),
            Some(0),
            "root_d3_out",
        );
        verify_state(
            &root
                .advance_bytes(b"{\"1\":{\"2\":{\"3\":{\"4\":{\"5\":{\"6\":{\"7\":{")
                .unwrap(),
            Some(0),
            "root_d8_out",
        );

        // 2. AnyJsonObject inside an array (`[{...}]`) where `}]` and `}, {` are valid at depth=1!
        let arr_schema =
            JsonSchema::from_json_str(r#"{"type":"array","items":{"type":"object"}}"#).unwrap();
        let arr = GrammarState::from_json_schema(arr_schema);
        let arr_d1 = arr.advance_bytes(b"[{").unwrap();
        let arr_d2 = arr.advance_bytes(b"[{\"x\":{").unwrap();
        verify_state(&arr_d1, Some(0), "arr_d1_out");
        verify_state(
            &arr_d1.advance_bytes(b"\"a\": \"").unwrap(),
            Some(1),
            "arr_d1_str",
        );
        verify_state(
            &arr_d1.advance_bytes(b"\"a\": \"\\").unwrap(),
            Some(2),
            "arr_d1_esc",
        );
        verify_state(&arr_d2, Some(0), "arr_d2_out");
        // Confirm `}]` (tid 11) is allowed in arr_d1 and rejected in root_d1
        let root_d1 = root.advance_bytes(b"{").unwrap();
        assert!(arr_d1.advance_bytes(&vocab[11]).is_some());
        assert!(root_d1.advance_bytes(&vocab[11]).is_none());

        // 3. Non-strict object (`additionalProperties: true`) entering AnyJsonObj
        let ns_schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"id":{"type":"string"}},"required":["id"],"additionalProperties":true}"#,
        )
        .unwrap();
        let ns_st = GrammarState::from_json_schema(ns_schema)
            .advance_bytes(b"{\"id\": \"x\",")
            .unwrap();
        verify_state(&ns_st, Some(0), "nonstrict_extra_d1_out");

        // 4. Tiny vocab #952 unique_allowed_token_in_state invariant
        let tiny_vocab = vec![b"\x01".to_vec(), b"a".to_vec()];
        let tiny_shared = SharedGrammarVocab::from_vocab_bytes(tiny_vocab);
        let st_d1_str = root.advance_bytes(b"{\"k\": \"").unwrap();
        let cg_tiny =
            CompiledGrammar::with_shared_vocab(st_d1_str.clone(), &tiny_shared, vec![], 8);
        assert_eq!(
            cg_tiny.unique_allowed_token_in_state(&st_d1_str, false),
            Some(1)
        );
    }

    #[test]
    fn union_shared_multi_byte_literal_fast_mask_0ulp_1018() {
        let mut vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                  // 0: EOS / empty (must be rejected unless accepting)
            b"\"".to_vec(),                // 1: len-1 quote
            b"\"".to_vec(),                // 2: duplicate len-1 quote (must preserve both!)
            b"\"a".to_vec(),               // 3: short prefix len-2
            b"\"addr".to_vec(),            // 4: short prefix
            b"\"addr".to_vec(),            // 5: duplicate short prefix
            b"\"address\"".to_vec(),       // 6: short prefix up to closing quote
            b"\"address\": ".to_vec(),     // 7: exact match from `{`
            b"\"address\": \"".to_vec(),   // 8: crossing into string
            b"\"address\": \"1".to_vec(),  // 9: crossing into string + digit
            b"\"address\": 1".to_vec(),    // 10: crossing into integer
            b"\"address\": 1\"".to_vec(), // 11: cross-branch trap (int digit + string quote -> MUST reject!)
            b"\"address\": null".to_vec(), // 12: crossing into null
            b"\"address\": true".to_vec(), // 13: crossing into bool
            b"\"address\": [".to_vec(),   // 14: crossing into disallowed `[`
            b"\"addresX".to_vec(),        // 15: mismatch at byte 7
            b"\"x".to_vec(),              // 16: mismatch at byte 1
            b"a".to_vec(),                // 17: len-1 `a`
            b"ad".to_vec(),               // 18: prefix from `{"`
            b"address".to_vec(),          // 19: prefix from `{"`
            b"address\": ".to_vec(),      // 20: exact match from `{"`
            b"address\": \"".to_vec(),    // 21: crossing from `{"`
            b"address\": 42".to_vec(),    // 22: crossing int from `{"`
            b"address\": \"a\", \"zip\"".to_vec(), // 23: deep crossing into branch 0 only
            b"address\": \"a\", \"country\"".to_vec(), // 24: deep crossing into branch 1 only
            b"address\": \"a\", \"bogus\"".to_vec(), // 25: deep crossing into NO branch
            b"ess\": ".to_vec(),          // 26: exact from `{"addr`
            b"ess\": \"".to_vec(),        // 27: crossing from `{"addr`
            b":".to_vec(),                // 28: len-1 `:`
            b": ".to_vec(),               // 29: exact from `{"address"`
            b": \"".to_vec(),             // 30: crossing from `{"address"`
            b": 1".to_vec(),              // 31: crossing int from `{"address"`
            b": 1\"".to_vec(),            // 32: cross-branch trap from `{"address"`
            b": \"1\", \"z".to_vec(),     // 33: crossing branch 0
            b" ".to_vec(),                // 34: len-1 space
            b"{\"".to_vec(),              // 35: brace + quote
            b"{\"address\": ".to_vec(),   // 36: full key
            b"\"v\": \"x\"".to_vec(),     // 37: short key crossing string
            b"\"v\": 12".to_vec(),        // 38: short key crossing int
            b"\"v\": 12\"".to_vec(),      // 39: cross-branch trap (`12` int then `"`!)
            b"\"v\": null".to_vec(),      // 40: crossing null
            b"\"v\": true".to_vec(),      // 41: crossing bool
            b"\"v\": true, \"d\"".to_vec(), // 42: branch 3 only
            b"\"v\": true, \"a\"".to_vec(), // 43: cross-branch trap (bool from br3 + key `a` from br0!)
            "\"\u{4F4F}".as_bytes().to_vec(), // 44: UTF-8 multi-byte prefix
            "\"\u{4F4F}\u{6240}\": ".as_bytes().to_vec(), // 45: UTF-8 exact
            "\"\u{4F4F}\u{6240}\": \"".as_bytes().to_vec(), // 46: UTF-8 crossing
            vec![0xE4],                     // 47: 1-byte UTF-8 lead byte
            vec![0xE4, 0xBD],               // 48: 2-byte UTF-8 prefix
        ];
        // Pad `b'"'` bucket above `SECOND_BYTE_INDEX_MIN_BUCKET` (`2048`) to exercise Arm C's
        // `second_byte_index` path while keeping `b'a'` / `b':'` unindexed (< 2048) to exercise
        // the unindexed fallback path in the exact same test!
        for i in 0..2100u32 {
            let b1 = (0x21 + (i % 90)) as u8;
            let b2 = (0x21 + ((i / 90) % 90)) as u8;
            vocab.push(vec![b'"', b1, b2]);
        }
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        assert!(shared.second_byte_index[b'"' as usize].is_some());
        assert!(shared.second_byte_index[b'a' as usize].is_none());
        assert!(shared.second_byte_index[b':' as usize].is_none());

        let verify_multi = |st: &GrammarState, expect_rem: Option<&[u8]>, label: &str| {
            assert_eq!(
                st.union_shared_multi_byte_literal().map(|(_, r)| r),
                expect_rem,
                "{label}: union_shared_multi_byte_literal mismatch"
            );
            let mut ref_mask = AllowBitset::new_empty(vocab.len());
            let mut ref_unique: Option<u32> = None;
            let mut ref_multi = false;
            for (tid, bytes) in vocab.iter().enumerate() {
                if !bytes.is_empty() && st.advance_bytes(bytes).is_some() {
                    ref_mask.allow(tid);
                    if ref_unique.is_some() {
                        ref_multi = true;
                    } else {
                        ref_unique = Some(tid as u32);
                    }
                }
            }
            let want_unique = if ref_multi { None } else { ref_unique };
            for mode in [0u8, 1, 2] {
                let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![0], 32);
                cg.set_union_multi_byte_literal_mode_1018(mode);
                let got = cg.allow_bitset_for_state(st, false).clone();
                assert_eq!(
                    got.as_u32_slice(),
                    ref_mask.as_u32_slice(),
                    "{label} mode={mode} bitset mismatch"
                );
                assert_eq!(got.count_allowed(), ref_mask.count_allowed());
                assert_eq!(
                    cg.unique_allowed_token_in_state(st, false),
                    want_unique,
                    "{label} mode={mode} hUnique mismatch"
                );
            }
        };

        let make_n_branch = |n: usize| {
            let branches: Vec<String> = (0..n)
                .map(|i| {
                    let k = match i {
                        0 => "zip".to_string(),
                        1 => "country".to_string(),
                        7 => "region7".to_string(),
                        _ => format!("k{i}"),
                    };
                    format!(
                        r#"{{"type":"object","properties":{{"address":{{"type":"string"}},"{k}":{{"type":"string"}}}},"required":["address","{k}"],"additionalProperties":false}}"#
                    )
                })
                .collect();
            JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
        };

        // 1. 2/4/8-branch shipping anyOf across indexed (`"`) and unindexed (`a`, `e`, `:`) states
        for (n, tag) in [(2, "2br"), (4, "4br"), (8, "8br")] {
            let root = GrammarState::from_json_schema(make_n_branch(n));
            verify_multi(
                &root.advance_bytes(b"{").unwrap(),
                Some(b"\"address\": "),
                &format!("{tag}_after_brace"),
            );
            verify_multi(
                &root.advance_bytes(b"{\"").unwrap(),
                Some(b"address\": "),
                &format!("{tag}_after_quote"),
            );
            verify_multi(
                &root.advance_bytes(b"{\"addr").unwrap(),
                Some(b"ess\": "),
                &format!("{tag}_mid_key"),
            );
            verify_multi(
                &root.advance_bytes(b"{\"address\"").unwrap(),
                Some(b": "),
                &format!("{tag}_colon_space"),
            );
            // Control: len-1 remainder (`b" "`) must NOT trigger multi-byte path
            verify_multi(
                &root.advance_bytes(b"{\"address\":").unwrap(),
                None,
                &format!("{tag}_rem1_ctrl"),
            );
            // Shared diverging-key prefix after closing `"address"` string: `", \""` and `" \""`!
            verify_multi(
                &root.advance_bytes(b"{\"address\": \"123 Main\"").unwrap(),
                Some(b", \""),
                &format!("{tag}_post_addr_comma_space_quote"),
            );
            verify_multi(
                &root.advance_bytes(b"{\"address\": \"123 Main\",").unwrap(),
                Some(b" \""),
                &format!("{tag}_post_addr_space_quote"),
            );
        }

        // 2. Divergent value types + cross-branch trap (`true` from br3 + `"a"` from br0)
        let s_types = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"v":{"type":"string"},"a":{"type":"integer"}},"required":["v","a"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"integer"},"b":{"type":"integer"}},"required":["v","b"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"null"},"c":{"type":"integer"}},"required":["v","c"],"additionalProperties":false},
                {"type":"object","properties":{"v":{"type":"boolean"},"d":{"type":"integer"}},"required":["v","d"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_types = GrammarState::from_json_schema(s_types)
            .advance_bytes(b"{")
            .unwrap();
        verify_multi(&st_types, Some(b"\"v\": "), "mixed_post_cross_branch");
        assert!(st_types.advance_bytes(&vocab[42]).is_some());
        assert!(st_types.advance_bytes(&vocab[43]).is_none());

        // 3. Multi-byte UTF-8 shared literal key
        let s_utf8 = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"住所":{"type":"string"},"a":{"type":"integer"}},"required":["住所","a"],"additionalProperties":false},
                {"type":"object","properties":{"住所":{"type":"string"},"b":{"type":"integer"}},"required":["住所","b"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_utf8 = GrammarState::from_json_schema(s_utf8)
            .advance_bytes(b"{")
            .unwrap();
        verify_multi(
            &st_utf8,
            Some("\"\u{4F4F}\u{6240}\": ".as_bytes()),
            "utf8_shared_key",
        );

        // 4. Unique forced token (`hUnique`) on both unindexed & indexed vocabs + control opener
        let mut uniq_vocab = vec![b"".to_vec(), b"\"address\": ".to_vec(), b"z".to_vec()];
        for i in 0..2060u32 {
            uniq_vocab.push(vec![b'"', b'Z', (0x21 + (i % 90)) as u8]);
        }
        let shared_uniq = SharedGrammarVocab::from_vocab_bytes(uniq_vocab);
        assert!(shared_uniq.second_byte_index[b'"' as usize].is_some());
        let st2 = GrammarState::from_json_schema(make_n_branch(2))
            .advance_bytes(b"{")
            .unwrap();
        for mode in [0u8, 1, 2] {
            let mut cg = CompiledGrammar::with_shared_vocab(st2.clone(), &shared_uniq, vec![0], 16);
            cg.set_union_multi_byte_literal_mode_1018(mode);
            assert_eq!(cg.unique_allowed_token_in_state(&st2, false), Some(1));
            // Control opener must override normal grammar state
            let cg_ctrl = cg.with_control_opener(2, st2.clone());
            assert_eq!(cg_ctrl.unique_allowed_token_in_state(&st2, true), Some(2));
        }

        // 5. Non-trigger controls: different key names (`{"`)
        let s_diff = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"alpha":{"type":"string"}},"required":["alpha"],"additionalProperties":false},
                {"type":"object","properties":{"beta":{"type":"string"}},"required":["beta"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_diff = GrammarState::from_json_schema(s_diff)
            .advance_bytes(b"{\"")
            .unwrap();
        verify_multi(&st_diff, None, "diff_key_control");
    }

    #[test]
    fn union_mixed_string_body_complement_0ulp_1033() {
        let make_schema = |reversed: bool, extra_branches: usize| -> JsonSchema {
            let mut branches = Vec::new();
            let free = r#"{"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"],"additionalProperties":false}"#.to_string();
            let sea_air = r#"{"type":"object","properties":{"mode":{"enum":["SEA","AIR"]},"port":{"type":"string"}},"required":["mode","port"],"additionalProperties":false}"#.to_string();
            if reversed {
                branches.push(sea_air);
                branches.push(free);
            } else {
                branches.push(free);
                branches.push(sea_air);
            }
            let extra_specs = [
                ("RAIL", "station"),
                ("ROAD", "depot"),
                ("PIPE", "valve"),
                ("DRONE", "pad"),
                ("BARGE", "dock"),
                ("COURIER", "hub"),
            ];
            for (tag, key) in extra_specs.iter().take(extra_branches) {
                branches.push(format!(
                    r#"{{"type":"object","properties":{{"mode":{{"enum":["{tag}"]}},"{key}":{{"type":"string"}}}},"required":["mode","{key}"],"additionalProperties":false}}"#
                ));
            }
            JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
        };

        // Rich synthetic vocab exercising:
        // - empty & EOS tokens, control bytes (<0x20),
        // - duplicate token IDs with identical bytes,
        // - quote-crossing tokens (`SEA",`, `AIR",`, `X",`, `",`, `"}`, `SEA"}`, `SEA", "port": "`),
        // - escape sequences (`\n`, `\"`, `\x`, `\\"`),
        // - tail word padding (`n_vocab % 32 != 0`).
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                        // 0: empty (EOS)
            b"S".to_vec(),                       // 1
            b"SE".to_vec(),                      // 2
            b"SEA".to_vec(),                     // 3
            b"SEA\"".to_vec(),                   // 4
            b"SEA\",".to_vec(), // 5: rejected by free-text (`}`), accepted by enum!
            b"SEA\",".to_vec(), // 6: duplicate ID of #5
            b"SEA\"}".to_vec(), // 7: accepted by free-text, rejected by enum
            b"SEA\", \"port\": \"".to_vec(), // 8: crossing into enum's next key
            b"AIR\",".to_vec(), // 9: accepted by enum only
            b"X\",".to_vec(),   // 10: counterexample — rejected by BOTH free-text & enum!
            b"X\"}".to_vec(),   // 11: accepted by free-text only
            b"\",".to_vec(),    // 12: accepted after SEA/AIR by enum only
            b"\"}".to_vec(),    // 13: accepted by free-text only
            b"\"".to_vec(),     // 14
            b"\\n".to_vec(),    // 15: valid escape in free-text
            b"\\\"".to_vec(),   // 16: escaped quote
            b"\\x".to_vec(),    // 17: invalid escape
            b"\\\\\"".to_vec(), // 18: escaped backslash then closing quote
            b"\\\\\",".to_vec(), // 19: rejected by both
            b"\\\\\"}".to_vec(), // 20: accepted by free-text
            b"\x01".to_vec(),   // 21: control byte
            b"A".to_vec(),      // 22
            b"AI".to_vec(),     // 23
            b"AIR".to_vec(),    // 24
            b"R".to_vec(),      // 25
            b"RAIL\",".to_vec(), // 26: 3rd+ branch enum crossing
            b"RAIL\", \"station\": \"".to_vec(), // 27
            b"hello".to_vec(),  // 28
            b"hello\"}".to_vec(), // 29
            b"hello\",".to_vec(), // 30
            b"E".to_vec(),      // 31
            b"EA\",".to_vec(),  // 32: word 1 bit 0 (tests multi-word & non-32-aligned tail!)
            b"EA\"}".to_vec(),  // 33: word 1 bit 1
            b"A\",".to_vec(),   // 34: word 1 bit 2 (accepted after "SE" by enum only!)
            b"IR\",".to_vec(),  // 35: word 1 bit 3 (accepted after "A" by enum only!)
        ];
        assert_ne!(vocab.len() % 32, 0);
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());

        let assert_exact_parity = |state: &GrammarState, expect_trigger: bool, tag: &str| {
            assert_eq!(
                state
                    .union_mixed_unescaped_string_body_and_literals()
                    .is_some(),
                expect_trigger,
                "{tag}: unexpected trigger status"
            );
            let mut cg_ref =
                CompiledGrammar::with_shared_vocab(state.clone(), &shared, vec![0], 32);
            cg_ref.set_union_mixed_string_body_enabled_1033(false);
            let mut cg_fast =
                CompiledGrammar::with_shared_vocab(state.clone(), &shared, vec![0], 32);
            cg_fast.set_union_mixed_string_body_enabled_1033(true);

            let bs_ref = cg_ref.allow_bitset_for_state(state, false).clone();
            let bs_fast = cg_fast.allow_bitset_for_state(state, false).clone();
            assert_eq!(
                bs_fast.as_u32_slice(),
                bs_ref.as_u32_slice(),
                "{tag}: bitset words mismatch"
            );
            assert_eq!(
                bs_fast.count_allowed(),
                bs_ref.count_allowed(),
                "{tag}: count_allowed mismatch"
            );
            assert_eq!(
                cg_fast.unique_allowed_token_in_state(state, false),
                cg_ref.unique_allowed_token_in_state(state, false),
                "{tag}: hUnique mismatch"
            );
            // Independent brute-force `advance_bytes` oracle over every non-empty token
            for (tid, bytes) in vocab.iter().enumerate() {
                let oracle_ok = if bytes.is_empty() {
                    state.is_accepting() && tid == 0
                } else {
                    state.advance_bytes(bytes).is_some()
                };
                assert_eq!(
                    bs_fast.is_allowed(tid),
                    oracle_ok,
                    "{tag}: tid={tid} ({:?}) oracle mismatch",
                    String::from_utf8_lossy(bytes)
                );
            }
        };

        for reversed in [false, true] {
            for extra in [0usize, 2, 6] {
                let root = GrammarState::from_json_schema(make_schema(reversed, extra));
                for (suffix, expect_trig) in [
                    (b"{\"mode\": \"".as_slice(), true),
                    (b"{\"mode\": \"S".as_slice(), true),
                    (b"{\"mode\": \"SE".as_slice(), true),
                    (b"{\"mode\": \"SEA".as_slice(), true),
                    (b"{\"mode\": \"A".as_slice(), true),
                    // After `\` we enter escaped StringBody -> must NOT trigger #1033
                    (b"{\"mode\": \"\\".as_slice(), false),
                    // After `X`, enum branch is pruned -> single StringBody, not Union
                    (b"{\"mode\": \"X".as_slice(), false),
                ] {
                    let st = root.advance_bytes(suffix).unwrap();
                    assert_exact_parity(
                        &st,
                        expect_trig,
                        &format!(
                            "rev={reversed}_extra={extra}_{}",
                            String::from_utf8_lossy(suffix)
                        ),
                    );
                }

                // Explicit counterexample checks + state transition preservation (enum branch NOT dropped!):
                let st_empty = root.advance_bytes(b"{\"mode\": \"").unwrap();
                let mut cg =
                    CompiledGrammar::with_shared_vocab(st_empty.clone(), &shared, vec![0], 32);
                cg.set_union_mixed_string_body_enabled_1033(true);
                let bs_empty = cg.allow_bitset().clone();
                assert!(bs_empty.is_allowed(5), "SEA\", must be allowed");
                assert!(bs_empty.is_allowed(6), "duplicate SEA\", must be allowed");
                assert!(!bs_empty.is_allowed(10), "X\", must be rejected");

                // Speculative rollback / resume: advance into SEA (tid 3), reject X", (tid 10), then accept ", (tid 12)
                let snap = cg.state().clone();
                assert!(cg.advance_token(3)); // "SEA"
                let bs_sea = cg.allow_bitset().clone();
                assert!(bs_sea.is_allowed(12), "\", must be allowed after SEA");
                assert!(!bs_sea.is_allowed(10), "X\", must be rejected after SEA");
                assert!(!cg.advance_token(10)); // "X\"," rejected without corrupting state
                assert!(cg.advance_token(12)); // "\","
                assert!(cg
                    .state()
                    .advance_bytes(b" \"port\": \"NRT\"}")
                    .expect("enum tail")
                    .is_accepting());
                // Rollback to snap and take free-text branch instead ("hello\"}" = tid 29)
                let mut cg_rb = CompiledGrammar::with_shared_vocab(snap, &shared, vec![0], 32);
                assert!(cg_rb.advance_token(29));
                assert!(cg_rb.is_accepting());
            }
        }

        // Non-trigger control: 2 unescaped StringBody branches (handled by #988, NOT #1033)
        let s_two_free = JsonSchema::from_json_str(
            r#"{"anyOf":[
                {"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"],"additionalProperties":false},
                {"type":"object","properties":{"mode":{"type":"string"},"port":{"type":"string"}},"required":["mode","port"],"additionalProperties":false}
            ]}"#,
        )
        .unwrap();
        let st_two_free = GrammarState::from_json_schema(s_two_free)
            .advance_bytes(b"{\"mode\": \"")
            .unwrap();
        assert_exact_parity(&st_two_free, false, "two_free_988_control");
    }

    #[test]
    fn red_green_1153_dflash2_flist_grammar_ssot_guards() {
        use crate::generated_low_ir::{
            df2_dims_match_1153_ir, df2_exceeds_limit_1153_ir, df2_idx_in_bounds_1153_ir,
            df2_nonzero_len_1153_ir, df2_reached_limit_1153_ir, df2_within_limit_1153_ir,
            flist_dims_match_1153_ir, flist_exceeds_limit_1153_ir, flist_half_bpw_valid_1153_ir,
            flist_idx_in_bounds_1153_ir, flist_nonzero_len_1153_ir, flist_reached_limit_1153_ir,
            flist_within_limit_1153_ir, grammar_bucket_uses_second_byte_1153_ir,
            grammar_byte_is_printable_1153_ir, grammar_eq_u64_1153_ir,
            grammar_exceeds_limit_1153_ir, grammar_idx_in_bounds_1153_ir,
            grammar_nonzero_len_1153_ir, grammar_reached_limit_1153_ir,
            grammar_ref_depth_exceeded_1153_ir, grammar_within_limit_1153_ir,
        };
        use crate::generated_spec::{
            FLIST_BLOCK_SSOT, FLIST_MAX_HALF_BPW_SSOT, FLIST_MIN_HALF_BPW_SSOT,
            GRAMMAR_MAX_JSON_SCHEMA_REF_DEPTH_SSOT, GRAMMAR_SECOND_BYTE_INDEX_MIN_BUCKET_SSOT,
            Q4_DF2_QKV_SSOT, Q4_DF2_RING_SSOT,
        };

        // 1. DFlash2 SSOT constants & boundary guards
        assert_eq!(Q4_DF2_QKV_SSOT, 2560);
        assert_eq!(Q4_DF2_RING_SSOT, 2112);
        assert!(!df2_nonzero_len_1153_ir(0));
        assert!(df2_nonzero_len_1153_ir(1));
        assert!(df2_idx_in_bounds_1153_ir(7, 8));
        assert!(!df2_idx_in_bounds_1153_ir(8, 8));
        assert!(df2_exceeds_limit_1153_ir(9, 8));
        assert!(!df2_exceeds_limit_1153_ir(8, 8));
        assert!(df2_reached_limit_1153_ir(8, 8));
        assert!(df2_within_limit_1153_ir(8, 8));
        assert!(df2_dims_match_1153_ir(2048, 2048));

        // 2. FLIST Quant SSOT constants & half-bpw boundary guards
        assert_eq!(FLIST_BLOCK_SSOT, 128);
        assert!(!flist_half_bpw_valid_1153_ir(
            (FLIST_MIN_HALF_BPW_SSOT - 1) as u64
        ));
        assert!(flist_half_bpw_valid_1153_ir(FLIST_MIN_HALF_BPW_SSOT as u64));
        assert!(flist_half_bpw_valid_1153_ir(FLIST_MAX_HALF_BPW_SSOT as u64));
        assert!(!flist_half_bpw_valid_1153_ir(
            (FLIST_MAX_HALF_BPW_SSOT + 1) as u64
        ));
        assert!(!flist_nonzero_len_1153_ir(0));
        assert!(flist_idx_in_bounds_1153_ir(127, 128));
        assert!(flist_exceeds_limit_1153_ir(129, 128));
        assert!(flist_reached_limit_1153_ir(128, 128));
        assert!(flist_within_limit_1153_ir(128, 128));
        assert!(flist_dims_match_1153_ir(128, 128));

        // 3. Grammar SSOT constants & depth/bucket/ASCII boundary guards
        assert_eq!(
            MAX_JSON_SCHEMA_REF_DEPTH,
            GRAMMAR_MAX_JSON_SCHEMA_REF_DEPTH_SSOT
        );
        assert_eq!(
            SECOND_BYTE_INDEX_MIN_BUCKET,
            GRAMMAR_SECOND_BYTE_INDEX_MIN_BUCKET_SSOT
        );
        assert!(!grammar_ref_depth_exceeded_1153_ir(32));
        assert!(grammar_ref_depth_exceeded_1153_ir(33));
        assert!(!grammar_bucket_uses_second_byte_1153_ir(2047));
        assert!(grammar_bucket_uses_second_byte_1153_ir(2048));
        assert!(!grammar_byte_is_printable_1153_ir(0x1F));
        assert!(grammar_byte_is_printable_1153_ir(0x20));
        assert!(!grammar_nonzero_len_1153_ir(0));
        assert!(grammar_idx_in_bounds_1153_ir(0, 1));
        assert!(grammar_exceeds_limit_1153_ir(2, 1));
        assert!(grammar_reached_limit_1153_ir(1, 1));
        assert!(grammar_within_limit_1153_ir(1, 1));
        assert!(grammar_eq_u64_1153_ir(42, 42));
    }

    #[test]
    fn red_green_1238_schema_non_ref_nesting_depth_rejected() {
        let mut s_prop = r#"{"type":"string"}"#.to_string();
        for _ in 0..80 {
            s_prop = format!(r#"{{"type":"object","properties":{{"a":{s_prop}}}}}"#);
        }
        assert!(
            JsonSchema::from_json_str(&s_prop).is_err(),
            "deep properties nesting must fail closed"
        );
        let mut s_arr = r#"{"type":"integer"}"#.to_string();
        for _ in 0..80 {
            s_arr = format!(r#"{{"type":"array","items":{s_arr}}}"#);
        }
        assert!(
            JsonSchema::from_json_str(&s_arr).is_err(),
            "deep items nesting must fail closed"
        );
        let mut s_any = r#"{"type":"boolean"}"#.to_string();
        for _ in 0..80 {
            s_any = format!(r#"{{"anyOf":[{s_any}]}}"#);
        }
        assert!(
            JsonSchema::from_json_str(&s_any).is_err(),
            "deep anyOf nesting must fail closed"
        );
    }

    #[test]
    fn red_green_1337_unsupported_json_schema_constraints_fail_closed() {
        // Real Red->Green cases from basalt#3897 / Issue #1337: pre-fix silently returned Ok(...)
        // and degraded to String / AnyJsonObject; post-fix MUST return Err (HTTP 400).
        let bad_schemas = [
            // Exact basalt#3897 reproducer
            (
                "pattern",
                r#"{"type":"object","properties":{"code":{"type":"string","pattern":"^[a-z]+ [a-z]+$"}},"required":["code"],"additionalProperties":false}"#,
            ),
            ("minLength", r#"{"type":"string","minLength":3}"#),
            ("maxLength", r#"{"type":"string","maxLength":10}"#),
            ("format", r#"{"type":"string","format":"email"}"#),
            ("minimum", r#"{"type":"integer","minimum":1,"maximum":100}"#),
            ("multipleOf", r#"{"type":"number","multipleOf":0.5}"#),
            (
                "minItems",
                r#"{"type":"array","items":{"type":"string"},"minItems":2}"#,
            ),
            (
                "uniqueItems",
                r#"{"type":"array","items":{"type":"integer"},"uniqueItems":true}"#,
            ),
            (
                "allOf",
                r#"{"allOf":[{"type":"object","properties":{"a":{"type":"string"}}}]}"#,
            ),
            ("not", r#"{"not":{"type":"null"}}"#),
            (
                "if",
                r#"{"if":{"type":"object"},"then":{"type":"object"},"else":{"type":"object"}}"#,
            ),
            (
                "additionalProperties (sub-schema object)",
                r#"{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":{"type":"integer"}}"#,
            ),
            (
                "patternProperties",
                r#"{"type":"object","patternProperties":{"^S_":{"type":"string"}}}"#,
            ),
            ("minProperties", r#"{"type":"object","minProperties":1}"#),
        ];
        for (expected_kw, raw) in bad_schemas {
            let err = match JsonSchema::from_json_str(raw) {
                Ok(v) => panic!(
                    "#1337 must reject unsupported constraint `{expected_kw}`: {raw} (got {v:?})"
                ),
                Err(e) => e,
            };
            assert!(
                err.contains(expected_kw),
                "error `{err}` should mention `{expected_kw}`"
            );
            let rf = format!(
                r#"{{"type":"json_schema","json_schema":{{"name":"t","strict":true,"schema":{raw}}}}}"#
            );
            assert!(
                parse_response_format_str(&rf).is_err(),
                "parse_response_format_str must fail closed for `{expected_kw}`"
            );
        }

        // Non-interference: empty `{}` additionalProperties and annotation keywords MUST stay allowed!
        let good_schemas = [
            r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","title":"Resp","description":"desc","type":"object","properties":{"a":{"type":"string","description":"field"}},"required":["a"],"additionalProperties":false}"#,
            r#"{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":{}}"#,
            r##"{"$defs":{"num":{"type":"integer"}},"type":"object","properties":{"x":{"$ref":"#/$defs/num"}},"required":["x"],"additionalProperties":false}"##,
            r#"{"anyOf":[{"type":"string"},{"type":"null"}]}"#,
            r#"{"type":["string","null"]}"#,
            r#"{"enum":["red","green","blue"]}"#,
            r#"{"const":"ok"}"#,
        ];
        for raw in good_schemas {
            if let Err(e) = JsonSchema::from_json_str(raw) {
                panic!("supported schema must pass: {raw} (err={e})");
            }
        }

        assert!(!grammar_reject_unsupported_constraint_1337_ir(0, false));
        assert!(grammar_reject_unsupported_constraint_1337_ir(1, false));
        assert!(grammar_reject_unsupported_constraint_1337_ir(0, true));
        assert!(grammar_reject_unsupported_constraint_1337_ir(2, true));
        assert_eq!(
            crate::generated_spec::GRAMMAR_UNSUPPORTED_SCHEMA_CONSTRAINTS_1337_SSOT.len(),
            32
        );
    }

    /// Issue `#1426` (`basalt#4274` self-audit): Real Red->Green regression tests proving strict
    /// RFC 8259 Section 6 JSON number & integer conformance (scientific notation exponents accepted,
    /// leading zeros rejected) at both byte-DFA and token-`AllowBitset` levels, plus differential
    /// parity against `crate::config::parse_json` and `anyOf: [number, string]` union support.
    #[test]
    fn red_green_1426_rfc8259_scientific_notation_and_no_leading_zeros() {
        let obj_schema = JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"lr":{"type":"number"},"id":{"type":"integer"}},"required":["lr","id"],"additionalProperties":false}"#,
        )
        .expect("parse schema");

        let accepts_full = |schema: &JsonSchema, s: &str| -> bool {
            GrammarState::from_json_schema(schema.clone())
                .advance_bytes(s.as_bytes())
                .is_some_and(|st| st.is_accepting())
        };

        // Required Red->Green cases from Issue #1426
        assert!(accepts_full(&obj_schema, r#"{"lr": 1e-05, "id": 0}"#));
        assert!(accepts_full(&obj_schema, r#"{"lr": 2.5E+10, "id": -0}"#));
        assert!(accepts_full(&obj_schema, r#"{"lr": 0e0, "id": 42}"#));
        assert!(accepts_full(
            &obj_schema,
            r#"{"lr": -0.05e+007, "id": -10}"#
        ));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 01, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": -00.5, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e-, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e-05, "id": 00}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e-05, "id": 01}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e-05, "id": -05}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1.2.3, "id": 0}"#));
        assert!(!accepts_full(&obj_schema, r#"{"lr": 1e2e3, "id": 0}"#));

        // Differential parity vs strict JSON parser across standalone number cases
        let num_cases: &[(&str, bool)] = &[
            ("0", true),
            ("-0", true),
            ("0.5", true),
            ("-0.05", true),
            ("42", true),
            ("-42", true),
            ("1e-05", true),
            ("1E+05", true),
            ("0e0", true),
            ("6.022e23", true),
            ("01", false),
            ("-01", false),
            ("00.5", false),
            ("-00.5", false),
            ("1.", false),
            (".5", false),
            ("1e", false),
            ("1e-", false),
            ("1E+", false),
            ("1.2.3", false),
            ("1e2e3", false),
        ];
        for &(lit, expect_ok) in num_cases {
            assert_eq!(
                accepts_full(&JsonSchema::Number, lit),
                expect_ok,
                "Number DFA mismatch for `{lit}`"
            );
            if expect_ok {
                assert!(
                    crate::config::parse_json(lit).is_ok(),
                    "valid RFC 8259 number `{lit}` must parse"
                );
            }
        }

        // Union `anyOf: [number, string]` compatibility
        let union_schema =
            JsonSchema::from_json_str(r#"{"anyOf":[{"type":"number"},{"type":"string"}]}"#)
                .expect("union schema");
        assert!(accepts_full(&union_schema, "1e-05"));
        assert!(accepts_full(&union_schema, r#""01""#));
        assert!(!accepts_full(&union_schema, "01"));
        assert!(!accepts_full(&union_schema, "1e-"));

        // Token-level AllowBitset verification (`e-05` token MUST be allowed after `{"lr": 1`,
        // while `01` token MUST be masked after `{"lr": `)
        let vocab: Vec<Vec<u8>> = vec![
            b"{\"lr\": ".to_vec(),  // 0
            b"1".to_vec(),          // 1
            b"e-05".to_vec(),       // 2
            b"01".to_vec(),         // 3
            b"0".to_vec(),          // 4
            b", \"id\": ".to_vec(), // 5
            b"00".to_vec(),         // 6
            b"}".to_vec(),          // 7
            b"</s>".to_vec(),       // 8 (EOS)
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab);
        let mut cg = CompiledGrammar::from_response_format_shared(
            &ResponseFormat::JsonSchema {
                name: "t".to_string(),
                schema: obj_schema,
            },
            &shared,
            vec![8],
            64,
        )
        .expect("compile");
        assert!(cg.advance_token(0), "tok 0");
        assert!(
            !cg.allow_bitset().is_allowed(3),
            "leading-zero `01` must be masked"
        );
        assert!(cg.allow_bitset().is_allowed(1), "`1` allowed");
        assert!(cg.allow_bitset().is_allowed(4), "`0` allowed");
        assert!(cg.advance_token(1), "tok 1");
        assert!(
            cg.allow_bitset().is_allowed(2),
            "`e-05` must be allowed after `1`"
        );
        assert!(cg.advance_token(2), "tok 2 (`e-05`)");
        assert!(cg.advance_token(5), "tok 5");
        assert!(
            !cg.allow_bitset().is_allowed(6),
            "leading-zero int `00` must be masked"
        );
        assert!(cg.allow_bitset().is_allowed(4), "`0` allowed for id");
        assert!(cg.advance_token(4), "tok 4");
        assert!(cg.advance_token(7), "tok 7");
        assert!(
            cg.allow_bitset().is_allowed(8),
            "EOS allowed at complete JSON"
        );
    }

    #[test]
    fn literal_union_1byte_hoist_1671_parity_across_dups_eos_crossing_and_ctrl() {
        let mut props = Vec::new();
        for f in 0..3usize {
            let alts: Vec<String> = (0..16).map(|i| format!("\"air {i:02}\"")).collect();
            props.push((format!("m{f}"), JsonSchema::Enum(alts), true));
        }
        props.push((
            "num".into(),
            JsonSchema::Enum(vec!["1".into(), "10".into()]),
            true,
        ));
        let schema = JsonSchema::Object {
            properties: props,
            additional_properties: false,
        };
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),                                         // 0: empty token
            b"\"".to_vec(),                                       // 1: exact 1-byte quote
            b"\"".to_vec(),           // 2: duplicate spelling of `"` (blocks unique!)
            b"\", ".to_vec(),         // 3: quote + comma + space (prefix of next key)
            b"\", \"m1\": ".to_vec(), // 4: quote + full next key literal
            b"\", \"m1\": \"air 03\"".to_vec(), // 5: crosses past parent key into next enum!
            b"\", \"m1\": \"zzz\"".to_vec(), // 6: crosses past parent key into INVALID enum!
            b"\": ".to_vec(),         // 7: quote + colon (rejected!)
            b"\"}".to_vec(),          // 8: quote + close brace (only valid on final str field)
            b"\"\\n".to_vec(),        // 9: quote + backslash
            vec![b'"', 0xe3, 0x81],   // 10: quote + UTF-8 fragment
            b"{\"m0\": \"air 07".to_vec(), // 11: advances m0 to 1-alt, 1-byte `"` remaining!
            b"\", \"m1\": \"air 02\", \"m2\": \"air 09".to_vec(), // 12: advances m2 to 1-byte `"`!
            b"\", \"num\": ".to_vec(), // 13: advances into `[1, 10]` numeric enum
            b"1".to_vec(),            // 14: `"1"`
            b"0}".to_vec(),           // 15: `"0}"` finishing `"10}"`
            b"}".to_vec(),            // 16: `"}"`
            b"\", ".to_vec(),         // 17: non-empty EOS sharing allowed bytes (#1609)!
            b"<eos>".to_vec(),        // 18: standard EOS
        ];
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());
        let eos_ids = vec![17u32, 18u32];
        let rf = ResponseFormat::JsonSchema {
            name: "t1671".into(),
            schema: schema.clone(),
        };

        let build_mode = |mode: u8| -> CompiledGrammar {
            let mut g =
                CompiledGrammar::from_response_format_shared(&rf, &shared, eos_ids.clone(), 64)
                    .expect("compile");
            g.set_literal_union_1byte_mode_1671(mode);
            g
        };

        // Step into 1-alt, 1-byte remaining `"` on `m0`, then `m2`, then `[1, 10]` conflict:
        let mut ga = build_mode(0);
        let mut gb = build_mode(1);
        let mut gc = build_mode(2);
        for tok in [11u32, 12u32, 13u32, 14u32, 15u32] {
            assert_eq!(
                gb.allow_bitset(),
                ga.allow_bitset(),
                "mask A vs B before {tok}"
            );
            assert_eq!(
                gc.allow_bitset(),
                ga.allow_bitset(),
                "mask A vs C before {tok}"
            );
            let ua = ga.unique_allowed_token_in_state(ga.state(), false);
            assert_eq!(
                gb.unique_allowed_token_in_state(gb.state(), false),
                ua,
                "unique A vs B before {tok}"
            );
            assert_eq!(
                gc.unique_allowed_token_in_state(gc.state(), false),
                ua,
                "unique A vs C before {tok}"
            );
            let fa = ga.clone_state_snapshot().forced_continuation();
            assert_eq!(
                gb.clone_state_snapshot().forced_continuation(),
                fa,
                "forced A vs B before {tok}"
            );
            assert_eq!(
                gc.clone_state_snapshot().forced_continuation(),
                fa,
                "forced A vs C before {tok}"
            );
            assert!(ga.advance_token(tok));
            assert!(gb.advance_token(tok));
            assert!(gc.advance_token(tok));
        }
        assert_eq!(gc.allow_bitset(), ga.allow_bitset());
        assert_eq!(gc.forced_continuation(), ga.forced_continuation());

        // Control-opener guard: must NOT fire `#1671` while awaiting opener token!
        let init_st = GrammarState::from_json_schema(schema);
        let mut ctrl_a = CompiledGrammar::with_shared_vocab(init_st.clone(), &shared, vec![18], 16)
            .with_control_opener(0, init_st.clone());
        ctrl_a.set_literal_union_1byte_mode_1671(0);
        let mut ctrl_c = CompiledGrammar::with_shared_vocab(init_st.clone(), &shared, vec![18], 16)
            .with_control_opener(0, init_st);
        ctrl_c.set_literal_union_1byte_mode_1671(2);
        assert_eq!(ctrl_c.allow_bitset(), ctrl_a.allow_bitset());
        assert_eq!(ctrl_c.forced_continuation(), ctrl_a.forced_continuation());

        // Unique-ID test when single `"\"` ID exists vs when both `"` and `", ` are allowed:
        let single_q_vocab: Vec<Vec<u8>> = vec![
            b"{\"m\": \"a".to_vec(), // 0
            b"\"".to_vec(),          // 1 (only quote token!)
            b"}".to_vec(),           // 2
            b"\"}".to_vec(),         // 3 (also valid -> 2 allowed IDs 1 & 3 -> not unique!)
        ];
        let s_schema = JsonSchema::Object {
            properties: vec![("m".into(), JsonSchema::Enum(vec!["\"ab\"".into()]), true)],
            additional_properties: false,
        };
        let mut u0 = CompiledGrammar::new(
            GrammarState::from_json_schema(s_schema.clone()),
            vec![
                b"{\"m\": \"a".to_vec(),
                b"b".to_vec(),
                b"\"".to_vec(),
                b"}".to_vec(),
            ],
            vec![],
            16,
        );
        u0.set_literal_union_1byte_mode_1671(0);
        let mut u2 = CompiledGrammar::new(
            GrammarState::from_json_schema(s_schema.clone()),
            vec![
                b"{\"m\": \"a".to_vec(),
                b"b".to_vec(),
                b"\"".to_vec(),
                b"}".to_vec(),
            ],
            vec![],
            16,
        );
        u2.set_literal_union_1byte_mode_1671(2);
        assert!(u0.advance_token(0) && u2.advance_token(0));
        // Remaining is `"b"` (`1` byte `'b'`), and ONLY token `1` (`"b"`) starts with `'b'`!
        assert_eq!(u0.unique_allowed_token_in_state(u0.state(), false), Some(1));
        assert_eq!(u2.unique_allowed_token_in_state(u2.state(), false), Some(1));
        assert_eq!(
            u0.clone_state_snapshot().forced_continuation(),
            vec![1, 2, 3]
        );
        assert_eq!(
            u2.clone_state_snapshot().forced_continuation(),
            vec![1, 2, 3]
        );
        assert!(u0.advance_token(1) && u2.advance_token(1));
        // Remaining is `"` (`1` byte `'"'`), and ONLY token `2` (`"\""`) starts with `'"'`!
        assert_eq!(u0.unique_allowed_token_in_state(u0.state(), false), Some(2));
        assert_eq!(u2.unique_allowed_token_in_state(u2.state(), false), Some(2));

        // Now with both `"` (1) and `"}` (3) legal after `"a"` -> `"b"`: must NOT force either!
        let mut m0 = CompiledGrammar::new(
            GrammarState::from_json_schema(s_schema.clone()),
            vec![
                b"{\"m\": \"ab".to_vec(),
                single_q_vocab[1].clone(),
                single_q_vocab[2].clone(),
                single_q_vocab[3].clone(),
            ],
            vec![],
            16,
        );
        m0.set_literal_union_1byte_mode_1671(0);
        let mut m2 = CompiledGrammar::new(
            GrammarState::from_json_schema(s_schema),
            vec![
                b"{\"m\": \"ab".to_vec(),
                single_q_vocab[1].clone(),
                single_q_vocab[2].clone(),
                single_q_vocab[3].clone(),
            ],
            vec![],
            16,
        );
        m2.set_literal_union_1byte_mode_1671(2);
        assert!(m0.advance_token(0) && m2.advance_token(0));
        assert_eq!(m0.unique_allowed_token_in_state(m0.state(), false), None);
        assert_eq!(m2.unique_allowed_token_in_state(m2.state(), false), None);
        assert_eq!(m2.allow_bitset(), m0.allow_bitset());
        assert_eq!(m2.forced_continuation(), m0.forced_continuation());
    }
}
