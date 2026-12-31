//! Zero-Dependency Tekken v15 BPE Tokenizer & Mistral 5 (`NemoChonk`) Chat Formatter.
//!
//! Parses `<model_dir>/tekken.json` (`1,000` special tokens `[0..999]` + `261,144` base64-encoded
//! byte-level BPE tokens shifted by `+1000`, `vocab_size = 262,144`) with zero external crates.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::io;
use std::path::Path;

use crate::generated_low_ir::{
    nc_cursor_has_more_1387_ir, nc_inline_system_role_1367_ir, nc_prefill_is_last_chunk_1387_ir,
    nc_tekken_base64_emit_byte_1387_ir, nc_tekken_bpe_can_merge_1387_ir,
    nc_tekken_is_stop_tok_1285_ir, nc_tekken_json_ctrl_escape_1387_ir,
    nc_tekken_text_nonempty_1387_ir, nc_tekken_turn_emit_sep_1387_ir,
    nc_tekken_use_long_merge_1387_ir, nc_tekken_vocab_valid_1387_ir,
    nc_tekken_ws_split_prev_1387_ir, serving_tools_inject_prompt_1443_ir,
};
use crate::generated_spec::{
    NC_TEKKEN_CLASS_LOWER_SSOT, NC_TEKKEN_CLASS_MARK_SSOT, NC_TEKKEN_CLASS_NUMBER_SSOT,
    NC_TEKKEN_CLASS_SPACE_SSOT, NC_TEKKEN_CLASS_UNCASED_SSOT, NC_TEKKEN_CLASS_UPPER_SSOT,
    NC_TEKKEN_DIGIT_GROUP_1387_SSOT, NC_TEKKEN_TOK_ARGS_1367_SSOT,
    NC_TEKKEN_TOK_AVAILABLE_TOOLS_1367_SSOT, NC_TEKKEN_TOK_AVAILABLE_TOOLS_END_1367_SSOT,
    NC_TEKKEN_TOK_BOS_SSOT, NC_TEKKEN_TOK_CALL_ID_1367_SSOT, NC_TEKKEN_TOK_EOS_SSOT,
    NC_TEKKEN_TOK_INST_END_SSOT, NC_TEKKEN_TOK_INST_SSOT, NC_TEKKEN_TOK_MODEL_SETTINGS_END_SSOT,
    NC_TEKKEN_TOK_MODEL_SETTINGS_SSOT, NC_TEKKEN_TOK_SYS_END_SSOT, NC_TEKKEN_TOK_SYS_SSOT,
    NC_TEKKEN_TOK_THINK_END_SSOT, NC_TEKKEN_TOK_THINK_SSOT, NC_TEKKEN_TOK_TOOL_CALLS_1367_SSOT,
    NC_TEKKEN_TOK_TOOL_RESULTS_1367_SSOT, NC_TEKKEN_TOK_TOOL_RESULTS_END_1367_SSOT,
    NC_TEKKEN_TOK_UNK_SSOT,
};
use crate::serving::{ChatTurnRef, OpenAiToolDef, ToolChoice};

pub const TOK_UNK: u32 = NC_TEKKEN_TOK_UNK_SSOT;
pub const TOK_BOS: u32 = NC_TEKKEN_TOK_BOS_SSOT;
pub const TOK_EOS: u32 = NC_TEKKEN_TOK_EOS_SSOT;
pub const TOK_INST: u32 = NC_TEKKEN_TOK_INST_SSOT;
pub const TOK_INST_END: u32 = NC_TEKKEN_TOK_INST_END_SSOT;
pub const TOK_AVAILABLE_TOOLS: u32 = NC_TEKKEN_TOK_AVAILABLE_TOOLS_1367_SSOT;
pub const TOK_AVAILABLE_TOOLS_END: u32 = NC_TEKKEN_TOK_AVAILABLE_TOOLS_END_1367_SSOT;
pub const TOK_TOOL_RESULTS: u32 = NC_TEKKEN_TOK_TOOL_RESULTS_1367_SSOT;
pub const TOK_TOOL_RESULTS_END: u32 = NC_TEKKEN_TOK_TOOL_RESULTS_END_1367_SSOT;
pub const TOK_TOOL_CALLS: u32 = NC_TEKKEN_TOK_TOOL_CALLS_1367_SSOT;
pub const TOK_SYS: u32 = NC_TEKKEN_TOK_SYS_SSOT;
pub const TOK_SYS_END: u32 = NC_TEKKEN_TOK_SYS_END_SSOT;
pub const TOK_ARGS: u32 = NC_TEKKEN_TOK_ARGS_1367_SSOT;
pub const TOK_CALL_ID: u32 = NC_TEKKEN_TOK_CALL_ID_1367_SSOT;
pub const TOK_THINK: u32 = NC_TEKKEN_TOK_THINK_SSOT;
pub const TOK_THINK_END: u32 = NC_TEKKEN_TOK_THINK_END_SSOT;
pub const TOK_MODEL_SETTINGS: u32 = NC_TEKKEN_TOK_MODEL_SETTINGS_SSOT;
pub const TOK_MODEL_SETTINGS_END: u32 = NC_TEKKEN_TOK_MODEL_SETTINGS_END_SSOT;

pub const TEKKEN_STOP_TOKENS: [u32; 1] = [TOK_EOS];

#[inline]
pub fn is_tekken_stop_token(tok: u32) -> bool {
    nc_tekken_is_stop_tok_1285_ir(tok as u64)
}

#[derive(Clone)]
pub struct TekkenTokenizer {
    num_special: u32,
    /// Maps raw token byte slice -> BPE merge rank (`0..261143`). Final token ID = `rank + num_special`.
    encoder: HashMap<Box<[u8]>, u32>,
    /// Maps Tekken `"special_tokens"` strings (e.g. `"[TOOL_CALLS]"`) -> exact special token ID (`#1367`).
    special_ids: HashMap<String, u32>,
    /// Flat byte table for `0..vocab_size` decoding (`special_tokens` + `vocab`).
    decoder: Vec<std::ops::Range<usize>>,
    token_bytes: Vec<u8>,
}

impl TekkenTokenizer {
    pub fn load_from_dir(dir: &Path) -> io::Result<Self> {
        let path = dir.join("tekken.json");
        let raw = fs::read_to_string(&path)?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> io::Result<Self> {
        let num_special = extract_u32_field(raw, "\"default_num_special_tokens\"").unwrap_or(1000);
        let vocab_size =
            extract_u32_field(raw, "\"default_vocab_size\"").unwrap_or(262_144) as usize;
        let mut decoder = vec![0..0; vocab_size];
        let mut token_bytes = Vec::with_capacity(vocab_size * 6);
        let mut encoder = HashMap::with_capacity(vocab_size);
        let mut special_ids: HashMap<String, u32> = HashMap::with_capacity(64);

        // 1. Parse `"special_tokens": [ ... ]`
        if let Some(sp_start) = raw.find("\"special_tokens\"") {
            if let Some(arr_start) = raw[sp_start..].find('[') {
                let mut pos = sp_start + arr_start + 1;
                let bytes = raw.as_bytes();
                while nc_cursor_has_more_1387_ir(pos as u64, bytes.len() as u64) {
                    while nc_cursor_has_more_1387_ir(pos as u64, bytes.len() as u64)
                        && bytes[pos].is_ascii_whitespace()
                    {
                        pos += 1;
                    }
                    if !nc_cursor_has_more_1387_ir(pos as u64, bytes.len() as u64)
                        || bytes[pos] == b']'
                    {
                        break;
                    }
                    if bytes[pos] == b'{' {
                        if let Some(end_obj) = find_matching_brace(raw, pos) {
                            let obj = &raw[pos..=end_obj];
                            if let (Some(rank), Some(tstr)) = (
                                extract_u32_field(obj, "\"rank\""),
                                extract_json_string_field(obj, "\"token_str\""),
                            ) {
                                let idx = rank as usize;
                                if nc_cursor_has_more_1387_ir(idx as u64, decoder.len() as u64) {
                                    let s = token_bytes.len();
                                    token_bytes.extend_from_slice(tstr.as_bytes());
                                    decoder[idx] = s..token_bytes.len();
                                    special_ids.entry(tstr).or_insert(rank);
                                }
                            }
                            pos = end_obj + 1;
                        } else {
                            break;
                        }
                    } else {
                        pos += 1;
                    }
                }
            }
        }

        // 2. Parse `"vocab": [ ... ]` (each entry has `"rank": R` and `"token_bytes": "<base64>"`)
        let vocab_key = raw.find("\"vocab\"").ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "tekken.json missing vocab")
        })?;
        let arr_off = raw[vocab_key..].find('[').ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "tekken.json missing vocab array",
            )
        })?;
        let mut pos = vocab_key + arr_off + 1;
        let bytes = raw.as_bytes();
        while nc_cursor_has_more_1387_ir(pos as u64, bytes.len() as u64) {
            while nc_cursor_has_more_1387_ir(pos as u64, bytes.len() as u64)
                && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',')
            {
                pos += 1;
            }
            if !nc_cursor_has_more_1387_ir(pos as u64, bytes.len() as u64) || bytes[pos] == b']' {
                break;
            }
            if bytes[pos] == b'{' {
                let Some(end_obj) = find_matching_brace(raw, pos) else {
                    break;
                };
                let obj = &raw[pos..=end_obj];
                if let (Some(rank), Some(b64)) = (
                    extract_u32_field(obj, "\"rank\""),
                    extract_json_string_field(obj, "\"token_bytes\""),
                ) {
                    if let Some(decoded) = decode_base64(&b64) {
                        let tok_id = (num_special + rank) as usize;
                        if nc_cursor_has_more_1387_ir(tok_id as u64, decoder.len() as u64) {
                            let s = token_bytes.len();
                            token_bytes.extend_from_slice(&decoded);
                            decoder[tok_id] = s..token_bytes.len();
                            encoder.entry(decoded.into_boxed_slice()).or_insert(rank);
                        }
                    }
                }
                pos = end_obj + 1;
            } else {
                pos += 1;
            }
        }

        if !nc_tekken_vocab_valid_1387_ir(encoder.len() as u64) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tekken.json parsed too few vocab entries: {}",
                    encoder.len()
                ),
            ));
        }

        Ok(Self {
            num_special,
            encoder,
            special_ids,
            decoder,
            token_bytes,
        })
    }

    pub fn special_token_id(&self, token_str: &str) -> Option<u32> {
        self.special_ids.get(token_str).copied()
    }

    pub fn tok_available_tools(&self) -> u32 {
        self.special_token_id("[AVAILABLE_TOOLS]")
            .unwrap_or(TOK_AVAILABLE_TOOLS)
    }

    pub fn tok_available_tools_end(&self) -> u32 {
        self.special_token_id("[/AVAILABLE_TOOLS]")
            .unwrap_or(TOK_AVAILABLE_TOOLS_END)
    }

    pub fn tok_tool_results(&self) -> u32 {
        self.special_token_id("[TOOL_RESULTS]")
            .unwrap_or(TOK_TOOL_RESULTS)
    }

    pub fn tok_tool_results_end(&self) -> u32 {
        self.special_token_id("[/TOOL_RESULTS]")
            .unwrap_or(TOK_TOOL_RESULTS_END)
    }

    pub fn tok_tool_calls(&self) -> u32 {
        self.special_token_id("[TOOL_CALLS]")
            .unwrap_or(TOK_TOOL_CALLS)
    }

    pub fn tok_args(&self) -> u32 {
        self.special_token_id("[ARGS]").unwrap_or(TOK_ARGS)
    }

    pub fn tok_call_id(&self) -> u32 {
        self.special_token_id("[CALL_ID]").unwrap_or(TOK_CALL_ID)
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    #[inline]
    pub fn is_special_token(&self, id: u32) -> bool {
        id < self.num_special || self.special_ids.values().any(|&sid| sid == id)
    }

    pub fn decode_token_bytes(&self, id: u32) -> &[u8] {
        self.decoder
            .get(id as usize)
            .map(|r| &self.token_bytes[r.clone()])
            .unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            buf.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        if !nc_tekken_text_nonempty_1387_ir(text.len() as u64) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for piece in split_tekken_pieces(text) {
            self.bpe_merge_piece(piece.as_bytes(), &mut out);
        }
        out
    }

    /// Format a single-turn user prompt matching `mistralai-NemoChonk.jinja`:
    /// `<s>[MODEL_SETTINGS]{"reasoning_effort": "<effort>"}[/MODEL_SETTINGS][INST]<user>[/INST]`
    pub fn encode_chat_prompt(&self, user_text: &str, effort: &str) -> Vec<u32> {
        self.encode_chat_turns(&[("user", user_text)], effort)
    }

    /// Format a multi-turn OpenAI chat conversation matching `mistralai-NemoChonk.jinja` (`#1353`, `#1367`):
    /// `<s>[MODEL_SETTINGS]{"reasoning_effort": "<effort>"}[/MODEL_SETTINGS]([SYSTEM_PROMPT]...[/SYSTEM_PROMPT])?([INST]...[/INST]<asst></s>)*[INST]...[/INST]`
    ///
    /// Leading consecutive `system`/`developer` turns fold into `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`;
    /// mid-conversation `system`/`developer` turns stay inline as `[INST]...[/INST]` via Lean SSOT
    /// `nc_inline_system_role_1367_ir` so Prefix Reuse snapshots remain bit-identical (`basalt#3995`).
    pub fn encode_chat_turns(&self, turns: &[(&str, &str)], effort: &str) -> Vec<u32> {
        let structured: Vec<ChatTurnRef<'_>> = turns
            .iter()
            .map(|&(role, content)| ChatTurnRef {
                role,
                content,
                tool_calls: &[],
                reasoning_content: "",
            })
            .collect();
        self.encode_chat_turns_structured(&structured, &[], None, effort)
    }

    /// Structured Tekken v15 multi-turn encoder preserving OpenAI `tools` (`[AVAILABLE_TOOLS]`),
    /// assistant `tool_calls` (`[TOOL_CALLS]name[ARGS]{...}`), historical `reasoning_content`,
    /// real `[TOOL_RESULTS]`/`[/TOOL_RESULTS]` control tokens, and prefix-safe mid-conversation
    /// `system`/`developer` placement (`#1367`).
    pub fn encode_chat_turns_structured(
        &self,
        turns: &[ChatTurnRef<'_>],
        tools: &[OpenAiToolDef],
        tool_choice: Option<&ToolChoice>,
        effort: &str,
    ) -> Vec<u32> {
        let eff = match effort.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "low" | "minimal" => "low",
            "max" | "xhigh" => "max",
            _ => "high",
        };
        let settings = format!("{{\"reasoning_effort\": \"{eff}\"}}");
        let total_chars: usize = turns.iter().map(|t| t.content.len()).sum();
        let mut out = Vec::with_capacity(total_chars / 2 + 64);
        out.push(TOK_BOS);
        out.push(TOK_MODEL_SETTINGS);
        out.extend(self.encode_ordinary(&settings));
        out.push(TOK_MODEL_SETTINGS_END);

        let is_sys_role =
            |r: &str| r.eq_ignore_ascii_case("system") || r.eq_ignore_ascii_case("developer");

        // Only fold maximal leading consecutive `system`/`developer` turns into `TOK_SYS`.
        let lead_sys_count = turns.iter().take_while(|t| is_sys_role(t.role)).count();
        let mut system_buf = String::new();
        for t in &turns[..lead_sys_count] {
            if nc_tekken_turn_emit_sep_1387_ir(system_buf.len() as u64, t.content.len() as u64) {
                system_buf.push_str("\n\n");
            }
            system_buf.push_str(t.content);
        }
        if nc_tekken_text_nonempty_1387_ir(system_buf.len() as u64) {
            out.push(TOK_SYS);
            out.extend(self.encode_ordinary(&system_buf));
            out.push(TOK_SYS_END);
        }

        // Emit Tekken v15 `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` whenever tools are declared
        // (`#1367` / `#1443`: independent of `tool_choice: "none"` to preserve multi-turn prefix reuse).
        let _ = tool_choice;
        if serving_tools_inject_prompt_1443_ir(!tools.is_empty()) {
            let tools_json = format_tekken_available_tools_json(tools);
            out.push(self.tok_available_tools());
            out.extend(self.encode_ordinary(&tools_json));
            out.push(self.tok_available_tools_end());
        }

        let mut seen_non_system = false;
        for t in &turns[lead_sys_count..] {
            let is_sys = is_sys_role(t.role);
            if !is_sys {
                seen_non_system = true;
            }
            if nc_inline_system_role_1367_ir(is_sys, seen_non_system) {
                // Keep mid-conversation `system`/`developer` turns inline as `[INST]...[/INST]`
                // so the leading `TOK_SYS` prefix stays bit-identical for Prefix Reuse (#1367).
                out.push(TOK_INST);
                out.extend(self.encode_ordinary(t.content));
                out.push(TOK_INST_END);
            } else if t.role.eq_ignore_ascii_case("assistant") {
                if nc_tekken_text_nonempty_1387_ir(t.reasoning_content.len() as u64) {
                    out.push(TOK_THINK);
                    out.extend(self.encode_ordinary(t.reasoning_content));
                    out.push(TOK_THINK_END);
                }
                if nc_tekken_text_nonempty_1387_ir(t.content.len() as u64) {
                    out.extend(self.encode_ordinary(t.content));
                }
                for tc in t.tool_calls {
                    out.push(self.tok_tool_calls());
                    out.extend(self.encode_ordinary(tc.name.trim()));
                    out.push(self.tok_args());
                    let args = tc.arguments.trim();
                    out.extend(self.encode_ordinary(
                        if !nc_tekken_text_nonempty_1387_ir(args.len() as u64) {
                            "{}"
                        } else {
                            args
                        },
                    ));
                }
                out.push(TOK_EOS);
            } else if t.role.eq_ignore_ascii_case("tool") {
                out.push(self.tok_tool_results());
                out.extend(self.encode_ordinary(t.content));
                out.push(self.tok_tool_results_end());
            } else {
                out.push(TOK_INST);
                out.extend(self.encode_ordinary(t.content));
                out.push(TOK_INST_END);
            }
        }
        out
    }

    fn bpe_merge_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank + self.num_special);
            return;
        }
        if nc_tekken_use_long_merge_1387_ir(piece.len() as u64) {
            self.merge_long_piece(piece, out);
            return;
        }
        let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
        while nc_tekken_bpe_can_merge_1387_ir(parts.len() as u64) {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            for idx in 0..(parts.len() - 1) {
                let merged = &piece[parts[idx].0..parts[idx + 1].1];
                if let Some(&rank) = self.encoder.get(merged) {
                    if nc_cursor_has_more_1387_ir(rank as u64, best_rank as u64) {
                        best_rank = rank;
                        best_idx = idx;
                    }
                }
            }
            if nc_prefill_is_last_chunk_1387_ir(best_idx as u64, usize::MAX as u64) {
                break;
            }
            parts[best_idx].1 = parts[best_idx + 1].1;
            parts.remove(best_idx + 1);
        }
        for (s, e) in parts {
            if let Some(&rank) = self.encoder.get(&piece[s..e]) {
                out.push(rank + self.num_special);
            }
        }
    }

    fn merge_long_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        let n = piece.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.saturating_sub(1)).collect();
        let candidate = |left: usize, mid: usize, end: usize| {
            self.encoder
                .get(&piece[left..end])
                .map(|&rank| Reverse((rank, left, mid, end)))
        };
        let initial: Vec<_> = (0..n - 1)
            .filter_map(|i| candidate(i, i + 1, i + 2))
            .collect();
        let mut queue = BinaryHeap::from(initial);
        while let Some(Reverse((_, left, mid, end))) = queue.pop() {
            if next[left] != mid || next[mid] != end {
                continue;
            }
            next[left] = end;
            next[mid] = mid;
            if nc_cursor_has_more_1387_ir(end as u64, n as u64) {
                prev[end] = left;
                queue.extend(candidate(left, end, next[end]));
            }
            if nc_cursor_has_more_1387_ir(0, left as u64) {
                queue.extend(candidate(prev[left], left, end));
            }
        }
        let mut start = 0;
        while nc_cursor_has_more_1387_ir(start as u64, n as u64) {
            let end = next[start];
            if let Some(&rank) = self.encoder.get(&piece[start..end]) {
                out.push(rank + self.num_special);
            }
            start = end;
        }
    }
}

// --- Tekken v15 Unicode pre-tokenizer (reuses LeanSonic's packed Unicode property table) ---

const UPPER: u8 = NC_TEKKEN_CLASS_UPPER_SSOT;
const LOWER: u8 = NC_TEKKEN_CLASS_LOWER_SSOT;
const UNCASED: u8 = NC_TEKKEN_CLASS_UNCASED_SSOT;
const MARK: u8 = NC_TEKKEN_CLASS_MARK_SSOT;
const NUMBER: u8 = NC_TEKKEN_CLASS_NUMBER_SSOT;
const SPACE: u8 = NC_TEKKEN_CLASS_SPACE_SSOT;

#[inline]
fn uclass(c: char) -> u8 {
    let table = include_bytes!("tiktoken/classes.bin");
    let n = c as usize;
    let page = usize::from(table[n >> 8]);
    let byte = table[0x1100 + page * 128 + (n & 255) / 2];
    (byte >> ((n & 1) * 4)) & 15
}

#[inline]
fn is_letter(k: u8) -> bool {
    matches!(k, UPPER | LOWER | UNCASED)
}

#[inline]
fn upper_group(k: u8) -> bool {
    matches!(k, UPPER | UNCASED | MARK)
}

#[inline]
fn lower_group(k: u8) -> bool {
    matches!(k, LOWER | UNCASED | MARK)
}

fn word_len(s: &str, require_lower: bool) -> Option<usize> {
    let mut end = 0;
    let mut last_shared = None;
    for (i, c) in s.char_indices() {
        let k = uclass(c);
        if !upper_group(k) {
            break;
        }
        end = i + c.len_utf8();
        if lower_group(k) {
            last_shared = Some(end);
        }
    }
    if !require_lower && !nc_tekken_text_nonempty_1387_ir(end as u64) {
        return None;
    }
    let upper_end = end;
    for c in s[upper_end..]
        .chars()
        .take_while(|&c| lower_group(uclass(c)))
    {
        end += c.len_utf8();
    }
    if require_lower && nc_prefill_is_last_chunk_1387_ir(end as u64, upper_end as u64) {
        last_shared
    } else {
        Some(end)
    }
}

fn next_tekken_piece(s: &str) -> usize {
    let first = s.chars().next().unwrap();
    let flen = first.len_utf8();
    let fk = uclass(first);
    let can_prefix = !matches!(first, '\r' | '\n') && !is_letter(fk) && fk != NUMBER;

    // 1. Optional non-newline/non-letter/non-number prefix + upper* + lower+
    if let Some(n) = word_len(s, true) {
        return n;
    }
    if can_prefix {
        if let Some(n) = word_len(&s[flen..], true) {
            return flen + n;
        }
    }
    // 2. Optional prefix + upper+ + lower*
    if let Some(n) = word_len(s, false) {
        return n;
    }
    if can_prefix {
        if let Some(n) = word_len(&s[flen..], false) {
            return flen + n;
        }
    }
    // 3. Numbers: right-aligned 3-digit groups `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`
    if fk == NUMBER {
        let mut count = 0usize;
        let mut ends = Vec::new();
        for (i, c) in s.char_indices() {
            if uclass(c) != NUMBER {
                break;
            }
            count += 1;
            ends.push(i + c.len_utf8());
        }
        let take = match count % NC_TEKKEN_DIGIT_GROUP_1387_SSOT {
            0 => NC_TEKKEN_DIGIT_GROUP_1387_SSOT,
            r => r,
        };
        return ends[take - 1];
    }
    // 4. ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let punct_off = if first == ' ' { flen } else { 0 };
    let mut end = punct_off;
    for c in s[punct_off..].chars() {
        let k = uclass(c);
        if k == SPACE || is_letter(k) || k == NUMBER {
            break;
        }
        end += c.len_utf8();
    }
    if nc_cursor_has_more_1387_ir(punct_off as u64, end as u64) {
        for c in s[end..].chars() {
            if !matches!(c, '\r' | '\n' | '/') {
                break;
            }
            end += c.len_utf8();
        }
        return end;
    }
    // 5. `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
    let mut last_nl = 0;
    let mut ws_end = 0;
    let mut prev_ws_end = 0;
    for (i, c) in s.char_indices() {
        if uclass(c) != SPACE {
            break;
        }
        prev_ws_end = i;
        ws_end = i + c.len_utf8();
        if matches!(c, '\r' | '\n') {
            last_nl = ws_end;
        }
    }
    if nc_tekken_text_nonempty_1387_ir(last_nl as u64) {
        return last_nl;
    }
    if nc_tekken_text_nonempty_1387_ir(ws_end as u64) {
        if nc_tekken_ws_split_prev_1387_ir(ws_end as u64, s.len() as u64, prev_ws_end as u64) {
            return prev_ws_end;
        }
        return ws_end;
    }
    flen
}

fn split_tekken_pieces(mut text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    while nc_tekken_text_nonempty_1387_ir(text.len() as u64) {
        let n = next_tekken_piece(text);
        out.push(&text[..n]);
        text = &text[n..];
    }
    out
}

// --- Zero-dep minimal JSON/base64 helpers ---

fn find_matching_brace(s: &str, open_pos: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut i = open_pos;
    while nc_cursor_has_more_1387_ir(i as u64, bytes.len() as u64) {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if !nc_tekken_text_nonempty_1387_ir(depth.max(0) as u64) {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn extract_u32_field(s: &str, key: &str) -> Option<u32> {
    let pos = s.find(key)? + key.len();
    let rest = s[pos..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if !nc_cursor_has_more_1387_ir(0, end as u64) {
        return None;
    }
    rest[..end].parse().ok()
}

fn extract_json_string_field(s: &str, key: &str) -> Option<String> {
    let pos = s.find(key)? + key.len();
    let rest = s[pos..].trim_start().strip_prefix(':')?.trim_start();
    let bytes = rest.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = 1;
    while nc_cursor_has_more_1387_ir(i as u64, bytes.len() as u64) {
        let b = bytes[i];
        if b == b'"' {
            return Some(out);
        }
        if b == b'\\' && nc_cursor_has_more_1387_ir((i + 1) as u64, bytes.len() as u64) {
            match bytes[i + 1] {
                b'"' => {
                    out.push('"');
                    i += 2;
                }
                b'\\' => {
                    out.push('\\');
                    i += 2;
                }
                b'/' => {
                    out.push('/');
                    i += 2;
                }
                b'n' => {
                    out.push('\n');
                    i += 2;
                }
                b'r' => {
                    out.push('\r');
                    i += 2;
                }
                b't' => {
                    out.push('\t');
                    i += 2;
                }
                b'u' if nc_cursor_has_more_1387_ir((i + 5) as u64, bytes.len() as u64) => {
                    if let Ok(code) = u32::from_str_radix(&rest[i + 2..i + 6], 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    i += 6;
                }
                _ => {
                    i += 2;
                }
            }
        } else {
            let ch = rest[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn format_tekken_available_tools_json(tools: &[OpenAiToolDef]) -> String {
    let mut out = String::with_capacity(tools.len() * 128 + 8);
    out.push('[');
    for (idx, tool) in tools.iter().enumerate() {
        if nc_tekken_text_nonempty_1387_ir(idx as u64) {
            out.push(',');
        }
        let params = tool.parameters_json.trim();
        let params_raw = if !nc_tekken_text_nonempty_1387_ir(params.len() as u64) {
            "{}"
        } else {
            params
        };
        out.push_str("{\"type\":\"function\",\"function\":{\"name\":\"");
        push_json_escaped(&mut out, &tool.name);
        out.push_str("\",\"description\":\"");
        push_json_escaped(&mut out, &tool.description);
        out.push_str("\",\"parameters\":");
        out.push_str(params_raw);
        out.push_str("}}");
    }
    out.push(']');
    out
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if nc_tekken_json_ctrl_escape_1387_ir(c as u64) => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if nc_tekken_base64_emit_byte_1387_ir(bits as u64) {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}
