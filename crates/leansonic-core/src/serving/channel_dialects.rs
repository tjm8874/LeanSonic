//! Issue `#1527` Phase 2: Shared Serving Channel Dialects & Single-Flight Policy.
//!
//! Consolidates token-ID-authoritative channel parsers (`MgChannelDecoder` / ATEM XML tool parser /
//! `MarkdownFenceTracker`) and `SingleFlightPosMode` into `leansonic-core::serving` with
//! [`crate::serving::turn_pipeline::ChannelDialect`] trait implementations so `serve_*.rs`
//! stays a thin model adapter.
#![allow(unused_imports)]

use crate::config::{parse_json, JsonVal};
use crate::generated_low_ir::*;
use crate::generated_spec::*;
use crate::qwen_bpe::QwenBpeTokenizer;
use crate::serving::turn_pipeline::ChannelDialect;
use crate::serving::{json_escape, ChatToolCall, OpenAiToolDef, StreamDelta, ToolChoice};

/// Cold single-flight shared prefix boundary mode (`#1058`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleFlightPosMode {
    /// Legacy `#829` raw `H = min(lcp, len_a - 1, len_b - 1)` (Arm A baseline for ABBA).
    LegacyUnaligned,
    /// `#1058` Arm B: pre-wait `0-ULP`-aligned `K` selection using existing `gdn_mode`.
    AlignedPosOnly,
    /// `#1058` Arm C: pre-wait `0-ULP`-aligned `K` selection + `ExactFp32` for the shared
    /// single-flight interior checkpoint when `LEANSONIC_GDN_REST_QUANT` was not explicitly
    /// pinned to compressed INT8 (default).
    AlignedPosAndExactFp32,
}

impl SingleFlightPosMode {
    pub fn from_env() -> Self {
        match std::env::var("LEANSONIC_SINGLE_FLIGHT_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(s) if s.eq_ignore_ascii_case("legacy") || s.eq_ignore_ascii_case("a") => {
                Self::LegacyUnaligned
            }
            Some(s) if s.eq_ignore_ascii_case("pos") || s.eq_ignore_ascii_case("b") => {
                Self::AlignedPosOnly
            }
            _ => Self::AlignedPosAndExactFp32,
        }
    }
}

// Special token IDs from Lean 4 SSOT (`MuseGlimmerSsot1236.lean`, verified against `tokenizer.json`)
pub const MG_TOK_BOS: u32 = MG_TOK_BOS_SSOT; // <|begin_of_text|>
pub const MG_TOK_EOS: u32 = MG_TOK_EOS_SSOT; // <|end_of_text|>
pub const MG_TOK_EOM: u32 = MG_TOK_EOM_SSOT; // <|eom|>
pub const MG_TOK_EOT: u32 = MG_TOK_EOT_SSOT; // <|eot|>
pub const MG_TOK_START: u32 = MG_TOK_START_SSOT; // <|start|>
pub const MG_TOK_MESSAGE: u32 = MG_TOK_MESSAGE_SSOT; // <|message|>

pub const MG_STOP_TOKENS: [u32; 2] = MG_STOP_TOKENS_1597_SSOT;

pub fn escape_mg_text(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

pub fn reasoning_strength_for_effort(effort: &str) -> u32 {
    let code = match effort.trim().to_ascii_lowercase().as_str() {
        "none" | "low" => 0,
        "medium" => 1,
        "high" => 2,
        _ => 3, // xhigh default
    };
    mg_reasoning_strength_1236_ir(code) as u32
}

/// Encodes OpenAI `(role, content)` turns into `Muse-Glimmer-1.5` token IDs matching
/// `chat_template.jinja` while isolating user/assistant text from control tokens.
/// When `tools` is empty (or `tool_choice == Some(ToolChoice::None)`), output is `0-ULP`
/// identical to the legacy non-tool prompt encoder.
pub fn encode_muse_glimmer_chat_prompt(
    tok: &QwenBpeTokenizer,
    messages: &[(String, String)],
    message_reasoning: &[String],
    effort: &str,
) -> Vec<u32> {
    encode_muse_glimmer_chat_prompt_with_tools(
        tok,
        messages,
        &[],
        &[],
        message_reasoning,
        effort,
        &[],
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_muse_glimmer_chat_prompt_with_tools(
    tok: &QwenBpeTokenizer,
    messages: &[(String, String)],
    message_tool_calls: &[Vec<ChatToolCall>],
    _message_tool_call_ids: &[Option<String>],
    message_reasoning: &[String],
    effort: &str,
    tools: &[OpenAiToolDef],
    tool_choice: Option<&ToolChoice>,
) -> Vec<u32> {
    let tools_active = serving_tools_inject_prompt_1443_ir(!tools.is_empty());
    let mut ids = Vec::with_capacity(256);
    ids.push(MG_TOK_BOS);

    let (sys_instructions, rest) = if let Some((role, content)) = messages.first() {
        if role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer") {
            (Some(escape_mg_text(content)), &messages[1..])
        } else {
            (None, messages)
        }
    } else {
        (None, messages)
    };
    let rest_offset = messages.len() - rest.len();

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(ref instr) = sys_instructions {
        if mg_non_empty_1236_ir(instr.trim().len() as u64) {
            sys_parts.push(instr.clone());
        }
    }
    let has_strength = sys_instructions
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));
    if !has_strength {
        sys_parts.push(format!(
            "Reasoning strength: {}.",
            reasoning_strength_for_effort(effort)
        ));
    }
    if tools_active {
        let mut tools_doc = String::from("# Tools\n<tools>\n");
        let mut recip_list = vec!["\"self\"".to_string(), "\"user\"".to_string()];
        let mut recip_lines = String::from(
            "# Valid recipients\n\
             - \"self\": internal reasoning and planning; hidden from the user.\n\
             - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n",
        );
        for t in tools {
            let tname = escape_mg_text(&t.name);
            let tdesc = escape_mg_text(&t.description);
            let tparams = escape_mg_text(&t.parameters_json);
            tools_doc.push_str(&format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"description\":\"{}\",\"parameters\":{}}}}}\n",
                json_escape(&tname),
                json_escape(&tdesc),
                tparams
            ));
            recip_list.push(format!("\"{}\"", tname));
            recip_lines.push_str(&format!(
                "- \"{}\": invoke function `{}` with `<atem:function_calls><atem:invoke name=\"{}\"><atem:parameter name=\"...\">...</atem:parameter></atem:invoke></atem:function_calls>` or JSON arguments.\n",
                tname, tname, tname
            ));
        }
        tools_doc.push_str("</tools>");
        match tool_choice {
            Some(ToolChoice::Required) => {
                tools_doc.push_str(
                    "\nYou MUST invoke one of the declared tools above in this turn using `<atem:function_calls><atem:invoke name=\"...\">...</atem:invoke></atem:function_calls>` (after any internal `self` reasoning).",
                );
            }
            Some(ToolChoice::NamedFunction(name)) => {
                let esc = escape_mg_text(name);
                tools_doc.push_str(&format!(
                    "\nYou MUST invoke the declared function `{esc}` in this turn using `<atem:function_calls><atem:invoke name=\"{esc}\">...</atem:invoke></atem:function_calls>` (after any internal `self` reasoning)."
                ));
            }
            _ => {}
        }
        sys_parts.push(tools_doc);
        recip_lines.push_str(&format!("\n# Valid recipients: {}.", recip_list.join(", ")));
        sys_parts.push(recip_lines);
    } else {
        sys_parts.push(
            "# Valid recipients\n\
             - \"self\": internal reasoning and planning; hidden from the user.\n\
             - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\
             \n\
             # Valid recipients: \"self\", \"user\"."
                .to_string(),
        );
    }

    ids.push(MG_TOK_START);
    ids.extend(tok.encode_plain("system"));
    ids.push(MG_TOK_MESSAGE);
    ids.extend(tok.encode_plain(&sys_parts.join("\n\n")));
    ids.push(MG_TOK_EOT);

    for (idx, (role, content)) in rest.iter().enumerate() {
        let orig_idx = rest_offset + idx;
        let role_lc = role.trim().to_ascii_lowercase();
        let body = escape_mg_text(content);
        if role_lc == "system" || role_lc == "developer" {
            ids.push(MG_TOK_START);
            ids.extend(tok.encode_plain(&role_lc));
            ids.push(MG_TOK_MESSAGE);
            ids.extend(tok.encode_plain(&body));
            ids.push(MG_TOK_EOT);
        } else if role_lc == "assistant" {
            let reasoning = message_reasoning
                .get(orig_idx)
                .map(|s| s.as_str())
                .unwrap_or("");
            if mg_non_empty_1236_ir(reasoning.len() as u64) {
                ids.push(MG_TOK_START);
                ids.extend(tok.encode_plain("assistant to=self"));
                ids.push(MG_TOK_MESSAGE);
                ids.extend(tok.encode_plain(&escape_mg_text(reasoning)));
                ids.push(MG_TOK_EOM);
            }
            let hist_calls = message_tool_calls
                .get(orig_idx)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            if !hist_calls.is_empty() {
                for call in hist_calls {
                    let cname = escape_mg_text(&call.name);
                    let mut atem = format!("<atem:function_calls><atem:invoke name=\"{}\">", cname);
                    for (k, v) in &call.parsed_params {
                        atem.push_str(&format!(
                            "<atem:parameter name=\"{}\">{}</atem:parameter>",
                            escape_mg_text(k),
                            escape_mg_text(v)
                        ));
                    }
                    atem.push_str("</atem:invoke></atem:function_calls>");
                    ids.push(MG_TOK_START);
                    ids.extend(tok.encode_plain(&format!("assistant to={cname}")));
                    ids.push(MG_TOK_MESSAGE);
                    ids.extend(tok.encode_plain(&atem));
                    ids.push(MG_TOK_EOM);
                }
                if mg_non_empty_1236_ir(body.len() as u64) {
                    ids.push(MG_TOK_START);
                    ids.extend(tok.encode_plain("assistant to=user"));
                    ids.push(MG_TOK_MESSAGE);
                    ids.extend(tok.encode_plain(&body));
                    ids.push(MG_TOK_EOT);
                }
            } else if mg_non_empty_1236_ir(body.len() as u64)
                || !mg_non_empty_1236_ir(reasoning.len() as u64)
            {
                ids.push(MG_TOK_START);
                ids.extend(tok.encode_plain("assistant to=user"));
                ids.push(MG_TOK_MESSAGE);
                ids.extend(tok.encode_plain(&body));
                ids.push(MG_TOK_EOT);
            }
        } else if role_lc == "tool" {
            ids.push(MG_TOK_START);
            ids.extend(tok.encode_plain("tool"));
            ids.push(MG_TOK_MESSAGE);
            ids.extend(tok.encode_plain(&body));
            ids.push(MG_TOK_EOT);
        } else {
            ids.push(MG_TOK_START);
            ids.extend(tok.encode_plain("user"));
            ids.push(MG_TOK_MESSAGE);
            ids.extend(tok.encode_plain(&body));
            ids.push(MG_TOK_EOT);
        }
    }

    // Generation prompt: `<|start|>assistant`
    ids.push(MG_TOK_START);
    ids.extend(tok.encode_plain("assistant"));
    ids
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MgChannelState {
    Header = 0,
    Reasoning = 1,
    Visible = 2,
    ToolCall = 3,
}

impl MgChannelState {
    pub fn from_ir(tag: u64) -> Self {
        match tag {
            1 => Self::Reasoning,
            2 => Self::Visible,
            3 => Self::ToolCall,
            _ => Self::Header,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BareHeaderMatch {
    No,
    Prefix,
    Complete { is_to_self: bool, recipient: String },
}

#[inline]
pub fn is_mg_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
pub fn is_mg_ws_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
pub fn is_mg_recip_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-')
}

#[inline]
pub fn is_mg_constrain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

/// Classifies a bounded tail slice against `^\s?to=([A-Za-z0-9_.:-]+)(?:\s+constrain=[A-Za-z0-9_.-]+)?$`
/// (clean-room `#1261` bare-header detector bounded by `MG_BARE_HEADER_MAX_BYTES_SSOT`).
pub fn classify_bare_header(s: &str) -> BareHeaderMatch {
    let bytes = s.as_bytes();
    if !mg_bare_header_fits_1261_ir(bytes.len() as u64) {
        return BareHeaderMatch::No;
    }
    let mut i = 0usize;
    if is_mg_ws_byte(bytes[0]) {
        i = 1;
        if i == bytes.len() {
            return BareHeaderMatch::Prefix;
        }
    }
    let rem = &s[i..];
    if rem.len() < 3 {
        return if "to="[..rem.len()].eq_ignore_ascii_case(rem) {
            BareHeaderMatch::Prefix
        } else {
            BareHeaderMatch::No
        };
    }
    if !s[i..i + 3].eq_ignore_ascii_case("to=") {
        return BareHeaderMatch::No;
    }
    i += 3;
    if i == bytes.len() {
        return BareHeaderMatch::Prefix;
    }
    let recip_start = i;
    while i < bytes.len() && is_mg_recip_byte(bytes[i]) {
        i += 1;
    }
    if i == recip_start {
        return BareHeaderMatch::No;
    }
    let recipient = s[recip_start..i].to_string();
    let is_to_self = recipient.eq_ignore_ascii_case("self");
    if i == bytes.len() {
        return BareHeaderMatch::Complete {
            is_to_self,
            recipient,
        };
    }
    if !is_mg_ws_byte(bytes[i]) {
        return BareHeaderMatch::No;
    }
    while i < bytes.len() && is_mg_ws_byte(bytes[i]) {
        i += 1;
    }
    if i == bytes.len() {
        return BareHeaderMatch::Prefix;
    }
    let crem = &s[i..];
    if crem.len() < 10 {
        return if "constrain="[..crem.len()].eq_ignore_ascii_case(crem) {
            BareHeaderMatch::Prefix
        } else {
            BareHeaderMatch::No
        };
    }
    if !s[i..i + 10].eq_ignore_ascii_case("constrain=") {
        return BareHeaderMatch::No;
    }
    i += 10;
    if i == bytes.len() {
        return BareHeaderMatch::Prefix;
    }
    let val_start = i;
    while i < bytes.len() && is_mg_constrain_byte(bytes[i]) {
        i += 1;
    }
    if i == bytes.len() && i > val_start {
        BareHeaderMatch::Complete {
            is_to_self,
            recipient,
        }
    } else {
        BareHeaderMatch::No
    }
}

pub const ATEM_OPEN_TAG: &str = MG_ATEM_OPEN_TAG_1442_SSOT;
pub const ATEM_CLOSE_TAG: &str = MG_ATEM_CLOSE_TAG_1442_SSOT;
pub const ATEM_INVOKE_OPEN_TAG: &str = MG_ATEM_INVOKE_OPEN_TAG_1545_SSOT;
pub const ATEM_INVOKE_CLOSE_TAG: &str = MG_ATEM_INVOKE_CLOSE_TAG_1545_SSOT;
pub const ATEM_PARAM_OPEN_TAG: &str = MG_ATEM_PARAM_OPEN_TAG_1597_SSOT;
pub const ATEM_PARAM_CLOSE_TAG: &str = MG_ATEM_PARAM_CLOSE_TAG_1597_SSOT;

/// Extracts `to=<recipient>` from a channel header buffer (`assistant to=run.run constrain=json`).
pub fn extract_header_recipient(header_buf: &str) -> Option<String> {
    let lower = header_buf.to_ascii_lowercase();
    let idx = lower.find("to=")?;
    let start = idx + 3;
    let bytes = header_buf.as_bytes();
    let mut end = start;
    while end < bytes.len() && is_mg_recip_byte(bytes[end]) {
        end += 1;
    }
    if mg_header_span_nonempty_1442_ir(start as u64, end as u64) {
        Some(header_buf[start..end].to_string())
    } else {
        None
    }
}

/// Resolves a candidate ATEM / channel recipient name against declared `tools` using the
/// Lean 4 proved exact-match & `x.x` double-name unwrap gates (`#1310`).
pub fn resolve_declared_tool_name<'a>(
    raw: &str,
    tools: &'a [OpenAiToolDef],
    tools_active: bool,
    inside_fence: bool,
) -> Option<&'a OpenAiToolDef> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let exact = tools.iter().find(|t| t.name.eq_ignore_ascii_case(trimmed));
    let split_idx = mg_atem_double_name_split_idx_1310_ir(trimmed.len() as u64) as usize;
    let doubled = if split_idx > 0 && trimmed.as_bytes().get(split_idx) == Some(&b'.') {
        let left = &trimmed[..split_idx];
        let right = &trimmed[split_idx + 1..];
        if left.eq_ignore_ascii_case(right) {
            tools.iter().find(|t| t.name.eq_ignore_ascii_case(left))
        } else {
            None
        }
    } else {
        None
    };
    let mode = mg_atem_match_mode_1310_ir(exact.is_some(), doubled.is_some());
    if !mg_atem_should_extract_1310_ir(tools_active, inside_fence, mode) {
        return None;
    }
    if mode == 1 {
        exact
    } else {
        doubled
    }
}

/// Looks up `properties.<param_name>`'s resolved JSON Schema type (`#1310`, `#1669`),
/// traversing local RFC 6901 `$ref`, `allOf`, `anyOf`/`oneOf`, `"type": [...]`, and `"enum"`/`"const"`.
#[inline]
pub fn lookup_tool_param_schema_type(tool: &OpenAiToolDef, param_name: &str) -> Option<String> {
    super::resolve_tool_param_schema_type(tool, param_name).map(str::to_string)
}

/// Coerces an ATEM string parameter value to its declared JSON Schema type (`#1310`, `#1669`).
#[inline]
pub fn coerce_atem_param_to_json(raw: &str, schema_type: Option<&str>) -> String {
    super::coerce_tool_param_to_json_1669(raw, schema_type)
}

pub fn find_ascii_ci(haystack: &str, needle_lower: &str, start: usize) -> Option<usize> {
    if start >= haystack.len() || needle_lower.is_empty() {
        return None;
    }
    let h = &haystack.as_bytes()[start..];
    let n = needle_lower.as_bytes();
    if n.len() > h.len() {
        return None;
    }
    for i in 0..=h.len() - n.len() {
        if h[i..i + n.len()].eq_ignore_ascii_case(n) {
            return Some(start + i);
        }
    }
    None
}

pub fn extract_xml_attr(tag_attrs: &str, attr_name: &str) -> Option<String> {
    let mut pos = 0usize;
    let bytes = tag_attrs.as_bytes();
    while let Some(idx) = find_ascii_ci(tag_attrs, attr_name, pos) {
        let before_ok = idx == 0 || is_mg_ws_byte(bytes[idx - 1]);
        let mut cur = idx + attr_name.len();
        while cur < bytes.len() && is_mg_ws_byte(bytes[cur]) {
            cur += 1;
        }
        if before_ok && cur < bytes.len() && bytes[cur] == b'=' {
            cur += 1;
            while cur < bytes.len() && is_mg_ws_byte(bytes[cur]) {
                cur += 1;
            }
            if cur < bytes.len() && (bytes[cur] == b'"' || bytes[cur] == b'\'') {
                let q = bytes[cur];
                cur += 1;
                let val_start = cur;
                while cur < bytes.len() && bytes[cur] != q {
                    cur += 1;
                }
                if cur < bytes.len() {
                    return Some(tag_attrs[val_start..cur].to_string());
                }
            }
        }
        pos = idx + 1;
    }
    None
}

#[inline]
fn count_non_ascii_ws_bytes_1566(s: &str) -> u64 {
    s.bytes()
        .filter(|&b| !is_ascii_ws_byte_1566_ir(b as u64))
        .count() as u64
}

fn format_atem_tool_call_from_body(body: &str, tool: &OpenAiToolDef) -> Option<String> {
    let mut kv_pairs: Vec<String> = Vec::new();
    let mut p_cur = 0usize;
    let mut saw_param = false;
    while let Some(p_start) = find_ascii_ci(body, "<atem:parameter", p_cur) {
        // Issue `#1566` (basalt#4956/#4958): reject stray non-whitespace text before the first
        // `<atem:parameter>` or between consecutive parameters (e.g. a literal `</atem:parameter>`
        // inside a string value leaving trailing text before the next parameter).
        if !mg_atem_param_gap_ws_only_1566_ir(count_non_ascii_ws_bytes_1566(&body[p_cur..p_start]))
        {
            return None;
        }
        let p_gt_rel = body[p_start..].find('>')?;
        let p_open_end = p_start + p_gt_rel + 1;
        let p_attrs = &body[p_start + "<atem:parameter".len()..p_start + p_gt_rel];
        let p_close_opt = find_ascii_ci(body, "</atem:parameter>", p_open_end);
        let p_next_open_opt = find_ascii_ci(body, "<atem:parameter", p_open_end);
        let p_end = mg_atem_invoke_body_end_1467_ir(
            p_close_opt.unwrap_or(0) as u64,
            p_close_opt.is_some(),
            p_next_open_opt.unwrap_or(0) as u64,
            p_next_open_opt.is_some(),
            body.len() as u64,
        ) as usize;
        let p_used_close = mg_atem_invoke_used_close_1467_ir(
            p_close_opt.unwrap_or(0) as u64,
            p_close_opt.is_some(),
            p_next_open_opt.unwrap_or(0) as u64,
            p_next_open_opt.is_some(),
            body.len() as u64,
        );
        let p_val = &body[p_open_end..p_end];
        p_cur = if p_used_close {
            p_end + "</atem:parameter>".len()
        } else {
            p_end
        };
        saw_param = true;
        if let Some(p_name) = extract_xml_attr(p_attrs, "name") {
            let stype = lookup_tool_param_schema_type(tool, &p_name);
            let json_v = coerce_atem_param_to_json(p_val, stype.as_deref());
            kv_pairs.push(format!("\"{}\":{}", json_escape(&p_name), json_v));
        }
    }

    if saw_param {
        // Issue `#1566`: reject any non-whitespace trailing text or duplicate `</atem:parameter>`
        // after the final closed parameter up to `</atem:invoke>`.
        if !mg_atem_param_gap_ws_only_1566_ir(count_non_ascii_ws_bytes_1566(&body[p_cur..])) {
            return None;
        }
    } else if find_ascii_ci(body, "</atem:parameter>", 0).is_some() {
        return None;
    }

    let args_json = if !kv_pairs.is_empty() {
        format!("{{{}}}", kv_pairs.join(","))
    } else {
        let b_trim = body.trim();
        if matches!(parse_json(b_trim), Ok(JsonVal::Object(_))) {
            b_trim.to_string()
        } else {
            "{}".to_string()
        }
    };
    Some(format!(
        "{{\"name\":\"{}\",\"arguments\":{}}}",
        json_escape(&tool.name),
        args_json
    ))
}

/// Parses `<atem:invoke name="...">...</atem:invoke>` entries inside an ATEM block into
/// canonical `{"name":"...","arguments":{...}}` JSON strings (`#1310`, hardened in `#1467`
/// against omitted `</atem:invoke>` / `</atem:parameter>` tags via Lean 4 non-crossing bounds,
/// and in `#1545` against omitted `<atem:invoke>` openers inside `to=<tool>` channels).
pub fn parse_atem_block_tool_calls(
    block: &str,
    tools: &[OpenAiToolDef],
    tools_active: bool,
    fallback_tool: Option<&OpenAiToolDef>,
) -> Vec<String> {
    // Issue `#1756` (`tessera#5377`): scan for `</atem:function_calls>` outside closed
    // `<atem:parameter ...>...</atem:parameter>` spans so literal closer tags in arguments
    // cannot truncate or drop valid tool calls.
    let effective_block = if let Some(fc_close) = super::find_tag_closer_outside_params_ci_1756(
        block,
        ATEM_PARAM_OPEN_TAG,
        ATEM_PARAM_CLOSE_TAG,
        ATEM_CLOSE_TAG,
        0,
    ) {
        &block[..fc_close]
    } else {
        block
    };
    let mut out = Vec::new();
    let mut cursor = 0usize;
    let mut saw_invoke_open = false;
    while let Some(inv_start) = find_ascii_ci(effective_block, ATEM_INVOKE_OPEN_TAG, cursor) {
        saw_invoke_open = true;
        let Some(gt_rel) = effective_block[inv_start..].find('>') else {
            break;
        };
        let open_end = inv_start + gt_rel + 1;
        let attrs = &effective_block[inv_start + ATEM_INVOKE_OPEN_TAG.len()..inv_start + gt_rel];
        let self_closing = attrs.trim_end().ends_with('/');
        let (body, next_cursor) = if self_closing {
            ("", open_end)
        } else {
            let close_opt = super::find_tag_closer_outside_params_ci_1756(
                effective_block,
                ATEM_PARAM_OPEN_TAG,
                ATEM_PARAM_CLOSE_TAG,
                ATEM_INVOKE_CLOSE_TAG,
                open_end,
            );
            let next_open_opt = super::find_tag_closer_outside_params_ci_1756(
                effective_block,
                ATEM_PARAM_OPEN_TAG,
                ATEM_PARAM_CLOSE_TAG,
                ATEM_INVOKE_OPEN_TAG,
                open_end,
            );
            let body_end = mg_atem_invoke_body_end_1467_ir(
                close_opt.unwrap_or(0) as u64,
                close_opt.is_some(),
                next_open_opt.unwrap_or(0) as u64,
                next_open_opt.is_some(),
                effective_block.len() as u64,
            ) as usize;
            let used_close = mg_atem_invoke_used_close_1467_ir(
                close_opt.unwrap_or(0) as u64,
                close_opt.is_some(),
                next_open_opt.unwrap_or(0) as u64,
                next_open_opt.is_some(),
                effective_block.len() as u64,
            );
            let next_c = if used_close {
                body_end + ATEM_INVOKE_CLOSE_TAG.len()
            } else {
                body_end
            };
            (&effective_block[open_end..body_end], next_c)
        };
        cursor = next_cursor;

        let resolved = extract_xml_attr(attrs, "name")
            .and_then(|n| resolve_declared_tool_name(&n, tools, tools_active, false))
            .or(fallback_tool);
        let Some(tool) = resolved else {
            continue;
        };

        let Some(formatted) = format_atem_tool_call_from_body(body, tool) else {
            // Issue `#1566`: fail closed on malformed/truncated invocation while preserving
            // previously completed valid invocations in `out`.
            break;
        };
        out.push(formatted);
    }
    // Issue `#1545` (Strata#11818): inside `to=<declared_tool><|message|>`, models may omit the
    // `<atem:invoke>` opener and jump straight to `<atem:parameter ...>...</atem:invoke>`.
    let has_param_open = find_ascii_ci(effective_block, "<atem:parameter", 0).is_some();
    if mg_atem_tool_channel_fallback_param_ok_1545_ir(
        tools_active,
        saw_invoke_open,
        has_param_open,
        fallback_tool.is_some(),
    ) {
        if let Some(tool) = fallback_tool {
            let body =
                if let Some(inv_close) = find_ascii_ci(effective_block, ATEM_INVOKE_CLOSE_TAG, 0) {
                    &effective_block[..inv_close]
                } else {
                    effective_block
                };
            if let Some(formatted) = format_atem_tool_call_from_body(body, tool) {
                out.push(formatted);
            }
        }
    }
    out
}

/// Streaming byte/char-invariant markdown code-fence (` ``` ` / `~~~`) and inline-code (`` ` ``)
/// state tracker so ATEM examples inside markdown code blocks are never extracted (`#1310`).
#[derive(Debug, Default)]
pub struct MarkdownFenceTracker {
    in_code_fence: bool,
    open_fence_char: u8,
    open_fence_len: usize,
    in_inline_code: bool,
    open_inline_ticks: usize,
    at_line_start: bool,
    line_lead_spaces: usize,
    line_fence_char: u8,
    line_fence_run: usize,
    line_only_fence_and_ws: bool,
    pending_inline_ticks: usize,
    prev_ch: char,
    pending_prev_was_alnum: bool,
}

impl MarkdownFenceTracker {
    pub fn new() -> Self {
        Self {
            at_line_start: true,
            line_only_fence_and_ws: true,
            ..Self::default()
        }
    }

    pub fn reset_line(&mut self) {
        self.at_line_start = true;
        self.line_lead_spaces = 0;
        self.line_fence_char = 0;
        self.line_fence_run = 0;
        self.line_only_fence_and_ws = true;
    }

    fn flush_pending_inline_ticks_before(&mut self, next_ch: Option<char>) {
        if self.pending_inline_ticks == 0 {
            return;
        }
        let n = self.pending_inline_ticks;
        let prev_alnum = self.pending_prev_was_alnum;
        self.pending_inline_ticks = 0;
        self.pending_prev_was_alnum = false;
        let is_arity = n == 1 && prev_alnum && next_ch.is_some_and(|c| c.is_ascii_digit());
        let next_open = crate::generated_low_ir::think_inline_code_run_next_1765_ir(
            self.in_inline_code,
            self.in_code_fence,
            self.open_inline_ticks as u64,
            b'`' as u64,
            n as u64,
            is_arity,
        ) as usize;
        self.open_inline_ticks = next_open;
        self.in_inline_code = next_open > 0;
    }

    pub fn flush_pending_inline_ticks(&mut self) {
        self.flush_pending_inline_ticks_before(None);
    }

    /// Returns whether the NEXT character `ch` sits inside a fenced code block or inline code span.
    pub fn is_inside_code_before(&mut self, ch: char) -> bool {
        if ch != '`' {
            self.flush_pending_inline_ticks_before(Some(ch));
        }
        self.in_code_fence || self.in_inline_code
    }

    pub fn step_char(&mut self, ch: char) {
        if ch == '\n' {
            self.flush_pending_inline_ticks_before(Some('\n'));
            if self.in_code_fence
                && self.line_only_fence_and_ws
                && self.line_fence_char == self.open_fence_char
                && self.line_fence_run >= self.open_fence_len
            {
                self.in_code_fence = false;
                self.open_fence_char = 0;
                self.open_fence_len = 0;
            }
            self.reset_line();
            self.prev_ch = '\n';
            return;
        }
        if ch == '\r' {
            return;
        }
        if self.at_line_start {
            if ch == ' ' && self.line_fence_run == 0 && self.line_lead_spaces < 3 {
                self.line_lead_spaces += 1;
                self.prev_ch = ch;
                return;
            }
            if (ch == '`' || ch == '~')
                && (self.line_fence_run == 0 || self.line_fence_char == ch as u8)
            {
                self.line_fence_char = ch as u8;
                self.line_fence_run += 1;
                if ch == '`' && !self.in_code_fence {
                    if self.pending_inline_ticks == 0 {
                        self.pending_prev_was_alnum = self.prev_ch.is_ascii_alphanumeric();
                    }
                    self.pending_inline_ticks += 1;
                }
                if !self.in_code_fence && self.line_fence_run >= 3 {
                    self.in_code_fence = true;
                    self.open_fence_char = self.line_fence_char;
                    self.open_fence_len = self.line_fence_run;
                    self.pending_inline_ticks = 0;
                    self.pending_prev_was_alnum = false;
                    self.in_inline_code = false;
                    self.open_inline_ticks = 0;
                    self.line_only_fence_and_ws = false; // opener line cannot also close itself
                } else if self.in_code_fence && self.line_only_fence_and_ws {
                    // potential closing fence line
                } else if self.in_code_fence && !self.line_only_fence_and_ws {
                    // extra chars on opener fence line (e.g. ````)
                    if self.line_fence_char == self.open_fence_char
                        && self.line_fence_run > self.open_fence_len
                    {
                        self.open_fence_len = self.line_fence_run;
                    }
                }
                self.prev_ch = ch;
                return;
            }
            // End of leading spaces / fence-char run on this line
            self.at_line_start = false;
            if self.in_code_fence {
                if ch != ' ' && ch != '\t' {
                    self.line_only_fence_and_ws = false;
                }
                self.prev_ch = ch;
                return;
            }
            self.flush_pending_inline_ticks_before(Some(ch));
        }

        if self.in_code_fence {
            if ch != ' ' && ch != '\t' {
                self.line_only_fence_and_ws = false;
            }
            self.prev_ch = ch;
            return;
        }

        if ch == '`' {
            if self.pending_inline_ticks == 0 {
                self.pending_prev_was_alnum = self.prev_ch.is_ascii_alphanumeric();
            }
            self.pending_inline_ticks += 1;
        } else {
            self.flush_pending_inline_ticks_before(Some(ch));
        }
        self.prev_ch = ch;
    }

    pub fn step_str(&mut self, s: &str) {
        for ch in s.chars() {
            self.step_char(ch);
        }
    }
}

/// Builds the deterministic forced-close transition sequence (`#1275`, `basalt#3523`):
/// `<|eom|><|start|>assistant to=user<|message|>` so the model lands directly inside the visible
/// user channel instead of choosing `to=self` again after reasoning-budget exhaustion.
pub fn build_mg_budget_close_tokens(tok: &QwenBpeTokenizer) -> Vec<u32> {
    let mut seq = Vec::with_capacity(8);
    seq.push(MG_TOK_EOM);
    seq.push(MG_TOK_START);
    seq.extend(tok.encode_plain("assistant to=user"));
    seq.push(MG_TOK_MESSAGE);
    seq
}

/// Helper to locate the largest valid UTF-8 char boundary `<= idx` inside `s`.
#[inline]
fn floor_utf8_boundary_1583(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Incremental state machine for live ATEM / tool-channel `StreamDelta::ToolCallStart` +
/// `StreamDelta::ToolCallArgs` emission (`#1583`).
///
/// Streams string/untyped `<atem:parameter>` payloads in ~16-byte chunks with a 22-byte
/// closing-tag holdback (`"</atem:function_calls>"`.len() == 22) so concatenated
/// `ToolCallArgs` deltas are byte-for-byte identical to `parse_atem_block_tool_calls`
/// (`stream: true == stream: false`), while keeping undeclared tools fail-closed (`#1483`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum AtemLiveState {
    Idle {
        lookahead: String,
    },
    InInvokeTag {
        tag_buf: String,
    },
    BetweenParams {
        lookahead: String,
    },
    InParamOpenTag {
        tag_buf: String,
    },
    InParamStringVal {
        hold: String,
    },
    InParamBufferedVal {
        schema_type: String,
        buf: String,
    },
    RawJson {
        depth: usize,
        in_string: bool,
        escape: bool,
        pending: String,
    },
}

impl Default for AtemLiveState {
    fn default() -> Self {
        Self::Idle {
            lookahead: String::new(),
        }
    }
}

#[derive(Debug, Default)]
struct AtemLiveToolStreamer {
    next_call_index: usize,
    active_index: Option<usize>,
    active_tool: Option<OpenAiToolDef>,
    emitted_params: usize,
    state: AtemLiveState,
}

impl AtemLiveToolStreamer {
    const HOLD_TAIL_BYTES: usize = MG_ATEM_HOLD_TAIL_BYTES_1597_SSOT;
    const FLUSH_STEP_BYTES: usize = MG_ATEM_FLUSH_STEP_BYTES_1597_SSOT;

    fn close_active_call<F>(&mut self, emit_closing_brace: bool, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if let Some(idx) = self.active_index.take() {
            if emit_closing_brace {
                let tail = if self.emitted_params == 0 { "{}" } else { "}" };
                on_event(StreamDelta::ToolCallArgs {
                    index: idx,
                    arguments_delta: tail,
                });
            }
        }
        self.active_tool = None;
        self.emitted_params = 0;
        self.state = AtemLiveState::Idle {
            lookahead: String::new(),
        };
    }

    fn open_call<F>(&mut self, tool: OpenAiToolDef, on_event: &mut F) -> usize
    where
        F: FnMut(StreamDelta<'_>),
    {
        let idx = self.next_call_index;
        self.next_call_index += 1;
        on_event(StreamDelta::ToolCallStart {
            index: idx,
            name: &tool.name,
        });
        self.active_index = Some(idx);
        self.active_tool = Some(tool);
        self.emitted_params = 0;
        idx
    }

    fn begin_param_from_tag<F>(&mut self, tag_buf: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        let (Some(idx), Some(tool)) = (self.active_index, self.active_tool.as_ref()) else {
            self.state = AtemLiveState::BetweenParams {
                lookahead: String::new(),
            };
            return;
        };
        let Some(p_name) = extract_xml_attr(tag_buf, "name") else {
            self.state = AtemLiveState::BetweenParams {
                lookahead: String::new(),
            };
            return;
        };
        let stype = lookup_tool_param_schema_type(tool, &p_name);
        let prefix = if self.emitted_params == 0 {
            format!("{{\"{}\":", json_escape(&p_name))
        } else {
            format!(",\"{}\":", json_escape(&p_name))
        };
        self.emitted_params += 1;
        match stype.as_deref() {
            None | Some("string") => {
                let open_str = format!("{prefix}\"");
                on_event(StreamDelta::ToolCallArgs {
                    index: idx,
                    arguments_delta: &open_str,
                });
                self.state = AtemLiveState::InParamStringVal {
                    hold: String::new(),
                };
            }
            Some(other) => {
                on_event(StreamDelta::ToolCallArgs {
                    index: idx,
                    arguments_delta: &prefix,
                });
                self.state = AtemLiveState::InParamBufferedVal {
                    schema_type: other.to_string(),
                    buf: String::new(),
                };
            }
        }
    }

    /// Returns `true` while streaming inside an open `<atem:parameter ...>` value span (`#1756`).
    #[inline]
    fn is_in_param_value_1756(&self) -> bool {
        matches!(
            self.state,
            AtemLiveState::InParamStringVal { .. } | AtemLiveState::InParamBufferedVal { .. }
        )
    }

    fn match_param_val_delimiter(buf: &str) -> Option<(usize, u8)> {
        // Returns `(delimiter_len, kind)`:
        // 1 = </atem:parameter>, 4 = <atem:parameter<ws/gt> (omitted closing tag).
        // Issue `#1756` (`tessera#5377`): literal `</atem:invoke>` and `</atem:function_calls>`
        // inside an open parameter value are preserved as parameter payload rather than
        // prematurely closing the invocation; omitted `</atem:parameter>` at true block end
        // is still recovered cleanly in `finish_block` / `parse_atem_block_tool_calls`.
        let close_param = ATEM_PARAM_CLOSE_TAG;
        let next_param = ATEM_PARAM_OPEN_TAG;
        if buf.len() >= close_param.len()
            && buf[buf.len() - close_param.len()..].eq_ignore_ascii_case(close_param)
        {
            return Some((close_param.len(), 1));
        }
        if buf.len() > next_param.len() {
            let last = buf.as_bytes()[buf.len() - 1];
            if (is_mg_ws_byte(last) || last == b'>')
                && buf[buf.len() - next_param.len() - 1..buf.len() - 1]
                    .eq_ignore_ascii_case(next_param)
            {
                return Some((next_param.len() + 1, 4));
            }
        }
        None
    }

    fn push_str<F>(
        &mut self,
        s: &str,
        tools: &[OpenAiToolDef],
        tools_active: bool,
        fallback_tool: Option<&OpenAiToolDef>,
        on_event: &mut F,
    ) where
        F: FnMut(StreamDelta<'_>),
    {
        for ch in s.chars() {
            self.push_char(ch, tools, tools_active, fallback_tool, on_event);
        }
    }

    fn push_char<F>(
        &mut self,
        ch: char,
        tools: &[OpenAiToolDef],
        tools_active: bool,
        fallback_tool: Option<&OpenAiToolDef>,
        on_event: &mut F,
    ) where
        F: FnMut(StreamDelta<'_>),
    {
        if !tools_active {
            return;
        }
        let cur = std::mem::take(&mut self.state);
        match cur {
            AtemLiveState::Idle { mut lookahead } => {
                if lookahead.is_empty() && ch == '{' {
                    if let Some(fb) = fallback_tool {
                        let idx = self.open_call(fb.clone(), on_event);
                        on_event(StreamDelta::ToolCallArgs {
                            index: idx,
                            arguments_delta: "{",
                        });
                        self.state = AtemLiveState::RawJson {
                            depth: 1,
                            in_string: false,
                            escape: false,
                            pending: String::new(),
                        };
                        return;
                    }
                }
                if lookahead.is_empty() && ch.is_ascii() && is_mg_ws_byte(ch as u8) {
                    self.state = AtemLiveState::Idle { lookahead };
                    return;
                }
                lookahead.push(ch);
                let inv = ATEM_INVOKE_OPEN_TAG;
                let par = ATEM_PARAM_OPEN_TAG;
                if lookahead.len() > inv.len() {
                    let tail_start = lookahead.len() - inv.len() - 1;
                    let last = lookahead.as_bytes()[lookahead.len() - 1];
                    if (is_mg_ws_byte(last) || last == b'>' || last == b'/')
                        && lookahead[tail_start..lookahead.len() - 1].eq_ignore_ascii_case(inv)
                    {
                        if last == b'>' {
                            let resolved = fallback_tool.cloned();
                            if let Some(tool) = resolved {
                                self.open_call(tool, on_event);
                                self.state = AtemLiveState::BetweenParams {
                                    lookahead: String::new(),
                                };
                            } else {
                                self.state = AtemLiveState::Idle {
                                    lookahead: String::new(),
                                };
                            }
                        } else {
                            let mut tag_buf = String::new();
                            tag_buf.push(ch);
                            self.state = AtemLiveState::InInvokeTag { tag_buf };
                        }
                        return;
                    }
                }
                if fallback_tool.is_some() && lookahead.len() > par.len() {
                    let tail_start = lookahead.len() - par.len() - 1;
                    let last = lookahead.as_bytes()[lookahead.len() - 1];
                    if (is_mg_ws_byte(last) || last == b'>')
                        && lookahead[tail_start..lookahead.len() - 1].eq_ignore_ascii_case(par)
                    {
                        if let Some(fb) = fallback_tool {
                            self.open_call(fb.clone(), on_event);
                            if last == b'>' {
                                self.state = AtemLiveState::BetweenParams {
                                    lookahead: String::new(),
                                };
                            } else {
                                let mut tag_buf = String::new();
                                tag_buf.push(ch);
                                self.state = AtemLiveState::InParamOpenTag { tag_buf };
                            }
                            return;
                        }
                    }
                }
                if lookahead.len() > 64 {
                    let keep = floor_utf8_boundary_1583(&lookahead, lookahead.len() - 32);
                    lookahead.drain(..keep);
                }
                self.state = AtemLiveState::Idle { lookahead };
            }
            AtemLiveState::InInvokeTag { mut tag_buf } => {
                if ch == '>' {
                    let self_closing = tag_buf.trim_end().ends_with('/');
                    let resolved = extract_xml_attr(&tag_buf, "name")
                        .and_then(|n| resolve_declared_tool_name(&n, tools, tools_active, false))
                        .or(fallback_tool)
                        .cloned();
                    if let Some(tool) = resolved {
                        let idx = self.open_call(tool, on_event);
                        if self_closing {
                            on_event(StreamDelta::ToolCallArgs {
                                index: idx,
                                arguments_delta: "{}",
                            });
                            self.active_index = None;
                            self.active_tool = None;
                            self.emitted_params = 0;
                            self.state = AtemLiveState::Idle {
                                lookahead: String::new(),
                            };
                        } else {
                            self.state = AtemLiveState::BetweenParams {
                                lookahead: String::new(),
                            };
                        }
                    } else {
                        self.state = AtemLiveState::Idle {
                            lookahead: String::new(),
                        };
                    }
                } else {
                    tag_buf.push(ch);
                    self.state = AtemLiveState::InInvokeTag { tag_buf };
                }
            }
            AtemLiveState::BetweenParams { mut lookahead } => {
                lookahead.push(ch);
                let par = ATEM_PARAM_OPEN_TAG;
                let inv = ATEM_INVOKE_OPEN_TAG;
                if lookahead.len() > par.len() {
                    let tail_start = lookahead.len() - par.len() - 1;
                    let last = lookahead.as_bytes()[lookahead.len() - 1];
                    if (is_mg_ws_byte(last) || last == b'>')
                        && lookahead[tail_start..lookahead.len() - 1].eq_ignore_ascii_case(par)
                    {
                        if last == b'>' {
                            self.state = AtemLiveState::BetweenParams {
                                lookahead: String::new(),
                            };
                        } else {
                            let mut tag_buf = String::new();
                            tag_buf.push(ch);
                            self.state = AtemLiveState::InParamOpenTag { tag_buf };
                        }
                        return;
                    }
                }
                if lookahead.len() >= ATEM_INVOKE_CLOSE_TAG.len()
                    && lookahead[lookahead.len() - ATEM_INVOKE_CLOSE_TAG.len()..]
                        .eq_ignore_ascii_case(ATEM_INVOKE_CLOSE_TAG)
                {
                    self.close_active_call(true, on_event);
                    return;
                }
                if lookahead.len() >= ATEM_CLOSE_TAG.len()
                    && lookahead[lookahead.len() - ATEM_CLOSE_TAG.len()..]
                        .eq_ignore_ascii_case(ATEM_CLOSE_TAG)
                {
                    self.close_active_call(true, on_event);
                    return;
                }
                if lookahead.len() > inv.len() {
                    let tail_start = lookahead.len() - inv.len() - 1;
                    let last = lookahead.as_bytes()[lookahead.len() - 1];
                    if (is_mg_ws_byte(last) || last == b'>' || last == b'/')
                        && lookahead[tail_start..lookahead.len() - 1].eq_ignore_ascii_case(inv)
                    {
                        self.close_active_call(true, on_event);
                        let mut tag_buf = String::new();
                        if last != b'>' {
                            tag_buf.push(ch);
                            self.state = AtemLiveState::InInvokeTag { tag_buf };
                        }
                        return;
                    }
                }
                if lookahead.len() > 64 {
                    let keep = floor_utf8_boundary_1583(&lookahead, lookahead.len() - 32);
                    lookahead.drain(..keep);
                }
                self.state = AtemLiveState::BetweenParams { lookahead };
            }
            AtemLiveState::InParamOpenTag { mut tag_buf } => {
                if ch == '>' {
                    self.begin_param_from_tag(&tag_buf, on_event);
                } else {
                    tag_buf.push(ch);
                    self.state = AtemLiveState::InParamOpenTag { tag_buf };
                }
            }
            AtemLiveState::InParamStringVal { mut hold } => {
                hold.push(ch);
                if let Some((dlen, kind)) = Self::match_param_val_delimiter(&hold) {
                    let body = &hold[..hold.len() - dlen];
                    if let Some(idx) = self.active_index {
                        let closing = format!("{}\"", json_escape(body));
                        on_event(StreamDelta::ToolCallArgs {
                            index: idx,
                            arguments_delta: &closing,
                        });
                    }
                    match kind {
                        1 => {
                            self.state = AtemLiveState::BetweenParams {
                                lookahead: String::new(),
                            };
                        }
                        2 | 3 => {
                            self.close_active_call(true, on_event);
                        }
                        _ => {
                            let mut tag_buf = String::new();
                            if ch != '>' {
                                tag_buf.push(ch);
                                self.state = AtemLiveState::InParamOpenTag { tag_buf };
                            } else {
                                self.state = AtemLiveState::BetweenParams {
                                    lookahead: String::new(),
                                };
                            }
                        }
                    }
                    return;
                }
                if mg_atem_should_flush_streaming_1597_ir(
                    hold.len() as u64,
                    Self::HOLD_TAIL_BYTES as u64,
                    Self::FLUSH_STEP_BYTES as u64,
                ) {
                    let split = floor_utf8_boundary_1583(&hold, hold.len() - Self::HOLD_TAIL_BYTES);
                    if split > 0 {
                        if let Some(idx) = self.active_index {
                            let esc = json_escape(&hold[..split]);
                            if !esc.is_empty() {
                                on_event(StreamDelta::ToolCallArgs {
                                    index: idx,
                                    arguments_delta: &esc,
                                });
                            }
                        }
                        hold.drain(..split);
                    }
                }
                self.state = AtemLiveState::InParamStringVal { hold };
            }
            AtemLiveState::InParamBufferedVal {
                schema_type,
                mut buf,
            } => {
                buf.push(ch);
                if let Some((dlen, kind)) = Self::match_param_val_delimiter(&buf) {
                    let raw_val = &buf[..buf.len() - dlen];
                    let coerced = coerce_atem_param_to_json(raw_val, Some(&schema_type));
                    if let Some(idx) = self.active_index {
                        on_event(StreamDelta::ToolCallArgs {
                            index: idx,
                            arguments_delta: &coerced,
                        });
                    }
                    match kind {
                        1 => {
                            self.state = AtemLiveState::BetweenParams {
                                lookahead: String::new(),
                            };
                        }
                        2 | 3 => {
                            self.close_active_call(true, on_event);
                        }
                        _ => {
                            let mut tag_buf = String::new();
                            if ch != '>' {
                                tag_buf.push(ch);
                                self.state = AtemLiveState::InParamOpenTag { tag_buf };
                            } else {
                                self.state = AtemLiveState::BetweenParams {
                                    lookahead: String::new(),
                                };
                            }
                        }
                    }
                    return;
                }
                self.state = AtemLiveState::InParamBufferedVal { schema_type, buf };
            }
            AtemLiveState::RawJson {
                mut depth,
                mut in_string,
                mut escape,
                mut pending,
            } => {
                if depth == 0 {
                    self.state = AtemLiveState::RawJson {
                        depth: 0,
                        in_string: false,
                        escape: false,
                        pending,
                    };
                    return;
                }
                pending.push(ch);
                if in_string {
                    if escape {
                        escape = false;
                    } else if ch == '\\' {
                        escape = true;
                    } else if ch == '"' {
                        in_string = false;
                    }
                } else {
                    match ch {
                        '"' => in_string = true,
                        '{' => depth += 1,
                        '}' => depth = depth.saturating_sub(1),
                        _ => {}
                    }
                }
                if depth == 0 || pending.len() >= Self::FLUSH_STEP_BYTES {
                    if let Some(idx) = self.active_index {
                        if !pending.is_empty() {
                            on_event(StreamDelta::ToolCallArgs {
                                index: idx,
                                arguments_delta: &pending,
                            });
                            pending.clear();
                        }
                    }
                }
                if depth == 0 {
                    self.active_index = None;
                    self.active_tool = None;
                    self.emitted_params = 0;
                    self.state = AtemLiveState::Idle {
                        lookahead: String::new(),
                    };
                } else {
                    self.state = AtemLiveState::RawJson {
                        depth,
                        in_string,
                        escape,
                        pending,
                    };
                }
            }
        }
    }

    fn strip_unclosed_param_trailing_closers_1756(raw: &str) -> &str {
        let mut s = raw.trim_end();
        loop {
            let mut stripped = false;
            for tag in [ATEM_CLOSE_TAG, ATEM_INVOKE_CLOSE_TAG] {
                if s.len() >= tag.len() && s[s.len() - tag.len()..].eq_ignore_ascii_case(tag) {
                    s = s[..s.len() - tag.len()].trim_end();
                    stripped = true;
                }
            }
            if !stripped {
                break;
            }
        }
        s
    }

    fn finish_block<F>(&mut self, allow_unclosed_recovery: bool, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        let cur = std::mem::take(&mut self.state);
        match cur {
            AtemLiveState::InParamStringVal { hold } => {
                if allow_unclosed_recovery {
                    if let Some(idx) = self.active_index {
                        let cleaned = Self::strip_unclosed_param_trailing_closers_1756(&hold);
                        let tail = format!("{}\"", json_escape(cleaned));
                        on_event(StreamDelta::ToolCallArgs {
                            index: idx,
                            arguments_delta: &tail,
                        });
                    }
                    self.close_active_call(true, on_event);
                } else {
                    self.close_active_call(false, on_event);
                }
            }
            AtemLiveState::InParamBufferedVal { schema_type, buf } => {
                if allow_unclosed_recovery {
                    if let Some(idx) = self.active_index {
                        let cleaned = Self::strip_unclosed_param_trailing_closers_1756(&buf);
                        let coerced = coerce_atem_param_to_json(cleaned, Some(&schema_type));
                        on_event(StreamDelta::ToolCallArgs {
                            index: idx,
                            arguments_delta: &coerced,
                        });
                    }
                    self.close_active_call(true, on_event);
                } else {
                    self.close_active_call(false, on_event);
                }
            }
            AtemLiveState::BetweenParams { .. } => {
                self.close_active_call(allow_unclosed_recovery, on_event);
            }
            AtemLiveState::RawJson { pending, .. } => {
                if allow_unclosed_recovery && !pending.is_empty() {
                    if let Some(idx) = self.active_index {
                        on_event(StreamDelta::ToolCallArgs {
                            index: idx,
                            arguments_delta: &pending,
                        });
                    }
                }
                self.active_index = None;
                self.active_tool = None;
                self.emitted_params = 0;
                self.state = AtemLiveState::Idle {
                    lookahead: String::new(),
                };
            }
            _ => {
                self.close_active_call(false, on_event);
            }
        }
    }
}

/// Incremental JSON tool-call streamer shared by `NemoChonk` (`[TOOL_CALLS]name[ARGS]{...}`)
/// and `Inkling-2` (`{"name":"...","arguments":{...}}`) (`#1583`).
#[derive(Debug, Default)]
pub struct JsonLiveToolStreamer {
    next_call_index: usize,
    active_index: Option<usize>,
    utf8_buf: Vec<u8>,
    env_buf: String,
    env_scan_pos: usize,
    env_name_checked: bool,
    env_rejected: bool,
    env_live_emitted: usize,
    env_deferred_tools: Vec<OpenAiToolDef>,
    env_deferred_tools_active: bool,
    env_in_args: bool,
    env_args_is_string: bool,
    env_args_depth: usize,
    env_args_in_str: bool,
    env_args_escape: bool,
    env_args_done: bool,
}

impl JsonLiveToolStreamer {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn opened_calls(&self) -> usize {
        self.next_call_index
    }

    /// Direct mode (used by `NcChannelDecoder` once `[ARGS]` terminates the tool name):
    /// emits `StreamDelta::ToolCallStart` at the next monotonic index.
    pub fn open_call<F>(&mut self, name: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>) + ?Sized,
    {
        self.close_call(on_event);
        if name.is_empty() {
            return;
        }
        let idx = self.next_call_index;
        self.next_call_index += 1;
        self.active_index = Some(idx);
        self.utf8_buf.clear();
        on_event(StreamDelta::ToolCallStart { index: idx, name });
    }

    /// Direct mode: streams raw UTF-8 argument bytes as live `StreamDelta::ToolCallArgs`.
    pub fn push_args_bytes<F>(&mut self, bytes: &[u8], on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>) + ?Sized,
    {
        let Some(idx) = self.active_index else {
            return;
        };
        if bytes.is_empty() {
            return;
        }
        self.utf8_buf.extend_from_slice(bytes);
        Self::drain_utf8(&mut self.utf8_buf, |s| {
            on_event(StreamDelta::ToolCallArgs {
                index: idx,
                arguments_delta: s,
            });
        });
    }

    /// Direct mode: flushes any pending UTF-8 bytes and closes the active call slot.
    pub fn close_call<F>(&mut self, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>) + ?Sized,
    {
        if let Some(idx) = self.active_index.take() {
            if !self.utf8_buf.is_empty() {
                let tail = String::from_utf8_lossy(&self.utf8_buf).into_owned();
                self.utf8_buf.clear();
                if !tail.is_empty() {
                    on_event(StreamDelta::ToolCallArgs {
                        index: idx,
                        arguments_delta: &tail,
                    });
                }
            }
        } else {
            self.utf8_buf.clear();
        }
    }

    /// Envelope mode (used by `Inkling-2`): begins a new `{"name":"...","arguments":{...}}` block.
    pub fn begin_envelope<F>(&mut self, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>) + ?Sized,
    {
        self.finish_envelope(on_event);
        self.env_buf.clear();
        self.env_scan_pos = 0;
        self.env_name_checked = false;
        self.env_rejected = false;
        self.env_live_emitted = 0;
        self.env_deferred_tools.clear();
        self.env_deferred_tools_active = false;
        self.env_in_args = false;
        self.env_args_is_string = false;
        self.env_args_depth = 0;
        self.env_args_in_str = false;
        self.env_args_escape = false;
        self.env_args_done = false;
    }

    /// Envelope mode: incrementally parses flat depth-1 `{"name":"...","arguments"|"parameters":{...}}`
    /// and emits `ToolCallStart` + live `ToolCallArgs` only when the Lean `#1604` live-eligibility
    /// invariant holds (`tool_envelope_live_eligible_1604_ir`). Arrays (`[...]`), reversed-key
    /// objects (`{"arguments":{"name":...},"name":...}`), and `"function"` wrappers defer cleanly
    /// BEFORE emitting any header so `stream: true` matches `stream: false` identically.
    pub fn push_envelope_bytes<F>(
        &mut self,
        bytes: &[u8],
        tools: &[OpenAiToolDef],
        tools_active: bool,
        on_event: &mut F,
    ) where
        F: FnMut(StreamDelta<'_>) + ?Sized,
    {
        if !tools_active || self.env_args_done || bytes.is_empty() {
            return;
        }
        self.utf8_buf.extend_from_slice(bytes);
        let mut decoded = String::new();
        Self::drain_utf8(&mut self.utf8_buf, |s| decoded.push_str(s));
        if decoded.is_empty() {
            return;
        }
        if self.env_rejected {
            // Retain deferred envelope bytes only when a prior envelope already live-streamed
            // so `finish_envelope` can flush it via the shared batch parser (`#1604`).
            if self.next_call_index > 0 {
                self.env_buf.push_str(&decoded);
            }
            return;
        }
        self.env_buf.push_str(&decoded);

        if !self.env_in_args {
            match Self::scan_envelope_top_level_header(&self.env_buf, tools, tools_active) {
                EnvelopeHeaderScan::NeedMore => return,
                EnvelopeHeaderScan::Defer => {
                    self.env_rejected = true;
                    if self.next_call_index > 0 {
                        self.env_deferred_tools = tools.to_vec();
                        self.env_deferred_tools_active = tools_active;
                    }
                    return;
                }
                EnvelopeHeaderScan::Ready {
                    name,
                    val_start,
                    is_string,
                } => {
                    self.env_name_checked = true;
                    let idx = self.next_call_index;
                    self.next_call_index += 1;
                    self.active_index = Some(idx);
                    self.env_live_emitted += 1;
                    self.env_in_args = true;
                    self.env_args_is_string = is_string;
                    self.env_args_depth = 0;
                    self.env_args_in_str = false;
                    self.env_args_escape = false;
                    self.env_scan_pos = if is_string { val_start + 1 } else { val_start };
                    on_event(StreamDelta::ToolCallStart {
                        index: idx,
                        name: &name,
                    });
                }
            }
        }

        if self.env_in_args && !self.env_args_done {
            let Some(idx) = self.active_index else {
                return;
            };
            let slice = &self.env_buf[self.env_scan_pos..];
            if slice.is_empty() {
                return;
            }
            if !self.env_args_is_string {
                let mut emit_end = 0usize;
                for (rel, ch) in slice.char_indices() {
                    let ch_end = rel + ch.len_utf8();
                    if self.env_args_in_str {
                        if self.env_args_escape {
                            self.env_args_escape = false;
                        } else if ch == '\\' {
                            self.env_args_escape = true;
                        } else if ch == '"' {
                            self.env_args_in_str = false;
                        }
                        emit_end = ch_end;
                    } else {
                        match ch {
                            '"' => {
                                self.env_args_in_str = true;
                                emit_end = ch_end;
                            }
                            '{' => {
                                self.env_args_depth += 1;
                                emit_end = ch_end;
                            }
                            '}' => {
                                self.env_args_depth = self.env_args_depth.saturating_sub(1);
                                emit_end = ch_end;
                                if self.env_args_depth == 0 {
                                    self.env_args_done = true;
                                    break;
                                }
                            }
                            _ => {
                                emit_end = ch_end;
                            }
                        }
                    }
                }
                if emit_end > 0 {
                    let chunk = &slice[..emit_end];
                    on_event(StreamDelta::ToolCallArgs {
                        index: idx,
                        arguments_delta: chunk,
                    });
                    self.env_scan_pos += emit_end;
                }
            } else {
                let mut out = String::new();
                let mut consumed = 0usize;
                let mut chars = slice.char_indices().peekable();
                while let Some((rel, ch)) = chars.next() {
                    if self.env_args_escape {
                        match ch {
                            '"' => out.push('"'),
                            '\\' => out.push('\\'),
                            '/' => out.push('/'),
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            'b' => out.push('\u{0008}'),
                            'f' => out.push('\u{000C}'),
                            'u' => {
                                // Wait until 4 hex digits are available
                                let rem = &slice[rel + 1..];
                                if rem.len() < 4 {
                                    break;
                                }
                                let hex = &rem[..4];
                                if let Ok(code) = u32::from_str_radix(hex, 16) {
                                    if let Some(c) = char::from_u32(code) {
                                        out.push(c);
                                    }
                                }
                                for _ in 0..4 {
                                    chars.next();
                                }
                                consumed = rel + 5;
                                self.env_args_escape = false;
                                continue;
                            }
                            other => out.push(other),
                        }
                        self.env_args_escape = false;
                        consumed = rel + ch.len_utf8();
                    } else if ch == '\\' {
                        self.env_args_escape = true;
                        consumed = rel + 1;
                    } else if ch == '"' {
                        self.env_args_done = true;
                        consumed = rel + 1;
                        break;
                    } else {
                        out.push(ch);
                        consumed = rel + ch.len_utf8();
                    }
                }
                self.env_scan_pos += consumed;
                if !out.is_empty() {
                    on_event(StreamDelta::ToolCallArgs {
                        index: idx,
                        arguments_delta: &out,
                    });
                }
            }
        }
    }

    pub fn finish_envelope<F>(&mut self, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>) + ?Sized,
    {
        if self.env_rejected
            && self.env_deferred_tools_active
            && crate::generated_low_ir::tool_envelope_deferred_fallback_1604_ir(
                self.env_live_emitted as u64,
                self.next_call_index as u64,
            )
        {
            if !self.utf8_buf.is_empty() {
                let tail = String::from_utf8_lossy(&self.utf8_buf).into_owned();
                self.env_buf.push_str(&tail);
            }
            let calls = crate::serving::parse_inkling_json_tool_calls_filtered(
                std::slice::from_ref(&self.env_buf),
                &self.env_deferred_tools,
            );
            for call in calls {
                let idx = self.next_call_index;
                self.next_call_index += 1;
                on_event(StreamDelta::ToolCallStart {
                    index: idx,
                    name: &call.name,
                });
                if !call.arguments_json.is_empty() {
                    on_event(StreamDelta::ToolCallArgs {
                        index: idx,
                        arguments_delta: &call.arguments_json,
                    });
                }
            }
        }
        self.active_index = None;
        self.utf8_buf.clear();
        self.env_buf.clear();
        self.env_scan_pos = 0;
        self.env_rejected = false;
        self.env_live_emitted = 0;
        self.env_deferred_tools.clear();
        self.env_deferred_tools_active = false;
    }

    fn drain_utf8(buf: &mut Vec<u8>, mut emit: impl FnMut(&str)) {
        loop {
            match std::str::from_utf8(buf) {
                Ok(s) => {
                    if !s.is_empty() {
                        emit(s);
                    }
                    buf.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        if let Ok(s) = std::str::from_utf8(&buf[..valid]) {
                            emit(s);
                        }
                        buf.drain(..valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        emit("\u{FFFD}");
                        buf.drain(..err_len);
                    } else {
                        break;
                    }
                }
            }
        }
    }

    /// Strict depth-1 JSON object header scanner (`#1604`).
    /// Never matches keys inside nested objects/arrays and enforces Lean 4
    /// `tool_envelope_live_eligible_1604_ir` before any `ToolCallStart` can fire.
    fn scan_envelope_top_level_header(
        src: &str,
        tools: &[OpenAiToolDef],
        tools_active: bool,
    ) -> EnvelopeHeaderScan {
        let bytes = src.as_bytes();
        let mut p = 0usize;
        while p < bytes.len() && is_mg_ws_byte(bytes[p]) {
            p += 1;
        }
        if p >= bytes.len() {
            return EnvelopeHeaderScan::NeedMore;
        }
        let is_root_obj = bytes[p] == b'{';
        if !crate::generated_low_ir::tool_envelope_live_eligible_1604_ir(
            is_root_obj,
            true,
            true,
            true,
            false,
        ) {
            return EnvelopeHeaderScan::Defer;
        }
        p += 1;

        let mut found_name: Option<String> = None;
        let mut expect_comma = false;
        loop {
            while p < bytes.len() && is_mg_ws_byte(bytes[p]) {
                p += 1;
            }
            if p >= bytes.len() {
                return EnvelopeHeaderScan::NeedMore;
            }
            if bytes[p] == b'}' {
                return EnvelopeHeaderScan::Defer;
            }
            if expect_comma {
                if bytes[p] != b',' {
                    return EnvelopeHeaderScan::Defer;
                }
                p += 1;
                while p < bytes.len() && is_mg_ws_byte(bytes[p]) {
                    p += 1;
                }
                if p >= bytes.len() {
                    return EnvelopeHeaderScan::NeedMore;
                }
            }
            if bytes[p] != b'"' {
                return EnvelopeHeaderScan::Defer;
            }
            let (key, next_p) = match Self::parse_json_string_at(src, p) {
                JsonScanStep::Complete(v) => v,
                JsonScanStep::NeedMore => return EnvelopeHeaderScan::NeedMore,
                JsonScanStep::Invalid => return EnvelopeHeaderScan::Defer,
            };
            p = next_p;
            while p < bytes.len() && is_mg_ws_byte(bytes[p]) {
                p += 1;
            }
            if p >= bytes.len() {
                return EnvelopeHeaderScan::NeedMore;
            }
            if bytes[p] != b':' {
                return EnvelopeHeaderScan::Defer;
            }
            p += 1;
            while p < bytes.len() && is_mg_ws_byte(bytes[p]) {
                p += 1;
            }
            if p >= bytes.len() {
                return EnvelopeHeaderScan::NeedMore;
            }

            if key == "function" {
                let _ = crate::generated_low_ir::tool_envelope_live_eligible_1604_ir(
                    true,
                    found_name.is_some(),
                    false,
                    false,
                    true,
                );
                return EnvelopeHeaderScan::Defer;
            }
            if key == "arguments" || key == "parameters" {
                let has_name = found_name.is_some();
                if !crate::generated_low_ir::tool_envelope_live_eligible_1604_ir(
                    true, has_name, true, has_name, false,
                ) {
                    return EnvelopeHeaderScan::Defer;
                }
                let first = bytes[p];
                if first == b'{' || first == b'"' {
                    return EnvelopeHeaderScan::Ready {
                        name: found_name.unwrap(),
                        val_start: p,
                        is_string: first == b'"',
                    };
                }
                return EnvelopeHeaderScan::Defer;
            }
            if key == "name" {
                if bytes[p] != b'"' {
                    return EnvelopeHeaderScan::Defer;
                }
                let (raw_name, val_end) = match Self::parse_json_string_at(src, p) {
                    JsonScanStep::Complete(v) => v,
                    JsonScanStep::NeedMore => return EnvelopeHeaderScan::NeedMore,
                    JsonScanStep::Invalid => return EnvelopeHeaderScan::Defer,
                };
                let trimmed = raw_name.trim().to_string();
                let allowed = crate::generated_low_ir::serving_tool_call_name_allowed_1483_ir(
                    tools_active,
                    crate::serving::is_declared_openai_tool_name(&trimmed, tools),
                );
                if !allowed || trimmed.is_empty() {
                    return EnvelopeHeaderScan::Defer;
                }
                found_name = Some(trimmed);
                p = val_end;
                expect_comma = true;
                continue;
            }
            // Any other depth-1 key (e.g. `"type":"function"`, `"id":"..."`): skip complete value.
            p = match Self::skip_json_value_at(src, p) {
                JsonScanStep::Complete(end) => end,
                JsonScanStep::NeedMore => return EnvelopeHeaderScan::NeedMore,
                JsonScanStep::Invalid => return EnvelopeHeaderScan::Defer,
            };
            expect_comma = true;
        }
    }

    fn parse_json_string_at(src: &str, quote_pos: usize) -> JsonScanStep<(String, usize)> {
        let bytes = src.as_bytes();
        if quote_pos >= bytes.len() || bytes[quote_pos] != b'"' {
            return JsonScanStep::Invalid;
        }
        let mut out = String::new();
        let mut esc = false;
        let slice = &src[quote_pos + 1..];
        let mut chars = slice.char_indices().peekable();
        while let Some((rel, ch)) = chars.next() {
            if esc {
                match ch {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'u' => {
                        let rem = &slice[rel + 1..];
                        if rem.len() < 4 {
                            return JsonScanStep::NeedMore;
                        }
                        let hex = &rem[..4];
                        let Ok(code) = u32::from_str_radix(hex, 16) else {
                            return JsonScanStep::Invalid;
                        };
                        if let Some(c) = char::from_u32(code) {
                            out.push(c);
                        }
                        for _ in 0..4 {
                            chars.next();
                        }
                    }
                    other => out.push(other),
                }
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                return JsonScanStep::Complete((out, quote_pos + 1 + rel + 1));
            } else {
                out.push(ch);
            }
        }
        JsonScanStep::NeedMore
    }

    fn skip_json_value_at(src: &str, start: usize) -> JsonScanStep<usize> {
        let bytes = src.as_bytes();
        if start >= bytes.len() {
            return JsonScanStep::NeedMore;
        }
        match bytes[start] {
            b'"' => match Self::parse_json_string_at(src, start) {
                JsonScanStep::Complete((_, end)) => JsonScanStep::Complete(end),
                JsonScanStep::NeedMore => JsonScanStep::NeedMore,
                JsonScanStep::Invalid => JsonScanStep::Invalid,
            },
            b'{' | b'[' => {
                let mut depth = 0usize;
                let mut in_str = false;
                let mut esc = false;
                for (rel, &b) in bytes[start..].iter().enumerate() {
                    if in_str {
                        if esc {
                            esc = false;
                        } else if b == b'\\' {
                            esc = true;
                        } else if b == b'"' {
                            in_str = false;
                        }
                    } else {
                        match b {
                            b'"' => in_str = true,
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => {
                                depth = depth.saturating_sub(1);
                                if depth == 0 {
                                    return JsonScanStep::Complete(start + rel + 1);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                JsonScanStep::NeedMore
            }
            _ => {
                let mut p = start;
                while p < bytes.len()
                    && !matches!(bytes[p], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
                {
                    p += 1;
                }
                if p == start {
                    JsonScanStep::Invalid
                } else if p >= bytes.len() {
                    JsonScanStep::NeedMore
                } else {
                    JsonScanStep::Complete(p)
                }
            }
        }
    }
}

enum EnvelopeHeaderScan {
    NeedMore,
    Defer,
    Ready {
        name: String,
        val_start: usize,
        is_string: bool,
    },
}

enum JsonScanStep<T> {
    Complete(T),
    NeedMore,
    Invalid,
}

/// Streaming channel decoder for `Muse-Glimmer-1.5` assistant turns:
/// separates `to=self<|message|>...<|eom|>` (`Reasoning`), `to=<tool><|message|>...<|eom|>` and
/// inline `<atem:function_calls>...</atem:function_calls>` (`ToolCall`, `#1310`), and
/// `to=user<|message|>...<|eot|>` (`Visible`), including bare `to=<recipient><|message|>`
/// transitions without preceding `<|start|>`/`<|eom|>` (`#1261`), and irreversible non-reentry
/// lockout once `reasoning_budget_tokens` is exhausted (`#1275`).
pub struct MgChannelDecoder {
    state: MgChannelState,
    budget_closed: bool,
    header_buf: String,
    bare_hold: String,
    prev_word_char: bool,
    pending_utf8: Vec<u8>,
    tools: Vec<OpenAiToolDef>,
    tools_active: bool,
    suppress_declared_tools: bool,
    active_tool: Option<OpenAiToolDef>,
    tool_payload_buf: String,
    fence: MarkdownFenceTracker,
    atem_hold: String,
    in_atem_block: bool,
    atem_bare_invoke: bool,
    atem_streamer: AtemLiveToolStreamer,
    pub visible: String,
    pub reasoning: String,
    pub tool_calls_json: Vec<String>,
}

impl Default for MgChannelDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MgChannelDecoder {
    pub fn new() -> Self {
        Self::with_tools(&[], None)
    }

    pub fn with_tools(tools: &[OpenAiToolDef], tool_choice: Option<&ToolChoice>) -> Self {
        let is_none = matches!(tool_choice, Some(ToolChoice::None));
        let tools_active = serving_tools_allow_call_1443_ir(!tools.is_empty(), is_none);
        let suppress_declared_tools =
            crate::generated_low_ir::mg_tool_choice_none_suppressed_1765_ir(
                !tools.is_empty(),
                is_none,
            );
        Self {
            state: MgChannelState::Header,
            budget_closed: false,
            header_buf: String::new(),
            bare_hold: String::with_capacity(MG_BARE_HEADER_MAX_BYTES_SSOT),
            prev_word_char: false,
            pending_utf8: Vec::new(),
            tools: tools.to_vec(),
            tools_active,
            suppress_declared_tools,
            active_tool: None,
            tool_payload_buf: String::new(),
            fence: MarkdownFenceTracker::new(),
            atem_hold: String::new(),
            in_atem_block: false,
            atem_bare_invoke: false,
            atem_streamer: AtemLiveToolStreamer::default(),
            visible: String::new(),
            reasoning: String::new(),
            tool_calls_json: Vec::new(),
        }
    }

    #[inline]
    pub fn is_reasoning(&self) -> bool {
        self.state == MgChannelState::Reasoning
    }

    #[inline]
    pub fn budget_closed(&self) -> bool {
        self.budget_closed
    }

    #[inline]
    pub fn set_budget_closed(&mut self, closed: bool) {
        self.budget_closed = closed;
    }

    pub fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending_utf8) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending_utf8.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if mg_non_empty_1236_ir(valid as u64) {
                        if let Ok(s) = std::str::from_utf8(&self.pending_utf8[..valid]) {
                            out.push_str(s);
                        }
                        self.pending_utf8.drain(..valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending_utf8.drain(..err_len);
                    } else {
                        break; // incomplete trailing multi-byte sequence
                    }
                }
            }
        }
        out
    }

    pub fn flush_utf8_lossy(&mut self) -> String {
        if !mg_non_empty_1236_ir(self.pending_utf8.len() as u64) {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_utf8).into_owned();
        self.pending_utf8.clear();
        s
    }

    pub fn flush_bare_hold<F>(&mut self, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if !mg_non_empty_1236_ir(self.bare_hold.len() as u64) {
            return;
        }
        let held = std::mem::take(&mut self.bare_hold);
        if let Some(&last) = held.as_bytes().last() {
            self.prev_word_char = is_mg_word_byte(last);
        }
        self.emit_text(&held, on_event);
    }

    pub fn push_body_text<F>(&mut self, piece: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        let mut combined = String::with_capacity(self.bare_hold.len() + piece.len());
        combined.push_str(&self.bare_hold);
        combined.push_str(piece);
        self.bare_hold.clear();

        let bytes = combined.as_bytes();
        let mut hold_start: Option<usize> = None;
        for (pos, ch) in combined.char_indices() {
            let rem_len = bytes.len() - pos;
            if !mg_bare_header_fits_1261_ir(rem_len as u64) {
                continue;
            }
            let starts_ws = ch.is_ascii() && is_mg_ws_byte(ch as u8);
            let boundary_ok = if starts_ws {
                true
            } else if pos == 0 {
                !self.prev_word_char
            } else {
                !is_mg_word_byte(bytes[pos - 1])
            };
            if !boundary_ok {
                continue;
            }
            if classify_bare_header(&combined[pos..]) != BareHeaderMatch::No {
                hold_start = Some(pos);
                break;
            }
        }

        if let Some(pos) = hold_start {
            if mg_non_empty_1236_ir(pos as u64) {
                let emit = &combined[..pos];
                if let Some(&last) = emit.as_bytes().last() {
                    self.prev_word_char = is_mg_word_byte(last);
                }
                self.emit_text(emit, on_event);
            }
            self.bare_hold.push_str(&combined[pos..]);
        } else if mg_non_empty_1236_ir(combined.len() as u64) {
            if let Some(&last) = combined.as_bytes().last() {
                self.prev_word_char = is_mg_word_byte(last);
            }
            self.emit_text(&combined, on_event);
        }
    }

    pub fn finalize_tool_channel(&mut self) {
        self.finalize_tool_channel_with_event(true, &mut |_| {});
    }

    pub fn finalize_tool_channel_with_event<F>(
        &mut self,
        allow_unclosed_recovery: bool,
        on_event: &mut F,
    ) where
        F: FnMut(StreamDelta<'_>),
    {
        self.atem_streamer
            .finish_block(allow_unclosed_recovery, on_event);
        let Some(tool) = self.active_tool.take() else {
            self.tool_payload_buf.clear();
            return;
        };
        let payload = std::mem::take(&mut self.tool_payload_buf);
        let trimmed = payload.trim();
        let has_atem_markup = find_ascii_ci(trimmed, "<atem:parameter", 0).is_some()
            || find_ascii_ci(trimmed, "</atem:parameter>", 0).is_some()
            || find_ascii_ci(trimmed, ATEM_INVOKE_OPEN_TAG, 0).is_some()
            || find_ascii_ci(trimmed, ATEM_OPEN_TAG, 0).is_some();
        if !allow_unclosed_recovery {
            let atem_closed = find_ascii_ci(trimmed, ATEM_INVOKE_CLOSE_TAG, 0).is_some()
                || find_ascii_ci(trimmed, ATEM_CLOSE_TAG, 0).is_some();
            if has_atem_markup && !atem_closed {
                return;
            }
            if !has_atem_markup
                && !trimmed.is_empty()
                && !matches!(parse_json(trimmed), Ok(JsonVal::Object(_)))
            {
                return;
            }
        }
        let parsed =
            parse_atem_block_tool_calls(trimmed, &self.tools, self.tools_active, Some(&tool));
        if !parsed.is_empty() {
            self.tool_calls_json.extend(parsed);
            return;
        }
        // Issue `#1566`: if the tool channel contained ATEM markup that failed closed in
        // `parse_atem_block_tool_calls` (e.g., literal `</atem:parameter>` or stray post-parameter
        // text), never synthesize a fallback `{"_raw":...}` tool_call that would falsely emit
        // `finish_reason: "tool_calls"`.
        if has_atem_markup {
            return;
        }
        let args_json = if trimmed.is_empty() {
            "{}".to_string()
        } else if matches!(parse_json(trimmed), Ok(JsonVal::Object(_))) {
            trimmed.to_string()
        } else {
            format!("{{\"_raw\":\"{}\"}}", json_escape(trimmed))
        };
        self.tool_calls_json.push(format!(
            "{{\"name\":\"{}\",\"arguments\":{}}}",
            json_escape(&tool.name),
            args_json
        ));
    }

    pub fn flush_atem_hold<F>(&mut self, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        self.flush_atem_hold_with_stop(true, on_event);
    }

    pub fn flush_atem_hold_with_stop<F>(&mut self, allow_unclosed_recovery: bool, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if self.atem_hold.is_empty() {
            self.in_atem_block = false;
            self.atem_bare_invoke = false;
            return;
        }
        let was_in_atem_block = self.in_atem_block;
        let held = std::mem::take(&mut self.atem_hold);
        self.in_atem_block = false;
        self.atem_bare_invoke = false;
        if was_in_atem_block {
            self.atem_streamer
                .finish_block(allow_unclosed_recovery, on_event);
            if !allow_unclosed_recovery {
                // Issue `#1583`: mid-call `max_tokens` truncation must fail closed and never
                // promote an unclosed ATEM block into `tool_calls_json`.
                return;
            }
        }
        if was_in_atem_block && (self.tools_active || self.suppress_declared_tools) {
            let extracted = parse_atem_block_tool_calls(
                &held,
                &self.tools,
                self.tools_active || self.suppress_declared_tools,
                None,
            );
            if self.suppress_declared_tools && !extracted.is_empty() {
                // Issue `#1765` Vuln 4: suppress declared ATEM tool markup under `tool_choice="none"`
                // without emitting to `visible` or `tool_calls_json`.
                return;
            }
            if mg_atem_eof_should_recover_1467_ir(
                was_in_atem_block,
                self.tools_active,
                extracted.len() as u64,
            ) {
                self.tool_calls_json.extend(extracted);
                return;
            }
        }
        self.fence.step_str(&held);
        self.visible.push_str(&held);
        on_event(StreamDelta::Visible(&held));
    }

    pub fn emit_visible_raw<F>(&mut self, text: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if text.is_empty() {
            return;
        }
        self.visible.push_str(text);
        on_event(StreamDelta::Visible(text));
    }

    pub fn emit_visible_with_atem<F>(&mut self, text: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if !self.tools_active && !self.suppress_declared_tools {
            self.emit_visible_raw(text, on_event);
            return;
        }
        let mut plain_buf = String::new();
        for ch in text.chars() {
            if self.in_atem_block {
                self.atem_hold.push(ch);
                if self.tools_active {
                    self.atem_streamer.push_char(
                        ch,
                        &self.tools,
                        self.tools_active,
                        None,
                        on_event,
                    );
                }
                let in_param_val = self.tools_active && self.atem_streamer.is_in_param_value_1756();
                let closed = if in_param_val {
                    false
                } else if self.atem_bare_invoke {
                    let close_tag_hit = mg_atem_close_tag_fits_1442_ir(
                        self.atem_hold.len() as u64,
                        ATEM_INVOKE_CLOSE_TAG.len() as u64,
                    ) && self.atem_hold
                        [self.atem_hold.len() - ATEM_INVOKE_CLOSE_TAG.len()..]
                        .eq_ignore_ascii_case(ATEM_INVOKE_CLOSE_TAG);
                    let self_close_hit = ch == '>'
                        && self.atem_hold.find('>').is_some_and(|gt_pos| {
                            let prev_slash = self.atem_hold[..gt_pos].trim_end().ends_with('/');
                            mg_atem_bare_invoke_self_close_1545_ir(
                                gt_pos as u64,
                                self.atem_hold.len() as u64,
                                prev_slash,
                            )
                        });
                    close_tag_hit || self_close_hit
                } else {
                    mg_atem_close_tag_fits_1442_ir(
                        self.atem_hold.len() as u64,
                        ATEM_CLOSE_TAG.len() as u64,
                    ) && self.atem_hold[self.atem_hold.len() - ATEM_CLOSE_TAG.len()..]
                        .eq_ignore_ascii_case(ATEM_CLOSE_TAG)
                };
                if closed {
                    if self.tools_active {
                        self.atem_streamer.finish_block(true, on_event);
                    }
                    let block = std::mem::take(&mut self.atem_hold);
                    self.in_atem_block = false;
                    self.atem_bare_invoke = false;
                    let check_active = self.tools_active || self.suppress_declared_tools;
                    let extracted =
                        parse_atem_block_tool_calls(&block, &self.tools, check_active, None);
                    if !extracted.is_empty() {
                        if self.tools_active {
                            self.tool_calls_json.extend(extracted);
                        }
                        // Under `tool_choice="none"` (`suppress_declared_tools`), drop the
                        // declared ATEM call cleanly so raw tool markup never leaks into `visible`.
                    } else {
                        // Undeclared tool inside ATEM block: preserve verbatim as visible text
                        self.fence.step_str(&block);
                        plain_buf.push_str(&block);
                    }
                }
                continue;
            }

            if !self.atem_hold.is_empty() {
                self.atem_hold.push(ch);
                if mg_atem_open_prefix_fits_1442_ir(
                    self.atem_hold.len() as u64,
                    ATEM_OPEN_TAG.len() as u64,
                ) && ATEM_OPEN_TAG[..self.atem_hold.len()].eq_ignore_ascii_case(&self.atem_hold)
                {
                    if mg_atem_open_tag_complete_1442_ir(
                        self.atem_hold.len() as u64,
                        ATEM_OPEN_TAG.len() as u64,
                    ) {
                        if !plain_buf.is_empty() {
                            self.emit_visible_raw(&plain_buf, on_event);
                            plain_buf.clear();
                        }
                        self.in_atem_block = true;
                        self.atem_bare_invoke = false;
                    }
                    continue;
                }
                // Issue `#1545` (TensorFold#12036): capture bare `<atem:invoke ...>` outside
                // code fences when `<atem:function_calls>` wrapper was omitted.
                if self.atem_hold.len() <= ATEM_INVOKE_OPEN_TAG.len()
                    && ATEM_INVOKE_OPEN_TAG[..self.atem_hold.len()]
                        .eq_ignore_ascii_case(&self.atem_hold)
                {
                    continue;
                }
                if self.atem_hold.len() == ATEM_INVOKE_OPEN_TAG.len() + 1 {
                    let match_invoke_tag = self.atem_hold[..ATEM_INVOKE_OPEN_TAG.len()]
                        .eq_ignore_ascii_case(ATEM_INVOKE_OPEN_TAG);
                    let boundary_ok =
                        (ch.is_ascii() && is_mg_ws_byte(ch as u8)) || ch == '>' || ch == '/';
                    if mg_atem_bare_invoke_open_ok_1545_ir(
                        self.tools_active || self.suppress_declared_tools,
                        false,
                        match_invoke_tag,
                        boundary_ok,
                    ) {
                        if !plain_buf.is_empty() {
                            self.emit_visible_raw(&plain_buf, on_event);
                            plain_buf.clear();
                        }
                        self.in_atem_block = true;
                        self.atem_bare_invoke = true;
                        if self.tools_active {
                            let seed = self.atem_hold.clone();
                            self.atem_streamer.push_str(
                                &seed,
                                &self.tools,
                                self.tools_active,
                                None,
                                on_event,
                            );
                        }
                        continue;
                    }
                }
                // Prefix mismatch: flush all bytes before `ch`, then re-process `ch` normally
                self.atem_hold.pop();
                let mismatch = std::mem::take(&mut self.atem_hold);
                self.fence.step_str(&mismatch);
                plain_buf.push_str(&mismatch);
            }

            let inside_code = self.fence.is_inside_code_before(ch);
            if ch == '<' && !inside_code {
                if !plain_buf.is_empty() {
                    self.emit_visible_raw(&plain_buf, on_event);
                    plain_buf.clear();
                }
                self.atem_hold.push('<');
            } else {
                self.fence.step_char(ch);
                plain_buf.push(ch);
            }
        }
        if !plain_buf.is_empty() {
            self.emit_visible_raw(&plain_buf, on_event);
        }
    }

    pub fn push_token<F>(&mut self, tok: &QwenBpeTokenizer, id: u32, on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        self.push_token_bytes(id, tok.decode_token_bytes(id), on_event);
    }

    pub fn push_token_bytes<F>(&mut self, id: u32, token_bytes: &[u8], mut on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if mg_is_channel_reset_tok_1236_ir(id as u64) {
            let tail = self.flush_utf8_lossy();
            if mg_non_empty_1236_ir(tail.len() as u64) && self.state != MgChannelState::Header {
                self.push_body_text(&tail, &mut on_event);
            }
            self.flush_bare_hold(&mut on_event);
            if self.state == MgChannelState::ToolCall {
                self.finalize_tool_channel_with_event(true, &mut on_event);
            } else if self.state == MgChannelState::Visible {
                self.flush_atem_hold(&mut on_event);
            }
            self.header_buf.clear();
            self.prev_word_char = false;
            self.state = MgChannelState::from_ir(mg_channel_next_state_with_budget_1275_ir(
                self.state as u64,
                id as u64,
                false,
                false,
                false,
                self.budget_closed,
            ));
            return;
        }
        if mg_is_channel_message_tok_1236_ir(id as u64) {
            let tail = self.flush_utf8_lossy();
            if mg_non_empty_1236_ir(tail.len() as u64) {
                match self.state {
                    MgChannelState::Header => self.header_buf.push_str(&tail),
                    MgChannelState::Reasoning
                    | MgChannelState::Visible
                    | MgChannelState::ToolCall => self.push_body_text(&tail, &mut on_event),
                }
            }
            let in_header = self.state == MgChannelState::Header;
            let header_recipient = if in_header {
                extract_header_recipient(&self.header_buf)
            } else {
                None
            };
            let header_is_self = in_header
                && (header_recipient
                    .as_deref()
                    .is_some_and(|r| r.eq_ignore_ascii_case("self"))
                    || self.header_buf.to_ascii_lowercase().contains("to=self"));
            let (bare_matched, bare_is_self, bare_recipient) = if !in_header {
                match classify_bare_header(&self.bare_hold) {
                    BareHeaderMatch::Complete {
                        is_to_self,
                        recipient,
                    } => (true, is_to_self, Some(recipient)),
                    _ => (false, false, None),
                }
            } else {
                (false, false, None)
            };
            let _target_is_self = mg_header_or_bare_recipient_is_self_1261_ir(
                in_header,
                header_is_self,
                bare_matched,
                bare_is_self,
            );
            if bare_matched {
                self.bare_hold.clear();
                self.prev_word_char = false;
                if self.state == MgChannelState::ToolCall {
                    self.finalize_tool_channel();
                } else if self.state == MgChannelState::Visible {
                    self.flush_atem_hold(&mut on_event);
                }
            } else if !in_header {
                self.flush_bare_hold(&mut on_event);
            }
            let cand_recip = if in_header {
                header_recipient.as_deref()
            } else if bare_matched {
                bare_recipient.as_deref()
            } else {
                None
            };
            let matched_tool = cand_recip.and_then(|r| {
                if r.eq_ignore_ascii_case("self") || r.eq_ignore_ascii_case("user") {
                    None
                } else {
                    resolve_declared_tool_name(
                        r,
                        &self.tools,
                        self.tools_active || self.suppress_declared_tools,
                        false,
                    )
                    .cloned()
                }
            });
            if let Some(tool_def) = matched_tool {
                // Issue `#1765` Vuln 4: under `tool_choice="none"`, route `to=<declared_tool>`
                // into ToolCall state with `active_tool = None` so payload is absorbed & dropped
                // rather than leaking into `visible` (and `tool_calls_json` stays empty).
                self.active_tool = if self.tools_active {
                    Some(tool_def)
                } else {
                    None
                };
                self.tool_payload_buf.clear();
                self.state = MgChannelState::ToolCall;
            } else {
                let prev_ir = if self.state == MgChannelState::ToolCall {
                    2u64
                } else {
                    self.state as u64
                };
                self.state = MgChannelState::from_ir(mg_channel_next_state_with_budget_1275_ir(
                    prev_ir,
                    id as u64,
                    header_is_self,
                    bare_matched,
                    bare_is_self,
                    self.budget_closed,
                ));
            }
            self.header_buf.clear();
            if in_header {
                self.prev_word_char = false;
            }
            return;
        }
        if mg_is_control_tok_1236_ir(id as u64) {
            let tail = self.flush_utf8_lossy();
            if mg_non_empty_1236_ir(tail.len() as u64) && self.state != MgChannelState::Header {
                self.push_body_text(&tail, &mut on_event);
            }
            self.flush_bare_hold(&mut on_event);
            if self.state == MgChannelState::ToolCall {
                self.finalize_tool_channel_with_event(true, &mut on_event);
            } else if self.state == MgChannelState::Visible {
                self.flush_atem_hold(&mut on_event);
            }
            return;
        }
        self.pending_utf8.extend_from_slice(token_bytes);
        let piece = self.drain_valid_utf8();
        if !mg_non_empty_1236_ir(piece.len() as u64) {
            return;
        }
        match self.state {
            MgChannelState::Header => self.header_buf.push_str(&piece),
            MgChannelState::Reasoning | MgChannelState::Visible | MgChannelState::ToolCall => {
                self.push_body_text(&piece, &mut on_event)
            }
        }
    }

    pub fn finish<F>(&mut self, on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        self.finish_with_stop(true, on_event);
    }

    pub fn finish_with_stop<F>(&mut self, hit_stop: bool, mut on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        let tail = self.flush_utf8_lossy();
        if mg_non_empty_1236_ir(tail.len() as u64) && self.state != MgChannelState::Header {
            self.push_body_text(&tail, &mut on_event);
        }
        self.flush_bare_hold(&mut on_event);
        if self.state == MgChannelState::ToolCall {
            self.finalize_tool_channel_with_event(hit_stop, &mut on_event);
        } else if self.state == MgChannelState::Visible {
            self.flush_atem_hold_with_stop(hit_stop, &mut on_event);
        }
    }

    pub fn emit_text<F>(&mut self, text: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        match self.state {
            MgChannelState::Reasoning => {
                self.reasoning.push_str(text);
                on_event(StreamDelta::Reasoning(text));
            }
            MgChannelState::Visible => {
                self.emit_visible_with_atem(text, on_event);
            }
            MgChannelState::ToolCall => {
                self.tool_payload_buf.push_str(text);
                self.atem_streamer.push_str(
                    text,
                    &self.tools,
                    self.tools_active,
                    self.active_tool.as_ref(),
                    on_event,
                );
            }
            MgChannelState::Header => {}
        }
    }
}

impl ChannelDialect for MgChannelDecoder {
    #[inline]
    fn is_stop_token(&self, token_id: u32) -> bool {
        mg_is_stop_tok_1236_ir(token_id as u64)
    }

    #[inline]
    fn is_think_open_token(&self, token_id: u32) -> bool {
        token_id == MG_TOK_START
    }

    #[inline]
    fn is_think_close_token(&self, token_id: u32) -> bool {
        token_id == MG_TOK_EOM
    }

    #[inline]
    fn in_thinking_channel(&self) -> bool {
        self.is_reasoning()
    }
}

/// Canonical `Muse-Glimmer-1.5` ATEM `ChannelDialect` adapter (`#1554` Wave 2A).
pub type MuseAtemDialect = MgChannelDecoder;

/// Token-ID-authoritative `Qwen4` / `Qwen3.8` `<think>...</think>` dialect (`#1554` Wave 2A).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenDialect {
    pub in_thinking: bool,
    pub tok_think_open: u32,
    pub tok_think_close: u32,
}

impl QwenDialect {
    #[inline]
    pub const fn new(in_thinking: bool, tok_think_open: u32, tok_think_close: u32) -> Self {
        Self {
            in_thinking,
            tok_think_open,
            tok_think_close,
        }
    }
}

impl ChannelDialect for QwenDialect {
    #[inline]
    fn is_stop_token(&self, token_id: u32) -> bool {
        qwen4_should_stop_chat_token_1170_ir(token_id as u64, self.in_thinking)
    }

    #[inline]
    fn is_think_open_token(&self, token_id: u32) -> bool {
        token_id == self.tok_think_open
    }

    #[inline]
    fn is_think_close_token(&self, token_id: u32) -> bool {
        token_id == self.tok_think_close
    }

    #[inline]
    fn in_thinking_channel(&self) -> bool {
        self.in_thinking
    }
}

/// Token-ID-authoritative `Inkling-2-Mini` `<|content_thinking|>...<|content_text|>` dialect (`#1554` Wave 2A).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingDialect {
    pub in_thinking: bool,
    pub tok_end_sampling: u32,
    pub tok_thinking: u32,
    pub tok_text: u32,
}

impl InklingDialect {
    #[inline]
    pub const fn new(
        in_thinking: bool,
        tok_end_sampling: u32,
        tok_thinking: u32,
        tok_text: u32,
    ) -> Self {
        Self {
            in_thinking,
            tok_end_sampling,
            tok_thinking,
            tok_text,
        }
    }
}

impl ChannelDialect for InklingDialect {
    #[inline]
    fn is_stop_token(&self, token_id: u32) -> bool {
        token_id == self.tok_end_sampling
    }

    #[inline]
    fn is_think_open_token(&self, token_id: u32) -> bool {
        token_id == self.tok_thinking
    }

    #[inline]
    fn is_think_close_token(&self, token_id: u32) -> bool {
        token_id == self.tok_text
    }

    #[inline]
    fn in_thinking_channel(&self) -> bool {
        self.in_thinking
    }
}

/// Token-ID-authoritative `Mistral-5-Nano (NemoChonk)` Tekken `[THINK]...[/THINK]` dialect (`#1554` Wave 2A).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TekkenDialect {
    pub in_thinking: bool,
    pub tok_think_open: u32,
    pub tok_think_close: u32,
}

impl TekkenDialect {
    #[inline]
    pub const fn new(in_thinking: bool, tok_think_open: u32, tok_think_close: u32) -> Self {
        Self {
            in_thinking,
            tok_think_open,
            tok_think_close,
        }
    }
}

impl ChannelDialect for TekkenDialect {
    #[inline]
    fn is_stop_token(&self, token_id: u32) -> bool {
        nc_tekken_is_stop_tok_1285_ir(token_id as u64)
    }

    #[inline]
    fn is_think_open_token(&self, token_id: u32) -> bool {
        token_id == self.tok_think_open
    }

    #[inline]
    fn is_think_close_token(&self, token_id: u32) -> bool {
        token_id == self.tok_think_close
    }

    #[inline]
    fn in_thinking_channel(&self) -> bool {
        self.in_thinking
    }
}

/// Token-ID-authoritative `Dory2.0-4B` `<think>...</think>` + XML tool-call dialect (`#1554` Wave 2A).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dory2Dialect {
    pub in_thinking: bool,
    pub tok_think_open: u32,
    pub tok_think_close: u32,
}

impl Dory2Dialect {
    #[inline]
    pub const fn new(in_thinking: bool, tok_think_open: u32, tok_think_close: u32) -> Self {
        Self {
            in_thinking,
            tok_think_open,
            tok_think_close,
        }
    }
}

impl ChannelDialect for Dory2Dialect {
    #[inline]
    fn is_stop_token(&self, token_id: u32) -> bool {
        dory2_tok_is_stop_1465_ir(token_id as u64)
    }

    #[inline]
    fn is_think_open_token(&self, token_id: u32) -> bool {
        token_id == self.tok_think_open
    }

    #[inline]
    fn is_think_close_token(&self, token_id: u32) -> bool {
        token_id == self.tok_think_close
    }

    #[inline]
    fn in_thinking_channel(&self) -> bool {
        self.in_thinking
    }
}

/// Unified decoded output channel tag shared by `InklingChannelDecoder` and `QwenChannelDecoder`
/// (`#1581`: hoisted out of `leansonic-cli/src/main.rs` into shared `serving/channel_dialects.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveChannel {
    None,
    Thinking,
    VisibleText,
    ToolCall,
}

impl ActiveChannel {
    #[inline]
    pub const fn to_u64(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Thinking => 1,
            Self::VisibleText => 2,
            Self::ToolCall => 3,
        }
    }

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Thinking,
            2 => Self::VisibleText,
            3 => Self::ToolCall,
            _ => Self::None,
        }
    }
}

/// Answer-channel state machine for `Inkling-2-Mini` (`Issue #25`, `#333`, `#1172`, `#1581`):
/// Driven 1-to-1 by Lean 4 `LowRustIR` (`inkling_channel_*_1172_ir`), separating
/// `model/thinking` (`200008`), `model/text` (`200004`), and `model/tool_call` (`200005`)
/// while cleanly recovering omitted `<|message_model|>` / `<|end_message|>` boundaries
/// and preserving `forbid_thinking`, `answer_complete`, and zero special-tag leakage.
pub struct InklingChannelDecoder {
    in_model_msg: bool,
    channel: ActiveChannel,
    pub answer_complete: bool,
    pub forbid_thinking: bool,
    pub thinking_violated: bool,
    pub tools_active: bool,
    pub text_bytes: Vec<u8>,
    pub reasoning_bytes: Vec<u8>,
    pub tool_bytes: Vec<u8>,
    pub tool_calls_raw: Vec<Vec<u8>>,
}

impl Default for InklingChannelDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl InklingChannelDecoder {
    pub fn new() -> Self {
        Self::new_for_effort("low")
    }

    pub fn new_for_effort(effort: &str) -> Self {
        Self::new_for_effort_with_tools(effort, true)
    }

    pub fn new_for_effort_with_tools(effort: &str, tools_active: bool) -> Self {
        Self {
            in_model_msg: false,
            channel: ActiveChannel::None,
            answer_complete: false,
            forbid_thinking: crate::qwen_bpe::is_qwen_thinking_disabled_effort(effort),
            thinking_violated: false,
            tools_active,
            text_bytes: Vec::new(),
            reasoning_bytes: Vec::new(),
            tool_bytes: Vec::new(),
            tool_calls_raw: Vec::new(),
        }
    }

    pub fn tool_calls_json(&self) -> Vec<String> {
        if !self.tools_active {
            return Vec::new();
        }
        self.tool_calls_raw
            .iter()
            .filter_map(|raw| {
                let s = String::from_utf8_lossy(raw);
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let candidate = trimmed.to_string();
                if crate::serving::parse_inkling_json_tool_calls(std::slice::from_ref(&candidate))
                    .is_empty()
                {
                    None
                } else {
                    Some(candidate)
                }
            })
            .collect()
    }

    /// Filter extracted JSON tool call blocks against `req.tools` (`#1483`), rejecting unoffered
    /// function names via Lean 4 `LowRustIR` `serving_tool_call_name_allowed_1483_ir`.
    pub fn tool_calls_json_for_tools(
        &self,
        tools: &[crate::serving::OpenAiToolDef],
    ) -> Vec<String> {
        if !self.tools_active || tools.is_empty() {
            return Vec::new();
        }
        self.tool_calls_raw
            .iter()
            .filter_map(|raw| {
                let s = String::from_utf8_lossy(raw);
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let candidate = trimmed.to_string();
                let filtered = crate::serving::parse_inkling_json_tool_calls_filtered(
                    std::slice::from_ref(&candidate),
                    tools,
                );
                if filtered.is_empty() {
                    None
                } else {
                    Some(candidate)
                }
            })
            .collect()
    }

    pub fn push_token_with<'a>(
        &mut self,
        tok_id: u32,
        decode_fn: impl FnOnce(u32) -> &'a [u8],
    ) -> ActiveChannel {
        use crate::generated_low_ir::{
            inkling_channel_accept_tool_open_1405_ir,
            inkling_channel_emit_target_with_tools_1405_ir,
            inkling_channel_next_answer_complete_with_tools_1405_ir,
            inkling_channel_step_next_channel_1172_ir, inkling_channel_step_next_in_model_1172_ir,
            inkling_channel_step_next_thinking_violated_1172_ir,
        };
        let cur_ch = self.channel.to_u64();
        let tid = tok_id as u64;
        let emitted = ActiveChannel::from_u64(inkling_channel_emit_target_with_tools_1405_ir(
            cur_ch,
            tid,
            self.tools_active,
        ));
        let next_ch = ActiveChannel::from_u64(inkling_channel_step_next_channel_1172_ir(
            cur_ch,
            self.answer_complete,
            self.forbid_thinking,
            tid,
        ));
        let next_in_model = inkling_channel_step_next_in_model_1172_ir(
            self.in_model_msg,
            self.answer_complete,
            self.forbid_thinking,
            tid,
        );
        let next_ans_complete = inkling_channel_next_answer_complete_with_tools_1405_ir(
            cur_ch,
            self.answer_complete,
            tid,
            self.tools_active,
        );
        let next_violated = inkling_channel_step_next_thinking_violated_1172_ir(
            self.answer_complete,
            self.forbid_thinking,
            self.thinking_violated,
            tid,
        );

        self.in_model_msg = next_in_model;
        self.channel = next_ch;
        self.answer_complete = next_ans_complete;
        self.thinking_violated = next_violated;

        if inkling_channel_accept_tool_open_1405_ir(tid, self.tools_active) {
            self.tool_calls_raw.push(Vec::new());
        }

        match emitted {
            ActiveChannel::VisibleText => {
                self.text_bytes.extend_from_slice(decode_fn(tok_id));
                ActiveChannel::VisibleText
            }
            ActiveChannel::Thinking => {
                self.reasoning_bytes.extend_from_slice(decode_fn(tok_id));
                ActiveChannel::Thinking
            }
            ActiveChannel::ToolCall => {
                let bytes = decode_fn(tok_id);
                self.tool_bytes.extend_from_slice(bytes);
                if let Some(cur_call) = self.tool_calls_raw.last_mut() {
                    cur_call.extend_from_slice(bytes);
                } else {
                    self.tool_calls_raw.push(bytes.to_vec());
                }
                ActiveChannel::ToolCall
            }
            ActiveChannel::None => ActiveChannel::None,
        }
    }
}

/// Answer-channel state machine for `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B` (`<think>...</think>`,
/// `#585`, `#1276`, `#1581`): separates `<think>` (`248068..248069`) and text-level sticky
/// `</think>` boundaries from visible assistant text.
pub struct QwenChannelDecoder {
    parser: crate::serving::ThinkTagStreamParser,
    pub answer_complete: bool,
    pub text_bytes: Vec<u8>,
    pub reasoning_bytes: Vec<u8>,
}

impl QwenChannelDecoder {
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            // Issue #1276 (`Strata#10440`): Qwen4 / Qwen3.8 use special token ID
            // `QWEN_TOK_THINK_CLOSE` (248069) as the authoritative channel boundary so
            // literal BPE `</think>` inside reasoning prose never leaks into visible content.
            parser: crate::serving::ThinkTagStreamParser::new_token_id_authoritative(
                starts_in_thinking,
            ),
            answer_complete: false,
            text_bytes: Vec::new(),
            reasoning_bytes: Vec::new(),
        }
    }

    pub fn push_token_with<'a>(
        &mut self,
        tok_id: u32,
        is_special: bool,
        decode_fn: impl FnOnce(u32) -> &'a [u8],
    ) -> ActiveChannel {
        use crate::generated_spec::{
            QWEN_TOK_ENDOFTEXT_SSOT, QWEN_TOK_IM_END_SSOT, QWEN_TOK_THINK_CLOSE_SSOT,
            QWEN_TOK_THINK_OPEN_SSOT,
        };
        match tok_id {
            QWEN_TOK_THINK_OPEN_SSOT => {
                self.parser
                    .push_think_open_token(&mut self.reasoning_bytes, &mut self.text_bytes);
                ActiveChannel::None
            }
            QWEN_TOK_THINK_CLOSE_SSOT => {
                self.parser
                    .push_think_close_token(&mut self.reasoning_bytes);
                ActiveChannel::None
            }
            QWEN_TOK_IM_END_SSOT | QWEN_TOK_ENDOFTEXT_SSOT => {
                self.parser
                    .finish(&mut self.reasoning_bytes, &mut self.text_bytes);
                if !self.parser.in_thinking() {
                    self.answer_complete = true;
                }
                ActiveChannel::None
            }
            _ if is_special => ActiveChannel::None,
            _ => {
                let outcome = self.parser.push_bytes(
                    decode_fn(tok_id),
                    &mut self.reasoning_bytes,
                    &mut self.text_bytes,
                );
                if outcome.emitted_visible > 0 {
                    ActiveChannel::VisibleText
                } else if outcome.emitted_reasoning > 0 {
                    ActiveChannel::Thinking
                } else {
                    ActiveChannel::None
                }
            }
        }
    }

    pub fn finish(&mut self, hit_stop_token: bool) {
        self.parser
            .finish(&mut self.reasoning_bytes, &mut self.text_bytes);
        if hit_stop_token && !self.parser.in_thinking() {
            self.answer_complete = true;
        }
    }
}

// ============================================================================
// Shared Tekken (`Mistral-5-Nano` / `NemoChonk`) Channel Dialect & Grammar Helpers (`#1717`)
// ============================================================================

/// Issue `#1422` / `#1717`: Sparse-tile 128 B fused NVFP4 projection + argmax toggle
/// (`0` = Arm A `#1406`, `1` = Arm B `#1422`, `2` = Arm C `#1406` + table-build control).
pub fn nc_grammar_nvfp4_sparse_tile_mode(is_offloaded: bool) -> u8 {
    match std::env::var("LEANSONIC_NC_GRAMMAR_NVFP4_SPARSE_TILE").as_deref() {
        Ok("1") | Ok("true") | Ok("b") | Ok("B") => 1,
        Ok("2") | Ok("c") | Ok("C") => 2,
        Ok("0") | Ok("false") | Ok("a") | Ok("A") => 0,
        _ => {
            if is_offloaded {
                0
            } else {
                1
            }
        }
    }
}

/// Issue `#1406` / `#1717`: Count active 2-row NVFP4 GEMV pairs (`P`) and completely empty
/// 16-row CTAs from a packed `AllowBitset` (`8,192 × u32`) in a single linear pass over 32 KiB.
#[inline]
pub fn count_nvfp4_masked_pairs_and_empty_ctas(words: &[u32]) -> (usize, usize) {
    let mut active_pairs = 0usize;
    let mut empty_ctas = 0usize;
    for &w in words {
        active_pairs += ((w | (w >> 1)) & 0x5555_5555u32).count_ones() as usize;
        if (w & 0xFFFFu32) == 0 {
            empty_ctas += 1;
        }
        if (w >> 16) == 0 {
            empty_ctas += 1;
        }
    }
    (active_pairs, empty_ctas)
}

/// JSON string body escaper for Tekken tool calls backed by `nc_tekken_json_ctrl_escape_1387_ir`.
pub fn push_tekken_json_escaped(out: &mut String, s: &str) {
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

/// Token-ID-only Tekken v15 channel & tool-call decoder (`#1367`, `#1483`, `#1717`) backed by
/// Lean 4 `LowRustIR` (`nc_channel_next_state_1367_ir`, `tekken_is_tool_calls_marker_1717_ir`,
/// `tekken_is_tool_args_transition_1717_ir`, `serving_tool_call_name_allowed_1483_ir`).
pub struct TekkenChannelDecoder {
    pub state: u64,
    pub tools_active: bool,
    pub declared_tools: Option<Vec<String>>,
    pub tok_tool_calls: u32,
    pub tok_args: u32,
    pub reasoning_ids: Vec<u32>,
    pub visible_ids: Vec<u32>,
    pub think_utf8: Vec<u8>,
    pub vis_utf8: Vec<u8>,
    pub cur_tool_name: Vec<u8>,
    pub cur_tool_args: Vec<u8>,
    pub saw_args: bool,
    pub live_streamer: crate::serving::JsonLiveToolStreamer,
    pub tool_calls_json: Vec<String>,
}

impl TekkenChannelDecoder {
    pub fn new(tools_active: bool, tok_tool_calls: u32, tok_args: u32) -> Self {
        Self {
            state: NC_CH_VISIBLE_1367_SSOT,
            tools_active,
            declared_tools: None,
            tok_tool_calls,
            tok_args,
            reasoning_ids: Vec::new(),
            visible_ids: Vec::new(),
            think_utf8: Vec::new(),
            vis_utf8: Vec::new(),
            cur_tool_name: Vec::new(),
            cur_tool_args: Vec::new(),
            saw_args: false,
            live_streamer: crate::serving::JsonLiveToolStreamer::new(),
            tool_calls_json: Vec::new(),
        }
    }

    /// Construct with the request's declared OpenAI tools so unoffered tool names are rejected
    /// fail-closed via Lean 4 `LowRustIR` `serving_tool_call_name_allowed_1483_ir` (`#1483`).
    pub fn new_with_tools(
        tools_active: bool,
        tok_tool_calls: u32,
        tok_args: u32,
        tools: &[OpenAiToolDef],
    ) -> Self {
        let mut dec = Self::new(tools_active, tok_tool_calls, tok_args);
        dec.declared_tools = Some(tools.iter().map(|t| t.name.clone()).collect());
        dec
    }

    #[inline]
    pub fn in_reasoning(&self) -> bool {
        self.state == NC_CH_REASONING_1367_SSOT
    }

    pub fn flush_current_tool_call(&mut self) {
        let name_str = String::from_utf8_lossy(&self.cur_tool_name);
        let name = name_str.trim();
        let args_str = String::from_utf8_lossy(&self.cur_tool_args);
        let args_trimmed = args_str.trim();
        let args_val = if !nc_tekken_text_nonempty_1387_ir(args_trimmed.len() as u64) {
            "{}"
        } else {
            args_trimmed
        };
        let args_valid_json_obj = matches!(parse_json(args_val), Ok(JsonVal::Object(_)));
        let is_declared = match &self.declared_tools {
            Some(declared) => declared.iter().any(|t| t == name),
            None => true,
        };
        if crate::generated_low_ir::tekken_can_flush_tool_call_1730_ir(
            self.tools_active,
            self.saw_args,
            is_declared,
            !name.is_empty(),
            args_valid_json_obj,
        ) {
            let mut obj = String::with_capacity(name.len() + args_val.len() + 32);
            obj.push_str("{\"name\":\"");
            push_tekken_json_escaped(&mut obj, name);
            obj.push_str("\",\"arguments\":\"");
            push_tekken_json_escaped(&mut obj, args_val);
            obj.push_str("\"}");
            self.tool_calls_json.push(obj);
        }
        self.cur_tool_name.clear();
        self.cur_tool_args.clear();
        self.saw_args = false;
    }

    pub fn push_tok(
        &mut self,
        tok_id: u32,
        tok_ref: &crate::tekken::TekkenTokenizer,
        out_gen: &mut Vec<u32>,
        on_ev: &mut dyn FnMut(StreamDelta<'_>),
    ) {
        out_gen.push(tok_id);
        let next_state = nc_channel_next_state_1367_ir(
            self.state,
            tok_id as u64,
            self.tok_tool_calls as u64,
            self.tok_args as u64,
            self.tools_active,
        );
        if tok_id == NC_TEKKEN_TOK_THINK_SSOT {
            crate::serving::flush_utf8_stream(&mut self.vis_utf8, |s| {
                on_ev(StreamDelta::Visible(s))
            });
            self.state = next_state;
            return;
        }
        if tok_id == NC_TEKKEN_TOK_THINK_END_SSOT {
            crate::serving::flush_utf8_stream(&mut self.think_utf8, |s| {
                on_ev(StreamDelta::Reasoning(s))
            });
            self.state = next_state;
            return;
        }
        if tekken_is_tool_calls_marker_1717_ir(
            self.tools_active,
            tok_id as u64,
            self.tok_tool_calls as u64,
        ) {
            crate::serving::flush_utf8_stream(&mut self.vis_utf8, |s| {
                on_ev(StreamDelta::Visible(s))
            });
            crate::serving::flush_utf8_stream(&mut self.think_utf8, |s| {
                on_ev(StreamDelta::Reasoning(s))
            });
            self.live_streamer.close_call(&mut *on_ev);
            self.flush_current_tool_call();
            self.saw_args =
                crate::generated_low_ir::tekken_next_saw_args_1730_ir(self.saw_args, true, false);
            self.state = next_state;
            return;
        }
        if tekken_is_tool_args_transition_1717_ir(
            self.state,
            tok_id as u64,
            self.tok_args as u64,
            NC_CH_TOOL_NAME_1367_SSOT,
        ) {
            self.saw_args =
                crate::generated_low_ir::tekken_next_saw_args_1730_ir(self.saw_args, false, true);
            let name_str = String::from_utf8_lossy(&self.cur_tool_name);
            let name = name_str.trim();
            let is_declared = match &self.declared_tools {
                Some(declared) => declared.iter().any(|t| t == name),
                None => true,
            };
            if serving_tool_call_name_allowed_1483_ir(self.tools_active, is_declared)
                && !name.is_empty()
            {
                self.live_streamer.open_call(name, &mut *on_ev);
            }
            self.state = next_state;
            return;
        }
        let raw = tok_ref.decode_token_bytes(tok_id);
        if self.state == NC_CH_REASONING_1367_SSOT {
            self.reasoning_ids.push(tok_id);
            self.think_utf8.extend_from_slice(raw);
            crate::serving::flush_utf8_stream(&mut self.think_utf8, |s| {
                on_ev(StreamDelta::Reasoning(s))
            });
        } else if self.state == NC_CH_TOOL_NAME_1367_SSOT {
            self.cur_tool_name.extend_from_slice(raw);
        } else if self.state == NC_CH_TOOL_ARGS_1367_SSOT {
            self.cur_tool_args.extend_from_slice(raw);
            self.live_streamer.push_args_bytes(raw, &mut *on_ev);
        } else {
            self.visible_ids.push(tok_id);
            self.vis_utf8.extend_from_slice(raw);
            crate::serving::flush_utf8_stream(&mut self.vis_utf8, |s| {
                on_ev(StreamDelta::Visible(s))
            });
        }
    }

    pub fn finish(&mut self, on_ev: &mut dyn FnMut(StreamDelta<'_>)) {
        crate::serving::flush_utf8_stream(&mut self.think_utf8, |s| {
            on_ev(StreamDelta::Reasoning(s))
        });
        crate::serving::flush_utf8_stream(&mut self.vis_utf8, |s| on_ev(StreamDelta::Visible(s)));
        self.live_streamer.close_call(&mut |ev| on_ev(ev));
        self.flush_current_tool_call();
    }
}
