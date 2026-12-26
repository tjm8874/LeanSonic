//! OpenAI-compatible serving backend, chat template encoder, and channel decoder for
//! `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` (`Phase 3.0`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use leansonic_core::config::{parse_json, JsonVal};
use leansonic_core::generated_low_ir::{
    mg_atem_close_tag_fits_1442_ir, mg_atem_double_name_split_idx_1310_ir,
    mg_atem_eof_should_recover_1467_ir, mg_atem_invoke_body_end_1467_ir,
    mg_atem_invoke_used_close_1467_ir, mg_atem_match_mode_1310_ir,
    mg_atem_open_prefix_fits_1442_ir, mg_atem_open_tag_complete_1442_ir,
    mg_atem_should_extract_1310_ir, mg_bare_header_fits_1261_ir, mg_batch_max_slots_1236_ir,
    mg_batch_prefill_done_1236_ir, mg_batch_should_finish_1236_ir, mg_both_empty_1236_ir,
    mg_budget_accept_cap_1275_ir, mg_can_dispatch_slot_1236_ir, mg_can_wait_batch_1236_ir,
    mg_channel_next_state_with_budget_1275_ir, mg_header_or_bare_recipient_is_self_1261_ir,
    mg_header_span_nonempty_1442_ir, mg_interleave_burst_steps_v370_ir, mg_is_batched_mode_1236_ir,
    mg_is_channel_message_tok_1236_ir, mg_is_channel_reset_tok_1236_ir, mg_is_control_tok_1236_ir,
    mg_is_long_prompt_v370_ir, mg_is_stop_tok_1236_ir, mg_max_new_clamped_1236_ir,
    mg_non_empty_1236_ir, mg_prefix_reuse_plan_1278_ir, mg_prompt_exceeds_ctx_1236_ir,
    mg_reasoning_strength_1236_ir, mg_should_defer_long_prompt_v370_ir, mg_slot_in_bounds_1236_ir,
    serving_tools_allow_call_1443_ir, serving_tools_inject_prompt_1443_ir,
    session_park_admit_1425_ir,
};
use leansonic_core::generated_spec::{
    EXPPACK_PARK_MIN_TOKENS_1425_SSOT, MG_ATEM_CLOSE_TAG_1442_SSOT, MG_ATEM_OPEN_TAG_1442_SSOT,
    MG_BARE_HEADER_MAX_BYTES_SSOT, MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT, MG_TOK_BOS_SSOT,
    MG_TOK_EOM_SSOT, MG_TOK_EOS_SSOT, MG_TOK_EOT_SSOT, MG_TOK_MESSAGE_SSOT, MG_TOK_START_SSOT,
};
use leansonic_core::muse_glimmer_gpu::{MuseGlimmerGpuEngine, MuseGlimmerParkedState};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::serving::{
    eff_rem_at_admission, json_escape, select_next_pending_prefill, ChatToolCall, FinishReason,
    GenerationOutput, GenerationRequest, OpenAiToolDef, OpenAiUsage, PendingPrefillMeta,
    PreStreamError, ReasoningBudgetGuard, ServingBackend, StreamDelta, ToolChoice,
    SHORT_FOLD_MAX_LONG_WAIT_ROUNDS,
};

// Special token IDs from Lean 4 SSOT (`MuseGlimmerSsot1236.lean`, verified against `tokenizer.json`)
pub const MG_TOK_BOS: u32 = MG_TOK_BOS_SSOT; // <|begin_of_text|>
pub const MG_TOK_EOS: u32 = MG_TOK_EOS_SSOT; // <|end_of_text|>
pub const MG_TOK_EOM: u32 = MG_TOK_EOM_SSOT; // <|eom|>
pub const MG_TOK_EOT: u32 = MG_TOK_EOT_SSOT; // <|eot|>
pub const MG_TOK_START: u32 = MG_TOK_START_SSOT; // <|start|>
pub const MG_TOK_MESSAGE: u32 = MG_TOK_MESSAGE_SSOT; // <|message|>

pub const MG_STOP_TOKENS: [u32; 2] = [MG_TOK_EOS, MG_TOK_EOT];

fn escape_mg_text(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn reasoning_strength_for_effort(effort: &str) -> u32 {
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
enum MgChannelState {
    Header = 0,
    Reasoning = 1,
    Visible = 2,
    ToolCall = 3,
}

impl MgChannelState {
    fn from_ir(tag: u64) -> Self {
        match tag {
            1 => Self::Reasoning,
            2 => Self::Visible,
            3 => Self::ToolCall,
            _ => Self::Header,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BareHeaderMatch {
    No,
    Prefix,
    Complete { is_to_self: bool, recipient: String },
}

#[inline]
fn is_mg_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_mg_ws_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn is_mg_recip_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-')
}

#[inline]
fn is_mg_constrain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

/// Classifies a bounded tail slice against `^\s?to=([A-Za-z0-9_.:-]+)(?:\s+constrain=[A-Za-z0-9_.-]+)?$`
/// (clean-room `#1261` bare-header detector bounded by `MG_BARE_HEADER_MAX_BYTES_SSOT`).
fn classify_bare_header(s: &str) -> BareHeaderMatch {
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

const ATEM_OPEN_TAG: &str = MG_ATEM_OPEN_TAG_1442_SSOT;
const ATEM_CLOSE_TAG: &str = MG_ATEM_CLOSE_TAG_1442_SSOT;

/// Extracts `to=<recipient>` from a channel header buffer (`assistant to=run.run constrain=json`).
fn extract_header_recipient(header_buf: &str) -> Option<String> {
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
fn resolve_declared_tool_name<'a>(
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

/// Looks up `properties.<param_name>.type` in a tool's JSON Schema `parameters_json` (`#1310`).
fn lookup_tool_param_schema_type(tool: &OpenAiToolDef, param_name: &str) -> Option<String> {
    let Ok(JsonVal::Object(root)) = parse_json(&tool.parameters_json) else {
        return None;
    };
    let (_, props_val) = root.into_iter().find(|(k, _)| k == "properties")?;
    let JsonVal::Object(props) = props_val else {
        return None;
    };
    let (_, p_val) = props.into_iter().find(|(k, _)| k == param_name)?;
    let JsonVal::Object(p_obj) = p_val else {
        return None;
    };
    let (_, t_val) = p_obj.into_iter().find(|(k, _)| k == "type")?;
    match t_val {
        JsonVal::Str(s) => Some(s.to_ascii_lowercase()),
        _ => None,
    }
}

/// Coerces an ATEM string parameter value to its declared JSON Schema type (`#1310`).
fn coerce_atem_param_to_json(raw: &str, schema_type: Option<&str>) -> String {
    let trimmed = raw.trim();
    match schema_type {
        Some("integer") => {
            if trimmed.parse::<i64>().is_ok() {
                return trimmed.to_string();
            }
        }
        Some("number") => {
            if trimmed.parse::<f64>().is_ok_and(|v| v.is_finite()) {
                return trimmed.to_string();
            }
        }
        Some("boolean") => {
            if trimmed.eq_ignore_ascii_case("true") {
                return "true".to_string();
            }
            if trimmed.eq_ignore_ascii_case("false") {
                return "false".to_string();
            }
        }
        Some("array") => {
            if matches!(parse_json(trimmed), Ok(JsonVal::Array(_))) {
                return trimmed.to_string();
            }
        }
        Some("object") => {
            if matches!(parse_json(trimmed), Ok(JsonVal::Object(_))) {
                return trimmed.to_string();
            }
        }
        _ => {}
    }
    format!("\"{}\"", json_escape(raw))
}

fn find_ascii_ci(haystack: &str, needle_lower: &str, start: usize) -> Option<usize> {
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

fn extract_xml_attr(tag_attrs: &str, attr_name: &str) -> Option<String> {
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

/// Parses `<atem:invoke name="...">...</atem:invoke>` entries inside an ATEM block into
/// canonical `{"name":"...","arguments":{...}}` JSON strings (`#1310`, hardened in `#1467`
/// against omitted `</atem:invoke>` / `</atem:parameter>` tags via Lean 4 non-crossing bounds).
fn parse_atem_block_tool_calls(
    block: &str,
    tools: &[OpenAiToolDef],
    tools_active: bool,
    fallback_tool: Option<&OpenAiToolDef>,
) -> Vec<String> {
    let effective_block = if let Some(fc_close) = find_ascii_ci(block, ATEM_CLOSE_TAG, 0) {
        &block[..fc_close]
    } else {
        block
    };
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(inv_start) = find_ascii_ci(effective_block, "<atem:invoke", cursor) {
        let Some(gt_rel) = effective_block[inv_start..].find('>') else {
            break;
        };
        let open_end = inv_start + gt_rel + 1;
        let attrs = &effective_block[inv_start + "<atem:invoke".len()..inv_start + gt_rel];
        let self_closing = attrs.trim_end().ends_with('/');
        let (body, next_cursor) = if self_closing {
            ("", open_end)
        } else {
            let close_opt = find_ascii_ci(effective_block, "</atem:invoke>", open_end);
            let next_open_opt = find_ascii_ci(effective_block, "<atem:invoke", open_end);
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
                body_end + "</atem:invoke>".len()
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

        let mut kv_pairs: Vec<String> = Vec::new();
        let mut p_cur = 0usize;
        while let Some(p_start) = find_ascii_ci(body, "<atem:parameter", p_cur) {
            let Some(p_gt_rel) = body[p_start..].find('>') else {
                break;
            };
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
            if let Some(p_name) = extract_xml_attr(p_attrs, "name") {
                let stype = lookup_tool_param_schema_type(tool, &p_name);
                let json_v = coerce_atem_param_to_json(p_val, stype.as_deref());
                kv_pairs.push(format!("\"{}\":{}", json_escape(&p_name), json_v));
            }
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
        out.push(format!(
            "{{\"name\":\"{}\",\"arguments\":{}}}",
            json_escape(&tool.name),
            args_json
        ));
    }
    out
}

/// Streaming byte/char-invariant markdown code-fence (` ``` ` / `~~~`) and inline-code (`` ` ``)
/// state tracker so ATEM examples inside markdown code blocks are never extracted (`#1310`).
#[derive(Debug, Default)]
struct MarkdownFenceTracker {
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
}

impl MarkdownFenceTracker {
    fn new() -> Self {
        Self {
            at_line_start: true,
            line_only_fence_and_ws: true,
            ..Self::default()
        }
    }

    fn reset_line(&mut self) {
        self.at_line_start = true;
        self.line_lead_spaces = 0;
        self.line_fence_char = 0;
        self.line_fence_run = 0;
        self.line_only_fence_and_ws = true;
    }

    fn flush_pending_inline_ticks(&mut self) {
        if self.pending_inline_ticks == 0 {
            return;
        }
        let n = self.pending_inline_ticks;
        self.pending_inline_ticks = 0;
        if self.in_code_fence {
            return;
        }
        if !self.in_inline_code {
            self.in_inline_code = true;
            self.open_inline_ticks = n;
        } else if n == self.open_inline_ticks {
            self.in_inline_code = false;
            self.open_inline_ticks = 0;
        }
    }

    /// Returns whether the NEXT character `ch` sits inside a fenced code block or inline code span.
    fn is_inside_code_before(&mut self, ch: char) -> bool {
        if ch != '`' {
            self.flush_pending_inline_ticks();
        }
        self.in_code_fence || self.in_inline_code
    }

    fn step_char(&mut self, ch: char) {
        if ch == '\n' {
            self.flush_pending_inline_ticks();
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
            return;
        }
        if ch == '\r' {
            return;
        }
        if self.at_line_start {
            if ch == ' ' && self.line_fence_run == 0 && self.line_lead_spaces < 3 {
                self.line_lead_spaces += 1;
                return;
            }
            if (ch == '`' || ch == '~')
                && (self.line_fence_run == 0 || self.line_fence_char == ch as u8)
            {
                self.line_fence_char = ch as u8;
                self.line_fence_run += 1;
                if ch == '`' && !self.in_code_fence {
                    self.pending_inline_ticks += 1;
                }
                if !self.in_code_fence && self.line_fence_run >= 3 {
                    self.in_code_fence = true;
                    self.open_fence_char = self.line_fence_char;
                    self.open_fence_len = self.line_fence_run;
                    self.pending_inline_ticks = 0;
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
                return;
            }
            // End of leading spaces / fence-char run on this line
            self.at_line_start = false;
            if self.in_code_fence {
                if ch != ' ' && ch != '\t' {
                    self.line_only_fence_and_ws = false;
                }
                return;
            }
            self.flush_pending_inline_ticks();
        }

        if self.in_code_fence {
            if ch != ' ' && ch != '\t' {
                self.line_only_fence_and_ws = false;
            }
            return;
        }

        if ch == '`' {
            self.pending_inline_ticks += 1;
        } else {
            self.flush_pending_inline_ticks();
        }
    }

    fn step_str(&mut self, s: &str) {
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
    active_tool: Option<OpenAiToolDef>,
    tool_payload_buf: String,
    fence: MarkdownFenceTracker,
    atem_hold: String,
    in_atem_block: bool,
    pub visible: String,
    pub reasoning: String,
    pub tool_calls_json: Vec<String>,
}

impl MgChannelDecoder {
    pub fn new() -> Self {
        Self::with_tools(&[], None)
    }

    pub fn with_tools(tools: &[OpenAiToolDef], tool_choice: Option<&ToolChoice>) -> Self {
        let tools_active = serving_tools_allow_call_1443_ir(
            !tools.is_empty(),
            matches!(tool_choice, Some(ToolChoice::None)),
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
            active_tool: None,
            tool_payload_buf: String::new(),
            fence: MarkdownFenceTracker::new(),
            atem_hold: String::new(),
            in_atem_block: false,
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

    fn drain_valid_utf8(&mut self) -> String {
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

    fn flush_utf8_lossy(&mut self) -> String {
        if !mg_non_empty_1236_ir(self.pending_utf8.len() as u64) {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_utf8).into_owned();
        self.pending_utf8.clear();
        s
    }

    fn flush_bare_hold<F>(&mut self, on_event: &mut F)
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

    fn push_body_text<F>(&mut self, piece: &str, on_event: &mut F)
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

    fn finalize_tool_channel(&mut self) {
        let Some(tool) = self.active_tool.take() else {
            self.tool_payload_buf.clear();
            return;
        };
        let payload = std::mem::take(&mut self.tool_payload_buf);
        let trimmed = payload.trim();
        let parsed =
            parse_atem_block_tool_calls(trimmed, &self.tools, self.tools_active, Some(&tool));
        if !parsed.is_empty() {
            self.tool_calls_json.extend(parsed);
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

    fn flush_atem_hold<F>(&mut self, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if self.atem_hold.is_empty() {
            self.in_atem_block = false;
            return;
        }
        let was_in_atem_block = self.in_atem_block;
        let held = std::mem::take(&mut self.atem_hold);
        self.in_atem_block = false;
        if was_in_atem_block && self.tools_active {
            let extracted =
                parse_atem_block_tool_calls(&held, &self.tools, self.tools_active, None);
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

    fn emit_visible_raw<F>(&mut self, text: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if text.is_empty() {
            return;
        }
        self.visible.push_str(text);
        on_event(StreamDelta::Visible(text));
    }

    fn emit_visible_with_atem<F>(&mut self, text: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if !self.tools_active {
            self.emit_visible_raw(text, on_event);
            return;
        }
        let mut plain_buf = String::new();
        for ch in text.chars() {
            if self.in_atem_block {
                self.atem_hold.push(ch);
                if mg_atem_close_tag_fits_1442_ir(
                    self.atem_hold.len() as u64,
                    ATEM_CLOSE_TAG.len() as u64,
                ) && self.atem_hold[self.atem_hold.len() - ATEM_CLOSE_TAG.len()..]
                    .eq_ignore_ascii_case(ATEM_CLOSE_TAG)
                {
                    let block = std::mem::take(&mut self.atem_hold);
                    self.in_atem_block = false;
                    let extracted =
                        parse_atem_block_tool_calls(&block, &self.tools, self.tools_active, None);
                    if !extracted.is_empty() {
                        self.tool_calls_json.extend(extracted);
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
                    }
                    continue;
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
                self.finalize_tool_channel();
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
                    resolve_declared_tool_name(r, &self.tools, self.tools_active, false).cloned()
                }
            });
            if let Some(tool_def) = matched_tool {
                self.active_tool = Some(tool_def);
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
                self.finalize_tool_channel();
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

    pub fn finish<F>(&mut self, mut on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        let tail = self.flush_utf8_lossy();
        if mg_non_empty_1236_ir(tail.len() as u64) && self.state != MgChannelState::Header {
            self.push_body_text(&tail, &mut on_event);
        }
        self.flush_bare_hold(&mut on_event);
        if self.state == MgChannelState::ToolCall {
            self.finalize_tool_channel();
        } else if self.state == MgChannelState::Visible {
            self.flush_atem_hold(&mut on_event);
        }
    }

    fn emit_text<F>(&mut self, text: &str, on_event: &mut F)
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
            }
            MgChannelState::Header => {}
        }
    }
}

enum MgBatchEvent {
    Token(u32),
    BudgetClosed,
    Done(bool),
    Error(String),
}

struct MgBatchJob {
    prompt: Vec<u32>,
    max_new: usize,
    reasoning_budget_tokens: Option<usize>,
    events: Sender<MgBatchEvent>,
    cancel: Arc<AtomicBool>,
}

struct MgActiveSlot {
    slot: usize,
    cur_tok: u32,
    emitted: usize,
    max_new: usize,
    budget_guard: ReasoningBudgetGuard,
    budget_dec: Option<MgChannelDecoder>,
    events: Sender<MgBatchEvent>,
    cancel: Arc<AtomicBool>,
}

/// Checks whether a single newly generated token triggers `ReasoningBudgetGuard` closure (`#1275`).
fn observe_mg_budget_token(
    tok: &QwenBpeTokenizer,
    dec: &mut MgChannelDecoder,
    guard: &mut ReasoningBudgetGuard,
    tok_id: u32,
) -> bool {
    dec.push_token(tok, tok_id, |_| {});
    if dec.is_reasoning() && !dec.budget_closed() && !mg_is_control_tok_1236_ir(tok_id as u64) {
        let (_take, close_now) = guard.accept_thinking_batch(1);
        if close_now {
            dec.set_budget_closed(true);
            return true;
        }
    }
    false
}

fn spawn_mg_batch_scheduler(
    mut engine: MuseGlimmerGpuEngine,
    tok: Arc<QwenBpeTokenizer>,
    use_dflash2: bool,
) -> Sender<MgBatchJob> {
    let (tx, rx): (Sender<MgBatchJob>, Receiver<MgBatchJob>) = mpsc::channel();
    thread::spawn(move || {
        let close_seq = build_mg_budget_close_tokens(&tok);
        let max_slots = mg_batch_max_slots_1236_ir(engine.max_slots() as u64) as usize;
        let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
        let mut active: Vec<MgActiveSlot> = Vec::with_capacity(max_slots);
        let mut pending: Vec<MgBatchJob> = Vec::new();
        const LONG_PROMPT_INTERLEAVE_THRESHOLD: usize = MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT;
        let _ = LONG_PROMPT_INTERLEAVE_THRESHOLD;

        loop {
            if mg_both_empty_1236_ir(active.len() as u64, pending.len() as u64) {
                match rx.recv() {
                    Ok(job) => pending.push(job),
                    Err(_) => break,
                }
            }
            while let Ok(job) = rx.try_recv() {
                pending.push(job);
            }
            if mg_can_wait_batch_1236_ir(
                active.len() as u64,
                pending.len() as u64,
                max_slots as u64,
            ) {
                if let Ok(job) = rx.recv_timeout(Duration::from_millis(1)) {
                    pending.push(job);
                    while let Ok(j) = rx.try_recv() {
                        pending.push(j);
                    }
                }
            }

            // Interleaved admission (v3.7.0 Lever 5a + `#1352` `#1338` `eff_rem` short-prompt priority):
            // select next pending job by Lean-verified `eff_rem` (short prompts preempt queued 16K/64K
            // prefills without starvation), while admitting at most ONE long prompt (> 512 tok) per tick.
            let mut admitted_long = false;
            while mg_can_dispatch_slot_1236_ir(pending.len() as u64, free_slots.len() as u64) {
                let metas: Vec<PendingPrefillMeta> = pending
                    .iter()
                    .map(|j| PendingPrefillMeta {
                        orig_len: j.prompt.len(),
                        cursor: 0,
                        eff_rem: eff_rem_at_admission(j.prompt.len(), 0),
                        has_yielded: mg_is_long_prompt_v370_ir(j.prompt.len() as u64),
                        wait_rounds: 0,
                    })
                    .collect();
                let next_idx = select_next_pending_prefill(&metas, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS)
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                if mg_should_defer_long_prompt_v370_ir(
                    admitted_long,
                    pending[next_idx].prompt.len() as u64,
                ) {
                    break;
                }
                let job = pending.remove(next_idx);
                if job.cancel.load(Ordering::Relaxed) {
                    let _ = job.events.send(MgBatchEvent::Done(false));
                    continue;
                }
                let is_long = mg_is_long_prompt_v370_ir(job.prompt.len() as u64);
                let slot = free_slots.pop().unwrap();
                engine.reset_slot(slot);
                match engine.prefill_slot(slot, &job.prompt) {
                    Ok(first_tok) => {
                        let hit_stop = mg_is_stop_tok_1236_ir(first_tok as u64);
                        let _ = job.events.send(MgBatchEvent::Token(first_tok));
                        if mg_batch_prefill_done_1236_ir(hit_stop, job.max_new as u64) {
                            let _ = job.events.send(MgBatchEvent::Done(hit_stop));
                            free_slots.push(slot);
                        } else {
                            let mut budget_guard =
                                ReasoningBudgetGuard::new(job.reasoning_budget_tokens);
                            let mut budget_dec =
                                job.reasoning_budget_tokens.map(|_| MgChannelDecoder::new());
                            if let Some(ref mut bdec) = budget_dec {
                                let _ = observe_mg_budget_token(
                                    &tok,
                                    bdec,
                                    &mut budget_guard,
                                    first_tok,
                                );
                            }
                            active.push(MgActiveSlot {
                                slot,
                                cur_tok: first_tok,
                                emitted: 1,
                                max_new: job.max_new,
                                budget_guard,
                                budget_dec,
                                events: job.events,
                                cancel: job.cancel,
                            });
                        }
                    }
                    Err(e) => {
                        let _ = job.events.send(MgBatchEvent::Error(e));
                        free_slots.push(slot);
                    }
                }
                if is_long {
                    admitted_long = true;
                    break;
                }
            }

            if !mg_non_empty_1236_ir(active.len() as u64) {
                continue;
            }

            let mut idx = 0;
            while mg_slot_in_bounds_1236_ir(idx as u64, active.len() as u64) {
                if active[idx].cancel.load(Ordering::Relaxed) {
                    let done = active.swap_remove(idx);
                    let _ = done.events.send(MgBatchEvent::Done(false));
                    free_slots.push(done.slot);
                } else {
                    idx += 1;
                }
            }
            if !mg_non_empty_1236_ir(active.len() as u64) {
                continue;
            }

            let slots: Vec<usize> = active.iter().map(|a| a.slot).collect();
            let toks: Vec<u32> = active.iter().map(|a| a.cur_tok).collect();
            // Concurrent Batched DFlash-2 (v3.7.0 Lever 5b): emits 1..=16 exact greedy tokens/slot
            // per step — also flushes `<|header_start|>to=self<|message|>` + first visible text in 1 cycle!
            if use_dflash2 && engine.can_decode_batch_df2(&slots) {
                match engine.decode_batch_slots_df2(&slots, &toks) {
                    Ok(acc_all) => {
                        let mut i = 0;
                        let mut out_idx = 0;
                        while mg_slot_in_bounds_1236_ir(i as u64, active.len() as u64) {
                            let acc = &acc_all[out_idx];
                            out_idx += 1;
                            let mut finished = false;
                            let mut stopped = false;
                            let mut budget_cut_at: Option<usize> = None;
                            let _cap = mg_budget_accept_cap_1275_ir(
                                acc.len() as u64,
                                active[i].budget_dec.is_some(),
                                active[i]
                                    .budget_guard
                                    .remaining_thinking()
                                    .unwrap_or(acc.len()) as u64,
                                active[i]
                                    .budget_dec
                                    .as_ref()
                                    .is_some_and(|d| d.is_reasoning()),
                            );
                            for (k, &tid) in acc.iter().enumerate() {
                                let hit_stop = mg_is_stop_tok_1236_ir(tid as u64);
                                active[i].cur_tok = tid;
                                active[i].emitted += 1;
                                let send_ok =
                                    active[i].events.send(MgBatchEvent::Token(tid)).is_ok();
                                if mg_batch_should_finish_1236_ir(
                                    send_ok,
                                    hit_stop,
                                    active[i].emitted as u64,
                                    active[i].max_new as u64,
                                ) {
                                    finished = true;
                                    stopped = hit_stop;
                                    break;
                                }
                                let trigger_close = {
                                    let slot_ref = &mut active[i];
                                    if let Some(ref mut bdec) = slot_ref.budget_dec {
                                        observe_mg_budget_token(
                                            &tok,
                                            bdec,
                                            &mut slot_ref.budget_guard,
                                            tid,
                                        )
                                    } else {
                                        false
                                    }
                                };
                                if trigger_close {
                                    budget_cut_at = Some(k + 1);
                                    break;
                                }
                            }
                            if !finished {
                                if let Some(keep) = budget_cut_at {
                                    let slot_id = active[i].slot;
                                    let drop_n = acc.len().saturating_sub(keep);
                                    engine.rollback_slot(slot_id, drop_n);
                                    active[i].budget_dec = None;
                                    if !engine.can_inject_budget_close_slot(
                                        slot_id,
                                        active[i].emitted,
                                        active[i].max_new,
                                        close_seq.len(),
                                    ) {
                                        // Issue #1405 (TensorFold#11470): close_seq would exceed
                                        // max_ctx, BasinKV gpu_full_cap, or max_new; terminate
                                        // cleanly with finish_reason="length" without affecting
                                        // sibling slots.
                                        finished = true;
                                        stopped = false;
                                    } else {
                                        let _ = active[i].events.send(MgBatchEvent::BudgetClosed);
                                        for &ct in &close_seq {
                                            let _ = active[i].events.send(MgBatchEvent::Token(ct));
                                        }
                                        active[i].emitted += close_seq.len();
                                        match engine.prefill_slot(slot_id, &close_seq) {
                                            Ok(next_tok) => {
                                                let hit_stop =
                                                    mg_is_stop_tok_1236_ir(next_tok as u64);
                                                active[i].cur_tok = next_tok;
                                                active[i].emitted += 1;
                                                let send_ok = active[i]
                                                    .events
                                                    .send(MgBatchEvent::Token(next_tok))
                                                    .is_ok();
                                                if mg_batch_should_finish_1236_ir(
                                                    send_ok,
                                                    hit_stop,
                                                    active[i].emitted as u64,
                                                    active[i].max_new as u64,
                                                ) {
                                                    finished = true;
                                                    stopped = hit_stop;
                                                }
                                            }
                                            Err(e) => {
                                                let _ =
                                                    active[i].events.send(MgBatchEvent::Error(e));
                                                finished = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if finished {
                                let done = active.remove(i);
                                let _ = done.events.send(MgBatchEvent::Done(stopped));
                                free_slots.push(done.slot);
                            } else {
                                i += 1;
                            }
                        }
                    }
                    Err(e) => {
                        for done in active.drain(..) {
                            let _ = done.events.send(MgBatchEvent::Error(e.clone()));
                            free_slots.push(done.slot);
                        }
                    }
                }
            } else {
                // Non-spec fallback: if a long prompt just finished and pending long prompts wait,
                // run up to 6 decode steps so channel headers flush before the next prefill!
                let burst = mg_interleave_burst_steps_v370_ir(
                    admitted_long,
                    mg_non_empty_1236_ir(pending.len() as u64),
                    active.iter().any(|a| a.emitted < 6),
                ) as usize;
                for _ in 0..burst {
                    if !mg_non_empty_1236_ir(active.len() as u64) {
                        break;
                    }
                    let b_slots: Vec<usize> = active.iter().map(|a| a.slot).collect();
                    let b_toks: Vec<u32> = active.iter().map(|a| a.cur_tok).collect();
                    match engine.decode_batch_slots(&b_slots, &b_toks) {
                        Ok(next_toks) => {
                            let mut i = 0;
                            let mut out_idx = 0;
                            while mg_slot_in_bounds_1236_ir(i as u64, active.len() as u64) {
                                let tok_id = next_toks[out_idx];
                                out_idx += 1;
                                let hit_stop = mg_is_stop_tok_1236_ir(tok_id as u64);
                                active[i].cur_tok = tok_id;
                                active[i].emitted += 1;
                                let send_ok =
                                    active[i].events.send(MgBatchEvent::Token(tok_id)).is_ok();
                                let mut done_now = mg_batch_should_finish_1236_ir(
                                    send_ok,
                                    hit_stop,
                                    active[i].emitted as u64,
                                    active[i].max_new as u64,
                                );
                                let mut stop_now = hit_stop;
                                if !done_now {
                                    let trigger_close = {
                                        let slot_ref = &mut active[i];
                                        if let Some(ref mut bdec) = slot_ref.budget_dec {
                                            observe_mg_budget_token(
                                                &tok,
                                                bdec,
                                                &mut slot_ref.budget_guard,
                                                tok_id,
                                            )
                                        } else {
                                            false
                                        }
                                    };
                                    if trigger_close {
                                        let slot_id = active[i].slot;
                                        active[i].budget_dec = None;
                                        if !engine.can_inject_budget_close_slot(
                                            slot_id,
                                            active[i].emitted,
                                            active[i].max_new,
                                            close_seq.len(),
                                        ) {
                                            done_now = true;
                                            stop_now = false;
                                        } else {
                                            let _ =
                                                active[i].events.send(MgBatchEvent::BudgetClosed);
                                            for &ct in &close_seq {
                                                let _ =
                                                    active[i].events.send(MgBatchEvent::Token(ct));
                                            }
                                            active[i].emitted += close_seq.len();
                                            match engine.prefill_slot(slot_id, &close_seq) {
                                                Ok(next_tok) => {
                                                    let hs2 =
                                                        mg_is_stop_tok_1236_ir(next_tok as u64);
                                                    active[i].cur_tok = next_tok;
                                                    active[i].emitted += 1;
                                                    let ok2 = active[i]
                                                        .events
                                                        .send(MgBatchEvent::Token(next_tok))
                                                        .is_ok();
                                                    if mg_batch_should_finish_1236_ir(
                                                        ok2,
                                                        hs2,
                                                        active[i].emitted as u64,
                                                        active[i].max_new as u64,
                                                    ) {
                                                        done_now = true;
                                                        stop_now = hs2;
                                                    }
                                                }
                                                Err(e) => {
                                                    let _ = active[i]
                                                        .events
                                                        .send(MgBatchEvent::Error(e));
                                                    done_now = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if done_now {
                                    let done = active.remove(i);
                                    let _ = done.events.send(MgBatchEvent::Done(stop_now));
                                    free_slots.push(done.slot);
                                } else {
                                    i += 1;
                                }
                            }
                        }
                        Err(e) => {
                            for done in active.drain(..) {
                                let _ = done.events.send(MgBatchEvent::Error(e.clone()));
                                free_slots.push(done.slot);
                            }
                            break;
                        }
                    }
                }
            }

            match rx.recv_timeout(Duration::from_micros(0)) {
                Ok(job) => pending.push(job),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    if mg_both_empty_1236_ir(active.len() as u64, pending.len() as u64) {
                        break;
                    }
                }
            }
        }
    });
    tx
}

#[inline]
fn mg_swa_retain_shared_1535_enabled() -> bool {
    std::env::var("LEANSONIC_MG_SWA_RETAIN_SHARED")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

fn mg_swa_exact_reuse_1536_enabled() -> bool {
    std::env::var("LEANSONIC_MG_SWA_EXACT_REUSE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

fn mg_prefix_reuse_enabled() -> bool {
    std::env::var("LEANSONIC_MG_PREFIX_REUSE").ok().as_deref() == Some("1")
}

/// Issue `#1522`: Opt-in 2-slot Host-RAM SWA-only ring checkpoints (`--swa-checkpoints <N>` or
/// `LEANSONIC_MG_SWA_CHECKPOINTS=<N>`, default `0` = disabled, capped at `2` slots).
#[inline]
fn mg_swa_checkpoints_slots() -> usize {
    std::env::var("LEANSONIC_MG_SWA_CHECKPOINTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
        .min(leansonic_core::generated_spec::MG_SWA_CKPT_MAX_SLOTS_1522_SSOT)
}

fn mg_exppack_enabled() -> bool {
    std::env::var("LEANSONIC_EXPPACK_KV")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

struct MgParkedEntry {
    tokens: Vec<u32>,
    state: MuseGlimmerParkedState,
    last_used: u64,
}

/// Issue `#1425`: Bounded LRU Host-RAM `PromptParkPool` for `Muse-Glimmer-1.5` (`Pop-Before-Park`
/// `#728`, cgroup-clamped budget `#683`, `#830` Linux glibc `malloc_trim(0)`, and `0-ULP` `ExpPack`).
struct MgSessionParkPool {
    budget_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: Vec<MgParkedEntry>,
}

impl Default for MgSessionParkPool {
    fn default() -> Self {
        Self::new(leansonic_core::sticky_slot::resolve_prompt_park_budget_bytes(None))
    }
}

impl MgSessionParkPool {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            tick: 0,
            entries: Vec::new(),
        }
    }

    fn pop_longest_strict_prefix(
        &mut self,
        prompt_ids: &[u32],
    ) -> Option<(Vec<u32>, MuseGlimmerParkedState)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let plen = e.tokens.len();
            if plen >= EXPPACK_PARK_MIN_TOKENS_1425_SSOT
                && plen < prompt_ids.len()
                && prompt_ids.starts_with(&e.tokens)
                && best.is_none_or(|(_, bl)| plen > bl)
            {
                best = Some((idx, plen));
            }
        }
        let (idx, _) = best?;
        let entry = self.entries.swap_remove(idx);
        self.used_bytes = self.used_bytes.saturating_sub(entry.state.stored_bytes);
        Some((entry.tokens, entry.state))
    }

    fn park(&mut self, tokens: Vec<u32>, state: MuseGlimmerParkedState) -> bool {
        let entry_bytes = state.stored_bytes;
        if !session_park_admit_1425_ir(
            self.budget_bytes > 0,
            tokens.len() as u64,
            EXPPACK_PARK_MIN_TOKENS_1425_SSOT as u64,
            entry_bytes as u64,
            self.budget_bytes as u64,
        ) {
            return false;
        }
        let mut freed = 0usize;
        // Drop any duplicate exact-token entry before admitting fresh state
        if let Some(dup_idx) = self.entries.iter().position(|e| e.tokens == tokens) {
            let old = self.entries.swap_remove(dup_idx);
            self.used_bytes = self.used_bytes.saturating_sub(old.state.stored_bytes);
            freed = freed.saturating_add(old.state.stored_bytes);
        }
        while self.used_bytes.saturating_add(entry_bytes) > self.budget_bytes {
            let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            let evicted = self.entries.swap_remove(lru_idx);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.state.stored_bytes);
            freed = freed.saturating_add(evicted.state.stored_bytes);
        }
        if leansonic_core::host_ram::should_trim_heap(freed) {
            let _ = leansonic_core::host_ram::release_free_heap_if_linux();
        }
        self.tick = self.tick.wrapping_add(1);
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        self.entries.push(MgParkedEntry {
            tokens,
            state,
            last_used: self.tick,
        });
        true
    }
}

/// Opt-in `C=1` multi-turn KV prefix reuse state (`#1278`), multi-session `PromptParkPool`
/// (`#1425`), and opt-in 2-slot Host-RAM SWA-only ring checkpoints (`#1522`).
struct MgSinglePrefixState {
    prompt_ids: Vec<u32>,
    /// Exact token sequence currently resident in GPU slot-0 Global KV `[0..len)` (`#1522`).
    gpu_global_tokens: Vec<u32>,
    valid: bool,
    park_pool: MgSessionParkPool,
    swa_ckpts: leansonic_core::muse_glimmer_gpu::MgSwaCheckpointPool,
}

impl Default for MgSinglePrefixState {
    fn default() -> Self {
        Self {
            prompt_ids: Vec::new(),
            gpu_global_tokens: Vec::new(),
            valid: false,
            park_pool: MgSessionParkPool::default(),
            swa_ckpts: leansonic_core::muse_glimmer_gpu::MgSwaCheckpointPool::new(
                mg_swa_checkpoints_slots(),
            ),
        }
    }
}

impl MgSinglePrefixState {
    fn invalidate(&mut self) {
        self.prompt_ids.clear();
        self.valid = false;
    }

    fn plan_reuse(
        &self,
        new_prompt_ids: &[u32],
        chunk_cap: usize,
        target_hw: usize,
        df2_commit: usize,
        df2_enabled: bool,
        basin_enabled: bool,
    ) -> usize {
        if !self.valid || basin_enabled {
            return 0;
        }
        let lcp_len = self
            .prompt_ids
            .iter()
            .zip(new_prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        mg_prefix_reuse_plan_1278_ir(
            self.prompt_ids.len() as u64,
            new_prompt_ids.len() as u64,
            lcp_len as u64,
            chunk_cap as u64,
            target_hw as u64,
            df2_commit as u64,
            df2_enabled,
        ) as usize
    }

    fn commit(&mut self, prompt_ids: &[u32]) {
        self.prompt_ids.clear();
        self.prompt_ids.extend_from_slice(prompt_ids);
        self.valid = true;
    }
}

enum MgEngineMode {
    Single(Box<Mutex<(MuseGlimmerGpuEngine, MgSinglePrefixState)>>),
    Batched(Mutex<Sender<MgBatchJob>>),
}

pub struct MuseGlimmerServingBackend {
    mode: MgEngineMode,
    tok: Arc<QwenBpeTokenizer>,
    default_effort: String,
    use_dflash2: bool,
    max_ctx: usize,
    model_id: String,
    label: String,
}

impl MuseGlimmerServingBackend {
    pub fn new(
        engine: MuseGlimmerGpuEngine,
        tok: QwenBpeTokenizer,
        default_effort: String,
        use_dflash2: bool,
    ) -> Self {
        let max_ctx = engine.max_ctx();
        let max_slots = engine.max_slots();
        let has_df2 = use_dflash2 && engine.has_dflash2();
        let tok = Arc::new(tok);
        let (mode, label) = if mg_is_batched_mode_1236_ir(max_slots as u64) {
            let tx = spawn_mg_batch_scheduler(engine, tok.clone(), has_df2);
            let tag = if has_df2 {
                format!(
                    "Muse-Glimmer-1.5-30B-NVFP4 + Batched DFlash-2 Continuous Batch (C={max_slots}, Blackwell sm_120a)"
                )
            } else {
                format!(
                    "Muse-Glimmer-1.5-30B-NVFP4 Continuous Batch (C={max_slots}, Blackwell sm_120a)"
                )
            };
            (MgEngineMode::Batched(Mutex::new(tx)), tag)
        } else {
            let lbl = if has_df2 {
                "Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (Blackwell sm_120a)".to_string()
            } else {
                "Muse-Glimmer-1.5-30B-NVFP4 Solo (Blackwell sm_120a)".to_string()
            };
            (
                MgEngineMode::Single(Box::new(Mutex::new((
                    engine,
                    MgSinglePrefixState::default(),
                )))),
                lbl,
            )
        };
        Self {
            mode,
            tok,
            default_effort,
            use_dflash2: has_df2,
            max_ctx,
            model_id: "muse-glimmer-1.5-30b-nvfp4".to_string(),
            label,
        }
    }

    fn encode_req(&self, req: &GenerationRequest) -> Vec<u32> {
        let effort = req
            .reasoning_effort
            .as_deref()
            .unwrap_or(self.default_effort.as_str());
        if mg_non_empty_1236_ir(req.messages.len() as u64) {
            encode_muse_glimmer_chat_prompt_with_tools(
                &self.tok,
                &req.messages,
                &req.message_tool_calls,
                &req.message_tool_call_ids,
                &req.message_reasoning,
                effort,
                &req.tools,
                req.tool_choice.as_ref(),
            )
        } else {
            let turns = vec![("user".to_string(), req.prompt.clone())];
            encode_muse_glimmer_chat_prompt_with_tools(
                &self.tok,
                &turns,
                &[],
                &[],
                &[],
                effort,
                &req.tools,
                req.tool_choice.as_ref(),
            )
        }
    }
}

impl ServingBackend for MuseGlimmerServingBackend {
    fn backend_label(&self) -> String {
        self.label.clone()
    }

    fn model_ids(&self) -> Vec<String> {
        vec![
            self.model_id.clone(),
            "glimmer_1_5".to_string(),
            "Muse-Glimmer-1.5-30B-NVFP4".to_string(),
        ]
    }

    fn prepare_request(&self, req: &GenerationRequest) -> Result<Option<Vec<u32>>, PreStreamError> {
        let ids = self.encode_req(req);
        if mg_prompt_exceeds_ctx_1236_ir(ids.len() as u64, self.max_ctx as u64) {
            return Err(PreStreamError {
                code: "context_length_exceeded",
                error_type: "invalid_request_error",
                message: format!(
                    "prompt length {} exceeds max_ctx {}",
                    ids.len(),
                    self.max_ctx
                ),
            });
        }
        Ok(Some(ids))
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        self.generate_stream_cancellable(req, slot_id, cancel, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                on_delta(s);
            }
        })
    }

    fn generate_prepared_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        cancel: Arc<AtomicBool>,
        prepared_prompt_ids: Option<Vec<u32>>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let prompt_ids = prepared_prompt_ids.unwrap_or_else(|| self.encode_req(req));
        let prompt_tokens = prompt_ids.len();
        let max_new = mg_max_new_clamped_1236_ir(
            req.max_tokens as u64,
            self.max_ctx as u64,
            prompt_tokens as u64,
        ) as usize;

        let mut dec = MgChannelDecoder::with_tools(&req.tools, req.tool_choice.as_ref());
        let mut token_ids = Vec::with_capacity(max_new.min(4096));
        let mut prefill_chunks_executed = 1usize;
        let (emitted, hit_stop) = match &self.mode {
            MgEngineMode::Single(mtx) => {
                let mut guard = mtx
                    .lock()
                    .map_err(|_| "MuseGlimmerGpuEngine mutex poisoned".to_string())?;
                let (engine, prefix_state) = &mut *guard;
                let chunk_cap = engine.chunk_cap().max(1);
                let reuse_len = if mg_prefix_reuse_enabled() {
                    prefix_state.plan_reuse(
                        &prompt_ids,
                        chunk_cap,
                        engine.written_high_water(),
                        engine.df2_ctx_len(),
                        self.use_dflash2,
                        engine.basin_enabled(),
                    )
                } else {
                    0
                };
                // Issue `#1522` / `#1535` / `#1536`: Opt-in 2-slot Host-RAM SWA-only ring
                // checkpoints when live slot-0 SWA ring has wrapped (`reuse_len == 0`) while GPU
                // Global KV `[0..lcp)` is intact.
                let mut swa_ckpt_reuse_len = 0usize;
                let mut swa_restore_sel: Option<
                    leansonic_core::muse_glimmer_gpu::SwaMatchSelection,
                > = None;
                let mut swa_exact_first_tok: Option<u32> = None;
                let swa_ckpt_enabled = prefix_state.swa_ckpts.max_slots() > 0;
                let is_plain_greedy_exact_1536 = req.tools.is_empty()
                    && req.tool_choice.is_none()
                    && req.reasoning_budget_tokens.is_none()
                    && req.response_format.is_none()
                    && max_new > 1;
                if reuse_len == 0 && swa_ckpt_enabled && !engine.basin_enabled() {
                    let global_valid_prefix =
                        leansonic_core::muse_glimmer_gpu::longest_common_prefix_len(
                            &prefix_state.gpu_global_tokens,
                            &prompt_ids,
                        );
                    // `#1536`: Exact-match reuse (`snap_pos == N == global_valid_prefix`) skipping
                    // 1-row tail prefill and redundant `124.125 MiB` D2H + ExpPack recompression.
                    if mg_swa_exact_reuse_1536_enabled() && is_plain_greedy_exact_1536 {
                        if let Some((_n, _tok, ckpt)) = prefix_state.swa_ckpts.plan_exact_match(
                            &prompt_ids,
                            global_valid_prefix,
                            engine.gpu_full_cap(),
                            engine.swa_ring_cap(),
                            max_new,
                            self.use_dflash2,
                            engine.basin_enabled(),
                            is_plain_greedy_exact_1536,
                        ) {
                            if let Ok(restored_tok) = engine.restore_slot0_swa_exact_1536(
                                &ckpt,
                                &prompt_ids,
                                global_valid_prefix,
                                max_new,
                                is_plain_greedy_exact_1536,
                            ) {
                                swa_exact_first_tok = Some(restored_tok);
                            }
                        }
                    }
                    // `#1522` + `#1535`: Strict-prefix restore with deferred promotion (`R` retained
                    // across short append `Y` when `RXY` can rewind back to `RX`).
                    if swa_exact_first_tok.is_none() {
                        if let Some(sel) = prefix_state.swa_ckpts.plan_restore(
                            &prompt_ids,
                            global_valid_prefix,
                            engine.gpu_full_cap(),
                            engine.swa_ring_cap(),
                            self.use_dflash2,
                            engine.basin_enabled(),
                        ) {
                            if engine
                                .restore_slot0_swa_only(&sel.ckpt, sel.lcp, global_valid_prefix)
                                .is_ok()
                            {
                                swa_ckpt_reuse_len = sel.lcp;
                                swa_restore_sel = Some(sel);
                            }
                        }
                    }
                }
                // Issue `#1425`: Pop-Before-Park (`#728`) multi-session Host-RAM parking when live
                // slot-0 and SWA-only checkpoints cannot satisfy the incoming prompt directly.
                let mut parked_reuse_len = 0usize;
                if reuse_len == 0
                    && swa_exact_first_tok.is_none()
                    && swa_ckpt_reuse_len == 0
                    && mg_prefix_reuse_enabled()
                    && !engine.basin_enabled()
                {
                    let popped = prefix_state
                        .park_pool
                        .pop_longest_strict_prefix(&prompt_ids);
                    if prefix_state.valid
                        && prefix_state.prompt_ids.len() >= EXPPACK_PARK_MIN_TOKENS_1425_SSOT
                        && prefix_state.park_pool.budget_bytes > 0
                    {
                        if let Ok(snap) = engine.snapshot_slot0_state(mg_exppack_enabled()) {
                            let prev_toks = std::mem::take(&mut prefix_state.prompt_ids);
                            let _ = prefix_state.park_pool.park(prev_toks, snap);
                        }
                    }
                    prefix_state.invalidate();
                    if let Some((pop_toks, pop_snap)) = popped {
                        if engine.restore_slot0_state(&pop_snap).is_ok() {
                            parked_reuse_len = pop_toks.len();
                            prefix_state.gpu_global_tokens = pop_toks;
                        }
                    }
                } else {
                    // Invalidate before mutating GPU KV so any error/cancel leaves state conservatively cold.
                    prefix_state.invalidate();
                }
                let was_cold_prefill_1536 = reuse_len == 0
                    && swa_exact_first_tok.is_none()
                    && swa_ckpt_reuse_len == 0
                    && parked_reuse_len == 0;
                let first_tok = if let Some(exact_tok) = swa_exact_first_tok {
                    // `#1536`: 0 prefill chunks, 0 B redundant checkpoint D2H/recompression;
                    // Global KV `[0..N)` and existing checkpoint Arc remain intact.
                    prefill_chunks_executed = 0;
                    exact_tok
                } else {
                    let prefill_slice = if reuse_len > 0 && reuse_len < prompt_ids.len() {
                        engine.restore_prefix_pos_slot0(reuse_len);
                        prefix_state.gpu_global_tokens.truncate(reuse_len);
                        &prompt_ids[reuse_len..]
                    } else if swa_ckpt_reuse_len > 0 && swa_ckpt_reuse_len < prompt_ids.len() {
                        prefix_state.gpu_global_tokens.truncate(swa_ckpt_reuse_len);
                        &prompt_ids[swa_ckpt_reuse_len..]
                    } else if parked_reuse_len > 0 && parked_reuse_len < prompt_ids.len() {
                        &prompt_ids[parked_reuse_len..]
                    } else {
                        engine.reset();
                        prefix_state.gpu_global_tokens.clear();
                        &prompt_ids[..]
                    };
                    prefill_chunks_executed = prefill_slice.len().div_ceil(chunk_cap);
                    let ft = engine.prefill_tokens(prefill_slice)?;
                    prefix_state.gpu_global_tokens.clear();
                    prefix_state
                        .gpu_global_tokens
                        .extend_from_slice(&prompt_ids);
                    if swa_ckpt_enabled
                        && !engine.basin_enabled()
                        && prompt_ids.len() >= leansonic_core::generated_spec::MG_SWA_WINDOW_SSOT
                        && prompt_ids.len() <= engine.gpu_full_cap()
                    {
                        if let Ok(ckpt) =
                            engine.snapshot_slot0_swa_only(prompt_ids.clone(), mg_exppack_enabled())
                        {
                            prefix_state.swa_ckpts.commit_after_save(
                                ckpt,
                                swa_restore_sel.as_ref(),
                                engine.swa_ring_cap(),
                                self.use_dflash2,
                                engine.basin_enabled(),
                                mg_swa_retain_shared_1535_enabled(),
                            );
                        }
                    }
                    ft
                };
                let forced_tool_prefix_1502: Option<Vec<u32>> = if !req.tools.is_empty() {
                    match req.tool_choice.as_ref() {
                        Some(ToolChoice::Required) => {
                            let p = self.tok.encode("<atem:function_calls><atem:invoke name=\"");
                            if p.is_empty() {
                                None
                            } else {
                                Some(p)
                            }
                        }
                        Some(ToolChoice::NamedFunction(name)) => {
                            let p = self.tok.encode(&format!(
                                "<atem:function_calls><atem:invoke name=\"{}\">",
                                escape_mg_text(name)
                            ));
                            if p.is_empty() {
                                None
                            } else {
                                Some(p)
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let mut tool_enforcer_1502 = forced_tool_prefix_1502.as_ref().map(|pfx| {
                    let pfx_usize: Vec<usize> = pfx.iter().map(|&t| t as usize).collect();
                    leansonic_core::serving::ToolChoiceEnforcer::new(
                        req.tool_choice.clone(),
                        pfx_usize.first().copied().into_iter().collect(),
                        false,
                        Some(MG_TOK_EOM as usize),
                        pfx_usize,
                    )
                    .with_thinking_guard(req.thinking_disabled(), vec![MG_TOK_START as usize])
                });
                let mut forced_close_injected = false;
                let (em, hs) = if req.reasoning_budget_tokens.is_none()
                    && tool_enforcer_1502.is_none()
                {
                    let (em, hs, _acc, _cyc) = engine.decode_streaming(
                        first_tok,
                        max_new,
                        self.use_dflash2,
                        &MG_STOP_TOKENS,
                        &cancel,
                        |tok_id| {
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                        },
                    )?;
                    (em, hs)
                } else if let Some(ref mut enf) = tool_enforcer_1502 {
                    // Issue `#1502`: Allow internal `to=self` reasoning (`MG_TOK_HEADER_START..MG_TOK_EOM`)
                    // to finish first when enabled, then enforce the required/named ATEM prefix via
                    // Lean-governed `ToolChoiceEnforcer` (`0 B` extra VRAM) if the model did not open it.
                    let mut saw_reasoning = false;
                    let mut need_inject_tool = false;
                    let (mut em, mut hs, _acc, _cyc) = engine.decode_streaming_until(
                        first_tok,
                        max_new,
                        self.use_dflash2,
                        &MG_STOP_TOKENS,
                        &cancel,
                        |tok_id| {
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                            enf.observe_token(tok_id as usize);
                            if dec.is_reasoning() {
                                saw_reasoning = true;
                                return true;
                            }
                            if enf.is_forcing_active()
                                && dec.tool_calls_json.is_empty()
                                && (saw_reasoning
                                    || req.thinking_disabled()
                                    || tok_id == MG_TOK_MESSAGE)
                            {
                                need_inject_tool = true;
                                return false;
                            }
                            true
                        },
                    )?;
                    if need_inject_tool && !hs && em < max_new && !cancel.load(Ordering::Relaxed) {
                        let pfx: Vec<u32> = enf
                            .remaining_forced_prefix()
                            .iter()
                            .map(|&t| t as u32)
                            .collect();
                        if !pfx.is_empty() {
                            for &pt in &pfx {
                                token_ids.push(pt as usize);
                                dec.push_token(&self.tok, pt, &mut *on_event);
                                enf.observe_token(pt as usize);
                            }
                            if let Ok(next_tok) = engine.prefill_tokens(&pfx) {
                                forced_close_injected = true;
                                let rem = max_new.saturating_sub(em);
                                if rem > 0 {
                                    let (em2, hs2, _acc2, _cyc2) = engine.decode_streaming(
                                        next_tok,
                                        rem,
                                        self.use_dflash2,
                                        &MG_STOP_TOKENS,
                                        &cancel,
                                        |tok_id| {
                                            token_ids.push(tok_id as usize);
                                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                                        },
                                    )?;
                                    em += em2;
                                    hs = hs2;
                                }
                            }
                        }
                    }
                    (em, hs)
                } else {
                    let mut budget_guard = ReasoningBudgetGuard::new(req.reasoning_budget_tokens);
                    let mut need_force_close = false;
                    let (mut em, mut hs, _acc, _cyc) = engine.decode_streaming_until(
                        first_tok,
                        max_new,
                        self.use_dflash2,
                        &MG_STOP_TOKENS,
                        &cancel,
                        |tok_id| {
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                            if dec.is_reasoning()
                                && !dec.budget_closed()
                                && !mg_is_control_tok_1236_ir(tok_id as u64)
                            {
                                let (_take, close_now) = budget_guard.accept_thinking_batch(1);
                                if close_now {
                                    dec.set_budget_closed(true);
                                    need_force_close = true;
                                    return false;
                                }
                            }
                            true
                        },
                    )?;
                    if need_force_close && !hs && em < max_new && !cancel.load(Ordering::Relaxed) {
                        let close_seq = build_mg_budget_close_tokens(&self.tok);
                        if engine.can_inject_budget_close_slot(0, em, max_new, close_seq.len()) {
                            forced_close_injected = true;
                            for &ct in &close_seq {
                                token_ids.push(ct as usize);
                                dec.push_token(&self.tok, ct, &mut *on_event);
                            }
                            em += close_seq.len();
                            let resume_tok = engine.prefill_slot(0, &close_seq)?;
                            let (em2, hs2, _acc2, _cyc2) = engine.decode_streaming(
                                resume_tok,
                                max_new.saturating_sub(em),
                                self.use_dflash2,
                                &MG_STOP_TOKENS,
                                &cancel,
                                |tok_id| {
                                    token_ids.push(tok_id as usize);
                                    dec.push_token(&self.tok, tok_id, &mut *on_event);
                                },
                            )?;
                            em += em2;
                            hs = hs2;
                        } else {
                            // Issue #1405 (TensorFold#11470): close_seq would exceed max_ctx,
                            // BasinKV gpu_full_cap, or max_new; finish cleanly with length.
                            hs = false;
                        }
                    }
                    (em, hs)
                };
                if !cancel.load(Ordering::Relaxed) && !forced_close_injected {
                    if swa_ckpt_enabled && was_cold_prefill_1536 && is_plain_greedy_exact_1536 {
                        prefix_state
                            .swa_ckpts
                            .activate_verified_cold_first_tok(&prompt_ids, first_tok);
                    }
                    if mg_prefix_reuse_enabled() {
                        prefix_state.commit(&prompt_ids);
                    }
                }
                (em, hs)
            }
            MgEngineMode::Batched(tx_mtx) => {
                let (ev_tx, ev_rx) = mpsc::channel();
                {
                    let tx = tx_mtx
                        .lock()
                        .map_err(|_| "MuseGlimmer batch scheduler mutex poisoned".to_string())?;
                    tx.send(MgBatchJob {
                        prompt: prompt_ids,
                        max_new,
                        reasoning_budget_tokens: req.reasoning_budget_tokens,
                        events: ev_tx,
                        cancel: cancel.clone(),
                    })
                    .map_err(|_| "MuseGlimmer batch scheduler stopped".to_string())?;
                }
                let mut em = 0usize;
                let mut hs = false;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        MgBatchEvent::Token(tok_id) => {
                            em += 1;
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                        }
                        MgBatchEvent::BudgetClosed => {
                            dec.set_budget_closed(true);
                        }
                        MgBatchEvent::Done(stop) => {
                            hs = stop;
                            break;
                        }
                        MgBatchEvent::Error(e) => return Err(e),
                    }
                }
                (em, hs)
            }
        };
        dec.finish(on_event);

        let finish_reason = if !dec.tool_calls_json.is_empty() {
            FinishReason::ToolCalls
        } else if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        Ok(GenerationOutput {
            model: if !mg_non_empty_1236_ir(req.model.len() as u64) {
                self.model_id.clone()
            } else {
                req.model.clone()
            },
            text: dec.visible,
            reasoning_content: dec.reasoning,
            tool_calls_json: dec.tool_calls_json,
            token_ids,
            step_logit_bits: Vec::new(),
            prefill_chunks_executed,
            finish_reason,
            usage: OpenAiUsage::new(prompt_tokens, emitted),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NORMAL_TOK: u32 = 42;

    fn run_stream(events: &[(u32, &[u8])]) -> (String, String, String, String) {
        let mut dec = MgChannelDecoder::new();
        let mut streamed_vis = String::new();
        let mut streamed_rea = String::new();
        for &(id, bytes) in events {
            dec.push_token_bytes(id, bytes, |ev| match ev {
                StreamDelta::Visible(s) => streamed_vis.push_str(s),
                StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
                StreamDelta::Keepalive => {}
            });
        }
        dec.finish(|ev| match ev {
            StreamDelta::Visible(s) => streamed_vis.push_str(s),
            StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
            StreamDelta::Keepalive => {}
        });
        assert_eq!(dec.visible, streamed_vis);
        assert_eq!(dec.reasoning, streamed_rea);
        (dec.visible, dec.reasoning, streamed_vis, streamed_rea)
    }

    #[test]
    fn red_green_1261_bare_to_self_never_leaks_and_bare_to_user_strips_tag() {
        // 1. Standard reasoning -> bare `to=user<|message|>` -> bare ` to=self<|message|>` -> bare ` to=user constrain=json<|message|>`
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=self"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"thinking step 1"),
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"Draft answer."),
            (NORMAL_TOK, b" to=self"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"SECRET_REASONING_MUST_NOT_LEAK"),
            (NORMAL_TOK, b"\nto=user constrain=json"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"{\"ok\":true}"),
            (MG_TOK_EOT, b""),
        ];
        let (vis, rea, _, _) = run_stream(&seq);
        assert_eq!(vis, "Draft answer.{\"ok\":true}");
        assert_eq!(rea, "thinking step 1SECRET_REASONING_MUST_NOT_LEAK");
        assert!(!vis.contains("to=self"));
        assert!(!vis.contains("to=user"));
        assert!(!vis.contains("SECRET_REASONING_MUST_NOT_LEAK"));
        assert!(!rea.contains("to=user"));

        // 2. Byte-by-byte streaming split invariance (every single byte arrives as a separate token!)
        let mut byte_seq: Vec<(u32, &[u8])> = Vec::new();
        for &(id, bytes) in &seq {
            if id == NORMAL_TOK {
                for i in 0..bytes.len() {
                    byte_seq.push((NORMAL_TOK, &bytes[i..i + 1]));
                }
            } else {
                byte_seq.push((id, b""));
            }
        }
        let (vis_b, rea_b, _, _) = run_stream(&byte_seq);
        assert_eq!(vis_b, vis);
        assert_eq!(rea_b, rea);
    }

    #[test]
    fn red_green_1261_word_boundary_and_eof_flush_no_false_positives() {
        // `xto=user<|message|>` must NOT match bare header (word char `x` precedes `to=`).
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=self"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"check xto=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b" still_secret"),
            (MG_TOK_EOM, b""),
            (MG_TOK_START, b""),
            (NORMAL_TOK, b"assistant to=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"see var xto=self and literal to=user"),
        ];
        let (vis, rea, _, _) = run_stream(&seq);
        assert_eq!(rea, "check xto=user still_secret");
        // Trailing ` to=user` with no `<|message|>` before EOF MUST be flushed literally!
        assert_eq!(vis, "see var xto=self and literal to=user");

        // Same test split byte-by-byte across `x` | `to=user`!
        let mut byte_seq: Vec<(u32, &[u8])> = Vec::new();
        for &(id, bytes) in &seq {
            if id == NORMAL_TOK {
                for i in 0..bytes.len() {
                    byte_seq.push((NORMAL_TOK, &bytes[i..i + 1]));
                }
            } else {
                byte_seq.push((id, b""));
            }
        }
        let (vis_b, rea_b, _, _) = run_stream(&byte_seq);
        assert_eq!(vis_b, vis);
        assert_eq!(rea_b, rea);
    }

    #[test]
    fn red_green_1261_utf8_and_normal_prose_today_no_loss() {
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, "こんにちは to".as_bytes()),
            (NORMAL_TOK, b"day is great! to=foo bar "),
            (NORMAL_TOK, "完了to=self".as_bytes()),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, "内部推論".as_bytes()),
            (MG_TOK_EOT, b""),
        ];
        let (vis, rea, _, _) = run_stream(&seq);
        assert_eq!(vis, "こんにちは today is great! to=foo bar 完了");
        assert_eq!(rea, "内部推論");
    }

    #[test]
    fn red_green_1261_lean_ir_non_leakage_parity() {
        // From Header, Reasoning, or Visible: bare/header to=self ALWAYS transitions to Reasoning (1)
        // when budget_closed == false (0-ULP equivalence with #1261).
        for cur in [0u64, 1, 2] {
            let in_hdr = cur == 0;
            let next = mg_channel_next_state_with_budget_1275_ir(
                cur,
                MG_TOK_MESSAGE as u64,
                in_hdr,
                !in_hdr,
                true,
                false,
            );
            assert_eq!(
                next, 1,
                "to=self must transition to Reasoning from cur={cur}"
            );
        }
        // Stray <|message|> in Reasoning without bare header stays in Reasoning (never leaks!).
        assert_eq!(
            mg_channel_next_state_with_budget_1275_ir(
                1,
                MG_TOK_MESSAGE as u64,
                false,
                false,
                false,
                false
            ),
            1
        );
        // Bare to=user transitions from Reasoning (1) to Visible (2).
        assert_eq!(
            mg_channel_next_state_with_budget_1275_ir(
                1,
                MG_TOK_MESSAGE as u64,
                false,
                true,
                false,
                false
            ),
            2
        );
        assert!(mg_bare_header_fits_1261_ir(1));
        assert!(mg_bare_header_fits_1261_ir(
            MG_BARE_HEADER_MAX_BYTES_SSOT as u64
        ));
        assert!(!mg_bare_header_fits_1261_ir(0));
        assert!(!mg_bare_header_fits_1261_ir(
            (MG_BARE_HEADER_MAX_BYTES_SSOT + 1) as u64
        ));
    }

    #[test]
    fn red_green_1275_reasoning_budget_blocks_to_self_reentry_and_forces_visible() {
        // 1. Exhaustive Lean IR check: once budget_closed = true, NO input can reach Reasoning (1).
        for cur in [0u64, 1, 2] {
            for tok in [MG_TOK_START, MG_TOK_EOM, MG_TOK_MESSAGE, NORMAL_TOK] {
                for h_self in [false, true] {
                    for b_match in [false, true] {
                        for b_self in [false, true] {
                            let next = mg_channel_next_state_with_budget_1275_ir(
                                cur, tok as u64, h_self, b_match, b_self, true,
                            );
                            assert_ne!(
                                next, 1,
                                "budget_closed=true must never enter Reasoning (cur={cur}, tok={tok})"
                            );
                        }
                    }
                }
            }
        }
        // 2. Speculative acceptance cap under active reasoning budget
        assert_eq!(mg_budget_accept_cap_1275_ir(16, true, 3, true), 3);
        assert_eq!(mg_budget_accept_cap_1275_ir(16, false, 3, true), 16);
        assert_eq!(mg_budget_accept_cap_1275_ir(16, true, 3, false), 16);

        // 3. End-to-end decoder simulation: budget=2 closes Reasoning, forces `<|eom|><|start|>assistant to=user<|message|>`,
        //    and blocks a subsequent model-generated `<|eom|><|start|>assistant to=self<|message|>` re-entry!
        let mut dec = MgChannelDecoder::new();
        let mut guard = ReasoningBudgetGuard::new(Some(2));
        let mut vis_stream = String::new();
        let mut rea_stream = String::new();
        let feed = |dec: &mut MgChannelDecoder,
                    id: u32,
                    bytes: &[u8],
                    vs: &mut String,
                    rs: &mut String| {
            dec.push_token_bytes(id, bytes, |ev| match ev {
                StreamDelta::Visible(s) => vs.push_str(s),
                StreamDelta::Reasoning(s) => rs.push_str(s),
                StreamDelta::Keepalive => {}
            });
        };
        feed(
            &mut dec,
            NORMAL_TOK,
            b" to=self",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            MG_TOK_MESSAGE,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert!(dec.is_reasoning());
        // Token 1 of reasoning
        feed(
            &mut dec,
            NORMAL_TOK,
            b"step1 ",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert_eq!(guard.accept_thinking_batch(1), (1, false));
        // Token 2 hits budget=2 -> close_now = true
        feed(
            &mut dec,
            NORMAL_TOK,
            b"step2",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert_eq!(guard.accept_thinking_batch(1), (1, true));
        dec.set_budget_closed(true);
        // Inject forced close sequence `<|eom|><|start|>assistant to=user<|message|>`
        feed(&mut dec, MG_TOK_EOM, b"", &mut vis_stream, &mut rea_stream);
        feed(
            &mut dec,
            MG_TOK_START,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            NORMAL_TOK,
            b"assistant to=user",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            MG_TOK_MESSAGE,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert!(!dec.is_reasoning());
        // Model attempts to re-enter `to=self<|message|>` — MUST stay out of Reasoning and emit answer!
        feed(&mut dec, MG_TOK_EOM, b"", &mut vis_stream, &mut rea_stream);
        feed(
            &mut dec,
            MG_TOK_START,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            NORMAL_TOK,
            b"assistant to=self",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            MG_TOK_MESSAGE,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert!(!dec.is_reasoning());
        feed(
            &mut dec,
            NORMAL_TOK,
            b"Final answer.",
            &mut vis_stream,
            &mut rea_stream,
        );
        dec.finish(|ev| match ev {
            StreamDelta::Visible(s) => vis_stream.push_str(s),
            StreamDelta::Reasoning(s) => rea_stream.push_str(s),
            StreamDelta::Keepalive => {}
        });
        assert_eq!(dec.reasoning, "step1 step2");
        assert_eq!(dec.visible, "Final answer.");
        assert_eq!(vis_stream, "Final answer.");
        assert_eq!(rea_stream, "step1 step2");
    }

    #[test]
    fn prefix_reuse_1278_hits_and_rejects_counterexamples() {
        let mut st = MgSinglePrefixState::default();
        let p1: Vec<u32> = (0..65_792).map(|i| (i % 1000) as u32 + 10).collect();
        // Cold start -> miss
        assert_eq!(st.plan_reuse(&p1, 2048, 0, 0, true, false), 0);

        st.commit(&p1);
        let mut p2 = p1.clone();
        p2.extend((0..512).map(|i| 5000 + i as u32));
        // Valid multi-turn continuation (L=65792, N=66304, P=65536, H=66000 <= 67584, D=65920 <= 66304)
        assert_eq!(
            st.plan_reuse(&p2, 2048, 66_000, 65_920, true, false),
            65_536
        );

        // Counterexample 1: Target SWA ring overrun (H=67586 > P + chunk_cap = 67584) -> miss (0)
        assert_eq!(st.plan_reuse(&p2, 2048, 67_586, 65_920, true, false), 0);

        // Counterexample 2: DFlash-2 ring overrun (D=66370 > N=66304) -> miss (0)
        assert_eq!(st.plan_reuse(&p2, 2048, 66_371, 66_370, true, false), 0);

        // BasinKV enabled -> conservative miss (0)
        assert_eq!(st.plan_reuse(&p2, 2048, 66_000, 65_920, true, true), 0);

        // Prefix divergence at token 100 -> miss (0)
        let mut p_div = p2.clone();
        p_div[100] ^= 1;
        assert_eq!(st.plan_reuse(&p_div, 2048, 66_000, 65_920, true, false), 0);

        // Invalidation -> miss (0)
        st.invalidate();
        assert_eq!(st.plan_reuse(&p2, 2048, 66_000, 65_920, true, false), 0);
    }

    fn sample_tools_1310() -> Vec<OpenAiToolDef> {
        vec![
            OpenAiToolDef {
                name: "run".to_string(),
                description: "Run shell command".to_string(),
                parameters_json: r#"{"type":"object","properties":{"cmd":{"type":"string"},"timeout":{"type":"integer"},"dry_run":{"type":"boolean"}}}"#.to_string(),
            },
            OpenAiToolDef {
                name: "a.b".to_string(),
                description: "Dotted tool".to_string(),
                parameters_json: r#"{"type":"object","properties":{"count":{"type":"number"},"items":{"type":"array"}}}"#.to_string(),
            },
        ]
    }

    fn run_stream_with_tools(
        events: &[(u32, &[u8])],
        tools: &[OpenAiToolDef],
        tool_choice: Option<&ToolChoice>,
    ) -> (String, String, Vec<String>) {
        let mut dec = MgChannelDecoder::with_tools(tools, tool_choice);
        let mut streamed_vis = String::new();
        let mut streamed_rea = String::new();
        for &(id, bytes) in events {
            dec.push_token_bytes(id, bytes, |ev| match ev {
                StreamDelta::Visible(s) => streamed_vis.push_str(s),
                StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
                StreamDelta::Keepalive => {}
            });
        }
        dec.finish(|ev| match ev {
            StreamDelta::Visible(s) => streamed_vis.push_str(s),
            StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
            StreamDelta::Keepalive => {}
        });
        assert_eq!(dec.visible, streamed_vis);
        assert_eq!(dec.reasoning, streamed_rea);
        (dec.visible, dec.reasoning, dec.tool_calls_json)
    }

    #[test]
    fn red_green_1310_atem_channel_double_name_coercion_and_byte_streaming() {
        let tools = sample_tools_1310();
        // 1. Channel header `to=run.run` (doubled name!) + ATEM parameters with schema coercion
        // 2. Inline `<atem:function_calls>` with dotted doubled `a.b.a.b` inside `to=user`
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=self"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"planning command"),
            (MG_TOK_EOM, b""),
            (MG_TOK_START, b""),
            (NORMAL_TOK, b"assistant to=run.run"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"run.run\"><atem:parameter name=\"cmd\">ls -la</atem:parameter><atem:parameter name=\"timeout\">30</atem:parameter><atem:parameter name=\"dry_run\">true</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (MG_TOK_EOM, b""),
            (MG_TOK_START, b""),
            (NORMAL_TOK, b"assistant to=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"Calling helper: "),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"a.b.a.b\"><atem:parameter name=\"count\">2.5</atem:parameter><atem:parameter name=\"items\">[1,2]</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (NORMAL_TOK, b" Done."),
            (MG_TOK_EOT, b""),
        ];
        let (vis, rea, calls) = run_stream_with_tools(&seq, &tools, None);
        assert_eq!(rea, "planning command");
        assert_eq!(vis, "Calling helper:  Done.");
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0],
            r#"{"name":"run","arguments":{"cmd":"ls -la","timeout":30,"dry_run":true}}"#
        );
        assert_eq!(
            calls[1],
            r#"{"name":"a.b","arguments":{"count":2.5,"items":[1,2]}}"#
        );

        // Verify byte-by-byte streaming invariance!
        let mut byte_seq: Vec<(u32, &[u8])> = Vec::new();
        for &(id, bytes) in &seq {
            if id == NORMAL_TOK {
                for i in 0..bytes.len() {
                    byte_seq.push((NORMAL_TOK, &bytes[i..i + 1]));
                }
            } else {
                byte_seq.push((id, b""));
            }
        }
        let (vis_b, rea_b, calls_b) = run_stream_with_tools(&byte_seq, &tools, None);
        assert_eq!(vis_b, vis);
        assert_eq!(rea_b, rea);
        assert_eq!(calls_b, calls);
    }

    #[test]
    fn red_green_1310_code_fence_undeclared_tool_and_tool_choice_none_guards() {
        let tools = sample_tools_1310();
        // 1. ATEM inside fenced code block & inline backticks MUST NOT be extracted, while
        //    ATEM after closing fence IS extracted!
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"Example:\n```xml\n<atem:function_calls><atem:invoke name=\"run\"><atem:parameter name=\"cmd\">echo fake</atem:parameter></atem:invoke></atem:function_calls>\n```\nInline `<atem:function_calls><atem:invoke name=\"run\"></atem:invoke></atem:function_calls>` ok.\n",
            ),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"undeclared_fn\"></atem:invoke></atem:function_calls>\n",
            ),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"run\"><atem:parameter name=\"cmd\">echo real</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (MG_TOK_EOT, b""),
        ];
        let (vis, _rea, calls) = run_stream_with_tools(&seq, &tools, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0],
            r#"{"name":"run","arguments":{"cmd":"echo real"}}"#
        );
        assert!(
            vis.contains("echo fake"),
            "fenced ATEM example must remain visible"
        );
        assert!(
            vis.contains("Inline `<atem:function_calls>"),
            "inline backtick ATEM must remain visible"
        );
        assert!(
            vis.contains("undeclared_fn"),
            "undeclared tool ATEM must remain visible"
        );
        assert!(
            !vis.contains("echo real"),
            "extracted real ATEM must be stripped"
        );

        // Byte-by-byte streaming invariance for code fences too!
        let mut byte_seq: Vec<(u32, &[u8])> = Vec::new();
        for &(id, bytes) in &seq {
            if id == NORMAL_TOK {
                for i in 0..bytes.len() {
                    byte_seq.push((NORMAL_TOK, &bytes[i..i + 1]));
                }
            } else {
                byte_seq.push((id, b""));
            }
        }
        let (vis_b, _, calls_b) = run_stream_with_tools(&byte_seq, &tools, None);
        assert_eq!(vis_b, vis);
        assert_eq!(calls_b, calls);

        // 2. `tool_choice: "none"` disables all ATEM extraction
        let (vis_none, _, calls_none) =
            run_stream_with_tools(&seq, &tools, Some(&ToolChoice::None));
        assert!(calls_none.is_empty());
        assert!(vis_none.contains("echo real"));

        // 3. Asymmetric `a.c` does NOT match `a.b`, and Lean IR double-split checks
        assert!(resolve_declared_tool_name("run.run", &tools, true, false).is_some());
        assert!(resolve_declared_tool_name("a.b.a.b", &tools, true, false).is_some());
        assert!(resolve_declared_tool_name("a.c", &tools, true, false).is_none());
        assert!(resolve_declared_tool_name("run", &tools, true, true).is_none());
        assert_eq!(mg_atem_double_name_split_idx_1310_ir(7), 3);
        assert_eq!(mg_atem_double_name_split_idx_1310_ir(6), 0);
        assert_eq!(FinishReason::ToolCalls.as_openai_str(), "tool_calls");

        // 4. OpenAI JSON request parser extracts `tools` cleanly
        let req_json = r#"{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"run","description":"Run cmd","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}],"tool_choice":"auto"}"#;
        let parsed = leansonic_core::serving::parse_openai_generation_request(
            req_json,
            "muse-glimmer-1.5-30b-nvfp4",
        )
        .expect("parse tools request");
        assert_eq!(parsed.tools.len(), 1);
        assert_eq!(parsed.tools[0].name, "run");
        assert_eq!(parsed.tools[0].description, "Run cmd");
        assert!(parsed.tools[0].parameters_json.contains("\"cmd\""));
    }

    /// Gate 5 Real Red->Green (Issue #1405 / TensorFold#11470 & basalt#4234):
    /// 1. `mg_budget_close_fits_bounds_1405_ir` rejects close_seq injection whenever
    ///    `cur_pos + close_len >= max_ctx`, `emitted + close_len >= max_new`, or
    ///    BasinKV `full_pos + close_len >= gpu_full_cap`, preventing `prefill_slot` Err.
    /// 2. `InklingChannelDecoder` with `tools_active = false` (`tools=[]` or `tool_choice="none"`)
    ///    never extracts `tool_calls`, keeping spontaneous tool JSON in visible text.
    #[test]
    fn red_green_1405_mg_budget_close_bounds_and_inkling2_tools_gate() {
        use leansonic_core::generated_low_ir::mg_budget_close_fits_bounds_1405_ir;
        // Part A: Muse-Glimmer close_seq (5 tokens) boundary matrix
        let close_len = 5u64;
        // Fits comfortably: cur_pos=100, max_ctx=4096, emitted=10, max_new=64, no basin
        assert!(mg_budget_close_fits_bounds_1405_ir(
            100, 4096, 10, 64, close_len, false, 0, 0
        ));
        // Exact boundary fit: cur_pos + 5 == max_ctx - 1, emitted + 5 == max_new - 1
        assert!(mg_budget_close_fits_bounds_1405_ir(
            4090, 4096, 58, 64, close_len, false, 0, 0
        ));
        // Near max_ctx overflow (`cur_pos = max_ctx - 2` -> 4094 + 5 >= 4096) -> MUST reject!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            4094, 4096, 10, 64, close_len, false, 0, 0
        ));
        // Exact max_ctx boundary (`cur_pos + 5 == max_ctx`) -> MUST reject (prefill_slot requires `<`)!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            4091, 4096, 10, 64, close_len, false, 0, 0
        ));
        // Near max_new overflow (`emitted = max_new - 2`) -> MUST reject!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            100, 4096, 62, 64, close_len, false, 0, 0
        ));
        // Exact max_new boundary (`emitted + 5 == max_new`, leaving 0 room for resumed token) -> MUST reject!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            100, 4096, 59, 64, close_len, false, 0, 0
        ));
        // BasinKV gpu_full_cap overflow (`basin_full_pos + 5 >= gpu_full_cap`) -> MUST reject!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            100, 32768, 10, 64, close_len, true, 2045, 2048
        ));
        // BasinKV fits (`basin_full_pos + 5 < gpu_full_cap`) -> MUST allow!
        assert!(mg_budget_close_fits_bounds_1405_ir(
            100, 32768, 10, 64, close_len, true, 2042, 2048
        ));
        // Zero close_len -> fail-closed
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            100, 4096, 10, 64, 0, false, 0, 0
        ));

        // Part B: Inkling-2 `tools_active` gate (basalt#4234)
        use leansonic_core::generated_low_ir::serving_tools_inject_active_1352_ir;
        let payload = br#"{"name":"get_weather","arguments":{"city":"Tokyo"}}"#;

        // 1. tools=[] -> tools_active = false -> NEVER extracts tool_calls; payload stays visible text
        let tools_empty_active = serving_tools_inject_active_1352_ir(false, false);
        assert!(!tools_empty_active);
        let mut dec_no_tools =
            crate::InklingChannelDecoder::new_for_effort_with_tools("low", tools_empty_active);
        dec_no_tools.push_token_with(200_005, |_| b"");
        let ch = dec_no_tools.push_token_with(10, |_| payload.as_slice());
        assert_eq!(ch, crate::ActiveChannel::VisibleText);
        assert!(
            dec_no_tools.tool_calls_json().is_empty(),
            "#1405: tools=[] must never emit tool_calls"
        );
        assert!(
            dec_no_tools.tool_bytes.is_empty(),
            "#1405: tools=[] must not accumulate tool_bytes"
        );
        assert_eq!(
            String::from_utf8_lossy(&dec_no_tools.text_bytes),
            std::str::from_utf8(payload).unwrap()
        );

        // 2. tools=[...] + tool_choice="none" -> tools_active = false -> NEVER extracts tool_calls
        let tools_none_active = serving_tools_inject_active_1352_ir(true, true);
        assert!(!tools_none_active);
        let mut dec_tc_none =
            crate::InklingChannelDecoder::new_for_effort_with_tools("low", tools_none_active);
        dec_tc_none.push_token_with(200_004, |_| b"");
        dec_tc_none.push_token_with(1, |_| b"Hello ");
        dec_tc_none.push_token_with(200_005, |_| b"");
        dec_tc_none.push_token_with(10, |_| payload.as_slice());
        dec_tc_none.push_token_with(200_004, |_| b"");
        dec_tc_none.push_token_with(2, |_| b" world");
        assert!(dec_tc_none.tool_calls_json().is_empty());
        let vis = String::from_utf8_lossy(&dec_tc_none.text_bytes);
        assert!(vis.starts_with("Hello "));
        assert!(vis.contains("get_weather"));
        assert!(
            vis.ends_with(" world"),
            "#1405: subsequent <|content_text|> must remain visible when tools_active=false: {vis}"
        );

        // 3. tools=[...] + tool_choice="auto" -> tools_active = true -> extracts tool_calls cleanly
        let tools_auto_active = serving_tools_inject_active_1352_ir(true, false);
        assert!(tools_auto_active);
        let mut dec_active =
            crate::InklingChannelDecoder::new_for_effort_with_tools("low", tools_auto_active);
        dec_active.push_token_with(200_005, |_| b"");
        let ch_active = dec_active.push_token_with(10, |_| payload.as_slice());
        assert_eq!(ch_active, crate::ActiveChannel::ToolCall);
        assert_eq!(dec_active.tool_calls_json().len(), 1);
        assert!(dec_active.text_bytes.is_empty());

        // Part C (#1443): Muse-Glimmer `tool_choice: "none"` preserves exact system prompt prefix
        // (`auto` == `none`) while `MgChannelDecoder` still strictly blocks extraction!
        assert!(serving_tools_inject_prompt_1443_ir(true));
        assert!(!serving_tools_allow_call_1443_ir(true, true));
        assert!(serving_tools_allow_call_1443_ir(true, false));
    }

    #[test]
    fn red_green_1467_unclosed_atem_eof_and_cross_paired_invoke() {
        let edit_tool = OpenAiToolDef {
            name: "edit".to_string(),
            description: "Edit a file".to_string(),
            parameters_json:
                r#"{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array"}}}"#
                    .to_string(),
        };
        let tools = vec![edit_tool];

        // Case 1: Model omits `</atem:parameter></atem:invoke></atem:function_calls>` before `<|eot|>`.
        let seq_unclosed: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"edit\"><atem:parameter name=\"path\">src/main.rs</atem:parameter><atem:parameter name=\"edits\">[{\"old\":\"a\",\"new\":\"b\"}]",
            ),
            (MG_TOK_EOT, b""),
        ];
        let (vis1, _rea1, calls1) = run_stream_with_tools(&seq_unclosed, &tools, None);
        assert_eq!(
            calls1.len(),
            1,
            "#1467 Case 1: unclosed ATEM at <|eot|> must recover declared tool call (got vis={vis1:?})"
        );
        assert_eq!(
            calls1[0],
            r#"{"name":"edit","arguments":{"path":"src/main.rs","edits":[{"old":"a","new":"b"}]}}"#
        );
        assert!(
            vis1.is_empty(),
            "#1467 Case 1: recovered ATEM must not leak raw XML into visible text: {vis1:?}"
        );

        // Case 2: Two consecutive `<atem:invoke>` where #1 misses `</atem:invoke>` and #2 is closed.
        let seq_cross: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"edit\"><atem:parameter name=\"path\">a.py</atem:parameter><atem:parameter name=\"edits\">[{\"line\":1}]</atem:parameter><atem:invoke name=\"edit\"><atem:parameter name=\"path\">b.py</atem:parameter><atem:parameter name=\"edits\">[{\"line\":2}]</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (MG_TOK_EOT, b""),
        ];
        let (vis2, _rea2, calls2) = run_stream_with_tools(&seq_cross, &tools, None);
        assert_eq!(
            calls2.len(),
            2,
            "#1467 Case 2: missing </atem:invoke> on call #1 must not cross-pair into call #2 (got {calls2:?})"
        );
        assert_eq!(
            calls2[0],
            r#"{"name":"edit","arguments":{"path":"a.py","edits":[{"line":1}]}}"#
        );
        assert_eq!(
            calls2[1],
            r#"{"name":"edit","arguments":{"path":"b.py","edits":[{"line":2}]}}"#
        );
        assert!(vis2.is_empty());

        // Case 3: Byte-by-byte streaming invariance for both Case 1 & Case 2.
        for (label, seq, exp_vis, exp_calls) in [
            ("unclosed_eot", &seq_unclosed, &vis1, &calls1),
            ("cross_paired", &seq_cross, &vis2, &calls2),
        ] {
            let mut byte_seq: Vec<(u32, &[u8])> = Vec::new();
            for &(id, bytes) in seq {
                if id == NORMAL_TOK {
                    for i in 0..bytes.len() {
                        byte_seq.push((NORMAL_TOK, &bytes[i..i + 1]));
                    }
                } else {
                    byte_seq.push((id, b""));
                }
            }
            let (vb, _, cb) = run_stream_with_tools(&byte_seq, &tools, None);
            assert_eq!(
                &vb, exp_vis,
                "#1467 byte streaming visible mismatch on {label}"
            );
            assert_eq!(
                &cb, exp_calls,
                "#1467 byte streaming calls mismatch on {label}"
            );
        }

        // Case 4: Fail-closed invariants preserved: undeclared tool, code fence, tool_choice="none".
        let seq_undeclared: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"unknown_fn\"><atem:parameter name=\"x\">1",
            ),
            (MG_TOK_EOT, b""),
        ];
        let (vu, _, cu) = run_stream_with_tools(&seq_undeclared, &tools, None);
        assert!(cu.is_empty(), "undeclared unclosed ATEM must not extract");
        assert!(
            vu.contains("unknown_fn"),
            "undeclared unclosed ATEM must remain visible"
        );

        let (v_none, _, c_none) =
            run_stream_with_tools(&seq_unclosed, &tools, Some(&ToolChoice::None));
        assert!(c_none.is_empty(), "tool_choice=none must never extract");
        assert!(v_none.contains("src/main.rs"));
    }
}
