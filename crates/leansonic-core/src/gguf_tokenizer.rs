//! Zero-dependency GPT-2 byte-level BPE tokenizer & Dory2.0 chat/tool template formatter (`#1423`).
//!
//! Loaded directly from the embedded `tokenizer.ggml.tokens` (`131,072`) and `tokenizer.ggml.merges`
//! (`269,443`) inside `NVIDIA-Nemotron-Labs-Dory2.0-4B-*.gguf`.

use std::collections::HashMap;

use crate::generated_low_ir::dory2_tok_is_special_id_1465_ir;
use crate::generated_spec::{
    DORY2_TOK_BOS_1465_SSOT, DORY2_TOK_EOS_LEGACY_1465_SSOT, DORY2_TOK_IM_END_1465_SSOT,
    DORY2_TOK_IM_START_1465_SSOT, DORY2_TOK_THINK_1465_SSOT, DORY2_TOK_THINK_END_1465_SSOT,
    DORY2_TOK_TOOL_CALL_1465_SSOT, DORY2_TOK_TOOL_CALL_END_1465_SSOT,
    DORY2_TOK_TOOL_RESP_1465_SSOT, DORY2_TOK_TOOL_RESP_END_1465_SSOT,
};
use crate::serving::{ChatTurnRef, OpenAiToolDef, ToolChoice};

pub const DORY2_TOK_BOS: u32 = DORY2_TOK_BOS_1465_SSOT;
pub const DORY2_TOK_EOS_LEGACY: u32 = DORY2_TOK_EOS_LEGACY_1465_SSOT;
pub const DORY2_TOK_IM_START: u32 = DORY2_TOK_IM_START_1465_SSOT;
pub const DORY2_TOK_IM_END: u32 = DORY2_TOK_IM_END_1465_SSOT;
pub const DORY2_TOK_THINK: u32 = DORY2_TOK_THINK_1465_SSOT;
pub const DORY2_TOK_THINK_END: u32 = DORY2_TOK_THINK_END_1465_SSOT;
pub const DORY2_TOK_TOOL_CALL: u32 = DORY2_TOK_TOOL_CALL_1465_SSOT;
pub const DORY2_TOK_TOOL_CALL_END: u32 = DORY2_TOK_TOOL_CALL_END_1465_SSOT;
pub const DORY2_TOK_TOOL_RESP: u32 = DORY2_TOK_TOOL_RESP_1465_SSOT;
pub const DORY2_TOK_TOOL_RESP_END: u32 = DORY2_TOK_TOOL_RESP_END_1465_SSOT;

pub const DORY2_STOP_TOKENS: [u32; 2] = [DORY2_TOK_IM_END, DORY2_TOK_EOS_LEGACY];

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap_or('\0');
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

#[derive(Clone)]
pub struct Dory2Tokenizer {
    id_to_token: Vec<String>,
    id_to_bytes: Vec<Vec<u8>>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    specials: Vec<(String, u32)>,
    special_mask: Vec<bool>,
    byte_to_char: [char; 256],
}

impl Dory2Tokenizer {
    pub fn from_gguf_vocab(tokens: Vec<String>, merge_lines: Vec<String>) -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut id_to_bytes = Vec::with_capacity(tokens.len());
        let mut specials = Vec::new();
        let mut special_mask = Vec::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let is_special = dory2_tok_is_special_id_1465_ir(id as u64)
                && (tok.starts_with("<|")
                    || tok.starts_with("<think")
                    || tok.starts_with("</think")
                    || tok.starts_with("<tool_")
                    || tok.starts_with("</tool_")
                    || tok == "<s>"
                    || tok == "</s>"
                    || tok == "<unk>"
                    || tok == "<pad>");
            special_mask.push(is_special);
            if is_special {
                specials.push((tok.clone(), id));
                id_to_bytes.push(tok.as_bytes().to_vec());
            } else {
                let mut raw = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = char_to_byte.get(&ch) {
                        raw.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        raw.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                id_to_bytes.push(raw);
            }
        }
        // Longest special token first for greedy matching
        specials.sort_by_key(|b| std::cmp::Reverse(b.0.len()));

        let mut merges = HashMap::with_capacity(merge_lines.len());
        for (rank, line) in merge_lines.into_iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank as u32);
            }
        }

        Self {
            id_to_token: tokens,
            id_to_bytes,
            token_to_id,
            merges,
            specials,
            special_mask,
            byte_to_char,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    #[inline]
    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_mask.get(id as usize).copied().unwrap_or(false)
    }

    pub fn decode_token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            out.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut syms: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        if syms.len() == 1 {
            if let Some(&id) = self.token_to_id.get(&syms[0]) {
                out.push(id);
            }
            return;
        }
        loop {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", syms[best_idx], syms[best_idx + 1]);
            syms[best_idx] = merged;
            syms.remove(best_idx + 1);
            if syms.len() < 2 {
                break;
            }
        }
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            }
        }
    }

    /// Split ordinary text into Pixtral/GPT-2-like pre-tokens (newlines, words with optional
    /// leading space, digits, punctuation) and BPE-encode each piece.
    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\n' || b == b'\r' {
                let start = i;
                while i < bytes.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                    i += 1;
                }
                self.bpe_piece(&text[start..i], out);
                continue;
            }
            if b.is_ascii_digit() {
                // Pixtral pre-tokenizer splits single digits or short digit runs; 1 digit per piece is exact for pixtral
                self.bpe_piece(&text[i..i + 1], out);
                i += 1;
                continue;
            }
            let start = i;
            if b == b' ' && i + 1 < bytes.len() {
                let next = bytes[i + 1];
                if next.is_ascii_alphabetic() || next >= 0x80 {
                    i += 1;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    self.bpe_piece(&text[start..i], out);
                    continue;
                } else if next == b' ' {
                    while i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                    self.bpe_piece(&text[start..i], out);
                    continue;
                } else if !next.is_ascii_digit() && next != b'\n' && next != b'\r' {
                    // space + single punctuation
                    let c = text[i + 1..].chars().next().unwrap();
                    i += 1 + c.len_utf8();
                    self.bpe_piece(&text[start..i], out);
                    continue;
                }
            }
            let c0 = text[i..].chars().next().unwrap();
            if c0.is_alphabetic() {
                while i < bytes.len() {
                    let c = text[i..].chars().next().unwrap();
                    if c.is_alphabetic() {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
            } else {
                i += c0.len_utf8();
            }
            self.bpe_piece(&text[start..i], out);
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let mut pos = 0usize;
        while pos < text.len() {
            let mut matched_sp: Option<(usize, u32)> = None;
            let rem = &text[pos..];
            for (sp, id) in &self.specials {
                if rem.starts_with(sp.as_str()) {
                    matched_sp = Some((sp.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched_sp {
                out.push(id);
                pos += len;
                continue;
            }
            // Scan until next special token start
            let mut next_sp = text.len();
            for (sp, _) in &self.specials {
                if let Some(rel) = rem.find(sp.as_str()) {
                    next_sp = next_sp.min(pos + rel);
                }
            }
            if next_sp == pos {
                let ch = rem.chars().next().unwrap();
                self.encode_ordinary(&rem[..ch.len_utf8()], &mut out);
                pos += ch.len_utf8();
            } else {
                self.encode_ordinary(&text[pos..next_sp], &mut out);
                pos = next_sp;
            }
        }
        out
    }

    /// Format Dory2.0 chat prompt matching the exact embedded Jinja chat template
    /// (system + XML `<tools>` declarations + multi-turn history `<think></think>` truncation +
    /// `<tool_call>` / `<tool_response>` + `enable_thinking`).
    pub fn format_chat_turns(
        &self,
        turns: &[ChatTurnRef<'_>],
        tools: &[OpenAiToolDef],
        tool_choice: Option<&ToolChoice>,
        enable_thinking: bool,
    ) -> String {
        let mut s = String::with_capacity(1024);
        // Issue `#1443`: preserve `<tools>` declarations under `tool_choice: "none"` for prefix reuse.
        let _ = tool_choice;
        let tools_active =
            crate::generated_low_ir::serving_tools_inject_prompt_1443_ir(!tools.is_empty());
        let (sys_msg, rest) = if turns.first().is_some_and(|t| t.role == "system") {
            (turns[0].content, &turns[1..])
        } else {
            ("", turns)
        };
        let last_user_idx = rest
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role == "user")
            .map(|(i, _)| i);

        s.push_str("<|im_start|>system\n");
        s.push_str(sys_msg);
        if tools_active {
            if !sys_msg.is_empty() {
                s.push_str("\n\n");
            }
            s.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for td in tools {
                s.push_str("\n<function>\n<name>");
                s.push_str(&td.name);
                s.push_str("</name>");
                if !td.description.is_empty() {
                    s.push_str("\n<description>");
                    s.push_str(td.description.trim());
                    s.push_str("</description>");
                }
                s.push_str("\n<parameters>");
                if let Ok(crate::config::JsonVal::Object(obj)) =
                    crate::config::parse_json(&td.parameters_json)
                {
                    if let Some((_, crate::config::JsonVal::Object(props))) =
                        obj.iter().find(|(k, _)| k == "properties")
                    {
                        for (pname, pval) in props {
                            s.push_str("\n<parameter>\n<name>");
                            s.push_str(pname);
                            s.push_str("</name>");
                            if let crate::config::JsonVal::Object(pf) = pval {
                                if let Some((_, crate::config::JsonVal::Str(ty))) =
                                    pf.iter().find(|(k, _)| k == "type")
                                {
                                    s.push_str("\n<type>");
                                    s.push_str(ty);
                                    s.push_str("</type>");
                                }
                                if let Some((_, crate::config::JsonVal::Str(desc))) =
                                    pf.iter().find(|(k, _)| k == "description")
                                {
                                    s.push_str("\n<description>");
                                    s.push_str(desc.trim());
                                    s.push_str("</description>");
                                }
                                if let Some((_, ev)) = pf.iter().find(|(k, _)| k == "enum") {
                                    s.push_str("\n<enum>");
                                    s.push_str(&format_json_val(ev));
                                    s.push_str("</enum>");
                                }
                            }
                            s.push_str("\n</parameter>");
                        }
                    }
                    if let Some((_, reqv)) = obj.iter().find(|(k, _)| k == "required") {
                        s.push_str("\n<required>");
                        s.push_str(&format_json_val(reqv));
                        s.push_str("</required>");
                    }
                }
                s.push_str("\n</parameters>\n</function>");
            }
            s.push_str("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        }
        s.push_str("<|im_end|>\n");

        for (i, m) in rest.iter().enumerate() {
            match m.role {
                "assistant" => {
                    s.push_str("<|im_start|>assistant\n");
                    if !m.tool_calls.is_empty() {
                        let content_trim = m.content.trim();
                        if !content_trim.is_empty() {
                            s.push_str(content_trim);
                            s.push('\n');
                        }
                        for tc in m.tool_calls {
                            s.push_str("<tool_call>\n<function=");
                            s.push_str(&tc.name);
                            s.push_str(">\n");
                            if let Ok(crate::config::JsonVal::Object(args)) =
                                crate::config::parse_json(&tc.arguments)
                            {
                                for (ak, av) in args {
                                    s.push_str("<parameter=");
                                    s.push_str(&ak);
                                    s.push_str(">\n");
                                    match av {
                                        crate::config::JsonVal::Str(sv) => s.push_str(&sv),
                                        other => s.push_str(&format_json_val(&other)),
                                    }
                                    s.push_str("\n</parameter>\n");
                                }
                            }
                            s.push_str("</function>\n</tool_call>\n");
                        }
                        s.push_str("<|im_end|>\n");
                    } else {
                        let mut c = m.content.to_string();
                        if last_user_idx.is_some_and(|lu| i < lu) {
                            if let Some(end_pos) = c.rfind("</think>") {
                                if c.contains("<think>") {
                                    c = format!("<think></think>{}", &c[end_pos + 8..]);
                                }
                            }
                        }
                        let ct = c.trim();
                        if !ct.is_empty() {
                            s.push_str(ct);
                        }
                        s.push_str("<|im_end|>\n");
                    }
                }
                "tool" => {
                    let prev_is_tool = i > 0 && rest[i - 1].role == "tool";
                    let next_is_tool = i + 1 < rest.len() && rest[i + 1].role == "tool";
                    if !prev_is_tool {
                        s.push_str("<|im_start|>user\n");
                    }
                    s.push_str("<tool_response>\n");
                    s.push_str(m.content);
                    s.push_str("\n</tool_response>\n");
                    if !next_is_tool {
                        s.push_str("<|im_end|>\n");
                    }
                }
                other => {
                    s.push_str("<|im_start|>");
                    s.push_str(other);
                    s.push('\n');
                    s.push_str(m.content);
                    s.push_str("<|im_end|>\n");
                }
            }
        }
        if enable_thinking {
            s.push_str("<|im_start|>assistant\n<think>\n");
        } else {
            s.push_str("<|im_start|>assistant\n<think></think>");
        }
        s
    }

    pub fn encode_chat_prompt(&self, prompt: &str, enable_thinking: bool) -> Vec<u32> {
        let turn = ChatTurnRef {
            role: "user",
            content: prompt,
            reasoning_content: "",
            tool_calls: &[],
        };
        let formatted = self.format_chat_turns(&[turn], &[], None, enable_thinking);
        self.encode(&formatted)
    }
}

fn format_json_val(v: &crate::config::JsonVal) -> String {
    match v {
        crate::config::JsonVal::Null => "null".to_string(),
        crate::config::JsonVal::Bool(b) => b.to_string(),
        crate::config::JsonVal::Int(n) => format!("{n}"),
        crate::config::JsonVal::Float(n) => {
            if !crate::generated_low_ir::json_float_admissible_1718_ir(n.is_finite(), false) {
                "null".to_string()
            } else if n.fract() == 0.0 && n.abs() < 1e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        crate::config::JsonVal::Str(s) => {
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
        crate::config::JsonVal::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(format_json_val).collect();
            format!("[{}]", parts.join(", "))
        }
        crate::config::JsonVal::Object(entries) => {
            let parts: Vec<String> = entries
                .iter()
                .map(|(k, val)| format!("\"{}\": {}", k, format_json_val(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// Parse Dory2.0 XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
/// blocks out of visible assistant text, returning `(cleaned_visible_text, tool_calls_json)`.
pub fn parse_dory2_xml_tool_calls(visible: &str) -> (String, Vec<String>) {
    parse_dory2_xml_tool_calls_inner(visible, None)
}

/// Variant of `parse_dory2_xml_tool_calls` that rejects any `<function=NAME>` not declared in
/// `tools`, governed by Lean 4 `LowRustIR` `serving_tool_call_name_allowed_1483_ir` (`#1483`).
/// Rejected blocks are preserved fail-closed in `cleaned_visible_text` and omitted from `tool_calls`.
pub fn parse_dory2_xml_tool_calls_for_tools(
    visible: &str,
    tools: &[crate::serving::OpenAiToolDef],
) -> (String, Vec<String>) {
    parse_dory2_xml_tool_calls_inner(visible, Some(tools))
}

fn parse_dory2_xml_tool_calls_inner(
    visible: &str,
    allowed_tools: Option<&[crate::serving::OpenAiToolDef]>,
) -> (String, Vec<String>) {
    let mut calls = Vec::new();
    let mut cleaned = String::with_capacity(visible.len());
    let mut rest = visible;
    while let Some(start) = rest.find("<tool_call>") {
        cleaned.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = crate::serving::find_xml_closer_outside_params_1756(
            after,
            "<parameter=",
            "</parameter>",
            "</tool_call>",
        ) else {
            // Unclosed tag: leave in cleaned text fail-closed
            cleaned.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let block_full = &rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()];
        let body = &after[..end];
        let mut accepted = false;
        if let Some(fn_start) = body.find("<function=") {
            let fn_after = &body[fn_start + "<function=".len()..];
            if let Some(gt) = fn_after.find('>') {
                let fn_name = fn_after[..gt].trim();
                let fn_body_all = &fn_after[gt + 1..];
                let fn_body = crate::serving::find_xml_closer_outside_params_1756(
                    fn_body_all,
                    "<parameter=",
                    "</parameter>",
                    "</function>",
                )
                .map(|e| &fn_body_all[..e])
                .unwrap_or(fn_body_all);
                let mut params: Vec<(String, String)> = Vec::new();
                let mut p_rest = fn_body;
                while let Some(ps) = p_rest.find("<parameter=") {
                    let pa = &p_rest[ps + "<parameter=".len()..];
                    let Some(pgt) = pa.find('>') else {
                        break;
                    };
                    let pname = pa[..pgt].trim().to_string();
                    let pv_after = &pa[pgt + 1..];
                    let Some(pe) = pv_after.find("</parameter>") else {
                        break;
                    };
                    let raw_val = pv_after[..pe].trim();
                    params.push((pname, raw_val.to_string()));
                    p_rest = &pv_after[pe + "</parameter>".len()..];
                }
                let name_allowed = match allowed_tools {
                    Some(tools) => crate::generated_low_ir::serving_tool_call_name_allowed_1483_ir(
                        !tools.is_empty(),
                        crate::serving::is_declared_openai_tool_name(fn_name, tools),
                    ),
                    None => !fn_name.is_empty(),
                };
                if !fn_name.is_empty() && name_allowed {
                    let matched_tool =
                        allowed_tools.and_then(|tools| tools.iter().find(|t| t.name == fn_name));
                    let args_obj = crate::serving::format_openai_tool_call_json_args_with_tool(
                        &params,
                        matched_tool,
                    );
                    let call_json = format!(
                        "{{\"name\":{},\"arguments\":{}}}",
                        format_json_val(&crate::config::JsonVal::Str(fn_name.to_string())),
                        format_json_val(&crate::config::JsonVal::Str(args_obj)),
                    );
                    calls.push(call_json);
                    accepted = true;
                }
            }
        }
        if !accepted && allowed_tools.is_some() {
            cleaned.push_str(block_full);
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    cleaned.push_str(rest);
    (cleaned.trim().to_string(), calls)
}
