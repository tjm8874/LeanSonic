//! Zero-Dependency HuggingFace `tokenizer.json` GPT-2 Byte-Level BPE Tokenizer (`qwen_bpe.rs`)
//! for `Qwen3.8-Flash-Next` / `Qwen4Exp` (`248,044` BPE vocab + `33` special tokens).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io;
use std::path::Path;

use crate::generated_low_ir::{
    bpe_parallel_chunk_count_1757_ir, bpe_parallel_eligible_1757_ir, bpe_piece_cache_slots_1129_ir,
    prefix_cache_clamp_budget_1129_ir, prefix_cache_clamp_max_entries_1129_ir,
    prefix_cache_entry_oversized_1129_ir, prefix_cache_needs_evict_1129_ir,
    qwen4_is_control_token_1129_ir, qwen_untrusted_token_allowed_1129_ir,
};
use crate::generated_spec::{
    BPE_LONG_PIECE_MAX_BYTES_SSOT, BPE_LONG_PIECE_THRESHOLD_BYTES_SSOT,
    BPE_PARALLEL_MIN_BYTES_1757_SSOT, BPE_PIECE_CACHE_LARGE_TEXT_BYTES_SSOT,
    BPE_PIECE_CACHE_MAX_PIECE_BYTES_SSOT, BPE_PIECE_CACHE_MIN_PIECE_BYTES_SSOT,
    BPE_PIECE_CACHE_MIN_TEXT_BYTES_SSOT, BPE_PIECE_CACHE_SLOTS_LARGE_SSOT,
    BPE_PIECE_CACHE_SLOTS_SSOT, DEFAULT_PREFIX_CACHE_MAX_KEY_BYTES_SSOT, QWEN4_CONTROL_TOKEN_IDS,
    QWEN_TOK_ENDOFTEXT_SSOT, QWEN_TOK_IM_END_SSOT, QWEN_TOK_IM_START_SSOT,
    QWEN_TOK_THINK_CLOSE_SSOT, QWEN_TOK_THINK_OPEN_SSOT, QWEN_TOK_TOOL_CALL_CLOSE_SSOT,
    QWEN_TOK_TOOL_CALL_OPEN_SSOT, QWEN_TOK_TOOL_RESP_CLOSE_SSOT, QWEN_TOK_TOOL_RESP_OPEN_SSOT,
};

pub const QWEN_TOK_ENDOFTEXT: u32 = QWEN_TOK_ENDOFTEXT_SSOT;
pub const QWEN_TOK_IM_START: u32 = QWEN_TOK_IM_START_SSOT;
pub const QWEN_TOK_IM_END: u32 = QWEN_TOK_IM_END_SSOT;
pub const QWEN_TOK_TOOL_CALL_OPEN: u32 = QWEN_TOK_TOOL_CALL_OPEN_SSOT;
pub const QWEN_TOK_TOOL_CALL_CLOSE: u32 = QWEN_TOK_TOOL_CALL_CLOSE_SSOT;
pub const QWEN_TOK_TOOL_RESP_OPEN: u32 = QWEN_TOK_TOOL_RESP_OPEN_SSOT;
pub const QWEN_TOK_TOOL_RESP_CLOSE: u32 = QWEN_TOK_TOOL_RESP_CLOSE_SSOT;
pub const QWEN_TOK_THINK_OPEN: u32 = QWEN_TOK_THINK_OPEN_SSOT;
pub const QWEN_TOK_THINK_CLOSE: u32 = QWEN_TOK_THINK_CLOSE_SSOT;

/// Type-level prompt segment mirroring `LeanSonic.Proofs.PromptSegment` (`Issue #497`).
/// Structural control tokens (`Control`) are strictly separated from untrusted text
/// (`UntrustedText`), preventing literal `<|im_end|>`, `<|im_start|>`, `<tool_call>`, or
/// `</think>` substrings inside user/tool/file content from minting control token IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptSegment<'a> {
    Control(u32),
    UntrustedText(&'a str),
}

/// SSOT membership test backed by Lean-generated `QWEN4_CONTROL_TOKEN_IDS` (`248,044..=248,076`)
/// and `qwen4_is_control_token_1129_ir` (`#1129`).
#[inline]
pub fn is_qwen4_control_token(id: u32) -> bool {
    QWEN4_CONTROL_TOKEN_IDS.binary_search(&id).is_ok() || qwen4_is_control_token_1129_ir(id as u64)
}

/// Appends the body segments of a single ChatML turn, safely framing `role: "tool"` with
/// `<tool_response>` and assistant `tool_calls` with `<tool_call>` while routing all user/model
/// strings (including fail-safe recovered `{...` arguments) strictly through `UntrustedText` (`#802`).
fn push_chat_turn_body_segments<'a>(
    segs: &mut Vec<PromptSegment<'a>>,
    role: &str,
    content: &'a str,
    tool_calls: &'a [crate::serving::ChatToolCall],
) {
    if role.trim().eq_ignore_ascii_case("tool") {
        segs.push(PromptSegment::Control(QWEN_TOK_TOOL_RESP_OPEN));
        segs.push(PromptSegment::UntrustedText("\n"));
        segs.push(PromptSegment::UntrustedText(content));
        segs.push(PromptSegment::UntrustedText("\n"));
        segs.push(PromptSegment::Control(QWEN_TOK_TOOL_RESP_CLOSE));
        return;
    }
    if !content.is_empty() || tool_calls.is_empty() {
        segs.push(PromptSegment::UntrustedText(content));
    }
    if !tool_calls.is_empty() {
        if !content.is_empty() {
            segs.push(PromptSegment::UntrustedText("\n"));
        }
        for (idx, tc) in tool_calls.iter().enumerate() {
            if idx > 0 {
                segs.push(PromptSegment::UntrustedText("\n"));
            }
            segs.push(PromptSegment::Control(QWEN_TOK_TOOL_CALL_OPEN));
            segs.push(PromptSegment::UntrustedText("\n<function="));
            segs.push(PromptSegment::UntrustedText(tc.name.as_str()));
            segs.push(PromptSegment::UntrustedText(">\n"));
            for (k, v) in &tc.parsed_params {
                let rendered = tc.resolved_param_text(k, v);
                segs.push(PromptSegment::UntrustedText("<parameter="));
                segs.push(PromptSegment::UntrustedText(k.as_str()));
                segs.push(PromptSegment::UntrustedText(">\n"));
                segs.push(PromptSegment::UntrustedText(rendered));
                segs.push(PromptSegment::UntrustedText("\n</parameter>\n"));
            }
            segs.push(PromptSegment::UntrustedText("</function>\n"));
            segs.push(PromptSegment::Control(QWEN_TOK_TOOL_CALL_CLOSE));
        }
    }
}

/// Shared historical turn segment emitter for `Qwen4-35B-A3B` (`#1032`, aligned with official
/// `encoding_qwen4.py#L427-L443`).
///
/// Every historical `assistant` turn (normal or tool-calling, thinking on or off) carries exactly
/// one tight structural `<think>...</think>` block (`<think></think>` when reasoning is empty),
/// while all user / tool / assistant content and reasoning text remain strictly isolated inside
/// `PromptSegment::UntrustedText` (zero control-token injection).
fn push_qwen4_history_turn_segments<'a>(
    segs: &mut Vec<PromptSegment<'a>>,
    turn: &crate::serving::ChatTurnRef<'a>,
) {
    segs.push(PromptSegment::Control(QWEN_TOK_IM_START));
    segs.push(PromptSegment::UntrustedText(canonical_chat_role(turn.role)));
    if turn.role.trim().eq_ignore_ascii_case("assistant") {
        segs.push(PromptSegment::Control(QWEN_TOK_THINK_OPEN));
        let reasoning_trimmed = turn.reasoning_content.trim();
        if !reasoning_trimmed.is_empty() {
            segs.push(PromptSegment::UntrustedText(reasoning_trimmed));
        }
        segs.push(PromptSegment::Control(QWEN_TOK_THINK_CLOSE));
    }
    push_chat_turn_body_segments(segs, turn.role, turn.content, turn.tool_calls);
    segs.push(PromptSegment::Control(QWEN_TOK_IM_END));
    segs.push(PromptSegment::UntrustedText("\n"));
}

/// Canonicalize effort strings (`"none"`, `"off"`, `"false"`, `"0"`, `"0.0"` -> disabled).
#[inline]
pub fn is_qwen_thinking_disabled_effort(effort: &str) -> bool {
    matches!(
        effort.trim().to_ascii_lowercase().as_str(),
        "none" | "off" | "false" | "0" | "0.0"
    )
}

/// Encode a typed slice of `PromptSegment`s while enforcing `!is_control(id)` at the
/// `UntrustedText` boundary (`LeanSonic.Proofs.render_controls_strictly_structural`).
pub fn encode_prompt_segments<'a, F, C>(
    segments: &[PromptSegment<'a>],
    mut encode_plain_into: F,
    is_control: C,
) -> Vec<u32>
where
    F: FnMut(&'a str, &mut Vec<u32>),
    C: Fn(u32) -> bool,
{
    let mut out = Vec::with_capacity(segments.len() * 8);
    for seg in segments {
        match *seg {
            PromptSegment::Control(id) => out.push(id),
            PromptSegment::UntrustedText(s) => {
                let start = out.len();
                encode_plain_into(s, &mut out);
                for &tid in &out[start..] {
                    assert!(
                        qwen_untrusted_token_allowed_1129_ir(tid as u64) && !is_control(tid),
                        "PromptSegment::UntrustedText emitted control token ID {tid}"
                    );
                }
            }
        }
    }
    out
}

#[inline]
fn canonical_chat_role(role: &str) -> &'static str {
    match role.trim().to_ascii_lowercase().as_str() {
        "system" => "system\n",
        "assistant" | "model" => "assistant\n",
        "tool" => "user\n",
        _ => "user\n",
    }
}

/// Minimum piece byte length to engage the `O(L log L)` doubly-linked-list + min-heap
/// round-batched neighbor-update BPE path (`#783`). Aligns with the `<= 64`-byte zero-allocation
/// stack-buffer boundary (`> 64` bytes, empirically optimal across `64/128/256/512` B real-vocab
/// sweep on Qwen4: accelerates both unsegmented CJK/English `+80–95%` and punctuated Japanese `+51%`).
pub const BPE_LONG_PIECE_THRESHOLD_BYTES: usize = BPE_LONG_PIECE_THRESHOLD_BYTES_SSOT;

/// Reusable scratch buffers for [`QwenBpeTokenizer::encode_piece_neighbor_heap`] (`#783`).
/// Allocated lazily only when an input contains a piece `>= BPE_LONG_PIECE_THRESHOLD_BYTES`,
/// keeping short-piece encoding strictly zero-allocation.
#[derive(Default)]
struct BpeLongScratch {
    syms: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    heap: BinaryHeap<Reverse<u64>>,
    dirty: Vec<u32>,
}

/// Upper bound on single-piece byte length for the heap neighbor-update scratch buffers (`#783`).
/// Caps per-call working memory (`~12 B/byte` lists + heap) so concurrent `C=4` requests stay
/// strictly bounded; pieces exceeding this cap fall back cleanly to the `Vec<u32>` scan path.
pub const BPE_LONG_PIECE_MAX_BYTES: usize = BPE_LONG_PIECE_MAX_BYTES_SSOT;

/// Minimum ordinary-text byte length to enable the per-call direct-mapped BPE piece cache (`#792`).
/// Below `4 KiB`, encoding bypasses the cache completely (`0 B` allocation, `0%` short-prompt overhead).
pub const BPE_PIECE_CACHE_MIN_TEXT_BYTES: usize = BPE_PIECE_CACHE_MIN_TEXT_BYTES_SSOT;

/// Inclusive piece byte-length window `[4, 128]` eligible for per-call piece output-slice reuse (`#792`).
pub const BPE_PIECE_CACHE_MIN_PIECE_BYTES: usize = BPE_PIECE_CACHE_MIN_PIECE_BYTES_SSOT;
pub const BPE_PIECE_CACHE_MAX_PIECE_BYTES: usize = BPE_PIECE_CACHE_MAX_PIECE_BYTES_SSOT;

/// Direct-mapped slot count (power of 2) for the per-call BPE piece cache (`#792`).
/// Each slot is `24 B` (`&[u8]` + `u32` start + `u32` end): `1,024` slots = `24 KiB` (for
/// `4..32 KiB` texts) and `4,096` slots = `96 KiB <= 128 KiB` (for `>= 32 KiB` texts, strictly
/// per-call, zero shared locks, discarded on return).
pub const BPE_PIECE_CACHE_SLOTS: usize = BPE_PIECE_CACHE_SLOTS_SSOT;
pub const BPE_PIECE_CACHE_SLOTS_LARGE: usize = BPE_PIECE_CACHE_SLOTS_LARGE_SSOT;
pub const BPE_PIECE_CACHE_LARGE_TEXT_BYTES: usize = BPE_PIECE_CACHE_LARGE_TEXT_BYTES_SSOT;

#[inline]
fn choose_bpe_piece_cache_slots(text_bytes: usize) -> usize {
    bpe_piece_cache_slots_1129_ir(text_bytes as u64) as usize
}

#[derive(Clone, Copy)]
struct PieceCacheSlot<'a> {
    /// Borrowed slice into the immutable input text. Empty slice (`len == 0`) marks a vacant slot,
    /// cleanly distinguishing vacant slots from cached pieces that emit `0` tokens (`out_start == out_end`).
    piece: &'a [u8],
    out_start: u32,
    out_end: u32,
}

impl<'a> Default for PieceCacheSlot<'a> {
    #[inline]
    fn default() -> Self {
        Self {
            piece: &[],
            out_start: 0,
            out_end: 0,
        }
    }
}

/// Per-call direct-mapped piece-to-output-slice cache (`#792`).
///
/// Stores borrowed input piece slices and integer `[out_start, out_end)` index ranges into the
/// append-only `out: Vec<u32>` buffer (reallocation-safe via `Vec::extend_from_within`).
/// Automatically disables itself after 256 misses with `< 4` hits so adversarial 0%-hit
/// unique-identifier corpora incur `< 0.5%` overhead.
struct BpePieceCache<'a> {
    slots: Vec<PieceCacheSlot<'a>>,
    mask: usize,
    hits: u64,
    misses: u64,
    disabled: bool,
}

impl<'a> BpePieceCache<'a> {
    #[inline]
    fn new(num_slots: usize) -> Self {
        debug_assert!(num_slots.is_power_of_two());
        Self {
            slots: vec![PieceCacheSlot::default(); num_slots],
            mask: num_slots - 1,
            hits: 0,
            misses: 0,
            disabled: false,
        }
    }

    #[inline]
    fn hash_slot(&self, piece: &[u8]) -> usize {
        // Fast 8-byte word hash (deterministic, zero external deps, Lean 4 SSOT `#1424`).
        const K: u64 = crate::generated_spec::BPE_PIECE_HASH_K_1424_SSOT;
        let mut h = (piece.len() as u64).wrapping_mul(K);
        let mut chunks = piece.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h = (h ^ w).wrapping_mul(K);
            h ^= h >> 31;
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= (b as u64) << (i * 8);
            }
            h = (h ^ tail).wrapping_mul(K);
            h ^= h >> 31;
        }
        (h as usize) & self.mask
    }

    #[inline]
    fn try_copy_cached(&mut self, piece: &[u8], out: &mut Vec<u32>) -> Option<usize> {
        if self.disabled {
            return None;
        }
        let idx = self.hash_slot(piece);
        let slot = self.slots[idx];
        if !slot.piece.is_empty() && slot.piece == piece {
            let start = slot.out_start as usize;
            let end = slot.out_end as usize;
            if crate::generated_low_ir::bpe_piece_cache_span_valid_1424_ir(
                start as u64,
                end as u64,
                out.len() as u64,
            ) {
                out.extend_from_within(start..end);
                self.hits += 1;
                return None;
            }
        }
        self.misses += 1;
        if crate::generated_low_ir::bpe_piece_cache_should_disable_1424_ir(self.misses, self.hits) {
            self.disabled = true;
        }
        Some(idx)
    }

    #[inline]
    fn record(&mut self, idx: usize, piece: &'a [u8], start: usize, end: usize) {
        if self.disabled {
            return;
        }
        if start <= end {
            if let (Ok(s32), Ok(e32)) = (u32::try_from(start), u32::try_from(end)) {
                self.slots[idx] = PieceCacheSlot {
                    piece,
                    out_start: s32,
                    out_end: e32,
                };
            }
        }
    }
}

pub struct QwenBpeTokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    /// Internal symbol ID for each raw byte `0..=255` (`#760`: zero `String` allocations in `encode_piece`).
    byte_sym_ids: [u32; 256],
    /// Maps internal symbol ID -> final vocabulary token ID (`None` for intermediate-only / absent symbols).
    internal_to_vocab: Vec<Option<u32>>,
    /// Maps packed `(left_sym_id << 32) | right_sym_id` -> `(rank, merged_sym_id)`.
    merges: HashMap<u64, (u32, u32)>,
    /// Direct `65,536`-entry lookup table `(rank, merged_sym_id)` for single-byte internal symbol
    /// pairs `(a < 256, b < 256)` (`512 KiB` contiguous heap buffer, `u32::MAX` sentinel for
    /// absent pairs; fail-closed `None` if `byte_sym_ids[b] != b as u32` for any byte `b`, `#799`).
    byte_pair_merges: Option<Box<[(u32, u32); 65_536]>>,
    /// True iff all active merge pairs have strictly unique ranks and non-self-looping outputs
    /// (`#783`: fails closed back to full scan if rank uniqueness cannot be guaranteed).
    long_piece_heap_safe: bool,
    llama3_pretokenize: bool,
    added_special: Vec<(String, u32)>,
}

impl QwenBpeTokenizer {
    pub fn load_from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_tokenizer_json(&raw)
    }

    pub fn from_tokenizer_json(raw: &str) -> io::Result<Self> {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let b = raw.as_bytes();
        let mut i = skip_ws(b, 0);
        if b.get(i) != Some(&b'{') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "tokenizer.json must start with '{'",
            ));
        }
        i += 1;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut raw_merges: Vec<(String, String, u32)> = Vec::new();
        let mut added_special: Vec<(String, u32)> = Vec::new();
        let mut max_id = 0u32;

        loop {
            i = skip_ws(b, i);
            if b.get(i) == Some(&b'}') {
                break;
            }
            let (key, ni) = parse_json_str(b, i)?;
            i = expect_colon(b, ni)?;
            match key.as_str() {
                "added_tokens" => {
                    if b.get(i) != Some(&b'[') {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "added_tokens must be '['",
                        ));
                    }
                    i += 1;
                    loop {
                        i = skip_ws(b, i);
                        if b.get(i) == Some(&b']') {
                            i += 1;
                            break;
                        }
                        if b.get(i) != Some(&b'{') {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "added_token entry must be '{'",
                            ));
                        }
                        i += 1;
                        let mut tid = 0u32;
                        let mut content = String::new();
                        loop {
                            i = skip_ws(b, i);
                            if b.get(i) == Some(&b'}') {
                                i += 1;
                                break;
                            }
                            let (fk, fni) = parse_json_str(b, i)?;
                            i = expect_colon(b, fni)?;
                            match fk.as_str() {
                                "id" => {
                                    let (v, ni2) = parse_u32(b, i)?;
                                    tid = v;
                                    i = ni2;
                                }
                                "content" => {
                                    let (s, ni2) = parse_json_str(b, i)?;
                                    content = s;
                                    i = ni2;
                                }
                                _ => {
                                    i = skip_json_val(b, i)?;
                                }
                            }
                            i = consume_comma(b, i);
                        }
                        if !content.is_empty() {
                            if tid > max_id {
                                max_id = tid;
                            }
                            added_special.push((content, tid));
                        }
                        i = consume_comma(b, i);
                    }
                }
                "model" => {
                    if b.get(i) != Some(&b'{') {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "model must be '{'",
                        ));
                    }
                    i += 1;
                    loop {
                        i = skip_ws(b, i);
                        if b.get(i) == Some(&b'}') {
                            i += 1;
                            break;
                        }
                        let (mk, mni) = parse_json_str(b, i)?;
                        i = expect_colon(b, mni)?;
                        match mk.as_str() {
                            "vocab" => {
                                if b.get(i) != Some(&b'{') {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "vocab must be '{'",
                                    ));
                                }
                                i += 1;
                                loop {
                                    i = skip_ws(b, i);
                                    if b.get(i) == Some(&b'}') {
                                        i += 1;
                                        break;
                                    }
                                    let (tok_s, ni2) = parse_json_str(b, i)?;
                                    i = expect_colon(b, ni2)?;
                                    let (tid, ni3) = parse_u32(b, i)?;
                                    if tid > max_id {
                                        max_id = tid;
                                    }
                                    vocab.insert(tok_s, tid);
                                    i = consume_comma(b, ni3);
                                }
                            }
                            "merges" => {
                                if b.get(i) != Some(&b'[') {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "merges must be '['",
                                    ));
                                }
                                i += 1;
                                let mut rank = 0u32;
                                loop {
                                    i = skip_ws(b, i);
                                    if b.get(i) == Some(&b']') {
                                        i += 1;
                                        break;
                                    }
                                    if b.get(i) == Some(&b'[') {
                                        i += 1;
                                        let (p0, ni2) = parse_json_str(b, i)?;
                                        i = consume_comma(b, ni2);
                                        let (p1, ni3) = parse_json_str(b, i)?;
                                        i = skip_ws(b, ni3);
                                        if b.get(i) != Some(&b']') {
                                            return Err(io::Error::new(
                                                io::ErrorKind::InvalidData,
                                                "expected ']' in merge pair",
                                            ));
                                        }
                                        i += 1;
                                        raw_merges.push((p0, p1, rank));
                                    } else {
                                        let (pair_s, ni2) = parse_json_str(b, i)?;
                                        i = ni2;
                                        if let Some((p0, p1)) = pair_s.split_once(' ') {
                                            raw_merges.push((p0.to_string(), p1.to_string(), rank));
                                        }
                                    }
                                    rank += 1;
                                    i = consume_comma(b, i);
                                }
                            }
                            _ => {
                                i = skip_json_val(b, i)?;
                            }
                        }
                        i = consume_comma(b, i);
                    }
                }
                _ => {
                    i = skip_json_val(b, i)?;
                }
            }
            i = consume_comma(b, i);
        }

        // Sort special tokens longest-first for greedy exact matching
        added_special.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut id_to_bytes = vec![Vec::new(); (max_id as usize) + 1];
        for (tok_s, &tid) in &vocab {
            let mut decoded = Vec::with_capacity(tok_s.len());
            for ch in tok_s.chars() {
                if let Some(&byte_val) = char_to_byte.get(&ch) {
                    decoded.push(byte_val);
                } else {
                    let mut u8_buf = [0u8; 4];
                    decoded.extend_from_slice(ch.encode_utf8(&mut u8_buf).as_bytes());
                }
            }
            id_to_bytes[tid as usize] = decoded;
        }
        for (sp_str, tid) in &added_special {
            id_to_bytes[*tid as usize] = sp_str.as_bytes().to_vec();
        }

        // Issue `#760`: Intern all byte symbols and merge endpoints/results into dense internal `u32` IDs
        // at load time so `encode_piece` executes 0 `String` allocations and 0 duplicate string tables
        // remain resident in host RAM.
        let mut sym_to_id: HashMap<String, u32> =
            HashMap::with_capacity(vocab.len().saturating_add(256));
        let mut internal_to_vocab: Vec<Option<u32>> =
            Vec::with_capacity(vocab.len().saturating_add(256));
        let mut intern = |sym: String| -> u32 {
            if let Some(&id) = sym_to_id.get(&sym) {
                return id;
            }
            let id = internal_to_vocab.len() as u32;
            let vid = vocab.get(&sym).copied();
            internal_to_vocab.push(vid);
            sym_to_id.insert(sym, id);
            id
        };

        let mut byte_sym_ids = [0u32; 256];
        for (b_val, slot) in byte_sym_ids.iter_mut().enumerate() {
            *slot = intern(byte_to_char[b_val].to_string());
        }

        let mut merges: HashMap<u64, (u32, u32)> = HashMap::with_capacity(raw_merges.len());
        let mut merged_buf = String::new();
        let mut non_empty_non_looping = true;
        for (p0, p1, rank) in raw_merges {
            if p0.is_empty() || p1.is_empty() {
                non_empty_non_looping = false;
            }
            merged_buf.clear();
            merged_buf.push_str(&p0);
            merged_buf.push_str(&p1);
            let a = intern(p0);
            let b = intern(p1);
            let ab = intern(merged_buf.clone());
            if ab == a || ab == b {
                non_empty_non_looping = false;
            }
            let key = ((a as u64) << 32) | (b as u64);
            merges.insert(key, (rank, ab));
        }

        let byte_pair_merges = Self::build_byte_pair_merges(&byte_sym_ids, &merges);

        let mut long_piece_heap_safe = non_empty_non_looping;
        if long_piece_heap_safe {
            let mut seen_ranks: HashSet<u32> = HashSet::with_capacity(merges.len());
            for &(rank, _) in merges.values() {
                if !seen_ranks.insert(rank) {
                    long_piece_heap_safe = false;
                    break;
                }
            }
        }

        // Auto-detect Llama-3 / Muse-Glimmer `\p{N}{1,3}` pre-tokenizer regex so Qwen3.8/Qwen4
        // remain 100% untouched (`0-ULP`) while `\p{N}{1,3}` tokenizers match HF exactly (#1241).
        let llama3_pretokenize = raw.contains(r"\p{N}{1,3}");
        Ok(Self {
            id_to_bytes,
            byte_sym_ids,
            internal_to_vocab,
            merges,
            byte_pair_merges,
            long_piece_heap_safe,
            llama3_pretokenize,
            added_special,
        })
    }

    fn build_byte_pair_merges(
        byte_sym_ids: &[u32; 256],
        merges: &HashMap<u64, (u32, u32)>,
    ) -> Option<Box<[(u32, u32); 65_536]>> {
        let byte_ids_identity = byte_sym_ids
            .iter()
            .enumerate()
            .all(|(b, &sid)| sid == b as u32);
        if !byte_ids_identity {
            return None;
        }
        let mut tbl: Box<[(u32, u32); 65_536]> = vec![(u32::MAX, 0u32); 65_536]
            .into_boxed_slice()
            .try_into()
            .expect("65536-entry byte_pair_merges table");
        for (&key, &(rank, merged_id)) in merges {
            let a = (key >> 32) as u32;
            let b = key as u32;
            if a < 256 && b < 256 {
                tbl[((a as usize) << 8) | (b as usize)] = (rank, merged_id);
            }
        }
        Some(tbl)
    }

    #[cfg(test)]
    fn rebuild_byte_pair_merges(&mut self) {
        self.byte_pair_merges = Self::build_byte_pair_merges(&self.byte_sym_ids, &self.merges);
    }

    pub fn decode_token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

impl crate::sticky_slot::TokenByteDecoder for QwenBpeTokenizer {
    #[inline]
    fn token_bytes(&self, id: u32) -> &[u8] {
        self.decode_token_bytes(id)
    }

    #[inline]
    fn is_special_token(&self, id: u32) -> bool {
        QwenBpeTokenizer::is_special_token(self, id) || is_qwen4_control_token(id)
    }
}

impl QwenBpeTokenizer {
    pub fn is_special_token(&self, id: u32) -> bool {
        is_qwen4_control_token(id)
    }

    /// Plain BPE encoding (`added_special` dictionary disabled, `Issue #497`).
    /// Guaranteed never to emit any ID in `QWEN4_CONTROL_TOKEN_IDS`.
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_ordinary(text, &mut out);
        for &tid in &out {
            assert!(
                !is_qwen4_control_token(tid),
                "QwenBpeTokenizer::encode_plain emitted control token {tid}"
            );
        }
        out
    }

    /// Encode typed `PromptSegment`s with structural control-token isolation (`Issue #497`).
    /// When total ordinary text across segments is `>= BPE_PIECE_CACHE_MIN_TEXT_BYTES`, shares
    /// one per-call direct-mapped piece cache across all `UntrustedText` segments (`#792`).
    pub fn encode_segments<'a>(&self, segments: &[PromptSegment<'a>]) -> Vec<u32> {
        let total_text_bytes: usize = segments
            .iter()
            .map(|seg| match seg {
                PromptSegment::UntrustedText(s) => s.len(),
                PromptSegment::Control(_) => 0,
            })
            .sum();
        let mut scratch = BpeLongScratch::default();
        let mut cache = if total_text_bytes >= BPE_PIECE_CACHE_MIN_TEXT_BYTES {
            Some(BpePieceCache::new(choose_bpe_piece_cache_slots(
                total_text_bytes,
            )))
        } else {
            None
        };
        encode_prompt_segments(
            segments,
            |s, out| {
                if !self.try_encode_ordinary_parallel_1757(s, out) {
                    self.encode_ordinary_with_state(s, out, &mut scratch, cache.as_mut());
                }
            },
            is_qwen4_control_token,
        )
    }

    /// Trusted raw string encoder (honors `added_special` for offline KLD / raw template tests).
    /// Do NOT call on concatenated untrusted user/tool strings; use `encode_segments` or `encode_plain`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        while cursor < text.len() {
            // Find earliest matching special token at or after `cursor`
            let mut best_match: Option<(usize, usize, u32)> = None;
            for (sp_str, sp_id) in &self.added_special {
                if let Some(rel) = text[cursor..].find(sp_str.as_str()) {
                    let pos = cursor + rel;
                    match best_match {
                        None => best_match = Some((pos, sp_str.len(), *sp_id)),
                        Some((b_pos, b_len, _)) => {
                            if pos < b_pos || (pos == b_pos && sp_str.len() > b_len) {
                                best_match = Some((pos, sp_str.len(), *sp_id));
                            }
                        }
                    }
                }
            }

            if let Some((pos, sp_len, sp_id)) = best_match {
                if pos > cursor {
                    self.encode_ordinary(&text[cursor..pos], &mut out);
                }
                out.push(sp_id);
                cursor = pos + sp_len;
            } else {
                self.encode_ordinary(&text[cursor..], &mut out);
                break;
            }
        }
        out
    }

    /// Formats a user message using `Qwen3.8-Flash-Next`'s official ChatML + `<think>` template
    /// via `PromptSegment` so untrusted `user_prompt` cannot inject control tokens (`Issue #497`).
    pub fn encode_chat_prompt(&self, user_prompt: &str, effort: &str) -> Vec<u32> {
        self.encode_qwen38_chat_turns(&[("user", user_prompt)], effort)
    }

    /// Multi-turn `Qwen3.8-Flash-Next` ChatML encoder via `PromptSegment` (`Issue #497`).
    pub fn encode_qwen38_chat_turns(&self, turns: &[(&str, &str)], effort: &str) -> Vec<u32> {
        self.encode_qwen38_chat_turns_with_role_spans(turns, effort)
            .0
    }

    /// Multi-turn `Qwen3.8-Flash-Next` ChatML encoder returning exact token-level
    /// [`crate::basin_kv::RoleSpan`]s for `AuthorityKV` (`#697`, `arXiv:2612.14376`),
    /// supporting structured OpenAI `tool_calls` (`#802`) strictly via `PromptSegment`.
    pub fn encode_qwen38_chat_turns_structured_with_role_spans(
        &self,
        turns: &[crate::serving::ChatTurnRef<'_>],
        effort: &str,
    ) -> (Vec<u32>, Vec<crate::basin_kv::RoleSpan>) {
        use crate::basin_kv::{AuthorityTier, RoleSpan};
        let off = is_qwen_thinking_disabled_effort(effort);
        let mut out = Vec::new();
        let mut spans = Vec::with_capacity(turns.len() + 1);
        for turn in turns {
            let turn_start = out.len();
            let mut segs = Vec::with_capacity(8 + turn.tool_calls.len() * 12);
            segs.push(PromptSegment::Control(QWEN_TOK_IM_START));
            segs.push(PromptSegment::UntrustedText(canonical_chat_role(turn.role)));
            push_chat_turn_body_segments(&mut segs, turn.role, turn.content, turn.tool_calls);
            segs.push(PromptSegment::Control(QWEN_TOK_IM_END));
            segs.push(PromptSegment::UntrustedText("\n"));
            out.extend(self.encode_segments(&segs));
            spans.push(RoleSpan {
                start: turn_start,
                end: out.len(),
                tier: AuthorityTier::from_role(turn.role),
            });
        }
        let gen_start = out.len();
        let mut tail_segs = Vec::with_capacity(6);
        tail_segs.push(PromptSegment::Control(QWEN_TOK_IM_START));
        tail_segs.push(PromptSegment::UntrustedText("assistant\n"));
        tail_segs.push(PromptSegment::Control(QWEN_TOK_THINK_OPEN));
        if off {
            tail_segs.push(PromptSegment::UntrustedText("\n\n"));
            tail_segs.push(PromptSegment::Control(QWEN_TOK_THINK_CLOSE));
            tail_segs.push(PromptSegment::UntrustedText("\n\n"));
        } else {
            tail_segs.push(PromptSegment::UntrustedText("\n"));
        }
        out.extend(self.encode_segments(&tail_segs));
        spans.push(RoleSpan {
            start: gen_start,
            end: out.len(),
            tier: AuthorityTier::Normal,
        });
        (out, spans)
    }

    /// Multi-turn `Qwen3.8-Flash-Next` ChatML encoder returning exact token-level
    /// [`crate::basin_kv::RoleSpan`]s for `AuthorityKV` (`#697`, `arXiv:2612.14376`).
    pub fn encode_qwen38_chat_turns_with_role_spans(
        &self,
        turns: &[(&str, &str)],
        effort: &str,
    ) -> (Vec<u32>, Vec<crate::basin_kv::RoleSpan>) {
        let structured: Vec<crate::serving::ChatTurnRef<'_>> = turns
            .iter()
            .map(|&(role, content)| crate::serving::ChatTurnRef {
                role,
                content,
                tool_calls: &[],
                reasoning_content: "",
            })
            .collect();
        self.encode_qwen38_chat_turns_structured_with_role_spans(&structured, effort)
    }

    /// Formats a user message using `Qwen4-35B-A3B`'s official `Qwen4ChatEncoder` (`encoding_qwen4.py`)
    /// protocol via `PromptSegment` (`Issue #497`): prepends `Reasoning effort is set to {off|low|high|xhigh}.`
    /// system turn and pre-fills `<think></think>` when `effort` is `"none"`/`"off"`, or `<think>`
    /// when thinking is enabled, while encoding `user_prompt` strictly through `encode_plain`.
    pub fn encode_qwen4_chat_prompt(&self, user_prompt: &str, effort: &str) -> Vec<u32> {
        self.encode_qwen4_chat_turns(&[("user", user_prompt)], effort)
    }

    /// Multi-turn `Qwen4-35B-A3B` ChatML encoder supporting structured OpenAI `tool_calls` (`#802`).
    ///
    /// Renders `<tool_call>` / `</tool_call>` via `PromptSegment::Control(QWEN_TOK_TOOL_CALL_OPEN/CLOSE)`
    /// while isolating all function names, parameter keys/values, and fail-safe recovered `{...`
    /// arguments strictly inside `PromptSegment::UntrustedText` (zero control-token injection).
    pub fn encode_qwen4_chat_turns_structured(
        &self,
        turns: &[crate::serving::ChatTurnRef<'_>],
        effort: &str,
    ) -> Vec<u32> {
        let eff = if is_qwen_thinking_disabled_effort(effort) {
            "off"
        } else {
            match effort.trim().to_ascii_lowercase().as_str() {
                "low" => "low",
                "xhigh" => "xhigh",
                _ => "high",
            }
        };
        let sys_line = match turns
            .first()
            .filter(|t| t.role.trim().eq_ignore_ascii_case("system"))
        {
            Some(t) if !t.content.is_empty() => {
                format!("system\n{}\n\nReasoning effort is set to {eff}.", t.content)
            }
            _ => format!("system\nReasoning effort is set to {eff}."),
        };
        let skip_first_sys = turns
            .first()
            .is_some_and(|t| t.role.trim().eq_ignore_ascii_case("system"));

        let mut segs = Vec::with_capacity(turns.len() * 8 + 10);
        segs.push(PromptSegment::Control(QWEN_TOK_IM_START));
        segs.push(PromptSegment::UntrustedText(&sys_line));
        segs.push(PromptSegment::Control(QWEN_TOK_IM_END));
        segs.push(PromptSegment::UntrustedText("\n"));

        for turn in turns.iter().skip(usize::from(skip_first_sys)) {
            push_qwen4_history_turn_segments(&mut segs, turn);
        }

        segs.push(PromptSegment::Control(QWEN_TOK_IM_START));
        segs.push(PromptSegment::UntrustedText("assistant\n"));
        segs.push(PromptSegment::Control(QWEN_TOK_THINK_OPEN));
        if eff == "off" {
            segs.push(PromptSegment::Control(QWEN_TOK_THINK_CLOSE));
        }
        self.encode_segments(&segs)
    }

    /// Cached multi-turn `Qwen4-35B-A3B` ChatML encoder supporting structured `tool_calls` (`#628`, `#802`, `#825`).
    ///
    /// Caches committed turns up to `<|im_end|>\n` under an exact structural key
    /// `(normalized_effort, Vec<(role, content, Vec<ChatToolCall>)>)` bounded by `max_entries`,
    /// `max_cached_tokens`, and `max_key_bytes` (`16 MiB` default), then re-encodes only the
    /// unmatched suffix plus the fresh generation tail (`<|im_start|>assistant\n<think>[</think>]`).
    /// Mathematically guaranteed to emit `100%` bit-identical token IDs to
    /// `encode_qwen4_chat_turns_structured(turns, effort)`.
    pub fn encode_qwen4_chat_turns_structured_cached(
        &self,
        cache: &mut PrefixTokenCache,
        turns: &[crate::serving::ChatTurnRef<'_>],
        effort: &str,
    ) -> Vec<u32> {
        let eff = if is_qwen_thinking_disabled_effort(effort) {
            "off"
        } else {
            match effort.trim().to_ascii_lowercase().as_str() {
                "low" => "low",
                "xhigh" => "xhigh",
                _ => "high",
            }
        };
        let skip_first_sys = turns
            .first()
            .is_some_and(|t| t.role.trim().eq_ignore_ascii_case("system"));

        let (matched_turns, mut out) = cache.lookup_longest_prefix_structured(eff, turns);
        if matched_turns == 0 {
            let sys_line = match turns
                .first()
                .filter(|t| t.role.trim().eq_ignore_ascii_case("system"))
            {
                Some(t) if !t.content.is_empty() => {
                    format!("system\n{}\n\nReasoning effort is set to {eff}.", t.content)
                }
                _ => format!("system\nReasoning effort is set to {eff}."),
            };
            let sys_segs = [
                PromptSegment::Control(QWEN_TOK_IM_START),
                PromptSegment::UntrustedText(&sys_line),
                PromptSegment::Control(QWEN_TOK_IM_END),
                PromptSegment::UntrustedText("\n"),
            ];
            out.extend_from_slice(&self.encode_segments(&sys_segs));
        }

        let start_idx = if matched_turns == 0 {
            usize::from(skip_first_sys)
        } else {
            matched_turns
        };
        if start_idx < turns.len() {
            let mut segs = Vec::with_capacity((turns.len() - start_idx) * 10);
            for turn in &turns[start_idx..] {
                push_qwen4_history_turn_segments(&mut segs, turn);
            }
            out.extend_from_slice(&self.encode_segments(&segs));
        }

        if !turns.is_empty() && matched_turns < turns.len() {
            cache.insert_structured(eff, turns, &out);
        }

        let mut tail = Vec::with_capacity(4);
        tail.push(PromptSegment::Control(QWEN_TOK_IM_START));
        tail.push(PromptSegment::UntrustedText("assistant\n"));
        tail.push(PromptSegment::Control(QWEN_TOK_THINK_OPEN));
        if eff == "off" {
            tail.push(PromptSegment::Control(QWEN_TOK_THINK_CLOSE));
        }
        out.extend_from_slice(&self.encode_segments(&tail));
        out
    }

    /// Multi-turn `Qwen4-35B-A3B` ChatML encoder via `PromptSegment` (`Issue #497`).
    pub fn encode_qwen4_chat_turns(&self, turns: &[(&str, &str)], effort: &str) -> Vec<u32> {
        let structured: Vec<crate::serving::ChatTurnRef<'_>> = turns
            .iter()
            .map(|&(role, content)| crate::serving::ChatTurnRef {
                role,
                content,
                tool_calls: &[],
                reasoning_content: "",
            })
            .collect();
        self.encode_qwen4_chat_turns_structured(&structured, effort)
    }

    /// Multi-turn `Qwen4-35B-A3B` ChatML encoder backed by a turn-boundary `PrefixTokenCache` (#628).
    ///
    /// Because every ChatML turn terminates on a hard `Control(QWEN_TOK_IM_END)` + `"\n"` segment
    /// boundary where BPE merges cannot cross, reusing cached prefix tokens at turn boundaries is
    /// mathematically guaranteed to produce `100%` bit-identical token IDs to
    /// `encode_qwen4_chat_turns(turns, effort)` while eliminating `16K–128K` CPU re-tokenization.
    pub fn encode_qwen4_chat_turns_cached(
        &self,
        cache: &mut PrefixTokenCache,
        turns: &[(&str, &str)],
        effort: &str,
    ) -> Vec<u32> {
        let structured: Vec<crate::serving::ChatTurnRef<'_>> = turns
            .iter()
            .map(|&(role, content)| crate::serving::ChatTurnRef {
                role,
                content,
                tool_calls: &[],
                reasoning_content: "",
            })
            .collect();
        self.encode_qwen4_chat_turns_structured_cached(cache, &structured, effort)
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        if self.try_encode_ordinary_parallel_1757(text, out) {
            return;
        }
        let mut scratch = BpeLongScratch::default();
        let mut cache = if text.len() >= BPE_PIECE_CACHE_MIN_TEXT_BYTES {
            Some(BpePieceCache::new(choose_bpe_piece_cache_slots(text.len())))
        } else {
            None
        };
        self.encode_ordinary_with_state(text, out, &mut scratch, cache.as_mut());
    }

    /// Sequential oracle for piece-boundary-aligned parallel BPE differential parity & ABBA timing
    /// (`#1757`). Runs the exact single-threaded pretokenize + piece-cache path on `text`.
    pub fn encode_ordinary_sequential_1757(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        let mut scratch = BpeLongScratch::default();
        let mut cache = if text.len() >= BPE_PIECE_CACHE_MIN_TEXT_BYTES {
            Some(BpePieceCache::new(choose_bpe_piece_cache_slots(text.len())))
        } else {
            None
        };
        self.encode_ordinary_seq_inner_1757(text, &mut out, &mut scratch, cache.as_mut());
        out
    }

    fn encode_ordinary_seq_inner_1757<'a>(
        &self,
        text: &'a str,
        out: &mut Vec<u32>,
        scratch: &mut BpeLongScratch,
        mut cache: Option<&mut BpePieceCache<'a>>,
    ) {
        let mut emit = |piece: &'a str| {
            let bytes = piece.as_bytes();
            let cache_slot = if bytes.len() >= BPE_PIECE_CACHE_MIN_PIECE_BYTES
                && bytes.len() <= BPE_PIECE_CACHE_MAX_PIECE_BYTES
            {
                if let Some(c) = cache.as_deref_mut() {
                    if c.disabled {
                        None
                    } else {
                        match c.try_copy_cached(bytes, out) {
                            None => return,
                            Some(idx) => Some(idx),
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let start = out.len();
            self.encode_piece_with_limits_scratch(
                bytes,
                out,
                BPE_LONG_PIECE_THRESHOLD_BYTES,
                BPE_LONG_PIECE_MAX_BYTES,
                scratch,
            );
            if let (Some(idx), Some(c)) = (cache_slot, cache.as_deref_mut()) {
                c.record(idx, bytes, start, out.len());
            }
        };
        if self.llama3_pretokenize {
            for piece in Llama3PretokenizeIter::new(text) {
                emit(piece);
            }
        } else {
            for piece in QwenPretokenizeIter::new(text) {
                emit(piece);
            }
        }
    }

    /// Locate a guaranteed exact piece boundary near `target` for both `QwenPretokenizeIter`
    /// and `Llama3PretokenizeIter` (`#1757`):
    /// - Condition A: `bytes[cut - 1] == b'\n' && bytes[cut].is_ascii_alphanumeric()`
    /// - Condition B: `bytes[cut - 1].is_ascii_alphanumeric() && bytes[cut] == b' ' && bytes[cut + 1].is_ascii_alphabetic()`
    ///
    /// Neither iterator can ever merge across `cut`, enabling zero-allocation parallel
    /// pretokenization + BPE encoding (`bpe_piece_homomorphism_1757`).
    #[inline]
    fn find_safe_bpe_split_boundary_1757(
        text: &str,
        target: usize,
        lo: usize,
        hi: usize,
    ) -> Option<usize> {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let start = lo.max(1);
        let end = hi.min(len.saturating_sub(1));
        if start >= end {
            return None;
        }
        let max_delta = (target.saturating_sub(start)).max(end.saturating_sub(target));
        let is_safe = |cut: usize| -> bool {
            let prev = bytes[cut - 1];
            let cur = bytes[cut];
            (prev == b'\n' && cur.is_ascii_alphanumeric())
                || (prev.is_ascii_alphanumeric()
                    && cur == b' '
                    && cut + 1 < len
                    && bytes[cut + 1].is_ascii_alphabetic())
        };
        for d in 0..=max_delta {
            if let Some(c) = target.checked_add(d) {
                if c >= start && c < end && is_safe(c) {
                    return Some(c);
                }
            }
            if d > 0 {
                if let Some(c) = target.checked_sub(d) {
                    if c >= start && c < end && is_safe(c) {
                        return Some(c);
                    }
                }
            }
        }
        None
    }

    fn try_encode_ordinary_parallel_1757(&self, text: &str, out: &mut Vec<u32>) -> bool {
        // Issue `#1757` (`tessera#5422`): zero-allocation piece-boundary-aligned parallel cold BPE
        // encoding (parallelizing BOTH pretokenization AND BPE merges) for long text segments
        // (`>= BPE_PARALLEL_MIN_BYTES_1757_SSOT = 8 KiB`), proved bit-exact identical to
        // sequential encoding by Lean 4 theorem `bpe_piece_homomorphism_1757`.
        if text.len() >= BPE_PARALLEL_MIN_BYTES_1757_SSOT {
            let avail_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            // Approximate piece count conservatively (`len / 4`) to avoid sequential pretokenization
            // overhead while still honoring Lean IR eligibility and chunk-count caps.
            let est_pieces = text.len() / 4;
            if bpe_parallel_eligible_1757_ir(
                text.len() as u64,
                est_pieces as u64,
                avail_threads as u64,
            ) {
                let target_chunks =
                    (bpe_parallel_chunk_count_1757_ir(est_pieces as u64, avail_threads as u64)
                        as usize)
                        .min((text.len() / 32_768).clamp(2, 8));
                let mut cuts = Vec::with_capacity(target_chunks + 1);
                cuts.push(0usize);
                let step = text.len() / target_chunks;
                for ci in 1..target_chunks {
                    let prev_cut = *cuts.last().unwrap();
                    let target = ci * step;
                    let radius = (step / 2).max(256);
                    let lo = prev_cut
                        .saturating_add(1)
                        .max(target.saturating_sub(radius));
                    let hi = text
                        .len()
                        .saturating_sub(1)
                        .min(target.saturating_add(radius));
                    if let Some(cut) = Self::find_safe_bpe_split_boundary_1757(text, target, lo, hi)
                    {
                        if cut > prev_cut && cut < text.len() {
                            cuts.push(cut);
                        }
                    }
                }
                cuts.push(text.len());
                if cuts.len() >= 3 {
                    let chunk_outputs: Vec<Vec<u32>> = std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(cuts.len() - 1);
                        for w in cuts.windows(2) {
                            let sub = &text[w[0]..w[1]];
                            handles.push(scope.spawn(move || {
                                let mut local_out = Vec::with_capacity(sub.len() / 3 + 16);
                                let mut local_scratch = BpeLongScratch::default();
                                let mut local_cache = if sub.len() >= BPE_PIECE_CACHE_MIN_TEXT_BYTES
                                {
                                    Some(BpePieceCache::new(choose_bpe_piece_cache_slots(
                                        sub.len(),
                                    )))
                                } else {
                                    None
                                };
                                self.encode_ordinary_seq_inner_1757(
                                    sub,
                                    &mut local_out,
                                    &mut local_scratch,
                                    local_cache.as_mut(),
                                );
                                local_out
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("parallel BPE worker thread panicked"))
                            .collect()
                    });
                    for part in chunk_outputs {
                        out.extend_from_slice(&part);
                    }
                    return true;
                }
            }
        }
        false
    }

    fn encode_ordinary_with_state<'a>(
        &self,
        text: &'a str,
        out: &mut Vec<u32>,
        scratch: &mut BpeLongScratch,
        cache: Option<&mut BpePieceCache<'a>>,
    ) {
        self.encode_ordinary_seq_inner_1757(text, out, scratch, cache);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn encode_piece(&self, piece_bytes: &[u8], out: &mut Vec<u32>) {
        let mut scratch = BpeLongScratch::default();
        self.encode_piece_with_limits_scratch(
            piece_bytes,
            out,
            BPE_LONG_PIECE_THRESHOLD_BYTES,
            BPE_LONG_PIECE_MAX_BYTES,
            &mut scratch,
        );
    }

    #[cfg(test)]
    #[inline]
    fn encode_piece_with_limits(
        &self,
        piece_bytes: &[u8],
        out: &mut Vec<u32>,
        long_threshold: usize,
        max_heap_bytes: usize,
    ) {
        let mut scratch = BpeLongScratch::default();
        self.encode_piece_with_limits_scratch(
            piece_bytes,
            out,
            long_threshold,
            max_heap_bytes,
            &mut scratch,
        );
    }

    #[inline]
    fn encode_piece_with_limits_scratch(
        &self,
        piece_bytes: &[u8],
        out: &mut Vec<u32>,
        long_threshold: usize,
        max_heap_bytes: usize,
        scratch: &mut BpeLongScratch,
    ) {
        if piece_bytes.is_empty() {
            return;
        }
        if piece_bytes.len() == 1 {
            let sid = self.byte_sym_ids[piece_bytes[0] as usize];
            if let Some(id) = self.internal_to_vocab[sid as usize] {
                out.push(id);
            }
            return;
        }
        if self.long_piece_heap_safe
            && piece_bytes.len() >= long_threshold
            && piece_bytes.len() <= max_heap_bytes
        {
            self.encode_piece_neighbor_heap_with_scratch(piece_bytes, out, scratch);
            return;
        }
        self.encode_piece_scan(piece_bytes, out);
    }

    /// Reference full-scan batch-merge BPE path (zero-allocation stack path for `<= 64` B;
    /// also serves as fail-closed fallback when rank uniqueness or memory cap is not met).
    /// Uses the `65,536`-entry direct byte-pair lookup table (`#799`) whenever `piece_bytes.len() <= 64`
    /// and `byte_pair_merges` is available.
    fn encode_piece_scan(&self, piece_bytes: &[u8], out: &mut Vec<u32>) {
        self.encode_piece_scan_with_lut_mode(piece_bytes, out, 2);
    }

    /// `lut_mode`: `0` = HashMap only (Arm A), `1` = first round LUT only (Arm B),
    /// `2` = all rounds `(a | b) < 256` LUT with direct first round (Arm C).
    #[inline]
    fn encode_piece_scan_with_lut_mode(
        &self,
        piece_bytes: &[u8],
        out: &mut Vec<u32>,
        lut_mode: u8,
    ) {
        // Stack-allocated scratch for `<= 64`-byte pieces (99.9% of BPE pieces: 0 heap allocations!),
        // falling back to `Vec<u32>` only for unusually long unsplit pieces (`> 64` bytes).
        let mut stack_buf = [0u32; 64];
        let mut heap_buf: Vec<u32>;
        let use_lut = if lut_mode > 0 && piece_bytes.len() <= 64 {
            self.byte_pair_merges.as_deref()
        } else {
            None
        };
        let syms: &mut [u32] = if piece_bytes.len() <= 64 {
            if use_lut.is_some() {
                for (dst, &b) in stack_buf.iter_mut().zip(piece_bytes.iter()) {
                    *dst = b as u32;
                }
            } else {
                for (dst, &b) in stack_buf.iter_mut().zip(piece_bytes.iter()) {
                    *dst = self.byte_sym_ids[b as usize];
                }
            }
            &mut stack_buf[..piece_bytes.len()]
        } else {
            heap_buf = piece_bytes
                .iter()
                .map(|&b| self.byte_sym_ids[b as usize])
                .collect();
            &mut heap_buf[..]
        };

        let mut len = syms.len();
        if let Some(lut) = use_lut {
            // Round 0: every symbol is guaranteed to be a raw byte `< 256`, so all adjacent pairs
            // hit the direct `65,536`-entry table with 0 HashMap lookups.
            if len > 1 {
                let mut best_rank = u32::MAX;
                let mut best_idx = usize::MAX;
                let mut best_merged = 0u32;
                for idx in 0..len - 1 {
                    let (r, merged_id) =
                        lut[((syms[idx] as usize) << 8) | (syms[idx + 1] as usize)];
                    if r < best_rank {
                        best_rank = r;
                        best_idx = idx;
                        best_merged = merged_id;
                    }
                }
                if best_idx == usize::MAX {
                    for &sid in &syms[..len] {
                        if let Some(id) = self.internal_to_vocab[sid as usize] {
                            out.push(id);
                        }
                    }
                    return;
                }
                let target_a = syms[best_idx];
                let target_b = syms[best_idx + 1];
                let mut read = 0usize;
                let mut write = 0usize;
                while read < len {
                    if read + 1 < len && syms[read] == target_a && syms[read + 1] == target_b {
                        syms[write] = best_merged;
                        write += 1;
                        read += 2;
                    } else {
                        syms[write] = syms[read];
                        write += 1;
                        read += 1;
                    }
                }
                len = write;
            }

            if lut_mode == 2 {
                // Arm C: continue direct LUT for any surviving single-byte pair `(a | b) < 256`.
                while len > 1 {
                    let mut best_rank = u32::MAX;
                    let mut best_idx = usize::MAX;
                    let mut best_merged = 0u32;
                    for idx in 0..len - 1 {
                        let a = syms[idx];
                        let b = syms[idx + 1];
                        if (a | b) < 256 {
                            let (r, merged_id) = lut[((a as usize) << 8) | (b as usize)];
                            if r < best_rank {
                                best_rank = r;
                                best_idx = idx;
                                best_merged = merged_id;
                            }
                        } else {
                            let key = ((a as u64) << 32) | (b as u64);
                            if let Some(&(r, merged_id)) = self.merges.get(&key) {
                                if r < best_rank {
                                    best_rank = r;
                                    best_idx = idx;
                                    best_merged = merged_id;
                                }
                            }
                        }
                    }
                    if best_idx == usize::MAX {
                        break;
                    }
                    let target_a = syms[best_idx];
                    let target_b = syms[best_idx + 1];
                    let mut read = 0usize;
                    let mut write = 0usize;
                    while read < len {
                        if read + 1 < len && syms[read] == target_a && syms[read + 1] == target_b {
                            syms[write] = best_merged;
                            write += 1;
                            read += 2;
                        } else {
                            syms[write] = syms[read];
                            write += 1;
                            read += 1;
                        }
                    }
                    len = write;
                }
                for &sid in &syms[..len] {
                    if let Some(id) = self.internal_to_vocab[sid as usize] {
                        out.push(id);
                    }
                }
                return;
            }
        }

        while len > 1 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for idx in 0..len - 1 {
                let key = ((syms[idx] as u64) << 32) | (syms[idx + 1] as u64);
                if let Some(&(r, merged_id)) = self.merges.get(&key) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = idx;
                        best_merged = merged_id;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let target_a = syms[best_idx];
            let target_b = syms[best_idx + 1];
            let mut read = 0usize;
            let mut write = 0usize;
            while read < len {
                if read + 1 < len && syms[read] == target_a && syms[read + 1] == target_b {
                    syms[write] = best_merged;
                    write += 1;
                    read += 2;
                } else {
                    syms[write] = syms[read];
                    write += 1;
                    read += 1;
                }
            }
            len = write;
        }

        for &sid in &syms[..len] {
            if let Some(id) = self.internal_to_vocab[sid as usize] {
                out.push(id);
            }
        }
    }

    #[cfg(test)]
    fn encode_piece_neighbor_heap(&self, piece_bytes: &[u8], out: &mut Vec<u32>) {
        let mut scratch = BpeLongScratch::default();
        self.encode_piece_neighbor_heap_with_scratch(piece_bytes, out, &mut scratch);
    }

    /// Issue `#783`: Array-backed doubly-linked-list + min-heap `(rank, pos)` round-batched
    /// neighbor-update BPE for long unsplit pieces (`>= BPE_LONG_PIECE_THRESHOLD_BYTES`).
    ///
    /// Preserves exact left-to-right non-overlapping batch-merge semantics of `encode_piece_scan`
    /// by draining all live occurrences of `best_rank` in ascending `pos` order BEFORE re-evaluating
    /// and pushing newly created neighbor pairs into the heap at the end of each round.
    fn encode_piece_neighbor_heap_with_scratch(
        &self,
        piece_bytes: &[u8],
        out: &mut Vec<u32>,
        scratch: &mut BpeLongScratch,
    ) {
        const NONE: u32 = crate::generated_spec::BPE_NODE_NONE_1424_SSOT;
        const DEAD: u32 = crate::generated_spec::BPE_NODE_DEAD_1424_SSOT;

        let n = piece_bytes.len();
        debug_assert!(n >= 2 && n < (DEAD as usize));

        let syms = &mut scratch.syms;
        let prev = &mut scratch.prev;
        let next = &mut scratch.next;
        let heap = &mut scratch.heap;
        let dirty = &mut scratch.dirty;

        syms.clear();
        prev.clear();
        next.clear();
        heap.clear();
        dirty.clear();

        if syms.capacity() < n {
            syms.reserve(n - syms.capacity());
        }
        if prev.capacity() < n {
            prev.reserve(n - prev.capacity());
        }
        if next.capacity() < n {
            next.reserve(n - next.capacity());
        }
        if heap.capacity() < n {
            heap.reserve(n - heap.capacity());
        }

        for (i, &b) in piece_bytes.iter().enumerate() {
            syms.push(self.byte_sym_ids[b as usize]);
            prev.push(if i == 0 { NONE } else { (i - 1) as u32 });
            next.push(if i + 1 == n { NONE } else { (i + 1) as u32 });
        }

        for i in 0..n - 1 {
            let key = ((syms[i] as u64) << 32) | (syms[i + 1] as u64);
            if let Some(&(r, _)) = self.merges.get(&key) {
                heap.push(Reverse(((r as u64) << 32) | (i as u64)));
            }
        }

        while let Some(Reverse(first_packed)) = heap.pop() {
            let best_rank = (first_packed >> 32) as u32;
            let first_pos = (first_packed & 0xFFFF_FFFF) as usize;
            let first_next = next[first_pos];
            if first_next >= DEAD {
                continue;
            }
            let first_key = ((syms[first_pos] as u64) << 32) | (syms[first_next as usize] as u64);
            let Some(&(cur_rank, best_merged)) = self.merges.get(&first_key) else {
                continue;
            };
            if cur_rank != best_rank {
                continue;
            }
            let target_a = syms[first_pos];
            let target_b = syms[first_next as usize];

            dirty.clear();
            let apply_merge = |pos: usize,
                               syms: &mut [u32],
                               prev: &mut [u32],
                               next: &mut [u32],
                               dirty: &mut Vec<u32>| {
                let r = next[pos];
                if r >= DEAD {
                    return;
                }
                let ru = r as usize;
                if syms[pos] != target_a || syms[ru] != target_b {
                    return;
                }
                syms[pos] = best_merged;
                let rr = next[ru];
                next[pos] = rr;
                if rr != NONE {
                    prev[rr as usize] = pos as u32;
                }
                next[ru] = DEAD;
                let p = prev[pos];
                if p != NONE {
                    dirty.push(p);
                }
                if rr != NONE {
                    dirty.push(pos as u32);
                }
            };

            apply_merge(first_pos, syms, prev, next, dirty);
            while let Some(&Reverse(packed)) = heap.peek() {
                if (packed >> 32) as u32 != best_rank {
                    break;
                }
                heap.pop();
                let pos = (packed & 0xFFFF_FFFF) as usize;
                apply_merge(pos, syms, prev, next, dirty);
            }

            // `dirty` is monotonically non-decreasing because merges run in strictly ascending `pos` order.
            let mut prev_u = NONE;
            for &u in dirty.iter() {
                if u == prev_u {
                    continue;
                }
                prev_u = u;
                let uu = u as usize;
                let rn = next[uu];
                if rn >= DEAD {
                    continue;
                }
                let key = ((syms[uu] as u64) << 32) | (syms[rn as usize] as u64);
                if let Some(&(r, _)) = self.merges.get(&key) {
                    heap.push(Reverse(((r as u64) << 32) | (u as u64)));
                }
            }
        }

        let mut cur = 0u32;
        while cur != NONE {
            let cu = cur as usize;
            let sid = syms[cu];
            if let Some(id) = self.internal_to_vocab[sid as usize] {
                out.push(id);
            }
            cur = next[cu];
        }
    }
}

/// Zero-allocation streaming Qwen/GPT-4 pre-tokenizer (`Issue #797`).
///
/// Yields the exact same `&'a str` slices as the reference [`split_qwen_pretokenize`] without
/// allocating intermediate `Vec<(usize, char)>` or `Vec<&str>` buffers (`size_of == 24 B`,
/// `0` heap allocations). Uses an inline ASCII fast-path (`b < 0x80`) and falls back to exact
/// Unicode `char::is_numeric` / `is_alphabetic` / `is_whitespace` classification for multi-byte
/// UTF-8 code points (preserving dual-property code points such as `Ⅻ` U+216B).
struct QwenPretokenizeIter<'a> {
    text: &'a str,
    pos: usize,
}

#[inline(always)]
fn is_ascii_unicode_whitespace(b: u8) -> bool {
    // Matches `char::is_whitespace` identically for all `0u8..=127u8` (including VT `0x0B`).
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

impl<'a> QwenPretokenizeIter<'a> {
    #[inline]
    fn new(text: &'a str) -> Self {
        Self { text, pos: 0 }
    }

    #[inline]
    fn advance_alpha_run(&self, mut p: usize) -> usize {
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        while p < len {
            let b = bytes[p];
            if b < 0x80 {
                if b.is_ascii_alphabetic() {
                    p += 1;
                } else {
                    break;
                }
            } else if let Some(ch) = self.text[p..].chars().next() {
                if ch.is_alphabetic() {
                    p += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        p
    }

    #[inline]
    fn advance_punct_run(&self, mut p: usize) -> usize {
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        while p < len {
            let b = bytes[p];
            if b < 0x80 {
                if !is_ascii_unicode_whitespace(b)
                    && !b.is_ascii_alphabetic()
                    && !b.is_ascii_digit()
                {
                    p += 1;
                } else {
                    break;
                }
            } else if let Some(ch) = self.text[p..].chars().next() {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    p += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        p
    }

    #[inline]
    fn advance_whitespace_run(&self, mut p: usize) -> usize {
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        while p < len {
            let b = bytes[p];
            if b < 0x80 {
                if !is_ascii_unicode_whitespace(b) || b == b'\r' || b == b'\n' {
                    break;
                }
                // Leave trailing single space if followed by letter/punct so ` word` attaches.
                if b == b' ' && p + 1 < len {
                    let b1 = bytes[p + 1];
                    if b1 < 0x80 {
                        if !is_ascii_unicode_whitespace(b1) && !b1.is_ascii_digit() {
                            break;
                        }
                    } else if let Some(c1) = self.text[p + 1..].chars().next() {
                        if !c1.is_whitespace() && !c1.is_numeric() {
                            break;
                        }
                    }
                }
                p += 1;
            } else if let Some(ch) = self.text[p..].chars().next() {
                if !ch.is_whitespace() {
                    break;
                }
                p += ch.len_utf8();
            } else {
                break;
            }
        }
        p
    }
}

/// Zero-allocation pre-tokenizer matching Llama-3 / Muse-Glimmer `tokenizer.json` regex:
/// `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// Kept completely separate from `QwenPretokenizeIter` so Qwen3.8/Qwen4 remain `0-ULP` untouched (#1241).
struct Llama3PretokenizeIter<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> Llama3PretokenizeIter<'a> {
    #[inline]
    fn new(text: &'a str) -> Self {
        Self { text, pos: 0 }
    }

    #[inline]
    fn match_contraction(&self, p: usize) -> usize {
        let rest = &self.text.as_bytes()[p..];
        if rest.first() != Some(&b'\'') || rest.len() < 2 {
            return p;
        }
        let c1 = rest[1].to_ascii_lowercase();
        if matches!(c1, b's' | b't' | b'm' | b'd') {
            return p + 2;
        }
        if rest.len() >= 3 {
            let c2 = rest[2].to_ascii_lowercase();
            if ((c1 == b'r' || c1 == b'v') && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
                return p + 3;
            }
        }
        p
    }

    #[inline]
    fn advance_letters(&self, mut p: usize) -> usize {
        let bytes = self.text.as_bytes();
        while p < bytes.len() {
            let b = bytes[p];
            if b < 0x80 {
                if b.is_ascii_alphabetic() {
                    p += 1;
                } else {
                    break;
                }
            } else if let Some(ch) = self.text[p..].chars().next() {
                if ch.is_alphabetic() {
                    p += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        self.match_contraction(p)
    }

    #[inline]
    fn peek_char(&self, p: usize) -> Option<(char, usize)> {
        let ch = self.text[p..].chars().next()?;
        Some((ch, p + ch.len_utf8()))
    }
}

impl<'a> Iterator for Llama3PretokenizeIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        let start = self.pos;
        let len = self.text.len();
        if start >= len {
            return None;
        }
        let (c0, p1) = self.peek_char(start)?;
        let end = if c0.is_alphabetic() {
            self.advance_letters(p1)
        } else if c0 != '\r'
            && c0 != '\n'
            && !c0.is_numeric()
            && self.peek_char(p1).is_some_and(|(c1, _)| c1.is_alphabetic())
        {
            // `[^\r\n\p{L}\p{N}]?[\p{L}]+...`
            let (_, p2) = self.peek_char(p1)?;
            self.advance_letters(p2)
        } else if c0.is_numeric() {
            // `\p{N}{1,3}`
            let mut p = p1;
            let mut cnt = 1usize;
            while cnt < 3 && p < len {
                if let Some((cn, pn)) = self.peek_char(p) {
                    if cn.is_numeric() {
                        p = pn;
                        cnt += 1;
                        continue;
                    }
                }
                break;
            }
            p
        } else if (c0 == ' '
            && self.peek_char(p1).is_some_and(|(c1, _)| {
                !c1.is_whitespace() && !c1.is_alphabetic() && !c1.is_numeric()
            }))
            || (!c0.is_whitespace() && !c0.is_alphabetic() && !c0.is_numeric())
        {
            // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
            let mut p = if c0 == ' ' {
                self.peek_char(p1).map(|(_, p2)| p2).unwrap_or(p1)
            } else {
                p1
            };
            while p < len {
                if let Some((cn, pn)) = self.peek_char(p) {
                    if !cn.is_whitespace() && !cn.is_alphabetic() && !cn.is_numeric() {
                        p = pn;
                        continue;
                    }
                }
                break;
            }
            while p < len {
                let b = self.text.as_bytes()[p];
                if b == b'\r' || b == b'\n' || b == b'/' {
                    p += 1;
                } else {
                    break;
                }
            }
            p
        } else if c0.is_whitespace() {
            let mut p = p1;
            let mut last_nl = if c0 == '\r' || c0 == '\n' {
                Some(p1)
            } else {
                None
            };
            while p < len {
                if let Some((cn, pn)) = self.peek_char(p) {
                    if cn.is_whitespace() {
                        p = pn;
                        if cn == '\r' || cn == '\n' {
                            last_nl = Some(pn);
                        }
                        continue;
                    }
                }
                break;
            }
            if let Some(nl_end) = last_nl {
                nl_end
            } else if p == len {
                // `\s+(?!\S)`
                p
            } else {
                // Leave final single whitespace char if it can attach to next token
                let prev_len = self.text[start..p]
                    .chars()
                    .next_back()
                    .map(|c| c.len_utf8())
                    .unwrap_or(0);
                if p - prev_len > start {
                    p - prev_len
                } else {
                    p
                }
            }
        } else {
            p1
        };
        self.pos = end;
        Some(&self.text[start..end])
    }
}

impl<'a> Iterator for QwenPretokenizeIter<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        let start = self.pos;
        if start >= len {
            return None;
        }
        let b0 = bytes[start];
        let p = if b0 < 0x80 {
            if b0 == b'\r' || b0 == b'\n' {
                let mut q = start + 1;
                while q < len && (bytes[q] == b'\r' || bytes[q] == b'\n') {
                    q += 1;
                }
                q
            } else if b0.is_ascii_digit() {
                // Qwen split_digits = individual digits.
                start + 1
            } else if b0.is_ascii_alphabetic() {
                self.advance_alpha_run(start + 1)
            } else if b0 == b' ' {
                if start + 1 < len {
                    let b1 = bytes[start + 1];
                    if b1 < 0x80 {
                        if b1.is_ascii_alphabetic() {
                            self.advance_alpha_run(start + 2)
                        } else if !is_ascii_unicode_whitespace(b1) && !b1.is_ascii_digit() {
                            self.advance_punct_run(start + 2)
                        } else {
                            self.advance_whitespace_run(start + 1)
                        }
                    } else if let Some(c1) = self.text[start + 1..].chars().next() {
                        let l1 = c1.len_utf8();
                        if c1.is_alphabetic() {
                            self.advance_alpha_run(start + 1 + l1)
                        } else if !c1.is_whitespace() && !c1.is_numeric() {
                            self.advance_punct_run(start + 1 + l1)
                        } else {
                            self.advance_whitespace_run(start + 1)
                        }
                    } else {
                        start + 1
                    }
                } else {
                    start + 1
                }
            } else if is_ascii_unicode_whitespace(b0) {
                self.advance_whitespace_run(start + 1)
            } else {
                self.advance_punct_run(start + 1)
            }
        } else {
            let ch = self.text[start..].chars().next()?;
            let next_pos = start + ch.len_utf8();
            if ch.is_numeric() {
                next_pos
            } else if ch.is_alphabetic() {
                self.advance_alpha_run(next_pos)
            } else if ch.is_whitespace() {
                self.advance_whitespace_run(next_pos)
            } else {
                self.advance_punct_run(next_pos)
            }
        };

        self.pos = p;
        Some(&self.text[start..p])
    }
}

/// Reference Qwen/GPT-4 pre-tokenizer (retained under `#[cfg(test)]` as differential oracle
/// for [`QwenPretokenizeIter`], `Issue #797`).
#[cfg(test)]
fn split_qwen_pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut pieces = Vec::new();
    let mut k = 0usize;
    while k < chars.len() {
        let start_byte = chars[k].0;
        let ch = chars[k].1;

        if ch == '\r' || ch == '\n' {
            k += 1;
            while k < chars.len() && (chars[k].1 == '\r' || chars[k].1 == '\n') {
                k += 1;
            }
        } else if ch.is_numeric() {
            // Qwen split_digits = individual digits!
            k += 1;
        } else if ch.is_alphabetic() {
            k += 1;
            while k < chars.len() && chars[k].1.is_alphabetic() {
                k += 1;
            }
        } else if ch == ' ' && k + 1 < chars.len() && chars[k + 1].1.is_alphabetic() {
            k += 2;
            while k < chars.len() && chars[k].1.is_alphabetic() {
                k += 1;
            }
        } else if ch == ' '
            && k + 1 < chars.len()
            && !chars[k + 1].1.is_whitespace()
            && !chars[k + 1].1.is_numeric()
        {
            k += 2;
            while k < chars.len()
                && !chars[k].1.is_whitespace()
                && !chars[k].1.is_alphabetic()
                && !chars[k].1.is_numeric()
            {
                k += 1;
            }
        } else if ch.is_whitespace() {
            k += 1;
            while k < chars.len()
                && chars[k].1.is_whitespace()
                && chars[k].1 != '\r'
                && chars[k].1 != '\n'
            {
                // Leave trailing single space if followed by letter/punct so ` word` attaches!
                if chars[k].1 == ' '
                    && k + 1 < chars.len()
                    && !chars[k + 1].1.is_whitespace()
                    && !chars[k + 1].1.is_numeric()
                {
                    break;
                }
                k += 1;
            }
        } else {
            k += 1;
            while k < chars.len()
                && !chars[k].1.is_whitespace()
                && !chars[k].1.is_alphabetic()
                && !chars[k].1.is_numeric()
            {
                k += 1;
            }
        }

        let end_byte = if k < chars.len() {
            chars[k].0
        } else {
            text.len()
        };
        pieces.push(&text[start_byte..end_byte]);
    }
    pieces
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut next_extra = 256u32;
    for (b, slot) in byte_to_char.iter_mut().enumerate() {
        let is_direct =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let ch = if is_direct {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(next_extra).unwrap();
            next_extra += 1;
            c
        };
        *slot = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn expect_colon(b: &[u8], i: usize) -> io::Result<usize> {
    let i = skip_ws(b, i);
    if b.get(i) != Some(&b':') {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected ':'"));
    }
    Ok(skip_ws(b, i + 1))
}

fn consume_comma(b: &[u8], i: usize) -> usize {
    let i = skip_ws(b, i);
    if b.get(i) == Some(&b',') {
        skip_ws(b, i + 1)
    } else {
        i
    }
}

fn parse_u32(b: &[u8], i: usize) -> io::Result<(u32, usize)> {
    let mut j = skip_ws(b, i);
    let start = j;
    while j < b.len() && b[j].is_ascii_digit() {
        j += 1;
    }
    let s = std::str::from_utf8(&b[start..j])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let v = s
        .parse::<u32>()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok((v, j))
}

fn parse_json_str(b: &[u8], i: usize) -> io::Result<(String, usize)> {
    crate::json_string::quoted(b, skip_ws(b, i))
}

fn skip_json_val(b: &[u8], mut i: usize) -> io::Result<usize> {
    i = skip_ws(b, i);
    match b.get(i) {
        Some(&b'"') => Ok(parse_json_str(b, i)?.1),
        Some(&b'{') => {
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                match b[i] {
                    b'"' => {
                        i = parse_json_str(b, i)?.1;
                        continue;
                    }
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            Ok(i)
        }
        Some(&b'[') => {
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                match b[i] {
                    b'"' => {
                        i = parse_json_str(b, i)?.1;
                        continue;
                    }
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            Ok(i)
        }
        Some(_) => {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            Ok(i)
        }
        None => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected EOF in JSON",
        )),
    }
}

/// Bounded LRU Turn-Boundary Prefix Token Cache for multi-turn `serve` TTFT reduction (#628).
///
/// Stores exact `(effort, turns[0..k]) -> Vec<u32>` token prefixes strictly on ChatML turn
/// boundaries (`<|im_end|>\n`), guaranteeing `100%` exact token-ID identity with full
/// Default host-memory budget for retained structured turn keys in `PrefixTokenCache` (`16 MiB`, `#825`).
pub const DEFAULT_PREFIX_CACHE_MAX_KEY_BYTES: usize = DEFAULT_PREFIX_CACHE_MAX_KEY_BYTES_SSOT;

/// Bounded LRU multi-turn prefix token cache (`#628`, `#825`) supporting both plain and structured
/// `assistant.tool_calls` histories while bounding resident host memory to
/// `max_cached_tokens * 4` bytes of token IDs plus `max_key_bytes` (`16 MiB` default) of key storage.
#[derive(Debug, Clone)]
pub struct PrefixTokenCache {
    max_entries: usize,
    max_cached_tokens: usize,
    max_key_bytes: usize,
    total_tokens: usize,
    total_key_bytes: usize,
    hits: u64,
    misses: u64,
    oversized_skips: u64,
    entries: Vec<PrefixTokenCacheEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CachedChatTurn {
    role: String,
    content: String,
    tool_calls: Vec<crate::serving::ChatToolCall>,
    reasoning_content: String,
}

#[derive(Debug, Clone)]
struct PrefixTokenCacheEntry {
    effort: String,
    cache_salt_tag: u64,
    turns: Vec<CachedChatTurn>,
    tokens: Vec<u32>,
    key_bytes: usize,
    /// Non-authoritative fast-rejection FNV-1a fingerprint over `(effort, turns[0..k])`.
    /// Never accepted without full exact structural comparison in `cached_turns_exact_match`.
    fingerprint: u64,
}

#[inline]
fn fnv_mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn fnv_mix_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h = h.wrapping_mul(0x0100_0000_01b3);
    h
}

/// Computes cumulative prefix fingerprints `out[k - 1]` for `turns[0..k]` in one lightweight pass
/// (samples head/tail of long text + hashes full tool_call metadata so 1-char argument edits reject
/// in O(1); never replaces exact structural equality).
fn compute_prefix_fingerprints(
    effort: &str,
    turns: &[crate::serving::ChatTurnRef<'_>],
) -> Vec<u64> {
    let mut fps = Vec::with_capacity(turns.len());
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = fnv_mix_bytes(h, effort.as_bytes());
    h = fnv_mix_u64(h, 0xff);
    for t in turns {
        h = fnv_mix_bytes(h, t.role.as_bytes());
        h = fnv_mix_u64(h, t.content.len() as u64);
        let cb = t.content.as_bytes();
        if cb.len() <= 64 {
            h = fnv_mix_bytes(h, cb);
        } else {
            h = fnv_mix_bytes(h, &cb[..32]);
            h = fnv_mix_bytes(h, &cb[cb.len() - 32..]);
        }
        let rb = t.reasoning_content.as_bytes();
        h = fnv_mix_u64(h, rb.len() as u64);
        if rb.len() <= 64 {
            h = fnv_mix_bytes(h, rb);
        } else {
            h = fnv_mix_bytes(h, &rb[..32]);
            h = fnv_mix_bytes(h, &rb[rb.len() - 32..]);
        }
        h = fnv_mix_u64(h, t.tool_calls.len() as u64);
        for tc in t.tool_calls {
            h = fnv_mix_bytes(h, tc.id.as_bytes());
            h = fnv_mix_bytes(h, tc.name.as_bytes());
            h = fnv_mix_u64(h, tc.arguments.len() as u64);
            let ab = tc.arguments.as_bytes();
            if ab.len() <= 128 {
                h = fnv_mix_bytes(h, ab);
            } else {
                h = fnv_mix_bytes(h, &ab[..64]);
                h = fnv_mix_bytes(h, &ab[ab.len() - 64..]);
            }
            h = fnv_mix_u64(h, tc.parsed_params.len() as u64);
            h = fnv_mix_u64(h, u64::from(tc.recovered_malformed));
            h = fnv_mix_u64(h, tc.written_params.len() as u64);
            for (wk, wv) in &tc.written_params {
                h = fnv_mix_bytes(h, wk.as_bytes());
                h = fnv_mix_u64(h, wv.len() as u64);
                h = fnv_mix_bytes(h, wv.as_bytes());
            }
        }
        fps.push(h);
    }
    fps
}

fn estimate_tool_call_key_bytes(tc: &crate::serving::ChatToolCall) -> usize {
    let params_bytes: usize = tc
        .parsed_params
        .iter()
        .map(|(k, v)| k.len() + v.len())
        .sum();
    let written_bytes: usize = tc
        .written_params
        .iter()
        .map(|(k, v)| k.len() + v.len())
        .sum();
    tc.id.len()
        + tc.name.len()
        + tc.arguments.len()
        + tc.parsed_params.len() * std::mem::size_of::<(String, String)>()
        + params_bytes
        + tc.written_params.len() * std::mem::size_of::<(String, String)>()
        + written_bytes
}

fn estimate_structured_key_bytes(effort: &str, turns: &[crate::serving::ChatTurnRef<'_>]) -> usize {
    let mut bytes = effort.len() + turns.len() * std::mem::size_of::<CachedChatTurn>();
    for t in turns {
        bytes += t.role.len()
            + t.content.len()
            + t.reasoning_content.len()
            + std::mem::size_of_val(t.tool_calls);
        for tc in t.tool_calls {
            bytes += estimate_tool_call_key_bytes(tc);
        }
    }
    bytes
}

fn clone_tool_call_exact(tc: &crate::serving::ChatToolCall) -> crate::serving::ChatToolCall {
    let mut parsed_params = Vec::with_capacity(tc.parsed_params.len());
    for (k, v) in &tc.parsed_params {
        parsed_params.push((String::from(k.as_str()), String::from(v.as_str())));
    }
    let mut written_params = Vec::with_capacity(tc.written_params.len());
    for (k, v) in &tc.written_params {
        written_params.push((String::from(k.as_str()), String::from(v.as_str())));
    }
    crate::serving::ChatToolCall {
        id: String::from(tc.id.as_str()),
        name: String::from(tc.name.as_str()),
        arguments: String::from(tc.arguments.as_str()),
        parsed_params,
        recovered_malformed: tc.recovered_malformed,
        written_params,
    }
}

fn exact_tool_call_heap_bytes(tc: &crate::serving::ChatToolCall) -> usize {
    let params_str_cap: usize = tc
        .parsed_params
        .iter()
        .map(|(k, v)| k.capacity() + v.capacity())
        .sum();
    let written_str_cap: usize = tc
        .written_params
        .iter()
        .map(|(k, v)| k.capacity() + v.capacity())
        .sum();
    tc.id.capacity()
        + tc.name.capacity()
        + tc.arguments.capacity()
        + tc.parsed_params.capacity() * std::mem::size_of::<(String, String)>()
        + params_str_cap
        + tc.written_params.capacity() * std::mem::size_of::<(String, String)>()
        + written_str_cap
}

fn exact_entry_key_bytes(
    effort: &str,
    effort_cap: usize,
    turns: &[CachedChatTurn],
    turns_cap: usize,
) -> usize {
    let _ = effort;
    let mut bytes = effort_cap + turns_cap * std::mem::size_of::<CachedChatTurn>();
    for t in turns {
        bytes += t.role.capacity()
            + t.content.capacity()
            + t.reasoning_content.capacity()
            + t.tool_calls.capacity() * std::mem::size_of::<crate::serving::ChatToolCall>();
        for tc in &t.tool_calls {
            bytes += exact_tool_call_heap_bytes(tc);
        }
    }
    bytes
}

#[inline]
fn cached_turns_exact_match(
    cached: &[CachedChatTurn],
    req: &[crate::serving::ChatTurnRef<'_>],
) -> bool {
    let k = cached.len();
    debug_assert!(k <= req.len());
    if k > 0 {
        let c0 = &cached[0];
        let r0 = &req[0];
        if c0.role.len() != r0.role.len()
            || c0.content.len() != r0.content.len()
            || c0.reasoning_content.len() != r0.reasoning_content.len()
            || c0.tool_calls.len() != r0.tool_calls.len()
        {
            return false;
        }
        let cl = &cached[k - 1];
        let rl = &req[k - 1];
        if cl.role.len() != rl.role.len()
            || cl.content.len() != rl.content.len()
            || cl.reasoning_content.len() != rl.reasoning_content.len()
            || cl.tool_calls.len() != rl.tool_calls.len()
        {
            return false;
        }
    }
    for i in (0..k).rev() {
        let ct = &cached[i];
        let rt = &req[i];
        if ct.role != rt.role
            || ct.content != rt.content
            || ct.reasoning_content != rt.reasoning_content
            || ct.tool_calls.as_slice() != rt.tool_calls
        {
            return false;
        }
    }
    true
}

impl PrefixTokenCache {
    pub fn new(max_entries: usize, max_cached_tokens: usize) -> Self {
        Self {
            max_entries: prefix_cache_clamp_max_entries_1129_ir(max_entries as u64) as usize,
            max_cached_tokens: prefix_cache_clamp_budget_1129_ir(max_cached_tokens as u64) as usize,
            max_key_bytes: DEFAULT_PREFIX_CACHE_MAX_KEY_BYTES,
            total_tokens: 0,
            total_key_bytes: 0,
            hits: 0,
            misses: 0,
            oversized_skips: 0,
            entries: Vec::new(),
        }
    }

    pub fn with_max_key_bytes(mut self, max_key_bytes: usize) -> Self {
        self.max_key_bytes = prefix_cache_clamp_budget_1129_ir(max_key_bytes as u64) as usize;
        self
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn oversized_skips(&self) -> u64 {
        self.oversized_skips
    }

    pub fn cached_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn cached_key_bytes(&self) -> usize {
        self.total_key_bytes
    }

    pub fn max_key_bytes(&self) -> usize {
        self.max_key_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Finds the longest cached structured turn prefix `k <= turns.len()` matching
    /// `(effort, turns[0..k])` under exact structural equality (no hash-only matching, `#825`).
    pub fn lookup_longest_prefix_structured(
        &mut self,
        effort: &str,
        turns: &[crate::serving::ChatTurnRef<'_>],
    ) -> (usize, Vec<u32>) {
        self.lookup_longest_prefix_structured_with_salt(effort, 0, turns)
    }

    /// Issue `#1616`: Tenant-isolated structured prefix lookup matching `cache_salt_tag`.
    pub fn lookup_longest_prefix_structured_with_salt(
        &mut self,
        effort: &str,
        cache_salt_tag: u64,
        turns: &[crate::serving::ChatTurnRef<'_>],
    ) -> (usize, Vec<u32>) {
        let fps = compute_prefix_fingerprints(effort, turns);
        let mut best_idx: Option<usize> = None;
        let mut best_k = 0usize;
        // Scan MRU-first so growing single-slot conversations hit the immediately preceding turn
        // on the first check and skip all shorter prefix entries in O(1).
        for (i, e) in self.entries.iter().enumerate().rev() {
            let k = e.turns.len();
            if !crate::generated_low_ir::cache_salt_tag_matches_1616_ir(
                e.cache_salt_tag,
                cache_salt_tag,
            ) || k == 0
                || k > turns.len()
                || k <= best_k
                || e.fingerprint != fps[k - 1]
                || e.effort != effort
            {
                continue;
            }
            if cached_turns_exact_match(&e.turns, turns) {
                best_k = k;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            self.hits += 1;
            let entry = self.entries.remove(idx);
            let toks = entry.tokens.clone();
            self.entries.push(entry);
            (best_k, toks)
        } else {
            self.misses += 1;
            (0, Vec::new())
        }
    }

    /// Finds the longest cached plain turn prefix `k <= turns.len()` matching `(effort, turns[0..k])`.
    pub fn lookup_longest_prefix(
        &mut self,
        effort: &str,
        turns: &[(&str, &str)],
    ) -> (usize, Vec<u32>) {
        let structured: Vec<crate::serving::ChatTurnRef<'_>> = turns
            .iter()
            .map(|&(role, content)| crate::serving::ChatTurnRef {
                role,
                content,
                tool_calls: &[],
                reasoning_content: "",
            })
            .collect();
        self.lookup_longest_prefix_structured(effort, &structured)
    }

    /// Inserts `(effort, structured_turns) -> tokens` into the bounded LRU cache (`#825`).
    /// Returns `true` if inserted, `false` if skipped because tokens or structured key bytes
    /// exceed the configured budget (preserving all existing cached entries without eviction).
    pub fn insert_structured(
        &mut self,
        effort: &str,
        turns: &[crate::serving::ChatTurnRef<'_>],
        tokens: &[u32],
    ) -> bool {
        self.insert_structured_with_salt(effort, 0, turns, tokens)
    }

    /// Issue `#1616`: Tenant-isolated structured prefix insert recording `cache_salt_tag`.
    pub fn insert_structured_with_salt(
        &mut self,
        effort: &str,
        cache_salt_tag: u64,
        turns: &[crate::serving::ChatTurnRef<'_>],
        tokens: &[u32],
    ) -> bool {
        let est_key_bytes = estimate_structured_key_bytes(effort, turns);
        if prefix_cache_entry_oversized_1129_ir(
            tokens.len() as u64,
            self.max_cached_tokens as u64,
            est_key_bytes as u64,
            self.max_key_bytes as u64,
        ) {
            self.oversized_skips += 1;
            return false;
        }
        let effort_owned = String::from(effort);
        let mut owned_turns = Vec::with_capacity(turns.len());
        for t in turns {
            let mut tc_vec = Vec::with_capacity(t.tool_calls.len());
            for tc in t.tool_calls {
                tc_vec.push(clone_tool_call_exact(tc));
            }
            owned_turns.push(CachedChatTurn {
                role: String::from(t.role),
                content: String::from(t.content),
                tool_calls: tc_vec,
                reasoning_content: String::from(t.reasoning_content),
            });
        }
        let key_bytes = exact_entry_key_bytes(
            &effort_owned,
            effort_owned.capacity(),
            &owned_turns,
            owned_turns.capacity(),
        );
        if prefix_cache_entry_oversized_1129_ir(
            tokens.len() as u64,
            self.max_cached_tokens as u64,
            key_bytes as u64,
            self.max_key_bytes as u64,
        ) {
            self.oversized_skips += 1;
            return false;
        }
        while prefix_cache_needs_evict_1129_ir(
            self.entries.len() as u64,
            self.max_entries as u64,
            self.total_tokens as u64,
            tokens.len() as u64,
            self.max_cached_tokens as u64,
            self.total_key_bytes as u64,
            key_bytes as u64,
            self.max_key_bytes as u64,
        ) {
            let evicted = self.entries.remove(0);
            self.total_tokens = self.total_tokens.saturating_sub(evicted.tokens.len());
            self.total_key_bytes = self.total_key_bytes.saturating_sub(evicted.key_bytes);
        }
        let fingerprint = compute_prefix_fingerprints(effort, turns)
            .last()
            .copied()
            .unwrap_or(0);
        self.total_tokens += tokens.len();
        self.total_key_bytes += key_bytes;
        self.entries.push(PrefixTokenCacheEntry {
            effort: effort_owned,
            cache_salt_tag,
            turns: owned_turns,
            tokens: tokens.to_vec(),
            key_bytes,
            fingerprint,
        });
        true
    }

    /// Inserts `(effort, plain_turns) -> tokens` into the bounded LRU cache.
    pub fn insert(&mut self, effort: &str, turns: &[(&str, &str)], tokens: &[u32]) {
        let structured: Vec<crate::serving::ChatTurnRef<'_>> = turns
            .iter()
            .map(|&(role, content)| crate::serving::ChatTurnRef {
                role,
                content,
                tool_calls: &[],
                reasoning_content: "",
            })
            .collect();
        let _ = self.insert_structured(effort, &structured, tokens);
    }
}

#[cfg(test)]
#[path = "qwen_bpe_tests.rs"]
mod qwen_bpe_tests_host;
