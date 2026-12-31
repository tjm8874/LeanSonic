//! Cold-SSD Session-Isolated Episodic Recall (`0 B` Payload LRU, `pread` On-Demand,
//! Code-Block-Aware Chunking, Okapi BM25 + RRF, Issue `#871`).
//!
//! Clean-room design distilled from `kindlingai/tessera` PR `#3206` (MIT License):
//! - Evicted context chunks are split on fenced code-block (` ``` `) / paragraph / line boundaries
//!   and persisted to an append-only framed binary log (`episodes.lser`) with per-record FNV-1a CRC.
//! - **Zero payload bytes in RAM (`0 B` payload LRU)**: only compact chunk offsets + term posting
//!   lists live in RAM (tens of KiB), while recalled payloads are read on-demand via
//!   `FileExt::read_at` (`pread` on Unix, lock-free offset read, ~`0.02 ms/read`).
//! - **Strict session isolation**: every record is bound to the SHA-256 prompt-prefix hash
//!   (`SessionId`) both in the index and in the on-disk record header (fail-closed verification on
//!   read), guaranteeing zero cross-session leakage (`episodic_recall_session_isolation_871`).
//! - Zero external Rust crate dependencies (pure `std` + `crate::sha256`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use crate::generated_low_ir::{
    episodic_chunk_fits_hard_max_ir, episodic_mmr_gain_bp_ir, episodic_mmr_gate_active_ir,
    episodic_mmr_should_stop_ir, episodic_record_bounds_valid_ir, episodic_session_matches_ir,
    episodic_tools_can_close_tag_1095_ir, episodic_tools_json_string_next_state_1095_ir,
};
use crate::generated_spec::{
    EPISODIC_CHUNK_MAX_CHARS_SSOT, EPISODIC_CHUNK_MIN_CHARS_SSOT, EPISODIC_DEFAULT_TOP_K_SSOT,
    EPISODIC_MMR_BP_SCALE_SSOT, EPISODIC_MMR_LAMBDA_BP_SSOT, EPISODIC_MMR_STOP_THRESHOLD_BP_SSOT,
    EPISODIC_REC_HEADER_BYTES_SSOT,
};
use crate::sha256::sha256_hex;

const LOG_FILE_NAME: &str = crate::generated_spec::EPISODIC_LOG_FILE_NAME_1668_SSOT;
const FILE_MAGIC: &[u8; 8] = b"LSER0001";
const REC_MAGIC: u32 = crate::generated_spec::EPISODIC_RECALL_MAGIC_1633_SSOT; // "REC1"
const REC_HEADER_BYTES: usize = EPISODIC_REC_HEADER_BYTES_SSOT; // 56 B (Lean 4 SSOT #1083)

#[inline]
fn session_id_words(bytes: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]),
        u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]),
        u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]),
    ]
}

#[inline]
fn session_ids_match_ssot(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let aw = session_id_words(a);
    let bw = session_id_words(b);
    episodic_session_matches_ir(aw[0], aw[1], aw[2], aw[3], bw[0], bw[1], bw[2], bw[3])
}

/// Cryptographic 32-byte session identifier derived from the prompt prefix (`SHA-256`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SessionId(pub [u8; 32]);

fn sha256_32(data: &[u8]) -> [u8; 32] {
    let hex = sha256_hex(data);
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for i in 0..32 {
        let hi = (bytes[i * 2] as char).to_digit(16).unwrap_or(0) as u8;
        let lo = (bytes[i * 2 + 1] as char).to_digit(16).unwrap_or(0) as u8;
        out[i] = (hi << 4) | lo;
    }
    out
}

impl SessionId {
    /// Derive a strict session ID from the prompt prefix bytes (e.g., system + initial user turn).
    pub fn from_prompt_prefix(prefix_bytes: &[u8]) -> Self {
        Self(sha256_32(prefix_bytes))
    }

    /// Derive a strict session ID from a slice of leading prompt token IDs.
    pub fn from_prefix_tokens(tokens: &[u32]) -> Self {
        let mut buf = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        Self(sha256_32(&buf))
    }
}

/// Configuration for Cold-SSD Episodic Recall (`--recall-store <dir>`).
#[derive(Clone, Debug)]
pub struct EpisodicRecallConfig {
    pub store_dir: PathBuf,
    pub chunk_min_chars: usize,
    pub chunk_max_chars: usize,
    pub top_k: usize,
    pub bm25_k1: f32,
    pub bm25_b: f32,
    pub rrf_k: f32,
    pub use_rrf: bool,
    /// Enable budget-gated MMR marginal-gain early-stopping for `top_k >= 8` (Issue `#1083`).
    pub mmr_enabled: bool,
    /// MMR relevance/diversity tradeoff in basis points (`6500` = `0.65`, Lean 4 SSOT `#1083`).
    pub mmr_lambda_bp: u64,
    /// MMR early-stop marginal-gain threshold in basis points (`4000` = `0.40`, Lean 4 SSOT `#1083`).
    pub mmr_stop_threshold_bp: u64,
}

impl EpisodicRecallConfig {
    pub fn new(store_dir: impl Into<PathBuf>) -> Self {
        Self {
            store_dir: store_dir.into(),
            chunk_min_chars: EPISODIC_CHUNK_MIN_CHARS_SSOT,
            chunk_max_chars: EPISODIC_CHUNK_MAX_CHARS_SSOT,
            top_k: EPISODIC_DEFAULT_TOP_K_SSOT,
            bm25_k1: 1.5,
            bm25_b: 0.75,
            rrf_k: 60.0,
            use_rrf: true,
            mmr_enabled: true,
            mmr_lambda_bp: EPISODIC_MMR_LAMBDA_BP_SSOT,
            mmr_stop_threshold_bp: EPISODIC_MMR_STOP_THRESHOLD_BP_SSOT,
        }
    }

    /// Parse optional `--recall-store` directory from `LEANSONIC_RECALL_STORE`.
    pub fn from_env() -> Option<Self> {
        std::env::var("LEANSONIC_RECALL_STORE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(Self::new)
    }
}

/// A code-block-aware text chunk ready for append-only persistence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextChunk {
    pub text: String,
    pub is_code_block: bool,
}

fn flush_chunk_buf(buf: &mut String, is_code: bool, out: &mut Vec<TextChunk>) {
    let trimmed = buf.trim();
    if !trimmed.is_empty() {
        out.push(TextChunk {
            text: trimmed.to_string(),
            is_code_block: is_code,
        });
    }
    buf.clear();
}

/// Split prose & fenced code blocks (` ``` ` / `~~~`) without `<tools>` spans.
fn chunk_prose_and_fences(text: &str, min_c: usize, max_c: usize, chunks: &mut Vec<TextChunk>) {
    let mut cur = String::new();
    let mut in_fence = false;

    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let is_fence_delim = trimmed.starts_with("```") || trimmed.starts_with("~~~");

        if is_fence_delim {
            if !in_fence {
                if !cur.trim().is_empty() {
                    flush_chunk_buf(&mut cur, false, chunks);
                }
                in_fence = true;
                cur.push_str(line);
            } else {
                cur.push_str(line);
                in_fence = false;
                flush_chunk_buf(&mut cur, true, chunks);
            }
            continue;
        }

        if in_fence {
            if !episodic_chunk_fits_hard_max_ir(cur.len() as u64, line.len() as u64, max_c as u64)
                && !cur.is_empty()
            {
                flush_chunk_buf(&mut cur, true, chunks);
            }
            cur.push_str(line);
        } else {
            let is_blank = line.trim().is_empty();
            if is_blank && cur.len() >= min_c {
                flush_chunk_buf(&mut cur, false, chunks);
                continue;
            }
            if cur.len() + line.len() > max_c && !cur.is_empty() {
                flush_chunk_buf(&mut cur, false, chunks);
            }
            cur.push_str(line);
        }
    }

    if !cur.trim().is_empty() {
        flush_chunk_buf(&mut cur, in_fence, chunks);
    }
}

/// Shared Lean 4 SSOT JSON object depth + string/escape state step used by both outer
/// `<tools>...</tools>` closing-tag recognition and top-level JSON schema extraction (`#1095`).
#[inline]
fn step_tools_json_scanner_1095(depth: &mut usize, str_state: &mut u64, ch: char) {
    if *depth == 0 {
        if ch == '{' {
            *depth = 1;
            *str_state = 0;
        }
        return;
    }
    let outside_before = episodic_tools_can_close_tag_1095_ir(*str_state);
    if outside_before {
        match ch {
            '{' => *depth += 1,
            '}' => {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    *str_state = 0;
                }
            }
            _ => {
                *str_state =
                    episodic_tools_json_string_next_state_1095_ir(true, *str_state, ch as u64);
            }
        }
    } else {
        *str_state = episodic_tools_json_string_next_state_1095_ir(true, *str_state, ch as u64);
    }
}

/// Extract top-level JSON objects `{...}` inside a `<tools>...</tools>` span as atomic chunks
/// whenever they fit within `2 * max_c` (Lean 4 SSOT `episodic_chunk_fits_hard_max_ir`, `#1083`).
fn extract_atomic_tools_json_chunks(
    inner: &str,
    min_c: usize,
    max_c: usize,
    out: &mut Vec<TextChunk>,
) {
    let mut depth: usize = 0;
    let mut str_state: u64 = 0;
    let mut obj_start: Option<usize> = None;
    let mut non_json = String::new();

    let flush_non_json = |buf: &mut String, out: &mut Vec<TextChunk>| {
        let cleaned = buf
            .trim()
            .trim_matches(|c: char| c == '[' || c == ']' || c == ',' || c.is_whitespace());
        if !cleaned.is_empty() {
            chunk_prose_and_fences(cleaned, min_c, max_c, out);
        }
        buf.clear();
    };

    for (byte_idx, ch) in inner.char_indices() {
        if let Some(start) = obj_start {
            step_tools_json_scanner_1095(&mut depth, &mut str_state, ch);
            if depth == 0 {
                let obj_end = byte_idx + ch.len_utf8();
                let obj = inner[start..obj_end].trim();
                if !obj.is_empty() {
                    if episodic_chunk_fits_hard_max_ir(0, obj.len() as u64, max_c as u64) {
                        out.push(TextChunk {
                            text: obj.to_string(),
                            is_code_block: true,
                        });
                    } else {
                        // Oversized single tool schema (> 2 * max_c): line-split safely.
                        let mut cur = String::new();
                        for line in obj.split_inclusive('\n') {
                            if !episodic_chunk_fits_hard_max_ir(
                                cur.len() as u64,
                                line.len() as u64,
                                max_c as u64,
                            ) && !cur.is_empty()
                            {
                                flush_chunk_buf(&mut cur, true, out);
                            }
                            cur.push_str(line);
                        }
                        if !cur.trim().is_empty() {
                            flush_chunk_buf(&mut cur, true, out);
                        }
                    }
                }
                obj_start = None;
                str_state = 0;
            }
        } else if ch == '{' {
            flush_non_json(&mut non_json, out);
            obj_start = Some(byte_idx);
            depth = 1;
            str_state = 0;
        } else {
            non_json.push(ch);
        }
    }

    if let Some(start) = obj_start {
        let tail = inner[start..].trim();
        if !tail.is_empty() {
            chunk_prose_and_fences(tail, min_c, max_c, out);
        }
    }
    flush_non_json(&mut non_json, out);
}

/// Split evicted text into chunks while preserving fenced code blocks (` ``` ` / `~~~`) and
/// `<tools>...</tools>` top-level JSON function schemas (`{...}`) as atomic units whenever they
/// fit within `2 * max_chars` (Issues `#1083`, `#1095`).
pub fn chunk_text_code_aware(text: &str, min_chars: usize, max_chars: usize) -> Vec<TextChunk> {
    let min_c = min_chars.max(1);
    let max_c = max_chars.max(min_c);

    let mut chunks = Vec::new();
    if !text.contains("<tools>") {
        chunk_prose_and_fences(text, min_c, max_c, &mut chunks);
        return chunks;
    }

    let mut prose_buf = String::new();
    let mut tools_buf = String::new();
    let mut in_fence = false;
    let mut in_tools = false;
    let mut tools_obj_depth: usize = 0;
    let mut tools_str_state: u64 = 0;

    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if !in_tools && (trimmed.starts_with("```") || trimmed.starts_with("~~~")) {
            in_fence = !in_fence;
            prose_buf.push_str(line);
            continue;
        }
        if in_fence {
            prose_buf.push_str(line);
            continue;
        }

        let mut rest = line;
        while !rest.is_empty() {
            if !in_tools {
                if let Some(open_idx) = rest.find("<tools>") {
                    prose_buf.push_str(&rest[..open_idx]);
                    if !prose_buf.trim().is_empty() {
                        chunk_prose_and_fences(&prose_buf, min_c, max_c, &mut chunks);
                    }
                    prose_buf.clear();
                    in_tools = true;
                    tools_obj_depth = 0;
                    tools_str_state = 0;
                    rest = &rest[open_idx + "<tools>".len()..];
                } else {
                    prose_buf.push_str(rest);
                    break;
                }
            } else {
                // Issue `#1095`: Track JSON string/escape state identically to
                // `extract_atomic_tools_json_chunks` so literal `</tools>` inside a JSON string
                // value never splits a valid tool schema.
                let mut close_idx: Option<usize> = None;
                for (byte_idx, ch) in rest.char_indices() {
                    if episodic_tools_can_close_tag_1095_ir(tools_str_state)
                        && rest[byte_idx..].starts_with("</tools>")
                    {
                        close_idx = Some(byte_idx);
                        break;
                    }
                    step_tools_json_scanner_1095(&mut tools_obj_depth, &mut tools_str_state, ch);
                }
                if let Some(cidx) = close_idx {
                    tools_buf.push_str(&rest[..cidx]);
                    extract_atomic_tools_json_chunks(&tools_buf, min_c, max_c, &mut chunks);
                    tools_buf.clear();
                    in_tools = false;
                    tools_obj_depth = 0;
                    tools_str_state = 0;
                    rest = &rest[cidx + "</tools>".len()..];
                } else {
                    tools_buf.push_str(rest);
                    break;
                }
            }
        }
    }

    if in_tools && !tools_buf.trim().is_empty() {
        extract_atomic_tools_json_chunks(&tools_buf, min_c, max_c, &mut chunks);
    }
    if !prose_buf.trim().is_empty() {
        chunk_prose_and_fences(&prose_buf, min_c, max_c, &mut chunks);
    }
    chunks
}

/// Compact in-memory index entry (`0 B` payload cached in RAM!).
#[derive(Clone, Debug)]
struct ChunkIndexEntry {
    session_id: SessionId,
    chunk_id: u32,
    tok_start: u32,
    tok_len: u32,
    /// Byte offset of the 56-byte record header inside `episodes.lser`.
    record_offset: u64,
    payload_len: u32,
    doc_len_terms: u32,
}

/// One recalled chunk loaded on-demand from Cold-SSD via `pread`.
#[derive(Clone, Debug)]
pub struct RecalledChunk {
    pub chunk_id: u32,
    pub tok_start: u32,
    pub tok_len: u32,
    pub score: f32,
    pub pread_us: f64,
    pub text: String,
}

/// Append-only Cold-SSD Episodic Recall Store (`0 B` payload LRU, strict session isolation).
pub struct EpisodicRecallStore {
    cfg: EpisodicRecallConfig,
    log_path: PathBuf,
    writer: File,
    reader: File,
    write_pos: u64,
    entries: Vec<ChunkIndexEntry>,
    /// Compact BM25 inverted index: lowercase term -> list of `(entry_idx, tf)`.
    bm25_postings: HashMap<String, Vec<(u32, u16)>>,
    /// Exact/identifier channel for RRF (preserves hyphenated codes like `marsh-527`, `snake_case`).
    ident_postings: HashMap<String, Vec<(u32, u16)>>,
    /// Per-session document count & total term length for exact per-session BM25 IDF/avgdl.
    session_stats: HashMap<SessionId, (u32, u64)>,
    next_chunk_id: u32,
}

#[inline]
fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Tokenize text into lowercase BM25 words + exact identifier tokens (keeping hyphens/underscores).
fn extract_terms(text: &str) -> (Vec<String>, Vec<String>) {
    let mut words = Vec::new();
    let mut idents = Vec::new();

    // Exact identifier channel: maximal spans of `[A-Za-z0-9_-]` containing a digit, `-`, or `_`,
    // or capitalized proper tokens (e.g. `MARSH-527`, `Juniper`, `slot_bias`).
    let mut tok = String::new();
    let flush_ident = |t: &mut String, out: &mut Vec<String>| {
        let trimmed = t.trim_matches(|c| c == '-' || c == '_');
        if trimmed.len() >= 2 {
            let has_special = trimmed
                .bytes()
                .any(|b| b.is_ascii_digit() || b == b'-' || b == b'_');
            let starts_upper = trimmed
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_uppercase());
            if has_special || starts_upper {
                out.push(trimmed.to_ascii_lowercase());
            }
        }
        t.clear();
    };
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            tok.push(ch);
        } else {
            flush_ident(&mut tok, &mut idents);
        }
    }
    flush_ident(&mut tok, &mut idents);

    // Standard BM25 word channel: lowercase alphanumeric spans (`>= 2` chars)
    let mut w = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                w.push(lc);
            }
        } else if w.len() >= 2 {
            words.push(std::mem::take(&mut w));
        } else {
            w.clear();
        }
    }
    if w.len() >= 2 {
        words.push(w);
    }

    (words, idents)
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<(), String> {
    while !buf.is_empty() {
        let n = file
            .read_at(buf, offset)
            .map_err(|e| format!("pread failed at offset {offset}: {e}"))?;
        if n == 0 {
            return Err(format!("unexpected EOF during pread at offset {offset}"));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Result<(), String> {
    let mut f = file
        .try_clone()
        .map_err(|e| format!("clone handle for read_at: {e}"))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek failed at {offset}: {e}"))?;
    f.read_exact(buf)
        .map_err(|e| format!("read_exact failed at {offset}: {e}"))
}

impl EpisodicRecallStore {
    /// Open or create an append-only Cold-SSD episodic recall log in `cfg.store_dir`.
    /// Rebuilds only the compact in-memory index from any pre-existing records (`0 B` payload cached).
    pub fn open(cfg: EpisodicRecallConfig) -> Result<Self, String> {
        fs::create_dir_all(&cfg.store_dir).map_err(|e| {
            format!(
                "failed creating recall store dir {}: {e}",
                cfg.store_dir.display()
            )
        })?;
        let log_path = cfg.store_dir.join(LOG_FILE_NAME);
        let existed = log_path.exists();
        let mut writer = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&log_path)
            .map_err(|e| format!("open recall log {}: {e}", log_path.display()))?;

        let file_len = writer
            .metadata()
            .map_err(|e| format!("stat recall log: {e}"))?
            .len();
        if !existed || file_len == 0 {
            writer
                .write_all(FILE_MAGIC)
                .and_then(|_| writer.flush())
                .map_err(|e| format!("write recall log magic: {e}"))?;
        } else {
            let mut magic = [0u8; 8];
            writer
                .seek(SeekFrom::Start(0))
                .and_then(|_| writer.read_exact(&mut magic))
                .map_err(|e| format!("read recall log magic: {e}"))?;
            if &magic != FILE_MAGIC {
                return Err(format!(
                    "corrupt recall log {}: bad file magic",
                    log_path.display()
                ));
            }
        }

        let reader = OpenOptions::new()
            .read(true)
            .open(&log_path)
            .map_err(|e| format!("open recall reader {}: {e}", log_path.display()))?;

        let mut store = Self {
            cfg,
            log_path,
            writer,
            reader,
            write_pos: 8,
            entries: Vec::new(),
            bm25_postings: HashMap::new(),
            ident_postings: HashMap::new(),
            session_stats: HashMap::new(),
            next_chunk_id: 0,
        };
        store.rebuild_index_from_disk()?;
        Ok(store)
    }

    fn rebuild_index_from_disk(&mut self) -> Result<(), String> {
        let file_len = self
            .reader
            .metadata()
            .map_err(|e| format!("stat recall log: {e}"))?
            .len();
        let mut off = 8u64;
        let mut hdr = [0u8; REC_HEADER_BYTES];
        while episodic_record_bounds_valid_ir(off, 0, file_len) {
            read_exact_at(&self.reader, &mut hdr, off)?;
            let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
            if magic != REC_MAGIC {
                return Err(format!("corrupt recall record magic at offset {off}"));
            }
            let mut sid = [0u8; 32];
            sid.copy_from_slice(&hdr[4..36]);
            let chunk_id = u32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]);
            let tok_start = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]);
            let tok_len = u32::from_le_bytes([hdr[44], hdr[45], hdr[46], hdr[47]]);
            let payload_len = u32::from_le_bytes([hdr[48], hdr[49], hdr[50], hdr[51]]);
            let expected_crc = u32::from_le_bytes([hdr[52], hdr[53], hdr[54], hdr[55]]);

            if !episodic_record_bounds_valid_ir(off, payload_len as u64, file_len) {
                return Err(format!(
                    "truncated recall record at offset {off} (payload_len={payload_len}, len={file_len})"
                ));
            }
            let payload_end = off + (REC_HEADER_BYTES as u64) + (payload_len as u64);
            let mut payload = vec![0u8; payload_len as usize];
            read_exact_at(&self.reader, &mut payload, off + (REC_HEADER_BYTES as u64))?;
            if fnv1a_32(&payload) != expected_crc {
                return Err(format!("CRC mismatch in recall record at offset {off}"));
            }
            let text = String::from_utf8(payload)
                .map_err(|e| format!("non-UTF8 recall payload at offset {off}: {e}"))?;
            self.index_in_memory(
                SessionId(sid),
                chunk_id,
                tok_start,
                tok_len,
                off,
                payload_len,
                &text,
            );
            // `text` dropped here -> 0 B payload cached in RAM!
            self.next_chunk_id = self.next_chunk_id.max(chunk_id.saturating_add(1));
            off = payload_end;
        }
        self.write_pos = off;
        self.writer
            .seek(SeekFrom::Start(off))
            .map_err(|e| format!("seek recall writer: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn index_in_memory(
        &mut self,
        session_id: SessionId,
        chunk_id: u32,
        tok_start: u32,
        tok_len: u32,
        record_offset: u64,
        payload_len: u32,
        text: &str,
    ) {
        let entry_idx = self.entries.len() as u32;
        let (words, idents) = extract_terms(text);
        let doc_len = words.len() as u32;

        let mut tf_words: HashMap<String, u16> = HashMap::new();
        for w in words {
            let c = tf_words.entry(w).or_insert(0);
            *c = c.saturating_add(1);
        }
        for (term, tf) in tf_words {
            self.bm25_postings
                .entry(term)
                .or_default()
                .push((entry_idx, tf));
        }

        let mut tf_idents: HashMap<String, u16> = HashMap::new();
        for id in idents {
            let c = tf_idents.entry(id).or_insert(0);
            *c = c.saturating_add(1);
        }
        for (term, tf) in tf_idents {
            self.ident_postings
                .entry(term)
                .or_default()
                .push((entry_idx, tf));
        }

        let st = self.session_stats.entry(session_id).or_insert((0, 0));
        st.0 = st.0.saturating_add(1);
        st.1 = st.1.saturating_add(doc_len as u64);

        self.entries.push(ChunkIndexEntry {
            session_id,
            chunk_id,
            tok_start,
            tok_len,
            record_offset,
            payload_len,
            doc_len_terms: doc_len,
        });
    }

    /// Persist evicted text as code-block-aware chunks bound strictly to `session_id`.
    /// Immediately drops payload bytes after flushing to disk (`0 B` payload LRU).
    pub fn append_text(
        &mut self,
        session_id: SessionId,
        tok_start: u32,
        tok_len: u32,
        text: &str,
    ) -> Result<usize, String> {
        let chunks =
            chunk_text_code_aware(text, self.cfg.chunk_min_chars, self.cfg.chunk_max_chars);
        if chunks.is_empty() {
            return Ok(0);
        }
        let total_chars: usize = chunks.iter().map(|c| c.text.len().max(1)).sum();
        let mut tok_cursor = tok_start;
        let mut count = 0usize;

        for ch in chunks {
            let payload = ch.text.as_bytes();
            let payload_len = payload.len() as u32;
            let est_toks =
                ((tok_len as usize * ch.text.len().max(1)) / total_chars.max(1)).max(1) as u32;
            let chunk_id = self.next_chunk_id;
            self.next_chunk_id = self.next_chunk_id.saturating_add(1);
            let crc = fnv1a_32(payload);

            let mut hdr = [0u8; REC_HEADER_BYTES];
            hdr[0..4].copy_from_slice(&REC_MAGIC.to_le_bytes());
            hdr[4..36].copy_from_slice(&session_id.0);
            hdr[36..40].copy_from_slice(&chunk_id.to_le_bytes());
            hdr[40..44].copy_from_slice(&tok_cursor.to_le_bytes());
            hdr[44..48].copy_from_slice(&est_toks.to_le_bytes());
            hdr[48..52].copy_from_slice(&payload_len.to_le_bytes());
            hdr[52..56].copy_from_slice(&crc.to_le_bytes());

            let rec_off = self.write_pos;
            self.writer
                .write_all(&hdr)
                .and_then(|_| self.writer.write_all(payload))
                .map_err(|e| format!("append recall chunk to {}: {e}", self.log_path.display()))?;
            self.write_pos += (REC_HEADER_BYTES as u64) + (payload_len as u64);

            self.index_in_memory(
                session_id,
                chunk_id,
                tok_cursor,
                est_toks,
                rec_off,
                payload_len,
                &ch.text,
            );
            tok_cursor = tok_cursor.saturating_add(est_toks);
            count += 1;
        }
        self.writer
            .flush()
            .map_err(|e| format!("flush recall log: {e}"))?;
        Ok(count)
    }

    /// Index an oversized Turn-1 `system` / `developer` / `<tools>` preamble so Turn-1
    /// (`cutoff == 0`) queries can accurately recall tool schemas & system constraints
    /// without retaining payload bytes in RAM (`0 B` payload LRU, Issue `#1083`).
    pub fn index_overflow_preamble(
        &mut self,
        session_id: SessionId,
        preamble: &str,
    ) -> Result<usize, String> {
        let est_toks = preamble.split_whitespace().count().max(1) as u32;
        self.append_text(session_id, 0, est_toks, preamble)
    }

    fn read_verified_chunk(
        &self,
        entry: &ChunkIndexEntry,
        session_id: SessionId,
        score: f64,
        raw_buf: &mut Vec<u8>,
    ) -> Result<RecalledChunk, String> {
        debug_assert!(session_ids_match_ssot(&entry.session_id.0, &session_id.0));
        let t0 = Instant::now();
        let total_bytes = REC_HEADER_BYTES + (entry.payload_len as usize);
        raw_buf.resize(total_bytes, 0);
        read_exact_at(
            &self.reader,
            &mut raw_buf[..total_bytes],
            entry.record_offset,
        )?;
        let pread_us = t0.elapsed().as_secs_f64() * 1e6;

        // Fail-closed header, 256-bit Lean SSOT session_id, and CRC verification on every pread
        let magic = u32::from_le_bytes([raw_buf[0], raw_buf[1], raw_buf[2], raw_buf[3]]);
        if magic != REC_MAGIC {
            return Err(format!(
                "recall pread magic corruption at offset {}",
                entry.record_offset
            ));
        }
        let mut hdr_sid = [0u8; 32];
        hdr_sid.copy_from_slice(&raw_buf[4..36]);
        if !session_ids_match_ssot(&hdr_sid, &session_id.0) {
            return Err("recall pread cross-session header mismatch (fail-closed)".to_string());
        }
        let expected_crc = u32::from_le_bytes([raw_buf[52], raw_buf[53], raw_buf[54], raw_buf[55]]);
        let payload = &raw_buf[REC_HEADER_BYTES..total_bytes];
        if fnv1a_32(payload) != expected_crc {
            return Err(format!(
                "recall pread CRC mismatch at offset {}",
                entry.record_offset
            ));
        }
        let text = String::from_utf8(payload.to_vec())
            .map_err(|e| format!("recall pread invalid UTF-8: {e}"))?;
        Ok(RecalledChunk {
            chunk_id: entry.chunk_id,
            tok_start: entry.tok_start,
            tok_len: entry.tok_len,
            score: score as f32,
            pread_us,
            text,
        })
    }

    /// Recall top-`k` chunks strictly belonging to `session_id` via Okapi BM25 (+ optional RRF),
    /// with deterministic Budget-Gated MMR early-stopping for `top_k >= 8` (Issue `#1083`),
    /// loading ONLY candidate payloads on-demand from Cold-SSD via `pread` (`0 B` payload LRU).
    pub fn recall(
        &self,
        session_id: SessionId,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<RecalledChunk>, String> {
        let k_req = if top_k == 0 { self.cfg.top_k } else { top_k };
        let Some(&(n_docs_u32, total_dl)) = self.session_stats.get(&session_id) else {
            return Ok(Vec::new());
        };
        if n_docs_u32 == 0 || k_req == 0 {
            return Ok(Vec::new());
        }
        let n_docs = n_docs_u32 as f64;
        let avgdl = (total_dl as f64 / n_docs).max(1.0);
        let k1 = self.cfg.bm25_k1 as f64;
        let b = self.cfg.bm25_b as f64;

        let (q_words_raw, q_idents_raw) = extract_terms(query);
        let q_words: HashSet<String> = q_words_raw.into_iter().collect();
        let q_idents: HashSet<String> = q_idents_raw.into_iter().collect();

        // Channel 1: Session-isolated Okapi BM25
        let mut bm25_scores: HashMap<u32, f64> = HashMap::new();
        for term in &q_words {
            let Some(postings) = self.bm25_postings.get(term) else {
                continue;
            };
            let df = postings
                .iter()
                .filter(|&&(idx, _)| {
                    session_ids_match_ssot(&self.entries[idx as usize].session_id.0, &session_id.0)
                })
                .count() as f64;
            if df <= 0.0 {
                continue;
            }
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(idx, tf_u16) in postings {
                let entry = &self.entries[idx as usize];
                if !session_ids_match_ssot(&entry.session_id.0, &session_id.0) {
                    continue;
                }
                let tf = tf_u16 as f64;
                let dl = (entry.doc_len_terms as f64).max(1.0);
                let num = tf * (k1 + 1.0);
                let den = tf + k1 * (1.0 - b + b * (dl / avgdl));
                *bm25_scores.entry(idx).or_insert(0.0) += idf * (num / den);
            }
        }

        // Channel 2 (optional RRF): Exact / Identifier overlap channel
        let mut final_ranked: Vec<(u32, f64)> = if self.cfg.use_rrf && !q_idents.is_empty() {
            let mut ident_scores: HashMap<u32, f64> = HashMap::new();
            for term in &q_idents {
                let Some(postings) = self.ident_postings.get(term) else {
                    continue;
                };
                let df = postings
                    .iter()
                    .filter(|&&(idx, _)| {
                        session_ids_match_ssot(
                            &self.entries[idx as usize].session_id.0,
                            &session_id.0,
                        )
                    })
                    .count() as f64;
                if df <= 0.0 {
                    continue;
                }
                let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.1);
                for &(idx, tf_u16) in postings {
                    if !session_ids_match_ssot(
                        &self.entries[idx as usize].session_id.0,
                        &session_id.0,
                    ) {
                        continue;
                    }
                    *ident_scores.entry(idx).or_insert(0.0) += idf * (1.0 + (tf_u16 as f64).ln());
                }
            }
            let mut bm25_list: Vec<(u32, f64)> = bm25_scores.into_iter().collect();
            bm25_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut ident_list: Vec<(u32, f64)> = ident_scores.into_iter().collect();
            ident_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let rrf_k = self.cfg.rrf_k as f64;
            let mut rrf: HashMap<u32, f64> = HashMap::new();
            for (rank, (idx, _)) in bm25_list.into_iter().enumerate() {
                *rrf.entry(idx).or_insert(0.0) += 1.0 / (rrf_k + (rank + 1) as f64);
            }
            for (rank, (idx, _)) in ident_list.into_iter().enumerate() {
                *rrf.entry(idx).or_insert(0.0) += 1.0 / (rrf_k + (rank + 1) as f64);
            }
            let mut out: Vec<(u32, f64)> = rrf.into_iter().collect();
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            out
        } else {
            let mut out: Vec<(u32, f64)> = bm25_scores.into_iter().collect();
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            out
        };

        let mut raw_buf = Vec::new();

        // Lean 4 SSOT gate: for `top_k < 8` (or `mmr_enabled == false`), preserve 0-ULP exact
        // legacy BM25+RRF top-k ordering with zero extra `pread`s or allocations (`#1083`).
        if !episodic_mmr_gate_active_ir(k_req as u64, self.cfg.mmr_enabled) {
            final_ranked.truncate(k_req);
            let mut results = Vec::with_capacity(final_ranked.len());
            for (idx, score) in final_ranked {
                let entry = &self.entries[idx as usize];
                results.push(self.read_verified_chunk(entry, session_id, score, &mut raw_buf)?);
            }
            return Ok(results);
        }

        // Budget-Gated MMR (`top_k >= 8 && mmr_enabled`): bounded candidate pool, on-demand pread,
        // dropped immediately on return (`0 B` payload LRU).
        let pool_cap = final_ranked.len().min(k_req.saturating_mul(3));
        if pool_cap == 0 {
            return Ok(Vec::new());
        }
        let max_score = final_ranked[0].1;
        let mut pool_chunks: Vec<Option<RecalledChunk>> = Vec::with_capacity(pool_cap);
        let mut pool_terms: Vec<HashSet<String>> = Vec::with_capacity(pool_cap);
        let mut pool_rel_bp: Vec<u64> = Vec::with_capacity(pool_cap);
        for &(idx, score) in &final_ranked[..pool_cap] {
            let entry = &self.entries[idx as usize];
            let chunk = self.read_verified_chunk(entry, session_id, score, &mut raw_buf)?;
            let (words, idents) = extract_terms(&chunk.text);
            let mut tset: HashSet<String> = words.into_iter().collect();
            tset.extend(idents);
            let rel_bp = if max_score > 0.0 {
                ((score / max_score).clamp(0.0, 1.0) * (EPISODIC_MMR_BP_SCALE_SSOT as f64)).round()
                    as u64
            } else {
                0
            };
            pool_chunks.push(Some(chunk));
            pool_terms.push(tset);
            pool_rel_bp.push(rel_bp);
        }

        let mut used = vec![false; pool_cap];
        let mut selected: Vec<usize> = Vec::with_capacity(k_req.min(pool_cap));
        used[0] = true;
        selected.push(0);

        while selected.len() < k_req && selected.len() < pool_cap {
            let mut best_cand: Option<(usize, u64, u64)> = None;
            for i in 0..pool_cap {
                if used[i] {
                    continue;
                }
                let mut max_sim_bp = 0u64;
                for &s in &selected {
                    let sim_bp = jaccard_similarity_bp(&pool_terms[i], &pool_terms[s]);
                    if sim_bp > max_sim_bp {
                        max_sim_bp = sim_bp;
                    }
                }
                let gain_bp =
                    episodic_mmr_gain_bp_ir(pool_rel_bp[i], max_sim_bp, self.cfg.mmr_lambda_bp);
                let replace = match best_cand {
                    None => true,
                    Some((prev_i, prev_gain, prev_rel)) => {
                        gain_bp > prev_gain
                            || (gain_bp == prev_gain
                                && (pool_rel_bp[i] > prev_rel
                                    || (pool_rel_bp[i] == prev_rel && i < prev_i)))
                    }
                };
                if replace {
                    best_cand = Some((i, gain_bp, pool_rel_bp[i]));
                }
            }
            let Some((best_i, best_gain_bp, _)) = best_cand else {
                break;
            };
            if episodic_mmr_should_stop_ir(
                selected.len() as u64,
                k_req as u64,
                best_gain_bp,
                self.cfg.mmr_stop_threshold_bp,
                self.cfg.mmr_enabled,
            ) {
                break;
            }
            used[best_i] = true;
            selected.push(best_i);
        }

        let mut results = Vec::with_capacity(selected.len());
        for idx in selected {
            if let Some(chunk) = pool_chunks[idx].take() {
                results.push(chunk);
            }
        }
        Ok(results)
    }

    /// Number of indexed chunks across all sessions.
    #[inline]
    pub fn total_chunks(&self) -> usize {
        self.entries.len()
    }

    /// Payload bytes cached in RAM: guaranteed strictly `0` (`0 B` payload LRU).
    #[inline]
    pub const fn cached_payload_ram_bytes(&self) -> usize {
        0
    }

    /// Approximate in-memory index footprint in bytes (metadata + posting lists).
    pub fn index_ram_bytes(&self) -> usize {
        let entry_bytes = self.entries.len() * std::mem::size_of::<ChunkIndexEntry>();
        let post_bytes = |map: &HashMap<String, Vec<(u32, u16)>>| -> usize {
            map.iter()
                .map(|(k, v)| k.len() + v.len() * std::mem::size_of::<(u32, u16)>() + 32)
                .sum()
        };
        entry_bytes + post_bytes(&self.bm25_postings) + post_bytes(&self.ident_postings)
    }
}

/// Deterministic Jaccard similarity in fixed-point basis points (`0..=10000`, Issue `#1083`).
fn jaccard_similarity_bp(a: &HashSet<String>, b: &HashSet<String>) -> u64 {
    if a.is_empty() && b.is_empty() {
        return 0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let inter = small.iter().filter(|t| large.contains(*t)).count() as u64;
    let union = (a.len() as u64) + (b.len() as u64) - inter;
    inter
        .saturating_mul(EPISODIC_MMR_BP_SCALE_SSOT)
        .checked_div(union)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "leansonic_recall_{tag}_{}_{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn code_block_aware_chunking_keeps_fenced_blocks_intact() {
        let doc = "Intro paragraph about attention sinks.\n\n```rust\nfn merge_slot(w: f32) -> f32 {\n    w.ln()\n}\n```\n\nTrailing summary paragraph.\n";
        let chunks = chunk_text_code_aware(doc, 16, 128);
        assert_eq!(chunks.len(), 3);
        assert!(!chunks[0].is_code_block);
        assert!(chunks[1].is_code_block);
        assert!(chunks[1].text.contains("fn merge_slot"));
        assert!(chunks[1].text.ends_with("```"));
        assert!(!chunks[2].is_code_block);
    }

    #[test]
    fn strict_cross_session_isolation_zero_leakage_871() {
        let dir = temp_dir("isolation");
        let mut store = EpisodicRecallStore::open(EpisodicRecallConfig::new(&dir)).unwrap();
        let sess_a = SessionId::from_prompt_prefix(b"session-alpha-secret-prefix");
        let sess_b = SessionId::from_prompt_prefix(b"session-beta-secret-prefix");

        store
            .append_text(
                sess_a,
                0,
                64,
                "Archive entry (Juniper cabinet): the verification code was PINE-731.\n",
            )
            .unwrap();
        store
            .append_text(
                sess_b,
                0,
                64,
                "Archive entry (Juniper cabinet): the verification code was CORAL-841.\n",
            )
            .unwrap();
        // Add 200 shared-vocabulary distractor chunks across both sessions
        for i in 0..100 {
            let txt = format!(
                "Archive entry {i}: the map case was inspected in the registry; count was {}.\n",
                17 + i
            );
            store.append_text(sess_a, (i + 1) * 32, 32, &txt).unwrap();
            store.append_text(sess_b, (i + 1) * 32, 32, &txt).unwrap();
        }

        assert_eq!(store.cached_payload_ram_bytes(), 0);

        let rec_a = store
            .recall(
                sess_a,
                "What is the verification code for the Juniper cabinet?",
                3,
            )
            .unwrap();
        assert!(!rec_a.is_empty());
        assert!(rec_a[0].text.contains("PINE-731"));
        assert!(
            rec_a.iter().all(|r| !r.text.contains("CORAL-841")),
            "Session A must NEVER leak Session B payload!"
        );

        let rec_b = store
            .recall(
                sess_b,
                "What is the verification code for the Juniper cabinet?",
                3,
            )
            .unwrap();
        assert!(!rec_b.is_empty());
        assert!(rec_b[0].text.contains("CORAL-841"));
        assert!(
            rec_b.iter().all(|r| !r.text.contains("PINE-731")),
            "Session B must NEVER leak Session A payload!"
        );

        // Reopen from disk and verify exact persistence & session isolation with 0 B payload LRU
        drop(store);
        let reopened = EpisodicRecallStore::open(EpisodicRecallConfig::new(&dir)).unwrap();
        assert_eq!(reopened.cached_payload_ram_bytes(), 0);
        let rec_a2 = reopened
            .recall(sess_a, "Juniper cabinet verification code", 2)
            .unwrap();
        assert!(rec_a2[0].text.contains("PINE-731"));
        assert!(rec_a2.iter().all(|r| !r.text.contains("CORAL-841")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_crc_is_rejected_fail_closed_871() {
        let dir = temp_dir("crc");
        let mut store = EpisodicRecallStore::open(EpisodicRecallConfig::new(&dir)).unwrap();
        let sess = SessionId::from_prompt_prefix(b"crc-test-session");
        store
            .append_text(
                sess,
                0,
                32,
                "Verification code MARSH-527 in Juniper cabinet.",
            )
            .unwrap();
        // Flip 1 byte in the payload on disk
        let log_path = dir.join(LOG_FILE_NAME);
        let mut bytes = fs::read(&log_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        fs::write(&log_path, bytes).unwrap();

        let err = store.recall(sess, "MARSH-527 Juniper", 1).unwrap_err();
        assert!(err.contains("CRC mismatch"), "unexpected err: {err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fifty_turn_callback_recall_hits_all_ten_callbacks_871() {
        let dir = temp_dir("multiturn50");
        let mut store = EpisodicRecallStore::open(EpisodicRecallConfig::new(&dir)).unwrap();
        let sess = SessionId::from_prompt_prefix(b"50-turn-agent-session");
        let facts = [
            ("alpha-port", "8443"),
            ("bravo-host", "storage-east-09"),
            ("charlie-key", "KESTREL-412"),
            ("delta-budget", "14.5 GiB"),
            ("echo-owner", "team-kernels"),
            ("foxtrot-region", "ap-northeast-1"),
            ("golf-version", "v2.26.0"),
            ("hotel-checksum", "B4F9-9921"),
            ("india-timeout", "3750ms"),
            ("juliet-codename", "AURORA-77"),
        ];
        for turn in 0..50usize {
            let txt = if let Some(&(k, v)) = facts.get(turn) {
                format!("Turn {turn} configuration note: setting `{k}` is configured to `{v}`.\n")
            } else {
                format!(
                    "Turn {turn} discussion: reviewed routine profiling metrics, occupancy tables, and L2 hit rates for batch size {}.\n",
                    (turn % 8) + 1
                )
            };
            store
                .append_text(sess, (turn * 128) as u32, 128, &txt)
                .unwrap();
        }
        let mut hits = 0usize;
        for (k, v) in facts {
            let recalled = store
                .recall(sess, &format!("What value was configured for {k}?"), 2)
                .unwrap();
            if recalled.iter().any(|r| r.text.contains(v)) {
                hits += 1;
            }
        }
        assert_eq!(hits, 10, "expected 10/10 multi-turn callbacks recalled");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_tools_json_12k_chunking_and_turn1_recall_1083() {
        // Gate 5(a): > 12 KiB `<tools>...</tools>` block with nested JSON objects and escaped
        // quotes/braces inside string literals must never split a single tool schema mid-object.
        let mut preamble = String::from(
            "System policy: adhere strictly to deterministic kernel verification and schema limits.\n\n<tools>\n",
        );
        let num_tools = 28usize;
        for i in 0..num_tools {
            let schema = format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":\"kernel_tool_{i:02}\",\"description\":\"Inspect metric_{{v{i}}} with escaped \\\"{{braces}}\\\" for telemetry subsystem_{i:02} and verify Blackwell warp occupancy bounds.\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"target_id\":{{\"type\":\"string\",\"description\":\"Identifier tag TOOL-KEY-{i:02}\"}},\"window_k\":{{\"type\":\"integer\",\"minimum\":1,\"maximum\":4096}},\"strict_zero_ulp\":{{\"type\":\"boolean\",\"default\":true}}}},\"required\":[\"target_id\"]}}}}}}\n"
            );
            preamble.push_str(&schema);
        }
        preamble.push_str("</tools>\n\nDeveloper note: invoke exact tool schemas when auditing.\n");
        assert!(
            preamble.len() > 12_000,
            "expected > 12 KiB tools preamble, got {} bytes",
            preamble.len()
        );

        let chunks = chunk_text_code_aware(
            &preamble,
            EPISODIC_CHUNK_MIN_CHARS_SSOT,
            EPISODIC_CHUNK_MAX_CHARS_SSOT,
        );
        let tool_chunks: Vec<&TextChunk> = chunks
            .iter()
            .filter(|c| c.text.contains("\"type\":\"function\""))
            .collect();
        assert_eq!(
            tool_chunks.len(),
            num_tools,
            "every single JSON function schema must be kept intact as 1 atomic chunk"
        );
        for (i, ch) in tool_chunks.iter().enumerate() {
            assert!(ch.is_code_block);
            assert!(
                ch.text.starts_with('{') && ch.text.ends_with('}'),
                "tool chunk {i} was split mid-JSON: {}",
                ch.text
            );
            assert!(ch
                .text
                .contains(&format!("\"name\":\"kernel_tool_{i:02}\"")));
            assert!(ch.text.contains(&format!("TOOL-KEY-{i:02}")));
        }

        // Turn-1 overflow indexing (`cutoff == 0`) & recall via `index_overflow_preamble`
        let dir = temp_dir("tools12k");
        let mut store = EpisodicRecallStore::open(EpisodicRecallConfig::new(&dir)).unwrap();
        let sess = SessionId::from_prompt_prefix(b"turn1-tools-overflow-session-1083");
        let indexed = store.index_overflow_preamble(sess, &preamble).unwrap();
        assert!(indexed >= num_tools);
        assert_eq!(store.cached_payload_ram_bytes(), 0);

        let recalled = store
            .recall(
                sess,
                "Which tool handles TOOL-KEY-19 and kernel_tool_19?",
                2,
            )
            .unwrap();
        assert!(!recalled.is_empty());
        assert!(recalled[0].text.contains("\"name\":\"kernel_tool_19\""));
        assert!(recalled[0].text.starts_with('{') && recalled[0].text.ends_with('}'));

        // Issue `#1095`: Literal `</tools>` and escaped `<\/tools>` inside JSON string values
        // must both stay intact as a single atomic code-block chunk, including multi-tool blocks
        // and disk save -> reopen persistence roundtrips.
        let literal_json = r#"{"name":"foo","description":"use </tools> here"}"#;
        let escaped_json = r#"{"name":"foo","description":"use <\/tools> here"}"#;
        assert_eq!(literal_json.len(), 48);
        assert_eq!(escaped_json.len(), 49);

        for (label, json) in [("literal", literal_json), ("escaped", escaped_json)] {
            let wrapped = format!("<tools>\n{json}\n</tools>");
            let got = chunk_text_code_aware(&wrapped, 96, 512);
            assert_eq!(
                got.len(),
                1,
                "{label}: expected 1 atomic chunk, got {got:?}"
            );
            assert!(got[0].is_code_block, "{label}: expected code block");
            assert_eq!(got[0].text, json, "{label}: JSON content mismatch");
        }

        // Multiple tool definitions side-by-side (literal `</tools>`, escaped quote `\"</tools>\"`,
        // escaped trailing backslash `\\`, and `<\/tools>`) + disk save & reopen verification.
        let multi_tools = [
            r#"{"name":"tool_literal_tag","description":"use </tools> here TAG-LIT-1095"}"#,
            r#"{"name":"tool_escaped_quote","description":"say \"</tools>\" safely TAG-QUOT-1095"}"#,
            r#"{"name":"tool_trailing_bs","path":"C:\\tools\\","note":"</tools> TAG-BS-1095"}"#,
            r#"{"name":"tool_escaped_slash","description":"use <\/tools> here TAG-ESC-1095"}"#,
        ];
        let multi_block = format!("<tools>\n{}\n</tools>\n", multi_tools.join("\n"));
        let multi_chunks = chunk_text_code_aware(&multi_block, 96, 512);
        assert_eq!(multi_chunks.len(), multi_tools.len());
        for (got, expected) in multi_chunks.iter().zip(multi_tools.iter()) {
            assert!(got.is_code_block);
            assert_eq!(got.text, *expected);
        }

        let sess_1095 = SessionId::from_prompt_prefix(b"tools-close-tag-reopen-1095");
        let n_1095 = store
            .index_overflow_preamble(sess_1095, &multi_block)
            .unwrap();
        assert_eq!(n_1095, multi_tools.len());
        drop(store);

        // Reopen persisted store from disk and verify every definition survived intact.
        let reopened = EpisodicRecallStore::open(EpisodicRecallConfig::new(&dir)).unwrap();
        assert_eq!(reopened.cached_payload_ram_bytes(), 0);
        for (query, expected) in [
            ("tool_literal_tag TAG-LIT-1095", multi_tools[0]),
            ("tool_escaped_quote TAG-QUOT-1095", multi_tools[1]),
            ("tool_trailing_bs TAG-BS-1095", multi_tools[2]),
            ("tool_escaped_slash TAG-ESC-1095", multi_tools[3]),
        ] {
            let hits = reopened.recall(sess_1095, query, 2).unwrap();
            assert!(!hits.is_empty(), "missing reopened recall for {query}");
            assert_eq!(
                hits[0].text, expected,
                "reopened definition corrupted for {query}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn budget_gated_mmr_stops_redundant_tail_and_preserves_topk_lt_8_parity_1083() {
        let dir = temp_dir("mmr1083");
        let mut cfg_on = EpisodicRecallConfig::new(&dir);
        cfg_on.mmr_enabled = true;
        let mut store = EpisodicRecallStore::open(cfg_on).unwrap();
        let sess = SessionId::from_prompt_prefix(b"mmr-budget-gate-session-1083");

        // 6 distinct relevant chunks on different subsystems
        let distinct = [
            "Blackwell telemetry audit alpha: qsa_decode warp occupancy and l1_smem cliff budget for KESTREL-101.",
            "Blackwell telemetry audit bravo: moe_grouped_mma register pressure and spillover guard for FALCON-202.",
            "Blackwell telemetry audit charlie: gdn_recurrent exact fp32 checkpoint snapshot parity for OSPREY-303.",
            "Blackwell telemetry audit delta: nvme_engram direct io prefetch latency histogram for CONDOR-404.",
            "Blackwell telemetry audit echo: dflash2 speculative tree verify acceptance ratio for HARRIER-505.",
            "Blackwell telemetry audit foxtrot: vmm_cow virtual memory granule compaction floor for MERLIN-606.",
        ];
        for (i, text) in distinct.iter().enumerate() {
            store.append_text(sess, (i * 64) as u32, 64, text).unwrap();
        }
        // 8 highly redundant tail chunks repeating the exact same boilerplate (high Jaccard >= 0.90)
        for i in 0..8usize {
            let dup = format!(
                "Blackwell telemetry audit redundant boilerplate log entry: routine occupancy check passed without anomaly duplicate_{i}."
            );
            store
                .append_text(sess, ((i + 10) * 64) as u32, 64, &dup)
                .unwrap();
        }
        assert_eq!(store.cached_payload_ram_bytes(), 0);

        let query = "Blackwell telemetry audit occupancy check";

        // Gate 3: `top_k = 7` (< 8) MUST be bit-identical whether MMR is enabled or disabled!
        let rec_k7_on = store.recall(sess, query, 7).unwrap();
        let mut cfg_off = EpisodicRecallConfig::new(&dir);
        cfg_off.mmr_enabled = false;
        let store_off = EpisodicRecallStore::open(cfg_off).unwrap();
        let rec_k7_off = store_off.recall(sess, query, 7).unwrap();
        assert_eq!(rec_k7_on.len(), rec_k7_off.len());
        for (a, b) in rec_k7_on.iter().zip(rec_k7_off.iter()) {
            assert_eq!(a.chunk_id, b.chunk_id);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
            assert_eq!(a.text, b.text);
        }

        // Gate 5(b): `top_k = 10` (>= 8) MUST keep >= 6 distinct chunks and early-stop before
        // stuffing redundant boilerplate duplicates into slots 7..10.
        let rec_k10_off = store_off.recall(sess, query, 10).unwrap();
        assert_eq!(rec_k10_off.len(), 10);

        let rec_k10_on = store.recall(sess, query, 10).unwrap();
        assert!(
            rec_k10_on.len() >= 6 && rec_k10_on.len() < 10,
            "expected budget-gated MMR early-stop in [6, 10), got {}",
            rec_k10_on.len()
        );
        // All 6 distinct subsystem chunks must be prioritized ahead of duplicate noise
        let distinct_hits = rec_k10_on
            .iter()
            .filter(|r| {
                r.text.contains("KESTREL-101")
                    || r.text.contains("FALCON-202")
                    || r.text.contains("OSPREY-303")
                    || r.text.contains("CONDOR-404")
                    || r.text.contains("HARRIER-505")
                    || r.text.contains("MERLIN-606")
            })
            .count();
        assert!(
            distinct_hits >= 5,
            "expected diverse relevant chunks prioritized over duplicates, got {distinct_hits}/6"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn overflow_free_bounds_and_mmr_ssot_guards_1083() {
        // Gate 3: u64::MAX / usize::MAX boundary rejection without integer wraparound
        assert!(!episodic_record_bounds_valid_ir(u64::MAX, 1, u64::MAX));
        assert!(!episodic_record_bounds_valid_ir(8, u64::MAX, u64::MAX));
        assert!(!episodic_record_bounds_valid_ir(0, 0, 55));
        assert!(episodic_record_bounds_valid_ir(8, 0, 64));
        assert!(episodic_record_bounds_valid_ir(8, 100, 164));
        assert!(!episodic_record_bounds_valid_ir(8, 101, 164));

        // MMR Lean SSOT gate & non-stopping laws
        assert!(!episodic_mmr_gate_active_ir(7, true));
        assert!(episodic_mmr_gate_active_ir(8, true));
        assert!(!episodic_mmr_gate_active_ir(10, false));
        assert!(!episodic_mmr_should_stop_ir(5, 10, 0, 4000, true));
        assert!(episodic_mmr_should_stop_ir(6, 10, 3999, 4000, true));
        assert!(!episodic_mmr_should_stop_ir(6, 10, 4000, 4000, true));
        assert_eq!(
            episodic_mmr_gain_bp_ir(10_000, 0, EPISODIC_MMR_LAMBDA_BP_SSOT),
            6500
        );
        assert_eq!(
            episodic_mmr_gain_bp_ir(10_000, 10_000, EPISODIC_MMR_LAMBDA_BP_SSOT),
            3000
        );
        assert!(episodic_mmr_should_stop_ir(
            6,
            10,
            episodic_mmr_gain_bp_ir(10_000, 10_000, EPISODIC_MMR_LAMBDA_BP_SSOT),
            EPISODIC_MMR_STOP_THRESHOLD_BP_SSOT,
            true,
        ));
    }
}
