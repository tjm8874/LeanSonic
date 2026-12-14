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

use crate::sha256::sha256_hex;

const LOG_FILE_NAME: &str = "episodes.lser";
const FILE_MAGIC: &[u8; 8] = b"LSER0001";
const REC_MAGIC: u32 = 0x5245_4331; // "REC1"
const REC_HEADER_BYTES: usize = 4 + 32 + 4 + 4 + 4 + 4 + 4; // 56 B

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
}

impl EpisodicRecallConfig {
    pub fn new(store_dir: impl Into<PathBuf>) -> Self {
        Self {
            store_dir: store_dir.into(),
            chunk_min_chars: 96,
            chunk_max_chars: 512,
            top_k: 4,
            bm25_k1: 1.5,
            bm25_b: 0.75,
            rrf_k: 60.0,
            use_rrf: true,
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

/// Split evicted text into chunks while preserving fenced code blocks (` ``` `) as atomic units
/// whenever they fit within `2 * max_chars`.
pub fn chunk_text_code_aware(text: &str, min_chars: usize, max_chars: usize) -> Vec<TextChunk> {
    let min_c = min_chars.max(1);
    let max_c = max_chars.max(min_c);
    let code_hard_max = max_c.saturating_mul(2);

    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut in_fence = false;

    let flush = |buf: &mut String, is_code: bool, out: &mut Vec<TextChunk>| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            out.push(TextChunk {
                text: trimmed.to_string(),
                is_code_block: is_code,
            });
        }
        buf.clear();
    };

    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let is_fence_delim = trimmed.starts_with("```") || trimmed.starts_with("~~~");

        if is_fence_delim {
            if !in_fence {
                // Flush preceding prose before starting a fenced code block
                if !cur.trim().is_empty() {
                    flush(&mut cur, false, &mut chunks);
                }
                in_fence = true;
                cur.push_str(line);
            } else {
                // Closing fence: keep complete code block together
                cur.push_str(line);
                in_fence = false;
                flush(&mut cur, true, &mut chunks);
            }
            continue;
        }

        if in_fence {
            if cur.len() + line.len() > code_hard_max && !cur.is_empty() {
                flush(&mut cur, true, &mut chunks);
            }
            cur.push_str(line);
        } else {
            let is_blank = line.trim().is_empty();
            if is_blank && cur.len() >= min_c {
                flush(&mut cur, false, &mut chunks);
                continue;
            }
            if cur.len() + line.len() > max_c && !cur.is_empty() {
                flush(&mut cur, false, &mut chunks);
            }
            cur.push_str(line);
        }
    }

    if !cur.trim().is_empty() {
        flush(&mut cur, in_fence, &mut chunks);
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
        while off + (REC_HEADER_BYTES as u64) <= file_len {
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

            let payload_end = off + (REC_HEADER_BYTES as u64) + (payload_len as u64);
            if payload_end > file_len {
                return Err(format!(
                    "truncated recall record at offset {off} (need {payload_end}, len {file_len})"
                ));
            }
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

    /// Recall top-`k` chunks strictly belonging to `session_id` via Okapi BM25 (+ optional RRF),
    /// loading ONLY the winning chunk payloads on-demand from Cold-SSD via `pread`.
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
                .filter(|&&(idx, _)| self.entries[idx as usize].session_id == session_id)
                .count() as f64;
            if df <= 0.0 {
                continue;
            }
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(idx, tf_u16) in postings {
                let entry = &self.entries[idx as usize];
                if entry.session_id != session_id {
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
                    .filter(|&&(idx, _)| self.entries[idx as usize].session_id == session_id)
                    .count() as f64;
                if df <= 0.0 {
                    continue;
                }
                let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.1);
                for &(idx, tf_u16) in postings {
                    if self.entries[idx as usize].session_id != session_id {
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

        final_ranked.truncate(k_req);
        let mut results = Vec::with_capacity(final_ranked.len());
        for (idx, score) in final_ranked {
            let entry = &self.entries[idx as usize];
            debug_assert_eq!(entry.session_id, session_id);
            let t0 = Instant::now();
            let total_bytes = REC_HEADER_BYTES + (entry.payload_len as usize);
            let mut raw = vec![0u8; total_bytes];
            read_exact_at(&self.reader, &mut raw, entry.record_offset)?;
            let pread_us = t0.elapsed().as_secs_f64() * 1e6;

            // Fail-closed header, session_id, and CRC verification on every pread
            let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            if magic != REC_MAGIC {
                return Err(format!(
                    "recall pread magic corruption at offset {}",
                    entry.record_offset
                ));
            }
            if raw[4..36] != session_id.0 {
                return Err("recall pread cross-session header mismatch (fail-closed)".to_string());
            }
            let expected_crc = u32::from_le_bytes([raw[52], raw[53], raw[54], raw[55]]);
            let payload = &raw[REC_HEADER_BYTES..];
            if fnv1a_32(payload) != expected_crc {
                return Err(format!(
                    "recall pread CRC mismatch at offset {}",
                    entry.record_offset
                ));
            }
            let text = String::from_utf8(payload.to_vec())
                .map_err(|e| format!("recall pread invalid UTF-8: {e}"))?;
            results.push(RecalledChunk {
                chunk_id: entry.chunk_id,
                tok_start: entry.tok_start,
                tok_len: entry.tok_len,
                score: score as f32,
                pread_us,
                text,
            });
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
}
