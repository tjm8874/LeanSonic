//! Score teacher-forced Inkling / Qwen3.8 / Qwen4 / Muse-Glimmer logits against a `_logits_` reference.
use leansonic_core::inkling2_gpu::{Inkling2GpuEngine, VOCAB};
use leansonic_core::muse_glimmer_gpu::{is_muse_glimmer_dir, MuseGlimmerGpuEngine, MG_VOCAB};
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen4_gpu::{is_qwen4_35b_dir, Qwen4GpuEngine, Q4_VOCAB};
use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_THINK_CLOSE};
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Reference {
    tokens: BufReader<File>,
    rows: BufReader<File>,
    ctx: usize,
    vocab: usize,
    chunks: usize,
}

impl Reference {
    fn open(path: &Path) -> Result<Self> {
        let mut tokens = BufReader::new(File::open(path)?);
        let mut header = [0u8; 20];
        tokens.read_exact(&mut header)?;
        if &header[..8] != b"_logits_" {
            return Err("expected a llama.cpp _logits_ reference".into());
        }
        let u32_at = |i| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        let ctx = u32_at(8) as usize;
        let vocab = u32_at(12) as usize;
        let chunks = u32_at(16) as usize;
        if (!matches!(vocab, VOCAB | Q38_VOCAB | MG_VOCAB) && vocab != Q4_VOCAB)
            || ctx < 3
            || chunks == 0
        {
            return Err(format!(
                "incompatible reference: ctx={ctx}, vocab={vocab}, chunks={chunks}"
            )
            .into());
        }
        let first_row = 20 + (chunks as u128) * (ctx as u128) * 4;
        let row_count = (chunks as u128) * ((ctx - 1 - ctx / 2) as u128);
        let expected = first_row + row_count * row_bytes(vocab) as u128;
        if u128::from(tokens.get_ref().metadata()?.len()) != expected {
            return Err("file length differs from its declared reference dimensions".into());
        }
        let mut rows = BufReader::new(File::open(path)?);
        rows.seek(SeekFrom::Start(first_row as u64))?;
        Ok(Self {
            tokens,
            rows,
            ctx,
            vocab,
            chunks,
        })
    }

    fn seek_chunk(&mut self, chunk: usize) -> Result<()> {
        if chunk >= self.chunks {
            return Err(format!("start chunk {chunk} exceeds reference bounds").into());
        }
        // open() validated the entire extent against the actual u64 file length.
        let token_bytes = self.ctx as u64 * 4;
        let rows_per_chunk = (self.ctx - 1 - self.ctx / 2) as u64;
        let row_start = 20 + self.chunks as u64 * token_bytes;
        self.tokens
            .seek(SeekFrom::Start(20 + chunk as u64 * token_bytes))?;
        self.rows.seek(SeekFrom::Start(
            row_start + chunk as u64 * rows_per_chunk * row_bytes(self.vocab) as u64,
        ))?;
        Ok(())
    }

    fn next_tokens(&mut self) -> Result<Vec<u32>> {
        let mut buf = vec![0; self.ctx * 4];
        self.tokens.read_exact(&mut buf)?;
        let tokens: Vec<_> = buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| u32::from_le_bytes(bytes))
            .collect();
        if tokens.iter().any(|&id| id as usize >= self.vocab) {
            return Err("reference token outside the model vocabulary".into());
        }
        Ok(tokens)
    }
}

fn row_bytes(vocab: usize) -> usize {
    8 + 2 * (vocab + vocab % 2)
}

struct Score {
    nll: f64,
    nll_ref: f64,
    kld: f64,
    same_top: bool,
    same_top5: bool,
    target_at_ref_floor: bool,
}

fn score_row(logits: &[f32], row: &[u8], target: usize) -> Result<Score> {
    let scale = f32::from_le_bytes(row[..4].try_into()?);
    let min_lp = f32::from_le_bytes(row[4..8].try_into()?);
    if !scale.is_finite() || scale < 0.0 || !min_lp.is_finite() {
        return Err("invalid reference scale or offset".into());
    }
    let mut top5 = [(f32::NEG_INFINITY, 0usize); 5];
    for (i, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err("non-finite model logit".into());
        }
        if value > top5[4].0 {
            top5[4] = (value, i);
            let mut k = 4;
            while k > 0 && top5[k].0 > top5[k - 1].0 {
                top5.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    let top = top5[0].1;
    let max = top5[0].0;
    let sum: f64 = logits.iter().map(|&v| f64::from((v - max).exp())).sum();
    let lse = max + sum.ln() as f32;
    let code = |i: usize| {
        let start = 8 + 2 * i;
        u16::from_le_bytes([row[start], row[start + 1]])
    };
    let lp = |i| scale * f32::from(code(i)) + min_lp;
    let mut ref_top = 0;
    let mut ref_max = f32::NEG_INFINITY;
    let mut kld = 0.0;
    for (i, &value) in logits.iter().enumerate() {
        let logp = lp(i);
        if !logp.is_finite() {
            return Err("non-finite reference log-probability".into());
        }
        if logp > ref_max {
            ref_top = i;
            ref_max = logp;
        }
        // Match the Basalt / llama.cpp reference scorer's low-probability cutoff.
        if logp > -16.0 {
            kld += f64::from(logp.exp() * (logp - value + lse));
        }
    }
    let same_top5 = top5.iter().any(|&(_, idx)| idx == ref_top);
    Ok(Score {
        nll: f64::from(lse - logits[target]),
        nll_ref: -f64::from(lp(target)),
        kld,
        same_top: top == ref_top,
        same_top5,
        target_at_ref_floor: code(target) == 0,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Qwen4EvalMode {
    Decode,
    PrefillThenDecode,
    PrefillAll,
}

enum LogitsSource {
    Inkling(Box<Inkling2GpuEngine>),
    Qwen38(Box<Qwen38GpuEngine>),
    MuseGlimmer(Box<MuseGlimmerGpuEngine>),
    Qwen4 {
        engine: Box<Qwen4GpuEngine>,
        mode: Qwen4EvalMode,
    },
    Replay {
        reader: Box<dyn Read>,
        bytes: Vec<u8>,
    },
}

impl LogitsSource {
    fn row(&mut self, ids: &[u32], pos: usize) -> Result<Vec<f32>> {
        match self {
            Self::Inkling(engine) => {
                if pos == ids.len() / 2 {
                    engine.reset()?;
                    engine.prefill_tokens(&ids[..=pos])?;
                } else {
                    engine.forward_greedy_token(ids[pos])?;
                }
                Ok(engine.read_last_logits()?)
            }
            Self::Qwen38(engine) => {
                if pos == ids.len() / 2 {
                    engine.reset()?;
                    engine.prefill_tokens(&ids[..=pos])?;
                } else {
                    engine.forward_greedy_token(ids[pos])?;
                }
                Ok(engine.read_last_logits()?)
            }
            Self::MuseGlimmer(engine) => {
                if pos == ids.len() / 2 {
                    engine.reset();
                    engine.prefill_tokens(&ids[..=pos])?;
                } else {
                    engine.forward_greedy_token(ids[pos])?;
                }
                Ok(engine.read_last_logits()?)
            }
            Self::Qwen4 { engine, mode } => {
                match *mode {
                    Qwen4EvalMode::Decode => {
                        if pos == ids.len() / 2 {
                            engine.reset()?;
                            for &t in &ids[..pos] {
                                engine.forward_token(t, false)?;
                            }
                            engine.forward_token(ids[pos], true)?;
                        } else {
                            engine.forward_token(ids[pos], true)?;
                        }
                    }
                    Qwen4EvalMode::PrefillThenDecode => {
                        if pos == ids.len() / 2 {
                            engine.reset()?;
                            engine.forward_prefill(&ids[..=pos], true)?;
                        } else {
                            engine.forward_token(ids[pos], true)?;
                        }
                    }
                    Qwen4EvalMode::PrefillAll => {
                        engine.reset()?;
                        engine.forward_prefill(&ids[..=pos], true)?;
                    }
                }
                Ok(engine.read_logits()?)
            }
            Self::Replay { reader, bytes } => {
                reader.read_exact(bytes)?;
                Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f32::from_le_bytes(*v))
                    .collect())
            }
        }
    }

    fn finish(&mut self) -> Result<()> {
        if let Self::Replay { reader, .. } = self {
            if reader.read(&mut [0u8])? != 0 {
                return Err("extra bytes after the last requested logit row".into());
            }
        }
        Ok(())
    }
}

fn build_qwen4_reference(
    weights_dir: &Path,
    text_path: &Path,
    out_path: &Path,
    ctx: usize,
    max_chunks: usize,
) -> Result<()> {
    let tok_path = if weights_dir.join("tokenizer.json").exists() {
        weights_dir.join("tokenizer.json")
    } else {
        weights_dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path)?;
    let text = std::fs::read_to_string(text_path)?;
    let all_ids = tok.encode(&text);
    let chunks = (all_ids.len() / ctx).min(max_chunks);
    if chunks == 0 {
        return Err(format!(
            "text has {} tokens, need at least {ctx} for 1 chunk",
            all_ids.len()
        )
        .into());
    }
    let mut eng = Qwen4GpuEngine::load_from_dir(weights_dir, ctx + 16)?;
    let mut w = BufWriter::new(File::create(out_path)?);
    w.write_all(b"_logits_")?;
    w.write_all(&(ctx as u32).to_le_bytes())?;
    w.write_all(&(Q4_VOCAB as u32).to_le_bytes())?;
    w.write_all(&(chunks as u32).to_le_bytes())?;
    for c in 0..chunks {
        for &id in &all_ids[c * ctx..(c + 1) * ctx] {
            w.write_all(&id.to_le_bytes())?;
        }
    }
    let mut row_buf = vec![0u8; row_bytes(Q4_VOCAB)];
    for c in 0..chunks {
        let ids = &all_ids[c * ctx..(c + 1) * ctx];
        eng.reset()?;
        let half = ctx / 2;
        for &t in &ids[..half] {
            eng.forward_token(t, false)?;
        }
        for &t in &ids[half..ctx - 1] {
            eng.forward_token(t, true)?;
            let logits = eng.read_logits()?;
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = logits.iter().map(|&v| f64::from((v - max_l).exp())).sum();
            let lse = max_l + sum.ln() as f32;
            let mut min_lp = f32::INFINITY;
            let mut max_lp = f32::NEG_INFINITY;
            for &v in &logits {
                let lp = (v - lse).max(-20.0);
                if lp < min_lp {
                    min_lp = lp;
                }
                if lp > max_lp {
                    max_lp = lp;
                }
            }
            let scale = ((max_lp - min_lp) / 65535.0).max(1e-12);
            row_buf[..4].copy_from_slice(&scale.to_le_bytes());
            row_buf[4..8].copy_from_slice(&min_lp.to_le_bytes());
            for (i, &v) in logits.iter().enumerate() {
                let lp = (v - lse).max(-20.0);
                let q = ((lp - min_lp) / scale).round().clamp(0.0, 65535.0) as u16;
                row_buf[8 + 2 * i..10 + 2 * i].copy_from_slice(&q.to_le_bytes());
            }
            w.write_all(&row_buf)?;
        }
    }
    w.flush()?;
    println!(
        "wrote Qwen4 BF16 reference {} (chunks={chunks}, ctx={ctx}, vocab={Q4_VOCAB})",
        out_path.display()
    );
    Ok(())
}

fn unescape_json_field(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":");
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start().strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                }
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    None
}

fn eval_qwen4_chat_nll(weights_dir: &Path, jsonl_path: &Path, max_resp_toks: usize) -> Result<()> {
    let tok_path = if weights_dir.join("tokenizer.json").exists() {
        weights_dir.join("tokenizer.json")
    } else {
        weights_dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path)?;
    let raw = std::fs::read_to_string(jsonl_path)?;
    let mut pairs: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut max_seq = 512usize;
    for ln in raw.lines().filter(|l| !l.trim().is_empty()) {
        let prompt = unescape_json_field(ln, "prompt").ok_or("missing prompt field")?;
        let thinking = unescape_json_field(ln, "thinking").unwrap_or_default();
        let answer = unescape_json_field(ln, "answer").unwrap_or_default();
        // Note: `encode_qwen4_chat_turns(..., "high")` already ends with `<|im_start|>assistant\n<think>`.
        let p_ids = tok.encode_qwen4_chat_turns(&[("user", &prompt)], "high");
        let mut r_ids = Vec::new();
        if answer.is_empty() {
            r_ids.extend(tok.encode(&format!("\n{thinking}")));
        } else {
            r_ids.extend(tok.encode(&format!("\n{thinking}\n")));
            r_ids.push(QWEN_TOK_THINK_CLOSE);
            r_ids.extend(tok.encode(&format!("\n\n{answer}")));
        }
        if r_ids.len() > max_resp_toks {
            r_ids.truncate(max_resp_toks);
        }
        if r_ids.len() >= 4 {
            max_seq = max_seq.max(p_ids.len() + r_ids.len() + 32);
            pairs.push((p_ids, r_ids));
        }
    }
    if pairs.is_empty() {
        return Err("no valid chat-nll samples".into());
    }
    let mut eng = Qwen4GpuEngine::load_from_dir(weights_dir, max_seq)?;
    let mut sum_nll = 0.0f64;
    let mut scored = 0usize;
    for (p_ids, r_ids) in &pairs {
        eng.reset()?;
        eng.forward_prefill(p_ids, true)?;
        for i in 0..r_ids.len() {
            if i >= 2 {
                let logits = eng.read_logits()?;
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_l as f64
                    + logits
                        .iter()
                        .map(|&v| ((v - max_l) as f64).exp())
                        .sum::<f64>()
                        .ln();
                let tgt = r_ids[i] as usize;
                sum_nll += lse - (logits[tgt] as f64);
                scored += 1;
            }
            if i + 1 < r_ids.len() {
                eng.forward_token(r_ids[i], true)?;
            }
        }
    }
    let mean_nll = sum_nll / (scored.max(1) as f64);
    println!(
        "{{\"samples\":{},\"scored_tokens\":{},\"nll\":{:.8},\"ppl\":{:.8}}}",
        pairs.len(),
        scored,
        mean_nll,
        mean_nll.exp()
    );
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    let mut weights = None;
    let mut replay = None;
    let mut reference = None;
    let mut build_ref = None;
    let mut chat_nll = None;
    let mut text_file = None;
    let mut ctx_len = 256usize;
    let mut limit = None;
    let mut start = 0usize;
    let mut q4_mode = Qwen4EvalMode::Decode;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--weights" => weights = Some(value),
            "--logits-f32" => replay = Some(value),
            "--ref" => reference = Some(Path::new(value)),
            "--build-ref" => build_ref = Some(Path::new(value)),
            "--chat-nll" => chat_nll = Some(Path::new(value)),
            "--text-file" => text_file = Some(Path::new(value)),
            "--ctx" => ctx_len = value.parse()?,
            "--start-chunk" => start = value.parse()?,
            "--chunks" => limit = Some(value.parse::<usize>()?),
            "--q4-mode" => {
                q4_mode = match value.as_str() {
                    "decode" => Qwen4EvalMode::Decode,
                    "prefill" => Qwen4EvalMode::PrefillThenDecode,
                    "prefill-all" => Qwen4EvalMode::PrefillAll,
                    _ => {
                        return Err(format!(
                            "unknown --q4-mode `{value}` (expected decode|prefill|prefill-all)"
                        )
                        .into());
                    }
                };
            }
            "--q4-dense-quant" => {
                if !value.eq_ignore_ascii_case("auto") {
                    leansonic_core::qwen4_gpu::dense_quant::Q4DenseQuantProfile::parse_spec(value)?;
                }
                leansonic_core::qwen4_gpu::dense_quant::set_cli_dense_quant_override(Some(
                    value.clone(),
                ));
            }
            _ => return Err(format!("unknown eval-kld option {flag}").into()),
        }
    }
    if let Some(cn_path) = chat_nll {
        let w = Path::new(weights.ok_or("--weights <dir> is required with --chat-nll")?);
        return eval_qwen4_chat_nll(w, cn_path, ctx_len);
    }
    if let Some(out_ref) = build_ref {
        let w = Path::new(weights.ok_or("--weights <bf16_dir> is required with --build-ref")?);
        let tf = text_file.ok_or("--text-file <txt> is required with --build-ref")?;
        return build_qwen4_reference(w, tf, out_ref, ctx_len, limit.unwrap_or(4));
    }
    let mut reference = Reference::open(reference.ok_or("--ref <file> is required")?)?;
    reference.seek_chunk(start)?;
    let remaining = reference.chunks - start;
    let chunks = limit.unwrap_or(remaining);
    if chunks == 0 || chunks > remaining {
        return Err(format!("--chunks must be between 1 and {remaining}").into());
    }
    let mut source = match (weights, replay) {
        (Some(path), None) => {
            if is_muse_glimmer_dir(Path::new(path)) || reference.vocab == MG_VOCAB {
                LogitsSource::MuseGlimmer(Box::new(MuseGlimmerGpuEngine::load_from_dir_with_hints(
                    Path::new(path),
                    reference.ctx + 16,
                    false,
                    1,
                )?))
            } else if is_qwen4_35b_dir(Path::new(path)) {
                LogitsSource::Qwen4 {
                    engine: Box::new(Qwen4GpuEngine::load_from_dir(path, reference.ctx)?),
                    mode: q4_mode,
                }
            } else if reference.vocab == Q38_VOCAB {
                LogitsSource::Qwen38(Box::new(Qwen38GpuEngine::load_from_dir(
                    path,
                    reference.ctx,
                )?))
            } else {
                let mut eng =
                    Inkling2GpuEngine::load_from_dir_with_spec(path, reference.ctx, true, 0)?;
                eng.disable_cert_head_for_dense_logits()?;
                LogitsSource::Inkling(Box::new(eng))
            }
        }
        (None, Some(path)) => {
            let reader: Box<dyn Read> = if path == "-" {
                Box::new(std::io::stdin().lock())
            } else {
                Box::new(BufReader::new(File::open(path)?))
            };
            LogitsSource::Replay {
                reader,
                bytes: vec![0; 4 * reference.vocab],
            }
        }
        _ => return Err("specify exactly one of --weights and --logits-f32".into()),
    };
    let mut row = vec![0; row_bytes(reference.vocab)];
    let mut klds = Vec::new();
    let (mut sum_nll, mut sum_ref, mut matches, mut top5_matches) = (0.0, 0.0, 0usize, 0usize);
    let mut ref_floor_targets = 0usize;
    let mut worst = (f64::NEG_INFINITY, start, 0);
    for chunk in start..start + chunks {
        let ids = reference.next_tokens()?;
        let first = reference.ctx / 2;
        for pos in first..reference.ctx - 1 {
            let target = ids[pos + 1];
            reference.rows.read_exact(&mut row)?;
            let logits = source
                .row(&ids, pos)
                .map_err(|e| format!("chunk {chunk}, position {pos}: {e}"))?;
            let s = score_row(&logits, &row, target as usize)
                .map_err(|e| format!("chunk {chunk}, position {pos}: {e}"))?;
            if s.kld > worst.0 {
                worst = (s.kld, chunk, pos);
            }
            klds.push(s.kld);
            sum_nll += s.nll;
            sum_ref += s.nll_ref;
            matches += usize::from(s.same_top);
            top5_matches += usize::from(s.same_top5);
            ref_floor_targets += usize::from(s.target_at_ref_floor);
        }
    }
    source.finish()?;
    let count = klds.len();
    let n = count as f64;
    let mean = klds.iter().sum::<f64>() / n;
    klds.sort_unstable_by(f64::total_cmp);
    let quantile = |p: f64| klds[((count - 1) as f64 * p).round_ties_even() as usize];
    let ppl = (sum_nll / n).exp();
    let ref_ppl = (sum_ref / n).exp();
    if ![ppl, ref_ppl, mean, klds[0], klds[count - 1]]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err("non-finite aggregate score".into());
    }
    println!(
        concat!(
            "{{\"chunks\":{},\"context\":{},\"rows\":{},\"ppl\":{},\"ref_ppl\":{},",
            "\"mean_kld\":{},\"median_kld\":{},\"p99_kld\":{},\"max_kld\":{},",
            "\"start_chunk\":{},\"max_kld_chunk\":{},\"max_kld_position\":{},",
            "\"ref_floor_targets\":{},\"top1_matches\":{},\"top1_agreement\":{},",
            "\"top5_matches\":{},\"top5_agreement\":{}}}"
        ),
        chunks,
        reference.ctx,
        count,
        ppl,
        ref_ppl,
        mean,
        quantile(0.5),
        quantile(0.99),
        worst.0,
        start,
        worst.1,
        worst.2,
        ref_floor_targets,
        matches,
        matches as f64 / n,
        top5_matches,
        top5_matches as f64 / n
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_requires_complete_little_endian_rows_and_eof() {
        fn reader(bytes: Vec<u8>) -> LogitsSource {
            LogitsSource::Replay {
                reader: Box::new(std::io::Cursor::new(bytes)),
                bytes: vec![0; 8],
            }
        }
        let bytes: Vec<_> = [1.25_f32, -7.0, 3.5, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut source = reader(bytes.clone());
        assert_eq!(source.row(&[], 0).unwrap(), [1.25, -7.0]);
        assert_eq!(source.row(&[], 1).unwrap(), [3.5, 0.0]);
        source.finish().unwrap();

        let mut short = reader(bytes[..7].to_vec());
        assert!(short.row(&[], 0).is_err());
        let mut long = reader(bytes[..9].to_vec());
        long.row(&[], 0).unwrap();
        assert!(long.finish().is_err());
    }

    #[test]
    fn reference_row_with_odd_vocabulary_and_known_distribution() {
        let logp = 0.5f32.ln();
        let mut row = Vec::new();
        row.extend_from_slice(&(-logp).to_le_bytes());
        row.extend_from_slice(&(2.0 * logp).to_le_bytes());
        for code in [0u16, 0, 1, 65535] {
            row.extend_from_slice(&code.to_le_bytes());
        }
        assert_eq!(row.len(), row_bytes(3));
        let logits = [logp, logp, 0.0];
        let exact = score_row(&logits, &row, 0).unwrap();
        assert!(exact.kld.abs() < 1e-6 && exact.same_top && exact.target_at_ref_floor);
        assert!((exact.nll + 0.25f64.ln()).abs() < 1e-6);
        let swapped = score_row(&[0.0, logp, logp], &row, 2).unwrap();
        assert!(!swapped.same_top && !swapped.target_at_ref_floor);
        assert!((swapped.kld - 0.25 * 2f64.ln()).abs() < 1e-6);
        assert!(score_row(&[f32::NAN, logp, logp], &row, 2).is_err());
    }
}
