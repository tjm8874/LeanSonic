//! `leansonic multiseq`: multi-sequence state checks and throughput (#12 / #107).
//!
//! `--mode check` runs every sequence alone (fresh state), then all of them interleaved one
//! token at a time, and requires identical greedy tokens per sequence.

use std::path::Path;
use std::time::Instant;

use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use leansonic_core::inkling2_mtp::{spec_copy_match, ContextCopyIndex, SuffixDrafter};
use leansonic_core::qwen4_gpu::{is_qwen4_35b_dir, Qwen4GpuEngine};

fn run_qwen4(
    dir: &Path,
    prompts: &[Vec<u32>],
    gen: usize,
    max_ctx: usize,
    check: bool,
    spec: usize,
) -> Result<(), String> {
    let seqs = prompts.len();
    if !(1..=4).contains(&seqs) {
        return Err(format!("Qwen4 multiseq supports C in 1..=4, got {seqs}"));
    }
    let mut eng = Qwen4GpuEngine::load_from_dir(dir, max_ctx)?;
    eng.init_slots(seqs)?;
    let has_mtp = if spec > 0 { eng.load_mtp()? } else { false };

    // 1) Optional C=1 solo reference for 0-ULP parity check (exercises CUDA Graph decode).
    let mut alone: Vec<Vec<u32>> = Vec::new();
    if check {
        for p in prompts {
            eng.reset()?;
            let mut tok = eng.forward_prefill(p, true)?;
            let mut out = vec![tok];
            for _ in 1..gen {
                tok = eng.forward_token(tok, true)?;
                out.push(tok);
            }
            alone.push(out);
        }
    }

    // 2) Prefill all C slots (Batched TC Prefill per slot), then run batched or spec decode.
    let mut cur: Vec<u32> = Vec::with_capacity(seqs);
    let mut batched: Vec<Vec<u32>> = Vec::with_capacity(seqs);
    let t_pf = Instant::now();
    let total_pf_toks: usize = prompts.iter().map(|p| p.len()).sum();
    for (s, p) in prompts.iter().enumerate() {
        let tok = eng.prefill_slot(s, p)?;
        cur.push(tok);
        batched.push(vec![tok]);
    }
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;

    let t0 = Instant::now();
    let (mut drafted, mut accepted, mut suf_steps, mut mtp_steps) =
        (0usize, 0usize, 0usize, 0usize);
    if spec == 0 {
        for _ in 1..gen {
            let next = eng.forward_batch_decode(&cur)?;
            for s in 0..seqs {
                cur[s] = next[s];
                batched[s].push(next[s]);
            }
        }
    } else {
        let mut hists: Vec<Vec<u32>> = prompts.to_vec();
        loop {
            let mut any_active = false;
            for s in 0..seqs {
                if batched[s].len() >= gen {
                    continue;
                }
                any_active = true;
                let rem = gen - batched[s].len();
                let k = spec.min(3).min(rem.saturating_sub(1));
                let (emitted, d, a, used_suf) = eng.spec_decode_slot(s, &hists[s], cur[s], k)?;
                drafted += d;
                accepted += a;
                if d > 0 {
                    if used_suf {
                        suf_steps += 1;
                    } else {
                        mtp_steps += 1;
                    }
                }
                hists[s].push(cur[s]);
                for &et in &emitted {
                    if batched[s].len() < gen {
                        batched[s].push(et);
                        if batched[s].len() < gen {
                            hists[s].push(et);
                        }
                    }
                }
                cur[s] = *batched[s].last().unwrap();
            }
            if !any_active {
                break;
            }
        }
    }
    let dec_ms = t0.elapsed().as_secs_f64() * 1e3;
    let total_dec_toks = seqs * (gen - 1);
    let agg_tps = total_dec_toks as f64 / (dec_ms / 1e3);
    let per_slot_tps = agg_tps / seqs as f64;
    println!(
        "[Qwen4 Multi-Slot C={seqs}] prefill: {total_pf_toks} tok in {pf_ms:.1} ms ({:.1} tok/s)",
        total_pf_toks as f64 / (pf_ms / 1e3)
    );
    if spec > 0 {
        let acc_pct = if drafted > 0 {
            100.0 * accepted as f64 / drafted as f64
        } else {
            0.0
        };
        println!(
            "[Qwen4 Spec K={spec} C={seqs} mtp={has_mtp}] decode: {total_dec_toks} tok in {dec_ms:.1} ms ({agg_tps:.1} tok/s total, {per_slot_tps:.1} tok/s/slot) | accepted {accepted}/{drafted} ({acc_pct:.1}%), suffix_steps={suf_steps}, mtp_steps={mtp_steps}"
        );
    } else {
        println!(
            "[Qwen4 Multi-Slot C={seqs}] batched decode: {total_dec_toks} tok in {dec_ms:.1} ms ({agg_tps:.1} tok/s total, {per_slot_tps:.1} tok/s/slot)"
        );
    }

    let mut ok = true;
    for s in (0..seqs).filter(|_| check) {
        let first = alone[s].iter().zip(&batched[s]).position(|(a, b)| a != b);
        let h = batched[s].iter().fold(0xcbf29ce484222325u64, |h, &t| {
            (h ^ t as u64).wrapping_mul(0x100000001b3)
        });
        println!(
            "seq {s}: prompt {} tokens, alone vs C={seqs} batched first diff {first:?}, hash {h:016x}",
            prompts[s].len()
        );
        ok &= first.is_none();
    }
    if ok {
        println!("MULTISEQ CHECK PASS");
        Ok(())
    } else {
        Err("MULTISEQ CHECK FAIL".into())
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut dir = None;
    let mut tokens = None;
    let mut seqs = 4usize;
    let mut gen = 32usize;
    let mut round_rows = 8usize;
    let mut check = true;
    let mut spec = 0usize;
    let mut dspark = false;
    let mut ctx_override: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned();
        match args[i].as_str() {
            "--weights" => dir = v,
            "--tokens" => tokens = v,
            "--seqs" | "--slots" => seqs = v.and_then(|s| s.parse().ok()).ok_or("bad --seqs")?,
            "--gen" => gen = v.and_then(|s| s.parse().ok()).ok_or("bad --gen")?,
            "--ctx" => ctx_override = Some(v.and_then(|s| s.parse().ok()).ok_or("bad --ctx")?),
            "--round" => round_rows = v.and_then(|s| s.parse().ok()).ok_or("bad --round")?,
            "--spec" => spec = v.and_then(|s| s.parse().ok()).ok_or("bad --spec")?,
            "--dspark" => {
                dspark = true;
                i += 1;
                continue;
            }
            "--no-check" => {
                check = false;
                i += 1;
                continue;
            }
            "--sparse-kv" => {
                std::env::set_var("LEANSONIC_SPARSE_KV", "1");
                i += 1;
                continue;
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
        i += 2;
    }
    let dir = dir.ok_or("missing --weights <dir>")?;
    let base = crate::parse_bench_tokens(&tokens.ok_or("missing --tokens")?)?;
    if base.len() < 3 * seqs + 8 {
        return Err("prompt too short for the requested number of sequences".into());
    }
    // Sequence `s` drops its last `3 * s` prompt tokens so the sequences differ.
    let prompts: Vec<Vec<u32>> = (0..seqs)
        .map(|s| base[..base.len() - 3 * s].to_vec())
        .collect();
    let max_ctx = ctx_override
        .or_else(|| {
            std::env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or(8192)
        .max(base.len() + gen + 64);
    if is_qwen4_35b_dir(Path::new(&dir)) {
        return run_qwen4(Path::new(&dir), &prompts, gen, max_ctx, check, spec);
    }
    std::env::set_var("LEANSONIC_SEQS", seqs.to_string());
    // `--dspark` loads the MTP drafter (per-sequence contexts) for `--spec K` rounds.
    let spec_k = if dspark { spec.max(1) } else { 0 };
    let mut eng =
        Inkling2GpuEngine::load_from_dir_with_spec(Path::new(&dir), max_ctx, true, spec_k)?;
    if eng.n_seqs != seqs {
        return Err(format!("engine has {} sequences", eng.n_seqs));
    }

    // 1) Each sequence alone.
    let mut alone = Vec::new();
    for (s, p) in prompts.iter().enumerate().filter(|_| check) {
        eng.select_seq(s)?;
        eng.reset()?;
        let (mut tok, _) = eng.prefill_tokens(p)?;
        let mut out = vec![tok];
        for _ in 1..gen {
            tok = eng.forward_greedy_token(tok)?;
            out.push(tok);
        }
        alone.push(out);
    }
    // 2) All sequences interleaved token by token.
    let mut cur: Vec<u32> = Vec::new();
    let mut inter: Vec<Vec<u32>> = Vec::new();
    for (s, p) in prompts.iter().enumerate().filter(|_| check) {
        eng.select_seq(s)?;
        eng.reset()?;
        let (tok, _) = eng.prefill_tokens(p)?;
        cur.push(tok);
        inter.push(vec![tok]);
    }
    let t0 = Instant::now();
    for _ in (1..gen).filter(|_| check) {
        for s in 0..seqs {
            eng.select_seq(s)?;
            let t = eng.forward_greedy_token(cur[s])?;
            cur[s] = t;
            inter[s].push(t);
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    // 3) All sequences in batched rounds (`decode_round`, up to 8 rows per pass).
    let mut cur3: Vec<u32> = Vec::new();
    let mut round: Vec<Vec<u32>> = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        eng.select_seq(s)?;
        eng.reset()?;
        let (tok, _) = eng.prefill_tokens(p)?;
        cur3.push(tok);
        round.push(vec![tok]);
    }
    let t1 = Instant::now();
    let (mut drafted, mut accepted, mut verify_rounds) = (0usize, 0usize, 0usize);
    let mut draft_ms = 0f64;
    let serial_drafts = std::env::var("LEANSONIC_SERIAL_DRAFTS").is_ok_and(|v| v == "1");
    if spec == 0 {
        for _ in 1..gen {
            for chunk in (0..seqs).collect::<Vec<_>>().chunks(round_rows) {
                let toks: Vec<u32> = chunk.iter().map(|&s| cur3[s]).collect();
                let next = eng.decode_round(chunk, &toks)?;
                for (k, &s) in chunk.iter().enumerate() {
                    cur3[s] = next[k];
                    round[s].push(next[k]);
                }
            }
        }
    } else {
        // `--spec K`: suffix (n-gram) drafts per sequence, verified for all sequences in
        // shared `verify_round`s of at most `--round` rows (#107 stage 3).
        let mut copy_hist: Vec<Vec<u32>> = prompts.clone();
        let mut copy_idx: Vec<ContextCopyIndex> = (0..seqs)
            .map(|_| ContextCopyIndex::new(if dspark { spec_copy_match() } else { 0 }))
            .collect();
        let mut copy_rounds = 0usize;
        // `LEANSONIC_MS_DRAFT_MAX=n`: above `n` sequences DSpark does not draft and only context
        // copies are verified, as in the batch server's busy rounds (`LEANSONIC_SERVE_SPEC_MAX`).
        let draft_max = std::env::var("LEANSONIC_MS_DRAFT_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        loop {
            let mut runs: Vec<(usize, Vec<u32>)> = Vec::new();
            let mut rows = 0usize;
            // DSpark: all sequences draft concurrently (`draft_for_seqs`).
            let mut dsp: Vec<Vec<u32>> = vec![Vec::new(); seqs];
            if dspark {
                // A sequence repeating its own context copies it instead of drafting (#177).
                for s in (0..seqs).filter(|&s| round[s].len() < gen) {
                    while copy_hist[s].len() < prompts[s].len() + round[s].len() - 1 {
                        let i = copy_hist[s].len() - prompts[s].len();
                        copy_hist[s].push(round[s][i]);
                    }
                    let busy = seqs > draft_max && spec < crate::serve_batch::BUSY_COPY_MIN_ROWS;
                    let k = if busy {
                        0
                    } else {
                        spec.min(gen - round[s].len() - 1)
                    };
                    dsp[s] = copy_idx[s].run(&copy_hist[s], cur3[s], k);
                    copy_rounds += usize::from(!dsp[s].is_empty());
                }
                let reqs: Vec<(usize, u32, usize)> = (0..seqs)
                    .filter(|&s| seqs <= draft_max && round[s].len() < gen && dsp[s].is_empty())
                    .map(|s| (s, cur3[s], spec.min(gen - round[s].len() - 1)))
                    .collect();
                let td = Instant::now();
                let drafts = if reqs.is_empty() {
                    Vec::new()
                } else if serial_drafts {
                    reqs.iter()
                        .map(|&(s, t, k)| eng.draft_for_seq(s, t, k))
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    eng.draft_for_seqs(&reqs)?
                };
                draft_ms += td.elapsed().as_secs_f64() * 1e3;
                for (&(s, _, _), d) in reqs.iter().zip(drafts) {
                    dsp[s] = d;
                }
            }
            for s in 0..seqs {
                let rem = gen.saturating_sub(round[s].len());
                if rem == 0 {
                    continue;
                }
                let mut run = vec![cur3[s]];
                if dspark {
                    run.extend(std::mem::take(&mut dsp[s]));
                } else {
                    let mut hist = prompts[s].clone();
                    hist.extend_from_slice(&round[s][..round[s].len() - 1]);
                    run.extend(SuffixDrafter::draft_from_history(
                        &hist,
                        cur3[s],
                        spec.min(rem - 1),
                    ));
                }
                if rows + run.len() > round_rows {
                    if rows + 1 > round_rows {
                        break;
                    }
                    run.truncate(round_rows - rows);
                }
                rows += run.len();
                runs.push((s, run));
            }
            if runs.is_empty() {
                break;
            }
            let refs: Vec<(usize, &[u32])> = runs.iter().map(|(s, r)| (*s, r.as_slice())).collect();
            let preds = eng.verify_round(&refs)?;
            verify_rounds += 1;
            let mut keep = Vec::with_capacity(runs.len());
            for ((s, run), p) in runs.iter().zip(&preds) {
                let mut a = 0;
                while a + 1 < run.len() && p[a] == run[a + 1] {
                    a += 1;
                }
                drafted += run.len() - 1;
                accepted += a;
                round[*s].extend_from_slice(&p[..=a]);
                cur3[*s] = p[a];
                keep.push(a + 1);
            }
            eng.commit_verify_round(&keep)?;
        }
        for r in &mut round {
            r.truncate(gen);
        }
        println!("spec: {verify_rounds} verify rounds, accepted {accepted}/{drafted} drafts, drafting {draft_ms:.1} ms, {copy_rounds} context copies");
    }
    let ms3 = t1.elapsed().as_secs_f64() * 1e3;
    println!(
        "batched rounds: {ms3:.1} ms for {} tokens ({:.1} tok/s total)",
        seqs * (gen - 1),
        (seqs * (gen - 1)) as f64 / (ms3 / 1e3)
    );
    let mut ok = true;
    for s in (0..seqs).filter(|_| check) {
        let first = alone[s].iter().zip(&round[s]).position(|(a, b)| a != b);
        println!("seq {s}: alone vs batched rounds first diff {first:?}");
        ok &= first.is_none();
    }
    for s in (0..seqs).filter(|_| check) {
        let first = alone[s].iter().zip(&inter[s]).position(|(a, b)| a != b);
        let h = alone[s].iter().fold(0xcbf29ce484222325u64, |h, &t| {
            (h ^ t as u64).wrapping_mul(0x100000001b3)
        });
        println!(
            "seq {s}: prompt {} tokens, alone vs interleaved first diff {:?}, hash {h:016x}",
            prompts[s].len(),
            first
        );
        ok &= first.is_none();
    }
    println!(
        "interleaved decode: {ms:.1} ms for {} tokens",
        seqs * (gen - 1)
    );
    if ok {
        println!("MULTISEQ CHECK PASS");
        Ok(())
    } else {
        Err("MULTISEQ CHECK FAIL".into())
    }
}
