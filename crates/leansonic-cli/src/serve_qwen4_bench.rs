//! Single-flight & prefill-yield benchmark entrypoints for `Qwen4BatchServingBackend`.

use super::*;

/// Real-GPU benchmark & `0-ULP` parity harness for Issue `#596` (`leansonic bench-prefill-yield`).
///
/// Measures concurrent `C = 4` active decode slots ITL (`mean`, `p95`, `p99`, `max` ms) while a
/// long prompt (`32K` or `64K` tokens) arrives on slot `C`, comparing monolithic prefill
/// (`--prefill-yield-chunk 0`) vs interleaved `8192`-row chunked prefill yielding, and verifies
/// `0-ULP` exact token & logits SHA-256 parity against solo monolithic `forward_prefill`.
pub fn cmd_bench_prefill_yield(args: &[String]) -> Result<(), String> {
    let mut weights_dir: Option<String> = None;
    let mut decode_slots: usize = 4;
    let mut long_tokens: usize = 32768;
    let mut decode_steps: usize = 64;
    let mut yield_chunk: usize = 8192;
    let mut decode_windows: usize = 1;
    let mut check_parity = true;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-w" | "--weights" => {
                i += 1;
                weights_dir = Some(args.get(i).cloned().ok_or("missing --weights")?);
            }
            "--decode-slots" => {
                i += 1;
                decode_slots = args
                    .get(i)
                    .ok_or("missing --decode-slots")?
                    .parse()
                    .map_err(|_| "invalid --decode-slots")?;
            }
            "--long-tokens" => {
                i += 1;
                long_tokens = args
                    .get(i)
                    .ok_or("missing --long-tokens")?
                    .parse()
                    .map_err(|_| "invalid --long-tokens")?;
            }
            "--decode-steps" => {
                i += 1;
                decode_steps = args
                    .get(i)
                    .ok_or("missing --decode-steps")?
                    .parse()
                    .map_err(|_| "invalid --decode-steps")?;
            }
            "--prefill-yield-chunk" => {
                i += 1;
                yield_chunk = args
                    .get(i)
                    .ok_or("missing --prefill-yield-chunk")?
                    .parse()
                    .map_err(|_| "invalid --prefill-yield-chunk")?;
            }
            "--decode-windows" => {
                i += 1;
                decode_windows = args
                    .get(i)
                    .ok_or("missing --decode-windows")?
                    .parse()
                    .map_err(|_| "invalid --decode-windows")?;
            }
            "--no-check" => {
                check_parity = false;
            }
            other => return Err(format!("unrecognized bench-prefill-yield flag `{other}`")),
        }
        i += 1;
    }

    let dir_str = weights_dir.ok_or("bench-prefill-yield requires --weights <dir>")?;
    let dir = Path::new(&dir_str);
    let max_ctx = (long_tokens + 256).max(8192);
    let mut eng = Qwen4GpuEngine::load_from_dir(dir, max_ctx)?;
    let total_slots = decode_slots + 1;
    eng.init_slots(total_slots)?;

    // Build deterministic short prompts for the C active decode slots and a long prompt for slot C.
    let base_seq: [u32; 16] = [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838,
        374,
    ];
    let short_prompts: Vec<Vec<u32>> = (0..decode_slots)
        .map(|s| {
            let mut v = Vec::with_capacity(64);
            for k in 0..64 {
                v.push(base_seq[(k + s) % base_seq.len()]);
            }
            v
        })
        .collect();
    let long_prompt: Vec<u32> = (0..long_tokens)
        .map(|k| base_seq[k % base_seq.len()])
        .collect();

    // Optional solo monolithic reference for 0-ULP parity check on the long prompt!
    let (ref_toks, ref_sha) = if check_parity {
        eng.reset_slot(0)?;
        let t0 = eng.prefill_slot_chunk(0, &long_prompt, true)?;
        let mut out = vec![t0];
        let mut cur = t0;
        for _ in 1..8 {
            cur = eng.forward_token(cur, true)?;
            out.push(cur);
        }
        let sha = f32_slice_sha256(&eng.read_logits()?);
        (out, sha)
    } else {
        (Vec::new(), String::new())
    };

    // Prefill the C active decode slots first.
    let active_slots: Vec<usize> = (0..decode_slots).collect();
    let mut active_toks = Vec::with_capacity(decode_slots);
    for (s, sp) in short_prompts.iter().enumerate() {
        active_toks.push(eng.prefill_slot(s, sp)?);
    }

    // Warm up 4 decode rounds before the long prompt arrives.
    for _ in 0..4 {
        active_toks = eng.forward_batch_decode_slots(&active_slots, &active_toks)?;
    }

    let cfg = PrefillYieldConfig {
        chunk_rows: yield_chunk,
        min_prompt_chunks: 2,
        decode_windows_per_yield: decode_windows.max(1),
        ..PrefillYieldConfig::default()
    };
    let pf_slot = decode_slots;
    eng.reset_slot(pf_slot)?;

    let mut cursor = 0usize;
    let mut pf_chunks = 0usize;
    let mut pf_first_tok = 0u32;
    let mut pf_total_ms = 0.0f64;
    let mut itl_ms: Vec<f64> = Vec::with_capacity(decode_steps);
    let mut last_decode_ts = Instant::now();
    let mut done_decode_steps = 0usize;

    while done_decode_steps < decode_steps || cursor < long_prompt.len() {
        if cursor < long_prompt.len() {
            let step_len =
                next_prefill_slice_len_eff_rem(decode_slots, long_prompt.len(), 0, cursor, cfg);
            let end = (cursor + step_len).min(long_prompt.len());
            let is_last = end >= long_prompt.len();
            let t_pf = Instant::now();
            let tok = eng.prefill_slot_chunk(pf_slot, &long_prompt[cursor..end], is_last)?;
            pf_total_ms += t_pf.elapsed().as_secs_f64() * 1e3;
            cursor = end;
            pf_chunks += 1;
            if is_last {
                pf_first_tok = tok;
            }
        }

        let windows = if cursor < long_prompt.len() {
            cfg.decode_windows_per_yield.max(1)
        } else {
            1
        };
        for _ in 0..windows {
            if done_decode_steps >= decode_steps {
                break;
            }
            active_toks = eng.forward_batch_decode_slots(&active_slots, &active_toks)?;
            let now = Instant::now();
            itl_ms.push(now.duration_since(last_decode_ts).as_secs_f64() * 1e3);
            last_decode_ts = now;
            done_decode_steps += 1;
        }
    }

    // Verify 0-ULP parity of the yielded long-prompt slot!
    let mut parity_ok = true;
    let mut cand_sha = String::new();
    if check_parity {
        let mut cand_toks = vec![pf_first_tok];
        let mut cur = pf_first_tok;
        for _ in 1..8 {
            cur = eng.forward_batch_decode_slots(&[pf_slot], &[cur])?[0];
            cand_toks.push(cur);
        }
        cand_sha = f32_slice_sha256(&eng.read_logits()?);
        parity_ok = cand_toks == ref_toks && cand_sha == ref_sha;
        if !parity_ok {
            return Err(format!(
                "0-ULP parity MISMATCH: ref_toks={ref_toks:?} cand_toks={cand_toks:?} ref_sha={ref_sha} cand_sha={cand_sha}"
            ));
        }
    }

    itl_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_itl = itl_ms.iter().sum::<f64>() / (itl_ms.len().max(1) as f64);
    let p95_itl = itl_ms[((itl_ms.len() * 95) / 100).min(itl_ms.len().saturating_sub(1))];
    let p99_itl = itl_ms[((itl_ms.len() * 99) / 100).min(itl_ms.len().saturating_sub(1))];
    let max_itl = *itl_ms.last().unwrap_or(&0.0);
    let pf_tok_s = (long_tokens as f64) * 1e3 / pf_total_ms.max(1e-6);

    println!(
        "[bench-prefill-yield] C={decode_slots} long_tokens={long_tokens} yield_chunk={yield_chunk} windows={decode_windows} pf_chunks={pf_chunks} | pf_ms={pf_total_ms:.2} ({pf_tok_s:.1} tok/s) | ITL mean={mean_itl:.2}ms p95={p95_itl:.2}ms p99={p99_itl:.2}ms max={max_itl:.2}ms | parity_0ulp={parity_ok} sha256={cand_sha}"
    );
    Ok(())
}

/// Issue #829: Real-scheduler cold-burst single-flight & active-slot prefix sharing benchmark +
/// `0-ULP` parity + mid-flight leader/follower cancellation harness (`leansonic bench-single-flight`).
pub fn cmd_bench_single_flight(args: &[String]) -> Result<(), String> {
    let mut weights_dir: Option<String> = None;
    let mut n_slots: usize = 8;
    let mut prefix_len: usize = 32_768;
    let mut short_prefix_len: Option<usize> = None;
    let mut short_slots: usize = 0;
    let mut short_first = false;
    let mut barrier_same_round = false;
    let mut suffix_len: usize = 128;
    let mut gen_tokens: usize = 16;
    let mut single_flight = true;
    let mut non_shared = false;
    let mut check_parity = false;
    let mut test_cancel = false;
    let mut stagger_after_first = false;
    let mut test_cow_rewind = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-w" | "--weights" => {
                i += 1;
                weights_dir = Some(args.get(i).cloned().ok_or("missing --weights")?);
            }
            "--slots" | "--seqs" => {
                i += 1;
                n_slots = args
                    .get(i)
                    .ok_or("missing --slots")?
                    .parse()
                    .map_err(|_| "invalid --slots")?;
            }
            "--prefix-len" => {
                i += 1;
                prefix_len = args
                    .get(i)
                    .ok_or("missing --prefix-len")?
                    .parse()
                    .map_err(|_| "invalid --prefix-len")?;
            }
            "--short-prefix-len" => {
                i += 1;
                short_prefix_len = Some(
                    args.get(i)
                        .ok_or("missing --short-prefix-len")?
                        .parse()
                        .map_err(|_| "invalid --short-prefix-len")?,
                );
            }
            "--short-slots" => {
                i += 1;
                short_slots = args
                    .get(i)
                    .ok_or("missing --short-slots")?
                    .parse()
                    .map_err(|_| "invalid --short-slots")?;
            }
            "--short-first" => short_first = true,
            "--barrier" => barrier_same_round = true,
            "--suffix-len" => {
                i += 1;
                suffix_len = args
                    .get(i)
                    .ok_or("missing --suffix-len")?
                    .parse()
                    .map_err(|_| "invalid --suffix-len")?;
            }
            "--gen" => {
                i += 1;
                gen_tokens = args
                    .get(i)
                    .ok_or("missing --gen")?
                    .parse()
                    .map_err(|_| "invalid --gen")?;
            }
            "--no-single-flight" => single_flight = false,
            "--non-shared" => non_shared = true,
            "--check" => check_parity = true,
            "--test-cancel" => test_cancel = true,
            "--stagger-active" => stagger_after_first = true,
            "--test-cow-rewind" => test_cow_rewind = true,
            other => return Err(format!("unrecognized bench-single-flight flag `{other}`")),
        }
        i += 1;
    }

    let dir_str = weights_dir.ok_or("bench-single-flight requires --weights <dir>")?;
    let dir = Path::new(&dir_str);
    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = Arc::new(
        QwenBpeTokenizer::load_from_file(&tok_path)
            .map_err(|e| format!("load tokenizer {}: {e}", tok_path.display()))?,
    );
    let max_ctx = (prefix_len + suffix_len + gen_tokens + 256).max(8192);

    // Deterministic synthetic token prompts (`C` slots).
    let base_seq: [u32; 16] = [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838,
        374,
    ];
    let shared_prefix: Vec<u32> = (0..prefix_len)
        .map(|k| base_seq[k % base_seq.len()] + ((k / 16) as u32 % 7))
        .collect();
    let prompts: Vec<Vec<u32>> = (0..n_slots)
        .map(|s| {
            let is_short = short_prefix_len.is_some()
                && short_slots > 0
                && if short_first {
                    s < short_slots
                } else {
                    s >= n_slots.saturating_sub(short_slots)
                };
            let p_len = if is_short {
                short_prefix_len.unwrap_or(prefix_len).min(prefix_len)
            } else {
                prefix_len
            };
            let mut v = Vec::with_capacity(p_len + suffix_len);
            if non_shared {
                for k in 0..p_len {
                    v.push(1000 + ((k + s * 997) as u32 % 40_000));
                }
            } else {
                v.extend_from_slice(&shared_prefix[..p_len]);
            }
            if !(stagger_after_first && s == 0) {
                for k in 0..suffix_len {
                    v.push(5000 + ((s * 257 + k * 13) as u32 % 30_000));
                }
            }
            v
        })
        .collect();

    // Optional solo C=1 0-ULP reference for every slot.
    let mut ref_outputs: Vec<Vec<u32>> = Vec::new();
    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx)?;
    let (vram_free_before_slots, _) = gpu.ctx.mem_info().unwrap_or((0, 0));
    gpu.init_slots(n_slots.max(1))?;
    let (vram_free_after_slots, _) = gpu.ctx.mem_info().unwrap_or((0, 0));

    // Issue #808: End-to-end GPU VMM CoW verification mode (`16K shared prefix x C=4 + mid-prefix
    // 8K CoW Rewind + pos=0 reset + continuation turn`, verifying 100% 0-ULP & physical VRAM savings).
    if test_cow_rewind {
        let mid_pos = (prefix_len / 2).max(512);
        let mut store = GdnPromptEndStore::new(n_slots * 4);
        let mut mgr_mode = GdnRestQuantMode::ExactFp32;
        if let Ok(v) = std::env::var("LEANSONIC_GDN_REST_QUANT") {
            mgr_mode = GdnRestQuantMode::resolve_for_kv(Some(&v), gpu.kv_is_nvfp4());
        }
        // Build prompts: slot 0..C share `prefix_len`; rewind branch shares `mid_pos` + alt suffix.
        let mut rewind_prompt = shared_prefix[..mid_pos].to_vec();
        for k in 0..suffix_len {
            rewind_prompt.push(9000 + ((k * 17) as u32 % 20_000));
        }
        // 1. Cold references on Slot 0 (`0-ULP` oracle with identical chunk boundaries).
        let run_cold_chunked = |eng: &mut Qwen4GpuEngine,
                                p: &[u32],
                                splits: &[usize]|
         -> Result<(Vec<u32>, String), String> {
            eng.reset_slot(0)?;
            let mut off = 0usize;
            for &sp in splits {
                let _ = eng.prefill_slot_chunk(0, &p[off..sp], false)?;
                off = sp;
            }
            let mut cur = eng.prefill_slot_chunk(0, &p[off..], true)?;
            let mut out = vec![cur];
            for _ in 1..gen_tokens {
                cur = eng.forward_batch_decode_slots(&[0], &[cur])?[0];
                out.push(cur);
            }
            let sha = f32_slice_sha256(&eng.read_logits()?);
            Ok((out, sha))
        };
        let mut refs_all = Vec::with_capacity(n_slots);
        for p in &prompts {
            refs_all.push(run_cold_chunked(&mut gpu, p, &[mid_pos, prefix_len])?);
        }
        let ref_rewind = run_cold_chunked(&mut gpu, &rewind_prompt, &[mid_pos])?;
        for s in 0..n_slots {
            gpu.reset_slot(s)?;
        }

        // 2. Leader Slot 0 prefills [0..mid_pos) -> saves mid checkpoint -> prefills [mid_pos..prefix_len)
        //    -> saves full prefix checkpoint.
        let (free_before_prefix, _) = gpu.ctx.mem_info().unwrap_or((0, 0));
        let _ = gpu.prefill_slot_chunk(0, &shared_prefix[..mid_pos], false)?;
        gpu.save_slot_interior_checkpoint(0, &shared_prefix[..mid_pos], mgr_mode, &mut store)?;
        let _ = gpu.prefill_slot_chunk(0, &shared_prefix[mid_pos..], false)?;
        gpu.save_slot_prompt_end_checkpoint(0, &shared_prefix, mgr_mode, &mut store)?;

        // 3. Clone shared prefix into slots 1..C using VMM CoW (`PROT_READ` multi-map!).
        let ckpt_full = store
            .get_for_slot(0, &prompts[1], prefix_len)
            .ok_or("missing full prefix checkpoint")?
            .clone();
        for s in 1..n_slots {
            let restored = gpu.clone_slot_prefix_from_checkpoint(0, s, &ckpt_full)?;
            if restored != prefix_len {
                return Err(format!(
                    "slot {s} clone pos mismatch: {restored} != {prefix_len}"
                ));
            }
        }
        let (vmm_uniq, vmm_logical, vmm_saved) = gpu.vmm_cow_kv_stats();
        let (free_after_share, _) = gpu.ctx.mem_info().unwrap_or((0, 0));

        // 4. Prefill distinct suffixes + decode on all `C` slots; verify 0-ULP!
        let mut cur_toks = Vec::with_capacity(n_slots);
        for (s, p) in prompts.iter().enumerate() {
            cur_toks.push(gpu.prefill_slot_chunk(s, &p[prefix_len..], true)?);
        }
        let mut got_all: Vec<Vec<u32>> = cur_toks.iter().map(|&t| vec![t]).collect();
        for _ in 1..gen_tokens {
            let nexts = gpu.forward_batch_decode(&cur_toks)?;
            for (s, &t) in nexts.iter().enumerate() {
                got_all[s].push(t);
            }
            cur_toks = nexts;
        }
        let mut share_ok = true;
        for s in 0..n_slots {
            if got_all[s] != refs_all[s].0 {
                share_ok = false;
                eprintln!(
                    "[cow-rewind DIAG] shared slot {s} mismatch got={:?} ref={:?}",
                    &got_all[s][..got_all[s].len().min(6)],
                    &refs_all[s].0[..refs_all[s].0.len().min(6)]
                );
            }
        }
        let peer1_last_tok = cur_toks[1];

        // 5. Mid-prefix CoW Rewind on Slot 0 (while slots 1..C STILL hold shared RO pages!)
        //    to `mid_pos`, prefill alt suffix, decode -> verify 0-ULP AND peer slot 1 intact!
        let ckpt_mid = store
            .get_for_slot(0, &rewind_prompt, mid_pos)
            .ok_or("missing mid_pos checkpoint")?
            .clone();
        let rw_pos = gpu.restore_slot_prompt_end_checkpoint(0, &ckpt_mid)?;
        if rw_pos != mid_pos {
            return Err(format!("rewind pos mismatch {rw_pos} != {mid_pos}"));
        }
        let mut rw_cur = gpu.prefill_slot_chunk(0, &rewind_prompt[mid_pos..], true)?;
        let mut rw_got = vec![rw_cur];
        for _ in 1..gen_tokens {
            rw_cur = gpu.forward_batch_decode_slots(&[0], &[rw_cur])?[0];
            rw_got.push(rw_cur);
        }
        let rw_sha = f32_slice_sha256(&gpu.read_logits()?);
        let rewind_ok = rw_got == ref_rewind.0 && rw_sha == ref_rewind.1;

        // Verify Peer Slot 1's shared RO prefix pages were untouched by Slot 0's CoW rewind!
        let peer1_post_next = gpu.forward_batch_decode_slots(&[1], &[peer1_last_tok])?[0];
        let peer1_post_sha = f32_slice_sha256(&gpu.read_logits()?);
        // Compute cold oracle for slot 1 + 1 extra token:
        let (peer1_ref_next, peer1_ref_sha) = {
            gpu.reset_slot(0)?;
            let _ = gpu.prefill_slot_chunk(0, &prompts[1][..mid_pos], false)?;
            let _ = gpu.prefill_slot_chunk(0, &prompts[1][mid_pos..prefix_len], false)?;
            let mut c = gpu.prefill_slot_chunk(0, &prompts[1][prefix_len..], true)?;
            for _ in 1..gen_tokens {
                c = gpu.forward_batch_decode_slots(&[0], &[c])?[0];
            }
            let extra = gpu.forward_batch_decode_slots(&[0], &[c])?[0];
            (extra, f32_slice_sha256(&gpu.read_logits()?))
        };
        let peer_intact_ok = peer1_post_next == peer1_ref_next && peer1_post_sha == peer1_ref_sha;

        // 6. `pos = 0` reset (`drop_shared` on slot 0, `release_all` on idle extra slots) +
        //    fresh continuation turn -> verify 0-ULP!
        for s in 0..n_slots {
            gpu.reset_slot(s)?;
        }
        let (vmm_uniq_after_reset, _, _) = gpu.vmm_cow_kv_stats();
        let cont_got = run_cold_chunked(&mut gpu, &rewind_prompt, &[mid_pos])?;
        let reset_cont_ok = cont_got == ref_rewind;

        println!(
            "[bench-vmm-cow] C={n_slots} prefix={prefix_len} mid={mid_pos} kv={} | init_slots_delta={:.1}MiB share_vram_delta={:.1}MiB vmm_uniq={:.1}MiB vmm_logical={:.1}MiB vmm_saved={:.1}MiB post_reset_uniq={:.1}MiB | share_0ulp={share_ok} rewind_0ulp={rewind_ok} peer_intact_0ulp={peer_intact_ok} reset_cont_0ulp={reset_cont_ok}",
            gpu.kv_mode_label(),
            vram_free_before_slots.saturating_sub(vram_free_after_slots) as f64 / 1048576.0,
            free_before_prefix.saturating_sub(free_after_share) as f64 / 1048576.0,
            vmm_uniq as f64 / 1048576.0,
            vmm_logical as f64 / 1048576.0,
            vmm_saved as f64 / 1048576.0,
            vmm_uniq_after_reset as f64 / 1048576.0,
        );
        if !(share_ok && rewind_ok && peer_intact_ok && reset_cont_ok) {
            return Err("bench-vmm-cow 0-ULP parity FAIL".into());
        }
        return Ok(());
    }
    if check_parity {
        for p in &prompts {
            gpu.reset_slot(0)?;
            let mut cur = gpu.prefill_slot_chunk(0, p, true)?;
            let mut out = Vec::with_capacity(gen_tokens);
            let mut in_think = false;
            for _ in 0..gen_tokens {
                if should_stop_qwen4_chat_token(cur, in_think) {
                    break;
                }
                if cur == QWEN_TOK_THINK_OPEN {
                    in_think = true;
                } else if cur == QWEN_TOK_THINK_CLOSE {
                    in_think = false;
                }
                out.push(cur);
                if out.len() >= gen_tokens {
                    break;
                }
                cur = gpu.forward_batch_decode_slots(&[0], &[cur])?[0];
            }
            ref_outputs.push(out);
        }
        // Reset ALL slots completely cold before launching the real scheduler!
        for s in 0..n_slots {
            gpu.reset_slot(s)?;
        }
    }

    std::env::set_var(
        "LEANSONIC_SINGLE_FLIGHT_PREFIX",
        if single_flight { "1" } else { "0" },
    );

    let (tx, rx) = mpsc::channel::<Q4Job>();
    let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
    let yield_cfg = PrefillYieldConfig::default();
    let stats_bg = Arc::clone(&yield_stats);
    let tok_bg = Arc::clone(&tok);

    let mut rxs: Vec<Option<Receiver<Q4Event>>> = Vec::with_capacity(n_slots);
    let mut cancels: Vec<Arc<AtomicBool>> = Vec::with_capacity(n_slots);
    let mut launch_times: Vec<Instant> = Vec::with_capacity(n_slots);

    // Issue #1045: When `--barrier` is set (and not staggering), enqueue ALL prompts into `tx`
    // BEFORE spawning `qwen4_scheduler` so every request enters the exact same admission round.
    let mut sched_handle_opt = None;
    let spawn_sched = |gpu_in: Qwen4GpuEngine,
                       tok_in: Arc<QwenBpeTokenizer>,
                       rx_in: Receiver<Q4Job>,
                       stats_in: Arc<Mutex<PrefillYieldStats>>| {
        thread::spawn(move || {
            let _ = qwen4_scheduler(
                gpu_in,
                tok_in,
                rx_in,
                n_slots,
                yield_cfg,
                0,
                PromptParkMode::Auto,
                None,
                stats_in,
            );
        })
    };
    let mut gpu_opt = Some(gpu);
    let mut rx_opt = Some(rx);
    if !barrier_same_round || stagger_after_first {
        sched_handle_opt = Some(spawn_sched(
            gpu_opt.take().unwrap(),
            Arc::clone(&tok_bg),
            rx_opt.take().unwrap(),
            Arc::clone(&stats_bg),
        ));
    }

    let t_burst = Instant::now();

    for (s, prompt) in prompts.iter().enumerate() {
        if stagger_after_first && s == 1 {
            // Wait until slot 0 emits its first token (enters Active decode) so followers 1..C-1
            // specifically exercise live Active-slot immutable prefix cloning!
            if let Some(rx0) = rxs[0].as_ref() {
                loop {
                    let first = rx0
                        .recv()
                        .map_err(|_| "slot 0 channel closed".to_string())?;
                    match first {
                        Q4Event::PromptMeta { .. } => continue,
                        Q4Event::Error(e) => return Err(format!("slot 0 error: {e}")),
                        _ => break,
                    }
                }
            }
        }
        let (ev_tx, ev_rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        launch_times.push(Instant::now());
        tx.send(Q4Job {
            prompt: prompt.clone(),
            max_new: gen_tokens,
            starts_in_thinking: false,
            forbid_thinking: false,
            static_allow_bitset: None,
            script_filter: None,
            tool_enforcer: None,
            grammar: None,
            rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730::disabled(),
            reasoning_budget_tokens: None,
            cancel: Arc::clone(&cancel),
            events: ev_tx,
        })
        .map_err(|_| "scheduler channel closed".to_string())?;
        rxs.push(Some(ev_rx));
        cancels.push(cancel);
    }
    if sched_handle_opt.is_none() {
        sched_handle_opt = Some(spawn_sched(
            gpu_opt.take().unwrap(),
            tok_bg,
            rx_opt.take().unwrap(),
            stats_bg,
        ));
    }
    let sched_handle = sched_handle_opt.unwrap();

    if test_cancel && n_slots >= 3 {
        // Cancel Follower 1 immediately (before slot acquisition) and Leader 0 after 15ms
        // (mid-prefill) to verify zero-slot follower drop + immediate live leader promotion!
        cancels[1].store(true, Ordering::Relaxed);
        thread::sleep(Duration::from_millis(15));
        cancels[0].store(true, Ordering::Relaxed);
    }

    let mut ttfts_ms: Vec<f64> = Vec::new();
    let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
    let mut parity_ok = true;
    let mut first_mismatch: Option<usize> = None;

    // Collect every slot's token stream in parallel threads so TTFT timestamps are exact!
    let mut collectors = Vec::new();
    for (s, rx_opt) in rxs.into_iter().enumerate() {
        let Some(ev_rx) = rx_opt else { continue };
        let t0 = launch_times[s];
        let is_cancelled = test_cancel && n_slots >= 3 && (s == 0 || s == 1);
        let skip_first_already_read = stagger_after_first && s == 0;
        collectors.push(thread::spawn(
            move || -> Result<(usize, f64, Vec<u32>), String> {
                let mut toks = Vec::new();
                let mut ttft: Option<f64> = None;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        Q4Event::PromptMeta { .. } => {}
                        Q4Event::Token(t) => {
                            if ttft.is_none() {
                                ttft = Some(t0.elapsed().as_secs_f64() * 1e3);
                            }
                            toks.push(t);
                        }
                        Q4Event::Done(_) => break,
                        Q4Event::Error(e) => return Err(format!("slot {s} error: {e}")),
                    }
                }
                if is_cancelled || skip_first_already_read {
                    Ok((s, ttft.unwrap_or(0.0), toks))
                } else {
                    Ok((s, ttft.unwrap_or(t0.elapsed().as_secs_f64() * 1e3), toks))
                }
            },
        ));
    }

    for h in collectors {
        let (s, ttft, toks) = h.join().map_err(|_| "collector thread panicked")??;
        let is_cancelled = test_cancel && n_slots >= 3 && (s == 0 || s == 1);
        if !(is_cancelled || (stagger_after_first && s == 0)) {
            ttfts_ms.push(ttft);
        }
        outputs[s] = toks;
    }

    let total_ms = t_burst.elapsed().as_secs_f64() * 1e3;
    drop(tx);
    let _ = sched_handle.join();

    if check_parity {
        for s in 0..n_slots {
            if (test_cancel && n_slots >= 3 && (s == 0 || s == 1))
                || (stagger_after_first && s == 0)
            {
                continue;
            }
            if outputs[s] != ref_outputs[s] {
                parity_ok = false;
                let diff_pos = outputs[s]
                    .iter()
                    .zip(ref_outputs[s].iter())
                    .position(|(a, b)| a != b);
                eprintln!(
                    "[bench-single-flight DIAG] slot={s} diff_pos={diff_pos:?} got_len={} ref_len={} got={:?} ref={:?}",
                    outputs[s].len(),
                    ref_outputs[s].len(),
                    &outputs[s][..outputs[s].len().min(6)],
                    &ref_outputs[s][..ref_outputs[s].len().min(6)],
                );
                if first_mismatch.is_none() {
                    first_mismatch = Some(s);
                }
            }
        }
    }

    ttfts_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = ttfts_ms.get(ttfts_ms.len() / 2).copied().unwrap_or(0.0);
    let p95 = ttfts_ms
        .get(((ttfts_ms.len() * 95) / 100).min(ttfts_ms.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);
    let mut flat_bytes = Vec::new();
    for (s, out) in outputs.iter().enumerate() {
        if test_cancel && n_slots >= 3 && (s == 0 || s == 1) {
            continue;
        }
        for &t in out {
            flat_bytes.extend_from_slice(&t.to_le_bytes());
        }
    }
    let sha = leansonic_core::sha256::sha256_hex(&flat_bytes);

    println!(
        "[bench-single-flight] sf={single_flight} non_shared={non_shared} stagger_active={stagger_after_first} test_cancel={test_cancel} C={n_slots} prefix={prefix_len} suffix={suffix_len} gen={gen_tokens} | ttft_p50={p50:.2}ms ttft_p95={p95:.2}ms total={total_ms:.2}ms | parity_0ulp={parity_ok} mismatch={first_mismatch:?} sha256={sha}"
    );
    if check_parity && !parity_ok {
        return Err(format!(
            "bench-single-flight 0-ULP parity FAIL on slot {:?}",
            first_mismatch
        ));
    }
    Ok(())
}
