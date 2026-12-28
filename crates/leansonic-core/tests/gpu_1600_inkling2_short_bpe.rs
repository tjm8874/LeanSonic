//! Issue `#1600` Real Blackwell Verification: Inkling-2-Mini Short-Piece `< 128 B` BPE
//! Adjacent-Rank Caching (Arm B) vs Legacy (Arm A) vs Lowered `merge_long_piece` (Arm C).
//!
//! Run on `RTX PRO 5000 72 GB` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
//! ```bash
//! INK2_1600_MODEL=/models/canonical/inkling2-original \
//!   cargo test --release -p leansonic-core --test gpu_1600_inkling2_short_bpe -- --ignored --nocapture
//! ```

use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use leansonic_core::tiktoken::{TiktokenBpe, TiktokenShortMergeMode1600};
use std::path::Path;
use std::time::Instant;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + official Inkling-2-Mini weights"]
fn gpu_1600_inkling2_short_bpe_pro5000() -> Result<(), String> {
    let dir_str = std::env::var("INK2_1600_MODEL")
        .unwrap_or_else(|_| "/models/canonical/inkling2-original".to_string());
    let dir = Path::new(&dir_str);
    let pairs: usize = std::env::var("INK2_1600_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    let tok = TiktokenBpe::from_model_dir(dir).map_err(|e| format!("{e}"))?;

    let jp_block = "国際物流運賃照会貨物追跡番号確認・通関申告書明細・海上コンテナ輸送契約条件および港湾荷役料金精算報告書。荷送人：東京海運株式会社、荷受人：大阪物流センター、品目：精密半導体製造装置部品、数量：128箱、総重量：4850kg。";
    let mut jp_2k = String::new();
    while jp_2k.len() < 5_400 {
        jp_2k.push_str(jp_block);
        jp_2k.push('\n');
    }
    let mut jp_16k = String::new();
    while jp_16k.len() < 42_000 {
        jp_16k.push_str(jp_block);
        jp_16k.push('\n');
    }
    let mut jp_32k = String::new();
    while jp_32k.len() < 84_000 {
        jp_32k.push_str(jp_block);
        jp_32k.push('\n');
    }
    let code_block = "fn calculate_speculative_verification_prefix_checksum_accumulator(long_identifier_name_alpha_beta_gamma: &[u32], secondary_threshold_configuration_parameter: usize) -> usize { long_identifier_name_alpha_beta_gamma.len() + secondary_threshold_configuration_parameter }\n";
    let mut code_32k = String::new();
    while code_32k.len() < 96_000 {
        code_32k.push_str(code_block);
    }
    let en_block = "The Blackwell streaming multiprocessor pairs asynchronous tensor memory transfers with shared memory swizzling so long conversational transcripts reuse cached prefix blocks cleanly.\n";
    let mut en_32k = String::new();
    while en_32k.len() < 120_000 {
        en_32k.push_str(en_block);
    }
    let punct_edge = "abc!!!///\n\r\n日本語🇯🇵e\u{0301}====----____".repeat(256);

    let workloads: Vec<(&str, &str)> = vec![
        ("jp_2k", &jp_2k),
        ("jp_16k", &jp_16k),
        ("jp_32k", &jp_32k),
        ("code_32k", &code_32k),
        ("en_32k", &en_32k),
        ("edge_utf8_crlf", &punct_edge),
    ];

    // =========================================================================
    // PART 1: Official 200K Vocab 0-ULP Parity & A / B / B(min8) / C(heap) ABBA
    // =========================================================================
    eprintln!("=== [#1600 PART 1] Official Inkling-2-Mini tokenizer.model Parity & Encode ABBA (N={pairs}) ===");
    let modes = [
        ("A_legacy", TiktokenShortMergeMode1600::LegacyScan),
        ("B_cached2", TiktokenShortMergeMode1600::CachedAdjRanks),
        ("B_cached8", TiktokenShortMergeMode1600::CachedAdjRanksMin8),
        ("C_heap16", TiktokenShortMergeMode1600::HeapLongAt(16)),
        ("C_heap32", TiktokenShortMergeMode1600::HeapLongAt(32)),
        ("C_heap64", TiktokenShortMergeMode1600::HeapLongAt(64)),
    ];
    for (name, body) in &workloads {
        let turns = vec![
            ("user", *body),
            ("assistant", "了解しました。"),
            ("user", "要約してください。"),
        ];
        let (ref_ids, ref_spans) = tok.encode_inkling2_chat_turns_with_role_spans_mode_1600(
            &turns,
            "off",
            TiktokenShortMergeMode1600::LegacyScan,
        );
        for (mlbl, m) in &modes[1..] {
            let (ids, spans) =
                tok.encode_inkling2_chat_turns_with_role_spans_mode_1600(&turns, "off", *m);
            assert_eq!(ref_ids, ids, "token ID diff on {name} mode {mlbl}");
            assert_eq!(ref_spans, spans, "RoleSpan diff on {name} mode {mlbl}");
        }
        // Interleaved ABBA encode timings across A, B_cached2, B_cached8, C_heap16/32/64
        let mut results = Vec::new();
        for (mlbl, m) in &modes {
            let mut ts = Vec::with_capacity(pairs);
            for _ in 0..pairs {
                let t0 = Instant::now();
                let _ = tok.encode_inkling2_chat_turns_with_role_spans_mode_1600(&turns, "off", *m);
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            results.push((*mlbl, median(ts)));
        }
        let a_ms = results[0].1;
        eprintln!(
            "[#1600 ENCODE {name:<14} tok={:<5}] A={:.3}ms | B2={:.3}ms ({:+.1}%) | B8={:.3}ms ({:+.1}%) | C16={:.3}ms ({:+.1}%) | C32={:.3}ms ({:+.1}%) | C64={:.3}ms ({:+.1}%)",
            ref_ids.len(),
            a_ms,
            results[1].1, (results[1].1 - a_ms) / a_ms * 100.0,
            results[2].1, (results[2].1 - a_ms) / a_ms * 100.0,
            results[3].1, (results[3].1 - a_ms) / a_ms * 100.0,
            results[4].1, (results[4].1 - a_ms) / a_ms * 100.0,
            results[5].1, (results[5].1 - a_ms) / a_ms * 100.0,
        );
    }

    // =========================================================================
    // PART 2: Real Blackwell RTX PRO 5000 Cached-Resend TTFT ABBA (N=6) + 0-ULP
    // =========================================================================
    eprintln!(
        "\n=== [#1600 PART 2] Real RTX PRO 5000 72GB Cached-Resend TTFT ABBA (N={pairs}) ==="
    );
    let mut eng = Inkling2GpuEngine::load_from_dir_with_spec(dir, 40960, true, 7)?;
    for (name, body) in &[
        ("jp_16k", jp_16k.as_str()),
        ("jp_32k", jp_32k.as_str()),
        ("code_32k", code_32k.as_str()),
        ("en_32k", en_32k.as_str()),
    ] {
        let turns_prev = vec![("user", *body), ("assistant", "了解しました。")];
        let turns_next = vec![
            ("user", *body),
            ("assistant", "了解しました。"),
            ("user", "1行で要約してください。"),
        ];
        let (ids_prev, spans_prev) =
            tok.encode_inkling2_chat_turns_with_role_spans(&turns_prev, "off");

        let run_cached_resend = |eng: &mut Inkling2GpuEngine,
                                 mode: TiktokenShortMergeMode1600|
         -> Result<(f64, f64, Vec<u32>), String> {
            // Re-establish cached prefix on GPU via cold prefill of prev turns (outside TTFT timer)
            eng.reset()?;
            eng.set_basin_kv_authority_spans(&spans_prev);
            let _ = eng.prefill_tokens(&ids_prev)?;
            // Now time client-resend encode + prefix match + GPU delta prefill (TTFT)
            let t0 = Instant::now();
            let (ids_next, spans_next) =
                tok.encode_inkling2_chat_turns_with_role_spans_mode_1600(&turns_next, "off", mode);
            let enc_ms = t0.elapsed().as_secs_f64() * 1e3;
            let reuse = ids_prev
                .iter()
                .zip(ids_next.iter())
                .take_while(|(a, b)| a == b)
                .count();
            eng.set_basin_kv_authority_spans(&spans_next);
            let (first_tok, _p_ms) = eng.prefill_tokens(&ids_next[reuse..])?;
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let (gen, _) = eng.generate_greedy_tokens(first_tok, 16, None, &ids_next, |_| {})?;
            Ok((enc_ms, ttft_ms, gen))
        };

        // Warmup + 0-ULP output parity
        let (_ea, _ta, out_a) =
            run_cached_resend(&mut eng, TiktokenShortMergeMode1600::LegacyScan)?;
        let (_eb, _tb, out_b) =
            run_cached_resend(&mut eng, TiktokenShortMergeMode1600::CachedAdjRanks)?;
        assert_eq!(out_a, out_b, "GPU output token mismatch on {name}");

        let mut enc_a = Vec::with_capacity(pairs);
        let mut enc_b = Vec::with_capacity(pairs);
        let mut ttft_a = Vec::with_capacity(pairs);
        let mut ttft_b = Vec::with_capacity(pairs);
        let mut wins = 0usize;
        for r in 0..pairs {
            let ((ea, ta, _), (eb, tb, _)) = if r % 2 == 0 {
                let ra = run_cached_resend(&mut eng, TiktokenShortMergeMode1600::LegacyScan)?;
                let rb = run_cached_resend(&mut eng, TiktokenShortMergeMode1600::CachedAdjRanks)?;
                (ra, rb)
            } else {
                let rb = run_cached_resend(&mut eng, TiktokenShortMergeMode1600::CachedAdjRanks)?;
                let ra = run_cached_resend(&mut eng, TiktokenShortMergeMode1600::LegacyScan)?;
                (ra, rb)
            };
            if tb < ta {
                wins += 1;
            }
            enc_a.push(ea);
            enc_b.push(eb);
            ttft_a.push(ta);
            ttft_b.push(tb);
        }
        let mea = median(enc_a);
        let meb = median(enc_b);
        let mta = median(ttft_a);
        let mtb = median(ttft_b);
        eprintln!(
            "[#1600 GPU TTFT {name:<10}] encode: {mea:>6.3}->{meb:>6.3}ms ({:+.1}%) | cached_resend_TTFT: {mta:>6.3}->{mtb:>6.3}ms ({:+.2}%, wins={wins}/{pairs})",
            (meb - mea) / mea * 100.0,
            (mtb - mta) / mta * 100.0,
        );
    }
    Ok(())
}
