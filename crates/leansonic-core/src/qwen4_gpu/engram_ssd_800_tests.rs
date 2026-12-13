use super::*;

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_MODEL_DIR"]
fn bench_engram_ssd_verify_800() {
    use crate::engram_ssd::SsdVerifyGatherMode;
    use crate::qwen_bpe::QwenBpeTokenizer;
    use std::time::Instant;

    fn read_vmrss_kib() -> u64 {
        #[cfg(target_os = "linux")]
        {
            if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
                for line in s.lines() {
                    if let Some(rest) = line.strip_prefix("VmRSS:") {
                        if let Some(tok) = rest.split_whitespace().next() {
                            if let Ok(v) = tok.parse::<u64>() {
                                return v;
                            }
                        }
                    }
                }
            }
        }
        0
    }

    fn pct(sorted: &[f64], p: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    let dir = std::env::var("Q4_TEST_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_TEST_DF2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let c: usize = std::env::var("Q4_800_C")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let gen_toks: usize = std::env::var("Q4_800_GEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let prompt_toks: usize = std::env::var("Q4_800_PROMPT_TOKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let rounds: usize = std::env::var("Q4_800_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let workload = std::env::var("Q4_800_WORKLOAD").unwrap_or_else(|_| "diverse".to_string());
    let mode_cmd = std::env::var("Q4_800_MODE").unwrap_or_else(|_| "abba".to_string());
    let cand_arm = std::env::var("Q4_800_CAND").unwrap_or_else(|_| "C".to_string());
    let workers: usize = std::env::var("Q4_800_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let thresh: usize = std::env::var("Q4_800_THRESH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);

    let tok_path = {
        let direct = std::path::Path::new(&dir).join("tokenizer.json");
        if direct.exists() {
            direct
        } else {
            std::path::Path::new(&dir).join("tokenizer-compat/tokenizer.json")
        }
    };
    let tokenizer = QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer.json");

    // 32 distinct realistic code & Japanese technical prompts (~1K tokens each) so Engram n-grams
    // reflect authentic multi-tenant diversity rather than synthetic periodic integers.
    let topics: &[&str] = &[
        "Rust lock-free ring buffer with atomic acquire/release memory ordering and ABA prevention in high-throughput audio pipelines.",
        "CUDA Blackwell sm_120a tcgen05 NVFP4 GEMM warp specialization, TMA multicast, shared memory swizzling, and register pressure avoidance.",
        "Linux io_uring vs O_DIRECT pread queue depth scaling on PCIe Gen4 NVMe namespaces with ext4 extent trees and page-cache bypass.",
        "Lean 4 constructive proof techniques for 64-bit integer overflow bounds, modular arithmetic invariants, and zero-sorry CI verification.",
        "日本語での自然言語処理におけるサブワードBPEトークナイザの最適化と、バイト対マージ表の直接参照による遅延削減について詳しく説明してください。",
        "分散データベースにおけるRaft合意アルゴリズムのリーダー選出、ログ複製、スナップショット圧縮、およびネットワーク分断時の安全性保証を設計してください。",
        "PostgreSQL の MVCC、VACUUM、HOT 更新、および B-Tree インデックスのページ分割による書き込み増幅を抑制する実践的なスキーマ設計指針を述べてください。",
        "Transformer 推論エンジンにおける PagedAttention、KV キャッシュの NVFP4 量子化、および長文コンテキストでのスパース注意選択の精度劣化対策を解説してください。",
        "Python asyncio event loop internals, epoll edge-triggered wakeups, TaskGroup structured concurrency, and zero-copy memoryview buffers.",
        "C++20 coroutines, symmetric transfer, custom promise_type allocators, and lock-free work-stealing thread pool scheduling.",
        "コンパイラ最適化における SSA 形式、レジスタ割り付けのグラフ彩色、ループ不変コード移動、および SIMD 自動ベクトル化の制約条件を比較してください。",
        "WebAssembly System Interface (WASI) コンポーネントモデルにおけるメモリ隔離、線形メモリ境界検査、およびホスト関数呼び出しオーバーヘッドの削減手法。",
        "暗号学的ハッシュ関数 SHA-256 と BLAKE3 の圧縮関数構造、Merkle 木による並列検証、および AVX-512 命令によるスループット向上。",
        "リアルタイム音声認識における Conformer エンコーダ、ストリーミング CTC/Transducer デコーディング、および遅延制約下のビームサーチ実装。",
        "Kubernetes スケジューラのフィルタリング・スコアリング拡張、GPU トポロジ認識スケジューリング、および Pod Priority と Preemption の挙動解析。",
        "HTTP/3 と QUIC プロトコルにおける 0-RTT ハンドシェイク、ストリーム多重化による Head-of-Line Blocking 解消、および輻輳制御 BBRv2 の動作原理。",
        "Linux カーネルの仮想メモリ管理、TLB シュートダウン、Transparent Huge Pages (THP)、および mmap/munmap 時のページフォルトコスト分析。",
        "グラフニューラルネットワークにおける大規模疎行列積 (SpMM) の CSR/CSC 形式変換、ロードバランシング、およびキャッシュ局所性の改善。",
        "金融高頻度取引システムにおけるカーネルバイパス DPDK、キャッシュライン整列、分岐予測ミス削減、および決定論的テールレイテンシ制御。",
        "ロボット制御のためのモデル予測制御 (MPC)、二次計画法ソルバのウォームスタート、および組み込みリアルタイム OS での周期実行保証。",
        "Go ランタイムの M:N スケジューラ、work-stealing ローカル実行キュー、三色マーク＆スイープ GC のライトバリア、およびスタック拡張の仕組み。",
        "量子誤り訂正符号（表面符号）のシンドローム測定、最小重み完全マッチング (MWPM) デコーダ、および閾値定理の物理的意味を解説してください。",
        "画像圧縮規格 AV1 のブロック分割木、方向性イントラ予測、ループフィルタ CDEF、およびハードウェアデコーダでのパイプライン並列化。",
        "形式検証ツール SMT ソルバ (Z3) における DPLL(T) アーキテクチャ、線形実数算術理論ソルバ、およびビットベクタ制約のビットブラスティング。",
        "エッジデバイス向けニューラルネットワーク蒸留、構造化プルーニング、INT4 グループ量子化、およびキャリブレーションデータ選択のベストプラクティス。",
        "ブラウザレンダリングエンジンのレイアウト・ペイント・コンポジット各段階、GPU 合成レイヤ昇格条件、および INP / LCP 改善のための非同期スケジューリング。",
        "分散トレーシング OpenTelemetry のコンテキスト伝播、テールベースサンプリング、高カーディナリティ属性によるストレージ圧迫対策。",
        "衛星通信における低軌道コンステレーションのルーティング、ドップラーシフト補償、および雨域減衰を考慮した適応変調符号化 (ACM)。",
        "バイオインフォマティクスにおける BWT / FM-index を用いた高速リードマッピング、動的計画法 Smith-Waterman の GPU 高速化手法。",
        "音響信号処理における短時間フーリエ変換 (STFT)、ウィーナーフィルタによる雑音抑圧、および低遅延オーバーラップ加算法の窓関数設計。",
        "ストレージシステムの LSM-Tree におけるコンパクション戦略 (Leveled vs Tiered)、ブルームフィルタの偽陽性率最適化、および WAL グループコミット。",
        "自動運転の点群処理 (LiDAR) におけるボクセルダウンサンプリング、ICP 位置合わせ、およびマルチセンサ融合カルマンフィルタの数値安定性。",
    ];

    let build_prompt = |slot_idx: usize| -> Vec<u32> {
        let topic = if workload == "warm" {
            topics[0]
        } else if workload == "diverse_alt" {
            topics[(slot_idx * 7 + 5) % topics.len()]
        } else {
            topics[slot_idx % topics.len()]
        };
        let mut text = String::with_capacity(prompt_toks * 5);
        text.push_str("<|im_start|>system\nYou are a concise, precise systems engineer.<|im_end|>\n<|im_start|>user\n");
        let mut rep = 0usize;
        while text.len() < prompt_toks * 5 {
            if workload == "warm" {
                text.push_str(&format!(
                    "Section {rep}: Analyze architecture, bottlenecks, memory layout, and edge cases for: {topic}\n"
                ));
            } else if workload == "diverse_alt" {
                let aux = topics[(slot_idx * 5 + rep * 11 + 3) % topics.len()];
                text.push_str(&format!(
                    "Audit #{slot_idx}-{rep}: Design a fault-tolerant production benchmark contrasting ({topic}) with ({aux}) covering latency percentiles, memory bounds, and failure recovery.\n"
                ));
            } else {
                let aux = topics[(slot_idx + rep * 3 + 1) % topics.len()];
                text.push_str(&format!(
                    "Case {slot_idx}.{rep}: Compare implementation trade-offs between ({topic}) and ({aux}) with concrete code, equations, and latency numbers.\n"
                ));
            }
            rep += 1;
        }
        text.push_str("Provide a detailed technical answer with code and step-by-step analysis.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
        let mut ids = tokenizer.encode(&text);
        if ids.len() > prompt_toks {
            ids.truncate(prompt_toks);
        }
        ids
    };

    let prompts: Vec<Vec<u32>> = (0..c).map(build_prompt).collect();
    let max_ctx = (prompt_toks + gen_toks * 4 + 512).max(4096).div_ceil(256) * 256;

    let mut eng = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx)
        .expect("load Qwen4GpuEngine");
    eng.init_slots(c).expect("init_slots");
    assert!(
        eng.load_dflash2(Some(std::path::Path::new(&df2_dir)))
            .expect("load_dflash2"),
        "DFlash2 must load"
    );

    let ssd_active = eng.engram_ssd_store().is_some();
    if let Some(st) = eng.engram_ssd_store() {
        println!(
            "[800-CFG] C={c} prompt={prompt_toks} gen={gen_toks} workload={workload} mode={mode_cmd} \
             cand={cand_arm} workers={workers} thresh={thresh} ssd=true odirect={} cache_mib={} row_bytes={}",
            st.any_odirect_active(),
            st.cache_budget_bytes() / (1024 * 1024),
            st.row_bytes()
        );
    } else {
        println!(
            "[800-CFG] C={c} prompt={prompt_toks} gen={gen_toks} workload={workload} mode={mode_cmd} ssd=false (RAM)"
        );
    }

    #[derive(Clone)]
    struct RunMetrics {
        tok_s: f64,
        avg_eff_m: f64,
        avg_acc: f64,
        win_p50_ms: f64,
        win_p95_ms: f64,
        itl_p95_ms: f64,
        gather_p50_ms: f64,
        gather_p95_ms: f64,
        gather_sum_ms: f64,
        decode_sum_ms: f64,
        total_refs: usize,
        total_hits: usize,
        total_unique_misses: usize,
        total_io_ops: usize,
        total_io_bytes: u64,
        parity_hash: u64,
        vram_used_mib: f64,
        rss_mib: f64,
    }

    let run_trial =
        |eng: &mut Qwen4GpuEngine, mode: SsdVerifyGatherMode, w: usize, th: usize| -> RunMetrics {
            if let Some(st) = eng.engram_ssd_store() {
                st.clear_cache();
                st.set_verify_gather_config(mode, w, th);
                st.set_verify_telemetry(true);
            }

            let slots: Vec<usize> = (0..c).collect();
            let mut cur_toks = vec![0u32; c];
            for (si, &sl) in slots.iter().enumerate() {
                eng.reset_slot(sl).expect("reset_slot");
                cur_toks[si] = eng
                    .prefill_slot_chunk(sl, &prompts[si], true)
                    .expect("prefill_slot_chunk");
            }
            // Drain prefill telemetry (prefill doesn't call verify gather, keep clean anyway)
            if let Some(st) = eng.engram_ssd_store() {
                let _ = st.take_verify_telemetry();
            }

            let mut emitted_counts = vec![0usize; c];
            let mut win_ms = Vec::new();
            let mut itl_ms = Vec::new();
            let mut sum_eff_m = 0usize;
            let mut sum_acc = 0usize;
            let mut sum_drafted = 0usize;
            let mut parity_hash: u64 = 0xcbf2_9ce4_8422_2325;
            let mut total_emitted = 0usize;

            eng.ctx.sync_compute().expect("sync before decode");
            let t_all = Instant::now();
            if c == 1 {
                let mut hist = prompts[0].clone();
                while emitted_counts[0] < gen_toks {
                    let tw = Instant::now();
                    let em = eng
                        .spec_decode_slot_solo(0, &hist, cur_toks[0], 7)
                        .expect("spec_decode_slot_solo");
                    let dt = tw.elapsed().as_secs_f64() * 1e3;
                    win_ms.push(dt);
                    let kk = em.len();
                    itl_ms.push(dt / (kk.max(1) as f64));
                    sum_eff_m += 8;
                    sum_drafted += 7;
                    sum_acc += kk.saturating_sub(1);
                    for nt in em {
                        hist.push(cur_toks[0]);
                        cur_toks[0] = nt;
                        emitted_counts[0] += 1;
                        total_emitted += 1;
                        parity_hash ^= nt as u64;
                        parity_hash = parity_hash.wrapping_mul(0x0100_0000_01b3);
                    }
                }
            } else {
                let target_total = c * gen_toks;
                while total_emitted < target_total {
                    let tw = Instant::now();
                    let res = eng
                        .spec_decode_batch_slots(&slots, &cur_toks, 7)
                        .expect("spec_decode_batch_slots");
                    let dt = tw.elapsed().as_secs_f64() * 1e3;
                    win_ms.push(dt);
                    let mut step_emitted = 0usize;
                    for (si, (em, eff_k, acc)) in res.into_iter().enumerate() {
                        if si == 0 {
                            sum_eff_m += 1 + eff_k;
                        }
                        sum_drafted += eff_k;
                        sum_acc += acc;
                        let kk = em.len();
                        parity_hash ^= (kk as u64) << 32;
                        parity_hash = parity_hash.wrapping_mul(0x0100_0000_01b3);
                        for nt in em {
                            cur_toks[si] = nt;
                            emitted_counts[si] += 1;
                            total_emitted += 1;
                            step_emitted += 1;
                            parity_hash ^= nt as u64;
                            parity_hash = parity_hash.wrapping_mul(0x0100_0000_01b3);
                        }
                    }
                    let mean_k = (step_emitted as f64) / (c as f64);
                    if mean_k > 0.0 {
                        itl_ms.push(dt / mean_k);
                    }
                }
            }
            eng.ctx.sync_compute().expect("sync after decode");
            let decode_sum_ms = t_all.elapsed().as_secs_f64() * 1e3;

            // Fold post-accept PLE history and final target logits (0-ULP) into parity hash!
            for &sl in &slots {
                let (p1, p2) = if sl == 0 {
                    (eng.ple_prev1, eng.ple_prev2)
                } else {
                    let st = &eng.extra_slots[sl - 1];
                    (st.ple_prev1, st.ple_prev2)
                };
                parity_hash ^= (p1 as u64) ^ ((p2 as u64).rotate_left(17));
                parity_hash = parity_hash.wrapping_mul(0x0100_0000_01b3);
            }
            if let Ok(logits) = eng.read_logits() {
                for &v in &logits {
                    parity_hash ^= v.to_bits() as u64;
                    parity_hash = parity_hash.wrapping_mul(0x0100_0000_01b3);
                }
            }

            let stats = eng
                .engram_ssd_store()
                .map(|s| s.take_verify_telemetry())
                .unwrap_or_default();
            let mut gather_ms: Vec<f64> =
                stats.iter().map(|s| (s.gather_ns as f64) / 1e6).collect();
            let gather_sum_ms: f64 = gather_ms.iter().sum();
            let total_refs: usize = stats.iter().map(|s| s.logical_refs).sum();
            let total_hits: usize = stats.iter().map(|s| s.hits).sum();
            let total_unique_misses: usize = stats.iter().map(|s| s.unique_misses).sum();
            let total_io_ops: usize = stats.iter().map(|s| s.io_ops).sum();
            let total_io_bytes: u64 = stats.iter().map(|s| s.io_bytes).sum();

            win_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            itl_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            gather_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());

            let (vf, vt) = eng.ctx.mem_info().unwrap();
            let vram_used_mib = (vt - vf) as f64 / 1048576.0;
            let rss_mib = read_vmrss_kib() as f64 / 1024.0;

            let n_win = win_ms.len().max(1);
            RunMetrics {
                tok_s: (total_emitted as f64) / (decode_sum_ms / 1e3),
                avg_eff_m: (sum_eff_m as f64) / (n_win as f64),
                avg_acc: if sum_drafted > 0 {
                    (sum_acc as f64) / (sum_drafted as f64) * 7.0
                } else {
                    0.0
                },
                win_p50_ms: pct(&win_ms, 0.50),
                win_p95_ms: pct(&win_ms, 0.95),
                itl_p95_ms: pct(&itl_ms, 0.95),
                gather_p50_ms: pct(&gather_ms, 0.50),
                gather_p95_ms: pct(&gather_ms, 0.95),
                gather_sum_ms,
                decode_sum_ms,
                total_refs,
                total_hits,
                total_unique_misses,
                total_io_ops,
                total_io_bytes,
                parity_hash,
                vram_used_mib,
                rss_mib,
            }
        };

    // Warmup GPU & CUDA graphs once before timed runs, then snapshot baseline VRAM & RSS.
    let _ = run_trial(&mut eng, SsdVerifyGatherMode::Serial, workers, thresh);
    let (vf_w, vt_w) = eng.ctx.mem_info().unwrap();
    let vram_used0_mib = (vt_w - vf_w) as f64 / 1048576.0;
    let rss0_mib = read_vmrss_kib() as f64 / 1024.0;

    if mode_cmd == "sweep" {
        let configs = [
            ("ArmA-Serial", SsdVerifyGatherMode::Serial, 1, 8),
            (
                "ArmB-Prewarm-w4",
                SsdVerifyGatherMode::PrewarmParallel,
                4,
                8,
            ),
            (
                "ArmB-Prewarm-w8",
                SsdVerifyGatherMode::PrewarmParallel,
                8,
                8,
            ),
            ("ArmC-w2-t8", SsdVerifyGatherMode::WindowParallel, 2, 8),
            ("ArmC-w4-t8", SsdVerifyGatherMode::WindowParallel, 4, 8),
            ("ArmC-w8-t4", SsdVerifyGatherMode::WindowParallel, 8, 4),
            ("ArmC-w8-t8", SsdVerifyGatherMode::WindowParallel, 8, 8),
            ("ArmC-w8-t16", SsdVerifyGatherMode::WindowParallel, 8, 16),
            ("ArmC-w8-t32", SsdVerifyGatherMode::WindowParallel, 8, 32),
        ];
        let mut base_hash: Option<u64> = None;
        for (label, m, w, th) in configs {
            let r = run_trial(&mut eng, m, w, th);
            if let Some(bh) = base_hash {
                assert_eq!(bh, r.parity_hash, "{label} 0-ULP parity mismatch!");
            } else {
                base_hash = Some(r.parity_hash);
            }
            println!(
                "[800-SWEEP {label}] tok/s={:.1} eff_M={:.2} acc={:.2} | win p50={:.2}ms p95={:.2}ms itl_p95={:.2}ms | \
                 gather p50={:.2}ms p95={:.2}ms sum={:.1}ms/{:.1}ms ({:.1}%) | refs={} hits={} uniq_miss={} io_ops={} io_mib={:.2} | \
                 vram={:.1}MiB (d={:+.2}) rss={:.1}MiB (d={:+.1}) | 0-ULP=PASS",
                r.tok_s,
                r.avg_eff_m,
                r.avg_acc,
                r.win_p50_ms,
                r.win_p95_ms,
                r.itl_p95_ms,
                r.gather_p50_ms,
                r.gather_p95_ms,
                r.gather_sum_ms,
                r.decode_sum_ms,
                r.gather_sum_ms / r.decode_sum_ms * 100.0,
                r.total_refs,
                r.total_hits,
                r.total_unique_misses,
                r.total_io_ops,
                r.total_io_bytes as f64 / 1048576.0,
                r.vram_used_mib,
                r.vram_used_mib - vram_used0_mib,
                r.rss_mib,
                r.rss_mib - rss0_mib,
            );
        }
        return;
    }

    if mode_cmd == "sweep834" {
        let configs = [
            (
                "ArmA-pread-w8",
                SsdVerifyGatherMode::WindowParallel,
                8,
                thresh,
            ),
            (
                "ArmB-pread-w16",
                SsdVerifyGatherMode::WindowParallel,
                16,
                thresh,
            ),
            ("ArmC-uring-qd8", SsdVerifyGatherMode::IoUring, 8, thresh),
            ("ArmC-uring-qd16", SsdVerifyGatherMode::IoUring, 16, thresh),
            ("ArmC-uring-qd32", SsdVerifyGatherMode::IoUring, 32, thresh),
            ("ArmC-uring-qd64", SsdVerifyGatherMode::IoUring, 64, thresh),
        ];
        let mut base_hash: Option<u64> = None;
        for (label, m, w, th) in configs {
            let r = run_trial(&mut eng, m, w, th);
            if let Some(bh) = base_hash {
                assert_eq!(bh, r.parity_hash, "{label} 0-ULP parity mismatch!");
            } else {
                base_hash = Some(r.parity_hash);
            }
            println!(
                "[834-SWEEP {label:<16}] tok/s={:.1} eff_M={:.2} acc={:.2} | win p50={:.2}ms p95={:.2}ms itl_p95={:.2}ms | \
                 gather p50={:.2}ms p95={:.2}ms sum={:.1}ms/{:.1}ms ({:.1}%) | refs={} hits={} uniq_miss={} io_ops={} io_mib={:.2} | \
                 vram={:.1}MiB (d={:+.2}) rss={:.1}MiB (d={:+.1}) | 0-ULP=PASS",
                r.tok_s,
                r.avg_eff_m,
                r.avg_acc,
                r.win_p50_ms,
                r.win_p95_ms,
                r.itl_p95_ms,
                r.gather_p50_ms,
                r.gather_p95_ms,
                r.gather_sum_ms,
                r.decode_sum_ms,
                r.gather_sum_ms / r.decode_sum_ms * 100.0,
                r.total_refs,
                r.total_hits,
                r.total_unique_misses,
                r.total_io_ops,
                r.total_io_bytes as f64 / 1048576.0,
                r.vram_used_mib,
                r.vram_used_mib - vram_used0_mib,
                r.rss_mib,
                r.rss_mib - rss0_mib,
            );
        }
        return;
    }

    if mode_cmd == "abba834" {
        let base_w: usize = std::env::var("Q4_834_BASE_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let cand_mode = if cand_arm.eq_ignore_ascii_case("B") {
            SsdVerifyGatherMode::WindowParallel
        } else {
            SsdVerifyGatherMode::IoUring
        };
        let mut a_toks = Vec::with_capacity(rounds);
        let mut b_toks = Vec::with_capacity(rounds);
        let mut a_gp95 = Vec::with_capacity(rounds);
        let mut b_gp95 = Vec::with_capacity(rounds);
        let mut a_gsum = Vec::with_capacity(rounds);
        let mut b_gsum = Vec::with_capacity(rounds);
        let mut a_itl95 = Vec::with_capacity(rounds);
        let mut b_itl95 = Vec::with_capacity(rounds);
        let mut wins_tok = 0usize;
        let mut wins_gp95 = 0usize;
        let mut ref_hash: Option<u64> = None;

        for r in 0..rounds {
            let (arm_a, arm_b) = if r % 2 == 0 {
                let a = run_trial(
                    &mut eng,
                    SsdVerifyGatherMode::WindowParallel,
                    base_w,
                    thresh,
                );
                let b = run_trial(&mut eng, cand_mode, workers, thresh);
                (a, b)
            } else {
                let b = run_trial(&mut eng, cand_mode, workers, thresh);
                let a = run_trial(
                    &mut eng,
                    SsdVerifyGatherMode::WindowParallel,
                    base_w,
                    thresh,
                );
                (a, b)
            };
            assert_eq!(
                arm_a.parity_hash, arm_b.parity_hash,
                "round {r} 0-ULP mismatch!"
            );
            if let Some(rh) = ref_hash {
                assert_eq!(rh, arm_a.parity_hash, "cross-round determinism drift!");
            } else {
                ref_hash = Some(arm_a.parity_hash);
            }
            if arm_b.tok_s > arm_a.tok_s {
                wins_tok += 1;
            }
            if arm_b.gather_p95_ms < arm_a.gather_p95_ms {
                wins_gp95 += 1;
            }
            let tok_pct = (arm_b.tok_s - arm_a.tok_s) / arm_a.tok_s * 100.0;
            let gp95_pct = if arm_a.gather_p95_ms > 0.0 {
                (arm_b.gather_p95_ms - arm_a.gather_p95_ms) / arm_a.gather_p95_ms * 100.0
            } else {
                0.0
            };
            let gsum_pct = if arm_a.gather_sum_ms > 0.0 {
                (arm_b.gather_sum_ms - arm_a.gather_sum_ms) / arm_a.gather_sum_ms * 100.0
            } else {
                0.0
            };
            let itl_pct = (arm_b.itl_p95_ms - arm_a.itl_p95_ms) / arm_a.itl_p95_ms * 100.0;
            println!(
                "[834-ABBA r={r}] tok/s: A={:.1} {cand_arm}={:.1} ({:+.2}%) | gather_sum: A={:.1}ms {cand_arm}={:.1}ms ({:+.2}%) | \
                 gather_p95: A={:.2}ms {cand_arm}={:.2}ms ({:+.2}%) | itl_p95: A={:.2}ms {cand_arm}={:.2}ms ({:+.2}%) | \
                 miss={} vram_d={:+.2}MiB rss_d={:+.1}MiB | 0-ULP=PASS",
                arm_a.tok_s, arm_b.tok_s, tok_pct,
                arm_a.gather_sum_ms, arm_b.gather_sum_ms, gsum_pct,
                arm_a.gather_p95_ms, arm_b.gather_p95_ms, gp95_pct,
                arm_a.itl_p95_ms, arm_b.itl_p95_ms, itl_pct,
                arm_b.total_unique_misses,
                arm_b.vram_used_mib - vram_used0_mib,
                arm_b.rss_mib - rss0_mib,
            );
            a_toks.push(arm_a.tok_s);
            b_toks.push(arm_b.tok_s);
            a_gp95.push(arm_a.gather_p95_ms);
            b_gp95.push(arm_b.gather_p95_ms);
            a_gsum.push(arm_a.gather_sum_ms);
            b_gsum.push(arm_b.gather_sum_ms);
            a_itl95.push(arm_a.itl_p95_ms);
            b_itl95.push(arm_b.itl_p95_ms);
        }
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.partial_cmp(y).unwrap());
            v[v.len() / 2]
        };
        let ma_tok = med(&mut a_toks);
        let mb_tok = med(&mut b_toks);
        let ma_gp95 = med(&mut a_gp95);
        let mb_gp95 = med(&mut b_gp95);
        let ma_gsum = med(&mut a_gsum);
        let mb_gsum = med(&mut b_gsum);
        let ma_itl = med(&mut a_itl95);
        let mb_itl = med(&mut b_itl95);
        println!(
            "[834-ABBA SUMMARY] C={c} gen={gen_toks} base=w{base_w} cand={cand_arm}({workers}) rounds={rounds} | \
             tok/s med: A={ma_tok:.1} {cand_arm}={mb_tok:.1} ({:+.2}%, wins={wins_tok}/{rounds}) | \
             gather_sum med: A={ma_gsum:.1}ms {cand_arm}={mb_gsum:.1}ms ({:+.2}%) | \
             gather_p95 med: A={ma_gp95:.2}ms {cand_arm}={mb_gp95:.2}ms ({:+.2}%, wins={wins_gp95}/{rounds}) | \
             itl_p95 med: A={ma_itl:.2}ms {cand_arm}={mb_itl:.2}ms ({:+.2}%) | 0-ULP=PASS",
            (mb_tok - ma_tok) / ma_tok * 100.0,
            if ma_gsum > 0.0 { (mb_gsum - ma_gsum) / ma_gsum * 100.0 } else { 0.0 },
            if ma_gp95 > 0.0 { (mb_gp95 - ma_gp95) / ma_gp95 * 100.0 } else { 0.0 },
            (mb_itl - ma_itl) / ma_itl * 100.0,
        );
        return;
    }

    if mode_cmd == "memcheck834" {
        let a = run_trial(&mut eng, SsdVerifyGatherMode::WindowParallel, 8, thresh);
        let c_res = run_trial(&mut eng, SsdVerifyGatherMode::IoUring, workers, thresh);
        assert_eq!(
            a.parity_hash, c_res.parity_hash,
            "memcheck834 0-ULP mismatch"
        );
        println!(
            "[834-MEMCHECK PASS] C={c} gen={gen_toks} A(w8)={:.1} tok/s C(uring qd={workers})={:.1} tok/s miss={} 0-ULP=PASS",
            a.tok_s, c_res.tok_s, c_res.total_unique_misses
        );
        return;
    }

    if mode_cmd == "memcheck" {
        let a = run_trial(&mut eng, SsdVerifyGatherMode::Serial, workers, thresh);
        let c_res = run_trial(
            &mut eng,
            SsdVerifyGatherMode::WindowParallel,
            workers,
            thresh,
        );
        assert_eq!(a.parity_hash, c_res.parity_hash, "memcheck 0-ULP mismatch");
        println!(
            "[800-MEMCHECK PASS] C={c} gen={gen_toks} A={:.1} tok/s C={:.1} tok/s miss={} 0-ULP=PASS",
            a.tok_s, c_res.tok_s, c_res.total_unique_misses
        );
        return;
    }

    let cand_mode = if cand_arm.eq_ignore_ascii_case("B") {
        SsdVerifyGatherMode::PrewarmParallel
    } else {
        SsdVerifyGatherMode::WindowParallel
    };

    let mut a_toks = Vec::with_capacity(rounds);
    let mut b_toks = Vec::with_capacity(rounds);
    let mut a_gp95 = Vec::with_capacity(rounds);
    let mut b_gp95 = Vec::with_capacity(rounds);
    let mut a_itl95 = Vec::with_capacity(rounds);
    let mut b_itl95 = Vec::with_capacity(rounds);
    let mut a_wp95 = Vec::with_capacity(rounds);
    let mut b_wp95 = Vec::with_capacity(rounds);
    let mut wins_tok = 0usize;
    let mut wins_gp95 = 0usize;
    let mut ref_hash: Option<u64> = None;

    for r in 0..rounds {
        let (arm_a, arm_b) = if r % 2 == 0 {
            let a = run_trial(&mut eng, SsdVerifyGatherMode::Serial, workers, thresh);
            let b = run_trial(&mut eng, cand_mode, workers, thresh);
            (a, b)
        } else {
            let b = run_trial(&mut eng, cand_mode, workers, thresh);
            let a = run_trial(&mut eng, SsdVerifyGatherMode::Serial, workers, thresh);
            (a, b)
        };

        assert_eq!(
            arm_a.parity_hash, arm_b.parity_hash,
            "round {r} 0-ULP token/acc/history mismatch!"
        );
        if let Some(rh) = ref_hash {
            assert_eq!(rh, arm_a.parity_hash, "cross-round determinism drift!");
        } else {
            ref_hash = Some(arm_a.parity_hash);
        }

        if arm_b.tok_s > arm_a.tok_s {
            wins_tok += 1;
        }
        if arm_b.gather_p95_ms < arm_a.gather_p95_ms {
            wins_gp95 += 1;
        }
        let tok_pct = (arm_b.tok_s - arm_a.tok_s) / arm_a.tok_s * 100.0;
        let gp95_pct = if arm_a.gather_p95_ms > 0.0 {
            (arm_b.gather_p95_ms - arm_a.gather_p95_ms) / arm_a.gather_p95_ms * 100.0
        } else {
            0.0
        };
        let itl_pct = (arm_b.itl_p95_ms - arm_a.itl_p95_ms) / arm_a.itl_p95_ms * 100.0;
        println!(
            "[800-ABBA r={r}] tok/s: A={:.1} {cand_arm}={:.1} ({:+.2}%) | gather_p95: A={:.2}ms {cand_arm}={:.2}ms ({:+.2}%) | \
             win_p95: A={:.2}ms {cand_arm}={:.2}ms | itl_p95: A={:.2}ms {cand_arm}={:.2}ms ({:+.2}%) | \
             gather_share: A={:.1}% {cand_arm}={:.1}% | miss={} io_mib={:.2} | vram_d={:+.2}MiB rss_d={:+.1}MiB | 0-ULP=PASS",
            arm_a.tok_s,
            arm_b.tok_s,
            tok_pct,
            arm_a.gather_p95_ms,
            arm_b.gather_p95_ms,
            gp95_pct,
            arm_a.win_p95_ms,
            arm_b.win_p95_ms,
            arm_a.itl_p95_ms,
            arm_b.itl_p95_ms,
            itl_pct,
            arm_a.gather_sum_ms / arm_a.decode_sum_ms * 100.0,
            arm_b.gather_sum_ms / arm_b.decode_sum_ms * 100.0,
            arm_b.total_unique_misses,
            arm_b.total_io_bytes as f64 / 1048576.0,
            arm_b.vram_used_mib - vram_used0_mib,
            arm_b.rss_mib - rss0_mib,
        );

        a_toks.push(arm_a.tok_s);
        b_toks.push(arm_b.tok_s);
        a_gp95.push(arm_a.gather_p95_ms);
        b_gp95.push(arm_b.gather_p95_ms);
        a_itl95.push(arm_a.itl_p95_ms);
        b_itl95.push(arm_b.itl_p95_ms);
        a_wp95.push(arm_a.win_p95_ms);
        b_wp95.push(arm_b.win_p95_ms);
    }

    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        v[v.len() / 2]
    };
    let ma_tok = med(&mut a_toks);
    let mb_tok = med(&mut b_toks);
    let ma_gp95 = med(&mut a_gp95);
    let mb_gp95 = med(&mut b_gp95);
    let ma_itl = med(&mut a_itl95);
    let mb_itl = med(&mut b_itl95);
    let ma_wp95 = med(&mut a_wp95);
    let mb_wp95 = med(&mut b_wp95);
    let tok_d = (mb_tok - ma_tok) / ma_tok * 100.0;
    let gp95_d = if ma_gp95 > 0.0 {
        (mb_gp95 - ma_gp95) / ma_gp95 * 100.0
    } else {
        0.0
    };
    let itl_d = (mb_itl - ma_itl) / ma_itl * 100.0;
    println!(
        "[800-SUMMARY] ssd={ssd_active} C={c} workload={workload} cand={cand_arm} w={workers} th={thresh} | \
         tok/s: {ma_tok:.1} -> {mb_tok:.1} ({tok_d:+.2}%, {wins_tok}/{rounds}) | \
         gather_p95: {ma_gp95:.2} -> {mb_gp95:.2} ms ({gp95_d:+.2}%, {wins_gp95}/{rounds}) | \
         win_p95: {ma_wp95:.2} -> {mb_wp95:.2} ms | \
         itl_p95: {ma_itl:.2} -> {mb_itl:.2} ms ({itl_d:+.2}%) | 0-ULP=100% PASS"
    );
}
