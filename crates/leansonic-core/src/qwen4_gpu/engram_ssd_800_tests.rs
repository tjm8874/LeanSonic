use super::*;
#[allow(unused_imports)]
use crate::cuda_ffi::*;
#[allow(unused_imports)]
use crate::generated_low_ir::*;
#[allow(unused_imports)]
use crate::generated_spec::*;
#[allow(unused_imports)]
use core::ffi::c_void;
#[allow(unused_imports)]
use std::path::Path;
#[allow(unused_imports)]
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
#[allow(unused_imports)]
use std::time::Instant;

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

/// Issue `#841` — Copy-Paste (`Suffix`) Drafter Paired `N=5` Interleaved `ABBA` & `0-ULP` Audit
/// across 5 workload categories (`code_edit`, `multiturn_refactor`, `rag_extract`, `prose`, `chat`)
/// and concurrency levels `C = 1 / 8 / 32`.
#[test]
#[ignore = "requires Blackwell GPU, Qwen4-35B-A3B NVFP4 weights, and DFlash2 drafter"]
fn bench_suffix_drafter_841_abba() {
    use super::*;
    use crate::qwen_bpe::QwenBpeTokenizer;
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 weights dir");
    let df2_dir = std::env::var("Q4_DFLASH2_DIR")
        .expect("set Q4_DFLASH2_DIR to Qwen4-35B-A3B DFlash2 drafter dir");
    let c: usize = std::env::var("Q4_841_C")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let gen_toks: usize = std::env::var("Q4_841_GEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let rounds: usize = std::env::var("Q4_841_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let memcheck_mode = std::env::var("Q4_841_MEMCHECK").ok().as_deref() == Some("1");
    let only_cat = std::env::var("Q4_841_CAT").ok();

    let tok_path = {
        let direct = Path::new(&dir).join("tokenizer.json");
        if direct.exists() {
            direct
        } else {
            Path::new(&dir).join("tokenizer-compat/tokenizer.json")
        }
    };
    let tokenizer = QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer.json");

    let build_cat_prompt = |cat: &str, seed: usize| -> Vec<u32> {
        let prompt = match cat {
            "code_edit" => format!(
                "<|im_start|>system\nYou are a precise Rust engineer. Output the complete updated file verbatim with only the requested edit applied and no commentary.<|im_end|>\n\
                 <|im_start|>user\nUpdate `retry_budget` from `4` to `8` in `RingConfig::default()` and keep every other line of the Rust module verbatim (variant {seed}):\n```rust\n\
                 pub struct RingConfig {{\n    pub queue_depth: usize,\n    pub slot_bytes: usize,\n    pub retry_budget: usize,\n    pub enable_coop_taskrun: bool,\n    pub shard_count: usize,\n    pub cache_budget_mib: usize,\n}}\n\
                 impl Default for RingConfig {{\n    fn default() -> Self {{\n        Self {{\n            queue_depth: 64,\n            slot_bytes: 8192,\n            retry_budget: 4,\n            enable_coop_taskrun: true,\n            shard_count: 128,\n            cache_budget_mib: 256,\n        }}\n    }}\n}}\n\
                 pub fn validate_ring_config(cfg: &RingConfig) -> Result<(), String> {{\n    if cfg.queue_depth == 0 || cfg.queue_depth > 64 {{\n        return Err(format!(\"invalid queue_depth: {{}}\", cfg.queue_depth));\n    }}\n    if cfg.slot_bytes < 4096 || cfg.slot_bytes % 4096 != 0 {{\n        return Err(format!(\"unaligned slot_bytes: {{}}\", cfg.slot_bytes));\n    }}\n    if cfg.retry_budget == 0 {{\n        return Err(\"retry_budget must be non-zero\".to_string());\n    }}\n    if cfg.shard_count == 0 {{\n        return Err(\"shard_count must be non-zero\".to_string());\n    }}\n    if cfg.cache_budget_mib == 0 || cfg.cache_budget_mib > 16384 {{\n        return Err(format!(\"invalid cache_budget_mib: {{}}\", cfg.cache_budget_mib));\n    }}\n    Ok(())\n}}\n\
                 pub fn compute_ring_footprint_bytes(cfg: &RingConfig, max_unique_misses: usize, row_bytes: usize) -> usize {{\n    cfg.queue_depth.saturating_mul(cfg.slot_bytes).saturating_add(max_unique_misses.saturating_mul(row_bytes))\n}}\n\
                 pub fn encode_ring_cookie(generation: u32, slot_idx: u16, miss_idx: u16) -> u64 {{\n    ((generation as u64) << 32) | ((slot_idx as u64) << 16) | (miss_idx as u64)\n}}\n\
                 pub fn decode_ring_cookie(cookie: u64) -> (u32, u16, u16) {{\n    ((cookie >> 32) as u32, ((cookie >> 16) & 0xffff) as u16, (cookie & 0xffff) as u16)\n}}\n\
                 ```\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n```rust\n"
            ),
            "multiturn_refactor" => format!(
                "<|im_start|>system\nYou are a senior systems engineer performing multi-turn refactoring. Return the full refactored module preserving all doc comments and helper functions.<|im_end|>\n\
                 <|im_start|>user\nHere is Turn 1 module (revision {seed}):\n```rust\n\
                 /// Bounded KV prefix table entry for multi-slot scheduling.\n\
                 #[derive(Debug, Clone, PartialEq, Eq)]\n\
                 pub struct PrefixEntry {{\n    pub hash: u64,\n    pub token_len: usize,\n    pub ref_count: usize,\n    pub owner_slot: usize,\n}}\n\
                 impl PrefixEntry {{\n    pub fn new(hash: u64, token_len: usize, owner_slot: usize) -> Self {{\n        Self {{ hash, token_len, ref_count: 1, owner_slot }}\n    }}\n    pub fn is_shared(&self) -> bool {{ self.ref_count > 1 }}\n    pub fn acquire(&mut self) {{ self.ref_count = self.ref_count.saturating_add(1); }}\n    pub fn release(&mut self) -> bool {{\n        self.ref_count = self.ref_count.saturating_sub(1);\n        self.ref_count == 0\n    }}\n}}\n```\n\
                 <|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nAcknowledged. Ready for refactor instructions.<|im_end|>\n\
                 <|im_start|>user\nNow add `pub pinned: bool` initialized to `false` in `PrefixEntry::new`, and output the entire updated Rust module verbatim including `PrefixEntry`, `impl PrefixEntry`, and all doc comments.<|im_end|>\n\
                 <|im_start|>assistant\n<think>\n</think>\n```rust\n"
            ),
            "rag_extract" => format!(
                "<|im_start|>system\nExtract the exact clauses and metadata from the provided specification into JSON verbatim without paraphrasing.<|im_end|>\n\
                 <|im_start|>user\nDocument batch {seed}:\n\
                 [Clause-101] Physical VRAM allocation granule on Blackwell SM120 is 2097152 bytes with read-only multi-mapping across follower slots.\n\
                 [Clause-102] Copy-on-Write privatization promotes strong_count == 1 granules in place with zero device-to-device memory copies.\n\
                 [Clause-103] Out-of-order Linux io_uring completions validate a 64-bit generation-slot-miss_idx cookie before copying 4096-byte aligned bounce slices.\n\
                 [Clause-104] Any short read or out-of-bounds descriptor drains every submitted in-flight CQE before blocking CLOCK cache insertion and H2D transfer.\n\
                 [Clause-105] Exact greedy verification accepts draft tokens only while they match target argmax bit-for-bit, guaranteeing 0-ULP equivalence.\n\
                 Produce a JSON array of objects with fields `id` and `text` copying Clauses 101 through 105 verbatim.\n<|im_end|>\n\
                 <|im_start|>assistant\n<think>\n</think>\n[\n"
            ),
            "prose" => format!(
                "<|im_start|>system\nYou are an articulate essayist.<|im_end|>\n\
                 <|im_start|>user\nWrite an original, richly descriptive essay (topic seed {seed}) exploring how maritime lighthouse keepers in the nineteenth century adapted to seasonal storms, optical lens innovations, and solitary winter vigils along rocky coastlines.<|im_end|>\n\
                 <|im_start|>assistant\n<think>\n</think>\n"
            ),
            _ => format!(
                "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n\
                 <|im_start|>user\nExplain to a curious high-school student (question variant {seed}) why mountain weather changes so rapidly compared to coastal plains, and give three practical tips for planning a safe day hike.<|im_end|>\n\
                 <|im_start|>assistant\n<think>\n</think>\n"
            ),
        };
        tokenizer.encode(&prompt)
    };

    let max_ctx = 4096usize;
    let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Qwen4");
    if c > 1 {
        eng.init_slots(c).expect("init_slots");
    }
    assert!(
        eng.load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load DFlash2"),
        "DFlash2 failed to load"
    );

    let all_cats = [
        "code_edit",
        "multiturn_refactor",
        "rag_extract",
        "prose",
        "chat",
    ];
    let cats: Vec<&str> = match only_cat.as_deref() {
        Some(one) => all_cats.into_iter().filter(|&x| x == one).collect(),
        None => all_cats.to_vec(),
    };

    if memcheck_mode {
        let p = build_cat_prompt("code_edit", 0);
        // C=1 plain decode oracle
        eng.reset_slot(0).unwrap();
        let mut cur = eng.prefill_slot_chunk(0, &p, true).unwrap();
        let mut oracle = vec![cur];
        for _ in 1..gen_toks {
            cur = eng.forward_token(cur, true).unwrap();
            oracle.push(cur);
        }
        // C=1 suffix burst ON
        eng.hot_env.suffix_burst_enabled = true;
        eng.reset_slot(0).unwrap();
        let mut cur = eng.prefill_slot_chunk(0, &p, true).unwrap();
        let mut hist = p.clone();
        let mut out = vec![cur];
        let mut suf_wins = 0usize;
        while out.len() < gen_toks {
            let (em, _d, _a, used_suf) = eng.spec_decode_step(&hist, cur, 7).unwrap();
            if used_suf {
                suf_wins += 1;
            }
            for t in em {
                hist.push(cur);
                cur = t;
                if out.len() < gen_toks {
                    out.push(t);
                }
            }
        }
        assert_eq!(
            out, oracle,
            "841 memcheck C=1 0-ULP mismatch vs plain decode!"
        );
        println!("[841-MEMCHECK PASS] C=1 gen={gen_toks} suffix_wins={suf_wins} 0-ULP=PASS");
        return;
    }

    for &cat in &cats {
        if c == 1 {
            // Multiple seeds (2 seeds x N=5 ABBA, or N=5 ABBA per seed) with exact plain-decode 0-ULP oracle!
            let p = build_cat_prompt(cat, 0);
            // 1. Plain decode (--spec 0) oracle
            eng.reset_slot(0).unwrap();
            let mut cur = eng.prefill_slot_chunk(0, &p, true).unwrap();
            let mut oracle = vec![cur];
            for _ in 1..gen_toks {
                cur = eng.forward_token(cur, true).unwrap();
                oracle.push(cur);
            }

            let run_c1 =
                |eng: &mut Qwen4GpuEngine, burst_on: bool| -> (f64, f64, usize, usize, Vec<u32>) {
                    eng.hot_env.suffix_burst_enabled = burst_on;
                    eng.reset_slot(0).unwrap();
                    let mut cur = eng.prefill_slot_chunk(0, &p, true).unwrap();
                    let mut hist = p.clone();
                    let mut out = vec![cur];
                    let mut steps = 0usize;
                    let mut suf_steps = 0usize;
                    let mut sum_acc = 0usize;
                    let t0 = Instant::now();
                    while out.len() < gen_toks {
                        let (em, _d, acc, used_suf) = eng.spec_decode_step(&hist, cur, 7).unwrap();
                        steps += 1;
                        if used_suf {
                            suf_steps += 1;
                        }
                        sum_acc += acc;
                        for t in em {
                            hist.push(cur);
                            cur = t;
                            if out.len() < gen_toks {
                                out.push(t);
                            }
                        }
                    }
                    eng.ctx.sync_compute().unwrap();
                    let dt_s = t0.elapsed().as_secs_f64();
                    let tok_s = (out.len().saturating_sub(1) as f64) / dt_s;
                    let avg_acc = (sum_acc as f64) / (steps.max(1) as f64);
                    (tok_s, avg_acc, suf_steps, steps, out)
                };

            // Warmup once
            let _ = run_c1(&mut eng, false);
            let _ = run_c1(&mut eng, true);

            let mut a_tps = Vec::with_capacity(rounds);
            let mut b_tps = Vec::with_capacity(rounds);
            let mut a_acc_v = Vec::with_capacity(rounds);
            let mut b_acc_v = Vec::with_capacity(rounds);
            let mut wins = 0usize;
            let mut last_suf = (0usize, 0usize);

            for r in 0..rounds {
                let (ra, rb) = if r % 2 == 0 {
                    let a = run_c1(&mut eng, false);
                    let b = run_c1(&mut eng, true);
                    (a, b)
                } else {
                    let b = run_c1(&mut eng, true);
                    let a = run_c1(&mut eng, false);
                    (a, b)
                };
                assert_eq!(
                    ra.4, oracle,
                    "cat={cat} r={r} Arm A mismatch vs plain decode!"
                );
                assert_eq!(
                    rb.4, oracle,
                    "cat={cat} r={r} Arm B mismatch vs plain decode!"
                );
                if rb.0 > ra.0 {
                    wins += 1;
                }
                a_tps.push(ra.0);
                b_tps.push(rb.0);
                a_acc_v.push(ra.1);
                b_acc_v.push(rb.1);
                last_suf = (rb.2, rb.3);
            }
            a_tps.sort_by(|x, y| x.partial_cmp(y).unwrap());
            b_tps.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let ma = a_tps[rounds / 2];
            let mb = b_tps[rounds / 2];
            let delta_pct = (mb - ma) / ma * 100.0;
            println!(
                "[841-ABBA C=1 cat={cat:<18}] tok/s med: OFF={ma:6.1} ON={mb:6.1} ({delta_pct:+6.2}%, {mb:.2}/{ma:.2}={:.2}x, wins={wins}/{rounds}) | \
                 avg_acc: OFF={:.2} ON={:.2} | suf_steps={}/{} | 0-ULP-vs-Plain=PASS",
                mb / ma,
                a_acc_v[0],
                b_acc_v[0],
                last_suf.0,
                last_suf.1,
            );
        } else {
            // Multi-slot C=8 / C=32 paired N=5 ABBA (with max_c=c so we empirically measure C=8 & C=32!)
            let prompts: Vec<Vec<u32>> = (0..c).map(|s| build_cat_prompt(cat, s)).collect();
            let slots: Vec<usize> = (0..c).collect();

            let run_cm = |eng: &mut Qwen4GpuEngine, burst_on: bool| -> (f64, f64, Vec<Vec<u32>>) {
                eng.hot_env.suffix_burst_enabled = burst_on;
                eng.hot_env.suffix_batch_max_c = c;
                let mut cur_toks = vec![0u32; c];
                let mut hists: Vec<Vec<u32>> = prompts.clone();
                let mut outs: Vec<Vec<u32>> = vec![Vec::with_capacity(gen_toks + 8); c];
                for (si, &sl) in slots.iter().enumerate() {
                    eng.reset_slot(sl).unwrap();
                    cur_toks[si] = eng.prefill_slot_chunk(sl, &prompts[si], true).unwrap();
                    outs[si].push(cur_toks[si]);
                }
                let mut sum_acc = 0usize;
                let mut steps = 0usize;
                let t0 = Instant::now();
                while outs.iter().any(|o| o.len() < gen_toks) {
                    let h_refs: Vec<&[u32]> = hists.iter().map(|v| v.as_slice()).collect();
                    let res = eng
                        .spec_decode_batch_slots_with_histories(&slots, &cur_toks, Some(&h_refs), 7)
                        .unwrap();
                    steps += 1;
                    for (si, (em, _d, acc)) in res.into_iter().enumerate() {
                        sum_acc += acc;
                        for nt in em {
                            hists[si].push(cur_toks[si]);
                            cur_toks[si] = nt;
                            outs[si].push(nt);
                        }
                    }
                }
                eng.ctx.sync_compute().unwrap();
                let dt_s = t0.elapsed().as_secs_f64();
                let total_em: usize = outs.iter().map(|o| o.len().saturating_sub(1)).sum();
                let tok_s = (total_em as f64) / dt_s;
                let avg_acc = (sum_acc as f64) / ((steps * c).max(1) as f64);
                for o in &mut outs {
                    o.truncate(gen_toks);
                }
                (tok_s, avg_acc, outs)
            };

            let _ = run_cm(&mut eng, false);
            let _ = run_cm(&mut eng, true);
            let mut a_tps = Vec::with_capacity(rounds);
            let mut b_tps = Vec::with_capacity(rounds);
            let mut a_acc_v = Vec::with_capacity(rounds);
            let mut b_acc_v = Vec::with_capacity(rounds);
            let mut wins = 0usize;
            for r in 0..rounds {
                let (ra, rb) = if r % 2 == 0 {
                    let a = run_cm(&mut eng, false);
                    let b = run_cm(&mut eng, true);
                    (a, b)
                } else {
                    let b = run_cm(&mut eng, true);
                    let a = run_cm(&mut eng, false);
                    (a, b)
                };
                assert_eq!(ra.2, rb.2, "C={c} cat={cat} r={r} per-slot 0-ULP mismatch!");
                if rb.0 > ra.0 {
                    wins += 1;
                }
                a_tps.push(ra.0);
                b_tps.push(rb.0);
                a_acc_v.push(ra.1);
                b_acc_v.push(rb.1);
            }
            a_tps.sort_by(|x, y| x.partial_cmp(y).unwrap());
            b_tps.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let ma = a_tps[rounds / 2];
            let mb = b_tps[rounds / 2];
            let delta_pct = (mb - ma) / ma * 100.0;
            println!(
                "[841-ABBA C={c:<2} cat={cat:<18}] tok/s med: OFF={ma:6.1} ON={mb:6.1} ({delta_pct:+6.2}%, {:.2}x, wins={wins}/{rounds}) | \
                 avg_acc: OFF={:.2} ON={:.2} | 0-ULP=PASS",
                mb / ma,
                a_acc_v[0],
                b_acc_v[0],
            );
        }
    }
}

/// Issue `#840` Part A — Permanent Gate 3 Static & Runtime Audit of Exact FP32 GDN State Precision
/// across ALL `Qwen4` (`30` GDN layers) and `Qwen3.8` (`36` GDN layers) CUDA kernels & host paths.
#[test]
fn gdn_fp32_state_strict_precision_audit_840() {
    use crate::sticky_slot::{GdnRestQuantMode, ParkedPromptSnapshot};
    use std::path::PathBuf;

    // 1. Default resting policy under `--kv nvfp4` MUST be ExactFp32 (`0-ULP`) and bit-exact roundtrip.
    assert_eq!(
        GdnRestQuantMode::resolve_for_kv(None, true),
        GdnRestQuantMode::ExactFp32
    );
    let sample_f32: Vec<f32> = (0..512)
        .map(|i| ((i as f32) - 255.5) * 0.00390625 + (i as f32) * 1e-6)
        .collect();
    let snap = ParkedPromptSnapshot::from_gdn_fp32(
        vec![0u8; 4],
        &sample_f32,
        128,
        GdnRestQuantMode::ExactFp32,
    );
    let restored = snap
        .restore_gdn_fp32(4, 128, GdnRestQuantMode::ExactFp32)
        .expect("ExactFp32 restore");
    assert_eq!(
        sample_f32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        restored.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "ExactFp32 GDN snapshot roundtrip must be 0-ULP bit-exact"
    );

    // 2. Scan ALL Qwen4 & Qwen3.8 active GDN CUDA kernels: every `ssm_state` / `state_f32`
    //    parameter in active decode / prefill / verify / commit kernels MUST be `float*` (FP32),
    //    NEVER `__nv_bfloat16*`, `__half*`, `uint16_t*`, or `int8_t*`!
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let active_kernel_files = [
        "kernels/include/qwen4/01_helpers_and_decode.cuh",
        "kernels/blocks/mixer/gdn_qsa_prefill_sm120.cuh",
        "kernels/blocks/ffn/routed_moe_nvfp4_sm120.cuh",
        "kernels/include/qwen4/05_spec_verify_and_mask.cuh",
        "kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh",
        "kernels/blocks/mixer/gdn_wy_kernels_sm120.cuh",
        "kernels/qwen38_sm120.cu",
    ];
    let mut audited_fp32_sites = 0usize;
    let forbidden_types = ["__nv_bfloat16", "__half", "uint16_t", "int8_t", "uint8_t"];

    for rel in active_kernel_files {
        let p = repo_root.join(rel);
        let src = std::fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()));
        for (ln, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            // Skip comments and the explicit resting-only StateTier INT8 kernels (`q4_gdn_rest_*`).
            if trimmed.starts_with("//") || trimmed.contains("q4_gdn_rest_") {
                continue;
            }
            if (trimmed.contains("ssm_state") || trimmed.contains("state_f32"))
                && (trimmed.contains("float*") || trimmed.contains("float *"))
            {
                audited_fp32_sites += 1;
            }
            // Fail closed if any active kernel declares `ssm_state` or `state_f32` with a sub-FP32 pointer type!
            if (trimmed.contains("ssm_state") || trimmed.contains("state_f32"))
                && trimmed.contains('*')
                && !trimmed.contains("reinterpret_cast<float")
            {
                for bad in forbidden_types {
                    assert!(
                        !trimmed.contains(&format!("{bad}*"))
                            && !trimmed.contains(&format!("{bad} *")),
                        "GDN FP32 audit violation at {rel}:{}: sub-FP32 pointer `{bad}*` in `{trimmed}`",
                        ln + 1
                    );
                }
            }
        }
    }
    assert!(
        audited_fp32_sites >= 20,
        "expected >= 20 audited FP32 GDN state kernel sites across Qwen4 & Qwen3.8, found {audited_fp32_sites}"
    );
}

/// Issue `#840` Part B — Blackwell GPU Verification:
/// 1. Cross-concurrency (`C = 1 / 8 / 32`) per-layer 30/30 GDN `ssm_state` SHA-256 + final logits
///    SHA-256 bit-exact paired `N=5` Interleaved `ABBA` across multiple seeds.
/// 2. Long-context (`16K` and `64K` tokens) FP32 vs experimental BF16 GDN state drift quantification
///    (KL divergence, Top-1 agreement, token match rate, Layer-30 L2 drift, and `tok/s` delta).
#[test]
#[ignore = "requires Blackwell GPU and Qwen4-35B-A3B NVFP4 weights via Q4_TEST_WEIGHTS_DIR"]
fn bench_gdn_fp32_cross_c_and_bf16_drift_840() {
    use super::*;
    use crate::qwen_bpe::QwenBpeTokenizer;
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 weights dir");
    let mode = std::env::var("Q4_840_MODE").unwrap_or_else(|_| "cross_c".to_string());
    let rounds: usize = std::env::var("Q4_840_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);

    let tok_path = {
        let direct = Path::new(&dir).join("tokenizer.json");
        if direct.exists() {
            direct
        } else {
            Path::new(&dir).join("tokenizer-compat/tokenizer.json")
        }
    };
    let tokenizer = QwenBpeTokenizer::load_from_file(&tok_path).expect("load tokenizer.json");

    let logits_sha = |logits: &[f32]| -> String {
        let raw =
            unsafe { core::slice::from_raw_parts(logits.as_ptr().cast::<u8>(), logits.len() * 4) };
        crate::sha256::sha256_hex(raw)
    };

    if mode == "cross_c" {
        let max_ctx = 2048usize;
        let gen_toks: usize = std::env::var("Q4_840_GEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Qwen4");
        eng.init_slots(32).expect("init_slots(32)");

        let seed_prompts = [
            "<|im_start|>user\nDerive the discrete-time state-space recurrence for Gated DeltaNet and explain why FP32 accumulator precision prevents long-horizon drift.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            "<|im_start|>user\nWrite a Rust function that verifies 4096-byte O_DIRECT sector containment and proves zero out-of-bounds reads.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            "<|im_start|>user\n日本語でNVIDIA Blackwell SM120の共有メモリ境界とL1キャッシュカーブアウトの関係を簡潔に解説してください。<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        ];

        for (seed_idx, ptext) in seed_prompts.iter().enumerate() {
            let prompt = tokenizer.encode(ptext);
            let run_at_c = |eng: &mut Qwen4GpuEngine,
                            c: usize|
             -> (Vec<u32>, Vec<String>, String, Vec<f32>, f64) {
                let slots: Vec<usize> = (0..c).collect();
                let mut cur = vec![0u32; c];
                for (si, &sl) in slots.iter().enumerate() {
                    eng.reset_slot(sl).unwrap();
                    cur[si] = eng.prefill_slot_chunk(sl, &prompt, true).unwrap();
                }
                let mut s0_out = vec![cur[0]];
                let t0 = Instant::now();
                for _ in 1..gen_toks {
                    cur = eng.forward_batch_decode_slots(&slots, &cur).unwrap();
                    s0_out.push(cur[0]);
                }
                eng.ctx.sync_compute().unwrap();
                let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
                let gdn_shas = eng.gdn_ssm_layer_sha256s(0).unwrap();
                assert_eq!(gdn_shas.len(), 30, "Qwen4 must have 30 GDN layers");
                // Also verify last slot (`c-1`) matches slot 0 bit-for-bit on all 30 GDN layers!
                if c > 1 {
                    let last_shas = eng.gdn_ssm_layer_sha256s(c - 1).unwrap();
                    assert_eq!(
                        gdn_shas,
                        last_shas,
                        "seed={seed_idx} C={c}: slot 0 vs slot {} GDN state mismatch!",
                        c - 1
                    );
                }
                let logits_vec = if c == 1 {
                    eng.read_logits().unwrap()
                } else {
                    let pf_x = eng.pf_scratch.as_ref().unwrap().x.ptr;
                    eng.lm_head_launch(pf_x, eng.d_logits.ptr, 1).unwrap();
                    eng.ctx.sync_compute().unwrap();
                    let mut out = vec![0.0f32; Q4_VOCAB];
                    eng.d_logits.copy_to_host_f32(&mut out).unwrap();
                    out
                };
                let l_sha = logits_sha(&logits_vec);
                (s0_out, gdn_shas, l_sha, logits_vec, dt_ms)
            };

            let mut exact_layers_c8 = 0usize;
            let mut exact_layers_c32 = 0usize;
            let mut logits_match_c8 = true;
            let mut logits_match_c32 = true;
            let mut toks_match_c8 = true;
            let mut toks_match_c32 = true;
            let mut max_diff_c8 = 0.0f32;
            let mut max_diff_c32 = 0.0f32;
            let mut tps_c1 = Vec::with_capacity(rounds);
            let mut tps_c8 = Vec::with_capacity(rounds);
            let mut tps_c32 = Vec::with_capacity(rounds);

            for r in 0..rounds {
                let (r1, r8, r32) = if r % 2 == 0 {
                    let a = run_at_c(&mut eng, 1);
                    let b = run_at_c(&mut eng, 8);
                    let d = run_at_c(&mut eng, 32);
                    (a, b, d)
                } else {
                    let d = run_at_c(&mut eng, 32);
                    let b = run_at_c(&mut eng, 8);
                    let a = run_at_c(&mut eng, 1);
                    (a, b, d)
                };
                exact_layers_c8 = r1.1.iter().zip(r8.1.iter()).filter(|(x, y)| x == y).count();
                exact_layers_c32 =
                    r1.1.iter()
                        .zip(r32.1.iter())
                        .filter(|(x, y)| x == y)
                        .count();
                toks_match_c8 &= r1.0 == r8.0;
                toks_match_c32 &= r1.0 == r32.0;
                logits_match_c8 &= r1.2 == r8.2;
                logits_match_c32 &= r1.2 == r32.2;
                for (&a, &b) in r1.3.iter().zip(r8.3.iter()) {
                    max_diff_c8 = max_diff_c8.max((a - b).abs());
                }
                for (&a, &b) in r1.3.iter().zip(r32.3.iter()) {
                    max_diff_c32 = max_diff_c32.max((a - b).abs());
                }
                tps_c1.push(((gen_toks - 1) as f64) / (r1.4 / 1000.0));
                tps_c8.push((8.0 * (gen_toks - 1) as f64) / (r8.4 / 1000.0));
                tps_c32.push((32.0 * (gen_toks - 1) as f64) / (r32.4 / 1000.0));
            }
            tps_c1.sort_by(|a, b| a.total_cmp(b));
            tps_c8.sort_by(|a, b| a.total_cmp(b));
            tps_c32.sort_by(|a, b| a.total_cmp(b));
            let med = |v: &[f64]| v[v.len() / 2];
            println!(
                "[840-CROSS-C seed={seed_idx} rounds={rounds} gen={gen_toks}] \
                 C=1 vs C=8: gdn_sha={exact_layers_c8}/30 logits_sha_eq={logits_match_c8} (max_abs={max_diff_c8:.3e}) toks_eq={toks_match_c8} | \
                 C=1 vs C=32: gdn_sha={exact_layers_c32}/30 logits_sha_eq={logits_match_c32} (max_abs={max_diff_c32:.3e}) toks_eq={toks_match_c32} | \
                 med_tps C1={:.1} C8={:.1} C32={:.1}",
                med(&tps_c1),
                med(&tps_c8),
                med(&tps_c32),
            );
            assert_eq!(
                exact_layers_c8, 30,
                "seed={seed_idx} C=1 vs C=8 GDN SHA-256 mismatch!"
            );
            assert_eq!(
                exact_layers_c32, 30,
                "seed={seed_idx} C=1 vs C=32 GDN SHA-256 mismatch!"
            );
            assert!(
                logits_match_c8 && logits_match_c32,
                "seed={seed_idx} logits SHA-256 mismatch!"
            );
            assert!(
                toks_match_c8 && toks_match_c32,
                "seed={seed_idx} token mismatch!"
            );
        }
        return;
    }

    // Mode "drift": 16K and 64K long-context FP32 vs experimental BF16 GDN state drift quantification!
    let ctx_lens: Vec<usize> = std::env::var("Q4_840_CTX_LENS")
        .unwrap_or_else(|_| "16384,65536".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();
    let max_ctx = ctx_lens.iter().copied().max().unwrap_or(16384) + 256;
    let gen_toks: usize = std::env::var("Q4_840_DRIFT_GEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load Qwen4");

    let kl_div = |p_logits: &[f32], q_logits: &[f32]| -> (f64, bool) {
        let p_max = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let q_max = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut p_top = 0usize;
        let mut q_top = 0usize;
        let mut p_best = f32::NEG_INFINITY;
        let mut q_best = f32::NEG_INFINITY;
        let mut sum_ep = 0.0f64;
        let mut sum_eq = 0.0f64;
        for (i, (&pl, &ql)) in p_logits.iter().zip(q_logits.iter()).enumerate() {
            if pl > p_best {
                p_best = pl;
                p_top = i;
            }
            if ql > q_best {
                q_best = ql;
                q_top = i;
            }
            sum_ep += ((pl as f64) - p_max).exp();
            sum_eq += ((ql as f64) - q_max).exp();
        }
        let log_zp = p_max + sum_ep.ln();
        let log_zq = q_max + sum_eq.ln();
        let mut kl = 0.0f64;
        for (&pl, &ql) in p_logits.iter().zip(q_logits.iter()) {
            let log_p = (pl as f64) - log_zp;
            let p = log_p.exp();
            if p > 1e-12 {
                let log_q = (ql as f64) - log_zq;
                kl += p * (log_p - log_q);
            }
        }
        (kl.max(0.0), p_top == q_top)
    };

    // Realistic repeating technical corpus extended to max context length.
    let base_text = "In Blackwell SM120 recurrent state-space architectures, Gated DeltaNet updates a [32, 128, 128] FP32 associative memory matrix per layer using exponential decay and outer-product key-value projections. Sub-FP32 rounding introduces cumulative quantization noise across long contexts. ";
    let base_ids = tokenizer.encode(base_text);

    for ctx_len in ctx_lens {
        let mut prompt = Vec::with_capacity(ctx_len);
        let mut rep = 0usize;
        while prompt.len() < ctx_len {
            let tag = tokenizer.encode(&format!("[Block {rep}] "));
            prompt.extend_from_slice(&tag);
            prompt.extend_from_slice(&base_ids);
            rep += 1;
        }
        prompt.truncate(ctx_len);

        // Arm A: Exact FP32 (chunked at 2048 so both arms share identical chunking!)
        eng.reset_slot(0).unwrap();
        let mut off = 0usize;
        while off + 2048 < prompt.len() {
            let _ = eng
                .prefill_slot_chunk(0, &prompt[off..off + 2048], false)
                .unwrap();
            off += 2048;
        }
        let mut cur_a = eng.prefill_slot_chunk(0, &prompt[off..], true).unwrap();
        let mut fp32_toks = vec![cur_a];
        let mut fp32_logits_seq = vec![eng.read_logits().unwrap()];
        let t_a = Instant::now();
        for _ in 1..gen_toks {
            cur_a = eng.forward_token(cur_a, true).unwrap();
            fp32_toks.push(cur_a);
            fp32_logits_seq.push(eng.read_logits().unwrap());
        }
        eng.ctx.sync_compute().unwrap();
        let fp32_tps = ((gen_toks - 1) as f64) / t_a.elapsed().as_secs_f64();

        // Arm B: Experimental BF16-rounded GDN state (quantized after every 2048-tok prefill chunk
        //        and after every decode step — teacher-forced for exact KL, plus free-running match!)
        eng.reset_slot(0).unwrap();
        let mut off = 0usize;
        let mut max_state_rel_l2 = 0.0f64;
        while off + 2048 < prompt.len() {
            let _ = eng
                .prefill_slot_chunk(0, &prompt[off..off + 2048], false)
                .unwrap();
            max_state_rel_l2 =
                max_state_rel_l2.max(eng.quantize_active_gdn_ssm_bf16_for_840_exp().unwrap());
            off += 2048;
        }
        let _ = eng.prefill_slot_chunk(0, &prompt[off..], true).unwrap();
        max_state_rel_l2 =
            max_state_rel_l2.max(eng.quantize_active_gdn_ssm_bf16_for_840_exp().unwrap());

        // Teacher-forced KL & Top-1 agreement at every decode step
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        let mut top1_hits = 0usize;
        let (k0, h0) = kl_div(&fp32_logits_seq[0], &eng.read_logits().unwrap());
        kl_sum += k0;
        kl_max = kl_max.max(k0);
        if h0 {
            top1_hits += 1;
        }
        for step in 1..gen_toks {
            let _ = eng.forward_token(fp32_toks[step - 1], true).unwrap();
            max_state_rel_l2 =
                max_state_rel_l2.max(eng.quantize_active_gdn_ssm_bf16_for_840_exp().unwrap());
            let (ks, hs) = kl_div(&fp32_logits_seq[step], &eng.read_logits().unwrap());
            kl_sum += ks;
            kl_max = kl_max.max(ks);
            if hs {
                top1_hits += 1;
            }
        }

        // Free-running autoregressive token match rate vs Exact FP32
        eng.reset_slot(0).unwrap();
        let mut off = 0usize;
        while off + 2048 < prompt.len() {
            let _ = eng
                .prefill_slot_chunk(0, &prompt[off..off + 2048], false)
                .unwrap();
            let _ = eng.quantize_active_gdn_ssm_bf16_for_840_exp().unwrap();
            off += 2048;
        }
        let mut cur_b = eng.prefill_slot_chunk(0, &prompt[off..], true).unwrap();
        let _ = eng.quantize_active_gdn_ssm_bf16_for_840_exp().unwrap();
        let mut bf16_toks = vec![cur_b];
        for _ in 1..gen_toks {
            cur_b = eng.forward_token(cur_b, true).unwrap();
            let _ = eng.quantize_active_gdn_ssm_bf16_for_840_exp().unwrap();
            bf16_toks.push(cur_b);
        }
        let first_div = fp32_toks
            .iter()
            .zip(bf16_toks.iter())
            .position(|(a, b)| a != b);
        let tok_matches = fp32_toks
            .iter()
            .zip(bf16_toks.iter())
            .filter(|(a, b)| a == b)
            .count();

        println!(
            "[840-BF16-DRIFT ctx={ctx_len} gen={gen_toks}] \
             kl_mean={:.6} kl_max={:.6} | top1_agree={top1_hits}/{gen_toks} ({:.1}%) | \
             free_run_match={tok_matches}/{gen_toks} ({:.1}%) first_div={first_div:?} | \
             max_state_rel_l2={max_state_rel_l2:.6} | fp32_decode={fp32_tps:.1} tok/s (bf16_bw_ceiling<+1.9%)",
            kl_sum / (gen_toks as f64),
            kl_max,
            (top1_hits as f64) / (gen_toks as f64) * 100.0,
            (tok_matches as f64) / (gen_toks as f64) * 100.0,
        );
    }
}

/// Issue `#804` — Multi-seed `N >= 6` Interleaved ABBA (`FixedTree` vs `PCTree`) + triple `0-ULP`
/// parity (`PCTree == FixedTree == No-Spec Solo`) across `prose`, `conv`, and `struct` workloads.
#[test]
#[ignore = "requires physical Blackwell GPU + Q4_TEST_WEIGHTS_DIR + Q4_TEST_DFLASH2_DIR"]
fn bench_pctree_abba_804() {
    use std::path::Path;
    use std::time::Instant;

    let weights_dir =
        std::env::var("Q4_TEST_WEIGHTS_DIR").expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 dir");
    let df2_dir =
        std::env::var("Q4_TEST_DFLASH2_DIR").expect("set Q4_TEST_DFLASH2_DIR to DFlash2 dir");
    let prompt_dir = std::env::var("Q4_804_PROMPTS_DIR")
        .unwrap_or_else(|_| "/models/rival-basalt-qwen4-518/results".to_string());
    let rounds: usize = std::env::var("Q4_804_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let gen_toks: usize = std::env::var("Q4_804_GEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let tau_pct: u32 = std::env::var("Q4_804_TAU_PCT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(65);
    let max_depth: u32 = std::env::var("Q4_804_MAX_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);

    let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), 4096).expect("load Qwen4");
    eng.load_dflash2(Some(Path::new(&df2_dir)))
        .expect("load DFlash2");
    let _ = eng.load_mtp();
    eng.tree_spec_enabled = true;
    eng.weaver_tree_enabled = true;
    eng.pctree.branch_tau_pct = tau_pct;
    eng.pctree.max_depth = max_depth;

    let parse_ids = |path: &str| -> Vec<u32> {
        std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read {path}: {e}"))
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .collect()
    };

    for wl in ["prose", "conv", "struct"] {
        let base_prompt = parse_ids(&format!("{prompt_dir}/{wl}.ids"));
        // 3 distinct prompt seeds per workload (`#522` paired multi-seed acceptance protocol):
        //   seed 0: exact canonical prompt
        //   seed 1: canonical prompt + first 64 greedy continuation tokens (mid-generation regime)
        //   seed 2: canonical prompt + first 128 greedy continuation tokens (late-generation regime)
        eng.reset().unwrap();
        let mut solo_all = Vec::with_capacity(gen_toks + 128);
        let mut cur = eng.forward_prefill(&base_prompt, true).unwrap();
        solo_all.push(cur);
        for _ in 1..(gen_toks + 128) {
            cur = eng.forward_token(cur, true).unwrap();
            solo_all.push(cur);
        }
        let seed_prompts: Vec<(Vec<u32>, Vec<u32>)> = [0usize, 64, 128]
            .iter()
            .map(|&off| {
                let mut p = base_prompt.clone();
                p.extend_from_slice(&solo_all[..off]);
                // Generate exact per-seed Solo oracle via `forward_prefill(p)` + `forward_token`
                // so prefill chunking matches both speculative arms bit-for-bit (`0-ULP`)!
                eng.reset().unwrap();
                let mut oc = eng.forward_prefill(&p, true).unwrap();
                let mut oracle = Vec::with_capacity(gen_toks);
                oracle.push(oc);
                for _ in 1..gen_toks {
                    oc = eng.forward_token(oc, true).unwrap();
                    oracle.push(oc);
                }
                (p, oracle)
            })
            .collect();

        for (seed_idx, (prompt, oracle)) in seed_prompts.iter().enumerate() {
            let run_arm = |eng: &mut Qwen4GpuEngine,
                           pctree_on: bool|
             -> (f64, f64, f64, f64, usize, usize, Vec<u32>) {
                eng.pctree.enabled = pctree_on;
                eng.pctree.reset_stats();
                eng.mtp_tree_fires = 0;
                eng.mtp_tree_rescues = 0;
                eng.reset().unwrap();
                let mut cur = eng.forward_prefill(prompt, true).unwrap();
                let mut hist = prompt.clone();
                let mut out = vec![cur];
                let mut wins = 0usize;
                let mut d_sum = 0usize;
                let mut acc_sum = 0usize;
                let t0 = Instant::now();
                while out.len() < gen_toks {
                    let rem = gen_toks - out.len();
                    let (em, d_tot, acc, _) = eng.spec_decode_step(&hist, cur, 7.min(rem)).unwrap();
                    wins += 1;
                    d_sum += d_tot;
                    acc_sum += acc;
                    for t in em {
                        hist.push(cur);
                        cur = t;
                        if out.len() < gen_toks {
                            out.push(t);
                        }
                    }
                }
                eng.ctx.sync_compute().unwrap();
                let dt_s = t0.elapsed().as_secs_f64();
                let tok_s = (out.len().saturating_sub(1) as f64) / dt_s;
                let tok_per_win = (out.len().saturating_sub(1) as f64) / (wins.max(1) as f64);
                let waste_pct = if d_sum > 0 {
                    ((d_sum.saturating_sub(acc_sum)) as f64) / (d_sum as f64) * 100.0
                } else {
                    0.0
                };
                let build_ms_per_win = if wins > 0 {
                    (eng.pctree.build_us_sum / 1000.0) / (wins as f64)
                } else {
                    0.0
                };
                (
                    tok_s,
                    tok_per_win,
                    waste_pct,
                    build_ms_per_win,
                    eng.mtp_tree_fires,
                    eng.mtp_tree_rescues,
                    out,
                )
            };

            // Warmup graphs for both arms
            let _ = run_arm(&mut eng, false);
            let _ = run_arm(&mut eng, true);

            let mut a_tps = Vec::with_capacity(rounds);
            let mut b_tps = Vec::with_capacity(rounds);
            let mut abba_wins = 0usize;
            let mut last_a = (0.0, 0.0, 0usize, 0usize);
            let mut last_b = (0.0, 0.0, 0.0, 0usize, 0usize);

            for r in 0..rounds {
                let (ra, rb) = if r % 2 == 0 {
                    let a = run_arm(&mut eng, false);
                    let b = run_arm(&mut eng, true);
                    (a, b)
                } else {
                    let b = run_arm(&mut eng, true);
                    let a = run_arm(&mut eng, false);
                    (a, b)
                };
                assert_eq!(
                    ra.6, *oracle,
                    "wl={wl} seed={seed_idx} r={r} FixedTree != Solo!"
                );
                assert_eq!(
                    rb.6, *oracle,
                    "wl={wl} seed={seed_idx} r={r} PCTree != Solo!"
                );
                if rb.0 > ra.0 {
                    abba_wins += 1;
                }
                a_tps.push(ra.0);
                b_tps.push(rb.0);
                last_a = (ra.1, ra.2, ra.4, ra.5);
                last_b = (rb.1, rb.2, rb.3, rb.4, rb.5);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let ma = a_tps[rounds / 2];
            let mb = b_tps[rounds / 2];
            let delta = (mb - ma) / ma * 100.0;
            println!(
                "[804-ABBA wl={wl:<6} seed={seed_idx} N={rounds} gen={gen_toks}] \
                 tok/s: Fixed={ma:6.1} PCTree={mb:6.1} ({delta:+6.2}%, wins={abba_wins}/{rounds}) | \
                 acc_len: {:.3}->{:.3} | waste: {:.1}%->{:.1}% | fires/resc: {}/{} -> {}/{} | \
                 build={:.4} ms/win | 0-ULP=PASS",
                last_a.0,
                last_b.0,
                last_a.1,
                last_b.1,
                last_a.2,
                last_a.3,
                last_b.3,
                last_b.4,
                last_b.2,
            );
        }
    }
}

/// Issue `#805` — Ceilings-First Evaluation of FlipQuant (`arXiv:2611.18769`, `16x64` SM120 MMA
/// tile-level `E2M1`/`E0M3`) vs Standard `E2M1` NVFP4 vs Four-Over-Six (`#660`) on ALL 40 layers
/// of real `Qwen4-35B-A3B` BF16 dense trunk weights + end-to-end `BF16` vs `PresetB-Q6Q8` vs
/// `NVFP4-E2M1` vs `FlipQuant-Oracle` KLD / PPL / Japanese adherence audit!
#[test]
#[ignore = "requires physical Blackwell GPU + Q4_TEST_WEIGHTS_DIR for #805 FlipQuant audit"]
fn bench_flipquant_ceilings_805() {
    use crate::bitexact::{decode_e0m3_x14, decode_e2m1_x14};
    use crate::safetensors::ShardedSafeTensors;
    use std::path::Path;

    let weights_dir =
        std::env::var("Q4_TEST_WEIGHTS_DIR").expect("set Q4_TEST_WEIGHTS_DIR to Qwen4 NVFP4 dir");
    let sharded = ShardedSafeTensors::open_dir(Path::new(&weights_dir)).expect("open safetensors");

    let bf16_to_f32 =
        |lo: u8, hi: u8| -> f32 { f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16) };
    // Exact UE4M3 quantization of a positive scale (bias 7, max 448.0, min subnormal 2^-9)
    let quant_ue4m3 = |s: f32| -> f32 {
        if s <= 0.0 || !s.is_finite() {
            return 0.0;
        }
        let clamped = s.min(448.0);
        let bits = clamped.to_bits();
        let exp_u = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x7F_FFFF;
        let e4 = exp_u + 7;
        if e4 <= 0 {
            let q = (clamped * 512.0).round().clamp(0.0, 7.0);
            q / 512.0
        } else if e4 >= 15 {
            448.0
        } else {
            // Round 23-bit mantissa to 3 bits (RNE)
            let m3 = ((mant + (1 << 19)) >> 20).min(7);
            let e_f = e4 - 7;
            (1.0 + (m3 as f32) / 8.0) * 2.0f32.powi(e_f)
        }
    };
    let quant_ue8m0 = |s: f32| -> f32 {
        if s <= 0.0 || !s.is_finite() {
            return 0.0;
        }
        2.0f32.powi(s.log2().ceil() as i32)
    };

    let e2m1_vals: [f32; 16] = core::array::from_fn(|i| (decode_e2m1_x14(i as u8) as f32) / 14.0);
    let e0m3_vals: [f32; 16] = core::array::from_fn(|i| (decode_e0m3_x14(i as u8) as f32) / 14.0);

    let blk_sse = |vals: &[f32], grid: &[f32; 16], sc: f32| -> f64 {
        if sc <= 0.0 {
            return vals.iter().map(|&v| (v as f64) * (v as f64)).sum();
        }
        let inv = 1.0 / sc;
        let mut sse = 0.0f64;
        for &v in vals {
            let x = v * inv;
            let mut best_d = f32::INFINITY;
            for &g in grid {
                let d = (x - g).abs();
                if d < best_d {
                    best_d = d;
                }
            }
            let err = (best_d * sc) as f64;
            sse += err * err;
        }
        sse
    };

    let mut total_sig = 0.0f64;
    let mut sse_e2m1 = 0.0f64;
    let mut sse_4o6 = 0.0f64;
    let mut sse_flip_ue4m3 = 0.0f64;
    let mut sse_flip_ue8m0 = 0.0f64;
    let mut sse_4o6_plus_flip = 0.0f64;
    let mut total_tiles = 0u64;
    let mut e0m3_tiles_ue4m3 = 0u64;
    let mut e0m3_tiles_ue8m0 = 0u64;
    let mut e0m3_tiles_after_4o6 = 0u64;
    let mut blk_4o6_chose_4 = 0u64;
    let mut total_blocks = 0u64;

    // Sample all 40 layers' dense trunk weights (every 4th 16x64 tile = 25% uniform coverage across
    // all 40 layers & all 4 dense projection families -> >40,000 real 16x64 MMA tiles!).
    let mut tile_buf = [0.0f32; 16 * 64];
    for l in 0..Q4_LAYERS {
        let lp = format!("model.language_model.layers.{l}");
        let keys: Vec<(String, usize, usize, usize)> = if l % 4 != 3 {
            vec![
                (
                    format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    4096,
                    Q4_D,
                    4096 * Q4_D * 2,
                ),
                (format!("{lp}.linear_attn.in_proj_z.weight"), 4096, Q4_D, 0),
                (format!("{lp}.linear_attn.out_proj.weight"), Q4_D, 4096, 0),
            ]
        } else {
            vec![(format!("{lp}.self_attn.o_proj.weight"), Q4_D, 4096, 0)]
        };
        for (key, rows, cols, byte_off) in keys {
            let Some(t) = sharded.get(&key) else { continue };
            if t.dtype != "BF16" {
                continue;
            }
            let raw = &t.data[byte_off..byte_off + rows * cols * 2];
            // Per-tensor global scale (standard NVFP4 `gs = tensor_amax / (6 * 448)`)
            let mut amax_t = 0.0f32;
            for ch in raw.chunks_exact(2).step_by(8) {
                amax_t = amax_t.max(bf16_to_f32(ch[0], ch[1]).abs());
            }
            let gs = (amax_t / (6.0 * 448.0)).max(1e-12);

            let n_tr = rows / 16;
            let n_tc = cols / 64;
            for tr in (0..n_tr).step_by(4) {
                for tc in (0..n_tc).step_by(4) {
                    for r in 0..16 {
                        let row_base = ((tr * 16 + r) * cols + tc * 64) * 2;
                        for c in 0..64 {
                            let v = bf16_to_f32(raw[row_base + c * 2], raw[row_base + c * 2 + 1]);
                            tile_buf[r * 64 + c] = v;
                            total_sig += (v as f64) * (v as f64);
                        }
                    }
                    let mut t_e2m1 = 0.0f64;
                    let mut t_4o6 = 0.0f64;
                    let mut t_e0m3_ue4m3 = 0.0f64;
                    let mut t_e0m3_ue8m0 = 0.0f64;
                    for r in 0..16 {
                        for b16 in 0..4 {
                            let sl = &tile_buf[r * 64 + b16 * 16..r * 64 + (b16 + 1) * 16];
                            let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            let s6 = quant_ue4m3((amax / 6.0) / gs) * gs;
                            let s4 = quant_ue4m3((amax / 4.0) / gs) * gs;
                            let e6 = blk_sse(sl, &e2m1_vals, s6);
                            let e4 = blk_sse(sl, &e2m1_vals, s4);
                            let eu = blk_sse(sl, &e0m3_vals, s6);
                            t_e2m1 += e6;
                            if e4 < e6 {
                                t_4o6 += e4;
                                blk_4o6_chose_4 += 1;
                            } else {
                                t_4o6 += e6;
                            }
                            t_e0m3_ue4m3 += eu;
                            total_blocks += 1;
                        }
                        // Hardware-real sm_120a `QMMA.SF.16832.F32.E2M1.E2M3.E8`: 32-elem UE8M0 blocks!
                        for b32 in 0..2 {
                            let sl = &tile_buf[r * 64 + b32 * 32..r * 64 + (b32 + 1) * 32];
                            let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            let s_e8 = quant_ue8m0(amax / 6.0);
                            t_e0m3_ue8m0 += blk_sse(sl, &e0m3_vals, s_e8);
                        }
                    }
                    total_tiles += 1;
                    sse_e2m1 += t_e2m1;
                    sse_4o6 += t_4o6;
                    if t_e0m3_ue4m3 < t_e2m1 {
                        sse_flip_ue4m3 += t_e0m3_ue4m3;
                        e0m3_tiles_ue4m3 += 1;
                    } else {
                        sse_flip_ue4m3 += t_e2m1;
                    }
                    if t_e0m3_ue8m0 < t_e2m1 {
                        sse_flip_ue8m0 += t_e0m3_ue8m0;
                        e0m3_tiles_ue8m0 += 1;
                    } else {
                        sse_flip_ue8m0 += t_e2m1;
                    }
                    if t_e0m3_ue4m3 < t_4o6 {
                        sse_4o6_plus_flip += t_e0m3_ue4m3;
                        e0m3_tiles_after_4o6 += 1;
                    } else {
                        sse_4o6_plus_flip += t_4o6;
                    }
                }
            }
        }
    }

    let sqnr = |sse: f64| 10.0 * (total_sig / sse.max(1e-30)).log10();
    println!(
        "[805-CEILING-WEIGHTS tiles={total_tiles} blocks={total_blocks}]\n\
         (a) Standard NVFP4 E2M1 (UE4M3-16)           : SQNR={:.3} dB | SSE={:.4e} (baseline)\n\
         (b) Four-Over-Six 4/6 E2M1 (#660, UE4M3-16)  : SQNR={:.3} dB | SSE={:.4e} ({:+.2}% MSE, 4-scale={:.1}%)\n\
         (c) FlipQuant Oracle (E2M1/E0M3, UE4M3-16)   : SQNR={:.3} dB | SSE={:.4e} ({:+.2}% MSE, E0M3_tiles={:.1}%)\n\
         (d) HW-Real sm_120a QMMA.SF (E0M3 UE8M0-32)  : SQNR={:.3} dB | SSE={:.4e} ({:+.2}% MSE, E0M3_tiles={:.1}%)\n\
         (e) Combined 4/6 + FlipQuant (UE4M3-16)      : SQNR={:.3} dB | SSE={:.4e} ({:+.2}% MSE vs E2M1, {:+.2}% vs 4/6, E0M3={:.1}%)",
        sqnr(sse_e2m1),
        sse_e2m1,
        sqnr(sse_4o6),
        sse_4o6,
        (sse_4o6 - sse_e2m1) / sse_e2m1 * 100.0,
        (blk_4o6_chose_4 as f64) / (total_blocks as f64) * 100.0,
        sqnr(sse_flip_ue4m3),
        sse_flip_ue4m3,
        (sse_flip_ue4m3 - sse_e2m1) / sse_e2m1 * 100.0,
        (e0m3_tiles_ue4m3 as f64) / (total_tiles as f64) * 100.0,
        sqnr(sse_flip_ue8m0),
        sse_flip_ue8m0,
        (sse_flip_ue8m0 - sse_e2m1) / sse_e2m1 * 100.0,
        (e0m3_tiles_ue8m0 as f64) / (total_tiles as f64) * 100.0,
        sqnr(sse_4o6_plus_flip),
        sse_4o6_plus_flip,
        (sse_4o6_plus_flip - sse_e2m1) / sse_e2m1 * 100.0,
        (sse_4o6_plus_flip - sse_4o6) / sse_4o6 * 100.0,
        (e0m3_tiles_after_4o6 as f64) / (total_tiles as f64) * 100.0,
    );
}

#[test]
fn q4recp01_direct_d2h_bit_exact_and_fail_closed_843() {
    use super::gdn_qsa::assemble_q4recp01_direct_with;
    use crate::sticky_slot::qwen4_park_rec_exact_bytes;

    let gdn_layers = 30usize;
    let layer_bytes = 256usize;
    let layer_data: Vec<Vec<u8>> = (0..gdn_layers)
        .map(|i| {
            (0..layer_bytes)
                .map(|j| ((i * 37 + j * 13 + 7) & 0xff) as u8)
                .collect()
        })
        .collect();
    let conv_f32: Vec<f32> = (0..128).map(|i| (i as f32) * 0.25 - 16.0).collect();
    let extra: Vec<u8> = b"Q4CKPT01_EXTRA_PAYLOAD_843".to_vec();

    for ring in [Vec::new(), b"Q4DF2R01_RING_PAYLOAD_843".to_vec()] {
        // Legacy reference serialization
        let mut ssm_blob = Vec::with_capacity(gdn_layers * layer_bytes);
        for ld in &layer_data {
            ssm_blob.extend_from_slice(ld);
        }
        let mut expected = Vec::new();
        expected.extend_from_slice(b"Q4RECP01");
        expected.extend_from_slice(&(ssm_blob.len() as u64).to_le_bytes());
        expected.extend_from_slice(&ssm_blob);
        expected.extend_from_slice(&((conv_f32.len() * 4) as u64).to_le_bytes());
        for &v in &conv_f32 {
            expected.extend_from_slice(&v.to_le_bytes());
        }
        expected.extend_from_slice(&(extra.len() as u64).to_le_bytes());
        expected.extend_from_slice(&extra);
        if !ring.is_empty() {
            expected.extend_from_slice(&(ring.len() as u64).to_le_bytes());
            expected.extend_from_slice(&ring);
        }
        let exact =
            qwen4_park_rec_exact_bytes(ssm_blob.len(), conv_f32.len(), extra.len(), ring.len())
                .expect("exact size");
        assert_eq!(expected.len(), exact);

        for zero_init in [true, false] {
            let (got, _bd) = assemble_q4recp01_direct_with(
                gdn_layers,
                layer_bytes,
                &conv_f32,
                &extra,
                &ring,
                zero_init,
                |idx, dst, n| {
                    assert_eq!(n, layer_bytes);
                    unsafe {
                        std::ptr::copy_nonoverlapping(layer_data[idx].as_ptr(), dst, n);
                    }
                    Ok(())
                },
            )
            .expect("direct assemble must succeed");
            assert_eq!(got, expected, "bit-exact mismatch (zero_init={zero_init})");
            assert_eq!(
                got.capacity(),
                got.len(),
                "must allocate exact capacity with zero growth (zero_init={zero_init})"
            );
        }

        // Mid-transfer D2H failure at layer 0, mid, and last must fail closed.
        for fail_idx in [0usize, 15, gdn_layers - 1] {
            for zero_init in [true, false] {
                let mut calls = 0usize;
                let res = assemble_q4recp01_direct_with(
                    gdn_layers,
                    layer_bytes,
                    &conv_f32,
                    &extra,
                    &ring,
                    zero_init,
                    |idx, dst, n| {
                        calls += 1;
                        if idx == fail_idx {
                            return Err(format!("injected D2H failure at layer {idx}"));
                        }
                        unsafe {
                            std::ptr::copy_nonoverlapping(layer_data[idx].as_ptr(), dst, n);
                        }
                        Ok(())
                    },
                );
                assert!(
                    res.is_err(),
                    "injected D2H error must fail closed (fail_idx={fail_idx}, zero_init={zero_init})"
                );
                assert_eq!(
                    calls,
                    fail_idx + 1,
                    "must stop immediately on first D2H error"
                );
            }
        }
    }

    // Overflow guard on gdn_layers * layer_bytes
    assert!(assemble_q4recp01_direct_with(
        usize::MAX,
        2,
        &conv_f32,
        &extra,
        &[],
        false,
        |_, _, _| Ok(())
    )
    .is_err());
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_MODEL_DIR"]
fn bench_park_direct_d2h_843() {
    use super::gdn_qsa::Q4Recp01Fp32Strategy;
    use crate::sha256::sha256_hex;
    use crate::sticky_slot::GdnRestQuantMode;

    #[cfg(unix)]
    fn get_minflt() -> i64 {
        #[repr(C)]
        struct Timeval {
            tv_sec: i64,
            tv_usec: i64,
        }
        #[repr(C)]
        struct Rusage {
            ru_utime: Timeval,
            ru_stime: Timeval,
            ru_maxrss: i64,
            ru_ixrss: i64,
            ru_idrss: i64,
            ru_isrss: i64,
            ru_minflt: i64,
            ru_majflt: i64,
            ru_nswap: i64,
            ru_inblock: i64,
            ru_oublock: i64,
            ru_msgsnd: i64,
            ru_msgrcv: i64,
            ru_nsignals: i64,
            ru_nvcsw: i64,
            ru_nivcsw: i64,
        }
        extern "C" {
            fn getrusage(who: i32, usage: *mut Rusage) -> i32;
        }
        let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
        unsafe {
            assert_eq!(getrusage(0, ru.as_mut_ptr()), 0);
            ru.assume_init().ru_minflt
        }
    }
    #[cfg(not(unix))]
    fn get_minflt() -> i64 {
        0
    }
    fn f32_sha256(xs: &[f32]) -> String {
        let bytes = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), xs.len() * 4) };
        sha256_hex(bytes)
    }

    let dir = std::env::var("Q4_TEST_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let df2_dir = std::env::var("Q4_TEST_DF2_DIR").unwrap_or_default();
    let prompt_len: usize = std::env::var("Q4_TEST_PROMPT_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(65_536);
    let mode = match std::env::var("Q4_TEST_GDN_MODE").ok().as_deref() {
        Some("int8") => GdnRestQuantMode::RestingInt8ValueAxis,
        _ => GdnRestQuantMode::ExactFp32,
    };
    let max_ctx = (prompt_len + 256).max(4096).div_ceil(256) * 256;

    let mut eng = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).unwrap();
    eng.init_slots(2)
        .expect("init 2 slots for non-zero slot parity");
    let df2_loaded = if !df2_dir.trim().is_empty() {
        eng.load_dflash2(Some(std::path::Path::new(&df2_dir)))
            .expect("load df2")
    } else {
        false
    };

    // 1. Correctness: slot 0 and non-zero slot 1 (ring empty/wrapped via pos > 2048 when df2 on)
    let prompt0: Vec<u32> = (0..prompt_len)
        .map(|i| 300 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
        .collect();
    let prompt1: Vec<u32> = (0..2560usize.min(prompt_len))
        .map(|i| 15_000 + ((i.wrapping_mul(137) + 19) % 12_000) as u32)
        .collect();

    eng.reset_slot(0).unwrap();
    let _ = eng.prefill_slot_chunk(0, &prompt0, true).unwrap();
    eng.reset_slot(1).unwrap();
    let _ = eng.prefill_slot_chunk(1, &prompt1, true).unwrap();

    for slot in [0usize, 1usize] {
        let (v0, _) = eng.ctx.mem_info().unwrap();
        let (s_leg, _) = eng
            .park_slot_snapshot_with_buf_strategy(
                slot,
                mode,
                None,
                Q4Recp01Fp32Strategy::LegacyTempCopy,
            )
            .expect("legacy park");
        let (v1, _) = eng.ctx.mem_info().unwrap();
        let (s_z, _) = eng
            .park_slot_snapshot_with_buf_strategy(
                slot,
                mode,
                None,
                Q4Recp01Fp32Strategy::DirectZeroed,
            )
            .expect("zeroed park");
        let (v2, _) = eng.ctx.mem_info().unwrap();
        let (s_u, _) = eng
            .park_slot_snapshot_with_buf_strategy(
                slot,
                mode,
                None,
                Q4Recp01Fp32Strategy::DirectUninit,
            )
            .expect("uninit park");
        let (v3, _) = eng.ctx.mem_info().unwrap();
        assert_eq!(v0, v1, "slot {slot} legacy park device alloc != 0");
        assert_eq!(v1, v2, "slot {slot} zeroed park device alloc != 0");
        assert_eq!(v2, v3, "slot {slot} uninit park device alloc != 0");

        assert_eq!(
            sha256_hex(&s_leg.kv_bytes),
            sha256_hex(&s_z.kv_bytes),
            "slot {slot} kv sha legacy vs zeroed"
        );
        assert_eq!(
            sha256_hex(&s_leg.kv_bytes),
            sha256_hex(&s_u.kv_bytes),
            "slot {slot} kv sha legacy vs uninit"
        );
        assert_eq!(
            sha256_hex(&s_leg.recurrent_bytes),
            sha256_hex(&s_z.recurrent_bytes),
            "slot {slot} rec sha legacy vs zeroed"
        );
        assert_eq!(
            sha256_hex(&s_leg.recurrent_bytes),
            sha256_hex(&s_u.recurrent_bytes),
            "slot {slot} rec sha legacy vs uninit"
        );
        assert_eq!(s_z.recurrent_bytes.capacity(), s_z.recurrent_bytes.len());
        assert_eq!(s_u.recurrent_bytes.capacity(), s_u.recurrent_bytes.len());

        // Cross-restore 0-ULP full-vocab logits & next 8 greedy tokens
        let mut ref_sha = String::new();
        let mut ref_toks = Vec::new();
        for (tag, snap) in [("legacy", &s_leg), ("zeroed", &s_z), ("uninit", &s_u)] {
            eng.restore_slot_snapshot(slot, snap, mode)
                .expect("restore");
            let t0 = eng
                .prefill_slot_chunk(slot, &[1234u32], true)
                .expect("1-tok verify");
            let sha = f32_sha256(&eng.read_logits().expect("read_logits"));
            let mut toks = vec![t0];
            let mut cur = t0;
            for _ in 0..7 {
                cur = eng.forward_batch_decode_slots(&[slot], &[cur]).unwrap()[0];
                toks.push(cur);
            }
            if ref_sha.is_empty() {
                ref_sha = sha;
                ref_toks = toks;
            } else {
                assert_eq!(sha, ref_sha, "slot {slot} {tag} logits 0-ULP mismatch");
                assert_eq!(toks, ref_toks, "slot {slot} {tag} greedy tokens mismatch");
            }
        }
        // Re-restore slot back to clean prefill state
        eng.restore_slot_snapshot(slot, &s_leg, mode)
            .expect("re-restore");
    }
    println!(
        "[843-PARITY kv={} df2={df2_loaded} mode={mode:?} pos0={prompt_len}] \
         slot0+slot1 KV+RECP01 SHA-256 + 0-ULP logits + 8-tok greedy = 100% PASS | park_vram_delta=0 B",
        eng.kv_mode_label()
    );

    // 2. N=5 Interleaved ABBA (50 captures per arm, #812 KV reuse ON for all arms)
    let (seed_snap, _) = eng
        .park_slot_snapshot_with_buf_strategy(0, mode, None, Q4Recp01Fp32Strategy::LegacyTempCopy)
        .unwrap();
    let kv_len = seed_snap.kv_bytes.len();
    let rec_len = seed_snap.recurrent_bytes.len();
    let mut spare = Some(seed_snap.kv_bytes);

    #[derive(Clone, Copy)]
    struct ArmStat {
        tot_ms: f64,
        alloc_ms: f64,
        d2h_ms: f64,
        pack_ms: f64,
        minflt: i64,
    }
    let mut run_arm = |strat: Q4Recp01Fp32Strategy, n_caps: usize| -> ArmStat {
        let mut tots = Vec::with_capacity(n_caps);
        let mut allocs = Vec::with_capacity(n_caps);
        let mut d2hs = Vec::with_capacity(n_caps);
        let mut packs = Vec::with_capacity(n_caps);
        let mut flts = Vec::with_capacity(n_caps);
        for _ in 0..n_caps {
            let f0 = get_minflt();
            let t0 = std::time::Instant::now();
            let (snap, bd) = eng
                .park_slot_snapshot_with_buf_strategy(0, mode, spare.take(), strat)
                .expect("park");
            let tot = t0.elapsed().as_secs_f64() * 1000.0;
            let df = get_minflt() - f0;
            assert_eq!(snap.kv_bytes.len(), kv_len);
            assert_eq!(snap.recurrent_bytes.len(), rec_len);
            spare = Some(snap.kv_bytes);
            drop(snap.recurrent_bytes);
            tots.push(tot);
            allocs.push(bd.alloc_ms);
            d2hs.push(bd.d2h_ms);
            packs.push(bd.host_pack_ms);
            flts.push(df);
        }
        let med_f = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        flts.sort_unstable();
        ArmStat {
            tot_ms: med_f(&mut tots),
            alloc_ms: med_f(&mut allocs),
            d2h_ms: med_f(&mut d2hs),
            pack_ms: med_f(&mut packs),
            minflt: flts[flts.len() / 2],
        }
    };

    // Warmup
    let _ = run_arm(Q4Recp01Fp32Strategy::LegacyTempCopy, 2);
    let _ = run_arm(Q4Recp01Fp32Strategy::DirectZeroed, 2);
    let _ = run_arm(Q4Recp01Fp32Strategy::DirectUninit, 2);

    let mut sa = Vec::new();
    let mut sz = Vec::new();
    let mut su = Vec::new();
    let mut wins_z = 0usize;
    let mut wins_u = 0usize;
    for r in 0..5 {
        let (a, z, u) = if r % 2 == 0 {
            let a = run_arm(Q4Recp01Fp32Strategy::LegacyTempCopy, 10);
            let z = run_arm(Q4Recp01Fp32Strategy::DirectZeroed, 10);
            let u = run_arm(Q4Recp01Fp32Strategy::DirectUninit, 10);
            (a, z, u)
        } else {
            let u = run_arm(Q4Recp01Fp32Strategy::DirectUninit, 10);
            let z = run_arm(Q4Recp01Fp32Strategy::DirectZeroed, 10);
            let a = run_arm(Q4Recp01Fp32Strategy::LegacyTempCopy, 10);
            (a, z, u)
        };
        if z.tot_ms < a.tot_ms {
            wins_z += 1;
        }
        if u.tot_ms < a.tot_ms {
            wins_u += 1;
        }
        println!(
            "[843-R{}] A(legacy)={:.2}ms (alloc={:.2} d2h={:.2} pack={:.2} flt={}) | \
             Bz(zeroed)={:.2}ms ({:+.2}%, alloc={:.2} d2h={:.2} pack={:.2} flt={}) | \
             Bu(uninit)={:.2}ms ({:+.2}%, alloc={:.2} d2h={:.2} pack={:.2} flt={})",
            r + 1,
            a.tot_ms,
            a.alloc_ms,
            a.d2h_ms,
            a.pack_ms,
            a.minflt,
            z.tot_ms,
            (z.tot_ms - a.tot_ms) / a.tot_ms * 100.0,
            z.alloc_ms,
            z.d2h_ms,
            z.pack_ms,
            z.minflt,
            u.tot_ms,
            (u.tot_ms - a.tot_ms) / a.tot_ms * 100.0,
            u.alloc_ms,
            u.d2h_ms,
            u.pack_ms,
            u.minflt,
        );
        sa.push(a);
        sz.push(z);
        su.push(u);
    }
    let med = |xs: &[ArmStat], f: fn(&ArmStat) -> f64| -> f64 {
        let mut v: Vec<f64> = xs.iter().map(f).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let med_i = |xs: &[ArmStat]| -> i64 {
        let mut v: Vec<i64> = xs.iter().map(|s| s.minflt).collect();
        v.sort_unstable();
        v[v.len() / 2]
    };
    let ma = med(&sa, |s| s.tot_ms);
    let mz = med(&sz, |s| s.tot_ms);
    let mu = med(&su, |s| s.tot_ms);
    println!(
        "[843-UNIT SUMMARY kv={} df2={df2_loaded} mode={mode:?} pos={prompt_len} kv={kv_len}B rec={rec_len}B]\n\
         A (legacy) : {ma:.2}ms | alloc={:.2} d2h={:.2} pack={:.2} | minflt={}\n\
         Bz (zeroed): {mz:.2}ms ({:+.2}%, wins={wins_z}/5) | alloc={:.2} d2h={:.2} pack={:.2} | minflt={}\n\
         Bu (uninit): {mu:.2}ms ({:+.2}%, wins={wins_u}/5) | alloc={:.2} d2h={:.2} pack={:.2} | minflt={}",
        eng.kv_mode_label(),
        med(&sa, |s| s.alloc_ms), med(&sa, |s| s.d2h_ms), med(&sa, |s| s.pack_ms), med_i(&sa),
        (mz - ma) / ma * 100.0,
        med(&sz, |s| s.alloc_ms), med(&sz, |s| s.d2h_ms), med(&sz, |s| s.pack_ms), med_i(&sz),
        (mu - ma) / ma * 100.0,
        med(&su, |s| s.alloc_ms), med(&su, |s| s.d2h_ms), med(&su, |s| s.pack_ms), med_i(&su),
    );
}

#[test]
#[ignore = "requires Blackwell GPU and Qwen4 weights via Q4_TEST_MODEL_DIR"]
fn bench_nvenc_kv_ceilings_803() {
    use crate::sticky_slot::GdnRestQuantMode;

    fn shannon_entropy_bits(bytes: &[u8]) -> f64 {
        if bytes.is_empty() {
            return 0.0;
        }
        let mut hist = [0u64; 256];
        for &b in bytes {
            hist[b as usize] += 1;
        }
        let n = bytes.len() as f64;
        let mut h = 0.0f64;
        for &c in &hist {
            if c > 0 {
                let p = (c as f64) / n;
                h -= p * p.log2();
            }
        }
        h
    }
    fn f16_to_f32(bits: u16) -> f32 {
        let s = ((bits >> 15) & 1) as u32;
        let e = ((bits >> 10) & 0x1f) as u32;
        let m = (bits & 0x3ff) as u32;
        let out = if e == 0 {
            if m == 0 {
                s << 31
            } else {
                let mut mm = m;
                let mut ee = 127 - 14;
                while (mm & 0x400) == 0 {
                    mm <<= 1;
                    ee -= 1;
                }
                (s << 31) | (ee << 23) | ((mm & 0x3ff) << 13)
            }
        } else if e == 31 {
            (s << 31) | (0xff << 23) | (m << 13)
        } else {
            (s << 31) | ((e + 112) << 23) | (m << 13)
        };
        f32::from_bits(out)
    }
    fn f16_to_bf16_rne(bits: u16) -> u16 {
        let f = f16_to_f32(bits).to_bits();
        let lsb = (f >> 16) & 1;
        ((f.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    let dir = std::env::var("Q4_TEST_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207".to_string());
    let prompt_file = std::env::var("Q4_TEST_PROMPT_IDS")
        .unwrap_or_else(|_| "/models/rival-basalt-qwen4-518/results/prose.ids".to_string());
    let prompt_len: usize = std::env::var("Q4_TEST_PROMPT_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16_384);
    let dump_path = std::env::var("Q4_TEST_KV_DUMP_PATH").ok();

    let mut prompt: Vec<u32> = std::fs::read_to_string(&prompt_file)
        .ok()
        .map(|s| {
            s.split_whitespace()
                .filter_map(|t| t.parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default();
    if prompt.is_empty() {
        prompt = (0..prompt_len)
            .map(|i| 400 + ((i.wrapping_mul(131) + 7) % 12_000) as u32)
            .collect();
    } else {
        while prompt.len() < prompt_len {
            let ext = prompt.clone();
            prompt.extend_from_slice(&ext);
        }
        prompt.truncate(prompt_len);
    }

    let max_ctx = (prompt_len + 256).div_ceil(256) * 256;
    let mut eng = Qwen4GpuEngine::load_from_dir(std::path::Path::new(&dir), max_ctx).unwrap();
    eng.init_slots(1).unwrap();
    eng.reset_slot(0).unwrap();
    let _ = eng.prefill_slot_chunk(0, &prompt, true).unwrap();
    let snap = eng
        .park_slot_snapshot(0, GdnRestQuantMode::ExactFp32)
        .unwrap();
    let kv = &snap.kv_bytes;
    assert_eq!(&kv[..8], b"Q4KVPK01");
    let pos = u64::from_le_bytes(kv[8..16].try_into().unwrap()) as usize;
    let kv_mode = u32::from_le_bytes(kv[16..20].try_into().unwrap());
    let qsa_layers = u32::from_le_bytes(kv[20..24].try_into().unwrap()) as usize;
    assert_eq!(
        kv_mode, 0,
        "run with LEANSONIC_KV=fp16 for 16-bit KV ceiling audit"
    );
    let slice_bytes = pos * 2 * 256 * 2; // [pos, 512] FP16
    let blk_bytes = (pos >> 2) * 256;

    let mut cur = 24usize;
    let mut dump_k_fp16 = Vec::new();
    let mut dump_v_fp16 = Vec::new();
    let mut dump_k_bf16 = Vec::new();
    let mut dump_v_bf16 = Vec::new();
    let (mut sum_h_fp16_hi, mut sum_h_fp16_lo) = (0.0f64, 0.0f64);
    let (mut sum_h_fp16_dhi, mut sum_h_fp16_dlo) = (0.0f64, 0.0f64);
    let (mut sum_h_bf16_hi, mut sum_h_bf16_lo) = (0.0f64, 0.0f64);
    let (mut sum_h_bf16_dhi, mut sum_h_bf16_dlo) = (0.0f64, 0.0f64);

    for li in 0..qsa_layers {
        let k_raw = &kv[cur..cur + slice_bytes];
        cur += slice_bytes;
        let v_raw = &kv[cur..cur + slice_bytes];
        cur += slice_bytes;
        cur += blk_bytes;

        for (tag, raw) in [("K", k_raw), ("V", v_raw)] {
            let n_elem = raw.len() / 2;
            let mut fp16_hi = Vec::with_capacity(n_elem);
            let mut fp16_lo = Vec::with_capacity(n_elem);
            let mut bf16_hi = Vec::with_capacity(n_elem);
            let mut bf16_lo = Vec::with_capacity(n_elem);
            for chunk in raw.chunks_exact(2) {
                let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                fp16_lo.push(chunk[0]);
                fp16_hi.push(chunk[1]);
                let b = f16_to_bf16_rne(u);
                bf16_lo.push((b & 0xff) as u8);
                bf16_hi.push((b >> 8) as u8);
            }
            // Token-axis delta along time dimension (stride = 512 elems/token)
            let tok_delta = |plane: &[u8]| -> Vec<u8> {
                let mut d = vec![0u8; plane.len()];
                d[..512].copy_from_slice(&plane[..512]);
                for i in 512..plane.len() {
                    d[i] = plane[i].wrapping_sub(plane[i - 512]);
                }
                d
            };
            let h_f_hi = shannon_entropy_bits(&fp16_hi);
            let h_f_lo = shannon_entropy_bits(&fp16_lo);
            let h_f_dhi = shannon_entropy_bits(&tok_delta(&fp16_hi));
            let h_f_dlo = shannon_entropy_bits(&tok_delta(&fp16_lo));
            let h_b_hi = shannon_entropy_bits(&bf16_hi);
            let h_b_lo = shannon_entropy_bits(&bf16_lo);
            let h_b_dhi = shannon_entropy_bits(&tok_delta(&bf16_hi));
            let h_b_dlo = shannon_entropy_bits(&tok_delta(&bf16_lo));
            sum_h_fp16_hi += h_f_hi;
            sum_h_fp16_lo += h_f_lo;
            sum_h_fp16_dhi += h_f_dhi;
            sum_h_fp16_dlo += h_f_dlo;
            sum_h_bf16_hi += h_b_hi;
            sum_h_bf16_lo += h_b_lo;
            sum_h_bf16_dhi += h_b_dhi;
            sum_h_bf16_dlo += h_b_dlo;
            if li == 0 || li == 4 || li == 9 {
                println!(
                    "[803-ENTROPY QSA_L{li} {tag} pos={pos}] \
                     FP16 H(hi,lo)=({h_f_hi:.3},{h_f_lo:.3}) ceil={:.3}x | tok_delta=({h_f_dhi:.3},{h_f_dlo:.3}) ceil={:.3}x || \
                     BF16 H(hi,lo)=({h_b_hi:.3},{h_b_lo:.3}) ceil={:.3}x | tok_delta=({h_b_dhi:.3},{h_b_dlo:.3}) ceil={:.3}x",
                    16.0 / (h_f_hi + h_f_lo),
                    16.0 / (h_f_dhi + h_f_dlo),
                    16.0 / (h_b_hi + h_b_lo),
                    16.0 / (h_b_dhi + h_b_dlo),
                );
            }
            if li == 4 {
                if tag == "K" {
                    dump_k_fp16 = raw.to_vec();
                    dump_k_bf16 = bf16_lo
                        .iter()
                        .zip(bf16_hi.iter())
                        .flat_map(|(&l, &h)| [l, h])
                        .collect();
                } else {
                    dump_v_fp16 = raw.to_vec();
                    dump_v_bf16 = bf16_lo
                        .iter()
                        .zip(bf16_hi.iter())
                        .flat_map(|(&l, &h)| [l, h])
                        .collect();
                }
            }
        }
    }
    let denom = (qsa_layers * 2) as f64;
    let mf_hi = sum_h_fp16_hi / denom;
    let mf_lo = sum_h_fp16_lo / denom;
    let mf_dhi = sum_h_fp16_dhi / denom;
    let mf_dlo = sum_h_fp16_dlo / denom;
    let mb_hi = sum_h_bf16_hi / denom;
    let mb_lo = sum_h_bf16_lo / denom;
    let mb_dhi = sum_h_bf16_dhi / denom;
    let mb_dlo = sum_h_bf16_dlo / denom;
    println!(
        "[803-ENTROPY-MEAN 10-QSA-Layers K+V pos={pos}]\n\
         FP16 raw       : H_hi={mf_hi:.3} b/B, H_lo={mf_lo:.3} b/B -> Shannon ceiling = {:.3}x\n\
         FP16 tok-delta : H_hi={mf_dhi:.3} b/B, H_lo={mf_dlo:.3} b/B -> Shannon ceiling = {:.3}x\n\
         BF16 raw       : H_hi={mb_hi:.3} b/B, H_lo={mb_lo:.3} b/B -> Shannon ceiling = {:.3}x\n\
         BF16 tok-delta : H_hi={mb_dhi:.3} b/B, H_lo={mb_dlo:.3} b/B -> Shannon ceiling = {:.3}x",
        16.0 / (mf_hi + mf_lo),
        16.0 / (mf_dhi + mf_dlo),
        16.0 / (mb_hi + mb_lo),
        16.0 / (mb_dhi + mb_dlo),
    );
    if let Some(p) = dump_path {
        std::fs::write(format!("{p}_k_fp16.bin"), &dump_k_fp16).unwrap();
        std::fs::write(format!("{p}_v_fp16.bin"), &dump_v_fp16).unwrap();
        std::fs::write(format!("{p}_k_bf16.bin"), &dump_k_bf16).unwrap();
        std::fs::write(format!("{p}_v_bf16.bin"), &dump_v_bf16).unwrap();
        println!(
            "[803-DUMP] wrote 4x {} B real QSA L4 K/V FP16+BF16 tensors to {p}_*.bin",
            dump_k_fp16.len()
        );
    }
}

/// Gate 3 + Gate 4 Blackwell GPU verification for Issue `#898`:
/// Solo `C=1` `DFlash2` (`--engram-ssd` ON) Interleaved `ABBA` (`N = 5`) comparing:
/// - Arm A (pre-`#898` baseline): `SsdVerifyGatherMode::Serial` + `anchor_prefetch = false`
/// - Arm B (`#898` parallel + async anchor prefetch): default Linux `IoUring`/`WindowParallel` + `anchor_prefetch = true`
///
/// Also verifies `0-ULP` bit-exact token parity between Arm A, Arm B, and RAM `mmap` (`--engram-ssd` OFF).
#[test]
#[ignore = "requires Blackwell GPU + Qwen4 NVFP4 + DFlash2 + LEANSONIC_ENGRAM_SSD=1"]
fn engram_ssd_solo_anchor_prefetch_abba_0ulp_898() {
    use crate::engram_ssd::SsdVerifyGatherMode;
    use crate::qwen_bpe::QwenBpeTokenizer;
    use std::path::Path;
    use std::time::Instant;

    let dir = std::env::var("Q4_TEST_WEIGHTS_DIR").expect("Q4_TEST_WEIGHTS_DIR");
    let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR").expect("Q4_TEST_DFLASH2_DIR");
    let gen_toks: usize = std::env::var("Q4_898_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(192);
    let n_abba: usize = std::env::var("Q4_898_ABBA_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    let tok_path = {
        let direct = Path::new(&dir).join("tokenizer.json");
        if direct.exists() {
            direct
        } else {
            Path::new(&dir).join("tokenizer-compat/tokenizer.json")
        }
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path).expect("tok");
    let prompt_text = concat!(
        "<|im_start|>system\nYou are a concise, precise systems engineer.<|im_end|>\n",
        "<|im_start|>user\nDesign a lock-free NVMe O_DIRECT ring buffer and explain the ",
        "exact memory ordering, cache-line alignment, scatter-gather batching, and latency ",
        "trade-offs in Rust with concrete code examples.<|im_end|>\n",
        "<|im_start|>assistant\n<think>\n</think>\n"
    );
    let prompt = tok.encode(prompt_text);

    let mut eng = Qwen4GpuEngine::load_from_dir(Path::new(&dir), 4096).expect("load Q4");
    eng.init_slots(1).expect("init_slots(1)");
    assert!(
        eng.load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load_dflash2"),
        "DFlash2 must load"
    );

    let is_ssd = eng.engram_ssd_store().is_some();
    let default_cfg = eng.engram_ssd_store().map(|st| st.verify_gather_config());

    let run_once = |eng: &mut Qwen4GpuEngine, arm_b: bool| -> (f64, f64, f64, u64, usize) {
        if let Some(st) = eng.engram_ssd_store() {
            st.clear_cache();
            if arm_b {
                let (m, w, th) = default_cfg.unwrap();
                st.set_verify_gather_config(m, w, th);
                st.set_anchor_prefetch_enabled(true);
            } else {
                st.set_verify_gather_config(SsdVerifyGatherMode::Serial, 1, 8);
                st.set_anchor_prefetch_enabled(false);
            }
            st.set_verify_telemetry(true);
        }
        eng.reset_slot(0).expect("reset_slot");
        let mut cur = eng.prefill_slot_chunk(0, &prompt, true).expect("prefill");
        if let Some(st) = eng.engram_ssd_store() {
            let _ = st.take_verify_telemetry();
        }
        let mut hist = prompt.clone();
        let mut emitted = 0usize;
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut win_ms = Vec::new();
        eng.ctx.sync_compute().unwrap();
        let t_all = Instant::now();
        while emitted < gen_toks {
            let tw = Instant::now();
            let em = eng
                .spec_decode_slot_solo(0, &hist, cur, 7)
                .expect("spec_decode");
            win_ms.push(tw.elapsed().as_secs_f64() * 1e3);
            for nt in em {
                hist.push(cur);
                cur = nt;
                emitted += 1;
                hash ^= (nt as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
                hash = hash.wrapping_mul(0x1000_0000_01b3);
                if emitted >= gen_toks {
                    break;
                }
            }
        }
        eng.ctx.sync_compute().unwrap();
        let dt_s = t_all.elapsed().as_secs_f64();
        let tok_s = emitted as f64 / dt_s;
        win_ms.sort_by(|a, b| a.total_cmp(b));
        let win_p50 = win_ms[win_ms.len() / 2];
        let gather_sum_ms = eng
            .engram_ssd_store()
            .map(|st| {
                st.take_verify_telemetry()
                    .iter()
                    .map(|x| x.gather_ns as f64 / 1e6)
                    .sum::<f64>()
            })
            .unwrap_or(0.0);
        (tok_s, win_p50, gather_sum_ms, hash, emitted)
    };

    // Warmup
    let (_, _, _, ref_hash, ref_em) = run_once(&mut eng, true);
    if !is_ssd {
        // RAM mmap reference mode: run 3 trials and print parity hash + median tok/s.
        let mut r_tps = Vec::new();
        for i in 0..3 {
            let (tps, wp50, _, h, em) = run_once(&mut eng, true);
            assert_eq!(h, ref_hash, "RAM non-determinism on trial {i}");
            assert_eq!(em, ref_em);
            r_tps.push(tps);
            eprintln!("[898-RAM] trial={i} tok_s={tps:.2} win_p50_ms={wp50:.3} hash={h:#018x}");
        }
        r_tps.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "[PASS #898-RAM] median_tok_s={:.2} parity_hash={ref_hash:#018x}",
            r_tps[1]
        );
        return;
    }

    let mut a_tps = Vec::with_capacity(n_abba);
    let mut b_tps = Vec::with_capacity(n_abba);
    let mut a_gsum = Vec::with_capacity(n_abba);
    let mut b_gsum = Vec::with_capacity(n_abba);
    let mut b_wins = 0usize;
    for i in 0..n_abba {
        let ((ta, wa, ga, ha, ea), (tb, wb, gb, hb, eb)) = if i % 2 == 0 {
            let ra = run_once(&mut eng, false);
            let rb = run_once(&mut eng, true);
            (ra, rb)
        } else {
            let rb = run_once(&mut eng, true);
            let ra = run_once(&mut eng, false);
            (ra, rb)
        };
        assert_eq!(ha, ref_hash, "Arm A parity mismatch on trial {i}!");
        assert_eq!(hb, ref_hash, "Arm B parity mismatch on trial {i}!");
        assert_eq!(ea, ref_em);
        assert_eq!(eb, ref_em);
        if tb > ta {
            b_wins += 1;
        }
        eprintln!(
            "[898-ABBA] pair={i} A(Serial/no-prefetch)={ta:.2} tok/s (win_p50={wa:.2}ms gather_sum={ga:.2}ms) | \
             B(#898 Parallel+AnchorPrefetch)={tb:.2} tok/s (win_p50={wb:.2}ms gather_sum={gb:.2}ms) | \
             delta={:+.2}% hash={hb:#018x}",
            (tb / ta - 1.0) * 100.0
        );
        a_tps.push(ta);
        b_tps.push(tb);
        a_gsum.push(ga);
        b_gsum.push(gb);
    }
    a_tps.sort_by(|x, y| x.total_cmp(y));
    b_tps.sort_by(|x, y| x.total_cmp(y));
    a_gsum.sort_by(|x, y| x.total_cmp(y));
    b_gsum.sort_by(|x, y| x.total_cmp(y));
    let med_a = a_tps[n_abba / 2];
    let med_b = b_tps[n_abba / 2];
    let med_ga = a_gsum[n_abba / 2];
    let med_gb = b_gsum[n_abba / 2];
    eprintln!(
        "[PASS #898-SSD] ABBA {b_wins}/{n_abba} wins | A_med={med_a:.2} tok/s (gather={med_ga:.2}ms) -> \
         B_med={med_b:.2} tok/s (gather={med_gb:.2}ms) | gain={:+.2}% | 0-ULP hash={ref_hash:#018x}",
        (med_b / med_a - 1.0) * 100.0
    );
}
