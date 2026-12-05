# LeanSonic

次世代ハイブリッド線形/疎 MoE ＆ Looped LLM（**`Qwen4-35B-A3B`**・**`Inkling-2-Mini`**・**`Qwen3.8-Flash-Next`**）を対象とした、**Lean 4 形式検証済み・NVIDIA Blackwell 専用ミニマム Rust 推論エンジン ＆ 人間レビュー不要の自律最適化パイプライン**。

**[English](./README.md)** | [日本語ドキュメント](./README.ja.md) | **[全リリース履歴索引 (`v0.1.0`〜`v2.9.1`)](./docs/releases/INDEX.ja.md)** | **[カーネル＆アーキテクチャ逆引き地図](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

![RTX PRO 5000 Step 5 Roofline Infographic](./docs/benchmarks/pro5000_3model_16k_2k_step5.svg)

---

## 最新 3 モデル実測ベンチマーク（`NVIDIA RTX PRO 5000 72 GB Blackwell`, `sm_120a`）

同一セッション往復 `ABBA` 反復・`compute-sanitizer --padding 65536`（`0 errors`）・貪欲デコード **`100% 0-ULP` 完全一致**（`Solo == MTP == DFlash2`）による `RTX PRO 5000 72 GB`（実測 `1,229.0 GB/s` GDDR7、`1,160.1 TFLOPS` NVFP4 Tensor Core）上の最新スコアです。詳細レシート：[`docs/benchmarks/pro5000_3model_16k_2k_step5.md`](./docs/benchmarks/pro5000_3model_16k_2k_step5.md) • [`pro5000_3model_16k_2k_step5.json`](./docs/benchmarks/pro5000_3model_16k_2k_step5.json) • **[Rival Watch (`LeanSonic` vs `Basalt`, `2026-12-05`)](./docs/benchmarks/rival_basalt_qwen4_20261205.md)**。

| モデル ＆ 量子化プロファイル | VRAM 常駐量（＋ Host Engram） | `16K` Cold / Warm Prefill (`tok/s`) | `64K` / `128K` Prefill (`tok/s`) | Solo Decode (`B=1`, `tok/s`) | 実コード `16K→2K` (`tok/s`) | 投機 Peak `16K→2K` (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4-35B-A3B` (`NVFP4 + Preset A`, `v2.9.0`) ★** | **`20.39 GiB`**（＋ `19.07 GiB` Engram `mmap`） | **`13,708.6` / `14,301.7`** | **`13,101.1` / `12,045.6`** | **`207.3`（単独 1 位）** | **`349.4` auto / `353.3` k=4（単独 1 位）** | **`797.3〜809.6`（`DFlash2` 1 位）/ `604.5`（`MTP`）** |
| **`Qwen4-35B-A3B` (`NVFP4 + Preset B`, `v2.9.0`)** | **`20.09 GiB`**（`128K` FP16 KV 込 `22.32 GiB`） | **`12,534.6`** / — | — | `204+` | **`305.7`** | **`784.6`（`DFlash2`）** |
| **`Inkling-2-Mini`（公式 `NVFP4`）** | **`18.38 GiB`**（Engram なし・`48` 回ループ層） | **`15,881.0`（単独 1 位）** / — | — | `194.2` | `238.8` | `713.2`（`DFlash2`） |
| **`Qwen3.8-Flash-Next`（`FLIST 3.5 bpw`）** | **`約 40.0 GiB`**（＋ `27.6 GiB` `HostPinned` Engram） | `7,911.6〜8,080.3` / — | — | `161.5` | `235.3` | `410.5〜432.2`（`MTP+Suffix`） |
| **16 GB コンシューマー機（`FLIST 3.0 bpw` ゼロスピル）** | **`13.07〜14.64 GiB`**（`RTX 5070 Ti` / `5060 Ti 16GB`） | 全 MoE 層 GDDR7 常駐（PCIe スピル `0`） | 最大 `128K`（`BasinKV` / `INT8`） | — | — | **`274.5`**（`Qwen4`）/ **`402.4`**（`Inkling-2 C=8`） |

---

## なぜ `LeanSonic` なのか？

1. **Blackwell（`sm_120`）の「性能の崖」と潜在バグを Lean 4 で構造排除**: `64 KiB → 100 KiB` の離散 SMEM カーブアウト境界超過による L1 キャッシュ激減（`64 → 28 KiB`）、`union Smem` 生存期間エイリアス、レジスタスピル（`STACK > 0`）、ループ層で増幅する `1-ULP` 誤差を **Lean 4 形式仕様（`spec/`、`0 sorry`・独自公理 `0`）** で事前証明し、Rust / CUDA ヘッダを一方向生成します。
2. **人間レビュー不要の自律改善ループ（Immutable Trust Core）**: 凍結信頼コア（`Gate 0`: `Axioms.lean`・`ci/`・`.github/`・`CODEOWNERS`）を物理分離し、AI エージェントによるテスト改ざん（Reward Hacking）やモデル間干渉（`ChangeImpactAndNonInterference.lean`）を機械的にブロックしたまま **`Issue → PR → 5 段階ゲート → マージ → Release`** を自律運用します。
3. **サードパーティ依存ゼロの純 Rust 構成**: `leansonic-core`・`leansonic-tuner`・`leansonic-cli` はすべて Rust 標準ライブラリのみで実装されており、高速ビルドとゼロオーバーヘッド NVTX v3 計装（`--features nvtx`）を備えます。

> **「人間は Lean の定義だけ（メジャーリリース番号相当）参加し、あとは AI が自動で改善する（マイナーリリース番号相当）形態にしました。トークンの続く限り自動で改善できるように。人間はこの改善ループに Issue を投げ込むだけにしたかった。」**

---

## 3 コマンド・クイックスタート

```bash
# 1. 外部クレート依存ゼロでビルドし、ローカル全ゲート（Gate 0〜3 + Hygiene）を一括検証
git clone https://github.com/tjm8874/LeanSonic.git && cd LeanSonic
cargo build --release -p leansonic-cli
./tools/check_all_gates.sh

# 2. 単発プロンプト推論 (`-p`) または 16K->2K 投機デコード実測ベンチマーク (`bench`)
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --spec auto -p "Rustで非再帰クイックソートを実装してください。" --max-tokens 256
./target/release/leansonic bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --spec auto --tokens synth:16384 --gen 2048 --repeat 3

# 3. OpenAI API 互換 HTTP + SSE サーバ起動 (`GET /v1/models`, `POST /v1/chat/completions`, `-p` と 0-ULP 一致)
./target/release/leansonic serve --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --spec auto --host 127.0.0.1 --port 8080
```

SSE ストリーミング呼び出しおよび品質・影響範囲検証サブコマンド（`canary`, `eval-kld`, `multiseq`, `impact`）：

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":64,"stream":true}'

# 128K 長文 Needle 検証、BF16 参照に対する Teacher-Forced KLD 監査、Lean 4 カーネル逆引き
./target/release/leansonic canary --weights "$MODEL_DIR" --long
./target/release/leansonic eval-kld --weights "$MODEL_DIR" --ref "$REF_KLD" --q4-mode prefill-all
./target/release/leansonic impact --trace-kernel q4_pf_moe_nvfp4_up_mxf4
```

---

## モデルの準備方法

VRAM 容量別の推奨構成・テキスト専用軽量パック作成（`python3 tools/pack_inkling_text.py`）・ドラフター設定の全手順は **[docs/MODEL_PREPARATION.ja.md](./docs/MODEL_PREPARATION.ja.md)**（[English](./docs/MODEL_PREPARATION.md)）を、スタンドアロン `3.0` / `3.5` / `5.0 bpw` 量子化（`leansonic quantize-flist`）は **[docs/FLIST_QUANTIZATION.ja.md](./docs/FLIST_QUANTIZATION.ja.md)**（[English](./docs/FLIST_QUANTIZATION.md)）を、参照 KLD チェックサムは **[docs/inkling-reference.md](./docs/inkling-reference.md)** を参照してください。

| モデル / ドラフター | 公式 Hugging Face 配布元 | 形式 / 特徴 | 推奨 VRAM |
| :--- | :--- | :--- | :---: |
| **Qwen4-35B-A3B-NVFP4** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ModelOpt NVFP4 MoE ＋ 既定 `Preset A`（`Q8` Dense+Shared / `FP8` HC、`LSQ4DQC1` キャッシュ、`20.39 GiB` VRAM） | 24 〜 32 GB+ |
| **Qwen4-35B-A3B-Dflash2** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5 層ブロック拡散ドラフター（`--drafter <dir>` ＋ `CurveK` `--spec auto`、`0-ULP` 完全一致検証） | +0.8 GB |
| **Qwen4-35B-A3B-FP8（公式）** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | 公式 OCP FP8 E4M3fn MoE + FP8 PLE Engram（`40/40` 常駐、72 GB で最大 `1M` FP16 KV） | 48 〜 96 GB |
| **Qwen4-35B-A3B（BF16 元重み）** | https://huggingface.co/Qwen/Qwen4-35B-A3B | `leansonic quantize-flist` 入力用（`5.0 bpw` 32 GB / `3.0 bpw` 16 GB ゼロスピル生成） | 16 GB+（FLIST 後） |
| **Inkling-2-Mini（公式）** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16（`24 → 48` 回ループ層、`tiktoken/`・`mtp.safetensors` 同梱） | 24 〜 32 GB+ |
| **Inkling-2-Mini DFlash 2** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5 層ブロック拡散ドラフター（`LEANSONIC_DFLASH2_DIR` / `--drafter`） | +1.0 GB |
| **Inkling-2-Mini（BF16 元重み）** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | `leansonic quantize-flist` 入力用 → `13 GB` 16 GB ゼロスピル単一パック生成 | 16 GB+（FLIST 後） |
| **Qwen3.8-Flash-Next（公式）** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | `3:1` GDN + QSA + `512` MoE + `51B` Engram（`quantize-flist --bpw 3.5` → `40 GiB` VRAM） | 48 〜 72 GB+ |

---

## 統一 Self-Documented `config.json`（`v2.0.0`）

全実行時パラメータは [`spec/LeanSonic/ConfigSchema.lean`](./spec/LeanSonic/ConfigSchema.lean) を単一ソースとする **Lean 4 検証済み・外部依存ゼロの Self-Documented `config.json`**（`schema_version: "2.0"`、`Description / Range / Default / Setting` 4 フィールド構造・タイポ候補付き厳格検証・優先順位 `CLI > config.json > Default`）に統一されています。

```bash
# GPU / モデル別の推奨プリセットを生成 (16gb-inkling | 32gb-inkling | 72gb-qwen38)
leansonic init-config --preset 16gb-inkling --output leansonic.json

# config.json で起動、および解決済み Effective Config + SHA-256 レシートの出力
leansonic --config leansonic.json serve
leansonic dump-config --config leansonic.json
```

- **Lean 4 自動生成パラメータリファレンス**: [`docs/CONFIG_REFERENCE.md`](./docs/CONFIG_REFERENCE.md)
- **`v1.x → v2.0.0` 移行ガイド ＆ 全 `LEANSONIC_*` 変数一覧**: [`docs/MIGRATION_v2.ja.md`](./docs/MIGRATION_v2.ja.md)（[English](./docs/MIGRATION_v2.md)）

---

## 三層ハイブリッド構成 ＆ 5 段階の機械的マージゲート

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 第1層: Lean 4 形式仕様・不変条件証明・定数コード生成 (`spec/`)               │
│  • SM120 `{0,8,16,32,64,100} KiB` Carveout・レジスタ枠・非エイリアス証明      │
│  • モデル間 `0-ULP` 非干渉性＆最小回帰テスト選択 (`ChangeImpact...lean`)     │
│  • `lake exe leansonic-gen ..` により `generated_*.rs`・`.cuh`・設計書を生成 │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 第2層: 離散崖プルーナ ＆ Whole-Model Roofline 探索 (`leansonic-tuner`)       │
│  • L1 枯渇カーブアウト、スピル危険構成、クラスタ端数アイドルを事前枝刈り     │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 第3層: ミニマム Rust ランタイム ＆ Blackwell PTX (`crates/`, `kernels/`)     │
│  • 物理分離された 3 モデル実装 (`inkling2` / `qwen38` / `qwen4`、横断依存 0) │
│  • ネイティブ `mxf4nvf4`・Planar Block-128・FLIST TC・Split-KV・CUDA Graph   │
└──────────────────────────────────────────────────────────────────────────────┘
```

| ゲート | 検査領域 | 検証スクリプト / コマンド | 機械的に強制される合格条件 |
| :--- | :--- | :--- | :--- |
| **Gate 0** | 凍結信頼コア | `ci/check_immutable_core.py` | `Axioms.lean`・`ci/`・`.github/`・`CODEOWNERS`・`benches/goldens/` への変更を自動 PR から完全ブロック。 |
| **Gate 1** | 形式証明・SSOT | `lake build` + `ci/check_lean_axioms.py` | 全定理で `sorry`・`native_decide`・独自 `axiom` ゼロ、かつ Lean 生成全 `8` ファイルの差分ゼロを強制。 |
| **Gate 2** | SASS ＆ Hygiene | `ci/audit_sass.py` + `tools/check_hygiene.py` | `sm_120a`/`sm_121a` `STACK: 0`・`odd_UR_LDGSTS: 0`・`clippy -D warnings`・`> 500 KiB` 膨張＆リンク切れゼロ。 |
| **Gate 3** | 数値厳密一致 | `leansonic verify-parity` + `memcheck` | `0-ULP` 一致（`Solo == MTP == DFlash2`, `C=1 == C=64`, `-p == serve`）＋ `compute-sanitizer --padding 65536`（`0 errors`）。 |
| **Gate 4** | 実機統計非退行 | `ci/abba_stat_gate.py` | 隔離された Blackwell 実機での同一セッション交互反復（`ABBA × N`）ブートストラップ 95% 信頼区間判定。 |
| **Gate 5** | 自動配信 | `.github/workflows/autonomous_loop.yml` | 直列 Merge Queue 検証通過後の自動マージ ＆ Linux `x86_64` バイナリ同梱 GitHub Release 自動発行。 |

---

## 最新リリース（直近 5 件）

`v0.1.0`〜`v2.9.3` の全 `73` リリース履歴一覧：**[`docs/releases/INDEX.ja.md`](./docs/releases/INDEX.ja.md)**（[English Index](./docs/releases/INDEX.md)）。

| リリース | 日時 (UTC) | ハイライト | レポート |
| :--- | :---: | :--- | :---: |
| **`v2.9.3`** | `2026-12-05` | **Rival Benchmark Watch（`#518`）— `LeanSonic v2.9.2 (10f28c5)` vs `Basalt main@89c9403421 (v0.6.2)`（`Qwen4-35B-A3B NVFP4`）**: `RTX PRO 5000 72 GB` 往復 `ABBA` 対決（`LeanSonic` は `16K` `FP16` Prefill `+4.3%` `13,822` vs `13,256 tok/s`・Host RAM `-50.6%` `23.7` vs `47.9 GiB`・`0-ULP` 形式証明で先行；`Basalt` は `DFlash 2` `struct` `899` vs `575` / `19K` 実コード `401` vs `327`・`MTP`・`C=8..32` `970 tok/s` で先行）＋日付・版入り比較図 [`rival_basalt_qwen4_20261205.svg`](./docs/benchmarks/rival_basalt_qwen4_20261205.svg) | [JA](./docs/releases/v2.9.3_report.ja.md) / [EN](./docs/releases/v2.9.3_report.md) |
| **`v2.9.2`** | `2026-12-05` | **`Qwen4-35B-A3B` 短尺・端数 Prefill チャンク（`m = 2..31`）`BlockQuant` 事前量子化修正 ＆ フェイルクローズ不変条件ガード**: `pf_gemm_dense` の `m = 2..31` フォールバック時に `(pf.flist_xq, pf.flist_xsc)` へ事前量子化し、`check_gemv_bq_prequant_invariant` ガード＋単体テストと `memcheck --padding 65536` `0 errors` を確認（`m == 1` / `m >= 32` は `0-ULP` 不変） | [JA](./docs/releases/v2.9.2_report.ja.md) / [EN](./docs/releases/v2.9.2_report.md) |
| **`v2.9.1`** | `2026-12-05` | **外部 DX・CI 同期・リポジトリ衛生総点検（`#515`）**: GitHub Releases 画像/相対リンク 404 自動変換（[`tools/render_release_notes.py`](./tools/render_release_notes.py)、公開全 `22` URL `HTTP 200` 確認）、Lean 全 `8` 生成物差分＋`06_dense_hc_quant.cuh` / `dense_quant.rs` 地図同期の CI 強制、`README` 軽量化（`62〜64 KiB → 20 KiB 未満`、`<= 30 KiB` 上限ゲート）＋ [`INDEX.ja.md`](./docs/releases/INDEX.ja.md) 分離、新規 `> 500 KiB` バイナリ膨張ガード（推論変更 `0` 行） | [JA](./docs/releases/v2.9.1_report.ja.md) / [EN](./docs/releases/v2.9.1_report.md) |
| **`v2.9.0`** | `2026-12-05` | **`Qwen4-35B-A3B` Step 5 理論天井加速（`#516`）**: SM120a ネイティブ 2 項 `mxf4nvf4.block_scale` Prefill MoE（追加 VRAM `0 B`・`Top-1 = 85.04%`）で **`16K` Cold/Warm `13,708.6 / 14,301.7 tok/s`（`+34.6%`）**・**`64K` `13,101.1 tok/s`**、さらに `multi4` GEMV 融合＋全 68 カーネル CUDA Graph 化 `DFlash2`＋`Zero-SSM-Copy` `rollback_graphs` で **`16K→2K` Decode 全 3 指標単独 1 位**（**`Solo` `207.3`**・**実コード `349.4〜353.3`**・**Peak `797.3〜809.6 tok/s`**、`100% 0-ULP`） | [JA](./docs/releases/v2.9.0_report.ja.md) / [EN](./docs/releases/v2.9.0_report.md) |
| **`v2.8.1`** | `2026-12-05` | **エージェント文書ダイエット（`SKILL.md` `-66.5%`）・Public Hygiene CI ＆ 1 コマンド Gate 統合（`#511`）**: プライバシー・Trojan 双方向文字・不要バイナリ検査を [`tools/check_hygiene.py`](./tools/check_hygiene.py) で CI 自動化し、[`./tools/check_all_gates.sh`](./tools/check_all_gates.sh) と `SKILL.md <= 3.5 KiB` 上限を整備 | [JA](./docs/releases/v2.8.1_report.ja.md) / [EN](./docs/releases/v2.8.1_report.md) |

---

## コントリビューション・バージョニング・謝辞

- **開発ガイド ＆ AI エージェントスキル**: ローカル 5 段階ゲート検証と `sm_120` 資源則は **[CONTRIBUTING.md](./CONTRIBUTING.md)** を、自律エージェント用ワークスペーススキルは **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** を参照してください。
- **バージョン番号ポリシー（`vX.Y.Z`）**: **メジャー（`X`）**＝Lean 形式仕様・信頼コアの変更または新規 LLM 系統対応、**マイナー（`Y`）**＝AI 自律改善マイルストーン統合、**パッチ（`Z`）**＝個別 PR・環境整備スナップショット。
- **謝辞・クレジット**: `Qwen3.8` のハイブリッド投機デコード・サイドストリーム Engram オーバーラップ・広幅 Prefill は MIT ライセンスの **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** および **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)** の知見に学びクリーンルームで再実装したものです（詳細と Lean 4 証明範囲は **[CREDITS.md](./CREDITS.md)** を参照）。
- **ライセンス**: MIT License — **[LICENSE](./LICENSE)** を参照してください。
