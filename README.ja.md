# LeanSonic

LeanSonic は、NVIDIA Blackwell GPU（`sm_120a` / `sm_121a`）向けに構築された **Lean 4 形式検証済み・外部依存ゼロの純 Rust / CUDA 推論エンジン** です。形式証明と自律最適化パイプラインを組み合わせ、次世代ハイブリッド MoE / Looped LLM（**`Qwen4-35B-A3B`**・**`Inkling-2-Mini`**・**`Qwen3.8-Flash-Next`**）をビット完全一致（`0-ULP`）のまま高速実行します。

**[English](./README.md)** | [日本語ドキュメント](./README.ja.md) | **[最新リリース (`v2.24.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v2.24.0)** | **[全リリース履歴索引 (`v0.1.0`〜`v2.24.0`)](./docs/releases/INDEX.ja.md)** | **[カーネル＆アーキテクチャ逆引き地図](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## 最新 Blackwell 実測ベンチマーク（`v2.24.0`, `sm_120a`）

`compute-sanitizer --padding 65536`（`0 errors`）・`2,683` 本の Lean 4 定理（`0 sorry`・独自公理 `0`）・**`0-ULP` 貪欲一致**（`Solo == MTP == DFlash2 == C=1..32 == --engram-ssd`）および同一実機直接対決レシート（`Basalt v0.7.3 fc721dec25` 対比 [`#720`→`#757`](./docs/benchmarks/rival_basalt_073_qwen4_20261211.md)、`2026-12-11`）で検証済みです。
*用語凡例：* **NVFP4**＝Blackwell 4-bit FP4 重み/KV · **DFlash2**＝5 層ブロック拡散投機ドラフター · **MTP**＝ネイティブ 1 層複数トークン予測ヘッド · **Engram SSD**＝N-gram 埋め込みの `O_DIRECT` NVMe 配置 · **0-ULP**＝単独デコードとのビット完全一致。

### 1. ワークステーション帯（`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell）

![RTX PRO 5000 72GB v2.23.0 ベンチマークインフォグラフィック](./docs/benchmarks/rtx_pro5000_72gb_v2230.ja.svg)

| モデル ＆ プロファイル | VRAM 常駐量 | `16K` Prefill | Solo (`B=1`) | 投機 (`C=1`) | 最大並列 (`C=32`, `gen 256`) | 最大コンテキスト |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B NVFP4` ★** | **`20.1 GiB`** | **`27,813 tok/s`** (`NVFP4` `0-ULP`; **`29,899`** / cold `30,242` `auto`) | **`277.0 tok/s`** | **`1,004 tok/s`** (`DFlash2` `struct`) | **`5,802 tok/s`** (`NVFP4` KV / **`5,578`** `INT8`, `0-ULP`) | **`1M`**（`28.6 GiB` VRAM） |
| **`Inkling-2-Mini NVFP4`** | **`18.4 GiB`** | **`15,881 tok/s`** | `194.2 tok/s` | `713 tok/s` (`DFlash2`) | — | `512K`（`BasinKV`） |
| **`Qwen3.8-Flash-Next` (`3.5 bpw`)** | **`40.0 GiB`** | `8,080 tok/s` | `161.5 tok/s` | `432 tok/s` (`MTP`) | — | `256K+`（`NVFP4` KV） |

- **補足・公平比較注記（`#720`→`#757`・`RTX PRO 5000 72 GB`・`Qwen4-35B-A3B NVFP4` vs `Basalt v0.7.3 fc721dec25`）**:
  - **LeanSonic 優位項目**: **Cold Prefill（`#731`＋`#757`, `100% 0-ULP`）**（`16K NVFP4` 既定 `0-ULP` **`27,812.7`** [`+4.6%` vs Basalt `26,596`] / `auto` **`29,899.0`** [コールド `30,242.1`, **`+12.4%`**、`v2.21.0` `25,892.1` から向上]、`64K NVFP4` **`28,148.1`** [コールド `28,416.9`, **`+10.9%`** vs `25,388`]、`16K INT8` 既定 `0-ULP` **`27,078.6`** [コールド `27,442.7`] vs `27,160`、`64K INT8` `25,600.2` vs `24,728` [`+3.5%`]）、`C=1` `Solo`（`276.9 / 276.2 / 276.6` `INT8`・`277.1 / 276.4 / 277.3` `NVFP4`、**`+5.4%〜6.8%`**）、`C=16`/`C=32` 並列 `DFlash2` vs `Basalt pc=0`（`C=16` **`4,261.4`** `INT8` / **`4,410.1`** `NVFP4` [`+44.1%〜60.8%`]、`C=32` **`5,578.1`** `INT8` / **`5,802.1`** `NVFP4` [`v2.21.0` `3,940.3` から `+47.3%`] vs `3,576.7 / 3,367.8` [**`+56.0%〜72.3%`**]、`100% 0-ULP`）、**長文脈 `DFlash2` Recall（`#704`, `0-ULP`）**（`16K` `732.2`・`64K` `319.0`・`128K` `250.8`・`64K` Non-Recall `555.0`）、VRAM/Host RAM 効率（空き VRAM `+122–144 MiB`・OS キャッシュ `-24.6 GiB`・`--ple-quant iq4_nl` `13.46 GiB` / `--engram-ssd` `0.25 GiB`）、および **`2,683` 本の Lean 4 定理（`41` モジュール）**（`leanchecker` + `con-ron --verified`）。
  - **`Basalt v0.7.3` 優位項目**: 短文 `C=1` `DFlash2` の `conv`（`473.7–490.2` vs `289.3–339.6`）・`prose`（`362.7–372.9` vs `299.2–319.0`；`struct NVFP4` は `1,004.3` [最高 `1,015.7`] vs `1,003.7` で互角）、および `pc=6` キャッシュ有の並列 `DFlash2`（`C=16` `5,455–5,618`、`C=32` `6,308–6,511`）。
- **再現手順 ＆ 詳細レシート**: **[1 コマンド再現 (`tools/repro_headline.sh`)](./docs/benchmarks/README.md)** · [**直接対決 vs `Basalt v0.7.3`（`#720`→`#757`）**](./docs/benchmarks/rival_basalt_073_qwen4_20261211.md) · [**`30K+` Cold Prefill（`#757`）**](./docs/benchmarks/prefill_30k_757_20261211.md) · [**高並列 `C=16/32`（`#730`）**](./docs/benchmarks/multiseq_dflash2_730_20261211.md) · [**適応 Suffix `DFlash2`（`#704`）**](./docs/benchmarks/adaptive_suffix_704_20261210.md) · [**16 GB 公式 `NVFP4` `2.6–3.7×`（`#703`）**](./docs/benchmarks/rtx5070ti_16gb_int8_dflash2_20261210.md)。

### 2. 実機 16 GB コンシューマー帯（`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v2.23.0`）

実機 `RTX 5070 Ti 16 GB` で用途別の 2 モードを実証済み（全点 `0-ULP`・`memcheck 0 errors`）：**最高精度＆超長文脈モード（公式 `NVFP4` `KLD 0.0015` — `#703` 自動最適化：`Q8 lm_head` `-509 MiB` ＋ Solo/`DFlash2` 両対応 `BevyRunaheadCache` により Solo `155.5〜163.6 tok/s` `2.61×〜2.75×`、`DFlash2` `struct` `184.9 tok/s` `2.11×` / `conv` `110.3` `3.05×` / `prose` `131.1` `3.74×`・`0` OOM、さらに In-Place NVFP4 BasinKV `5,760 B/tok` ＋ `ExactFp32` 待機 GDN 既定 [`#570`](./docs/benchmarks/statetier_nvfp4_kv_audit_570_20261207.md) ＋ `--engram-ssd` `O_DIRECT` で RAM `20.3〜38.1 GiB` 解放）** と **ゼロスピル高速モード（`FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill：`16K` Cold Prefill `11,497 tok/s` `5.17×` [`#719`](./docs/benchmarks/rtx5070ti_flist_prefill16k_719_20261210.md)・Solo `162.6`/`169.0 tok/s`・`C=4` `448.0 tok/s`）**：

![RTX 5070 Ti 16GB v2.23.0 ベンチマークインフォグラフィック](./docs/benchmarks/rtx5070ti_16gb_v2230.ja.svg)

| 主メモリ | Engram RAM 常駐 | Engram NVMe SSD (`--engram-ssd`) | 推奨並列構成（`512K` / `1M`） |
| :---: | :---: | :---: | :--- |
| **32 GB** | OOM / Swap (`33.2 > 32 GB`) | **`18.5 GiB` KV → 最大 `~3.2M tok`** | **`512K × 4 = 2M`**（KV `11.25 GiB`・スワップゼロ） |
| **64 GB** | `30.2 GiB` KV → `~5.4M tok` | **`50.5 GiB` KV → 最大 `~9.0M tok`** | **`1M × 8 = 8M`** / **`512K × 16 = 8M`** |
| **96 GB** | `62.2 GiB` KV → `~11.1M tok` | **`82.5 GiB` KV → 最大 `~14.6M tok`** | **`1M × 10 = 10M`** (RAM) / **`1M × 14`** (SSD) |
| **128 GB** | `94.2 GiB` KV → `~16.8M tok` | **`114.5 GiB` KV → 最大 `~20.3M tok`** | **`1M × 16 = 16M`** (RAM) / **`1M × 20`** (SSD) |

| Real `RTX 5070 Ti` Speed (`FLIST 3.0 bpw`, `#719`) | **`11,497 tok/s`** (`16K` Cold Prefill, `5.17×`) | **`169.0 tok/s`** Code Decode | **`448.0 tok/s`** `C=4` Code |
| :--- | :---: | :---: | :---: |
| Real `RTX 5070 Ti` Speed (`Official NVFP4`, `#703`) | **`163.6 tok/s`** Solo (`2.75×`, `0-ULP`) | **`184.9 tok/s`** `DFlash2` `struct` (`2.11×`) | **`219.5 tok/s`** `C=8` (`0` OOM) |

*（注：並列コンテキスト上限は公式 `NVFP4` Bevy Spill + BasinKV 基準。公式 `NVFP4` 実機速度は `#703` で `2.61×〜3.74×` 高速化済み（Solo `155.5〜163.6 tok/s`・`DFlash2` `110.3〜184.9 tok/s`・`5/5` ABBA 全勝・`0-ULP`：[詳細レシート](./docs/benchmarks/rtx5070ti_16gb_int8_dflash2_20261210.md)）。`FLIST 3.0 bpw` は `40/40 VRAM` Zero-Spill のため主メモリ余裕はさらに大きくなります。）*

---

## なぜ `LeanSonic` なのか？

1. **Blackwell（`sm_120`）の「性能の崖」と潜在バグを Lean 4 で構造排除**: `64 KiB → 100 KiB` の離散 SMEM カーブアウト境界超過による L1 キャッシュ激減（`64 → 28 KiB`）、`union Smem` 生存期間エイリアス、レジスタスピル（`STACK > 0`）、`O_DIRECT` 境界超過、ループ層で増幅する `1-ULP` 誤差を **Lean 4 形式仕様（`spec/`・`2,683` 定理・`0 sorry`・独自公理 `0`）** で事前証明し、Rust / CUDA ヘッダを一方向生成します。
2. **人間レビュー不要の自律改善ループ（Immutable Trust Core）**: 凍結信頼コア（`Gate 0`: `Axioms.lean`・`ci/`・`.github/`・`CODEOWNERS`）を物理分離し、AI エージェントによるテスト改ざん（Reward Hacking）やモデル間干渉（`ChangeImpactAndNonInterference.lean`）を機械的にブロックしたまま **`Issue → PR → 5 段階ゲート → マージ → Release`** を自律運用します。
3. **サードパーティ依存ゼロの純 Rust 構成**: `leansonic-core`・`leansonic-tuner`・`leansonic-cli` はすべて Rust 標準ライブラリのみで実装されており、高速ビルドとゼロオーバーヘッド NVTX v3 計装（`--features nvtx`）を備えます。

> **「人間は Lean の定義だけ（メジャーリリース番号相当）参加し、あとは AI が自動で改善する（マイナーリリース番号相当）形態にしました。トークンの続く限り自動で改善できるように。人間はこの改善ループに Issue を投げ込むだけにしたかった。」**

---

## 前提環境 ＆ 3 ステップ・クイックスタート

### 前提環境（Requirements）
- **GPU（推論実行時）**: NVIDIA Blackwell 専用（`sm_120a` / `sm_121a`：RTX 5070 Ti 16 GB、RTX 5090、RTX PRO 4500 32 GB、RTX PRO 5000 72 GB 等）。
- **OS ＆ ソフトウェア**: Linux `x86_64`、NVIDIA ドライバ（`595+`）＋ CUDA 13 NVRTC（`libnvrtc.so.13`、`LEANSONIC_NVRTC_PATH` で指定可）、ソースビルド時は **Rust `>= 1.89`**、ディスク空き約 `43 GB`（`Qwen4-35B-A3B-NVFP4` + `Dflash2`）。
- **コントリビュータ・形式証明検証のみ**: Lean 4（`spec/lean-toolchain`: `leanprover/lean4:v4.36.0`、`elan` 経由）— **推論のビルド・実行には不要** です。

### 3 ステップ・クイックスタート
```bash
# 1. バイナリ入手：GitHub Releases から Linux x86_64 配布版 (+ .sha256) を取得、またはソースビルド
git clone https://github.com/tjm8874/LeanSonic.git && cd LeanSonic
cargo build --release -p leansonic-cli

# 2. 重み取得（NVFP4 約 42 GB + DFlash2 約 0.8 GB；要 `pip install -U huggingface_hub`）
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./weights/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./weights/Qwen4-35B-A3B-Dflash2

# 3. 推論 (`-p`) または OpenAI API 互換 HTTP + SSE サーバ起動（16 GB GPU / 32〜64 GB RAM は `--engram-ssd` 追加）
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto -p "Rustで非再帰クイックソートを実装してください。" --max-tokens 256
./target/release/leansonic serve --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto --host 127.0.0.1 --port 8080
```

### Blackwell GPU なしで 5 分以内に試せること
GPU も重みも不要で、ビルド直後に形式仕様・`0-ULP` CPU パリティ・SKU 可搬性・全テストを検証できます：
```bash
./target/release/leansonic info
./target/release/leansonic verify-parity
./target/release/leansonic --audit-sku-portability
./target/release/leansonic impact --trace-kernel q4_pf_moe_nvfp4_up_w4a4_bm64
cargo test --workspace
```
*（Lean 4 導入済み開発者は `./tools/check_all_gates.sh` で Gate 0〜3 を一括実行できます。`lake` 未導入でもトレースバックを出さず Gate 1 をスキップして Gate 0・2・3 を実行します。）*

SSE 呼び出し・品質検証・再現スクリプト：
```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":64,"stream":true}'

./target/release/leansonic canary --weights ./weights/Qwen4-35B-A3B-NVFP4 --long
./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4
```

---

## モデルの準備方法

VRAM 容量別の推奨構成・テキスト専用軽量パック作成（`python3 tools/pack_inkling_text.py`）・ドラフター設定の全手順は **[docs/MODEL_PREPARATION.ja.md](./docs/MODEL_PREPARATION.ja.md)**（[English](./docs/MODEL_PREPARATION.md)）を、スタンドアロン `3.0` / `3.5` / `5.0 bpw` 量子化（`leansonic quantize-flist`）は **[docs/FLIST_QUANTIZATION.ja.md](./docs/FLIST_QUANTIZATION.ja.md)**（[English](./docs/FLIST_QUANTIZATION.md)）を、参照 KLD チェックサムは **[docs/inkling-reference.md](./docs/inkling-reference.md)** を参照してください。

| モデル / ドラフター | 公式 Hugging Face 配布元 | 形式 / 特徴 | 推奨 VRAM |
| :--- | :--- | :--- | :---: |
| **Qwen4-35B-A3B-NVFP4** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ModelOpt NVFP4 MoE ＋ `Preset B`/`A`（`20.09 GiB` VRAM；`16 GB` Bevy Spill ＋ `--engram-ssd`、`32 GB` GPU で `1M` コンテキスト可） | **16 〜 32 GB+** |
| **Qwen4-35B-A3B-Dflash2** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5 層ブロック拡散ドラフター（`--drafter <dir>` ＋ `TAPS`/`CurveK` `--spec auto`、並列 `C=1..32`、`0-ULP`） | +0.8 GB |
| **Qwen4-35B-A3B-FP8（公式）** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | 公式 OCP FP8 E4M3fn MoE + FP8 PLE Engram（`40/40` 常駐、72 GB で最大 `1M` FP16/NVFP4 KV） | 48 〜 96 GB |
| **Qwen4-35B-A3B（BF16 元重み）** | https://huggingface.co/Qwen/Qwen4-35B-A3B | `leansonic quantize-flist` 入力用（`5.0 bpw` / `3.0 bpw`） | 16 GB+（FLIST 後） |
| **Inkling-2-Mini（公式）** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16（`24 → 48` 回ループ層、`tiktoken/`・`mtp.safetensors` 同梱） | 24 〜 32 GB+ |
| **Inkling-2-Mini DFlash 2** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5 層ブロック拡散ドラフター（`LEANSONIC_DFLASH2_DIR` / `--drafter`） | +1.0 GB |
| **Inkling-2-Mini（BF16 元重み）** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | `leansonic quantize-flist` 入力用 → `13 GB` 16 GB ゼロスピル単一パック生成 | 16 GB+（FLIST 後） |
| **Qwen3.8-Flash-Next（公式）** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | `3:1` GDN + QSA + `512` MoE + `51B` Engram（`quantize-flist --bpw 3.5` → `40 GiB` VRAM） | 48 〜 72 GB+ |

---

## 統一 Self-Documented `config.json` ＆ 16 GB チューニング済み設定

全実行時パラメータは [`spec/LeanSonic/ConfigSchema.lean`](./spec/LeanSonic/ConfigSchema.lean) を単一ソースとする **Lean 4 検証済み・外部依存ゼロの Self-Documented `config.json`**（`schema_version: "2.0"`、優先順位 `CLI > config.json > Default`）に統一されています。

```bash
# GPU / モデル別の推奨プリセットを生成 (16gb-qwen4 | 16gb-inkling | 32gb-inkling | 72gb-qwen38)
./target/release/leansonic init-config --preset 16gb-qwen4 --output leansonic.json

# config.json で起動（32/64 GB RAM では `--engram-ssd` 推奨）＆ SHA-256 レシート出力
./target/release/leansonic --config leansonic.json --engram-ssd serve
./target/release/leansonic dump-config --config leansonic.json
```

- **16 GB（RTX 5070 Ti）チューニング済み・簡体字防止済み JSON**: サーバー設定 [`docs/configs/qwen4_16gb_rtx5070ti_server.json`](./docs/configs/qwen4_16gb_rtx5070ti_server.json) ＆ 日本語・簡体字防止プロファイル [`docs/configs/qwen4_16gb_rtx5070ti_jp_no_simplified.json`](./docs/configs/qwen4_16gb_rtx5070ti_jp_no_simplified.json)
- **パラメータリファレンス ＆ 移行ガイド**: [`docs/CONFIG_REFERENCE.md`](./docs/CONFIG_REFERENCE.md) • [`docs/MIGRATION_v2.ja.md`](./docs/MIGRATION_v2.ja.md)（[English](./docs/MIGRATION_v2.md)）

---

## 三層ハイブリッド構成 ＆ 5 段階の機械的マージゲート

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 第1層: Lean 4 形式仕様・不変条件証明・定数コード生成 (`spec/`)               │
│  • 41 モジュール計 2,683 定理（`0 sorry`・独自公理 `0`）                     │
│  • SM120 Carveout・BasinKV・StateTier・O_DIRECT 整列・`0-ULP` 非干渉証明     │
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
│  • W4A4/W8A8 Stream-K・NVFP4 QSA KV・Bevy Runahead・StateTier・Engram SSD    │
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

全リリース履歴（`v0.1.0`〜`v2.24.0`）：**[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.ja.md`](./docs/releases/INDEX.ja.md)**（[English Index](./docs/releases/INDEX.md)）。

| リリース | 日時 (UTC) | ハイライト | レポート |
| :--- | :---: | :--- | :---: |
| **`v2.24.0`** | `2026-12-11` | **`30K+` Cold Prefill ＆ 既定 `0-ULP` `Basalt v0.7.3` 逆転（`#731`, `#757`）＋ `C=32` `5,802 tok/s`（`#730`）＋ 16 GB `FLIST 3.0 bpw` `11,497 tok/s` `5.17×`（`#716`/`#719`）＋ サービング＆`v0.8.0`/`v0.9.0` ゲート同期（`#707`〜`#757`）**: `PRO 5000` `16K NVFP4` 既定 `0-ULP` `27,813` / `auto` `29,899`（コールド `30,242`）、`64K` `28,148`（コールド `28,417`）、`C=32` `5,802`（`pc=0` 比 `+72.3%`）、`2,683` Lean 4 定理（`41` モジュール）、`memcheck 0 errors` | [JA](./docs/releases/v2.24.0_report.ja.md) / [EN](./docs/releases/v2.24.0_report.md) |
| **`v2.23.0`** | `2026-12-10` | **16 GB 公式 `NVFP4` `2.61×〜3.74×`（`#703`）＋長文 Recall `+39〜51%`（`#704`）＋ PTX Lean 4 安全性ゲート（`#698`）＋ `AuthorityKV`（`#697`）＋ Zero-Copy `PromptParkPool`（`#701`）**: 実機 `RTX 5070 Ti 16 GB` 公式 `NVFP4` Solo `155.5〜163.6 tok/s`・`DFlash2` `184.9`（`struct`）/`110.3〜131.1`（`conv`/`prose`・`0` OOM）、`PRO 5000` `16K/64K/128K` Recall `732.2/319.0/250.8 tok/s`（`0-ULP`）、`memcheck 0 errors` | [JA](./docs/releases/v2.23.0_report.ja.md) / [EN](./docs/releases/v2.23.0_report.md) |
| **`v2.22.0`** | `2026-12-10` | **Sparse QSA Verify（`#693`）＋ GDN 持続状態融合（`#694`）＋ DFlash2 BasinKV（`#696`）**: `C=16 4K` Sparse QSA Verify `+8.39%`、`C=1 64K` `+3.09%`、`C=1 32K` ドラフター BasinKV `+4.2%`、`C=32` 並列 `DFlash2` `5,036 tok/s`（`0-ULP`）、`memcheck 0 errors` | [JA](./docs/releases/v2.22.0_report.ja.md) / [EN](./docs/releases/v2.22.0_report.md) |
| **`v2.21.0`** | `2026-12-08` | **`RTX PRO 5000 72 GB` × `cuda_next.py` v0.5.0 2 トラック最適化（`#578`）**: `cvt.rn.f16x2.e2m1x2` NVFP4 QSA TC Prefill（`16K` `22,974 tok/s` `2.77×`・`64K` `21,460` `2.73×`・追加 SMEM `0 B`）、`16×`/`8×` CTA 粗粒化 GDN、`M=64` `0-ULP` Proxy LM Head（`C=32` `4,002 tok/s` `+6.97%`・`5/5` ABBA 全勝）、`CALL.REL.NOINC: 0` | [JA](./docs/releases/v2.21.0_report.ja.md) / [EN](./docs/releases/v2.21.0_report.md) |
| **`v2.20.0`** | `2026-12-08` | **代表 2 構成 `cuda_next.py` v0.3.0 監査（`#576`）**: FLIST L0 過大見積もり修正で実機 16 GB `RTX 5070 Ti` `40/40 VRAM` Zero-Spill（Solo `162.6`/`169.0 tok/s` `7.4×`・`16K` `2,225`・`C=4` `439.5`・`0-ULP`）＋ FLIST MoE PDL（`5/5` ABBA 全勝） | [JA](./docs/releases/v2.20.0_report.ja.md) / [EN](./docs/releases/v2.20.0_report.md) |

---

## コントリビューション・バージョニング・謝辞

- **開発ガイド ＆ AI エージェントスキル**: ローカル 5 段階ゲート検証と `sm_120` 資源則は **[CONTRIBUTING.md](./CONTRIBUTING.md)** を、自律エージェント用ワークスペーススキルは **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** を参照してください。
- **バージョン番号ポリシー（`vX.Y.Z`）**: **メジャー（`X`）**＝Lean 形式仕様・信頼コアの変更または新規 LLM 系統対応、**マイナー（`Y`）**＝AI 自律改善マイルストーン統合、**パッチ（`Z`）**＝個別 PR・環境整備スナップショット。
- **謝辞・クレジット**: `Qwen3.8` のハイブリッド投機デコード・サイドストリーム Engram オーバーラップ・広幅 Prefill は MIT ライセンスの **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** および **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)** の知見に学びクリーンルームで再実装したものです（詳細と Lean 4 証明範囲は **[CREDITS.md](./CREDITS.md)** を参照）。
- **ライセンス**: MIT License — **[LICENSE](./LICENSE)** を参照してください。
