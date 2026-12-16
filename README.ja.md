# LeanSonic

LeanSonic は、NVIDIA Blackwell GPU（`sm_120a` / `sm_121a`）向けに構築された **Lean 4 形式検証済み・外部依存ゼロの純 Rust / CUDA 推論エンジン** です。形式証明と自律最適化パイプラインを組み合わせ、次世代ハイブリッド MoE / Looped LLM（**`Qwen4-35B-A3B`**・**`Inkling-2-Mini`**・**`Qwen3.8-Flash-Next`**）をビット完全一致（`0-ULP`）のまま高速実行します。

**[English](./README.md)** | [日本語ドキュメント](./README.ja.md) | **[最新リリース (`v3.2.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v3.2.0)** | **[`v3.0.0` アーキテクチャ](./docs/V3_ARCHITECTURE.md)** | **[全リリース履歴索引 (`v0.1.0`〜`v3.2.0`)](./docs/releases/INDEX.ja.md)** | **[カーネル＆アーキテクチャ逆引き地図](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## 最新 Blackwell 実測ベンチマーク（`v2.26.0`, `sm_120a`）

`compute-sanitizer --padding 65536`（`0 errors`）・`4,876` 本の Lean 4 定理（`0 sorry`・独自公理 `0`・忠実度変異 `50/50` 撃墜）・**`0-ULP` 貪欲/Top-K 一致**（`Solo == MTP == DFlash2 == C=1..32 pc=6 == DMTP == --engram-ssd`）および `RTX PRO 5000 72 GB` ＋ 実機 `RTX 5070 Ti 16 GB` 双方の同一実機直接対決レシート（`Basalt v0.7.3 fc721dec25` 対比 [`v2.26.0` 対決](./docs/benchmarks/rival_basalt_073_qwen4_20261214.md)、`2026-12-14`；`v3.2.0` Solo **`306.4 tok/s`** [`+2.78%`・`94.75%` SOL] は [`qwen4_sol_map_v320_20261215.md`](./docs/benchmarks/qwen4_sol_map_v320_20261215.md)）で検証済みです。
*用語凡例：* **NVFP4**＝Blackwell 4-bit FP4 重み/KV · **DFlash2**＝5 層ブロック拡散投機ドラフター · **DMTP**＝`Qwen3.8` ブロック拡散ドラフター（追加頭 VRAM `0 B`） · **Engram SSD**＝`O_DIRECT`/`io_uring` NVMe 配置 · **0-ULP**＝単独デコードとのビット完全一致。

### 1. ワークステーション帯（`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell）

![RTX PRO 5000 72GB v2.26.0 ベンチマークインフォグラフィック](./docs/benchmarks/rtx_pro5000_72gb_v2260.ja.svg)

| モデル ＆ プロファイル | VRAM 常駐量 | `16K` Prefill | Solo (`B=1`) | 投機 (`C=1`) | 最大並列 (`C=32`, `gen 256`) | 最大コンテキスト |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B NVFP4` ★** | **`20.1 GiB`** | **`27,391 tok/s`** (`NVFP4` `0-ULP`; **`29,752`** / cold `29,937` `auto`) | **`298.7 tok/s`** | **`1,038.8 tok/s`** (`k=7` **`1,040.6`**, `DFlash2`) | **`6,380 tok/s`** (`INT8` `pc=6` / **`6,282`** `NVFP4`, E2E `6,203`, `0-ULP`) | **`1M`**（`28.6 GiB`）/ `#871` `O(1)` |
| **`Inkling-2-Mini NVFP4`** | **`18.4 GiB`** | **`15,881 tok/s`** | `194.2 tok/s` | `713 tok/s` (`DFlash2`) | — | `512K`（`BasinKV` / `#871` `64K +27.7%`） |
| **`Qwen3.8-Flash-Next` (`3.5 bpw`)** | **`40.0 GiB`** | `8,080 tok/s` | `161.5 tok/s` | `432` (`MTP`) · **`336.0`** (`#845` `DMTP` JSON `+18.3%`) | — | `256K+`（`NVFP4` KV） |

- **公平比較注記（`2026-12-14`・`Qwen4-35B-A3B NVFP4` vs `Basalt v0.7.3 fc721dec25`）**:
  - **LeanSonic 優位項目（`RTX PRO 5000 72 GB`）**: **Cold Prefill（`100% 0-ULP`）**（`16K NVFP4` 既定 **`27,391`** [`+3.0%`] / `auto` **`29,752`** [cold `29,937`, **`+11.9%`**]、`64K NVFP4` 既定 **`26,365`** [`+3.8%`] / `auto` **`28,274`** [cold `28,389`, **`+11.4%`**]、`16K INT8` **`29,045`** [`+6.9%`]、`64K INT8` **`27,657`** [`+11.8%`]）、**`C=1` Solo**（`298.3 / 297.6 / 298.2` `INT8`・`298.3 / 297.8 / 298.7` `NVFP4`、**`+13.4%〜15.1%`**）、**`16K` NVFP4 TC QSA（`#870`）**（Solo `269.2` `+4.3%` / `DF2` `686.2` `+3.4%` / `C=4` `611.1` `+5.6%`）、**`C=1` `DFlash2`** `INT8 struct`（**`1,038.8`** / `k=7` **`1,040.6`**, `+4.2%`）＆ `NVFP4 prose`（**`374.0`**, `+3.1%`）、**`C=16/32` 並列 `DFlash2`（`#770` `pc=0` / `pc=6`）**（`C=32` **`6,342` `INT8` / `6,259` `NVFP4`** `pc=0` [**`+77.3%〜85.9%`** vs `Basalt pc=0`]、**`6,380` / `6,282`** `pc=6` dec・E2E `6,203` / `6,108`・Prefill `25.2×`・`Basalt pc=6` と `-0.4%〜-2.0%` 僅差、`0-ULP`）、**有界 KV 統合（`#871`, `128K +17.8%`, `54.1×` 圧縮）**、**Single-Flight＋VMM CoW（`#829`/`#808`, TTFT `13.3×` / KV `-84%`）**、**原版 `BF16` Engram SSD（`#838`, KLD `-10.1%`）＆ `io_uring`（`#834`, `+10.4%`）**、**`Qwen3.8` DMTP（`#845`, 追加頭 VRAM `0 B`）**、および **`4,876` 本の Lean 4 定理（`56` モジュール）**。
  - **`Basalt v0.7.3` 優位項目**: 短文 `C=1` `DFlash2` `conv`（`473.7–490.2` vs `358.0–418.8`）・`prose INT8`（`372.9` vs `362.8`）・`NVFP4 struct`（`1,003.7` vs `987.3`）、`pc=6` `C=16`（`5,455–5,618` vs `4,861–4,951`）、および 16 GB `16K` Prefill（`20,149` eng / `17,088` wall）・16 GB `DFlash2`（`750` `struct`）。
- **再現手順 ＆ 詳細レシート**: **[1 コマンド再現 (`tools/repro_headline.sh`)](./docs/benchmarks/README.md)** · [**直接対決 vs `Basalt v0.7.3`（`PRO 5000`＋`5070 Ti 16 GB`）**](./docs/benchmarks/rival_basalt_073_qwen4_20261214.md)（[比較図](./docs/benchmarks/rival_basalt_073_qwen4_20261214.ja.svg)）· [**`pc=6` `#770`**](./docs/benchmarks/multiseq_prefix_cache_pc6_20261214.md) · [**TC QSA `#870`**](./docs/benchmarks/nvfp4_tc_qsa_decode_870_20261214.md) · [**KV 統合 `#871`**](./docs/benchmarks/bounded_kv_merge_recall_871_20261214.md) · [**`Qwen3.8` DMTP `#845`**](./docs/benchmarks/qwen38_dmtp_845_20261214.md)。

### 2. 実機 16 GB コンシューマー帯（`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v2.26.0`）

実機 `RTX 5070 Ti 16 GB` で用途別の 2 モードを実証済み（全点 `0-ULP`・`0 OOM`・`memcheck 0 errors`）：**最高精度＆超長文脈（公式 `NVFP4` `KLD 0.0015` — Solo が `195.6 tok/s` へ続伸し同一実機 `Basalt v0.7.3` `180〜183` に `+6.9%〜+7.5%` 勝利、`DFlash2` `238.8` `struct` [`+7.4%`] / `200.8` `prose` [`+7.6%`]、`16K` Cold Prefill `12,025` `0-ULP` / `12,262` `auto`、`C=4` `379.8` 個別 / `556.6` 共有、`#808` VMM CoW `C=4 32K` TTFT `9.56×`、`#870` TC QSA `1.70×〜2.10×`、`#838` 原版 `BF16` Engram SSD KLD `-10.1%` ＋ BasinKV `2M〜20M`）** と **ゼロスピル高速（`FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill — `DFlash2` `450.0 tok/s` `struct` / `247.7` `prose` / `220.4` `conv`、`C=4` `477.2 tok/s`、Solo `179.5`、`16K` Cold Prefill `11,770 tok/s`）**：

![RTX 5070 Ti 16GB v2.26.0 ベンチマークインフォグラフィック](./docs/benchmarks/rtx5070ti_16gb_v2260.ja.svg)

| 主メモリ | Engram RAM 常駐 | Engram NVMe SSD (`--engram-ssd`) | 推奨並列構成（`512K` / `1M`） |
| :---: | :---: | :---: | :--- |
| **32 GB** | OOM / Swap (`33.2 > 32 GB`) | **`18.5 GiB` KV → 最大 `~3.2M tok`** | **`512K × 4 = 2M`**（KV `11.25 GiB`・スワップゼロ） |
| **64 GB** | `30.2 GiB` KV → `~5.4M tok` | **`50.5 GiB` KV → 最大 `~9.0M tok`** | **`1M × 8 = 8M`** / **`512K × 16 = 8M`** |
| **96 GB** | `62.2 GiB` KV → `~11.1M tok` | **`82.5 GiB` KV → 最大 `~14.6M tok`** | **`1M × 10 = 10M`** (RAM) / **`1M × 14`** (SSD) |
| **128 GB** | `94.2 GiB` KV → `~16.8M tok` | **`114.5 GiB` KV → 最大 `~20.3M tok`** | **`1M × 16 = 16M`** (RAM) / **`1M × 20`** (SSD) |

| Real `RTX 5070 Ti` Speed (`FLIST 3.0 bpw`, `40/40 VRAM`) | **`11,770 tok/s`** (`16K` Cold Prefill) | **`450.0 tok/s`** `DFlash2` `struct` (Zero-Spill) | **`477.2 tok/s`** `C=4` (`119.3/slot`) |
| :--- | :---: | :---: | :---: |
| Real `RTX 5070 Ti` Speed (`Official NVFP4`, `v2.26.0`) | **`12,262 tok/s`** (`16K` `auto` / `12,025` `0-ULP`) | **`195.6 tok/s`** Solo (`Basalt` 比 `+7.5%`) | **`556.6`** 共有 / **`379.8`** 個別 `C=4` (`0 OOM`) |

*（注：並列コンテキスト上限は公式 `NVFP4` Bevy Spill + BasinKV + `--engram-ssd` 基準。詳細は [`rival_basalt_073_qwen4_20261214.md`](./docs/benchmarks/rival_basalt_073_qwen4_20261214.md) および [`rtx5070ti_16gb_comprehensive_768_20261213.md`](./docs/benchmarks/rtx5070ti_16gb_comprehensive_768_20261213.md) を参照。`FLIST 3.0 bpw` は `40/40 VRAM` Zero-Spill のため主メモリ余裕はさらに大きくなります。）*

---

## なぜ `LeanSonic` なのか？

1. **Blackwell（`sm_120`）の「性能の崖」と潜在バグを Lean 4 で構造排除**: `64 KiB → 100 KiB` の離散 SMEM カーブアウト境界超過による L1 キャッシュ激減（`64 → 28 KiB`）、`union Smem` 生存期間エイリアス、レジスタスピル（`STACK > 0`）、`O_DIRECT` 境界超過、ループ層で増幅する `1-ULP` 誤差を **Lean 4 形式仕様（`spec/`・`4,876` 定理・`0 sorry`・独自公理 `0`）** で事前証明し、Rust / CUDA ヘッダを一方向生成します。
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
│  • 56 モジュール計 4,876 定理（`0 sorry`・独自公理 `0`）                     │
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

全リリース履歴（`v0.1.0`〜`v2.26.1`）：**[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.ja.md`](./docs/releases/INDEX.ja.md)**（[English Index](./docs/releases/INDEX.md)）。

| リリース | 日時 (UTC) | ハイライト | レポート |
| :--- | :---: | :--- | :---: |
| **`v2.26.1`** | `2026-12-14` | **スロット別マスク隔離（`#897`, 非マスク追加 VRAM `0 B`・`0-ULP`）＋ Solo `DFlash 2` `--engram-ssd` 非同期 PLE プリフェッチ（`#898`, `208.44 → 323.22 tok/s` `+55.07%`・取得 `17.44×`）＋ VMM C ABI / RNG / 低温比較 SSOT（`#899`/`#900`/`#907`/`#908`）＋ DMTP `-700 MiB`（`#901`）＆ EMA 改善（`+6.58%`, `#902`）＋ レッドチーム＆ドリフト監査解消（`#774`, `#875`〜`#906`）**: `10` PR、`47` Lean 4 モジュール（`+291` 定理、変異 `50/50` 撃墜）、`memcheck 0 errors` | [JA](./docs/releases/v2.26.1_report.ja.md) / [EN](./docs/releases/v2.26.1_report.md) |
| **`v2.26.0`** | `2026-12-14` | **ゼロコピー `pc=6`（`C=32` `6,380` dec / `6,203` E2E・PF `25.2×`, `#770`）＋ NVFP4 TC QSA（`1.68×〜2.10×`, `#870`）＋ Cosine KV 統合（`128K +17.8%` / `64K +27.7%`, `#871`）＋ `Qwen3.8` DMTP（`336.0`・追加頭 VRAM `0 B`, `#845`）＋ 原版 `BF16` Engram SSD（`-10.1%` KLD, `#838`）＆ `io_uring`（`+10.4%`, `#834`）＋ Single-Flight/VMM CoW（TTFT `13.3×` / KV `-84%`, `#829`/`#808`）**: `27` PR、実機 `RTX 5070 Ti` Solo `195.6`（Basalt 比 `+7.5%`）、Lean 4 `47` モジュール（変異 `50/50` 撃墜）、`memcheck 0 errors` | [JA](./docs/releases/v2.26.0_report.ja.md) / [EN](./docs/releases/v2.26.0_report.md) |
| **`v2.25.0`** | `2026-12-13` | **`PRO 5000` Solo `298.8`（`+15.4%`）＆ `DFlash2` 逆転（`#765`/`#767`）＋ `C=32` `5,834`（`+73.2%`）＋ 実機 16 GB 全面高速化（`#768`：公式 `NVFP4` `2.80×` Prefill `12,262` ＆ Solo `192.5` Basalt 比 `+5.8%`、Zero-Spill FLIST `DFlash2` `450.0` / `C=4` `477.2`）＋ `0-ULP` Top-K（`#816`）＆ 短文フォールド（TTFT `-78%`, `#801`）**: `30` PRs（`#741`〜`#816`）・Certunda/BitVec/PTX バリア監査・`memcheck 0 errors` | [JA](./docs/releases/v2.25.0_report.ja.md) / [EN](./docs/releases/v2.25.0_report.md) |
| **`v2.24.0`** | `2026-12-11` | **`30K+` Cold Prefill ＆ 既定 `0-ULP` `Basalt v0.7.3` 逆転（`#731`, `#757`）＋ `C=32` `5,802 tok/s`（`#730`）＋ 16 GB `FLIST 3.0 bpw` `11,497 tok/s` `5.17×`（`#716`/`#719`）**: `PRO 5000` `16K NVFP4` 既定 `0-ULP` `27,813` / `auto` `29,899`（コールド `30,242`）、`64K` `28,148`、`C=32` `5,802`、`v0.8.0`/`v0.9.0` ゲート同期、`memcheck 0 errors` | [JA](./docs/releases/v2.24.0_report.ja.md) / [EN](./docs/releases/v2.24.0_report.md) |
| **`v2.23.0`** | `2026-12-10` | **16 GB 公式 `NVFP4` `2.61×〜3.74×`（`#703`）＋長文 Recall `+39〜51%`（`#704`）＋ PTX Lean 4 安全性ゲート（`#698`）＋ `AuthorityKV`（`#697`）＋ Zero-Copy `PromptParkPool`（`#701`）**: 実機 `RTX 5070 Ti 16 GB` 公式 `NVFP4` Solo `155.5〜163.6 tok/s`・`DFlash2` `184.9`（`struct`）/`110.3〜131.1`（`conv`/`prose`・`0` OOM）、`PRO 5000` `16K/64K/128K` Recall `732.2/319.0/250.8 tok/s`（`0-ULP`）、`memcheck 0 errors` | [JA](./docs/releases/v2.23.0_report.ja.md) / [EN](./docs/releases/v2.23.0_report.md) |

---

## コントリビューション・バージョニング・謝辞

- **開発ガイド ＆ AI エージェントスキル**: ローカル 5 段階ゲート検証と `sm_120` 資源則は **[CONTRIBUTING.md](./CONTRIBUTING.md)** を、自律エージェント用ワークスペーススキルは **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** を参照してください。
- **バージョン番号ポリシー（`vX.Y.Z`）**: **メジャー（`X`）**＝Lean 形式仕様・信頼コアの変更または新規 LLM 系統対応、**マイナー（`Y`）**＝AI 自律改善マイルストーン統合、**パッチ（`Z`）**＝個別 PR・環境整備スナップショット。
- **謝辞・クレジット**: `Qwen3.8` のハイブリッド投機デコード・サイドストリーム Engram オーバーラップ・広幅 Prefill は MIT ライセンスの **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** および **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)** の知見に学びクリーンルームで再実装したものです（詳細と Lean 4 証明範囲は **[CREDITS.md](./CREDITS.md)** を参照）。
- **ライセンス**: MIT License — **[LICENSE](./LICENSE)** を参照してください。
