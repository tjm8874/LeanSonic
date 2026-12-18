# LeanSonic

LeanSonic は、NVIDIA Blackwell GPU（`sm_120a` / `sm_121a`）向けに構築された **Lean 4 形式検証済み・外部依存ゼロの純 Rust / CUDA 推論エンジン** です。形式証明と自律最適化パイプラインを組み合わせ、次世代ハイブリッド MoE / Looped LLM（**`Qwen4-35B-A3B`**・**`Inkling-2-Mini`**・**`Qwen3.8-Flash-Next`**）をビット完全一致（`0-ULP`）のまま高速実行します。

**[English](./README.md)** | [日本語ドキュメント](./README.ja.md) | **[最新リリース (`v3.5.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v3.5.0)** | **[`v3.0.0` アーキテクチャ](./docs/V3_ARCHITECTURE.md)** | **[全リリース履歴索引 (`v0.1.0`〜`v3.5.0`)](./docs/releases/INDEX.ja.md)** | **[カーネル＆アーキテクチャ逆引き地図](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## 最新 Blackwell 実測ベンチマーク（`v3.5.0`, `sm_120a`）

`compute-sanitizer --padding 65536`（`0 errors`）・`6,648` 本の Lean 4 定理（`98` モジュール・`0 sorry`・独自公理 `0`・モジュラリティ警告 `0`・Critical Domain 定数/関数/ループ `100.0%`・分岐 `95.4%` Lean ガード / `98.7%` 検証済 / マジック `0`・忠実度変異 `107/107` 撃墜）・**`0-ULP` 貪欲/Top-K 一致**（`Solo == MTP == DFlash2 == C=1..32 pc=6 == DMTP == --engram-ssd == JSON Grammar`）および `RTX PRO 4500 32 GB`（`5/6` 勝）＆ `RTX PRO 5000 72 GB` 直接対決レシート（**`Basalt v0.8.0 bb70ebecd4`** 対比 `21/24` セル勝利 [`v3.5.0` 対決](./docs/benchmarks/rival_basalt_080_qwen4_20261217_v350.md)、`2026-12-17`）＋ 実機 `RTX 5070 Ti 16 GB` レシート（[`2026-12-16` 計測](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md)）で検証済みです。
*用語凡例：* **NVFP4**＝Blackwell 4-bit FP4 重み/KV · **DFlash2**＝5 層ブロック拡散投機ドラフター · **DMTP**＝`Qwen3.8` ブロック拡散ドラフター（追加頭 VRAM `0 B`） · **Engram SSD**＝`O_DIRECT`/`io_uring` NVMe 配置 · **0-ULP**＝単独デコードとのビット完全一致。

### 1. ワークステーション帯（`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell）

![RTX PRO 5000 72GB v3.4.0 ベンチマークインフォグラフィック](./docs/benchmarks/rtx_pro5000_72gb_v340.ja.svg)

| モデル ＆ プロファイル | VRAM 常駐量 | `16K` Prefill | Solo (`B=1`) | 投機 (`C=1`) | 最大並列 (`C=32`, `gen 256`) | 最大コンテキスト |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B NVFP4` ★** | **`20.1 GiB`** | **`29,760.2 tok/s`** (`NVFP4` `auto`, `27,775` `0-ULP`; `64K` `28,089`) | **`306.2 tok/s`** (`94.8%` SOL) | **`1,145.7 tok/s`** (`PRO 5000` `INT8` / **`878.6`** `PRO 4500` `#1108`, `DFlash2`) | **`6,487 tok/s`** (`INT8` `pc=6` E2E **`6,336`** / **`6,278`** `NVFP4`, `0-ULP`) | **`1M`**（`28.6 GiB`）/ `#871` `O(1)` |
| **`Inkling-2-Mini NVFP4`** | **`18.4 GiB`** | **`15,881 tok/s`** | `194.2 tok/s` | `713 tok/s` (`DFlash2`) | — | `512K`（`BasinKV` / `#871` `64K +27.7%`） |
| **`Qwen3.8-Flash-Next` (`3.5 bpw`)** | **`40.0 GiB`** | `8,080 tok/s` | `161.5 tok/s` | `432` (`MTP`) · **`336.0`** (`#845` `DMTP` JSON `+18.3%`) | — | `256K+`（`NVFP4` KV） |

- **公平比較注記（`2026-12-17`・`Qwen4-35B-A3B NVFP4` vs `Basalt v0.8.0 bb70ebecd4`）**:
  - **LeanSonic 優位項目（`RTX PRO 4500 32 GB` `5/6` 勝 ＆ `RTX PRO 5000 72 GB` `21/24` 勝）**: **`RTX PRO 4500` 共有 Q6 適応 `DFlash2`（PR `#1108`, オプトイン `LEANSONIC_Q4_ADAPTIVE_Q6=1`）**（`struct` **`878.6`** vs `826.3` [**`+6.3%`**]、`prose` **`398.4`** vs `340.6` [**`+17.0%`**]、`conv` **`387.4`** [**`+15.2%`** vs def・差 `18.0% → 2.3%`]、Solo `244.3` [**`+14.6%`**]）、**`PRO 5000` Cold Prefill（`auto` 全 4 勝・新記録）**（`16K NVFP4` **`29,760`** [`+6.6%`]、`64K NVFP4` **`28,089`** [`+4.1%`]、`16K INT8` **`28,524`** [`+6.2%`]、`64K INT8` **`27,087`** [`+9.6%`・既定 `25,097` `+1.6%`]）、**`C=16/32` 並列 `DFlash2`（全 8 勝）**（`C=32 INT8` **`6,487` dec / `6,336` E2E** vs `5,266` [**`+20.3%` E2E / `+23.2%` dec**, `pc=0` **`6,519`** `+42.8%`]、`C=32 NVFP4` **`6,278` dec / `6,137` E2E** vs `5,342` [**`+14.9%` E2E**]、`C=16 INT8` **`5,012` dec / `4,847` E2E** [**`+5.4%` E2E**]）、**`C=1` `DFlash2`**（`struct INT8` **`1,145.7`** [`+6.8%`]、`struct NVFP4` **`1,104.3`** [`+5.1%`]、`prose INT8` **`452.9`** [`+4.9%`]）、**`C=1` Solo（全 6 勝）**（`306.2` `NVFP4` / `305.3` `INT8`、**`+10.5%〜+12.2%`**）、**マルチターン `0-ULP` Prefix Cache＆NVMe（`#1045`〜`#1098`、TTFT 最大 `-96.6%` / `29.40×`）**、および **`6,648` 本の Lean 4 定理（`98` モジュール・Critical Domain 定数/関数/ループ `100.0%`・分岐 `95.4%` ガード / `98.7%` 検証済・モジュラリティ警告 `0`）**。
  - **`Basalt v0.8.0` 優位項目**: `PRO 5000` `C=1` `DFlash2` 残り 3 セル（`prose NVFP4` `449.3` vs `398.7`、`conv NVFP4` `481.1` vs `434.1`、`conv INT8` `513.2` vs `422.5`）、`PRO 4500` `conv`（`396.6` vs `387.4`, `-2.3%`）、既定モード `16K/64K NVFP4` Prefill（`27,928` / `26,981` vs `27,775` / `26,185`）、および 16 GB 単発 Prefill（`21,813` eng / `18,809` wall）・Solo（`192〜197`）・`DFlash2`（`801.1` `struct`）。
- **再現手順 ＆ 詳細レシート**: **[1 コマンド再現 (`tools/repro_headline.sh`)](./docs/benchmarks/README.md)** · [**直接対決 vs `Basalt v0.8.0`（`v3.5.0` PRO 4500 ＋ PRO 5000）**](./docs/benchmarks/rival_basalt_080_qwen4_20261217_v350.md) · [**`v3.4.0` 対決**](./docs/benchmarks/rival_basalt_080_qwen4_20261217.md)（[比較図](./docs/benchmarks/rival_basalt_080_qwen4_20261217.ja.svg) · [X 投稿用 PNG](./docs/benchmarks/x_post_pro5000_v340_ja.png)）· [**`v3.3.0` 両機対決レシート**](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md) · [**`v3.2.0` SOL マップ**](./docs/benchmarks/qwen4_sol_map_v320_20261215.md)。

### 2. 実機 16 GB コンシューマー帯（`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v3.3.0`）

実機 `RTX 5070 Ti 16 GB`（デスクトップ VRAM `583 MiB` 占有下・全点 `0-ULP`・`0 OOM`・`memcheck 0 errors`）で用途別の 2 モードを実証済み：**ゼロスピル高速（`FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill — `DFlash2` `struct` が `499.4 tok/s` [`v2.26.0` 比 `+11.0%`]、`C=4` `510.5 tok/s` [`+7.0%`, `127.6/slot`]、`16K` Decode `179.3` [`+8.9%`]、`16K` Prefill `11,499`、Solo `177.5`）** と **最高精度＆超長文脈（公式 `NVFP4` `KLD 0.0015`、`26/40 VRAM` — Solo `190.9 tok/s`、`C=4` `497.9 tok/s`、`16K` Prefill `10,195` `auto` / `10,167` `0-ULP`、`DFlash2` `214.6` `struct`、`#808` VMM CoW `C=4 32K` TTFT `9.56×`、`#870` TC QSA `1.70×〜2.10×`、`#838` 原版 `BF16` Engram SSD KLD `-10.1%` ＋ BasinKV `2M〜20M`）**：

![RTX 5070 Ti 16GB v3.3.0 ベンチマークインフォグラフィック](./docs/benchmarks/rtx5070ti_16gb_v330.ja.svg)

| 主メモリ | Engram RAM 常駐 | Engram NVMe SSD (`--engram-ssd`) | 推奨並列構成（`512K` / `1M`） |
| :---: | :---: | :---: | :--- |
| **32 GB** | OOM / Swap (`33.2 > 32 GB`) | **`18.5 GiB` KV → 最大 `~3.2M tok`** | **`512K × 4 = 2M`**（KV `11.25 GiB`・スワップゼロ） |
| **64 GB** | `30.2 GiB` KV → `~5.4M tok` | **`50.5 GiB` KV → 最大 `~9.0M tok`** | **`1M × 8 = 8M`** / **`512K × 16 = 8M`** |
| **96 GB** | `62.2 GiB` KV → `~11.1M tok` | **`82.5 GiB` KV → 最大 `~14.6M tok`** | **`1M × 10 = 10M`** (RAM) / **`1M × 14`** (SSD) |
| **128 GB** | `94.2 GiB` KV → `~16.8M tok` | **`114.5 GiB` KV → 最大 `~20.3M tok`** | **`1M × 16 = 16M`** (RAM) / **`1M × 20`** (SSD) |

| Real `RTX 5070 Ti` Speed (`FLIST 3.0 bpw`, `40/40 VRAM`) | **`11,499 tok/s`** (`16K` Cold Prefill) | **`499.4 tok/s`** `DFlash2` `struct` (`+11.0%`) | **`510.5 tok/s`** `C=4` (`127.6/slot`) |
| :--- | :---: | :---: | :---: |
| Real `RTX 5070 Ti` Speed (`Official NVFP4`, `v3.3.0`) | **`10,195 tok/s`** (`16K` `auto` / `10,167` `0-ULP`) | **`190.9 tok/s`** Solo (`583 MiB` desktop) | **`497.9 tok/s`** 共有 `C=4` (`0 OOM`) |

*（注：並列コンテキスト上限は公式 `NVFP4` Bevy Spill + BasinKV + `--engram-ssd` 基準。詳細は [`rival_basalt_080_qwen4_20261216.md`](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md) および [`rtx5070ti_16gb_comprehensive_768_20261213.md`](./docs/benchmarks/rtx5070ti_16gb_comprehensive_768_20261213.md) を参照。`FLIST 3.0 bpw` は `40/40 VRAM` Zero-Spill のため主メモリ余裕はさらに大きくなります。）*

---

## なぜ `LeanSonic` なのか？

1. **Blackwell（`sm_120`）の「性能の崖」と潜在バグを Lean 4 で構造排除**: `64 KiB → 100 KiB` の離散 SMEM カーブアウト境界超過による L1 キャッシュ激減（`64 → 28 KiB`）、`union Smem` 生存期間エイリアス、レジスタスピル（`STACK > 0`）、`O_DIRECT` 境界超過、ループ層で増幅する `1-ULP` 誤差を **Lean 4 形式仕様（`spec/`・`6,648` 定理・`0 sorry`・独自公理 `0`）** で事前証明し、Rust / CUDA ヘッダを一方向生成します。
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
│  • 98 モジュール計 6,648 定理（`0 sorry`・独自公理 `0`）                     │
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

全リリース履歴（`v0.1.0`〜`v3.5.0`）：**[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.ja.md`](./docs/releases/INDEX.ja.md)**（[English Index](./docs/releases/INDEX.md)）。

| リリース | 日時 (UTC) | ハイライト | レポート |
| :--- | :---: | :--- | :---: |
| **`v3.5.0`** | `2026-12-17` | **8×128 共有 Q6＆適応ツリー検証（PR `#1108`：`PRO 4500` `conv +15.2%`・`prose +11.2%`・`struct 878.6 +6.3%`、`5/6` 勝）＋ `PRO 5000` 新記録（`16K NVFP4` `29,760`・`64K` `28,089`・`C=32 INT8` `6,487` dec / `6,336` E2E `+20.3%`、`21/24` 勝）＋ マルチターン/NVMe `0-ULP`（`#1045`〜`#1098`、TTFT `-96.6%`）＋ セルフホスト並列 CI（`3×`）＋ Lean 4 `6,648` 定理（`98` モジュール・Critical Domain `95.4%` ガード）**: `27` PR、`0-ULP`、`memcheck 0 errors` | [JA](./docs/releases/v3.5.0_report.ja.md) / [EN](./docs/releases/v3.5.0_report.md) |
| **`v3.4.0`** | `2026-12-17` | **`C=1` `DFlash2` 逆転（PR `#1054`：`1,148.5` INT8 `+7.0%`・`1,136.5` NVFP4 `+8.1%`、`prose` `452.7` `+4.8%`）＋ `C=32` 新記録 `6,558` dec / `6,403` E2E（`+19.9%`、`PRO 5000` `21/24` 勝）＋ Critical Domain SSOT `100.0%`（`79` モジュール / 警告 `0`）＋ JSON `+504%` ＋ `LaunchContract`＆`0-ULP` 再利用（`#1001`〜`#1061`）**: `26` PR、`0-ULP`、`memcheck 0 errors` | [JA](./docs/releases/v3.4.0_report.ja.md) / [EN](./docs/releases/v3.4.0_report.md) |
| **`v3.3.0`** | `2026-12-16` | **Dual-Blackwell `Basalt v0.8.0` 対決（`C=32` `6,341` dec / `6,199` E2E `+17.7%` 全 8 勝逆転、Solo `307.6` `+11.5%`、16 GB `FLIST` `499.4` DF2 `+11.0%` / `C=4` `510.5`）＋ Critical Domain Lean 4 SSOT（`#979`/`#995`/`#999`・`100.0%` 接続）＋ JSON 文法高速化（`#968`〜`#988`、`anyOf` `3.40×`・`AnyJsonObj` `+61.7%`）＋ 4-GPU 監査（`#967`/`#976`/`#978`）**: `14` PR、`68` モジュール、`0-ULP`、`memcheck 0 errors` | [JA](./docs/releases/v3.3.0_report.ja.md) / [EN](./docs/releases/v3.3.0_report.md) |
| **`v3.2.0`** | `2026-12-15` | **`PerfBound.lean` 理論 SOL 打ち切り証明書＆`cuda_next.py` v0.4.0 SSOT ＋ `Qwen4` Solo `306.4 tok/s`（`+2.78%`・`94.75%` SOL）＋ `#964`/`#965` 修正**: `Lean FFI == LowRustIR == sol-map` 3 者完全一致、`q4_bq_gemv_multi4_b1` SM120 崖解消、`56` モジュール、`0-ULP`、`memcheck 0 errors` | [JA](./docs/releases/v3.2.0_report.ja.md) / [EN](./docs/releases/v3.2.0_report.md) |
| **`v3.1.0`** | `2026-12-15` | **`Nsys → cuda-xray → Evidence → Lean 4` 理論駆動最適化（`q4_pf_gdn_wy_scan` `-39.4%` / `PRO 4500` `+2.3%`）＋ Guided JSON `5.22×`（`449.3 tok/s`, `#942`/`#957`/`#958`）＋ PTX MAP 監査（`#951`）**: `55` モジュール、`0-ULP`、`memcheck 0 errors` | [JA](./docs/releases/v3.1.0_report.ja.md) / [EN](./docs/releases/v3.1.0_report.md) |

---

## コントリビューション・バージョニング・謝辞

- **開発ガイド ＆ AI エージェントスキル**: ローカル 5 段階ゲート検証と `sm_120` 資源則は **[CONTRIBUTING.md](./CONTRIBUTING.md)** を、自律エージェント用ワークスペーススキルは **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** を参照してください。
- **バージョン番号ポリシー（`vX.Y.Z`）**: **メジャー（`X`）**＝Lean 形式仕様・信頼コアの変更または新規 LLM 系統対応、**マイナー（`Y`）**＝AI 自律改善マイルストーン統合、**パッチ（`Z`）**＝個別 PR・環境整備スナップショット。
- **謝辞・クレジット**: `Qwen3.8` のハイブリッド投機デコード・サイドストリーム Engram オーバーラップ・広幅 Prefill は MIT ライセンスの **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** および **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)** の知見に学びクリーンルームで再実装したものです（詳細と Lean 4 証明範囲は **[CREDITS.md](./CREDITS.md)** を参照）。
- **ライセンス**: MIT License — **[LICENSE](./LICENSE)** を参照してください。
