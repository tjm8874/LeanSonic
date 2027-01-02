# LeanSonic

LeanSonic は、NVIDIA Blackwell GPU（`sm_120a` / `sm_121a`）向けに構築された **Lean 4 形式検証済み・外部依存ゼロの純 Rust / CUDA 推論エンジン** です。形式証明と自律最適化パイプラインを組み合わせ、次世代 6 モデル（**`Mistral-5-Nano`**・**`Qwen4-35B-A3B`**・**`Muse-Glimmer-1.5-30B`**・**`Inkling-2-Mini`**・**`Qwen3.8-Flash-Next`**・**`Dory2.0-4B`**）をビット完全一致（`0-ULP`）のまま高速実行します。

**[English](./README.md)** | [日本語ドキュメント](./README.ja.md) | **[最新リリース (`v3.16.2`)](https://github.com/tjm8874/LeanSonic/releases/tag/v3.16.2)** | **[`v3.14` アーキテクチャ](./docs/V3_ARCHITECTURE.md)** | **[全リリース履歴索引 (`v0.1.0`〜`v3.16.2`)](./docs/releases/INDEX.ja.md)** | **[カーネル＆アーキテクチャ逆引き地図](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## 最新 Blackwell 実測ベンチマーク（`v3.14.1`, `sm_120a`）

`v3.16.2`（**`13,883` 本の Lean 4 定理 / `256` モジュール**；**`Agnes-3.1-Flash-NVFP4`** コンテンツアドレス方式 `0-ULP` 複製レイヤー VRAM 重み重複排除［`PRO 5000` `-3.99 GiB` ＆ `PRO 4500` `FP8` Prefill 自動解放］の詳細は [`v3.16.2` リリースレポート](./docs/releases/v3.16.2_report.ja.md)、[`Qwen4-35B` vs `Agnes-3.1-Flash` コーディング/エージェント＆2 機種速度比較](./docs/benchmarks/qwen4_vs_agnes31_coding_agent_20270102.md)・`Muse-Glimmer` Solo `76.4`＆16 GB `FITQ 2.0` `96.0` / `C=2` `540.9`・`Qwen4` 16 GB `C=16` `651.9–876.4`・`3.03×` 並列コールド BPE の詳細は [`v3.16.1`](./docs/releases/v3.16.1_report.ja.md) を参照）まで検証済み：`compute-sanitizer --padding 65536`（`0 errors`・`0 sorry`・独自公理 `0`・モジュラリティ警告 `11`・Critical Domain 全 4 軸 `100.0%` 検証済 / マジック `0`・忠実度変異 `135/135` 撃墜）、全モデル × 4 実機 Blackwell GPU で **`100% 0-ULP` 一致** を確認済み（[`v3.14.1` 6 モデル × 3 GPU レシート](./docs/benchmarks/v3141_6model_3gpu_benchmark_20261229.md) · [1 コマンド再現](./docs/benchmarks/README.md)）。
*用語凡例：* **NVFP4**＝Blackwell 4-bit FP4 重み/KV · **DFlash2**＝5 層ブロック拡散ドラフター · **MTP/DMTP**＝内蔵/拡散マルチトークンドラフター · **Engram SSD**＝`O_DIRECT`/`io_uring` NVMe 配置 · **0-ULP**＝単独デコードとのビット完全一致。

### 1. ワークステーション帯（`RTX PRO 5000 72 GB` ＆ `RTX PRO 4500 32 GB`）

![ワークステーション帯 v3.14.1 全 6 モデル ベンチマークインフォグラフィック](./docs/benchmarks/workstation_tier_v3141.ja.svg)

*下表は **`RTX PRO 5000 72 GB`** の `v3.14.1` 実測代表値（`tok/s`）です。`RTX PRO 4500 32 GB`・`C=16〜32` 並列・ライバル比較の詳細は直下の折りたたみから展開できます。*

| モデル | VRAM | 16K Prefill | Solo (B=1) | 投機 (C=1) | 最大文脈 |
| :--- | :---: | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B NVFP4** ★ | 20.1 GiB | **30,462** | **311.8** | **1,140.7** *(DF2)* | 1M |
| **Mistral-5-Nano (95B)** ★ | 48.5 GiB | **12,924** | — *(MTP)* | **266.0** *(ピーク 378.2)* | 64K |
| **Muse-Glimmer-1.5 30B** ★ | 16.4 GiB | **10,319** | — *(DF2)* | **329.1** *(JSON 439)* | 128K / 2.1M |
| **Inkling-2-Mini NVFP4** | 17.8 GiB | **15,448** | **220.8** | **314.8** *(ピーク 713)* | 512K |
| **Qwen3.8-Flash-Next 3.5b** | 40.0 GiB | **7,728** | **170.8** | **268.9** *(DMTP 336)* | 256K+ |
| **Dory2.0-4B-Q8 (K=1..4)** ★ | 4.0 GiB | **6,669** | **260.5** *(K=1)* | **182.0** *(K=4 Loop)* | 32K |

<details>
<summary><b>詳細を展開：RTX PRO 4500 (32 GB)・C=16/32 並列・公平ライバル比較注記</b></summary>

#### `RTX PRO 4500 32 GB` ＆ 高並列スループット（`v3.14.1` 実測 ＋ 並列レシート）

| モデル | 32 GB VRAM | 16K Prefill (32 GB) | Solo / 投機 (32 GB) | 最大並列 (`PRO 5000` / `PRO 4500`) |
| :--- | :---: | ---: | ---: | :--- |
| **Qwen4-35B-A3B NVFP4** | 20.1 GiB | **21,215** | **246.4** / **888.6** *(DF2)* | `C=32` INT8 **6,485.8** dec (**6,316.8** E2E) · NVFP4 **6,224.1** |
| **Mistral-5-Nano (95B)** | 27.8 GiB *(291/512)* | **9,157** *(64K 8,500)* | — / **210.1** *(ピーク 299.6)* | Basalt `#run-490` 比 `+20.9%`（`6/6` 全勝） |
| **Muse-Glimmer-1.5 30B** | 16.4 GiB | **7,665** *(128K 4,137)* | — / **439.0** *(3社 239.6)* | `C=16` **1,488.9** (**1,310** E2E) / **1,132.7** (**997.5** E2E) |
| **Inkling-2-Mini NVFP4** | 17.8 GiB | **11,185** | **173.0** / **249.2** *(DF2)* | 異 GPU 間 `tokens_sha256` `0-ULP` 完全一致 |
| **Dory2.0-4B-Q8 (K=1..4)** | 4.0 GiB | **4,744** *(FP8 6,493)* | **188.2** *(K=1)* / **131.5** *(Loop)* | `K=4` Solo **114.3** / **83.2** · `4.8K` Hit **4.06 ms** (`349×`) |

- **`v3.7.0` `Muse-Glimmer-1.5-30B-NVFP4` 3 社直接対決（`2026-12-19`・vs 公式 `v0.1.0rc6` & `Basalt v0.10.0`）**: 両機で **`17/17` 全勝**（`PRO 5000` `9/9`: `C=1` `329.1 tok/s` / `42.5 ms`、`16K/64K/128K` `9,743/7,571/5,665`、`C=1 128K` `229.5`、`C=4` `536.4`、`C=16` `1,488.9` dec / `1,310.0` E2E；`PRO 4500 32 GB` `8/8`: `C=1` `239.6` / `58.0 ms`、`C=16` `1,132.7` dec / `997.5` E2E / `26.2 GiB`）。*（公式は長文 SSE 先頭配信を推論バースト後に遅延させるため見かけ Decode が高くなるが、実測 Wall 時間は全条件で LeanSonic が最速。）*
- **`v3.6.0` `Qwen4-35B-A3B NVFP4` 対決（`2026-12-18`・vs `Basalt v0.8.0 bb70ebecd4`）**: `PRO 5000 NVFP4` **`8/8`** 全勝（`struct` `1,139.4` [`+8.3%`]・Solo `310.1` [`+12.4%`]・`16K/64K` `auto` `29,802/28,130`）、`INT8` **`7/8`**（`prose` `492.1`・`C=32` `6,495` dec / `6,342` E2E）、`PRO 4500` **`5/6`**（`struct` `882.3`・`prose` `400.3`・Solo `244.7`）。`Basalt` 優位項目は `INT8 conv`（`511.9` vs `488.3` / `396.8` vs `389.8`）、既定 `0-ULP` `16K/64K NVFP4`（`27,766` vs `27,720`）、および `16 GB` `Official NVFP4`。
- **詳細レシート**: [`v3.14.1` 6 モデル × 3 GPU](./docs/benchmarks/v3141_6model_3gpu_benchmark_20261229.md) · [`v3.8.0` `Mistral-5-Nano`](./docs/releases/v3.8.0_report.ja.md)（[レシート](./docs/benchmarks/nemochonk_pro4500_basalt490_20261220.md)）· [`v3.7.0` Muse-Glimmer](./docs/releases/v3.7.0_report.ja.md)（[`PRO 5000`](./docs/benchmarks/muse_glimmer_3way_v370_pro5000.json) / [`PRO 4500`](./docs/benchmarks/muse_glimmer_3way_v370_pro4500.json)）· [`v3.6.0` `Qwen4`](./docs/benchmarks/rival_basalt_080_qwen4_20261218.md) · [`v3.5.0`](./docs/benchmarks/rival_basalt_080_qwen4_20261217_v350.md) · [`v3.4.0`](./docs/benchmarks/rival_basalt_080_qwen4_20261217.md)。

</details>

### 2. 実機 16 GB コンシューマー帯（`RTX 5070 Ti 16 GB`）

![RTX 5070 Ti 16GB v3.14.1 5 モデル ベンチマークインフォグラフィック](./docs/benchmarks/consumer_16gb_v3141.ja.svg)

単一の実機 **`RTX 5070 Ti 16 GB`** 上で 5 モデルが `0 OOM`・`memcheck 0 errors`・**`100% 0-ULP`**（72 GB 機とビット完全一致）で稼働します：

| モデル (`RTX 5070 Ti 16 GB`) | VRAM / 常駐率 | 16K Prefill | Decode (`tok/s`) | 方式 / 特徴 |
| :--- | :---: | ---: | :--- | :--- |
| **Qwen4 公式 NVFP4** ★ | 13.6 GiB *(27/40)* | **10,481** | **317.5** DF2 · **197.3** Solo | Bevy＋`--engram-ssd` (2M〜20M 文脈) |
| **Qwen4 FLIST 3.0 bpw**\* | 14.7 GiB *(40/40)* | **11,499** | **499.4** DF2 · **510.5** C=4 | Zero-Spill（`v3.3` レシート） |
| **Mistral-5-Nano (95B)** ★ | 13.2 GiB *(124/512)* | **6,446** | **129.8** 会話 · **124.1** JSON | Elastic VMM＋Dual-Bus＋AVX2 |
| **Dory2.0-4B-Q8 (K=1..4)** ★ | 4.0 GiB *(52/52)* | **3,907** | **193.2** K=1 · **135.2** Loop | 完全常駐 · `348×` Prefix Hit |
| **Muse-Glimmer-1.5 30B** | 13.8 GiB *(43/52)* | **3,674** | **51.5** JSON · **31.1** Code | [16 GB レシピ](./docs/MUSE_GLIMMER_16GB_RECIPE.ja.md)＋BasinKV |
| **Inkling-2-Mini 公式** | 15.5 GiB *(22/24)* | **7,419** | **139.1** Solo | `PRO 5000` 72 GB と `0-ULP` 一致 |

<details>
<summary><b>詳細を展開：主メモリ別 並列コンテキスト上限（32〜128 GB・最大 20M）＆ 16 GB レシート</b></summary>

| 主メモリ | Engram RAM 常駐 | Engram NVMe SSD (`--engram-ssd`) | 推奨並列構成 |
| :---: | :---: | :---: | :--- |
| **32 GB** | OOM / Swap | **18.5 GiB** KV → **最大 ~3.2M tok** | **512K × 4 = 2M**（スワップゼロ） |
| **64 GB** | ~5.4M tok | **50.5 GiB** KV → **最大 ~9.0M tok** | **1M × 8** / **512K × 16 = 8M** |
| **96 GB** | ~11.1M tok | **82.5 GiB** KV → **最大 ~14.6M tok** | **1M × 10** (RAM) / **1M × 14** (SSD) |
| **128 GB** | ~16.8M tok | **114.5 GiB** KV → **最大 ~20.3M tok** | **1M × 16** (RAM) / **1M × 20** (SSD) |

*注記：* 並列コンテキスト上限は公式 `NVFP4` Bevy Spill + `BasinKV` + `--engram-ssd` 基準（オプトイン `#1628` BasinKV NVMe コールド階層併用で Host RAM をさらに `-96.1%` 削減可能）。詳細レシート：[`v3.14.1` 3 GPU 一括実測](./docs/benchmarks/v3141_6model_3gpu_benchmark_20261229.md) · [`rival_basalt_080_qwen4_20261216.md`](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md) · [`rtx5070ti_16gb_comprehensive_768_20261213.md`](./docs/benchmarks/rtx5070ti_16gb_comprehensive_768_20261213.md) · [`nc_1313`](./docs/benchmarks/nc_1313_16gb_tuning_loop_20261221.md) / [`nc_1319`](./docs/benchmarks/nc_1319_dual_bus_resident_first_20261221.md)（`v3.8.2` `N=3` JSON ABBA `146.8 tok/s`）· [Muse-Glimmer 16 GB レシピ](./docs/MUSE_GLIMMER_16GB_RECIPE.ja.md)。

</details>

---

## なぜ `LeanSonic` なのか？

1. **Blackwell（`sm_120`）の「性能の崖」と潜在バグを Lean 4 で構造排除**: `64 KiB → 100 KiB` の離散 SMEM カーブアウト境界超過による L1 キャッシュ激減（`64 → 28 KiB`）、`union Smem` 生存期間エイリアス、レジスタスピル（`STACK > 0`）、`O_DIRECT` 境界超過、ループ層で増幅する `1-ULP` 誤差を **Lean 4 形式仕様（`spec/`・`13,883` 定理・`0 sorry`・独自公理 `0`）** で事前証明し、Rust / CUDA ヘッダを一方向生成します。
2. **人間レビュー不要の自律改善ループ（Immutable Trust Core）**: 凍結信頼コア（`Gate 0`: `Axioms.lean`・`ci/`・`.github/`・`CODEOWNERS`）を物理分離し、AI エージェントによるテスト改ざん（Reward Hacking）やモデル間干渉（`ChangeImpactAndNonInterference.lean`）を機械的にブロックしたまま **`Issue → PR → 5 段階ゲート → マージ → Release`** を自律運用します。
3. **サードパーティ依存ゼロの純 Rust 構成**: `leansonic-fitq2`・`leansonic-core`・`leansonic-tuner`・`leansonic-cli` はすべて Rust 標準ライブラリのみで実装されており、高速ビルドとゼロオーバーヘッド NVTX v3 計装（`--features nvtx`）を備えます。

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

| モデル / ドラフター | Hugging Face 配布元 | 形式 / 特徴 | 推奨 VRAM |
| :--- | :--- | :--- | :---: |
| **Mistral-5-Nano (95B-A7B)** | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `MXFP4→NVFP4`・512 MoE・内蔵 MTP・Elastic VMM | 16〜72 GB |
| **Qwen4-35B-A3B-NVFP4** | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | ModelOpt NVFP4 MoE・Bevy Spill・1M 文脈 (`--kv nvfp4`) | 16〜32 GB+ |
| **Agnes-3.1-Flash-NVFP4** | [IteraCompute/Agnes-3.1-Flash-NVFP4](https://huggingface.co/IteraCompute/Agnes-3.1-Flash-NVFP4) | `48L` `compressed-tensors` `W4A16` NVFP4・RAM `19.1 GiB` Engram・同梱 `1L MTP` | 32〜72 GB+ |
| **Qwen4-35B-A3B-Dflash2** | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 5 層ブロック拡散ドラフター（`C=1..32`・`0-ULP`） | +0.8 GB |
| **Qwen4-35B-A3B-FP8 / BF16** | [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 公式 FP8 MoE（48 GB+）または FLIST 3–5 bpw 元重み | 16〜96 GB |
| **Muse-Glimmer-1.5-30B** | [本体](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | 52 層 SWA+NoPE NVFP4・`C=1..16`・[16 GB レシピ](./docs/MUSE_GLIMMER_16GB_RECIPE.ja.md) | 16〜32 GB+ |
| **Inkling-2-Mini** | [公式](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash-2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) · [BF16](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated) | 24→48 ループ NVFP4/MXFP8（FLIST `13 GB` Zero-Spill） | 16〜32 GB+ |
| **Qwen3.8-Flash-Next** | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 3:1 GDN+QSA・512 MoE・51B Engram（`3.5 bpw` → `40 GiB`） | 48〜72 GB+ |
| **Dory2.0-4B (`Q8_K_XL`)** | [nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B) | 弾性ループ `K=1..4`＋追加 `0 B` `loop_draft`（`4.0 GiB`） | 8〜16 GB+ |

---

## 統一 Self-Documented `config.json` ＆ 16 GB チューニング済み設定

全実行時パラメータは [`spec/LeanSonic/ConfigSchema.lean`](./spec/LeanSonic/ConfigSchema.lean) を単一ソースとする **Lean 4 検証済み・外部依存ゼロの Self-Documented `config.json`**（`schema_version: "2.0"`、優先順位 `CLI > config.json > Default`）に統一されています。

```bash
# GPU / モデル別の推奨プリセットを生成 (16gb-qwen4 | 16gb-inkling | 16gb-dory2 | 32gb-inkling | 32gb-muse-glimmer | 32gb-mistral5 | 72gb-qwen38 | 72gb-mistral5)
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
│  • 256 モジュール計 13,883 定理（`0 sorry`・独自公理 `0`）                   │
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
│  • 物理分離 6 モデル (`inkling2`/`qwen38`/`qwen4`/`muse_glimmer`/`nemochonk`/`dory2`) │
│  • W4A4/W8A8 Stream-K・NVFP4 QSA KV・Bevy Runahead・StateTier・Engram SSD    │
└──────────────────────────────────────────────────────────────────────────────┘
```

| ゲート | 検査領域 | 検証スクリプト / コマンド | 機械的に強制される合格条件 |
| :--- | :--- | :--- | :--- |
| **Gate 0** | 凍結信頼コア | `ci/check_immutable_core.py` | `Axioms.lean`・`ci/`・`.github/`・`CODEOWNERS`・ゴールデンへの自動変更をブロック。 |
| **Gate 1** | 形式証明・SSOT | `lake build` + `ci/check_lean_axioms.py` | `sorry`・独自 `axiom` ゼロ、全 Lean 生成 SSOT ファイルの差分ゼロを強制。 |
| **Gate 2** | SASS ＆ Hygiene | `ci/audit_sass.py` + `tools/check_hygiene.py` | `sm_120a`/`sm_121a` `STACK: 0`・`clippy -D warnings`・膨張＆リンク切れゼロ。 |
| **Gate 3** | 数値厳密一致 | `leansonic verify-parity` + `memcheck` | `0-ULP` 一致（`Solo == MTP == DFlash2`, `C=1 == C=64`）＋ `compute-sanitizer` `0 errors`。 |
| **Gate 4** | 実機統計非退行 | `ci/abba_stat_gate.py` | 隔離された Blackwell 実機での交互反復（`ABBA × N`）95% 信頼区間判定。 |
| **Gate 5** | 自動配信 | `.github/workflows/autonomous_loop.yml` | 直列 Merge Queue 通過後の自動マージ ＆ Linux `x86_64` GitHub Release 自動発行。 |

---

## 最新リリース（直近 5 件）

全リリース履歴（`v0.1.0`〜`v3.16.2`）：**[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.ja.md`](./docs/releases/INDEX.ja.md)**（[English Index](./docs/releases/INDEX.md)）。

| リリース | 日時 (UTC) | ハイライト | レポート |
| :--- | :---: | :--- | :---: |
| **`v3.16.2`** | `2027-01-02` | **`Agnes-3.1-Flash-NVFP4` コンテンツアドレス方式 `0-ULP` 複製レイヤー VRAM 重み重複排除（`#1773`）**: ゼロコピー `Arc` 共有（`40/48` 固有層・`-8` 複製層・`48` GDN/QSA 状態分離）；`PRO 5000` VRAM `26.21 → 22.22 GiB`（`-3.99 GiB`）・Solo `265.1`（`+1.07%` `6/6` L2 再利用）・`C=16` `+0.22%`（`100% 0-ULP`）；`PRO 4500 32 GB` `FP8` Prefill 自動解放（ネット `24.16 → 22.17 GiB` / `PF_W8=0` 時 `20.51`・`16K +2.68%/+2.21%`・短文 PF `-13.61%`・`C=16` E2E `711.9` `+5.09%`・`PRO 5000` とビット一致）— **`13,868` 証明済** | [JA](./docs/releases/v3.16.2_report.ja.md) / [EN](./docs/releases/v3.16.2_report.md) |
| **`v3.16.1`** | `2027-01-02` | **`Agnes-3.1-Flash-NVFP4` ネイティブ対応（`48L`＋`19.07 GiB` RAM Engram＋同梱 `1L NVFP4 MTP`）＆ `Qwen4-35B` vs `Agnes-3.1-Flash` コーディング/エージェント＋2 機種速度比較**（`effort=off` `Agnes 16/24` vs `Qwen4 15/24`・Coding `8/12` vs `7/12`、`effort=medium` `Qwen4 7/12` vs `Agnes 3/12`；`PRO 4500` MTP Prose `339.9` vs `345.0`・`C=16` `1,123.4` vs `1,125.1`、`PRO 5000` `16K` `23,264` vs `26,546`・MTP `596.3` vs `701.7`）、`Muse-Glimmer` Solo `76.4`（`+10.09%`, Basalt `75.1` 逆転）、`Qwen4` 16 GB `C=16` `651.9–876.4`（`2.97×–4.00×`）、`3.03×` 並列 BPE ＆ 共通 Rust PROD `93.43%` — **`13,854` 証明済** | [JA](./docs/releases/v3.16.1_report.ja.md) / [EN](./docs/releases/v3.16.1_report.md) |
| **`v3.16.0`** | `2027-01-01` | **独立 `FITQ 2.0` (`3.24 bpw`) ＆ `Muse-Glimmer` 16 GB `52/52` 全層常駐＋`MT32`（`5060 Ti` `67.4` `5.81×` / `C=2` `344.6`、`5070 Ti` `96.0` `3.36×` / `C=2` `540.9`）**、マルチスロット Suffix-Skip＆`0-ULP` `C=2` 32 行ツリー（`+20.71%`）、`Qwen3.8` 広幅 `B<=32`（`551.1`）＆`C=16`（`353.5` `+103.4%`）、`Inkling-2` `C=16`（`818.9`）＆ 16 GB（`147.9`）、`Dory2` `C=16`（`862.6` / 16 GB JSON `742.8`）、`Mistral-5` `C=16` DSA（`865.2`）＆ 16 GB（`196.8` / `334.2`）、PTX `volatile+"memory"`＆CUDA 定数 `100.0%` — **`13,735` 証明済** | [JA](./docs/releases/v3.16.0_report.ja.md) / [EN](./docs/releases/v3.16.0_report.md) |
| **`v3.15.0`** | `2026-12-31` | **`Mistral-5`＆`Dory2` `C=2..16` 高並列化（`750.1` / `742.1 tok/s`）**、`Mistral-5` `Fp8Head`（`-5.1 GiB`・Solo `244.2`）＆`B<=32`（`655.0`）、`Qwen4` 16 GB 2 階層プール（`18,603` PF / `763.8` DF2）、`Muse-Glimmer` 16 GB `52/52`（`5.16×`）＆`B=32`/4周期（`1,172.6`）、対称 3 変種 CJK `ScriptGuard`（`#1685`）、CUDA FFI 形式契約＆共通 `blocks/`（`89.66%` PROD）— **`13,535` 証明済** | [JA](./docs/releases/v3.15.0_report.ja.md) / [EN](./docs/releases/v3.15.0_report.md) |
| **`v3.14.1`** | `2026-12-29` | **全 6 モデル × 3 GPU 実機再計測＆SVG 刷新**、`Qwen3.8` Sampled MTP（`#1627`/`#1637`/`#1646`：AVX2 `7.15×`・Radix Sort `-34.6%`・`sum_all` `-2.3%`）、`Qwen4` JSON `ObjectFields` 共有（`#1630`：`+368.8%`）、`BasinKV` NVMe 階層（`#1628`：RAM `-96.1%`）、`#1387` `8192` タイル修正、SSOT #30（`95.6%`）— **`12,713` 証明済** | [JA](./docs/releases/v3.14.1_report.ja.md) / [EN](./docs/releases/v3.14.1_report.md) |

---

## コントリビューション・バージョニング・謝辞

- **開発ガイド ＆ AI エージェントスキル**: ローカル 5 段階ゲート検証と `sm_120` 資源則は **[CONTRIBUTING.md](./CONTRIBUTING.md)** を、自律エージェント用ワークスペーススキルは **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** を参照してください。
- **バージョン番号ポリシー（`vX.Y.Z`）**: **メジャー（`X`）**＝Lean 形式仕様・信頼コアの変更または新規 LLM 系統対応、**マイナー（`Y`）**＝AI 自律改善マイルストーン統合、**パッチ（`Z`）**＝個別 PR・再計測・環境整備スナップショット。
- **謝辞・クレジット**: `Qwen3.8` のハイブリッド投機デコード・サイドストリーム Engram オーバーラップ・広幅 Prefill は MIT ライセンスの **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** および **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)** の知見に学びクリーンルームで再実装したものです（詳細と Lean 4 証明範囲は **[CREDITS.md](./CREDITS.md)** を参照）。
- **ライセンス**: MIT License — **[LICENSE](./LICENSE)** を参照してください。
