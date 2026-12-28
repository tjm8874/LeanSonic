# LeanSonic

LeanSonic は、NVIDIA Blackwell GPU（`sm_120a` / `sm_121a`）向けに構築された **Lean 4 形式検証済み・外部依存ゼロの純 Rust / CUDA 推論エンジン** です。形式証明と自律最適化パイプラインを組み合わせ、次世代 6 モデル（**`Mistral-5-Nano`**・**`Qwen4-35B-A3B`**・**`Muse-Glimmer-1.5-30B`**・**`Inkling-2-Mini`**・**`Qwen3.8-Flash-Next`**・**`Dory2.0-4B`**）をビット完全一致（`0-ULP`）のまま高速実行します。

**[English](./README.md)** | [日本語ドキュメント](./README.ja.md) | **[最新リリース (`v3.14.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v3.14.0)** | **[`v3.14` アーキテクチャ](./docs/V3_ARCHITECTURE.md)** | **[全リリース履歴索引 (`v0.1.0`〜`v3.14.0`)](./docs/releases/INDEX.ja.md)** | **[カーネル＆アーキテクチャ逆引き地図](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## 最新 Blackwell 実測ベンチマーク（`v3.14.0` / `main`, `sm_120a`）

`v3.14.0`（`12,423` 本の Lean 4 定理 / `215` モジュール）で検証済み：`compute-sanitizer --padding 65536`（`0 errors`・`0 sorry`・独自公理 `0`・モジュラリティ警告 `11`・Critical Domain 全4軸 `100.0%` 検証済 / マジック `0`・忠実度変異 `135/135` 撃墜）・**`0-ULP` 貪欲/Top-K 一致**（`Solo == MTP == DFlash2 == loop_draft == C=1..32 pc=6 == DMTP == ExpPack == --engram-ssd == JSON Grammar`）・**`v3.7.0` `Muse-Glimmer-1.5-30B-NVFP4` 3 エンジン直接対決 `17/17` 全勝**（公式 `muse-inference v0.1.0rc6`・`Basalt v0.10.0` 比、`RTX PRO 5000 72 GB` **`9/9`**・`RTX PRO 4500 32 GB` **`8/8`**、[`v3.7.0` レポート](./docs/releases/v3.7.0_report.ja.md)、`2026-12-19`）、および `Qwen4-35B-A3B` vs `Basalt v0.8.0 bb70ebecd4` 対決（`PRO 5000`: `NVFP4` **`8/8`**・`INT8` **`7/8`** 計 **`15/16`**、`PRO 4500`: **`5/6`** [`v3.6.0` 対決](./docs/benchmarks/rival_basalt_080_qwen4_20261218.md)）＋ 実機 `RTX 5070 Ti 16 GB`（[`2026-12-16`](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md)）で検証済みです。
*用語凡例：* **NVFP4**＝Blackwell 4-bit FP4 重み/KV · **DFlash2**＝5 層ブロック拡散投機ドラフター · **DMTP**＝`Qwen3.8` ブロック拡散ドラフター（追加頭 VRAM `0 B`） · **Engram SSD**＝`O_DIRECT`/`io_uring` NVMe 配置 · **0-ULP**＝単独デコードとのビット完全一致。

### 1. ワークステーション帯（`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell）

![RTX PRO 5000 72GB v3.4.0 ベンチマークインフォグラフィック](./docs/benchmarks/rtx_pro5000_72gb_v340.ja.svg)

| モデル ＆ プロファイル | VRAM 常駐量 | `16K` Prefill | Solo (`B=1`) | 投機 (`C=1`) | 最大並列 (`C=16〜32`) | 最大コンテキスト |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Mistral-5-Nano` (`95B-A7B`) ★** | **`28.5 GiB`** (`32 GB` offload) / **`48.5 GiB`** (`72 GB`) | **`12,842 tok/s`** (`PRO 5000`) / **`9,097`** (`PRO 4500` `+20.1%`; `64K` **`8,517`**) | — *（Native MTP）* | **`378.2 tok/s`** (`PRO 5000`) / **`299.6`** (`PRO 4500` JSON `+9.5%`, `Conv 191.5`, `Prose 196.3`) | — | **`64K`**（`INT8` KV `< 330 MiB`） |
| **`Qwen4-35B-A3B NVFP4` ★** | **`20.1 GiB`** | **`29,802.2 tok/s`** (`NVFP4` `auto`, `27,720` `0-ULP`; `64K` `28,130`) | **`310.1 tok/s`** (`NVFP4` `prose`, `+12.4%`) | **`1,139.4 tok/s`** (`PRO 5000` `NVFP4`, `k=7`: `1,148.7` / **`882.3`** `PRO 4500`) | **`6,495 tok/s`** (`C=32` `INT8` `pc=6` E2E **`6,342`** / **`6,281`** `NVFP4`, `0-ULP`) | **`1M`**（`28.6 GiB`）/ `#871` `O(1)` |
| **`Muse-Glimmer-1.5-30B NVFP4` ★** | **`16.1 GiB`**（`128K` `21.2 GiB`） | **`9,743 tok/s`** (`PRO 5000` / **`7,197`** `PRO 4500`; `128K` `5,665` / `4,137`) | — *（DFlash-2 標準）* | **`329.1 tok/s`** (`PRO 5000` `42.5 ms` / **`239.6`** `PRO 4500` `58.0 ms`; `128K` `229.5`) | **`1,488.9 tok/s`** (`C=16` E2E **`1,310.0`** `PRO 5000` / **`1,132.7`** dec `997.5` E2E `PRO 4500`) | **`128K`**（`32 GB` `BasinKV` `2.1M`） |
| **`Inkling-2-Mini NVFP4`** | **`18.4 GiB`** | **`15,881 tok/s`** | `194.2 tok/s` | `713 tok/s` (`DFlash2`) | — | `512K`（`BasinKV` / `#871` `64K +27.7%`） |
| **`Qwen3.8-Flash-Next` (`3.5 bpw`)** | **`40.0 GiB`** | `8,210 tok/s` | `161.5 tok/s` | `432` (`MTP`) · **`336.0`** (`#845` `DMTP` JSON `+18.3%`) | — | `256K+`（`NVFP4` KV） |
| **`Dory2.0-4B-Q8` (`K=1..4`) ★** | **`4.00 GiB`**（`24K` `6.8 GiB`） | **`6,828`** `BF16` / **`8,735`** `FP8`（`PRO 4500` **`4,807`** / **`6,493`**） | **`114.4`** (`K=4`; `16K` **`102.9`**, JSON **`114.0`**) / **`260.7`** (`K=1`; `PRO 4500` **`188.3`** `98.2%` SOL) | **`169.6–206.4 tok/s`**（`PRO 5000` / **`122.8–155.7`** `PRO 4500`・`tool=none` **`+25–31%`**） | — | **`32K`**（`4.8K` **`4.1–4.6 ms`**・ΔKV **`-99.3%`**） |

- **公平比較注記（`v3.7.0` `Muse-Glimmer-1.5` 3 社比較 ＆ `v3.6.0` `Qwen4` vs `Basalt`）**:
  - **`v3.7.0` `Muse-Glimmer-1.5-30B-NVFP4`（`2026-12-19`・vs 公式 `v0.1.0rc6` & `Basalt v0.10.0`）**: 両機で **`17/17` 全勝**（`PRO 5000` `9/9`: `C=1` **`329.1 tok/s`** / **`42.5 ms`**、`16K/64K/128K` **`9,743/7,571/5,665`**、`C=1 128K` **`229.5`**、`C=4` **`536.4`**、`C=16` **`1,488.9`** dec / `1,310.0` E2E、`C=16 16K` 平均 TTFT **`14.57 s`**；`PRO 4500 32 GB` `8/8`: `C=1` **`239.6`** / **`58.0 ms`**、`16K/64K/128K` **`7,197/5,499/4,137`**、`C=4` **`405.9`**、`C=16` **`1,132.7`** dec / `997.5` E2E、`C=16 16K` 平均 TTFT **`19.66 s`** / `26.2 GiB`）。*（公式は長文 SSE 先頭配信を推論バースト後に遅延させるため TTFT 後の見かけ Decode は高くなるが、実測 Wall 時間は全条件で LeanSonic が最速。）*
  - **`v3.6.0` `Qwen4-35B-A3B NVFP4`（`2026-12-18`・vs `Basalt v0.8.0`）— LeanSonic 優位（`PRO 5000` `NVFP4` `8/8`・`INT8` `7/8`、`PRO 4500` `5/6`）**: **Adaptive Q6（`#1188`）＋ `HC` `sm9k`/`sm7k` `.cs`（`#1194`）** で `PRO 5000 NVFP4` **`8/8`** 全勝（`struct` **`1,139.4`** [`+8.3%`]、`Solo` **`310.1`** [`+12.4%`]、`16K/64K` `auto` **`29,802/28,130`**）、`INT8` `7/8`（`prose` **`492.1`**、`C=32` **`6,495` dec / `6,342` E2E**）、`PRO 4500` `struct` **`882.3`**・`prose` **`400.3`**・Solo **`244.7`**。
  - **`Basalt v0.8.0` 優位項目（`Qwen4`）**: `PRO 5000 INT8` `conv`（`511.9` vs `488.3`；窓時間は `5.02` vs `5.23 ms/w` と LeanSonic 高速で差は窓数）、`PRO 4500 INT8` `conv`（`396.8` vs `389.8`）、既定 `0-ULP` `16K/64K NVFP4`（`27,766` vs `27,720` / `26,560` vs `26,096`）、および `16 GB` `Official NVFP4`（`#1191` オプトイン統合キャッシュ）。
- **再現手順 ＆ 詳細レシート**: **[1 コマンド再現 (`tools/repro_headline.sh`)](./docs/benchmarks/README.md)** · [**`v3.8.0` `Mistral-5-Nano`**](./docs/releases/v3.8.0_report.ja.md)（[レシート](./docs/benchmarks/nemochonk_pro4500_basalt490_20261220.md)）· [**`v3.7.0` Muse-Glimmer**](./docs/releases/v3.7.0_report.ja.md)（[`PRO 5000`](./docs/benchmarks/muse_glimmer_3way_v370_pro5000.json) / [`PRO 4500`](./docs/benchmarks/muse_glimmer_3way_v370_pro4500.json)）· [**`v3.6.0` `Qwen4`**](./docs/benchmarks/rival_basalt_080_qwen4_20261218.md) · [**`v3.5.0`**](./docs/benchmarks/rival_basalt_080_qwen4_20261217_v350.md) · [**`v3.4.0`**](./docs/benchmarks/rival_basalt_080_qwen4_20261217.md)。

### 2. 実機 16 GB コンシューマー帯（`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v3.3.0〜v3.8.2`）

実機 `RTX 5070 Ti 16 GB`（デスクトップ VRAM `583 MiB` 占有下・全点 `0-ULP`・`0 OOM`・`memcheck 0 errors`）で 4 モードを実証済み：**ゼロスピル高速（`Qwen4 FLIST 3.0 bpw` `40/40 VRAM` — `DFlash2` `499.4 tok/s`, `C=4` `510.5`, `16K` Prefill `11,499`）**、**最高精度＆超長文脈（`Qwen4` 公式 `NVFP4` `26/40 VRAM` — Solo `190.9`, `C=4` `497.9`, `16K` `10,195`, VMM CoW `9.56×`, `BF16` Engram SSD + BasinKV `2M〜20M`）**、**`Muse-Glimmer-1.5-30B-NVFP4`（[16 GB レシピ](./docs/MUSE_GLIMMER_16GB_RECIPE.ja.md)：`41/52` 非同期退避＋`DFlash2`＋`BasinKV`、ピーク `14.56 GiB`、`16K` `3,165` / `64K` `2,273 tok/s`、`#1298` `64K` Decode `91.8〜121.8 tok/s`）**、および **`Mistral-5-Nano`（`95B-A7B`、Elastic VMM＋Dual-Bus＋`#1319` 常駐先行：`12.86 GiB`・`119/512` スロット・`16K` `6,256` / `64K` `6,094 tok/s`・初回 `7.88×`）**：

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
| **`Muse-Glimmer-1.5-30B`** + `DFlash2` + `BasinKV`（[**16 GB レシピ**](./docs/MUSE_GLIMMER_16GB_RECIPE.ja.md)） | **`3,165 tok/s`** (`16K`) / **`2,273`** (`64K`) | **`35.9–43.2 tok/s`** Code・**`64.0–77.8`** JSON | ピーク **`14.56 GiB`** (`41/52`, `0-ULP`) |
| **`Mistral-5-Nano` (`95B-A7B`)** + Elastic VMM（[`#1313`](./docs/benchmarks/nc_1313_16gb_tuning_loop_20261221.md) / [`#1319`](./docs/benchmarks/nc_1319_dual_bus_resident_first_20261221.md)） | **`6,256 tok/s`** (`16K`) / **`6,094`** (`64K`) | **`124.9`** 会話・**`146.8`** JSON・**`128.9`** 散文 *（warm `N=3` ABBA；cold `120.5/134.7/119.4`）* | **`12.86 GiB`** (`119/512`, Dual-Bus＋常駐先行) |

*（注：並列コンテキスト上限は公式 `NVFP4` Bevy Spill + BasinKV + `--engram-ssd` 基準。詳細は [`rival_basalt_080_qwen4_20261216.md`](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md) および [`rtx5070ti_16gb_comprehensive_768_20261213.md`](./docs/benchmarks/rtx5070ti_16gb_comprehensive_768_20261213.md) を参照。`FLIST 3.0 bpw` は `40/40 VRAM` Zero-Spill のため主メモリ余裕はさらに大きくなります。`Mistral-5-Nano` 16 GB 行は Prefill に [`#1313`](./docs/benchmarks/nc_1313_16gb_tuning_loop_20261221.md)（`16K`/`64K` 定常）、Decode に `v3.8.2` 最終アイドル `N=3` ABBA レシート [`#1319`](./docs/benchmarks/nc_1319_dual_bus_resident_first_20261221.md)（`#1313` 比 `27/27` 全勝；単発 `#1313` チューニング時のピークは `127.0`/`151.5`/`118.4`）を採用しています。）*

---

## なぜ `LeanSonic` なのか？

1. **Blackwell（`sm_120`）の「性能の崖」と潜在バグを Lean 4 で構造排除**: `64 KiB → 100 KiB` の離散 SMEM カーブアウト境界超過による L1 キャッシュ激減（`64 → 28 KiB`）、`union Smem` 生存期間エイリアス、レジスタスピル（`STACK > 0`）、`O_DIRECT` 境界超過、ループ層で増幅する `1-ULP` 誤差を **Lean 4 形式仕様（`spec/`・`12,423` 定理・`0 sorry`・独自公理 `0`）** で事前証明し、Rust / CUDA ヘッダを一方向生成します。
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
| **Mistral-5-Nano（`NemoChonk-Nano-95B-A7B`）** | https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview | 代数的 `MXFP4→NVFP4`（`32` GDP + `8` DSA・`512` MoE＋内蔵 `MTP`＋Elastic VMM、`12.9 GiB` 16 GB / `28.5 GiB` 32 GB / `48.5 GiB` 72 GB） | **16 〜 72 GB+** |
| **Qwen4-35B-A3B-NVFP4** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ModelOpt NVFP4 MoE ＋ `Preset B`/`A`（`20.09 GiB` VRAM；`16 GB` Bevy Spill ＋ `--engram-ssd`、`32 GB` GPU で `1M` コンテキスト可） | **16 〜 32 GB+** |
| **Qwen4-35B-A3B-Dflash2** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5 層ブロック拡散ドラフター（`--drafter <dir>` ＋ `TAPS`/`CurveK` `--spec auto`、並列 `C=1..32`、`0-ULP`） | +0.8 GB |
| **Qwen4-35B-A3B-FP8（公式）** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | 公式 OCP FP8 E4M3fn MoE + FP8 PLE Engram（`40/40` 常駐、72 GB で最大 `1M` FP16/NVFP4 KV） | 48 〜 96 GB |
| **Qwen4-35B-A3B（BF16 元重み）** | https://huggingface.co/Qwen/Qwen4-35B-A3B | `leansonic quantize-flist` 入力用（`5.0 bpw` / `3.0 bpw`） | 16 GB+（FLIST 後） |
| **Muse-Glimmer-1.5-30B-NVFP4** | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4 | ネイティブ ModelOpt NVFP4 52 層（統一重み `14.67 GiB`・`C=1..16`・`BasinKV` `2.1M` 文脈；[16 GB レシピ](./docs/MUSE_GLIMMER_16GB_RECIPE.ja.md)） | **16 〜 32 GB+** |
| **Muse-Glimmer-1.5-30B-NVFP4-assistant** | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant | 5 層 NVFP4 `DFlash-2` ドラフター（`block=16`、兄弟 `*-assistant` または `LEANSONIC_DFLASH2_DIR` を自動検出、`C=1..16` バッチ対応） | +約 2 GiB |
| **Inkling-2-Mini（公式）** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16（`24 → 48` 回ループ層、`tiktoken/`・`mtp.safetensors` 同梱） | 24 〜 32 GB+ |
| **Inkling-2-Mini DFlash 2** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5 層ブロック拡散ドラフター（`LEANSONIC_DFLASH2_DIR` / `--drafter`） | +1.0 GB |
| **Inkling-2-Mini（BF16 元重み）** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | `leansonic quantize-flist` 入力用 → `13 GB` 16 GB ゼロスピル単一パック生成 | 16 GB+（FLIST 後） |
| **Qwen3.8-Flash-Next（公式）** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | `3:1` GDN + QSA + `512` MoE + `51B` Engram（`quantize-flist --bpw 3.5` → `40 GiB` VRAM） | 48 〜 72 GB+ |
| **Dory2.0-4B（`Q8_K_XL`）** | https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B | 弾性ループ（`K=1..4`）＋追加重み `0 B` `0-ULP` `loop_draft`（重み `4.00 GiB`、`BF16` 比 `KLD < 0.002`） | **8 〜 16 GB+** |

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
│  • 215 モジュール計 12,423 定理（`0 sorry`・独自公理 `0`）                   │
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
| **Gate 0** | 凍結信頼コア | `ci/check_immutable_core.py` | `Axioms.lean`・`ci/`・`.github/`・`CODEOWNERS`・`benches/goldens/` への変更を自動 PR から完全ブロック。 |
| **Gate 1** | 形式証明・SSOT | `lake build` + `ci/check_lean_axioms.py` | 全定理で `sorry`・`native_decide`・独自 `axiom` ゼロ、かつ Lean 生成全 `8` ファイルの差分ゼロを強制。 |
| **Gate 2** | SASS ＆ Hygiene | `ci/audit_sass.py` + `tools/check_hygiene.py` | `sm_120a`/`sm_121a` `STACK: 0`・`odd_UR_LDGSTS: 0`・`clippy -D warnings`・`> 500 KiB` 膨張＆リンク切れゼロ。 |
| **Gate 3** | 数値厳密一致 | `leansonic verify-parity` + `memcheck` | `0-ULP` 一致（`Solo == MTP == DFlash2`, `C=1 == C=64`, `-p == serve`）＋ `compute-sanitizer --padding 65536`（`0 errors`）。 |
| **Gate 4** | 実機統計非退行 | `ci/abba_stat_gate.py` | 隔離された Blackwell 実機での同一セッション交互反復（`ABBA × N`）ブートストラップ 95% 信頼区間判定。 |
| **Gate 5** | 自動配信 | `.github/workflows/autonomous_loop.yml` | 直列 Merge Queue 検証通過後の自動マージ ＆ Linux `x86_64` バイナリ同梱 GitHub Release 自動発行。 |

---

## 最新リリース（直近 5 件）

全リリース履歴（`v0.1.0`〜`v3.14.0`）：**[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.ja.md`](./docs/releases/INDEX.ja.md)**（[English Index](./docs/releases/INDEX.md)）。

| リリース | 日時 (UTC) | ハイライト | レポート |
| :--- | :---: | :--- | :---: |
| **`v3.14.0`** | `2026-12-28` | **テナント隔離（`#1616` 全 7 層 `cache_salt`）・増分ゼロ D2H ディスク再パーク（`#1617`：`64K→66K` `5.92×`・`256K→260K` `17.52×`・KV D2H `-98.5%`）・形式 Grammar EOS＆高速マスク（`#1584`/`#1595`/`#1609`：`472×〜1,363×`・DF2 `+431%`）・統一 4b/5b BF16 TC CertHead（`#1602`：`26.6×`・`min_p` `440.7×` 削減）・Qwen4 融合 INT8 QSA（`#1598`：`+9.79%`）＆ バッチ Think Cut（`#1601`：`+24.2%`）・Qwen3.8 MTP（`#1596`/`#1612`：`-12.9%`/`-16.3%`）・Live Tool SSE（`#1583`/`#1604`）・Inkling 短片 BPE（`#1600`：`4.74×`）＆ SSOT #27–#29（`#1581`/`#1597`/`#1615`：Overall C `95.2%`・CUDA C `98.5%`・Rust D `25.6%`）**: `20` PR、**`12,423` 証明済（`215` モジュール）** | [JA](./docs/releases/v3.14.0_report.ja.md) / [EN](./docs/releases/v3.14.0_report.md) |
| **`v3.13.0`** | `2026-12-27` | **Wave 2A/2B 全 6 モデル共通化（`#1554`/`#1555`）・`Qwen4` `INT8-g16` QSA（`#1567`）＆ JSON `LiteralUnion`（`#1574`）・`NemoChonk` Live GDP（`#1568`）・`Qwen3.8` MTP（`#1560`/`#1564`/`#1569`）・`Muse-Glimmer` SWA（`#1548`/`#1549`）・`Inkling-2` 接頭辞（`#1540`/`#1541`）＆ SSOT #25–#26（`#1544`/`#1565`）**: 共通 CUDA `39.41%`・Rust `68.09%` (`78.41%` PROD)・`6/6` Blueprint・CUDA 定数 `96.8%`；QSA `-37.5%` VRAM (`512K` `-8.2%`/`-23.8%`), JSON `+81.35%`, NC `-99.98%`, Q3.8 `4,736×`/`-24.1%`/`605×`, MG `4,096×`/`-97%` D2H；**`11,913` 証明済（`199` モジュール）** | [JA](./docs/releases/v3.13.0_report.ja.md) / [EN](./docs/releases/v3.13.0_report.md) |
| **`v3.12.0`** | `2026-12-26` | **合成可能モデルブロック ＆ Lean 4 `ModelBlueprint`（`#1529`）・共通ソース層（`#1527`）・`Muse-Glimmer` SWA（`#1522`/`#1535`/`#1536`）・`Dory2` 融合頭/Row-7/WY-Suffix（`#1508`/`#1509`/`#1518`/`#1519`）・ツール高速パス（`#1502`/`#1513`/`#1514`/`#1523`/`#1524`）・`kraken` `BitVec 64`（`#1533`）・SSOT #23–#24（`#1501`/`#1520`）＆ Hive Phase 3（`#1498`）**: 案 A `Muse-Glimmer` (`~67 LOC`)＋DF2 Graph (`686.96`/`507.38 tok/s`) ＆ 案 B `Dory2` (`~54 LOC`, TTFT `-81.6%/-82.0%`)；共通 Rust `46.37%`/`49.57%`・CUDA `15.63%`・CUDA 定数 SSOT `84.5%`；**`11,525` 証明済（`186` モジュール）** | [JA](./docs/releases/v3.12.0_report.ja.md) / [EN](./docs/releases/v3.12.0_report.md) |
| **`v3.11.0`** | `2026-12-25` | **Private Hive 24/7 空き GPU 自律探索（`#1498` Phase 1＋2）・独立 Aeneas/Charon 精密化（`#1499`）・`Dory2.0-4B` JSON `2.72×` / `19.6K` 再送 `13,507×` / Row-6 分岐 `5.57×` / クランプ `+23.6%`（`#1477`〜`#1497`）・SSOT #22 ＆ `trust-lean`/`KernelArmor`/`SafeFFI`（`#1481`/`#1488`）**: Private Hive（`serve-coord`/`worker`/`watch`/`publish`・E2E `6/6`・2 GPU 12 試行重複 `0%`）；Aeneas 7 関数→11 定理＋変異 `7/7` 撃墜；JSON `308.2`/`224.8`・`19.6K` `0.394/0.413 ms`；**`11,056` 証明済（`174` モジュール）** | [JA](./docs/releases/v3.11.0_report.ja.md) / [EN](./docs/releases/v3.11.0_report.md) |
| **`v3.10.4`** | `2026-12-24` | **`Dory2.0-4B` Prefix Cache 刷新（`227×–344×` Live KV `#1453`＋`-99.3%` ホスト KV Δ共有 `#1472`）・`tool_choice="none"` 投機解禁（`+25–31%`, `#1473`）・GPU マスク JSON（`99.7%` Solo, `#1454`）・`BF16` 既定＋FP8 MLP キャッシュ（`#1457`–`#1459`）・Lachesis PTX/IEEE 754（`#1450`）＆ SSOT #20–21（`#1442`/`#1465`）**: `4,849` 一致 `4.64/4.10 ms`、`4,849+32` 保存 `-92.7%/-92.4%`（`nsys -377.4 MB`、`+0 B` VRAM）；`tool=none` `512→512` `+25.4%/+30.9%`（`0-ULP`、`auto` `-0.00%`）；`BF16` `7,392/6,828`・FP8 `9,668/8,735`；**`10,559` 証明済（`165` モジュール）** | [JA](./docs/releases/v3.10.4_report.ja.md) / [EN](./docs/releases/v3.10.4_report.md) |

---

## コントリビューション・バージョニング・謝辞

- **開発ガイド ＆ AI エージェントスキル**: ローカル 5 段階ゲート検証と `sm_120` 資源則は **[CONTRIBUTING.md](./CONTRIBUTING.md)** を、自律エージェント用ワークスペーススキルは **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** を参照してください。
- **バージョン番号ポリシー（`vX.Y.Z`）**: **メジャー（`X`）**＝Lean 形式仕様・信頼コアの変更または新規 LLM 系統対応、**マイナー（`Y`）**＝AI 自律改善マイルストーン統合、**パッチ（`Z`）**＝個別 PR・環境整備スナップショット。
- **謝辞・クレジット**: `Qwen3.8` のハイブリッド投機デコード・サイドストリーム Engram オーバーラップ・広幅 Prefill は MIT ライセンスの **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** および **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)** の知見に学びクリーンルームで再実装したものです（詳細と Lean 4 証明範囲は **[CREDITS.md](./CREDITS.md)** を参照）。
- **ライセンス**: MIT License — **[LICENSE](./LICENSE)** を参照してください。
