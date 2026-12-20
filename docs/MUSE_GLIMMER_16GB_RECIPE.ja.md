# Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 + BasinKV：16 GB GPU レシピ

**[English](./MUSE_GLIMMER_16GB_RECIPE.md)** | [日本語版](./MUSE_GLIMMER_16GB_RECIPE.ja.md) | **[モデル準備ガイド](./MODEL_PREPARATION.ja.md)**

**30B（52 層）密モデル `Muse-Glimmer-1.5-30B-NVFP4`** を、**5 層 `DFlash-2` 投機ドラフター** および **主メモリ退避型 `BasinKV`（`16K〜64K+` 長文コンテキスト）** と同時に、単一の **16 GB Blackwell GPU**（`RTX 5070 Ti 16 GB` / `RTX 5080 16 GB` / `RTX 5060 Ti 16 GB`）上で **`32 GB / 72 GB` 全層常駐と `100% 0-ULP` 完全一致** で動作させるためのレシピです。**`24 GB` 以上の GPU ではオーバーヘッド完全ゼロ**（自動バイパス）です。

---

## 1. 追加量子化なしで 16 GB VRAM に収める仕組み

52 層の重みはすべて公式 ModelOpt `NVFP4` のまま無改変で推論します（Lean 4 SSOT：[`spec/LeanSonic/Proofs/MuseGlimmer16GbRecipe.lean`](../spec/LeanSonic/Proofs/MuseGlimmer16GbRecipe.lean)、Issue `#1293`）：

| コンポーネント | 標準（`24 GB+` GPU） | 16 GB GPU レシピ（自動適用） | VRAM 削減量 | 速度への影響 |
| :--- | ---: | ---: | ---: | :--- |
| **`embed_tokens`**（`202,048 × 6,656` NVFP4） | `721.4 MiB` VRAM | **Host-Mapped Pinned DDR**（VRAM `0 B`） | **`-721 MiB`** | ほぼ `0%`（`1〜16` 行/step） |
| **`DFlash-2` codebooks**（`pred` + `succ`, BF16） | `197.3 MiB` VRAM | **Host-Mapped Pinned DDR**（VRAM `0 B`） | **`-197 MiB`** | ほぼ `0%`（`15 × 256` 参照） |
| **`DFlash-2` 統一 `128×4` スウィズル ＋ `k/v` 重複排除** | 合計 `1,783.6 MiB` | **`1,597 MiB`（`1.56 GiB`）** VRAM | **`-128 MiB`** | `0%`（`0-ULP`） |
| **ターゲット 52 層（統一 `259.59 MiB/層`）** | `52/52` VRAM（`13.18 GiB`） | **`41/52` VRAM ＋ `11` 層オフロード ＋ ダブルバッファ `2` スロット**（`lm_head` 込 `11.69 GiB`） | **`-2.98 GiB`** | `DFlash-2` により **`3.4〜9.4×` 償却** |
| **Global KV（`13` NoPE 層・`16K〜64K+`）** | 全量 GPU KV（`208〜1,664 MiB`） | **自動 `BasinKV`（GPU `W=2048` = `26 MiB` ＋ 主メモリ）** ＋ GPU 優先 / Host-Mapped フォールバック staging | **最大 `-1.64 GiB`** | GPU KV `O(1)`、`16K` Prefill **`3,165 tok/s`** |
| **ピーク VRAM（`nvidia-smi`、CUDA ctx＋デスクトップ込）** | `約 18.5〜21.7 GiB` | **`14,910 MiB`（`14.56 GiB`）** *（空き `15,384 MiB` に余裕で収容）* | — | **OOM ゼロ** |

### 16 GB GPU で `DFlash-2` 同時搭載が圧倒的に効く理由

16 GB 環境では、上位のオフロード層（既定 `11` 層）を専用 `h2d_stream` ＋ `CUevent` ダブルバッファ（`slot 0` / `slot 1` 非干渉を `mg_offload_double_buf_adjacent_disjoint_1293` で形式証明済）で PCIe 転送します（実効 `~24 GB/s`）：
- **`DFlash-2` なし（`Solo`, `B = 1`）**：1 トークン生成するたびに PCIe 転送が発生するため **`8.3 tok/s`**。
- **`5L DFlash-2` 同時搭載（`--spec auto`, `B = 16`）**：**1 回の PCIe 転送で最大 16 トークンを一括検証**（実効 `3.4〜9.9 tok/cycle`）できるため、**技術散文 `28.2 tok/s`（`3.40×`）**・**コード生成 `35.9〜43.2 tok/s`（`4.33〜5.20×`）**・**構造化 JSON `64.0〜77.8 tok/s`（`7.71〜9.37×`）** へ一気に跳ね上がります。

---

## 2. クイックスタート・レシピ（コピペ実行）

### 事前準備

1. 本体チェックポイントと兄弟ディレクトリに `DFlash-2` アシスタントを配置：
   ```bash
   hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
     --local-dir ./weights/muse-glimmer-1.5-30b-nvfp4
   hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
     --local-dir ./weights/muse-glimmer-1.5-30b-nvfp4-assistant
   ```
2. LeanSonic をリリースビルド（`Rust >= 1.89`、外部クレート依存ゼロ）：
   ```bash
   cargo build --release --bin leansonic
   ```
   *（`libnvrtc.so.13` / `libcublasLt.so.13` がシステムではなく Python venv 配下にある場合は、`LD_LIBRARY_PATH=$VENV/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH` を付与してください。）*

### レシピ A — 設定ゼロ自動モード（`32K` 文脈まで対応・デスクトップ安全既定）

総 VRAM `< 20 GiB` の GPU では、**環境変数ゼロで自動起動**します（Host-Mapped 埋め込み＆コードブック、`cuMemGetInfo_v2` からの常駐層数自動算出、`chunk_cap=512`、`--ctx > 4096` 時の `BasinKV W=2048` 自動有効化）：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
./target/release/leansonic run \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 \
  --ctx 16384 --spec auto -n 256 \
  -p "Write a concise Python function implementing binary search with edge-case handling."
```

### レシピ B — 最高デコード速度チューニング（`43/52` 常駐・`+20%` 高速化）

ヘッドレス環境や空き VRAM に余裕がある 16 GB GPU（空き `>= 15.5 GiB`）で短文〜`16K` 推論のデコード速度を最大化する場合、`43` 層常駐（オフロード `9` 層）を指定します：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
LEANSONIC_MG_RESIDENT_LAYERS=43 \
./target/release/leansonic run \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 \
  --ctx 16384 --spec auto -n 256 \
  -p "Generate a valid JSON array of 10 synthetic cloud GPU server inventory records."
```

### レシピ C — 高速 `64K` 長文コンテキスト（GPU Staging `BasinKV` Prefill **`2,273 tok/s`**）

`64K` 長文入力時（`BasinKV` 一時 staging `0.81 GiB`、圧縮完了直後に即解放）に `LEANSONIC_MG_RESIDENT_LAYERS=37` を指定すると、staging が全量 GPU VRAM 内に収まり（ピーク **`14,688 MiB`**）、PCIe ゼロコピー FlashAttention 回避で **`2,273 tok/s`** の高速 Prefill が維持されます：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
LEANSONIC_MG_RESIDENT_LAYERS=37 \
./target/release/leansonic bench \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 \
  --tokens synth:65536 --spec auto --gen 128 --repeat 1
```

### レシピ D — OpenAI 互換 API サーバ（`leansonic serve`）

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
LEANSONIC_CTX=32768 LEANSONIC_SEQS=1 LEANSONIC_MG_BASIN_KV=1 \
./target/release/leansonic serve \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 \
  --spec auto --host 127.0.0.1 --port 8080
```

---

## 3. 環境変数リファレンス

| 環境変数 | 16 GB GPU 既定 | `24 GB+` GPU 既定 | 役割 |
| :--- | :--- | :--- | :--- |
| `LEANSONIC_MG_16GB_RECIPE` | `1` *（`< 20 GiB` 自動）* | `0` | 16 GB レシピの強制 ON（`1`）/ OFF（`0`）。32 GB GPU での `0-ULP` A/B パリティ検証にも利用可能 |
| `LEANSONIC_MG_RESIDENT_LAYERS` | 自動（`約 41`） | `52` | VRAM 常駐層数（`0..=52`）を明示指定。残り `52 - R` 層は `2` スロットのダブルバッファ経由で非同期 H2D（`259.6 MiB/層`） |
| `LEANSONIC_MG_HOST_MAPPED` | `1` *（自動）* | `0` | `embed_tokens`（`-721 MiB`）と `DFlash-2` コードブック（`-197 MiB`）をゼロコピー Host-Mapped DDR に配置 |
| `LEANSONIC_MG_BASIN_KV` | `1` *（`ctx > 4096` で自動）* | `0` *（オプトイン）* | Global NoPE 13 層の主メモリ退避 `BasinKV`（既定 `W=2048`、`LEANSONIC_MG_BASIN_W` で調整可） |

---

## 4. 実機 `RTX 5070 Ti 16 GB` 性能実測結果

**測定環境（`2026-12-20`）**：
- **GPU**：`NVIDIA GeForce RTX 5070 Ti`（総 VRAM `16,303 MiB`・起動前空き `15,384 MiB`・`70 SM`・Blackwell `sm_120a`）
- **ホスト**：Intel Core i5-14400（`16` スレッド）・主メモリ `125 GiB` DDR・PCIe x16（実効 H2D `~24 GB/s`）・Linux `x86_64`・CUDA `13.0`（`libnvrtc.so.13` / `libcublasLt.so.13`）
- **モデル**：`Muse-Glimmer-1.5-30B-NVFP4` ＋ `5L DFlash-2` アシスタント（`--spec auto`・貪欲デコード・起動ロード `8.6 秒`）

### 4.1 短文コンテキスト（`gen = 256`、`N = 3` 中央値、自動 `BasinKV W=2048`、`chunk_cap = 512`）

| ワークロード | 構成 / 常駐層数 | ピーク VRAM (`nvidia-smi`) | Prefill TTFT | Decode スループット | Solo 比倍率 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **技術散文** (`133 tok`) | Solo（`--spec 0`, `41/52`） | `13,136 MiB` (`12.83 GiB`) | `122.0 ms` | **`8.3 tok/s`** (`8.3 / 8.3 / 8.3`) | `1.00×` |
| **技術散文** (`133 tok`) | **DFlash-2 自動 (`41/52`)** | **`14,910 MiB`** (`14.56 GiB`) | `121.9 ms` | **`28.2 tok/s`** (`28.2 / 28.2 / 28.3`) | **`3.40×`** |
| **Python コード** (`125 tok`) | **DFlash-2 自動 (`41/52`)** | **`14,910 MiB`** (`14.56 GiB`) | `121.5 ms` | **`35.9 tok/s`** (`35.9 / 35.9 / 35.9`) | **`4.33×`** |
| **Python コード** (`125 tok`) | **DFlash-2 調整 (`42/52`)** | **`15,172 MiB`** (`14.82 GiB`) | `111.7 ms` | **`39.0 tok/s`** | **`4.70×`** |
| **Python コード** (`125 tok`) | **DFlash-2 最大 (`43/52`)** | **`15,436 MiB`** (`15.07 GiB`) | **`100.3 ms`** | **`43.2 tok/s`**（`41/52` 比 `+20.3%`） | **`5.20×`** |
| **構造化 JSON** (`151 tok`) | **DFlash-2 自動 (`41/52`)** | **`14,910 MiB`** (`14.56 GiB`) | `123.0 ms` | **`64.0 tok/s`** (`64.0 / 64.4 / 64.0`) | **`7.71×`** |
| **構造化 JSON** (`151 tok`) | **DFlash-2 最大 (`43/52`)** | **`15,436 MiB`** (`15.07 GiB`) | **`104.0 ms`** | **`77.8 tok/s`**（`41/52` 比 `+21.6%`） | **`9.37×`** |

### 4.2 長文コンテキスト `BasinKV`（`14K〜64K`、`5L DFlash-2`、`W = 2048` ワーキングセット）

| 文脈長 / テスト | 構成 | `BasinKV` 主メモリ | `BasinKV` GPU スロット | ピーク VRAM (`nvidia-smi`) | Prefill 速度 | Decode 速度 | 品質 / 備考 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`14K` Needle** (`14,080 tok`) | 自動（`41/52`・GPU stage `0.17 GiB`） | `93.0 MiB` | `26.0 MiB` | **`15,118 MiB`** (`14.76 GiB`) | **`3,177 tok/s`** (`4.43 秒`) | **`30.0 tok/s`** | **PASS**（`COBALT-FALCON-4918`・圧縮 `113 ms`） |
| **`16K` Synth** (`16,384 tok`, `N=3`) | 自動（`41/52`・GPU stage `0.20 GiB`） | `108.2 MiB` | `26.0 MiB` | **`15,118 MiB`** (`14.76 GiB`) | **`3,165.0 tok/s`** (`5.18 秒`) | **`64.9 tok/s`** (`7.94 tok/cyc`) | `3,164.2 / 3,165.0 / 3,166.1 tok/s` |
| **`32K` Synth** (`32,768 tok`) | 自動（`41/52`・GPU stage `0.41 GiB`） | `216.4 MiB` | `26.0 MiB` | **`15,326 MiB`** (`14.97 GiB`) | **`2,989.4 tok/s`** (`10.96 秒`) | **`74.6 tok/s`** (`9.07 tok/cyc`) | 圧縮 `282 ms`・`39/52` と `128/128` 完全一致 |
| **`32K` Synth** (`32,768 tok`) | 調整（`39/52`・GPU stage `0.41 GiB`） | `216.4 MiB` | `26.0 MiB` | **`14,798 MiB`** (`14.45 GiB`) | **`2,681.9 tok/s`** (`12.22 秒`) | **`62.9 tok/s`** (`9.07 tok/cyc`) | デスクトップ向け余裕 VRAM `+530 MiB` |
| **`64K` Synth** (`65,536 tok`) | 調整（`37/52`・GPU stage `0.81 GiB`） | `432.9 MiB` | `26.0 MiB` | **`14,688 MiB`** (`14.34 GiB`) | **`2,273.1 tok/s`** (`28.83 秒`) | `11.4 tok/s` *（synth `1.90 tok/cyc`）* | 圧縮 `540 ms`・16 GB 内に **`1.6 GiB` 以上余裕** |

> **自動 Host-Mapped `BasinKV` フォールバック**：`stage_bytes + 192 MiB > 空き VRAM` の場合（例：既定 `41/52` での `64K` や `128K` 入力）は自動的に Host-Mapped Pinned DDR へ退避して GPU VRAM スパイク `0 B` で OOM を防ぎ、圧縮完了直後に一時バッファを解放してデコード VRAM を `~14.5 GiB` に戻します。

---

## 5. 検証証跡（Gate 1〜3）

- **Gate 1（Lean 4 形式仕様 SSOT）**：[`spec/LeanSonic/Proofs/MuseGlimmer16GbRecipe.lean`](../spec/LeanSonic/Proofs/MuseGlimmer16GbRecipe.lean) — 1 層統一バイト予算（`mg_16gb_layer_bytes_exact_1293`）、`RTX 5070 Ti` 収容証明（`mg_16gb_rtx5070ti_budget_fits_1293`）、ダブルバッファ隣接スロット非干渉（`mg_offload_double_buf_adjacent_disjoint_1293`）、`LowRustIR` 自動プランナ（`mg_16gb_auto_resident_layers_1293_ir` / `mg_offload_stage_slot_1293_ir` / `mg_use_host_mapped_16gb_1293_ir`）。全 **`8,236` 定理・`130` モジュール（`0 sorry`・独自公理 `0`・忠実度違反 `0`）**。
- **Gate 3（`RTX PRO 4500 32 GB` での `0-ULP` 差分パリティ検証）**：
  - `52/52` 全層常駐 vs `41/52` オフロード＋Host-Mapped（`DFlash-2`・`128` トークン）：**`EXACT_0ULP_MATCH`**（`cycles=33, acc_drafts=95` 完全一致）
  - `52/52` 全層常駐 vs `41/52` オフロード＋Host-Mapped（`Solo`・`64` トークン）：**`EXACT_0ULP_MATCH`**
  - `16K BasinKV`：`52/52` GPU staging vs `41/52` オフロード＋Host-Mapped staging：**`EXACT_0ULP_MATCH`**
  - 実機 `RTX 5070 Ti 16 GB` `32K BasinKV`：`41/52` vs `39/52`：**`128/128` 全トークン完全一致**
- **メモリ・同期安全性（Blackwell 実機 `compute-sanitizer`、`41/52` オフロード＋Host-Mapped＋`DFlash-2`）**：
  - `compute-sanitizer --tool memcheck`：**`0 errors`**
  - `compute-sanitizer --tool synccheck`：**`0 errors`**
