# LeanSonic モデル準備ガイド

**[English Guide](./MODEL_PREPARATION.md)** | [日本語ガイド](./MODEL_PREPARATION.ja.md)

本ガイドでは、**LeanSonic (`v3.8.1`)** がサポートする元モデルの公式 URL 一覧、GPU VRAM 容量別の推奨パック早見表、およびダウンロード〜変換・ドラフター配置〜動作確認までの最短手順をまとめています。

---

## 1. 対応モデル・ドラフター公式 URL 一覧

| モデル / コンポーネント | 公式リポジトリ URL | 形式 / 精度 | 容量目安 | 用途 |
| :--- | :--- | :--- | :---: | :--- |
| **Mistral-5-Nano（`NemoChonk-Nano-95B-A7B-Preview`）** | https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview | 公式 MXFP4 MoE（`512` エキスパート、ロード時 `MXFP4→NVFP4` 代数変換）+ `32` GDP + `8` DSA + 内蔵 3-tok `MTP` + Elastic VMM + Tekken | 約 59 GB | **16〜72 GB+ GPU 対応**（16 GB 自動レシピ `12.86 GiB` `119/512`＋Elastic VMM＋AVX2/AVX-512 Cold MoE / 32 GB `28.5 GiB` / 72 GB 全層常駐 `48.5 GiB`、`INT8` 64K KV `< 330 MiB`） |
| **Qwen4-35B-A3B-FP8（公式 FP8）** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | ネイティブ OCP FP8 E4M3fn（`128×128` ブロックスケール）+ BF16 Dense + FP8 Engram | 約 57 GB | **48〜96 GB GPU 推奨**（`34.9 GiB` VRAM、72 GB で `1M` FP16 KV、`10K+ tok/s` Prefill、再量子化不要でそのまま推論） |
| **Qwen4-35B-A3B-NVFP4（ModelOpt）** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ネイティブ ModelOpt NVFP4（`4`-bit E2M1 + `16`要素 E4M3fn + `weight_scale_2`）+ BF16 Dense | 約 42 GB | **24〜32 GB GPU 推奨**（`21.8 GiB` VRAM、`40/40` 全層常駐、再量子化不要） |
| **Qwen4-35B-A3B（公式 BF16）** | https://huggingface.co/Qwen/Qwen4-35B-A3B | フル BF16（33 シャード、38.15 GiB Engram 同梱） | 約 106 GB | BF16 リファレンス推論（約 `64.6 GiB` VRAM）および `leansonic quantize-flist` 入力ソース（32 GB 向け `5.0 bpw` / 16 GB ゼロスピル向け `3.0 bpw`） |
| **Qwen4-35B-A3B-Dflash2 ドラフター** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5 層ブロック拡散 BF16（`model.safetensors`、`395M` パラメータ） | 約 0.8 GB | Qwen4 向け 8 トークン一括ブロック拡散ドラフター（`--drafter <dir> --spec auto`、`0-ULP` `CurveK` 動的制御対応） |
| **Muse-Glimmer-1.5-30B-NVFP4（公式）** | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4 | ネイティブ ModelOpt NVFP4 52 層（`3:1` SWA `W=2048` + Global NoPE、GQA 16:1、`CenteredRMSNorm`） | 約 17 GB | **16〜72 GB+ GPU 推奨**（統一重み `14.67 GiB`・16 GB は [16 GB GPU レシピ](./MUSE_GLIMMER_16GB_RECIPE.ja.md)・`128K` 時 `21.2〜21.7 GiB`、`C=1..16`・32 GB で `BasinKV` `2.1M` 文脈） |
| **Muse-Glimmer-1.5-30B-NVFP4-assistant** | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant | 5 層 NVFP4 `DFlash-2`（`model.safetensors`、`block=16`、ターゲット `[1,13,25,37,49]`） | 約 2 GB | 兄弟ディレクトリ `<weights_dir>-assistant` または `LEANSONIC_DFLASH2_DIR` から自動検出；`C=1..16` 完全バッチ＆適応 `verify_k` (`16/8/4`) 対応 |
| **Inkling-2-Mini（公式）** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16（マルチモーダル） | 約 20 GB | そのまま推論、軽量テキストパック変換（`tools/pack_inkling_text.py`）。`tiktoken/` および DSpark 用 `mtp.safetensors` を同梱 |
| **Inkling-2-Mini（未量子化 BF16）** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | フル BF16 | 約 53.5 GB | `leansonic quantize-flist` の入力ソース（16 GB ゼロスピル対応の 13〜15 GB FLIST `3.0〜3.5 bpw` パック生成用） |
| **Inkling-2-Mini DFlash 2 ドラフター** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5 層ブロック拡散 BF16（`model.safetensors`） | 約 1.0 GB | Inkling-2-Mini 向け高受理率投機ドラフター（`K = 7`）。`LEANSONIC_DFLASH2_DIR` で指定 |
| **Qwen3.8-Flash-Next（公式）** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | フル BF16（131 シャード、51B Engram + MTP 同梱） | 約 360 GB | 公式チェックポイントおよび `leansonic quantize-flist --base`（`76〜83 GiB` FLIST `3.0〜3.5 bpw`）の入力ソース |

> **補足:** 公式 `Inkling-2-Mini` には **DSpark**（`mtp.safetensors`、約 636 MB）、`Qwen3.8-Flash-Next` には 1 層 **MTP** ドラフターが同梱されています。`Qwen4-35B-A3B` のトークナイザは `tokenizer-compat/tokenizer.json` を自動検出します。`Muse-Glimmer-1.5-30B-NVFP4` は `tokenizer.json`（Llama-3 事前トークナイザを自動判定）を同梱し、兄弟 `<weights_dir>-assistant` または `LEANSONIC_DFLASH2_DIR` から 5 層 `DFlash-2` ドラフターを自動検出します。

---

## 2. GPU VRAM 容量別 おすすめパック早見表

| VRAM 容量 | 代表的な Blackwell GPU | 推奨モデル ＆ パック | VRAM / Host RAM 目安 |
| :--- | :--- | :--- | :--- |
| **16 GB** | RTX 5070 Ti, RTX 5060 Ti 16 GB, RTX 5080 | **Mistral-5-Nano（`NemoChonk-Nano-95B-A7B`）**（自動 `119/512` `23.2%` VRAM＋OS 空き VRAM 監視 Elastic VMM＋`AVX2`/`AVX-512` Cold MoE＋`NVFP4` Dense、`8K` `5,426 tok/s`・`code 66.4〜77.3`・`JSON 70.0〜72.4 tok/s`・`0 OOM`、[`#1303`](./benchmarks/nc_1303_16gb_elastic_vram_20261220.md)）<br>**Muse-Glimmer-1.5-30B-NVFP4 + 5 層 `DFlash-2` + `BasinKV`**（[**16 GB GPU レシピ**](./MUSE_GLIMMER_16GB_RECIPE.ja.md)：自動 `41/52` VRAM＋`11` 層非同期ダブルバッファ退避、コード `35.9〜43.2 tok/s`・JSON `64.0〜77.8 tok/s`・`16K` `3,165` / `64K` `2,273 tok/s` Prefill・`0-ULP`）<br>**Qwen4-35B-A3B-NVFP4（標準推奨・FLIST 3.0 bpw 比 3.75× 高速）**（`27/40` VRAM + `13/40` Bevy Spill + `--kv nvfp4 --engram-ssd`、`16K` `60.3 tok/s` / `C=8` `219.5 tok/s`）<br>**Inkling-2-Mini FLIST `3.0 / 3.5 bpw`**（`24/24` ゼロスピル） | `12.86 GiB` VRAM（+ ピン留め Cold MoE 用 Host RAM 約 `64 GB`）<br>ピーク `14.56〜14.97 GiB` VRAM（`BasinKV` 主メモリ `93〜433 MiB`）<br>`14.6 GiB` VRAM（+ `0.25 GiB` SSD キャッシュ、32 GB RAM で `512K×4=2M`）<br>`11.3〜14.0 GiB` VRAM |
| **24 〜 32 GB** | RTX 5090, RTX PRO 4500 32 GB | **Mistral-5-Nano（`NemoChonk-Nano-95B-A7B`）**（`300/512` Clock-LFU 退避＋12t AVX-512 Cold MoE＋内蔵 3-tok `MTP`、`16K` `9,097 tok/s`・`64K` `8,517 tok/s`・JSON `299.6 tok/s`・`Conv 191.5`・`Prose 196.3`）<br>**Muse-Glimmer-1.5-30B-NVFP4 + 5 層 `DFlash-2`**（`C=1` `239.6 tok/s` / `58.0 ms` TTFT、`16K` Prefill `7,197 tok/s`、`C=16` `1,132.7 tok/s`、`LEANSONIC_MG_BASIN_KV=1` で `2.1M` 文脈）<br>**Qwen4-35B-A3B-NVFP4**（`40/40` 全層 VRAM、`1M` NVFP4 KV）/ **FLIST `5.0 bpw`**<br>**Inkling-2-Mini 公式 / FLIST-v2 `4.0 / 6.0 bpw`** | `28.5 GiB` VRAM（+ ピン留め Cold MoE 用 Host RAM 約 `64 GB`）<br>重み `14.67 GiB` / `128K` 時 `21.29 GiB` / `C=16 16K` 時 `26.17 GiB`<br>`20.1〜23.95 GiB` VRAM（+ Engram 用 Host RAM）<br>`14.7〜21.2 GiB` VRAM |
| **48 〜 72 GB+** | RTX PRO 5000 72 GB, RTX PRO 6000 96 GB | **Mistral-5-Nano（`NemoChonk-Nano-95B-A7B`）**（`512/512` 全層常駐＋内蔵 3-tok `MTP`、`16K` `12,842 tok/s`・`64K` `11,888 tok/s`・JSON `378.2 tok/s`）<br>**Muse-Glimmer-1.5-30B-NVFP4 + 5 層 `DFlash-2`**（`C=1` `329.1 tok/s` / `42.5 ms` TTFT、`16K` Prefill `9,743 tok/s`、`C=16` `1,488.9 tok/s`、`C=16 16K` 平均 TTFT `14.57 s`）<br>**Qwen4-35B-A3B-NVFP4 / 公式 FP8**（`40/40` 全層 VRAM、`1M` KV）<br>**Qwen3.8-Flash-Next FLIST `3.5 bpw`**（`83 GiB`）または **Z24 Q4** | `48.5 GiB` VRAM（`512/512` 全層常駐）<br>重み `14.67 GiB` / `128K` 時 `21.66 GiB`<br>`20.1〜34.86 GiB` VRAM（`1M` FP16 KV 時 `54.70 GiB`）<br>`43〜64 GiB` VRAM（+ Engram 用 Host RAM） |

---

## 3. 前提環境 ＆ ツール

- **GPU ＆ ドライバ**: NVIDIA Blackwell 専用（`sm_120a` / `sm_121a`：RTX 5070 Ti 16 GB、RTX 5090、RTX PRO 4500 32 GB、RTX PRO 5000 72 GB 等）、Linux `x86_64`、NVIDIA ドライバ（`595+`）、CUDA 13 NVRTC（`libnvrtc.so.13`、`LEANSONIC_NVRTC_PATH` でパス指定可）。
- **配布バイナリ または Rust `>= 1.89` ソースビルド**（外部クレート依存ゼロ）:
  ```bash
  git clone https://github.com/tjm8874/LeanSonic.git
  cd LeanSonic
  cargo build --release -p leansonic-cli
  ```
- **Hugging Face CLI (`hf`)**（`pip install -U huggingface_hub`）および **Python 3.9+**（`tools/pack_inkling_text.py` 利用時）。
- 認証が必要な場合は `hf auth login` を実行してください。

---

## 4. モデル別 準備手順（コピペ完結）

### A. Inkling-2-Mini

#### パターン A1 — 公式チェックポイントをそのまま使う（最短・24 GB 以上向け）
```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./weights/Inkling-2-Mini
```
`--weights ./weights/Inkling-2-Mini` を指定してそのまま実行できます。

#### パターン A2 — テキスト専用・無損失コンパクトパック（約 `16.0 GB`）
画像エンコーダを除き、言語モデルの重みを無損失のまま事前パックします：
```bash
src=./weights/Inkling-2-Mini
dst=./weights/Inkling-2-Mini-text
shard=model-00001-of-00001.safetensors

mkdir -p "$dst"
python3 tools/pack_inkling_text.py \
  --prepack-head --prepack-attention --prepack-embedding --prepack-mxfp8 \
  --entropy-scales --compact-q8-scales --compact-q8-codes \
  "$src/$shard" "$dst/$shard"
cp -R "$src/tiktoken" "$dst/"
cp "$src/config.json" "$dst/"
# 任意: DSpark ドラフターもコピー
cp "$src/mtp.safetensors" "$dst/"
```

#### パターン A3 — データフリー FLIST `3.0 bpw`（約 `13.0 GB`・16 GB GPU ゼロスピル）
必ず **未量子化 BF16 チェックポイント**（事前量子化済みの 19 GB NVFP4 ではないもの）を入力に指定します：
```bash
# 1. 未量子化 BF16 ソースを取得（約 53.5 GB）
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./weights/Inkling-2-Mini-BF16

# 2. FLIST 3.0 bpw へ決定論的に量子化（約 13.0 GB）
./target/release/leansonic quantize-flist \
  --input ./weights/Inkling-2-Mini-BF16 \
  --output ./weights/Inkling-2-Mini-flist-3.0bpw \
  --bpw 3.0 --beam 8

# 3. トークナイザ（および任意で DSpark）を配置
cp -R ./weights/Inkling-2-Mini-BF16/tiktoken ./weights/Inkling-2-Mini-flist-3.0bpw/
# cp ./weights/Inkling-2-Mini/mtp.safetensors ./weights/Inkling-2-Mini-flist-3.0bpw/
```

---

### B. Qwen3.8-Flash-Next

#### パターン B1 — 公式 BF16 チェックポイント取得
```bash
hf download Qwen/Qwen3.8-Flash-Next --local-dir ./weights/Qwen3.8-Flash-Next-BF16
```

#### パターン B2 — データフリー FLIST `3.0 bpw`（`76 GiB`・`42.8 GiB` MoE VRAM・起動 `7.3秒`）
既存の Qwen3.8 ベースディレクトリ（Dense Q4/Q8・51B Engram・MTP・トークナイザ）と公式 BF16 から `3.0000 bpw` FLIST パックを生成します：
```bash
./target/release/leansonic quantize-flist \
  --input ./weights/Qwen3.8-Flash-Next-BF16 \
  --base ./weights/Qwen3.8-Flash-Next-q4-base \
  --output ./weights/qwen38-flist-3.0bpw \
  --bpw 3.0 --beam 6
```
72 GB GPU（RTX PRO 5000 等）では、48 層すべての MoE、MTP ドラフター 100%、および 51B Engram の `95/128` が自動的に VRAM へ常駐します。

---

### B2. Qwen4-35B-A3B（公式 NVFP4 / 公式 FP8 / FLIST）

#### パターン B2-0 — 公式 ModelOpt NVFP4（16〜32 GB+ GPU 標準推奨・最速デフォルト）
`RadixArk/Qwen4-35B-A3B-NVFP4`（約 42 GB）は 24〜32 GB+ GPU で 40/40 全層常駐（`20.1 GiB` VRAM、`--kv nvfp4` で `1M` コンテキストを `28.6 GiB` 収容）し、16 GB RTX 5070 Ti でも `--kv nvfp4 --engram-ssd` により `60.3 tok/s`（`C=8` `219.5 tok/s`）で動作します：
```bash
# 1. 公式 NVFP4（約 42 GB）と任意 DFlash2 ドラフター（約 0.8 GB）を取得
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./weights/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./weights/Qwen4-35B-A3B-Dflash2

# 2. 推論実行（16 GB GPU / 32〜64 GB 主メモリ環境では `--engram-ssd` を追加）
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-NVFP4 \
  --drafter ./weights/Qwen4-35B-A3B-Dflash2 --kv nvfp4 --spec auto \
  -p "Rustで非再帰クイックソートを実装してください。" --max-tokens 256
```

#### パターン B2-1 — 公式 FP8（48〜96 GB GPU 推奨・再量子化不要）
`Qwen/Qwen4-35B-A3B-FP8` は、MoE エキスパートにネイティブ OCP FP8 E4M3fn（`128×128` ブロック `weight_scale_inv`）、PLE Engram テーブルに FP8 E4M3（Host RAM も半減の約 `19.1 GiB`）、Dense / Attention / Hyper-Connection に無損失 BF16 を採用しており、ダウンロードしてそのまま最速推論できます：
```bash
# 1. 公式 FP8 を取得（約 57 GB）
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./weights/Qwen4-35B-A3B-FP8

# 2. そのまま推論（40/40 VRAM、4K 時 34.86 GiB、RTX PRO 5000 72GB で 150.7 tok/s Decode / 2,136 tok/s Prefill）
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-FP8 \
  --prompt "Write a short Python function to compute Fibonacci numbers." --max-tokens 128

# 3. 72 GB GPU で 1M FP16 KV（54.70 / 71.12 GiB VRAM、40/40 全層常駐）
LEANSONIC_CTX=1048576 ./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-FP8 \
  --prompt "The capital of France is" --max-tokens 16
```

#### パターン B2-2 — FLIST-v2 `5.0 bpw`（32 GB 向け）＆ `3.0 bpw`（16 GB ゼロスピル向け）
公式 BF16（約 `106 GB`）を `--input` と `--base` の両方に指定します（未変更の Engram シャードは自動でハードリンクされます）：
```bash
# 1. 公式 BF16 を取得（約 106 GB）
hf download Qwen/Qwen4-35B-A3B --local-dir ./weights/Qwen4-35B-A3B-BF16

# 2a. 32 GB GPU 向け: FLIST-v2 5.0 bpw（MoE 19.10 GiB、4K 時 23.95 GiB VRAM、256K FP16 / 512K INT8 KV）
./target/release/leansonic quantize-flist \
  --input  ./weights/Qwen4-35B-A3B-BF16 \
  --base   ./weights/Qwen4-35B-A3B-BF16 \
  --output ./weights/qwen4-35b-a3b-flist-5bpw \
  --bpw 5.0 --scale-mode u8 --device cuda --beam 16 --cd-iters 2 --max-layers 40

# 2b. 16 GB ゼロスピル向け: FLIST-v2 3.0 bpw（MoE 11.60 GiB、<=20 GiB GPU で Q8 Dense 自動有効:
#     ベース 14.64 GiB / 64K INT8 KV 時 15.27 GiB、40/40 全層 VRAM ゼロスピル）
./target/release/leansonic quantize-flist \
  --input  ./weights/Qwen4-35B-A3B-BF16 \
  --base   ./weights/Qwen4-35B-A3B-BF16 \
  --output ./weights/qwen4-35b-a3b-flist-3bpw \
  --bpw 3.0 --scale-mode u8 --device cuda --beam 16 --cd-iters 2 --max-layers 40
```

---

### B3. Muse-Glimmer-1.5-30B-NVFP4（+ 5 層 `DFlash-2` アシスタント）

`meta-models/Muse-Glimmer-1.5-30B-NVFP4` は 52 層の Blackwell ネイティブ NVFP4 Dense モデル（重み `16.14 GiB`、`3:1` ハイブリッド 39 SWA `W=2048` + 13 Global NoPE、GQA 16:1）です。LeanSonic は `config.json` から `Muse-Glimmer-1.5` を自動判定するため専用の `init-config --preset` は不要（現行プリセットは `16gb-qwen4` / `16gb-inkling` / `32gb-inkling` / `72gb-qwen38`）であり、兄弟ディレクトリ `<weights_dir>-assistant`（または `LEANSONIC_DFLASH2_DIR`）から 5 層 `DFlash-2` ドラフターを自動検出します。

```bash
# 1. 本体（約 17 GB）と兄弟 5 層 DFlash-2 アシスタント（約 2 GB）を取得
#    自動検出のため `<モデルディレクトリ名>-assistant` の命名を揃えます
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 2. 単発推論（DFlash-2 自動有効；無効化する場合は `--spec 0`）
./target/release/leansonic --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 \
  -p "Rustで非再帰クイックソートを実装してください。" --max-tokens 256

# 3. OpenAI API 互換 HTTP + SSE サーバ起動（C=1..16 バッチ DFlash-2；32 GB GPU で C=16 16K が 26.2 GiB に収容）
LEANSONIC_SEQS=16 LEANSONIC_CTX=16896 \
  ./target/release/leansonic serve --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 \
  --host 127.0.0.1 --port 8080

# 4. サーバ呼び出し（モデル ID: `muse-glimmer-1.5-30b-nvfp4`）
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":64,"stream":true}'

# 5. スループット計測（C=1 DFlash-2 は `--spec auto`、多並列ベンチは `LEANSONIC_MG_CONCURRENCY=16`）
LEANSONIC_CTX=131584 ./target/release/leansonic bench \
  --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 --tokens synth:16384 --spec auto --gen 128 --repeat 2

# 6. 任意: オプトイン BasinKV（O(1) Global KV により 32 GB GPU 上で C=16 128K = 2.1M 総文脈）
LEANSONIC_MG_BASIN_KV=1 LEANSONIC_SEQS=16 LEANSONIC_CTX=131584 \
  ./target/release/leansonic serve --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 --port 8080
```

*（アシスタントを別パスへ置く場合は `model.safetensors` を含むディレクトリを `LEANSONIC_DFLASH2_DIR=/path/to/assistant` で指定します。`RTX 5070 Ti 16 GB` などの 16 GB コンシューマー GPU 向け手順は [`docs/MUSE_GLIMMER_16GB_RECIPE.ja.md`](./MUSE_GLIMMER_16GB_RECIPE.ja.md) を、`RTX PRO 5000` / `RTX PRO 4500` での `v3.7.0` 3 社対決レシートは [`docs/releases/v3.7.0_report.ja.md`](./releases/v3.7.0_report.ja.md) を参照してください。）*

---

### B4. Mistral-5-Nano（`NemoChonk-Nano-95B-A7B-Preview`）

`mistralai/NemoChonk-Nano-95B-A7B-Preview`（ディスク約 59 GB）は 40 ブロック構成のハイブリッド MoE モデル（`32` 層 GDP rank-3 Householder 線形アテンション＋`8` 層 DSA 疎アテンション、`512` ルーテッド MoE top-10、内蔵 3 トークン MTP、Tekken トークナイザ）です。LeanSonic は公式 MXFP4 チェックポイントを再量子化なしでそのまま読み込み（ロード時 `MXFP4→NVFP4` 代数変換、`99.30%` 厳密一致）、**72 GB+**（`48.5 GiB`、`512/512` 全層常駐）、**32 GB**（`28.5 GiB`、`300/512` Clock-LFU 退避＋AVX-512 Cold MoE）、および **16 GB コンシューマー GPU**（`12.86 GiB`、`119/512` `23.2%` VRAM＋`NVFP4` Dense＋`INT8` KV＋AVX2/AVX-512 Cold MoE＋OS 空き VRAM 監視 **Elastic VMM** 動的リサイズ、主メモリ `64 GB` 以上推奨）を自動選択します：

```bash
# 1. 公式 MXFP4 チェックポイントを取得（約 59 GB）
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ./weights/nemochonk-nano-95b-a7b-preview

# 2. 単発推論（NemoChonk 自動検出・内蔵 3 トークン MTP + DualSlotReplaySSM）
./target/release/leansonic --weights ./weights/nemochonk-nano-95b-a7b-preview \
  -p "Rustで非再帰クイックソートを実装してください。" --max-tokens 256

# 3. 64K 長文脈 OpenAI API サーバ起動（INT8 DSA KV < 330 MiB & NVFP4 Dense）
LEANSONIC_NC_DENSE_QUANT=nvfp4 LEANSONIC_NC_KV_INT8=1 LEANSONIC_CTX=65536 \
  ./target/release/leansonic serve --weights ./weights/nemochonk-nano-95b-a7b-preview \
  --host 127.0.0.1 --port 8080
```

*（`RTX PRO 4500 32 GB` / `RTX PRO 5000 72 GB` の実測レシートは [`docs/releases/v3.8.0_report.ja.md`](./releases/v3.8.0_report.ja.md) および [`docs/benchmarks/nemochonk_pro4500_basalt490_20261220.md`](./benchmarks/nemochonk_pro4500_basalt490_20261220.md) を参照してください。）*

---

### C. 投機デコード（`DFlash 2` / `CurveK` / `DSpark` / `MTP`）の有効化

1. **Mistral-5-Nano（`NemoChonk-Nano-95B-A7B`）+ 内蔵 3 トークン `MTP` + パターン外挿（`#1297`）**:
   公式チェックポイントに内蔵されており、`DualSlotReplaySSM` により自動で有効化されます（`0-ULP` 完全一致；`#1297` により Repeat/Periodic/Constant-Step のワイド検証 `B<=32` 常駐 / `B<=16` 退避にも対応）。
2. **Muse-Glimmer-1.5-30B-NVFP4 + 5 層 `DFlash-2`（`block=16`、`C=1..16` バッチ＋適応 `verify_k = 16/8/4`）**:
   `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` を `--weights` の隣に `<weights_dir>-assistant` として配置（または `LEANSONIC_DFLASH2_DIR` を設定）します。`-p` と `serve` では `--spec 0` を付けない限り自動有効、`bench` では `--spec auto` で有効化されます。
2. **Qwen4-35B-A3B + `DFlash 2` + `CurveK`（5 層ブロック拡散、`K <= 7`、`0-ULP`）**:
   ```bash
   hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./weights/Qwen4-35B-A3B-Dflash2
   ./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-FP8 \
     --drafter ./weights/Qwen4-35B-A3B-Dflash2 --spec auto \
     -p "Rust でジェネリックな B-Tree Map を実装して" --max-tokens 256
   ```
3. **Inkling-2-Mini + `DFlash 2`（5 層ブロック拡散、`K = 7`）**:
   ```bash
   hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./weights/Inkling-2-Mini-DFlash2
   LEANSONIC_DFLASH2_DIR=./weights/Inkling-2-Mini-DFlash2 \
     ./target/release/leansonic --weights ./weights/Inkling-2-Mini-flist-3.0bpw --spec 7 -p "Blackwell Tensor Core を解説して"
   ```
4. **Inkling-2-Mini + `DSpark` (`mtp.safetensors`)**:
   `--weights` ディレクトリ内に `mtp.safetensors` を配置し、`--spec 7`（または `--spec auto`）を指定します。
5. **Qwen3.8-Flash-Next + 内蔵 `MTP` + `SuffixDrafter`**:
   本体チェックポイントに内蔵されているため、`--spec auto` または `--spec 1`〜`--spec 8` を指定するだけで有効化されます。

---

### D. 準備完了後のスモークテスト・品質確認

```bash
# 単発プロンプトによる動作確認（Muse-Glimmer-1.5・兄弟 DFlash-2 自動検出）
./target/release/leansonic --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 \
  -p "What is the capital of Japan?" --max-tokens 64

# 単発プロンプトによる動作確認（Inkling-2-Mini）
./target/release/leansonic --weights ./weights/Inkling-2-Mini-flist-3.0bpw \
  -p "What is the capital of Japan?" --max-tokens 64

# 組み込みカナリア検証（0-ULP Spec パリティ・長文脈安定性）
./target/release/leansonic canary --weights ./weights/Inkling-2-Mini-flist-3.0bpw

# Prefill / Decode ベンチマーク
./target/release/leansonic bench --weights ./weights/qwen38-flist-3.0bpw \
  --tokens synth:16384 --spec auto --gen 256
```

---

## 5. よくある落とし穴（Troubleshooting）

- **`Muse-Glimmer-1.5` で `DFlash-2` が有効にならない**: アシスタントディレクトリが `<weights_dir>-assistant`（または `LEANSONIC_DFLASH2_DIR`）にあり、直下に `model.safetensors` が含まれるか確認してください。`Muse-Glimmer-1.5` は `--drafter` ではなく兄弟ディレクトリ自動検出 / `LEANSONIC_DFLASH2_DIR` を使用し、`bench` では `--spec auto` の指定が必要です。
- **`Muse-Glimmer-1.5` の `serve` 並列度や 32 GB GPU での VRAM 不足**: `serve` の既定値は `LEANSONIC_SEQS=1`（`LEANSONIC_CTX=16384`）です。連続バッチ処理には `LEANSONIC_SEQS=16`（最大 `16`）を指定してください。32 GB GPU では `C=16`・`LEANSONIC_CTX=16896` が `26.2 GiB` に収まり、`C=16` で `64K〜128K` を使う場合はオプトイン `LEANSONIC_MG_BASIN_KV=1` を有効化します。
- **`quantize-flist` でエラーや SNR 低下が起きる**: Inkling-2-Mini の場合、事前量子化済みの 19 GB NVFP4 ではなく **未量子化 BF16（約 53.5 GB）** を `--input` に渡してください。
- **`tiktoken` / トークナイザが見つからない**: `--weights` ディレクトリに `tiktoken/`（Inkling）または `tokenizer.json`（Muse-Glimmer / Qwen3.8）と `config.json` が配置されているか確認してください。
- **投機デコードが効かない**: DSpark の場合は `mtp.safetensors` の配置、DFlash 2 の場合は `LEANSONIC_DFLASH2_DIR` または兄弟 `*-assistant` に `model.safetensors` があるかを確認してください。
- **認証・ディスク容量**: Hugging Face で 401/403 が出る場合は `hf auth login` を実行してください。変換時は出力サイズの約 2 倍の空き容量（Inkling 約 20 GB、Qwen3.8 FLIST 約 80 GB）を推奨します。
