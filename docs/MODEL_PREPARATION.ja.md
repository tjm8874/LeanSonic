# LeanSonic モデル準備ガイド

**[English Guide](./MODEL_PREPARATION.md)** | [日本語ガイド](./MODEL_PREPARATION.ja.md)

本ガイドでは、**LeanSonic (`v1.9.3+`)** がサポートする元モデルの公式 URL 一覧、GPU VRAM 容量別の推奨パック早見表、およびダウンロード〜変換・ドラフター配置〜動作確認までの最短手順をまとめています。

---

## 1. 対応モデル・ドラフター公式 URL 一覧

| モデル / コンポーネント | 公式リポジトリ URL | 形式 / 精度 | 容量目安 | 用途 |
| :--- | :--- | :--- | :---: | :--- |
| **Inkling-2-Mini（公式）** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16（マルチモーダル） | 約 20 GB | そのまま推論、軽量テキストパック変換（`tools/pack_inkling_text.py`）。`tiktoken/` および DSpark 用 `mtp.safetensors` を同梱 |
| **Inkling-2-Mini（未量子化 BF16）** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | フル BF16 | 約 53.5 GB | `leansonic quantize-flist` の入力ソース（16 GB ゼロスピル対応の 13 GB FLIST `3.0 bpw` パック生成用） |
| **Inkling-2-Mini DFlash 2 ドラフター** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5 層ブロック拡散 BF16（`model.safetensors`） | 約 1.0 GB | Inkling-2-Mini 向け高受理率投機ドラフター（`K = 7`）。`LEANSONIC_DFLASH2_DIR` で指定 |
| **Qwen3.8-Flash-Next（公式）** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | フル BF16（131 シャード、51B Engram + MTP 同梱） | 約 360 GB | 公式チェックポイントおよび `leansonic quantize-flist --base`（`76 GiB` FLIST `3.0 bpw`）の入力ソース |

> **補足:** 公式 `Inkling-2-Mini` には **DSpark** ドラフター（`mtp.safetensors`、約 636 MB）が同梱されており、`Qwen3.8-Flash-Next` には 1 層 **MTP** ドラフターが本体チェックポイント内に含まれています。

---

## 2. GPU VRAM 容量別 おすすめパック早見表

| VRAM 容量 | 代表的な Blackwell GPU | 推奨モデル ＆ パック | VRAM / ディスク目安 |
| :--- | :--- | :--- | :--- |
| **16 GB** | RTX 5070 Ti, RTX 5060 Ti 16 GB, RTX 5080 | **Inkling-2-Mini FLIST `3.0 bpw`** | 約 `13.0 GB`（全 24 層 VRAM 常駐・ゼロスピル） |
| **24 〜 32 GB** | RTX 5090, RTX PRO 4500 32 GB | **Inkling-2-Mini 公式 / 軽量テキストパック**（または FLIST `3.0 bpw` + DFlash 2） | `16〜19 GB` VRAM（元精度維持＋ワイド Prefill） |
| **48 〜 72 GB+** | RTX PRO 5000 72 GB, RTX PRO 6000 96 GB | **Qwen3.8-Flash-Next FLIST `3.0 bpw`**（`76 GiB`、`42.8 GiB` MoE VRAM、`95/128` Engram + `100%` MTP VRAM）または **Z24 Q4**（`104 GiB`、Top-1 `93.75%`） | `43〜64 GiB` VRAM（＋ Engram 用 Host RAM） |

---

## 3. 前提ツール

- **Rust ビルド済み `leansonic` バイナリ**（外部クレート依存ゼロ）:
  ```bash
  git clone https://github.com/tjm8874/LeanSonic.git
  cd LeanSonic
  cargo build --release --bin leansonic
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

### C. 投機デコード（`DFlash 2` / `DSpark` / `Qwen3.8 MTP`）の有効化

1. **Inkling-2-Mini + `DFlash 2`（5 層ブロック拡散、`K = 7`）**:
   ```bash
   hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./weights/Inkling-2-Mini-DFlash2
   LEANSONIC_DFLASH2_DIR=./weights/Inkling-2-Mini-DFlash2 \
     ./target/release/leansonic --weights ./weights/Inkling-2-Mini-flist-3.0bpw --spec 7 -p "Blackwell Tensor Core を解説して"
   ```
2. **Inkling-2-Mini + `DSpark` (`mtp.safetensors`)**:
   `--weights` ディレクトリ内に `mtp.safetensors` を配置し、`--spec 7`（または `--spec auto`）を指定します。
3. **Qwen3.8-Flash-Next + 内蔵 `MTP` + `SuffixDrafter`**:
   本体チェックポイントに内蔵されているため、`--spec auto` または `--spec 1`〜`--spec 8` を指定するだけで有効化されます。

---

### D. 準備完了後のスモークテスト・品質確認

```bash
# 単発プロンプトによる動作確認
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

- **`quantize-flist` でエラーや SNR 低下が起きる**: Inkling-2-Mini の場合、事前量子化済みの 19 GB NVFP4 ではなく **未量子化 BF16（約 53.5 GB）** を `--input` に渡してください。
- **`tiktoken` / トークナイザが見つからない**: `--weights` ディレクトリに `tiktoken/`（Inkling）または `tokenizer.json`（Qwen3.8）と `config.json` がコピーされているか確認してください。
- **投機デコードが効かない**: DSpark の場合は `mtp.safetensors` の配置、DFlash 2 の場合は `LEANSONIC_DFLASH2_DIR` に `model.safetensors` があるかを確認してください。
- **認証・ディスク容量**: Hugging Face で 401/403 が出る場合は `hf auth login` を実行してください。変換時は出力サイズの約 2 倍の空き容量（Inkling 約 20 GB、Qwen3.8 FLIST 約 80 GB）を推奨します。
