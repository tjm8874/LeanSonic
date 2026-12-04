# FLIST 量子化ガイド (`leansonic quantize-flist`)

> [English Guide](./FLIST_QUANTIZATION.md)

**FLIST (`flist_v1` / `flist_v2`)** は、`FWHT-128` × LDLQ × 16-bit Open-Start Weyl 黄金角 (`0x61C88647u`) `INT8` コードブック格子 × Lean 4 にて `s32` オーバーフロー不在を証明済みの 128 要素グループスケーリング（`flist_v1` の 2-bit `shift2` または `flist_v2` の連続 `u8 ∈ 1..255`、ロード時自動判別）およびエキスパート単位 `0.5 bpw` 混合ビット配分に基づく、LeanSonic 独自のデータフリー・決定論的 MoE 量子化形式です。

キャリブレーションデータ不要・外部クレートゼロで動作し、CPU バックエンドと **ビット完全一致 (`SHA-256` 同一)** の CUDA GPU バックエンド（`--device cuda`）に対応しています。

---

## 1. 推奨プロファイル一覧

| モデル | 目標 BPW | スケール | Pack 容量 | MoE VRAM | 推奨 GPU | 特徴 |
|---|---:|---|---:|---:|---|---|
| **Inkling-2-Mini** | `3.0` | `shift2` | `13 GiB` | `8.65 GiB` | 16 GB VRAM (`RTX 5070 Ti` / `5060 Ti`) | Solo `11.27 GiB` / DFlash 2 込み `12.58 GiB`、`24/24` Zero-Spill |
| **Inkling-2-Mini（ループ対応）** | `3.5` | `shift2` | `15 GiB` | `10.07 GiB` | **16 GB VRAM (`RTX 5070 Ti`)** | 4 回ループ層 `L8..15` を `4.0 bpw` 重点配分・1 回通過層 `>= 3.0 bpw`。Mean KLD `0.1002`・Max KLD `1.858`・Top-1 `87.75%`、DFlash 2 込み `14.01 GiB`（Spill `0`） |
| **Inkling-2-Mini（32 GB 高品質）** | `4.0` | `u8` (`flist_v2`) | `16 GiB` | `11.62 GiB` | 32 GB VRAM (`RTX PRO 4500 32GB` / `RTX 5090`) | 全エキスパート 100% `4.0 bpw` + 連続 `u8` スケール（`SNR 20.86 dB`）。Mean KLD `0.0910`・Max KLD `1.462`・Top-1 `88.14%`、`RTX PRO 4500 32GB` で **Solo `161.5 tok/s`**（Solo `14.65 GiB` / DFlash 2 込み `15.49 GiB`） |
| **Inkling-2-Mini（32 GB ニアロスレス）** | **`6.0`** | **`u8` (`flist_v2`)** | **`22 GiB`** | `17.32 GiB` | **32 GB VRAM (`RTX PRO 4500 32GB` / `RTX 5090`)** | **全エキスパート 100% `6.0 bpw` + `u8` スケール（`SNR 29.61 dB`、BF16 に対し事実上ロスレス）**。Mean KLD **`0.0896`**・Median KLD **`0.0407`**、`RTX PRO 4500 32GB` で Solo `122.0 tok/s`（Solo `20.37 GiB` / DFlash 2 込み `21.21 GiB`、`~10 GiB` 空き） |
| **Qwen3.8-Flash-Next** | `3.0` | `shift2` | `76 GiB` | `42.80 GiB` | 48–72 GB VRAM + 64 GB RAM | U 字配分 `[2.5, 3.5] bpw`、Engram 100% HostPinned RAM |
| **Qwen3.8-Flash-Next** | **`3.5`** | **`shift2`** | **`83 GiB`** | `49.83 GiB` | **72 GB VRAM (`RTX PRO 5000`) + 64 GB RAM** | U 字配分 `[3.0, 4.0] bpw`（`L0..3`/`L42..47` を `4.0 bpw` 保護）、Top-1 **`87.50%`**、**`279.8 tok/s`**（`16K→2K`）、Weight + MTP 全量 VRAM・Engram 100% HostPinned RAM |
| **Qwen4-35B-A3B（32 GB 高品質）** | **`5.0`** | **`u8` (`flist_v2`)** | 約 `62 GiB`* | `19.10 GiB` | **32 GB VRAM (`RTX PRO 4500 32GB` / `RTX 5090`)** | `26.033 dB` SNR、4K 時 `23.95 GiB` VRAM（`40/40` 全層常駐）、Mean KLD **`0.0797`**、Top-1 **`87.4%`**、`256K` FP16 / `512K` INT8 KV |
| **Qwen4-35B-A3B（16 GB ゼロスピル）** | **`3.0`** | **`u8` (`flist_v2`)** | 約 `55 GiB`* | `11.60 GiB` | **16 GB VRAM (`RTX 5070 Ti` / `5060 Ti 16GB`)** | `16.077 dB` SNR、`<= 20 GiB` GPU で Q8 Dense 自動有効（ベース `14.64 GiB` / `64K` INT8 KV 時 `15.27 GiB`、`40/40` ゼロスピル）、PPL **`15.530`**（BF16 `15.912`）、Mean KLD `0.228`、Top-1 `81.5%`、`82.4 tok/s`（`PRO 4500`） |

> \* `Qwen4-35B-A3B` では未変更の Engram シャード（`38.15 GiB`）が `--base` からハードリンクされるためディスク重複を抑制できます。**72 GB / 96 GB GPU（`RTX PRO 5000` / `PRO 6000`）** では **公式 FP8（`Qwen/Qwen4-35B-A3B-FP8`）** をそのまま利用するのが最速・最高効率です（再量子化不要、`34.86 GiB` VRAM、`1M` FP16 KV = `54.70 GiB`、Decode **`110.8 tok/s`**、PPL `15.805`、Mean KLD `0.0699`、Top-1 `87.8%`）。

---

## 2. `Inkling-2-Mini` の FLIST 量子化（16 GB VRAM 全層常駐）

未量子化の **BF16** チェックポイント（`orcarouter/Inkling-2-Mini-abliterated` 等、`53.49 GB`）を入力に指定してください（既量子化 19 GB NVFP4 パックは `--input` に渡さないでください）。

```bash
# 1. 未量子化 BF16 モデルを取得
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./Inkling-2-Mini-BF16

# 2. 推奨（32 GB VRAM 高品質）：FLIST-v2 4.0 bpw + 連続 u8 グループスケール
#    - 全エキスパート 100% 4.0 bpw、SNR 20.86 dB、Mean KLD 0.0910、Max KLD 1.462、Top-1 88.14%
#    - CUDA GPU (`--device cuda`) で約 8.2 分、RTX PRO 4500 32GB で Solo 161.5 tok/s
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-v2-4.0bpw \
  --bpw 4.0 --scale-mode u8 --beam 8 --device cuda

# 2b. 推奨（16 GB VRAM 収容）：ループ対応 FLIST 3.50 bpw
#    - 4 回ループする中間層 (L8..15) に 1.60× 重点配分 -> 4.0 bpw
#    - 入出力境界層 (L0, L23) に 1.25× 保護
#    - 1 回通過層 (L1..7, L16..22) は >= 3.0 bpw 下限保証（2.5 bpw 外れ値を排除）
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-loop350 \
  --bpw 3.5 --scale-mode shift2 --beam 8 --device cuda

# 2b. 軽量版（3.0 bpw、13 GiB パック）
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-3.0bpw \
  --bpw 3.0 --beam 8 --device cuda

# 3. 実行（flist_v1 / flist_v2 自動認識）＆ 72K–128K 崩壊ゼロ検証
leansonic --weights ./inkling2-flist-loop350 -p "日本の首都は？" -n 64
leansonic canary --weights ./inkling2-flist-loop350 --robust70k
```

### 32 GB カード（`RTX PRO 4500 32GB` / `RTX 5090`）での `4.0 bpw` vs `6.0 bpw` 使い分け指針

オリジナル NVFP4 → 無検閲化 BF16（`Inkling-2-Mini-abliterated`）→ FLIST v2 量子化の実測（**`RTX PRO 4500 Blackwell 32GB`**）から、以下の知見が得られています：

| プロファイル | MoE SNR | Pack 容量 | VRAM (Solo / DFlash 2) | 空き VRAM (32 GB) | Mean KLD | Median KLD | Solo 速度 (PRO 4500) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FLIST-v2 4.0 bpw`** | `20.86 dB` | `16 GiB` | `14.65 / 15.49 GiB` | `~16 GiB` (128K KV) | `0.0910` | `0.0455` | **`154.0–161.5 tok/s`** |
| **`FLIST-v2 6.0 bpw`** | **`29.61 dB`** | `22 GiB` | `20.37 / 21.21 GiB` | `~10 GiB` (64K–128K KV) | **`0.0896`** | **`0.0407`** | `117.6–122.0 tok/s` |

- **無検閲 BF16 の忠実再現を最優先するなら `6.0 bpw`（`--bpw 6.0 --scale-mode u8`）**: `SNR 29.61 dB`（重み RMS 誤差 `0.1%` 未満の事実上ロスレス、`Median KLD 0.0407`、約 `22 GiB` パック）で、DFlash 2 込みでも約 `10 GiB` の KV 空きを確保できます。
- **速度と 128K KV・マルチスロット余裕を重視するなら `4.0 bpw`（`--bpw 4.0 --scale-mode u8`）**: `6.0 bpw`（事実上ロスレス下限）との Mean KLD 差はわずか `0.0014`（`0.0910` vs `0.0896`）に収束しつつ、**Solo `161.5 tok/s`（`+32%` 高速）** と **約 `16 GiB` の空き VRAM** を確保できます。なお、オリジナル（非無検閲）BF16 基準に対する残り `~0.089` の KLD は量子化誤差ではなく無検閲化モデル自体の差分フロアです。

---

## 3. `Qwen3.8-Flash-Next` の FLIST 量子化（Weight+MTP VRAM / Engram 100% RAM）

`Qwen3.8-Flash-Next` では、公式 BF16 ソース（`--input`）に加えて dense / attention / MTP / Engram 重みを引き継ぐベースディレクトリ（`--base`）を指定します。

```bash
# 1. 推奨（83 GiB パック、Top-1 87.50%、Weight+MTP VRAM + Engram HostPinned RAM）
#    - U 字配分 [3.0, 3.5, 4.0] bpw（L0..3・L42..47 を 4.0 bpw 保護）
#    - CUDA GPU (`--device cuda`) で約 49 分、CPU と SHA-256 ビット完全一致
leansonic quantize-flist \
  --input  ./Qwen3.8-Flash-Next-BF16 \
  --base   ./Qwen3.8-Flash-Next-q4-base \
  --output ./qwen38-flist-3.5bpw \
  --bpw 3.5 --beam 8 --device cuda

# 1b. 軽量版（76 GiB パック、MoE 42.80 GiB VRAM）
leansonic quantize-flist \
  --input  ./Qwen3.8-Flash-Next-BF16 \
  --base   ./Qwen3.8-Flash-Next-q4-base \
  --output ./qwen38-flist-3.0bpw \
  --bpw 3.0 --beam 8 --device cuda

# 2. Engram 100% HostPinned RAM（v1.9.4 以降の既定）＋ 投機的 MTP で実行
leansonic --weights ./qwen38-flist-3.5bpw --spec auto -p "Blackwell Tensor Core について解説して" -n 256
```

---

## 3b. `Qwen4-35B-A3B` の FLIST 量子化（32 GB `5.0 bpw` / 16 GB ゼロスピル `3.0 bpw`）

`Qwen4-35B-A3B`（40 層、256 エキスパート、`D = 2048`、`moe_inter = 512`、`38.15 GiB` PLE Engram）では、公式 BF16 ディレクトリを `--input` と `--base` の両方に指定します（未変更の Engram シャードは自動でハードリンクされます）：

```bash
# 1. 32 GB GPU 向け（RTX PRO 4500 32GB / RTX 5090）: FLIST-v2 5.0 bpw
#    - MoE 19.10 GiB、SNR 26.033 dB、4K 時 23.95 GiB VRAM（40/40 常駐、256K FP16 / 512K INT8 KV）
#    - Mean KLD 0.0797、PPL 16.771、Top-1 87.4%
leansonic quantize-flist \
  --input  ./Qwen4-35B-A3B-BF16 \
  --base   ./Qwen4-35B-A3B-BF16 \
  --output ./qwen4-35b-a3b-flist-5bpw \
  --bpw 5.0 --scale-mode u8 --beam 16 --cd-iters 2 --max-layers 40 --device cuda

# 2. 16 GB ゼロスピル向け（RTX 5070 Ti / RTX 5060 Ti 16GB）: FLIST-v2 3.0 bpw
#    - MoE 11.60 GiB、SNR 16.077 dB、<=20 GiB GPU で Q8 Dense 自動有効（ベース 14.64 GiB / 64K INT8 KV 時 15.27 GiB）
#    - PPL 15.530（BF16 15.912）、Mean KLD 0.228、Top-1 81.5%、82.4 tok/s（PRO 4500）
leansonic quantize-flist \
  --input  ./Qwen4-35B-A3B-BF16 \
  --base   ./Qwen4-35B-A3B-BF16 \
  --output ./qwen4-35b-a3b-flist-3bpw \
  --bpw 3.0 --scale-mode u8 --beam 16 --cd-iters 2 --max-layers 40 --device cuda

# 3. BF16 リファレンスを 1 回生成して KLD / PPL を検証
leansonic eval-kld --weights ./Qwen4-35B-A3B-BF16 --build-ref ./qwen4_35b_bf16.ref
leansonic eval-kld --weights ./qwen4-35b-a3b-flist-5bpw --ref ./qwen4_35b_bf16.ref
leansonic eval-kld --weights ./qwen4-35b-a3b-flist-3bpw --ref ./qwen4_35b_bf16.ref
```

> **72 GB / 96 GB GPU（`RTX PRO 5000` / `PRO 6000`）**: FLIST 再量子化は不要です。公式 FP8（`Qwen/Qwen4-35B-A3B-FP8`）をそのまま利用してください（`34.86 GiB` VRAM、`1M` FP16 KV、Decode `110.8 tok/s`、PPL `15.805`、Mean KLD `0.0699`）。

---

## 4. CLI オプションと品質検証

```text
leansonic quantize-flist \
  --input  <bf16_dir> \
  [--base  <base_dir>] \
  --output <out_dir> \
  [--bpw   2.5|3.0|3.25|3.5|4.0|5.0|6.0] \
  [--scale-mode u8|shift2] \
  [--beam  8|16] \
  [--cd-iters 0|2|4] \
  [--device auto|cuda|cpu] \
  [--max-layers N] \
  [--threads N]
```

- **KLD / Top-1 品質検証**:
  ```bash
  leansonic eval-kld --weights <flist_dir> --ref <bf16_reference.kld>
  ```
- **決定論性**: 量子化完了時に `avg_bpw`・`snr_db`・`total_moe_bytes`・`sha256` を記録した `flist_manifest.json` を出力します。`--device cuda` と `--device cpu` の出力は `SHA-256` レベルで完全に一致します。

---

## v1.11.0 全面対決ベンチマーク（RTX PRO 5000 72GB & RTX PRO 4500 32GB）

### Qwen3.8-Flash-Next（`16K → 2K`, RTX PRO 5000 72GB, Engram 100% HostPinned THP）

| エンジン / パック | サイズ / VRAM | 16K Prefill | 2K Decode (`--spec auto`) | 品質（16行 / 176行 Mean KLD & Top-1） |
| :--- | :---: | :---: | :---: | :---: |
| **LeanSonic `v1.11.0` `FLIST 3.5 bpw`** | `~36.9 GiB` VRAM | **`5,100+ tok/s`**（Basalt 比 `+397 tok/s`） | **`300.8 – 311.3 tok/s`** (`B=8: 24.0 ms`) | `0.1014` (`87.5%`) / `FLIST-v2` ハイブリッド `u8`: `18.13 dB` SNR（v1 比 `+1.2 dB`） |
| **LeanSonic `v1.11.0` `Z24`** | `~56.7 GiB` VRAM | **`8,018 tok/s`** (solo) / **`6,888 tok/s`** (`spec`, `+580`) | `180–221.7 tok/s` (`B=8: 26.6 ms`) | **`0.0826` (`93.75%`) / `0.1209` (`87.50%`, `154/176`)** |
| Basalt `main` (`81a624d`, `IQ3_S`) | `51.3 GiB` | `4,703 ± 92 tok/s` | `186` (prose) / `217` (conv) / `369` (struct) | `0.0885` (`87.50%`, 16行) |
| Strata (`IQ3_S`) | `~81 GiB` | `3,401 tok/s` | `141.3 tok/s` | — |

### Inkling-2-Mini DFlash 2 CSR 重み再利用 `dp4a` Verify（`RTX PRO 4500 32GB`, `0-ULP`）

| パック | Solo Decode | DFlash 2 (`v1.9.10`) | DFlash 2 (`v1.10.0`) | **DFlash 2 `K=5` (`v1.11.0`)** | `v1.9.10` 比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FLIST-v2 4.0 bpw`（32 GB HQ） | `161.5 tok/s` | `119.7 tok/s` | `164.5 tok/s` | **`208.4 tok/s`**（Solo 比 **`+29.0%`**） | **`+74.1%`** |
| `FLIST-v2 6.0 bpw`（32 GB ニアロスレス） | `122.0 tok/s` | `109.4 tok/s` | `135.8 tok/s` | **`148.2 tok/s`**（Solo 比 **`+21.5%`**） | **`+35.5%`** |
| `FLIST-v1 3.5 bpw`（Loop-Aware 16 GB） | `167.2 tok/s` | `146.3 tok/s` | `172.6 tok/s` | **`181.6 tok/s`**（Solo 比 **`+8.6%`**） | **`+24.1%`** |
