# LeanSonic

次世代ハイブリッド線形/疎 MoE ＆ Looped LLM（**`Qwen4-35B-A3B`**・**`Inkling-2-Mini`**・**`Qwen3.8-Flash-Next`**）を対象とした、**Lean 4 形式検証済み・NVIDIA Blackwell 専用ミニマム Rust 推論エンジン ＆ 人間レビュー不要の自律最適化パイプライン**。

**[English](./README.md)** | [日本語ドキュメント](./README.ja.md) | **[最新リリース (`v2.19.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v2.19.0)** | **[全リリース履歴索引](./docs/releases/INDEX.ja.md)** | **[カーネル＆アーキテクチャ逆引き地図](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## 最新 Blackwell 実測ベンチマーク（`v2.19.0`, `sm_120a`）

同一セッション往復 `ABBA` 反復・`compute-sanitizer --padding 65536`（`0 errors`）・`2,158` 本の Lean 4 定理（`0 sorry`・独自公理 `0`）・貪欲デコード **`100% 0-ULP` 完全一致**（`Solo == MTP == DFlash2 == C=1..32 == --engram-ssd`）で検証済みです。
詳細レシート：**[Rival Watch `v2.16.0` vs `Basalt v0.7.1`](./docs/benchmarks/rival_basalt_v071_qwen4_20261207_v2160.md)** • **[`MTP 1207` ABBA (`v2.18.1`)](./docs/benchmarks/qwen4_mtp_1207_abba_20261207.md)** • **[16 GB `RTX 5070 Ti` 実用上限評価 (`v2.19.0`)](./docs/benchmarks/qwen4_16gb_ceiling_562_563_20261207.md)** • **[3 モデル Roofline](./docs/benchmarks/pro5000_3model_16k_2k_step5.md)**。

### 1. ワークステーション帯（`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell）

| モデル ＆ プロファイル | VRAM 常駐量（＋ Engram） | `16K` / `64K` Prefill (`tok/s`) | Solo Decode (`B=1`, `tok/s`) | 投機 `C=1` (`tok/s`) | 並列 `C=4 / 8 / 32` (`tok/s`) | 最大コンテキスト (`--kv nvfp4`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B NVFP4` (`v2.16〜2.19`) ★** | **`20.09〜22.5 GiB`**（＋ `20.3 GiB` RAM または **`0.25 GiB` SSD**） | **`23,767.9` / `22,349.3`**（`FP16`: **`23,218.9` / `21,721.3` 1位**） | **`275.7`（1位・Basalt比 `+6.4%`）** | **`875〜920`** (`DFlash2`) / **`+7.6%` (`MTP 1207`)** | **`1,960.7` / `2,600.8` / `3,841.3`**（1位・`+39.1%`） | **`1M` を `28.57 GiB` VRAM**（`32 GB` GPU） |
| **`Inkling-2-Mini`（公式 `NVFP4`）** | **`18.38 GiB`**（Engram なし・`48` 回ループ層） | **`15,881.0`** / — | `194.2` | `713.2` (`DFlash2`) | `402.4`（`16 GB` `C=8`） | `512K`（`BasinKV`） |
| **`Qwen3.8-Flash-Next`（`FLIST 3.5 bpw`）** | **`約 40.0 GiB`**（＋ `27.6 GiB` `HostPinned` Engram） | `8,080.3` / — | `161.5` | `432.2` (`MTP+Suffix`) | — | `256K+`（`NVFP4` KV） |

### 2. 実機 16 GB コンシューマー帯（`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v2.19.0`）

**In-Place NVFP4 QSA KV（`5,760 B/tok`・FP16 比 `-71.9%`）**・**BasinKV（Hot Basin `11.25 MiB/slot`）**・**StateTier INT8（待機 GDN `-74.22%`）**・**Engram NVMe SSD `O_DIRECT`（`--engram-ssd`：RAM `20.3〜38.1 GiB` 解放・Decode `-0.3%` / 32.7K Prefill `-4.3%`）** を統合し、実機 `RTX 5070 Ti 16 GB` 上で実用上限を実測しました：

![RTX 5070 Ti 16GB 実用上限評価インフォグラフィック](./docs/benchmarks/rtx5070ti_16gb_ceiling_v2190.svg)

| 主メモリ | Engram RAM 常駐 | Engram NVMe SSD (`--engram-ssd`) | 推奨並列構成（`512K` / `1M`） | 実機 `RTX 5070 Ti` 速度（`Qwen4 NVFP4`） |
| :---: | :---: | :---: | :--- | :--- |
| **32 GB** | OOM / Swap (`33.2 > 32 GB`) | **`18.5 GiB` KV → 最大 `~3.2M tok`** | **`512K × 4 = 2M`**（KV `11.25 GiB`・スワップゼロ） | **`60.3 tok/s`**（`2K`/`16K` Solo・`0-ULP`） |
| **64 GB** | `30.2 GiB` KV → `~5.4M tok` | **`50.5 GiB` KV → 最大 `~9.0M tok`** | **`1M × 8 = 8M`** / **`512K × 16 = 8M`** | **`56.7 tok/s`**（`64K` Solo・低下 `-6.0%`） |
| **96 GB** | `62.2 GiB` KV → `~11.1M tok` | **`82.5 GiB` KV → 最大 `~14.6M tok`** | **`1M × 10 = 10M`** (RAM) / **`1M × 14`** (SSD) | **`148.6 tok/s`**（`C=4`・`37.1 tok/s/slot`） |
| **128 GB** | `94.2 GiB` KV → `~16.8M tok` | **`114.5 GiB` KV → 最大 `~20.3M tok`** | **`1M × 16 = 16M`** (RAM) / **`1M × 20`** (SSD) | **`219.5 tok/s`**（`C=8`・`27.4 tok/s/slot`） |

---

## なぜ `LeanSonic` なのか？

1. **Blackwell（`sm_120`）の「性能の崖」と潜在バグを Lean 4 で構造排除**: `64 KiB → 100 KiB` の離散 SMEM カーブアウト境界超過による L1 キャッシュ激減（`64 → 28 KiB`）、`union Smem` 生存期間エイリアス、レジスタスピル（`STACK > 0`）、`O_DIRECT` 境界超過、ループ層で増幅する `1-ULP` 誤差を **Lean 4 形式仕様（`spec/`・`2,158` 定理・`0 sorry`・独自公理 `0`）** で事前証明し、Rust / CUDA ヘッダを一方向生成します。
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
  --kv nvfp4 --spec auto -p "Rustで非再帰クイックソートを実装してください。" --max-tokens 256
./target/release/leansonic bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto --tokens synth:16384 --gen 2048 --repeat 3

# 3. OpenAI API 互換 HTTP + SSE サーバ起動（16 GB GPU / 32〜64 GB RAM では `--engram-ssd --basin-kv` を追加）
./target/release/leansonic serve --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto --host 127.0.0.1 --port 8080
```

SSE ストリーミング呼び出しおよび品質・影響範囲検証サブコマンド（`canary`, `eval-kld`, `multiseq`, `impact`）：

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":64,"stream":true}'

# 128K 長文 Needle 検証、BF16 参照に対する Teacher-Forced KLD 監査、Lean 4 カーネル逆引き
./target/release/leansonic canary --weights "$MODEL_DIR" --long
./target/release/leansonic eval-kld --weights "$MODEL_DIR" --ref "$REF_KLD" --q4-mode prefill-all
./target/release/leansonic impact --trace-kernel q4_pf_moe_nvfp4_up_w4a4_bm64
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
leansonic init-config --preset 16gb-qwen4 --output leansonic.json

# config.json で起動（32/64 GB RAM では `--engram-ssd` 推奨）＆ SHA-256 レシート出力
leansonic --config leansonic.json --engram-ssd serve
leansonic dump-config --config leansonic.json
```

- **16 GB（RTX 5070 Ti）チューニング済み・簡体字防止済み JSON**: サーバー設定 [`docs/configs/qwen4_16gb_rtx5070ti_server.json`](./docs/configs/qwen4_16gb_rtx5070ti_server.json) ＆ 日本語・簡体字防止プロファイル [`docs/configs/qwen4_16gb_rtx5070ti_jp_no_simplified.json`](./docs/configs/qwen4_16gb_rtx5070ti_jp_no_simplified.json)
- **パラメータリファレンス ＆ 移行ガイド**: [`docs/CONFIG_REFERENCE.md`](./docs/CONFIG_REFERENCE.md) • [`docs/MIGRATION_v2.ja.md`](./docs/MIGRATION_v2.ja.md)（[English](./docs/MIGRATION_v2.md)）

---

## 三層ハイブリッド構成 ＆ 5 段階の機械的マージゲート

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 第1層: Lean 4 形式仕様・不変条件証明・定数コード生成 (`spec/`)               │
│  • 36 モジュール計 2,158 定理（`0 sorry`・独自公理 `0`）                     │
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

全リリース履歴（`v0.1.0`〜`v2.19.0`）：**[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.ja.md`](./docs/releases/INDEX.ja.md)**（[English Index](./docs/releases/INDEX.md)）。

| リリース | 日時 (UTC) | ハイライト | レシート / Tag |
| :--- | :---: | :--- | :---: |
| **`v2.19.0`** | `2026-12-07` | **16 GB Blackwell 実用上限評価（`#562` + `#563`）**: 変換ゼロ `Nvfp4QsaBasinStore`（`5,760 B/tok`・Hot Basin `11.25 MiB/slot`）＋ `--engram-ssd` NVMe `O_DIRECT` 並列 `pread`（RAM `-20.3〜38.1 GiB`・Decode `-0.3%` / 32.7K Prefill `-4.3%`・`0-ULP`・`memcheck 0 errors`）。実機 **`RTX 5070 Ti 16 GB`** で `60.3 tok/s` (`16K`)・`56.7 tok/s` (`64K`)・`148.6` (`C=4`)・`219.5 tok/s` (`C=8`) 実測＋ `16gb-qwen4` ＆ 簡体字防止設定同梱 | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.19.0) / [Receipt](./docs/benchmarks/qwen4_16gb_ceiling_562_563_20261207.md) |
| **`v2.18.1`** | `2026-12-07` | **公式 `Qwen4-35B-A3B` MTP `1207` (`b5e5f103d0`) 検証（`#559`）**: N=5 往復 `ABBA` で旧 `1203` ＆ `DFlash 2` と対決 — 5 分野平均 **`+7.56%`**・`struct_json +20.84%`・`long_16k +8.91%`（`DFlash 2` 超え）、`0-ULP` 完全一致・`memcheck 0 errors` | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.18.1) / [Receipt](./docs/benchmarks/qwen4_mtp_1207_abba_20261207.md) |
| **`v2.18.0`** | `2026-12-07` | **StateTier（`arXiv:2612.07603`, `#554`）**: 実行中厳密・待機中 value 軸 `INT8` 圧縮（GDN 容量 `-74.22%` / 待機スロット `3.879×`・VRAM 復元 `0.0478 ms/slot`・`16K` マルチターン **`20.47×`** 高速化・`REG:20 STACK:0`・`memcheck 0 errors`） | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.18.0) |
| **`v2.17.0`** | `2026-12-07` | **In-Place NVFP4 QSA Sparse KV（`#543`）**: `5,760 B/tok`（INT8 比 `-44.2%` / FP16 比 `-71.9%`）、`32 GB` GPU で **`1M` コンテキストを `28.57 GiB` VRAM** に収容、`128K` Needle `2/2 PASS`、`Solo == MTP == DFlash2` `0-ULP`、`memcheck 0 errors` | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.17.0) |
| **`v2.16.0`** | `2026-12-07` | **`Qwen4` 逆転ウェーブ（`#530`〜`#534`, `v2.12.0` → `v2.16.0`）**: `W8A8` Stream-K / `W4A4` 1-Term Prefill（**`23,767.9 tok/s` `16K` / `22,349.3` `64K`**）、並列 `C=32` `DFlash 2`（**`3,841.3 tok/s`**・`Basalt v0.7.1` 比 `+39.1%`）、Rollback-Free Weaver Tree、`TAPS`/`CurveK`、`16 GB` Bevy Runahead（`C=4` `2.36×`） | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.16.0) / [Receipt](./docs/benchmarks/rival_basalt_v071_qwen4_20261207_v2160.md) |

---

## コントリビューション・バージョニング・謝辞

- **開発ガイド ＆ AI エージェントスキル**: ローカル 5 段階ゲート検証と `sm_120` 資源則は **[CONTRIBUTING.md](./CONTRIBUTING.md)** を、自律エージェント用ワークスペーススキルは **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** を参照してください。
- **バージョン番号ポリシー（`vX.Y.Z`）**: **メジャー（`X`）**＝Lean 形式仕様・信頼コアの変更または新規 LLM 系統対応、**マイナー（`Y`）**＝AI 自律改善マイルストーン統合、**パッチ（`Z`）**＝個別 PR・環境整備スナップショット。
- **謝辞・クレジット**: `Qwen3.8` のハイブリッド投機デコード・サイドストリーム Engram オーバーラップ・広幅 Prefill は MIT ライセンスの **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** および **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)** の知見に学びクリーンルームで再実装したものです（詳細と Lean 4 証明範囲は **[CREDITS.md](./CREDITS.md)** を参照）。
- **ライセンス**: MIT License — **[LICENSE](./LICENSE)** を参照してください。
