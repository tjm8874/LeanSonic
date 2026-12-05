# LeanSonic

次世代ハイブリッドMoE LLM（**`Inkling-2-mini` → `Future Inkling-2-Flash??`** および **`Qwen3.8-Flash-Next` → `Future Qwen4`**）を対象とした、**Lean 4形式検証済み・NVIDIA Blackwell専用ミニマムRust推論エンジン ＆ 人間レビュー不要の自律最適化パイプライン**。

**[English](./README.md)** | [日本語ドキュメント](./README.ja.md)

---

## なぜ `LeanSonic` なのか？

従来のLLM推論エンジン開発とAI自律最適化には、2つの本質的な壁がありました。
1. **手書きCUDA最適化における「性能の崖」と潜在バグ**: NVIDIA Blackwell（`sm_120`）では、`64 KiB → 100 KiB` の離散Shared Memoryカーブアウト境界を1バイトでも超えるとL1キャッシュが `64 KiB` から `28 KiB` に激減します。さらに `union Smem` のステージ生存期間エイリアス、レジスタスピル（`STACK > 0`）、48回ループ層で増幅する `1-ULP` のリダクション順序ズレなどが頻繁に発生します。
2. **人間レビューを外した際の「AIによるテスト改ざん（Reward Hacking）」とセキュリティ境界**: 自律エージェントに無制約でPRを作らせると、証明に `sorry` を混ぜたりKLD許容値を緩めてCIを通そうとするほか、公開リポジトリの外部PRやIssue経由でSelf-hosted GPUランナーが乗っ取られるリスクが生じます。

**`LeanSonic`** は、ターゲットを大胆に絞り込んだ**三層ハイブリッド構成**と**凍結信頼コア（Immutable Trust Core）**によって、これらを構造的に解決します。

* **対象GPU**: **NVIDIA Blackwell（`sm_120` / `sm_100`）専用**（旧世代互換の分岐コードを完全排除）。
* **対象LLM系統（次世代本命の2系統を5つの共通プリミティブに統合）**:
  * **`Inkling-2-mini` → `Future Inkling-2-Flash??`**: 物理 `24` 層の重みを `48` 回訪問する **Looped Transformer**（Prelude `6` + Loop Core `12×3` + Coda `6`）、`12` Full Attention + `36` SWA（`window = 1024`）、`128` experts（`top-8`）、`NVFP4` / `MXFP8` / `Q8` Planar SoA、`W = 16` ハイブリッド投機デコード。
  * **`Qwen3.8-Flash-Next` → `Future Qwen4`**: `3:1` マクロブロック（`3×` **Gated DeltaNet** 線形リカレント層 + `1×` **Qwen Sparse Attention** マイクロブロック選択層）、**4分岐 Gated Residual (GR)**、`512` experts（`top-10`）+ Shared Expert、および **51B `Engram`（N-gram埋め込みテーブル）**のHost RAM非同期プリフェッチ。
* **サードパーティ依存ゼロのミニマムRust構成**: `leansonic-core`・`leansonic-tuner`・`leansonic-cli` はすべてRust標準ライブラリのみで実装されており、ビルドが高速でサプライチェーン攻撃面も最小化されています。

### なぜ Lean の定義から始まる構成なのか（設計者の動機・欲望）

> **「人間は Lean の定義だけ（メジャーリリース番号相当）参加し、あとは AI が自動で改善する（マイナーリリース番号相当）形態にしました。トークンの続く限り自動で改善できるように。人間はこの改善ループに Issue を投げ込むだけにしたかった。」**
>
> すべての起点に Lean 4 の形式仕様（凍結信頼コア）を置いている理由は、単なる安全性の追求だけではありません。人間がコードレビューや細かい退行確認から解放され、**「やりたいことの Issue を投げ込めば、あとは AI エージェント群がトークンの続く限り勝手に高速化・検証・マージを回し続ける」** という理想の自律開発ループを実現するために、人間が握るべき境界線を Lean の定義だけに絞り込んでいます。

---

## 三層ハイブリッド・アーキテクチャ

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 第1層: Lean 4 形式仕様・不変条件証明・定数コード生成 (`spec/`)               │
│  • `sm_120` 離散資源則: {0,8,16,32,64,100} KiB Carveout と 65,536 レジスタ枠 │
│  • `union Smem` ステージ生存期間非重複（エイリアス根絶）＆ 128B TMA整列証明  │
│  • 全16コード NVFP4 (`E2M1`) -> `2x int8` 無損失 `__byte_perm` LUT 定理      │
│  • 非結合的 IEEE-754 加算のもとでの SIMT <-> `16Bx2` MMA `0-ULP` 完全一致証明│
│  • `lake exe leansonic-gen` により `generated_spec.rs` と `.cuh` を一方向生成│
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 第2層: 離散崖プルーナ ＆ Whole-Model Roofline 探索 (`leansonic-tuner`)       │
│  • L1枯渇カーブアウト、スピル危険構成、広幅クラスタ端数アイドルを事前枝刈り  │
│  • モデル全体のアルゴリズム帯域天井（Prefill / Decode / Speculative）で順位付│
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 第3層: ミニマムRustランタイム ＆ Blackwell PTXテンプレート (`crates/`,`kernels/`)
│  • `VisitBytecode`     : 48-visit Looped と 3:1 GDN/QSA + 4分岐GR を単一実行 │
│  • `HybridSlotPool`    : 64整列KV/SWAリング + `C*(1+W)` O(1) GDN投機ロールバック
│  • `attn_blocklist_tc` : 22-bit (`hi+lo/2048`) FP16 TC Split-KV (Full/SWA/QSA)│
│  • `moe_dual_regime`   : `REG:64` SIMT (<128 pairs) <-> `2xE2M1` MMA (>=128) │
│  • `Async HtoD`        : Spilled Expert と 51B Engram 共通の Late-Wait 転送  │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 人間レビューに頼らない「5段階の機械的マージゲート」

公開GitHubリポジトリ上で **`Issue → PR → マージ → リリース`** を人間レビューなしで安全に自律運用するため、リポジトリを**凍結コア（人間オーナーのみ変更可）**と**自律変更領域（AIエージェント変更可）**に物理分離しています。

| ゲート | 実行環境 | 検証スクリプト / ツール | 機械的に強制される合格条件 |
| :--- | :--- | :--- | :--- |
| **Gate 0** | GitHub CPU | `ci/check_immutable_core.py` | `Axioms.lean`・`ci/`・`.github/`・`CODEOWNERS`・`benches/goldens/` への変更を自動PRから完全ブロック（テスト・公理改ざん防止）。 |
| **Gate 1** | GitHub CPU | `lake build` + `ci/check_lean_axioms.py` | 全定理で `sorry`・`sorryAx`・`native_decide`・独自 `axiom` がゼロであることをLeanカーネル環境で検査し、生成 `.rs`/`.cuh` との差分ゼロを強制。 |
| **Gate 2** | CPU / CUDA | `ci/audit_sass.py` + `clippy -D warnings` | `STACK: 0`（スピルゼロ）、ホットループ内 `CALL.REL.NOINC` ゼロ、8-bitスカラ `LDG` ゼロ、Rust `fmt`/`clippy` 警告ゼロ。 |
| **Gate 3** | CPU & GPU | `leansonic verify-parity` | **4大 `0-ULP` 完全ビット一致検査**（① `C=1` vs `C=64` 2レジームMoE、② 72GB常駐 vs 16GB Spilled退避モード、③ Qwen3.8 `Engram` チャンク境界＆投機ロールバック、④ `-p` vs `serve`）。 |
| **Gate 4** | Ephemeral Blackwell | `ci/abba_stat_gate.py` | 同一セッション交互反復（`ABBA × N`）のペアード・ブートストラップ95%信頼区間による統計的非退行・高速化判定（※Forkからの外部PRでは絶対起動しない隔離設計）。 |
| **Gate 5** | Merge Queue | `.github/workflows/autonomous_loop.yml` | 直列Merge Queue通過後の自動マージ、および `v*` タグでの検証済みバイナリ同梱 GitHub Release 自動発行。 |

---

## 統一 Self-Documented `config.json`（`v2.0.0`, Issue `#410`）

LeanSonic `v2.0.0` では、分散していた CLI 引数と `LEANSONIC_*` 環境変数を **Lean 4 形式検証済みの Self-Documented `config.json`**（`schema_version: "2.0"`・外部依存ゼロ）へ統一しました。全パラメータに `Description` / `Range` / `Default` / `Setting` を持たせ、タイポ修正候補つきの厳格バリデーションと Lean 証明済みの優先順位（`CLI > config.json > Default`）を強制します。

```bash
# GPU / モデル別の推奨 Self-Documented config.json を生成 (16gb-inkling | 32gb-inkling | 72gb-qwen38)
leansonic init-config --preset 16gb-inkling --output leansonic.json

# config.json を指定して起動（CLI 明示フラグが最優先）
leansonic --config leansonic.json serve

# 解決済み Effective Config JSON と決定論的 SHA-256 レシートを出力
leansonic dump-config --config leansonic.json
```

- **Lean 4 自動生成パラメータリファレンス:** [`docs/CONFIG_REFERENCE.md`](./docs/CONFIG_REFERENCE.md)
- **v1.x → v2.0.0 移行ガイド ＆ 全 `LEANSONIC_*` 変数一覧:** [`docs/MIGRATION_v2.ja.md`](./docs/MIGRATION_v2.ja.md)（[English](./docs/MIGRATION_v2.md)）

---

## モデルの準備方法

VRAM 容量別の推奨パック・テキスト専用軽量化・FLIST `3.0 bpw` 量子化・ドラフター配置・トラブルシューティングの全手順は **[docs/MODEL_PREPARATION.ja.md](./docs/MODEL_PREPARATION.ja.md)**（[English Guide](./docs/MODEL_PREPARATION.md)）にまとめています。

| モデル / ドラフター | 公式 Hugging Face URL | 形式 / 用途 | 推奨 VRAM |
| :--- | :--- | :--- | :---: |
| **Qwen4-35B-A3B-FP8（公式）** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | OCP FP8 E4M3fn MoE + BF16 Dense + FP8 PLE Engram（`40/40` VRAM・72 GB で `1M` FP16 KV） | 48 〜 96 GB |
| **Qwen4-35B-A3B-NVFP4** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ModelOpt NVFP4（`4`-bit E2M1 + E4M3fn 16要素スケール、`21.8 GiB` VRAM） | 24 〜 32 GB+ |
| **Qwen4-35B-A3B（未量子化 BF16）** | https://huggingface.co/Qwen/Qwen4-35B-A3B | フル BF16（`leansonic quantize-flist` → 32 GB `5.0 bpw` / 16 GB ゼロスピル `3.0 bpw` 生成用） | 16 GB+（FLIST 後） |
| **Qwen4-35B-A3B-Dflash2** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5 層ブロック拡散ドラフター（`--drafter <dir>` / `CurveK` `--spec auto` 対応） | +0.8 GB |
| **Inkling-2-Mini（公式）** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16（`tiktoken/`・DSpark `mtp.safetensors` 同梱） | 24 〜 32 GB+ |
| **Inkling-2-Mini（未量子化 BF16）** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | フル BF16（`leansonic quantize-flist` → `13 GB` FLIST 生成用） | 16 GB+（FLIST 後） |
| **Inkling-2-Mini DFlash 2** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5 層ブロック拡散ドラフター（`LEANSONIC_DFLASH2_DIR`） | +1 GB |
| **Qwen3.8-Flash-Next（公式）** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | フル BF16（`leansonic quantize-flist --base` → `76 GiB` FLIST 生成用） | 48 〜 72 GB+ |

```bash
# 最短手順: Inkling-2-Mini FLIST 3.0 bpw（16 GB ゼロスピル）
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./weights/Inkling-2-Mini-BF16
leansonic quantize-flist --input ./weights/Inkling-2-Mini-BF16 --output ./weights/Inkling-2-Mini-flist-3.0bpw --bpw 3.0 --beam 8
leansonic --weights ./weights/Inkling-2-Mini-flist-3.0bpw -p "What is the capital of Japan?" --max-tokens 64

# 最短手順: Qwen3.8-Flash-Next FLIST 3.0 bpw（76 GiB・MoE 42.8 GiB VRAM）
leansonic quantize-flist --input ./weights/Qwen3.8-Flash-Next-BF16 --base ./weights/Qwen3.8-Flash-Next-q4-base --output ./weights/qwen38-flist-3.0bpw --bpw 3.0
```

---

## クイックスタート

### 1. Rustミニマムエンジンのビルドと検証（外部クレート依存ゼロ）

```bash
git clone https://github.com/tjm8874/LeanSonic.git
cd LeanSonic

# 全ワークスペース単体テストの実行
cargo test --workspace

# Lean 4で検証された SM120 / ハイブリッド状態プール定数の確認
cargo run --release -p leansonic-cli -- info

# Inkling-2-Mini (24層->48 visit) と Qwen3.8-Flash-Next (3:1 GDN+QSA+Engram) のスケジュール検証
cargo run --release -p leansonic-cli -- schedules

# Gate 3: 48-visit Looped MoE (C=1 vs C=64) および `-p` vs `serve` の 0-ULP 完全ビット一致検証
cargo run --release -p leansonic-cli -- verify-parity

# 単発プロンプト実行 (`-p` / `--prompt`) — 標準出力ストリームまたは `--json` 構造化出力
cargo run --release -p leansonic-cli -- -p "Explain Looped Transformers on Blackwell" --max-tokens 16
cargo run --release -p leansonic-cli -- -p "Hello Qwen4 hybrid GDN+QSA" --model qwen3.8-flash-next --max-tokens 12 --json

# OpenAI API 互換 HTTP / SSE サーバ起動 (`serve`, 外部クレート依存ゼロ)
cargo run --release -p leansonic-cli -- serve --host 127.0.0.1 --port 8080 --model inkling-2-mini

# 第2層チューナ: Blackwell RTX PRO 5000 での離散崖枝刈り＆理論ストリーミング天井試算
cargo run --release -p leansonic-cli -- tune
```

Inkling はモデルの読み込み時に、入力を何トークンずつ処理するかを決めます。GPU に置く expert の重みを先に決め、作業領域とローカル KV キャッシュに使える空き容量に応じて、64、128、256、512、1,024 トークンから選びます。選択結果は起動ログの `Prefill chunk` に表示されます。作業領域を最小にするには `LEANSONIC_PREFILL_CHUNK=64` を指定してください。他の候補値を指定すると自動選択の上限になります。従来の cubin では 64 トークンで処理します。

`-p` と `bench` では入力の長さに合わせて作業領域を確保します。たとえば65トークンの入力なら上限は128トークンです。HTTPサーバーは起動後にさまざまな長さのリクエストを受けるため、GPUの空き容量に応じて選びます。どのモードでも、`LEANSONIC_PREFILL_CHUNK` を指定すれば、その値が上限になります。

Inkling の KV キャッシュは既定で FP16 です。`LEANSONIC_KV=int8` を指定すると全文脈（global）4層を INT8（行 × KV ヘッドごとに FP32 スケール）で保持し、`LEANSONIC_KV=int8-all` ではスライディングウィンドウのリングも INT8 にします。GPU メモリが 16.5 GiB 以下の環境で、`LEANSONIC_KV` を指定せずに 8,192 トークン（CLI の既定値）を超える文脈長を使うと、自動で `int8` になります。FP16 の global KV が常駐 expert 層を追い出すのを避けるためで、起動ログには `int8 (auto, ...)` と表示されます。FP16 のままにするには `LEANSONIC_KV=fp16` を指定してください。

#### Inkling のテキスト推論用モデルを作る

テキスト推論だけに使う場合は、画像エンコーダーを除いてモデルファイルを小さくできます。言語モデルの重みは元の精度で保存します。変換には Python 3.9 以降と、出力用に約19 GBの空き容量が必要です。

```bash
src=/path/to/official/Inkling-2-Mini
dst=inkling-text
shard=model-00001-of-00001.safetensors
mkdir "$dst" && python3 tools/pack_inkling_text.py "$src/$shard" "$dst/$shard" && cp -R "$src/tiktoken" "$dst/"
```

作成したディレクトリを `--weights` に指定します。DSpark を使う場合は、公式モデルの `mtp.safetensors` も同じディレクトリにコピーしてください。画像入力には元のチェックポイントが必要です。

公式モデルでは、変換コマンドに `--prepack-head` を加えると、さらに436,576,496バイト小さくなります。このオプションはCargoを使い、通常は起動時に計算する出力層のQ8重みとFP32スケールをCPUで事前に保存します。読み込みにはこの形式に対応したLeanSonicが必要です。他のエンジンで使う場合や量子化をやり直す場合に備えて、元のBF16重みも保管してください。

Attentionの176個の重みも事前変換するには、上のコマンドに `--prepack-head --prepack-attention` を指定します。公式モデルのテキスト用ファイルは17,847,272,800バイトになります。出力層をすでに変換したファイルを入力にする場合は、`--prepack-attention` だけで追加変換できます。どちらも変換時にCargoを使います。

配布容量をさらに減らすには、公式ファイルの変換時に `--prepack-head --prepack-attention --prepack-embedding --prepack-mxfp8 --entropy-scales --compact-q8-scales` を指定します。最後のオプションは Attention と出力層の Q8 スケールを辞書圧縮し、読み込み時に元の FP32 値をビット単位で復元します。Inkling-2-Mini のテキスト重みは 16,035,182,496 バイトで、別途 tokenizer が必要です。すでに他のオプションで変換したファイルには `--compact-q8-scales` だけを指定できます。読み込みには辞書形式に対応した LeanSonic を使ってください。

Q8 の整数値も圧縮するには `--compact-q8-codes` を加えます。行列ごとにサイズを比較し、小さくなる場合だけ rANS 形式で保存します。上記のオプションと併用すると重みは 15,978,753,408 バイト、tokenizer を含む配布容量は 15,982,139,902 バイトです。対応するローダーが読み込み時に元の整数値を復元します。RTX 5060 Ti では配布容量が 56,429,088 バイト減り、モデルの読み込みは平均 5.181 秒から 5.785 秒になりました。ファイルが OS のキャッシュにある状態で、毎回プロセスを起動して計 20 回測定しました。[測定結果と再現手順](docs/benchmarks/inkling-rans-q8-codes.json)

### 2. OpenAI API 互換エンドポイントの呼び出し（`/v1/models`, `/v1/chat/completions`, SSE）

Lean 4（`ServingAndPrompt.lean`）で帰納法により完全性を証明した SSE 状態機械（`SseProtocolGuard`）と、`2048`-token チャンク Prefill 分離則により、`leansonic -p` と複数スロット同時稼働時の `serve` が **`0-ULP` で完全一致**します。

```bash
# モデル一覧の取得
curl -s http://127.0.0.1:8080/v1/models

# Chat Completions (非ストリーミング — `leansonic -p` と 0-ULP 完全一致)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":12}'

# Chat Completions (SSE ストリーミング `text/event-stream` — `finish_reason` + `data: [DONE]` 保証)
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Stream GDN+QSA"}],"max_tokens":12,"stream":true}'
```

### 3. ベンチマーク・品質検証ガイド（`leansonic bench` ほか）

`leansonic bench` は、実機 Blackwell GPU 上での Prefill スループット（`tok/s`）、最終ステップの Top-5 ロジット＆チェックサム、および Solo / 投機的デコード速度（`tok/s`・`ms/tok`）を計測する標準コマンドです。`config.json` から **`Inkling-2-Mini`**（`16g` Speed Pack / `32g` Precision Pack）と **`Qwen3.8-Flash-Next`**（`106 GB` 22シャード）を自動判別します。

#### `leansonic bench` コマンド構文・オプション一覧

```bash
leansonic bench \
  --weights <model_dir> \
  --tokens <synth:N | chat:<text> | chat:@prompt.txt | id1,id2,... | @ids.csv> \
  [--gen N] \
  [--repeat R] \
  [--spec 0..7|auto] \
  [--no-graph]
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-w`, `--weights <dir>` | *(必須)* | `.safetensors` シャードとトークナイザ（Inkling は `tiktoken/`、Qwen3.8 は `tokenizer.json`）を含むディレクトリ。 |
| `-t`, `--tokens <spec>` | *(必須)* | 入力トークン指定（下記4形式に対応）。 |
| `-g`, `--gen <N>` | `32` | Greedy 生成するトークン数（`0` を指定すると Prefill と先頭ロジット検証のみ実行）。 |
| `-r`, `--repeat <R>` | `1` | 同一プロセス内で `reset() -> prefill -> decode` を `R` 回反復（`run 0` は初回確保・ウォームアップ、`run >= 1` がウォーム定常速度）。 |
| `--spec <K\|auto>` | `0` | 投機デコード深さ（`0` = Solo Decode、`1..7` = `DFlash 2` / `DSpark` / `Qwen3.8 MTP` による `0-ULP` 検証付き投機デコード）。`auto` は `Qwen4-35B-A3B`（`DFlash 2` 使用時）および `Inkling-2-Mini` では `CurveK` オンラインスループット曲線推定（`k* ∈ {0, 1, 2, 4, 7}`）により離散バケット幅を動的選択し（散文等の低受理率領域では自動で `k* = 0` Solo 経路へ退避）、`Qwen3.8` では検証サイクルごとにプロンプト・履歴からのサフィックス草案（最大7トークン）か MTP 草案（最大検証窓 `W = 8`）をオンライン推定で選択します。いずれも出力は Solo の貪欲デコードと `0-ULP` 完全一致です。 |
| `--no-graph` | *(有効)* | CUDA Graph リプレイを無効化（単発デバッグや `nsys` カーネル別プロファイル取得時に使用）。 |

#### `--tokens` の4つの指定形式
1. **`synth:N`**（例: `--tokens synth:2048`）: 決定論的な合成トークン列 `N` 個（`(i * 7 + 100) % 50000`）を生成。外部ファイルなしで Prefill・長文脈スケーリングを再現性100%で計測できます。
2. **`chat:<テキスト>`**（例: `--tokens "chat:Gated DeltaNetの仕組みを3行で説明してください"`）: モデル固有のチャットテンプレート（`effort = none`）を適用してその場でトークナイズします。
3. **`chat:@file.txt`**（例: `--tokens chat:@benches/prompts/code.txt`）: UTF-8 テキストファイルを読み込み、1ターンのユーザー入力としてトークナイズします。
4. **`id1,id2,...` または `@ids.csv`**（例: `--tokens 100,107,114` / `--tokens @fixture.ids`）: カンマ区切りのトークン ID 列を直接 `prefill_tokens` に渡します。

#### 実践的な計測レシピ集

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

# 1. Inkling-2-Mini (32g 精度追求パック / 16g 高速パック): 2K Prefill + Solo vs DFlash 2 投機デコード比較
leansonic bench --weights /path/to/inkling-32g --tokens synth:2048 --gen 128 --repeat 3
leansonic bench --weights /path/to/inkling-32g --tokens "chat:Rustで非再帰クイックソートを実装してください" --spec 7 --gen 128 --repeat 3

# 2. Qwen3.8-Flash-Next (106 GB Hybrid GDN + QSA + 512-Expert MoE + 30 GiB Engram): Batched Prefill & Solo Decode
leansonic bench --weights /path/to/qwen3.8-flash-next --tokens synth:512 --gen 64 --repeat 3
leansonic bench --weights /path/to/qwen3.8-flash-next --tokens synth:2048 --gen 64 --repeat 3

# 3. 32K 長文脈位置での Decode レイテンシ直接計測（32K Prefill を待たずに位置のみジャンプ）
LEANSONIC_CTX=36864 LEANSONIC_BENCH_DECODE_AT=32768 \
  leansonic bench --weights /path/to/qwen3.8-flash-next --tokens synth:64 --gen 64 --repeat 3
```

#### 主な環境変数（`bench` / `-p` / `serve` 共通）

| 環境変数 | 対象 | 用途 |
| :--- | :--- | :--- |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | 全GPU実行 | マルチGPU環境で `CUDA_VISIBLE_DEVICES` を `nvidia-smi` の物理 PCIe 番号と一致させる。 |
| `LEANSONIC_CTX=<tokens>` | Inkling / Qwen3.8 | 最大 KV・QSA 文脈長を指定（Qwen3.8 は必要に応じて上限まで自動拡張）。 |
| `Q38_PREFILL_CHUNK=<tokens>` | Qwen3.8 | 長いプロンプトを一度に処理するトークン数の上限（512〜1024、既定は1024）。64を指定すると従来の経路を使います。VRAM が足りない場合はチャンクを半分ずつ縮め、最小で従来の64に戻します。投機検証の上限は8トークンです。 |
| `LEANSONIC_Q38_KV=int8\|fp16` | Qwen3.8 | QSA KV キャッシュ形式（既定 `int8`：32要素単位アフィン 8-bit + FP16 `(scale, min)` で QSA KV の VRAM・帯域を約44%削減；従来の FP16 キャッシュは `fp16` を指定）。 |
| `LEANSONIC_BENCH_DECODE_AT=<pos>` | `bench` | Prefill 後にデコード位置を `<pos>` へ移動し、長文脈時の Decode 速度のみを高速測定。 |
| `LEANSONIC_EVAL_DUMP=<file.f32>` | `bench` | 全語彙 FP32 ロジットをバイナリ出力（`LEANSONIC_EVAL_FORCE=id1,id2,...` と併用し KLD / `0-ULP` 検証に使用）。 |
| `LEANSONIC_PREFILL_CHUNK=<64..1024>` | Inkling | Batched Prefill のチャンク幅を固定または上限設定。 |
| `LEANSONIC_GATE_CACHE_MIB=<MiB>` | Inkling | prefill用に並べ替えたNVFP4 gate/up重みに使うVRAMの上限。既定は0で、1層あたり324 MiB。[速度とVRAMの実測値](docs/benchmarks/inkling-gate-stage-cache/README.md) |
| `LEANSONIC_KV=<fp16\|int8\|int8-all>` | Inkling | KV キャッシュ精度切替（`<= 16.5 GiB` GPU で `> 8K` 文脈時は `int8` が自動選択）。 |
| `LEANSONIC_DFLASH2_DIR=<dir>` | Inkling `--spec` | 5層 `DFlash 2` ブロック拡散ドラフタのディレクトリを明示指定。 |
| `LEANSONIC_CUBIN_PATH` / `LEANSONIC_QWEN38_CUBIN_PATH` | Inkling / Qwen3.8 | 実行バイナリ横の `.cubin` 自動探索を上書き指定。 |

#### 関連ベンチマーク・品質検証サブコマンド（`bench-matrix`, `multiseq`, `canary`, `eval-kld`）

```bash
# 全GPU一括マトリクス計測（中央値＋ブートストラップ95%信頼区間を targets.json と自動照合）
leansonic bench-matrix --weights "$MODEL_DIR" --gpus all --n 5 --out host_results.json

# 複数スロット連続バッチ実行＆ C=1 == C=N 状態非干渉チェック（Inkling-2-Mini）
leansonic multiseq --weights "$INKLING_DIR" --tokens synth:256 --seqs 16 --gen 64

# 短文と16K入力の検索を検証し、先読みの有無で生成トークンIDが一致するかを確認（Inkling は K=7、Qwen3.8 は K=1）
leansonic canary --weights "$MODEL_DIR"
leansonic canary --weights "$INKLING_DIR" --robust70k  # 72K 非崩壊 ＋ 72K spec7 0-ULP ＋ 8-gram ループ検知 (#363)
leansonic canary --weights "$INKLING_DIR" --long       # 128K ("MARSH-527" / "CORAL-841") 長文脈検索も実行

# BF16 参照ロジットに対する 100チャンク KL情報量（KLD）・Perplexity 品質監査
leansonic eval-kld --weights "$MODEL_DIR" --ref "$REF_KLD"
```

#### Official BF16 / Orcarouter BF16 から FLIST `Inkling-2-Mini`（`13 GB`・16 GB ゼロスピル）を生成する方法

未量子化の **BF16** `Inkling-2-Mini`（公式 BF16 または `orcarouter/Inkling-2-Mini-abliterated`、`53.49 GB`）を、外部依存ゼロの `leansonic quantize-flist` で決定的 SHA-256 付きの単一 **`13 GB` FLIST `3.0 bpw`** パックへ変換できます（MoE `8.65 GiB` ＋ 無改変の `422` 本 `model.visual.*` Vision テンソル `607 MiB` を内包し、`RTX 5070 Ti 16GB` / `RTX 5060 Ti 16GB eGPU` で **24/24 層ゼロスピル**・空き VRAM `4.4〜5.0 GiB`）：

```bash
# 1. 未量子化の BF16 チェックポイントを取得（※事前量子化済みの 19 GB NVFP4 版は不可）
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./Inkling-2-Mini-BF16

# 2. BF16 -> 3.0 bpw FLIST 単一パックへ変換（CPU で約 18 分・決定的 SHA-256）
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-3.0bpw \
  --bpw 3.0 --beam 8

# 3. そのまま推論実行（FLIST v1 自動検出）＆ 72K〜128K 非崩壊検証
leansonic --weights ./inkling2-flist-3.0bpw -p "日本の首都はどこですか？" -n 64
leansonic canary --weights ./inkling2-flist-3.0bpw --robust70k
```

短文テストの結果には、実際に指定した先読みの長さ（`spec_k`）と、生成トークンIDがすべて一致したか（`spec_token_ids_match`）を記録します。照合を省略した場合はどちらも `null` です。従来の `spec7_0ulp` にも同じ照合結果が入ります。

### 4. 第1層 Lean 4 証明の再検証とヘッダ再生成

```bash
cd spec
lake build
lake exe leansonic-gen ..
cd ..
python3 ci/check_lean_axioms.py
```

---

## コントリビューション ＆ AIエージェント用スキル

人間開発者・自律AIエージェント（Antigravity / Claude Code / Codex）ともに、共通の5段階ゲートと凍結信頼コア規則に従って開発を行います。
- **[CONTRIBUTING.md](./CONTRIBUTING.md)**: Gate 0〜4 のローカル検証手順、`sm_120` 離散資源則、必須の Exact-Size `compute-sanitizer --padding 65536` ＋ Planted-Fault Red Control、共有GPUの `flock` 排他ロック規約、公開リポジトリのプライバシー保護規則を記載しています。
- **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** (`leansonic_contribute`): AIコーディングエージェントが自動で読み込めるワークスペーススキルです。

---

## バージョン番号のポリシー（`vX.Y.Z`）

`LeanSonic` のリリース番号 `vX.Y.Z` は、上記の人間（仕様定義）と AI（自律改善）の役割分担に対応した以下のポリシーで運用しています。

- **先頭（メジャーバージョン `X`）**: **Lean の定義（形式仕様・信頼コア）が変更された場合**、または **新規 LLM 系統のサポートを追加・完成した場合**。
- **中間（マイナーバージョン `Y`）**: AI 自律改善ループにより、**まとまった規模の PR 群を処理・統合した時**。
- **末尾（パッチバージョン `Z`）**: **特定の PR 採用時点でピンを打ちたくなった時**（個別修正や特定機能のスナップショットを残したい時）。

---

## 版ごとのリリースレポート（`docs/releases/`）

各バージョンの詳細なエンジニアリング報告・実機検証レシートは [`docs/releases/`](./docs/releases/) に **日本語・英語の双方** で公開しています（**最新降順**）：

| リリース | 日時 (UTC) | 一行サマリー | レポート / ノート |
| :--- | :---: | :--- | :---: |
| **`v2.8.1`** | `2026-12-05` | **エージェント向け文書棚卸し・Prose-to-Code ダイエット（`SKILL.md` `9,083 → 3,045 B`、`-66.5%`）・Public Hygiene CI 化 ＆ 単一コマンド Gate 統合（`#511`）**: 文章のみだったプライバシー・バイナリ混入・Trojan 双方向制御文字・意図しない文字混入規約を [`tools/check_hygiene.py`](./tools/check_hygiene.py)（正常 `1`＋負例 `9` 件 FAIL 実証、凍結コア `ci/` 非改変のまま `hygiene_gate.rs` で `cargo test --workspace` 毎 PR 自動実行＋`SKILL.md <= 3.5 KiB` 上限強制）へ昇格し、Gate 0〜3 検証を [`./tools/check_all_gates.sh`](./tools/check_all_gates.sh) の 1 行に集約、人間向け [`CONTRIBUTING.md`](./CONTRIBUTING.md)（`8,841 → 4,041 B`、`-54.3%`）とエージェント向け [`SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)（`2.97 KiB`、合計 `-10.8 KiB` の Context Rot 削減）の役割分離と完了済み `v0.x` `goal.md` アーカイブ注記を実施（推論コード・Lean 証明変更 `0` 行、`0-ULP` 完全不変） | [JA](./docs/releases/v2.8.1_report.ja.md) / [EN](./docs/releases/v2.8.1_report.md) |
| **`v2.8.0`** | `2026-12-05` | **`Qwen4-35B-A3B` 層別 Planar Block-128 自前量子化（`FP8 / Q8 / Q6 / Q4`）＆ 精度 × 速度 × VRAM パレート実証（`Step 4`, `#510`）**: 追加 DL 不要の起動時層別自前量子化＋SHA-256 検証付きキャッシュ（`LSQ4DQC1`、2 回目 `4.8 秒`）と `STACK: 0` CUDA カーネル 10 本（`sm_120a`/`sm_121a`）を実装；既定採用 **`Preset A`**（`Q8` Dense+Shared + `FP8` HC、`3.62 → 1.89 GB/tok` **`-47.8%`**・**`20.39 GiB` VRAM** `-1.62 GiB`・`Mean KLD = 0.1334` / `Top-1 = 83.07% == BF16`）で **実コード `16K→2K` `316.8〜324.8 tok/s` 単独 1 位**（`v2.7.0` BF16 比 `+16.8%`・`v2.6.5` 比 `+46.1%`）・**`Native MTP` `238.1 tok/s`**（`+18.1%`）・**`Solo` `193.7 tok/s`**（`+15.0%`）・**64K Prefill `10,430.3 tok/s`**（`BF16` 比 `+2.7%`）を達成し、**`Preset B`**（`1.56 GB/tok` `-56.8%`、`20.09 GiB` / `128K` FP16 KV `22.32 GiB`）で `GSM8K 29/30 == BF16`・`128K` Canary `4/4 (100%)`・Synth `DFlash2` `623.4 tok/s`・`16 GB` FLIST `3.0 bpw` `14.64 GiB` ゼロスピル（`274.5 tok/s`）を実証（全プリセット `Solo == MTP == DFlash2` `0-ULP` 完全一致・Lean 4 `24` 定理・`memcheck 0 errors`・`--q4-dense-quant bf16` フォールバック完備） | [JA](./docs/releases/v2.8.0_report.ja.md) / [EN](./docs/releases/v2.8.0_report.md) |
| **`v2.7.0`** | `2026-12-05` | **`Qwen4-35B-A3B` NVFP4 `0-ULP` Nsys プロファイリング駆動・性能探求ループ（`Step 3/3`, `#506`）**: `RTX PRO 5000 72 GB` 上で `Qwen4-35B-A3B NVFP4`（**`VRAM 常駐 ~20 GB + Engram RAM 配置`**）に 4 イテレーションの NVTX `nsys` ロスレス `0-ULP` 最適化を実施：**16K Cold Prefill `11,393.2 tok/s`**（`+23.5%`・`1,438.1 ms`）＆ **64K Prefill `10,151.4 tok/s`**（`+12.6%`、`128×128` `ldmatrix` XOR スウィズル TC GEMM `465.6 → 299.3 ms`・2タイル `BK=64` NVFP4 MoE＋`mid_bf16` 融合 `-640` launches・1 CTA 4ストリーム HC＋MoE 還元融合 `-32 GB` DRAM）、**2K Decode `DFlash2` `643.5 tok/s`**（`+30.4%`）・**`Native MTP` `572.2 tok/s`**（`+37.3%`）・**`Solo` `168.5 tok/s`**（`+12.0%`）・**実コード非ループ `269.4–276.4 tok/s` 単独 1 位**（`+23.0%`／思考＋コード `242.4 tok/s` `+28.2%`、`0-ULP` Certified NVFP4 Proxy LM-Head `1.02 → 0.16 GB/tok`・Verify HC `up+mix4` 融合・`0-SMEM` `128 KiB` L1 NVFP4 MoE・バッチ化 QSA Verify Indexer；Lean 4 `24` 定理 `0 sorry`・`sm_120a`/`sm_121a` `STACK: 0`・`memcheck 0 errors`） | [JA](./docs/releases/v2.7.0_report.ja.md) / [EN](./docs/releases/v2.7.0_report.md) |
| **`v2.6.5`** | `2026-12-05` | **ゼロオーバーヘッド NVTX v3 計装・Lean 4 SSOT カーネル逆引き地図・`Qwen4` 早期モジュール分割（`Step 2/3`, `#505`）**: オプトイン純 Rust 製 CUDA 12/13 NVTX v3 動的インジェクション（`--features nvtx` + `LEANSONIC_NVTX`、無効時 `0 B` ZST / `0 ns`、`GlueStage`・`L00..L39` `GDN`/`QSA`/`HC`/`Engram`/`MoE::Resident\|Spilled`・`DFlash2`/`MTP`/`CudaGraphReplay` を `nsys` SQLite で視認実証）、Lean 4 SSOT `kernelFamilyCatalog`（全 `568/568` `__global__` カーネル網羅 → [`docs/ARCHITECTURE_AND_KERNEL_MAP.md`](./docs/ARCHITECTURE_AND_KERNEL_MAP.md) 自動生成 ＋ `leansonic impact --trace-kernel <name>`）、`kernels/qwen4_sm120.cu` 5 ヘッダ分割（SHA-256 完全一致）＆ `qwen4_gpu/` 8 サブモジュール分割（最大 `59.3 KiB`）、`sm_120a`/`sm_121a` `STACK: 0`、全 3 モデル `0-ULP` ビット完全一致（`memcheck 0 errors`） | [JA](./docs/releases/v2.6.5_report.ja.md) / [EN](./docs/releases/v2.6.5_report.md) |
| **`v2.6.4`** | `2026-12-05` | **RTX PRO 5000 (72 GB) 3モデル 16K/2K 横並び計測・理論天井ギャップ分析・比較インフォグラフィック（`Step 1/3`, `#504`）**: `Inkling-2-Mini` 公式 NVFP4（`~20 GB` VRAM: `15,881 / 713.2 tok/s`）・`Qwen3.8-FN` FLIST `3.5 bpw`（`~40 GB` VRAM + `27.6 GiB` Engram: `7,912–8,080 / 410.5–432.2 tok/s`）・`Qwen4-35B-A3B` NVFP4（**`VRAM 常駐 ~20 GB + Engram RAM 配置`**: `9,228 / 493.6 tok/s` synth・**実コード非ループ `261.3 tok/s` 単独 1 位**・`Solo == MTP == DFlash2` 2,048 tok `0-ULP`）を往復 `ABBA`・`eval-kld`・`memcheck 0 errors` で横並び計測し、Solo Decode 読み出し量の `81.5%` を占める非 MoE `BF16` 重み（`5.68 -> 3.00 GB/tok`）と 16K Prefill `+75%..+95%` の天井ギャップを定量特定 | [JA](./docs/releases/v2.6.4_report.ja.md) / [EN](./docs/releases/v2.6.4_report.md) |
| **`v2.6.3`** | `2026-12-05` | **12リリース経過レッドチーム抜き打ち監査 ＆ 潜在境界バグ 13 件根絶（`#498`）**: 非定型深度 `17% / 61% / 89%` の `72K/128K` Needle 全 `24/24`（`100%`）合格、`LiveCodeBench v6`（`30` 問・フォーマット破損 `0.0%`、`Qwen4 NVFP4` `21.8 GiB` が公式 `FP8` `37.4 GiB` と同率 `43.33%` `Pass@1`）、3機能直交結合（`Combo 1` `Qwen4 NVFP4`・`Combo 2A` `Inkling-2 FLIST`・`Combo 2B` `Qwen3.8 FLIST × BasinKV × Looped T=2 + BPAUSE + ReplaySSM` — 全 `20/20` サイクル `0-ULP`・VRAM/RSS リーク `0 B`・`memcheck 0 errors`）、4 カード横断 `16 GB` Spilled vs `72 GB` Resident `0-ULP` 一致、`sm_120a`/`sm_121a` 両方 `STACK: 0`、および潜在バグ 13 件修正（`FlistQ38WideScratch` Graph UAF・`BasinKV × Looped T=2` 16-slot QSA・`CertHead` `d_global_pos`・広幅 MTP `sc_stride`・Qwen4 マルチスロット MTP 分離 ＆ GPU `AllowBitset`） | [JA](./docs/releases/v2.6.3_report.ja.md) / [EN](./docs/releases/v2.6.3_report.md) |
| **`v2.6.2`** | `2026-12-04` | **Lean 4 モデル間 `0-ULP` 非干渉性証明 ＆ Sound Regression Test Selection（`#499`）**: `ChangeImpactAndNonInterference.lean`（`domain_non_interference`, `sound_test_selection_complete`, `refinement_boundary_covered`、`0 sorry`）＋ `generated_non_interference.rs`、3 モデル間横断依存の物理ゼロ化（`0` 本）、全 `192` ファイル・`418` 依存エッジ自動突合 CI ゲート（未分類 `0` 件＋Rust/CUDA/Lean 5 種反証 FAIL 確認）、`leansonic impact` CLI、および `inkling2` 変更前後での `qwen4_sm120a.cubin` / `qwen38_sm120a.cubin` SHA-256 `0-bit` 完全一致実証 | [JA](./docs/releases/v2.6.2_report.ja.md) / [EN](./docs/releases/v2.6.2_report.md) |
| **`v2.6.1`** | `2026-12-04` | **`Qwen4-35B-A3B` 他山の石 3 点本番ハードニング監査（`#497`）**: `> 65,535` 長文 CUDA `grid.y` 上限保護（`CUDA_MAX_GRID_YZ = 65,535` チャンク分割＋`seq_len = 65,537` `0-ULP` ＆ `memcheck 0 errors`、`basalt#1316`）、型付き `PromptSegment`（`Control \| UntrustedText`）制御トークン・インジェクション防御（`<\|im_end\|><\|im_start\|>system` 注入 `0` 件＋Lean 4 定理 3 本、`tessera#1971`）、および `Qwen4GpuServingBackend` ＋ `enable_thinking: false` / `reasoning_effort: "off"` HTTP 200・`<think>`（`248,068`）抑制契約（`llama.cpp#33743`、ホットパス劣化 `0%`） | [JA](./docs/releases/v2.6.1_report.ja.md) / [EN](./docs/releases/v2.6.1_report.md) |
| **`v2.6.0`** | `2026-12-04` | **`Qwen4-35B-A3B` 物理天井 Prefill（4K `11,183 tok/s`・16K `10,517 tok/s`・64K `9,680 tok/s`）、ネイティブ `DFlash 2` 投機デコード（Math `408 tok/s`・Code `302〜317 tok/s`）、SM120 安全 QSA Radix Top-512 ＆ `CurveK`（`arXiv:2612.05252`）動的 `k*` 制御（`#495`, `#496`）**: Chunkwise-64 WY GDN（追加 VRAM `0 B`）・`BM=128` `2 CTAs/SM` TC GEMM・`33.9 KiB` SMEM 決定論 QSA（`sglang#55251` 形式防止）、公式 `FP8` / `NVFP4` / `FLIST 3.0 bpw` 全 3 ティア対応 `B<=16` 検証（FLIST `2.14×` 高速化）、散文退行を根絶する `0-ULP` `CurveK`（固定 `k=7` 比 単一 `+28.9〜+42.0%`・`C=4` `1.90×〜2.03×`）、Lean 4 証明（`0 sorry`・`STACK: 0`・memcheck `0` エラー） | [JA](./docs/releases/v2.6.0_report.ja.md) / [EN](./docs/releases/v2.6.0_report.md) |
| **`v2.5.3`** | `2026-12-04` | **ネイティブ ModelOpt `NVFP4` MoE サポート（`RadixArk/Qwen4-35B-A3B-NVFP4`, `#494`）**: `4`-bit E2M1 + 16要素 E4M3fn ブロックスケール + `weight_scale_2`（`21.77 GiB` VRAM、32 GB RTX PRO 4500 全層常駐、`3,149 tok/s` Prefill、`127.9 tok/s` `C=1`、`283.6 tok/s` `C=4`、`0-ULP`） | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.5.3) |
| **`v2.5.2`** | `2026-12-04` | **ネイティブ Qwen4 1層 FP8 MTP ＋ ハイブリッド `SuffixDrafter` ＆ Issue `#491` Insight D 堅牢化（`#491`, `#493`）**: `253.9 tok/s` `C=1` 投機デコード（`0-ULP == Solo`）＋ QSA/GDN 数値安定ガード | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.5.2) |
| **`v2.5.1`** | `2026-12-04` | **Issue `#491` Insights A/B/C カーネル融合 ＆ `B = 1024` Prefill（`#491`, `#492`）**: `mix_down+block_inj`・`router+sh_gate`・`shared_gate_up_swiglu` 融合、GPU `pf_moe_group_sort`、`B=1024` Tensor Core Prefill（`3,517 tok/s` Prefill、`151.3 tok/s` Decode） | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.5.1) |
| **`v2.5.0`** | `2026-12-04` | **`Qwen/Qwen4-35B-A3B` Blackwell 理論天井マイルストーン（`#486`, `#490`）**: 1K Prefill `2,136.1 tok/s`（`17.0×`）、`C=1` Decode `150.7 tok/s`（`+36.0%`）、`C=4` マルチスロット `302.3 tok/s`（`0-ULP`）、Flash-Decoding Split-KV（4K `3.64×`）、Lean 4 `VramAdmission` 定理 2 本（`0 sorry`） | [JA](./docs/releases/v2.5.0_report.ja.md) / [EN](./docs/releases/v2.5.0_report.md) |
| **`v2.4.3`** | `2026-12-04` | **Qwen4 マルチスロット `C = 1..4` 重み共有 Decode ＆ `0-ULP` 決定的 FP8 Prefill（`#486`, `#489`）**: `q4_bf16_gemv_c4` / `q4_q8_gemv_c4`（`C=4` `302.3 tok/s`、`C=1` と `0-ULP` 完全一致 `MULTISEQ CHECK PASS`）および `atomicAdd` 排除 `q4_pf_moe_reduce8_shared` | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.4.3) |
| **`v2.4.2`** | `2026-12-04` | **Qwen4 バッチ化 Tensor Core Prefill・レジスタ常駐 GDN Chunk・Flash-Decoding Split-KV（`#486`, `#488`）**: `mma.sync.m16n8k16` GEMM（Prefill `17×`）、32レジスタ常駐 GDN（GDDR7 帯域 `1/256`）、Grouped FP8 MoE、`S=32` Split-KV（4K Decode `37.4 → 137.6 tok/s`） | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.4.2) |
| **`v2.4.1`** | `2026-12-04` | **Qwen4 全層 CUDA Graph Decode ＆ Blackwell マイクロカーネル最適化（`#486`, `#487`）**: `CapturedGraphExec`・レースフリー 4-slot GDN リング・コアレス `float4` GDN（`4.6×`）・256スレッド並列ルータ（`5.1×`）・Split-K BF16 GEMV（`110.8 → 142.6 tok/s`） | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.4.1) |
| **`v2.4.0`** | `2026-12-04` | **`Qwen/Qwen4-35B-A3B` ネイティブ Blackwell エンジン ＋ 公式 FP8（`Qwen4-35B-A3B-FP8`）＋ 16 GB ゼロスピル（`#482`, `#484`）、クロス SKU 可搬性証明（`#479`）＆エンジン分割（`#478`）**: `STACK: 0` CUDA カーネル 18 本（`sm_120a`/`sm_121a`）、公式 FP8 **`110.8 tok/s`**（`34.86 GiB` VRAM・**`1M` FP16 KV**・PPL `15.805`・memcheck `0` エラー）、32 GB FLIST `5.0 bpw`、16 GB FLIST `3.0 bpw` + Q8 Dense（`40/40` ゼロスピル）、Lean 4 証明（`0 sorry`） | [JA](./docs/releases/v2.4.0_report.ja.md) / [EN](./docs/releases/v2.4.0_report.md) |
| **`v2.3.2`** | `2026-12-03` | **Post-#457 無劣化・外科的リファクタリング（`#458`）**: `kernels/inkling2_sm120.cu`（`20,740` 行 → `10` 行＋5 `.cuh`、最大ファイル `4.5×` 削減・バイト完全一致・全カーネル `STACK: 0`）、`serving/` モジュール分割＋型付き `GlueStage` / `LogitMaskPipeline`、CLI `cmd_tools.rs` 分離、NVRTC `-INFINITY` 修正、Blackwell 0-ULP 無劣化検証完了 | [JA](./docs/releases/v2.3.2_report.ja.md) / [EN](./docs/releases/v2.3.2_report.md) |
| **`v2.3.1`** | `2026-12-03` | **0-ULP 非 GEMM/Unpack 最適化（`#462`）、VramAdmission Phase-2 完全配線（`#468`）、Grammar Jump-Forward＋`u32` GPU ビットセット（`#454`）、NVMe 永続 Prefix キャッシュ（`#455`）、Adaptive Loop Halting（`#456`）、2DSD / Self-Loop 投機（`#457`）**: Qwen3.8 FLIST `B=512` **`+13.89%`**、`ink2_ctrl_apply_tc_b` **`-13.0%`**、248K 語彙 `u32` GPU ビットセット **`8.62×`**（`4.21 us`）、32 GB PRO 4500 0-ULP 実機確認、新規 Lean 4 定理群（`0 sorry`） | [JA](./docs/releases/v2.3.1_report.ja.md) / [EN](./docs/releases/v2.3.1_report.md) |
| **`v2.3.0`** | `2026-12-03` | **形式検証マイルストーン — 大型機能 0-ULP 非干渉契約（`#459`）& 統一 VRAM Admission / 動的 KV No-OOM 証明（`#464`）**: 23 大型機能の 3 クラス Lean 4 SSOT（`FeatureZeroUlpContract.lean` + `generated_feature_contracts.rs` + Gate 3/4 網羅性・直交合成検証）、統一 `solveVramPlan` + 動的 Dense KV 弾性スピル No-OOM 帰納証明（`VramAdmission.lean` + `vram_admission.rs` + `VramBudgetLedger`）、公理監査済み Lean 4 **34 定理**（`0 sorry`） | [JA](./docs/releases/v2.3.0_report.ja.md) / [EN](./docs/releases/v2.3.0_report.md) |
| **`v2.2.3`** | `2026-12-03` | **Blackwell 4カード艦隊監査 & 16 GB/32 GB 安定化パッチ（`#453`, `#460`）**: 16 GB Spilled Inkling-2 の `nvfp4_1term` `CUDA 700` 修正（5070 Ti / 5060 Ti で `128K --sparse-kv` まで `0-ULP` 完全一致）、`FLIST 16GB` での `unembed_q8` GDDR7 常駐維持（`multiseq C=8` `402.4` / `221.0 tok/s`）、32 GB (`PRO 4500`) Qwen3.8 FLIST の自動ゼロコピー `HostPinned` スピル対応 | [JA](./docs/releases/v2.2.3_report.ja.md) / [EN](./docs/releases/v2.2.3_report.md) |
| **`v2.2.2`** | `2026-12-03` | **ReplaySSM Read-Only GDN 検証（`#449`）＆思考開始トークン ID 強制抑止（`#450`）**: `gdn_state_snap` `0 B`（`-112.5 MiB/slot`、部分棄却 GDDR7 帯域 `-62.5%`、`STACK: 0`、`0-ULP`、`215.0 tok/s` ABBA）＋ `enable_thinking: false` 時の `<\|content_thinking\|>` / `<think>` 強制マスク（Lean 4 証明付） | [JA](./docs/releases/v2.2.2_report.ja.md) / [EN](./docs/releases/v2.2.2_report.md) |
| **`v2.2.1`** | `2026-12-03` | **`tool_choice` トークン ID 強制マスク＆マルチターン・プレフィックスバイト不変性（`#447`）**: `ToolChoice::NamedFunction` 純 Rust 厳格パーサ、制御トークン安全な `ToolChoiceEnforcer`（`Required` / Forced Prefix Decoding）、Inkling-2 & Qwen3.8 プレフィックス不変性テスト、Lean 4 定理 4 本 | [JA](./docs/releases/v2.2.1_report.ja.md) / [EN](./docs/releases/v2.2.1_report.md) |
| **`v2.2.0`** | `2026-12-02` | **MIT 互換ネイティブ永続外部メモリ（`MemT` GDN-2、`#258`）**: 8 箇所 Global Attention 接続（`STACK: 0`、オフモード `0-ULP`、CUDA vs CPU 誤差 `2.79e-8`、`12.58 MB` ポータブル `memory_state.safetensors`）、ゼロ履歴 `dev-200` **`91.5% (+73.5pp)`**（`overwrite 97.9%`・旧値リーク `0%`、`126.4 tok/s`）、`behavior-40` `60.0% (+15.0pp)`、Lean 4 証明 | [JA](./docs/releases/v2.2.0_report.ja.md) / [EN](./docs/releases/v2.2.0_report.md) |
| **`v2.1.2`** | `2026-12-02` | **ストリーミング TTFT ＆投機デコード高速化（`#442`）**: Early Prefill Token #1 即時送出（SSE TTFT `-23.14 ms / -20.0%`、`115.92 → 92.79 ms` ABBA、`0-ULP`）、Streak 連動 2× Suffix 先読み、Zero-Sync Tail-Grafted MTP Tree 厳密サンプリング（10万試行 `TV < 0.008`）、Lean 4 証明 3 本 | [JA](./docs/releases/v2.1.2_report.ja.md) / [EN](./docs/releases/v2.1.2_report.md) |
| **`v2.1.1`** | `2026-12-02` | **Looped Qwen3.8 再検査レポート（SymPy＋`max_tokens=8192`）**: MATH-500 L4–5 の偽陰性・打ち切りを解消（`22/25 88.0%` vs `22/25 88.0%`、`0` 退行、`0` 打ち切り、Thinking 中央値 `-18.2%`；全体 `n=50` `46/50 → 47/50 +2.0pp`、Thinking `-17.4%`） | [JA](./docs/releases/v2.1.1_report.ja.md) / [EN](./docs/releases/v2.1.1_report.md) |
| **`v2.1.0`** | `2026-12-02` | **Qwen3.8-Flash-Next モジュラー Looped Adapter（`#399`）**: `268 MB` `gated_workspace`（`L16..31 × 2 = 64` 実効層、`--loop-adapter` / `--loop-passes 1\|2\|auto`）、`STACK: 0` FP32 CUDA カーネル 7 本、Lean 4 証明、`0-ULP` バイパス、`compute-sanitizer 0 errors` | [JA](./docs/releases/v2.1.0_report.ja.md) / [EN](./docs/releases/v2.1.0_report.md) |
| **`v2.0.0`** | `2026-12-02` | **Lean 4 SSOT 自己記述型 `config.json` 統一＆隠しフラグゼロ検査（`#410`）**: `ConfigSchema.lean` 単一ソース（`Description / Range / Default / Setting` 4フィールド構造、厳密検証＆タイポ提案、プリセット、`config_docs_coverage` CI 100% 強制） | [JA](./docs/releases/v2.0.0_report.ja.md) / [EN](./docs/releases/v2.0.0_report.md) |
| **`v1.19.0`** | `2026-12-02` | **FLIST HQ 量子化（`#436`）**: GPU 広探索トレリス、Per-Expert Hessian-LDLQ-H 校正＆可変 CD 反復（GPU/CPU `0-ULP` SHA-256 ビット完全一致） | [JA](./docs/releases/v1.19.0_report.ja.md) / [EN](./docs/releases/v1.19.0_report.md) |
| **`v1.18.0`** | `2026-12-02` | **Qwen3.8-Flash-Next 向け Bounded-VRAM `O(1)` Sparse KV Offload（`BasinKV --sparse-kv`）**: 定数 VRAM での超長文 QSA KV ホスト退避（`INT8` / `WHT-INT4`）＋ Lean 4 証明 | [JA](./docs/releases/v1.18.0_report.ja.md) / [EN](./docs/releases/v1.18.0_report.md) |
| **`v1.17.2`** | `2026-12-02` | **Issue `#431` 後半**: Pre-Decoded `M128×N128` `cp.async.cg` INT8 Tensor Core FLIST MoE ＆ `C = 16` 並列デコード高速化 | [JA](./docs/releases/v1.17.2_report.ja.md) / [EN](./docs/releases/v1.17.2_report.md) |
| **`v1.17.1`** | `2026-12-02` | **16 GB コンシューマー GPU `256K × 8` サブエージェント（200万トークン）実証** ＆ FLIST Tensor Core Prefill | [JA](./docs/releases/v1.17.1_report.ja.md) / [EN](./docs/releases/v1.17.1_report.md) |
| **`v1.17.0`** | `2026-12-02` | **16 GB コンシューマー GPU 並列×超長文・`O(1)` 投機デコード堅牢化**: Elastic Slot Borrowing、VRAM 上限保証＆超長文 `0-ULP` 安定化 | [JA](./docs/releases/v1.17.0_report.ja.md) / [EN](./docs/releases/v1.17.0_report.md) |
| **`v1.16.0`** | `2026-12-02` | **Bounded-VRAM `O(1)` Sparse KV Offload（`BasinKV --sparse-kv`、`#422`）**: 128K 超長文 `Inkling-2-Mini` を `13.07 GiB` VRAM で実行（`24/24` 常駐、`6/6` NIAH 全合格） | [JA](./docs/releases/v1.16.0_report.ja.md) / [EN](./docs/releases/v1.16.0_report.md) |
| **`v1.15.0`** | `2026-12-02` | **公式 `Inkling-2-Mini` 16K Prefill 突破（`#420`, `#421`, `#423`）**: `15,885.4 tok/s`（Basalt `15,732` 撃破）、`POST /v1/vram` フェイルクローズ保護＆ Lean 4 `RooflineLaws` 証明 | [JA](./docs/releases/v1.15.0_report.ja.md) / [EN](./docs/releases/v1.15.0_report.md) |
| **`v1.14.0`** | `2026-12-02` | **Qwen3.8-FN 完全制覇（`#418`）**: **16K Prefill 単独首位**（`8,080.3 tok/s` `--spec 0` / `7,961.8 tok/s` `--spec auto`、Strata `7,931`・Basalt `6,601` 撃破）＋ **2K Decode 単独首位**（`432.2 tok/s`）。ハードウェア Group-32 `UE8M0` MXFP8 TC・L2 Swizzle `M128xN128` FLIST MoE・不要HBM書き込み削除・広幅 `1024` 行 MTP ウォームアップ | [JA](./docs/releases/v1.14.0_report.ja.md) / [EN](./docs/releases/v1.14.0_report.md) |
| **`v1.13.0`** | `2026-12-02` | 両モデル 2K Decode 単独首位（Qwen3.8-FN `432.2 tok/s`・公式 Inkling-2-Mini `676.8 tok/s`、`verify_tc16` 単一スイープ FP16 TC GQA）＆ Qwen3.8 16K Prefill `+51.8%`（`7,591.7 tok/s`） | [JA](./docs/releases/v1.13.0_report.ja.md) / [EN](./docs/releases/v1.13.0_report.md) |
| **`v1.12.0`** | `2026-12-02` | 競合比較 `nsys` 突破：`B<=9` 単一パス BF16 TC 検証（Qwen3.8 `363.8 tok/s`、Strata 撃破）・`33`-stride 無競合 FLIST CSR（Inkling-2 `481.9 tok/s`）＆高速 MTP QSA | [JA](./docs/releases/v1.12.0_report.ja.md) / [EN](./docs/releases/v1.12.0_report.md) |
| **`v1.11.0`** | `2026-12-01` | `Inkling-2-Mini` DFlash 2 `208.4 tok/s`（`+74%`）＆ `Z24` 16K 投機 Prefill `6,888 tok/s`（`-170 MiB` VRAM） | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.11.0) |
| **`v1.10.0`** | `2026-12-01` | Blackwell 総仕上げ：BF16 TC `B<=8` 検証（Qwen3.8 `311 tok/s`）、2-group FLIST Prefill ＆ MTP MXFP8 暖機 | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.10.0) |
| **`v1.9.10`** | `2026-12-01` | 2 MiB THP Engram ステージング（`#397`）、Host-RAM Prompt Parking（`#398`）＆ 32 GB FLIST ガイド | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.10) |
| **`v1.9.9`** | `2026-12-01` | FLIST v2 `6.0 bpw` 準可逆プロファイル（`29.61 dB` SNR）＆ 4-way ILP `bpw6` デコーダ | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.9) |
| **`v1.9.8`** | `2026-12-01` | FLIST v2 連続 `u8` グループスケール ＆ `Inkling-2-Mini` 32 GB `4.0 bpw` HQ プロファイル | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.8) |
| **`v1.9.7`** | `2026-12-01` | Blackwell 校正済み `PHI_TABLE`・幅別 EWMA・`gemv_max_b=9` ＆ `B=2..9` 並列 Shared Expert | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.7) |
| **`v1.9.6`** | `2026-12-01` | 独立 FLIST ドキュメント・Host PLE / `BPAUSE`（`#390`, `#391`, `+9` Lean 4 証明）＆ MTP `B=5..6` 検証 | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.6) |
| **`v1.9.5`** | `2026-12-01` | FLIST `4.0 bpw` 高速デコーダ・`B=3..4` GEMV 検証・Qwen3.8 `3.5 bpw` ＆ Inkling ループ対応 16 GB 割当 | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.5) |
| **`v1.9.4`** | `2026-12-01` | Qwen3.8 FLIST `3.0 bpw` 4-way ILP＋バンクフリー Prefill、`HostPinned` Engram 既定化 ＆ `Z24` 16K VRAM 常駐検証 | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.4) |
| **`v1.9.3`** | `2026-12-01` | Qwen3.8 FLIST `3.0 bpw` ＆ `Z24` 最適化ループ（`2.5/3.5 bpw` 展開・`B=2..9` `dp4a` 検証・`q38_q4_gemm_b9_hw`） | [JA](./docs/releases/v1.9.3_report.ja.md) / [EN](./docs/releases/v1.9.3_report.md) |
| **`v1.9.2`** | `2026-12-01` | Qwen3.8 データフリー FLIST `3.0 bpw`・`Spec=8` `INT8` TC 検証 ＆ RTX PRO 5000 `Basalt`/`Strata` 対決 | [JA](./docs/releases/v1.9.2_report.ja.md) / [EN](./docs/releases/v1.9.2_report.md) |
| **`v1.9.1`** | `2026-11-30` | クロスアーキ PTX ガード強化（`#366`）・調和平均マルチスロット投機 ＆ 純 Rust `--cpu-governor`（`#367`） | [JA](./docs/releases/v1.9.1_report.ja.md) / [EN](./docs/releases/v1.9.1_report.md) |
| **`v1.9.0`** | `2026-11-30` | `Qwen3.8-Flash-Next` Blackwell `sm_120a` 物理天井チューニング（MTP 検証 `+8.1%`・Solo `+2.0%`） | [JA](./docs/releases/v1.9.0_report.ja.md) / [EN](./docs/releases/v1.9.0_report.md) |
| **`v1.8.0`** | `2026-11-30` | `Inkling-2-Mini` FLIST `3.0 bpw` Blackwell `sm_120a` 物理天井チューニング（Prefill `14.6×`・Decode `+64〜75%`） | [JA](./docs/releases/v1.8.0_report.ja.md) / [EN](./docs/releases/v1.8.0_report.md) |
| **`v1.7.1`** | `2026-11-30` | FLIST `Inkling-2-Mini` 生成ガイド・72K〜128K 非崩壊実証（`#363`）＆ Blackwell 4 カードベンチマーク | [JA](./docs/releases/v1.7.1_report.ja.md) / [EN](./docs/releases/v1.7.1_report.md) |
| **`v1.7.0`** | `2026-11-30` | FLIST 量子化（`#342`）：16 GB Blackwell VRAM で `Inkling-2-Mini`（`13 GB`）全 24/24 層ゼロスピル常駐 | [JA](./docs/releases/v1.7.0_report.ja.md) / [EN](./docs/releases/v1.7.0_report.md) |
| **`v1.6.0`** | `2026-11-30` | 7 Issue 総括：ゼロバッファ Shortlist 棄却・DFlash 2 GQA `4×8`・マルチスロット本番配信 | [JA](./docs/releases/v1.6.0_report.ja.md) / [EN](./docs/releases/v1.6.0_report.md) |
| **`v1.5.0`** | `2026-11-30` | 5 経路 `0-ULP` ハイブリッド Spilled MoE Decode・GeForce フルレート `mxf8f6f4` `0x7F` Prefill ＆ 4 行 `AVX-VNNI` | [JA](./docs/releases/v1.5.0_report.ja.md) / [EN](./docs/releases/v1.5.0_report.md) |
| **`v1.4.0`** | `2026-11-30` | 4 経路 `0-ULP` ハイブリッド Spilled Prefill・温度対応 Leviathan MTP ＆ Hadamard `NVFP4` KV / Sticky Slot | [JA](./docs/releases/v1.4.0_report.ja.md) / [EN](./docs/releases/v1.4.0_report.md) |
| **`v1.3.0`** | `2026-11-30` | 階層化 `0-ULP` CertHead・`PrefillScratch` 統合アリーナ・単一 KV 長文 GQA ＆ Qwen3.8 Grouped Z24 MoE | [JA](./docs/releases/v1.3.0_report.ja.md) / [EN](./docs/releases/v1.3.0_report.md) |
| **`v1.2.0`** | `2026-11-29` | Wide Tensor Core Prefill・WY GDN・`INT8` QSA ＆ ハイブリッド `--spec auto` 統合版 | [JA](./docs/releases/v1.2.0_report.ja.md) / [EN](./docs/releases/v1.2.0_report.md) |
| **`v1.1.0`** | `2026-11-28` | 自律改善バッチ統合版（`21` PR・`223` Lean 4 定理 — Qwen3.8 MTP/Engram ＆ Inkling 無損失パック強化） | [JA](./docs/releases/v1.1.0_report.ja.md) / [EN](./docs/releases/v1.1.0_report.md) |
| **`v1.0.0`** | `2026-11-28` | 正式版 GA — `Qwen3.8-Flash-Next` ＆ `Inkling-2-Mini` 統合完成 | [JA](./docs/releases/v1.0.0_report.ja.md) / [EN](./docs/releases/v1.0.0_report.md) |
| **`v0.11.0`** | `2026-11-28` | `Inkling-2-Mini` 完成版（2 階層パック構成） | [JA](./docs/releases/v0.11.0_report.ja.md) / [EN](./docs/releases/v0.11.0_report.md) |
| **`v0.10.0`** | `2026-11-27` | `16 GB` Spilled 機向け適応型 `spec_k` ガバナー ＆ Blackwell 4 カード初期 P0 目標全達成 | [JA](./docs/releases/v0.10.0_report.ja.md) / [EN](./docs/releases/v0.10.0_report.md) |
| **`v0.9.0`** | `2026-11-27` | `PDL` オーバーラップ・GPU 圧縮スケール ＆ PRO 5000 P0 達成（`221 tok/s`・`14.2K @16K`・`9.4K @128K`） | [JA](./docs/releases/v0.9.0_report.ja.md) / [EN](./docs/releases/v0.9.0_report.md) |
| **`v0.8.0`** | `2026-11-27` | `DFlash 2` ブロック拡散投機デコード・`15.55 GB` 無損失パック ＆ `C=64` 並列配信 | [JA](./docs/releases/v0.8.0_report.ja.md) / [EN](./docs/releases/v0.8.0_report.md) |
| **`v0.7.0`** | `2026-11-27` | Blackwell `sm_120a` Tensor Core Prefill・`INT8` Global KV キャッシュ ＆ `16.04 GB` 軽量シャード | [JA](./docs/releases/v0.7.0_report.ja.md) / [EN](./docs/releases/v0.7.0_report.md) |
| **`v0.6.0`** | `2026-11-26` | マルチスロット連続バッチ・`0-ULP` QKV3 融合・OpenAI HTTP/SSE サーバ ＆ `82` Lean 4 証明 | [JA](./docs/releases/v0.6.0_report.ja.md) / [EN](./docs/releases/v0.6.0_report.md) |
| **`v0.5.0`** | `2026-11-26` | 統合 Split-KV GQA・IMMA Tensor Core ＆ `16 GB` Spilled VRAM 予算管理 | [JA](./docs/releases/v0.5.0_report.ja.md) / [EN](./docs/releases/v0.5.0_report.md) |
| **`v0.1.0`–`v0.4.0`** | `2026-11-26` | 初期基盤・Lean 4 形式検証・Blackwell `sm_120a` 立ち上げ回顧録 | [JA](./docs/releases/v0.1.0_to_v0.4.0_retrospective.ja.md) / [EN](./docs/releases/v0.1.0_to_v0.4.0_retrospective.md) |

---

## 謝辞・クレジット

LeanSonic の Qwen3.8 デコード・投機デコード・Layer-0 裏サイドストリーム Engram 非同期オーバーラップ（Issue #297, #298）は、MIT ライセンスの次の2つのオープンソースプロジェクトから学んだ知見をもとに、クリーンルームで再実装したものです。作者の皆さまに感謝します。

- **Basalt** — [`jesdga95/basalt`](https://github.com/jesdga95/basalt)（MIT License, Copyright (c) jesdga95 and contributors）。参考にした知見：Hyper-Connection の融合と半層間の残差畳み込み、複数行の投機検証、2-bit Proxy とコンテキスト行によるドラフトヘッドの絞り込み、Layer-0 裏での PLE/Engram サイドストリームオーバーラップ、`SuffixDrafter` と適応的な `DraftPolicy`。
- **Strata** — [`Niko1221/Strata`](https://github.com/Niko1221/Strata)（MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors）。参考にした知見：多言語＋コード向けの省語彙 MTP ドラフト語彙、`SuffixDrafter` ＋ `MTP` ＋ `DraftPolicy` のハイブリッド投機デコード設計。

Qwen3.8 の Engram 配置（`LEANSONIC_Q38_ENGRAM=auto` 既定）は「① 空き GPU VRAM → ② CUDA Pinned/Locked 主メモリ（`DEVICEMAP` + `mlock`、OS 安全マージン既定 `6 GiB`: `LEANSONIC_Q38_ENGRAM_HEADROOM_GIB`、VRAM 予約既定 `3584 MiB`: `LEANSONIC_Q38_ENGRAM_VRAM_RESERVE_MIB`）」を優先し、64 GB 以上の主メモリ環境での SSD `mmap` フォールバックを排除しつつ GPU 上で `Q38TILE4` / `Planes` を直接展開します（明示指定: `vram` / `pinned` / `resident` / `mmap`）。

Qwen3.8 の投機デコード（`--spec`）では、ターゲットは `--spec 0` と同じく全層を VRAM に置き、MTP ドラフタの MoE（`1,425 MiB`）はエキスパート単位のレコード配置で Pinned 主メモリに置きます。その手前に、よく使うエキスパートの VRAM キャッシュ（既定 `128 MiB`、`LEANSONIC_Q38_MTP_CACHE_MIB`）を置き、専用ストリームで非同期に詰め替えます。`LEANSONIC_Q38_MTP_MOE=vram` を指定すると、従来どおり `2 GiB` を予約してドラフタの MoE 全体を VRAM に置きます（その分、ターゲットの一部の層が Mixed 層になります）。

`LEANSONIC_Q38_MTP_VOCAB=32768` を指定すると、MTP ドラフタは縮小した出力層を使います。固定のプロファイル用プロンプトでターゲットの確率が高かった `32,768` 個のトークン（`crates/leansonic-core/data/qwen38_draft_vocab_32k.bin`、使ったプロンプトは同じフォルダにあります）と、文脈に現れたトークン（最大 `32,768` 個）だけを計算します。この出力層での 1 位の確率が `0.5`（`LEANSONIC_Q38_MTP_VOCAB_FALLBACK`）未満のときは、`248,320` 行すべてを計算し直します。`LEANSONIC_Q38_MTP_VOCAB_FILE` で別の順位ファイルを指定できます。変わるのはドラフトするトークンだけで、出力は Solo の貪欲デコードと同じです。出力層の計算はドラフタ 1 ステップあたり約 `0.35 ms` から `0.06 ms` に減り、`--spec 1` は最大 `3%` 速くなります。ただし既定では無効です。散文ではドラフトの約 8 回に 1 回が縮小した出力層の外のトークンになり、`--spec auto` のベンチマークでは全行を使う場合より速くなりませんでした。

Qwen3.8 の prefill 改良（#296）でも、両プロジェクトのエキスパート処理と Hyper-Connection の設計を参考にしました。

コードはコピーしていません。各プロジェクトがどのサブシステムの着想元になったか、また Lean 4 証明がどこまでをカバーするかは [`CREDITS.md`](./CREDITS.md) に記載しています。

---

## ライセンス

MIT License — 詳細は [LICENSE](./LICENSE) を参照してください。
