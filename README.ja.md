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

## モデルの準備方法

VRAM 容量別の推奨パック・テキスト専用軽量化・FLIST `3.0 bpw` 量子化・ドラフター配置・トラブルシューティングの全手順は **[docs/MODEL_PREPARATION.ja.md](./docs/MODEL_PREPARATION.ja.md)**（[English Guide](./docs/MODEL_PREPARATION.md)）にまとめています。

| モデル / ドラフター | 公式 Hugging Face URL | 形式 / 用途 | 推奨 VRAM |
| :--- | :--- | :--- | :---: |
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
| `--spec <K\|auto>` | `0` | 投機デコード深さ（`0` = Solo Decode、`1..7` = `DFlash 2` / `DSpark` / `Qwen3.8 MTP` による `0-ULP` 検証付き投機デコード）。`auto`（Qwen3.8 専用）は検証サイクルごとに、プロンプト・履歴からコピーする重みなしのサフィックス草案（最大7トークン）か、MTP 草案を選びます。MTP 草案はドラフタの top-1 確率から見て採算が取れる間だけ1つずつ追加し（最大で検証窓 `W = 8` まで）、その後に同じ文脈の続きをコピーしたトークンを足します。選択は受理率とサイクル時間のオンライン推定によるもので、草案の深さは VRAM に収まる検証チェックポイントの数で上限が決まります。出力は Solo の貪欲デコードと同じトークン列です。 |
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

## 版ごとのリリースレポート（`docs/releases/` — 英語・日本語）

各バージョンの設計・最適化手法・実機検証レポートを **英語・日本語の両方** で [`docs/releases/`](./docs/releases/) に収録しています。

- **`v0.1.0` – `v0.4.0` 総括**: [日本語](./docs/releases/v0.1.0_to_v0.4.0_retrospective.ja.md) | [English](./docs/releases/v0.1.0_to_v0.4.0_retrospective.md) — 凍結信頼コア・Batched Prefill・`DSpark` 投機デコード・初代 `106 GB` `Qwen3.8-Flash-Next` GPUエンジン
- **`v0.5.0`**: [日本語](./docs/releases/v0.5.0_report.ja.md) | [English](./docs/releases/v0.5.0_report.md) — `16 GB` Spilled VRAM 動的配分 ＆ 無損失 `Inkling-2-Mini` シャード圧縮
- **`v0.6.0`**: [日本語](./docs/releases/v0.6.0_report.ja.md) | [English](./docs/releases/v0.6.0_report.md) — マルチスロット連続バッチ（`C = 1..64`）＆ `128K` 長文脈 Split-KV
- **`v0.7.0`**: [日本語](./docs/releases/v0.7.0_report.ja.md) | [English](./docs/releases/v0.7.0_report.md) — `INT8` Global KV キャッシュ ＆ 広幅 `B = 1024` Grouped MoE Prefill
- **`v0.8.0`**: [日本語](./docs/releases/v0.8.0_report.ja.md) | [English](./docs/releases/v0.8.0_report.md) — `DFlash 2` ブロック拡散投機デコード ＆ Exact-Size Sanitizer ゲート
- **`v0.9.0`**: [日本語](./docs/releases/v0.9.0_report.ja.md) | [English](./docs/releases/v0.9.0_report.md) — `PDL` オーバーラップ・GPU圧縮スケール常駐 ＆ Blackwell 4カード統合検証
- **`v0.10.0`**: [日本語](./docs/releases/v0.10.0_report.ja.md) | [English](./docs/releases/v0.10.0_report.md) — `16 GB` Spilled 機向け適応型 `spec_k` ガバナ ＆ `DFlash 2` 標準化
- **`v0.11.0`（`Inkling-2-Mini` 完成版）**: [日本語](./docs/releases/v0.11.0_report.ja.md) | [English](./docs/releases/v0.11.0_report.md) — `16g` 高速パック（`10,222 tok/s` Prefill / `235.9 tok/s` Spec・Spill `0`）＆ `32g` 精度追求パック（`15,057 tok/s` Prefill / `313.9 tok/s` Spec / `mean_kld = 0.002989`）二階層完成
- **`v1.0.0`（正式版 GA — `Qwen3.8-Flash-Next` & `Inkling-2-Mini` 統合完成）**: [日本語](./docs/releases/v1.0.0_report.ja.md) | [English](./docs/releases/v1.0.0_report.md) — `106 GB` `Qwen3.8-Flash-Next` 完全対応（`48/48` `Z24` VRAM 常駐・`7.9 秒` 起動・`504.4 tok/s` Prefill・`179.6〜200.8 tok/s` VRAM 常駐 `MTP` `--spec 1`・`PRO 4500` `CalibratedMixed` `68.7 tok/s`・Lean 4 `212` 定理）
- **`v1.1.0`（自律改善バッチ統合版 — `Qwen3.8` 品質・MTP・Engram ＆ `Inkling` 無損失パック強化）**: [日本語](./docs/releases/v1.1.0_report.ja.md) | [English](./docs/releases/v1.1.0_report.md) — 新規 `20` PR 統合：Folded RMSNorm 補正（KL `-55.6%`・コード MTP 受理率 `93.9%` `191.1〜201.9 tok/s`）・Dense `Q8/Q4`（KL `0.02293`）・`Resident Engram`（`2.06 秒` 常駐）・`16K` 動的 `Mixed` KV 退避・`Inkling` Stage-Major Prefill（`+10.3〜11.5%`）・Lean 4 `223` 定理
- **`v1.2.0`（Wide Tensor Core Prefill・WY GDN・`INT8` QSA・ハイブリッド `--spec auto` 統合版）**: [日本語](./docs/releases/v1.2.0_report.ja.md) | [English](./docs/releases/v1.2.0_report.md) — 新規 `12` PR 統合：`Qwen3.8` Prefill `16.8×` 高速化（`@4K` `8,489 tok/s`・`@16K` `8,050 tok/s`）・Solo Decode `175.0 tok/s`（`r32` GDN + `INT8` QSA Radix Top-512）・`--spec auto`（`SuffixDrafter` + `DraftPolicy` + Pinned MTP Hot-Expert キャッシュ + `3,400+ tok/s` Spec Prefill）・GPU `Q38TILE4` Engram ＆ Lean 4 `261` 定理
- **`v1.9.3`（`Qwen3.8` FLIST `3.0 bpw` ＆ `Z24` Blackwell 最適化ループ — `2.5/3.5 bpw` 展開・`B=2..9` `dp4a` Verify・`q38_q4_gemm_b9_hw`・MTP `Q8` バッチ化・ワイド Prefill 修正）**: [日本語](./docs/releases/v1.9.3_report.ja.md) | [English](./docs/releases/v1.9.3_report.md) — Lean 4 **`406`** 定理（`+2`・外部クレート `0`）：`FLIST` ワイド Prefill（`b > 256`）の `wide_mixed_f32_cap` オーバーフロー根因を修正（`16K`〜`128K` 完全 `0-ULP` 回復）、`STACK: 0` の `__funnelshift_r` 展開 `2.5/3.5 bpw` デコーダを追加、`B = 2..9` Verify へ `flist_q38_moe_gemv_i8_dp4a` を適用（`RTX PRO 5000` `16K/2K` で **`B = 2` `16.6 → 9.1 ms`**、**`--spec 1` `111.9 → 168.9 tok/s`（`+50.9%`）**、**`--spec auto` `119.2 → 164.6 tok/s`（`+38.1%`）** と `Z24` Solo `167.4 tok/s` を上回る速度へ）、高占有率 Half-Warp `q38_q4_gemm_b9_hw`（`22,032 B` SMEM・`3 CTAs/SM`・`B <= 9` 単一パス）、`MTP` Prefill の `Q8` バッチ化（`Z24` `--spec` `16K` Prefill `3,443 → 3,911 tok/s`）、`DraftPolicy` コールド CUDA Graph 除外、層別正規化 U 字保護 `[2.5, 3.5] bpw` FLIST 量子化を収録。
- **`v1.9.2`（`Qwen3.8-Flash-Next` データフリー FLIST `3.0 bpw`・`Spec = 8` Blackwell `INT8` TC 検証 ＆ `RTX PRO 5000` `Basalt`/`Strata` 対決）**: [日本語](./docs/releases/v1.9.2_report.ja.md) | [English](./docs/releases/v1.9.2_report.md) — Lean 4 **`404`** 定理（`+4`・外部クレート `0`）：`120.8B` `Qwen3.8` MoE をデータフリー量子化（`leansonic quantize-flist --base`、`3.0000 bpw`・SNR `15.353 dB`）し、**総容量 `76 GiB` / MoE `42.80 GiB`**（`Basalt IQ3_S` 比 `-4.04 GiB` 軽量、**`7.2 秒`** 起動 = `Basalt` 比 `3.3×`、`95/128` Engram ＋ MTP 100% VRAM 常駐）で **Top-1 `81.25%`**（`imatrix` `Basalt IQ3_S` と完全タイ）・**Median KLD `0.09701`**（`Basalt IQ3_S` `0.09761` を上回る、Mean KLD `0.12494`）を達成。新規 6 カーネル（`STACK: 0`・`compute-sanitizer --padding 65536` `0 errors`・3 経路 `0-ULP`）＋ `Spec = 8`（`B = 9`）対応 ＋ `RTX PRO 5000` `16K/2K` 3 エンジン直接対決表を収録。
- **`v1.9.1`（クロスアーキテクチャ PTX ガード強化 `#366`・調和平均マルチスロット投機配分 ＆ 純 Rust `--cpu-governor` `#367`）**: [日本語](./docs/releases/v1.9.1_report.ja.md) | [English](./docs/releases/v1.9.1_report.md) — `PR #374` & `PR #375`（Lean 4 **`400`** 定理・`+4`・外部クレート `0`）：全 `sm_89+`/`sm_90+`/`sm_120a` インライン PTX（`cvt.e4m3x2`, `mma.mxf8f6f4`, `bf16x2`）をプリプロセッサガード化（`sm_86/sm_89/sm_120/sm_120a` **20/20** cubin コンパイル・**5/5** `sm_120a` `STACK: 0` SASS 監査・静的 `ptx_arch_guards` 回帰テスト追加 `#366`）；`serve_batch::choose_batch_k` を**調和平均（Harmonic Mean）**スループット最大化へ刷新（`C = 1` Solo 等価性を維持しつつ異種バッチの飢餓を防止）し、純 Rust `std` のオプトイン **`--cpu-governor`**（`/proc/stat` − `/proc/self/stat` − `kswapd`/`kcompactd`/`khugepaged`・`600 ms` 3 点中央値ヒステリシス・ロックフリー `AtomicUsize` `active_workers` で `5-Way 0-ULP` 完全維持）を追加（`#367`）。
- **`v1.9.0`（`Qwen3.8-Flash-Next` Blackwell `sm_120a` 物理天井チューニング）**: [日本語](./docs/releases/v1.9.0_report.ja.md) | [English](./docs/releases/v1.9.0_report.md) — `nsys`/SASS 7 回の実測ループ（`PR #372`）：MTP 投機デコード（`--spec 1`）**`178.8 → 193.3 tok/s`**（**`+8.1%`**・`verify 8.6 → 7.9 ms`、動的 SMEM＋分岐レス `q38_moe_verify_grouped_z24_down81` **`36.22 → 21.92 µs` `1.65×`**・インターリーブ `q38_q4_gemv_2560_b2` **`1.16 TB/s`**）、Solo Decode **`173.3 → 176.7 tok/s`**（**`+2.0%`**、`320`-CTA `4`-ワープ `q38_moe_down_combine11_z24` `16.03 → 14.13 µs` **`-11.9%`**・`2`-行 `q38_hc_down_inj_10k_fast` `-7.0%`・ワープ内 `(gate, up)` 融合 `q38_moe_up_swiglu11_z24`・`q38_q4_gemv_2560_r2` **`1.30 TB/s`（GDDR7 `97%`）**）、`@2048` Prefill **`7,901 tok/s`**（TC＋GDDR7 `95%` 天井確認）、NVRTC MTP JIT 修正・`STACK: 0`・Sanitizer `0 errors / 0 hazards`・`spec7_0ulp: true`（[インフォグラフィック](./docs/releases/assets/v1.9.0_infographic.jpg)）。
- **`v1.8.0`（`Inkling-2-Mini` FLIST `3.0 bpw` Blackwell `sm_120a` 物理天井チューニング）**: [日本語](./docs/releases/v1.8.0_report.ja.md) | [English](./docs/releases/v1.8.0_report.md) — `nsys`/SASS 6 回の実測ループ（`PR #370`）：Blackwell `INT8` Tensor Core `M64×N128×K128` Prefill（`RTX PRO 5000` `@2048` **`4,457.6 tok/s`** **`14.6×`** / カーネル `18.0×`、レジスタファイル `100%` 占有、`1.16 Tweights/s` Weyl 復号；`PRO 4500` **`3,578.2 tok/s`**）、`288` スレッド `100%` 稼働 Solo Decode（`PRO 5000` **`189.4 tok/s`** `+63.7%`、`PRO 4500` **`160.1 tok/s`** `+75.2%` = `-5.5 GiB` 省 VRAM で公式 NVFP4 の `90.3%`）、専用 `flist_moe_verify_tc_i8` `DSpark(K=7)`（`PRO 5000` **`224.3 tok/s`** `2.13×`、`PRO 4500` **`202.0 tok/s`** `2.48×` で公式 NVFP4 `Suffix(K=7)` を `+8.1%` 上回る）、全カーネル `STACK: 0`・`0-ULP`・Lean 4 `396` 定理（[インフォグラフィック](./docs/releases/assets/v1.8.0_infographic.jpg)）。
- **`v1.7.1`（FLIST `Inkling-2-Mini` 生成ガイド・72K〜128K 非崩壊実証 `#363` ＆ Blackwell 4 カードベンチマーク）**: [日本語](./docs/releases/v1.7.1_report.ja.md) | [English](./docs/releases/v1.7.1_report.md) — Official/Orcarouter BF16 → `13 GB` FLIST `3.0 bpw` 生成手順、`flist_moe_grouped_i8_dp4a`（Prefill `+73%`）、`leansonic canary --robust70k`（`8-gram` ループ検知 ＋ **`72K` 上での `spec7_0ulp: true`**）、**`RTX 5070 Ti 16GB` @ `72K` ゼロスピル（`11.58 GiB`, `2/2 PASS`）**、**`128K` `FP16` KV（`15.41 GiB`, `2/2 PASS`）**、英語インフォグラフィック 2 枚（[非崩壊実証](./docs/releases/assets/v1.7.1_robustness_infographic.jpg) / [4 カードベンチ](./docs/releases/assets/v1.7.1_4gpu_flist_bench.jpg)）。
- **`v1.7.0`（FLIST 量子化 `#342`：16 GB Blackwell VRAM で `Inkling-2-Mini` 全 24/24 層ゼロスピル常駐）**: [日本語](./docs/releases/v1.7.0_report.ja.md) | [English](./docs/releases/v1.7.0_report.md) — `#342` 単独リリース（Lean 4 `396` 定理, `+8`）：`FWHT-128` × LDLQ × Weyl 黄金角（`0x61C88647u`）16-bit Open-Start `INT8` トレリス × Shifter（`span <= 3`、`s32` 非オーバーフロー証明）＋ `0.5 bpw` 混合ビット配分（`leansonic quantize-flist`、`53.49 GB` BF16 → `13 GB` / MoE `8.65 GiB`, SNR `15.674 dB`, `mean_kld = 0.1201`）＋ Blackwell `sm_120a` `dp4a` 5 カーネル（`STACK: 0`, `SMEM <= 4,480 B`, `6 CTAs/SM`）。**RTX 5070 Ti 16GB**（`10.58 GiB` / `91.8 tok/s`）＆ **RTX 5060 Ti 16GB Gen4×4 eGPU**（`10.49 GiB` / `47.8 tok/s`）で **24/24 層ゼロスピル**（公式 NVFP4 比 VRAM **`-31.4〜-32.6%`**）・全 4 GPU `spec7_0ulp: true` 実証。
- **`v1.6.0`（7 Issue 総括：ゼロバッファ Shortlist 棄却・DFlash 2 GQA `4×8`・マルチスロット本番配信）**: [日本語](./docs/releases/v1.6.0_report.ja.md) | [English](./docs/releases/v1.6.0_report.md) — `5` PR 統合（Lean 4 `388` 定理, `+18`、`#354`, `#352`, `#348`, `#326`, `#347`, `#317`, `#322` クローズ）。
- **`v1.5.0`（5 経路 `0-ULP` ハイブリッド Spilled MoE Decode・GeForce フルレート `mxf8f6f4` `0x7F` Prefill・4 行 CPU `AVX-VNNI`）**: [日本語](./docs/releases/v1.5.0_report.ja.md) | [English](./docs/releases/v1.5.0_report.md) — `5` PR 統合（Lean 4 `370` 定理, `+12`）。
- **`v1.4.0`（4経路完全 `0-ULP` ハイブリッド Spilled MoE Prefill・温度対応 Leviathan MTP・Hadamard `NVFP4` KV＆マルチターン Sticky Slot）**: [日本語](./docs/releases/v1.4.0_report.ja.md) | [English](./docs/releases/v1.4.0_report.md) — 新規 `3` PR 統合（Lean 4 `358` 定理, `+33`）：4経路 `0-ULP`（`AVX-512 VNNI == AVX2 == Scalar == Blackwell sm_120a`）ハイブリッド Spilled Prefill（`RTX PRO 4500 @2K`: `847.5 → 2,602.9 tok/s` **`3.07×`**, Strata 比 `+22.7%` / `RTX 5070 Ti @2K`: **`1,236.2 tok/s`** `~27×` / `RTX 5060 Ti @2K`: **`518.5 tok/s`** `~26×`）・温度サンプリング MTP＆パラメトリック `DraftPolicy`（`0.4%` 探索プローブ）・Hadamard `NVFP4` QSA KV（`576 B/tok`, VRAM `-45.5%`）＆ゼロコピーマルチターン Sticky Slot
- **`v1.3.0`（Blackwell 物理限界突破リリース：階層化 `0-ULP` CertHead・PrefillScratch 統合アリーナ・単一KV長文GQA・Qwen3.8 Grouped Z24 MoE）**: [日本語](./docs/releases/v1.3.0_report.ja.md) | [English](./docs/releases/v1.3.0_report.md) — 新規 `7` PR 統合（Lean 4 `325` 定理）：`Inkling-2` 16GB 階層化 `0-ULP` CertHead（VRAM `-215 MiB`・Solo `+4.2%〜4.7%`）・`PrefillScratch` 統合アリーナ（16GB Prefill `+29.5%〜31.4%`）・`L2::evict_first`＋`Pre-pdl_wait` Verify MoE（Spec `+3.3%〜3.5%`）・単一KV長文GQA（`@64K +2.6%`・`@96K +3.9%`）・`Qwen3.8` Grouped Z24 MoE（72GB `@128 2.57×`・32GB Spilled `@2K +36.1%`）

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
