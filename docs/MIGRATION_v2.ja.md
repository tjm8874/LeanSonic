# LeanSonic v1.x → v2.0.0 移行ガイド（`config.json` SSOT 統一）

LeanSonic `v2.0.0`（Issue `#410`）では、分散していた CLI 引数および `LEANSONIC_*` 環境変数を、**Lean 4 で形式検証された Self-Documented `config.json`**（`schema_version: "2.0"`・外部クレートゼロ）へ統一しました。

パラメータ一覧の正準リファレンスは `spec/LeanSonic/ConfigSchema.lean` から自動生成される [`docs/CONFIG_REFERENCE.md`](./CONFIG_REFERENCE.md) を参照してください。

## 1. クイックスタート（プリセット生成と実行）

```bash
# GPU / モデル別の推奨 Self-Documented config.json を生成
leansonic init-config --preset 16gb-inkling --output leansonic.json
leansonic init-config --preset 32gb-inkling --output leansonic.json
leansonic init-config --preset 72gb-qwen38  --output leansonic.json

# config.json を読み込んで実行（CLI 明示フラグ > config.json > Lean 既定値）
leansonic --config leansonic.json serve
leansonic --config leansonic.json -p "Explain Walsh-Hadamard transforms."

# 解決済み Effective Config JSON と決定論的 SHA-256 レシートを出力
leansonic dump-config --config leansonic.json
```

## 2. 優先順位（Lean 4 形式証明済み）

1. **CLI 明示フラグ**（最優先：運用時の一時上書き）
2. **`config.json` の `Setting`**（厳格スキーマ検証・タイポ候補提示・`null`/省略時は Lean 既定値）
3. **Lean 証明済み `Default`**（`spec/LeanSonic/ConfigSchema.lean::config_defaults_in_range`）

## 3. 旧 `LEANSONIC_*` / CLI → `config.json` 1対1 対応表

| 旧 `LEANSONIC_*` 環境変数 | CLI フラグ | `config.json` キー (`group.name`) | 説明 |
| :--- | :--- | :--- | :--- |
| `LEANSONIC_Q38_MODEL` | `--weights` | `model.weights` | Path to model weights directory (FLIST v1/v2, NVFP4, or Qwen3.8 pack) |
| `LEANSONIC_DFLASH2_DIR` | `--dflash2-dir` | `model.dflash2_dir` | Optional path to DFlash 2 block-drafter weights directory for Inkling-2-Mini |
| `LEANSONIC_CTX` | `--ctx` | `model.max_context` | Maximum context length in tokens allocated for KV / attention state |
| — | `--effort` | `model.effort` | Reasoning effort level for chat templates |
| `LEANSONIC_LOOP_ADAPTER` | `--loop-adapter` | `model.loop_adapter` | Qwen3.8 モジュラー Looped Adapter のパス（safetensors ファイルまたはディレクトリ） |
| `LEANSONIC_LOOP_PASSES` | `--loop-passes` | `model.loop_passes` | Looped Adapter パス数ポリシー（`1` = 48L 0-ULP バイパス、`2` = 64L ループ、`auto` = Thinking 時 2 / Direct 時 1） |
| `LEANSONIC_KV` | `--kv` | `memory.kv_cache` | KV cache storage precision (auto selects optimal format per architecture) |
| `LEANSONIC_PREFILL_DENSE_NVFP4` | `--prefill-dense-nvfp4` | `memory.prefill_dense_nvfp4` | Opt-in Qwen4 selective Dense NVFP4 (`mxf4nvf4`) + GDN WY FP8 TC prefill acceleration (`off` preserves `0-ULP`) |
| `LEANSONIC_SPARSE_KV` | `--sparse-kv` | `memory.sparse_kv` | Enable O(1) bounded-VRAM BasinKV sparse KV offload to Host RAM for long context |
| `LEANSONIC_MEMT_SIDECAR` | `--memt-sidecar` | `memory.memt_sidecar` | Optional path to MemT persistent external memory sidecar weights (.safetensors) |
| `LEANSONIC_MEMT_STATE` | `--memt-state` | `memory.memt_state` | Optional path to portable 12.58 MB MemT memory_state.safetensors file |
| `LEANSONIC_SPARSE_KV_W` | `--sparse-kv-w` | `memory.sparse_kv_window` | GPU working-set window size W (tokens) when sparse_kv is enabled |
| `LEANSONIC_SPARSE_KV_HOST_FORMAT` | `--sparse-kv-format` | `memory.sparse_kv_host_format` | Host-RAM KV compression format for BasinKV offload |
| `LEANSONIC_BOUNDED_KV` | `--bounded-kv` | `memory.bounded_kv` | オプトイン固定長フレーム（`S+M+W+H`）多重度重み付き Cosine KV Merging（`log(w_j)` ロジットバイアス、`off` で `0-ULP` 非干渉） |
| `LEANSONIC_RECALL_STORE` | `--recall-store` | `memory.recall_store` | Cold-SSD 追記専用セッション分離 BM25/RRF エピソード記憶検索ディレクトリ（`0 B` ペイロード LRU） |
| `LEANSONIC_GPU_SCALES` | `--gpu-scales` | `memory.gpu_scales` | Expert scale plane layout on GPU (packed saves ~398 MB VRAM on Inkling-2) |
| `LEANSONIC_PREFILL_CHUNK` | `--prefill-chunk` | `memory.prefill_chunk` | Chunked prefill slice size in tokens (64-aligned) |
| `LEANSONIC_Q38_ENGRAM` | `--engram` | `memory.engram_policy` | Qwen3.8 Engram / PLE table placement policy across VRAM and Host RAM |
| `LEANSONIC_Q38_ENGRAM_HEADROOM_GIB` | `--engram-headroom-gib` | `memory.engram_headroom_gib` | VRAM headroom in GiB reserved before pinning Engram rows on GPU |
| `LEANSONIC_ENGRAM_SSD_SOURCE` | `--engram-ssd-source` | `memory.engram_ssd_source` | `--engram-ssd` 時に原版 BF16/FP8 Engram シャードを読み込む外部 safetensors ディレクトリ |
| `LEANSONIC_PROMPT_PARK_GIB` | `--prompt-park-gib` | `memory.prompt_park_gib` | Host-RAM budget in GiB for 0-ULP PromptParkPool long-context snapshot parking |
| `LEANSONIC_PROMPT_PARK_MODE` | `--prompt-park-mode` | `memory.prompt_park_mode` | プロンプト退避ルーティングモード（`auto` / `stream` / `image`） |
| `LEANSONIC_PROMPT_PARK_DISK_DIR` | `--prompt-park-disk-dir` | `memory.prompt_park_disk_dir` | `StreamingDiskEvictor` 用 NVMe ディレクトリ（`tmpfs`/`ramfs` はフェイルクローズ拒否） |
| `LEANSONIC_PROMPT_PARK_DISK_GIB` | `--prompt-park-disk-gib` | `memory.prompt_park_disk_gib` | `StreamingDiskEvictor` ディスク予算（GiB、既定 `32`） |
| `LEANSONIC_VRAM_RESERVE_MIB` | `--vram-reserve-mib` | `memory.vram_reserve_mib` | Safety VRAM reserve in MiB kept free for CUDA driver and allocator headroom |
| `LEANSONIC_SPEC_K` | `--spec` | `speculative.spec_depth` | Speculative draft depth (0 = solo, 1..16, or "auto" adaptive DraftPolicy) |
| `LEANSONIC_Q38_MTP_VOCAB` | `--mtp-vocab` | `speculative.mtp_vocab` | Qwen3.8 MTP draft vocabulary size (0 = auto, 32768 = compact, 248320 = full) |
| `LEANSONIC_SPEC_COPY` | `--spec-copy` | `speculative.spec_copy` | Enable zero-weight SuffixDrafter context-copy speculative proposals |
| `LEANSONIC_CERT_HEAD` | `--cert-head` | `speculative.certified_head` | Enable outward-rounded Cauchy-Schwarz certified proxy greedy LM head (0-ULP) |
| `LEANSONIC_CERT_HEAD_TOPK` | `--cert-head-topk` | `speculative.certified_head_topk` | Enable lossless 0-ULP Top-K (1 <= K <= 64) Cauchy-Schwarz certified proxy LM head for sampling |
| `LEANSONIC_TOP_K` | `--top-k` | `speculative.sampling_top_k` | Sampling Top-K cutoff for lossless 0-ULP certified LM head and top-k/top-p shortlist |
| `LEANSONIC_REPLAY_SSM` | `--replay-ssm` | `speculative.replay_ssm` | Enable RecoverSSM/ReplaySSM read-only GDN speculative verify (0 B state snapshot, 0-ULP) |
| `LEANSONIC_PCTREE` | `--pctree` | `speculative.pctree` | オプトイン PCTree 親条件付きドラフト木生成（`B <= 16`、`0-ULP`） |
| `LEANSONIC_PCTREE_BRANCH_TAU_PCT` | `--pctree-branch-tau-pct` | `speculative.pctree_branch_tau_pct` | PCTree 親確信度分岐閾値（パーセント `10..95`、既定 `55`） |
| `LEANSONIC_PCTREE_MAX_DEPTH` | `--pctree-max-depth` | `speculative.pctree_max_depth` | PCTree 最大ドラフト深さ（`2..15`、既定 `7`） |
| — | `--host` | `serving.host` | Bind address for OpenAI-compatible HTTP/SSE server |
| — | `--port` | `serving.port` | TCP listen port for OpenAI-compatible HTTP/SSE server |
| `LEANSONIC_SEQS` | `--slots` | `serving.max_slots` | Maximum concurrent serving / multi-sequence slots C |
| `LEANSONIC_CPU_GOVERNOR` | `--cpu-governor` | `serving.cpu_governor` | Enable cooperative host CPU governor with 3-sample median hysteresis |
| `LEANSONIC_CPU_MOE_THREADS` | `--cpu-moe-threads` | `serving.cpu_moe_threads` | Worker thread count for CPU MoE offload (0 = auto-detect) |
| `LEANSONIC_POOL_WARM` | `--pool-warm` | `serving.pool_warm` | Enable CPU L2/L3 worker-pool cache warm-up during spilled MoE inference |
| — | `--enable-vram-endpoint` | `serving.enable_vram_endpoint` | Expose loopback-only POST /v1/vram cooperative VRAM resize endpoint |

## 4. 内部カーネル・ベンチマーク・診断用 `LEANSONIC_*` 変数一覧

隠しフラグを構造的にゼロにするため、`crates/` 内に存在するすべての内部オーバーライド変数は [`docs/MIGRATION_v2.md`](./MIGRATION_v2.md) 第 4 節へ完全記載され、`crates/leansonic-core/tests/config_docs_coverage.rs` によって CI で自動網羅検査されます。

### Qwen4の単一スロットで検証幅を自動調整する

Blackwell `sm_120+` GPU（例: RTX PRO 4500 / RTX PRO 5000）でQwen4-35B-A3Bを読み込む前に、`LEANSONIC_Q4_ADAPTIVE_Q6` を `1` に設定します。PresetB-Q6Q8、INT8またはNVFP4 KV、単一スロットを使い、モデル全体をGPUに常駐させます。prefillのW8とFP8は有効のままにしてください。条件が合わない場合は読み込み時やスロットの初期化時にエラーになります。従来の構成に戻すには、環境変数を解除してモデルを読み込み直します。

通常デコード、投機候補の検証、短いprefillで140個のQ6行列を共用し、長いprefillには引き続きFP8を使います。greedy生成で `--spec auto`、DFlash2、内蔵MTP、標準設定のWeaver Treeを使うと、直近のGPU処理時間と採択実績に応じてMTPの呼び出しと検証幅が変わります。生成する各トークンは従来どおり本体モデルが決定します。同じ入力でも処理時間によって検証回数が変動します。


### LeanSonic Private Hive Phase 2 環境変数（`#1498`）
- `LEANSONIC_HIVE_TOKEN`（既定未設定・`hive serve-coord` / `worker` / `sync` で必須）：ループバック限定コーディネータ認証用の共有 Bearer トークン（定数時間比較＋Lean 4 `hive_auth_role_admit_1498_ir`）。
- `LEANSONIC_HIVE_PUBLISH_OPT_IN`（既定未設定/`0`・`--execute` と併用して `1` を明示設定）：分離された `leansonic hive publish` の実 GitHub 起票オプトイン（既定はドライラン、GPU ワーカーからは使用不可）。
- `LEANSONIC_HIVE_BOOT_ID`（`/proc/sys/kernel/random/boot_id` が無い非 Linux 環境用の任意フォールバック）：再起動安全リース回収（`hive_lease_reclaimable_1498_ir`）に用いるブート識別子。
- `LEANSONIC_HIVE_HOST_ID`（マルチホスト `hive worker` / `serve-coord` 用の任意ホスト識別子オーバーライド）：Coordinator の RAM 内でのみハッシュ化して物理ホスト単位で再起動リース回収をスコープ（`hive_cross_host_unexpired_lease_never_reclaimed_1498`）。公開レシートや台帳 JSON には一切出力しない。
- `LEANSONIC_MG_DF2_C2_TREE`（既定 `1` / ON・`0` または `false` で線形 `C = 2` 検証へ固定）：追加 VRAM `+0 B` の 2 ストリーム（`C = 2, verify_k < 16`）共有 32 行 `DFlash-2` ツリードラフト＆論理位置 `0-ULP` Split-KV ツリー検証を制御（`Issue #1740`・Lean 4 `mg_df2_c2_tree_enabled_1740_ir`）。
- `LEANSONIC_FITQ2_MT32_MODE`（既定 `auto` / `mt32`・`ABCCBA` 比較検証用に `mt64` または `mt16x2` を指定可）：`FITQ 2.0` の `16 < M <= 32` `s8x8 IMMA.16832` タイル選択を制御（`Issue #1741`・Lean 4 `fitq2_imma_tile_m_1741_ir` / `fitq2_mt32_sm120_32kib_carveout_1741`）。
