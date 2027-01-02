# LeanSonic v1.x → v2.0.0 Migration Guide (`config.json` SSOT)

LeanSonic `v2.0.0` (Issue `#410`) unifies runtime configuration into a **Lean 4-verified, Self-Documented `config.json`** (`schema_version: "2.0"`) with zero external crates.

See also: [`docs/CONFIG_REFERENCE.md`](./CONFIG_REFERENCE.md) (auto-generated directly from `spec/LeanSonic/ConfigSchema.lean`).

## 1. Quickstart: Presets & Effective Config Receipts

```bash
# Generate a Self-Documented config.json for your GPU / model tier
leansonic init-config --preset 16gb-inkling --output leansonic.json
leansonic init-config --preset 32gb-inkling --output leansonic.json
leansonic init-config --preset 72gb-qwen38  --output leansonic.json

# Run or serve using config.json (CLI flags override config.json > Lean Default)
leansonic --config leansonic.json serve
leansonic --config leansonic.json -p "Explain Walsh-Hadamard transforms."

# Emit canonical Effective Config JSON + deterministic SHA-256 receipt
leansonic dump-config --config leansonic.json
```

## 2. Precedence Rules (Formally Proven in Lean 4)

1. **Explicit CLI flag** (highest precedence — temporary operational override)
2. **`config.json` `Setting`** (strictly schema-validated; `null` or omitted falls back to Lean Default)
3. **Lean-verified `Default`** (proven in `spec/LeanSonic/ConfigSchema.lean::config_defaults_in_range`)

## 3. 1-to-1 Migration Table: Legacy `LEANSONIC_*` / CLI → `config.json`

| Legacy `LEANSONIC_*` Env | CLI Flag | `config.json` Key (`group.name`) | Description |
| :--- | :--- | :--- | :--- |
| `LEANSONIC_Q38_MODEL` | `--weights` | `model.weights` | Path to model weights directory (FLIST v1/v2, NVFP4, or Qwen3.8 pack) |
| `LEANSONIC_DFLASH2_DIR` | `--dflash2-dir` | `model.dflash2_dir` | Optional path to DFlash 2 block-drafter weights directory for Inkling-2-Mini |
| `LEANSONIC_CTX` | `--ctx` | `model.max_context` | Maximum context length in tokens allocated for KV / attention state |
| — | `--effort` | `model.effort` | Reasoning effort level for chat templates |
| `LEANSONIC_LOOP_ADAPTER` | `--loop-adapter` | `model.loop_adapter` | Optional path to Qwen3.8 modular Looped Adapter (safetensors file or directory) |
| `LEANSONIC_LOOP_PASSES` | `--loop-passes` | `model.loop_passes` | Looped Adapter pass policy (`1` = 48L 0-ULP bypass, `2` = 64L looped, `auto` = 2 in thinking / 1 direct) |
| `LEANSONIC_KV` | `--kv` | `memory.kv_cache` | KV cache storage precision (auto selects optimal format per architecture) |
| `LEANSONIC_PREFILL_DENSE_NVFP4` | `--prefill-dense-nvfp4` | `memory.prefill_dense_nvfp4` | Opt-in Qwen4 selective Dense NVFP4 (`mxf4nvf4`) + GDN WY FP8 TC prefill acceleration (`off` preserves `0-ULP`) |
| `LEANSONIC_SPARSE_KV` | `--sparse-kv` | `memory.sparse_kv` | Enable O(1) bounded-VRAM BasinKV sparse KV offload to Host RAM for long context |
| `LEANSONIC_MEMT_SIDECAR` | `--memt-sidecar` | `memory.memt_sidecar` | Optional path to MemT persistent external memory sidecar weights (.safetensors) |
| `LEANSONIC_MEMT_STATE` | `--memt-state` | `memory.memt_state` | Optional path to portable 12.58 MB MemT memory_state.safetensors file |
| `LEANSONIC_SPARSE_KV_W` | `--sparse-kv-w` | `memory.sparse_kv_window` | GPU working-set window size W (tokens) when sparse_kv is enabled |
| `LEANSONIC_SPARSE_KV_HOST_FORMAT` | `--sparse-kv-format` | `memory.sparse_kv_host_format` | Host-RAM KV compression format for BasinKV offload |
| `LEANSONIC_BOUNDED_KV` | `--bounded-kv` | `memory.bounded_kv` | Opt-in fixed-frame (`S+M+W+H`) multiplicity-weighted Cosine KV Merging with `log(w_j)` logit bias (`off` preserves `0-ULP`) |
| `LEANSONIC_RECALL_STORE` | `--recall-store` | `memory.recall_store` | Optional Cold-SSD directory for append-only session-isolated BM25/RRF episodic recall (`0 B` payload LRU) |
| `LEANSONIC_GPU_SCALES` | `--gpu-scales` | `memory.gpu_scales` | Expert scale plane layout on GPU (packed saves ~398 MB VRAM on Inkling-2) |
| `LEANSONIC_PREFILL_CHUNK` | `--prefill-chunk` | `memory.prefill_chunk` | Chunked prefill slice size in tokens (64-aligned) |
| `LEANSONIC_Q38_ENGRAM` | `--engram` | `memory.engram_policy` | Qwen3.8 Engram / PLE table placement policy across VRAM and Host RAM |
| `LEANSONIC_Q38_ENGRAM_HEADROOM_GIB` | `--engram-headroom-gib` | `memory.engram_headroom_gib` | VRAM headroom in GiB reserved before pinning Engram rows on GPU |
| `LEANSONIC_ENGRAM_SSD_SOURCE` | `--engram-ssd-source` | `memory.engram_ssd_source` | Optional external safetensors directory providing original BF16/FP8 Engram shards for `--engram-ssd` |
| `LEANSONIC_PROMPT_PARK_GIB` | `--prompt-park-gib` | `memory.prompt_park_gib` | Host-RAM budget in GiB for 0-ULP PromptParkPool long-context snapshot parking |
| `LEANSONIC_PROMPT_PARK_MODE` | `--prompt-park-mode` | `memory.prompt_park_mode` | Prompt parking routing mode (`auto`, `stream`, `image`) for RAM vs bounded-RAM `StreamingDiskEvictor` |
| `LEANSONIC_PROMPT_PARK_DISK_DIR` | `--prompt-park-disk-dir` | `memory.prompt_park_disk_dir` | Non-volatile NVMe directory for bounded-RAM `StreamingDiskEvictor` prompt parking (rejects `tmpfs`/`ramfs`) |
| `LEANSONIC_PROMPT_PARK_DISK_GIB` | `--prompt-park-disk-gib` | `memory.prompt_park_disk_gib` | Disk budget in GiB for `StreamingDiskEvictor` prompt parking cache (default `32`) |
| `LEANSONIC_VRAM_RESERVE_MIB` | `--vram-reserve-mib` | `memory.vram_reserve_mib` | Safety VRAM reserve in MiB kept free for CUDA driver and allocator headroom |
| `LEANSONIC_SPEC_K` | `--spec` | `speculative.spec_depth` | Speculative draft depth (0 = solo, 1..16, or "auto" adaptive DraftPolicy) |
| `LEANSONIC_Q38_MTP_VOCAB` | `--mtp-vocab` | `speculative.mtp_vocab` | Qwen3.8 MTP draft vocabulary size (0 = auto, 32768 = compact, 248320 = full) |
| `LEANSONIC_SPEC_COPY` | `--spec-copy` | `speculative.spec_copy` | Enable zero-weight SuffixDrafter context-copy speculative proposals |
| `LEANSONIC_CERT_HEAD` | `--cert-head` | `speculative.certified_head` | Enable outward-rounded Cauchy-Schwarz certified proxy greedy LM head (0-ULP) |
| `LEANSONIC_CERT_HEAD_TOPK` | `--cert-head-topk` | `speculative.certified_head_topk` | Enable lossless 0-ULP Top-K (1 <= K <= 64) Cauchy-Schwarz certified proxy LM head for sampling |
| `LEANSONIC_TOP_K` | `--top-k` | `speculative.sampling_top_k` | Sampling Top-K cutoff for lossless 0-ULP certified LM head and top-k/top-p shortlist |
| `LEANSONIC_REPLAY_SSM` | `--replay-ssm` | `speculative.replay_ssm` | Enable RecoverSSM/ReplaySSM read-only GDN speculative verify (0 B state snapshot, 0-ULP) |
| `LEANSONIC_PCTREE` | `--pctree` | `speculative.pctree` | Enable opt-in PCTree parent-conditioned draft tree allocation within B <= 16 (0-ULP) |
| `LEANSONIC_PCTREE_BRANCH_TAU_PCT` | `--pctree-branch-tau-pct` | `speculative.pctree_branch_tau_pct` | PCTree parent confidence threshold in percent below which sibling width is allocated (10..95, default 55) |
| `LEANSONIC_PCTREE_MAX_DEPTH` | `--pctree-max-depth` | `speculative.pctree_max_depth` | PCTree maximum speculative draft tree depth within single-tile B <= 16 budget (2..15, default 7) |
| — | `--host` | `serving.host` | Bind address for OpenAI-compatible HTTP/SSE server |
| — | `--port` | `serving.port` | TCP listen port for OpenAI-compatible HTTP/SSE server |
| `LEANSONIC_SEQS` | `--slots` | `serving.max_slots` | Maximum concurrent serving / multi-sequence slots C |
| `LEANSONIC_CPU_GOVERNOR` | `--cpu-governor` | `serving.cpu_governor` | Enable cooperative host CPU governor with 3-sample median hysteresis |
| `LEANSONIC_CPU_MOE_THREADS` | `--cpu-moe-threads` | `serving.cpu_moe_threads` | Worker thread count for CPU MoE offload (0 = auto-detect) |
| `LEANSONIC_POOL_WARM` | `--pool-warm` | `serving.pool_warm` | Enable CPU L2/L3 worker-pool cache warm-up during spilled MoE inference |
| — | `--enable-vram-endpoint` | `serving.enable_vram_endpoint` | Expose loopback-only POST /v1/vram cooperative VRAM resize endpoint |

## 4. Complete Inventory of Internal Kernel / Debug / Benchmark `LEANSONIC_*` Overrides

For full transparency (enforced mechanically by `crates/leansonic-core/tests/config_docs_coverage.rs`), every remaining internal kernel, ablation, and diagnostic `LEANSONIC_*` environment variable present in `crates/` is cataloged below. These are intended for kernel developers, CI parity gates, and roofline profiling—not routine deployment.

### Attention / KV Cache / ShortConv Kernel Overrides

`LEANSONIC_ATTN_Q8_16`, `LEANSONIC_ATTN_Q8_16_MASK`, `LEANSONIC_ATTN_SPLIT`, `LEANSONIC_ATTN_SPLIT_DECODE`, `LEANSONIC_ATTN_SPLIT_DECODE_GLOBAL`, `LEANSONIC_COMBINE_CONV`, `LEANSONIC_CONV_PAIR`, `LEANSONIC_DOWN_CONV_FUSE`, `LEANSONIC_FLASH_SPLIT96`, `LEANSONIC_G1_ATTN`, `LEANSONIC_INK2_SPLIT_I8_U2`, `LEANSONIC_KV_CONV_PREP`, `LEANSONIC_PAR_CONV`, `LEANSONIC_SHORT_ATTN`, `LEANSONIC_SINGLE_SWEEP_MIN_CTX`, `LEANSONIC_SINGLE_SWEEP_VERIFY_GQA`, `LEANSONIC_SOLO_CONV_FUSE`, `LEANSONIC_SPARSE_KV_ALPHA`, `LEANSONIC_SPARSE_KV_BUDGET_MIB`, `LEANSONIC_SPARSE_KV_WHT4`, `LEANSONIC_SPLIT_FUSED_ATTN`, `LEANSONIC_TC_ATTN`, `LEANSONIC_VERIFY_DOWN_CONV`, `LEANSONIC_WO_CONV_B8`, `LEANSONIC_WO_CONV_SOLO`

### Benchmarking / Testing / Diagnostics

`LEANSONIC_BENCH_CTX`, `LEANSONIC_BENCH_DECODE_AT`, `LEANSONIC_BENCH_GEN`, `LEANSONIC_BENCH_INK2_DIR`, `LEANSONIC_BENCH_NEMOCHONK_DIR`, `LEANSONIC_BENCH_Q38_DIR`, `LEANSONIC_CERT_HEAD_DEBUG`, `LEANSONIC_CERT_HEAD_FAULT`, `LEANSONIC_EVAL_DUMP`, `LEANSONIC_EVAL_FORCE`, `LEANSONIC_EXACT_ONLY`, `LEANSONIC_NVTX`, `LEANSONIC_Q38_PROFILE_OUT`, `LEANSONIC_Q38_PROFILE_PROMPTS`, `LEANSONIC_Q38_SPEC_DEBUG`

### Build / Cubin / JIT Overrides

`LEANSONIC_COMMIT`, `LEANSONIC_CUBIN_PATH`, `LEANSONIC_DF2_CUBIN_PATH`, `LEANSONIC_EMIT_UUID`, `LEANSONIC_FLIST_CUBIN_PATH`, `LEANSONIC_FLIST_QUANT_CUBIN`, `LEANSONIC_FORCE_PTX_JIT`, `LEANSONIC_NVRTC_PATH`, `LEANSONIC_PACK`, `LEANSONIC_QWEN38_CUBIN_PATH`, `LEANSONIC_QWEN38_ENGRAM_CUBIN_PATH`, `LEANSONIC_QWEN38_MTP_CUBIN_PATH`, `LEANSONIC_V3_CUBIN`

### MoE / FLIST / Quantization / Offload Kernel Overrides

`LEANSONIC_EXACT_CROSS_SKU_PARITY`, `LEANSONIC_FLIST_GEMV_MAX_B`, `LEANSONIC_FLIST_NO_PREDECODE`, `LEANSONIC_FLIST_PREDECODE`, `LEANSONIC_FUSE_ROUTER`, `LEANSONIC_GATE_CACHE_MIB`, `LEANSONIC_GATE_SINGLE_LAYOUT`, `LEANSONIC_HOT_EXPERT_POOL`, `LEANSONIC_HYBRID_CPU_SHARE`, `LEANSONIC_HYBRID_DECODE`, `LEANSONIC_HYBRID_DECODE_CPU_SHARE`, `LEANSONIC_HYBRID_SPILLED`, `LEANSONIC_MAX_RESIDENT_LAYERS`, `LEANSONIC_MOE_DOWN_SLICES`, `LEANSONIC_MOE_DOWN_XW`, `LEANSONIC_MOE_DP4A`, `LEANSONIC_MOE_I8_MIN_ROWS`, `LEANSONIC_MXFP8_DEVICE_U4`, `LEANSONIC_MXFP8_DIRECT_ALL`, `LEANSONIC_MXFP8_LOOKUP_PREFILL`, `LEANSONIC_MXFP8_LOOKUP_UP`, `LEANSONIC_MXFP8_PREFILL`, `LEANSONIC_NO_MIXED`, `LEANSONIC_NO_MOE_I8`, `LEANSONIC_NVFP4_PREFILL_1TERM`, `LEANSONIC_NVFP4_T160_MIN`, `LEANSONIC_PAR_TOPK`, `LEANSONIC_Q4_DEDUP_LAYERS`, `LEANSONIC_Q4_DENSE_QUANT`, `LEANSONIC_Q4_DF2_PRUNE_EMPTY_SPLITS`, `LEANSONIC_Q4_MAX_PF_BATCH`, `LEANSONIC_Q4_MOE_RESIDENT_FIRST`, `LEANSONIC_Q4_NVFP4_PREFILL`, `LEANSONIC_Q4_PF_FP8`, `LEANSONIC_Q4_PF_GDN_BF16`, `LEANSONIC_Q4_PF_HC_BF16`, `LEANSONIC_Q4_PF_POOL_COOP`, `LEANSONIC_Q4_PF_STAGE`, `LEANSONIC_Q4_PF_W4A4_1TERM`, `LEANSONIC_Q4_PF_W4A4_UP_1TERM`, `LEANSONIC_Q4_PF_W8`, `LEANSONIC_Q4_PF_WY_FP8`, `LEANSONIC_Q4_SH_OVERLAP`, `LEANSONIC_Q4_TC_MOE`, `LEANSONIC_ROUTER_B8`, `LEANSONIC_ROUTER_B9`, `LEANSONIC_ROUTER_GEMV`, `LEANSONIC_ROUTER_REGX`, `LEANSONIC_SPILLED_MODE`, `LEANSONIC_STAGE_HOST_UP`, `LEANSONIC_TC_MXFP8`, `LEANSONIC_TC_NVFP4`, `LEANSONIC_TERNARY_DOWN`, `LEANSONIC_TERNARY_UP`, `LEANSONIC_TOPK_GROUPS`, `LEANSONIC_TOPK_GROUPS_PAR`, `LEANSONIC_VERIFY_MOE`, `LEANSONIC_VRAM_ARENA`, `LEANSONIC_VRAM_BUDGET_MIB`

### Qwen3.8 / Engram / GDN / QSA Kernel Overrides

`LEANSONIC_ASYNC_GDN_COMMIT`, `LEANSONIC_BASIN_KV`, `LEANSONIC_BASIN_KV_DIRECT_IO`, `LEANSONIC_BASIN_KV_IO_THREADS`, `LEANSONIC_BASIN_KV_LOOKAHEAD`, `LEANSONIC_BASIN_KV_NVME_DIR`, `LEANSONIC_BASIN_KV_RAM_CACHE_MIB`, `LEANSONIC_BASIN_KV_TIER`, `LEANSONIC_BOUNDED_KV_H`, `LEANSONIC_BOUNDED_KV_M`, `LEANSONIC_BOUNDED_KV_S`, `LEANSONIC_BOUNDED_KV_W`, `LEANSONIC_CERTIFIED_ROUNDING`, `LEANSONIC_DF2_WIDE_GEMM`, `LEANSONIC_DMTP_FIXED_K`, `LEANSONIC_ENGRAM_SSD`, `LEANSONIC_ENGRAM_SSD_CACHE_MIB`, `LEANSONIC_GDN_COMMIT_CTAS`, `LEANSONIC_GDN_REST_QUANT`, `LEANSONIC_PLE_QUANT`, `LEANSONIC_NO_GDNOUT_I8`, `LEANSONIC_NO_GDN_WY`, `LEANSONIC_NO_HC_I8`, `LEANSONIC_NO_QSA_I8`, `LEANSONIC_NO_Z24`, `LEANSONIC_Q38_DEMOTE`, `LEANSONIC_Q38_DUALSLOT_SSM`, `LEANSONIC_Q38_ENGRAM_THP`, `LEANSONIC_Q38_ENGRAM_VRAM_RESERVE_MIB`, `LEANSONIC_Q38_FLIST_MSPLITS`, `LEANSONIC_Q38_KV`, `LEANSONIC_Q38_MAX_CTX`, `LEANSONIC_Q38_MOE_RESIDENT_FIRST`, `LEANSONIC_Q38_PREFIX_REUSE`, `LEANSONIC_Q38_QSA_PREFETCH_U4`, `LEANSONIC_Q38_SERIAL_PREFILL`, `LEANSONIC_Q38_TC_B8_MIN_B`, `LEANSONIC_Q38_WIDE_MIN_ROWS`, `LEANSONIC_Q4_BF16_QSA_2Q_PDL`, `LEANSONIC_Q4_NVFP4_TC_DECODE`, `LEANSONIC_Q4_QSA_PREFETCH_U4`, `LEANSONIC_Q4_REDUCE_SPEC`, `LEANSONIC_QSA_FP4_TC`, `LEANSONIC_QSA_INT_MAX`, `LEANSONIC_TEST_PLANTED_FAULT_845`, `LEANSONIC_TEST_PLANTED_FAULT_871`

### NemoChonk-Nano-95B Offload / MTP / DualSlotReplaySSM / Pro 4500 Overrides (`#1270`)

`LEANSONIC_NC_1303_MODE`, `LEANSONIC_NC_16GB_WIDE_1716`, `LEANSONIC_NC_ABBA`, `LEANSONIC_NC_BG_PROMOTE_MAX`, `LEANSONIC_NC_CACHE_SLOTS`, `LEANSONIC_NC_CPU_COLD_MOE`, `LEANSONIC_NC_CPU_MAX_MISSES`, `LEANSONIC_NC_CPU_THREADS`, `LEANSONIC_NC_DEDUP_5WARP_1724`, `LEANSONIC_NC_DENSE_QUANT`, `LEANSONIC_NC_DISABLE_MTP`, `LEANSONIC_NC_DSA_MS_IDX_1702`, `LEANSONIC_NC_DSA_PASS1_16X4`, `LEANSONIC_NC_DUAL_BUS`, `LEANSONIC_NC_DUAL_BUS_PCIE_MAX`, `LEANSONIC_NC_DUAL_SPLIT`, `LEANSONIC_NC_ELASTIC_COOLDOWN`, `LEANSONIC_NC_ELASTIC_HIGH_MIB`, `LEANSONIC_NC_ELASTIC_INTERVAL`, `LEANSONIC_NC_ELASTIC_LOW_MIB`, `LEANSONIC_NC_ELASTIC_MAX_SLOTS`, `LEANSONIC_NC_ELASTIC_MIN_SLOTS`, `LEANSONIC_NC_ELASTIC_STEP_SLOTS`, `LEANSONIC_NC_ELASTIC_VRAM`, `LEANSONIC_NC_GDP_WY`, `LEANSONIC_NC_GRAMMAR_ARGMAX_FAST`, `LEANSONIC_NC_GRAMMAR_GPU_MASKED`, `LEANSONIC_NC_GRAMMAR_NVFP4_MASKED`, `LEANSONIC_NC_GRAMMAR_NVFP4_SPARSE_TILE`, `LEANSONIC_NC_HOST_EMBED`, `LEANSONIC_NC_KV_INT8`, `LEANSONIC_NC_LOOKAHEAD`, `LEANSONIC_NC_MTP`, `LEANSONIC_NC_MTP_ADAPTIVE_TAU`, `LEANSONIC_NC_MTP_DEFER_SYNC`, `LEANSONIC_NC_MTP_DEPTH`, `LEANSONIC_NC_MTP_E_FIRST`, `LEANSONIC_NC_MTP_GPU_CHAIN`, `LEANSONIC_NC_MTP_NORMED_H`, `LEANSONIC_NC_NON_GRAPH_CERT_HEAD`, `LEANSONIC_NC_NVFP4_LMHEAD_8R`, `LEANSONIC_NC_OFFLOAD`, `LEANSONIC_NC_PATTERN_MAX_B`, `LEANSONIC_NC_PREFILL_MACRO`, `LEANSONIC_NC_PREFIX_COPY_MODE`, `LEANSONIC_NC_PREFIX_EXACT_RESEND`, `LEANSONIC_NC_PREFIX_REUSE`, `LEANSONIC_NC_ROLLBACK`, `LEANSONIC_NC_VERIFY_GRAPH`, `LEANSONIC_NC_VERIFY_IDX_SHARE`, `LEANSONIC_NC_VERIFY_MQA_BATCH`, `LEANSONIC_NC_VERIFY_PASS2_BATCH`, `LEANSONIC_NC_WIDE_SUFFIX`

### Serving / Multi-Sequence / Scheduler / Miscellaneous Overrides

`LEANSONIC_C3072_R1`, `LEANSONIC_CPU_GOVERNOR_FLOOR`, `LEANSONIC_CTRL_R1`, `LEANSONIC_CUDA_STACK_BYTES`, `LEANSONIC_DISABLE_CUBLASLT_NVFP4`, `LEANSONIC_DISK_RESTORE_PIPELINE`, `LEANSONIC_DISK_RESTORE_THP`, `LEANSONIC_DISK_SHA256_THREADS`, `LEANSONIC_DORY2_C2_CHUNK_FORK_1720`, `LEANSONIC_DORY2_GAMMA`, `LEANSONIC_DORY2_MS_IMMA_1714`, `LEANSONIC_DORY2_MS_JSON_GPU_1706`, `LEANSONIC_DORY2_NO_GRAPH`, `LEANSONIC_DYNAMIC_EXPERT_PRUNE_BPS`, `LEANSONIC_ENGRAM_SSD_IOURING`, `LEANSONIC_EVICT_VRAM_PAGE_CACHE`, `LEANSONIC_GPU`, `LEANSONIC_IDLE_CKPT_PREFER_DELTA`, `LEANSONIC_INK2_PREFIX_REUSE`, `LEANSONIC_LIVE_TAIL_ONLY_PREFILL`, `LEANSONIC_LONG_SPLITS`, `LEANSONIC_MG_16GB_RECIPE`, `LEANSONIC_MG_BASIN_KV`, `LEANSONIC_MG_BASIN_LOCAL`, `LEANSONIC_MG_BASIN_STAGE_REUSE`, `LEANSONIC_MG_BASIN_W`, `LEANSONIC_MG_CONCURRENCY`, `LEANSONIC_MG_DF2_GRAPH`, `LEANSONIC_MG_DF2_SKIP_PREFILL_TAPS`, `LEANSONIC_MG_FITQ2_NATIVE_HEAD`, `LEANSONIC_MG_FUSED_SCALE_ARGMAX`, `LEANSONIC_MG_HOST_MAPPED`, `LEANSONIC_MG_MAX_CHUNK`, `LEANSONIC_MG_NVFP4_BASE`, `LEANSONIC_MG_PREFIX_REUSE`, `LEANSONIC_MG_RESIDENT_LAYERS`, `LEANSONIC_MG_SOLO_ADAPTIVE`, `LEANSONIC_MG_SOLO_SPLITKV_WIDE`, `LEANSONIC_MG_SOLO_VERIFY_K`, `LEANSONIC_MG_SPLITKV_SPLITS`, `LEANSONIC_MG_SWA_BLOCK_SHARE`, `LEANSONIC_MG_SWA_CHECKPOINTS`, `LEANSONIC_MG_SWA_EXACT_REUSE`, `LEANSONIC_MG_SWA_LIVE_EXACT`, `LEANSONIC_MG_SWA_RETAIN_SHARED`, `LEANSONIC_MG_UNIFIED_SWIZ`, `LEANSONIC_MG_WIDE_LM_HEAD`, `LEANSONIC_MS_GEMM`, `LEANSONIC_MS_GRAPH`, `LEANSONIC_NO_OPROJ_I8`, `LEANSONIC_NO_PDL`, `LEANSONIC_NO_SERVE_WARMUP`, `LEANSONIC_NO_VERIFY_TC16`, `LEANSONIC_NVFP4_UNIFIED_CACHE`, `LEANSONIC_NVFP4_UNIFIED_PREWARM`, `LEANSONIC_PAR_ARGMAX`, `LEANSONIC_PDL`, `LEANSONIC_PDL_ALL`, `LEANSONIC_PREFILL_ARENA`, `LEANSONIC_PREFILL_EARLY_STOP`, `LEANSONIC_PREFILL_YIELD_CHUNK`, `LEANSONIC_PREFILL_YIELD_DECODE_WINDOWS`, `LEANSONIC_Q4_BATCH_THINK_SPEC`, `LEANSONIC_Q4_BCAST_MODE`, `LEANSONIC_Q4_PF_CHUNK_32G`, `LEANSONIC_Q4_QSA_FUSED_VERIFY`, `LEANSONIC_Q8_R8_B8`, `LEANSONIC_RAM_BYPASS_ALLOW_VMM`, `LEANSONIC_RAM_BYPASS_DEFER_LEADER`, `LEANSONIC_RAM_BYPASS_SINGLE_FLIGHT_DELTA`, `LEANSONIC_SC_SAVE_FUSE`, `LEANSONIC_SEQ_GRAPH`, `LEANSONIC_SERIAL_DRAFTS`, `LEANSONIC_SERIAL_PREFILL`, `LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP`, `LEANSONIC_SINGLE_FLIGHT_MODE`, `LEANSONIC_SINGLE_FLIGHT_PREFIX`, `LEANSONIC_SINGLE_FLIGHT_TWO_STAGE_MIN_GAP`, `LEANSONIC_TC_BF16`, `LEANSONIC_TC_PREFILL`, `LEANSONIC_TC_Q8`, `LEANSONIC_VMM_COMP_GENERIC`, `LEANSONIC_VMM_COW_KV`

### Speculative Decoding / DFlash2 / MTP / CertHead Tuning

`LEANSONIC_DF2_AUX_OVERLAP`, `LEANSONIC_DF2_BATCH`, `LEANSONIC_DF2_CAUSAL`, `LEANSONIC_DF2_COMPACT_VOCAB`, `LEANSONIC_DF2_DCUT_TAU`, `LEANSONIC_DF2_FP32_KV`, `LEANSONIC_DF2_FRSPEC_VOCAB`, `LEANSONIC_DF2_GQA4X8`, `LEANSONIC_DF2_HEAD`, `LEANSONIC_DF2_HEAD_BLOCKS`, `LEANSONIC_DF2_KV`, `LEANSONIC_DF2_MAX_SEQS`, `LEANSONIC_DF2_MLP`, `LEANSONIC_DF2_PREFILL_BATCH`, `LEANSONIC_DF2_Q8_MLP`, `LEANSONIC_DF2_Q8_WO`, `LEANSONIC_DF2_STEP_TAU`, `LEANSONIC_DF2_TAP_MODE`, `LEANSONIC_DF2_TAU`, `LEANSONIC_DFLASH2`, `LEANSONIC_DRAFTER`, `LEANSONIC_DRAFT_BATCH_UNEMBED`, `LEANSONIC_MS_DRAFT_MAX`, `LEANSONIC_MTP_SPLIT_MIN`, `LEANSONIC_MTP_STEP_TAU`, `LEANSONIC_MTP_TAU`, `LEANSONIC_MTP_W1_VRAM`, `LEANSONIC_PATTERN_EXTRAP`, `LEANSONIC_PCTREE_MAX_B`, `LEANSONIC_PCTREE_MIN_Q`, `LEANSONIC_Q38_MTP_CACHE_ADMIT`, `LEANSONIC_Q38_MTP_CACHE_MIB`, `LEANSONIC_Q38_MTP_CACHE_SEEN`, `LEANSONIC_Q38_MTP_MOE`, `LEANSONIC_Q38_MTP_POS`, `LEANSONIC_Q38_MTP_PROMPT`, `LEANSONIC_Q38_MTP_TOKENS`, `LEANSONIC_Q38_MTP_VOCAB_FALLBACK`, `LEANSONIC_Q38_MTP_VOCAB_FILE`, `LEANSONIC_Q38_MTP_WARM`, `LEANSONIC_Q38_SPEC_AUTO`, `LEANSONIC_Q38_SPEC_K`, `LEANSONIC_Q38_SPEC_RESERVE`, `LEANSONIC_SERVE_SPEC_MAX`, `LEANSONIC_SPEC_COPY_MAX`, `LEANSONIC_SPEC_PAUSE`, `LEANSONIC_SPEC_SPILLED_K`, `LEANSONIC_SPEC_SPILLED_MATCH`, `LEANSONIC_SPEC_TAU`, `LEANSONIC_SUFFIX_BATCH_MAX_C`, `LEANSONIC_SUFFIX_BURST`


### Qwen4 single-slot adaptive verification

Set `LEANSONIC_Q4_ADAPTIVE_Q6` to `1` before loading Qwen4-35B-A3B on any Blackwell `sm_120+` GPU (PresetB-Q6Q8, INT8 or NVFP4 KV, one slot, no spill). Leave W8 and FP8 prefill enabled. The engine rejects incompatible loads and multi-slot initialization when opted in. Unset the flag and reload to restore the default layout and policy.

Decode, verification and short prefill share 140 Q6 attention planes. Long prefill keeps the resident FP8 planes. With greedy `--spec auto`, DFlash2, native MTP and the default Weaver Tree settings, the controller uses recent GPU time and accepted prefixes to decide whether to call MTP and how many rows to verify. The verifier still decides every emitted token. Timing can change the number of windows across runs.


### `ExpPack` Lossless BF16 KV Compression & Multi-Session `PromptParkPool` (`#1425`)

- `LEANSONIC_EXPPACK_KV` (default `1` / ON; set `0` or `false` to store uncompressed BF16 KV): enables `0-ULP` lossless `rotl16(x, 1)` exponent-plane separation + 10-bit canonical Huffman compression (`ExpPack`) for Host-RAM multi-session `PromptParkPool` snapshots in `Muse-Glimmer-1.5` and `Mistral-5-Nano (NemoChonk)`.

- `LEANSONIC_HIVE_TOKEN` (default unset; mandatory for `leansonic hive serve-coord` / `worker` / `sync`): shared bearer secret verified in constant time by Lean 4 `hive_auth_role_admit_1498_ir` for loopback private coordinator authentication (`Issue #1498` Phase 2).
- `LEANSONIC_HIVE_PUBLISH_OPT_IN` (default unset / `0`; set `1` together with `--execute`): explicit owner opt-in required by the isolated `leansonic hive publish` Issue publisher (`hive_publish_admit_1498_ir`, dry-run by default; never read by GPU workers).
- `LEANSONIC_HIVE_BOOT_ID` (optional fallback on non-Linux hosts without `/proc/sys/kernel/random/boot_id`): boot-session identifier hashed for Lean 4 reboot-safe lease reclamation (`hive_lease_reclaimable_1498_ir`).
- `LEANSONIC_HIVE_HOST_ID` (optional private host identifier override for multi-host `hive worker` / `serve-coord`): hashed strictly in coordinator RAM to scope reboot lease reclamation per physical host (`hive_cross_host_unexpired_lease_never_reclaimed_1498`); never emitted to public receipts or ledger JSON.
- `LEANSONIC_REASONING_LOOP_WATCH` (default `0` / OFF; set `1` or `true` to opt in): enables the zero-allocation `O(1)` 5-token shingle `ReasoningNgramWatch1739` reasoning-channel repetition guard (`Issue #1739`, backed by Lean 4 `reasoning_loop_watch_should_close_1739_ir`) to force-close degenerate unspaced CJK or shuffled-phrase thinking loops without touching fenced code, JSON, or Markdown tables.
- `LEANSONIC_MG_DF2_C2_TREE` (default `1` / ON; set `0` or `false` to force linear `C = 2` verification): controls the `+0 B` VRAM 2-stream (`C = 2, verify_k < 16`) shared 32-row `DFlash-2` tree draft & logical-position `0-ULP` Split-KV tree verify pass (`Issue #1740`, backed by Lean 4 `mg_df2_c2_tree_enabled_1740_ir`).
- `LEANSONIC_FITQ2_MT32_MODE` (default `auto` / `mt32`; `mt64` or `mt16x2` for `ABCCBA` A/B benchmarking): selects the `FITQ 2.0` `16 < M <= 32` `s8x8 IMMA.16832` tile dispatch (`Issue #1741`, backed by Lean 4 `fitq2_imma_tile_m_1741_ir` and `fitq2_mt32_sm120_32kib_carveout_1741`).
