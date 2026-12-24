/-
  LeanSonic v2.0.0 — Formal Self-Documented `config.json` Schema (Issue #410)
  ===========================================================================
  Single Source of Truth (SSOT) for LeanSonic's unified `schema_version: "2.0"`
  configuration grammar. Every parameter carries:
    - `group`, `name`
    - `description`, `rangeDesc` (human-readable Self-Documented JSON fields)
    - `domain` (algebraic value-range specification)
    - `defaultVal` (Lean-proved to satisfy `valueInDomain`)
    - `cliFlag`, `legacyEnvVar` (unique 1-to-1 CLI & legacy env-var mapping)

  Compile-time formal theorems (0 `sorry`, 0 `native_decide`, 0 custom `axiom`):
    1. `config_defaults_in_range`    — every `Default` satisfies its own `Domain`
    2. `config_unique_param_keys`    — all `(group, name)` pairs are pairwise distinct
    3. `config_unique_cli_flags`     — all non-empty CLI flags are pairwise distinct
    4. `config_unique_legacy_envs`   — all non-empty legacy `LEANSONIC_*` env vars are distinct
    5. `config_non_empty_docs`       — every parameter has non-empty `Description` and `Range`
    6. `config_precedence_laws`      — `CLI > config.json > Default` is associative & deterministic
-/
import LeanSonic.Axioms

namespace LeanSonic.ConfigSchema

/-- Canonical configuration schema version emitted into every `config.json`. -/
def schemaVersion : String := "2.0"

/-- Algebraic domain of a configuration parameter. -/
inductive ParamDomain where
  | natRange (lo hi : Nat)
  | natSet (allowed : List Nat)
  | natRangeOrAuto (lo hi : Nat)
  | boolVal
  | enumStr (allowed : List String)
  | optPath
  | nonEmptyStr
deriving DecidableEq, Repr

/-- Typed JSON scalar value for defaults and settings. -/
inductive ParamValue where
  | vNat (n : Nat)
  | vBool (b : Bool)
  | vStr (s : String)
  | vNull
deriving DecidableEq, Repr

/-- Decidable domain membership predicate (mirrored 1-to-1 by the Rust validator). -/
def valueInDomain : ParamDomain → ParamValue → Bool
  | .natRange lo hi, .vNat n => decide (lo ≤ n ∧ n ≤ hi)
  | .natSet allowed, .vNat n => allowed.contains n
  | .natRangeOrAuto lo hi, .vNat n => decide (lo ≤ n ∧ n ≤ hi)
  | .natRangeOrAuto _ _, .vStr s => decide (s == "auto")
  | .boolVal, .vBool _ => true
  | .enumStr allowed, .vStr s => allowed.contains s
  | .optPath, .vNull => true
  | .optPath, .vStr s => decide (s.length > 0)
  | .nonEmptyStr, .vStr s => decide (s.length > 0)
  | _, _ => false

/-- Complete SSOT specification of one Self-Documented `config.json` parameter. -/
structure ParamSpec where
  group        : String
  name         : String
  description  : String
  rangeDesc    : String
  domain       : ParamDomain
  defaultVal   : ParamValue
  cliFlag      : String
  legacyEnvVar : String
deriving DecidableEq, Repr

/-- Canonical v2.0.0 parameter catalog (`4` groups, `25` parameters). -/
def configCatalog : List ParamSpec :=
  [ -- Group 1: `model`
    { group := "model", name := "weights"
    , description := "Path to model weights directory or GGUF (FLIST v1/v2, NVFP4, FP8, Qwen3.8, Mistral-5-Nano, Muse-Glimmer-1.5, or Dory2.0-4B)"
    , rangeDesc := "non-empty filesystem path | null"
    , domain := .optPath, defaultVal := .vNull
    , cliFlag := "--weights", legacyEnvVar := "LEANSONIC_Q38_MODEL" }
  , { group := "model", name := "dflash2_dir"
    , description := "Optional path to DFlash 2 block-drafter weights directory (Inkling-2-Mini, Qwen4-35B-A3B, or Muse-Glimmer-1.5)"
    , rangeDesc := "non-empty filesystem path | null"
    , domain := .optPath, defaultVal := .vNull
    , cliFlag := "--dflash2-dir", legacyEnvVar := "LEANSONIC_DFLASH2_DIR" }
  , { group := "model", name := "max_context"
    , description := "Maximum context length in tokens allocated for KV / attention state"
    , rangeDesc := "128 to 1048576"
    , domain := .natRange 128 1048576, defaultVal := .vNat 16384
    , cliFlag := "--ctx", legacyEnvVar := "LEANSONIC_CTX" }
  , { group := "model", name := "effort"
    , description := "Reasoning effort level for chat templates"
    , rangeDesc := "\"none\" | \"low\" | \"high\""
    , domain := .enumStr ["none", "low", "high"], defaultVal := .vStr "none"
    , cliFlag := "--effort", legacyEnvVar := "" }
  , { group := "model", name := "loop_adapter"
    , description := "Optional path to Qwen3.8 / Qwen4 modular Looped Adapter"
    , rangeDesc := "non-empty filesystem path | null"
    , domain := .optPath, defaultVal := .vNull
    , cliFlag := "--loop-adapter", legacyEnvVar := "LEANSONIC_LOOP_ADAPTER" }
  , { group := "model", name := "loop_passes"
    , description := "Looped Adapter passes (1 = 0-ULP bypass, 2/3 = looped, auto = thinking)"
    , rangeDesc := "\"1\" | \"2\" | \"3\" | \"auto\""
    , domain := .enumStr ["1", "2", "3", "auto"], defaultVal := .vStr "auto"
    , cliFlag := "--loop-passes", legacyEnvVar := "LEANSONIC_LOOP_PASSES" }

  -- Group 2: `memory`
  , { group := "memory", name := "kv_cache"
    , description := "KV cache storage precision (auto selects optimal format per architecture)"
    , rangeDesc := "\"auto\" | \"fp16\" | \"int8\" | \"nvfp4\""
    , domain := .enumStr ["auto", "fp16", "int8", "nvfp4"], defaultVal := .vStr "auto"
    , cliFlag := "--kv", legacyEnvVar := "LEANSONIC_KV" }
  , { group := "memory", name := "prefill_dense_nvfp4"
    , description := "Opt-in Qwen4 selective Dense NVFP4 (mxf4nvf4) + GDN WY FP8 TC prefill acceleration (off preserves 0-ULP)"
    , rangeDesc := "\"off\" | \"auto\" | \"1term\" | \"2term\""
    , domain := .enumStr ["off", "auto", "1term", "2term"], defaultVal := .vStr "off"
    , cliFlag := "--prefill-dense-nvfp4", legacyEnvVar := "LEANSONIC_PREFILL_DENSE_NVFP4" }
  , { group := "memory", name := "sparse_kv"
    , description := "Enable O(1) bounded-VRAM BasinKV sparse KV offload to Host RAM for long context"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool false
    , cliFlag := "--sparse-kv", legacyEnvVar := "LEANSONIC_SPARSE_KV" }
  , { group := "memory", name := "memt_sidecar"
    , description := "Optional path to MemT persistent external memory sidecar weights (.safetensors)"
    , rangeDesc := "non-empty filesystem path | null"
    , domain := .optPath, defaultVal := .vNull
    , cliFlag := "--memt-sidecar", legacyEnvVar := "LEANSONIC_MEMT_SIDECAR" }
  , { group := "memory", name := "memt_state"
    , description := "Optional path to portable 12.58 MB MemT memory_state.safetensors file"
    , rangeDesc := "non-empty filesystem path | null"
    , domain := .optPath, defaultVal := .vNull
    , cliFlag := "--memt-state", legacyEnvVar := "LEANSONIC_MEMT_STATE" }
  , { group := "memory", name := "sparse_kv_window"
    , description := "GPU working-set window size W (tokens) when sparse_kv is enabled"
    , rangeDesc := "256 to 65536"
    , domain := .natRange 256 65536, defaultVal := .vNat 2048
    , cliFlag := "--sparse-kv-w", legacyEnvVar := "LEANSONIC_SPARSE_KV_W" }
  , { group := "memory", name := "sparse_kv_host_format"
    , description := "Host-RAM KV compression format for BasinKV offload"
    , rangeDesc := "\"wht4\" | \"i8\""
    , domain := .enumStr ["wht4", "i8"], defaultVal := .vStr "wht4"
    , cliFlag := "--sparse-kv-format", legacyEnvVar := "LEANSONIC_SPARSE_KV_HOST_FORMAT" }
  , { group := "memory", name := "bounded_kv"
    , description := "Opt-in S+M+W+H Cosine KV Merging with log(w_j) bias (off=0-ULP)"
    , rangeDesc := "\"off\" | \"merge\""
    , domain := .enumStr ["off", "merge"], defaultVal := .vStr "off"
    , cliFlag := "--bounded-kv", legacyEnvVar := "LEANSONIC_BOUNDED_KV" }
  , { group := "memory", name := "recall_store"
    , description := "Cold-SSD directory for session-isolated BM25/RRF episodic recall"
    , rangeDesc := "non-empty filesystem path | null"
    , domain := .optPath, defaultVal := .vNull
    , cliFlag := "--recall-store", legacyEnvVar := "LEANSONIC_RECALL_STORE" }
  , { group := "memory", name := "gpu_scales"
    , description := "Expert scale plane layout on GPU (packed saves ~398 MB VRAM on Inkling-2)"
    , rangeDesc := "\"packed\" | \"raw\""
    , domain := .enumStr ["packed", "raw"], defaultVal := .vStr "packed"
    , cliFlag := "--gpu-scales", legacyEnvVar := "LEANSONIC_GPU_SCALES" }
  , { group := "memory", name := "prefill_chunk"
    , description := "Chunked prefill slice size in tokens (64-aligned)"
    , rangeDesc := "64 | 128 | 256 | 512 | 1024"
    , domain := .natSet [64, 128, 256, 512, 1024], defaultVal := .vNat 512
    , cliFlag := "--prefill-chunk", legacyEnvVar := "LEANSONIC_PREFILL_CHUNK" }
  , { group := "memory", name := "engram_policy"
    , description := "Qwen3.8 Engram / PLE table placement policy across VRAM and Host RAM"
    , rangeDesc := "\"auto\" | \"vram\" | \"host\" | \"thp\" | \"off\""
    , domain := .enumStr ["auto", "vram", "host", "thp", "off"], defaultVal := .vStr "auto"
    , cliFlag := "--engram", legacyEnvVar := "LEANSONIC_Q38_ENGRAM" }
  , { group := "memory", name := "engram_headroom_gib"
    , description := "VRAM headroom in GiB reserved before pinning Engram rows on GPU"
    , rangeDesc := "0 to 128"
    , domain := .natRange 0 128, defaultVal := .vNat 8
    , cliFlag := "--engram-headroom-gib", legacyEnvVar := "LEANSONIC_Q38_ENGRAM_HEADROOM_GIB" }
  , { group := "memory", name := "engram_ssd_source"
    , description := "External directory providing BF16/FP8 Engram shards for --engram-ssd"
    , rangeDesc := "non-empty filesystem path | null"
    , domain := .optPath, defaultVal := .vNull
    , cliFlag := "--engram-ssd-source", legacyEnvVar := "LEANSONIC_ENGRAM_SSD_SOURCE" }
  , { group := "memory", name := "prompt_park_gib"
    , description := "Host-RAM budget in GiB for 0-ULP PromptParkPool long-context snapshot parking"
    , rangeDesc := "0 to 256"
    , domain := .natRange 0 256, defaultVal := .vNat 4
    , cliFlag := "--prompt-park-gib", legacyEnvVar := "LEANSONIC_PROMPT_PARK_GIB" }
  , { group := "memory", name := "prompt_park_mode"
    , description := "Prompt parking mode: auto (RAM then disk), stream (NVMe), or image (RAM)"
    , rangeDesc := "auto | stream | image"
    , domain := .enumStr ["auto", "stream", "image"], defaultVal := .vStr "auto"
    , cliFlag := "--prompt-park-mode", legacyEnvVar := "LEANSONIC_PROMPT_PARK_MODE" }
  , { group := "memory", name := "prompt_park_disk_dir"
    , description := "Non-volatile NVMe directory for StreamingDiskEvictor prompt parking"
    , rangeDesc := "non-empty filesystem path | null"
    , domain := .optPath, defaultVal := .vNull
    , cliFlag := "--prompt-park-disk-dir", legacyEnvVar := "LEANSONIC_PROMPT_PARK_DISK_DIR" }
  , { group := "memory", name := "prompt_park_disk_gib"
    , description := "Disk budget in GiB for StreamingDiskEvictor prompt parking cache"
    , rangeDesc := "0 to 1024"
    , domain := .natRange 0 1024, defaultVal := .vNat 32
    , cliFlag := "--prompt-park-disk-gib", legacyEnvVar := "LEANSONIC_PROMPT_PARK_DISK_GIB" }
  , { group := "memory", name := "vram_reserve_mib"
    , description := "Safety VRAM reserve in MiB kept free for CUDA driver and allocator headroom"
    , rangeDesc := "0 to 65536"
    , domain := .natRange 0 65536, defaultVal := .vNat 512
    , cliFlag := "--vram-reserve-mib", legacyEnvVar := "LEANSONIC_VRAM_RESERVE_MIB" }

  -- Group 3: `speculative`
  , { group := "speculative", name := "spec_depth"
    , description := "Speculative draft depth (0 = solo, 1..16, or \"auto\" adaptive DraftPolicy)"
    , rangeDesc := "0 to 16 | \"auto\""
    , domain := .natRangeOrAuto 0 16, defaultVal := .vNat 0
    , cliFlag := "--spec", legacyEnvVar := "LEANSONIC_SPEC_K" }
  , { group := "speculative", name := "mtp_vocab"
    , description := "Qwen3.8 MTP draft vocabulary size (0 = auto, 32768 = compact, 248320 = full)"
    , rangeDesc := "0 | 32768 | 248320"
    , domain := .natSet [0, 32768, 248320], defaultVal := .vNat 0
    , cliFlag := "--mtp-vocab", legacyEnvVar := "LEANSONIC_Q38_MTP_VOCAB" }
  , { group := "speculative", name := "spec_copy"
    , description := "Enable zero-weight SuffixDrafter context-copy speculative proposals"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool true
    , cliFlag := "--spec-copy", legacyEnvVar := "LEANSONIC_SPEC_COPY" }
  , { group := "speculative", name := "certified_head"
    , description := "Enable outward-rounded Cauchy-Schwarz certified proxy greedy LM head (0-ULP)"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool true
    , cliFlag := "--cert-head", legacyEnvVar := "LEANSONIC_CERT_HEAD" }
  , { group := "speculative", name := "certified_head_topk"
    , description := "Enable lossless 0-ULP Top-K (1 <= K <= 64) Cauchy-Schwarz certified proxy LM head for sampling"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool false
    , cliFlag := "--cert-head-topk", legacyEnvVar := "LEANSONIC_CERT_HEAD_TOPK" }
  , { group := "speculative", name := "sampling_top_k"
    , description := "Sampling Top-K cutoff for lossless 0-ULP certified LM head and top-k/top-p shortlist"
    , rangeDesc := "1 to 64"
    , domain := .natRange 1 64, defaultVal := .vNat 64
    , cliFlag := "--top-k", legacyEnvVar := "LEANSONIC_TOP_K" }
  , { group := "speculative", name := "replay_ssm"
    , description := "Enable RecoverSSM/ReplaySSM read-only GDN speculative verify (0 B state snapshot, 0-ULP)"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool false
    , cliFlag := "--replay-ssm", legacyEnvVar := "LEANSONIC_REPLAY_SSM" }
  , { group := "speculative", name := "pctree"
    , description := "Enable opt-in PCTree parent-conditioned draft tree allocation within B <= 16 (0-ULP)"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool false
    , cliFlag := "--pctree", legacyEnvVar := "LEANSONIC_PCTREE" }
  , { group := "speculative", name := "pctree_branch_tau_pct"
    , description := "PCTree parent confidence threshold in percent below which sibling width is allocated"
    , rangeDesc := "10 to 95"
    , domain := .natRange 10 95, defaultVal := .vNat 55
    , cliFlag := "--pctree-branch-tau-pct", legacyEnvVar := "LEANSONIC_PCTREE_BRANCH_TAU_PCT" }
  , { group := "speculative", name := "pctree_max_depth"
    , description := "PCTree maximum speculative draft tree depth within single-tile B <= 16 budget"
    , rangeDesc := "2 to 15"
    , domain := .natRange 2 15, defaultVal := .vNat 7
    , cliFlag := "--pctree-max-depth", legacyEnvVar := "LEANSONIC_PCTREE_MAX_DEPTH" }

  -- Group 4: `serving`
  , { group := "serving", name := "host"
    , description := "Bind address for OpenAI-compatible HTTP/SSE server"
    , rangeDesc := "non-empty IP or hostname"
    , domain := .nonEmptyStr, defaultVal := .vStr "127.0.0.1"
    , cliFlag := "--host", legacyEnvVar := "" }
  , { group := "serving", name := "port"
    , description := "TCP listen port for OpenAI-compatible HTTP/SSE server"
    , rangeDesc := "1 to 65535"
    , domain := .natRange 1 65535, defaultVal := .vNat 8080
    , cliFlag := "--port", legacyEnvVar := "" }
  , { group := "serving", name := "max_slots"
    , description := "Maximum concurrent serving / multi-sequence slots C"
    , rangeDesc := "1 to 64"
    , domain := .natRange 1 64, defaultVal := .vNat 1
    , cliFlag := "--slots", legacyEnvVar := "LEANSONIC_SEQS" }
  , { group := "serving", name := "cpu_governor"
    , description := "Enable cooperative host CPU governor with 3-sample median hysteresis"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool false
    , cliFlag := "--cpu-governor", legacyEnvVar := "LEANSONIC_CPU_GOVERNOR" }
  , { group := "serving", name := "cpu_moe_threads"
    , description := "Worker thread count for CPU MoE offload (0 = auto-detect)"
    , rangeDesc := "0 to 256"
    , domain := .natRange 0 256, defaultVal := .vNat 0
    , cliFlag := "--cpu-moe-threads", legacyEnvVar := "LEANSONIC_CPU_MOE_THREADS" }
  , { group := "serving", name := "pool_warm"
    , description := "Enable CPU L2/L3 worker-pool cache warm-up during spilled MoE inference"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool false
    , cliFlag := "--pool-warm", legacyEnvVar := "LEANSONIC_POOL_WARM" }
  , { group := "serving", name := "enable_vram_endpoint"
    , description := "Expose loopback-only POST /v1/vram cooperative VRAM resize endpoint"
    , rangeDesc := "true | false"
    , domain := .boolVal, defaultVal := .vBool false
    , cliFlag := "--enable-vram-endpoint", legacyEnvVar := "" }
  ]

-- ============================================================================
-- Compile-Time Formal Theorems (Gate 1 — 0 `sorry`, 0 custom `axiom`)
-- ============================================================================

/-- **Theorem 1 (`default_in_range`)**: Every parameter's `Default` satisfies its own `Domain`. -/
theorem config_defaults_in_range :
    (configCatalog.all (fun p => valueInDomain p.domain p.defaultVal)) = true := by
  decide

/-- **Theorem 2 (`unique_param_keys`)**: All `(group, name)` keys are pairwise distinct. -/
theorem config_unique_param_keys :
    (configCatalog.map (fun p => (p.group, p.name))).Nodup := by
  decide

/-- **Theorem 3 (`unique_cli_flags`)**: All non-empty CLI flags are pairwise distinct. -/
theorem config_unique_cli_flags :
    ((configCatalog.map (fun p => p.cliFlag)).filter (fun s => s != "")).Nodup := by
  decide

/-- **Theorem 4 (`unique_legacy_envs`)**: All non-empty legacy `LEANSONIC_*` env vars are distinct. -/
theorem config_unique_legacy_envs :
    ((configCatalog.map (fun p => p.legacyEnvVar)).filter (fun s => s != "")).Nodup := by
  decide

set_option maxHeartbeats 1200000 in
set_option maxRecDepth 2048 in
/-- **Theorem 5 (`non_empty_docs`)**: Every parameter has non-empty `Description` and `Range`. -/
theorem config_non_empty_docs :
    (configCatalog.all (fun p => p.description.length > 0 && p.rangeDesc.length > 0)) = true := by
  decide

/-- Option-layer precedence merge (`hi` overrides `lo`). -/
def mergeLayer {α : Type} (hi lo : Option α) : Option α :=
  match hi with
  | some v => some v
  | none => lo

/-- Effective resolution with precedence `CLI > config.json > Default`. -/
def resolveEffective {α : Type} (cli cfg : Option α) (defVal : α) : α :=
  match mergeLayer cli cfg with
  | some v => v
  | none => defVal

/-- **Theorem 6 (`precedence_associative`)**: Layer merging is associative and idempotent. -/
theorem config_precedence_associative {α : Type} (a b c : Option α) :
    mergeLayer (mergeLayer a b) c = mergeLayer a (mergeLayer b c) ∧
    mergeLayer a a = a := by
  cases a <;> cases b <;> cases c <;> simp [mergeLayer]

/-- **Theorem 7 (`precedence_strict_order`)**: `CLI` always overrides `config.json` and `Default`;
    absent `CLI`, `config.json` overrides `Default`; absent both, `Default` is selected. -/
theorem config_precedence_strict_order {α : Type} (vCli vCfg defVal : α) :
    resolveEffective (some vCli) (some vCfg) defVal = vCli ∧
    resolveEffective none (some vCfg) defVal = vCfg ∧
    resolveEffective none none defVal = defVal := by
  exact ⟨rfl, rfl, rfl⟩

end LeanSonic.ConfigSchema
