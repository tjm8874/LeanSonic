# Surprise Red-Team Audit Receipt — 27-Release Audit (`v2.6.0`–`v2.19.0`, Issue `#566`)

- **Date (UTC)**: `2026-12-07`
- **Release**: `v2.19.1` (`Closes #566`)
- **Scope**: NVIDIA Blackwell (`sm_120a`) across all 3 models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Inkling-2-Mini`).

## 1. Pillar A — Rotated Public Benchmarks

| Audit Task | Configuration | Result | Notes |
| :--- | :--- | :---: | :--- |
| **215K 4-Needle Multi-Needle** (`11%, 43%, 78%, 94%`) | `Qwen4-35B-A3B NVFP4` + `--kv nvfp4` + `--spec auto` (`219,801` prompt tokens) | **`4/4 HIT` (`29.36s`)** | Valid JSON output across `> 3.35×` `CUDA_MAX_GRID_YZ`; zero chunk/page drops |
| **JSON / Tool-Call (15q, JP/EN)** | `Qwen4-35B-A3B NVFP4` + `--kv nvfp4` + `enable_thinking=false` | **`15/15` (`100%`)** | Zero syntax failures, zero `<think>` leaks (`0/15`) |
| **MATH (30q, JP/EN, Thinking ON/OFF)** | `Qwen4-35B-A3B NVFP4` + `--kv nvfp4` + `--spec auto` | **`0` `<think>` leaks (`0/20` OFF)** | Zero Simplified Chinese/garbage; `29/30` reasoning quality (`1` zero-CoT mental-math miss) |

## 2. Pillar B — Untested 3-Way / 4-Way Feature Combos & `compute-sanitizer --padding 65536`

| Combo | Stack Tested | Parity / Quality | `compute-sanitizer --tool memcheck --padding 65536` |
| :--- | :--- | :---: | :---: |
| **Combo 1a** | `Qwen4 NVFP4` × `--kv nvfp4` × `Batched C=8 DFlash2` × `--curvek` | **`8/8` slots `0-ULP` exact** (`first_diff=None`, identical `tokens_sha256` & `logits_sha256`) | **`0 errors`** (`C=4 DFlash2 + --kv nvfp4 + --curvek`) |
| **Combo 1b** | `Qwen4 NVFP4` × `StateTier INT8 Park→Restore` (`16K` prefix) | `FP16 KV`: `16/16` exact greedy (`ΔKLD=0.046`, `20.78×`, `fp32_self_kld=0.0`); `NVFP4 KV`: `14/16` TF Top-1 / `0/16` free-run (`ΔKLD=0.119`, `45.75×` — resolved in `#570`: `--kv nvfp4` defaults safely to `ExactFp32` `0-ULP`!) | `0 errors` (`v2.18.0` + `v2.19.1`) |
| **Combo 2** | `Qwen4 FLIST 3.0 bpw` × `16 GB Cap (15,384 MiB)` × `BasinKV × NVFP4` × `Bevy` × `--engram-ssd` (`O_DIRECT`) | **`65,536` tok Prefill + Decode PASS** (`13.57/15.02 GiB`, `33/40 VRAM + 7/40 Spill`, `35.6 tok/s`) | **`0 errors`** |
| **Combo 3a** | `Qwen3.8-Flash-Next (FLIST 3.5 bpw)` × `--engram-ssd` (DirectIo) | **`0-ULP` exact** vs `27.6 GiB` HostPinned RAM (`5b8ed73a...` / `4aeb0484...` / `97d2c1c2...`, `177.9` vs `180.1 tok/s`) | **`0 errors`** |
| **Combo 3b** | `Inkling-2-Mini (FLIST 16 GB Looped)` × `DFlash2` (`spec=3`) | **`0-ULP` exact** `spec=0 == DFlash2` (`edfead83...` / `eab26d40...` / `d370b496...`) | **`0 errors`** |

## 3. Pillar C — Cross-SKU Parity (`16 GB Spilled` vs `72 GB Resident`, `0-ULP`)

| Model | Workload | `72 GB Resident` SHA-256 | `16 GB Spilled + --engram-ssd` SHA-256 | Verdict |
| :--- | :--- | :---: | :---: | :---: |
| **`Qwen4-35B-A3B NVFP4`** | `synth:1` Pure Decode (`--kv nvfp4`) | `45ba437d...` / `10de20bf...` | `45ba437d...` / `10de20bf...` | **`0-ULP` EXACT** |
| **`Qwen4-35B-A3B NVFP4`** | `synth:1024` Prefill + Decode (`EXACT_CROSS_SKU_PARITY=1`) | `27716581...` / `c27faf61...` / `0fba0b0e...` | `27716581...` / `c27faf61...` / `0fba0b0e...` | **`0-ULP` EXACT** |
| **`Qwen4-35B-A3B NVFP4`** | `Multi-Slot C=4` (`512` tok + Bevy, `EXACT_CROSS_SKU_PARITY=1`) | `seq0=4793996b...` / `seq3=114ee411...` | `seq0=4793996b...` / `seq3=114ee411...` | **`0-ULP` EXACT** |
| **`Qwen3.8-Flash-Next`** | `synth:512` RAM Pinned vs `--engram-ssd` DirectIo | `5b8ed73a...` / `4aeb0484...` / `97d2c1c2...` | `5b8ed73a...` / `4aeb0484...` / `97d2c1c2...` | **`0-ULP` EXACT** |
| **`Inkling-2-Mini`** | `synth:512` (`FLIST 16GB` & `Original`) | `262e883d...` / `eba14c0a...` / `83eef654...` | `262e883d...` / `eba14c0a...` / `83eef654...` | **`0-ULP` EXACT** |

## 4. Bugs Found & Fixed in This Audit (`4` Root Causes)

1. **Bug #1 (`crates/leansonic-cli/src/main.rs`)**: `--kv <mode>` / `--kv=<mode>` was missing from the global CLI pre-pass, causing `leansonic --kv nvfp4 <subcmd>` to fail and `multiseq`/`canary`/`statetier-bench --kv nvfp4` to reject `--kv`. **Fix**: Lifted `--kv` / `--kv=` into the global pre-pass setting `LEANSONIC_KV`.
2. **Bug #2 (`crates/leansonic-core/src/qwen38_gpu/load.rs`)**: Passing unified `--engram-ssd` (`LEANSONIC_ENGRAM_SSD=1`) was silently ignored by `Qwen3.8-Flash-Next`, pinning `27.6 GiB` into Host RAM instead of using its bounded `EngramPolicy::DirectIo`. **Fix**: Bridged `LEANSONIC_ENGRAM_SSD=1` → `EngramPolicy::DirectIo` when `LEANSONIC_Q38_ENGRAM` is unset or `auto` (verified `0-ULP` exact).
3. **Bug #3 (`crates/leansonic-core/src/qwen4_gpu/weights.rs`)**: `build_pf_w8` unconditionally enabled `W8A8` FP8 Prefill on `72 GB` while `16 GB Spilled` used `BF16` Prefill, with no opt-out toggle for Cross-SKU `0-ULP` parity auditing. **Fix**: Added `LEANSONIC_Q4_PF_W8=0` / `LEANSONIC_EXACT_CROSS_SKU_PARITY=1` guard, proving `100% 0-ULP` `72 GB Resident == 16 GB Spilled + Bevy + --engram-ssd` on `1024`-tok `C=1` and `C=4` multiseq.
4. **Bug #4 (`crates/leansonic-cli/src/main.rs`)**: `statetier-bench` rejected `--abba <N>` despite supporting configurable `abba_rounds`. **Fix**: Wired `--abba <N>` parsing in `cmd_statetier_bench`.
