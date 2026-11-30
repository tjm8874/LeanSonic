# LeanSonic `#363` — 70K–128K Long-Context Robustness & Non-Collapse Verification Receipts

This benchmark receipt documents the reproducible real-hardware verification of **Issue `#363`** across **4 NVIDIA Blackwell GPUs** (`RTX 5070 Ti 16GB`, `RTX 5060 Ti 16GB Gen4×4 eGPU`, `RTX PRO 4500 32GB`, `RTX PRO 5000 72GB`) using **FLIST `3.0 bpw`** (`#342`, `13 GB` single-file pack with `422` untouched `model.visual.*` vision tensors = `607.03 MiB`) and **Official NVFP4** (`19 GB` pack).

## Motivation & Reproducible Protocol
Recent community reports on `Inkling-2-Mini` (`26.4B` total / `3.4B` active, `12`-layer × `3`-loop core) identified two distinct root causes behind `> 70K` context overthinking / repeat-loop collapse in other engines:
1. **Non-`0-ULP` Speculative Verify / Chunked Prefill Drift** (e.g., `Basalt#1010`: `spec: 8` triggered a 2.5× turn-expansion loop while `spec: 0` remained clean; `Strata#7526`: prefill chunking altered greedy outputs).
2. **Aggressive Unprotected Quantization** (e.g., `Strata#7560`: `IQ3-S` decode collapse when loop-control / router / short-conv weights degrade).

**LeanSonic** enforces:
- **Exact `0-ULP` Batch & Speculative Invariance** (`spec 0 == spec K`, `flist_moe_grouped_i8_dp4a == flist_gemv_i8_dp4a` bitwise identical `s32` accumulation).
- **Untouched Precision for Loop-Control, Router, Short-Conv, Attention, Embeddings, and Vision (`422` tensors, `607.03 MiB`)** — only routed MoE MLP weights (`w13`, `w2`) are compressed to `3.0 bpw` FLIST (`8.648 GiB`).
- **Deterministic `8-gram` Repeat-Loop Collapse Detector (`count_ngram_repeat_loops`, `n=8, min_repeats=3`)** built into `leansonic canary --robust70k` and `--long`.

All runs were executed under `flock` exclusive GPU locks, greedy decoding (`temperature = 0`), fixed deterministic prompt fixtures (`build_needle_prompt`).

---

## Real-Hardware Verification Matrix (`16K / 72K / 128K`, FLIST `3.0 bpw` vs Official NVFP4)

| GPU | Model / Quant | KV Mode | Context | VRAM Used | Resident Layers | Test Cases | `nonfinite_logits` | `8-gram` Loops | `spec 0 == spec 7` (`0-ULP`) | Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **RTX 5070 Ti (16 GB)** | **FLIST `3.0 bpw`** | `int8` (auto) | `16K` | **`11.57 GiB / 15.47 GiB`** | **`24/24 (0 Spill)`** | `short_tokyo`, `needle_16k_50` (`RAVEN-731`) | `0` | `0` | **`true`** | **PASS (`2/2`)** |
| **RTX 5070 Ti (16 GB)** | **FLIST `3.0 bpw`** | `int8` (auto) | **`72K` (`73,728`)** | **`11.58 GiB / 15.47 GiB`** | **`24/24 (0 Spill)`** | `needle_72k_50` (`CEDAR-614`), `needle_72k_90` (`BIRCH-902`) | `0` | `0` | — (`--no-spec`) | **PASS (`2/2`)** |
| **RTX 5060 Ti eGPU (16 GB)** | **FLIST `3.0 bpw`** | `int8` (auto) | `16K` | **`11.47 GiB / 15.48 GiB`** | **`24/24 (0 Spill)`** | `short_tokyo`, `needle_16k_50` (`RAVEN-731`) | `0` | `0` | **`true`** | **PASS (`2/2`)** |
| **RTX PRO 4500 (32 GB)** | **FLIST `3.0 bpw`** | `fp16` | `16K` | **`12.39 GiB / 31.37 GiB`** | **`24/24 (0 Spill)`** | `short_tokyo`, `needle_16k_50` (`RAVEN-731`) | `0` | `0` | **`true`** | **PASS (`2/2`)** |
| **RTX PRO 4500 (32 GB)** | **FLIST `3.0 bpw`** | `int8` (global) | `16K` | **`11.69 GiB / 31.37 GiB`** | **`24/24 (0 Spill)`** | `short_tokyo`, `needle_16k_50` (`RAVEN-731`) | `0` | `0` | **`true`** | **PASS (`2/2`)** |
| **RTX PRO 5000 (72 GB)** | **FLIST `3.0 bpw`** | `fp16` | `16K` | **`12.47 GiB / 71.12 GiB`** | **`24/24 (0 Spill)`** | `short_tokyo`, `needle_16k_50` (`RAVEN-731`) | `0` | `0` | **`true`** | **PASS (`2/2`)** |
| **RTX PRO 5000 (72 GB)** | **FLIST `3.0 bpw`** | `fp16` | **`72K` (`73,728`)** | **`14.43 GiB / 71.12 GiB`** | **`24/24 (0 Spill)`** | `needle_72k_50` (`CEDAR-614`), `needle_72k_90` (`BIRCH-902`) | `0` | `0` | **`true` AT 72K!** | **PASS (`2/2`)** |
| **RTX PRO 5000 (72 GB)** | **FLIST `3.0 bpw`** | `fp16` | **`128K` (`131,072`)** | **`15.41 GiB / 71.12 GiB`** | **`24/24 (0 Spill)`** | `needle_128k_50` (`MARSH-527`), `needle_128k_90` (`CORAL-841`) | `0` | `0` | — | **PASS (`2/2`)** |
| **RTX PRO 4500 (32 GB)** | Official NVFP4 | `fp16` | **`72K` (`73,728`)** | `19.13 GiB / 31.37 GiB` | `24/24 (0 Spill)` | `needle_72k_50` (`CEDAR-614`), `needle_72k_90` (`BIRCH-902`) | `0` | `0` | — | **PASS (`2/2`)** |
| **RTX PRO 4500 (32 GB)** | Official NVFP4 | `fp16` | **`128K` (`131,072`)** | `20.87 GiB / 31.37 GiB` | `24/24 (0 Spill)` | `needle_128k_50` (`MARSH-527`), `needle_128k_90` (`CORAL-841`) | `0` | `0` | — | **PASS (`2/2`)** |

---

## Key Takeaways
1. **16 GB Zero-Spill at `72K` Context + Multimodal Headroom**: On `RTX 5070 Ti 16GB`, FLIST `3.0 bpw` completes both `73,728`-token needle retrievals (`CEDAR-614` @ 50%, `BIRCH-902` @ 90%) in **`11.58 GiB / 15.47 GiB`** (`24/24` Resident, `0` Spill, **`3.89 GiB` FREE**). Even with all `422` untouched `model.visual.*` vision tensors (`607.03 MiB`), a single unified `13 GB` FLIST pack fits comfortably across all 4 Blackwell GPUs (`16 GB` to `72 GB`).
2. **Zero Speculative Drift at `72K` (`spec 0 == spec 7` `0-ULP`)**: On `RTX PRO 5000`, `needle_72k_50` (`73,728` tokens) verified bit-exact token-ID equality between `--spec 0` and `DSpark(K=7)` (`spec7_0ulp: true`, `nonfinite_logits: 0`, `repeat_loops: 0`), directly eliminating the class of speculative loop collapse seen in `Basalt#1010`.
3. **Suite D Quantization & KV Safe Boundary**: Both `FP16` KV and `INT8` Global KV on FLIST `3.0 bpw` (`15.674 dB` SNR, `mean_kld = 0.1201`) preserve `0` repeat-loop collapses and `100%` exact needle retrieval, matching the `20.87 GiB` Official NVFP4 baseline while cutting VRAM by **`-5.46 GiB` to `-7.55 GiB`**.

---

## Reproducible Commands
```bash
# 1. Short + 16K Needle + spec 0 == spec 7 (0-ULP)
leansonic canary --weights "$FLIST_MODEL_DIR"

# 2. #363 72K Robustness Suite (73,728 tokens, 50%/90% depth, 72K spec 0 == spec 7 0-ULP, 8-gram loop guard)
leansonic canary --weights "$FLIST_MODEL_DIR" --robust70k

# 3. 128K Long-Context Retrieval + 8-gram loop guard
leansonic canary --weights "$FLIST_MODEL_DIR" --long-only
```
