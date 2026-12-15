# Blackwell ABBA & `0-ULP` Benchmark Receipt: Mixed `forbid_thinking` 64-Bit Row-Mask `CertHead` (`#924`) & Partial-Suffix Compact `DFlash 2` Draft (`#923`)

- **Date (UTC)**: `2026-12-15`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`)
- **Model**: `Qwen4-35B-A3B NVFP4 PresetB-Q6Q8` (`40/40 VRAM`) + `Q8 DFlash 2` (`spec=7`), greedy
- **Structured Evidence**: [`evidence/qwen4_mixed_think_suffix_v3.v1.json`](../../evidence/qwen4_mixed_think_suffix_v3.v1.json)
- **Lean Evidence Theorem**: `LeanSonic.Core.Hypotheses.v301_empirical_abba_evidence_verified`

---

## 1. Issue `#924` — 64-Bit Per-Row `forbid_thinking` Mask Batched `CertHead` (`INT8 KV`, `gen=256`, `6` rounds)

- **Adopted Default**: **Arm C** (`mixed_think_mode_924 = 2`, Lean `LowRustIR` dispatch across 5 `q4_cert_head_*_rowmask` kernels)
- **Resource & Safety**: `0 B` extra device buffers, `0` extra CUDA Graphs, `STACK: 0` / `LOCAL: 0` / unchanged registers (`48/85/64/28/66`), **`0-ULP`** (`A==B==C==Solo`, `noncontig16`, split-slot `M=3,5,6,7`), **`compute-sanitizer memcheck --padding 65536`: `0 errors`**, **`synccheck`: `0 errors`**

| Scenario | Pair | Baseline (`tok/s`) | Candidate (`tok/s`) | Delta | Wins | ITL p95 Delta |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: |
| `C16_alt_8v8` (primary) | `A vs C` | `680.58` | **`735.88`** | **`+8.13%`** | **`6/6`** | **`-7.59%`** |
| `C16_alt_8v8` (primary) | `B vs C` | `677.57` | **`732.32`** | **`+8.08%`** | **`6/6`** | **`-7.52%`** |
| `C16_one_1v15` (primary) | `A vs C` | `710.22` | **`770.68`** | **`+8.51%`** | **`6/6`** | **`-7.56%`** |
| `C16_one_1v15` (primary) | `B vs C` | `766.56` | **`771.12`** | **`+0.59%`** | **`6/6`** | **`-0.42%`** |
| `C16_half_8v8` | `A vs C` | `684.66` | **`739.82`** | **`+8.06%`** | **`6/6`** | **`-7.49%`** |
| `C4_alt_2v2` | `A vs C` | `440.42` | **`458.05`** | **`+4.00%`** | **`6/6`** | **`-3.68%`** |
| `C16_all_off` (ctrl) | `A vs C` | `777.51` | `777.42` | `-0.01%` | `2/6` | `+0.00%` |
| `C16_all_on` (ctrl) | `A vs C` | `712.59` | `712.57` | `-0.00%` | `3/6` | `-0.00%` |

---

## 2. Issue `#923` — Partial-Suffix Compact `U`-Slot `DFlash 2` Draft (`NVFP4 KV`, `gen=256`, `6` rounds)

- **Adopted Default**: **Arm B** (`partial_suffix_mode_923 = 1`, compact whenever `2 <= U < C` via Lean `LowRustIR` `dflash2_partial_suffix_dispatch_923_ir`)
- **Resource & Safety**: `0 B` extra device buffers, **`0-ULP`** (`A==B==C==Solo`, slot 0 excluded `C=8`), **`compute-sanitizer memcheck --padding 65536`: `0 errors`**, **`synccheck`: `0 errors`**

| Scenario | Partial / Total | Pair | Baseline (`tok/s`) | Candidate (`tok/s`) | Delta | Wins | ITL p95 Delta |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `C32_24code_8prose` | `31 / 32` | `A vs B` | `804.16` | **`827.84`** | **`+2.94%`** | **`6/6`** | **`-1.56%`** |
| `C32_24code_8prose` | `31 / 32` | `A vs C` | `793.03` | `801.95` | `+1.12%` | `6/6` | `+0.04%` |
| `C32_16code_16prose` | `31 / 32` | `A vs B` | `782.33` | **`799.76`** | **`+2.23%`** | **`6/6`** | **`-1.09%`** |
| `C32_16code_16prose` | `31 / 32` | `A vs C` | `783.34` | `783.93` | `+0.08%` | `6/6` | `-0.00%` |
| `C8_no0_4code_4prose` | `25 / 28` | `A vs B` | `435.82` | **`439.32`** | **`+0.80%`** | **`6/6`** | **`-0.99%`** |
| `C32_all_prose_ctrl` | `0 / 32` | `A vs B` | `944.23` | `944.45` | `+0.02%` | `6/6` | `-0.02%` |
