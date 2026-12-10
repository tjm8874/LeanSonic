# Issue `#704` Objective Evaluation — Adaptive `SuffixDrafter` × `DFlash 2` & `HiDraft` (`#696`) Re-Evaluation (`2026-12-10` UTC)

- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Target**: `Qwen4-35B-A3B NVFP4` (`PresetB-Q6Q8`) + 5-layer `DFlash 2` drafter (`2,048`-token local sliding window)
- **Method**:
  1. **Step 1 (Adaptive `SuffixDrafter`)**: Once `pos >= Q4_DF2_WINDOW (2048)`, switch `DFlash 2`'s exact-copy fast-path from `copy_run(min_match=64)` to full-history `SuffixDrafter::copy_consensus(min_match=10, cap, cap)` (`~0.002 ms`, zero prefill overhead, zero VRAM/RAM overhead), leaving short prompts (`pos < 2048`) 100% untouched.
  2. **Step 2 (`HiDraft` Re-Evaluation)**: **`N = 5` Interleaved `A-B-B-A`** on the exact same binary toggling `LEANSONIC_HIDRAFT=0` (Adaptive Suffix) vs `LEANSONIC_HIDRAFT=1` (Adaptive Suffix + HiDraft).
- **Verification**: **`100% 0-ULP`** (`prefill_logits_sha256` & `tokens_sha256` identical to `Solo` across all 5 workloads × 10 runs), `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**, Lean 4 `adaptive_suffix_dflash2_zero_ulp_704` (`0 sorry`).
- **JSON Receipt**: [`adaptive_suffix_704_20261210.json`](./adaptive_suffix_704_20261210.json)

---

## 1. Objective `N = 5` Interleaved `A-B-B-A` Results

| Workload | Prompt | `0-ULP` | `Solo` | `v2.22.0` (`#696` Base) | **NEW `#704` Adaptive Suffix (`HiDraft=0`)** | vs `v2.22.0` | `+ HiDraft=1` | `HiDraft` Delta (`wins`) | Prefill (`OFF → ON`) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Short `struct.ids` (`INT8`)** | `98` | **100%** | `275.6` | `939.1` | **`939.5`** | **`+0.04%`** | `939.4` | `-0.01%` (`2/5`) | `28.6 → 28.6 ms` |
| **`16K` Distant Recall (`NVFP4`)** | `12,793` | **100%** | `242.5` | `485.9` | **`732.2`** | **`+50.69%`** | `559.4` | `-23.60%` (`0/5`) | `611.2 → 628.4 ms` |
| **`64K` Distant Recall (`NVFP4`)** | `50,743` | **100%** | `225.6` | `229.5` | **`319.0`** | **`+39.00%`** | `294.0` | `-7.84%` (`2/5`) | `2,377.0 → 2,459.2 ms` |
| **`128K` Distant Recall (`NVFP4`)** | `101,218` | **100%** | `192.0` | `177.5` | **`250.8`** | **`+41.30%`** | `239.5` | `-4.51%` (`0/5`) | `4,939.2 → 5,092.4 ms` |
| **`64K` Non-Recall (`NVFP4`)** | `65,828` | **100%** | `212.0` | `494.4` | **`555.0`** | **`+12.26%`** | `532.4` | `-4.07%` (`0/5`) | `3,195.6 → 3,321.2 ms` |

---

## 2. Gate 4 Keep-or-Revert Decision (`#704` Step 2)

1. **Adaptive `SuffixDrafter` (`#704`) — KEEP**:
   - Delivers **`+50.69%`** on `16K` recall (`485.9 → 732.2 tok/s`), **`+39.00%`** on `64K` recall (`229.5 → 319.0 tok/s`), **`+41.30%`** on `128K` recall (`177.5 → 250.8 tok/s`, eliminating bimodal collapse with `[250.4..251.0]`), and **`+12.26%`** on `64K` non-recall (`494.4 → 555.0 tok/s`), with **`+0.04%`** on short `struct.ids`, `0 ms` prefill overhead, `0 B` VRAM/RAM overhead, and `100% 0-ULP`.
2. **`HiDraft` (`#696` / `PR #702`) — CLEANLY REMOVED**:
   - Against the new adaptive-Suffix baseline, `LEANSONIC_HIDRAFT=1` **loses on all 5/5 workloads** (`-0.01%`, `-23.60%` `0/5`, `-7.84%` `2/5`, `-4.51%` `0/5`, `-4.07%` `0/5`) while adding `+2.8%–3.9%` prefill overhead and `~690` LOC of runtime/CUDA complexity.
   - Per Gate 4 Keep-or-Revert discipline, the opt-in `HiDraft` runtime/CUDA code from `PR #702` is cleanly removed (`-692` lines), while preserving [`hidraft_696_20261210.md`](./hidraft_696_20261210.md) as the historical evaluation record.
