# Dory2.0-4B Host KV Delta-Sharing (`#1472`) & `tool_choice="none"` Speculative Decode (`#1473`) — Dual-Blackwell Verification Receipt (`2026-12-24`)

## 1. Environment & Configuration

- **Model**: `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`Q8_K_XL`, SoA `W8A8` INT8 TC + `BF16` prefill default)
- **GPUs**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `73,415 MiB`)
  - `NVIDIA RTX PRO 4500 Blackwell` (`sm_120a`, `32,623 MiB`)
- **Runtime Settings**: `C = 1`, `max_ctx = 18,432`, `K = 4`, `draft_loops = 1`, `gamma = 4`, `kv_mode = PerLoop`, `CUDA Graphs ON` (`#1473` parity also verified with `CUDA Graphs OFF`), `#1453` Live GPU KV Reuse `ON`.
- **Formal Proofs**: `spec/LeanSonic/Proofs/Dory2DeltaKvAndToolNoneSpec1472_1473.lean` — `10,559` theorems across `165` modules (`0 sorry`, `0` custom axioms).
- **Memory Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=77` on `#1472` delta save + multi-segment forced H2D restore + `#1473` forbidden-ID spec verify — **`ERROR SUMMARY: 0 errors`**.

---

## 2. Issue `#1472`: FullState Host KV Delta-Sharing (`Arc<[u8]>` Segments)

### 2.1 Correctness (`0-ULP`), Fail-Closed & Memory Accounting

Verified identically on both `RTX PRO 5000 72GB` and `RTX PRO 4500 32GB`:
- `A -> A+B -> A+B2 -> A+B+C` (sibling branches & grandchild): bit-exact KV bytes across all 19 K/V slots, GDP/Conv states, `pos`, `cached_tokens`, prompt-end logits (`0-ULP`), and 64-step `loop_draft` output/accept counts.
- **Parent eviction (`cap = 2`) + post-`reset()` forced multi-segment H2D restore**: child `A+B` restores standalone bit-exact after parent `A` is evicted.
- **Injected D2H save failure**: fail-closed atomic non-publish (`cache.full_entry_count()` unchanged; `0` corrupt child entries; `sync_compute()` completes before dropping host buffers).
- **Segment cap (`DORY2_KV_MAX_SEGMENTS_1472_SSOT = 8`)**: chain steps `1..7` share parent `Arc<[u8]>` (`2..8` segments); step `8` automatically coalesces back to `1` contiguous segment (`max_kv_segments() <= 8`).
- **Salt & length boundaries**: `K=2` and `LastLoop` cross-salt misses verified; `16,384` exact boundary delta-saves while `16,385` skips `FullState` save.
- **GPU VRAM delta**: **`+0 B`** (`vram_free_after_full == vram_free_after_delta` on both GPUs).
- **Host RAM (`4,849 + 32` co-resident parent + child)**: physical KV host RAM = **`379,858,944 B` (`362.26 MiB`)** vs logical **`757,227,520 B` (`722.15 MiB`)** (**`-49.8%`**).

### 2.2 `nsys` `cuda_gpu_mem_size_sum` Transfer Proof (`4,849 + 32`, RTX PRO 5000 72GB)

| Mode | Total Process D2H (`nsys`) | Child KV D2H (`38` buffers) | Save Latency | Prefill-to-Register E2E |
|---|---:|---:|---:|---:|
| Legacy Full Save (`delta=false`) | `891.781 MB` | `379,858,944 B` (`362.26 MiB`) | `101.76 ms` | `182.58 ms` |
| **Delta Save (`delta=true`)** | **`514.413 MB`** | **`2,490,368 B` (`2.38 MiB`)** | **`7.65 ms`** | **`88.59 ms`** |
| **Delta** | **`-377.368 MB` (`-359.89 MiB`)** | **`-377,368,576 B` (`-99.34%`)** | **`-92.5%`** | **`-51.5%`** |

### 2.3 Interleaved ABBA Benchmarks (`N = 12` Primary / `N = 6` Sweep)

#### `NVIDIA RTX PRO 5000 72GB Blackwell`

| Scenario | N | Save (ms) Full → Delta | Save Δ (Wins) | E2E (ms) Full → Delta | E2E Δ (Wins) | KV D2H (B) |
|---|---:|---:|---:|---:|---:|---:|
| **Primary `4,849 + 32`** | 12 | `103.08 → 7.55` | **`-92.7%` (12/12)** | `183.02 → 87.30` | **`-52.3%` (12/12)** | `379,858,944 → 2,490,368` |
| **Post-16-Gen `4,849 + 32`** | 12 | `99.57 → 8.00` | **`-92.0%` (12/12)** | `179.44 → 88.10` | **`-50.9%` (12/12)** | `379,858,944 → 2,490,368` |
| `512 + 1` | 6 | `13.04 → 7.28` | `-44.1%` (6/6) | `28.82 → 22.93` | `-20.4%` (6/6) | `39,923,712 → 77,824` |
| `512 + 64` | 6 | `13.72 → 7.93` | `-42.2%` (6/6) | `93.80 → 88.14` | `-6.0%` (6/6) | `44,826,624 → 4,980,736` |
| `512 + 513` | 6 | `17.91 → 13.16` | `-26.5%` (6/6) | `133.23 → 128.34` | `-3.7%` (6/6) | `79,769,600 → 39,923,712` |
| `8,192 + 1` | 6 | `174.99 → 7.32` | `-95.8%` (6/6) | `191.29 → 23.61` | `-87.7%` (6/6) | `637,612,032 → 77,824` |
| `8,192 + 64` | 6 | `169.42 → 7.89` | `-95.3%` (6/6) | `258.99 → 97.47` | `-62.4%` (6/6) | `642,514,944 → 4,980,736` |
| `8,192 + 513` | 6 | `177.98 → 13.01` | `-92.7%` (6/6) | `304.27 → 138.66` | `-54.4%` (6/6) | `677,457,920 → 39,923,712` |
| **Guardrail: Forced H2D `4,881`** | 6 | — | — | `22.05 → 22.03` | **`-0.09%`** (`<= 2%`) | 1-seg vs 2-seg |

#### `NVIDIA RTX PRO 4500 32GB Blackwell`

| Scenario | N | Save (ms) Full → Delta | Save Δ (Wins) | E2E (ms) Full → Delta | E2E Δ (Wins) | KV D2H (B) |
|---|---:|---:|---:|---:|---:|---:|
| **Primary `4,849 + 32`** | 12 | `97.90 → 7.49` | **`-92.4%` (12/12)** | `175.10 → 84.56` | **`-51.7%` (12/12)** | `379,858,944 → 2,490,368` |
| **Post-16-Gen `4,849 + 32`** | 12 | `99.42 → 7.48` | **`-92.5%` (12/12)** | `176.78 → 84.82` | **`-52.0%` (12/12)** | `379,858,944 → 2,490,368` |
| `512 + 1` | 6 | `12.67 → 7.14` | `-43.7%` (6/6) | `32.75 → 27.22` | `-16.9%` (6/6) | `39,923,712 → 77,824` |
| `512 + 64` | 6 | `13.27 → 7.77` | `-41.5%` (6/6) | `91.72 → 86.11` | `-6.1%` (5/6) | `44,826,624 → 4,980,736` |
| `512 + 513` | 6 | `17.68 → 12.74` | `-27.9%` (6/6) | `189.51 → 184.57` | `-2.6%` (6/6) | `79,769,600 → 39,923,712` |
| `8,192 + 1` | 6 | `186.39 → 7.16` | `-96.2%` (6/6) | `209.00 → 27.94` | `-86.6%` (6/6) | `637,612,032 → 77,824` |
| `8,192 + 64` | 6 | `182.51 → 7.84` | `-95.7%` (6/6) | `269.51 → 94.83` | `-64.8%` (6/6) | `642,514,944 → 4,980,736` |
| `8,192 + 513` | 6 | `190.78 → 12.55` | `-93.4%` (6/6) | `375.61 → 197.41` | `-47.4%` (6/6) | `677,457,920 → 39,923,712` |
| **Guardrail: Forced H2D `4,881`** | 6 | — | — | `22.39 → 22.51` | **`+0.52%`** (`<= 2%`) | 1-seg vs 2-seg |

---

## 3. Issue `#1473`: `tool_choice="none"` Pre-Acceptance Forbidden-ID Speculative Decode

### 3.1 Correctness (`0-ULP`), Combinatoric Audit & Guardrails

- **CPU Exhaustive Audit**: `red_green_1473_argmax_edge_cases_and_90480_combinatoric_audit` (`±0`, ties, `NaN`, `±∞`, all-forbidden fallback, exact `90,480`-case `g ∈ 1..=4` combinatoric matrix) + `red_green_1473_tool_none_spec_eligibility_and_solo_mask_parity` PASS.
- **Dual-Blackwell GPU `0-ULP` Parity (`Graph ON` & `Graph OFF`, 8/8 cases on both GPUs)**:
  - `TOOL_INDUCING_ID14` (real `<tool_call>` ID `14` winner reselected via single-row `512 KiB` D2H),
  - `TARGETED_FIRST_TOK`, `TARGETED_SPLITKV_512` (crossing `pos = 511 -> 512`), `TARGETED_MID_VERIFY` (regular + Suffix rounds).
  - Exact match on emitted tokens, `stop`, `pos`, `forbid_reselects`, post-decode next token, and post-decode next-step FP32 logits (`0-ULP` bit-exact).
  - `auto -> none -> auto` cache continuity and mid-decode `cancel` recovery PASS on both GPUs.
  - **`+0 B` resident GPU tensors** and **`0` new CUDA graph types** (reuses existing `spec_round_graphs` / `suffix_verify_graphs` / `rollback_graphs`).
- **Lean 4 SSOT E2E Break-Even Guard (`dory2_tool_none_spec_worth_draft_1473_ir`)**: keeps cold long prompts with short output budgets (`uncached_len > max_new * 48`, e.g., `4K cold -> 32`) on Solo (`0.0%` E2E regression), while warm/cached 4K (`4K warm -> 32`) and `512 -> 32..512` / `4K cold -> 512` run `loop_draft` + `Suffix`.

### 3.2 Interleaved ABBA Benchmarks (`N = 12` Primary / `N = 6` Matrix)

#### `NVIDIA RTX PRO 5000 72GB Blackwell`

| Scenario | Prompt / Out | Spec | N | Decode (tok/s) Solo → Cand | Decode Δ (Wins) | E2E (ms) Solo → Cand | E2E Δ (Wins) |
|---|---:|:---:|---:|---:|---:|---:|---:|
| **`512_JA_512`** | `513 / 512` | ON | 12 | `112.9 → 141.6` | **`+25.4%` (12/12)** | `4,618.0 → 3,726.5` | **`-19.3%` (12/12)** |
| **`512_CODE_512`** | `519 / 512` | ON | 12 | `112.9 → 133.3` | **`+18.1%` (12/12)** | `4,624.0 → 3,954.8` | **`-14.5%` (12/12)** |
| `512_JA_128` | `513 / 128` | ON | 6 | `113.6 → 145.9` | `+28.5%` (6/6) | `1,212.4 → 989.1` | `-18.4%` (6/6) |
| `512_JA_32` | `513 / 32` | ON | 6 | `116.3 → 145.4` | `+25.0%` (6/6) | `362.8 → 334.2` | `-7.9%` (6/6) |
| `4096_JA_512` | `4,152 / 512` | ON | 6 | `108.7 → 131.0` | `+20.5%` (6/6) | `5,359.0 → 4,759.6` | `-11.2%` (6/6) |
| `4096_JA_32_COLD` | `4,152 / 32` | Solo guard | 6 | `112.1 → 112.1` | **`+0.0%`** | `934.2 → 934.1` | **`-0.0%`** |
| `4096_JA_32_WARM` | `4,152 / 32` | ON | 6 | `112.1 → 144.1` | `+28.5%` (6/6) | `301.4 → 234.0` | `-22.4%` (6/6) |
| `TOOL_HIST_256` | `422 / 256` | ON | 6 | `111.0 → 136.3` | `+22.9%` (6/6) | `2,382.2 → 1,975.6` | `-17.1%` (6/6) |
| **Guardrail `auto` vs `none`** | `513 / 128` | ON | 6 | `145.9 → 145.9` | **`-0.00%`** (`<= 1%`) | — | — |

#### `NVIDIA RTX PRO 4500 32GB Blackwell`

| Scenario | Prompt / Out | Spec | N | Decode (tok/s) Solo → Cand | Decode Δ (Wins) | E2E (ms) Solo → Cand | E2E Δ (Wins) |
|---|---:|:---:|---:|---:|---:|---:|---:|
| **`512_JA_512`** | `513 / 512` | ON | 12 | `82.3 → 107.7` | **`+30.9%` (12/12)** | `6,353.5 → 4,926.4` | **`-22.5%` (12/12)** |
| **`512_CODE_512`** | `519 / 512` | ON | 12 | `82.1 → 99.5` | **`+21.1%` (12/12)** | `6,367.9 → 5,321.3` | **`-16.4%` (12/12)** |
| `512_JA_128` | `513 / 128` | ON | 6 | `82.7 → 104.7` | `+26.7%` (6/6) | `1,682.4 → 1,397.1` | `-17.0%` (6/6) |
| `512_JA_32` | `513 / 32` | ON | 6 | `84.6 → 104.6` | `+23.6%` (6/6) | `511.9 → 481.0` | `-6.0%` (6/6) |
| `4096_JA_512` | `4,152 / 512` | ON | 6 | `79.8 → 95.9` | `+20.2%` (6/6) | `7,313.2 → 6,511.3` | `-11.0%` (6/6) |
| `4096_JA_32_COLD` | `4,152 / 32` | Solo guard | 6 | `82.3 → 82.3` | **`-0.0%`** | `1,287.4 → 1,287.6` | **`+0.0%`** |
| `4096_JA_32_WARM` | `4,152 / 32` | ON | 6 | `82.3 → 103.8` | `+26.1%` (6/6) | `404.9 → 320.2` | `-20.9%` (6/6) |
| `TOOL_HIST_256` | `422 / 256` | ON | 6 | `81.3 → 93.8` | `+15.3%` (6/6) | `3,265.2 → 2,883.5` | `-11.7%` (6/6) |
| **Guardrail `auto` vs `none`** | `513 / 128` | ON | 6 | `104.8 → 104.8` | **`-0.00%`** (`<= 1%`) | — | — |
