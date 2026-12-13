# Issue `#830`: Linux `glibc` `[heap]` RSS Reclamation (`malloc_trim(0)`) & Async NVMe Budget Invariants (`2026-12-13`)

- **Date (UTC)**: `2026-12-13`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `300 W`, Driver `595.99.02`, Linux `x86_64` `glibc`)
- **Model**: `Qwen4-35B-A3B NVFP4` (`PresetB-Q6Q8`, `max_ctx = 65536`)
- **Formal Gate**: `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean` (`host_park_selective_heap_trim_invariants_830`, `async_nvme_budget_and_ram_drain_gate_830`) — **`3,061` Lean 4 theorems across `42` modules** (`0 sorry`, `0` custom axioms, `leanchecker` + `leanexport` + `con-ron --verified`)

## 1. Linux `glibc` `[heap]` RSS Reclamation & `malloc_trim(0)` Latency

Reproducing the `basalt#2568` `sbrk` `[heap]` retention regime (4 × `20 MiB` buffers allocated after `glibc`'s dynamic `M_MMAP_THRESHOLD` rises, then 3 of 4 = `60 MiB` evicted while 1 × `20 MiB` remains live at the top of the heap):

| Round | Peak `[heap]` RSS | Post-`free` (No Trim) | Post-`malloc_trim(0)` | Reclaimed | `malloc_trim(0)` Latency | Surviving Buffer |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `R2` | `80.01 MiB` (`81,928 KiB`) | `80.01 MiB` (`81,928 KiB`) | **`20.01 MiB`** (`20,492 KiB`) | **`60.00 MiB` (`100%`)** | `1.051 ms` | `0-ULP` Exact |
| `R3` | `80.01 MiB` (`81,928 KiB`) | `80.01 MiB` (`81,928 KiB`) | **`20.01 MiB`** (`20,492 KiB`) | **`60.00 MiB` (`100%`)** | `0.837 ms` | `0-ULP` Exact |
| `R4` | `80.01 MiB` (`81,928 KiB`) | `80.01 MiB` (`81,928 KiB`) | **`20.01 MiB`** (`20,492 KiB`) | **`60.00 MiB` (`100%`)** | `0.849 ms` | `0-ULP` Exact |
| `R5` | `80.01 MiB` (`81,928 KiB`) | `80.01 MiB` (`81,928 KiB`) | **`20.01 MiB`** (`20,492 KiB`) | **`60.00 MiB` (`100%`)** | `0.838 ms` | `0-ULP` Exact |
| **Median (`R2–R5`)** | **`80.01 MiB`** | **`80.01 MiB` (`0 MiB` freed)** | **`20.01 MiB`** | **`60.00 MiB`** | **`0.844 ms`** | **`100%` Exact** |

## 2. `#812` `64K` Alternating Ping-Pong Non-Regression (`N = 5` Interleaved ABBA, `RTX PRO 5000 72 GB`)

Command: `Q4_TEST_WEIGHTS_DIR=<qwen4-nvfp4> cargo test --release -p leansonic-core --lib bench_park_kv_reuse_812 -- --ignored --nocapture`

| Metric (`pos = 65536`, `kv = 1,384,120,344 B`) | Fresh Alloc (`A`) | Recycled Spare (`B`, with `#830`) | Delta | Wins |
| :--- | ---: | ---: | ---: | :---: |
| **Park Capture Median (`N = 5`)** | `260.66 ms` | **`87.95 ms`** | **`-66.26%`** | **`5/5`** |
| **Minor Page Faults (`minflt`)** | `354,287` | **`16,366`** | **`-95.38%`** | **`5/5`** |
| **`PromptParkPool::heap_trims` on Ping-Pong** | — | **`0`** | Zero spurious trims | PASS |

## 3. Unit & Contract Verification
- `host_ram::tests::heap_trim_threshold_and_smaps_parser_830`: PASS
- `sticky_slot::statetier_nvfp4_tests::prompt_park_and_gdn_store_selective_heap_trim_and_812_zero_trim_830`: PASS
- `sticky_slot::statetier_nvfp4_tests::linux_glibc_smaps_heap_rss_reclaimed_after_park_eviction_830` (Linux `x86_64` `glibc`): PASS
- `nvme_prefix_cache::streaming_evict_tests::async_nvme_budget_and_ram_drain_gate_invariants_830`: PASS
