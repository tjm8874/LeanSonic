# Issue `#1067` — Pre-Eviction `#1032` `0-ULP` Unrestorable Auto-Park Filter (`2026-12-17`)

## 1. Objective & Design

While Issue `#1059` (`PR #1065`) prevented reading back unrestorable NVMe snapshots (`-10.37%` to `-11.47%` rejected TTFT), evicting an unrestorable conversation under `PromptParkMode::Auto` still synchronously ran GPU→Host D2H (~`1.4 GiB`), SHA-256 hashing, and NVMe streaming writes in the critical path of the next arriving request.

Issue `#1067` proves a universal necessary condition in Lean 4 (`spec/LeanSonic/Proofs/HadamardKvStickySlot/PreEvictZeroUlp1067.lean`) and wires its `LowRustIR` guard (`can_auto_park_zero_ulp_1067_ir`) directly into `Q4SlotCacheManager::handle_evicted_slot_with_yield`:

1. **Formal Theorem (`pre_evict_1067_false_implies_unrestorable_forall`)**:
   - Whenever `held_len >= 64 && (!is_exact_fp32 || held_len % 64 != 0)`, **NO** future prompt length `N` (including any BPE-respelled effective length), **NO** `max_b`, and **NO** `has_decode_tokens` can ever satisfy `#1032` (`canReuseQwen4PrefixZeroUlp1032 = false`).
   - Short conversations (`held_len < 64`) and 64-aligned `ExactFp32` conversations (e.g., `65,536` or `65,600`) ALWAYS return `true` so zero valid hits are ever dropped.
2. **Pre-D2H Placement & Isolation**:
   - Fires ONLY under `PromptParkMode::Auto` (explicit `Stream` / `Image` modes are untouched), AFTER `gdn_store.purge_slot(ev.slot_id)`, restored-anchor reset, and `gpu.slot_pos(ev.slot_id) == ev.tokens.len()`, and BEFORE capacity classification, `drop_superseded`, spare buffer allocation, GPU D2H, SHA-256, or NVMe write (`0 B` D2H, `0 B` write, `0 B` SHA input).
   - Increments reason-specific telemetry (`park_skipped_non_fp32_1067`, `park_skipped_unaligned_1067`, `park_pre_rejected`) and preserves `#1032` / `#1059` restore-side filters and `#1066` anchors.

## 2. Real Blackwell Hardware Verification (`RTX PRO 5000 72 GB` + Local ext4 NVMe, `N=12` ABBA)

- **GPU / Storage**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`) + local ext4 NVMe, `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- **Model**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, **`kv=FP16`**, `max_ctx=66048`, `max_b=18432`, `40/40 VRAM`, `zero_norm=true`, `gen=32`, greedy)
- **Arms**: **Arm A** (legacy write + `#1059` pre-read ON) vs **Arm B** (`#1067` pre-evict filter ON + `#1059` pre-read ON), interleaved across `N=12` ABBA cycles after 1 warmup cycle.

| Workload | Tier / Mode | Arm A Median TTFT | Arm B Median TTFT | Gain (Wins) | Reuse (A / B) | Auto Evict (A → B) | Peak VRAM (A / B) | `0-ULP` (`32` tok + logits) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`disk_write_only_65537_fp32`** | Disk Auto (`256 MiB` RAM + `16 GiB` NVMe) | `3,580.09 ms` | **`2,783.52 ms`** | **`-22.25%` (`12/12`)** | `0 / 0` | `1 → 0` (`0 B`) | `29,507 / 29,507 MiB` | **PASS (`100%`)** |
| **`disk_natural_65537_fp32`** | Disk Auto (`256 MiB` RAM + `16 GiB` NVMe) | `3,666.20 ms` | **`2,879.68 ms`** | **`-21.45%` (`12/12`)** | `0 / 0` | `1 → 0` (`0 B`) | `29,507 / 29,507 MiB` | **PASS (`100%`)** |
| **`disk_write_only_65536_int8`** | Disk Auto (`256 MiB` RAM + `16 GiB` NVMe) | `3,704.59 ms` | **`2,893.75 ms`** | **`-21.89%` (`12/12`)** | `0 / 0` | `1 → 0` (`0 B`) | `29,507 / 29,507 MiB` | **PASS (`100%`)** |
| **`disk_natural_65536_int8`** | Disk Auto (`256 MiB` RAM + `16 GiB` NVMe) | `3,684.48 ms` | **`2,899.49 ms`** | **`-21.31%` (`12/12`)** | `0 / 0` | `1 → 0` (`0 B`) | `29,507 / 29,507 MiB` | **PASS (`100%`)** |
| `disk_valid_65536_fp32` (Control) | Disk Auto (`256 MiB` RAM + `16 GiB` NVMe) | `1,159.70 ms` | `1,152.98 ms` | `-0.58%` (Control) | **`65,536 / 65,536`** | `1 → 1` (`0` loss) | `29,507 / 29,507 MiB` | **PASS (`100%`)** |
| **`ram_rej_65537_fp32`** | RAM Auto (`4 GiB` RAM, no disk) | `3,168.40 ms` | **`2,893.37 ms`** | **`-8.68%` (`12/12`)** | `0 / 0` | `1 → 0` (`0 B`) | `29,507 / 29,507 MiB` | **PASS (`100%`)** |
| **`ram_rej_65536_int8`** | RAM Auto (`4 GiB` RAM, no disk) | `3,179.35 ms` | **`2,910.14 ms`** | **`-8.47%` (`12/12`)** | `0 / 0` | `1 → 0` (`0 B`) | `29,507 / 29,507 MiB` | **PASS (`100%`)** |
| `ram_valid_65536_fp32` (Control) | RAM Auto (`4 GiB` RAM, no disk) | `3,188.57 ms` | `3,188.58 ms` | `+0.00%` (Control) | `0 / 0` | `1 → 1` (`0` loss) | `29,507 / 29,507 MiB` | **PASS (`100%`)** |

### `C=4` Foreground Interference (`3` Active Decode Slots + `1` Eviction of `65,537 ExactFp32`)
- **Foreground p95 ITL**: `7.10 ms → 7.09 ms` (`-0.0%`)
- **Foreground Decode Throughput**: `100.5 tok/s → 432.3 tok/s` (**`+330.2%` / `4.30×`** by eliminating the synchronous eviction stall!)

## 3. Acceptance Gate Summary

- **Rejected Disk TTFT**: **`-21.31%` to `-22.25%`** with **`12/12` wins** across all 4 disk rejection workloads (far exceeds `>= 5%` and `>= 10/12` bar).
- **Rejected RAM TTFT**: **`-8.47%` to `-8.68%`** with **`12/12` wins**, **`0 B` D2H / write / SHA**.
- **Valid Controls & `C=4` Foreground**: `disk_valid_65536_fp32` `-0.58%` (`0` hit loss), `ram_valid_65536_fp32` `+0.00%`, `C=4` p95 ITL `-0.0%` & decode tok/s **`+330.2%`**.
- **Memory**: `0 B` extra GPU allocation, `+0 MiB` peak VRAM (`29,507 == 29,507 MiB`).
- **Formal & Sanitizer Verification**:
  - Lean 4: `6,062` audited theorems across `85` modules (`0 sorry`, `0` custom axioms, `0` modularity warnings).
  - CPU Exhaustive Red→Green: `red_green_1067_pre_evict_filter_exhaustive_and_boundaries` (`1,383,424` cases, `1,143,296` skipped, **`0` false skips**).
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**.

## 4. Reproduction Command

```bash
LEANSONIC_KV=fp16 Q4_1067_ROUNDS=12 Q4_1067_GEN=32 \
  Q4_1067_DISK_DIR=./tmp_disk_1067 \
  Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic \
  bench_pre_evict_zero_ulp_1067_abba -- --ignored --nocapture
```
