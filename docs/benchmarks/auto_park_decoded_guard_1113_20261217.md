# Issue `#1113` Receipt — Auto-Park Purity Guard & NVMe Provenance Alignment (`2026-12-17` UTC)

- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model & Config**: `Qwen4-35B-A3B` Official `NVFP4` `PresetB-Q6Q8`, `FP16 KV`, `GDN ExactFp32`, `max_ctx = 66,048`, `max_b = 18,432`, greedy `gen = 32`, no speculation (`P` resident size = `1,451,151,576 B` / `1,383.93 MiB`)
- **Lean 4 SSOT**: [`AutoParkPurityGuard1113.lean`](../../spec/LeanSonic/Proofs/HadamardKvStickySlot/AutoParkPurityGuard1113.lean) (`7` theorems, `6,628` audited Lean 4 theorems across `97` modules, `0 sorry`, `0` custom axioms) emitting `can_auto_park_zero_ulp_1113_ir` and `should_restore_nvme_entry_1113_ir`
- **JSON Receipt**: [`auto_park_decoded_guard_1113_20261217.json`](./auto_park_decoded_guard_1113_20261217.json)

---

## 1. Primary `2 GiB` RAM Pool (`N = 12` Interleaved `ABBA`, Rebuilt Every Trial)

Scenario: `P` (`65,536` pure prefill) parked in `2 GiB` RAM, decoded `D` (`65,535` prefill + `1` actual decode = `65,536`, `slot_has_decode_tokens == true`) on slot 0, followed by unrelated `X = 512` and revisit `P + 128`.

| Metric (`N = 12` Median) | Arm A (`#1067` only) | Arm B (`#1113` Purity Guard) | Delta & Verdict |
| :--- | ---: | ---: | :--- |
| **`X` (`512` tok) TTFT** | `354.84 ms` | **`34.76 ms`** | **`-90.21%` (`10.21×`)** (`D` D2H **`0 B`** vs `1.38 GiB`) |
| **`P + 128` Revisit TTFT** | `2,901.44 ms` | **`140.08 ms`** | **`-95.17%` (`20.71×`)** (`65,536` cached / `128` rows vs `0` / `65,664`) |
| **Total `X + P` Revisit TTFT** | `3,257.45 ms` | **`174.78 ms`** | **`-94.63%` (`18.64×`, `12/12` wins ★)** |
| **Decode Throughput (`gen = 32`)** | `162.3 tok/s` | **`162.4 tok/s`** | **`+0.05%`** (zero regression) |
| **`P` Evictions / `D` D2H Bytes** | `1` / `1,451,151,576 B` | **`0` / `0 B`** | **`park_skipped_decoded_1113 = 1`** |
| **Peak VRAM / RSS** | `29,379.2 MiB` | **`29,379.2 MiB`** (`RSS 19,326.4 MiB`) | **`+0.0 MiB`** (`0 B` new GPU buffers, `0` OOM/spill) |
| **All-Position `0-ULP` Parity** | PASS | **PASS (`100%`)** | All 32 IDs & all-position logits SHA-256 == cold solo |

---

## 2. Isolated Controls, Extra Slot & Separate ext4 NVMe (`256 MiB` RAM + `2 / 16 GiB` Disk)

- **`D + 128` Revisit**: `0` restores in BOTH Arm A & Arm B (`65,664` rows, `100% 0-ULP`).
- **`4 GiB` Ample RAM Budget**: `X` TTFT `309.68 → 34.87 ms`, `P + 128` revisit `98.96 → 98.50 ms`, RAM entries `2 → 1` (`0` hit loss).
- **Pure Prefill Control (`65,536`, `0` decode)**: Parked & restored `65,536` (`0` hit loss, `park_skipped_decoded_1113 = 0`).
- **Unaligned `65,537` Pure Prefill**: Skipped by `#1067` (`park_skipped_unaligned_1067 = 1`, `park_skipped_decoded_1113 = 0`).
- **Cancelled Pure Prefill (`65,536`)**: Parked & restored `65,536` (`128` rows, `100% 0-ULP`).
- **Extra Slot (`n_slots = 2`, decoded `D` on `slot 1`)**: `slot_has_decode_tokens(1) == true` skipped before D2H (`park_skipped_decoded_1113 = 1`), `P` preserved & restored `0-ULP`.
- **Separate ext4 NVMe (`256 MiB` RAM + `2 GiB` / `16 GiB` Disk)**:
  - `Auto` mode: decoded `D` skipped (`0 B` disk write, `P` preserved on NVMe), `P + 128` restored `65,536` in **`657.72 ms`** (`2 GiB`) / **`657.78 ms`** (`16 GiB`) `100% 0-ULP`.
  - Explicit `PromptParkMode::Stream`: untouched (still writes `D`), and both `peek_best_zero_ulp_reuse_len` and normal NVMe restore reject the decoded entry (`0` decoded restores, `100% 0-ULP`).
- **Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors`** (`122.90s`); `compute-sanitizer --tool synccheck --error-exitcode 77`: **`0 errors`** (`38.60s`), `100% 0-ULP`.
