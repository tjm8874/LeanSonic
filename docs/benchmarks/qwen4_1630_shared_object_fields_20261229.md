# Issue `#1630`: Qwen4 JSON Schema Shared Immutable `ObjectFields.properties` (`Arc`) — Allocation Audit & `N=10` ABBA Receipt (`2026-12-29`)

## 1. Test Configuration
- **GPU**: Single `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Model**: `Qwen4-35B-A3B Official NVFP4` (`PresetB-Q6Q8`, `40/40` layers resident in VRAM, `FP16 KV`, `ctx = 4096`, `C = 1`, `greedy`, `thinking off`, `spec = 0` & 5-layer `DFlash-2` `cap = 7`, `max_new = 128`, `#1574` `mask = 2, uniq = 2` fixed across both arms)
- **Method**: True interleaved `A-B-B-A` (`N = 10` pairs after warmup) comparing Arm A (`origin/main` owned `Vec<(String, JsonSchema, bool)>`) vs Arm B (`#1630` shared immutable `Arc<Vec<(String, JsonSchema, bool)>>` in private `Frame::ObjectFields.properties`, preserving exact value-based `PartialEq`/`Hash` and zero cross-request sharing).
- **Lean 4 SSOT**: [`spec/LeanSonic/Proofs/GrammarSharedObjectFields1630.lean`](../../spec/LeanSonic/Proofs/GrammarSharedObjectFields1630.lean) (`12,504` theorems / `217` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `modularity warnings = 11`, Critical Domain `100.0%` across all 4 axes, Aeneas `11/11` PASS).
- **Verification**: `100% 0-ULP` bit-exact token sequence & final-logits SHA-256 parity across all `160/160` GPU pairs (`16` workload/spec combinations × `10` pairs), plus CPU tests (`grammar_shared_object_fields_1630`: sibling independence, distinct-allocation value equality & hash, different parent follow-up keys, `#1609` EOS regression, 1,000-iteration create/advance/drop release).

---

## 2. CPU Replay Allocation Comparison (184-Byte Exact Payload, `GlobalAlloc` Counter)

| Schema | Arm A (`Vec`) Calls | **Arm B (`Arc<Vec>`) Calls** | Calls Delta | Arm A Cumul. Bytes | **Arm B Cumul. Bytes** | Bytes Delta | Peak A → B |
|:---|---:|---:|---:|---:|---:|---:|:---|
| **`8field_M256`** | `423,817` | **`43,857`** | **`-89.65%`** | `16,504,696 B` (`15.74 MiB`) | **`1,711,096 B` (`1.63 MiB`)** | **`-89.63%` (`9.65×`)** | `181.1 → 20.3 KiB` (`-88.81%`) |
| **`8field_M64`** | `109,033` | **`11,697`** | **`-89.27%`** | `4,228,120 B` (`4.03 MiB`) | **`456,856 B` (`446 KiB`)** | **`-89.19%` (`9.25×`)** | `46.3 → 5.3 KiB` (`-88.57%`) |

---

## 3. Physical `RTX PRO 5000 72 GB` `N=10` Interleaved `A-B-B-A` Results (`spec=0` & `DFlash-2 spec=7`)

| Spec | Workload | Tokens | Arm A (`Vec`) | **Arm B (`Arc<Vec>`)** | Median Delta | Mean Delta (`CI95_lo`) | Wins | `TTFT` Delta | `p95 ITL` Delta | `0-ULP` |
|---:|:---|---:|---:|---:|---:|:---|---:|---:|---:|:---:|
| `0` | **`8field_M256`** | `97` | `108.18 tok/s` | **`248.59 tok/s`** | **`+129.37%` (`2.30×`)** | `+130.07%` (`+128.76%`) | **`10/10`** | `-1.91%` | **`-86.98%`** | `True` |
| `0` | **`8field_M64`** | `97` | `206.91 tok/s` | **`282.03 tok/s`** | **`+36.07%` (`1.36×`)** | `+36.05%` (`+35.28%`) | **`10/10`** | `-0.11%` | **`-74.24%`** | `True` |
| `0` | `ctrl_optional_8f` | `97` | `207.47 tok/s` | **`284.70 tok/s`** | **`+37.12%` (`1.37×`)** | `+37.28%` (`+36.47%`) | **`10/10`** | `-0.86%` | **`-76.35%`** | `True` |
| `0` | `ctrl_anyOf` | `17` | `215.38 tok/s` | **`226.70 tok/s`** | **`+5.34%`** | `+5.44%` (`+5.04%`) | **`10/10`** | `-0.15%` | **`-51.00%`** | `True` |
| `0` | `ctrl_nested_obj` | `27` | `242.63 tok/s` | **`254.78 tok/s`** | **`+4.97%`** | `+4.90%` (`+4.69%`) | **`10/10`** | `-0.28%` | **`-6.35%`** | `True` |
| `0` | `1field_M64` | `12` | `203.53 tok/s` | **`209.20 tok/s`** | **`+2.75%`** | `+3.01%` (`+2.51%`) | **`10/10`** | `-0.05%` | **`-26.67%`** | `True` |
| `0` | `ctrl_2ch_bool_num` | `31` | `254.77 tok/s` | **`257.18 tok/s`** | **`+0.90%`** | `+1.22%` (`+0.86%`) | **`10/10`** | `-0.13%` | **`-2.50%`** | `True` |
| `0` | `ctrl_unconstrained` | `121` | `285.97 tok/s` | `285.93 tok/s` | `-0.01%` | `-0.15%` (`-0.46%`) | `4/10` | `-0.03%` | `+0.00%` | `True` |
| `7` | **`8field_M256` (DF2)** | `97` | `138.55 tok/s` | **`650.96 tok/s`** | **`+368.77%` (`4.70×`)** | `+368.60%` (`+363.14%`) | **`10/10`** | `-1.29%` | **`-72.65%`** | `True` |
| `7` | **`8field_M64` (DF2)** | `97` | `448.06 tok/s` | **`866.29 tok/s`** | **`+93.53%` (`1.93×`)** | `+94.45%` (`+92.08%`) | **`10/10`** | `+0.00%` | **`-54.60%`** | `True` |
| `7` | `ctrl_optional_8f` (DF2) | `97` | `444.26 tok/s` | **`861.35 tok/s`** | **`+93.69%` (`1.94×`)** | `+93.61%` (`+91.54%`) | **`10/10`** | `-0.99%` | **`-59.38%`** | `True` |
| `7` | `ctrl_nested_obj` (DF2) | `27` | `528.18 tok/s` | **`535.82 tok/s`** | **`+1.42%`** | `+1.45%` (`+1.31%`) | **`10/10`** | `-0.07%` | **`-3.33%`** | `True` |
| `7` | `ctrl_anyOf` (DF2) | `17` | `357.42 tok/s` | **`359.92 tok/s`** | **`+0.68%`** | `+1.32%` (`-0.07%`) | **`10/10`** | `-0.18%` | **`-1.01%`** | `True` |
| `7` | `ctrl_2ch_bool_num` (DF2) | `31` | `537.04 tok/s` | **`540.24 tok/s`** | **`+0.55%`** | `+0.54%` (`+0.37%`) | **`10/10`** | `+0.06%` | **`-0.76%`** | `True` |
| `7` | `1field_M64` (DF2) | `12` | `340.09 tok/s` | **`341.74 tok/s`** | **`+0.42%`** | `+0.37%` (`+0.15%`) | `9/10` | `-0.02%` | **`-0.26%`** | `True` |
| `7` | `ctrl_unconstrained` (DF2) | `121` | `889.34 tok/s` | `891.01 tok/s` | `+0.07%` | `+0.14%` (`+0.01%`) | `8/10` | `-0.56%` | `-0.35%` | `True` |

## 4. Memory & Stability
- **Additional Resident VRAM**: `+0 B` (`22.18 / 71.12 GiB` identical across Arm A and Arm B)
- **Additional CUDA Graphs**: `0`
- **Host Allocation Reduction**: `-89.63%` cumulative bytes (`15.74 → 1.63 MiB`) and `-88.81%` peak bytes (`181.1 → 20.3 KiB`) on `8field_M256` replay; 1,000-iteration create/advance/drop loop releases all `Arc` references cleanly with zero drift.

## 5. Reproduction Command
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
BENCH_1630_MODEL=/models/canonical/qwen4-35b-a3b-nvfp4 \
BENCH_1630_DF2=/models/canonical/qwen4-35b-a3b-dflash2 \
  cargo test --release -p leansonic-core --test gpu_1630_qwen4_shared_object_fields -- --ignored --nocapture
```
