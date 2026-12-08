# StateTier INT8 Park→Restore × `--kv nvfp4` 3-Arm & Multi-Cycle Quality Audit (`#570`)

- **Date (UTC)**: `2026-12-07`
- **Release**: `v2.19.2` (`Closes #570`)
- **Model / Hardware**: `RadixArk/Qwen4-35B-A3B-NVFP4` (`MTP 1207`, `PresetB-Q6Q8`), `NVIDIA RTX PRO 5000 72 GB Blackwell` (`sm_120a`), `16,384`-token prefix, `gen = 32`, `N = 3` interleaved ABBA.

## 1. 3-Arm Isolation & Repeated Park→Restore (`1 / 4 / 16` Cycles)

| Arm | KV Mode | Resting GDN Mode | Park→Restore Cycles | `ΔKLD` (vs Same-KV `ExactFp32`) | TF Top-1 (`32` tok) | Token-0 Top-1 | Free-Run Match (`32` tok) | Turn Speedup (`N=3` ABBA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1a** | `FP16` | `RestingInt8ValueAxis` | `1` | `0.047338` | `31/32` (`96.9%`) | `true` | `29/32` | `20.39×` (`633.3 → 31.1 ms`) |
| **Arm 1b** | `FP16` | `RestingInt8ValueAxis` | `4` | `0.068758` | `29/32` (`90.6%`) | `true` | `29/32` | `20.25×` |
| **Arm 1c** | `FP16` | `RestingInt8ValueAxis` | `16` | `0.056609` | `31/32` (`96.9%`) | `true` | `29/32` | `20.38×` |
| **Arm 2 (Safe Default for `--kv nvfp4`)** | **`NVFP4`** | **`ExactFp32` (`OFF`)** | `1..16` | **`0.000000`** | **`32/32` (`100.0%`)** | **`true`** | **`32/32` (`0-ULP`)** | — |
| **Arm 3a** | `NVFP4` | `RestingInt8ValueAxis` | `1` | `0.082456` | `29/32` (`90.6%`) | `false` | `2/32` | `45.23×` (`1751.4 → 38.7 ms`) |
| **Arm 3b** | `NVFP4` | `RestingInt8ValueAxis` | `4` | `0.047128` | `30/32` (`93.8%`) | `false` | `2/32` | `45.44×` |
| **Arm 3c** | `NVFP4` | `RestingInt8ValueAxis` | `16` | `0.087486` | `31/32` (`96.9%`) | `false` | `2/32` | `45.68×` |

## 2. Findings & Fail-Safe Resolution

1. **No Compounding Drift Over 16 Cycles**: Repeated Park→Restore (`1 → 4 → 16` cycles) remains bounded and non-divergent on both `FP16` (`0.0473 → 0.0688 → 0.0566`) and `NVFP4` (`0.0825 → 0.0471 → 0.0875`), because symmetric INT8 quantization is nearly idempotent on re-quantizing a dequantized grid.
2. **Compounded Noise Exceeds `ΔKLD <= 0.002` Under `--kv nvfp4`**: Combining `--kv nvfp4` with `RestingInt8ValueAxis` yields `ΔKLD = 0.0825` (`top1_match = false`, `2/32` free-running match), whereas `--kv nvfp4` with **`ExactFp32`** resting GDN achieves **`ΔKLD = 0.00000000` (`0-ULP`, `32/32` exact)** at `60.0 MiB/slot` (`240 MiB` for 4 slots on 32 GB RAM).
3. **Fail-Safe Default Change (`crates/leansonic-core/src/sticky_slot.rs`)**: `GdnRestQuantMode::from_env()` now resolves via `resolve_for_kv(env_val, kv_is_nvfp4)` — automatically defaulting to **`ExactFp32` (`0-ULP` restore)** whenever `--kv nvfp4` (`LEANSONIC_KV=nvfp4`) is active and `LEANSONIC_GDN_REST_QUANT` is unset. Explicit `--gdn-rest-quant int8` remains available as an opt-in (`ΔKLD` contract, not `0-ULP`).
