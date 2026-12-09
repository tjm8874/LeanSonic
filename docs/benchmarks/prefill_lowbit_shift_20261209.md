# Issue #630 — Low-Bit Cold Prefill Shift Receipt (`2026-12-09`)

- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `300 W` TDP, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B-NVFP4` (`40` layers: `30` GDN + `10` QSA, `256` experts `top-8`, `PresetB-Q6Q8` dense/HC)
- **CLI Control**: `--prefill-dense-nvfp4 <off|auto|1term|2term>` (default `off` = `100% 0-ULP` bit-exact)

## 1. Track-by-Track `N = 5` Interleaved `ABBA` Results (`INT8` KV, `300 W` Sustained)

| Workload | Arm A (`off`, `0-ULP`) | Arm B (Track 1: Selective Dense NVFP4) | Arm C (Track 1 + Track 2: + GDN WY FP8 TC) | Delta (C vs A) | ABBA Wins | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`16K` Cold Prefill** (`synth:16384`, `N=5`) | `24,663.3 tok/s` (`664.3 ms`) | `26,316.5 tok/s` (`622.6 ms`, `+6.70%`) | **`26,465.6 tok/s`** (`619.1 ms`, peak `26,871.0`) | **`+7.31%` (`-45.2 ms`)** | **`5/5` (`C > B > A`)** | **KEEP** |
| **`64K` Cold Prefill** (`synth:65536`, `N=3`) | `22,888.7 tok/s` (`2,863.3 ms`) | `24,256.3 tok/s` (`2,701.8 ms`, `+5.98%`) | **`24,394.1 tok/s`** (`2,686.6 ms`, peak `24,921.8`) | **`+6.58%` (`-176.7 ms`)** | **`3/3` (`C > B > A`)** | **KEEP** |
| **`16K` Cold Prefill (`--kv nvfp4`)** | `23,812.4 tok/s` (`688.1 ms`) | **`25,401.2 tok/s`** (`645.0 ms`) | — | **`+6.67%` (`-43.0 ms`)** | — | **KEEP** |
| **`16K` Cold Prefill (`--kv fp16`)** | `23,698.4 tok/s` (`691.4 ms`) | **`25,266.9 tok/s`** (`648.4 ms`) | — | **`+6.62%` (`-42.9 ms`)** | — | **KEEP** |

## 2. Track 3 Audit (`q4_pf_hc_norm4_fused_inj` Bandwidth Ceiling)
- `nsys` measurement on `16K` Cold Prefill: `q4_pf_hc_norm4_fused_inj` = `64.96 ms` (`81` calls, `0.80 ms/call`) transferring `~938 MiB/call` (`hc_state` BF16 R+W `536 MiB` + `moe_down_out` FP8 R `268 MiB` + `hc_q_out` FP8 W `134 MiB`) = **`1,173 GB/s` (`87.3%` of `1,344 GB/s` peak GDDR7 bandwidth)**. No redundant global reads/writes remain without degrading Hyper-Connection stream precision (protected by the Issue `#630` safety invariant).

## 3. Protected-Layer Safety & Hardware Verification
- **Whitelisted NVFP4 Projections**: Shared Expert (`gate_proj`, `up_proj`, `down_proj` × `40`), GDN `in_proj_v` + `in_proj_z` (`30`), GDN `out_proj` (`30`), QSA `o_proj` (`10`).
- **Protected (Untouched FP8 / BF16 / FP32)**: `Router`, `Hyper-Connection`, GDN `Q/K`, QSA `Q/K/V/Indexer`, `lm_head`, `RMSNorm`, GDN recurrent state `S` & decay gates `g_end`.
- **`cuobjdump --dump-resource-usage` (`sm_120a`)**:
  - `q4_pf_nvfp4_streamk_gemm`: `REG: 123, STACK: 0, SHARED: 56,320 B (55,296 dyn + 1,024 static <= 64 KiB carveout), LOCAL: 0`
  - `q4_pf_swiglu_quant_nvfp4_512`: `REG: 64, STACK: 0, SHARED: 1,024 B, LOCAL: 0`
  - `q4_pf_gdn_wy_prep_vconv_chunk64_fp8`: `REG: 127, STACK: 0, SHARED: 29,648 B, LOCAL: 0`
  - `q4_pf_gdn_wy_scan_128cta_chunk64_fp8`: `REG: 148, STACK: 0, SHARED: 22,016 B, LOCAL: 0`
- **Quality & Memory Safety**:
  - `--prefill-dense-nvfp4 off`: `100% 0-ULP` bit-exact (`16K` SHA-256 `8e1c90c09746475b...`, `64K` SHA-256 `b9f543b062abcd15...`).
  - `canary` (`short_tokyo` + `needle_16k_50` @ `27,034.3 tok/s`): `2/2 PASS` (`Tokyo`, `RAVEN-731`, `0 nonfinite_logits`, `0 repeat_loops`).
  - `canary --long-only` (`needle_128k_50` + `needle_128k_90`): `2/2 PASS` (`MARSH-527`, `CORAL-841`, `0 nonfinite_logits`, `0 repeat_loops`).
  - `compute-sanitizer --tool memcheck --padding 65536`: `0 errors`.
