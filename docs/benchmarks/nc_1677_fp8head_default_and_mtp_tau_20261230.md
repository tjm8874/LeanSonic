# Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`) Resident `Nvfp4TrunkFp8Head` Default, `B <= 32` `0-ULP` Wide Verify & `tau = 3.5` Adaptive MTP Gate (`#1677`, `2026-12-30`)

## 1. Verification Summary

- **Model**: `/models/canonical/nemochonk-nano-95b-a7b-preview` (`Mistral-5-Nano` / `NemoChonk-Nano-95B-A7B`, `40` blocks: `32` GDP + `8` DSA, `28` `512`-expert top-22 MoE + `4` Dense + native `3`-depth MTP, `262,144` Tekken vocab)
- **Lean 4 SSOT Module**: `spec/LeanSonic/Proofs/NemoChonkDenseDefault1677.lean` (`13,169` Lean 4 theorems across `236` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `135/135` spec-mutation kills, `11` modularity warnings, Critical Domain `100.0%` / `0` magic literals, Aeneas `11/11`)
- **Formal & Runtime Guarantees**:
  1. **Two-Tier Default Dense Quantization (`nc_dense_quant_default_mode_1677_ir`)**:
     - `>= 56 GiB` full-resident GPUs (`RTX PRO 5000 72 GB`) default to `NcDenseQuantMode::Nvfp4TrunkFp8Head` (`nvfp4+fp8head`, `48.83 GiB` resident weights vs `53.93 GiB` BF16, **`-5.10 GiB` VRAM**), keeping the lossless `MXFP8` `262,144`-vocab `output_weight` (`830.5 MiB`) and activating `0-ULP` `NcCertHeadGpu` (`>99%` pruned).
     - `< 56 GiB` offloaded GPUs (`RTX PRO 4500 32 GB`, `RTX 5070 Ti 16 GB`, where `CertHead` is disabled under `!(is_offloaded)`) default to `NcDenseQuantMode::Nvfp4` (`291/512` resident expert slots/layer on `32 GB` out-of-the-box).
  2. **`108.56 MiB` `dequant_bf16_scratch` Omission & `1.50 GiB` LM-Head OOB Elimination (`nc_dense_quant_needs_dequant_scratch_1677_ir`, `nc_dequant_scratch_fits_1677_ir`, `nc_linear_gemv_chunk_rows_1677_ir`)**:
     - Allocates `dequant_bf16_scratch` (`18,528 * 3,072 * 2 = 113,836,032 B`) strictly for `Mxfp8` (`mode == 1`), omitting it under `Nvfp4TrunkFp8Head` and `Nvfp4` so `B > 4` verify/prefill routes directly through `<= 4`-row `launch_linear_gemv` sub-batches (`0` `NVFP4 -> BF16` global-memory dequant traffic).
     - Overflow-free exact byte-fit guard (`nc_dequant_scratch_fits_1677_ir`) blocks `[262144, 3072]` (`1.50 GiB > 108.56 MiB`) OOB writes on `MXFP8` `output_weight`, slicing cleanly into `<= 4`-row `mxfp8_gemv_batch_wshare` sub-batches.
  3. **Chunked `1 <= B <= 32` `CertHead` & `0-ULP` BF16 Router/Indexer Verify Invariance (`nc_cert_head_wide_verify_eligible_1677_ir`, `nc_cert_head_verify_chunk_rows_1677_ir`, `nc_bf16_batch_use_lt_wide_1677_ir`)**:
     - Extends `0-ULP` `CertHead::enqueue_greedy` across all `1 <= B <= 32` verify windows in `<= 16`-row (`NC_CH_MAX_M = 16`) sub-batches, and keeps `launch_bf16_linear_batch` (`idx_wk`, `w_gate_down`) on `nc_bf16_gemv` for all `1 <= B <= 32` (`cuBLASLt` reserved for `B > 32` prefill), achieving **`100% 0-ULP` batch invariance (`Chunked CertHead == OOB-Safe GEMV Fallback == Solo 1-by-1`) across `B = [2, 4, 8, 16, 17, 24, 32]`**.
  4. **Unified Resident & Offload Adaptive MTP Gate (`nc_default_mtp_adaptive_tau_milli_1677_ir`)**:
     - Unifies non-`16 GB` resident and offloaded default `mtp_adaptive_tau` at `3.5` (`3,500` milli-nats; `16 GB` offloaded retains `4.5`), stopping low-confidence MTP draft steps early on high-entropy prose/conversation.

---

## 2. 100-Chunk (`2,500`-Position × `262,144`-Vocab) Teacher-Forced KLD & PPL Gate (`NVIDIA RTX PRO 5000 72 GB`)

Evaluated across `100` deterministic Tekken-tokenized chunks (`25` target positions/chunk = `2,500` full `262,144`-vocab FP32 distributions spanning English technical prose, Japanese technical prose, Rust/CUDA/Python code, and JSON/SQL structured records) against `LEANSONIC_NC_DENSE_QUANT=bf16` reference logits:

| Dense Quantization Profile | Resident Weights VRAM | `CertHead` (`0-ULP`) | Mean KLD vs `Bf16` | Median KLD | p99 KLD | Max KLD | Top-1 Agreement vs `Bf16` | Ref PPL / Cand PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bf16` (Reference) | `53.93 GiB` | Active | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `2,500 / 2,500` (`100.00%`) | `210.7266` / `210.7266` |
| **`Nvfp4TrunkFp8Head` (`#1677` `>= 56 GiB` Default)** | **`48.83 GiB` (`-5.10 GiB`)** | **Active** | **`0.121160` (`-9.40%` vs `Nvfp4`)** | **`0.077736` (`-27.47%`)** | **`0.615841`** | **`1.788174` (`-12.84%`)** | **`2,059 / 2,500` (`82.36%`, `+7.16 pp` vs `Nvfp4`)** | `210.7266` / `197.1767` |
| `Nvfp4` (`< 56 GiB` Offload Default) | `48.48 GiB` | Inactive | `0.133724` | `0.107182` | `0.617007` | `2.051538` | `1,880 / 2,500` (`75.20%`) | `210.7266` / `193.5404` |

---

## 3. Out-of-the-Box Resident Performance & `N = 6` Interleaved `ABBA` (`NVIDIA RTX PRO 5000 72 GB`, `300 W`)

### 3.1 Out-of-the-Box Default (`LEANSONIC_NC_DENSE_QUANT` & `LEANSONIC_NC_MTP_ADAPTIVE_TAU` Unset)

| Workload (`gen = 128`, `synth:16384` for Prefill) | Prior Default (`Bf16`, `tau = 0.0`, `53.93 GiB`) | **`#1677` Default (`nvfp4+fp8head`, `tau = 3.5`, `48.83 GiB`)** | Speedup & `0-ULP` Parity |
| :--- | :---: | :---: | :---: |
| **`16K` Macro Prefill (`b_macro = 16384`, `kv = int8`)** | `9,958.0 tok/s` (`1,645.32 ms`) | **`12,940.8 tok/s` (`1,266.07 ms`)** | **`+30.0%` (`1.30×`, `-23.0%` latency)** |
| **`Decode Solo 1` — `conv`** | `128.1 tok/s` (`7.81 ms/tok`) | **`244.2 tok/s` (`4.10 ms/tok`)** | **`+90.6%` (`1.91×`)** |
| **`Decode Solo 1` — `struct` (JSON)** | `128.1 tok/s` (`7.81 ms/tok`) | **`244.3 tok/s` (`4.09 ms/tok`)** | **`+90.7%` (`1.91×`)** |
| **`Decode Solo 1` — `prose`** | `128.1 tok/s` (`7.81 ms/tok`) | **`244.1 tok/s` (`4.10 ms/tok`)** | **`+90.6%` (`1.91×`)** |
| **`Decode Spec 1` (`--spec 3`) — `conv`** | `150.9 tok/s` (`acc = 32.0%`, `avg_step = 1.95`) | **`269.6 tok/s` (`acc = 59.6%`, `avg_step = 1.87`)** | **`+78.7%` (`1.79×`), `0-ULP` vs `Solo 1`** |
| **`Decode Spec 1` (`--spec 3`) — `struct` (JSON)** | `192.6 tok/s` (`acc = 49.7%`, `avg_step = 2.49`) | **`336.1 tok/s` (`acc = 81.6%`, `avg_step = 2.70`)** | **`+74.5%` (`1.75×`), `0-ULP` vs `Solo 1`** |
| **`Decode Spec 1` (`--spec 3`) — `prose`** | `194.4 tok/s` (`acc = 50.3%`, `avg_step = 2.49`) | **`265.8 tok/s` (`acc = 57.6%`, `avg_step = 1.83`)** | **`+36.7%` (`1.37×`), `0-ULP` vs `Solo 1`** |

### 3.2 Same-Weights `N = 6` Interleaved `ABBA` (`nvfp4+fp8head`: `tau = 0.0` vs `tau = 3.5`)

| Fixture (`gen = 128`) | `Solo 1` (`tok/s`) | Arm A (`tau = 0.0`): `tok/s` (`step_ms`, `accepted_len`, `accept %`) | **Arm B (`tau = 3.5`): `tok/s` (`step_ms`, `accepted_len`, `accept %`)** | Delta (`Wins`, `0-ULP`) |
| :--- | :---: | :---: | :---: | :---: |
| **`conv`** | `246.0` | `225.84 tok/s` (`9.00 ms`, `2.02`, `34.4%`) | **`272.28 tok/s` (`6.91 ms`, `1.87`, `59.6%`)** | **`+20.56%` (`6/6` wins, `100% 0-ULP`)** |
| **`struct`** | `245.4` | `310.89 tok/s` (`8.95 ms`, `2.76`, `59.6%`) | **`318.21 tok/s` (`7.74 ms`, `2.42`, `76.3%`)** | **`+2.36%` (`6/6` wins, `100% 0-ULP`)** |
| **`prose`** | `246.0` | `230.70 tok/s` (`9.10 ms`, `2.07`, `35.7%`) | **`268.20 tok/s` (`6.92 ms`, `1.83`, `57.6%`)** | **`+16.25%` (`6/6` wins, `100% 0-ULP`)** |

### 3.3 `NVIDIA RTX PRO 4500 Blackwell (32 GB)` Out-of-the-Box Tier & Wide `B <= 32` `0-ULP` Parity

- **`RTX PRO 4500 (32 GB)` Out-of-the-Box (`LEANSONIC_NC_DENSE_QUANT` unset)**: Automatically selects `dense=nvfp4` (`291/512` resident expert slots/layer, `27.84 GiB` weights, `2.00 GiB` free VRAM, `dequant_bf16_scratch == None`, `mtp_tau = 3.50`) and passes `B = [2, 4, 8, 16]` `Chunked CertHead == OOB-Safe GEMV Fallback == Solo 1-by-1` (`100% 0-ULP`).
- **`RTX PRO 5000 (72 GB)` Wide Verify**: Passes `B = [2, 4, 8, 16, 17, 24, 32]` `Chunked CertHead == OOB-Safe GEMV Fallback == Solo 1-by-1` (`100% 0-ULP`).

---

## 4. 1-Command Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  NC_TEST_WEIGHTS_DIR=/models/canonical/nemochonk-nano-95b-a7b-preview \
  NC_1677_MODE=default_and_wide NC_1677_PAIRS=6 \
  cargo test --release -p leansonic-core --lib gpu_1677_nemochonk_fp8head_default_100chunk_kld_0ulp_and_abba -- --ignored --nocapture

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  NC_TEST_WEIGHTS_DIR=/models/canonical/nemochonk-nano-95b-a7b-preview \
  NC_1677_MODE=kld100 \
  cargo test --release -p leansonic-core --lib gpu_1677_nemochonk_fp8head_default_100chunk_kld_0ulp_and_abba -- --ignored --nocapture
```
