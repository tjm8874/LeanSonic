# Issue #871 Verification Receipt: Opt-In Multiplicity-Weighted Cosine KV Merging (`log(w_j)`) + Cold-SSD Episodic Recall

- **Date**: `2026-12-14`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Clean-room reference**: `kindlingai/tessera` PR `#3206` (MIT License); zero external code copied, zero external Rust crates added.
- **CLI / SSOT Config**: `--bounded-kv off|merge` (`memory.bounded_kv`, default `"off"`), `--recall-store <dir>` (`memory.recall_store`, default `null`).

## 1. Gate 1 (Formal — Lean 4)

- Added machine-checked theorems in `spec/LeanSonic/Proofs/BasinKv.lean` (`0 sorry`, `0` custom axioms):
  - `bounded_merge_frame_capacity_871`, `bounded_merge_vram_savings_871` (`S+M+W+H = 64+1024+512+512 = 2,112` O(1) capacity conservation)
  - `merge_multiplicity_conserved_871`, `merge_batch_multiplicity_conserved_871`, `merge_preserves_positive_multiplicity_871` ($\sum w_j = N_{\text{merged}}$ & $w_j \ge 1$)
  - `rotary_only_reattention_nope_invariant_871`, `ink2_global_pure_nope_invariant_871` (NoPE coordinates strictly unchanged)
  - `bounded_kv_default_off_zero_ulp_871` (default `off` completely bypasses `slot_bias` kernels)
  - `episodic_recall_session_isolation_871` (strict prompt-prefix hash session isolation)
- Total audited Lean 4 theorems: **`3,453`** across `47` modules (`docs/benchmarks/receipt.v1.json` synced).
- SSOT regeneration (`lake exe leansonic-gen ..`) updated `generated_config_schema.rs`, `generated_feature_contracts.rs`, and `docs/CONFIG_REFERENCE.md`.

## 2. Gate 2 (Static SASS & Hygiene)

- `ci/audit_sass.py --cubin` PASSED on **all 4 Blackwell cubins** (`qwen4_sm120.cu` and `inkling2_sm120.cu`, both `sm_120a` & `sm_121a`): `STACK:0 LOCAL:0`, `0 CALL.REL.NOINC`, `0 LDG.E.[U/S]8`.
- `./tools/check_all_gates.sh`, `cargo clippy --workspace --all-targets -- -D warnings`, `config_docs_coverage`, `feature_zero_ulp_contract`, and `vram_admission_wiring` (`<= 150 KiB` submodule guard) ALL PASS.

## 3. Gate 3 (Differential Parity & Default-OFF `0-ULP` Invariance)

- **CUDA `slot_bias` Kernel vs `f64` Oracle**:
  - `Qwen4-35B-A3B` (`q4_qsa_attn_decode_bias` + `q4_qsa_attn_reduce`): `max_abs_err = 1.490e-8` (`eff_len = 56`, non-uniform `log(w_j)`).
  - `Qwen4-35B-A3B` (`q4_pf_qsa_flash_attn_bias`): `max_abs_err = 1.676e-8`.
  - `Qwen4-35B-A3B` Rotary-Only ReAttention (`-H`): NoPE dims `[64..256)` are bit-exact identical in FP32 staging & FP16 KV (`0` bit diffs), and under shared-scale INT8 KV (`kv_mode = 1`) post-FP16-scale reconstruction error obeys `≤ s_ideal / 2 + |q| × |s_saved − s_ideal|` (`#888`/`#893`, verified on `K[0]=127, K[32]=127, K[64]=100, K[65]=120, scale=1, delta_pos=-512`: `K[64]` `abs_err = 0.0840`, `K[65]` `abs_err = 0.5449 ≤ 0.5582`), with exact multiplicity conservation.
  - `Inkling-2-Mini` (`ink2_gqa_rel_sink_attn_bias_b`): `max_abs_err = 5.122e-9`; pure NoPE dims `[0..128)` bit-exact identical (`0` bit diffs).
- **Default-OFF `0-ULP` Invariance (`--bounded-kv off` vs unset on Qwen4 `synth:512`, `gen=32`)**:
  - `prefill_logits_sha256`: `dd1a4033d3c82a0da577fc61b37c086c64ef69ce319506a8c553cc621a6c4933` (`IDENTICAL`)
  - `tokens_sha256`: `90b1d4b6d2861c1f6aad94dfca32ddb58414c1b80a79cefd9c8c417c9ce17501` (`IDENTICAL`)
  - `final_logits_sha256`: `6155956572fac34c2161336aa771701a9a8241b2cf49e2d5b4921ccf45b14f0f` (`IDENTICAL`)

## 4. Gate 4 (`N = 6` Interleaved ABBA & Long-Context Needle / Multi-Turn Recall)

### `N = 6` Interleaved ABBA (`A B B A A B B A A B B A`, `--kv int8`, `gen = 128`, `spec = 0`)

| Model / Context | Baseline (`off`) Decode | `--bounded-kv merge` Decode | Delta (ABBA Wins) | Baseline Max `ms/tok` | Bounded Max `ms/tok` | Peak VRAM Saved | Effective KV VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B (`128K`)** | `228.35 tok/s` | **`268.97 tok/s`** | **`+17.79%` (`6/6`)** | `4.38 ms` | **`3.72 ms`** | **`-1,396 MiB`** (`29,266 → 27,870 MiB`) | `1,370 → 25.3 MiB` (**`54.1×`**) |
| **Inkling-2-Mini (`64K`)** | `166.95 tok/s` | **`213.25 tok/s`** | **`+27.73%` (`6/6`)** | `6.00 ms` | **`4.69 ms`** | **`-1,046 MiB`** (`23,478 → 22,432 MiB`) | `1,073 → 34.4 MiB` (**`31.2×`**) |

### Long-Context Needle (`50%` & `90%` depth) & Cold-SSD Episodic Recall (`0 B` Payload LRU)

| Model / Context | Baseline Full KV | `--bounded-kv merge` Only | `--bounded-kv merge --recall-store` | `pread` Latency | Payload RAM LRU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B (`128K`)** | `2/2 PASS` (`SPRUCE-913`, `SPRUCE-374`) | `0/2` (`0` non-finite, `0` repeat-loops) | **`2/2 PASS`** (`SPRUCE-913`, `SPRUCE-374`) | **`1.4–4.0 µs`** | **`0 B`** |
| **Inkling-2-Mini (`64K`)** | `2/2 PASS` (`SPRUCE-282`, `SPRUCE-642`) | `0/2` (`0` non-finite) | **`2/2 PASS`** (`SPRUCE-282`, `SPRUCE-642`) | **`1.5–3.7 µs`** | **`0 B`** |
| **50-Turn Multi-Turn Callback** | — | — | **`10/10 PASS`** (unit/E2E) | `< 10 µs` | **`0 B`** |

## 5. Gate 5 (`compute-sanitizer` & Cross-Session Isolation)

- `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`:
  - `q4_bounded_kv_slot_bias_diff_and_memcheck_871`: **`0 errors`** (exit 0)
  - Planted-fault red control (`LEANSONIC_TEST_PLANTED_FAULT_871=1`): **caught OOB read in `q4_qsa_attn_decode_bias`, exited `77`**
  - `ink2_bounded_kv_slot_bias_diff_and_memcheck_871`: **`0 errors`** (exit 0)
  - `ink2_gqa_attn_split_fused_q8_dec_i8_bias` live 2.5K bounded-merge decode: **`0 errors`** (exit 0)
- Cross-session isolation (`strict_cross_session_isolation_zero_leakage_871`): **`0` cross-session bytes leaked** across concurrent sessions sharing identical query keywords (verified both live and after disk reopen), plus fail-closed CRC corruption rejection (`corrupt_crc_is_rejected_fail_closed_871`).
