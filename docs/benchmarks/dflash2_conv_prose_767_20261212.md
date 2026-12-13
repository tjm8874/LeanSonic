# Issue `#767` Benchmark & Acceptance Diagnosis Receipt — `DFlash 2` `C = 1` `conv` / `prose` (`2026-12-12` UTC)

- **Branch / Base**: `perf/dflash2-conv-prose-767` vs `main` (`1ad8ee0`, `v2.24.0+`)
- **Target Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `DFlash 2` + optional 1-layer `MTP`)
- **Flagship Hardware**: `NVIDIA RTX PRO 5000 72 GB Blackwell` (`sm_120a`, `110` SMs, `96 MiB` L2, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Consumer 16 GB Hardware**: `NVIDIA GeForce RTX 5070 Ti 16 GB` (`sm_120a`, `70` SMs, `26/40 VRAM + 14/40 HostPinned Bevy`, `0 OOM`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **JSON Receipt**: [`dflash2_conv_prose_767_20261212.json`](./dflash2_conv_prose_767_20261212.json)

---

## 1. Implemented Changes (4 Clean-Room Levers — `100% 0-ULP`)

1. **Zero Legacy Stream-0 Sync in `Df2CompactVocab` (`#732` follow-up)**:
   - Replaced legacy Stream-0 `cuMemcpyHtoD_v2` / `cuMemsetD8_v2` + `cuStreamSynchronize(null)` in `note_tokens()`, `reset()`, and `restore_cur_seq_ring()` (`crates/leansonic-core/src/qwen4_dflash2.rs`) with host-pinned staging (`pinned_ring_ids`) + `cuMemcpyHtoDAsync_v2(..., self.ctx.compute_stream)` fenced against host-buffer reuse by `ev_ring_h2d` (`cuEventRecord` / `cuEventSynchronize`).
2. **SM120 PDL Trigger Exit-Placement & Short-Window Attention Cutoff (`kernels/qwen4_dflash2_sm120.cu`, `qwen4_dflash2.rs`)**:
   - Moved `pdl_trigger()` from kernel entry to kernel exit across `q4_df2_{block_init,norm_quant8,conv2_quant,conv2_post,gemm_sk,gemm_sk_q4,qk_prep,attn_q8,silu_quant}` to stop downstream kernels from stealing SM CTA slots while spinning on `pdl_wait()`.
   - Raised the `q4_df2_attn_gqa8x8_split` switch from `hi - lo > 192` to `> 512`, keeping `q4_df2_attn_q8` (`14.70 us` single launch vs `28.44 us` split+merge) and eliminating mid-generation `draft_graphs` invalidation at `pos = 192`.
3. **Auto-WeaverTree + Window-0 Low-EMA `step0_tau = 0.50` / `tau = 0.30` (`qwen4_dflash2.rs`, `main.rs`)**:
   - Enabled rollback-free `WeaverTree` automatically on `--spec auto` (`!(df2_wins >= 4 && df2_ema >= 3.10)` guarantees `0.0%` fires on `struct`), loading optional 1-layer `MTP` only when `>= 2.5 GiB` VRAM is free (16 GB cards use zero-VRAM `alt_step0` rescues).
   - Applied tight truncation `(step0_tau = 0.50, tail_tau = 0.50, tau = 0.30)` on low-EMA (`ema < 3.1`) or low-confidence cold-start windows (`ema < 5.0 && cf0 < 0.80`), triggering teacher-forced MTP + WeaverTree rescues on sub-50% `DFlash 2` windows while preserving full-width `(0.05, 0.05, 0.01)` on structured spans.
4. **Gate 1 Formal Proofs (`spec/LeanSonic/Proofs/SpecVerify.lean`)**:
   - Added `df2_async_pinned_ring_upload_race_free_767` and `df2_auto_tree_budget_and_struct_zero_overhead_767` (`2,992` theorems across `42` modules, `0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified` PASS).

---

## 2. Axis 1 Acceptance Diagnosis (`FR-Spec Q4 65K` vs `Compact Q8 100K` vs `Full Q8 248K` vs `CertHead 248K`)

Measured on `RTX PRO 5000 72 GB` (`gen = 256`, `--repeat 2`, warm `run 1` reported; `100% 0-ULP` identical `tokens_sha256` across all arms):

| Drafter Head Configuration | `conv INT8` (`acc`, `tok/win`, `tok/s`) | `conv NVFP4` (`acc`, `tok/win`, `tok/s`) | `prose INT8` (`acc`, `tok/win`, `tok/s`) | `prose NVFP4` (`acc`, `tok/win`, `tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| **`FR-Spec Q4 65K` (Baseline)** | `125/265 (47.2%)`, `1.96`, `376.3` | `144/280 (51.4%)`, `2.30`, `422.8` | `116/263 (44.1%)`, `1.83`, `358.3` | `121/264 (45.8%)`, `1.89`, `366.0` |
| `Compact Q8 100K` | `125/256 (48.8%)`, `1.96`, `331.4` | — | `115/250 (46.0%)`, `1.82`, `313.9` | `123/261 (47.1%)`, `1.92`, `325.3` |
| `Full Q8 248K` | `125/265 (47.2%)`, `1.96`, `326.8` | `147/284 (51.8%)`, `2.36`, `376.3` | `118/250 (47.2%)`, `1.86`, `308.2` | `123/260 (47.3%)`, `1.92`, `322.7` |
| `CertHead 248K` | `128/260 (49.2%)`, `2.01`, `373.5` | `147/292 (50.3%)`, `2.34`, `417.3` | — | `119/256 (46.5%)`, `1.86`, `358.5` |
| **`#767` (`FR-Spec Q4` + Auto-WeaverTree + Low-EMA `tau`)** | **`140/276 (50.7%)`, `2.20`, `400.2`** | **`149/272 (54.8%)`, `2.41`, `435.5`** | **`122/270 (45.2%)`, `1.90`, `359.0`** | **`128/273 (46.9%)`, `1.99`, `373.2`** |

**Conclusion**: Full 248K `Q8` head matched `FR-Spec Q4 65K` (`125/265` on `conv INT8`, `+2` tokens on `prose`) at `-45 tok/s` speed cost; `FR-Spec Q4 65K` is NOT an acceptance bottleneck. Reverted experiments (per Gate 4 ABBA): grouped NVFP4 MoE for `B <= 8` (`96 MiB` L2 2-launch direct GEMV remained faster), `TC_M16_MIN_B > 2`, `Q4` drafter MLP (`-49.6 tok/s` regression on `struct`), and grafting `alt_step1` onto `alt_step0` (`-5.8` to `-7.3 tok/s` due to branch budget inflation).

---

## 3. Gate 4 — `RTX PRO 5000 72 GB` `N = 5` Interleaved `A-B-B-A` (`100% 0-ULP`)

### 3a. `gen = 256` (`N = 5` Paired Median, Cold `run 0` & Warm `run 1`)

| Workload (`Qwen4-35B-A3B NVFP4`) | `0-ULP` | Cold `run 0` (`A → B`, Delta, Wins) | Warm `run 1` (`A → B`, Delta, Wins) | `tok/win` (`A → B`, incl. bonus) | Accepted (`A → B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`conv` (`INT8` KV)** | `PASS` | `361.9 → 384.7` (**`+6.30%`**, `5/5`) | `375.9 → 400.2` (**`+6.46%`**, `5/5`) | `1.96 → 2.20` | `47.2% → 50.7%` |
| **`conv` (`NVFP4` KV)** | `PASS` | `404.5 → 416.9` (**`+3.07%`**, `5/5`) | `423.0 → 435.5` (**`+2.96%`**, `5/5`) | `2.30 → 2.41` | `51.4% → 54.8%` |
| **`prose` (`NVFP4` KV)** | `PASS` | `353.9 → 361.1` (**`+2.03%`**, `5/5`) | `366.3 → 373.2` (**`+1.88%`**, `5/5`) | `1.89 → 1.99` | `45.8% → 46.9%` |
| **`prose` (`INT8` KV)** | `PASS` | `346.8 → 348.2` (`+0.40%`, `5/5`) | `358.1 → 359.0` (`+0.25%`, `5/5`) | `1.83 → 1.90` | `44.1% → 45.2%` |
| **`struct` (`NVFP4` KV)** | `PASS` | `1,042.3 → 1,044.5` (`+0.21%`, `5/5`) | `1,070.5 → 1,071.5` (`+0.09%`, `5/5`) | `7.73 → 7.73` | `97.8% → 97.8%` (`0%` tree) |
| **`struct` (`INT8` KV)** | `PASS` | `1,005.9 → 1,009.1` (`+0.32%`, `5/5`) | `1,038.8 → 1,038.5` (`-0.03%`, tie) | `7.50 → 7.50` | `95.3% → 95.3%` (`0%` tree) |

### 3b. `gen = 1024` (`100% 0-ULP` Verified)

| Workload (`gen = 1024`) | Cold `run 0` (`A → B`) | Warm `run 1` (`A → B`, Delta) | `tok/win` (`A → B`) | Accepted (`A → B`) |
| :--- | :---: | :---: | :---: | :---: |
| **`conv` (`NVFP4` KV)** | `455.3 → 463.1 tok/s` | `465.5 → 473.6 tok/s` (**`+1.74%`**) | `2.67 → 2.73` | `56.4% → 60.0%` |
| **`conv` (`INT8` KV)** | `399.3 → 407.0 tok/s` | `407.2 → 415.1 tok/s` (**`+1.94%`**) | `2.23 → 2.33` | `52.0% → 54.6%` |
| **`prose` (`NVFP4` KV)** | `360.2 → 360.8 tok/s` | `366.6 → 367.5 tok/s` (`+0.25%`) | `1.92 → 2.00` | `48.9% → 49.1%` |
| **`prose` (`INT8` KV)** | `343.1 → 348.3 tok/s` | `348.5 → 354.1 tok/s` (**`+1.61%`**) | `1.79 → 1.92` | `47.9% → 47.8%` |

- **Vs `Basalt v0.7.3` reference**: `prose` `NVFP4` (`373.2 tok/s` warm) surpasses Basalt (`362.7` `NVFP4` / `372.9` `INT8`), `struct` (`1,071.5` `NVFP4` / `1,038.5` `INT8`) leads by `+4%–7%`, and `conv` `NVFP4` `gen=1024` reaches `473.6 tok/s` (`-0.1 tok/s` vs Basalt `473.7`); the aspirational `conv 500+` / `prose 400+` stretch target remains tracked for future drafter-architecture / speculative-tree iterations.

---

## 4. `nsys` Before/After Kernel Breakdown (`conv`, `NVFP4` KV, Warm `run 1`, `--cuda-graph-trace=node`)

| Kernel | Before (Avg / Total) | **After `#767` (Avg / Total)** | Delta |
| :--- | :---: | :---: | :---: |
| `q4_df2_gemm_sk` | `16.97 us` / `59.80 ms` | **`14.14 us` / `47.35 ms`** | **`-20.8%` total (`-16.7%` avg)** |
| `q4_df2_qk_prep` | `12.04 us` / `7.68 ms` | **`7.30 us` / `4.43 ms`** | **`-42.3%` total (`-39.4%` avg)** |
| `q4_df2_silu_quant` + `conv2_post` + `rmsnorm_quant` | `43.64 ms` (entry-PDL spin) | **Out of Top 25 (`< 3.9 ms` each)** | **Eliminated SM starvation** |
| `q4_df2_attn_gqa8x8_split` + `merge` | `28.44 us` / `6.97 ms` | **`0.00 ms` (single-launch `attn_q8` `14.70 us`)** | **Eliminated split + graph invalidation** |
| Total GPU Kernel Sum (Warm `run 1`) | `712.48 ms` | **`625.99 ms`** | **`-12.1%` GPU busy/spin sum** |

---

## 5. Gate 5 — Consumer `RTX 5070 Ti 16 GB` (`Official NVFP4` + `DFlash 2`, `0 OOM`, `100% 0-ULP`)

Measured with `N = 3` Interleaved `A-B-B-A` (`gen = 128`, `--repeat 2`, `26/40 VRAM + 14/40 HostPinned Bevy`, `VRAM 13.63 / 15.47 GiB`, `0 OOM`, `0 B` extra VRAM):

| Workload (`RTX 5070 Ti 16 GB`) | `0-ULP` | Cold `run 0` (`A → B`, Delta, Wins) | Warm `run 1` (`A → B`, Delta, Wins) | Accepted (`A → B`) |
| :--- | :---: | :---: | :---: | :---: |
| **`conv` (`NVFP4` KV)** | `PASS` | `162.1 → 169.2 tok/s` (**`+4.38%`**, `3/3`) | `199.8 → 206.1 tok/s` (**`+3.15%`**, `3/3`) | `85.7% → 100.0%` (`run 1`) |
| **`prose` (`NVFP4` KV)** | `PASS` | `95.0 → 104.7 tok/s` (**`+10.21%`**, `3/3`) | `96.2 → 106.0 tok/s` (**`+10.19%`**, `3/3`) | `49.6% → 61.9%` (`+12.3 pp`) |

---

## 6. Gate 1 / 2 / 3 Verification Summary

- **Gate 1 (Formal)**: `2,992` Lean 4 theorems across `42` modules (`0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified` PASS).
- **Gate 2 (SASS & Sanitizers)**: `sm_120a` & `sm_121a` `ci/audit_sass.py` PASS (`STACK: 0`, `0` spills, `0` `CALL.REL.NOINC`); `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` **`0 errors`**; `compute-sanitizer --tool synccheck --error-exitcode 77` **`0 errors`**.
- **Gate 3 (`0-ULP` Parity)**: `100%` bit-exact `tokens_sha256` (`Solo == Arm A == Arm B`) across all 6 `(prompt × KV)` combinations on `RTX PRO 5000 72 GB` and both `conv`/`prose` on `RTX 5070 Ti 16 GB`.
