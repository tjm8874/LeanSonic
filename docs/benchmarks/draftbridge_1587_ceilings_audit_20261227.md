# Issue `#1587` Ceilings-First Audit: `DraftBridge` Host-Prefix Query & Extension on Blackwell (`sm_120a`)

- **Date**: `2026-12-27`
- **Target Issue**: `#1587` (`DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding`, Lee et al., `arXiv:2612.23924`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Model Audited**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `FP16 KV`, `40/40` VRAM, 5-layer `DFlash-2 cap=7`, `#841`/`#912` `SuffixDrafter` + `OnlineSpec` + `WeaverTree` active by default)
- **Verdict**: **CEILINGS-FIRST NO-GO (Audit-Only Close — `0` runtime code changes, `0` opt-in flags)**

---

## 1. Executive Summary (Stop-Rule & Keep-or-Revert Evaluation)

Issue `#1587` evaluates adding two mechanisms on top of LeanSonic's existing `#841` suffix drafter:
1. **Host-skip on suffix hit**: ALREADY implemented and active by default in `blocks/gdn_qsa_moe/mtp.rs` (`#704`/`#788`/`#841`/`#912`/`#923` `select_exact_copy_draft` + `O(1)` stateful `suffix_cursors` + `try_batch_suffix_drafts`), which already bypasses `DFlash-2` completely on `40.5%` of `code_edit` windows (`997.9 tok/s`) and `26.1%` of `rag_extract` windows (`1,054.3 tok/s`).
2. **Mid-draft host-prefix query (`history + cur + draft[0..p]`) + merged/extended verification**: Measured empirically on `RTX PRO 5000 72 GB` across all 4 required workloads (`code_edit`, `multiturn_refactor`, `rag_extract`, `prose`) with `100% 0-ULP` bit-exact token parity.

**Why `#1587` fails its Keep criteria (`>= +5%` repetitive E2E AND `<= 1%` non-repetitive regression)**:
1. **Zero Residual Within-Budget (`B <= 8`, `K = 7`) Gain (`0` modifications on all 3 repetitive workloads)**:
   - On the residual windows where `#841`/`#912` did not already skip `DFlash-2`, `DFlash-2` already predicts repetitive spans at `6.27–7.00 / 7` accuracy (`df2_acc = 138/22 = 6.27` on `code_edit`, `112/16 = 7.00` on `multiturn_refactor`, `107/17 = 6.29` on `rag_extract`).
   - Consequently, within the `B <= 8` (`K = 7`) verify budget, `DraftBridge` mid-draft suffix queries produced **`0` modified drafts** across `code_edit`, `multiturn_refactor`, and `rag_extract` — **`0.0%` residual same-budget gain**!
2. **Burst Extension (`K = 8..15`) Hits the Blackwell `B = 8 → 9` Verify Cliff**:
   - Extending a `DFlash-2` draft past `K = 7` into `B = 9..16` crosses Blackwell's discrete `B = 8 → 9` verify latency cliff (`7.473 → 9.211 ms` at `B = 9`, `13.632 ms` at `B = 16`, `+82.4%` slower verify per `plateautree_1585_ceilings_audit_20261227.md`) while STILL having paid the `DFlash-2` forward pass (`0.82 ms`).
   - Real E2E on `RTX PRO 5000 72 GB`: `code_edit` improves by only **`+0.26%`** (`997.9 → 1,000.6 tok/s`, failing `+5%`), `multiturn_refactor` **regresses `-8.93%`** (`1,140.9 → 1,039.0 tok/s`), and non-repetitive `prose` **regresses `-3.05%`** (`421.3 → 408.4 tok/s`, violating the `<= 1%` non-regression cap).

---

## 2. Empirical `RTX PRO 5000 72 GB` Telemetry (`Qwen4-35B-A3B NVFP4` + `DFlash-2`, `100% 0-ULP`)

### 2.1 Stage-1 Residual Window Breakdown (`main` Default `#841`/`#912` + `DFlash-2 cap=7`)

| Workload | `gen` Toks | `main` `tok/s` | Total Windows | `#841/#912` Already Skipped `DFlash-2` | Residual `DFlash-2` Windows | `DFlash-2` Mean Accepted (`acc/win`) | Same-Budget `K=7` `DraftBridge` Draft Mods |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code_edit` | `256` | `997.9` | `37` | **`15` (`40.5%`)** | `22` | `6.27 / 7` (`138`) | **`0`** |
| `multiturn_refactor` | `129` | `1,140.9` | `16` | `0` (`0.0%`) | `16` | **`7.00 / 7`** (`112`) | **`0`** |
| `rag_extract` | `167` | `1,054.3` | `23` | **`6` (`26.1%`)** | `17` | `6.29 / 7` (`107`) | **`0`** |
| `prose` (control) | `256` | `421.3` | `122` | `0` (`0.0%`) | `122` | `1.10 / 7` (`134`) | `1` (false-positive overhead) |

### 2.2 Stage-2 Real E2E Comparison (`1` Warmup + `4` Interleaved Trials, Median `tok/s`, `100% 0-ULP`)

| Workload | Arm A (`main`: `#841/#912` + `OnlineSpec` + `DFlash-2`) | Arm B (`DraftBridge` Same-Budget `K=7`) | Arm C (`DraftBridge` Burst Extend `K=15`) | Keep Gate (`>= +5%` rep / `<= 1%` prose) |
|---|---:|---:|---:|:---:|
| `code_edit` | `997.9 tok/s` | `911.5 tok/s` (`-8.66%`, `0` mods) | `1,000.6 tok/s` (**`+0.26%`**, `8` ext hits) | **FAIL (`+0.26% < +5%`)** |
| `multiturn_refactor` | `1,140.9 tok/s` | `997.8 tok/s` (`-12.55%`, `0` mods) | `1,039.0 tok/s` (**`-8.93%`**, `2` ext hits) | **FAIL (regression)** |
| `rag_extract` | `1,054.3 tok/s` | `1,093.2 tok/s` (`+3.69%`, `0` mods) | `1,143.8 tok/s` (`+8.49%`, `4` ext hits) | Mixed (only 1/3 rep) |
| **`prose` (control)** | **`421.3 tok/s`** | `408.3 tok/s` (**`-3.07%`**) | `408.4 tok/s` (**`-3.05%`**) | **FAIL (`-3.05% > 1%` cap)** |

---

## 3. Clean-Room Attribution & Decision

- **Idea Reference**: Lee et al., *DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding*, `arXiv:2612.23924` (2026-12-15). Zero external code referenced or copied.
- **Decision**: Closed **audit-only** per `#1587` Keep-or-Revert & Ceilings-First discipline (zero runtime code or opt-in flags added). LeanSonic's existing `#841`/`#912` host-skip + `OnlineSpec` + `DFlash-2` already captures the repetitive-workload speedup (`998–1,141 tok/s`) without crossing the `B = 8 → 9` Blackwell cliff or regressing `prose`.
