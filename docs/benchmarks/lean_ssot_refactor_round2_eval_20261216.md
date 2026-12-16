# Lean 4 SSOT Worst-3 Wiring & Bloated Proof Refactoring — Round 2 Effectiveness Report (`2026-12-16`)

## 1. Objective

Evaluate the **marginal effectiveness and diminishing-returns curve** of running a second full self-improvement cycle (**Round 2**) of:
1. **Lean SSOT % Worst-3 Verification & Wiring** (targeting both the remaining Critical Domain gaps and the top `0.0%` core Rust state machines that already had un-wired Lean proofs), and
2. **Bloated Lean 4 Proof Module Refactoring** (splitting every remaining `> 1,600`-LOC monolith while keeping `100%` of namespaces, declaration names, and `240/240` `spec/theorem_locks.json` statement+closure hashes bit-exact with `0` Gate 0 edits),

directly compared against **Round 1** (`#995`, `#1006`–`#1010`, `#1013`–`#1014`, `#1020`–`#1022`, `#1030`), to establish objective quantitative triggers for **when to schedule Round 3**.

---

## 2. Round 2 Scope & Real Defects / Drift Caught

### 2.1 Worst-3 Lean SSOT Verification & Wiring

1. **`crates/leansonic-core/src/engram_ssd.rs`** (`0.0%` baseline -> wired to `EngramPrefetch.lean` via `16` `ENGRAM_*_SSOT` constants + `13` `LowRustIR` functions):
   - **Defect #2a (Integer Overflow Hazard)**: `EngramSsdStore::open(shards, cache_mib)` computed `cache_mib.max(1) * 1024 * 1024` without clamping to `[1, 16384]` (unlike `EngramSsdConfig::from_env_values`), overflowing `usize` on huge direct-caller `cache_mib`. Fixed via `engram_clamp_cache_mib_r2_ir` + `engram_cache_per_stripe_entries_r2_ir` (`engram_ssd_cache_clamp_and_budget_safe_r2`).
   - **Defect #2b (Out-of-Bounds Slice Panic Hazard)**: `EngramSsdStore::open` only checked `row_bytes == 0`, allowing `row_bytes > 256` to pass even though `AnchorPrefetchBuf` hardcodes `hit_raw: [[u8; 256]; 16]` and `begin_anchor_prefetch` slices `&mut buf.hit_raw[h][..rb]`. Fixed fail-closed via `engram_row_bytes_valid_r2_ir` (`0 < row_bytes <= 256`).
   - **Defect #2c (Telemetry Hit Overcount on Deduplicated Anchor Misses)**: `gather_verify_window_with_anchor_f32` computed `anchor_hits = 16usize.saturating_sub(n_misses)`, overcounting cache hits whenever two anchor heads deduplicated onto the same missing `(shard_idx, row_idx)` key. Fixed to exact `buf.hit_mask.count_ones() as usize`.
   - **Bonus**: Eliminated the 2 unused-variable compiler warnings in `EngramPrefetch.lean`.

2. **`crates/leansonic-core/src/basin_kv.rs`** (`0.0%` baseline -> wired to `BasinKv.lean` via `8` `BASIN_KV_*_SSOT` constants + `9` `LowRustIR` functions):
   - **Defect #1a (3-Way Qwen3.8 Working-Set Drift)**: `BasinKv.lean` (`q38BasinKvLayout` = `2048` / `48` sparse blocks), `basin_kv.rs` (`DEFAULT_Q38_WORKING_SET = 1920` / `44` sparse blocks), and `q38_default` doc (`1536` / `32` sparse blocks) had drifted apart across 3 different values. Unified on Lean SSOT `q38BasinKvDefaultLayoutR2` (`W = 1920 = 128 + 44*32 + 384`, `q38_basin_kv_default_r2_valid`).
   - **Defect #1b (Divide-by-Zero & Overflow Hazard)**: `BasinKvConfig::sparse_blocks`, `BasinKvConfig::apply_env_overrides`, and `BasinKvHostSlot::select_top_k_blocks` performed unguarded `/ self.block_size`, `/ self.n_kv`, and `self.sinks + self.local_window` addition (unlike `AuthorityKvMask::from_role_spans` which used `block_size.max(1)`). Fixed via total/overflow-safe Lean `LowRustIR` (`basin_sparse_blocks_r2_ir`, `basin_working_set_tokens_r2_ir`, `basin_env_align_working_set_r2_ir`, `basin_select_cand_end_r2_ir`; `basin_kv_r2_zero_safe_and_bounded`).

3. **Critical Domain Closure (`spec_curvek.rs`, `spec_sampling.rs`, `vram_admission.rs`) + `qwen4_mtp.rs`**:
   - Eliminated **all `2` remaining Critical Domain unverified magic literals** (`spec_curvek.rs:1050` bit-shift `'48'` replaced by `q4_suffix_peek_{is_valid,take,delta,new_m}_r2_ir`; `spec_curvek.rs:1210` `1e-12` replaced by named tolerance + `curvek_ord_gt_r2_ir`).
   - Moved `VmmAuditError::format_with_ledger` into Lean-generated `generated_spec.rs`, bringing `vram_admission.rs` to **`20/20` (`100.0%`) Lean-guarded decisions**.
   - Closed all `7` remaining unverified branches in `spec_sampling.rs` (`0` unverified, **`100.0%` verified**) and `29` of `38` remaining Critical Domain unverified decisions (`38 -> 9`, **`93.74%` Lean-guarded / `98.18%` verified**).
   - Wired `Q4_VERIFY_MAX_B` (`Q4_VERIFY_MAX_B_SSOT`) and `effective_suffix_burst_cap_774` (`q4_effective_suffix_burst_cap_r2_ir`) in `qwen4_mtp.rs` (`q4_effective_suffix_burst_cap_bounds_r2`).

### 2.2 Bloated Lean 4 Module Refactoring (`4` Monoliths -> `11` Focused Submodules + `4` Thin Barrels)

| Original Monolith | Pre-Split LOC | Split Submodules (LOC) | Pre-Split Incremental `lake build` | Post-Split Leaf `lake build` | Speedup |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `Proofs/GrammarBitset.lean` | `1,991` | `CoreAndBitset` (`857`), `StringAndJsonObj` (`698`), `UnionAndCertVerify` (`449`) | `0.99s` | `0.58s` | **`1.71×` (`-41.4%`)** |
| `Proofs/VramAdmission.lean` | `1,936` | `CoreAndLedger` (`617`), `ResidencyAndArena` (`484`), `VmmAuditAndComp` (`852`) | `1.41s` | `0.99s` | **`1.42×` (`-29.8%`)** |
| `Proofs/SpecVerify/SamplingAndCurveK.lean` | `2,008` | `SamplingBase` (`854`), `CurveKLowIr` (`410`), `NucleusAndTree` (`757`) | `2.13s` | `0.78s` / `1.31s` | **`2.73×` / `1.63×`** (+ parallel build) |
| `Proofs/HadamardKvStickySlot.lean` | `1,694` | `KvAndPromptPark` (`902`), `DiskEvictAndPrefixReuse` (`800`) | `1.51s` | `1.10s` | **`1.37×` (`-27.2%`)** |

Also resolved the final remaining Lean unused-variable linter warning (`ServingAndPrompt/SchedulerAndSse.lean:244`), achieving **`0` warnings across all `212` `lake build` jobs**, **`0` modularity warnings**, **`max_proof_lines = 79 <= 80`**, and **`240/240` `theorem_locks.json` statement+closure hashes preserved bit-exact (`0` Gate 0 edits)**.

---

## 3. Quantitative Comparison: Round 1 vs Round 2

| Metric | Pre-Round 1 Baseline | Post-Round 1 (Pre-Round 2) | Post-Round 2 | Round 1 Delta | Round 2 Delta | Diminishing-Returns Signal |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Critical Domain Constants SSOT** | `~70%` | `100.0%` (`142/142`) | **`100.0%` (`167/167`)** | `+30.0 pt` | `0.0 pt` (saturated) | Saturated at `100%` |
| **Critical Domain Functions SSOT** | `~68%` | `100.0%` (`240/240`) | **`100.0%` (`272/272`)** | `+32.0 pt` | `0.0 pt` (saturated) | Saturated at `100%` |
| **Critical Domain Decisions Guarded** | `~20%` | `84.20%` (`389/462`) | **`93.74%` (`464/495`)** | `+64.2 pt` | **`+9.54 pt`** | High-value closure (`98.2%` verified) |
| **Critical Domain Unverified Magic** | `~35+` | `2` | **`0`** | `-33+` | **`-2` (`100%` cleared)** | Saturated at `0` |
| **Overall Rust Constants SSOT** | `~10%` | `17.10%` (`134/784`) | **`21.88%` (`177/809`)** | `+7.1 pt` | **`+4.78 pt`** | Still strong (~`67%` of R1) |
| **Overall Rust Functions SSOT-Wired** | `~9%` | `15.07%` (`474/3146`) | **`16.48%` (`524/3179`)** | `+6.1 pt` | **`+1.41 pt`** | Slowing (`~23%` of R1) |
| **Overall Rust Decisions Guarded** | `~1%` | `4.87%` (`562/11547`) | **`5.52%` (`639/11576`)** | `+3.9 pt` | **`+0.65 pt`** | Slowing (`~17%` of R1) |
| **Audited Lean 4 Theorems / Modules** | `~5,050 / 56` | `5,526 / 68` | **`5,684 / 79`** | `+476 / +12` | **`+158 / +11`** | Steady |
| **Real Bugs / Drift Caught (Severity)** | — | **6 high-severity runtime bugs** (`#1013` top_p drift, `#1014` ledger return, `#1020/#1021` dyadic/tree bugs, `#1022` `usize::MAX` sat, `#1030` tail recheck) | **5 defensive/drift defects** (Q38 3-way layout drift, `block_size=0` / `n_kv=0` div0, `cache_mib*1MiB` overflow, `row_bytes>256` panic, dedup hit overcount) | **High (active inference correctness)** | **Medium (edge-case hardening & drift)** | Noticeable severity taper (expected!) |
| **Max Lean Proof File LOC** | `3,372` | `1,991` (`2,008` w/ R2) | **`1,262`** | `-1,381` (`-41.0%`) | **`-729` (`-36.6%`)** | Now `0` files `> 1,300` LOC |
| **Lean Modularity / Compiler Warnings** | `14` mod / `3` comp | `0` mod / `3` comp | **`0` mod / `0` comp** | `-14` mod | **`-3` comp (`0` total)** | Saturated at `0` |
| **Leaf Incremental `lake build` Time** | `~3–4s` | `0.99–2.13s` | **`0.58–1.31s`** | `~2×` | **`1.37×–2.73×`** | Approaching Lake overhead floor (`~0.5s`) |

---

## 4. Data-Driven Recommendation: When to Run Round 3

Round 2 confirmed a clear, healthy **diminishing-returns inflection**:
- **Critical Domain** is now effectively saturated (`100.0%` consts, `100.0%` fns, `100.0%` loops, `98.18%` verified decisions, `0` unverified magic literals).
- **Lean Proof Modularity** is now well below danger thresholds (`0` files `> 1,300` LOC, max `1,262` LOC, `0` modularity warnings, `0` compiler warnings, leaf rebuilds at `0.58–1.31s`, close to Lake's `~0.5s` fixed startup floor).
- **Bug-finding yield** shifted from Round 1's **6 active inference-path correctness bugs** to Round 2's **5 defensive edge-case / spec-drift defects** — still clearly positive ROI, especially for `engram_ssd.rs` and `basin_kv.rs`, but no longer urgent to repeat immediately.

### Recommended Triggers for Round 3 (Event-Driven, NOT Immediate)

Do **not** run Round 3 immediately. Trigger Round 3 only when **any one** of these concrete thresholds is crossed:

1. **Feature / PR Volume Trigger**: After **`+15–20` feature/perf PRs** (roughly `1–2` minor releases, e.g., around **`v3.5.0`**) or after a new major subsystem (such as `sticky_slot.rs` / `serving/mod.rs` / `qwen4_mtp.rs` state machines) accumulates significant new logic.
2. **Lean Monolith Trigger**: Whenever **any** `spec/LeanSonic/Proofs/**/*.lean` file crosses **`1,500` LOC** (currently the largest is `1,262` LOC, leaving a `238`-LOC safety cushion) OR `modularity warnings > 0`.
3. **Scope Expansion Trigger (Next Step-Change in ROI)**: When promoting the next batch of Rust state-machine files (`engram_ssd.rs`, `basin_kv.rs`, `sticky_slot.rs`) into `ci/lean_coverage.toml`'s `critical_globs` (requires explicit `human-core-override`), OR when expanding Lean SSOT into **CUDA launch/tiling headers** (`kernels/include/leansonic_verified.cuh`, currently `11.3%` CUDA constants / `0.3%` CUDA functions).
