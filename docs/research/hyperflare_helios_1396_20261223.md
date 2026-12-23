# Issue `#1396` Research Report: NVIDIA Hyperflare (`Helios` Rust Runtime + Unified KV/Recurrent Conversation State) Architecture Comparison

- **Date**: `2026-12-23`
- **Issue**: `#1396`
- **Target Reference**: [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (**Apache-2.0 License** — permissive, clean-room safe)
- **Primary Docs Audited**: `README.md`, `docs/core-principles.md`, `docs/runtime-core-design.md`, `docs/gpu-prefix-cache.md`, `verification/helios-lifecycle/README.md`, `helios/src/*` module layout.

---

## 1. Architectural Side-by-Side: NVIDIA Hyperflare vs. LeanSonic

Both projects target the **exact same niche**: zero-Python Rust serving directly on `libcuda.so` for **NVIDIA Blackwell workstations (`SM120` / `SM121`)**, long multi-turn coding agents, hybrid KV + Recurrent State models, Engram offload, and grammar-constrained decoding backed by formal verification.

| Dimension | NVIDIA Hyperflare (`Ignition` + `Helios`) | LeanSonic (`v3.9.0+`) |
|---|---|---|
| **Build / Prep Boundary** | **Split**: Python/PyTorch/FlashInfer/`b12x` offline `Ignition` captures CUDA graphs & exports signed Protobuf + `.safetensors` runtime cores via `Heliopause` (CUPTI introspection + VMM arena). | **Unified Zero-Python**: Single Rust binary loads raw `.safetensors` directly, compiles `sm_120a` kernels, performs algebraic `MXFP4 -> NVFP4` repacking, and captures graphs at runtime. |
| **Runtime Host (`Helios` vs `leansonic serve`)** | Minimal domain-agnostic Rust dispatcher (`helios/src/{cache,scheduler,replay,grammar,engram,offload,runtime_core/policy}.rs`); model compute lives strictly inside captured graphs. | Self-contained Rust + inline-PTX CUDA engines (`qwen4`, `qwen38`, `inkling2`, `muse-glimmer`, `nemochonk`) with direct control over Blackwell cliffs (`64 KiB` SMEM, `mxf4nvf4`, `CertHead`, `DualSlotReplaySSM`). |
| **Formal Verification** | **TLA+ (`Lifecycle.tla`, `SharedResident.tla`)** + Rust trace conformance + **Kani** sequential proofs + mutation testing (`verification/helios-lifecycle/`). | **Lean 4 (`9,810+` constructive theorems, `0 sorry`, `0` custom axioms)** one-way `LowRustIR` codegen (`generated_low_ir.rs` / `generated_spec.rs` / `.cuh`) + `ModelOptSynthesis` (`#1374`) + `109/109` faithfulness mutation gate + `0-ULP` parity. |
| **KV + Recurrent State Management** | Unified content-addressed `PrefixCheckpointCache`: exact consumed-token endpoints (complete message boundaries + prompt end + terminal), parent-linked page chains, ancestor pinning, fenced retirement, captured maintenance graphs for snapshot/restore, and host/disk offload tiers. | `Qwen4`: multi-slot VMM CoW KV (`#808`) + RAM `PromptParkPool` + NVMe tier (`#1097`/`#1150`/`#1163`) + `#1032` think-history guard. `NemoChonk`: single pinned `30.2 MiB` GDP slot + `cuMemcpyBatchAsync_v2` (`#1385`) + exact-resend skip (`#1390`). |
| **Serving UX Policy** | Principle 9 (**Zero-argument serving**): pure `policy.rs` derives placement, KV sizing, offload, and prefix cache deterministically from core manifest + probed hardware (no env-var feature switches). | Auto-recipe detection (`is_nemochonk_dir`, `16 GB` Elastic VMM, `ModelOptSynthesis`), plus diagnostic `LEANSONIC_*` A/B toggles documented in `CONFIG_REFERENCE.md` / `MIGRATION_v2.md`. |

---

## 2. What NOT to Adopt (Architectural Boundaries)

1. **No Python `Ignition` / CUPTI Offline Core Export**:
   - Adopting an offline PyTorch/FlashInfer/CUPTI build step would break LeanSonic's core value proposition (zero Python dependency, instant direct `.safetensors` loading, Lean 4 SSOT over every kernel & launch parameter, and `0-ULP` exact algebraic `MXFP4 -> NVFP4`).
2. **No Fixed-Address 1 TiB Virtual Arena (`0x0800_0000_0000`) Serialization**:
   - Only needed to serialize/replay opaque PyTorch-captured CUDA graph pointers across processes; LeanSonic captures its own graphs live against known `DeviceBuf` addresses in milliseconds.

---

## 3. High-Value Clean-Room Patterns Applicable to LeanSonic (Apache-2.0)

Three design patterns in `Helios` (`docs/gpu-prefix-cache.md` & `verification/helios-lifecycle/README.md`) map cleanly onto LeanSonic's zero-dep Rust + `0-ULP` + Lean 4 SSOT architecture:

### Pattern 1 (High ROI — Candidate Follow-Up): Interior Complete-Message Boundary Anchor & Reasoning-Strip Protection + Hidden-Vector Exact-Resend
- **Helios mechanism**:
  - Distinguishes **Consumed** vs **Pending** vs **Visible** tokens and captures an interior complete-message boundary checkpoint *before* an open reasoning block (`<think>` / `[THINK]`) so that when the client strips prior assistant reasoning on turn `N+1`, prefix reuse still hits the interior message anchor without recomputing the entire conversation!
  - Stores the final hidden vector (`last_h`) at each checkpoint so a **full prompt hit** runs only the LM head / sampling step (zero layer replay) and works even when temperature, grammar, or RNG seed changes between retries.
- **LeanSonic mapping**:
  - `NemoChonk` (`#1353`, `#1385`, `#1390`) already snapshots `last_h_raw_f32` + `last_h_norm_bf16` inside its `30.2 MiB` pinned slot (`NC_PREFIX_REGION_COUNT_1385_SSOT = 66`), yet `#1390` currently restricts exact-resend skip to `unconstrained_greedy` because it replays only the saved `first_tok`!
  - Re-projecting the already-saved `last_h_norm_bf16` through the LM head on exact resend would extend `#1390` to **grammar-constrained (`response_format: json_object`) and sampling requests** with `+0 B` extra VRAM, and adding a 2-slot pinned pool (interior pre-assistant anchor + prompt end) would protect multi-turn coding agents when clients strip `[THINK]` history.

### Pattern 2 (Medium ROI): Offload-Aware GDSF Prefix Eviction with Monotonic Inflation Clock (`inflation_l`)
- **Helios mechanism**:
  - Orders GPU/RAM checkpoint eviction by Greedy-Dual-Size-Frequency (`clock_base_l + (reuse_mult * miss_cost_ns) / freed_pages`) with a `4×` multiplier for genuinely reused prefixes (inherited by children only when `parent_len * 2 >= tail_tokens`, blocking boilerplate-prefix scan pollution) and drops `miss_cost_ns` to `min(prefill_ns, host_restore_ns)` once confirmed offloaded to host/disk.
  - Role-preserving single-child interior compactions get priority `0` (evicted first without advancing `inflation_l`).
- **LeanSonic mapping**:
  - Directly applicable to `Qwen4`'s multi-tier `PromptParkPool` (VRAM -> RAM -> NVMe, `#1097`/`#1150`/`#1163`) if future multi-agent workloads exhibit scan-heavy eviction thrashing under LRU; trivially formalizable as a pure `LowRustIR` priority comparator in Lean 4.

### Pattern 3 (Medium ROI — Verification Synergy): Formal Scheduler Queue & Grammar Feedback-Barrier Invariants
- **Helios mechanism**:
  - `Lifecycle.tla` explicitly verifies `GrammarRequiresFeedbackBarrier` (a grammar-constrained slot requires exclusive `barrier = 1`, `Len(queue) = 1` so speculative/pipelined submissions never race with CPU/GPU grammar mask updates) and `QueuedReferencesRetainOwnership` (fenced retirement prevents premature page reuse on cancel).
- **LeanSonic mapping**:
  - Complements LeanSonic's existing Lean 4 `ServingAndPrompt/SchedulerAndSse.lean` and `StickySlotAndServeSsot1170.lean`: we can express the equivalent grammar-exclusivity & cancel-fence-retirement invariants directly as Lean 4 theorems (zero Java/TLC runtime dependency).

---

## 4. Conclusion & Recommendation

- **Close `#1396`** with this architectural comparison as a completed research audit.
- **No core architecture pivot** (keep LeanSonic's zero-Python direct `.safetensors` + Lean 4 SSOT model).
- **Recommended next concrete follow-up** (when prioritizing serving UX on `Mistral-5-Nano` / `Qwen4`):
  1. Extend NemoChonk `#1390` exact resend to **re-project cached `last_h_norm_bf16`** (enabling exact-resend prefill skip for JSON grammar & temperature changes at `+0 B` VRAM) + **2-slot interior message-boundary anchor** for `[THINK]`-stripped multi-turn agent loops.
  2. Benchmark Hyperflare (`Helios`) as a peer Blackwell `sm_120a` local-serving baseline once a shared model recipe (e.g., Qwen / DeepSeek / Mistral-5) is available in `hyperflare-recipes`.
