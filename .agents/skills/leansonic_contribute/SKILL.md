---
name: leansonic_contribute
description: >-
  Irreducible NVIDIA Blackwell (sm_120a/sm_121a) cliff laws, Ceilings-First / Keep-or-Revert / ABBA
  optimization discipline, shared GPU flock etiquette, and 1-command gate pointers for LeanSonic.
---

# LeanSonic Agent Skill (`leansonic_contribute`)

> **Permanent Rule**: Convert recurring agent failure modes into CI checks, Lean 4 theorems, or unit tests — **never** into new prompt prose (`SKILL.md <= 3.5 KiB` enforced by `hygiene_gate.rs`).

## 1. SSOT Pointers (Do Not Duplicate Here)
- **All Static, Formal, Hygiene & Unit Gates (Gates 0–3 CPU)**: `./tools/check_all_gates.sh` (set `RUN_CUDA_SASS=1` on CUDA hosts; blocks edits to `Axioms.lean`, `ci/`, `.github/`, `CODEOWNERS`, `benches/goldens/`, `@generated` drift, `sorry`/custom `axiom`, external crates, and privacy/hygiene leaks).
- **Kernel → Rust Callers → Lean Theorems → Minimal Tests**: [`docs/ARCHITECTURE_AND_KERNEL_MAP.md`](../../../docs/ARCHITECTURE_AND_KERNEL_MAP.md) and `cargo run -p leansonic-cli -- impact <files...>`.
- **Human Overview & Versioning (`vX.Y.Z`)**: [`CONTRIBUTING.md`](../../../CONTRIBUTING.md).

## 2. Blackwell (`sm_120a` / `sm_121a`) Discrete Cliff Laws
- **SMEM Carveout Cliff (`128 KiB` L1+SMEM/SM)**: Discrete tiers `{0, 8, 16, 32, 64, 100} KiB` (`+1,024 B`/CTA driver-reserved). Crossing `64 KiB` drops L1 from `64 → 28 KiB` (`2 CTAs/SM`: keep `userSmem <= 31,744 B`; `3 CTAs/SM`: `<= 20,821 B`).
- **GeForce Tensor Core Rate**: Consumer `sm_120` runs BF16/FP16 MMA with FP32 accumulate at **`0.5x` rate**; `INT8`, `MXFP8`, and `NVFP4` run at full rate.
- **Zero-Spill & Grid Guards**: `65,536` regs/SM (`8`-reg granularity), `STACK: 0`, `STL/LDL: 0`, `0` odd-UR `LDGSTS`, vectorized `uint4`/`uint32_t` global loads (`0` `LDG.E.U8`), and chunk `grid.y <= 65,535`.

## 3. Ceilings-First, Keep-or-Revert & Sanitizer Discipline
1. **Ceilings First**: Compute Roofline practical ceilings (`50%` TC / `85%` GDDR7) before coding; change **one lever per experiment** and revert any non-winning complexity (log reverts in PR).
2. **Interleaved `ABBA` & Speculative Decomposition**: Judge warm medians (`N >= 6`, `ctl/cand/ctl`); report `(step_ms, accepted_len)` separately; count real tokenizer/`usage` tokens (never SSE chunks); prepend fresh uncached prefixes for Cold Prefill; compute `cN` rate as `sum(tokens) / (max_end - min_start)`.
3. **Exact-Size `compute-sanitizer`**: Every new/modified CUDA kernel requires `--tool memcheck --padding 65536 --error-exitcode 77` green (`0` errors) **plus** planted-fault red control (`rc == 77`; step scalar buffers by `>= 16 B`).

## 4. Shared GPU `flock` & Shell Etiquette
- **GPU Lock**: Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` + explicit `CUDA_VISIBLE_DEVICES` inside `flock -x /tmp/gpu<idx>.lock` before running benchmarks or sanitizers.
- **Process & Tool Safety**: Never run `pkill -f` (stop recorded PIDs only; check `dmesg` PCIe AER on Xid); pass `--body-file` to `gh`; archive from macOS with `COPYFILE_DISABLE=1 tar --no-xattrs`.
