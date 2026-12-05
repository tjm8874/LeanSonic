# Contributing to LeanSonic

Thank you for contributing to **LeanSonic** — the Lean 4-verified minimalist NVIDIA Blackwell (`sm_120` / `sm_100`) inference engine for `Inkling-2-Mini`, `Qwen3.8-Flash-Next`, and `Qwen4-35B-A3B`.

LeanSonic is architected for **Zero-Human-Review Autonomous & Multi-Agent Engineering** (`Issue → Focused Branch → PR → 5 Machine Gates → Merge`). Human contributors and AI agents pass the exact same formal, static, numerical, and hardware gates.

> **Role Separation (`#511`)**:
> - **Humans**: Start here for repository boundaries, the 1-command verification entrypoint, PR workflow, and SemVer policy.
> - **AI Coding Agents**: Load [`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md) (`leansonic_contribute`) and consult the Lean-generated [`docs/ARCHITECTURE_AND_KERNEL_MAP.md`](./docs/ARCHITECTURE_AND_KERNEL_MAP.md).
> - **Permanent Anti-Bloat Rule**: *Recurring agent failure modes are converted into CI checks, Lean 4 theorems, or unit tests — never into new prompt prose.*

---

## 1. Immutable Trust Core (`Gate 0` — Do Not Modify)

To prevent reward hacking and protect self-hosted GPU runners, autonomous PRs are mechanically blocked (`ci/check_immutable_core.py` + `CODEOWNERS`) from modifying:
- `spec/LeanSonic/Axioms.lean`, `ci/**`, `.github/**`, `CODEOWNERS`, `benches/goldens/**`
- `initial_basalt_targets` in `docs/benchmarks/targets.json`
- Third-party Rust dependencies (`Cargo.toml` must remain `0` external crates / pure Rust `std`)
- Hand-edits to `@generated` SSOT artifacts (`generated_*.rs`, `leansonic_verified.cuh`, `docs/CONFIG_REFERENCE.md`, `docs/ARCHITECTURE_AND_KERNEL_MAP.md` — regenerate only via `cd spec && lake exe leansonic-gen ..`)

---

## 2. Single-Command Local Verification (`Gates 0–3`)

Run all CPU/static/formal/hygiene gates with a single command before opening or updating a PR:

```bash
./tools/check_all_gates.sh
# On a CUDA 12.8+ / 13.x Blackwell host, also audit compiled sm_120a & sm_121a cubins:
RUN_CUDA_SASS=1 ./tools/check_all_gates.sh
```

| Gate | Automated Enforcement | What It Verifies |
| :--- | :--- | :--- |
| **Gate 0** | `ci/check_immutable_core.py` | Zero Immutable Trust Core edits & zero external crates. |
| **Gate 1** | `lake build` + `ci/check_lean_axioms.py` + `non_interference_gate` | `0 sorry`, `0 native_decide`, `0` custom `axiom`, `0` `@generated` drift, and `#499` cross-model `0-ULP` non-interference. |
| **Gate 2** | `tools/check_hygiene.py` + `ci/audit_sass.py` + `clippy -D warnings` | Public privacy/character hygiene (`hygiene_gate.rs`), `STACK: 0` / `STL,LDL: 0` / `odd_UR: 0`, `cargo fmt --check`, and warning-free Clippy. |
| **Gate 3** | `cargo test --workspace` + `compute-sanitizer --padding 65536` | Unit/integration parity (`Solo == MTP == DFlash2` `0-ULP`) + exact-size memcheck (`0` errors & `rc == 77` planted-fault red controls on touched CUDA kernels). |
| **Gate 4** | `leansonic canary` / `eval-kld` / `bench` (`ABBA`) | Factual + `16K–128K` needle non-collapse, KLD bounds on quantized paths, and interleaved `ABBA` throughput receipts under GPU `flock`. |

---

## 3. PR Workflow & Versioning (`vX.Y.Z`)

1. **Focused Scope**: Keep each PR scoped to one clear issue or hypothesis (`perf(...)`, `feat(...)`, `fix(...)`, `test(...)`, `docs(...)`) and attach reproducible `ptxas`/`cuobjdump`, sanitizer, and `ABBA` receipts in the PR body.
2. **Public Hygiene**: Enforced automatically by `python3 tools/check_hygiene.py` (no RFC-1918 LAN IPs, workstation home paths, raw `GPU-<UUID>` serials, internal SSH hostnames, `.cubin`/`.sqlite` traces, or corrupted/Trojan characters).
3. **Versioning Policy (`vX.Y.Z`)**:
   - **Major (`X`)**: Lean formal Trust Core specification changes or a new LLM family milestone.
   - **Minor (`Y`)**: Substantial batch of autonomous optimization PRs integrated.
   - **Patch (`Z`)**: Targeted snapshot pin at a specific PR adoption (`README.md` & `README.ja.md` release tables updated in newest-first order).
