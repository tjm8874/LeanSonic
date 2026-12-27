# Issue `#1586` Ceilings-First Audit: `DraftPort` Affine Reuse (`Qwen4 DFlash-2 → Qwen3.8-Flash-Next`)

- **Date**: `2026-12-27`
- **Target Issue**: `#1586` (`DraftPort: Reusing Parallel Drafters Across Models and Tokenizers for Speculative Decoding`, Hou & Kwok, `arXiv:2612.39087`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Target Pair Audited**: `Qwen4-35B-A3B` 5-layer `DFlash-2` drafter (`qwen4-35b-a3b-dflash2`) → `Qwen3.8-Flash-Next` (`qwen38-z24`, `48/48` VRAM + `27.6 GiB` HostPinned Engram + built-in 1-layer `QSA+MoE MTP`)
- **Verdict**: **CEILINGS-FIRST NO-GO (Audit-Only Close — `0` runtime code changes, `0` offline weights/flags)**

---

## 1. Executive Summary (Structural, VRAM & `(step_ms, accepted_len)` Ceiling Audit)

Issue `#1586` specifies a strict Ceilings-First check prior to building an offline affine-calibration pipeline: inspect tokenizer/architecture compatibility, evaluate identity-map feasibility, and evaluate separate `(step_ms, accepted_len)` headroom against the Keep bar (**`>= 70%` of dedicated drafter `accepted_len` AND `>= +15%` E2E `tok/s` over Solo**).

Direct inspection of canonical `config.json`, `tokenizer.json`, and `safetensors` headers plus live `RTX PRO 5000 72 GB` measurements prove that porting `Qwen4 DFlash-2` to `Qwen3.8-Flash-Next` is **structurally and quantitatively net-negative**:

| Property | `Qwen4-35B-A3B` (`qwen4-35b-a3b-nvfp4`) | `Qwen4 DFlash-2` (`qwen4-35b-a3b-dflash2`) | `Qwen3.8-Flash-Next` (`qwen38-z24`) | Compatibility Impact |
|---|---|---|---|---|
| **Tokenizer Vocab & Merges** | `248,044` BPE tokens, `0` diffs | Tied to Qwen4 | `248,044` BPE tokens (`100%` identical merges & added tokens) | Exact same tokenizer (`0` cross-tokenizer remapping needed) |
| **`hidden_size`** | `2,048` | `2,048` (`fc.weight [2048, 10240]`, 5 target layers `[19,23,27,31,35]`) | **`2,560`** (`48` layers) | **Identity map mathematically impossible (`2560 != 2048`)** |
| **`embed_tokens` / `lm_head`** | `BF16 [248320, 2048]` (`1.02 GiB` each) | **ZERO (`0 B`)** — weight-tied directly to Qwen4 | `BF16 [248320, 2560]` (`1.27 GiB`) | Requires **3 projections** (`embed`, `5×2560→2048` context, `2048→2560` head) or extra `+1.02 GiB` Qwen4 `lm_head` |
| **Extra VRAM Overhead** | — | `~0.8 GiB` drafter weights | Already `~40 GiB` VRAM (`48/48` experts) + `27.6 GiB` HostPinned Engram | **`+1.84 GiB` extra VRAM** (vs **`0 B`** for Qwen3.8's built-in 1-layer `MTP`) |

---

## 2. Live `RTX PRO 5000 72 GB` `(step_ms, accepted_len)` Arithmetic Proof of Net-Negative Ceiling

Measured warm (`--repeat 2`, run 1, `128` generated tokens, `RTX PRO 5000 72 GB`):

| Workload (`qwen38-z24`, `48/48` VRAM) | Mode | `ms/tok` | `tok/s` | `accepted_len` (`tok/win`) | Verify `step_ms` |
|---|---|---:|---:|---:|---:|
| Synthetic `128`-tok prompt | `Solo (spec=0)` | `5.65 ms` | **`177.0 tok/s`** | `1.00` | `5.65 ms` (`B=1`) |
| Synthetic `128`-tok prompt | Built-in `MTP (spec=3, host MoE)` | `6.85 ms` | `145.9 tok/s` | `2.46` (`49.4%`) | `12.6 ms` (`B=4`) |
| Real GPU Architecture Prose | `Solo (spec=0)` | `5.65 ms` | **`177.0 tok/s`** | `1.00` | `5.65 ms` (`B=1`) |
| Real GPU Architecture Prose | Built-in `MTP (spec=3, host MoE)` | `6.54 ms` | `152.9 tok/s` | `2.67` (`55.6%`) | `12.6 ms` (`B=4`) |

### Quantitative Break-Even Calculation (`B = 4` vs `B = 8` on `Qwen3.8-Flash-Next`)
1. On `Qwen3.8-Flash-Next` (`48`-layer `3.5bpw` FLiST + Engram), target verification scales steeply with batch width: **`B = 1` = `5.65 ms`**, **`B = 4` = `12.6 ms` (`2.23×`)**, and `B = 8` exceeds `~18–20 ms`.
2. Adding a 5-layer `DFlash-2` forward pass (`0.82–1.31 ms` native on `RTX PRO 5000` per `pastree_1461_ceilings_audit_20261224.md`) plus affine projections (`5×2560 → 2048` + `2048 → 2560` = `~0.15 ms`) yields a total window cost of:
   - At `K = 3 (B = 4)`: `~13.6 ms/win` -> requires `>= 2.41 tok/win` just to tie `Solo (177.0 tok/s)`, and **`>= 2.77 tok/win`** (`59%` of `K=3` — **higher than Qwen3.8's native trained MTP `2.67 tok/win`**!) to clear `+15%` (`203.6 tok/s`).
   - At `K = 7 (B = 8)`: `~19.5 ms/win` -> requires `>= 3.45 tok/win` just to tie `Solo`, and **`>= 3.97 tok/win`** to clear `+15%`. Even *native* trained `Qwen4 DFlash-2` on `Qwen4` itself only achieves **`2.19 tok/win`** on prose (`2.93 tok/win` on code) — yielding **`~112–150 tok/s` (`-15%` to `-37%` SLOWER than Solo `177.0 tok/s`)** even under an optimistic `100%` transfer ratio!
3. Moreover, every currently supported LeanSonic model already ships its own native drafter (`Qwen4`: `DFlash-2` + `MTP`, `Inkling-2`: `DFlash-2`, `Muse-Glimmer`: `DFlash-2`, `Qwen3.8`: built-in `MTP`/`DMTP`, `NemoChonk`: built-in `MTP`, `Dory2`: `loop_draft` + `Suffix`).

---

## 3. Clean-Room Attribution & Decision

- **Idea Reference**: Hou & Kwok, *Reusing Parallel Drafters Across Models and Tokenizers for Speculative Decoding (DraftPort)*, `arXiv:2612.39087` (2026-12-23). Zero external code referenced or copied.
- **Decision**: Closed **audit-only** per `#1586` Ceilings-First stop rule. Revisit only if a future weight-class target model arrives **without** a native drafter AND exhibits near-flat `B = 1..8` verify scaling (`verify(B=8) / verify(B=1) <= 1.5×`).
