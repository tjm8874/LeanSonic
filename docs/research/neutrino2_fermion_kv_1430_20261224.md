# Issue `#1430` Research Report: Neutrino-2 (26.4B Looped Model in 4.8 GB) & Fermion-KV (131K Context in 6.3 GB) Applicability on Blackwell `sm_120a`

- **Date**: `2026-12-24`
- **Issue**: `#1430`
- **Target Models**: `Inkling-2-Mini` (`26.4B` looped MoE) & `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`K=1..4` elastic looped GDP/GQA)
- **Public Technical Sources (Clean-Room Evaluation — Zero Code Copied)**:
  - Fermion Research Technical Article: *Neutrino-2: Frontier 26B Reasoning in 4.8 GB* (`2026-12-23`, `https://www.fermionresearch.com/research/neutrino-2/`)
  - Fermion Research Runtime (`Apache-2.0` PyPI runtime; note that Fermion-KV standalone OSS specification/repo is announced as pending public release as of `2026-12-24`).

---

## 1. Verdict: **CONDITIONAL / TRACKED (Defer Runtime Integration Until Public Spec + Open-Weights Check; Leverage Existing LeanSonic Equivalents Today)**

| Component | Fermion Research Public Claim | LeanSonic `v3.10.0` Status & SM120 Comparison | Verdict |
| :--- | :--- | :--- | :--- |
| **Fermion-KV** (`131K` ctx in `6.3 GB`) | Lossy/compressed KV cache enabling full `131,072`-token context in `6.3 GB` total RAM on `16 GB` laptops (standalone OSS release pending). | LeanSonic already ships **3 formally verified KV compression tiers** with exact Lean 4 invariants: (1) **`ExpPack` (`#1425`)**: `100% 0-ULP` lossless BF16 KV (`1.491×–1.507×` on real `Muse-Glimmer-1.5` & `NemoChonk` KV at `4.81–6.41 GB/s`), (2) **`NVFP4` / `INT8` KV**: `2×–4×` VRAM reduction (`Muse-Glimmer-1.5` `C=16 × 128K` = `2.1M` tokens on `32 GB` PRO 4500), (3) **`BasinKV` (`#871`/`#1241`)**: `O(1)` bounded-VRAM sparse KV offload to Host RAM (`WHT4`/`INT8`). | **DEFER** until Fermion-KV's OSS spec & license are published; cannot enter default `0-ULP` path without a deterministic error certificate. |
| **Sub-2-Bit Looped QAT Packing (`4.8 GB` for `26.4B`)** | `11×` compression (`~1.45 bpw` effective) via quantization-aware training (QAT) / custom ternary-family packing retaining `98.8%` across 9 benchmarks (`0` repetition loops across `11,689` prompts). | On Blackwell `sm_120a`, native Tensor Cores execute `mxf4nvf4` (`NVFP4`) and `m16n8k32` (`INT8`) at full rate, whereas sub-2-bit ternary unpacking must lift in ALU/register (`#225` `prmt` 9-pair ternary LUT) before FP16/BF16 MMA (**which runs at `0.5×` rate on consumer GeForce `sm_120`**!). For `Inkling-2-Mini`, LeanSonic's `FLIST 3.5bpw` (`16 GB` GPU resident) and `NVFP4` (`18.4 GiB`, `268.6 tok/s` with DFlash-2) already fit cleanly on `RTX 5070 Ti 16 GB` / `PRO 4500 32 GB` without retraining weights. | **NO-GO for PTQ** (retraining/QAT checkpoint required to avoid looped error compounding); **RE-EVALUATE** if permissive open-weight QAT checkpoints with documented exact bit-layout are released. |
| **Compact Dedicated Draft Head (`131 MB`, `2.7%` of model, `τ = 4.97`)** | Self-distilled `131 MB` speculative draft head (`165M+` tokens) achieving `τ = 4.97` on math (`44.4 → 102.1 tok/s` on M5 MBA). | Directly validates LeanSonic's speculative strategy: (1) **`Dory2.0-4B` `loop_draft` (`#1423`)** achieves **`0 B` extra weights** (`0.0%` overhead!) and **`avg_emit = 4.70 tok/rnd`** (`+43.6%` / `1.44×` `N=6` ABBA on PRO 5000 & PRO 4500, `100% 0-ULP`), (2) **`DFlash-2` / `MTP`** delivers `2.0×–3.2×` on `Qwen4`, `Muse-Glimmer-1.5`, `Inkling-2-Mini`, and `Mistral-5-Nano`. | **VALIDATED (Already Covered)**: `loop_draft` (`0 B`) + `DFlash-2` / `MTP` already saturate SM120 verify throughput. |

---

## 2. Blackwell `sm_120a` Roofline & Formal Verification Analysis

1. **Looped Error Amplification Constraint**:
   - In a looped model (`Inkling-2-Mini` 48 logical visits; `Dory2.0-4B` 124 logical visits at `K=4`), recurrent block quantization noise feeds back into the hidden state across `K` iterations. Post-training quantization (PTQ) below `3.5 bpw` typically degrades looped reasoning unless compensated by QAT (as Neutrino-2 uses) or exact high-precision recurrent seams (`Dory2.0-4B` keeps `Q8_K_XL` `4.00 GiB`, achieving `KLD = 0.001753` at `K=4` vs official BF16!).
2. **Consumer Blackwell (`sm_120`) `0.5×` BF16 MMA Cliff**:
   - Even if a `4.8 GB` checkpoint halves weight DRAM traffic vs `10–12 GB` `3.5 bpw` FLIST on `C=1` decode, lifting sub-2-bit packed weights into BF16/FP16 registers for prefill or `C >= 8` batched decode hits GeForce `sm_120`'s **`0.5×` BF16 Tensor Core rate** (unlike `NVFP4` `mxf4nvf4` which runs at **`1.0×` full rate**).
   - For `C=1` decode on `16 GB` consumer GPUs (`RTX 5070 Ti`, `896 GB/s`), DRAM bandwidth is the ceiling (`4.8 GB / 760 GB/s ≈ 6.3 ms/tok` theoretical ceiling before loop count multiplier).
3. **Lean 4 Verifiability**:
   - Any future Fermion-KV integration MUST be opt-in unless it satisfies a lossless `BitVec` bijection theorem (like `ExpPackKv1425.exppack_rotr16_rotl16_id_1425`) or an explicit bounded-error certificate (`BasinKv.lean`).

---

## 3. Concrete Follow-Up Trigger

Re-open implementation only when:
1. Fermion-KV publishes its standalone open-source specification under a permissive license (`MIT` / `Apache-2.0`), enabling clean-room Lean 4 error-bound analysis vs `ExpPack` (`#1425`) + `BasinKV` (`#1241`).
2. Open-weight QAT ternary/sub-2-bit checkpoints with verified exact bit-packing specifications are available for LeanSonic's target models.
