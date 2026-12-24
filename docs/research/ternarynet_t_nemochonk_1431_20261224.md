# Issue `#1431` Research Report: TernaryNet 1.99 bpw Exact-Packed Ternary + Nine-Level MoE (`T-NemoChonk-Flash-422B`) Evaluation on Blackwell `sm_120a`

- **Date**: `2026-12-24`
- **Issue**: `#1431`
- **Target Models**: `Mistral-5-Nano (NemoChonk-Nano-95B-A7B)` (16 GB / 32 GB VRAM residency) & future `>200B` MoE models
- **Public Permissive Sources (Clean-Room Evaluation — Zero Code Copied)**:
  - Hugging Face Model Card: `TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF` (`2026-12-23`)
  - Reference Fork Metadata: `TernaryNet/llama.cpp` (`MIT License`, release `t-nemochonk-v1.0-ce0c72e`)

---

## 1. Verdict: **GO FOR FUTURE RESEARCH / OPT-IN 16 GB MO-E PACK (NO-GO AS DEFAULT OVER `NVFP4` ON 32–72 GB)**

TernaryNet's `1.99 bpw` hybrid **exact-packed ternary (`{-1, 0, +1}`, `87.3%` of weights) + nine-level (`{-4..+4}`)** routed-expert quantization is a **genuinely high-value breakthrough for VRAM-starved (`16 GB` / `32 GB`) ultra-large MoE models**, avoiding the catastrophic accuracy collapse of `IQ1_M` (`92.1%` vs `78.3%`, `+13.8 pt`, within `-1.3 pt` of the `93.6%` original 422B model across 6 frontier benchmarks!).

However, on Blackwell `sm_120a` for LeanSonic's current **`Mistral-5-Nano (95B-A7B)`**, its trade-off vs our existing **Algebraic `MXFP4 → NVFP4` (`#1270` / `#1313`)** depends sharply on VRAM tier:

| Dimension | LeanSonic Algebraic `NVFP4` (`#1270` / `#1313`) | TernaryNet `1.99 bpw` Exact Ternary + Nine-Level (`#1431`) | Winner on `sm_120a` |
| :--- | :--- | :--- | :--- |
| **Weight Footprint (`NemoChonk-Nano-95B`)** | `48.48 GiB` (`~4.25 bpw` routed experts + NVFP4 dense) | **`~23.6 GiB` projected** (`~1.99 bpw`, `-51%` VRAM!) | **TernaryNet (`2.05×` smaller)** — fits **`95B-A7B` 100% On-VRAM on a single `32 GB RTX PRO 4500`**! |
| **Weight Footprint (`NemoChonk-Flash-422B`)** | `~215 GiB` (`NVFP4`) | **`105.17 GB`** (fits `2× RTX PRO 6000` at `68 tok/s`) | **TernaryNet** |
| **Blackwell `sm_120a` Hardware ISA** | Native full-rate `mma.sync.aligned.m16n8k64.mxf4nvf4` Tensor Cores (`490 TFLOP/s` on PRO 5000, `0` ALU dequant overhead, `12,842 tok/s` 16K prefill) | Exact radix-3 (`3^5 = 243 <= 256`, `5` trits/byte = `1.60 bpw`) and radix-9 (`9^2 = 81` or `2` nine-level/byte = `3.17 bpw`) unpack requires ALU/LUT (`prmt` / `dp4a` `s8`), NOT native `mxf4nvf4` TC! | **`NVFP4` for Prefill & Batched Decode**; **Ternary+9L competitive for `C=1` bandwidth-bound MoE Decode** |
| **Quantization Fidelity vs Official Checkpoint** | **`99.3015%` bit-exact** algebraic `MXFP4 → NVFP4` conversion (zero retraining / zero calibration loss) | Requires specialized TernaryNet quantization/optimization pass (`-1.3 pt` avg on 422B vs original) | **`NVFP4` when VRAM suffices (`72 GB`)** |
| **16 GB GPU (`RTX 5070 Ti`) Offload Residency** | `119/512` (`23.2%`) experts resident + AVX2/PCIe Dual-Bus (`127–151 tok/s`, `#1313`) | **`~260–300/512` (`51%–59%`)** experts resident + `2.1×` less PCIe/DDR5 transfer per cold expert! | **TernaryNet** (if a `T-NemoChonk-Nano-95B` GGUF is released) |

---

## 2. Blackwell `sm_120a` Dequantization & Lean 4 SSOT Feasibility

### 2.1 Existing LeanSonic Foundation (`#225` Single-`prmt` Ternary Unpack + `FLIST`)
LeanSonic ALREADY possesses the core SM120 building block needed for clean-room exact-packed ternary execution:
1. **Exact Base-3 (`5` trits/byte, `3^5 = 243 < 256`) & Base-9 (`2` nine-levels/byte, `9^2 = 81 < 256`) Arithmetic**:
   - Every valid packed byte `b < 243` bijectively decodes to `5` signed trits `t_i ∈ {-1, 0, +1}` via integer divmod or a `243 × 4 B` (`972 B`) constant/SMEM LUT — fitting effortlessly inside SM120's L1/constant cache (`<< 31 KiB` carveout cliff!).
   - With LeanSonic's `#225` `prmt` / `INT8` `dp4a` path, 4 unpacked `int8_t` trits pack directly into one `int32_t` register and execute via native **`__dp4a` (`s8 × s8 → s32`)** (for `C=1` decode GEMV) or **`mma.sync.aligned.m16n8k32.s8.s8.s32`** full-rate INT8 Tensor Cores (for prefill / batched verify), **completely avoiding consumer Blackwell's `0.5×` BF16 MMA cliff**!
2. **Lean 4 SSOT Formalizability (`100%` Exact)**:
   - Radix-3 bijection theorem: `∀ (t0 t1 t2 t3 t4 : Fin 3), decode5(encode5 t0 t1 t2 t3 t4) = (t0, t1, t2, t3, t4)` and `encode5 < 243 < 256` (provable via `decide` with `0` extra axioms).
   - Radix-9 bijection theorem: `∀ (n0 n1 : Fin 9), decode2_9(encode2_9 n0 n1) = (n0, n1)` and `encode2_9 < 81 < 256`.
   - Fail-closed load-time validation: reject any byte `>= 243` (ternary) or `>= 81` (nine-level) at GGUF load time (`LowRustIR` guard), preventing silent UB or LUT OOB on malformed weights.

### 2.2 Contraindications & Boundaries
1. **Do NOT replace `NVFP4` on `72 GB` GPUs**: `NemoChonk-Nano-95B` already runs 100% On-VRAM in `48.48 GiB` with `99.3015%` algebraic bit-exactness (`378.2 tok/s` JSON, `12,842 tok/s` 16K prefill).
2. **Do NOT use FP16/BF16 MMA for ternary dequant on consumer `sm_120`**: Always target `dp4a` (`C=1`) or `INT8 m16n8k32` (`B >= 16`) so Tensor Core throughput stays at `1.0×` full rate.
3. **Checkpoint Availability Gate**: As of `2026-12-24`, TernaryNet has published `T-NemoChonk-Flash-422B` (`105.2 GB`, exceeding single `72 GB` VRAM) but has not yet published a `T-NemoChonk-Nano-95B` (`~24 GB`) checkpoint.

---

## 3. Recommended Next Action

Keep `NVFP4` as the default for `NemoChonk-Nano-95B` on `32 GB / 72 GB`. Track TernaryNet releases — if `T-NemoChonk-Nano-95B` (`~24 GB`, fitting 100% resident on `RTX PRO 4500 32 GB`!) or a `16 GB`-targeted ternary MoE checkpoint ships, implement a clean-room `INT8 DP4A` / `m16n8k32` exact-packed ternary+nine-level backend backed by Lean 4 radix-3/radix-9 bijection proofs.
