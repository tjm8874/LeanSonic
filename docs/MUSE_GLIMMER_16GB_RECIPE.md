# Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 + BasinKV: 16 GB GPU Recipe

[English](./MUSE_GLIMMER_16GB_RECIPE.md) | **[日本語版](./MUSE_GLIMMER_16GB_RECIPE.ja.md)** | **[Model Preparation Guide](./MODEL_PREPARATION.md)**

Run the full **30B (`52`-layer) `Muse-Glimmer-1.5-30B-NVFP4`** model **together with its `5`-layer `DFlash-2` speculative drafter** and **host-RAM `BasinKV` long-context cache (`16K–64K+`)** on a single **16 GB Blackwell GPU** (`RTX 5070 Ti 16 GB`, `RTX 5080 16 GB`, `RTX 5060 Ti 16 GB`) at **`100% 0-ULP` numerical parity** with full-resident `32 GB` / `72 GB` execution — and with **zero runtime overhead on `>= 24 GB` GPUs**.

---

## 1. How It Fits in 16 GB VRAM (Zero Extra Quantization)

All 52 layers remain untouched native ModelOpt `NVFP4` (governed by Lean 4 SSOT [`spec/LeanSonic/Proofs/MuseGlimmer16GbRecipe.lean`](../spec/LeanSonic/Proofs/MuseGlimmer16GbRecipe.lean), Issue `#1293`):

| Component | Default (`>= 24 GB` GPU) | 16 GB GPU Recipe (Auto) | VRAM Saved | Speed Impact |
| :--- | ---: | ---: | ---: | :--- |
| **`embed_tokens`** (`202,048 × 6,656` NVFP4) | `721.4 MiB` VRAM | **Host-Mapped Pinned DDR** (`0 B` VRAM) | **`-721 MiB`** | `~0%` (1–16 rows/step) |
| **`DFlash-2` codebooks** (`pred` + `succ`, BF16) | `197.3 MiB` VRAM | **Host-Mapped Pinned DDR** (`0 B` VRAM) | **`-197 MiB`** | `~0%` (`15 × 256` lookup) |
| **`DFlash-2` unified `128×4` swiz + skip `k/v` swiz** | `1,783.6 MiB` total | **`1,597 MiB` (`1.56 GiB`)** VRAM | **`-128 MiB`** | `0%` (`0-ULP`) |
| **52 Target Layers (`259.59 MiB/layer` unified)** | `52/52` VRAM (`13.18 GiB`) | **`41/52` VRAM + `11` Offloaded + `2` Double-Buffer Slots** (`11.69 GiB` incl. `lm_head`) | **`-2.98 GiB`** | Amortized `3.4–9.4×` by `DFlash-2` |
| **Global KV Cache (`13` NoPE layers, `16K–64K+`)** | Full GPU KV (`208–1,664 MiB`) | **Auto `BasinKV` (`W=2048` GPU `26 MiB` + Host RAM)** + GPU-first / Host-Mapped prefill staging | **Up to `-1.64 GiB`** | `O(1)` GPU KV; `3,165 tok/s` `16K` prefill |
| **Peak VRAM (`nvidia-smi`, incl. CUDA ctx + desktop)** | `~18.5–21.7 GiB` | **`14,910 MiB` (`14.56 GiB`)** *(fits inside `15,384 MiB` free!)* | — | **Zero OOM** |

### Why Co-Resident `DFlash-2` Matters on 16 GB

On a 16 GB GPU, offloaded layers stream over PCIe (`~24 GB/s` effective H2D) once per target forward pass via a dedicated `h2d_stream` + `CUevent` double-buffered staging pool (`slot 0` / `slot 1`, formally proven disjoint in `mg_offload_double_buf_adjacent_disjoint_1293`):
- **Without `DFlash-2` (`Solo`, `B = 1`)**: every single generated token pays the PCIe transfer (`8.3 tok/s`).
- **With co-resident `5L DFlash-2` (`--spec auto`, `B = 16`)**: **one** PCIe pass verifies up to `16` tokens at once (`3.4–9.9 tok/cycle`), turning `8.3 tok/s` into **`28.2 tok/s` (prose)**, **`35.9–43.2 tok/s` (code)**, and **`64.0–77.8 tok/s` (structured JSON)**!

---

## 2. Quick-Start Recipes (Copy & Paste)

### Prerequisites

1. Download both the target checkpoint and the sibling `DFlash-2` assistant:
   ```bash
   hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
     --local-dir ./weights/muse-glimmer-1.5-30b-nvfp4
   hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
     --local-dir ./weights/muse-glimmer-1.5-30b-nvfp4-assistant
   ```
2. Build LeanSonic (`Rust >= 1.89`, zero external crates):
   ```bash
   cargo build --release --bin leansonic
   ```
   *(If `libnvrtc.so.13` / `libcublasLt.so.13` live inside a Python virtualenv instead of `/usr/local/cuda`, export `LD_LIBRARY_PATH=$VENV/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH`.)*

### Recipe A — Zero-Config Auto Mode (`<= 32K` Context, Safe Desktop Default)

On any GPU with `< 20 GiB` total VRAM, LeanSonic **automatically** activates the 16 GB recipe (`Host-Mapped` embeddings & codebooks, dynamic `resident_layers` from `cuMemGetInfo_v2`, `chunk_cap = 512`, and `BasinKV W=2048` for `--ctx > 4096`):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
./target/release/leansonic run \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 \
  --ctx 16384 --spec auto -n 256 \
  -p "Write a concise Python function implementing binary search with edge-case handling."
```

### Recipe B — Max Decode Speed on Headless / Dedicated 16 GB (`43/52` Resident, `+20%` Faster)

If your 16 GB GPU has `>= 15.5 GiB` free VRAM (headless or minimal desktop overhead) and you target short-to-medium contexts (`<= 16K`), pin `43` resident layers (`9` offloaded):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
LEANSONIC_MG_RESIDENT_LAYERS=43 \
./target/release/leansonic run \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 \
  --ctx 16384 --spec auto -n 256 \
  -p "Generate a valid JSON array of 10 synthetic cloud GPU server inventory records."
```

### Recipe C — Fast `64K` Long-Context (`BasinKV` GPU-Staged Prefill at `2,273 tok/s`)

For `64K` prompts (`0.81 GiB` temporary `BasinKV` prefill staging, automatically freed right after compaction), setting `LEANSONIC_MG_RESIDENT_LAYERS=37` keeps the `64K` prefill staging entirely in GPU VRAM (`14,688 MiB` peak) instead of spilling FlashAttention reads to Host-Mapped PCIe:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
LEANSONIC_MG_RESIDENT_LAYERS=37 \
./target/release/leansonic bench \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 \
  --tokens synth:65536 --spec auto --gen 128 --repeat 1
```

### Recipe D — OpenAI-Compatible Server (`leansonic serve`)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
LEANSONIC_CTX=32768 LEANSONIC_SEQS=1 LEANSONIC_MG_BASIN_KV=1 \
./target/release/leansonic serve \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 \
  --spec auto --host 127.0.0.1 --port 8080
```

---

## 3. Environment Variables Reference

| Variable | Default on 16 GB | Default on `>= 24 GB` | Purpose |
| :--- | :--- | :--- | :--- |
| `LEANSONIC_MG_16GB_RECIPE` | `1` *(auto `< 20 GiB`)* | `0` | Force-enable (`1`) or disable (`0`) the 16 GB recipe (also used for `0-ULP` A/B parity testing on 32 GB GPUs) |
| `LEANSONIC_MG_RESIDENT_LAYERS` | Auto (`~41`) | `52` | Explicit resident layer count (`0..=52`); remaining `52 - R` layers stream asynchronously via 2 GPU staging slots (`259.6 MiB/layer`) |
| `LEANSONIC_MG_HOST_MAPPED` | `1` *(auto)* | `0` | Place `embed_tokens` (`-721 MiB`) and `DFlash-2` codebooks (`-197 MiB`) in zero-copy Host-Mapped pinned DDR |
| `LEANSONIC_MG_BASIN_KV` | `1` *(auto when `ctx > 4096`)* | `0` *(opt-in)* | Enable `BasinKV` host-RAM offload for the 13 Global NoPE layers (`W=2048` default via `LEANSONIC_MG_BASIN_W`) |

---

## 4. Measured Performance on Physical `RTX 5070 Ti 16 GB`

**Test Hardware (`2026-12-20`)**:
- **GPU**: `NVIDIA GeForce RTX 5070 Ti` (`16,303 MiB` total VRAM, `15,384 MiB` free before launch, `70 SMs`, Blackwell `sm_120a`)
- **Host**: Intel Core i5-14400 (`16` threads), `125 GiB` DDR RAM, PCIe x16 (`~24 GB/s` effective H2D), Linux `x86_64`, CUDA `13.0` (`libnvrtc.so.13` / `libcublasLt.so.13`)
- **Model**: `Muse-Glimmer-1.5-30B-NVFP4` + `5L DFlash-2` assistant (`--spec auto`, greedy, cold-start model load `8.6s`)

### 4.1 Short Context (`gen = 256`, `N = 3` Medians, Auto `BasinKV W=2048`, `chunk_cap = 512`)

| Workload | Mode / Resident | Peak VRAM (`nvidia-smi`) | Prefill TTFT | Decode Throughput | Speedup vs Solo |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Technical Prose** (`133 tok`) | Solo (`--spec 0`, `41/52`) | `13,136 MiB` (`12.83 GiB`) | `122.0 ms` | **`8.3 tok/s`** (`8.3 / 8.3 / 8.3`) | `1.00×` |
| **Technical Prose** (`133 tok`) | **DFlash-2 Auto (`41/52`)** | **`14,910 MiB`** (`14.56 GiB`) | `121.9 ms` | **`28.2 tok/s`** (`28.2 / 28.2 / 28.3`) | **`3.40×`** |
| **Python Code** (`125 tok`) | **DFlash-2 Auto (`41/52`)** | **`14,910 MiB`** (`14.56 GiB`) | `121.5 ms` | **`35.9 tok/s`** (`35.9 / 35.9 / 35.9`) | **`4.33×`** |
| **Python Code** (`125 tok`) | **DFlash-2 Tuned (`42/52`)** | **`15,172 MiB`** (`14.82 GiB`) | `111.7 ms` | **`39.0 tok/s`** | **`4.70×`** |
| **Python Code** (`125 tok`) | **DFlash-2 Max (`43/52`)** | **`15,436 MiB`** (`15.07 GiB`) | **`100.3 ms`** | **`43.2 tok/s`** (`+20.3%` vs `41/52`) | **`5.20×`** |
| **Structured JSON** (`151 tok`) | **DFlash-2 Auto (`41/52`)** | **`14,910 MiB`** (`14.56 GiB`) | `123.0 ms` | **`64.0 tok/s`** (`64.0 / 64.4 / 64.0`) | **`7.71×`** |
| **Structured JSON** (`151 tok`) | **DFlash-2 Max (`43/52`)** | **`15,436 MiB`** (`15.07 GiB`) | **`104.0 ms`** | **`77.8 tok/s`** (`+21.6%` vs `41/52`) | **`9.37×`** |

### 4.2 Long-Context `BasinKV` (`14K – 64K`, `5L DFlash-2`, `W = 2048` Working Set)

| Context / Test | Config | `BasinKV` Host RAM | `BasinKV` GPU Slot | Peak VRAM (`nvidia-smi`) | Prefill Speed | Decode Speed | Quality / Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`14K` Needle** (`14,080 tok`) | Auto (`41/52`, GPU stage `0.17 GiB`) | `93.0 MiB` | `26.0 MiB` | **`15,118 MiB`** (`14.76 GiB`) | **`3,177 tok/s`** (`4.43 s`) | **`30.0 tok/s`** | **PASS** (`COBALT-FALCON-4918`, compact `113 ms`) |
| **`16K` Synth** (`16,384 tok`, `N=3`) | Auto (`41/52`, GPU stage `0.20 GiB`) | `108.2 MiB` | `26.0 MiB` | **`15,118 MiB`** (`14.76 GiB`) | **`3,165.0 tok/s`** (`5.18 s`) | **`64.9 tok/s`** (`7.94 tok/cyc`) | `3,164.2 / 3,165.0 / 3,166.1 tok/s` |
| **`32K` Synth** (`32,768 tok`) | Auto (`41/52`, GPU stage `0.41 GiB`) | `216.4 MiB` | `26.0 MiB` | **`15,326 MiB`** (`14.97 GiB`) | **`2,989.4 tok/s`** (`10.96 s`) | **`74.6 tok/s`** (`9.07 tok/cyc`) | Compact `282 ms`; bit-exact `== 39/52` (`128/128`) |
| **`32K` Synth** (`32,768 tok`) | Tuned (`39/52`, GPU stage `0.41 GiB`) | `216.4 MiB` | `26.0 MiB` | **`14,798 MiB`** (`14.45 GiB`) | **`2,681.9 tok/s`** (`12.22 s`) | **`62.9 tok/s`** (`9.07 tok/cyc`) | Extra `~530 MiB` desktop VRAM headroom |
| **`64K` Synth** (`65,536 tok`) | Tuned (`37/52`, GPU stage `0.81 GiB`) | `432.9 MiB` | `26.0 MiB` | **`14,688 MiB`** (`14.34 GiB`) | **`2,273.1 tok/s`** (`28.83 s`) | `11.4 tok/s` *(synth `1.90 tok/cyc`)* | Compact `540 ms`; `> 1.6 GiB` headroom inside 16 GB |

> **Automatic Host-Mapped `BasinKV` OOM Fallback**: Whenever `stage_bytes + 192 MiB > free_vram` (for example `64K` with default `41/52` or `128K` prompts), LeanSonic automatically allocates `BasinKV` prefill staging in Host-Mapped pinned DDR (`0 B` GPU VRAM spike) and releases staging immediately after compaction so decode VRAM returns to `~14.5 GiB`.

### 4.3 Direct Spill vs. No-Spill Comparison: `RTX PRO 4500 32 GB` vs. `RTX 5070 Ti 16 GB`

To separate **GPU compute/bandwidth differences** (`RTX PRO 4500 32 GB` has `82 SMs` vs. `RTX 5070 Ti`'s `70 SMs` — slightly faster silicon, plus `32 GB` VRAM so all 52 layers + `DFlash-2` fit with zero spill) from the **pure cost of VRAM spilling**, the tables below compare all three configurations on the **exact same prompts and binary**, including a same-GPU simulated-spill control (`41/52` on `RTX PRO 4500`):

#### Short Context (`gen = 256`, `N = 3` Medians)

| Workload | RTX PRO 4500 32 GB<br>**No Spill (`52/52`)** | RTX PRO 4500 32 GB<br>**Same-GPU Spill Control (`41/52`)** | RTX 5070 Ti 16 GB<br>**Auto Spill (`41/52`)** | RTX 5070 Ti 16 GB<br>**Max Tuned (`43/52`)** | Pure Spill Impact<br>*(Same GPU `52→41`)* |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Technical Prose Solo** (`133 tok`) | **`46.7 tok/s`** (`29.0 ms`) | — | **`8.3 tok/s`** (`122.0 ms`) | — | `5.6×` slower (`17.8%`) |
| **Technical Prose DFlash-2** (`133 tok`) | **`141.8 tok/s`** (`29.6 ms`) | **`33.6 tok/s`** (`111.1 ms`) | **`28.2 tok/s`** (`121.9 ms`) | — | **`4.22×` slower (`23.7%` kept)** |
| **Python Code DFlash-2** (`125 tok`) | **`201.3 tok/s`** (`24.1 ms`) | **`47.7 tok/s`** (`106.0 ms`) | **`35.9 tok/s`** (`121.5 ms`) | **`43.2 tok/s`** (`100.3 ms`) | **`4.22×` slower (`23.7%` kept)** |
| **Structured JSON DFlash-2** (`151 tok`) | **`304.8 tok/s`** (`30.1 ms`) | **`72.3 tok/s`** (`111.5 ms`) | **`64.0 tok/s`** (`123.0 ms`) | **`77.8 tok/s`** (`104.0 ms`) | **`4.22×` slower (`23.7%` kept)** |

#### Long-Context `BasinKV` (`14K – 64K`, `5L DFlash-2`, `W = 2048`)

| Context | RTX PRO 4500 32 GB<br>**No Spill (`52/52`, `chunk=1024`)** | RTX PRO 4500 32 GB<br>**Same-GPU Spill Control (`41/52`, `chunk=512`)** | RTX 5070 Ti 16 GB<br>**Real 16 GB Spill (`41/52` / `64K` `37/52`)** | Prefill Retention<br>*(vs. No Spill)* |
| :--- | ---: | ---: | ---: | :--- |
| **`14K` Needle** (`14,080 tok`) | **`7,123 tok/s`** (`1.98s`) / Dec **`128.7`** | — | **`3,177 tok/s`** (`4.43s`) / Dec **`30.0`** | **`44.6%` kept** (`2.24×`) / Dec `4.29×` |
| **`16K` Synth** (`N=3`, `BasinKV`) | **`6,972.1 tok/s`** (`2.35s`) / Dec **`309.4`** *(`Full KV`: `7,335` / `324.4`)* | **`3,544.3 tok/s`** (`4.62s`) / Dec **`73.9`** | **`3,165.0 tok/s`** (`5.18s`) / Dec **`64.9`** | Same GPU **`50.8%`** (`1.97×`) / 5070 Ti **`45.4%`** |
| **`32K` Synth** (`BasinKV`) | **`6,337.5 tok/s`** (`5.17s`) / Dec **`328.8`** | — | **`2,989.4 tok/s`** (`10.96s`) / Dec **`74.6`** | **`47.2%` kept** (`2.12×`) / Dec `4.41×` |
| **`64K` Synth** (`BasinKV`) | **`5,330.5 tok/s`** (`12.29s`) / Dec **`54.1`** | — | **`2,273.1 tok/s`** (`28.83s`) / Dec **`11.4`** | **`42.6%` kept** (`2.35×`) / Dec `4.75×` |

#### Key Takeaways: What Actually Changes With vs. Without Spill
1. **Decode drops uniformly by `~4.2×` (`23.7%` kept on the same GPU) — and co-resident `DFlash-2` offsets it**: Streaming `11` offloaded layers (`2.86 GiB`) per verify cycle extends cycle time from `~25 ms` to `~110 ms`. Because co-resident `DFlash-2` delivers **`3.4–9.4×`** acceleration over Solo, a 16 GB `RTX 5070 Ti` running `Muse-Glimmer + DFlash-2` (`35.9–43.2 tok/s` code, `64.0–77.8 tok/s` JSON) matches or beats **no-spill `Solo` on a 32 GB `RTX PRO 4500` (`46.7 tok/s`)**.
2. **Long-context Prefill keeps nearly half (`43–51%`) of no-spill throughput**: Each `512`-token prefill chunk amortizes the PCIe layer stream across 512 tokens, sustaining **`3,165 tok/s` at `16K` (`5.2 s`)**, **`2,989 tok/s` at `32K` (`11.0 s`)**, and **`2,273 tok/s` at `64K` (`28.8 s`)** on 16 GB.
3. **Short-prompt TTFT adds `+80–90 ms`**: `24–30 ms` → `100–123 ms` (one pass of `11` offloaded layers over PCIe), still feeling instantaneous (`~0.1 s`) in interactive chat.
4. **`BasinKV` itself costs only `~5%`**: On no-spill `RTX PRO 4500`, `16K` `Full KV` (`7,335` / `324.4 tok/s`) vs. `BasinKV` (`6,972` / `309.4 tok/s`) differs by just **`-4.9%` / `-4.6%`** — confirming that the 16 GB speed difference comes almost entirely from the 11-layer PCIe weight spill, not from host-RAM `BasinKV`.

---

## 5. Verification Receipts (Gates 1–3)

- **Gate 1 (Lean 4 Formal SSOT)**: [`spec/LeanSonic/Proofs/MuseGlimmer16GbRecipe.lean`](../spec/LeanSonic/Proofs/MuseGlimmer16GbRecipe.lean) — exact per-layer byte proof (`mg_16gb_layer_bytes_exact_1293`), RTX 5070 Ti budget proof (`mg_16gb_rtx5070ti_budget_fits_1293`), adjacent double-buffer slot disjointness (`mg_offload_double_buf_adjacent_disjoint_1293`), and `LowRustIR` tier planner (`mg_16gb_auto_resident_layers_1293_ir`, `mg_offload_stage_slot_1293_ir`, `mg_use_host_mapped_16gb_1293_ir`). Full build: **`8,236` theorems across `130` modules (`0 sorry`, `0` custom axioms, `0` faithfulness violations)**.
- **Gate 3 (`0-ULP` Differential Parity on `RTX PRO 4500 32 GB`)**:
  - `52/52` Resident vs `41/52` Offloaded + Host-Mapped (`DFlash-2`, `128` tokens): **`EXACT_0ULP_MATCH`** (`cycles=33, acc_drafts=95`)
  - `52/52` Resident vs `41/52` Offloaded + Host-Mapped (`Solo`, `64` tokens): **`EXACT_0ULP_MATCH`**
  - `16K BasinKV`: `52/52` GPU-staged vs `41/52` Offloaded + Host-Mapped staging: **`EXACT_0ULP_MATCH`**
  - `32K BasinKV` on physical `RTX 5070 Ti 16 GB`: `41/52` vs `39/52`: **`128/128` token-for-token identical**
- **Memory & Synchronization Safety (`compute-sanitizer` on Blackwell, `41/52` Offloaded + Host-Mapped + `DFlash-2`)**:
  - `compute-sanitizer --tool memcheck`: **`0 errors`**
  - `compute-sanitizer --tool synccheck`: **`0 errors`**
