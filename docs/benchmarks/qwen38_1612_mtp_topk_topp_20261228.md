# Issue `#1612`: Qwen3.8 Sampled MTP `top_k` (`1..=128`) + `top_p` (`0 < p < 1`) Candidate Selection — Ceilings-First & `N=6` ABBA Receipt (`2026-12-28`)

## 1. Test Configuration
- **GPU**: Single `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Model**: `Qwen3.8-Flash-Next Z24` (`Group-32` 4-bit affine, `48/48` layers resident in VRAM, built-in 1-layer QSA+MoE MTP drafter, `compact = OFF`, `C = 1`, `ctx = 8192`, `k_max = 3`, `128` generated tokens)
- **Prompts**: 6 canonical prompts (`conv_512`, `code_512`, `json_512`, `conv_4096`, `code_4096`, `json_4096`), seeds `1560..=1565`, interleaved `A-B-B-A` (`N = 6` pairs) after warmup.
- **Verification**: Bit-exact `0-ULP` output token parity across every arm and every pair (`42/42` pairs exact).

---

## 2. Ceilings-First Candidate Distribution (`T=0.8, p=0.95`, 128 gen)

| `top_k` | Prompt | Total (`ms`) | Dist Build (`ms`) | Dist Share | Calls | Mean Cands | Median Cands | `p90` Cands | Max Cands | Rows `< 4096` |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | `conv_512` | 942.75 | 121.20 | **12.86%** | 231 | 2,772 | 62 | 2,321 | 198,032 | `216/231` (93.5%) |
| 32 | `code_512` | 917.61 | 114.03 | **12.43%** | 228 | 1,777 | 52 | 1,682 | 147,352 | `218/228` (95.6%) |
| 32 | `json_512` | 971.66 | 111.43 | **11.47%** | 236 | 760 | 83 | 1,587 | 20,677 | `225/236` (95.3%) |
| 32 | `conv_4096` | 988.37 | 126.99 | **12.85%** | 233 | 3,354 | 484 | 8,389 | 66,340 | `191/233` (82.0%) |
| 32 | `code_4096` | 1,077.07 | 189.02 | **17.55%** | 238 | 12,554 | 904 | 46,050 | 232,385 | `165/238` (69.3%) |
| 32 | `json_4096` | 1,111.05 | 129.71 | **11.67%** | 249 | 2,539 | 346 | 4,106 | 157,962 | `224/249` (90.0%) |
| 64 | `conv_512` | 938.65 | 118.30 | **12.60%** | 231 | 2,103 | 62 | 2,321 | 113,393 | `216/231` (93.5%) |
| 64 | `code_512` | 894.61 | 121.10 | **13.54%** | 225 | 3,220 | 39 | 1,813 | 218,100 | `213/225` (94.7%) |
| 64 | `json_512` | 1,021.87 | 114.99 | **11.25%** | 241 | 999 | 180 | 2,942 | 18,345 | `227/241` (94.2%) |
| 64 | `conv_4096` | 964.35 | 123.46 | **12.80%** | 231 | 3,019 | 484 | 5,724 | 66,340 | `192/231` (83.1%) |
| 64 | `code_4096` | 1,075.38 | 188.41 | **17.52%** | 238 | 12,554 | 904 | 46,050 | 232,385 | `165/238` (69.3%) |
| 64 | `json_4096` | 1,110.67 | 129.23 | **11.64%** | 249 | 2,539 | 346 | 4,106 | 157,962 | `224/249` (90.0%) |

- **Ceilings-First Gate**: **PASS** (`11.25%–17.55% > 5%`).
- **Key Structural Finding**: `69%–96%` of real logit rows have `< 4,096` post-prefilter candidates (median `39–904`), while `4%–31%` tail rows spike up to `232,385`.

---

## 3. Direct Arm A vs B1 vs B2 vs C Head-to-Head (`N=6` Interleaved ABBA, `T=0.8, p=0.95`)

- **Arm A**: Pre-patch `Auto` (full `sort_unstable_by` whenever `p < 1.0`).
- **Arm B1**: `#1564` `select_nth_unstable_by(k) + sort(prefix k)` extended to `p < 1.0` with `n >= 4096`.
- **Arm B2**: `#1564` `select_nth_unstable_by(k) + sort(prefix k)` extended to `p < 1.0` with `n > k` (no `4096` floor).
- **Arm C**: Streaming bounded-`2k` selection during the `248,320`-element logit scan.

| Condition | Arm A Total (`ms`) | Arm B1 Total (`ms`) | Arm B2 Total (`ms`) | Arm C Total (`ms`) | Arm A Dist (`ms`) | Arm B1 Dist (`ms`) | Arm B2 Dist (`ms`) | Arm C Dist (`ms`) | Arm C vs B2 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| `k=32, p=0.95` | 905.72 | 832.21 (`-8.12%`, `6/6`) | **830.62 (`-8.29%`, `6/6`)** | 830.27 (`-8.33%`, `6/6`) | 119.25 | 48.61 (`-59.24%`) | **47.84 (`-59.89%`)** | 48.81 (`-59.07%`) | Dist **`+2.03%` slower**, Total `-0.04%` (`3/6`) |
| `k=64, p=0.95` | 917.46 | 842.67 (`-8.15%`, `6/6`) | **841.10 (`-8.32%`, `6/6`)** | 844.69 (`-7.93%`, `6/6`) | 131.56 | 54.10 (`-58.88%`) | **53.12 (`-59.63%`)** | 54.39 (`-58.66%`) | Dist **`+2.39%` slower**, Total `+0.43%` (`2/6`) |

### Keep-or-Revert Decision (Per `#1612` Acceptance Rule)
- **Arm C (streaming bounded-`2k`)**: **REJECTED** — fails the required `>= 10%` dist-build and `>= 2%` E2E gain over best Arm B (`+2.03%..+2.39%` slower dist build than Arm B2 because `69%–96%` of real rows are sparse, making per-element threshold comparison in the inner scan net-negative).
- **Arm B2 (`1 <= top_k <= 128 && top_k < n`, all `0 < top_p <= 1.0`)**: **KEPT (default ON)** — clears `>= 5%` E2E (`-8.29%` / `-8.32%`, `6/6` wins on both main conditions) and accelerates the `k < n < 4096` majority of real rows as well as `p = 1.0`.

---

## 4. Full Main + Control Suite (`N=6` ABBA, Arm A vs Adopted Arm B2)

| Condition | Arm A Total (`ms`) | Arm B2 Total (`ms`) | Delta (Wins) | Arm A Dist (`ms`) | Arm B2 Dist (`ms`) | Dist Delta | `p95 ITL` A → B2 | Parity |
|:---|---:|---:|:---|---:|---:|---:|:---|:---|
| `MAIN k=32, p=0.95` | 905.57 | **834.59** | **`-7.84%` (`6/6`)** | 120.63 | **52.26** | **`-56.67%`** | `15.00 → 14.36 ms` (`-4.22%`) | `0-ULP` (`6/6`) |
| `MAIN k=64, p=0.95` | 918.70 | **842.58** | **`-8.28%` (`6/6`)** | 133.34 | **52.73** | **`-60.45%`** | `15.42 → 14.53 ms` (`-5.77%`) | `0-ULP` (`6/6`) |
| `CTRL k=32, p=0.90` | 1,017.18 | **922.42** | **`-9.32%` (`6/6`)** | 130.63 | **52.26** | **`-60.00%`** | `15.18 → 14.52 ms` (`-4.36%`) | `0-ULP` (`6/6`) |
| `CTRL k=1, p=0.95` | 915.46 | **846.89** | **`-7.49%` (`6/6`)** | 119.59 | **48.92** | **`-59.09%`** | `15.03 → 14.40 ms` (`-4.19%`) | `0-ULP` (`6/6`) |
| `CTRL k=128, p=0.95` | 908.38 | **845.72** | **`-6.90%` (`6/6`)** | 121.38 | **49.67** | **`-59.08%`** | `15.07 → 14.40 ms` (`-4.46%`) | `0-ULP` (`6/6`) |
| `CTRL k=0, p=0.95` | 967.03 | 969.36 | `+0.24%` (`2/6`, within `±2%`) | 160.23 | 160.34 | `+0.07%` | `15.57 → 15.58 ms` (`+0.05%`) | `0-ULP` (`6/6`) |
| `CTRL k=32, p=1.00` | 1,012.21 | **847.23** | **`-16.30%` (`6/6`)** | 192.27 | **48.26** | **`-74.90%`** | `15.24 → 14.23 ms` (`-6.58%`) | `0-ULP` (`6/6`) |

## 5. Memory & Stability
- **Additional Resident VRAM**: `+0 B`
- **Additional CUDA Graphs**: `0`
- **1,000-Iteration Host RSS Stability**: `start = 62,492,464 KiB`, `end = 62,492,464 KiB`, **`delta = 0 KiB`**.
