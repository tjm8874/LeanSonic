# 3-GPU Rival Benchmark Receipt — `LeanSonic` (`305106c`) vs `Basalt v0.8.0` (`bb70ebecd4`)

- **Date**: `2026-12-18`
- **LeanSonic Commit**: `305106c` (includes `#1179`, `#1180`, `#1184`, `#1188` Adaptive Q6 on `sm_120+` `INT8`/`NVFP4`, `#1192` `16 GB` `C=4` `tok_ids`/`h_tok_ids` fix, `#1194` high-occupancy `HC` `down_inj_sm9k` `b<=5` & streaming `up_mix4_sm7k` `b<=8`; `7,377` Lean 4 theorems / `116` modules, `0 sorry`, `0` custom axioms)
- **Rival Engine**: `Basalt v0.8.0` (`bb70ebecd4`, `Qwen4-35B-A3B-NVFP4.basalt`, `--ple-io ram --drafter dflash2`)
- **Model**: `Qwen4-35B-A3B` (`Official NVFP4`, `PresetB-Q6Q8`, `DFlash2` + `MTP 1207`)
- **Protocol**: `N = 5` warm median (`repeat=6`, first warmup dropped for decode/DF2; `repeat=5` for prefill; `gen=256`; `LEANSONIC_Q4_ADAPTIVE_Q6=1` for `0-ULP` prefill / `Solo` / `DF2`, `0` for `--prefill-dense-nvfp4 auto` & `multiseq`). Same-day `Basalt v0.8.0` baseline measured on the exact same GPUs.

## 1. `RTX PRO 5000 72 GB Blackwell` (`sm_120a`, `110` SMs, `96 MiB` L2)

### `NVFP4` KV (`8/8` `auto` wins)

| Workload | `LeanSonic` (`tok/s`) | `Basalt v0.8.0` (`tok/s`) | Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `16K` Prefill (`auto`) | **`29,802.2`** | `27,765.6` | **`+7.3%`** | cold `29,637.0` |
| `16K` Prefill (`0-ULP`) | `27,719.9` | `27,765.6` | `-0.2%` | cold `27,615.2` |
| `64K` Prefill (`auto`) | **`28,130.4`** | `26,559.6` | **`+5.9%`** | cold `28,028.0` |
| `64K` Prefill (`0-ULP`) | `26,095.5` | `26,559.6` | `-1.7%` | cold `26,175.9` |
| `C=1` Solo `conv` | **`309.8`** | `275.8` | **`+12.3%`** | |
| `C=1` Solo `struct` | **`309.0`** | `275.6` | **`+12.1%`** | |
| `C=1` Solo `prose` | **`310.1`** | `275.9` | **`+12.4%`** | |
| `C=1` `DFlash2` `struct` | **`1,139.4`** | `1,052.4` | **`+8.3%`** | `acc 96.1%` (`k=7`: `1,148.7`) |
| `C=1` `DFlash2` `prose` | **`453.6`** | `450.0` | **`+0.8%`** | `acc 55.1%` (`k=7`: `422.4`) |
| `C=1` `DFlash2` `conv` | **`482.3`** | `481.7` | **`+0.1%`** | `acc 62.7%` (`k=7`: `457.6`) |
| `C=16` `pc=0 / pc=6` | `4,865.2 / 4,867.6` | — | — | `pc=6` E2E `4,713.8`, `acc 93.2%` |
| `C=32` `pc=0 / pc=6` | `6,305.2 / 6,281.2` | — | — | `pc=6` E2E `6,141.4`, `acc 93.2%` |

### `INT8` KV (`7/8` `auto` wins)

| Workload | `LeanSonic` (`tok/s`) | `Basalt v0.8.0` (`tok/s`) | Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `16K` Prefill (`auto`) | **`28,547.3`** | `26,600.7` | **`+7.3%`** | cold `28,426.7` |
| `16K` Prefill (`0-ULP`) | `26,496.0` | `26,600.7` | `-0.4%` | cold `26,455.6` |
| `64K` Prefill (`auto`) | **`27,021.1`** | `24,545.3` | **`+10.1%`** | cold `26,919.0` |
| `64K` Prefill (`0-ULP`) | **`25,127.6`** | `24,545.3` | **`+2.4%`** | cold `25,222.0` |
| `C=1` Solo `conv` | **`308.7`** | `272.2` | **`+13.4%`** | |
| `C=1` Solo `struct` | **`308.0`** | `271.9` | **`+13.3%`** | |
| `C=1` Solo `prose` | **`309.4`** | `272.3` | **`+13.6%`** | |
| `C=1` `DFlash2` `struct` | **`1,135.9`** | `1,069.6` | **`+6.2%`** | `acc 95.2%` (`k=7`: `1,142.8`) |
| `C=1` `DFlash2` `prose` | **`492.1`** | `430.9` | **`+14.2%`** | `acc 56.8%` (`k=7`: `482.1`) |
| `C=1` `DFlash2` `conv` | `488.3` | **`511.9`** | `-4.6%` | `acc 62.8%` (`k=7`: `440.5`; `105w` vs `94–101w`) |
| `C=16` `pc=0 / pc=6` | `5,005.4 / 5,012.4` | — | — | `pc=6` E2E `4,848.9`, `acc 96.1%` |
| `C=32` `pc=0 / pc=6` | `6,521.8 / 6,495.3` | — | — | `pc=6` E2E `6,342.3`, `acc 96.1%` |

## 2. `RTX PRO 4500 32 GB Blackwell` (`sm_120a`, `82` SMs, `64 MiB` L2, `INT8` KV, `5/6` wins)

| Workload | `LeanSonic` (`tok/s`) | `Basalt v0.8.0` (`tok/s`) | Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `C=1` Solo `conv` | **`244.7`** | `213.7` | **`+14.5%`** | |
| `C=1` Solo `struct` | **`244.1`** | `213.1` | **`+14.5%`** | |
| `C=1` Solo `prose` | **`244.6`** | `213.2` | **`+14.7%`** | |
| `C=1` `DFlash2` `struct` | **`882.3`** | `827.7` | **`+6.6%`** | `acc 95.2%` |
| `C=1` `DFlash2` `prose` | **`400.3`** | `341.0` | **`+17.4%`** | `acc 57.7%` |
| `C=1` `DFlash2` `conv` | `389.8` | **`396.8`** | `-1.8%` | `acc 62.8%` |

- `#1179 + #1180` `DFlash2` prefill speedup on `0e6bc4d`: `2048` `122.5 → 116.8 ms (+4.9%)`, `4096` `239.7 → 220.0 ms (+9.0%)`, `8176` `479.7 → 425.2 ms (+12.8%, 19,228.5 tok/s)`.

## 3. `GeForce RTX 5070 Ti 16 GB` (`sm_120a`, `70` SMs, `PCIe Gen5 x16`, `Official NVFP4`)

Measured on `79e66c7` (`555 MiB` active desktop VRAM; `26/40 VRAM + 14/40 HostPinned`). `C=4` crash fixed in `#1192` (`47aba64`).

| Workload | `LeanSonic` (`Official NVFP4`) | `Basalt v0.8.0` (`NVFP4` KV) | `Basalt v0.8.0` (`INT8` KV) |
| :--- | ---: | ---: | ---: |
| `16K` Cold Prefill (`auto`) | `10,217.2` (cold `10,205.0`) | `21,575.9` eng / `18,362.8` wall | `20,215.8` eng / `17,359.4` wall |
| `16K` Cold Prefill (`0-ULP`) | `10,183.8` (cold `10,231.8`) | — | — |
| `C=1` Solo (`prose / struct / conv`) | `185.6 / 171.8 / 174.4` | `197.0 / 195.1 / 192.7` | `194.6 / 192.7 / 189.1` |
| `C=1` `DFlash2` `struct` | `236.2` (`100.0%`) | `796.6` (`96.9%`) | `798.4` (`95.7%`) |
| `C=1` `DFlash2` `prose` | `167.0` (`53.6%`) | `314.7` (`53.7%`) | `321.3` (`53.0%`) |
| `C=1` `DFlash2` `conv` | `161.9` (`55.2%`) | `316.8` (`56.8%`) | `307.9` (`65.4%`) |
| `C=4` shared (`#1192` live check) | `93.0` (`97.3%`, `MULTISEQ CHECK PASS`, `0 B` leak) | — | — |

- *Note*: `FLIST 3.0 bpw` (`40/40 VRAM` Zero-Spill) was not re-staged for this session (see `rival_basalt_080_qwen4_20261216.json` for historical `499.4 tok/s` `DF2 struct` / `510.5 tok/s` `C=4`).

## Trailing-Point Root Causes & Follow-Ups
1. **`PRO 5000` `INT8` `df2_conv` (`488.3` vs `511.9`, `-4.6%`) & `PRO 4500` `INT8` `df2_conv` (`389.8` vs `396.8`, `-1.8%`)**: `PRO 5000` per-window time (`5.02 ms/win`) is already faster than `Basalt v0.8.0` (`5.23 ms/win`); the remaining gap is window count (`105w` vs `94–101w`) with `PRO 4500`-calibrated `OnlineSpec` constants.
2. **`RTX 5070 Ti 16 GB` `Official NVFP4` (`#1191`)**: `Basalt v0.8.0` pins `6913/10240 (67.5%)` individual hot experts (`11,667 MiB`) + `ram_experts_mib=9333` / `pool_workers=9` / `pcie_frac=0.55`, whereas `LeanSonic` pins whole layers (`26/40 = 65.0%`). Additionally, `nvfp4_compact_16gb` clamps `max_allowed_b = 5504`, splitting `16,676` tokens into `4` chunks (`164` leftover tokens) instead of `3`.
3. **Completed Self-Improvements in This Sweep**: `#1188` (Adaptive Q6 on `sm_120+` `INT8`/`NVFP4`), `#1192` (`16 GB` `C=4` `tok_ids`/`h_tok_ids` OOB fix), `#1194` (`HC` `down_inj_sm9k` `b<=5` + streaming `up_mix4_sm7k` `b<=8`).
