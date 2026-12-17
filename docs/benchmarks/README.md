# docs/benchmarks — Headline Reproducibility Index & `bench-matrix`

## README Headline Numbers → Receipt → Repro Command (`#574`)

| README Headline Metric | Receipt (MD + JSON) | 1-Command Reproduction |
| :--- | :--- | :--- |
| **`Qwen4-35B-A3B NVFP4` Solo (`275.7 tok/s`), `16K` Prefill (`23,768 tok/s`), `C=32` `DFlash2` (`3,786 tok/s` `gen 256`)** | [`rival_basalt_v071_qwen4_20261207_v2160.md`](./rival_basalt_v071_qwen4_20261207_v2160.md) / [`.json`](./rival_basalt_v071_qwen4_20261207_v2160.json) | `./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4` (bundled prompt [`fixtures/repro_headline_solo.txt`](./fixtures/repro_headline_solo.txt)) |
| **`Qwen4` Upstream `MTP 1207` (`+7.56%` 5-domain mean, `N=5` ABBA)** | [`qwen4_mtp_1207_abba_20261207.md`](./qwen4_mtp_1207_abba_20261207.md) / [`.json`](./qwen4_mtp_1207_abba_20261207.json) | `./target/release/leansonic --kv nvfp4 bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --tokens chat:@docs/benchmarks/fixtures/repro_headline_solo.txt --spec 3 --gen 256 --repeat 5` |
| **Real `RTX 5070 Ti 16 GB` Ceiling (`60.3 tok/s` `16K`, `56.7` `64K`, `219.5` `C=8`, `--engram-ssd`)** | [`qwen4_16gb_ceiling_562_563_20261207.md`](./qwen4_16gb_ceiling_562_563_20261207.md) / [`.json`](./qwen4_16gb_ceiling_562_563_20261207.json) | `./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4 --engram-ssd` |
| **27-Release Surprise Audit & StateTier 3-Arm Audit (`#566`, `#570`)** | [`surprise_audit_566_20261207.md`](./surprise_audit_566_20261207.md) · [`statetier_nvfp4_kv_audit_570_20261207.md`](./statetier_nvfp4_kv_audit_570_20261207.md) | `./target/release/leansonic --kv nvfp4 statetier-bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --prefix-len 16384 --gen 32 --abba 3` |
| **Representative 2-Config `cuda_next.py` v0.3.0 Audit (`#576`, `v2.20.0`: `RTX 5070 Ti` FLIST `3.0 bpw` `162.6`/`169.0 tok/s` Zero-Spill `7.4×`, `PRO 4500` `229.0 tok/s`)** | [`cuda_next_576_20261207.md`](./cuda_next_576_20261207.md) / [`.json`](./cuda_next_576_20261207.json) | `./target/release/leansonic --kv nvfp4 bench --weights ./weights/Qwen4-35B-A3B-FLIST-3bpw --tokens chat:@docs/benchmarks/fixtures/repro_headline_solo.txt --gen 128 --repeat 3` |
| **`RTX PRO 5000 72 GB` `cuda_next.py` v0.5.0 2-Track Loop (`#578`, `v2.21.0`: `16K`/`64K` `--kv nvfp4` Prefill `22,974`/`21,460 tok/s` `2.77×`/`2.73×`, `C=32` `DFlash2` `4,002 tok/s` `+6.97%`, `C=8` `2,722 tok/s` `+4.69%`, `0-ULP`)** | [`cuda_next_578_20261208.md`](./cuda_next_578_20261208.md) / [`.json`](./cuda_next_578_20261208.json) | `./target/release/leansonic --kv nvfp4 multiseq --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 --seqs 32 --round 32 --gen 256 --spec 7 --dflash2 --no-check` |
| **Latest Head-to-Head Showdown (`#644`, `2026-12-09`): `LeanSonic v2.21.0+ (1e6d90b)` vs `Basalt v0.7.2+ (14e0a6c21)` (`16K` `25,892` opt-in vs `27,106`, `C=1 Solo` `276.3` `+5.5%` WIN, `DF2 struct` `1,015.7` vs `1,038.6`, `C=32` `3,940.3` vs `4,553.8`/`5,639.9`, Host RAM `13.46 GiB` `-8.3%` WIN) + `Basalt#1980` `C=16/32` Re-Bench** | [`rival_basalt_qwen4_20261209.md`](./rival_basalt_qwen4_20261209.md) / [`.json`](./rival_basalt_qwen4_20261209.json) / [`basalt_1980_rebench_14e0a6c21_20261209.md`](./basalt_1980_rebench_14e0a6c21_20261209.md) | `./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4` |
| **Previous Head-to-Head Showdown (`#583`, refreshed `692983e` post-`#605`–`#611`): `LeanSonic` vs `Basalt v0.7.1+ (edd6adeff8)`** | [`rival_basalt_qwen4_20261208_v2210.md`](./rival_basalt_qwen4_20261208_v2210.md) / [`.json`](./rival_basalt_qwen4_20261208_v2210.json) | `./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4` |
| **Post-`v2.21.0` Weakness-Closing Receipts (`#605` MoE `BK=128`, `#607` FP8 Stream-K `BK=128`, `#609` L2-CG MoE + DF2 Prefetch, `#611` `--ple-quant iq4_nl` `13.46 GiB`)** | [`prefill_605_20261208.md`](./prefill_605_20261208.md) · [`prefill_607_20261208.md`](./prefill_607_20261208.md) · [`dflash2_609_20261208.md`](./dflash2_609_20261208.md) · [`ple_quant_4bit_20261208.md`](./ple_quant_4bit_20261208.md) | `./target/release/leansonic --ple-quant iq4_nl bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --kv int8 --spec auto --tokens @struct.ids --gen 256` |
| **Community Benchmark Feedback (`#641`, `v2.21.0`, Google Colab G4 `NVIDIA RTX PRO 6000 Blackwell Server Edition` `96 GB` `600 W`: `Qwen4` `16K` `37,023 tok/s`, `64K` `34,778 tok/s`, `Inkling-2-Mini` `0-ULP` PASS)** | [`colab_g4_pro6000_v2210_20261209.md`](./colab_g4_pro6000_v2210_20261209.md) | Community Rival Match (`#544` / `#641`) |
| **Community Benchmark Feedback (`#784`, `v2.24.0`, Google Colab G4 `NVIDIA RTX PRO 6000 Blackwell Server Edition` `96 GB` `600 W`: `Qwen4` `16K` `41,731 tok/s` / `64K` `40,636 tok/s`, `DFlash 2` `struct` `894.8 tok/s`, `C=32` `3,576.1 tok/s`, `Inkling-2-Mini` `0-ULP` PASS)** | [`colab_g4_pro6000_v2240_20261212.md`](./colab_g4_pro6000_v2240_20261212.md) | Community Rival Match (`#544` / `#784`) |
| **Community Benchmark Feedback (`#848`, `v2.25.0`, Google Colab G4 `NVIDIA RTX PRO 6000 Blackwell Server Edition` `96 GB` `600 W`: `Qwen4` `16K` `41,498 tok/s` / `64K` `40,947 tok/s`, Solo `301.9 tok/s`, `DFlash 2` `struct` `1,028.8 tok/s`, `C=32` `4,005.3 tok/s`, `Inkling-2-Mini` `Token SHA-256` PASS)** | [`colab_g4_pro6000_v2250_20261213.md`](./colab_g4_pro6000_v2250_20261213.md) | Community Rival Match (`#544` / `#848`) |
| **`v2.22.0` Rival Benchmark & `nsys` / `cuda_next.py` Bottleneck Analysis (`2026-12-10`, `#693`–`#694`: `C=32 NVFP4` `4,991.1 tok/s` / `INT8` `4,825.7 tok/s`, `C=16 4K Sparse NVFP4 +8.39%`, `C=1 64K +3.09%`, `2,506` Lean 4 theorems)** | [`rival_basalt_qwen4_20261210_v2220.md`](./rival_basalt_qwen4_20261210_v2220.md) | `./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4` |
| **HiDraft (`#696`, `arXiv:2612.14420`) Objective `N=5` ABBA Long-Context Audit (`2026-12-10`: `64K` Recall **`+59.2%`** `229.5 → 365.3`, `128K` Recall **`+76.3%`** `177.5 → 312.9`, `100% 0-ULP`, superseded & removed in `#704`)** | [`hidraft_696_20261210.md`](./hidraft_696_20261210.md) / [`.json`](./hidraft_696_20261210.json) | Historical receipt (superseded by `#704`) |
| **Adaptive `SuffixDrafter` × `DFlash 2` (`#704`, `2026-12-10`: `16K` Recall **`+50.7%`** `485.9 → 732.2`, `64K` Recall **`+39.0%`** `229.5 → 319.0`, `128K` Recall **`+41.3%`** `177.5 → 250.8`, `64K` Non-Recall **`+12.3%`** `494.4 → 555.0`, `100% 0-ULP`, `HiDraft` cleanly removed)** | [`adaptive_suffix_704_20261210.md`](./adaptive_suffix_704_20261210.md) / [`.json`](./adaptive_suffix_704_20261210.json) | `./target/release/leansonic --kv nvfp4 bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --tokens chat:@prompt.txt --spec auto --gen 256` |
| **Real `RTX 5070 Ti 16 GB` `Official NVFP4` Acceleration (`#703`, `2026-12-10`: `Q8 lm_head` + Per-Layer `Bevy` + `DFlash 2`: Solo `59.7 → 158.6–163.6 tok/s` **`2.61×–2.75×`**, `DFlash 2` `struct` `87.7 → 184.9 tok/s` **`2.11×`**, `conv`/`prose` **`3.05×–3.74×`**, `5/5` ABBA, `100% 0-ULP`, `memcheck 0 errors`)** | [`rtx5070ti_16gb_int8_dflash2_20261210.md`](./rtx5070ti_16gb_int8_dflash2_20261210.md) / [`.json`](./rtx5070ti_16gb_int8_dflash2_20261210.json) | `./target/release/leansonic --kv int8 bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 --tokens @struct.ids --spec auto --gen 128` |
| **RTX PRO 5000 Cold Prefill `30K+ tok/s` & Default `0-ULP` Basalt `v0.7.3` Reversal (`#757`, `2026-12-11`: `16K` Default `NVFP4` **`27,812.7`** [cold `27,946.6`, `+7.12%`], `16K` `auto` **`29,899.0`** [cold `30,242.1`, `+7.94%`], `64K` `auto` **`28,148.1`** [cold `28,416.9`, `+7.61%`], `20/20` ABBA wins, `100% 0-ULP`, `memcheck 0 errors`)** | [`prefill_30k_757_20261211.md`](./prefill_30k_757_20261211.md) / [`.json`](./prefill_30k_757_20261211.json) | `./target/release/leansonic --kv nvfp4 --prefill-dense-nvfp4 auto bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --tokens synth:16676 --gen 1 --repeat 1` |
| **Original `BF16` Engram on `--engram-ssd` Adoption Audit (`#838`, `2026-12-13`: `--engram-ssd-source <bf16-dir>`, 3-Domain Mean KLD **`-10.05%`** vs `IQ4_NL` / **`-1.98%`** vs `FP8`, `ja` Top-1 **`+1.24 pp`**, `16K` Cold Prefill **`+3.55%`** [`5/5` ABBA], `0 B` extra VRAM, `256 MiB` RAM, `0-ULP`, `memcheck 0 errors`)** | [`engram_ssd_bf16_adoption_838_20261213.md`](./engram_ssd_bf16_adoption_838_20261213.md) / [`.json`](./engram_ssd_bf16_adoption_838_20261213.json) | `./target/release/leansonic --kv nvfp4 --engram-ssd --engram-ssd-source ./weights/Qwen4-35B-A3B-BF16 bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --tokens synth:16676 --gen 1 --repeat 2` |
| **Concurrent Cold-Prefix Single-Flight & Live `Active`-Slot Sharing (`#829`, `2026-12-13`: `PRO 5000` `C=8 32K+128` TTFT p95 **`7.39×`** / Total **`6.26×`**, `C=16 32K+128` TTFT p95 **`13.26×`** / Total **`10.43×`** [`5/5` ABBA, exact SHA-256], Live `Active` Clone TTFT **`169.7 ms`**, `RTX 5070 Ti 16 GB` `0 OOM`, `0-ULP`, `memcheck`/`synccheck 0 errors`)** | [`single_flight_prefix_829_20261213.md`](./single_flight_prefix_829_20261213.md) / [`.json`](./single_flight_prefix_829_20261213.json) | `./target/release/leansonic --kv nvfp4 bench-single-flight --weights ./weights/Qwen4-35B-A3B-NVFP4 --slots 16 --prefix-len 32768 --suffix-len 128 --gen 16` |
| **Copy-on-Write CUDA VMM Physical KV Prefix Sharing (`#808`, `2026-12-13`: `PRO 5000` `INT8 C=4 16K` **`-480 MiB` (`-70.6%`)** / `NVFP4 C=8 32K` **`-1,260 MiB` (`-84.0%`, `6.25×` dedup)**, `C=1` Solo `+0.10%` non-regression, Real `RTX 5070 Ti 16 GB` `C=4 16K` **`2.54×`** / `C=8 16K` **`7.11×`** / `C=4 32K` **`9.56×`** TTFT, `0 OOM`, `4/4 0-ULP` CoW Rewind, `memcheck 0 errors`)** | [`vmm_cow_kv_808_20261213.md`](./vmm_cow_kv_808_20261213.md) / [`.json`](./vmm_cow_kv_808_20261213.json) | `./target/release/leansonic --kv int8 bench-single-flight --weights ./weights/Qwen4-35B-A3B-NVFP4 --slots 4 --prefix-len 16384 --suffix-len 128 --gen 16 --test-cow-rewind` |
| **Bounded Linux `io_uring` Engram SSD Concurrent Verify Gather (`#834`, `2026-12-13`: `PRO 5000` `DFlash 2 K=7` `--engram-ssd` `C=32` **`1,275.7 → 1,408.4 tok/s` (`+10.40%`, `5/5` ABBA, `95.3%` of RAM)**, `gather_sum` **`-64.4%`**, `gather_p95` **`-67.1%`**, `C=16` **`+9.10%`**, `C=4` **`+5.97%`**, beats `16`-thread `pread` by **`+3.51%`** with **`-59.3%`** CPU & `0` worker threads, `0-ULP`, `memcheck 0 errors`)** | [`engram_ssd_iouring_834_20261213.md`](./engram_ssd_iouring_834_20261213.md) / [`.json`](./engram_ssd_iouring_834_20261213.json) | `LEANSONIC_ENGRAM_SSD=1 Q4_800_C=32 Q4_800_MODE=abba834 Q4_800_WORKERS=64 cargo test --release -p leansonic-core --lib bench_engram_ssd_verify_800 -- --ignored --nocapture` |
| **Adaptive Copy-Paste (`Suffix`) Drafter × `DFlash 2` (`#841`, `2026-12-13`: `PRO 5000` 5-Workload × `C=1/8/32` `N=5` ABBA: `C=1` `code_edit` **`+18.89%`** [`822.9 → 978.4`, `avg_acc 5.24 → 8.14`], `multiturn_refactor` **`+8.58%`**, `rag_extract` **`+5.18%`** [`15/15` wins], `C=8` `code_edit` **`+9.44%`** [`1,584.6`], `C=32` `code_edit` **`+5.90%`** [`3,124.3`] / `refactor` **`+4.85%`**, `prose`/`chat` neutral `-0.01%`, `100% 0-ULP` vs Plain Decode, `memcheck 0 errors`)** | [`suffix_drafter_841_20261213.md`](./suffix_drafter_841_20261213.md) / [`.json`](./suffix_drafter_841_20261213.json) | `Q4_841_C=1 Q4_841_GEN=256 Q4_841_ROUNDS=5 cargo test --release -p leansonic-core --lib bench_suffix_drafter_841_abba -- --ignored --nocapture` |
| **Strict FP32 GDN State Precision Audit & Cross-Concurrency SHA-256 ABBA (`#840`, `2026-12-13`: `PRO 5000` `C=1/8/32` × 3 Seeds × `N=5` ABBA under `PresetB-Q6Q8` & `BF16`: **`30/30` GDN layers + final logits `0-ULP` exact SHA-256 (`max_abs=0.000e0`)**, `16K` exp BF16 GDN drops free-run match to **`59.4%`** [`first_div=61`] for `<1.9%` BW ceiling → KEEP FP32, `memcheck 0 errors`)** | [`gdn_fp32_audit_840_20261213.md`](./gdn_fp32_audit_840_20261213.md) / [`.json`](./gdn_fp32_audit_840_20261213.json) | `Q4_840_MODE=cross_c Q4_840_ROUNDS=5 Q4_840_GEN=32 cargo test --release -p leansonic-core --lib bench_gdn_fp32_cross_c_and_bf16_drift_840 -- --ignored --nocapture` |
| **PCTree Parent-Conditioned Draft Tree Audit (`#804`, `2026-12-13`: `PRO 5000` `prose`/`conv`/`struct` × 3 Seeds × `N=6` ABBA: `acc_len` up on `6/6` non-struct seeds, `prose` **`18/18` wins (`+1.31%` mean, peak `+2.77%` / `+3.67%`)**, `0.0004 ms/win` build, `< +3.0%` default bar → keep default `FixedTree` + retain opt-in `--pctree`, `100% 0-ULP`, `memcheck 0 errors`)** | [`pctree_804_20261213.md`](./pctree_804_20261213.md) / [`.json`](./pctree_804_20261213.json) | `Q4_804_ROUNDS=6 Q4_804_GEN=256 Q4_804_TAU_PCT=55 cargo test --release -p leansonic-core --lib bench_pctree_abba_804 -- --ignored --nocapture` |
| **FlipQuant MMA-Tile `E2M1`/`E0M3` Ceilings-First & `sm_120a` SASS Audit (`#805`, `2026-12-13`: `51,200` real `Qwen4` `16×64` dense tiles: Four-Over-Six `#660` **`-13.03%` MSE (`0%` GEMM cost)** vs FlipQuant Oracle `-4.00%` vs HW-real `sm_120a` `QMMA.SF.16832.E2M1.E2M3.E8` **`-1.10%` (`0.1%` tiles, `0.5×` MMA)**; `4/6 + FlipQuant` adds `-0.55%` → REVERT standalone & hand off to `#660`)** | [`flipquant_805_20261213.md`](./flipquant_805_20261213.md) / [`.json`](./flipquant_805_20261213.json) | `Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 cargo test --release -p leansonic-core --lib bench_flipquant_ceilings_805 -- --ignored --nocapture` |
| **Direct-Decode NVFP4 Tensor-Core QSA (`#870`, `2026-12-14`: `HMMA.16816` `4 CTAs/SM` in `64 KiB` carveout + specialized split-KV reduce: `PRO 5000` `16K Solo` **`269.2 (+4.30%)`**, `16K DF2` **`686.2 (+3.38%)`**, `C=4 16K` **`611.1 (+5.57%)`** [`6/6` ABBA], QSA kernel `1.68×–1.95×` `PRO 5000` / **`1.70×–2.10×`** `RTX 5070 Ti 16 GB`, lower KLD `0.01771` vs `0.01790`, `0-ULP`, `memcheck 0 errors`)** | [`nvfp4_tc_qsa_decode_870_20261214.md`](./nvfp4_tc_qsa_decode_870_20261214.md) | `./target/release/leansonic --kv nvfp4 bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --tokens synth:16384 --spec 0 --gen 64 --repeat 3` |
| **Zero-Copy Shared-Prefix Multi-Slot `pc=6` & Wide-Batch Verify (`#770`, `2026-12-14`: `PRO 5000` `C=32 INT8` **`6,379.5` dec / `6,203.1` E2E (`25.2×` prefill)**, `C=32 NVFP4` **`6,282.2` dec / `6,108.3` E2E**, `C=16 4K` **`3.01×` E2E**, `0 B` prefix KV duplication, `100% 0-ULP`, `memcheck`/`synccheck 0 errors`)** | [`multiseq_prefix_cache_pc6_20261214.md`](./multiseq_prefix_cache_pc6_20261214.md) | `LEANSONIC_DFLASH2_DIR=./weights/Qwen4-35B-A3B-Dflash2 ./target/release/leansonic --kv int8 multiseq --weights ./weights/Qwen4-35B-A3B-NVFP4 --slots 32 --tokens @struct.ids --same-prompt --prefix-cache-slots --spec 7 --gen 256 --no-check` |
| **Opt-In Multiplicity-Weighted Cosine KV Merge & Cold-SSD Recall (`#871`, `2026-12-14`: `PRO 5000` `Qwen4 128K` **`+17.79%`** [`269.0 tok/s`, **`-1,396 MiB`**, `54.1×` KV], `Inkling-2 64K` **`+27.73%`** [`213.3 tok/s`, **`-1,046 MiB`**, `31.2×` KV], `6/6` ABBA, **`2/2` Needle PASS**, `0 B` payload RAM LRU, `memcheck 0 errors`)** | [`bounded_kv_merge_recall_871_20261214.md`](./bounded_kv_merge_recall_871_20261214.md) / [`.json`](./bounded_kv_merge_recall_871_20261214.json) | `./target/release/leansonic --kv int8 --bounded-kv merge --recall-store ./recall_db bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --tokens synth:131072 --spec 0 --gen 128` |
| **Opt-In `Qwen3.8-Flash-Next` DMTP Block-Diffusion Drafter (`#845`, `2026-12-14`: `PRO 5000` `struct_json` **`336.0 tok/s`** [`k=7`, **`+18.29%`**, `7.11 tok/win`, `6/6`] / **`302.1`** [`auto`, `+6.36%`], `struct_code` **`253.6`** [`+4.60%`], **`0 B` extra LM-head VRAM**, `1.33 ms` draft, `100% 0-ULP`, `memcheck 0 errors`)** | [`qwen38_dmtp_845_20261214.md`](./qwen38_dmtp_845_20261214.md) / [`.json`](./qwen38_dmtp_845_20261214.json) | `./target/release/leansonic --drafter ./weights/Qwen3.8-next-120b-dmtp bench --weights ./weights/Qwen3.8-FLIST-3.5bpw --tokens @struct_json.ids --spec auto --gen 256` |
| **`v2.26.0` Head-to-Head Rival Showdown (`2026-12-14`): `LeanSonic v2.26.0 (c498f63)` vs `Basalt v0.7.3 (fc721dec25)` on `RTX PRO 5000 72 GB` (`C=32` `6,380` / `6,282` `pc=6`, `64K` `28,274`, Solo `298.7`, `3,461` Lean 4 theorems) & Physical `RTX 5070 Ti 16 GB` (Solo `195.6` `+7.5%`, `DF2` `238.8` / `200.8`, `C=4` `556.6` shared)** | [`rival_basalt_073_qwen4_20261214.md`](./rival_basalt_073_qwen4_20261214.md) / [`.json`](./rival_basalt_073_qwen4_20261214.json) | `./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4` |
| **`v3.3.0` Head-to-Head Rival Showdown (`2026-12-16`): `LeanSonic v3.3.0 (f1425a7)` vs `Basalt v0.8.0 (bb70ebecd4)` on `RTX PRO 5000 72 GB` (`C=32` `6,341` dec / `6,199` E2E **`+17.7%` sweep**, Solo `307.6` **`+11.5%`**, `16K`/`64K` `auto` `4/4` wins, `4,963` Lean 4 theorems, loops `14.0% → 49.1%`) & Physical `RTX 5070 Ti 16 GB` (`FLIST` `499.4` DF2 `+11.0%` / `C=4` `510.5` `+7.0%`, `Official` Solo `190.9` / `C=4` `497.9`)** | [`rival_basalt_080_qwen4_20261216.md`](./rival_basalt_080_qwen4_20261216.md) / [`.json`](./rival_basalt_080_qwen4_20261216.json) | `./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4` |
| **`v3.4.0` Head-to-Head Rival Showdown (`2026-12-17`): `LeanSonic v3.4.0 (d47e388)` vs `Basalt v0.8.0 (bb70ebecd4)` on `RTX PRO 5000 72 GB` (`21/24` wins: `C=1` `DFlash2` reversal `1,148.5` INT8 **`+7.0%`** & `1,136.5` NVFP4 **`+8.1%`** & `prose` `452.7` **`+4.8%`**, `C=32` `6,558` dec / `6,403` E2E **`+19.9%`**, Solo `306.6` **`+11.1%`**, `5,721` Lean 4 theorems, `100%` Critical-Domain SSOT)** | [`rival_basalt_080_qwen4_20261217.md`](./rival_basalt_080_qwen4_20261217.md) / [`.json`](./rival_basalt_080_qwen4_20261217.json) / [JA X-Post PNG](./x_post_pro5000_v340_ja.png) | `./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4` |

---

## `bench-matrix`（goal oracle）

`docs/goals/leansonic-fastest-engine` の goal oracle です。4 GPU × 目標表の各セルについて、PASS / FAIL を出します。

## ファイル

| ファイル | 内容 |
|---|---|
| `targets.json` | SKU ごとの目標値（Issue #8・goal.md の目標表と同じ値）。`null` は「計測して記録」のセル |
| `results_*.json` | bench-matrix の結果。**GPU UUID を含むので、公開する前に `uuid` を伏せる** |

## 使い方

```bash
# 1 ホスト分（nvidia-smi の index ＝ PCI_BUS_ID 順）
LEANSONIC_COMMIT=$(git rev-parse --short HEAD) \
leansonic bench-matrix --weights <Inkling-2-Mini dir> --gpus all \
  --spec-prompts <dir with conv.ids / struct.ids / prose.ids> --out results_hostA.json

# 両ホストの結果を 1 つの表にまとめる（UUID は表示しない）
leansonic bench-matrix --merge results_hostA.json results_hostB.json
```

主なオプション:

| オプション | 既定値 | 説明 |
|---|---|---|
| `--n` | 5 | 1 セルあたりのサンプル数（＝新しいプロセスの数） |
| `--ctx` | 20480 | `LEANSONIC_CTX` |
| `--quick` | — | N=1 にし、16K を省く（動作確認用） |
| `--long` | — | 128K のセル（`prefill_128k` / `long_128k_decode`）も計測する |
| `--c64` | — | `c64_total` を計測する（`multiseq` で 64 系列を共有ラウンドで decode） |
| `--c4-32k <ids>` | — | `c4_32k_code` を計測する（32K トークンの入力を 4 系列で、系列ごとの DSpark draft をまとめて verify。例: `docs/benchmarks/inputs/inkling-code32k.ids`） |
| `--wide-prompts` | — | ディレクトリ内の `*.txt`（`bench --tokens chat:@file` でチェックポイントの tokenizer を通す）と `*.ids` を DSpark で 1 本ずつ計測し、`spec_wide` / `spec_accept_wide` を記録する（例: `docs/benchmarks/prompts`） |
| `--kld` | — | BF16 参照ファイル（`.kld`）を指定すると、GPU ごとに `eval-kld` を 1 回実行して `kld_mean` を埋める（決定的なので N=1）。max / Top-1 / PPL も JSON の `kld` に記録する |
| `--require-idle` | — | 他のプロセスが GPU を使っていたら中止する |
| `--bin` | 自分自身 | 計測する別のバイナリ |
| `--targets` | `docs/benchmarks/targets.json` | 目標値ファイル |

`--spec-prompts` には、Basalt の DFlash2 / DSpark 比較（N=5 ABBA）と同じ実プロンプトを、1 行のカンマ区切り token ID で置きます（同梱サンプルは `docs/benchmarks/fixtures/` を参照）。

## 計測方法

- サンプル 1 つ ＝ 新しいプロセス 1 つ。`bench --repeat 2` の 2 回目（ウォーム）の値を使う
- 子プロセスには `CUDA_DEVICE_ORDER=PCI_BUS_ID` と `CUDA_VISIBLE_DEVICES=<index>` を渡す。nvidia-smi の名前とエンジンが報告した名前が違えば、`errors` に記録する
- GPU ごとに共通ロック `/tmp/leansonic-gpu-<host>-<index>.lock` を `flock` で取得する（#6 で提案）。他のプロセスが GPU を使っていれば `foreign_processes` に記録する
- 判定: 中央値の 95% パーセンタイル・ブートストラップ区間（2,000 回、固定 seed）
  - 大きいほど良い指標は、下限 ≥ 目標で PASS
  - VRAM と KLD は、上限 ≤ 目標で PASS
  - 目標が `null` で値があれば RECORDED、値が無ければ UNMEASURED
- 出力 JSON には、commit（`--commit` か `LEANSONIC_COMMIT`）、バイナリの sha256、driver、電力上限、PCIe、入力 token の FNV-1a、全サンプルを記録する

## セル

| セル | 計測内容 |
|---|---|
| `prefill_2k` / `prefill_16k` | `synth:2048` / `synth:16384`、`--spec 0` |
| `decode_short` | `synth:32`、`--spec 0 --gen 128` |
| `decode_16k` | `synth:16384`、`--spec 0 --gen 128` |
| `spec_avg` | conv / struct / prose、`--spec 7 --gen 256` の平均 |
| `vram_gib` | `decode_short` 実行時の `VRAM used` |
| `prefill_128k` / `long_128k_decode` | `--long` 指定時のみ。`synth:131072`、`--spec 0 --gen 128`、`LEANSONIC_CTX=131584` |
| `spec_wide` / `spec_accept_wide` | `--wide-prompts` 指定時のみ。全プロンプトの `--spec 7 --gen 256` の平均 tok/s と平均受理率（目標なし、RECORDED）。3 本だけの `spec_avg` は生成文の違いで ±10% 程度振れるので、傾向はこちらで見る |
| `kld_mean` | `--kld <ref.kld>` 指定時のみ。`eval-kld`（100 chunk × 512、teacher forcing）の平均 KLD |
| `c64_total` | `--c64` 指定時のみ。`multiseq --seqs 64 --round 64 --gen 64 --no-check`（`synth:400` を末尾 3s トークンずつ削った 64 本、`LEANSONIC_CTX=4096`）。64 行の decode ラウンドを 63 回実行した合計 tok/s。各系列の出力は単独 decode と bit 一致する（#107、`multiseq` の検査モードで確認） |
| `c4_32k_code` | `--c4-32k` 指定時のみ。`multiseq --seqs 4 --round 64 --gen 256 --spec 7 --dspark --no-check`（`LEANSONIC_CTX=33280`、系列 s は入力の末尾 3s トークンを削る）。合計 tok/s。重みディレクトリに `mtp.safetensors` が必要。`inputs/inkling-code32k.ids` は `kernels/inkling2_sm120.cu` と `crates/leansonic-core/src/inkling2_gpu.rs`（`1f70908`）を連結し、Inkling トークナイザで先頭 32,000 トークンにしたもの（#107 の 32K C=4 Code ゲート） |
