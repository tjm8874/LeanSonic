# Activation-calibrated attention output weights for Inkling-2-Mini

The v0.10.0 engine converts the publisher's BF16 attention output matrices to Q8_64 during loading. This experiment fits the signed Q8 codes to observed input activations and keeps every original group scale. The normal engine can read the fitted codes through its existing native Q8 reader. No runtime patch is required.

On RTX PRO 4500, 100 WikiText-2 test chunks gave the following results against the same BF16 oracle. Both arms used release aa4d429, one sequence, FP16 KV, the same SM120a cubin, and all 24 resident expert layers.

| Test metric | Official weights | Fitted weights |
| --- | ---: | ---: |
| Shard and tokenizer, bytes | 19,529,405,662 | 19,353,437,702 |
| Mean KL | 0.003204114 | 0.003125869 |
| Worst KL | 0.676308 | 0.659475 |
| BF16 top-1 matches / 25,500 | 24,896 | 24,908 |
| PPL | 7.070718 | 7.072906 |

The average KL decreased by 0.0000782. Its paired 95% whole-chunk bootstrap interval spans −0.0002185 to +0.0000633. At the baseline worst position (chunk 36, offset 375), KL fell from 0.676308 to 0.326483. At the new worst position (69, 353), KL rose from 0.608355 to 0.659475. The precision-max target is 0.0030. [Scorer output, paired effects and row hashes](test.json).

On RTX PRO 5000, the fitted candidate scored mean KL 0.002760394, worst KL 0.445438, BF16 top-1 24,976/25,500 and PPL 6.507858 on the separate validation corpus. The same-card baseline replay is queued. [Validation score](validation-fitted.json).

Calibration uses 32 disjoint 512-token windows from WikiText-2 **train**. The normal prefill supplies the signed Q8 activations and FP32 group scales entering the output projection. We sample 64 rows per visit, spanning all 48 visits to the 24 physical layers. Every fourth window is withheld. For each layer and each 64-column block, the fitter minimizes the quadratic error under a training second-moment matrix, with 5% diagonal damping and two fixed coordinate sweeps. Of 169,869,312 signed codes, 16,285,113 changed. The undamped blockwise error estimate fell 44.18% on fit windows and 35.33% on withheld train windows. These errors measure the linear projection. The table above measures end-to-end output quality.

A second clean release build replayed the saved activation capture, reproduced every per-layer fit record, and rebuilt the same shard and tokenizer byte for byte. The converter verifies decoding of every fitted code frame and FP32 scale frame, then reads back every stored tensor and the tokenizer. In the official package, 1,220 other tensor payloads are unchanged. [Distribution hashes](package.json), [calibration inputs](fixture.json), [capture fingerprint](covariance.json), [per-layer errors and code hashes](layers.json).

## Reproduction

Use a clean checkout of aa4d429, these benchmark files, CUDA with sm_120a support, Rust, Python 3.11+, NumPy and tokenizers. Use the publisher b85c3cfa shard with SHA-256 65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1. Set WORK to a new absolute directory, OFFICIAL to the publisher model directory, TRAIN to wiki.train.raw, TOKENIZER to the publisher tokenizer.json and D to the absolute path to this benchmark directory. Select the same idle GPU throughout calibration. From the release checkout:

```sh
mkdir "$WORK"
python3 "$D/windows.py" "$TRAIN" "$TOKENIZER" "$WORK/windows.ids" > "$WORK/fixture.json"
git apply "$D/capture.patch"
cp "$D"/{calibrate,dump,pack}.rs crates/leansonic-core/examples/
cargo build --release -p leansonic-core --example calibrate --example dump --example pack
BIN="$PWD/target/release/examples"
nvcc -Ikernels -arch=sm_120a -std=c++17 -O3 --cubin kernels/inkling2_sm120.cu -o "$WORK/release.cubin"
export LEANSONIC_CUBIN_PATH="$WORK/release.cubin" LEANSONIC_KV=fp16 LEANSONIC_SEQS=1
export LEANSONIC_PREFILL_CHUNK=512 LEANSONIC_PDL=1 LEANSONIC_PDL_ALL=1
cd "$WORK"
"$BIN/calibrate" "$OFFICIAL" windows.ids > baseline.ids
INKLING_TRAIN_WO=1 "$BIN/calibrate" "$OFFICIAL" windows.ids > observed.ids
cmp baseline.ids observed.ids
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python3 "$D/covariance.py" > covariance.json
python3 "$D/fit.py" "$OFFICIAL/model-00001-of-00001.safetensors" "$WORK" "$BIN/dump" "$WORK/fit"
python3 "$D/assemble.py" "$OFFICIAL" "$WORK/fit" "$BIN/pack" "$WORK/model" > package.json
```

Compare the hashes in fixture.json, covariance.json and package.json against the linked records. The optional compact overlay consumes the same 24 fitted frames and requires all 24 group-scale frames to match the compact source byte for byte. Run `python3 "$D/overlay.py" "$COMPACT" "$WORK/frames" "$WORK/compact-model"`. The #231 + #236 compact package grew by 19,584 bytes to 13,407,193,392 bytes. [Compact distribution hashes](compact-package.json).

For end-to-end scoring, use a clean release CLI with the [row observer and WikiText BF16 oracle instructions](https://github.com/tjm8874/LeanSonic/tree/fcbd52a/docs/benchmarks/inkling-mxscale-codes#reproduce). Keep the same release cubin and set LEANSONIC_G1_ATTN=1, LEANSONIC_CTX=8192, LEANSONIC_PREFILL_CHUNK=512, LEANSONIC_KV=fp16, LEANSONIC_SEQS=1, LEANSONIC_PDL=1 and LEANSONIC_PDL_ALL=1. Run eval-kld --chunks 100 once per model and oracle, setting DIAG_ROWS to a fresh file each time. The official matrix's short solo decode probe uses `bench --tokens synth:32 --spec 0 --gen 128 --repeat 2` at context 8192.

## Compact corpus

The 13,407,173,808-byte parent and 13,407,193,392-byte fitted overlay differ in the 24 output-projection code frames. All their stock scale frames match byte for byte. Each pair uses the same CLI, cubin, 512-token chunks, BF16 oracle, 24 resident expert layers and GPU (5070 Ti test, 5060 Ti validation). Each row here covers 25,500 scored predictions.

| Split | Weights | Mean KL | Worst KL | Top-1 matches | PPL |
| --- | --- | ---: | ---: | ---: | ---: |
| test | Parent | 0.0077481 | 1.462040 | 24,537 | 7.083731 |
| test | Fitted | 0.0076845 | 1.598130 | 24,525 | 7.086873 |
| valid | Parent | 0.0069527 | 0.744671 | 24,645 | 6.530797 |
| valid | Fitted | 0.0068973 | 1.625774 | 24,650 | 6.536081 |

The test top-1 count fell by 12 with the fitted overlay, and worst KL and PPL increased on both splits. On validation both arms had their largest KL at chunk 12 position 317. The fitted overlay more than doubled the divergence at that position. Retain the original compact weights for the drafter comparison. [Per-split scores, paired intervals and outliers](compact-scores.json).

## Official short solo decode probe

Fresh release CLI processes ran the bench-matrix short workload on the original and fitted precision packs. The prompt is synth:32, with 128 greedy output tokens, spec 0, context 8192 and FP16 KV. The figures below are medians of each process's warm second request, with four fresh processes per mirrored cycle. This probe uses natural greedy continuation from each model. [Every measured phase and output ID](short-decode.json).

| GPU | Complete cycles of five | Official decode tok/s | Fitted decode tok/s |
| --- | ---: | ---: | ---: |
| RTX PRO 4500 | 5 | 169.2 | 169.4 |
| RTX PRO 5000 | 3 | 220.9 | 220.9 |

A [128-column calibration comparison](paired-groups.md) tested whether a lower projection-error estimate translated to lower end-to-end divergence.

On NVIDIA RTX PRO 4500 Blackwell, the paired fitted/current decode speed ratio was 1.000318, with a 95% whole-cycle interval from 0.999684 to 1.000885.

The default canary passed both cases for both packs on PRO 4500: Tokyo on the short prompt and RAVEN-731 in a 16,384-token context. There were zero nonfinite logits. The stock directory also supplied its DSpark file, while the fitted distribution contained only the target and tokenizer, so the original short speculative identity check ran only for the stock arm. A separate long-canary run attaches that same DSpark checkpoint to both packs. [Per-case output and coverage](default-canary-pro4500.json).

### Train-calibrated scale dictionary experiment

Starting from the fixed-scale fitted codes, hold each layer's existing scale dictionary fixed and allow individual groups to select a different dictionary entry. For each row and 64-column group, compute the covariance-weighted least-squares scale for the current codes using the training covariances and the same diagonal damping as the fixed-scale fit. Choose the nearer of the adjacent dictionary entries, retaining the current scale on ties, then refine the signed codes in a forward and reverse coordinate sweep. The eight held-out training windows only measure proxy error. Test and validation texts are excluded from fitting.

Run `python fit_palette.py ORIGINAL_BF16_SHARD COVARIANCE_DIRECTORY FIXED_SCALE_FIT_DIRECTORY NEW_FIT_DIRECTORY` before the regular assembly step. The input fit directory comes from `fit.py` above. The candidate writes the per-layer code and scale files expected by `assemble.py` and records their SHA-256 digests. End-to-end comparisons use 25,500 BF16 positions per split, including per-position tails.

The packed shard and tokenizer occupy 19,353,438,454 bytes, 752 bytes more than the fixed-scale fit and 175,967,208 bytes less than the original BF16 distribution. All 1,220 other tensor payloads were re-read and verified. Across 24 layers the candidate changed 30,536 scale entries and 4,689,933 codes. Covariance-weighted projection error fell 5.57% on the fitting windows and 4.10% on the eight held-out training windows. All 24 layers improved the held-out projection error. These measurements describe the output projection in isolation. Full-model KL and PPL are evaluated separately. [Per-layer losses and SHA-256 digests](palette-fit-layers.json) · [Package sizes and hashes](palette-fit-package.json)

Applying the fitted scale and code frames to the 16 GB package with `overlay.py PARENT FRAMES DEST --replace-scales` produced a 13,407,194,144-byte shard and tokenizer, 752 bytes above the compact fixed-scale fit. All 951 remaining payloads were re-read and verified. The two GPU classes use separate packages and their BF16 scores are compared within each class. [Compact file sizes and hashes](palette-fit-compact.json)

### BF16 corpus results for the train-calibrated scale dictionary

Both the test and validation splits contain 25,500 predictions from 100 disjoint 512-token chunks. Each candidate and its controls use the same GPU, oracle, input histories, FP16 KV and release kernels within that row. The earlier fixed-scale controls are in the tables above. The two positions originally reported in #35 are shown separately for test.

| Package and split | GPU | Mean KL | Worst KL (chunk / position) | BF16 top-1 / 25,500 | PPL |
| --- | --- | ---: | ---: | ---: | ---: |
| precision test | RTX PRO 4500 | 0.0032055 | 0.484257 (55 / 390) | 24,915 | 7.074307 |
| precision valid | RTX PRO 5000 | 0.0027136 | 0.555164 (74 / 307) | 24,955 | 6.507810 |
| compact test | RTX 5070 Ti | 0.0076537 | 1.366522 (36 / 319) | 24,497 | 7.084060 |
| compact valid | RTX 5060 Ti | 0.0069474 | 0.733141 (12 / 317) | 24,634 | 6.536111 |

On the precision test split the earlier release's worst row (36/375) fell from KL 0.676308 to 0.150848. The candidate's worst row moved to 55/390, where KL rose from 0.012422 to 0.484257. At the historical #35 probe 69/353, KL fell from 0.608355 to 0.025189, but the predicted token remained 1057 instead of BF16's 2952. At 29/443 the candidate kept the correct prediction and KL rose from 0.203306 to 0.213031. These numbers use the same release and corpus oracle for both arms.

Keep this pack experimental. Precision validation worst KL worsened from 0.445361 to 0.555164 and the test mean exceeded the 0.0030 target. Compact test top-1 fell by 40 matches compared with #236 (96.067% versus 96.224%), below the 96.5% target. The 4.10% reduction in held-out projection error did not predict improvement across the two full-model splits.

[Summary, paired whole-chunk bootstrap intervals, worst rows and #35 probes](palette-bf16-splits.json). Gzipped CSVs contain the 25,500 aligned rows of each arm, in the original DIAG_ROWS format: [precision test](palette-precision-test.rows.gz), [precision validation](palette-precision-valid.rows.gz), [compact test](palette-compact-test.rows.gz), [compact validation](palette-compact-valid.rows.gz).

### Same-history replay against the public SGLang engine

A fresh RTX PRO 5000 72GB run used the same 1,024 input IDs and 32 subsequent SGLang-generated IDs for every native arm. All engines processed one sequence, context 2,048, without speculation. Native release `aa4d429` used FP16 KV, G1 attention, PDL and 512-token prefill chunks. SGLang `9c64454` used the original publisher's checkpoint `b85c3cf`, BF16 KV, FA4 and no radix cache. The public process repeated each prediction on all eight requests. Each native pack used two fresh processes in mirrored order, again with one warmup per process. Rates divide token counts by median warm-phase duration.

| Runtime and package | Prefill tok/s | Decode tok/s | Sampled peak VRAM bytes | Matches on 33 SGLang predictions |
| --- | ---: | ---: | ---: | ---: |
| SGLang, pinned public checkpoint | 12,100.65 | 130.36 | 24,012,390,400 | 33 |
| LeanSonic, official weights | 7,556.75 | 140.70 | 17,572,036,608 | 32 |
| LeanSonic, fixed codes / scales fit (#240) | 7,558.58 | 140.67 | 17,572,036,608 | 32 |
| LeanSonic, train-calibrated scale dictionary | 7,560.11 | 140.61 | 17,572,036,608 | 31 |

The train-calibrated pack decoded 7.9% faster than SGLang here and processed the prompt 37.5% more slowly. SGLang uses its reported prefill latency and decode throughput. Native measurements use the release's phase boundary. Native packs have two independent launches each, SGLang one. SGLang's peak covers the bilingual suite and the timing fixture in the same process. All six native launches placed 24/24 expert layers on the GPU. The candidate's 19,353,438,454 B count includes its target shard and tokenizer. SGLang's 20,191,643,333 B includes every file in the pinned snapshot, including an unused 635,801,416 B drafter.

Use the [public SGLang commands and pinned inputs](../inkling-sglang/README.md#reproduce), compiling the existing replay example against `aa4d429`. Add `LEANSONIC_G1_ATTN=1 LEANSONIC_PDL_ALL=1 LEANSONIC_PREFILL_CHUNK=512` to the native command and keep its same cubin for all native packs. [All request phases, predicted IDs, placement-independent peak samples and engine revisions](palette-matched-public.json).

### Automatic prefill on the official Inkling release

The 512-token native setting above also sets the maximum chunk width for a 1,024-token prompt. On the *unchanged official weights* and the same 1,024 + 32 replay, five interleaved rounds of 512 versus 1,024 completed on PRO 5000. Each of the 20 fresh processes ran one warmup and seven timed requests. The 1,024-wide setting improved prompt throughput from 7,566.94 to 11,489.44 tok/s (+51.84%). Prefill latency fell 34.1401% (paired whole-round 95% interval 34.1094–34.1735%). Decode was 140.77 and 140.89 tok/s. Sampled peak VRAM rose 123,731,968 B, from 17,572,036,608 to 17,695,768,576. All corresponding 33 predictions matched across widths. [Five rounds, all times, IDs and statistical gate](official-prefill-width.json.gz)

In a second check, automatic mode started with a 64-token workspace and allowed growth up to 2,048 on both GPUs. The table gives medians over seven warm requests per process. Each card ran auto/512/1024/auto, with 24/24 resident expert layers. The two auto runs contribute 14 warm requests per card.

| GPU | Prefill with width 512 | Prefill with width 1,024 | Automatic prefill | Automatic decode | Sampled automatic peak VRAM, bytes (min–max) |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 4500 | 6,099.16 | 8,822.97 | 8,834.96 | 122.24 | 17,922,260,992–17,943,232,512 |
| RTX PRO 5000 | 7,578.84 | 11,520.52 | 11,532.05 | 141.00 | 17,884,512,256–17,964,204,032 |

Rates are tokens/s. On PRO 5000, public SGLang reached 12,100.65 prefill and 130.36 decode. The automatic release still trails SGLang in prefill and leads in decode on this input. Leave `LEANSONIC_PREFILL_CHUNK` unset for the ordinary release path. The explicit 512 setting remains relevant when reproducing the BF16 quality measurement. [Per-process peaks, all output IDs and phase durations](official-prefill-auto.json)

Nsight Systems captured the second prefill of the same 1,024 IDs with automatic width on the official PRO 5000 release. There were 1,324 kernel launches in an 89.493 ms GPU span, with at least one kernel active for 89.480 ms. The two packed NVFP4 expert projections accounted for 46.376 ms: 33.089 ms in gate/up and 13.287 ms in down, each over 44 launches. The warmup and profiled calls both returned token 145026. Use the [prefill capture command and summarizer](../inkling-sglang/README.md#where-the-canonical-prefill-spends-gpu-time) with the release and settings above. [All kernel names, counts and times](official-auto-prefill-profile.json)
