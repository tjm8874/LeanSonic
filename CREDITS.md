# Credits

LeanSonic is an independent, clean-room implementation. Its Qwen3.8 and Inkling-2 decode,
speculative-decoding, and certified LM-head work (Issues #297, #315) learned from the public
implementations and documentation of the open-source projects below. We are grateful to their
authors.

**No source code, kernels, weights or data files were copied** from either project. Every
LeanSonic component listed here was written from scratch against LeanSonic's own engine,
and passes LeanSonic's own gates (Lean 4 proofs, SASS audit, 0-ULP parity tests).

## Basalt

- **Project:** Basalt
- **URL:** https://github.com/jesdga95/basalt
- **License:** MIT License — Copyright (c) jesdga95 and contributors
- **Ideas we learned from:**
  - fused Hyper-Connection and cross-half residual folding
  - multi-row speculative verify
  - 2-bit proxy and context-row (`kDraftCtxRows`) draft-head screening
  - the zero-weight `SuffixDrafter` together with an adaptive `DraftPolicy`
  - side-stream overlap
  - cooperative host CPU governor (`PR #878`, MIT License — Issue `#367`): excluding `kswapd*` /
    `kcompactd*` / `khugepaged` kernel reclaim threads and using 3-sample median hysteresis for
    dynamic `--cpu-governor` worker yielding/recovery
  - elastic batch slot VRAM slab borrowing (`PR #1047`, MIT License — Issue `#379`): zero-byte
    virtual slot reservation at `C = 1` with on-demand `ExpertCache` slab borrowing and immediate
    return on completion/cancellation
  - Linux 2 MiB THP (`MADV_HUGEPAGE`) anonymous memory staging for Host Engram / PLE tables
    (`Issue #1122`, MIT License — Issue `#397`): allocating 2 MiB-aligned anonymous memory and
    calling `madvise(MADV_HUGEPAGE)` before first-touch copy and `mlock` to avoid Linux 4 KiB
    page-table dTLB miss storms on 28–30 GiB Host Engram tables
  - black-box `nsys` phase-telemetry comparison (`MIT License` — Issues `#411`, `#412`, `#413`,
    `#418`, `#419`, `#420`): identifying single-pass `B <= 9` dense verification (`grid_y = 1`),
    high-occupancy single-wave `B <= 9` Hyper-Connection down-projection & router staging,
    `W = 16` (`B = 16`) wide speculative context-copy verification on `Inkling-2-Mini`,
    active-expert CSR weight reuse, and split-KV MTP drafter attention
  - multi-slot long-context eviction workload insight (`Issue #1183`, MIT License — Issue `#438`):
    avoiding pure-LRU eviction of idle 150K-token sessions by short interrupting requests via
    Lean-verified cost-aware (`tier, token_len / (age + 1)`) starvation-free eviction and
    automatic pre-eviction Host-RAM `PromptParkPool` integration
  - end-to-end packed `uint32_t` grammar allow-bitset GPU masking & forced continuation
    (`PR #1148` / `PR #1151`, MIT License — Issue `#454`): replacing `float[n_vocab]` H2D logit
    mask transfers with 32x-smaller `(n_vocab + 31) / 32` `uint32_t` allow bitsets and Jump-Forward
    deterministic literal continuation + speculative draft pruning
  - long-context (`16K` / `64K`) wide-prefill architectural telemetry & clean-room 5-pillar
    redesign (`v0.7.0` / `PR #1542`, MIT License — Issue `#530`): epilogue-fused `Block-128 FP8/INT8`
    activation emission paired with L2-grouped persistent + shape-only `Split-K` `mxf8f6f4 FP8` /
    `W8A8 INT8` Tensor Core Dense GEMMs, persistent stationary-`(exp, bn)` `BM_tok = 256/64` `W4A4 NVFP4`
    (`mxf4nvf4.block_scale`) Grouped MoE prefill with Block-32 E4M3 `moe_down_out` compression,
    zero-`hc_normed` Scaled-FP16 `pf_hc` & L2-resident `pf_x_bf16` Hyper-Connection chain with fused
    `block_inj` and Blackwell PDL weight preloading, `O(log 512)` parallel-merged `2q_sparse` /
    `2q_sparse_i8` (native `m16n8k32` INT8 TC) `cp.async.cg` KV-prefetched QSA FlashAttention +
    L2-subbatched `2 CTAs/SM` `float4` Radix Top-512 indexing, and zero-copy GDN Chunk-64 prefill
    (on-the-fly Value causal conv1d + uniform `96`-CTA `1 CTA/SM` XOR-swizzled WY scan)
  - opt-in deterministic script filtering with code-block adaptive unlock (`commits 90b729faca` /
    `24ce802860`, `PR #1967`, MIT License — Issues `#585`, `#614`): clean-room conceptual inspiration
    for `--script-filter` (`ScriptGuard`) precomputed vocabulary bitset masking, automatic unlock
    inside fenced/inline code spans, `16`-token sliding-window cross-script adaptive unlock, and
    per-request API override; zero external code copied.
  - RTX PRO 5000 `16K`/`64K` Cold Prefill hotspot audit & `GROUP_M = 8` + `STG.128` BF16 epilogue
    (`MIT License` — Issue `#591`): clean-room evaluation of `STG.128` vectorized BF16 epilogue and
    `GROUP_M = 8` L2-strip swizzling in `q4_pf_fp8_streamk_gemm` (`+0.15%` `16K` / `+0.20%` `64K`,
    `4/5` ABBA, `0-ULP`); zero external code copied.
  - Conditional 8192-row chunked prefill yielding for multi-slot serving (`8cb30752` / `e7d974ec` /
    `f33f65a4`, `MIT License` — Issue `#596`): clean-room architectural inspiration for yielding
    GPU control at `8192`-row chunk boundaries only when other decode slots are active and prompt
    length exceeds `2 * chunk_rows` (`16,384` tokens), preserving `0%` solo Cold Prefill overhead
    and `0-ULP` state parity; zero external code copied.
  - Bounded-buffer streaming Disk-Tier session eviction with `100 ms` cooperative decode yielding
    (`074b9944` / `c1ecc085` / `ff4268e3` / `77e6816d`, `MIT License` — Issue `#615`): clean-room
    architectural inspiration for `<= 32 MiB` chunked NVMe session eviction (`POSIX_FADV_DONTNEED`,
    incremental cell release, non-reentrant atomic commit) interleaved with foreground decode
    windows; zero external code copied.
  - Non-strict tool `additionalProperties` default-open policy & `grid.y/z <= 65535` long-prompt
    CUDA launch audit (`basalt#1795` / `76078c1c` & `7caf2a0e`, `MIT License` — Issue `#629`):
    clean-room self-audit adding open-by-default non-strict object schema compilation and
    `b * top_k <= 65535` chunk caps across FP8/BF16/FLIST MoE prefill; zero external code copied.
  - Auxiliary-stream persistent-CTA batched GDN state commit overlapped with speculative drafting
    (`14e0a6c2`, `MIT License` — Issue `#648`): clean-room architectural inspiration for running
    multi-slot GDN/PLE state commit on a dedicated non-blocking `commit_stream` with bounded
    persistent CTAs and cache-streaming (`__ldcs` / `__stcs`) L2 protection alongside `DFlash 2`
    batched drafting on `compute_stream`; zero external code copied.
  - High-concurrency `C = 16 / 32` batched `DFlash 2` CUDA Graph tap commit, 1-launch batched
    candidate selection, short-prompt folding admission, and `R >= 64` `BM=64` `BK=128` 2-stage
    `mxf4nvf4` MoE verify (`cc674b300` / `67bf76a6f`, `MIT License` — Issue `#651`): clean-room
    architectural inspiration; zero external code copied.
  - Repeat / Periodic-Cycle / Constant-Step greedy pattern extrapolation lookup with wide `B <= 32`
    speculative verification (`PR #3741`, `MIT License` — Issue `#1297`): clean-room conceptual
    inspiration for deterministic zero-weight repeat, periodic-cycle, constant-step, and
    periodic-step extrapolation integrated with Lean 4 vocab-closure & non-greedy bypass proofs;
    zero external code copied.
  - Async GDN commit lifecycle drain audit before slot reset/reclamation/drop (`b8a79054` /
    `ae9154ac` / `65118798`, `MIT License` — Issue `#664`): clean-room self-audit adding explicit
    `sync_pending_gdn_commit` barriers in `Qwen4GpuEngine::drop`, `init_slots`, `reset_slot`, and
    `prefill_slot`; zero external code copied.
  - Multi-turn `StickySlotTable` / `PromptParkPool` / `GdnPromptEndStore` serving wiring,
    `<think>`-strip assistant-boundary branch recovery, and slot-bound orphan landmark purging
    (`Niko1221/Strata#9153`, `jesdga95/basalt#2108`, `kindlingai/tessera#2007`, MIT / Apache-2.0 —
    Issue `#668`): clean-room self-audit connecting LeanSonic's existing `StickySlotTable`,
    `PromptParkPool`, and `GdnPromptEndStore` into `Qwen4BatchServingBackend` and
    `Qwen4GpuServingBackend` with `0-ULP` non-KV checkpoint rewind and bounded bucket overwrite;
    zero external code copied.
  - Continuous-batch `C = 1` solo speculative promotion with unified `Solo -> Shared` demotion
    guard and `pos >= 2048` Sparse QSA multi-slot `M = 2..8` verify (`kindlingai/tessera#2784`,
    `jesdga95/basalt#2101`, MIT / Apache-2.0 — Issue `#669`): clean-room self-audit enforcing
    unified `BatchSpecMode::demote_to_shared` across all join/resume paths and extending
    `verify_batch_slots` to Sparse QSA `pos >= 2048` (`0-ULP`); zero external code copied.
  - Long-context (`pos <= 2^24`) RoPE high-precision phase reduction audit
    (`kindlingai/tessera#1600`, `Apache-2.0 License` — Issue `#676`): clean-room audit identifying
    `0.0225`-radian `f32` `2π` drift at `pos = 1M` and introducing zero-FP64 Dekker Two-Product
    + 2-term Cody-Waite `2π` reduction (`max |Δsin|, |Δcos| < 3.5e-7` up to `pos = 16,777,215`)
    across Qwen4, Qwen3.8, and Inkling-2; zero external code copied.
  - QSA Top-512 12-bit Pass-0 (`4,096` bins, `12+10+10`) SMEM-unioned Radix Indexer with
    All-8-Warp Warp-Shuffle Bin Find (`kindlingai/tessera#2797`, `Apache-2.0 License` —
    Issue `#675`): clean-room adaptation in `q4_pf_qsa_select_top512_fast` (`20.19 KiB <= 31 KiB`
    SMEM, `2 CTAs/SM`, `0-ULP` identical Top-512 set); zero external code copied.
  - Host/cgroup RAM safe clamping for `PromptParkPool` default budget & `NvmePrefixCache` fail-closed
    `tmpfs`/`ramfs` rejection (`ashhart/TensorFold#7447` Apache-2.0, `jesdga95/basalt#2166` MIT,
    `Niko1221/Strata#9171` MIT — Issue `#683`): clean-room self-audit adding `host_ram.rs` shared
  - Unified 4-bit/5-bit `GS=64` BF16 Tensor Core (`m16n8k16`) single-term Cauchy-Schwarz Certified
    LM Head (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks#361` Apache-2.0 &
    `ashhart/TensorFold#11924#issuecomment-8129208095` — Issue `#1602`): clean-room conceptual
    inspiration for coalesced `[ceil(V/8), K/64, 32]` exact-integer-code (`0..15` / `0..31`)
    BF16-TC scanning with zero activation quantization and 5-bit `GS=64` residual slack halving
    across `sm_80..sm_121`; zero external code copied.
    probe, `clamp_prompt_park_budget_to_avail`, and Linux `statfs` `TMPFS_MAGIC`/`RAMFS_MAGIC`
    fail-closed guard; zero external code copied.
  - Multi-turn BPE Respelling prefix cache recovery (`Niko1221/Strata#9193` MIT,
    `jesdga95/basalt#2167` MIT — Issue `#682`): clean-room unlimited linear byte-level prefix
    reconciliation (`reconcile_respelled_prefix`) with fail-closed 1:1 control-token boundary
  - Direct-Decode NVFP4 Tensor-Core QSA attention & template-specialized Split-KV merge
    (`jesdga95/basalt#2606`, MIT License — Issue `#870`): clean-room 4-warp zero-barrier
    `HMMA.16816` (`K * Q^T` + `V^T * P^T`) direct-decode NVFP4 sparse attention (`11.07 KiB`
    SMEM inside `64 KiB` carveout, `STACK: 0`, row-independent `0-ULP` batch invariance,
    bit-exact `!use_sparse` fallback) and compile-time specialized 32-split reduce; zero
    external code copied.
  - Zero-scratch single-CTA fused multi-span QSA verify attention & direct-from-SMEM
    XOR-swizzled INT8 KV decode (`jesdga95/basalt#5132`, MIT License — Issue `#1598`):
    clean-room Lean 4 `LowRustIR` 2-wave saturation guard (`q4_ms_qsa_fused_eligible_1598_ir`),
    bijective `w ^ (ki & 7)` XOR-swizzled 2-warp (`Block = 64`) `m16n8k16` FP16 Tensor-Core
    INT8 decode (`9,056 B` SMEM, `6 CTAs/SM <= 64 KiB`, `0` bank conflicts, `0` spills), and
    in-CTA fused `q_gate` + `out_xq/out_xsc` quantization; zero external code copied.
  - Wide-window multi-slot drafter `cp.async` GEMM (`jesdga95/basalt#2760`, MIT License —
    Issue `#929`): clean-room `CS=2 x NT=4` (`Block=256`, `8` slots = `64` tokens/CTA,
    `2`-stage `cp.async.ca` double-buffered `17,408 B` SMEM -> `3 CTAs/SM` in `64 KiB` carveout,
    `REG: 75`, `STACK: 0`, `0` odd-UR `LDGSTS`, `0-ULP` bit-exact) batched DFlash 2 Split-K
    `Q8_64` GEMM (`q4_df2_gemm_sk_wide_batch`) dispatched by Lean 4 `LowRustIR`
    (`plan_df2_wide_gemm_929_packed_ir`); zero external code copied.
  - Native Blackwell Tensor Core `NVFP4` KV QSA prefill (`jesdga95/basalt` `v0.7.3` `fc721dec25`,
    MIT License — Issue `#731`): clean-room conceptual benchmark target motivating LeanSonic's
    `q4_pf_qsa_flash_attn_2q_sparse_fp4` (`KV_TILE = 32`, `4 CTAs/SM` inside `64 KiB` carveout,
    `QMMA.SF.16832.F32.E4M3.E2M1` direct `Q @ K^T` + `cvt.rn.f16x2.e2m1x2` `HMMA.16816.F32.F16`
    `P @ V` with exact FP16 per-32-group KV scales); zero external code copied.
  - Qwen4 ChatML serving hardening (`Niko1221/Strata#9245/#9256` MIT, `jesdga95/basalt#2219/#2207`
    MIT — Issue `#714`): clean-room self-audit suppressing premature `<|endoftext|>` (`248_044`)
    termination inside `<think>`, propagating HTTP SSE client-disconnect cancellation into
    `qwen4_scheduler` with `ReasoningBudgetGuard` wiring, tracking backtick/quote parity in
    `ThinkTagStreamParser` for symmetric `` `code`</think>`answer` `` boundaries, and clamping
    BPE-respelled `max_new` to `max_ctx - eff.len()` to preserve prefix cache hits; zero external
    code copied.
  - FORESPARK zero-floor bucket-aware joint per-slot draft allocation, `0-TV` High-`M` Dirac
    Suffix scaling (`64..160`), and `0-TV` EMA confidence-gated `draft_temp_cap`
    (`ashhart/TensorFold#7468/#7467` Apache-2.0, `kindlingai/tessera#2848/#2850` MIT —
    Issue `#715`): clean-room Rust & Lean 4 implementation in `spec_curvek.rs`,
    `qwen38_suffix_drafter.rs`, `spec_sampling.rs`, and `SpecVerify.lean`; zero external code copied.
  - `PromptParkPool` Pop-Before-Park alternating-session reuse ordering
    (`satellitedown/inkling-2-mini-abliterated-ingine` PR `#10`, Apache-2.0 License — Issue `#728`):
    clean-room zero-copy `take_longest_prefix_respelled_matching` pop before evicted-slot park,
    preventing mutual eviction whenever `max(size(A), size(B)) <= budget < size(A) + size(B)`;
    zero external code copied.
  - Muse-Glimmer ATEM omitted `<atem:invoke>` opener & bare `<atem:invoke>` streaming recovery
    (`Niko1221/Strata#11818` MIT License, `ashhart/TensorFold#12036` Apache-2.0 License — Issue `#1545`):
    clean-room conceptual problem identification; Lean 4 `LowRustIR` guards and Rust ATEM decoder
    implemented from scratch in `HardeningAudit1545_1546.lean` and `channel_dialects.rs`; zero
    external code copied.
  - Qwen3.8 sampled speculative decoding proposal-only width gating (`jesdga95/basalt#4933`,
    MIT License — Issue `#1546`): clean-room conceptual problem identification; Lean 4 `0-TV`
    width-independence proofs and `proposal_only_max_prob` gating implemented from scratch in
    `HardeningAudit1545_1546.lean`, `spec_sampling.rs`, and `qwen38_mtp.rs`; zero external code copied.
  - Inkling-2-Mini NamedFunction post-thinking forced-prefix batched verify & fractional prefill
    DFlash-2 8-row block skip (`jesdga95/basalt#4590` MIT, `Niko1221/Strata#9244` MIT,
    `vllm-project/vllm#15490` Apache-2.0, `sgl-project/sglang#42401` Apache-2.0, and
    *Grammar-as-a-Drafter* `arXiv:2611.28349` — Issues `#1540`, `#1541`): clean-room Lean 4
    `LowRustIR` proofs (`Inkling2ForcedPrefixAndFracPrefill1540_1541.lean`) with Blackwell
    `no_normal_contender` + `MAX_SPEC_TOKENS (8)` MoE Coupon-Collector protection and 8-row
    aligned fractional skip + remaining-window disconnect retry guard implemented from scratch in
    `inkling2_gpu/{decode,multiseq}.rs` and `serve_batch.rs`; zero external code copied.
  - Muse-Glimmer-1.5 live dual-ring exact-match rewind & 64-row post-branch SWA checkpoint block
    sharing (`jesdga95/basalt#4688`/`#4303` MIT, `Niko1221/Strata#11759` MIT,
    `vllm-project/vllm#67547`/`#73881` Apache-2.0, `sgl-project/sglang#61353`/`#56034` Apache-2.0,
    *Marconi* `arXiv:2411.19379`, *PagedAttention* `arXiv:2309.06180`, *CacheGen* `arXiv:2310.07240`
    — Issues `#1548`, `#1549`): clean-room Lean 4 modular non-overlap & 64-row block partition proofs
    (`MuseGlimmerSwaLiveExactAndBlockShare1548_1549.lean`), flat-batch parallel `ExpPack`, monotonic
    `Ht`/`Hd` high-water tracking, and immutable `Arc<Vec<u8>>` 64-row block sharing implemented
    from scratch in `exppack.rs`, `swa_checkpoints.rs`, `blocks/swa_gqa_dense_nvfp4/`, and
    `serve_muse_glimmer.rs`; zero external code copied.
    preservation across `StickySlotTable`, `GdnPromptEndStore`, and `PromptParkPool`; zero external
    code copied.
  - Live incremental OpenAI SSE `delta.tool_calls` streaming (`Niko1221/Strata#11990`,
    `MIT License` — Issue `#1583`): clean-room Lean 4 protocol & fail-closed finish-reason proofs
    (`IncrementalToolStream1583.lean`) and shared `AtemLiveToolStreamer` / `JsonLiveToolStreamer`
    wired into `serving/{mod,http_server,channel_dialects}.rs`, `serve_nemochonk.rs`, and
    `serve_batch.rs`; zero external code copied.
  - Pure-prefill `Muse-Glimmer-1.5` park provenance invariant & `UnifiedPrefixParkPool`
    superseded-before-LRU drop (`ashhart/TensorFold#12252` Apache-2.0, `jesdga95/basalt#5072`
    MIT — Issue `#1582`): clean-room Lean 4 proofs & `LowRustIR` (`PrefixParkPurity1582.lean`)
    wired into `prefix_park.rs`, `swa_gqa_dense_nvfp4/{mod,dflash2_nvfp4}.rs`, and
    `serve_muse_glimmer.rs`; zero external code copied.
  - Qwen4-35B-A3B exact `0-ULP` two-pass `INT8-g16` decode QSA block selector (`160 B/block`,
    `-37.5%` QSA indexer GPU VRAM with `DEVICEMAP` FP16 rescore) (`jesdga95/basalt#4963`,
    `MIT License` — Issue `#1567`): clean-room Lean 4 soundness & fail-closed fallback proofs
    (`QsaInt8ExactSelect1567.lean`), 5 chunk-64 `cp.async.cg.16` + 1 KiB flat-histogram Blackwell
    `sm_120a`/`sm_121a` kernels (`qsa_index_nvfp4_sm120.cuh`), and reusable 1-layer prefill DMA
    staging + pinned host-mapped `idx_block_k` (`cuda_ffi.rs`, `blocks/gdn_qsa_moe/`); zero
    external code copied.
  - Multi-slot `--kv nvfp4` QSA parallel KV resolve & Blackwell PDL (`griddepcontrol`) decode/verify
    pipeline chaining (`jesdga95/basalt` `cc48d62c` / `a4851c19`, MIT License — Issue `#686`):
    clean-room PDL chaining across all 8 multi-slot QSA decode/verify kernels (`norm_rope_kv_write`
    → `idx_prep` → `score_blocks` → `select_top512` → `attn_decode` → `attn_reduce`); zero external
    code copied.
  - SM-saturation (`ob >= sm_count => split_k = 1`) Skip-Split-K guard (`kindlingai/tessera#2813`
    `a35c2630`, `Apache-2.0 License` — Issue `#687`): clean-room `ob >= sm_count` guard in
    `qwen4_gpu/prefill.rs` (`16K` Cold Prefill `+0.12%`, `4/5` ABBA wins, `0-ULP`); Track 1
    (`tessera#2818` 2× BF16 GEMV unroll) audited on `sm_120a` (`q4_bf16_gemv_b8` hit 64-reg spill
    ceiling, `q4_bf16_gemv_c4` `-0.02%` neutral) and auto-reverted per Gate 4 ABBA discipline;
    zero external code copied.
  - `PromptParkPool` DFlash 2 KV ring persistence & fail-closed prefix/cancel boundary audit
    (`ashhart/TensorFold#7455` Apache-2.0, `kindlingai/tessera#2829` MIT — Issue `#694`):
    clean-room bounded active-ring serialization (`Q4DF2R01`, `<= 2048` rows) with fail-closed
    `lo = target_pos` clamping on any mismatch or cancelled-prefix reuse; zero external code copied.
  - Parallel `tool_call_id` out-of-order response canonical alignment
    (`ashhart/TensorFold#8152`, `Apache-2.0 License` — Issue `#930`): clean-room self-audit
    extracting optional per-message `"tool_call_id"` in `parse_openai_generation_request` and
    reordering contiguous bijective parallel `role: "tool"` response groups into assistant
    `tool_calls` declaration order with fail-closed preservation and Lean 4 formal bijection
    proofs (`ServingAndPrompt.lean::align_parallel_tool_group_*_930`); zero external code copied.
  - Model-written Qwen4 `<parameter=...>` spelling cache for Hybrid KV/GDN prefix reuse
    (`Niko1221/Strata#9857`, `MIT License` — Issue `#943`): clean-room bounded
    `WrittenToolCallCache` (`cap <= 4096`, `0 B` overhead when canonical) keyed strictly on
    `(call_id, fn_name, canonical_args)`, preserving non-canonical spellings (`True`, `False`,
    `None`, `+420`, `1.50`, pretty JSON) strictly through `PromptSegment::UntrustedText` with
    `PrefixTokenCache` non-aliasing and Lean 4 formal proofs
    (`ServingAndPrompt.lean::written_call_*_943`); zero external code copied.
  - Server-side bounded `ReasoningHistoryCache` restoring omitted OpenAI history
    `reasoning_content` for Qwen4 multi-turn Hybrid KV/GDN prefix reuse
    (`jesdga95/basalt#3044`, `MIT License` — Issue `#1130`): clean-room bounded LRU cache
    (`cap <= 512`, `REASONING_HISTORY_CACHE_MAX_ENTRIES_SSOT`) keyed by SHA-256 of
    `(prev_msg_canonical_sig, stripped_content, canonical_sorted_tool_calls)` with client
    non-override, explicit opt-out respect, `UntrustedText` isolation, and Lean 4 `LowRustIR`
    proofs (`PrefixAndTokenizer.lean::reasoning_*_1130`); zero external code copied.
  - Cost-aware, reuse-weighted NVMe disk eviction (`Value Eviction`) with persistent `reuse_count`
    and anti-starvation stale tier (`jesdga95/basalt#3040` & `#3011` self-audit, `MIT License` —
    Issue `#1131`): clean-room exact overflow-free integer cross-multiplication comparator
    (`DiskEvictAndPrefixReuse.lean::disk_victim_better_1131_ir`) with Lean 4 irreflexivity,
  - Muse-Glimmer 16 GB BasinKV GPU staging buffer reuse for trailing offloaded layer pinning
    (`Niko1221/Strata#7381` / `#9281` MIT, `jesdga95/basalt#2947` MIT, `vllm-project/vllm#75485`
    Apache-2.0, `sgl-project/sglang#56943` Apache-2.0, and FlexGen `arXiv:2303.06865` / HeadInfer
    `arXiv:2502.12574` — Issue `#1298`): clean-room Rust & Lean 4 implementation in
    `muse_glimmer_gpu/mod.rs` and `MuseGlimmerBasinStageReuse1298.lean`, transferring ownership of
    the single-allocation GPU `basin_stage` buffer after final D2H to hold relocated ping-pong
    weight slots and up to `k <= 3` trailing offloaded layers (`0 B` extra allocation, strict
    event/teardown lifecycle); zero external code copied.
    transitivity, starvation-freedom, and reuse/length monotonicity proofs wired into
    `NvmePrefixCache` and `StreamingDiskParkStore`; zero external code copied.
  - Exact-ID shorter-history RAM park fallback when longest `ExactFp32` snapshot fails `#1032`
    tail-length eligibility (`Niko1221/Strata#9153` MIT, `jesdga95/basalt#1478` MIT,
    `vllm-project/vllm#74489` Apache-2.0, `sgl-project/sglang#53070` Apache-2.0,
    Marconi arXiv:2411.19379 / HiState arXiv:2610.41508 — Issue `#1132`): clean-room shared
    `peek == take` fallback selector (`RamExactFallback1132.lean::should_fallback_shorter_ram_exact_1132_ir`)
    restoring an intact shorter pure-prefill `ExactFp32` snapshot (KV + recurrent state together)
    while leaving rejected longer snapshots untouched for subsequent turns; zero external code copied.
  - Pre-tool-call turn-anchor checkpoint preservation across tool chains & same-bucket turns
    (`jesdga95/basalt` commit `c9dfe786c9` / `#2885` MIT, `Niko1221/Strata#9980` MIT —
    Issue `#1023`): clean-room `is_anchor` protection in `GdnPromptEndStore` and
    `Q4SlotCacheManager` preventing same-512-token-bucket overwrites and global LRU eviction
    of a slot's turn-end anchor across multi-turn tool loops, backed by Lean 4 SSOT proofs and
    `LowRustIR` (`HadamardKvStickySlot.lean::non_anchor_never_overwrites_anchor_same_bucket_1023`,
    `anchor_preserved_on_eviction_when_non_anchor_exists_1023`); zero external code copied.
  - Rust FFI ⇄ PTX kernel launch contract Lean 4 SSOT (`NVIDIA/cuda-rust` / `cuda-oxide` v0.5,
    Apache-2.0 License; *Scaling Verification of Cryptographic Software with Aeneas, Rust, and
    Lean*, `arXiv:2609.15648`, CC BY 4.0 / `microsoft/SymCrypt`, MIT License — Issue `#1029`):
    clean-room `LaunchContractSpec` and overflow-free `validate_cuda_launch_contract` Lean 4
    `LowRustIR` guard wired into `cuda_ffi.rs` / `qwen4_gpu/mod.rs` plus PTX metadata cross-audit
    in `tools/audit_ptx_lean.py`; zero external code copied.
  - Inter-CTA output-tile disjointness (no output-block revisit) & panic-free `DeviceBuf` DMA
    range Lean 4 SSOT (**LePallas**, Tianle Liu et al., `arXiv:2612.14168`, CC BY 4.0;
    **Aegis / EasyProver**, Debargha Ganguly et al., `arXiv:2610.38174`, CC BY 4.0;
    **Kani**, `model-checking/kani`, Apache-2.0 License & `arXiv:2607.01504` — Issue `#1092`):
    clean-room `PtxOutputTileDma1092.lean` (`validate_output_tile_partition` &
    `validate_device_copy_range` `LowRustIR` guards), panic-free `DeviceBuf` DMA wiring in
    `cuda_ffi.rs`, and PTX `@output_tile_partition` + `%ctaid` static audit in
    `tools/audit_ptx_lean.py`; zero external code copied.
  - QSA Verify hardware `cvt.rn.f16x2.e2m1x2` `--kv nvfp4` unpack, 2-query zero-SMEM dense shared
    KV sweep, and multi-query shared `idx_block_k_fp16` block scorer (`jesdga95/basalt`
    `631600e40a` / `9e0ab9b197` / `641cb6f0d2` / `PR #2179`, MIT License — Issue `#693`):
    clean-room Blackwell adaptation preserving `0-ULP` parity, `STACK: 0`, `LOCAL: 0`, and
    `<= 64 KiB` SMEM/L1 cliff safety; zero external code copied.
  - MoE Combine PDL chaining, next-layer HC Read early preload, 2-stage double-buffered `Q6`/`Q8`
    dense MMA reduction, and `C = 32` small-grid SM-saturation dispatch (`jesdga95/basalt`
    `0d61bea73` / `9724cb601` / `774515b8f` / `354868317`, MIT License — Issue `#741`):
    clean-room Blackwell adaptation wiring PDL across `q4_pf_quant_nvfp4_2term` →
    `q4_vf_moe_nvfp4_down_mxf4_n8` / `q4_pf_moe_nvfp4_down_w4a4_bm64` → `q4_vf_moe_reduce8_shared`
    → `q4_hc_norm4` and `q4_pf_bq_gemm_tc_64x128`, preloading independent buffers prior to
    `griddepcontrol.wait`, cutting `q4_vf_bq_gemm_tc_m16` `small_m` barriers in half via 2-stage
    `sr.m8` (`15,360 B` SMEM, `4 CTAs/SM` in `64 KiB` L1), and routing `pf64_ctas < 64` L2-hot
    matrices to `q4_vf_bq_gemm_tc_m16` (`100% 0-ULP`, `STACK: 0`); zero external code copied.
  - Lone long-prompt `65,536`-row preemption splitting (`min_tail = 16,384` preservation) and
    acyclic half-length pass rule (`2 * len(R) < len(A)`) with per-prompt starvation ceiling for
    yielded long prompts (`jesdga95/basalt` `PR #2330` / `PR #2331`, MIT License — Issue `#773`):
    clean-room scheduler adaptation backed by Lean 4 proofs (`alone_chunk_preserves_min_tail`,
    `yielded_pass_acyclic_progress`) preserving `0%` `<= 64K` Cold Prefill overhead and `100% 0-ULP`
    parity; zero external code copied.
  - **HiDraft** (*HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV*,
    Po-Shen Chen et al., `arXiv:2612.14420`, `2026-12-09` — Issue `#696`): clean-room adaptation
    reusing Qwen4's native Layer-39 QSA Top-512 4-token block selections to asynchronously prefetch
    distant `DFlash 2` KV pages from bounded host DRAM into a `<= 5.0 MiB` VRAM far-page staging
    buffer with `0-ULP` short-context bypass and `100% 0-ULP` target verify invariance; zero
    external code copied.
  - Linux `glibc` `[heap]` RSS reclamation via threshold-gated `malloc_trim(0)` after large
    `PromptParkPool` / `GdnPromptEndStore` evictions (`jesdga95/basalt#2568`, MIT License) and
    in-flight queued-write / open-read disk-budget accounting (`jesdga95/basalt#2581`, MIT License
    — Issue `#830`): clean-room self-audit preserving `#812` zero-trim recycling and verified in
    `HadamardKvStickySlot.lean`; zero external code copied.
  - Direct region-offset host checkpoint transfer (`jesdga95/basalt` `checkpoint_copy_out`, MIT
    License; compared alongside `sgl-project/sglang#56591` and `vllm-project/vllm#70633`,
    Apache-2.0 — Issue `#843`): clean-room direct synchronous `cuMemcpyDtoH_v2` streaming of all
    30 `ExactFp32` GDN recurrent layers directly into reserved `Q4RECP01[16..16+60MiB]` spare
    capacity (`append_uninit_exact_with`), eliminating the temporary `62,914,560 B` (`60 MiB`)
    `ssm_blob` allocation and host-to-host copy with `100% 0-ULP` parity and Lean 4 disjoint
    slice verification; zero external code copied.
  - Oversized conversation direct streaming disk eviction routing & park-mode policy
    (`jesdga95/basalt` `PR #2580`, MIT License — Issue `#846`): clean-room conceptual inspiration
    for separating `PromptParkPool` total-budget impossibility (`PromptParkFit`) from transient
    free capacity, wiring bounded-RAM (`<= 32 MiB`) `StreamingDiskEvictor` directly into
    `Q4SlotCacheManager`, and adding `--prompt-park-mode auto|stream|image` with Lean 4 routing
    & staging-cap proofs; zero external code copied.
  - **KVFetcher/KVCodec** (`arXiv:2602.09725`), **LLM.265/VcLLM** (`arXiv:2407.00467`), and
    **SplitZip** (`arXiv:2605.01708`) (Issue `#803`): evaluated bit-exact `YUV444 + HEVC lossless`
    resting KV swap-out on 9th-gen Blackwell NVENC 13.0 (`NvencKvBijection.lean` formal proofs +
    `bench_nvenc_kv_ceilings_803` + `docs/benchmarks/nvenc_lossless_kv_803_20261214.{md,json}`);
    withdrawn per Ceilings-First `< 1.50×` rule after confirming `0.78×–0.93×` expansion on real
    `Qwen4-35B-A3B` FP16/BF16 KV; zero external code copied.
  - **TYPEPULSE** (Hung-Mao Chen et al., `arXiv:2502.03271`, 2025) and **A Rust-to-Lean
    Verification Pipeline with AI Provers** (Natalia Klaus et al., `arXiv:2605.30106`, 2026 —
    Issue `#899`): clean-room conceptual reference distinguishing field alignment from field-offset
    layout and explicitly scoping extracted ABI boundaries (`CUmemLocation`, `CUmemAllocationProp`,
    `CUmemAccessDesc` in `VramAdmission.lean` + `cuda_ffi.rs::vmm_cow_abi_and_granule_math_808`);
    zero external code copied.
  - Per-slot logit mask isolation (`forbid_thinking`, `AllowBitset`, and masked `CertHead`
    dispatch in shared Qwen4 decode/verify windows; `jesdga95/basalt#2671` / `#2670`, MIT License —
    Issue `#897`): clean-room self-audit extending LeanSonic's `#806`/`#809` per-slot mask
    isolation to `Qwen4GpuEngine` (`slot_masks_897.rs`), `multiseq.rs`, `multiseq_verify.rs`, and
    `serve_qwen4.rs` with zero-overhead unmasked fast path (`0 B` extra VRAM, `0-ULP`) and Lean 4
    non-interference proofs (`ServingAndPrompt.lean`, `CertifiedHead.lean`); zero external code
    copied.
  - Solo `DFlash2` PLE anchor async prefetch overlap & `SsdWorkerPool` parallel verify window
    gather (`jesdga95/basalt#2655`, MIT License — Issue `#898`): clean-room adaptation pairing
    non-blocking 16-row `EngramSsdStore` anchor prefetch during GPU `DFlash2` drafting with
    parallel `gather_verify_window_with_anchor_f32` in `qwen4_mtp.rs::verify_spec_tree_tokens`,
    backed by Lean 4 ticket state-machine proofs (`EngramPrefetch.lean`); zero external code
    copied.
  - Stateful `SuffixCursor` O(1) source-position continuation across duplicate n-grams and
    `> 32K` long-context spans (`jesdga95/basalt#2682`, MIT License — Issue `#912`): clean-room
    adaptation adding idempotent `peek` + commit-driven cursor advancement to
    `qwen38_suffix_drafter::SuffixDrafter` and per-slot `Q4SlotSuffixBank` (`spec_curvek.rs` /
    `qwen4_mtp.rs`), backed by Lean 4 bounds & `0-ULP` equivalence proofs (`SpecVerify.lean`);
    zero external code copied.
  - Fail-closed RFC 8259 non-finite JSON float (`1e400` -> `Inf`) rejection at JSON parse, OpenAI
    HTTP request validation, and JSON value serialization boundaries (`jesdga95/basalt#5561`,
    `MIT License` — Issue `#1718`): clean-room Lean 4 `LowRustIR` `json_float_admissible_1718_ir`
    proof (`HardeningAndSsot34_1717_1718_1721.lean`) and shared Rust checks in `config.rs`,
    `opt_strategy.rs`, `serving/mod.rs`, and `gguf_tokenizer.rs`; zero external code copied.

## Tessera (`kindlingai/tessera`)

- **Project:** Tessera (`kindlingai/tessera`)
- **License:** Apache-2.0 License
- **Ideas we learned from:**
  - Multi-turn turn-boundary Prefix Token Cache (`tessera#2690` / `bfe5c919`, `Apache-2.0 License` —
    Issue `#628`): clean-room architectural inspiration for bounded LRU caching of tokenized
    turn prefixes on hard `<|im_end|>\n` boundaries to eliminate `16K–128K` CPU re-tokenization
    TTFT overhead while guaranteeing `100%` exact token-ID identity; zero external code copied.
  - GDN `no_spare` linear verify + Q-less commit CTA coarsening & wave-tail audit (`tessera#2693` /
    `tessera#2694`, `Apache-2.0 License` — Issue `#627`): clean-room inspiration for coarsening
    `q4_gdn_verify_8col` (`512 -> 256` CTAs, `16.5 -> 9.8 KiB` SMEM, `4 CTAs/SM` single-wave across
    Blackwell SKUs, `no_spare` linear fast path with zero `s_fork` registers and `s_v` SMEM preload)
    and `q4_rb_gdn_ssm_all` (`512 -> 64` CTAs/layer, `8x` coarsened Q-less commit with `s_v` SMEM
    preload, `-29.0%` commit kernel time, `5/5` ABBA `+0.65%` `C=1 DFlash2`, `0-ULP`); zero external
    code copied.
  - Linux `cgroup v2` / `v1` container memory limit enforcement (`tessera#2746` / `8671a46a`,
    `Apache-2.0 License` — Issue `#664`): clean-room self-audit clamping `/proc/meminfo`
    `MemAvailable` by `min(MemAvailable, cgroup_available)` so containerized runs fail closed
    without OOM-Kill; zero external code copied.
  - QSA `head_dim = 256` packed 8-bit `V` SMEM (`8 KiB`) + direct `ldmatrix.x4.trans` register
    deinterleaving (`tessera#2734` / `4ca7e5c7`, `Apache-2.0 License` — Issue `#662`): clean-room
    architectural inspiration eliminating `sV_f16` (`-8,192 B` SMEM, `REG: 166 -> 128`,
    `3 -> 4 CTAs/SM`, `5/5` ABBA `+2.65%` `16K` / `+2.97%` `64K` Cold Prefill); zero external
    code copied.
  - 4-stream HC `pre_norm` 128-bit `uint4` vectorization + half-warp `quant128` + double-buffered
    `sm[2][4][8]` (`tessera#2741` / `4b0fa6bb`, `Apache-2.0 License` — Issue `#663`): clean-room
    architectural inspiration adapted to `Qwen4-35B-A3B` low-rank Hyper-Connections (`REG: 64`,
    `STACK: 0`, `4 CTAs/SM`, `5/5` ABBA `16K` `INT8` Cold Prefill `25,285.3 tok/s`, peak
    `25,395.2 tok/s`); zero external code copied.
  - Multi-span forced-continuation speculative draft cursor alignment (`kindlingai/tessera#3325`,
    `MIT License` — Issue `#942`): clean-room `CompiledGrammar::walk_forced_spec_drafts` planner
    advancing the draft cursor `di += span.len()` across matching deterministic forced spans
    (excluding forced tokens from `CurveK`/`DraftPolicy`), backed by Lean 4 formal proofs
    (`GrammarBitset.lean::walk_forced_drafts_*_942`) and live `Qwen4BatchServingBackend`
    `response_format` guided speculative verification (`0 B` extra VRAM, `0-ULP` exact); zero
    external code copied.
  - Q-Tiled Register-Q QSA Indexer (`tessera#2935`), 64-element/warp register bitonic sort
    (`tessera#2944`), and Multi-Query Sparse QSA Verify / `BK=64` Dense Prefill evaluation
    (`tessera#2937` / `tessera#2942`, MIT License — Issue `#748`): clean-room Blackwell `sm_120a`/`sm_121a`
    adaptation yielding `BM=32` Register-Q 2-stage `cp.async.cg` `q4_pf_qsa_score_blocks_tc`
    (`0 B` `sA`, `3 CTAs/SM`, `100% 0-ULP`, `-26.4%` kernel time on `64K` prefill) and `3 CTAs/SM`
    2-pass zero-3rd-read + 64-elem/warp register bitonic `q4_pf_qsa_select_top512_fast` (`-9.1%`
    kernel time on `64K` prefill, plus Pass-1 `aligned4` fix); scalar 2q Sparse Verify audited
    and reverted per Gate-4 ABBA; zero external code copied.
  - Shared `SharedGrammarVocab` special/control/EOS token exclusion across Tekken (`Mistral-5-Nano`)
    and GGUF (`Dory2.0-4B`) structured-output grammar indexing (`kindlingai/tessera#5218`,
    `MIT License` — Issue `#1718`): clean-room Lean 4 `LowRustIR` `grammar_token_admissible_1718_ir`
    proof (`HardeningAndSsot34_1717_1718_1721.lean`) and unified
    `SharedGrammarVocab::from_vocab_with_special_mask` constructor in `grammar.rs`; zero external
    code copied.

## Strata

- **Project:** Strata
- **URL:** https://github.com/Niko1221/Strata
- **License:** MIT License — Copyright (c) 2026 Niko1221 and the Strata contributors
- **Ideas we learned from (clean-room self-audit, zero external code copied):**
  - `TCP_NODELAY` on OpenAI SSE `TcpStream` connections and single-buffer coalescing of terminal
    SSE frames (`finish` + optional `usage` + `data: [DONE]\n\n`) (`Strata#9105`, `MIT License` —
    Issue `#654`): eliminates Nagle + delayed-ACK tail latency on non-loopback links while
    preserving exact `SseProtocolGuard` automaton transitions.
  - Per-thread CUDA ABI stack limit reduction via `cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 256)`
    (`Strata#9092`, `MIT License` — Issue `#655`): reclaims `+100–220 MiB` of driver-reserved VRAM
    at `0-ULP` across Blackwell GPUs where all kernels enforce `LOCAL: 0` / `STACK: 0`.
  - Coalesced, inward page-aligned `POSIX_FADV_DONTNEED` OS page-cache eviction for VRAM-resident
    safetensors weights after GPU upload (`Strata#9093`, `MIT License`, clean-room adapted from MIT
    `PcificLtd/perence` — Issue `#655`): reclaims `15–26+ GiB` of Host OS page cache in `< 2 ms`
    without touching boundary pages shared with Host-resident/spilled tensors.
  - Lossless `0-ULP` Top-`K` (`1 <= K <= 64`) two-stage Cauchy-Schwarz certified proxy LM head
    pruning (`Strata#9624` by `@chenwainuo`, `MIT License` — Issue `#816`): conceptual inspiration
    for Pigeonhole-principle `K`-th exact seed lower-bound cutoff and suspect compaction for
    sampling and speculative verification, clean-room reimplemented on LeanSonic's `NVFP4`
    (`mxf4nvf4`) proxy and formally verified in `spec/LeanSonic/Proofs/CertifiedHead.lean`; zero
    external code copied.
  - Non-blocking RAM admission drain-gate contract for future asynchronous NVMe snapshot writers
    (`Niko1221/Strata#9664` / `PR #9668`, `MIT License` — Issue `#830`): clean-room self-audit
    accounting for pending async writer release bytes before rejecting snapshots on host RAM
    pressure, verified in `HadamardKvStickySlot.lean`; zero external code copied.

## TensorFold (`ashhart/TensorFold`)

- **Audit (`ashhart/TensorFold#8071`, Apache-2.0 License — Issue `#913`)**: clean-room self-audit
  of `CapturedGraphExec::drop` (`cuda_ffi.rs`), adding pre-`cuGraphExecDestroy`
  `cuStreamSynchronize(compute_stream)` (zero hot-path `replay()` overhead) backed by Lean 4
  lifecycle proofs (`PtxKernelSafety.lean`) and `compute-sanitizer --tool memcheck --padding 65536`
  stress testing; zero external code copied.

- **Project:** TensorFold (`ashhart/TensorFold`)
- **License:** Apache-2.0 License
- **Ideas we learned from (clean-room self-audit, zero external code copied):**
  - Pre-stream `context_length_exceeded` validation returning `HTTP 400 Bad Request` +
    `"code":"context_length_exceeded"` strictly before emitting `HTTP/1.1 200 OK` SSE headers
    (`TensorFold#7279`, `Apache-2.0 License` — Issue `#654`): ensures OpenAI-compatible agents
    can trigger automatic context compaction on `stream: true` requests.
- **Ideas we learned from:**
  - a compact multilingual + code MTP draft-vocabulary design
  - documentation and architecture of multi-step hybrid speculative decoding
    (`SuffixDrafter` + `MTP K=3` + `DraftPolicy`)
  - elastic batch slot VRAM slab borrowing (`PR #7180`, MIT License — Issue `#379`): preserving
    `100%` `ExpertCache` residency at `C = 1` while dynamically borrowing slabs for `C = 2..12`
  - 2-bit lightweight PLE / Engram packing (`PR #6615`, MIT License — Issue `#390`): group-quantized
    2-bit PLE table design cutting 28–30 GiB PLE storage below half for 64 GB RAM residency
  - decode-boundary cooperative VRAM resize (`Issue #7615`, MIT License — Issue `#391`): sub-10ms
    token-boundary pause/resize/resume (`BPAUSE`) avoiding multi-minute decode blocks during
    `/v1/vram` cooperative VRAM shrinking and expansion
  - Host-RAM Prompt/Recurrent State Parking across compaction warm-up and interleaved requests
    (`Issue #7620`, MIT License — Issue `#398`): bounded LRU Host-RAM snapshot parking with
    PCIe-vs-prefill cost bypass and `0-ULP` state restoration on single-slot GPUs
  - content-addressed block-hash chained NVMe persistent prefix caching (`Issue #7648`,
    `PR #7659` / `PR #7661`, MIT License — Issue `#455`): `O(L / B)` block-hash chain prefix
    indexing, 1 MiB deduplicated NVMe segments across conversation extensions/forks, and
    reference-counted disk-budget GC (alongside `zellige-ai/basinkv` `OKVP1`, Apache-2.0 License)
  - black-box `nsys` phase-telemetry comparison (`v0.2.22` / `v0.2.23`, MIT License — Issues `#411`,
    `#412`, `#413`, `#418`, `#419`, `#420`): identifying coalesced shared-memory staging for routed
    MoE speculative verify, active-expert pre-unpacked `INT8` Tensor Core wide prefill, `W = 16`
    speculative verify + tail-only sliding-window `DFlash 2` prefill, and sub-millisecond MTP
    attention + batched KV-only verify extend
  - high-concurrency batched `DFlash 2` drafting & bucketed CUDA Graph continuous batching
    (`v0.7.0` / `v0.7.1`, MIT License — Issue `#531`): clean-room architectural inspiration for
    single-weight-read batched `C = 2..32` `DFlash 2` drafting and wide-batch (`B <= 256`) `0-ULP`
    speculative verification with bucketed CUDA Graphs; zero external code copied.
  - **Weaver (`arXiv:2607.06763`, Oda et al., "Trees from Marginals: Autoregressive Drafting with
    Factorized Priors" — Issue `#532`)**: clean-room conceptual inspiration for rollback-free GDN
    tree verification ordering (main chain placed last for `O(1)` dual-parity pointer swap) and
    training-free parent-conditioned multi-branch tree construction (`DFlash 2` marginals + context
    suffix n-gram + native 1-layer `MTP`); zero external code or weights copied.
  - **TAPS (`arXiv:2606.00487`, "TAPS: Target-Aware Prefix Tree Selection for Diffusion-Drafted
    Speculative Decoding" — Issue `#533`)**: clean-room conceptual inspiration for prefix-conditioned
    survival probability tree pruning unified with `CurveKCostModel` and discrete pre-captured CUDA
    Graph bucket constraints; zero external code copied.
  - **Bevy (`arXiv:2611.04794`, Yu et al., "Accelerating Offloading-Based MoE Inference by
    Interleaving Concurrent Requests" — Issue `#534`)**: clean-room conceptual inspiration for
    layer-wise ready-first runahead wave scheduling and per-layer VRAM expert caching overlapped
    with asynchronous PCIe `h2d_stream` bulk DMA on 16 GB Spill tiers; zero external code copied.
  - sticky `</think>` stream-parser boundary edge-case awareness (`commit a16119dac5`, `EMPTY-0229`,
    MIT License — Issue `#585`): clean-room hardening of `ThinkTagStreamParser` so sticky suffixes
    immediately following `</think>` (e.g. `` </think>```python ``, `</think>"answer"`,
    chunk-split tags) never drop content or produce empty responses; zero external code copied.

## Quasar

- **Project:** Quasar
- **URL:** https://github.com/Lesilva/quasar
- **License:** Apache-2.0 License
- **Ideas we learned from:**
  - `CLOCK-2` (2-bit Second-Chance) dynamic FR-Spec vocabulary ring replacement, `Qwen3.8-Flash-Next`
    `chunk = 4096` prefill evaluation, and GDN Prompt-End state checkpointing (`v0.19.10` /
    `314b87b2`, Apache-2.0 License — Issue `#613`): clean-room conceptual inspiration; zero external
    code copied.

## Frankengine

- **Project:** Frankengine
- **URL:** https://github.com/Alexintosh/Frankengine
- **License:** Apache License 2.0
- **Ideas we learned from:**
  - outward-rounded Cauchy-Schwarz certified proxy greedy LM head (`CERT_HEAD`): screening the
    full vocabulary with a lower-bit Tensor Core proxy dot product, seeding an exact cutoff
    around the proxy winner, and verifying only the surviving suspect rows so greedy `(score,
    token_id)` output matches the exact head bit-for-bit (`0-ULP`)
  - routed MoE decode and `M = 1..8` speculative-verify bandwidth hygiene: streaming expert weight
    loads with `L1::no_allocate` + `L2::evict_first` cache policies, `Pre-pdl_wait` (`ACQBULK`)
    immutable weight prefetching from router-committed expert IDs, and zero-atomic fused
    `W2 + Top-8 + short_conv4` verify epilogues (`0 B` `pair_y` DRAM round-trips, `0-ULP` batch
    invariant)
  - direct Solo-to-Batch prefix migration (`commit c56083f`, Apache License 2.0 — Issue `#391`):
    transferring active `C = 1` KV/recurrent prefix state directly into a Batch slot with zero
    re-prefill tail ITL spike

## TensorFold

- **Project:** TensorFold
- **URL:** https://github.com/ashhart/TensorFold
- **License:** MIT License / Apache License 2.0 (PR `#5602` by `@shantanugoel`, PR `#5640`)
- **Ideas we learned from:**
  - long-context speculative-verify GQA attention (`PR #5640`): staging each KV split tile once
    with `cp.async` across all `B = 2..8` speculative verify rows while keeping per-warp online
  - loopback-only admin route hardening (`PR #5946` / `#5942`, Apache License 2.0 — Issue `#421`):
    fail-closed TCP `peer_addr().ip().is_loopback()` enforcement before reading request bodies on
    privileged VRAM control endpoints (`POST /v1/vram`)
  - bounded `256 MiB` Direct-I/O row cache (`PR #5783`, Apache License 2.0 — Issue `#390`):
    fixed-budget LRU row cache preventing OS page-cache thrashing on low-RAM (`<= 32 GiB`) hosts

## Tessera

- **Project:** Tessera
- **URL:** https://github.com/kindlingai/tessera
- **License:** MIT License
- **Ideas we learned from:**
  - parallel `pread` Host PLE gather + double-buffered async next-chunk prefetch (`PR #1467`, MIT
    License — Issue `#390`): lock-free multi-threaded `pread` / slice gathering overlapped with
    GPU chunk execution and deterministic epoch cancellation safety (`0-ULP`)
    softmax statistics `(m, l, o)` inside registers (`0` inner-loop SMEM softmax exchanges, `2
    CTAs/SM`, `0-ULP` parity with solo decode)
  - work-item grouped MoE prefill and K-sliced SMEM weight amortization (`PR #5602` by
    `@shantanugoel`): decomposing active expert ranges into flat work-items, running outer K-slices
    over shared-memory input tiles so cold/spilled expert weights are decoded once across up to 64
    routed rows (`1x` PCIe read), and preserving `0-ULP` parity with solo decode via K-sliced SMEM

## fngine

- **Project:** fngine
- **URL:** https://github.com/satellitedown/fngine
- **License:** Apache License 2.0 (commit `eb18deb`)
- **Ideas we learned from:**
  - temperature-sampling probabilistic MTP drafting (`d ~ q`) paired with exact Leviathan
    rejection verification (`u * q(d) < p(d)`) and residual resampling `max(0, p - q)`
  - replacing independent per-width cycle-time averages with a single monotone parametric
    cycle-time model + `0.4%` throughput-budget `+1` depth exploration probe to eliminate
    censored-bandit narrow-width lock-in

## tessera

- **Project:** tessera
- **URL:** https://github.com/kindlingai/tessera
- **License:** MIT License (PRs `#1230`, `#1260`)
- **Ideas we learned from:**
  - generation-context mode hysteresis (`Prose` vs `Structured` code/JSON) to suppress drafter
    switching chatter in agentic tool-calling and code-generation workloads
  - PLE / Engram `9`-token boundary history seeding (`PR #1247`) for `0-ULP` multi-turn prefix
    cache reuse on stateful PLE models
  - cross-architecture PTX guard self-audit trigger (`Issue #1396`, MIT License): guarding
    `sm_89+` `cvt.rn.satfinite.e4m3x2.f32`, `sm_90+` `bf16x2` arithmetic, and `sm_120a`
    `mxf8f6f4` instructions so Ampere (`sm_86`) and Ada (`sm_89`) NVRTC/nvcc builds succeed cleanly
  - harmonic-mean multi-slot speculative draft allocation (`PR #1393`, MIT License — Issue `#367`):
    maximizing harmonic mean throughput `C / (T_step(M) * ∑ 1/e_i(k_i))` to prevent slow-stream
    starvation in heterogeneous code+prose batches while remaining equivalent to solo at `C = 1`
  - CUDA 13 `ptxas` `cp.async.L2::cache_hint` odd Uniform Register (`desc[UR1]`) mis-allocation
    hazard (`PR #1438`, MIT License — Issue `#378`): preventing `CUDA_ERROR_ILLEGAL_INSTRUCTION`
    (`715`) on Hopper/Blackwell (`sm_90+`) by eliding `L2::cache_hint` on `cp.async` and adding
    static SASS odd-UR verification

## Issue #334 (Hadamard NVFP4 KV & Multi-Turn Sticky Slots)

- **Basalt (`PR #675`, MIT):** 256-point Walsh-Hadamard rotated `NVFP4` (`E2M1 + E4M3/16`) QSA KV
  cache (`576 B/tok`, `-45.5%` VRAM vs Group-32 INT8)
- **Strata (`Issue #4450`, MIT) & TensorFold (`PR #5681`, Apache-2.0):** zero-copy in-place
  `IdleCached` sticky-slot LRU pinning avoiding host KV copy thrashing across alternating sessions

## Issue #333 (`leansonic serve` Channel Boundary & `enable_thinking=false` Hardening)

- **ingine (`satellitedown/inkling-2-mini-abliterated-ingine`, Apache-2.0 — Issue `#4` / PRs `#5`, `#6`):**
  problem-identification insight for `enable_thinking=false` prompt contradiction and multi-block
  `<|content_text|>` silent `{...}{...}` concatenation edge cases

## Issue #354 (Inter-Layer Router Branch Prediction & CPU L2/L3 `pool-warm` Prefetch)

- **Strata (`Niko1221/Strata`, MIT License — PR `#3907` / Issue `#5711`):**
  next-layer expert prediction and PCIe-contention-free CPU worker-pool L2/L3 cache warm-up (`--pool-warm`)
- **Basalt (`jesdga95/basalt`, MIT License — PR `#101`):**
  Top-3 predicted cold-expert prefetching with `4 KiB`-granularity Doorbell immediate abort
- **Academic background:** ProMoE / Pre-gated MoE / MoE-Infinity / SP-MoE

## Issues #352 & #348 (OpenAI SSE `stream_options`, Cancel Checkpoint, Reasoning Budget & `tool_choice: "none"`)

- **Frankengine (`Alexintosh/Frankengine`, Apache-2.0 — Issue `#4`):**
  OpenAI SSE `stream_options` (`include_usage` / `continuous_usage_stats`) accurate token accounting under multi-token speculative chunks
- **Basalt (`jesdga95/basalt`, MIT License — PR `#1020`, PR `#443`):**
  cancel-safe partial Prefill checkpoint retention into `IdleCached` Sticky Slots (`#1020`) and graceful reasoning-budget closing to suppress runaway tool calls (`#443`)
- **Strata (`Niko1221/Strata`, MIT License — PR `#7546`):**
  prefix-cache-preserving `tool_choice: "none"` by keeping `tools` in the prompt and masking tool-call opener tokens at sampling/argmax

## Issues #326 & #347 (Chunked Prefill Decode-Window Yielding & MoE Coupon-Collector Adaptive Spec Allocation)

- **Basalt (`jesdga95/basalt`, MIT License — PR `#992`):**
  interleaving active Decode/Verify windows at Chunked Prefill boundaries to eliminate multi-second Head-of-Line ITL freezes (`0-ULP`)
- **tessera (`kindlingai/tessera`, MIT License — PR `#1191`, PR `#1326`):**
  MoE Coupon-Collector adaptive multi-slot speculative draft-length allocation (`C >= 2`) and startup Verify/Draft/Prefill warm-up

## Where the ideas landed in LeanSonic

| LeanSonic component | Inspired by | Status |
| :--- | :--- | :--- |
| `crates/leansonic-core/src/qwen38_suffix_drafter.rs` — `SuffixDrafter`. It uses pure Rust `std` with no VRAM: hash indices for 8-, 4- and 3-grams over the prompt and history, rejects collisions by comparing tokens, and drafts up to 7 tokens. | Basalt, Strata | Implemented (#297, part C) |
| `crates/leansonic-core/src/qwen38_suffix_drafter.rs` — `DraftPolicy`. Each cycle it picks the draft source (suffix vs MTP, depth `1..7` since #306) and length to maximise expected tokens per millisecond, using online EMAs of acceptance and measured cycle time. | Basalt, Strata | Implemented (#297 part C, #306) |
| `crates/leansonic-core/src/qwen38_mtp.rs` — `spec_decode_tokens_auto`, the hybrid suffix + MTP draft/verify loop behind `--spec auto` | Basalt, Strata | Implemented (#297, part C) |
| `kernels/qwen38_mtp_sm120.cu` `q38_mtp_argmax_conf` + `DraftPolicy` confidence gate — the MTP draft's top-1 softmax probability (one online-softmax pass) decides, through running per-confidence-bucket hit rates, whether each further MTP draft is worth verifying (a `min_p`-style early stop), letting confident chains run to the full `W = 8` window | Basalt, Strata | Implemented (#306, Step 1) |
| `SuffixDrafter::propose_after` lookup chain — copied tokens that continue an MTP draft are appended to the same verify window while they raise the expected rate | Basalt, Strata | Implemented (#306, Step 1) |
| `spec_prefill_prompt` on the wide Tensor Core prompt path (#302) with verify checkpoints reserved first, so `--spec` prompts are processed in the same chunks as `--spec 0` | Basalt, Strata | Implemented (#306, Step 1) |
| `crates/leansonic-core/src/qwen38_engram.rs` & `kernels/qwen38_engram_sm120.cu` — Tiered GPU VRAM + CUDA Pinned/Locked Host RAM (`DEVICEMAP`) Engram placement, direct GPU `Q38TILE4`/`Planes` gather (~6.8x lower PCIe traffic, 0 B from VRAM), and dedicated `ple_stream` Layer-0 asynchronous fork-join overlap (captured natively in CUDA Graphs & zero-stall chunked prefill) | Basalt, Strata | Implemented (#298) |
| Wide prompt projection, grouped Z24 experts and four-stream Hyper-Connection (prefill) | Basalt, Strata | #296 Wave 1 |
| Fused HC and cross-half residual folding in B=1 decode | Basalt | Implemented (#305) |
| `crates/leansonic-core/src/qwen38_qsa.rs` & `kernels/qwen38_qsa_sm120.cu` — Group-32 affine INT8 QSA KV cache, fixed-grid CUDA-Graph-safe `8,192`-block single-read SMEM Radix Top-512 selector, `12:1` GQA FP16 Tensor Core `66`-Split-KV decode (`B=1` & `T=2..8` 0-ULP), software-pipelined Sparse FlashAttention, and dense-prefix `4`-query-token Sparse FlashAttention (`q38_qsa_attn_sparse4_tc_i8`) | Basalt, Strata | Implemented (#303, #304) |
| `crates/leansonic-core/src/qwen38_mtp.rs` — the MTP drafter's MoE in pinned host RAM in per-expert record layout, with a VRAM hot-expert cache (LRU, at most two admissions per step, filled asynchronously on its own stream) behind the existing record-table mode of the Z24 MoE kernels; all target layers stay in VRAM during `--spec` | Basalt, Strata | Implemented (#306, Step 2) |
| `crates/leansonic-core/src/qwen38_gdn_wy.rs`, `qwen38_prefill.rs` & `kernels/qwen38_gdn_wy_sm120.cu` — 2-CTA/SM Tensor Core Chunkwise-64 WY GDN prefill, `4,096`-row unified-arena wide prefill (`120 MiB` fixed VRAM) with 1-barrier 3-stage Group-64 symmetric `INT8` 2-MMA S32-accumulated Tensor Core dense projections (`q38_prefill_i8_gemm_128` / `64x128`), dense shared-expert decoupling + Zero-Dead-Warp `16-warp_n` (`N=128`) `112`-token double-buffered `K=128` `INT8 × Z24` LPT routed MoE (`q38_moe_prefill_i8_z24_up_tile96` / `down_tile96`, `16` warps/SM, `64 KiB` L1) + 4-quarter L2-resident FP16 partial reduction, register-fused `gr_write_norm_pack_batch` + fused `324`-row HC down/inject + `gr_up_mix_packed64`, parallel PLE conv, register-cached single-read GDN (`B=1` & `T=2..8` 0-ULP), single-snapshot `153 MiB` VRAM state-replay verify checkpoints (`q38_gdn_replay_state_r32`), 2-row 40-warp/SM Q4 GEMV (`r2`), 40-warp/SM L1-resident HC/Router decode, and compact active-expert `T = 2..8` verify CUDA Graphs | Basalt, Strata | Implemented (#304) |
| `crates/leansonic-core/src/qwen38_mtp.rs`, `kernels/qwen38_mtp_sm120.cu` — compact MTP draft head: 32,768 frequency-ranked ids (`data/qwen38_draft_vocab_32k.bin`, profiled from target softmax mass over `data/qwen38_draft_vocab_prompts.txt`) plus up to 32,768 context-token rows, scored by `q38_mtp_q4_gemv_rows` / `q38_mtp_argmax_conf_rows`; the full 248,320-row head runs when the compact confidence is below 0.5. Opt-in via `LEANSONIC_Q38_MTP_VOCAB=32768` | Basalt, Strata | Implemented, off by default (#306, Step 2b) |
| 2-bit proxy MTP head | Basalt | Not yet implemented |
| Multi-row Tensor Core verify for `T = 2..8` and fused QSA decode (part D) | Basalt | Implemented (#303, #304) |
| `crates/leansonic-core/src/certified_head.rs`, `kernels/include/certified_head_sm120.cuh`, `spec/LeanSonic/Proofs/CertifiedHead.lean` — 4-stage `NVFP4` (`mxf4nvf4.m16n8k64`) + outward-rounded Cauchy-Schwarz certified proxy greedy LM head across `Inkling-2-Mini` (`Planar Q8_64`, `softcap = 30`) and `Qwen3.8-Flash-Next` (`Q4_32` & `Q8_32`), with power-of-two channel equilibration, row-exact `__ballot_sync` compaction, CUDA-Graph-safe overflow fallback, and Lean 4 `0-ULP` lowest-index tie-break proofs | Frankengine | Implemented (#315, #329) |
| `crates/leansonic-core/src/inkling2_gpu.rs`, `kernels/inkling2_sm120.cu`, `spec/LeanSonic/Proofs/Ink2MoeDecodeVerify.lean` — Decode & `M = 1..8` Speculative Verify MoE optimization: `L1::no_allocate` + `L2::evict_first` streaming weight loads, `StageMajor` `512B`-coalesced `2-CTA/SM` `verify_gate_up_q8` + direct 2-bit ternary verify, SASS-pinned `Pre-pdl_wait` expert weight preload, and zero-`pair_y` fused `verify_down_conv` (`W2 + Top-8 + short_conv4 + residual`, `0` atomics, `0-ULP` batch invariant) | Frankengine | Implemented (#316) |
| `crates/leansonic-core/src/inkling2_gpu.rs`, `kernels/inkling2_sm120.cu`, `spec/LeanSonic/Proofs/Ink2GqaSingleSweep.lean` — Long-context single-KV-sweep Speculative Verify Global GQA Attention (`ink2_gqa_attn_split_fused_q8_verify`, `_16_2t_verify`, `_verify_i8`): `Grid: (8, fused_g)` double-buffered `cp.async` `1×` KV sweep shared across `B = 2..8` verify tokens, warp-packed register `(m, l)` softmax (`0` inner-loop SMEM softmax exchanges), `2 CTAs/SM` (`<= 64 KiB` SMEM, `64 KiB` L1 preserved), and Lean 4 `0-ULP` ragged-chunk equivalence proofs | TensorFold | Implemented (#325) |
| `crates/leansonic-core/src/{qwen38_gpu.rs,qwen38_prefill.rs,qwen38_mixed.rs,qwen38_gdn_wy.rs}`, `kernels/{qwen38_sm120.cu,qwen38_prefill_sm120.cu,qwen38_gdn_wy_sm120.cu}`, `spec/LeanSonic/Proofs/{Qwen38PrefillTc.lean,Qwen38MixedExperts.lean}` — Qwen3.8 Grouped Z24 MoE optimization: 32-row weight-sharing work-item TC prefill (`q38_moe_build_items_wide`, `q38_moe_prefill_tc_z24_{up,down}_items`), HostPinned single-PCIe-read K-outer spilled MoE + multi-tile cold-expert VRAM staging (`q38_moe_build_spilled_plan_wide`, `q38_moe_stage_spilled_experts`, `q38_moe_prefill_tc_z24_{up,down}_spilled`), `2-CTA/SM` XOR-swizzled K-sliced `0-ULP` grouped SIMT MoE (`q38_moe_{up,down}_grouped_z24`), and `32`-row wide prefill threshold | TensorFold (`@shantanugoel`, PR #5602) | Implemented (#314) |
| `crates/leansonic-core/src/{spec_sampling.rs,inkling2_dflash2.rs,inkling2_gpu.rs}`, `kernels/inkling2_dflash2_sm120.cu`, `spec/LeanSonic/Proofs/SpecVerify.lean` — Zero-buffer single-pass shortlist Leviathan rejection sampling (`df2_lm_head_shortlist_reject_q8`, `df2_shortlist_leviathan_verify`, `0 B` `[M, V]` logit DRAM), 64-bit `__clzll` tail-exact Gumbel-Max sampler (`e^-44` resolution), and `C = 16..64` multi-sequence `BatchDFlash2` expansion with single-sync async slot enqueue and confidence-adaptive `D-cut` | Frankengine (`Alexintosh/Frankengine`, Apache-2.0 License) | Implemented (#317) |
| `kernels/{inkling2_dflash2_sm120.cu,inkling2_sm120.cu,qwen38_sm120.cu}`, `crates/leansonic-core/src/{inkling2_dflash2.rs,inkling2_gpu.rs,qwen38_gpu.rs}`, `spec/LeanSonic/Proofs/SpecVerify.lean` — DFlash 2 GQA `4×8` fused Window Attention (`df2_attn_q8_gqa4x8_{split,merge}`, 32× fewer KV ring reads, fixed 8-split rounding), single-barrier warp-sorted Top-16 (`df2_top16_part`, 17→1 `__syncthreads()`, `0-ULP`), empty-slot `df2_select` guard, and `<= 16 KiB` SMEM 4-row ILP `0-ULP` Router Sweep (`ink2_bf16_router_regx_b`, `q38_bf16_router_512_regx`) | Basalt (`jesdga95/basalt`, MIT — PR #974 by `@xyehya`, PR #970 by `@HyacinthLo`), TensorFold (`ashhart/TensorFold`, Apache-2.0 — PR #5626 by `@joshuaswarren`) | Implemented (#322) |
| `crates/leansonic-core/src/{flist_quant.rs,inkling2_flist.rs}`, `kernels/inkling2_flist_sm120.cu`, `crates/leansonic-cli/src/main.rs`, `spec/LeanSonic/Proofs/FlistQuant.lean` — FLIST quantization (`FWHT-128` × LDLQ error diffusion × Weyl golden-angle `0x61C88647u` 16-bit Open-Start `INT8`-codebook trellis × Shifter `span <= 3` + 2-Step CD scale polish + Data-Free MoE Heat Ranking `0.5 bpw` mixed-bit allocation + deterministic SHA-256 pack converter `leansonic quantize-flist` + Blackwell `sm_120a` `dp4a` fused runtime kernels) | TFQ / TFQ5 (`ashhart/TFQ`, Apache-2.0 License), GPTQ / LDLQ / QuIP# / QTIP, Shifter Quantization (`arXiv:2611.33080`) | Implemented (#342, v1.7.0) |
| `kernels/flist_quant_sm120.cu`, `crates/leansonic-core/src/{flist_quant.rs,flist_quant_gpu.rs}`, `crates/leansonic-cli/src/main.rs`, `spec/LeanSonic/Proofs/FlistQuant.lean` — FLIST HQ Quantization: GPU wide-beam trellis (`flist_quant_trellis_group128_wide`, `--beam 32..128`, `--hq`), opt-in Per-Expert reverse-Cholesky Hessian-LDLQ-H (`--calib` / `collect-calib` with cold-expert fallback), and configurable CD scale polish (`--cd-iters <N>`) with `0%` inference/Cold Load regression | QTIP / LDLQ (Cholesky Hessian error diffusion & trellis quantization), TFQ / TFQ5 (`ashhart/TFQ`, Apache-2.0 License — wide-state Viterbi search & Per-Expert Hessian-LDLQ-H) | Implemented (#436, v1.19.0) |

## inference-optimisation-skill

- **Project:** inference-optimisation-skill
- **URL:** https://github.com/sybil-solutions/inference-optimisation-skill
- **License:** MIT License
- **Ideas we learned from:**
  - ceilings-first hill-climbing discipline, interleaved `ctl / cand / ctl` drift-resistant gating,
    speculative `accepted_len` vs `step_time_ms` decomposition, `cN` wall-clock aggregate accounting,
    and unified-memory/PCIe-AER measurement-trap guardrails (Issue `#423`), formalized cleanly in
    `spec/LeanSonic/Proofs/RooflineLaws.lean` and `.agents/skills/leansonic_contribute/SKILL.md`.

## BasinKV / OasisKV

- **Project:** zellige-ai/basinkv (OasisKV)
- **URL:** https://github.com/zellige-ai/basinkv
- **License:** Apache-2.0 License
- **Ideas we learned from:**
  - `O(1)` bounded-VRAM GPU working-set KV offload (`W = Sinks + Top-K Sparse + Local`, default
    `W = 2,048`), Partial-RoPE / NoPE subspace radius weighting (`alpha = 0.25`) in `SphereIndex`
    (`WHT-INT4` centroid + `(r_rope, r_nope)` radii), zero-VRAM `b + 1` 1-hop successor propagation
    (`score'[b + 1] = max(score[b + 1], nextafter(score[b], -inf))`), and `WHT-INT4` / `INT8`
    bounded Host RAM KV offload (Issue `#422`), implemented cleanly in
    `crates/leansonic-core/src/basin_kv.rs` and formally verified in
    `spec/LeanSonic/Proofs/BasinKv.lean`.

## Looped-Qwen3.8-Flash-Next (`loopedqwen`) & Strata

- **Projects:** `loopedqwen` / `Looped-Qwen3.8-Flash-Next` (`alesha-pro`) & `Strata` (`alesha-pro/Strata`)
- **URLs:** https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next , https://github.com/alesha-pro/Strata
- **License:** MIT License
- **Ideas we learned from:**
  - Modular `gated_workspace` Looped Adapter architecture (`L16..31` x 2 = effective 64 layers,
    `HCWorkspaceEntry`, `HCCrossPassMixer`, pass-conditioned rank-16 LoRAs on core layers + coda
    `L32..39`, and strict Pass-0 / Pass-1 GDN/Conv/QSA state separation; Issue `#399`), implemented
    cleanly in `crates/leansonic-core/src/qwen38_loop_adapter.rs` and `kernels/qwen38_loop_sm120.cu`
    with formal state-slot injectivity proofs in `spec/LeanSonic/Proofs/Qwen38LoopedAdapter.lean`.

## r9700x2-extreme & radiance

- **Projects:** `r9700x2-extreme` (`WANAB3/r9700x2-extreme`), based on `radiance` (`StillDeadcode/radiance`)
- **URLs:** https://github.com/WANAB3/r9700x2-extreme , https://github.com/StillDeadcode/radiance
- **License:** Apache License 2.0
- **Ideas we learned from:**
  - Early Prefill Token #1 Sink Push (emitting Token #1 immediately upon target prefill completion
    before MTP warm-up, initial draft generation, and verify reservation), Streak-Gated 2×-Lookahead
    Suffix Drafting (`accept_streak >= 2` dynamic expansion clamped to `MAX_SUFFIX_DRAFT` with
    instant reset on partial rejection), and Zero-Sync Tail-Grafted MTP Tree with Exact Tree
    Traversal Verification (Issue `#442`), implemented cleanly in
    `crates/leansonic-core/src/qwen38_mtp.rs`, `crates/leansonic-core/src/qwen38_suffix_drafter.rs`,
    and `crates/leansonic-core/src/spec_sampling.rs`, with formal Lean 4 proofs in
    `spec/LeanSonic/Proofs/ServingAndPrompt.lean` and `spec/LeanSonic/Proofs/SpecVerify.lean`.

## Inkling-2-Mini MemT Sidecar & MemTensor MemT-1.0

- **Projects:**
  - `tak633b/inkling2-mini-memt` — https://github.com/tak633b/inkling2-mini-memt (**Apache License 2.0**)
  - `MemTensor/MemT-1.0` (`fla/ops/gdn2/*` mathematical GDN-2 gated delta rule) — https://github.com/MemTensor/MemT-1.0 (**MIT License**; LeanSonic does not use or inspect any PolyForm-licensed serving components)
- **Ideas we learned from:**
  - 8-slot Global Attention persistent external memory attachment (`5_p0, 11_p0, 17_p0, 11_p1, 17_p1, 11_p2, 17_p2, 23_p0`), 3-stream `(xq, xk, xv)` read/write projections, gated delta rule (`S <- S*decay + u*(val - u^T S)`), 2-pass Sleep Consolidation, Stage-1 Neural Write-Gate (`wg_max`), and portable `12.58 MB` `memory_state.safetensors` wire format (Issue `#258`), implemented cleanly in `kernels/inkling2_memt_sm120.cu` and `crates/leansonic-core/src/inkling2_memt.rs` with formal Lean 4 proofs in `spec/LeanSonic/Proofs/MemT.lean`.

## OpenAI `tool_choice` & Multi-Turn Prefix Invariance Audit Insights (`v2.2.1`, Issue `#447`)

- **Audit references:**
  - `jesdga95/basalt` (MIT License, Issues `#1209` / `#1210`): real-world agentic findings on `tool_choice: "required"` / Named Function enforcement and empty-byte control-token safety (token-ID logit masking instead of text-regex triggers).
  - `ashhart/TensorFold` (Apache License 2.0, PR `#6179`): multi-turn chat template prefix byte invariance regression guard preventing silent Sticky-Slot / Prompt-Park cache invalidation.
  - `ashhart/TensorFold` (Apache License 2.0, PR `#6174` `2DSD-DFlash`) & LayerSkip (Issue `#457`): 2D cascaded speculative decoding (`r1` shallow truncation → `r2` full target verify) and zero-extra-VRAM Loop Early-Exit Self-Speculation.
- **Clean-room implementation:** Implemented independently in `crates/leansonic-core/src/serving.rs` (`ToolChoice::NamedFunction`, `parse_tool_choice_field`, `ToolChoiceEnforcer`, `render_inkling2_multiturn_bytes`, `render_qwen38_multiturn_bytes`) with formal Lean 4 proofs in `spec/LeanSonic/Proofs/ServingAndPrompt.lean`.

## ReplaySSM / RecoverSSM & Thinking-Opener Suppression (`v2.2.2`, Issues `#449`, `#450`)

- **Design & audit references:**
  - `vllm-project/vllm` (Apache License 2.0, PR `#61309` / `#62625`): RecoverSSM GDN speculative verification rollback and physical separation of transient replay records from permanent Mamba/GDN prefix-cache pages (zero prefix block granularity inflation).
  - `ggml-org/llama.cpp` (MIT License, PR `#33614`, ReplaySSM `arXiv:2610.13778`): read-only speculative verification with compact input-record replay on accepted tokens.
  - `kindlingai/tessera` (MIT License, Issue `#1774`): real-world finding that Inkling-2-Mini can spontaneously reopen `<|content_thinking|>` when `enable_thinking: false` is combined with `tools`, motivating token-ID logit suppression (`mask_logits_for_thinking_disabled`).
- **Clean-room implementation:** Implemented independently in `kernels/qwen38_gdn_wy_sm120.cu` (`q38_gdn_recurrent_step_replay_ssm_b8_r32`), `crates/leansonic-core/src/qwen38_gpu.rs`, and `crates/leansonic-core/src/serving.rs` with formal Lean 4 proofs in `spec/LeanSonic/Proofs/Qwen38GdnWy.lean` and `spec/LeanSonic/Proofs/ServingAndPrompt.lean`.

## Qwen4-35B-A3B Blackwell `sm_120` Kernel Fusion & Boundary Hardening (`v2.5.1`, Issue `#491`)

- **Design & audit references:**
  - `sgl-project/sglang` (Apache License 2.0, PR `#55246`): Hyper-Connection `mix_down + block_inj` boundary fusion, Blackwell PDL preload, and 8-column Value-tile GDN verify decomposition (`+24%`, bit-identical) for high Blackwell SM occupancy.
  - `kindlingai/tessera` (MIT License, PRs `#1865`, `#1867`, `#1868`): Qwen4-35B-A3B-FP8 Blackwell `sm_120a` GDN `a/b` projection fusion and single-kernel QSA `kv_norm_scatter` (`head_dim=256`, zero-centered Q/K RMSNorm + partial RoPE + `[q, gate]`).
  - `ggml-org/llama.cpp` (MIT License, Issue `#33673`): real-world finding of `CUDA illegal memory access` under the 3-way interaction of `MTP depth >= 2 × Multi-Slot (C >= 2) × CUDA Graph`, motivating LeanSonic's dedicated `compute-sanitizer --tool memcheck --padding 65536` boundary regression gate.
- **Clean-room implementation:** Implemented independently in `kernels/qwen4_sm120.cu` (`q4_bf16_gemv_small_pair`, `q4_shared_gate_up_swiglu`, `q4_gdn_verify_8col`, `q4_pf_moe_group_sort`, `q4_ld_stream_u4`) and `crates/leansonic-core/src/qwen4_gpu.rs`.

## Qwen4-35B-A3B Native DFlash 2, 2-CTA Tensor Core Prefill & SM120 QSA Guard (`v2.6.0`, Issue `#495`)

- **Design & audit references:**
  - `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache License 2.0): 5-layer (`395.16M`-parameter) block-diffusion drafter architecture (`target_layer_ids = [19, 23, 27, 31, 35]`, 2-tap group-16 dynamic causal conv, GQA `8:1`, `rope_theta = 1e7`, rank-256 bilinear candidate path selector).
  - `jesdga95/basalt` (MIT License, PR `#1303`): clean-room motivation for native Qwen4-35B-A3B DFlash 2 block-diffusion speculative decoding on Blackwell.
  - `ggml-org/llama.cpp` (MIT License, PR `#33695`): empirical finding that pure creative prose has lower parallel drafter acceptance than code/structured/conversational text, motivating LeanSonic's rolling-EMA `AdaptiveProseGate` (`k = 7 -> 4 -> 2 -> 0` CUDA-Graph fallback with periodic 12-step re-probe).
  - `sgl-project/sglang` (Apache License 2.0, Issue `#55251`): real-world finding that SM90/SM100 `148 KiB` dynamic-SMEM QSA `fast_topk` kernels crash on Blackwell `sm_120` (`100 KiB` hardware SMEM/SM ceiling) and exhibit CUDA-Graph non-determinism without deterministic index tie-breaking, motivating LeanSonic's `33.08 KiB` deterministic smallest-index `q4_qsa_select_top512_radix` kernel and formal Lean 4 SM120 guard (`q4_qsa_top512_sm120_smem_guard`).
- **Clean-room implementation:** Implemented independently in `kernels/qwen4_dflash2_sm120.cu`, `kernels/qwen4_sm120.cu`, `crates/leansonic-core/src/qwen4_dflash2.rs`, `crates/leansonic-core/src/qwen4_mtp.rs`, and `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` (`0` copied external code, `0` external Rust crates).

## CurveK Throughput-Curve Estimation for Batched Speculative Decoding (`v2.6.0`, Issue `#496`)

- **Paper reference:**
  - Guanghui Wang, Ting Ma, Zhiyong Yang, Zitai Wang, Meizhen Liu, Jinfeng Li et al., *"CurveK: Throughput-Curve Estimation for Batched Speculative Decoding"*, `arXiv:2612.05252` (2026) — https://arxiv.org/abs/2612.05252.
- **Clean-room implementation:** Implemented independently from the paper's mathematical formulation (`E[accepted(k)] = 1 + sum_{j=1..k} P_hat(accept >= j)` over position-specific EMA survival curves + discrete CUDA-Graph bucket throughput maximization `argmax_{k in validBuckets} E[emit(B, k)] / T_step(B, k)`) in `crates/leansonic-core/src/spec_curvek.rs`, with formal Lean 4 bucket-boundary and `0-ULP` Solo-equivalence theorems in `spec/LeanSonic/Proofs/SpecVerify.lean` and `spec/LeanSonic/Proofs/FeatureZeroUlpContract.lean` (`0` copied external code, `0` external Rust crates).

## Qwen4-35B-A3B 3-Point Production Hardening Audit (`v2.6.1`, Issue `#497`)

- **Problem-identification & operational insights (clean-room self-audit):**
  - `jesdga95/basalt` (MIT License, PR `#1316`): real-world `> 65,535` token long-context Prefill / Embedding / Gather `gridDim.y` ceiling crash (`CUDA_ERROR_INVALID_VALUE`), motivating LeanSonic's `CUDA_MAX_GRID_YZ = 65,535` Lean-emitted chunking across `qwen4_gpu.rs`, `qwen38_engram.rs`, and `qwen38_gpu/prefill_impl.rs` + `seq_len = 65,537` `0-ULP` boundary tests.
  - `kindlingai/tessera` (MIT License, PR `#1971`): chat-template control-token prompt injection when untrusted user/tool/assistant content is string-concatenated prior to tokenization, motivating LeanSonic's typed `PromptSegment` (`Control | UntrustedText`) encoder and Lean 4 `adversarial_payload_invariant` proof.
  - `ggml-org/llama.cpp` (MIT License, PR `#33743`): `Qwen4` `enable_thinking: false` / `reasoning_effort: "off"` chat-template & server contract mismatch, motivating LeanSonic's `Qwen4GpuServingBackend`, `set_forbid_thinking` CUDA-Graph-safe `<think>` (`248,068`) logit suppression, and HTTP 200 contract tests.
- **Clean-room implementation:** Implemented independently in `spec/LeanSonic/Proofs/ServingAndPrompt.lean`, `crates/leansonic-core/src/{qwen_bpe.rs,tiktoken.rs,serving/mod.rs,qwen4_gpu.rs,qwen38_engram.rs}`, and `crates/leansonic-cli/src/main.rs` (`0` copied external code, `0` external Rust crates).

## Looped-Qwen4-35B-A3B Open-Channel Pure-Recurrence Adapter (`v2.11.0`, Issue `#522`)

- **Model & architecture reference:**
  - `sliderforthewin/Looped-Qwen4-35B-A3B` — https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B (**MIT License**)
- **Ideas & wire format supported:**
  - Pure-recurrence middle-16-layer looping (`L12..27` = `4 × [3 GDN + 1 QSA]` for `T ∈ {1, 2, 3}` passes while Prelude `L0..11` and Coda `L28..39` execute once), 4-stream `HCWorkspaceEntry` (`s_hat_mode = "rms_match"`, `delta_rms_match = true`, rank `128`) and 4 QSA-boundary `HCCrossPassMixers` (`mixer_layers = [15, 19, 23, 27]`, `mixer_source = "core_exit"`, rank `128`), portable `~24 MB` BF16/FP32 `mlx/default_t{2,3}` (`mlx_serve_looped_qwen4_exp_v1`) & `sushi/default_t{2,3}` sidecar loading without base-weight requantization across `Official FP8`, `NVFP4`, and `FLIST 3.0 bpw`, and disjoint per-pass GDN/Conv/QSA KV state slots (`0..71`).
- **Clean-room implementation:** Implemented independently in `crates/leansonic-core/src/qwen4_loop.rs`, `kernels/include/qwen4/07_loop_adapter.cuh`, `crates/leansonic-core/src/qwen4_gpu/`, and formally verified in `spec/LeanSonic/Proofs/Qwen4LoopedAdapter.lean` and `spec/LeanSonic/Proofs/VramAdmission.lean` (`0` copied external code, `0` external Rust crates).

## Quasar (`v2.17.0` Issue `#543`; `v2.21.0+` Issue `#584`)

- **Project:** Quasar (`v0.18.0`, `v0.19.2–v0.19.7`)
- **URL:** https://github.com/Lesilva/quasar
- **License:** Apache License 2.0
- **Ideas & operational edge cases we learned from:**
  - In-place NVFP4 (`E2M1` 4-bit packed + per-32 group FP16 scale) QSA Sparse KV cache quantization (`5,760 B/tok`, `-44.2%` vs INT8 / `-71.9%` vs FP16, `1M` context in `5.625 GiB`), dequantized directly in registers inside QSA decode and prefill kernels (`pf_qsa_flash_attn_nvfp4` hardware `cvt.rn.f16x2.e2m1x2` + `cp.async.cg`, `20.6K–23.0K tok/s` up to `128K`) with zero intermediate dequant buffer and zero per-layer GPU-CPU sync.
  - Real-world serving edge-case audit: mid-reasoning EOS termination guard (`<think>` interrupted by EOS without leaking partial reasoning into `content`) and DFlash 2 multi-token accept + `CompiledGrammar` / `LogitMaskPipeline` flush consistency.
  - Cold-L2 MoE verify kernel cutoff re-evaluation (`v0.19.2–v0.19.7`, Issue `#584`): hardware-queried `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE` threshold (`>= 80 MiB L2` uses 2-kernel Direct PDL up to `b <= 8` for `+0.80%` `5/5` ABBA on `96 MiB L2` `RTX PRO 5000`, while `<= 64 MiB L2` keeps `b <= 6` grouped verify to avoid `-5.86%` L2 thrashing on `RTX PRO 4500`); `DFlash 2` `conv2_post` + RMSNorm + quant fusion was also ABBA-tested and reverted (`-0.27%` / `-0.34%`).
  - Low-token verify NVFP4 MoE (`r2` register-shared `x` + SM120 PDL expert-0 weight preload) and DFlash 2 Dynamic Context-Union FR-Spec Ring (`v0.19.8` & `sgl-project/sglang#55373/#55374`, Apache-2.0, Issue `#595`): clean-room `65,536`-row L2-resident FR-Spec dynamic context-union ring (`+4.17%` `struct.ids`, `+2.97%` `conv.ids`, `100%` exact target token parity) and `r2` + PDL preload NVFP4 MoE (`+0.77%`, `5/5` ABBA, `0-ULP`); zero external code copied.
  - SM120 PDL BF16 Low-M (`M = 1..8`) projection GEMV audit and `Qwen3.8` `H = 2560` Cold-L2 `64x128` Wide GEMM wave-quantization dispatch (`v0.19.9` `d1868048`/`70ef02f2` & `sgl-project/sglang#55372`, Apache-2.0, Issue `#598`): Track 2 (`H = 2560` `min_tiles128 = 96` preferring `2-CTA/SM` `64x128` Wide GEMM) kept (`+0.12%`, `5/5` ABBA, `0-ULP`); Track 1 (BF16 Low-M PDL preload) evaluated at `0-ULP` / `STACK: 0` / `memcheck 0 errors` and reverted per Gate 4 ABBA (`-0.08%`, `0/5`); formal proofs in `Qwen4Dflash2Qsa.lean` and receipts in `docs/benchmarks/pdl_gemv_q38_598_20261208.{md,json}`; zero external code copied.
- **Clean-room implementation:** Implemented independently in `kernels/include/qwen4/{01_helpers_and_decode.cuh,02_prefill_dense_gdn_qsa.cuh,05_spec_verify_and_mask.cuh}`, `crates/leansonic-core/src/{qwen4_gpu/,qwen4_mtp.rs,qwen4_loop.rs,vram_admission.rs,serving/tests.rs}`, and formally verified in `spec/LeanSonic/Proofs/{VramAdmission.lean,Qwen4Dflash2Qsa.lean}` (`0` copied external code, `0` external Rust crates).

## StateTier (`v2.18.0`, Issue `#554`)

- **Paper:** Runguo Li, Dezhen Lu, Lingxiang Gao, *"Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"* (`arXiv:2612.07603`, 2026-12-04) — https://arxiv.org/abs/2612.07603
- **Ideas we learned from:**
  - Keeping active (Running) GDN recurrent states in exact FP32 while compressing parked / prefix-cached (Resting) GDN states along the value axis (per-output-channel symmetric INT8 + FP32 scale, `132 B` vs `512 B` per 128-key row = `-74.22%` / `3.88×` compression), leveraging GDN recurrence decay (`0 <= gamma < 1`) so one-shot restore rounding error contracts monotonically with negligible quality impact.
- **Clean-room implementation:** Implemented independently in `kernels/include/qwen4/01_helpers_and_decode.cuh` (`q4_gdn_rest_quant_i8_vaxis`, `q4_gdn_rest_dequant_i8_vaxis`), `crates/leansonic-core/src/{sticky_slot.rs,qwen4_gpu/}`, `crates/leansonic-cli/src/main.rs` (`--gdn-rest-quant`), and formally verified in `spec/LeanSonic/Proofs/{HadamardKvStickySlot.lean,Qwen4Dflash2Qsa.lean}` (`0` copied external code, `0` external Rust crates).

## SALT (`v2.21.0+`, Issue `#588`)

- **Paper:** Jie Dai et al., *"SALT: Fail-Fast Session Admission for Prefix-Cached LLM Serving under Overload"* (`arXiv:2612.11196`, 2026-12-07) — https://arxiv.org/abs/2612.11196
- **Ideas we learned from:**
  - Tuning-free online Life-Table session KV budgeting (`ceil(mean + z * sigma)`) with first-turn fail-fast HTTP `429 Too Many Requests` (`Retry-After >= 1`) and unconditional follow-up turn admission for already-admitted sessions, preventing metastable Prefix Cache eviction collapse under multi-turn overload bursts.
- **Clean-room implementation:** Implemented independently in `crates/leansonic-core/src/serving/{salt_admission.rs,http_server.rs}`, `crates/leansonic-cli/src/main.rs` (`--admission-policy <off|salt>`), and formally verified in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` (`salt_capacity_non_collapse_invariant`, `salt_admitted_session_continuity`, `salt_policy_off_is_identity`, `salt_retry_after_positive`; `0` copied external code, `0` external Rust crates).

## Sieve (`v2.21.0+`, Issue `#587` — Evaluated & Reverted vs In-Place NVFP4)

- **Paper:** Siran Liu et al., *"Sieve: Adaptive Late Materialization of FP8 KV for Sparse-Attention Prefill"* (`arXiv:2612.11674`, 2026-12-07) — https://arxiv.org/abs/2612.11674
- **Ideas evaluated:**
  - GPU-side adaptive Union-of-Selections Late Materialization (`ρ < 0.45`, fixed-size scratch bounds, `0-ULP` union equivalence) for sparse-attention Append Prefill. Clean-room prototype achieved `100% 0-ULP` parity, `STACK: 0`, and `memcheck 0 errors`, but strict `N = 5` ABBA on `RTX PRO 5000 72 GB` showed `-0.12%` to `-0.28%` vs LeanSonic's existing in-place hardware `cvt.rn.f16x2.e2m1x2` (`q4_pf_qsa_flash_attn_2q_sparse`) because the `~9 MiB` NVFP4 union working set already fits in Blackwell's `96 MiB` L2 cache; runtime dispatch was reverted per Gate 4 Keep-or-Revert while retaining the Lean 4 formal proofs in `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` and benchmark receipt in `docs/benchmarks/sieve_587_20261208.{md,json}`.

## GDN Conv-State PDL Fusion & `TWY_VTILE = 32` Chunkwise WY Prefill (`v2.21.0+`, Issue `#597`)

- **Projects:** `ggml-org/llama.cpp` (MIT License, PR `#33868`) & `kindlingai/tessera` (Apache License 2.0, PR `#2502`)
- **Ideas we learned from:**
  - Register-preloaded `d_conv = 4` conv-state + vectorized `conv_w` + SM120 PDL overlap in GDN verify (`q4_pf_gdn_conv_norm`, `q4_ms_gdn_conv_norm_verify`) and `32`-column V-tile (`TWY_VTILE = 32`, `SMEM = 27,136 B <= 32,944 B`, `2 CTAs/SM`, `0` spills) Chunkwise WY GDN Prefill (`q38_gdn_wy_scan_chunk64`).
- **Clean-room implementation:** Track 1 implemented independently in `kernels/include/qwen4/{02_prefill_dense_gdn_qsa.cuh,03_prefill_moe_and_multiseq.cuh}` (`+0.20%`, `5/5` ABBA, `0-ULP`, `memcheck 0 errors`); Track 2 (`TWY_VTILE = 32`) was evaluated at `100% 0-ULP` / `memcheck 0 errors` and reverted per Gate 4 ABBA (`-0.41%` on `110`-SM `RTX PRO 5000` where `96` CTAs already fits 1 wave); formal proofs in `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` and receipts in `docs/benchmarks/gdn_597_20261208.{md,json}` (`0` copied external code).

## Formal Verification Hardening & Supply-Chain Pinning (`v2.21.0+`, Issues `#634`, `#635`, `#636`)

- **Project:** `google/anneal` (`BSD-2-Clause OR Apache-2.0 OR MIT` triple license)
- **Ideas we learned from:**
  - Closing compiler-vs-kernel divergence via environment-level `@[implemented_by]` / `@[extern]` / `unsafe` / `opaque` auditing and kernel-checked `EmitKernel.lean` constant equalities (`#634`);
  - Independent kernel re-verification (`leanchecker` + `leanexport` -> `con-ron --verified`), canonical `Expr` theorem-statement SHA-256 locking (`spec/theorem_locks.json`), and machine-generated verification receipts (`docs/benchmarks/receipt.v1.json`) (`#635`);
  - Strict 40-char commit-SHA GitHub Actions pinning, SHA-256 verified `elan` release asset installation (zero `curl | sh`), and pinned `rust-toolchain.toml` + `ci/pins.json` (`#636`).
- **Clean-room implementation:** Implemented independently for LeanSonic in `ci/{check_lean_axioms.py,verify_independent_kernels.py,check_supply_chain_pins.py,pins.json}`, `spec/LeanSonic/{AllProofs.lean,Emit.lean,Generated/EmitKernel.lean}`, and `.github/workflows/*.yml`; zero external code copied.

## PRQ-FP4 (`arXiv:2612.11878`) Codebookless Seed-to-E2M1 Blackwell `mxf4nvf4` Evaluation (`v2.21.0+`, Issue `#638`)

- **Paper:** Marina Neseem, Ganesh Ajjanagadde, Sweta Priyadarshi, Vikram Suresh, Rangharajan Venkatesan, *"PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks"* (`arXiv:2612.11878`, `2026-12-07`)
- **Ideas evaluated:**
  - Zero-LUT register-only deterministic `16`-bit seed → `8 × FP4 (E2M1)` expansion directly feeding Blackwell `sm_120a` `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` Tensor Core instructions (`2.50 bpw` effective = `2.0 bpw` seeds + `0.5 bpw` per-16 `FP8` scales).
  - Clean-room Blackwell microbenchmark passed `CPU == GPU 0-ULP` across all `65,536` seeds, `STACK: 0`, `LOCAL: 0`, `memcheck --padding 65536` `0 errors`, and achieved `1.388×–1.554×` speedup over `Official NVFP4 (4.50 bpw)` on `RTX PRO 5000 72 GB` and `1.459×–1.466×` on `RTX 5070 Ti 16 GB` (`5/5` ABBA wins).
  - Real `Qwen4-35B-A3B` Layer 0 MoE `down_proj` BF16 Weight SNR audit showed `10.18 dB` (`2.50 bpw`) and `12.75 dB` (`3.00 bpw`, `20`-bit seed) vs `20.61 dB` (`Official NVFP4`) and `~16.5 dB` (`FLIST-v2 3.00 bpw`), because `mxf4nvf4`'s mandatory per-16 `FP8` scale consumes `0.50 bpw` of entropy budget. Per LeanSonic's quality-gated Keep-or-Revert discipline, full 40-layer runtime rollout was held back (zero non-interference on production `FLIST-v2` / `NVFP4`), while retaining clean-room `0-ULP` CPU primitives, Lean 4 formal proofs in `spec/LeanSonic/Proofs/FlistQuant.lean`, and two-GPU receipts in `docs/benchmarks/prq_fp4_2612_11878_20261209.{md,json}`.

## AuthorityKV (`arXiv:2612.14376`) Chat-Role Span Protection in BasinKV (`v2.23.0+`, Issue `#697`)

- **Paper:** *"AuthorityKV: Authority-Aware KV Cache Compression for Instruction Hierarchy Preservation"* (`arXiv:2612.14376`, `2026`)
- **Ideas we learned from:**
  - Protecting higher-authority `system`/`developer` prompt spans from eviction while prioritizing `tool` spans for eviction under sparse KV working-set pressure, preventing instruction-hierarchy reversal on long agentic contexts;
  - Enforcing a strict `<= 25%` of `W` safe cap on protected blocks so oversized system prompts never starve sparse + local attention working sets, with `0-ULP` bypass when `BasinKV` is disabled.
- **Clean-room implementation:** Implemented independently for LeanSonic in `crates/leansonic-core/src/basin_kv.rs` (`AuthorityTier`, `RoleSpan`, `AuthorityKvMask`), `crates/leansonic-core/src/{tiktoken.rs,qwen_bpe.rs}`, `crates/leansonic-cli/src/main.rs`, and `spec/LeanSonic/Proofs/BasinKv.lean` (`authority_kv_protected_non_eviction_and_capacity_697`); zero external code copied.

## PTX-Level `mbarrier` / SMEM / TMA Kernel Safety Verification (`v2.23.0+`, Issue `#698`)

- **Projects & Papers:**
  - `facebookresearch/lean_kernel_verify` (`MIT License`)
  - `TensorLean` (`arXiv:2612.05654`, `Apache-2.0 License`)
- **Ideas we learned from:**
  - Modeling PTX-level `bar.sync`, `mbarrier.{init,arrive,try_wait}`, `cp.async.{commit_group,wait_group}`, TMA 16-byte alignment, SMEM bounds, and circular-buffer stage non-overlap directly in Lean 4;
  - Pairing formal proofs with a deterministic extractor/auditor and mutation-killing self-test suite (100% rejection of missing barriers, `+16 B` SMEM overflow, stage buffer overlap, and unaligned `bar.sync` counts).
- **Clean-room implementation:** Implemented independently for LeanSonic in `spec/LeanSonic/Proofs/PtxKernelSafety.lean`, `tools/audit_ptx_lean.py`, and `crates/leansonic-core/tests/ptx_lean_gate.rs`; zero external code copied.

## 16 GB Blackwell (`RTX 5070 Ti 16 GB`) INT8 Dense / `lm_head` + FP8 HC, Bevy Per-Expert Cache & `DFlash 2` Residency (`v2.23.0+`, Issue `#703`)

- **Project:** `jesdga95/basalt#2182` (`MIT License`)
- **Ideas we learned from:**
  - Unifying 16 GB-tier Dense projections and `lm_head` onto `INT8` Tensor Core (`PresetA` `Q8_128` + `Q8` `lm_head`, `-509 MiB` VRAM) with `FP8` Hyper-Connection on `<= 20 GiB` GPUs;
  - Combining per-expert VRAM caching (`BevyExpertCache` extended to `C = 1` Solo & `DFlash 2` verify) with `16 GB` `DFlash 2` drafter residency.
- **Clean-room implementation:** Implemented independently for LeanSonic in `crates/leansonic-core/src/qwen4_gpu/{weights.rs,bevy_scheduler.rs,decode.rs}`, `crates/leansonic-core/src/qwen4_mtp.rs`, and `spec/LeanSonic/Proofs/VramAdmission.lean` (`per_expert_residency_injective_703`, `per_expert_vram_budget_conserved_703`, `rtx5070ti_16gb_dflash2_admission_703`); zero external code copied.

### DFlash 2 Tail-Tap Aux Overlap, Pre-Capture Warmup, `sm_121a` Unified Memory Single-Pool Budget, & XML Tool Type Preservation (`#707`)

- **Projects:** `Lesilva/quasar` `v0.20.0` (`Apache-2.0`, `e0d34814`) and `jesdga95/basalt` (`MIT License`, `d670e483` / `8de238b5` / `aa9651e3` / `v0.7.3` `fc721dec25`)
- **Ideas we learned from:**
  - Overlapping DFlash 2 tap quantization / `fc` / `hidden_norm` / `wqkv` projection on an auxiliary CUDA stream triggered right after the tail tap layer (`tap_idx == 4`) so it runs concurrently with trailing target layers + `lm_head` (including inside CUDA Graph capture), leaving only `qk_prep` on the critical path;
  - Warming up DFlash 2 kernels eagerly before first CUDA Graph capture to prevent PTX JIT / lazy initialization inside capture;
  - Avoiding double-deduction of `vram_reserve` and `host_ram_reserve` on `sm_121a` (GB10) Unified Memory single-pool topologies;
  - Preserving declared parameter types (`integer` / `number` / `boolean` / `array`) in XML tool-call grammar constraints without squashing them into quoted strings.
- **Clean-room implementation:** Implemented independently for LeanSonic in `crates/leansonic-core/src/{qwen4_dflash2.rs,qwen4_mtp.rs,vram_admission.rs,qwen38_mixed.rs,grammar.rs}`, `crates/leansonic-core/src/qwen4_gpu/multiseq_verify.rs`, `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` (`dflash2_aux_overlap_event_order_race_free_707`), and `spec/LeanSonic/Proofs/CrossSkuPortability.lean` (`unified_single_pool_no_double_deduction_707`); zero external code copied.

### Thinking-Phase SSE Streaming & Client-Disconnect Cancel Hardening (`#747`)

- **Audit reference:** `ashhart/TensorFold#7533` (`Apache License 2.0` — problem identification / clean-room hardening)
- **Operational insight:** Streaming `effort=high` / long-context thinking sessions with zero SSE bytes until the first visible token triggers idle/TTFT timeouts on OpenAI-compatible clients and prevents client-disconnect cancellation from firing during `<think>`.
- **Clean-room implementation:** Implemented independently for LeanSonic via `StreamDelta::{Visible, Reasoning, Keepalive}`, `SseFrameKind::ReasoningDelta`, `SseProtocolGuard::validate_keepalive`, `ServingBackend::generate_stream_cancellable`, `10s` prefill keepalive heartbeats, and immediate thinking-phase disconnect cancellation across `crates/leansonic-core/src/serving/{mod.rs,http_server.rs}`, `crates/leansonic-cli/src/{serve_qwen4.rs,serve_batch.rs,main.rs}`, and `spec/LeanSonic/Proofs/ServingAndPrompt.lean` (`sse_reasoning_and_keepalive_preserves_termination_747`); zero external code copied.

### QSA Long-Context Radix Decode/Verify, GDN 32-Row / `sm_121` 2-Warp `float4`, `DFlash 2` `LDS.128` & High-`M` Suffix Bucket Warmup (`#742`)

- **Project:** `kindlingai/tessera` (`MIT License`, `#2931`, `#2933`, `#2928`, `#2889`)
- **Ideas we learned from:**
  - Accelerating `64K/128K` QSA sparse block selection and index-key streaming (`#2931`) without sacrificing `0-ULP` Top-512 parity by routing decode/verify onto LeanSonic's `2 CTAs/SM` `12+10+10` `float4` parallel radix selector (`q4_pf_qsa_select_top512_fast`) with device `step_meta` CUDA Graph support and `__ldcs` + next-block prefetch on FP16 block keys;
  - Extending multi-slot GDN verify to the 32-lane warp-ballot ceiling (`M <= 32`) with single-pass `__ldcs` state streaming & SM120 PDL, plus adding an `sm_121` (GB10) 2-warp `float4` (`Block = 64`) decode kernel (`#2933`);
  - Vectorizing `DFlash 2` Top-16 SMEM candidate loads to 128-bit `LDS.128` (`#2928`);
  - Eagerly pre-warming High-`M` Dirac suffix verify scratch/snapshot buckets bounded by `min(suffix_max + 1, chunk_cap, max_ctx, 256)` at drafter load time to remove first-jump `cuMemAlloc` stalls (`#2889`).
- **Clean-room implementation:** Implemented independently for LeanSonic in `kernels/include/qwen4/{01_helpers_and_decode.cuh,02_prefill_dense_gdn_qsa.cuh,03_prefill_moe_and_multiseq.cuh,04_mtp_nvfp4_and_qsa_index.cuh,08_prefill_28k_w8a8_w4a4.cuh}`, `kernels/qwen4_dflash2_sm120.cu`, `crates/leansonic-core/src/{qwen38_suffix_drafter.rs,qwen4_mtp.rs}`, `crates/leansonic-core/src/qwen4_gpu/{mod.rs,gdn_qsa.rs,multiseq.rs,multiseq_verify.rs,tests.rs}`, and `spec/LeanSonic/Proofs/PtxKernelSafety.lean` (`#742`); zero external code copied.

### JSON Schema Bare-Type Union (`anyOf` / `oneOf` / `type` Array) Grammar Fix (`#754`)

- **Audit reference:** `jesdga95/basalt#2301` / `#2305` (`MIT License` — problem identification / clean-room hardening)
- **Operational insight:** JSON Schema union constructs (`anyOf`, `oneOf`, `"type": [...]`) without a scalar string `"type"` silently fell back to `"object"` (`AnyJsonObject`) in both `response_format` and XML tool-call parameter grammars.
- **Clean-room implementation:** Implemented independently for LeanSonic via `JsonSchema::Union(Vec<JsonSchema>)`, continuation-preserving `Frame::Union(Vec<GrammarState>)`, bitwise-OR `allowed_bytes()`, safe Jump-Forward disambiguation, and Lean 4 proofs (`union_allowed_byte_iff_exists_branch`, `union_jump_forward_sound`, `union_prune_draft_sound`) in `crates/leansonic-core/src/grammar.rs`, `crates/leansonic-core/src/serving/tests.rs`, and `spec/LeanSonic/Proofs/GrammarBitset.lean`; zero external code copied.

### Bit-Exact `BitVec` Kernel Packing, Framing & IEEE-754 Total-Order Proofs (`#759`)

- **Research & Open-Source References (Clean-Room Inspiration):**
  - `LARK: Lean-Assisted Reasoning for LLM-Generated GPU Kernels` (`arXiv:2611.02028`): two-layer reference-specification vs. GPU-kernel equivalence methodology.
  - `Lean-MLIR` (`opencompl/lean-mlir`, `Apache-2.0 License`, `arXiv:2407.03685`): bitvector shift/mask peephole rewrite soundness methodology.
  - `FloatLib` (`lean-dojo/FloatLib`, `MIT License`): bit-level low-precision floating-point modeling insights.
- **Clean-room implementation:** Implemented independently in pure kernel-checked Lean 4 `BitVec` (`0 sorry`, `0 native_decide`, `0 _native.bv_decide` / `Lean.ofReduceBool`, `0` custom axioms) in `spec/LeanSonic/Proofs/BitExactKernelEquiv.lean` and anchored Rust helpers + exhaustive/mutation parity tests in `crates/leansonic-core/src/bitexact.rs`; zero external code or dependencies added.

### Long Unsplit-Piece Round-Batched Neighbor-Update Heap BPE (`#783`)

- **Research & Open-Source References (Clean-Room Inspiration):**
  - `Niko1221/Strata`, `jesdga95/basalt#714`, and `openai/tiktoken` (`MIT License`): short-piece vs. long-piece BPE dispatch pattern.
  - `Formalizing BPE Tokenization` (`arXiv:2309.08715`): rule-order and batch-merge vs. greedy semantics distinction.
- **Clean-room implementation:** Implemented independently in `crates/leansonic-core/src/qwen_bpe.rs` via array-backed doubly-linked lists + min-heap `(rank, pos)` with round-end deferred neighbor re-evaluation (`BPE_LONG_PIECE_THRESHOLD_BYTES = 65`, `BPE_LONG_PIECE_MAX_BYTES = 512 KiB`, unique-rank fail-closed guard, reusable lazy `BpeLongScratch`), preserving 100% exact left-to-right batch-merge token-ID parity; zero external code or crates added.

### Qwen4 `0-ULP` 19-CAS + `redux.sync.max.u32` Router Top-8, L2 Streaming Audit & Dynamic SMEM Audit (`#751`)

- **Projects:** `jesdga95/basalt` (`MIT License`, `c6dc00aa6`) and `kindlingai/tessera` (`MIT License`, `#2955`, `#2957`, `#2958`, `#2961`)
- **Ideas we learned from:**
  - Replacing per-pick register rescanning and butterfly shuffles in 256-expert MoE Top-8 routers with a one-time in-lane sorting network + `redux.sync.max.u32` reduction and winner-lane shift (`Basalt c6dc00aa6`);
  - Auditing `__ldcs` / `st.global.cs` non-polluting streaming on norm/gate kernels (`Tessera #2957`, `#2961`) and dynamic SMEM `<= 64 KiB` carveout cliffs (`Tessera #2955`, `#2958`) via independent `N = 5` ABBA `KEEP/REVERT` gating.
- **Clean-room implementation:** Implemented independently for LeanSonic in `kernels/include/qwen4/{01_helpers_and_decode.cuh,03_prefill_moe_and_multiseq.cuh,08_prefill_28k_w8a8_w4a4.cuh}` (`q4_redux_max_u32`, `q4_warp_max_redux`, `q4_router_warp0_top8_bitonic_redux` — `KEEP` after 6/6 ABBA wins at `100% 0-ULP`; Tracks 2 & 3 audited and cleanly `REVERT`ed per ABBA gate) and `spec/LeanSonic/Proofs/BitExactKernelEquiv.lean` (`q4_router_bitonic_redux_tiebreak_deterministic_751`, `q4_dynamic_smem_64kib_audit_envelope_751`); zero external code copied.

### Qwen4 `W = 8` (`spec_k = 7`) `SuffixDrafter` Threshold Fix & Batch DFlash 2 Bypass (`#788`)

- **Project:** `jesdga95/basalt` (`MIT License`, `PR #2366`)
- **Ideas we learned from:**
  - Identifying the unreachable `c.len() >= 8` dead branch whenever verify window `W = 8` caps draft length at `max_k = W - 1 = 7`, and unifying the prompt-lookup drafter-skip threshold via a single window-consistent `fill_tokens` helper (`min(cap, 8)`).
- **Clean-room implementation:** Implemented independently for LeanSonic in `crates/leansonic-core/src/qwen4_mtp.rs` (`suffix_fill_threshold`, `select_exact_copy_draft`, `try_batch_suffix_drafts`), `crates/leansonic-core/src/qwen4_gpu/multiseq_verify.rs` (`spec_decode_batch_slots_with_histories`), `crates/leansonic-cli/src/{serve_qwen4.rs,multiseq.rs}`, and `spec/LeanSonic/Proofs/SpecVerify.lean` (`suffix_fill_threshold_reachable_788`); zero external code copied.

### Recurring Interior-Edit Prefix Checkpoints (`#787`)

- **Project:** `ashhart/TensorFold` (`Apache-2.0 License`, `PR #7636`, `TF_EDIT_CACHE`)
- **Ideas we learned from:**
  - Tracking recurring interior prompt edit divergence offsets (`div_pos = common_prefix_len(prev, cur)`) and placing an aligned interior prefix checkpoint (`floor_aligned(div_pos, chunk_rows)`) before the edit locus so subsequent edits reuse `[0, aligned_pos)` at `0-ULP` with zero overhead on append-only workloads.
- **Clean-room implementation:** Implemented independently for LeanSonic in `crates/leansonic-core/src/sticky_slot.rs` (`interior_checkpoint_pos`, `EditBoundaryTracker`, `StickySlotTable::observe_interior_edit`), `crates/leansonic-cli/src/serve_qwen4.rs` (`Q4SlotCacheManager::{recommended_interior_ckpt, save_interior_checkpoint}`), and `spec/LeanSonic/Proofs/ServingAndPrompt.lean` (`interior_checkpoint_aligned_and_bounded_787`); zero external code copied.

### Ragged Multi-Slot Batched Prefill & Vectorized Scalar-Decay WY GDN (`#755`)

- **Project:** `kindlingai/tessera` (`MIT License`, `PR #2973`)
- **Ideas we learned from:**
  - Packing `C = 2..32` variable-length slot slices into a zero-padding ragged multi-slot wave with per-slot / per-chunk metadata (`slot_meta`, `slot_chunks`, `chunk_meta`, `tile16_meta`) so all dense/HC/QKV/MoE/LM-head weights are read `1x` instead of `Cx`, paired with a 2-warp vectorized `__shfl_up_sync` scalar-decay prefix scan inside Chunk-64 WY GDN.
- **Clean-room implementation:** Implemented independently for LeanSonic in `kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh` (`q4_ms_gdn_conv_norm_ragged`, `q4_ms_gdn_conv_commit_ragged`, `q4_ms_ragged_gather_tail`), `kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh` (`q4_ms_gdn_wy_ragged_prep`, `q4_ms_gdn_wy_ragged_rec`, `q4_ms_gdn_wy_ragged_prep_fp8`, `q4_ms_gdn_wy_ragged_rec_fp8`), `crates/leansonic-core/src/qwen4_gpu/{mod,gdn_qsa,prefill,multiseq,ragged_prefill}.rs` (`prefill_ragged_slots`), `crates/leansonic-cli/src/serve_qwen4.rs`, and `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean`; zero external code copied.

### Per-Call Direct-Mapped BPE Piece Output-Slice Reuse (`#792`)

- **References:** `Niko1221/Strata` (MIT, local piece table), `jesdga95/basalt` (MIT, full-byte collision check), `openai/tiktoken` (MIT, avoiding shared-lock contention), `Formalizing BPE Tokenization` (`arXiv:2309.08715`), `GraphTok` (`arXiv:2610.13325`)
- **Ideas we learned from:**
  - Reusing repeated ordinary-text pieces (`4..=128 B`) within a single `encode_plain` / `encode_segments` call (`>= 4 KiB`) via a per-call lock-free direct-mapped table storing `(piece_slice, out_start, out_end)` and copying via `Vec::extend_from_within` after full-byte equality verification.
- **Clean-room implementation:** Implemented independently for LeanSonic in `crates/leansonic-core/src/qwen_bpe.rs` (`BpePieceCache`, `encode_ordinary_with_state`, `encode_segments`) and formally verified in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` (`bpe_piece_cache_slice_reuse_exact_792`); zero external code copied.

### Contiguous `DeviceArena` / `DeviceArenaPool` VRAM Sub-Allocator (`#772`)

- **Project:** `Niko1221/Strata` (`MIT License`, `PR #9395`)
- **Ideas we learned from:**
  - Quantitative diagnosis of NVIDIA CUDA 13.x / Blackwell `2 MiB` physical granule rounding waste on `>= 1 MiB` individual `cuMemAlloc_v2` allocations (`548+ MiB` fragmentation) and grouping same-lifetime weight/scratch tensors into contiguous aligned VRAM arenas.
- **Clean-room implementation:** Implemented independently for LeanSonic in `crates/leansonic-core/src/cuda_ffi.rs` (`DeviceBuf::subslice`, `DeviceArenaPlan`, `DeviceArena`, `DeviceArenaPool`), `crates/leansonic-core/src/qwen4_gpu/{mod,weights,dense_quant}.rs`, `crates/leansonic-core/src/qwen4_mtp.rs`, `crates/leansonic-core/src/qwen4_dflash2.rs`, and formally verified in `spec/LeanSonic/Proofs/VramAdmission.lean` (`device_arena_bump_aligned_and_disjoint_772`, `device_arena_granule_subadditive_772`, `device_arena_exact_savings_dual_witnesses_772`); zero external code copied.

## Clean-room and formal-verification scope

- **Clean-room code.** All code was written independently for LeanSonic. The projects
  above are credited for the ideas and designs we learned from; LeanSonic adds no
  third-party crates for these features.
- **What is formally verified.** `spec/LeanSonic/Proofs/SpecVerify.lean` (0 `sorry`,
  axioms audited by `ci/check_lean_axioms.py`) proves the property every drafter relies
  on. For **any** drafter (any function from history to a proposed token list), the
  following procedure emits exactly the target model's Solo greedy sequence:
  1. Verify the draft with the target model's greedy argmax.
  2. Accept the longest agreeing prefix.
  3. Append the target's own token at the first mismatch.

  Drafter quality therefore changes speed only, never output. Since #306 the same holds for
  any *sequence* of drafters, one per verify cycle (`specDecodeSeq_eq_soloGreedy`,
  `spec_stateful_drafter_eq_solo_greedy`, `spec_window8_eq_solo_greedy`), which covers
  `--spec auto`'s stateful policy: its drafts depend on measured cycle times, confidence
  gates and lookup chains, not on the token history alone.
- **What is tested, not proven.** The Rust and CUDA implementations are checked against
  that statement on real hardware with 0-ULP token-equality tests (Solo vs `--spec 1..7`
  vs `--spec auto`, on English, Japanese, technical-prose and JSON/code prompts) and
  `leansonic canary`.
  CUDA kernels are not modelled in Lean beyond their `KernelResourceSpec` resource
  bounds.

## OpenAI `tool_calls` Preservation, Parallel Boundary Prefix Reuse & Malformed JSON Recovery (`#802`)

- **Self-audit triggers (clean-room).** Peer trouble-report audits referencing
  `Niko1221/Strata#9566` (MIT, parallel `</tool_call>\n<tool_call>` prefix reuse break) and
  `kindlingai/tessera#3102` (MIT, fail-safe recovery of replayed malformed `{...` JSON object
  tool arguments). All JSON parsing, `PromptSegment` rendering, `reconcile_respelled_prefix`
  boundary handling, and Lean 4 proofs (`spec/LeanSonic/Proofs/ServingAndPrompt.lean`) were
  implemented cleanly from scratch for LeanSonic; zero external code was copied.

## Certunda — Integer Base-2 Online Softmax & Certified Rounding (`#758`)

- **Inspiration (public paper, clean-room).** Track 1 (integer base-2 running maximum
  `ceil(score * log2(e))` with exact power-of-2 bit-shift rescaling) and Track 2
  (two-pass Higham error-bound interval check + 106-bit FP64 TwoSum double-double
  recomputation for exact single-rounded BF16 logits) are clean-room adaptations of
  *Certunda* (`arXiv:2612.12468`, 2026). All CUDA PTX/FP64 kernels, Rust runtime
  controls (`--qsa-int-max`, `--certified-rounding`), and Lean 4 soundness/counterexample
  theorems were authored from scratch for NVIDIA Blackwell (`sm_120a` / `sm_121a`).

## Dual-Stream Shared-Expert Overlap & `sm_120` GDN `REC_V = 16` Audit (`#765`)

- **Inspirations (clean-room, zero external code copied):**
  - `Lesilva/quasar` (`Apache-2.0 License`, `0050` / `4ba7d4d87` / `3dbbbf037`): architectural
    inspiration for overlapping MoE Shared-Expert execution on a dedicated non-blocking stream
    with Routed MoE (`router` + `top8` + `up`) inside CUDA Graphs and joining via stream events
    directly into the fused `down_reduce` (`routed + sigmoid(sh_gate) * sh_out`) epilogue.
    Implemented independently in `crates/leansonic-core/src/qwen4_gpu/{mod,weights,decode,multiseq}.rs`
    and `crates/leansonic-core/src/qwen4_mtp.rs`, with formal happens-before non-race proof in
    `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` (`q4_sh_overlap_event_order_race_free_765`).
  - `kindlingai/tessera` (`MIT License`, `PR #3001`): architectural inspiration for evaluating
    `REC_V = 16` half-width V-tile specialization on `sm_120` long-context GDN prefill (`b >= 2048`).
    Clean-room prototypes (`REC_V = 16` and `REC_V = 32`) were evaluated at `100% 0-ULP` on
    `RTX PRO 5000 72 GB` across `Qwen4` (`16K` FP16 WY, `16K` FP8 WY, `64K` FP16 WY) and
    `Qwen3.8` (`16K`) and auto-reverted per Gate-4 ABBA discipline because LeanSonic's existing
    `96`-CTA (`1`-wave) Chunk-64 WY Tensor Core kernels avoid `2.67x–4.0x` L2 chunk-matrix
    read amplification and beat `REC_V = 16` by `+0.5%–+3.5%`.

## Local JSON Schema `$ref` / `$defs` Pointer Resolution (`#817`)

- **Self-audit trigger (clean-room):** Peer trouble-report audit referencing
  `Niko1221/Strata#9599` (`MIT License`, URI-encoded local JSON Pointer resolution).
  RFC 6901 local pointer parsing (URI percent-decoding, `~1`/`~0` single-pass unescaping,
  strict array-index traversal, DAG reuse, cycle & depth fail-closed rejection) in
  `crates/leansonic-core/src/grammar.rs` and Lean 4 termination / fail-closed proofs in
  `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored completely from scratch for
  LeanSonic; zero external code was copied.

## Disconnect-Aware Prefill/Decode Cancellation & Inkling-2 Per-Slot Thinking Budget (`#809`)

- **Self-audit triggers (clean-room):** Peer trouble-report audits referencing
  `kindlingai/tessera#3121` (`MIT License`, disconnected client continuing prompt prefill) and
  `jesdga95/basalt#2506` (`MIT License`, batched Inkling-2-Mini thinking budget & `<|content_thinking|>`
  re-entry suppression). The non-mutating POSIX `MSG_PEEK | MSG_DONTWAIT` HTTP `DisconnectMonitor`
  in `crates/leansonic-core/src/serving/http_server.rs`, chunk-boundary cancellation &
  `ReasoningBudgetGuard` wiring in `crates/leansonic-cli/src/serve_batch.rs`, lazy `0-ULP` per-slot
  `<|content_thinking|>` suppression in `crates/leansonic-core/src/inkling2_gpu/`, and formal
  Lean 4 proofs in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` were authored cleanly from scratch
  for LeanSonic; zero external code was copied.

## Zero-Allocation Streaming Qwen BPE Pre-Tokenizer (`#797`)

- **Public-paper & clean-room references:** Informed conceptually by *Peek2* (`arXiv:2601.05833`)
  and *Online Tokenization with Optimal Delay* (`arXiv:2610.19139`) for eliminating intermediate
  `Vec<(usize, char)>` and `Vec<&str>` materialization prior to piece-cache lookup, alongside
  permissive-licensed pre-tokenization architecture comparisons (`Niko1221/Strata`, `jesdga95/basalt`,
  `vllm-project/vllm#51027`, `sgl-project/sglang#45459`). `QwenPretokenizeIter<'a>` in
  `crates/leansonic-core/src/qwen_bpe.rs` and `streaming_pretokenize_partition_exact_797` in
  `spec/LeanSonic/Proofs/ServingAndPrompt.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## Direct Single-Byte BPE Pair Lookup Table (`#799`)

- **Public-paper & clean-room references:** Formal BPE merge semantics grounded in *Formalizing BPE
  Tokenization* (`arXiv:2309.08715`) and *A Formal Perspective on Byte-Pair Encoding* (Findings of
  ACL 2023), alongside permissive-licensed integer pair lookup comparisons (`Niko1221/Strata#8505`,
  `jesdga95/basalt#714`, `vllm-project/vllm#51027`, `sgl-project/sglang#45459`). The `512 KiB`
  `65,536`-entry `byte_pair_merges` direct table (`(a | b) < 256` fast path preserving batch-merge
  semantics and fail-closed identity validation) in `crates/leansonic-core/src/qwen_bpe.rs` and
  `byte_pair_lut_lookup_exact_799` in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` were authored
  completely from scratch for LeanSonic; zero external code was copied.

## Recycled Host KV Buffer Reuse for Alternating Long-Context Sessions (`#812`)

- **Public-paper & clean-room references:** Informed conceptually by host-memory pool recycling and
  release-before-evict policies in permissive OSS projects (`Niko1221/Strata#6465`,
  `jesdga95/basalt#2165`, `vLLM` CPU offload, `SGLang` HostKVCache) and public systems papers
  (*LMCache* `arXiv:2510.09665`, *PagedAttention* `arXiv:2309.06180`). Bounded single-buffer
  `spare_kv_buf` (`<= min(2 GiB, budget/2, free)`, release-before-evict, `resident_bytes` capacity
  accounting) in `crates/leansonic-core/src/sticky_slot.rs`, `prepare_reusable_kv_buf` /
  `park_slot_snapshot_with_buf` in `crates/leansonic-core/src/qwen4_gpu/multiseq.rs`, post-H2D
  recycling in `crates/leansonic-cli/src/serve_qwen4.rs`, and
  `host_park_spare_kv_buf_budget_and_non_eviction_812` in
  `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean` were authored completely from scratch for
  LeanSonic; zero external code was copied.

## Window-Parallel Engram SSD Verify Gather (`#800`)

- **Public-paper & clean-room references:** Informed conceptually by *Engram* (`arXiv:2601.07372`,
  §2 deterministic n-gram index pre-computation), permissive OSS bulk-fetch and bounded-depth
  buffer-reuse architectures (`Niko1221/Strata` MIT `hy4_engram.h`, `jesdga95/basalt` MIT
  `file_reads.cpp`), and public PLE cold/warm batch-read observations (`vllm-project/vllm#66467`,
  `sgl-project/sglang#51385`). The persistent `SsdWorkerPool` with reusable `AlignedBuf4K` bounce
  buffers, single-pass deduplicated `gather_verify_window_f32` direct scatter in
  `crates/leansonic-core/src/engram_ssd.rs`, `verify_batch_slots` fail-closed integration in
  `crates/leansonic-core/src/qwen4_gpu/multiseq_verify.rs`, and
  `engram_verify_window_parallel_bounds_800` / `engram_verify_fail_closed_barrier_800` in
  `spec/LeanSonic/Proofs/EngramPrefetch.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## Structured Tool-Call Turn-Level BPE Prefix Cache (`#825`)

- **Public-paper & clean-room references:** Informed conceptually by turn-boundary prefix caching
  and incremental BPE encoding discussions (`SGLang#41149`, `vLLM#47583` / `#63361`,
  `Niko1221/Strata#9566`, `jesdga95/basalt#2471`, and *Incremental BPE Tokenization*
  `arXiv:2605.30813`). The unified structured `PrefixTokenCache` key (`effort`, `role`, `content`,
  ordered `Vec<ChatToolCall>` with exact structural comparison and `16 MiB` capacity-tracked key
  budget) in `crates/leansonic-core/src/qwen_bpe.rs` and
  `structured_turn_bpe_prefix_cache_exact_and_bounded_825` in
  `spec/LeanSonic/Proofs/ServingAndPrompt.lean` were authored completely from scratch for
  LeanSonic; zero external code was copied.

## Cached-Prefix Short-Suffix Ragged Folding & Yielded-vs-Restored Separation (`#801`)

- **Clean-room inspiration:** `jesdga95/basalt` (`#2429`, `PR #2434`, MIT License) — observing
  that gating short-prompt batching on `cursor == 0` disables ragged prefill whenever shared
  prefix caches restore `cursor = reuse_len > 0`, falling back to `C×` serial weight reads.
  `PendingPrefillMeta::has_yielded` separation, `can_fold_prefill_delta` residual-delta folding
  in `crates/leansonic-core/src/serving/prefill_yield.rs`, scheduler integration in
  `crates/leansonic-cli/src/serve_qwen4.rs`, and
  `cached_prefix_ragged_fold_and_yielded_sep_801` in
  `spec/LeanSonic/Proofs/ServingAndPrompt.lean` were authored completely from scratch for
  LeanSonic; zero external code was copied.

## Concurrent Cold-Prefix Single-Flight Leader Election & Active-Slot Prefix Sharing (`#829`)

- **Clean-room inspiration:** `jesdga95/basalt` (`PR #2553`, MIT License — *serve, core: share
  session prefixes across concurrent requests*) — electing a single in-flight prefill leader for
  concurrent cold requests sharing a common prefix while parking followers without consuming GPU
  slots, and sharing immutable prefixes from live `Active` slots. `StickySlotTable` active
  immutable prefix registration (`crates/leansonic-core/src/sticky_slot.rs`), on-GPU
  `cuMemcpyDtoDAsync_v2` prefix cloning (`Qwen4GpuEngine::clone_slot_prefix_from_checkpoint` in
  `crates/leansonic-core/src/qwen4_gpu/multiseq.rs`), cancel-safe single-flight follower queue
  in `crates/leansonic-cli/src/serve_qwen4.rs`, and
  `single_flight_cold_prefix_threshold_no_overhead_829` /
  `single_flight_follower_liveness_no_deadlock_829` /
  `active_slot_immutable_prefix_disjoint_829` in `spec/LeanSonic/Proofs/ServingAndPrompt.lean`
  were authored completely from scratch for LeanSonic; zero external code was copied.

## Copy-on-Write CUDA VMM Physical KV Prefix Sharing (`#808`)

- **Clean-room inspiration:** `jesdga95/basalt` (`PR #2511`, MIT License — *core, qwen4exp: share
  immutable physical KV prefix pages copy-on-write across slots*) — multi-mapping completely
  immutable leading CUDA VMM physical granules (`2 MiB`) as `CU_MEM_ACCESS_FLAGS_PROT_READ`
  across concurrent slots with `Arc`-based zero-copy `strong_count == 1` promotion, boundary
  granule CoW privatization, and zero-copy `drop_shared` on reset. `VmmGranule` / `VmmBuffer`
  in `crates/leansonic-core/src/cuda_ffi.rs`, VMM-backed QSA KV slot management in
  `crates/leansonic-core/src/qwen4_gpu/multiseq.rs` & `weights.rs`, deduplicated handle
  accounting in `crates/leansonic-core/src/vram_admission.rs`, and
  `vmm_cow_share_prefix_granule_bound_808` /
  `vmm_cow_privatize_preserves_prefix_and_strong1_zero_copy_808` /
  `vmm_cow_dedup_physical_vram_conservation_808` in `spec/LeanSonic/Proofs/VramAdmission.lean`
  were authored completely from scratch for LeanSonic; zero external code was copied.

## PCTree Parent-Conditioned Draft Tree Allocation (`#804`)

- **Clean-room inspiration:** *PCTree* (`arXiv:2608.02123`, public research paper) — allocating
  per-node speculative draft tree width vs depth from parent-conditioned survival probabilities
  `Q(u) = Q(parent(u)) * P_cond(u | parent(u))` without modifying target verification acceptance
  rules (`0-ULP`). `PcTreeConfig` / `WeaverTreePlan::build_pctree` in
  `crates/leansonic-core/src/qwen4_gpu/weaver_tree.rs`, SSOT parameters in
  `spec/LeanSonic/ConfigSchema.lean`, and `pctree_policy_non_interference_and_b_le_16_804` in
  `spec/LeanSonic/Proofs/FeatureZeroUlpContract.lean` were authored completely from scratch for
  LeanSonic; zero external code was copied.

## Streaming BPE/LUT Observational Equivalence & E2M1/E0M3 BitVec4 Proofs (`#832`)

- **Clean-room inspiration:**
  - *Velvet* (`verse-lab/velvet`, Apache-2.0, CAV 2026) & *Loom* (`verse-lab/loom`, Apache-2.0) —
    shallowly embedded Lean 4 `StateM` monadic verification of imperative loop invariants and
    chunk-split observational equivalence.
  - *ProofWright* (`arXiv:2511.12294`, public research paper) — kernel/contract separation and
    verification feedback methodology.
  `spec/LeanSonic/Proofs/Fp4FormatEquiv.lean`, `spec/LeanSonic/Proofs/StreamingLexerEquiv.lean`,
  the Rust reference implementations in `crates/leansonic-core/src/bitexact.rs`, and the Gate 3/5
  differential & mutant suite in `crates/leansonic-core/tests/streaming_bpe_fp4_equiv_832.rs`
  were authored completely from scratch for LeanSonic; zero external code was copied.

## FlipQuant `E2M1`/`E0M3` Tile-Selection Evaluation (`#805`)

- **Clean-room reference:** *FlipQuant: Gradient-Guided Hardware-Native MixFP4* (`arXiv:2611.18769`)
  and *Four Over Six* (`#660`) — evaluated from scratch across `51,200` real `16×64` dense trunk
  tiles of `Qwen4-35B-A3B` and `sm_120a` SASS (`OMMA.SF.16864` vs `QMMA.SF.16832`) in
  `bench_flipquant_ceilings_805` (`docs/benchmarks/flipquant_805_20261213.{md,json}`); zero
  external code was copied.

## Borrowed-Slice & Runtime-Detected x86_64 SHA-NI Disk-Eviction Hashing (`#861`)

- **Clean-room reference:** Intel SDM / *Intel SHA Extensions* (`_mm_sha256rnds2_epu32`,
  `_mm_sha256msg1_epu32`, `_mm_sha256msg2_epu32`), `jesdga95/basalt` (MIT License, block-hash
  storage integrity layout), `vllm-project/vllm` RFC `#54363` (Apache-2.0), and *Tutti*
  (`arXiv:2605.03375`, SSD offload CPU-overhead methodology). The zero-copy borrowed-block
  SHA-256 implementation (`crates/leansonic-core/src/sha256.rs`), runtime-detected `core::arch::x86_64`
  SHA-NI path with portable scalar fallback, per-phase timing instrumentation in
  `crates/leansonic-core/src/nvme_prefix_cache.rs`, and Lean 4 padding/length invariant proofs in
  `spec/LeanSonic/Proofs/Sha256BorrowedPadding.lean` were authored completely from scratch for
  LeanSonic with zero external crate dependencies; zero external code was copied.

## Direct-Split NVMe Disk Restore Eliminating Full-Payload Host Copies (`#862`)

- **Clean-room reference:** `vllm-project/vllm` PR `#53133` (Apache-2.0, direct read into caller
  buffers with short-read detection), `sgl-project/sglang` PR `#55296` (Apache-2.0, fail-closed
  incomplete-file handling), `jesdga95/basalt` PR `#1944` (MIT), `Niko1221/Strata` PR `#6034`
  (MIT), *LMCache* (`arXiv:2610.21249`, warm/cold page-cache separation), and *Tutti*
  (`arXiv:2605.03375`, CPU-mediated offload overhead). `StreamingDiskEvictor::restore_stream_bytes_into_pair`,
  `DiskRestoreStrategy::DirectSplitRead` in `crates/leansonic-core/src/nvme_prefix_cache.rs`, and
  the byte-level split/concat equivalence proofs in `spec/LeanSonic/Proofs/DiskRestoreSplitEquiv.lean`
  were authored completely from scratch for LeanSonic; zero external code was copied.

## Opt-In Multiplicity-Weighted Cosine KV Merging (`log(w_j)`) & Cold-SSD Episodic Recall (`#871`)

- **Clean-room reference:** `kindlingai/tessera` PR `#3206` (*feat: add opt-in bounded KV cache
  with disk-backed recall*, MIT License). The fixed-frame `S + M + W + H` multiplicity-weighted
  Cosine KV Merging + Rotary-Only ReAttention engine (`crates/leansonic-core/src/bounded_kv_merge.rs`),
  Blackwell `sm_120a`/`sm_121a` CUDA compaction & `slot_bias` attention kernels
  (`kernels/include/qwen4/09_bounded_kv_merge.cuh`, `kernels/include/ink2/06_bounded_kv_merge.cuh`),
  zero-RAM-LRU session-isolated `pread` BM25/RRF Cold-SSD episodic recall store
  (`crates/leansonic-core/src/episodic_recall.rs`), and Lean 4 conservation / non-interference
  proofs (`spec/LeanSonic/Proofs/BasinKv.lean`) were authored completely from scratch for LeanSonic
  with zero external crate dependencies; zero external code was copied.

## Qwen3.8-Flash-Next DMTP Block-Diffusion Drafter Conditioned on Native MTP (`#845`)

- **Clean-room reference:** *DMTP: A Better First Token for Block Drafting via MTP*
  (`arXiv:2611.37561`, Shen & Huang, 2026), `Piggy12/Qwen3.8-next-120b-dmtp` (Apache-2.0 License,
  weight format & conditioning specification), and `jesdga95/basalt` PR `#2583` (MIT License,
  DMTP architecture & evaluation reference). The Blackwell `sm_120a`/`sm_121a` DMTP CUDA kernels
  (`kernels/qwen38_dmtp_sm120.cu`), zero-extra-VRAM target `lm_head` integration, CUDA-Graph ring
  engine + adaptive `DmtpAdaptivePolicy` (`crates/leansonic-core/src/qwen38_dmtp.rs`), target
  HC-4 mean tap hook (`crates/leansonic-core/src/qwen38_gpu/`), and Lean 4 non-aliasing / `0-ULP`
  verification proofs (`spec/LeanSonic/Proofs/SpecVerify.lean`) were authored completely from
  scratch for LeanSonic with zero external crate dependencies; zero external code was copied.

## Expanded `nvcc --ptx` Resource & Barrier-Phase SMEM Write Non-Conflict (MAP) Audit (`#951`)

- **Clean-room references:**
  - Luk Koska, Tom Koska, Ben Koska, *Formalizing PTX in Lean to Prove GPU Kernel Correctness*
    (`arXiv:2611.04447`, Nov 2026 — paper concepts only) for compiled-PTX `mbarrier`, `cp.async`,
    and memory safety modeling guidance.
  - Bruno Cogumbreiro et al., *Faial* (`MIT License`, `github.com/cogumbreiro/faial`) for the
    conceptual Memory Access Protocols (MAPs) design separating shared-memory writes into
    barrier-delimited phases.
  - All Lean 4 barrier-phase write race-freedom definitions and universal theorems in
    `spec/LeanSonic/Proofs/PtxKernelSafety.lean` (Section 9) and the expanded `.ptx` `.entry`
    static auditor in `tools/audit_ptx_lean.py` were authored completely from scratch for
    LeanSonic; zero external code was copied.

## Second-Byte CSR Literal Mask Index & Hoisted Post-Literal Grammar Transition (`#957`)

- **Clean-room references:** `jesdga95/basalt` PR `#2528` (MIT License, second-byte range splitting
  for large vocabulary buckets), *XGrammar* (`arXiv:2411.15100`, vocabulary preprocessing concepts),
  and *DOMINO* (`arXiv:2403.06988`, cross-token boundary constraint concepts). The `SecondByteBucket`
  CSR index, hoisted post-literal `allow_bitset_for_state` / `unique_allowed_token_in_state` paths
  in `crates/leansonic-core/src/grammar.rs`, and the formal equivalence proofs
  (`literal_one_byte_second_byte_split_equiv_957`, `literal_prefix_shared_next_state_equiv_957`) in
  `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## Guided Speculative Verify 40-Layer CUDA Graph + Same-Window Mask Overlap (`#958`)

- **Clean-room references:** *vLLM* (`Apache-2.0 License`, `vllm-project/vllm`, asynchronous forward
  dispatch overlapping CPU grammar bitmask generation before result wait), *XGrammar*
  (`arXiv:2411.15100`, CPU grammar mask / GPU forward overlap concepts), and *Strata* PR `#3800`
  (`MIT License`, per-row window token masks). The explicit `GuidedVerifyInput` deferred schedule,
  side-effect-bounded `build_guided_row_masks_958` helper, existing-Graph-replay overlap path with
  error-path `sync_compute()` host-buffer protection in `crates/leansonic-core/src/qwen4_mtp.rs` and
  `crates/leansonic-core/src/qwen4_gpu/slot_masks_897.rs`, and the formal non-interference /
  lifetime proofs (`guided_row_masks_independent_of_body_958`, `guided_overlap_head_equivalence_958`,
  `guided_overlap_gate_safety_958`, `guided_overlap_host_buffer_sync_before_drop_958`) in
  `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## CUDA X-Ray (`cuda-xray`) Profiling & Forensics Tooling (`v3.0.0` / `v3.1.0`)

- **Tooling reference:** *CUDA X-Ray* (`MIT License`, by Lasse / `Maxrio9` and Niklas Lenz /
  `Nipale-ai`, adapted from *Metal X-Ray* `jasontitus/metal-xray`, `MIT License`) used externally as
  an offline SASS/PTX occupancy-cliff forensics and profiling tool (`worker-status`, `chip-info`,
  `profile`, `analyze-trace`, `analyze`) to capture empirical Evidence bundles (`evidence/*.v1.json`)
  feeding LeanSonic's `Core/Hypotheses.lean` and `LowRustIR` dispatchers. Zero external code was
  copied into LeanSonic.

## Superseded Tail-Rewrite Parked Snapshot Reclamation (`#966`)

- **Clean-room inspiration:** *Strata* PR `#9888` (`MIT License`, `Niko1221/Strata`) for detecting
  and reclaiming tail-rewritten superseded parked snapshots in RAM and disk parking tiers before
  evicting unrelated sessions. The Lean 4 SSOT predicate and proofs (`isSupersededTailSnapshot966`,
  `superseded_tail_non_clobber_shared_root_966`, `superseded_tail_drop_preserves_budget_966`,
  `ir_is_superseded_tail_snapshot_966_exact`) in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`,
  the `LowRustIR` emitted helper in `crates/leansonic-core/src/generated_low_ir.rs`, and the
  `PromptParkPool` / `StreamingDiskParkStore` / `Q4SlotCacheManager` reclamation logic were
  authored completely from scratch for LeanSonic; zero external code was copied.

## JSON StringBody Pre-Classification & Post-Quote Suffix Grouping (`#968`)

- **Clean-room inspiration:** *XGrammar* PR `#1065` (`Apache-2.0 License`, `mlc-ai/xgrammar`,
  grouping post-closing-quote token suffixes to eliminate redundant grammar mask re-evaluation),
  with boundary-regression references *XGrammar* `#1189` and *Basalt* `#2777` (`MIT License`).
  The static `classify_string_body_token_968` classifier, `StringBodyCloseGroup` first-byte-indexed
  suffix table in `crates/leansonic-core/src/grammar.rs`, and the formal equivalence theorems
  (`string_body_grouped_accept_equiv_968`, `string_body_post_quote_suffix_state_equiv_968`) in
  `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## Single-GPU VMM Generic L2-ROP Lossless Compression (`#967`)

- **Clean-room inspiration:** *Basalt* Issue `#2804` (`MIT License`, `jesdga95/basalt`, referencing
  Blackwell L2-ROP hardware compression findings in `blackwellsmatter.com` note `#006`).
  The Lean 4 SSOT fail-closed selector (`selectVmmCompressionType967`, `select_vmm_compression_type_967_ir`,
  `vmm_compression_fail_closed_967`, `vmm_compression_granularity_conservation_967`,
  `vmm_compression_abi_offset_967`) in `spec/LeanSonic/Proofs/VramAdmission.lean` and the dynamic
  CUDA Driver API `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED` (`107`) /
  `cuMemGetAllocationPropertiesFromHandle` / opt-in `LEANSONIC_VMM_COMP_GENERIC` wiring in
  `crates/leansonic-core/src/cuda_ffi.rs` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## Guided Few-Allowed Direct Sparse BF16 LM-Head (`#969`)

- **Clean-room inspiration:** *Tessera* PR `#253` & `#291` (`Apache-2.0 License`, `kindlingai/tessera`,
  direct sparse candidate evaluation when grammar-allowed token count is small), with mask/fallback
  references *Strata* `#3800` (`MIT License`), *vLLM* `#65731` (`Apache-2.0 License`), *SGLang*
  `#54810` (`Apache-2.0 License`), and *NanoSpec* (`arXiv:2605.26444`). The zero-allocation by-value
  `Q4FewAllowedPlan969` kernel `q4_cert_head_few_allowed_bf16` in
  `kernels/include/qwen4/05_spec_verify_and_mask.cuh` (reusing `eval_exact_row_warp` with `±0`
  normalization), Rust extraction/dispatch in `crates/leansonic-core/src/qwen4_mtp.rs`, and formal
  equivalence proofs (`few_allowed_extract_mem_iff_969`, `few_allowed_sparse_argmax_equiv_969`) in
  `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## JSON Escaped `StringBody` 1-Byte-Stripped Suffix Grouping (`#986`)

- **Clean-room inspiration:** *XGrammar* (`arXiv:2411.15100`, `Apache-2.0 License`, context-independent
  precomputation and PR `#1065` parent-state transition; `#1190` delimiter-boundary regression reference)
  and *SGLang* PR `#50071` (`Apache-2.0 License`, speculative grammar state restoration comparison).
  The 1-byte-stripped `StringBody { escaped: true }` classifier, `31.20 KiB` `Arc`-shared
  `string_body_escaped_always_mask` / `string_body_escaped_close_groups` tables in
  `crates/leansonic-core/src/grammar.rs`, and the formal equivalence proofs
  (`string_body_escaped_grouped_accept_equiv_986`, `string_body_escaped_suffix_state_equiv_986`) in
  `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## `anyOf` / `Union` All-`StringBody` Shared Post-Quote Suffix Grouping (`#988`)

- **Clean-room inspiration:** *XGrammar* (`arXiv:2411.15100`, `Apache-2.0 License`, union-state mask
  composition and PR `#1065` parent-state suffix evaluation), with *Basalt* `#2301` (`MIT License`,
  heterogeneous-branch regression reference) and *vLLM* `#74201` (`Apache-2.0 License`, speculative
  verify/bonus row contract comparison). The zero-extra-memory `is_union_all_unescaped_string_body`
  fast path sharing `#968`'s `string_body_always_mask` / `string_body_close_groups` across all union
  branches in `crates/leansonic-core/src/grammar.rs` and the formal equivalence proofs
  (`union_parent_allowed_sound_988`, `union_string_body_grouped_accept_equiv_988`,
  `union_allowed_string_body_equiv_988`) in `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored
  completely from scratch for LeanSonic; zero external code was copied.

## `Frame::AnyJsonObj` Relative Brace-Depth 3-Mode Fast Mask (`#987`)

- **Clean-room inspiration:** *Basalt* `#2528` (`MIT License`, self-loop bulk token allowance),
  *XGrammar* (`arXiv:2411.15100`, `Apache-2.0 License`, context-independent pre-classification vs
  runtime re-evaluation; `#1189` multi-delimiter boundary regression reference), *DOMINO*
  (`arXiv:2403.06988`, token-boundary grammar state tracking), and *Strata* `#9244` (`MIT License`,
  per-verify-row mask layout comparison). The relative brace-depth 3-mode pre-classifier
  (`classify_any_json_obj_token_987`, `91.55 KiB` `Arc`-shared `any_json_obj_always_masks` +
  `any_json_obj_recheck_tids`, zero-allocation `can_accept_any_json_obj_bytes`) in
  `crates/leansonic-core/src/grammar.rs` and the formal proofs (`classify_any_json_obj_sound_987`,
  `any_json_obj_fast_mask_equiv_987`, `any_json_obj_parent_reach_depth_cond_987`) in
  `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## Mixed `anyOf` (`StringBody` + `Literal`/`LiteralUnion`) Complement-Filtered CPU Mask (`#1033`)

- **Clean-room inspiration:** *XGrammar* (`arXiv:2411.15100`, `Apache-2.0 License`, accepted/uncertain
  token partitioning; `#1138` enum/escape boundary reference), *DOMINO* (`arXiv:2403.06988`,
  token-boundary constrained decoding), *Basalt* (`MIT License`, `#2039` finite-choice mask concepts),
  *Strata* (`MIT License`, `#3800` speculative row mask concepts), *vLLM* (`Apache-2.0 License`), and
  *SGLang* (`Apache-2.0 License`). The `union_mixed_unescaped_string_body_and_literals` complement
  fast path in `crates/leansonic-core/src/grammar.rs` (`F ∨ (¬F ∧ firstAllowed ∧ R) = F ∨ R`, zero
  extra persistent RAM/VRAM) and the formal proofs (`union_mixed_complement_accept_equiv_1033`,
  `union_mixed_complement_argmax_equiv_1033`, `union_mixed_premature_close_counterexample_1033`) in
  `spec/LeanSonic/Proofs/GrammarBitset.lean` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## Restored Pre-Branch Anchor Preservation Across Same-Bucket Retries (`#1057`)

- **Clean-room inspiration:** *Strata* (`Niko1221/Strata`, PR `#10029`, `MIT License` — preserving a
  restored checkpoint when a trailing effort/retry turn resumes at the checkpoint boundary). The
  per-slot restored-checkpoint context (`slot_restored_ckpt_anchor` / `resolve_prompt_end_is_anchor`)
  in `crates/leansonic-cli/src/serve_qwen4.rs`, `pending_aligned64_snap_pos` in
  `crates/leansonic-core/src/qwen4_gpu/align64_snap_1032.rs`, and the formal Lean 4 specification,
  proofs, and `LowRustIR` guard (`shouldMarkPromptEndAnchorWithRestore1057`,
  `restored_anchor_preserved_same_bucket_retry_1057`, `new_bucket_advancement_promotes_anchor_1057`,
  `exact_pos_or_cold_preserves_base_anchor_1057`, `gdn_ckpt_should_mark_anchor_with_restore_1057_ir`)
  in `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskEvictAndPrefixReuse.lean` were authored
  completely from scratch for LeanSonic; zero external code was copied.

## Pre-Read `0-ULP` Eligibility Filter for NVMe Disk Prefix Restore (`#1059`)

- **Clean-room inspiration:** *Strata* (`Niko1221/Strata`, PR `#8512`, `MIT License`, restore-range
  validation), *Basalt* (`jesdga95/basalt`, PR `#1519`, `MIT License`, parked conversation + BPE
  respelling restore), *vLLM* (`PR #74489`, `Apache-2.0 License`, effective-length re-validation),
  *SGLang* (`PR #58682`, `Apache-2.0 License`, unused L3 transfer & read-budget avoidance), and
  *CacheGen* (`arXiv:2310.07240`, KV transfer cost analysis). The post-selection pre-read filter
  (`restore_longest_prefix_respelled_matching_with_post_filter`, `pre_read_rejects`,
  `pre_read_avoided_bytes`) in `crates/leansonic-core/src/nvme_prefix_cache.rs`, serving wiring in
  `crates/leansonic-cli/src/serve_qwen4.rs`, and formal Lean 4 theorems
  (`nvme_pre_read_filter_outcome_equiv_1059`, `nvme_pre_read_reject_zero_io_and_state_preserved_1059`,
  `nvme_pre_read_respell_eff_len_boundary_1059`) in
  `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskEvictAndPrefixReuse.lean` were authored
  completely from scratch for LeanSonic; zero external code was copied.

## Cold Single-Flight `0-ULP` Aligned Shared Prefix Boundary Selection (`#1058`)

- **Clean-room inspiration:** *Basalt* (`jesdga95/basalt`, PR `#2553`, `MIT License`, in-flight
  waiting guard), *vLLM* (`PR #72969` & `PR #74486`, `Apache-2.0 License`, `64`-aligned intermediate
  chunk boundary selection), *SGLang* (`PR #51944`, `Apache-2.0 License`, pre-divergence split
  position), and *Marconi* (`arXiv:2411.19379`, hybrid recurrent state checkpoint cost). LeanSonic's
  `O(1)` 4-probe globally optimal selector (`selectSingleFlightSharedPosPair1058`,
  `select_single_flight_shared_pos_pair_1058_ir`, and 5 formal soundness/optimality/LowRustIR
  theorems in `spec/LeanSonic/Proofs/HadamardKvStickySlot/SingleFlightAligned1058.lean`), multi-follower
  group selector (`select_single_flight_shared_pos_group_1058` in `crates/leansonic-core/src/sticky_slot.rs`),
  and scheduler admission/revalidation wiring in `crates/leansonic-cli/src/serve_qwen4.rs` were
  authored completely from scratch for LeanSonic; zero external code was copied.

## Short `IdleCached` Live Prefix vs Longer `ExactFp32` Checkpoint Selection (`#1046`)

- **Clean-room inspiration:** *Strata* (`Niko1221/Strata`, PR `#9153`, `MIT License`, resident
  priority & restore-position verification), *vLLM* (`PR #68966` & `RFC #74727`, `Apache-2.0
  License`, longest hybrid-aligned prefix selection), and *Marconi* (`arXiv:2411.19379`, hybrid
  state restore vs recomputation cost tradeoff). LeanSonic's side-effect-free selector
  (`shouldPreferLongerIdleCkpt1046`, `should_prefer_longer_idle_ckpt_1046_ir`, and 5 formal Lean 4
  theorems in `spec/LeanSonic/Proofs/HadamardKvStickySlot/IdleCkptCostSelect1046.lean`),
  targeted slot acquisition helpers (`peek_exact_idle_strict_reuse_len_filtered`,
  `peek_best_idle_checkpoint_candidate_filtered`, `acquire_specific_idle_checkpoint_slot` in
  `crates/leansonic-core/src/sticky_slot.rs`), and serving wiring in
  `crates/leansonic-cli/src/serve_qwen4.rs` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## Two-Stage Cold Single-Flight Publication for Bimodal LCP Groups (`#1045`)

- **Clean-room inspiration:** *Basalt* (`jesdga95/basalt`, PR `#2553`, `MIT License`, waiting on
  longer pending prefix beyond an earlier published boundary), *SGLang* (`sgl-project/sglang`,
  Issues `#48963` / `#53511`, `Apache-2.0 License`, per-admission-round prefix overlap planning),
  *RadixAttention* (`arXiv:2312.07104`), and *Marconi* (`arXiv:2411.19379`). LeanSonic's bounded
  two-stage publication proofs (`canEnableTwoStageSingleFlight1045`, `shouldKeepWaitingStage21045`,
  and 7 formal Lean 4 theorems + `LowRustIR` in
  `spec/LeanSonic/Proofs/HadamardKvStickySlot/TwoStageSingleFlight1045.lean`), bimodal planner
  (`plan_two_stage_single_flight_1045` in `crates/leansonic-core/src/sticky_slot.rs`), and
  generation-guarded scheduler wiring in `crates/leansonic-cli/src/serve_qwen4.rs` were authored
  completely from scratch for LeanSonic; zero external code was copied.

## Pre-Eviction `#1032` `0-ULP` Unrestorable Auto-Park Filter (`#1067`)

- **Clean-room inspiration:** *Strata* (`Niko1221/Strata`, PR `#9888`, `MIT License`), *Basalt*
  (`jesdga95/basalt`, PR `#2759`, `MIT License`), *vLLM* (`RFC #73445` / `PR #73447`, `Apache-2.0
  License`), *SGLang* (`PR #54325`, `Apache-2.0 License`), *Marconi* (`arXiv:2411.19379`), and
  *SARIA* (`arXiv:2610.31169`, selective SSD persistence). LeanSonic's universal unrestorability
  proofs (`canAutoParkZeroUlp1067`, `pre_evict_1067_false_implies_unrestorable_forall`, and
  `can_auto_park_zero_ulp_1067_ir` in
  `spec/LeanSonic/Proofs/HadamardKvStickySlot/PreEvictZeroUlp1067.lean`) and pre-D2H eviction
  wiring in `crates/leansonic-cli/src/serve_qwen4.rs` were authored completely from scratch for
  LeanSonic; zero external code was copied.

## Cold Bimodal Admission Leader Swap (`candidates[0]` vs `[1]`, `#1075`)

- **Clean-room inspiration:** *vLLM* (`PR #72311`, `Apache-2.0 License`, pending-queue prefix
  grouping & head fairness), *PEEK* (`arXiv:2607.02525`), *LLM Query Scheduling with Prefix Reuse
  and Latency Constraints* (`arXiv:2502.04677`), *SGLang* (`#48963`, `PR #54883`, `Apache-2.0
  License`), *Basalt* (`PR #2553`, `MIT License`), and *Strata* (`PR #6196`, `MIT License`).
  LeanSonic's bounded 2-candidate cold leader swap proofs (`shouldSwapBimodalLeader1075`,
  `should_swap_bimodal_leader_1075_ir`, and 5 formal Lean 4 theorems in
  `spec/LeanSonic/Proofs/HadamardKvStickySlot/BimodalLeaderSwap1075.lean`), linear-scan helper
  (`should_swap_cold_bimodal_leader_1075` in `crates/leansonic-core/src/sticky_slot.rs`), and
  pre-slot `incoming.swap(0, 1)` scheduler wiring in `crates/leansonic-cli/src/serve_qwen4.rs`
  were authored completely from scratch for LeanSonic; zero external code was copied.

## Episodic Recall Atomic `<tools>` JSON Chunking & Budget-Gated MMR (`#1083`)

- **Clean-room inspiration:** *Tessera* (`kindlingai/tessera`, PR `#3526`, `MIT License` —
  budget-gated MMR stopping for `top_k >= 8` after `>= 6` chunks, atomic `<tools>...</tools>`
  JSON function-schema chunking, and Turn-1 overflow system/tool preamble recall). LeanSonic's
  Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/ServingAndPrompt/EpisodicRecall1083.lean`, 7 formal
  theorems + 6 `LowRustIR` guards) and clean-room Rust implementation in
  `crates/leansonic-core/src/episodic_recall.rs` (`0 B` payload LRU preserved) were authored
  completely from scratch for LeanSonic; zero external code was copied.

## Front Interior Prefix Checkpoint Protection & Multi-Offset Edit Tracking (`#1082`)

- **Clean-room inspiration:** *TensorFold* (`ashhart/TensorFold`, Issue `#10119`, `Apache-2.0
  License` — problem report documenting repeated `80K+` full re-prefill when coding-agent
  harnesses rewrite volatile front injected blocks). LeanSonic's 3-role `GdnCheckpointRole`
  (`TurnEnd` / `TurnAnchor` / `FrontInteriorAnchor`) proofs, multi-offset monotonic front-boundary
  promotion proofs (`spec/LeanSonic/Proofs/HadamardKvStickySlot/FrontAnchorEdit1082.lean`, 7
  formal theorems + 8 `LowRustIR` guards), and clean-room wiring in
  `crates/leansonic-core/src/sticky_slot.rs` and `crates/leansonic-core/src/qwen4_gpu/multiseq.rs`
  were authored completely from scratch for LeanSonic; zero external code was copied.

## Multi-IdleCached Eligibility-Before-Longest Selection (`#1084`)

- **Clean-room inspiration:** *Basalt* (`jesdga95/basalt`, PR `#1725`, `MIT License`), *Strata*
  (`Niko1221/Strata`, PR `#9153`, `MIT License`), *vLLM* (`PR #72614`, `Apache-2.0 License`),
  *SGLang* (`PR #57671`, `Apache-2.0 License`), and *Marconi* (`arXiv:2411.19379`) — filtering
  recurrent/hybrid prefix candidates for eligibility before selecting the longest match rather
  than falling back to cold prefill when the longest candidate is ineligible. LeanSonic's Lean 4
  proofs (`spec/LeanSonic/Proofs/HadamardKvStickySlot/IdleMultiSelect1084.lean`, 6 formal theorems
  + `idle_candidate_better_1084_ir`), `StickySlotTable::acquire_with_eviction_info_respelled_filtered`,
  and `serve_qwen4.rs` wiring were authored completely from scratch for LeanSonic; zero external
  code was copied.

## Active Published Checkpoint vs Shorter IdleCached Checkpoint Comparison (`#1085`)

- **Clean-room inspiration:** *Basalt* (`jesdga95/basalt`, PR `#1725`, `MIT License`), *Strata*
  (`Niko1221/Strata`, PR `#9153`, `MIT License`), *HiState* (`arXiv:2610.41508`), and *Marconi*
  (`arXiv:2411.19379`) — comparing an existing shorter idle checkpoint against a longer already-
  published checkpoint on another slot before restoring, separating KV sharing range from recurrent
  state acquisition cost while keeping LeanSonic's `#1032` `0-ULP` boundary contract. LeanSonic's
  Lean 4 proofs (`spec/LeanSonic/Proofs/HadamardKvStickySlot/ActiveVsIdleCkpt1085.lean`, 5 formal
  theorems + `should_prefer_active_ckpt_over_idle_1085_ir`), Free-only destination clone wiring in
  `sticky_slot.rs` and `serve_qwen4.rs` were authored completely from scratch for LeanSonic; zero
  external code was copied.

## Tight-Budget NVMe Disk-Tier Pop-Before-Park Swap (`#1097`)

- **Clean-room inspiration:** *vLLM* (`RFC #66782` / `PR #74198`, `Apache-2.0 License` — KV storage
  capacity-aware swap & read-before-evict ordering), *SGLang* (`PR #42488`, `Apache-2.0 License`),
  *Basalt* (`jesdga95/basalt`, `#2581`, `MIT License` — strict disk budget accounting across
  in-flight reads and queued writes), and *Strata* (`Niko1221/Strata`, `PR #9550`, `MIT License`).
  LeanSonic's Lean 4 SSOT formal specification and `LowRustIR` guards
  (`spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskPopBeforePark1097.lean`:
  `should_disk_pop_before_park_1097_ir`, `host_ram_admits_disk_preread_1097_ir`, `#830`/`#1022`
  disk-budget conservation, GPU overwrite order, and fail-closed unlink rollback proofs), exact
  zero-VRAM `exact_stream_park_bytes`, `try_take_for_tight_swap_1097`, and `serve_qwen4.rs`
  tight-swap wiring were authored completely from scratch for LeanSonic; zero external code was
  copied.

## PromptParkPool Pre-Take `#1032` Guard & Non-Destructive Rejection (`#1098`)

- **Clean-room inspiration:** *Strata* (`Niko1221/Strata`, PR `#9550`, `MIT License` — separating
  temporary restore rejection from corrupt entry purging), *Basalt* (`jesdga95/basalt`, PR `#1862`,
  `MIT License` — preserving reusable per-branch history across non-reusable turns), *SGLang*
  (`#45400`, `Apache-2.0 License`), *Marconi* (`arXiv:2411.19379`), and *HiState*
  (`arXiv:2610.41508`). LeanSonic's Lean 4 SSOT formal specification and `LowRustIR` guard
  (`spec/LeanSonic/Proofs/HadamardKvStickySlot/RamPreTakeGuard1098.lean`:
  `should_take_parked_ram_entry_1098_ir`, rejection state invariance, `#728` acceptance capacity
  conservation, and fail-closed provenance/mode discipline), `ParkedPromptEntry` provenance fields,
  `PromptParkPool::take_longest_prefix_respelled_matching_if`, and `serve_qwen4.rs` wiring were
  authored completely from scratch for LeanSonic; zero external code was copied.

## NVMe Oversized Incoming Snapshot Parent Protection (`#1150`)

- **Clean-room inspiration:** *Basalt* (`jesdga95/basalt`, PR `#3040`, `MIT License` — pre-checking
  single-snapshot budget & reclaimable headroom before mutating existing cache state), *Strata*
  (`Niko1221/Strata`, PR `#9668`, `MIT License` — distinguishing reclaimable free-space shortage
  from total capacity overflow), *SGLang* (`sgl-project/sglang`, PR `#58997`, `Apache-2.0 License` —
  single-entry capacity ceiling guard), and *SARIA* (`arXiv:2610.31169`). LeanSonic's Lean 4 SSOT
  specification and `LowRustIR` guard
  (`spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskOversizedParentGuard1150.lean`:
  `can_proceed_disk_park_superseded_1150_ir`, `y > D` / unknown-size / zero-byte non-destructiveness
  and `y = D` pass proofs), `StreamingDiskParkStore::can_fit_in_total_budget_1150`, and
  `serve_qwen4.rs` pre-`#966` two-tier guards were authored completely from scratch for LeanSonic;
  zero external code was copied.

## NVMe Same-Key Same-Size Overwrite Pre-Eviction Reclaim (`#1151`)

- **Clean-room inspiration:** *Basalt* (`jesdga95/basalt`, PR `#3040`, `MIT License` — capacity
  headroom reservation and reuse-count inheritance across overwrite), *vLLM* (`PR #66708`,
  `Apache-2.0 License` — existing-copy detection), *SGLang* (`#58987` / `PR #58997`, `Apache-2.0
  License` — post-reclaim existence & headroom re-verification), and *Marconi*
  (`arXiv:2411.19379`). LeanSonic never skips write/SHA-256 verification on apparent duplicate keys;
  instead, its Lean 4 SSOT specification and `LowRustIR` guard
  (`spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskSameKeyReclaim1151.lean`:
  `can_reclaim_same_key_overwrite_1151_ir`, physical `#1119`-confirmed reclaim before
  `evict_lru_for_write`, fail-closed abort on unlink failure without evicting unrelated `X`, and
  unique-billing proofs) and `StreamingDiskParkStore` wiring were authored completely from scratch
  for LeanSonic; zero external code was copied.

## REAP Binary Direct-Slice Expert Pruning & Opt-In Dynamic Routing Cutoff (`#1146`)

- **Clean-room conceptual inspiration:** Community MoE compression reports on zero-requantization
  binary direct-slice expert pruning with 100% SHA-256 retained-slice byte verification
  (`@rna4219`, REAP output-contribution slicing) and opt-in cumulative routing probability cutoff
  (`@sudoingX`, default OFF for strict `0-ULP` non-interference). LeanSonic's Lean 4 SSOT formal
  proofs (`spec/LeanSonic/Proofs/ServingAndPrompt/ReapExpertPruning1146.lean`:
  `reap_keep_plan_valid_1146_ir`, `reap_dynamic_prune_enabled_1146_ir`,
  `reap_dynamic_keep_expert_1146_ir`, byte conservation, disjoint slice bounds, and top-1
  retention proofs), pure-Rust zero-dependency SafeTensors direct-slice engine & SHA-256 verifier
  (`crates/leansonic-core/src/reap_prune.rs`), and CLI `reap-prune` subcommand were authored
  completely from scratch for LeanSonic; zero external code was copied.

## NVMe Same-Key Verified Full-Byte Skip-Write Reuse (`#1163`)

- **Clean-room inspiration:** *Strata* (`Niko1221/Strata`, PR `#9608`, `MIT License` — existing-state
  eviction skip decision), *Basalt* (`jesdga95/basalt`, PR `#1778`, `MIT License` — store placement),
  *vLLM* (`vllm-project/vllm`, PR `#73995`, `Apache-2.0 License` — avoiding redundant block writes),
  *SGLang* (`sgl-project/sglang`, `#58987` / PR `#58997`, `Apache-2.0 License` — re-verification and
  zero-write accounting), *SARIA* (`arXiv:2610.31169`), and *HiState* (`arXiv:2610.41508`). Unlike
  hash-only or metadata-only skip checks, LeanSonic requires **100% full-byte payload equality**
  plus header, chunk-chained SHA-256 (footer & registered), strict EOF, and unchanged pinned
  `(dev, ino)` across 8 chunk-interleaved compare lanes inside the existing `<= 32 MiB` staging
  buffer (`0 B` extra allocation). Its Lean 4 SSOT proofs
  (`spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskSameKeyVerifySkip1163.lean`:
  `can_attempt_same_key_verify_skip_1163_ir`, `can_commit_same_key_skip_write_1163_ir`, zero-write
  accounting conservation, KV/recurrent boundary sensitivity, and `<= 32 MiB` multi-lane staging
  cap), `Sha256Incremental`, and `StreamingDiskEvictor::verify_existing_session_exact_1163` were
  authored completely from scratch for LeanSonic; zero external code was copied.

## HTTP Disconnect `POLLRDHUP` Probe & Slowloris Cumulative Ingress Bounds (`#1171`)

- **Clean-room inspiration:** *Basalt* (`jesdga95/basalt`, PR `#3146`, `MIT License` — detecting
  client disconnect via `POLLRDHUP` behind unread `MSG_PEEK` bytes) and *TensorFold*
  (`ashhart/TensorFold`, PR `#10284`, `Apache-2.0 License` — cumulative Slowloris header/body
  ingress duration and rate bounds). LeanSonic's Lean 4 SSOT proofs & `LowRustIR` predicates
  (`spec/LeanSonic/Proofs/ServingAndPrompt/HttpDisconnectAndSlowloris1171.lean`:
  `is_peer_disconnected_probe_1171_ir`, `http_header_deadline_exceeded_1171_ir`,
  `http_ingress_budget_exceeded_1171_ir`), non-consuming Linux `poll(POLLRDHUP)` / macOS
  `kqueue(EVFILT_READ EV_EOF)` probe, and bounded `408 Request Timeout` ingress loops in
  `crates/leansonic-core/src/serving/http_server.rs` were authored completely from scratch for
  LeanSonic; zero external code was copied.

## Inkling-2-Mini Omitted-Boundary & `200_005` Tool-Call Decoding + Qwen4 `<think>`-Internal `<tool_call>` Recovery (`#1172`)

- **Clean-room inspiration:** *Strata* (`Niko1221/Strata`, PR `#10163` & Issue `#10174`, `MIT License`
  — recovering tool calls across omitted `<|message_model|>` / `<|end_message|>` boundaries and
  complete inline `<tool_call>` blocks inside unclosed `<think>` reasoning). LeanSonic's Lean 4
  SSOT proofs & `LowRustIR` state machine
  (`spec/LeanSonic/Proofs/ServingAndPrompt/InklingAndQwenToolCalls1172.lean`:
  `inkling_channel_step_next_*_1172_ir`, `inkling_channel_emit_target_1172_ir`,
  `qwen_should_recover_reasoning_tool_calls_1172_ir`, `forbid_thinking` / `answer_complete`
  trace invariants, and `TOK_CONTENT_TOOL_JSON = 200_005` registration in
  `INKLING2_CONTROL_TOKEN_IDS`), zero-dependency `parse_inkling_json_tool_calls`, and fail-closed
  `recover_qwen4_reasoning_tool_calls_1172` were authored completely from scratch for LeanSonic;
  zero external code was copied.

## NVMe Opt-In Parallel `pread` + Immediate Per-Chunk SHA-256 Restore (`#1173`)

- **Clean-room inspiration:** *SGLang* (`sgl-project/sglang`, PR `#44776` & Issue `#53712`,
  `Apache-2.0 License` — bounded parallel storage read with full-join input-order return),
  *vLLM* (`vllm-project/vllm`, PR `#70902`, `Apache-2.0 License` — bounded concurrent offload
  loading), *Basalt* (`jesdga95/basalt`, PR `#2705`, `MIT License` — positional offset disk KV
  reads), *Strata* (`Niko1221/Strata`, PR `#7581`, `MIT License` — restore source selection),
  *KVStream* (`arXiv:2610.31827`), and *SARIA* (`arXiv:2610.31169`). LeanSonic's Lean 4 SSOT
  proofs (`spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskRestoreParallelPread1173.lean`:
  contiguous `[floor(jN/W), floor((j+1)N/W))` and interleaved `c % W` disjointness/coverage,
  checked `24 + c*stride` chunk and `24 + payload_len` footer offsets, `<= 4` worker cap, and
  `LowRustIR` emission) and safe `split_at_mut` + `FileExt::read_at` opt-in parallel restore paths
  in `crates/leansonic-core/src/nvme_prefix_cache.rs` were authored completely from scratch for
  LeanSonic; zero external code was copied.

## BF16 Subnormal Single-Rounding Lattice Audit (`#1181`)

- **Clean-room inspiration:** Shuqing Zhao, *Formally Verified Synthesizable Floating-Point Data
  Types in ARCH HDL* (`arXiv:2607.23715`, `CC BY-SA 4.0` — exact dyadic rational rounding concept)
  and Robert Joseph George, Will Adkisson, & Anima Anandkumar, *FloatLib* (`arXiv:2609.19352v2`,
  `CC BY 4.0` — bit-exact rounded pattern comparison including signed zero). LeanSonic's
  `certunda_bf16_subnormal_lattice_1181` Lean 4 proof and single-rounded subnormal branch in
  `crates/leansonic-core/src/qwen4_gpu/cert_rounding.rs` were authored from scratch; zero external
  code was copied.

## Clean-Room `SESpec` + `AuXSpec` Pilot (`#1198`)

- **Clean-room conceptual inspiration (zero external code copied):** *SESpec* (Yang et al.,
  `arXiv:2506.09550`, idea citation only — bounded template candidate generation and formal
  proof filtering) and *AuXSpec* (Wang et al., `arXiv:2611.21421`, executable-mirror parity
  check concept only — no model training). LeanSonic's `spec/LeanSonic/Proofs/BytecodeSsot1198.lean`
  and `tools/sespec_pilot_1198.py` were authored completely from scratch for LeanSonic.

## Opt-In Linux `MADV_HUGEPAGE` (2 MiB THP) on `DirectSplitRead` Restore Buffers (`#1183`)

- **Clean-room inspiration:** *Strata* (`Niko1221/Strata`, PR `#3980` / Issue `#1958`, `MIT License`
  — inward 2 MiB-aligned `madvise` bounds), *Basalt* (`jesdga95/basalt`, Issue `#1283` / PR `#1454`,
  `MIT License` — synchronous `thp/defrag` hazard caution), *vLLM* (`vllm-project/vllm`,
  PR `#74138`, `Apache-2.0 License`), and *SGLang* (`sgl-project/sglang`, PR `#45494`,
  `Apache-2.0 License`). LeanSonic's Lean 4 SSOT alignment module
  (`spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskRestoreThp1183.lean`) and opt-in
  `LEANSONIC_DISK_RESTORE_THP` wiring in `crates/leansonic-core/src/nvme_prefix_cache.rs` were
  authored completely from scratch for LeanSonic; zero external code was copied.

## Speculative Mid-Block Stop / Cancel / Budget-Close Tail Hardening (`#1210`)

- **Clean-room self-audit inspiration:** *Tessera* (`kindlingai/tessera`, PR `#3741`,
  `MIT License` — truncating speculative tails at the last delivered token). LeanSonic's Lean 4
  SSOT guards (`spec/LeanSonic/Proofs/ServingAndPrompt/SchedulerAndSse.lean`:
  `spec_effective_draft_cap_1210_ir`, `spec_tail_cache_eligible_1210_ir`,
  `spec_verify_keep_1210_ir`) and tail/budget-close fixes in
  `crates/leansonic-cli/src/serve_qwen4.rs` and `crates/leansonic-cli/src/serve_batch.rs` were
  authored completely from scratch for LeanSonic; zero external code was copied.

## Qwen4 `t = 1..2` Tail-Only Prefill & `#1032`/`#1058` Early-Allow Fixes (`#1207`)

- **Clean-room references (idea/paper citation only):** *Strata* (`Niko1221/Strata`, PR `#10193`,
  `MIT License` — boundary selection retaining suffix rows), *Basalt* (`jesdga95/basalt`,
  PR `#3038`, `MIT License` — effective step and chunk lengths), *vLLM* (`vllm-project/vllm`,
  PR `#74336`, `Apache-2.0 License` — avoiding row-count-dependent reduction changes), *SGLang*
  (`sgl-project/sglang`, Issue `#47213` / PR `#48425`, `Apache-2.0 License` — recurrent-state
  recomputation fallback), *BlockLock* (`arXiv:2611.06977` — execution-shape reproducibility), and
  *HiState* (`arXiv:2610.41508` — hybrid recurrent-state retention and restore boundaries). All
  Lean 4 specs (`DiskEvictAndPrefixReuse.lean`, `SingleFlightAligned1058.lean`,
  `LiveSplitPrefixReuse1193.lean`) and Rust/CUDA wiring were authored completely from scratch for
  LeanSonic; zero external code was copied.

## Wave-Adaptive Thread-Block Cluster QSA Top-512 (`#1209`)

- **Clean-room architectural inspiration:** *Basalt* (`jesdga95/basalt`, PR `#3248`,
  `MIT License` — adapting QSA top-k cluster width `CL_N ∈ {8, 4, 2}` to one GPU wave via runtime
  `cuOccupancyMaxActiveClusters`) and *TensorFold* (`ashhart/TensorFold`, PR `#10369`,
  `Apache-2.0 License` — CUDA Graph DSMEM capture safety fallback). LeanSonic's pure inline-PTX
  cluster kernel (`q4_pf_qsa_select_top512_cluster_{8,4,2}` with ascending `blk_idx` tie-breaking),
  `CrossSkuPortability.lean` proofs (`select_qsa_cluster_width_1209_ir`), and `cuda_ffi.rs` launch
  wrappers were authored completely from scratch for LeanSonic; zero external code was copied.

## Muse-Glimmer-1.5-30B-NVFP4 & DFlash-2 Native Blackwell Support

- **Clean-room specification & oracle reference:** *Muse-Glimmer-1.5*
  (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` & `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`)
  and *muse-inference* (`meta-models/muse-inference`, `Apache-2.0 License`, used strictly as an
  isolated black-box Gate 3 greedy-token oracle and rival performance benchmark) together with
  public Hugging Face `transformers` (`Apache-2.0 License`) model architecture metadata.
  LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/MuseGlimmer.lean`), Blackwell
  `sm_120a` native `mxf4nvf4.m16n8k64` 2-stage `cp.async.cg` CUDA kernels
  (`kernels/muse_glimmer_sm120.cu`, `kernels/muse_glimmer_dflash2_sm120.cu`), and Rust GPU engine
  (`crates/leansonic-core/src/muse_glimmer_gpu/`) were authored completely from scratch under
  LeanSonic's MIT license; zero external code was copied.
- **Clean-room screening inspiration (`#1237`):** *Tessera* (`kindlingai/tessera` PR `#3887`,
  MIT License — BF16 tensor-core INT4 LM-head screening for Muse-Glimmer-1.5 30B DFlash-2 batches).
  LeanSonic formalized strict-monotone `softcap` invariance (`strict_monotone_preserves_lex_argmax`,
  `strict_monotone_preserves_topK` in `spec/LeanSonic/Proofs/CertifiedHead.lean`), removed
  `STACK:16` from `mg_df2_top16_part`, parallelized `mg_df2_top16_merge` to 1 warp, and empirically
  verified that `Muse-Glimmer-1.5`'s already-NVFP4 `lm_head` (`756.5 MB`, `95.7%` of measured
  GDDR7 read-only peak) has isotropic `cos_max = 0.165–0.179 < 0.407` (`2-bit` proxy residual),
  making a two-pass Cauchy-Schwarz proxy strictly slower than single-pass `mxf4nvf4`. Zero external
  code was copied.
- **PTX floating-point contract auditing architecture (`#1247`):** *CuVerFlo: An Agentic Harness
  for Generating Formally Verified Rust CUDA Kernels* (`arXiv:2612.29125`, Dec 2026 / LLM4Code
  2027). Referenced conceptually only for compiled-PTX prohibited/precision-degrading instruction
  scanning (`.ftz`, `.approx`, `.rz`/`.rm`/`.rp`) in `spec/LeanSonic/Proofs/PtxKernelSafety.lean`
  and `tools/audit_ptx_lean.py`; zero external code copied.
- **Exact superaccumulator rounding reference (`#1246`):** Radford M. Neal, *Fast exact summation
  using small and large superaccumulators* (`arXiv:1505.05571`, May 2015, public paper). Referenced
  conceptually only for fixed-point exact summation with a single final IEEE-754 RNE rounding in
  `crates/leansonic-core/src/qwen4_gpu/cert_rounding.rs` (`ExactSuperAcc`); counterexample and
  implementation authored independently with zero external code copied.
- **Bare channel-header audit (`#1261`):** Issue report *Basalt* (`jesdga95/basalt#3490` / `#3514`,
  MIT License — Muse-Glimmer bare `to=<recipient><|message|>` transitions without preceding
  `<|start|>`/`<|eom|>`). LeanSonic's bounded streaming holdback decoder (`MgChannelDecoder` in
  `crates/leansonic-cli/src/serve_muse_glimmer.rs`) and Lean 4 `LowRustIR` non-leakage proofs
  (`ir_mg_bare_to_self_never_leaks_visible_1261` in `spec/LeanSonic/Proofs/MuseGlimmerSsot1236.lean`)
  were authored completely from scratch; zero external code was copied.
- **Non-final prefill last-layer KV-only early stop (`#1262`):** Conceptual references *vLLM*
  (`vllm-project/vllm#68283`, Apache-2.0 License) and *SGLang* (`sgl-project/sglang#50924` /
  `#51122`, Apache-2.0 License) for omitting unread final-layer attention/FFN work on non-final
  chunked prefill iterations. LeanSonic's explicit `prefill_kv_only` guard, Layer-51 KV-write
  early exit (`crates/leansonic-core/src/muse_glimmer_gpu/mod.rs`), and Lean 4 `LowRustIR` safety
  proofs (`ir_mg_prefill_stop_only_at_final_global_layer_1262` in
  `spec/LeanSonic/Proofs/MuseGlimmerSsotV370.lean`) were authored completely from scratch; zero
  external code was copied.
- **Long-context solo DFlash-2 adaptive verification width (`#1260`):** Clean-room architectural
  inspiration from *Basalt* (`jesdga95/basalt#3519`, MIT License — *museglimmer: size solo
  verification trees by expected throughput*). LeanSonic's top-16 softmax probability emission in
  `mg_df2_select` (`kernels/muse_glimmer_dflash2_sm120.cu`), 4-bucket `{2,4,8,16}` lazy CUDA Graph
  controller (`SoloAdaptiveVerifyController` in `crates/leansonic-core/src/muse_glimmer_gpu/mod.rs`),
  single-wave Split-KV / `cuBLASLt` `lm_head` dispatch, and Lean 4 `LowRustIR` proofs
  (`MuseGlimmerSsotV370.lean`) were authored completely from scratch; zero external code was copied.
- **DFlash-2 single-quantization fused QKV & 5-layer K/V commit (`#1256`):** Clean-room architectural
  inspiration from *Strata* (`Niko1221/Strata#8836`, MIT License), *Basalt* (`jesdga95/basalt#3307`,
  MIT License), *SGLang* (`sgl-project/sglang#53266`, Apache-2.0 License), *vLLM*
  (`vllm-project/vllm#51581` / `#51684`, Apache-2.0 License), and public papers *DFlash*
  (`arXiv:2602.06036`) & *Kernel Fusion for Deep Learning* (`arXiv:2007.01277`). LeanSonic's
  `mg_nvfp4_w4a4_df2_qkv_b16_f32` (`192`-CTA fused Q+K+V), `mg_nvfp4_df2_kv5l_gemv_f32` /
  `mg_nvfp4_w4a4_df2_kv5l_b16_f32` (10-matrix batched 5-layer K/V projections), 3D
  `mg_df2_ctx_kv_commit_5l` (`grid=(8, B, 5)`), and Lean 4 SSOT capacity/CTA proofs
  (`MuseGlimmerSsotV370.lean`) were authored completely from scratch; zero external code was copied.
- **Mistral 5 / `NemoChonk-Nano-95B-A7B-Preview` clean-room Blackwell architecture (`#1270`):**
  Clean-room mathematical specification references from *llama.cpp* (`ggml-org/llama.cpp#35028`,
  MIT License — hybrid 72-sublayer `M`/`*`/`-`/`E` mapping, Wide Residual `3`-stream equations,
  GDP `r=3` Householder update reordering, and Tekken v15 chat template) and *vLLM*
  (`vllm-project/vllm#75326`, Apache-2.0 License — Clamped Squared-ReLU `scale=16`, Shortcut Latent
  MoE `NORMALIZED_SIGMOID` score-space bias routing, Lightning Indexer `top_k=2048`). LeanSonic's
  Lean 4 algebraic `MXFP4 (UE8M0) -> NVFP4 (UE4M3 + scale2)` proofs (`NemoChonk.lean`), half-rate
  NVFP4 SM120 MoE kernels (`kernels/nemochonk_sm120.cu`), zero-dependency Tekken v15 tokenizer,
  `cuBLASLt` BF16 batched prefill, register-resident chunked GDP, Split-KV `uint4` MQA, and
  full-step CUDA Graph decode engine (`crates/leansonic-core/src/nemochonk_gpu/`) were authored
  completely from scratch; zero external code was copied.
- **Mengdi Wu, Sreeram Vennam, Stephen Mell, Alex Aiken, Oded Padon, Zhihao Jia et al. (`SentryWard`, `#1281`):**
  *SentryWard: Formal Verification of Warp-Specialized GPU Kernels* (`arXiv:2611.33817`, **CC BY 4.0**;
  `gpu-verifier/sentryward`, **Apache-2.0 License**) — Clean-room adaptation of schedule-independent
  asynchronous transaction (`mbarrier.arrive.expect_tx` / `try_wait`) happens-before verification in
  `spec/LeanSonic/Proofs/PtxKernelSafety.lean` and `tools/audit_ptx_lean.py`; zero external code copied.
- **Zheyuan Chen, Simon Kagle, Tiago Cogumbreiro, Tyler Sorensen (`WarpDRF`, `#1281`):**
  *WarpDRF: The Unwritten Contract of GPU Warp Programming* (`arXiv:2610.07541`, **CC BY 4.0**) —
  Clean-room adaptation of formal data-race-freedom participant-mask and non-divergent execution
  contracts for GPU warp primitives (`shfl.sync`, `vote.sync`, `redux.sync`, `bar.warp.sync`,
  `mma.sync`) in `spec/LeanSonic/Proofs/PtxKernelSafety.lean` and `tools/audit_ptx_lean.py`; zero
  external code copied.
- **SmallTide v0.4.3 (`#1303`):** Clean-room architectural concept inspiration from public release
  notes on live OS free-VRAM monitoring ("Elastic VRAM") and zero-requantization 16 GB consumer GPU
  MoE streaming for `Mistral-5-Nano (NemoChonk-Nano-95B-A7B)`. LeanSonic's Lean 4 hysteresis &
  step-boundary-only VMM granule proofs (`spec/LeanSonic/Proofs/NemoChonkElasticVram1303.lean`),
  CUDA VMM `trim_to_bytes`/`ensure_mapped_rw_bytes_uninit` (`cuda_ffi.rs`), AVX2+FMA cold-MoE
  acceleration (`cpu_moe.rs`), and 16 GB auto-recipe (`nemochonk_gpu/`) were authored completely
  from scratch; zero external code was copied.
- **TensorFold (`ashhart/TensorFold`, Apache-2.0 License — Issue `#11035` / PR `#11109`, LeanSonic `#1310`):**
  Clean-room conceptual inspiration for `Muse-Glimmer-1.5` ATEM (`<atem:function_calls>` /
  `<atem:invoke>`) tool-call extraction, doubled recipient-name (`x.x`) unwrapping, markdown
  code-fence non-extraction guard, and OpenAI `tools` / `finish_reason: "tool_calls"` channel
  separation. LeanSonic's Lean 4 SSOT proofs (`MuseGlimmerSsot1236.lean`) and streaming Rust
  decoder (`serve_muse_glimmer.rs`, `serving/mod.rs`) were authored completely from scratch; zero
  external code was copied.
- **Basalt (`jesdga95/basalt`, MIT License — PR `#3855`, LeanSonic `#1311`):**
  Clean-room conceptual inspiration for `Muse-Glimmer-1.5` greedy pattern extrapolation + wide
  verification (`B = 32..64`), full-accept `DFlash-2` draft pass skipping, and shared K/V sliding-window
  ring index computation in attention kernels. LeanSonic's Lean 4 SSOT proofs (`MuseGlimmerSsot1236.lean`),
  `MuseGlimmerGpuEngine` wide verify graphs (`muse_glimmer_gpu/`), and `mg_gqa16_*` shared ring-offset
  prefetch (`kernels/muse_glimmer_sm120.cu`) were authored completely from scratch; zero external code
  was copied.
- **BorrowSanitizer (`arXiv:2612.19480`, CC BY 4.0; `BorrowSanitizer/bsan`, Apache-2.0 OR MIT — Ian McCormack, Molly MacLaren, Rafayel Amirkhanyan, Ryan Hung, Shinhae Kim, Jonathan Aldrich, Joshua Sunshine; LeanSonic `#1318`):**
  Clean-room conceptual inspiration for cross-language Rust ⇄ CUDA/C FFI pointer-provenance tracking
  and Tree Borrows non-aliasing / protected in-flight DMA contracts. LeanSonic's Lean 4 SSOT proofs
  (`spec/LeanSonic/Proofs/FfiBorrowContract.lean`), zero-cost host slice FFI guards & shadow
  provenance tracker (`crates/leansonic-core/src/ffi_borrow.rs`), and static FFI aliasing auditor
  (`tools/audit_ffi_aliasing.py`) were authored completely from scratch; zero external code was copied.
- **Resident-First MoE Dual-Bus Overlap (`Strata` PR `#10461`, `Basalt` PR `#3287` / Issue `#3498`, `vLLM` PR `#66374`, `SGLang` PR `#59290`, `Bevy` `arXiv:2611.04794`; LeanSonic `#1319`):**
  Clean-room conceptual inspiration for separating VRAM-resident MoE expert execution from in-flight
  PCIe-promoted expert waits on mixed offload waves while preserving full-resident zero-regression.
  LeanSonic's Lean 4 partition/disjointness/offset proofs (`NemoChonk16GbTuning1313.lean`),
  zero-extra-buffer `d_uniq_pack` stable partitioning (`nemochonk_gpu/offload.rs`), and split
  W1/W2 launch scheduling (`nemochonk_gpu/{mod.rs, mtp.rs}`) were authored completely from scratch;
  zero external code was copied.
- **NVIDIA `cuda-rust` / `cuda-oxide` (`NVIDIA/cuda-rust`, Apache-2.0 License; LeanSonic `#1326`, `#1327`):**
  Clean-room conceptual inspiration for Blackwell PTX synchronization bug taxonomy (PDL
  `griddepcontrol.wait` ordering, generic <-> async `fence.proxy.async.shared::cta` coherence and
  rejection of elected-thread-only proxy fences, single-thread election & `mbarrier.inval`
  re-initialization lifecycle, PTX ISA §8.4 `morallyStrongAtomic` scope coverage), expanded-PTX
  CFG `Split -> Assign -> Meet` CTA uniformity certificates, and Lean 4 kernel WHNF `O(N/16)`
  (`chunk16` / `Buckets16`) reduction guardrails. LeanSonic's Lean 4 proofs
  (`spec/LeanSonic/Proofs/PtxSyncContracts1326.lean`,
  `spec/LeanSonic/Proofs/PtxCfgUniformityWhnf1327.lean`) and static PTX CFG/sync auditor
  (`tools/ptx_cfg_sync_audit.py`, `tools/audit_ptx_lean.py`) were authored completely from scratch;
  zero external code was copied and zero external crate dependencies were added.
- **Wide Speculative LM Head Projection & Memory-Budgeted Logits Tiling (`Strata` PR `#7827`, `Basalt` PR `#3855`, `vLLM` PR `#63564`, `SGLang` PR `#57404`, `MagicDec` `arXiv:2408.11049`, `SpecInfer` `arXiv:2305.09781`; LeanSonic `#1328`):**
  Clean-room conceptual inspiration for widening single-sequence speculative verification LM Head
  projection (`16 -> 32/64` rows) bounded strictly by pre-allocated scratch capacity (`mlp_gu_bf16`
  post-layer-51 reuse with `+0 B` VRAM and `0-ULP` pinned `cuBLASLt` algorithm). LeanSonic's Lean 4
  `LowRustIR` capacity/partition proofs (`spec/LeanSonic/Proofs/MuseGlimmerSsot1236.lean`),
  `pin_algo_from_ref_n` (`muse_glimmer_gpu/cublaslt_nvfp4.rs`), and solo wide verify LM Head reuse
  (`muse_glimmer_gpu/mod.rs`) were authored completely from scratch; zero external code was copied.
- **Software-Pipelined 4-Step KV Prefetch Unrolling for Split-KV MQA Decode (LeanSonic `#1331`):**
  Clean-room Blackwell (`sm_120a`) memory-level-parallelism optimization unrolling NemoChonk's
  Split-KV DSA MQA decode loop (`nc_dsa_mqa_decode_split_int8_u4`, `nc_dsa_mqa_decode_split_u4`,
  `63–64 regs`, `0` spills) to prefetch 4 independent `topk_idx` + K/V streams in flight while
  preserving exact sequential online-softmax reduction order, formally proved bit-exact (`0-ULP`)
  via ordered index-trace equivalence (`nc_dsa_mqa_unroll4_exact_trace_eq_1331`) in
  `spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean`; authored completely from scratch.
- **Fail-Closed JSON Schema Constraint Rejection (`jesdga95/basalt` Issue `#3897`, MIT License; LeanSonic `#1337`):**
  Clean-room problem-discovery credit for catching silent degradation of unsupported JSON Schema
  constraint keywords (`pattern`, `minLength`, `minimum`, `allOf`, `not`, non-empty
  `additionalProperties` sub-schema objects) to `String` / `AnyJsonObject` under HTTP 200.
  LeanSonic's Lean 4 SSOT disjointness & fail-closed theorems
  (`spec/LeanSonic/Proofs/ServingAndPrompt/Dflash2FlistGrammarSsot1153.lean`), one-way generated
  `GRAMMAR_UNSUPPORTED_SCHEMA_CONSTRAINTS_1337_SSOT` / `grammar_reject_unsupported_constraint_1337_ir`,
  and fail-closed `grammar.rs` rejection were authored completely from scratch; zero external code copied.
- **Remaining-Token (`eff_rem`) Prefill Yield Scheduling & Unsplit Cached Deltas (`jesdga95/basalt` PR `#3961`, MIT License; LeanSonic `#1338`):**
  Clean-room conceptual inspiration for ordering waiting prompts by remaining unprefilled tokens
  rather than total prompt length so cached multi-turn deltas (`121K` total, `119K` cached -> `2K`
  left) bypass cold multi-chunk prefills and avoid unnecessary chunk splits. LeanSonic's 2-tier
  acyclic DAG & 1-chunk-completion Lean 4 proofs
  (`spec/LeanSonic/Proofs/ServingAndPrompt/PrefillYieldSaltHostRam1081.lean`), `LowRustIR` codegen
  (`eff_rem_at_admission_1338_ir`, `can_pass_yielded_by_eff_rem_1338_ir`,
  `next_prefill_slice_len_eff_rem_1338_ir`), and `prefill_yield.rs` / `serve_qwen4.rs` integration
  were authored completely from scratch; zero external code copied.
- **Deterministic Pass-2 Tiled Prefix-Sum Top-K Compaction & Batched Split-KV MQA Verify (LeanSonic `#1346` / `#1339`):**
  Clean-room Blackwell (`sm_120a`) deterministic Top-2048 compaction replacing atomic output
  scattering with a 2-phase tiled prefix-sum scatter (`nc_dsa_indexer_topk_pass2_det`, `36 regs`,
  `0` spills, `0 B` extra SMEM/VRAM) paired with `B`-token batched Split-KV INT8 MQA (`u4`) and
  merge kernels (`nc_dsa_mqa_decode_split_int8_u4_batch`, `nc_dsa_mqa_decode_merge_batch`) eliminating
  `40 * 2 * (B - 1) = 240` launches per verify step, formally proved in
  `spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean`; authored completely from scratch.
- **8-Token K-Split NVFP4 LM Head (`24 KiB` SMEM) & XOR Shared-Memory Swizzle Investigation (LeanSonic `#1344`):**
  Clean-room Blackwell (`sm_120a`) opt-in evaluation (`LEANSONIC_NC_NVFP4_LMHEAD_8R=1|2`, default
  OFF per E2E adoption criteria) inspired conceptually by public papers (MARLIN `arXiv:2408.11743`,
  FlashDecoding++ `arXiv:2311.01282`) and permissive-licensed references (`Strata #10138`,
  `jesdga95/basalt #3280` MIT, `vLLM #72783` Apache-2.0, `SGLang #58132` Apache-2.0). LeanSonic's
  `nc_nvfp4_gemv_lmhead_8r_ksplit[_xor]` kernels and Lean 4 proofs
  (`spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean`) were authored completely from scratch;
  zero external code was copied.
- **Mistral-5 / Tekken v15 Tool-Call Extraction & Prefix-Safe Mid-Conversation System Placement (`jesdga95/basalt` `#3995` / `PR #4001` MIT, `ashhart/TensorFold` `#11272` / `PR #11343` Apache-2.0, `kindlingai/tessera` `#4222` MIT; LeanSonic `#1367`):**
  Clean-room problem-discovery credit for preventing mid-conversation `system`/`developer` turns
  (especially after `role: "tool"`) from hoisting into the leading `[SYSTEM_PROMPT]` header and
  invalidating Prefix Reuse, encoding OpenAI `tools`/`tool_calls`/`tool` results with Tekken v15
  special control token IDs (`[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[ARGS]`, `[TOOL_RESULTS]`),
  and extracting `[TOOL_CALLS]` deterministically from both omitted-`[THINK]` and unclosed-`[THINK]`
  outputs while preserving token-ID-only immunity against literal `"[/THINK]"` text. LeanSonic's
  Lean 4 SSOT prefix-stability & channel-state proofs
  (`spec/LeanSonic/Proofs/ServingHardening1275_1276.lean`), `TekkenTokenizer::encode_chat_turns_structured`
  (`tekken.rs`), and `NcChannelDecoder` (`serve_nemochonk.rs`) were authored completely from scratch;
  zero external code was copied.
- **FTZ-Safe Grammar-Constrained GPU Argmax Short-Circuit (`1 MiB -> 1 KiB`, LeanSonic `#1368`):**
  Clean-room optimization inspired conceptually by constrained-decoding fast-path literature
  (XGrammar `arXiv:2411.15100`, `arXiv:2502.05111`) and permissive-licensed references
  (`jesdga95/basalt` MIT, `Niko1221/Strata#9244` MIT, `vLLM#75517` Apache-2.0, `SGLang#59722`
  Apache-2.0). LeanSonic's subset-argmax preservation theorem, FTZ finite-normal exponent
  `LowRustIR` guard (`spec/LeanSonic/Proofs/ServingHardening1275_1276.lean`), 1 KiB `argmax_vals`
  readback (`nemochonk_gpu/mod.rs`), and `select_token_with_grammar` (`serve_nemochonk.rs`) were
  authored completely from scratch; zero external code was copied.
- **Row-Parallel Pass-2 Deterministic Top-2048 Launch Batching for NemoChonk MTP Verify (LeanSonic `#1364`):**
  Clean-room launch-side batching replacing `B` sequential `grid=(1,1,1)` Pass-2 launches inside
  `use_mqa_batch` with a single `grid=(B,1,1)` launch (`32 -> 8` launches across 8 DSA layers at
  `B=4`, `+0 B` VRAM, `0` kernel changes, `0-ULP`), compared conceptually against permissive
  references (`Niko1221/Strata#10687` MIT, `jesdga95/basalt#3206` MIT, `vLLM#72427`/`#70388`
  Apache-2.0, `SGLang#59563` Apache-2.0, RadiK `arXiv:2501.14336`, Detent `arXiv:2611.10611`).
  LeanSonic's Lean 4 offset-equivalence & launch-count proof
  (`spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean`), `nc_dsa_verify_pass2_batch_eligible_1364_ir`
  guard, and `launch_dsa_indexer_pass2_batch_raw` wiring (`nemochonk_gpu/mod.rs`) were authored
  completely from scratch; zero external code was copied.
- **Fail-Closed Malformed Tool-Call JSON Filtering & HTTP `FinishReason::ToolCalls` Reconciliation (`jesdga95/basalt#4132` MIT self-audit; LeanSonic `#1389`):**
  Clean-room problem-discovery credit from `jesdga95/basalt` PR `#4132` (`MIT License`) motivating
  our self-audit of `NcChannelDecoder`, `InklingChannelDecoder`, and `http_server.rs` so truncated
  or control-token-swallowing malformed JSON tool-call arguments are rejected fail-closed and HTTP
  streaming/non-streaming responses can never emit `"finish_reason":"tool_calls"` with an absent
  `tool_calls` array. LeanSonic's Lean 4 SSOT proofs (`ServingHardening1275_1276.lean::nc_tool_call_args_accept_1389_ir`
  and `http_reconcile_finish_reason_1389_ir`), channel decoder guards, and HTTP reconciliation were
  authored completely from scratch; zero external code was copied.
- **Mistral-5 / NemoChonk 262K 0-ULP Cauchy-Schwarz Certified Proxy LM Head & `min_p` Analytical Cutoff (`jesdga95/basalt#4079` MIT; LeanSonic `#1388`):**
  Clean-room conceptual inspiration from `jesdga95/basalt` PR `#4079` (`MIT License`, single-GPU
  two-stage verify LM head & `min_p` cutoff for Mistral-5) combined with LeanSonic's existing
  `CertifiedHead.lean` outward-rounded Cauchy-Schwarz framework. LeanSonic's `min_p_pruned_row_cannot_survive`
  Lean 4 proofs (`CertifiedHead.lean`), `ModelOptSynthesis.lean` backlog clearance
  (`knownBacklogMask .nemoChonk = 0`), Blackwell `mxf4nvf4` kernels (`kernels/include/nemochonk_cert_head_sm120.cuh`),
  and Rust integration (`crates/leansonic-core/src/nemochonk_gpu/cert_head.rs`) were authored
  completely from scratch; zero external code was copied.
- **NemoChonk Non-Graph Long-Context Greedy `CertHead` Decoupling & Fail-Closed Logits Validity (`#1398`):**
  Clean-room output-consumer projection-mode decoupling (`None` / `GreedyIdOnly` / `FullLogits`)
  and stale-logits validity fencing, conceptually compared against permissive references
  (`jesdga95/basalt#4079` MIT, `vllm-project/vllm#60566` / RFC `#76755` Apache-2.0,
  `Niko1221/Strata#10776` / `#9151` MIT, `sgl-project/sglang#55250` Apache-2.0,
  "To Index or Not to Index" `arXiv:1706.01449`, "FlashSampling" `arXiv:2603.15854`).
  LeanSonic's Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/NemoChonkLongCertHead1398.lean`),
  `forward_token_greedy_id_only` routing, and fail-closed `logits_valid` guards
  (`crates/leansonic-core/src/nemochonk_gpu/mod.rs`) were authored completely from scratch;
  zero external code was copied.
- **NVIDIA Hyperflare (`Helios` Rust Runtime & Unified KV/Recurrent Conversation State) Architectural Comparison (`NVIDIA/hyperflare-inference` Apache-2.0; LeanSonic `#1396`):**
  Clean-room architecture evaluation of `NVIDIA/hyperflare-inference` (`Apache-2.0 License`)
  documented in `docs/research/hyperflare_helios_1396_20261223.md`; zero code was copied.
- **DoSA++ (`One Query, One Scan for Sparse Attention`) Applicability Evaluation & Contraindication Proof (`alphaXiv:2612.dosa-plus-plus-sparse-attention`; LeanSonic `#1397`):**
  Clean-room evaluation of the public DoSA++ preprint (Fang, Pan, Meng, 2026) and independent
  `sasasin/sinference#64` discussion documented in `docs/research/dosa_plus_plus_1397_20261223.md`
  and formalized as `dosa_query_fold_contraindicated_1397` in `spec/LeanSonic/Proofs/ModelOptSynthesis.lean`;
  zero code was copied (noting `llm-sys/flash-indexer` carries no SPDX license).
- **Muse-Glimmer Budget-Close Context/Token Bounds Guard & Inkling-2 Inactive-Tools Channel Gate (`ashhart/TensorFold#11470` Apache-2.0, `jesdga95/basalt#4234` MIT; LeanSonic `#1405`):**
  Clean-room Lean 4 `LowRustIR` proofs (`mg_budget_close_fits_bounds_1405_ir`,
  `inkling_channel_emit_target_with_tools_1405_ir`, `inkling_channel_accept_tool_open_1405_ir`,
  `inkling_channel_next_answer_complete_with_tools_1405_ir`) and serving guards in
  `crates/leansonic-core/src/muse_glimmer_gpu/mod.rs`, `crates/leansonic-cli/src/serve_muse_glimmer.rs`,
  `crates/leansonic-cli/src/main.rs`, and `crates/leansonic-cli/src/serve_batch.rs`; zero external code was copied.
- **Mistral-5 / NemoChonk Chunk-Parallel `0-ULP` Exact Top-2048 DSA Pass 2 (`Niko1221/Strata#11136` MIT; LeanSonic `#1404`):**
  Clean-room conceptual inspiration from `Niko1221/Strata#11136` (`MIT License`, chunk-parallel long-context Top-K selection). LeanSonic's DSMEM-free, CUDA-Graph-safe 3-stage `4,096`-key chunk-parallel kernels (`nc_dsa_topk2048_find_thresh_batch`, `nc_dsa_topk2048_par_count_batch`, `nc_dsa_topk2048_par_scatter_batch` with `u16x2` packed chunk counts in `8,256 B` `< 16 KiB` scratch and `O(1)` empty/tie-saturated chunk early exit) and Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean`) were authored completely from scratch; zero external code was copied.
- **NemoChonk Grammar-Mask-Aware 2-Row NVFP4 LM Head Warp-Skip (`vllm-project/vllm#76848`/`#76885` Apache-2.0, `Niko1221/Strata#9244` MIT, `jesdga95/basalt#4079` MIT, `sgl-project/sglang#59722` Apache-2.0, XGrammar `arXiv:2411.15100` / XGrammar-2 `arXiv:2601.04426`; LeanSonic `#1406`):**
  Clean-room conceptual comparison against sparse-head grammar projection and mask synchronization patterns from permissive-licensed references (`Apache-2.0` / `MIT`) and public papers. LeanSonic's fixed-layout 2-row NVFP4 GEMV CTA/warp early-exit kernel (`nc_nvfp4_gemv_2r_masked` preserving exact FP32 FMA order, `+0 B` VRAM, `logits_valid = false`, reusing `#1381` integer-key masked argmax), Rust integration (`nemochonk_gpu/mod.rs`, `serve_nemochonk.rs`), and Lean 4 SSOT proofs (`ServingHardening1275_1276.lean`) were authored completely from scratch; zero external code was copied.
- **NemoChonk Single-Row INT8 DSA Pass-1 16-Key × 4-Head Transposed MMA (`FlashAttention-2` `arXiv:2307.08691`, `jesdga95/basalt#4111` MIT, `Niko1221/Strata#11037` MIT, `vllm-project/vllm#74534` Apache-2.0, `sgl-project/sglang#60957` Apache-2.0; LeanSonic `#1416`):**
  Clean-room conceptual reference for reducing inter-warp SMEM traffic and key-major MMA tile packing on SM120. LeanSonic's zero-`s_k` / zero-`s_dots` (`2,192 B` SMEM, `63` regs / `0` spills) `LDG.E.128` direct-to-register `nc_dsa_indexer_scores_hist_single_16x4_int8` kernel with `__match_any_sync` warp-aggregated exact histogram atomics, Rust dispatch (`nemochonk_gpu/mod.rs`), and Lean 4 SSOT proofs (`NemoChonkVerifyIdxShare1292.lean`) were authored completely from scratch; zero external code was copied.
- **Timing-Perturbation Race Probing, Minimal Counterexample Reduction & Static Tile Ownership SSOT (`RESOLVE` `arXiv:2610.05683` CC BY 4.0, Ashkan Vedadi Gargary et al.; `cuTile Rust` / `cutile-rs` `arXiv:2606.15991` Apache-2.0; LeanSonic `#1414`):**
  Clean-room formalization of two-layer algebraic-vs-rounding equivalence separation (`Layer A` over `Int`, `Layer B` ULP envelope), deterministic multi-schedule timing-perturbation race probing with binary delta-debugging minimal counterexample reduction, and static 2D tile partition ownership (`TilePartition2D` / `TileView` / `TileMut`) in `spec/LeanSonic/Proofs/TilePartitionResolve1414.lean`, `crates/leansonic-core/src/tile_partition.rs`, and `crates/leansonic-core/tests/resolve_cutile_gate_1414.rs`; zero external code was copied.
- **NemoChonk Fixed-Depth MTP Device-Chained Draft → Verify (`jesdga95/basalt#3749` MIT, `vllm-project/vllm#72272` Apache-2.0, `sgl-project/sglang#60000` Apache-2.0, `Niko1221/Strata#10476` MIT, Speculative Decoding `arXiv:2211.17192`, SpecInfer `arXiv:2305.09781`; LeanSonic `#1421`):**
  Clean-room conceptual comparison against device-resident MTP draft token forwarding and pinned readback synchronization discipline in permissive-licensed engines (`MIT` / `Apache-2.0`) and public papers. LeanSonic's `nc_mtp_concat_norm_chain` bounds-checked device-ID kernel, `run_mtp_gpu_chained_round_1421` single-sync `40 B` pinned readback pipeline (`+0 B` device VRAM), and Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/NemoChonkMtpGpuChain1421.lean`) were authored completely from scratch; zero external code was copied.
- **NemoChonk Sparse-Tile 128 B Fused NVFP4 Projection + Argmax (`vllm-project/vllm#76848`/`#76885` Apache-2.0, `Niko1221/Strata#9244` MIT, `jesdga95/basalt#1148` MIT, `sgl-project/sglang#59722` Apache-2.0, FlashSampling `arXiv:2603.15854`, XGrammar `arXiv:2411.15100`; LeanSonic `#1422`):**
  Clean-room conceptual comparison against sparse-head grammar projection, tile-max greedy retention, and host-GPU overlap in permissive-licensed engines (`MIT` / `Apache-2.0`) and public papers. LeanSonic's `const __grid_constant__` `128 B` (`32 × u32`) sparse-tile fused kernel (`nc_nvfp4_gemv_2r_sparse_tile_argmax_1422` preserving exact `#1406` NVFP4 FP32 FMA order and `#1381` FTZ-immune `u64` rank keys, `0 B` explicit mask H2D, `<= 256 B` D2H, `+0 B` VRAM), Rust integration (`nemochonk_gpu/mod.rs`, `serve_nemochonk.rs`), and Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/NemoChonkSparseTile1422.lean`) were authored completely from scratch; zero external code was copied.
- **NVMe Equal-Length Persistent Snapshot Non-Deletion & RFC 8259 Section 6 Numeric Grammar Hardening (`Niko1221/Strata#11200` MIT, `jesdga95/basalt#4274` MIT; LeanSonic `#1426`):**
  Clean-room self-audit triggered by permissive-licensed operational reports (`MIT`). Added strict `0 < tail_diff` guard and `identical_equal_len_never_tail_superseded_1426` theorem to `DiskEvictAndPrefixReuse.lean` (`is_superseded_tail_snapshot_966_ir`) and formalized strict RFC 8259 Section 6 JSON integer/number DFA (`spec/LeanSonic/Proofs/Rfc8259Number1426.lean` + `crates/leansonic-core/src/grammar.rs`); zero external code was copied.
- **`NVIDIA-Nemotron-Labs-Dory2.0-4B` Elastic Latent Recurrence × 3-Householder Rectangular GDP, Variable Loops (`K=1..4`) & `loop_draft` Self-Speculative Decoding (*One Model to Loop Them All* `arXiv:2610.12582`, `NVIDIA-NeMo/Automodel` Apache-2.0 PR `#5448`, `vllm-project/vllm` Apache-2.0 PR `#69214`, `ggml-org/llama.cpp` MIT PR `#32766`; LeanSonic `#1423`):**
  Clean-room architectural specification from the public paper (`arXiv:2610.12582`) and permissive-licensed (`Apache-2.0` / `MIT`) tensor/equation references (model weights are `OpenMDW-1.1` and are never bundled). LeanSonic's `spec/LeanSonic/Proofs/Dory2LoopSpec1423.lean` SSOT slot-disjointness/rollback proofs, `kernels/dory2_sm120.cu` (`W8A8` INT8 TC + `B=1..8` vectorized `int4` DP4A + register-resident rectangular `(64, 32)` 3-Householder GDP), `crates/leansonic-core/src/dory2_gpu/`, and `crates/leansonic-cli/src/serve_dory2.rs` were authored completely from scratch; zero external code was copied.

- **`0-ULP` Lossless `ExpPack` BF16 Exponent-Plane KV Compression & Multi-Session Host-RAM `PromptParkPool` (`ashhart/TensorFold` Apache-2.0 commit `22999318e6`, `Niko1221/Strata#11286` MIT, `jesdga95/basalt#4379` MIT; LeanSonic `#1425`):**
  Clean-room architectural inspiration for `rotl16(x, 1)` BF16 exponent/sign+mantissa byte-plane separation + chunked canonical Huffman compression (`ExpPack`) and multi-session Host-RAM conversation parking for `Muse-Glimmer-1.5` and `Mistral-5-Nano (NemoChonk)`. LeanSonic's `BitVec 16` bijection proofs and non-expansion/bounds theorems (`spec/LeanSonic/Proofs/ExpPackKv1425.lean`), zero-dependency multi-threaded 10-bit LUT codec (`crates/leansonic-core/src/exppack.rs`), and `Pop-Before-Park` session pools in `serve_muse_glimmer.rs` and `serve_nemochonk.rs` were authored completely from scratch; zero external code was copied.

- **Clean-Room Research Evaluations: Neutrino-2 / Fermion-KV (`fermionresearch.com/research/neutrino-2/`, LeanSonic `#1430`) & TernaryNet Exact-Packed Ternary/Nine-Level MoE (`TernaryNet/llama.cpp` MIT, `T-NemoChonk-Flash-422B-A24B-Preview-GGUF`, LeanSonic `#1431`):**
  Clean-room SM120 roofline, `0-ULP` formal verifiability, and contraindication evaluations documented in `docs/research/neutrino2_fermion_kv_1430_20261224.md` and `docs/research/ternarynet_t_nemochonk_1431_20261224.md`; zero external code was copied.

- **Multi-Turn `tool_choice: "none"` Prompt-Prefix Preservation & Linux Cgroup Parent-Hierarchy RAM Probing (`jesdga95/basalt#4451` / `PR #4469` MIT, `Niko1221/Strata#11375` / `#9760` MIT; LeanSonic `#1443`, `#1444`):**
  Clean-room self-audit triggered by permissive-licensed (`MIT`) operational reports. Separated prompt-side `tools` injection (`serving_tools_inject_prompt_1443_ir`) from decode-side tool extraction (`serving_tools_allow_call_1443_ir`) and opener-token logit suppression (`serving_tool_choice_none_mask_active_1443_ir`), and added recursive cgroup v2/v1 ancestor-slice minimum available RAM probing (`cgroup_parent_min_step_1444_ir`) in `spec/LeanSonic/Proofs/HardeningAudit1443_1444.lean`, `crates/leansonic-core/src/host_ram.rs`, and serving backends; zero external code was copied.

- **PTX Launch-Contract Purity (`ContractLint`), Non-Vacuity (`Realizable`), Departure-Direction Ledger (`SURFACE`), `D-UNF` Non-Fused Rounding Audit & Exact-Rational Bit-Exact IEEE 754 Verification (`builtin-pb/Lachesis` Apache-2.0, `kim-em/lean-hardware-float` Apache-2.0, `KCert` `arXiv:2612.18795` paper-only reference [AGPL-3.0 repo excluded], *GPU Offload in Rust: Portable, Safe, and Fast* `arXiv:2608.13759` CC BY 4.0, `sortforge/ttsort` Apache-2.0; LeanSonic `#1450`):**
  Clean-room formalization of host-only launch-premise purity checking (`ContractLint`), concrete `sm_120a` `Realizable` non-vacuity witnesses, typed PTX ISA departure-direction ledger (`stricter`/`looser`/`both`) & trusted closure manifest, explicit `.rn` non-fused rounding (`D-UNF`) PTX static audit, and exact-rational (`ExactRat1450`) bit-exact IEEE 754 `binary32`/`binary16`/`bf16` semantics (`-0.0`, NaN canonicalization, `fma` vs `mul+add` double-rounding separation, and `OutcomePermitted1450`) in `spec/LeanSonic/Proofs/PtxContractPurityAndFloat1450.lean`, `tools/audit_ptx_lean.py`, and `crates/leansonic-core/tests/lachesis_hwfloat_1450.rs`; zero external code was copied.

- **Dory2.0-4B BF16 Prefill Default, Pre-Plan FP8 Fallback Safety & Opt-In Recurrent MLP E4M3 Weight/Scale Reuse (`sgl-project/sglang#60327` Apache-2.0, `Niko1221/Strata#9752` MIT, `vllm-project/vllm#64142` Apache-2.0, `jesdga95/basalt#3624` MIT, *FP8 Formats for Deep Learning* `arXiv:2209.05433`, *One Model to Loop Them All* `arXiv:2610.12582`; LeanSonic `#1457`, `#1458`, `#1459`):**
  Clean-room Lean 4 SSOT formalization (`spec/LeanSonic/Proofs/Dory2PrefillHardening1457_1458_1459.lean`), pre-plan `(N,B,K)` resolution & typed shared-input scratch state machine (`crates/leansonic-core/src/dory2_gpu/cublaslt_bf16.rs`), fail-closed scale/matmul error handling, and opt-in budget-checked 720 MiB recurrent MLP E4M3 + dedicated scale cache; zero external code was copied.

- **Qwen4 Disk-over-RAM Longest-Prefix Park Selection & Muse-Glimmer Unclosed/Non-Crossing ATEM Tool-Call Recovery (`Niko1221/Strata#11410` MIT, `Niko1221/Strata#11397` MIT; LeanSonic `#1466`, `#1467`):**
  Clean-room self-audit triggered by permissive-licensed (`MIT`) operational reports on RAM-tier short prefixes hiding longer NVMe SSD snapshots and omitted closing ATEM tags (`</atem:parameter></atem:invoke></atem:function_calls>`) at `<|eot|>`. LeanSonic's Lean 4 LowRustIR formalization (`spec/LeanSonic/Proofs/HardeningAudit1466_1467.lean`), non-destructive NVMe respell-aligned peek & fail-closed RAM fallback (`nvme_prefix_cache.rs`, `serve_qwen4.rs`), and non-crossing ATEM span bounds & EOF recovery (`serve_muse_glimmer.rs`) were authored completely from scratch; zero external code was copied.

- **Dory2.0-4B FullState Host KV Delta-Sharing & `tool_choice="none"` Pre-Acceptance Forbidden-ID Speculative Decoding (`Niko1221/Strata#10168` MIT, `sgl-project/sglang#58433`/`#48388` Apache-2.0, `vllm-project/vllm#76510`/`#59144` Apache-2.0, `jesdga95/basalt#4365`/`#4469` MIT; LeanSonic `#1472`, `#1473`):**
  Clean-room conceptual inspiration for immutable reference-counted (`Arc<[u8]>`) parent KV segment sharing across conversation extensions (`#1472`) and pre-acceptance single-token forbidden-ID exclusion under `tool_choice="none"` (`#1473`). LeanSonic's Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/Dory2DeltaKvAndToolNoneSpec1472_1473.lean`), async tail-only D2H & multi-segment H2D snapshot segments (`crates/leansonic-core/src/dory2_gpu/prefix_cache.rs`), lazy pre-acceptance forbidden-ID reselection across all verify/bonus/boundary paths (`crates/leansonic-core/src/dory2_gpu/mod.rs`, `suffix_spec.rs`), and serving break-even guard (`crates/leansonic-cli/src/serve_dory2.rs`) were authored completely from scratch; zero external code was copied.

- **NemoChonk LayerNorm Shared-Memory WAR Data Race Fix & Cross-Model Unoffered Tool-Call Name Rejection (`NVIDIA/TensorFold#11778` Apache-2.0, `jesdga95/basalt#4522`/`PR #4616` MIT, `Niko1221/Strata#11587`/`#11596` MIT; LeanSonic `#1482`, `#1483`):**
  Clean-room self-audit triggered by permissive-licensed (`Apache-2.0` / `MIT`) bug reports on cross-warp shared-memory reuse hazards and unoffered tool-call acceptance. LeanSonic's Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/HardeningAudit1482_1483.lean`), disjoint `sm_sum[8]`/`sm_sq[8]` reduction buffers in `nc_layernorm_3072` & `nc_layernorm_3072_batch` (`kernels/nemochonk_sm120.cu`), and unified `serving_tool_call_name_allowed_1483_ir` declared-tool enforcement across NemoChonk, Inkling-2, Dory2, and Qwen4 (`serving/mod.rs`, `serving/http_server.rs`, `dory2_gpu/tokenizer.rs`, `serve_nemochonk.rs`, `serve_dory2.rs`, `main.rs`, `serve_batch.rs`) were authored completely from scratch; zero external code was copied.

- **Dory2.0-4B Pre-Selection Exact-Hit `first_logits` Filtering, `max_tokens=1` Zero-Restore Host Answer & `>16K` GPU Row-7 Prompt-End Resend (`sgl-project/sglang#59316`/`PR #58648` Apache-2.0, `vllm-project/vllm#73790` Apache-2.0, `jesdga95/basalt#4376`/`#4379` MIT, `Niko1221/Strata#11339`/`PR #6843` MIT, *Marconi* `arXiv:2411.19379`, *RadixAttention* `arXiv:2312.07104`; LeanSonic `#1477`, `#1479`, `#1485`):**
  Clean-room conceptual inspiration for hybrid SSM/attention prompt-end checkpointing and exact-hit restore avoidance in permissive-licensed engines (`Apache-2.0` / `MIT`) and public papers. LeanSonic's Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/Dory2CacheAndLongResend1477_1479_1485.lean`), pre-selection `first_logits` eligibility filtering (`find_best_idx_for_grammar`), `+0 B` VRAM GPU Row-7 prompt-end snapshot slot (`Dory2GpuRow7ResendEntry` inside `Dory2LiveKvTracker`), and zero-GPU-mutation `max_tokens=1` host-answer fast path (`serve_dory2.rs`) were authored completely from scratch; zero external code was copied.

- **Dory2.0-4B Full-Accept `B=2` Fused Draft Catchup, Direct Sparse Masked Q8 LM Head & Grammar-Proposed Multi-Token Batch Verify (`Niko1221/Strata#6547`/`#9244` MIT, `sgl-project/sglang#61100`/`#59064`/`#59722` Apache-2.0, `vllm-project/vllm#76848`/`#76885`/`#74201` Apache-2.0, `jesdga95/basalt#4541` MIT, `StealthEyeLLC/grammar-sparse-projection` MIT, *Grammar-as-a-Drafter* `arXiv:2611.28349`, *XGrammar* `arXiv:2411.15100`, *Elastic Latent Recurrence* `arXiv:2610.12582`, *Speculative Decoding* `arXiv:2211.17192`; LeanSonic `#1478`, `#1480`, `#1484`):**
  Clean-room conceptual inspiration for cross-round draft catchup fusion, packed-mask sparse LM head projection, and grammar-guided multi-token speculative verification in permissive-licensed engines (`Apache-2.0` / `MIT`) and public papers. LeanSonic's Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/Dory2BatchCGpuOpt1478_1480_1484.lean`), `sm_120a` even/odd 1,024-CTA sparse Q8 DP4A LM head + per-row masked batch argmax kernels (`kernels/dory2_sm120.cu`), `+0 B` extra resident VRAM split-rollback fused catchup / sparse head / Row-7 mask-staged grammar batch runtime (`crates/leansonic-core/src/dory2_gpu/batch_c_opt.rs`, `crates/leansonic-cli/src/serve_dory2.rs`) were authored completely from scratch; zero external code was copied.

- **LowRustIR `CodeGenSound` Semantic Preservation & Identifier Hygiene, CUDA Packed/Shuffle/`cp.async` Contracts & SafeFFI Boundary Concentration (LambdaClass `lambdaclass/trust-lean`, MIT / Apache-2.0 License; Bodhisatwa Chatterjee, Mohamed Tarek Ibn Ziad, Sana Damani, Siva Kumar Sastry Hari, Christos Kozyrakis, *KernelArmor: End-to-End Agentic System for Establishing Memory and Thread Safety for CUDA*, `arXiv:2611.18754`, CC BY 4.0; Oliver Braunsdorf, Tim Lange, Konrad Hohentanner, Julian Horsch, Johannes Kinder, *SafeFFI: Efficient Sanitization at the Boundary Between Safe and Unsafe Code in Rust and Mixed-Language Applications*, `arXiv:2510.20688`, USENIX Security 2026; LeanSonic `#1488`):**
  Clean-room formalization of `CodeGenerable1488` / `CodeGenSound1488` typeclasses, deterministic pretty-printer alignment, internal-temp non-shadowing (`_d`, `_a`, `_b`, `_s`), bounded-loop fuel monotonicity, and SafeFFI boundary concentration (`spec/LeanSonic/Proofs/LowRustIrCodeGenSound1488.lean`), KernelArmor packed vector alignment/bounds, `__shfl*_sync` active-lane mask provenance, and `cp.async` commit/wait pre-completion shared-memory non-access with source-line + thread/offset counterexamples (`tools/audit_ptx_lean.py`), plus SafeFFI hot-path isolation enforcement (`tools/audit_ffi_aliasing.py`, `crates/leansonic-core/tests/deep_research_1488.rs`); zero external code was copied.

- **Dory2.0-4B Speculative Width Clamping (`R`/`H`/`T`) & Cold Uncacheable Long-Prompt Short-Output Draft Prefill Skip (*Fast Inference from Transformers via Speculative Decoding* `arXiv:2211.17192`, *D-Cut* `arXiv:2607.14647`, *One Model to Loop Them All* `arXiv:2610.12582`, `vllm-project/vllm#73159`/`PR #73222`/`PR #76705` Apache-2.0, `sgl-project/sglang` PR `#50974` Apache-2.0, `Niko1221/Strata` PR `#11571` MIT, `jesdga95/basalt` PR `#4590` MIT; LeanSonic `#1490`, `#1491`):**
  Clean-room conceptual inspiration for clamping linear speculative verify width to remaining output/context/tier headroom (`#1490`) and bypassing draft-bank prefill on uncacheable short-output cold prompts when no downstream consumer needs draft state (`#1491`). LeanSonic's Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/Dory2SpecWidthAndColdDraft1490_1491.lean`), `Bcap = min(R, H, T, 8)` runtime clamping + `P=8190/ctx=8192` final-token bugfix (`crates/leansonic-core/src/dory2_gpu/mod.rs`, `batch_c_opt.rs`), and shared host-cacheability / cold draft-skip guard (`prefix_cache.rs`, `serve_dory2.rs`) were authored completely from scratch; zero external code was copied.

- **Dory2.0-4B GPU Row-6 Chunk-Boundary Fork Cache & State-Only Layer-50 GDP Early-Stop (*Marconi* `arXiv:2411.19379`, *One Model to Loop Them All* `arXiv:2610.12582`, `vllm-project/vllm#70060`/`PR #68283` Apache-2.0, `sgl-project/sglang#57725`/`PR #48682`/`#50921`/`PR #50924` Apache-2.0, `Niko1221/Strata#6689`/`PR #6843` MIT, `jesdga95/basalt#2728`/`PR #3687`/`PR #4379` MIT; LeanSonic `#1496`, `#1497`):**
  Clean-room conceptual inspiration for exact hybrid-state chunk-boundary checkpointing (`#1496`) and state-only last-layer output-projection/MLP early-stop (`#1497`) in permissive-licensed engines (`Apache-2.0` / `MIT`) and public papers. LeanSonic's Lean 4 SSOT proofs (`spec/LeanSonic/Proofs/Dory2Row6ForkAndStateOnly1496_1497.lean`), `+0 B` VRAM GPU Row-6 fork slot with Row-6/Row-7 disjoint history invalidation (`prefix_cache.rs`, `cublaslt_bf16.rs`, `serve_dory2.rs`), and explicit `state_only` Layer-50 GDP early-stop preserving `#1484` external `state_s_buf` readers (`mod.rs`, `batch_c_opt.rs`) were authored completely from scratch; zero external code was copied.

- **Independent `Rust → MIR → LLBC → Lean 4` Refinement Verification Pilot (`AeneasVerif/aeneas` Apache-2.0 commit `2e3d4488280bb8a95411db81019a7854a784861f`, `AeneasVerif/charon` Apache-2.0 commit `9e193f0317dacc822cc864c1798b117c70dcf7df`, Son Ho & Jonathan Protzenko, *Aeneas: Rust Verification by Functional Translation* `ICFP 2022` `arXiv:2206.07185`, *Borrow-Checking Symbolic Semantics* `ICFP 2024` `arXiv:2404.02680`; LeanSonic `#1499`):**
  External isolated verification toolchain (never linked into LeanSonic runtime binaries; zero external runtime crate dependencies). Used in `tools/aeneas_pilot_1499/` and `tools/run_aeneas_pilot_1499.py` to independently extract real production `leansonic-core` functions (`dory2_tier_rows_remaining_1490_ir`, `dory2_spec_bcap_1490_ir`, `effective_memory_budget`, `memory_plan_fits`, `ModelFootprint::kv_footprint_bytes`, `VramBudgetLedger::{release,try_reserve_checked}`) plus transparent `libcore` `saturating_mul` and prove 11 Lean 4 refinement theorems directly against existing LeanSonic SSOT modules with `0 sorry`, `0` custom axioms, and `7/7` real semantic mutation negative controls.

- **LeanSonic Private Hive Phase 1 MVP — Idle-GPU Research-to-Issue Loop (`Myelin` public concept for idle-compute research loops; LeanSonic `#1498`):**
  Clean-room single-operator private architecture inspired only at the high-level concept of harnessing idle GPUs for autonomous hypothesis testing (strictly excluding public P2P networks, untrusted external workers, crypto/tokenomics, and gate bypasses). LeanSonic's Lean 4 SSOT safety invariants (`spec/LeanSonic/Proofs/PrivateHive1498.lean`), pure tuner-integrated planner/state machine (`crates/leansonic-tuner/src/hive_core.rs`), unified physical GPU `flock` guard (`crates/leansonic-cli/src/bench_matrix.rs`), and zero-dependency `leansonic hive` CLI (`crates/leansonic-cli/src/hive.rs`) were authored completely from scratch; zero external code was copied.

- **Compiled Assembly/SASS `BitVec 64` Block Equivalence & BF16/FP8 `0.5-ULP` Weight-Sticking Deadzone (`AeneasVerif/kraken` MIT License; Gao, *bf16 Rounding Silently Discards Most RL Policy Updates: A Hidden Training-Inference Mismatch and an Unbiased One-Line Fix*, `arXiv:2610.41073`, CC BY 4.0; LeanSonic `#1533`):**
  Clean-room conceptual adaptation of `BitVec`-level post-compile assembly/ISA semantic equivalence auditing (`AeneasVerif/kraken`, MIT) and formal characterization of BF16/FP8 round-to-nearest `0.5-ULP` update-discard deadzones (`arXiv:2610.41073`, CC BY 4.0). LeanSonic's constructive Lean 4 `BitVec 64` register-machine proofs and exact integer-grid BF16/FP8 deadzone theorems (`spec/LeanSonic/Proofs/KrakenBitVecAndBf16Deadzone1533.lean`), standalone Python SASS/assembly block lifter and 6-mutant auditor (`tools/audit_kraken_bitvec_1533.py`), and exhaustive 65,536-code BF16 differential test (`crates/leansonic-core/tests/kraken_bitvec_bf16_1533.rs`) were authored completely from scratch; zero external code was copied.

- **Cross-Model Shared Source Layer Architecture, 6-Model Optimization Ledger & Static Propagation Ratchet (`ashhart/TensorFold`, Apache-2.0 License; LeanSonic `#1527`):**
  Clean-room architectural inspiration from permissive-licensed (`Apache-2.0`) shared cross-family helper design, optimization-ledger tracking, and cross-model propagation auditing. LeanSonic's shared CUDA primitive headers (`kernels/include/common/`), NVRTC feature-gate preprocessor (`crates/leansonic-core/src/common_cuda.rs`), unified Rust core subsystems (`cuda_graph_pool.rs`, `prefix_park.rs`, `spec_copy_controller.rs`, `serving/{turn_pipeline,channel_dialects}.rs`), 6-model Lean 4 `ModelOptSynthesis.lean` + `SharedLayerContract`, and Gate 2 ratchet (`tools/audit_shared_layer.py`) were authored completely from scratch; zero external code was copied.

- **Qwen3.8 Sampled MTP Indexed Residual Probability Lookup (`jesdga95/basalt#824` MIT, `Niko1221/Strata#11838` MIT, `vllm-project/vllm#74688` Apache-2.0, `sgl-project/sglang#42850`/`#42528` Apache-2.0, *Fast Inference from Transformers via Speculative Decoding* Leviathan et al. ICML 2023, Chen et al. `arXiv:2302.01318`; LeanSonic `#1560`):**
  Clean-room conceptual reference for indexed rejection-residual lookup and empty-residual/rounding-boundary validation in permissive-licensed engines (`MIT` / `Apache-2.0`) and public papers. LeanSonic's Lean 4 formal equivalence proofs (`spec/LeanSonic/Proofs/SpecSamplingIndexedResidual1560.lean`), `100.0%` Critical-Domain-guarded reusable zero-allocation CPU indexed residual (`crates/leansonic-core/src/spec_sampling.rs::leviathan_verify_step_bounded_unique_1560`), and `qwen38_mtp.rs` integration were authored completely from scratch; zero external code was copied.

- **Wave 2A Serving Turn Pipeline & Speculative Decoding Host Unification (Internal architectural continuation of LeanSonic `#1527` / `#1529`; LeanSonic `#1554`):**
  Clean-room LeanSonic architecture wiring `ServingTurnPipeline<D>` + 5 token-ID-authoritative `ChannelDialect` adapters across all 5 `serve_*.rs` CLI backends, consolidating DFlash-2 & MTP/DMTP/DSpark host orchestrators into `crates/leansonic-core/src/blocks/spec/` (`dflash2_w8_host.rs`, `dflash2_compact_host.rs`, `dmtp_host.rs`, `dspark_host.rs`, `mtp_host.rs`, `SpecVerifyRunner`), formalizing turn-step/width-invariance laws in `spec/LeanSonic/Proofs/Wave2AServingAndSpec1554.lean`, and ratcheting `tools/audit_shared_layer.py` to `Rust >= 50.0%` + `5/5` serving-pipeline enforcement; zero external code was copied.

- **Wave 2B Shared CUDA/Host Functional Blocks, 6-Model `ModelBlueprint` Migration & Gate 2 Ratchet (Internal architectural continuation of LeanSonic `#1527` / `#1529` / `#1554`; LeanSonic `#1555`):**
  Clean-room LeanSonic architecture extending `spec/LeanSonic/Proofs/ModelBlueprint.lean` to all 6 canonical models (`11,679` theorems / `192` modules) with Blackwell `sm_120` SMEM/grid cliff proofs and one-way Rust + CUDA SSOT emission, promoting `25,182 LOC` of GDN WY, QSA indexer/attention, and Routed MoE kernels into `kernels/blocks/{mixer,ffn}/`, migrating `nemochonk_gpu/` (`blocks/gdp_dsa_moe/` + `blocks/head/nc_cert_head.rs`) and `qwen4_gpu/` (`blocks/gdn_qsa_moe/` + `blocks/dense_quant_block.rs` + `blocks/memory/bounded_kv.rs`) onto thin `<100 LOC` `ModelBlueprint` adapters with load-time `BlueprintEngine` validation across all 6 engines, and ratcheting `tools/audit_shared_layer.py` to `CUDA >= 35.0%` (`38.91%`), `Rust >= 60.0%` (`68.09% ALL / 78.32% PROD`), `6/6` blueprints, and duplicate GDN/QSA/MoE kernel guards (`12/12` mutants killed); zero external code was copied.

- **ATEM & XML Tool-Call Parameter-Gap Fail-Closed Hardening (`jesdga95/basalt#4956` / `#4958`, MIT License; LeanSonic `#1566`):**
  Clean-room problem identification for silent argument truncation and false `finish_reason: "tool_calls"` completion when string parameter values contain literal closing tags (`</atem:parameter>` / `</parameter>`) or stray post-parameter text. LeanSonic's Lean 4 formal proofs & `LowRustIR` predicates (`spec/LeanSonic/Proofs/ToolCallParamGap1566.lean`) and fail-closed parser enforcement in `crates/leansonic-core/src/serving/{channel_dialects,mod}.rs` (preserving completed valid prefix calls) were authored completely from scratch; zero external code was copied.

- **LowRustIR Pre-Codegen Unicode NFC/NFD Identifier Collision Guard (Sebastian Erdweg, Tijs van der Storm & Yi Dai, *Capture-Avoiding and Hygienic Program Transformations (incl. Proofs)*, `arXiv:1404.5770`; LeanSonic `#1572`):**
  Clean-room conceptual reference for preserving variable binding resolution across hygienic program transformations. LeanSonic's strict ASCII identifier subset predicates (`isAsciiIdent1572`, `fnDeclHygiene1572`), Lean 4 formal proofs rejecting NFC/NFD normalization collisions (`U+00E9`/`e+U+0301`, `U+00C5`/`A+U+030A`) in `spec/LeanSonic/Proofs/LowRustIrCodeGenSound1488.lean`, and pre-emission enforcement in `spec/LeanSonic/Emit.lean` were authored completely from scratch; zero external code was copied.

- **Inter-SM Cluster Narrow PTX Fence (`sync_restrict::shared::cta.cluster`) & Cross-SM DSM Buffer-Reuse Contracts (*Characterizing GPU Inter-SM Synchronization in Fused LLM Inference*, `arXiv:2612.37482`; *Lightspeed*, `arXiv:2612.37458`, CC BY 4.0; LeanSonic `#1573`):**
  Clean-room formalization of the empirical taxonomy of `fence.release.sync_restrict::shared::cta.cluster` ordering scope limits (`shared::cta` only — does not order remote `st.shared::cluster` / `st.async.shared::cluster` DSM writes) and cross-SM DSM buffer-reuse races prior to consumer `barrier.cluster.wait`. LeanSonic's Lean 4 state-machine soundness proofs (`spec/LeanSonic/Proofs/ClusterSyncContracts.lean`) and matching PTX auditor (`tools/ptx_cfg_sync_audit.py::audit_ptx_cluster_dsm_sync_1573`) were authored completely from scratch; zero external code was copied.


- **Serial Short-Shared-Prefix Slot Spreading & Client-Replayed `reasoning_content` Opt-Out Honoring (`jesdga95/basalt#5145`/`#5153` & `jesdga95/basalt#5130`/`#5155`, MIT License; LeanSonic `#1599`):**
  Clean-room self-audit identifying single-slot thrashing across serial sessions sharing only a short prefix and unstripped client-replayed `reasoning_content` under `preserve_thinking: false` / `clear_thinking: true` / `drop_thinking: true`. LeanSonic's Lean 4 formal proofs & `LowRustIR` guards (`spec/LeanSonic/Proofs/SlotSpreadAndReasoningOptOut1599.lean`), `StickySlotTable::should_yield_short_shared_hit_1599`, and shared `serving/mod.rs` structural opt-out parser + `strip_historical_reasoning_on_opt_out` were authored completely from scratch; zero external code was copied.

- **Machine-Checked Grammar-Constrained Decoding EOS Soundness, Safe Pruning & Dead-End Freedom (Manu Bhat, Arnav Dandu, Kanghee Park & Loris D'Antoni, *Machine-Checked Grammar-Constrained Decoding* / `GreatGramma`, `arXiv:2611.38514` & `arXiv:2502.05111`; Paul Kronlund-Drouault, *Semantic Prefix Oracles for LLM Decoding: Contracts and Differential Validation* / `Aufbau`, `arXiv:2609.35425`, LMPL '26; Rajan Maghera et al., *AGDecode: Semantic Attribute Grammar Derivatives for Safety-Constrained Decoding*, `arXiv:2610.36105`, CC BY 4.0; LeanSonic `#1609`):**
  Clean-room Lean 4 formalization of EOS lexer-flush soundness and EOS/control-token disjointness (`spec/LeanSonic/Proofs/GrammarEosAndDeadEndFreedom.lean`), EOS-priority mask & transition enforcement in `crates/leansonic-core/src/grammar.rs`, and bounded-BFS Safe Pruning & Dead-End Freedom differential tests (`crates/leansonic-core/tests/grammar_eos_dead_end_prop.rs`); zero external code was copied.

- **Qwen3.8 Sampled MTP Combined `top_k` + `top_p` Exact Partial Selection & Tie-Order Regression (`vllm-project/vllm#67953` / `PR #75167` Apache-2.0, `sgl-project/sglang#58346` Apache-2.0, `Niko1221/Strata#11658` MIT, `jesdga95/basalt#4323` MIT, `google/guava` `TopKSelector` Apache-2.0, *Qrita* `arXiv:2602.01518`, Leviathan et al. ICML 2023; LeanSonic `#1612`):**
  Clean-room empirical A/B1/B2/C evaluation on physical `RTX PRO 5000 72 GB` (`Qwen3.8-Flash-Next Z24`) rejecting streaming bounded-`2k` selection (Arm C, `+2.03%..+2.39%` slower dist build than Arm B2 on real sparse logit rows) and adopting Lean 4-verified `select_nth_unstable_by(k) + sort(prefix k)` across `1 <= top_k <= 128 && top_k < n` for all `0 < top_p <= 1.0` (`spec/LeanSonic/Proofs/Qwen38SampledMtpOpt1564_1569.lean`, `crates/leansonic-core/src/spec_sampling.rs`, `docs/benchmarks/qwen38_1612_mtp_topk_topp_20261228.md`); zero external code was copied.

- **Per-Request `cache_salt` Tenant Isolation Across All Prefix/KV/Checkpoint/Disk Cache Tiers (`Niko1221/Strata#12146` MIT License, `ashhart/TensorFold#12388` Apache-2.0 License; LeanSonic `#1616`):**
  Clean-room security hardening of multi-tenant OpenAI serving against cross-tenant KV/prefix timing side-channels via optional per-request `cache_salt` validation and domain-separated 64-bit tenant tag matching. LeanSonic's Lean 4 formal isolation theorems and `LowRustIR` predicates (`spec/LeanSonic/Proofs/CacheSaltIsolation1616.lean`), OpenAI parser validation (`crates/leansonic-core/src/serving/mod.rs`), tenant-tagged prefix/slot/checkpoint/disk cache tiers (`sticky_slot.rs`, `qwen_bpe.rs`, `prefix_park.rs`, `prefix_park_tiered.rs`, `nvme_prefix_cache.rs`), and loopback HTTP + 7-tier isolation test suite (`crates/leansonic-core/tests/cache_salt_isolation_1616.rs`) were authored completely from scratch; zero external code was copied.

- **Incremental Immutable-Prefix Block Skip (Zero-D2H / Zero-SHA-256) on Streamed Disk Re-Park (`jesdga95/basalt#5183`, MIT License; LeanSonic `#1617`):**
  Clean-room work-denominator insight avoiding redundant GPU->Host D2H DMA, CPU SHA-256 hashing, and NVMe rewrites over complete immutable prefix blocks already verified on disk during append-only multi-turn eviction. LeanSonic's Lean 4 formal conservative-floor, zero-stale-tail, fail-closed fallback, and monotonic work-reduction proofs (`spec/LeanSonic/Proofs/IncrementalDiskRepark1617.lean`), `ParkedSnapshotProvenance` tracking (`sticky_slot.rs`), `Q4KVDT01` atomic delta park & `0-ULP` base+delta stitching (`nvme_prefix_cache.rs`, `blocks/gdn_qsa_moe/multiseq_park.rs`), and Gate 3/4/5 differential + physical Blackwell ABBA verification (`crates/leansonic-core/tests/incremental_disk_repark_1617.rs`, `docs/benchmarks/nvme_1617_incremental_disk_repark_20261228.md`) were authored completely from scratch; zero external code was copied.

- **Qwen3.8 Sampled MTP Full-Vocab Max & Prefilter AVX2 + POPCNT (`Niko1221/Strata#12082` MIT, `jesdga95/basalt#4027` MIT, `vllm-project/vllm#66521`/`#73149` Apache-2.0, `sgl-project/sglang#49528` Apache-2.0, Kersten et al. SIMD selection, *Qrita* `arXiv:2602.01518`, Leviathan et al. ICML 2023; LeanSonic `#1627`):**
  Clean-room x86_64 AVX2 + POPCNT vectorization of full-vocabulary max + finiteness scan (32-wide 4-accumulator `_mm256_max_ps` + `_mm256_max_epu32` abs-bits guard + `stmxcsr` IEEE-754 check) and exact ceiling-`f32` (`next_up_f32_ge_f64_1627`, Arm D) / `f64` (`_mm256_cvtps_pd`, Arm C fallback) prefilter bitmask compaction while preserving LeanSonic's exact `#1013`/`#1020`/`#1030`/`#1612` truncation, tie-break, and Neumaier normalization semantics (`spec/LeanSonic/Proofs/Qwen38MtpAvx2Prefilter1627.lean`, `crates/leansonic-core/src/spec_sampling.rs`, `crates/leansonic-core/tests/qwen38_mtp_avx2_prefilter_1627.rs`, `docs/benchmarks/qwen38_1627_mtp_avx2_prefilter_20261229.md`); zero external code was copied.

- **Qwen4 JSON Schema Shared Immutable `ObjectFields` Property Table (`Niko1221/Strata#4113` MIT, `jesdga95/basalt#1151` MIT, `vllm-project/vllm#78329`/`#73535` Apache-2.0, `sgl-project/sglang#47018`/`#57870` Apache-2.0, *XGrammar* `arXiv:2411.15100`, *Parser Stack Classification* `arXiv:2608.03065`, *Grammar-as-a-Drafter* `arXiv:2611.28349`; LeanSonic `#1630`):**
  Clean-room sharing of the immutable per-request property table inside private `Frame::ObjectFields.properties` via `Arc<Vec<(String, JsonSchema, bool)>>` while preserving exact value-based `PartialEq`/`Hash` and zero cross-request sharing (`spec/LeanSonic/Proofs/GrammarSharedObjectFields1630.lean`, `crates/leansonic-core/src/grammar.rs`, `crates/leansonic-core/tests/grammar_shared_object_fields_1630.rs`, `docs/benchmarks/qwen4_1630_shared_object_fields_20261229.md`); zero external code was copied.

- **BasinKV Opt-In NVMe Cold Tier & Layer-Ahead `L=1..2` Sparse KV Prefetcher (MiniMax `MFlashKV`, MIT License, Dec 2026; LeanSonic `#1628`):**
  Clean-room conceptual inspiration for overlapping layer-ahead sparse KV block reads from NVMe SSD with Transformer layer compute (`L = 1..2`) while preserving exact fallback soundness. LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/BasinKvColdTier1628.lean`), 4 KiB `O_DIRECT` aligned block store & disjoint `(L + 1)`-slot staging ring (`crates/leansonic-core/src/basin_kv_nvme.rs`), `BasinKvHostSlot` & `Q38BasinKvRuntime` opt-in integration (`--basin-kv-tier nvme`, `basin_kv.rs`, `qwen38_gpu/moe_verify.rs`), and differential + physical `O_DIRECT` NVMe/GPU verification (`crates/leansonic-core/tests/basin_kv_cold_tier_1628.rs`, `docs/benchmarks/basinkv_1628_nvme_cold_tier_20261229.md`) were authored completely from scratch; zero external code was copied.

- **Client-Merged Multi-Step Assistant `tool_calls` Stepwise Splitting for `0-ULP` Prefix Reuse (`jesdga95/basalt#5291`, MIT License; LeanSonic `#1634`):**
  Clean-room architectural inspiration for splitting client-compacted multi-step assistant `tool_calls` back into stepwise model order using canonical response-prefix ID tags while failing closed on single-step parallel calls, external/unmarked IDs, interleaved runs, or unmatched tool results. LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/ServingToolStepSplit1634.lean`), `split_merged_tool_steps_with_parts` (`crates/leansonic-core/src/serving/mod.rs`), and differential prefix/cache parity tests (`crates/leansonic-core/tests/serving_tool_step_split_1634.rs`) were authored completely from scratch; zero external code was copied.

- **Shallow-Depth (`k = 1..2`) Speculative Re-Probing & Zero-Extra-Row Bonus-Token Depth-2 Calibration (`ashhart/TensorFold#12472`, Apache-2.0 License; LeanSonic `#1635`):**
  Clean-room architectural inspiration for unsticking shallow-depth speculative drafting lock-in via periodic bounded next-bucket probing in `CurveKController` and zero-extra-row depth-2 calibration against already-computed bonus token `ver[1]`. LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/CurveKDepthProbe1635.lean`), 100%-Critical-Domain `spec_curvek.rs` shallow-probe & shadow update, `DraftPolicy::observe_depth2_shadow`, and `qwen38_mtp.rs` bonus-row calibration hook (`crates/leansonic-core/tests/curvek_depth_probe_1635.rs`) were authored completely from scratch; zero external code was copied.

- **Qwen3.8 Full-Vocab Sampled MTP Top-32-Bit 8-Bit LSD Radix Sort + Local Equal-Key Repair (Michael Herf, *Radix Tricks*; Jan Wassenberg & Peter Sanders, *Engineering a Multi-core Radix Sort*, `arXiv:1008.2849`; `Niko1221/Strata#10469` MIT; `jesdga95/basalt#4027` MIT; `vllm-project/vllm#66521`/`#73149` Apache-2.0; `sgl-project/sglang#58627` Apache-2.0; Leviathan et al. ICML 2023; LeanSonic `#1637`):**
  Clean-room single-pass 4-digit `u32[4][256]` (`4 KiB`) histogram + 4-pass 8-bit stable LSD scatter on inverted top-32-bit positive `f64` keys with single-bucket pass skipping, concentrated-LSB fail-closed fallback, and exact local equal-key inversion repair preserving bit-exact `(w desc, id asc)` total order. LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/Qwen38MtpRadixSort1637.lean`), 100%-Critical-Domain `radix_sort_top32_lsd_1637` (`crates/leansonic-core/src/spec_sampling.rs`), differential tests (`crates/leansonic-core/tests/qwen38_mtp_radix_sort_1637.rs`), and physical `RTX PRO 5000 72 GB` ABBA verification (`docs/benchmarks/qwen38_1637_mtp_radix_sort_20261229.md`) were authored completely from scratch; zero external code was copied.

- **Qwen3.8 Full-Vocab Sampled MTP Normalization Denominator Reuse (`Niko1221/Strata#11658` MIT, `vllm-project/vllm#66792` Apache-2.0, `sgl-project/sglang#57415` Apache-2.0, `jesdga95/basalt#4933` MIT, Milakov & Gimelshein `arXiv:1805.02867`, Blanchard et al. `arXiv:1909.03469`, Leviathan et al. ICML 2023; LeanSonic `#1646`):**
  Clean-room 4-arm (`A / B / C / D`) empirical evaluation on physical `RTX PRO 5000 72 GB` (`Qwen3.8-Flash-Next Z24`) adopting Arm B (`sum_kept = sum_all` reuse strictly gated to final accepted untruncated `248,320`-vocab `top_k = 0, top_p = 1.0, dropped_tail = 0` rows) while keeping `qwen38_mtp.rs` untouched after Arm C alone missed `<= 0.98` and Arm D matched Arm B within `-0.14%`. LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/Qwen38MtpNormReuse1646.lean`), 100%-Critical-Domain guard in `crates/leansonic-core/src/spec_sampling.rs`, differential tests (`crates/leansonic-core/tests/qwen38_mtp_norm_reuse_1646.rs`), and ABBA receipt (`docs/benchmarks/qwen38_1646_mtp_norm_reuse_20261229.md`) were authored completely from scratch; zero external code was copied.

- **Inkling-2-Mini Cancelled Chunked-Prefill Exact `gpu_pos` Checkpoint Commit Length (`kindlingai/tessera#4949`, MIT License; LeanSonic `#1652`):**
  Clean-room self-audit preventing sticky-prefix wipe before chunk 0 and KV/`short_conv4` double-feeding after `>= 1` chunk when cancelling a non-chunk-aligned multi-turn prefill in `serve_batch.rs`. LeanSonic's Lean 4 formal proofs and `LowRustIR` helper (`spec/LeanSonic/Proofs/Inkling2CancelCheckpoint1652.lean`, `ink2_cancelled_prefill_commit_len_1652_ir`) and unified `release_cancelled_pending_slot` guard were authored completely from scratch; zero external code was copied.

- **Muse-Glimmer & NemoChonk Opening-Only Shared-Prompt Live Parking & Combined Pop+Park RAM Budget (`Niko1221/Strata#12277`, `#12260`, MIT License; LeanSonic `#1651`):**
  Clean-room self-audit ensuring long live conversations are parked to Host RAM before GPU slot-0 mutation when an incoming side request shares only a short opening prefix, and enforcing overflow-free `pool_used + pinned_restore + outgoing_snap <= budget_bytes` prior to snapshot allocation. LeanSonic's Lean 4 formal proofs and `LowRustIR` predicates (`spec/LeanSonic/Proofs/PrefixParkHardening1651.lean`, `park_on_opening_divergence_1651_ir`, `park_with_pinned_budget_fits_1651_ir`, `park_pinned_headroom_1651_ir`), `UnifiedPrefixParkPool` read-only peek/proactive eviction (`prefix_park.rs`), and pre-allocation snapshot byte estimators (`serve_muse_glimmer.rs`, `serve_nemochonk.rs`) were authored completely from scratch; zero external code was copied.

- **Qwen3.8 `top_k = 0, 0.5 <= top_p < 1` AVX2 Prefilter & Exact `u128` Excluded-Mass Bound (`Niko1221/Strata#12082` MIT, `jesdga95/basalt#4027` MIT, `vllm-project/vllm#65004` Apache-2.0, `sgl-project/sglang#58627` Apache-2.0, Blanchard et al. `arXiv:1909.03469`, Leviathan et al. `arXiv:2211.17192`; LeanSonic `#1653`):**
  Clean-room 3-arm (`A / B / C`) empirical evaluation on physical `RTX PRO 5000 72 GB` (`Qwen3.8-Flash-Next Z24`) adopting Arm B (`AVX2+POPCNT` 32-wide max + ceiling-`f32` prefilter extended to `top_k = 0, 0.5 <= top_p < 1, V = 248,320`, `B/A = 0.8891`, `-11.09%` E2E, `95% CI [0.8864, 0.8918]`) as default `Auto` while retaining Lean 4-proved Arm C (`ExactU128`, `C/B = 0.9946 > 0.99` on Main `p = 0.95` and `0.9561` / `-4.39%` on Aux `T = 0.8, p = 0.99`) as an explicit opt-in mode. LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/Qwen38TopPExactBound1653.lean`), 100%-Critical-Domain implementation (`crates/leansonic-core/src/spec_sampling.rs`), oracle tests (`crates/leansonic-core/tests/qwen38_1653_topp_exact_bound.rs`), and ABBA receipt (`docs/benchmarks/qwen38_1653_topp_prefilter_20261229.md`) were authored completely from scratch; zero external code was copied.

- **Qwen3.8 `top-p` 30-Bucket Exact `u128` Exponent Histogram & Prefix-Only Partition Sort (`vllm-project/vllm#65004`, `#65101`, `#59785` Apache-2.0; `sgl-project/sglang#58627`, `#54723` Apache-2.0; `jesdga95/basalt#4027` MIT; `Niko1221/Strata#12082` MIT; Qrita `arXiv:2602.01518`; Blanchard et al. `arXiv:1909.03469`; LeanSonic `#1658`):**
  Clean-room `600 B` stack (`[u128; 30]` + `[u32; 30]`) exact `2^81`-unit exponent histogram + crossing-bucket prefix partition (`j <= b`, `4,096 <= n <= 131,072`, `m <= n / 2`, `b < 29`, `P * U < 2^(106 - b)`) sorting only `cands[..m]` and certifying `w_{r-1} > 2^-28` & `F * D >= (S + U) * P` (`B/A = 0.9527`, `-4.73%` E2E, `36`-pair `95% CI [0.9469, 0.9585]`, flat `T = 2.5` `1.0003`, `+0 B` VRAM, `0-ULP`) before falling back to full sort with zero dropped candidates. LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/Qwen38TopPExpHist1658.lean`), 100%-Critical-Domain implementation (`crates/leansonic-core/src/spec_sampling.rs`), 20,000-row oracle & counterexample tests (`crates/leansonic-core/tests/qwen38_1658_topp_exp_hist.rs`), and physical `RTX PRO 5000 72 GB` ABBA verification (`docs/benchmarks/qwen38_1658_topp_exp_hist_20261230.md`) were authored completely from scratch; zero external code, rounding schemes, or tie-break rules were copied.

- **Muse-Glimmer-1.5-30B Hybrid Suffix-Lookup + `DFlash-2` Wide `B = 32` Verification (`jesdga95/basalt` v0.12.0 `--lookup 3` + `DFlash-2`, MIT License; LeanSonic `#1662`):**
  Clean-room benchmark insight motivating hybrid combination of 5-layer `DFlash-2` neural block drafting (`15` tokens) with zero-VRAM prompt/output N-gram suffix extension and gapped variable-slot template re-synchronization up to `B = 32` (`+0 B` VRAM) plus pre-draft `SuffixDrafter::copy_consensus` bypass and exponential rejection-backoff cooldown. LeanSonic's Lean 4 formal proofs and `LowRustIR` controller (`spec/LeanSonic/Proofs/MuseGlimmerHybridSuffix1662.lean`), `extrapolate_hybrid_suffix_1662` (`crates/leansonic-core/src/pattern_extrap.rs`), exact `0-ULP` 2-term `b16` `B = 32` solo verify & chunked `kv5l` tap commit (`crates/leansonic-core/src/blocks/swa_gqa_dense_nvfp4/`), and physical `RTX PRO 5000 72 GB` ABBA verification were authored completely from scratch; zero external code was copied.

- **Qwen4-35B-A3B Linear Hybrid `1L MTP + 5L DFlash-2` (`dMTP`) Speculative Policy (`jesdga95/basalt` v0.12.0 linear `dmtp`, MIT License; LeanSonic `#1663`):**
  Clean-room benchmark insight motivating sequential device-stream chaining of 1-layer NVFP4 `MTP` first-token prediction (`t_1`) into 5-layer `DFlash-2` block drafting (`[d_2 .. d_K]`) with strictly linear target verification (`0` tree branching) and high-EMA / low-confidence short-circuiting. LeanSonic's Lean 4 formal disjointness, admission, and window-bound proofs (`spec/LeanSonic/Proofs/Qwen4LinearDmtp1663.lean`), disjoint `step_meta[272..276)` CUDA Graph handoff (`kernels/include/common/dflash2_common.cuh`, `crates/leansonic-core/src/blocks/spec/dflash2_w8_host.rs`, `crates/leansonic-core/src/blocks/gdn_qsa_moe/mtp.rs`), and 3-arm physical `RTX PRO 5000 72 GB` ABBA evaluation were authored completely from scratch; zero external code was copied.

- **Qwen4-35B-A3B 16 GB Zero-Sync Dual-Tier Hot-Expert VRAM Pool & Two-Phase Non-Blocking Per-Window Promotion (`jesdga95/basalt` v0.12.0 adaptive expert tiering, MIT License; Yu et al. `arXiv:2611.04794`; LeanSonic `#1664` Phase A):**
  Clean-room 16 GB benchmark insight motivating replacement of static `27/40` whole-layer NVFP4 residency (`13` spilled layers thrashing on `B = 8` verify) with a default `40/40 HostPinned` + unified 40-layer hot-expert VRAM pool paired with zero-sync device-LUT dual-tier MoE kernels (`q4_moe_nvfp4_{up,down}_dual_1664`), full 40-layer `decode_graph_logits` / `verify_graphs` CUDA Graph capture, and accepted-only `0.85x`-decayed two-phase non-blocking background `h2d_stream` promotion. LeanSonic's Lean 4 formal bijection, DMA-compute disjointness, and hysteresis proofs (`spec/LeanSonic/Proofs/Qwen4HotExpertPool1664A.lean`), dual-tier CUDA kernels (`kernels/blocks/mixer/qsa_index_nvfp4_sm120.cuh`), runtime scheduler (`crates/leansonic-core/src/bevy_cache.rs`, `crates/leansonic-core/src/blocks/gdn_qsa_moe/`), and physical `RTX 5070 Ti 16 GB` ABBA verification were authored completely from scratch; zero external code was copied.

- **Qwen4-35B-A3B 16 GB VMM-Elastic Dual-Tier Pool-Cooperative `16K` Prefill & Roofline Dual-Bus Share Solver (`jesdga95/basalt` v0.12.0 resident+streamed prefill benchmark motivation, MIT License; LeanSonic `#1664` Phase B):**
  Clean-room `16 GB` `16K` prefill optimization retaining a `32`-slot-aligned (`2 MiB` Blackwell VMM granule-exact, `0 B` waste) Two-Band uniform `UnifiedExpertPool` (`4,864` resident GDDR7 slots = `121–122` experts/layer across all `40` layers) during `1`-chunk `16K` prefill while streaming only the remaining `134–135` cold experts/layer (`-47.5%` PCIe H2D volume) via a right-sized phase-disjoint stager (`228 MiB` vs `432 MiB`) and CTA-uniform Dual-Tier `W4A4` Tensor Core prefill kernels (`q4_pf_moe_nvfp4_{up,down}_w4a4_bm64_dual_1664b`), then VMM-growing back to `6,720–7,136` slots in `< 0.5 ms` for decode without invalidating `CUdeviceptr` or 40-layer CUDA Graphs. LeanSonic's Lean 4 formal partition, VMM divisibility, shrink safety, and Dual-Bus Roofline `K_cpu` share proofs (`spec/LeanSonic/Proofs/Qwen4HybridPrefill1664B.lean`), CUDA kernels (`kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh`), runtime integration, and physical `RTX 5070 Ti 16 GB` ABBA verification were authored completely from scratch; zero external code was copied.

- **Symmetric 3-Variant CJK `ScriptGuard` (`JA` / `ZH-Hans` / `ZH-Hant`), Long-Form `*-strict` Non-Unlocking Policy & 6-Model Serving Layer Rollout (`jesdga95/basalt` `#1747` / PR `#1940` MIT License; `Niko1221/Strata` `#8378` MIT License; public Unicode / JIS X 0208 / GB 2312-80 / Big5 standards; LeanSonic `#1685`):**
  Clean-room problem-space context from public multilingual script-leakage discussions (noting that block-level CJK bans conflate Japanese Kanji, Simplified Chinese, and Traditional Chinese inside `U+4E00..=U+9FFF`, and that short sliding-window double-hit unlocks can drop Hanzi variant filtering mid-way through long-form responses). LeanSonic's symmetric 3-bitmap BMP CJK allowlist generator (`tools/gen_cjk_script_tables_1685.py`, `crates/leansonic-core/src/serving/cjk_script_tables_1685.rs`), Lean 4 SSOT invariants (`off_mode_never_masks_1685`, `strict_mode_never_unlocks_cjk_1685`, `code_span_always_exempt_1685`, `auto_detection_disjoint_fallback_1685`, `masked_argmax_subset_fast_accept_1685` in `spec/LeanSonic/Proofs/ServingAndPrompt/ServingBpePipelineSsot1129.lean`), zero-D2H subset-argmax fast-accept `TurnScriptFilter` (`crates/leansonic-core/src/serving/pipeline.rs`), and rollout across all 6 model serving backends were authored completely from scratch; zero external code or tables were copied.

- **Shared Schema-Aware XML/ATEM Tool-Parameter Coercion & Bounded Iterative `$ref`/`allOf`/`anyOf`/`oneOf` Resolver (`kindlingai/tessera#5088`, MIT License; LeanSonic `#1669`):**
  Clean-room self-audit fixing numeric/boolean coercion of `"type": "string"` (and `$ref`/`allOf`/`anyOf`-resolved string) XML `<parameter=...>` values (`"3.10"`, `"00123"`, `"200"`, `"true"`) across Qwen4/Qwen3.8/Dory2 and unifying deep `$ref`/`allOf`/`anyOf`/`oneOf`/`type`-array resolution across Muse-Glimmer ATEM and XML tool formatters. LeanSonic's Lean 4 formal proofs and `LowRustIR` combinators (`spec/LeanSonic/Proofs/ServingAndPrompt/InklingAndQwenToolCalls1172.lean`), cycle-safe heap-worklist RFC 6901 local pointer resolver (`resolve_tool_param_schema_type`, `format_openai_tool_call_json_args_with_tool` in `crates/leansonic-core/src/serving/mod.rs`), and cross-model wiring (`http_server.rs`, `channel_dialects.rs`, `gguf_tokenizer.rs`) were authored completely from scratch; zero external code was copied.

- **Multi-Agent Shared System-Preamble Non-Clobber (`Niko1221/Strata` PR `#12649`, MIT License), Admission-Time Pending NVMe Restore Pinning (`ashhart/TensorFold` PR `#12672`, Apache-2.0 License), & Non-Blocking Multi-Slot Disk-Park Restore Worker (`jesdga95/basalt#5410`, MIT License; LeanSonic `#1695`, `#1670`):**
  Clean-room self-audit preventing `isSupersededTailSnapshot` from deleting distinct multi-agent conversations sharing a long (`>= 75%`) `[system + tools]` preamble, pinning pending NVMe restore targets against admission-time `evict_lru_for_write` / `drop_superseded` unlinking across `entries.len() >= 2` and `RamImage -> StreamDisk` fallback, and offloading multi-GiB `.evict.bin` reads + SHA-256 verification off the single Qwen4 scheduler thread onto a cooperative background reader worker when `active_slots >= 1` (`0%` `C = 1` solo overhead, `0 ms` NVMe-read Tail-ITL stall on active decode windows). LeanSonic's Lean 4 formal proofs and `LowRustIR` state-machine guards (`spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskEvictAndPrefixReuse.lean`), `PromptParkPool` / `StreamingDiskParkStore` turn-floor & restore-pin lifecycle (`sticky_slot.rs`, `nvme_prefix_cache.rs`), and non-blocking `serve_qwen4.rs` worker orchestration were authored completely from scratch; zero external code was copied.

- **Single-Candidate 1-Byte JSON `LiteralUnion` Parent-State Hoist (`jesdga95/basalt` PR `#2930` & `Niko1221/Strata` PR `#12378` MIT License context; `XGrammar` `arXiv:2411.15100`; LeanSonic `#1671`), 4-Period `0..999` Decimal-Difference `B = 32` Series Extrapolation (`jesdga95/basalt` `SuffixDrafter::propose_series` MIT License; LeanSonic `#1675`), & Tile-First L2-Aware `ldmatrix.x4` + `BM = 128` `4×` Key-Reuse QSA Block Scorer (`jesdga95/basalt` PR `#5508`, PR `#5505` MIT License; LeanSonic `#1696`):**
  Clean-room distillation of three `0-ULP` inference optimizations: (1) hoisting post-byte parent normalization once per allow-mask / uniqueness query when a top-level `Frame::LiteralUnion` has `1` candidate and `1` remaining byte (`grammar.rs`); (2) startup `0..=999` canonical decimal 1-token roundtrip lookup + 4-block (`p ∈ 32..=128`) arithmetic-difference `31`-token proposals verified via target `B = 32` on `Muse-Glimmer-1.5` (`pattern_extrap.rs`, `blocks/swa_gqa_dense_nvfp4/mod.rs`); and (3) tile-first `(q_tiles, k_stripes)` L2-cooperative grid ordering, bank-conflict-free `ldmatrix.sync.aligned.m8n8.x4.shared.b16` B-fragment loading, and `512`-thread `BM = 128` `4×` pooled-key-reuse QSA block scoring (`kernels/blocks/mixer/qsa_index_nvfp4_sm120.cuh`, `blocks/gdn_qsa_moe/gdn_qsa.rs`). LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/Step4GpuAndSpecOpt1671_1696.lean`, `PrefillAndSwizzle.lean`), CUDA kernels, Rust runtime wiring, and physical Blackwell `ABBA` benchmarks were authored completely from scratch; zero external code was copied.

- **Complete CUDA Driver FFI Unsafe Boundary Safety Contracts (`KaPilot`, Minghua Wang, Yuxi Ling, Mingzhi Gao, Yuwei Liu, Lin Huang, `arXiv:2607.21957`, Jul 2026, CC BY 4.0) & NaN-Sentinel OOB / Non-Contiguous Strided GPU Verification Harness (`robust-kbench`, Robert Tjarko Lange et al., `arXiv:2509.14279`, Sep 2025; `SakanaAI/robust-kbench`, Apache-2.0 License; LeanSonic `#1686`):**
  Clean-room adaptation of unsafe Rust/FFI pointer provenance and boundary safety precondition contracts (`memsetD8`, `memsetD32`, `dtoD`, `batchMemcpy`, `hostRegister`, `vmmMap`, `launchKernel`) and sentinel-poisoned (`0x7FC01686` IEEE-754 quiet NaN / `0xDEADBEEF`) head, inter-row gap, and tail OOB guard margins with non-contiguous strided `0-ULP` parity and `cuEventSynchronize` timing-integrity verification. LeanSonic's Lean 4 formal proofs (`spec/LeanSonic/Proofs/CudaFfiUnsafeContracts.lean`), `LowRustIR` wrappers (`crates/leansonic-core/src/{ffi_borrow.rs,cuda_ffi.rs}`), static mutation-killing auditor (`tools/audit_ffi_aliasing.py`), and sentinel/strided GPU harness (`crates/leansonic-core/src/gpu_sentinel_harness.rs`) were authored completely from scratch; zero external code was copied.

- **Metamorphic Whitespace/Comment Representation Invariance for Expanded-PTX Cluster DSM Synchronization Verification (Enea Raffaele Ilario Papaleo, Luca Guglielmo, Giovanni Denaro, *Metamorphic Testing of Transpilers via Mutation Consistency of Programs*, `arXiv:2607.29247`, Jul 2026, arXiv non-exclusive distribution license; LeanSonic `#1723`):**
  Clean-room application of representation-invariant metamorphic testing across newline, single-line space, `//` line-comment, and `/* ... */` block-comment PTX statement layouts against `spec/LeanSonic/Proofs/ClusterSyncContracts.lean::clusterTraceSafe` (`2,202` allowed / `598` rejected exhaustive `1..=4` DSM sequences). LeanSonic's lexical PTX comment/statement extractor and DSM trace auditor (`tools/ptx_cfg_sync_audit.py`) were authored completely from scratch; zero paper-accompanying code was used.

- **Mistral-5-Nano (`NemoChonk`) Multi-Slot Row-Parallel Independent-KV INT8 DSA Indexer (`Niko1221/Strata#11742` MIT, `jesdga95/basalt#4963` MIT, `vllm-project/vllm#72216` Apache-2.0, `sgl-project/sglang#60976` Apache-2.0, *FlashInfer* `arXiv:2501.01005`, *LiteTopK* `arXiv:2607.11976`; LeanSonic `#1702`), 5-Warp Parallel `__match_any_sync` + Ballot Leader-Rank MoE Group Deduplication (*GPU Multisplit* §5.4 `arXiv:1701.01189`, `Niko1221/Strata#11729` MIT, `vllm-project/vllm#78657` Apache-2.0, `sgl-project/sglang#61106` Apache-2.0; LeanSonic `#1724`), & 16 GB Offloaded `B <= 32` Dual-Bus AVX2 Cold-Expert MoE + Wide Verify (`jesdga95/basalt` v0.12.0 benchmark motivation, MIT License; LeanSonic `#1715`, `#1716`):**
  Clean-room formal verification and Blackwell `sm_120` implementation of: (1) row-parallel per-slot INT8 DSA Pass 1 + Pass 2 borrowing `426,240 B` of idle `dsa_split_o_b16` (`+0 B` VRAM, `256 -> 16` launches across 8 DSA layers, `+12.34%` `N=10` ABBA `10/10` wins at `100% 0-ULP`); (2) 5-warp (`160`-thread, `10,260 B` SMEM) `rank % 3 == 0` leader-ordered MoE group deduplication (`11.61 -> 1.75 µs` / `-84.91%`, `+1.41%` `N=20` ABBA `20/20` wins at `100% 0-ULP`); and (3) `B <= 32` Dual-Bus GPU + multi-row AVX2 cold-expert `NcCpuMoePool` + `9`-bit `MAX_GROUP_K = 3` (`2 CTAs/SM`) deduplicated NVFP4 MoE + `+0 B` in-place batched MTP KV sync (`spec/LeanSonic/Proofs/NemoChonkWave2_1702_1715_1716_1724.lean`, `kernels/nemochonk_sm120.cu`, `crates/leansonic-core/src/blocks/gdp_dsa_moe/`); zero external code was copied.

- **Dory2.0-4B `8 <= B <= 16` `0-ULP` Butterfly-Split-K `W8A8 IMMA.16832` Tensor Core Decode (`ggml-org/llama.cpp` PR `#32766` MIT benchmark motivation; LeanSonic `#1714`), `+0 B` Device VRAM Subset-Row Masked GPU Re-Selection for Multi-Slot JSON Cohorts (`vllm-project/vllm` PR `#62485` / `#76344` Apache-2.0, `sgl-project/sglang` PR `#58669` Apache-2.0, `Niko1221/Strata` PR `#12436` MIT, `jesdga95/basalt` PR `#2930` MIT, *XGrammar* `arXiv:2411.15100`, *SGLang* `arXiv:2312.07104`; LeanSonic `#1706`), & Opt-In `C = 2` Concurrent `4,096`-Token Non-Terminal Chunk State Fork (`jesdga95/basalt` PR `#2553` & PR `#4973` MIT, `Niko1221/Strata` PR `#12181` MIT, `vllm-project/vllm` PR `#75667` Apache-2.0, `sgl-project/sglang` `#62209` / PR `#62211` Apache-2.0, *Marconi* `arXiv:2411.19379`, *RadixAttention* `arXiv:2312.07104`, *PagedAttention* `arXiv:2309.06180`; LeanSonic `#1720`):**
  Clean-room Lean 4 formal verification (`spec/LeanSonic/Proofs/Dory2Wave3_1706_1714_1720.lean`) and Blackwell `sm_120a`/`sm_121a` implementation of: (1) `18,432 B` (`3 CTAs/SM`) 8-warp `(sub * 8 + w)` butterfly Split-K `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` projections (`BN = 16` / `BN = 8`, `GDP6` `920` CTAs, `GQA3` `320` CTAs) + `16 KiB` SMEM `bf16_state_update_exit_b16` + `1 <= B <= 16` `ad_up_res_q8_f32`; (2) cohort-indexed `row_mask_r` popcount-packed `4,096 × u32` grammar allow-mask re-selection borrowing `278,528 B` of post-layer `gqa_part_o` (`+0 B` device VRAM, `0` CUDA Graph re-captures, `intersect_if_nonempty` prior to `tool_choice=none` clearing); and (3) opt-in `C = 2` swap-aware (`slot_b - 1` / `slot_a - 1`) `303,267,840 B` non-terminal `4,096`-token GDP/Conv/KV D2D boundary state fork under `#1616` verified `cache_salt` isolation (`kernels/dory2_sm120.cu`, `crates/leansonic-core/src/blocks/loop_gdp_gqa/`, `crates/leansonic-cli/src/serve_dory2.rs`); zero external code was copied.

- **Standalone Zero-Dependency `FITQ 2.0` (`0.50–6.00 bpw` 2D Sylvester Hadamard `RHT` + 15-Code `16 × 16` Tail-Biting Trellis + Factored-`centre` `dp4a`/`IMMA.16832`) `Muse-Glimmer-1.5-30B` `16 GB` 52-Layer Full-Residency Backend & 3-Way `3.00 bpw` Head-to-Head Tournament (`Morrowmake/fitq` `FORMAT.md` CC BY 4.0 specification & `Apache-2.0` converter; Erdal Arikan, *Channel Polarization*, `arXiv:0807.3917`; Ido Tal & Alexander Vardy, *List Decoding of Polar Codes*, `arXiv:1105.6164`; Ling Liu et al., *Polar Lattices for Lossy Compression*, `arXiv:1702.06764`; Albert Tseng et al., *QuIP#* `arXiv:2402.04396` & *QTIP* `arXiv:2406.11235`; LeanSonic `#1726`):**
  Clean-room zero-dependency standalone Rust + CUDA + Lean 4 implementation (`crates/leansonic-fitq2/`, `spec/LeanSonic/Proofs/Fitq2Resident1726.lean`, `crates/leansonic-core/src/blocks/swa_gqa_dense_nvfp4/alt_linear_1726.rs`) authored completely from scratch from the public `CC BY 4.0` `FITQ 2.0` Container v2 format specification (`FORMAT.md`) and benchmarked head-to-head against clean-room `Polar WS3` (`FWHT-512` + `BlockLDLQ` + 2-stage Construction-$D$ Polar coset + `L_max = 10` canonical prefix `3.000 bpw`), `LeanSonic FLIST 3.00 bpw`, and Meta `NVFP4` (`4.50 bpw`) across 100-chunk `202,048`-vocab WikiText-2 KLD, 12-matrix empirical Hessian `Fisher-SQNR`, and `RTX 5060 Ti` / `RTX 5070 Ti` `16 GB` `52/52` resident + `5L DFlash-2` + `BasinKV` `32K..256K` ABBA suites (`docs/benchmarks/mg_1726_3bpw_16gb_resident_20260101.md`); zero external code or kernels were copied.

- **Wave 6 Formal PTX Memory-Clobber Hardening (`kindlingai/tessera#5296, #5299` MIT License; LeanSonic `#1729`), Unified `tools` × `tool_choice` × `response_format` Precedence & Tekken `saw_args` Guard (`ashhart/TensorFold#12837` Apache-2.0 License, `jesdga95/basalt#5708` MIT License; LeanSonic `#1730`), and Starvation-Bounded Multi-Slot Admission, RFC 8259 UTF-16 Surrogate-Pair Validation & `O(1)` 5-Shingle `ReasoningNgramWatch` (`jesdga95/basalt#5774, #5749` MIT License, `Niko1221/Strata#12932` MIT License; LeanSonic `#1739`):**
  Clean-room self-audit and Lean 4 SSOT formalization (`spec/LeanSonic/Proofs/PtxKernelSafety.lean`, `spec/LeanSonic/Proofs/Wave6HardeningAndSsot36_1728_1739.lean`) enforcing: (1) mandatory `volatile` + `"memory"` clobber across all `79` shared/cluster/async/barrier inline PTX sites in `kernels/` via Gate 2 `tools/audit_ptx_lean.py`; (2) 5-phase `ResponseFormatToolArbiter1730` preventing JSON `response_format` from shadowing forced or `auto` tool calls plus `saw_args == true` `[ARGS]` verification in `TekkenChannelDecoder`; and (3) `<= 3`-round anti-starvation multi-slot admission across `serve_{dory2,nemochonk,qwen38}`, unified `json_string::quoted` UTF-16 surrogate-pair decoding in `config::parse_json`, and zero-allocation 5-token shingle `ReasoningNgramWatch1739` in `ServingTurnPipeline`; zero external code was copied.

- **Multi-Slot Packed Suffix-Skip Neural Drafting (`jesdga95/basalt#5771` MIT License; `ashhart/TensorFold#12961` Apache-2.0 License), `C = 2` Shared 32-Row NVFP4 DFlash-2 Tree Verification Pass (`ashhart/TensorFold#12910` Apache-2.0 License; LeanSonic `#1740`), & `FITQ 2.0` `MT32` (`17 <= M <= 32`) `32 KiB`-Carveout `IMMA.16832` Tile Specialization (`jesdga95/basalt#4610` MIT, `vllm-project/vllm#66675` Apache-2.0, `Niko1221/Strata#9326` MIT, `sgl-project/sglang#63796` Apache-2.0, *QTIP* `arXiv:2406.11235`, *QQQ* `arXiv:2406.09904`; LeanSonic `#1741`):**
  Clean-room Lean 4 formal verification (`spec/LeanSonic/Proofs/MultiSlotSuffixSkipAndTree1740.lean`, `spec/LeanSonic/Proofs/Fitq2Resident1726.lean`) and Blackwell `sm_120a`/`sm_121a` implementation of: (1) per-slot neural-draft skipping (`MIN_MATCH = 16`, full `slot_draft_share` within `min(rem_ctx, rem_out)`, `!script_guard_active`, and non-mutating `CompiledGrammar::preview_accepts_unforced_draft_1740`) across `SpecCopyController`, `Muse-Glimmer-1.5`, `Qwen4-35B-A3B` (`1 <= u_miss < C`), and `Inkling-2-Mini` (`serve_batch.rs`) while retaining all `C` slots in the packed target verify pass (`0` solo collapse) and excluding zero-draft / copied / forced windows from neural acceptance EMA calibration; (2) `C = 2` shared `2 × 16 = 32`-row `Muse-Glimmer-1.5` NVFP4 DFlash-2 tree builder (`mg_df2_select` with 1-step `alt0 -> alt0_child` bilinear continuation and zero-pass linear fallback), 16-bit ancestor-masked `mg_gqa16_splitkv_part_tc` + depth-indexed RoPE `mg_qk_norm_rope_kv_write_batched`, and strictly ascending non-clobber KV/tap compaction; and (3) `17 <= M <= 32` `FITQ 2.0` `MT32` single & grouped `IMMA.16832` specialization (`13,312 B` CTA SMEM -> `32 KiB` carveout / `96 KiB` L1 at `2 CTAs/SM`, halving `m16n8k32` issues while decoding trellis streams once, `+5.18%` on `RTX 5070 Ti 16 GB` and `+10.14%` on `RTX 5060 Ti 16 GB` `C = 2` 3-domain `ABBA × 6` at `100% 0-ULP` and `+0 MiB` VRAM); zero external code was copied.

- **Speculative Multi-Row Tape-and-Fold Recurrent Rollback, MMA Accumulation Microarchitecture Parameterization, `E2M1 × E4M3` Register Shift-and-Add (`FPMA`), & Comment/String-Aware PTX Entry Splitting (Chi Liu, Xin Chen, Yuchuan Weng, Srinivasan Manoharan, *GGUFlash*, `arXiv:2612.48743`, CC BY 4.0; Jongyeop Kim, Chaeyeon Kim, Jeongwoo Park, *Not All Dot Products Are Equal*, `arXiv:2612.26952`, `IDSLab-SKKU/NADPE`, Apache-2.0 License; Jiaxiang Zou, Yonghao Chen, Rui Meng, Ruilong Wu, Xinyu Chen, *TensorBridge*, `arXiv:2612.39491`, CC BY 4.0 / `CLab-HKUST-GZ/atc26-tensorbridge`, Apache-2.0 License; Yanzhao Wang & Fei Xie, *Enhancing Translation Validation of Compiler Transformations with Large Language Models*, `arXiv:2401.16797`, CC BY 4.0; LeanSonic `#1749`, `#1750`):**
  Clean-room Lean 4 formal contracts (`spec/LeanSonic/Proofs/SpeculativeRollbackEquiv.lean`, `CrossSkuPortability.lean`, `Fp4FormatEquiv.lean`), Gate 3 differential tests (`crates/leansonic-core/tests/spec_rollback_and_fpma_1749.rs`), and comment/string-masked PTX `.entry` splitting in `tools/audit_ptx_lean.py`; zero external code was copied.

- **Parameter-Payload-Aware XML/ATEM Tool-Closer Scanning, Draft 2020-12 JSON Schema `$ref` Sibling Conjunction, THP-Exempt `MADV_NOHUGEPAGE` Host Park Slabs, & Piece-Aligned Parallel Cold BPE Encoding (`kindlingai/tessera#5377, #5422` MIT License; `ashhart/TensorFold#13109` Apache-2.0 License; `Niko1221/Strata#13067` MIT License; LeanSonic `#1756`, `#1757`):**
  Clean-room Lean 4 formal verification & `LowRustIR` guards (`spec/LeanSonic/Proofs/Wave8AuditHardeningPerf1755_1757.lean`) implementing: (1) open-parameter-masked XML/ATEM call-closer scanning (`find_xml_closer_outside_params_1756`, `find_tag_closer_outside_params_ci_1756`, and `AtemLiveToolStreamer::is_in_param_value_1756`) across Qwen4, Dory2, and Muse-Glimmer while preserving `#1467` unclosed-parameter recovery; (2) Draft 2020-12 `$ref` sibling-keyword conjunction (`conjoin_json_schemas_1756`) in `grammar.rs`; (3) page-aligned private anonymous `mmap` + pre-touch Linux `madvise(MADV_NOHUGEPAGE = 15)` `NoHugepageHostBuf` backing slabs (`host_ram.rs`, `sticky_slot.rs`, `prefix_park.rs`) disjoint from `MADV_HUGEPAGE` Engram slabs; and (4) `bpe_piece_homomorphism_1757`-verified piece-boundary-aligned `std::thread::scope` parallel cold BPE encoding in `qwen_bpe.rs`; zero external code was copied.

- **`Agnes-3.1-Flash-NVFP4` (`48L` `agnes_moe` / `qwen4_exp`, `compressed-tensors` `W4A16` `NVFP4`, Host-RAM `FP8-E4M3` Layer-1 PLE/Engram, & Bundled Native `mtp.layers.0` Drafter — `Agnes-AI/Agnes-3.1-Flash` Apache-2.0 License; `IteraCompute/Agnes-3.1-Flash-NVFP4` Apache-2.0 License; `vllm-project/compressed-tensors` Apache-2.0 License):**
  Clean-room Lean 4 SSOT formalization (`spec/LeanSonic/Proofs/Agnes31FlashSupport.lean`), zero-ABI-break `40L`/`48L` CUDA kernel & Rust engine generalization (`kernels/include/qwen4/`, `kernels/blocks/{ffn,mixer}/`, `crates/leansonic-core/src/blocks/{dense_quant_block.rs,gdn_qsa_moe/}`), zero-copy 3D fused `compressed-tensors` `NVFP4` (`weight_packed` + `weight_scale` + reciprocal `weight_global_scale`) loader, Host-RAM `19.07 GiB` `FP8-E4M3` Layer-1 PLE/Engram streaming, and bundled native `1`-layer `NVFP4` `mtp.layers.0` speculative drafter support across `RTX PRO 4500 32 GB` and `RTX PRO 5000 72 GB`; zero external code was copied.

- **Wave 9A Serving Safety Hardening: Zero-Overhead Token-`0` All-NaN / Constant Logits Fail-Closed Guard, CommonMark Multi-Backtick & `.NET` Generic Arity Tracking, Missing `</tool_call>` Boundary Recovery, & Muse-Glimmer `tool_choice: "none"` Markup Suppression (`jesdga95/basalt` PRs `#5931`, `#5949`, `#5999` MIT License; `Niko1221/Strata` PR `#13303` MIT License; LeanSonic `#1765`):**
  Clean-room self-audit and Lean 4 formalization (`spec/LeanSonic/Proofs/Wave9aAuditHardening1765_1769_1771.lean`) adding `validate_selected_token_logits_1765`, CommonMark exact run-length + `.NET` arity backtick tracking in `ThinkTagStreamParser` & `MarkdownFenceTracker`, missing-`</tool_call>` recovery before sibling `<tool_call>` or clean EOF in `find_xml_tool_call_end_1765` (Qwen4 & Dory2), and `tool_choice: "none"` ATEM opener masking + `MgChannelDecoder` declared-tool suppression; zero external code was copied.
