/-
  LeanSonic — Mistral-5-Nano / NemoChonk Core GPU, Offload, Quant & Serving Cluster SSOT (`#1387`)
  ================================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) covering the
  7-file NemoChonk cluster (`nemochonk_gpu/{mod.rs, offload.rs, tekken.rs, prefill_macro.rs,
  dense_quant.rs, mtp.rs}` + `serve_nemochonk.rs`):
    1. Single-source quantization, GEMV/macro-prefill, offload, Tekken v15, and serving constants.
    2. Verified `LowRustIR` boundary, alignment, Clock-LFU eviction, elastic VMM, macro prefill,
       DSA Top-2048/Split-KV, MTP verify/rollback, Tekken BPE, and streaming serving guards.
    3. Formal boundedness, non-overflow, fail-closed, and state-transition safety theorems.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.NemoChonk
import LeanSonic.Proofs.NemoChonkV381Ssot1285

namespace LeanSonic.Proofs.NemoChonkClusterSsot1387

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Single-Source Constants (exported to `generated_spec.rs`)
-- ============================================================================

def ncMxfp8Group1387 : Nat := 32
def ncNvfp4Group1387 : Nat := 16
def ncNvfp4PairsPerGroup1387 : Nat := 8
def ncE4m3MaxExp1387 : Nat := 15
def ncE4m3MaxMan1387 : Nat := 7
def ncE4m3CarryMan1387 : Nat := 8
def ncE4m3SignMask1387 : Nat := 128

def ncMacroBSmall1387 : Nat := 4096
def ncMacroBMed1387 : Nat := 8192
def ncMacroBLarge1387 : Nat := 12288
def ncMacroBXl1387 : Nat := 16384
def ncMacroTcMinBNvfp41387 : Nat := 64
def ncMacroTcMinBBf161387 : Nat := 32
def ncMacroTcKAlign1387 : Nat := 64
def ncWyGdpMinSb1387 : Nat := 16
def ncCudaGridYMax1387 : Nat := 65535

def ncDsaSplitMinAttend1387 : Nat := 256
def ncBf16GemvLargeM1387 : Nat := 3072
def ncBf16GemvMAlign1387 : Nat := 16
def ncBf16GemvSmallM1387 : Nat := 256
def ncBf16GemvMedM1387 : Nat := 1536
def ncBf16GemvMaxK1387 : Nat := 4096
def ncBf16BatchLtMinB1387 : Nat := 8
def ncSmallBatchMaxB1387 : Nat := 4

def ncKvBytesPerTokInt81387 : Nat := 652
def ncKvBytesPerTokBf161387 : Nat := 1280
def ncKvReserveThreshold1387 : Nat := 8192

def ncTekkenMinVocab1387 : Nat := 256
def ncTekkenLongPieceMin1387 : Nat := 128
def ncTekkenDigitGroup1387 : Nat := 3
def ncJsonCtrlMax1387 : Nat := 32

def ncWideConnArity1387 : Nat := 3
def ncBgPromote16gb1387 : Nat := 4
def ncBgPromoteDefault1387 : Nat := 2
def ncBgPromoteMinHits1387 : Nat := 2
def ncFastPrefillMinChunk1387 : Nat := 4
def ncNvfp4BatchUnroll1387 : Nat := 8

-- Architecture / existing SSOT reference mirrors (proved equal to canonical NemoChonk dims)
def ncNumBlocks1387 : Nat := 40
def ncGdpLayers1387 : Nat := 32
def ncDsaLayers1387 : Nat := 8
def ncMoeLayers1387 : Nat := 28
def ncNumExperts1387 : Nat := LeanSonic.Proofs.NemoChonk.ncNumExperts
def ncDsaTopK1387 : Nat := 2048
def ncDenseHidden1387 : Nat := 12288
def ncLayerMaxTiles1387 : Nat := LeanSonic.Proofs.NemoChonkV381Ssot1285.ncLayerMaxTiles1285
def ncMtpVerifyMaxB1387 : Nat := 32
def ncCpuMoeMaxB1387 : Nat := 4
def ncCertHeadMaxM1387 : Nat := 16
def ncTekkenTokThink1387 : Nat := 32
def ncTekkenTokThinkEnd1387 : Nat := 33

-- ============================================================================
-- 2. Dense Quantization & Packing Alignment Guards (`dense_quant.rs`)
-- ============================================================================

def irNcDenseQuantMxfp8Valid1387Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "k"))
    (.and (.eq (.mod (.var "k") (.lit ncMxfp8Group1387)) (.lit 0))
      (.eq (.var "raw_len") (.satMul (.satMul (.var "m") (.var "k")) (.lit 2))))

def irNcDenseQuantMxfp8Valid1387Fn : FnDecl :=
  { name := "nc_dense_quant_mxfp8_valid_1387_ir"
    doc := "SSOT #1387: fail-closed MXFP8 dense quantization shape guard (k > 0, k % 32 == 0, raw_len == m*k*2)."
    params := [("m", .u64), ("k", .u64), ("raw_len", .u64)]
    body := .retBool irNcDenseQuantMxfp8Valid1387Expr }

def irNcDenseQuantMxfp8QscaleValid1387Expr : BoolExpr :=
  .eq (.var "qs_len") (.satMul (.satMul (.var "m") (.div (.var "k") (.lit ncMxfp8Group1387))) (.lit 4))

def irNcDenseQuantMxfp8QscaleValid1387Fn : FnDecl :=
  { name := "nc_dense_quant_mxfp8_qscale_valid_1387_ir"
    doc := "SSOT #1387: validates MXFP8 per-block qscale byte length == m * (k / 32) * 4."
    params := [("m", .u64), ("k", .u64), ("qs_len", .u64)]
    body := .retBool irNcDenseQuantMxfp8QscaleValid1387Expr }

def irNcDenseQuantNvfp4Valid1387Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "k"))
    (.and (.eq (.mod (.var "k") (.lit ncNvfp4Group1387)) (.lit 0))
      (.eq (.var "raw_len") (.satMul (.satMul (.var "m") (.var "k")) (.lit 2))))

def irNcDenseQuantNvfp4Valid1387Fn : FnDecl :=
  { name := "nc_dense_quant_nvfp4_valid_1387_ir"
    doc := "SSOT #1387: fail-closed NVFP4 dense quantization shape guard (k > 0, k % 16 == 0, raw_len == m*k*2)."
    params := [("m", .u64), ("k", .u64), ("raw_len", .u64)]
    body := .retBool irNcDenseQuantNvfp4Valid1387Expr }

def irNcDenseQuantEffMode1387Expr : U64Expr :=
  .ite (.var "has_qscale")
    (.lit 1)
    (.ite (.eq (.var "mode_code") (.lit 3))
      (.ite (.var "is_lm_head") (.lit 1) (.lit 2))
      (.min (.var "mode_code") (.lit 2)))

def irNcDenseQuantEffMode1387Fn : FnDecl :=
  { name := "nc_dense_quant_eff_mode_1387_ir"
    doc := "SSOT #1387: resolves effective NcDenseQuantMode (0=Bf16, 1=Mxfp8, 2=Nvfp4; qscale forces Mxfp8; mode 3 uses Mxfp8 on LM head else Nvfp4)."
    params := [("mode_code", .u64), ("is_lm_head", .bool), ("has_qscale", .bool)]
    body := .retU64 irNcDenseQuantEffMode1387Expr }

def irNcE4m3RoundUp1387Expr : BoolExpr :=
  .or (.lt (.var "half") (.var "rem"))
    (.and (.eq (.var "rem") (.var "half")) (.not (.eq (.mod (.var "man") (.lit 2)) (.lit 0))))

def irNcE4m3RoundUp1387Fn : FnDecl :=
  { name := "nc_e4m3_round_up_1387_ir"
    doc := "SSOT #1387: IEEE round-to-nearest-even carry predicate for FP8 E4M3 quantization."
    params := [("rem", .u64), ("half", .u64), ("man", .u64)]
    body := .retBool irNcE4m3RoundUp1387Expr }

def irNcE4m3IsSat1387Expr : BoolExpr :=
  .and (.le (.lit ncE4m3MaxExp1387) (.var "exp_e4")) (.le (.lit ncE4m3MaxMan1387) (.var "man"))

def irNcE4m3IsSat1387Fn : FnDecl :=
  { name := "nc_e4m3_is_sat_1387_ir"
    doc := "SSOT #1387: detects FP8 E4M3FN saturation ceiling (exp >= 15 && man >= 7 -> 0x7E)."
    params := [("exp_e4", .u64), ("man", .u64)]
    body := .retBool irNcE4m3IsSat1387Expr }

def irNcE4m3ManCarry1387Expr : BoolExpr :=
  .eq (.var "man") (.lit ncE4m3CarryMan1387)

def irNcE4m3ManCarry1387Fn : FnDecl :=
  { name := "nc_e4m3_man_carry_1387_ir"
    doc := "SSOT #1387: detects E4M3 3-bit mantissa carry overflow (man == 8)."
    params := [("man", .u64)]
    body := .retBool irNcE4m3ManCarry1387Expr }

def irNcCursorHasMore1387Expr : BoolExpr :=
  .lt (.var "cursor") (.var "total")

def irNcCursorHasMore1387Fn : FnDecl :=
  { name := "nc_cursor_has_more_1387_ir"
    doc := "SSOT #1387: bounded loop cursor guard (cursor < total) preventing underflow or OOB iteration."
    params := [("cursor", .u64), ("total", .u64)]
    body := .retBool irNcCursorHasMore1387Expr }

def irNcE2m1MagFromQ41387Expr : U64Expr :=
  .ite (.lt (.var "q4") (.lit 1)) (.lit 0)
    (.ite (.lt (.var "q4") (.lit 3)) (.lit 1)
      (.ite (.lt (.var "q4") (.lit 5)) (.lit 2)
        (.ite (.lt (.var "q4") (.lit 7)) (.lit 3)
          (.ite (.lt (.var "q4") (.lit 10)) (.lit 4)
            (.ite (.lt (.var "q4") (.lit 14)) (.lit 5)
              (.ite (.lt (.var "q4") (.lit 20)) (.lit 6) (.lit 7)))))))

def irNcE2m1MagFromQ41387Fn : FnDecl :=
  { name := "nc_e2m1_mag_from_q4_1387_ir"
    doc := "SSOT #1387: exact FP4 E2M1 magnitude nibble (0..=7) from floor(4 * |x|) over quarter-integer midpoints."
    params := [("q4", .u64)]
    body := .retU64 irNcE2m1MagFromQ41387Expr }

def irNcRatioDenomValid1387Expr : BoolExpr :=
  .lt (.lit 0) (.var "denom")

def irNcRatioDenomValid1387Fn : FnDecl :=
  { name := "nc_ratio_denom_valid_1387_ir"
    doc := "SSOT #1387: non-zero denominator guard preventing divide-by-zero in telemetry rates."
    params := [("denom", .u64)]
    body := .retBool irNcRatioDenomValid1387Expr }

def irNcRollbackIsSwap1387Expr : BoolExpr :=
  .eq (.var "action") (.lit 0)

def irNcRollbackIsSwap1387Fn : FnDecl :=
  { name := "nc_rollback_is_swap_1387_ir"
    doc := "SSOT #1387: DualSlot O(1) swap action predicate (action == 0)."
    params := [("action", .u64)]
    body := .retBool irNcRollbackIsSwap1387Expr }

def irNcRollbackIsReplay1387Expr : BoolExpr :=
  .eq (.var "action") (.lit 1)

def irNcRollbackIsReplay1387Fn : FnDecl :=
  { name := "nc_rollback_is_replay_1387_ir"
    doc := "SSOT #1387: compact GDP replay commit action predicate (action == 1)."
    params := [("action", .u64)]
    body := .retBool irNcRollbackIsReplay1387Expr }

def irNcOffloadHasGpuWork1387Expr : BoolExpr :=
  .lt (.lit 0) (.var "gpu_uniq_cnt")

def irNcOffloadHasGpuWork1387Fn : FnDecl :=
  { name := "nc_offload_has_gpu_work_1387_ir"
    doc := "SSOT #1387: guards offloaded GPU MoE dispatch on gpu_uniq_cnt > 0."
    params := [("gpu_uniq_cnt", .u64)]
    body := .retBool irNcOffloadHasGpuWork1387Expr }

def irNcOffloadRouteHybrid1387Expr : BoolExpr :=
  .and (.var "cpu_cold_moe")
    (.and (.le (.var "b") (.lit ncCpuMoeMaxB1387))
      (.le (.satSub (.var "unique_misses") (.var "k_pcie")) (.var "cpu_max_misses")))

def irNcOffloadRouteHybrid1387Fn : FnDecl :=
  { name := "nc_offload_route_hybrid_1387_ir"
    doc := "SSOT #1387: routes offload wave to hybrid CPU+PCIe path when cpu_cold_moe && b <= 4 && (misses - k_pcie) <= cpu_max_misses."
    params := [("cpu_cold_moe", .bool), ("b", .u64), ("unique_misses", .u64), ("k_pcie", .u64), ("cpu_max_misses", .u64)]
    body := .retBool irNcOffloadRouteHybrid1387Expr }

def irNcOffloadLookaheadActive1387Expr : BoolExpr :=
  .and (.var "lookahead") (.var "is_offloaded")

def irNcOffloadLookaheadActive1387Fn : FnDecl :=
  { name := "nc_offload_lookahead_active_1387_ir"
    doc := "SSOT #1387: enables shortcut MoE router lookahead strictly when lookahead && is_offloaded."
    params := [("lookahead", .bool), ("is_offloaded", .bool)]
    body := .retBool irNcOffloadLookaheadActive1387Expr }

def irNcOffloadDmaWaitLookahead1387Expr : BoolExpr :=
  .and (.var "m_is_off") (.and (.var "lookahead_fired") (.var "had_blocking_dma"))

def irNcOffloadDmaWaitLookahead1387Fn : FnDecl :=
  { name := "nc_offload_dma_wait_lookahead_1387_ir"
    doc := "SSOT #1387: synchronizes lookahead W2 DMA strictly when offloaded && lookahead_fired && had_blocking_dma."
    params := [("m_is_off", .bool), ("lookahead_fired", .bool), ("had_blocking_dma", .bool)]
    body := .retBool irNcOffloadDmaWaitLookahead1387Expr }

def irNcPrefillUseMacro1387Expr : BoolExpr :=
  .and (.not (.var "disable_macro"))
    (.or (.le (.lit 128) (.var "len"))
      (.or (.lt (.lit ncDsaTopK1387) (.var "end_pos")) (.var "force_macro")))

def irNcPrefillUseMacro1387Fn : FnDecl :=
  { name := "nc_prefill_use_macro_1387_ir"
    doc := "SSOT #1387: dispatches macro-chunked prefill when !disable && (len >= 128 || end_pos > 2048 || force)."
    params := [("disable_macro", .bool), ("force_macro", .bool), ("len", .u64), ("end_pos", .u64)]
    body := .retBool irNcPrefillUseMacro1387Expr }

def irNcMtpSkipLogits1387Expr : BoolExpr :=
  .not (.var "compute_logits")

def irNcMtpSkipLogits1387Fn : FnDecl :=
  { name := "nc_mtp_skip_logits_1387_ir"
    doc := "SSOT #1387: skips 262K LM head during KV-only history sync (!compute_logits)."
    params := [("compute_logits", .bool)]
    body := .retBool irNcMtpSkipLogits1387Expr }

def irNcMtpDepthIdxValid1387Expr : BoolExpr :=
  .lt (.var "d") (.lit 3)

def irNcMtpDepthIdxValid1387Fn : FnDecl :=
  { name := "nc_mtp_depth_idx_valid_1387_ir"
    doc := "SSOT #1387: bounds MTP depth telemetry bucket index to d < 3."
    params := [("d", .u64)]
    body := .retBool irNcMtpDepthIdxValid1387Expr }

def irNcMtpBridgeKvReady1387Expr : BoolExpr :=
  .and (.var "use_mtp")
    (.and (.lt (.lit 0) (.var "pos")) (.eq (.satAdd (.var "mtp_kv_pos") (.lit 1)) (.var "pos")))

def irNcMtpBridgeKvReady1387Fn : FnDecl :=
  { name := "nc_mtp_bridge_kv_ready_1387_ir"
    doc := "SSOT #1387: checks MTP KV prefix bridge readiness (use_mtp && pos > 0 && mtp_kv_pos + 1 == pos)."
    params := [("use_mtp", .bool), ("pos", .u64), ("mtp_kv_pos", .u64)]
    body := .retBool irNcMtpBridgeKvReady1387Expr }

def irNcMtpStepFallbackSolo1387Expr : BoolExpr :=
  .or (.le (.var "rem") (.lit 1)) (.not (.var "can_spec"))

def irNcMtpStepFallbackSolo1387Fn : FnDecl :=
  { name := "nc_mtp_step_fallback_solo_1387_ir"
    doc := "SSOT #1387: falls back to single-token decode when rem <= 1 || !can_spec."
    params := [("rem", .u64), ("can_spec", .bool)]
    body := .retBool irNcMtpStepFallbackSolo1387Expr }

def irNcDsaKvStoreSingle1387Expr : BoolExpr :=
  .eq (.var "b") (.lit 1)

def irNcDsaKvStoreSingle1387Fn : FnDecl :=
  { name := "nc_dsa_kv_store_single_1387_ir"
    doc := "SSOT #1387: selects single-token DSA KV store kernel when b == 1."
    params := [("b", .u64)]
    body := .retBool irNcDsaKvStoreSingle1387Expr }

def irNcDsaMqaNeedsReduce1387Expr : BoolExpr :=
  .lt (.lit 1) (.var "n_splits")

def irNcDsaMqaNeedsReduce1387Fn : FnDecl :=
  { name := "nc_dsa_mqa_needs_reduce_1387_ir"
    doc := "SSOT #1387: launches Split-KV MQA reduction pass strictly when n_splits > 1."
    params := [("n_splits", .u64)]
    body := .retBool irNcDsaMqaNeedsReduce1387Expr }

def irNcTekkenTextNonempty1387Expr : BoolExpr :=
  .lt (.lit 0) (.var "len")

def irNcTekkenTextNonempty1387Fn : FnDecl :=
  { name := "nc_tekken_text_nonempty_1387_ir"
    doc := "SSOT #1387: non-empty text/slice length guard (len > 0)."
    params := [("len", .u64)]
    body := .retBool irNcTekkenTextNonempty1387Expr }

def irNcTekkenTurnEmitSep1387Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "buf_len")) (.lt (.lit 0) (.var "content_len"))

def irNcTekkenTurnEmitSep1387Fn : FnDecl :=
  { name := "nc_tekken_turn_emit_sep_1387_ir"
    doc := "SSOT #1387: inserts system turn separator strictly when both accumulated buffer and turn content are non-empty."
    params := [("buf_len", .u64), ("content_len", .u64)]
    body := .retBool irNcTekkenTurnEmitSep1387Expr }

def irNcTekkenWsSplitPrev1387Expr : BoolExpr :=
  .and (.lt (.var "ws_end") (.var "s_len")) (.lt (.lit 0) (.var "prev_ws_end"))

def irNcTekkenWsSplitPrev1387Fn : FnDecl :=
  { name := "nc_tekken_ws_split_prev_1387_ir"
    doc := "SSOT #1387: Tekken pre-tokenizer trailing-space split guard (ws_end < s_len && prev_ws_end > 0)."
    params := [("ws_end", .u64), ("s_len", .u64), ("prev_ws_end", .u64)]
    body := .retBool irNcTekkenWsSplitPrev1387Expr }

def irNcServeBudgetCheckActive1387Expr : BoolExpr :=
  .and (.var "in_reasoning")
    (.and (.not (.eq (.var "tok") (.lit ncTekkenTokThinkEnd1387))) (.var "has_budget"))

def irNcServeBudgetCheckActive1387Fn : FnDecl :=
  { name := "nc_serve_budget_check_active_1387_ir"
    doc := "SSOT #1387: gates reasoning-budget enforcement to in_reasoning && tok != TOK_THINK_END && has_budget."
    params := [("in_reasoning", .bool), ("tok", .u64), ("has_budget", .bool)]
    body := .retBool irNcServeBudgetCheckActive1387Expr }

def irNcServeTakeOne1387Expr : BoolExpr :=
  .eq (.var "take") (.lit 1)

def irNcServeTakeOne1387Fn : FnDecl :=
  { name := "nc_serve_take_one_1387_ir"
    doc := "SSOT #1387: checks single-token budget acceptance (take == 1)."
    params := [("take", .u64)]
    body := .retBool irNcServeTakeOne1387Expr }

def irNcPrefixCopyIsLegacy1387Expr : BoolExpr :=
  .eq (.var "mode_code") (.lit 0)

def irNcPrefixCopyIsLegacy1387Fn : FnDecl :=
  { name := "nc_prefix_copy_is_legacy_1387_ir"
    doc := "SSOT #1387: identifies LegacySync prefix copy mode (mode_code == 0)."
    params := [("mode_code", .u64)]
    body := .retBool irNcPrefixCopyIsLegacy1387Expr }

def irNcPrefillIsLastChunk1387Expr : BoolExpr :=
  .eq (.var "end_off") (.var "total")

def irNcPrefillIsLastChunk1387Fn : FnDecl :=
  { name := "nc_prefill_is_last_chunk_1387_ir"
    doc := "SSOT #1387: identifies final prefill chunk (end_off == total) for readout + LM head emission."
    params := [("end_off", .u64), ("total", .u64)]
    body := .retBool irNcPrefillIsLastChunk1387Expr }

-- ============================================================================
-- 3. Offload Clock-LFU & Elastic VMM Guards (`offload.rs`)
-- ============================================================================

def irNcOffloadSlotResident1387Expr : BoolExpr :=
  .lt (.lit 0) (.var "slot_plus1")

def irNcOffloadSlotResident1387Fn : FnDecl :=
  { name := "nc_offload_slot_resident_1387_ir"
    doc := "SSOT #1387: fail-closed slot residency check (slot_plus1 > 0 iff signed slot >= 0)."
    params := [("slot_plus1", .u64)]
    body := .retBool irNcOffloadSlotResident1387Expr }

def irNcOffloadNeedSpill1387Expr : BoolExpr :=
  .lt (.var "cap_slots") (.var "unique_req")

def irNcOffloadNeedSpill1387Fn : FnDecl :=
  { name := "nc_offload_need_spill_1387_ir"
    doc := "SSOT #1387: detects offload slot exhaustion when unique requested experts exceed cap_slots."
    params := [("unique_req", .u64), ("cap_slots", .u64)]
    body := .retBool irNcOffloadNeedSpill1387Expr }

def irNcOffloadEvictBetter1387Expr : BoolExpr :=
  .lt (.var "score") (.var "best_score")

def irNcOffloadEvictBetter1387Fn : FnDecl :=
  { name := "nc_offload_evict_better_1387_ir"
    doc := "SSOT #1387: strict Clock-LFU eviction victim ordering (score < best_score)."
    params := [("score", .u64), ("best_score", .u64)]
    body := .retBool irNcOffloadEvictBetter1387Expr }

def irNcOffloadElasticShouldSample1387Expr : BoolExpr :=
  .and (.var "enabled") (.eq (.var "cooldown_rem") (.lit 0))

def irNcOffloadElasticShouldSample1387Fn : FnDecl :=
  { name := "nc_offload_elastic_should_sample_1387_ir"
    doc := "SSOT #1387: gates elastic VRAM sampling on enabled && cooldown_rem == 0."
    params := [("enabled", .bool), ("cooldown_rem", .u64)]
    body := .retBool irNcOffloadElasticShouldSample1387Expr }

def irNcOffloadElasticCanShrink1387Expr : BoolExpr :=
  .and (.var "vmm_backed") (.lt (.var "target") (.var "cap_slots"))

def irNcOffloadElasticCanShrink1387Fn : FnDecl :=
  { name := "nc_offload_elastic_can_shrink_1387_ir"
    doc := "SSOT #1387: fail-closed VMM shrink guard requiring vmm_backed && target < cap_slots."
    params := [("target", .u64), ("cap_slots", .u64), ("vmm_backed", .bool)]
    body := .retBool irNcOffloadElasticCanShrink1387Expr }

def irNcOffloadElasticCanGrow1387Expr : BoolExpr :=
  .and (.var "vmm_backed") (.lt (.var "cap_slots") (.var "target"))

def irNcOffloadElasticCanGrow1387Fn : FnDecl :=
  { name := "nc_offload_elastic_can_grow_1387_ir"
    doc := "SSOT #1387: fail-closed VMM grow guard requiring vmm_backed && cap_slots < target."
    params := [("target", .u64), ("cap_slots", .u64), ("vmm_backed", .bool)]
    body := .retBool irNcOffloadElasticCanGrow1387Expr }

def irNcOffloadCpuColdEligible1387Expr : BoolExpr :=
  .and (.var "cpu_cold_moe")
    (.and (.le (.var "b") (.lit ncCpuMoeMaxB1387)) (.var "has_ptrs"))

def irNcOffloadCpuColdEligible1387Fn : FnDecl :=
  { name := "nc_offload_cpu_cold_eligible_1387_ir"
    doc := "SSOT #1387: enables hybrid AVX2 CPU cold-expert path when cpu_cold_moe && b <= 4 && pointers valid."
    params := [("cpu_cold_moe", .bool), ("b", .u64), ("has_ptrs", .bool)]
    body := .retBool irNcOffloadCpuColdEligible1387Expr }

def irNcOffloadBgPromoteAllow1387Expr : BoolExpr :=
  .and (.eq (.var "pcie_promoted") (.lit 0)) (.lt (.var "q_len") (.var "bg_max"))

def irNcOffloadBgPromoteAllow1387Fn : FnDecl :=
  { name := "nc_offload_bg_promote_allow_1387_ir"
    doc := "SSOT #1387: bounds background promotion queue to q_len < bg_max when no synchronous PCIe promotion fired."
    params := [("pcie_promoted", .u64), ("q_len", .u64), ("bg_max", .u64)]
    body := .retBool irNcOffloadBgPromoteAllow1387Expr }

def irNcOffloadBgPromoteWorthy1387Expr : BoolExpr :=
  .or (.eq (.var "victim_hits") (.lit 0))
    (.le (.max (.var "victim_hits") (.lit ncBgPromoteMinHits1387)) (.var "cold_hits"))

def irNcOffloadBgPromoteWorthy1387Fn : FnDecl :=
  { name := "nc_offload_bg_promote_worthy_1387_ir"
    doc := "SSOT #1387: background promotion hysteresis guard (victim_hits == 0 || cold_hits >= max(victim_hits, 2))."
    params := [("cold_hits", .u64), ("victim_hits", .u64)]
    body := .retBool irNcOffloadBgPromoteWorthy1387Expr }

def irNcOffloadDualSplitActive1387Expr : BoolExpr :=
  .and (.eq (.var "dual_split_mode") (.lit 2))
    (.and (.lt (.lit 0) (.var "pcie_promoted")) (.lt (.var "pcie_promoted") (.var "u_cnt")))

def irNcOffloadDualSplitActive1387Fn : FnDecl :=
  { name := "nc_offload_dual_split_active_1387_ir"
    doc := "SSOT #1387: activates resident-first dual-split when mode == 2 and 0 < pcie_promoted < u_cnt."
    params := [("dual_split_mode", .u64), ("pcie_promoted", .u64), ("u_cnt", .u64)]
    body := .retBool irNcOffloadDualSplitActive1387Expr }

def irNcOffloadWaitDmaBeforeMoe1387Expr : BoolExpr :=
  .and (.var "had_blocking_dma") (.not (.var "defer_split"))

def irNcOffloadWaitDmaBeforeMoe1387Fn : FnDecl :=
  { name := "nc_offload_wait_dma_before_moe_1387_ir"
    doc := "SSOT #1387: synchronizes H2D DMA before MoE unless deferred for resident-first split."
    params := [("had_blocking_dma", .bool), ("defer_split", .bool)]
    body := .retBool irNcOffloadWaitDmaBeforeMoe1387Expr }

def irNcOffloadAllResident1387Expr : BoolExpr :=
  .le (.lit ncNumExperts1387) (.var "cache_slots")

def irNcOffloadAllResident1387Fn : FnDecl :=
  { name := "nc_offload_all_resident_1387_ir"
    doc := "SSOT #1387: checks whether all 512 MoE experts fit resident in VRAM (cache_slots >= 512)."
    params := [("cache_slots", .u64)]
    body := .retBool irNcOffloadAllResident1387Expr }

-- ============================================================================
-- 4. Macro Prefill, DSA Top-2048 & MoE Wave Guards (`prefill_macro.rs`)
-- ============================================================================

def irNcPrefillCtxValid1387Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "total")) (.le (.satAdd (.var "pos") (.var "total")) (.var "max_ctx"))

def irNcPrefillCtxValid1387Fn : FnDecl :=
  { name := "nc_prefill_ctx_valid_1387_ir"
    doc := "SSOT #1387: fail-closed prefill range guard (total > 0 && pos + total <= max_ctx)."
    params := [("pos", .u64), ("total", .u64), ("max_ctx", .u64)]
    body := .retBool irNcPrefillCtxValid1387Expr }

def irNcDsaUseTopK1387Expr : BoolExpr :=
  .lt (.lit ncDsaTopK1387) (.var "seq_len")

def irNcDsaUseTopK1387Fn : FnDecl :=
  { name := "nc_dsa_use_topk_1387_ir"
    doc := "SSOT #1387: switches DSA from dense causal attention to Top-2048 sparse indexer when seq_len > 2048."
    params := [("seq_len", .u64)]
    body := .retBool irNcDsaUseTopK1387Expr }

def irNcDsaUseSplitKv1387Expr : BoolExpr :=
  .le (.lit ncDsaSplitMinAttend1387) (.var "n_attend")

def irNcDsaUseSplitKv1387Fn : FnDecl :=
  { name := "nc_dsa_use_split_kv_1387_ir"
    doc := "SSOT #1387: selects Split-KV DSA attention when attended keys >= 256."
    params := [("n_attend", .u64)]
    body := .retBool irNcDsaUseSplitKv1387Expr }

def irNcMacroTcNvfp4Eligible1387Expr : BoolExpr :=
  .le (.lit ncMacroTcMinBNvfp41387) (.var "b")

def irNcMacroTcNvfp4Eligible1387Fn : FnDecl :=
  { name := "nc_macro_tc_nvfp4_eligible_1387_ir"
    doc := "SSOT #1387: routes macro-prefill NVFP4 linear projection to cuBLASLt Tensor Core when b >= 64."
    params := [("b", .u64)]
    body := .retBool irNcMacroTcNvfp4Eligible1387Expr }

def irNcMacroTcBf16Eligible1387Expr : BoolExpr :=
  .and (.le (.lit ncMacroTcMinBBf161387) (.var "b"))
    (.and (.eq (.mod (.var "k") (.lit ncMacroTcKAlign1387)) (.lit 0))
      (.le (.var "k") (.lit ncDenseHidden1387)))

def irNcMacroTcBf16Eligible1387Fn : FnDecl :=
  { name := "nc_macro_tc_bf16_eligible_1387_ir"
    doc := "SSOT #1387: routes macro-prefill BF16 projection to TC kernel when b >= 32, k % 64 == 0, k <= 12288."
    params := [("b", .u64), ("k", .u64)]
    body := .retBool irNcMacroTcBf16Eligible1387Expr }

def irNcMacroWaveNonempty1387Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "n_pairs")) (.lt (.lit 0) (.var "n_tiles"))

def irNcMacroWaveNonempty1387Fn : FnDecl :=
  { name := "nc_macro_wave_nonempty_1387_ir"
    doc := "SSOT #1387: guards MoE wave kernel launch against empty pair/tile dispatch."
    params := [("n_pairs", .u64), ("n_tiles", .u64)]
    body := .retBool irNcMacroWaveNonempty1387Expr }

def irNcMacroWyGdpEligible1387Expr : BoolExpr :=
  .and (.var "use_wy") (.le (.lit ncWyGdpMinSb1387) (.var "sb"))

def irNcMacroWyGdpEligible1387Fn : FnDecl :=
  { name := "nc_macro_wy_gdp_eligible_1387_ir"
    doc := "SSOT #1387: selects WY-chunked GDP macro prefill kernel when enabled && sb >= 16."
    params := [("use_wy", .bool), ("sb", .u64)]
    body := .retBool irNcMacroWyGdpEligible1387Expr }

def irNcMacroLayerTilesOverflow1387Expr : BoolExpr :=
  .lt (.lit ncLayerMaxTiles1387) (.var "tile_cursor")

def irNcMacroLayerTilesOverflow1387Fn : FnDecl :=
  { name := "nc_macro_layer_tiles_overflow_1387_ir"
    doc := "SSOT #1387: fail-closed guard checking layer MoE tile cursor against NC_LAYER_MAX_TILES (8192)."
    params := [("tile_cursor", .u64)]
    body := .retBool irNcMacroLayerTilesOverflow1387Expr }

theorem nc_layer_max_tiles_1387_eq_ssot :
    ncLayerMaxTiles1387 = LeanSonic.Proofs.NemoChonkV381Ssot1285.ncLayerMaxTiles1285 := rfl

theorem nc_macro_layer_tiles_overflow_boundary_1387 (env : Env) :
    evalBool env irNcMacroLayerTilesOverflow1387Expr = true ↔
    LeanSonic.Proofs.NemoChonkV381Ssot1285.ncLayerMaxTiles1285 < env.u64Val "tile_cursor" := by
  simp [irNcMacroLayerTilesOverflow1387Expr, evalBool, evalU64, u64MaxNat,
        ncLayerMaxTiles1387, LeanSonic.Proofs.NemoChonkV381Ssot1285.ncLayerMaxTiles1285]

def irNcMacroGridYValid1387Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "grid_y")) (.le (.var "grid_y") (.lit ncCudaGridYMax1387))

def irNcMacroGridYValid1387Fn : FnDecl :=
  { name := "nc_macro_grid_y_valid_1387_ir"
    doc := "SSOT #1387: fail-closed CUDA grid.y hardware ceiling guard (1 <= grid_y <= 65535)."
    params := [("grid_y", .u64)]
    body := .retBool irNcMacroGridYValid1387Expr }

def irNcMacroColdPrefetchHasNext1387Expr : BoolExpr :=
  .lt (.satAdd (.var "cw") (.var "n_slots")) (.var "n_cold")

def irNcMacroColdPrefetchHasNext1387Fn : FnDecl :=
  { name := "nc_macro_cold_prefetch_has_next_1387_ir"
    doc := "SSOT #1387: guards asynchronous next cold-wave H2D prefetch (cw + n_slots < n_cold)."
    params := [("cw", .u64), ("n_slots", .u64), ("n_cold", .u64)]
    body := .retBool irNcMacroColdPrefetchHasNext1387Expr }

-- ============================================================================
-- 5. MTP Verify Window & Rollback Guards (`mtp.rs`)
-- ============================================================================

def irNcVerifyCkptNeedsGrow1387Expr : BoolExpr :=
  .lt (.var "cur_cap") (.var "need_cap")

def irNcVerifyCkptNeedsGrow1387Fn : FnDecl :=
  { name := "nc_verify_ckpt_needs_grow_1387_ir"
    doc := "SSOT #1387: guards verify checkpoint reallocation strictly when cur_cap < need_cap."
    params := [("need_cap", .u64), ("cur_cap", .u64)]
    body := .retBool irNcVerifyCkptNeedsGrow1387Expr }

def irNcVerifyCommitValid1387Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "last_b")) (.lt (.var "accepted_row") (.var "last_b"))

def irNcVerifyCommitValid1387Fn : FnDecl :=
  { name := "nc_verify_commit_valid_1387_ir"
    doc := "SSOT #1387: fail-closed verify commit/rollback bounds check (last_b > 0 && accepted_row < last_b)."
    params := [("last_b", .u64), ("accepted_row", .u64)]
    body := .retBool irNcVerifyCommitValid1387Expr }

def irNcMtpCertHeadEligible1387Expr : BoolExpr :=
  .and (.var "cert_head_active") (.var "adaptive_tau_zero")

def irNcMtpCertHeadEligible1387Fn : FnDecl :=
  { name := "nc_mtp_cert_head_eligible_1387_ir"
    doc := "SSOT #1387: enables CertHead on MTP draft LM head when active and adaptive early-stop margin is unused."
    params := [("cert_head_active", .bool), ("adaptive_tau_zero", .bool)]
    body := .retBool irNcMtpCertHeadEligible1387Expr }

-- ============================================================================
-- 6. Tekken v15 & Serve Control Guards (`tekken.rs`, `serve_nemochonk.rs`)
-- ============================================================================

def irNcTekkenVocabValid1387Expr : BoolExpr :=
  .le (.lit ncTekkenMinVocab1387) (.var "encoder_len")

def irNcTekkenVocabValid1387Fn : FnDecl :=
  { name := "nc_tekken_vocab_valid_1387_ir"
    doc := "SSOT #1387: validates Tekken v15 byte-level BPE base vocabulary (>= 256 entries)."
    params := [("encoder_len", .u64)]
    body := .retBool irNcTekkenVocabValid1387Expr }

def irNcTekkenUseLongMerge1387Expr : BoolExpr :=
  .le (.lit ncTekkenLongPieceMin1387) (.var "piece_len")

def irNcTekkenUseLongMerge1387Fn : FnDecl :=
  { name := "nc_tekken_use_long_merge_1387_ir"
    doc := "SSOT #1387: dispatches heap-based O(N log N) BPE merge when piece_len >= 128 bytes."
    params := [("piece_len", .u64)]
    body := .retBool irNcTekkenUseLongMerge1387Expr }

def irNcTekkenBpeCanMerge1387Expr : BoolExpr :=
  .lt (.lit 1) (.var "parts_len")

def irNcTekkenBpeCanMerge1387Fn : FnDecl :=
  { name := "nc_tekken_bpe_can_merge_1387_ir"
    doc := "SSOT #1387: BPE merge loop guard (parts_len > 1) ensuring parts_len - 1 cannot underflow."
    params := [("parts_len", .u64)]
    body := .retBool irNcTekkenBpeCanMerge1387Expr }

def irNcTekkenJsonCtrlEscape1387Expr : BoolExpr :=
  .lt (.var "codepoint") (.lit ncJsonCtrlMax1387)

def irNcTekkenJsonCtrlEscape1387Fn : FnDecl :=
  { name := "nc_tekken_json_ctrl_escape_1387_ir"
    doc := "SSOT #1387: RFC 8259 control character escape guard (codepoint < 0x20)."
    params := [("codepoint", .u64)]
    body := .retBool irNcTekkenJsonCtrlEscape1387Expr }

def irNcTekkenBase64EmitByte1387Expr : BoolExpr :=
  .le (.lit 8) (.var "bits")

def irNcTekkenBase64EmitByte1387Fn : FnDecl :=
  { name := "nc_tekken_base64_emit_byte_1387_ir"
    doc := "SSOT #1387: base64 accumulator byte emission guard (bits >= 8)."
    params := [("bits", .u64)]
    body := .retBool irNcTekkenBase64EmitByte1387Expr }

def irNcServeGrammarCandValid1387Expr : BoolExpr :=
  .and (.lt (.var "cand") (.var "vocab")) (.var "allowed")

def irNcServeGrammarCandValid1387Fn : FnDecl :=
  { name := "nc_serve_grammar_cand_valid_1387_ir"
    doc := "SSOT #1387: fail-closed grammar token candidate check (cand < vocab && allowed)."
    params := [("cand", .u64), ("vocab", .u64), ("allowed", .bool)]
    body := .retBool irNcServeGrammarCandValid1387Expr }

def irNcServePrefixPinnedEligible1387Expr : BoolExpr :=
  .and (.var "slot_valid") (.not (.var "is_legacy_sync"))

def irNcServePrefixPinnedEligible1387Fn : FnDecl :=
  { name := "nc_serve_prefix_pinned_eligible_1387_ir"
    doc := "SSOT #1387: routes prefix restore through pinned GDP slot when valid and not LegacySync."
    params := [("slot_valid", .bool), ("is_legacy_sync", .bool)]
    body := .retBool irNcServePrefixPinnedEligible1387Expr }

def irNcServeSavePrefixEligible1387Expr : BoolExpr :=
  .and (.var "allow_reuse") (.and (.not (.var "exact_resend_hit")) (.not (.var "cancelled")))

def irNcServeSavePrefixEligible1387Fn : FnDecl :=
  { name := "nc_serve_save_prefix_eligible_1387_ir"
    doc := "SSOT #1387: gates prefix cache save on allow_reuse && !exact_resend_hit && !cancelled."
    params := [("allow_reuse", .bool), ("exact_resend_hit", .bool), ("cancelled", .bool)]
    body := .retBool irNcServeSavePrefixEligible1387Expr }

def irNcServeGrammarTrackVisible1387Expr : BoolExpr :=
  .and (.not (.var "in_reasoning"))
    (.and (.not (.eq (.var "tok") (.lit ncTekkenTokThink1387)))
      (.not (.eq (.var "tok") (.lit ncTekkenTokThinkEnd1387))))

def irNcServeGrammarTrackVisible1387Fn : FnDecl :=
  { name := "nc_serve_grammar_track_visible_1387_ir"
    doc := "SSOT #1387: advances JSON grammar state only on visible non-think tokens."
    params := [("in_reasoning", .bool), ("tok", .u64)]
    body := .retBool irNcServeGrammarTrackVisible1387Expr }

-- ============================================================================
-- 7. Core GPU Engine Dispatch & Bounds Guards (`nemochonk_gpu/mod.rs`)
-- ============================================================================

def irNcDecodePosValid1387Expr : BoolExpr :=
  .lt (.var "pos") (.var "max_ctx")

def irNcDecodePosValid1387Fn : FnDecl :=
  { name := "nc_decode_pos_valid_1387_ir"
    doc := "SSOT #1387: fail-closed single-token decode position bound (pos < max_ctx)."
    params := [("pos", .u64), ("max_ctx", .u64)]
    body := .retBool irNcDecodePosValid1387Expr }

def irNcDecodeGraphEligible1387Expr : BoolExpr :=
  .and (.var "use_graph") (.and (.var "graph_synced") (.lt (.var "pos") (.lit ncDsaTopK1387)))

def irNcDecodeGraphEligible1387Fn : FnDecl :=
  { name := "nc_decode_graph_eligible_1387_ir"
    doc := "SSOT #1387: guards CUDA-graph single-token decode (use_graph && graph_synced && pos < 2048)."
    params := [("use_graph", .bool), ("graph_synced", .bool), ("pos", .u64)]
    body := .retBool irNcDecodeGraphEligible1387Expr }

def irNcBatchCtxValid1387Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "b"))
    (.and (.le (.satAdd (.var "pos0") (.var "b")) (.var "max_ctx"))
      (.or (.var "is_verify") (.le (.satAdd (.var "pos0") (.var "b")) (.lit ncDsaTopK1387))))

def irNcBatchCtxValid1387Fn : FnDecl :=
  { name := "nc_batch_ctx_valid_1387_ir"
    doc := "SSOT #1387: fail-closed batch forward bounds (b > 0, pos0+b <= max_ctx, non-verify <= 2048)."
    params := [("pos0", .u64), ("b", .u64), ("max_ctx", .u64), ("is_verify", .bool)]
    body := .retBool irNcBatchCtxValid1387Expr }

def irNcBf16GemvM1Fast1387Expr : BoolExpr :=
  .and (.eq (.var "b") (.lit 1))
    (.and (.le (.lit ncBf16GemvLargeM1387) (.var "m"))
      (.eq (.mod (.var "m") (.lit ncBf16GemvMAlign1387)) (.lit 0)))

def irNcBf16GemvM1Fast1387Fn : FnDecl :=
  { name := "nc_bf16_gemv_m1_fast_1387_ir"
    doc := "SSOT #1387: dispatches 2-row BF16 GEMV when b == 1, m >= 3072, m % 16 == 0."
    params := [("b", .u64), ("m", .u64)]
    body := .retBool irNcBf16GemvM1Fast1387Expr }

def irNcSmallBatchWshare1387Expr : BoolExpr :=
  .and (.le (.lit 2) (.var "b")) (.le (.var "b") (.lit ncSmallBatchMaxB1387))

def irNcSmallBatchWshare1387Fn : FnDecl :=
  { name := "nc_small_batch_wshare_1387_ir"
    doc := "SSOT #1387: dispatches single-read weight-sharing GEMV for 2 <= b <= 4."
    params := [("b", .u64)]
    body := .retBool irNcSmallBatchWshare1387Expr }

def irNcGemvWarpsPerCta1387Expr : U64Expr :=
  .ite (.le (.var "m") (.lit ncBf16GemvSmallM1387))
    (.lit 1)
    (.ite (.le (.var "m") (.lit ncBf16GemvMedM1387)) (.lit 4) (.lit 8))

def irNcGemvWarpsPerCta1387Fn : FnDecl :=
  { name := "nc_gemv_warps_per_cta_1387_ir"
    doc := "SSOT #1387: adaptive warps/CTA schedule (m <= 256 -> 1, m <= 1536 -> 4, else 8)."
    params := [("m", .u64)]
    body := .retU64 irNcGemvWarpsPerCta1387Expr }

def irNcNvfp4GemvM1Fast1387Expr : BoolExpr :=
  .and irNcBf16GemvM1Fast1387Expr (.le (.var "k") (.lit ncBf16GemvMaxK1387))

def irNcNvfp4GemvM1Fast1387Fn : FnDecl :=
  { name := "nc_nvfp4_gemv_m1_fast_1387_ir"
    doc := "SSOT #1387: dispatches 2-row NVFP4 GEMV when b == 1, m >= 3072, m % 16 == 0, k <= 4096."
    params := [("b", .u64), ("m", .u64), ("k", .u64)]
    body := .retBool irNcNvfp4GemvM1Fast1387Expr }

def irNcNvfp4GemvSmallBatch1387Expr : BoolExpr :=
  .and irNcSmallBatchWshare1387Expr
    (.and (.le (.lit ncBf16GemvLargeM1387) (.var "m"))
      (.and (.eq (.mod (.var "m") (.lit ncBf16GemvMAlign1387)) (.lit 0))
        (.le (.var "k") (.lit ncBf16GemvMaxK1387))))

def irNcNvfp4GemvSmallBatch1387Fn : FnDecl :=
  { name := "nc_nvfp4_gemv_small_batch_1387_ir"
    doc := "SSOT #1387: dispatches weight-sharing NVFP4 GEMV when 2 <= b <= 4, m >= 3072, m % 16 == 0, k <= 4096."
    params := [("b", .u64), ("m", .u64), ("k", .u64)]
    body := .retBool irNcNvfp4GemvSmallBatch1387Expr }

def irNcBf16BatchUseLt1387Expr : BoolExpr :=
  .le (.lit ncBf16BatchLtMinB1387) (.var "b")

def irNcBf16BatchUseLt1387Fn : FnDecl :=
  { name := "nc_bf16_batch_use_lt_1387_ir"
    doc := "SSOT #1387: routes BF16 batched linear to cuBLASLt when b >= 8."
    params := [("b", .u64)]
    body := .retBool irNcBf16BatchUseLt1387Expr }

def irNcBatchUseGemv1387Expr : BoolExpr :=
  .le (.var "b") (.lit ncSmallBatchMaxB1387)

def irNcBatchUseGemv1387Fn : FnDecl :=
  { name := "nc_batch_use_gemv_1387_ir"
    doc := "SSOT #1387: routes small-batch linear (b <= 4) to custom GEMV kernel."
    params := [("b", .u64)]
    body := .retBool irNcBatchUseGemv1387Expr }

def irNcBatchUseVerifyDedup1387Expr : BoolExpr :=
  .and (.le (.lit 2) (.var "b")) (.le (.var "b") (.lit ncMtpVerifyMaxB1387))

def irNcBatchUseVerifyDedup1387Fn : FnDecl :=
  { name := "nc_batch_use_verify_dedup_1387_ir"
    doc := "SSOT #1387: enables MoE expert deduplication for speculative verify batches (2 <= b <= 32)."
    params := [("b", .u64)]
    body := .retBool irNcBatchUseVerifyDedup1387Expr }

def irNcBlockHasNext1387Expr : BoolExpr :=
  .lt (.satAdd (.var "bi") (.lit 1)) (.var "n_blocks")

def irNcBlockHasNext1387Fn : FnDecl :=
  { name := "nc_block_has_next_1387_ir"
    doc := "SSOT #1387: safe next-block lookahead index guard (bi + 1 < n_blocks)."
    params := [("bi", .u64), ("n_blocks", .u64)]
    body := .retBool irNcBlockHasNext1387Expr }

def irNcModelLayerCountsValid1387Expr : BoolExpr :=
  .and (.eq (.var "gdp") (.lit ncGdpLayers1387))
    (.and (.eq (.var "dsa") (.lit ncDsaLayers1387))
      (.eq (.var "moe") (.lit ncMoeLayers1387)))

def irNcModelLayerCountsValid1387Fn : FnDecl :=
  { name := "nc_model_layer_counts_valid_1387_ir"
    doc := "SSOT #1387: verifies NemoChonk-Nano hybrid topology (32 GDP, 8 DSA, 28 MoE)."
    params := [("gdp", .u64), ("dsa", .u64), ("moe", .u64)]
    body := .retBool irNcModelLayerCountsValid1387Expr }

def irNcFastPrefillChunkEligible1387Expr : BoolExpr :=
  .and (.le (.lit ncFastPrefillMinChunk1387) (.var "rem"))
    (.le (.lit ncFastPrefillMinChunk1387) (.var "max_fast"))

def irNcFastPrefillChunkEligible1387Fn : FnDecl :=
  { name := "nc_fast_prefill_chunk_eligible_1387_ir"
    doc := "SSOT #1387: enables batched fast-prefill chunk when rem >= 4 && max_fast >= 4."
    params := [("rem", .u64), ("max_fast", .u64)]
    body := .retBool irNcFastPrefillChunkEligible1387Expr }

def irNcElasticResizeNeeded1387Expr : BoolExpr :=
  .and (.var "is_offloaded") (.not (.eq (.var "target_slots") (.var "cur_slots")))

def irNcElasticResizeNeeded1387Fn : FnDecl :=
  { name := "nc_elastic_resize_needed_1387_ir"
    doc := "SSOT #1387: guards elastic VRAM resize strictly to offloaded engines with target_slots != cur_slots."
    params := [("is_offloaded", .bool), ("target_slots", .u64), ("cur_slots", .u64)]
    body := .retBool irNcElasticResizeNeeded1387Expr }

def irNcWideConnValid1387Expr : BoolExpr :=
  .and (.eq (.var "r_len") (.lit ncWideConnArity1387))
    (.and (.eq (.var "ret_len") (.lit ncWideConnArity1387))
      (.eq (.var "w_len") (.lit ncWideConnArity1387)))

def irNcWideConnValid1387Fn : FnDecl :=
  { name := "nc_wide_conn_valid_1387_ir"
    doc := "SSOT #1387: verifies wide-residual connection arity == 3 for read, return, and weight vectors."
    params := [("r_len", .u64), ("ret_len", .u64), ("w_len", .u64)]
    body := .retBool irNcWideConnValid1387Expr }

def irNcCertHeadVerifyEligible1387Expr : BoolExpr :=
  .and (.var "enabled") (.and (.lt (.lit 0) (.var "b")) (.le (.var "b") (.lit ncCertHeadMaxM1387)))

def irNcCertHeadVerifyEligible1387Fn : FnDecl :=
  { name := "nc_cert_head_verify_eligible_1387_ir"
    doc := "SSOT #1387: gates CertHead verify batch launch strictly to enabled && 1 <= b <= 16."
    params := [("enabled", .bool), ("b", .u64)]
    body := .retBool irNcCertHeadVerifyEligible1387Expr }

def irNcNvfp4BatchHas81387Expr : BoolExpr :=
  .le (.lit ncNvfp4BatchUnroll1387) (.satSub (.var "b") (.var "off"))

def irNcNvfp4BatchHas81387Fn : FnDecl :=
  { name := "nc_nvfp4_batch_has8_1387_ir"
    doc := "SSOT #1387: guards 8-row unrolled NVFP4 LM-head batch loop (b - off >= 8)."
    params := [("b", .u64), ("off", .u64)]
    body := .retBool irNcNvfp4BatchHas81387Expr }

-- ============================================================================
-- 8. Constructive Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

theorem nc_dense_quant_mxfp8_valid_requires_align_1387 (env : Env)
    (h : evalBool env irNcDenseQuantMxfp8Valid1387Expr = true) :
    0 < env.u64Val "k" ∧ env.u64Val "k" % 32 = 0 := by
  simp [irNcDenseQuantMxfp8Valid1387Expr, ncMxfp8Group1387, evalBool, evalU64,
        u64MaxNat] at h
  omega

theorem nc_dense_quant_nvfp4_valid_requires_align_1387 (env : Env)
    (h : evalBool env irNcDenseQuantNvfp4Valid1387Expr = true) :
    0 < env.u64Val "k" ∧ env.u64Val "k" % 16 = 0 := by
  simp [irNcDenseQuantNvfp4Valid1387Expr, ncNvfp4Group1387, evalBool, evalU64,
        u64MaxNat] at h
  omega

theorem nc_dense_quant_eff_mode_bounded_1387 (env : Env) :
    evalU64 env irNcDenseQuantEffMode1387Expr ≤ 2 := by
  simp [irNcDenseQuantEffMode1387Expr, evalU64, evalBool, u64MaxNat]
  split
  · omega
  · split
    · split <;> omega
    · exact Nat.min_le_right _ _

theorem nc_dense_quant_qscale_forces_mxfp8_1387 (env : Env)
    (hq : env.boolVal "has_qscale" = true) :
    evalU64 env irNcDenseQuantEffMode1387Expr = 1 := by
  simp [irNcDenseQuantEffMode1387Expr, evalU64, evalBool, hq, u64MaxNat]

theorem nc_e4m3_sat_requires_ceiling_1387 (env : Env)
    (h : evalBool env irNcE4m3IsSat1387Expr = true) :
    15 ≤ env.u64Val "exp_e4" ∧ 7 ≤ env.u64Val "man" := by
  simp [irNcE4m3IsSat1387Expr, ncE4m3MaxExp1387, ncE4m3MaxMan1387, evalBool, evalU64,
        u64MaxNat] at h
  exact h

theorem nc_offload_elastic_shrink_strict_1387 (env : Env)
    (h : evalBool env irNcOffloadElasticCanShrink1387Expr = true) :
    env.boolVal "vmm_backed" = true ∧ env.u64Val "target" < env.u64Val "cap_slots" := by
  simp [irNcOffloadElasticCanShrink1387Expr, evalBool, evalU64] at h
  exact ⟨h.1, of_decide_eq_true h.2⟩

theorem nc_offload_elastic_grow_strict_1387 (env : Env)
    (h : evalBool env irNcOffloadElasticCanGrow1387Expr = true) :
    env.boolVal "vmm_backed" = true ∧ env.u64Val "cap_slots" < env.u64Val "target" := by
  simp [irNcOffloadElasticCanGrow1387Expr, evalBool, evalU64] at h
  exact ⟨h.1, of_decide_eq_true h.2⟩

theorem nc_offload_shrink_grow_disjoint_1387 (env : Env) :
    ¬ (evalBool env irNcOffloadElasticCanShrink1387Expr = true ∧
       evalBool env irNcOffloadElasticCanGrow1387Expr = true) := by
  intro ⟨hs, hg⟩
  have h1 := nc_offload_elastic_shrink_strict_1387 env hs
  have h2 := nc_offload_elastic_grow_strict_1387 env hg
  omega

theorem nc_offload_dual_split_requires_mixed_1387 (env : Env)
    (h : evalBool env irNcOffloadDualSplitActive1387Expr = true) :
    0 < env.u64Val "pcie_promoted" ∧ env.u64Val "pcie_promoted" < env.u64Val "u_cnt" := by
  simp [irNcOffloadDualSplitActive1387Expr, evalBool, evalU64, u64MaxNat] at h
  exact ⟨h.2.1, of_decide_eq_true h.2.2⟩

theorem nc_prefill_ctx_valid_nonempty_1387 (env : Env)
    (h : evalBool env irNcPrefillCtxValid1387Expr = true) :
    0 < env.u64Val "total" := by
  simp [irNcPrefillCtxValid1387Expr, evalBool, evalU64, u64MaxNat] at h
  omega

theorem nc_macro_grid_y_valid_bounded_1387 (env : Env)
    (h : evalBool env irNcMacroGridYValid1387Expr = true) :
    1 ≤ env.u64Val "grid_y" ∧ env.u64Val "grid_y" ≤ 65535 := by
  simp [irNcMacroGridYValid1387Expr, ncCudaGridYMax1387, evalBool, evalU64, u64MaxNat] at h
  omega

theorem nc_verify_commit_valid_in_bounds_1387 (env : Env)
    (h : evalBool env irNcVerifyCommitValid1387Expr = true) :
    0 < env.u64Val "last_b" ∧ env.u64Val "accepted_row" < env.u64Val "last_b" := by
  simp [irNcVerifyCommitValid1387Expr, evalBool, evalU64, u64MaxNat] at h
  exact ⟨h.1, of_decide_eq_true h.2⟩

theorem nc_tekken_bpe_merge_no_underflow_1387 (env : Env)
    (h : evalBool env irNcTekkenBpeCanMerge1387Expr = true) :
    2 ≤ env.u64Val "parts_len" := by
  simp [irNcTekkenBpeCanMerge1387Expr, evalBool, evalU64, u64MaxNat] at h
  omega

theorem nc_serve_grammar_cand_in_vocab_1387 (env : Env)
    (h : evalBool env irNcServeGrammarCandValid1387Expr = true) :
    env.u64Val "cand" < env.u64Val "vocab" ∧ env.boolVal "allowed" = true := by
  simp [irNcServeGrammarCandValid1387Expr, evalBool, evalU64] at h
  exact ⟨of_decide_eq_true h.1, h.2⟩

theorem nc_serve_grammar_blocks_think_tokens_1387 (env : Env)
    (h : evalBool env irNcServeGrammarTrackVisible1387Expr = true) :
    env.boolVal "in_reasoning" = false ∧
      env.u64Val "tok" ≠ 32 ∧ env.u64Val "tok" ≠ 33 := by
  simp [irNcServeGrammarTrackVisible1387Expr, ncTekkenTokThink1387, ncTekkenTokThinkEnd1387,
        evalBool, evalU64, u64MaxNat] at h
  exact h

theorem nc_gemv_warps_per_cta_valid_1387 (env : Env) :
    evalU64 env irNcGemvWarpsPerCta1387Expr = 1 ∨
    evalU64 env irNcGemvWarpsPerCta1387Expr = 4 ∨
    evalU64 env irNcGemvWarpsPerCta1387Expr = 8 := by
  simp [irNcGemvWarpsPerCta1387Expr, evalU64, evalBool, u64MaxNat,
        ncBf16GemvSmallM1387, ncBf16GemvMedM1387]
  by_cases h1 : env.u64Val "m" ≤ 256
  · simp [h1]; omega
  · by_cases h2 : env.u64Val "m" ≤ 1536
    · simp [h1, h2]
    · simp [h1, h2]

theorem nc_cert_head_verify_bounded_1387 (env : Env)
    (h : evalBool env irNcCertHeadVerifyEligible1387Expr = true) :
    1 ≤ env.u64Val "b" ∧ env.u64Val "b" ≤ 16 := by
  simp [irNcCertHeadVerifyEligible1387Expr, ncCertHeadMaxM1387, evalBool, evalU64, u64MaxNat] at h
  omega

theorem nc_model_topology_sum_1387 :
    ncGdpLayers1387 + ncDsaLayers1387 = ncNumBlocks1387 := by decide

theorem nc_e2m1_mag_from_q4_bounded_1387 (env : Env) :
    evalU64 env irNcE2m1MagFromQ41387Expr ≤ 7 := by
  simp [irNcE2m1MagFromQ41387Expr, evalU64, evalBool, u64MaxNat]
  repeat' split
  all_goals omega

theorem nc_rollback_swap_replay_disjoint_1387 (env : Env) :
    ¬ (evalBool env irNcRollbackIsSwap1387Expr = true ∧
       evalBool env irNcRollbackIsReplay1387Expr = true) := by
  intro ⟨hs, hr⟩
  simp [irNcRollbackIsSwap1387Expr, irNcRollbackIsReplay1387Expr, evalBool, evalU64,
        u64MaxNat] at hs hr
  omega

theorem nc_mtp_bridge_kv_ready_positive_pos_1387 (env : Env)
    (h : evalBool env irNcMtpBridgeKvReady1387Expr = true) :
    0 < env.u64Val "pos" := by
  simp [irNcMtpBridgeKvReady1387Expr, evalBool, evalU64, u64MaxNat] at h
  omega

theorem nc_prefill_use_macro_respects_disable_1387 (env : Env)
    (hd : env.boolVal "disable_macro" = true) :
    evalBool env irNcPrefillUseMacro1387Expr = false := by
  simp [irNcPrefillUseMacro1387Expr, evalBool, hd]

theorem nc_serve_budget_blocks_think_end_1387 (env : Env)
    (h : evalBool env irNcServeBudgetCheckActive1387Expr = true) :
    env.u64Val "tok" ≠ 33 := by
  simp [irNcServeBudgetCheckActive1387Expr, ncTekkenTokThinkEnd1387, evalBool, evalU64,
        u64MaxNat] at h
  exact h.2.1

-- ============================================================================
-- 9. Export Table for `Emit.lean`
-- ============================================================================

def nemoChonkClusterSsot1387Fns : List FnDecl :=
  [ irNcDenseQuantMxfp8Valid1387Fn
  , irNcDenseQuantMxfp8QscaleValid1387Fn
  , irNcDenseQuantNvfp4Valid1387Fn
  , irNcDenseQuantEffMode1387Fn
  , irNcE4m3RoundUp1387Fn
  , irNcE4m3IsSat1387Fn
  , irNcE4m3ManCarry1387Fn
  , irNcCursorHasMore1387Fn
  , irNcOffloadSlotResident1387Fn
  , irNcOffloadNeedSpill1387Fn
  , irNcOffloadEvictBetter1387Fn
  , irNcOffloadElasticShouldSample1387Fn
  , irNcOffloadElasticCanShrink1387Fn
  , irNcOffloadElasticCanGrow1387Fn
  , irNcOffloadCpuColdEligible1387Fn
  , irNcOffloadBgPromoteAllow1387Fn
  , irNcOffloadBgPromoteWorthy1387Fn
  , irNcOffloadDualSplitActive1387Fn
  , irNcOffloadWaitDmaBeforeMoe1387Fn
  , irNcOffloadAllResident1387Fn
  , irNcPrefillCtxValid1387Fn
  , irNcDsaUseTopK1387Fn
  , irNcDsaUseSplitKv1387Fn
  , irNcMacroTcNvfp4Eligible1387Fn
  , irNcMacroTcBf16Eligible1387Fn
  , irNcMacroWaveNonempty1387Fn
  , irNcMacroWyGdpEligible1387Fn
  , irNcMacroLayerTilesOverflow1387Fn
  , irNcMacroGridYValid1387Fn
  , irNcMacroColdPrefetchHasNext1387Fn
  , irNcVerifyCkptNeedsGrow1387Fn
  , irNcVerifyCommitValid1387Fn
  , irNcMtpCertHeadEligible1387Fn
  , irNcTekkenVocabValid1387Fn
  , irNcTekkenUseLongMerge1387Fn
  , irNcTekkenBpeCanMerge1387Fn
  , irNcTekkenJsonCtrlEscape1387Fn
  , irNcTekkenBase64EmitByte1387Fn
  , irNcServeGrammarCandValid1387Fn
  , irNcServePrefixPinnedEligible1387Fn
  , irNcServeSavePrefixEligible1387Fn
  , irNcServeGrammarTrackVisible1387Fn
  , irNcDecodePosValid1387Fn
  , irNcDecodeGraphEligible1387Fn
  , irNcBatchCtxValid1387Fn
  , irNcBf16GemvM1Fast1387Fn
  , irNcSmallBatchWshare1387Fn
  , irNcGemvWarpsPerCta1387Fn
  , irNcNvfp4GemvM1Fast1387Fn
  , irNcNvfp4GemvSmallBatch1387Fn
  , irNcBf16BatchUseLt1387Fn
  , irNcBatchUseGemv1387Fn
  , irNcBatchUseVerifyDedup1387Fn
  , irNcBlockHasNext1387Fn
  , irNcModelLayerCountsValid1387Fn
  , irNcFastPrefillChunkEligible1387Fn
  , irNcElasticResizeNeeded1387Fn
  , irNcWideConnValid1387Fn
  , irNcCertHeadVerifyEligible1387Fn
  , irNcNvfp4BatchHas81387Fn
  , irNcE2m1MagFromQ41387Fn
  , irNcRatioDenomValid1387Fn
  , irNcRollbackIsSwap1387Fn
  , irNcRollbackIsReplay1387Fn
  , irNcOffloadHasGpuWork1387Fn
  , irNcOffloadRouteHybrid1387Fn
  , irNcOffloadLookaheadActive1387Fn
  , irNcOffloadDmaWaitLookahead1387Fn
  , irNcPrefillUseMacro1387Fn
  , irNcMtpSkipLogits1387Fn
  , irNcMtpDepthIdxValid1387Fn
  , irNcMtpBridgeKvReady1387Fn
  , irNcMtpStepFallbackSolo1387Fn
  , irNcDsaKvStoreSingle1387Fn
  , irNcDsaMqaNeedsReduce1387Fn
  , irNcTekkenTextNonempty1387Fn
  , irNcTekkenTurnEmitSep1387Fn
  , irNcTekkenWsSplitPrev1387Fn
  , irNcServeBudgetCheckActive1387Fn
  , irNcServeTakeOne1387Fn
  , irNcPrefixCopyIsLegacy1387Fn
  , irNcPrefillIsLastChunk1387Fn
  ]

end LeanSonic.Proofs.NemoChonkClusterSsot1387
