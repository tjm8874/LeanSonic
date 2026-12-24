/-
  LeanSonic — Self-SSOT % Audit #20 (`#1442`)
  ============================================================================
  Single-source-of-truth Lean 4 specification and `LowRustIR` decision guards
  covering the Audit #20 production cluster:
    1. `crates/leansonic-core/src/muse_glimmer_gpu/mod.rs` (recent-token ring
       bounds, fused scale+argmax batch cap)
    2. `crates/leansonic-cli/src/serve_muse_glimmer.rs` (ATEM function-call
       tag constants & streaming tag/header boundary guards)
    3. `crates/leansonic-core/src/qwen4_gpu/prefill.rs` (NVFP4 compact-16GB
       admission, spilled prefill stage threshold, Bevy release, unaligned
       effective chunk cap, 1-term W4A4 MoE up-proj toggle)
    4. `crates/leansonic-core/src/qwen4_gpu/gdn_qsa.rs` (Blackwell SM120
       NVFP4 QSA TC eligibility and fused O-proj NVFP4 admission)
    5. `kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh` (13 CUDA tile,
       stage, MMA scale-index, fast-radix candidate cap, and cluster-bin
       constants emitted to `leansonic_verified.cuh`)
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SelfSsotAudit20_1442

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Muse-Glimmer GPU & Serving SSOT Constants (`#1442`)
-- ============================================================================

def mgRecentTokensCap1442 : Nat := 2048
def mgRecentTokensDrain1442 : Nat := 512
def mgFusedScaleArgmaxMaxB1442 : Nat := 64
def mgAtemOpenTag1442 : String := "<atem:function_calls>"
def mgAtemCloseTag1442 : String := "</atem:function_calls>"

theorem mg_recent_tokens_drain_lt_cap_1442 :
    mgRecentTokensDrain1442 < mgRecentTokensCap1442 := by decide

theorem mg_recent_tokens_cap_divides_drain_1442 :
    mgRecentTokensDrain1442 * 4 = mgRecentTokensCap1442 := by decide

theorem mg_fused_scale_argmax_max_b_pos_1442 :
    0 < mgFusedScaleArgmaxMaxB1442 := by decide

theorem mg_atem_tags_distinct_and_nonempty_1442 :
    mgAtemOpenTag1442 ≠ mgAtemCloseTag1442 ∧
    0 < mgAtemOpenTag1442.length ∧
    0 < mgAtemCloseTag1442.length := by decide

-- ============================================================================
-- 2. Qwen4 Prefill & GDN/QSA SSOT Constants (`#1442`)
-- ============================================================================

def q4PfSpilledStageMinTokens1442 : Nat := 128
def q4PfUnalignedCap1442 : Nat := 2048
def q4PfChunk32gMaxB1442 : Nat := 8192
def q4QsaFp4TcKvMode1442 : Nat := 2
def q4QsaFp4TcSmMajor1442 : Nat := 12
def q4QsaONvMinB1442 : Nat := 32
def q4QsaONvRowBytes1442 : Nat := 8192

theorem q4_pf_unaligned_cap_le_32g_max_1442 :
    q4PfUnalignedCap1442 ≤ q4PfChunk32gMaxB1442 := by decide

theorem q4_qsa_o_nv_row_bytes_exact_1442 :
    q4QsaONvRowBytes1442 = 4096 * 2 := by decide

-- ============================================================================
-- 3. `08_prefill_28k_w8a8_w4a4.cuh` CUDA Tile & Radix SSOT Constants (`#1442`)
-- ============================================================================

def q4PfHiddenDim1442 : Nat := 2048
def q4PfMoeInterDim1442 : Nat := 512
def q4PfNcB1442 : Nat := q4PfHiddenDim1442 / 128
def q4PfStages32_1442 : Nat := q4PfHiddenDim1442 / 32
def q4PfStages128_1442 : Nat := q4PfHiddenDim1442 / 128
def q4PfStages64_1442 : Nat := q4PfHiddenDim1442 / 64
def q4PfMoeStages64_1442 : Nat := q4PfMoeInterDim1442 / 64
def q4PfMoeStages128_1442 : Nat := q4PfMoeInterDim1442 / 128
def q4MmaZeroScaleIdx1442 : Nat := 0
def q4FastCand2PassCap1442 : Nat := 1280
def q4FastRadixCandCap1442 : Nat := 3072
def q4RadixClusterThreads1442 : Nat := 256
def q4RadixClusterBinUnit1442 : Nat := 1

theorem q4_pf_tile_stages_exact_1442 :
    q4PfNcB1442 * 128 = q4PfHiddenDim1442 ∧
    q4PfStages32_1442 * 32 = q4PfHiddenDim1442 ∧
    q4PfStages64_1442 * 64 = q4PfHiddenDim1442 ∧
    q4PfStages128_1442 * 128 = q4PfHiddenDim1442 ∧
    q4PfMoeStages64_1442 * 64 = q4PfMoeInterDim1442 ∧
    q4PfMoeStages128_1442 * 128 = q4PfMoeInterDim1442 := by decide

theorem q4_fast_radix_smem_union_16k_1442 :
    q4FastCand2PassCap1442 * 8 + 4096 + 2048 = 16384 ∧
    q4FastRadixCandCap1442 * 4 + 4096 = 16384 := by decide

theorem q4_radix_cluster_threads_warp_aligned_1442 :
    q4RadixClusterThreads1442 % 32 = 0 ∧ q4RadixClusterBinUnit1442 = 1 := by decide

-- ============================================================================
-- 4. `LowRustIR` Decision Guards & Soundness Theorems (`#1442`)
-- ============================================================================

def mgRecentTokensBulkReplace1442 (toksLen cap : Nat) : Bool :=
  decide (cap ≤ toksLen)

def mgRecentTokensDropCount1442 (curLen addLen cap : Nat) : Nat :=
  (curLen + addLen) - cap

def mgRecentTokensNeedDrain1442 (curLen cap : Nat) : Bool :=
  decide (cap ≤ curLen)

def mgFusedScaleArgmaxBatchOk1442 (enabled : Bool) (b : Nat) : Bool :=
  enabled && decide (b ≤ mgFusedScaleArgmaxMaxB1442)

def mgAtemCloseTagFits1442 (holdLen tagLen : Nat) : Bool :=
  decide (tagLen ≤ holdLen)

def mgAtemOpenPrefixFits1442 (holdLen tagLen : Nat) : Bool :=
  decide (holdLen ≤ tagLen)

def mgAtemOpenTagComplete1442 (holdLen tagLen : Nat) : Bool :=
  decide (holdLen = tagLen)

def mgHeaderSpanNonempty1442 (startPos endPos : Nat) : Bool :=
  decide (startPos < endPos)

def q4PfNvfp4Compact16gb1442
    (compact16gb isNvfp4Moe useMxf4 allHcBq hcBf16Allowed loopActive : Bool) : Bool :=
  !compact16gb && isNvfp4Moe && useMxf4 && allHcBq && hcBf16Allowed && !loopActive

def q4PfSpilledStageEligible1442 (spilledCount tokLen : Nat) (envPfStage : Bool) : Bool :=
  decide (0 < spilledCount) && decide (q4PfSpilledStageMinTokens1442 ≤ tokLen) && envPfStage

def q4PfReleaseBevyCache1442 (spilledLayers tokLen : Nat) (isRagged : Bool) : Bool :=
  decide (0 < spilledLayers) && decide (q4PfSpilledStageMinTokens1442 ≤ tokLen) && !isRagged

def q4PfCapEffMaxBUnaligned1442
    (is16gbTier : Bool) (maxB pos : Nat) (envChunk32g : Bool) : Nat :=
  if !is16gbTier && decide (q4PfUnalignedCap1442 < maxB) &&
     decide (maxB ≤ q4PfChunk32gMaxB1442) && decide (pos % 16 ≠ 0) && envChunk32g then
    q4PfUnalignedCap1442
  else
    maxB

def q4PfMoeUp1Term1442 (engine1t env1t : Bool) : Bool :=
  engine1t || env1t

def q4QsaFp4TcEligible1442 (kvMode smMajor : Nat) (envFp4Tc : Bool) : Bool :=
  decide (kvMode = q4QsaFp4TcKvMode1442) &&
  decide (smMajor = q4QsaFp4TcSmMajor1442) &&
  envFp4Tc

def q4QsaUseONv1442
    (isBf16O hasONv : Bool) (kvMode : Nat) (nvfp4UseTc : Bool)
    (b xBf16Bytes : Nat) : Bool :=
  !isBf16O && hasONv &&
  (decide (kvMode ≠ q4QsaFp4TcKvMode1442) || nvfp4UseTc) &&
  decide (q4QsaONvMinB1442 ≤ b) &&
  decide (b * q4QsaONvRowBytes1442 ≤ xBf16Bytes)

-- Soundness invariants

theorem mg_recent_tokens_drop_bounds_1442 (curLen addLen cap : Nat) :
    (curLen + addLen) - mgRecentTokensDropCount1442 curLen addLen cap ≤ cap := by
  unfold mgRecentTokensDropCount1442
  omega

theorem mg_fused_scale_argmax_disabled_false_1442 (b : Nat) :
    mgFusedScaleArgmaxBatchOk1442 false b = false := rfl

theorem mg_fused_scale_argmax_oversized_false_1442 (enabled : Bool) (b : Nat)
    (hBig : mgFusedScaleArgmaxMaxB1442 < b) :
    mgFusedScaleArgmaxBatchOk1442 enabled b = false := by
  unfold mgFusedScaleArgmaxBatchOk1442
  have hFalse : decide (b ≤ mgFusedScaleArgmaxMaxB1442) = false :=
    decide_eq_false (Nat.not_le.mpr hBig)
  simp [hFalse]

theorem q4_pf_nvfp4_compact_disjoint_from_flist_1442
    (isNvfp4Moe useMxf4 allHcBq hcBf16Allowed loopActive : Bool) :
    q4PfNvfp4Compact16gb1442 true isNvfp4Moe useMxf4 allHcBq hcBf16Allowed loopActive = false := rfl

theorem q4_pf_nvfp4_compact_disabled_on_loop_1442
    (compact16gb isNvfp4Moe useMxf4 allHcBq hcBf16Allowed : Bool) :
    q4PfNvfp4Compact16gb1442 compact16gb isNvfp4Moe useMxf4 allHcBq hcBf16Allowed true = false := by
  cases compact16gb <;> cases isNvfp4Moe <;> cases useMxf4 <;>
    cases allHcBq <;> cases hcBf16Allowed <;> rfl

theorem q4_pf_cap_eff_max_b_le_input_1442
    (is16gbTier : Bool) (maxB pos : Nat) (envChunk32g : Bool) :
    q4PfCapEffMaxBUnaligned1442 is16gbTier maxB pos envChunk32g ≤ maxB := by
  unfold q4PfCapEffMaxBUnaligned1442
  by_cases h :
      (!is16gbTier && decide (q4PfUnalignedCap1442 < maxB) &&
        decide (maxB ≤ q4PfChunk32gMaxB1442) && decide (pos % 16 ≠ 0) && envChunk32g) = true
  · simp only [h, ↓reduceIte]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    exact Nat.le_of_lt h.1.1.1.2
  · simp only [h]
    exact Nat.le_refl maxB

theorem q4_pf_cap_eff_max_b_aligned_preserves_1442
    (is16gbTier : Bool) (maxB k : Nat) (envChunk32g : Bool) :
    q4PfCapEffMaxBUnaligned1442 is16gbTier maxB (16 * k) envChunk32g = maxB := by
  unfold q4PfCapEffMaxBUnaligned1442
  have hMod : (16 * k) % 16 = 0 := Nat.mul_mod_right 16 k
  simp [hMod]

theorem q4_qsa_fp4_tc_requires_sm120_1442 (kvMode smMajor : Nat) (envFp4Tc : Bool)
    (hNe : smMajor ≠ 12) :
    q4QsaFp4TcEligible1442 kvMode smMajor envFp4Tc = false := by
  unfold q4QsaFp4TcEligible1442 q4QsaFp4TcSmMajor1442
  have hFalse : decide (smMajor = 12) = false := decide_eq_false hNe
  simp [hFalse]

theorem q4_qsa_use_o_nv_requires_buffer_fit_1442
    (isBf16O hasONv : Bool) (kvMode : Nat) (nvfp4UseTc : Bool)
    (b xBf16Bytes : Nat)
    (hOk : q4QsaUseONv1442 isBf16O hasONv kvMode nvfp4UseTc b xBf16Bytes = true) :
    b * q4QsaONvRowBytes1442 ≤ xBf16Bytes ∧ q4QsaONvMinB1442 ≤ b := by
  unfold q4QsaUseONv1442 at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  exact ⟨hOk.2, hOk.1.2⟩

-- ============================================================================
-- 5. `LowRustIR` Function Declarations & Exact Eval Theorems
-- ============================================================================

def irMgRecentTokensBulkReplace1442Expr : BoolExpr :=
  .le (.var "cap") (.var "toks_len")

def irMgRecentTokensBulkReplace1442Fn : FnDecl :=
  { name := "mg_recent_tokens_bulk_replace_1442_ir"
    doc := "SSOT #1442: replace recent_tokens window in bulk when incoming slice >= cap."
    params := [("toks_len", .u64), ("cap", .u64)]
    body := .retBool irMgRecentTokensBulkReplace1442Expr }

def irMgRecentTokensDropCount1442Expr : U64Expr :=
  .satSub (.satAdd (.var "cur_len") (.var "add_len")) (.var "cap")

def irMgRecentTokensDropCount1442Fn : FnDecl :=
  { name := "mg_recent_tokens_drop_count_1442_ir"
    doc := "SSOT #1442: exact leading tokens to drain so recent_tokens never exceeds cap."
    params := [("cur_len", .u64), ("add_len", .u64), ("cap", .u64)]
    body := .retU64 irMgRecentTokensDropCount1442Expr }

def irMgRecentTokensNeedDrain1442Expr : BoolExpr :=
  .le (.var "cap") (.var "cur_len")

def irMgRecentTokensNeedDrain1442Fn : FnDecl :=
  { name := "mg_recent_tokens_need_drain_1442_ir"
    doc := "SSOT #1442: single-token append drain guard when recent_tokens reaches cap."
    params := [("cur_len", .u64), ("cap", .u64)]
    body := .retBool irMgRecentTokensNeedDrain1442Expr }

def irMgFusedScaleArgmaxBatchOk1442Expr : BoolExpr :=
  .and (.var "enabled") (.le (.var "b") (.lit mgFusedScaleArgmaxMaxB1442))

def irMgFusedScaleArgmaxBatchOk1442Fn : FnDecl :=
  { name := "mg_fused_scale_argmax_batch_ok_1442_ir"
    doc := "SSOT #1442: allow fused scale+argmax kernel only when enabled and batch <= 64."
    params := [("enabled", .bool), ("b", .u64)]
    body := .retBool irMgFusedScaleArgmaxBatchOk1442Expr }

def irMgAtemCloseTagFits1442Expr : BoolExpr :=
  .le (.var "tag_len") (.var "hold_len")

def irMgAtemCloseTagFits1442Fn : FnDecl :=
  { name := "mg_atem_close_tag_fits_1442_ir"
    doc := "SSOT #1442: check ATEM hold buffer has enough bytes for closing tag comparison."
    params := [("hold_len", .u64), ("tag_len", .u64)]
    body := .retBool irMgAtemCloseTagFits1442Expr }

def irMgAtemOpenPrefixFits1442Expr : BoolExpr :=
  .le (.var "hold_len") (.var "tag_len")

def irMgAtemOpenPrefixFits1442Fn : FnDecl :=
  { name := "mg_atem_open_prefix_fits_1442_ir"
    doc := "SSOT #1442: check ATEM hold buffer length stays within opening tag prefix."
    params := [("hold_len", .u64), ("tag_len", .u64)]
    body := .retBool irMgAtemOpenPrefixFits1442Expr }

def irMgAtemOpenTagComplete1442Expr : BoolExpr :=
  .eq (.var "hold_len") (.var "tag_len")

def irMgAtemOpenTagComplete1442Fn : FnDecl :=
  { name := "mg_atem_open_tag_complete_1442_ir"
    doc := "SSOT #1442: check ATEM hold buffer completed exact opening tag length."
    params := [("hold_len", .u64), ("tag_len", .u64)]
    body := .retBool irMgAtemOpenTagComplete1442Expr }

def irMgHeaderSpanNonempty1442Expr : BoolExpr :=
  .lt (.var "start_pos") (.var "end_pos")

def irMgHeaderSpanNonempty1442Fn : FnDecl :=
  { name := "mg_header_span_nonempty_1442_ir"
    doc := "SSOT #1442: validate non-empty recipient slice [start_pos, end_pos)."
    params := [("start_pos", .u64), ("end_pos", .u64)]
    body := .retBool irMgHeaderSpanNonempty1442Expr }

def irQ4PfNvfp4Compact16gb1442Expr : BoolExpr :=
  .and (.and (.and (.and (.and
    (.not (.var "compact_16gb"))
    (.var "is_nvfp4_moe"))
    (.var "use_mxf4"))
    (.var "all_hc_bq"))
    (.var "hc_bf16_allowed"))
    (.not (.var "loop_active"))

def irQ4PfNvfp4Compact16gb1442Fn : FnDecl :=
  { name := "q4_pf_nvfp4_compact_16gb_1442_ir"
    doc := "SSOT #1442: enable Qwen4 NVFP4 compact-16GB prefill scratch iff non-FLIST, NVFP4 MXF4, block-quant HC, BF16 HC allowed, and loop inactive."
    params :=
      [ ("compact_16gb", .bool)
      , ("is_nvfp4_moe", .bool)
      , ("use_mxf4", .bool)
      , ("all_hc_bq", .bool)
      , ("hc_bf16_allowed", .bool)
      , ("loop_active", .bool) ]
    body := .retBool irQ4PfNvfp4Compact16gb1442Expr }

def irQ4PfSpilledStageEligible1442Expr : BoolExpr :=
  .and (.and
    (.lt (.lit 0) (.var "spilled_count"))
    (.le (.lit q4PfSpilledStageMinTokens1442) (.var "tok_len")))
    (.var "env_pf_stage")

def irQ4PfSpilledStageEligible1442Fn : FnDecl :=
  { name := "q4_pf_spilled_stage_eligible_1442_ir"
    doc := "SSOT #1442: enable spilled NVFP4 prefill stager iff spilled layers > 0, tokens >= 128, and env toggle enabled."
    params := [("spilled_count", .u64), ("tok_len", .u64), ("env_pf_stage", .bool)]
    body := .retBool irQ4PfSpilledStageEligible1442Expr }

def irQ4PfReleaseBevyCache1442Expr : BoolExpr :=
  .and (.and
    (.lt (.lit 0) (.var "spilled_layers"))
    (.le (.lit q4PfSpilledStageMinTokens1442) (.var "tok_len")))
    (.not (.var "is_ragged"))

def irQ4PfReleaseBevyCache1442Fn : FnDecl :=
  { name := "q4_pf_release_bevy_cache_1442_ir"
    doc := "SSOT #1442: release decode Bevy cache before large non-ragged spilled prefill (>= 128 tok)."
    params := [("spilled_layers", .u64), ("tok_len", .u64), ("is_ragged", .bool)]
    body := .retBool irQ4PfReleaseBevyCache1442Expr }

def irQ4PfCapEffMaxBUnaligned1442Expr : U64Expr :=
  .ite
    (.and (.and (.and (.and
      (.not (.var "is_16gb_tier"))
      (.lt (.lit q4PfUnalignedCap1442) (.var "max_b")))
      (.le (.var "max_b") (.lit q4PfChunk32gMaxB1442)))
      (.not (.eq (.mod (.var "pos") (.lit 16)) (.lit 0))))
      (.var "env_chunk_32g"))
    (.lit q4PfUnalignedCap1442)
    (.var "max_b")

def irQ4PfCapEffMaxBUnaligned1442Fn : FnDecl :=
  { name := "q4_pf_cap_eff_max_b_unaligned_1442_ir"
    doc := "SSOT #1442: cap effective chunk size to 2048 for 32G unaligned prefix continuation."
    params :=
      [ ("is_16gb_tier", .bool)
      , ("max_b", .u64)
      , ("pos", .u64)
      , ("env_chunk_32g", .bool) ]
    body := .retU64 irQ4PfCapEffMaxBUnaligned1442Expr }

def irQ4PfMoeUp1Term1442Expr : BoolExpr :=
  .or (.var "engine_1t") (.var "env_1t")

def irQ4PfMoeUp1Term1442Fn : FnDecl :=
  { name := "q4_pf_moe_up_1term_1442_ir"
    doc := "SSOT #1442: select 1-term W4A4 MoE up-projection when enabled by engine profile or env."
    params := [("engine_1t", .bool), ("env_1t", .bool)]
    body := .retBool irQ4PfMoeUp1Term1442Expr }

def irQ4QsaFp4TcEligible1442Expr : BoolExpr :=
  .and (.and
    (.eq (.var "kv_mode") (.lit q4QsaFp4TcKvMode1442))
    (.eq (.var "sm_major") (.lit q4QsaFp4TcSmMajor1442)))
    (.var "env_fp4_tc")

def irQ4QsaFp4TcEligible1442Fn : FnDecl :=
  { name := "q4_qsa_fp4_tc_eligible_1442_ir"
    doc := "SSOT #1442: enable Blackwell SM120 FP4 Tensor Core QSA prefill kernel."
    params := [("kv_mode", .u64), ("sm_major", .u64), ("env_fp4_tc", .bool)]
    body := .retBool irQ4QsaFp4TcEligible1442Expr }

def irQ4QsaUseONv1442Expr : BoolExpr :=
  .and (.and (.and (.and
    (.not (.var "is_bf16_o"))
    (.var "has_o_nv"))
    (.or (.not (.eq (.var "kv_mode") (.lit q4QsaFp4TcKvMode1442))) (.var "nvfp4_use_tc")))
    (.le (.lit q4QsaONvMinB1442) (.var "b")))
    (.le (.satMul (.var "b") (.lit q4QsaONvRowBytes1442)) (.var "x_bf16_bytes"))

def irQ4QsaUseONv1442Fn : FnDecl :=
  { name := "q4_qsa_use_o_nv_1442_ir"
    doc := "SSOT #1442: enable fused NVFP4 O-projection during QSA prefill with proven x_bf16 scratch bound."
    params :=
      [ ("is_bf16_o", .bool)
      , ("has_o_nv", .bool)
      , ("kv_mode", .u64)
      , ("nvfp4_use_tc", .bool)
      , ("b", .u64)
      , ("x_bf16_bytes", .u64) ]
    body := .retBool irQ4QsaUseONv1442Expr }

theorem ir_q4_qsa_fp4_tc_eligible_1442_exact
    (kvMode smMajor : Nat) (envFp4Tc : Bool) :
    evalBool
      { u64Val := fun k => if k == "kv_mode" then kvMode else if k == "sm_major" then smMajor else 0
        boolVal := fun k => if k == "env_fp4_tc" then envFp4Tc else false }
      irQ4QsaFp4TcEligible1442Expr =
      q4QsaFp4TcEligible1442 kvMode smMajor envFp4Tc := by
  have h2 : Core.HardwareAxioms.u64MaxNat.min q4QsaFp4TcKvMode1442 = q4QsaFp4TcKvMode1442 := by
    decide
  have h12 : Core.HardwareAxioms.u64MaxNat.min q4QsaFp4TcSmMajor1442 = q4QsaFp4TcSmMajor1442 := by
    decide
  simp [evalBool, evalU64, irQ4QsaFp4TcEligible1442Expr, q4QsaFp4TcEligible1442, h2, h12]

theorem ir_q4_pf_cap_eff_max_b_unaligned_1442_exact
    (is16gbTier : Bool) (maxB pos : Nat) (envChunk32g : Bool) :
    evalU64
      { u64Val := fun k => if k == "max_b" then maxB else if k == "pos" then pos else 0
        boolVal := fun k => if k == "is_16gb_tier" then is16gbTier else if k == "env_chunk_32g" then envChunk32g else false }
      irQ4PfCapEffMaxBUnaligned1442Expr =
      q4PfCapEffMaxBUnaligned1442 is16gbTier maxB pos envChunk32g := by
  have hCap : Core.HardwareAxioms.u64MaxNat.min q4PfUnalignedCap1442 = q4PfUnalignedCap1442 := by
    decide
  have hMax : Core.HardwareAxioms.u64MaxNat.min q4PfChunk32gMaxB1442 = q4PfChunk32gMaxB1442 := by
    decide
  have h16 : Core.HardwareAxioms.u64MaxNat.min 16 = 16 := by decide
  have h0 : Core.HardwareAxioms.u64MaxNat.min 0 = 0 := by decide
  simp [evalU64, evalBool, irQ4PfCapEffMaxBUnaligned1442Expr, q4PfCapEffMaxBUnaligned1442,
    hCap, hMax, h16, h0]

def selfSsotAudit20_1442Fns : List FnDecl :=
  [ irMgRecentTokensBulkReplace1442Fn
  , irMgRecentTokensDropCount1442Fn
  , irMgRecentTokensNeedDrain1442Fn
  , irMgFusedScaleArgmaxBatchOk1442Fn
  , irMgAtemCloseTagFits1442Fn
  , irMgAtemOpenPrefixFits1442Fn
  , irMgAtemOpenTagComplete1442Fn
  , irMgHeaderSpanNonempty1442Fn
  , irQ4PfNvfp4Compact16gb1442Fn
  , irQ4PfSpilledStageEligible1442Fn
  , irQ4PfReleaseBevyCache1442Fn
  , irQ4PfCapEffMaxBUnaligned1442Fn
  , irQ4PfMoeUp1Term1442Fn
  , irQ4QsaFp4TcEligible1442Fn
  , irQ4QsaUseONv1442Fn ]

end LeanSonic.Proofs.SelfSsotAudit20_1442
