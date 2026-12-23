/-
  LeanSonic — Serving Channel Hardening SSOT (`#1275`, `#1276`)
  ============================================================================
  Clean-room Lean 4 LowRustIR formalization for:
    1. Issue `#1276` (`ThinkTagStreamParser` / `QwenChannelDecoder`):
       - Token-ID authoritative mode blocks text-scanned `</think>` closes from
         normal BPE tokens (only explicit `QWEN_TOK_THINK_CLOSE` closes).
       - Fallback text mode blocks `</think>` closes inside markdown fenced code
         blocks (`` ``` `` / `~~~`) and non-adjacent open inline code spans
         (`` `<think> and </think>` ``) while preserving `#585`/`#714` sticky
         boundaries (`` `code`</think>`answer` ``).
    2. Issue `#1275` (`Muse-Glimmer-1.5` `ReasoningBudgetGuard` & `to=self` lock):
       - Once `budget_closed = true`, `MgChannelDecoder` can never re-enter
         `MgChannelState::Reasoning` (`1`), even on `to=self<|message|>`.
       - When `budget_closed = false`, the transition is bit-identical (`0-ULP`)
         to `mg_channel_next_state_with_bare_1261_ir`.
       - Speculative draft acceptance cap under active reasoning budget.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmerSsot1236
import LeanSonic.Proofs.ServingAndPrompt.InklingAndQwenToolCalls1172

namespace LeanSonic.Proofs.ServingHardening1275_1276

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmerSsot1236
open LeanSonic.Proofs.InklingAndQwenToolCalls1172

-- ============================================================================
-- 1. `#1276` ThinkTagStreamParser / QwenChannelDecoder LowRustIR
-- ============================================================================

def irThinkTextCloseAllowed1276Expr : BoolExpr :=
  .and (.not (.var "token_id_authoritative"))
    (.and (.not (.var "in_fenced_code")) (.not (.var "in_inline_code")))

def irThinkTextCloseAllowed1276Fn : FnDecl :=
  { name := "think_text_close_allowed_1276_ir"
    doc := "SSOT #1276: allow text-scanned `</think>` close only when not in token-ID authoritative mode and outside fenced/inline code."
    params :=
      [ ("token_id_authoritative", .bool)
      , ("in_fenced_code", .bool)
      , ("in_inline_code", .bool) ]
    body := .retBool irThinkTextCloseAllowed1276Expr }

def irThinkFenceToggle1276Expr : BoolExpr :=
  .ite
    (.and (.le (.lit 3) (.var "run_len"))
      (.or (.eq (.var "run_ch") (.lit 96)) (.eq (.var "run_ch") (.lit 126))))
    (.ite (.not (.var "in_fenced"))
      (.lit true)
      (.not (.eq (.var "run_ch") (.var "fence_ch"))))
    (.var "in_fenced")

def irThinkFenceToggle1276Fn : FnDecl :=
  { name := "think_fence_toggle_1276_ir"
    doc := "SSOT #1276: markdown fenced code block (``` or ~~~) transition on committed fence run."
    params :=
      [ ("in_fenced", .bool)
      , ("fence_ch", .u64)
      , ("run_ch", .u64)
      , ("run_len", .u64) ]
    body := .retBool irThinkFenceToggle1276Expr }

def irThinkInlineCodeToggle1276Expr : BoolExpr :=
  .ite (.var "in_fenced")
    (.lit false)
    (.ite (.and (.eq (.var "run_ch") (.lit 96)) (.eq (.var "run_len") (.lit 1)))
      (.not (.var "in_inline"))
      (.var "in_inline"))

def irThinkInlineCodeToggle1276Fn : FnDecl :=
  { name := "think_inline_code_toggle_1276_ir"
    doc := "SSOT #1276: inline backtick code span parity transition outside fenced code blocks."
    params :=
      [ ("in_inline", .bool)
      , ("in_fenced", .bool)
      , ("run_ch", .u64)
      , ("run_len", .u64) ]
    body := .retBool irThinkInlineCodeToggle1276Expr }

-- ============================================================================
-- 2. `#1275` Muse-Glimmer ReasoningBudgetGuard & Non-Reentry LowRustIR
-- ============================================================================

def irMgChannelNextStateWithBudget1275Expr : U64Expr :=
  .ite
    (.or (.eq (.var "tok") (.lit mgTokStart1236)) (.eq (.var "tok") (.lit mgTokEom1236)))
    (.lit mgChHeader1236)
    (.ite (.var "budget_closed")
      (.ite (.eq (.var "tok") (.lit mgTokMessage1236))
        (.ite (.or (.eq (.var "cur_state") (.lit mgChHeader1236)) (.var "bare_matched"))
          (.lit mgChVisible1236)
          (.ite (.eq (.var "cur_state") (.lit mgChReasoning1236))
            (.lit mgChVisible1236)
            (.var "cur_state")))
        (.ite (.eq (.var "cur_state") (.lit mgChReasoning1236))
          (.lit mgChVisible1236)
          (.var "cur_state")))
      (.ite (.eq (.var "tok") (.lit mgTokMessage1236))
        (.ite (.eq (.var "cur_state") (.lit mgChHeader1236))
          (.ite (.var "header_is_self") (.lit mgChReasoning1236) (.lit mgChVisible1236))
          (.ite (.var "bare_matched")
            (.ite (.var "bare_is_self") (.lit mgChReasoning1236) (.lit mgChVisible1236))
            (.var "cur_state")))
        (.var "cur_state")))

def irMgChannelNextStateWithBudget1275Fn : FnDecl :=
  { name := "mg_channel_next_state_with_budget_1275_ir"
    doc := "SSOT #1275: MgChannelDecoder transition locking out `to=self` Reasoning re-entry once `budget_closed` is true."
    params :=
      [ ("cur_state", .u64)
      , ("tok", .u64)
      , ("header_is_self", .bool)
      , ("bare_matched", .bool)
      , ("bare_is_self", .bool)
      , ("budget_closed", .bool) ]
    body := .retU64 irMgChannelNextStateWithBudget1275Expr }

def irMgBudgetAcceptCap1275Expr : U64Expr :=
  .ite (.and (.var "has_budget") (.var "in_reasoning"))
    (.min (.var "batch_len") (.var "rem_thinking"))
    (.var "batch_len")

def irMgBudgetAcceptCap1275Fn : FnDecl :=
  { name := "mg_budget_accept_cap_1275_ir"
    doc := "SSOT #1275: clamp speculative acceptance count to remaining reasoning budget while in Reasoning state."
    params :=
      [ ("batch_len", .u64)
      , ("has_budget", .bool)
      , ("rem_thinking", .u64)
      , ("in_reasoning", .bool) ]
    body := .retU64 irMgBudgetAcceptCap1275Expr }

def irServingResponseFormatAdmit1352Expr : BoolExpr :=
  .or (.not (.var "has_response_format")) (.var "backend_supports_grammar")

def irServingResponseFormatAdmit1352Fn : FnDecl :=
  { name := "serving_response_format_admit_1352_ir"
    doc := "SSOT #1352: fail-closed admission gate — reject response_format with HTTP 400 unless backend enforces CompiledGrammar."
    params :=
      [ ("has_response_format", .bool)
      , ("backend_supports_grammar", .bool) ]
    body := .retBool irServingResponseFormatAdmit1352Expr }

def irServingToolsInjectActive1352Expr : BoolExpr :=
  .and (.var "has_tools") (.not (.var "tool_choice_none"))

def irServingToolsInjectActive1352Fn : FnDecl :=
  { name := "serving_tools_inject_active_1352_ir"
    doc := "SSOT #1352: inject OpenAI req.tools declarations into system prompt iff tools are non-empty and tool_choice != none."
    params :=
      [ ("has_tools", .bool)
      , ("tool_choice_none", .bool) ]
    body := .retBool irServingToolsInjectActive1352Expr }

-- ============================================================================
-- 2b. `#1367` Mistral-5 / NemoChonk Tekken v15 Tool-Call Channel & Prefix-Safe System SSOT
-- ============================================================================

def ncTekkenTokAvailableTools1367 : Nat := 5
def ncTekkenTokAvailableToolsEnd1367 : Nat := 6
def ncTekkenTokToolResults1367 : Nat := 7
def ncTekkenTokToolResultsEnd1367 : Nat := 8
def ncTekkenTokToolCalls1367 : Nat := 9
def ncTekkenTokArgs1367 : Nat := 32
def ncTekkenTokCallId1367 : Nat := 33
def ncTekkenTokThink1367 : Nat := 34
def ncTekkenTokThinkEnd1367 : Nat := 35
def ncTekkenNumSpecial1367 : Nat := 1000

def ncChVisible1367 : Nat := 0
def ncChReasoning1367 : Nat := 1
def ncChToolName1367 : Nat := 2
def ncChToolArgs1367 : Nat := 3

def irNcInlineSystemRole1367Expr : BoolExpr :=
  .and (.var "is_system_role") (.var "seen_non_system")

def irNcInlineSystemRole1367Fn : FnDecl :=
  { name := "nc_inline_system_role_1367_ir"
    doc := "SSOT #1367: keep mid-conversation system/developer turns inline as [INST] once any non-system turn has appeared, preserving leading TOK_SYS Prefix Reuse."
    params :=
      [ ("is_system_role", .bool)
      , ("seen_non_system", .bool) ]
    body := .retBool irNcInlineSystemRole1367Expr }

def irNcChannelNextState1367Expr : U64Expr :=
  .ite (.eq (.var "tok") (.lit ncTekkenTokThink1367))
    (.lit ncChReasoning1367)
    (.ite (.eq (.var "tok") (.lit ncTekkenTokThinkEnd1367))
      (.lit ncChVisible1367)
      (.ite
        (.and (.var "tools_active")
          (.and (.lt (.lit 0) (.var "tok_tool_calls"))
            (.eq (.var "tok") (.var "tok_tool_calls"))))
        (.lit ncChToolName1367)
        (.ite
          (.and (.eq (.var "cur_state") (.lit ncChToolName1367))
            (.and (.lt (.lit 0) (.var "tok_args"))
              (.eq (.var "tok") (.var "tok_args"))))
          (.lit ncChToolArgs1367)
          (.var "cur_state"))))

def irNcChannelNextState1367Fn : FnDecl :=
  { name := "nc_channel_next_state_1367_ir"
    doc := "SSOT #1367: token-ID-only Tekken v15 channel state transition (0=Visible, 1=Reasoning, 2=ToolName, 3=ToolArgs), immune to ordinary BPE literal strings."
    params :=
      [ ("cur_state", .u64)
      , ("tok", .u64)
      , ("tok_tool_calls", .u64)
      , ("tok_args", .u64)
      , ("tools_active", .bool) ]
    body := .retU64 irNcChannelNextState1367Expr }

def irNcFinishReasonToolCalls1367Expr : BoolExpr :=
  .lt (.lit 0) (.var "tool_calls_count")

def irNcFinishReasonToolCalls1367Fn : FnDecl :=
  { name := "nc_finish_reason_tool_calls_1367_ir"
    doc := "SSOT #1367: select FinishReason::ToolCalls iff extracted tool_calls_json count > 0."
    params := [("tool_calls_count", .u64)]
    body := .retBool irNcFinishReasonToolCalls1367Expr }

-- ============================================================================
-- 2c. `#1368` NemoChonk Grammar Constrained GPU Argmax Short-Circuit (1 MiB -> 1 KiB)
-- ============================================================================

def ncArgmaxVocab1368 : Nat := 262144
def ncArgmaxBlockElems1368 : Nat := 1024
def ncArgmaxBlocks1368 : Nat := 256
def ncF32ExpDiv1368 : Nat := 8388608   -- 2^23
def ncF32ExpMod1368 : Nat := 256       -- 2^8

def irNcGrammarArgmaxBlockIdx1368Expr : U64Expr :=
  .div (.var "cand_id") (.lit ncArgmaxBlockElems1368)

def irNcGrammarArgmaxBlockIdx1368Fn : FnDecl :=
  { name := "nc_grammar_argmax_block_idx_1368_ir"
    doc := "SSOT #1368: map candidate token ID `cand_id` to its 1024-token `argmax_vals` block index (`cand_id >> 10`)."
    params := [("cand_id", .u64)]
    body := .retU64 irNcGrammarArgmaxBlockIdx1368Expr }

def irNcGrammarFastArgmaxOk1368Expr : BoolExpr :=
  let expExpr : U64Expr := .mod (.div (.var "val_f32_bits") (.lit ncF32ExpDiv1368)) (.lit ncF32ExpMod1368)
  .and (.lt (.var "cand_id") (.var "vocab_size"))
    (.and (.var "is_allowed")
      (.and (.le (.lit 1) expExpr) (.le expExpr (.lit 254))))

def irNcGrammarFastArgmaxOk1368Fn : FnDecl :=
  { name := "nc_grammar_fast_argmax_ok_1368_ir"
    doc := "SSOT #1368: permit 1 KiB GPU argmax short-circuit iff cand_id < vocab_size, grammar allows cand_id, and block max FP32 exponent is finite normal (1..=254, FTZ-safe)."
    params :=
      [ ("cand_id", .u64)
      , ("vocab_size", .u64)
      , ("is_allowed", .bool)
      , ("val_f32_bits", .u64) ]
    body := .retBool irNcGrammarFastArgmaxOk1368Expr }

-- ============================================================================
-- 2d. `#1381` NemoChonk Rejected Grammar GPU Masked Argmax (32 KiB H2D + 2 KiB D2H)
-- ============================================================================

def ncGrammarMaskWords1381 : Nat := 8192        -- 262144 / 32
def ncGrammarMaskBytes1381 : Nat := 32768       -- 8192 * 4
def ncGrammarPartialBytes1381 : Nat := 2048     -- 256 * 8
def ncGrammarF32NegZero1381 : Nat := 2147483648 -- 0x8000_0000
def ncGrammarF32Inf1381 : Nat := 2139095040     -- 0x7F80_0000
def ncGrammarF32NegInf1381 : Nat := 4286578688  -- 0xFF80_0000
def ncGrammarU32Max1381 : Nat := 4294967295     -- 0xFFFF_FFFF

def irNcGrammarGpuMaskedEligible1381Expr : BoolExpr :=
  .and (.eq (.var "vocab_size") (.lit ncArgmaxVocab1368))
    (.and (.eq (.var "mask_words") (.lit ncGrammarMaskWords1381))
      (.and (.le (.lit ncGrammarMaskBytes1381) (.var "mask_buf_bytes"))
        (.and (.le (.lit ncGrammarPartialBytes1381) (.var "out_buf_bytes"))
          (.and (.eq (.var "mask_ptr_mod8") (.lit 0))
            (.eq (.var "out_ptr_mod8") (.lit 0))))))

def irNcGrammarGpuMaskedEligible1381Fn : FnDecl :=
  { name := "nc_grammar_gpu_masked_eligible_1381_ir"
    doc := "SSOT #1381: allow zero-alloc GPU masked argmax (32 KiB mask + 2 KiB partial keys) iff vocab/words/scratch-size/8B-alignment all hold."
    params :=
      [ ("vocab_size", .u64)
      , ("mask_words", .u64)
      , ("mask_buf_bytes", .u64)
      , ("out_buf_bytes", .u64)
      , ("mask_ptr_mod8", .u64)
      , ("out_ptr_mod8", .u64) ]
    body := .retBool irNcGrammarGpuMaskedEligible1381Expr }

def irNcGrammarDecodeU64Key1381Expr : U64Expr :=
  .ite (.eq (.var "best_key") (.lit 0))
    (.var "eos_id")
    (.satSub (.lit ncGrammarU32Max1381) (.bitAnd (.var "best_key") (.lit ncGrammarU32Max1381)))

def irNcGrammarDecodeU64Key1381Fn : FnDecl :=
  { name := "nc_grammar_decode_u64_key_1381_ir"
    doc := "SSOT #1381: decode packed uint64 sortable-key max into winning token ID (or eos_id when key == 0)."
    params := [("best_key", .u64), ("eos_id", .u64)]
    body := .retU64 irNcGrammarDecodeU64Key1381Expr }

-- ============================================================================
-- 2e. `#1385` NemoChonk 66-Region Pinned/Batch Prefix Snapshot Layout SSOT
-- ============================================================================

def ncPrefixGdpLayers1385 : Nat := 32
def ncPrefixGdpStateBytes1385 : Nat := 786432       -- 24 * 64 * 128 * 4
def ncPrefixGdpConvBytes1385 : Nat := 202752        -- 16896 * 3 * 4
def ncPrefixLastHRawBytes1385 : Nat := 12288        -- 3072 * 4
def ncPrefixLastHNormBytes1385 : Nat := 6144        -- 3072 * 2
def ncPrefixRegionCount1385 : Nat := 66             -- 32 + 32 + 1 + 1
def ncPrefixConvBaseOffset1385 : Nat := 25165824    -- 32 * 786432
def ncPrefixLastHRawOffset1385 : Nat := 31653888    -- 25165824 + 32 * 202752
def ncPrefixLastHNormOffset1385 : Nat := 31666176   -- 31653888 + 12288
def ncPrefixTotalBytes1385 : Nat := 31672320        -- 31666176 + 6144 (30.205 MiB)

def irNcPrefixRegionOffset1385Expr : U64Expr :=
  .ite (.lt (.var "idx") (.lit ncPrefixGdpLayers1385))
    (.satMul (.var "idx") (.lit ncPrefixGdpStateBytes1385))
    (.ite (.lt (.var "idx") (.lit 64))
      (.satAdd (.lit ncPrefixConvBaseOffset1385)
        (.satMul (.satSub (.var "idx") (.lit ncPrefixGdpLayers1385)) (.lit ncPrefixGdpConvBytes1385)))
      (.ite (.eq (.var "idx") (.lit 64))
        (.lit ncPrefixLastHRawOffset1385)
        (.ite (.eq (.var "idx") (.lit 65))
          (.lit ncPrefixLastHNormOffset1385)
          (.lit ncPrefixTotalBytes1385))))

def irNcPrefixRegionOffset1385Fn : FnDecl :=
  { name := "nc_prefix_region_offset_1385_ir"
    doc := "SSOT #1385: byte offset of region `idx` (0..65) in the 31,672,320 B contiguous pinned prefix buffer."
    params := [("idx", .u64)]
    body := .retU64 irNcPrefixRegionOffset1385Expr }

def irNcPrefixRegionLen1385Expr : U64Expr :=
  .ite (.lt (.var "idx") (.lit ncPrefixGdpLayers1385))
    (.lit ncPrefixGdpStateBytes1385)
    (.ite (.lt (.var "idx") (.lit 64))
      (.lit ncPrefixGdpConvBytes1385)
      (.ite (.eq (.var "idx") (.lit 64))
        (.lit ncPrefixLastHRawBytes1385)
        (.ite (.eq (.var "idx") (.lit 65))
          (.lit ncPrefixLastHNormBytes1385)
          (.lit 0))))

def irNcPrefixRegionLen1385Fn : FnDecl :=
  { name := "nc_prefix_region_len_1385_ir"
    doc := "SSOT #1385: exact byte length of region `idx` (0..65) in NemoChonk GDP prefix snapshot."
    params := [("idx", .u64)]
    body := .retU64 irNcPrefixRegionLen1385Expr }

def irNcPrefixBatchEligible1385Expr : BoolExpr :=
  .and (.eq (.var "gdp_count") (.lit ncPrefixGdpLayers1385))
    (.and (.eq (.var "conv_count") (.lit ncPrefixGdpLayers1385))
      (.and (.eq (.var "total_bytes") (.lit ncPrefixTotalBytes1385))
        (.le (.lit ncPrefixTotalBytes1385) (.var "pinned_bytes"))))

def irNcPrefixBatchEligible1385Fn : FnDecl :=
  { name := "nc_prefix_batch_eligible_1385_ir"
    doc := "SSOT #1385: verify 32 GDP + 32 conv + 2 last_h regions fit cleanly inside the reusable 31,672,320 B PinnedHostBuf."
    params :=
      [ ("gdp_count", .u64)
      , ("conv_count", .u64)
      , ("pinned_bytes", .u64)
      , ("total_bytes", .u64) ]
    body := .retBool irNcPrefixBatchEligible1385Expr }

def irNcToolCallArgsAccept1389Expr : BoolExpr :=
  .and (.var "name_nonempty") (.var "args_valid_json_obj")

def irNcToolCallArgsAccept1389Fn : FnDecl :=
  { name := "nc_tool_call_args_accept_1389_ir"
    doc := "SSOT #1389: accept a channel tool_call into structured tool_calls_json iff name is non-empty and arguments parse as a valid JSON object (basalt#4132 self-audit)."
    params := [("name_nonempty", .bool), ("args_valid_json_obj", .bool)]
    body := .retBool irNcToolCallArgsAccept1389Expr }

def irHttpReconcileFinishReason1389Expr : U64Expr :=
  .ite (.eq (.var "raw_finish_code") (.lit 2))
    (.ite (.lt (.lit 0) (.var "valid_tool_calls_count"))
      (.lit 2)
      (.ite (.var "hit_max_tokens") (.lit 1) (.lit 0)))
    (.var "raw_finish_code")

def irHttpReconcileFinishReason1389Fn : FnDecl :=
  { name := "http_reconcile_finish_reason_1389_ir"
    doc := "SSOT #1389: reconcile HTTP finish_reason (0=Stop, 1=Length, 2=ToolCalls) so FinishReason::ToolCalls is emitted iff valid formatted tool_calls_count > 0; demotes to Length (1) when truncated at max_tokens else Stop (0)."
    params :=
      [ ("raw_finish_code", .u64)
      , ("valid_tool_calls_count", .u64)
      , ("hit_max_tokens", .bool) ]
    body := .retU64 irHttpReconcileFinishReason1389Expr }

def ncPrefixExactResendMaxNonMacro1390 : Nat := 127
def ncPrefixVocabSize1390 : Nat := 262144

def irNcPrefixExactResendEligible1390Expr : BoolExpr :=
  .and (.var "allow_exact_resend")
    (.and (.var "slot_valid_cold_completed")
      (.and (.var "exact_ids_and_gen_match")
        (.and (.var "unconstrained_greedy_both")
          (.and (.var "mtp_state_aligned")
            (.and (.lt (.lit 0) (.var "prompt_len"))
              (.and (.eq (.var "slot_pos") (.var "prompt_len"))
                (.and (.le (.var "prompt_len") (.var "lcp_live"))
                  (.and (.le (.var "prompt_len") (.var "cur_pos"))
                    (.and (.lt (.var "first_tok") (.lit ncPrefixVocabSize1390))
                      (.le (.var "prompt_len") (.var "max_det_len")))))))))))

def irNcPrefixExactResendEligible1390Fn : FnDecl :=
  { name := "nc_prefix_exact_resend_eligible_1390_ir"
    doc := "SSOT #1390: allow exact-length resend (delta=0) skipping cold prefill and re-save iff cold-originated valid pinned slot, prior clean completion, live DSA/MTP KV alignment, unconstrained greedy, in-vocab first_tok, and prompt_len <= max_det_len all hold."
    params :=
      [ ("allow_exact_resend", .bool)
      , ("slot_valid_cold_completed", .bool)
      , ("exact_ids_and_gen_match", .bool)
      , ("unconstrained_greedy_both", .bool)
      , ("mtp_state_aligned", .bool)
      , ("prompt_len", .u64)
      , ("slot_pos", .u64)
      , ("lcp_live", .u64)
      , ("cur_pos", .u64)
      , ("first_tok", .u64)
      , ("max_det_len", .u64) ]
    body := .retBool irNcPrefixExactResendEligible1390Expr }

def ncCertHeadVocab1388 : Nat := 262144
def ncCertHeadDim1388 : Nat := 3072
def ncCertHeadVTiles16_1388 : Nat := 16384
def ncCertHeadN64_1388 : Nat := 48
def ncCertHeadNb16_1388 : Nat := 192
def ncCertHeadMaxM1388 : Nat := 16
def ncCertHeadMaxSuspects1388 : Nat := 16384
def ncCertHeadTopKMax1388 : Nat := 64

def irNcCertHeadEligible1388Expr : BoolExpr :=
  .and (.var "is_bf16_or_fp8_head")
    (.and (.not (.var "force_off"))
      (.or (.var "force_on")
        (.and (.not (.var "is_offloaded"))
          (.le (.satAdd (.var "req_vram") (.var "reserve_vram")) (.var "free_vram")))))

def irNcCertHeadEligible1388Fn : FnDecl :=
  { name := "nc_cert_head_eligible_1388_ir"
    doc := "SSOT #1388: enable NemoChonk 262K NVFP4 Cauchy-Schwarz Certified LM Head iff output_weight is BF16/MXFP8 (skipping redundant NVFP4-on-NVFP4), not disabled, and VRAM budget permits (or force_on)."
    params :=
      [ ("is_bf16_or_fp8_head", .bool)
      , ("is_offloaded", .bool)
      , ("force_on", .bool)
      , ("force_off", .bool)
      , ("free_vram", .u64)
      , ("req_vram", .u64)
      , ("reserve_vram", .u64) ]
    body := .retBool irNcCertHeadEligible1388Expr }

def irNcCertHeadMinPEligible1388Expr : BoolExpr :=
  .and (.not (.var "has_penalties"))
    (.and (.not (.var "has_logit_bias"))
      (.and (.not (.var "wants_logprobs"))
        (.and (.le (.lit 1) (.var "min_p_milli"))
          (.and (.eq (.var "top_p_milli") (.lit 1000))
            (.eq (.var "top_k") (.lit 0))))))

def irNcCertHeadMinPEligible1388Fn : FnDecl :=
  { name := "nc_cert_head_minp_eligible_1388_ir"
    doc := "SSOT #1388: enable 0-ULP analytical min_p cutoff iff no penalties/logit_bias/logprobs, min_p >= 0.001 (min_p_milli >= 1), top_p == 1.0 (1000), and top_k == 0."
    params :=
      [ ("has_penalties", .bool)
      , ("has_logit_bias", .bool)
      , ("wants_logprobs", .bool)
      , ("min_p_milli", .u64)
      , ("top_p_milli", .u64)
      , ("top_k", .u64) ]
    body := .retBool irNcCertHeadMinPEligible1388Expr }

-- ============================================================================
-- 2i. `#1405` Muse-Glimmer Budget Close Bounds Guard & Inkling-2 `tools_active` Gate
-- ============================================================================

def irMgBudgetCloseFitsBounds1405Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "close_len"))
    (.and (.lt (.satAdd (.var "cur_pos") (.var "close_len")) (.var "max_ctx"))
      (.and (.lt (.satAdd (.var "emitted") (.var "close_len")) (.var "max_new"))
        (.or (.not (.var "has_basin"))
          (.lt (.satAdd (.var "basin_full_pos") (.var "close_len")) (.var "basin_gpu_full_cap")))))

def irMgBudgetCloseFitsBounds1405Fn : FnDecl :=
  { name := "mg_budget_close_fits_bounds_1405_ir"
    doc := "SSOT #1405: allow Muse-Glimmer forced reasoning-budget close_seq injection iff close_len > 0, cur_pos + close_len < max_ctx, emitted + close_len < max_new (leaving room for >=1 resumed token), and BasinKV full_pos + close_len < gpu_full_cap."
    params :=
      [ ("cur_pos", .u64)
      , ("max_ctx", .u64)
      , ("emitted", .u64)
      , ("max_new", .u64)
      , ("close_len", .u64)
      , ("has_basin", .bool)
      , ("basin_full_pos", .u64)
      , ("basin_gpu_full_cap", .u64) ]
    body := .retBool irMgBudgetCloseFitsBounds1405Expr }

def irInklingChannelEmitTargetWithTools1405Expr : U64Expr :=
  .ite (.le (.var "tok_id") (.lit inklingOrdinaryVocabMax1172))
    (.ite (.and (.eq (.var "channel") (.lit 3)) (.not (.var "tools_active")))
      (.lit 2)
      (.var "channel"))
    (.lit 0)

def irInklingChannelEmitTargetWithTools1405Fn : FnDecl :=
  { name := "inkling_channel_emit_target_with_tools_1405_ir"
    doc := "SSOT #1405: Inkling-2-Mini emitted byte target with tools_active gate; when tools_active == false, ToolCall (3) redirects to VisibleText (2) so undeclared tool_calls are never extracted."
    params :=
      [ ("channel", .u64)
      , ("tok_id", .u64)
      , ("tools_active", .bool) ]
    body := .retU64 irInklingChannelEmitTargetWithTools1405Expr }

def irInklingChannelAcceptToolOpen1405Expr : BoolExpr :=
  .and (.var "tools_active") (.eq (.var "tok_id") (.lit inklingTokContentToolJson1172))

def irInklingChannelAcceptToolOpen1405Fn : FnDecl :=
  { name := "inkling_channel_accept_tool_open_1405_ir"
    doc := "SSOT #1405: open a new tool_calls_raw buffer on TOK_CONTENT_TOOL_JSON (200_005) iff tools_active == true."
    params :=
      [ ("tok_id", .u64)
      , ("tools_active", .bool) ]
    body := .retBool irInklingChannelAcceptToolOpen1405Expr }

def irInklingChannelNextAnswerCompleteWithTools1405Expr : BoolExpr :=
  .ite
    (.or (.eq (.var "tok_id") (.lit inklingTokEndMessage1172))
      (.and (.var "tools_active") (.eq (.var "tok_id") (.lit inklingTokContentToolJson1172))))
    (.or (.var "answer_complete") (.eq (.var "channel") (.lit 2)))
    (.var "answer_complete")

def irInklingChannelNextAnswerCompleteWithTools1405Fn : FnDecl :=
  { name := "inkling_channel_next_answer_complete_with_tools_1405_ir"
    doc := "SSOT #1405: Inkling-2-Mini answer_complete transition closing VisibleText on <|end_message|>, or on <|content_invoke_tool_json|> only when tools_active == true."
    params :=
      [ ("channel", .u64)
      , ("answer_complete", .bool)
      , ("tok_id", .u64)
      , ("tools_active", .bool) ]
    body := .retBool irInklingChannelNextAnswerCompleteWithTools1405Expr }

-- ============================================================================
-- 2j. `#1406` NemoChonk Grammar-Masked 2-Row NVFP4 LM Head Warp-Skip SSOT
-- ============================================================================

def ncNvfp4MaskedGemvRowsPerCta1406 : Nat := 16
def ncNvfp4MaskedGemvRowsPerWarp1406 : Nat := 2
def ncNvfp4MaskedGemvWarpsPerCta1406 : Nat := 8
def ncNvfp4MaskedGemvTotalPairs1406 : Nat := 131072
def ncNvfp4MaskedGemvMaxPairs1406 : Nat := 65536
def ncNvfp4MaskedGemvNumCtas1406 : Nat := 16384
def ncNvfp4MaskedGemvPairBytes1406 : Nat := 3464

def irNcNvfp4MaskedGemvEligible1406Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.var "is_output_nvfp4")
      (.and (.le (.var "active_pairs") (.var "max_pairs"))
        (.and (.le (.var "max_pairs") (.lit ncNvfp4MaskedGemvTotalPairs1406))
          (.and (.eq (.var "vocab_size") (.lit ncArgmaxVocab1368))
            (.and (.eq (.var "mask_words") (.lit ncGrammarMaskWords1381))
              (.and (.le (.lit ncGrammarMaskBytes1381) (.var "mask_buf_bytes"))
                (.and (.le (.lit ncGrammarPartialBytes1381) (.var "out_buf_bytes"))
                  (.and (.eq (.var "mask_ptr_mod8") (.lit 0))
                    (.eq (.var "out_ptr_mod8") (.lit 0))))))))))

def irNcNvfp4MaskedGemvEligible1406Fn : FnDecl :=
  { name := "nc_nvfp4_masked_gemv_eligible_1406_ir"
    doc := "SSOT #1406: allow grammar-mask-aware 2-row NVFP4 LM head warp-skip iff enabled, effective output_weight is NVFP4, active_pairs <= max_pairs <= 131072, vocab=262144, mask_words=8192, and borrowed DSA scratch buffers meet size/8B alignment."
    params :=
      [ ("enabled", .bool)
      , ("is_output_nvfp4", .bool)
      , ("active_pairs", .u64)
      , ("max_pairs", .u64)
      , ("vocab_size", .u64)
      , ("mask_words", .u64)
      , ("mask_buf_bytes", .u64)
      , ("out_buf_bytes", .u64)
      , ("mask_ptr_mod8", .u64)
      , ("out_ptr_mod8", .u64) ]
    body := .retBool irNcNvfp4MaskedGemvEligible1406Expr }

def irNcNvfp4MaskedGemvWordIdx1406Expr : U64Expr :=
  .div (.var "cta") (.lit 2)

def irNcNvfp4MaskedGemvWordIdx1406Fn : FnDecl :=
  { name := "nc_nvfp4_masked_gemv_word_idx_1406_ir"
    doc := "SSOT #1406: u32 allow_words index read by CTA `cta` (16 rows/CTA -> 2 CTAs/u32 word)."
    params := [("cta", .u64)]
    body := .retU64 irNcNvfp4MaskedGemvWordIdx1406Expr }

def irNcNvfp4MaskedGemvHalfShift1406Expr : U64Expr :=
  .satMul (.mod (.var "cta") (.lit 2)) (.lit ncNvfp4MaskedGemvRowsPerCta1406)

def irNcNvfp4MaskedGemvHalfShift1406Fn : FnDecl :=
  { name := "nc_nvfp4_masked_gemv_half_shift_1406_ir"
    doc := "SSOT #1406: bit shift (0 or 16) selecting CTA `cta`'s 16-bit halfword inside allow_words[cta/2]."
    params := [("cta", .u64)]
    body := .retU64 irNcNvfp4MaskedGemvHalfShift1406Expr }

def servingHardening1275_1276Fns : List FnDecl :=
  [ irThinkTextCloseAllowed1276Fn
  , irThinkFenceToggle1276Fn
  , irThinkInlineCodeToggle1276Fn
  , irMgChannelNextStateWithBudget1275Fn
  , irMgBudgetAcceptCap1275Fn
  , irServingResponseFormatAdmit1352Fn
  , irServingToolsInjectActive1352Fn
  , irNcInlineSystemRole1367Fn
  , irNcChannelNextState1367Fn
  , irNcFinishReasonToolCalls1367Fn
  , irNcGrammarArgmaxBlockIdx1368Fn
  , irNcGrammarFastArgmaxOk1368Fn
  , irNcGrammarGpuMaskedEligible1381Fn
  , irNcGrammarDecodeU64Key1381Fn
  , irNcPrefixRegionOffset1385Fn
  , irNcPrefixRegionLen1385Fn
  , irNcPrefixBatchEligible1385Fn
  , irNcToolCallArgsAccept1389Fn
  , irHttpReconcileFinishReason1389Fn
  , irNcPrefixExactResendEligible1390Fn
  , irNcCertHeadEligible1388Fn
  , irNcCertHeadMinPEligible1388Fn
  , irMgBudgetCloseFitsBounds1405Fn
  , irInklingChannelEmitTargetWithTools1405Fn
  , irInklingChannelAcceptToolOpen1405Fn
  , irInklingChannelNextAnswerCompleteWithTools1405Fn
  , irNcNvfp4MaskedGemvEligible1406Fn
  , irNcNvfp4MaskedGemvWordIdx1406Fn
  , irNcNvfp4MaskedGemvHalfShift1406Fn ]

-- ============================================================================
-- 3. Formal Safety & Equivalence Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

theorem ir_think_text_close_blocked_when_token_id_auth_1276 (env : Env)
    (hAuth : env.boolVal "token_id_authoritative" = true) :
    evalBool env irThinkTextCloseAllowed1276Expr = false := by
  simp [irThinkTextCloseAllowed1276Expr, evalBool, hAuth]

theorem ir_think_text_close_blocked_in_fenced_code_1276 (env : Env)
    (hFence : env.boolVal "in_fenced_code" = true) :
    evalBool env irThinkTextCloseAllowed1276Expr = false := by
  simp [irThinkTextCloseAllowed1276Expr, evalBool, hFence]

theorem ir_think_text_close_blocked_in_inline_code_1276 (env : Env)
    (hInline : env.boolVal "in_inline_code" = true) :
    evalBool env irThinkTextCloseAllowed1276Expr = false := by
  simp [irThinkTextCloseAllowed1276Expr, evalBool, hInline]

theorem ir_think_text_close_allowed_outside_code_1276 (env : Env)
    (hAuth : env.boolVal "token_id_authoritative" = false)
    (hFence : env.boolVal "in_fenced_code" = false)
    (hInline : env.boolVal "in_inline_code" = false) :
    evalBool env irThinkTextCloseAllowed1276Expr = true := by
  simp [irThinkTextCloseAllowed1276Expr, evalBool, hAuth, hFence, hInline]

theorem ir_think_fence_opens_and_closes_1276 (env : Env)
    (hLen : 3 ≤ env.u64Val "run_len")
    (hBacktick : env.u64Val "run_ch" = 96) :
    evalBool env irThinkFenceToggle1276Expr =
      (if !env.boolVal "in_fenced" then true else !decide (96 = env.u64Val "fence_ch")) := by
  simp only [irThinkFenceToggle1276Expr, evalBool, evalU64, hBacktick, u64MaxNat]
  have h1 : decide (3 ≤ env.u64Val "run_len") = true := decide_eq_true hLen
  cases hf : env.boolVal "in_fenced" <;> simp [h1]

theorem ir_mg_channel_budget_closed_never_reasoning_1275 (env : Env)
    (hClosed : env.boolVal "budget_closed" = true) :
    evalU64 env irMgChannelNextStateWithBudget1275Expr ≠ mgChReasoning1236 := by
  simp [irMgChannelNextStateWithBudget1275Expr, evalU64, evalBool, hClosed,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236,
    mgTokStart1236, mgTokEom1236, mgTokMessage1236, u64MaxNat]
  repeat (split <;> try omega)

theorem ir_mg_channel_budget_open_equiv_1261 (env : Env)
    (hOpen : env.boolVal "budget_closed" = false) :
    evalU64 env irMgChannelNextStateWithBudget1275Expr =
      evalU64 env (match irMgChannelNextStateWithBare1261Fn.body with
        | .retU64 e => e | .retBool _ => .lit 0) := by
  simp [irMgChannelNextStateWithBudget1275Expr, irMgChannelNextStateWithBare1261Fn,
    evalU64, evalBool, hOpen]

theorem ir_mg_channel_budget_state_valid_1275 (env : Env)
    (hCur : env.u64Val "cur_state" ≤ mgChVisible1236) :
    evalU64 env irMgChannelNextStateWithBudget1275Expr ≤ mgChVisible1236 := by
  simp [irMgChannelNextStateWithBudget1275Expr, evalU64, evalBool,
    mgChHeader1236, mgChReasoning1236, mgChVisible1236,
    mgTokStart1236, mgTokEom1236, mgTokMessage1236, u64MaxNat] at hCur ⊢
  repeat (split <;> try omega)

theorem ir_mg_budget_accept_cap_bounded_1275 (env : Env)
    (hHas : env.boolVal "has_budget" = true)
    (hRea : env.boolVal "in_reasoning" = true) :
    evalU64 env irMgBudgetAcceptCap1275Expr ≤ env.u64Val "rem_thinking" ∧
    evalU64 env irMgBudgetAcceptCap1275Expr ≤ env.u64Val "batch_len" := by
  simp only [irMgBudgetAcceptCap1275Expr, evalU64, evalBool, hHas, hRea, Nat.min_def]
  by_cases h : env.u64Val "batch_len" ≤ env.u64Val "rem_thinking" <;> simp [h] <;> omega

theorem ir_mg_budget_accept_cap_unbounded_1275 (env : Env)
    (hNo : env.boolVal "has_budget" = false) :
    evalU64 env irMgBudgetAcceptCap1275Expr = env.u64Val "batch_len" := by
  simp [irMgBudgetAcceptCap1275Expr, evalU64, evalBool, hNo]

-- ============================================================================
-- 4. `#1352` 5-Model Serving Parity Theorems (`response_format` Fail-Closed & `req.tools`)
-- ============================================================================

theorem ir_serving_response_format_fail_closed_1352 (env : Env)
    (hRf : env.boolVal "has_response_format" = true)
    (hNoGram : env.boolVal "backend_supports_grammar" = false) :
    evalBool env irServingResponseFormatAdmit1352Expr = false := by
  simp [irServingResponseFormatAdmit1352Expr, evalBool, hRf, hNoGram]

theorem ir_serving_response_format_supported_admitted_1352 (env : Env)
    (hGram : env.boolVal "backend_supports_grammar" = true) :
    evalBool env irServingResponseFormatAdmit1352Expr = true := by
  simp [irServingResponseFormatAdmit1352Expr, evalBool, hGram]

theorem ir_serving_response_format_none_always_admitted_1352 (env : Env)
    (hNoRf : env.boolVal "has_response_format" = false) :
    evalBool env irServingResponseFormatAdmit1352Expr = true := by
  simp [irServingResponseFormatAdmit1352Expr, evalBool, hNoRf]

theorem ir_serving_tools_none_blocks_injection_1352 (env : Env)
    (hNone : env.boolVal "tool_choice_none" = true) :
    evalBool env irServingToolsInjectActive1352Expr = false := by
  simp [irServingToolsInjectActive1352Expr, evalBool, hNone]

theorem ir_serving_tools_active_when_present_and_allowed_1352 (env : Env)
    (hTools : env.boolVal "has_tools" = true)
    (hAllow : env.boolVal "tool_choice_none" = false) :
    evalBool env irServingToolsInjectActive1352Expr = true := by
  simp [irServingToolsInjectActive1352Expr, evalBool, hTools, hAllow]

-- ============================================================================
-- 5. `#1367` Mistral-5 / NemoChonk Prefix-Reuse & Tool-Call Channel Theorems
-- ============================================================================

/-- Pure leading-system partition model mirroring `TekkenTokenizer::encode_chat_turns*`:
    each turn is tagged `true` iff it is a `system`/`developer` role. Only the maximal leading
    prefix of `true` entries enters `TOK_SYS ... TOK_SYS_END`; all remaining turns stay in-place. -/
def ncLeadingSystemPrefix1367 : List Bool → List Bool
  | [] => []
  | true :: rest => true :: ncLeadingSystemPrefix1367 rest
  | false :: _ => []

/-- Prefix-Reuse Stability (`#1367` / `basalt#3995`): once any non-system turn (`false`) has
    appeared in `prior`, appending ANY suffix `extra` (including mid-conversation `system` turns
    after `role: "tool"`) leaves `ncLeadingSystemPrefix1367` strictly identical. -/
theorem nc_turn_normalization_prefix_stable_1367 (prior extra : List Bool)
    (hHasNonSys : false ∈ prior) :
    ncLeadingSystemPrefix1367 (prior ++ extra) = ncLeadingSystemPrefix1367 prior := by
  induction prior with
  | nil => simp at hHasNonSys
  | cons b rest ih =>
    cases b with
    | false =>
      simp [ncLeadingSystemPrefix1367]
    | true =>
      have hRest : false ∈ rest := by
        simpa using hHasNonSys
      simp [ncLeadingSystemPrefix1367, ih hRest]

theorem ir_nc_inline_system_role_exact_1367 (env : Env) :
    evalBool env irNcInlineSystemRole1367Expr =
      (env.boolVal "is_system_role" && env.boolVal "seen_non_system") := by
  simp [irNcInlineSystemRole1367Expr, evalBool]

/-- Token-ID Non-Interference (`#1367` / `tessera#4222`): any ordinary BPE token (`tok >= 1000`)
    never triggers a spurious channel transition when special token IDs lie in `< 1000`. -/
theorem ir_nc_channel_ordinary_bpe_no_spurious_transition_1367 (env : Env)
    (hOrd : ncTekkenNumSpecial1367 ≤ env.u64Val "tok")
    (hTc : env.u64Val "tok_tool_calls" < ncTekkenNumSpecial1367)
    (hArgs : env.u64Val "tok_args" < ncTekkenNumSpecial1367) :
    evalU64 env irNcChannelNextState1367Expr = env.u64Val "cur_state" := by
  simp only [ncTekkenNumSpecial1367] at hOrd hTc hArgs
  have h1 : env.u64Val "tok" ≠ 34 := by omega
  have h2 : env.u64Val "tok" ≠ 35 := by omega
  have h3 : env.u64Val "tok" ≠ env.u64Val "tok_tool_calls" := by omega
  have h4 : env.u64Val "tok" ≠ env.u64Val "tok_args" := by omega
  simp [irNcChannelNextState1367Expr, evalU64, evalBool, u64MaxNat,
    ncTekkenTokThink1367, ncTekkenTokThinkEnd1367, h1, h2, h3, h4]

/-- Tool-Call Entry (`#1367` / `TensorFold#11272`, `#11343`): when `tools_active = true` and
    `tok = tok_tool_calls` (distinct from `TOK_THINK`/`TOK_THINK_END`), `nc_channel_next_state_1367_ir`
    transitions deterministically to `ToolName` (`2`) from BOTH `Visible` (omitted `[THINK]`) and
    unclosed `Reasoning`. -/
theorem ir_nc_channel_tool_calls_from_visible_and_unclosed_think_1367 (env : Env)
    (hTools : env.boolVal "tools_active" = true)
    (hPos : 0 < env.u64Val "tok_tool_calls")
    (hNeThink : env.u64Val "tok_tool_calls" ≠ ncTekkenTokThink1367)
    (hNeThinkEnd : env.u64Val "tok_tool_calls" ≠ ncTekkenTokThinkEnd1367)
    (hTok : env.u64Val "tok" = env.u64Val "tok_tool_calls") :
    evalU64 env irNcChannelNextState1367Expr = ncChToolName1367 := by
  simp only [irNcChannelNextState1367Expr, evalU64, evalBool, hTools, hTok, u64MaxNat,
    ncTekkenTokThink1367, ncTekkenTokThinkEnd1367, ncChToolName1367] at hNeThink hNeThinkEnd ⊢
  have h1 : decide (env.u64Val "tok_tool_calls" = 34) = false := decide_eq_false hNeThink
  have h2 : decide (env.u64Val "tok_tool_calls" = 35) = false := decide_eq_false hNeThinkEnd
  have h3 : decide (0 < env.u64Val "tok_tool_calls") = true := decide_eq_true hPos
  simp [h1, h2, h3]

theorem ir_nc_channel_state_bounded_1367 (env : Env)
    (hCur : env.u64Val "cur_state" ≤ ncChToolArgs1367) :
    evalU64 env irNcChannelNextState1367Expr ≤ ncChToolArgs1367 := by
  simp [irNcChannelNextState1367Expr, evalU64, evalBool, u64MaxNat,
    ncChVisible1367, ncChReasoning1367, ncChToolName1367, ncChToolArgs1367] at hCur ⊢
  repeat (split <;> try omega)

theorem ir_nc_finish_reason_tool_calls_iff_nonempty_1367 (env : Env) :
    evalBool env irNcFinishReasonToolCalls1367Expr = true ↔
      0 < env.u64Val "tool_calls_count" := by
  simp [irNcFinishReasonToolCalls1367Expr, evalBool, evalU64]

-- ============================================================================
-- 6. `#1368` NemoChonk Grammar Argmax Short-Circuit Correctness & FTZ Guard Proofs
-- ============================================================================

/-- Tie-broken argmax dominance: candidate `a` beats-or-equals `b` under `(score, smallest-id)`. -/
def ncArgmaxGe1368 (score : Nat → Int) (a b : Nat) : Prop :=
  score b < score a ∨ (score a = score b ∧ a ≤ b)

/-- Subset Argmax Preservation (`#1368`): if `best < V` is the unique global tie-broken maximum
    over `[0..V)` and `allow best = true`, then `best` is also the exact tie-broken maximum over
    every allowed candidate `{i < V | allow i = true}` (independent of subset cardinality). -/
theorem nc_grammar_subset_argmax_exact_1368
    (score : Nat → Int) (allow : Nat → Bool) (V best : Nat)
    (hGlobal : ∀ i, i < V → ncArgmaxGe1368 score best i)
    (hAllowBest : allow best = true) :
    allow best = true ∧ ∀ i, i < V → allow i = true → ncArgmaxGe1368 score best i := by
  exact ⟨hAllowBest, fun i hi _ => hGlobal i hi⟩

theorem ir_nc_grammar_argmax_block_in_bounds_1368 (env : Env)
    (hCand : env.u64Val "cand_id" < ncArgmaxVocab1368) :
    evalU64 env irNcGrammarArgmaxBlockIdx1368Expr < ncArgmaxBlocks1368 := by
  simp [irNcGrammarArgmaxBlockIdx1368Expr, evalU64, u64MaxNat,
    ncArgmaxVocab1368, ncArgmaxBlockElems1368, ncArgmaxBlocks1368] at hCand ⊢
  omega

theorem ir_nc_grammar_fast_argmax_rejects_non_normal_1368 (env : Env)
    (hBadExp :
      (env.u64Val "val_f32_bits" / 8388608) % 256 = 0 ∨
      (env.u64Val "val_f32_bits" / 8388608) % 256 = 255) :
    evalBool env irNcGrammarFastArgmaxOk1368Expr = false := by
  simp [irNcGrammarFastArgmaxOk1368Expr, evalBool, evalU64, u64MaxNat,
    ncF32ExpDiv1368, ncF32ExpMod1368] at hBadExp ⊢
  rcases hBadExp with h0 | h255 <;> intro _ _ _ <;> omega

theorem ir_nc_grammar_fast_argmax_rejects_disallowed_or_oob_1368 (env : Env)
    (hFail : env.boolVal "is_allowed" = false ∨ env.u64Val "vocab_size" ≤ env.u64Val "cand_id") :
    evalBool env irNcGrammarFastArgmaxOk1368Expr = false := by
  simp [irNcGrammarFastArgmaxOk1368Expr, evalBool, evalU64]
  rcases hFail with hNo | hOob
  · simp [hNo]
  · intro hlt
    exact absurd (of_decide_eq_true hlt) (by omega)

-- ============================================================================
-- 7. `#1381` NemoChonk Integer Sortable-Key GPU Masked Argmax Proofs
-- ============================================================================

/-- Pure integer IEEE-754 f32-bit -> sortable rank mapping (`#1381`, FTZ-immune):
    - `-0.0` (`0x8000_0000`) normalizes to `+0.0` (`0x0000_0000`).
    - `NaN` (`mag > 0x7F80_0000`) and `-Inf` (`0xFF80_0000`) map to invalid rank `0`.
    - Finite negative (`0x8000_0001..=0xFF7F_FFFF`) maps to `~u = 0xFFFF_FFFF - u` (`0x0080_0000..=0x7FFF_FFFE`).
    - Non-negative (`0x0000_0000..=0x7F80_0000`, incl. `+0.0`, subnormals, `+Inf`) maps to `u + 0x8000_0000` (`0x8000_0000..=0xFF80_0000`). -/
def ncGrammarF32ToRank1381 (u : Nat) : Nat :=
  let u' := if u = ncGrammarF32NegZero1381 then 0 else u
  let mag := u' % ncGrammarF32NegZero1381
  if mag > ncGrammarF32Inf1381 ∨ u' = ncGrammarF32NegInf1381 then 0
  else if u' ≥ ncGrammarF32NegZero1381 then ncGrammarU32Max1381 - u'
  else u' + ncGrammarF32NegZero1381

/-- Packed 64-bit sortable key: `(rank << 32) | (~id)` for valid allowed candidates, `0` otherwise. -/
def ncGrammarPackKey1381 (allowed : Bool) (u id : Nat) : Nat :=
  if !allowed then 0
  else
    let r := ncGrammarF32ToRank1381 u
    if r = 0 then 0 else r * 4294967296 + (ncGrammarU32Max1381 - id)

/-- Decode packed 64-bit max key back to winning token ID (`eosId` if key = 0). -/
def ncGrammarDecodeId1381 (key eosId : Nat) : Nat :=
  if key = 0 then eosId else ncGrammarU32Max1381 - (key % 4294967296)

/-- Reduction max over a list of `Nat` keys (empty -> `0`). -/
def ncGrammarListMax1381 : List Nat → Nat
  | [] => 0
  | x :: xs => max x (ncGrammarListMax1381 xs)

theorem nc_grammar_rank_neg_zero_eq_pos_zero_1381 :
    ncGrammarF32ToRank1381 ncGrammarF32NegZero1381 = ncGrammarF32ToRank1381 0 := by
  decide

theorem nc_grammar_rank_invalid_nan_or_neginf_1381 (u : Nat) (_hu : u ≤ ncGrammarU32Max1381)
    (hBad : u % 2147483648 > ncGrammarF32Inf1381 ∨ u = ncGrammarF32NegInf1381) :
    ncGrammarF32ToRank1381 u = 0 := by
  unfold ncGrammarF32ToRank1381
  simp only [ncGrammarF32NegZero1381, ncGrammarF32Inf1381, ncGrammarF32NegInf1381,
    ncGrammarU32Max1381] at _hu hBad ⊢
  have hne0 : u ≠ 2147483648 := by omega
  simp [hne0, hBad]

theorem nc_grammar_rank_pos_when_valid_1381 (u : Nat) (hu : u ≤ ncGrammarU32Max1381)
    (hNotNan : u % 2147483648 ≤ ncGrammarF32Inf1381)
    (hNotNegInf : u ≠ ncGrammarF32NegInf1381) :
    0 < ncGrammarF32ToRank1381 u := by
  unfold ncGrammarF32ToRank1381
  simp only [ncGrammarF32NegZero1381, ncGrammarF32Inf1381, ncGrammarF32NegInf1381,
    ncGrammarU32Max1381] at hu hNotNan hNotNegInf ⊢
  by_cases h0 : u = 2147483648
  · subst h0; decide
  · simp only [h0, ↓reduceIte]
    have hnot : ¬ (u % 2147483648 > 2139095040 ∨ u = 4286578688) := by omega
    simp only [hnot, ↓reduceIte]
    split <;> omega

theorem nc_grammar_rank_strict_mono_nonneg_1381 (a b : Nat)
    (ha : a < b) (hb : b ≤ ncGrammarF32Inf1381) :
    ncGrammarF32ToRank1381 a < ncGrammarF32ToRank1381 b := by
  unfold ncGrammarF32ToRank1381
  simp only [ncGrammarF32NegZero1381, ncGrammarF32Inf1381, ncGrammarF32NegInf1381,
    ncGrammarU32Max1381] at ha hb ⊢
  have ha0 : a ≠ 2147483648 := by omega
  have hb0 : b ≠ 2147483648 := by omega
  have ha_ok : ¬ (a % 2147483648 > 2139095040 ∨ a = 4286578688) := by omega
  have hb_ok : ¬ (b % 2147483648 > 2139095040 ∨ b = 4286578688) := by omega
  have ha_ge : ¬ (a ≥ 2147483648) := by omega
  have hb_ge : ¬ (b ≥ 2147483648) := by omega
  simp [ha0, hb0, ha_ok, hb_ok, ha_ge, hb_ge]
  omega

theorem nc_grammar_rank_strict_mono_neg_1381 (a b : Nat)
    (hb_lo : ncGrammarF32NegZero1381 < b) (hba : b < a) (ha_hi : a < ncGrammarF32NegInf1381) :
    ncGrammarF32ToRank1381 a < ncGrammarF32ToRank1381 b := by
  unfold ncGrammarF32ToRank1381
  simp only [ncGrammarF32NegZero1381, ncGrammarF32Inf1381, ncGrammarF32NegInf1381,
    ncGrammarU32Max1381] at hb_lo hba ha_hi ⊢
  have ha0 : a ≠ 2147483648 := by omega
  have hb0 : b ≠ 2147483648 := by omega
  have ha_ok : ¬ (a % 2147483648 > 2139095040 ∨ a = 4286578688) := by omega
  have hb_ok : ¬ (b % 2147483648 > 2139095040 ∨ b = 4286578688) := by omega
  have ha_ge : a ≥ 2147483648 := by omega
  have hb_ge : b ≥ 2147483648 := by omega
  simp [ha0, hb0, ha_ok, hb_ok, ha_ge, hb_ge]
  omega

theorem nc_grammar_rank_neg_lt_nonneg_1381 (a b : Nat)
    (ha_lo : ncGrammarF32NegZero1381 < a) (ha_hi : a < ncGrammarF32NegInf1381)
    (hb : b ≤ ncGrammarF32Inf1381) :
    ncGrammarF32ToRank1381 a < ncGrammarF32ToRank1381 b := by
  unfold ncGrammarF32ToRank1381
  simp only [ncGrammarF32NegZero1381, ncGrammarF32Inf1381, ncGrammarF32NegInf1381,
    ncGrammarU32Max1381] at ha_lo ha_hi hb ⊢
  have ha0 : a ≠ 2147483648 := by omega
  have hb0 : b ≠ 2147483648 := by omega
  have ha_ok : ¬ (a % 2147483648 > 2139095040 ∨ a = 4286578688) := by omega
  have hb_ok : ¬ (b % 2147483648 > 2139095040 ∨ b = 4286578688) := by omega
  have ha_ge : a ≥ 2147483648 := by omega
  have hb_ge : ¬ (b ≥ 2147483648) := by omega
  simp [ha0, hb0, ha_ok, hb_ok, ha_ge, hb_ge]
  omega

theorem nc_grammar_pack_key_tiebreak_smallest_id_1381 (u id1 id2 : Nat)
    (hr : 0 < ncGrammarF32ToRank1381 u)
    (hlt : id1 < id2) (hid2 : id2 ≤ ncGrammarU32Max1381) :
    ncGrammarPackKey1381 true u id2 < ncGrammarPackKey1381 true u id1 := by
  unfold ncGrammarPackKey1381
  have hr0 : ncGrammarF32ToRank1381 u ≠ 0 := by omega
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hr0, ncGrammarU32Max1381] at hid2 ⊢
  omega

theorem nc_grammar_pack_key_score_dominates_id_1381 (u1 u2 id1 id2 : Nat)
    (hr1 : 0 < ncGrammarF32ToRank1381 u1)
    (hrlt : ncGrammarF32ToRank1381 u1 < ncGrammarF32ToRank1381 u2)
    (hid1 : id1 ≤ ncGrammarU32Max1381) (hid2 : id2 ≤ ncGrammarU32Max1381) :
    ncGrammarPackKey1381 true u1 id1 < ncGrammarPackKey1381 true u2 id2 := by
  unfold ncGrammarPackKey1381
  have h1 : ncGrammarF32ToRank1381 u1 ≠ 0 := by omega
  have h2 : ncGrammarF32ToRank1381 u2 ≠ 0 := by omega
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, h1, h2, ncGrammarU32Max1381] at hid1 hid2 ⊢
  omega

theorem nc_grammar_decode_roundtrip_1381 (u id eosId : Nat)
    (hr : 0 < ncGrammarF32ToRank1381 u) (hid : id ≤ ncGrammarU32Max1381) :
    ncGrammarDecodeId1381 (ncGrammarPackKey1381 true u id) eosId = id := by
  unfold ncGrammarPackKey1381 ncGrammarDecodeId1381
  have hr0 : ncGrammarF32ToRank1381 u ≠ 0 := by omega
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hr0, ncGrammarU32Max1381] at hid ⊢
  have hpos : ncGrammarF32ToRank1381 u * 4294967296 + (4294967295 - id) ≠ 0 := by omega
  simp only [hpos, ↓reduceIte]
  omega

theorem nc_grammar_decode_zero_returns_eos_1381 (eosId : Nat) :
    ncGrammarDecodeId1381 0 eosId = eosId := rfl

theorem nc_grammar_block_max_eq_seq_max_1381 (xs ys : List Nat) :
    max (ncGrammarListMax1381 xs) (ncGrammarListMax1381 ys) =
      ncGrammarListMax1381 (xs ++ ys) := by
  induction xs with
  | nil => simp [ncGrammarListMax1381]
  | cons a rest ih =>
    simp [ncGrammarListMax1381, ← ih, Nat.max_assoc]

theorem ir_nc_grammar_gpu_masked_eligible_bounds_1381 (env : Env)
    (hOk : evalBool env irNcGrammarGpuMaskedEligible1381Expr = true) :
    env.u64Val "vocab_size" = ncArgmaxVocab1368 ∧
    env.u64Val "mask_words" = ncGrammarMaskWords1381 ∧
    ncGrammarMaskBytes1381 ≤ env.u64Val "mask_buf_bytes" ∧
    ncGrammarPartialBytes1381 ≤ env.u64Val "out_buf_bytes" ∧
    env.u64Val "mask_ptr_mod8" = 0 ∧
    env.u64Val "out_ptr_mod8" = 0 := by
  simp [irNcGrammarGpuMaskedEligible1381Expr, evalBool, evalU64, u64MaxNat,
    ncArgmaxVocab1368, ncGrammarMaskWords1381, ncGrammarMaskBytes1381,
    ncGrammarPartialBytes1381] at hOk ⊢
  omega

theorem ir_nc_grammar_decode_u64_key_zero_eos_1381 (env : Env)
    (hZero : env.u64Val "best_key" = 0) :
    evalU64 env irNcGrammarDecodeU64Key1381Expr = env.u64Val "eos_id" := by
  simp [irNcGrammarDecodeU64Key1381Expr, evalU64, evalBool, hZero]

theorem nc_grammar_payload_reduction_gt_96pct_1381 :
    (ncGrammarMaskBytes1381 + ncGrammarPartialBytes1381) * 30 < ncArgmaxVocab1368 * 4 := by
  decide

-- ============================================================================
-- 8. `#1385` NemoChonk 66-Region Contiguous Pinned/Batch Snapshot Layout Proofs
-- ============================================================================

def ncPrefixRegionOffsetSpec1385 (idx : Nat) : Nat :=
  if idx < 32 then idx * ncPrefixGdpStateBytes1385
  else if idx < 64 then ncPrefixConvBaseOffset1385 + (idx - 32) * ncPrefixGdpConvBytes1385
  else if idx = 64 then ncPrefixLastHRawOffset1385
  else if idx = 65 then ncPrefixLastHNormOffset1385
  else ncPrefixTotalBytes1385

def ncPrefixRegionLenSpec1385 (idx : Nat) : Nat :=
  if idx < 32 then ncPrefixGdpStateBytes1385
  else if idx < 64 then ncPrefixGdpConvBytes1385
  else if idx = 64 then ncPrefixLastHRawBytes1385
  else if idx = 65 then ncPrefixLastHNormBytes1385
  else 0

theorem nc_prefix_layout_total_exact_1385 :
    32 * ncPrefixGdpStateBytes1385 + 32 * ncPrefixGdpConvBytes1385 +
      ncPrefixLastHRawBytes1385 + ncPrefixLastHNormBytes1385 = ncPrefixTotalBytes1385 := by
  decide

theorem nc_prefix_region_contiguous_1385 (i : Nat) (hi : i < ncPrefixRegionCount1385) :
    ncPrefixRegionOffsetSpec1385 i + ncPrefixRegionLenSpec1385 i =
      ncPrefixRegionOffsetSpec1385 (i + 1) := by
  unfold ncPrefixRegionOffsetSpec1385 ncPrefixRegionLenSpec1385
  simp only [ncPrefixRegionCount1385, ncPrefixGdpStateBytes1385, ncPrefixGdpConvBytes1385,
    ncPrefixLastHRawBytes1385, ncPrefixLastHNormBytes1385, ncPrefixConvBaseOffset1385,
    ncPrefixLastHRawOffset1385, ncPrefixLastHNormOffset1385, ncPrefixTotalBytes1385] at hi ⊢
  repeat (split <;> try omega)

theorem nc_prefix_region_disjoint_1385 (i j : Nat) (hij : i < j) (hj : j < ncPrefixRegionCount1385) :
    ncPrefixRegionOffsetSpec1385 i + ncPrefixRegionLenSpec1385 i ≤
      ncPrefixRegionOffsetSpec1385 j := by
  unfold ncPrefixRegionOffsetSpec1385 ncPrefixRegionLenSpec1385
  simp only [ncPrefixRegionCount1385, ncPrefixGdpStateBytes1385, ncPrefixGdpConvBytes1385,
    ncPrefixLastHRawBytes1385, ncPrefixLastHNormBytes1385, ncPrefixConvBaseOffset1385,
    ncPrefixLastHRawOffset1385, ncPrefixLastHNormOffset1385, ncPrefixTotalBytes1385] at hij hj ⊢
  repeat (split <;> try omega)

theorem nc_prefix_region_in_bounds_and_nonempty_1385 (i : Nat) (hi : i < ncPrefixRegionCount1385) :
    0 < ncPrefixRegionLenSpec1385 i ∧
    ncPrefixRegionOffsetSpec1385 i + ncPrefixRegionLenSpec1385 i ≤ ncPrefixTotalBytes1385 := by
  unfold ncPrefixRegionOffsetSpec1385 ncPrefixRegionLenSpec1385
  simp only [ncPrefixRegionCount1385, ncPrefixGdpStateBytes1385, ncPrefixGdpConvBytes1385,
    ncPrefixLastHRawBytes1385, ncPrefixLastHNormBytes1385, ncPrefixConvBaseOffset1385,
    ncPrefixLastHRawOffset1385, ncPrefixLastHNormOffset1385, ncPrefixTotalBytes1385] at hi ⊢
  repeat (split <;> try omega)

theorem nc_prefix_region_aligned_64_1385 (i : Nat) (_hi : i < ncPrefixRegionCount1385) :
    ncPrefixRegionOffsetSpec1385 i % 64 = 0 ∧ ncPrefixRegionLenSpec1385 i % 64 = 0 := by
  unfold ncPrefixRegionOffsetSpec1385 ncPrefixRegionLenSpec1385
  simp only [ncPrefixRegionCount1385, ncPrefixGdpStateBytes1385, ncPrefixGdpConvBytes1385,
    ncPrefixLastHRawBytes1385, ncPrefixLastHNormBytes1385, ncPrefixConvBaseOffset1385,
    ncPrefixLastHRawOffset1385, ncPrefixLastHNormOffset1385, ncPrefixTotalBytes1385] at _hi ⊢
  repeat (split <;> try omega)

theorem ir_nc_prefix_region_offset_exact_1385 (env : Env)
    (hi : env.u64Val "idx" < ncPrefixRegionCount1385) :
    evalU64 env irNcPrefixRegionOffset1385Expr = ncPrefixRegionOffsetSpec1385 (env.u64Val "idx") := by
  unfold ncPrefixRegionOffsetSpec1385
  simp only [irNcPrefixRegionOffset1385Expr, evalU64, evalBool, u64MaxNat, satAdd64, satMul64,
    ncPrefixRegionCount1385, ncPrefixGdpLayers1385, ncPrefixGdpStateBytes1385,
    ncPrefixGdpConvBytes1385, ncPrefixConvBaseOffset1385, ncPrefixLastHRawOffset1385,
    ncPrefixLastHNormOffset1385, ncPrefixTotalBytes1385] at hi ⊢
  by_cases h1 : env.u64Val "idx" < 32
  · simp [h1, Nat.min_def]; omega
  · by_cases h2 : env.u64Val "idx" < 64
    · simp [h1, h2, Nat.min_def]; repeat (split <;> try omega)
    · by_cases h3 : env.u64Val "idx" = 64
      · simp [h3]
      · by_cases h4 : env.u64Val "idx" = 65
        · simp [h4]
        · omega

theorem ir_nc_prefix_region_len_exact_1385 (env : Env)
    (_hi : env.u64Val "idx" < ncPrefixRegionCount1385) :
    evalU64 env irNcPrefixRegionLen1385Expr = ncPrefixRegionLenSpec1385 (env.u64Val "idx") := by
  unfold ncPrefixRegionLenSpec1385
  simp [irNcPrefixRegionLen1385Expr, evalU64, evalBool, u64MaxNat,
    ncPrefixRegionCount1385, ncPrefixGdpLayers1385, ncPrefixGdpStateBytes1385,
    ncPrefixGdpConvBytes1385, ncPrefixLastHRawBytes1385, ncPrefixLastHNormBytes1385] at _hi ⊢
  repeat (split <;> try omega)

theorem ir_nc_prefix_batch_eligible_sound_1385 (env : Env)
    (hOk : evalBool env irNcPrefixBatchEligible1385Expr = true) :
    env.u64Val "gdp_count" = ncPrefixGdpLayers1385 ∧
    env.u64Val "conv_count" = ncPrefixGdpLayers1385 ∧
    env.u64Val "total_bytes" = ncPrefixTotalBytes1385 ∧
    ncPrefixTotalBytes1385 ≤ env.u64Val "pinned_bytes" := by
  simp [irNcPrefixBatchEligible1385Expr, evalBool, evalU64, u64MaxNat,
    ncPrefixGdpLayers1385, ncPrefixTotalBytes1385] at hOk ⊢
  omega

theorem ir_nc_tool_call_args_accept_exact_1389 (env : Env) :
    evalBool env irNcToolCallArgsAccept1389Expr = true ↔
      (env.boolVal "name_nonempty" = true ∧ env.boolVal "args_valid_json_obj" = true) := by
  simp [irNcToolCallArgsAccept1389Expr, evalBool]

theorem ir_http_reconcile_finish_reason_tool_calls_iff_1389 (env : Env) :
    evalU64 env irHttpReconcileFinishReason1389Expr = 2 ↔
      (env.u64Val "raw_finish_code" = 2 ∧ 0 < env.u64Val "valid_tool_calls_count") := by
  simp only [irHttpReconcileFinishReason1389Expr, evalU64, evalBool, u64MaxNat]
  by_cases hRaw : env.u64Val "raw_finish_code" = 2
  · by_cases hCnt : 0 < env.u64Val "valid_tool_calls_count"
    · simp [hRaw, hCnt]
    · by_cases hTrunc : env.boolVal "hit_max_tokens" = true
      · simp [hRaw, hCnt, hTrunc]
      · simp [hRaw, hCnt, hTrunc]
  · simp [hRaw]

theorem ir_http_reconcile_finish_reason_demotes_empty_1389 (env : Env)
    (hRaw : env.u64Val "raw_finish_code" = 2)
    (hEmpty : env.u64Val "valid_tool_calls_count" = 0) :
    evalU64 env irHttpReconcileFinishReason1389Expr =
      if env.boolVal "hit_max_tokens" = true then 1 else 0 := by
  simp [irHttpReconcileFinishReason1389Expr, evalU64, evalBool, u64MaxNat, hRaw, hEmpty]

theorem ir_http_reconcile_finish_reason_preserves_non_tool_1389 (env : Env)
    (hNotTool : env.u64Val "raw_finish_code" ≠ 2) :
    evalU64 env irHttpReconcileFinishReason1389Expr = env.u64Val "raw_finish_code" := by
  simp [irHttpReconcileFinishReason1389Expr, evalU64, evalBool, u64MaxNat, hNotTool]

theorem ir_nc_prefix_exact_resend_sound_1390 (env : Env)
    (hOk : evalBool env irNcPrefixExactResendEligible1390Expr = true) :
    env.boolVal "allow_exact_resend" = true ∧
    env.boolVal "slot_valid_cold_completed" = true ∧
    env.boolVal "exact_ids_and_gen_match" = true ∧
    env.boolVal "unconstrained_greedy_both" = true ∧
    env.boolVal "mtp_state_aligned" = true ∧
    0 < env.u64Val "prompt_len" ∧
    env.u64Val "slot_pos" = env.u64Val "prompt_len" ∧
    env.u64Val "prompt_len" ≤ env.u64Val "lcp_live" ∧
    env.u64Val "prompt_len" ≤ env.u64Val "cur_pos" ∧
    env.u64Val "first_tok" < ncPrefixVocabSize1390 ∧
    env.u64Val "prompt_len" ≤ env.u64Val "max_det_len" := by
  simp [irNcPrefixExactResendEligible1390Expr, evalBool, evalU64, u64MaxNat,
    ncPrefixVocabSize1390] at hOk ⊢
  rcases hOk with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11⟩
  exact ⟨h1, h2, h3, h4, h5, h6, of_decide_eq_true h7, of_decide_eq_true h8,
    of_decide_eq_true h9, h10, of_decide_eq_true h11⟩

theorem ir_nc_prefix_exact_resend_rejects_empty_1390 (env : Env)
    (hEmpty : env.u64Val "prompt_len" = 0) :
    evalBool env irNcPrefixExactResendEligible1390Expr = false := by
  simp [irNcPrefixExactResendEligible1390Expr, evalBool, evalU64, u64MaxNat, hEmpty]

theorem ir_nc_prefix_exact_resend_rejects_oob_tok_1390 (env : Env)
    (hOob : ncPrefixVocabSize1390 ≤ env.u64Val "first_tok") :
    evalBool env irNcPrefixExactResendEligible1390Expr = false := by
  have hNotLt : ¬env.u64Val "first_tok" < 262144 := by
    unfold ncPrefixVocabSize1390 at hOob; omega
  simp [irNcPrefixExactResendEligible1390Expr, evalBool, evalU64, u64MaxNat,
    ncPrefixVocabSize1390, hNotLt]

theorem ir_nc_prefix_exact_resend_rejects_over_det_cap_1390 (env : Env)
    (hOver : env.u64Val "max_det_len" < env.u64Val "prompt_len") :
    evalBool env irNcPrefixExactResendEligible1390Expr = false := by
  have hNotLe : ¬env.u64Val "prompt_len" ≤ env.u64Val "max_det_len" := by omega
  simp [irNcPrefixExactResendEligible1390Expr, evalBool, evalU64, u64MaxNat, hNotLe]

theorem nc_cert_head_dims_exact_1388 :
    ncCertHeadVTiles16_1388 * 16 = ncCertHeadVocab1388 ∧
    ncCertHeadN64_1388 * 64 = ncCertHeadDim1388 ∧
    ncCertHeadNb16_1388 * 16 = ncCertHeadDim1388 ∧
    ncCertHeadN64_1388 % 8 = 0 := by
  decide

theorem ir_nc_cert_head_eligible_requires_bf16_or_fp8_1388 (env : Env)
    (hNot : env.boolVal "is_bf16_or_fp8_head" = false) :
    evalBool env irNcCertHeadEligible1388Expr = false := by
  simp [irNcCertHeadEligible1388Expr, evalBool, hNot]

theorem ir_nc_cert_head_eligible_respects_force_off_1388 (env : Env)
    (hOff : env.boolVal "force_off" = true) :
    evalBool env irNcCertHeadEligible1388Expr = false := by
  simp [irNcCertHeadEligible1388Expr, evalBool, hOff]

theorem ir_nc_cert_head_minp_eligible_sound_1388 (env : Env)
    (hOk : evalBool env irNcCertHeadMinPEligible1388Expr = true) :
    env.boolVal "has_penalties" = false ∧
    env.boolVal "has_logit_bias" = false ∧
    env.boolVal "wants_logprobs" = false ∧
    1 ≤ env.u64Val "min_p_milli" ∧
    env.u64Val "top_p_milli" = 1000 ∧
    env.u64Val "top_k" = 0 := by
  simp [irNcCertHeadMinPEligible1388Expr, evalBool, evalU64, u64MaxNat] at hOk ⊢
  rcases hOk with ⟨h1, h2, h3, h4, h5, h6⟩
  exact ⟨h1, h2, h3, h4, h5, h6⟩

theorem ir_mg_budget_close_fits_bounds_sound_1405 (env : Env)
    (hOk : evalBool env irMgBudgetCloseFitsBounds1405Expr = true) :
    0 < env.u64Val "close_len" ∧
    satAdd64 (env.u64Val "cur_pos") (env.u64Val "close_len") < env.u64Val "max_ctx" ∧
    satAdd64 (env.u64Val "emitted") (env.u64Val "close_len") < env.u64Val "max_new" ∧
    (env.boolVal "has_basin" = true →
      satAdd64 (env.u64Val "basin_full_pos") (env.u64Val "close_len") <
        env.u64Val "basin_gpu_full_cap") := by
  simp [irMgBudgetCloseFitsBounds1405Expr, evalBool, evalU64] at hOk ⊢
  rcases hOk with ⟨hLen, hCtx, hNew, hBasin⟩
  refine ⟨hLen, of_decide_eq_true hCtx, of_decide_eq_true hNew, ?_⟩
  intro hHas
  simp [hHas] at hBasin
  exact of_decide_eq_true hBasin

theorem ir_mg_budget_close_rejects_ctx_overflow_1405 (env : Env)
    (hOver : env.u64Val "max_ctx" ≤ satAdd64 (env.u64Val "cur_pos") (env.u64Val "close_len")) :
    evalBool env irMgBudgetCloseFitsBounds1405Expr = false := by
  cases h : evalBool env irMgBudgetCloseFitsBounds1405Expr
  · rfl
  · have hSound := ir_mg_budget_close_fits_bounds_sound_1405 env h
    omega

theorem ir_mg_budget_close_rejects_max_new_overflow_1405 (env : Env)
    (hOver : env.u64Val "max_new" ≤ satAdd64 (env.u64Val "emitted") (env.u64Val "close_len")) :
    evalBool env irMgBudgetCloseFitsBounds1405Expr = false := by
  cases h : evalBool env irMgBudgetCloseFitsBounds1405Expr
  · rfl
  · have hSound := ir_mg_budget_close_fits_bounds_sound_1405 env h
    omega

theorem ir_mg_budget_close_rejects_basin_overflow_1405 (env : Env)
    (hBasin : env.boolVal "has_basin" = true)
    (hOver : env.u64Val "basin_gpu_full_cap" ≤ satAdd64 (env.u64Val "basin_full_pos") (env.u64Val "close_len")) :
    evalBool env irMgBudgetCloseFitsBounds1405Expr = false := by
  cases h : evalBool env irMgBudgetCloseFitsBounds1405Expr
  · rfl
  · have hSound := (ir_mg_budget_close_fits_bounds_sound_1405 env h).2.2.2 hBasin
    omega

theorem ir_inkling_emit_target_tools_false_never_toolcall_1405 (env : Env)
    (hInactive : env.boolVal "tools_active" = false) :
    evalU64 env irInklingChannelEmitTargetWithTools1405Expr ≠ 3 := by
  simp only [irInklingChannelEmitTargetWithTools1405Expr, evalU64, evalBool, hInactive,
    Bool.not_false, Bool.and_true, inklingOrdinaryVocabMax1172, u64MaxNat]
  split
  · split
    · decide
    · next hNe =>
      intro hEq
      have hDec : decide (env.u64Val "channel" = 3) = true := decide_eq_true hEq
      exact hNe hDec
  · decide

theorem ir_inkling_emit_target_tools_true_equiv_1172_1405 (env : Env)
    (hActive : env.boolVal "tools_active" = true) :
    evalU64 env irInklingChannelEmitTargetWithTools1405Expr =
      evalU64 env (match irInklingChannelEmitTarget1172Fn.body with
        | .retU64 e => e | .retBool _ => .lit 0) := by
  simp [irInklingChannelEmitTargetWithTools1405Expr, irInklingChannelEmitTarget1172Fn,
    evalU64, evalBool, hActive]

theorem ir_inkling_accept_tool_open_false_when_inactive_1405 (env : Env)
    (hInactive : env.boolVal "tools_active" = false) :
    evalBool env irInklingChannelAcceptToolOpen1405Expr = false := by
  simp [irInklingChannelAcceptToolOpen1405Expr, evalBool, hInactive]

-- ============================================================================
-- 8. `#1406` NemoChonk Grammar-Masked 2-Row NVFP4 LM Head Warp-Skip Proofs
-- ============================================================================

theorem nc_nvfp4_masked_gemv_dims_exact_1406 :
    ncNvfp4MaskedGemvNumCtas1406 * ncNvfp4MaskedGemvRowsPerCta1406 = ncArgmaxVocab1368 ∧
    ncNvfp4MaskedGemvTotalPairs1406 * ncNvfp4MaskedGemvRowsPerWarp1406 = ncArgmaxVocab1368 ∧
    ncNvfp4MaskedGemvWarpsPerCta1406 * ncNvfp4MaskedGemvRowsPerWarp1406 =
      ncNvfp4MaskedGemvRowsPerCta1406 ∧
    ncNvfp4MaskedGemvNumCtas1406 / 2 = ncGrammarMaskWords1381 := by
  decide

theorem nc_nvfp4_masked_gemv_bit_mapping_exact_1406 (tok : Nat)
    (ht : tok < ncArgmaxVocab1368) :
    let cta := tok / ncNvfp4MaskedGemvRowsPerCta1406
    let warp := (tok % ncNvfp4MaskedGemvRowsPerCta1406) / ncNvfp4MaskedGemvRowsPerWarp1406
    let sub := tok % ncNvfp4MaskedGemvRowsPerWarp1406
    cta < ncNvfp4MaskedGemvNumCtas1406 ∧
    cta / 2 = tok / 32 ∧
    cta / 2 < ncGrammarMaskWords1381 ∧
    (cta % 2) * ncNvfp4MaskedGemvRowsPerCta1406 + warp * ncNvfp4MaskedGemvRowsPerWarp1406 + sub =
      tok % 32 ∧
    (cta * ncNvfp4MaskedGemvWarpsPerCta1406 + warp) * ncNvfp4MaskedGemvRowsPerWarp1406 + sub =
      tok := by
  simp only [ncArgmaxVocab1368, ncNvfp4MaskedGemvRowsPerCta1406, ncNvfp4MaskedGemvRowsPerWarp1406,
    ncNvfp4MaskedGemvWarpsPerCta1406, ncNvfp4MaskedGemvNumCtas1406, ncGrammarMaskWords1381] at ht ⊢
  omega

theorem ir_nc_nvfp4_masked_gemv_word_in_bounds_1406 (env : Env)
    (hCta : env.u64Val "cta" < ncNvfp4MaskedGemvNumCtas1406) :
    evalU64 env irNcNvfp4MaskedGemvWordIdx1406Expr < ncGrammarMaskWords1381 := by
  simp [irNcNvfp4MaskedGemvWordIdx1406Expr, evalU64, u64MaxNat,
    ncNvfp4MaskedGemvNumCtas1406, ncGrammarMaskWords1381] at hCta ⊢
  omega

theorem ir_nc_nvfp4_masked_gemv_eligible_sound_1406 (env : Env)
    (hOk : evalBool env irNcNvfp4MaskedGemvEligible1406Expr = true) :
    env.boolVal "enabled" = true ∧
    env.boolVal "is_output_nvfp4" = true ∧
    env.u64Val "active_pairs" ≤ env.u64Val "max_pairs" ∧
    env.u64Val "max_pairs" ≤ ncNvfp4MaskedGemvTotalPairs1406 ∧
    env.u64Val "vocab_size" = ncArgmaxVocab1368 ∧
    env.u64Val "mask_words" = ncGrammarMaskWords1381 ∧
    ncGrammarMaskBytes1381 ≤ env.u64Val "mask_buf_bytes" ∧
    ncGrammarPartialBytes1381 ≤ env.u64Val "out_buf_bytes" ∧
    env.u64Val "mask_ptr_mod8" = 0 ∧
    env.u64Val "out_ptr_mod8" = 0 := by
  simp [irNcNvfp4MaskedGemvEligible1406Expr, evalBool, evalU64, u64MaxNat,
    ncNvfp4MaskedGemvTotalPairs1406, ncArgmaxVocab1368, ncGrammarMaskWords1381,
    ncGrammarMaskBytes1381, ncGrammarPartialBytes1381] at hOk ⊢
  rcases hOk with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩
  exact ⟨h1, h2, of_decide_eq_true h3, h4, h5, h6, h7, h8, h9, h10⟩

theorem ir_nc_nvfp4_masked_gemv_rejects_ineligible_1406 (env : Env)
    (hFail :
      env.boolVal "enabled" = false ∨
      env.boolVal "is_output_nvfp4" = false ∨
      env.u64Val "max_pairs" < env.u64Val "active_pairs") :
    evalBool env irNcNvfp4MaskedGemvEligible1406Expr = false := by
  cases h : evalBool env irNcNvfp4MaskedGemvEligible1406Expr
  · rfl
  · have hSound := ir_nc_nvfp4_masked_gemv_eligible_sound_1406 env h
    rcases hFail with hEn | hNv | hDense
    · simp [hEn] at hSound
    · simp [hNv] at hSound
    · omega

end LeanSonic.Proofs.ServingHardening1275_1276
