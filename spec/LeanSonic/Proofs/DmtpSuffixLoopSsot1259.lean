import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Qwen38LoopedAdapter
import LeanSonic.Proofs.Qwen4LoopedAdapter

/-!
# Self-SSOT Audit #10 (`#1259`): Qwen3.8 DMTP, SuffixDrafter, Qwen3.8/Qwen4 Looped Adapters

Single-location Lean 4 SSOT constants, `LowRustIR` runtime guards, and constructive proofs
(`0 sorry`, `0 native_decide`, `0` custom axioms) connecting:
  1. `crates/leansonic-core/src/qwen38_loop_adapter.rs` (composing with `Qwen38LoopedAdapter.lean`)
  2. `crates/leansonic-core/src/qwen4_loop.rs` (composing with `Qwen4LoopedAdapter.lean`)
  3. `crates/leansonic-core/src/qwen38_dmtp.rs` (DMTP block-diffusion drafter & ring bounds)
  4. `crates/leansonic-core/src/qwen38_suffix_drafter.rs` (SuffixDrafter, DraftPolicy, DiracSuffixScaler)
-/

namespace LeanSonic.Proofs.DmtpSuffixLoopSsot1259

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.Qwen38LoopedAdapter
open LeanSonic.Proofs.Qwen4LoopedAdapter

-- ============================================================================
-- 1. Single-Location SSOT Constants (All 4 Files = 58 Constants)
-- ============================================================================

-- 1a. Qwen3.8 Looped Adapter (`qwen38_loop_adapter.rs`)
def q38LoopCoreStart1259 : Nat := q38CoreStart            -- 16
def q38LoopCoreEnd1259 : Nat := q38CoreEnd                -- 32
def q38LoopCoreLen1259 : Nat := q38CoreLen                -- 16
def q38LoopCodaStart1259 : Nat := 32
def q38LoopCodaEnd1259 : Nat := 40
def q38LoopCodaLen1259 : Nat := q38LoopCodaEnd1259 - q38LoopCodaStart1259 -- 8
def q38LoopTotalLayers1259 : Nat := q38TotalLayers        -- 48
def q38LoopHcD1259 : Nat := 10240                         -- 4 * 2560
def q38LoopEntryRank1259 : Nat := 128
def q38LoopLoraRank1259 : Nat := 16
def q38LoopDefaultScaleStr1259 : String := "2.0"

-- 1b. Qwen4 Looped Adapter (`qwen4_loop.rs`)
def q4LoopTotalLayers1259 : Nat := q4TotalLayers          -- 40
def q4LoopCoreStart1259 : Nat := q4CoreStart              -- 12
def q4LoopCoreEnd1259 : Nat := q4CoreEnd                  -- 28
def q4LoopCoreLen1259 : Nat := q4CoreLen                  -- 16
def q4LoopHcCount1259 : Nat := 4
def q4LoopD1259 : Nat := 2048
def q4LoopHcD1259 : Nat := q4LoopHcCount1259 * q4LoopD1259 -- 8192
def q4LoopRank1259 : Nat := 128
def q4LoopPfChunkCap1259 : Nat := 512

-- 1c. Qwen3.8 DMTP Block-Diffusion Drafter (`qwen38_dmtp.rs`)
def q38DmtpBlock1259 : Nat := 8
def q38DmtpLayers1259 : Nat := 5
def q38DmtpTaps1259 : Nat := 5
def q38DmtpD1259 : Nat := 2560
def q38DmtpQ1259 : Nat := 4096
def q38DmtpKv1259 : Nat := 1024
def q38DmtpQkv1259 : Nat := q38DmtpQ1259 + 2 * q38DmtpKv1259 -- 6144
def q38DmtpFf1259 : Nat := 7680
def q38DmtpDyn1259 : Nat := 640
def q38DmtpRank1259 : Nat := 256
def q38DmtpVocab1259 : Nat := 248320
def q38DmtpMaskToken1259 : Nat := 248077
def q38DmtpWindow1259 : Nat := 2048
def q38DmtpRing1259 : Nat := q38DmtpWindow1259 + 64       -- 2112
def q38DmtpChunks1259 : Nat := 32
def q38DmtpRopeThetaStr1259 : String := "10_000.0"
def q38DmtpMaxDfProposals1259 : Nat := q38DmtpBlock1259 - 1 -- 7
def q38DmtpSkConv1259 : Nat := 10
def q38DmtpSkSel1259 : Nat := 10
def q38DmtpSkQkv1259 : Nat := 4
def q38DmtpSkGu1259 : Nat := 4
def q38DmtpSkWo1259 : Nat := 4
def q38DmtpSkDown1259 : Nat := 8
def q38DmtpSkFc1259 : Nat := 20
def q38DmtpSkCond1259 : Nat := 8
def q38DmtpHeadBlocks1259 : Nat := 880
def q38DmtpMaxCommitGraphRows1259 : Nat := 9
def q38DmtpMinVerifyBatch1259 : Nat := 16

-- 1d. Shared SuffixDrafter, DraftPolicy & DiracSuffixScaler (`qwen38_suffix_drafter.rs`)
def suffixMaxDraft1259 : Nat := 15
def suffixMaxMatch1259 : Nat := 32
def suffixTiers1259 : Nat := 4
def suffixConfBuckets1259 : Nat := 8
def suffixAlphaStr1259 : String := "0.14"
def suffixProbeBudgetStr1259 : String := "0.004"
def suffixProbeCooldown1259 : Nat := 8
def suffixDefaultStreakThresh1259 : Nat := 2
def suffixHighMMin1259 : Nat := 64
def suffixHighMMax1259 : Nat := 160
def suffixColdProbeMax1259 : Nat := suffixMaxDraft1259    -- 15

-- ============================================================================
-- 2. LowRustIR Executable Runtime Guards (`generated_low_ir.rs`)
-- ============================================================================

-- 2a. Qwen3.8 Looped Adapter IR
def irQ38LoopStepCount1259Fn : FnDecl :=
  { name := "q38_loop_step_count_1259_ir"
    doc := "SSOT #1259: Qwen3.8 looped adapter effective step count (48 for T<=1, 64 for T>=2)."
    params := [("passes", .u64)]
    body := .retU64 (.ite (.le (.var "passes") (.lit 1))
                      (.lit q38LoopTotalLayers1259)
                      (.lit (q38LoopTotalLayers1259 + q38LoopCoreLen1259))) }

def irQ38LoopPhysicalLayer1259Fn : FnDecl :=
  { name := "q38_loop_physical_layer_1259_ir"
    doc := "SSOT #1259: Qwen3.8 physical layer index (`0..47`) at schedule step `s`."
    params := [("passes", .u64), ("step", .u64)]
    body := .retU64
      (.ite (.le (.var "passes") (.lit 1))
        (.var "step")
        (.ite (.lt (.var "step") (.lit q38LoopCoreEnd1259))
          (.var "step")
          (.ite (.lt (.var "step") (.lit q38LoopTotalLayers1259))
            (.satAdd (.lit q38LoopCoreStart1259) (.satSub (.var "step") (.lit q38LoopCoreEnd1259)))
            (.satSub (.var "step") (.lit q38LoopCoreLen1259))))) }

def irQ38LoopStateSlot1259Fn : FnDecl :=
  { name := "q38_loop_state_slot_1259_ir"
    doc := "SSOT #1259: Disjoint Qwen3.8 KV/GDN state slot (`0..63`) at schedule step `s`."
    params := [("passes", .u64), ("step", .u64)]
    body := .retU64
      (.ite (.le (.var "passes") (.lit 1))
        (.var "step")
        (.ite (.lt (.var "step") (.lit q38LoopCoreEnd1259))
          (.var "step")
          (.ite (.lt (.var "step") (.lit q38LoopTotalLayers1259))
            (.satAdd (.lit q38LoopTotalLayers1259) (.satSub (.var "step") (.lit q38LoopCoreEnd1259)))
            (.satSub (.var "step") (.lit q38LoopCoreLen1259))))) }

def irQ38LoopMirrorSlotValid1259Fn : FnDecl :=
  { name := "q38_loop_mirror_slot_valid_1259_ir"
    doc := "SSOT #1259: true iff `slot ∈ [48, 64)` is a Pass-1 mirrored core slot."
    params := [("slot", .u64)]
    body := .retBool (.and (.le (.lit q38LoopTotalLayers1259) (.var "slot"))
                           (.lt (.var "slot") (.lit (q38LoopTotalLayers1259 + q38LoopCoreLen1259)))) }

def irQ38LoopMirrorSrcSlot1259Fn : FnDecl :=
  { name := "q38_loop_mirror_src_slot_1259_ir"
    doc := "SSOT #1259: maps Pass-1 slot `48..63` to mirrored Pass-0 source slot `16..31`."
    params := [("slot", .u64)]
    body := .retU64 (.satSub (.var "slot") (.lit q38LoopCoreEnd1259)) }

def irQ38LoopCodaActive1259Fn : FnDecl :=
  { name := "q38_loop_coda_active_1259_ir"
    doc := "SSOT #1259: true iff physical layer lies in Coda `[32, 40)`."
    params := [("layer", .u64)]
    body := .retBool (.and (.le (.lit q38LoopCodaStart1259) (.var "layer"))
                           (.lt (.var "layer") (.lit q38LoopCodaEnd1259))) }

def irQ38LoopIsPass2_1259Fn : FnDecl :=
  { name := "q38_loop_is_pass2_1259_ir"
    doc := "SSOT #1259: true iff `passes >= 2`."
    params := [("passes", .u64)]
    body := .retBool (.le (.lit 2) (.var "passes")) }

def irQ38LoopResolveAuto1259Fn : FnDecl :=
  { name := "q38_loop_resolve_auto_1259_ir"
    doc := "SSOT #1259: resolves Auto/Adaptive loop passes (`2` when thinking, `1` otherwise)."
    params := [("thinking", .bool)]
    body := .retU64 (.ite (.var "thinking") (.lit 2) (.lit 1)) }

def irQ38LoopIsQsaLayer1259Fn : FnDecl :=
  { name := "q38_loop_is_qsa_layer_1259_ir"
    doc := "SSOT #1259: true iff physical Qwen3.8 layer is a full-attention QSA layer `(layer + 1) % 4 == 0`."
    params := [("layer", .u64)]
    body := .retBool (.eq (.mod (.satAdd (.var "layer") (.lit 1)) (.lit 4)) (.lit 0)) }

def irQ38LoopScratchSufficient1259Fn : FnDecl :=
  { name := "q38_loop_scratch_sufficient_1259_ir"
    doc := "SSOT #1259: true iff allocated scratch rows cover requested batch rows."
    params := [("rows", .u64), ("scratch_rows", .u64)]
    body := .retBool (.le (.var "rows") (.var "scratch_rows")) }

def irQ38LoopLoraDeltaLenValid1259Fn : FnDecl :=
  { name := "q38_loop_lora_delta_len_valid_1259_ir"
    doc := "SSOT #1259: true iff both pass_delta and rem_delta have at least `Q38_LOOP_LORA_RANK` (16) elements."
    params := [("pd_len", .u64), ("rd_len", .u64)]
    body := .retBool (.and (.le (.lit q38LoopLoraRank1259) (.var "pd_len"))
                           (.le (.lit q38LoopLoraRank1259) (.var "rd_len"))) }

def irQ38LoopCopyTokensActive1259Fn : FnDecl :=
  { name := "q38_loop_copy_tokens_active_1259_ir"
    doc := "SSOT #1259: true iff Pass-1 QSA KV resize has `copy_tokens > 0` to preserve."
    params := [("copy_tokens", .u64)]
    body := .retBool (.lt (.lit 0) (.var "copy_tokens")) }

def irQ38LoopCopyBlocksActive1259Fn : FnDecl :=
  { name := "q38_loop_copy_blocks_active_1259_ir"
    doc := "SSOT #1259: true iff Pass-1 QSA indexer resize has `copy_blocks > 0` to preserve."
    params := [("copy_blocks", .u64)]
    body := .retBool (.lt (.lit 0) (.var "copy_blocks")) }

-- 2b. Qwen4 Looped Adapter IR
def irQ4LoopStepCount1259Fn : FnDecl :=
  { name := "q4_loop_step_count_1259_ir"
    doc := "SSOT #1259: Qwen4 looped adapter step count (`40`, `56`, or `72`)."
    params := [("passes", .u64)]
    body := .retU64 (.ite (.le (.var "passes") (.lit 1))
                      (.lit 40)
                      (.ite (.le (.var "passes") (.lit 2)) (.lit 56) (.lit 72))) }

def irQ4LoopPhysicalLayer1259Fn : FnDecl :=
  { name := "q4_loop_physical_layer_1259_ir"
    doc := "SSOT #1259: Qwen4 physical layer index (`0..39`) at schedule step `s`."
    params := [("passes", .u64), ("step", .u64)]
    body := .retU64
      (.ite (.le (.var "passes") (.lit 1))
        (.var "step")
        (.ite (.le (.var "passes") (.lit 2))
          (.ite (.lt (.var "step") (.lit 28))
            (.var "step")
            (.ite (.lt (.var "step") (.lit 44))
              (.satAdd (.lit 12) (.satSub (.var "step") (.lit 28)))
              (.satSub (.var "step") (.lit 16))))
          (.ite (.lt (.var "step") (.lit 28))
            (.var "step")
            (.ite (.lt (.var "step") (.lit 44))
              (.satAdd (.lit 12) (.satSub (.var "step") (.lit 28)))
              (.ite (.lt (.var "step") (.lit 60))
                (.satAdd (.lit 12) (.satSub (.var "step") (.lit 44)))
                (.satSub (.var "step") (.lit 32))))))) }

def irQ4LoopStateSlot1259Fn : FnDecl :=
  { name := "q4_loop_state_slot_1259_ir"
    doc := "SSOT #1259: Disjoint Qwen4 GDN/QSA state slot (`0..71`) at schedule step `s`."
    params := [("passes", .u64), ("step", .u64)]
    body := .retU64
      (.ite (.le (.var "passes") (.lit 1))
        (.var "step")
        (.ite (.le (.var "passes") (.lit 2))
          (.ite (.lt (.var "step") (.lit 28))
            (.var "step")
            (.ite (.lt (.var "step") (.lit 44))
              (.satAdd (.lit 40) (.satSub (.var "step") (.lit 28)))
              (.satSub (.var "step") (.lit 16))))
          (.ite (.lt (.var "step") (.lit 28))
            (.var "step")
            (.ite (.lt (.var "step") (.lit 44))
              (.satAdd (.lit 40) (.satSub (.var "step") (.lit 28)))
              (.ite (.lt (.var "step") (.lit 60))
                (.satAdd (.lit 56) (.satSub (.var "step") (.lit 44)))
                (.satSub (.var "step") (.lit 32))))))) }

def irQ4LoopPassIdx1259Fn : FnDecl :=
  { name := "q4_loop_pass_idx_1259_ir"
    doc := "SSOT #1259: Qwen4 logical pass index (`0`, `1`, or `2`) for schedule step `s`."
    params := [("passes", .u64), ("step", .u64)]
    body := .retU64
      (.ite (.le (.var "passes") (.lit 1))
        (.lit 0)
        (.ite (.le (.var "passes") (.lit 2))
          (.ite (.and (.le (.lit 28) (.var "step")) (.lt (.var "step") (.lit 44))) (.lit 1) (.lit 0))
          (.ite (.and (.le (.lit 28) (.var "step")) (.lt (.var "step") (.lit 44)))
            (.lit 1)
            (.ite (.and (.le (.lit 44) (.var "step")) (.lt (.var "step") (.lit 60))) (.lit 2) (.lit 0))))) }

def irQ4LoopMixerSlot1259Fn : FnDecl :=
  { name := "q4_loop_mixer_slot_1259_ir"
    doc := "SSOT #1259: maps QSA boundary layer `[15,19,23,27]` to mixer index `0..3`, else sentinel `4`."
    params := [("layer", .u64)]
    body := .retU64
      (.ite (.eq (.var "layer") (.lit 15)) (.lit 0)
        (.ite (.eq (.var "layer") (.lit 19)) (.lit 1)
          (.ite (.eq (.var "layer") (.lit 23)) (.lit 2)
            (.ite (.eq (.var "layer") (.lit 27)) (.lit 3) (.lit 4))))) }

def irQ4LoopClampPasses1259Fn : FnDecl :=
  { name := "q4_loop_clamp_passes_1259_ir"
    doc := "SSOT #1259: clamps adapter pass count to `[2, 3]`."
    params := [("passes", .u64)]
    body := .retU64 (.min (.max (.var "passes") (.lit 2)) (.lit 3)) }

def irQ4LoopSupportsT3_1259Fn : FnDecl :=
  { name := "q4_loop_supports_t3_1259_ir"
    doc := "SSOT #1259: true iff loaded Qwen4 adapter supports `T = 3` (`num_passes >= 3`)."
    params := [("adapter_passes", .u64)]
    body := .retBool (.le (.lit 3) (.var "adapter_passes")) }

def irQ4LoopIsQsaLayer1259Fn : FnDecl :=
  { name := "q4_loop_is_qsa_layer_1259_ir"
    doc := "SSOT #1259: true iff Qwen4 physical layer is a QSA layer (`layer % 4 == 3`)."
    params := [("layer", .u64)]
    body := .retBool (.eq (.mod (.var "layer") (.lit 4)) (.lit 3)) }

def irQ4LoopHcDimValid1259Fn : FnDecl :=
  { name := "q4_loop_hc_dim_valid_1259_ir"
    doc := "SSOT #1259: true iff Qwen4 workspace tensor element count equals `Q4_LOOP_HC_D` (`8192`)."
    params := [("n_elem", .u64)]
    body := .retBool (.eq (.var "n_elem") (.lit q4LoopHcD1259)) }

def irQ4LoopKvScaleActive1259Fn : FnDecl :=
  { name := "q4_loop_kv_scale_active_1259_ir"
    doc := "SSOT #1259: true iff quantized QSA KV scales buffer is required (`kv_scale_bytes > 0`)."
    params := [("kv_scale_bytes", .u64)]
    body := .retBool (.lt (.lit 0) (.var "kv_scale_bytes")) }

def irQ4LoopExtraPassCount1259Fn : FnDecl :=
  { name := "q4_loop_extra_pass_count_1259_ir"
    doc := "SSOT #1259: number of extra Qwen4 loop passes (`num_passes.saturating_sub(1)`)."
    params := [("num_passes", .u64)]
    body := .retU64 (.satSub (.var "num_passes") (.lit 1)) }

def irQ4LoopPrefillCapNeeded1259Fn : FnDecl :=
  { name := "q4_loop_prefill_cap_needed_1259_ir"
    doc := "SSOT #1259: true iff Qwen4 prefill scratch capacity must grow (`cur_cap < need_b`)."
    params := [("cur_cap", .u64), ("need_b", .u64)]
    body := .retBool (.lt (.var "cur_cap") (.var "need_b")) }

def irQ4LoopClearBlocksActive1259Fn : FnDecl :=
  { name := "q4_loop_clear_blocks_active_1259_ir"
    doc := "SSOT #1259: true iff QSA indexer reset clears `> 0` bytes."
    params := [("clear_bytes", .u64)]
    body := .retBool (.lt (.lit 0) (.var "clear_bytes")) }

def irQ4LoopResolveAuto1259Fn : FnDecl :=
  { name := "q4_loop_resolve_auto_1259_ir"
    doc := "SSOT #1259: resolves Qwen4 Auto/Adaptive passes (`cap` when thinking, `1` otherwise)."
    params := [("thinking", .bool), ("cap", .u64)]
    body := .retU64 (.ite (.var "thinking") (.var "cap") (.lit 1)) }

def irQ4LoopKvBytes1259Fn : FnDecl :=
  { name := "q4_loop_kv_bytes_1259_ir"
    doc := "SSOT #1259: Qwen4 Pass-1/2 QSA KV cache byte size by `kv_mode` (`2=Q4`, `1=Q8`, `0=FP16`)."
    params := [("kv_mode", .u64), ("max_ctx", .u64)]
    body := .retU64
      (.ite (.eq (.var "kv_mode") (.lit 2))
        (.satMul (.var "max_ctx") (.lit 256))
        (.ite (.eq (.var "kv_mode") (.lit 1))
          (.satMul (.var "max_ctx") (.lit 512))
          (.satMul (.var "max_ctx") (.lit 1024)))) }

def irQ4LoopKvScaleBytes1259Fn : FnDecl :=
  { name := "q4_loop_kv_scale_bytes_1259_ir"
    doc := "SSOT #1259: Qwen4 Pass-1/2 QSA KV scale byte size by `kv_mode` (`2=Q4`, `1=Q8`, `0=FP16`)."
    params := [("kv_mode", .u64), ("max_ctx", .u64)]
    body := .retU64
      (.ite (.eq (.var "kv_mode") (.lit 2))
        (.satMul (.var "max_ctx") (.lit 32))
        (.ite (.eq (.var "kv_mode") (.lit 1))
          (.satMul (.var "max_ctx") (.lit 4))
          (.lit 0))) }

-- 2c. Qwen3.8 DMTP IR
def irQ38DmtpTailTapCap1259Fn : FnDecl :=
  { name := "q38_dmtp_tail_tap_cap_1259_ir"
    doc := "SSOT #1259: DMTP tail tap buffer capacity clamped to `[16, 2048]`."
    params := [("prefill_width", .u64)]
    body := .retU64 (.max (.min (.var "prefill_width") (.lit q38DmtpWindow1259))
                          (.lit q38DmtpMinVerifyBatch1259)) }

def irQ38DmtpRingEffLo1259Fn : FnDecl :=
  { name := "q38_dmtp_ring_eff_lo_1259_ir"
    doc := "SSOT #1259: active DMTP SWA ring lower bound `max(lo, ctx_end.satSub(2048))`."
    params := [("lo", .u64), ("ctx_end", .u64)]
    body := .retU64 (.max (.var "lo") (.satSub (.var "ctx_end") (.lit q38DmtpWindow1259))) }

def irQ38DmtpTailFirst1259Fn : FnDecl :=
  { name := "q38_dmtp_tail_first_1259_ir"
    doc := "SSOT #1259: first kept index intersecting `[chunk_start, chunk_end)` with tail-2048 window."
    params := [("chunk_start", .u64), ("chunk_end", .u64), ("total_end", .u64)]
    body := .retU64 (.min (.var "chunk_end")
                          (.max (.var "chunk_start") (.satSub (.var "total_end") (.lit q38DmtpWindow1259)))) }

def irQ38DmtpVerifyKCap1259Fn : FnDecl :=
  { name := "q38_dmtp_verify_k_cap_1259_ir"
    doc := "SSOT #1259: DMTP verify draft length cap `min(confs_len, min(max_k_df, 7), remaining_budget - 2)`."
    params := [("confs_len", .u64), ("max_k_df", .u64), ("remaining_budget", .u64)]
    body := .retU64 (.min (.min (.var "confs_len") (.min (.var "max_k_df") (.lit q38DmtpMaxDfProposals1259)))
                          (.satSub (.var "remaining_budget") (.lit 2))) }

def irQ38DmtpCanRunBudget1259Fn : FnDecl :=
  { name := "q38_dmtp_can_run_budget_1259_ir"
    doc := "SSOT #1259: true iff remaining token budget exceeds 2 (`remaining_budget > 2`)."
    params := [("remaining_budget", .u64)]
    body := .retBool (.lt (.lit 2) (.var "remaining_budget")) }

def irQ38DmtpClampMaxK1259Fn : FnDecl :=
  { name := "q38_dmtp_clamp_max_k_1259_ir"
    doc := "SSOT #1259: clamps DMTP `max_k_df` to `[1, 7]`."
    params := [("max_k", .u64)]
    body := .retU64 (.min (.max (.var "max_k") (.lit 1)) (.lit q38DmtpMaxDfProposals1259)) }

def irQ38DmtpShouldProbe1259Fn : FnDecl :=
  { name := "q38_dmtp_should_probe_1259_ir"
    doc := "SSOT #1259: DMTP warmup/periodic exploration probe guard."
    params := [("total_cycles", .u64), ("probe_interval", .u64)]
    body := .retBool (.or (.lt (.var "total_cycles") (.lit 2))
                          (.and (.lt (.lit 0) (.var "probe_interval"))
                                (.eq (.mod (.var "total_cycles") (.var "probe_interval")) (.lit 0)))) }

def irQ38DmtpValidVerifyWidth1259Fn : FnDecl :=
  { name := "q38_dmtp_valid_verify_width_1259_ir"
    doc := "SSOT #1259: bounds check `b_width < table_len` for DMTP verify EMA table."
    params := [("b_width", .u64), ("table_len", .u64)]
    body := .retBool (.lt (.var "b_width") (.var "table_len")) }

def irQ38DmtpUseCommitGraph1259Fn : FnDecl :=
  { name := "q38_dmtp_use_commit_graph_1259_ir"
    doc := "SSOT #1259: true iff DMTP commit row count fits cached CUDA Graph buckets (`1..=8`)."
    params := [("n_rows", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "n_rows")) (.le (.var "n_rows") (.lit q38DmtpBlock1259))) }

def irQ38DmtpTokenInVocab1259Fn : FnDecl :=
  { name := "q38_dmtp_token_in_vocab_1259_ir"
    doc := "SSOT #1259: true iff proposed DMTP token id is within `[0, Q38_DMTP_VOCAB)`."
    params := [("tid", .u64)]
    body := .retBool (.lt (.var "tid") (.lit q38DmtpVocab1259)) }

def irQ38DmtpFastAlpha1259Fn : FnDecl :=
  { name := "q38_dmtp_fast_alpha_1259_ir"
    doc := "SSOT #1259: true during DMTP warmup window (`total_cycles <= 8`) for faster EMA alpha."
    params := [("total_cycles", .u64)]
    body := .retBool (.le (.var "total_cycles") (.lit q38DmtpBlock1259)) }

def irQ38DmtpFastRateAlpha1259Fn : FnDecl :=
  { name := "q38_dmtp_fast_rate_alpha_1259_ir"
    doc := "SSOT #1259: true during first 4 valid rate observations (`samples < 4`)."
    params := [("samples", .u64)]
    body := .retBool (.lt (.var "samples") (.lit 4)) }

def irQ38DmtpReachedLimit1259Fn : FnDecl :=
  { name := "q38_dmtp_reached_limit_1259_ir"
    doc := "SSOT #1259: bounded positional EMA update count `min(accepted + 1, min(k_drafted, 8))`."
    params := [("accepted", .u64), ("k_drafted", .u64)]
    body := .retU64 (.min (.satAdd (.var "accepted") (.lit 1))
                          (.min (.var "k_drafted") (.lit q38DmtpBlock1259))) }

def irQ38DmtpRewindClamp1259Fn : FnDecl :=
  { name := "q38_dmtp_rewind_clamp_1259_ir"
    doc := "SSOT #1259: clamps DMTP ring lower bound `lo` to `min(lo, target_pos)` on rewind."
    params := [("lo", .u64), ("target_pos", .u64)]
    body := .retU64 (.min (.var "lo") (.var "target_pos")) }

def irQ38DmtpChainBudgetOk1259Fn : FnDecl :=
  { name := "q38_dmtp_chain_budget_ok_1259_ir"
    doc := "SSOT #1259: true iff remaining decode budget allows DMTP+MTP lookup chain (`rem >= 4`)."
    params := [("rem", .u64)]
    body := .retBool (.le (.lit 4) (.var "rem")) }

def irQ38DmtpHasRows1259Fn : FnDecl :=
  { name := "q38_dmtp_has_rows_1259_ir"
    doc := "SSOT #1259: true iff row/token batch count is positive (`n > 0`)."
    params := [("n", .u64)]
    body := .retBool (.lt (.lit 0) (.var "n")) }

def irQ38DmtpMoreRows1259Fn : FnDecl :=
  { name := "q38_dmtp_more_rows_1259_ir"
    doc := "SSOT #1259: true iff chunk loop offset `off < n_rows`."
    params := [("off", .u64), ("n_rows", .u64)]
    body := .retBool (.lt (.var "off") (.var "n_rows")) }

def irQ38DmtpIsSoloWidth1259Fn : FnDecl :=
  { name := "q38_dmtp_is_solo_width_1259_ir"
    doc := "SSOT #1259: true iff verify batch width `b <= 1`."
    params := [("b", .u64)]
    body := .retBool (.le (.var "b") (.lit 1)) }

def irQ38DmtpMultiAccept1259Fn : FnDecl :=
  { name := "q38_dmtp_multi_accept_1259_ir"
    doc := "SSOT #1259: true iff `accepted >= 2` (batched MTP KV catch-up)."
    params := [("accepted", .u64)]
    body := .retBool (.le (.lit 2) (.var "accepted")) }

def irQ38DmtpSingleAccept1259Fn : FnDecl :=
  { name := "q38_dmtp_single_accept_1259_ir"
    doc := "SSOT #1259: true iff `accepted == 1` (single-row MTP KV catch-up)."
    params := [("accepted", .u64)]
    body := .retBool (.eq (.var "accepted") (.lit 1)) }

def irQ38DmtpHasRollback1259Fn : FnDecl :=
  { name := "q38_dmtp_has_rollback_1259_ir"
    doc := "SSOT #1259: true iff verify rejected at least one draft (`commit_row + 1 < seq_len`)."
    params := [("commit_row", .u64), ("seq_len", .u64)]
    body := .retBool (.lt (.satAdd (.var "commit_row") (.lit 1)) (.var "seq_len")) }

-- 2d. Shared SuffixDrafter, DraftPolicy & DiracSuffixScaler IR
def irSuffixCursorInBounds1259Fn : FnDecl :=
  { name := "suffix_cursor_in_bounds_1259_ir"
    doc := "SSOT #1259: true iff `src_pos < hist_len`."
    params := [("src_pos", .u64), ("hist_len", .u64)]
    body := .retBool (.lt (.var "src_pos") (.var "hist_len")) }

def irSuffixCursorMatchValid1259Fn : FnDecl :=
  { name := "suffix_cursor_match_valid_1259_ir"
    doc := "SSOT #1259: validates stateful SuffixCursor anchor & continuation slice within `hist_len`."
    params := [("anchored", .u64), ("hist_len", .u64), ("src_pos", .u64), ("extra_len", .u64)]
    body := .retBool (.and (.eq (.var "anchored") (.var "hist_len"))
                           (.lt (.satAdd (.var "src_pos") (.var "extra_len")) (.var "hist_len"))) }

def irSuffixClampMatchLen1259Fn : FnDecl :=
  { name := "suffix_clamp_match_len_1259_ir"
    doc := "SSOT #1259: clamps matched suffix length to `MAX_MATCH` (`32`)."
    params := [("match_len", .u64)]
    body := .retU64 (.min (.var "match_len") (.lit suffixMaxMatch1259)) }

def irSuffixClampProposalLen1259Fn : FnDecl :=
  { name := "suffix_clamp_proposal_len_1259_ir"
    doc := "SSOT #1259: clamps suffix proposal length to `MAX_SUFFIX_DRAFT` (`15`)."
    params := [("max_len", .u64)]
    body := .retU64 (.min (.var "max_len") (.lit suffixMaxDraft1259)) }

def irSuffixTier1259Fn : FnDecl :=
  { name := "suffix_tier_1259_ir"
    doc := "SSOT #1259: maps suffix match length to confidence tier `0..3` (`<=4, <=7, <=15, 16+`)."
    params := [("match_len", .u64)]
    body := .retU64
      (.ite (.le (.var "match_len") (.lit 4)) (.lit 0)
        (.ite (.le (.var "match_len") (.lit 7)) (.lit 1)
          (.ite (.le (.var "match_len") (.lit 15)) (.lit 2) (.lit 3)))) }

def irSuffixStreakGatedCap1259Fn : FnDecl :=
  { name := "suffix_streak_gated_cap_1259_ir"
    doc := "SSOT #1259: streak-gated 2x suffix lookahead cap bounded by `MAX_SUFFIX_DRAFT` (`15`)."
    params := [("streak", .u64), ("thresh", .u64), ("base_cap", .u64)]
    body := .retU64
      (.min (.ite (.le (.var "thresh") (.var "streak"))
              (.satMul (.var "base_cap") (.lit 2))
              (.var "base_cap"))
            (.lit suffixMaxDraft1259)) }

def irSuffixProbeCooldownReady1259Fn : FnDecl :=
  { name := "suffix_probe_cooldown_ready_1259_ir"
    doc := "SSOT #1259: true iff probe cooldown (`8` cycles) has elapsed."
    params := [("cycles_seen", .u64), ("last_probe", .u64)]
    body := .retBool (.le (.satAdd (.var "last_probe") (.lit suffixProbeCooldown1259)) (.var "cycles_seen")) }

def irSuffixSoloGuardActive1259Fn : FnDecl :=
  { name := "suffix_solo_guard_active_1259_ir"
    doc := "SSOT #1259: true iff Solo non-regression guard is active (`cycles_seen < guard_until`)."
    params := [("cycles_seen", .u64), ("guard_until", .u64)]
    body := .retBool (.lt (.var "cycles_seen") (.var "guard_until")) }

def irSuffixDiracCap1259Fn : FnDecl :=
  { name := "suffix_dirac_cap_1259_ir"
    doc := "SSOT #1259: DiracSuffixScaler effective cap with cold-probe (`<=15`) and short-match (`<=32`) guards."
    params := [("streak", .u64), ("current_cap", .u64), ("max_cap", .u64), ("match_len", .u64)]
    body := .retU64
      (.ite (.eq (.var "streak") (.lit 0))
        (.min (.lit suffixColdProbeMax1259) (.var "max_cap"))
        (.ite (.and (.lt (.var "match_len") (.lit 8)) (.le (.var "streak") (.lit 1)))
          (.min (.min (.var "current_cap") (.var "max_cap")) (.lit 32))
          (.min (.var "current_cap") (.var "max_cap")))) }

def irSuffixDiracWarmupUpper1259Fn : FnDecl :=
  { name := "suffix_dirac_warmup_upper_1259_ir"
    doc := "SSOT #1259: upper bound `min(suffix_max + 1, chunk_cap, max_ctx, 256)` for High-M warmup buckets."
    params := [("suffix_max", .u64), ("chunk_cap", .u64), ("max_ctx", .u64)]
    body := .retU64 (.min (.min (.min (.satAdd (.var "suffix_max") (.lit 1)) (.var "chunk_cap"))
                                (.var "max_ctx"))
                          (.lit 256)) }

def irSuffixDiracFullAccept1259Fn : FnDecl :=
  { name := "suffix_dirac_full_accept_1259_ir"
    doc := "SSOT #1259: true iff every drafted token was accepted (`drafted > 0 && accepted >= drafted`)."
    params := [("drafted", .u64), ("accepted", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "drafted")) (.le (.var "drafted") (.var "accepted"))) }

def irSuffixClampVerifyB1259Fn : FnDecl :=
  { name := "suffix_clamp_verify_b_1259_ir"
    doc := "SSOT #1259: clamps verify width `B` to `[1, 16]`."
    params := [("b", .u64)]
    body := .retU64 (.min (.max (.var "b") (.lit 1)) (.lit 16)) }

def irSuffixModeDwellReady1259Fn : FnDecl :=
  { name := "suffix_mode_dwell_ready_1259_ir"
    doc := "SSOT #1259: structured-context hysteresis guard (`2` hints Prose->Structured, `4` hints Structured->Prose)."
    params := [("dwell", .u64), ("is_structured", .bool)]
    body := .retBool (.le (.ite (.var "is_structured") (.lit 4) (.lit 2)) (.var "dwell")) }

def irSuffixKeepMtpAllowed1259Fn : FnDecl :=
  { name := "suffix_keep_mtp_allowed_1259_ir"
    doc := "SSOT #1259: true iff MTP depth `k <= k_max` and Solo non-regression guard is inactive."
    params := [("k", .u64), ("k_max", .u64), ("solo_guard", .bool)]
    body := .retBool (.and (.le (.var "k") (.var "k_max")) (.not (.var "solo_guard"))) }

def irSuffixSpecGuardTrigger1259Fn : FnDecl :=
  { name := "suffix_spec_guard_trigger_1259_ir"
    doc := "SSOT #1259: true once `spec_cycles_seen >= 8` (minimum warmup before Solo guard can engage)."
    params := [("spec_cycles", .u64)]
    body := .retBool (.le (.lit 8) (.var "spec_cycles")) }

def irSuffixSoloGuardUntil1259Fn : FnDecl :=
  { name := "suffix_solo_guard_until_1259_ir"
    doc := "SSOT #1259: Solo non-regression cooldown deadline `cycles_seen + 32`."
    params := [("cycles_seen", .u64)]
    body := .retU64 (.satAdd (.var "cycles_seen") (.lit 32)) }

def irSuffixDiracClampMaxCap1259Fn : FnDecl :=
  { name := "suffix_dirac_clamp_max_cap_1259_ir"
    doc := "SSOT #1259: clamps DiracSuffixScaler `max_cap` to `[COLD_PROBE_MAX_SUFFIX (15), HIGH_M_SUFFIX_MAX (160)]`."
    params := [("max_cap", .u64)]
    body := .retU64 (.min (.max (.var "max_cap") (.lit suffixColdProbeMax1259)) (.lit suffixHighMMax1259)) }

def irSuffixDiracStepEligible1259Fn : FnDecl :=
  { name := "suffix_dirac_step_eligible_1259_ir"
    doc := "SSOT #1259: true iff ramp step `step_k` strictly advances `best_k` within `cap`."
    params := [("step_k", .u64), ("best_k", .u64), ("cap", .u64)]
    body := .retBool (.and (.lt (.var "best_k") (.var "step_k")) (.le (.var "step_k") (.var "cap"))) }

def irSuffixSpanNonempty1259Fn : FnDecl :=
  { name := "suffix_span_nonempty_1259_ir"
    doc := "SSOT #1259: true iff slice span `[start, stop)` is non-empty (`start < stop`)."
    params := [("start", .u64), ("stop", .u64)]
    body := .retBool (.lt (.var "start") (.var "stop")) }

def irSuffixNgramEndValid1259Fn : FnDecl :=
  { name := "suffix_ngram_end_valid_1259_ir"
    doc := "SSOT #1259: true iff indexed n-gram end offset lies strictly in `[order, hist_len)`."
    params := [("end_pos", .u64), ("order", .u64), ("hist_len", .u64)]
    body := .retBool (.and (.le (.var "order") (.var "end_pos")) (.lt (.var "end_pos") (.var "hist_len"))) }

def irSuffixIsSoloB1259Fn : FnDecl :=
  { name := "suffix_is_solo_b_1259_ir"
    doc := "SSOT #1259: true iff verify batch width `b == 1`."
    params := [("b", .u64)]
    body := .retBool (.eq (.var "b") (.lit 1)) }

def irSuffixIsFirstObs1259Fn : FnDecl :=
  { name := "suffix_is_first_obs_1259_ir"
    doc := "SSOT #1259: true iff observation/streak counter is zero (`cnt == 0`)."
    params := [("cnt", .u64)]
    body := .retBool (.eq (.var "cnt") (.lit 0)) }

def irSuffixFastLrWindow1259Fn : FnDecl :=
  { name := "suffix_fast_lr_window_1259_ir"
    doc := "SSOT #1259: true during fast initial SGD warmup (`obs_count < 8`)."
    params := [("obs_count", .u64)]
    body := .retBool (.lt (.var "obs_count") (.lit 8)) }

def irSuffixTierIsHigh1259Fn : FnDecl :=
  { name := "suffix_tier_is_high_1259_ir"
    doc := "SSOT #1259: true for long-match suffix tiers (`tier >= 2`)."
    params := [("tier", .u64)]
    body := .retBool (.le (.lit 2) (.var "tier")) }

def irSuffixTierIsMid1259Fn : FnDecl :=
  { name := "suffix_tier_is_mid_1259_ir"
    doc := "SSOT #1259: true for medium-match suffix tier (`tier == 1`)."
    params := [("tier", .u64)]
    body := .retBool (.eq (.var "tier") (.lit 1)) }

def irSuffixExactFullAccept1259Fn : FnDecl :=
  { name := "suffix_exact_full_accept_1259_ir"
    doc := "SSOT #1259: true iff `total_drafts > 0 && accepted == total_drafts`."
    params := [("total_drafts", .u64), ("accepted", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "total_drafts")) (.eq (.var "accepted") (.var "total_drafts"))) }

def dmtpSuffixLoopSsot1259Fns : List FnDecl :=
  [ irQ38LoopStepCount1259Fn
  , irQ38LoopPhysicalLayer1259Fn
  , irQ38LoopStateSlot1259Fn
  , irQ38LoopMirrorSlotValid1259Fn
  , irQ38LoopMirrorSrcSlot1259Fn
  , irQ38LoopCodaActive1259Fn
  , irQ38LoopIsPass2_1259Fn
  , irQ38LoopResolveAuto1259Fn
  , irQ38LoopIsQsaLayer1259Fn
  , irQ38LoopScratchSufficient1259Fn
  , irQ38LoopLoraDeltaLenValid1259Fn
  , irQ38LoopCopyTokensActive1259Fn
  , irQ38LoopCopyBlocksActive1259Fn
  , irQ4LoopStepCount1259Fn
  , irQ4LoopPhysicalLayer1259Fn
  , irQ4LoopStateSlot1259Fn
  , irQ4LoopPassIdx1259Fn
  , irQ4LoopMixerSlot1259Fn
  , irQ4LoopClampPasses1259Fn
  , irQ4LoopSupportsT3_1259Fn
  , irQ4LoopIsQsaLayer1259Fn
  , irQ4LoopHcDimValid1259Fn
  , irQ4LoopKvScaleActive1259Fn
  , irQ4LoopExtraPassCount1259Fn
  , irQ4LoopPrefillCapNeeded1259Fn
  , irQ4LoopClearBlocksActive1259Fn
  , irQ4LoopResolveAuto1259Fn
  , irQ4LoopKvBytes1259Fn
  , irQ4LoopKvScaleBytes1259Fn
  , irQ38DmtpTailTapCap1259Fn
  , irQ38DmtpRingEffLo1259Fn
  , irQ38DmtpTailFirst1259Fn
  , irQ38DmtpVerifyKCap1259Fn
  , irQ38DmtpCanRunBudget1259Fn
  , irQ38DmtpClampMaxK1259Fn
  , irQ38DmtpShouldProbe1259Fn
  , irQ38DmtpValidVerifyWidth1259Fn
  , irQ38DmtpUseCommitGraph1259Fn
  , irQ38DmtpTokenInVocab1259Fn
  , irQ38DmtpFastAlpha1259Fn
  , irQ38DmtpFastRateAlpha1259Fn
  , irQ38DmtpReachedLimit1259Fn
  , irQ38DmtpRewindClamp1259Fn
  , irQ38DmtpChainBudgetOk1259Fn
  , irQ38DmtpHasRows1259Fn
  , irQ38DmtpMoreRows1259Fn
  , irQ38DmtpIsSoloWidth1259Fn
  , irQ38DmtpMultiAccept1259Fn
  , irQ38DmtpSingleAccept1259Fn
  , irQ38DmtpHasRollback1259Fn
  , irSuffixCursorInBounds1259Fn
  , irSuffixCursorMatchValid1259Fn
  , irSuffixClampMatchLen1259Fn
  , irSuffixClampProposalLen1259Fn
  , irSuffixTier1259Fn
  , irSuffixStreakGatedCap1259Fn
  , irSuffixProbeCooldownReady1259Fn
  , irSuffixSoloGuardActive1259Fn
  , irSuffixDiracCap1259Fn
  , irSuffixDiracWarmupUpper1259Fn
  , irSuffixDiracFullAccept1259Fn
  , irSuffixClampVerifyB1259Fn
  , irSuffixModeDwellReady1259Fn
  , irSuffixKeepMtpAllowed1259Fn
  , irSuffixSpecGuardTrigger1259Fn
  , irSuffixSoloGuardUntil1259Fn
  , irSuffixDiracClampMaxCap1259Fn
  , irSuffixDiracStepEligible1259Fn
  , irSuffixSpanNonempty1259Fn
  , irSuffixNgramEndValid1259Fn
  , irSuffixIsSoloB1259Fn
  , irSuffixIsFirstObs1259Fn
  , irSuffixFastLrWindow1259Fn
  , irSuffixTierIsHigh1259Fn
  , irSuffixTierIsMid1259Fn
  , irSuffixExactFullAccept1259Fn ]

-- ============================================================================
-- 3. Constructive Equivalence & Safety Proofs (0 sorry, 0 custom axioms)
-- ============================================================================

theorem dmtp_splitk_divisibility_1259 :
    q38DmtpD1259 % (16 * q38DmtpSkConv1259) = 0 ∧
    q38DmtpD1259 % (16 * q38DmtpSkQkv1259) = 0 ∧
    q38DmtpQ1259 % (16 * q38DmtpSkWo1259) = 0 ∧
    q38DmtpFf1259 % (16 * q38DmtpSkDown1259) = 0 ∧
    (q38DmtpTaps1259 * q38DmtpD1259) % (16 * q38DmtpSkFc1259) = 0 ∧
    (2 * q38DmtpD1259) % (16 * q38DmtpSkCond1259) = 0 ∧
    q38DmtpQkv1259 = 6144 ∧ q38DmtpRing1259 = 2112 := by
  decide

theorem ir_q38_loop_matches_proof_1259 (passes step : Nat)
    (_hp : passes ≤ 2) (hs : step < 64) :
    let env : Env := { u64Val := fun k => if k == "passes" then passes else if k == "step" then step else 0
                     , boolVal := fun _ => false }
    evalU64 env (match irQ38LoopStepCount1259Fn.body with | .retU64 e => e | .retBool _ => .lit 0) =
      loopStepCount passes ∧
    evalU64 env (match irQ38LoopPhysicalLayer1259Fn.body with | .retU64 e => e | .retBool _ => .lit 0) =
      loopPhysicalLayer passes step ∧
    evalU64 env (match irQ38LoopStateSlot1259Fn.body with | .retU64 e => e | .retBool _ => .lit 0) =
      loopStateSlot passes step := by
  simp only [irQ38LoopStepCount1259Fn, irQ38LoopPhysicalLayer1259Fn, irQ38LoopStateSlot1259Fn,
    loopStepCount, loopPhysicalLayer, loopStateSlot, evalU64, evalBool,
    q38LoopTotalLayers1259, q38LoopCoreStart1259, q38LoopCoreEnd1259, q38LoopCoreLen1259,
    q38TotalLayers, q38CoreStart, q38CoreEnd, q38CoreLen,
    LeanSonic.Core.HardwareAxioms.satAdd64, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  simp only [show ("passes" == "passes") = true by decide,
             show ("step" == "passes") = false by decide,
             show ("step" == "step") = true by decide,
             Bool.false_eq_true, ite_true, ite_false]
  refine ⟨?_, ?_, ?_⟩ <;> (simp; repeat (first | split | (simp only [Nat.min_def]; split <;> omega) | omega))

theorem ir_q4_loop_matches_proof_1259 (passes step : Nat)
    (_hp : passes ≤ 3) (hs : step < 72) :
    let env : Env := { u64Val := fun k => if k == "passes" then passes else if k == "step" then step else 0
                     , boolVal := fun _ => false }
    evalU64 env (match irQ4LoopStepCount1259Fn.body with | .retU64 e => e | .retBool _ => .lit 0) =
      q4LoopStepCount passes ∧
    evalU64 env (match irQ4LoopPhysicalLayer1259Fn.body with | .retU64 e => e | .retBool _ => .lit 0) =
      q4LoopPhysicalLayer passes step ∧
    evalU64 env (match irQ4LoopStateSlot1259Fn.body with | .retU64 e => e | .retBool _ => .lit 0) =
      q4LoopStateSlot passes step := by
  simp only [irQ4LoopStepCount1259Fn, irQ4LoopPhysicalLayer1259Fn, irQ4LoopStateSlot1259Fn,
    q4LoopStepCount, q4LoopPhysicalLayer, q4LoopStateSlot, evalU64, evalBool,
    LeanSonic.Core.HardwareAxioms.satAdd64, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  simp only [show ("passes" == "passes") = true by decide,
             show ("step" == "passes") = false by decide,
             show ("step" == "step") = true by decide,
             Bool.false_eq_true, ite_true, ite_false]
  refine ⟨?_, ?_, ?_⟩ <;> (simp; repeat (first | split | (simp only [Nat.min_def]; split <;> omega) | omega))

theorem ir_q38_dmtp_verify_k_cap_bounded_1259 (env : Env) :
    evalU64 env (match irQ38DmtpVerifyKCap1259Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) ≤ q38DmtpMaxDfProposals1259 := by
  simp only [irQ38DmtpVerifyKCap1259Fn, evalU64, q38DmtpMaxDfProposals1259, q38DmtpBlock1259,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, Nat.min_def]
  repeat (first | split | omega)

theorem ir_q38_dmtp_tail_tap_cap_bounds_1259 (env : Env) :
    let cap := evalU64 env (match irQ38DmtpTailTapCap1259Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    q38DmtpMinVerifyBatch1259 ≤ cap ∧ cap ≤ q38DmtpWindow1259 := by
  simp only [irQ38DmtpTailTapCap1259Fn, evalU64, q38DmtpMinVerifyBatch1259, q38DmtpWindow1259,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, Nat.min_def, Nat.max_def]
  repeat (first | split | omega)

theorem ir_suffix_tier_bounds_1259 (env : Env) :
    evalU64 env (match irSuffixTier1259Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) < suffixTiers1259 := by
  simp only [irSuffixTier1259Fn, evalU64, evalBool, suffixTiers1259,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, Nat.min_def]
  repeat (first | split | omega)

theorem ir_suffix_streak_gated_cap_bounded_1259 (env : Env) :
    evalU64 env (match irSuffixStreakGatedCap1259Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) ≤ suffixMaxDraft1259 := by
  simp only [irSuffixStreakGatedCap1259Fn, evalU64, suffixMaxDraft1259,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, Nat.min_def]
  repeat (first | split | omega)

theorem ir_suffix_dirac_cold_probe_safe_1259 (env : Env)
    (hCold : env.u64Val "streak" = 0) :
    evalU64 env (match irSuffixDiracCap1259Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) ≤ suffixColdProbeMax1259 := by
  simp only [irSuffixDiracCap1259Fn, evalU64, evalBool, hCold,
    suffixColdProbeMax1259, suffixMaxDraft1259, LeanSonic.Core.HardwareAxioms.u64MaxNat, Nat.min_def]
  simp only [show ¬(18446744073709551615 ≤ 0) by decide,
             show ¬(18446744073709551615 ≤ 15) by decide,
             ite_false, decide_true, ite_true]
  repeat (first | split | omega)

theorem ir_q38_dmtp_reached_limit_bounded_1259 (env : Env) :
    evalU64 env (match irQ38DmtpReachedLimit1259Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) ≤ q38DmtpBlock1259 := by
  simp only [irQ38DmtpReachedLimit1259Fn, evalU64, q38DmtpBlock1259,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, Nat.min_def]
  repeat (first | split | omega)

theorem ir_suffix_dirac_max_cap_bounds_1259 (env : Env) :
    let cap := evalU64 env (match irSuffixDiracClampMaxCap1259Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0)
    suffixColdProbeMax1259 ≤ cap ∧ cap ≤ suffixHighMMax1259 := by
  simp only [irSuffixDiracClampMaxCap1259Fn, evalU64, suffixColdProbeMax1259, suffixHighMMax1259,
    suffixMaxDraft1259, LeanSonic.Core.HardwareAxioms.u64MaxNat, Nat.min_def, Nat.max_def]
  repeat (first | split | omega)

end LeanSonic.Proofs.DmtpSuffixLoopSsot1259
