/-
  LeanSonic — Muse-Glimmer 1.5 30B NVFP4 + DFlash2 Formal Specification
  =====================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms)
  governing `crates/leansonic-core/src/muse_glimmer_gpu/` and
  `kernels/muse_glimmer_sm120.cu`:
    1. 52-layer 3:1 hybrid attention schedule (`39` SWA + `13` Global NoPE).
    2. GQA 16:1 geometry (`32` Q heads, `2` KV heads, `head_dim = 128`).
    3. ModelOpt NVFP4 (`group_size = 16`, E2M1 packed + F8_E4M3 block scale)
       alignment and exact byte/scale dimensions for every projection,
       `embed_tokens`, and `lm_head`.
    4. Fixed-memory SWA ring capacity (`2112` = 64-aligned, `>= 2048 + 64`)
       and Global-layer KV bytes/token (`13,312` B/tok in BF16).
    5. DFlash2 assistant geometry (`5` layers, `target_layer_ids = [1,13,25,37,49]`,
       `fc` input width `5 * 6656 = 33,280`, `block_size = 16`).
    6. 32 GiB Blackwell VRAM admission bound for full resident NVFP4 text weights.
-/

namespace LeanSonic.Proofs.MuseGlimmer

-- ============================================================================
-- 1. Architectural Constants (Single Source of Truth)
-- ============================================================================

def mgHiddenSize : Nat := 6656
def mgInterSize : Nat := 19968
def mgNumLayers : Nat := 52
def mgNumHeads : Nat := 32
def mgNumKvHeads : Nat := 2
def mgHeadDim : Nat := 128
def mgVocabSize : Nat := 202048
def mgSwaWindow : Nat := 2048
def mgSwaRingCap : Nat := 2112
def mgKvAlignTokens : Nat := 64
def mgMaxBatchRows : Nat := 64
def mgNvfp4Group : Nat := 16

def mgQDim : Nat := mgNumHeads * mgHeadDim
def mgKvDim : Nat := mgNumKvHeads * mgHeadDim

-- DFlash2 Assistant constants
def mgDf2Layers : Nat := 5
def mgDf2KvHeads : Nat := 8
def mgDf2BlockSize : Nat := 16
def mgDf2SelectorRank : Nat := 256
def mgDf2SelectorTopK : Nat := 16
def mgDf2TargetLayers : List Nat := [1, 13, 25, 37, 49]

-- ============================================================================
-- 2. 3:1 Hybrid SWA / Global NoPE Schedule
-- ============================================================================

def mgIsFullAttn (layerIdx : Nat) : Bool :=
  decide (layerIdx % 4 = 3)

def mgIsSlidingAttn (layerIdx : Nat) : Bool :=
  !mgIsFullAttn layerIdx

def mgFullAttnIndex (layerIdx : Nat) : Nat :=
  layerIdx / 4

def mgSlidingAttnIndex (layerIdx : Nat) : Nat :=
  (layerIdx / 4) * 3 + (layerIdx % 4)

def mgCountFullAttn (n : Nat) : Nat :=
  (List.range n).foldl (fun acc i => if mgIsFullAttn i then acc + 1 else acc) 0

def mgCountSlidingAttn (n : Nat) : Nat :=
  (List.range n).foldl (fun acc i => if mgIsSlidingAttn i then acc + 1 else acc) 0

theorem mg_layer_full_count : mgCountFullAttn mgNumLayers = 13 := by decide

theorem mg_layer_sliding_count : mgCountSlidingAttn mgNumLayers = 39 := by decide

theorem mg_layer_partition_sum :
    mgCountFullAttn mgNumLayers + mgCountSlidingAttn mgNumLayers = mgNumLayers := by decide

theorem mg_full_attn_index_lt_13 (l : Nat) (hl : l < mgNumLayers) :
    mgFullAttnIndex l < 13 := by
  unfold mgFullAttnIndex mgNumLayers at *
  omega

theorem mg_sliding_attn_index_lt_39 (l : Nat) (hl : l < mgNumLayers)
    (hs : mgIsSlidingAttn l = true) :
    mgSlidingAttnIndex l < 39 := by
  unfold mgSlidingAttnIndex mgIsSlidingAttn mgIsFullAttn mgNumLayers at *
  have hne : l % 4 ≠ 3 := by
    intro h
    simp [h] at hs
  omega

-- ============================================================================
-- 3. GQA & NVFP4 Alignment Invariants
-- ============================================================================

theorem mg_gqa_ratio : mgNumHeads = mgNumKvHeads * 16 := by decide

theorem mg_q_kv_dims : mgQDim = 4096 ∧ mgKvDim = 256 := by decide

theorem mg_nvfp4_dims_aligned :
    0 < mgNvfp4Group →
    mgHiddenSize % mgNvfp4Group = 0 ∧
    mgInterSize % mgNvfp4Group = 0 ∧
    mgQDim % mgNvfp4Group = 0 ∧
    mgKvDim % mgNvfp4Group = 0 := by intro _; decide

theorem mg_nvfp4_packed_widths :
    0 < mgNvfp4Group →
    mgHiddenSize / 2 = 3328 ∧
    mgHiddenSize / mgNvfp4Group = 416 ∧
    mgInterSize / 2 = 9984 ∧
    mgInterSize / mgNvfp4Group = 1248 ∧
    mgQDim / 2 = 2048 ∧
    mgQDim / mgNvfp4Group = 256 := by intro _; decide

-- ============================================================================
-- 4. SWA Ring & KV Cache Sizing
-- ============================================================================

theorem mg_swa_ring_aligned : 0 < mgKvAlignTokens → mgSwaRingCap % mgKvAlignTokens = 0 := by
  intro _; decide

theorem mg_swa_ring_no_clobber : mgSwaRingCap ≥ mgSwaWindow + mgMaxBatchRows := by decide

def mgDynamicSwaRingCap (chunkCap : Nat) : Nat := mgSwaWindow + chunkCap

theorem mg_dynamic_swa_ring_no_clobber (chunkCap : Nat) :
    mgDynamicSwaRingCap chunkCap ≥ mgSwaWindow + chunkCap := by
  unfold mgDynamicSwaRingCap
  omega

theorem mg_dynamic_swa_ring_aligned (chunkCap : Nat) (hA : 0 < mgKvAlignTokens)
    (h : chunkCap % mgKvAlignTokens = 0) :
    mgDynamicSwaRingCap chunkCap % mgKvAlignTokens = 0 := by
  unfold mgDynamicSwaRingCap mgSwaWindow mgKvAlignTokens at *
  have _ := hA
  omega

/-- BF16 KV cache bytes per token across all 13 global NoPE layers (`K` + `V`). -/
def mgGlobalKvBytesPerTokBf16 : Nat :=
  13 * 2 * mgKvDim * 2

/-- Fixed BF16 KV ring bytes across all 39 SWA layers (`window + 64 = 2112`). -/
def mgSwaRingTotalBytesBf16 : Nat :=
  39 * 2 * mgSwaRingCap * mgKvDim * 2

theorem mg_global_kv_bytes_per_tok : mgGlobalKvBytesPerTokBf16 = 13312 := by decide

theorem mg_swa_ring_total_bytes_lt_90mb : mgSwaRingTotalBytesBf16 < 90 * 1024 * 1024 := by decide

-- ============================================================================
-- 5. DFlash2 Assistant Invariants
-- ============================================================================

theorem mg_df2_target_count : mgDf2TargetLayers.length = mgDf2Layers := by decide

theorem mg_df2_targets_in_bounds :
    mgDf2TargetLayers.all (fun l => decide (l < mgNumLayers)) = true := by decide

theorem mg_df2_fc_nvfp4_dims :
    0 < mgNvfp4Group →
    (mgDf2Layers * mgHiddenSize) / 2 = 16640 ∧
    (mgDf2Layers * mgHiddenSize) / mgNvfp4Group = 2080 := by intro _; decide

/-- Number of leading prefill tokens whose DFlash-2 tap captures and KV ring writes are
    guaranteed to be completely overwritten by subsequent prefill chunks before the first draft
    (`Issue #1235`): `S = floor(max(L - R, 0) / Cb) * Cb` with `R = mgSwaRingCap = 2112`. -/
def mgDf2PrefillSkipEnd (promptLen chunkCap : Nat) : Nat :=
  ((promptLen - mgSwaRingCap) / chunkCap) * chunkCap

theorem mg_df2_prefill_skip_short_zero (promptLen chunkCap : Nat)
    (h : promptLen ≤ mgSwaRingCap) :
    mgDf2PrefillSkipEnd promptLen chunkCap = 0 := by
  unfold mgDf2PrefillSkipEnd
  have hsub : promptLen - mgSwaRingCap = 0 := Nat.sub_eq_zero_of_le h
  simp [hsub]

theorem mg_df2_prefill_skip_le_tail_start (promptLen chunkCap : Nat)
    (hcb : 0 < chunkCap)
    (hL : mgSwaRingCap ≤ promptLen) :
    mgDf2PrefillSkipEnd promptLen chunkCap ≤ promptLen - mgSwaRingCap := by
  have _ := hcb
  have _ := hL
  unfold mgDf2PrefillSkipEnd
  exact Nat.div_mul_le_self (promptLen - mgSwaRingCap) chunkCap

/-- Every physical ring slot `r < mgSwaRingCap` written during `[0, promptLen)` has its final
    write at some absolute position `p ∈ [mgDf2PrefillSkipEnd promptLen chunkCap, promptLen)`. -/
theorem mg_df2_prefill_skip_preserves_last_write
    (promptLen chunkCap p : Nat)
    (hcb : 0 < chunkCap)
    (hr : 0 < mgSwaRingCap)
    (hp_lt : p < promptLen)
    (hp_last : ∀ q, q < promptLen → q % mgSwaRingCap = p % mgSwaRingCap → q ≤ p) :
    mgDf2PrefillSkipEnd promptLen chunkCap ≤ p := by
  have _ := hp_lt
  by_cases hL : mgSwaRingCap ≤ promptLen
  · have hskip := mg_df2_prefill_skip_le_tail_start promptLen chunkCap hcb hL
    exact Nat.le_of_not_lt fun hlt => by
      have hp_lt_sub : p < promptLen - mgSwaRingCap := by omega
      have hq_lt : p + mgSwaRingCap < promptLen := by omega
      have hq_mod : (p + mgSwaRingCap) % mgSwaRingCap = p % mgSwaRingCap := by
        simp [Nat.add_mod_right]
      have hle := hp_last (p + mgSwaRingCap) hq_lt hq_mod
      omega
  · have hzero := mg_df2_prefill_skip_short_zero promptLen chunkCap (Nat.le_of_not_le hL)
    omega

-- ============================================================================
-- 6. 32 GiB Blackwell VRAM Admission Bound (Full Resident NVFP4 Text)
-- ============================================================================

/-- Exact bytes for one NVFP4 matrix `[rows, cols]` (`U8` packed + `F8_E4M3` block scales). -/
def nvfp4MatrixBytes (rows cols : Nat) : Nat :=
  rows * (cols / 2) + rows * (cols / mgNvfp4Group)

/-- Exact NVFP4 bytes for one `MuseGlimmerTextDecoderLayer` (attn + mlp). -/
def mgLayerNvfp4Bytes : Nat :=
  nvfp4MatrixBytes mgQDim mgHiddenSize +        -- q_proj
  nvfp4MatrixBytes mgKvDim mgHiddenSize +       -- k_proj
  nvfp4MatrixBytes mgKvDim mgHiddenSize +       -- v_proj
  nvfp4MatrixBytes mgQDim mgHiddenSize +        -- gate_proj (attn)
  nvfp4MatrixBytes mgHiddenSize mgQDim +        -- o_proj
  nvfp4MatrixBytes mgInterSize mgHiddenSize +   -- mlp.gate_proj
  nvfp4MatrixBytes mgInterSize mgHiddenSize +   -- mlp.up_proj
  nvfp4MatrixBytes mgHiddenSize mgInterSize     -- mlp.down_proj

/-- Total NVFP4 weight + scale bytes for all 52 layers + `embed_tokens` + `lm_head`. -/
def mgTotalTextNvfp4Bytes : Nat :=
  mgNumLayers * mgLayerNvfp4Bytes +
  nvfp4MatrixBytes mgVocabSize mgHiddenSize +   -- embed_tokens
  nvfp4MatrixBytes mgVocabSize mgHiddenSize     -- lm_head

theorem mg_text_nvfp4_fits_20gib :
    mgTotalTextNvfp4Bytes < 20 * 1024 * 1024 * 1024 := by decide

theorem mg_text_nvfp4_fits_16gib :
    mgTotalTextNvfp4Bytes < 16 * 1024 * 1024 * 1024 := by decide

end LeanSonic.Proofs.MuseGlimmer
