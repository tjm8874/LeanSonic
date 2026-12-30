/-
  Issue `#1680`: Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`, `NemoChonkGpuEngine` / `NemoChonkServingBackend`)
  Multi-Slot (`C = 2..16`) Batched Serving, Per-Slot GDP/DSA Disjointness & `72 GB` Blackwell SSOT
  ==================================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Per-Slot Recurrent GDP & DSA KV Bank Disjointness (`C = 1..16`):
     - `Mistral-5-Nano` (`40` hybrid blocks) comprises `32` GDP SSM blocks (`gdp_idx ∈ 0..31`)
       and `8` DeepSeek-Sparse-Attention (`DSA`) blocks (`dsa_idx ∈ 0..7`).
     - Proves bijective flat-table indexing (`seqSlot * 32 + gdpIdx` and `seqSlot * 8 + dsaIdx`)
       so distinct `(seqSlot, layerIdx)` pairs NEVER alias in device pointer tables or VRAM.
  2. `RTX PRO 5000 72 GB` VRAM Budget & `64`-Aligned Context Clamp (`nc_multislot_ctx_cap_1680_ir`):
     - Slot `0` reuses the engine's primary `32` GDP/Conv buffers and `8` DSA KV caches (`+0 B`).
     - Each extra sequence slot (`1..15`) requires `31,653,888 B` (`30.19 MiB`) for `32` FP32
       GDP (`24 × 64 × 128 × 4 B`) + Conv (`16,896 × 3 × 4 B`) states plus `5,216 B/tok` for
       `8`-layer INT8 DSA KV + Lightning Indexer K caches (`10,240 B/tok` for BF16).
     - At `slot_max_ctx = 4,096` and `C = 16` (`15` extra INT8 slots), total extra slot memory is
       exact `795,279,360 B` (`758.44 MiB`), fitting inside `> 20 GiB` free VRAM alongside
       `48.83 GiB` `Nvfp4TrunkFp8Head` weights with `> 19 GiB` remaining headroom.
  3. Blackwell `sm_120` `64 KiB` SMEM Carveout Cliffs for `B <= 16` MoE Dedup & NVFP4 Trunk GEMV:
     - `ncMoeDedupMaxGroupK1680 = 3`: `nc_moe_nvfp4_w2_dedup_b16_1680` stages at most `3 × 8,192 B = 24,576 B`
       user SMEM (`<= 31,744 B`, `2 × (24,576 + 1,024) = 51,200 B <= 65,536 B` -> **`2 CTAs/SM`** with
       full `64 KiB` L1 cache; `4 × 8,192 = 32,768 B > 31,744 B` would drop to `1 CTA/SM`).
     - `ncNvfp4B16SmemTileSb1680 = 32`: `nc_nvfp4_gemv_b16_1680` stages `16 × 32 × 32 B = 16,384 B`
       conflict-free SMEM (`<= 20,821 B`, `3 × (16,384 + 1,024) = 52,224 B <= 65,536 B` -> **`3 CTAs/SM`**).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonkMultiSlotServing1680

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`generated_spec.rs` & `leansonic_verified.cuh`)
-- ============================================================================

abbrev ncMaxSeqSlots1680 : Nat := 16
abbrev ncGdpLayers1680 : Nat := 32
abbrev ncDsaLayers1680 : Nat := 8
abbrev ncMultiSlotDefaultCtx1680 : Nat := 4096
abbrev ncMultiSlotMinCtx1680 : Nat := 512
abbrev ncMultiSlotCtxAlign1680 : Nat := 64
abbrev ncMultiSlotLongPromptTok1680 : Nat := 512

abbrev ncMoeDedupMaxGroupK1680 : Nat := 3
abbrev ncMoeDedupMaxGroupsB16_1680 : Nat := 160
abbrev ncMoeW2SmemPerPairBytes1680 : Nat := 8192
abbrev ncMoeW2DedupB16SmemBytes1680 : Nat := ncMoeDedupMaxGroupK1680 * ncMoeW2SmemPerPairBytes1680

abbrev ncNvfp4B16SmemTileSb1680 : Nat := 32
abbrev ncNvfp4B16SmemBytes1680 : Nat := ncMaxSeqSlots1680 * ncNvfp4B16SmemTileSb1680 * 32

abbrev ncGdpConvBytesPerLayer1680 : Nat := 16896 * 3 * 4       -- 202,752 B
abbrev ncGdpStateBytesPerLayer1680 : Nat := 24 * 64 * 128 * 4  -- 786,432 B
abbrev ncGdpConvBytesPerSeq1680 : Nat :=
  ncGdpLayers1680 * (ncGdpConvBytesPerLayer1680 + ncGdpStateBytesPerLayer1680) -- 31,653,888 B

abbrev ncDsaInt8BytesPerTok1680 : Nat := ncDsaLayers1680 * (256 + 4 + 256 + 4 + 128 + 4) -- 5,216 B/tok
abbrev ncDsaBf16BytesPerTok1680 : Nat := ncDsaLayers1680 * (256 * 2 + 256 * 2 + 128 * 2) -- 10,240 B/tok
abbrev ncMultiSlotSafetyHeadroomBytes1680 : Nat := 2147483648 -- 2 GiB

-- ============================================================================
-- 2. Reference Specifications
-- ============================================================================

def ncMultiSlotClampSeqs1680 (seqs : Nat) : Nat :=
  Nat.max 1 (Nat.min seqs ncMaxSeqSlots1680)

def ncMultiSlotGdpFlatIdx1680 (seqSlot gdpIdx : Nat) : Nat :=
  seqSlot * ncGdpLayers1680 + gdpIdx

def ncMultiSlotDsaFlatIdx1680 (seqSlot dsaIdx : Nat) : Nat :=
  seqSlot * ncDsaLayers1680 + dsaIdx

def ncMultiSlotCtxCap1680
    (requestedCtx seqs : Nat) (kvInt8 : Bool) (freeVramBytes : Nat) : Nat :=
  if seqs ≤ 1 then
    requestedCtx
  else
    let extraSeqs := seqs - 1
    let fixedBytes := ncMultiSlotSafetyHeadroomBytes1680 + extraSeqs * ncGdpConvBytesPerSeq1680
    let availKvBytes := freeVramBytes - fixedBytes
    let perTokOne := if kvInt8 then ncDsaInt8BytesPerTok1680 else ncDsaBf16BytesPerTok1680
    let kvBytesPerTokAll := extraSeqs * perTokOne
    let rawMaxTok := availKvBytes / kvBytesPerTokAll
    let alignedTok := (rawMaxTok / ncMultiSlotCtxAlign1680) * ncMultiSlotCtxAlign1680
    Nat.min requestedCtx (Nat.max ncMultiSlotMinCtx1680 alignedTok)

def ncMultiSlotDeferLongPrefill1680
    (admittedLong activeNonempty : Bool) (promptLen : Nat) : Bool :=
  admittedLong && activeNonempty && (ncMultiSlotLongPromptTok1680 < promptLen)

def ncMoeUseGroupDedupB16_1680 (isOffloaded : Bool) (b : Nat) : Bool :=
  (!isOffloaded) && (5 ≤ b) && (b ≤ ncMaxSeqSlots1680)

def ncNvfp4UseB16Smem1680 (b k : Nat) : Bool :=
  (5 ≤ b) && (b ≤ ncMaxSeqSlots1680) && ((k % 256) == 0)

-- ============================================================================
-- 3. Disjointness, VRAM Budget & Blackwell SM120 Carveout Cliff Theorems
-- ============================================================================

theorem nc_per_slot_state_geometry_exact_1680 :
    ncGdpLayers1680 + ncDsaLayers1680 = 40 ∧
    ncGdpConvBytesPerSeq1680 = 31653888 ∧
    ncDsaInt8BytesPerTok1680 = 5216 ∧
    ncDsaBf16BytesPerTok1680 = 10240 := by
  decide

theorem nc_pro5000_72gb_c16_4k_vram_fit_1680 :
    let extraSeqs := ncMaxSeqSlots1680 - 1
    let extraInt8Bytes :=
      extraSeqs * (ncGdpConvBytesPerSeq1680 + ncMultiSlotDefaultCtx1680 * ncDsaInt8BytesPerTok1680)
    let extraBf16Bytes :=
      extraSeqs * (ncGdpConvBytesPerSeq1680 + ncMultiSlotDefaultCtx1680 * ncDsaBf16BytesPerTok1680)
    extraInt8Bytes = 795279360 ∧
    extraBf16Bytes = 1103953920 ∧
    extraInt8Bytes + ncMultiSlotSafetyHeadroomBytes1680 ≤ 21474836480 := by
  decide

theorem nc_sm120_smem_cliffs_b16_1680 :
    ncMoeW2DedupB16SmemBytes1680 = 24576 ∧
    ncMoeW2DedupB16SmemBytes1680 ≤ 31744 ∧
    2 * (ncMoeW2DedupB16SmemBytes1680 + 1024) ≤ 65536 ∧
    4 * ncMoeW2SmemPerPairBytes1680 > 31744 ∧
    ncNvfp4B16SmemBytes1680 = 16384 ∧
    ncNvfp4B16SmemBytes1680 ≤ 20821 ∧
    3 * (ncNvfp4B16SmemBytes1680 + 1024) ≤ 65536 := by
  decide

theorem nc_moe_dedup_groups_pigeonhole_bound_1680
    (b uCnt : Nat)
    (hB : b ≤ ncMaxSeqSlots1680)
    (hPigeon : uCnt ≤ b * 10) :
    uCnt ≤ ncMoeDedupMaxGroupsB16_1680 := by
  unfold ncMaxSeqSlots1680 ncMoeDedupMaxGroupsB16_1680 at *
  omega

theorem nc_multislot_clamp_seqs_in_range_1680 (seqs : Nat) :
    1 ≤ ncMultiSlotClampSeqs1680 seqs ∧
    ncMultiSlotClampSeqs1680 seqs ≤ ncMaxSeqSlots1680 := by
  by_cases h16 : seqs ≤ 16 <;>
    by_cases h1 : 1 ≤ seqs <;>
    simp [ncMultiSlotClampSeqs1680, ncMaxSeqSlots1680, Nat.max_def, Nat.min_def, h16, h1] <;>
    omega

theorem nc_multislot_gdp_flat_idx_in_bounds_1680
    (seqSlot gdpIdx : Nat)
    (hSeq : seqSlot < ncMaxSeqSlots1680)
    (hGdp : gdpIdx < ncGdpLayers1680) :
    ncMultiSlotGdpFlatIdx1680 seqSlot gdpIdx < ncMaxSeqSlots1680 * ncGdpLayers1680 := by
  unfold ncMultiSlotGdpFlatIdx1680 ncMaxSeqSlots1680 ncGdpLayers1680 at *
  omega

theorem nc_multislot_gdp_flat_idx_disjoint_1680
    (s1 g1 s2 g2 : Nat)
    (hG1 : g1 < ncGdpLayers1680)
    (hG2 : g2 < ncGdpLayers1680)
    (hNe : s1 ≠ s2 ∨ g1 ≠ g2) :
    ncMultiSlotGdpFlatIdx1680 s1 g1 ≠ ncMultiSlotGdpFlatIdx1680 s2 g2 := by
  unfold ncMultiSlotGdpFlatIdx1680 ncGdpLayers1680 at *
  omega

theorem nc_multislot_dsa_flat_idx_in_bounds_1680
    (seqSlot dsaIdx : Nat)
    (hSeq : seqSlot < ncMaxSeqSlots1680)
    (hDsa : dsaIdx < ncDsaLayers1680) :
    ncMultiSlotDsaFlatIdx1680 seqSlot dsaIdx < ncMaxSeqSlots1680 * ncDsaLayers1680 := by
  unfold ncMultiSlotDsaFlatIdx1680 ncMaxSeqSlots1680 ncDsaLayers1680 at *
  omega

theorem nc_multislot_dsa_flat_idx_disjoint_1680
    (s1 d1 s2 d2 : Nat)
    (hD1 : d1 < ncDsaLayers1680)
    (hD2 : d2 < ncDsaLayers1680)
    (hNe : s1 ≠ s2 ∨ d1 ≠ d2) :
    ncMultiSlotDsaFlatIdx1680 s1 d1 ≠ ncMultiSlotDsaFlatIdx1680 s2 d2 := by
  unfold ncMultiSlotDsaFlatIdx1680 ncDsaLayers1680 at *
  omega

theorem nc_multislot_ctx_cap_never_exceeds_requested_1680
    (requestedCtx seqs : Nat) (kvInt8 : Bool) (freeVramBytes : Nat) :
    ncMultiSlotCtxCap1680 requestedCtx seqs kvInt8 freeVramBytes ≤ requestedCtx := by
  unfold ncMultiSlotCtxCap1680
  split
  · omega
  · exact Nat.min_le_left _ _

theorem nc_multislot_never_defers_when_idle_1680
    (admittedLong : Bool) (promptLen : Nat) :
    ncMultiSlotDeferLongPrefill1680 admittedLong false promptLen = false := by
  cases admittedLong <;> rfl

-- ============================================================================
-- 4. LowRustIR AST & Semantic Equivalence Proofs
-- ============================================================================

def irNcMultiSlotClampSeqs1680Expr : U64Expr :=
  .max (.lit 1) (.min (.var "seqs") (.lit ncMaxSeqSlots1680))

def irNcMultiSlotGdpFlatIdx1680Expr : U64Expr :=
  .satAdd (.satMul (.var "seq_slot") (.lit ncGdpLayers1680)) (.var "gdp_idx")

def irNcMultiSlotDsaFlatIdx1680Expr : U64Expr :=
  .satAdd (.satMul (.var "seq_slot") (.lit ncDsaLayers1680)) (.var "dsa_idx")

def irNcMultiSlotCtxCap1680Expr : U64Expr :=
  .ite (.le (.var "seqs") (.lit 1))
    (.var "requested_ctx")
    (let extraSeqs : U64Expr := .satSub (.var "seqs") (.lit 1)
     let fixedBytes : U64Expr :=
       .satAdd (.lit ncMultiSlotSafetyHeadroomBytes1680)
         (.satMul extraSeqs (.lit ncGdpConvBytesPerSeq1680))
     let availKvBytes : U64Expr := .satSub (.var "free_vram_bytes") fixedBytes
     let perTokOne : U64Expr :=
       .ite (.var "kv_int8") (.lit ncDsaInt8BytesPerTok1680) (.lit ncDsaBf16BytesPerTok1680)
     let kvBytesPerTokAll : U64Expr := .satMul extraSeqs perTokOne
     let rawMaxTok : U64Expr := .div availKvBytes kvBytesPerTokAll
     let alignedTok : U64Expr :=
       .satMul (.div rawMaxTok (.lit ncMultiSlotCtxAlign1680))
         (.lit ncMultiSlotCtxAlign1680)
     .min (.var "requested_ctx") (.max (.lit ncMultiSlotMinCtx1680) alignedTok))

def irNcMultiSlotDeferLongPrefill1680Expr : BoolExpr :=
  .and (.var "admitted_long")
    (.and (.var "active_nonempty")
      (.lt (.lit ncMultiSlotLongPromptTok1680) (.var "prompt_len")))

def irNcMoeUseGroupDedupB16_1680Expr : BoolExpr :=
  .and (.not (.var "is_offloaded"))
    (.and (.le (.lit 5) (.var "b"))
      (.le (.var "b") (.lit ncMaxSeqSlots1680)))

def irNcNvfp4UseB16Smem1680Expr : BoolExpr :=
  .and (.le (.lit 5) (.var "b"))
    (.and (.le (.var "b") (.lit ncMaxSeqSlots1680))
      (.eq (.mod (.var "k") (.lit 256)) (.lit 0)))

theorem ir_nc_multislot_clamp_seqs_1680_equiv (seqs : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "seqs" then seqs else 0
        boolVal := fun _ => false }
    evalU64 env irNcMultiSlotClampSeqs1680Expr = ncMultiSlotClampSeqs1680 seqs := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h16 : Nat.min u64MaxNat ncMaxSeqSlots1680 = ncMaxSeqSlots1680 := by decide
  simp [irNcMultiSlotClampSeqs1680Expr, ncMultiSlotClampSeqs1680, evalU64, h1, h16]

theorem ir_nc_multislot_gdp_flat_idx_1680_equiv
    (seqSlot gdpIdx : Nat)
    (hSeq : seqSlot < ncMaxSeqSlots1680)
    (hGdp : gdpIdx < ncGdpLayers1680) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "seq_slot" then seqSlot
          else if s == "gdp_idx" then gdpIdx
          else 0
        boolVal := fun _ => false }
    evalU64 env irNcMultiSlotGdpFlatIdx1680Expr =
      ncMultiSlotGdpFlatIdx1680 seqSlot gdpIdx := by
  unfold ncMaxSeqSlots1680 ncGdpLayers1680 at *
  have h1 : ¬ (18446744073709551615 ≤ seqSlot * 32) := by omega
  have h2 : ¬ (18446744073709551615 ≤ seqSlot * 32 + gdpIdx) := by omega
  simp [irNcMultiSlotGdpFlatIdx1680Expr, ncMultiSlotGdpFlatIdx1680,
        ncGdpLayers1680, evalU64, satAdd64, satMul64, u64MaxNat, Nat.min_def, h1, h2]

theorem ir_nc_multislot_dsa_flat_idx_1680_equiv
    (seqSlot dsaIdx : Nat)
    (hSeq : seqSlot < ncMaxSeqSlots1680)
    (hDsa : dsaIdx < ncDsaLayers1680) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "seq_slot" then seqSlot
          else if s == "dsa_idx" then dsaIdx
          else 0
        boolVal := fun _ => false }
    evalU64 env irNcMultiSlotDsaFlatIdx1680Expr =
      ncMultiSlotDsaFlatIdx1680 seqSlot dsaIdx := by
  unfold ncMaxSeqSlots1680 ncDsaLayers1680 at *
  have h1 : ¬ (18446744073709551615 ≤ seqSlot * 8) := by omega
  have h2 : ¬ (18446744073709551615 ≤ seqSlot * 8 + dsaIdx) := by omega
  simp [irNcMultiSlotDsaFlatIdx1680Expr, ncMultiSlotDsaFlatIdx1680,
        ncDsaLayers1680, evalU64, satAdd64, satMul64, u64MaxNat, Nat.min_def, h1, h2]

theorem ir_nc_multislot_ctx_cap_1680_c16_4k_equiv :
    let env : Env :=
      { u64Val := fun s =>
          if s == "requested_ctx" then ncMultiSlotDefaultCtx1680
          else if s == "seqs" then ncMaxSeqSlots1680
          else if s == "free_vram_bytes" then 21474836480
          else 0
        boolVal := fun s => s == "kv_int8" }
    evalU64 env irNcMultiSlotCtxCap1680Expr =
      ncMultiSlotCtxCap1680 ncMultiSlotDefaultCtx1680 ncMaxSeqSlots1680 true 21474836480 ∧
    evalU64 env irNcMultiSlotCtxCap1680Expr = ncMultiSlotDefaultCtx1680 := by
  decide

theorem ir_nc_multislot_defer_long_prefill_1680_equiv
    (admittedLong activeNonempty : Bool) (promptLen : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "prompt_len" then promptLen else 0
        boolVal := fun s =>
          if s == "admitted_long" then admittedLong
          else if s == "active_nonempty" then activeNonempty
          else false }
    evalBool env irNcMultiSlotDeferLongPrefill1680Expr =
      ncMultiSlotDeferLongPrefill1680 admittedLong activeNonempty promptLen := by
  have h512 : Nat.min u64MaxNat ncMultiSlotLongPromptTok1680 = ncMultiSlotLongPromptTok1680 := by
    decide
  cases admittedLong <;> cases activeNonempty <;>
    simp [irNcMultiSlotDeferLongPrefill1680Expr, ncMultiSlotDeferLongPrefill1680,
          evalBool, evalU64, h512]

theorem ir_nc_moe_use_group_dedup_b16_1680_equiv
    (isOffloaded : Bool) (b : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "b" then b else 0
        boolVal := fun s => if s == "is_offloaded" then isOffloaded else false }
    evalBool env irNcMoeUseGroupDedupB16_1680Expr =
      ncMoeUseGroupDedupB16_1680 isOffloaded b := by
  have h5 : Nat.min u64MaxNat 5 = 5 := by decide
  have h16 : Nat.min u64MaxNat ncMaxSeqSlots1680 = ncMaxSeqSlots1680 := by decide
  cases isOffloaded <;>
    simp [irNcMoeUseGroupDedupB16_1680Expr, ncMoeUseGroupDedupB16_1680, evalBool, evalU64, h5, h16]

theorem ir_nc_nvfp4_use_b16_smem_1680_equiv
    (b k : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "b" then b
          else if s == "k" then k
          else 0
        boolVal := fun _ => false }
    evalBool env irNcNvfp4UseB16Smem1680Expr =
      ncNvfp4UseB16Smem1680 b k := by
  have h5 : Nat.min u64MaxNat 5 = 5 := by decide
  have h16 : Nat.min u64MaxNat ncMaxSeqSlots1680 = ncMaxSeqSlots1680 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  by_cases hk : k % 256 = 0
  · simp [irNcNvfp4UseB16Smem1680Expr, ncNvfp4UseB16Smem1680, evalBool, evalU64, h5, h16, h256, h0, hk]
  · have hkNe : (k % 256 == 0) = false := beq_false_of_ne hk
    simp [irNcNvfp4UseB16Smem1680Expr, ncNvfp4UseB16Smem1680, evalBool, evalU64, h5, h16, h256, h0, hk, hkNe]

def nemoChonkMultiSlotServing1680Fns : List FnDecl :=
  [ { name := "nc_multislot_clamp_seqs_1680_ir"
      doc := "SSOT #1680: clamps `LEANSONIC_SEQS` into `[1, 16]` for `NemoChonkGpuEngine` / `NemoChonkServingBackend`."
      params := [("seqs", .u64)]
      body := .retU64 irNcMultiSlotClampSeqs1680Expr }
  , { name := "nc_multislot_gdp_flat_idx_1680_ir"
      doc := "SSOT #1680: bijective flat pointer-table index `seq_slot * 32 + gdp_idx` for per-slot GDP/Conv state."
      params := [("seq_slot", .u64), ("gdp_idx", .u64)]
      body := .retU64 irNcMultiSlotGdpFlatIdx1680Expr }
  , { name := "nc_multislot_dsa_flat_idx_1680_ir"
      doc := "SSOT #1680: bijective flat pointer-table index `seq_slot * 8 + dsa_idx` for per-slot DSA KV/Indexer caches."
      params := [("seq_slot", .u64), ("dsa_idx", .u64)]
      body := .retU64 irNcMultiSlotDsaFlatIdx1680Expr }
  , { name := "nc_multislot_ctx_cap_1680_ir"
      doc := "SSOT #1680: computes `64`-token-aligned per-slot `max_ctx` within `free_vram_bytes` (reserving `2 GiB` safety headroom + extra GDP/Conv slot banks)."
      params := [("requested_ctx", .u64), ("seqs", .u64), ("kv_int8", .bool), ("free_vram_bytes", .u64)]
      body := .retU64 irNcMultiSlotCtxCap1680Expr }
  , { name := "nc_multislot_defer_long_prefill_1680_ir"
      doc := "SSOT #1680: defers a second `> 512`-token prefill until active slots advance one batched decode step (`false` when idle or short prompt)."
      params := [("admitted_long", .bool), ("active_nonempty", .bool), ("prompt_len", .u64)]
      body := .retBool irNcMultiSlotDeferLongPrefill1680Expr }
  , { name := "nc_moe_use_group_dedup_b16_1680_ir"
      doc := "SSOT #1680: selects `MAX_GROUP_K = 3` (`24 KiB <= 31,744 B` `2 CTAs/SM`) deduplicated resident NVFP4 MoE for `5 <= b <= 16`."
      params := [("is_offloaded", .bool), ("b", .u64)]
      body := .retBool irNcMoeUseGroupDedupB16_1680Expr }
  , { name := "nc_nvfp4_use_b16_smem_1680_ir"
      doc := "SSOT #1680: selects `16 KiB` (`3 CTAs/SM`) conflict-free SMEM-tiled `16`-row NVFP4 GEMV for `5 <= b <= 16` and `256`-aligned `K`."
      params := [("b", .u64), ("k", .u64)]
      body := .retBool irNcNvfp4UseB16Smem1680Expr }
  ]

end LeanSonic.Proofs.NemoChonkMultiSlotServing1680
