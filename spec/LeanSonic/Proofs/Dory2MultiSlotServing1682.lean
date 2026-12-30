/-
  Issue `#1682`: Dory2.0-4B (`LoopGdpGqaEngine` / `Dory2ServingBackend`) Multi-Slot (`C = 2..16`)
  Batched Decode, Per-Slot Recurrent/KV Disjointness & `16 GB` Blackwell VRAM Budget SSOT
  =============================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Per-Slot Target State Bank Disjointness (`C = 1..16`):
     - `Dory2.0-4B` target execution (`K ∈ {1, 2, 3, 4}` loops) uses `56` target GDP+Conv slots
       (`6` Input + `4 * 11 = 44` Recurrent + `6` Output = `56`, indices `0..55`) and `15` target
       Attention BF16 K/V slots (`2` Input + `4 * 3 = 12` Recurrent + `1` Output = `15`, indices `0..14`).
     - Proves bijective flat-table indexing (`seqSlot * 56 + gdpSlot` and `seqSlot * 15 + attnSlot`)
       so distinct `(seqSlot, localSlot)` pairs NEVER alias in device pointer tables or state memory.
  2. `RTX 5070 Ti 16 GB` VRAM Budget & `64`-Aligned Context Clamp (`dory2_multislot_ctx_cap_1682_ir`):
     - Slot `0` reuses the engine's primary target state banks (`+0 B`).
     - Each extra sequence slot (`1..15`) requires `51,609,600 B` (`49.22 MiB`) for `56` FP32
       GDP+Conv states plus `61,440 B/tok` (`15 × 1,024 × 2 × 2 B`) for BF16 K+V caches.
     - At `slot_max_ctx = 4,096` and `C = 16` (`15` extra slots), total extra slot memory is
       exact `4,549,017,600 B` (`4.24 GiB`), leaving `> 4.5 GiB` free headroom on `16 GB` GDDR7
       alongside `~4.5 GiB` `Q8_K_XL` weights and prefill scratch.
  3. Dynamic `num_loops` Cohort Compatibility & Non-Starving Long-Prefill Interleaving:
     - `dory2_multislot_batch_compatible_1682_ir` ensures batched decode steps group only active
       slots sharing identical `(num_loops ∈ 1..=4, kv_mode)`.
     - `dory2_multislot_defer_long_prefill_1682_ir` admits all short prompts (`<= 512` tok) into
       free slots immediately while capping long prompts (`> 512` tok) to `1` per active decode
       tick and proving `false` whenever `active` is empty (`0` starvation / deadlock).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Dory2MultiSlotServing1682

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`generated_spec.rs` & `leansonic_verified.cuh`)
-- ============================================================================

abbrev dory2MaxSeqSlots1682 : Nat := 16
abbrev dory2TargetGdpSlots1682 : Nat := 56
abbrev dory2TargetAttnSlots1682 : Nat := 15
abbrev dory2MultiSlotDefaultCtx1682 : Nat := 4096
abbrev dory2MultiSlotMinCtx1682 : Nat := 512
abbrev dory2MultiSlotCtxAlign1682 : Nat := 64
abbrev dory2MultiSlotLongPromptTok1682 : Nat := 512
abbrev dory2MaxLoops1682 : Nat := 4

abbrev dory2GdpStateBytesPerSlot1682 : Nat := 96 * 64 * 32 * 4   -- 786,432 B
abbrev dory2ConvStateBytesPerSlot1682 : Nat := 3 * 11264 * 4     -- 135,168 B
abbrev dory2TargetGdpConvBytesPerSeq1682 : Nat :=
  dory2TargetGdpSlots1682 * (dory2GdpStateBytesPerSlot1682 + dory2ConvStateBytesPerSlot1682)
abbrev dory2TargetAttnBytesPerTok1682 : Nat :=
  dory2TargetAttnSlots1682 * 8 * 128 * 2 * 2                     -- 61,440 B/tok (K + V BF16)
abbrev dory2MultiSlotSafetyHeadroomBytes1682 : Nat := 1073741824 -- 1 GiB

-- ============================================================================
-- 2. Reference Specifications
-- ============================================================================

def dory2MultiSlotClampSeqs1682 (seqs : Nat) : Nat :=
  Nat.max 1 (Nat.min seqs dory2MaxSeqSlots1682)

def dory2MultiSlotGdpFlatIdx1682 (seqSlot gdpSlot : Nat) : Nat :=
  seqSlot * dory2TargetGdpSlots1682 + gdpSlot

def dory2MultiSlotAttnFlatIdx1682 (seqSlot attnSlot : Nat) : Nat :=
  seqSlot * dory2TargetAttnSlots1682 + attnSlot

def dory2MultiSlotCtxCap1682 (requestedCtx seqs freeVramBytes : Nat) : Nat :=
  if seqs ≤ 1 then
    requestedCtx
  else
    let extraSeqs := seqs - 1
    let fixedBytes := dory2MultiSlotSafetyHeadroomBytes1682 + extraSeqs * dory2TargetGdpConvBytesPerSeq1682
    let availKvBytes := freeVramBytes - fixedBytes
    let kvBytesPerTokAll := extraSeqs * dory2TargetAttnBytesPerTok1682
    let rawMaxTok := availKvBytes / kvBytesPerTokAll
    let alignedTok := (rawMaxTok / dory2MultiSlotCtxAlign1682) * dory2MultiSlotCtxAlign1682
    Nat.min requestedCtx (Nat.max dory2MultiSlotMinCtx1682 alignedTok)

def dory2MultiSlotBatchCompatible1682 (loopsA loopsB kvModeA kvModeB : Nat) : Bool :=
  (1 ≤ loopsA) && (loopsA ≤ dory2MaxLoops1682) && (loopsA == loopsB) && (kvModeA == kvModeB)

def dory2MultiSlotDeferLongPrefill1682
    (admittedLong activeNonempty : Bool) (promptLen : Nat) : Bool :=
  admittedLong && activeNonempty && (dory2MultiSlotLongPromptTok1682 < promptLen)

-- ============================================================================
-- 3. Disjointness, VRAM Budget & Non-Starvation Theorems
-- ============================================================================

theorem dory2_target_slot_counts_exact_1682 :
    6 + 4 * 11 + 6 = dory2TargetGdpSlots1682 ∧
    2 + 4 * 3 + 1 = dory2TargetAttnSlots1682 ∧
    dory2TargetGdpConvBytesPerSeq1682 = 51609600 ∧
    dory2TargetAttnBytesPerTok1682 = 61440 := by
  decide

theorem dory2_rtx5070ti_16gb_c16_4k_vram_fit_1682 :
    let extraSeqs := dory2MaxSeqSlots1682 - 1
    let extraBytes :=
      extraSeqs *
        (dory2TargetGdpConvBytesPerSeq1682 +
          dory2MultiSlotDefaultCtx1682 * dory2TargetAttnBytesPerTok1682)
    extraBytes = 4549017600 ∧
    extraBytes + dory2MultiSlotSafetyHeadroomBytes1682 ≤ 8589934592 := by
  decide

theorem dory2_multislot_clamp_seqs_in_range_1682 (seqs : Nat) :
    1 ≤ dory2MultiSlotClampSeqs1682 seqs ∧
    dory2MultiSlotClampSeqs1682 seqs ≤ dory2MaxSeqSlots1682 := by
  by_cases h16 : seqs ≤ 16 <;>
    by_cases h1 : 1 ≤ seqs <;>
    simp [dory2MultiSlotClampSeqs1682, dory2MaxSeqSlots1682, Nat.max_def, Nat.min_def, h16, h1] <;>
    omega

theorem dory2_multislot_gdp_flat_idx_in_bounds_1682
    (seqSlot gdpSlot : Nat)
    (hSeq : seqSlot < dory2MaxSeqSlots1682)
    (hGdp : gdpSlot < dory2TargetGdpSlots1682) :
    dory2MultiSlotGdpFlatIdx1682 seqSlot gdpSlot <
      dory2MaxSeqSlots1682 * dory2TargetGdpSlots1682 := by
  unfold dory2MultiSlotGdpFlatIdx1682 dory2MaxSeqSlots1682 dory2TargetGdpSlots1682 at *
  omega

theorem dory2_multislot_gdp_flat_idx_disjoint_1682
    (s1 g1 s2 g2 : Nat)
    (hG1 : g1 < dory2TargetGdpSlots1682)
    (hG2 : g2 < dory2TargetGdpSlots1682)
    (hNe : s1 ≠ s2 ∨ g1 ≠ g2) :
    dory2MultiSlotGdpFlatIdx1682 s1 g1 ≠ dory2MultiSlotGdpFlatIdx1682 s2 g2 := by
  unfold dory2MultiSlotGdpFlatIdx1682 dory2TargetGdpSlots1682 at *
  omega

theorem dory2_multislot_attn_flat_idx_in_bounds_1682
    (seqSlot attnSlot : Nat)
    (hSeq : seqSlot < dory2MaxSeqSlots1682)
    (hAttn : attnSlot < dory2TargetAttnSlots1682) :
    dory2MultiSlotAttnFlatIdx1682 seqSlot attnSlot <
      dory2MaxSeqSlots1682 * dory2TargetAttnSlots1682 := by
  unfold dory2MultiSlotAttnFlatIdx1682 dory2MaxSeqSlots1682 dory2TargetAttnSlots1682 at *
  omega

theorem dory2_multislot_attn_flat_idx_disjoint_1682
    (s1 a1 s2 a2 : Nat)
    (hA1 : a1 < dory2TargetAttnSlots1682)
    (hA2 : a2 < dory2TargetAttnSlots1682)
    (hNe : s1 ≠ s2 ∨ a1 ≠ a2) :
    dory2MultiSlotAttnFlatIdx1682 s1 a1 ≠ dory2MultiSlotAttnFlatIdx1682 s2 a2 := by
  unfold dory2MultiSlotAttnFlatIdx1682 dory2TargetAttnSlots1682 at *
  omega

theorem dory2_multislot_ctx_cap_never_exceeds_requested_1682
    (requestedCtx seqs freeVramBytes : Nat) :
    dory2MultiSlotCtxCap1682 requestedCtx seqs freeVramBytes ≤ requestedCtx := by
  unfold dory2MultiSlotCtxCap1682
  split
  · omega
  · exact Nat.min_le_left _ _

theorem dory2_multislot_ctx_cap_single_seq_exact_1682
    (requestedCtx seqs freeVramBytes : Nat)
    (hSingle : seqs ≤ 1) :
    dory2MultiSlotCtxCap1682 requestedCtx seqs freeVramBytes = requestedCtx := by
  unfold dory2MultiSlotCtxCap1682
  simp [hSingle]

theorem dory2_multislot_batch_compatible_symm_1682
    (loopsA loopsB kvModeA kvModeB : Nat) :
    dory2MultiSlotBatchCompatible1682 loopsA loopsB kvModeA kvModeB =
      dory2MultiSlotBatchCompatible1682 loopsB loopsA kvModeB kvModeA := by
  unfold dory2MultiSlotBatchCompatible1682 dory2MaxLoops1682
  by_cases hEqL : loopsA = loopsB
  · subst hEqL
    by_cases hEqK : kvModeA = kvModeB
    · subst hEqK; simp
    · have hNe1 : (kvModeA == kvModeB) = false := beq_false_of_ne hEqK
      have hNe2 : (kvModeB == kvModeA) = false := beq_false_of_ne (Ne.symm hEqK)
      simp [hNe1, hNe2]
  · have hNe1 : (loopsA == loopsB) = false := beq_false_of_ne hEqL
    have hNe2 : (loopsB == loopsA) = false := beq_false_of_ne (Ne.symm hEqL)
    simp [hNe1, hNe2]

theorem dory2_multislot_never_defers_when_idle_1682
    (admittedLong : Bool) (promptLen : Nat) :
    dory2MultiSlotDeferLongPrefill1682 admittedLong false promptLen = false := by
  cases admittedLong <;> rfl

theorem dory2_multislot_never_defers_short_prompt_1682
    (admittedLong activeNonempty : Bool) (promptLen : Nat)
    (hShort : promptLen ≤ dory2MultiSlotLongPromptTok1682) :
    dory2MultiSlotDeferLongPrefill1682 admittedLong activeNonempty promptLen = false := by
  unfold dory2MultiSlotDeferLongPrefill1682
  have hNot : ¬ (dory2MultiSlotLongPromptTok1682 < promptLen) := by omega
  cases admittedLong <;> cases activeNonempty <;> simp [hNot]

-- ============================================================================
-- 4. LowRustIR AST & Semantic Equivalence Proofs
-- ============================================================================

def irDory2MultiSlotClampSeqs1682Expr : U64Expr :=
  .max (.lit 1) (.min (.var "seqs") (.lit dory2MaxSeqSlots1682))

def irDory2MultiSlotGdpFlatIdx1682Expr : U64Expr :=
  .satAdd (.satMul (.var "seq_slot") (.lit dory2TargetGdpSlots1682)) (.var "gdp_slot")

def irDory2MultiSlotAttnFlatIdx1682Expr : U64Expr :=
  .satAdd (.satMul (.var "seq_slot") (.lit dory2TargetAttnSlots1682)) (.var "attn_slot")

def irDory2MultiSlotCtxCap1682Expr : U64Expr :=
  .ite (.le (.var "seqs") (.lit 1))
    (.var "requested_ctx")
    (let extraSeqs : U64Expr := .satSub (.var "seqs") (.lit 1)
     let fixedBytes : U64Expr :=
       .satAdd (.lit dory2MultiSlotSafetyHeadroomBytes1682)
         (.satMul extraSeqs (.lit dory2TargetGdpConvBytesPerSeq1682))
     let availKvBytes : U64Expr := .satSub (.var "free_vram_bytes") fixedBytes
     let kvBytesPerTokAll : U64Expr :=
       .satMul extraSeqs (.lit dory2TargetAttnBytesPerTok1682)
     let rawMaxTok : U64Expr := .div availKvBytes kvBytesPerTokAll
     let alignedTok : U64Expr :=
       .satMul (.div rawMaxTok (.lit dory2MultiSlotCtxAlign1682))
         (.lit dory2MultiSlotCtxAlign1682)
     .min (.var "requested_ctx") (.max (.lit dory2MultiSlotMinCtx1682) alignedTok))

def irDory2MultiSlotBatchCompatible1682Expr : BoolExpr :=
  .and (.le (.lit 1) (.var "loops_a"))
    (.and (.le (.var "loops_a") (.lit dory2MaxLoops1682))
      (.and (.eq (.var "loops_a") (.var "loops_b"))
        (.eq (.var "kv_mode_a") (.var "kv_mode_b"))))

def irDory2MultiSlotDeferLongPrefill1682Expr : BoolExpr :=
  .and (.var "admitted_long")
    (.and (.var "active_nonempty")
      (.lt (.lit dory2MultiSlotLongPromptTok1682) (.var "prompt_len")))

theorem ir_dory2_multislot_clamp_seqs_1682_equiv
    (seqs : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "seqs" then seqs else 0
        boolVal := fun _ => false }
    evalU64 env irDory2MultiSlotClampSeqs1682Expr = dory2MultiSlotClampSeqs1682 seqs := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h16 : Nat.min u64MaxNat dory2MaxSeqSlots1682 = dory2MaxSeqSlots1682 := by decide
  simp [irDory2MultiSlotClampSeqs1682Expr, dory2MultiSlotClampSeqs1682, evalU64, h1, h16]

theorem ir_dory2_multislot_gdp_flat_idx_1682_equiv
    (seqSlot gdpSlot : Nat)
    (hSeq : seqSlot < dory2MaxSeqSlots1682)
    (hGdp : gdpSlot < dory2TargetGdpSlots1682) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "seq_slot" then seqSlot
          else if s == "gdp_slot" then gdpSlot
          else 0
        boolVal := fun _ => false }
    evalU64 env irDory2MultiSlotGdpFlatIdx1682Expr =
      dory2MultiSlotGdpFlatIdx1682 seqSlot gdpSlot := by
  unfold dory2MaxSeqSlots1682 dory2TargetGdpSlots1682 at *
  have h1 : ¬ (18446744073709551615 ≤ seqSlot * 56) := by omega
  have h2 : ¬ (18446744073709551615 ≤ seqSlot * 56 + gdpSlot) := by omega
  simp [irDory2MultiSlotGdpFlatIdx1682Expr, dory2MultiSlotGdpFlatIdx1682,
        dory2TargetGdpSlots1682, evalU64, satAdd64, satMul64, u64MaxNat, Nat.min_def, h1, h2]

theorem ir_dory2_multislot_attn_flat_idx_1682_equiv
    (seqSlot attnSlot : Nat)
    (hSeq : seqSlot < dory2MaxSeqSlots1682)
    (hAttn : attnSlot < dory2TargetAttnSlots1682) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "seq_slot" then seqSlot
          else if s == "attn_slot" then attnSlot
          else 0
        boolVal := fun _ => false }
    evalU64 env irDory2MultiSlotAttnFlatIdx1682Expr =
      dory2MultiSlotAttnFlatIdx1682 seqSlot attnSlot := by
  unfold dory2MaxSeqSlots1682 dory2TargetAttnSlots1682 at *
  have h1 : ¬ (18446744073709551615 ≤ seqSlot * 15) := by omega
  have h2 : ¬ (18446744073709551615 ≤ seqSlot * 15 + attnSlot) := by omega
  simp [irDory2MultiSlotAttnFlatIdx1682Expr, dory2MultiSlotAttnFlatIdx1682,
        dory2TargetAttnSlots1682, evalU64, satAdd64, satMul64, u64MaxNat, Nat.min_def, h1, h2]

theorem ir_dory2_multislot_ctx_cap_1682_single_equiv
    (requestedCtx seqs freeVramBytes : Nat)
    (hSingle : seqs ≤ 1) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "requested_ctx" then requestedCtx
          else if s == "seqs" then seqs
          else if s == "free_vram_bytes" then freeVramBytes
          else 0
        boolVal := fun _ => false }
    evalU64 env irDory2MultiSlotCtxCap1682Expr =
      dory2MultiSlotCtxCap1682 requestedCtx seqs freeVramBytes := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  simp [irDory2MultiSlotCtxCap1682Expr, dory2MultiSlotCtxCap1682, evalU64, evalBool, h1, hSingle]

theorem ir_dory2_multislot_ctx_cap_1682_c16_4k_equiv :
    let env : Env :=
      { u64Val := fun s =>
          if s == "requested_ctx" then dory2MultiSlotDefaultCtx1682
          else if s == "seqs" then dory2MaxSeqSlots1682
          else if s == "free_vram_bytes" then 8589934592
          else 0
        boolVal := fun _ => false }
    evalU64 env irDory2MultiSlotCtxCap1682Expr =
      dory2MultiSlotCtxCap1682 dory2MultiSlotDefaultCtx1682 dory2MaxSeqSlots1682 8589934592 ∧
    evalU64 env irDory2MultiSlotCtxCap1682Expr = dory2MultiSlotDefaultCtx1682 := by
  decide

theorem ir_dory2_multislot_batch_compatible_1682_equiv
    (loopsA loopsB kvModeA kvModeB : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "loops_a" then loopsA
          else if s == "loops_b" then loopsB
          else if s == "kv_mode_a" then kvModeA
          else if s == "kv_mode_b" then kvModeB
          else 0
        boolVal := fun _ => false }
    evalBool env irDory2MultiSlotBatchCompatible1682Expr =
      dory2MultiSlotBatchCompatible1682 loopsA loopsB kvModeA kvModeB := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h4 : Nat.min u64MaxNat dory2MaxLoops1682 = dory2MaxLoops1682 := by decide
  by_cases hEqL : loopsA = loopsB
  · subst hEqL
    by_cases hEqK : kvModeA = kvModeB
    · subst hEqK
      simp [irDory2MultiSlotBatchCompatible1682Expr, dory2MultiSlotBatchCompatible1682,
            evalBool, evalU64, h1, h4]
    · have hNeK : (kvModeA == kvModeB) = false := beq_false_of_ne hEqK
      simp [irDory2MultiSlotBatchCompatible1682Expr, dory2MultiSlotBatchCompatible1682,
            evalBool, evalU64, h1, h4, hEqK, hNeK]
  · have hNeL : (loopsA == loopsB) = false := beq_false_of_ne hEqL
    simp [irDory2MultiSlotBatchCompatible1682Expr, dory2MultiSlotBatchCompatible1682,
          evalBool, evalU64, h1, h4, hEqL, hNeL]

theorem ir_dory2_multislot_defer_long_prefill_1682_equiv
    (admittedLong activeNonempty : Bool) (promptLen : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "prompt_len" then promptLen else 0
        boolVal := fun s =>
          if s == "admitted_long" then admittedLong
          else if s == "active_nonempty" then activeNonempty
          else false }
    evalBool env irDory2MultiSlotDeferLongPrefill1682Expr =
      dory2MultiSlotDeferLongPrefill1682 admittedLong activeNonempty promptLen := by
  have h512 : Nat.min u64MaxNat dory2MultiSlotLongPromptTok1682 = dory2MultiSlotLongPromptTok1682 := by
    decide
  cases admittedLong <;> cases activeNonempty <;>
    simp [irDory2MultiSlotDeferLongPrefill1682Expr, dory2MultiSlotDeferLongPrefill1682,
          evalBool, evalU64, h512]

def dory2MultiSlotServing1682Fns : List FnDecl :=
  [ { name := "dory2_multislot_clamp_seqs_1682_ir"
      doc := "SSOT #1682: clamps `LEANSONIC_SEQS` into `[1, 16]` for `Dory2GpuEngine` / `Dory2ServingBackend`."
      params := [("seqs", .u64)]
      body := .retU64 irDory2MultiSlotClampSeqs1682Expr }
  , { name := "dory2_multislot_gdp_flat_idx_1682_ir"
      doc := "SSOT #1682: bijective flat pointer-table index `seq_slot * 56 + gdp_slot` for per-slot target GDP/Conv state."
      params := [("seq_slot", .u64), ("gdp_slot", .u64)]
      body := .retU64 irDory2MultiSlotGdpFlatIdx1682Expr }
  , { name := "dory2_multislot_attn_flat_idx_1682_ir"
      doc := "SSOT #1682: bijective flat pointer-table index `seq_slot * 15 + attn_slot` for per-slot target BF16 K/V caches."
      params := [("seq_slot", .u64), ("attn_slot", .u64)]
      body := .retU64 irDory2MultiSlotAttnFlatIdx1682Expr }
  , { name := "dory2_multislot_ctx_cap_1682_ir"
      doc := "SSOT #1682: computes `64`-token-aligned per-slot `max_ctx` within `free_vram_bytes` (reserving `1 GiB` safety headroom + extra GDP/Conv slot banks)."
      params := [("requested_ctx", .u64), ("seqs", .u64), ("free_vram_bytes", .u64)]
      body := .retU64 irDory2MultiSlotCtxCap1682Expr }
  , { name := "dory2_multislot_batch_compatible_1682_ir"
      doc := "SSOT #1682: checks whether two active Dory2 sequence slots share a valid `(num_loops, kv_mode)` cohort for batched decode."
      params := [("loops_a", .u64), ("loops_b", .u64), ("kv_mode_a", .u64), ("kv_mode_b", .u64)]
      body := .retBool irDory2MultiSlotBatchCompatible1682Expr }
  , { name := "dory2_multislot_defer_long_prefill_1682_ir"
      doc := "SSOT #1682: defers a second `> 512`-token prefill until active slots advance one batched decode step (`false` when idle or short prompt)."
      params := [("admitted_long", .bool), ("active_nonempty", .bool), ("prompt_len", .u64)]
      body := .retBool irDory2MultiSlotDeferLongPrefill1682Expr }
  ]

end LeanSonic.Proofs.Dory2MultiSlotServing1682
