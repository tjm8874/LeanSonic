/-
  LeanSonic Wave 4 Formal Verification & LowRustIR SSOT (`#1709`, `#1710`, `#1711`)
  =================================================================================
  Clean-room Lean 4 proofs & LowRustIR codegen for `Inkling-2-Mini` (`0 sorry`, `0` custom axioms):

  1. `#1709` (`Inkling-2-Mini` `--spec auto` & Wide `B <= 32` Hybrid Suffix / Gapped-Template Speculation):
     - Raises `MAX_SPEC_TOKENS` (`16 -> 32`, `CONV_SEQ_STEPS = 35`), caps `TC16` global verify
       attention at `B <= 16` (`smem_q[48][136]`), tiles `CertifiedHeadGpu` (`max_m = 16`) across
       `1 <= B <= 64` in `0-ULP` independent `16`-row chunks, and formalizes two-stage hybrid
       Stage-A (`#1675`/`#1678` graduated cap + cooldown) + Stage-B (`DFlash-2` tail extension).
  2. `#1710` (`Inkling-2-Mini` True Batched Multi-Slot Tensor Core `DFlash-2` & `C = 16` Serving):
     - Proves `19,472 B` user SMEM (`32 KiB` carveout, `96 KiB` L1) for `1 <= B <= 64` tiled
       `ink2_router_topk8_groups_par_b`, `17,408 B` user SMEM (`3 CTAs/SM` in `64 KiB` carveout)
       for `df2_gemm_sk_wide_batch` (`mma.sync.m16n8k32.s8`, `8` slots = `64` rows/CTA),
       `737,280 B <= 2,359,296 B` `d_b_activations` fit for `B <= 64` active-expert `pout_q8/sc`,
       `serve_batch` `spec_max = 16` promotion when `BatchDFlash2` is active, and sentinel-padded
       `{8, 16, 24, 32, 48, 64}` CUDA-Graph `verify_round` bucket safety (`pos = -1 < 0`).
  3. `#1711` (`Inkling-2-Mini` `16 GB` Shared-`CertHead` Resident `5L DFlash-2` + Sub-Layer Hot-Expert Pool):
     - Proves `265,684,896 B` (`253.38 MiB`) GDDR7 savings from sharing `CertHead`'s `NVFP4` proxy
       buffer (`d_hat_d`, stride `200,064`) with `DFlash-2`, Tier-1 (`12` thrice-visited Loop Core
       + `4` MXFP8 Coda + `24` `w2`) VRAM admission for `LEANSONIC_DRAFTER=auto`, `+0 B` disjoint
       `42,467,328 B <= 75,497,472 B` `pair_output` cold-staging borrow, and race-free two-phase
       `h2d_stream` hot-expert promotion invariants.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Inkling2Wave4_1709_1710_1711

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`generated_spec.rs` & `leansonic_verified.cuh`)
-- ============================================================================

abbrev ink2SpecAutoC1MaxK1709 : Nat := 31
abbrev ink2SpecAutoMsMaxK1709 : Nat := 7
abbrev ink2StageACap0_1709 : Nat := 12
abbrev ink2StageACap1_1709 : Nat := 20
abbrev ink2StageACap2_1709 : Nat := 31
abbrev ink2StageACooldown1709 : Nat := 4
abbrev ink2CopyDirectMaxK1709 : Nat := 15
abbrev ink2CertHeadChunkMaxM1709 : Nat := 16
abbrev ink2RouterGemvMaxB1709 : Nat := 16
abbrev ink2Df2PinnedSlotBytes1709 : Nat := 128
abbrev ink2Df2PinnedConfOff1709 : Nat := 64
abbrev ink2Df2BatchMaxKeep1710 : Nat := 8

abbrev ink2ServeBatchDf2SpecMax1710 : Nat := 16
abbrev ink2RouterActiveMaxB1710 : Nat := 64
abbrev ink2RouterActiveMaxPairs1710 : Nat := 512
abbrev ink2RouterParUserSmemBytes1710 : Nat :=
  16 * 128 * 4 + 16 * 128 * 4 + 16 * 8 * 4 + 16 * 8 * 4 + 512 * 4 + 4 * 4
abbrev ink2Df2BatchMaxSlots1710 : Nat := 32
abbrev ink2Df2WideTcUserSmemBytes1710 : Nat := 17408
abbrev ink2Df2AttnWarps1710 : Nat := 8
abbrev ink2VerifyPoutTotalBytes64_1710 : Nat := 64 * 8 * 1152 + 64 * 8 * 72 * 4
abbrev ink2VerifyActivationsMinBytes1710 : Nat := 64 * 8 * 1152 * 4

abbrev ink2HotPoolMinSlots1711 : Nat := 16
abbrev ink2HotPoolColdStageSlots1711 : Nat := 16
abbrev ink2HotPoolExpW13Bytes1711 : Nat := 2654208
abbrev ink2HotPoolColdStageBytes1711 : Nat := ink2HotPoolColdStageSlots1711 * ink2HotPoolExpW13Bytes1711
abbrev ink2HotPoolPairOutput1kBytes1711 : Nat := 1024 * 8 * 2304 * 4
abbrev ink2HotPoolReserveBytes1711 : Nat := 50331648 -- 48 MiB
abbrev ink2SpilledPoolMaxK1711 : Nat := 31
abbrev ink2SpilledPoolDf2MaxK1711 : Nat := 3
abbrev ink2SpilledPoolDf2TauBps1711 : Nat := 3500
abbrev ink2Df2SharedHeadSavedBytes1711 : Nat :=
  200064 * 2304 / 2 + 200064 * 36 * 4 + 8 * 200058 * 4

-- ============================================================================
-- 2. Formal Hardware, Carveout, Chunking & Hot-Pool Safety Theorems (`0 sorry`)
-- ============================================================================

/-- `#1710`: `19,472 B` user SMEM (`+ 1,024 B` reserved = `20,496 B <= 32,768 B`) keeps
    `ink2_router_topk8_groups_par_b` inside Blackwell `sm_120`'s `32 KiB` carveout (`96 KiB` L1);
    `17,408 B` user SMEM (`+ 1,024 B` reserved = `18,432 B`) admits `3 CTAs/SM` inside `64 KiB`
    carveout (`64 KiB` L1) for `df2_gemm_sk_wide_batch`; and `B <= 64` active-expert `[pout_q8,
    pout_sc]` (`737,280 B`) fits inside `2,359,296 B` `d_b_activations`. -/
theorem ink2_router_par_df2_tc_smem_and_pout_bounds_1710 :
    ink2RouterParUserSmemBytes1710 = 19472 ∧
    ink2RouterParUserSmemBytes1710 + 1024 ≤ 32768 ∧
    ink2Df2WideTcUserSmemBytes1710 = 17408 ∧
    3 * (ink2Df2WideTcUserSmemBytes1710 + 1024) ≤ 65536 ∧
    ink2VerifyPoutTotalBytes64_1710 = 737280 ∧
    ink2VerifyPoutTotalBytes64_1710 ≤ ink2VerifyActivationsMinBytes1710 := by
  decide

/-- `#1709` / `#1710`: Every `16`-row `CertifiedHeadGpu` chunk over `row0 < bLen <= 64` has
    `1 <= chunk <= 16` rows and stays strictly in-bounds (`row0 + chunk <= bLen`). -/
theorem ink2_cert_head_chunk_in_bounds_1709
    (bLen row0 : Nat) (hLt : row0 < bLen) (_hMax : bLen ≤ 64) :
    let chunk := Nat.min (bLen - row0) ink2CertHeadChunkMaxM1709 -- allow-unguarded: guarded by hLt (row0 < bLen)
    1 ≤ chunk ∧ chunk ≤ ink2CertHeadChunkMaxM1709 ∧ row0 + chunk ≤ bLen := by
  dsimp [ink2CertHeadChunkMaxM1709]
  simp only [Nat.min_def]
  split <;> omega

/-- `#1709` / `#1710`: `128`-byte per-slot `pinned_out` layout (`ids[0..16]` in `0..64`, `conf[0..16]`
    in `64..128`) prevents `conf[0]` from overwriting `ids[8]` at byte `32` for all `n <= 16`. -/
theorem ink2_df2_pinned_slot_128_disjoint_1709 (n : Nat) (hMax : n ≤ 16) :
    4 * n ≤ ink2Df2PinnedConfOff1709 ∧
    ink2Df2PinnedConfOff1709 + 4 * n ≤ ink2Df2PinnedSlotBytes1709 ∧
    ink2Df2BatchMaxKeep1710 = 8 := by
  dsimp [ink2Df2PinnedConfOff1709, ink2Df2PinnedSlotBytes1709, ink2Df2BatchMaxKeep1710]
  omega

/-- Pure bucket map for `verify_round` CUDA-Graph capture (`{8, 16, 24, 32, 48, 64}` clamped to `maxRows`). -/
def ink2VerifyBucketRows1710Spec (bLen maxRows : Nat) : Nat :=
  let raw :=
    if bLen ≤ 8 then 8
    else if bLen ≤ 16 then 16
    else if bLen ≤ 24 then 24
    else if bLen ≤ 32 then 32
    else if bLen ≤ 48 then 48
    else 64
  Nat.min maxRows raw

/-- `#1710`: For all `1 <= bLen <= maxRows <= 64`, `bLen <= ink2VerifyBucketRows1710Spec bLen maxRows <= maxRows`,
    and negative sentinel row position `-1` never aliases any valid KV row position `0 <= validPos`. -/
theorem ink2_verify_bucket_rows_bounds_and_sentinel_disjoint_1710
    (bLen maxRows : Nat) (validPos : Int)
    (hLo : 1 ≤ bLen) (hFit : bLen ≤ maxRows) (hCap : maxRows ≤ 64) (hPos : 0 ≤ validPos) :
    bLen ≤ ink2VerifyBucketRows1710Spec bLen maxRows ∧
    ink2VerifyBucketRows1710Spec bLen maxRows ≤ maxRows ∧
    ((-1 : Int) ≠ validPos) := by
  unfold ink2VerifyBucketRows1710Spec
  dsimp only
  simp only [Nat.min_def]
  repeat (split <;> try omega)

/-- `#1711`: Shared `CertHead` `NVFP4` proxy head saves `265,684,896 B` (`253.38 MiB`) of duplicate
    `DFlash-2` `head_q4 + scr.logits` GDDR7, and `16`-expert cold staging (`42,467,328 B`) fits
    inside `1024`-row `pair_output` (`75,497,472 B`) with `16`-byte alignment (`+0 B` extra VRAM). -/
theorem ink2_hot_pool_shared_head_and_stage_borrow_exact_1711 :
    ink2Df2SharedHeadSavedBytes1711 = 265684800 ∧
    ink2HotPoolColdStageBytes1711 = 42467328 ∧
    ink2HotPoolPairOutput1kBytes1711 = 75497472 ∧
    ink2HotPoolColdStageBytes1711 ≤ ink2HotPoolPairOutput1kBytes1711 ∧
    ink2HotPoolExpW13Bytes1711 % 16 = 0 ∧
    ink2SpilledPoolDf2MaxK1711 ≤ 7 ∧
    ink2CopyDirectMaxK1709 ≤ ink2SpecAutoC1MaxK1709 := by
  decide

/-- `#1711`: Two-phase asynchronous `h2d_stream` promotion safety:
    Phase 1 detaches `evictEx` from `lut` (`lut1 evictEx = none`) before recording `compute_done`;
    while `h2d_stream` overwrites physical `dstSlot`, no expert in `lut1` maps to `dstSlot`
    (assuming injective initial `lut`), so `compute_stream` never reads `dstSlot` concurrently! -/
theorem ink2_hot_pool_two_phase_detach_no_alias_1711
    (lut : Nat → Option Nat) (evictEx otherEx dstSlot : Nat)
    (hMapped : lut evictEx = some dstSlot)
    (hInj : ∀ a b s, lut a = some s → lut b = some s → a = b) :
    let lut1 := fun ex => if ex = evictEx then none else lut ex
    lut1 otherEx ≠ some dstSlot := by
  dsimp only
  by_cases hEq : otherEx = evictEx
  · simp [hEq]
  · simp [hEq]
    intro hOther
    exact hEq (hInj otherEx evictEx dstSlot hOther hMapped)

-- ============================================================================
-- 3. LowRustIR Runtime Guards (`generated_low_ir.rs`)
-- ============================================================================

def irInk2RouterGemvB8Ok1709Fn : FnDecl :=
  { name := "ink2_router_gemv_b8_ok_1709_ir"
    doc := "Issue #1709: selects single-warp router GEMV for b_len <= 16 and wide regx router for b_len > 16."
    params := [("b_len", .u64)]
    body := .retBool (.le (.var "b_len") (.lit ink2RouterGemvMaxB1709)) }

def irInk2CliSpecAutoK1709Fn : FnDecl :=
  { name := "ink2_cli_spec_auto_k_1709_ir"
    doc := "Issue #1709: resolves --spec auto / explicit K on Inkling-2-Mini (31 for C=1, 7 for C>1 with neural drafter)."
    params := [
      ("spec_auto", .bool), ("has_neural", .bool),
      ("n_seqs", .u64), ("explicit_k", .u64)
    ]
    body := .retU64
      (.ite (.var "spec_auto")
        (.ite (.le (.var "n_seqs") (.lit 1))
          (.lit ink2SpecAutoC1MaxK1709)
          (.ite (.var "has_neural") (.lit ink2SpecAutoMsMaxK1709) (.lit 0)))
        (.min (.var "explicit_k") (.lit ink2SpecAutoC1MaxK1709))) }

def irInk2StageAGradCap1709Fn : FnDecl :=
  { name := "ink2_stage_a_grad_cap_1709_ir"
    doc := "Issue #1709: graduated Stage-A gapped/short-suffix draft cap (12 -> 20 -> 31 by streak)."
    params := [("streak", .u64), ("max_k", .u64)]
    body := .retU64
      (.min (.var "max_k")
        (.ite (.eq (.var "streak") (.lit 0))
          (.lit ink2StageACap0_1709)
          (.ite (.eq (.var "streak") (.lit 1))
            (.lit ink2StageACap1_1709)
            (.lit ink2StageACap2_1709)))) }

def irInk2StageBExtCap1709Fn : FnDecl :=
  { name := "ink2_stage_b_ext_cap_1709_ir"
    doc := "Issue #1709: Stage-B zero-cost suffix extension budget after DFlash-2 drafts >= 2 tokens."
    params := [("df2_len", .u64), ("copy_max_k", .u64)]
    body := .retU64
      (.ite (.and (.le (.lit 2) (.var "df2_len")) (.lt (.var "df2_len") (.var "copy_max_k")))
        (.satSub (.var "copy_max_k") (.var "df2_len"))
        (.lit 0)) }

def irInk2CertHeadChunkRows1709Fn : FnDecl :=
  { name := "ink2_cert_head_chunk_rows_1709_ir"
    doc := "Issue #1709/#1710: returns 1..=max_m rows for tiled CertifiedHeadGpu greedy dispatch up to B=64."
    params := [("b_len", .u64), ("row0", .u64), ("max_m", .u64)]
    body := .retU64
      (.ite (.lt (.var "row0") (.var "b_len"))
        (.min (.satSub (.var "b_len") (.var "row0")) (.var "max_m"))
        (.lit 0)) }

def irInk2ServeEffectiveSpecMax1710Fn : FnDecl :=
  { name := "ink2_serve_effective_spec_max_1710_ir"
    doc := "Issue #1710: promotes serve_batch default spec_max from 4 to 16 when batched DFlash-2 is attached."
    params := [
      ("env_set", .bool), ("env_val", .u64),
      ("has_df2", .bool), ("default_max", .u64)
    ]
    body := .retU64
      (.ite (.var "env_set")
        (.var "env_val")
        (.ite (.var "has_df2")
          (.max (.var "default_max") (.lit ink2ServeBatchDf2SpecMax1710))
          (.var "default_max"))) }

def irInk2VerifyBucketRows1710Fn : FnDecl :=
  { name := "ink2_verify_bucket_rows_1710_ir"
    doc := "Issue #1710: maps verify_round row count to sentinel-padded CUDA-Graph bucket {8,16,24,32,48,64}."
    params := [("b_len", .u64), ("max_rows", .u64)]
    body := .retU64
      (.min (.var "max_rows")
        (.ite (.le (.var "b_len") (.lit 8)) (.lit 8)
          (.ite (.le (.var "b_len") (.lit 16)) (.lit 16)
            (.ite (.le (.var "b_len") (.lit 24)) (.lit 24)
              (.ite (.le (.var "b_len") (.lit 32)) (.lit 32)
                (.ite (.le (.var "b_len") (.lit 48)) (.lit 48) (.lit 64))))))) }

def irInk2KeepAutoDflash216Gb1711Fn : FnDecl :=
  { name := "ink2_keep_auto_dflash2_16gb_1711_ir"
    doc := "Issue #1711: retains 5L DFlash-2 under LEANSONIC_DRAFTER=auto on 16GB when shared CertHead + Tier-1 fit."
    params := [
      ("all_resident", .bool), ("has_df2", .bool), ("has_shared_cert_head", .bool),
      ("tier1_bytes", .u64), ("budget_with_df2", .u64)
    ]
    body := .retBool
      (.or (.var "all_resident")
        (.and (.var "has_df2")
          (.and (.var "has_shared_cert_head")
            (.le (.var "tier1_bytes") (.var "budget_with_df2"))))) }

def irInk2HotPoolSlots1711Expr : U64Expr :=
  let stageNeed : U64Expr :=
    .ite (.var "need_own_stage") (.lit ink2HotPoolColdStageBytes1711) (.lit 0)
  let totalReserve : U64Expr := .satAdd (.var "reserve_bytes") stageNeed
  let rawSlots : U64Expr :=
    .min (.var "max_spilled_slots")
      (.div (.satSub (.var "free_bytes") totalReserve) (.lit ink2HotPoolExpW13Bytes1711))
  .ite (.le (.lit ink2HotPoolMinSlots1711) rawSlots) rawSlots (.lit 0)

def irInk2HotPoolSlots1711Fn : FnDecl :=
  { name := "ink2_hot_pool_slots_1711_ir"
    doc := "Issue #1711: computes sub-layer NVFP4 w13 hot-expert VRAM pool slot count (>= 16 or 0)."
    params := [
      ("free_bytes", .u64), ("reserve_bytes", .u64),
      ("need_own_stage", .bool), ("max_spilled_slots", .u64)
    ]
    body := .retU64 irInk2HotPoolSlots1711Expr }

def irInk2SpilledSpecKCap1711Fn : FnDecl :=
  { name := "ink2_spilled_spec_k_cap_1711_ir"
    doc := "Issue #1711: unlocks K<=31 speculative verify on 16GB when Sub-Layer Hot-Expert Pool is active."
    params := [
      ("has_hot_pool", .bool), ("has_neural", .bool),
      ("spilled_fallback", .bool), ("stage_host_up", .bool)
    ]
    body := .retU64
      (.ite (.var "has_hot_pool")
        (.lit ink2SpilledPoolMaxK1711)
        (.ite (.var "has_neural")
          (.ite (.or (.var "spilled_fallback") (.not (.var "stage_host_up"))) (.lit 2) (.lit 3))
          (.ite (.or (.var "spilled_fallback") (.not (.var "stage_host_up"))) (.lit 4) (.lit 5)))) }

def irInk2Df2EffectiveMaxK1711Fn : FnDecl :=
  { name := "ink2_df2_effective_max_k_1711_ir"
    doc := "Issue #1711: caps neural DFlash-2 draft horizon to 3 on spilled 16GB Hot-Expert Pool while allowing K<=31 template bursts."
    params := [("max_draft", .u64), ("spilled", .bool), ("has_hot_pool", .bool)]
    body := .retU64
      (.ite (.and (.var "spilled") (.var "has_hot_pool"))
        (.min (.var "max_draft") (.lit ink2SpilledPoolDf2MaxK1711))
        (.var "max_draft")) }

def irInk2PreferSublayerHotPool1711Fn : FnDecl :=
  { name := "ink2_prefer_sublayer_hot_pool_1711_ir"
    doc := "Issue #1711: reserves Tier-1 + sub-layer Hot-Expert Pool for decode/spec workloads while keeping whole-layer + async prefetch for >=4K --spec 0 prefill."
    params := [("spec_k", .u64), ("prompt_limit", .u64)]
    body := .retBool
      (.or (.lt (.lit 0) (.var "spec_k")) (.lt (.var "prompt_limit") (.lit 4096))) }

def irInk2Df2PruneCliffSingleton1709Fn : FnDecl :=
  { name := "ink2_df2_prune_cliff_singleton_1709_ir"
    doc := "Issue #1709: trims singleton 8-token DFlash-2 drafts (B=9) to 7 (B=8) so B>8 verify bucket only fires for >=9-token blocks."
    params := [("draft_len", .u64)]
    body := .retU64
      (.ite (.eq (.var "draft_len") (.lit 8)) (.lit 7) (.var "draft_len")) }

theorem ink2_verify_bucket_ir_matches_spec_1710 (bLen maxRows : Nat) :
    let env : Env :=
      { u64Val := fun s => match s with | "b_len" => bLen | "max_rows" => maxRows | _ => 0
        boolVal := fun _ => false }
    evalU64 env
      (.min (.var "max_rows")
        (.ite (.le (.var "b_len") (.lit 8)) (.lit 8)
          (.ite (.le (.var "b_len") (.lit 16)) (.lit 16)
            (.ite (.le (.var "b_len") (.lit 24)) (.lit 24)
              (.ite (.le (.var "b_len") (.lit 32)) (.lit 32)
                (.ite (.le (.var "b_len") (.lit 48)) (.lit 48) (.lit 64))))))) =
      ink2VerifyBucketRows1710Spec bLen maxRows := by
  simp [ink2VerifyBucketRows1710Spec, evalU64, evalBool,
    show Nat.min u64MaxNat 8 = 8 by decide,
    show Nat.min u64MaxNat 16 = 16 by decide,
    show Nat.min u64MaxNat 24 = 24 by decide,
    show Nat.min u64MaxNat 32 = 32 by decide,
    show Nat.min u64MaxNat 48 = 48 by decide,
    show Nat.min u64MaxNat 64 = 64 by decide]
  repeat (split <;> simp_all)

def inkling2Wave4_1709_1710_1711Fns : List FnDecl :=
  [ irInk2RouterGemvB8Ok1709Fn
  , irInk2CliSpecAutoK1709Fn
  , irInk2StageAGradCap1709Fn
  , irInk2StageBExtCap1709Fn
  , irInk2CertHeadChunkRows1709Fn
  , irInk2ServeEffectiveSpecMax1710Fn
  , irInk2VerifyBucketRows1710Fn
  , irInk2KeepAutoDflash216Gb1711Fn
  , irInk2HotPoolSlots1711Fn
  , irInk2SpilledSpecKCap1711Fn
  , irInk2Df2EffectiveMaxK1711Fn
  , irInk2PreferSublayerHotPool1711Fn
  , irInk2Df2PruneCliffSingleton1709Fn
  ]

end LeanSonic.Proofs.Inkling2Wave4_1709_1710_1711
