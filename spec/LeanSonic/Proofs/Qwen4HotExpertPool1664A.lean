/-
  Issue `#1664` (Phase A): Qwen4-35B-A3B 16 GB Zero-Sync Dual-Tier Hot-Expert VRAM Pool
  & Two-Phase Non-Blocking Accepted-Only Per-Window Promotion
  ======================================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  1. Default 16 GB NVFP4 Unified Pool Admission (`q4_16gb_unified_pool_admit_1664_ir`):
     Activates `40/40 HostPinned` + unified 40-layer hot-expert VRAM pool by default on
     spilled NVFP4 tiers (`target_resident < 40`, `planned_slots == 1`, `free_vram >= 4 GiB`,
     `host_avail >= 22 GiB`), while strictly preserving `72 GB` / `32 GB` full-resident
     (`target_resident >= 40`), non-NVFP4 (`FLIST`/`FP8`/`BF16`), multi-slot (`#1660`),
     and `LEANSONIC_NVFP4_UNIFIED_CACHE=0` opt-out execution.
  2. Order-Invariant Lazy-Verify VRAM Headroom (`q4_unified_pool_headroom_mib_1664_ir`):
     Reserves exact VRAM headroom for `Q4VerifySnap` (`608 MiB`), `d_logits_c4` (`256 MiB`),
     `Q4PrefillScratch(32)` (`80 MiB`), and CUDA Graphs (`448 MiB`) regardless of whether
     `Solo` (`B = 1`) or `Spec` (`B = 2..16`) allocates `BevyExpertCache` first.
  3. Zero-Sync Device-LUT Dual-Tier MoE & 40-Layer CUDA Graph Eligibility:
     - `d_window_top8_ids` (`[40, 16, 8]` `i32` = `20,480 B`, `512 B`/layer, `128 B`-aligned)
       records per-layer routed expert IDs with `0` per-layer CPU syncs or memcpy graph nodes.
     - `q4_moe_nvfp4_{up,down}_dual_1664` read `sl = d_slot_lut[l][orig_e]` on device:
       `sl >= 0` reads GDDR7 VRAM pool slot `sl`; `sl < 0` reads coalesced `256 B` warp
       `HostPinned` `DEVICEMAP` expert `orig_e` (`100% 0-ULP` bit-exact).
  4. Two-Phase Non-Aliasing Async DMA Promotion (`SlotState1664`):
     - Phase 1 (Unmap + Enqueue): transitions victim slot `vic` to `inFlightDma` and unmaps
       `lut[old_l][old_e] := none` BEFORE `ctx.h2d_stream` overwrites `vic`, guaranteeing
       `∀ l e, lut l e ≠ some vic` (zero read/write race with `compute_stream` CUDA Graphs).
     - Phase 2 (Non-Blocking `cuEventQuery` Retire): transitions `vic` to `resident new_l new_e`
       and maps `lut[new_l][new_e] := some vic` strictly after `h2d_stream` completion,
       preserving exact two-way bijection (`lut l e = some s ↔ s < cap ∧ st s = resident l e`).
     - Accepted-Only Update (`q4_accepted_verify_rows_1664_ir`): only accepted rows `[0, acc + 1)`
       update `0.85x` (`218 / 256`) decayed frequencies or trigger promotions; rejected speculative
       drafts never pollute LFU counts or evict hot VRAM experts.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Qwen4HotExpertPool1664A

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

abbrev q4Layers1664 : Nat := 40
abbrev q4Experts1664 : Nat := 256
abbrev q4TopK1664 : Nat := 8

abbrev q4DualLutMaxB1664 : Nat := 16
abbrev q4DualLutLayerStrideBytes1664 : Nat := 512
abbrev q4DualLutWindowBufBytes1664 : Nat := 20480

abbrev q4SlotInFlightOwner1664 : Nat := 254
abbrev q4SlotFreeOwner1664 : Nat := 255

abbrev q4UnifiedMinAutoFreeVramMib1664 : Nat := 4096
abbrev q4UnifiedMinAutoHostRamMib1664 : Nat := 22528

abbrev q4UnifiedBaseHeadroomMib1664 : Nat := 448
abbrev q4UnifiedVerifySnapReserveMib1664 : Nat := 608
abbrev q4UnifiedLogitsC4ReserveMib1664 : Nat := 256
abbrev q4UnifiedPfVerifyReserveMib1664 : Nat := 80
abbrev q4UnifiedMaxHeadroomMib1664 : Nat := 1392

abbrev q4PromoMaxFreq1664 : Nat := 65535
abbrev q4PromoDecayNum1664 : Nat := 218
abbrev q4PromoDecayShift1664 : Nat := 8
abbrev q4PromoHitWeight1664 : Nat := 256
abbrev q4PromoPrewarmInitFreq1664 : Nat := 64
abbrev q4PromoHysteresis1664 : Nat := 128
abbrev q4PromoMaxSwapsPerWindow1664 : Nat := 16

abbrev q4Nvfp4GuStride1664 : Nat := 1048576
abbrev q4Nvfp4DnStride1664 : Nat := 524288

-- ============================================================================
-- 2. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irQ4_16GbUnifiedPoolAdmit1664Expr : BoolExpr :=
  .and (.var "is_nvfp4")
    (.and (.lt (.var "target_resident") (.lit q4Layers1664))
      (.or (.eq (.var "env_mode") (.lit 2))
        (.and (.eq (.var "env_mode") (.lit 1))
          (.and (.eq (.var "planned_slots") (.lit 1))
            (.and (.le (.lit q4UnifiedMinAutoFreeVramMib1664) (.var "free_vram_mib"))
              (.le (.lit q4UnifiedMinAutoHostRamMib1664) (.var "host_avail_mib")))))))

def irQ4_16GbUnifiedPoolAdmit1664Fn : FnDecl :=
  { name := "q4_16gb_unified_pool_admit_1664_ir"
    doc := "SSOT #1664A: admits 40-layer HostPinned + unified hot-expert VRAM pool on 16 GB NVFP4 C=1 while preserving 72/32 GB full-resident, non-NVFP4, multiseq, and env_mode=0 opt-out."
    params :=
      [ ("is_nvfp4", .bool), ("target_resident", .u64), ("env_mode", .u64)
      , ("planned_slots", .u64), ("free_vram_mib", .u64), ("host_avail_mib", .u64) ]
    body := .retBool irQ4_16GbUnifiedPoolAdmit1664Expr }

def irQ4UnifiedPoolHeadroomMib1664Expr : U64Expr :=
  .satAdd (.lit q4UnifiedBaseHeadroomMib1664)
    (.satAdd
      (.ite (.and (.var "has_drafter") (.not (.var "has_verify_snap")))
            (.lit q4UnifiedVerifySnapReserveMib1664) (.lit 0))
      (.satAdd
        (.ite (.and (.var "has_drafter") (.not (.var "has_logits_c4")))
              (.lit q4UnifiedLogitsC4ReserveMib1664) (.lit 0))
        (.ite (.and (.var "has_drafter") (.not (.var "has_verify_pf_scratch")))
              (.lit q4UnifiedPfVerifyReserveMib1664) (.lit 0))))

def irQ4UnifiedPoolHeadroomMib1664Fn : FnDecl :=
  { name := "q4_unified_pool_headroom_mib_1664_ir"
    doc := "SSOT #1664A: order-invariant MiB headroom reserved for lazy verify buffers + CUDA Graphs when allocating UnifiedExpertPool."
    params :=
      [ ("has_drafter", .bool), ("has_verify_snap", .bool)
      , ("has_logits_c4", .bool), ("has_verify_pf_scratch", .bool) ]
    body := .retU64 irQ4UnifiedPoolHeadroomMib1664Expr }

def irQ4DualLutStepEligible1664Expr : BoolExpr :=
  .and (.var "has_dual_pool")
    (.and (.not (.var "use_mxf4_decode"))
      (.and (.eq (.var "active_slot") (.lit 0))
        (.and (.not (.var "loop_active"))
          (.and (.le (.lit 1) (.var "b"))
            (.le (.var "b") (.lit q4DualLutMaxB1664))))))

def irQ4DualLutStepEligible1664Fn : FnDecl :=
  { name := "q4_dual_lut_step_eligible_1664_ir"
    doc := "SSOT #1664A: gates zero-sync device-LUT dual-tier NVFP4 MoE execution for slot 0 FP32-exact B in 1..=16."
    params :=
      [ ("has_dual_pool", .bool), ("use_mxf4_decode", .bool)
      , ("active_slot", .u64), ("loop_active", .bool), ("b", .u64) ]
    body := .retBool irQ4DualLutStepEligible1664Expr }

def irQ4DualLutGraphAllowed1664Expr : BoolExpr :=
  .and (.eq (.var "active_slot") (.lit 0))
    (.and (.not (.var "graph_failed"))
      (.and (.le (.lit 1) (.var "b"))
        (.or (.eq (.var "spilled_layers") (.lit 0))
          (.and (.var "dual_lut_active")
            (.le (.var "b") (.lit q4DualLutMaxB1664))))))

def irQ4DualLutGraphAllowed1664Fn : FnDecl :=
  { name := "q4_dual_lut_graph_allowed_1664_ir"
    doc := "SSOT #1664A: permits full 40-layer CUDA Graph capture/replay when spilled_layers == 0 or zero-sync dual-LUT pool is active for B in 1..=16."
    params :=
      [ ("active_slot", .u64), ("spilled_layers", .u64)
      , ("dual_lut_active", .bool), ("graph_failed", .bool), ("b", .u64) ]
    body := .retBool irQ4DualLutGraphAllowed1664Expr }

def irQ4EffSpilledLayersForSpec1664Expr : U64Expr :=
  .ite (.var "dual_lut_active") (.lit 0) (.var "spilled_layers")

def irQ4EffSpilledLayersForSpec1664Fn : FnDecl :=
  { name := "q4_eff_spilled_layers_for_spec_1664_ir"
    doc := "SSOT #1664A: lifts the legacy K<=3 spilled draft cap when zero-sync dual-LUT 40-layer CUDA Graphs are active."
    params := [("spilled_layers", .u64), ("dual_lut_active", .bool)]
    body := .retU64 irQ4EffSpilledLayersForSpec1664Expr }

def irQ4AcceptedVerifyRows1664Expr : U64Expr :=
  .letU64 "bc" (.min (.var "b") (.lit 256))
    (.ite (.eq (.var "bc") (.lit 0)) (.lit 0)
      (.ite (.var "is_tree") (.lit 1)
        (.ite (.lt (.var "acc") (.var "bc"))
          (.satAdd (.var "acc") (.lit 1))
          (.var "bc"))))

def irQ4AcceptedVerifyRows1664Fn : FnDecl :=
  { name := "q4_accepted_verify_rows_1664_ir"
    doc := "SSOT #1664A: computes the exact accepted verify prefix row count [0, n_valid) so rejected speculative drafts never update LFU counts or evict hot experts."
    params := [("is_tree", .bool), ("acc", .u64), ("b", .u64)]
    body := .retU64 irQ4AcceptedVerifyRows1664Expr }

def irQ4PromoDecayFreq1664Expr : U64Expr :=
  .shr (.satMul (.min (.var "freq") (.lit q4PromoMaxFreq1664)) (.lit q4PromoDecayNum1664))
       q4PromoDecayShift1664

def irQ4PromoDecayFreq1664Fn : FnDecl :=
  { name := "q4_promo_decay_freq_1664_ir"
    doc := "SSOT #1664A: fixed-point ~0.85x (218/256) per-window expert routing frequency decay."
    params := [("freq", .u64)]
    body := .retU64 irQ4PromoDecayFreq1664Expr }

def irQ4PromoHitFreq1664Expr : U64Expr :=
  .min (.lit q4PromoMaxFreq1664)
    (.satAdd (.min (.var "freq") (.lit q4PromoMaxFreq1664))
      (.satMul (.min (.var "hits") (.lit 256)) (.lit q4PromoHitWeight1664)))

def irQ4PromoHitFreq1664Fn : FnDecl :=
  { name := "q4_promo_hit_freq_1664_ir"
    doc := "SSOT #1664A: saturating u16 frequency update adding +256 per accepted token hit."
    params := [("freq", .u64), ("hits", .u64)]
    body := .retU64 irQ4PromoHitFreq1664Expr }

def irQ4PromoBeatsVictim1664Expr : BoolExpr :=
  .le (.satAdd (.min (.var "victim_freq") (.lit q4PromoMaxFreq1664)) (.lit q4PromoHysteresis1664))
      (.min (.var "cand_freq") (.lit q4PromoMaxFreq1664))

def irQ4PromoBeatsVictim1664Fn : FnDecl :=
  { name := "q4_promo_beats_victim_1664_ir"
    doc := "SSOT #1664A: hysteresis-guarded hot-expert promotion predicate (cand_freq >= victim_freq + 128) preventing eviction ping-pong."
    params := [("cand_freq", .u64), ("victim_freq", .u64)]
    body := .retBool irQ4PromoBeatsVictim1664Expr }

def qwen4HotExpertPool1664AFns : List FnDecl :=
  [ irQ4_16GbUnifiedPoolAdmit1664Fn
  , irQ4UnifiedPoolHeadroomMib1664Fn
  , irQ4DualLutStepEligible1664Fn
  , irQ4DualLutGraphAllowed1664Fn
  , irQ4EffSpilledLayersForSpec1664Fn
  , irQ4AcceptedVerifyRows1664Fn
  , irQ4PromoDecayFreq1664Fn
  , irQ4PromoHitFreq1664Fn
  , irQ4PromoBeatsVictim1664Fn ]

-- ============================================================================
-- 3. Formal Layout, Admission, Headroom, Hysteresis & Two-Phase DMA Proofs
-- ============================================================================

/-- Theorem 1 (Per-Window `d_window_top8_ids` Alignment & Sentinel Separation):
    `512 B` per layer (`16 * 8 * 4`) is `128 B` cacheline-aligned, `40` layers fit in `20,480 B`,
    and `q4SlotInFlightOwner1664 = 254` / `q4SlotFreeOwner1664 = 255` are strictly disjoint
    from valid layer indices `0..39` and fit in `u8`. -/
theorem q4_dual_lut_window_layout_and_sentinels_1664 :
    q4DualLutLayerStrideBytes1664 = q4DualLutMaxB1664 * q4TopK1664 * 4 ∧
    q4DualLutWindowBufBytes1664 = q4Layers1664 * q4DualLutLayerStrideBytes1664 ∧
    q4DualLutLayerStrideBytes1664 % 128 = 0 ∧
    q4Layers1664 < q4SlotInFlightOwner1664 ∧
    q4SlotInFlightOwner1664 < q4SlotFreeOwner1664 ∧
    q4SlotFreeOwner1664 ≤ 255 ∧
    q4PromoPrewarmInitFreq1664 + q4PromoHysteresis1664 < q4PromoHitWeight1664 := by
  decide

/-- Theorem 2 (16 GB Unified Pool Admission Soundness & 72/32 GB Non-Interference):
    1. Admission implies `is_nvfp4`, `target_resident < 40`, and either explicit `env_mode = 2`
       or auto `C = 1` with `free_vram_mib >= 4096` and `host_avail_mib >= 22528`.
    2. Full-resident GPUs (`target_resident >= 40`), non-NVFP4 models, and `env_mode = 0`
       always evaluate to `false` (`0` behavior change). -/
theorem ir_q4_16gb_unified_pool_admit_sound_1664 (env : Env) :
    (evalBool env irQ4_16GbUnifiedPoolAdmit1664Expr = true →
      env.boolVal "is_nvfp4" = true ∧
      env.u64Val "target_resident" < q4Layers1664 ∧
      (env.u64Val "env_mode" = 2 ∨
        (env.u64Val "env_mode" = 1 ∧
         env.u64Val "planned_slots" = 1 ∧
         q4UnifiedMinAutoFreeVramMib1664 ≤ env.u64Val "free_vram_mib" ∧
         q4UnifiedMinAutoHostRamMib1664 ≤ env.u64Val "host_avail_mib"))) ∧
    ((env.boolVal "is_nvfp4" = false ∨
      q4Layers1664 ≤ env.u64Val "target_resident" ∨
      env.u64Val "env_mode" = 0) →
      evalBool env irQ4_16GbUnifiedPoolAdmit1664Expr = false) := by
  constructor
  · intro hOk
    simp [irQ4_16GbUnifiedPoolAdmit1664Expr, evalBool, evalU64, u64MaxNat,
      q4Layers1664, q4UnifiedMinAutoFreeVramMib1664, q4UnifiedMinAutoHostRamMib1664] at hOk
    exact hOk
  · intro hDis
    cases hB : evalBool env irQ4_16GbUnifiedPoolAdmit1664Expr
    · rfl
    · exfalso
      simp [irQ4_16GbUnifiedPoolAdmit1664Expr, evalBool, evalU64, u64MaxNat,
        q4Layers1664, q4UnifiedMinAutoFreeVramMib1664, q4UnifiedMinAutoHostRamMib1664] at hB
      rcases hB with ⟨hNv, hTr, hMode⟩
      rcases hDis with hNoNv | hFull | hZero
      · rw [hNoNv] at hNv; cases hNv
      · unfold q4Layers1664 at hFull; omega
      · rcases hMode with h2 | ⟨h1, _⟩ <;> omega

/-- Theorem 3 (Order-Invariant Lazy-Verify VRAM Headroom Bounds):
    Across all 16 combinations of drafter / lazy-verify allocation state, headroom lies in
    `[448, 1392]` MiB, equals `448` when no drafter is loaded (or all verify buffers exist),
    and reserves the full `1392` MiB when a drafter is loaded before verify buffers allocate. -/
theorem ir_q4_unified_pool_headroom_bounds_1664 (env : Env) :
    let h := evalU64 env irQ4UnifiedPoolHeadroomMib1664Expr
    q4UnifiedBaseHeadroomMib1664 ≤ h ∧
    h ≤ q4UnifiedMaxHeadroomMib1664 ∧
    (env.boolVal "has_drafter" = false → h = q4UnifiedBaseHeadroomMib1664) ∧
    ((env.boolVal "has_drafter" = true ∧
      env.boolVal "has_verify_snap" = false ∧
      env.boolVal "has_logits_c4" = false ∧
      env.boolVal "has_verify_pf_scratch" = false) → h = q4UnifiedMaxHeadroomMib1664) := by
  dsimp only []
  simp only [irQ4UnifiedPoolHeadroomMib1664Expr, evalU64, evalBool]
  rcases Bool.eq_false_or_eq_true (env.boolVal "has_drafter") with hD | hD <;>
  rcases Bool.eq_false_or_eq_true (env.boolVal "has_verify_snap") with hS | hS <;>
  rcases Bool.eq_false_or_eq_true (env.boolVal "has_logits_c4") with hL | hL <;>
  rcases Bool.eq_false_or_eq_true (env.boolVal "has_verify_pf_scratch") with hP | hP <;>
  simp only [hD, hS, hL, hP] <;>
  decide

/-- Theorem 4 (Zero-Sync Dual-LUT Step Eligibility & `d_window_top8_ids` Buffer Safety):
    Whenever `q4_dual_lut_step_eligible_1664_ir` holds, `1 <= b <= 16`, `active_slot == 0`,
    `use_mxf4_decode == false`, `loop_active == false`, and for every layer `l < 40`,
    the layer's `[b, 8]` `i32` routed ID slice fits strictly inside the `20,480 B` buffer. -/
theorem ir_q4_dual_lut_step_eligible_in_bounds_1664 (env : Env) (l : Nat)
    (hL : l < q4Layers1664)
    (hElig : evalBool env irQ4DualLutStepEligible1664Expr = true) :
    env.boolVal "has_dual_pool" = true ∧
    env.boolVal "use_mxf4_decode" = false ∧
    env.u64Val "active_slot" = 0 ∧
    env.boolVal "loop_active" = false ∧
    1 ≤ env.u64Val "b" ∧
    env.u64Val "b" ≤ q4DualLutMaxB1664 ∧
    l * q4DualLutLayerStrideBytes1664 + env.u64Val "b" * (q4TopK1664 * 4) ≤
      q4DualLutWindowBufBytes1664 := by
  simp [irQ4DualLutStepEligible1664Expr, evalBool, evalU64, u64MaxNat,
    q4DualLutMaxB1664] at hElig
  rcases hElig with ⟨hPool, hNoMxf4, hSlot, hNoLoop, hB1, hB16⟩
  unfold q4Layers1664 at hL
  refine ⟨hPool, hNoMxf4, hSlot, hNoLoop, hB1, hB16, ?_⟩
  unfold q4DualLutLayerStrideBytes1664 q4TopK1664 q4DualLutWindowBufBytes1664
  omega

/-- Theorem 5 (40-Layer CUDA Graph Eligibility Guard):
    Full-model CUDA Graphs are never captured when `spilled_layers > 0` without `dual_lut_active`,
    never captured on spilled GPUs for `b > 16`, and enabled on `slot 0` for `1 <= b <= 16`
    whenever `dual_lut_active` holds and `graph_failed = false`. -/
theorem ir_q4_dual_lut_graph_allowed_sound_1664 (env : Env) :
    ((0 < env.u64Val "spilled_layers" ∧ env.boolVal "dual_lut_active" = false) →
      evalBool env irQ4DualLutGraphAllowed1664Expr = false) ∧
    ((0 < env.u64Val "spilled_layers" ∧ q4DualLutMaxB1664 < env.u64Val "b") →
      evalBool env irQ4DualLutGraphAllowed1664Expr = false) ∧
    ((env.u64Val "active_slot" = 0 ∧
      env.boolVal "graph_failed" = false ∧
      env.boolVal "dual_lut_active" = true ∧
      1 ≤ env.u64Val "b" ∧
      env.u64Val "b" ≤ q4DualLutMaxB1664) →
      evalBool env irQ4DualLutGraphAllowed1664Expr = true) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ⟨hSp, hNoDual⟩
    cases hB : evalBool env irQ4DualLutGraphAllowed1664Expr
    · rfl
    · exfalso
      simp [irQ4DualLutGraphAllowed1664Expr, evalBool, evalU64, u64MaxNat, hNoDual] at hB
      omega
  · intro ⟨hSp, hWide⟩
    cases hB : evalBool env irQ4DualLutGraphAllowed1664Expr
    · rfl
    · exfalso
      simp [irQ4DualLutGraphAllowed1664Expr, evalBool, evalU64, u64MaxNat, q4DualLutMaxB1664] at hB
      unfold q4DualLutMaxB1664 at hWide
      omega
  · intro ⟨hSlot, hOk, hDual, hB1, hB16⟩
    simp [irQ4DualLutGraphAllowed1664Expr, evalBool, evalU64, u64MaxNat,
      q4DualLutMaxB1664, hSlot, hOk, hDual]
    unfold q4DualLutMaxB1664 at hB16
    omega

/-- Theorem 6 (Effective Spilled Layer Uncap for Speculative `K = 7` Drafting):
    `q4_eff_spilled_layers_for_spec_1664_ir` returns `0` when `dual_lut_active = true` and
    preserves `spilled_layers` verbatim when `dual_lut_active = false`. -/
theorem ir_q4_eff_spilled_layers_for_spec_sound_1664 (env : Env) :
    (env.boolVal "dual_lut_active" = true →
      evalU64 env irQ4EffSpilledLayersForSpec1664Expr = 0) ∧
    (env.boolVal "dual_lut_active" = false →
      evalU64 env irQ4EffSpilledLayersForSpec1664Expr = env.u64Val "spilled_layers") := by
  constructor <;> intro h <;> simp [irQ4EffSpilledLayersForSpec1664Expr, evalU64, evalBool, h, u64MaxNat]

/-- Theorem 7 (Accepted-Only Speculative Prefix Bound — Rejected Draft Isolation):
    For any linear verify window with `1 <= b <= 256`, `1 <= rows <= b`, and whenever
    `acc + 1 < b` (`>= 1` rejected draft token), `rows = acc + 1 < b` so rejected rows
    `[acc + 1, b)` are strictly excluded from frequency updates and promotions. -/
theorem ir_q4_accepted_verify_rows_bounds_1664 (env : Env)
    (hB1 : 1 ≤ env.u64Val "b") (hB256 : env.u64Val "b" ≤ 256) :
    let r := evalU64 env irQ4AcceptedVerifyRows1664Expr
    1 ≤ r ∧
    r ≤ env.u64Val "b" ∧
    ((env.boolVal "is_tree" = false ∧ env.u64Val "acc" + 1 < env.u64Val "b") →
      r = env.u64Val "acc" + 1) := by
  dsimp only []
  simp only [irQ4AcceptedVerifyRows1664Expr, evalU64, evalBool, Env.bindU64, satAdd64]
  have hC256 : u64MaxNat.min 256 = 256 := by decide
  have hC0 : u64MaxNat.min 0 = 0 := by decide
  have hC1 : u64MaxNat.min 1 = 1 := by decide
  have hS1 : (("bc" == "bc") = true) = True := by decide
  have hS2 : (("acc" == "bc") = true) = False := by decide
  have hMax : 256 ≤ u64MaxNat := by decide
  simp only [hC256, hC0, hC1, hS1, hS2, ite_true, ite_false]
  have hMinB : (env.u64Val "b").min 256 = env.u64Val "b" := Nat.min_eq_left hB256
  rw [hMinB]
  have hNe0 : (env.u64Val "b" == 0) = false := by
    cases hEq : (env.u64Val "b" == 0)
    · rfl
    · have hZ := eq_of_beq hEq; omega
  simp only [decide_eq_false (by omega : ¬ env.u64Val "b" = 0), Bool.false_eq_true, ite_false]
  cases hTree : env.boolVal "is_tree"
  · simp only [Bool.false_eq_true, ite_false]
    by_cases hLt : env.u64Val "acc" < env.u64Val "b"
    · simp only [decide_eq_true hLt, ite_true]
      have hClamp : u64MaxNat.min (env.u64Val "acc" + 1) = env.u64Val "acc" + 1 :=
        Nat.min_eq_right (by omega)
      rw [hClamp]
      refine ⟨by omega, by omega, ?_⟩
      intro _; rfl
    · simp only [decide_eq_false hLt, Bool.false_eq_true, ite_false]
      refine ⟨hB1, Nat.le_refl _, ?_⟩
      intro ⟨_, hRej⟩; omega
  · simp only [ite_true]
    refine ⟨Nat.le_refl 1, hB1, ?_⟩
    intro ⟨hF, _⟩; cases hF

/-- Theorem 8 (Fixed-Point Decay Strictly Decreases & `u16` Bounds):
    `q4_promo_decay_freq_1664_ir` maps `0 -> 0`, stays `<= 65535`, and strictly decreases
    every positive `1 <= freq <= 65535` (`decay(freq) < freq`). -/
theorem ir_q4_promo_decay_strict_and_bounded_1664 (env : Env) :
    let d := evalU64 env irQ4PromoDecayFreq1664Expr
    d ≤ q4PromoMaxFreq1664 ∧
    (env.u64Val "freq" = 0 → d = 0) ∧
    (1 ≤ env.u64Val "freq" ∧ env.u64Val "freq" ≤ q4PromoMaxFreq1664 → d < env.u64Val "freq") := by
  dsimp only []
  simp only [irQ4PromoDecayFreq1664Expr, evalU64, satMul64,
    q4PromoMaxFreq1664, q4PromoDecayNum1664, q4PromoDecayShift1664]
  have hC1 : u64MaxNat.min 65535 = 65535 := by decide
  have hC2 : u64MaxNat.min 218 = 218 := by decide
  have hMax : 65535 * 218 ≤ u64MaxNat := by decide
  have hNatMin : ∀ x : Nat, x ≤ u64MaxNat → u64MaxNat.min x = x := by
    intro x hx; simp only [Nat.min_def]; split <;> omega
  simp only [hC1, hC2]
  have hFLe : (env.u64Val "freq").min 65535 ≤ 65535 := Nat.min_le_right _ 65535
  rw [hNatMin _ (by omega : (env.u64Val "freq").min 65535 * 218 ≤ u64MaxNat)]
  have hDiv : ((env.u64Val "freq").min 65535 * 218) / 2 ^ 8 =
      ((env.u64Val "freq").min 65535 * 218) / 256 := rfl
  change ((env.u64Val "freq").min 65535 * 218) / 256 ≤ 65535 ∧
    (env.u64Val "freq" = 0 → ((env.u64Val "freq").min 65535 * 218) / 256 = 0) ∧
    (1 ≤ env.u64Val "freq" ∧ env.u64Val "freq" ≤ 65535 →
      ((env.u64Val "freq").min 65535 * 218) / 256 < env.u64Val "freq")
  simp only [Nat.min_def]
  split <;> omega

/-- Theorem 9 (Hit Saturation & Anti-Ping-Pong Hysteresis Asymmetry):
    1. `q4_promo_hit_freq_1664_ir` is `<= 65535`, and a single accepted hit (`hits >= 1`)
       from `0` reaches `>= 256`, strictly beating `prewarm_init (64) + hysteresis (128) = 192`.
    2. `q4_promo_beats_victim_1664_ir` is strictly asymmetric: if `cand` beats `vic`,
       `vic` cannot beat `cand` (eliminating 2-slot eviction oscillation). -/
theorem ir_q4_promo_hit_and_hysteresis_no_pingpong_1664 (env : Env) :
    evalU64 env irQ4PromoHitFreq1664Expr ≤ q4PromoMaxFreq1664 ∧
    (1 ≤ env.u64Val "hits" →
      q4PromoPrewarmInitFreq1664 + q4PromoHysteresis1664 ≤ evalU64 env irQ4PromoHitFreq1664Expr) ∧
    (evalBool env irQ4PromoBeatsVictim1664Expr = true →
      (env.u64Val "cand_freq").min q4PromoMaxFreq1664 >
        (env.u64Val "victim_freq").min q4PromoMaxFreq1664) := by
  have hC65 : u64MaxNat.min 65535 = 65535 := by decide
  have hC256 : u64MaxNat.min 256 = 256 := by decide
  have hC128 : u64MaxNat.min 128 = 128 := by decide
  have hMax1 : 256 * 256 ≤ u64MaxNat := by decide
  have hMax2 : 65535 + 256 * 256 ≤ u64MaxNat := by decide
  have hMax3 : 65535 + 128 ≤ u64MaxNat := by decide
  have hNatMin : ∀ x : Nat, x ≤ u64MaxNat → u64MaxNat.min x = x := by
    intro x hx; simp only [Nat.min_def]; split <;> omega
  refine ⟨?_, ?_, ?_⟩
  · simp only [irQ4PromoHitFreq1664Expr, evalU64, q4PromoMaxFreq1664, hC65]
    exact Nat.min_le_left 65535 _
  · intro hHits
    simp only [irQ4PromoHitFreq1664Expr, evalU64, satAdd64, satMul64,
      q4PromoMaxFreq1664, q4PromoHitWeight1664, q4PromoPrewarmInitFreq1664,
      q4PromoHysteresis1664, hC65, hC256]
    have hHMin : 1 ≤ (env.u64Val "hits").min 256 := Nat.le_min.mpr ⟨hHits, by decide⟩
    have hMulGe : 256 ≤ u64MaxNat.min ((env.u64Val "hits").min 256 * 256) :=
      Nat.le_min.mpr ⟨by decide, by omega⟩
    have hAddGe : 256 ≤ u64MaxNat.min ((env.u64Val "freq").min 65535 +
        u64MaxNat.min ((env.u64Val "hits").min 256 * 256)) :=
      Nat.le_min.mpr ⟨by decide, by omega⟩
    exact Nat.le_min.mpr ⟨by decide, by omega⟩
  · intro hBeat
    simp only [irQ4PromoBeatsVictim1664Expr, evalBool, evalU64, satAdd64,
      q4PromoMaxFreq1664, q4PromoHysteresis1664, hC65, hC128] at hBeat
    have hBeat' := of_decide_eq_true hBeat
    have hVLe : (env.u64Val "victim_freq").min 65535 ≤ 65535 := Nat.min_le_right _ 65535
    have hEqV : u64MaxNat.min ((env.u64Val "victim_freq").min 65535 + 128) =
        (env.u64Val "victim_freq").min 65535 + 128 :=
      hNatMin _ (by omega)
    rw [hEqV] at hBeat'
    simp only [q4PromoMaxFreq1664]
    omega

-- ============================================================================
-- 4. Two-Phase Non-Aliasing Slot State Machine & Dual-LUT Kernel Offset Proofs
-- ============================================================================

inductive SlotState1664 where
  | free
  | resident (l e : Nat)
  | inFlightDma (newL newE : Nat)
  deriving DecidableEq, Repr

/-- Exact two-way bijection between device `slot_lut` and `resident` VRAM pool slots. -/
def SlotBijection1664 (cap : Nat) (st : Nat → SlotState1664)
    (lut : Nat → Nat → Option Nat) : Prop :=
  ∀ l e s, l < q4Layers1664 → e < q4Experts1664 →
    (lut l e = some s ↔ (s < cap ∧ st s = .resident l e))

/-- Phase 1 transition: unmap victim's old `(ol, oe)` (if resident) and mark `vic` as `inFlightDma`. -/
def beginPromoState1664 (st : Nat → SlotState1664) (vic nl ne : Nat) : Nat → SlotState1664 :=
  fun s => if s = vic then .inFlightDma nl ne else st s

def beginPromoLut1664 (st : Nat → SlotState1664) (lut : Nat → Nat → Option Nat)
    (vic : Nat) : Nat → Nat → Option Nat :=
  fun l e =>
    match st vic with
    | .resident ol oe => if l = ol ∧ e = oe then none else lut l e
    | _ => lut l e

/-- Phase 2 transition: after `cuEventQuery(ev_promo_done) == CUDA_SUCCESS`, mark `vic` `resident`
    and publish `lut[nl][ne] := some vic`. -/
def retirePromoState1664 (st : Nat → SlotState1664) (vic nl ne : Nat) : Nat → SlotState1664 :=
  fun s => if s = vic then .resident nl ne else st s

def retirePromoLut1664 (lut : Nat → Nat → Option Nat) (vic nl ne : Nat) :
    Nat → Nat → Option Nat :=
  fun l e => if l = nl ∧ e = ne then some vic else lut l e

/-- Theorem 10 (Phase 1 Unmap Preserves Bijection & Guarantees Zero Compute/DMA Slot Race):
    Transitioning a `free` or `resident` victim slot `vic` to `inFlightDma nl ne` while unmapping
    its previous owner preserves `SlotBijection1664` AND ensures `∀ l e, lut' l e ≠ some vic`
    (so no GPU kernel on `compute_stream` can read `vic` while `h2d_stream` writes `vic`). -/
theorem two_phase_begin_promo_sound_and_dma_disjoint_1664
    (cap : Nat) (st : Nat → SlotState1664) (lut : Nat → Nat → Option Nat)
    (vic nl ne : Nat)
    (hBij : SlotBijection1664 cap st lut)
    (hVic : vic < cap)
    (hNotInFlight : st vic = .free ∨ ∃ ol oe, ol < q4Layers1664 ∧ oe < q4Experts1664 ∧ st vic = .resident ol oe) :
    let st' := beginPromoState1664 st vic nl ne
    let lut' := beginPromoLut1664 st lut vic
    SlotBijection1664 cap st' lut' ∧
    (∀ l e, l < q4Layers1664 → e < q4Experts1664 → lut' l e ≠ some vic) := by
  dsimp only []
  have hBij' : SlotBijection1664 cap (beginPromoState1664 st vic nl ne) (beginPromoLut1664 st lut vic) := by
    intro l e s hL hE
    rcases hNotInFlight with hFree | ⟨ol, oe, _, _, hRes⟩
    · simp only [beginPromoLut1664, beginPromoState1664, hFree]
      constructor
      · intro hLut
        have ⟨hSCap, hStS⟩ := (hBij l e s hL hE).mp hLut
        have hNe : s ≠ vic := by
          intro hEq; rw [hEq, hFree] at hStS; cases hStS
        simp [hSCap, hNe, hStS]
      · intro ⟨hSCap, hSt'⟩
        by_cases hEq : s = vic
        · simp [hEq] at hSt'
        · simp [hEq] at hSt'
          exact (hBij l e s hL hE).mpr ⟨hSCap, hSt'⟩
    · simp only [beginPromoLut1664, beginPromoState1664, hRes]
      by_cases hMatch : l = ol ∧ e = oe
      · simp only [hMatch, and_self, ite_true, reduceCtorEq, false_iff, not_and]
        intro _ hSt'
        by_cases hEq : s = vic
        · simp [hEq] at hSt'
        · simp [hEq] at hSt'
          rcases hMatch with ⟨rfl, rfl⟩
          have hL1 := (hBij l e s hL hE).mpr ⟨by omega, hSt'⟩
          have hL2 := (hBij l e vic hL hE).mpr ⟨hVic, hRes⟩
          rw [hL1] at hL2
          cases hL2
          exact hEq rfl
      · simp only [hMatch, ite_false]
        constructor
        · intro hLut
          have ⟨hSCap, hStS⟩ := (hBij l e s hL hE).mp hLut
          have hNe : s ≠ vic := by
            intro hEq
            rw [hEq, hRes] at hStS
            cases hStS
            exact hMatch ⟨rfl, rfl⟩
          simp [hSCap, hNe, hStS]
        · intro ⟨hSCap, hSt'⟩
          by_cases hEq : s = vic
          · simp [hEq] at hSt'
          · simp [hEq] at hSt'
            exact (hBij l e s hL hE).mpr ⟨hSCap, hSt'⟩
  refine ⟨hBij', ?_⟩
  intro l e hL hE hAliased
  have ⟨_, hRes'⟩ := (hBij' l e vic hL hE).mp hAliased
  simp [beginPromoState1664] at hRes'

/-- Theorem 11 (Phase 2 Retire Restores Two-Way Bijection Without Duplicate Slot Aliasing):
    Once `h2d_stream` completes (`st vic = inFlightDma nl ne` and `(nl, ne)` is currently unmapped),
    retiring `vic` into `resident nl ne` and publishing `lut[nl][ne] := some vic` preserves
    `SlotBijection1664` across all `40 × 256` experts. -/
theorem two_phase_retire_promo_restores_bijection_1664
    (cap : Nat) (st : Nat → SlotState1664) (lut : Nat → Nat → Option Nat)
    (vic nl ne : Nat)
    (hBij : SlotBijection1664 cap st lut)
    (hVic : vic < cap)
    (hInF : st vic = .inFlightDma nl ne)
    (hUnmapped : lut nl ne = none) :
    let st'' := retirePromoState1664 st vic nl ne
    let lut'' := retirePromoLut1664 lut vic nl ne
    SlotBijection1664 cap st'' lut'' ∧ lut'' nl ne = some vic := by
  dsimp only []
  refine ⟨?_, by simp [retirePromoLut1664]⟩
  intro l e s hL hE
  simp only [retirePromoLut1664, retirePromoState1664]
  by_cases hMatch : l = nl ∧ e = ne
  · rcases hMatch with ⟨rfl, rfl⟩
    simp only [and_self, ite_true, Option.some.injEq]
    constructor
    · intro hEq; subst hEq; simp [hVic]
    · intro ⟨hSCap, hSt''⟩
      by_cases hEq : s = vic
      · exact hEq.symm
      · simp [hEq] at hSt''
        have hSome := (hBij l e s hL hE).mpr ⟨hSCap, hSt''⟩
        rw [hUnmapped] at hSome
        cases hSome
  · simp only [hMatch, ite_false]
    constructor
    · intro hLut
      have ⟨hSCap, hStS⟩ := (hBij l e s hL hE).mp hLut
      have hNe : s ≠ vic := by
        intro hEq; rw [hEq, hInF] at hStS; cases hStS
      simp [hSCap, hNe, hStS]
    · intro ⟨hSCap, hSt''⟩
      by_cases hEq : s = vic
      · simp [hEq] at hSt''
        exact False.elim (hMatch ⟨hSt''.1.symm, hSt''.2.symm⟩)
      · simp [hEq] at hSt''
        exact (hBij l e s hL hE).mpr ⟨hSCap, hSt''⟩

/-- Theorem 12 (Dual-Tier Device-LUT Kernel Byte-Offset Bounds):
    For any VRAM hit (`sl < cap`) or `HostPinned` cold miss (`orig_e < 256`), both
    `q4_moe_nvfp4_up_dual_1664` (`1 MiB` stride) and `q4_moe_nvfp4_down_dual_1664` (`512 KiB` stride)
    remain strictly within their respective VRAM pool and `256`-expert `HostPinned` allocations. -/
theorem dual_lut_kernel_offset_bounds_1664
    (cap sl orig_e : Nat) (hSl : sl < cap) (hOrig : orig_e < q4Experts1664) :
    (sl + 1) * q4Nvfp4GuStride1664 ≤ cap * q4Nvfp4GuStride1664 ∧
    (sl + 1) * q4Nvfp4DnStride1664 ≤ cap * q4Nvfp4DnStride1664 ∧
    (orig_e + 1) * q4Nvfp4GuStride1664 ≤ q4Experts1664 * q4Nvfp4GuStride1664 ∧
    (orig_e + 1) * q4Nvfp4DnStride1664 ≤ q4Experts1664 * q4Nvfp4DnStride1664 := by
  refine ⟨Nat.mul_le_mul_right _ (by omega), Nat.mul_le_mul_right _ (by omega),
          Nat.mul_le_mul_right _ (by omega), Nat.mul_le_mul_right _ (by omega)⟩

end LeanSonic.Proofs.Qwen4HotExpertPool1664A
