/-
  LeanSonic — Independent Aeneas/Charon Rust->LLBC->Lean Refinement Proofs (Issue #1499)
  ======================================================================================
  Bridges the compiler-extracted Aeneas Lean functions (`LeansonicPilot1499.lean`, generated
  directly from production `crates/leansonic-core` via Charon `9e193f03` + Aeneas `2e3d4488`)
  directly to the existing LeanSonic SSOT modules (`spec/LeanSonic/...`) WITHOUT duplicating
  any specification or modifying Gate 0 / `spec/` / `Cargo.toml`.

  Part A — Generated `LowRustIR` Round-Trip Verification (`#1490` / `#1488`):
    1. `aeneas_dory2_tier_rows_remaining_1490_exact`      — total `Result.ok`, exact across all `U64`
    2. `aeneas_dory2_tier_rows_remaining_1490_boundaries` — exact at `0, 511, 512, 2047, 2048, 8191, 8192, u64::MAX`
    3. `aeneas_dory2_spec_bcap_1490_exact`                — total `Result.ok`, exact across all `2^192` `U64` triples (incl. `u64::MAX`!)
    4. `aeneas_dory2_spec_bcap_1490_matches_low_ir_eval`  — closes full loop with `LowRustIR.evalU64` (`#1488`)

  Part B — Hand-Written Safe Rust (`vram_admission.rs`) Verification (`#464`, `#637`, `#707`, `#761`):
    5. `aeneas_effective_memory_budget_exact`             — total `Result.ok`, exact match with `rustEffectiveMemoryBudget`
    6. `aeneas_memory_plan_fits_exact_64bit`              — total `Result.ok`, exact match with `rustMemoryPlanFits` (64-bit `usize`)
    7. `aeneas_saturating_mul_exact_64bit`                — transparently extracted `libcore` `saturating_mul` (0 axioms!)
    8. `aeneas_kv_footprint_bytes_exact_64bit`            — total `Result.ok`, exact match with `rustKvFootprintBytes` + `Nat` no-overflow/saturation
    9. `aeneas_ledger_release_exact`                      — `&mut self` state transition matches `ledgerRelease` + preserves budget + clamps to 0
   10. `aeneas_ledger_try_reserve_checked_exact_64bit`    — `&mut self` + `checked_add` + `Result` exact refinement of unbounded `Nat` `ledgerTryReserve`
                                                            + strict state preservation (`l' = l`) on every error (`Overflow` & `ExceedsBudget`)
   11. `aeneas_ledger_try_reserve_rejects_usize_max_overflow` — concrete `usize::MAX` overflow rejection & state-invariance theorem
-/

import Aeneas
import LeanSonicAeneasPilot.LeansonicPilot1499
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
import LeanSonic.Proofs.Dory2SpecWidthAndColdDraft1490_1491
import LeanSonic.Proofs.VramAdmission
import LeanSonic.Proofs.CrossSkuPortability
import LeanSonic.Generated.VramAdmissionRustModel
import LeanSonic.Proofs.VramAdmissionRefinement

namespace LeanSonicAeneasPilot.RefinementProofs

open Aeneas Aeneas.Std Result
open LeanSonicAeneasPilot
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.Dory2LiveKvAndGrammar1453_1454
open LeanSonic.Proofs.Dory2SpecWidthAndColdDraft1490_1491
open LeanSonic.Proofs.VramAdmission
open LeanSonic.Proofs.CrossSkuPortability
open LeanSonic.Generated.VramAdmissionRustModel
open LeanSonic.Proofs.VramAdmissionRefinement

-- ============================================================================
-- 0. Bridge Maps & Scalar Helper Lemmas (64-bit `usize` explicit hypothesis)
-- ============================================================================

private abbrev U64M : Nat := LeanSonic.Generated.VramAdmissionRustModel.u64MaxNat

def toSpecTopology :
    generated_sku_portability.MemoryTopology → LeanSonic.Proofs.CrossSkuPortability.MemoryTopology
  | .DiscreteVram  => .discreteVram
  | .UnifiedMemory => .unifiedMemory

def toSpecKvMode :
    vram_admission.KvMode → LeanSonic.Proofs.VramAdmission.KvMode
  | .DenseFp16  => .denseFp16
  | .DenseInt8  => .denseInt8
  | .DenseNvfp4 => .denseNvfp4
  | .BasinKv    => .basinKv

def toSpecFootprint (fp : vram_admission.ModelFootprint) :
    LeanSonic.Proofs.VramAdmission.ModelFootprint :=
  { fixedWeightsBytes    := fp.fixed_weights_bytes.val
  , expertLayers         := fp.expert_layers.val
  , bytesPerExpertLayer  := fp.bytes_per_expert_layer.val
  , unembedBytes         := fp.unembed_bytes.val
  , certHeadProxyBytes   := fp.cert_head_proxy_bytes.val
  , kvBytesPerTokenFp16  := fp.kv_bytes_per_token_fp16.val
  , kvBytesPerTokenInt8  := fp.kv_bytes_per_token_int8.val
  , kvBytesPerTokenNvfp4 := fp.kv_bytes_per_token_nvfp4.val
  , basinKvBytesPerSeq   := fp.basin_kv_bytes_per_seq.val
  , peakScratchBytes     := fp.peak_scratch_bytes.val
  , reserveBytes         := fp.reserve_bytes.val
  , isFlist              := fp.is_flist }

def toSpecLedger (l : vram_admission.VramBudgetLedger) :
    LeanSonic.Proofs.VramAdmission.VramLedger :=
  { budgetBytes    := l.budget_bytes.val
  , committedBytes := l.committed_bytes.val }

private theorem u64_max_eq : UScalar.max .U64 = U64M := by
  rw [UScalar.max]
  decide

private theorem u64_val_lt (x : Std.U64) : x.val < 2 ^ 64 := x.bv.isLt

private theorem u64_val_le (x : Std.U64) : x.val ≤ U64M := by
  have hlt := u64_val_lt x
  change x.val ≤ 18446744073709551615
  omega

private theorem usize_numBits_of_64 (h64 : System.Platform.numBits = 64) :
    UScalarTy.Usize.numBits = 64 := h64

private theorem usize_max_of_64 (h64 : System.Platform.numBits = 64) :
    UScalar.max .Usize = U64M := by
  rw [UScalar.max, usize_numBits_of_64 h64]
  decide

private theorem usize_max_const_of_64 (h64 : System.Platform.numBits = 64) :
    Usize.max = U64M := by
  rw [Usize.max, Usize.numBits, usize_numBits_of_64 h64]
  decide

private theorem usize_val_le_of_64 (h64 : System.Platform.numBits = 64) (x : Std.Usize) :
    x.val ≤ U64M := by
  have hlt : x.val < 2 ^ UScalarTy.Usize.numBits := x.bv.isLt
  rw [usize_numBits_of_64 h64] at hlt
  change x.val ≤ 18446744073709551615
  omega

private theorem u64_saturating_sub_val (x y : Std.U64) :
    (core.num.U64.saturating_sub x y).val = x.val - y.val := by
  change (BitVec.ofNat 64 (Max.max 0 (x.val - y.val))).toNat = x.val - y.val
  rw [BitVec.toNat_ofNat]
  have hx : x.val < 2 ^ 64 := x.bv.isLt
  have hmax : Max.max 0 (x.val - y.val) = x.val - y.val := Nat.max_eq_right (Nat.zero_le _)
  rw [hmax]
  exact Nat.mod_eq_of_lt (by omega)

private theorem u64_saturating_add_val (x y : Std.U64) :
    (core.num.U64.saturating_add x y).val = Nat.min (x.val + y.val) U64M := by
  change (BitVec.ofNat 64 (Min.min (UScalar.max .U64) (x.val + y.val))).toNat =
    Nat.min (x.val + y.val) U64M
  rw [u64_max_eq, BitVec.toNat_ofNat]
  have hmin : Min.min U64M (x.val + y.val) = Nat.min (x.val + y.val) U64M := by
    simp only [Min.min, Nat.min_def]
    split <;> split <;> omega
  rw [hmin]
  have hlt : Nat.min (x.val + y.val) U64M < 2 ^ 64 := by
    have h1 : Nat.min (x.val + y.val) U64M ≤ U64M := Nat.min_le_right _ _
    have h2 : U64M < 2 ^ 64 := by decide
    omega
  exact Nat.mod_eq_of_lt hlt

private theorem usize_saturating_sub_val (x y : Std.Usize) :
    (core.num.Usize.saturating_sub x y).val = x.val - y.val := by
  change (BitVec.ofNat System.Platform.numBits (Max.max 0 (x.val - y.val))).toNat = x.val - y.val
  rw [BitVec.toNat_ofNat]
  have hx : x.val < 2 ^ System.Platform.numBits := x.bv.isLt
  have hmax : Max.max 0 (x.val - y.val) = x.val - y.val := Nat.max_eq_right (Nat.zero_le _)
  rw [hmax]
  exact Nat.mod_eq_of_lt (by omega)

private theorem usize_saturating_add_val_64 (h64 : System.Platform.numBits = 64)
    (x y : Std.Usize) :
    (core.num.Usize.saturating_add x y).val = rustSaturatingAdd x.val y.val := by
  change (BitVec.ofNat UScalarTy.Usize.numBits (Min.min (UScalar.max .Usize) (x.val + y.val))).toNat =
    rustSaturatingAdd x.val y.val
  rw [usize_max_of_64 h64, usize_numBits_of_64 h64, BitVec.toNat_ofNat]
  unfold rustSaturatingAdd
  have hmin : Min.min U64M (x.val + y.val) = Nat.min (x.val + y.val) U64M := by
    simp only [Min.min, Nat.min_def]
    split <;> split <;> omega
  rw [hmin]
  have hlt : Nat.min (x.val + y.val) U64M < 2 ^ 64 := by
    have h1 : Nat.min (x.val + y.val) U64M ≤ U64M := Nat.min_le_right _ _
    have h2 : U64M < 2 ^ 64 := by decide
    omega
  exact Nat.mod_eq_of_lt hlt

private theorem usize_max_val_of_64 (h64 : System.Platform.numBits = 64) :
    core.num.Usize.MAX.val = U64M := by
  simp [core.num.Usize.MAX, usize_max_const_of_64 h64]

-- ============================================================================
-- PART A: Generated `LowRustIR` Round-Trip Verification (`#1490` / `#1488`)
-- ============================================================================

/-- **Theorem A1 (`aeneas_dory2_tier_rows_remaining_1490_exact`)**:
    The Charon+Aeneas extraction of production `dory2_tier_rows_remaining_1490_ir`
    always terminates with `Result.ok r` (no panic/overflow) and equals the Lean SSOT
    `dory2TierRowsRemaining1490 pos.val` identically for EVERY `pos : Std.U64`. -/
theorem aeneas_dory2_tier_rows_remaining_1490_exact (pos : Std.U64) :
    ∃ r : Std.U64,
      generated_low_ir.dory2_tier_rows_remaining_1490_ir pos = ok r ∧
      r.val = dory2TierRowsRemaining1490 pos.val := by
  unfold generated_low_ir.dory2_tier_rows_remaining_1490_ir
    dory2TierRowsRemaining1490 dory2SplitKvTier0End1490
    dory2SplitKvTier1End1490 dory2SplitKvTier2End1490 dory2MaxVerifyB1454
  by_cases h0 : pos < 512#u64
  · refine ⟨core.num.U64.saturating_sub 512#u64 pos, by simp [h0], ?_⟩
    have h0' : pos.val < 512 := h0
    simp [h0', u64_saturating_sub_val]
  · have h0' : ¬ (pos.val < 512) := h0
    by_cases h1 : pos < 2048#u64
    · refine ⟨core.num.U64.saturating_sub 2048#u64 pos, by simp [h0, h1], ?_⟩
      have h1' : pos.val < 2048 := h1
      simp [h0', h1', u64_saturating_sub_val]
    · have h1' : ¬ (pos.val < 2048) := h1
      by_cases h2 : pos < 8192#u64
      · refine ⟨core.num.U64.saturating_sub 8192#u64 pos, by simp [h0, h1, h2], ?_⟩
        have h2' : pos.val < 8192 := h2
        simp [h0', h1', h2', u64_saturating_sub_val]
      · have h2' : ¬ (pos.val < 8192) := h2
        refine ⟨8#u64, by simp [h0, h1, h2], ?_⟩
        simp [h0', h1', h2']

/-- **Theorem A2 (`aeneas_dory2_tier_rows_remaining_1490_boundaries`)**:
    Exact boundary checks at `0, 511, 512, 2047, 2048, 8191, 8192, u64::MAX`
    (catches any off-by-one boundary mutation such as `512 -> 511`). -/
theorem aeneas_dory2_tier_rows_remaining_1490_boundaries :
    generated_low_ir.dory2_tier_rows_remaining_1490_ir 0#u64 = ok 512#u64 ∧
    generated_low_ir.dory2_tier_rows_remaining_1490_ir 511#u64 = ok 1#u64 ∧
    generated_low_ir.dory2_tier_rows_remaining_1490_ir 512#u64 = ok 1536#u64 ∧
    generated_low_ir.dory2_tier_rows_remaining_1490_ir 2047#u64 = ok 1#u64 ∧
    generated_low_ir.dory2_tier_rows_remaining_1490_ir 2048#u64 = ok 6144#u64 ∧
    generated_low_ir.dory2_tier_rows_remaining_1490_ir 8191#u64 = ok 1#u64 ∧
    generated_low_ir.dory2_tier_rows_remaining_1490_ir 8192#u64 = ok 8#u64 ∧
    generated_low_ir.dory2_tier_rows_remaining_1490_ir 18446744073709551615#u64 = ok 8#u64 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (unfold generated_low_ir.dory2_tier_rows_remaining_1490_ir; rfl)

/-- Helper: `max_ctx - min(pos + 1, U64M) = max_ctx - (pos + 1)` for all 64-bit `max_ctx, pos`.
    Crucially, even at `pos = u64::MAX`, `max_ctx ≤ u64::MAX` forces BOTH sides to `0`! -/
private theorem u64_headroom_exact_all (pos max_ctx : Std.U64) :
    max_ctx.val - Nat.min (pos.val + 1) U64M = max_ctx.val - (pos.val + 1) := by
  have hp := u64_val_le pos
  have hm := u64_val_le max_ctx
  simp only [Nat.min_def]
  split <;> omega

/-- **Theorem A3 (`aeneas_dory2_spec_bcap_1490_exact`)**:
    The Charon+Aeneas extraction of production `dory2_spec_bcap_1490_ir` always terminates
    with `Result.ok r` and equals the unbounded Lean SSOT `dory2SpecBcap1490 rem.val pos.val max_ctx.val`
    for ALL `2^192` triples `(rem, pos, max_ctx) : Std.U64 × Std.U64 × Std.U64` — INCLUDING
    `pos = u64::MAX`, `max_ctx = u64::MAX`, and all Split-KV tier boundaries! -/
theorem aeneas_dory2_spec_bcap_1490_exact (rem pos max_ctx : Std.U64) :
    ∃ r : Std.U64,
      generated_low_ir.dory2_spec_bcap_1490_ir rem pos max_ctx = ok r ∧
      r.val = dory2SpecBcap1490 rem.val pos.val max_ctx.val := by
  unfold generated_low_ir.dory2_spec_bcap_1490_ir dory2SpecBcap1490
  simp only [lift, bind_ok]
  set i : Std.U64 := core.num.U64.saturating_add pos 1#u64
  set b : Std.U64 := core.num.U64.saturating_sub max_ctx i
  have hb : b.val = max_ctx.val - (pos.val + 1) := by
    change (core.num.U64.saturating_sub max_ctx (core.num.U64.saturating_add pos 1#u64)).val = _
    rw [u64_saturating_sub_val, u64_saturating_add_val]
    have h1 : (1#u64 : Std.U64).val = 1 := rfl
    rw [h1]
    exact u64_headroom_exact_all pos max_ctx
  set a : Std.U64 := if rem ≤ b then rem else b
  have ha_eq : (if rem ≤ b then ok rem else ok b) = ok a := by
    by_cases h : rem ≤ b <;> simp [a, h]
  have ha_val : a.val = Nat.min rem.val (max_ctx.val - (pos.val + 1)) := by
    by_cases h : rem ≤ b
    · have h' : rem.val ≤ b.val := h
      simp [a, h, Nat.min_def, hb] at h' ⊢; omega
    · have h' : ¬ (rem.val ≤ b.val) := h
      simp [a, h, Nat.min_def, hb] at h' ⊢; omega
  rcases aeneas_dory2_tier_rows_remaining_1490_exact pos with ⟨t, ht_eq, ht_val⟩
  have htier_body :
      (if pos < 512#u64 then ok (core.num.U64.saturating_sub 512#u64 pos)
       else if pos < 2048#u64 then ok (core.num.U64.saturating_sub 2048#u64 pos)
       else if pos < 8192#u64 then ok (core.num.U64.saturating_sub 8192#u64 pos)
       else ok 8#u64) = ok t := ht_eq
  set b1 : Std.U64 := if t ≤ 8#u64 then t else 8#u64
  have hb1_eq : (if t ≤ 8#u64 then ok t else ok 8#u64) = ok b1 := by
    by_cases h : t ≤ 8#u64 <;> simp [b1, h]
  have h8 : (8#u64 : Std.U64).val = 8 := rfl
  have hb1_val : b1.val = Nat.min (dory2TierRowsRemaining1490 pos.val) dory2MaxVerifyB1454 := by
    unfold dory2MaxVerifyB1454
    by_cases h : t ≤ 8#u64
    · have h' : t.val ≤ 8 := h
      simp [b1, h, Nat.min_def, ht_val] at h' ⊢; omega
    · have h' : ¬ (t.val ≤ 8) := h
      simp [b1, h, Nat.min_def, ht_val, h8] at h' ⊢; omega
  set res : Std.U64 := if a ≤ b1 then a else b1
  have hres_eq : (if a ≤ b1 then ok a else ok b1) = ok res := by
    by_cases h : a ≤ b1 <;> simp [res, h]
  refine ⟨res, ?_, ?_⟩
  · have htier_eq :
      (if pos < 512#u64 then ok (core.num.U64.saturating_sub 512#u64 pos)
       else if pos < 2048#u64 then ok (core.num.U64.saturating_sub 2048#u64 pos)
       else if pos < 8192#u64 then ok (core.num.U64.saturating_sub 8192#u64 pos)
       else ok 8#u64) = ok t := htier_body
    rw [ha_eq, bind_ok, htier_eq, bind_ok, hb1_eq, bind_ok, hres_eq]
  · by_cases h : a ≤ b1
    · have h' : a.val ≤ b1.val := h
      simp [res, h, Nat.min_def, ha_val, hb1_val] at h' ⊢; omega
    · have h' : ¬ (a.val ≤ b1.val) := h
      simp [res, h, Nat.min_def, ha_val, hb1_val] at h' ⊢; omega

/-- **Theorem A4 (`aeneas_dory2_spec_bcap_1490_matches_low_ir_eval`)**:
    Closes the full independent round-trip loop (`#1488` LowRustIR forward semantics ↔
    Charon+Aeneas MIR backward semantics ↔ Lean SSOT) for `dory2_spec_bcap_1490_ir`. -/
theorem aeneas_dory2_spec_bcap_1490_matches_low_ir_eval
    (rem pos max_ctx : Std.U64) (hPos1 : pos.val + 1 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    ∃ r : Std.U64,
      generated_low_ir.dory2_spec_bcap_1490_ir rem pos max_ctx = ok r ∧
      r.val = evalU64
        { u64Val := fun k =>
            if k == "rem" then rem.val
            else if k == "pos" then pos.val
            else if k == "max_ctx" then max_ctx.val
            else 0
          boolVal := fun _ => false }
        irDory2SpecBcap1490Expr := by
  rcases aeneas_dory2_spec_bcap_1490_exact rem pos max_ctx with ⟨r, hr, hval⟩
  refine ⟨r, hr, ?_⟩
  have hir := ir_dory2_spec_bcap_1490_exact rem.val pos.val max_ctx.val hPos1
  omega

-- ============================================================================
-- PART B: Hand-Written Safe Rust (`vram_admission.rs`) Verification
-- ============================================================================

/-- **Theorem B1 (`aeneas_effective_memory_budget_exact`)**:
    Charon+Aeneas extraction of production `vram_admission::effective_memory_budget`
    always returns `Result.ok (v, h)` and matches `rustEffectiveMemoryBudget` identically
    (holds for ALL `Usize` inputs without needing overflow preconditions). -/
theorem aeneas_effective_memory_budget_exact
    (freeVram freeHost vramRes hostRes : Std.Usize)
    (topo : generated_sku_portability.MemoryTopology) :
    ∃ p : Std.Usize × Std.Usize,
      vram_admission.effective_memory_budget freeVram freeHost vramRes hostRes topo = ok p ∧
      (p.1.val, p.2.val) =
        rustEffectiveMemoryBudget freeVram.val freeHost.val vramRes.val hostRes.val
          (toSpecTopology topo) := by
  cases topo with
  | DiscreteVram =>
    unfold vram_admission.effective_memory_budget toSpecTopology rustEffectiveMemoryBudget
      rustSaturatingSub
    refine ⟨(core.num.Usize.saturating_sub freeVram vramRes,
             core.num.Usize.saturating_sub freeHost hostRes), ?_, ?_⟩
    · simp [lift]
    · simp [usize_saturating_sub_val]
  | UnifiedMemory =>
    unfold vram_admission.effective_memory_budget toSpecTopology rustEffectiveMemoryBudget
      rustSaturatingSub
    set sp : Std.Usize := if freeVram ≤ freeHost then freeVram else freeHost
    have hsp_eq : (if freeVram ≤ freeHost then ok freeVram else ok freeHost) = ok sp := by
      by_cases h : freeVram ≤ freeHost <;> simp [sp, h]
    have hsp_val : sp.val = if freeVram.val ≤ freeHost.val then freeVram.val else freeHost.val := by
      by_cases h : freeVram ≤ freeHost
      · have h' : freeVram.val ≤ freeHost.val := h
        simp [sp, h, h']
      · have h' : ¬ (freeVram.val ≤ freeHost.val) := h
        simp [sp, h, h']
    set sr : Std.Usize := if vramRes ≥ hostRes then vramRes else hostRes
    have hsr_eq : (if vramRes ≥ hostRes then ok vramRes else ok hostRes) = ok sr := by
      by_cases h : vramRes ≥ hostRes <;> simp [sr, h]
    have hsr_val : sr.val = if vramRes.val ≥ hostRes.val then vramRes.val else hostRes.val := by
      by_cases h : vramRes ≥ hostRes
      · have h' : vramRes.val ≥ hostRes.val := h
        simp [sr, h, h']
      · have h' : ¬ (vramRes.val ≥ hostRes.val) := h
        simp [sr, h, h']
    refine ⟨(core.num.Usize.saturating_sub sp sr, core.num.Usize.saturating_sub sp sr), ?_, ?_⟩
    · dsimp only
      rw [hsp_eq, bind_ok, hsr_eq, bind_ok]
      simp [lift]
    · simp [usize_saturating_sub_val, hsp_val, hsr_val]

/-- **Theorem B2 (`aeneas_memory_plan_fits_exact_64bit`)**:
    Under 64-bit `usize` (`System.Platform.numBits = 64`), Charon+Aeneas extraction of
    production `vram_admission::memory_plan_fits` always returns `Result.ok b` and matches
    `rustMemoryPlanFits` identically (strict `>` inequality on both pools / unified pool). -/
theorem aeneas_memory_plan_fits_exact_64bit
    (h64 : System.Platform.numBits = 64)
    (freeVram freeHost vramNeeded hostNeeded vramRes hostRes : Std.Usize)
    (topo : generated_sku_portability.MemoryTopology) :
    ∃ b : Bool,
      vram_admission.memory_plan_fits
        freeVram freeHost vramNeeded hostNeeded vramRes hostRes topo = ok b ∧
      b = rustMemoryPlanFits
        freeVram.val freeHost.val vramNeeded.val hostNeeded.val vramRes.val hostRes.val
        (toSpecTopology topo) := by
  cases topo with
  | DiscreteVram =>
    unfold vram_admission.memory_plan_fits toSpecTopology rustMemoryPlanFits
    set i : Std.Usize := core.num.Usize.saturating_add vramNeeded vramRes
    have hi : i.val = rustSaturatingAdd vramNeeded.val vramRes.val :=
      usize_saturating_add_val_64 h64 vramNeeded vramRes
    by_cases h1 : freeVram > i
    · have h1' : rustSaturatingAdd vramNeeded.val vramRes.val < freeVram.val := by
        rw [← hi]; exact h1
      set i1 : Std.Usize := core.num.Usize.saturating_add hostNeeded hostRes
      have hi1 : i1.val = rustSaturatingAdd hostNeeded.val hostRes.val :=
        usize_saturating_add_val_64 h64 hostNeeded hostRes
      refine ⟨decide (freeHost > i1), ?_, ?_⟩
      · simp only [lift, bind_ok]
        simp [h1]
      · have hiff : (freeHost > i1) ↔ (rustSaturatingAdd hostNeeded.val hostRes.val < freeHost.val) := by
          rw [← hi1]; rfl
        simp [h1', hiff]
    · have h1' : ¬ (rustSaturatingAdd vramNeeded.val vramRes.val < freeVram.val) := by
        rw [← hi]; exact h1
      refine ⟨false, ?_, ?_⟩
      · simp only [lift, bind_ok]
        simp [h1]
      · simp [h1']
  | UnifiedMemory =>
    unfold vram_admission.memory_plan_fits toSpecTopology rustMemoryPlanFits
    set sp : Std.Usize := if freeVram ≤ freeHost then freeVram else freeHost
    have hsp_eq : (if freeVram ≤ freeHost then ok freeVram else ok freeHost) = ok sp := by
      by_cases h : freeVram ≤ freeHost <;> simp [sp, h]
    have hsp_val : sp.val = if freeVram.val ≤ freeHost.val then freeVram.val else freeHost.val := by
      by_cases h : freeVram ≤ freeHost
      · have h' : freeVram.val ≤ freeHost.val := h; simp [sp, h, h']
      · have h' : ¬ (freeVram.val ≤ freeHost.val) := h; simp [sp, h, h']
    set sr : Std.Usize := if vramRes ≥ hostRes then vramRes else hostRes
    have hsr_eq : (if vramRes ≥ hostRes then ok vramRes else ok hostRes) = ok sr := by
      by_cases h : vramRes ≥ hostRes <;> simp [sr, h]
    have hsr_val : sr.val = if vramRes.val ≥ hostRes.val then vramRes.val else hostRes.val := by
      by_cases h : vramRes ≥ hostRes
      · have h' : vramRes.val ≥ hostRes.val := h; simp [sr, h, h']
      · have h' : ¬ (vramRes.val ≥ hostRes.val) := h; simp [sr, h, h']
    set i : Std.Usize := core.num.Usize.saturating_add vramNeeded hostNeeded
    set i1 : Std.Usize := core.num.Usize.saturating_add i sr
    have hi : i.val = rustSaturatingAdd vramNeeded.val hostNeeded.val :=
      usize_saturating_add_val_64 h64 vramNeeded hostNeeded
    have hi1 : i1.val = rustSaturatingAdd (rustSaturatingAdd vramNeeded.val hostNeeded.val) sr.val := by
      rw [← hi]; exact usize_saturating_add_val_64 h64 i sr
    refine ⟨decide (sp > i1), ?_, ?_⟩
    · dsimp only
      rw [hsp_eq, bind_ok, hsr_eq, bind_ok]
      simp [lift, i, i1]
    · have hiff :
          (sp > i1) ↔
          (rustSaturatingAdd (rustSaturatingAdd vramNeeded.val hostNeeded.val)
            (if vramRes.val ≥ hostRes.val then vramRes.val else hostRes.val) <
            if freeVram.val ≤ freeHost.val then freeVram.val else freeHost.val) := by
        rw [← hsp_val, ← hsr_val, ← hi1]; rfl
      simp [hiff]

/-- **Theorem B3 (`aeneas_saturating_mul_exact_64bit`)**:
    The transparently extracted Rust `libcore` `core::num::{usize}::saturating_mul`
    (0 external axioms, lowered directly from `libcore` MIR to `Usize.checked_mul` + `MAX`)
    always returns `Result.ok r` with `r.val = rustSaturatingMul x.val y.val`. -/
theorem aeneas_saturating_mul_exact_64bit
    (h64 : System.Platform.numBits = 64) (x y : Std.Usize) :
    ∃ r : Std.Usize,
      core.num.Usize.saturating_mul x y = ok r ∧
      r.val = rustSaturatingMul x.val y.val := by
  unfold core.num.Usize.saturating_mul rustSaturatingMul
  have hspec := Usize.checked_mul_bv_spec x y
  cases h : Usize.checked_mul x y with
  | none =>
    rw [h] at hspec
    have hmax : core.num.Usize.MAX.val = U64M := usize_max_val_of_64 h64
    have hgt : U64M < x.val * y.val := by
      have h1 : Usize.max < x.val * y.val := hspec
      rw [usize_max_const_of_64 h64] at h1
      exact h1
    refine ⟨core.num.Usize.MAX, ?_, ?_⟩
    · simp [lift]
    · rw [hmax]
      exact (Nat.min_eq_right (Nat.le_of_lt hgt)).symm
  | some z =>
    rw [h] at hspec
    have hmul_le : x.val * y.val ≤ U64M := by
      have h1 : x.val * y.val ≤ Usize.max := hspec.1
      rw [usize_max_const_of_64 h64] at h1
      exact h1
    have hz_val : z.val = x.val * y.val := hspec.2.1
    refine ⟨z, ?_, ?_⟩
    · simp [lift]
    · rw [hz_val]
      exact (Nat.min_eq_left hmul_le).symm

/-- **Theorem B4 (`aeneas_kv_footprint_bytes_exact_64bit`)**:
    Under 64-bit `usize`, Charon+Aeneas extraction of production
    `ModelFootprint::kv_footprint_bytes` always returns `Result.ok r` and:
    1. Matches `#637` `rustKvFootprintBytes` identically;
    2. Equals unbounded `Nat` `kvFootprintBytes` whenever `< 2^64` (I1);
    3. Deterministically saturates to `u64MaxNat` whenever `≥ 2^64` (I2a). -/
theorem aeneas_kv_footprint_bytes_exact_64bit
    (h64 : System.Platform.numBits = 64)
    (fp : vram_admission.ModelFootprint) (ctx nSeqs : Std.Usize)
    (mode : vram_admission.KvMode) :
    ∃ r : Std.Usize,
      vram_admission.ModelFootprint.kv_footprint_bytes fp ctx nSeqs mode = ok r ∧
      r.val = rustKvFootprintBytes (toSpecFootprint fp) ctx.val nSeqs.val (toSpecKvMode mode) ∧
      (kvFootprintBytes (toSpecFootprint fp) ctx.val nSeqs.val (toSpecKvMode mode) < u64Mod →
        r.val = kvFootprintBytes (toSpecFootprint fp) ctx.val nSeqs.val (toSpecKvMode mode)) ∧
      (u64Mod ≤ kvFootprintBytes (toSpecFootprint fp) ctx.val nSeqs.val (toSpecKvMode mode) →
        r.val = U64M) := by
  have hmain :
      ∃ r : Std.Usize,
        vram_admission.ModelFootprint.kv_footprint_bytes fp ctx nSeqs mode = ok r ∧
        r.val = rustKvFootprintBytes (toSpecFootprint fp) ctx.val nSeqs.val (toSpecKvMode mode) := by
    cases mode with
    | DenseFp16 =>
      unfold vram_admission.ModelFootprint.kv_footprint_bytes
      rcases aeneas_saturating_mul_exact_64bit h64 ctx nSeqs with ⟨i, hi, hival⟩
      rcases aeneas_saturating_mul_exact_64bit h64 i fp.kv_bytes_per_token_fp16 with ⟨r, hr, hrval⟩
      refine ⟨r, by simp [hi, hr], ?_⟩
      simp [hrval, hival, rustKvFootprintBytes, toSpecFootprint, toSpecKvMode]
    | DenseInt8 =>
      unfold vram_admission.ModelFootprint.kv_footprint_bytes
      rcases aeneas_saturating_mul_exact_64bit h64 ctx nSeqs with ⟨i, hi, hival⟩
      rcases aeneas_saturating_mul_exact_64bit h64 i fp.kv_bytes_per_token_int8 with ⟨r, hr, hrval⟩
      refine ⟨r, by simp [hi, hr], ?_⟩
      simp [hrval, hival, rustKvFootprintBytes, toSpecFootprint, toSpecKvMode]
    | DenseNvfp4 =>
      unfold vram_admission.ModelFootprint.kv_footprint_bytes
      rcases aeneas_saturating_mul_exact_64bit h64 ctx nSeqs with ⟨i, hi, hival⟩
      rcases aeneas_saturating_mul_exact_64bit h64 i fp.kv_bytes_per_token_nvfp4 with ⟨r, hr, hrval⟩
      refine ⟨r, by simp [hi, hr], ?_⟩
      simp [hrval, hival, rustKvFootprintBytes, toSpecFootprint, toSpecKvMode]
    | BasinKv =>
      unfold vram_admission.ModelFootprint.kv_footprint_bytes
      rcases aeneas_saturating_mul_exact_64bit h64 nSeqs fp.basin_kv_bytes_per_seq with ⟨r, hr, hrval⟩
      refine ⟨r, by simp [hr], ?_⟩
      simp [hrval, rustKvFootprintBytes, toSpecFootprint, toSpecKvMode]
  rcases hmain with ⟨r, hr, hrust⟩
  refine ⟨r, hr, hrust, ?_, ?_⟩
  · intro hNoOv
    rw [hrust]
    exact rust_kv_footprint_refines_nat_no_overflow
      (toSpecFootprint fp) ctx.val nSeqs.val (toSpecKvMode mode) hNoOv
  · intro hOv
    rw [hrust]
    exact rust_kv_footprint_saturates_to_u64_max
      (toSpecFootprint fp) ctx.val nSeqs.val (toSpecKvMode mode) hOv

/-- **Theorem B5 (`aeneas_ledger_release_exact`)**:
    Charon+Aeneas extraction of mutable `&mut self` state transition `VramBudgetLedger::release`
    always succeeds (`Result.ok l'`), preserves `budget_bytes`, equals unbounded `ledgerRelease`,
    preserves `committed ≤ budget`, and clamps to `0` on over-release. -/
theorem aeneas_ledger_release_exact
    (l : vram_admission.VramBudgetLedger) (bytes : Std.Usize) :
    ∃ l' : vram_admission.VramBudgetLedger,
      vram_admission.VramBudgetLedger.release l bytes = ok l' ∧
      toSpecLedger l' = ledgerRelease (toSpecLedger l) bytes.val ∧
      l'.budget_bytes = l.budget_bytes ∧
      l'.committed_bytes.val = l.committed_bytes.val - bytes.val ∧
      (l.committed_bytes.val ≤ l.budget_bytes.val → l'.committed_bytes.val ≤ l'.budget_bytes.val) ∧
      (l.committed_bytes.val ≤ bytes.val → l'.committed_bytes.val = 0) := by
  unfold vram_admission.VramBudgetLedger.release
  refine ⟨{ l with committed_bytes := core.num.Usize.saturating_sub l.committed_bytes bytes },
    by simp [lift], ?_, rfl, usize_saturating_sub_val l.committed_bytes bytes, ?_, ?_⟩
  · unfold toSpecLedger ledgerRelease
    simp [usize_saturating_sub_val]
  · intro hle
    simp only [usize_saturating_sub_val]
    omega
  · intro hover
    simp only [usize_saturating_sub_val]
    omega

/-- **Theorem B6 (`aeneas_ledger_try_reserve_checked_exact_64bit`)**:
    Under 64-bit `usize`, Charon+Aeneas extraction of mutable `&mut self` state transition
    `VramBudgetLedger::try_reserve_checked` (`checked_add` + `Result<(), VramReserveError>`)
    always terminates (`Result.ok (ret, l')`) and satisfies:
    1. Exact bidirectional equivalence with BOTH unbounded `Nat` `ledgerTryReserve` and
       `#761` `rustLedgerTryReserve` (even when `budget_bytes = usize::MAX`!);
    2. On `Ok ()`: `l'.budget_bytes = l.budget_bytes`,
       `l'.committed_bytes.val = l.committed_bytes.val + bytes.val ≤ l'.budget_bytes.val`;
    3. On `Err Overflow`: `l.committed_bytes.val + bytes.val > U64M` AND `l' = l` (no mutation!);
    4. On `Err ExceedsBudget`: `l.committed_bytes.val + bytes.val > l.budget_bytes.val` AND `l' = l` (no mutation!). -/
theorem aeneas_ledger_try_reserve_checked_exact_64bit
    (h64 : System.Platform.numBits = 64)
    (l : vram_admission.VramBudgetLedger) (bytes : Std.Usize) :
    ∃ ret l',
      vram_admission.VramBudgetLedger.try_reserve_checked l bytes = ok (ret, l') ∧
      match ret with
      | core.result.Result.Ok () =>
          l'.budget_bytes = l.budget_bytes ∧
          l'.committed_bytes.val = l.committed_bytes.val + bytes.val ∧
          l'.committed_bytes.val ≤ l'.budget_bytes.val ∧
          ledgerTryReserve (toSpecLedger l) bytes.val = some (toSpecLedger l') ∧
          rustLedgerTryReserve (toSpecLedger l) bytes.val = some (toSpecLedger l')
      | core.result.Result.Err vram_admission.VramReserveError.Overflow =>
          l' = l ∧
          U64M < l.committed_bytes.val + bytes.val ∧
          ledgerTryReserve (toSpecLedger l) bytes.val = none ∧
          rustLedgerTryReserve (toSpecLedger l) bytes.val = none
      | core.result.Result.Err vram_admission.VramReserveError.ExceedsBudget =>
          l' = l ∧
          l.budget_bytes.val < l.committed_bytes.val + bytes.val ∧
          ledgerTryReserve (toSpecLedger l) bytes.val = none ∧
          rustLedgerTryReserve (toSpecLedger l) bytes.val = none := by
  unfold vram_admission.VramBudgetLedger.try_reserve_checked
  have hbud_le : l.budget_bytes.val ≤ U64M := usize_val_le_of_64 h64 l.budget_bytes
  have href := rust_ledger_try_reserve_exact_refines_nat (toSpecLedger l) bytes.val hbud_le
  have hspec := Usize.checked_add_bv_spec l.committed_bytes bytes
  cases h : Usize.checked_add l.committed_bytes bytes with
  | none =>
    rw [h] at hspec
    have hgt : U64M < l.committed_bytes.val + bytes.val := by
      have h1 : Usize.max < l.committed_bytes.val + bytes.val := hspec
      rw [usize_max_const_of_64 h64] at h1
      exact h1
    have hnone : ledgerTryReserve (toSpecLedger l) bytes.val = none := by
      unfold ledgerTryReserve toSpecLedger
      have hngt : ¬ (l.committed_bytes.val + bytes.val ≤ l.budget_bytes.val) := by omega
      simp [hngt]
    refine ⟨core.result.Result.Err vram_admission.VramReserveError.Overflow, l, ?_, ?_⟩
    · simp [lift]
    · exact ⟨rfl, hgt, hnone, by rw [href]; exact hnone⟩
  | some next =>
    rw [h] at hspec
    have hnext_val : next.val = l.committed_bytes.val + bytes.val := hspec.2.1
    by_cases hgt : next > l.budget_bytes
    · have hgt' : l.budget_bytes.val < l.committed_bytes.val + bytes.val := by
        have h1 : l.budget_bytes.val < next.val := hgt
        omega
      have hnone : ledgerTryReserve (toSpecLedger l) bytes.val = none := by
        unfold ledgerTryReserve toSpecLedger
        have hngt : ¬ (l.committed_bytes.val + bytes.val ≤ l.budget_bytes.val) := by omega
        simp [hngt]
      refine ⟨core.result.Result.Err vram_admission.VramReserveError.ExceedsBudget, l, ?_, ?_⟩
      · simp [lift]; omega
      · exact ⟨rfl, hgt', hnone, by rw [href]; exact hnone⟩
    · have hle : l.committed_bytes.val + bytes.val ≤ l.budget_bytes.val := by
        have h1 : ¬ (l.budget_bytes.val < next.val) := hgt
        omega
      set l' : vram_admission.VramBudgetLedger := { l with committed_bytes := next }
      have hsome : ledgerTryReserve (toSpecLedger l) bytes.val = some (toSpecLedger l') := by
        unfold ledgerTryReserve toSpecLedger
        simp [l', hle, hnext_val]
      refine ⟨core.result.Result.Ok (), l', ?_, ?_⟩
      · simp [lift, l']; omega
      · refine ⟨rfl, hnext_val, ?_, hsome, by rw [href]; exact hsome⟩
        simpa [l', hnext_val] using hle

/-- **Theorem B7 (`aeneas_ledger_try_reserve_rejects_usize_max_overflow`)**:
    Concrete `usize::MAX` counterexample (`budget = usize::MAX, committed = 1, bytes = usize::MAX`)
    MUST return `Err Overflow` with `l' = l` (catches any `checked_add -> saturating_add` regression
    AND any error-path state mutation). -/
theorem aeneas_ledger_try_reserve_rejects_usize_max_overflow
    (h64 : System.Platform.numBits = 64)
    (l : vram_admission.VramBudgetLedger) (bytes : Std.Usize)
    (hBud : l.budget_bytes.val = U64M)
    (hCom : l.committed_bytes.val = 1)
    (hReq : bytes.val = U64M) :
    vram_admission.VramBudgetLedger.try_reserve_checked l bytes =
      ok (core.result.Result.Err vram_admission.VramReserveError.Overflow, l) := by
  rcases aeneas_ledger_try_reserve_checked_exact_64bit h64 l bytes with ⟨ret, l', heq, hprop⟩
  cases ret with
  | Ok u =>
    cases u
    rcases hprop with ⟨hbud', hsum, hle, _, _⟩
    have hbud_eq : l'.budget_bytes.val = U64M := by rw [hbud', hBud]
    have hpos : U64M > 0 := by decide
    omega
  | Err e =>
    cases e with
    | Overflow =>
      rcases hprop with ⟨hl', _, _, _⟩
      subst hl'
      exact heq
    | ExceedsBudget =>
      exfalso
      unfold vram_admission.VramBudgetLedger.try_reserve_checked at heq
      have hspec := Usize.checked_add_bv_spec l.committed_bytes bytes
      cases h : Usize.checked_add l.committed_bytes bytes with
      | none =>
        simp [lift, h] at heq
      | some next =>
        rw [h] at hspec
        have hle : l.committed_bytes.val + bytes.val ≤ U64M := by
          have h1 : l.committed_bytes.val + bytes.val ≤ Usize.max := hspec.1
          rw [usize_max_const_of_64 h64] at h1
          exact h1
        omega

end LeanSonicAeneasPilot.RefinementProofs
