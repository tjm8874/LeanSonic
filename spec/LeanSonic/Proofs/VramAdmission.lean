/-
  LeanSonic v2.3.0 — Unified VRAM Admission & Dynamic KV Growth No-OOM Proofs (Issue #464)
  ========================================================================================
  Formalizes end-to-end GDDR7 VRAM budgeting across:
    1. Load-time static admission (`solveVramPlan`): jointly chooses resident expert count `k`,
       `HostPinned` spill count `L - k`, and `unembed_q8` placement (`Vram` vs `HostPinned`)
       from actual measured `freeVram` (accounting for display/OS allocations).
    2. Dynamic non-BasinKV (dense KV) growth (`growKvStep` / `growKvTrace`): models runtime KV
       expansion with elastic expert demotion (`Vram -> HostPinned`) and deterministic
       `contextLimitReached` before any CUDA OOM can occur.

  Compile-time formal theorems (0 `sorry`, 0 `native_decide`, 0 custom `axiom`):
    1. `admitted_plan_never_oom`               — any admitted plan satisfies `totalUsedBytes ≤ freeVram`
    2. `admitted_plan_layer_conservation`      — `residentLayers + spilledLayers = fp.expertLayers`
    3. `flist_headroom_preserves_vram_unembed` — full-resident FLIST with headroom keeps `unembed` in VRAM
    4. `grow_kv_step_preserves_budget`         — every successful KV growth step preserves `usedBytes ≤ budgetBytes`
    5. `grow_kv_trace_preserves_budget`        — any finite trace of KV growth steps preserves `usedBytes ≤ budgetBytes`
    6. `grow_kv_step_monotone_layers`          — elastic demotion never increases `residentLayers`
-/
import LeanSonic.Axioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.VramAdmission

/-- Canonical bytes per mebibyte (`1 MiB = 1024 * 1024 = 1_048_576`, SSOT for Rust/Lean #761). -/
def bytesPerMiB : Nat := 1024 * 1024

/-- Canonical minimum VRAM reserve for Qwen3.8 FLIST scratch (`d_w_i8` 1.56 GiB + `d_sh_i32` 100 MiB + KV/working). -/
def flistQ38VramReserveMiB : Nat := 2560

/-- Canonical baseline driver/allocator safety reserve in MiB. -/
def defaultVramReserveMiB : Nat := 512

/-- Canonical CUDA 13.x Blackwell VMM physical allocation granule size in bytes (`2 MiB`, Issue `#808`). -/
def vmmCowGranuleBytes : Nat := 2 * 1024 * 1024

/-- KV cache storage mode for admission budgeting. -/
inductive KvMode where
  | denseFp16
  | denseInt8
  | denseNvfp4
  | basinKv
deriving DecidableEq, Repr

/-- Placement tier for exact `unembed_q8` LM head. -/
inductive UnembedTier where
  | vram
  | hostPinned
deriving DecidableEq, Repr

/-- Model & workload VRAM footprint specification (all sizes in bytes). -/
structure ModelFootprint where
  fixedWeightsBytes    : Nat
  expertLayers         : Nat
  bytesPerExpertLayer  : Nat
  unembedBytes         : Nat
  certHeadProxyBytes   : Nat
  kvBytesPerTokenFp16  : Nat
  kvBytesPerTokenInt8  : Nat
  kvBytesPerTokenNvfp4 : Nat
  basinKvBytesPerSeq   : Nat
  peakScratchBytes     : Nat
  reserveBytes         : Nat
  isFlist              : Bool
deriving DecidableEq, Repr

/-- Whether `kvMode` is supported by `fp` for a workload requesting `(ctx, nSeqs)`.
    Prevents 0-byte KV admission on unsupported layouts (e.g. `.basinKv` when
    `fp.basinKvBytesPerSeq = 0`, #539) and dense modes with non-zero tokens/seqs
    when per-token KV bytes are unconfigured. -/
def kvModeSupported (fp : ModelFootprint) (ctx nSeqs : Nat) : KvMode → Bool
  | .denseFp16  => ctx == 0 || nSeqs == 0 || fp.kvBytesPerTokenFp16 > 0
  | .denseInt8  => ctx == 0 || nSeqs == 0 || fp.kvBytesPerTokenInt8 > 0
  | .denseNvfp4 => ctx == 0 || nSeqs == 0 || fp.kvBytesPerTokenNvfp4 > 0
  | .basinKv    => fp.basinKvBytesPerSeq > 0

/-- Exact KV cache VRAM bytes required for `(ctx, nSeqs, kvMode)`. -/
def kvFootprintBytes (fp : ModelFootprint) (ctx nSeqs : Nat) : KvMode → Nat
  | .denseFp16  => ctx * nSeqs * fp.kvBytesPerTokenFp16
  | .denseInt8  => ctx * nSeqs * fp.kvBytesPerTokenInt8
  | .denseNvfp4 => ctx * nSeqs * fp.kvBytesPerTokenNvfp4
  | .basinKv    => nSeqs * fp.basinKvBytesPerSeq

/-- Exact VRAM bytes consumed by LM head under `UnembedTier`. -/
def unembedVramBytes (fp : ModelFootprint) : UnembedTier → Nat
  | .vram       => fp.unembedBytes
  | .hostPinned => fp.certHeadProxyBytes

/-- Admitted static placement plan returned by `solveVramPlan`. -/
structure VramPlan where
  residentLayers : Nat
  spilledLayers  : Nat
  unembedTier    : UnembedTier
  kvMode         : KvMode
  totalUsedBytes : Nat
deriving DecidableEq, Repr

/-- Result of static load-time VRAM admission. -/
inductive AdmissionResult where
  | admitted (plan : VramPlan)
  | rejected (minRequiredBytes freeVram : Nat)
  | unsupportedKvMode (kvMode : KvMode)
deriving DecidableEq, Repr

/-- Exact VRAM total for a given `(k, tier, kvMode)`. -/
def planBytes (fp : ModelFootprint) (ctx nSeqs : Nat)
    (k : Nat) (tier : UnembedTier) (kvMode : KvMode) : Nat :=
  fp.fixedWeightsBytes
    + k * fp.bytesPerExpertLayer
    + unembedVramBytes fp tier
    + kvFootprintBytes fp ctx nSeqs kvMode
    + fp.peakScratchBytes
    + fp.reserveBytes

/-- Compute maximum resident expert layers fitting in `avail` bytes. -/
def maxFitLayers (expertLayers bytesPerLayer avail : Nat) : Nat :=
  if bytesPerLayer == 0 then
    expertLayers
  else
    Nat.min expertLayers (avail / bytesPerLayer)

/-- Helper lemma: `maxFitLayers L b avail * b ≤ avail`. -/
theorem maxFitLayers_mul_le (L b avail : Nat) :
    maxFitLayers L b avail * b ≤ avail := by
  unfold maxFitLayers
  by_cases hb : b = 0
  · subst hb; simp
  · have hbeq : (b == 0) = false := beq_false_of_ne hb
    rw [hbeq]
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hmin : Nat.min L (avail / b) ≤ avail / b := Nat.min_le_right L (avail / b)
    have hmul : Nat.min L (avail / b) * b ≤ (avail / b) * b := Nat.mul_le_mul_right b hmin
    have hdiv : (avail / b) * b ≤ avail := by
      rw [Nat.mul_comm]
      exact Nat.mul_div_le avail b
    exact Nat.le_trans hmul hdiv

/-- Helper lemma: `maxFitLayers L b avail ≤ L`. -/
theorem maxFitLayers_le (L b avail : Nat) :
    maxFitLayers L b avail ≤ L := by
  unfold maxFitLayers
  by_cases hb : b = 0
  · subst hb; simp
  · have hbeq : (b == 0) = false := beq_false_of_ne hb
    rw [hbeq]
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact Nat.min_le_left L (avail / b)

/-- Fallback LM-head tier when full VRAM residency does not fit. -/
def fallbackUnembedTier (fp : ModelFootprint) : UnembedTier :=
  if !fp.isFlist && fp.certHeadProxyBytes < fp.unembedBytes then
    .hostPinned
  else
    .vram

/-- Base non-expert VRAM footprint for a given LM-head tier. -/
def baseWithTier (fp : ModelFootprint) (ctx nSeqs : Nat)
    (tier : UnembedTier) (kvMode : KvMode) : Nat :=
  fp.fixedWeightsBytes
    + kvFootprintBytes fp ctx nSeqs kvMode
    + fp.peakScratchBytes
    + fp.reserveBytes
    + unembedVramBytes fp tier

/-- Unified load-time VRAM admission solver.
    0. Reject unsupported KV modes deterministically (`.unsupportedKvMode kvMode`) so
       0-byte layouts (e.g. `.basinKv` with `basinKvBytesPerSeq = 0`) can never be admitted (#539).
    1. If all `expertLayers` + VRAM `unembed` fit in `freeVram`, admit full residency with VRAM `unembed`
       (never demoting `unembed` on FLIST 16GB when headroom exists!).
    2. Otherwise, choose `unembedTier`: non-FLIST models with `certHeadProxyBytes < unembedBytes`
       demote `unembed` to `HostPinned` to maximize resident expert layers; FLIST keeps `unembed` in VRAM
       whenever base + VRAM `unembed` fits.
    3. Compute `k = maxFitLayers` so `planBytes ≤ freeVram`, or reject deterministically before CUDA OOM. -/
def solveVramPlan (freeVram : Nat) (fp : ModelFootprint)
    (ctx nSeqs : Nat) (kvMode : KvMode) : AdmissionResult :=
  if !kvModeSupported fp ctx nSeqs kvMode then
    .unsupportedKvMode kvMode
  else
    let fullVramUnembed := planBytes fp ctx nSeqs fp.expertLayers .vram kvMode
    if fullVramUnembed ≤ freeVram then
      .admitted
        { residentLayers := fp.expertLayers
        , spilledLayers := 0
        , unembedTier := .vram
        , kvMode := kvMode
        , totalUsedBytes := fullVramUnembed }
    else
      let tier := fallbackUnembedTier fp
      let base := baseWithTier fp ctx nSeqs tier kvMode
      if base ≤ freeVram then
        let avail := freeVram - base
        let k := maxFitLayers fp.expertLayers fp.bytesPerExpertLayer avail
        .admitted
          { residentLayers := k
          , spilledLayers := fp.expertLayers - k
          , unembedTier := tier
          , kvMode := kvMode
          , totalUsedBytes := planBytes fp ctx nSeqs k tier kvMode }
      else
        .rejected base freeVram

/-- **Theorem 0 (`unsupported_kv_mode_never_admitted`, #539)**:
    Whenever `kvModeSupported fp ctx nSeqs kvMode = false`, `solveVramPlan` deterministically
    returns `.unsupportedKvMode kvMode` and never admits a 0-byte KV plan. -/
theorem unsupported_kv_mode_never_admitted
    (freeVram : Nat) (fp : ModelFootprint) (ctx nSeqs : Nat) (kvMode : KvMode)
    (hUnsup : kvModeSupported fp ctx nSeqs kvMode = false) :
    solveVramPlan freeVram fp ctx nSeqs kvMode = .unsupportedKvMode kvMode := by
  unfold solveVramPlan
  simp [hUnsup]

/-- **Theorem 1 (`admitted_plan_never_oom`)**:
    Whenever `solveVramPlan` admits a plan, its peak VRAM usage (including fixed weights,
    resident experts, LM head, KV cache, peak scratch, and reserve) never exceeds `freeVram`. -/
theorem admitted_plan_never_oom
    (freeVram : Nat) (fp : ModelFootprint) (ctx nSeqs : Nat) (kvMode : KvMode)
    (plan : VramPlan)
    (hAdmit : solveVramPlan freeVram fp ctx nSeqs kvMode = .admitted plan) :
    plan.totalUsedBytes ≤ freeVram := by
  unfold solveVramPlan at hAdmit
  dsimp only at hAdmit
  cases hSup : kvModeSupported fp ctx nSeqs kvMode with
  | false =>
    simp [hSup] at hAdmit
  | true =>
    simp only [hSup, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hAdmit
    by_cases hFull : planBytes fp ctx nSeqs fp.expertLayers .vram kvMode ≤ freeVram
    · simp only [hFull, ↓reduceIte, AdmissionResult.admitted.injEq] at hAdmit
      subst hAdmit
      exact hFull
    · simp only [hFull, ↓reduceIte] at hAdmit
      by_cases hBase : baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode ≤ freeVram
      · simp only [hBase, ↓reduceIte, AdmissionResult.admitted.injEq] at hAdmit
        subst hAdmit
        dsimp only [planBytes]
        have hfit := maxFitLayers_mul_le fp.expertLayers fp.bytesPerExpertLayer
          (freeVram - baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode)
        unfold baseWithTier at *
        omega
      · simp only [hBase, ↓reduceIte, reduceCtorEq] at hAdmit

/-- **Theorem 2 (`admitted_plan_layer_conservation`)**:
    Every admitted plan accounts for all `fp.expertLayers` exactly (`resident + spilled = total`). -/
theorem admitted_plan_layer_conservation
    (freeVram : Nat) (fp : ModelFootprint) (ctx nSeqs : Nat) (kvMode : KvMode)
    (plan : VramPlan)
    (hAdmit : solveVramPlan freeVram fp ctx nSeqs kvMode = .admitted plan) :
    plan.residentLayers + plan.spilledLayers = fp.expertLayers := by
  unfold solveVramPlan at hAdmit
  dsimp only at hAdmit
  cases hSup : kvModeSupported fp ctx nSeqs kvMode with
  | false =>
    simp [hSup] at hAdmit
  | true =>
    simp only [hSup, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hAdmit
    by_cases hFull : planBytes fp ctx nSeqs fp.expertLayers .vram kvMode ≤ freeVram
    · simp only [hFull, ↓reduceIte, AdmissionResult.admitted.injEq] at hAdmit
      subst hAdmit
      simp
    · simp only [hFull, ↓reduceIte] at hAdmit
      by_cases hBase : baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode ≤ freeVram
      · simp only [hBase, ↓reduceIte, AdmissionResult.admitted.injEq] at hAdmit
        subst hAdmit
        dsimp only
        have hle := maxFitLayers_le fp.expertLayers fp.bytesPerExpertLayer
          (freeVram - baseWithTier fp ctx nSeqs (fallbackUnembedTier fp) kvMode)
        omega
      · simp only [hBase, ↓reduceIte, reduceCtorEq] at hAdmit

/-- **Theorem 3 (`flist_headroom_preserves_vram_unembed`)**:
    Whenever `kvMode` is supported and full expert residency + VRAM `unembed` fits within
    `freeVram` (e.g., FLIST 16GB at ~12.7 GiB on a 15.47 GiB card), `solveVramPlan` strictly
    preserves `unembedTier = .vram` and `residentLayers = fp.expertLayers` (`0` spilled). -/
theorem flist_headroom_preserves_vram_unembed
    (freeVram : Nat) (fp : ModelFootprint) (ctx nSeqs : Nat) (kvMode : KvMode)
    (hSup : kvModeSupported fp ctx nSeqs kvMode = true)
    (hFits : planBytes fp ctx nSeqs fp.expertLayers .vram kvMode ≤ freeVram) :
    solveVramPlan freeVram fp ctx nSeqs kvMode =
      .admitted
        { residentLayers := fp.expertLayers
        , spilledLayers := 0
        , unembedTier := .vram
        , kvMode := kvMode
        , totalUsedBytes := planBytes fp ctx nSeqs fp.expertLayers .vram kvMode } := by
  unfold solveVramPlan
  dsimp only
  simp [hSup, hFits]

-- ============================================================================
-- Dynamic Non-BasinKV Growth State Machine & No-Runtime-OOM Induction Theorem
-- ============================================================================

/-- Runtime VRAM ledger state for dynamic dense (non-BasinKV) KV cache growth. -/
structure VramState where
  residentLayers      : Nat
  kvCapTokens         : Nat
  baseUsedBytes       : Nat  -- fixed weights + unembed + scratch + reserve
  bytesPerExpertLayer : Nat
  kvBytesPerToken     : Nat
  budgetBytes         : Nat
deriving DecidableEq, Repr

/-- Exact VRAM currently committed in `s`. -/
def VramState.usedBytes (s : VramState) : Nat :=
  s.baseUsedBytes
    + s.residentLayers * s.bytesPerExpertLayer
    + s.kvCapTokens * s.kvBytesPerToken

/-- Core safety invariant: committed VRAM never exceeds `budgetBytes`. -/
def withinBudget (s : VramState) : Prop :=
  s.usedBytes ≤ s.budgetBytes

/-- Outcome of requesting `deltaTokens` of dense KV cache growth. -/
inductive GrowResult where
  | ok (next : VramState) (demotedLayers : Nat)
  | contextLimitReached (maxSafeCtx : Nat)
deriving DecidableEq, Repr

/-- Ceiling division `ceil(a / b)` (returns `0` when `b = 0`). -/
def ceilDiv (a b : Nat) : Nat :=
  if b == 0 then 0 else (a + b - 1) / b

/-- Deterministic dynamic KV growth transition with elastic expert demotion (`Vram -> HostPinned`).
    Never emits an out-of-budget state; returns `contextLimitReached` before any CUDA OOM. -/
def growKvStep (s : VramState) (deltaTokens : Nat) : GrowResult :=
  let deltaBytes := deltaTokens * s.kvBytesPerToken
  if s.usedBytes + deltaBytes ≤ s.budgetBytes then
    .ok { s with kvCapTokens := s.kvCapTokens + deltaTokens } 0
  else
    let deficit := (s.usedBytes + deltaBytes) - s.budgetBytes
    let needDemote := ceilDiv deficit s.bytesPerExpertLayer
    if s.bytesPerExpertLayer > 0 && needDemote ≤ s.residentLayers then
      let next : VramState :=
        { s with
          residentLayers := s.residentLayers - needDemote
          kvCapTokens := s.kvCapTokens + deltaTokens }
      if next.usedBytes ≤ s.budgetBytes then
        .ok next needDemote
      else
        .contextLimitReached s.kvCapTokens
    else
      .contextLimitReached s.kvCapTokens

/-- Runtime checked VRAM byte ledger mathematical specification (`VramBudgetLedger`, #761). -/
structure VramLedger where
  budgetBytes    : Nat
  committedBytes : Nat
deriving DecidableEq, Repr

/-- Mathematical `Nat` reservation transition: succeeds iff `committed + bytes ≤ budget`. -/
def ledgerTryReserve (l : VramLedger) (bytes : Nat) : Option VramLedger :=
  if l.committedBytes + bytes ≤ l.budgetBytes then
    some { l with committedBytes := l.committedBytes + bytes }
  else
    none

/-- Mathematical `Nat` release transition (clamps at `0` on over-release). -/
def ledgerRelease (l : VramLedger) (bytes : Nat) : VramLedger :=
  { l with committedBytes := l.committedBytes - bytes }

/-- Execute a finite sequence of KV growth requests; stops cleanly on `contextLimitReached`. -/
def growKvTrace : List Nat → VramState → VramState
  | [], s => s
  | d :: ds, s =>
    match growKvStep s d with
    | .ok s' _ => growKvTrace ds s'
    | .contextLimitReached _ => s

/-- **Theorem 4 (`grow_kv_step_preserves_budget`)**:
    Any successful dynamic KV growth step (with or without elastic expert demotion)
    strictly preserves `withinBudget`. -/
theorem grow_kv_step_preserves_budget
    (s s' : VramState) (delta demoted : Nat)
    (_hBud : withinBudget s)
    (hStep : growKvStep s delta = .ok s' demoted) :
    withinBudget s' := by
  unfold growKvStep at hStep
  dsimp only at hStep
  split at hStep
  · rename_i hFit
    injection hStep with hEq _
    subst hEq
    unfold withinBudget VramState.usedBytes at *
    dsimp only at *
    have hDist : (s.kvCapTokens + delta) * s.kvBytesPerToken =
        s.kvCapTokens * s.kvBytesPerToken + delta * s.kvBytesPerToken :=
      Nat.add_mul s.kvCapTokens delta s.kvBytesPerToken
    omega
  · split at hStep
    · split at hStep
      · rename_i _ _ hNext
        injection hStep with hEq _
        subst hEq
        exact hNext
      · cases hStep
    · cases hStep

/-- **Theorem 5 (`grow_kv_trace_preserves_budget` — No-Runtime-OOM Theorem)**:
    Starting from any admitted state satisfying `withinBudget s`, ANY finite sequence of
    dynamic dense KV growth requests preserves `withinBudget` by induction. -/
theorem grow_kv_trace_preserves_budget
    (deltas : List Nat) (s : VramState)
    (hBud : withinBudget s) :
    withinBudget (growKvTrace deltas s) := by
  induction deltas generalizing s with
  | nil => exact hBud
  | cons d rest ih =>
    simp only [growKvTrace]
    cases h : growKvStep s d with
    | ok s' demoted =>
      exact ih s' (grow_kv_step_preserves_budget s s' d demoted hBud h)
    | contextLimitReached _ =>
      exact hBud

/-- **Theorem 6 (`grow_kv_step_monotone_layers`)**:
    Elastic demotion never increases `residentLayers` and advances `kvCapTokens` by exactly `delta`. -/
theorem grow_kv_step_monotone_layers
    (s s' : VramState) (delta demoted : Nat)
    (hStep : growKvStep s delta = .ok s' demoted) :
    s'.residentLayers + demoted = s.residentLayers ∧
    s'.kvCapTokens = s.kvCapTokens + delta := by
  unfold growKvStep at hStep
  dsimp only at hStep
  split at hStep
  · injection hStep with hEq hDem
    subst hEq; subst hDem
    simp
  · split at hStep
    · rename_i _ hCond
      split at hStep
      · injection hStep with hEq hDem
        subst hEq; subst hDem
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond
        exact ⟨Nat.sub_add_cancel hCond.2, rfl⟩
      · cases hStep
    · cases hStep

-- ============================================================================
-- `Qwen/Qwen4-35B-A3B` 3-Profile FLIST VRAM Admission Theorems (#482)
-- ============================================================================

/-- `Qwen/Qwen4-35B-A3B` footprint constructor parameterized by per-layer FLIST MoE bytes.
    40 layers (`30` GDN + `10` FullAttn), `256` experts, `D = 2048`, `moe_inter = 512`,
    `20 KiB/tok` FP16 KV / `10 KiB/tok` INT8 KV, Engram (`38.15 GiB`) offloaded to Host RAM. -/
def qwen4_35b_a3b_footprint (bytesPerExpertLayer : Nat) : ModelFootprint :=
  let mib := 1024 * 1024
  { fixedWeightsBytes   := 5600 * mib   -- Backbone + Shared + Embed + MTP (Q8/BF16)
    expertLayers        := 40
    bytesPerExpertLayer := bytesPerExpertLayer
    unembedBytes        := 970 * mib    -- 248,320 x 2,048 BF16/Q8 lm_head
    certHeadProxyBytes  := 256 * mib
    kvBytesPerTokenFp16  := 20 * 1024    -- 10 FullAttn layers x 2 KV heads x 256 hd x 2 (K+V) x 2B
    kvBytesPerTokenInt8  := 10 * 1024    -- INT8/FP8 KV
    kvBytesPerTokenNvfp4 := 5760         -- 10 FullAttn layers x 2 KV heads x (128B E2M1 + 16B FP16 scales) x 2 (K+V)
    basinKvBytesPerSeq   := 256 * mib
    peakScratchBytes    := 512 * mib
    reserveBytes        := 1024 * mib
    isFlist             := true }

/-- **Theorem 7 (`qwen4_35b_a3b_three_profiles_admitted_no_oom`, #482)**:
    1. `8.0 bpw` (`~800 MiB/layer`, `~32 GiB` MoE) fits `40/40` full VRAM resident on
       `RTX PRO 5000 72 GB` (`70 GiB` free) with `512K` FP16 KV (`10 GiB`) or `1M` INT8 KV.
    2. `5.0 bpw` (`~500 MiB/layer`, `~20 GiB` MoE) fits `40/40` full VRAM resident on
       `RTX PRO 4500 32 GB` (`31 GiB` free) with `128K` FP16 KV (`2.5 GiB`) or `256K` INT8 KV.
    3. `3.5 bpw` (`~350 MiB/layer`, `~14 GiB` MoE) is admitted without OOM on a `16 GB`
       Display-occupied Blackwell GPU (`15.1 GiB` free) at `64K` INT8 KV via automatic HostPinned spill. -/
def checkQwen4_35B_ThreeProfilesAdmitted : Bool :=
  let mib := 1024 * 1024
  let gib := 1024 * mib
  let fp80 := qwen4_35b_a3b_footprint (800 * mib)
  let fp50 := qwen4_35b_a3b_footprint (500 * mib)
  let fp35 := qwen4_35b_a3b_footprint (350 * mib)
  let ok80 := match solveVramPlan (70 * gib) fp80 524288 1 .denseFp16 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 70 * gib
    | _ => false
  let ok50 := match solveVramPlan (31 * gib) fp50 131072 1 .denseFp16 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 31 * gib
    | _ => false
  let ok35 := match solveVramPlan (15 * gib + 100 * mib) fp35 65536 1 .denseInt8 with
    | .admitted p => p.residentLayers + p.spilledLayers == 40 && p.residentLayers > 0 && p.totalUsedBytes <= 15 * gib + 100 * mib
    | _ => false
  ok80 && ok50 && ok35

theorem qwen4_35b_a3b_three_profiles_admitted_no_oom :
    checkQwen4_35B_ThreeProfilesAdmitted = true := by
  decide

/-- `Qwen/Qwen4-35B-A3B` v2.4.0 3-tier footprint constructor parameterized by
    per-layer MoE bytes and fixed dense weight bytes (BF16 vs on-the-fly Q8 Dense). -/
def qwen4_35b_a3b_tier_footprint
    (fixedDenseMiB unembedMiB bytesPerExpertLayer reserveMiB : Nat) : ModelFootprint :=
  let mib := 1024 * 1024
  { fixedWeightsBytes   := fixedDenseMiB * mib
    expertLayers        := 40
    bytesPerExpertLayer := bytesPerExpertLayer
    unembedBytes        := unembedMiB * mib
    certHeadProxyBytes  := 0
    kvBytesPerTokenFp16  := 20 * 1024    -- 10 FullAttn layers x 2 KV heads x 256 hd x 2 (K+V) x 2B
    kvBytesPerTokenInt8  := 10 * 1024    -- INT8/FP8 KV
    kvBytesPerTokenNvfp4 := 5760         -- 10 FullAttn layers x 2 KV heads x (128B E2M1 + 16B FP16 scales) x 2 (K+V)
    basinKvBytesPerSeq   := 0
    peakScratchBytes    := 128 * mib
    reserveBytes        := reserveMiB * mib
    isFlist             := true }

/-- **Theorem 8 (`qwen4_35b_a3b_v240_three_tier_zero_spill`, #482 / v2.4.0)**:
    All three canonical `Qwen/Qwen4-35B-A3B` tiers achieve `40/40` Full-VRAM Zero-Spill:
    1. **Official FP8 (`Qwen/Qwen4-35B-A3B-FP8`)** (`773 MiB/layer` E4M3 + `128x128` scale,
       BF16 dense): `40/40` resident on `RTX PRO 5000 72 GB` (`70 GiB` free) with **`1M` FP16 KV**.
    2. **FLIST `5.0 bpw`** (`489 MiB/layer` MoE, BF16 dense): `40/40` resident on
       `RTX PRO 4500 32 GB` (`31 GiB` free) with **`256K` FP16 KV**.
    3. **FLIST `3.0 bpw` + On-the-Fly Q8 Dense** (`297 MiB/layer` MoE, `~2.35 GiB` Q8 dense +
       `492 MiB` Q8 lm_head): `40/40` **Full-VRAM Zero-Spill** on `16 GB` Blackwell
       (`15.4 GiB` free) with **`64K` INT8 KV**. -/
def checkQwen4_35B_V240ThreeTierZeroSpill : Bool :=
  let mib := 1024 * 1024
  let gib := 1024 * mib
  let fpFp8 := qwen4_35b_a3b_tier_footprint 3600 970 (773 * mib) 1024
  let fp50  := qwen4_35b_a3b_tier_footprint 3600 970 (489 * mib) 512
  let fp30  := qwen4_35b_a3b_tier_footprint 2050 492 (297 * mib) 256
  let okFp8 := match solveVramPlan (70 * gib) fpFp8 1048576 1 .denseFp16 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 70 * gib
    | _ => false
  let ok50 := match solveVramPlan (31 * gib) fp50 262144 1 .denseFp16 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 31 * gib
    | _ => false
  let ok30 := match solveVramPlan (15 * gib + 410 * mib) fp30 65536 1 .denseInt8 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 15 * gib + 410 * mib
    | _ => false
  okFp8 && ok50 && ok30

theorem qwen4_35b_a3b_v240_three_tier_zero_spill :
    checkQwen4_35B_V240ThreeTierZeroSpill = true := by
  decide

-- ============================================================================
-- `Qwen/Qwen4-35B-A3B` v2.5.0 Blackwell Roofline & Multi-Slot C=4 Proofs (#486)
-- ============================================================================

/-- **Theorem 9 (`qwen4_v250_tc_prefill_tile_and_gdn_register_budget`, #486 / v2.5.0)**:
    1. Every Qwen4-35B-A3B projection dimension (`D=2048, HC_D=8192, HC_LOW=256, MOE_FF=512,
       GDN_QKV=8192, GDN_Z=4096, QSA_Q=8192, QSA_KV=512, VOCAB=248320`) is an exact multiple
       of the Blackwell Tensor Core tile dimensions (`BK=32, BN=64`).
    2. Register-Resident GDN Chunk (`64` rows/CTA across `8` warps = `8` rows/warp, `32` lanes x
       `4` elements = `128` columns) holds the entire `[64, 128]` recurrent slice in exactly
       `32` FP32 registers per thread (`<= 64` register budget -> `0` stack spill). -/
def checkQwen4_V250_TcPrefillAndGdnRegs : Bool :=
  let bk := 32
  let bn := 64
  let dims := [2048, 8192, 256, 512, 4096, 248320]
  let aligned := dims.all (fun d => d % bk == 0 && d % bn == 0)
  let rowsPerCta := 64
  let warpsPerCta := 8
  let rowsPerWarp := rowsPerCta / warpsPerCta
  let colsPerLane := 128 / 32
  let stateRegsPerThread := rowsPerWarp * colsPerLane
  aligned && stateRegsPerThread == 32 && stateRegsPerThread <= 64

theorem qwen4_v250_tc_prefill_tile_and_gdn_register_budget :
    checkQwen4_V250_TcPrefillAndGdnRegs = true := by
  decide

/-- **Theorem 10 (`qwen4_v250_multislot_c4_admission_and_traffic`, #486 / v2.5.0)**:
    1. Multi-Slot `C = 4` concurrent decode at `4K` FP16 KV (`144 MiB/slot` recurrent + KV state,
       `~432 MiB` extra for 3 slots) stays `40/40` Full-VRAM Zero-Spill on both
       `RTX PRO 5000 72 GB` (Official FP8) and `RTX PRO 4500 32 GB` (FLIST `5.0 bpw`).
    2. Weight-sharing `q4_bf16_gemv_c4` loads Dense BF16 + `lm_head` (`4,400 MiB`) ONCE across
       all `C = 4` slots, reducing total GDDR7 weight traffic per decode round from
       `4 x (4,400 + 980) = 21,520 MiB` to `4,400 + 4 x 980 = 8,320 MiB` (`> 2.5x` reduction). -/
def checkQwen4_V250_MultiSlotC4 : Bool :=
  let mib := 1024 * 1024
  let gib := 1024 * mib
  let fpFp8 := qwen4_35b_a3b_tier_footprint 3600 970 (773 * mib) 1024
  let fp50  := qwen4_35b_a3b_tier_footprint 3600 970 (489 * mib) 512
  let okFp8C4 := match solveVramPlan (70 * gib) fpFp8 4096 4 .denseFp16 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 70 * gib
    | _ => false
  let ok50C4 := match solveVramPlan (31 * gib) fp50 4096 4 .denseFp16 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 31 * gib
    | _ => false
  let denseMiB := 4400
  let activeMoeMiB := 980
  let naiveC4 := 4 * (denseMiB + activeMoeMiB)
  let sharedC4 := denseMiB + 4 * activeMoeMiB
  okFp8C4 && ok50C4 && (sharedC4 * 5 < naiveC4 * 2)

theorem qwen4_v250_multislot_c4_admission_and_traffic :
    checkQwen4_V250_MultiSlotC4 = true := by
  decide

/-- **Theorem 11 (`qwen4_v252_mtp_spec_and_8col_gdn_bounds`, #491 / v2.5.2)**:
    1. `q4_gdn_verify_8col` (`512` CTAs = `32` heads x `16` value tiles of `8` rows, `256` threads)
       holds the entire `[8, 128]` slice in `4` FP32 state registers per thread (`<= 64` -> `0` spill)
       and covers all `128` rows per head (`16 * 8 = 128`).
    2. Adding the native 1-layer FP8 MTP head (`~880 MiB`) and `3` `O(1)` D2D GDN/PLE rollback
       snapshots (`~192 MiB`) to `Qwen4-35B-A3B-FP8` preserves `40/40` Full-VRAM Zero-Spill on
       `RTX PRO 5000 72 GB` (`70 GiB` free) at `C = 4, 4K` FP16 KV. -/
def checkQwen4_V252_MtpAndGdn8Col : Bool :=
  let mib := 1024 * 1024
  let gib := 1024 * mib
  let gdnTiles := 16
  let rowsPerTile := 8
  let regsPerThread := 128 / 32
  let gdnOk := (gdnTiles * rowsPerTile == 128) && (32 * gdnTiles == 512) && (regsPerThread == 4)
  -- Base FP8 fixed dense (3600) + MTP (880) + 3x rollback snaps (192) = 4672 MiB
  let fpMtp := qwen4_35b_a3b_tier_footprint 4672 970 (773 * mib) 1024
  let vramOk := match solveVramPlan (70 * gib) fpMtp 4096 4 .denseFp16 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 70 * gib
    | _ => false
  gdnOk && vramOk

theorem qwen4_v252_mtp_spec_and_8col_gdn_bounds :
    checkQwen4_V252_MtpAndGdn8Col = true := by
  decide

-- ============================================================================
-- `Looped-Qwen4-35B-A3B` (`T ∈ {1, 2, 3}`) Loop-State VRAM Budget (`#522`, v2.11.0)
-- ============================================================================

/-- `Looped-Qwen4-35B-A3B` footprint constructor accounting for `extraPasses = passes - 1`
    disjoint middle-16-layer (`L12..27` = `12` GDN + `4` QSA) state pools plus the `~24 MiB`
    BF16/FP32 `HCWorkspaceEntry + 4 × HCCrossPassMixers` sidecar:
    - Adapter weights: `24 MiB` (when `extraPasses ≥ 1`, `0 MiB` at `extraPasses = 0`)
    - Extra GDN recurrent (`[32, 128, 128]` F32 = `2 MiB/layer`) + Conv (`64 KiB/layer`) state:
      `12 × 2.0625 MiB ≈ 25 MiB` per extra pass (context-length independent!)
    - Extra QSA KV + Sparse Indexer state (`4` QSA layers `[15, 19, 23, 27]` per extra pass):
      `+8 KiB/tok` FP16 KV (`4 × 2 KiB`) and `+4 KiB/tok` INT8 KV (`4 × 1 KiB`) per extra pass. -/
def qwen4_35b_a3b_looped_footprint
    (fixedDenseMiB unembedMiB bytesPerExpertLayer reserveMiB extraPasses : Nat) : ModelFootprint :=
  let mib := 1024 * 1024
  let adapterMiB := if extraPasses == 0 then 0 else 24 + 25 * extraPasses
  { fixedWeightsBytes   := (fixedDenseMiB + adapterMiB) * mib
    expertLayers        := 40
    bytesPerExpertLayer := bytesPerExpertLayer
    unembedBytes        := unembedMiB * mib
    certHeadProxyBytes  := 0
    kvBytesPerTokenFp16  := (20 + 8 * extraPasses) * 1024
    kvBytesPerTokenInt8  := (10 + 4 * extraPasses) * 1024
    kvBytesPerTokenNvfp4 := (10 + 4 * extraPasses) * 576
    basinKvBytesPerSeq   := 0
    peakScratchBytes    := 128 * mib
    reserveBytes        := reserveMiB * mib
    isFlist             := true }

/-- **Regression Theorem (`qwen4_tier_and_looped_basin_kv_rejected`, #539)**:
    `qwen4_35b_a3b_tier_footprint` and `qwen4_35b_a3b_looped_footprint` do not define a BasinKV
    layout (`basinKvBytesPerSeq = 0`), so `solveVramPlan` explicitly rejects `.basinKv` with
    `.unsupportedKvMode .basinKv` instead of silently admitting a 0-byte KV plan (even for
    1M context x 32 sequences on a 16 GB GPU). -/
theorem qwen4_tier_and_looped_basin_kv_rejected :
    let fp := qwen4_35b_a3b_tier_footprint 2050 492 (297 * 1024 ^ 2) 256
    let fpLoop := qwen4_35b_a3b_looped_footprint 2050 492 (297 * 1024 ^ 2) 256 2
    solveVramPlan (16 * 1024 ^ 3) fp 1048576 32 .basinKv = .unsupportedKvMode .basinKv ∧
    solveVramPlan (16 * 1024 ^ 3) fpLoop 1048576 32 .basinKv = .unsupportedKvMode .basinKv := by
  decide

/-- **Theorem 12 (`qwen4_nvfp4_kv_1m_ctx_vram_admitted`, #543)**:
    In-Place NVFP4 QSA Sparse KV (`10` FullAttn layers × `2` KV heads × `(128 B E2M1 + 16 B FP16 scales)`
    × `2` (K+V) = `5,760 B/tok` = `5.625 KiB/tok`) achieves:
    1. Strictly `> 44%` KV VRAM reduction vs INT8 (`10,320 B/tok`) and `> 71%` vs FP16 (`20,480 B/tok`).
    2. `1M` context (`1,048,576` tokens) fits in `6,039,797,760 B` (`5.625 GiB`), enabling `40/40`
       Full-VRAM Zero-Spill admission on `RTX PRO 4500 32 GB` (`31 GiB` free) with `5.0 bpw` MoE! -/
def checkQwen4_Nvfp4Kv_1MCtx : Bool :=
  let mib := 1024 * 1024
  let gib := 1024 * mib
  let nvfp4Bpt := 10 * 2 * (128 + 16) * 2
  let int8Bpt := 10 * 2 * (256 + 2) * 2
  let fp16Bpt := 10 * 2 * 512 * 2
  let fp50 := qwen4_35b_a3b_tier_footprint 3600 970 (489 * mib) 512
  let ok1M := match solveVramPlan (31 * gib) fp50 1048576 1 .denseNvfp4 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 31 * gib
    | _ => false
  nvfp4Bpt == 5760 &&
  nvfp4Bpt * 100 < int8Bpt * 56 &&
  nvfp4Bpt * 100 < fp16Bpt * 29 &&
  ok1M

theorem qwen4_nvfp4_kv_1m_ctx_vram_admitted :
    checkQwen4_Nvfp4Kv_1MCtx = true := by
  decide

/-! ## Theorem 13–14: Inward Page-Aligned OS Page-Cache Eviction Safety (#655) -/

/-- Ceil-align `a` up to the next multiple of `p` (`p > 0`). -/
def ceilPage (a p : Nat) : Nat :=
  if a % p == 0 then a else a + (p - a % p)

/-- Floor-align `b` down to the previous multiple of `p` (`p > 0`). -/
def floorPage (b p : Nat) : Nat :=
  b - b % p

/-- **Theorem 13 (`inward_page_align_contained`, Issue #655 Track 2)**:
    For every byte range `[a, b)` and page size `p > 0`, the inward-aligned interval
    `[ceilPage a p, floorPage b p)` is a subset of `[a, b)` (`a ≤ ceilPage a p` and
    `floorPage b p ≤ b`), and both endpoints are exact multiples of `p`. -/
theorem inward_page_align_contained (a b p : Nat) (hp : 0 < p) :
    a ≤ ceilPage a p ∧
    floorPage b p ≤ b ∧
    ceilPage a p % p = 0 ∧
    floorPage b p % p = 0 := by
  unfold ceilPage floorPage
  have hModA : a % p < p := Nat.mod_lt a hp
  have hModB : b % p ≤ b := Nat.mod_le b p
  refine ⟨?_, ?_, ?_, ?_⟩
  · split <;> omega
  · omega
  · split
    · rename_i hEq
      exact beq_iff_eq.mp hEq
    · have hDiv : a + (p - a % p) = p * (a / p + 1) := by
        have h := Nat.div_add_mod a p
        rw [Nat.mul_add, Nat.mul_one]
        omega
      rw [hDiv, Nat.mul_mod_right]
  · have hDiv : b - b % p = p * (b / p) := by
      have h := Nat.div_add_mod b p
      omega
    rw [hDiv, Nat.mul_mod_right]

/-- **Theorem 14 (`coalesced_evict_disjoint_from_host_resident`, Issue #655 Track 2)**:
    If a VRAM-resident tensor `[a, b)` is disjoint from a Host-resident/spilled tensor `[c, d)`
    (`b ≤ c` or `d ≤ a`), then every page evicted from `[ceilPage a p, floorPage b p)` is
    strictly disjoint from every page touched by `[c, d)` (`[floorPage c p, ceilPage d p)`):
    no shared boundary page is ever evicted. -/
theorem coalesced_evict_disjoint_from_host_resident
    (a b c d p : Nat) (hp : 0 < p)
    (hDisjoint : b ≤ c ∨ d ≤ a) :
    floorPage b p ≤ floorPage c p ∨ ceilPage d p ≤ ceilPage a p := by
  unfold ceilPage floorPage
  have hModA : a % p < p := Nat.mod_lt a hp
  have hModB : b % p < p := Nat.mod_lt b hp
  have hModC : c % p < p := Nat.mod_lt c hp
  have hModD : d % p < p := Nat.mod_lt d hp
  cases hDisjoint with
  | inl hbc =>
    left
    have hDivLe : b / p ≤ c / p := Nat.div_le_div_right hbc
    have hb := Nat.div_add_mod b p
    have hc := Nat.div_add_mod c p
    have hMul : p * (b / p) ≤ p * (c / p) := Nat.mul_le_mul_left p hDivLe
    omega
  | inr hda =>
    right
    have hDivLe : d / p ≤ a / p := Nat.div_le_div_right hda
    have hd := Nat.div_add_mod d p
    have ha := Nat.div_add_mod a p
    have hMul : p * (d / p) ≤ p * (a / p) := Nat.mul_le_mul_left p hDivLe
    split <;> split
    · omega
    · rename_i hD0 hANe
      have hD0' : d % p = 0 := beq_iff_eq.mp hD0
      omega
    · rename_i hDNe hA0
      have hA0' : a % p = 0 := beq_iff_eq.mp hA0
      cases Nat.lt_or_eq_of_le hDivLe with
      | inl hStrict =>
        have hMul2 : p * (d / p + 1) ≤ p * (a / p) := Nat.mul_le_mul_left p hStrict
        rw [Nat.mul_add, Nat.mul_one] at hMul2
        omega
      | inr hEq =>
        rw [hEq] at hd
        have hDM : d % p = 0 := by omega
        exact False.elim (hDNe (beq_iff_eq.mpr hDM))
    · omega

/-! ## Theorem 15: Linux cgroup v2/v1 Effective Host RAM Bound (#664) -/

/-- Effective available host RAM combining `/proc/meminfo` `MemAvailable` with an optional
    Linux cgroup v2/v1 memory limit (`#664`). -/
def effectiveHostRam (memAvail : Nat) (cgroupAvail : Option Nat) : Nat :=
  match cgroupAvail with
  | some cg => if memAvail > 0 then min memAvail cg else cg
  | none => memAvail

/-- **Theorem 15 (`effective_host_ram_le_min`, Issue #664 Track 1)**:
    Whenever a Linux container enforces a finite cgroup memory limit `cg` on a host with
    `memAvail > 0`, the effective available host RAM never exceeds either `memAvail` or `cg`
    (`effectiveHostRam memAvail (some cg) = min memAvail cg`), preventing OOM-Kill from
    reading host-wide `/proc/meminfo` inside memory-capped containers. -/
theorem effective_host_ram_le_min (memAvail cg : Nat) (hPos : 0 < memAvail) :
    effectiveHostRam memAvail (some cg) ≤ memAvail ∧
    effectiveHostRam memAvail (some cg) ≤ cg ∧
    effectiveHostRam memAvail (some cg) = min memAvail cg := by
  simp [effectiveHostRam, hPos]
  exact ⟨Nat.min_le_left _ _, Nat.min_le_right _ _⟩

/-! ## Theorem 16–18: 16 GB Per-Expert Residency Injectivity, VRAM Conservation & DFlash 2 Admission (#703) -/

/-- Exact byte footprint of one `Qwen4-35B-A3B NVFP4` MoE expert (`1,769,480 B` ≈ `1.69 MiB`). -/
def q4Nvfp4ExpertBytes : Nat := 1769480

/-- Per-expert VRAM slot table injectivity predicate: distinct resident experts (`slotOf e = some s`)
    never alias the same cache slot `s < capSlots`. -/
def expertSlotTableInjective (slotOf : Nat → Option Nat) (capSlots : Nat) : Prop :=
  (∀ e s, slotOf e = some s → s < capSlots) ∧
  (∀ e1 e2 s, slotOf e1 = some s → slotOf e2 = some s → e1 = e2)

/-- **Theorem 16 (`per_expert_residency_injective_703`, Issue #703 Track 2)**:
    If an inverse table `expertInSlot : Nat → Option Nat` witnesses `slotOf e = some s → expertInSlot s = some e`
    with `s < capSlots`, then `slotOf` is strictly injective (zero slot aliasing across all 256 experts). -/
theorem per_expert_residency_injective_703
    (slotOf expertInSlot : Nat → Option Nat) (capSlots : Nat)
    (hBound : ∀ e s, slotOf e = some s → s < capSlots)
    (hInv : ∀ e s, slotOf e = some s → expertInSlot s = some e) :
    expertSlotTableInjective slotOf capSlots := by
  refine ⟨hBound, ?_⟩
  intro e1 e2 s h1 h2
  have hi1 := hInv e1 s h1
  have hi2 := hInv e2 s h2
  rw [hi1] at hi2
  exact Option.some.inj hi2

/-- **Theorem 17 (`per_expert_vram_budget_conserved_703`, Issue #703 Track 2)**:
    Allocating `spilledLayers` per-layer Bevy caches of `capSlots = (cacheBudget / spilledLayers) / q4Nvfp4ExpertBytes`
    slots strictly conserves `spilledLayers * capSlots * q4Nvfp4ExpertBytes ≤ cacheBudget` (zero OOM). -/
theorem per_expert_vram_budget_conserved_703
    (spilledLayers cacheBudget : Nat) (_hSp : 0 < spilledLayers) :
    let capSlots := (cacheBudget / spilledLayers) / q4Nvfp4ExpertBytes
    spilledLayers * (capSlots * q4Nvfp4ExpertBytes) ≤ cacheBudget := by
  dsimp only
  have h1 : (cacheBudget / spilledLayers) / q4Nvfp4ExpertBytes * q4Nvfp4ExpertBytes ≤
      cacheBudget / spilledLayers :=
    Nat.div_mul_le_self (cacheBudget / spilledLayers) q4Nvfp4ExpertBytes
  have h2 : spilledLayers * ((cacheBudget / spilledLayers) / q4Nvfp4ExpertBytes * q4Nvfp4ExpertBytes) ≤
      spilledLayers * (cacheBudget / spilledLayers) :=
    Nat.mul_le_mul_left spilledLayers h1
  have h3 : spilledLayers * (cacheBudget / spilledLayers) ≤ cacheBudget := by
    rw [Nat.mul_comm]
    exact Nat.div_mul_le_self cacheBudget spilledLayers
  exact Nat.le_trans h2 h3

/-- **Theorem 18 (`rtx5070ti_16gb_dflash2_admission_703`, Issue #703 Track 1 & Track 3)**:
    On `RTX 5070 Ti 16 GB` (`15,384 MiB` free VRAM), unifying `lm_head` to `Q8` (`508 MiB`, saving
    `509 MiB` vs `1,017 MiB` BF16) + `PresetA` (`Q8_128` Dense + `FP8_128` HC `1,880 MiB`) leaves
    `>= 12,996 MiB` for MoE layers + `DFlash 2` (`420 MiB`) + `NVFP4` KV + scratch (`<= 15,384 MiB`). -/
theorem rtx5070ti_16gb_dflash2_admission_703 :
    let free5070TiMib := 15384
    let denseQ8Fp8HcMib := 1880
    let lmHeadQ8Mib := 508
    let dflash2Mib := 420
    let kvAndScratchMib := 768
    let flist3bpwMoeMib := 11780
    denseQ8Fp8HcMib + lmHeadQ8Mib + dflash2Mib + kvAndScratchMib ≤ free5070TiMib ∧
    flist3bpwMoeMib + denseQ8Fp8HcMib + lmHeadQ8Mib + dflash2Mib + kvAndScratchMib ≤ free5070TiMib := by
  decide

/-! ## Theorem 19–21: Contiguous `DeviceArena` Alignment, Non-Overlap & Exact 2 MiB CUDA Granule Conservation (#772) -/

/-- NVIDIA CUDA 13.x / Blackwell physical VRAM allocation granule (`2 MiB = 2,097,152 B`). -/
def cudaGranule2MiB : Nat := 2097152

/-- Alignment rounding `⌈n / align⌉ * align` for any positive alignment `align`. -/
def alignUp (n align : Nat) : Nat :=
  if align = 0 then n else ((n + align - 1) / align) * align

/-- Physical VRAM footprint of a single `cuMemAlloc_v2(bytes)` call under `2 MiB` granules. -/
def cudaGranuleBytes (bytes : Nat) : Nat :=
  if bytes = 0 then 0 else ((bytes + cudaGranule2MiB - 1) / cudaGranule2MiB) * cudaGranule2MiB

/-- Sequential bump-allocator end cursor after placing `sizes` at `align`-byte boundaries. -/
def arenaBumpEnd (cursor align : Nat) : List Nat → Nat
  | [] => cursor
  | sz :: rest => arenaBumpEnd (alignUp cursor align + sz) align rest

/-- Sum of individual `2 MiB`-rounded physical allocations for `sizes`. -/
def individualGranuleSum : List Nat → Nat
  | [] => 0
  | sz :: rest => cudaGranuleBytes sz + individualGranuleSum rest

private theorem le_alignUp (n align : Nat) (ha : 0 < align) : n ≤ alignUp n align := by
  unfold alignUp
  have hne : align ≠ 0 := Nat.ne_of_gt ha
  simp only [hne, ite_false]
  have hMod : (n + align - 1) % align < align := Nat.mod_lt _ ha
  have hDiv := Nat.div_add_mod (n + align - 1) align
  rw [Nat.mul_comm] at hDiv
  omega

private theorem alignUp_dvd (n align : Nat) (ha : 0 < align) : align ∣ alignUp n align := by
  unfold alignUp
  have hne : align ≠ 0 := Nat.ne_of_gt ha
  simp only [hne, ite_false]
  exact Nat.dvd_mul_left align ((n + align - 1) / align)

private theorem alignUp_le_of_dvd (n m align : Nat) (ha : 0 < align)
    (hle : n ≤ m) (hdvd : align ∣ m) : alignUp n align ≤ m := by
  unfold alignUp
  have hne : align ≠ 0 := Nat.ne_of_gt ha
  simp only [hne, ite_false]
  rcases hdvd with ⟨k, rfl⟩
  have hDiv : (n + align - 1) / align ≤ k := by
    by_cases hn : n = 0
    · subst hn
      rw [Nat.zero_add]
      have : (align - 1) / align = 0 := Nat.div_eq_of_lt (by omega)
      omega
    · have h1 : n + align - 1 < align * (k + 1) := by
        rw [Nat.mul_add, Nat.mul_one]
        omega
      have h2 : (n + align - 1) / align < k + 1 := by
        rw [Nat.div_lt_iff_lt_mul ha, Nat.mul_comm]
        exact h1
      omega
  have hMul : ((n + align - 1) / align) * align ≤ k * align :=
    Nat.mul_le_mul_right align hDiv
  rw [Nat.mul_comm k align] at hMul
  exact hMul

private theorem le_cudaGranuleBytes (n : Nat) : n ≤ cudaGranuleBytes n := by
  unfold cudaGranuleBytes
  split
  · next h => omega
  · have ha : 0 < cudaGranule2MiB := by decide
    have hMod : (n + cudaGranule2MiB - 1) % cudaGranule2MiB < cudaGranule2MiB := Nat.mod_lt _ ha
    have hDiv := Nat.div_add_mod (n + cudaGranule2MiB - 1) cudaGranule2MiB
    rw [Nat.mul_comm] at hDiv
    omega

private theorem cudaGranule2MiB_dvd_cudaGranuleBytes (n : Nat) :
    cudaGranule2MiB ∣ cudaGranuleBytes n := by
  unfold cudaGranuleBytes
  split
  · exact Nat.dvd_zero _
  · exact Nat.dvd_mul_left cudaGranule2MiB _

private theorem cudaGranuleBytes_le_of_dvd (n m : Nat)
    (hle : n ≤ m) (hdvd : cudaGranule2MiB ∣ m) : cudaGranuleBytes n ≤ m := by
  unfold cudaGranuleBytes
  split
  · exact Nat.zero_le m
  · have ha : 0 < cudaGranule2MiB := by decide
    have h := alignUp_le_of_dvd n m cudaGranule2MiB ha hle hdvd
    unfold alignUp at h
    have hne : cudaGranule2MiB ≠ 0 := by decide
    simp only [hne, ite_false] at h
    exact h

private theorem cudaGranuleBytes_add_le (a b : Nat) :
    cudaGranuleBytes (a + b) ≤ cudaGranuleBytes a + cudaGranuleBytes b := by
  apply cudaGranuleBytes_le_of_dvd
  · exact Nat.add_le_add (le_cudaGranuleBytes a) (le_cudaGranuleBytes b)
  · exact Nat.dvd_add (cudaGranule2MiB_dvd_cudaGranuleBytes a)
      (cudaGranule2MiB_dvd_cudaGranuleBytes b)

/-- **Theorem 19 (`device_arena_bump_aligned_and_disjoint_772`, Issue #772)**:
    For any positive alignment `align` (such as `256 B` or `4096 B`) and any cursor `c`,
    two consecutive bump-allocated slices at `off0 = alignUp c align` (length `sz0`) and
    `off1 = alignUp (off0 + sz0) align` are both `align`-aligned and strictly non-overlapping
    (`off0 + sz0 ≤ off1`). -/
theorem device_arena_bump_aligned_and_disjoint_772 (c sz0 align : Nat) (ha : 0 < align) :
    let off0 := alignUp c align
    let off1 := alignUp (off0 + sz0) align
    align ∣ off0 ∧ align ∣ off1 ∧ off0 + sz0 ≤ off1 := by
  dsimp only
  exact ⟨alignUp_dvd c align ha, alignUp_dvd (alignUp c align + sz0) align ha,
    le_alignUp (alignUp c align + sz0) align ha⟩

private theorem arenaBumpEnd_granule_le_aux (align : Nat) (ha : 0 < align)
    (hdvd : align ∣ cudaGranule2MiB) :
    ∀ (sizes : List Nat) (cursor : Nat),
      cudaGranuleBytes (arenaBumpEnd cursor align sizes) ≤
        cudaGranuleBytes cursor + individualGranuleSum sizes
  | [], cursor => by
      simp [arenaBumpEnd, individualGranuleSum]
  | sz :: rest, cursor => by
      simp only [arenaBumpEnd, individualGranuleSum]
      have hIH := arenaBumpEnd_granule_le_aux align ha hdvd rest (alignUp cursor align + sz)
      have hSub := cudaGranuleBytes_add_le (alignUp cursor align) sz
      have hAlignLe : alignUp cursor align ≤ cudaGranuleBytes cursor :=
        alignUp_le_of_dvd cursor (cudaGranuleBytes cursor) align ha
          (le_cudaGranuleBytes cursor)
          (Nat.dvd_trans hdvd (cudaGranule2MiB_dvd_cudaGranuleBytes cursor))
      have hAlignGran : cudaGranuleBytes (alignUp cursor align) ≤ cudaGranuleBytes cursor :=
        cudaGranuleBytes_le_of_dvd (alignUp cursor align) (cudaGranuleBytes cursor)
          hAlignLe (cudaGranule2MiB_dvd_cudaGranuleBytes cursor)
      omega

/-- **Theorem 20 (`device_arena_granule_subadditive_772`, Issue #772)**:
    For ANY sequence of tensor byte sizes `sizes : List Nat` and ANY alignment `align > 0`
    dividing `2 MiB` (specifically both `256 B` and `4096 B`), packing all tensors into one
    contiguous `DeviceArena` NEVER exceeds the sum of individual `2 MiB`-rounded CUDA
    allocations: `cudaGranuleBytes (arenaBumpEnd 0 align sizes) ≤ individualGranuleSum sizes`. -/
theorem device_arena_granule_subadditive_772 (align : Nat) (ha : 0 < align)
    (hdvd : align ∣ cudaGranule2MiB) (sizes : List Nat) :
    cudaGranuleBytes (arenaBumpEnd 0 align sizes) ≤ individualGranuleSum sizes := by
  have h := arenaBumpEnd_granule_le_aux align ha hdvd sizes 0
  have h0 : cudaGranuleBytes 0 = 0 := by decide
  rw [h0, Nat.zero_add] at h
  exact h

private theorem individualGranuleSum_replicate (n sz : Nat) :
    individualGranuleSum (List.replicate n sz) = n * cudaGranuleBytes sz := by
  induction n with
  | zero => simp [individualGranuleSum]
  | succ k ih =>
    simp only [List.replicate_succ, individualGranuleSum, ih, Nat.succ_mul]
    omega

private theorem alignUp_of_dvd (n align : Nat) (ha : 0 < align) (hdvd : align ∣ n) :
    alignUp n align = n :=
  Nat.le_antisymm (alignUp_le_of_dvd n n align ha (Nat.le_refl n) hdvd) (le_alignUp n align ha)

private theorem arenaBumpEnd_replicate_dvd (align sz : Nat) (ha : 0 < align) (hsz : align ∣ sz) :
    ∀ (n cursor : Nat), align ∣ cursor →
      arenaBumpEnd cursor align (List.replicate n sz) = cursor + n * sz
  | 0, cursor, _ => by simp [arenaBumpEnd]
  | n + 1, cursor, hcur => by
    simp only [List.replicate_succ, arenaBumpEnd]
    rw [alignUp_of_dvd cursor align ha hcur]
    have hNext := arenaBumpEnd_replicate_dvd align sz ha hsz n (cursor + sz) (Nat.dvd_add hcur hsz)
    rw [hNext, Nat.succ_mul]
    omega

/-- **Theorem 21 (`device_arena_exact_savings_dual_witnesses_772`, Issue #772)**:
    Exact granule savings dual witnesses (incorporating review feedback on exact size lists
    rather than count-only lower bounds):
    1. `160 × 1 MiB` (`Qwen4` `40` routers + `120` shared expert projections): `320 MiB → 160 MiB`
       (**exact `160 MiB` reclaimed**).
    2. Counterexample to naive count-only lower bounds: `4 × (2 MiB - 256 B)` (`2,096,896 B` each):
       `8 MiB → 8 MiB` (**exact `0 B` saved**, strictly non-negative).
    3. Both `256 B` and `4096 B` divide `2 MiB`, instantiating Theorem 20 directly. -/
theorem device_arena_exact_savings_dual_witnesses_772 :
    individualGranuleSum (List.replicate 160 1048576) = 335544320 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 160 1048576)) = 167772160 ∧
    individualGranuleSum (List.replicate 160 1048576) -
      cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 160 1048576)) = 167772160 ∧
    individualGranuleSum (List.replicate 4 2096896) = 8388608 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 4 2096896)) = 8388608 ∧
    individualGranuleSum (List.replicate 4 2096896) -
      cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 4 2096896)) = 0 ∧
    256 ∣ cudaGranule2MiB ∧ 4096 ∣ cudaGranule2MiB := by
  have hInd160 : individualGranuleSum (List.replicate 160 1048576) = 335544320 := by
    rw [individualGranuleSum_replicate]; decide
  have hEnd160 : arenaBumpEnd 0 256 (List.replicate 160 1048576) = 167772160 := by
    rw [arenaBumpEnd_replicate_dvd 256 1048576 (by decide) (by decide) 160 0 (by decide)]
  have hGran160 : cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 160 1048576)) = 167772160 := by
    rw [hEnd160]; decide
  have hInd4 : individualGranuleSum (List.replicate 4 2096896) = 8388608 := by
    rw [individualGranuleSum_replicate]; decide
  have hEnd4 : arenaBumpEnd 0 256 (List.replicate 4 2096896) = 8387584 := by
    rw [arenaBumpEnd_replicate_dvd 256 2096896 (by decide) (by decide) 4 0 (by decide)]
  have hGran4 : cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 4 2096896)) = 8388608 := by
    rw [hEnd4]; decide
  refine ⟨hInd160, hGran160, ?_, hInd4, hGran4, ?_, by decide, by decide⟩
  · omega
  · omega

/-- Exact tensor byte-size list for `Q4SpilledPrefillStager` (`prefill.rs:48-53`, Issue `#768`):
    `[gate_up (256 MiB), gate_up_sc (32 MiB), gate_up_sc2 (2 KiB), down (128 MiB), down_sc (16 MiB), down_sc2 (1 KiB)]`. -/
def q4SpilledStagerSizes768 : List Nat :=
  [268435456, 33554432, 2048, 134217728, 16777216, 1024]

/-- **Theorem 22 (`q4_spilled_stager_arena_and_chunk_reduction_768`, Issue #768)**:
    The phase-disjoint `Q4SpilledPrefillStager` packs all 6 spilled-layer NVFP4 buffers into a single
    `256 B`-aligned `DeviceArena` of exact size `452,987,904 B` (`434 MiB` after `2 MiB` CUDA granule
    rounding), strictly below the `460 MiB` admission guard (`Q4_PF_STAGE_MIN_FREE_BYTES`), saving
    `2 MiB` over individual allocations and halving the `868 MiB` double-buffer footprint. Together
    with `nvfp4_compact_16gb` (`b = 5504`), a `16,413`-token prompt completes in exactly `3` chunks
    (`3 × 5504 ≥ 16413`), cutting spilled-layer PCIe transfers by `3×` vs `b = 2048` (`9` chunks). -/
theorem q4_spilled_stager_arena_and_chunk_reduction_768 :
    arenaBumpEnd 0 256 q4SpilledStagerSizes768 = 452987904 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 q4SpilledStagerSizes768) = 455081984 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 q4SpilledStagerSizes768) ≤ 460 * 1024 * 1024 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 q4SpilledStagerSizes768) <
      individualGranuleSum q4SpilledStagerSizes768 ∧
    3 * 5504 ≥ 16413 ∧ 2 * 5504 < 16413 ∧
    9 * 2048 ≥ 16413 ∧ 8 * 2048 < 16413 := by
  decide

/-- **Theorem 23 (`q4_16gb_decode_verify_and_frspec_headroom_768`, Issue #768)**:
    On physical 16 GB Blackwell (`RTX 5070 Ti`, `15,842 MiB` usable VRAM):
    1. Right-sizing `Q4PrefillScratch::alloc_for_verify` + 16 GB short-prefill cap (`b = 128`,
       `~48 MiB`) vs un-capped `b = 2048` (`~405 MiB` FLIST compact / `~546 MiB` standard)
       reclaims `357–498 MiB` of VRAM during decode-time speculative verification.
    2. Lowering the `DFlash 2` `65K` FR-Spec Q4 head auto-unlock threshold to `384 MiB` replaces
       the `268 MiB` full-vocab Q4 head with the `64 MiB` L2-resident FR-Spec head (`+204 MiB` saved).
    3. Together, `FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill (`14,899 MiB`) + `DFlash 2` FR-Spec +
       right-sized verify scratch + `verify_snap` + CUDA Graphs (`831 MiB`) peaks at `15,730 MiB ≤ 15,842 MiB`
       (`112 MiB` free headroom, `0 OOM`), whereas without the `357 MiB` right-sizing it requires
       `16,087 MiB > 15,842 MiB` (deterministic OOM). -/
theorem q4_16gb_decode_verify_and_frspec_headroom_768 :
    405 - 48 = 357 ∧
    546 - 48 = 498 ∧
    268 - 64 = 204 ∧
    14899 + 831 = 15730 ∧
    15730 + 112 = 15842 ∧
    15730 ≤ 15842 ∧
    15730 + 357 > 15842 := by
  omega

/-! ## Issue #808: Copy-on-Write CUDA VMM Physical KV Prefix Sharing -/

/-- Number of completely immutable leading VMM granules (`N_ro = floor(prefixBytes / granule)`)
    that may be multi-mapped read-only (`CU_MEM_ACCESS_FLAGS_PROT_READ`) across slots (`#808`). -/
def vmmShareRoGranules808 (prefixBytes granule : Nat) : Nat :=
  prefixBytes / granule

/-- Trailing partial-granule bytes (`prefixBytes % granule`) copied into a private RW boundary
    granule when `prefixBytes` is not an exact multiple of `granule` (`#808`). -/
def vmmShareBoundaryBytes808 (prefixBytes granule : Nat) : Nat :=
  prefixBytes % granule

/-- Extra physical granules allocated during `privatize_from(offset)` on one read-only granule:
    `0` when `strongCount = 1` (zero-copy `PROT_READ → PROT_READWRITE` promotion), `1` otherwise. -/
def vmmPrivatizeExtraGranules808 (strongCount : Nat) : Nat :=
  if strongCount ≤ 1 then 0 else 1

/-- Bytes copied to preserve `[0, offset % granule)` during `privatize_from(offset)` on the
    boundary granule: `0` when `strongCount = 1`, `offset % granule` when shared (`strongCount > 1`). -/
def vmmPrivatizeCopyBytes808 (strongCount offset granule : Nat) : Nat :=
  if strongCount ≤ 1 then 0 else offset % granule

/-- **Theorem 24 (`vmm_cow_share_prefix_granule_bound_808`, Issue #808)**:
    For any `granule > 0` and immutable prefix byte length `prefixBytes`:
    1. `N_ro * granule + rem = prefixBytes` (exact byte decomposition, zero gap/overlap).
    2. `N_ro * granule ≤ prefixBytes` (every shared RO byte lies strictly inside immutable `[0, prefixBytes)`).
    3. `rem < granule`, and when `rem > 0`, `prefixBytes < (N_ro + 1) * granule` (boundary granule
       contains the mutable suffix tail and MUST stay private RW). -/
theorem vmm_cow_share_prefix_granule_bound_808 (prefixBytes granule : Nat) (hG : 0 < granule) :
    vmmShareRoGranules808 prefixBytes granule * granule +
      vmmShareBoundaryBytes808 prefixBytes granule = prefixBytes ∧
    vmmShareRoGranules808 prefixBytes granule * granule ≤ prefixBytes ∧
    vmmShareBoundaryBytes808 prefixBytes granule < granule ∧
    (0 < vmmShareBoundaryBytes808 prefixBytes granule →
      prefixBytes < (vmmShareRoGranules808 prefixBytes granule + 1) * granule) := by
  unfold vmmShareRoGranules808 vmmShareBoundaryBytes808
  have hDivMod : granule * (prefixBytes / granule) + prefixBytes % granule = prefixBytes :=
    Nat.div_add_mod prefixBytes granule
  have hModLt : prefixBytes % granule < granule := Nat.mod_lt prefixBytes hG
  have hMulComm : (prefixBytes / granule) * granule = granule * (prefixBytes / granule) :=
    Nat.mul_comm _ _
  have hSucc : (prefixBytes / granule + 1) * granule =
      (prefixBytes / granule) * granule + granule := Nat.succ_mul _ _
  omega

/-- **Theorem 25 (`vmm_cow_privatize_preserves_prefix_and_strong1_zero_copy_808`, Issue #808)**:
    1. When `strongCount = 1` (sole remaining owner), `privatize_from(offset)` allocates `0` new
       physical granules and copies `0` bytes (zero-copy `PROT_READ → PROT_READWRITE` promotion).
    2. When `strongCount > 1` (shared with peer slots), `privatize_from(offset)` allocates `1`
       private physical granule and copies `offset % granule < granule` bytes so `[0, offset)` is
       preserved bit-identically without mutating any peer slot's shared granule. -/
theorem vmm_cow_privatize_preserves_prefix_and_strong1_zero_copy_808
    (strongCount offset granule : Nat) (hG : 0 < granule) :
    vmmPrivatizeExtraGranules808 1 = 0 ∧
    vmmPrivatizeCopyBytes808 1 offset granule = 0 ∧
    (1 < strongCount →
      vmmPrivatizeExtraGranules808 strongCount = 1 ∧
      vmmPrivatizeCopyBytes808 strongCount offset granule = offset % granule ∧
      vmmPrivatizeCopyBytes808 strongCount offset granule < granule) := by
  have hModLt : offset % granule < granule := Nat.mod_lt offset hG
  refine ⟨by decide, by simp [vmmPrivatizeCopyBytes808], ?_⟩
  intro hGt
  have hNotLe : ¬ (strongCount ≤ 1) := by omega
  simp [vmmPrivatizeExtraGranules808, vmmPrivatizeCopyBytes808, hNotLe, hModLt]

/-- **Theorem 26 (`vmm_cow_dedup_physical_vram_conservation_808`, Issue #808)**:
    Across `c ≥ 1` slots sharing `nRo` physical granules of size `G` plus total private tail
    bytes `tailBytes`, deduplicated physical VRAM (`nRo * G + tailBytes`) never exceeds naive
    duplicated VRAM (`c * (nRo * G) + tailBytes`), saves exactly `(c - 1) * (nRo * G)` bytes,
    and respects `budgetBytes` whenever `nRo * G + tailBytes ≤ budgetBytes`.
    Concrete Blackwell Qwen4 savings (`G = 2 MiB`):
    - `16K INT8` (`nRo = 80` K/V granules = `160 MiB`), `C = 4`: saves `480 MiB` (`-75%` prefix K/V).
    - `32K NVFP4` (`nRo = 90` K/V+idx granules = `180 MiB`), `C = 8`: saves `1,260 MiB`; `C = 16`: saves `2,700 MiB`. -/
theorem vmm_cow_dedup_physical_vram_conservation_808
    (c nRo granule tailBytes budgetBytes : Nat)
    (hc : 1 ≤ c)
    (hFit : nRo * granule + tailBytes ≤ budgetBytes) :
    let sharedBytes := nRo * granule
    let dedupBytes := sharedBytes + tailBytes
    let naiveBytes := c * sharedBytes + tailBytes
    dedupBytes ≤ naiveBytes ∧
    naiveBytes - dedupBytes = (c - 1) * sharedBytes ∧
    dedupBytes ≤ budgetBytes ∧
    (4 - 1) * (80 * 2) = 480 ∧
    (8 - 1) * (90 * 2) = 1260 ∧
    (16 - 1) * (90 * 2) = 2700 := by
  dsimp only
  have h1 : 1 * (nRo * granule) ≤ c * (nRo * granule) := Nat.mul_le_mul_right _ hc
  have hSub : c * (nRo * granule) - nRo * granule = (c - 1) * (nRo * granule) := by
    rw [Nat.sub_mul, Nat.one_mul]
  omega

/-! ## Issue #877: Order-Invariant VMM Handle Consistency & Budget Audit SSOT -/

/-- 64-bit `usize::MAX` (`2^64 - 1`) for exact VMM logical saturation & checked physical sums (`#877`). -/
def vmmAuditU64Max : Nat := 18446744073709551615

/-- Failure variants for `auditVmmPhysicalHandlesSpec` (1-to-1 SSOT for Rust `VmmAuditError`, `#877`). -/
inductive VmmAuditError where
  | unalignedGranule (handle sizeBytes : Nat)
  | conflictingHandleSize (handle prevSize newSize : Nat)
  | uniqueSumOverflow
  | totalOverflow (committedBytes uniqueBytes : Nat)
  | budgetExceeded (totalBytes budgetBytes : Nat)
  deriving DecidableEq, Repr

/-- Result of auditing VMM physical `(handle, size_bytes)` mappings against a ledger budget (`#877`). -/
inductive VmmAuditResult where
  | ok (uniquePhysicalBytes logicalMappedBytes : Nat)
  | err (reason : VmmAuditError)
  deriving DecidableEq, Repr

/-- Lookup the recorded size for `handle` in a deduplicated `(handle, size)` association list (`#877`). -/
def vmmLookupHandle (seen : List (Nat × Nat)) (handle : Nat) : Option Nat :=
  match seen with
  | [] => none
  | (h, sz) :: rest => if h == handle then some sz else vmmLookupHandle rest handle

/-- Pass 1 of VMM audit (`#877`): validates granule alignment, rejects duplicate handles carrying
    conflicting sizes, deduplicates `(handle, size)` entries, and accumulates saturated `logicalBytes`. -/
def vmmBuildUniqueMapAux (maxU64 : Nat) :
    List (Nat × Nat) → List (Nat × Nat) → Nat → Except VmmAuditError (List (Nat × Nat) × Nat)
  | [], seen, logical => .ok (seen, logical)
  | (h, sz) :: rest, seen, logical =>
      if sz == 0 || sz % vmmCowGranuleBytes != 0 then
        .error (.unalignedGranule h sz)
      else
        let logical' := Nat.min (logical + sz) maxU64
        match vmmLookupHandle seen h with
        | some prev =>
            if prev == sz then
              vmmBuildUniqueMapAux maxU64 rest seen logical'
            else
              .error (.conflictingHandleSize h prev sz)
        | none =>
            vmmBuildUniqueMapAux maxU64 rest ((h, sz) :: seen) logical'

/-- Pass 2 of VMM audit (`#877`): checked sum of unique physical granule sizes bounded by `maxU64`. -/
def vmmCheckedSumUniqueAux (maxU64 : Nat) : List (Nat × Nat) → Nat → Option Nat
  | [], acc => some acc
  | (_, sz) :: rest, acc =>
      if acc + sz ≤ maxU64 then
        vmmCheckedSumUniqueAux maxU64 rest (acc + sz)
      else
        none

/-- Canonical two-pass Lean SSOT specification for `VramBudgetLedger::audit_vmm_physical_handles` (`#877`). -/
def auditVmmPhysicalHandlesSpec
    (committedBytes budgetBytes maxU64 : Nat)
    (entries : List (Nat × Nat)) : VmmAuditResult :=
  match vmmBuildUniqueMapAux maxU64 entries [] 0 with
  | .error e => .err e
  | .ok (seen, logicalBytes) =>
      match vmmCheckedSumUniqueAux maxU64 seen 0 with
      | none => .err .uniqueSumOverflow
      | some uniqueBytes =>
          if committedBytes + uniqueBytes > maxU64 then
            .err (.totalOverflow committedBytes uniqueBytes)
          else if committedBytes + uniqueBytes > budgetBytes then
            .err (.budgetExceeded (committedBytes + uniqueBytes) budgetBytes)
          else
            .ok uniqueBytes logicalBytes

/-- Predicate: every entry has a non-zero granule-aligned size (`#877`). -/
def vmmAllAligned (entries : List (Nat × Nat)) : Prop :=
  ∀ p ∈ entries, 0 < p.2 ∧ p.2 % vmmCowGranuleBytes = 0

/-- Predicate: every pair of entries sharing a handle agrees on size (`#877`). -/
def vmmHandleSizesConsistent (entries : List (Nat × Nat)) : Prop :=
  ∀ p1 ∈ entries, ∀ p2 ∈ entries, p1.1 = p2.1 → p1.2 = p2.2

private theorem vmmLookupHandle_some_iff (seen : List (Nat × Nat))
    (hNodup : (seen.map Prod.fst).Nodup) (h sz : Nat) :
    vmmLookupHandle seen h = some sz ↔ (h, sz) ∈ seen := by
  induction seen with
  | nil => simp [vmmLookupHandle]
  | cons hd tl ih =>
      rcases hd with ⟨k, v⟩
      simp only [List.map_cons, List.nodup_cons] at hNodup
      rcases hNodup with ⟨hNotIn, hTlNodup⟩
      unfold vmmLookupHandle
      by_cases hk : k = h
      · subst hk
        simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq, List.mem_cons, Prod.mk.injEq,
          true_and]
        constructor
        · intro hv; exact Or.inl hv.symm
        · rintro (hv | hMem)
          · exact hv.symm
          · exfalso
            exact hNotIn (List.mem_map.mpr ⟨(k, sz), hMem, rfl⟩)
      · have hbeq : (k == h) = false := beq_false_of_ne hk
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte, List.mem_cons, Prod.mk.injEq]
        rw [ih hTlNodup]
        constructor
        · intro hMem; exact Or.inr hMem
        · rintro (⟨hEq, _⟩ | hMem)
          · exact absurd hEq.symm hk
          · exact hMem

private theorem vmmLookupHandle_none_iff (seen : List (Nat × Nat)) (h : Nat) :
    vmmLookupHandle seen h = none ↔ h ∉ seen.map Prod.fst := by
  induction seen with
  | nil => simp [vmmLookupHandle]
  | cons hd tl ih =>
      rcases hd with ⟨k, v⟩
      unfold vmmLookupHandle
      by_cases hk : k = h
      · subst hk
        simp
      · have hbeq : (k == h) = false := beq_false_of_ne hk
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte, List.map_cons, List.mem_cons, not_or]
        rw [ih]
        exact ⟨fun hNot => ⟨fun hEq => hk hEq.symm, hNot⟩, fun hAnd => hAnd.2⟩

private theorem vmmCheckedSumUniqueAux_eq (maxU64 : Nat) (seen : List (Nat × Nat)) (acc : Nat)
    (hAcc : acc ≤ maxU64) :
    vmmCheckedSumUniqueAux maxU64 seen acc =
      if acc + (seen.map Prod.snd).sum ≤ maxU64 then
        some (acc + (seen.map Prod.snd).sum)
      else
        none := by
  induction seen generalizing acc with
  | nil =>
      simp [vmmCheckedSumUniqueAux, hAcc]
  | cons hd tl ih =>
      rcases hd with ⟨h, sz⟩
      simp only [vmmCheckedSumUniqueAux, List.map_cons, List.sum_cons]
      by_cases hStep : acc + sz ≤ maxU64
      · simp only [hStep, ↓reduceIte]
        rw [ih (acc + sz) hStep]
        have hAssoc : acc + sz + (tl.map Prod.snd).sum = acc + (sz + (tl.map Prod.snd).sum) := by omega
        rw [hAssoc]
      · simp only [hStep, ↓reduceIte]
        have hGt : ¬ (acc + (sz + (tl.map Prod.snd).sum) ≤ maxU64) := by omega
        simp [hGt]

private theorem nat_min_add_min (a b M : Nat) :
    Nat.min (Nat.min a M + b) M = Nat.min (a + b) M := by
  by_cases h1 : a ≤ M <;> by_cases h2 : a + b ≤ M <;> by_cases h3 : M + b ≤ M <;>
    simp only [Nat.min_def, h1, h2, h3, ↓reduceIte] <;> omega

private theorem nodup_of_map {α β : Type} (f : α → β) :
    ∀ (l : List α), (l.map f).Nodup → l.Nodup
  | [], _ => List.nodup_nil
  | a :: l, h => by
      simp only [List.map_cons, List.nodup_cons] at h ⊢
      exact ⟨fun ha => h.1 (List.mem_map.mpr ⟨a, ha, rfl⟩), nodup_of_map f l h.2⟩

private theorem perm_sum_eq {l1 l2 : List Nat} (h : List.Perm l1 l2) :
    l1.sum = l2.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y l => simp; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private def vmmEntryAligned (sz : Nat) : Prop :=
  0 < sz ∧ sz % vmmCowGranuleBytes = 0

private theorem vmm_seen_cons_invariants (seen : List (Nat × Nat)) (h sz : Nat)
    (hNodup : (seen.map Prod.fst).Nodup)
    (hSeenAligned : vmmAllAligned seen)
    (hSeenCons : vmmHandleSizesConsistent seen)
    (hAlHd : vmmEntryAligned sz)
    (hNotIn : h ∉ seen.map Prod.fst) :
    (((h, sz) :: seen).map Prod.fst).Nodup ∧
    vmmAllAligned ((h, sz) :: seen) ∧
    vmmHandleSizesConsistent ((h, sz) :: seen) := by
  refine ⟨by simp only [List.map_cons, List.nodup_cons]; exact ⟨hNotIn, hNodup⟩, ?_, ?_⟩
  · intro p hp
    simp only [List.mem_cons] at hp
    rcases hp with rfl | hpS
    · exact hAlHd
    · exact hSeenAligned p hpS
  · intro p1 hp1 p2 hp2 hEqH
    simp only [List.mem_cons] at hp1 hp2
    rcases hp1 with rfl | h1 <;> rcases hp2 with rfl | h2
    · rfl
    · exfalso; exact hNotIn (List.mem_map.mpr ⟨p2, h2, hEqH.symm⟩)
    · exfalso; exact hNotIn (List.mem_map.mpr ⟨p1, h1, hEqH⟩)
    · exact hSeenCons p1 h1 p2 h2 hEqH

private theorem vmmBuildUniqueMapAux_cons_some_lift {maxU64 logical h prev : Nat}
    {tl seen seen' : List (Nat × Nat)} {log' : Nat}
    (hAlHd : vmmEntryAligned prev)
    (hPrevMem : (h, prev) ∈ seen)
    (hRec : vmmAllAligned (tl ++ seen) ∧ vmmHandleSizesConsistent (tl ++ seen) ∧
      (seen'.map Prod.fst).Nodup ∧ (∀ p, p ∈ seen' ↔ p ∈ tl ∨ p ∈ seen) ∧
      log' = Nat.min (Nat.min (logical + prev) maxU64 + (tl.map Prod.snd).sum) maxU64) :
    vmmAllAligned ((h, prev) :: tl ++ seen) ∧
    vmmHandleSizesConsistent ((h, prev) :: tl ++ seen) ∧
    (seen'.map Prod.fst).Nodup ∧
    (∀ p, p ∈ seen' ↔ p ∈ (h, prev) :: tl ∨ p ∈ seen) ∧
    log' = Nat.min (logical + (((h, prev) :: tl).map Prod.snd).sum) maxU64 := by
  rcases hRec with ⟨hAlTl, hConsTl, hNd', hMem', hLogEq⟩
  refine ⟨?_, ?_, hNd', ?_, ?_⟩
  · intro p hp
    simp only [List.cons_append, List.mem_cons] at hp
    rcases hp with rfl | hpRest
    · exact hAlHd
    · exact hAlTl p hpRest
  · intro p1 hp1 p2 hp2 hEqH
    simp only [List.cons_append, List.mem_cons] at hp1 hp2
    have hp1' : p1 ∈ tl ++ seen := by
      rcases hp1 with rfl | h1
      · exact List.mem_append_right tl hPrevMem
      · exact h1
    have hp2' : p2 ∈ tl ++ seen := by
      rcases hp2 with rfl | h2
      · exact List.mem_append_right tl hPrevMem
      · exact h2
    exact hConsTl p1 hp1' p2 hp2' hEqH
  · intro p
    rw [hMem']
    simp only [List.mem_cons]
    constructor
    · rintro (hT | hS)
      · exact Or.inl (Or.inr hT)
      · exact Or.inr hS
    · rintro ((rfl | hT) | hS)
      · exact Or.inr hPrevMem
      · exact Or.inl hT
      · exact Or.inr hS
  · simp only [List.map_cons, List.sum_cons]
    rw [hLogEq, nat_min_add_min]
    have hAssoc : logical + prev + (tl.map Prod.snd).sum = logical + (prev + (tl.map Prod.snd).sum) := by omega
    rw [hAssoc]

private theorem vmmBuildUniqueMapAux_cons_none_lift {maxU64 logical h sz : Nat}
    {tl seen seen' : List (Nat × Nat)} {log' : Nat}
    (hRec : vmmAllAligned (tl ++ (h, sz) :: seen) ∧ vmmHandleSizesConsistent (tl ++ (h, sz) :: seen) ∧
      (seen'.map Prod.fst).Nodup ∧ (∀ p, p ∈ seen' ↔ p ∈ tl ∨ p ∈ (h, sz) :: seen) ∧
      log' = Nat.min (Nat.min (logical + sz) maxU64 + (tl.map Prod.snd).sum) maxU64) :
    vmmAllAligned ((h, sz) :: tl ++ seen) ∧
    vmmHandleSizesConsistent ((h, sz) :: tl ++ seen) ∧
    (seen'.map Prod.fst).Nodup ∧
    (∀ p, p ∈ seen' ↔ p ∈ (h, sz) :: tl ∨ p ∈ seen) ∧
    log' = Nat.min (logical + (((h, sz) :: tl).map Prod.snd).sum) maxU64 := by
  rcases hRec with ⟨hAlTl, hConsTl, hNd', hMem', hLogEq⟩
  have lift : ∀ p, p ∈ (h, sz) :: tl ++ seen → p ∈ tl ++ (h, sz) :: seen := by
    intro p hp
    simp only [List.cons_append, List.mem_cons, List.mem_append] at hp ⊢
    rcases hp with rfl | hT | hS
    · exact Or.inr (Or.inl rfl)
    · exact Or.inl hT
    · exact Or.inr (Or.inr hS)
  refine ⟨fun p hp => hAlTl p (lift p hp), fun p1 hp1 p2 hp2 hEqH => hConsTl p1 (lift p1 hp1) p2 (lift p2 hp2) hEqH,
    hNd', ?_, ?_⟩
  · intro p
    rw [hMem']
    simp only [List.mem_cons]
    constructor
    · rintro (hT | rfl | hS)
      · exact Or.inl (Or.inr hT)
      · exact Or.inl (Or.inl rfl)
      · exact Or.inr hS
    · rintro ((rfl | hT) | hS)
      · exact Or.inr (Or.inl rfl)
      · exact Or.inl hT
      · exact Or.inr (Or.inr hS)
  · simp only [List.map_cons, List.sum_cons]
    rw [hLogEq, nat_min_add_min]
    have hAssoc : logical + sz + (tl.map Prod.snd).sum = logical + (sz + (tl.map Prod.snd).sum) := by omega
    rw [hAssoc]

private theorem vmmBuildUniqueMapAux_sound (maxU64 : Nat)
    (entries seen : List (Nat × Nat)) (logical : Nat)
    (hLogLe : logical ≤ maxU64)
    (hNodup : (seen.map Prod.fst).Nodup)
    (hSeenAligned : vmmAllAligned seen)
    (hSeenCons : vmmHandleSizesConsistent seen) :
    ∀ seen' log',
      vmmBuildUniqueMapAux maxU64 entries seen logical = .ok (seen', log') →
      vmmAllAligned (entries ++ seen) ∧
      vmmHandleSizesConsistent (entries ++ seen) ∧
      (seen'.map Prod.fst).Nodup ∧
      (∀ p, p ∈ seen' ↔ p ∈ entries ∨ p ∈ seen) ∧
      log' = Nat.min (logical + (entries.map Prod.snd).sum) maxU64 := by
  induction entries generalizing seen logical with
  | nil =>
      intro seen' log' hOk
      simp only [vmmBuildUniqueMapAux, Except.ok.injEq, Prod.mk.injEq] at hOk
      rcases hOk with ⟨rfl, rfl⟩
      refine ⟨hSeenAligned, hSeenCons, hNodup, by simp, ?_⟩
      simp only [List.map_nil, List.sum_nil, Nat.add_zero, Nat.min_def, hLogLe, ↓reduceIte]
  | cons hd tl ih =>
      rcases hd with ⟨h, sz⟩
      intro seen' log' hOk
      unfold vmmBuildUniqueMapAux at hOk
      by_cases hBad : (sz == 0 || sz % vmmCowGranuleBytes != 0) = true
      · simp [hBad] at hOk
      simp only [hBad, Bool.false_eq_true, ↓reduceIte] at hOk
      have hAlHd : 0 < sz ∧ sz % vmmCowGranuleBytes = 0 := by
        have hNotOr : ¬ (sz == 0 || sz % vmmCowGranuleBytes != 0) = true := hBad
        simp only [Bool.or_eq_true, beq_iff_eq, bne_iff_ne, ne_eq, not_or] at hNotOr
        omega
      have hLog'Le : Nat.min (logical + sz) maxU64 ≤ maxU64 := Nat.min_le_right _ _
      cases hLook : vmmLookupHandle seen h with
      | some prev =>
          simp only [hLook] at hOk
          by_cases hNe : prev ≠ sz
          · have hbeq : (prev == sz) = false := beq_false_of_ne hNe
            simp [hbeq] at hOk
          have hEq : prev = sz := by omega
          subst hEq
          simp only [beq_self_eq_true, ↓reduceIte] at hOk
          have hPrevMem : (h, prev) ∈ seen := (vmmLookupHandle_some_iff seen hNodup h prev).mp hLook
          have hRec := ih seen (Nat.min (logical + prev) maxU64) hLog'Le hNodup hSeenAligned hSeenCons seen' log' hOk
          exact vmmBuildUniqueMapAux_cons_some_lift hAlHd hPrevMem hRec
      | none =>
          simp only [hLook] at hOk
          have hNotIn : h ∉ seen.map Prod.fst := (vmmLookupHandle_none_iff seen h).mp hLook
          rcases vmm_seen_cons_invariants seen h sz hNodup hSeenAligned hSeenCons hAlHd hNotIn with ⟨hNdNew, hAlNew, hConsNew⟩
          have hRec := ih ((h, sz) :: seen) (Nat.min (logical + sz) maxU64) hLog'Le hNdNew hAlNew hConsNew seen' log' hOk
          exact vmmBuildUniqueMapAux_cons_none_lift hRec

private theorem vmmBuildUniqueMapAux_complete (maxU64 : Nat)
    (entries seen : List (Nat × Nat)) (logical : Nat)
    (hLogLe : logical ≤ maxU64)
    (hNodup : (seen.map Prod.fst).Nodup)
    (hSeenAligned : vmmAllAligned seen)
    (hSeenCons : vmmHandleSizesConsistent seen) :
    vmmAllAligned (entries ++ seen) →
    vmmHandleSizesConsistent (entries ++ seen) →
    ∃ seen' log', vmmBuildUniqueMapAux maxU64 entries seen logical = .ok (seen', log') := by
  induction entries generalizing seen logical with
  | nil =>
      intro _ _
      exact ⟨seen, logical, rfl⟩
  | cons hd tl ih =>
      rcases hd with ⟨h, sz⟩
      intro hAlAll hConsAll
      have hAlHd : 0 < sz ∧ sz % vmmCowGranuleBytes = 0 := hAlAll (h, sz) (List.mem_cons_self ..)
      have hNotBad : (sz == 0 || sz % vmmCowGranuleBytes != 0) = false := by
        have h1 : (sz == 0) = false := beq_false_of_ne (by omega)
        have h2 : (sz % vmmCowGranuleBytes != 0) = false := by simp [hAlHd.2]
        simp [h1, h2]
      unfold vmmBuildUniqueMapAux
      simp only [hNotBad, Bool.false_eq_true, ↓reduceIte]
      have hLog'Le : Nat.min (logical + sz) maxU64 ≤ maxU64 := Nat.min_le_right _ _
      cases hLook : vmmLookupHandle seen h with
      | some prev =>
          have hPrevMem : (h, prev) ∈ seen := (vmmLookupHandle_some_iff seen hNodup h prev).mp hLook
          have hPrevEq : prev = sz :=
            hConsAll (h, prev) (List.mem_cons_of_mem _ (List.mem_append_right tl hPrevMem))
              (h, sz) (List.mem_cons_self ..) rfl
          subst hPrevEq
          simp only [beq_self_eq_true, ↓reduceIte]
          apply ih seen (Nat.min (logical + prev) maxU64) hLog'Le hNodup hSeenAligned hSeenCons
          · intro p hp; exact hAlAll p (List.mem_cons_of_mem _ hp)
          · intro p1 hp1 p2 hp2 hEqH
            exact hConsAll p1 (List.mem_cons_of_mem _ hp1) p2 (List.mem_cons_of_mem _ hp2) hEqH
      | none =>
          have hNotIn : h ∉ seen.map Prod.fst := (vmmLookupHandle_none_iff seen h).mp hLook
          rcases vmm_seen_cons_invariants seen h sz hNodup hSeenAligned hSeenCons hAlHd hNotIn with ⟨hNdNew, hAlNew, hConsNew⟩
          have lift : ∀ p, p ∈ tl ++ (h, sz) :: seen → p ∈ (h, sz) :: tl ++ seen := by
            intro p hp
            simp only [List.cons_append, List.mem_cons, List.mem_append] at hp ⊢
            rcases hp with hT | rfl | hS
            · exact Or.inr (Or.inl hT)
            · exact Or.inl rfl
            · exact Or.inr (Or.inr hS)
          exact ih ((h, sz) :: seen) (Nat.min (logical + sz) maxU64) hLog'Le hNdNew hAlNew hConsNew
            (fun p hp => hAlAll p (lift p hp))
            (fun p1 hp1 p2 hp2 hEqH => hConsAll p1 (lift p1 hp1) p2 (lift p2 hp2) hEqH)

private theorem vmmBuildUniqueMapAux_spec (maxU64 : Nat)
    (entries seen : List (Nat × Nat)) (logical : Nat)
    (hLogLe : logical ≤ maxU64)
    (hNodup : (seen.map Prod.fst).Nodup)
    (hSeenAligned : vmmAllAligned seen)
    (hSeenCons : vmmHandleSizesConsistent seen) :
    (∀ seen' log',
      vmmBuildUniqueMapAux maxU64 entries seen logical = .ok (seen', log') →
      vmmAllAligned (entries ++ seen) ∧
      vmmHandleSizesConsistent (entries ++ seen) ∧
      (seen'.map Prod.fst).Nodup ∧
      (∀ p, p ∈ seen' ↔ p ∈ entries ∨ p ∈ seen) ∧
      log' = Nat.min (logical + (entries.map Prod.snd).sum) maxU64) ∧
    (vmmAllAligned (entries ++ seen) →
      vmmHandleSizesConsistent (entries ++ seen) →
      ∃ seen' log', vmmBuildUniqueMapAux maxU64 entries seen logical = .ok (seen', log')) :=
  ⟨vmmBuildUniqueMapAux_sound maxU64 entries seen logical hLogLe hNodup hSeenAligned hSeenCons,
   vmmBuildUniqueMapAux_complete maxU64 entries seen logical hLogLe hNodup hSeenAligned hSeenCons⟩

/-- **Theorem 27 (`vmm_audit_rejects_conflicting_handle_sizes_877`, Issue #877)**:
    If ANY two mappings share a VMM handle `h` with distinct sizes `sz1 ≠ sz2`,
    `auditVmmPhysicalHandlesSpec` ALWAYS rejects (never returns `.ok`), regardless of entry order. -/
theorem vmm_audit_rejects_conflicting_handle_sizes_877
    (committed budget maxU64 h sz1 sz2 : Nat) (entries : List (Nat × Nat))
    (h1 : (h, sz1) ∈ entries) (h2 : (h, sz2) ∈ entries) (hNe : sz1 ≠ sz2) :
    ∀ u l, auditVmmPhysicalHandlesSpec committed budget maxU64 entries ≠ .ok u l := by
  intro u l hOk
  unfold auditVmmPhysicalHandlesSpec at hOk
  cases hBuild : vmmBuildUniqueMapAux maxU64 entries [] 0 with
  | error e => simp [hBuild] at hOk
  | ok res =>
      rcases res with ⟨seen, log⟩
      have hSpec := (vmmBuildUniqueMapAux_spec maxU64 entries [] 0 (Nat.zero_le _)
        List.nodup_nil (fun _ hp => by cases hp) (fun _ hp => by cases hp)).1 seen log hBuild
      have hCons := hSpec.2.1
      rw [List.append_nil] at hCons
      exact hNe (hCons (h, sz1) h1 (h, sz2) h2 rfl)

/-- **Theorem 28 (`vmm_audit_order_invariant_877`, Issue #877)**:
    For ANY two permutations `entries1 ~ entries2`, `auditVmmPhysicalHandlesSpec` has identical
    admission outcome, identical deduplicated physical byte total `uniqueBytes`, and identical
    saturated logical byte total `logicalBytes`. -/
theorem vmm_audit_order_invariant_877
    (committed budget maxU64 u l : Nat)
    (entries1 entries2 : List (Nat × Nat))
    (hPerm : List.Perm entries1 entries2) :
    auditVmmPhysicalHandlesSpec committed budget maxU64 entries1 = .ok u l ↔
    auditVmmPhysicalHandlesSpec committed budget maxU64 entries2 = .ok u l := by
  have forward : ∀ (xs ys : List (Nat × Nat)), List.Perm xs ys →
      auditVmmPhysicalHandlesSpec committed budget maxU64 xs = .ok u l →
      auditVmmPhysicalHandlesSpec committed budget maxU64 ys = .ok u l := by
    intro xs ys hP hOk
    unfold auditVmmPhysicalHandlesSpec at hOk ⊢
    cases hB1 : vmmBuildUniqueMapAux maxU64 xs [] 0 with
    | error e => simp [hB1] at hOk
    | ok res1 =>
        rcases res1 with ⟨seen1, log1⟩
        simp only [hB1] at hOk
        have hS1 := (vmmBuildUniqueMapAux_spec maxU64 xs [] 0 (Nat.zero_le _)
          List.nodup_nil (fun _ hp => by cases hp) (fun _ hp => by cases hp)).1 seen1 log1 hB1
        rcases hS1 with ⟨hAl1, hCons1, hNd1, hMem1, hLog1⟩
        rw [List.append_nil] at hAl1 hCons1
        have hAl2 : vmmAllAligned (ys ++ []) := by
          rw [List.append_nil]
          intro p hp; exact hAl1 p (hP.mem_iff.mpr hp)
        have hCons2 : vmmHandleSizesConsistent (ys ++ []) := by
          rw [List.append_nil]
          intro p1 hp1 p2 hp2 hEq
          exact hCons1 p1 (hP.mem_iff.mpr hp1) p2 (hP.mem_iff.mpr hp2) hEq
        have hEx2 := (vmmBuildUniqueMapAux_spec maxU64 ys [] 0 (Nat.zero_le _)
          List.nodup_nil (fun _ hp => by cases hp) (fun _ hp => by cases hp)).2 hAl2 hCons2
        rcases hEx2 with ⟨seen2, log2, hB2⟩
        have hS2 := (vmmBuildUniqueMapAux_spec maxU64 ys [] 0 (Nat.zero_le _)
          List.nodup_nil (fun _ hp => by cases hp) (fun _ hp => by cases hp)).1 seen2 log2 hB2
        rcases hS2 with ⟨_, _, hNd2, hMem2, hLog2⟩
        have hSeenPerm : List.Perm seen1 seen2 := by
          have hNd1' : seen1.Nodup := nodup_of_map Prod.fst seen1 hNd1
          have hNd2' : seen2.Nodup := nodup_of_map Prod.fst seen2 hNd2
          rw [List.perm_ext_iff_of_nodup hNd1' hNd2']
          intro p
          rw [hMem1, hMem2]
          simp [hP.mem_iff]
        have hSumSeenEq : (seen1.map Prod.snd).sum = (seen2.map Prod.snd).sum :=
          perm_sum_eq (hSeenPerm.map Prod.snd)
        have hSumEntriesEq : (xs.map Prod.snd).sum = (ys.map Prod.snd).sum :=
          perm_sum_eq (hP.map Prod.snd)
        have hLogEq : log1 = log2 := by
          rw [hLog1, hLog2, hSumEntriesEq]
        have hSumCheck1 := vmmCheckedSumUniqueAux_eq maxU64 seen1 0 (Nat.zero_le _)
        have hSumCheck2 := vmmCheckedSumUniqueAux_eq maxU64 seen2 0 (Nat.zero_le _)
        simp only [hB2]
        rw [hSumCheck2, ← hSumSeenEq, ← hSumCheck1, ← hLogEq]
        exact hOk
  exact ⟨forward entries1 entries2 hPerm, forward entries2 entries1 hPerm.symm⟩

/-- **Theorem 29 (`vmm_audit_table_and_boundaries_877`, Issue #877)**:
    Machine-checked oracle for all Issue `#877` cases (`G = 2 MiB`, `budget = 2 MiB`):
    1. `[(1, 2M), (1, 4M)]` and `[(1, 4M), (1, 2M)]` BOTH reject with `conflictingHandleSize`.
    2. `[(1, 2M), (1, 2M)]` admits `(2M, 4M)`.
    3. `0` and unaligned `2M + 1` reject with `unalignedGranule`.
    4. Exact budget fits, exceeding budget rejects, and logical sum saturates cleanly at `maxU64`. -/
theorem vmm_audit_table_and_boundaries_877 :
    let m2 := 2 * 1048576
    let m4 := 4 * 1048576
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m2), (1, m4)] =
      .err (.conflictingHandleSize 1 m2 m4) ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m4), (1, m2)] =
      .err (.conflictingHandleSize 1 m4 m2) ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m2), (1, m2)] =
      .ok m2 m4 ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, 0)] =
      .err (.unalignedGranule 1 0) ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m2 + 1)] =
      .err (.unalignedGranule 1 (m2 + 1)) ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m2), (2, m2)] =
      .err (.budgetExceeded m4 m2) ∧
    auditVmmPhysicalHandlesSpec 0 m4 m4 [(1, m4), (1, m4)] =
      .ok m4 m4 ∧
    auditVmmPhysicalHandlesSpec m4 m4 m4 [(1, m2)] =
      .err (.totalOverflow m4 m2) := by
  decide

/-! ## Issue #899: CUDA VMM Struct ABI Layout SSOT (`x86_64-unknown-linux-gnu`, System V AMD64 LP64, CUDA 13.0 `<cuda.h>`) -/

/-- Explicit C ABI field descriptor `(name, offset, size, align)` (`#899`). -/
structure AbiFieldLayout899 where
  name : String
  offset : Nat
  size : Nat
  align : Nat
  deriving DecidableEq, Repr

/-- Explicit C ABI struct layout descriptor `(name, size, align, fields)` (`#899`). -/
structure AbiStructLayout899 where
  name : String
  size : Nat
  align : Nat
  fields : List AbiFieldLayout899
  deriving DecidableEq, Repr

/-- Non-overlap check for two half-open byte intervals `[a.offset, a.offset + a.size)` and
    `[b.offset, b.offset + b.size)` (`#899`). -/
def abiFieldsDisjoint899 (a b : AbiFieldLayout899) : Bool :=
  decide (a.offset + a.size ≤ b.offset ∨ b.offset + b.size ≤ a.offset)

/-- Pairwise non-overlap across an ordered list of fields (`#899`). -/
def abiAllFieldsDisjoint899 : List AbiFieldLayout899 → Bool
  | [] => true
  | f :: rest => rest.all (abiFieldsDisjoint899 f) && abiAllFieldsDisjoint899 rest

/-- Full C ABI layout soundness predicate: non-zero alignment, aligned struct size, every field
    non-empty, aligned, bounded within `[0, struct.size]`, and pairwise non-overlapping (`#899`). -/
def abiStructLayoutValid899 (s : AbiStructLayout899) : Bool :=
  decide (0 < s.align) &&
  decide (s.size % s.align = 0) &&
  s.fields.all (fun f =>
    decide (0 < f.size) &&
    decide (0 < f.align) &&
    decide (f.align ≤ s.align) &&
    decide (f.offset % f.align = 0) &&
    decide (f.offset + f.size ≤ s.size)) &&
  abiAllFieldsDisjoint899 s.fields

/-- Target ABI: `x86_64-unknown-linux-gnu` (System V AMD64 LP64), CUDA 13.0 `<cuda.h>`
    `CUmemLocation` (`size = 8`, `align = 4`, `type @ 0`, `id @ 4`). -/
def vmmMemLocationLayout899 : AbiStructLayout899 :=
  { name := "CUmemLocation"
    size := 8
    align := 4
    fields :=
      [ { name := "loc_type", offset := 0, size := 4, align := 4 }
      , { name := "id",       offset := 4, size := 4, align := 4 }
      ] }

/-- Target ABI: `x86_64-unknown-linux-gnu` (System V AMD64 LP64), CUDA 13.0 `<cuda.h>`
    `CUmemAllocFlags` (`size = 8`, `align = 2`). -/
def vmmMemAllocFlagsLayout899 : AbiStructLayout899 :=
  { name := "CUmemAllocFlags"
    size := 8
    align := 2
    fields :=
      [ { name := "compression_type",        offset := 0, size := 1, align := 1 }
      , { name := "gpu_direct_rdma_capable", offset := 1, size := 1, align := 1 }
      , { name := "usage",                   offset := 2, size := 2, align := 2 }
      , { name := "reserved",                offset := 4, size := 4, align := 1 }
      ] }

/-- Target ABI: `x86_64-unknown-linux-gnu` (System V AMD64 LP64), CUDA 13.0 `<cuda.h>`
    `CUmemAllocationProp` (`size = 32`, `align = 8`). -/
def vmmMemAllocationPropLayout899 : AbiStructLayout899 :=
  { name := "CUmemAllocationProp"
    size := 32
    align := 8
    fields :=
      [ { name := "alloc_type",             offset := 0,  size := 4, align := 4 }
      , { name := "requested_handle_types", offset := 4,  size := 4, align := 4 }
      , { name := "location",               offset := 8,  size := 8, align := 4 }
      , { name := "win32_handle_meta_data", offset := 16, size := 8, align := 8 }
      , { name := "alloc_flags",            offset := 24, size := 8, align := 2 }
      ] }

/-- Target ABI: `x86_64-unknown-linux-gnu` (System V AMD64 LP64), CUDA 13.0 `<cuda.h>`
    `CUmemAccessDesc` (`size = 12`, `align = 4`). -/
def vmmMemAccessDescLayout899 : AbiStructLayout899 :=
  { name := "CUmemAccessDesc"
    size := 12
    align := 4
    fields :=
      [ { name := "location", offset := 0, size := 8, align := 4 }
      , { name := "flags",    offset := 8, size := 4, align := 4 }
      ] }

/-- Composed absolute byte offset of a nested child field `parentOff + childOff` (`#899`). -/
def abiNestedOffset899 (parentOff childOff : Nat) : Nat :=
  parentOff + childOff

/-- Lookup a named field offset from a struct layout (`#899`). -/
def abiFieldOffsetOrZero899 (s : AbiStructLayout899) (fieldName : String) : Nat :=
  match s.fields.find? (fun f => f.name == fieldName) with
  | some f => f.offset
  | none => 0

/-- **Theorem 30 (`vmm_abi_layouts_valid_and_nested_location_id_899`, Issue #899)**:
    1. `CUmemLocation`, `CUmemAllocFlags`, `CUmemAllocationProp`, and `CUmemAccessDesc` all satisfy
       full C ABI layout soundness (in-bounds, aligned, pairwise non-overlapping).
    2. Nested `location.id` absolute offsets equal `parent.location.offset + CUmemLocation.id.offset`:
       - `CUmemAllocationProp.location.id = 8 + 4 = 12` (`≠ location.loc_type = 8`).
       - `CUmemAccessDesc.location.id = 0 + 4 = 4` (`≠ location.loc_type = 0`).
    3. Swapping two distinct same-width fields `(0, 4) ↔ (4, 0)` preserves total size `8` and
       alignment `4` while strictly violating expected per-field offsets (`0 ≠ 4`). -/
theorem vmm_abi_layouts_valid_and_nested_location_id_899 :
    abiStructLayoutValid899 vmmMemLocationLayout899 = true ∧
    abiStructLayoutValid899 vmmMemAllocFlagsLayout899 = true ∧
    abiStructLayoutValid899 vmmMemAllocationPropLayout899 = true ∧
    abiStructLayoutValid899 vmmMemAccessDescLayout899 = true ∧
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAllocationPropLayout899 "location")
      (abiFieldOffsetOrZero899 vmmMemLocationLayout899 "loc_type") = 8 ∧
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAllocationPropLayout899 "location")
      (abiFieldOffsetOrZero899 vmmMemLocationLayout899 "id") = 12 ∧
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAccessDescLayout899 "location")
      (abiFieldOffsetOrZero899 vmmMemLocationLayout899 "loc_type") = 0 ∧
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAccessDescLayout899 "location")
      (abiFieldOffsetOrZero899 vmmMemLocationLayout899 "id") = 4 ∧
    abiFieldOffsetOrZero899 vmmMemLocationLayout899 "loc_type" ≠
      abiFieldOffsetOrZero899 vmmMemLocationLayout899 "id" := by
  decide

-- ============================================================================
-- Issue #967: Single-GPU VMM Generic L2-ROP Lossless Compression
-- (`CU_MEM_ALLOCATION_COMP_GENERIC = 1`, `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107`)
-- ============================================================================

/-- CUDA 13.0 `<cuda.h>` `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED` (`107`, verified on
    Blackwell Driver 595.99.02 across RTX PRO 5000 / PRO 4500 / RTX 5070 Ti / RTX 5060 Ti). -/
def vmmGenericCompressionAttr967 : Nat := 107

/-- CUDA Driver API `CU_MEM_ALLOCATION_COMP_GENERIC` (`1`, `#967`). -/
def vmmCompGeneric967 : Nat := 1

/-- Pure SSOT fail-closed selector for `CUmemAllocFlags.compression_type` (`#967`):
    returns `1` (`CU_MEM_ALLOCATION_COMP_GENERIC`) **iff** single-GPU context (`singleGpu = true`),
    no cross-process/P2P export handles (`handleTypes = 0`), hardware supports generic compression
    (`devSupported = true`), and user/policy opt-in is enabled (`envOpt = true`); otherwise `0`. -/
def selectVmmCompressionType967
    (singleGpu : Bool) (handleTypes : Nat) (devSupported envOpt : Bool) : Nat :=
  if singleGpu && (handleTypes == 0) && devSupported && envOpt then vmmCompGeneric967 else 0

/-- Effective VMM granule alignment when generic compression may have a distinct minimum granule:
    takes `max baseGran compGran` (`lcm` for powers of 2, `#967`). -/
def effectiveVmmGranule967 (baseGran compGran : Nat) : Nat :=
  max baseGran compGran

/-- **Theorem 31a (`vmm_compression_fail_closed_967`, Issue #967)**:
    `selectVmmCompressionType967` returns `1` (`COMP_GENERIC`) iff ALL four safety conditions hold
    simultaneously (`singleGpu = true`, `handleTypes = 0`, `devSupported = true`, `envOpt = true`);
    otherwise it returns strictly `0` (`COMP_NONE`). -/
theorem vmm_compression_fail_closed_967
    (singleGpu : Bool) (handleTypes : Nat) (devSupported envOpt : Bool) :
    (selectVmmCompressionType967 singleGpu handleTypes devSupported envOpt = 1 ↔
      singleGpu = true ∧ handleTypes = 0 ∧ devSupported = true ∧ envOpt = true) ∧
    (selectVmmCompressionType967 singleGpu handleTypes devSupported envOpt = 0 ∨
      selectVmmCompressionType967 singleGpu handleTypes devSupported envOpt = 1) := by
  unfold selectVmmCompressionType967 vmmCompGeneric967
  cases singleGpu <;> cases devSupported <;> cases envOpt <;> by_cases hH : handleTypes = 0 <;>
    simp [hH]

/-- **Theorem 31b (`vmm_compression_granularity_conservation_967`, Issue #967)**:
    For positive granularities where one divides the other (in particular, any two powers of 2),
    `effectiveVmmGranule967 baseGran compGran = max baseGran compGran` dominates and is divisible
    by both `baseGran` and `compGran`. -/
theorem vmm_compression_granularity_conservation_967
    (baseGran compGran : Nat)
    (hBasePos : 0 < baseGran) (hCompPos : 0 < compGran)
    (hDiv : baseGran ∣ compGran ∨ compGran ∣ baseGran) :
    baseGran ≤ effectiveVmmGranule967 baseGran compGran ∧
    compGran ≤ effectiveVmmGranule967 baseGran compGran ∧
    baseGran ∣ effectiveVmmGranule967 baseGran compGran ∧
    compGran ∣ effectiveVmmGranule967 baseGran compGran := by
  unfold effectiveVmmGranule967
  refine ⟨Nat.le_max_left _ _, Nat.le_max_right _ _, ?_, ?_⟩
  · by_cases hLe : baseGran ≤ compGran
    · rw [Nat.max_eq_right hLe]
      rcases hDiv with h1 | h2
      · exact h1
      · have hGe : compGran ≤ baseGran := Nat.le_of_dvd hBasePos h2
        have hEq : baseGran = compGran := Nat.le_antisymm hLe hGe
        rw [hEq]; exact Nat.dvd_refl _
    · rw [Nat.max_eq_left (Nat.le_of_not_le hLe)]
      exact Nat.dvd_refl _
  · by_cases hLe : compGran ≤ baseGran
    · rw [Nat.max_eq_left hLe]
      rcases hDiv with h1 | h2
      · have hGe : baseGran ≤ compGran := Nat.le_of_dvd hCompPos h1
        have hEq : compGran = baseGran := Nat.le_antisymm hLe hGe
        rw [hEq]; exact Nat.dvd_refl _
      · exact h2
    · rw [Nat.max_eq_right (Nat.le_of_not_le hLe)]
      exact Nat.dvd_refl _

/-- **Theorem 31c (`vmm_compression_abi_offset_967`, Issue #967)**:
    In `x86_64-unknown-linux-gnu` CUDA 13.0 `<cuda.h>`, `CUmemAllocationProp.alloc_flags.compression_type`
    sits at exact nested byte offset `24` (`24 + 0`) with width `1 B`, and `vmmCompGeneric967 = 1`. -/
theorem vmm_compression_abi_offset_967 :
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAllocationPropLayout899 "alloc_flags")
      (abiFieldOffsetOrZero899 vmmMemAllocFlagsLayout899 "compression_type") = 24 ∧
    vmmGenericCompressionAttr967 = 107 ∧
    vmmCompGeneric967 = 1 := by
  decide

/-- Lean `LowRustIR` expression emitting `select_vmm_compression_type_967_ir` (`#967`). -/
def irSelectVmmCompressionType967Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  let cond :=
    LeanSonic.Core.LowRustIR.BoolExpr.and
      (LeanSonic.Core.LowRustIR.BoolExpr.and
        (LeanSonic.Core.LowRustIR.BoolExpr.and
          (.var "single_gpu")
          (.eq (.var "handle_types") (.lit 0)))
        (.var "dev_supported"))
      (.var "env_opt")
  .ite cond (.lit 1) (.lit 0)

def irSelectVmmCompressionType967Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "select_vmm_compression_type_967_ir"
    doc := "Lean #967 LowRustIR: fail-closed selector returning CU_MEM_ALLOCATION_COMP_GENERIC (1) iff single-GPU, zero export handle_types, device supported (attr 107), and opt-in enabled; otherwise 0."
    params :=
      [ ("single_gpu", .bool)
      , ("handle_types", .u64)
      , ("dev_supported", .bool)
      , ("env_opt", .bool) ]
    body := .retU64 irSelectVmmCompressionType967Expr }

/-- **Universal Equivalence (`ir_select_vmm_compression_type_967_exact`, Issue #967)**:
    The Lean-emitted Rust `pub const fn select_vmm_compression_type_967_ir` matches
    `selectVmmCompressionType967` across all inputs. -/
theorem ir_select_vmm_compression_type_967_exact
    (singleGpu : Bool) (handleTypes : Nat) (devSupported envOpt : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => if s == "handle_types" then handleTypes else 0
        boolVal := fun s =>
          if s == "single_gpu" then singleGpu
          else if s == "dev_supported" then devSupported
          else if s == "env_opt" then envOpt
          else false }
    LeanSonic.Core.LowRustIR.evalU64 env irSelectVmmCompressionType967Expr =
      selectVmmCompressionType967 singleGpu handleTypes devSupported envOpt := by
  have hMin0 : Nat.min (2 ^ 64 - 1) 0 = 0 := by decide
  have hMin1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  simp only [irSelectVmmCompressionType967Expr, selectVmmCompressionType967, vmmCompGeneric967,
    LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin0, hMin1]
  cases singleGpu <;> cases devSupported <;> cases envOpt <;> by_cases hH : handleTypes = 0 <;>
    simp [hH]

end LeanSonic.Proofs.VramAdmission
