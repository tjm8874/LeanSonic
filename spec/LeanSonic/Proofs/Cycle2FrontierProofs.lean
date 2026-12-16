/-
  LeanSonic — Cycle 2 & v1.0.0 `Qwen3.8-Flash-Next` Formal Verification Suite
  ============================================================================
  Machine-checked Lean 4 theorems (zero `sorry`, zero `axiom`) covering:
    1. Full-Repo Strict `sm_120` Hardware Launch Audit across `phase1KernelSuite`,
       `cycle9ConvFuseAndVerifyMoeSuite`, `verifyLaunchFusionSuite`, and all 25
       `Qwen3.8-Flash-Next` kernels (`cycle3Qwen38KernelSuite` + `v100Qwen38FastKernelSuite`).
    2. Non-Shadowed Dispatch Partitioning Law preventing unreachable fast-path
       dead branches (modeling & fixing the `spec_k == 0` guard-shadowing bug in #186).
    3. Global PDL (`griddepcontrol.wait` / `ACQBULK`) Weight-Preload Causality &
       Zero-RAW-Hazard Theorem (#152 P0-B).
    4. `ZipFusion` (`arXiv:2610.33719`) `12-Bit` (`75%` Size) Lossless `BF16` KV
       Cache Encoding & 4-Lane 32-Bit SWAR Register Reconstruction (kernel-checked).
    5. `CVSA` (`arXiv:2611.10634`) Exact Coverage Partition & Output-Error Identity
       for `Qwen3.8` QSA / 128K Sparse Attention closed-loop quality control.
    6. Branchless SWA Ring Modulo Hoisting Equivalence (`uint32` tile-header hoist)
       & Monotonic In-Place Tree-Verify KV/Conv Compaction No-Clobber Proof.
    7. `v1.0.0` `Z24` (`24-Bit` `(scale, bias)` = `lo_u32 + hi_u32`) `0-ULP` Lossless
       `BF16 -> FP32` Reconstruction Bijection across `±0.0` and all 15-exponent windows,
       plus `stride = 9` `float4` (`36`-bank) SMEM Bank-Conflict Freedom Law.
-/

import LeanSonic.Axioms
import LeanSonic.Proofs.Inkling2Mini
import LeanSonic.Proofs.ServingAndPrompt
import LeanSonic.Proofs.SpilledAndEngram
import LeanSonic.Proofs.Cycle1FrontierProofs

namespace LeanSonic.Proofs.Cycle2Frontier

open LeanSonic
open LeanSonic.Proofs
open LeanSonic.Proofs.Cycle1Frontier

-- ============================================================================
-- 1. Full-Repository Strict `sm_120` Hardware Launch Audit (53 Kernels)
-- ============================================================================

theorem all_remaining_leansonic_suites_pass_strict :
    ((phase1KernelSuite ++
      cycle9ConvFuseAndVerifyMoeSuite ++
      verifyLaunchFusionSuite ++
      [kInk2Bf16GemvRouterB, kInk2Q8Dp4aGemv] ++
      cycle3Qwen38KernelSuite ++
      v100Qwen38FastKernelSuite).all checkSm120KernelStrict) = true := by
  decide

-- ============================================================================
-- 2. Non-Shadowed Dispatch Partitioning Law (Preventing Issue #186 Bug Class)
-- ============================================================================

structure Spec0DispatchCtx where
  specKZero : Bool
  fixedLength : Bool
  hasStreamOrStopCallback : Bool
  nTokensGe2 : Bool
  deriving Repr, DecidableEq

inductive DecodeExecRoute where
  | speculativeLoop
  | gpuTokenChain64
  | hostPerTokenSync
  deriving Repr, DecidableEq

def allSpec0Ctxs : List Spec0DispatchCtx :=
  [false, true].flatMap fun a =>
    [false, true].flatMap fun b =>
      [false, true].flatMap fun c =>
        [false, true].map fun d =>
          { specKZero := a, fixedLength := b, hasStreamOrStopCallback := c, nTokensGe2 := d }

def evalDispatchTable (rules : List (Spec0DispatchCtx → Option DecodeExecRoute))
    (ctx : Spec0DispatchCtx) : Option DecodeExecRoute :=
  rules.findSome? (fun r => r ctx)

def isRouteReachable (rules : List (Spec0DispatchCtx → Option DecodeExecRoute))
    (target : DecodeExecRoute) : Bool :=
  allSpec0Ctxs.any (fun ctx => evalDispatchTable rules ctx == some target)

def buggyIssue186Dispatch : List (Spec0DispatchCtx → Option DecodeExecRoute) :=
  [ fun c => if c.specKZero then some .hostPerTokenSync else none
  , fun c => if c.specKZero && c.fixedLength && !c.hasStreamOrStopCallback && c.nTokensGe2
             then some .gpuTokenChain64 else none
  , fun c => if !c.specKZero then some .speculativeLoop else none ]

def repairedIssue186Dispatch : List (Spec0DispatchCtx → Option DecodeExecRoute) :=
  [ fun c => if c.specKZero && c.fixedLength && !c.hasStreamOrStopCallback && c.nTokensGe2
             then some .gpuTokenChain64 else none
  , fun c => if c.specKZero then some .hostPerTokenSync else none
  , fun _ => some .speculativeLoop ]

theorem issue186_buggy_shadows_gpu_token_chain :
    isRouteReachable buggyIssue186Dispatch .gpuTokenChain64 = false := by
  decide

theorem issue186_repaired_all_routes_reachable_and_total :
    isRouteReachable repairedIssue186Dispatch .gpuTokenChain64 = true ∧
    isRouteReachable repairedIssue186Dispatch .hostPerTokenSync = true ∧
    isRouteReachable repairedIssue186Dispatch .speculativeLoop = true ∧
    (allSpec0Ctxs.all fun c => (evalDispatchTable repairedIssue186Dispatch c).isSome) = true := by
  decide

-- ============================================================================
-- 3. Global PDL (`ACQBULK`) Weight-Preload Causality & Zero-RAW-Hazard Proof
-- ============================================================================

inductive MemoryRegionKind where
  | staticWeight
  | upstreamMutable
  deriving Repr, DecidableEq

structure PdlMemOp where
  step : Nat
  region : MemoryRegionKind
  deriving Repr, DecidableEq

structure PdlEdgeSchedule where
  producerMutWrites : List Nat
  producerTriggerStep : Nat
  consumerWaitStep : Nat
  consumerReads : List PdlMemOp
  deriving Repr, DecidableEq

def PdlEdgeWellFormed (s : PdlEdgeSchedule) : Prop :=
  (∀ w ∈ s.producerMutWrites, w < s.producerTriggerStep) ∧
  (s.producerTriggerStep < s.consumerWaitStep) ∧
  (∀ r ∈ s.consumerReads, r.region = .upstreamMutable → s.consumerWaitStep < r.step)

theorem pdl_preload_zero_raw_hazard (s : PdlEdgeSchedule) (hWf : PdlEdgeWellFormed s)
    (w : Nat) (hw : w ∈ s.producerMutWrites)
    (r : PdlMemOp) (hr : r ∈ s.consumerReads) (hMut : r.region = .upstreamMutable) :
    w < r.step := by
  rcases hWf with ⟨hProd, hEdge, hCons⟩
  have h1 : w < s.producerTriggerStep := hProd w hw
  have h2 : s.consumerWaitStep < r.step := hCons r hr hMut
  omega

-- ============================================================================
-- 4. `ZipFusion` (`arXiv:2610.33719`) 12-Bit Lossless BF16 KV SWAR Proof
-- ============================================================================

private theorem nat_mul_pow_or_eq_add (a b k : Nat) (hb : b < 2 ^ k) :
    (a * 2 ^ k) ||| b = a * 2 ^ k + b := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, show a * 2 ^ k = a <<< k from (Nat.shiftLeft_eq a k).symm, Nat.testBit_shiftLeft]
  rw [Nat.shiftLeft_eq]
  by_cases hik : i < k
  · have hnk : ¬(k ≤ i) := by omega
    simp only [hnk, decide_false, Bool.false_and, Bool.false_or]
    have hdiv : (a * 2 ^ k + b) / 2 ^ i = a * 2 ^ (k - i) + b / 2 ^ i := by
      have hpow : 2 ^ k = 2 ^ i * 2 ^ (k - i) := by rw [← Nat.pow_add]; congr 1; omega
      rw [hpow, ← Nat.mul_assoc, Nat.mul_comm a (2 ^ i), Nat.mul_assoc,
        Nat.mul_add_div (Nat.two_pow_pos i)]
    simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hdiv]
    rw [Nat.and_comm 1 _, Nat.and_comm 1 _, Nat.and_one_is_mod, Nat.and_one_is_mod]
    have heven : (a * 2 ^ (k - i)) % 2 = 0 := by
      have hk1 : k - i = (k - i - 1) + 1 := by omega
      rw [hk1, Nat.pow_succ, ← Nat.mul_assoc]; omega
    have hmod : (a * 2 ^ (k - i) + b / 2 ^ i) % 2 = (b / 2 ^ i) % 2 := by omega
    rw [hmod]
  · have hge : k ≤ i := by omega
    have hbt : b.testBit i = false := Nat.testBit_lt_two_pow (by
      calc b < 2 ^ k := hb
           _ ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) hge)
    simp only [hge, decide_true, Bool.true_and, hbt, Bool.or_false]
    have hdiv : (a * 2 ^ k + b) / 2 ^ i = a / 2 ^ (i - k) := by
      have h2i : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by rw [← Nat.pow_add]; congr 1; omega
      rw [h2i, ← Nat.div_div_eq_div_mul]
      congr 1
      rw [Nat.mul_comm a (2 ^ k), Nat.mul_add_div (Nat.two_pow_pos k), Nat.div_eq_of_lt hb, Nat.add_zero]
    simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hdiv]

private theorem nat_and_two_pow_sub_one (a k : Nat) :
    a &&& (2 ^ k - 1) = a % 2 ^ k := by -- allow-unguarded: 1 <= 2^k for all Nat k
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow_sub_one, Nat.testBit_mod_two_pow]
  cases decide (i < k) <;> simp

private theorem nat_and_two_pow (a k : Nat) :
    a &&& (2 ^ k) = ((a / 2 ^ k) % 2) * 2 ^ k := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases hik : i = k
  · subst hik
    simp only [decide_true, Bool.and_true]
    have hmul : ((a / 2 ^ i) % 2) * 2 ^ i = ((a / 2 ^ i) % 2) <<< i := by rw [Nat.shiftLeft_eq]
    rw [hmul, Nat.testBit_shiftLeft]
    simp [Nat.testBit, Nat.shiftRight_eq_div_pow]
  · have hne : decide (k = i) = false := by simp [Ne.symm hik]
    rw [hne, Bool.and_false]
    have hmul : ((a / 2 ^ k) % 2) * 2 ^ k = ((a / 2 ^ k) % 2) <<< k := by rw [Nat.shiftLeft_eq]
    rw [hmul, Nat.testBit_shiftLeft]
    by_cases hle : k ≤ i
    · have hgt : 1 ≤ i - k := by omega
      have hlt : (a / 2 ^ k) % 2 < 2 ^ (i - k) := by
        have h2 : 2 ≤ 2 ^ (i - k) := by
          calc 2 = 2 ^ 1 := by decide
               _ ≤ 2 ^ (i - k) := Nat.pow_le_pow_right (by omega) hgt
        omega
      simp [hle, Nat.testBit_lt_two_pow hlt]
    · simp [hle]

private theorem nat_testBit_zero_of_and_zero (a m i : Nat)
    (hAnd : a &&& m = 0) (hBit : m.testBit i = true) :
    a.testBit i = false := by
  have h := congrArg (fun n => n.testBit i) hAnd
  rw [Nat.testBit_and, hBit, Bool.and_true, Nat.zero_testBit] at h
  exact h

private theorem byte_mask_78_lt (x s : Nat)
    (h3 : x.testBit (s + 3) = false)
    (h4 : x.testBit (s + 4) = false)
    (h5 : x.testBit (s + 5) = false)
    (h6 : x.testBit (s + 6) = false) :
    ((x / 2 ^ s) % 256) % 128 < 8 := by
  have hbit : ∀ j, j < 4 → ((x / 2 ^ s) / 8).testBit j = false := by
    intro j hj
    have hdiv : (x / 2 ^ s) / 8 / 2 ^ j = x / 2 ^ (s + (3 + j)) := by
      have h8 : (8 : Nat) = 2 ^ 3 := by decide
      rw [h8, Nat.div_div_eq_div_mul, Nat.div_div_eq_div_mul, ← Nat.pow_add, ← Nat.pow_add]
    simp only [Nat.testBit, Nat.shiftRight_eq_div_pow] at h3 h4 h5 h6 ⊢
    rw [hdiv]
    match j with
    | 0 => exact h3
    | 1 => exact h4
    | 2 => exact h5
    | 3 => exact h6
  have hmod16 : ((x / 2 ^ s) / 8) % 16 = 0 := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.zero_testBit, show (16 : Nat) = 2 ^ 4 from rfl, Nat.testBit_mod_two_pow]
    by_cases hi : i < 4
    · simp [hi, hbit i hi]
    · simp [hi]
  omega

def bf16Exp (x : BitVec 16) : BitVec 8 :=
  (x >>> 7).truncate 8

def zipfusionLowByte (x : BitVec 16) : BitVec 8 :=
  x.truncate 8

def zipfusionCode4 (x : BitVec 16) (baseEven : BitVec 8) : BitVec 8 :=
  let signBit := ((x >>> 15).truncate 8) &&& 0x01#8
  let expDiffHalf := ((bf16Exp x - baseEven) >>> 1) &&& 0x07#8
  (signBit <<< 3) ||| expDiffHalf

def zipfusionRestoreHighByte (code4 : BitVec 8) (baseEven : BitVec 8) : BitVec 8 :=
  let positioned := ((code4 &&& 0x08#8) <<< 4) ||| (code4 &&& 0x07#8)
  positioned + (baseEven >>> 1)

def zipfusionReconstructBf16 (code4 lowByte baseEven : BitVec 8) : BitVec 16 :=
  ((zipfusionRestoreHighByte code4 baseEven).zeroExtend 16 <<< 8) ||| (lowByte.zeroExtend 16)

theorem zipfusion_12bit_bf16_lossless (x : BitVec 16) (baseEven : BitVec 8)
    (hEven : baseEven &&& 0x01#8 = 0#8)
    (hMaxBase : baseEven <= 240#8)
    (hLo : baseEven <= bf16Exp x)
    (hHi : bf16Exp x <= baseEven + 15#8) :
    zipfusionReconstructBf16 (zipfusionCode4 x baseEven) (zipfusionLowByte x) baseEven = x := by
  unfold zipfusionReconstructBf16 zipfusionRestoreHighByte zipfusionCode4 zipfusionLowByte bf16Exp at *
  have hEvN : baseEven.toNat % 2 = 0 := by
    have := congrArg BitVec.toNat hEven
    simpa [BitVec.toNat_and, show (0x01#8).toNat = 2 ^ 1 - 1 from rfl, nat_and_two_pow_sub_one] using this
  have hMaxN : baseEven.toNat ≤ 240 := by simpa [BitVec.le_def] using hMaxBase
  have hLoN : baseEven.toNat ≤ (x.toNat / 128) % 256 := by
    simpa [BitVec.le_def, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow] using hLo
  have hHiN : (x.toNat / 128) % 256 ≤ (baseEven.toNat + 15) % 256 := by
    simpa [BitVec.le_def, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_add,
      Nat.shiftRight_eq_div_pow] using hHi
  have hxLt : x.toNat < 65536 := x.isLt
  have hbLt : baseEven.toNat < 256 := baseEven.isLt
  apply BitVec.eq_of_toNat_eq
  have h1 : (((x >>> 15).truncate 8) &&& 0x01#8).toNat = x.toNat / 32768 := by
    rw [BitVec.toNat_and, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
    rw [show (0x01#8).toNat = 2 ^ 1 - 1 from rfl, nat_and_two_pow_sub_one]
    omega
  have h2 : (((((x >>> 7).truncate 8) - baseEven) >>> 1) &&& 0x07#8).toNat =
      (((x.toNat / 128) % 256) - baseEven.toNat) / 2 := by
    rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, BitVec.toNat_sub, BitVec.toNat_setWidth,
      BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
    rw [show (0x07#8).toNat = 2 ^ 3 - 1 from rfl, nat_and_two_pow_sub_one]
    omega
  have hcode : ((((x >>> 15).truncate 8 &&& 0x01#8) <<< 3) |||
      ((((x >>> 7).truncate 8 - baseEven) >>> 1) &&& 0x07#8)).toNat =
      (x.toNat / 32768) * 8 + (((x.toNat / 128) % 256) - baseEven.toNat) / 2 := by
    rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, h1, h2, Nat.shiftLeft_eq]
    rw [Nat.mod_eq_of_lt (by omega : (x.toNat / 32768) * 2 ^ 3 < 2 ^ 8)]
    exact nat_mul_pow_or_eq_add (x.toNat / 32768) _ 3 (by omega)
  generalize hC : (((x >>> 15).truncate 8 &&& 0x01#8) <<< 3) |||
      ((((x >>> 7).truncate 8 - baseEven) >>> 1) &&& 0x07#8) = code4 at hcode ⊢
  have h8 : (code4 &&& 0x08#8).toNat = (x.toNat / 32768) * 8 := by
    rw [BitVec.toNat_and, hcode, show (0x08#8).toNat = 2 ^ 3 from rfl, nat_and_two_pow]
    omega
  have h7 : (code4 &&& 0x07#8).toNat = (((x.toNat / 128) % 256) - baseEven.toNat) / 2 := by
    rw [BitVec.toNat_and, hcode, show (0x07#8).toNat = 2 ^ 3 - 1 from rfl, nat_and_two_pow_sub_one]
    omega
  have hpos : (((code4 &&& 0x08#8) <<< 4) ||| (code4 &&& 0x07#8)).toNat =
      (x.toNat / 32768) * 128 + (((x.toNat / 128) % 256) - baseEven.toNat) / 2 := by
    rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, h8, h7, Nat.shiftLeft_eq]
    have hmul : ((x.toNat / 32768) * 8 * 2 ^ 4) % 2 ^ 8 = (x.toNat / 32768) * 2 ^ 7 := by omega
    rw [hmul]
    exact nat_mul_pow_or_eq_add (x.toNat / 32768) _ 7 (by omega)
  have hhi : ((((code4 &&& 0x08#8) <<< 4) ||| (code4 &&& 0x07#8)) + (baseEven >>> 1)).toNat =
      x.toNat / 256 := by
    rw [BitVec.toNat_add, hpos, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
    omega
  rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth, BitVec.toNat_setWidth,
    BitVec.toNat_setWidth, hhi, Nat.shiftLeft_eq]
  rw [Nat.mod_eq_of_lt (by omega : x.toNat / 256 < 2 ^ 16),
    Nat.mod_eq_of_lt (by omega : x.toNat % 2 ^ 8 < 2 ^ 16),
    Nat.mod_eq_of_lt (by omega : x.toNat / 256 * 2 ^ 8 < 2 ^ 16)]
  have hOr := nat_mul_pow_or_eq_add (x.toNat / 256) (x.toNat % 2 ^ 8) 8 (by omega)
  rw [hOr]
  omega

def zipfusionSwar4HighBytes (positioned4 : BitVec 32) (baseEven : BitVec 8) : BitVec 32 :=
  let bHalf := ((baseEven >>> 1).zeroExtend 32) * 0x01010101#32
  positioned4 + bHalf

private theorem zipfusion_swar4_no_carry_bounds (positioned4 : BitVec 32) (baseEven : BitVec 8)
    (hMask : positioned4 &&& 0x78787878#32 = 0#32)
    (hMaxBase : baseEven <= 240#8) :
    positioned4.toNat % 256 + baseEven.toNat / 2 < 256 ∧
    (positioned4.toNat / 256) % 256 + baseEven.toNat / 2 < 256 ∧
    (positioned4.toNat / 65536) % 256 + baseEven.toNat / 2 < 256 ∧
    (positioned4.toNat / 16777216) % 256 + baseEven.toNat / 2 < 256 ∧
    (positioned4 + (baseEven >>> 1).zeroExtend 32 * 0x01010101#32).toNat =
      positioned4.toNat + (baseEven.toNat / 2) * 16843009 := by
  have hAnd0 : positioned4.toNat &&& 0x78787878 = 0 := by
    have := congrArg BitVec.toNat hMask
    simpa [BitVec.toNat_and] using this
  have hMaxN : baseEven.toNat ≤ 240 := by simpa [BitVec.le_def] using hMaxBase
  have hpLt : positioned4.toNat < 2 ^ 32 := positioned4.isLt
  have hb0 : (positioned4.toNat % 256) % 128 < 8 := by
    simpa using byte_mask_78_lt positioned4.toNat 0
      (nat_testBit_zero_of_and_zero _ _ 3 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 4 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 5 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 6 hAnd0 (by decide))
  have hb1 : ((positioned4.toNat / 256) % 256) % 128 < 8 := by
    simpa [show (2 : Nat) ^ 8 = 256 from rfl] using byte_mask_78_lt positioned4.toNat 8
      (nat_testBit_zero_of_and_zero _ _ 11 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 12 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 13 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 14 hAnd0 (by decide))
  have hb2 : ((positioned4.toNat / 65536) % 256) % 128 < 8 := by
    simpa [show (2 : Nat) ^ 16 = 65536 from rfl] using byte_mask_78_lt positioned4.toNat 16
      (nat_testBit_zero_of_and_zero _ _ 19 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 20 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 21 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 22 hAnd0 (by decide))
  have hb3 : ((positioned4.toNat / 16777216) % 256) % 128 < 8 := by
    simpa [show (2 : Nat) ^ 24 = 16777216 from rfl] using byte_mask_78_lt positioned4.toNat 24
      (nat_testBit_zero_of_and_zero _ _ 27 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 28 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 29 hAnd0 (by decide))
      (nat_testBit_zero_of_and_zero _ _ 30 hAnd0 (by decide))
  have hNoCarry : ∀ n d : Nat, n < 256 → n % 128 < 8 → d ≤ 120 → n + d < 256 := by
    intro n d _ _ _; omega
  have hB0 : positioned4.toNat % 256 + baseEven.toNat / 2 < 256 :=
    hNoCarry _ _ (Nat.mod_lt _ (by decide)) hb0 (by omega)
  have hB1 : (positioned4.toNat / 256) % 256 + baseEven.toNat / 2 < 256 :=
    hNoCarry _ _ (Nat.mod_lt _ (by decide)) hb1 (by omega)
  have hB2 : (positioned4.toNat / 65536) % 256 + baseEven.toNat / 2 < 256 :=
    hNoCarry _ _ (Nat.mod_lt _ (by decide)) hb2 (by omega)
  have hB3 : (positioned4.toNat / 16777216) % 256 + baseEven.toNat / 2 < 256 :=
    hNoCarry _ _ (Nat.mod_lt _ (by decide)) hb3 (by omega)
  refine ⟨hB0, hB1, hB2, hB3, ?_⟩
  have hpLt : positioned4.toNat < 2 ^ 32 := positioned4.isLt
  have hDecompSum : positioned4.toNat + (baseEven.toNat / 2) * 16843009 =
      (positioned4.toNat % 256 + baseEven.toNat / 2) +
      256 * ((positioned4.toNat / 256) % 256 + baseEven.toNat / 2) +
      65536 * ((positioned4.toNat / 65536) % 256 + baseEven.toNat / 2) +
      16777216 * ((positioned4.toNat / 16777216) % 256 + baseEven.toNat / 2) := by
    have hD : positioned4.toNat =
        positioned4.toNat % 256 +
        256 * ((positioned4.toNat / 256) % 256) +
        65536 * ((positioned4.toNat / 65536) % 256) +
        16777216 * ((positioned4.toNat / 16777216) % 256) := by omega
    omega
  have hSumLt : positioned4.toNat + (baseEven.toNat / 2) * 16843009 < 4294967296 := by omega
  rw [BitVec.toNat_add, BitVec.toNat_mul, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
    Nat.shiftRight_eq_div_pow]
  have h1 : (baseEven.toNat / 2 ^ 1) % 2 ^ 32 = baseEven.toNat / 2 := by omega
  have h2 : (baseEven.toNat / 2 * (0x01010101#32).toNat) % 2 ^ 32 =
      (baseEven.toNat / 2) * 16843009 := by
    have : (0x01010101#32).toNat = 16843009 := by decide
    rw [this]; omega
  rw [h1, h2]
  change (positioned4.toNat + (baseEven.toNat / 2) * 16843009) % 4294967296 =
    positioned4.toNat + (baseEven.toNat / 2) * 16843009
  exact Nat.mod_eq_of_lt hSumLt

theorem zipfusion_swar4_no_carry_exact (positioned4 : BitVec 32) (baseEven : BitVec 8)
    (hMask : positioned4 &&& 0x78787878#32 = 0#32)
    (hMaxBase : baseEven <= 240#8) :
    let out := zipfusionSwar4HighBytes positioned4 baseEven
    out.truncate 8 = positioned4.truncate 8 + (baseEven >>> 1) ∧
    (out >>> 8).truncate 8 = (positioned4 >>> 8).truncate 8 + (baseEven >>> 1) ∧
    (out >>> 16).truncate 8 = (positioned4 >>> 16).truncate 8 + (baseEven >>> 1) ∧
    (out >>> 24).truncate 8 = (positioned4 >>> 24).truncate 8 + (baseEven >>> 1) := by
  dsimp [zipfusionSwar4HighBytes]
  have hpLt : positioned4.toNat < 2 ^ 32 := positioned4.isLt
  have hDecompSum : positioned4.toNat + (baseEven.toNat / 2) * 16843009 =
      (positioned4.toNat % 256 + baseEven.toNat / 2) +
      256 * ((positioned4.toNat / 256) % 256 + baseEven.toNat / 2) +
      65536 * ((positioned4.toNat / 65536) % 256 + baseEven.toNat / 2) +
      16777216 * ((positioned4.toNat / 16777216) % 256 + baseEven.toNat / 2) := by
    have hD : positioned4.toNat =
        positioned4.toNat % 256 +
        256 * ((positioned4.toNat / 256) % 256) +
        65536 * ((positioned4.toNat / 65536) % 256) +
        16777216 * ((positioned4.toNat / 16777216) % 256) := by omega
    omega
  have ⟨hB0, hB1, hB2, hB3, hOut⟩ := zipfusion_swar4_no_carry_bounds positioned4 baseEven hMask hMaxBase
  have h2_1 : (2 : Nat) ^ 1 = 2 := rfl
  have h2_8 : (2 : Nat) ^ 8 = 256 := rfl
  have h2_16 : (2 : Nat) ^ 16 = 65536 := by decide
  have h2_24 : (2 : Nat) ^ 24 = 16777216 := by decide
  have hByteExtract : ∀ a0 a1 a2 a3 : Nat,
      a0 < 256 → a1 < 256 → a2 < 256 → a3 < 256 →
      let w := a0 + 256 * a1 + 65536 * a2 + 16777216 * a3
      w % 256 = a0 % 256 ∧ (w / 256) % 256 = a1 % 256 ∧
      (w / 65536) % 256 = a2 % 256 ∧ (w / 16777216) % 256 = a3 % 256 := by
    intro a0 a1 a2 a3 _ _ _ _; dsimp only; omega
  have ⟨hE0, hE1, hE2, hE3⟩ := hByteExtract _ _ _ _ hB0 hB1 hB2 hB3
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, BitVec.toNat_add, BitVec.toNat_ushiftRight,
      Nat.shiftRight_eq_div_pow, hOut, hDecompSum, h2_1, h2_8]; exact hE0
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, BitVec.toNat_add, BitVec.toNat_ushiftRight,
      Nat.shiftRight_eq_div_pow, hOut, hDecompSum, h2_1, h2_8]; exact hE1
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, BitVec.toNat_add, BitVec.toNat_ushiftRight,
      Nat.shiftRight_eq_div_pow, hOut, hDecompSum, h2_1, h2_8, h2_16]; exact hE2
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, BitVec.toNat_add, BitVec.toNat_ushiftRight,
      Nat.shiftRight_eq_div_pow, hOut, hDecompSum, h2_1, h2_8, h2_24]; exact hE3

-- ============================================================================
-- 5. `CVSA` (`arXiv:2611.10634`) Exact Coverage Partition & Error Identity
-- ============================================================================

theorem cvsa_coverage_error_identity
    (zSel zComp oDense oSel oComp : Int)
    (hPart : (zSel + zComp) * oDense = zSel * oSel + zComp * oComp) :
    (zSel + zComp) * (oDense - oSel) = zComp * (oComp - oSel) := by
  rw [Int.mul_sub, hPart, Int.add_mul, Int.mul_sub]
  omega

-- ============================================================================
-- 6. Branchless SWA Ring Modulo Hoisting & Tree-Verify In-Place Compaction
-- ============================================================================

def branchlessRingSlot (baseMod offset cap : Nat) : Nat :=
  if baseMod + offset < cap then baseMod + offset else baseMod + offset - cap

theorem swa_ring_branchless_hoist_exact (base offset cap : Nat)
    (hCap : cap > 0) (hOff : offset < cap) :
    branchlessRingSlot (base % cap) offset cap = (base + offset) % cap := by
  unfold branchlessRingSlot
  have hBaseLt : base % cap < cap := Nat.mod_lt base hCap
  have hModAdd : (base + offset) % cap = ((base % cap) + offset) % cap := by
    rw [Nat.add_mod, Nat.mod_eq_of_lt hOff]
  rw [hModAdd]
  split
  · next hLt =>
    exact (Nat.mod_eq_of_lt hLt).symm
  · next hGe =>
    have hBound : (base % cap) + offset - cap < cap := by omega
    have hEq : (base % cap) + offset = ((base % cap) + offset - cap) + cap := by omega
    rw [hEq, Nat.add_mod_right, Nat.mod_eq_of_lt hBound]
    omega

theorem tree_compaction_no_ancestor_clobber
    (base k j srcJ : Nat)
    (hFuture : k < j)
    (hMonotone : j <= srcJ) :
    base + k < base + srcJ := by
  omega

-- ============================================================================
-- 7. `v1.0.0` `Qwen3.8` `Z24` (`12-Bit` Scale + `12-Bit` Bias) `0-ULP` Proof
--    & `stride = 9` `float4` (`36`-Bank) SMEM Bank-Conflict Elimination Law
-- ============================================================================

def z24SignMant8 (x : BitVec 16) : BitVec 8 :=
  (((x >>> 8).truncate 8) &&& 0x80#8) ||| (x.truncate 8 &&& 0x7F#8)

def z24Code4 (x : BitVec 16) (baseM1 : BitVec 8) : BitVec 8 :=
  let e := bf16Exp x
  if e == 0#8 then 0#8 else (e - baseM1) &&& 0x0F#8

def z24DecodeF32Bits (sm8 code4 baseM1 : BitVec 8) : BitVec 32 :=
  let sm32 := sm8.zeroExtend 32
  let c32 := code4.zeroExtend 32
  let b32 := baseM1.zeroExtend 32
  let exp32 := if c32 == 0#32 then 0#32 else b32 + c32
  ((sm32 &&& 0x80#32) <<< 24) ||| (exp32 <<< 23) ||| ((sm32 &&& 0x7F#32) <<< 16)

/--
  Theorem 7a (`Z24` `0-ULP` Exact `BF16 -> FP32` Reconstruction Theorem):
  For EVERY `BF16` pattern `x` that is either signed zero (`+0.0` / `-0.0`, i.e., `exp = 0 ∧ mant = 0`)
  OR a normal `BF16` number with `exp(x) ∈ [baseExp, baseExp + 14]` (`1 <= baseExp <= 240`),
  `z24DecodeF32Bits` reproduces `(x.zeroExtend 32) <<< 16` across ALL 32 IEEE-754 bits!
-/
private theorem z24_bf16_assemble_f32 (x : BitVec 16) (exp32 : BitVec 32)
    (hE : exp32.toNat = (x.toNat / 128) % 256) :
    ((((z24SignMant8 x).zeroExtend 32 &&& 0x80#32) <<< 24) |||
      (exp32 <<< 23) |||
      (((z24SignMant8 x).zeroExtend 32 &&& 0x7F#32) <<< 16)) = (x.zeroExtend 32) <<< 16 := by
  have hxLt : x.toNat < 65536 := x.isLt
  have hSm : (z24SignMant8 x).toNat = (x.toNat / 32768) * 128 + x.toNat % 128 := by
    unfold z24SignMant8
    rw [BitVec.toNat_or, BitVec.toNat_and, BitVec.toNat_and, BitVec.toNat_setWidth,
      BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
    rw [show (0x80#8).toNat = 2 ^ 7 from rfl, nat_and_two_pow,
      show (0x7F#8).toNat = 2 ^ 7 - 1 from rfl, nat_and_two_pow_sub_one]
    have h1 : (((x.toNat / 2 ^ 8) % 2 ^ 8) / 2 ^ 7) % 2 * 2 ^ 7 = (x.toNat / 32768) * 2 ^ 7 := by omega
    have h2 : (x.toNat % 2 ^ 8) % 2 ^ 7 = x.toNat % 128 := by omega
    rw [h1, h2]
    exact nat_mul_pow_or_eq_add (x.toNat / 32768) (x.toNat % 128) 7 (by omega)
  have hSmSign : ((z24SignMant8 x).zeroExtend 32 &&& 0x80#32).toNat = (x.toNat / 32768) * 128 := by
    rw [BitVec.toNat_and, BitVec.toNat_setWidth, hSm,
      Nat.mod_eq_of_lt (by omega : (x.toNat / 32768) * 128 + x.toNat % 128 < 2 ^ 32)]
    rw [show (0x80#32).toNat = 2 ^ 7 from rfl, nat_and_two_pow]; omega
  have hSmMant : ((z24SignMant8 x).zeroExtend 32 &&& 0x7F#32).toNat = x.toNat % 128 := by
    rw [BitVec.toNat_and, BitVec.toNat_setWidth, hSm,
      Nat.mod_eq_of_lt (by omega : (x.toNat / 32768) * 128 + x.toNat % 128 < 2 ^ 32)]
    rw [show (0x7F#32).toNat = 2 ^ 7 - 1 from rfl, nat_and_two_pow_sub_one]; omega
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_or, BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft,
    BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth,
    hSmSign, hSmMant, hE, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq]
  have h2_31 : (2 : Nat) ^ 31 = 2147483648 := by decide
  have h2_32 : (2 : Nat) ^ 32 = 4294967296 := by decide
  have h2_24 : (2 : Nat) ^ 24 = 16777216 := by decide
  have h2_23 : (2 : Nat) ^ 23 = 8388608 := by decide
  have h2_16 : (2 : Nat) ^ 16 = 65536 := by decide
  rw [h2_32, h2_24, h2_23, h2_16]
  have hs1 : ((x.toNat / 32768) * 128 * 16777216) % 4294967296 = (x.toNat / 32768) * 2147483648 := by
    rw [Nat.mul_assoc]; exact Nat.mod_eq_of_lt (by omega)
  have hs2 : ((x.toNat / 128) % 256 * 8388608) % 4294967296 = ((x.toNat / 128) % 256) * 8388608 :=
    Nat.mod_eq_of_lt (by omega)
  have hs3 : (x.toNat % 128 * 65536) % 4294967296 = (x.toNat % 128) * 65536 :=
    Nat.mod_eq_of_lt (by omega)
  have hsR : (x.toNat % 4294967296 * 65536) % 4294967296 = x.toNat * 65536 := by
    rw [Nat.mod_eq_of_lt (by omega : x.toNat < 4294967296)]; exact Nat.mod_eq_of_lt (by omega)
  rw [hs1, hs2, hs3, hsR]
  have hOr1 : (x.toNat / 32768) * 2147483648 ||| ((x.toNat / 128) % 256) * 8388608 =
      ((x.toNat / 32768) * 256 + (x.toNat / 128) % 256) * 8388608 := by
    have h := nat_mul_pow_or_eq_add (x.toNat / 32768) (((x.toNat / 128) % 256) * 8388608) 31
      (by rw [h2_31]; omega)
    rw [h2_31] at h; rw [h, Nat.add_mul, Nat.mul_assoc]
  rw [hOr1]
  have hOr2 := nat_mul_pow_or_eq_add
    ((x.toNat / 32768) * 256 + (x.toNat / 128) % 256) ((x.toNat % 128) * 65536) 23
    (by rw [h2_23]; omega)
  rw [h2_23] at hOr2; rw [hOr2]
  have hDecomp : x.toNat = (x.toNat / 32768) * 32768 + ((x.toNat / 128) % 256) * 128 + x.toNat % 128 := by
    omega
  calc ((x.toNat / 32768) * 256 + (x.toNat / 128) % 256) * 8388608 + (x.toNat % 128) * 65536
      = ((x.toNat / 32768) * 32768 + ((x.toNat / 128) % 256) * 128 + x.toNat % 128) * 65536 := by
        rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc]
    _ = x.toNat * 65536 := by rw [← hDecomp]

theorem z24_bf16_to_f32_lossless_0ulp (x : BitVec 16) (baseExp : BitVec 8)
    (hMinBase : 1#8 <= baseExp)
    (hMaxBase : baseExp <= 240#8)
    (hValid : (bf16Exp x == 0#8 && (x &&& 0x007F#16) == 0#16) ||
              (baseExp <= bf16Exp x && bf16Exp x <= baseExp + 14#8)) :
    z24DecodeF32Bits (z24SignMant8 x) (z24Code4 x (baseExp - 1#8)) (baseExp - 1#8)
      = (x.zeroExtend 32) <<< 16 := by
  have hMinN : 1 ≤ baseExp.toNat := by simpa [BitVec.le_def] using hMinBase
  have hMaxN : baseExp.toNat ≤ 240 := by simpa [BitVec.le_def] using hMaxBase
  have hExpN : (bf16Exp x).toNat = (x.toNat / 128) % 256 := by
    simp [bf16Exp, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have hBaseM1 : (baseExp - 1#8).toNat = baseExp.toNat - 1 := by
    rw [BitVec.toNat_sub, show (1#8).toNat = 1 from rfl]; omega
  unfold z24DecodeF32Bits z24Code4
  dsimp only
  simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hValid
  rcases hValid with ⟨hE0, _hM0⟩ | ⟨hLo, hHi⟩
  · have hE0N : (x.toNat / 128) % 256 = 0 := by rw [← hExpN, hE0]; rfl
    simp only [hE0, beq_self_eq_true, ↓reduceIte]
    have hZero32 : (0#8).zeroExtend 32 = 0#32 := rfl
    rw [hZero32]
    simp only [beq_self_eq_true, ↓reduceIte]
    exact z24_bf16_assemble_f32 x 0#32 (by simpa using hE0N.symm)
  · have hLoN : baseExp.toNat ≤ (x.toNat / 128) % 256 := by
      rw [← hExpN]; exact BitVec.le_def.mp hLo
    have hHiN : (x.toNat / 128) % 256 ≤ baseExp.toNat + 14 := by
      have h := BitVec.le_def.mp hHi
      rw [hExpN, BitVec.toNat_add, show (14#8).toNat = 14 from rfl] at h
      omega
    have hENe0 : (bf16Exp x == 0#8) = false := by
      simp only [beq_eq_false_iff_ne]
      intro hEq
      have := congrArg BitVec.toNat hEq
      rw [hExpN, show (0#8).toNat = 0 from rfl] at this; omega
    simp only [hENe0, Bool.false_eq_true, ↓reduceIte]
    have hCodeN : ((bf16Exp x - (baseExp - 1#8)) &&& 0x0F#8).toNat =
        (x.toNat / 128) % 256 - (baseExp.toNat - 1) := by
      rw [BitVec.toNat_and, BitVec.toNat_sub, hExpN, hBaseM1,
        show (0x0F#8).toNat = 2 ^ 4 - 1 from rfl, nat_and_two_pow_sub_one]
      omega
    have hC32Ne0 : ((((bf16Exp x - (baseExp - 1#8)) &&& 0x0F#8).zeroExtend 32) == 0#32) = false := by
      simp only [beq_eq_false_iff_ne]
      intro hEq
      have := congrArg BitVec.toNat hEq
      rw [BitVec.toNat_setWidth, hCodeN, show (0#32).toNat = 0 from rfl] at this
      omega
    simp only [hC32Ne0, Bool.false_eq_true, ↓reduceIte]
    apply z24_bf16_assemble_f32
    rw [BitVec.toNat_add, BitVec.toNat_setWidth, BitVec.toNat_setWidth, hBaseM1, hCodeN]
    omega

/--
  Theorem 7b (`stride = 9` `float4` = `36`-Float SMEM Bank-Conflict Elimination):
  Previously (`stride = 8` `float4` = `32` banks), all 32 lanes hit `(lane * 32) % 32 == 0`
  (32-way bank conflict!). With `stride = 9` `float4` (`36` floats/group), within every 8-lane
  `LDS.128` wavefront `w ∈ 0..3` (`lane = 8*w + sub`, `sub ∈ 0..7`), all 8 lanes × 4 float words
  map to 32 pairwise-distinct SMEM banks (`0..31` mod 32)!
-/
def smem9WavefrontNoBankConflict (w k : Nat) : Bool :=
  let banks := (List.range 8).flatMap fun sub =>
    let lane := 8 * w + sub
    (List.range 4).map fun word => ((lane * 36 + k * 4 + word) % 32)
  banks.Nodup

theorem smem9_all_wavefronts_and_offsets_zero_bank_conflict :
    ((List.range 4).all fun w =>
      (List.range 9).all fun k => smem9WavefrontNoBankConflict w k) = true := by
  decide

-- ============================================================================
-- 8. `v1.0.0` Wave 3 `0-ULP` Grouped Active-Expert `(b << 8) | k` Bijection
--    & Race-Free Partial-Slot Disjointness (`B <= 64`, `K = 11`)
-- ============================================================================

def packExpertPair (b k : BitVec 32) : BitVec 32 :=
  (b <<< 8) ||| k

theorem grouped_expert_pair_roundtrip_0ulp (b k : BitVec 32)
    (hB : b < 64#32) (hK : k < 10#32) :
    (packExpertPair b k >>> 8) = b ∧ ((packExpertPair b k) &&& 0xFF#32) = k := by
  unfold packExpertPair
  have hBN : b.toNat < 64 := by simpa [BitVec.lt_def] using hB
  have hKN : k.toNat < 10 := by simpa [BitVec.lt_def] using hK
  have hPack : ((b <<< 8) ||| k).toNat = b.toNat * 256 + k.toNat := by
    rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq,
      Nat.mod_eq_of_lt (by omega : b.toNat * 2 ^ 8 < 2 ^ 32)]
    exact nat_mul_pow_or_eq_add b.toNat k.toNat 8 (by omega)
  constructor
  · apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hPack]
    omega
  · apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_and, hPack, show (0xFF#32).toNat = 2 ^ 8 - 1 from rfl, nat_and_two_pow_sub_one]
    omega

theorem grouped_expert_down_part_slot_injective (b1 k1 b2 k2 d1 d2 : Nat)
    (hK1 : k1 < 11) (hK2 : k2 < 11)
    (hD1 : d1 < 2560) (hD2 : d2 < 2560)
    (hEq : (b1 * 11 + k1) * 2560 + d1 = (b2 * 11 + k2) * 2560 + d2) :
    b1 = b2 ∧ k1 = k2 ∧ d1 = d2 := by
  omega

end LeanSonic.Proofs.Cycle2Frontier
