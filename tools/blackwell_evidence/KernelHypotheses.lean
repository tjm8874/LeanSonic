import LeanSonic.Core.Hypotheses

namespace LeanSonic.Core.KernelHypotheses

open LeanSonic.Core.Hypotheses

/-- The protocol is an explicit input assumption. Neither case asserts cache residency. -/
inductive Protocol where
  | repeated
  | afterWrite128MiB
  deriving Repr, DecidableEq, BEq

/-- A single application-replay sample predicts behavior only in its enclosing
    profile and timing case. Ratios are basis points. Rejected L2 rates stay absent. -/
structure CounterHypothesis where
  evidenceId : String
  dramReadBytes : Nat
  dramWriteBytes : Nat
  l2HitBps : Option Nat
  activeWarpsBps : Nat
  longScoreboardBps : Nat
  status : HypothesisStatus
  deriving Repr

/-- Prediction for one kernel and one exact shape inside a device profile. Times in ns.
    A single-arm measurement is useful for costing but cannot justify a substitution. -/
structure Timing where
  symbol : String
  shape : List Nat
  protocol : Protocol
  medianNs : Nat
  madNs : Nat
  wins : Nat
  counters : CounterHypothesis
  evidenceId : String
  status : HypothesisStatus
  deriving Repr

structure Profile where
  skuId : String
  deviceName : String
  driverApi : Nat
  smCount : Nat
  l2Bytes : Nat
  memoryGiB : Nat
  timings : List Timing
  deriving Repr

/-- Only compare interchangeable implementations. Precision and batch changes are excluded. -/
def counterpart (symbol : String) : Option String :=
  match symbol with
  | "q38_q4_gemv_2560" => some "q38_q4_gemv_2560_r2"
  | "q38_q4_gemv_2560_r2" => some "q38_q4_gemv_2560"
  | "q38_prefill_i8_gemm_128" => some "q38_prefill_i8_gemm_64x128"
  | "q38_prefill_i8_gemm_64x128" => some "q38_prefill_i8_gemm_128"
  | _ => none

/-- Conservative adoption policy for this eight-round suite. Require every round,
    at least 3% lower median time and non-overlapping median ± MAD intervals. -/
def winsPair (a b : Timing) : Bool :=
  a.status == .active && b.status == .active &&
  counterpart a.symbol == some b.symbol && a.shape == b.shape && a.protocol == b.protocol &&
  a.wins == 8 && b.wins == 0 && a.medianNs > 0 &&
  a.medianNs * 100 ≤ b.medianNs * 97 &&
  a.medianNs + a.madNs + b.madNs < b.medianNs

/-- Require a unique active measurement. Missing or ambiguous rows have no estimate. -/
def estimate (p : Profile) (symbol : String) (shape : List Nat) (mode : Protocol) : Option Timing :=
  match p.timings.filter (fun t => t.symbol == symbol && t.shape == shape && t.protocol == mode) with
  | [t] => if t.status == .active then some t else none
  | _ => none

/-- Repeated Q4 reuse must be visible against the same SKU, symbol and shape.
    Both DRAM reads and long scoreboard stalls must decrease. -/
def reuseSupported (p : Profile) (t : Timing) : Bool :=
  match estimate p t.symbol t.shape .afterWrite128MiB with
  | none => false
  | some cold =>
    cold.counters.status == .active &&
    t.counters.dramReadBytes < cold.counters.dramReadBytes &&
    t.counters.longScoreboardBps < cold.counters.longScoreboardBps

/-- Screening rule for the after-write probe. Compare reads to the size of
    its packed Q4 codes alone. This is not a lower bound on required DRAM traffic. -/
def pressureSupported (t : Timing) : Bool :=
  match t.shape with
  | [1, rows, 2560] => rows > 0 && t.counters.dramReadBytes ≥ rows * 1280
  | _ => false

/-- Independent support for a timing win. Never rank candidates by a counter
    alone. A rejected L2 rate matters only to the INT8 hypothesis. -/
def counterSupport (p : Profile) (a b : Timing) : Bool :=
  a.counters.status == .active && b.counters.status == .active &&
  match a.symbol with
  | "q38_q4_gemv_2560" | "q38_q4_gemv_2560_r2" =>
    match a.protocol with
    | .repeated => reuseSupported p a && reuseSupported p b
    | .afterWrite128MiB => pressureSupported a && pressureSupported b
  | "q38_prefill_i8_gemm_128" | "q38_prefill_i8_gemm_64x128" =>
    match a.counters.l2HitBps, b.counters.l2HitBps with
    | some x, some y => x ≤ 10000 && x > y
    | _, _ => false
  | _ => false

def adopt (p : Profile) (a b : Timing) : Bool :=
  winsPair a b && counterSupport p a b

/-- This decision is evaluated during Lean code generation, never in the GPU hot loop. -/
def preferred (p : Profile) (t : Timing) : Bool :=
  match counterpart t.symbol with
  | none => false
  | some other =>
    match estimate p t.symbol t.shape t.protocol, estimate p other t.shape t.protocol with
    | some a, some b => adopt p a b
    | _, _ => false

theorem winsPair_strictly_faster (a b : Timing) (h : winsPair a b = true) :
    a.medianNs < b.medianNs := by
  simp only [winsPair, Bool.and_eq_true, decide_eq_true_eq] at h
  have hlt := h.2
  omega

theorem retracted_cannot_win (a b : Timing) (id : String)
    (h : a.status = .retractedByCounterexample id) : winsPair a b = false := by
  simp [winsPair, h]

theorem adoption_requires_both (p : Profile) (a b : Timing) (h : adopt p a b = true) :
    a.medianNs < b.medianNs ∧ counterSupport p a b = true := by
  obtain ⟨win, support⟩ := Bool.and_eq_true_iff.mp h
  exact ⟨winsPair_strictly_faster a b win, support⟩

theorem retracted_counter_cannot_win (p : Profile) (a b : Timing) (id : String)
    (h : a.counters.status = .retractedByCounterexample id) : adopt p a b = false := by
  simp [adopt, counterSupport, h]

/-- A separate, conditional lower bound in whole ticks. All demands must be
    unavoidable and both ceilings must use the same tick. A recorded byte count
    or a measured throughput is insufficient to establish these premises. -/
def floorTicks (ub : BandwidthUpperBound) (sku : String)
    (bytes ops opsPerTick criticalTicks : Nat) : Option Nat :=
  if ub.status = .active ∧ ub.skuId = sku ∧ 0 < ub.ceilingBytesPerTick ∧ 0 < opsPerTick then
    some (max criticalTicks (max ((bytes + ub.ceilingBytesPerTick - 1) / ub.ceilingBytesPerTick)
      ((ops + opsPerTick - 1) / opsPerTick)))
  else none

private theorem ceil_le_ticks {work cap ticks : Nat} (pos : 0 < cap)
    (h : work ≤ cap * ticks) : (work + cap - 1) / cap ≤ ticks := by
  apply Nat.le_of_lt_succ
  apply (Nat.div_lt_iff_lt_mul pos).mpr
  rw [Nat.succ_mul, Nat.mul_comm ticks]
  omega

theorem floorTicks_sound {ub : BandwidthUpperBound} {sku : String}
    {bytes ops opsPerTick criticalTicks moved executed ticks bound : Nat}
    (h : floorTicks ub sku bytes ops opsPerTick criticalTicks = some bound)
    (memNeed : bytes ≤ moved) (memRate : moved ≤ ub.ceilingBytesPerTick * ticks)
    (opNeed : ops ≤ executed) (opRate : executed ≤ opsPerTick * ticks)
    (path : criticalTicks ≤ ticks) : bound ≤ ticks := by
  unfold floorTicks at h
  split at h
  · rename_i valid
    obtain ⟨_, _, memPos, opPos⟩ := valid
    injection h with eq
    rw [← eq]
    have mem := ceil_le_ticks memPos (Nat.le_trans memNeed memRate)
    have compute := ceil_le_ticks opPos (Nat.le_trans opNeed opRate)
    omega
  · contradiction

end LeanSonic.Core.KernelHypotheses
