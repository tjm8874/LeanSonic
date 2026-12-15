import KernelHypotheses

namespace LeanSonic.Core.KernelFloors

open LeanSonic.Core.Hypotheses LeanSonic.Core.KernelHypotheses

/-- Rates are device-wide work per cycle in the named clock domain. They are
    hypotheses from NCU, not architectural axioms. -/
structure Limits where
  sku : String
  smMHz : Nat
  memMHz : Nat
  issue : Nat
  lsu : Nat
  int8 : Nat
  bf16 : Nat
  fp4 : Nat
  l1Sectors : Nat
  l2Sectors : Nat
  dramBytes : Nat
  status : HypothesisStatus

/-- Independent event times and componentwise minima of three matched replays,
    including the earlier fourth observation where available (DRAM reads). -/
structure Replay where
  timingId : String
  evidenceId : String
  medianPs : Nat
  bestPs : Nat
  inst : Nat
  lsu : Nat
  l1 : Nat
  l2 : Nat
  reads : Nat
  tensorOps : Nat
  status : HypothesisStatus

structure Demand where
  resource : String
  work : Nat
  perUs : Nat  -- device-wide work per microsecond (work/cycle × MHz)

/-- Time is counted in whole picoseconds. A positive rate is checked before use. -/
def timePs (d : Demand) : Nat :=
  (d.work * 1000000 + d.perUs - 1) / d.perUs

def strongest : List Demand → Demand
  | [] => ⟨"none", 0, 1⟩
  | d :: ds =>
    let rest := strongest ds
    if timePs d ≥ timePs rest then d else rest

/-- For any allowed execution, each rate must actually bound the service of
    its necessary work. Independent resources may overlap, hence max, not sum. -/
theorem strongest_sound (ds : List Demand) (elapsedPs : Nat)
    (h : ∀ d ∈ ds, 0 < d.perUs ∧ d.work * 1000000 ≤ d.perUs * elapsedPs) :
    timePs (strongest ds) ≤ elapsedPs := by
  induction ds with
  | nil => simp [strongest, timePs]
  | cons d ds ih =>
    obtain ⟨pos, cap⟩ := h d (by simp)
    have one : timePs d ≤ elapsedPs := by
      apply Nat.le_of_lt_succ
      apply (Nat.div_lt_iff_lt_mul pos).mpr
      rw [Nat.succ_mul, Nat.mul_comm elapsedPs]
      omega
    have tail := ih (fun x hx => h x (by simp [hx]))
    rw [strongest]
    split
    · exact one
    · exact tail

/-- Minimum distinct bytes crossing the global load/store interface under
    the probe's layout and materialized-output contract. Only after-write Q4
    additionally assumes a fully missed weight, scale and bias stream. -/
def layout (c : Limits) (t : Timing) : Option (List Demand) :=
  let global := fun bytes : Nat => Demand.mk "L1TEX" ((bytes + 31) / 32) (c.l1Sectors * c.smMHz)
  let gemm := fun (name : String) (rate m n k bytes : Nat) =>
    some [Demand.mk name (2*m*n*k) (rate*c.smMHz), global bytes]
  match t.symbol, t.shape with
  | "q38_q4_gemv_2560", [b,n,k] | "q38_q4_gemv_2560_r2", [b,n,k]
  | "q38_q4_gemv_2560_b2", [b,n,k] | "q38_q4_gemv_2560_b4", [b,n,k] =>
    let weights := n * (1280 + 160 + 160)
    let traffic := global (weights + 4*b*(2560+n))
    -- At most 32 lane products per warp instruction in these scalar FP32 dots.
    let dot := Demand.mk "Q4-dot" (b*n*80) (c.issue*c.smMHz)
    if k != 2560 then none else if t.protocol == .afterWrite128MiB then
      some [⟨"DRAM-read", weights, c.dramBytes*c.memMHz⟩, traffic, dot]
    else some [traffic, dot]
  | "q38_prefill_i8_gemm_128", [m,n,k] | "q38_prefill_i8_gemm_64x128", [m,n,k] =>
    gemm "INT8" c.int8 m n k ((m+n)*(k+4*(k/64)) + 4*m*n)
  | "q4_pf_bf16_gemm_tc_128x128", [m,n,k] =>
    gemm "BF16" c.bf16 m n k (2*(m+n)*k + 4*m*n)
  | "q4_pf_nvfp4_streamk_gemm", [m,n,k] =>
    gemm "FP4" c.fp4 m n k ((m+n)*(k/2+k/16+4) + 4*m*n)
  | "q4_mtp_rmsnorm", [m,k] => some [global (8*m*k + 2*k)]
  | "q4_mtp_fuse_hc", [m,s,k] => some [global ((2*s+1)*4*m*k)]
  | "q4_mtp_embed_f32", [m,k] => some [global (2*k + 4*m*k)] -- same token on every row
  | "ink2_quant_mxfp8_b", [m,k] => some [global (5*m*k + m*k/32)]
  | "ink2_quant_q8_16_2t_b", [m,k] => some [global (6*m*k + 8*(m*k/16))]
  | _, _ => none

structure Bound where
  resource : String
  lowerPs : Nat
  attainmentBps : Nat
  gapPs : Nat

/-- A faster sample refutes this model. Never clamp a contradiction to 100%. -/
def evaluate (r : Replay) (ds : List Demand) : Option Bound := do
  guard (ds.all fun d => d.perUs > 0)
  let d := strongest ds
  let lower := timePs d
  guard (0 < lower && lower ≤ r.bestPs && r.bestPs ≤ r.medianPs)
  return ⟨d.resource, lower, lower * 10000 / r.medianPs, r.medianPs - lower⟩

theorem accepted_gap (r : Replay) (ds : List Demand) (b : Bound)
    (h : evaluate r ds = some b) : b.lowerPs + b.gapPs = r.medianPs := by
  simp [evaluate, guard, Option.bind_eq_some_iff] at h
  grind

/-- A true result excludes the proposed integer speedup in this model.
    False leaves the question open. -/
def rulesOut (b : Bound) (factor : Nat) : Bool :=
  decide (factor * b.lowerPs > b.lowerPs + b.gapPs)

theorem rulesOut_sound (r : Replay) (ds : List Demand) (b : Bound)
    (factor elapsedPs : Nat) (ok : evaluate r ds = some b)
    (bound : b.lowerPs ≤ elapsedPs) (excluded : rulesOut b factor = true) :
    r.medianPs < factor * elapsedPs := by
  rw [← accepted_gap r ds b ok]
  exact Nat.lt_of_lt_of_le (of_decide_eq_true excluded) (Nat.mul_le_mul_left factor bound)

structure Assessment where
  evidenceId : String
  bestPs : Nat
  medianPs : Nat
  algorithm : Bound
  implementation : Option Bound

/-- Validate even the structural assumptions against the weakest observed
    resource count. The second model additionally conditions on this binary's
    work profile. It is not a limit on a rewrite or a different cache state. -/
def assess (c : Limits) (sku : String) (t : Timing) (r : Replay) : Option Assessment := do
  guard (c.sku == sku && r.timingId == t.evidenceId && c.status == .active &&
         r.status == .active && t.status == .active && t.counters.status == .active)
  let ds ← layout c t
  guard (ds.all fun d => match d.resource with
    | "L1TEX" => decide (d.work ≤ r.l1)
    | "Q4-dot" => decide (d.work ≤ r.inst)
    | "DRAM-read" => decide (d.work ≤ r.reads)
    | _ => d.work == r.tensorOps)
  let a ← evaluate r ds
  let extra : List Demand := [
    ⟨"warp", r.inst, c.issue*c.smMHz⟩,
    ⟨"LSU", r.lsu, c.lsu*c.smMHz⟩,
    ⟨"L1TEX", r.l1, c.l1Sectors*c.smMHz⟩,
    ⟨"L2", r.l2, c.l2Sectors*c.smMHz⟩,
    ⟨"DRAM-read", r.reads, c.dramBytes*c.memMHz⟩]
  return ⟨r.evidenceId, r.bestPs, r.medianPs, a, evaluate r (ds ++ extra)⟩

abbrev Dataset := List (Limits × List Replay)

def lookup (data : Dataset) (p : Profile) (t : Timing) : Option Assessment := do
  let [(c, rows)] := data.filter (fun row => row.1.sku == p.skuId) | none
  let [r] := rows.filter (fun row => row.timingId == t.evidenceId) | none
  assess c p.skuId t r

end LeanSonic.Core.KernelFloors
