import BlackwellTimings
import BlackwellFloors

open LeanSonic.Core.KernelHypotheses
open LeanSonic.Core.Hypotheses

-- Change only counters on an otherwise unchanged timing winner.
private def checkVeto (p : Profile) (symbol : String) (shape : List Nat)
    (mode : Protocol) (change : CounterHypothesis → CounterHypothesis) : Bool :=
  match estimate p symbol shape mode with
  | none => false
  | some t =>
    let changed := { p with timings := p.timings.map fun v =>
      if v.evidenceId == t.evidenceId then { v with counters := change v.counters } else v }
    preferred p t && !(preferred changed t)

#guard measuredProfiles.length == 4
#guard measuredProfiles.all fun p =>
  let q4 := checkVeto p "q38_q4_gemv_2560_r2" [1, 16480, 2560] .repeated
  let i8 := checkVeto p "q38_prefill_i8_gemm_64x128" [4096, 4096, 2560] .repeated
  q4 (fun c => { c with dramReadBytes := 128 * 1024 * 1024 }) &&
  q4 (fun c => { c with longScoreboardBps := 10000 }) &&
  i8 (fun c => { c with l2HitBps := none }) &&
  i8 (fun c => { c with l2HitBps := some 0 }) &&
  i8 (fun c => { c with status := .retractedByCounterexample "test" })

#guard measuredProfiles.any fun p =>
  p.skuId == "rtx_pro_4500_32gb_cc120" &&
  checkVeto p "q38_q4_gemv_2560_r2" [1, 4096, 2560] .afterWrite128MiB
    (fun c => { c with dramReadBytes := 0 })

-- Synthetic resource model only. No measured bandwidth is a ceiling here.
private def testCap : BandwidthUpperBound := ⟨"test", "test", "example", 10, .active⟩
#guard floorTicks testCap "example" 101 40 4 3 == some 11
#guard floorTicks testCap "example" 100 41 4 3 == some 11
#guard floorTicks testCap "example" 100 40 4 12 == some 12
#guard floorTicks testCap "example" 100 40 4 0 == some 10
#guard floorTicks testCap "other" 100 40 4 0 == none
#guard floorTicks testCap "example" 100 40 0 0 == none
#guard floorTicks { testCap with status := .unmeasured } "example" 100 40 4 0 == none

open LeanSonic.Core.KernelFloors

#guard measuredResources.length == 4
#guard measuredProfiles.all fun p => p.timings.all fun t =>
  match lookup measuredResources p t with
  | none => false
  | some a => match a.implementation with
    | none => false
    | some b => a.algorithm.lowerPs ≤ b.lowerPs && b.lowerPs ≤ a.bestPs &&
      b.attainmentBps ≤ 10000 && b.lowerPs + b.gapPs == a.medianPs

-- Synthetic rates in units per microsecond. Fractional ticks round upward.
private def fixture : Replay := ⟨"a", "b", 100, 80, 1, 1, 1, 1, 1, 0, .active⟩
#guard (evaluate fixture [⟨"x", 1, 19999⟩, ⟨"y", 1, 25000⟩]).any fun b =>
  b.lowerPs == 51 && b.gapPs == 49 && rulesOut b 2
#guard (evaluate fixture [⟨"x", 1, 20000⟩]).any fun b => !(rulesOut b 2)
#guard (evaluate fixture [⟨"x", 1, 0⟩]).isNone
#guard (evaluate fixture [⟨"x", 1, 11000⟩]).isNone -- under median, above fastest
#guard measuredProfiles.all fun p => p.timings.all fun t =>
  let withdrawn := measuredResources.map fun (c, rows) =>
    ({ c with status := .retractedByCounterexample "test" }, rows)
  (lookup withdrawn p t).isNone && (lookup (measuredResources ++ measuredResources) p t).isNone
