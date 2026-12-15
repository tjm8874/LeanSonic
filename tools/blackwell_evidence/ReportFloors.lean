import BlackwellTimings
import BlackwellFloors

open LeanSonic.Core.KernelHypotheses LeanSonic.Core.KernelFloors

private def fields (b : Bound) : List String :=
  [b.resource, toString b.lowerPs, toString b.attainmentBps, toString b.gapPs, toString (rulesOut b 2)]

def main : IO Unit := do
  IO.println ("sku,kernel,shape,protocol,median_ps,best_ps," ++
    "algorithm_resource,algorithm_ps,algorithm_bps,algorithm_gap_ps,algorithm_excludes_2x," ++
    "binary_resource,binary_ps,binary_bps,binary_gap_ps,binary_excludes_2x,timing_id,resource_id")
  for p in measuredProfiles do
    for t in p.timings do
      let some a := lookup measuredResources p t
        | throw (IO.userError s!"Missing or refuted work model for {t.evidenceId}")
      let some fixed := a.implementation
        | throw (IO.userError s!"Refuted implementation model for {t.evidenceId}")
      let mode := if t.protocol == .repeated then "repeated" else "after-write-128mib"
      let head := [p.skuId, t.symbol, String.intercalate "x" (t.shape.map toString), mode,
                   toString a.medianPs, toString a.bestPs]
      IO.println (String.intercalate "," (head ++ fields a.algorithm ++ fields fixed ++
        [t.evidenceId, a.evidenceId]))
