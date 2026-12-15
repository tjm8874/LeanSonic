#!/usr/bin/env bash
# Check the offline model without changing the production Lean package or codegen.
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 -B -m unittest discover -s tools/blackwell_evidence
cd spec
lake build LeanSonic.Core.Hypotheses
lake env bash -euo pipefail -c '
  cd ../tools/blackwell_evidence
  out="$(mktemp -d)"
  trap '\''rm -rf "$out"'\'' EXIT
  export LEAN_PATH="$out:$LEAN_PATH"
  for module in KernelHypotheses KernelFloors BlackwellTimings BlackwellFloors; do
    lean -o "$out/$module.olean" "$module.lean"
  done
  lean CheckPolicy.lean
  lean --run ReportFloors.lean | diff - ../../docs/benchmarks/blackwell_floors_20261215.csv
'
