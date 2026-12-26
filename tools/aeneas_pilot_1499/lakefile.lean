import Lake
open Lake DSL

-- Isolated Aeneas/Charon Rust->Lean refinement pilot workspace (#1499).
-- Does NOT modify root `Cargo.toml`, `spec/lean-toolchain`, or Gate 0 files.
-- Set `AENEAS_LEAN_DIR` to point to a local pinned checkout of
-- `AeneasVerif/aeneas@2e3d4488280bb8a95411db81019a7854a784861f/backends/lean`
-- for offline/reproducible builds (never fetches unpinned `main`).

def aeneasLeanPath : String :=
  match run_io (IO.getEnv "AENEAS_LEAN_DIR") with
  | some p => p
  | none => "../../../aeneas-pilot-tools/aeneas/backends/lean"

require aeneas from aeneasLeanPath
require leansonic from "../../spec"

package «leansonic-aeneas-pilot-1499» where
  leanOptions := #[⟨`weak.linter.dupNamespace, false⟩]

@[default_target]
lean_lib «LeanSonicAeneasPilot» where
  roots := #[`LeanSonicAeneasPilot]
