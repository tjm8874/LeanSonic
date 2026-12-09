import Lean
import LeanSonic.AllProofs

-- ============================================================================
-- Compile-Time Kernel Catalog Theorem Existence & Kind Verification (#538)
-- ============================================================================
-- Resolves every `(file, declName)` entry in `LeanSonic.kernelFamilyCatalog`
-- against the live Lean 4 kernel environment during `lake build`. Fails the
-- build if any referenced theorem does not exist, is not a `ConstantInfo.thmInfo`,
-- or is not defined in the module corresponding to `ref.file`.

open Lean in
run_meta do
  let env ← getEnv
  let parseDottedName (s : String) : Name :=
    (s.splitOn ".").foldl (fun acc part => Name.str acc part) Name.anonymous
  let fileToModule (f : String) : Except String Name := do
    if !f.startsWith "spec/" || !f.endsWith ".lean" then
      throw s!"invalid Lean proof file path '{f}' (expected 'spec/...lean')"
    let body := ((f.drop 5).dropEnd 5).toString
    pure ((body.splitOn "/").foldl (fun acc part => Name.str acc part) Name.anonymous)
  for k in LeanSonic.kernelFamilyCatalog do
    if k.leanTheorems.isEmpty then
      throwError "kernelFamilyCatalog entry '{k.prefixPattern}' has empty leanTheorems"
    for ref in k.leanTheorems do
      let expectedMod ← match fileToModule ref.file with
        | .ok m => pure m
        | .error msg => throwError "kernelFamilyCatalog entry '{k.prefixPattern}': {msg}"
      let declName := parseDottedName ref.declName
      match env.find? declName with
      | none =>
        throwError "kernelFamilyCatalog entry '{k.prefixPattern}': theorem '{ref.declName}' does not exist in Lean environment"
      | some (ConstantInfo.thmInfo _) =>
        match env.getModuleIdxFor? declName with
        | some modIdx =>
          let actualMod := env.header.moduleNames[modIdx.toNat]!
          if actualMod != expectedMod then
            throwError "kernelFamilyCatalog entry '{k.prefixPattern}': theorem '{ref.declName}' is defined in module '{actualMod}', expected '{expectedMod}' ({ref.file})"
        | none =>
          throwError "kernelFamilyCatalog entry '{k.prefixPattern}': theorem '{ref.declName}' has no owning module"
      | some _ =>
        throwError "kernelFamilyCatalog entry '{k.prefixPattern}': '{ref.declName}' exists but is NOT a theorem (ConstantInfo.thmInfo)"
