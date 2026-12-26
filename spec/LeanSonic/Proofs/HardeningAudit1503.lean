/-
  Issue `#1503` (Audit / Hardening):
  1. Private Unix permissions for NVMe prefix cache & streaming disk evictor (`tessera#4481`):
     `NVME_CACHE_DIR_MODE_SSOT = 0o700 (448)`, `NVME_CACHE_FILE_MODE_SSOT = 0o600 (384)`,
     proving group/other bits (`0o077 = 63`) are strictly zero.
  2. Integrated-GPU (`sm_121`, `CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`) `PromptParkMode::Auto`
     routing (`basalt#4675`): never routes `.auto` to `.ramImage` on unified memory (avoids
     pointless same-pool D2H copy + scheduler stall), routing to `.streamDisk` if an NVMe
     evictor is attached or `.drop` otherwise, while preserving exact `0-ULP` parity on
     discrete GPUs (`isIntegrated = false`).

  Zero `sorry`, zero custom axioms, zero Gate 0 touches.
-/
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.HadamardKvStickySlot.DiskEvictAndPrefixReuse

namespace LeanSonic.Proofs.HardeningAudit1503

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs

-- ============================================================================
-- 1. SSOT Constants (`0o700`, `0o600`, `0o077`)
-- ============================================================================

/-- Unix private directory permission `0o700` (`rwx------`, decimal `448`). -/
def nvmeCacheDirModeSsot1503 : Nat := 448

/-- Unix private file permission `0o600` (`rw-------`, decimal `384`). -/
def nvmeCacheFileModeSsot1503 : Nat := 384

/-- Unix group+other permission mask `0o077` (decimal `63`). -/
def nvmeCacheGroupOtherMaskSsot1503 : Nat := 63

/-- **Theorem 1 (`nvme_cache_private_modes_strip_group_other_1503`)**:
    Both `0o700` and `0o600` leave zero group/other permission bits (`&&& 0o077 = 0`). -/
theorem nvme_cache_private_modes_strip_group_other_1503 :
    (nvmeCacheDirModeSsot1503 &&& nvmeCacheGroupOtherMaskSsot1503 = 0) ∧
    (nvmeCacheFileModeSsot1503 &&& nvmeCacheGroupOtherMaskSsot1503 = 0) := by
  decide

-- ============================================================================
-- 2. Integrated-GPU Prompt-Park Routing (`basalt#4675`)
-- ============================================================================

/-- Mode/Fit/Route canonical u64 encodings for `LowRustIR`:
    - `mode`: `0 = Auto`, `1 = Stream`, `2 = Image`
    - `fit`:  `0 = FitsNow`, `1 = FitsAfterEviction`, `2 = ExceedsTotalBudget`
    - `route`: `0 = RamImage`, `1 = StreamDisk`, `2 = Drop` -/
def promptParkModeCode1503 : PromptParkMode → Nat
  | .auto => 0
  | .stream => 1
  | .image => 2

def promptParkFitCode1503 : PromptParkFit → Nat
  | .fitsNow => 0
  | .fitsAfterEviction => 1
  | .exceedsTotalBudget => 2

def promptParkRouteCode1503 : PromptParkRoute → Nat
  | .ramImage => 0
  | .streamDisk => 1
  | .drop => 2

/-- Device-aware `PromptParkRoute` decision (`#1503`):
    - On unified/integrated GPUs (`isIntegrated = true`), `.auto` NEVER routes to `.ramImage`
      (same physical memory pool — D2H copy frees no memory and stalls the scheduler); it
      routes directly to `.streamDisk` when `hasDisk = true` and `.drop` otherwise.
    - Explicit `.image` and `.stream` policies remain respected, and discrete GPUs
      (`isIntegrated = false`) match legacy `decidePromptParkRoute` identically. -/
def decidePromptParkRoute1503
    (mode : PromptParkMode) (fit : PromptParkFit) (hasDisk isIntegrated : Bool) :
    PromptParkRoute :=
  match mode with
  | .auto =>
    if isIntegrated then
      if hasDisk then .streamDisk else .drop
    else
      decidePromptParkRoute .auto fit hasDisk
  | other => decidePromptParkRoute other fit hasDisk

/-- **Theorem 2 (`integrated_gpu_auto_park_never_ram_image_1503`)**:
    On integrated/unified GPUs (`isIntegrated = true`), `PromptParkMode::Auto` NEVER selects
    `RamImage`, routes directly to `StreamDisk` when `hasDisk = true`, and `Drop` otherwise. -/
theorem integrated_gpu_auto_park_never_ram_image_1503
    (fit : PromptParkFit) (hasDisk : Bool) :
    decidePromptParkRoute1503 .auto fit hasDisk true ≠ .ramImage ∧
    decidePromptParkRoute1503 .auto fit true true = .streamDisk ∧
    decidePromptParkRoute1503 .auto fit false true = .drop := by
  cases fit <;> cases hasDisk <;> decide

/-- **Theorem 3 (`discrete_gpu_route_exact_parity_1503`)**:
    On discrete GPUs (`isIntegrated = false`), `decidePromptParkRoute1503` is bit-identical
    to legacy `decidePromptParkRoute` across all `(mode, fit, hasDisk)` inputs. -/
theorem discrete_gpu_route_exact_parity_1503
    (mode : PromptParkMode) (fit : PromptParkFit) (hasDisk : Bool) :
    decidePromptParkRoute1503 mode fit hasDisk false = decidePromptParkRoute mode fit hasDisk := by
  cases mode <;> cases fit <;> cases hasDisk <;> rfl

-- ============================================================================
-- 3. LowRustIR Verified Codegen (`decide_prompt_park_route_1503_ir`)
-- ============================================================================

/-- Pure numeric code function matching `decidePromptParkRoute1503`. -/
def decidePromptParkRouteCode1503 (modeCode fitCode : Nat) (hasDisk isIntegrated : Bool) : Nat :=
  if modeCode = 2 then
    if fitCode = 2 then 2 else 0
  else if modeCode = 1 then
    if hasDisk then 1 else if fitCode = 2 then 2 else 0
  else
    if isIntegrated then
      if hasDisk then 1 else 2
    else if fitCode = 2 then
      if hasDisk then 1 else 2
    else
      0

def irDecidePromptParkRoute1503Expr : U64Expr :=
  .ite (.eq (.var "mode_code") (.lit 2))
    (.ite (.eq (.var "fit_code") (.lit 2)) (.lit 2) (.lit 0))
    (.ite (.eq (.var "mode_code") (.lit 1))
      (.ite (.var "has_disk") (.lit 1)
        (.ite (.eq (.var "fit_code") (.lit 2)) (.lit 2) (.lit 0)))
      (.ite (.var "is_integrated")
        (.ite (.var "has_disk") (.lit 1) (.lit 2))
        (.ite (.eq (.var "fit_code") (.lit 2))
          (.ite (.var "has_disk") (.lit 1) (.lit 2))
          (.lit 0))))

theorem irDecidePromptParkRoute1503_sound
    (mode : PromptParkMode) (fit : PromptParkFit) (hasDisk isIntegrated : Bool) :
    evalU64
      { u64Val := fun k =>
          if k == "mode_code" then promptParkModeCode1503 mode
          else if k == "fit_code" then promptParkFitCode1503 fit
          else 0
        boolVal := fun k =>
          if k == "has_disk" then hasDisk
          else if k == "is_integrated" then isIntegrated
          else false }
      irDecidePromptParkRoute1503Expr =
    promptParkRouteCode1503 (decidePromptParkRoute1503 mode fit hasDisk isIntegrated) := by
  cases mode <;> cases fit <;> cases hasDisk <;> cases isIntegrated <;> decide

def hardeningAudit1503Fns : List FnDecl :=
  [ { name := "decide_prompt_park_route_1503_ir"
      doc := "Issue `#1503`: Device-aware prompt-park routing (integrated GPU `.auto` bypasses `.ramImage` to `.streamDisk`/`.drop`; discrete GPU preserves exact parity). Returns `0=RamImage`, `1=StreamDisk`, `2=Drop`."
      params :=
        [ ("mode_code", .u64)
        , ("fit_code", .u64)
        , ("has_disk", .bool)
        , ("is_integrated", .bool) ]
      body := .retU64 irDecidePromptParkRoute1503Expr } ]

end LeanSonic.Proofs.HardeningAudit1503
