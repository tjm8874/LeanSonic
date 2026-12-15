/-
  LeanSonic v3.0.0 — Layer 1 C-FFI Export Boundary (`Export/PlanFfi.lean`)
  ========================================================================
  Statically linked into `crates/leansonic-lean-ffi` (`--features lean-ffi`).
  - Zero `extern`, zero `unsafe`, zero `sorry`, zero custom `axiom`.
  - Fixed-width integer C ABI (`UInt64`, `UInt8`) only; never exposes Lean objects or GPU pointers.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Proofs.V3Foundation

namespace LeanSonic.Export.PlanFfi

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.V3Foundation

@[export leansonic_v3_memory_plan_fits]
def ffiMemoryPlanFits
    (freeVram freeRam vramNeed hostNeed vramRes ramRes : UInt64)
    (isUnified : UInt8) : UInt8 :=
  if memoryPlanFitsNatSpec
      freeVram.toNat freeRam.toNat vramNeed.toNat hostNeed.toNat
      vramRes.toNat ramRes.toNat (isUnified != 0)
  then 1 else 0

@[export leansonic_v3_sm120_carveout_kib]
def ffiSm120CarveoutKiB (totalSmemBytes : UInt64) : UInt64 :=
  UInt64.ofNat (sm120CarveoutKiBTotal totalSmemBytes.toNat)

@[export leansonic_v3_check_rtx_pro_5000_kernel]
def ffiCheckRtxPro5000Kernel
    (threadsPerCta rawRegs userSmem alignPad ctasPerSm clusterCtas minL1KiB : UInt64) : UInt8 :=
  if checkKernelOnProfile rtxPro5000Cc120Drv13020
      threadsPerCta.toNat rawRegs.toNat userSmem.toNat alignPad.toNat
      ctasPerSm.toNat clusterCtas.toNat minL1KiB.toNat
  then 1 else 0

@[export leansonic_v3_plan_q4_gemv_2560_packed]
def ffiPlanQ4Gemv2560Packed (rows : UInt64) (hasR2 : UInt8) : UInt64 :=
  UInt64.ofNat (packQ4Gemv2560Plan rows.toNat (hasR2 != 0))

end LeanSonic.Export.PlanFfi
