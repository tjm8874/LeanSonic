/-
  LeanSonic v3.0.0 — Epistemic Hardware Axioms (`Core/HardwareAxioms.lean`)
  =========================================================================
  SKU- and Driver-API-scoped hardware specifications backed by live Driver API
  Evidence (`evidence/rtx_pro_5000_cc120_v3.v1.json`), strictly separating:
  - Queried CC 12.0 profiles (`maxCtasPerSm = 24`, Driver API 13020) from unqueried SKUs
  - 4-layer byte accounting (`storageBytes`, `logicalReadBytes`, `requestedInstrBytes`,
    `observedDramBytes`) so unmeasured DRAM counters are never conflated with layout size.

  All definitions are constructive (`0 sorry`, `0 custom axiom`, `0 extern`).
-/

namespace LeanSonic.Core.HardwareAxioms

/-- SKU- and Driver-API-scoped hardware specification (v3.0.0 Epistemic Axiom). -/
structure GpuHardwareProfile where
  skuId : String
  evidenceId : String
  ccMajor : Nat
  ccMinor : Nat
  driverApiVersion : Nat
  smCount : Nat
  l2CacheBytes : Nat
  peakDramGBpsTenths : Nat
  combinedL1SmemKiB : Nat
  maxSmemPerSmBytes : Nat
  sysReservedSmemPerCtaBytes : Nat
  smemAllocUnitBytes : Nat
  regsPerSm : Nat
  maxWarpsPerSm : Nat
  warpSize : Nat
  regAllocGranularity : Nat
  maxThreadsPerCta : Nat
  maxCtasPerSm : Nat
  maxRegsPerThread : Nat
  maxOptInSmemPerCtaBytes : Nat
  deriving Repr, DecidableEq

/-- Live Driver API verified profile for NVIDIA RTX PRO 5000 72GB Blackwell
    (`cc 12.0`, Driver API `13020`, `ev_driver_attrs_pro5000_cc120_drv13020`):
    - `MAX_BLOCKS_PER_MULTIPROCESSOR = 24` (refuting legacy `32`)
    - `RESERVED_SHARED_MEMORY_PER_BLOCK = 1024 B`
    - `L2_CACHE_SIZE = 100,663,296 B` (`96 MiB`)
    - `14,001 MHz × 2 × 384 bit / 8 = 1,344.1 GB/s` nominal peak. -/
def rtxPro5000Cc120Drv13020 : GpuHardwareProfile :=
  { skuId := "rtx_pro_5000_72gb_cc120"
    evidenceId := "ev_driver_attrs_pro5000_cc120_drv13020"
    ccMajor := 12
    ccMinor := 0
    driverApiVersion := 13020
    smCount := 110
    l2CacheBytes := 100663296
    peakDramGBpsTenths := 13441
    combinedL1SmemKiB := 128
    maxSmemPerSmBytes := 100 * 1024
    sysReservedSmemPerCtaBytes := 1024
    smemAllocUnitBytes := 128
    regsPerSm := 65536
    maxWarpsPerSm := 48
    warpSize := 32
    regAllocGranularity := 8
    maxThreadsPerCta := 1024
    maxCtasPerSm := 24
    maxRegsPerThread := 255
    maxOptInSmemPerCtaBytes := 99 * 1024 }

/-- Live Driver API verified profile for NVIDIA RTX PRO 4500 32GB Blackwell
    (`cc 12.0`, Driver API `13020`, `ev_driver_attrs_pro4500_cc120_drv13020`). -/
def rtxPro4500Cc120Drv13020 : GpuHardwareProfile :=
  { rtxPro5000Cc120Drv13020 with
    skuId := "rtx_pro_4500_32gb_cc120"
    evidenceId := "ev_driver_attrs_pro4500_cc120_drv13020"
    smCount := 82
    l2CacheBytes := 67108864
    peakDramGBpsTenths := 8961 }

/-- Live Driver API verified profile for NVIDIA GeForce RTX 5070 Ti 16GB Blackwell
    (`cc 12.0`, Driver API `13020`, `ev_driver_attrs_rtx_5070_ti_16gb_cc120_drv13020_20261215T155110`,
    Issue `#1139`):
    - `MULTIPROCESSOR_COUNT = 70`, `MAX_BLOCKS_PER_MULTIPROCESSOR = 24`
    - `L2_CACHE_SIZE = 50,331,648 B` (`48 MiB`)
    - `14,001 MHz × 2 × 256 bit / 8 = 896.1 GB/s` nominal peak. -/
def rtx5070TiCc120Drv13020 : GpuHardwareProfile :=
  { rtxPro5000Cc120Drv13020 with
    skuId := "rtx_5070_ti_16gb_cc120"
    evidenceId := "ev_driver_attrs_rtx_5070_ti_16gb_cc120_drv13020_20261215T155110"
    smCount := 70
    l2CacheBytes := 50331648
    peakDramGBpsTenths := 8961 }

/-- Live Driver API verified profile for NVIDIA GeForce RTX 5060 Ti 16GB Blackwell
    (`cc 12.0`, Driver API `13020`, `ev_driver_attrs_rtx_5060_ti_16gb_cc120_drv13020_20261215T155115`,
    Issue `#1139`):
    - `MULTIPROCESSOR_COUNT = 36`, `MAX_BLOCKS_PER_MULTIPROCESSOR = 24`
    - `L2_CACHE_SIZE = 33,554,432 B` (`32 MiB`)
    - `14,001 MHz × 2 × 128 bit / 8 = 448.0 GB/s` nominal peak. -/
def rtx5060TiCc120Drv13020 : GpuHardwareProfile :=
  { rtxPro5000Cc120Drv13020 with
    skuId := "rtx_5060_ti_16gb_cc120"
    evidenceId := "ev_driver_attrs_rtx_5060_ti_16gb_cc120_drv13020_20261215T155115"
    smCount := 36
    l2CacheBytes := 33554432
    peakDramGBpsTenths := 4480 }

/-- Total `ceil(a / b)` with zero-denominator guard (`0` when `b == 0`). -/
def ceilDivTotal (a b : Nat) : Nat :=
  if b == 0 then 0 else (a + b - 1) / b

/-- Total discrete SMEM carveout step on `sm_120` in KiB (`129` sentinel = overflow > 100 KiB). -/
def sm120CarveoutKiBTotal (totalSmemBytes : Nat) : Nat :=
  if totalSmemBytes == 0 then 0
  else if totalSmemBytes ≤ 8 * 1024 then 8
  else if totalSmemBytes ≤ 16 * 1024 then 16
  else if totalSmemBytes ≤ 32 * 1024 then 32
  else if totalSmemBytes ≤ 64 * 1024 then 64
  else if totalSmemBytes ≤ 100 * 1024 then 100
  else 129

/-- 64-bit saturating unsigned limit (`2^64 - 1`). -/
def u64MaxNat : Nat := 18446744073709551615

def satAdd64 (a b : Nat) : Nat := Nat.min u64MaxNat (a + b)
def satMul64 (a b : Nat) : Nat := Nat.min u64MaxNat (a * b)

def roundUp64 (n g : Nat) : Nat :=
  if g == 0 then n else satMul64 (ceilDivTotal n g) g

/-- Profile-parameterized SM120 kernel resource feasibility check (64-bit saturating). -/
def checkKernelOnProfile
    (prof : GpuHardwareProfile)
    (threadsPerCta rawRegs userSmem alignPad ctasPerSm clusterCtas minL1KiB : Nat) : Bool :=
  let warpsPerCta := threadsPerCta / prof.warpSize
  let totalWarps := satMul64 warpsPerCta ctasPerSm
  let alignedRegs := roundUp64 rawRegs prof.regAllocGranularity
  let totalRegs := satMul64 (satMul64 threadsPerCta alignedRegs) ctasPerSm
  let userPlusPad := satAdd64 userSmem alignPad
  let perCtaSmem := satAdd64 userPlusPad prof.sysReservedSmemPerCtaBytes
  let totalSmem := satMul64 ctasPerSm perCtaSmem
  let carveout := sm120CarveoutKiBTotal totalSmem
  let l1Ok := decide (carveout ≤ prof.combinedL1SmemKiB) &&
              decide (minL1KiB ≤ prof.combinedL1SmemKiB - carveout)
  decide (0 < threadsPerCta) &&
  decide (threadsPerCta % prof.warpSize = 0) &&
  decide (threadsPerCta ≤ prof.maxThreadsPerCta) &&
  decide (0 < ctasPerSm) &&
  decide (ctasPerSm ≤ prof.maxCtasPerSm) &&
  decide (1 ≤ clusterCtas) &&
  decide (clusterCtas ≤ 2) &&
  decide (rawRegs ≤ prof.maxRegsPerThread) &&
  decide (userPlusPad ≤ prof.maxOptInSmemPerCtaBytes) &&
  decide (totalWarps ≤ prof.maxWarpsPerSm) &&
  decide (totalRegs ≤ prof.regsPerSm) &&
  l1Ok

/-- Four distinct byte-accounting layers (Ch. 1 of v3.0.0 proposal):
    never conflate array storage, irreducible logical reads, issued SASS requests,
    and Nsight Compute observed DRAM traffic. -/
structure ByteAccounting4Layer where
  storageBytes : Nat
  logicalReadWriteBytes : Nat
  requestedInstrBytes : Option Nat
  observedDramBytes : Option Nat
  deriving Repr, DecidableEq

/-- Exact Q4 GEMV (`cols = 2560`, 80 groups/row) static array storage breakdown:
    - `w_u128`: `80 × 16 B = 1,280 B/row`
    - `sc_u32`: `40 × 4 B = 160 B/row`
    - `bi_u32`: `40 × 4 B = 160 B/row`
    Total 3-array storage = `1,600 B/row`; plus `x4` (`10,240 B`) and `y` (`4 * rows B`). -/
def q4WeightsBytes2560 (rows : Nat) : Nat := rows * (80 * 16)
def q4ScalesBytes2560  (rows : Nat) : Nat := rows * (40 * 4)
def q4BiasesBytes2560  (rows : Nat) : Nat := rows * (40 * 4)

def q4Storage3Arrays2560 (rows : Nat) : Nat :=
  q4WeightsBytes2560 rows + q4ScalesBytes2560 rows + q4BiasesBytes2560 rows

def q4LogicalBytesWithXY2560 (rows : Nat) : Nat :=
  q4Storage3Arrays2560 rows + 2560 * 4 + rows * 4

/-- `q38_q4_gemv_2560_r2` (`16,480 × 2,560`) Nsight Compute 4-layer byte record
    (`ev_ncu_q4_gemv_2560_pro5000_20261214`, `--cache-control all`):
    - `storageBytes`: `26,368,000 B` (`w_u128 + sc_u32 + bi_u32`)
    - `logicalReadWriteBytes`: `26,444,160 B` (`3 arrays + x4 + y`)
    - `requestedInstrBytes` (L1TEX `l1tex__t_bytes.sum`): `37,442,560 B`
    - `observedDramBytes` (`dram__bytes.sum`, `0 B` write): `26,388,736 B`. -/
def q4Gemv2560R2Bytes16480 : ByteAccounting4Layer :=
  { storageBytes := q4Storage3Arrays2560 16480
    logicalReadWriteBytes := q4LogicalBytesWithXY2560 16480
    requestedInstrBytes := some 37442560
    observedDramBytes := some 26388736 }

/-- `q38_q4_gemv_2560` (`16,480 × 2,560`, legacy 2,060 CTAs) Nsight Compute 4-layer byte record:
    higher L1TEX (`47,989,760 B`, +28.2% vs `r2`) due to 2× CTA staging of `x4`, same DRAM (`26,385,920 B`). -/
def q4Gemv2560R1Bytes16480 : ByteAccounting4Layer :=
  { storageBytes := q4Storage3Arrays2560 16480
    logicalReadWriteBytes := q4LogicalBytesWithXY2560 16480
    requestedInstrBytes := some 47989760
    observedDramBytes := some 26385920 }

end LeanSonic.Core.HardwareAxioms
