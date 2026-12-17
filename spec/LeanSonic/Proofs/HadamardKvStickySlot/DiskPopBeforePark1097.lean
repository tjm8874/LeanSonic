/-
  LeanSonic — NVMe Tight-Budget Pop-Before-Park Swap Order & Capacity Conservation (`#1097`)
  ==========================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. Trigger predicate `shouldDiskPopBeforePark1097Spec`: fires strictly iff there is no RAM hit,
       eviction routes to `StreamDisk`, exactly 1 committed pure-prefill snapshot `X` is on NVMe,
       no other queued writes or open reads are active, and `max(x, y) ≤ D < x + y` (writing `Y`
       would evict `X` under LRU while each fits individually in `D`).
    2. Overflow-free Host RAM pre-read headroom guard `hostRamAdmitsDiskPreRead1097Spec`
       (`xBytes + headroomBytes ≤ availHostBytes`).
    3. Exact `#830`/`#1022` capacity conservation (`total + queued + open_read ≤ diskBudget`)
       across ownership transfer (`committed → open_read`, zero double-counting), verified read +
       close, checked unlink, `Y` stream-park, and `X` GPU restore — plus GPU overwrite ordering
       (`Y` is NEVER overwritten on GPU until `Y` stream-park completes).
    4. Fail-closed unlink-error rollback: if unlinking `X` fails, `open_read` returns to `0`
       (zero reservation leak), `total_disk_bytes` retains `xBytes` (never treated as free), and
       `canAdmit(yBytes) = false` strictly blocks `Y`'s write.
    5. Universal `LowRustIR` equivalence theorems for both emitted Rust SSOT guards.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.DiskPopBeforePark1097

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. SSOT Constants & Pure Specifications (`Nat`)
-- ============================================================================

/-- Minimum extra host RAM headroom (`64 MiB`) kept above `xBytes` when pre-reading `X` from NVMe
    so `Y`'s `<= 32 MiB` staging buffer and OS working set never risk host OOM (`#1097`). -/
def diskPopPreReadHostHeadroomBytes1097 : Nat := 67108864

/-- Issue `#1097`: Overflow-free trigger deciding whether to pre-read `X` from NVMe BEFORE
    stream-parking `Y` so tight-budget alternating conversations (`max(x, y) ≤ D < x + y`)
    never evict the exact history `X` about to be restored. -/
def shouldDiskPopBeforePark1097Spec
    (xBytes yBytes diskBudget diskEntriesLen queuedWriteBytes openReadBytes : Nat)
    (ramHit routeIsStreamDisk xPurePrefill : Bool) : Bool :=
  !ramHit &&
  routeIsStreamDisk &&
  xPurePrefill &&
  decide (diskEntriesLen = 1) &&
  decide (queuedWriteBytes = 0) &&
  decide (openReadBytes = 0) &&
  decide (0 < xBytes) &&
  decide (0 < yBytes) &&
  decide (xBytes ≤ diskBudget) &&
  decide (yBytes ≤ diskBudget) &&
  decide (diskBudget - xBytes < yBytes)

/-- Issue `#1097`: Overflow-free Host RAM headroom check (`xBytes + headroomBytes ≤ availHostBytes`). -/
def hostRamAdmitsDiskPreRead1097Spec
    (availHostBytes xBytes headroomBytes : Nat) : Bool :=
  decide (xBytes ≤ availHostBytes) &&
  decide (headroomBytes ≤ availHostBytes - xBytes)

-- ============================================================================
-- 2. Accounting & GPU Overwrite-Order State Machine (`#1097`)
-- ============================================================================

inductive GpuSlotOwner1097 where
  | holdsY
  | holdsX
  deriving Repr, DecidableEq

structure DiskSwapState1097 where
  totalDiskBytes : Nat
  queuedWriteBytes : Nat
  openReadBytes : Nat
  diskBudget : Nat
  gpuOwner : GpuSlotOwner1097
  xInHost : Bool
  yOnDisk : Bool
  deriving Repr, DecidableEq

def swapAccountedBytes1097 (s : DiskSwapState1097) : Nat :=
  s.totalDiskBytes + s.queuedWriteBytes + s.openReadBytes

def swapCanAdmitWrite1097 (s : DiskSwapState1097) (w : Nat) : Bool :=
  decide (swapAccountedBytes1097 s + w ≤ s.diskBudget)

/-- Step A: Atomic ownership transfer `committed → open_read` (counted once, never doubled). -/
def stepTransferCommittedToOpen1097 (s : DiskSwapState1097) (xBytes : Nat) : DiskSwapState1097 :=
  { s with
    totalDiskBytes := s.totalDiskBytes - xBytes
    openReadBytes := s.openReadBytes + xBytes }

/-- Step B: Verified split-read of `X` into host buffers + file close (GPU still holds `Y`). -/
def stepVerifyReadX1097 (s : DiskSwapState1097) : DiskSwapState1097 :=
  { s with xInHost := true }

/-- Step C (success): Checked unlink of `X` succeeded → release `open_read` reservation. -/
def stepUnlinkXOk1097 (s : DiskSwapState1097) (xBytes : Nat) : DiskSwapState1097 :=
  { s with openReadBytes := s.openReadBytes - xBytes }

/-- Step C (failure): Checked unlink of `X` failed → return `xBytes` to `totalDiskBytes`
    so `openReadBytes = 0` (no leak) AND disk space is NOT treated as free (blocks `Y` write). -/
def stepUnlinkXErr1097 (s : DiskSwapState1097) (xBytes : Nat) : DiskSwapState1097 :=
  { s with
    openReadBytes := s.openReadBytes - xBytes
    totalDiskBytes := s.totalDiskBytes + xBytes }

/-- Step D: Stream-park `Y` from GPU to NVMe while `gpuOwner = holdsY` (during write: `queued=y`). -/
def stepBeginWriteY1097 (s : DiskSwapState1097) (yBytes : Nat) : DiskSwapState1097 :=
  { s with queuedWriteBytes := s.queuedWriteBytes + yBytes }

def stepCommitWriteY1097 (s : DiskSwapState1097) (yBytes : Nat) : DiskSwapState1097 :=
  { s with
    queuedWriteBytes := s.queuedWriteBytes - yBytes
    totalDiskBytes := s.totalDiskBytes + yBytes
    yOnDisk := true }

/-- Step E: Restore `X` onto GPU strictly AFTER `Y` has been parked to NVMe (`yOnDisk = true`). -/
def stepRestoreXToGpu1097 (s : DiskSwapState1097) : DiskSwapState1097 :=
  if s.xInHost && s.yOnDisk then { s with gpuOwner := .holdsX } else s

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Issue `#1097`: Exact equivalence between `shouldDiskPopBeforePark1097Spec` and the
    tight-budget eviction condition `max(x, y) ≤ D < x + y`, plus boundary checks
    (exact fit `D = x + y` stays on legacy path; `1 B` short `D = x + y - 1` triggers;
    oversized `y > D` stays on legacy path). -/
theorem disk_pop_before_park_trigger_equiv_1097
    (xBytes yBytes diskBudget diskEntriesLen queuedWriteBytes openReadBytes : Nat)
    (ramHit routeIsStreamDisk xPurePrefill : Bool) :
    (shouldDiskPopBeforePark1097Spec
        xBytes yBytes diskBudget diskEntriesLen queuedWriteBytes openReadBytes
        ramHit routeIsStreamDisk xPurePrefill = true ↔
      (ramHit = false ∧ routeIsStreamDisk = true ∧ xPurePrefill = true ∧
        diskEntriesLen = 1 ∧ queuedWriteBytes = 0 ∧ openReadBytes = 0 ∧
        0 < xBytes ∧ 0 < yBytes ∧
        Nat.max xBytes yBytes ≤ diskBudget ∧ diskBudget < xBytes + yBytes)) ∧
    shouldDiskPopBeforePark1097Spec 100 100 200 1 0 0 false true true = false ∧
    shouldDiskPopBeforePark1097Spec 100 100 199 1 0 0 false true true = true ∧
    shouldDiskPopBeforePark1097Spec 100 201 200 1 0 0 false true true = false ∧
    shouldDiskPopBeforePark1097Spec 100 100 199 1 0 0 false true false = false := by
  refine ⟨?_, by decide, by decide, by decide, by decide⟩
  unfold shouldDiskPopBeforePark1097Spec
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩
    exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, Nat.max_le.mpr ⟨h9, h10⟩, by omega⟩
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, h8, hMax, hLt⟩
    have hX : xBytes ≤ diskBudget := Nat.le_trans (Nat.le_max_left _ _) hMax
    have hY : yBytes ≤ diskBudget := Nat.le_trans (Nat.le_max_right _ _) hMax
    exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, hX⟩, hY⟩, by omega⟩

/-- Issue `#1097`: Capacity Conservation & GPU Overwrite-Order Safety —
    for any tight-budget swap (`max(x, y) ≤ D < x + y`), EVERY intermediate state satisfies
    `accounted ≤ D` (never double-counting `X` as `2x`), `gpuOwner = holdsY` strictly holds
    throughout `X` read, unlink, and `Y` stream-park, and final state has `total = y`,
    `queued = 0`, `openRead = 0`, `yOnDisk = true`, `gpuOwner = holdsX`. -/
theorem disk_pop_before_park_conservation_and_gpu_order_1097
    (xBytes yBytes diskBudget : Nat)
    (hX : xBytes ≤ diskBudget) (hY : yBytes ≤ diskBudget) :
    let s0 : DiskSwapState1097 := ⟨xBytes, 0, 0, diskBudget, .holdsY, false, false⟩
    let s1 := stepTransferCommittedToOpen1097 s0 xBytes
    let s2 := stepVerifyReadX1097 s1
    let s3 := stepUnlinkXOk1097 s2 xBytes
    let s4 := stepBeginWriteY1097 s3 yBytes
    let s5 := stepCommitWriteY1097 s4 yBytes
    let s6 := stepRestoreXToGpu1097 s5
    swapAccountedBytes1097 s1 = xBytes ∧ swapAccountedBytes1097 s1 ≤ diskBudget ∧
    s1.gpuOwner = .holdsY ∧ s2.gpuOwner = .holdsY ∧ s3.gpuOwner = .holdsY ∧
    swapAccountedBytes1097 s3 = 0 ∧ swapCanAdmitWrite1097 s3 yBytes = true ∧
    swapAccountedBytes1097 s4 = yBytes ∧ swapAccountedBytes1097 s4 ≤ diskBudget ∧
    s4.gpuOwner = .holdsY ∧ s5.gpuOwner = .holdsY ∧
    s6.totalDiskBytes = yBytes ∧ s6.queuedWriteBytes = 0 ∧ s6.openReadBytes = 0 ∧
    s6.yOnDisk = true ∧ s6.gpuOwner = .holdsX := by
  simp [swapAccountedBytes1097, swapCanAdmitWrite1097, stepTransferCommittedToOpen1097,
    stepVerifyReadX1097, stepUnlinkXOk1097, stepBeginWriteY1097, stepCommitWriteY1097,
    stepRestoreXToGpu1097, hX, hY]

/-- Issue `#1097`: Unlink-failure fail-closed rollback — if unlinking `X` fails after reading,
    `openReadBytes` returns to `0` (zero reservation leak), `totalDiskBytes` retains `xBytes`
    (capacity NOT freed), and `swapCanAdmitWrite1097 sErr yBytes = false` blocks `Y`'s write. -/
theorem disk_pop_before_park_unlink_failure_stops_write_no_leak_1097
    (xBytes yBytes diskBudget : Nat)
    (hX : xBytes ≤ diskBudget) (hTight : diskBudget < xBytes + yBytes) :
    let s0 : DiskSwapState1097 := ⟨xBytes, 0, 0, diskBudget, .holdsY, false, false⟩
    let s1 := stepTransferCommittedToOpen1097 s0 xBytes
    let s2 := stepVerifyReadX1097 s1
    let sErr := stepUnlinkXErr1097 s2 xBytes
    sErr.openReadBytes = 0 ∧
    sErr.queuedWriteBytes = 0 ∧
    sErr.totalDiskBytes = xBytes ∧
    swapAccountedBytes1097 sErr = xBytes ∧
    swapAccountedBytes1097 sErr ≤ diskBudget ∧
    swapCanAdmitWrite1097 sErr yBytes = false := by
  simp [swapAccountedBytes1097, swapCanAdmitWrite1097, stepTransferCommittedToOpen1097,
    stepVerifyReadX1097, stepUnlinkXErr1097, hX]
  omega

/-- Issue `#1097`: Overflow-free Host RAM pre-read headroom guard equivalence. -/
theorem host_ram_admits_disk_preread_overflow_free_1097
    (availHostBytes xBytes headroomBytes : Nat) :
    (hostRamAdmitsDiskPreRead1097Spec availHostBytes xBytes headroomBytes = true ↔
      xBytes + headroomBytes ≤ availHostBytes) ∧
    hostRamAdmitsDiskPreRead1097Spec u64MaxNat u64MaxNat 1 = false := by
  refine ⟨?_, by decide⟩
  unfold hostRamAdmitsDiskPreRead1097Spec
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor <;> intro h <;> omega

-- ============================================================================
-- 4. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irShouldDiskPopBeforePark1097Expr : BoolExpr :=
  .and (.not (.var "ram_hit"))
    (.and (.var "route_is_stream_disk")
      (.and (.var "x_pure_prefill")
        (.and (.eq (.var "disk_entries_len") (.lit 1))
          (.and (.eq (.var "queued_write_bytes") (.lit 0))
            (.and (.eq (.var "open_read_bytes") (.lit 0))
              (.and (.lt (.lit 0) (.var "x_bytes"))
                (.and (.lt (.lit 0) (.var "y_bytes"))
                  (.and (.le (.var "x_bytes") (.var "disk_budget"))
                    (.and (.le (.var "y_bytes") (.var "disk_budget"))
                      (.lt (.satSub (.var "disk_budget") (.var "x_bytes")) (.var "y_bytes")))))))))))

def irHostRamAdmitsDiskPreRead1097Expr : BoolExpr :=
  .and (.le (.var "x_bytes") (.var "avail_host_bytes"))
    (.le (.var "headroom_bytes") (.satSub (.var "avail_host_bytes") (.var "x_bytes")))

def diskPopBeforePark1097Fns : List FnDecl :=
  [ { name := "should_disk_pop_before_park_1097_ir"
      doc := "SSOT #1097 tight-budget NVMe pop-before-park trigger (single pure-prefill X, idle I/O, max(x,y)<=D<x+y)."
      params :=
        [ ("x_bytes", .u64), ("y_bytes", .u64), ("disk_budget", .u64)
        , ("disk_entries_len", .u64), ("queued_write_bytes", .u64), ("open_read_bytes", .u64)
        , ("ram_hit", .bool), ("route_is_stream_disk", .bool), ("x_pure_prefill", .bool) ]
      body := .retBool irShouldDiskPopBeforePark1097Expr }
  , { name := "host_ram_admits_disk_preread_1097_ir"
      doc := "SSOT #1097 overflow-free host RAM headroom guard (x_bytes + headroom_bytes <= avail_host_bytes)."
      params := [ ("avail_host_bytes", .u64), ("x_bytes", .u64), ("headroom_bytes", .u64) ]
      body := .retBool irHostRamAdmitsDiskPreRead1097Expr } ]

-- ============================================================================
-- 5. Universal LowRustIR Equivalence Theorem
-- ============================================================================

/-- Universal LowRustIR equivalence for `#1097` NVMe pop-before-park guards. -/
theorem ir_disk_pop_before_park_1097_exact
    (xBytes yBytes diskBudget diskEntriesLen queuedWriteBytes openReadBytes : Nat)
    (availHostBytes headroomBytes : Nat)
    (ramHit routeIsStreamDisk xPurePrefill : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "x_bytes" => xBytes
          | "y_bytes" => yBytes
          | "disk_budget" => diskBudget
          | "disk_entries_len" => diskEntriesLen
          | "queued_write_bytes" => queuedWriteBytes
          | "open_read_bytes" => openReadBytes
          | "avail_host_bytes" => availHostBytes
          | "headroom_bytes" => headroomBytes
          | _ => 0
        boolVal := fun s =>
          match s with
          | "ram_hit" => ramHit
          | "route_is_stream_disk" => routeIsStreamDisk
          | "x_pure_prefill" => xPurePrefill
          | _ => false }
    evalBool env irShouldDiskPopBeforePark1097Expr =
      shouldDiskPopBeforePark1097Spec
        xBytes yBytes diskBudget diskEntriesLen queuedWriteBytes openReadBytes
        ramHit routeIsStreamDisk xPurePrefill ∧
    evalBool env irHostRamAdmitsDiskPreRead1097Expr =
      hostRamAdmitsDiskPreRead1097Spec availHostBytes xBytes headroomBytes := by
  have hL0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hL1 : Nat.min u64MaxNat 1 = 1 := by decide
  refine ⟨?_, ?_⟩
  · unfold irShouldDiskPopBeforePark1097Expr shouldDiskPopBeforePark1097Spec
    simp [evalBool, evalU64, hL0, hL1, Bool.and_assoc]
  · unfold irHostRamAdmitsDiskPreRead1097Expr hostRamAdmitsDiskPreRead1097Spec
    simp [evalBool, evalU64]

end LeanSonic.Proofs.DiskPopBeforePark1097
