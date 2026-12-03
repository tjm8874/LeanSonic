import LeanSonic.Axioms

namespace LeanSonic.Proofs.MemT

open LeanSonic

/-- Canonical Inkling-2-Mini 8 Global Attention engine slot indices (`0..48`).
    Maps `[5_p0, 11_p0, 17_p0, 11_p1, 17_p1, 11_p2, 17_p2, 23_p0]`. -/
def memtEngineSlot (i : Fin 8) : Nat :=
  match i.val with
  | 0 => 5
  | 1 => 11
  | 2 => 17
  | 3 => 29
  | 4 => 35
  | 5 => 41
  | 6 => 47
  | _ => 23

/-- Every MemT Global Attention slot index lies strictly inside the 48-visit Inkling-2-Mini schedule. -/
theorem memt_engine_slot_in_bounds : ∀ i : Fin 8, memtEngineSlot i < 48 := by
  decide

/-- The 8-slot Global Attention mapping is strictly injective (no two MemT slots alias). -/
theorem memt_engine_slot_injective :
    ∀ a b : Fin 8, memtEngineSlot a = memtEngineSlot b → a = b := by
  decide

/-- Portable `memory_state.safetensors` payload size for `8` slots x `24` heads x `128 x 128` FP32
    is exactly `12,582,912` bytes (`12.58 MB`). -/
theorem memt_state_payload_bytes_exact : 8 * 24 * 128 * 128 * 4 = 12582912 := by
  decide

/-- Conflict-free padded SMEM `[128][129]` + 3 vectors `[128]` + 4 warp scalars in FP32
    fits strictly inside Blackwell SM120's `99 KiB` (`101,376` bytes) dynamic SMEM budget. -/
def memtWriteSmemBytes : Nat := (128 * 129 + 128 * 3 + 4) * 4

theorem memt_write_smem_within_sm120 : memtWriteSmemBytes ≤ 99 * 1024 := by
  decide

/-- Off-mode `0-ULP` bypass invariant: when MemT readout is disabled (`active = false`),
    the additive delta injected before `o_proj.linear` is identically zero. -/
def memtReadoutDelta (active : Bool) (delta : Int) : Int :=
  if active then delta else 0

theorem memt_off_mode_zero_ulp_bypass (attnOut delta : Int) :
    attnOut + memtReadoutDelta false delta = attnOut := by
  simp [memtReadoutDelta]

/-- SM120 resource specification for `ink2_memt_read_epilogue_f32` (`STACK: 0`, `REG: 37`). -/
def memtReadEpilogueKernel : KernelResourceSpec :=
  { name := "ink2_memt_read_epilogue_f32"
  , threadsPerCta := 128
  , rawRegsPerThread := 37
  , userSmemPerCtaBytes := 1040
  , smemAlignPadBytes := 0
  , ctasPerSm := 2
  , clusterCtas := 1
  , minRequiredL1KiB := 24
  , hasStackSpill := false
  , hasHotLoopLibmCall := false }

/-- SM120 resource specification for `ink2_memt_write_update_f32` (`STACK: 0`, `REG: 40`, 66 KiB padded SMEM). -/
def memtWriteUpdateKernel : KernelResourceSpec :=
  { name := "ink2_memt_write_update_f32"
  , threadsPerCta := 128
  , rawRegsPerThread := 40
  , userSmemPerCtaBytes := memtWriteSmemBytes
  , smemAlignPadBytes := 0
  , ctasPerSm := 1
  , clusterCtas := 1
  , minRequiredL1KiB := 24
  , hasStackSpill := false
  , hasHotLoopLibmCall := false }

theorem memt_read_epilogue_valid_sm120 : ValidSm120Kernel memtReadEpilogueKernel := by
  decide

theorem memt_write_update_valid_sm120 : ValidSm120Kernel memtWriteUpdateKernel := by
  decide

end LeanSonic.Proofs.MemT
