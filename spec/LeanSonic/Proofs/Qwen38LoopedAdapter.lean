/-!
# Qwen3.8-Flash-Next Modular Looped Adapter Schedule Proofs (`v2.1.0`, Issue `#399`)

Formal verification of:
1. 64-step effective-layer (`T = 2`, `L16..31` x 2) state-slot injectivity:
   Pass-0 (`state_slot ∈ 0..47`) and Pass-1 (`state_slot ∈ 48..63`) GDN / Conv / QSA KV
   cache slots never collide.
2. Physical layer bounds (`0 ≤ physical_layer < 48`) for every step in `T ∈ {1, 2}`.
3. `loop_passes = 1` bypass identity: every step `s < 48` maps to physical layer `s`
   and state slot `s` with zero adapter overhead (0-ULP bypass equivalence).
-/

namespace LeanSonic.Proofs.Qwen38LoopedAdapter

def q38TotalLayers : Nat := 48
def q38CoreStart : Nat := 16
def q38CoreEnd : Nat := 32
def q38CoreLen : Nat := 16

/-- Effective step count for `passes ∈ {1, 2}`. -/
def loopStepCount (passes : Nat) : Nat :=
  if passes <= 1 then q38TotalLayers else q38TotalLayers + q38CoreLen

/-- Physical layer index (`0..47`) executed at schedule step `s`. -/
def loopPhysicalLayer (passes step : Nat) : Nat :=
  if passes <= 1 then
    step
  else if step < 32 then
    step
  else if step < 48 then
    16 + (step - 32)
  else
    step - 16

/-- Disjoint KV / GDN / Conv state-slot index (`0..63`) addressed at schedule step `s`. -/
def loopStateSlot (passes step : Nat) : Nat :=
  if passes <= 1 then
    step
  else if step < 32 then
    step
  else if step < 48 then
    48 + (step - 32)
  else
    step - 16

/-- **Theorem 1 (`t2_state_slot_injective`)**: Across all 64 steps of `T = 2`,
    `loopStateSlot 2` is strictly injective — Pass 0 and Pass 1 never collide. -/
theorem t2_state_slot_injective (i j : Nat) (hi : i < 64) (hj : j < 64)
    (heq : loopStateSlot 2 i = loopStateSlot 2 j) : i = j := by
  simp only [loopStateSlot] at heq
  repeat (first | split at heq | omega)

/-- **Theorem 2 (`t2_pass1_disjoint_from_pass0`)**: Every Pass-1 core step (`32 ≤ s < 48`)
    maps to `state_slot ≥ 48`, strictly disjoint from all Pass-0 / Stem / Coda / Tail slots (`< 48`). -/
theorem t2_pass1_disjoint_from_pass0 (s : Nat) (hlo : 32 ≤ s) (hhi : s < 48) :
    48 ≤ loopStateSlot 2 s ∧ loopStateSlot 2 s < 64 := by
  simp only [loopStateSlot]
  repeat (first | split | omega)

/-- **Theorem 3 (`t2_physical_layer_in_bounds`)**: Every step `s < 64` in `T = 2`
    dispatches to a valid physical Qwen3.8 layer `< 48`. -/
theorem t2_physical_layer_in_bounds (s : Nat) (hs : s < 64) :
    loopPhysicalLayer 2 s < q38TotalLayers := by
  simp only [loopPhysicalLayer, q38TotalLayers]
  repeat (first | split | omega)

/-- **Theorem 4 (`t1_bypass_identity`)**: For `loop_passes = 1`, the schedule has
    exactly 48 steps and is the identity map on both physical layers and state slots. -/
theorem t1_bypass_identity (s : Nat) (_hs : s < 48) :
    loopStepCount 1 = 48 ∧ loopPhysicalLayer 1 s = s ∧ loopStateSlot 1 s = s := by
  simp [loopStepCount, loopPhysicalLayer, loopStateSlot, q38TotalLayers]

end LeanSonic.Proofs.Qwen38LoopedAdapter
