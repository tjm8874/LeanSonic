/- Profile-guided mixed VRAM / HostPinned Z24 placement and single-PCIe-read spilled MoE
(Track 2 of #314, inspired by TensorFold ashhart/TensorFold, MIT — PR #5602 by @shantanugoel). -/
import LeanSonic.Axioms
import LeanSonic.Proofs.SpilledAndEngram

namespace LeanSonic.Proofs.Qwen38MixedExperts
open LeanSonic

private def launch (name : String) (threads regs smem ctas l1 : Nat) : KernelResourceSpec :=
  { name := name, threadsPerCta := threads, rawRegsPerThread := regs,
    userSmemPerCtaBytes := smem, smemAlignPadBytes := 0, ctasPerSm := ctas,
    clusterCtas := 1, minRequiredL1KiB := l1, hasStackSpill := false, hasHotLoopLibmCall := false }

def spilledKernels : List KernelResourceSpec := [
  launch "q38_moe_build_spilled_plan_wide" 512 40 208 2 120,
  launch "q38_moe_stage_spilled_experts" 256 18 0 6 120,
  launch "q38_moe_prefill_tc_z24_up_spilled" 128 94 16384 3 64,
  launch "q38_moe_prefill_tc_z24_down_spilled" 128 96 16384 3 64]

theorem spilled_kernels_valid : spilledKernels.all checkSm120Kernel = true := by decide

/-- Expert IDs select a device address in a projection-specific table of 512 addresses. -/
theorem table_entry_in_bounds (proj : Fin 3) (expert : Fin 512) :
    (proj.val * 512 + expert.val + 1) * 8 ≤ 3 * 512 * 8 := by
  have := proj.isLt
  have := expert.isLt
  omega

/-- Each tier packs the same 972,800-byte Z24 record for every selected expert. -/
theorem tier_record_in_bounds (proj : Fin 3) (count slot : Nat) (selected : slot < count) :
    (proj.val * count + slot + 1) * 972800 ≤ 3 * count * 972800 := by
  have hp := proj.isLt
  have h : proj.val = 0 ∨ proj.val = 1 ∨ proj.val = 2 := by omega
  rcases h with h | h | h <;> simp [h] <;> omega

/-- Maximum byte touched by a Q4 uint4 load and each Z24 uint32 metadata load. -/
theorem plane_loads_in_bounds (group : Fin 51200) :
    (group.val + 1) * 16 ≤ 819200 ∧
    819200 + (group.val / 2 + 1) * 4 ≤ 921600 ∧
    921600 + (group.val / 4 + 1) * 4 ≤ 972800 := by
  have := group.isLt
  omega

/-- Fixed capacity on the 32 GB card, including the remainder distributed over 32 layers. -/
theorem quota_matches_19_full_layers : 32 * 203 + 16 * 202 = 19 * 512 := by decide

/-- On `72 GB` cards with `--spec K` (`2 GiB` VRAM reserved for full-VRAM MTP MoE),
    `45` full layers (`23,040` experts) + `3` mixed layers (`352` hot experts each = `1,056`)
    fit strictly within `24,096` experts (`66.85 GiB <= 68.4 GiB`). -/
theorem spec_vram_mixed_72g_fits : 45 * 512 + 3 * 352 = 24096 ∧ 24096 < 48 * 512 := by decide

/-- Track 2 single-PCIe-read bandwidth theorem: for any cold HostPinned expert receiving
`17 ≤ cnt ≤ 64` routed rows (`tiles16 = (cnt + 15) / 16 ≥ 2`), bundling into one `R_spill = 64`
K-outer item reads `1 * 2,918,400 B` over PCIe, strictly less than `tiles16 * 2,918,400 B`. -/
theorem spilled_single_pcie_read_saves_bandwidth (cnt : Nat) (hlo : 17 ≤ cnt) (hhi : cnt ≤ 64) :
    let tiles16 := (cnt + 15) / 16
    2 ≤ tiles16 ∧ 1 * (3 * 972800) < tiles16 * (3 * 972800) := by omega

/-- Up to `12` full multi-tile cold experts (`cnt > 64`) fit inside `35.1 MiB` of unused
wide MoE scratch (`≤ 36 MiB`, and `15` fit inside the `45 MiB` `weight_tile_reserve`),
so even `cnt > 64` cold experts are read over PCIe strictly once per layer. -/
theorem spilled_hot_chunk_staging_fits_scratch :
    12 * (3 * 972800) ≤ 36 * 1024 * 1024 ∧
    15 * (3 * 972800) ≤ 45 * 1024 * 1024 := by decide

/-- Track 2 XOR swizzle `c_phys = c ^^^ (r % 8)` on `uint2 smem_x_fp16[64][32]` (`16` `uint4`s/row)
stays strictly in `0..15` and maps 8 `ldmatrix.x4` rows (`r % 8 ∈ 0..7`) to 8 disjoint 16B slots. -/
theorem xor_swizzle16_in_bounds (c : Fin 16) (r : Fin 8) :
    c.val ^^^ r.val < 16 := by
  revert c r
  decide

theorem xor_swizzle16_row_bijective (c : Fin 16) (r1 r2 : Fin 8)
    (heq : c.val ^^^ r1.val = c.val ^^^ r2.val) : r1 = r2 := by
  revert c r1 r2
  decide

/-- Track 2 `3 CTAs/SM` × `(16,384 + 1,024)` B = `52,224 B ≤ 65,536 B` preserves the full `64 KiB` L1 cache. -/
theorem spilled_3cta_preserves_64kib_l1 :
    3 * (16384 + sm120SystemReservedSmemPerCtaBytes) = 52224 ∧ 52224 ≤ 65536 := by decide

end LeanSonic.Proofs.Qwen38MixedExperts
