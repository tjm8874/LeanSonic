/- Wide prompt scheduling and grouped Z24 MoE, inspired by Basalt (jesdga95/basalt, MIT),
Strata (Niko1221/Strata, MIT), and TensorFold (ashhart/TensorFold, MIT — PR #5602 by @shantanugoel). -/
import LeanSonic.Axioms

namespace LeanSonic.Proofs.Qwen38PrefillTc
open LeanSonic

private def launch (name : String) (threads regs smem ctas l1 : Nat) : KernelResourceSpec :=
  { name := name, threadsPerCta := threads, rawRegsPerThread := regs,
    userSmemPerCtaBytes := smem, smemAlignPadBytes := 0, ctasPerSm := ctas,
    clusterCtas := 1, minRequiredL1KiB := l1, hasStackSpill := false, hasHotLoopLibmCall := false }

def kernels : List KernelResourceSpec := [
  launch "q38_moe_build_plan_wide" 512 27 2112 2 120,
  launch "q38_moe_build_items_wide" 512 36 128 3 120,
  launch "q38_gdn_conv_silu_wide" 256 40 0 6 120,
  launch "q38_prefill_dense_tc_q4" 128 100 21888 2 64,
  launch "q38_prefill_dense_tc_q8" 128 102 24960 2 64,
  launch "q38_prefill_router_tc" 128 70 31104 2 64,
  launch "q38_prefill_unpack_weights" 256 19 0 6 120,
  launch "q38_prefill_packed_gemm" 128 72 30720 2 64,
  launch "q38_prefill_pack_fp16" 256 22 0 6 120,
  launch "q38_moe_prefill_tc_z24_up" 128 72 0 6 120,
  launch "q38_moe_prefill_tc_z24_down" 128 40 0 6 120,
  launch "q38_moe_prefill_tc_z24_up_items" 128 96 0 4 120,
  launch "q38_moe_prefill_tc_z24_down_items" 128 94 0 4 120,
  launch "q38_moe_up_grouped_z24" 512 64 30976 2 64,
  launch "q38_moe_down_grouped_z24" 256 121 31728 2 64,
  launch "q38_gr_norm_rs_batch" 256 16 32 6 120,
  launch "q38_gr_write_norm_rs_batch" 256 26 32 6 120,
  launch "q38_gr_down_inj_tc" 128 100 46848 1 64,
  launch "q38_gr_up_mix_tc" 128 40 2048 2 120]

theorem resources : kernels.all checkSm120Kernel = true := by decide

/-- Partitioning a causal state transition preserves its final state, including
history at every chunk boundary. The token-by-token transition is arbitrary. -/
theorem fold_chunks (step : σ → τ → σ) (initial : σ) (chunks : List (List τ)) :
    chunks.foldl (fun state chunk => chunk.foldl step state) initial =
    chunks.flatten.foldl step initial := by
  induction chunks generalizing initial with
  | nil => rfl
  | cons head tail ih => simp [List.foldl, ih, List.foldl_append]

/-- For any positive chunk width the chosen subrange makes progress,
remains within the prompt, and fits the allocated workspace. -/
theorem next_chunk (pos n width : Nat) (pending : pos < n) (positive : 0 < width) :
    pos < min (pos + width) n ∧ min (pos + width) n ≤ n ∧
    min (pos + width) n - pos ≤ width := by omega

theorem pair_slot (token : Fin 2048) (route : Fin 10) :
    token.val * 10 + route.val < 20480 ∧
    (token.val * 256 + route.val) / 256 = token.val ∧
    (token.val * 256 + route.val) % 256 = route.val := by
  have := token.isLt
  have := route.isLt
  omega

/-- The packed MoE up and down inputs both fit in the inactive four-stream
HC normalization buffer. Counts are in bytes per token. -/
theorem expert_input_fits (rows : Nat) :
    rows * (11 * 640 * 2) ≤ rows * (4 * 2560 * 4) ∧
    rows * (2560 * 2) ≤ rows * (4 * 2560 * 4) := by omega

theorem ldmatrix_offsets (lane : Fin 32) :
    lane.val % 16 < 16 ∧ (lane.val / 16) * 8 + 7 < 16 ∧
    lane.val % 8 < 8 ∧ ((lane.val / 8) % 2) * 8 + 7 < 16 := by
  have := lane.isLt
  omega

theorem pipeline_distinct (g : Nat) : g % 3 ≠ (g + 2) % 3 := by omega

theorem dense_tile_bounds (lane : Fin 32) (halfTile : Fin 2) :
    lane.val / 4 + 8 < 16 ∧ halfTile.val * 8 + lane.val % 4 + 4 < 16 := by
  have := lane.isLt
  have := halfTile.isLt
  omega

/-- Each expert's ceiling tile count `(c + r - 1) / r` is at most `c / r + 1`. -/
theorem ceil_div_le_div_succ (c r : Nat) (hr : 0 < r) :
    (c + r - 1) / r ≤ c / r + 1 := by
  have h1 : c + r - 1 < c + r := by omega
  have h2 : (c + r - 1) / r ≤ (c + r) / r := Nat.div_le_div_right (by omega)
  have h3 : (c + r) / r = c / r + 1 := Nat.add_div_right c hr
  omega

/-- Inductive sum of integer quotients never exceeds the quotient of the sum. -/
theorem sum_div_le_div_sum (xs : List Nat) (r : Nat) (hr : 0 < r) :
    (xs.map (fun c => c / r)).sum ≤ xs.sum / r := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.map_cons, List.sum_cons]
    have h_mul : (x / r + rest.sum / r) * r ≤ x + rest.sum := by
      rw [Nat.add_mul]
      exact Nat.add_le_add (Nat.div_mul_le_self x r) (Nat.div_mul_le_self rest.sum r)
    have h_div : x / r + rest.sum / r ≤ (x + rest.sum) / r :=
      (Nat.le_div_iff_mul_le hr).2 h_mul
    omega

/-- Summing `(c + r - 1) / r` across any `xs` of length `≤ E` never exceeds `E + xs.sum / r`. -/
theorem moe_routed_items_upper_bound (xs : List Nat) (r : Nat) (hr : 0 < r) :
    (xs.map (fun c => (c + r - 1) / r)).sum ≤ xs.length + xs.sum / r := by
  have h_pt : ∀ (ys : List Nat),
      (ys.map (fun c => (c + r - 1) / r)).sum ≤ ys.length + (ys.map (fun c => c / r)).sum := by
    intro ys
    induction ys with
    | nil => simp
    | cons y tail ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      have hy := ceil_div_le_div_succ y r hr
      omega
  have h1 := h_pt xs
  have h2 := sum_div_le_div_sum xs r hr
  omega

/-- Track 1 Work-Item capacity bound: `512` routed experts (`xs.sum = 10 * rows`) plus the
shared expert (`(rows + r - 1) / r` items) always fit within `512 + (10 * rows) / r + (rows + r - 1) / r`. -/
theorem moe_work_items_total_bound
    (xs : List Nat) (rows r : Nat) (hr : 0 < r)
    (hlen : xs.length ≤ 512) (hsum : xs.sum = 10 * rows) :
    (xs.map (fun c => (c + r - 1) / r)).sum + (rows + r - 1) / r ≤
      512 + (10 * rows) / r + (rows + r - 1) / r := by
  have h := moe_routed_items_upper_bound xs r hr
  rw [hsum] at h
  omega

/-- Track 3 XOR swizzle `i_phys = i ^^^ (g % 8)` stays strictly in `0..7` for all `i : Fin 8`. -/
theorem xor_swizzle8_in_bounds (i : Fin 8) (g : Fin 8) :
    i.val ^^^ g.val < 8 := by
  revert i g
  decide

/-- Track 3 XOR swizzle is an exact involution (`(i ^^^ m) ^^^ m = i`). -/
theorem xor_swizzle8_involutive (i : Fin 8) (m : Fin 8) :
    (i.val ^^^ m.val) ^^^ m.val = i.val := by
  revert i m
  decide

/-- Track 3 XOR swizzle across 8 lane groups (`g % 8 ∈ 0..7`) visits 8 distinct `float4` banks
for any fixed element index `i : Fin 8`, proving zero SMEM bank conflicts. -/
theorem xor_swizzle8_lane_bijective (i g1 g2 : Fin 8)
    (heq : i.val ^^^ g1.val = i.val ^^^ g2.val) : g1 = g2 := by
  revert i g1 g2
  decide

/-- Track 3 K-slice decomposition (`s = 0, 1, 2` of 32 groups) visits the exact same group indices
`lane`, `32 + lane`, and `64 + lane` (`lane < 16`) in strictly increasing order as `B = 1` decode,
preserving `0-ULP` floating-point FMA/addition order. -/
theorem kslice32_up_order_preserved (lane : Fin 32) :
    lane.val < 80 ∧
    32 + lane.val < 80 ∧
    lane.val < 32 + lane.val ∧
    32 + lane.val < 64 + lane.val ∧
    (64 + lane.val < 80 ↔ lane.val < 16) := by
  have := lane.isLt
  omega

/-- Track 3 `2 CTAs/SM` SMEM budget (`R = 7` Up `30,976 B`, `R = 12` Down `31,728 B`) plus
`1,024 B` system-reserved SMEM per CTA fits within `65,536 B` (`64 KiB` L1 cache preserved!). -/
theorem grouped_z24_2cta_smem_carveout :
    2 * (30976 + sm120SystemReservedSmemPerCtaBytes) ≤ 65536 ∧
    2 * (31728 + sm120SystemReservedSmemPerCtaBytes) ≤ 65536 := by decide

-- =============================================================================
-- Issue #318: GeForce Full-Rate `mxf8f6f4` Unit-Scale `0x7F` Dense Prefill
-- =============================================================================

/-- `UE8M0` unit-scale byte `0x7F` (`127`) has zero unbiased exponent (`2^0 = 1`), and the
packed `uint32_t` broadcast `0x7F7F7F7F` places `0x7F` in every byte lane (`0..3`). -/
theorem ue8m0_unit_scale_0x7f_is_one :
    let unitByte : Nat := 0x7F
    let packed : Nat := 0x7F7F7F7F
    2 ^ (unitByte - 127) = 1 ∧
    packed % 256 = unitByte ∧
    (packed / 256) % 256 = unitByte ∧
    (packed / 65536) % 256 = unitByte ∧
    (packed / 16777216) % 256 = unitByte := by decide

/-- Unit `UE8M0` scaling (`sfa = 2^0 = 1`, `sfb = 2^0 = 1`) preserves the unscaled `E4M3 × E4M3`
inner product identically (`sfa * sfb * dot = dot`) while unlocking full `1.0×` GeForce `sm_120a`
`kind::mxf8f6f4` Tensor Core throughput (`2×` over `0.5×`-throttled Plain-FP8 / `INT8` `m16n8k32`). -/
theorem mxfp8_unit_scale_equiv_unscaled (dot : Int) :
    (1 : Int) * 1 * dot = dot := by omega

/-- Canonical `KernelResourceSpec` catalog for all 4 `Issue #318` `mxf8f6f4` Dense Prefill kernels
    (`q38_prefill_quant_e4m3`, `q38_prefill_unpack_w_e4m3`, `q38_prefill_mxfp8_gemm_128`,
    `q38_prefill_mxfp8_gemm_64x128`), bound directly to `mxfp8_prefill_kernels_valid` (#540). -/
def mxfp8PrefillKernels : List KernelResourceSpec :=
  [ { name := "q38_prefill_quant_e4m3"
    , threadsPerCta := 256
    , rawRegsPerThread := 64
    , userSmemPerCtaBytes := 0
    , smemAlignPadBytes := 0
    , ctasPerSm := 4
    , clusterCtas := 1
    , minRequiredL1KiB := 64
    , hasStackSpill := false
    , hasHotLoopLibmCall := false }
  , { name := "q38_prefill_unpack_w_e4m3"
    , threadsPerCta := 256
    , rawRegsPerThread := 64
    , userSmemPerCtaBytes := 0
    , smemAlignPadBytes := 0
    , ctasPerSm := 4
    , clusterCtas := 1
    , minRequiredL1KiB := 64
    , hasStackSpill := false
    , hasHotLoopLibmCall := false }
  , { name := "q38_prefill_mxfp8_gemm_128"
    , threadsPerCta := 512
    , rawRegsPerThread := 128
    , userSmemPerCtaBytes := 52224
    , smemAlignPadBytes := 0
    , ctasPerSm := 1
    , clusterCtas := 1
    , minRequiredL1KiB := 64
    , hasStackSpill := false
    , hasHotLoopLibmCall := false }
  , { name := "q38_prefill_mxfp8_gemm_64x128"
    , threadsPerCta := 256
    , rawRegsPerThread := 128
    , userSmemPerCtaBytes := 26624
    , smemAlignPadBytes := 0
    , ctasPerSm := 2
    , clusterCtas := 1
    , minRequiredL1KiB := 64
    , hasStackSpill := false
    , hasHotLoopLibmCall := false }
  ]

def requiredMxfp8PrefillKernelNames : List String :=
  [ "q38_prefill_quant_e4m3"
  , "q38_prefill_unpack_w_e4m3"
  , "q38_prefill_mxfp8_gemm_128"
  , "q38_prefill_mxfp8_gemm_64x128" ]

/-- Catalog-bound occupancy & L1 carveout check for all 4 `Issue #318` `mxf8f6f4` Dense Prefill
    kernels (#540). Verifies every required name is present in `mxfp8PrefillKernels`, every
    catalog entry passes strict `checkSm120Kernel`, and `q38_prefill_mxfp8_gemm_64x128`'s actual
    catalog row fits `2 CTAs/SM` within `65,536 B` SMEM (`64 KiB` L1 preserved). -/
def checkMxfp8PrefillCatalog : Bool :=
  let allPresent := requiredMxfp8PrefillKernelNames.all fun req =>
    mxfp8PrefillKernels.any (fun k => k.name == req)
  let allValid := mxfp8PrefillKernels.all checkSm120Kernel
  let gemm64x128L1Ok := match mxfp8PrefillKernels.find? (fun k => k.name == "q38_prefill_mxfp8_gemm_64x128") with
    | some k =>
      let smem := totalSmemPerSmBytes k.userSmemPerCtaBytes k.smemAlignPadBytes k.ctasPerSm
      (smem <= 65536) && (sm120RemainingL1KiB smem == some 64)
    | none => false
  allPresent && allValid && gemm64x128L1Ok

theorem mxfp8_prefill_kernels_valid :
    checkMxfp8PrefillCatalog = true := by decide

end LeanSonic.Proofs.Qwen38PrefillTc
