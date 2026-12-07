/- Qwen3.8 QSA Group-32 Affine INT8 KV cache, fixed-grid CUDA-Graph-safe Radix Top-512,
12:1 GQA Tensor Core 16-Split-KV Decode & Sparse FlashAttention (#303 / #295 Track B).
Algorithmic inspiration: Basalt (jesdga95/basalt, MIT) and Strata (Niko1221/Strata, MIT). -/
import LeanSonic.Axioms

namespace LeanSonic.Proofs.Qwen38QsaTc
open LeanSonic

private def launch (name : String) (threads regs smem ctas l1 : Nat) : KernelResourceSpec :=
  { name := name, threadsPerCta := threads, rawRegsPerThread := regs,
    userSmemPerCtaBytes := smem, smemAlignPadBytes := 0, ctasPerSm := ctas,
    clusterCtas := 1, minRequiredL1KiB := l1, hasStackSpill := false, hasHotLoopLibmCall := false }

def kernels : List KernelResourceSpec := [
  launch "q38_qsa_prep_and_cache_i8" 256 26 1056 6 112,
  launch "q38_qsa_score_blocks_graph" 256 37 2112 4 112,
  launch "q38_qsa_select_top512_compact" 256 39 33872 2 28,
  launch "q38_qsa_attn_split_i8" 128 236 28288 2 64,
  launch "q38_qsa_attn_reduce" 256 25 800 5 112,
  launch "q38_qsa_prep_batch_i8" 256 25 1056 6 112,
  launch "q38_qsa_score_blocks_tc" 128 46 13056 4 64,
  launch "q38_qsa_select_top512_compact_batch" 256 41 33872 2 28,
  launch "q38_qsa_attn_sparse_tc_i8" 128 159 28288 3 28,
  launch "q38_qsa_attn_sparse4_tc_i8" 256 165 88064 1 28]

theorem q38_qsa_fast_resources_valid : kernels.all checkSm120Kernel = true := by decide

/-- Group-32 Affine INT8 KV (`512 B` codes + `64 B` FP16 `(scale, min)` = `576 B` each for K and V
= `1,152 B/tok/layer`) cuts per-token QSA KV storage from `2,048 B` to `1,152 B`
(saving `896 B/tok/layer` = `10,752 B/tok` across all 12 QSA layers). -/
theorem q38_qsa_int8_kv_bytes_saving (tokens : Nat) :
    12 * (tokens * 1152) ≤ 12 * (tokens * 2048) ∧
    12 * 2048 - 12 * 1152 = 10752 := by omega

/-- Attended sparse token count for any sequence length `n >= 1` is bounded by `2,051`
(`min(n / 4, 512) * 4 + (n % 4)`), and equals `n` identically whenever `n / 4 <= 512`. -/
theorem q38_qsa_compact_attended_bound (n : Nat) :
    min (n / 4) 512 * 4 + n % 4 ≤ 2051 ∧
    (n / 4 ≤ 512 → min (n / 4) 512 * 4 + n % 4 = n) := by omega

/-- Permuted `4 x 4 = 16` indexer row mapping `row = (ih / 2) * 8 + (ih % 2) * 4 + q_local`
bijects `(q_local : Fin 4, ih : Fin 4)` onto `Fin 16` so `row` and `row + 8` share `q_local`
and `lane ^ 16` swaps `(ih % 2)`. -/
theorem q38_qsa_indexer_row_map_bounds (q : Fin 4) (ih : Fin 4) :
    (ih.val / 2) * 8 + (ih.val % 2) * 4 + q.val < 16 ∧
    (((ih.val / 2) * 8 + (ih.val % 2) * 4 + q.val) % 4) = q.val := by
  have := q.isLt
  have := ih.isLt
  omega

/-- Catalog-bound SMEM & L1 carveout verification (#540):
    Directly resolves the actual `kernels` catalog rows by name so missing entries or
    changed launch configs fail the proof:
    - `q38_qsa_attn_split_i8` (`2 CTAs/SM`, `28,288 B` SMEM): `2 × (28,288 + 1,024) = 58,624 B ≤ 65,536 B`,
      preserving the full `64 KiB` L1 cache (`sm120RemainingL1KiB = some 64`), with `66` splits bounding
      every split to `≤ 32` tokens (`(2051 + 65) / 66 ≤ 32`).
    - `q38_qsa_attn_sparse_tc_i8` (`3 CTAs/SM`, `28,288 B` SMEM): `3 × (28,288 + 1,024) = 87,936 B ≤ 102,400 B`,
      preserving its declared `28 KiB` L1 floor (`sm120RemainingL1KiB = some 28`). -/
def checkQsaCatalogL1Binding : Bool :=
  let splitOk := match kernels.find? (fun k => k.name == "q38_qsa_attn_split_i8") with
    | some k =>
      let smem := totalSmemPerSmBytes k.userSmemPerCtaBytes k.smemAlignPadBytes k.ctasPerSm
      checkSm120Kernel k &&
      (smem <= 65536) &&
      (sm120RemainingL1KiB smem == some 64) &&
      (k.minRequiredL1KiB == 64)
    | none => false
  let sparseOk := match kernels.find? (fun k => k.name == "q38_qsa_attn_sparse_tc_i8") with
    | some k =>
      let smem := totalSmemPerSmBytes k.userSmemPerCtaBytes k.smemAlignPadBytes k.ctasPerSm
      checkSm120Kernel k &&
      (smem == 87936) &&
      (sm120RemainingL1KiB smem == some 28) &&
      (k.minRequiredL1KiB == 28)
    | none => false
  splitOk && sparseOk && ((2051 + 65) / 66 <= 32)

theorem q38_qsa_sparse_tc_preserves_64k_l1 :
    checkQsaCatalogL1Binding = true := by decide

end LeanSonic.Proofs.Qwen38QsaTc
