/- Wide prompt scheduling, inspired by Basalt (jesdga95/basalt, MIT)
and Strata (Niko1221/Strata, MIT). -/
import LeanSonic.Axioms

namespace LeanSonic.Proofs.Qwen38PrefillTc
open LeanSonic

private def launch (name : String) (threads regs smem ctas l1 : Nat) : KernelResourceSpec :=
  { name := name, threadsPerCta := threads, rawRegsPerThread := regs,
    userSmemPerCtaBytes := smem, smemAlignPadBytes := 0, ctasPerSm := ctas,
    clusterCtas := 1, minRequiredL1KiB := l1, hasStackSpill := false, hasHotLoopLibmCall := false }

def kernels : List KernelResourceSpec := [
  launch "q38_moe_build_plan_wide" 512 27 2112 2 120,
  launch "q38_gdn_conv_silu_wide" 256 40 0 6 120,
  launch "q38_prefill_dense_tc_q4" 128 100 21888 2 64,
  launch "q38_prefill_dense_tc_q8" 128 102 24960 2 64,
  launch "q38_prefill_router_tc" 128 70 31104 2 64,
  launch "q38_prefill_unpack_weights" 256 19 0 6 120,
  launch "q38_prefill_packed_gemm" 128 72 30720 2 64,
  launch "q38_prefill_pack_fp16" 256 22 0 6 120,
  launch "q38_moe_prefill_tc_z24_up" 128 72 0 6 120,
  launch "q38_moe_prefill_tc_z24_down" 128 40 0 6 120,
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

end LeanSonic.Proofs.Qwen38PrefillTc
