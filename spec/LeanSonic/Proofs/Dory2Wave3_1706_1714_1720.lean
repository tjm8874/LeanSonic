/-
  LeanSonic Wave 3 Formal Verification & LowRustIR SSOT (`#1706`, `#1714`, `#1720`)
  =================================================================================
  Clean-room Lean 4 proofs & LowRustIR codegen for `Dory2.0-4B` (`0 sorry`, `0` custom axioms):

  1. `#1714` (`Dory2.0-4B` `8 <= B <= 16` `0-ULP` Butterfly-Split-K `W8A8 IMMA.16832` Tensor Core):
     - Proves `18,432 B <= 20,821 B` user SMEM (`3 CTAs/SM` inside Blackwell `sm_120` `64 KiB`
       carveout, preserving full `64 KiB` L1), safe `union` reuse of `8,192 B` epilogue reduction
       SMEM inside `16,384 B` `sm_x`, exact `BN = 16` CTA tiling across `GDP6` (`920` CTAs) and
       `GQA3` (`320` CTAs), and bijective `(sub * 8 + w)` 32-lane butterfly decomposition.
  2. `#1706` (`Dory2.0-4B` `C <= 16` `+0 B` Device VRAM Masked GPU Row Re-Selection for JSON):
     - Proves pairwise disjointness, 16-byte alignment, and `278,528 B <= 3,145,728 B` capacity
       fit for `[packed_masks, stage1_keys, stage1_ids]` borrowed from post-layer `gqa_part_o`
       after graphed/eager decode and before stream sync.
  3. `#1720` (`Dory2.0-4B` Opt-In `C = 2` Concurrent `4,096`-Token Non-Terminal Chunk State Fork):
     - Proves swap-aware destination bank selection (`slot_b - 1` when `slot_b > 0`, `slot_a - 1`
       when `slot_b == 0` while `slot_a` is swapped into Slot `0`) never self-copies and leaves
       `slot_b` with exact boundary state `P`, `slot_a` with its updated tail state, and any third
       slot untouched (`303,267,840 B` D2D payload, `+0 B` extra device allocation, `#1616`
       verified non-empty `cache_salt` isolation).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Dory2Wave3_1706_1714_1720

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`generated_spec.rs` & `leansonic_verified.cuh`)
-- ============================================================================

abbrev dory2ImmaMinB1714 : Nat := 8
abbrev dory2ImmaMaxB1714 : Nat := 16
abbrev dory2ImmaThreads1714 : Nat := 256
abbrev dory2ImmaWarps1714 : Nat := 8
abbrev dory2ImmaBn16Threshold1714 : Nat := 1024
abbrev dory2ImmaSmemXBytes1714 : Nat := 16 * 1024
abbrev dory2ImmaSmemXsBytes1714 : Nat := 16 * 32 * 4
abbrev dory2ImmaSmemRedBytes1714 : Nat := 8 * 16 * 16 * 4
abbrev dory2ImmaUserSmemBytes1714 : Nat := dory2ImmaSmemXBytes1714 + dory2ImmaSmemXsBytes1714
abbrev dory2Gdp6ImmaCtaTotal1714 : Nat := 920
abbrev dory2Gqa3ImmaCtaTotal1714 : Nat := 320

abbrev dory2JsonMaskWords1706 : Nat := 4096
abbrev dory2JsonMaskRowBytes1706 : Nat := 16384
abbrev dory2JsonMaskMaxBytes1706 : Nat := 16 * 16384
abbrev dory2JsonStage1KeysOffBytes1706 : Nat := 262144
abbrev dory2JsonStage1KeysBytes1706 : Nat := 16 * 128 * 4
abbrev dory2JsonStage1IdsOffBytes1706 : Nat := 270336
abbrev dory2JsonStage1IdsBytes1706 : Nat := 16 * 128 * 4
abbrev dory2JsonBorrowTotalBytes1706 : Nat := 278528
abbrev dory2JsonMinGqaPartOBytes1706 : Nat := 8 * 24 * 32 * 128 * 4
abbrev dory2JsonStage1Chunks1706 : Nat := 128
abbrev dory2JsonStage1Threads1706 : Nat := 256
abbrev dory2JsonStage2Threads1706 : Nat := 128

abbrev dory2ForkChunkTokens1720 : Nat := 4096
abbrev dory2ForkRequiredSlots1720 : Nat := 2
abbrev dory2ForkRequiredLoops1720 : Nat := 4
abbrev dory2ForkGdpConvBytes1720 : Nat := 56 * (196608 + 33792) * 4
abbrev dory2ForkKvBytes4k1720 : Nat := 15 * 2 * 4096 * 8 * 128 * 2
abbrev dory2ForkTotalDtoDBytes4k1720 : Nat := 303267840

-- ============================================================================
-- 2. Formal Hardware, Non-Aliasing & State-Fork Theorems (`0 sorry`)
-- ============================================================================

/-- `#1714`: `18,432 B` user SMEM (`+ 1,024 B` reserved = `19,456 B/CTA`) admits `3 CTAs/SM`
    inside Blackwell `sm_120`'s `64 KiB` carveout, fits the `8,192 B` epilogue reduction buffer
    inside `16,384 B` `sm_x`, partitions `GDP6` (`14,720` rows = `920 * 16`) and `GQA3`
    (`5,120` rows = `320 * 16`) without remainder, and bijectively maps `(w, sub)` to `0..31`. -/
theorem dory2_imma_smem_3cta_carveout_and_butterfly_partition_1714
    (w sub : Nat) (hW : w < 8) (hSub : sub < 4) :
    dory2ImmaSmemRedBytes1714 ≤ dory2ImmaSmemXBytes1714 ∧
    dory2ImmaUserSmemBytes1714 = 18432 ∧
    3 * (dory2ImmaUserSmemBytes1714 + 1024) ≤ 65536 ∧
    (576 + 96 + 32 + 192 + 6 + 18) = dory2Gdp6ImmaCtaTotal1714 ∧
    dory2Gdp6ImmaCtaTotal1714 * 16 = 9216 + 1536 + 512 + 3072 + 96 + 288 ∧
    (192 + 64 + 64) = dory2Gqa3ImmaCtaTotal1714 ∧
    dory2Gqa3ImmaCtaTotal1714 * 16 = 3072 + 1024 + 1024 ∧
    sub * 8 + w < 32 ∧
    (sub * 8 + w) / 8 = sub ∧
    (sub * 8 + w) % 8 = w := by
  dsimp [dory2ImmaUserSmemBytes1714, dory2ImmaSmemRedBytes1714, dory2ImmaSmemXBytes1714,
    dory2ImmaSmemXsBytes1714, dory2Gdp6ImmaCtaTotal1714, dory2Gqa3ImmaCtaTotal1714]
  omega

/-- `#1706`: Borrowed `[packed_masks, stage1_keys, stage1_ids]` regions in post-layer
    `gqa_part_o` (`>= 3,145,728 B`) are non-overlapping, 16-byte-aligned, and total `278,528 B`
    (`+0 B` extra device VRAM). -/
theorem dory2_json_borrow_gqa_part_o_disjoint_aligned_fit_1706 :
    0 + dory2JsonMaskMaxBytes1706 = dory2JsonStage1KeysOffBytes1706 ∧
    dory2JsonStage1KeysOffBytes1706 + dory2JsonStage1KeysBytes1706 = dory2JsonStage1IdsOffBytes1706 ∧
    dory2JsonStage1IdsOffBytes1706 + dory2JsonStage1IdsBytes1706 = dory2JsonBorrowTotalBytes1706 ∧
    dory2JsonBorrowTotalBytes1706 = 278528 ∧
    dory2JsonBorrowTotalBytes1706 ≤ dory2JsonMinGqaPartOBytes1706 ∧
    dory2JsonStage1KeysOffBytes1706 % 16 = 0 ∧
    dory2JsonStage1IdsOffBytes1706 % 16 = 0 := by
  decide

/-- `#1720`: Exact D2D fork payload across `56` FP32 GDP+Conv slots and `15` BF16 K+V layers
    over `[0, 4096)` equals `303,267,840 B` (`289.22 MiB`). -/
theorem dory2_fork_dtod_payload_exact_1720 :
    dory2ForkGdpConvBytes1720 = 51609600 ∧
    dory2ForkKvBytes4k1720 = 251658240 ∧
    dory2ForkGdpConvBytes1720 + dory2ForkKvBytes4k1720 = dory2ForkTotalDtoDBytes4k1720 := by
  decide

/-- Functional model of `SlotZeroSwapGuard(slotA)`: swaps physical bank `0` and `slotA`
    when `slotA > 0` (identity when `slotA = 0`). -/
def swapSlot0 (st : Nat → Nat) (slotA i : Nat) : Nat :=
  if slotA = 0 then st i
  else if i = 0 then st slotA
  else if i = slotA then st 0
  else st i

/-- Physical index in `[1..maxSlots)` holding `slotB`'s buffers while `slotA` is swapped into `0`. -/
def forkDestPhysicalIdx1720 (slotA slotB : Nat) : Nat :=
  if 0 < slotB then slotB else slotA

/-- `#1720`: For any distinct `slotA != slotB` in `0..maxSlots`, while `SlotZeroSwapGuard(slotA)`
    is active:
    1) `forkDestPhysicalIdx1720 slotA slotB` is strictly `>= 1` and `< maxSlots` (so `dest - 1`
       is an in-bounds `extra_slots` index and NEVER aliases `eng` at physical index `0`), and
    2) Writing boundary state `valP` to `dest`, updating `eng` (`0`) to `valTailA`, and exiting
       `SlotZeroSwapGuard(slotA)` leaves `slotA` with `valTailA`, `slotB` with `valP`, and every
       other slot `c` unchanged! -/
theorem dory2_fork_swap_dest_bank_non_interfering_1720
    (st : Nat → Nat) (maxSlots slotA slotB c valP valTailA : Nat)
    (hA : slotA < maxSlots) (hB : slotB < maxSlots) (hNe : slotA ≠ slotB)
    (hCneA : c ≠ slotA) (hCneB : c ≠ slotB) :
    let dest := forkDestPhysicalIdx1720 slotA slotB
    let s1 := swapSlot0 st slotA
    let s2 := fun i => if i = 0 then valP else s1 i
    let s3 := fun i => if i = dest then s2 0 else s2 i
    let s4 := fun i => if i = 0 then valTailA else s3 i
    let sFinal := swapSlot0 s4 slotA
    1 ≤ dest ∧ dest < maxSlots ∧
    sFinal slotA = valTailA ∧
    sFinal slotB = valP ∧
    sFinal c = st c := by
  dsimp only
  unfold forkDestPhysicalIdx1720 swapSlot0
  by_cases hA0 : slotA = 0 <;> by_cases hB0 : 0 < slotB
  all_goals simp_all
  all_goals omega

-- ============================================================================
-- 3. LowRustIR Runtime Guards (`generated_low_ir.rs`)
-- ============================================================================

def irDory2MsImmaEligible1714Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.not (.var "is_bf16"))
      (.and (.le (.lit dory2ImmaMinB1714) (.var "b"))
        (.and (.le (.var "b") (.lit dory2ImmaMaxB1714))
          (.and (.le (.lit 32) (.var "k_in"))
            (.eq (.mod (.var "k_in") (.lit 32)) (.lit 0))))))

def irDory2MsImmaEligible1714Fn : FnDecl :=
  { name := "dory2_ms_imma_eligible_1714_ir"
    doc := "Issue #1714: dispatches 0-ULP 8-warp butterfly Split-K W8A8 IMMA.16832 Tensor Core projections for 8 <= b <= 16."
    params := [("enabled", .bool), ("is_bf16", .bool), ("b", .u64), ("k_in", .u64)]
    body := .retBool irDory2MsImmaEligible1714Expr }

def irDory2MsImmaUseBn16_1714Expr : BoolExpr :=
  .and (.le (.lit dory2ImmaBn16Threshold1714) (.var "n_out"))
    (.eq (.mod (.var "n_out") (.lit 16)) (.lit 0))

def irDory2MsImmaUseBn16_1714Fn : FnDecl :=
  { name := "dory2_ms_imma_use_bn16_1714_ir"
    doc := "Issue #1714: selects BN=16 (2 x m16n8k32 tiles/warp) when n_out >= 1024 and 16-aligned, else BN=8."
    params := [("n_out", .u64)]
    body := .retBool irDory2MsImmaUseBn16_1714Expr }

def irDory2MsJsonRowEligible1706Expr : BoolExpr :=
  .and (.var "has_grammar")
    (.and (.not (.var "in_think"))
      (.and (.not (.var "has_pending_forced"))
        (.and (.not (.var "tool_forcing_active"))
          (.not (.var "has_tool_enforcer")))))

def irDory2MsJsonRowEligible1706Fn : FnDecl :=
  { name := "dory2_ms_json_row_eligible_1706_ir"
    doc := "Issue #1706: classifies cohort row_idx as eligible for in-stream GPU masked logit re-selection."
    params := [
      ("has_grammar", .bool), ("in_think", .bool), ("has_pending_forced", .bool),
      ("tool_forcing_active", .bool), ("has_tool_enforcer", .bool)
    ]
    body := .retBool irDory2MsJsonRowEligible1706Expr }

def irDory2MsJsonGpuDispatchEligible1706Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.le (.lit 1) (.var "b"))
      (.and (.le (.var "b") (.lit 16))
        (.and (.le (.lit 1) (.var "row_mask_r"))
          (.and (.lt (.var "row_mask_r") (.lit 65536))
            (.and (.le (.lit 1) (.var "m_rows"))
              (.and (.le (.var "m_rows") (.var "b"))
                (.and (.le (.lit dory2JsonBorrowTotalBytes1706) (.var "gqa_part_o_bytes"))
                  (.and (.var "gqa_part_o_aligned16")
                    (.le (.lit dory2JsonMaskMaxBytes1706) (.var "pinned_bytes"))))))))))

def irDory2MsJsonGpuDispatchEligible1706Fn : FnDecl :=
  { name := "dory2_ms_json_gpu_dispatch_eligible_1706_ir"
    doc := "Issue #1706: guards +0 B VRAM GPU masked re-selection borrowing 278,528 B of gqa_part_o."
    params := [
      ("enabled", .bool), ("b", .u64), ("row_mask_r", .u64), ("m_rows", .u64),
      ("gqa_part_o_bytes", .u64), ("gqa_part_o_aligned16", .bool), ("pinned_bytes", .u64)
    ]
    body := .retBool irDory2MsJsonGpuDispatchEligible1706Expr }

def irDory2C2ChunkForkAdmit1720Expr : BoolExpr :=
  .and (.var "opt_in")
    (.and (.eq (.var "max_slots") (.lit dory2ForkRequiredSlots1720))
      (.and (.eq (.var "active_len") (.lit 0))
        (.and (.eq (.var "pending_len") (.lit 2))
          (.and (.eq (.var "free_slots_len") (.lit 2))
            (.and (.var "uncancelled_both")
              (.and (.le (.lit 1) (.var "max_new_a"))
                (.and (.le (.lit 1) (.var "max_new_b"))
                  (.and (.eq (.var "loops_a") (.lit dory2ForkRequiredLoops1720))
                    (.and (.eq (.var "loops_b") (.lit dory2ForkRequiredLoops1720))
                      (.and (.var "kv_per_loop")
                        (.and (.var "bf16_prefill")
                          (.and (.var "wy_gdp")
                            (.and (.eq (.var "eff_chunk") (.lit dory2ForkChunkTokens1720))
                              (.and (.lt (.lit dory2ForkChunkTokens1720) (.var "len_a"))
                                (.and (.eq (.var "len_a") (.var "len_b"))
                                  (.and (.lt (.var "len_a") (.var "slot_max_ctx"))
                                    (.and (.le (.lit 1) (.var "salt_hi_a"))
                                      (.and (.eq (.var "salt_hi_a") (.var "salt_hi_b"))
                                        (.and (.eq (.var "salt_lo_a") (.var "salt_lo_b"))
                                          (.var "prefix_4k_eq"))))))))))))))))))))

def irDory2C2ChunkForkAdmit1720Fn : FnDecl :=
  { name := "dory2_c2_chunk_fork_admit_1720_ir"
    doc := "Issue #1720: admits opt-in C=2 concurrent 4,096-token non-terminal chunk state fork under #1616 verified cache_salt isolation."
    params := [
      ("opt_in", .bool), ("max_slots", .u64), ("active_len", .u64),
      ("pending_len", .u64), ("free_slots_len", .u64), ("uncancelled_both", .bool),
      ("max_new_a", .u64), ("max_new_b", .u64), ("loops_a", .u64), ("loops_b", .u64),
      ("kv_per_loop", .bool), ("bf16_prefill", .bool), ("wy_gdp", .bool),
      ("eff_chunk", .u64), ("len_a", .u64), ("len_b", .u64), ("slot_max_ctx", .u64),
      ("salt_hi_a", .u64), ("salt_hi_b", .u64), ("salt_lo_a", .u64), ("salt_lo_b", .u64),
      ("prefix_4k_eq", .bool)
    ]
    body := .retBool irDory2C2ChunkForkAdmit1720Expr }

def irDory2C2ForkDestExtraIdx1720Expr : U64Expr :=
  .ite (.le (.lit 1) (.var "slot_b"))
    (.satSub (.var "slot_b") (.lit 1))
    (.satSub (.var "slot_a") (.lit 1))

def irDory2C2ForkDestExtraIdx1720Fn : FnDecl :=
  { name := "dory2_c2_fork_dest_extra_idx_1720_ir"
    doc := "Issue #1720: maps (slot_a, slot_b) inside SlotZeroSwapGuard(slot_a) to extra_slots index holding slot_b."
    params := [("slot_a", .u64), ("slot_b", .u64)]
    body := .retU64 irDory2C2ForkDestExtraIdx1720Expr }

theorem dory2_ms_json_gpu_dispatch_bounds_1706 (env : Env)
    (h : evalBool env irDory2MsJsonGpuDispatchEligible1706Expr = true) :
    1 ≤ env.u64Val "b" ∧ env.u64Val "b" ≤ 16 ∧
    1 ≤ env.u64Val "m_rows" ∧ env.u64Val "m_rows" ≤ env.u64Val "b" ∧
    278528 ≤ env.u64Val "gqa_part_o_bytes" ∧
    262144 ≤ env.u64Val "pinned_bytes" := by
  simp [irDory2MsJsonGpuDispatchEligible1706Expr, dory2JsonBorrowTotalBytes1706,
        dory2JsonMaskMaxBytes1706, evalBool, evalU64, u64MaxNat,
        Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨_, hbLo, hbHi, _, _, hmLo, hmHi, hGqa, _, hPin⟩
  exact ⟨hbLo, hbHi, hmLo, of_decide_eq_true hmHi, hGqa, hPin⟩

theorem dory2_c2_chunk_fork_admit_safety_1720 (env : Env)
    (h : evalBool env irDory2C2ChunkForkAdmit1720Expr = true) :
    env.u64Val "max_slots" = 2 ∧
    env.u64Val "eff_chunk" = 4096 ∧
    4096 < env.u64Val "len_a" ∧
    env.u64Val "len_a" = env.u64Val "len_b" ∧
    env.u64Val "len_a" < env.u64Val "slot_max_ctx" ∧
    1 ≤ env.u64Val "salt_hi_a" ∧
    env.u64Val "salt_hi_a" = env.u64Val "salt_hi_b" ∧
    env.u64Val "salt_lo_a" = env.u64Val "salt_lo_b" := by
  simp [irDory2C2ChunkForkAdmit1720Expr, dory2ForkRequiredSlots1720,
        dory2ForkRequiredLoops1720, dory2ForkChunkTokens1720,
        evalBool, evalU64, u64MaxNat, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨_, hMs, _, _, _, _, _, _, _, _, _, _, _, hCh, hLa, hEqL, hCtx, hSnz, hShi, hSlo, _⟩
  exact ⟨hMs, hCh, hLa, of_decide_eq_true hEqL, of_decide_eq_true hCtx,
         hSnz, of_decide_eq_true hShi, of_decide_eq_true hSlo⟩

def dory2Wave3_1706_1714_1720Fns : List FnDecl :=
  [ irDory2MsImmaEligible1714Fn
  , irDory2MsImmaUseBn16_1714Fn
  , irDory2MsJsonRowEligible1706Fn
  , irDory2MsJsonGpuDispatchEligible1706Fn
  , irDory2C2ChunkForkAdmit1720Fn
  , irDory2C2ForkDestExtraIdx1720Fn
  ]

end LeanSonic.Proofs.Dory2Wave3_1706_1714_1720
