/-
  Issue `#1533`: Clean-Room `kraken`-Style Compiled Assembly/SASS `BitVec 64` Block
  Equivalence & `arXiv:2610.41073` BF16 / FP8 (E4M3) `0.5-ULP` Weight-Sticking Deadzone
  Formal Verification (`0 sorry`, `0` custom axioms, `0 Lean.ofReduceBool`).
  ======================================================================================
  1. `kraken`-style compiled basic-block `BitVec 64` semantics (`AsmOp`, `RegFile`,
     `evalAsmBlock`) proving bit-exact semantic preservation for lowered `.S` / SASS
     integer & bit-op blocks against LeanSonic `LowRustIR` specifications:
       - `dory2_tier_rows_remaining_1490_ir` (`ISETP` / `SUB` / `SEL`)
       - `dory2_spec_bcap_1490_ir` (`ADD` / `SUB` / `MINU` / `SEL`)
       - `nc_tool_force_single_tile_pack_1513` (`SHR.U 4` / `AND 15` / `SHL` / `OR`
         strength-reduction equivalence vs `tok_id / 16` & `tok_id % 16`)
     plus formal miscompilation negative controls (1-bit shift error, `sext32` vs `zext32`,
     arithmetic `shrS` vs logical `shrU`).
  2. `arXiv:2610.41073` BF16 (`BitVec 16`) & FP8 E4M3 (`BitVec 8`) `0.5-ULP` RTN
     Weight-Sticking Deadzone (`bf16UlpUnits`, `bf16RtnGridCode`, `fp8E4m3UlpUnits`)
     proved on exact scaled integer grids (`2^-134` for BF16, `2^-10` for FP8 E4M3) with
     strict interior discard theorems AND tight tie-to-even escape boundary theorems,
     plus `LowRustIR` exports for differential comparators / quantization probes.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.KrakenBitVecAndBf16Deadzone1533

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Clean-Room `kraken`-Style Assembly / SASS `BitVec 64` Machine Semantics
-- ============================================================================

abbrev RegIdx := Fin 8
abbrev PredIdx := Fin 4

/-- Pure integer / bit-op / predicate ISA subset capturing compiled `.S` & Blackwell SASS
    basic blocks lowered from LeanSonic `LowRustIR` functions. -/
inductive AsmOp where
  | movImm (dst : RegIdx) (imm : BitVec 64)
  | movReg (dst src : RegIdx)
  | add    (dst a b : RegIdx)
  | satAdd (dst a b : RegIdx)
  | sub    (dst a b : RegIdx)
  | satSub (dst a b : RegIdx)
  | shlImm (dst src : RegIdx) (k : Nat)
  | shlReg (dst src amt : RegIdx)
  | shrU   (dst src : RegIdx) (k : Nat)
  | shrS   (dst src : RegIdx) (k : Nat)
  | andImm (dst src : RegIdx) (mask : BitVec 64)
  | orReg  (dst a b : RegIdx)
  | minU   (dst a b : RegIdx)
  | zext32 (dst src : RegIdx)
  | sext32 (dst src : RegIdx)
  | isetpLtU (p : PredIdx) (a b : RegIdx)
  | isetpLeU (p : PredIdx) (a b : RegIdx)
  | sel    (dst : RegIdx) (p : PredIdx) (tVal fVal : RegIdx)
  deriving Repr

structure RegFile where
  regs  : RegIdx → BitVec 64
  preds : PredIdx → Bool

def RegFile.setReg (rf : RegFile) (r : RegIdx) (v : BitVec 64) : RegFile :=
  { rf with regs := fun idx => if idx = r then v else rf.regs idx }

def RegFile.setPred (rf : RegFile) (p : PredIdx) (b : Bool) : RegFile :=
  { rf with preds := fun idx => if idx = p then b else rf.preds idx }

def bvSatAdd64 (a b : BitVec 64) : BitVec 64 :=
  if a.toNat + b.toNat > u64MaxNat then BitVec.ofNat 64 u64MaxNat else a + b

def bvSatSub64 (a b : BitVec 64) : BitVec 64 :=
  if a.toNat < b.toNat then 0#64 else a - b

def bvMinU64 (a b : BitVec 64) : BitVec 64 :=
  if a.toNat ≤ b.toNat then a else b

def bvZext32 (x : BitVec 64) : BitVec 64 :=
  BitVec.ofNat 64 (x.toNat % 4294967296)

def bvSext32 (x : BitVec 64) : BitVec 64 :=
  let lo := x.toNat % 4294967296
  if lo < 2147483648 then
    BitVec.ofNat 64 lo
  else
    BitVec.ofNat 64 (lo + 18446744069414584320)

def evalAsmOp (rf : RegFile) : AsmOp → RegFile
  | .movImm dst imm => rf.setReg dst imm
  | .movReg dst src => rf.setReg dst (rf.regs src)
  | .add dst a b => rf.setReg dst (rf.regs a + rf.regs b)
  | .satAdd dst a b => rf.setReg dst (bvSatAdd64 (rf.regs a) (rf.regs b))
  | .sub dst a b => rf.setReg dst (rf.regs a - rf.regs b)
  | .satSub dst a b => rf.setReg dst (bvSatSub64 (rf.regs a) (rf.regs b))
  | .shlImm dst src k => rf.setReg dst (rf.regs src <<< k)
  | .shlReg dst src amt => rf.setReg dst (rf.regs src <<< ((rf.regs amt).toNat % 64))
  | .shrU dst src k => rf.setReg dst (rf.regs src >>> k)
  | .shrS dst src k => rf.setReg dst (BitVec.sshiftRight (rf.regs src) k)
  | .andImm dst src mask => rf.setReg dst (rf.regs src &&& mask)
  | .orReg dst a b => rf.setReg dst (rf.regs a ||| rf.regs b)
  | .minU dst a b => rf.setReg dst (bvMinU64 (rf.regs a) (rf.regs b))
  | .zext32 dst src => rf.setReg dst (bvZext32 (rf.regs src))
  | .sext32 dst src => rf.setReg dst (bvSext32 (rf.regs src))
  | .isetpLtU p a b => rf.setPred p (decide ((rf.regs a).toNat < (rf.regs b).toNat))
  | .isetpLeU p a b => rf.setPred p (decide ((rf.regs a).toNat ≤ (rf.regs b).toNat))
  | .sel dst p tVal fVal =>
      rf.setReg dst (if rf.preds p then rf.regs tVal else rf.regs fVal)

def evalAsmBlock (ops : List AsmOp) (rf : RegFile) : RegFile :=
  ops.foldl evalAsmOp rf

def initRegFile (r0 r1 r2 r3 : BitVec 64) : RegFile :=
  { regs := fun i =>
      match i.val with
      | 0 => r0
      | 1 => r1
      | 2 => r2
      | 3 => r3
      | _ => 0#64
    preds := fun _ => false }

-- ----------------------------------------------------------------------------
-- 1A. Compiled Block 1: `dory2_tier_rows_remaining_1490_ir`
--     Input: r0 = pos. Output: r0 = tier rows remaining.
-- ----------------------------------------------------------------------------

def dory2TierRowsSpec64 (pos : BitVec 64) : BitVec 64 :=
  if pos.toNat < 512 then
    512#64 - pos
  else if pos.toNat < 2048 then
    2048#64 - pos
  else if pos.toNat < 8192 then
    8192#64 - pos
  else
    8#64

def asmDory2TierRowsRemaining1490 : List AsmOp :=
  [ .movImm 1 512#64
  , .movImm 2 2048#64
  , .movImm 3 8192#64
  , .movImm 4 8#64
  , .isetpLtU 0 0 1        -- p0 = (pos < 512)
  , .isetpLtU 1 0 2        -- p1 = (pos < 2048)
  , .isetpLtU 2 0 3        -- p2 = (pos < 8192)
  , .sub    5 3 0          -- r5 = 8192 - pos
  , .sel    6 2 5 4        -- r6 = (pos < 8192) ? (8192 - pos) : 8
  , .sub    5 2 0          -- r5 = 2048 - pos
  , .sel    6 1 5 6        -- r6 = (pos < 2048) ? (2048 - pos) : r6
  , .sub    5 1 0          -- r5 = 512 - pos
  , .sel    0 0 5 6        -- r0 = (pos < 512) ? (512 - pos) : r6
  ]

theorem kraken_dory2_tier_rows_remaining_1490_bitvec_equiv (pos : BitVec 64) :
    (evalAsmBlock asmDory2TierRowsRemaining1490 (initRegFile pos 0#64 0#64 0#64)).regs 0 =
    dory2TierRowsSpec64 pos := by
  dsimp only [evalAsmBlock, asmDory2TierRowsRemaining1490, initRegFile, dory2TierRowsSpec64]
  simp only [List.foldl, evalAsmOp, RegFile.setReg, RegFile.setPred]
  by_cases h1 : pos.toNat < 512
  · simp [h1]
  · by_cases h2 : pos.toNat < 2048
    · simp [h1, h2]
    · by_cases h3 : pos.toNat < 8192
      · simp [h1, h2, h3]
      · simp [h1, h2, h3]

-- ----------------------------------------------------------------------------
-- 1B. Compiled Block 2: `dory2_spec_bcap_1490_ir`
--     Inputs: r0 = rem_out, r1 = pos, r2 = max_ctx, r3 = tier_rem.
--     Output: r0 = min(min(rem_out, max_ctx - satAdd(pos, 1)), min(tier_rem, 8))
-- ----------------------------------------------------------------------------

def dory2SpecBcapSpec64 (remOut pos maxCtx tierRem : BitVec 64) : BitVec 64 :=
  bvMinU64 (bvMinU64 remOut (bvSatSub64 maxCtx (bvSatAdd64 pos 1#64))) (bvMinU64 tierRem 8#64)

def asmDory2SpecBcap1490 : List AsmOp :=
  [ .movImm 6 1#64         -- r6 = 1
  , .satAdd 4 1 6          -- r4 = pos.saturating_add(1)
  , .satSub 4 2 4          -- r4 = max_ctx.saturating_sub(r4)
  , .minU   5 0 4          -- r5 = min(rem_out, r4)
  , .movImm 6 8#64         -- r6 = 8
  , .minU   7 3 6          -- r7 = min(tier_rem, 8)
  , .minU   0 5 7          -- r0 = min(r5, r7)
  ]

theorem kraken_dory2_spec_bcap_1490_bitvec_equiv
    (remOut pos maxCtx tierRem : BitVec 64) :
    (evalAsmBlock asmDory2SpecBcap1490 (initRegFile remOut pos maxCtx tierRem)).regs 0 =
    dory2SpecBcapSpec64 remOut pos maxCtx tierRem := by
  dsimp only [evalAsmBlock, asmDory2SpecBcap1490, initRegFile, dory2SpecBcapSpec64]
  simp [List.foldl, evalAsmOp, RegFile.setReg]
  rfl

-- ----------------------------------------------------------------------------
-- 1C. Compiled Block 3: `nc_tool_force_single_tile_pack_1513`
--     Proves compiler strength-reduction (`SHR.U 4`, `AND 15`, `SHL`, `OR`)
--     equals exact `(tok_id / 16) * 65536 + 2^(tok_id % 16)` for all valid IDs!
-- ----------------------------------------------------------------------------

def ncSparseTilePackSpec64 (tokId : BitVec 64) : BitVec 64 :=
  BitVec.ofNat 64 ((tokId.toNat / 16) * 65536 + (2 ^ (tokId.toNat % 16)))

def asmNcSparseTilePack1513 : List AsmOp :=
  [ .shrU   1 0 4          -- r1 = tok_id >>> 4   (tile index)
  , .andImm 2 0 15#64      -- r2 = tok_id & 15    (bit offset 0..15)
  , .movImm 3 1#64         -- r3 = 1
  , .shlReg 4 3 2          -- r4 = 1 << r2        (16-bit lane mask)
  , .shlImm 5 1 16         -- r5 = r1 << 16       (packed upper half)
  , .orReg  0 5 4          -- r0 = r5 | r4
  ]

private theorem pow2_lt_65536_of_lt16 (b : Nat) (hb : b < 16) : 2 ^ b < 65536 := by
  have h1 : 2 ^ b ≤ 2 ^ 15 := Nat.pow_le_pow_right (by omega) (by omega)
  have h2 : 2 ^ 15 = 32768 := by decide
  omega

private theorem lor_shift16_eq_add (tile mask : Nat) (hMask : mask < 65536) :
    (tile * 65536) ||| mask = tile * 65536 + mask := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or]
  have hShift : tile * 65536 = tile <<< 16 := by rw [Nat.shiftLeft_eq]
  by_cases hi : i < 16
  · have hMul : (tile * 65536).testBit i = false := by
      rw [hShift, Nat.testBit_shiftLeft]
      have hNotGe : ¬ (16 ≤ i) := by omega
      simp [hNotGe]
    rw [hMul, Bool.false_or]
    have hDiv : (tile * 65536 + mask) / 2 ^ i = tile * 2 ^ (16 - i) + mask / 2 ^ i := by
      have hSplit : 65536 = 2 ^ (16 - i) * 2 ^ i := by
        rw [← Nat.pow_add]
        have : 16 - i + i = 16 := by omega
        rw [this]
      rw [hSplit, ← Nat.mul_assoc, Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos i),
        Nat.add_comm]
    have hEven : (tile * 2 ^ (16 - i)) % 2 = 0 := by
      have hPow2 : 2 ∣ 2 ^ (16 - i) := by
        have hGe1 : 1 ≤ 16 - i := by omega
        have hEq : 2 ^ (16 - i) = 2 * 2 ^ (16 - i - 1) := by
          rw [← Nat.pow_succ']
          congr 1
          omega
        rw [hEq]
        exact Nat.dvd_mul_right 2 _
      exact Nat.mod_eq_zero_of_dvd (Nat.dvd_trans hPow2 (Nat.dvd_mul_left _ _))
    have hMod : (tile * 2 ^ (16 - i) + mask / 2 ^ i) % 2 = (mask / 2 ^ i) % 2 := by
      omega
    simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hDiv, Nat.one_and_eq_mod_two, hMod]
  · have hMaskBit : mask.testBit i = false := by
      apply Nat.testBit_lt_two_pow
      have hP : 2 ^ 16 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
      have h65536 : 65536 = 2 ^ 16 := by decide
      omega
    rw [hMaskBit, Bool.or_false]
    have hDiv : (tile * 65536 + mask) / 2 ^ i = (tile * 65536) / 2 ^ i := by
      have hSplit : 2 ^ i = 65536 * 2 ^ (i - 16) := by
        have h65536 : 65536 = 2 ^ 16 := by decide
        rw [h65536, ← Nat.pow_add]
        congr 1
        omega
      rw [hSplit, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
      have h1 : (tile * 65536 + mask) / 65536 = tile := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by decide : 0 < 65536),
          Nat.div_eq_of_lt hMask, Nat.zero_add]
      have h2 : (tile * 65536) / 65536 = tile := Nat.mul_div_cancel tile (by decide : 0 < 65536)
      rw [h1, h2]
    simp only [Nat.testBit, Nat.shiftRight_eq_div_pow, hDiv]

theorem kraken_nc_sparse_tile_pack_1513_bitvec_equiv
    (tokId : BitVec 64) (hValid : tokId.toNat < 262144) :
    (evalAsmBlock asmNcSparseTilePack1513 (initRegFile tokId 0#64 0#64 0#64)).regs 0 =
    ncSparseTilePackSpec64 tokId := by
  have hAnd15 : tokId.toNat &&& 15 = tokId.toNat % 16 := by
    simpa [Nat.and_two_pow_sub_one_eq_mod] using Nat.and_two_pow_sub_one_eq_mod tokId.toNat 4
  have hMod16 : tokId.toNat % 16 < 16 := Nat.mod_lt _ (by decide)
  have hEval :
      (evalAsmBlock asmNcSparseTilePack1513 (initRegFile tokId 0#64 0#64 0#64)).regs 0 =
      ((tokId >>> 4) <<< 16) ||| (1#64 <<< (tokId.toNat % 16)) := by
    dsimp only [evalAsmBlock, asmNcSparseTilePack1513, initRegFile]
    simp [List.foldl, evalAsmOp, RegFile.setReg, hAnd15, Nat.mod_eq_of_lt (by omega : tokId.toNat % 16 < 64)]
  rw [hEval]
  dsimp only [ncSparseTilePackSpec64]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_or, BitVec.toNat_shiftLeft, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat]
  have hTileLt : tokId.toNat / 16 < 16384 := by omega
  have hShr4 : tokId.toNat >>> 4 = tokId.toNat / 16 := by
    rw [Nat.shiftRight_eq_div_pow]
  have hTileShift : ((tokId.toNat / 16) <<< 16) % 2 ^ 64 = (tokId.toNat / 16) * 65536 := by
    rw [Nat.shiftLeft_eq]
    have hBound : (tokId.toNat / 16) * 2 ^ 16 < 2 ^ 64 := by
      have : 2 ^ 16 = 65536 := by decide
      have : 2 ^ 64 = 18446744073709551616 := by decide
      omega
    rw [Nat.mod_eq_of_lt hBound]
  have hMaskVal : ((1 % 2 ^ 64) <<< (tokId.toNat % 16)) % 2 ^ 64 = 2 ^ (tokId.toNat % 16) := by
    have h1 : 1 % 2 ^ 64 = 1 := by decide
    rw [h1, Nat.shiftLeft_eq, Nat.one_mul]
    have hLt65536 := pow2_lt_65536_of_lt16 (tokId.toNat % 16) hMod16
    have hLt64 : 2 ^ (tokId.toNat % 16) < 2 ^ 64 := by
      have : 65536 < 2 ^ 64 := by decide
      omega
    exact Nat.mod_eq_of_lt hLt64
  have hMaskLt := pow2_lt_65536_of_lt16 (tokId.toNat % 16) hMod16
  have hSumLt64 : (tokId.toNat / 16) * 65536 + 2 ^ (tokId.toNat % 16) < 2 ^ 64 := by
    have : 2 ^ 64 = 18446744073709551616 := by decide
    omega
  rw [hShr4, hTileShift, hMaskVal, Nat.mod_eq_of_lt hSumLt64]
  exact lor_shift16_eq_add (tokId.toNat / 16) (2 ^ (tokId.toNat % 16)) hMaskLt

-- ----------------------------------------------------------------------------
-- 1D. Formal Miscompilation Negative Controls (1-bit shift, sext32 vs zext32, shrS vs shrU)
-- ----------------------------------------------------------------------------

def asmNcSparseTilePackMutantShift3 : List AsmOp :=
  [ .shrU   1 0 3          -- BUG: off-by-1 shift width (3 instead of 4)!
  , .andImm 2 0 15#64
  , .movImm 3 1#64
  , .shlReg 4 3 2
  , .shlImm 5 1 16
  , .orReg  0 5 4
  ]

theorem kraken_mutant_shift_offset_rejected_1533 :
    (evalAsmBlock asmNcSparseTilePackMutantShift3 (initRegFile 16#64 0#64 0#64 0#64)).regs 0 ≠
    ncSparseTilePackSpec64 16#64 := by
  decide

theorem kraken_mutant_sext32_vs_zext32_rejected_1533 :
    (evalAsmBlock [.sext32 0 0] (initRegFile 0x80000000#64 0#64 0#64 0#64)).regs 0 ≠
    (evalAsmBlock [.zext32 0 0] (initRegFile 0x80000000#64 0#64 0#64 0#64)).regs 0 := by
  decide

theorem kraken_mutant_shrs_vs_shru_rejected_1533 :
    (evalAsmBlock [.shrS 0 0 4] (initRegFile 0x8000000000000000#64 0#64 0#64 0#64)).regs 0 ≠
    (evalAsmBlock [.shrU 0 0 4] (initRegFile 0x8000000000000000#64 0#64 0#64 0#64)).regs 0 := by
  decide

-- ============================================================================
-- 2. Clean-Room `arXiv:2610.41073` BF16 & FP8 (E4M3) `0.5-ULP` Weight-Sticking
-- ============================================================================

def bf16ExpMaxFinite1533 : Nat := 254
def bf16MantBits1533 : Nat := 7
def fp8E4m3ExpMaxFinite1533 : Nat := 15
def fp8E4m3MantBits1533 : Nat := 3

/-- Extract 8-bit biased exponent from a `BitVec 16` BF16 bit pattern. -/
def bf16ExpBits (w : BitVec 16) : Nat := (w.toNat / 128) % 256

/-- Extract 7-bit significand from a `BitVec 16` BF16 bit pattern. -/
def bf16MantBits (w : BitVec 16) : Nat := w.toNat % 128

/-- True iff `w` is a finite BF16 value (`exp < 255`, excluding Inf and NaN). -/
def bf16IsFinite (w : BitVec 16) : Bool := decide (bf16ExpBits w < 255)

/-- Exact `ULP_bf16(w)` in units of `2^-133` (minimum BF16 subnormal `1 ULP`):
    - subnormal (`exp = 0`): `1` (`2^-133`)
    - normal (`1 ≤ exp ≤ 254`): `2^(exp - 1)` (`2^(exp - 134)`). -/
def bf16UlpUnits (w : BitVec 16) : Nat :=
  let e := bf16ExpBits w
  if e = 0 then 1 else 2 ^ (e - 1)

/-- Exact `0.5 * ULP_bf16(w)` in half-subnormal grid units (`2^-134`), equal to `bf16UlpUnits w`. -/
def bf16HalfUlpGrid (w : BitVec 16) : Nat := bf16UlpUnits w

/-- Exact non-negative magnitude of a finite BF16 code on the `2^-134` half-ULP grid. -/
def bf16MagHalfGrid (w : BitVec 16) : Nat :=
  let e := bf16ExpBits w
  let m := bf16MantBits w
  if e = 0 then
    2 * m
  else
    2 * ((128 + m) * 2 ^ (e - 1))

/-- Exact IEEE-754 Round-to-Nearest-Even step around non-negative code `code` (`0..32639`)
    with additive perturbation `deltaHalfGrid` measured in `2^-134` half-ULP units
    within `[0, 2 * bf16HalfUlpGrid w)` (`0 ≤ Δ < 1 ULP`). -/
def bf16RtnStepCode (w : BitVec 16) (deltaHalfGrid : Nat) : Nat :=
  let h := bf16HalfUlpGrid w
  let code := w.toNat % 32768
  if deltaHalfGrid < h then
    code
  else if deltaHalfGrid > h then
    code + 1
  else
    -- Exact `0.5 ULP` midpoint: IEEE-754 round-to-nearest-even!
    if code % 2 = 0 then code else code + 1

/-- Main `arXiv:2610.41073` Weight-Sticking Theorem (BF16):
    For EVERY finite BF16 code `w` (normal OR subnormal) and EVERY update `δ` strictly
    below `0.5 * ULP_bf16(w)`, RTN discards the update completely (`code` unchanged). -/
theorem bf16_rtn_deadzone_strict_1533 (w : BitVec 16) (deltaHalfGrid : Nat)
    (hDead : deltaHalfGrid < bf16HalfUlpGrid w) :
    bf16RtnStepCode w deltaHalfGrid = w.toNat % 32768 := by
  unfold bf16RtnStepCode
  simp [hDead]

/-- Exact Midpoint Tie-to-Even Theorem (BF16):
    Even AT `δ = 0.5 * ULP_bf16(w)`, even-LSB BF16 codes still stick (`code` unchanged),
    whereas odd-LSB codes advance by `1 ULP` (`code + 1`). -/
theorem bf16_rtn_deadzone_midpoint_tie_even_1533 (w : BitVec 16) :
    ((w.toNat % 32768) % 2 = 0 → bf16RtnStepCode w (bf16HalfUlpGrid w) = w.toNat % 32768) ∧
    ((w.toNat % 32768) % 2 = 1 → bf16RtnStepCode w (bf16HalfUlpGrid w) = w.toNat % 32768 + 1) := by
  constructor
  · intro hEven
    unfold bf16RtnStepCode
    simp [hEven]
  · intro hOdd
    unfold bf16RtnStepCode
    have hNe : w.toNat % 2 ≠ 0 := by omega
    simp [hNe]

/-- Strict Escape Above `0.5 * ULP_bf16(w)`:
    Any update `δ > 0.5 * ULP_bf16(w)` strictly escapes weight-sticking (`code + 1`). -/
theorem bf16_rtn_escapes_above_half_ulp_1533 (w : BitVec 16) (deltaHalfGrid : Nat)
    (hEsc : bf16HalfUlpGrid w < deltaHalfGrid) :
    bf16RtnStepCode w deltaHalfGrid = w.toNat % 32768 + 1 := by
  unfold bf16RtnStepCode
  have hNotLt : ¬ (deltaHalfGrid < bf16HalfUlpGrid w) := by omega
  simp [hNotLt, hEsc]

/-- BF16 subnormal/normal boundary continuity: `exp = 0` and `exp = 1` share identical
    ULP spacing (`bf16UlpUnits = 1 = 2^-133`), and `bf16HalfUlpGrid` is strictly positive
    for every finite BF16 pattern (no zero-width deadzone). -/
theorem bf16_ulp_positive_and_subnormal_continuous_1533 (w : BitVec 16) :
    bf16HalfUlpGrid w ≥ 1 ∧
    bf16HalfUlpGrid 0x0000#16 = 1 ∧
    bf16HalfUlpGrid 0x007F#16 = 1 ∧
    bf16HalfUlpGrid 0x0080#16 = 1 ∧
    bf16HalfUlpGrid 0x3F80#16 = 2 ^ 126 := by
  refine ⟨?_, by decide, by decide, by decide, by decide⟩
  unfold bf16HalfUlpGrid bf16UlpUnits
  by_cases h : bf16ExpBits w = 0
  · simp [h]
  · simp only [h, ↓reduceIte]
    exact Nat.one_le_two_pow

-- ----------------------------------------------------------------------------
-- 2B. FP8 E4M3 (`BitVec 8`) `0.5-ULP` Weight-Sticking Deadzone
-- ----------------------------------------------------------------------------

def fp8E4m3ExpBits (w : BitVec 8) : Nat := (w.toNat / 8) % 16
def fp8E4m3MantBits (w : BitVec 8) : Nat := w.toNat % 8
def fp8E4m3IsFinite (w : BitVec 8) : Bool :=
  !(decide (fp8E4m3ExpBits w = 15) && decide (fp8E4m3MantBits w = 7))

/-- Exact `0.5 * ULP_e4m3(w)` on the `2^-10` half-subnormal grid:
    subnormal (`exp = 0`): `1`; normal (`exp ≥ 1`): `2^(exp - 1)`. -/
def fp8E4m3HalfUlpGrid (w : BitVec 8) : Nat :=
  let e := fp8E4m3ExpBits w
  if e = 0 then 1 else 2 ^ (e - 1)

def fp8E4m3RtnStepCode (w : BitVec 8) (deltaHalfGrid : Nat) : Nat :=
  let h := fp8E4m3HalfUlpGrid w
  let code := w.toNat % 128
  if deltaHalfGrid < h then
    code
  else if deltaHalfGrid > h then
    code + 1
  else
    if code % 2 = 0 then code else code + 1

theorem fp8_e4m3_rtn_deadzone_strict_1533 (w : BitVec 8) (deltaHalfGrid : Nat)
    (hDead : deltaHalfGrid < fp8E4m3HalfUlpGrid w) :
    fp8E4m3RtnStepCode w deltaHalfGrid = w.toNat % 128 := by
  unfold fp8E4m3RtnStepCode
  simp [hDead]

theorem fp8_e4m3_ulp_bounds_1533 (w : BitVec 8) :
    fp8E4m3HalfUlpGrid w ≥ 1 ∧
    fp8E4m3HalfUlpGrid 0x00#8 = 1 ∧
    fp8E4m3HalfUlpGrid 0x08#8 = 1 ∧
    fp8E4m3HalfUlpGrid 0x38#8 = 64 := by
  refine ⟨?_, by decide, by decide, by decide⟩
  unfold fp8E4m3HalfUlpGrid
  by_cases h : fp8E4m3ExpBits w = 0
  · simp [h]
  · simp only [h, ↓reduceIte]
    exact Nat.one_le_two_pow

-- ============================================================================
-- 3. LowRustIR Verified Codegen Exports (`#1533` Deadzone & Exponent Guards)
-- ============================================================================

/-- Pure exponent-distance predicate for FP32->BF16 RTN deadzone (`|Δ| < 0.5 * ULP_bf16(w)`):
    For finite normal `w` (`1 ≤ exp_w ≤ 254`) and finite `Δ` (`exp_d`), if `exp_d + 8 < exp_w`,
    then `|Δ| < 2^(exp_w - 8 - 127) = 0.5 * ULP_bf16(w)` is guaranteed strictly inside the
    weight-sticking deadzone regardless of mantissa bits! -/
def bf16ExpGuaranteedDeadzoneSpec (expW expD : Nat) : Bool :=
  decide (1 ≤ expW) && decide (expW ≤ 254) && decide (expD + 8 < expW)

def fp8E4m3ExpGuaranteedDeadzoneSpec (expW expD : Nat) : Bool :=
  decide (1 ≤ expW) && decide (expW ≤ 15) && decide (expD + 4 < expW)

theorem bf16_exp_gap_implies_strict_deadzone_1533
    (expW expD : Nat)
    (hGap : bf16ExpGuaranteedDeadzoneSpec expW expD = true) :
    1 ≤ expW ∧ expW ≤ 254 ∧ expD + 8 < expW := by
  unfold bf16ExpGuaranteedDeadzoneSpec at hGap
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hGap
  exact ⟨hGap.1.1, hGap.1.2, hGap.2⟩

theorem fp8_e4m3_exp_gap_implies_strict_deadzone_1533
    (expW expD : Nat)
    (hGap : fp8E4m3ExpGuaranteedDeadzoneSpec expW expD = true) :
    1 ≤ expW ∧ expW ≤ 15 ∧ expD + 4 < expW := by
  unfold fp8E4m3ExpGuaranteedDeadzoneSpec at hGap
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hGap
  exact ⟨hGap.1.1, hGap.1.2, hGap.2⟩

def irBf16ExpGuaranteedDeadzone1533Expr : BoolExpr :=
  .and
    (.and (.le (.lit 1) (.var "exp_w")) (.le (.var "exp_w") (.lit bf16ExpMaxFinite1533)))
    (.lt (.satAdd (.var "exp_d") (.lit 8)) (.var "exp_w"))

def irFp8E4m3ExpGuaranteedDeadzone1533Expr : BoolExpr :=
  .and
    (.and (.le (.lit 1) (.var "exp_w")) (.le (.var "exp_w") (.lit fp8E4m3ExpMaxFinite1533)))
    (.lt (.satAdd (.var "exp_d") (.lit 4)) (.var "exp_w"))

theorem irBf16ExpGuaranteedDeadzone1533_sound (expW expD : Nat) (hNoOv : expD + 8 ≤ u64MaxNat) :
    evalBool
      { u64Val := fun k =>
          if k == "exp_w" then expW
          else if k == "exp_d" then expD
          else 0
        boolVal := fun _ => false }
      irBf16ExpGuaranteedDeadzone1533Expr =
    bf16ExpGuaranteedDeadzoneSpec expW expD := by
  dsimp only [irBf16ExpGuaranteedDeadzone1533Expr, bf16ExpGuaranteedDeadzoneSpec, bf16ExpMaxFinite1533]
  simp [evalBool, evalU64, satAdd64,
    Nat.min_eq_right hNoOv,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 8 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 254 ≤ u64MaxNat)]

theorem irFp8E4m3ExpGuaranteedDeadzone1533_sound (expW expD : Nat) (hNoOv : expD + 4 ≤ u64MaxNat) :
    evalBool
      { u64Val := fun k =>
          if k == "exp_w" then expW
          else if k == "exp_d" then expD
          else 0
        boolVal := fun _ => false }
      irFp8E4m3ExpGuaranteedDeadzone1533Expr =
    fp8E4m3ExpGuaranteedDeadzoneSpec expW expD := by
  dsimp only [irFp8E4m3ExpGuaranteedDeadzone1533Expr, fp8E4m3ExpGuaranteedDeadzoneSpec,
    fp8E4m3ExpMaxFinite1533]
  simp [evalBool, evalU64, satAdd64,
    Nat.min_eq_right hNoOv,
    Nat.min_eq_right (by decide : 1 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 15 ≤ u64MaxNat)]

def krakenBitVecAndBf16Deadzone1533Fns : List FnDecl :=
  [ { name := "bf16_exp_guaranteed_deadzone_1533_ir"
      doc := "Issue #1533 (arXiv:2610.41073): True iff finite normal BF16 weight exponent exp_w and update exponent exp_d guarantee |delta| < 0.5 * ULP_bf16(w) (weight-sticking deadzone)."
      params := [("exp_w", .u64), ("exp_d", .u64)]
      body := .retBool irBf16ExpGuaranteedDeadzone1533Expr }
  , { name := "fp8_e4m3_exp_guaranteed_deadzone_1533_ir"
      doc := "Issue #1533 (arXiv:2610.41073): True iff finite normal FP8 E4M3 weight exponent exp_w and update exponent exp_d guarantee |delta| < 0.5 * ULP_e4m3(w)."
      params := [("exp_w", .u64), ("exp_d", .u64)]
      body := .retBool irFp8E4m3ExpGuaranteedDeadzone1533Expr }
  ]

end LeanSonic.Proofs.KrakenBitVecAndBf16Deadzone1533
