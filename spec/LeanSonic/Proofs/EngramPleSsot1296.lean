/-
  LeanSonic — Host Engram / PLE Quantization, Tile Layout, Placement Policy &
  SSD Dispatch SSOT (`#1296`, Self-SSOT % Audit #13)
  ===========================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms)
  backing `ple_quant.rs`, `qwen38_engram_tile.rs`, `qwen38_engram.rs`, and
  `engram_ssd.rs` via `generated_spec.rs` and `LowRustIR`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.EngramPleSsot1296

open LeanSonic.Core.LowRustIR

def thpPageBytes1296 : Nat := 2097152
def sectorBytes4K1296 : Nat := 4096
def roundUp2M1296 (n : Nat) : Nat := ((n + 2097152 - 1) / 2097152) * 2097152
def ioUringUserData1296 (gen slot missIdx : Nat) : Nat :=
  gen * 4294967296 + slot * 65536 + missIdx

-- ============================================================================
-- 1. SSOT Constants for `ple_quant.rs`, `qwen38_engram_tile.rs`,
--    `qwen38_engram.rs`, and `engram_ssd.rs`
-- ============================================================================

def pleQ4Group1296 : Nat := 32
def pleQ4BlockBytes1296 : Nat := 18
def pleRowDim1296 : Nat := 128
def pleQ4RowBlocks1296 : Nat := 4
def pleQ4RowBytes1296 : Nat := 72
def pleIq4NlLutLen1296 : Nat := 16
def pleIq4NlQuantLutLen1296 : Nat := 256
def pleStreamChunkRows1296 : Nat := 32768
def pleMaxWorkers1296 : Nat := 16

def engramTileHeaderBytes1296 : Nat := 16
def engramTileRowsPerTile1296 : Nat := 4
def engramTileMaxDictEntries1296 : Nat := 1024
def engramTileBytes1296 : Nat := 370
def engramTileWeightBytes1296 : Nat := 320
def engramTileRowWeightBytes1296 : Nat := 80
def engramTilePlaneBytes1296 : Nat := 25
def engramTileParamsPerRow1296 : Nat := 5
def engramTileIndexBits1296 : Nat := 10
def engramTileIndexMask1296 : Nat := 1023

def engramAutoHeadroomDefault1296 : Nat := 6 * 1024 * 1024 * 1024
def engramAutoVramReserveDefault1296 : Nat := 3584 * 1024 * 1024
def engramPleBatchRingSlots1296 : Nat := 256
def engramDirectIoCacheDefaultBytes1296 : Nat := 256 * 1024 * 1024
def engramCompact16PleBytes1296 : Nat := 16 * 112
def engram2BitGroupElems1296 : Nat := 32
def engram2BitGroupBytes1296 : Nat := 10
def engramDoubleBufSlots1296 : Nat := 2
def engramIoUringSlotBytes1296 : Nat := 2 * sectorBytes4K1296

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

def pleQ4RowBytesSpec1296 (dim : Nat) : Nat :=
  LeanSonic.Core.HardwareAxioms.satMul64 (dim / 32) 18

def pleQ4NibbleValidSpec1296 (nib : Nat) : Bool :=
  decide (nib < 16)

def pleThpAlignUpSpec1296 (len : Nat) : Nat :=
  if len == 0 then 0
  else LeanSonic.Core.HardwareAxioms.satMul64
    (LeanSonic.Core.HardwareAxioms.ceilDivTotal len 2097152) 2097152

def pleStreamChunkRowsSpec1296 (remRows maxChunkRows : Nat) : Nat :=
  Nat.min remRows (Nat.max maxChunkRows 1)

def pleStreamWorkersSpec1296 (requested numShards : Nat) : Nat :=
  Nat.min (Nat.min (Nat.max requested 1) 16) (Nat.max numShards 1)

def engramTileHeaderValidSpec1296 (rows expected scales biases dataLen : Nat) : Bool :=
  let scaleEnd := LeanSonic.Core.HardwareAxioms.satAdd64 16 (LeanSonic.Core.HardwareAxioms.satMul64 2 scales)
  let biasEnd := LeanSonic.Core.HardwareAxioms.satAdd64 scaleEnd (LeanSonic.Core.HardwareAxioms.satMul64 2 biases)
  let tileBytes := LeanSonic.Core.HardwareAxioms.satMul64 (rows / 4) 370
  let totalLen := LeanSonic.Core.HardwareAxioms.satAdd64 biasEnd tileBytes
  decide (rows = expected) &&
  decide (0 < rows) &&
  decide (rows % 4 = 0) &&
  decide (1 ≤ scales) && decide (scales ≤ 1024) &&
  decide (1 ≤ biases) && decide (biases ≤ 1024) &&
  decide (totalLen = dataLen)

def engramTileIndexSpec1296 (row : Nat) : Nat := row / 4
def engramTileSlotSpec1296 (row : Nat) : Nat := row % 4

def engramTileParamBitOffsetSpec1296 (slot idx : Nat) : Nat :=
  LeanSonic.Core.HardwareAxioms.satMul64
    (LeanSonic.Core.HardwareAxioms.satAdd64
      (LeanSonic.Core.HardwareAxioms.satMul64 slot 5) idx) 10

/-- Auto policy code: `2 = Pinned`, `1 = Vram`, `0 = Mapped`. -/
def engramPolicySelectAutoSpec1296
    (memAvail headroom engramBytes freeVram vramReserve : Nat) : Nat :=
  let usableRam := memAvail - headroom
  if engramBytes ≤ usableRam then 2
  else
    let usableVram := freeVram - vramReserve
    if engramBytes ≤ usableVram then 1 else 0

def engramDoubleBufNextSlotSpec1296 (gpuSlot : Nat) : Nat :=
  (LeanSonic.Core.HardwareAxioms.satAdd64 gpuSlot 1) % 2

def engramCacheShouldEvictSpec1296 (residentRows maxRows : Nat) : Bool :=
  decide (maxRows ≤ residentRows)

def engram2BitPackedRowBytesSpec1296 (dim : Nat) : Nat :=
  LeanSonic.Core.HardwareAxioms.satMul64
    (LeanSonic.Core.HardwareAxioms.ceilDivTotal dim 32) 10

/-- SSD verify gather dispatch mode: `0 = Sync`, `1 = WindowParallel`, `2 = IoUring`.
    `reqMode`: `3 = IoUring` requested, otherwise `WindowParallel`. -/
def engramSsdDispatchModeSpec1296
    (reqIoUring : Bool) (uniqueMisses threshold workers : Nat)
    (allOdirect uringEnabled : Bool) : Nat :=
  if uniqueMisses < threshold || workers ≤ 1 then 0
  else if reqIoUring && allOdirect && uringEnabled then 2
  else 1

-- ============================================================================
-- 3. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irPleQ4RowBytes1296 : U64Expr :=
  .satMul (.div (.var "dim") (.lit 32)) (.lit 18)

def irPleQ4NibbleValid1296 : BoolExpr :=
  .lt (.var "nib") (.lit 16)

def irPleThpAlignUp1296 : U64Expr :=
  .ite (.eq (.var "len") (.lit 0))
    (.lit 0)
    (.satMul (.ceilDiv (.var "len") (.lit 2097152)) (.lit 2097152))

def irPleStreamChunkRows1296 : U64Expr :=
  .min (.var "rem_rows") (.max (.var "max_chunk_rows") (.lit 1))

def irPleStreamWorkers1296 : U64Expr :=
  .min (.min (.max (.var "requested") (.lit 1)) (.lit 16))
       (.max (.var "num_shards") (.lit 1))

def irEngramTileHeaderValid1296 : BoolExpr :=
  .letU64 "scale_end" (.satAdd (.lit 16) (.satMul (.lit 2) (.var "scales")))
    (.letU64 "bias_end" (.satAdd (.var "scale_end") (.satMul (.lit 2) (.var "biases")))
      (.letU64 "tile_bytes" (.satMul (.div (.var "rows") (.lit 4)) (.lit 370))
        (.letU64 "total_len" (.satAdd (.var "bias_end") (.var "tile_bytes"))
          (.and (.eq (.var "rows") (.var "expected"))
            (.and (.lt (.lit 0) (.var "rows"))
              (.and (.eq (.mod (.var "rows") (.lit 4)) (.lit 0))
                (.and (.le (.lit 1) (.var "scales"))
                  (.and (.le (.var "scales") (.lit 1024))
                    (.and (.le (.lit 1) (.var "biases"))
                      (.and (.le (.var "biases") (.lit 1024))
                        (.eq (.var "total_len") (.var "data_len"))))))))))))

def irEngramTileIndex1296 : U64Expr := .div (.var "row") (.lit 4)
def irEngramTileSlot1296 : U64Expr := .mod (.var "row") (.lit 4)

def irEngramTileParamBitOffset1296 : U64Expr :=
  .satMul (.satAdd (.satMul (.var "slot") (.lit 5)) (.var "idx")) (.lit 10)

def irEngramPolicySelectAuto1296 : U64Expr :=
  .letU64 "usable_ram" (.satSub (.var "mem_avail") (.var "headroom"))
    (.ite (.le (.var "engram_bytes") (.var "usable_ram"))
      (.lit 2)
      (.letU64 "usable_vram" (.satSub (.var "free_vram") (.var "vram_reserve"))
        (.ite (.le (.var "engram_bytes") (.var "usable_vram")) (.lit 1) (.lit 0))))

def irEngramDoubleBufNextSlot1296 : U64Expr :=
  .mod (.satAdd (.var "gpu_slot") (.lit 1)) (.lit 2)

def irEngramCacheShouldEvict1296 : BoolExpr :=
  .le (.var "max_rows") (.var "resident_rows")

def irEngram2BitPackedRowBytes1296 : U64Expr :=
  .satMul (.ceilDiv (.var "dim") (.lit 32)) (.lit 10)

def irEngramSsdDispatchMode1296 : U64Expr :=
  .ite (.or (.lt (.var "unique_misses") (.var "threshold")) (.le (.var "workers") (.lit 1)))
    (.lit 0)
    (.ite (.and (.and (.var "req_iouring") (.var "all_odirect")) (.var "uring_enabled"))
      (.lit 2)
      (.lit 1))

def engramPleSsot1296Fns : List FnDecl :=
  [ { name := "ple_q4_row_bytes_1296_ir"
      doc := "SSOT #1296: 4-bit PLE compressed row bytes `(dim / 32) * 18` (`ple_quant.rs`)."
      params := [("dim", .u64)]
      body := .retU64 irPleQ4RowBytes1296 }
  , { name := "ple_q4_nibble_index_valid_1296_ir"
      doc := "SSOT #1296: 4-bit nibble index bounds check `nib < 16` (`ple_quant.rs`)."
      params := [("nib", .u64)]
      body := .retBool irPleQ4NibbleValid1296 }
  , { name := "ple_thp_align_up_1296_ir"
      doc := "SSOT #1296: overflow-safe 2 MiB THP page round-up (`ple_quant.rs`, `qwen38_engram.rs`)."
      params := [("len", .u64)]
      body := .retU64 irPleThpAlignUp1296 }
  , { name := "ple_stream_chunk_rows_1296_ir"
      doc := "SSOT #1296: bounded streaming chunk rows `min(rem_rows, max(max_chunk_rows, 1))` (`ple_quant.rs`)."
      params := [("rem_rows", .u64), ("max_chunk_rows", .u64)]
      body := .retU64 irPleStreamChunkRows1296 }
  , { name := "ple_stream_workers_1296_ir"
      doc := "SSOT #1296: bounded PLE streaming worker count `min(clamp(req, 1, 16), max(shards, 1))`."
      params := [("requested", .u64), ("num_shards", .u64)]
      body := .retU64 irPleStreamWorkers1296 }
  , { name := "engram_tile_header_valid_1296_ir"
      doc := "SSOT #1296: fail-closed Q38TILE4 header dimension & exact byte-length validation (`qwen38_engram_tile.rs`)."
      params := [("rows", .u64), ("expected", .u64), ("scales", .u64), ("biases", .u64), ("data_len", .u64)]
      body := .retBool irEngramTileHeaderValid1296 }
  , { name := "engram_tile_index_of_row_1296_ir"
      doc := "SSOT #1296: Q38TILE4 tile index `row / 4` (`qwen38_engram_tile.rs`)."
      params := [("row", .u64)]
      body := .retU64 irEngramTileIndex1296 }
  , { name := "engram_tile_slot_of_row_1296_ir"
      doc := "SSOT #1296: Q38TILE4 intra-tile slot `row % 4` (`qwen38_engram_tile.rs`)."
      params := [("row", .u64)]
      body := .retU64 irEngramTileSlot1296 }
  , { name := "engram_tile_param_bit_offset_1296_ir"
      doc := "SSOT #1296: Q38TILE4 10-bit dictionary index bit offset `(slot * 5 + idx) * 10`."
      params := [("slot", .u64), ("idx", .u64)]
      body := .retU64 irEngramTileParamBitOffset1296 }
  , { name := "engram_policy_select_auto_1296_ir"
      doc := "SSOT #1296: tiered Engram placement auto-selector (`2=Pinned, 1=Vram, 0=Mapped`, `qwen38_engram.rs`)."
      params := [("mem_avail", .u64), ("headroom", .u64), ("engram_bytes", .u64), ("free_vram", .u64), ("vram_reserve", .u64)]
      body := .retU64 irEngramPolicySelectAuto1296 }
  , { name := "engram_double_buf_next_slot_1296_ir"
      doc := "SSOT #1296: exclusive double-buffer host prefetch slot `(gpu_slot + 1) % 2` (`qwen38_engram.rs`)."
      params := [("gpu_slot", .u64)]
      body := .retU64 irEngramDoubleBufNextSlot1296 }
  , { name := "engram_cache_should_evict_1296_ir"
      doc := "SSOT #1296: bounded Direct-I/O LRU cache eviction predicate `resident_rows >= max_rows`."
      params := [("resident_rows", .u64), ("max_rows", .u64)]
      body := .retBool irEngramCacheShouldEvict1296 }
  , { name := "engram_2bit_packed_row_bytes_1296_ir"
      doc := "SSOT #1296: 2-bit PLE packed row bytes `ceil(dim / 32) * 10` (`qwen38_engram.rs`)."
      params := [("dim", .u64)]
      body := .retU64 irEngram2BitPackedRowBytes1296 }
  , { name := "engram_ssd_dispatch_mode_1296_ir"
      doc := "SSOT #1296: deterministic Engram SSD verify dispatch (`0=Sync, 1=WindowParallel, 2=IoUring`, `engram_ssd.rs`)."
      params := [("req_iouring", .bool), ("unique_misses", .u64), ("threshold", .u64), ("workers", .u64), ("all_odirect", .bool), ("uring_enabled", .bool)]
      body := .retU64 irEngramSsdDispatchMode1296 }
  ]

-- ============================================================================
-- 4. Constructive Formal Proofs (`0 sorry`, `0` custom axioms)
-- ============================================================================

/-- **PLE 4-Bit Row Size & Nibble Bounds (`#1296`)**:
    `pleQ4RowBytesSpec1296 128 = 72`, and every byte's low/high nibble passes `pleQ4NibbleValidSpec1296`. -/
theorem ple_q4_row_bytes_and_nibble_safe_1296 (byte : Nat) (hByte : byte < 256) :
    pleQ4RowBytesSpec1296 pleRowDim1296 = pleQ4RowBytes1296 ∧
    pleQ4NibbleValidSpec1296 (byte % 16) = true ∧
    pleQ4NibbleValidSpec1296 (byte / 16) = true := by
  refine ⟨by decide, ?_, ?_⟩
  · unfold pleQ4NibbleValidSpec1296; simp only [decide_eq_true_eq]; omega
  · unfold pleQ4NibbleValidSpec1296; simp only [decide_eq_true_eq]; omega

/-- **2 MiB THP Round-Up Monotonicity & Upper-Slack Bound (`#1296`)**:
    When `b` does not saturate `u64` (`roundUp2M b ≤ u64MaxNat`), `pleThpAlignUpSpec1296` matches
    `roundUp2M`, is an exact `2 MiB` multiple, satisfies `a ≤ aligned < a + 2 MiB`, and is monotone. -/
theorem ple_thp_align_up_monotone_and_bounded_1296
    (a b : Nat) (hab : a ≤ b)
    (hNoSat : roundUp2M1296 b ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    a ≤ pleThpAlignUpSpec1296 a ∧
    pleThpAlignUpSpec1296 a % 2097152 = 0 ∧
    pleThpAlignUpSpec1296 a < a + 2097152 ∧
    pleThpAlignUpSpec1296 a ≤ pleThpAlignUpSpec1296 b := by
  have hMonoR : roundUp2M1296 a ≤ roundUp2M1296 b := by
    unfold roundUp2M1296
    exact Nat.mul_le_mul_right _ (Nat.div_le_div_right (Nat.sub_le_sub_right (Nat.add_le_add_right hab _) _))
  have hEq : ∀ n, roundUp2M1296 n ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat →
      pleThpAlignUpSpec1296 n = if n = 0 then 0 else roundUp2M1296 n := by
    intro n hn
    unfold pleThpAlignUpSpec1296 roundUp2M1296
      LeanSonic.Core.HardwareAxioms.satMul64 LeanSonic.Core.HardwareAxioms.ceilDivTotal at *
    by_cases h0 : n = 0
    · simp [h0]
    · have hNe : (2097152 : Nat) ≠ 0 := Nat.succ_ne_zero _
      simp only [h0, hNe, beq_iff_eq, ↓reduceIte]
      exact Nat.min_eq_right hn
  rw [hEq a (Nat.le_trans hMonoR hNoSat), hEq b hNoSat]
  by_cases ha : a = 0
  · subst ha
    refine ⟨Nat.zero_le _, by decide, by decide, Nat.zero_le _⟩
  · have hb0 : b ≠ 0 := fun hb => ha (Nat.le_zero.mp (hb ▸ hab))
    simp only [ha, hb0, ↓reduceIte]
    have hGe : a ≤ roundUp2M1296 a := by
      unfold roundUp2M1296
      have hMod : (a + 2097152 - 1) % 2097152 < 2097152 := Nat.mod_lt _ (Nat.succ_pos _)
      have hDivMod := Nat.div_add_mod (a + 2097152 - 1) 2097152
      rw [Nat.mul_comm] at hDivMod
      omega
    have hMod0 : roundUp2M1296 a % 2097152 = 0 := by
      unfold roundUp2M1296
      exact Nat.mul_mod_left _ _
    have hLt : roundUp2M1296 a < a + 2097152 := by
      unfold roundUp2M1296
      have hDiv : (a + 2097152 - 1) / 2097152 * 2097152 ≤ a + 2097152 - 1 :=
        Nat.div_mul_le_self _ _
      exact Nat.lt_of_le_of_lt hDiv (Nat.sub_lt (Nat.add_pos_right _ (Nat.succ_pos _)) (Nat.succ_pos _))
    exact ⟨hGe, hMod0, hLt, hMonoR⟩

/-- **PLE Streaming Chunk Progress & Worker Peak RAM Bound (`#1296`)**:
    When `remRows > 0`, `pleStreamChunkRowsSpec1296` strictly advances (`1 ≤ cnt ≤ remRows`),
    and `pleStreamWorkersSpec1296 ≤ 16` preserves the `128 MiB` scratch RAM ceiling. -/
theorem ple_stream_chunk_progress_and_peak_bound_1296
    (remRows maxChunkRows requested numShards totalRows : Nat)
    (hRem : 0 < remRows) :
    let cnt := pleStreamChunkRowsSpec1296 remRows maxChunkRows
    let w := pleStreamWorkersSpec1296 requested numShards
    1 ≤ cnt ∧ cnt ≤ remRows ∧ 1 ≤ w ∧ w ≤ 16 ∧
    totalRows * 72 + w * (32768 * 256) ≤ totalRows * 72 + 134217728 := by
  unfold pleStreamChunkRowsSpec1296 pleStreamWorkersSpec1296
  dsimp only
  have hw : Nat.min (Nat.min (Nat.max requested 1) 16) (Nat.max numShards 1) ≤ 16 :=
    Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _)
  have hw1 : 1 ≤ Nat.min (Nat.min (Nat.max requested 1) 16) (Nat.max numShards 1) := by
    apply Nat.le_min.mpr
    constructor
    · apply Nat.le_min.mpr; exact ⟨Nat.le_max_right _ _, by decide⟩
    · exact Nat.le_max_right _ _
  have hc1 : 1 ≤ Nat.min remRows (Nat.max maxChunkRows 1) := by
    apply Nat.le_min.mpr; exact ⟨hRem, Nat.le_max_right _ _⟩
  have hcle : Nat.min remRows (Nat.max maxChunkRows 1) ≤ remRows := Nat.min_le_left _ _
  refine ⟨hc1, hcle, hw1, hw, ?_⟩
  omega

/-- **Q38TILE4 Tile Coordinate Bijection & 10-Bit Plane Bounds (`#1296`)**:
    1. `(tile_index, tile_slot)` bijectively reconstructs `row = tile * 4 + slot` with `slot < 4`.
    2. Every `(slot < 4, idx < 5)` 10-bit parameter access reads `[off, off + 1]` strictly inside
       the `25 B` plane (`off + 1 < 25`) with bit shift `bit % 8 ≤ 6`, so 10 bits fit inside `u16`.
    3. `320 + 25 + 25 = 370` (exact tile byte budget). -/
theorem engram_tile_bijection_and_bit_bounds_1296
    (row slot idx : Nat) (hSlot : slot < 4) (hIdx : idx < 5) :
    engramTileIndexSpec1296 row * 4 + engramTileSlotSpec1296 row = row ∧
    engramTileSlotSpec1296 row < 4 ∧
    engramTileParamBitOffsetSpec1296 slot idx / 8 + 1 < 25 ∧
    engramTileParamBitOffsetSpec1296 slot idx % 8 + 10 ≤ 16 ∧
    engramTileWeightBytes1296 + 2 * engramTilePlaneBytes1296 = engramTileBytes1296 := by
  unfold engramTileIndexSpec1296 engramTileSlotSpec1296 engramTileParamBitOffsetSpec1296
    engramTileWeightBytes1296 engramTilePlaneBytes1296 engramTileBytes1296
    LeanSonic.Core.HardwareAxioms.satMul64 LeanSonic.Core.HardwareAxioms.satAdd64
    LeanSonic.Core.HardwareAxioms.u64MaxNat
  refine ⟨by omega, by omega, ?_, ?_, by decide⟩
  · have h1 : Nat.min 18446744073709551615 (slot * 5) = slot * 5 := Nat.min_eq_right (by omega)
    rw [h1]
    have h2 : Nat.min 18446744073709551615 (slot * 5 + idx) = slot * 5 + idx := Nat.min_eq_right (by omega)
    rw [h2]
    have h3 : Nat.min 18446744073709551615 ((slot * 5 + idx) * 10) = (slot * 5 + idx) * 10 := Nat.min_eq_right (by omega)
    rw [h3]
    omega
  · have h1 : Nat.min 18446744073709551615 (slot * 5) = slot * 5 := Nat.min_eq_right (by omega)
    rw [h1]
    have h2 : Nat.min 18446744073709551615 (slot * 5 + idx) = slot * 5 + idx := Nat.min_eq_right (by omega)
    rw [h2]
    have h3 : Nat.min 18446744073709551615 ((slot * 5 + idx) * 10) = (slot * 5 + idx) * 10 := Nat.min_eq_right (by omega)
    rw [h3]
    omega

/-- **Engram Auto Policy Exhaustiveness & Double-Buffer Exclusivity (`#1296`)**:
    1. `engramPolicySelectAutoSpec1296` returns a valid code `≤ 2` and falls back to `0` (`Mapped`)
       whenever both usable RAM and usable VRAM are strictly smaller than `engramBytes`.
    2. For `gpuSlot < 2`, `engramDoubleBufNextSlotSpec1296 gpuSlot ≠ gpuSlot` and `< 2`. -/
theorem engram_policy_and_double_buf_1296
    (memAvail headroom engramBytes freeVram vramReserve gpuSlot : Nat)
    (hSlot : gpuSlot < 2) :
    engramPolicySelectAutoSpec1296 memAvail headroom engramBytes freeVram vramReserve ≤ 2 ∧
    (0 < engramBytes ∧ memAvail < headroom + engramBytes ∧ freeVram < vramReserve + engramBytes →
      engramPolicySelectAutoSpec1296 memAvail headroom engramBytes freeVram vramReserve = 0) ∧
    engramDoubleBufNextSlotSpec1296 gpuSlot ≠ gpuSlot ∧
    engramDoubleBufNextSlotSpec1296 gpuSlot < 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold engramPolicySelectAutoSpec1296
    by_cases h1 : engramBytes ≤ memAvail - headroom <;>
    by_cases h2 : engramBytes ≤ freeVram - vramReserve <;>
    simp [h1, h2]
  · intro ⟨hPos, hRam, hVram⟩
    unfold engramPolicySelectAutoSpec1296
    have h1 : ¬ engramBytes ≤ memAvail - headroom := by omega
    have h2 : ¬ engramBytes ≤ freeVram - vramReserve := by omega
    simp [h1, h2]
  · unfold engramDoubleBufNextSlotSpec1296
      LeanSonic.Core.HardwareAxioms.satAdd64 LeanSonic.Core.HardwareAxioms.u64MaxNat
    have hMin : Nat.min 18446744073709551615 (gpuSlot + 1) = gpuSlot + 1 := Nat.min_eq_right (by omega)
    rw [hMin]; omega
  · unfold engramDoubleBufNextSlotSpec1296; omega

/-- **64-bit `io_uring` `user_data` Cookie Full Round-Trip Bijection (`#1296`)**:
    Encoding `(gen < 2^32, slot < 2^16, missIdx < 2^16)` and decoding recovers `(gen, slot, missIdx)` exactly. -/
theorem engram_iouring_user_data_roundtrip_1296
    (gen slot missIdx : Nat)
    (_hGen : gen < 4294967296) (hSlot : slot < 65536) (hMiss : missIdx < 65536) :
    let c := ioUringUserData1296 gen slot missIdx
    c / 4294967296 = gen ∧
    (c / 65536) % 65536 = slot ∧
    c % 65536 = missIdx := by
  unfold ioUringUserData1296
  dsimp only
  refine ⟨by omega, by omega, by omega⟩

/-- **Deterministic Engram SSD Verify Dispatch Invariant (`#1296`)**:
    1. Below threshold or with `≤ 1` worker, dispatch ALWAYS selects `0` (`Sync`).
    2. `2` (`IoUring`) is selected ONLY when `reqIoUring ∧ allOdirect ∧ uringEnabled` and above threshold.
    3. Result is always in `{0, 1, 2}`. -/
theorem engram_ssd_dispatch_deterministic_1296
    (reqIoUring allOdirect uringEnabled : Bool)
    (uniqueMisses threshold workers : Nat) :
    let m := engramSsdDispatchModeSpec1296 reqIoUring uniqueMisses threshold workers allOdirect uringEnabled
    m ≤ 2 ∧
    (uniqueMisses < threshold ∨ workers ≤ 1 → m = 0) ∧
    (allOdirect = false ∨ uringEnabled = false → m ≠ 2) := by
  unfold engramSsdDispatchModeSpec1296
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · split
    · omega
    · split <;> omega
  · intro h
    rcases h with hLt | hW
    · simp [hLt]
    · simp [hW]
  · intro h
    rcases h with hOd | hUr
    · split <;> simp [hOd]
    · split <;> simp [hUr]

/-- **LowRustIR Evaluation Soundness for all 14 `#1296` Functions**: -/
theorem ir_engram_ple_ssot_1296_exact
    (dim nib len remRows maxChunkRows requested numShards rows expected scales biases dataLen
     row slot idx memAvail headroom engramBytes freeVram vramReserve gpuSlot residentRows
     maxRows uniqueMisses threshold workers : Nat)
    (reqIoUring allOdirect uringEnabled : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "dim" => dim | "nib" => nib | "len" => len
          | "rem_rows" => remRows | "max_chunk_rows" => maxChunkRows
          | "requested" => requested | "num_shards" => numShards
          | "rows" => rows | "expected" => expected | "scales" => scales
          | "biases" => biases | "data_len" => dataLen | "row" => row
          | "slot" => slot | "idx" => idx | "mem_avail" => memAvail
          | "headroom" => headroom | "engram_bytes" => engramBytes
          | "free_vram" => freeVram | "vram_reserve" => vramReserve
          | "gpu_slot" => gpuSlot | "resident_rows" => residentRows
          | "max_rows" => maxRows | "unique_misses" => uniqueMisses
          | "threshold" => threshold | "workers" => workers | _ => 0
        boolVal := fun s =>
          match s with
          | "req_iouring" => reqIoUring | "all_odirect" => allOdirect
          | "uring_enabled" => uringEnabled | _ => false }
    evalU64 env irPleQ4RowBytes1296 = pleQ4RowBytesSpec1296 dim ∧
    evalBool env irPleQ4NibbleValid1296 = pleQ4NibbleValidSpec1296 nib ∧
    evalU64 env irPleThpAlignUp1296 = pleThpAlignUpSpec1296 len ∧
    evalU64 env irPleStreamChunkRows1296 = pleStreamChunkRowsSpec1296 remRows maxChunkRows ∧
    evalU64 env irPleStreamWorkers1296 = pleStreamWorkersSpec1296 requested numShards ∧
    evalBool env irEngramTileHeaderValid1296 = engramTileHeaderValidSpec1296 rows expected scales biases dataLen ∧
    evalU64 env irEngramTileIndex1296 = engramTileIndexSpec1296 row ∧
    evalU64 env irEngramTileSlot1296 = engramTileSlotSpec1296 row ∧
    evalU64 env irEngramTileParamBitOffset1296 = engramTileParamBitOffsetSpec1296 slot idx ∧
    evalU64 env irEngramPolicySelectAuto1296 = engramPolicySelectAutoSpec1296 memAvail headroom engramBytes freeVram vramReserve ∧
    evalU64 env irEngramDoubleBufNextSlot1296 = engramDoubleBufNextSlotSpec1296 gpuSlot ∧
    evalBool env irEngramCacheShouldEvict1296 = engramCacheShouldEvictSpec1296 residentRows maxRows ∧
    evalU64 env irEngram2BitPackedRowBytes1296 = engram2BitPackedRowBytesSpec1296 dim ∧
    evalU64 env irEngramSsdDispatchMode1296 = engramSsdDispatchModeSpec1296 reqIoUring uniqueMisses threshold workers allOdirect uringEnabled := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (simp [irPleQ4RowBytes1296, pleQ4RowBytesSpec1296,
      irPleQ4NibbleValid1296, pleQ4NibbleValidSpec1296,
      irPleThpAlignUp1296, pleThpAlignUpSpec1296,
      irPleStreamChunkRows1296, pleStreamChunkRowsSpec1296,
      irPleStreamWorkers1296, pleStreamWorkersSpec1296,
      irEngramTileHeaderValid1296, engramTileHeaderValidSpec1296,
      irEngramTileIndex1296, engramTileIndexSpec1296,
      irEngramTileSlot1296, engramTileSlotSpec1296,
      irEngramTileParamBitOffset1296, engramTileParamBitOffsetSpec1296,
      irEngramPolicySelectAuto1296, engramPolicySelectAutoSpec1296,
      irEngramDoubleBufNextSlot1296, engramDoubleBufNextSlotSpec1296,
      irEngramCacheShouldEvict1296, engramCacheShouldEvictSpec1296,
      irEngram2BitPackedRowBytes1296, engram2BitPackedRowBytesSpec1296,
      irEngramSsdDispatchMode1296, engramSsdDispatchModeSpec1296,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, Bool.and_assoc,
      Env.bindU64, evalU64, evalBool]; try rfl)

end LeanSonic.Proofs.EngramPleSsot1296
