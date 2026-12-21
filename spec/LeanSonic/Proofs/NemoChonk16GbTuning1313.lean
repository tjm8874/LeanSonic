/-
  LeanSonic — NemoChonk 16 GB Tuning, Dual-Bus Cold-MoE, Dynamic CPU Work-Stealing,
              4-Plane Elastic Grow Guard & MTP KV-Only Slice (`#1313`, `#1312`, `#1308`, `#1304`)
  =============================================================================================
  Formalizes four zero-kernel-bloat NemoChonk optimizations in a single Lean 4 SSOT module:
    1. `#1313` DDR5 + PCIe Dual-Bus Simultaneous Cold-MoE Split:
       Partitions `unique_misses` across CPU AVX2/AVX-512 (DDR5) and GPU async `h2d_stream`
       (PCIe) simultaneously, eliminating the `unique_misses > 16` cache-thrashing cliff and
       summing DDR5 + PCIe bandwidth.
    2. `#1308` 4-Plane Physical VMM Grow Increment Guard:
       Computes exact `w1_data + w1_scale + w2_data + w2_scale` physical granule increment across
       all `n_layers` before synchronizing streams, ensuring `free_bytes - grow_delta >= low_wm`
       so Elastic Grow never triggers an immediate self-inflicted Shrink.
    3. `#1312` Dynamic Work-Stealing & Per-Expert W2 Pipelining in `cpu_moe.rs`:
       Proves `64`-row W1 chunks (`64 * 64 = 4096`) align on exact `32`-row W2 sparse-mask block
       boundaries (`2` blocks/chunk) and `32`-row W2 chunks (`24 * 32 = 768`) partition W2 exactly.
    4. `#1304` MTP History-Only Trailing 512-Row K/V Slice:
       Proves row offset `4096` (`Q = 16 * 256`) is an exact multiple of the Blackwell `128x4`
       NVFP4 scale swizzle tile (`4096 = 32 * 128`) and `[4096, 4608)` covers K+V (`512` rows).
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.NemoChonk
import LeanSonic.Proofs.NemoChonkElasticVram1303

namespace LeanSonic.Proofs.NemoChonk16GbTuning1313

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.NemoChonk
open LeanSonic.Proofs.NemoChonkElasticVram1303

-- ============================================================================
-- 1. SSOT Constants (`#1313`, `#1312`, `#1308`, `#1304`)
-- ============================================================================

/-- Maximum cold experts routed over PCIe in parallel with CPU AVX2 on a `B <= 4` wave (`#1313`).
    Empirically optimal at `3` on `RTX 5070 Ti 16 GB + i5-14400` (`Conv 126.2`, `JSON 158.4`, `Prose 118.1 tok/s`),
    overlapping PCIe H2D inside the CPU DDR5 window without thrashing hot LFU slots. -/
def ncDualBusPcieMaxSplit1313 : Nat := 3

/-- Minimum `unique_misses` before splitting onto PCIe alongside CPU (`#1313`):
    `1..2` misses complete in `< 150 µs` on CPU, fully hidden behind GPU Mixer + Shared. -/
def ncDualBusMinMissesForSplit1313 : Nat := 3

/-- Default 16 GB adaptive MTP top1-top2 margin threshold (`4.5` scaled by `1000`, `#1313`). -/
def ncMtpAdaptiveTau16GbMilli1313 : Nat := 4500

/-- Logical CPU threads reserved for CUDA driver / OS scheduler on AVX2 spin-pools (`#1313`),
    eliminating Linux CFS spin-wait preemption stalls (`+2.5x` on `16T` consumer CPUs!). -/
def ncCpuMoeAvx2OsReserve1313 : Nat := 4

/-- Upper thread cap for the CPU cold-MoE spin-pool (`12` threads saturates consumer DDR5). -/
def ncCpuMoeDefaultMaxThreads1313 : Nat := 12

/-- Dynamic W1 work-stealing chunk height (`64` rows = `2` W2 sparse-mask blocks, `#1312`). -/
def ncCpuMoeW1ChunkRows1312 : Nat := 64

/-- Number of W1 dynamic chunks per expert (`4096 / 64 = 64`, `#1312`). -/
def ncCpuMoeW1ChunksPerExpert1312 : Nat := 64

/-- Dynamic W2 work-stealing chunk height (`32` rows, `#1312`). -/
def ncCpuMoeW2ChunkRows1312 : Nat := 32

/-- Number of W2 dynamic chunks per expert (`768 / 32 = 24`, `#1312`). -/
def ncCpuMoeW2ChunksPerExpert1312 : Nat := 24

/-- MTP KV-only trailing row offset in fused `[Q, K, V]` (`16 * 256 = 4096`, `#1304`). -/
def ncMtpKvRowOffset1304 : Nat := ncAttnHeads * ncAttnHeadDim

/-- MTP KV-only trailing row count (`256 K + 256 V = 512`, `#1304`). -/
def ncMtpKvRows1304 : Nat := 512

/-- Blackwell `cuBLASLt` NVFP4 scale swizzle row tile height (`128` rows). -/
def ncNvfp4ScaleSwizzleRowTile1304 : Nat := 128

/-- `#1319`: Unique GPU expert table stride (`B_max=4 * topK=10 = 40` u32 entries per plane). -/
def ncDualSplitUniqPackStride1319 : Nat := 40

/-- `#1319`: Element byte size (`4 B`) for packed `(u_ids, u_mask, u_slots)` tables. -/
def ncDualSplitElemBytes1319 : Nat := 4

/-- `#1319`: Total packed 3-plane dedup table bytes (`40 * 3 * 4 = 480 B`, zero extra buffers). -/
def ncDualSplitPackBytes1319 : Nat := 480

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

/-- Pure spec (`#1313`): number of cold experts routed to GPU async PCIe H2D in parallel
    with CPU cold-MoE execution (`0 <= k_pcie <= uniqueMisses`). -/
def ncDualBusPcieCountSpec
    (dualBusEnabled : Bool) (uniqueMisses cpuMaxMisses pcieMaxSplit : Nat) : Nat :=
  if !dualBusEnabled || uniqueMisses = 0 then
    0
  else
    let overflow := uniqueMisses - cpuMaxMisses
    let ratioSplit :=
      if uniqueMisses < ncDualBusMinMissesForSplit1313 then 0
      else Nat.min (uniqueMisses / 3) pcieMaxSplit
    Nat.min uniqueMisses (Nat.max overflow ratioSplit)

/-- Pure spec (`#1308`): exact 4-plane physical CUDA VMM byte increment across `nLayers`
    when growing from `curSlots` to `nextSlots` (`w1_data`, `w1_scale`, `w2_data`, `w2_scale`). -/
def ncElasticVmmGrowDeltaBytesSpec
    (curSlots nextSlots nLayers granBytes : Nat) : Nat :=
  if nextSlots ≤ curSlots || granBytes = 0 then
    0
  else
    let dw1d :=
      ncElasticVmmGranulesSpec nextSlots ncExpertW1DataBytes granBytes -
      ncElasticVmmGranulesSpec curSlots ncExpertW1DataBytes granBytes
    let dw1s :=
      ncElasticVmmGranulesSpec nextSlots ncExpertW1ScaleBytes granBytes -
      ncElasticVmmGranulesSpec curSlots ncExpertW1ScaleBytes granBytes
    let dw2d :=
      ncElasticVmmGranulesSpec nextSlots ncExpertW2DataBytes granBytes -
      ncElasticVmmGranulesSpec curSlots ncExpertW2DataBytes granBytes
    let dw2s :=
      ncElasticVmmGranulesSpec nextSlots ncExpertW2ScaleBytes granBytes -
      ncElasticVmmGranulesSpec curSlots ncExpertW2ScaleBytes granBytes
    let perLayerG := satAdd64 (satAdd64 dw1d dw1s) (satAdd64 dw2d dw2s)
    satMul64 (satMul64 nLayers perLayerG) granBytes

/-- Pure spec (`#1313`): selects default CPU cold-MoE spin-pool thread count with OS/CUDA headroom.
    Never allocates `avail/avail` spinning threads on `avail >= 2`, eliminating CFS preemption cliffs! -/
def ncCpuMoeDefaultThreadsSpec (avail : Nat) (useAvx512 useAvx2 : Bool) : Nat :=
  if avail ≤ 1 then
    1
  else if !useAvx512 && useAvx2 then
    if avail ≥ 8 then
      Nat.min (avail - ncCpuMoeAvx2OsReserve1313) ncCpuMoeDefaultMaxThreads1313
    else
      avail - 1
  else
    Nat.min avail (Nat.max 1 (Nat.min (avail / 2) ncCpuMoeDefaultMaxThreads1313))

/-- Pure spec (`#1308`): true iff physical Grow leaves `freeBytes - growDeltaBytes >= lowWm`,
    preventing a Grow from immediately triggering Shrink on the next sample. -/
def ncElasticGrowSafeSpec (freeBytes lowWm growDeltaBytes : Nat) : Bool :=
  decide (satAdd64 lowWm growDeltaBytes ≤ freeBytes)

/-- Pure spec (`#1319`): true iff Dual-Bus mixed wave should execute `[0..H)` resident GPU
    experts before waiting on `ev_w1_ready`/`ev_w2_ready` for `[H..H+D)` promoted experts. -/
def ncDualSplitShouldSplitSpec
    (hadBlockingDma lookaheadFired : Bool) (hCnt dCnt : Nat) : Bool :=
  hadBlockingDma && lookaheadFired && decide (0 < hCnt) && decide (0 < dCnt)

/-- Pure spec (`#1319`): byte offset `4 * H` into each of the 3 packed dedup planes (`u_ids`,
    `u_mask`, `u_slots`) for the promoted sub-slice `[H..H+D)`. -/
def ncDualSplitPromotedByteOffsetSpec (hCnt : Nat) : Nat :=
  satMul64 hCnt ncDualSplitElemBytes1319

-- ============================================================================
-- 3. LowRustIR Codegen Functions (`generated_low_ir.rs`)
-- ============================================================================

def irNcDualBusPcieCount1313Expr : U64Expr :=
  .ite
    (.or (.not (.var "dual_bus_enabled")) (.eq (.var "unique_misses") (.lit 0)))
    (.lit 0)
    (.letU64 "overflow" (.satSub (.var "unique_misses") (.var "cpu_max_misses"))
      (.letU64 "ratio_split"
        (.ite (.lt (.var "unique_misses") (.lit ncDualBusMinMissesForSplit1313))
          (.lit 0)
          (.min (.div (.var "unique_misses") (.lit 3)) (.var "pcie_max_split")))
        (.min (.var "unique_misses") (.max (.var "overflow") (.var "ratio_split")))))

def irNcDualBusPcieCount1313Fn : FnDecl :=
  { name := "nc_dual_bus_pcie_count_1313_ir"
    doc := "SSOT #1313: chooses parallel PCIe cold-expert count for simultaneous DDR5+PCIe MoE offload."
    params :=
      [ ("dual_bus_enabled", .bool)
      , ("unique_misses", .u64)
      , ("cpu_max_misses", .u64)
      , ("pcie_max_split", .u64) ]
    body := .retU64 irNcDualBusPcieCount1313Expr }

def irNcElasticVmmGrowDeltaBytes1308Expr : U64Expr :=
  .ite
    (.or (.le (.var "next_slots") (.var "cur_slots")) (.eq (.var "gran_bytes") (.lit 0)))
    (.lit 0)
    (.letU64 "dw1d"
      (.satSub
        (.ceilDiv (.satMul (.var "next_slots") (.lit ncExpertW1DataBytes)) (.var "gran_bytes"))
        (.ceilDiv (.satMul (.var "cur_slots") (.lit ncExpertW1DataBytes)) (.var "gran_bytes")))
      (.letU64 "dw1s"
        (.satSub
          (.ceilDiv (.satMul (.var "next_slots") (.lit ncExpertW1ScaleBytes)) (.var "gran_bytes"))
          (.ceilDiv (.satMul (.var "cur_slots") (.lit ncExpertW1ScaleBytes)) (.var "gran_bytes")))
        (.letU64 "dw2d"
          (.satSub
            (.ceilDiv (.satMul (.var "next_slots") (.lit ncExpertW2DataBytes)) (.var "gran_bytes"))
            (.ceilDiv (.satMul (.var "cur_slots") (.lit ncExpertW2DataBytes)) (.var "gran_bytes")))
          (.letU64 "dw2s"
            (.satSub
              (.ceilDiv (.satMul (.var "next_slots") (.lit ncExpertW2ScaleBytes)) (.var "gran_bytes"))
              (.ceilDiv (.satMul (.var "cur_slots") (.lit ncExpertW2ScaleBytes)) (.var "gran_bytes")))
            (.letU64 "per_layer_g"
              (.satAdd (.satAdd (.var "dw1d") (.var "dw1s")) (.satAdd (.var "dw2d") (.var "dw2s")))
              (.satMul (.satMul (.var "n_layers") (.var "per_layer_g")) (.var "gran_bytes")))))))

def irNcElasticVmmGrowDeltaBytes1308Fn : FnDecl :=
  { name := "nc_elastic_vmm_grow_delta_bytes_1308_ir"
    doc := "SSOT #1308: exact 4-plane physical CUDA VMM byte increment across n_layers before Elastic Grow."
    params :=
      [ ("cur_slots", .u64)
      , ("next_slots", .u64)
      , ("n_layers", .u64)
      , ("gran_bytes", .u64) ]
    body := .retU64 irNcElasticVmmGrowDeltaBytes1308Expr }

def irNcElasticGrowSafe1308Expr : BoolExpr :=
  .le (.satAdd (.var "low_wm") (.var "grow_delta_bytes")) (.var "free_bytes")

def irNcElasticGrowSafe1308Fn : FnDecl :=
  { name := "nc_elastic_grow_safe_1308_ir"
    doc := "SSOT #1308: true iff free_bytes >= low_wm + grow_delta_bytes (prevents Grow->Shrink chatter)."
    params :=
      [ ("free_bytes", .u64)
      , ("low_wm", .u64)
      , ("grow_delta_bytes", .u64) ]
    body := .retBool irNcElasticGrowSafe1308Expr }

def irNcCpuMoeDefaultThreads1313Expr : U64Expr :=
  .ite (.le (.var "avail") (.lit 1))
    (.lit 1)
    (.ite (.and (.not (.var "use_avx512")) (.var "use_avx2"))
      (.ite (.le (.lit 8) (.var "avail"))
        (.min (.satSub (.var "avail") (.lit ncCpuMoeAvx2OsReserve1313)) (.lit ncCpuMoeDefaultMaxThreads1313))
        (.satSub (.var "avail") (.lit 1)))
      (.min (.var "avail") (.max (.lit 1) (.min (.div (.var "avail") (.lit 2)) (.lit ncCpuMoeDefaultMaxThreads1313)))))

def irNcCpuMoeDefaultThreads1313Fn : FnDecl :=
  { name := "nc_cpu_moe_default_threads_1313_ir"
    doc := "SSOT #1313: chooses CPU cold-MoE spin-pool threads with CUDA/OS headroom (prevents CFS stalls)."
    params :=
      [ ("avail", .u64)
      , ("use_avx512", .bool)
      , ("use_avx2", .bool) ]
    body := .retU64 irNcCpuMoeDefaultThreads1313Expr }

def irNcDualSplitShouldSplit1319Expr : BoolExpr :=
  .and (.and (.var "had_blocking_dma") (.var "lookahead_fired"))
       (.and (.lt (.lit 0) (.var "h_cnt")) (.lt (.lit 0) (.var "d_cnt")))

def irNcDualSplitShouldSplit1319Fn : FnDecl :=
  { name := "nc_dual_split_should_split_1319_ir"
    doc := "SSOT #1319: true iff mixed Dual-Bus wave has both resident (H>0) and PCIe-promoted (D>0) GPU experts."
    params :=
      [ ("had_blocking_dma", .bool)
      , ("lookahead_fired", .bool)
      , ("h_cnt", .u64)
      , ("d_cnt", .u64) ]
    body := .retBool irNcDualSplitShouldSplit1319Expr }

def irNcDualSplitPromotedByteOffset1319Expr : U64Expr :=
  .satMul (.var "h_cnt") (.lit ncDualSplitElemBytes1319)

def irNcDualSplitPromotedByteOffset1319Fn : FnDecl :=
  { name := "nc_dual_split_promoted_byte_offset_1319_ir"
    doc := "SSOT #1319: byte offset (4 * H) into each 40-element plane of d_uniq_pack for promoted experts."
    params := [("h_cnt", .u64)]
    body := .retU64 irNcDualSplitPromotedByteOffset1319Expr }

def nemoChonk16GbTuning1313Fns : List FnDecl :=
  [ irNcDualBusPcieCount1313Fn
  , irNcElasticVmmGrowDeltaBytes1308Fn
  , irNcElasticGrowSafe1308Fn
  , irNcCpuMoeDefaultThreads1313Fn
  , irNcDualSplitShouldSplit1319Fn
  , irNcDualSplitPromotedByteOffset1319Fn ]

-- ============================================================================
-- 4. Formal Soundness Theorems
-- ============================================================================

/-- Dual-bus split safety (`#1313`): `k_pcie <= uniqueMisses`, and whenever enabled,
    the CPU cold-expert count `k_cpu = uniqueMisses - k_pcie` NEVER exceeds `cpuMaxMisses`,
    eliminating the Belady mass-eviction cliff on cold waves. -/
theorem nc_dual_bus_cpu_never_exceeds_max_1313
    (uniqueMisses cpuMaxMisses pcieMaxSplit : Nat) :
    let kPcie := ncDualBusPcieCountSpec true uniqueMisses cpuMaxMisses pcieMaxSplit
    kPcie ≤ uniqueMisses ∧ uniqueMisses - kPcie ≤ cpuMaxMisses := by
  dsimp only [ncDualBusPcieCountSpec]
  by_cases h0 : uniqueMisses = 0
  · simp [h0]
  · simp only [Bool.not_true, Bool.false_or, decide_eq_true_eq, h0, ↓reduceIte]
    let ov := uniqueMisses - cpuMaxMisses
    let rs :=
      if uniqueMisses < ncDualBusMinMissesForSplit1313 then 0
      else Nat.min (uniqueMisses / 3) pcieMaxSplit
    have h1 : Nat.min uniqueMisses (Nat.max ov rs) ≤ uniqueMisses := Nat.min_le_left _ _
    have h2 : ov ≤ Nat.max ov rs := Nat.le_max_left _ _
    have h3 : ov ≤ uniqueMisses := Nat.sub_le _ _
    have h4 : ov ≤ Nat.min uniqueMisses (Nat.max ov rs) := Nat.le_min.mpr ⟨h3, h2⟩
    change Nat.min uniqueMisses (Nat.max ov rs) ≤ uniqueMisses ∧
      uniqueMisses - Nat.min uniqueMisses (Nat.max ov rs) ≤ cpuMaxMisses
    exact ⟨h1, by omega⟩

/-- Dual-bus zero/disabled non-interference (`#1313`): disabled or `0` misses always yields `0` PCIe splits. -/
theorem nc_dual_bus_disabled_or_zero_is_zero_1313
    (dualBusEnabled : Bool) (uniqueMisses cpuMaxMisses pcieMaxSplit : Nat)
    (h : dualBusEnabled = false ∨ uniqueMisses = 0) :
    ncDualBusPcieCountSpec dualBusEnabled uniqueMisses cpuMaxMisses pcieMaxSplit = 0 := by
  rcases h with hDis | hZ
  · simp [ncDualBusPcieCountSpec, hDis]
  · simp [ncDualBusPcieCountSpec, hZ]

/-- `#1308` Grow safety invariant: whenever `ncElasticGrowSafeSpec` holds (without u64 saturation),
    `lowWm + growDeltaBytes ≤ freeBytes` (so post-Grow free VRAM never drops below `lowWm`),
    eliminating self-inflicted Shrink! -/
theorem nc_elastic_grow_safe_prevents_immediate_shrink_1308
    (freeBytes lowWm growDeltaBytes : Nat)
    (hSafe : ncElasticGrowSafeSpec freeBytes lowWm growDeltaBytes = true)
    (hNoOv : lowWm + growDeltaBytes ≤ u64MaxNat) :
    lowWm + growDeltaBytes ≤ freeBytes := by
  unfold ncElasticGrowSafeSpec satAdd64 at hSafe
  have hMin : u64MaxNat.min (lowWm + growDeltaBytes) = lowWm + growDeltaBytes :=
    Nat.min_eq_right hNoOv
  rw [hMin] at hSafe
  exact of_decide_eq_true hSafe

/-- `#1308` Concrete boundary proof: growing `128 -> 136` across `29` layers (`2 MiB` granules)
    physically allocates `812 MiB` (`29 * 14 * 2 MiB`, crossing both scale-plane VMM boundaries),
    strictly exceeding the default `768 MiB` hysteresis deadband (`1,280 - 512 MiB`) — proving why
    the exact 4-plane guard is required. -/
theorem nc_elastic_grow_8_slots_29_layers_exceeds_768mib_1308 :
    ncElasticVmmGrowDeltaBytesSpec 128 136 29 ncElasticVmmGranuleBytes1303 = 812 * 1024 * 1024 ∧
    ncElasticHighWmBytes1303 - ncElasticLowWmBytes1303 <
      ncElasticVmmGrowDeltaBytesSpec 128 136 29 ncElasticVmmGranuleBytes1303 := by
  decide

/-- `#1312` Dynamic work-stealing chunk partition exactness: W1 `64`-row chunks cover `4096` rows
    on exact `32`-row sparse-mask block boundaries (`2` blocks/chunk), and W2 `32`-row chunks
    cover `768` latent rows with `0` remainder. -/
theorem nc_cpu_moe_dynamic_chunks_exact_cover_1312 :
    ncCpuMoeW1ChunksPerExpert1312 * ncCpuMoeW1ChunkRows1312 = ncExpertHiddenDim ∧
    ncCpuMoeW2ChunksPerExpert1312 * ncCpuMoeW2ChunkRows1312 = ncExpertLatentDim ∧
    ncCpuMoeW1ChunkRows1312 = 2 * 32 := by
  decide

/-- `#1304` MTP KV-only trailing slice exact alignment: row offset `4096` is an exact multiple of
    the Blackwell `128x4` NVFP4 scale swizzle row tile (`32 * 128 = 4096`), and `[4096, 4608)`
    matches fused `w_qkv` K+V output rows (`512`). -/
theorem nc_mtp_kv_row_offset_128_aligned_1304 :
    ncMtpKvRowOffset1304 = 32 * ncNvfp4ScaleSwizzleRowTile1304 ∧
    ncMtpKvRowOffset1304 + ncMtpKvRows1304 = ncAttnHeads * ncAttnHeadDim + 512 := by
  decide

-- ============================================================================
-- 5. LowRustIR Exact Refinement Theorems
-- ============================================================================

theorem ir_nc_dual_bus_pcie_count_matches_spec_1313 (env : Env) :
    evalU64 env irNcDualBusPcieCount1313Expr =
      ncDualBusPcieCountSpec
        (env.boolVal "dual_bus_enabled")
        (env.u64Val "unique_misses")
        (env.u64Val "cpu_max_misses")
        (env.u64Val "pcie_max_split") := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  have hMin : Nat.min u64MaxNat ncDualBusMinMissesForSplit1313 = ncDualBusMinMissesForSplit1313 := by
    decide
  unfold irNcDualBusPcieCount1313Expr ncDualBusPcieCountSpec
  cases hEn : env.boolVal "dual_bus_enabled"
  · simp [evalU64, evalBool, hEn, h0]
  · by_cases hZ : env.u64Val "unique_misses" = 0
    · simp [evalU64, evalBool, hEn, hZ, h0]
    · by_cases hLt : env.u64Val "unique_misses" < ncDualBusMinMissesForSplit1313
      · simp [evalU64, evalBool, Env.bindU64, hEn, hZ, hLt, h0, hMin]
      · simp [evalU64, evalBool, Env.bindU64, hEn, hZ, hLt, h0, h3, hMin]

theorem ir_nc_elastic_vmm_grow_delta_matches_spec_1308 (env : Env) :
    evalU64 env irNcElasticVmmGrowDeltaBytes1308Expr =
      ncElasticVmmGrowDeltaBytesSpec
        (env.u64Val "cur_slots")
        (env.u64Val "next_slots")
        (env.u64Val "n_layers")
        (env.u64Val "gran_bytes") := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hw1d : Nat.min u64MaxNat ncExpertW1DataBytes = ncExpertW1DataBytes := by decide
  have hw1s : Nat.min u64MaxNat ncExpertW1ScaleBytes = ncExpertW1ScaleBytes := by decide
  have hw2d : Nat.min u64MaxNat ncExpertW2DataBytes = ncExpertW2DataBytes := by decide
  have hw2s : Nat.min u64MaxNat ncExpertW2ScaleBytes = ncExpertW2ScaleBytes := by decide
  unfold irNcElasticVmmGrowDeltaBytes1308Expr ncElasticVmmGrowDeltaBytesSpec ncElasticVmmGranulesSpec
  by_cases hLe : env.u64Val "next_slots" ≤ env.u64Val "cur_slots"
  · simp [evalU64, evalBool, hLe, h0]
  · by_cases hG : env.u64Val "gran_bytes" = 0
    · simp [evalU64, evalBool, hLe, hG, h0]
    · simp [evalU64, evalBool, Env.bindU64, hLe, hG, h0, hw1d, hw1s, hw2d, hw2s]

/-- `#1313` OS/CUDA headroom invariant: for any `avail >= 2`, the spin-pool thread count is
    strictly `< avail` (and on AVX2 `avail >= 8`, reserves `>= 4` logical CPUs), preventing
    Linux CFS preemption of hot-spinning workers (`i5-14400 16T -> 12T` `+2.5x`!). -/
theorem nc_cpu_moe_default_threads_leaves_os_headroom_1313
    (avail : Nat) (useAvx512 useAvx2 : Bool) (hAvail : 2 ≤ avail) :
    1 ≤ ncCpuMoeDefaultThreadsSpec avail useAvx512 useAvx2 ∧
    ncCpuMoeDefaultThreadsSpec avail useAvx512 useAvx2 < avail ∧
    ncCpuMoeDefaultThreadsSpec avail useAvx512 useAvx2 ≤ ncCpuMoeDefaultMaxThreads1313 := by
  unfold ncCpuMoeDefaultThreadsSpec ncCpuMoeAvx2OsReserve1313 ncCpuMoeDefaultMaxThreads1313
  have hNotLe : ¬ avail ≤ 1 := by omega
  simp only [hNotLe, ↓reduceIte]
  cases useAvx512 <;> cases useAvx2 <;>
    simp only [Bool.not_false, Bool.not_true, Bool.and_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
  · simp only [Nat.min_def, Nat.max_def]
    by_cases h12 : avail / 2 ≤ 12 <;> simp only [h12, ↓reduceIte] <;>
      split <;> (try split) <;> omega
  · by_cases h8 : 8 ≤ avail
    · simp only [h8, ↓reduceIte, Nat.min_def]; split <;> omega
    · simp only [h8, ↓reduceIte]; omega
  · simp only [Nat.min_def, Nat.max_def]
    by_cases h12 : avail / 2 ≤ 12 <;> simp only [h12, ↓reduceIte] <;>
      split <;> (try split) <;> omega
  · simp only [Nat.min_def, Nat.max_def]
    by_cases h12 : avail / 2 ≤ 12 <;> simp only [h12, ↓reduceIte] <;>
      split <;> (try split) <;> omega

theorem ir_nc_cpu_moe_default_threads_matches_spec_1313 (env : Env) :
    evalU64 env irNcCpuMoeDefaultThreads1313Expr =
      ncCpuMoeDefaultThreadsSpec
        (env.u64Val "avail")
        (env.boolVal "use_avx512")
        (env.boolVal "use_avx2") := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have hRes : Nat.min u64MaxNat ncCpuMoeAvx2OsReserve1313 = ncCpuMoeAvx2OsReserve1313 := by decide
  have hMax : Nat.min u64MaxNat ncCpuMoeDefaultMaxThreads1313 = ncCpuMoeDefaultMaxThreads1313 := by decide
  unfold irNcCpuMoeDefaultThreads1313Expr ncCpuMoeDefaultThreadsSpec
  by_cases hLe : env.u64Val "avail" ≤ 1
  · simp [evalU64, evalBool, hLe, h1]
  · cases h512 : env.boolVal "use_avx512" <;> cases h256 : env.boolVal "use_avx2"
    · simp [evalU64, evalBool, hLe, h512, h256, h1, h2, hMax]
    · by_cases hGe8 : 8 ≤ env.u64Val "avail"
      · simp [evalU64, evalBool, hLe, h512, h256, hGe8, h1, h8, hRes, hMax]
      · simp [evalU64, evalBool, hLe, h512, h256, hGe8, h1, h8]
    · simp [evalU64, evalBool, hLe, h512, h256, h1, h2, hMax]
    · simp [evalU64, evalBool, hLe, h512, h256, h1, h2, hMax]

theorem ir_nc_elastic_grow_safe_matches_spec_1308 (env : Env) :
    evalBool env irNcElasticGrowSafe1308Expr =
      ncElasticGrowSafeSpec
        (env.u64Val "free_bytes")
        (env.u64Val "low_wm")
        (env.u64Val "grow_delta_bytes") := by
  rfl

-- ============================================================================
-- 6. `#1319` Resident-First Dual-Bus Partition Proofs (Disjointness, Union & Bounds)
-- ============================================================================

/-- `#1319` Exact partition invariant: stably partitioning any unique GPU expert list `xs` by
    `isPromoted` into `hot = filter (!isPromoted)` and `fresh = filter isPromoted` satisfies:
      1. Exact cardinality: `hot.length + fresh.length = xs.length` (`H + D = U`),
      2. Strict exclusivity: every entry in `hot` is non-promoted (`false`) and every entry in
         `fresh` is promoted (`true`), preventing any double-write or missed wait,
      3. Complete coverage: `x ∈ hot ∨ x ∈ fresh ↔ x ∈ xs`. -/
theorem nc_dual_split_partition_disjoint_and_exact_1319
    {α : Type} (xs : List α) (isPromoted : α → Bool) :
    let hot := xs.filter (fun x => !isPromoted x)
    let fresh := xs.filter isPromoted
    hot.length + fresh.length = xs.length ∧
    (∀ x ∈ hot, isPromoted x = false) ∧
    (∀ x ∈ fresh, isPromoted x = true) ∧
    (∀ x, (x ∈ hot ∨ x ∈ fresh) ↔ x ∈ xs) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · induction xs with
    | nil => rfl
    | cons a tl ih =>
      cases h : isPromoted a <;> simp [List.filter, h] <;> omega
  · intro x hx
    have hmem := List.mem_filter.mp hx
    simpa [Bool.not_eq_true'] using hmem.2
  · intro x hx
    exact (List.mem_filter.mp hx).2
  · intro x
    constructor
    · intro h
      rcases h with h1 | h2
      · exact (List.mem_filter.mp h1).1
      · exact (List.mem_filter.mp h2).1
    · intro hx
      cases h : isPromoted x
      · exact Or.inl (List.mem_filter.mpr ⟨hx, by simp [h]⟩)
      · exact Or.inr (List.mem_filter.mpr ⟨hx, h⟩)

/-- `#1319` Zero-extra-buffer 3-plane byte bounds: for any valid split `hCnt + dCnt ≤ 40`,
    resident `[0, 4*H)` and promoted `[4*H, 4*(H+D))` fit inside each `160 B` plane and
    the 3 planes (`u_ids`, `u_mask`, `u_slots`) fit disjointly inside `480 B` `d_uniq_pack`. -/
theorem nc_dual_split_array_bounds_1319 (hCnt dCnt : Nat)
    (hBound : hCnt + dCnt ≤ ncDualSplitUniqPackStride1319) :
    let off := ncDualSplitPromotedByteOffsetSpec hCnt
    off = hCnt * ncDualSplitElemBytes1319 ∧
    off + dCnt * ncDualSplitElemBytes1319 ≤ ncDualSplitUniqPackStride1319 * ncDualSplitElemBytes1319 ∧
    3 * (ncDualSplitUniqPackStride1319 * ncDualSplitElemBytes1319) = ncDualSplitPackBytes1319 := by
  unfold ncDualSplitUniqPackStride1319 at hBound
  unfold ncDualSplitPromotedByteOffsetSpec satMul64 ncDualSplitUniqPackStride1319
    ncDualSplitElemBytes1319 ncDualSplitPackBytes1319 u64MaxNat
  have hLe : hCnt * 4 ≤ 18446744073709551615 := by omega
  have hMin : (18446744073709551615 : Nat).min (hCnt * 4) = hCnt * 4 := Nat.min_eq_right hLe
  simp [hMin]
  omega

/-- `#1319` Non-interference on full-resident GPUs / all-hit / all-miss waves:
    zero extra kernel launches whenever `hadBlockingDma = false`, `hCnt = 0`, or `dCnt = 0`. -/
theorem nc_dual_split_non_interference_1319
    (hadBlockingDma lookaheadFired : Bool) (hCnt dCnt : Nat)
    (h : hadBlockingDma = false ∨ lookaheadFired = false ∨ hCnt = 0 ∨ dCnt = 0) :
    ncDualSplitShouldSplitSpec hadBlockingDma lookaheadFired hCnt dCnt = false := by
  rcases h with rfl | rfl | rfl | rfl <;> simp [ncDualSplitShouldSplitSpec]

theorem ir_nc_dual_split_should_split_matches_spec_1319 (env : Env) :
    evalBool env irNcDualSplitShouldSplit1319Expr =
      ncDualSplitShouldSplitSpec
        (env.boolVal "had_blocking_dma")
        (env.boolVal "lookahead_fired")
        (env.u64Val "h_cnt")
        (env.u64Val "d_cnt") := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  unfold irNcDualSplitShouldSplit1319Expr ncDualSplitShouldSplitSpec
  simp only [evalBool, evalU64, h0, Bool.and_assoc]

theorem ir_nc_dual_split_promoted_byte_offset_matches_spec_1319 (env : Env) :
    evalU64 env irNcDualSplitPromotedByteOffset1319Expr =
      ncDualSplitPromotedByteOffsetSpec (env.u64Val "h_cnt") := by
  have h4 : Nat.min u64MaxNat ncDualSplitElemBytes1319 = ncDualSplitElemBytes1319 := by decide
  unfold irNcDualSplitPromotedByteOffset1319Expr ncDualSplitPromotedByteOffsetSpec
  simp only [evalU64, h4]

end LeanSonic.Proofs.NemoChonk16GbTuning1313
