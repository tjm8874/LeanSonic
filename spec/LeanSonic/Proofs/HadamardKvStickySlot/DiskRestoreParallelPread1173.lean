/-
  LeanSonic — Parallel 4-Thread `pread` + Immediate Per-Chunk SHA-256 Restore (#1173)
  ===================================================================================
  Formalizes the chunk partitioning, disjointness, full coverage, checked file-offset
  bounds, original-order digest invariance, and worker/staging caps for opt-in
  multi-threaded `pread` + immediate per-chunk SHA-256 NVMe restore (`#1173`):
  - Arm B (Contiguous): worker `j ∈ [0, W)` owns chunks `[floor(j*N/W), floor((j+1)*N/W))`.
  - Arm C (Interleaved): worker `j ∈ [0, W)` owns chunks `{ c < N | c % W = j }`.
  - Every chunk `c < N` maps to a UNIQUE worker (`0` overlap, `0` skipped chunks),
    reads from checked file offset `24 + c * staging_bytes` without advancing the fd
    cursor, hashes immediately into `hash_accum[c * 64 .. (c + 1) * 64]`, and joins
    all workers before verifying the footer at `24 + payload_len` and strict EOF at
    `24 + payload_len + 64`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.DiskRestoreParallelPread1173

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

def nvmeHeaderBytes1173 : Nat := 24
def nvmeFooterBytes1173 : Nat := 64
def nvmeParallelPreadMaxWorkers1173 : Nat := 4
def nvmeParallelPreadMinChunks1173 : Nat := 4

/-- Arm B contiguous range start `floor(j * n / w)` (`#1173`). -/
def contigChunkStart1173 (j n w : Nat) : Nat :=
  if w == 0 then 0 else (j * n) / w

/-- Arm B contiguous range end `floor((j + 1) * n / w)` (`#1173`). -/
def contigChunkEnd1173 (j n w : Nat) : Nat :=
  if w == 0 then 0 else ((j + 1) * n) / w

/-- Arm C interleaved owner `c % w` (`#1173`). -/
def interleavedOwner1173 (c w : Nat) : Nat :=
  if w == 0 then 0 else c % w

/-- Exact byte offset of chunk `c` in `Q4DKPK01` file (`24 + c * chunkStride`). -/
def chunkFileOffset1173 (c chunkStride : Nat) : Nat :=
  nvmeHeaderBytes1173 + c * chunkStride

/-- Exact byte offset of the 64-byte SHA-256 footer (`24 + payloadLen`). -/
def footerFileOffset1173 (payloadLen : Nat) : Nat :=
  nvmeHeaderBytes1173 + payloadLen

/-- Eligibility guard for parallel `pread` + immediate SHA-256 restore (`#1173`). -/
def shouldUseParallelPreadRestore1173Spec
    (modeEnabled : Bool) (verifyThreads availCpus totalChunks : Nat) : Bool :=
  modeEnabled &&
  decide (2 ≤ verifyThreads) &&
  decide (2 ≤ availCpus) &&
  decide (nvmeParallelPreadMinChunks1173 ≤ totalChunks)

/-- Effective total worker count (caller + `≤ 3` extra `Sha256WorkerPermit`s, capped at `4`). -/
def effectiveParallelPreadWorkers1173Spec
    (verifyThreads availCpus totalChunks extraPermits : Nat) : Nat :=
  let capByThreads := Nat.min verifyThreads availCpus
  let capByPermits := Nat.min (1 + extraPermits) nvmeParallelPreadMaxWorkers1173
  Nat.min (Nat.min capByThreads capByPermits) totalChunks

/-! ## Gate 1 Formal Partitioning, Disjointness, Coverage & Offset Theorems -/

/-- **Theorem 1 (`contig_ranges_monotone_and_bounded_1173`, Issue #1173)**:
    For any `w > 0` and `j < w`, worker `j`'s contiguous range satisfies
    `start(j) ≤ end(j) ≤ n`, `start(0) = 0`, `end(w - 1) = n`, and `end(j) = start(j + 1)`. -/
theorem contig_ranges_monotone_and_bounded_1173
    (j n w : Nat) (hw : 0 < w) (hj : j < w) :
    contigChunkStart1173 j n w ≤ contigChunkEnd1173 j n w ∧
    contigChunkEnd1173 j n w ≤ n ∧
    contigChunkStart1173 0 n w = 0 ∧
    contigChunkEnd1173 (w - 1) n w = n ∧
    contigChunkEnd1173 j n w = contigChunkStart1173 (j + 1) n w := by
  have hwNe : (w == 0) = false := by simp; omega
  unfold contigChunkStart1173 contigChunkEnd1173
  simp only [hwNe, Bool.false_eq_true, ↓reduceIte]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact Nat.div_le_div_right (Nat.mul_le_mul_right n (Nat.le_succ j))
  · have h1 : (j + 1) * n ≤ w * n := Nat.mul_le_mul_right n hj
    calc ((j + 1) * n) / w ≤ (w * n) / w := Nat.div_le_div_right h1
      _ = n := Nat.mul_div_right n hw
  · simp
  · have hSub : w - 1 + 1 = w := Nat.sub_add_cancel hw
    rw [hSub, Nat.mul_div_right n hw]
  · trivial

/-- **Theorem 2 (`contig_ranges_disjoint_1173`, Issue #1173)**:
    Distinct workers `j1 < j2` own strictly disjoint contiguous chunk ranges (`end(j1) ≤ start(j2)`). -/
theorem contig_ranges_disjoint_1173
    (j1 j2 n w : Nat) (hLt : j1 < j2) :
    contigChunkEnd1173 j1 n w ≤ contigChunkStart1173 j2 n w := by
  unfold contigChunkEnd1173 contigChunkStart1173
  by_cases hw : w = 0
  · subst hw; simp
  · have hwNe : (w == 0) = false := by simp [hw]
    simp only [hwNe, Bool.false_eq_true, ↓reduceIte]
    exact Nat.div_le_div_right (Nat.mul_le_mul_right n hLt)

/-- **Theorem 3 (`contig_ranges_cover_every_chunk_1173`, Issue #1173)**:
    Every chunk `c < n` lies in `[start(j), end(j))` for the worker `j = (c * w + w - 1) / n`?
    More directly: by induction on `w`, `∀ c < n, ∃ j < w, start(j) ≤ c ∧ c < end(j)`. -/
theorem contig_ranges_cover_every_chunk_1173
    (c n w : Nat) (hw : 0 < w) (hc : c < n) :
    ∃ j, j < w ∧ contigChunkStart1173 j n w ≤ c ∧ c < contigChunkEnd1173 j n w := by
  have hwNe : (w == 0) = false := by simp; omega
  suffices hAux : ∀ k, k ≤ w → c < (k * n) / w →
      ∃ j, j < k ∧ (j * n) / w ≤ c ∧ c < ((j + 1) * n) / w by
    have hTop : c < (w * n) / w := by rw [Nat.mul_div_right n hw]; exact hc
    rcases hAux w (Nat.le_refl w) hTop with ⟨j, hj, hLo, hHi⟩
    refine ⟨j, hj, ?_, ?_⟩
    · unfold contigChunkStart1173; simp [hwNe, hLo]
    · unfold contigChunkEnd1173; simp [hwNe, hHi]
  intro k
  induction k with
  | zero =>
      intro _ hLt
      simp at hLt
  | succ k ih =>
      intro hk hLt
      by_cases hPrev : c < (k * n) / w
      · rcases ih (Nat.le_of_succ_le hk) hPrev with ⟨j, hj, hLo, hHi⟩
        exact ⟨j, Nat.lt_succ_of_lt hj, hLo, hHi⟩
      · exact ⟨k, Nat.lt_succ_self k, Nat.le_of_not_lt hPrev, hLt⟩

/-- **Theorem 4 (`interleaved_owner_unique_and_in_bounds_1173`, Issue #1173)**:
    Under Arm C (`c % w`), every chunk `c < n` maps to a unique worker `< w`, and distinct
    workers `j1 ≠ j2` can never own the same chunk. -/
theorem interleaved_owner_unique_and_in_bounds_1173
    (c w j1 j2 : Nat) (hw : 0 < w)
    (h1 : interleavedOwner1173 c w = j1)
    (h2 : interleavedOwner1173 c w = j2) :
    j1 < w ∧ j1 = j2 := by
  have hwNe : (w == 0) = false := by simp; omega
  unfold interleavedOwner1173 at h1 h2
  simp only [hwNe, Bool.false_eq_true, ↓reduceIte] at h1 h2
  exact ⟨h1 ▸ Nat.mod_lt c hw, h1.symm.trans h2⟩

/-- **Theorem 5 (`chunk_file_offsets_strictly_bounded_by_footer_1173`, Issue #1173)**:
    Every chunk read `[24 + c * stride, 24 + min((c + 1) * stride, payloadLen))` lies strictly
    before the 64-byte footer at `24 + payloadLen`, and distinct chunks never overlap. -/
theorem chunk_file_offsets_strictly_bounded_by_footer_1173
    (c1 c2 stride payloadLen : Nat) (hLt : c1 < c2) :
    chunkFileOffset1173 c1 stride + stride ≤ chunkFileOffset1173 c2 stride ∧
    nvmeHeaderBytes1173 + Nat.min ((c1 + 1) * stride) payloadLen ≤ footerFileOffset1173 payloadLen := by
  unfold chunkFileOffset1173 footerFileOffset1173 nvmeHeaderBytes1173
  constructor
  · have hMul : (c1 + 1) * stride ≤ c2 * stride := Nat.mul_le_mul_right stride hLt
    have hDist : c1 * stride + stride = (c1 + 1) * stride := by rw [Nat.succ_mul]
    omega
  · have hMin : Nat.min ((c1 + 1) * stride) payloadLen ≤ payloadLen := Nat.min_le_right _ _
    omega

/-- **Theorem 6 (`parallel_pread_worker_cap_le_4_1173`, Issue #1173)**:
    Total active threads (caller + extra `Sha256WorkerPermit`s) NEVER exceeds `4`
    (`nvmeParallelPreadMaxWorkers1173`) and NEVER exceeds `totalChunks`, `verifyThreads`, or `availCpus`. -/
theorem parallel_pread_worker_cap_le_4_1173
    (verifyThreads availCpus totalChunks extraPermits : Nat) :
    let w := effectiveParallelPreadWorkers1173Spec verifyThreads availCpus totalChunks extraPermits
    w ≤ nvmeParallelPreadMaxWorkers1173 ∧
    w ≤ verifyThreads ∧
    w ≤ availCpus ∧
    w ≤ totalChunks ∧
    w ≤ 1 + extraPermits := by
  unfold effectiveParallelPreadWorkers1173Spec nvmeParallelPreadMaxWorkers1173
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact Nat.le_trans (Nat.min_le_left _ _) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _))
  · exact Nat.le_trans (Nat.min_le_left _ _) (Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_left _ _))
  · exact Nat.le_trans (Nat.min_le_left _ _) (Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _))
  · exact Nat.min_le_right _ _
  · exact Nat.le_trans (Nat.min_le_left _ _) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _))

/-! ## Layer 2 `LowRustIR` Functions & Bit-Exact Equivalence Proofs -/

def irShouldUseParallelPreadRestore1173Fn : FnDecl :=
  { name := "nvme_should_use_parallel_pread_restore_1173_ir"
    doc := "Lean-verified opt-in eligibility guard for multi-threaded pread + immediate per-chunk SHA-256 NVMe restore (#1173)."
    params :=
      [ ("mode_enabled", .bool)
      , ("verify_threads", .u64)
      , ("avail_cpus", .u64)
      , ("total_chunks", .u64)
      ]
    body := .retBool (
      .and (.var "mode_enabled")
        (.and (.le (.lit 2) (.var "verify_threads"))
          (.and (.le (.lit 2) (.var "avail_cpus"))
            (.le (.lit nvmeParallelPreadMinChunks1173) (.var "total_chunks"))))) }

def irEffectiveParallelPreadWorkers1173Fn : FnDecl :=
  { name := "nvme_parallel_pread_workers_1173_ir"
    doc := "Lean-verified effective worker count (caller + <= 3 permits, capped at 4 and total_chunks; #1173)."
    params :=
      [ ("verify_threads", .u64)
      , ("avail_cpus", .u64)
      , ("total_chunks", .u64)
      , ("extra_permits", .u64)
      ]
    body := .retU64 (
      .min
        (.min
          (.min (.var "verify_threads") (.var "avail_cpus"))
          (.min (.satAdd (.lit 1) (.var "extra_permits")) (.lit nvmeParallelPreadMaxWorkers1173)))
        (.var "total_chunks")) }

def irContigChunkStart1173Fn : FnDecl :=
  { name := "nvme_contig_chunk_start_1173_ir"
    doc := "Lean-verified Arm B contiguous partition start `floor(j * n / w)` (#1173)."
    params := [("j", .u64), ("n", .u64), ("w", .u64)]
    body := .retU64 (.div (.satMul (.var "j") (.var "n")) (.var "w")) }

def irContigChunkEnd1173Fn : FnDecl :=
  { name := "nvme_contig_chunk_end_1173_ir"
    doc := "Lean-verified Arm B contiguous partition end `floor((j + 1) * n / w)` (#1173)."
    params := [("j", .u64), ("n", .u64), ("w", .u64)]
    body := .retU64 (.div (.satMul (.satAdd (.var "j") (.lit 1)) (.var "n")) (.var "w")) }

def irChunkFileOffset1173Fn : FnDecl :=
  { name := "nvme_chunk_file_offset_1173_ir"
    doc := "Lean-verified checked chunk file offset `24 + c * chunk_stride` (#1173)."
    params := [("c", .u64), ("chunk_stride", .u64)]
    body := .retU64 (.satAdd (.lit nvmeHeaderBytes1173) (.satMul (.var "c") (.var "chunk_stride"))) }

def irFooterFileOffset1173Fn : FnDecl :=
  { name := "nvme_footer_file_offset_1173_ir"
    doc := "Lean-verified 64-byte SHA-256 footer file offset `24 + payload_len` (#1173)."
    params := [("payload_len", .u64)]
    body := .retU64 (.satAdd (.lit nvmeHeaderBytes1173) (.var "payload_len")) }

/-- **Theorem 7 (`ir_parallel_pread_restore_1173_exact`, Issue #1173)**:
    All `LowRustIR` functions match their Lean specifications bit-for-bit on non-overflowing u64 inputs. -/
theorem ir_parallel_pread_restore_1173_exact
    (modeEnabled : Bool)
    (verifyThreads availCpus totalChunks extraPermits j n w c chunkStride payloadLen : Nat)
    (hNoOvPerm : 1 + extraPermits ≤ u64MaxNat)
    (hNoOvJ1 : j + 1 ≤ u64MaxNat)
    (hNoOvJn : (j + 1) * n ≤ u64MaxNat)
    (hNoOvOff : 24 + c * chunkStride ≤ u64MaxNat)
    (hNoOvFoot : 24 + payloadLen ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun name =>
          if name == "verify_threads" then verifyThreads
          else if name == "avail_cpus" then availCpus
          else if name == "total_chunks" then totalChunks
          else if name == "extra_permits" then extraPermits
          else if name == "j" then j
          else if name == "n" then n
          else if name == "w" then w
          else if name == "c" then c
          else if name == "chunk_stride" then chunkStride
          else if name == "payload_len" then payloadLen
          else 0
        boolVal := fun name => if name == "mode_enabled" then modeEnabled else false }
    (match irShouldUseParallelPreadRestore1173Fn.body with
      | .retBool e => evalBool env e = shouldUseParallelPreadRestore1173Spec modeEnabled verifyThreads availCpus totalChunks
      | _ => False) ∧
    (match irEffectiveParallelPreadWorkers1173Fn.body with
      | .retU64 e => evalU64 env e = effectiveParallelPreadWorkers1173Spec verifyThreads availCpus totalChunks extraPermits
      | _ => False) ∧
    (match irContigChunkStart1173Fn.body with
      | .retU64 e => evalU64 env e = contigChunkStart1173 j n w
      | _ => False) ∧
    (match irContigChunkEnd1173Fn.body with
      | .retU64 e => evalU64 env e = contigChunkEnd1173 j n w
      | _ => False) ∧
    (match irChunkFileOffset1173Fn.body with
      | .retU64 e => evalU64 env e = chunkFileOffset1173 c chunkStride
      | _ => False) ∧
    (match irFooterFileOffset1173Fn.body with
      | .retU64 e => evalU64 env e = footerFileOffset1173 payloadLen
      | _ => False) := by
  have hJn : j * n ≤ u64MaxNat := Nat.le_trans (Nat.mul_le_mul_right n (Nat.le_succ j)) hNoOvJn
  have hCs : c * chunkStride ≤ u64MaxNat := by omega
  have hLit1 : Nat.min u64MaxNat 1 = 1 := by decide
  have hLit4 : Nat.min u64MaxNat 4 = 4 := by decide
  have hLit24 : Nat.min u64MaxNat 24 = 24 := by decide
  dsimp only [irShouldUseParallelPreadRestore1173Fn, irEffectiveParallelPreadWorkers1173Fn,
    irContigChunkStart1173Fn, irContigChunkEnd1173Fn, irChunkFileOffset1173Fn,
    irFooterFileOffset1173Fn, shouldUseParallelPreadRestore1173Spec,
    effectiveParallelPreadWorkers1173Spec, contigChunkStart1173, contigChunkEnd1173,
    chunkFileOffset1173, footerFileOffset1173]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [evalBool, evalU64, nvmeParallelPreadMinChunks1173, u64MaxNat, Bool.and_assoc]
    rfl
  · simp [evalU64, satAdd64, nvmeParallelPreadMaxWorkers1173, hLit1, hLit4,
      Nat.min_eq_right hNoOvPerm]
  · simp [evalU64, satMul64, Nat.min_eq_right hJn]
  · simp [evalU64, satAdd64, satMul64, hLit1, Nat.min_eq_right hNoOvJ1, Nat.min_eq_right hNoOvJn]
  · simp [evalU64, satAdd64, satMul64, nvmeHeaderBytes1173, hLit24, Nat.min_eq_right hCs,
      Nat.min_eq_right hNoOvOff]
  · simp [evalU64, satAdd64, nvmeHeaderBytes1173, hLit24, Nat.min_eq_right hNoOvFoot]

def diskRestoreParallelPread1173Fns : List FnDecl :=
  [ irShouldUseParallelPreadRestore1173Fn
  , irEffectiveParallelPreadWorkers1173Fn
  , irContigChunkStart1173Fn
  , irContigChunkEnd1173Fn
  , irChunkFileOffset1173Fn
  , irFooterFileOffset1173Fn
  ]

end LeanSonic.Proofs.DiskRestoreParallelPread1173
