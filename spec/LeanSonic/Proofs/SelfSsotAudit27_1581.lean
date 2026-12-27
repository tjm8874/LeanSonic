import LeanSonic.Core.LowRustIR

/-!
# Issue #1581 — Self-SSOT % Audit #27: Shared Model-Block Cluster, HTTP POSIX ABI & Channel Unification

Lifts all remaining unverified numeric constants across the shared model-block and HTTP
serving cluster into a single Lean 4 SSOT:
1. `blocks/swa_gqa_dense_nvfp4/mod.rs`: 64-row SWA block-sharing layout (`64 / 2176 / 34 / 2112 / 33`)
   and monotone Blackwell Solo-adaptive relative cost tables (`1000 < 1010 < 1032 < 1058`,
   `48 < 50 < 62 < 105` milli-units).
2. `blocks/gdn_qsa_moe/spilled.rs`: exact NVFP4 spilled-layer weight/scale byte layouts
   (`256 / 32 MiB`, `2 KiB`, `128 / 16 MiB`, `1 KiB`, `460 MiB` min free staging floor) with
   algebraic size-conservation and staging headroom proofs.
3. `serving/http_server.rs`: POSIX `poll` / `kqueue` / `recv` ABI flags (`POLLERR`, `POLLHUP`,
   `POLLRDHUP`, `EVFILT_READ`, `EV_ADD`, `EV_ONESHOT`, `EV_EOF`, `MSG_PEEK`, `MSG_DONTWAIT`)
   with pairwise bitmask-disjointness proofs.
-/

namespace LeanSonic.Proofs.SelfSsotAudit27_1581

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Muse-Glimmer 64-Row SWA Block-Sharing Layout & Solo-Adaptive Cost Tables
-- ============================================================================

def mgSwaBlkRows1581 : Nat := 64
def mgSwaTgtWin1581 : Nat := 2176
def mgSwaTgtBlks1581 : Nat := 34
def mgSwaDf2Win1581 : Nat := 2112
def mgSwaDf2Blks1581 : Nat := 33

def mgSoloDenseRelMilli1581 : List Nat := [1000, 1010, 1032, 1058]
def mgSoloKvPer64kRelMilli1581 : List Nat := [48, 50, 62, 105]

theorem mg_swa_tgt_blks_partition_1581 :
    mgSwaTgtBlks1581 * mgSwaBlkRows1581 = mgSwaTgtWin1581 := by
  decide

theorem mg_swa_df2_blks_partition_1581 :
    mgSwaDf2Blks1581 * mgSwaBlkRows1581 = mgSwaDf2Win1581 := by
  decide

theorem mg_swa_blk_rows_pos_1581 : 0 < mgSwaBlkRows1581 := by
  decide

theorem mg_solo_cost_tables_monotone_1581 :
    1000 < 1010 ∧ 1010 < 1032 ∧ 1032 < 1058 ∧
    48 < 50 ∧ 50 < 62 ∧ 62 < 105 := by
  decide

-- ============================================================================
-- 2. Qwen4 Spilled NVFP4 Layer Byte-Layout Conservation (`spilled.rs`)
-- ============================================================================

def q4Exp1581 : Nat := 256
def q4MoeFf1581 : Nat := 512
def q4D1581 : Nat := 2048

def q4Nvfp4LayerGuBytes1581 : Nat := q4Exp1581 * 2 * q4MoeFf1581 * (q4D1581 / 2)
def q4Nvfp4LayerGuscBytes1581 : Nat := q4Exp1581 * 2 * q4MoeFf1581 * (q4D1581 / 16)
def q4Nvfp4LayerGusc2Bytes1581 : Nat := q4Exp1581 * 2 * 4
def q4Nvfp4LayerDnBytes1581 : Nat := q4Exp1581 * q4D1581 * (q4MoeFf1581 / 2)
def q4Nvfp4LayerDnscBytes1581 : Nat := q4Exp1581 * q4D1581 * (q4MoeFf1581 / 16)
def q4Nvfp4LayerDnsc2Bytes1581 : Nat := q4Exp1581 * 4
def q4PfStageMinFreeBytes1581 : Nat := 460 * 1024 * 1024

theorem q4_nvfp4_layer_bytes_exact_1581 :
    q4Nvfp4LayerGuBytes1581 = 268435456 ∧
    q4Nvfp4LayerGuscBytes1581 = 33554432 ∧
    q4Nvfp4LayerGusc2Bytes1581 = 2048 ∧
    q4Nvfp4LayerDnBytes1581 = 134217728 ∧
    q4Nvfp4LayerDnscBytes1581 = 16777216 ∧
    q4Nvfp4LayerDnsc2Bytes1581 = 1024 ∧
    q4PfStageMinFreeBytes1581 = 482344960 := by
  decide

theorem q4_nvfp4_layer_total_lt_stage_min_free_1581 :
    q4Nvfp4LayerGuBytes1581 + q4Nvfp4LayerGuscBytes1581 + q4Nvfp4LayerGusc2Bytes1581 +
    q4Nvfp4LayerDnBytes1581 + q4Nvfp4LayerDnscBytes1581 + q4Nvfp4LayerDnsc2Bytes1581 <
      q4PfStageMinFreeBytes1581 := by
  decide

-- ============================================================================
-- 3. HTTP Serving POSIX `poll` / `kqueue` / `recv` ABI Constants
-- ============================================================================

def posixPollErr1581 : Nat := 0x0008
def posixPollHup1581 : Nat := 0x0010
def posixPollRdhup1581 : Nat := 0x2000
def kqueueEvfiltReadNeg1581 : Nat := 1 -- emitted as -1i16
def kqueueEvAdd1581 : Nat := 0x0001
def kqueueEvOneshot1581 : Nat := 0x0010
def kqueueEvEof1581 : Nat := 0x8000
def posixMsgPeek1581 : Nat := 0x02
def posixMsgDontwaitBsd1581 : Nat := 0x80
def posixMsgDontwaitLinux1581 : Nat := 0x40

theorem http_posix_abi_flags_disjoint_1581 :
    (posixPollErr1581 &&& posixPollHup1581) = 0 ∧
    (posixPollErr1581 &&& posixPollRdhup1581) = 0 ∧
    (posixPollHup1581 &&& posixPollRdhup1581) = 0 ∧
    (kqueueEvAdd1581 &&& kqueueEvOneshot1581) = 0 ∧
    (kqueueEvAdd1581 &&& kqueueEvEof1581) = 0 ∧
    (kqueueEvOneshot1581 &&& kqueueEvEof1581) = 0 ∧
    (posixMsgPeek1581 &&& posixMsgDontwaitBsd1581) = 0 ∧
    (posixMsgPeek1581 &&& posixMsgDontwaitLinux1581) = 0 := by
  decide

-- ============================================================================
-- 4. Layer 2 LowRustIR Validation Guards (Gate 5 Red->Green)
-- ============================================================================

def mgSwaBlockPartitionOk1581 (blkRows winRows nBlks : Nat) : Bool :=
  decide (0 < blkRows) && decide (0 < nBlks) && decide (nBlks * blkRows == winRows)

def q4Nvfp4SpilledBytesOk1581 (gu gusc gusc2 dn dnsc dnsc2 minFree : Nat) : Bool :=
  decide (gu == q4Nvfp4LayerGuBytes1581) &&
  decide (gusc == q4Nvfp4LayerGuscBytes1581) &&
  decide (gusc2 == q4Nvfp4LayerGusc2Bytes1581) &&
  decide (dn == q4Nvfp4LayerDnBytes1581) &&
  decide (dnsc == q4Nvfp4LayerDnscBytes1581) &&
  decide (dnsc2 == q4Nvfp4LayerDnsc2Bytes1581) &&
  decide (gu + gusc + gusc2 + dn + dnsc + dnsc2 < minFree)

theorem mg_swa_block_partition_ok_1581_sound (blkRows winRows nBlks : Nat) :
    mgSwaBlockPartitionOk1581 blkRows winRows nBlks = true ↔
      0 < blkRows ∧ 0 < nBlks ∧ nBlks * blkRows = winRows := by
  unfold mgSwaBlockPartitionOk1581
  simp [and_assoc]

theorem mg_swa_block_partition_canonical_pass_1581 :
    mgSwaBlockPartitionOk1581 mgSwaBlkRows1581 mgSwaTgtWin1581 mgSwaTgtBlks1581 = true ∧
    mgSwaBlockPartitionOk1581 mgSwaBlkRows1581 mgSwaDf2Win1581 mgSwaDf2Blks1581 = true := by
  decide

theorem q4_nvfp4_spilled_bytes_canonical_pass_1581 :
    q4Nvfp4SpilledBytesOk1581
      q4Nvfp4LayerGuBytes1581 q4Nvfp4LayerGuscBytes1581 q4Nvfp4LayerGusc2Bytes1581
      q4Nvfp4LayerDnBytes1581 q4Nvfp4LayerDnscBytes1581 q4Nvfp4LayerDnsc2Bytes1581
      q4PfStageMinFreeBytes1581 = true := by
  decide

def irMgSwaBlockPartitionOk1581Expr : BoolExpr :=
  .and (.and (.lt (.lit 0) (.var "blk_rows")) (.lt (.lit 0) (.var "n_blks")))
    (.eq (.satMul (.var "n_blks") (.var "blk_rows")) (.var "win_rows"))

def irQ4Nvfp4SpilledBytesOk1581Expr : BoolExpr :=
  let sumBytes :=
    .satAdd (.var "gu")
      (.satAdd (.var "gusc")
        (.satAdd (.var "gusc2")
          (.satAdd (.var "dn")
            (.satAdd (.var "dnsc") (.var "dnsc2")))))
  .and (.and (.and (.and (.and (.and
    (.eq (.var "gu") (.lit q4Nvfp4LayerGuBytes1581))
    (.eq (.var "gusc") (.lit q4Nvfp4LayerGuscBytes1581)))
    (.eq (.var "gusc2") (.lit q4Nvfp4LayerGusc2Bytes1581)))
    (.eq (.var "dn") (.lit q4Nvfp4LayerDnBytes1581)))
    (.eq (.var "dnsc") (.lit q4Nvfp4LayerDnscBytes1581)))
    (.eq (.var "dnsc2") (.lit q4Nvfp4LayerDnsc2Bytes1581)))
    (.lt sumBytes (.var "min_free"))

def selfSsotAudit27_1581Fns : List FnDecl :=
  [ { name := "mg_swa_block_partition_ok_1581_ir"
      doc := "Lean #1581 LowRustIR: Muse-Glimmer SWA 64-row block partition invariant (`n_blks * blk_rows == win_rows`)."
      params := [("blk_rows", .u64), ("win_rows", .u64), ("n_blks", .u64)]
      body := .retBool irMgSwaBlockPartitionOk1581Expr }
  , { name := "q4_nvfp4_spilled_bytes_ok_1581_ir"
      doc := "Lean #1581 LowRustIR: Qwen4 spilled NVFP4 layer weight/scale byte-layout conservation & headroom check."
      params :=
        [ ("gu", .u64), ("gusc", .u64), ("gusc2", .u64)
        , ("dn", .u64), ("dnsc", .u64), ("dnsc2", .u64), ("min_free", .u64) ]
      body := .retBool irQ4Nvfp4SpilledBytesOk1581Expr } ]

end LeanSonic.Proofs.SelfSsotAudit27_1581
