/-
  LeanSonic — HTTP Disconnect POLLRDHUP Probe & Slowloris Cumulative Ingress Bounds (#1171)
  =========================================================================================
  Formalizes two clean-room HTTP/1.1 serving boundary hardening invariants:
  1. Non-mutating peer disconnect detection behind unread/pipelined bytes (`isPeerDisconnectedProbe1171Spec`):
     When `recv(..., MSG_PEEK | MSG_DONTWAIT)` returns `> 0` because trailing or pipelined bytes
     remain unread in the kernel receive buffer, probing `POLLRDHUP | POLLHUP | POLLERR` (Linux)
     or `EVFILT_READ` `EV_EOF` (macOS) detects peer FIN/RST without consuming a single unread byte
     and without false-disconnecting live pipelined clients.
  2. Cumulative HTTP ingress deadline and minimum body throughput guard
     (`httpHeaderDeadlineExceeded1171Spec`, `httpIngressBudgetExceeded1171Spec`):
     Prevents Slowloris trickle connections from holding `SERVE_MAX_HTTP_STREAMS` worker threads
     indefinitely by enforcing both a hard cumulative duration ceiling and a post-grace minimum
     bytes-per-second floor.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.HttpDisconnectAndSlowloris1171

open LeanSonic.Core.LowRustIR

/-- Per-read socket timeout in seconds (`#1171`). -/
def httpReadTimeoutSecs1171 : Nat := 10

/-- Maximum HTTP request header size in bytes (`16 KiB`, `#1171`). -/
def httpMaxHeaderBytes1171 : Nat := 16384

/-- Maximum cumulative duration in milliseconds to finish reading HTTP request headers (`10 s`, `#1171`). -/
def httpMaxHeaderDurationMs1171 : Nat := 10000

/-- Minimum sustained HTTP body ingress rate in bytes/sec enforced after grace window (`1 KiB/s`, `#1171`). -/
def httpMinBodyRateBps1171 : Nat := 1024

/-- Initial grace window in milliseconds before enforcing `httpMinBodyRateBps1171` (`2 s`, `#1171`). -/
def httpBodyRateGraceMs1171 : Nat := 2000

/-- Hard cumulative duration ceiling in milliseconds for HTTP request body ingress (`60 s`, `#1171`). -/
def httpMaxBodyDurationMs1171 : Nat := 60000

/-- Pure peer disconnect decision predicate (`#1171`).
    Returns `true` on clean EOF (`recvEof`), fatal recv error (`recvFatalErr`), OR when unread
    bytes sit in the receive buffer (`recvHasUnread`) while the kernel signals half-close/hangup/error
    (`pollRdhup || pollHup || pollErr`). -/
def isPeerDisconnectedProbe1171Spec
    (recvEof recvFatalErr recvHasUnread pollRdhup pollHup pollErr : Bool) : Bool :=
  recvEof || recvFatalErr || (recvHasUnread && (pollRdhup || pollHup || pollErr))

/-- Pure cumulative HTTP header deadline check (`#1171`). -/
def httpHeaderDeadlineExceeded1171Spec (elapsedMs maxHeaderMs : Nat) : Bool :=
  decide (maxHeaderMs ≤ elapsedMs)

/-- Pure cumulative HTTP body ingress Slowloris budget check (`#1171`).
    Exceeded iff `elapsedMs ≥ maxMs` OR (`elapsedMs ≥ graceMs` AND `bytesRead * 1000 < elapsedMs * minBps`). -/
def httpIngressBudgetExceeded1171Spec
    (elapsedMs bytesRead maxMs graceMs minBps : Nat) : Bool :=
  decide (maxMs ≤ elapsedMs) ||
  (decide (graceMs ≤ elapsedMs) && decide (bytesRead * 1000 < elapsedMs * minBps))

/-- **Theorem 1 (`peer_disconnected_behind_unread_bytes_1171`, Issue #1171)**:
    Even when unread/pipelined bytes mask `recv == 0` (`recvEof = false`, `recvFatalErr = false`,
    `recvHasUnread = true`), ANY of `pollRdhup`, `pollHup`, or `pollErr` triggers disconnect. -/
theorem peer_disconnected_behind_unread_bytes_1171
    (pollRdhup pollHup pollErr : Bool)
    (hSig : pollRdhup = true ∨ pollHup = true ∨ pollErr = true) :
    isPeerDisconnectedProbe1171Spec false false true pollRdhup pollHup pollErr = true := by
  unfold isPeerDisconnectedProbe1171Spec
  rcases hSig with h | h | h <;> simp [h]

/-- **Theorem 2 (`peer_alive_with_pipelined_unread_not_disconnected_1171`, Issue #1171)**:
    A live client with pipelined unread bytes (`recvHasUnread = true`) and no kernel hangup/error
    signals (`pollRdhup = pollHup = pollErr = false`) is NEVER falsely flagged as disconnected. -/
theorem peer_alive_with_pipelined_unread_not_disconnected_1171 :
    isPeerDisconnectedProbe1171Spec false false true false false false = false := by
  rfl

/-- **Theorem 3 (`http_ingress_hard_cap_exceeded_1171`, Issue #1171)**:
    Once cumulative elapsed time reaches `maxMs`, body ingress is unconditionally rejected
    regardless of `bytesRead` or `minBps`. -/
theorem http_ingress_hard_cap_exceeded_1171
    (elapsedMs bytesRead maxMs graceMs minBps : Nat)
    (hCap : maxMs ≤ elapsedMs) :
    httpIngressBudgetExceeded1171Spec elapsedMs bytesRead maxMs graceMs minBps = true := by
  unfold httpIngressBudgetExceeded1171Spec
  simp [hCap]

/-- **Theorem 4 (`http_ingress_slow_drip_rejected_after_grace_1171`, Issue #1171)**:
    After the grace window (`graceMs ≤ elapsedMs`), any slow-drip stream whose cumulative rate
    falls below `minBps` (`bytesRead * 1000 < elapsedMs * minBps`) is strictly rejected. -/
theorem http_ingress_slow_drip_rejected_after_grace_1171
    (elapsedMs bytesRead maxMs graceMs minBps : Nat)
    (hGrace : graceMs ≤ elapsedMs)
    (hSlow : bytesRead * 1000 < elapsedMs * minBps) :
    httpIngressBudgetExceeded1171Spec elapsedMs bytesRead maxMs graceMs minBps = true := by
  unfold httpIngressBudgetExceeded1171Spec
  simp [hGrace, hSlow]

/-- **Theorem 5 (`http_ingress_budget_monotone_in_elapsed_1171`, Issue #1171)**:
    For fixed `bytesRead`, once ingress budget is exceeded at `elapsed1`, it remains exceeded at
    every later timestamp `elapsed2 ≥ elapsed1`. -/
theorem http_ingress_budget_monotone_in_elapsed_1171
    (elapsed1 elapsed2 bytesRead maxMs graceMs minBps : Nat)
    (hLe : elapsed1 ≤ elapsed2)
    (hExc : httpIngressBudgetExceeded1171Spec elapsed1 bytesRead maxMs graceMs minBps = true) :
    httpIngressBudgetExceeded1171Spec elapsed2 bytesRead maxMs graceMs minBps = true := by
  unfold httpIngressBudgetExceeded1171Spec at hExc ⊢
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hExc ⊢
  rcases hExc with hCap | ⟨hGr, hSlow⟩
  · exact Or.inl (Nat.le_trans hCap hLe)
  · refine Or.inr ⟨Nat.le_trans hGr hLe, ?_⟩
    exact Nat.lt_of_lt_of_le hSlow (Nat.mul_le_mul_right minBps hLe)

/-! ### Layer 2 `LowRustIR` Guard Functions (`#1171`) -/

def irIsPeerDisconnectedProbe1171Expr : BoolExpr :=
  .or
    (.or (.var "recv_eof") (.var "recv_fatal_err"))
    (.and
      (.var "recv_has_unread")
      (.or (.or (.var "poll_rdhup") (.var "poll_hup")) (.var "poll_err")))

def irIsPeerDisconnectedProbe1171Fn : FnDecl :=
  { name := "is_peer_disconnected_probe_1171_ir"
    doc := "Lean SSOT #1171: detect TCP peer disconnect on EOF, fatal recv error, or POLLRDHUP/POLLHUP/POLLERR behind unread MSG_PEEK bytes without consuming unread bytes."
    params :=
      [ ("recv_eof", .bool)
      , ("recv_fatal_err", .bool)
      , ("recv_has_unread", .bool)
      , ("poll_rdhup", .bool)
      , ("poll_hup", .bool)
      , ("poll_err", .bool) ]
    body := .retBool irIsPeerDisconnectedProbe1171Expr }

def irHttpHeaderDeadlineExceeded1171Expr : BoolExpr :=
  .le (.var "max_header_ms") (.var "elapsed_ms")

def irHttpHeaderDeadlineExceeded1171Fn : FnDecl :=
  { name := "http_header_deadline_exceeded_1171_ir"
    doc := "Lean SSOT #1171: reject HTTP header read with 408 Request Timeout once cumulative elapsed_ms >= max_header_ms."
    params :=
      [ ("elapsed_ms", .u64)
      , ("max_header_ms", .u64) ]
    body := .retBool irHttpHeaderDeadlineExceeded1171Expr }

def irHttpIngressBudgetExceeded1171Expr : BoolExpr :=
  .or
    (.le (.var "max_ms") (.var "elapsed_ms"))
    (.and
      (.le (.var "grace_ms") (.var "elapsed_ms"))
      (.lt (.satMul (.var "bytes_read") (.lit 1000)) (.satMul (.var "elapsed_ms") (.var "min_bps"))))

def irHttpIngressBudgetExceeded1171Fn : FnDecl :=
  { name := "http_ingress_budget_exceeded_1171_ir"
    doc := "Lean SSOT #1171: reject Slowloris HTTP body ingress with 408 Request Timeout when cumulative elapsed_ms >= max_ms or post-grace rate < min_bps."
    params :=
      [ ("elapsed_ms", .u64)
      , ("bytes_read", .u64)
      , ("max_ms", .u64)
      , ("grace_ms", .u64)
      , ("min_bps", .u64) ]
    body := .retBool irHttpIngressBudgetExceeded1171Expr }

def httpDisconnectAndSlowloris1171Fns : List FnDecl :=
  [ irIsPeerDisconnectedProbe1171Fn
  , irHttpHeaderDeadlineExceeded1171Fn
  , irHttpIngressBudgetExceeded1171Fn ]

/-- **Theorem 6 (`ir_http_disconnect_and_slowloris_1171_exact`, Issue #1171 — Exact LowRustIR Parity)**:
    All 3 HTTP disconnect & Slowloris `LowRustIR` guards match their Lean 4 specifications
    (under bounded non-overflowing ingress counters). -/
theorem ir_http_disconnect_and_slowloris_1171_exact
    (recvEof recvFatalErr recvHasUnread pollRdhup pollHup pollErr : Bool)
    (elapsedMs bytesRead maxHeaderMs maxMs graceMs minBps : Nat)
    (hNoOv1 : bytesRead * 1000 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat)
    (hNoOv2 : elapsedMs * minBps ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "elapsed_ms" then elapsedMs
          else if s == "bytes_read" then bytesRead
          else if s == "max_header_ms" then maxHeaderMs
          else if s == "max_ms" then maxMs
          else if s == "grace_ms" then graceMs
          else if s == "min_bps" then minBps
          else 0
        boolVal := fun s =>
          if s == "recv_eof" then recvEof
          else if s == "recv_fatal_err" then recvFatalErr
          else if s == "recv_has_unread" then recvHasUnread
          else if s == "poll_rdhup" then pollRdhup
          else if s == "poll_hup" then pollHup
          else if s == "poll_err" then pollErr
          else false }
    evalBool env irIsPeerDisconnectedProbe1171Expr =
      isPeerDisconnectedProbe1171Spec
        recvEof recvFatalErr recvHasUnread pollRdhup pollHup pollErr ∧
    evalBool env irHttpHeaderDeadlineExceeded1171Expr =
      httpHeaderDeadlineExceeded1171Spec elapsedMs maxHeaderMs ∧
    evalBool env irHttpIngressBudgetExceeded1171Expr =
      httpIngressBudgetExceeded1171Spec elapsedMs bytesRead maxMs graceMs minBps := by
  have h1000 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1000 = 1000 := by decide
  have hm1 : LeanSonic.Core.HardwareAxioms.satMul64 bytesRead 1000 = bytesRead * 1000 := by
    unfold LeanSonic.Core.HardwareAxioms.satMul64
    exact Nat.min_eq_right hNoOv1
  have hm2 : LeanSonic.Core.HardwareAxioms.satMul64 elapsedMs minBps = elapsedMs * minBps := by
    unfold LeanSonic.Core.HardwareAxioms.satMul64
    exact Nat.min_eq_right hNoOv2
  simp [irIsPeerDisconnectedProbe1171Expr, irHttpHeaderDeadlineExceeded1171Expr,
    irHttpIngressBudgetExceeded1171Expr, isPeerDisconnectedProbe1171Spec,
    httpHeaderDeadlineExceeded1171Spec, httpIngressBudgetExceeded1171Spec,
    evalBool, evalU64, h1000, hm1, hm2]

end LeanSonic.Proofs.HttpDisconnectAndSlowloris1171
