/-
  LeanSonic — Qwen3.8-Flash-Next built-in MTP drafter (`kernels/qwen38_mtp_sm120.cu`, #248).

  The MTP decoder layer reuses the `qwen38_sm120.cu` kernels (already covered by
  `cycle3Qwen38KernelSuite`); these are the two input-fusion kernels it adds, the draft
  argmax/confidence kernel and the batched prompt warm-up kernels (#306), with the
  `ptxas -v` resources of the `sm_120a` build (0 stack, 0 spills).
-/
import LeanSonic.Axioms

namespace LeanSonic.Proofs

/-- Gemma RMSNorm over 2,560 or 10,240 values (`Grid: (1, 1)`, `Block: 256`). -/
def kQ38MtpRmsnorm : KernelResourceSpec :=
  { name := "q38_mtp_rmsnorm", threadsPerCta := 256, rawRegsPerThread := 40,
    userSmemPerCtaBytes := 36, smemAlignPadBytes := 0, ctasPerSm := 6,
    clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- `hc[s, d] += e[d]` over the four hyper-connection streams (`Grid: (40, 1)`, `Block: 256`). -/
def kQ38MtpAddBcast4 : KernelResourceSpec :=
  { name := "q38_mtp_add_bcast4", threadsPerCta := 256, rawRegsPerThread := 12,
    userSmemPerCtaBytes := 0, smemAlignPadBytes := 0, ctasPerSm := 6,
    clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- Draft argmax plus its top-1 softmax probability in one online-softmax pass over the
`248,320` logits (#306 confidence gate; `Grid: (1, 1)`, `Block: 1024`, `384` B static smem). -/
def kQ38MtpArgmaxConf : KernelResourceSpec :=
  { name := "q38_mtp_argmax_conf", threadsPerCta := 1024, rawRegsPerThread := 22,
    userSmemPerCtaBytes := 384, smemAlignPadBytes := 0, ctasPerSm := 1,
    clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- Batched prompt warm-up of the drafter KV (#306): RMSNorm over `rows` strided vectors
(`Grid: (1, rows)`, `Block: 256`). -/
def kQ38MtpRmsnormRows : KernelResourceSpec :=
  { name := "q38_mtp_rmsnorm_rows", threadsPerCta := 256, rawRegsPerThread := 40,
    userSmemPerCtaBytes := 36, smemAlignPadBytes := 0, ctasPerSm := 6,
    clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- `hc[r, s, d] += e[r, d]` for `rows` rows (`Grid: (40, rows)`, `Block: 256`). -/
def kQ38MtpAddBcast4Rows : KernelResourceSpec :=
  { name := "q38_mtp_add_bcast4_rows", threadsPerCta := 256, rawRegsPerThread := 12,
    userSmemPerCtaBytes := 0, smemAlignPadBytes := 0, ctasPerSm := 6,
    clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- Compact draft vocabulary head (#306 Step 2): logits of the selected `lm_head` rows, one warp
per row (`Grid: (ceil(n / 8), 1)`, `Block: 256`, `11,520` B static smem for `x` staged at a bank-conflict-free stride of 9 `float4`s per group). -/
def kQ38MtpQ4GemvRows : KernelResourceSpec :=
  { name := "q38_mtp_q4_gemv_rows", threadsPerCta := 256, rawRegsPerThread := 37,
    userSmemPerCtaBytes := 11520, smemAlignPadBytes := 0, ctasPerSm := 4,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- Argmax and top-1 probability over the compact logits (`Grid: (1, 1)`, `Block: 1024`). -/
def kQ38MtpArgmaxConfRows : KernelResourceSpec :=
  { name := "q38_mtp_argmax_conf_rows", threadsPerCta := 1024, rawRegsPerThread := 32,
    userSmemPerCtaBytes := 384, smemAlignPadBytes := 0, ctasPerSm := 1,
    clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false }

def qwen38MtpKernelSuite : List KernelResourceSpec :=
  [kQ38MtpRmsnorm, kQ38MtpAddBcast4, kQ38MtpArgmaxConf, kQ38MtpRmsnormRows, kQ38MtpAddBcast4Rows,
   kQ38MtpQ4GemvRows, kQ38MtpArgmaxConfRows]

theorem qwen38_mtp_kernels_valid :
    (qwen38MtpKernelSuite.all checkSm120Kernel) = true := by
  decide

-- ============================================================================
-- Issue #901: DMTP Tail-2048 Prefill Tap Capture Window Intersection & VRAM Cap
-- ============================================================================

/-- Tail tap window capacity clamped to `[32, 2048]` rows (`≤ 100 MiB` at `51,200 B/row`; `#901`/`#1712`). -/
def dmtpTailTapCap901 (width : Nat) : Nat :=
  max 32 (min width 2048)

/-- Intersection start `first = min(chunkEnd, max(chunkStart, totalEnd - 2048))` (`#901`). -/
def dmtpTailTapFirst901 (chunkStart chunkEnd totalEnd : Nat) : Nat :=
  min chunkEnd (max chunkStart (totalEnd - 2048))

/-- **DMTP Tail-2048 Prefill Tap Window Intersection, Bounds & 100 MiB Cap Theorem (`#901`)**:
    For any prefill chunk `[chunkStart, chunkEnd)` with `chunkStart ≤ chunkEnd ≤ totalEnd` and
    chunk length `chunkEnd - chunkStart ≤ width`:
    1. `skip = first - chunkStart` and `take = chunkEnd - first` satisfy `skip + take = chunkEnd - chunkStart`
       (never out-of-bounds of `bb.d_b_hc`).
    2. `take ≤ 2048` and `take ≤ dmtpTailTapCap901 width` (never out-of-bounds of `hook.d_taps`).
    3. Captured row buffer size `dmtpTailTapCap901 width * 51200 ≤ 104,857,600 B` (`100 MiB`),
       saving `700 MiB` vs `16,384 × 51,200 = 838,860,800 B` (`800 MiB`).
    4. Every captured absolute position `p ∈ [first, chunkEnd)` lies strictly inside
       `[totalEnd - 2048, totalEnd)`. -/
theorem dmtp_tail_tap_window_bounds_and_vram_cap_901
    (width chunkStart chunkEnd totalEnd p : Nat)
    (hChunkOrd : chunkStart ≤ chunkEnd)
    (hEndLe : chunkEnd ≤ totalEnd)
    (hChunkWidth : chunkEnd - chunkStart ≤ width) :
    let first := dmtpTailTapFirst901 chunkStart chunkEnd totalEnd
    let skip := first - chunkStart
    let take := chunkEnd - first
    skip + take = chunkEnd - chunkStart ∧
    take ≤ 2048 ∧
    take ≤ dmtpTailTapCap901 width ∧
    dmtpTailTapCap901 width * (5 * 2560 * 4) ≤ 100 * 1024 * 1024 ∧
    (first ≤ p ∧ p < chunkEnd → totalEnd - 2048 ≤ p ∧ p < totalEnd) := by
  dsimp only
  unfold dmtpTailTapFirst901 dmtpTailTapCap901
  omega

-- ============================================================================
-- Issue #902: DMTP Adaptive Policy Capture-Exclusion EMA Separation
-- ============================================================================

/-- Observable counter/EMA state of `DmtpAdaptivePolicy::observe_with_capture` (`#902`). -/
structure DmtpPolicyObsState902 where
  totalCycles : Nat
  dmtpCycles : Nat
  validRateSamples : Nat
  skippedCaptureObs : Nat
  acceptedTotal : Nat
  verifyEmaMilli : Nat
  rateEmaMilli : Nat
  deriving Repr, DecidableEq

/-- Transition model of `DmtpAdaptivePolicy::observe_with_capture` (`#902`):
    when `captured = true`, latency & throughput EMAs stay unchanged (`verifyEmaMilli`,
    `rateEmaMilli`, `validRateSamples` frozen) while `totalCycles`, `dmtpCycles`,
    `acceptedTotal`, and `skippedCaptureObs` still advance; when `captured = false`
    (replay or Graph-OFF eager), EMAs and `validRateSamples` update normally. -/
def dmtpPolicyObserveStep902
    (s : DmtpPolicyObsState902)
    (accepted newVerifyEmaMilli newRateEmaMilli : Nat)
    (captured : Bool) : DmtpPolicyObsState902 :=
  { totalCycles := s.totalCycles + 1
    dmtpCycles := s.dmtpCycles + 1
    validRateSamples := if captured then s.validRateSamples else s.validRateSamples + 1
    skippedCaptureObs := if captured then s.skippedCaptureObs + 1 else s.skippedCaptureObs
    acceptedTotal := s.acceptedTotal + accepted
    verifyEmaMilli := if captured then s.verifyEmaMilli else newVerifyEmaMilli
    rateEmaMilli := if captured then s.rateEmaMilli else newRateEmaMilli }

/-- **DMTP Capture-Exclusion EMA Separation Theorem (`#902`)**:
    1. On a capture step (`captured = true`), any arbitrary capture latency (`newVerifyEmaMilli`,
       `newRateEmaMilli`) leaves `verifyEmaMilli`, `rateEmaMilli`, and `validRateSamples` strictly
       unchanged, while `totalCycles`, `dmtpCycles`, `acceptedTotal`, and `skippedCaptureObs`
       still record every execution and acceptance event.
    2. On a non-capture step (`captured = false`, Graph replay or Graph-OFF eager), `verifyEmaMilli`
       and `rateEmaMilli` update normally, `validRateSamples` increments by `1`, and
       `skippedCaptureObs` is unchanged.
    3. Conservation invariant: `validRateSamples + skippedCaptureObs` always increases by `1` per
       observation regardless of `captured`. -/
theorem dmtp_capture_obs_separates_ema_from_accept_902
    (s : DmtpPolicyObsState902)
    (accepted v1 r1 v2 r2 : Nat) :
    let sc1 := dmtpPolicyObserveStep902 s accepted v1 r1 true
    let sc2 := dmtpPolicyObserveStep902 s accepted v2 r2 true
    let sr := dmtpPolicyObserveStep902 s accepted v1 r1 false
    sc1.verifyEmaMilli = s.verifyEmaMilli ∧
    sc1.rateEmaMilli = s.rateEmaMilli ∧
    sc1.validRateSamples = s.validRateSamples ∧
    sc1 = sc2 ∧
    sc1.totalCycles = s.totalCycles + 1 ∧
    sc1.acceptedTotal = s.acceptedTotal + accepted ∧
    sc1.skippedCaptureObs = s.skippedCaptureObs + 1 ∧
    sr.verifyEmaMilli = v1 ∧
    sr.rateEmaMilli = r1 ∧
    sr.validRateSamples = s.validRateSamples + 1 ∧
    sr.skippedCaptureObs = s.skippedCaptureObs ∧
    sc1.validRateSamples + sc1.skippedCaptureObs = s.validRateSamples + s.skippedCaptureObs + 1 ∧
    sr.validRateSamples + sr.skippedCaptureObs = s.validRateSamples + s.skippedCaptureObs + 1 := by
  simp [dmtpPolicyObserveStep902]
  omega

end LeanSonic.Proofs
