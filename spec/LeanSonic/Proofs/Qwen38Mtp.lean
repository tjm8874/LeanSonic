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

end LeanSonic.Proofs
