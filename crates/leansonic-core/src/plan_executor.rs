//! LeanSonic v3.0.0 — Layer 3 Thin Impure Execution Shell for Verified `PlanIR` Bytecode.
//!
//! Decodes compact 64-bit instruction words produced by Layer 1 (`spec/LeanSonic/Core/PlanIR.lean`
//! via `leansonic-lean-ffi`), enforces a fail-closed runtime Trace Guard matching
//! `verifyPlanCausalOrder`, and dispatches each instruction through `PlanBackend`
//! (either a deterministic host recorder or a thin CUDA Driver API backend).

use std::collections::BTreeSet;

/// Closed opcode table matching `spec/LeanSonic/Core/PlanIR.lean::PlanOpKind.code`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PlanIrOpcode {
    PrefillBf16Tc = 1,
    PrefillNvfp4StreamK = 2,
    PrefillI8Tc = 3,
    DecodeQ4Gemv = 4,
    MoeDualRegime = 5,
    RecordEvent = 6,
    WaitEvent = 7,
    EngramPrefetch = 8,
    EngramInject = 9,
}

impl PlanIrOpcode {
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::PrefillBf16Tc),
            2 => Some(Self::PrefillNvfp4StreamK),
            3 => Some(Self::PrefillI8Tc),
            4 => Some(Self::DecodeQ4Gemv),
            5 => Some(Self::MoeDualRegime),
            6 => Some(Self::RecordEvent),
            7 => Some(Self::WaitEvent),
            8 => Some(Self::EngramPrefetch),
            9 => Some(Self::EngramInject),
            _ => None,
        }
    }

    pub const fn is_compute(self) -> bool {
        matches!(
            self,
            Self::PrefillBf16Tc
                | Self::PrefillNvfp4StreamK
                | Self::PrefillI8Tc
                | Self::DecodeQ4Gemv
                | Self::MoeDualRegime
        )
    }
}

/// Decoded Layer 1 `PlanOp` instruction word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedPlanOp {
    pub opcode: PlanIrOpcode,
    pub visit_idx: u8,
    pub layer_id: u8,
    pub event_or_param: u8,
    pub grid_x: u16,
    pub block_x: u16,
    pub smem_opt_in: bool,
}

/// Fail-closed execution / Trace Guard errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanExecError {
    EmptyPlan,
    InvalidOpcode {
        op_idx: usize,
        raw_code: u8,
    },
    NonMonotonicVisit {
        op_idx: usize,
        prev: u8,
        cur: u8,
    },
    InvalidComputeDims {
        op_idx: usize,
        grid_x: u16,
        block_x: u16,
    },
    WaitWithoutPriorRecord {
        op_idx: usize,
        event_id: u8,
    },
    EngramInjectBeforePrefetch {
        op_idx: usize,
    },
    BackendFailed {
        op_idx: usize,
        message: String,
    },
}

/// Decode a compact 64-bit `Core/PlanIR.lean::encodePlanOp` word.
pub const fn decode_plan_op_word(word: u64) -> Option<DecodedPlanOp> {
    let raw_code = (word & 0xF) as u8;
    let Some(opcode) = PlanIrOpcode::from_code(raw_code) else {
        return None;
    };
    Some(DecodedPlanOp {
        opcode,
        visit_idx: ((word >> 4) & 0x3F) as u8,
        layer_id: ((word >> 10) & 0x3F) as u8,
        event_or_param: ((word >> 16) & 0xFF) as u8,
        grid_x: ((word >> 24) & 0xFFFF) as u16,
        block_x: ((word >> 40) & 0x7FF) as u16,
        smem_opt_in: ((word >> 51) & 1) != 0,
    })
}

/// Encode a `DecodedPlanOp` back to the exact 64-bit `Core/PlanIR.lean` wire format (`#926`).
pub const fn encode_plan_op_word(op: DecodedPlanOp) -> u64 {
    (op.opcode as u64)
        | (((op.visit_idx as u64) & 0x3F) << 4)
        | (((op.layer_id as u64) & 0x3F) << 10)
        | (((op.event_or_param as u64) & 0xFF) << 16)
        | ((op.grid_x as u64) << 24)
        | (((op.block_x as u64) & 0x7FF) << 40)
        | ((op.smem_opt_in as u64) << 51)
}

/// Impure Layer 3 backend hook receiving causally-verified PlanIR instructions.
pub trait PlanBackend {
    fn on_record_event(&mut self, op: DecodedPlanOp) -> Result<(), String>;
    fn on_wait_event(&mut self, op: DecodedPlanOp) -> Result<(), String>;
    fn on_engram_prefetch(&mut self, op: DecodedPlanOp) -> Result<(), String>;
    fn on_engram_inject(&mut self, op: DecodedPlanOp) -> Result<(), String>;
    fn on_launch_compute(&mut self, op: DecodedPlanOp) -> Result<(), String>;
}

/// Summary trace emitted by `PlanExecutor` for offline/online audit & Trace Guard receipts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanExecutionTrace {
    pub executed_ops: Vec<DecodedPlanOp>,
    pub events_recorded: Vec<u8>,
    pub events_waited: Vec<u8>,
    pub compute_launches: usize,
    pub engram_prefetched: bool,
    pub engram_injected: bool,
}

/// Deterministic zero-GPU recorder backend (used for dry-runs, CI, and Layer 1->Layer 3 tests).
#[derive(Debug, Default)]
pub struct RecordingPlanBackend {
    pub log: Vec<DecodedPlanOp>,
}

impl PlanBackend for RecordingPlanBackend {
    fn on_record_event(&mut self, op: DecodedPlanOp) -> Result<(), String> {
        self.log.push(op);
        Ok(())
    }

    fn on_wait_event(&mut self, op: DecodedPlanOp) -> Result<(), String> {
        self.log.push(op);
        Ok(())
    }

    fn on_engram_prefetch(&mut self, op: DecodedPlanOp) -> Result<(), String> {
        self.log.push(op);
        Ok(())
    }

    fn on_engram_inject(&mut self, op: DecodedPlanOp) -> Result<(), String> {
        self.log.push(op);
        Ok(())
    }

    fn on_launch_compute(&mut self, op: DecodedPlanOp) -> Result<(), String> {
        self.log.push(op);
        Ok(())
    }
}

/// Thin Layer 3 executor with a mandatory fail-closed causal Trace Guard.
pub struct PlanExecutor<B: PlanBackend> {
    pub backend: B,
}

impl<B: PlanBackend> PlanExecutor<B> {
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Decode, causally verify, and dispatch a slice of 64-bit `Core/PlanIR.lean` opcodes.
    pub fn execute_words(&mut self, words: &[u64]) -> Result<PlanExecutionTrace, PlanExecError> {
        if words.is_empty() {
            return Err(PlanExecError::EmptyPlan);
        }
        let mut recorded_events = BTreeSet::<u8>::new();
        let mut events_recorded = Vec::new();
        let mut events_waited = Vec::new();
        let mut executed_ops = Vec::with_capacity(words.len());
        let mut engram_prefetched = false;
        let mut engram_injected = false;
        let mut compute_launches = 0usize;
        let mut last_visit: Option<u8> = None;

        for (op_idx, &word) in words.iter().enumerate() {
            let Some(op) = decode_plan_op_word(word) else {
                return Err(PlanExecError::InvalidOpcode {
                    op_idx,
                    raw_code: (word & 0xF) as u8,
                });
            };
            if let Some(prev) = last_visit {
                if op.visit_idx < prev {
                    return Err(PlanExecError::NonMonotonicVisit {
                        op_idx,
                        prev,
                        cur: op.visit_idx,
                    });
                }
            }
            if op.opcode.is_compute() && (op.grid_x == 0 || op.block_x == 0 || op.block_x > 1024) {
                return Err(PlanExecError::InvalidComputeDims {
                    op_idx,
                    grid_x: op.grid_x,
                    block_x: op.block_x,
                });
            }

            let res = match op.opcode {
                PlanIrOpcode::RecordEvent => {
                    recorded_events.insert(op.event_or_param);
                    events_recorded.push(op.event_or_param);
                    self.backend.on_record_event(op)
                }
                PlanIrOpcode::WaitEvent => {
                    if !recorded_events.contains(&op.event_or_param) {
                        return Err(PlanExecError::WaitWithoutPriorRecord {
                            op_idx,
                            event_id: op.event_or_param,
                        });
                    }
                    events_waited.push(op.event_or_param);
                    self.backend.on_wait_event(op)
                }
                PlanIrOpcode::EngramPrefetch => {
                    engram_prefetched = true;
                    self.backend.on_engram_prefetch(op)
                }
                PlanIrOpcode::EngramInject => {
                    if !engram_prefetched {
                        return Err(PlanExecError::EngramInjectBeforePrefetch { op_idx });
                    }
                    engram_injected = true;
                    self.backend.on_engram_inject(op)
                }
                _ => {
                    compute_launches += 1;
                    self.backend.on_launch_compute(op)
                }
            };

            if let Err(message) = res {
                return Err(PlanExecError::BackendFailed { op_idx, message });
            }
            last_visit = Some(op.visit_idx);
            executed_ops.push(op);
        }

        Ok(PlanExecutionTrace {
            executed_ops,
            events_recorded,
            events_waited,
            compute_launches,
            engram_prefetched,
            engram_injected,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(
        opcode: PlanIrOpcode,
        visit_idx: u8,
        layer_id: u8,
        event_or_param: u8,
        grid_x: u16,
        block_x: u16,
        smem_opt_in: bool,
    ) -> u64 {
        encode_plan_op_word(DecodedPlanOp {
            opcode,
            visit_idx,
            layer_id,
            event_or_param,
            grid_x,
            block_x,
            smem_opt_in,
        })
    }

    #[test]
    fn roundtrips_64bit_plan_op_and_executes_valid_qwen4_engram_schedule() {
        let words = [
            op(PlanIrOpcode::EngramPrefetch, 0, 0, 1, 0, 0, false),
            op(PlanIrOpcode::RecordEvent, 0, 0, 1, 0, 0, false),
            op(PlanIrOpcode::PrefillNvfp4StreamK, 0, 0, 0, 110, 256, true),
            op(PlanIrOpcode::PrefillBf16Tc, 0, 1, 1, 32, 256, false),
            op(PlanIrOpcode::WaitEvent, 1, 1, 1, 0, 0, false),
            op(PlanIrOpcode::EngramInject, 1, 1, 1, 0, 0, false),
            op(PlanIrOpcode::MoeDualRegime, 1, 1, 2, 110, 256, false),
        ];
        let mut exec = PlanExecutor::new(RecordingPlanBackend::default());
        let trace = exec.execute_words(&words).expect("valid schedule");
        assert_eq!(trace.executed_ops.len(), 7);
        assert_eq!(trace.compute_launches, 3);
        assert_eq!(trace.events_recorded, vec![1]);
        assert_eq!(trace.events_waited, vec![1]);
        assert!(trace.engram_prefetched && trace.engram_injected);
        assert_eq!(exec.backend.log.len(), 7);
        assert!(trace.executed_ops[2].smem_opt_in);
        assert_eq!(trace.executed_ops[2].grid_x, 110);
    }

    #[test]
    fn trace_guard_rejects_planted_causal_order_and_dim_faults() {
        // 0: empty plan
        let mut exec = PlanExecutor::new(RecordingPlanBackend::default());
        assert_eq!(exec.execute_words(&[]), Err(PlanExecError::EmptyPlan));

        // 1: wait without prior record
        let w_wait = [op(PlanIrOpcode::WaitEvent, 0, 0, 1, 0, 0, false)];
        assert_eq!(
            exec.execute_words(&w_wait),
            Err(PlanExecError::WaitWithoutPriorRecord {
                op_idx: 0,
                event_id: 1
            })
        );

        // 2: engram inject before prefetch
        let w_engram = [
            op(PlanIrOpcode::EngramInject, 0, 0, 1, 0, 0, false),
            op(PlanIrOpcode::EngramPrefetch, 1, 1, 1, 0, 0, false),
        ];
        assert_eq!(
            exec.execute_words(&w_engram),
            Err(PlanExecError::EngramInjectBeforePrefetch { op_idx: 0 })
        );

        // 3: non-monotonic visit index
        let w_mono = [
            op(PlanIrOpcode::RecordEvent, 2, 2, 1, 0, 0, false),
            op(PlanIrOpcode::WaitEvent, 1, 1, 1, 0, 0, false),
        ];
        assert_eq!(
            exec.execute_words(&w_mono),
            Err(PlanExecError::NonMonotonicVisit {
                op_idx: 1,
                prev: 2,
                cur: 1
            })
        );

        // 4: zero-grid compute op
        let w_dim = [op(PlanIrOpcode::PrefillNvfp4StreamK, 0, 0, 0, 0, 256, true)];
        assert_eq!(
            exec.execute_words(&w_dim),
            Err(PlanExecError::InvalidComputeDims {
                op_idx: 0,
                grid_x: 0,
                block_x: 256
            })
        );

        // 5: unknown opcode 0
        assert_eq!(
            exec.execute_words(&[0u64]),
            Err(PlanExecError::InvalidOpcode {
                op_idx: 0,
                raw_code: 0
            })
        );
    }

    #[test]
    fn plan_executor_accepts_full_blackwell_blockx_1024_and_rejects_1025_926() {
        let op1024 = DecodedPlanOp {
            opcode: PlanIrOpcode::PrefillNvfp4StreamK,
            visit_idx: 3,
            layer_id: 7,
            event_or_param: 42,
            grid_x: 110,
            block_x: 1024,
            smem_opt_in: true,
        };
        let w1024 = encode_plan_op_word(op1024);
        let decoded = decode_plan_op_word(w1024).expect("decode ok");
        assert_eq!(
            decoded, op1024,
            "#926 block_x=1024 must roundtrip losslessly"
        );
        let mut exec = PlanExecutor::new(RecordingPlanBackend::default());
        let trace = exec
            .execute_words(&[w1024])
            .expect("block_x=1024 must execute");
        assert_eq!(trace.compute_launches, 1);
        assert_eq!(trace.executed_ops[0].block_x, 1024);
        assert!(trace.executed_ops[0].smem_opt_in);

        let op1025 = DecodedPlanOp {
            block_x: 1025,
            ..op1024
        };
        let w1025 = encode_plan_op_word(op1025);
        assert_eq!(
            exec.execute_words(&[w1025]),
            Err(PlanExecError::InvalidComputeDims {
                op_idx: 0,
                grid_x: 110,
                block_x: 1025
            })
        );
    }
}
