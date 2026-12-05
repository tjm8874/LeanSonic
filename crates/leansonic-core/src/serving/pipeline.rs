//! Typed Inference Glue Stage Pipeline (`Issue #458`).
//!
//! Enforces the canonical execution order across LeanSonic's major orthogonal features
//! without altering any hot CUDA kernel or 0-ULP behavior:
//! 1. `RequestParse`: OpenAI JSON request + `tool_choice` (`#447`) + `response_format` (`#454`)
//! 2. `PrefixRestore`: Sticky-Slot (`#438`) / Host-RAM `PromptParkPool` (`#398`) / NVMe Prefix Cache (`#455`)
//! 3. `VramAdmission`: Lean-verified `solve_vram_plan` + `VramBudgetLedger` (`#464` / `#468`)
//! 4. `LoopSchedule`: `T=1` / `T=2` / `Adaptive` Loop Halting (`#399` / `#456`)
//! 5. `SpecVerify`: `Standard` / `SelfLoop` / `Cascade2D` (`#457`) + `ReplaySSM` (`#449`)
//! 6. `LogitMask`: `enable_thinking: false` (`#450`) -> `tool_choice` (`#447`) -> `Grammar` (`#454`)

use crate::grammar::CompiledGrammar;
use crate::serving::ToolChoiceEnforcer;

/// Canonical ordered stages of the LeanSonic serving & decode glue pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlueStage {
    RequestParse,
    PrefixRestore,
    VramAdmission,
    LoopSchedule,
    SpecVerify,
    LogitMask,
}

impl GlueStage {
    #[inline]
    pub const fn nvtx_label(self) -> &'static str {
        match self {
            Self::RequestParse => "GlueStage::RequestParse",
            Self::PrefixRestore => "GlueStage::PrefixRestore",
            Self::VramAdmission => "GlueStage::VramAdmission",
            Self::LoopSchedule => "GlueStage::LoopSchedule",
            Self::SpecVerify => "GlueStage::SpecVerify",
            Self::LogitMask => "GlueStage::LogitMask",
        }
    }
}

/// Canonical stage order array (single source of truth for glue ordering).
pub const CANONICAL_GLUE_STAGES: [GlueStage; 6] = [
    GlueStage::RequestParse,
    GlueStage::PrefixRestore,
    GlueStage::VramAdmission,
    GlueStage::LoopSchedule,
    GlueStage::SpecVerify,
    GlueStage::LogitMask,
];

/// Zero-cost state cursor enforcing canonical monotonic progression through `CANONICAL_GLUE_STAGES`.
pub struct GlueStageCursor {
    idx: usize,
    #[cfg(feature = "nvtx")]
    _nvtx_guard: Option<crate::nvtx::NvtxRangeGuard>,
}

impl GlueStageCursor {
    #[inline]
    pub const fn new() -> Self {
        Self {
            idx: 0,
            #[cfg(feature = "nvtx")]
            _nvtx_guard: None,
        }
    }

    #[inline]
    pub const fn current(&self) -> GlueStage {
        CANONICAL_GLUE_STAGES[self.idx]
    }

    /// Advance cursor to `stage`, asserting monotonic canonical ordering.
    #[inline]
    pub fn enter(&mut self, stage: GlueStage) {
        let target = CANONICAL_GLUE_STAGES
            .iter()
            .position(|&s| s == stage)
            .expect("valid GlueStage");
        debug_assert!(
            target >= self.idx,
            "GlueStage ordering violation: {:?} -> {:?}",
            CANONICAL_GLUE_STAGES[self.idx],
            stage
        );
        self.idx = target;
        #[cfg(feature = "nvtx")]
        {
            self._nvtx_guard = None;
            self._nvtx_guard = Some(crate::nvtx::push_static(stage.nvtx_label()));
        }
    }
}

impl Default for GlueStageCursor {
    fn default() -> Self {
        Self::new()
    }
}

/// Unified logit-masking stage composing:
/// 1. `ToolChoiceEnforcer` (`enable_thinking: false` `#450` + `tool_choice` `#447`)
/// 2. `CompiledGrammar` (`response_format: json_schema` / tool grammar `#454`)
///
/// When both are absent/no-op, logits are left bit-for-bit untouched (`0-ULP`).
pub struct LogitMaskPipeline<'a> {
    pub tool_enforcer: Option<&'a ToolChoiceEnforcer>,
    pub grammar: Option<&'a mut CompiledGrammar>,
}

impl<'a> LogitMaskPipeline<'a> {
    /// Apply all active logit masks in canonical deterministic order (`#450 -> #447 -> #454`).
    pub fn apply(&mut self, logits: &mut [f32]) {
        let _nvtx = crate::nvtx_range!("GlueStage::LogitMask");
        if let Some(enforcer) = self.tool_enforcer {
            enforcer.apply_logits_mask(logits);
        }
        if let Some(grammar) = self.grammar.as_deref_mut() {
            let bitset = grammar.allow_bitset();
            bitset.apply_to_logits(logits);
        }
    }

    /// Notify active stateful masks of the emitted token ID.
    pub fn on_token_emitted(
        tool_enforcer: Option<&mut ToolChoiceEnforcer>,
        grammar: Option<&mut CompiledGrammar>,
        token_id: usize,
    ) {
        if let Some(enforcer) = tool_enforcer {
            enforcer.observe_token(token_id);
        }
        if let Some(grammar) = grammar {
            let _ = grammar.advance_token(token_id as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{GrammarState, JsonSchema};
    use crate::serving::ToolChoice;

    #[test]
    fn logit_mask_pipeline_is_0ulp_noop_when_inactive() {
        let orig = vec![-1.25f32, 0.5, 3.75, 2.0];
        let mut logits = orig.clone();
        let mut pipe = LogitMaskPipeline {
            tool_enforcer: None,
            grammar: None,
        };
        pipe.apply(&mut logits);
        for (a, b) in orig.iter().zip(logits.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn logit_mask_pipeline_composes_thinking_guard_tool_choice_and_grammar() {
        let mut vocab: Vec<Vec<u8>> = (0u8..128u8).map(|b| vec![b]).collect();
        vocab.push(Vec::new()); // 128: think open
        vocab.push(Vec::new()); // 129: EOS
        let schema = JsonSchema::Const("true".to_string());
        let mut cg =
            CompiledGrammar::new(GrammarState::from_json_schema(schema), vocab, vec![129], 8);
        let enforcer = ToolChoiceEnforcer::new(
            Some(ToolChoice::Auto),
            vec![],
            true,
            None,
            vec![128], // suppress think_open (#450)
        );
        let mut logits = vec![1.0f32; 130];
        logits[128] = 99.0; // think_open has highest raw logit
        logits[b't' as usize] = 2.5; // only grammar-valid first byte

        let mut pipe = LogitMaskPipeline {
            tool_enforcer: Some(&enforcer),
            grammar: Some(&mut cg),
        };
        pipe.apply(&mut logits);
        assert!(logits[128].is_infinite() && logits[128].is_sign_negative());
        assert_eq!(logits[b't' as usize].to_bits(), 2.5f32.to_bits());
        assert!(logits[b'f' as usize].is_infinite() && logits[b'f' as usize].is_sign_negative());
        assert_eq!(CANONICAL_GLUE_STAGES.len(), 6);
    }
}
