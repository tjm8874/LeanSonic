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

use crate::generated_low_ir::{
    glue_stage_can_enter_1129_ir, script_classify_codepoint_1129_ir,
    script_guard_can_observe_hit_1129_ir, script_guard_fence_closes_1129_ir,
    script_guard_inline_reset_newline_1129_ir, script_guard_is_fence_char_1129_ir,
    script_guard_is_fence_run_1129_ir, script_guard_is_inline_toggle_1129_ir,
    script_guard_mask_active_1129_ir, script_guard_should_commit_run_1129_ir,
    script_guard_within_unlock_window_1129_ir, script_is_bmp_han_1129_ir,
    script_is_ext_han_1129_ir, script_is_foreign_blocked_ja_1129_ir,
    script_is_joyo_ext_han_1129_ir, think_close_is_quoted_literal_1129_ir,
    think_close_needs_lookahead_1129_ir, think_fence_toggle_1276_ir,
    think_finish_closes_tag_1129_ir, think_has_full_close_len_1129_ir,
    think_has_pending_bytes_1129_ir, think_has_trailing_visible_1129_ir,
    think_inline_code_toggle_1276_ir, think_is_quote_delim_1129_ir,
    think_prefix_keep_bound_1129_ir, think_quote_parity_next_1129_ir,
    think_route_to_reasoning_1129_ir, think_single_quote_opens_1129_ir,
    think_text_close_allowed_1276_ir,
};
use crate::generated_spec::{
    GLUE_STAGE_COUNT_SSOT, SCRIPT_GUARD_UNLOCK_WINDOW_TOKENS_SSOT, SCRIPT_KIND_COUNT_SSOT,
};
use crate::grammar::{AllowBitset, CompiledGrammar};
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
pub const CANONICAL_GLUE_STAGES: [GlueStage; GLUE_STAGE_COUNT_SSOT] = [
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

    /// Advance cursor to `stage`, asserting Lean-verified monotonic canonical ordering (`#1129`).
    #[inline]
    pub fn enter(&mut self, stage: GlueStage) {
        let target = CANONICAL_GLUE_STAGES
            .iter()
            .position(|&s| s == stage)
            .expect("valid GlueStage");
        assert!(
            glue_stage_can_enter_1129_ir(self.idx as u64, target as u64),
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

    /// Fallible checked stage transition backed by Lean 4 `glue_stage_can_enter_1129_ir` (`#1129`).
    #[inline]
    pub fn try_enter(&mut self, stage: GlueStage) -> Result<(), &'static str> {
        let target = CANONICAL_GLUE_STAGES
            .iter()
            .position(|&s| s == stage)
            .ok_or("invalid GlueStage")?;
        if !glue_stage_can_enter_1129_ir(self.idx as u64, target as u64) {
            return Err("GlueStage ordering violation");
        }
        self.idx = target;
        #[cfg(feature = "nvtx")]
        {
            self._nvtx_guard = None;
            self._nvtx_guard = Some(crate::nvtx::push_static(stage.nvtx_label()));
        }
        Ok(())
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

// =============================================================================
// Issue #585 Part 1: Sticky `</think>` Stream & Non-Stream Parser (`EMPTY-0229`)
// =============================================================================

const THINK_CLOSE_TAG: &[u8] = b"</think>";

#[inline]
fn is_quote_delim(b: u8) -> bool {
    think_is_quote_delim_1129_ir(b as u64)
}

/// Returns the length (`0..=7`) of the longest suffix of `buf` that is a proper prefix
/// of `</think>` (ASCII case-insensitive).
fn longest_think_close_prefix_suffix(buf: &[u8]) -> usize {
    let max_k = think_prefix_keep_bound_1129_ir(buf.len() as u64) as usize;
    for k in (1..=max_k).rev() {
        if buf[buf.len() - k..].eq_ignore_ascii_case(&THINK_CLOSE_TAG[..k]) {
            return k;
        }
    }
    0
}

fn find_think_close_ascii_ci(buf: &[u8]) -> Option<usize> {
    if !think_has_full_close_len_1129_ir(buf.len() as u64) {
        return None;
    }
    buf.windows(THINK_CLOSE_TAG.len())
        .position(|w| w.eq_ignore_ascii_case(THINK_CLOSE_TAG))
}

/// Outcome of pushing a token/chunk into `ThinkTagStreamParser`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkPushOutcome {
    pub emitted_reasoning: usize,
    pub emitted_visible: usize,
    pub closed_thinking: bool,
}

/// Streaming & non-streaming `<think>...</think>` parser hardened against sticky suffixes
/// (e.g. `` </think>```python ``, `</think>"answer"`, `</think>{...}`), cross-chunk splits
/// (`</thi` + `nk>``` `), and quoted literal `"</think>"` / `` `</think>` `` mentions inside
/// reasoning prose (`Issue #585`).
#[derive(Debug, Clone)]
pub struct ThinkTagStreamParser {
    in_thinking: bool,
    token_id_authoritative: bool,
    pending: Vec<u8>,
    last_reasoning_byte: Option<u8>,
    backtick_open: bool,
    dquote_open: bool,
    in_fenced_code: bool,
    fence_char: u8,
    in_inline_code: bool,
    fence_run_char: u8,
    fence_run_len: u8,
}

impl ThinkTagStreamParser {
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            in_thinking: starts_in_thinking,
            token_id_authoritative: false,
            pending: Vec::new(),
            last_reasoning_byte: None,
            backtick_open: false,
            dquote_open: false,
            in_fenced_code: false,
            fence_char: 0,
            in_inline_code: false,
            fence_run_char: 0,
            fence_run_len: 0,
        }
    }

    /// Creates a parser in Token-ID authoritative mode (`#1276`, `Strata#10440`):
    /// normal BPE token bytes never close thinking via text-scanned `</think>`;
    /// only explicit `push_think_close_token` closes the thinking channel.
    pub fn new_token_id_authoritative(starts_in_thinking: bool) -> Self {
        let mut p = Self::new(starts_in_thinking);
        p.token_id_authoritative = true;
        p
    }

    pub fn set_token_id_authoritative(&mut self, authoritative: bool) {
        self.token_id_authoritative = authoritative;
    }

    #[inline]
    fn commit_fence_run(
        in_fenced: &mut bool,
        fence_char: &mut u8,
        in_inline: &mut bool,
        run_char: &mut u8,
        run_len: &mut u8,
    ) {
        if *run_len == 0 {
            return;
        }
        let rch = *run_char as u64;
        let rlen = *run_len as u64;
        let was_fenced = *in_fenced;
        let next_fenced = think_fence_toggle_1276_ir(was_fenced, *fence_char as u64, rch, rlen);
        if !was_fenced && next_fenced {
            *fence_char = *run_char;
        } else if was_fenced && !next_fenced {
            *fence_char = 0;
        }
        *in_fenced = next_fenced;
        *in_inline = think_inline_code_toggle_1276_ir(*in_inline, *in_fenced, rch, rlen);
        *run_char = 0;
        *run_len = 0;
    }

    fn advance_code_state_slice(
        bytes: &[u8],
        in_fenced: &mut bool,
        fence_char: &mut u8,
        in_inline: &mut bool,
        run_char: &mut u8,
        run_len: &mut u8,
    ) {
        for &b in bytes {
            if b == b'`' || b == b'~' {
                if *run_len > 0 && *run_char == b {
                    *run_len = (*run_len + 1).min(4);
                } else {
                    Self::commit_fence_run(in_fenced, fence_char, in_inline, run_char, run_len);
                    *run_char = b;
                    *run_len = 1;
                }
            } else {
                Self::commit_fence_run(in_fenced, fence_char, in_inline, run_char, run_len);
            }
        }
    }

    fn code_state_before_close_tag(&self, prefix: &[u8]) -> (bool, bool) {
        let mut in_fenced = self.in_fenced_code;
        let mut fence_char = self.fence_char;
        let mut in_inline = self.in_inline_code;
        let mut run_char = self.fence_run_char;
        let mut run_len = self.fence_run_len;
        Self::advance_code_state_slice(
            prefix,
            &mut in_fenced,
            &mut fence_char,
            &mut in_inline,
            &mut run_char,
            &mut run_len,
        );
        // The next byte is `<` of `</think>` (never a fence delimiter), so commit any pending run.
        Self::commit_fence_run(
            &mut in_fenced,
            &mut fence_char,
            &mut in_inline,
            &mut run_char,
            &mut run_len,
        );
        (in_fenced, in_inline)
    }

    fn update_quote_parity_prefix(&mut self, len: usize) {
        for &b in &self.pending[..len] {
            self.backtick_open = think_quote_parity_next_1129_ir(self.backtick_open, b == b'`');
            self.dquote_open = think_quote_parity_next_1129_ir(self.dquote_open, b == b'"');
        }
        Self::advance_code_state_slice(
            &self.pending[..len],
            &mut self.in_fenced_code,
            &mut self.fence_char,
            &mut self.in_inline_code,
            &mut self.fence_run_char,
            &mut self.fence_run_len,
        );
    }

    fn is_inside_open_quote_at(&self, prefix: &[u8], q: u8) -> bool {
        match q {
            b'`' => {
                let mut open = self.backtick_open;
                for &b in prefix {
                    open = think_quote_parity_next_1129_ir(open, b == b'`');
                }
                open
            }
            b'"' => {
                let mut open = self.dquote_open;
                for &b in prefix {
                    open = think_quote_parity_next_1129_ir(open, b == b'"');
                }
                open
            }
            // Single quote `'` may be an apostrophe; treat it as an opening quote unless
            // immediately preceded by an alphanumeric/closer character.
            b'\'' => {
                let has_before = prefix.len() >= 2;
                let before_alnum_or_closer = has_before && {
                    let before_q = prefix[prefix.len() - 2];
                    before_q.is_ascii_alphanumeric()
                        || matches!(before_q, b')' | b']' | b'}' | b';')
                };
                think_single_quote_opens_1129_ir(has_before, before_alnum_or_closer)
            }
            _ => false,
        }
    }

    #[inline]
    pub fn in_thinking(&self) -> bool {
        self.in_thinking
    }

    /// Handle an explicit special `<think>` token ID.
    pub fn push_think_open_token(
        &mut self,
        reasoning_out: &mut Vec<u8>,
        visible_out: &mut Vec<u8>,
    ) {
        self.flush_pending(reasoning_out, visible_out);
        self.in_thinking = true;
    }

    /// Handle an explicit special `</think>` token ID.
    pub fn push_think_close_token(&mut self, reasoning_out: &mut Vec<u8>) {
        if think_has_pending_bytes_1129_ir(self.pending.len() as u64) {
            self.last_reasoning_byte = self.pending.last().copied();
            reasoning_out.extend_from_slice(&self.pending);
            self.pending.clear();
        }
        self.in_thinking = false;
    }

    /// Feed decoded token bytes and route them cleanly to `reasoning_out` / `visible_out`.
    pub fn push_bytes(
        &mut self,
        bytes: &[u8],
        reasoning_out: &mut Vec<u8>,
        visible_out: &mut Vec<u8>,
    ) -> ThinkPushOutcome {
        let r0 = reasoning_out.len();
        let v0 = visible_out.len();
        let mut closed_thinking = false;

        if !think_route_to_reasoning_1129_ir(self.in_thinking) {
            visible_out.extend_from_slice(bytes);
            return ThinkPushOutcome {
                emitted_reasoning: 0,
                emitted_visible: visible_out.len() - v0,
                closed_thinking: false,
            };
        }

        // Issue #1276 (`Strata#10440`): in Token-ID authoritative mode, normal BPE token bytes
        // never close thinking via text scan — only `push_think_close_token` closes thinking.
        if !think_text_close_allowed_1276_ir(self.token_id_authoritative, false, false) {
            if let Some(&last) = bytes.last() {
                self.last_reasoning_byte = Some(last);
            }
            reasoning_out.extend_from_slice(bytes);
            return ThinkPushOutcome {
                emitted_reasoning: reasoning_out.len() - r0,
                emitted_visible: 0,
                closed_thinking: false,
            };
        }

        self.pending.extend_from_slice(bytes);
        loop {
            if let Some(pos) = find_think_close_ascii_ci(&self.pending) {
                let after = pos + THINK_CLOSE_TAG.len();
                let (in_fenced_at_pos, in_inline_at_pos) =
                    self.code_state_before_close_tag(&self.pending[..pos]);
                if !think_text_close_allowed_1276_ir(
                    self.token_id_authoritative,
                    in_fenced_at_pos,
                    in_inline_at_pos,
                ) {
                    // Issue #1276: `</think>` inside fenced code block or non-adjacent open
                    // inline backtick span is literal reasoning text, never a channel closer.
                    self.last_reasoning_byte = Some(self.pending[after - 1]);
                    self.update_quote_parity_prefix(after);
                    reasoning_out.extend_from_slice(&self.pending[..after]);
                    self.pending.drain(..after);
                    continue;
                }
                let prev_byte = if think_has_pending_bytes_1129_ir(pos as u64) {
                    Some(self.pending[pos - 1])
                } else {
                    self.last_reasoning_byte
                };
                if let Some(q) = prev_byte.filter(|&b| is_quote_delim(b)) {
                    // Issue #714 (`Strata#9256` symmetric backtick audit): only treat `q</think>q`
                    // as a quoted literal if `q` BEFORE `</think>` actually OPENED a quote/backtick
                    // span (odd parity). For `` `code`</think>`answer` ``, the backtick before
                    // `</think>` CLOSED `` `code` `` (even parity), so `</think>` is a genuine close!
                    let inside_open = self.is_inside_open_quote_at(&self.pending[..pos], q);
                    if think_close_needs_lookahead_1129_ir(inside_open, after == self.pending.len())
                    {
                        // Wait 1 byte to distinguish quoted literal `"</think>"` from a real close.
                        if think_has_pending_bytes_1129_ir(pos as u64) {
                            self.last_reasoning_byte = Some(self.pending[pos - 1]);
                            self.update_quote_parity_prefix(pos);
                            reasoning_out.extend_from_slice(&self.pending[..pos]);
                            self.pending.drain(..pos);
                        }
                        break;
                    }
                    if think_close_is_quoted_literal_1129_ir(
                        inside_open,
                        after < self.pending.len(),
                        after < self.pending.len() && self.pending[after] == q,
                    ) {
                        // Quoted literal `"</think>"` / `'</think>'` / `` `</think>` `` inside reasoning.
                        let end = after + 1;
                        self.last_reasoning_byte = Some(self.pending[end - 1]);
                        self.update_quote_parity_prefix(end);
                        reasoning_out.extend_from_slice(&self.pending[..end]);
                        self.pending.drain(..end);
                        continue;
                    }
                }
                // Genuine closing `</think>` tag (including sticky suffixes like ```` ```python ```` or `"answer"`).
                if think_has_pending_bytes_1129_ir(pos as u64) {
                    self.last_reasoning_byte = Some(self.pending[pos - 1]);
                    self.update_quote_parity_prefix(pos);
                    reasoning_out.extend_from_slice(&self.pending[..pos]);
                }
                self.in_thinking = false;
                closed_thinking = true;
                if think_has_trailing_visible_1129_ir(after as u64, self.pending.len() as u64) {
                    visible_out.extend_from_slice(&self.pending[after..]);
                }
                self.pending.clear();
                break;
            }

            let keep = longest_think_close_prefix_suffix(&self.pending);
            let emit_len = self.pending.len() - keep;
            if think_has_pending_bytes_1129_ir(emit_len as u64) {
                self.last_reasoning_byte = Some(self.pending[emit_len - 1]);
                self.update_quote_parity_prefix(emit_len);
                reasoning_out.extend_from_slice(&self.pending[..emit_len]);
                self.pending.drain(..emit_len);
            }
            break;
        }

        ThinkPushOutcome {
            emitted_reasoning: reasoning_out.len() - r0,
            emitted_visible: visible_out.len() - v0,
            closed_thinking,
        }
    }

    /// Flush any held partial-tag bytes at end-of-generation (zero dropped bytes).
    pub fn finish(&mut self, reasoning_out: &mut Vec<u8>, visible_out: &mut Vec<u8>) {
        if think_finish_closes_tag_1129_ir(
            self.in_thinking,
            self.pending.eq_ignore_ascii_case(THINK_CLOSE_TAG),
        ) {
            self.in_thinking = false;
            self.pending.clear();
            return;
        }
        self.flush_pending(reasoning_out, visible_out);
    }

    fn flush_pending(&mut self, reasoning_out: &mut Vec<u8>, visible_out: &mut Vec<u8>) {
        if !think_has_pending_bytes_1129_ir(self.pending.len() as u64) {
            return;
        }
        if think_route_to_reasoning_1129_ir(self.in_thinking) {
            self.last_reasoning_byte = self.pending.last().copied();
            reasoning_out.extend_from_slice(&self.pending);
        } else {
            visible_out.extend_from_slice(&self.pending);
        }
        self.pending.clear();
    }
}

// =============================================================================
// Issue #585 Part 2: Opt-In `--script-filter` (`ScriptGuard`, Default OFF)
// =============================================================================

/// Opt-in deterministic script filtering mode (`--script-filter <off|ja|auto>`, `#585`).
/// Default is `Off` (`0%` overhead, `100% 0-ULP` bit-exact invariance).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScriptFilterMode {
    #[default]
    Off,
    Ja,
    Auto,
}

impl ScriptFilterMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Ok(Self::Off),
            "ja" | "jp" | "japanese" => Ok(Self::Ja),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "invalid --script-filter `{other}` (expected `off`, `ja`, or `auto`)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ja => "ja",
            Self::Auto => "auto",
        }
    }
}

// Exact JIS X 0208 Level 1 & 2 (`iso2022_jp`) + 2010 Revised Joyo / Jinmeiyo bitmap
// over BMP CJK Unified Ideographs `U+4E00..=U+9FFF` (`6,365 / 20,992` allowed codepoints,
// 1-to-1 consistent with `tools/audit_ja_adherence.py::is_allowed_japanese_cjk`).
const JIS_JOYO_CJK_BITMAP: [u64; 328] = [
    0x9b46244243f36f8b,
    0x400a0004e3e0e82c,
    0x04497977db365f65,
    0x08c56038e3f0ecd7,
    0x355180003403e602,
    0x986982007eabe0c8,
    0x8060e8032942a948,
    0x4568c03aad93441c,
    0x02403f7a8656aa60,
    0x2174102014618388,
    0x40bc300007022021,
    0x0a2060a84462a624,
    0x9c84040285740217,
    0x11e27f2414157bfb,
    0x20ff1f7502efb665,
    0x676326c338403a70,
    0x0fc946b020924dd9,
    0xa03f86386850bc98,
    0x52323e0988162388,
    0xc72c00dde3a422aa,
    0x8f0a840b26e1a166,
    0x89bbc241559e27eb,
    0x0849636185400014,
    0x05cfff3e8ad07f0c,
    0x7b407a41e803ff1a,
    0x38eb050080024745,
    0x710c99340005d851,
    0x2404636601000397,
    0x430ac000005180d0,
    0x5800000830c89071,
    0x00415f80f7000e99,
    0x62800018941000b0,
    0x0156820009d00240,
    0x05101d1008095004,
    0x10504025001084c1,
    0xa60d40094d8a410f,
    0x098121c0914cab19,
    0x800006520003c485,
    0x0009041d00080b04,
    0x16900009905c4849,
    0x2433841222200c65,
    0x42250a0647960c03,
    0x4f08490090880028,
    0x3e87d830d3aa14a2,
    0x41867ea41f618604,
    0x211857a505b3c390,
    0x4a0411282a48241e,
    0x88400d60161b0a40,
    0x106082219502020a,
    0x8000144404000243,
    0x700000000c040000,
    0x0c00024a00c11a06,
    0x4045140400401a00,
    0x052b0a78bdb30029,
    0x8379407cbfa0bba9,
    0xc5694bf6e81d12fc,
    0xff022115044aeff6,
    0x0242d033482bed63,
    0x59ca1b0200131000,
    0x2c41a703020000a0,
    0x000002048ff24880,
    0x0048920010055800,
    0x3480500420011894,
    0x68be49ea684c3200,
    0x21c9a8202e42184c,
    0xfffc001e80b050b9,
    0x01e028c114e0849a,
    0xdddb130fac49870e,
    0x51a2a2e089fbbe1a,
    0x928b3e4632ca5502,
    0x32186703438f1dbf,
    0xa923081133c03028,
    0x04028fe33a65c000,
    0x00a1bf3d86252c4e,
    0x317c06c98cd43a1a,
    0x0edb018b950a00e0,
    0xf01011828c20e34b,
    0x40fbc9aca7287d94,
    0x44445a9006534484,
    0xf5d4004800013fc8,
    0x891dc442ec577701,
    0xd242410949286b83,
    0x3a22180059fe061d,
    0xc0eaf0033b9fb7e4,
    0xe400898082021386,
    0x0cc44b8010a1b200,
    0x48341faf8944d309,
    0x0450420a0c458259,
    0x4450314010c8a040,
    0x0540828001004004,
    0x1a056a30442c0108,
    0x645690cf051420a6,
    0xcbf09c1831000021,
    0x01b5104c63e2a120,
    0x3281b8b29a83538c,
    0x0c0233e70a84987a,
    0x9070a1a19018d4cc,
    0x0451c3d4e0048a1e,
    0x5310484421c2439a,
    0xf3bd024136400292,
    0xa5d27dc0e8f0ab09,
    0xd0afa43fd24bc242,
    0x03d8824734a11aa0,
    0xc83ad294651bc452,
    0x33140e0640c8001c,
    0xc0d00088b21b614f,
    0x166ba1c5a898a02a,
    0x0604c08b85b42e50,
    0xa251056e1e04f933,
    0x73b8ec0776380400,
    0xc816408118324406,
    0xaa04298063097c8a,
    0x27604e0eca9c1c24,
    0x8104004683000990,
    0x0908540d10816011,
    0x0c000500cc0a000e,
    0x6784008ba0440430,
    0x8b18865e8a195288,
    0x9cbe8c1041602e59,
    0x00089800891c6861,
    0x41900018089a8100,
    0x640d0505e4a14007,
    0xff0a48060e4d310e,
    0x000b852e2aa81632,
    0x696c0e20ca841800,
    0x0390565816000032,
    0x112480001a285120,
    0x0eaa5d52432618e1,
    0x4500fa7bae280fa0,
    0xc044c88089406408,
    0x24c48424b1419005,
    0xc1949000603a1a34,
    0xc106180d003a8246,
    0x1511e05099100022,
    0x020a041a00824057,
    0x444ad8138930004f,
    0x400510c0ed228a02,
    0x3101880801021000,
    0x0708f00002044600,
    0x22020000a2008900,
    0x1040004216100200,
    0x200052f402605200,
    0x4202110082308510,
    0x9a2070e180b54308,
    0xfc65350008012040,
    0x62140286ab0419c1,
    0x0244908500440087,
    0x338032070a85405c,
    0xc0d0ce20b8c00400,
    0x0d2505080080c030,
    0x080c020000400a90,
    0x4102642140006505,
    0x847c002400000268,
    0x40498619de200002,
    0x2001008440000808,
    0x01c742cd10108400,
    0x1d8f1968d52a7038,
    0x81d92ef53e12be50,
    0x732e08282412cec4,
    0xd41d020c4b3424ac,
    0x081100d780002a02,
    0x7d451786114411c4,
    0x87914000064949d9,
    0x491444bad8c4254c,
    0x15800271c8001b92,
    0xc200096a0c000081,
    0xba49302140024800,
    0x1008e2ac1c802080,
    0x841400e100341004,
    0x1014980020000020,
    0x5420868804aa70c2,
    0x2010918004130c62,
    0x54001c4002064082,
    0x84802125e4e90383,
    0xe60944c02000e433,
    0x080112da81260a03,
    0xf886400197906901,
    0xa6510a0e0081e24d,
    0x8441c60081ec011a,
    0x8741a46fb62cadb8,
    0x026811614b028d54,
    0x043350a02057bb60,
    0x01122402b7b4a8c0,
    0x00c8227120009ad3,
    0xe1800c8a809e2081,
    0x402810318151b009,
    0x620e69b689a52a0e,
    0x4d548085d1444425,
    0x862dd8071fb12c75,
    0x226e414e4841d87c,
    0xed37f80c9e088200,
    0x0814931375268c80,
    0x6ea6484ec8040e32,
    0xba012ec066702c4a,
    0x00000000185dd30c,
    0x0000000000000000,
    0x0540000000000000,
    0x03a54f8181337020,
    0x2344c318641055ec,
    0x1a090a4300341462,
    0xa848010213a5187b,
    0xe2dd8106c5440440,
    0x0416b6262d481af0,
    0x311280326e405058,
    0x420a82080c0007e4,
    0x87134860803b4840,
    0xe52903193428850d,
    0x5c1825a9870a2345,
    0x03e85e00d9c577a6,
    0x41c6cd54a7000081,
    0x2b0ab860a2042800,
    0x0e1a08eada9e0020,
    0x0376890811c0427c,
    0x18a8000001058621,
    0x20220d05c44846a0,
    0x28978a0191485422,
    0x3122160500087898,
    0x06a2fa4e08804240,
    0x9b04200292110814,
    0x9010500006432e52,
    0x2020304285ba0041,
    0x4080270805a04f0b,
    0x0600df501a930591,
    0x4e8006303021a202,
    0x8001a00404c80cc4,
    0x0a020880d4316000,
    0x00418e1800281c00,
    0x4b00f210ca106ad0,
    0x889002201506274d,
    0x8150454982a85a00,
    0x2c08880480002004,
    0x4ac48001000508d1,
    0x0a42008e0062e020,
    0xe0a5090e6a8c3055,
    0x80b3481442c42906,
    0x731c0102b330803e,
    0x09400c20600d1494,
    0xc094a451c040301a,
    0xa40c96c205c88dca,
    0x011000c834040001,
    0x1c5a2428a9c9550d,
    0x100f7a4d48370142,
    0x9205317b452a32b4,
    0x458a68d75c44b894,
    0x420819432ed15097,
    0x209798409d40d202,
    0x00000000064d5409,
    0x0000000000000000,
    0x8480000000000000,
    0x17001c0604215542,
    0xb9ddff8761107624,
    0x3c00245d5c0a659f,
    0x000000000059adb0,
    0x009b28d000000000,
    0x4408010802000422,
    0x90288d0aac409804,
    0x00310400e0018700,
    0x1054001982211794,
    0x40039c02021a2cb2,
    0x7900080c88043d60,
    0xcb088640ba3c1628,
    0x0000001e90807274,
    0x9c87e188d8000000,
    0x2791ae6404124034,
    0x5366408fe6fbe86b,
    0xb5e4e32b537feea6,
    0x012285480002869f,
    0x20a0211608004402,
    0x0005200002040004,
    0x01ac162c01547e00,
    0x05308c1410852a84,
    0x906000cab943fbc3,
    0x8090120040326000,
    0x400200544c810b30,
    0x028020001d6a0029,
    0x150c261000048000,
    0x0c24d94d07018040,
    0x5020500118502810,
    0x0201708004d01000,
    0x0000013221c30108,
    0x0560080207190088,
    0xf0a104054c0e0012,
    0x0000000000000002,
    0x0000000000000000,
    0x0000000000000000,
    0x0080000000000000,
    0x5a0421bd035a8e8d,
    0x0000002611703488,
    0x8804c50210000000,
    0x25ed147cf801b815,
    0x1bd705891bb0ed60,
    0x0ac50d0c1a627af3,
    0x63050490524ae5d1,
    0x16122b5752440354,
    0x001829491101a872,
    0x886c600010080948,
    0x39913012058f916e,
    0x001b88804930f840,
    0x0042850000000000,
    0x7014ea0498000058,
    0x60005113611d1628,
    0x0000000000a71a24,
    0x1018712003c00000,
    0x89066004a9270172,
    0x40810900020cc022,
    0x00000e348ca0202d,
    0x1101210000000000,
    0x0892ec4cc11a8011,
    0x1806c7ac85000040,
    0x001080000512e03e,
    0x02106d0180ce4008,
    0x0027011e08568641,
    0x4e05e032083d3750,
    0x01400081048401c0,
    0x0000000000000000,
    0x00591aa000000000,
    0xc8001d48882443c8,
    0x0404901372030152,
    0x0d148a1004008280,
    0x2704a04002088056,
    0x000000004c000000,
    0xa320000000000000,
    0xdf002660a0ae1902,
    0x3ad081217b15f010,
    0x4800100300284180,
    0x00c414cf8014cc00,
    0x0000000130202000,
    0x0000000000000000,
];

/// Returns `true` if `ch` is allowed in Japanese (`--script-filter ja`) prose (`#1129`).
#[inline]
pub fn is_allowed_japanese_char(ch: char) -> bool {
    let cp = ch as u32;
    if script_is_bmp_han_1129_ir(cp as u64) {
        let idx = (cp - 0x4E00) as usize;
        return ((JIS_JOYO_CJK_BITMAP[idx >> 6] >> (idx & 63)) & 1) != 0;
    }
    if script_is_ext_han_1129_ir(cp as u64) {
        return script_is_joyo_ext_han_1129_ir(cp as u64); // 𠮟, 𡈽 (2010 Joyo)
    }
    // Block non-Japanese foreign scripts (Hangul, Cyrillic, Arabic, Hebrew, Devanagari, Thai, etc.).
    if script_is_foreign_blocked_ja_1129_ir(cp as u64) {
        return false;
    }
    true
}

/// Returns `true` if `text` contains Hiragana or Katakana (used by `--script-filter auto`).
pub fn contains_japanese_kana(text: &str) -> bool {
    text.chars().any(|c| {
        let cp = c as u32;
        (0x3040..=0x309F).contains(&cp) || (0x30A0..=0x30FF).contains(&cp)
    })
}

/// Sliding-window size (in tokens) for `ScriptGuard` adaptive cross-script unlock (`#614`).
/// If a disallowed script is requested twice within `16` tokens (even separated by ASCII,
/// spaces, or punctuation), `ScriptGuard` permanently unlocks it for the remainder of the response.
pub const SCRIPT_GUARD_UNLOCK_WINDOW_TOKENS: usize = SCRIPT_GUARD_UNLOCK_WINDOW_TOKENS_SSOT;

/// Table-driven Unicode script classification for `ScriptGuard` (`#614`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum ScriptKind {
    Neutral = 0,
    Latin = 1,
    Kana = 2,
    Han = 3,
    Hangul = 4,
    Cyrillic = 5,
    Arabic = 6,
    Hebrew = 7,
    Greek = 8,
    Devanagari = 9,
    Thai = 10,
    Other = 11,
}

const SCRIPT_KIND_COUNT: usize = SCRIPT_KIND_COUNT_SSOT;

/// Classifies a Unicode scalar value into its canonical `ScriptKind` (`0` external deps,
/// backed 1-to-1 by Lean 4 `script_classify_codepoint_1129_ir`, `#1129`).
#[inline]
pub fn classify_unicode_script(ch: char) -> ScriptKind {
    match script_classify_codepoint_1129_ir(ch as u32 as u64) {
        0 => ScriptKind::Neutral,
        1 => ScriptKind::Latin,
        2 => ScriptKind::Kana,
        3 => ScriptKind::Han,
        4 => ScriptKind::Hangul,
        5 => ScriptKind::Cyrillic,
        6 => ScriptKind::Arabic,
        7 => ScriptKind::Hebrew,
        8 => ScriptKind::Greek,
        9 => ScriptKind::Devanagari,
        10 => ScriptKind::Thai,
        _ => ScriptKind::Other,
    }
}

/// Deterministic `ScriptGuard` adaptive-unlock state machine (`Issue #585`, hardened `#614`).
///
/// Tracks:
/// 1. Fenced code blocks (` ``` ` / `~~~`) and inline code spans (`` `...` ``) across streaming tokens.
/// 2. A `16`-token sliding window (`SCRIPT_GUARD_UNLOCK_WINDOW_TOKENS`) per disallowed script so
///    explicit cross-script translation requests permanently unlock even across neutral/ASCII gaps.
#[derive(Debug, Clone)]
pub struct ScriptGuardState {
    mode: ScriptFilterMode,
    active_for_prompt: bool,
    in_fenced_code: bool,
    fence_char: u8,
    in_inline_code: bool,
    run_char: u8,
    run_len: usize,
    pos: usize,
    last_hit_pos: [Option<usize>; SCRIPT_KIND_COUNT],
    unlocked_scripts: [bool; SCRIPT_KIND_COUNT],
    permanently_unlocked: bool,
}

impl ScriptGuardState {
    pub fn new(mode: ScriptFilterMode, prompt_text: &str) -> Self {
        let active_for_prompt = match mode {
            ScriptFilterMode::Off => false,
            ScriptFilterMode::Ja => true,
            ScriptFilterMode::Auto => contains_japanese_kana(prompt_text),
        };
        Self {
            mode,
            active_for_prompt,
            in_fenced_code: false,
            fence_char: 0,
            in_inline_code: false,
            run_char: 0,
            run_len: 0,
            pos: 0,
            last_hit_pos: [None; SCRIPT_KIND_COUNT],
            unlocked_scripts: [false; SCRIPT_KIND_COUNT],
            permanently_unlocked: false,
        }
    }

    #[inline]
    pub fn mode(&self) -> ScriptFilterMode {
        self.mode
    }

    /// Returns `true` when filtering should be enforced on the next token's logits.
    #[inline]
    pub fn is_mask_active(&self) -> bool {
        script_guard_mask_active_1129_ir(
            self.active_for_prompt,
            self.permanently_unlocked,
            self.in_fenced_code,
            self.in_inline_code,
        )
    }

    #[inline]
    pub fn is_unlocked(&self) -> bool {
        !self.is_mask_active()
    }

    #[inline]
    pub fn is_permanently_unlocked(&self) -> bool {
        self.permanently_unlocked
    }

    #[inline]
    pub fn is_script_unlocked(&self, kind: ScriptKind) -> bool {
        self.permanently_unlocked || self.unlocked_scripts[kind as usize]
    }

    /// Observes a pre-mask candidate token at the current stream position (`#614`).
    /// If the token contains a disallowed script that was also requested within the last
    /// `SCRIPT_GUARD_UNLOCK_WINDOW_TOKENS` (`16`) tokens (even across neutral/ASCII tokens),
    /// permanently unlocks that script and returns `true`.
    pub fn observe_candidate_hit(&mut self, token_bytes: &[u8]) -> bool {
        if !script_guard_can_observe_hit_1129_ir(self.active_for_prompt, self.permanently_unlocked)
        {
            return false;
        }
        let Ok(s) = std::str::from_utf8(token_bytes) else {
            return false;
        };
        let mut unlocked_now = false;
        for ch in s.chars() {
            if is_allowed_japanese_char(ch) {
                continue;
            }
            let kind = classify_unicode_script(ch);
            let idx = kind as usize;
            if let Some(prev) = self.last_hit_pos[idx] {
                if script_guard_within_unlock_window_1129_ir(self.pos as u64, prev as u64) {
                    self.unlocked_scripts[idx] = true;
                    self.permanently_unlocked = true;
                    unlocked_now = true;
                }
            }
            self.last_hit_pos[idx] = Some(self.pos);
        }
        unlocked_now
    }

    /// Scans a multi-token speculative draft window (DFlash 2 / MTP) in order, preserving the
    /// unlocking token and continuing to scan all remaining tokens in the window (`#614`).
    /// Returns the number of tokens scanned (always `draft_tokens.len()`).
    pub fn observe_draft_window(&mut self, draft_tokens: &[&[u8]]) -> usize {
        for &tok in draft_tokens {
            let _ = self.observe_candidate_hit(tok);
            let _ = self.observe_bytes(tok);
        }
        draft_tokens.len()
    }

    fn flush_run(&mut self) {
        if self.run_len == 0 {
            return;
        }
        let ch = self.run_char;
        let len = self.run_len;
        self.run_char = 0;
        self.run_len = 0;
        if script_guard_is_fence_run_1129_ir(len as u64, ch as u64) {
            if !self.in_fenced_code {
                self.in_fenced_code = true;
                self.fence_char = ch;
                self.in_inline_code = false;
            } else if script_guard_fence_closes_1129_ir(
                self.in_fenced_code,
                self.fence_char as u64,
                ch as u64,
            ) {
                self.in_fenced_code = false;
                self.fence_char = 0;
            }
        } else if script_guard_is_inline_toggle_1129_ir(ch as u64, self.in_fenced_code, len as u64)
        {
            self.in_inline_code = !self.in_inline_code;
        }
    }

    /// Observe emitted UTF-8 bytes and return `true` if `is_mask_active()` changed.
    pub fn observe_bytes(&mut self, bytes: &[u8]) -> bool {
        self.pos = self.pos.saturating_add(1);
        if !self.active_for_prompt {
            return false;
        }
        let before = self.is_mask_active();
        for &b in bytes {
            if script_guard_is_fence_char_1129_ir(b as u64) {
                if self.run_char == b {
                    self.run_len += 1;
                } else {
                    self.flush_run();
                    self.run_char = b;
                    self.run_len = 1;
                }
            } else {
                self.flush_run();
                if script_guard_inline_reset_newline_1129_ir(b as u64, self.in_inline_code) {
                    // Unclosed inline backtick does not span across lines.
                    self.in_inline_code = false;
                }
            }
        }
        // Commit a 3+ fence or single inline backtick immediately at token boundary (`#1129`).
        if script_guard_should_commit_run_1129_ir(
            self.run_len as u64,
            self.run_char as u64,
            self.in_fenced_code,
        ) {
            self.flush_run();
        }
        self.is_mask_active() != before
    }

    /// Apply `bitset` to `logits` in-place when active and locked; exact `0-ULP` identity when off/unlocked.
    #[inline]
    pub fn apply_to_logits(&self, logits: &mut [f32], bitset: &AllowBitset) {
        if script_guard_mask_active_1129_ir(
            self.active_for_prompt,
            self.permanently_unlocked,
            self.in_fenced_code,
            self.in_inline_code,
        ) {
            bitset.apply_to_logits(logits);
        }
    }
}

/// Precompute a vocabulary `AllowBitset` for `--script-filter ja` (`0` external deps).
/// Returns `(bitset, disallowed_count)`.
pub fn build_japanese_script_allow_bitset<'a>(
    n_vocab: usize,
    is_special: impl Fn(u32) -> bool,
    decode_bytes: impl Fn(u32) -> &'a [u8],
) -> (AllowBitset, usize) {
    let mut bitset = AllowBitset::new_all(n_vocab);
    let mut disallowed = 0usize;
    for id in 0..n_vocab {
        let tid = id as u32;
        if is_special(tid) {
            continue;
        }
        let raw = decode_bytes(tid);
        if let Ok(s) = std::str::from_utf8(raw) {
            if !s.chars().all(is_allowed_japanese_char) {
                bitset.disallow(id);
                disallowed += 1;
            }
        }
    }
    (bitset, disallowed)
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

    // --- Issue #585 Part 1: Sticky `</think>` Stream Parser Tests (12 cases) ---

    fn run_think_chunks(chunks: &[&str]) -> (String, String, bool) {
        let mut parser = ThinkTagStreamParser::new(true);
        let mut r = Vec::new();
        let mut v = Vec::new();
        for c in chunks {
            parser.push_bytes(c.as_bytes(), &mut r, &mut v);
        }
        parser.finish(&mut r, &mut v);
        (
            String::from_utf8(r).unwrap(),
            String::from_utf8(v).unwrap(),
            parser.in_thinking(),
        )
    }

    #[test]
    fn sticky_think_close_code_fence_python() {
        let (r, v, still) = run_think_chunks(&["plan\n", "</think>```python\nprint(1)\n```"]);
        assert!(!still);
        assert_eq!(r, "plan\n");
        assert_eq!(v, "```python\nprint(1)\n```");
    }

    #[test]
    fn sticky_think_close_quoted_answer() {
        let (r, v, still) = run_think_chunks(&["reasoning ", "</think>\"answer\""]);
        assert!(!still);
        assert_eq!(r, "reasoning ");
        assert_eq!(v, "\"answer\"");
    }

    #[test]
    fn sticky_think_close_json_object() {
        let (r, v, still) = run_think_chunks(&["check json", "</think>{\"ok\":true}"]);
        assert!(!still);
        assert_eq!(r, "check json");
        assert_eq!(v, "{\"ok\":true}");
    }

    #[test]
    fn sticky_think_close_split_across_chunks() {
        let (r, v, still) = run_think_chunks(&["step1 </thi", "nk>```rust\nfn main(){}\n```"]);
        assert!(!still);
        assert_eq!(r, "step1 ");
        assert_eq!(v, "```rust\nfn main(){}\n```");
    }

    #[test]
    fn sticky_think_close_byte_by_byte_stream() {
        let input = "thought</think>```js\n1+1\n```";
        let chunks: Vec<&str> = (0..input.len()).map(|i| &input[i..i + 1]).collect();
        let (r, v, still) = run_think_chunks(&chunks);
        assert!(!still);
        assert_eq!(r, "thought");
        assert_eq!(v, "```js\n1+1\n```");
    }

    #[test]
    fn sticky_think_close_japanese_suffix() {
        let (r, v, still) = run_think_chunks(&["検討中", "</think>結論：問題ありません。"]);
        assert!(!still);
        assert_eq!(r, "検討中");
        assert_eq!(v, "結論：問題ありません。");
    }

    #[test]
    fn quoted_literal_think_close_inside_reasoning_does_not_misfire() {
        let (r, v, still) = run_think_chunks(&[
            "In code we parse \"</think>\" and `</think>` carefully.\n",
            "</think>Final answer.",
        ]);
        assert!(!still);
        assert_eq!(
            r,
            "In code we parse \"</think>\" and `</think>` carefully.\n"
        );
        assert_eq!(v, "Final answer.");
    }

    #[test]
    fn quoted_literal_think_close_split_across_chunk_boundary() {
        let (r, v, still) = run_think_chunks(&[
            "Remember \"</think>",
            "\" is a literal.\n</think>\"real_answer\"",
        ]);
        assert!(!still);
        assert_eq!(r, "Remember \"</think>\" is a literal.\n");
        assert_eq!(v, "\"real_answer\"");
    }

    #[test]
    fn truncated_reasoning_flushes_partial_tag_without_dropping_bytes() {
        let (r, v, still) = run_think_chunks(&["unfinished </thi"]);
        assert!(still);
        assert_eq!(r, "unfinished </thi");
        assert_eq!(v, "");
    }

    #[test]
    fn explicit_special_think_close_token_still_works() {
        let mut parser = ThinkTagStreamParser::new(true);
        let mut r = Vec::new();
        let mut v = Vec::new();
        parser.push_bytes(b"thinking", &mut r, &mut v);
        parser.push_think_close_token(&mut r);
        parser.push_bytes(b"```python\nx=1\n```", &mut r, &mut v);
        parser.finish(&mut r, &mut v);
        assert!(!parser.in_thinking());
        assert_eq!(r, b"thinking");
        assert_eq!(v, b"```python\nx=1\n```");
    }

    #[test]
    fn red_green_1276_fenced_and_multiword_inline_code_think_close_never_leaks() {
        // 1. Multi-word inline code span (`<think> and </think>`) must NOT close thinking early.
        let inline_input = "Discuss `<think> and </think>` carefully.\n</think>\nOK";
        for step in [inline_input.len(), 3, 1] {
            let chunks: Vec<&str> = (0..inline_input.len())
                .step_by(step)
                .map(|i| &inline_input[i..(i + step).min(inline_input.len())])
                .collect();
            let (r, v, still) = run_think_chunks(&chunks);
            assert!(!still, "step={step}");
            assert_eq!(
                r, "Discuss `<think> and </think>` carefully.\n",
                "step={step}"
            );
            assert_eq!(v, "\nOK", "step={step}");
        }

        // 2. Fenced code block (```xml\n</think>\n``` and ~~~xml\n</think>\n~~~) must NOT close early.
        for fence in ["```", "~~~"] {
            let fenced_input = format!("Example:\n{fence}xml\n</think>\n{fence}\n</think>\nFINAL");
            for step in [fenced_input.len(), 2, 1] {
                let chunks: Vec<&str> = (0..fenced_input.len())
                    .step_by(step)
                    .map(|i| &fenced_input[i..(i + step).min(fenced_input.len())])
                    .collect();
                let (r, v, still) = run_think_chunks(&chunks);
                assert!(!still, "fence={fence} step={step}");
                assert_eq!(
                    r,
                    format!("Example:\n{fence}xml\n</think>\n{fence}\n"),
                    "fence={fence} step={step}"
                );
                assert_eq!(v, "\nFINAL", "fence={fence} step={step}");
            }
        }

        // 3. Token-ID authoritative mode ignores prose `Tags <think> et </think>, more.` completely.
        let mut p = ThinkTagStreamParser::new_token_id_authoritative(true);
        let mut r = Vec::new();
        let mut v = Vec::new();
        p.push_bytes(b"Tags <think> et </think>, more.", &mut r, &mut v);
        assert!(p.in_thinking());
        assert!(v.is_empty());
        p.push_think_close_token(&mut r);
        p.push_bytes(b"OK", &mut r, &mut v);
        p.finish(&mut r, &mut v);
        assert!(!p.in_thinking());
        assert_eq!(r, b"Tags <think> et </think>, more.");
        assert_eq!(v, b"OK");
    }

    // --- Issue #585 Part 2: Opt-In `--script-filter` (`ScriptGuard`) Tests ---

    #[test]
    fn script_filter_off_is_strict_0ulp_identity() {
        let guard = ScriptGuardState::new(ScriptFilterMode::Off, "日本語プロンプト");
        assert!(!guard.is_mask_active());
        assert!(guard.is_unlocked());
        let vocab = [
            "日本",
            "江户",
            "钛合金",
            "\u{043F}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442}",
        ];
        let (bs, dis) = build_japanese_script_allow_bitset(
            vocab.len(),
            |_| false,
            |id| vocab[id as usize].as_bytes(),
        );
        assert!(dis >= 3);
        let orig = vec![1.25f32, 9.5, 4.0, 3.5];
        let mut logits = orig.clone();
        guard.apply_to_logits(&mut logits, &bs);
        for (a, b) in orig.iter().zip(logits.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn script_filter_ja_blocks_simplified_chinese_and_allows_jis_joyo() {
        // JIS X 0208 + 2010 Joyo allowed:
        for ch in [
            '日', '本', '語', '江', '戸', '々', '塡', '剝', '𠮟', 'あ', 'ア', 'A',
        ] {
            assert!(is_allowed_japanese_char(ch), "expected allowed: {ch}");
        }
        // Simplified-Chinese-only & foreign scripts blocked:
        for ch in [
            '户', '钛', '这', '进', '经', '计', '\u{D55C}', '\u{0414}', '\u{0639}',
        ] {
            assert!(!is_allowed_japanese_char(ch), "expected blocked: {ch}");
        }
        let vocab = ["江戸", "江户", "チタン合金", "钛合金", "```python"];
        let (bs, dis) = build_japanese_script_allow_bitset(
            vocab.len(),
            |_| false,
            |id| vocab[id as usize].as_bytes(),
        );
        assert_eq!(dis, 2); // 江户, 钛合金
        assert!(bs.is_allowed(0));
        assert!(!bs.is_allowed(1));
        assert!(bs.is_allowed(2));
        assert!(!bs.is_allowed(3));
        assert!(bs.is_allowed(4));
    }

    #[test]
    fn script_guard_auto_activates_only_on_japanese_prompts() {
        let g_ja = ScriptGuardState::new(ScriptFilterMode::Auto, "Rustでクイックソートを書いて");
        let g_en = ScriptGuardState::new(ScriptFilterMode::Auto, "Implement quicksort in Rust.");
        assert!(g_ja.is_mask_active());
        assert!(!g_en.is_mask_active());
    }

    #[test]
    fn script_guard_adaptive_unlock_in_fenced_and_inline_code() {
        let mut guard = ScriptGuardState::new(ScriptFilterMode::Ja, "日本語");
        assert!(guard.is_mask_active());

        // Enter fenced code block -> unlocks
        assert!(guard.observe_bytes(b"Here is code:\n```python\n"));
        assert!(!guard.is_mask_active());
        assert!(guard.is_unlocked());

        // Inside code block -> remains unlocked
        assert!(!guard.observe_bytes(b"s = \"https://example.com\"\n"));
        assert!(guard.is_unlocked());

        // Close fenced code block -> re-locks
        assert!(guard.observe_bytes(b"```\n"));
        assert!(guard.is_mask_active());

        // Inline code unlock & re-lock (opened and closed in same chunk -> no net change)
        assert!(!guard.observe_bytes(b"Use `foo_bar`"));
        assert!(guard.is_mask_active());
        assert!(guard.observe_bytes(b"Run `"));
        assert!(guard.is_unlocked());
        assert!(guard.observe_bytes(b"cmd` now."));
        assert!(guard.is_mask_active());
    }

    #[test]
    fn script_guard_16_token_sliding_window_unlocks_translation_across_neutral_gaps() {
        let mut guard =
            ScriptGuardState::new(ScriptFilterMode::Ja, "「こんにちは」を韓国語に翻訳して");
        assert!(guard.is_mask_active());

        // First Hangul hit at pos=0 -> recorded, still locked.
        assert!(!guard.observe_candidate_hit("\u{C548}".as_bytes()));
        guard.observe_bytes(b" ");
        assert!(guard.is_mask_active());

        // 10 neutral/ASCII tokens in between (still within 16-token window!).
        for _ in 0..10 {
            assert!(!guard.observe_candidate_hit(b" "));
            guard.observe_bytes(b", ");
        }
        assert!(guard.is_mask_active());

        // Second Hangul hit at pos=11 (11 - 0 = 11 <= 16) -> permanently unlocks!
        assert!(guard.observe_candidate_hit("\u{B155}".as_bytes()));
        assert!(guard.is_permanently_unlocked());
        assert!(guard.is_unlocked());
        assert!(guard.is_script_unlocked(ScriptKind::Hangul));

        // Subsequent prose/code transitions never re-lock once permanently unlocked.
        guard.observe_bytes(b"```rust\nfn main(){}\n```\n");
        assert!(guard.is_unlocked());
        assert!(!guard.is_mask_active());
    }

    #[test]
    fn script_guard_window_expires_after_16_tokens_and_draft_window_continues_scanning() {
        let mut guard = ScriptGuardState::new(ScriptFilterMode::Ja, "日本語");
        assert!(!guard.observe_candidate_hit("\u{041F}".as_bytes())); // pos=0
        for _ in 0..17 {
            guard.observe_bytes(b"a");
        }
        // pos=17 (17 - 0 = 17 > 16) -> window expired, does NOT unlock on stray single hit.
        assert!(!guard.observe_candidate_hit("\u{0440}".as_bytes()));
        assert!(guard.is_mask_active());

        // Multi-token DFlash 2 / MTP draft window: hits Cyrillic twice inside window -> unlocks
        // mid-window and continues scanning all remaining tokens.
        let draft: [&[u8]; 5] = [
            b" ",
            "\u{0438}".as_bytes(),
            b"-",
            "\u{0432}".as_bytes(),
            "\u{0435}\u{0442}".as_bytes(),
        ];
        let scanned = guard.observe_draft_window(&draft);
        assert_eq!(scanned, 5);
        assert!(guard.is_permanently_unlocked());
        assert!(guard.is_script_unlocked(ScriptKind::Cyrillic));
    }

    #[test]
    fn unicode_script_table_covers_all_major_blocks_and_neutrals() {
        assert_eq!(classify_unicode_script('A'), ScriptKind::Latin);
        assert_eq!(classify_unicode_script('\u{00E9}'), ScriptKind::Latin);
        assert_eq!(classify_unicode_script('あ'), ScriptKind::Kana);
        assert_eq!(classify_unicode_script('ア'), ScriptKind::Kana);
        assert_eq!(classify_unicode_script('漢'), ScriptKind::Han);
        assert_eq!(classify_unicode_script('\u{D55C}'), ScriptKind::Hangul);
        assert_eq!(classify_unicode_script('\u{0414}'), ScriptKind::Cyrillic);
        assert_eq!(classify_unicode_script('\u{0645}'), ScriptKind::Arabic);
        assert_eq!(classify_unicode_script('\u{05D0}'), ScriptKind::Hebrew);
        assert_eq!(classify_unicode_script('\u{03A9}'), ScriptKind::Greek);
        assert_eq!(classify_unicode_script('\u{0915}'), ScriptKind::Devanagari);
        assert_eq!(classify_unicode_script('\u{0E01}'), ScriptKind::Thai);
        for ch in [' ', '0', '.', '、', '。', '！', '\u{1F680}'] {
            assert_eq!(
                classify_unicode_script(ch),
                ScriptKind::Neutral,
                "ch={ch:?}"
            );
        }
    }

    #[test]
    fn think_tag_parser_symmetric_backtick_boundary_714() {
        // Issue #714 (`Strata#9256` audit): `` `code`</think>`answer` `` and
        // `` Replace with `return view;`</think><tool_call> `` MUST close thinking cleanly
        // across whole-chunk, token-chunk, and 1-byte splits, while `` `</think>` `` remains
        // quoted inside reasoning.
        let cases: &[(&str, &str, &str)] = &[
            ("`code`</think>`answer`", "`code`", "`answer`"),
            (
                "Replace with `return view;`</think><tool_call>",
                "Replace with `return view;`",
                "<tool_call>",
            ),
            (
                "Mention `</think>` literally then `x`</think>`y`",
                "Mention `</think>` literally then `x`",
                "`y`",
            ),
            (
                "Quote \"</think>\" then \"a\"</think>\"b\"",
                "Quote \"</think>\" then \"a\"",
                "\"b\"",
            ),
        ];
        for &(input, exp_r, exp_v) in cases {
            for chunk_sz in [input.len(), 7, 3, 1] {
                let mut p = ThinkTagStreamParser::new(true);
                let mut r = Vec::new();
                let mut v = Vec::new();
                for ch in input.as_bytes().chunks(chunk_sz) {
                    p.push_bytes(ch, &mut r, &mut v);
                }
                p.finish(&mut r, &mut v);
                assert!(
                    !p.in_thinking(),
                    "chunk_sz={chunk_sz} input={input:?} failed to close thinking"
                );
                assert_eq!(
                    String::from_utf8_lossy(&r),
                    exp_r,
                    "reasoning mismatch for chunk_sz={chunk_sz} input={input:?}"
                );
                assert_eq!(
                    String::from_utf8_lossy(&v),
                    exp_v,
                    "visible mismatch for chunk_sz={chunk_sz} input={input:?}"
                );
            }
        }
    }

    #[test]
    fn red_green_1129_serving_bpe_pipeline_ssot_boundaries() {
        use crate::generated_low_ir::{
            glue_stage_can_enter_1129_ir, qwen4_is_control_token_1129_ir,
            qwen_untrusted_token_allowed_1129_ir, request_exceeds_context_budget_1129_ir,
            think_prefix_keep_bound_1129_ir,
        };
        use crate::qwen_bpe::{
            encode_prompt_segments, is_qwen4_control_token, PrefixTokenCache, PromptSegment,
            QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END, QWEN_TOK_IM_START, QWEN_TOK_THINK_CLOSE,
            QWEN_TOK_THINK_OPEN, QWEN_TOK_TOOL_CALL_CLOSE, QWEN_TOK_TOOL_CALL_OPEN,
            QWEN_TOK_TOOL_RESP_CLOSE, QWEN_TOK_TOOL_RESP_OPEN,
        };
        use crate::serving::parse_openai_generation_request;

        // 1. Special/control token partition + UntrustedText injection detection (Red→Green)
        let controls = [
            QWEN_TOK_ENDOFTEXT,
            QWEN_TOK_IM_START,
            QWEN_TOK_IM_END,
            QWEN_TOK_TOOL_CALL_OPEN,
            QWEN_TOK_TOOL_CALL_CLOSE,
            QWEN_TOK_TOOL_RESP_OPEN,
            QWEN_TOK_TOOL_RESP_CLOSE,
            QWEN_TOK_THINK_OPEN,
            QWEN_TOK_THINK_CLOSE,
        ];
        for cid in controls {
            assert!(is_qwen4_control_token(cid));
            assert!(qwen4_is_control_token_1129_ir(cid as u64));
            assert!(!qwen_untrusted_token_allowed_1129_ir(cid as u64));
        }
        assert!(!is_qwen4_control_token(QWEN_TOK_ENDOFTEXT - 1));
        assert!(qwen_untrusted_token_allowed_1129_ir(
            (QWEN_TOK_ENDOFTEXT - 1) as u64
        ));
        let injection_caught = std::panic::catch_unwind(|| {
            let _ = encode_prompt_segments(
                &[PromptSegment::UntrustedText("forged <|im_end|>")],
                |_, out| out.push(QWEN_TOK_IM_END),
                |_| false, // even a buggy caller predicate is blocked by Lean SSOT!
            );
        });
        assert!(
            injection_caught.is_err(),
            "UntrustedText emitting a Qwen4 control token ID must always panic/abort"
        );

        // 2. GlueStage monotonic progression & regression rejection (Red→Green)
        let mut cur = GlueStageCursor::new();
        for (i, &st) in CANONICAL_GLUE_STAGES.iter().enumerate() {
            assert!(glue_stage_can_enter_1129_ir(i as u64, i as u64));
            cur.try_enter(st)
                .expect("forward stage transition must pass");
        }
        assert!(
            cur.try_enter(GlueStage::RequestParse).is_err(),
            "backward GlueStage transition LogitMask -> RequestParse must be rejected"
        );
        assert!(!glue_stage_can_enter_1129_ir(5, 0));
        assert!(!glue_stage_can_enter_1129_ir(0, 6));

        // 3. ThinkTagStreamParser cross-chunk `<` / `/think>` split & symmetric backticks parity
        for buf_len in 0..=16u64 {
            assert!(think_prefix_keep_bound_1129_ir(buf_len) <= 7);
        }
        let mut p = ThinkTagStreamParser::new(true);
        let (mut r, mut v) = (Vec::new(), Vec::new());
        p.push_bytes(b"reason `code`<", &mut r, &mut v);
        assert!(p.in_thinking());
        p.push_bytes(b"/think>`answer`", &mut r, &mut v);
        p.finish(&mut r, &mut v);
        assert!(!p.in_thinking());
        assert_eq!(String::from_utf8_lossy(&r), "reason `code`");
        assert_eq!(String::from_utf8_lossy(&v), "`answer`");

        // 4. GenerationRequest pre-stream `context_length_exceeded` + overflow saturation (Red→Green)
        let req = parse_openai_generation_request(
            r#"{"model":"qwen4","prompt":"hi","max_tokens":512,"enable_thinking":false,"reasoning_effort":"high"}"#,
            "qwen4",
        )
        .unwrap();
        assert!(req.thinking_disabled());
        assert!(req.validate_context_budget(1024, 1536).is_ok());
        let err = req
            .validate_context_budget(1025, 1536)
            .expect_err("prompt_tokens + max_tokens > max_ctx must fail pre-stream");
        assert_eq!(err.code, "context_length_exceeded");
        assert!(request_exceeds_context_budget_1129_ir(
            u64::MAX,
            1,
            u64::MAX - 1
        ));

        // 5. PrefixTokenCache bounded capacity & oversized skip
        let mut pcache = PrefixTokenCache::new(0, 100);
        let turn = crate::serving::ChatTurnRef {
            role: "user",
            content: "hello",
            tool_calls: &[],
            reasoning_content: "",
        };
        assert!(!pcache.insert_structured("high", &[turn], &vec![1u32; 2048]));
        assert_eq!(pcache.oversized_skips(), 1);
        assert!(pcache.insert_structured("high", &[turn], &[1, 2, 3]));
        assert_eq!(pcache.len(), 1);
    }
}
