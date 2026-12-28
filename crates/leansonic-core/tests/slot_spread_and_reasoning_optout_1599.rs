//! Issue `#1599` Red→Green Tests:
//! 1. `basalt#5145`/`#5153`: 3 serial sessions sharing a short prefix spread across 3 comparable
//!    `IdleCached` slots instead of thrashing Slot 0, lifting multi-turn prefix hit rate to >= 95%.
//! 2. `basalt#5130`/`#5155`: explicit reasoning opt-out (`preserve_thinking: false`,
//!    `clear_thinking: true`, `drop_thinking: true`, top-level or `chat_template_kwargs`) strips
//!    client-replayed `reasoning_content` across completed historical turns even with an empty
//!    `ReasoningHistoryCache`, while ignoring matching substrings inside user message text and
//!    preserving trailing assistant continuations and non-opt-out requests.

use leansonic_core::generated_low_ir::{
    serving_should_strip_historical_reasoning_1599_ir, sticky_should_yield_short_shared_hit_1599_ir,
};
use leansonic_core::serving::{
    apply_reasoning_history_and_opt_out, parse_openai_generation_request,
    parse_reasoning_opt_out_flags, strip_historical_reasoning_on_opt_out, ReasoningHistoryCache,
};
use leansonic_core::sticky_slot::{
    prefix_token_hash, GdnPromptEndStore, GdnRestQuantMode, StickySlotTable,
};

fn make_prompt(
    prefix_seed: u32,
    prefix_len: usize,
    unique_seed: u32,
    unique_len: usize,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(prefix_len + unique_len);
    for i in 0..prefix_len {
        out.push(prefix_seed + i as u32);
    }
    for i in 0..unique_len {
        out.push(unique_seed + i as u32);
    }
    out
}

fn save_dummy_ckpt(
    store: &mut GdnPromptEndStore,
    slot_id: usize,
    bucket: usize,
    tokens: &[u32],
    pos: usize,
) {
    store.save_for_slot(
        slot_id,
        bucket,
        prefix_token_hash(&tokens[..pos]),
        pos,
        GdnRestQuantMode::ExactFp32,
        vec![0u8; 16],
        vec![0.0f32; 4],
        1,
        4,
        Vec::new(),
    );
}

#[test]
fn lean_ir_1599_guards_match_formal_invariants() {
    assert!(!sticky_should_yield_short_shared_hit_1599_ir(
        200, 1000, 1000, 1000, false
    ));
    assert!(!sticky_should_yield_short_shared_hit_1599_ir(
        1000, 1200, 1000, 1000, true
    ));
    assert!(!sticky_should_yield_short_shared_hit_1599_ir(
        600, 1000, 1000, 1000, true
    ));
    assert!(!sticky_should_yield_short_shared_hit_1599_ir(
        200, 1000, 1000, 32768, true
    ));
    assert!(sticky_should_yield_short_shared_hit_1599_ir(
        200, 1000, 1000, 1000, true
    ));
    assert!(sticky_should_yield_short_shared_hit_1599_ir(
        200, 1000, 1000, 0, true
    ));

    assert!(!serving_should_strip_historical_reasoning_1599_ir(
        false, true, true
    ));
    assert!(!serving_should_strip_historical_reasoning_1599_ir(
        true, true, false
    ));
    assert!(!serving_should_strip_historical_reasoning_1599_ir(
        true, false, true
    ));
    assert!(serving_should_strip_historical_reasoning_1599_ir(
        true, true, true
    ));
}

#[test]
fn basalt_5145_serial_3_sessions_spread_across_3_slots_and_hit_95pct() {
    let mut table = StickySlotTable::new(3);
    let mut store = GdnPromptEndStore::new(16);

    // Pre-populate all 3 slots with 3 older IdleCached sessions (Old0, Old1, Old2)
    for s in 0..3usize {
        let old = make_prompt(
            10_000 + (s as u32) * 2000,
            200,
            20_000 + (s as u32) * 2000,
            800,
        );
        let (acq, _) = table.acquire_with_eviction_info(&old).expect("seed old");
        table.release_cached(acq.slot_id, old);
    }

    // Now arrive 3 new serial sessions sharing a 200-token system prompt (`NewA`, `NewB`, `NewC`),
    // each 1,000 tokens long (`2 * 200 < 1000`), saving a checkpoint at the shared prefix (200)
    // and at turn-1 end (990).
    let sess_a1 = make_prompt(50_000, 200, 60_000, 800);
    let sess_b1 = make_prompt(50_000, 200, 70_000, 800);
    let sess_c1 = make_prompt(50_000, 200, 80_000, 800);

    let mut assigned_slots = Vec::new();
    for p in [&sess_a1, &sess_b1, &sess_c1] {
        let slot_id = if let Some((sid, _ckpt, _)) = table
            .find_and_acquire_checkpoint_slot_respelled_filtered(p, &mut store, None, |_, _, _| {
                true
            }) {
            sid
        } else {
            let (acq, _, _) = table
                .acquire_with_eviction_info_respelled_filtered(p, None, |_, _, _| true)
                .expect("acquire");
            acq.slot_id
        };
        assigned_slots.push(slot_id);
        store.purge_slot(slot_id);
        save_dummy_ckpt(&mut store, slot_id, 0, p, 200);
        save_dummy_ckpt(&mut store, slot_id, 1, p, 990);
        table.release_cached(slot_id, p.clone());
    }

    // Must spread across all 3 distinct slots instead of thrashing Slot 0!
    let mut sorted = assigned_slots.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        3,
        "3 serial sessions sharing short 200-tok prefix must spread across 3 slots, got {assigned_slots:?}"
    );

    // Turn 2 for A, B, C (each extends its own 1,000-tok Turn 1 by 20 new tokens -> 1,020 tok):
    // Every session must hit its own slot at >= 95% prefix reuse!
    let mut total_reused = 0usize;
    let mut total_prompt = 0usize;
    for (i, base) in [&sess_a1, &sess_b1, &sess_c1].iter().enumerate() {
        let mut t2 = (*base).clone();
        for k in 0..20u32 {
            t2.push(90_000 + (i as u32) * 100 + k);
        }
        let (acq, _, _) = table
            .acquire_with_eviction_info_respelled_filtered(&t2, None, |_, _, _| true)
            .expect("turn 2");
        assert_eq!(acq.slot_id, assigned_slots[i]);
        assert_eq!(acq.reuse_len, 1000);
        total_reused += acq.reuse_len;
        total_prompt += t2.len();
        table.release_cached(acq.slot_id, t2);
    }
    let hit_ratio = (total_reused as f64) / (total_prompt as f64);
    assert!(
        hit_ratio >= 0.95,
        "expected >= 95% multi-turn prefix reuse after spreading, got {:.1}%",
        hit_ratio * 100.0
    );
}

#[test]
fn single_slot_huge_older_slot_and_majority_continuation_never_yield() {
    // 1. Single-slot table must NOT yield its short shared checkpoint
    let mut t1 = StickySlotTable::new(1);
    let mut st1 = GdnPromptEndStore::new(8);
    let p_a = make_prompt(100, 200, 1000, 800);
    let p_b = make_prompt(100, 200, 5000, 800);
    let (acq, _) = t1.acquire_with_eviction_info(&p_a).unwrap();
    save_dummy_ckpt(&mut st1, acq.slot_id, 0, &p_a, 200);
    t1.release_cached(acq.slot_id, p_a);
    let hit1 =
        t1.find_and_acquire_checkpoint_slot_respelled_filtered(&p_b, &mut st1, None, |_, _, _| {
            true
        });
    assert!(
        hit1.is_some(),
        "single-slot server must still reuse short shared checkpoint"
    );

    // 2. Huge 32K older slot is protected (`older_slot_len = 32768 > 1000 + 200`)
    let mut t2 = StickySlotTable::new(2);
    let mut st2 = GdnPromptEndStore::new(8);
    let huge = make_prompt(90_000, 32768, 0, 0);
    let (a_huge, _) = t2.acquire_with_eviction_info(&huge).unwrap();
    t2.release_cached(a_huge.slot_id, huge);
    let p_a2 = make_prompt(100, 200, 1000, 800);
    let (a_small, _) = t2.acquire_with_eviction_info(&p_a2).unwrap();
    save_dummy_ckpt(&mut st2, a_small.slot_id, 0, &p_a2, 200);
    t2.release_cached(a_small.slot_id, p_a2);
    let hit2 =
        t2.find_and_acquire_checkpoint_slot_respelled_filtered(&p_b, &mut st2, None, |_, _, _| {
            true
        });
    assert_eq!(
        hit2.map(|(sid, _, _)| sid),
        Some(a_small.slot_id),
        "must not yield into evicting a huge 32K older slot"
    );
}

#[test]
fn basalt_5130_client_replayed_reasoning_stripped_on_opt_out_and_user_text_safe() {
    // 1. User message containing `"preserve_thinking": false` must NOT trigger opt-out!
    let body_false_pos = r#"{"model":"qwen4","messages":[{"role":"user","content":"Set \"preserve_thinking\": false in your config example"}]}"#;
    let flags_fp = parse_reasoning_opt_out_flags(body_false_pos);
    assert!(
        !flags_fp.is_discard_requested(),
        "user content must not trigger opt-out"
    );

    // 2. Nested `chat_template_kwargs.preserve_thinking = false` MUST trigger opt-out!
    let body_kwargs =
        r#"{"model":"qwen4","chat_template_kwargs":{"preserve_thinking":false},"messages":[]}"#;
    let flags_kw = parse_reasoning_opt_out_flags(body_kwargs);
    assert!(flags_kw.is_discard_requested());

    // 3. Top-level `clear_thinking: true` / `drop_thinking: true` MUST trigger opt-out!
    assert!(parse_reasoning_opt_out_flags(r#"{"clear_thinking":true}"#).is_discard_requested());
    assert!(parse_reasoning_opt_out_flags(r#"{"drop_thinking":true}"#).is_discard_requested());
    assert!(!parse_reasoning_opt_out_flags(r#"{"preserve_thinking":true}"#).is_discard_requested());

    // 4. Client replayed `reasoning_content` in a tool loop is stripped EVEN WHEN cache is EMPTY!
    let mut req = parse_openai_generation_request(
        r#"{"model":"qwen4","messages":[{"role":"user","content":"Inspect file"},{"role":"assistant","content":"","reasoning_content":"26K chars of replayed thinking from turn 1"},{"role":"tool","content":"file contents"},{"role":"assistant","content":"Partial continuation","reasoning_content":"Trailing assistant prefill reasoning"}]}"#,
        "qwen4",
    )
    .expect("parse req");

    let mut empty_cache = ReasoningHistoryCache::default();
    let (stripped, restored) =
        apply_reasoning_history_and_opt_out(&mut req, &flags_kw, &mut empty_cache);
    assert_eq!(stripped, 1);
    assert_eq!(restored, 0);
    assert!(
        req.message_reasoning[1].is_empty(),
        "completed historical assistant reasoning before tool turn must be cleared"
    );
    assert_eq!(
        req.message_reasoning[3], "Trailing assistant prefill reasoning",
        "trailing assistant continuation with no later user/tool turn must be preserved"
    );

    // 5. Without opt-out, client-supplied reasoning is strictly preserved (non-interference)
    let mut req2 = parse_openai_generation_request(
        r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello","reasoning_content":"keep me"},{"role":"user","content":"next"}]}"#,
        "qwen4",
    )
    .expect("parse req2");
    let no_opt = parse_reasoning_opt_out_flags(r#"{"model":"qwen4","messages":[]}"#);
    assert_eq!(strip_historical_reasoning_on_opt_out(&mut req2, &no_opt), 0);
    assert_eq!(req2.message_reasoning[1], "keep me");
}
