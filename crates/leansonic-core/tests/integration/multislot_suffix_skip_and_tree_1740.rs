//! Gate 5 Real Red→Green & Differential Parity Tests for Issue `#1740`:
//! 1. Non-mutating `CompiledGrammar::preview_accepts_unforced_draft_1740` refusal on forced
//!    literals and invalid schema tokens leaves grammar state and `allow_bitset()` untouched,
//!    restoring neural draft fallback via `SpecCopyController::propose_multislot_neural_skip_1740`.
//! 2. Multi-slot zero-draft / suffix-copied / grammar-forced windows preserve packed batch
//!    membership (`retained == active`, zero solo collapse) and never pollute neural `accept_ema`
//!    (`should_calibrate_neural_ema_1740`, `TensorFold#12961`).
//! 3. `C = 2` shared 32-row DFlash-2 tree topological invariants (`mg_df2_tree_node_valid_1740_ir`),
//!    strictly ascending non-clobber KV compaction, and zero-pass linear fallback (`0-ULP`).

use leansonic_core::generated_low_ir::{
    fitq2_imma_tile_m_1741_ir, mg_df2_apply_copy_skip_batch_1740_ir,
    mg_df2_c2_tree_enabled_1740_ir, mg_df2_tree_node_valid_1740_ir,
    ms_ema_calibrate_neural_window_1740_ir, ms_slot_skip_neural_draft_ir,
};
use leansonic_core::generated_spec::{
    FITQ2_IMMA_M16_TILE_1726_SSOT, FITQ2_IMMA_MT32_TILE_1741_SSOT, FITQ2_IMMA_MT64_TILE_1726_SSOT,
    MG_DF2_TREE_ALT_MARGIN_MAX_X100_1740_SSOT, MG_DF2_TREE_MAIN_CAP_WITH_ALT_1740_SSOT,
    MG_DF2_TREE_NODES_PER_STREAM_1740_SSOT, MG_DF2_TREE_SHARED_ROWS_1740_SSOT,
    MS_SUFFIX_SKIP_MIN_MATCH_1740_SSOT,
};
use leansonic_core::grammar::{CompiledGrammar, GrammarState, JsonSchema};
use leansonic_core::spec_copy_controller::{should_calibrate_neural_ema_1740, SpecCopyController};

#[test]
fn red_green_1740_grammar_preview_refusal_is_non_mutating_and_restores_neural_fallback() {
    assert_eq!(MS_SUFFIX_SKIP_MIN_MATCH_1740_SSOT, 16);

    let mut vocab: Vec<Vec<u8>> = (0u8..=127u8).map(|b| vec![b]).collect();
    let tok_true = vocab.len() as u32;
    vocab.push(b"true".to_vec());
    let tok_false = vocab.len() as u32;
    vocab.push(b"false".to_vec());
    let tok_bad = vocab.len() as u32;
    vocab.push(b"@invalid@".to_vec());

    // Strict schema: `{"ok": <boolean>}` -> opening `{"ok":` is deterministic/forced, then boolean
    // value allows either `true` or `false` (unforced), then closing `}`.
    let schema = JsonSchema::Object {
        properties: vec![("ok".to_string(), JsonSchema::Boolean, true)],
        additional_properties: false,
    };
    let mut grammar =
        CompiledGrammar::new(GrammarState::from_json_schema(schema), vocab, vec![], 64);

    // 1. At root, opening `{` is forced (`unique_allowed_token` / forced literal span) -> preview
    //    MUST refuse without mutating `state()` or `allow_bitset()`.
    let state_before_root = grammar.state().clone();
    let bitset_before_root = grammar.allow_bitset().clone();
    let forced_before_root = bitset_before_root.unique_allowed_token();
    assert!(
        !grammar.preview_accepts_unforced_draft_1740(&[u32::from(b'{')]),
        "forced grammar position must refuse blind suffix-skip preview"
    );
    assert_eq!(grammar.state(), &state_before_root);
    assert_eq!(grammar.allow_bitset(), &bitset_before_root);
    assert_eq!(
        grammar.allow_bitset().unique_allowed_token(),
        forced_before_root
    );

    // Build a >=16-token repeated suffix history so `SuffixDrafter` yields `match_len >= 16`.
    let mut prompt: Vec<u32> = (10u32..30u32).collect();
    prompt.push(tok_true);
    prompt.push(u32::from(b'}'));
    prompt.extend(10u32..30u32);

    let mut ctrl = SpecCopyController::new(&prompt, 256, 16);
    let refused_forced = ctrl.propose_multislot_neural_skip_1740(
        &[],
        2,
        1024,
        64,
        true,
        true,
        false,
        Some(&grammar),
    );
    assert!(
        !refused_forced.skip_neural_drafter && refused_forced.draft_tokens.is_empty(),
        "forced grammar step must fail closed to neural/guided drafter"
    );
    assert_eq!(grammar.state(), &state_before_root);

    // 2. Advance grammar cleanly through the forced object header to the unforced boolean value.
    while let Some(forced_tid) = grammar.allow_bitset().unique_allowed_token() {
        assert!(grammar.advance_token(forced_tid));
    }
    let state_before_bool = grammar.state().clone();
    let bitset_before_bool = grammar.allow_bitset().clone();
    assert!(
        bitset_before_bool.unique_allowed_token().is_none(),
        "boolean value position has multiple valid continuations (unforced)"
    );

    // Invalid draft token (`@invalid@`) must be refused with zero state mutation.
    let mut bad_prompt: Vec<u32> = (40u32..60u32).collect();
    bad_prompt.push(tok_bad);
    bad_prompt.push(u32::from(b'}'));
    bad_prompt.extend(40u32..60u32);
    let mut bad_ctrl = SpecCopyController::new(&bad_prompt, 256, 16);
    let refused_invalid = bad_ctrl.propose_multislot_neural_skip_1740(
        &[],
        2,
        1024,
        64,
        true,
        true,
        false,
        Some(&grammar),
    );
    assert!(!refused_invalid.skip_neural_drafter);
    assert_eq!(grammar.state(), &state_before_bool);
    assert_eq!(grammar.allow_bitset(), &bitset_before_bool);

    // Valid unforced draft `[tok_true]` (`slot_draft_share = 1`) succeeds with zero state mutation!
    let ok_decision = ctrl.propose_multislot_neural_skip_1740(
        &[],
        1,
        1024,
        64,
        true,
        true,
        false,
        Some(&grammar),
    );
    assert!(ok_decision.skip_neural_drafter);
    assert_eq!(ok_decision.draft_tokens, vec![tok_true]);
    assert!(ok_decision.suffix_match_len >= MS_SUFFIX_SKIP_MIN_MATCH_1740_SSOT);
    assert_eq!(grammar.state(), &state_before_bool);
    assert_eq!(grammar.allow_bitset(), &bitset_before_bool);
    assert!(grammar.advance_token(tok_false));
}

#[test]
fn red_green_1740_multislot_skip_guards_and_ema_exclusion() {
    assert!(!ms_slot_skip_neural_draft_ir(
        15, 7, 7, 512, 128, true, false, true
    ));
    assert!(!ms_slot_skip_neural_draft_ir(
        24, 6, 7, 512, 128, true, false, true
    ));
    assert!(!ms_slot_skip_neural_draft_ir(
        24, 7, 7, 6, 128, true, false, true
    ));
    assert!(!ms_slot_skip_neural_draft_ir(
        24, 7, 7, 512, 6, true, false, true
    ));
    assert!(!ms_slot_skip_neural_draft_ir(
        24, 7, 7, 512, 128, false, false, true
    ));
    assert!(!ms_slot_skip_neural_draft_ir(
        24, 7, 7, 512, 128, true, true, true
    ));
    assert!(!ms_slot_skip_neural_draft_ir(
        24, 7, 7, 512, 128, true, false, false
    ));
    assert!(ms_slot_skip_neural_draft_ir(
        16, 7, 7, 512, 128, true, false, true
    ));

    assert!(mg_df2_apply_copy_skip_batch_1740_ir(0, 1, 16));
    assert!(mg_df2_apply_copy_skip_batch_1740_ir(0, 2, 16));
    assert!(mg_df2_apply_copy_skip_batch_1740_ir(0, 4, 16));
    assert!(!mg_df2_apply_copy_skip_batch_1740_ir(1, 2, 16));
    assert!(!mg_df2_apply_copy_skip_batch_1740_ir(2, 4, 16));
    assert!(mg_df2_apply_copy_skip_batch_1740_ir(4, 8, 8));
    assert!(mg_df2_apply_copy_skip_batch_1740_ir(1, 16, 4));
    assert!(!mg_df2_apply_copy_skip_batch_1740_ir(8, 8, 8));

    // TensorFold#12961: zero-draft, suffix-copied, and grammar-forced windows must NEVER update
    // neural drafter acceptance EMA / CurveK survival tables.
    assert!(!should_calibrate_neural_ema_1740(0, false, false));
    assert!(!should_calibrate_neural_ema_1740(7, true, false));
    assert!(!should_calibrate_neural_ema_1740(7, false, true));
    assert!(!ms_ema_calibrate_neural_window_1740_ir(15, true, true));
    assert!(should_calibrate_neural_ema_1740(7, false, false));

    // Verify rollback synchronization (`sync_to_committed_history`) rewinds cleanly without stale suffixes.
    let mut hist: Vec<u32> = (100u32..120u32).collect();
    hist.extend([901, 902, 903]);
    hist.extend(100u32..120u32);
    let mut ctrl = SpecCopyController::new(&hist, 202_048, 16);
    let hit = ctrl.propose_multislot_neural_skip_1740(&[], 3, 1024, 64, true, true, false, None);
    assert!(hit.skip_neural_drafter && hit.draft_tokens == vec![901, 902, 903]);

    let mut rewound: Vec<u32> = (100u32..120u32).collect();
    rewound.extend([777, 778, 779]);
    rewound.extend(100u32..120u32);
    ctrl.sync_to_committed_history(&rewound);
    let hit_after =
        ctrl.propose_multislot_neural_skip_1740(&[], 3, 1024, 64, true, true, false, None);
    assert!(hit_after.skip_neural_drafter && hit_after.draft_tokens == vec![777, 778, 779]);
}

#[test]
fn red_green_1740_c2_shared_32row_tree_topology_compaction_and_linear_fallback() {
    assert_eq!(MG_DF2_TREE_NODES_PER_STREAM_1740_SSOT, 16);
    assert_eq!(MG_DF2_TREE_SHARED_ROWS_1740_SSOT, 32);
    assert_eq!(MG_DF2_TREE_MAIN_CAP_WITH_ALT_1740_SSOT, 12);
    assert_eq!(MG_DF2_TREE_ALT_MARGIN_MAX_X100_1740_SSOT, 350);

    // Tree pass activates strictly for `C = 2, verify_k = 16, !has_basin_kv, tree_opt_in = true`.
    assert!(mg_df2_c2_tree_enabled_1740_ir(2, 16, false, true));
    for bad_c in [0u64, 1, 3, 4, 8, 16] {
        assert!(!mg_df2_c2_tree_enabled_1740_ir(bad_c, 16, false, true));
    }
    assert!(!mg_df2_c2_tree_enabled_1740_ir(2, 8, false, true));
    assert!(!mg_df2_c2_tree_enabled_1740_ir(2, 16, true, true));
    assert!(!mg_df2_c2_tree_enabled_1740_ir(2, 16, false, false));

    // Construct a full 16-node stream tree (`main_len = 12` + `alt0` at 12 + `alt0_child` at 13 +
    // `alt1` at 14 + `alt2` at 15) and validate every node via Lean-emitted `mg_df2_tree_node_valid_1740_ir`.
    let mut parent = [-1i32; 16];
    let mut depth = [0u32; 16];
    let mut mask = [0u32; 16];
    mask[0] = 1;
    for u in 1..12usize {
        parent[u] = (u - 1) as i32;
        depth[u] = u as u32;
        mask[u] = mask[u - 1] | (1u32 << u);
    }
    parent[12] = 0;
    depth[12] = 1;
    mask[12] = mask[0] | (1u32 << 12);
    parent[13] = 12;
    depth[13] = 2;
    mask[13] = mask[12] | (1u32 << 13);
    parent[14] = 1;
    depth[14] = 2;
    mask[14] = mask[1] | (1u32 << 14);
    parent[15] = 2;
    depth[15] = 3;
    mask[15] = mask[2] | (1u32 << 15);

    assert!(mg_df2_tree_node_valid_1740_ir(
        0,
        0,
        mask[0] as u64,
        depth[0] as u64
    ));
    for u in 1..16usize {
        let p_plus1 = (parent[u] + 1) as u64;
        assert!(
            mg_df2_tree_node_valid_1740_ir(u as u64, p_plus1, mask[u] as u64, depth[u] as u64),
            "tree node {u} failed Lean topological invariant"
        );
    }

    // Verify ascending KV compaction on a branch-accepted path `[0, 12, 13]` never clobbers any
    // uncopied source row and yields the exact contiguous sequence `[row_0, row_12, row_13]`.
    let mut kv_slots: Vec<u32> = (1000..1016).collect();
    let accepted_u = [0usize, 12, 13];
    for (r, &u_r) in accepted_u.iter().enumerate() {
        assert!(r <= u_r);
        if u_r > r {
            kv_slots[r] = kv_slots[u_r];
        }
    }
    assert_eq!(&kv_slots[..3], &[1000, 1012, 1013]);

    // Zero-pass linear fallback (`0` branches -> `parent_plus1 = u`, `mask[u] = (1 << (u + 1)) - 1`)
    for u in 1..16usize {
        let lin_mask_u = (1u64 << (u + 1)) - 1;
        assert!(mg_df2_tree_node_valid_1740_ir(
            u as u64, u as u64, lin_mask_u, u as u64,
        ));
    }
}

#[test]
fn red_green_1741_fitq2_mt32_tile_dispatch_ssot_parity() {
    assert_eq!(FITQ2_IMMA_M16_TILE_1726_SSOT, 16);
    assert_eq!(FITQ2_IMMA_MT32_TILE_1741_SSOT, 32);
    assert_eq!(FITQ2_IMMA_MT64_TILE_1726_SSOT, 64);
    leansonic_fitq2::set_fitq2_mt32_mode_1741(1);
    for m in 2usize..=128usize {
        let lean_tile = fitq2_imma_tile_m_1741_ir(m as u64) as u32;
        let (rt_tile_single, k_single) =
            leansonic_fitq2::select_imma_tile_and_kernel_1741(m, false);
        let (rt_tile_grp, k_grp) = leansonic_fitq2::select_imma_tile_and_kernel_1741(m, true);
        assert_eq!(lean_tile, rt_tile_single, "single tile mismatch at M={m}");
        assert_eq!(lean_tile, rt_tile_grp, "grouped tile mismatch at M={m}");
        match m {
            2..=16 => {
                assert_eq!(lean_tile, 16);
                assert_eq!(k_single, "fitq2_gemm_imma_s8");
                assert_eq!(k_grp, "fitq2_grouped4_gemm_imma_s8");
            }
            17..=32 => {
                assert_eq!(lean_tile, 32);
                assert_eq!(k_single, "fitq2_gemm_imma_s8_mt32");
                assert_eq!(k_grp, "fitq2_grouped4_gemm_imma_s8_mt32");
            }
            _ => {
                assert_eq!(lean_tile, 64);
                assert_eq!(k_single, "fitq2_gemm_imma_s8_mt64");
                assert_eq!(k_grp, "fitq2_grouped4_gemm_imma_s8_mt64");
            }
        }
    }
}
