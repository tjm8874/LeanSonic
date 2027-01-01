//! Issue `#1660` Red->Green Verification Suite:
//! Qwen4-35B 16 GB Spilled-MoE Multi-Slot Speculative Verify Bounds, Bevy Prefetch/Exec
//! Parity, Graph-Capture Guard, `Q4MsVerifySnap` Right-Sizing & Multi-Slot VRAM Reserve.

use leansonic_core::generated_low_ir::{
    ms_bevy_verify_eligible_1660_ir, ms_lm_head_chunk_rows_1660_ir, ms_spilled_cap_k_draft_1660_ir,
    ms_spilled_verify_snap_max_b_1660_ir, ms_verify_graph_capture_allowed_1660_ir,
    ms_verify_pf_scratch_needs_realloc_1660_ir, q4_16gb_moe_reserve_bytes_1660_ir,
};

const Q4_VOCAB_ROW_BYTES: u64 = (leansonic_core::generated_spec::Q4_VOCAB_1336_SSOT as u64) * 4; // 993,280 B

#[test]
fn red_green_16slot_logits_chunking_prevents_32row_oob_write_1660() {
    // Exact reproduction of the `CUDA error 700` captured on physical `RTX 5070 Ti 16 GB`:
    // `init_slots(16)` allocates `d_logits_c4` = 16 * 248,320 * 4 = 15,892,480 B.
    let alloc_16_bytes = 16 * Q4_VOCAB_ROW_BYTES;
    assert_eq!(alloc_16_bytes, 15_892_480);

    // Legacy `(b - off).min(32)` at `b = 32, off = 0` requested 32 rows = 31,784,960 B (> 15,892,480 B!).
    let b_32 = std::hint::black_box(32u64);
    let legacy_sub = b_32.min(32);
    assert!(legacy_sub * Q4_VOCAB_ROW_BYTES > alloc_16_bytes);

    // Verified LowRustIR chunker splits any `b` in 1..=128 into exact in-bounds chunks!
    for b in 1..=128u64 {
        for cap_rows in [1u64, 4, 8, 16, 24, 32, 64] {
            let byte_len = cap_rows * Q4_VOCAB_ROW_BYTES;
            let mut off = 0u64;
            let mut covered = 0u64;
            while off < b {
                let sub = ms_lm_head_chunk_rows_1660_ir(b, off, byte_len);
                assert!(sub >= 1, "must make positive progress for b={b} off={off}");
                assert!(sub <= 32, "must respect 32-row kernel bound");
                assert!(
                    sub * Q4_VOCAB_ROW_BYTES <= byte_len,
                    "sub={sub} exceeds d_logits_c4 byte_len={byte_len}"
                );
                assert!(off + sub <= b);
                off += sub;
                covered += sub;
            }
            assert_eq!(covered, b);
        }
    }

    // Degenerate `< 1` row allocation fails closed with `sub == 0`.
    assert_eq!(
        ms_lm_head_chunk_rows_1660_ir(32, 0, Q4_VOCAB_ROW_BYTES - 1),
        0
    );
}

#[test]
fn bevy_prefetch_and_exec_are_unified_across_all_batch_sizes_1660() {
    for is_res in [0u64, 1] {
        for bevy_en in [0u64, 1] {
            for b in 0..=128u64 {
                let ok = ms_bevy_verify_eligible_1660_ir(is_res, bevy_en, b);
                let expected = is_res == 0 && bevy_en != 0 && (1..=64).contains(&b);
                assert_eq!(
                    ok, expected,
                    "mismatch at is_res={is_res} bevy={bevy_en} b={b}"
                );
            }
        }
    }
}

#[test]
fn spilled_moe_disables_verify_graph_capture_and_rechecks_pf_scratch_1660() {
    assert!(ms_verify_graph_capture_allowed_1660_ir(0, 0, 0));
    assert!(ms_verify_graph_capture_allowed_1660_ir(0, 0, 15));
    assert!(!ms_verify_graph_capture_allowed_1660_ir(0, 0, 16));
    assert!(!ms_verify_graph_capture_allowed_1660_ir(0, 1, 0));
    for spilled in [1u64, 13, 16, 40] {
        assert!(
            !ms_verify_graph_capture_allowed_1660_ir(spilled, 0, 0),
            "spilled_layers={spilled} must never capture CUDA Graph over Bevy/HostPinned MoE"
        );
    }

    // Missing pf_scratch (dropped after >128-tok 16GB prefill), compact modes, or small max_b trigger realloc.
    assert!(ms_verify_pf_scratch_needs_realloc_1660_ir(0, 0, 0, 0, 32));
    assert!(ms_verify_pf_scratch_needs_realloc_1660_ir(
        1, 1, 0, 2048, 32
    ));
    assert!(ms_verify_pf_scratch_needs_realloc_1660_ir(
        1, 0, 1, 2048, 32
    ));
    assert!(ms_verify_pf_scratch_needs_realloc_1660_ir(1, 0, 0, 32, 64));
    assert!(!ms_verify_pf_scratch_needs_realloc_1660_ir(1, 0, 0, 64, 64));
    assert!(!ms_verify_pf_scratch_needs_realloc_1660_ir(
        1, 0, 0, 2048, 128
    ));
}

#[test]
fn spilled_verify_snap_and_k_cap_fit_64_rows_while_resident_keeps_256_1660() {
    assert_eq!(ms_spilled_verify_snap_max_b_1660_ir(0), 256);
    assert_eq!(ms_spilled_verify_snap_max_b_1660_ir(13), 64);

    for slots in 1..=32u64 {
        for req_k in 1..=15u64 {
            let k_res = ms_spilled_cap_k_draft_1660_ir(0, slots, req_k);
            assert_eq!(k_res, req_k.min(7));
            assert!(slots * (1 + k_res) <= 256);

            let k_sp = ms_spilled_cap_k_draft_1660_ir(15, slots, req_k);
            assert!(
                slots * (1 + k_sp) <= 64,
                "spilled slots={slots} req_k={req_k} -> k={k_sp} exceeds 64 rows"
            );
        }
    }
    // Concrete 16 GB multi-slot operating points:
    assert_eq!(ms_spilled_cap_k_draft_1660_ir(15, 16, 7), 3); // 16 * 4 = 64 rows (`B <= 64`)
    assert_eq!(ms_spilled_cap_k_draft_1660_ir(15, 8, 7), 7); // 8 * 8 = 64 rows
    assert_eq!(ms_spilled_cap_k_draft_1660_ir(15, 32, 7), 1); // 32 * 2 = 64 rows
}

#[test]
fn moe_reserve_preserves_c1_and_scales_for_16gb_multiseq_1660() {
    let mib = 1024u64 * 1024;
    // Non-16GB or non-NVFP4 stays exact 768 MiB:
    assert_eq!(
        q4_16gb_moe_reserve_bytes_1660_ir(0, 1, 16, 4096, 2, 1),
        768 * mib
    );
    assert_eq!(
        q4_16gb_moe_reserve_bytes_1660_ir(1, 0, 16, 4096, 2, 1),
        768 * mib
    );

    // 16 GB NVFP4 C=1 with drafter stays exact 1,536 MiB (#703 compat); without drafter = 1,024 MiB:
    assert_eq!(
        q4_16gb_moe_reserve_bytes_1660_ir(1, 1, 1, 4096, 2, 1),
        1536 * mib
    );
    assert_eq!(
        q4_16gb_moe_reserve_bytes_1660_ir(1, 1, 1, 4096, 2, 0),
        1024 * mib
    );

    // Monotone in planned_slots (1 <= 4 <= 8 <= 16 <= 32):
    let r1 = q4_16gb_moe_reserve_bytes_1660_ir(1, 1, 1, 2048, 2, 1);
    let r4 = q4_16gb_moe_reserve_bytes_1660_ir(1, 1, 4, 2048, 2, 1);
    let r8 = q4_16gb_moe_reserve_bytes_1660_ir(1, 1, 8, 2048, 2, 1);
    let r16 = q4_16gb_moe_reserve_bytes_1660_ir(1, 1, 16, 2048, 2, 1);
    let r32 = q4_16gb_moe_reserve_bytes_1660_ir(1, 1, 32, 2048, 2, 1);
    assert!(r1 < r4 && r4 < r8 && r8 < r16 && r16 < r32);
    assert_eq!(r16, 3168 * mib);
}
