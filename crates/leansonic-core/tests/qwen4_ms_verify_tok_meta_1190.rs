//! Regression contract for #1190: `multiseq_verify` slices `h_tok_ids` as `256 + 512 = 768`
//! `i32`s and copies `(256 + b * 2) * 4` bytes into `pf_ref.tok_ids`, so both allocations
//! must cover at least `768 * 4` bytes even on `16 GB` GPUs where `max_b == 256`.

#[test]
fn qwen4_tok_ids_and_host_tok_ids_cover_multiseq_verify_meta_768() {
    let src = include_str!("../src/blocks/gdn_qsa_moe/ragged_prefill.rs");
    let mv_src = include_str!("../src/blocks/gdn_qsa_moe/multiseq_verify.rs");
    assert!(
        mv_src.contains("from_raw_parts_mut(h_tok_ptr, 256 + 512)"),
        "expected multiseq_verify 256 + 512 slice changed; update contract test"
    );
    assert!(
        src.contains("p.reserve(b.max(768) * 4)?"),
        "tok_ids device buffer must reserve at least 768 * 4 bytes (issue #1190)"
    );
    let host_alloc_count = src
        .matches("PinnedHostBuf::alloc_zeroed(ctx, b.max(768) * 4)?")
        .count();
    assert_eq!(
        host_alloc_count, 2,
        "both h_tok_ids pinned host buffers must allocate at least 768 * 4 bytes (issue #1190)"
    );
}
