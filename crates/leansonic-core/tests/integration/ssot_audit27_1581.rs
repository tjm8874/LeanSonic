//! Issue `#1581`: Self-SSOT % Audit #27 Gate 3/5 Red->Green verification.
//!
//! Validates Lean 4 SSOT constants and LowRustIR invariants for:
//! 1. Muse-Glimmer 64-row SWA block partition (`TGT_BLKS * BLK_ROWS == TGT_WIN`, `DF2_BLKS * BLK_ROWS == DF2_WIN`).
//! 2. Qwen4 spilled NVFP4 layer weight/scale byte-layout conservation & headroom.
//! 3. HTTP serving POSIX `poll` / `kqueue` / `recv` ABI flag disjointness.
//! 4. Shared `InklingChannelDecoder` & `QwenChannelDecoder` hoisted into `leansonic_core::serving::channel_dialects`.

use leansonic_core::generated_low_ir::{
    mg_swa_block_partition_ok_1581_ir, q4_nvfp4_spilled_bytes_ok_1581_ir,
};
use leansonic_core::generated_spec::{
    KQUEUE_EVFILT_READ_1581_SSOT, KQUEUE_EV_ADD_1581_SSOT, KQUEUE_EV_EOF_1581_SSOT,
    KQUEUE_EV_ONESHOT_1581_SSOT, MG_SOLO_DENSE_REL_1581_SSOT, MG_SOLO_KV_PER_64K_REL_1581_SSOT,
    MG_SWA_BLK_ROWS_1581_SSOT, MG_SWA_DF2_BLKS_1581_SSOT, MG_SWA_DF2_WIN_1581_SSOT,
    MG_SWA_TGT_BLKS_1581_SSOT, MG_SWA_TGT_WIN_1581_SSOT, POSIX_MSG_DONTWAIT_BSD_1581_SSOT,
    POSIX_MSG_DONTWAIT_LINUX_1581_SSOT, POSIX_MSG_PEEK_1581_SSOT, POSIX_POLLERR_1581_SSOT,
    POSIX_POLLHUP_1581_SSOT, POSIX_POLLRDHUP_1581_SSOT, Q4_NVFP4_LAYER_DNSC2_BYTES_1581_SSOT,
    Q4_NVFP4_LAYER_DNSC_BYTES_1581_SSOT, Q4_NVFP4_LAYER_DN_BYTES_1581_SSOT,
    Q4_NVFP4_LAYER_GUSC2_BYTES_1581_SSOT, Q4_NVFP4_LAYER_GUSC_BYTES_1581_SSOT,
    Q4_NVFP4_LAYER_GU_BYTES_1581_SSOT, Q4_PF_STAGE_MIN_FREE_BYTES_1581_SSOT, QWEN_TOK_IM_END_SSOT,
    QWEN_TOK_THINK_CLOSE_SSOT, QWEN_TOK_THINK_OPEN_SSOT,
};
use leansonic_core::serving::{ActiveChannel, InklingChannelDecoder, QwenChannelDecoder};

#[test]
fn gate5_1581_swa_block_partition_and_spilled_bytes_red_green() {
    assert!(mg_swa_block_partition_ok_1581_ir(
        MG_SWA_BLK_ROWS_1581_SSOT as u64,
        MG_SWA_TGT_WIN_1581_SSOT as u64,
        MG_SWA_TGT_BLKS_1581_SSOT as u64,
    ));
    assert!(mg_swa_block_partition_ok_1581_ir(
        MG_SWA_BLK_ROWS_1581_SSOT as u64,
        MG_SWA_DF2_WIN_1581_SSOT as u64,
        MG_SWA_DF2_BLKS_1581_SSOT as u64,
    ));
    // Negative controls (planted partition mismatches MUST fail closed).
    assert!(!mg_swa_block_partition_ok_1581_ir(64, 2176, 33));
    assert!(!mg_swa_block_partition_ok_1581_ir(64, 2112, 34));
    assert!(!mg_swa_block_partition_ok_1581_ir(0, 0, 1));

    // Monotone Solo adaptive tables.
    assert!(MG_SOLO_DENSE_REL_1581_SSOT.windows(2).all(|w| w[0] < w[1]));
    assert!(MG_SOLO_KV_PER_64K_REL_1581_SSOT
        .windows(2)
        .all(|w| w[0] < w[1]));

    // Qwen4 spilled NVFP4 layer byte layout conservation + negative controls.
    assert!(q4_nvfp4_spilled_bytes_ok_1581_ir(
        Q4_NVFP4_LAYER_GU_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_GUSC_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_GUSC2_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DN_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DNSC_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DNSC2_BYTES_1581_SSOT as u64,
        Q4_PF_STAGE_MIN_FREE_BYTES_1581_SSOT as u64,
    ));
    // Planted mismatch: corrupted GU size or insufficient free staging headroom.
    assert!(!q4_nvfp4_spilled_bytes_ok_1581_ir(
        Q4_NVFP4_LAYER_GU_BYTES_1581_SSOT as u64 - 1,
        Q4_NVFP4_LAYER_GUSC_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_GUSC2_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DN_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DNSC_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DNSC2_BYTES_1581_SSOT as u64,
        Q4_PF_STAGE_MIN_FREE_BYTES_1581_SSOT as u64,
    ));
    assert!(!q4_nvfp4_spilled_bytes_ok_1581_ir(
        Q4_NVFP4_LAYER_GU_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_GUSC_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_GUSC2_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DN_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DNSC_BYTES_1581_SSOT as u64,
        Q4_NVFP4_LAYER_DNSC2_BYTES_1581_SSOT as u64,
        400 * 1024 * 1024,
    ));
}

#[test]
fn gate3_1581_http_posix_abi_and_shared_channel_decoders_parity() {
    assert_eq!(POSIX_POLLERR_1581_SSOT & POSIX_POLLHUP_1581_SSOT, 0);
    assert_eq!(POSIX_POLLHUP_1581_SSOT & POSIX_POLLRDHUP_1581_SSOT, 0);
    assert_eq!(KQUEUE_EVFILT_READ_1581_SSOT, -1);
    assert_eq!(KQUEUE_EV_ADD_1581_SSOT & KQUEUE_EV_ONESHOT_1581_SSOT, 0);
    assert_eq!(KQUEUE_EV_ADD_1581_SSOT & KQUEUE_EV_EOF_1581_SSOT, 0);
    assert_eq!(
        POSIX_MSG_PEEK_1581_SSOT & POSIX_MSG_DONTWAIT_BSD_1581_SSOT,
        0
    );
    assert_eq!(
        POSIX_MSG_PEEK_1581_SSOT & POSIX_MSG_DONTWAIT_LINUX_1581_SSOT,
        0
    );

    // Shared `QwenChannelDecoder` byte-exact `<think>` separation.
    let mut qdec = QwenChannelDecoder::new(false);
    assert_eq!(
        qdec.push_token_with(QWEN_TOK_THINK_OPEN_SSOT, true, |_| b"<think>"),
        ActiveChannel::None
    );
    assert_eq!(
        qdec.push_token_with(100, false, |_| b"plan"),
        ActiveChannel::Thinking
    );
    assert_eq!(
        qdec.push_token_with(QWEN_TOK_THINK_CLOSE_SSOT, true, |_| b"</think>"),
        ActiveChannel::None
    );
    assert_eq!(
        qdec.push_token_with(101, false, |_| b"answer"),
        ActiveChannel::VisibleText
    );
    qdec.push_token_with(QWEN_TOK_IM_END_SSOT, true, |_| b"<|im_end|>");
    assert!(qdec.answer_complete);
    assert_eq!(qdec.reasoning_bytes, b"plan");
    assert_eq!(qdec.text_bytes, b"answer");

    // Shared `InklingChannelDecoder` byte-exact thinking/text/tool separation.
    let mut idec = InklingChannelDecoder::new_for_effort_with_tools("low", true);
    assert_eq!(idec.push_token_with(200008, |_| b""), ActiveChannel::None);
    assert_eq!(
        idec.push_token_with(42, |_| b"thought"),
        ActiveChannel::Thinking
    );
    assert_eq!(idec.push_token_with(200004, |_| b""), ActiveChannel::None);
    assert_eq!(
        idec.push_token_with(43, |_| b"visible"),
        ActiveChannel::VisibleText
    );
    assert_eq!(idec.reasoning_bytes, b"thought");
    assert_eq!(idec.text_bytes, b"visible");
}
