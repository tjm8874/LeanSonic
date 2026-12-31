//! Issue `#1529` Milestone A: Pilot 3 Verified Blocks (`gdn`, `qsa`, `dflash2`)
//! & Muse-Glimmer DFlash-2 CUDA Graph 0-ULP + ABBA verification.

use leansonic_core::blocks::mixer::{
    GdnBlock, GdnBlockSpec, QsaBlock, QsaBlockSpec, QsaKvQuantMode,
};
use leansonic_core::blocks::spec::{DFlash2Block, DFlash2BlockSpec};
use leansonic_core::blocks::{BlockStateOps, MixerBlock, SpecBlock};
use leansonic_core::common_cuda::inline_common_cuda;

#[test]
fn milestone_a_pilot_blocks_static_dispatch_lifecycle() {
    let mut gdn = MixerBlock::Gdn(GdnBlock::new(GdnBlockSpec::qwen4(), 4).unwrap());
    let mut qsa = MixerBlock::Qsa(
        QsaBlock::new(QsaBlockSpec::qwen38(4096, QsaKvQuantMode::Int8Group32), 4).unwrap(),
    );
    let mut df2 =
        SpecBlock::DFlash2(DFlash2Block::new(DFlash2BlockSpec::muse_glimmer(), 4).unwrap());

    assert!(gdn.state_layout().respects_blackwell_cliffs());
    assert!(qsa.state_layout().respects_blackwell_cliffs());
    assert!(df2.state_layout().respects_blackwell_cliffs());
    assert!(gdn.state_layout().rollback_reversible);
    assert!(qsa.state_layout().rollback_reversible);
    assert!(df2.state_layout().rollback_reversible);

    gdn.reset_slot(0).unwrap();
    qsa.reset_slot(0).unwrap();
    df2.reset_slot(0).unwrap();
    assert_eq!(gdn.slot_pos(0), 0);
    assert_eq!(qsa.slot_pos(0), 0);
    assert_eq!(df2.slot_pos(0), 0);
}

#[test]
fn milestone_a_cuda_block_headers_expand_cleanly_for_nvrtc() {
    let mg_df2 = leansonic_core::muse_glimmer_gpu::dflash2::cuda_mg_df2_src_nvrtc();
    assert!(!mg_df2.contains("#include \""));
    assert!(mg_df2.contains("namespace leansonic::blocks::dflash2"));
    assert!(mg_df2.contains("mg_df2_bidir_attn_tc"));

    let q38_gdn = inline_common_cuda(include_str!("../../../../kernels/qwen38_gdn_wy_sm120.cu"));
    assert!(!q38_gdn.contains("#include \"blocks/"));
    assert!(q38_gdn.contains("namespace leansonic::blocks::gdn"));

    let q38_qsa = inline_common_cuda(include_str!("../../../../kernels/qwen38_qsa_sm120.cu"));
    assert!(!q38_qsa.contains("#include \"blocks/"));
    assert!(q38_qsa.contains("namespace leansonic::blocks::qsa"));
    assert!(q38_qsa.contains("leansonic::blocks::qsa::qsa_warp_minmax"));

    let q4_h1 = inline_common_cuda(include_str!(
        "../../../../kernels/include/qwen4/01_helpers_and_decode.cuh"
    ));
    assert!(!q4_h1.contains("#include \"blocks/"));
    assert!(q4_h1.contains("namespace leansonic::blocks::gdn"));
    assert!(q4_h1.contains("namespace leansonic::blocks::qsa"));
}

#[test]
#[ignore = "requires Blackwell GPU + canonical Muse-Glimmer-1.5 + DFlash-2 assistant weights"]
fn mg_df2_cuda_graph_0ulp_and_abba_1529() {
    use leansonic_core::muse_glimmer_gpu::MuseGlimmerGpuEngine;
    use std::path::Path;
    use std::time::Instant;

    let model_dir = std::env::var("MG_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
    let pairs: usize = std::env::var("MG_DF2_ABBA_PAIRS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let gen_tokens: usize = std::env::var("MG_DF2_GEN_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);

    // Deterministic technical prompt (128 tokens)
    let prompt: Vec<u32> = (0..128u32).map(|i| 100 + (i * 37) % 5000).collect();

    // Load baseline (DF2 graph OFF) vs candidate (DF2 graph ON) — toggle via env before load
    std::env::set_var("LEANSONIC_MG_DF2_GRAPH", "0");
    let mut eng_off =
        MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), 4096).expect("load MG graph=0");
    assert!(
        eng_off
            .load_dflash2_from_dir(Path::new(&model_dir))
            .expect("load df2 off"),
        "DFlash-2 assistant must be loaded"
    );
    eng_off.reset();
    let first_off = eng_off.prefill_slot(0, &prompt).expect("prefill off");
    let (toks_off, acc_off, cyc_off) = eng_off
        .decode_dflash2_n(first_off, gen_tokens)
        .expect("decode off");
    let stats_off = eng_off.df2_graph_stats().unwrap();
    assert_eq!(stats_off.0, 0, "graph=0 must have 0 graph hits");
    assert_eq!(stats_off.1, 0, "graph=0 must have 0 captures");
    drop(eng_off);

    std::env::set_var("LEANSONIC_MG_DF2_GRAPH", "1");
    let mut eng_on =
        MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), 4096).expect("load MG graph=1");
    assert!(
        eng_on
            .load_dflash2_from_dir(Path::new(&model_dir))
            .expect("load df2 on"),
        "DFlash-2 assistant must be loaded"
    );
    eng_on.reset();
    let first_on = eng_on.prefill_slot(0, &prompt).expect("prefill on");
    assert_eq!(first_off, first_on, "prefill first token 0-ULP mismatch");
    let (toks_on, acc_on, cyc_on) = eng_on
        .decode_dflash2_n(first_on, gen_tokens)
        .expect("decode on");
    assert_eq!(
        toks_off, toks_on,
        "Muse-Glimmer DFlash-2 CUDA Graph 0-ULP token mismatch!"
    );
    assert_eq!(acc_off, acc_on, "accepted count mismatch");
    assert_eq!(cyc_off, cyc_on, "draft cycle count mismatch");
    let stats_on = eng_on.df2_graph_stats().unwrap();
    assert!(
        stats_on.1 >= 1 && stats_on.0 > 0,
        "expected >=1 capture and >0 warm hits, got {stats_on:?}"
    );
    eprintln!(
        "[1529-mg-df2] 0-ULP PASS ({} tokens, acc={acc_on}, cycles={cyc_on}), graph_stats={stats_on:?}",
        toks_on.len()
    );

    if pairs == 0 {
        return;
    }

    // Interleaved ABBA using a single resident engine (+0 B extra VRAM)
    let mut ms_off = Vec::with_capacity(pairs);
    let mut ms_on = Vec::with_capacity(pairs);
    // Warmup one full pass in graph=1 mode
    eng_on.reset();
    let f0 = eng_on.prefill_slot(0, &prompt).unwrap();
    let _ = eng_on.decode_dflash2_n(f0, gen_tokens).unwrap();

    for p in 0..pairs {
        let on_first = (p % 2) == 1;
        for &is_on in if on_first {
            &[true, false]
        } else {
            &[false, true]
        } {
            eng_on.set_df2_graph_enabled(is_on);
            eng_on.reset();
            let first = eng_on.prefill_slot(0, &prompt).unwrap();
            let t0 = Instant::now();
            let (got, acc, cyc) = eng_on.decode_dflash2_n(first, gen_tokens).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(got, toks_off, "ABBA parity mismatch (is_on={is_on})");
            assert_eq!((acc, cyc), (acc_off, cyc_off));
            if is_on {
                ms_on.push(dt);
            } else {
                ms_off.push(dt);
            }
        }
    }
    ms_off.sort_by(|a, b| a.total_cmp(b));
    ms_on.sort_by(|a, b| a.total_cmp(b));
    let med_off = ms_off[ms_off.len() / 2];
    let med_on = ms_on[ms_on.len() / 2];
    let tps_off = (gen_tokens as f64) / (med_off / 1000.0);
    let tps_on = (gen_tokens as f64) / (med_on / 1000.0);
    let pct = (tps_on / tps_off - 1.0) * 100.0;
    let avg_acc = (acc_on as f64) / (cyc_on.max(1) as f64);
    eprintln!(
        "[1529-mg-df2-ABBA] N={pairs} gen={gen_tokens} avg_acc={avg_acc:.2} cyc={cyc_on}: eager_med={med_off:.2}ms ({tps_off:.2} tok/s) vs graph_med={med_on:.2}ms ({tps_on:.2} tok/s), delta={pct:+.2}%"
    );
}
