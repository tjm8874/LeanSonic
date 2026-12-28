//! CPU Unit & SSOT Contract Tests for `#1602`:
//! Unified 4-bit / 5-bit `GS=64` BF16-TC (`m16n8k16`) Certified LM Head in `blocks/head`.

use leansonic_core::blocks::head::{Bf16TcCertHeadGpu, CertHeadProxyMode, CertifiedHeadSpec};
use leansonic_core::common_cuda::inline_common_cuda;
use leansonic_core::generated_spec::{
    CERT_HEAD_BF16TC_GS_1602_SSOT, CERT_HEAD_BF16TC_MAX_M_1602_SSOT,
    CERT_HEAD_BF16TC_MAX_REGS_1602_SSOT, CERT_HEAD_BF16TC_Q4_MAX_1602_SSOT,
    CERT_HEAD_BF16TC_Q5_MAX_1602_SSOT, CERT_HEAD_BF16TC_TILE_V_1602_SSOT,
    CERT_HEAD_BF16TC_VEC_K_1602_SSOT,
};

#[test]
fn cert_head_bf16tc_1602_ssot_constants_and_bf16_exact_codes() {
    assert_eq!(CERT_HEAD_BF16TC_GS_1602_SSOT, 64);
    assert_eq!(CERT_HEAD_BF16TC_TILE_V_1602_SSOT, 8);
    assert_eq!(CERT_HEAD_BF16TC_VEC_K_1602_SSOT, 32);
    assert_eq!(CERT_HEAD_BF16TC_Q4_MAX_1602_SSOT, 15);
    assert_eq!(CERT_HEAD_BF16TC_Q5_MAX_1602_SSOT, 31);
    assert_eq!(CERT_HEAD_BF16TC_MAX_M_1602_SSOT, 16);
    assert_eq!(CERT_HEAD_BF16TC_MAX_REGS_1602_SSOT, 64);

    // Every integer code q in 0..=31 must round-trip with 0-ULP exactness through BF16 `0x4300 | q - 128.0`.
    for q in 0u32..=31 {
        let bf16_biased: u16 = (0x4300u32 | q) as u16;
        let f_biased = f32::from_bits((bf16_biased as u32) << 16);
        let decoded = f_biased - 128.0f32;
        assert_eq!(
            decoded.to_bits(),
            (q as f32).to_bits(),
            "BF16 code exactness failed at q={q}"
        );
    }

    // 5-bit GS=64 weight delta on NemoChonk [262144, 3072] is exact +96 MiB (+1 bit/elem).
    let q4_bytes = Bf16TcCertHeadGpu::proxy_weight_vram_bytes(262_144, 3_072, 4);
    let q5_bytes = Bf16TcCertHeadGpu::proxy_weight_vram_bytes(262_144, 3_072, 5);
    assert_eq!(q5_bytes - q4_bytes, 262_144 * 3_072 / 8); // 100,663,296 B = 96 MiB exact
    assert_eq!(CertifiedHeadSpec::nemochonk().q5_extra_vram_mib(), 96);

    // Non-32-aligned V=4090 layout covers all rows cleanly.
    let q5_4090 = Bf16TcCertHeadGpu::proxy_weight_vram_bytes(4_090, 3_072, 5);
    assert!(q5_4090 > Bf16TcCertHeadGpu::proxy_weight_vram_bytes(4_090, 3_072, 4));
}

#[test]
fn cert_head_bf16tc_1602_mode_select_cross_sku() {
    let nc = CertifiedHeadSpec::nemochonk();

    // Ampere (sm_80), Ada (sm_89), Hopper (sm_90): NEVER select Nvfp4Mxf4 (no slow SW fallback!).
    for sm in [80u64, 86, 89, 90] {
        assert_eq!(
            nc.select_proxy_mode(sm, false, 1, 8192),
            CertHeadProxyMode::Bf16TcQ4Gs64
        );
        assert_eq!(
            nc.select_proxy_mode(sm, false, 4, 8192),
            CertHeadProxyMode::Bf16TcQ4Gs64
        );
        assert_eq!(
            nc.select_proxy_mode(sm, false, 8, 8192),
            CertHeadProxyMode::Bf16TcQ5Gs64
        );
        assert_eq!(
            nc.select_proxy_mode(sm, true, 1, 8192),
            CertHeadProxyMode::Bf16TcQ5Gs64
        );
        // Tight VRAM falls back cleanly from 5-bit to 4-bit BF16-TC
        assert_eq!(
            nc.select_proxy_mode(sm, true, 16, 32),
            CertHeadProxyMode::Bf16TcQ4Gs64
        );
    }

    // Blackwell (sm_120, sm_121): use 5-bit BF16-TC for min_p when VRAM allows, else NVFP4 mxf4.
    for sm in [120u64, 121] {
        assert_eq!(
            nc.select_proxy_mode(sm, false, 1, 8192),
            CertHeadProxyMode::Nvfp4Mxf4
        );
        assert_eq!(
            nc.select_proxy_mode(sm, false, 16, 8192),
            CertHeadProxyMode::Nvfp4Mxf4
        );
        assert_eq!(
            nc.select_proxy_mode(sm, true, 1, 8192),
            CertHeadProxyMode::Bf16TcQ5Gs64
        );
        assert_eq!(
            nc.select_proxy_mode(sm, true, 16, 8192),
            CertHeadProxyMode::Bf16TcQ5Gs64
        );
        // Tight VRAM falls back cleanly to NVFP4 mxf4
        assert_eq!(
            nc.select_proxy_mode(sm, true, 16, 32),
            CertHeadProxyMode::Nvfp4Mxf4
        );
    }
}

#[test]
fn cert_head_bf16tc_1602_nvrtc_header_inlines_cleanly() {
    let src = inline_common_cuda("#include \"include/common/cert_head_bf16tc_sm80.cuh\"\n");
    assert!(src.contains("cert_head_bf16tc_proxy_scan_q4"));
    assert!(src.contains("cert_head_bf16tc_proxy_scan_q5"));
    assert!(src.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
    assert!(
        !src.lines()
            .any(|l| l.trim_start().starts_with("#include \"")),
        "unresolved local #include left in cert_head_bf16tc_sm80.cuh"
    );
}
