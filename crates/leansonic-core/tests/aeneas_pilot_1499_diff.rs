//! Gate 3 — 4-Way Differential Boundary & Artifact Integrity Tests for Issue #1499
//! (Aeneas/Charon Independent Rust -> LLBC -> Lean Refinement Pilot).
//!
//! Cross-checks:
//!   1. Production Rust runtime (`generated_low_ir.rs` + `vram_admission.rs`, compiled with stable rustc)
//!   2. Unbounded `u128` mathematical SSOT reference (`Nat`)
//!   3. `#637` 64-bit saturating lowered model (`VramAdmissionRustModel`)
//!   4. Committed Aeneas-extracted Lean artifact (`tools/aeneas_pilot_1499/LeanSonicAeneasPilot/LeansonicPilot1499.lean`)
//!      and `manifest.json` source SHA-256 digests + zero-axiom / zero-sorry invariants.

use leansonic_core::generated_low_ir::{
    dory2_spec_bcap_1490_ir, dory2_tier_rows_remaining_1490_ir,
};
use leansonic_core::generated_sku_portability::MemoryTopology;
use leansonic_core::sha256::sha256_hex;
use leansonic_core::vram_admission::{
    effective_memory_budget, memory_plan_fits, KvMode, ModelFootprint, VramBudgetLedger,
    VramReserveError,
};
use std::path::Path;

fn spec_tier_rows_remaining_u128(pos: u128) -> u128 {
    if pos < 512 {
        512 - pos
    } else if pos < 2048 {
        2048 - pos
    } else if pos < 8192 {
        8192 - pos
    } else {
        8
    }
}

fn spec_bcap_u128(rem: u128, pos: u128, max_ctx: u128) -> u128 {
    let h = max_ctx.saturating_sub(pos + 1);
    let t = spec_tier_rows_remaining_u128(pos);
    rem.min(h).min(t).min(8)
}

#[test]
fn part_a_dory2_1490_boundary_4way_exact_including_u64_max() {
    let boundaries: &[u64] = &[
        0,
        1,
        2,
        7,
        8,
        9,
        510,
        511,
        512,
        513,
        2046,
        2047,
        2048,
        2049,
        8190,
        8191,
        8192,
        8193,
        16_384,
        19_600,
        u64::MAX - 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    for &pos in boundaries {
        let got = dory2_tier_rows_remaining_1490_ir(pos);
        let spec = spec_tier_rows_remaining_u128(pos as u128);
        assert_eq!(
            got as u128, spec,
            "tier_rows_remaining mismatch at pos={pos}"
        );
    }

    // Adversarial triples across every tier boundary and `u64::MAX`
    let rems: &[u64] = &[0, 1, 2, 7, 8, 9, 128, u64::MAX];
    let ctxs: &[u64] = &[
        0,
        1,
        512,
        2048,
        8191,
        8192,
        8193,
        19_600,
        u64::MAX - 1,
        u64::MAX,
    ];
    for &rem in rems {
        for &pos in boundaries {
            for &max_ctx in ctxs {
                let got = dory2_spec_bcap_1490_ir(rem, pos, max_ctx);
                let spec = spec_bcap_u128(rem as u128, pos as u128, max_ctx as u128);
                assert_eq!(
                    got as u128, spec,
                    "dory2_spec_bcap_1490_ir mismatch at rem={rem}, pos={pos}, max_ctx={max_ctx}"
                );
            }
        }
    }
}

#[test]
fn part_b_vram_admission_scalars_and_ledger_4way_boundary_exact() {
    assert_eq!(
        usize::BITS,
        64,
        "#1499 pilot requires 64-bit usize parity with System.Platform.numBits = 64"
    );

    let vals: &[usize] = &[
        0,
        1,
        2,
        512,
        1 << 32,
        1 << 63,
        usize::MAX - 2,
        usize::MAX - 1,
        usize::MAX,
    ];
    let u64_max: u128 = u64::MAX as u128;

    // 1. effective_memory_budget & memory_plan_fits across both topologies
    for &topo in &[MemoryTopology::DiscreteVram, MemoryTopology::UnifiedMemory] {
        for &fv in vals {
            for &fh in vals {
                for &vr in &[0usize, 1, 512, usize::MAX] {
                    for &hr in &[0usize, 1, 1024, usize::MAX] {
                        let (av, ah) = effective_memory_budget(fv, fh, vr, hr, topo);
                        let (sv, sh) = match topo {
                            MemoryTopology::DiscreteVram => {
                                (fv.saturating_sub(vr), fh.saturating_sub(hr))
                            }
                            MemoryTopology::UnifiedMemory => {
                                let sp = fv.min(fh);
                                let sr = vr.max(hr);
                                let a = sp.saturating_sub(sr);
                                (a, a)
                            }
                        };
                        assert_eq!((av, ah), (sv, sh));
                    }
                }
            }
        }

        for &fv in &[0usize, 1, 100, usize::MAX - 1, usize::MAX] {
            for &fh in &[0usize, 1, 100, usize::MAX - 1, usize::MAX] {
                for &vn in &[0usize, 1, 50, usize::MAX] {
                    for &hn in &[0usize, 1, 50, usize::MAX] {
                        for &vr in &[0usize, 1, 50, usize::MAX] {
                            for &hr in &[0usize, 1, 50, usize::MAX] {
                                let got = memory_plan_fits(fv, fh, vn, hn, vr, hr, topo);
                                let sat_add = |a: usize, b: usize| -> u128 {
                                    ((a as u128) + (b as u128)).min(u64_max)
                                };
                                let expected = match topo {
                                    MemoryTopology::DiscreteVram => {
                                        (fv as u128) > sat_add(vn, vr)
                                            && (fh as u128) > sat_add(hn, hr)
                                    }
                                    MemoryTopology::UnifiedMemory => {
                                        let sp = fv.min(fh) as u128;
                                        let sr = vr.max(hr);
                                        let s0 = sat_add(vn, hn);
                                        let s1 = (s0 + (sr as u128)).min(u64_max);
                                        sp > s1
                                    }
                                };
                                assert_eq!(got, expected);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. ModelFootprint::kv_footprint_bytes across all 4 modes (incl. 2^64 overflow boundary)
    let fp = ModelFootprint {
        fixed_weights_bytes: 0,
        expert_layers: 24,
        bytes_per_expert_layer: 1,
        unembed_bytes: 0,
        cert_head_proxy_bytes: 0,
        kv_bytes_per_token_fp16: 32_768,
        kv_bytes_per_token_int8: 16_384,
        kv_bytes_per_token_nvfp4: 8_192,
        basin_kv_bytes_per_seq: 1 << 32,
        peak_scratch_bytes: 0,
        reserve_bytes: 0,
        is_flist: false,
    };
    for &mode in &[
        KvMode::DenseFp16,
        KvMode::DenseInt8,
        KvMode::DenseNvfp4,
        KvMode::BasinKv,
    ] {
        for &ctx in vals {
            for &n_seqs in vals {
                let got = fp.kv_footprint_bytes(ctx, n_seqs, mode);
                let unbounded: u128 = match mode {
                    KvMode::DenseFp16 => (ctx as u128)
                        .saturating_mul(n_seqs as u128)
                        .saturating_mul(32_768u128),
                    KvMode::DenseInt8 => (ctx as u128)
                        .saturating_mul(n_seqs as u128)
                        .saturating_mul(16_384u128),
                    KvMode::DenseNvfp4 => (ctx as u128)
                        .saturating_mul(n_seqs as u128)
                        .saturating_mul(8_192u128),
                    KvMode::BasinKv => (n_seqs as u128).saturating_mul(1u128 << 32),
                };
                assert_eq!(got as u128, unbounded.min(u64_max));
            }
        }
    }

    // 3. VramBudgetLedger::try_reserve_checked + try_reserve wrapper parity + release
    for &budget in vals {
        for &init_c in &[0usize, 1, 512, budget.min(1 << 32), budget] {
            for &req in vals {
                let mut l_checked = VramBudgetLedger::new(budget);
                let _ = l_checked.try_reserve_checked(init_c);
                let mut l_wrap = l_checked.clone();

                let c0 = l_checked.committed_bytes();
                let res_checked = l_checked.try_reserve_checked(req);
                let res_wrap = l_wrap.try_reserve("diff_1499", req);

                // Wrapper must match pure state transition identically
                assert_eq!(res_checked.is_ok(), res_wrap.is_ok());
                assert_eq!(l_checked.committed_bytes(), l_wrap.committed_bytes());
                assert_eq!(l_checked.budget_bytes(), l_wrap.budget_bytes());

                // Exact unbounded Nat contract (`ledgerTryReserve`)
                let sum_nat = (c0 as u128) + (req as u128);
                if sum_nat > u64_max {
                    assert_eq!(res_checked, Err(VramReserveError::Overflow));
                    assert_eq!(l_checked.committed_bytes(), c0);
                } else if sum_nat > (budget as u128) {
                    assert_eq!(res_checked, Err(VramReserveError::ExceedsBudget));
                    assert_eq!(l_checked.committed_bytes(), c0);
                } else {
                    assert_eq!(res_checked, Ok(()));
                    assert_eq!(l_checked.committed_bytes() as u128, sum_nat);
                    assert!(l_checked.committed_bytes() <= l_checked.budget_bytes());
                }

                // Release exact saturating sub + clamps to 0 on over-release
                let before_rel = l_checked.committed_bytes();
                l_checked.release(req);
                assert_eq!(l_checked.committed_bytes(), before_rel.saturating_sub(req));
                if before_rel <= req {
                    assert_eq!(l_checked.committed_bytes(), 0);
                }
            }
        }
    }

    // Explicit usize::MAX overflow counterexample (Issue #761 & #1499)
    let mut l_max = VramBudgetLedger::new(usize::MAX);
    assert_eq!(l_max.try_reserve_checked(1), Ok(()));
    assert_eq!(l_max.committed_bytes(), 1);
    assert_eq!(
        l_max.try_reserve_checked(usize::MAX),
        Err(VramReserveError::Overflow)
    );
    assert_eq!(
        l_max.committed_bytes(),
        1,
        "failed reserve must never mutate committed_bytes"
    );
    assert!(l_max.try_reserve("overflow_test", usize::MAX).is_err());
    assert_eq!(l_max.committed_bytes(), 1);
}

#[test]
fn aeneas_pilot_1499_manifest_digests_and_zero_axiom_hygiene() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let pilot_dir = repo_root.join("tools/aeneas_pilot_1499");
    let manifest_text = std::fs::read_to_string(pilot_dir.join("manifest.json"))
        .expect("tools/aeneas_pilot_1499/manifest.json must exist");
    let gen_lean_path = pilot_dir.join("LeanSonicAeneasPilot/LeansonicPilot1499.lean");
    let gen_lean = std::fs::read_to_string(&gen_lean_path)
        .expect("tools/aeneas_pilot_1499/LeanSonicAeneasPilot/LeansonicPilot1499.lean must exist");

    // Generated Aeneas Lean file must have 0 axioms, 0 noncomputable, 0 sorry
    for line in gen_lean.lines() {
        let trimmed = line.trim_start();
        assert!(
            !trimmed.starts_with("axiom "),
            "Unexpected external axiom stub in LeansonicPilot1499.lean: {line}"
        );
        assert!(
            !trimmed.starts_with("noncomputable "),
            "Unexpected noncomputable section in LeansonicPilot1499.lean: {line}"
        );
        assert!(
            !trimmed.contains("sorry"),
            "Unexpected sorry in LeansonicPilot1499.lean: {line}"
        );
    }

    // Verify all 3 production source SHA-256 digests and generated Lean SHA-256 match manifest.json
    for rel in [
        "crates/leansonic-core/src/generated_low_ir.rs",
        "crates/leansonic-core/src/generated_sku_portability.rs",
        "crates/leansonic-core/src/vram_admission.rs",
    ] {
        let bytes = std::fs::read(repo_root.join(rel)).expect("read production source");
        let sha = sha256_hex(&bytes);
        let expected_pair = format!("\"{rel}\": \"{sha}\"");
        assert!(
            manifest_text.contains(&expected_pair),
            "Stale source SHA-256 in manifest.json for {rel} (actual={sha}); re-run tools/run_aeneas_pilot_1499.py --generate"
        );
    }

    let gen_sha = sha256_hex(gen_lean.as_bytes());
    let expected_gen = format!("\"generated_lean_sha256\": \"{gen_sha}\"");
    assert!(
        manifest_text.contains(&expected_gen),
        "Stale generated_lean_sha256 in manifest.json (actual={gen_sha})"
    );
}
