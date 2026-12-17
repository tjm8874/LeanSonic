//! Check the emitted selector at the solo verifier's match, burst and distance boundaries.
use leansonic_core::generated_low_ir::dflash2_decline_suffix_ir;

#[test]
fn neural_draft_only_replaces_short_nearby_unconfirmed_copies() {
    for ready in [false, true] {
        for matched in (0..=64).chain([u64::MAX]) {
            for burst in 0..=15 {
                for streak in (0..=8).chain([u64::MAX]) {
                    for distance in [0, 1, 255, 256, 257, u64::MAX] {
                        let decline =
                            dflash2_decline_suffix_ir(ready, matched, burst, streak, distance);
                        assert_eq!(
                            decline,
                            ready && matched < 32 && burst >= 4 && streak == 0 && distance <= 256,
                            "ready={ready}, matched={matched}, burst={burst}, streak={streak}, distance={distance}"
                        );
                    }
                }
            }
        }
    }
}
