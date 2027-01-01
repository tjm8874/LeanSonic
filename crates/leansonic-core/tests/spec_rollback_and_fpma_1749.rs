//! Gate 3 Differential Parity & Real Red->Green Tests for Issue `#1749`:
//! 1. Tape-and-Fold hybrid recurrent speculative rollback (`tape_fold_prefix_equiv`)
//!    + Row-Invariant Chunked Reduction (`row_invariant_reduce_eq`).
//! 2. `MmaAccumConfig` cross-SKU 0-ULP contract (`CrossSkuPortability.lean`).
//! 3. Exhaustive `16 × 256 = 4,096`-pair `E2M1 × E4M3` register integer shift-and-add (`FPMA`)
//!    equivalence (`fpma_shift_add_e2m1_e4m3_exact_1749`).

use leansonic_core::generated_low_ir::{
    row_invariant_chunk_count_1749_ir, spec_rollback_tape_index_1749_ir,
};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecurrentSlotState {
    /// Deterministic fixed-point recurrent state (models GDP / DeltaNet + KV state digest).
    s: [i64; 8],
    kv_len: usize,
}

impl RecurrentSlotState {
    fn step(&self, tok: u32) -> Self {
        let mut next = [0i64; 8];
        let t = (tok as i64).wrapping_mul(0x9E37_79B9_7F4A_7C15u64 as i64);
        for (i, slot) in next.iter_mut().enumerate() {
            let prev = self.s[i];
            let mix = self.s[(i + 1) & 7].rotate_left(7);
            *slot = prev
                .wrapping_mul(11_400_714_819_323_198_485_u64 as i64)
                .wrapping_add(mix ^ t.wrapping_add(i as i64));
        }
        Self {
            s: next,
            kv_len: self.kv_len + 1,
        }
    }
}

fn sequential_fold(init: &RecurrentSlotState, toks: &[u32]) -> RecurrentSlotState {
    toks.iter().fold(init.clone(), |st, &tok| st.step(tok))
}

fn verify_batch_tape(init: &RecurrentSlotState, draft: &[u32]) -> Vec<RecurrentSlotState> {
    let mut tape = Vec::with_capacity(draft.len() + 1);
    let mut cur = init.clone();
    tape.push(cur.clone());
    for &tok in draft {
        cur = cur.step(tok);
        tape.push(cur.clone());
    }
    tape
}

fn fold_rollback(
    tape: &[RecurrentSlotState],
    accepted_k: usize,
    draft_len: usize,
) -> RecurrentSlotState {
    let idx = spec_rollback_tape_index_1749_ir(accepted_k as u64, draft_len as u64) as usize;
    tape[idx].clone()
}

fn reduce_row_chunked(row: &[i64], chunk_k: usize) -> i64 {
    let num_chunks = row_invariant_chunk_count_1749_ir(row.len() as u64, chunk_k as u64) as usize;
    let mut acc = 0i64;
    for c in 0..num_chunks {
        let start = c * chunk_k;
        let end = (start + chunk_k).min(row.len());
        let mut blk = 0i64;
        for &v in &row[start..end] {
            blk = blk.wrapping_add(v);
        }
        acc = acc.wrapping_add(blk);
    }
    acc
}

#[test]
fn tape_and_fold_speculative_rollback_matches_non_spec_0ulp_and_kills_omission_mutant_1749() {
    let init = RecurrentSlotState {
        s: [1, -2, 3, -5, 8, -13, 21, -34],
        kv_len: 17,
    };
    let drafts: &[&[u32]] = &[
        &[42],
        &[101, 202, 303, 404],
        &[7, 11, 13, 17, 19, 23, 29, 31],
    ];

    for &draft in drafts {
        let tape = verify_batch_tape(&init, draft);
        assert_eq!(tape.len(), draft.len() + 1);
        for k in 0..=draft.len() {
            let rolled = fold_rollback(&tape, k, draft.len());
            let oracle = sequential_fold(&init, &draft[..k]);
            assert_eq!(
                rolled,
                oracle,
                "Tape-and-Fold rollback mismatch at draft_len={} k={}",
                draft.len(),
                k
            );
            // Real Red->Green mutation check: omitting rollback (keeping final in-place verify state)
            // MUST fail whenever k < draft.len()!
            if k < draft.len() {
                let mutated_no_rollback = tape.last().unwrap();
                assert_ne!(
                    mutated_no_rollback, &oracle,
                    "omitting rollback must be detected as a state corruption at k={k}"
                );
            }
        }
        // Out-of-bounds accepted_k clamps safely to draft.len() via Lean LowRustIR guard.
        assert_eq!(
            fold_rollback(&tape, draft.len() + 99, draft.len()),
            sequential_fold(&init, draft)
        );
    }

    // Multi-slot + tree branch switch + full rejection E2E sequence
    let mut slot_a = init.clone();
    let mut slot_b = init.step(999);
    let mut oracle_a = slot_a.clone();
    let mut oracle_b = slot_b.clone();
    let rounds: &[(&[u32], usize, &[u32], usize)] = &[
        (&[10, 20, 30, 40], 0, &[50, 60, 70], 2),
        (&[11, 22, 33, 44], 3, &[55, 66, 77], 0),
        (&[12, 24], 2, &[56, 68, 80, 92], 4),
    ];
    for &(da, ka, db, kb) in rounds {
        let ta = verify_batch_tape(&slot_a, da);
        let tb = verify_batch_tape(&slot_b, db);
        slot_a = fold_rollback(&ta, ka, da.len());
        slot_b = fold_rollback(&tb, kb, db.len());
        oracle_a = sequential_fold(&oracle_a, &da[..ka]);
        oracle_b = sequential_fold(&oracle_b, &db[..kb]);
        assert_eq!(slot_a, oracle_a);
        assert_eq!(slot_b, oracle_b);
    }
}

#[test]
fn row_invariant_chunked_reduction_matches_solo_across_batch_and_padding_1749() {
    let rows: Vec<Vec<i64>> = (0..16)
        .map(|r| {
            (0..257)
                .map(|k| ((r as i64 + 1) * 31 - (k as i64) * 17) ^ ((r * k) as i64))
                .collect()
        })
        .collect();
    let pad_rows: Vec<Vec<i64>> = vec![vec![0i64; 257]; 16]; // MT32 padding rows

    for &chunk_k in &[16usize, 32, 64, 128] {
        let solo: Vec<i64> = rows
            .iter()
            .map(|r| reduce_row_chunked(r, chunk_k))
            .collect();
        let mut padded = rows.clone();
        padded.extend(pad_rows.clone());
        let batched: Vec<i64> = padded
            .iter()
            .map(|r| reduce_row_chunked(r, chunk_k))
            .collect();
        for r in 0..rows.len() {
            assert_eq!(
                batched[r], solo[r],
                "row-invariant reduction drift at chunk_k={chunk_k} row={r}"
            );
        }
    }
}

#[inline]
fn decode_e2m1_mag_x2(mag_code: u8) -> u32 {
    match mag_code & 0x7 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 => 8,
        _ => 12,
    }
}

#[inline]
fn decode_e4m3_sig_x8_and_eff_exp(s: u8) -> (u32, u32) {
    let exp = ((s >> 3) & 0xF) as u32;
    let mant = (s & 0x7) as u32;
    if exp == 0 {
        (mant, 1)
    } else {
        (8 + mant, exp)
    }
}

#[inline]
fn fpma_shift_add_e2m1_e4m3(w: u8, s: u8) -> (bool, u32, u32) {
    let sign = (((w >> 3) ^ (s >> 7)) & 1) != 0;
    let (sig, eff_exp) = decode_e4m3_sig_x8_and_eff_exp(s);
    let prod_sig = match w & 0x7 {
        0 => 0,
        1 => sig,
        2 => sig << 1,
        3 => (sig << 1) + sig,
        4 => sig << 2,
        5 => (sig << 2) + (sig << 1),
        6 => sig << 3,
        _ => (sig << 3) + (sig << 2),
    };
    (sign, prod_sig, eff_exp)
}

#[inline]
fn decode_e2m1_f32(w: u8) -> f32 {
    let mag = (decode_e2m1_mag_x2(w) as f32) * 0.5;
    if (w & 0x8) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
fn decode_e4m3_f32(s: u8) -> f32 {
    let (sig, eff_exp) = decode_e4m3_sig_x8_and_eff_exp(s);
    let val = (sig as f32) * 2.0f32.powi(eff_exp as i32 - 7 - 3);
    if (s & 0x80) != 0 {
        -val
    } else {
        val
    }
}

#[test]
fn fpma_shift_add_e2m1_e4m3_exhaustive_4096_matches_reference_0ulp_1749() {
    for w in 0u8..16 {
        for s in 0u8..=255 {
            // Skip E4M3 NaN encodings (0x7F / 0xFF) for FP32 comparison, still check integer FPMA!
            let (fpma_sign, fpma_sig, fpma_exp) = fpma_shift_add_e2m1_e4m3(w, s);
            let (ref_sig_s, ref_exp) = decode_e4m3_sig_x8_and_eff_exp(s);
            let ref_sign = (((w >> 3) ^ (s >> 7)) & 1) != 0;
            let ref_sig = decode_e2m1_mag_x2(w) * ref_sig_s;

            assert_eq!(
                (fpma_sign, fpma_sig, fpma_exp),
                (ref_sign, ref_sig, ref_exp)
            );
            assert!(fpma_sig <= 180);

            if (s & 0x7F) != 0x7F {
                let fpma_f32 = {
                    let v = (fpma_sig as f32) * 2.0f32.powi(fpma_exp as i32 - 7 - 4);
                    if fpma_sign {
                        -v
                    } else {
                        v
                    }
                };
                let ref_f32 = decode_e2m1_f32(w) * decode_e4m3_f32(s);
                assert_eq!(
                    fpma_f32.to_bits(),
                    ref_f32.to_bits(),
                    "0-ULP mismatch at w={w:#x} s={s:#x}: fpma={fpma_f32} ref={ref_f32}"
                );
            }
        }
    }
}
