//! Extracted unit tests for `sticky_slot.rs` (`Wave 7C` file-bloat refactoring).

#[cfg(test)]
mod tests {
    use super::super::*;

    #[test]
    fn alternating_two_sessions_never_thrash_on_two_slots() {
        let mut tbl = StickySlotTable::new(2);
        // Turn 1 Session A
        let a1 = tbl.acquire(&[1, 2, 3, 4]).unwrap();
        assert_eq!(a1.reuse_len, 0);
        tbl.release_cached(a1.slot_id, vec![1, 2, 3, 4, 10, 11]);

        // Turn 1 Session B -> takes second free slot (does NOT evict A!)
        let b1 = tbl.acquire(&[9, 8, 7]).unwrap();
        assert_eq!(b1.reuse_len, 0);
        assert_ne!(a1.slot_id, b1.slot_id);
        tbl.release_cached(b1.slot_id, vec![9, 8, 7, 20, 21]);

        // Turn 2 Session A -> 100% in-place hit on A's slot!
        let a2 = tbl.acquire(&[1, 2, 3, 4, 10, 11, 5, 6]).unwrap();
        assert_eq!(a2.slot_id, a1.slot_id);
        assert_eq!(a2.reuse_len, 6);
        tbl.release_cached(a2.slot_id, vec![1, 2, 3, 4, 10, 11, 5, 6, 12]);

        // Turn 2 Session B -> 100% in-place hit on B's slot!
        let b2 = tbl.acquire(&[9, 8, 7, 20, 21, 99]).unwrap();
        assert_eq!(b2.slot_id, b1.slot_id);
        assert_eq!(b2.reuse_len, 5);
        tbl.release_cached(b2.slot_id, vec![9, 8, 7, 20, 21, 99, 22]);

        assert_eq!(tbl.cache_hits, 2);
        assert_eq!(tbl.reused_tokens, 11);
    }

    #[test]
    fn lru_evicts_oldest_idle_slot_and_enforces_strict_prefix_bound() {
        let mut tbl = StickySlotTable::new(2);
        let s0 = tbl.acquire(&[1, 2, 3]).unwrap();
        tbl.release_cached(s0.slot_id, vec![1, 2, 3]);
        let s1 = tbl.acquire(&[4, 5, 6]).unwrap();
        tbl.release_cached(s1.slot_id, vec![4, 5, 6]);

        // Identical prompt (not strict prefix: `cached.len() == prompt.len()`) must NOT reuse
        // because at least 1 token must be evaluated to produce fresh logits (`L_reuse < prompt.len()`).
        let exact_same = tbl.acquire(&[1, 2, 3]).unwrap();
        assert_eq!(exact_same.reuse_len, 0);
        // Evicted LRU slot s0 (`last_used = 1 < 2`)
        assert_eq!(exact_same.slot_id, s0.slot_id);
    }

    #[test]
    fn cancelled_long_prefill_preserves_completed_chunks_for_retry() {
        let mut tbl = StickySlotTable::new(2);
        let prompt: Vec<u32> = (1..=5000).collect();
        let acq1 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq1.reuse_len, 0);
        let committed = tbl.release_cancelled_prefix_checkpoint(acq1.slot_id, &prompt, 2, 2048);
        assert_eq!(committed, 4096);

        let acq2 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq2.slot_id, acq1.slot_id);
        assert_eq!(acq2.reuse_len, 4096);

        let committed0 = tbl.release_cancelled_prefix_checkpoint(acq2.slot_id, &prompt, 0, 2048);
        assert_eq!(committed0, 0);
        let acq3 = tbl.acquire(&prompt).unwrap();
        assert_eq!(acq3.reuse_len, 0);
    }

    #[test]
    fn prompt_park_compaction_warmup_16k_restore_0ulp() {
        // Simulate single-slot 16 GB GPU (`StickySlotTable::new(1)`) + 2 GiB Host-RAM Park Pool:
        //   1. Session A (16K tokens) finishes turn 1 on slot 0.
        //   2. Compaction warm-up B (`max_tokens=1`, 512 tokens) arrives and evicts slot 0.
        //      - Session A (`16384` tokens, ~512 MiB KV+recurrent) is parked to Host RAM (cost model: H2D ~21 ms << Prefill ~3,200 ms).
        //      - Warm-up B (`512` tokens) is bypassed by cost model (`< 2048` tokens -> never parked).
        //   3. Session A (turn 2, `16384 + 64` tokens) arrives -> restores exact `0-ULP` KV+recurrent
        //      bytes from Host RAM and prefills only the 64-token tail!
        let mut pool = PromptParkPool::new(2 * (1024 * 1024 * 1024));
        let prompt_a: Vec<u32> = (1..=16_384).collect();
        let prompt_b_warmup: Vec<u32> = (90_000..90_512).collect();
        let mut prompt_a_turn2 = prompt_a.clone();
        prompt_a_turn2.extend(50_000..50_064);

        // Cost model check: 16K parks (`true`), 512-token warmup bypasses (`false`)
        assert!(should_park_or_restore(
            prompt_a.len(),
            512 * 1024 * 1024,
            24.0,
            5000.0
        ));
        assert!(!should_park_or_restore(
            prompt_b_warmup.len(),
            16 * 1024 * 1024,
            24.0,
            5000.0
        ));

        // Park Inkling-2-Mini & Qwen3.8 indivisible KV + recurrent snapshots
        for (model_sha, quant) in [
            ("inkling2-flist-v2-4.0", "flist_v2_4bpw"),
            ("qwen38-flist-3.5", "flist_v1_3.5bpw"),
        ] {
            let kv_ref: Vec<u8> = (0..65_536).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
            let rec_ref: Vec<u8> = (0..16_384).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
            let snap = ParkedPromptSnapshot {
                kv_bytes: kv_ref.clone(),
                recurrent_bytes: rec_ref.clone(),
            };
            let key = PromptParkKey::from_tokens(model_sha, quant, &prompt_a);
            assert!(pool.park(key, prompt_a.clone(), snap));

            // Turn 2 restores exact 0-ULP bytes + metadata
            let restored = pool
                .restore_longest_prefix(model_sha, quant, &prompt_a_turn2)
                .expect("16K session must restore after warmup interruption");
            assert_eq!(restored.key.token_len, prompt_a.len());
            assert_eq!(restored.key.prefix_token_hash, prefix_token_hash(&prompt_a));
            assert_eq!(restored.snapshot.kv_bytes, kv_ref);
            assert_eq!(restored.snapshot.recurrent_bytes, rec_ref);
        }
        assert!(pool.used_bytes() <= pool.budget_bytes());
    }

    #[test]
    fn prompt_park_lru_eviction_a_b_c_a_zero_leaks() {
        // Budget fits exactly 2 snapshots (2 × 4096 = 8192 B):
        // Park A -> Park B -> Park C (evicts LRU A) -> A misses, B & C hit, used_bytes exact!
        let mut pool = PromptParkPool::new(8192);
        let mk = |tag: u32| -> (Vec<u32>, ParkedPromptSnapshot) {
            let toks: Vec<u32> = (0..2048).map(|i| tag * 10_000 + i).collect();
            let snap = ParkedPromptSnapshot {
                kv_bytes: vec![tag as u8; 3072],
                recurrent_bytes: vec![(tag + 1) as u8; 1024],
            };
            (toks, snap)
        };
        let (ta, sa) = mk(1);
        let (tb, sb) = mk(2);
        let (tc, sc) = mk(3);

        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &ta), ta.clone(), sa));
        assert_eq!(pool.used_bytes(), 4096);
        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &tb), tb.clone(), sb));
        assert_eq!(pool.used_bytes(), 8192);
        // Touch B so A remains LRU
        let mut tb_ext = tb.clone();
        tb_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &tb_ext).is_some());

        // Park C -> must evict LRU A, preserving `used_bytes <= 8192` with 0 leaks
        assert!(pool.park(PromptParkKey::from_tokens("m", "q", &tc), tc.clone(), sc));
        assert_eq!(pool.used_bytes(), 8192);
        assert_eq!(pool.evictions, 1);

        let mut ta_ext = ta.clone();
        ta_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &ta_ext).is_none());
        let mut tc_ext = tc.clone();
        tc_ext.push(999);
        assert!(pool.restore_longest_prefix("m", "q", &tc_ext).is_some());

        pool.clear();
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn basalt_1183_short_request_evicts_short_slot_preserving_150k_session() {
        // Reproduce basalt#1183: 2-slot server (`--parallel 2`):
        // - Slot 0 holds a 150,000-token coding session (`last_used = 10`).
        // - Slot 1 holds a 500-token short utility prompt (`last_used = 11`, MORE RECENT!).
        // - A 341-token short request arrives: pure LRU would evict Slot 0 (150K!).
        //   Cost-aware eviction MUST evict Slot 1 (500 tokens) and keep Slot 0 (150K) intact!
        let mut tbl = StickySlotTable::new(2);
        tbl.advance_tick(9);

        let long_150k: Vec<u32> = (1..=150_000).collect();
        let s0 = tbl.acquire(&long_150k).unwrap();
        assert_eq!(s0.slot_id, 0);
        tbl.release_cached(s0.slot_id, long_150k.clone()); // last_used = 10

        let short_500: Vec<u32> = (500_000..500_500).collect();
        let s1 = tbl.acquire(&short_500).unwrap();
        assert_eq!(s1.slot_id, 1);
        tbl.release_cached(s1.slot_id, short_500); // last_used = 11

        // 341-token interrupting request (e.g. title summary / tool query)
        let short_341: Vec<u32> = (900_000..900_341).collect();
        let (acq_short, evicted) = tbl.acquire_with_eviction_info(&short_341).unwrap();
        assert_eq!(
            acq_short.slot_id, s1.slot_id,
            "must evict short Slot 1 (500 toks), NOT 150K Slot 0!"
        );
        assert_eq!(acq_short.reuse_len, 0);
        let ev = evicted.expect("Slot 1 was IdleCached");
        assert_eq!(ev.tokens.len(), 500);
        assert!(
            !ev.should_park,
            "500-token short slot must bypass Host-RAM Park"
        );
        tbl.release_cached(acq_short.slot_id, short_341);

        // Next turn of the 150K coding session: 100% in-place VRAM hit (zero re-prefill!)
        let mut long_turn2 = long_150k;
        long_turn2.extend(700_000..700_032);
        let acq_long = tbl.acquire(&long_turn2).unwrap();
        assert_eq!(acq_long.slot_id, s0.slot_id);
        assert_eq!(acq_long.reuse_len, 150_000);
        assert_eq!(tbl.cache_hits, 1);
        assert_eq!(tbl.reused_tokens, 150_000);
    }

    #[test]
    fn starvation_free_abandoned_long_slot_reclaimed_after_max_idle_age() {
        let policy = EvictionPolicy {
            long_threshold_tokens: 4_096,
            max_idle_age: 16,
            min_park_tokens: 2_048,
        };
        let mut tbl = StickySlotTable::with_policy(2, policy);

        // Slot 0: 20K long session (will become abandoned)
        let s0 = tbl.acquire(&[1, 2]).unwrap();
        tbl.release_cached(s0.slot_id, (1..=20_000).collect()); // last_used = 1

        // Advance logical clock past `max_idle_age = 16`
        tbl.advance_tick(20);

        // Slot 1: fresh 500-token short session (`age = 0`) -> score = 500
        // Slot 0: expired 20K session (`age = 21 >= 16`, tier drops 1 -> 0)
        // Advance enough so Slot 0's decayed score `20_000 / (age + 1)` < 500 -> `age >= 40`
        tbl.advance_tick(30);
        let s1 = tbl.acquire(&[9, 10]).unwrap();
        tbl.release_cached(s1.slot_id, (100_000..100_500).collect()); // last_used = 52, age = 0, score = 500
                                                                      // Slot 0 now has age = 51 >= max_idle_age (tier = 0) and score = 20_000 / 52 = 384 < 500!

        let (acq, ev) = tbl.acquire_with_eviction_info(&[777, 778]).unwrap();
        assert_eq!(
            acq.slot_id, s0.slot_id,
            "abandoned long slot must be reclaimed once expired and decayed (starvation-free)"
        );
        assert!(ev.is_some());
    }

    #[test]
    fn forced_long_slot_eviction_auto_parks_to_host_ram_and_restores_0ulp() {
        // Both slots hold protected long sessions (Slot 0 = 16K, Slot 1 = 32K).
        // A third session arrives -> cost-aware policy picks the cheaper 16K Slot 0
        // AND automatically parks Slot 0's KV+recurrent snapshot into Host-RAM PromptParkPool!
        let mut tbl = StickySlotTable::new(2);
        let mut pool = PromptParkPool::new(16 * 1024 * 1024);

        let sess_a: Vec<u32> = (1..=16_384).collect();
        let sess_b: Vec<u32> = (100_000..132_768).collect();
        let sess_c: Vec<u32> = (500_000..500_256).collect();

        let a = tbl.acquire(&sess_a).unwrap();
        tbl.release_cached(a.slot_id, sess_a.clone());
        let b = tbl.acquire(&sess_b).unwrap();
        tbl.release_cached(b.slot_id, sess_b.clone());

        let ref_kv: Vec<u8> = (0..4096).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let ref_rec: Vec<u8> = (0..1024).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();

        let acq_c = tbl
            .acquire_with_auto_park(
                &sess_c,
                &mut pool,
                "ink2-flist-v2",
                "3.5bpw",
                |evicted_slot, evicted_toks| {
                    assert_eq!(evicted_slot, a.slot_id);
                    assert_eq!(evicted_toks.len(), 16_384);
                    Some(ParkedPromptSnapshot {
                        kv_bytes: ref_kv.clone(),
                        recurrent_bytes: ref_rec.clone(),
                    })
                },
            )
            .unwrap();
        assert_eq!(
            acq_c.slot_id, a.slot_id,
            "cheaper 16K Slot 0 must be evicted before heavier 32K Slot 1"
        );
        assert_eq!(tbl.auto_parked_evictions, 1);
        assert_eq!(pool.parks, 1);

        // Session A returns on next turn -> restores exact 0-ULP KV+recurrent bytes from Host RAM!
        let mut sess_a_turn2 = sess_a;
        sess_a_turn2.extend(900_000..900_016);
        let restored = pool
            .restore_longest_prefix("ink2-flist-v2", "3.5bpw", &sess_a_turn2)
            .expect("auto-parked 16K Session A must restore from Host RAM");
        assert_eq!(restored.key.token_len, 16_384);
        assert_eq!(restored.snapshot.kv_bytes, ref_kv);
        assert_eq!(restored.snapshot.recurrent_bytes, ref_rec);
    }

    #[test]
    fn single_flight_cold_follower_threshold_and_active_prefix_sharing_829() {
        // 1. Threshold predicate matches Lean 4 `shouldCoalesceColdFollower829`:
        assert!(!should_coalesce_cold_follower(
            256,
            0,
            255,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(!should_coalesce_cold_follower(
            4096,
            512,
            2048,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(!should_coalesce_cold_follower(
            4096,
            0,
            511,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(!should_coalesce_cold_follower(
            4096,
            0,
            4096,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(should_coalesce_cold_follower(
            4096,
            0,
            512,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));
        assert!(should_coalesce_cold_follower(
            32_128,
            0,
            32_000,
            COLD_PREFIX_SHARE_MIN_TOKENS
        ));

        // 2. Active-slot immutable prefix registration + checkpoint discovery + destination slot:
        let mut tbl = StickySlotTable::new(4);
        let mut store = GdnPromptEndStore::new(8);
        let shared: Vec<u32> = (1..=1024).collect();
        let mut p0 = shared.clone();
        p0.extend(2000..2032);
        let mut p1 = shared.clone();
        p1.extend(3000..3032);

        // Slot 0 becomes Active and publishes its immutable prefix [0..1024).
        let acq0 = tbl.acquire(&p0).unwrap();
        assert_eq!(acq0.slot_id, 0);
        assert_eq!(tbl.active_immutable_prefix_len(0), 0);
        tbl.register_active_immutable_prefix(0, shared.clone());
        assert_eq!(tbl.active_immutable_prefix_len(0), 1024);
        store.save_for_slot(
            0,
            2,
            prefix_token_hash(&shared),
            shared.len(),
            GdnRestQuantMode::ExactFp32,
            vec![1, 2, 3],
            vec![0.5],
            1,
            1,
            vec![],
        );

        // While Slot 0 is STILL Active, Follower p1 discovers (src=0, pos=1024) and acquires dst != 0.
        let found = tbl.find_active_checkpoint_source(&p1, &store);
        assert_eq!(found, Some((0, 1024)));
        let (dst, evicted) = tbl.acquire_destination_slot_for_clone(1024).unwrap();
        assert_ne!(dst, 0);
        assert!(evicted.is_none());

        // Releasing Slot 0 clears its Active immutable prefix entry.
        tbl.release_cached(0, p0);
        assert_eq!(tbl.active_immutable_prefix_len(0), 0);
        assert_eq!(tbl.find_active_checkpoint_source(&p1, &store), None);
    }

    #[test]
    fn red_green_1058_single_flight_aligned_pos_matches_oracle_all_25600_cases() {
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, select_single_flight_shared_pos_pair_1058_ir,
        };

        // Concrete C=8 identical 32,768 case from #1058: H=32,767 fails #1032, K=32,704 passes!
        assert!(!can_reuse_qwen4_prefix_zero_ulp_1032_ir(
            32_768, 32_767, 4096, true, false
        ));
        assert_eq!(
            select_single_flight_shared_pos_pair_1058_ir(32_768, 32_768, 32_768, 4096, true),
            32_704
        );
        assert_eq!(
            select_single_flight_shared_pos_group_1058(32_768, &[32_768; 7], 32_767, 4096, true),
            32_704
        );
        // Non-FP32 mode returns 0 so followers never stall on an unusable INT8 checkpoint.
        assert_eq!(
            select_single_flight_shared_pos_pair_1058_ir(32_768, 32_768, 32_768, 4096, false),
            0
        );
        assert_eq!(
            select_single_flight_shared_pos_group_1058(32_768, &[32_768; 7], 32_767, 4096, false),
            0
        );

        // Exact #1058 25,600-case exhaustive matrix vs ascending brute-force oracle:
        // L = 32,768..=32,831 (64), suffix_l in 10 values, suffix_f in 10 values, max_b in 4 values.
        let suffixes = [0usize, 1, 16, 31, 32, 33, 63, 64, 95, 128];
        let max_bs = [4096usize, 8192, 16384, 32768];
        let mut raw_h_pass = 0usize;
        let mut max_mult64_pass = 0usize;
        let mut ir_pass = 0usize;
        for l in 32_768usize..=32_831 {
            for &sl in &suffixes {
                let leader_len = l + sl;
                for &sf in &suffixes {
                    let follower_len = l + sf;
                    let h = l.min(leader_len - 1).min(follower_len - 1);
                    let k64 = (h / 64) * 64;
                    for &mb in &max_bs {
                        let mbu = mb as u64;
                        let both = |k: usize| -> bool {
                            k >= COLD_PREFIX_SHARE_MIN_TOKENS
                                && can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    leader_len as u64,
                                    k as u64,
                                    mbu,
                                    true,
                                    false,
                                )
                                && can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                    follower_len as u64,
                                    k as u64,
                                    mbu,
                                    true,
                                    false,
                                )
                        };
                        if both(h) {
                            raw_h_pass += 1;
                        }
                        if both(k64) {
                            max_mult64_pass += 1;
                        }
                        let got_ir = select_single_flight_shared_pos_pair_1058_ir(
                            leader_len as u64,
                            follower_len as u64,
                            l as u64,
                            mbu,
                            true,
                        ) as usize;
                        // Exhaustive brute-force descending reference over all 64-multiples >= 512:
                        let mut oracle = 0usize;
                        let mut cand = k64;
                        while cand >= COLD_PREFIX_SHARE_MIN_TOKENS {
                            if both(cand) {
                                oracle = cand;
                                break;
                            }
                            cand -= 64;
                        }
                        assert_eq!(
                            got_ir, oracle,
                            "mismatch L={l} leader={leader_len} follower={follower_len} max_b={mb}"
                        );
                        if got_ir > 0 {
                            ir_pass += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(raw_h_pass, 256);
        assert_eq!(max_mult64_pass, 25_288);
        assert_eq!(ir_pass, 25_522);

        // Multi-follower shrinking re-checks every existing follower against the smaller K.
        // Leader=32,800 (rem=32), F1=32,805 (rem=37), F2=32,769 (rem=1 < 32 under max_b=4096!):
        // Under #1207 (`suffix >= 3`), K=32,768 leaves F2 with suffix=1 (invalid), so BOTH upper_h
        // bounds shrink cleanly to K=28,672!
        assert_eq!(
            select_single_flight_shared_pos_group_1058(
                32_800,
                &[32_805, 32_769],
                32_768,
                4096,
                true
            ),
            28_672
        );
        assert_eq!(
            select_single_flight_shared_pos_group_1058(
                32_800,
                &[32_805, 32_769],
                32_760,
                4096,
                true
            ),
            28_672
        );
    }

    #[test]
    fn red_green_1046_idle_ckpt_cost_select_192_matrix_and_isolation() {
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_prefer_longer_idle_ckpt_1046_ir,
        };

        // Exact #1046 192-condition matrix:
        // s in [512, 2048, 4096, 8192, 16384, 20480] (6)
        // d in [4096, 8192, 16384, 20480] (4)
        // mismatch_at_d_minus_1 in [false, true] (2)
        // mode in [ExactFp32, RestingInt8] (2)
        // slot_order in [(0,1), (1,0)] (2) => 6 * 4 * 2 * 2 * 2 = 192 cases!
        let s_vals = [512usize, 2048, 4096, 8192, 16_384, 20_480];
        let d_vals = [4096usize, 8192, 16_384, 20_480];
        let q: Vec<u32> = (0..20_571usize)
            .map(|i| 1000 + (i as u32 % 30_000))
            .collect();
        let delta = 4096usize;
        let max_b = 18_432u64;

        let mut switched_to_b = 0usize;
        let mut kept_a = 0usize;

        for &s in &s_vals {
            for &d in &d_vals {
                for &corrupt_last in &[false, true] {
                    for &mode in &[
                        GdnRestQuantMode::ExactFp32,
                        GdnRestQuantMode::RestingInt8ValueAxis,
                    ] {
                        for &(slot_a, slot_b) in &[(0usize, 1usize), (1usize, 0usize)] {
                            let mut tbl = StickySlotTable::new(2);
                            let mut store = GdnPromptEndStore::new(8);
                            let tok_a = q[..s].to_vec();
                            let mut tok_b = q[..d].to_vec();
                            if corrupt_last {
                                tok_b[d - 1] += 1;
                            }
                            for i in 0..128usize {
                                tok_b.push(1000 + ((999 + i) as u32 % 30_000));
                            }
                            // Place A and B in exact order into IdleCached.
                            let _ = tbl.acquire(&tok_a);
                            let _ = tbl.acquire(&tok_b);
                            tbl.release_cached(slot_a, tok_a.clone());
                            tbl.release_cached(slot_b, tok_b.clone());
                            store.save_for_slot(
                                slot_b,
                                d / 512,
                                prefix_token_hash(&tok_b[..d]),
                                d,
                                mode,
                                vec![7u8; 16],
                                vec![1.0f32; 4],
                                1,
                                4,
                                Vec::new(),
                            );

                            let live_s = tbl.peek_exact_idle_strict_reuse_len_filtered(
                                &q,
                                |_, eff_len, rlen| {
                                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                        eff_len as u64,
                                        rlen as u64,
                                        max_b,
                                        true,
                                        false,
                                    )
                                },
                            );
                            assert_eq!(live_s, s);
                            let cand = tbl.peek_best_idle_checkpoint_candidate_filtered(
                                &q,
                                &store,
                                |_, pos, m| {
                                    m == GdnRestQuantMode::ExactFp32
                                        && can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                            q.len() as u64,
                                            pos as u64,
                                            max_b,
                                            true,
                                            false,
                                        )
                                },
                            );
                            let choose_b = cand.is_some_and(|(sid, pos, lcp)| {
                                sid == slot_b
                                    && should_prefer_longer_idle_ckpt_1046_ir(
                                        q.len() as u64,
                                        live_s as u64,
                                        pos as u64,
                                        tok_b.len() as u64,
                                        lcp as u64,
                                        delta as u64,
                                        true,
                                        true,
                                    )
                            });
                            if choose_b {
                                assert!(!corrupt_last, "1-ID mismatch MUST NEVER switch to B");
                                assert_eq!(
                                    mode,
                                    GdnRestQuantMode::ExactFp32,
                                    "INT8 checkpoint MUST NEVER switch to B"
                                );
                                assert!(d >= s + delta);
                                // Acquiring B MUST leave unselected Slot A untouched in IdleCached!
                                let ckpt = tbl
                                    .acquire_specific_idle_checkpoint_slot(
                                        slot_b, &q, d, &mut store,
                                    )
                                    .expect("acquire slot B");
                                assert_eq!(ckpt.prompt_end_pos, d);
                                assert_eq!(
                                    tbl.peek_exact_idle_strict_reuse_len_filtered(&q, |_, _, _| {
                                        true
                                    }),
                                    s,
                                    "unselected Slot A must remain intact in IdleCached"
                                );
                                switched_to_b += 1;
                            } else {
                                kept_a += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            switched_to_b, 24,
            "#1046: expected exactly 24 switches to B"
        );
        assert_eq!(kept_a, 168, "#1046: expected exactly 168 kept live A");
    }

    #[test]
    fn statetier_vaxis_int8_compresses_gdn_by_74pct_and_expands_slot_capacity_388x() {
        // Issue #554 (StateTier, arXiv:2612.07603):
        // Value-axis symmetric INT8 + FP32 scale: 132 B/row vs 512 B/row FP32 (-74.22% / 3.88x).
        let n_rows = 32 * 128; // 1 GDN layer = 4096 value channels x 128 key dims
        let cols = 128usize;
        let fp32_bytes = GdnRestQuantMode::ExactFp32.compressed_bytes(n_rows, cols);
        let i8_bytes = GdnRestQuantMode::RestingInt8ValueAxis.compressed_bytes(n_rows, cols);
        assert_eq!(fp32_bytes, 2 * 1024 * 1024); // 2.00 MiB/layer
        assert_eq!(i8_bytes, 4096 * 132); // 540,672 B/layer
        let reduction_pct = 100.0 * (1.0 - (i8_bytes as f64) / (fp32_bytes as f64));
        assert!(
            reduction_pct > 74.0,
            "expected > 74% reduction, got {reduction_pct:.2}%"
        );

        // Synthetic GDN state with distinct per-value-channel dynamic ranges (0.01x .. 100x)
        let mut gdn = vec![0.0f32; n_rows * cols];
        for r in 0..n_rows {
            let amp = if r % 17 == 0 {
                0.0 // test exact zero row
            } else {
                0.01 * ((r % 100) + 1) as f32
            };
            for c in 0..cols {
                let phase = ((r * 31 + c * 17) as f32).sin();
                gdn[r * cols + c] = amp * phase;
            }
        }

        // Value-axis INT8 roundtrip error strictly bounded by amax_r / 254.0 + tiny fp32 eps
        let snap_i8 = ParkedPromptSnapshot::from_gdn_fp32(
            Vec::new(),
            &gdn,
            cols,
            GdnRestQuantMode::RestingInt8ValueAxis,
        );
        assert_eq!(snap_i8.recurrent_bytes.len(), i8_bytes);
        let deq = snap_i8
            .restore_gdn_fp32(n_rows, cols, GdnRestQuantMode::RestingInt8ValueAxis)
            .unwrap();
        for r in 0..n_rows {
            let row = &gdn[r * cols..(r + 1) * cols];
            let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_err = row
                .iter()
                .zip(&deq[r * cols..(r + 1) * cols])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= amax / 254.0 + 1e-6,
                "row {r}: max_err={max_err} exceeded half-step bound {}",
                amax / 254.0
            );
        }

        // Opt-out ExactFp32 mode preserves 0-ULP bit-exact roundtrip
        let snap_fp32 = ParkedPromptSnapshot::from_gdn_fp32(
            Vec::new(),
            &gdn,
            cols,
            GdnRestQuantMode::ExactFp32,
        );
        let restored_fp32 = snap_fp32
            .restore_gdn_fp32(n_rows, cols, GdnRestQuantMode::ExactFp32)
            .unwrap();
        assert_eq!(
            gdn.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            restored_fp32
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );

        // Same PromptParkPool budget (8 MiB) holds 3 exact FP32 layers (6 MiB) vs 15 INT8 layers (>= 3.5x!)
        let budget = 8 * 1024 * 1024;
        let mut pool_fp32 = PromptParkPool::new(budget);
        let mut pool_i8 = PromptParkPool::new(budget);
        for s in 0..16u32 {
            let toks = vec![s; 2048];
            let k = PromptParkKey::from_tokens("q4-nvfp4", "nvfp4", &toks);
            pool_fp32.park(k.clone(), toks.clone(), snap_fp32.clone());
            pool_i8.park(k, toks, snap_i8.clone());
        }
        assert_eq!(pool_fp32.len(), 4);
        assert_eq!(pool_i8.len(), 15);
        assert!(
            (pool_i8.len() as f64) / (pool_fp32.len() as f64) >= 3.5,
            "expected >= 3.5x slot capacity, got {}/{}",
            pool_i8.len(),
            pool_fp32.len()
        );
        assert!(pool_i8.used_bytes() <= budget);
    }
}

#[cfg(test)]
mod statetier_nvfp4_tests {
    use super::super::{GdnPromptEndStore, GdnRestQuantMode};

    #[test]
    fn statetier_nvfp4_kv_defaults_safely_to_exact_fp32_unless_opted_in() {
        assert_eq!(
            GdnRestQuantMode::resolve_for_kv(None, true),
            GdnRestQuantMode::ExactFp32
        );
        assert_eq!(
            GdnRestQuantMode::resolve_for_kv(Some("int8"), true),
            GdnRestQuantMode::RestingInt8ValueAxis
        );
        assert_eq!(
            GdnRestQuantMode::resolve_for_kv(None, false),
            GdnRestQuantMode::RestingInt8ValueAxis
        );
        assert_eq!(
            GdnRestQuantMode::resolve_for_kv(Some("off"), false),
            GdnRestQuantMode::ExactFp32
        );
    }

    #[test]
    fn gdn_prompt_end_checkpoint_exact_fp32_0ulp_and_pos_alignment() {
        let mut store = GdnPromptEndStore::new(4);
        let ssm: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.03125).collect();
        let conv: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
        store
            .save(
                0xABCD_1234,
                1024,
                GdnRestQuantMode::ExactFp32,
                &ssm,
                &conv,
                2,
                128,
            )
            .unwrap();
        // Mismatched position MUST fail closed!
        assert!(store.restore(0xABCD_1234, 1023).unwrap().is_none());
        // Exact match restores 100% 0-ULP bit-identically!
        let (r_ssm, r_conv) = store.restore(0xABCD_1234, 1024).unwrap().unwrap();
        assert_eq!(
            r_ssm.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ssm.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            r_conv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            conv.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        // RestingInt8ValueAxis compresses by 74.2% and restores within tight tolerance.
        store
            .save(
                0xDEAD_BEEF,
                2048,
                GdnRestQuantMode::RestingInt8ValueAxis,
                &ssm,
                &conv,
                2,
                128,
            )
            .unwrap();
        let (q_ssm, _) = store.restore(0xDEAD_BEEF, 2048).unwrap().unwrap();
        let max_err = ssm
            .iter()
            .zip(&q_ssm)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.05,
            "unexpected INT8 GDN checkpoint max_err={max_err}"
        );
    }

    #[test]
    fn think_strip_branch_recovery_orphan_purge_and_100_turn_bound() {
        use super::super::{prefix_token_hash, StickySlotTable};
        let mut slots = StickySlotTable::new(2);
        let mut store = GdnPromptEndStore::new(8);

        // Turn 1: prompt [1..=10], model generates <think> [99, 98, 97] + visible [42, 43]
        let p1: Vec<u32> = (1..=10).collect();
        let acq1 = slots.acquire(&p1).unwrap();
        assert_eq!(acq1.reuse_len, 0);
        store.save_for_slot(
            acq1.slot_id,
            p1.len() / 512,
            prefix_token_hash(&p1),
            p1.len(),
            GdnRestQuantMode::ExactFp32,
            vec![1, 2, 3, 4],
            vec![0.5],
            1,
            1,
            vec![0xAA],
        );
        let mut hist1 = p1.clone();
        hist1.extend_from_slice(&[99, 98, 97, 42, 43]);
        slots.release_cached(acq1.slot_id, hist1);

        // Turn 2: client stripped <think> [99, 98, 97] -> prompt2 = [1..=10, 42, 43, 50, 51]
        let mut p2 = p1.clone();
        p2.extend_from_slice(&[42, 43, 50, 51]);
        // Exact strict-prefix match would fail; checkpoint match MUST recover T0 = 10 on slot 0
        // with 0 B host payload clone (#673)!
        let (slot_hit, first_ptr) = {
            let (slot_hit, ckpt) = slots
                .find_and_acquire_checkpoint_slot(&p2, &mut store)
                .expect("must recover T0 = 10 checkpoint after <think> strip");
            assert_eq!(slot_hit, acq1.slot_id);
            assert_eq!(ckpt.prompt_end_pos, 10);
            assert_eq!(ckpt.extra_non_kv, vec![0xAA]);
            (slot_hit, ckpt.ssm_blob.as_ptr())
        };
        assert_eq!(store.hits, 1);

        // Issue #673: Repeated hit on the same checkpoint MUST NOT consume or clone payload (same ptr!)
        let mut hist2 = p1.clone();
        hist2.extend_from_slice(&[77, 78, 79]);
        slots.release_cached(slot_hit, hist2);
        let second_ptr = {
            let (slot_hit2, ckpt2) = slots
                .find_and_acquire_checkpoint_slot(&p2, &mut store)
                .expect("repeated hit must succeed without consuming entry");
            assert_eq!(slot_hit2, acq1.slot_id);
            ckpt2.ssm_blob.as_ptr()
        };
        assert_eq!(
            first_ptr, second_ptr,
            "zero-copy borrow must return identical payload pointer (0 B host clone)"
        );
        assert_eq!(store.hits, 2);

        // Track 3: 100 consecutive turns on slot 0 MUST stay strictly bounded <= max_entries (8)
        for turn in 0..100usize {
            let prompt: Vec<u32> = (0..(20 + turn * 4)).map(|x| x as u32 + 1).collect();
            store.save_for_slot(
                slot_hit,
                prompt.len() / 512,
                prefix_token_hash(&prompt),
                prompt.len(),
                GdnRestQuantMode::ExactFp32,
                vec![turn as u8; 4],
                vec![turn as f32],
                1,
                1,
                Vec::new(),
            );
            assert!(store.len() <= store.max_entries());
        }
        assert!(!store.is_empty() && store.len() <= 8);

        // Track 3: purge_slot MUST eliminate ALL landmarks for slot_hit (zero orphans!)
        let purged = store.purge_slot(slot_hit);
        assert!(purged > 0);
        assert_eq!(store.len(), 0);
        assert!(store
            .peek_longest_pos_for_slot(slot_hit, &p2, p2.len() - 1)
            .is_none());
    }

    #[test]
    fn prompt_park_budget_clamped_to_host_avail_boundaries_683() {
        use super::super::{
            clamp_prompt_park_budget_to_avail, resolve_prompt_park_budget_bytes_with_avail,
            ParkedPromptSnapshot, PromptParkKey, PromptParkPool, DEFAULT_PROMPT_PARK_GIB,
        };
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;
        let default_req = DEFAULT_PROMPT_PARK_GIB * GIB; // 4 GiB

        // 0 B available -> 0 B budget
        assert_eq!(clamp_prompt_park_budget_to_avail(default_req, 0), 0);
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(None, None, Some(0)),
            (0, false)
        );
        // 512 MiB available -> 256 MiB safe cap
        assert_eq!(
            clamp_prompt_park_budget_to_avail(default_req, 512 * MIB),
            256 * MIB
        );
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(None, None, Some(512 * MIB)),
            (256 * MIB, false)
        );
        // 2 GiB available -> 1 GiB safe cap
        assert_eq!(clamp_prompt_park_budget_to_avail(default_req, 2 * GIB), GIB);
        // 32 GiB available -> default 4 GiB preserved (no regression on large-RAM hosts)
        assert_eq!(
            clamp_prompt_park_budget_to_avail(default_req, 32 * GIB),
            default_req
        );
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(None, None, Some(32 * GIB)),
            (default_req, false)
        );
        // Unknown host RAM (non-Linux) -> default 4 GiB preserved
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(None, None, None),
            (default_req, false)
        );
        // Explicit override exceeding available RAM -> honored with exceeded warning flag
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(Some(8), None, Some(2 * GIB)),
            (8 * GIB, true)
        );
        assert_eq!(
            resolve_prompt_park_budget_bytes_with_avail(Some(1), None, Some(2 * GIB)),
            (GIB, false)
        );

        // Tight memory E2E: PromptParkPool never exceeds clamped host budget
        let (tight_budget, _) =
            resolve_prompt_park_budget_bytes_with_avail(None, None, Some(2 * MIB));
        assert_eq!(tight_budget, MIB);
        let mut pool = PromptParkPool::new(tight_budget);
        for i in 0..8u32 {
            let toks: Vec<u32> = (0..1024).map(|k| i * 2000 + k).collect();
            let key = PromptParkKey::from_tokens("sha", "nvfp4", &toks);
            let snap = ParkedPromptSnapshot {
                kv_bytes: vec![i as u8; 400 * 1024],
                recurrent_bytes: vec![0u8; 4 * 1024],
            };
            pool.park(key, toks, snap);
            assert!(
                pool.used_bytes() <= tight_budget,
                "PromptParkPool used_bytes {} exceeded clamped host budget {}",
                pool.used_bytes(),
                tight_budget
            );
        }
    }

    #[test]
    fn bpe_respelling_reconciles_all_three_layers_and_guards_special_tokens_682() {
        use super::super::{
            prefix_token_hash, reconcile_full_held_prefix, reconcile_respelled_prefix,
            GdnPromptEndStore, GdnRestQuantMode, ParkedPromptSnapshot, PromptParkKey,
            PromptParkPool, RespelledPrefixMatch, StickySlotTable, TokenByteDecoder,
        };

        struct MockDec;
        impl TokenByteDecoder for MockDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    1 => b"hello ",
                    2 => b"foo",
                    3 => b"bar",
                    4 => b"foobar",
                    5 => b" world",
                    6 => b"!",
                    7 => b"<|",
                    8 => b"im_end",
                    9 => b"|>",
                    10 => b"foo<|im_end|>",
                    11 => b" next",
                    248_045 => b"<|im_start|>",
                    248_046 => b"<|im_end|>",
                    _ => b"?",
                }
            }

            fn is_special_token(&self, id: u32) -> bool {
                id >= 248_044
            }
        }
        let dec = MockDec;

        // 1. Non-canonical 2-token split [2("foo"), 3("bar")] vs canonical 1-token [4("foobar")]
        //    with special tokens [248045, ..., 248046] preserved 1:1!
        let held = vec![248_045, 1, 2, 3, 248_046];
        let prompt = vec![248_045, 1, 4, 248_046, 5, 6];
        let m = reconcile_respelled_prefix(&held, &prompt, &dec);
        assert_eq!(
            m,
            RespelledPrefixMatch {
                held_end: 5,
                prompt_end: 4
            }
        );
        let eff = reconcile_full_held_prefix(&held, &prompt, &dec).expect("must reconcile");
        assert_eq!(eff, vec![248_045, 1, 2, 3, 248_046, 5, 6]);
        // Byte-identity check: decoded bytes of `eff` == decoded bytes of `prompt`
        let dec_bytes = |ts: &[u32]| -> Vec<u8> {
            ts.iter()
                .flat_map(|&t| dec.token_bytes(t).iter().copied())
                .collect()
        };
        assert_eq!(dec_bytes(&eff), dec_bytes(&prompt));

        // 2. Security fail-closed: ordinary text tokens ["<|", "im_end", "|>"] MUST NOT match
        //    special token 248_046 (`<|im_end|>`) even though their raw bytes are identical!
        let held_special = vec![1, 248_046];
        let prompt_injected = vec![1, 7, 8, 9, 5];
        let m_inj = reconcile_respelled_prefix(&held_special, &prompt_injected, &dec);
        assert_eq!(
            m_inj,
            RespelledPrefixMatch {
                held_end: 1,
                prompt_end: 1
            }
        );
        assert!(reconcile_full_held_prefix(&held_special, &prompt_injected, &dec).is_none());

        // 3. Security fail-closed: regular token spanning across a special token boundary ("foo<|im_end|>")
        let held_span = vec![2, 248_046];
        let prompt_span = vec![10, 5];
        assert_eq!(
            reconcile_respelled_prefix(&held_span, &prompt_span, &dec),
            RespelledPrefixMatch {
                held_end: 0,
                prompt_end: 0
            }
        );

        // 4. Layer 1 (StickySlotTable): recovers full held slot despite non-canonical BPE split
        let mut table = StickySlotTable::new(2);
        let acq0 = table.acquire(&held).unwrap();
        table.release_cached(acq0.slot_id, held.clone());
        assert!(!table.has_strict_prefix_hit(&prompt));
        assert!(table.has_strict_prefix_hit_respelled(&prompt, Some(&dec)));
        let (acq1, ev1, eff1) = table
            .acquire_with_eviction_info_respelled(&prompt, Some(&dec))
            .unwrap();
        assert!(ev1.is_none());
        assert_eq!(acq1.slot_id, acq0.slot_id);
        assert_eq!(acq1.reuse_len, held.len());
        assert_eq!(eff1.unwrap(), vec![248_045, 1, 2, 3, 248_046, 5, 6]);
        table.release_cached(acq1.slot_id, held.clone());

        // 5. Layer 2 (GdnPromptEndStore): recovers checkpoint at `T0 = 5` even when slot has
        //    extra trailing `<think>` tokens and incoming prompt has canonicalized BPE!
        let mut store = GdnPromptEndStore::new(8);
        let held_with_think = vec![248_045, 1, 2, 3, 248_046, 11, 11];
        table.release_cached(acq0.slot_id, held_with_think);
        store.save_for_slot(
            acq0.slot_id,
            0,
            prefix_token_hash(&held),
            held.len(),
            GdnRestQuantMode::ExactFp32,
            vec![7u8; 8],
            vec![1.0f32],
            1,
            1,
            Vec::new(),
        );
        // Exact lookup misses because `prompt[2] == 4 != held[2] == 2`
        assert!(table
            .find_and_acquire_checkpoint_slot(&prompt, &mut store)
            .is_none());
        // Respelling lookup hits checkpoint at `prompt_end_pos == 5`!
        let (ckpt_slot, ckpt, eff_ckpt) = table
            .find_and_acquire_checkpoint_slot_respelled(&prompt, &mut store, Some(&dec))
            .expect("GdnPromptEndStore must recover via respelling");
        assert_eq!(ckpt_slot, acq0.slot_id);
        assert_eq!(ckpt.prompt_end_pos, held.len());
        assert_eq!(eff_ckpt.unwrap(), vec![248_045, 1, 2, 3, 248_046, 5, 6]);

        // 6. Layer 3 (PromptParkPool): recovers parked snapshot despite non-canonical BPE split
        let mut pool = PromptParkPool::new(1024 * 1024);
        let key = PromptParkKey::from_tokens("sha", "nvfp4", &held);
        let snap = ParkedPromptSnapshot {
            kv_bytes: vec![42u8; 64],
            recurrent_bytes: vec![9u8; 16],
        };
        assert!(pool.park(key, held.clone(), snap));
        assert!(pool
            .restore_longest_prefix("sha", "nvfp4", &prompt)
            .is_none());
        let (entry, eff_park) = pool
            .restore_longest_prefix_respelled("sha", "nvfp4", &prompt, Some(&dec))
            .expect("PromptParkPool must recover via respelling");
        assert_eq!(entry.tokens, held);
        assert_eq!(eff_park.unwrap(), vec![248_045, 1, 2, 3, 248_046, 5, 6]);
    }

    #[test]
    fn pre_d2h_prompt_park_lower_bound_boundaries_688() {
        use super::super::{
            prompt_park_exceeds_total_budget, qwen4_park_kv_lower_bound_bytes,
            ParkedPromptSnapshot, PromptParkKey, PromptParkPool,
        };

        // FP16 KV (kv_mode=0), pos=65,536, 10 QSA layers:
        // K=1024 B/tok, V=1024 B/tok, idx=256 B/4 tok -> 132 MiB/layer * 10 = 1,320 MiB
        let lb_64k_fp16 = qwen4_park_kv_lower_bound_bytes(65_536, 10, 0).unwrap();
        assert_eq!(lb_64k_fp16, 1_320 * 1024 * 1024);

        // 1 GiB budget -> strictly exceeded -> pre-D2H reject!
        let budget_1gib = 1024 * 1024 * 1024;
        assert!(prompt_park_exceeds_total_budget(
            Some(lb_64k_fp16),
            budget_1gib
        ));

        // 4 GiB budget -> fits -> do NOT pre-reject!
        let budget_4gib = 4 * budget_1gib;
        assert!(!prompt_park_exceeds_total_budget(
            Some(lb_64k_fp16),
            budget_4gib
        ));

        // Exact boundary: lb == total_budget -> NOT rejected (deferred to exact check)
        assert!(!prompt_park_exceeds_total_budget(
            Some(lb_64k_fp16),
            lb_64k_fp16
        ));
        // 1 B over boundary: lb == total_budget + 1 -> rejected!
        assert!(prompt_park_exceeds_total_budget(
            Some(lb_64k_fp16),
            lb_64k_fp16 - 1
        ));

        // pos < 4 remainder handling: (pos >> 2) == 0 -> blk_slice_bytes == 0
        assert_eq!(
            qwen4_park_kv_lower_bound_bytes(3, 10, 0),
            Some(3 * 2048 * 10)
        );
        assert_eq!(qwen4_park_kv_lower_bound_bytes(0, 10, 0), Some(0));

        // Checked arithmetic overflow -> None -> fail-closed reject
        assert_eq!(qwen4_park_kv_lower_bound_bytes(usize::MAX, 10, 0), None);
        assert!(prompt_park_exceeds_total_budget(None, budget_4gib));

        // Remaining-capacity-only shortage (pool nearly full, but entry <= total_budget):
        // pre-check MUST NOT reject so LRU eviction still admits the new entry!
        let mut pool = PromptParkPool::new(1024);
        let k1 = PromptParkKey::from_tokens("sha", "fp16", &[1, 2]);
        assert!(pool.park(
            k1,
            vec![1, 2],
            ParkedPromptSnapshot {
                kv_bytes: vec![0u8; 700],
                recurrent_bytes: vec![0u8; 100],
            }
        ));
        assert_eq!(pool.used_bytes(), 800);
        // New snapshot lower bound = 600 B: remaining free is 224 B (< 600 B),
        // but total budget is 1024 B (>= 600 B) -> pre-check allows, LRU evicts k1!
        assert!(!prompt_park_exceeds_total_budget(
            Some(600),
            pool.budget_bytes()
        ));
        let k2 = PromptParkKey::from_tokens("sha", "fp16", &[3, 4]);
        assert!(pool.park(
            k2,
            vec![3, 4],
            ParkedPromptSnapshot {
                kv_bytes: vec![1u8; 600],
                recurrent_bytes: vec![1u8; 100],
            }
        ));
        assert_eq!(pool.used_bytes(), 700);
        assert_eq!(pool.evictions, 1);
    }

    #[test]
    fn park_snapshot_exact_header_reservation_zero_realloc_736() {
        use super::super::{
            qwen4_park_kv_exact_bytes, qwen4_park_rec_exact_bytes, Q4KVPK01_HEADER_BYTES,
            Q4RECP01_HEADER_BYTES_NO_RING, Q4RECP01_HEADER_BYTES_WITH_RING,
        };

        // 1. 64K FP16 KV (10 QSA layers): payload = 1,320 MiB, exact = 1,320 MiB + 24 B
        let kv_64k_fp16 = qwen4_park_kv_exact_bytes(65_536, 10, 0, 0).unwrap();
        assert_eq!(kv_64k_fp16, 1_320 * 1024 * 1024 + Q4KVPK01_HEADER_BYTES);
        // Legacy reservation (16 + payload) was strictly 8 B short -> triggered Vec growth at tail!
        assert_eq!(kv_64k_fp16 - (1_320 * 1024 * 1024 + 16), 8);

        // 2. INT8 KV (20 scale slices) & NVFP4 KV (20 scale slices) & mixed-scale partial layers
        let kv_4k_i8 = qwen4_park_kv_exact_bytes(4_096, 10, 20, 1).unwrap();
        assert_eq!(
            kv_4k_i8,
            24 + 10 * (2 * 4_096 * 512 + 1_024 * 256) + 20 * (4_096 * 4)
        );
        let kv_4k_fp4 = qwen4_park_kv_exact_bytes(4_096, 10, 20, 2).unwrap();
        assert_eq!(
            kv_4k_fp4,
            24 + 10 * (2 * 4_096 * 256 + 1_024 * 256) + 20 * (4_096 * 32)
        );
        let kv_mixed = qwen4_park_kv_exact_bytes(17, 3, 2, 1).unwrap();
        assert_eq!(
            kv_mixed,
            24 + 3 * (2 * 17 * 512 + (17 >> 2) * 256) + 2 * (17 * 4)
        );

        // 3. Checked overflow -> None
        assert_eq!(qwen4_park_kv_exact_bytes(usize::MAX, 10, 0, 0), None);
        assert_eq!(qwen4_park_rec_exact_bytes(usize::MAX, 1, 0, 0), None);
        assert_eq!(qwen4_park_rec_exact_bytes(0, usize::MAX / 2, 0, 0), None);

        // 4. Simulate exact wire serialization for Q4KVPK01 (pos=64, 2 layers, FP16/INT8/NVFP4)
        //    and assert 0 reallocations (capacity & ptr unchanged from initial reservation to end).
        for (kv_mode, scale_slices) in [(0u32, 0usize), (1, 4), (2, 4), (1, 1)] {
            let pos = 64usize;
            let qsa_layers = 2usize;
            let row_bytes = match kv_mode {
                2 => 2 * 128,
                1 => 2 * 256,
                _ => 2 * 256 * 2,
            };
            let sc_row_bytes = match kv_mode {
                2 => 2 * 8 * 2,
                1 => 4,
                _ => 0,
            };
            let exact = qwen4_park_kv_exact_bytes(pos, qsa_layers, scale_slices, kv_mode).unwrap();
            let mut kv_bytes = Vec::new();
            kv_bytes.try_reserve_exact(exact).unwrap();
            let init_cap = kv_bytes.capacity();
            let init_ptr = kv_bytes.as_ptr();
            kv_bytes.extend_from_slice(b"Q4KVPK01");
            kv_bytes.extend_from_slice(&(pos as u64).to_le_bytes());
            kv_bytes.extend_from_slice(&kv_mode.to_le_bytes());
            kv_bytes.extend_from_slice(&(qsa_layers as u32).to_le_bytes());
            let kv_slice = pos * row_bytes;
            let sc_slice = pos * sc_row_bytes;
            let blk_slice = (pos >> 2) * 256;
            let mut rem_scales = scale_slices;
            for _ in 0..qsa_layers {
                kv_bytes.resize(kv_bytes.len() + kv_slice, 0x11);
                kv_bytes.resize(kv_bytes.len() + kv_slice, 0x22);
                if sc_slice > 0 {
                    for _ in 0..2 {
                        if rem_scales > 0 {
                            kv_bytes.resize(kv_bytes.len() + sc_slice, 0x33);
                            rem_scales -= 1;
                        }
                    }
                }
                kv_bytes.resize(kv_bytes.len() + blk_slice, 0x44);
            }
            assert_eq!(kv_bytes.len(), exact);
            assert_eq!(
                kv_bytes.capacity(),
                init_cap,
                "kv_bytes must not reallocate"
            );
            assert_eq!(
                kv_bytes.as_ptr(),
                init_ptr,
                "kv_bytes pointer must not move"
            );
        }

        // 5. Simulate exact wire serialization for Q4RECP01 (ring empty AND ring non-empty)
        //    and assert 0 reallocations (capacity & ptr unchanged).
        for ring_len in [0usize, 1, 4096] {
            let ssm = vec![0xAAu8; 1024];
            let conv = vec![1.25f32; 64];
            let extra = vec![0xBBu8; 128];
            let ring = vec![0xCCu8; ring_len];
            let expected_hdr = if ring_len == 0 {
                Q4RECP01_HEADER_BYTES_NO_RING
            } else {
                Q4RECP01_HEADER_BYTES_WITH_RING
            };
            let exact =
                qwen4_park_rec_exact_bytes(ssm.len(), conv.len(), extra.len(), ring.len()).unwrap();
            assert_eq!(
                exact,
                expected_hdr + ssm.len() + conv.len() * 4 + extra.len() + ring.len()
            );
            let mut rec = Vec::new();
            rec.try_reserve_exact(exact).unwrap();
            let init_cap = rec.capacity();
            let init_ptr = rec.as_ptr();
            rec.extend_from_slice(b"Q4RECP01");
            rec.extend_from_slice(&(ssm.len() as u64).to_le_bytes());
            rec.extend_from_slice(&ssm);
            rec.extend_from_slice(&((conv.len() * 4) as u64).to_le_bytes());
            for &v in &conv {
                rec.extend_from_slice(&v.to_le_bytes());
            }
            rec.extend_from_slice(&(extra.len() as u64).to_le_bytes());
            rec.extend_from_slice(&extra);
            if !ring.is_empty() {
                rec.extend_from_slice(&(ring.len() as u64).to_le_bytes());
                rec.extend_from_slice(&ring);
            }
            assert_eq!(rec.len(), exact);
            assert_eq!(rec.capacity(), init_cap, "rec must not reallocate");
            assert_eq!(rec.as_ptr(), init_ptr, "rec pointer must not move");
        }
    }

    #[test]
    fn prompt_park_zero_copy_borrow_restore_701() {
        use super::super::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool, TokenByteDecoder};

        struct ToyDec;
        impl TokenByteDecoder for ToyDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    10 => b"<think>",
                    11 => b"hello",
                    12 => b"</think>",
                    13 => b"\n\n",
                    14 => b"next",
                    20 => b"</think>\n\n",
                    _ => b"",
                }
            }
            fn is_special_token(&self, _id: u32) -> bool {
                false
            }
        }

        let kv = vec![0xA5u8; 4096];
        let rec = vec![0x5Au8; 1024];
        let kv_ptr = kv.as_ptr();
        let rec_ptr = rec.as_ptr();

        let held = vec![10u32, 11, 12, 13];
        let mut pool = PromptParkPool::new(16 * 1024);
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-701", "nvfp4", &held),
            held.clone(),
            ParkedPromptSnapshot {
                kv_bytes: kv,
                recurrent_bytes: rec,
            },
        ));

        // 1. Exact prefix hit returns a direct borrow with identical heap pointers (0 B copied).
        let exact_prompt = vec![10u32, 11, 12, 13, 14];
        {
            let (entry, eff) = pool
                .restore_longest_prefix_respelled_ref("sha-701", "nvfp4", &exact_prompt, None)
                .expect("exact prefix hit");
            assert!(eff.is_none());
            assert_eq!(entry.tokens, held);
            assert_eq!(entry.snapshot.kv_bytes.as_ptr(), kv_ptr);
            assert_eq!(entry.snapshot.recurrent_bytes.as_ptr(), rec_ptr);
        }
        assert_eq!(pool.restores, 1);

        // 2. Respelled prefix hit also returns identical heap pointers (0 B copied).
        let respelled_prompt = vec![10u32, 11, 20, 14];
        {
            let (entry, eff) = pool
                .restore_longest_prefix_respelled_ref(
                    "sha-701",
                    "nvfp4",
                    &respelled_prompt,
                    Some(&ToyDec),
                )
                .expect("respelled prefix hit");
            assert_eq!(eff, Some(vec![10, 11, 12, 13, 14]));
            assert_eq!(entry.snapshot.kv_bytes.as_ptr(), kv_ptr);
            assert_eq!(entry.snapshot.recurrent_bytes.as_ptr(), rec_ptr);
        }
        assert_eq!(pool.restores, 2);

        // 3. Miss does not bump restores.
        assert!(pool
            .restore_longest_prefix_respelled_ref("sha-701", "nvfp4", &[99, 100], Some(&ToyDec))
            .is_none());
        assert_eq!(pool.restores, 2);

        // 4. Borrowed restore refreshes LRU so older sibling is evicted first.
        let held_b = vec![11u32, 12];
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-701", "nvfp4", &held_b),
            held_b.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xBBu8; 4096],
                recurrent_bytes: vec![0xCCu8; 1024],
            },
        ));
        // Touch `held` via borrowed restore -> `held` becomes MRU, `held_b` is LRU.
        assert!(pool
            .restore_longest_prefix_ref("sha-701", "nvfp4", &exact_prompt)
            .is_some());
        assert_eq!(pool.restores, 3);
        // Park a 10 KiB entry -> forces eviction of `held_b`, keeping `held` intact.
        let held_c = vec![14u32, 14];
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-701", "nvfp4", &held_c),
            held_c,
            ParkedPromptSnapshot {
                kv_bytes: vec![0xDDu8; 10 * 1024],
                recurrent_bytes: vec![0u8; 128],
            },
        ));
        assert!(pool
            .restore_longest_prefix_ref("sha-701", "nvfp4", &exact_prompt)
            .is_some());
        assert!(pool
            .restore_longest_prefix_ref("sha-701", "nvfp4", &[11, 12, 14])
            .is_none());
    }

    #[test]
    fn prompt_park_pop_before_park_ping_pong_728() {
        use crate::sticky_slot::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool};
        // Budget = 250 KiB; two conversations A and B each 177 KiB (sum 354 KiB > 250 KiB).
        let budget = 250 * 1024usize;
        let sz = 177 * 1024usize;
        let tok_a = vec![1u32, 2, 3, 4];
        let tok_b = vec![9u32, 8, 7, 6];
        let next_a = vec![1u32, 2, 3, 4, 5];
        let next_b = vec![9u32, 8, 7, 6, 5];

        // 1. Old Park-Before-Restore order: parking B while A is still in pool evicts A -> MISS!
        let mut old_pool = PromptParkPool::new(budget);
        assert!(old_pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_a),
            tok_a.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xAA; sz],
                recurrent_bytes: Vec::new(),
            },
        ));
        assert!(old_pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_b),
            tok_b.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xBB; sz],
                recurrent_bytes: Vec::new(),
            },
        ));
        assert_eq!(old_pool.evictions, 1);
        assert!(old_pool
            .restore_longest_prefix_ref("sha-728", "nvfp4", &next_a)
            .is_none());

        // 2. Pop-Before-Park order: 3 consecutive ping-pong swaps A -> B -> A -> B with 0 evictions
        //    and 100% hit + zero-copy pointer identity!
        let mut pool = PromptParkPool::new(budget);
        let snap_a = ParkedPromptSnapshot {
            kv_bytes: vec![0xAA; sz],
            recurrent_bytes: Vec::new(),
        };
        let ptr_a = snap_a.kv_bytes.as_ptr();
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_a),
            tok_a.clone(),
            snap_a,
        ));
        // Swap 1: incoming A popped before parking B
        let (popped_a, _) = pool
            .take_longest_prefix_respelled_matching("sha-728", "nvfp4", Some(1), &next_a, None)
            .expect("swap 1 hit A");
        assert_eq!(popped_a.snapshot.kv_bytes.as_ptr(), ptr_a);
        assert_eq!(pool.used_bytes(), 0);
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_b),
            tok_b.clone(),
            ParkedPromptSnapshot {
                kv_bytes: vec![0xBB; sz],
                recurrent_bytes: Vec::new(),
            },
        ));
        // Swap 2: incoming B popped before parking A
        let (_popped_b, _) = pool
            .take_longest_prefix_respelled_matching("sha-728", "nvfp4", Some(1), &next_b, None)
            .expect("swap 2 hit B");
        assert_eq!(pool.used_bytes(), 0);
        assert!(pool.park(
            PromptParkKey::from_tokens("sha-728", "nvfp4", &tok_a),
            tok_a.clone(),
            popped_a.snapshot,
        ));
        // Swap 3: incoming A popped before parking B
        let (_popped_a2, _) = pool
            .take_longest_prefix_respelled_matching("sha-728", "nvfp4", Some(1), &next_a, None)
            .expect("swap 3 hit A");
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.restores, 3);
        assert!(pool.used_bytes() <= budget);
    }

    #[test]
    fn edit_boundary_tracker_learns_recurring_interior_edit_and_stays_silent_on_append_787() {
        use super::super::{
            interior_checkpoint_pos, prefix_token_hash, EditBoundaryTracker, GdnPromptEndStore,
            GdnRestQuantMode, StickySlotTable, EDIT_DEFAULT_CHUNK_ALIGN, EDIT_TRACKER_MAX_ENTRIES,
        };
        assert_eq!(interior_checkpoint_pos(4808, 4096), Some(4096));
        assert_eq!(interior_checkpoint_pos(2500, 4096), Some(2048));
        assert_eq!(interior_checkpoint_pos(511, 4096), None);

        let mut slots = StickySlotTable::new(2);
        let mut store = GdnPromptEndStore::new(8);
        let mut tracker = EditBoundaryTracker::default();

        let make_prompt = |tag: u32| -> Vec<u32> {
            let mut v: Vec<u32> = (1u32..=12_336u32).collect();
            for x in &mut v[4808..4840] {
                *x = x.wrapping_add(tag * 100_000);
            }
            v
        };
        let p0 = make_prompt(0);
        let p1 = make_prompt(1);
        let p2 = make_prompt(2);
        let p3 = make_prompt(3);

        // Turn 1 (P0): cold prefill, only prompt-end checkpoint at 12,336 saved.
        let s0 = slots.acquire(&p0).unwrap().slot_id;
        store.save_for_slot(
            s0,
            p0.len() / 512,
            prefix_token_hash(&p0),
            p0.len(),
            GdnRestQuantMode::ExactFp32,
            vec![0u8; 16],
            vec![0.0; 4],
            1,
            4,
            Vec::new(),
        );
        slots.release_cached(s0, p0.clone());

        // Append-only check: extending P0 must NEVER trigger EditBoundaryTracker (0% overhead).
        let mut p0_append = p0.clone();
        p0_append.extend_from_slice(&[777_001, 777_002, 777_003]);
        assert_eq!(
            slots.observe_interior_edit(&p0_append, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert!(tracker.is_empty());

        // Turn 2 (P1, 1st interior edit at 4,808): Fail-Before proof — prompt-end checkpoint alone
        // yields NO checkpoint recovery (`cached = 0`); tracker records hits = 1.
        assert!(slots
            .find_and_acquire_checkpoint_slot(&p1, &mut store)
            .is_none());
        assert_eq!(
            slots.observe_interior_edit(&p1, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert_eq!(tracker.len(), 1);
        assert_eq!(tracker.recommended_ckpt(&p1, 0), None);

        // Turn 3 (P2, 2nd interior edit at 4,808): recurring edit confirmed (`hits = 2`) -> recommends 4,096!
        assert_eq!(
            slots.observe_interior_edit(&p2, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            Some(4096)
        );
        assert_eq!(tracker.recommended_ckpt(&p2, 0), Some(4096));
        let s2 = slots.acquire(&p2).unwrap().slot_id;
        store.save_for_slot(
            s2,
            4096 / 512,
            prefix_token_hash(&p2[..4096]),
            4096,
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0; 4],
            1,
            4,
            Vec::new(),
        );
        store.save_for_slot(
            s2,
            p2.len() / 512,
            prefix_token_hash(&p2),
            p2.len(),
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0; 4],
            1,
            4,
            Vec::new(),
        );
        slots.release_cached(s2, p2.clone());

        // Turn 4 (P3, 3rd interior edit at 4,808): Pass-After — immediately recovers cached = 4,096!
        let (hit_slot, ckpt, eff) = slots
            .find_and_acquire_checkpoint_slot_respelled(&p3, &mut store, None)
            .expect("interior checkpoint at 4,096 must recover P3");
        assert_eq!(hit_slot, s2);
        assert_eq!(ckpt.prompt_end_pos, 4096);
        assert!(eff.is_none());
        assert_eq!(tracker.recommended_ckpt(&p3, 4096), None);

        // Disjoint bucket check: prompt-end at 20,599 (`bucket = 40`) must NOT overwrite
        // interior checkpoint at 20,480 (`bucket = 40 | HIGH_BIT`).
        let p_long: Vec<u32> = (1u32..=20_599u32).collect();
        let mut p_long_edit = p_long.clone();
        p_long_edit[20_560] = 999_999;
        let high_bit = 1usize << (usize::BITS - 1);
        store.save_for_slot(
            s2,
            (20_480 / 512) | high_bit,
            prefix_token_hash(&p_long[..20_480]),
            20_480,
            GdnRestQuantMode::ExactFp32,
            vec![3u8; 16],
            vec![3.0; 4],
            1,
            4,
            Vec::new(),
        );
        store.save_for_slot(
            s2,
            20_599 / 512,
            prefix_token_hash(&p_long),
            20_599,
            GdnRestQuantMode::ExactFp32,
            vec![4u8; 16],
            vec![4.0; 4],
            1,
            4,
            Vec::new(),
        );
        assert_eq!(
            store.peek_longest_pos_for_slot(s2, &p_long_edit, 20_560),
            Some(20_480),
            "prompt-end save in same 512-token bucket must never clobber interior checkpoint"
        );

        // Bounded capacity check: inserting 128 distinct roots never exceeds max_entries = 64.
        for r in 0u32..128u32 {
            let mut pr: Vec<u32> = (0u32..6000u32).map(|k| k + r * 10_000).collect();
            pr[0] = r.wrapping_mul(7919) + 1;
            let _ = tracker.observe_divergence(&pr, 4808, EDIT_DEFAULT_CHUNK_ALIGN);
            assert!(tracker.len() <= EDIT_TRACKER_MAX_ENTRIES);
        }
    }

    #[test]
    fn red_green_1082_front_interior_anchor_survives_ten_turns_of_turn_anchor_and_turn_end() {
        use super::super::{
            prefix_token_hash, GdnCheckpointRole, GdnPromptEndStore, GdnRestQuantMode,
        };
        // Gate 5(a): Under the C=2 default (`max_entries = 8`), saving a `FrontInteriorAnchor`
        // at 16K and then running 12 consecutive turns of `TurnEnd` + `TurnAnchor` saves on the
        // same slot MUST keep the `FrontInteriorAnchor` intact and restorable.
        let mut store = GdnPromptEndStore::new(8);
        let base_prompt: Vec<u32> = (1u32..=40_000u32).collect();
        let front_pos = 16_384usize;
        let high_bit = 1usize << (usize::BITS - 1);

        store.save_for_slot_with_role(
            0,
            (front_pos / 512) | high_bit,
            prefix_token_hash(&base_prompt[..front_pos]),
            front_pos,
            GdnRestQuantMode::ExactFp32,
            vec![0xAAu8; 32],
            vec![1.0; 4],
            1,
            4,
            Vec::new(),
            GdnCheckpointRole::FrontInteriorAnchor,
        );

        // Simulate 12 subsequent turns with alternating TurnAnchor and TurnEnd saves in distinct
        // buckets (exceeding `max_entries = 8` by > 2x).
        for turn in 1..=12usize {
            let pos = 18_000 + turn * 1_024;
            let is_anchor = turn % 2 == 1;
            store.save_for_slot_with_anchor(
                0,
                pos / 512,
                prefix_token_hash(&base_prompt[..pos]),
                pos,
                GdnRestQuantMode::ExactFp32,
                vec![turn as u8; 32],
                vec![turn as f32; 4],
                1,
                4,
                Vec::new(),
                is_anchor,
            );
            // Also save a tool-call TurnEnd in a separate bucket
            let tc_pos = pos + 512;
            store.save_for_slot(
                0,
                tc_pos / 512,
                prefix_token_hash(&base_prompt[..tc_pos]),
                tc_pos,
                GdnRestQuantMode::ExactFp32,
                vec![(turn + 100) as u8; 32],
                vec![0.0; 4],
                1,
                4,
                Vec::new(),
            );
        }

        // Front-edited prompt diverging right after 16,384 MUST still recover the FrontInteriorAnchor!
        let mut edited = base_prompt[..32_000].to_vec();
        edited[16_500] = 999_999;
        assert_eq!(
            store.peek_longest_pos_for_slot(0, &edited, 16_500),
            Some(front_pos),
            "FrontInteriorAnchor at 16,384 must survive >= 10 turns of TurnAnchor + TurnEnd saves"
        );
        let ckpt = store
            .get_for_slot(0, &edited, front_pos)
            .expect("FrontInteriorAnchor payload must remain retrievable");
        assert_eq!(ckpt.role(), GdnCheckpointRole::FrontInteriorAnchor);
        assert!(ckpt.is_front_anchor);
        assert!(!ckpt.is_anchor);
        assert_eq!(ckpt.ssm_blob, vec![0xAAu8; 32]);
    }

    #[test]
    fn red_green_1082_multi_offset_16k_25k_alternating_edits_promote_front_boundary() {
        use super::super::{EditBoundaryTracker, StickySlotTable, EDIT_DEFAULT_CHUNK_ALIGN};
        // Gate 5(b): Alternating injected-block edits at 16K and 25K (|25K - 16K| > 4,096)
        // must promote the earliest common stable front boundary (16,384) instead of resetting
        // `hits = 1`, in EITHER edit order (16K->25K or 25K->16K), while append-only stays 0%.
        let base: Vec<u32> = (1u32..=32_000u32).collect();
        let make_edit = |offset: usize, salt: u32| -> Vec<u32> {
            let mut v = base.clone();
            for x in &mut v[offset..offset + 32] {
                *x = x.wrapping_add(salt * 100_000 + 7);
            }
            v
        };

        // Append-only control: 0% overhead, tracker remains empty.
        let mut slots = StickySlotTable::new(2);
        let mut tracker = EditBoundaryTracker::default();
        let s0 = slots.acquire(&base).unwrap().slot_id;
        slots.release_cached(s0, base.clone());
        let mut append = base.clone();
        append.extend_from_slice(&[888_001, 888_002, 888_003]);
        assert_eq!(
            slots.observe_interior_edit(&append, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert!(tracker.is_empty());

        // Order 1: 16.5K edit then 25K edit -> promotes 16,384 on 2nd interior edit!
        let p_16k = make_edit(16_500, 1);
        let p_25k = make_edit(25_000, 2);
        assert_eq!(
            slots.observe_interior_edit(&p_16k, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert_eq!(
            slots.observe_interior_edit(&p_25k, &mut tracker, EDIT_DEFAULT_CHUNK_ALIGN),
            Some(16_384),
            "alternating 16K -> 25K edit (> 4,096 apart) must promote front boundary 16,384"
        );
        assert_eq!(tracker.recommended_ckpt(&p_25k, 0), Some(16_384));

        // Order 2: 25K edit first, then 16.5K edit -> also promotes 16,384!
        let mut tracker_rev = EditBoundaryTracker::default();
        assert_eq!(
            tracker_rev.observe_divergence(&p_25k, 25_000, EDIT_DEFAULT_CHUNK_ALIGN),
            None
        );
        assert_eq!(
            tracker_rev.observe_divergence(&p_16k, 16_500, EDIT_DEFAULT_CHUNK_ALIGN),
            Some(16_384),
            "alternating 25K -> 16K edit (> 4,096 apart) must converge monotonically to 16,384"
        );
    }

    #[test]
    fn red_green_1084_idle_multi_select_filters_before_longest_and_preserves_unselected() {
        use super::super::StickySlotTable;
        use crate::generated_low_ir::can_reuse_qwen4_prefix_zero_ulp_1032_ir;

        let max_b: u64 = 18_432;
        let q16464: Vec<u32> = (0..16_464u32).map(|i| 1000 + (i % 30_000)).collect();
        let q16576: Vec<u32> = (0..16_576u32).map(|i| 1000 + (i % 30_000)).collect();

        // Case 1 & 1b: Q=16,464, A=16,384 (suffix 80, eligible), B=16,448 (suffix 16 < 64, ineligible)
        // Tested in BOTH slot orders: (A=0, B=1) and (B=0, A=1).
        for &(slot_a, slot_b) in &[(0usize, 1usize), (1usize, 0usize)] {
            let mut tbl = StickySlotTable::new(2);
            let s0 = tbl.acquire(&q16464[..16_384]).unwrap().slot_id;
            let s1 = tbl.acquire(&q16464[..16_448]).unwrap().slot_id;
            assert_eq!((s0, s1), (0, 1));
            tbl.release_cached(slot_a, q16464[..16_384].to_vec());
            tbl.release_cached(slot_b, q16464[..16_448].to_vec());

            let (acq, ev, eff) = tbl
                .acquire_with_eviction_info_respelled_filtered(
                    &q16464,
                    None,
                    |_sid, eff_len, reuse_len| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            true,
                            false,
                        )
                    },
                )
                .unwrap();
            assert_eq!(acq.slot_id, slot_a);
            assert_eq!(acq.reuse_len, 16_384);
            assert!(ev.is_none());
            assert!(eff.is_none());
            assert_eq!(tbl.cache_hits, 1);
            assert_eq!(tbl.reused_tokens, 16_384);
            // Unselected slot B remains IdleCached untouched!
            assert!(matches!(
                &tbl.slots[slot_b],
                super::super::StickySlotState::IdleCached { tokens, .. } if tokens.len() == 16_448
            ));
        }

        // Case 2: Q=16,576, A=16,384 (no decode), B=16,448 (has decode -> ineligible)
        {
            let mut tbl = StickySlotTable::new(2);
            let _ = tbl.acquire(&q16576[..16_384]).unwrap();
            let _ = tbl.acquire(&q16576[..16_448]).unwrap();
            tbl.release_cached(0, q16576[..16_384].to_vec());
            tbl.release_cached(1, q16576[..16_448].to_vec());

            let (acq, _, _) = tbl
                .acquire_with_eviction_info_respelled_filtered(
                    &q16576,
                    None,
                    |sid, eff_len, reuse_len| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            true,
                            sid == 1, // Slot 1 (B) has decode tokens
                        )
                    },
                )
                .unwrap();
            assert_eq!((acq.slot_id, acq.reuse_len), (0, 16_384));
            assert!(matches!(
                &tbl.slots[1],
                super::super::StickySlotState::IdleCached { tokens, .. } if tokens.len() == 16_448
            ));
        }

        // Case 3 (control): Q=16,576, BOTH eligible -> picks longest B=16,448
        {
            let mut tbl = StickySlotTable::new(2);
            let _ = tbl.acquire(&q16576[..16_384]).unwrap();
            let _ = tbl.acquire(&q16576[..16_448]).unwrap();
            tbl.release_cached(0, q16576[..16_384].to_vec());
            tbl.release_cached(1, q16576[..16_448].to_vec());
            let (acq, _, _) = tbl
                .acquire_with_eviction_info_respelled_filtered(
                    &q16576,
                    None,
                    |_sid, eff_len, reuse_len| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            true,
                            false,
                        )
                    },
                )
                .unwrap();
            assert_eq!((acq.slot_id, acq.reuse_len), (1, 16_448));
        }

        // Case 4: Equal-length tie — Slot 0 ineligible, Slot 1 eligible -> picks Slot 1;
        // both eligible -> deterministic first-slot Slot 0.
        {
            let mut tbl = StickySlotTable::new(2);
            let _ = tbl.acquire(&q16464[..16_384]).unwrap();
            let _ = tbl.acquire(&q16464[..16_384]).unwrap();
            tbl.release_cached(0, q16464[..16_384].to_vec());
            tbl.release_cached(1, q16464[..16_384].to_vec());
            let (acq, _, _) = tbl
                .acquire_with_eviction_info_respelled_filtered(&q16464, None, |sid, _, _| sid == 1)
                .unwrap();
            assert_eq!((acq.slot_id, acq.reuse_len), (1, 16_384));
        }

        // Case 5: All ineligible -> cold acquisition (reuse_len=0, cache_hits=0, reused_tokens=0)
        {
            let mut tbl = StickySlotTable::new(3);
            let _ = tbl.acquire(&q16464[..16_448]).unwrap();
            let _ = tbl.acquire(&q16464[..16_448]).unwrap();
            tbl.release_cached(0, q16464[..16_448].to_vec());
            tbl.release_cached(1, q16464[..16_448].to_vec());
            let (acq, ev, _) = tbl
                .acquire_with_eviction_info_respelled_filtered(
                    &q16464,
                    None,
                    |_sid, eff_len, reuse_len| {
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            reuse_len as u64,
                            max_b,
                            true,
                            false,
                        )
                    },
                )
                .unwrap();
            assert_eq!((acq.slot_id, acq.reuse_len), (2, 0));
            assert!(ev.is_none());
            assert_eq!(tbl.cache_hits, 0);
            assert_eq!(tbl.reused_tokens, 0);
        }
    }

    #[test]
    fn red_green_1085_active_vs_idle_ckpt_free_only_isolation_and_bounds() {
        use super::super::{
            prefix_token_hash, GdnPromptEndStore, GdnRestQuantMode, StickySlotTable,
        };
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_prefer_active_ckpt_over_idle_1085_ir,
        };

        let max_b: u64 = 18_432;
        let delta: u64 = 4096;

        // Exhaustive 1,152-condition boundary matrix matching Issue #1085 spec:
        // s={2048,4096,16384}, d={4096,8192,16384,20480}, N=max(s,d)+{16,91,128},
        // B mode={ExactFp32, INT8}, d-1 mismatch={false,true}, Free={false,true},
        // published={false,true}, single_flight={false,true}.
        let mut switchable_count = 0usize;
        let mut total_cases = 0usize;
        for &s in &[2048u64, 4096, 16_384] {
            for &d in &[4096u64, 8192, 16_384, 20_480] {
                for &tail in &[16u64, 91, 128] {
                    let n = s.max(d) + tail;
                    for &fp32 in &[true, false] {
                        for &mismatch_d_minus_1 in &[false, true] {
                            for &has_free in &[true, false] {
                                for &published in &[true, false] {
                                    for &sf in &[true, false] {
                                        total_cases += 1;
                                        let imm = if published { d } else { 0 };
                                        let lcp = if mismatch_d_minus_1 { d - 1 } else { d };
                                        let active_zero_ulp =
                                            can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                                n, d, max_b, fp32, false,
                                            );
                                        let idle_zero_ulp = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                            n, s, max_b, true, false,
                                        );
                                        let prefer = should_prefer_active_ckpt_over_idle_1085_ir(
                                            n,
                                            s,
                                            d,
                                            imm,
                                            lcp,
                                            d + 64,
                                            delta,
                                            sf,
                                            has_free,
                                            fp32,
                                            active_zero_ulp,
                                            true,
                                        );
                                        assert!(!should_prefer_active_ckpt_over_idle_1085_ir(
                                            n,
                                            s,
                                            d,
                                            imm,
                                            lcp,
                                            d + 64,
                                            delta,
                                            sf,
                                            has_free,
                                            fp32,
                                            active_zero_ulp,
                                            false,
                                        ));
                                        // Must NEVER fire if Free=false, sf=false, !fp32, !published,
                                        // mismatch, or d < s + delta!
                                        if !has_free
                                            || !sf
                                            || !fp32
                                            || !published
                                            || mismatch_d_minus_1
                                            || !active_zero_ulp
                                            || d < s + delta
                                        {
                                            assert!(!prefer);
                                        } else {
                                            assert!(prefer);
                                            if idle_zero_ulp {
                                                switchable_count += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(total_cases, 1152);
        assert_eq!(
            switchable_count, 14,
            "expected exact 14 both-eligible switchable boundary cases across 1,152 matrix"
        );

        // Slot isolation test: A (slot 0, IdleCached ckpt 2048), B (slot 1, Active published ckpt
        // 20480), C (slot 2, Free). Acquiring Free-only destination must select C=2, keep A=0
        // IdleCached and B=1 Active untouched, and return None when no Free slot exists.
        let q: Vec<u32> = (0..20_571u32).map(|i| 1000 + (i % 30_000)).collect();
        let mut a_hist = q[..2048].to_vec();
        a_hist.extend((0..64u32).map(|i| 50_000 + i));
        let mut tbl = StickySlotTable::new(3);
        let mut store = GdnPromptEndStore::new(12);
        let sa = tbl.acquire(&a_hist).unwrap().slot_id;
        let sb = tbl.acquire(&q[..20_480]).unwrap().slot_id;
        assert_eq!((sa, sb), (0, 1));
        store.save_for_slot(
            sa,
            2048 / 512,
            prefix_token_hash(&q[..2048]),
            2048,
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0; 4],
            1,
            4,
            Vec::new(),
        );
        tbl.release_cached(sa, a_hist.clone());
        store.save_for_slot(
            sb,
            (20_480 / 512) | (1usize << (usize::BITS - 1)),
            prefix_token_hash(&q[..20_480]),
            20_480,
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0; 4],
            1,
            4,
            Vec::new(),
        );
        tbl.register_active_immutable_prefix(sb, q[..20_480].to_vec());

        let (src, d, imm, lcp) = tbl
            .find_active_checkpoint_source_details_filtered(&q, &store, |_, _, m| {
                m == GdnRestQuantMode::ExactFp32
            })
            .expect("must find Active B published ckpt");
        assert_eq!((src, d, imm, lcp), (1, 20_480, 20_480, 20_480));
        let dst = tbl
            .acquire_free_destination_slot_for_clone()
            .expect("must acquire Free slot C=2");
        assert_eq!(dst, 2);
        assert_eq!(tbl.cache_hits, 0, "must not credit reuse before GPU clone");
        assert!(matches!(
            &tbl.slots[0],
            super::super::StickySlotState::IdleCached { tokens, .. } if tokens == &a_hist
        ));
        assert!(matches!(
            &tbl.slots[1],
            super::super::StickySlotState::Active
        ));
        assert_eq!(tbl.active_immutable_prefix_len(1), 20_480);
        // No Free slots left -> returns None without evicting A!
        assert_eq!(tbl.acquire_free_destination_slot_for_clone(), None);
        assert!(matches!(
            &tbl.slots[0],
            super::super::StickySlotState::IdleCached { .. }
        ));
    }

    #[test]
    fn red_green_802_parallel_tool_call_newline_boundary_preserves_prefix_reuse() {
        use super::super::{reconcile_respelled_prefix, RespelledPrefixMatch, TokenByteDecoder};
        // Real Red->Green regression test (#802, Strata#9566):
        // Live model emits `</tool_call>\n<tool_call>` (token 198 between special tokens), while
        // re-rendered template emits `</tool_call><tool_call>` (or vice versa). Prefix reuse
        // MUST NOT break at the second `<tool_call>` boundary!
        struct TcDec;
        impl TokenByteDecoder for TcDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    1 => b"call1",
                    2 => b"call2",
                    3 => b"tool_resp",
                    198 => b"\n",
                    271 => b"\n\n",
                    248_045 => b"<|im_start|>",
                    248_046 => b"<|im_end|>",
                    248_058 => b"<tool_call>",
                    248_059 => b"</tool_call>",
                    _ => b"?",
                }
            }
            fn is_special_token(&self, id: u32) -> bool {
                matches!(id, 248_045 | 248_046 | 248_058 | 248_059)
            }
        }
        let dec = TcDec;
        let held = vec![
            248_045, 248_058, 1, 248_059, 198, 248_058, 2, 248_059, 248_046,
        ];
        let prompt = vec![
            248_045, 248_058, 1, 248_059, 248_058, 2, 248_059, 248_046, 3,
        ];
        let m = reconcile_respelled_prefix(&held, &prompt, &dec);
        assert_eq!(
            m,
            RespelledPrefixMatch {
                held_end: held.len(),
                prompt_end: prompt.len() - 1
            },
            "parallel </tool_call>\\n<tool_call> vs </tool_call><tool_call> MUST preserve full held prefix reuse"
        );
        let held_tight = vec![248_045, 248_058, 1, 248_059, 248_058, 2, 248_059, 248_046];
        let prompt_nl2 = vec![
            248_045, 248_058, 1, 248_059, 271, 248_058, 2, 248_059, 248_046, 3,
        ];
        let m2 = reconcile_respelled_prefix(&held_tight, &prompt_nl2, &dec);
        assert_eq!(
            m2,
            RespelledPrefixMatch {
                held_end: held_tight.len(),
                prompt_end: prompt_nl2.len() - 1
            }
        );
        let held_other = vec![248_045, 1, 248_046, 198, 248_045, 2];
        let prompt_other = vec![248_045, 1, 248_046, 248_045, 2, 3];
        let m_other = reconcile_respelled_prefix(&held_other, &prompt_other, &dec);
        assert_eq!(
            m_other.held_end, 3,
            "non-tool_call boundary must remain strict"
        );
    }

    #[test]
    fn prompt_park_spare_kv_buf_budget_non_eviction_and_clear_812() {
        use super::super::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool};
        let budget = 4096usize;
        let mut pool = PromptParkPool::new(budget);
        // 1. Cap limit is `min(2 GiB, budget/2, free)` = 2048 when empty.
        assert_eq!(pool.spare_kv_cap_limit(), 2048);

        // Oversized spare (> budget/2 = 2048) is rejected and dropped.
        let big = Vec::with_capacity(2049);
        assert!(!pool.recycle_kv_buf(big));
        assert_eq!(pool.spare_kv_bytes(), 0);

        // Eligible spare (1536 <= 2048) is cleared & retained.
        let mut eligible = Vec::with_capacity(1536);
        eligible.extend_from_slice(&[0xAB; 512]);
        assert!(pool.recycle_kv_buf(eligible));
        assert_eq!(pool.spare_kv_bytes(), 1536);
        assert_eq!(pool.spare_kv_recycles, 1);

        // 2. Parking two valid entries (1600 + 1600 = 3200 <= 4096) MUST release spare BEFORE
        //    evicting any valid entry (`0` extra evictions!).
        let mk = |id: u32, sz: usize| {
            let toks = vec![id, id + 1, id + 2];
            let key = PromptParkKey::from_tokens("m", "q", &toks);
            let snap = ParkedPromptSnapshot {
                kv_bytes: vec![id as u8; sz],
                recurrent_bytes: Vec::new(),
            };
            (key, toks, snap)
        };
        let (k1, t1, s1) = mk(1, 1600);
        assert!(pool.park(k1, t1, s1));
        assert_eq!(pool.evictions, 0);
        assert!(pool.used_bytes() + pool.spare_kv_bytes() <= budget);

        let (k2, t2, s2) = mk(2, 1600);
        assert!(pool.park(k2, t2, s2));
        // Spare was released instead of evicting entry 1!
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.spare_kv_bytes(), 0);
        assert_eq!(pool.used_bytes(), 3200);

        // 3. After popping entry 1 (free = 2496, budget/2 = 2048), recycling a 1600 B buffer
        //    succeeds, and `take_spare_kv_buf` hands out a cleared (`len == 0`) buffer with cap 1600.
        let (popped, _) = pool
            .take_longest_prefix_respelled("m", "q", &[1, 2, 3, 4], None)
            .expect("entry 1 must hit");
        assert!(pool.recycle_kv_buf(popped.snapshot.kv_bytes));
        assert_eq!(pool.spare_kv_bytes(), 1600);
        let taken = pool
            .take_spare_kv_buf()
            .expect("spare buf must be handed out");
        assert_eq!(taken.len(), 0);
        assert_eq!(taken.capacity(), 1600);
        assert_eq!(pool.spare_kv_bytes(), 0);
        assert_eq!(pool.spare_kv_reuses, 1);

        // 4. `clear()` drops both valid entries and any retained spare buffer.
        assert!(pool.recycle_kv_buf(taken));
        assert_eq!(pool.spare_kv_bytes(), 1600);
        pool.clear();
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.spare_kv_bytes(), 0);
        assert_eq!(
            pool.heap_trims, 0,
            "sub-8 MiB test buffers must never trigger spurious malloc_trim"
        );
    }

    #[test]
    fn prompt_park_and_gdn_store_selective_heap_trim_and_812_zero_trim_830() {
        use super::super::{
            GdnPromptEndStore, GdnRestQuantMode, ParkedPromptSnapshot, PromptParkKey,
            PromptParkPool,
        };
        let sz = 12 * 1024 * 1024usize; // 12 MiB (> 8 MiB threshold)
        let budget = 26 * 1024 * 1024usize; // fits 2 entries (24 MiB), 3rd evicts 1 (12 MiB)
        let mut pool = PromptParkPool::new(budget);

        let mk = |tag: u8| {
            let toks = vec![tag as u32, tag as u32 + 10, tag as u32 + 20];
            let key = PromptParkKey::from_tokens("m830", "nvfp4", &toks);
            let mut kv = vec![tag; sz];
            // Write distinct sentinel bytes at start, middle, end to verify 0-ULP integrity.
            kv[0] = tag.wrapping_add(1);
            kv[sz / 2] = tag.wrapping_add(2);
            kv[sz - 1] = tag.wrapping_add(3);
            (
                key,
                toks,
                ParkedPromptSnapshot {
                    kv_bytes: kv,
                    recurrent_bytes: Vec::new(),
                },
            )
        };

        // 1. Zero-eviction parks must NOT trigger heap trim.
        let (k1, t1, s1) = mk(1);
        let (k2, t2, s2) = mk(2);
        assert!(pool.park(k1, t1, s1));
        assert!(pool.park(k2, t2, s2));
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.heap_trims, 0);

        // 2. Evicting entry 1 (>= 8 MiB) triggers exactly 1 aggregated heap trim and preserves entry 2 & 3 byte-exact.
        let (k3, t3, s3) = mk(3);
        assert!(pool.park(k3, t3, s3));
        assert_eq!(pool.evictions, 1);
        assert_eq!(pool.heap_trims, 1);
        let e2 = pool
            .restore_longest_prefix_ref("m830", "nvfp4", &[2, 12, 22, 99])
            .expect("entry 2 must survive eviction intact");
        assert_eq!(e2.snapshot.kv_bytes.len(), sz);
        assert_eq!(e2.snapshot.kv_bytes[0], 3);
        assert_eq!(e2.snapshot.kv_bytes[sz / 2], 4);
        assert_eq!(e2.snapshot.kv_bytes[sz - 1], 5);
        let e3 = pool
            .restore_longest_prefix_ref("m830", "nvfp4", &[3, 13, 23, 99])
            .expect("entry 3 must survive eviction intact");
        assert_eq!(e3.snapshot.kv_bytes[0], 4);
        assert_eq!(e3.snapshot.kv_bytes[sz - 1], 6);

        // 3. `clear()` destroys 24 MiB -> exactly 1 aggregated trim.
        pool.clear();
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.heap_trims, 2);

        // 4. `#812` alternating Pop-Before-Park ping-pong with `recycle_kv_buf`/`take_spare_kv_buf`
        //    must perform ZERO heap trims (`heap_trims` stays 0 across 6 alternating turns).
        let mut ping = PromptParkPool::new(budget);
        let (ka, ta, sa) = mk(10);
        assert!(ping.park(ka, ta, sa));
        for round in 0..6u8 {
            let active_tag = if round % 2 == 0 { 10u8 } else { 20u8 };
            let next_tag = if round % 2 == 0 { 20u8 } else { 10u8 };
            let (popped, _) = ping
                .take_longest_prefix_respelled(
                    "m830",
                    "nvfp4",
                    &[
                        active_tag as u32,
                        active_tag as u32 + 10,
                        active_tag as u32 + 20,
                        77,
                    ],
                    None,
                )
                .expect("ping-pong partner must hit");
            assert!(ping.recycle_kv_buf(popped.snapshot.kv_bytes));
            let mut reused = ping
                .take_spare_kv_buf()
                .expect("recycled spare buffer must be handed out");
            reused.resize(sz, next_tag);
            let toks = vec![next_tag as u32, next_tag as u32 + 10, next_tag as u32 + 20];
            let key = PromptParkKey::from_tokens("m830", "nvfp4", &toks);
            assert!(ping.park(
                key,
                toks,
                ParkedPromptSnapshot {
                    kv_bytes: reused,
                    recurrent_bytes: Vec::new(),
                }
            ));
        }
        assert_eq!(
            ping.heap_trims, 0,
            "#812 alternating recycle ping-pong must trigger zero heap trims"
        );
        // Explicit `release_spare_kv_buf()` of >= 8 MiB buffer triggers exactly 1 trim.
        let (popped, _) = ping
            .take_longest_prefix_respelled("m830", "nvfp4", &[10, 20, 30, 77], None)
            .expect("final ping-pong entry must hit");
        assert!(ping.recycle_kv_buf(popped.snapshot.kv_bytes));
        ping.release_spare_kv_buf();
        assert_eq!(ping.heap_trims, 1);

        // 5. `GdnPromptEndStore`: non-evicting save -> 0 trims; >=8 MiB overwrite, LRU eviction,
        //    and `purge_slot` each trigger exactly 1 trim while preserving surviving entries.
        let mut gdn = GdnPromptEndStore::new(2);
        gdn.save_for_slot(
            0,
            1,
            0xAAA1,
            4096,
            GdnRestQuantMode::ExactFp32,
            vec![0x11u8; sz],
            vec![1.0f32; 64],
            1,
            64,
            Vec::new(),
        );
        gdn.save_for_slot(
            1,
            1,
            0xBBB1,
            4096,
            GdnRestQuantMode::ExactFp32,
            vec![0x22u8; sz],
            vec![2.0f32; 64],
            1,
            64,
            Vec::new(),
        );
        assert_eq!(gdn.heap_trims, 0);
        // Overwrite slot 0 bucket 1 -> destroys 12 MiB -> trim #1
        gdn.save_for_slot(
            0,
            1,
            0xAAA2,
            8192,
            GdnRestQuantMode::ExactFp32,
            vec![0x33u8; sz],
            vec![3.0f32; 64],
            1,
            64,
            Vec::new(),
        );
        assert_eq!(gdn.heap_trims, 1);
        // LRU eviction (slot 2 evicts slot 1) -> destroys 12 MiB -> trim #2
        gdn.save_for_slot(
            2,
            1,
            0xCCC1,
            4096,
            GdnRestQuantMode::ExactFp32,
            vec![0x44u8; sz],
            vec![4.0f32; 64],
            1,
            64,
            Vec::new(),
        );
        assert_eq!(gdn.heap_trims, 2);
        // `purge_slot(0)` destroys 12 MiB -> trim #3, slot 2 remains intact
        assert_eq!(gdn.purge_slot(0), 1);
        assert_eq!(gdn.heap_trims, 3);
        assert_eq!(gdn.len(), 1);
    }

    /// Issue `#1135`: Explicit 3-way verdict separating genuinely observed reclamation from
    /// unobserved allocations (e.g. worker-thread non-`[heap]` arena noise) and retained buffers.
    #[derive(Debug, PartialEq, Eq)]
    enum HeapReclaimVerdict1135 {
        Reclaimed {
            observed_growth_bytes: usize,
            reclaimed_bytes: usize,
        },
        UnobservedAllocation {
            baseline_bytes: usize,
            loaded_bytes: usize,
            min_expected_growth_bytes: usize,
        },
        NotReclaimed {
            loaded_bytes: usize,
            after_bytes: usize,
            min_expected_reclaim_bytes: usize,
        },
    }

    fn classify_heap_reclaim_1135(
        baseline_bytes: usize,
        loaded_bytes: usize,
        after_bytes: usize,
        min_expected_bytes: usize,
    ) -> HeapReclaimVerdict1135 {
        let observed_growth_bytes = loaded_bytes.saturating_sub(baseline_bytes);
        if observed_growth_bytes < min_expected_bytes {
            return HeapReclaimVerdict1135::UnobservedAllocation {
                baseline_bytes,
                loaded_bytes,
                min_expected_growth_bytes: min_expected_bytes,
            };
        }
        let reclaimed_bytes = loaded_bytes.saturating_sub(after_bytes);
        if reclaimed_bytes < min_expected_bytes {
            return HeapReclaimVerdict1135::NotReclaimed {
                loaded_bytes,
                after_bytes,
                min_expected_reclaim_bytes: min_expected_bytes,
            };
        }
        HeapReclaimVerdict1135::Reclaimed {
            observed_growth_bytes,
            reclaimed_bytes,
        }
    }

    #[test]
    fn heap_reclaim_verdict_classifier_distinguishes_unobserved_and_retained_1135() {
        let min_24mib = 24 * 1024 * 1024usize;
        // 1. Unobserved allocation (exact #1135 CI symptom: 364 KiB -> 364 KiB -> 364 KiB or 372 KiB)
        // MUST NOT pass as `Reclaimed`.
        assert_eq!(
            classify_heap_reclaim_1135(364 * 1024, 364 * 1024, 364 * 1024, min_24mib),
            HeapReclaimVerdict1135::UnobservedAllocation {
                baseline_bytes: 364 * 1024,
                loaded_bytes: 364 * 1024,
                min_expected_growth_bytes: min_24mib,
            }
        );
        // 2. Observed 36 MiB allocation, but buffers retained (planted leak mutant) -> `NotReclaimed`.
        assert_eq!(
            classify_heap_reclaim_1135(1024 * 1024, 37 * 1024 * 1024, 37 * 1024 * 1024, min_24mib,),
            HeapReclaimVerdict1135::NotReclaimed {
                loaded_bytes: 37 * 1024 * 1024,
                after_bytes: 37 * 1024 * 1024,
                min_expected_reclaim_bytes: min_24mib,
            }
        );
        // 3. Observed 36 MiB allocation and full 36 MiB reclaimed -> `Reclaimed`.
        assert_eq!(
            classify_heap_reclaim_1135(1024 * 1024, 37 * 1024 * 1024, 1024 * 1024, min_24mib,),
            HeapReclaimVerdict1135::Reclaimed {
                observed_growth_bytes: 36 * 1024 * 1024,
                reclaimed_bytes: 36 * 1024 * 1024,
            }
        );
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn linux_glibc_smaps_heap_rss_reclaimed_after_park_eviction_830() {
        use super::super::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool};

        // Issue `#1135`: Run inside a dedicated single-threaded subprocess pinned to the single
        // glibc `[heap]` `brk` arena (`MALLOC_ARENA_MAX=1`, `MALLOC_MMAP_THRESHOLD_=33554432`,
        // `GLIBC_TUNABLES`) because Rust's `libtest` executes tests on a spawned worker thread
        // whose allocations would otherwise go to an anonymous per-thread `mmap` arena outside `[heap]`.
        if std::env::var_os("TEST_830_GLIBC_HEAP_CHILD").is_none() {
            let exe = std::env::current_exe().expect("current_exe for #1135 child process");
            let out = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "sticky_slot::statetier_nvfp4_tests::linux_glibc_smaps_heap_rss_reclaimed_after_park_eviction_830",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env("TEST_830_GLIBC_HEAP_CHILD", "1")
                .env("MALLOC_ARENA_MAX", "1")
                .env("MALLOC_MMAP_THRESHOLD_", "33554432")
                .env(
                    "GLIBC_TUNABLES",
                    "glibc.malloc.arena_max=1:glibc.malloc.mmap_threshold=33554432",
                )
                .output()
                .expect("spawn dedicated #1135 RSS measurement child process");
            assert!(
                out.status.success(),
                "dedicated #1135 child process failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            return;
        }

        let _ = crate::host_ram::release_free_heap_if_linux();
        let rss_baseline = crate::host_ram::probe_proc_self_heap_rss_bytes()
            .expect("Linux /proc/self/smaps [heap] RSS must be readable in child process");

        let sz = 12 * 1024 * 1024usize;
        let min_observed_bytes = 24 * 1024 * 1024usize;
        let mut pool = PromptParkPool::new(40 * 1024 * 1024);
        for tag in 1u8..=3u8 {
            let toks = vec![tag as u32, tag as u32 + 100];
            let key = PromptParkKey::from_tokens("m830_linux", "nvfp4", &toks);
            let mut kv = vec![tag; sz];
            for i in (0..kv.len()).step_by(4096) {
                kv[i] = tag.wrapping_add((i >> 12) as u8);
            }
            assert!(pool.park(
                key,
                toks,
                ParkedPromptSnapshot {
                    kv_bytes: kv,
                    recurrent_bytes: Vec::new(),
                }
            ));
        }
        // Keep a live top-of-heap sentinel so `sbrk` cannot shrink on `drop` without `malloc_trim(0)`.
        let top_sentinel = vec![0xEEu8; 4096];
        std::hint::black_box(&top_sentinel);
        let rss_loaded = crate::host_ram::probe_proc_self_heap_rss_bytes()
            .expect("Linux /proc/self/smaps [heap] RSS after 36 MiB park");

        // Planted retention check (#1135): before `pool.clear()`, holding the 36 MiB buffers MUST
        // register as `NotReclaimed` (proving BOTH >= 24 MiB growth was observed in `[heap]` AND
        // a leak/retention mutant cannot pass!).
        let retained_verdict =
            classify_heap_reclaim_1135(rss_baseline, rss_loaded, rss_loaded, min_observed_bytes);
        assert!(
            matches!(retained_verdict, HeapReclaimVerdict1135::NotReclaimed { .. }),
            "expected observed >= 24 MiB [heap] growth (NotReclaimed before clear), got {retained_verdict:?} (baseline={rss_baseline}, loaded={rss_loaded})"
        );

        // Now clear the pool and verify `malloc_trim(0)` strictly reclaims >= 24 MiB from `[heap]`.
        pool.clear();
        assert_eq!(pool.heap_trims, 1);
        std::hint::black_box(&top_sentinel);
        let rss_after_clear = crate::host_ram::probe_proc_self_heap_rss_bytes()
            .expect("Linux /proc/self/smaps [heap] RSS after clear()");
        let verdict = classify_heap_reclaim_1135(
            rss_baseline,
            rss_loaded,
            rss_after_clear,
            min_observed_bytes,
        );
        assert!(
            matches!(verdict, HeapReclaimVerdict1135::Reclaimed { .. }),
            "expected [heap] RSS reclaim >= 24 MiB after clear()+malloc_trim(0), got {verdict:?} (baseline={rss_baseline}, loaded={rss_loaded}, after={rss_after_clear})"
        );
    }

    #[test]
    fn superseded_tail_snapshot_reclaim_preserves_unrelated_session_966() {
        use super::super::{
            is_superseded_tail_snapshot_966, ParkedPromptSnapshot, PromptParkKey, PromptParkPool,
        };
        let mk_snap = |tag: u8| ParkedPromptSnapshot {
            kv_bytes: vec![tag; 1024],
            recurrent_bytes: vec![tag; 256],
        };
        // Budget fits strictly 2 snapshots (2 * 1280 = 2560 B).
        let mut pool = PromptParkPool::new(2 * 1280);

        // Session A Turn 1 (100 tokens: 20-tok shared system prompt + 70-tok history + 10-tok tail).
        let sys: Vec<u32> = (1..=20).collect();
        let mut turn1_a = sys.clone();
        turn1_a.extend(100..170);
        turn1_a.extend(900..910);
        let key1_a = PromptParkKey::from_tokens("q4", "int8", &turn1_a);
        assert!(pool.park(key1_a.clone(), turn1_a.clone(), mk_snap(1)));

        // Unrelated Session B (100 tokens: shares ONLY the 20-tok system prompt -> 80% tail diff > 25%).
        let mut sess_b = sys.clone();
        sess_b.extend(2000..2080);
        let key_b = PromptParkKey::from_tokens("q4", "int8", &sess_b);
        assert!(pool.park(key_b.clone(), sess_b.clone(), mk_snap(2)));

        // Non-clobber check: Session B diverges by 80% > 25% -> MUST NOT be superseded even with ckpt at 20.
        assert!(!is_superseded_tail_snapshot_966(
            &key_b, &sess_b, &key1_a, &turn1_a, 20, true
        ));

        // Session A Turn 2 rewrites last 10% (10 tokens <= 25%) and appends 20 new tokens,
        // holding a valid shared checkpoint at pos=90 (<= lcp=90).
        let mut turn2_a = sys.clone();
        turn2_a.extend(100..170);
        turn2_a.extend(950..980);
        let key2_a = PromptParkKey::from_tokens("q4", "int8", &turn2_a);
        assert!(pool.park_with_checkpoints(key2_a, turn2_a.clone(), mk_snap(3), &[90]));

        // Turn 1 of Session A must be reclaimed, unrelated Session B must remain intact (0 LRU evictions)!
        assert_eq!(pool.superseded_drops, 1);
        assert_eq!(pool.evictions, 0);
        assert_eq!(pool.len(), 2);
        assert!(pool.used_bytes() <= pool.budget_bytes());

        // Session B still hits 100% prefix restore!
        let mut query_b = sess_b.clone();
        query_b.push(9999);
        let hit_b = pool
            .restore_longest_prefix("q4", "int8", &query_b)
            .expect("unrelated Session B must not be evicted by Session A tail rewrite");
        assert_eq!(hit_b.tokens, sess_b);

        // Turn 3 extending Turn 2 hits Turn 2 directly!
        let mut query_a3 = turn2_a.clone();
        query_a3.push(8888);
        let hit_a = pool
            .restore_longest_prefix("q4", "int8", &query_a3)
            .expect("Session A Turn 2 must be parked");
        assert_eq!(hit_a.tokens, turn2_a);
    }

    #[test]
    fn red_green_1023_pre_tool_call_anchor_survives_same_bucket_and_long_tool_chain() {
        use super::super::{prefix_token_hash, StickySlotTable};
        use crate::generated_low_ir::{
            gdn_ckpt_can_overwrite_1023_ir, gdn_ckpt_should_mark_anchor_1023_ir,
            gdn_ckpt_victim_better_1023_ir,
        };

        let mut table = StickySlotTable::new(2);
        let mut store = GdnPromptEndStore::new(8);

        // 1. Same-512-token-bucket protection:
        //    Turn 0 (cold -> is_anchor=true) at pos = 17,000 (bucket 33).
        let anchor_prompt: Vec<u32> = (1..=17_000u32).collect();
        let acq0 = table.acquire(&anchor_prompt).unwrap();
        let slot = acq0.slot_id;
        assert!(gdn_ckpt_should_mark_anchor_1023_ir(false));
        store.save_for_slot_with_anchor(
            slot,
            anchor_prompt.len() / 512,
            prefix_token_hash(&anchor_prompt),
            anchor_prompt.len(),
            GdnRestQuantMode::ExactFp32,
            vec![1u8; 16],
            vec![1.0f32; 4],
            1,
            4,
            Vec::new(),
            true,
        );
        let mut cur_hist = anchor_prompt.clone();
        cur_hist.extend(100_000..100_050u32);
        table.release_cached(slot, cur_hist.clone());

        // Tool turn 1 (+200 tokens -> pos = 17,200, STILL bucket 33, strict continuation -> is_anchor=false!)
        let mut tool1 = cur_hist.clone();
        tool1.extend(100_050..100_200u32);
        let acq1 = table.acquire(&tool1).unwrap();
        assert_eq!(acq1.reuse_len, cur_hist.len());
        assert!(!gdn_ckpt_should_mark_anchor_1023_ir(true));
        store.save_for_slot_with_anchor(
            slot,
            tool1.len() / 512,
            prefix_token_hash(&tool1),
            tool1.len(),
            GdnRestQuantMode::ExactFp32,
            vec![2u8; 16],
            vec![2.0f32; 4],
            1,
            4,
            Vec::new(),
            false,
        );
        cur_hist = tool1;
        cur_hist.extend(100_200..100_250u32);
        table.release_cached(slot, cur_hist.clone());

        // User turn stripping `<think>` back to anchor_prompt (pos = 17,000) MUST still hit!
        let mut next_user = anchor_prompt.clone();
        next_user.extend(900_000..900_020u32);
        let (hit_slot, hit_pos) = {
            let (s, ckpt) = table
                .find_and_acquire_checkpoint_slot(&next_user, &mut store)
                .expect("same-bucket tool turn must not clobber pre-tool-call anchor at 17,000");
            assert!(ckpt.is_anchor);
            (s, ckpt.prompt_end_pos)
        };
        assert_eq!(hit_slot, slot);
        assert_eq!(hit_pos, 17_000);
        table.release_cached(hit_slot, cur_hist.clone());

        // 2. 12 consecutive tool-call turns (> max_entries = 8) across distinct 512-token buckets:
        //    anchor at 17,000 MUST survive non-anchor-first LRU eviction!
        for step in 2..=13usize {
            let mut t_prompt = cur_hist.clone();
            let base = 200_000u32 + (step as u32) * 1000;
            t_prompt.extend(base..(base + 600));
            let acq = table.acquire(&t_prompt).unwrap();
            assert_eq!(acq.slot_id, slot);
            assert_eq!(acq.reuse_len, cur_hist.len());
            store.save_for_slot_with_anchor(
                slot,
                t_prompt.len() / 512,
                prefix_token_hash(&t_prompt),
                t_prompt.len(),
                GdnRestQuantMode::ExactFp32,
                vec![step as u8; 16],
                vec![step as f32; 4],
                1,
                4,
                Vec::new(),
                false,
            );
            cur_hist = t_prompt;
            cur_hist.push(base + 999);
            table.release_cached(slot, cur_hist.clone());
        }
        assert!(store.len() <= store.max_entries());

        // Post-tool-chain user turn stripping `<think>` back to 17,000 MUST still hit anchor!
        let (hit_slot2, hit_pos2) = {
            let (s, ckpt) = table
                .find_and_acquire_checkpoint_slot(&next_user, &mut store)
                .expect("12+ tool-call turns must not evict Turn-0 pre-tool-call anchor");
            assert!(ckpt.is_anchor);
            (s, ckpt.prompt_end_pos)
        };
        assert_eq!(hit_slot2, slot);
        assert_eq!(hit_pos2, 17_000);

        // 3. Lean LowRustIR contract & all-anchors fallback check:
        assert!(!gdn_ckpt_can_overwrite_1023_ir(
            true, true, false, true, false
        ));
        assert!(gdn_ckpt_can_overwrite_1023_ir(
            true, true, true, true, false
        ));
        assert!(gdn_ckpt_can_overwrite_1023_ir(
            true, true, false, false, false
        ));
        assert!(gdn_ckpt_can_overwrite_1023_ir(
            true, true, false, true, true
        ));
        assert!(gdn_ckpt_victim_better_1023_ir(false, true, 999, 1));
        assert!(!gdn_ckpt_victim_better_1023_ir(true, false, 1, 999));
        assert!(gdn_ckpt_victim_better_1023_ir(true, true, 1, 2));
        assert!(!gdn_ckpt_victim_better_1023_ir(true, true, 2, 1));

        // All-anchors fallback (capacity = 2, 3 distinct slots all anchors -> evicts oldest anchor)
        let mut tiny = GdnPromptEndStore::new(2);
        for s_id in 0..3usize {
            let p: Vec<u32> = (1..=(600 + s_id as u32)).collect();
            tiny.save_for_slot_with_anchor(
                s_id,
                p.len() / 512,
                prefix_token_hash(&p),
                p.len(),
                GdnRestQuantMode::ExactFp32,
                vec![0u8; 8],
                vec![0.0f32; 2],
                1,
                2,
                Vec::new(),
                true,
            );
        }
        assert_eq!(tiny.len(), 2);
        let probe: Vec<u32> = (1..=610u32).collect();
        assert!(tiny.get_for_slot(0, &probe, 600).is_none());
        assert!(tiny.get_for_slot(1, &probe, 601).is_some());
        assert!(tiny.get_for_slot(2, &probe, 602).is_some());
    }

    #[test]
    fn red_green_1045_two_stage_bimodal_plan_and_wait_guard() {
        use super::super::plan_two_stage_single_flight_1045;
        use crate::generated_low_ir::{
            can_enable_two_stage_single_flight_1045_ir, should_keep_waiting_stage2_1045_ir,
        };

        // 1. Concrete C=8 bimodal workload from #1045: 7 long (32768+128), 1 short (4096+128).
        // Regardless of arrival position of the short follower in the same admission round,
        // planner returns Some((4096, 32768)), cutting total prefill 205,824 -> 33,792 (-83.58%).
        for short_idx in 0..7usize {
            let mut entries = vec![(32_896usize, 32_768usize); 7];
            entries[short_idx] = (4_224, 4_096);
            assert_eq!(
                plan_two_stage_single_flight_1045(32_896, &entries, 18_432, 4_096, true),
                Some((4_096, 32_768)),
                "short_idx={short_idx} must plan bimodal (4096, 32768)"
            );
        }

        // 2. Concrete C=16 bimodal (15 long, 1 short).
        let mut c16 = vec![(32_896usize, 32_768usize); 15];
        c16[0] = (4_224, 4_096);
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &c16, 18_432, 4_096, true),
            Some((4_096, 32_768))
        );

        // 3. Unaligned bimodal (4109 vs 32805) snaps via #1058 to 0-ULP (4096, 32768).
        let unaligned = vec![
            (4_237, 4_109),
            (32_933, 32_805),
            (32_933, 32_805),
            (32_933, 32_805),
        ];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_933, &unaligned, 18_432, 4_096, true),
            Some((4_096, 32_768))
        );

        // 4. Rejects uniform (1 depth), trimodal (3 depths), <2 deep followers, narrow gap,
        //    non-ExactFp32, or disabled (min_gap == 0).
        let uniform = vec![(32_896, 32_768); 7];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &uniform, 18_432, 4_096, true),
            None
        );
        let trimodal = vec![
            (4_224, 4_096),
            (16_512, 16_384),
            (32_896, 32_768),
            (32_896, 32_768),
        ];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &trimodal, 18_432, 4_096, true),
            None
        );
        let one_deep = vec![(4_224, 4_096), (4_224, 4_096), (32_896, 32_768)];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &one_deep, 18_432, 4_096, true),
            None
        );
        let narrow_gap = vec![(4_224, 4_096), (8_000, 7_872), (8_000, 7_872)];
        assert_eq!(
            plan_two_stage_single_flight_1045(8_000, &narrow_gap, 18_432, 4_096, true),
            None
        );
        let bimodal_ok = vec![(4_224, 4_096), (32_896, 32_768), (32_896, 32_768)];
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &bimodal_ok, 18_432, 4_096, false),
            None
        );
        assert_eq!(
            plan_two_stage_single_flight_1045(32_896, &bimodal_ok, 18_432, 0, true),
            None
        );

        // 5. Lean LowRustIR wait guard: holds ONLY while same gen, armed, exact match, not cancelled,
        //    not stage2_done, and cursor < k2 < lens; wakes immediately on every hazard!
        assert!(can_enable_two_stage_single_flight_1045_ir(
            32_896, 4_096, 32_768, 2, 6, 4_096, true, true, true
        ));
        assert!(should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, true, true, false, false
        ));
        // Leader generation changed (slot reused by another request) -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 8, 7, true, true, false, false
        ));
        // Stage 2 disarmed (save succeeded OR save failed) -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, false, true, false, false
        ));
        // Prefix mismatch -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, true, false, false, false
        ));
        // Leader cancelled -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, true, true, true, false
        ));
        // Already waited once (stage2_done = true) -> zero re-wait!
        assert!(!should_keep_waiting_stage2_1045_ir(
            4_096, 32_768, 32_896, 32_896, 7, 7, true, true, false, true
        ));
        // Cursor reached k2 -> immediate wake!
        assert!(!should_keep_waiting_stage2_1045_ir(
            32_768, 32_768, 32_896, 32_896, 7, 7, true, true, false, false
        ));
    }

    /// Issue `#1075` Red→Green exhaustive CPU verification:
    /// 1. All `8! = 40,320` permutations of `C=8` bimodal (`1×4K+128` vs `7×32K+128`):
    ///    exactly `5,040` short-first permutations swap -> `40,320/40,320` achieve `33,792` rows.
    /// 2. All `8! = 40,320` permutations of adversarial long-tail shallow branch (`4K+30K = 34,096`
    ///    vs `7×32K+128`): simple length-sort keeps the `34,096`-tok shallow branch at head,
    ///    whereas `#1075` swaps all `5,040` head-shallow orders (`235,696 -> 63,664` rows).
    /// 3. Negative guards: narrow gap (`4096/6144`), unaligned `max_b = 18,431`, `C = 3` (all `3! = 6`),
    ///    `free_slots < C`, `is_exact_fp32 = false`, and `min_gap = 0` all produce `0` swaps.
    #[test]
    fn red_green_1075_bimodal_leader_swap_all_40320_perms_and_counterexample() {
        use super::super::{
            plan_two_stage_single_flight_1045, select_single_flight_shared_pos_group_1058,
            should_swap_cold_bimodal_leader_1075, StickySlotTable,
        };

        fn next_perm(a: &mut [usize]) -> bool {
            let n = a.len();
            if n < 2 {
                return false;
            }
            let mut i = n - 2;
            while a[i] >= a[i + 1] {
                if i == 0 {
                    return false;
                }
                i -= 1;
            }
            let mut j = n - 1;
            while a[j] <= a[i] {
                j -= 1;
            }
            a.swap(i, j);
            a[i + 1..].reverse();
            true
        }

        let simulate_prefill_rows = |order: &[&[u32]], max_b: usize, min_gap: usize| -> usize {
            let leader = order[0];
            let entries: Vec<(usize, usize)> = order[1..]
                .iter()
                .map(|&p| {
                    let ms = leader
                        .len()
                        .saturating_sub(1)
                        .min(p.len().saturating_sub(1));
                    (
                        p.len(),
                        StickySlotTable::common_prefix_len(leader, p).min(ms),
                    )
                })
                .collect();
            if let Some((k1, k2)) =
                plan_two_stage_single_flight_1045(leader.len(), &entries, max_b, min_gap, true)
            {
                let mut rows = leader.len();
                for (&p, &(_, lcp)) in order[1..].iter().zip(entries.iter()) {
                    let reuse = if lcp >= k2
                        && p.len() > k2
                        && leader.len() > k2
                        && leader[..k2] == p[..k2]
                    {
                        k2
                    } else {
                        k1
                    };
                    rows += p.len() - reuse;
                }
                rows
            } else {
                let lens: Vec<usize> = entries.iter().map(|&(l, _)| l).collect();
                let min_lcp = entries.iter().map(|&(_, lcp)| lcp).min().unwrap_or(0);
                let k1 = select_single_flight_shared_pos_group_1058(
                    leader.len(),
                    &lens,
                    min_lcp,
                    max_b,
                    true,
                );
                let mut rows = leader.len();
                for &p in &order[1..] {
                    rows += p.len() - k1;
                }
                rows
            }
        };

        let p_long: Vec<u32> = (0..32_768usize)
            .map(|i| 1000 + (i as u32 % 30_000))
            .collect();
        let mk_tail = |len: usize, off: usize| -> Vec<u32> {
            (0..len)
                .map(|i| 1000 + ((i + off) as u32 % 30_000))
                .collect()
        };

        // 1. Standard C=8 bimodal (4096+128 vs 7x 32768+128) across all 8! = 40,320 permutations.
        let mut std_prompts: Vec<Vec<u32>> = Vec::with_capacity(8);
        {
            let mut short = p_long[..4_096].to_vec();
            short.extend_from_slice(&mk_tail(128, 888));
            std_prompts.push(short);
            for k in 0..7usize {
                let mut long = p_long.clone();
                long.extend_from_slice(&mk_tail(128, 555 + k * 13));
                std_prompts.push(long);
            }
        }
        let mut perm: Vec<usize> = (0..8).collect();
        let mut total_perms = 0usize;
        let mut swaps = 0usize;
        let mut ref_buf: Vec<&[u32]> = Vec::with_capacity(8);
        loop {
            total_perms += 1;
            ref_buf.clear();
            for &idx in &perm {
                ref_buf.push(std_prompts[idx].as_slice());
            }
            let swapped = should_swap_cold_bimodal_leader_1075(&ref_buf, 8, 18_432, 4_096, true);
            assert_eq!(
                swapped,
                perm[0] == 0,
                "must swap iff short branch is at head"
            );
            if swapped {
                swaps += 1;
                assert_eq!(simulate_prefill_rows(&ref_buf, 18_432, 4_096), 205_824);
                ref_buf.swap(0, 1);
            }
            assert_eq!(simulate_prefill_rows(&ref_buf, 18_432, 4_096), 33_792);
            if !next_perm(&mut perm) {
                break;
            }
        }
        assert_eq!(total_perms, 40_320);
        assert_eq!(swaps, 5_040);

        // 2. Adversarial long-tail shallow branch (4096+30000 = 34,096 tok > 32,896 tok):
        //    length-sort fails, `#1075` swaps all 5,040 shallow-head permutations (235,696 -> 63,664).
        let mut adv_prompts = std_prompts.clone();
        {
            let mut shallow_longest = p_long[..4_096].to_vec();
            shallow_longest.extend_from_slice(&mk_tail(30_000, 888));
            assert_eq!(shallow_longest.len(), 34_096);
            adv_prompts[0] = shallow_longest;
        }
        let mut perm_adv: Vec<usize> = (0..8).collect();
        let mut swaps_adv = 0usize;
        loop {
            ref_buf.clear();
            for &idx in &perm_adv {
                ref_buf.push(adv_prompts[idx].as_slice());
            }
            let swapped = should_swap_cold_bimodal_leader_1075(&ref_buf, 8, 18_432, 4_096, true);
            assert_eq!(swapped, perm_adv[0] == 0);
            if swapped {
                swaps_adv += 1;
                assert_eq!(simulate_prefill_rows(&ref_buf, 18_432, 4_096), 235_696);
                ref_buf.swap(0, 1);
            }
            assert_eq!(simulate_prefill_rows(&ref_buf, 18_432, 4_096), 63_664);
            if !next_perm(&mut perm_adv) {
                break;
            }
        }
        assert_eq!(swaps_adv, 5_040);

        // 3. Narrow gap (4096 vs 6144 -> gap 2048 < 4096) & unaligned max_b=18,431: 0/40,320 swaps.
        let mut narrow_prompts: Vec<Vec<u32>> = Vec::with_capacity(8);
        {
            let mut s = p_long[..4_096].to_vec();
            s.extend_from_slice(&mk_tail(128, 888));
            narrow_prompts.push(s);
            for k in 0..7usize {
                let mut l = p_long[..6_144].to_vec();
                l.extend_from_slice(&mk_tail(128, 555 + k * 13));
                narrow_prompts.push(l);
            }
        }
        let mut perm_neg: Vec<usize> = (0..8).collect();
        loop {
            ref_buf.clear();
            for &idx in &perm_neg {
                ref_buf.push(narrow_prompts[idx].as_slice());
            }
            assert!(!should_swap_cold_bimodal_leader_1075(
                &ref_buf, 8, 18_432, 4_096, true
            ));
            ref_buf.clear();
            for &idx in &perm_neg {
                ref_buf.push(std_prompts[idx].as_slice());
            }
            assert!(!should_swap_cold_bimodal_leader_1075(
                &ref_buf, 8, 18_431, 4_096, true
            ));
            if !next_perm(&mut perm_neg) {
                break;
            }
        }

        // 4. C=3 (all 6 perms), free_slots < C, non-FP32, min_gap=0, and StickySlotTable::free_slot_count.
        let mut perm3: Vec<usize> = (0..3).collect();
        loop {
            let p3 = [
                std_prompts[perm3[0]].as_slice(),
                std_prompts[perm3[1]].as_slice(),
                std_prompts[perm3[2]].as_slice(),
            ];
            assert!(!should_swap_cold_bimodal_leader_1075(
                &p3, 8, 18_432, 4_096, true
            ));
            if !next_perm(&mut perm3) {
                break;
            }
        }
        let short_first_refs: Vec<&[u32]> = std_prompts.iter().map(|v| v.as_slice()).collect();
        assert!(!should_swap_cold_bimodal_leader_1075(
            &short_first_refs,
            7,
            18_432,
            4_096,
            true
        ));
        assert!(!should_swap_cold_bimodal_leader_1075(
            &short_first_refs,
            8,
            18_432,
            4_096,
            false
        ));
        assert!(!should_swap_cold_bimodal_leader_1075(
            &short_first_refs,
            8,
            18_432,
            0,
            true
        ));
        let mut tbl = StickySlotTable::new(4);
        assert_eq!(tbl.free_slot_count(), 4);
        let acq = tbl.acquire(&std_prompts[0]).unwrap();
        assert_eq!(tbl.free_slot_count(), 3);
        tbl.release_cached(acq.slot_id, std_prompts[0].clone());
        assert_eq!(tbl.free_slot_count(), 3);
        assert!(tbl.has_available());
    }

    #[test]
    fn red_green_1094_gdn_save_exact_key_priority_over_same_bucket_both_orders() {
        use super::super::{prefix_token_hash, GdnCheckpointRole};
        let tokens: Vec<u32> = (1..=17_000u32).collect();
        let pos_a = 16_448usize;
        let pos_b = 16_384usize;
        let hash_a = prefix_token_hash(&tokens[..pos_a]);
        let hash_b = prefix_token_hash(&tokens[..pos_b]);
        assert_ne!(hash_a, hash_b);

        let bucket_32 = pos_a / 512;
        assert_eq!(bucket_32, 32);
        assert_eq!(pos_b / 512, 32);
        let front_bucket_b = bucket_32 | (1usize << (usize::BITS - 1));

        for order in ["A_B_Bprime", "B_A_Bprime"] {
            let mut store = GdnPromptEndStore::new(8);
            let save_a = |st: &mut GdnPromptEndStore| {
                st.save_for_slot_with_role(
                    0,
                    bucket_32,
                    hash_a,
                    pos_a,
                    GdnRestQuantMode::ExactFp32,
                    vec![0xAA; 16],
                    vec![1.0],
                    1,
                    1,
                    Vec::new(),
                    GdnCheckpointRole::TurnEnd,
                );
            };
            let save_b = |st: &mut GdnPromptEndStore| {
                st.save_for_slot_with_role(
                    0,
                    front_bucket_b,
                    hash_b,
                    pos_b,
                    GdnRestQuantMode::ExactFp32,
                    vec![0xBB; 16],
                    vec![2.0],
                    1,
                    1,
                    Vec::new(),
                    GdnCheckpointRole::FrontInteriorAnchor,
                );
            };
            if order == "A_B_Bprime" {
                save_a(&mut store);
                save_b(&mut store);
            } else {
                save_b(&mut store);
                save_a(&mut store);
            }
            // Re-save B' with same (slot=0, pos=16384, hash=hash_b) as TurnEnd in bucket 32:
            store.save_for_slot_with_role(
                0,
                bucket_32,
                hash_b,
                pos_b,
                GdnRestQuantMode::ExactFp32,
                vec![0xCC; 16],
                vec![3.0],
                1,
                1,
                Vec::new(),
                GdnCheckpointRole::TurnEnd,
            );

            assert_eq!(store.len(), 2, "{order}: expected 2 unique checkpoints");
            let mut lens = store.checkpoint_lens_for_slot(0, &tokens);
            lens.sort_unstable();
            assert_eq!(
                lens,
                vec![pos_b, pos_a],
                "{order}: both A (16448) and B (16384) must survive without duplicates"
            );

            let got_b = store
                .get_for_slot_by_hash(0, hash_b, pos_b)
                .expect("B must exist");
            assert_eq!(
                got_b.role(),
                GdnCheckpointRole::FrontInteriorAnchor,
                "{order}: B must retain FrontInteriorAnchor role after TurnEnd exact-key re-save"
            );
            assert_eq!(
                got_b.turn_bucket, front_bucket_b,
                "{order}: B must retain its FrontInteriorAnchor high-bit bucket"
            );
            assert_eq!(
                got_b.ssm_blob,
                vec![0xCC; 16],
                "{order}: B payload must be refreshed in place"
            );

            let got_a = store
                .get_for_slot_by_hash(0, hash_a, pos_a)
                .expect("A must survive untouched");
            assert_eq!(got_a.role(), GdnCheckpointRole::TurnEnd);
            assert_eq!(got_a.ssm_blob, vec![0xAA; 16]);
        }
    }

    #[test]
    fn red_green_1098_ram_pre_take_guard_6048_matrix_and_invariants() {
        use super::super::{ParkedPromptSnapshot, PromptParkKey, PromptParkPool, TokenByteDecoder};
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_take_parked_ram_entry_1098_ir,
        };

        // 1. Exhaustive 6,048-case matrix from Issue #1098:
        //    K in {16384,18432,32768,62464,65536,65600}, max_b in {4096,8192,18432,32768},
        //    first_add in 1..=63, second_add in {64,128,192,256}.
        let mut reject_then_accept = 0usize;
        let mut accept_first = 0usize;
        let mut total = 0usize;
        for &k in &[16_384u64, 18_432, 32_768, 62_464, 65_536, 65_600] {
            for &max_b in &[4_096u64, 8_192, 18_432, 32_768] {
                for first_add in 1u64..=63 {
                    for &second_add in &[64u64, 128, 192, 256] {
                        total += 1;
                        let ok1 = should_take_parked_ram_entry_1098_ir(
                            true,
                            true,
                            true,
                            true,
                            can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                k + first_add,
                                k,
                                max_b,
                                true,
                                false,
                            ),
                        );
                        let ok2 = should_take_parked_ram_entry_1098_ir(
                            true,
                            true,
                            true,
                            true,
                            can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                                k + second_add,
                                k,
                                max_b,
                                true,
                                false,
                            ),
                        );
                        assert!(
                            ok2,
                            "second_add={second_add} must be eligible for k={k}, max_b={max_b}"
                        );
                        if ok1 {
                            accept_first += 1;
                        } else {
                            reject_then_accept += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(total, 6_048);
        assert_eq!(reject_then_accept, 1_932);
        assert_eq!(accept_first, 4_116);

        // 2. Exact rejection state invariance & revisit recovery (exact ID + spare + LRU order).
        let snap = |sz: usize| ParkedPromptSnapshot {
            kv_bytes: vec![0xAA; sz],
            recurrent_bytes: vec![0xBB; 64],
        };
        let mut pool = PromptParkPool::new(8192);
        let p_toks: Vec<u32> = (1..=65_536u32).collect();
        let q_toks: Vec<u32> = (200_000..202_048u32).collect();
        let key_p = PromptParkKey::from_tokens_with_loop("q4", "fp16", &p_toks, "", 1);
        let key_q = PromptParkKey::from_tokens_with_loop("q4", "fp16", &q_toks, "", 1);
        assert!(pool.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(1024),
            &[],
            true,
            true,
        ));
        assert!(pool.park_with_checkpoints_and_provenance(
            key_q.clone(),
            q_toks.clone(),
            snap(1024),
            &[],
            true,
            true,
        ));
        pool.recycle_kv_buf(Vec::with_capacity(512));

        let used_before = pool.used_bytes();
        let spare_before = pool.spare_kv_bytes();
        let order_before: Vec<(usize, u64)> = pool
            .entries
            .iter()
            .map(|e| (e.tokens.len(), e.last_used))
            .collect();

        let mut p_plus_16 = p_toks.clone();
        p_plus_16.extend(900_000..900_016u32);
        let max_b = 18_432u64;
        let rej = pool.take_longest_prefix_respelled_matching_if(
            "q4",
            "fp16",
            Some(1),
            &p_plus_16,
            None,
            |e, eff_len| {
                should_take_parked_ram_entry_1098_ir(
                    e.pure_prefill_verified,
                    e.gdn_exact_fp32,
                    true,
                    true,
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        e.tokens.len() as u64,
                        max_b,
                        true,
                        !e.pure_prefill_verified,
                    ),
                )
            },
        );
        assert!(rej.is_none(), "P+16 must be rejected before swap_remove");
        assert_eq!(pool.pre_take_rejects_1098, 1);
        assert_eq!(pool.restores, 0, "restores must stay 0 on pre-take reject");
        assert_eq!(pool.used_bytes(), used_before);
        assert_eq!(pool.spare_kv_bytes(), spare_before);
        let order_after: Vec<(usize, u64)> = pool
            .entries
            .iter()
            .map(|e| (e.tokens.len(), e.last_used))
            .collect();
        assert_eq!(
            order_after, order_before,
            "entries order & LRU must be invariant"
        );

        // Now P+128 must succeed and pop P cleanly!
        let mut p_plus_128 = p_toks.clone();
        p_plus_128.extend(910_000..910_128u32);
        let hit = pool.take_longest_prefix_respelled_matching_if(
            "q4",
            "fp16",
            Some(1),
            &p_plus_128,
            None,
            |e, eff_len| {
                should_take_parked_ram_entry_1098_ir(
                    e.pure_prefill_verified,
                    e.gdn_exact_fp32,
                    true,
                    true,
                    can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                        eff_len as u64,
                        e.tokens.len() as u64,
                        max_b,
                        true,
                        !e.pure_prefill_verified,
                    ),
                )
            },
        );
        let (entry, eff) = hit.expect("P+128 must recover preserved P");
        assert_eq!(entry.tokens.len(), 65_536);
        assert!(eff.is_none());
        assert_eq!(pool.restores, 1);
        assert_eq!(pool.pre_take_rejects_1098, 1);
        assert_eq!(pool.len(), 1);

        // 3. BPE respelling path: computes eff_len = held_len + (prompt.len - prompt_end) BEFORE pop!
        struct TinyDec;
        impl TokenByteDecoder for TinyDec {
            fn token_bytes(&self, id: u32) -> &[u8] {
                match id {
                    1 => b"a",
                    2 => b"b",
                    3 => b"ab",
                    _ => b"x",
                }
            }
            fn is_special_token(&self, _id: u32) -> bool {
                false
            }
        }
        let mut rp = PromptParkPool::new(4096);
        let mut held = vec![1u32; 65_534];
        held.push(1);
        held.push(2); // ends with "a","b" (len = 65_536)
        let key_r = PromptParkKey::from_tokens_with_loop("q4", "fp16", &held, "", 1);
        assert!(rp.park_with_checkpoints_and_provenance(
            key_r,
            held.clone(),
            snap(512),
            &[],
            true,
            true,
        ));
        // Respelled prompt merges trailing (1,2) -> (3) ("ab"), plus 16 new tokens -> eff_len = 65536 + 16 -> REJECT!
        let mut resp_short = vec![1u32; 65_534];
        resp_short.push(3);
        resp_short.extend(std::iter::repeat_n(99u32, 16));
        assert!(rp
            .take_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &resp_short,
                Some(&TinyDec),
                |e, eff_len| {
                    assert_eq!(eff_len, 65_536 + 16);
                    should_take_parked_ram_entry_1098_ir(
                        e.pure_prefill_verified,
                        e.gdn_exact_fp32,
                        true,
                        true,
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            e.tokens.len() as u64,
                            max_b,
                            true,
                            !e.pure_prefill_verified,
                        ),
                    )
                },
            )
            .is_none());
        assert_eq!(rp.len(), 1);
        assert_eq!(rp.restores, 0);
        assert_eq!(rp.pre_take_rejects_1098, 1);

        // Respelled prompt with 32 new tokens -> eff_len = 65536 + 32 -> ACCEPT!
        let mut resp_ok = vec![1u32; 65_534];
        resp_ok.push(3);
        resp_ok.extend(std::iter::repeat_n(99u32, 32));
        let (re, re_eff) = rp
            .take_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &resp_ok,
                Some(&TinyDec),
                |e, eff_len| {
                    assert_eq!(eff_len, 65_536 + 32);
                    should_take_parked_ram_entry_1098_ir(
                        e.pure_prefill_verified,
                        e.gdn_exact_fp32,
                        true,
                        true,
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            e.tokens.len() as u64,
                            max_b,
                            true,
                            !e.pure_prefill_verified,
                        ),
                    )
                },
            )
            .expect("respelled +32 must restore preserved entry");
        assert_eq!(re.tokens.len(), 65_536);
        assert_eq!(re_eff.unwrap().len(), 65_536 + 32);
        assert_eq!(rp.restores, 1);

        // 4. Provenance discipline: legacy `park()` (unknown), decode-mixed, and RestingInt8 rejected.
        for (pure, fp32, label) in [
            (false, true, "decode_mixed"),
            (true, false, "resting_int8"),
            (false, false, "legacy_unknown"),
        ] {
            let mut bad_pool = PromptParkPool::new(4096);
            assert!(bad_pool.park_with_checkpoints_and_provenance(
                key_p.clone(),
                p_toks.clone(),
                snap(512),
                &[],
                pure,
                fp32,
            ));
            let res = bad_pool.take_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &p_plus_128,
                None,
                |e, eff_len| {
                    should_take_parked_ram_entry_1098_ir(
                        e.pure_prefill_verified,
                        e.gdn_exact_fp32,
                        true,
                        true,
                        can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                            eff_len as u64,
                            e.tokens.len() as u64,
                            max_b,
                            true,
                            !e.pure_prefill_verified,
                        ),
                    )
                },
            );
            assert!(res.is_none(), "{label} entry must never be salvaged");
            assert_eq!(bad_pool.restores, 0);
        }

        // 5. Tight-budget #728 preservation + normal LRU eviction when preserved entry exceeds budget.
        let mut tight = PromptParkPool::new(1500); // each snap(1024) = 1088 B: 1088 <= 1500 < 2176
        assert!(tight.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(1024),
            &[],
            true,
            true,
        ));
        // Reject P+16 -> P stays; then park Q (1088 B) -> normal LRU evicts P!
        assert!(tight
            .take_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                |e, eff_len| can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                    eff_len as u64,
                    e.tokens.len() as u64,
                    max_b,
                    e.gdn_exact_fp32,
                    !e.pure_prefill_verified,
                ),
            )
            .is_none());
        assert!(tight.park_with_checkpoints_and_provenance(
            key_q,
            q_toks,
            snap(1024),
            &[],
            true,
            true,
        ));
        assert_eq!(
            tight.evictions, 1,
            "preserved entry must not block normal LRU eviction"
        );
        assert!(tight.used_bytes() <= tight.budget_bytes());
    }

    #[test]
    fn red_green_1132_ram_exact_fallback_peek_take_ownership_and_controls() {
        use super::super::{
            ParkedPromptEntry, ParkedPromptSnapshot, PromptParkKey, PromptParkPool,
        };
        use crate::generated_low_ir::{
            can_reuse_qwen4_prefix_zero_ulp_1032_ir, should_fallback_shorter_ram_exact_1132_ir,
            should_take_parked_ram_entry_1098_ir,
        };

        let max_b: u64 = 18_432;
        let p_toks: Vec<u32> = (0..65_536usize)
            .map(|i| 1_000 + ((i * 31 + 7) % 50_000) as u32)
            .collect();
        let s_toks: Vec<u32> = p_toks[..45_056].to_vec();
        let s_bad_toks: Vec<u32> = p_toks[..47_104].to_vec();
        let mut p_plus_16 = p_toks.clone();
        p_plus_16.extend((0..16u32).map(|i| 140_000 + i));
        let mut p_plus_31 = p_toks.clone();
        p_plus_31.extend((0..31u32).map(|i| 141_000 + i));
        let mut p_plus_32 = p_toks.clone();
        p_plus_32.extend((0..32u32).map(|i| 142_000 + i));
        let mut p_plus_128 = p_toks.clone();
        p_plus_128.extend((0..128u32).map(|i| 143_000 + i));

        let snap = |bytes: usize| ParkedPromptSnapshot {
            kv_bytes: vec![0xA5u8; bytes],
            recurrent_bytes: vec![0x5Au8; 64],
        };
        let allow_fn = |entry: &ParkedPromptEntry, eff_len: usize| {
            let zero_ulp = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                eff_len as u64,
                entry.tokens.len() as u64,
                max_b,
                true,
                !entry.pure_prefill_verified,
            );
            should_take_parked_ram_entry_1098_ir(
                entry.pure_prefill_verified,
                entry.gdn_exact_fp32,
                true,
                true,
                zero_ulp,
            )
        };
        let fallback_fn = |entry: &ParkedPromptEntry, eff_len: usize| {
            let zero_ulp = can_reuse_qwen4_prefix_zero_ulp_1032_ir(
                eff_len as u64,
                entry.tokens.len() as u64,
                max_b,
                true,
                !entry.pure_prefill_verified,
            );
            should_fallback_shorter_ram_exact_1132_ir(
                entry.pure_prefill_verified,
                entry.gdn_exact_fp32,
                true,
                true,
                zero_ulp,
            )
        };

        // 1. Primary 2-entry scenario (P=65536 parked first, then S=45056):
        //    Red baseline (fallback disabled) misses T=P+16; Green (#1132) rescues S=45056,
        //    preserves P (content + LRU tick untouched), and P+128 then pops P directly!
        let mut pool = PromptParkPool::new(16_384);
        let key_p = PromptParkKey::from_tokens("q4", "fp16", &p_toks);
        let key_s = PromptParkKey::from_tokens("q4", "fp16", &s_toks);
        assert!(pool.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(2048),
            &[],
            true,
            true,
        ));
        assert!(pool.park_with_checkpoints_and_provenance(
            key_s.clone(),
            s_toks.clone(),
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(pool.len(), 2);
        let p_lru_before = pool.entries[0].last_used;
        let used_before = pool.used_bytes();

        // Red baseline (without #1132 fallback) sees None on peek
        assert_eq!(
            pool.peek_longest_prefix_respelled_matching_if(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
            ),
            None
        );
        // Green (#1132): peek == 45056, zero mutation
        assert_eq!(
            pool.peek_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            ),
            Some(45_056)
        );
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.used_bytes(), used_before);
        assert_eq!(pool.restores, 0);

        // Take on T=P+16 pops ONLY S (45056); P remains with identical LRU & bytes!
        let (taken_s, eff_s) = pool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("must rescue S=45056");
        assert!(eff_s.is_none());
        assert_eq!(taken_s.tokens.len(), 45_056);
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.entries[0].tokens.len(), 65_536);
        assert_eq!(pool.entries[0].last_used, p_lru_before);
        assert_eq!(pool.used_bytes(), 2048 + 64);
        assert_eq!(pool.restores, 1);
        assert_eq!(pool.pre_take_rejects_1098, 0);
        assert_eq!(pool.pre_take_candidate_rejects_1132, 1);
        assert_eq!(pool.pre_take_fallback_rescues_1132, 1);
        assert_eq!(pool.pre_take_multi_exact_on_fallback_1132, 1);

        // Subsequent P+128 pops P directly (no fallback, restores=2)
        let (taken_p, _) = pool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_128,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("P must survive intact for P+128");
        assert_eq!(taken_p.tokens.len(), 65_536);
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.used_bytes(), 0);
        assert_eq!(pool.restores, 2);
        assert_eq!(pool.pre_take_fallback_rescues_1132, 1);

        // 2. Boundary tails: P+31 rescues S=45056; P+32 takes P directly (fast path, 0 rejects)
        let mut bpool = PromptParkPool::new(16_384);
        assert!(bpool.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(2048),
            &[],
            true,
            true,
        ));
        assert!(bpool.park_with_checkpoints_and_provenance(
            key_s.clone(),
            s_toks.clone(),
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(
            bpool.peek_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_32,
                None,
                allow_fn,
                fallback_fn,
            ),
            Some(65_536)
        );
        let (t31, _) = bpool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_31,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("P+31 must rescue S=45056");
        assert_eq!(t31.tokens.len(), 45_056);
        let (t32, _) = bpool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_32,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("P+32 must pop P directly");
        assert_eq!(t32.tokens.len(), 65_536);

        // 3. All-rejected control (P=65536 + S=47104 on T=P+16): pool completely unchanged!
        let mut all_rej = PromptParkPool::new(16_384);
        let key_s_bad = PromptParkKey::from_tokens("q4", "fp16", &s_bad_toks);
        assert!(all_rej.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(2048),
            &[],
            true,
            true,
        ));
        assert!(all_rej.park_with_checkpoints_and_provenance(
            key_s_bad,
            s_bad_toks.clone(),
            snap(1536),
            &[],
            true,
            true,
        ));
        let lru0 = all_rej.entries[0].last_used;
        let lru1 = all_rej.entries[1].last_used;
        let used_all = all_rej.used_bytes();
        assert_eq!(
            all_rej.peek_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            ),
            None
        );
        assert!(all_rej
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            )
            .is_none());
        assert_eq!(all_rej.len(), 2);
        assert_eq!(all_rej.entries[0].last_used, lru0);
        assert_eq!(all_rej.entries[1].last_used, lru1);
        assert_eq!(all_rej.used_bytes(), used_all);
        assert_eq!(all_rej.restores, 0);
        assert_eq!(all_rej.pre_take_rejects_1098, 1);
        assert_eq!(all_rej.pre_take_candidate_rejects_1132, 2);
        assert_eq!(all_rej.pre_take_fallback_rescues_1132, 0);

        // 4. Non-tail rejection control: decode-mixed P (pure_prefill_verified=false) must NOT
        //    fall back to shorter pure S=45056!
        let mut dec_pool = PromptParkPool::new(16_384);
        assert!(dec_pool.park_with_checkpoints_and_provenance(
            key_p.clone(),
            p_toks.clone(),
            snap(2048),
            &[],
            false, // decode-mixed!
            true,
        ));
        assert!(dec_pool.park_with_checkpoints_and_provenance(
            key_s.clone(),
            s_toks.clone(),
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(
            dec_pool.peek_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            ),
            None
        );
        assert!(dec_pool
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            )
            .is_none());
        assert_eq!(dec_pool.pre_take_fallback_rescues_1132, 0);
        assert_eq!(dec_pool.pre_take_rejects_1098, 1);
        assert_eq!(dec_pool.pre_take_candidate_rejects_1132, 1);

        // 5. Tight #728 budget: popping S frees S BEFORE parking Y so P survives with 0 evictions!
        let mut tight728 = PromptParkPool::new(4096);
        assert!(tight728.park_with_checkpoints_and_provenance(
            key_p,
            p_toks,
            snap(2048),
            &[],
            true,
            true,
        ));
        assert!(tight728.park_with_checkpoints_and_provenance(
            key_s,
            s_toks,
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(tight728.used_bytes(), (2048 + 64) + (1536 + 64));
        let (popped_s, _) = tight728
            .take_longest_prefix_respelled_matching_with_fallback_1132(
                "q4",
                "fp16",
                Some(1),
                &p_plus_16,
                None,
                allow_fn,
                fallback_fn,
            )
            .expect("must pop S before parking Y");
        assert_eq!(popped_s.tokens.len(), 45_056);
        let y_toks: Vec<u32> = (0..512u32).map(|i| 150_000 + i).collect();
        let key_y = PromptParkKey::from_tokens("q4", "fp16", &y_toks);
        assert!(tight728.park_with_checkpoints_and_provenance(
            key_y,
            y_toks,
            snap(1536),
            &[],
            true,
            true,
        ));
        assert_eq!(tight728.evictions, 0, "#728 pop-before-park preserved");
        assert_eq!(tight728.len(), 2);
        assert_eq!(tight728.entries[0].tokens.len(), 65_536);
    }
}
