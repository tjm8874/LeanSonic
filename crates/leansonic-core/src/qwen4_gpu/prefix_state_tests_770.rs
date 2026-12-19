use super::*;

#[test]
fn shared_prefix_refcount_and_owner_promotion_770() {
    let mut st = Q4SharedPrefixState::new(0, 98, &[0, 1, 2, 3]).expect("valid prefix state");
    assert_eq!(st.ref_count, 4);
    assert!(st.applies_to_slots(&[0, 1, 2, 3]));
    assert!(st.applies_to_slots(&[1, 3]));
    assert!(!st.applies_to_slots(&[0, 4]));

    // Detaching a non-owner keeps owner=0 and decrements refcount.
    assert_eq!(st.detach(2), PrefixDetachAction::DetachedKeepOwner);
    assert_eq!(st.owner_slot, 0);
    assert_eq!(st.ref_count, 3);
    assert!(!st.is_attached(2));
    // Double detach is a safe no-op.
    assert_eq!(st.detach(2), PrefixDetachAction::NotAttached);
    assert_eq!(st.ref_count, 3);

    // Detaching owner while refcount > 1 MUST promote lowest remaining slot (1) before release!
    assert_eq!(
        st.detach(0),
        PrefixDetachAction::PromoteOwner {
            old_owner: 0,
            new_owner: 1,
            prefix_len: 98,
        }
    );
    assert_eq!(st.owner_slot, 1);
    assert_eq!(st.ref_count, 2);
    assert!(st.applies_to_slots(&[1, 3]));

    // Detaching new owner promotes slot 3.
    assert_eq!(
        st.detach(1),
        PrefixDetachAction::PromoteOwner {
            old_owner: 1,
            new_owner: 3,
            prefix_len: 98,
        }
    );
    assert_eq!(st.owner_slot, 3);
    assert_eq!(st.ref_count, 1);

    // Detaching final slot releases all.
    assert_eq!(st.detach(3), PrefixDetachAction::ReleasedAll);
    assert_eq!(st.ref_count, 0);
    assert_eq!(st.attached_mask, 0);
}

#[test]
fn shared_prefix_full_replace_detach_order_zero_promotions_883() {
    // Test C=4, 16, 32 with owner=0, middle owner, and last owner across forward & reversed orders.
    for &(c, owner) in &[
        (4usize, 0usize),
        (4, 2),
        (16, 0),
        (16, 9),
        (32, 0),
        (32, 31),
    ] {
        let slots: Vec<usize> = (0..c).collect();
        let seen: u64 = slots.iter().fold(0u64, |acc, &s| acc | (1u64 << s));
        let mut st = Q4SharedPrefixState::new(owner, 4096, &slots).expect("valid prefix state");
        assert_eq!(st.full_replace_old_owner(seen), Some(owner));

        let mut promotions = 0usize;
        for &sl in &slots {
            if sl != owner {
                match st.detach(sl) {
                    PrefixDetachAction::DetachedKeepOwner => {}
                    PrefixDetachAction::PromoteOwner { .. } => promotions += 1,
                    other => panic!("unexpected non-owner detach action: {other:?}"),
                }
            }
        }
        assert_eq!(st.detach(owner), PrefixDetachAction::ReleasedAll);
        assert_eq!(promotions, 0, "full replace must incur 0 owner promotions");
        assert_eq!(st.attached_mask, 0);
        assert_eq!(st.ref_count, 0);
    }

    // Partial replacement MUST return None so survivors still receive owner promotion.
    let mut partial = Q4SharedPrefixState::new(0, 4096, &[0, 1, 2, 3]).expect("valid");
    let reset_partial = (1u64 << 0) | (1u64 << 1);
    assert_eq!(partial.full_replace_old_owner(reset_partial), None);
    assert_eq!(
        partial.detach(0),
        PrefixDetachAction::PromoteOwner {
            old_owner: 0,
            new_owner: 1,
            prefix_len: 4096,
        }
    );
    assert_eq!(
        partial.detach(1),
        PrefixDetachAction::PromoteOwner {
            old_owner: 1,
            new_owner: 2,
            prefix_len: 4096,
        }
    );
    assert_eq!(partial.owner_slot, 2);
    assert!(partial.applies_to_slots(&[2, 3]));
}
