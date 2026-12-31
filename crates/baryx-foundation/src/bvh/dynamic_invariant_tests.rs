fn insert_test_proxy(m: &mut Manager, id: u32) -> DynamicProxyId {
    m.insert_proxy(
        Area::new(Vector::ZERO, Vector::ONE),
        Vector::ZERO,
        CollisionFilter::ALL,
        id,
        u64::from(id),
    )
    .unwrap()
}

#[test]
fn unpublished_proxy_needs_dirty_topology_and_pending_move() {
    let mut m = Manager::default();
    insert_test_proxy(&mut m, 0);
    m.validate_invariants().unwrap();
    m.topology_dirty = false;
    assert_eq!(m.validate_invariants(), Err(PhysicsError::BinaryMalformed));
    m.topology_dirty = true;
    m.pending.clear();
    m.proxies[0].as_mut().unwrap().moved = false;
    assert_eq!(m.validate_invariants(), Err(PhysicsError::BinaryMalformed));
}

#[test]
fn leaf_ids_must_be_unique_only_among_live_proxies() {
    let mut m = Manager::default();
    let id = insert_test_proxy(&mut m, 1);
    m.commit_sparse_updates();
    m.try_update_proxy(id, Area::new(-Vector::ONE, Vector::ONE), Vector::ZERO)
        .unwrap();
    m.validate_invariants().unwrap();
    insert_test_proxy(&mut m, 1);
    assert_eq!(m.validate_invariants(), Err(PhysicsError::BinaryMalformed));
    assert!(m.remove_proxy(id));
    m.validate_invariants().unwrap();
    m.flush_sparse_bounds();
    m.validate_invariants().unwrap();
}

#[test]
fn published_tie_key_must_match_proxy() {
    let mut m = Manager::default();
    insert_test_proxy(&mut m, 1);
    m.commit_sparse_updates();
    m.proxies[0].as_mut().unwrap().tie_key = 2;
    assert_eq!(m.validate_invariants(), Err(PhysicsError::BinaryMalformed));
}

#[test]
fn moved_slots_must_resolve_in_last_publication() {
    let mut m = Manager::default();
    for id in 0..2 {
        insert_test_proxy(&mut m, id);
    }
    m.commit_sparse_updates();
    for bad in [m.moved_leaves[1], 2, usize::MAX] {
        m.moved_leaves[0] = bad;
        assert_eq!(m.validate_invariants(), Err(PhysicsError::BinaryMalformed));
    }
}

#[test]
fn overflowing_child_room_is_malformed() {
    let mut m = Manager::default();
    for id in 0..8 {
        insert_test_proxy(&mut m, id);
    }
    m.commit_sparse_updates();
    m.validate_invariants().unwrap();
    m.links.room[1] = u8::MAX;
    assert_eq!(m.validate_invariants(), Err(PhysicsError::BinaryMalformed));
}
