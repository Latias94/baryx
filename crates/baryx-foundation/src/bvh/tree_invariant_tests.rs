fn unary_tree(depth: usize) -> Tree {
    let leaf = Leaf {
        bounds: Area::new(Vector::ZERO, Vector::ONE),
        leaf_id: 1,
        tie_key: 1,
        filter: CollisionFilter::new(1, 2),
    };
    let mut tree = Tree::build_sah(alloc::vec![leaf]);
    for i in 1..depth {
        tree.append_node();
        tree.write_slot(i - 1, 0, i as u32, leaf.bounds, leaf.filter);
        tree.write_slot(i, 0, IS_LEAF_BIT, leaf.bounds, leaf.filter);
    }
    tree
}

#[test]
fn rejects_excess_bounds_and_filter_bits_at_each_level() {
    for depth in 1..=2 {
        let mut t = unary_tree(depth);
        t.validate_invariants().unwrap();
        t.root_bounds.max.x = 2.;
        assert_eq!(t.validate_invariants(), Err(PhysicsError::BinaryMalformed));
        t.nodes[0].max_x[0] = 2.;
        assert_eq!(t.validate_invariants(), Err(PhysicsError::BinaryMalformed));
        let mut t = unary_tree(depth);
        t.root_filter = CollisionFilter::new(3, 6);
        assert_eq!(t.validate_invariants(), Err(PhysicsError::BinaryMalformed));
        t.write_slot(0, 0, t.nodes[0].child_id[0], t.root_bounds, t.root_filter);
        assert_eq!(t.validate_invariants(), Err(PhysicsError::BinaryMalformed));
    }
}

#[test]
fn empty_slots_and_roots_require_canonical_empty_bounds() {
    for bad in [
        Area::new(Vector::splat(f32::NAN), Vector::ONE),
        Area::new(Vector::ONE, Vector::ZERO),
    ] {
        let empty = Tree { root_bounds: bad, ..Tree::default() };
        assert_eq!(empty.validate_invariants(), Err(PhysicsError::BinaryMalformed));
        let mut t = unary_tree(1);
        t.write_slot(0, 1, EMPTY_SLOT, bad, CollisionFilter::NONE);
        assert_eq!(t.validate_invariants(), Err(PhysicsError::BinaryMalformed));
    }
}

#[test]
fn unary_chains_obey_depth_budget() {
    unary_tree(super::MAX_BVH_DEPTH).validate_invariants().unwrap();
    assert_eq!(
        unary_tree(super::MAX_BVH_DEPTH + 1).validate_invariants(),
        Err(PhysicsError::BinaryMalformed)
    );
}
