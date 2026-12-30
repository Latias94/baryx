use super::*;

#[test]
fn deep_queries_visit_every_sibling_beyond_inline_capacity() {
    let filter = CollisionFilter::ALL;
    let mode = SimdMode::Scalar4;
    let bounds = Aabb2::new(-Vec2::ONE, Vec2::ONE);
    let leaf = Bvh4Leaf2d {
        bounds,
        filter,
        leaf_id: 7,
        tie_key: 0,
    };
    // Ordered queries descend the first tied slot, overlap queries the last.
    for spine in [0, 3] {
        let mut tree = Bvh4Tree2d::build_sah(alloc::vec![leaf;4]);
        let terminal = tree.nodes[0];
        let mut parent = 0;
        let levels = 64;
        for _ in 0..levels {
            let next = tree.nodes.len();
            for slot in 0..4 {
                tree.nodes[parent].child_id[slot] = tree.nodes.len() as u32 | ALL_FILTERS_OPEN_BIT;
                tree.nodes.push(terminal);
            }
            parent = next + spine;
        }
        let expected = (levels * 3 + 1) * 4;
        let mut count = 0;
        tree.query_aabb_with(bounds, filter, mode, |_| count += 1);
        assert_eq!(count, expected);
        count = 0;
        tree.visit_ray(
            Ray2d {
                origin: Vec2::ZERO,
                dir: Vec2::X,
                max_t: 1.,
            },
            filter,
            mode,
            |_, _, _| {
                count += 1;
                VisitControl::Continue
            },
        );
        assert_eq!(count, expected);
        let mut pairs = Vec::new();
        Bvh4Tree2d::build_sah(alloc::vec![leaf]).query_cross_pairs(&tree, &mut pairs);
        assert_eq!(pairs.len(), expected);
    }
}

#[test]
fn chunk_rebase_and_box_sweep_preserve_local_precision() {
    let origin = DVec2::new(1.0e12, 45.0);
    let mode = SimdMode::Scalar4;
    let filter = CollisionFilter::ALL;
    let chunk = StaticChunkBvh4_2d::prepare(
        origin,
        alloc::vec![Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(0.25, -1.), Vec2::new(1., 1.)),
            leaf_id: 7,
            tie_key: 1,
            filter,
        }],
    );
    let tree = &chunk.tree;
    assert_eq!(tree.root_filter(), filter);
    assert_eq!(tree.node_count(), 1);
    assert_eq!(tree.leaves()[0].leaf_id, 7);
    let hit = chunk
        .cast_ray_f64_rebased(
            DVec2::new(0., 45.),
            Vec2::X,
            2.0e12,
            filter,
            mode,
            |leaf, local, _, _| Some(leaf.bounds.min.x - local.x),
        )
        .unwrap();
    assert_eq!(hit.t, origin.x + 0.25);
    let mut near = StaticChunkBvh4_2d::try_from_tree(origin, tree.clone()).unwrap();
    assert_eq!(
        near.cast_ray_f64(origin, Vec2::X, 1., filter, mode, |_, entry, _| Some(entry))
            .unwrap()
            .t,
        0.25
    );
    near.origin.x = f64::NAN;
    assert!(
        near.cast_ray_f64_rebased(origin, Vec2::X, 1., filter, mode, |_, _, _, _| Some(0.))
            .is_none()
    );
    assert!(StaticChunkBvh4_2d::try_from_tree(near.origin, tree.clone()).is_err());
    let bounds = Aabb2::new(Vec2::new(-3., -0.5), Vec2::new(-1., 0.5));
    let sweep = tree
        .cast_aabb_sweep(bounds, Vec2::X, 2., filter, mode, |_, entry, _| Some(entry))
        .unwrap();
    assert_eq!((sweep.t, sweep.leaf_id), (1.25, 7));
    let mut seen = None;
    tree.visit_aabb_sweep_closest(bounds, Vec2::X, 2., filter, mode, |id| {
        seen = Some(id);
        Some(1.25)
    });
    assert_eq!(seen, Some(7));
}
use alloc::collections::BTreeSet;

#[test]
fn tiny_nonzero_direction_crosses_slab() {
    let bounds = Aabb2::new(Vec2::new(0.5, -1.0), Vec2::new(1.5, 1.0));
    let tree = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
        bounds,
        filter: CollisionFilter::ALL,
        leaf_id: 17,
        tie_key: 0
    }]);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let ray = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::new(1.0e-20, -0.0),
            max_t: 1.0e20,
        };
        let hit = tree
            .cast_ray(ray, CollisionFilter::ALL, mode, |_, t, _| Some(t))
            .unwrap();
        assert_eq!(hit.leaf_id, 17);
        assert!(hit.t > 0.0 && hit.t <= ray.max_t);

        let stationary = Ray2d {
            dir: Vec2::ZERO,
            ..ray
        };
        assert!(
            tree.cast_ray(stationary, CollisionFilter::ALL, mode, |_, t, _| Some(t))
                .is_none()
        );
    }
}
#[test]
fn bvh2d_rays_handle_overflowing_slab_displacements() {
    let largest = f32::MAX;
    for (min, max, origin, dir) in [
        (largest * 0.5, largest, -largest, largest),
        (-largest, -largest * 0.5, largest, -largest),
    ] {
        let tree = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(min, -1.0), Vec2::new(max, 1.0)),
            leaf_id: 17,
            tie_key: 0,
            filter: CollisionFilter::ALL,
        }]);
        let ray = Ray2d {
            origin: Vec2::new(origin, 0.0),
            dir: Vec2::new(dir, 0.0),
            max_t: 1.5,
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let hit = tree
                .cast_ray(ray, CollisionFilter::ALL, mode, |_, entry, _| Some(entry))
                .expect("expected a hit at the ray limit");
            assert_eq!(hit.leaf_id, 17);
            assert_eq!(hit.t.to_bits(), 1.5_f32.to_bits());
        }
    }
}

#[test]
fn bvh2d_self_pairs_and_raycast_match_brute_force() {
    let mut leaves = Vec::new();
    for i in 0..48u32 {
        let x = ((i % 8) as f32) * 2.0;
        let y = ((i / 8) as f32) * 2.0;
        let f = CollisionFilter::new(1 << (i % 4), 1 << (i % 4));
        leaves.push(Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(x - 1.2, y - 1.2), Vec2::new(x + 1.2, y + 1.2)),
            leaf_id: i,
            tie_key: i as u64,
            filter: f,
        });
    }
    let tree = Bvh4Tree2d::build_sah(leaves.clone());
    let mut got = Vec::new();
    tree.query_self_pairs(&mut got);

    let mut expected = BTreeSet::new();
    for i in 0..leaves.len() {
        for j in (i + 1)..leaves.len() {
            if leaves[i].filter.matches(leaves[j].filter)
                && leaves[i].bounds.intersects(leaves[j].bounds)
            {
                expected.insert((leaves[i].leaf_id, leaves[j].leaf_id));
            }
        }
    }
    let got_set: BTreeSet<_> = got.iter().copied().collect();
    assert_eq!(got.len(), got_set.len());
    assert_eq!(got_set, expected);

    let ray = Ray2d {
        origin: Vec2::new(-5.0, 0.0),
        dir: Vec2::X,
        max_t: 30.0,
    };
    let hit_s = tree
        .cast_ray(ray, CollisionFilter::ALL, SimdMode::Scalar4, |_, t, _| {
            Some(t)
        })
        .expect("expected 2D hit");
    let hit_w = tree
        .cast_ray(ray, CollisionFilter::ALL, SimdMode::Wide4, |_, t, _| {
            Some(t)
        })
        .expect("expected 2D hit");
    assert_eq!(hit_s, hit_w);
    assert_eq!(hit_w.leaf_id, 0);
}

#[test]
fn bvh2d_handles_188_coincident_leaves_boundary_ray_and_nan_rejection() {
    // 188 degenerate overlapping leaves (previously could exceed fixed traversal depth).
    let leaves: Vec<Bvh4Leaf2d> = (0..188u32)
        .map(|i| Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0)),
            leaf_id: i,
            tie_key: i as u64,
            filter: CollisionFilter::ALL,
        })
        .collect();
    let tree = Bvh4Tree2d::build_sah(leaves);
    let mut pairs = Vec::new();
    tree.query_self_pairs(&mut pairs);
    assert_eq!(pairs.len(), 188 * 187 / 2);

    let mut aabb_hits = 0usize;
    tree.query_aabb_with(
        Aabb2::new(Vec2::new(0.25, 0.25), Vec2::new(0.75, 0.75)),
        CollisionFilter::ALL,
        SimdMode::Wide4,
        |_| aabb_hits += 1,
    );
    assert_eq!(aabb_hits, 188);

    // Conservative 4-ULP outward slab: grazing corner at `21 * (1/7)` must not miss due to
    // reciprocal rounding.
    let corner_tree = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
        bounds: Aabb2::new(Vec2::new(3.0, 3.0), Vec2::new(3.0, 3.0)),
        leaf_id: 7,
        tie_key: 7,
        filter: CollisionFilter::ALL,
    }]);
    let grazing_ray = Ray2d {
        origin: Vec2::ZERO,
        dir: Vec2::new(1.0 / 7.0, 1.0 / 7.0),
        max_t: 25.0,
    };
    let hit = corner_tree.cast_ray(
        grazing_ray,
        CollisionFilter::ALL,
        SimdMode::Wide4,
        |_, t, _| Some(t),
    );
    assert!(
        hit.is_some(),
        "grazing 21*(1/7) ray must not miss AABB slab"
    );

    // NaN ray parameters must be rejected safely.
    assert!(
        corner_tree
            .cast_ray(
                Ray2d {
                    origin: Vec2::ZERO,
                    dir: Vec2::new(f32::NAN, 1.0),
                    max_t: 10.0,
                },
                CollisionFilter::ALL,
                SimdMode::Wide4,
                |_, t, _| Some(t),
            )
            .is_none()
    );
    assert!(
        corner_tree
            .cast_ray(
                Ray2d {
                    origin: Vec2::ZERO,
                    dir: Vec2::X,
                    max_t: f32::NAN,
                },
                CollisionFilter::ALL,
                SimdMode::Wide4,
                |_, t, _| Some(t),
            )
            .is_none()
    );

    // Cross-tree pairs preserve `(self_id, other_id)` order even when `self_id > other_id`.
    let tree_a = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
        bounds: Aabb2::new(Vec2::ZERO, Vec2::splat(1.0)),
        leaf_id: 99,
        tie_key: 99,
        filter: CollisionFilter::ALL,
    }]);
    let tree_b = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
        bounds: Aabb2::new(Vec2::ZERO, Vec2::splat(1.0)),
        leaf_id: 3,
        tie_key: 3,
        filter: CollisionFilter::ALL,
    }]);
    let mut cross = Vec::new();
    tree_a.query_cross_pairs(&tree_b, &mut cross);
    assert_eq!(cross, alloc::vec![(99, 3)]);
}

#[test]
fn grazing_at_half_the_smallest_subnormal_survives_simd_pruning() {
    // Both true times are 2^-150. Multiplying by the rounded reciprocal
    // of 3 rounds entry up to 2^-149, while the exact exit rounds to zero.
    let scale = (1u32 << 30) as f32;
    let distance = 0.5 * (f32::from_bits(1) * scale);
    let filter = CollisionFilter::ALL;
    let leaf = Bvh4Leaf2d {
        bounds: Aabb2::new(Vec2::new(3. * distance, -1.), Vec2::new(1., distance)),
        leaf_id: 7,
        tie_key: 1,
        filter,
    };
    // Clipping to the rounded zero must preserve the exact tie.
    let tree = Bvh4Tree2d::build_sah(alloc::vec![
        leaf,
        Bvh4Leaf2d {
            leaf_id: 8,
            tie_key: 0,
            ..leaf
        }
    ]);
    let ray = Ray2d {
        origin: Vec2::ZERO,
        dir: Vec2::new(3., 1.) * scale,
        max_t: f32::from_bits(1),
    };
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = tree.cast_ray(ray, filter, mode, |_, t, _| Some(t)).unwrap();
        assert_eq!(hit.t, 0.);
        assert_eq!(hit.leaf_id, 8);
        assert!(
            tree.cast_ray(Ray2d { max_t: 0., ..ray }, filter, mode, |_, t, _| Some(t))
                .is_none()
        );
    }
}

include!("tree_ray_tests.rs");

#[test]
fn all_query_rejects_either_zero_mask_after_slot_refit() {
    let bounds = Aabb2::new(-Vec2::ONE, Vec2::ONE);
    let leaf = Leaf {
        bounds,
        leaf_id: 1,
        tie_key: 0,
        filter: CollisionFilter::ALL,
    };
    for filter in [CollisionFilter::new(0, 1), CollisionFilter::new(1, 0)] {
        let mut tree = Tree::build_sah(alloc::vec![leaf;4]);
        assert!(tree.nodes.all_leaves_accept_all_filters);
        let child = tree.nodes[0].child_id[0];
        tree.leaves[(child & CHILD_INDEX_MASK) as usize].filter = filter;
        tree.write_slot(0, 0, child, bounds, filter);
        assert!(!tree.nodes.all_leaves_accept_all_filters);
        let mut hits = 0;
        tree.query_aabb_with(bounds, CollisionFilter::ALL, SimdMode::Auto, |_| hits += 1);
        assert_eq!(hits, 3);
    }
}

#[test]
fn slot_queries_match_leaf_id_queries_across_modes_and_filters() {
    let mut leaves = Vec::new();
    for y in 0..8 {
        for x in 0..8 {
            let p = Vec2::new(x as f32 * 2.0, y as f32 * 2.0);
            let id = (y * 8 + x) as u32;
            let filter = if id == 17 {
                CollisionFilter::NONE
            } else {
                CollisionFilter::new(1 << (id % 3), 0b111)
            };
            leaves.push(Leaf {
                bounds: Aabb2::new(p - Vec2::splat(0.4), p + Vec2::splat(0.4)),
                leaf_id: id + 100,
                tie_key: u64::from(id),
                filter,
            });
        }
    }
    let tree_mixed = Tree::build_sah(leaves.clone());
    assert!(!tree_mixed.nodes.all_leaves_accept_all_filters);
    for l in &mut leaves {
        l.filter = CollisionFilter::ALL;
    }
    let tree_open = Tree::build_sah(leaves);
    assert!(tree_open.nodes.all_leaves_accept_all_filters);
    let tree_one = Tree::build_sah(alloc::vec![Leaf {
        bounds: Aabb2::new(Vec2::ZERO, Vec2::ONE),
        leaf_id: 42,
        tie_key: 1,
        filter: CollisionFilter::ALL,
    }]);

    let query_box = Aabb2::new(Vec2::new(-1.0, -1.0), Vec2::new(5.0, 5.0));
    for tree in [&tree_mixed, &tree_open, &tree_one] {
        for filter in [CollisionFilter::ALL, CollisionFilter::new(0b111, 0b010)] {
            for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                let mut by_id = Vec::new();
                tree.query_aabb_with(query_box, filter, mode, |id| by_id.push(id));
                let mut by_slot = Vec::new();
                tree.visit_aabb_slots_with(query_box, filter, mode, |slot| {
                    by_slot.push(tree.leaves()[slot as usize].leaf_id);
                });
                by_id.sort_unstable();
                by_slot.sort_unstable();
                assert_eq!(by_id, by_slot);

                for dir in [
                    Vec2::X,
                    -Vec2::X,
                    Vec2::Y,
                    -Vec2::Y,
                    Vec2::new(1.0, 0.5),
                    Vec2::ZERO,
                ] {
                    let start = Aabb2::new(Vec2::new(-0.2, 0.1), Vec2::new(0.2, 0.5));
                    let mut ids = Vec::new();
                    tree.visit_aabb_sweep_closest(start, dir, 20.0, filter, mode, |id| {
                        ids.push(id);
                        None
                    });
                    let mut slot_ids = Vec::new();
                    tree.visit_aabb_sweep_closest_slots(start, dir, 20.0, filter, mode, |slot| {
                        slot_ids.push(tree.leaves()[slot as usize].leaf_id);
                        None
                    });
                    ids.sort_unstable();
                    slot_ids.sort_unstable();
                    assert_eq!(ids, slot_ids, "dir={dir:?} filter={filter:?} mode={mode:?}");
                }
            }
        }
    }
}

#[test]
fn sweep_slot_visitor_matches_id_visitor_closed_boundary_and_tie_order() {
    // 1. Closed-interval boundary just past `max_t = 1.0` must be rejected by both visitors.
    let single = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
        bounds: Aabb2::new(Vec2::new(1.0_f32.next_up(), 1.0), Vec2::new(2.0, 2.0)),
        leaf_id: 7,
        tie_key: 7,
        filter: CollisionFilter::ALL,
    }]);
    let zero_box = Aabb2::new(Vec2::ZERO, Vec2::ZERO);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let mut ids = Vec::new();
        single.visit_aabb_sweep_closest(
            zero_box,
            Vec2::new(1.0, 1.0),
            1.0,
            CollisionFilter::ALL,
            mode,
            |id| {
                ids.push(id);
                None
            },
        );
        let mut slots = Vec::new();
        single.visit_aabb_sweep_closest_slots(
            zero_box,
            Vec2::new(1.0, 1.0),
            1.0,
            CollisionFilter::ALL,
            mode,
            |slot| {
                slots.push(single.leaves()[slot as usize].leaf_id);
                None
            },
        );
        assert!(ids.is_empty());
        assert_eq!(slots, ids);
    }

    // 2. Identical entry times must emit in exact identical order (without sorting).
    let tied = Bvh4Tree2d::build_sah(alloc::vec![
        Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(1.0, 1.0), Vec2::new(2.0, 2.0)),
            leaf_id: 10,
            tie_key: 10,
            filter: CollisionFilter::ALL,
        },
        Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(1.0, 1.0), Vec2::new(2.0, 2.0)),
            leaf_id: 20,
            tie_key: 20,
            filter: CollisionFilter::ALL,
        },
    ]);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let mut ids = Vec::new();
        tied.visit_aabb_sweep_closest(
            zero_box,
            Vec2::new(1.0, 1.0),
            5.0,
            CollisionFilter::ALL,
            mode,
            |id| {
                ids.push(id);
                None
            },
        );
        let mut slots = Vec::new();
        tied.visit_aabb_sweep_closest_slots(
            zero_box,
            Vec2::new(1.0, 1.0),
            5.0,
            CollisionFilter::ALL,
            mode,
            |slot| {
                slots.push(tied.leaves()[slot as usize].leaf_id);
                None
            },
        );
        assert_eq!(slots, ids);
    }
}
