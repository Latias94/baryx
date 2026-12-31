#[cfg(test)]
mod incremental_tests {
    include!("dynamic_invariant_tests.rs");
    use super::*;

    #[test]
    fn incremental_depth_budget_keeps_every_coincident_leaf_queryable() {
        let mut manager = Manager::new(0.0);
        manager.reserve(513).unwrap();
        let bounds = Area::new(Vector::ZERO, Vector::ONE);
        for id in 0..513 {
            manager
                .insert_proxy(
                    bounds,
                    Vector::ZERO,
                    CollisionFilter::ALL,
                    id,
                    u64::from(id),
                )
                .unwrap();
            manager.commit_sparse_updates();
        }
        validate(&manager);
        let mut seen = [false; 513];
        manager.committed().query_aabb_with(
            bounds,
            CollisionFilter::ALL,
            SimdMode::Scalar4,
            |id| {
                assert!(!core::mem::replace(&mut seen[id as usize], true));
            },
        );
        assert!(seen.into_iter().all(|hit| hit));
    }

    #[test]
    fn rebuild_reuses_both_buffers_and_replays_after_a_pinned_generation() {
        let mut manager = Manager::new(0.0);
        manager.reserve(64).unwrap();
        for id in 0..64 {
            let point = Vector::splat(id as f32);
            manager
                .insert_proxy(
                    Area::new(point, point),
                    Vector::ZERO,
                    CollisionFilter::ALL,
                    id,
                    id as u64,
                )
                .unwrap();
        }
        manager.commit_updates(0.0);
        let buffers = |tree: &Tree| (tree.nodes.as_ptr(), tree.leaves.as_ptr());
        let front = buffers(manager.committed());
        let back = buffers(manager.back.as_ref().unwrap());
        let held = manager.snapshot();
        let id = manager.active_proxy(0).unwrap();
        let update = |m: &mut Manager, x| {
            let p = Vector::splat(x);
            assert!(
                m.try_update_proxy(id, Area::new(p, p), Vector::ZERO)
                    .unwrap()
            );
        };
        update(&mut manager, -10.0);
        manager.rebuild();
        assert_eq!(buffers(manager.committed()), back);
        assert_eq!(held.root_bounds().min, Vector::ZERO);
        drop(held);
        let newer = manager.snapshot();
        update(&mut manager, -20.0);
        manager.commit_sparse_updates();
        assert_eq!(buffers(manager.committed()), front);
        assert_eq!(newer.root_bounds().min, Vector::splat(-10.0));
        assert_eq!(manager.committed().root_bounds().min, Vector::splat(-20.0));
        validate(&manager);
        drop(newer);
        manager.rebuild();
        assert_eq!(buffers(manager.committed()), back);
        assert_eq!(
            manager.committed().nodes(),
            manager.back.as_ref().unwrap().nodes()
        );
    }

    fn validate(tree: &Manager) {
        tree.validate_invariants().unwrap();
        let t = tree.committed();
        if t.node_count() > 0 {
            let mut stack = alloc::vec![(0usize, 1usize)];
            while let Some((i, depth)) = stack.pop() {
                assert!(depth <= 8); // At most 4096 leaves grown from a single root.
                for &child in &t.nodes()[i].child_id {
                    if child != EMPTY_SLOT && child & IS_LEAF_BIT == 0 {
                        stack.push(((child & CHILD_INDEX_MASK) as usize, depth + 1));
                    }
                }
            }
        }
    }

    #[test]
    fn topology_edits_charge_quality_budget() {
        let mut tree = Manager::default();
        let mut ids = Vec::new();
        for i in 0..32 {
            let p = Vector::X * (i as f32 * 2.);
            ids.push(
                tree.insert_proxy(
                    Area::new(p, p + Vector::ONE),
                    Vector::ZERO,
                    CollisionFilter::ALL,
                    i,
                    i.into(),
                )
                .unwrap(),
            );
        }
        tree.commit_updates(1.);
        assert_eq!(tree.rebuild_count(), 1);
        assert_eq!(tree.dirty_paths, 0);

        // Mixed topology + motion frame: inserting a new proxy alongside a moving existing
        // proxy must still charge `dirty_paths` (never starved by `topology_dirty`).
        tree.insert_proxy(
            Area::new(Vector::ZERO, Vector::ONE),
            Vector::ZERO,
            CollisionFilter::ALL,
            32,
            32,
        )
        .unwrap();
        let far = Vector::X * 500.;
        assert!(
            tree.try_update_proxy(ids[0], Area::new(far, far + Vector::ONE), Vector::ZERO)
                .unwrap()
        );
        tree.commit_updates(1.);
        assert_eq!(tree.dirty_paths, 2);

        // Continuing to spawn/remove 1 proxy per tick while scrambling existing proxies
        // must still reach the quality threshold and trigger a full SAH rebalance.
        for step in 0..32u32 {
            let temp = tree
                .insert_proxy(
                    Area::new(Vector::ZERO, Vector::ONE),
                    Vector::ZERO,
                    CollisionFilter::ALL,
                    100 + step,
                    u64::from(100 + step),
                )
                .unwrap();
            let sign = if step % 2 == 0 { 1. } else { -1. };
            let target = Vector::X * (sign * (1000. + step as f32 * 50.));
            tree.try_update_proxy(
                ids[(step as usize) % ids.len()],
                Area::new(target, target + Vector::ONE),
                Vector::ZERO,
            )
            .unwrap();
            tree.commit_updates(1.);
            assert!(tree.remove_proxy(temp));
        }
        assert!(
            tree.rebuild_count() > 1,
            "mixed spawn/despawn + motion frames must still trigger SAH rebalance"
        );
    }
    #[test]
    fn contained_update_rejects_invalid_bounds_without_mutation() {
        let mut tree = Manager::default();
        let original = Area::new(Vector::ZERO, Vector::ONE);
        let id = tree
            .insert_proxy(original, Vector::ZERO, CollisionFilter::ALL, 0, 0)
            .unwrap();
        for bad in [
            Area::new(Vector::ONE, Vector::ZERO),
            Area::new(Vector::ZERO, Vector::splat(f32::NAN)),
            Area::new(Vector::splat(f32::INFINITY), Vector::ONE),
        ] {
            assert!(!tree.try_update_proxy_tight_contained(id, bad));
            assert_eq!(tree.proxy(id).unwrap().tight_aabb, original);
        }
    }

    #[test]
    fn ordered_insertions_touch_one_path_and_recycled_links_remain_reachable() {
        let mut tree = Manager::default();
        tree.reserve(4096).unwrap();
        for i in 0..4096 {
            let p = Vector::X * i as f32;
            let old = tree.snapshot();
            tree.insert_proxy(
                Area::new(p, p + Vector::ONE),
                Vector::ZERO,
                CollisionFilter::ALL,
                i,
                i.into(),
            )
            .unwrap();
            tree.commit_updates(1.);
            if i > 0 {
                assert_eq!(tree.changes.leaves, [i as usize]);
                assert!((1..=8).contains(&tree.changes.nodes.len()));
                assert_eq!(tree.rebuild_count(), 1);
            }
            drop(old);
        }
        validate(&tree);
        for remaining in (1..4096).rev() {
            let id = tree
                .active_proxy((remaining * 79) % (remaining + 1))
                .unwrap();
            assert!(tree.remove_leaf(id));
            tree.commit_sparse_updates();
            if remaining.is_power_of_two() {
                validate(&tree);
            }
        }
        assert_eq!(tree.rebuild_count(), 1);
    }

    #[test]
    fn interleaved_static_insertions_self_heal_via_geometric_sah_rebuilds() {
        let mut streamed = Manager::default();
        let mut bulk = Vec::with_capacity(1024);
        for i in 0..1024u32 {
            let x = (i % 32) as f32 * 4.0;
            let y = (i / 32) as f32 * 4.0;
            let p = Vector::X * x + Vector::Y * y;
            let bounds = Area::new(p, p + Vector::ONE);
            let leaf = Leaf {
                bounds,
                filter: CollisionFilter::ALL,
                leaf_id: i,
                tie_key: i.into(),
            };
            bulk.push(leaf);
            streamed.insert_leaf(leaf).unwrap();
            streamed.commit_updates(0.25);
        }
        validate(&streamed);
        let optimal = Tree::build_sah(bulk);
        let streamed_cost = tree_cost(streamed.committed());
        let optimal_cost = tree_cost(&optimal);
        assert!(
            streamed.rebuild_count() >= 4 && streamed.rebuild_count() <= 16,
            "expected O(log N) geometric SAH rebuilds, got {}",
            streamed.rebuild_count()
        );
        assert!(
            streamed_cost <= optimal_cost * 1.5,
            "streamed tree cost {streamed_cost:.2} degraded vs bulk SAH {optimal_cost:.2}"
        );
    }

    #[test]
    fn set_margin_refattens_active_proxies_on_change_only() {
        let mut tree = Manager::new(0.04);
        assert_eq!(tree.margin(), 0.04);
        let tight = Area::new(Vector::ZERO, Vector::ONE);
        let id = tree
            .insert_proxy(tight, Vector::ZERO, CollisionFilter::ALL, 0, 0)
            .unwrap();
        tree.commit_updates(1.0);
        assert!(!tree.has_pending());

        // Same value is a no-op.
        tree.set_margin(0.04);
        assert!(!tree.has_pending());

        // Growing margin refattens and queues update.
        tree.set_margin(0.2);
        assert_eq!(tree.margin(), 0.2);
        assert!(tree.has_pending());
        assert_eq!(
            tree.proxy(id).unwrap().fat_aabb,
            fatten(tight, Vector::ZERO, 0.2)
        );
        tree.commit_updates(1.0);

        // Shrinking or invalid margin sanitizes and refattens cleanly.
        tree.set_margin(-1.0);
        assert_eq!(tree.margin(), 0.0);
        assert_eq!(tree.proxy(id).unwrap().fat_aabb, tight);
        tree.commit_updates(1.0);
        validate(&tree);
    }

    fn point(x: f32) -> Area {
        let p = Vector::splat(x);
        Area::new(p, p)
    }

    #[test]
    fn eight_children_escape_a_single_swap_minimum() {
        let mut manager = Manager::default();
        for i in 0..16 {
            manager
                .insert_proxy(
                    point(i as f32),
                    Vector::ZERO,
                    CollisionFilter::new(1 << i, if i % 2 == 0 { u32::MAX } else { 1 << (15 - i) }),
                    i,
                    i.into(),
                )
                .unwrap();
        }
        manager.commit_updates(1.0);
        let positions = [0., 0., 100., 100., 0., 0., 100., 100.];
        let score = |xs: &[f32]| {
            xs.as_chunks::<4>()
                .0
                .iter()
                .map(|group| {
                    surface_cost(group.iter().fold(Area::EMPTY, |b, &x| b.union(point(x))))
                })
                .sum::<f64>()
        };
        for i in 0..4 {
            for j in 4..8 {
                let mut swapped = positions;
                swapped.swap(i, j);
                assert_eq!(score(&swapped), score(&positions));
            }
        }
        for i in 0..16 {
            let id = manager.proxy_for_leaf(i).unwrap();
            let x = positions.get(i).copied().unwrap_or(200.);
            manager.update_leaf(id, point(x)).unwrap();
        }
        manager.commit_updates(1.0);
        let before = manager.snapshot();
        assert!(tree_cost(&before) > 0.);
        let mut changes = Changes::default();
        let tree = Arc::make_mut(&mut manager.front);
        tree.probe(&mut manager.links, &mut changes, 0, 0);
        let [a, b, ..] = tree.nodes[0]
            .child_id
            .map(|c| (c & CHILD_INDEX_MASK) as usize);
        assert_eq!(changes.nodes, [a, b, 0]);
        assert!(changes.leaves.is_empty());
        assert_eq!(
            tree.nodes[a].child_id.map(|c| c & CHILD_INDEX_MASK),
            [0, 1, 4, 5]
        );
        assert_eq!(
            tree.nodes[b].child_id.map(|c| c & CHILD_INDEX_MASK),
            [2, 3, 6, 7]
        );
        assert_eq!(tree_cost(tree), 0.0);
        assert_eq!(tree.leaves(), before.leaves());
        changes.clear();
        tree.probe(&mut manager.links, &mut changes, 0, 0);
        assert!(changes.nodes.is_empty());
        manager.validate_invariants().unwrap();
    }

    #[test]
    fn budget_counts_edits_and_ignores_rediscovery() {
        for (edits, expected) in [(0, 0), (1, 2), (2, 2), (3, 8), (32, 8), (33, 32)] {
            assert_eq!(optimize_budget(129, edits), expected);
        }
        let mut manager = Manager::default();
        for i in 0..64 {
            insert_test_proxy(&mut manager, i);
        }
        manager.commit_updates(1.0);
        assert_eq!(tree_cost(&Tree::default()), 0.);
        let id = manager.active_proxy(0).unwrap();
        manager.mark_proxy_moved(id).unwrap();
        manager.commit_updates_with_optimization(1.0, Some(u64::MAX));
        assert_eq!(manager.moved_proxies(), &[id]);
        assert_eq!(manager.dirty_paths, 0);
        manager.remove_proxy(id);
        insert_test_proxy(&mut manager, 64);
        manager.commit_updates_with_optimization(1.0, Some(u64::MAX));
        assert_eq!(manager.dirty_paths, 2);
        manager.validate_invariants().unwrap();
    }

    #[test]
    fn watchdog_ignores_uniform_expansion_but_rebuilds_scattered_subtrees() {
        let mut manager = Manager::default();
        for i in 0..128 {
            manager
                .insert_proxy(point(0.), Vector::ZERO, CollisionFilter::ALL, i, i.into())
                .unwrap();
        }
        manager.commit_updates(1.);
        assert_eq!(tree_cost(manager.committed()), 0.);
        for scale in [1., 16., 256.] {
            for i in 0..128 {
                let id = manager.proxy_for_leaf(i).unwrap();
                manager.update_leaf(id, point(i as f32 * scale)).unwrap();
            }
            manager.commit_updates(1.);
            assert_eq!(manager.rebuild_count(), 2);
            assert_eq!(
                tree_cost(manager.committed()).to_bits(),
                manager.quality_cost.to_bits()
            );
        }
        for i in 0..128 {
            let id = manager.proxy_for_leaf(i).unwrap();
            manager.update_leaf(id, point((i % 2) as f32)).unwrap();
        }
        manager.commit_updates(1.);
        assert_eq!(manager.rebuild_count(), 3);
        manager.validate_invariants().unwrap();
    }

    #[test]
    fn watchdog_rebuilds_when_outlier_subset_bloats_internal_subtrees() {
        let mut manager = Manager::default();
        let mut ids = Vec::with_capacity(128);
        for i in 0..128 {
            ids.push(
                manager
                    .insert_proxy(point(i as f32 * 3.), Vector::ZERO, CollisionFilter::ALL, i, i.into())
                    .unwrap(),
            );
        }
        manager.commit_updates(1.);
        let initial_rebuilds = manager.rebuild_count();
        // Drive 12 leaves in opposite directions across a wide span while leaving 116 clustered.
        for step in 1..=12 {
            let span = step as f32 * 400.;
            for (i, &id) in ids.iter().enumerate().take(12) {
                let x = if i % 2 == 0 { span } else { -span };
                manager.update_leaf(id, point(x)).unwrap();
            }
            manager.commit_updates(1.);
        }
        assert!(
            manager.rebuild_count() > initial_rebuilds,
            "outlier subset bloating internal subtrees must trigger SAH rebalance"
        );
        manager.validate_invariants().unwrap();
    }

    fn assert_same_layout(a: &Tree, b: &Tree) {
        let bits = |area: Area| (vector_bits(area.min), vector_bits(area.max));
        assert_eq!(bits(a.root_bounds()), bits(b.root_bounds()));
        assert_eq!(a.root_filter(), b.root_filter());
        assert_eq!(a.nodes(), b.nodes());
        for (i, (left, right)) in a.nodes().iter().zip(b.nodes()).enumerate() {
            for lane in 0..4 {
                assert_eq!(bits(bounds(left, lane)), bits(bounds(right, lane)));
                assert_eq!(a.mask(i, lane), b.mask(i, lane));
            }
        }
        assert_eq!(a.leaves(), b.leaves());
        for (left, right) in a.leaves().iter().zip(b.leaves()) {
            assert_eq!(bits(left.bounds), bits(right.bounds));
        }
    }

    fn scatter_leaf(id: usize, pos: usize) -> Leaf {
        let p = Vector::X * (pos % 16) as f32 + Vector::Y * (pos / 16) as f32;
        Leaf {
            bounds: Area::new(p, p + Vector::splat(5.)),
            leaf_id: id as u32,
            tie_key: id as u64 * 17,
            filter: CollisionFilter::new(
                1 << (id % 6),
                match id % 4 {
                    0 => u32::MAX,
                    1 => 0,
                    _ => 1 << (pos % 6),
                },
            ),
        }
    }

    #[test]
    fn optimized_churn_preserves_dense_indices_queries_and_replay() {
        const N: usize = 128;
        let mut plain = Manager::default();
        let mut optimized = Manager::default();
        let mut replay = Manager::default();
        let mut live = core::array::from_fn::<_, N, _>(|i| scatter_leaf(i, i));
        for manager in [&mut plain, &mut optimized, &mut replay] {
            manager.reserve(N).unwrap();
            for leaf in live {
                manager.insert_leaf(leaf).unwrap();
            }
            manager.commit_updates(1.);
        }
        for tick in 0..320usize {
            // Independent edits to the same proxy slots, with one pinned publication.
            let old = optimized.snapshot();
            for j in 0..9 {
                let i = (tick * 43 + j * 19) % N;
                let leaf = scatter_leaf(i, (tick * 13 + j * 47) % N);
                let id = DynamicProxyId(i as u32);
                if j == 0 && tick % 3 == 0 {
                    live[i] = leaf;
                    for manager in [&mut plain, &mut optimized, &mut replay] {
                        assert!(manager.remove_leaf(id));
                        assert_eq!(manager.insert_leaf(leaf).unwrap(), id);
                    }
                } else {
                    live[i].bounds = leaf.bounds;
                    for manager in [&mut plain, &mut optimized, &mut replay] {
                        manager.update_leaf(id, leaf.bounds).unwrap();
                    }
                }
            }
            let phase = Some(tick as u64);
            plain.commit_updates(1.);
            optimized.commit_updates_with_optimization(1., phase);
            replay.commit_updates_with_optimization(1., phase);
            old.validate_invariants().unwrap();
            for manager in [&plain, &optimized, &replay] {
                manager.validate_invariants().unwrap();
                assert_eq!(manager.rebuild_count(), 1);
            }
            let tree = optimized.committed();
            assert_same_layout(tree, replay.committed());
            assert_eq!(tree.leaves(), plain.committed().leaves());
            assert_eq!(optimized.links.leaf_proxy, plain.links.leaf_proxy);
            assert_eq!(optimized.moved_leaves, plain.moved_leaves);
            let query = scatter_leaf(0, (tick * 11) % N).bounds;
            let filter = if tick % 2 == 0 {
                CollisionFilter::ALL
            } else {
                CollisionFilter::new(3, 21)
            };
            let expected: Vec<_> = live
                .iter()
                .filter(|l| filter.matches(l.filter) && query.intersects(l.bounds))
                .map(|l| l.leaf_id)
                .collect();
            for mode in [SimdMode::Scalar4, SimdMode::Auto] {
                let mut actual = Vec::new();
                tree.query_aabb_with(query, filter, mode, |id| actual.push(id));
                actual.sort_unstable();
                assert_eq!(actual, expected, "tick {tick}");
            }
        }
        assert!(tree_cost(optimized.committed()) < tree_cost(plain.committed()));
    }

    #[test]
    fn reserved_storage_survives_calm_active_and_bulk_commits() {
        let mut manager = Manager::default();
        manager.reserve(128).unwrap();
        let buffers = |m: &Manager| {
            let publication = |t: &Tree| (t.nodes.as_ptr(), t.leaves.as_ptr());
            let mut trees = [
                publication(m.committed()),
                publication(m.back.as_ref().unwrap()),
            ];
            trees.sort_unstable();
            (
                trees,
                m.build.input.as_ptr(),
                m.links.node_parent.as_ptr(),
                m.links.leaf_parent.as_ptr(),
                m.links.room.as_ptr(),
                m.changes.nodes.as_ptr(),
                m.changes.leaves.as_ptr(),
                m.changes.marks.as_ptr(),
                m.dirty_nodes.as_ptr(),
            )
        };
        let reserved = buffers(&manager);
        for i in 0..128 {
            manager.insert_leaf(scatter_leaf(i, i)).unwrap();
        }
        manager.commit_updates(1.);
        for tick in 1..=64 {
            let pinned = manager.snapshot();
            manager.commit_updates_with_optimization(1., Some(tick));
            assert!(Arc::ptr_eq(&manager.front, &pinned));
            for i in 0..40 {
                let pos = (tick as usize * 31 + i * 53) % 128;
                manager
                    .update_leaf(DynamicProxyId(i as u32), scatter_leaf(i, pos).bounds)
                    .unwrap();
            }
            let ratio = if tick % 16 == 0 { 0. } else { 1. };
            manager.commit_updates_with_optimization(ratio, Some(tick));
            assert_eq!(buffers(&manager), reserved);
        }
        assert_eq!(manager.rebuild_count(), 5);
        manager.validate_invariants().unwrap();
    }
}
