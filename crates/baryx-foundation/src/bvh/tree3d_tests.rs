use super::*;

#[test]
fn deep_queries_visit_every_sibling_beyond_inline_capacity() {
    let filter = CollisionFilter::ALL;
    let mode = SimdMode::Scalar4;
    let bounds = Aabb3::new(-Vec3::ONE, Vec3::ONE);
    let leaf = Bvh4Leaf3d {
        bounds,
        filter,
        leaf_id: 7,
        tie_key: 0,
    };
    // Ordered queries descend the first tied slot, overlap queries the last.
    for spine in [0, 3] {
        let mut tree = Bvh4Tree3d::build_sah(alloc::vec![leaf;4]);
        let terminal = tree.nodes[0];
        let mut parent = 0;
        let levels = 64;
        for _ in 0..levels {
            let next = tree.nodes.len();
            for slot in 0..4 {
                tree.nodes[parent].child_id[slot] = tree.nodes.len() as u32 | ALL_FILTERS_OPEN_BIT;
                tree.nodes.push(terminal);
                tree.node_filters.push([u32::MAX; 4]);
            }
            parent = next + spine;
        }
        let expected = (levels * 3 + 1) * 4;
        let mut count = 0;
        tree.query_aabb_with(bounds, filter, mode, |_| count += 1);
        assert_eq!(count, expected);
        count = 0;
        tree.visit_ray(
            Ray3d {
                origin: Vec3::ZERO,
                dir: Vec3::X,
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
        Bvh4Tree3d::build_sah(alloc::vec![leaf]).query_cross_pairs(&tree, &mut pairs);
        assert_eq!(pairs.len(), expected);
        for dir in [Vec3::ZERO, Vec3::X, -Vec3::Y, Vec3::X + Vec3::Y] {
            count = 0;
            tree.visit_aabb_sweep_closest(bounds, dir, 1., filter, mode, |_| {
                count += 1;
                None
            });
            assert_eq!(count, expected);
        }
    }
}

#[test]
fn deep_four_way_stack_and_bounded_publications() {
    use crate::bvh::{Bvh4Tree3d as Published, DynamicBvh4_3d};
    const { assert!(crate::bvh::TRAVERSAL_STACK_CAP >= 64) };
    let mode = SimdMode::Scalar4;
    let filter = CollisionFilter::ALL;
    let bounds = Aabb3::new(Vec3::splat(-1.), Vec3::splat(1.));
    let leaf = Bvh4Leaf3d {
        bounds,
        filter,
        leaf_id: 5,
        tie_key: 1,
    };
    let ray = Ray3d {
        origin: Vec3::X * -3.,
        dir: Vec3::X,
        max_t: 10.,
    };
    let mut tree = Bvh4Tree3d::build_sah(alloc::vec![leaf; 4]);
    let terminal = tree.nodes[0];
    let mut parent = 0;
    for _ in 0..36 {
        for slot in 0..4 {
            tree.nodes[parent].child_id[slot] = tree.nodes.len() as u32 | ALL_FILTERS_OPEN_BIT;
            tree.nodes.push(terminal);
            tree.node_filters.push([u32::MAX; 4]);
        }
        parent = tree.nodes.len() - 1;
    }
    let mut count = 0;
    tree.cast_ray(ray, filter, mode, |_, _, _| {
        count += 1;
        None
    });
    assert_eq!(count, (36 * 3 + 1) * 4);
    let mut visits = 0;
    tree.cast_aabb_sweep(bounds, Vec3::X, 1., filter, mode, |_, _, _| {
        visits += 1;
        None
    });
    assert_eq!(visits, count);
    let mut closest = 0;
    tree.visit_aabb_sweep_closest(bounds, Vec3::X, 1., filter, mode, |_| {
        closest += 1;
        None
    });
    assert_eq!(closest, count);
    let mut dynamic = DynamicBvh4_3d::new(0.);
    dynamic
        .insert_proxy(bounds, Vec3::ZERO, filter, 5, 1)
        .unwrap();
    dynamic.commit_updates(0.);
    let sah = Published::build_sah(alloc::vec![leaf]);
    for published in [&sah, dynamic.committed()] {
        assert!(
            published
                .cast_ray_bounded(ray, 1., filter, mode, |_, _, _| Some(2.))
                .is_none()
        );
        let hit = published
            .cast_ray_bounded(ray, 2., filter, mode, |_, _, best| {
                assert_eq!(best, 10.);
                Some(2.)
            })
            .unwrap();
        assert_eq!(hit.leaf_id, 5);
        assert!(
            published
                .cast_ray_bounded(ray, 2., filter, mode, |_, _, _| Some(2.5))
                .is_none()
        );
    }
}
use alloc::collections::BTreeSet;
use alloc::vec;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    let u = ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32);
    lo + u * (hi - lo)
}

#[test]
fn self_pairs_and_aabb_query_match_brute_force_oracle_with_bilateral_filters() {
    let mut rng = 0xB4A9_3D01_u64;
    let mut leaves = Vec::new();
    for id in 0..96u32 {
        let p = Vec3::new(
            rand_f32(&mut rng, -20.0, 20.0),
            rand_f32(&mut rng, -20.0, 20.0),
            rand_f32(&mut rng, -20.0, 20.0),
        );
        let h = Vec3::splat(rand_f32(&mut rng, 0.5, 3.0));
        let mem = 1u32 << (id % 6);
        let fil = if id % 5 == 0 {
            u32::MAX
        } else {
            (1u32 << ((id + 1) % 6)) | (1u32 << (id % 6))
        };
        leaves.push(Bvh4Leaf3d {
            bounds: Aabb3::new(p - h, p + h),
            leaf_id: id,
            tie_key: (id as u64) * 17,
            filter: CollisionFilter::new(mem, fil),
        });
    }

    let tree = Bvh4Tree3d::build_sah(leaves.clone());
    let mut got_pairs = Vec::new();
    tree.query_self_pairs(&mut got_pairs);

    // Ensure zero duplicates and 100% recall against O(N^2) brute force.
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
    let got_set: BTreeSet<(u32, u32)> = got_pairs.iter().copied().collect();
    assert_eq!(
        got_pairs.len(),
        got_set.len(),
        "BVTT emitted duplicate pairs"
    );
    assert_eq!(got_set, expected);

    // Verify Scalar4 == Wide4 on filtered AABB query.
    let query_box = Aabb3::new(Vec3::splat(-8.0), Vec3::splat(8.0));
    let qf = CollisionFilter::new(1 << 2, (1 << 1) | (1 << 2));
    let mut hits_s = Vec::new();
    let mut hits_w = Vec::new();
    tree.query_aabb(query_box, qf, SimdMode::Scalar4, &mut hits_s);
    tree.query_aabb(query_box, qf, SimdMode::Wide4, &mut hits_w);
    hits_s.sort_unstable();
    hits_w.sort_unstable();
    assert_eq!(hits_s, hits_w);

    let mut oracle_aabb: Vec<u32> = leaves
        .iter()
        .filter(|l| l.filter.matches(qf) && l.bounds.intersects(query_box))
        .map(|l| l.leaf_id)
        .collect();
    oracle_aabb.sort_unstable();
    assert_eq!(hits_w, oracle_aabb);
}

#[test]
fn tiny_nonzero_direction_crosses_slab() {
    let bounds = Aabb3::new(Vec3::new(0.5, -1.0, -1.0), Vec3::new(1.5, 1.0, 1.0));
    let tree = Bvh4Tree3d::build_sah(alloc::vec![Bvh4Leaf3d {
        bounds,
        filter: CollisionFilter::ALL,
        leaf_id: 17,
        tie_key: 0
    }]);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let ray = Ray3d {
            origin: Vec3::ZERO,
            dir: Vec3::new(1.0e-20, -0.0, 0.0),
            max_t: 1.0e20,
        };
        let hit = tree
            .cast_ray(ray, CollisionFilter::ALL, mode, |_, t, _| Some(t))
            .unwrap();
        assert_eq!(hit.leaf_id, 17);
        assert!(hit.t > 0.0 && hit.t <= ray.max_t);
        let point = Aabb3::new(ray.origin, ray.origin);
        let sweep = tree
            .cast_aabb_sweep(
                point,
                ray.dir,
                ray.max_t,
                CollisionFilter::ALL,
                mode,
                |_, t, _| Some(t),
            )
            .unwrap();
        assert_eq!(hit, sweep);
        let stationary = Ray3d {
            dir: Vec3::ZERO,
            ..ray
        };
        assert!(
            tree.cast_ray(stationary, CollisionFilter::ALL, mode, |_, t, _| Some(t))
                .is_none()
        );
    }
}
#[test]
fn bvh3d_rays_narrow_overflowing_slab_entries_conservatively() {
    let lo = 2.0e38;
    let hi = 3.0e38;
    let tree = Bvh4Tree3d::build_sah(vec![Bvh4Leaf3d {
        bounds: Aabb3::new(Vec3::new(-1.0, lo, -1.0), Vec3::new(1.0, hi, 1.0)),
        leaf_id: 7,
        tie_key: 0,
        filter: CollisionFilter::ALL,
    }]);
    let ray = Ray3d {
        origin: Vec3::new(0.0, -lo, 0.0),
        dir: Vec3::new(0.0, hi, 0.0),
        max_t: 2.0,
    };
    let exact_entry = (f64::from(lo) - f64::from(ray.origin.y)) / f64::from(ray.dir.y);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = tree
            .cast_ray(ray, CollisionFilter::ALL, mode, |_, entry, _| Some(entry))
            .expect("expected a hit at finite distance");
        assert_eq!(hit.leaf_id, 7);
        assert!(f64::from(hit.t) <= exact_entry);
        assert!(f64::from(hit.t.next_up()) > exact_entry);
    }
}

#[test]
fn raycast_breaks_equidistant_ties_deterministically_and_handles_100000km_f64_chunk() {
    // Two identical overlapping boxes at identical t=2.0 with reversed insertion vs tie_key.
    let leaves = vec![
        Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
            leaf_id: 10,
            tie_key: 200,
            filter: CollisionFilter::ALL,
        },
        Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
            leaf_id: 20,
            tie_key: 50,
            filter: CollisionFilter::ALL,
        },
    ];

    // Place chunk at 100,000 km (`1e8 m`) where raw f32 ULP would be ~8 m!
    let chunk_origin = DVec3::new(100_000_000.0, 0.0, 0.0);
    let chunk = StaticChunkBvh4_3d::prepare(chunk_origin, leaves);

    let hit_s = chunk
        .cast_ray_f64(
            DVec3::new(100_000_000.0, 0.0, 0.0),
            Vec3::X,
            10.0,
            CollisionFilter::ALL,
            SimdMode::Scalar4,
            |_leaf, t, _best| Some(t),
        )
        .expect("expected hit");
    let hit_w = chunk
        .cast_ray_f64(
            DVec3::new(100_000_000.0, 0.0, 0.0),
            Vec3::X,
            10.0,
            CollisionFilter::ALL,
            SimdMode::Wide4,
            |_leaf, t, _best| Some(t),
        )
        .expect("expected hit");

    assert_eq!(hit_s, hit_w);
    assert_eq!(hit_w.leaf_id, 20, "lowest tie_key must win equidistant tie");
    assert_eq!(hit_w.t, 2.0);
}

#[test]
fn rebased_f64_ray_distinguishes_1mm_surfaces_from_50km_away() {
    // Two leaves at x = 2.000 m and x = 2.001 m inside a chunk; put smaller tie_key on the
    // FARTHER leaf so collapsing distances to f32(50002.0) would pick the wrong leaf!
    let leaves = vec![
        Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(2.000, -1.0, -1.0), Vec3::new(2.0005, 1.0, 1.0)),
            leaf_id: 1,
            tie_key: 999,
            filter: CollisionFilter::ALL,
        },
        Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(2.001, -1.0, -1.0), Vec3::new(2.0015, 1.0, 1.0)),
            leaf_id: 2,
            tie_key: 1,
            filter: CollisionFilter::ALL,
        },
    ];
    let chunk_origin = DVec3::new(100_000_000.0, 0.0, 0.0);
    let chunk = StaticChunkBvh4_3d::prepare(chunk_origin, leaves);
    let ray_origin = DVec3::new(100_000_000.0 - 50_000.0, 0.0, 0.0);

    let hit = chunk
        .cast_ray_f64_rebased(
            ray_origin,
            Vec3::X,
            60_000.0,
            CollisionFilter::ALL,
            SimdMode::Wide4,
            |_leaf, _rebased_o, entry_t, _best| Some(entry_t),
        )
        .expect("expected 50 km far ray hit");
    assert_eq!(hit.leaf_id, 1, "nearer 2.000 m leaf must beat 2.001 m leaf");
    assert!(
        crate::math::abs_f64(hit.t - 50_002.0) < 1.0e-4,
        "t={}",
        hit.t
    );
}

fn brute_force_sweep_entry(bounds: Aabb3, dir: Vec3, max_t: f32, leaf: Aabb3) -> Option<f64> {
    let mut enter = 0.0_f64;
    let mut exit = f64::from(max_t);
    for (q_lo, q_hi, d, b_lo, b_hi) in [
        (bounds.min.x, bounds.max.x, dir.x, leaf.min.x, leaf.max.x),
        (bounds.min.y, bounds.max.y, dir.y, leaf.min.y, leaf.max.y),
        (bounds.min.z, bounds.max.z, dir.z, leaf.min.z, leaf.max.z),
    ] {
        let lo = f64::from(b_lo) - f64::from(q_hi);
        let hi = f64::from(b_hi) - f64::from(q_lo);
        if d == 0.0 {
            if lo > 0.0 || hi < 0.0 {
                return None;
            }
        } else {
            let d64 = f64::from(d);
            let (t0, t1) = if d64 > 0.0 {
                (lo / d64, hi / d64)
            } else {
                (hi / d64, lo / d64)
            };
            enter = crate::math::max_f64(enter, t0);
            exit = crate::math::min_f64(exit, t1);
            if enter > exit {
                return None;
            }
        }
    }
    Some(enter)
}

#[test]
fn aabb_sweep_matches_brute_force_oracle_across_axial_diagonal_stationary_and_filters() {
    let mut rng = 0x5EED_C495_3D01_u64;
    let mut leaves = Vec::new();
    for id in 0..128u32 {
        let p = Vec3::new(
            rand_f32(&mut rng, -25.0, 25.0),
            rand_f32(&mut rng, -25.0, 25.0),
            rand_f32(&mut rng, -25.0, 25.0),
        );
        let h = Vec3::new(
            rand_f32(&mut rng, 0.3, 2.0),
            rand_f32(&mut rng, 0.3, 2.0),
            rand_f32(&mut rng, 0.3, 2.0),
        );
        let mem = 1u32 << (id % 6);
        let fil = match id % 7 {
            0 => 0,
            1 => u32::MAX,
            _ => (1u32 << (id % 6)) | (1u32 << ((id + 2) % 6)),
        };
        leaves.push(Bvh4Leaf3d {
            bounds: Aabb3::new(p - h, p + h),
            leaf_id: id,
            tie_key: u64::from(id) * 13 + 7,
            filter: CollisionFilter::new(mem, fil),
        });
    }
    let tree = Bvh4Tree3d::build_sah(leaves.clone());
    let dirs = [
        Vec3::new(0.0, -30.0, 0.0),
        Vec3::new(0.0, 30.0, 0.0),
        Vec3::new(25.0, 0.0, 0.0),
        Vec3::new(-25.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 20.0),
        Vec3::new(0.0, 0.0, -20.0),
        Vec3::new(15.0, -18.0, 9.0),
        Vec3::new(-12.0, -7.0, -14.0),
        Vec3::ZERO,
    ];
    let filters = [
        CollisionFilter::ALL,
        CollisionFilter::new(1 << 2, (1 << 2) | (1 << 4)),
        CollisionFilter::new(1 << 0, 1 << 0),
    ];

    for (case_idx, &dir) in dirs.iter().enumerate() {
        for &filter in &filters {
            let c = Vec3::new(
                rand_f32(&mut rng, -15.0, 15.0),
                rand_f32(&mut rng, -15.0, 15.0),
                rand_f32(&mut rng, -15.0, 15.0),
            );
            let ext = Vec3::new(0.25, 0.45, 0.25);
            let qbox = Aabb3::new(c - ext, c + ext);
            let max_t = if case_idx == dirs.len() - 1 { 0.0 } else { 1.0 };

            let mut oracle: Option<(f64, u64, u32)> = None;
            for leaf in &leaves {
                if !leaf.filter.matches(filter) {
                    continue;
                }
                if let Some(t) = brute_force_sweep_entry(qbox, dir, max_t, leaf.bounds) {
                    let cand = (t, leaf.tie_key, leaf.leaf_id);
                    if oracle.is_none_or(|prev| {
                        cand.0
                            .total_cmp(&prev.0)
                            .then((cand.1, cand.2).cmp(&(prev.1, prev.2)))
                            .is_lt()
                    }) {
                        oracle = Some(cand);
                    }
                }
            }

            let eval = |leaf: &Bvh4Leaf3d, _entry: f32, best_t: f32| -> Option<f32> {
                let t = brute_force_sweep_entry(qbox, dir, best_t, leaf.bounds)?;
                let tf = narrow_down_f32(t);
                (tf <= best_t).then_some(tf)
            };
            let hit_s = tree.cast_aabb_sweep(qbox, dir, max_t, filter, SimdMode::Scalar4, eval);
            let hit_w = tree.cast_aabb_sweep(qbox, dir, max_t, filter, SimdMode::Wide4, eval);
            assert_eq!(hit_s, hit_w, "Scalar4 vs Wide4 mismatch on case {case_idx}");

            // Verify visit_aabb_sweep_closest finds the exact same winner as oracle.
            let mut visit_best_s: Option<(f64, u64, u32)> = None;
            let mut visit_best_w: Option<(f64, u64, u32)> = None;
            for (mode, dst) in [
                (SimdMode::Scalar4, &mut visit_best_s),
                (SimdMode::Wide4, &mut visit_best_w),
            ] {
                tree.visit_aabb_sweep_closest(qbox, dir, max_t, filter, mode, |id| {
                    let leaf = &leaves[id as usize];
                    assert!(leaf.filter.matches(filter));
                    let t = brute_force_sweep_entry(qbox, dir, max_t, leaf.bounds)?;
                    let cand = (t, leaf.tie_key, leaf.leaf_id);
                    if dst.is_none_or(|prev| {
                        cand.0
                            .total_cmp(&prev.0)
                            .then((cand.1, cand.2).cmp(&(prev.1, prev.2)))
                            .is_lt()
                    }) {
                        *dst = Some(cand);
                    }
                    dst.map(|b| narrow_up_f32(b.0))
                });
            }
            assert_eq!(visit_best_s, visit_best_w);
            assert_eq!(
                visit_best_w, oracle,
                "visit oracle mismatch on case {case_idx}"
            );
            match (hit_w, oracle) {
                (None, None) => {}
                (Some(h), Some((ot, _, _))) => {
                    assert!(
                        crate::math::abs_f64(f64::from(h.t) - ot) <= 1.0e-5,
                        "{h:?} vs {ot}"
                    );
                }
                other => panic!("hit/miss mismatch on case {case_idx}: {other:?}"),
            }
        }
    }
}

#[test]
fn aabb_sweep_handles_overflowing_extreme_slabs_and_equidistant_ties() {
    let lo = 2.0e38;
    let hi = 3.0e38;
    let tree = Bvh4Tree3d::build_sah(vec![Bvh4Leaf3d {
        bounds: Aabb3::new(Vec3::new(-1.0, lo, -1.0), Vec3::new(1.0, hi, 1.0)),
        leaf_id: 9,
        tie_key: 0,
        filter: CollisionFilter::ALL,
    }]);
    let qbox = Aabb3::new(
        Vec3::new(-0.2, -lo - 1.0, -0.2),
        Vec3::new(0.2, -lo + 1.0, 0.2),
    );
    let dir = Vec3::new(1.0e-6, hi, 0.0);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = tree
            .cast_aabb_sweep(qbox, dir, 2.0, CollisionFilter::ALL, mode, |_, entry, _| {
                Some(entry)
            })
            .expect("expected extreme slab sweep hit");
        assert_eq!(hit.leaf_id, 9);
        assert!(hit.t.is_finite() && hit.t > 1.0 && hit.t < 2.0);
    }

    // Equidistant ties must pick the lowest (tie_key, leaf_id).
    let tied = Bvh4Tree3d::build_sah(vec![
        Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
            leaf_id: 10,
            tie_key: 200,
            filter: CollisionFilter::ALL,
        },
        Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
            leaf_id: 20,
            tie_key: 50,
            filter: CollisionFilter::ALL,
        },
    ]);
    let q = Aabb3::new(Vec3::splat(-0.5), Vec3::splat(0.5));
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = tied
            .cast_aabb_sweep(
                q,
                Vec3::X * 10.0,
                1.0,
                CollisionFilter::ALL,
                mode,
                |_, t, _| Some(t),
            )
            .expect("expected tied sweep hit");
        assert_eq!(hit.leaf_id, 20);
        assert_eq!(hit.t, narrow_down_f32(1.5 / 10.));
    }
}

#[test]
fn grazing_at_half_the_smallest_subnormal_survives_simd_pruning() {
    // Both true times are 2^-150. Multiplying by the rounded reciprocal
    // of 3 rounds entry up to 2^-149, while the exact exit rounds to zero.
    let scale = (1u32 << 30) as f32;
    let distance = 0.5 * (f32::from_bits(1) * scale);
    let filter = CollisionFilter::ALL;
    let leaf = Bvh4Leaf3d {
        bounds: Aabb3::new(
            Vec3::new(3. * distance, -1., -1.),
            Vec3::new(1., distance, 1.),
        ),
        leaf_id: 7,
        tie_key: 1,
        filter,
    };
    // Clipping to the rounded zero must preserve the exact tie.
    let tree = Bvh4Tree3d::build_sah(alloc::vec![
        leaf,
        Bvh4Leaf3d {
            leaf_id: 8,
            tie_key: 0,
            ..leaf
        }
    ]);
    let ray = Ray3d {
        origin: Vec3::ZERO,
        dir: Vec3::new(3., 1., 0.) * scale,
        max_t: f32::from_bits(1),
    };
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = tree.cast_ray(ray, filter, mode, |_, t, _| Some(t)).unwrap();
        assert_eq!(hit.t, 0.);
        assert_eq!(hit.leaf_id, 8);
        assert!(
            tree.cast_ray(Ray3d { max_t: 0., ..ray }, filter, mode, |_, t, _| Some(t))
                .is_none()
        );
    }
}

#[test]
fn refined_hit_preserves_rounded_tie_at_a_later_slab_entry() {
    let filter = CollisionFilter::ALL;
    let leaf = |x, leaf_id| Bvh4Leaf3d {
        bounds: Aabb3::new(Vec3::new(x, -1., -1.), Vec3::new(2., 1., 1.)),
        leaf_id,
        tie_key: 0,
        filter,
    };
    let tree = Bvh4Tree3d::build_sah(alloc::vec![leaf(0., 1), leaf(1., 0)]);
    let ray = Ray3d {
        origin: Vec3::ZERO,
        dir: Vec3::X * 25.,
        max_t: 1.,
    };
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = tree
            .cast_ray(ray, filter, mode, |_, _, _| Some(1. / 25.))
            .unwrap();
        assert_eq!(hit.leaf_id, 0);
    }
}

include!("tree_ray_tests.rs");

#[test]
fn all_query_rejects_either_zero_mask_after_slot_refit() {
    let bounds = Aabb3::new(-Vec3::ONE, Vec3::ONE);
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
fn bfs_top_levels_preserve_parent_before_child_and_slot_queries_match_leaf_ids() {
    let mut leaves = Vec::new();
    for z in 0..8 {
        for y in 0..4 {
            for x in 0..8 {
                let p = Vec3::new(x as f32 * 2.0, y as f32 * 2.0, z as f32 * 2.0);
                let id = ((z * 4 + y) * 8 + x) as u32;
                let filter = if id == 33 {
                    CollisionFilter::NONE
                } else {
                    CollisionFilter::new(1 << (id % 3), 0b111)
                };
                leaves.push(Leaf {
                    bounds: Aabb3::new(p - Vec3::splat(0.4), p + Vec3::splat(0.4)),
                    leaf_id: id + 1000,
                    tie_key: u64::from(id),
                    filter,
                });
            }
        }
    }
    let tree_mixed = Tree::build_sah(leaves.clone());
    assert!(!tree_mixed.nodes.all_leaves_accept_all_filters);
    // Verify parent_idx < child_idx for every internal edge (required by DynamicBvh4::rebuild)
    // and that levels 0..=3 occupy a contiguous prefix at nodes[0..85].
    assert!(tree_mixed.nodes().len() > 20);
    for (p_idx, node) in tree_mixed.nodes().iter().enumerate() {
        for cid in node.child_id {
            if cid != EMPTY_SLOT && cid & IS_LEAF_BIT == 0 {
                let c_idx = (cid & CHILD_INDEX_MASK) as usize;
                assert!(
                    c_idx > p_idx,
                    "parent {p_idx} must precede child {c_idx} for reverse-order refit"
                );
            }
        }
    }
    let mut bfs_check = alloc::vec![(0usize, 0usize)];
    let mut head = 0;
    let mut max_top_idx = 0usize;
    let mut top_count = 0usize;
    while head < bfs_check.len() {
        let (idx, depth) = bfs_check[head];
        head += 1;
        if depth <= 3 {
            top_count += 1;
            max_top_idx = max_top_idx.max(idx);
            if depth < 3 {
                for cid in tree_mixed.nodes()[idx].child_id {
                    if cid != EMPTY_SLOT && cid & IS_LEAF_BIT == 0 {
                        bfs_check.push(((cid & CHILD_INDEX_MASK) as usize, depth + 1));
                    }
                }
            }
        }
    }
    assert_eq!(max_top_idx + 1, top_count);
    assert!(top_count <= 85);

    for l in &mut leaves {
        l.filter = CollisionFilter::ALL;
    }
    let tree_open = Tree::build_sah(leaves);
    assert!(tree_open.nodes.all_leaves_accept_all_filters);
    let tree_one = Tree::build_sah(alloc::vec![Leaf {
        bounds: Aabb3::new(Vec3::ZERO, Vec3::ONE),
        leaf_id: 99,
        tie_key: 1,
        filter: CollisionFilter::ALL,
    }]);

    let query_box = Aabb3::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(5.0, 5.0, 5.0));
    for tree in [&tree_mixed, &tree_open, &tree_one] {
        for filter in [CollisionFilter::ALL, CollisionFilter::new(0b111, 0b010)] {
            for mode in [
                SimdMode::Scalar4,
                SimdMode::Wide4,
                SimdMode::Auto,
                #[cfg(target_arch = "x86_64")]
                SimdMode::Avx2,
            ] {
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
                    Vec3::X,
                    -Vec3::X,
                    Vec3::Y,
                    -Vec3::Y,
                    Vec3::Z,
                    -Vec3::Z,
                    Vec3::new(1.0, -0.5, 0.75),
                    Vec3::ZERO,
                ] {
                    let start = Aabb3::new(Vec3::new(-0.2, 6.0, 0.1), Vec3::new(0.2, 6.2, 0.5));
                    let mut ids = Vec::new();
                    tree.visit_aabb_sweep_closest(start, dir, 25.0, filter, mode, |id| {
                        ids.push(id);
                        None
                    });
                    let mut slot_ids = Vec::new();
                    tree.visit_aabb_sweep_closest_slots(start, dir, 25.0, filter, mode, |slot| {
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
fn partial_open_query_filter_enforces_bilateral_leaf_rejection() {
    // Regression: query `(u32::MAX, 1)` against leaves `(1, 0)` and `(1, 1)` must reject `(1, 0)`
    // across oblique rays, axial rays, and zero-length overlap queries for both ID & slot visitors.
    let leaves = vec![
        Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(1.5, 1.5, -0.5), Vec3::new(2.5, 2.5, 0.5)),
            leaf_id: 0,
            tie_key: 0,
            filter: CollisionFilter::new(1, 0),
        },
        Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(3.5, 3.5, -0.5), Vec3::new(4.5, 4.5, 0.5)),
            leaf_id: 1,
            tie_key: 1,
            filter: CollisionFilter::new(1, 1),
        },
    ];
    let tree = Bvh4Tree3d::build_sah(leaves);
    let query_filter = CollisionFilter::new(u32::MAX, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for (start, dir, max_t) in [
            (
                Aabb3::new(Vec3::ZERO, Vec3::ZERO),
                Vec3::new(1.0, 1.0, 0.0),
                10.0,
            ),
            (
                Aabb3::new(Vec3::new(1.0, 1.0, -1.0), Vec3::new(5.0, 5.0, 1.0)),
                Vec3::ZERO,
                0.0,
            ),
            (
                Aabb3::new(Vec3::new(1.0, 1.0, -1.0), Vec3::new(5.0, 5.0, 1.0)),
                Vec3::new(1.0, 1.0, 0.0),
                0.0,
            ),
        ] {
            let mut ids = Vec::new();
            tree.visit_aabb_sweep_closest(start, dir, max_t, query_filter, mode, |id| {
                ids.push(id);
                None
            });
            let mut slot_ids = Vec::new();
            tree.visit_aabb_sweep_closest_slots(start, dir, max_t, query_filter, mode, |slot| {
                slot_ids.push(tree.leaves()[slot as usize].leaf_id);
                None
            });
            assert_eq!(ids, vec![1], "id visitor failed mode={mode:?} dir={dir:?}");
            assert_eq!(
                slot_ids,
                vec![1],
                "slot visitor failed mode={mode:?} dir={dir:?}"
            );
        }
    }
}
