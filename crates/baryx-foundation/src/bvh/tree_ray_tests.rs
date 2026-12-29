// Project the same slab fixtures onto the active tree dimension.
fn xyz(x: f32, y: f32, z: f32) -> Vector {
    vector(core::array::from_fn(|i| [x, y, z][i]))
}

#[test]
fn downward_rounding_cannot_admit_an_entry_past_the_clip() {
    let filter = CollisionFilter::ALL;
    let tree = Tree::build_sah(alloc::vec![Leaf {
        bounds: Area::new(xyz(1., -1., -1.), xyz(2., 1., 1.)),
        leaf_id: 7,
        tie_key: 1,
        filter,
    }]);
    let ray = Ray {
        origin: Vector::ZERO,
        dir: Vector::X * 3.,
        max_t: f32::from_bits(0x3eaaaaaa),
    };
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        assert!(
            tree.cast_ray(ray, filter, mode, |_, t, _| Some(t))
                .is_none()
        );
        let longer = Ray { max_t: 1., ..ray };
        assert!(
            tree.cast_ray_bounded(longer, ray.max_t, filter, mode, |_, t, _| Some(t))
                .is_none()
        );
    }
}

#[test]
fn rebased_rays_keep_grazing_corners_exact_endpoints_and_initial_overlap() {
    let filter = CollisionFilter::ALL;
    let corner = Area::new(xyz(0., -2., -1.), xyz(1., -1., 1.));
    let slab = Area::new(xyz(1. / 256., -1., -1.), Vector::ONE);
    let end = 50_000. + 1. / 256.;
    for (bounds, origin, dir, max_t, expected) in [
        (
            corner,
            DVector::X * -50_000. + DVector::Y * -50_001.,
            Vector::X + Vector::Y,
            50_000.8,
            50_000.,
        ),
        (slab, DVector::X * -50_000., Vector::X, end, end),
        (slab, DVector::X * 0.5, Vector::ZERO, 1e40, 0.),
        (slab, DVector::X * 0.5, Vector::X * 1e-40, 1e40, 0.),
    ] {
        let chunk = Chunk::prepare(
            DVector::ZERO,
            alloc::vec![Leaf {
                bounds,
                leaf_id: 7,
                tie_key: 1,
                filter,
            }],
        );
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let hit = chunk
                .cast_ray_f64_rebased(origin, dir, max_t, filter, mode, |_, _, entry, _| {
                    Some(entry)
                })
                .unwrap();
            if bounds == corner {
                // The callback returns the lower f32 neighbor of a local
                // entry near 0.001. The global error is at most one local ULP.
                assert!(
                    (0.0..=f64::from(0.001_f32.next_up() - 0.001)).contains(&(expected - hit.t))
                );
            } else {
                assert_eq!(hit.t, expected);
            }
        }
    }
}

#[test]
fn rebased_ray_includes_only_hits_within_the_closed_global_interval() {
    let filter = CollisionFilter::ALL;
    let chunk = Chunk::prepare(
        DVector::ZERO,
        alloc::vec![Leaf {
            bounds: Area::new(xyz(2., -1., -1.), xyz(3., 1., 1.)),
            leaf_id: 7,
            tie_key: 1,
            filter,
        }],
    );
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let cast = |max_t| {
            chunk.cast_ray_f64_rebased(
                DVector::X * -49_998.,
                Vector::X,
                max_t,
                filter,
                mode,
                |_, _, entry, _| Some(entry),
            )
        };
        assert_eq!(cast(50_000.).unwrap().t, 50_000.);
        assert!(cast(50_000_f64.next_down()).is_none());
    }
}

#[test]
fn ray_exact_endpoint_does_not_drop_internal_nodes_across_leaf_counts_and_simd() {
    // Exact CPR-P1-1 repro: 5.25 * f32(1/7) rounds to 0.7500000596 > max_t (0.75).
    // Internal-node stack push must use padded_limit(best_t) so >4 leaf trees never drop
    // exact endpoint hits, while leaf evaluation still enforces strict unpadded `<= max_t`.
    let ray = Ray {
        origin: Vector::ZERO,
        dir: Vector::X * 7.,
        max_t: 0.75,
    };
    let bounds = Area::new(xyz(5.25, -1.0, -1.), xyz(6.25, 1.0, 1.));
    let modes = [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
        SimdMode::Auto,
    ];
    for count in [4usize, 5, 8, 16] {
        let leaves: Vec<Leaf> = (0..count)
            .map(|i| Leaf {
                bounds,
                leaf_id: (count - i) as u32,
                tie_key: (count - i) as u64,
                filter: CollisionFilter::ALL,
            })
            .collect();
        let tree = Tree::build_sah(leaves);
        for mode in modes {
            // Exact analytical hit at t = 5.25 / 7.0 == 0.75 must be found with deterministic
            // lowest `(tie_key, leaf_id) == (1, 1)` tie-breaking.
            let hit = tree
                .cast_ray(ray, CollisionFilter::ALL, mode, |_, _, _| Some(0.75))
                .unwrap_or_else(|| {
                    panic!("dropped exact endpoint hit for count={count}, mode={mode:?}")
                });
            assert_eq!(hit.t, 0.75);
            assert_eq!(hit.leaf_id, 1);
            assert_eq!(hit.tie_key, 1);

            // Strictly beyond `max_t` must still be rejected by unpadded leaf check.
            let miss = tree.cast_ray(ray, CollisionFilter::ALL, mode, |_, _, _| {
                Some(f32::from_bits(0.75f32.to_bits() + 1))
            });
            assert!(
                miss.is_none(),
                "leaf beyond max_t must miss for count={count}, mode={mode:?}"
            );
        }
    }
}

#[test]
fn mixed_normal_and_wide_axes_do_not_drop_exact_grazing_point_leaf() {
    let y_dir = f32::from_bits((127 + 127) << 23);
    let y_pt = 3. * f32::from_bits((127 + 125) << 23);
    let pt = xyz(5.25, y_pt, 0.);
    let tree = Tree::build_sah(alloc::vec![Leaf {
        bounds: Area::new(pt, pt),
        leaf_id: 9,
        tie_key: 1,
        filter: CollisionFilter::ALL,
    }]);
    let ray = Ray {
        origin: Vector::ZERO,
        dir: xyz(7., y_dir, 0.),
        max_t: 1.,
    };
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = tree
            .cast_ray(ray, CollisionFilter::ALL, mode, |_, _, _| Some(0.75))
            .expect("mixed normal+wide axis ray must not miss exact grazing point leaf");
        assert_eq!(hit.leaf_id, 9);
        assert_eq!(hit.t, 0.75);
    }
}

#[test]
fn rebased_exact_diagonal_grazing_point_leaf_is_preserved() {
    let eps = f32::from_bits((127 - 24) << 23);
    let pt = xyz(3. * eps, 7. * eps, 0.);
    let chunk = Chunk::prepare(
        DVector::ZERO,
        alloc::vec![Leaf {
            bounds: Area::new(pt, pt),
            leaf_id: 11,
            tie_key: 1,
            filter: CollisionFilter::ALL,
        }],
    );
    let origin = DVector::X * -3e8 + DVector::Y * -7e8;
    let dir = xyz(3., 7., 0.);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = chunk
            .cast_ray_f64_rebased(origin, dir, 2e8, CollisionFilter::ALL, mode, |_, _, t, _| {
                Some(t)
            })
            .expect("rebased diagonal ray must not drop exact grazing point leaf");
        assert_eq!(hit.leaf_id, 11);
    }
}

#[test]
fn wide_single_leaf_hit_past_f32_max_parameter_is_visited() {
    let dir = Vector::X * 1e-37;
    let bounds = Area::new(xyz(0., 0., 0.), xyz(100., 1., 1.));
    let chunk = Chunk::prepare(
        DVector::ZERO,
        alloc::vec![Leaf {
            bounds,
            leaf_id: 42,
            tie_key: 1,
            filter: CollisionFilter::ALL,
        }],
    );
    let target_x = 100.0f32;
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = chunk
            .cast_ray_f64_rebased(
                DVector::ZERO,
                dir,
                1e40,
                CollisionFilter::ALL,
                mode,
                |_, origin, _, limit| {
                    let t = (target_x - origin.x) / dir.x;
                    (t >= 0. && t <= limit).then_some(t)
                },
            )
            .expect("hit at x=100 inside large single leaf must not be truncated at f32::MAX");
        assert_eq!(hit.leaf_id, 42);
        assert!((hit.t - 100.0 / f64::from(dir.x)).abs() <= 1e33);
    }
}

#[test]
fn distant_rebase_preserves_tied_leaf_without_rounding_offset_up() {
    let chunk = Chunk::prepare(
        DVector::ZERO,
        alloc::vec![
            Leaf {
                bounds: Area::new(xyz(0., -1., -1.), xyz(1., 1., 1.)),
                leaf_id: 2,
                tie_key: 2,
                filter: CollisionFilter::ALL,
            },
            Leaf {
                bounds: Area::new(xyz(0., -1., -1.), xyz(1., 1., 1.)),
                leaf_id: 1,
                tie_key: 1,
                filter: CollisionFilter::ALL,
            },
        ],
    );
    let origin = DVector::X * -1e20;
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        let hit = chunk
            .cast_ray_f64_rebased(
                origin,
                Vector::X,
                1.0001e20,
                CollisionFilter::ALL,
                mode,
                |_, _, entry, _| Some(entry),
            )
            .unwrap();
        assert_eq!(hit.tie_key, 1);
        assert_eq!(hit.leaf_id, 1);
    }
}
