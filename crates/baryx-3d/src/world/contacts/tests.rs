use super::*;

#[test]
fn expanding_margin_rediscovers_awake_pairs_on_config_and_restore() {
    let small = SolverConfig {
        speculative_distance: 0.005,
        ..Default::default()
    };
    let large = SolverConfig {
        speculative_distance: 0.15,
        ..small
    };
    let mut w = World3d::try_with_config(Vec3::ZERO, small).unwrap();
    for x in [0., 1.125] {
        let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::X * x)).unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
    }
    w.sync_queries().unwrap();
    assert!(w.broad.keys.is_empty());
    let mut original = World3dSnapshot::default();
    w.capture_snapshot(&mut original);
    w.set_config(large).unwrap();
    let mut expanded = World3dSnapshot::default();
    w.capture_snapshot(&mut expanded);
    w.sync_queries().unwrap();
    assert_eq!(w.broad.keys.len(), 1);
    // Start with tight proxies in a fresh tree. Shrinking an existing fat
    // proxy may legitimately retain a superset of the candidate pairs.
    let mut w = World3d::new();
    w.restore_snapshot(&original).unwrap();
    assert!(w.broad.keys.is_empty());
    assert!(w.s.shapes.shares_directory_with(&expanded.state().shapes));
    w.restore_snapshot(&expanded).unwrap();
    assert_eq!(w.broad.keys.len(), 1);
    w.step(1. / 60.).unwrap();
    assert_eq!(w.s.contacts.len(), 1);
}

#[cfg(feature = "std")]
#[test]
fn sparse_hull_directory_first_contact_is_allocation_free() {
    extern crate std;
    let mut w = World3d::new();
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.99))
        .unwrap();
    let cube = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    w.attach_shape(ground, cube.clone()).unwrap();
    let spare: Vec<_> = (0..1022)
        .map(|_| w.attach_shape(ground, cube.clone()).unwrap())
        .collect();
    let last = w.attach_shape(body, cube).unwrap();
    for id in spare.into_iter().rev() {
        w.detach_shape(id).unwrap();
    }
    assert_eq!(last.index, 1023);
    w.reserve_rollback_capacity(2, 2, 1, 4).unwrap();
    w.sync_queries().unwrap();
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let before = COUNTER.counts();
    w.detect(1. / 60., &InlineScheduler, &AllowAllContactFilter, None)
        .unwrap();
    if isolated {
        assert_eq!(COUNTER.counts(), before);
    }
    assert_eq!(w.s.contacts.len(), 1);
    assert_eq!(w.broad.hull_bounds.slots.len(), 1024);
    assert!(w.broad.hull_bounds.active.capacity() < 1024);
}

#[test]
fn hull_bounds_skip_plane_and_mesh_pairs() {
    let mesh = geom::TriMesh3d::try_new(
        alloc::vec![
            Vec3::new(-4., 0., -4.),
            Vec3::Z * 4.,
            Vec3::new(4., 0., -4.)
        ],
        alloc::vec![[0, 1, 2]],
    )
    .unwrap();
    for floor in [
        Shape3d::HalfSpace(geom::HalfSpace3d::try_new(Vec3::Y, 0.).unwrap()),
        Shape3d::TriMesh(mesh.into()),
    ] {
        let mut w = World3d::new();
        let count = if matches!(floor, Shape3d::HalfSpace(_)) {
            100
        } else {
            1
        };
        let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(ground, ShapeDesc3d::new(floor)).unwrap();
        let hull = pile_hull();
        for i in 0..count {
            let b = w
                .create_body(BodyDesc3d {
                    angular_velocity: Vec3::Y,
                    ..BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 2., 0.3, 0.))
                })
                .unwrap();
            w.attach_shape(b, ShapeDesc3d::new(hull.clone())).unwrap();
        }
        w.step(1. / 60.).unwrap();
        assert_eq!(w.s.contacts.len(), count);
        assert!(w.broad.hull_bounds.active.is_empty());
    }
}

#[test]
fn near_boundary_eccentric_faces_defer_to_sat() {
    let a = Vec3::new(2., 200., 0.5);
    let b = Vec3::splat(0.5);
    let q = Quat::from_xyzw(0., 0., 1., 1.).normalize();
    let ta = Transform3 { p: Vec3::ZERO, q };
    let tb = Transform3 {
        p: Vec3::X * 200.5_f32.next_down(),
        q,
    };
    for (a, ta, b, tb) in [(a, ta, b, tb), (b, tb, a, ta)] {
        assert!(extruded_faces(a, ta, b, tb, 0.).is_none());
        let shape = |h| Shape3d::Box(Box3d::try_new(h).unwrap());
        let m = general_contact(
            &shape(a),
            ta,
            &shape(b),
            tb,
            0.,
            SimdMode::Scalar4,
            &mut AxisHint::None,
            &mut geom::manifold::BoxRotation::default(),
        );
        assert!(m.point_count > 0);
        assert!(m.points().iter().all(|p| p.separation <= 0.));
    }
}
#[test]
fn planar_box_clip_matches_sat_and_preserves_shared_axis() {
    let h = Vec3::splat(0.5);
    let shape = Shape3d::Box(Box3d::try_new(h).unwrap());
    for angle in [-0.01, 0.01] {
        for dx in [-0.525, 0.525] {
            let a = Transform3::default();
            let b = Transform3 {
                p: Vec3::new(dx, 0.998, 0.),
                q: Quat::from_axis_angle(Vec3::Z, angle),
            };
            for (a, b) in [(a, b), (b, a)] {
                let fast = extruded_faces(h, a, h, b, 0.02).unwrap();
                let mut sat =
                    geom::collide_shapes_3d(&shape, a, &shape, b, 0.02, SimdMode::Scalar4);
                sat.points.sort_unstable_by_key(|p| p.feature_id);
                assert_eq!(fast.point_count, sat.point_count);
                assert!((fast.normal - sat.normal).length() < 1e-5);
                for (x, y) in fast.points.iter().zip(sat.points) {
                    assert_eq!(x.feature_id, y.feature_id);
                    assert_eq!(x.local_anchor_b.z.abs(), 0.5);
                    assert!((x.separation - y.separation).abs() < 1e-5);
                    assert!((x.local_anchor_a - y.local_anchor_a).length() < 1e-5);
                    assert!((x.local_anchor_b - y.local_anchor_b).length() < 1e-5);
                }
            }
        }
    }
}
#[test]
fn matching_feature_ids_preserve_warm_loads_while_sliding() {
    let mut patch = Manifold3d {
        normal: Vec3::Y,
        point_count: 4,
        ..Default::default()
    };
    for (i, p) in patch.points.iter_mut().enumerate() {
        p.feature_id = FeatureId3d::new(11, 0, i as u8, false);
        p.local_anchor_a = Vec3::X * i as f32;
    }
    let mut old = Warm {
        lambda: [2., 3., 4., 5.],
        ..Default::default()
    };
    old.set_geometry(&patch);
    // Sliding at 1.5 m/s shifts the static-ramp anchor by 25 mm/tick (> 5 mm)
    // while keeping the topological feature IDs intact.
    for p in &mut patch.points {
        p.local_anchor_a += Vec3::X * 0.025;
    }
    let mut new = Warm::default();
    let tol = SolverConfig::default().warm_start_anchor_tol_sq();
    transfer_loads(&old, &patch, &mut new, [Vec3::ZERO; 2], tol);
    assert_eq!(new.lambda, [2., 3., 4., 5.]);
}
#[test]
fn box_warm_round_trip_and_unique_fallback() {
    let shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let ta = Transform3::default();
    let tb = Transform3 {
        p: Vec3::Y,
        q: Quat::IDENTITY,
    };
    let flat = aligned_faces(&shape, ta, &shape, tb, 0.02).unwrap();
    let cache = |m: &Manifold3d| Warm {
        normal: m.normal,
        ids: m.points.map(|p| p.feature_id.0),
        anchors: m.points.map(|p| [p.local_anchor_a, p.local_anchor_b]),
        lambda: [1., 2., 3., 4.],
        count: 4,
        ..Default::default()
    };
    for angle in [1e-7, 1e-5, 1e-3] {
        let q = Quat::from_axis_angle(Vec3::X, angle);
        let mut tilted = geom::collide_shapes_3d(
            &shape,
            ta,
            &shape,
            Transform3 { q, ..tb },
            0.02,
            SimdMode::Scalar4,
        );
        tilted.points.sort_unstable_by_key(|p| p.feature_id);
        assert_eq!(tilted.point_count, 4);
        let tol = SolverConfig::default().warm_start_anchor_tol_sq();
        for (a, b) in [(&flat, &tilted), (&tilted, &flat)] {
            let mut old = cache(a);
            let mut warm = Warm::default();
            transfer_loads(&old, b, &mut warm, [Vec3::ZERO; 2], tol);
            assert_eq!(warm.lambda, old.lambda);
            old.ids.fill(0);
            warm.lambda.fill(0.);
            transfer_loads(&old, b, &mut warm, [Vec3::ZERO; 2], tol);
            assert_eq!(warm.lambda, old.lambda);
            let mut duplicate = *b;
            duplicate.points[1] = duplicate.points[0];
            warm.lambda.fill(0.);
            transfer_loads(&old, &duplicate, &mut warm, [Vec3::ZERO; 2], tol);
            assert_eq!(warm.lambda[1], 0.);
        }
    }
}

#[test]
fn editing_a_body_does_not_rebuild_the_contact_index_on_future_ticks() {
    let mut w = crate::World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    for desc in [
        BodyDesc3d::static_at(Vec3::ZERO),
        BodyDesc3d::dynamic_at(Vec3::Y),
    ] {
        let body = w.create_body(desc).unwrap();
        w.attach_shape(body, shape.clone()).unwrap();
    }
    let edited = w.create_body(BodyDesc3d::dynamic_at(Vec3::X * 8.)).unwrap();
    w.attach_shape(edited, shape).unwrap();
    w.step(0.01).unwrap();
    assert!(w.s.contacts.len() > 0);
    w.set_body_transform(edited, Vec3::X * 9., Quat::IDENTITY)
        .unwrap();
    assert!(w.broad.contact_index.valid);
    for _ in 0..5 {
        // A stable contact set can keep a valid index. Force the invalidation
        // that compaction would perform and detect even a transient heads.fill.
        w.broad.contact_index.reset();
        w.broad.contact_index.heads[edited.index as usize] = 42;
        w.step(0.01).unwrap();
        assert_eq!(w.broad.contact_index.heads[edited.index as usize], 42);
        assert!(w.s.contacts.len() > 0);
        assert!(!w.broad.contact_index.valid);
    }
}

#[test]
fn changed_feature_needs_a_predicted_anchor_match() {
    let mut m = Manifold3d {
        point_count: 1,
        normal: Vec3::Y,
        ..Default::default()
    };
    m.points[0].subshape_b = 7;
    let mut old = Warm {
        lambda: [3., 0., 0., 0.],
        ..Default::default()
    };
    old.set_geometry(&m);
    let travel = Vec3::X * (2. / 60.);
    m.points[0].subshape_b = 8;
    m.points[0].feature_id = FeatureId3d(123);
    m.points[0].local_anchor_b = travel;
    let tol = SolverConfig::default().warm_start_anchor_tol_sq();
    for (prediction, expected) in [(Vec3::ZERO, 0.), (-travel, 0.), (travel, 3.)] {
        let mut new = Warm::default();
        transfer_loads(&old, &m, &mut new, [Vec3::ZERO, prediction], tol);
        assert_eq!(new.lambda[0], expected);
    }
    // Scaling linear_slop scales the fallback local-anchor proximity threshold.
    let mut scaled = Warm::default();
    transfer_loads(
        &old,
        &m,
        &mut scaled,
        [Vec3::ZERO; 2],
        SolverConfig {
            linear_slop: 0.05,
            ..Default::default()
        }
        .warm_start_anchor_tol_sq(),
    );
    assert_eq!(scaled.lambda[0], 3.);
}

#[test]
fn contained_box_corners_keep_all_warm_impulses_across_fast_paths_and_yaw() {
    let small = Vec3::splat(0.5);
    let floor = Vec3::new(4., 0.5, 4.);
    let shape = |h| Shape3d::Box(Box3d::try_new(h).unwrap());
    for (a, b) in [(small, floor), (floor, small)] {
        let ta = Transform3::IDENTITY;
        let tb = Transform3 { p: Vec3::Y, ..ta };
        let flat = aligned_faces(&shape(a), ta, &shape(b), tb, 0.02).unwrap();
        let old = Warm {
            normal: flat.normal,
            ids: flat.points.map(|p| p.feature_id.0),
            anchors: flat.points.map(|p| [p.local_anchor_a, p.local_anchor_b]),
            lambda: [1., 2., 3., 4.],
            count: 4,
            ..Default::default()
        };
        for (axis, angle) in [(Vec3::Y, 0.08), (Vec3::Z, 0.01)] {
            let tilted = Transform3 {
                q: Quat::from_axis_angle(axis, angle),
                ..ta
            };
            let mut sat =
                geom::collide_shapes_3d(&shape(a), tilted, &shape(b), tb, 0.02, SimdMode::Scalar4);
            sat.points.sort_unstable_by_key(|p| p.feature_id);
            assert_eq!(sat.points.map(|p| p.feature_id.0), old.ids);
            if axis == Vec3::Z {
                let fast = extruded_faces(a, tilted, b, tb, 0.02).unwrap();
                assert_eq!(fast.points.map(|p| p.feature_id.0), old.ids);
            }
            let mut warm = Warm::default();
            transfer_loads(
                &old,
                &sat,
                &mut warm,
                [Vec3::ZERO; 2],
                SolverConfig::default().warm_start_anchor_tol_sq(),
            );
            assert_eq!(warm.lambda, old.lambda);
        }
    }
}

#[test]
fn partial_box_overlap_preserves_corner_domain_through_yaw() {
    let small = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let floor = Shape3d::Box(Box3d::try_new(Vec3::new(2., 0.5, 0.4)).unwrap());
    let ta = Transform3 {
        p: Vec3::Y,
        ..Transform3::IDENTITY
    };
    let tb = Transform3::IDENTITY;
    let flat = aligned_faces(&small, ta, &floor, tb, 0.02).unwrap();
    let tilted = Transform3 {
        q: Quat::from_axis_angle(Vec3::Y, 0.04),
        ..ta
    };
    let mut sat = geom::collide_shapes_3d(&small, tilted, &floor, tb, 0.02, SimdMode::Scalar4);
    sat.points.sort_unstable_by_key(|p| p.feature_id);
    assert_eq!((flat.point_count, sat.point_count), (4, 4));
    assert_eq!(
        flat.points.map(|p| p.feature_id),
        sat.points.map(|p| p.feature_id)
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn fixture_frame_preserves_box_penetration_and_solver_response() {
    let run = |x, offset| {
        let mut w = World3dF64::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let a = w.create_body(BodyDesc3d::static_at(DVec3::X * x)).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        shape.local_transform.p = Vec3::X * offset;
        w.attach_shape(a, shape.clone()).unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(DVec3::X * 3.75))
            .unwrap();
        shape.local_transform.p = Vec3::ZERO;
        w.attach_shape(b, shape).unwrap();
        w.step(1. / 60.).unwrap();
        assert_eq!(w.step_profile().penetration, 0.25);
        let p = w.body_transform(b).unwrap().p;
        assert!(p.x > 3.75);
        (p, w.body_velocity(b).unwrap())
    };
    assert_eq!(run(-99_999_997., 100_000_000.), run(3., 0.));
}

#[cfg(feature = "f64-world")]
#[test]
fn swept_wake_resolves_offset_fixture_before_narrowing() {
    let mut w = World3dF64::new();
    let mut mover = BodyDesc3d::kinematic_at(-DVec3::X * 99_999_997.);
    mover.linear_velocity = Vec3::X * 32.;
    let moving = w.create_body(mover).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
    shape.local_transform.p = Vec3::X * 100_000_000.;
    w.attach_shape(moving, shape.clone()).unwrap();
    let other = w
        .create_body(BodyDesc3d::dynamic_at(DVec3::X * 4.5))
        .unwrap();
    shape.local_transform.p = Vec3::ZERO;
    w.attach_shape(other, shape).unwrap();
    w.set_body_sleeping(other, true).unwrap();
    w.sync_queries().unwrap();
    assert_eq!(w.is_body_awake(other), Some(false));
    w.wake_swept(1. / 16., &AllowAllContactFilter, None)
        .unwrap();
    assert_eq!(w.is_body_awake(other), Some(true));
}

fn pile_hull() -> Shape3d {
    let points: [Vec3; 32] = ::core::array::from_fn(|i| {
        let x = 2. * i as f32 / 31. - 1.;
        let r = sqrt_f32(1. - x * x);
        let (s, c) = sin_cos(2.399_963_1 * i as f32);
        Vec3::new(x, 0.73 * r * s, 0.86 * r * c) * 0.52
    });
    let hull = ConvexHull3d::try_from_points(&points, 0.006).unwrap();
    assert_eq!(hull.vertices().len(), 32);
    Shape3d::ConvexHull(hull.into())
}

#[cfg(feature = "std")]
fn sat_piles(mode: SimdMode) -> World3d {
    let mut world = World3d::try_with_config(
        -Vec3::Y,
        SolverConfig {
            simd_mode: mode,
            min_parallel_color_constraints: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let hull = pile_hull();
    let bar = Shape3d::Box(Box3d::try_new(Vec3::new(0.17, 0.4, 0.32)).unwrap());
    for compound in [false, true] {
        for i in 0..16 {
            let x = (i % 4) as f32 * 0.94 + if compound { 8. } else { 0. };
            let p = Vec3::new(x, (i / 4) as f32 * 0.8, 0.);
            let body = world
                .create_body(BodyDesc3d {
                    rotation: Quat::from_axis_angle(
                        Vec3::new(1., 2., 3.).normalize_or_zero(),
                        0.13 + 0.04 * (i % 5) as f32,
                    ),
                    angular_velocity: Vec3::X * 0.07,
                    ..BodyDesc3d::dynamic_at(p)
                })
                .unwrap();
            if compound {
                for offset in [-0.34, 0., 0.34] {
                    let mut d = ShapeDesc3d::new(bar.clone());
                    d.local_transform.p = Vec3::X * offset;
                    world.attach_shape(body, d).unwrap();
                }
            } else {
                world
                    .attach_shape(body, ShapeDesc3d::new(hull.clone()))
                    .unwrap();
            }
        }
    }
    world.reserve_rollback_capacity(40, 80, 512, 256).unwrap();
    world
}

#[cfg(feature = "std")]
fn sat_state(w: &World3d) -> ([u8; 32], Vec<u8>) {
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    (w.state_digest(DigestMode::ExactInternal).unwrap(), bytes)
}

#[cfg(feature = "std")]
#[track_caller]
fn assert_sat_state(w: &World3d, expected: &([u8; 32], Vec<u8>)) {
    let (digest, bytes) = sat_state(w);
    assert_eq!(digest, expected.0);
    assert_eq!(bytes.len(), expected.1.len());
    let first = bytes.iter().zip(&expected.1).position(|(x, y)| x != y);
    assert_eq!(first, None, "wire mismatch at query epoch {}", w.epoch);
}

#[cfg(feature = "std")]
#[test]
fn sat_piles_across_widths_and_workers() {
    extern crate std;
    const DT: f32 = 1. / 60.;
    let mut warm = sat_piles(SimdMode::Scalar4);
    let mut cold = sat_piles(SimdMode::Scalar4);
    // A snapshot restore publishes once. Start each replay at the same
    // publication epoch, since BARYXWLD also serializes the query clock.
    warm.sync_queries().unwrap();
    cold.sync_queries().unwrap();
    let mut initial = World3dSnapshot::default();
    warm.capture_snapshot(&mut initial);
    let start = sat_state(&warm);
    let mut snap = World3dSnapshot::default();
    let mut states = Vec::new();
    for tick in 0..4 {
        warm.step(DT).unwrap();
        cold.broad.clear_sat_cache();
        cold.step(DT).unwrap();
        let state = sat_state(&warm);
        assert_sat_state(&cold, &state);
        states.push(state);
        if tick == 1 {
            warm.capture_snapshot(&mut snap);
            assert_eq!(warm.broad.hull_bounds.active.len(), 16);
            assert!(warm.broad.sat_keys.len() > BLOCK * 2);
            assert!(
                warm.broad
                    .blocks
                    .iter()
                    .flat_map(|block| block.axes.iter().flatten())
                    .any(|entry| entry.feature != HullFeature::None)
            );
            assert!(
                warm.broad
                    .blocks
                    .iter()
                    .flat_map(|b| b.axes.iter().flatten())
                    .any(|a| a.hint != AxisHint::None)
            );
        }
    }
    // Captured under canonical body-pair solver grouping (all transient caches
    // and compact clipping must still match cold Scalar4 bit-for-bit).
    assert_eq!(
        states[3].0,
        [
            73, 63, 82, 18, 99, 188, 174, 154, 215, 135, 30, 8, 41, 0, 55, 64, 162, 254, 19, 5,
            153, 255, 159, 85, 176, 72, 223, 128, 133, 37, 248, 102
        ]
    );
    let mut receiver = World3d::new();
    receiver.restore_snapshot(&initial).unwrap();
    for state in &states {
        receiver.step(DT).unwrap();
        assert_sat_state(&receiver, state);
    }
    let isolated = std::env::args().any(|arg| arg == "--exact");
    for pass in 0..3 {
        let before = COUNTER.counts();
        warm.restore_snapshot(&snap).unwrap();
        assert!(warm.broad.sat_keys.is_empty());
        for _ in 0..2 {
            warm.step(DT).unwrap();
        }
        if isolated && pass > 0 {
            assert_eq!(before, COUNTER.counts());
        }
        cold.restore_snapshot(&snap).unwrap();
        for _ in 0..2 {
            cold.broad.clear_sat_cache();
            cold.step(DT).unwrap();
        }
        assert_eq!(
            warm.state_digest(DigestMode::ExactInternal).unwrap(),
            states[3].0
        );
        assert_sat_state(&cold, &sat_state(&warm));
    }
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let mut decoded = World3d::try_with_config(
                Vec3::ZERO,
                SolverConfig {
                    simd_mode: mode,
                    ..Default::default()
                },
            )
            .unwrap();
            decoded.decode_binary_state(&start.1).unwrap();
            assert_sat_state(&decoded, &start);
            for state in &states {
                decoded.step_with_scheduler(DT, &pool).unwrap();
                assert_sat_state(&decoded, state);
            }
        }
    }
}

fn assert_bounds_bits(a: Aabb3, b: Aabb3) {
    let bits = |v: Vec3| [v.x, v.y, v.z].map(f32::to_bits);
    assert_eq!(bits(a.min), bits(b.min));
    assert_eq!(bits(a.max), bits(b.max));
}

#[test]
fn rotated_hull_bounds_preserve_rebased_rounding() {
    let shape = pile_hull();
    let Shape3d::ConvexHull(h) = &shape else {
        unreachable!()
    };
    for q in [
        Quat::IDENTITY,
        Quat::from_axis_angle(Vec3::Y, 1e-7),
        Quat::from_axis_angle(Vec3::X, 0.37),
    ] {
        let bounds = h.rotated_bounds(q);
        for p in [
            Vec3::ZERO,
            -Vec3::ZERO,
            Vec3::new(-0.52, 0.73, 1.25),
            Vec3::new(1e8, -1e12, 0.5),
        ] {
            let tf = Transform3 { p, q };
            assert_bounds_bits(h.finish_aabb(tf, bounds), shape.compute_aabb(tf));
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn large_world_hull_cache_keeps_pair_local_translations() {
    let mut world = World3dF64::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let shape = pile_hull();
    let mut ids = Vec::new();
    for i in 0..3 {
        let p = DVec3::new(1e12 + i as f64 * 0.25, -1e10, 1e9);
        let id = world
            .create_body(BodyDesc3d {
                rotation: Quat::from_axis_angle(Vec3::Y, 0.4),
                ..BodyDesc3d::dynamic_at(p)
            })
            .unwrap();
        let mut d = ShapeDesc3d::new(shape.clone());
        d.local_transform = Transform3 {
            p: Vec3::X * 0.125,
            q: Quat::from_axis_angle(Vec3::X, 0.22),
        };
        d.is_sensor = true;
        ids.push(world.attach_shape(id, d).unwrap());
    }
    world.step(1. / 60.).unwrap();
    let cache = &world.broad.hull_bounds;
    assert_eq!(cache.active.len(), 3);
    let Shape3d::ConvexHull(h) = &shape else {
        unreachable!()
    };
    for &id in &ids {
        let sh = world.s.shape(id).unwrap();
        let body = world.s.sim(world.s.slot(sh.owner).unwrap());
        let (epoch, slot) = cache.slots[id.index as usize];
        assert_eq!(epoch, cache.epoch);
        for &other in &ids {
            let a = world.s.shape(other).unwrap();
            let origin = fixture_origin(world.s.sim(world.s.slot(a.owner).unwrap()), a.data());
            let tf = pose(body, origin, sh.data());
            assert_bounds_bits(
                h.finish_aabb(tf, cache.active[slot as usize].1),
                shape.compute_aabb(tf),
            );
        }
    }
}

fn diagonal_pair(world: &mut World3d, shape: Shape3d, x: f32) -> (BodyId, ShapeId, ShapeId) {
    let p = Vec3::X * x;
    let q = Quat::from_axis_angle(Vec3::Y, 0.785);
    let a = world
        .create_body(BodyDesc3d {
            rotation: q,
            ..BodyDesc3d::static_at(p)
        })
        .unwrap();
    let b = world
        .create_body(BodyDesc3d {
            rotation: q,
            ..BodyDesc3d::dynamic_at(p + Vec3::new(0.81, 0., 0.81))
        })
        .unwrap();
    let d = ShapeDesc3d::new(shape);
    let left = world.attach_shape(a, d.clone()).unwrap();
    let right = world.attach_shape(b, d).unwrap();
    (b, left, right)
}

#[test]
fn sat_caches_forget_edits_and_recycled_shape_generations() {
    for is_box in [true, false] {
        let cube = |size| {
            if is_box {
                Shape3d::Box(Box3d::try_new(Vec3::splat(size)).unwrap())
            } else {
                Shape3d::ConvexHull(ConvexHull3d::from_box(Vec3::splat(size)).unwrap().into())
            }
        };
        let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let (body, a, b) = diagonal_pair(&mut world, cube(0.5), 0.);
        world.step(1. / 60.).unwrap();
        let saved = world.broad.blocks[0].axes[0].unwrap();
        assert_eq!(saved.shapes, [a, b]);
        assert_ne!(saved.hint, AxisHint::None);
        assert_eq!(world.manifold_count(a, b), 0);
        world.replace_shape(b, cube(0.72)).unwrap();
        assert!(world.broad.sat_keys.is_empty());
        assert!(world.broad.blocks[0].boxes.is_empty());
        assert!(world.broad.blocks[0].axes.is_empty());
        world.step(1. / 60.).unwrap();
        assert!(world.manifold_count(a, b) > 0);
        world.detach_shape(b).unwrap();
        assert!(world.broad.sat_keys.is_empty());
        let new = world
            .attach_shape(body, ShapeDesc3d::new(cube(0.5)))
            .unwrap();
        assert_eq!(new.index, b.index);
        assert_ne!(new.generation, b.generation);
        world.step(1. / 60.).unwrap();
        let block = &mut world.broad.blocks[0];
        assert_eq!(block.axes[0].unwrap().shapes, [a, new]);
        block.axes[0] = Some(saved);
        assert_eq!(block.axis(0, [a, new]).hint, AxisHint::None);
        world.broad.discard_step_scratch();
        assert!(world.broad.sat_keys.is_empty());
        assert!(world.broad.blocks[0].axes.is_empty());
        assert!(world.broad.blocks[0].boxes.is_empty());
    }
}

#[test]
fn box_memos_and_separators_follow_keys_across_block_boundaries() {
    let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    for i in 0..BLOCK + 3 {
        diagonal_pair(&mut world, shape.clone(), i as f32 * 4.);
    }
    world
        .detect(1. / 60., &InlineScheduler, &AllowAllContactFilter, None)
        .unwrap();
    let broad = &mut world.broad;
    assert_eq!(broad.sat_keys.len(), BLOCK + 3);
    let saved = broad.blocks[1].axes[0].unwrap();
    assert_ne!(saved.hint, AxisHint::None);
    let first = broad.candidates.remove(0);
    broad.remap_sat();
    assert_eq!(
        broad.blocks[0].axes[BLOCK - 1].unwrap().shapes,
        saved.shapes
    );
    broad.candidates.insert(0, first);
    broad.remap_sat();
    assert_eq!(broad.blocks[1].axes[0].unwrap().shapes, saved.shapes);
    assert!(broad.blocks[0].boxes[0].is_none());
    world
        .detect(1. / 60., &InlineScheduler, &AllowAllContactFilter, None)
        .unwrap();
    assert_eq!(world.step_profile().recycled_boxes, BLOCK + 2);
}
