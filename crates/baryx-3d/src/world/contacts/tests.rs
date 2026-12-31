use super::*;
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
        let m = general_contact(&shape(a), ta, &shape(b), tb, 0., SimdMode::Scalar4);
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
