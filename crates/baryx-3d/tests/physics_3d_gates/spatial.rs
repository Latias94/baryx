use super::*;

#[test]
fn axial_capsule_cast_reports_face_and_rounded_edge_witnesses() {
    let mut w = world(Vec3::ZERO);
    let (_, shape) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), unit());
    w.sync_queries().unwrap();
    let capsule = Shape3d::Capsule(Capsule3d::try_vertical(0.25, 0.2).unwrap());
    for (x, reach) in [(0.3, 0.2), (0.62, 0.16)] {
        let start = BodyPose3d::new(Vec3::new(x, 2., 0.), Quat::IDENTITY);
        let d = -Vec3::Y * 3.;
        let hit = w
            .cast_shape(&capsule, start, d, QueryFilter3d::ALL)
            .unwrap()
            .unwrap();
        assert_eq!(hit.shape, shape);
        assert_eq!(hit.status, ShapeCastStatus::Hit);
        assert!((hit.fraction - (2. - 0.25 - 0.5 - reach) / 3.).abs() < 1e-5);
        assert!((hit.witness_query - hit.witness_target).length() < 1e-5);
        assert_eq!(hit.surface_normal, Vec3::Y);
        assert_eq!(
            hit,
            w.cast_shape_with_collector(&capsule, start, d, QueryFilter3d::ALL, |_| true)
                .unwrap()
                .unwrap()
        );
    }
}

#[test]
fn rejected_face_does_not_hide_accepted_edge_during_cast() {
    let mut w = world(Vec3::ZERO);
    let (left, left_shape) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(-0.5, -0.5, 0.)),
        unit(),
    );
    let (right, _) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.5, -0.5, 0.)),
        unit(),
    );
    let view = w.sync_queries().unwrap();
    let query = ball().shape;
    let start = BodyPose3d::new(Vec3::new(0.05, 0.49, 0.), Quat::IDENTITY);
    let delta = -Vec3::Y;
    let filter = QueryFilter3d::ALL;
    let expected = view
        .cast_shape(
            &query,
            start,
            delta,
            QueryFilter3d {
                exclude_body: Some(right),
                ..filter
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(expected.shape, left_shape);
    assert_ne!(
        view.cast_shape(&query, start, delta, filter).unwrap(),
        Some(expected)
    );
    assert_eq!(
        view.cast_shape_with_collector(&query, start, delta, filter, |hit| hit.body == left)
            .unwrap(),
        Some(expected)
    );

    let mut scratch = ShapeCastScratch3d::default();
    for angular in [Vec3::ZERO, Vec3::Y] {
        let mut visits = [0; 2];
        let accept = |hit: &WorldShapeCastHit3d| {
            let is_left = hit.body == left;
            assert!(is_left || hit.body == right);
            visits[usize::from(!is_left)] += 1;
            is_left
        };
        let hit = if angular == Vec3::ZERO {
            view.cast_shape_with_scratch(&query, start, delta, filter, &mut scratch, accept)
        } else {
            view.cast_shape_nonlinear_with_scratch(
                &query,
                start,
                delta,
                angular,
                filter,
                &mut scratch,
                accept,
            )
        }
        .unwrap()
        .unwrap();
        assert_eq!(hit.shape, left_shape);
        assert_eq!(visits, [1, 1]);
    }
}

#[test]
fn swept_thin_walls() {
    for ratio in [250., 2000., 3000.] {
        for z in [0., 1., 12.] {
            for streamed in [true, false] {
                let mut w = world(Vec3::ZERO);
                let h = Vec3::new(0.005, 1.25, 0.005 * ratio);
                if streamed {
                    w.mount_static_chunk(chunk(DVec3::ZERO, h)).unwrap();
                } else {
                    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), cube(h));
                }
                let mut b = BodyDesc3d::dynamic_at(Vec3::new(-1., 0., -z));
                b.linear_velocity = Vec3::new(120., 0., 120. * z);
                b.is_bullet = true;
                let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
                d.enable_hit_events = true;
                let (id, _) = add(&mut w, b, d);
                tick(&mut w, 1);
                let p = pos(&w, id);
                assert_eq!(
                    w.events()
                        .contacts
                        .iter()
                        .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                        .count(),
                    1,
                    "{ratio} {z} {p:?}"
                );
                assert!(
                    p.x <= -0.054 && p.x >= -0.06,
                    "{streamed} {ratio} {z} {p:?}"
                );
                tick(&mut w, 1);
                assert!(pos(&w, id).x < 0.);
                assert!(
                    w.events()
                        .contacts
                        .iter()
                        .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                        .count()
                        == 0
                );
            }
        }
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn far_islands_and_rays() {
    for sign in [-1., 1.] {
        let mut w = World3dF64::new();
        let mut bodies = vec![];
        for x in [0., sign * 1e8, sign * (1e8 + 50000.)] {
            let base = w
                .create_body(BodyDesc3d::static_at(DVec3::new(x, -0.5, 0.)))
                .unwrap();
            w.attach_shape(base, cube(Vec3::new(5., 0.5, 5.))).unwrap();
            let mut d = BodyDesc3d::dynamic_at(DVec3::new(x, 0.5, 0.));
            d.linear_velocity = Vec3::X * 0.06;
            d.enable_sleep = false;
            let b = w.create_body(d).unwrap();
            let mut sh = unit();
            sh.friction = 0.;
            w.attach_shape(b, sh).unwrap();
            bodies.push((x, b));
        }
        for _ in 0..600 {
            w.step(DT).unwrap();
        }
        let y = w.body_transform(bodies[0].1).unwrap().p.y;
        for (x, id) in bodies {
            let p = w.body_transform(id).unwrap().p;
            assert!((p.x - x - 0.6).abs() <= 0.0001 && p.y == y, "{p:?} {y}");
        }
        let mut w = World3dF64::new();
        let x = sign * 1e8;
        for i in (0..200).rev() {
            w.mount_static_chunk(chunk(
                DVec3::new(x + i as f64 * 0.001, 0., 0.),
                Vec3::splat(0.5),
            ))
            .unwrap();
        }
        let hit = w
            .cast_ray_f64(
                DVec3::new(x - 50000., 0., 0.),
                Vec3::X,
                50001.,
                QueryFilter3d::ALL,
            )
            .unwrap()
            .unwrap();
        assert!(
            (hit.t - 49999.5).abs() <= 0.00025 && hit.subshape_id == 7,
            "{hit:?}"
        );
    }
}
#[test]
fn queries_and_locks() {
    let mut w = world(Vec3::ZERO);
    let (id, sh) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), unit());
    w.set_body_locked_axes(id, LockedAxes3d::LOCK_LIN_X | LockedAxes3d::ROTATION_LOCKED)
        .unwrap();
    w.apply_impulse_at_point(id, Vec3::new(1., 2., 3.), Vec3::X)
        .unwrap();
    assert_eq!(
        w.velocity_at_point(id, Vec3::Y).unwrap(),
        Vec3::new(0., 2., 3.)
    );
    assert_eq!(w.inverse_mass_at_point(id, Vec3::Y, Vec3::X).unwrap(), 0.);
    let view = w.sync_queries().unwrap();
    let ray = Ray3d {
        origin: -Vec3::X * 3.,
        dir: Vec3::X,
        max_t: 10.,
    };
    let hit = view.cast_ray(ray, QueryFilter3d::ALL).unwrap().unwrap();
    assert_eq!(hit.shape_id, sh);
    assert_eq!(hit.t, 2.5);
    let mut nearby = Vec::new();
    view.overlap_point(Vec3::ZERO, CollisionFilter::ALL, &mut nearby)
        .unwrap();
    assert_eq!(nearby, [sh]);
    w.set_body_enabled(id, false).unwrap();
    assert!(
        w.sync_queries()
            .unwrap()
            .cast_ray(ray, QueryFilter3d::ALL)
            .unwrap()
            .is_none()
    );
    w.set_body_enabled(id, true).unwrap();
    w.set_body_type(id, BodyType::Kinematic).unwrap();
    w.set_body_locked_axes(id, LockedAxes3d::NONE).unwrap();
    w.set_kinematic_target(id, Vec3::Y, Quat::IDENTITY).unwrap();
    tick(&mut w, 1);
    assert_eq!(pos(&w, id), Vec3::Y);
}
#[test]
fn soak_ccd_cross_chunk() {
    let mut w = world(Vec3::ZERO);
    for x in [-0.005, 0.005] {
        w.mount_static_chunk(chunk(DVec3::new(x, 0., 0.), Vec3::new(0.005, 1.25, 15.)))
            .unwrap();
    }
    let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
    d.enable_hit_events = true;
    // Supersonic 1206 m/s projectile requires bullet flag (above the 400 m/s non-bullet linear cap).
    let mut b = BodyDesc3d::dynamic_at(Vec3::ZERO);
    b.is_bullet = true;
    let (id, _) = add(&mut w, b, d.clone());
    // Also verify non-bullet fast-static CCD across the chunk seam below the 400 m/s cap.
    let (non_bullet, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::new(1., 0., -2.)), d);
    w.set_body_linear_velocity(non_bullet, Vec3::new(-120., 0., 120. * 2.))
        .unwrap();
    tick(&mut w, 1);
    let p_nb = pos(&w, non_bullet);
    assert!(p_nb.x > 0.059 && p_nb.x < 0.061, "non-bullet {p_nb:?}");
    w.destroy_body(non_bullet).unwrap();
    for i in 0..10_000 {
        let sign = if i % 2 == 0 { 1. } else { -1. };
        let z = (i % 100) as f32 * 0.2 - 10.;
        let y = (i / 100) as f32 * 0.02 - 1.;
        w.set_body_transform(id, Vec3::new(sign, y, -z), Quat::IDENTITY)
            .unwrap();
        w.set_body_linear_velocity(id, Vec3::new(-120. * sign, 0., 120. * z))
            .unwrap();
        tick(&mut w, 1);
        let p = pos(&w, id);
        assert!(p.x * sign > 0.059 && p.x * sign < 0.061, "{i} {p:?}");
        assert_eq!(
            w.events()
                .contacts
                .iter()
                .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                .count(),
            1,
            "{i}"
        );
    }
}
