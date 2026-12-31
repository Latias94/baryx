use super::*;

#[test]
fn moderate_hull_and_compound_motion_skips_static_sweeps() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let ground = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    w.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(5., 0.5, 5.)).unwrap(),
        )),
    )
    .unwrap();
    let points = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z].map(|axis| axis * 0.52);
    let hull = Shape3d::ConvexHull(ConvexHull3d::try_from_points(&points, 0.).unwrap().into());
    assert!(sweep_threshold(&hull) > 0.14);
    let mover = |p| BodyDesc3d {
        linear_velocity: Vec3::X * 3.,
        angular_velocity: Vec3::Y * 2.2,
        ..BodyDesc3d::dynamic_at(p)
    };
    let a = w.create_body(mover(Vec3::new(-2., 0.52, 0.))).unwrap();
    w.attach_shape(a, ShapeDesc3d::new(hull)).unwrap();
    let b = w.create_body(mover(Vec3::new(2., 0.3, 0.))).unwrap();
    for (x, y) in [(-0.12, -0.12), (0.24, -0.12), (-0.12, 0.24)] {
        let mut d = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.18, 0.18, 0.23)).unwrap(),
        ));
        assert_eq!(sweep_threshold(&d.shape), 0.09);
        d.local_transform.p = Vec3::new(x, y, 0.);
        w.attach_shape(b, d).unwrap();
    }
    #[cfg(feature = "std")]
    {
        // Exceed the parallel dispatch cutoff with the same moderate motion.
        for i in 0..510 {
            let id = w
                .create_body(mover(Vec3::X * (5. + 2. * i as f32)))
                .unwrap();
            w.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
            )
            .unwrap();
        }
        w.step_with_scheduler(1. / 60., &ResidentThreadPool::new(8))
            .unwrap();
    }
    #[cfg(not(feature = "std"))]
    w.step(1. / 60.).unwrap();
    assert!(w.events().quarantined.is_empty());
    assert!(w.broad.ccd.static_impacts.is_empty());
    for (id, x) in [(a, -2.), (b, 2.)] {
        assert!(w.body_transform(id).unwrap().p.x - x > 0.04);
    }
}

#[test]
fn thin_wall_sweeps_include_threshold_bullets_and_moving_targets() {
    // Exact quarter width, a small through-flight, and two sub-threshold cases.
    for (radius, travel, bullet, moving) in [
        (0.25, 0.125, false, false),
        (0.015, 0.0625, false, false),
        (0.25, 0.0625, true, false),
        (0.25, 0.0625, false, true),
    ] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                speculative_distance: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        let sphere = Shape3d::Sphere(Sphere3d::try_new(radius).unwrap());
        assert_eq!(sweep_threshold(&sphere), radius * 0.5);
        let id = w
            .create_body(BodyDesc3d {
                is_bullet: bullet,
                linear_velocity: if moving {
                    Vec3::ZERO
                } else {
                    Vec3::X * (travel * 64.)
                },
                ..BodyDesc3d::dynamic_at(Vec3::ZERO)
            })
            .unwrap();
        w.attach_shape(id, ShapeDesc3d::new(sphere)).unwrap();
        let p = Vec3::X * (radius + 0.03);
        let wall = w
            .create_body(if moving {
                BodyDesc3d {
                    linear_velocity: -Vec3::X * (travel * 64.),
                    ..BodyDesc3d::kinematic_at(p)
                }
            } else {
                BodyDesc3d::static_at(p)
            })
            .unwrap();
        w.attach_shape(
            wall,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.005, 1., 1.)).unwrap(),
            )),
        )
        .unwrap();
        w.step(1. / 64.).unwrap();
        assert!(w.events().quarantined.is_empty());
        assert!(w.broad.ccd.solid_time[0] < 1., "{radius} {bullet} {moving}");
        let gap = w.body_transform(wall).unwrap().p.x - w.body_transform(id).unwrap().p.x - radius;
        assert!(gap >= -0.001, "{radius} {bullet} {moving}: {gap}");
    }
}

#[test]
fn static_impact_trims_only_rigid_neighbors_and_preserves_sensor_cutoff() {
    for sensor in [false, true] {
        for soft in [false, true] {
            let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
            let ground = w
                .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.01))
                .unwrap();
            w.attach_shape(
                ground,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(1., 0.01, 1.)).unwrap(),
                )),
            )
            .unwrap();
            if sensor {
                let mut curtain = ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(1., 0.01, 1.)).unwrap(),
                ));
                curtain.is_sensor = true;
                // The untrimmed upper link crosses and fully exits the curtain.
                curtain.local_transform.p = Vec3::Y * 0.91;
                w.attach_shape(ground, curtain).unwrap();
            }
            let [lower, upper] = [0.25, 1.25].map(|y| {
                let id = w
                    .create_body(BodyDesc3d {
                        linear_velocity: -Vec3::Y * 32.,
                        ..BodyDesc3d::dynamic_at(Vec3::Y * y)
                    })
                    .unwrap();
                w.attach_shape(
                    id,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap())),
                )
                .unwrap();
                id
            });
            let mut joint = JointDesc3d::spherical(
                upper,
                lower,
                JointFrame3d {
                    local_anchor_a: -Vec3::Y * 0.5,
                    local_anchor_b: Vec3::Y * 0.5,
                    ..Default::default()
                },
            );
            if soft {
                joint.hertz = 2.;
            }
            w.create_joint(joint).unwrap();
            w.step(1. / 64.).unwrap();
            let a = w.body_transform(lower).unwrap().p.y;
            let b = w.body_transform(upper).unwrap().p.y;
            assert!((0.09..0.11).contains(&a));
            if soft {
                assert_eq!(b, 0.75);
            } else {
                assert!((b - a - 1.).abs() < 1e-5);
            }
            assert_eq!(
                w.events().sensors.iter().any(|e| e.visitor_body == upper),
                sensor && soft
            );
        }
    }
}

#[test]
fn diagonal_static_box_rejects_disjoint_swept_bounds_before_filter() {
    use ::core::sync::atomic::{AtomicUsize, Ordering};
    struct Count(AtomicUsize);
    impl PureParallelContactFilter for Count {
        fn should_collide(
            &self,
            _: ShapeId,
            _: BodyId,
            _: u64,
            _: ShapeId,
            _: BodyId,
            _: u64,
        ) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed);
            true
        }
    }
    let mut w = World3d::new();
    let wall = w
        .create_body(BodyDesc3d {
            rotation: Quat::from_axis_angle(Vec3::Z, ::core::f32::consts::FRAC_PI_4),
            ..BodyDesc3d::static_at(Vec3::ZERO)
        })
        .unwrap();
    w.attach_shape(
        wall,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(5., 0.01, 1.)).unwrap(),
        )),
    )
    .unwrap();
    let id = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-2., 1., 0.)))
        .unwrap();
    w.attach_shape(
        id,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap())),
    )
    .unwrap();
    w.publish_with(&InlineScheduler).unwrap();
    let b = *w.s.sim(w.s.slot(id).unwrap());
    for (distance, expected) in [(1., false), (4., true)] {
        let filter = Count(AtomicUsize::new(0));
        let v = BodyState3d {
            delta_pos: Vec3::X * distance,
            ..Default::default()
        };
        let hit = w.search_ordered(&b, &v, &filter, None, None).unwrap();
        assert_eq!(hit.is_some(), expected);
        assert_eq!(filter.0.load(Ordering::Relaxed), usize::from(expected));
    }
}

#[test]
fn flat_landing_patch_lever_avoids_single_corner_whip_while_tilted_box_spins() {
    let make_floor = |w: &mut World3d| {
        let g = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
            .unwrap();
        w.attach_shape(
            g,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10., 0.5, 10.)).unwrap(),
            )),
        )
        .unwrap();
    };
    // Flat horizontal capsule and flat box with tiny numerical tilt must not receive
    // violent single-corner roll when landing squarely onto a flat floor via static CCD.
    for (shape, y0) in [
        (
            Shape3d::Capsule(
                Capsule3d::try_from_segment(
                    Vec3::new(-0.102, 0., 0.),
                    Vec3::new(0.102, 0., 0.),
                    0.121,
                )
                .unwrap(),
            ),
            0.20,
        ),
        (
            Shape3d::Box(Box3d::try_new(Vec3::new(0.25, 0.12, 0.25)).unwrap()),
            0.20,
        ),
    ] {
        let mut w = World3d::new();
        make_floor(&mut w);
        let id = w
            .create_body(BodyDesc3d {
                rotation: Quat::from_axis_angle(Vec3::Z, 1e-4),
                linear_velocity: -Vec3::Y * 5.0,
                ..BodyDesc3d::dynamic_at(Vec3::Y * y0)
            })
            .unwrap();
        w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
        w.step(1. / 30.).unwrap();
        assert!(
            w.broad.ccd.solid_time[0] < 1.,
            "expected static CCD landing"
        );
        let (v, ang) = w.body_velocity(id).unwrap();
        assert!(
            ang.length() < 0.05 && v.x.abs() < 0.05 && v.z.abs() < 0.05,
            "flat landing injected artificial whip: v={v:?} w={ang:?}"
        );
    }
    // A genuinely tilted box (30 deg) must keep realistic eccentric spin on impact.
    let mut w = World3d::new();
    make_floor(&mut w);
    let tilted = w
        .create_body(BodyDesc3d {
            rotation: Quat::from_axis_angle(Vec3::Z, 0.52),
            linear_velocity: -Vec3::Y * 5.0,
            ..BodyDesc3d::dynamic_at(Vec3::Y * 0.30)
        })
        .unwrap();
    w.attach_shape(
        tilted,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.25, 0.12, 0.25)).unwrap(),
        )),
    )
    .unwrap();
    w.step(1. / 30.).unwrap();
    assert!(w.broad.ccd.solid_time[0] < 1.);
    let (_, ang) = w.body_velocity(tilted).unwrap();
    assert!(
        ang.z.abs() > 1.0,
        "tilted box lost eccentric impact spin: w={ang:?}"
    );
}

#[test]
fn jointed_chain_discards_phantom_later_static_impact_with_hook_parity() {
    struct NoopHook;
    impl PhysicsHooks3d for NoopHook {}
    let run = |use_hook: bool| {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let g = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
            .unwrap();
        let mut floor = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(10., 0.5, 10.)).unwrap(),
        ));
        floor.enable_contact_hooks = true;
        w.attach_shape(g, floor).unwrap();
        // `lower` hits the floor at t ~ 0.35; `upper` (tilted capsule joined rigidly
        // to `lower`) would independently hit later at t ~ 0.65 if not trimmed first.
        let lower = w
            .create_body(BodyDesc3d {
                linear_velocity: -Vec3::Y * 6.0,
                ..BodyDesc3d::dynamic_at(Vec3::new(0., 0.17, 0.))
            })
            .unwrap();
        w.attach_shape(
            lower,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.10).unwrap())),
        )
        .unwrap();
        let upper_q = Quat::from_axis_angle(Vec3::Z, 0.35);
        let upper_p = Vec3::new(0.30, 0.24, 0.);
        let upper = w
            .create_body(BodyDesc3d {
                rotation: upper_q,
                linear_velocity: -Vec3::Y * 6.0,
                ..BodyDesc3d::dynamic_at(upper_p)
            })
            .unwrap();
        w.attach_shape(
            upper,
            ShapeDesc3d::new(Shape3d::Capsule(
                Capsule3d::try_from_segment(
                    Vec3::new(-0.10, 0., 0.),
                    Vec3::new(0.10, 0., 0.),
                    0.065,
                )
                .unwrap(),
            )),
        )
        .unwrap();
        let pivot = Vec3::new(0.15, 0.205, 0.);
        w.create_joint(JointDesc3d::spherical(
            lower,
            upper,
            JointFrame3d {
                local_anchor_a: pivot - Vec3::new(0., 0.17, 0.),
                local_anchor_b: upper_q.inv_rotate(pivot - upper_p),
                ..Default::default()
            },
        ))
        .unwrap();
        if use_hook {
            w.step_with_hooks(1. / 30., &InlineScheduler, &NoopHook)
                .unwrap();
        } else {
            w.step(1. / 30.).unwrap();
        }
        let t0 = w.broad.ccd.solid_time[0];
        let t1 = w.broad.ccd.solid_time[1];
        assert!(
            t0 < 0.5 && (t1 - t0).abs() < 1e-6,
            "expected synchronized trim: t0={t0} t1={t1}"
        );
        let (_, wu) = w.body_velocity(upper).unwrap();
        assert!(
            wu.length() < 1e-4,
            "trimmed neighbor received phantom late impact impulse: w={wu:?}"
        );
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn independent_face_matches_general_response_and_event_bits() {
    // A distant second leaf forces the full sweep with identical local geometry.
    let run = |axis: Vec3, general: bool, slip: Vec3, spin: Vec3, tilted: bool| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_dynamic_ccd: false,
                ..Default::default()
            },
        )
        .unwrap();
        let wall = w
            .create_body(BodyDesc3d {
                rotation: if tilted {
                    Quat::from_axis_angle(Vec3::Y, 0.07)
                } else {
                    Quat::IDENTITY
                },
                ..BodyDesc3d::static_at(Vec3::ZERO)
            })
            .unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        shape.restitution = 0.75;
        shape.enable_hit_events = true;
        w.attach_shape(wall, shape).unwrap();
        let body = w
            .create_body(BodyDesc3d {
                is_bullet: true,
                linear_velocity: axis * 180. + slip,
                angular_velocity: spin,
                ..BodyDesc3d::dynamic_at(axis * (-1.))
            })
            .unwrap();
        w.attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.08).unwrap())),
        )
        .unwrap();
        if general {
            let extra = w
                .create_body(BodyDesc3d::static_at(Vec3::splat(120.)))
                .unwrap();
            w.attach_shape(
                extra,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
            )
            .unwrap();
        }
        w.step(1. / 60.).unwrap();
        assert!(w.broad.ccd.bends.is_empty() && w.broad.ccd.versions.is_empty());
        let hits: Vec<_> = w
            .events()
            .contacts
            .iter()
            .filter_map(|e| match e.kind {
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => Some((normal_impulse.to_bits(), approach_speed.to_bits())),
                _ => None,
            })
            .collect();
        assert_eq!(hits.len(), 1);
        let (v, omega) = w.body_velocity(body).unwrap();
        let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        (
            bits(w.body_transform(body).unwrap().p),
            bits(v),
            bits(omega),
            hits,
            w.broad.ccd.solid_time[0].to_bits(),
        )
    };
    for axis in [Vec3::X, -Vec3::Y, Vec3::Z, -Vec3::X] {
        for (slip, spin, tilted) in [
            (Vec3::ZERO, Vec3::ZERO, false),
            (Vec3::ONE, Vec3::ZERO, false),
            (Vec3::ZERO, Vec3::Y, false),
            (Vec3::ZERO, Vec3::ZERO, true),
        ] {
            assert_eq!(
                run(axis, false, slip, spin, tilted),
                run(axis, true, slip, spin, tilted)
            );
        }
    }
}
