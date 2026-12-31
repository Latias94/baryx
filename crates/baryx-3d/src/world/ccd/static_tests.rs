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
