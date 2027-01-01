use super::*;
#[test]
fn slop_tracks_opposite_corner_across_rotation() {
    let box_shape = Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.1, 0.1)).unwrap());
    let still = (Vec3::ZERO, Quat::IDENTITY);
    let crossing = |angle, drop| {
        fraction_plus_slop(
            (0., still, still),
            ::core::iter::once((
                1.,
                (-Vec3::Y * drop, Quat::from_axis_angle(Vec3::Z, angle)),
                still,
            )),
            Vec3::Y,
            Vec3::ZERO,
            Vec3::ZERO,
            Some(Support {
                shape: &box_shape,
                arm: Vec3::ZERO,
                base: Quat::from_axis_angle(Vec3::Z, -0.6),
            }),
            0.005,
        )
    };
    // The original low corner rises away. Only the opposite corner
    // crosses the budget as the box rotates through horizontal.
    let t = crossing(0.7, 0.53);
    assert!((0.86..0.95).contains(&t), "{t}");
    // Tangential/separating linear motion never triggers a false crossing.
    assert_eq!(crossing(0., -0.01), 1.);
    assert_eq!(crossing(0., 0.), 1.);
}

#[test]
fn exhausted_recasts_retain_only_certified_intervals() {
    let mut c = CcdScratch::default();
    c.recast_count.resize(2, 0);
    c.clamped.extend([false, true]);
    c.solid_time.extend([1., 0.25]);
    c.states.resize(
        2,
        BodyState3d {
            delta_pos: Vec3::X,
            delta_rot: Quat::from_axis_angle(Vec3::Y, 1.),
            ..Default::default()
        },
    );
    c.hits.resize(2, Ok(None));
    c.versions.resize(2, 0);
    let previous = c.states[1];
    for i in 0..2 {
        for _ in 0..4 {
            assert!(c.allow_recast(i));
        }
        assert!(!c.allow_recast(i));
        assert!(!c.allow_recast(i));
        c.stop_recasts(i, 0., &[]);
    }
    assert_eq!(c.states[0].delta_pos, Vec3::ZERO);
    assert_eq!(c.states[0].delta_rot, Quat::IDENTITY);
    assert_eq!(c.states[1].delta_pos, previous.delta_pos);
    assert_eq!(c.states[1].delta_rot, previous.delta_rot);
    assert_eq!(c.solid_time, [0., 0.25]);
    assert_eq!(c.versions, [1, 0]);
}

#[test]
fn retry_frontier_clamps_free_bullets_even_without_a_queued_hit() {
    let mut c = CcdScratch::default();
    c.states.resize(2, BodyState3d::default());
    c.hits.resize(2, Ok(None));
    c.recast_count.extend([MAX_CCD_RECASTS_PER_BODY, 0]);
    c.clamped.resize(2, false);
    c.solid_time.resize(2, 1.);
    c.versions.resize(2, 0);
    assert!(!c.allow_recast(0));
    c.stop_recasts(
        0,
        0.25,
        &[(Vec3::Y, Quat::IDENTITY), (Vec3::X, Quat::IDENTITY)],
    );
    assert_eq!(c.states[0].delta_pos, Vec3::Y * 0.5);
    assert_eq!(c.solid_time[0], 0.25);
    // An unrelated free body is untouched by another body's recast cap until
    // global queue exhaustion explicitly invokes clamp_free on remaining bodies.
    assert!(!c.clamped[1]);
    c.clamp_free(
        1,
        0.25,
        &[(Vec3::Y, Quat::IDENTITY), (Vec3::X, Quat::IDENTITY)],
    );
    assert_eq!(c.states[1].delta_pos, Vec3::Y * 0.5);
    assert_eq!(c.solid_time[1], 0.25);
}
#[test]
fn sensor_target_moves_to_impact_then_waits() {
    let end = Quat::from_axis_angle(Vec3::Z, 1.);
    let sample = |t, stop| pipeline::sample_stopped(&[], 1, t, stop, Vec3::X, end);
    assert_eq!(sample(0.125, 0.25).0, Vec3::X * 0.5);
    for t in [0.25, 0.5, 1.] {
        assert_eq!(sample(t, 0.25), (Vec3::X, end));
    }
    assert_eq!(sample(0., 0.), (Vec3::X, end));
}

#[test]
fn seam_occluder_must_block_the_sweep_at_tick_start() {
    struct FacePolicy(ShapeId, ContactResponseMode, ::core::cell::Cell<usize>);
    impl PhysicsHooks3d for FacePolicy {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            if c.shapes.contains(&self.0) {
                self.2.set(self.2.get() + 1);
                c.mode = self.1;
            }
        }
    }
    for mode in [
        None,
        Some(ContactResponseMode::Ignore),
        Some(ContactResponseMode::Solve),
    ] {
        let one_way = mode.is_none();
        let (mut w, left, right, body, _) = hooks::seam_scene();
        w.set_body_transform(body, Vec3::new(-0.8, 0.45, 0.), Quat::IDENTITY)
            .unwrap();
        if one_way {
            w.set_one_way_surface(left, Some(OneWaySurface3d { normal: Vec3::Y }))
                .unwrap();
        }
        w.publish_with(&InlineScheduler).unwrap();
        let b = *w.s.sim(w.s.slot(body).unwrap());
        // The rising path starts behind the platform but reaches the seam
        // within the one-way tolerance, before any passage latch exists.
        let v = BodyState3d {
            delta_pos: Vec3::new(1., if one_way { 0.06 } else { 0. }, 0.),
            ..Default::default()
        };
        let hook = FacePolicy(left, mode.unwrap_or_default(), Default::default());
        let policy = mode.map(|_| &hook as &dyn PhysicsHooks3d);
        if policy.is_some() {
            w.detect(1. / 64., &InlineScheduler, &AllowAllContactFilter, policy)
                .unwrap();
        }
        assert!(!w.s.passage.ignores(left, body));
        let hit = w
            .search_ordered(&b, &v, &AllowAllContactFilter, policy, None)
            .unwrap();
        let expected = (mode != Some(ContactResponseMode::Solve)).then_some(right);
        assert_eq!(hit.map(|h| h.key.1), expected, "mode={mode:?}");
        assert_eq!(hook.2.get(), usize::from(!one_way));
    }
}

#[test]
fn planar_budget_checks_the_whole_arc_and_keeps_exposed_edges() {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for z in 0..5 {
        for x in 0..5 {
            vertices.push(Vec3::new(x as f32 - 2., 0., z as f32 - 2.));
            if x < 4 && z < 4 {
                let i = 5 * z + x;
                indices.extend([[i, i + 5, i + 1], [i + 1, i + 5, i + 6]]);
            }
        }
    }
    let mesh = geom::TriMesh3d::try_new(vertices, indices).unwrap();
    let half = Vec3::new(0.25, 0.1, 0.2);
    let shape = Shape3d::Box(Box3d::try_new(half).unwrap());
    let check = |x, angle, drop| {
        let start = Transform3 {
            p: Vec3::new(x, 0.1, 0.),
            q: Quat::IDENTITY,
        };
        let path = [
            (-Vec3::Y * drop, Quat::from_axis_angle(Vec3::Z, angle)),
            (Vec3::ZERO, Quat::IDENTITY),
        ];
        let support = Support {
            shape: &shape,
            arm: Vec3::ZERO,
            base: start.q,
        };
        let swept = sweep_path::<true>(&shape, start, Vec3::ZERO, path.into_iter(), |axis| {
            support.rotation_radius(axis, || support.radius())
        });
        smooth_support_within_budget(
            &mesh,
            swept.bounds,
            start,
            Vec3::ZERO,
            half,
            &path,
            0.005,
            SimdMode::Scalar4,
        )
    };
    assert!(check(0., 0.01, 0.));
    assert!(!check(0., 0.04, 0.));
    assert!(!check(0., 0., 0.006));
    assert!(!check(1.9, 0.01, 0.));
}

#[test]
fn linear_reversal_crosses_static_sensor_and_hits_thin_wall() {
    for sensor in [true, false] {
        let mut w = World3d::try_with_config(
            -Vec3::X * 1024.,
            SolverConfig {
                substeps: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let wall = w
            .create_body(BodyDesc3d::static_at(Vec3::X * 0.0625))
            .unwrap();
        let mut desc = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.005, 1., 1.)).unwrap(),
        ));
        desc.is_sensor = sensor;
        let target = w.attach_shape(wall, desc).unwrap();
        let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.015).unwrap())),
        )
        .unwrap();
        if sensor {
            w.set_body_locked_axes(body, LockedAxes3d::ROTATION_LOCKED)
                .unwrap();
        }
        w.set_body_velocity(body, Vec3::X * 24., Vec3::ZERO)
            .unwrap();
        w.step(1. / 32.).unwrap();
        assert!(w.events().quarantined.is_empty());
        if sensor {
            assert!(
                w.events()
                    .sensors
                    .iter()
                    .any(|e| e.sensor_shape == target && e.visitor_body == body)
            );
        } else {
            // The final velocity already separates, so there is no impact
            // impulse. The solid cutoff must still match the outbound TOI.
            let toi = (0.0625 - 0.005 - 0.015) / (0.125 * 2.);
            assert!((w.broad.ccd.solid_time[0] - toi).abs() < 1e-4);
        }
    }
}

#[test]
fn near_kinematic_reuses_committed_tree_for_dynamic_targets_only() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_kinematic_containment: false,
            ..Default::default()
        },
    )
    .unwrap();
    let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
    let ball = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.3))
        .unwrap();
    let shape = w.attach_shape(ball, sphere.clone()).unwrap();
    let far = w
        .create_body(BodyDesc3d::dynamic_at(-Vec3::X * 5.))
        .unwrap();
    w.attach_shape(far, sphere.clone()).unwrap();
    for i in 0..LINEAR_TARGETS {
        let p = Vec3::Y * i as f32;
        let wall = w.create_body(BodyDesc3d::kinematic_at(p)).unwrap();
        w.attach_shape(wall, sphere.clone()).unwrap();
        w.set_kinematic_target(wall, p + Vec3::X * 0.2, Quat::IDENTITY)
            .unwrap();
    }
    w.step(1. / 60.).unwrap();
    let moving = &w.broad.ccd.moving;
    assert!(moving.reuse.is_some());
    assert!(moving.near_kinematic[w.s.slot(ball).unwrap().local_index as usize]);
    assert_eq!(moving.near_kinematic.iter().filter(|&&hit| hit).count(), 1);
    // Prescribed TOI still runs with containment disabled.
    assert!(w.body_transform(ball).unwrap().p.x > 0.3);
    let mut visited = Vec::new();
    for leaf in &moving.kinematic_leaves {
        moving.visit_targets(
            (w.layers.awake.committed(), &w.s.shapes),
            leaf.bounds,
            leaf.filter,
            w.s.config.simd_mode,
            MovingTargets::Dynamic,
            |id, _| visited.push(id),
        );
    }
    assert_eq!(visited, [shape.index]);
}

#[test]
fn broad_reversal_hits_static_wall_with_or_without_unrelated_sensor() {
    for shape in [
        Shape3d::Sphere(Sphere3d::try_new(2.).unwrap()),
        Shape3d::Box(Box3d::try_new(Vec3::splat(2.)).unwrap()),
    ] {
        let hits = [false, true].map(|sensor| {
            let mut w = World3d::try_with_config(
                -Vec3::X * 1024.,
                SolverConfig {
                    substeps: 2,
                    ..Default::default()
                },
            )
            .unwrap();
            let wall = w
                .create_body(BodyDesc3d::static_at(Vec3::X * 2.0625))
                .unwrap();
            let mut d = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.005, 3., 3.)).unwrap(),
            ));
            w.attach_shape(wall, d.clone()).unwrap();
            if sensor {
                d.local_transform.p = Vec3::Y * 20.;
                d.is_sensor = true;
                w.attach_shape(wall, d).unwrap();
            }
            let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
            w.attach_shape(body, ShapeDesc3d::new(shape.clone()))
                .unwrap();
            w.set_body_velocity(body, Vec3::X * 24., Vec3::ZERO)
                .unwrap();
            w.step(1. / 32.).unwrap();
            assert!(w.events().quarantined.is_empty());
            // Equal and opposite 0.125 m substeps leave a zero-length chord.
            let toi = w.broad.ccd.solid_time.first().copied().unwrap_or(1.);
            assert!(
                (toi - (0.0625 - 0.005) / 0.25).abs() < 1e-4,
                "{sensor} {toi}"
            );
            (
                toi,
                w.body_transform(body).unwrap(),
                w.body_velocity(body).unwrap(),
            )
        });
        assert_eq!(hits[0], hits[1]);
    }
}

#[test]
fn broad_angular_torque_reversal_hits_static_wall_with_or_without_unrelated_sensor() {
    let hits = [false, true].map(|sensor| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let wall = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0., 2.04, 1.5)))
            .unwrap();
        let mut wd = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(3., 0.005, 0.5)).unwrap(),
        ));
        w.attach_shape(wall, wd.clone()).unwrap();
        if sensor {
            wd.local_transform.p = Vec3::Y * 20.;
            wd.is_sensor = true;
            w.attach_shape(wall, wd).unwrap();
        }
        let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(2.)).unwrap())),
        )
        .unwrap();
        // Reverse angular velocity cleanly over two substeps so net delta_rot == I,
        // while the corner at (0, 2, 2) arcs upward past y = 2.04 on substep 0.
        w.set_body_mass_properties(body, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();
        w.set_body_velocity(body, Vec3::ZERO, Vec3::X * -6.)
            .unwrap();
        w.apply_torque(body, Vec3::X * 256.).unwrap();
        w.step(1. / 32.).unwrap();
        assert!(w.events().quarantined.is_empty());
        let toi = w.broad.ccd.solid_time.first().copied().unwrap_or(1.);
        assert!(
            toi < 1.,
            "sensor={sensor} missed angular reversal: toi={toi}"
        );
        (
            toi,
            w.body_transform(body).unwrap(),
            w.body_velocity(body).unwrap(),
        )
    });
    assert_eq!(hits[0], hits[1]);
}

#[test]
fn linear_track_sampling_skips_smooth_cruising_and_honors_smallest_compound_shape() {
    // Ordinary cruising speed under normal gravity stays well within the straight
    // chord bound (0.25 * 9.81 / 3600 = 0.68 mm << 20 mm) for both single shapes
    // and rotation-locked compounds.
    let mut cruise = World3d::try_with_config(-Vec3::Y * 9.81, SolverConfig::default()).unwrap();
    let single = cruise
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 2.))
        .unwrap();
    cruise
        .attach_shape(
            single,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.8, 0.2, 1.45)).unwrap(),
            )),
        )
        .unwrap();
    cruise
        .set_body_velocity(single, Vec3::Z * 10., Vec3::ZERO)
        .unwrap();
    let compound = cruise
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(5., 2., 0.)))
        .unwrap();
    cruise
        .attach_shape(
            compound,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.4)).unwrap())),
        )
        .unwrap();
    let mut off = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
    off.local_transform.p = Vec3::X * 0.5;
    cruise.attach_shape(compound, off).unwrap();
    cruise
        .set_body_locked_axes(compound, LockedAxes3d::ROTATION_LOCKED)
        .unwrap();
    cruise
        .set_body_velocity(compound, Vec3::Z * 10., Vec3::ZERO)
        .unwrap();
    cruise.step(1. / 60.).unwrap();
    assert!(cruise.solver.path(0).is_empty());
    assert!(cruise.solver.path(1).is_empty());
    let floor = cruise.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
    cruise
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10., 0.5, 10.)).unwrap(),
            )),
        )
        .unwrap();
    cruise.step(1. / 60.).unwrap();
    assert!(cruise.solver.path(0).is_empty());
    assert!(cruise.solver.path(1).is_empty());

    // Under acceleration whose reversal arc (0.25 * 72 / 1024 = 0.0176 m) is below
    // the large shape's sensor sampling threshold (0.02 m) but above the small shape's (0.0075 m),
    // both attachment orders must sample and detect the sensor crossing.
    for small_first in [true, false] {
        let mut w = World3d::try_with_config(
            -Vec3::X * 72.,
            SolverConfig {
                substeps: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let sensor_body = w
            .create_body(BodyDesc3d::static_at(Vec3::X * 2.024))
            .unwrap();
        let mut sensor = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.005, 1., 1.)).unwrap(),
        ));
        sensor.is_sensor = true;
        let target = w.attach_shape(sensor_body, sensor).unwrap();

        let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let large = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        let mut small = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.015).unwrap()));
        small.local_transform.p = Vec3::X * 2.0;
        if small_first {
            w.attach_shape(body, small).unwrap();
            w.attach_shape(body, large).unwrap();
        } else {
            w.attach_shape(body, large).unwrap();
            w.attach_shape(body, small).unwrap();
        }
        w.set_body_locked_axes(body, LockedAxes3d::ROTATION_LOCKED)
            .unwrap();
        w.set_body_velocity(body, Vec3::X * 1.6875, Vec3::ZERO)
            .unwrap();
        w.step(1. / 32.).unwrap();
        assert!(w.events().quarantined.is_empty());
        assert!(
            w.events()
                .sensors
                .iter()
                .any(|e| e.sensor_shape == target && e.visitor_body == body),
            "small_first={small_first}"
        );
    }
}

#[test]
fn convex_hull_width_uses_inscribed_radius_plus_margin() {
    let verts = [
        Vec3::X * 0.5,
        -Vec3::X * 0.5,
        Vec3::Y * 0.5,
        -Vec3::Y * 0.5,
        Vec3::Z * 0.5,
        -Vec3::Z * 0.5,
    ];
    let hull = geom::ConvexHull3d::try_from_points(&verts, 0.02).unwrap();
    let expected = 2. * (hull.inscribed_radius() + hull.radius());
    let shape = Shape3d::ConvexHull(hull.into());
    assert_eq!(width(&shape), expected);
    assert!(
        width(&shape) > 0.5,
        "expected real hull thickness, got {}",
        width(&shape)
    );
}

#[test]
fn smooth_kinematic_rotation_collapses_track_while_large_turn_samples() {
    let build = |ang_speed: f32| {
        let mut w = World3d::new();
        let drum = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
        for sign in [-1., 1.] {
            let mut wall = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(4., 0.2, 4.)).unwrap(),
            ));
            wall.local_transform.p = Vec3::Y * (sign * 4.2);
            w.attach_shape(drum, wall).unwrap();
        }
        let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
        )
        .unwrap();
        w.set_body_velocity(drum, Vec3::ZERO, Vec3::Z * ang_speed)
            .unwrap();
        w.step(1. / 60.).unwrap();
        (w.solver.path(0).len(), w.solver.path(1).len())
    };
    // Slow tumbler rotation (0.5 rad/s -> 0.0083 rad/tick << pi/2) uses one constant-twist arc.
    assert_eq!(build(0.5), (0, 0));
    // Large turn (>= pi/2 per tick) retains multi-substep sampling for the kinematic drum.
    assert!(build(::core::f32::consts::PI * 60.).0 > 0);
}

#[test]
fn damped_dynamic_retains_substep_track_and_hits_moving_thin_wall() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let ball = w
        .create_body(BodyDesc3d {
            linear_damping: 240.0,
            linear_velocity: Vec3::X * 96.0,
            ..BodyDesc3d::dynamic_at(Vec3::ZERO)
        })
        .unwrap();
    w.attach_shape(
        ball,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.01).unwrap())),
    )
    .unwrap();
    let wall = w
        .create_body(BodyDesc3d {
            linear_velocity: Vec3::X * (0.4 * 60.0),
            ..BodyDesc3d::kinematic_at(Vec3::X * 0.06)
        })
        .unwrap();
    w.attach_shape(
        wall,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.01, 2.0, 2.0)).unwrap(),
        )),
    )
    .unwrap();
    w.step(1. / 60.).unwrap();
    assert!(
        w.solver.path(0).len() >= 4,
        "high-damping dynamic must retain substep track"
    );
    assert!(
        w.broad.ccd.clamped[0],
        "damped dynamic crossing moving thin wall mid-frame must be caught by CCD"
    );
}

#[test]
fn kinematic_push_sweeps_small_spheres_without_tunneling() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let sphere = |filter: CollisionFilter| {
        let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.003).unwrap()));
        d.filter = filter;
        d
    };
    let s1 = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.attach_shape(s1, sphere(CollisionFilter::new(0b01, 0b11)))
        .unwrap();
    let s2 = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.009))
        .unwrap();
    w.attach_shape(s2, sphere(CollisionFilter::new(0b10, 0b01)))
        .unwrap();
    let plate = w
        .create_body(BodyDesc3d {
            linear_velocity: Vec3::X * (0.055 * 60.0),
            ..BodyDesc3d::kinematic_at(Vec3::X * -0.54)
        })
        .unwrap();
    let mut pd = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.5, 1.0, 1.0)).unwrap(),
    ));
    pd.filter = CollisionFilter::new(0b100, 0b01);
    w.attach_shape(plate, pd).unwrap();
    w.step(1. / 60.).unwrap();
    let x1 = w.body_transform(s1).unwrap().p.x;
    let x2 = w.body_transform(s2).unwrap().p.x;
    assert!(
        x1 <= x2,
        "small pushed sphere s1 tunneled past s2: x1={x1:.5}, x2={x2:.5}"
    );
}

fn push_chain(
    config: SolverConfig,
    (pivot, target, rotation): (Vec3, Vec3, Quat),
    half_width: f32,
    incoming: bool,
    reverse: bool,
) -> [(BodyPose3d, (Vec3, Vec3)); 2] {
    let mut w = World3d::try_with_config(Vec3::ZERO, config).unwrap();
    let wall = w.create_body(BodyDesc3d::kinematic_at(pivot)).unwrap();
    let mut d = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(half_width, 1., 1.)).unwrap(),
    ));
    d.local_transform.p = -pivot;
    w.attach_shape(wall, d).unwrap();
    w.set_kinematic_target(wall, target, rotation).unwrap();
    let mut ids = [BodyId::from_raw(0, 0); 2];
    let x = [0.24, if incoming { 0.725 } else { 0.67 }];
    for i in if reverse { [1, 0] } else { [0, 1] } {
        let mut d = BodyDesc3d::dynamic_at(Vec3::X * x[i]);
        if incoming && i == 1 {
            d.linear_velocity = -Vec3::X * 1.5;
        }
        ids[i] = w.create_body(d).unwrap();
        w.attach_shape(
            ids[i],
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap())),
        )
        .unwrap();
    }
    w.step(1. / 60.).unwrap();
    assert!(w.events().quarantined.is_empty());
    ids.map(|id| (w.body_transform(id).unwrap(), w.body_velocity(id).unwrap()))
}

#[test]
fn carried_piston_is_independent_of_awake_order() {
    // The incoming support queries first in reverse order. Its endpoint
    // misses A's original sweep but overlaps A's carried pose by 120 mm.
    let config = SolverConfig {
        enable_dynamic_ccd: false,
        ..Default::default()
    };
    let run = |reverse| {
        let states = push_chain(
            config,
            (Vec3::ZERO, Vec3::X * 0.21, Quat::IDENTITY),
            0.01,
            true,
            reverse,
        );
        let overlap = 0.4 - (states[1].0.p - states[0].0.p).length();
        assert!(overlap <= 0.005, "{reverse} {states:?} {overlap}");
        states
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn carried_rotating_piston_and_eccentric_paddle_converge() {
    let pivot = -Vec3::Y * 2.;
    for wall @ (start, target, rotation) in [
        (
            Vec3::ZERO,
            Vec3::X * 0.21,
            Quat::from_axis_angle(Vec3::X, 0.001),
        ),
        (pivot, pivot, Quat::from_axis_angle(Vec3::Z, -0.105)),
    ] {
        // With zero slop and no dynamic recast, two rounds leave 145 / 4 mm
        // of the piston's initial compression. Also check the default solver.
        let isolated = SolverConfig {
            enable_dynamic_ccd: false,
            linear_slop: 0.,
            ..Default::default()
        };
        for (config, half) in [(isolated, 0.005), (SolverConfig::default(), 0.01)] {
            let [a, b] = push_chain(config, wall, half, false, false).map(|s| s.0.p);
            let overlap = 0.4 - (b - a).length();
            let intrusion = half + 0.2 - rotation.inv_rotate(a - target).x;
            assert!(
                overlap <= 0.005 && intrusion <= 0.005,
                "{start:?} {half} {overlap} {intrusion}"
            );
        }
    }
}

#[test]
fn symmetric_two_sided_carried_push_resolves_inner_pair_and_ignores_unrelated_kinematic() {
    // 1. Two-sided push of 4 staggered spheres must resolve the inner pair within linear_slop.
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let sp = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
    let mut ids = [BodyId::from_raw(0, 0); 4];
    for (k, (x, y)) in [
        (-0.191, -0.01),
        (-0.061, -0.01),
        (0.061, 0.01),
        (0.191, 0.01),
    ]
    .into_iter()
    .enumerate()
    {
        ids[k] = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, y, 0.0)))
            .unwrap();
        w.attach_shape(ids[k], sp.clone()).unwrap();
    }
    for (sign, x0) in [(-1.0f32, -0.771f32), (1.0f32, 0.771f32)] {
        let plate = w
            .create_body(BodyDesc3d {
                linear_velocity: Vec3::X * (-sign * 0.088 * 60.0),
                ..BodyDesc3d::kinematic_at(Vec3::X * x0)
            })
            .unwrap();
        w.attach_shape(
            plate,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.5, 1.0, 1.0)).unwrap(),
            )),
        )
        .unwrap();
    }
    w.step(1. / 60.).unwrap();
    let dist = (w.body_transform(ids[2]).unwrap().p - w.body_transform(ids[1]).unwrap().p).length();
    let pen = 0.1 - dist;
    assert!(
        pen <= 0.006,
        "two-sided carried push missed inner pair: pen={pen:.5}m (dist={dist:.5}m)"
    );

    // 2. Adding a faraway filtered-out kinematic must not alter local carried dynamics.
    let run = |with_far_kin: bool| {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let kin = w
            .create_body(BodyDesc3d {
                linear_velocity: Vec3::X * (0.07 * 60.0),
                ..BodyDesc3d::kinematic_at(Vec3::ZERO)
            })
            .unwrap();
        for sy in [-1.0, 1.0] {
            let mut wd = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.5, 0.1, 0.5)).unwrap(),
            ));
            wd.local_transform.p = Vec3::Y * sy;
            wd.filter = CollisionFilter::new(0b01, 0b01);
            w.attach_shape(kin, wd).unwrap();
        }
        let a = w
            .create_body(BodyDesc3d {
                linear_velocity: Vec3::X * (0.07 * 60.0),
                ..BodyDesc3d::dynamic_at(Vec3::ZERO)
            })
            .unwrap();
        let mut sd = sp.clone();
        sd.filter = CollisionFilter::new(0b01, 0b01);
        w.attach_shape(a, sd.clone()).unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::X * 0.16))
            .unwrap();
        w.attach_shape(b, sd).unwrap();
        if with_far_kin {
            let far = w
                .create_body(BodyDesc3d {
                    linear_velocity: Vec3::Y * 5.0,
                    ..BodyDesc3d::kinematic_at(Vec3::new(100.0, 0.0, 0.0))
                })
                .unwrap();
            let mut fd = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
            fd.filter = CollisionFilter::new(0b1000, 0b1000);
            w.attach_shape(far, fd).unwrap();
        }
        w.step(1. / 60.).unwrap();
        (
            w.body_transform(a).unwrap().p,
            w.body_transform(b).unwrap().p,
        )
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn initial_overlap_core_policy_and_kinematic_containment_toggle_3d() {
    const DT: f32 = 1. / 60.;
    let run_overlap = |floor_half_y: f32, speed: f32, is_bullet: bool| -> f32 {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -floor_half_y, 0.0)))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(5.0, floor_half_y, 5.0)).unwrap(),
            )),
        )
        .unwrap();
        let fast = w
            .create_body(BodyDesc3d {
                is_bullet,
                linear_velocity: Vec3::new(0.0, -speed, 0.0),
                ..BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.499, 0.0))
            })
            .unwrap();
        w.attach_shape(
            fast,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.step(DT).unwrap();
        0.5 - w.body_transform(fast).unwrap().p.y
    };
    let thin_pen = run_overlap(0.02, 240.0, false);
    assert!(
        thin_pen <= 0.015,
        "3D thin-wall non-bullet InitialOverlap tunneled past core cap: pen={thin_pen:.4}m"
    );
    let thick_extreme_pen = run_overlap(1.0, 2400.0, false);
    assert!(
        thick_extreme_pen <= 0.015,
        "3D extreme core-crossing non-bullet InitialOverlap must clamp cleanly: pen={thick_extreme_pen:.4}m"
    );
    let bullet_pen = run_overlap(1.0, 240.0, true);
    assert!(
        bullet_pen <= 0.01,
        "3D bullet InitialOverlap must stay within linear_slop: pen={bullet_pen:.4}m"
    );

    // `enable_kinematic_containment` round-trips through snapshot, binary, digest, and diff,
    // and cleanly bypasses post-CCD carried projection when disabled.
    let mut w_off = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_kinematic_containment: false,
            ..Default::default()
        },
    )
    .unwrap();
    let w_on = World3d::new();
    assert!(diff_world_state_3d(&w_off, &w_on).is_some());
    assert_ne!(
        w_off.state_digest(DigestMode::ExactInternal).unwrap(),
        w_on.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut bytes = Vec::new();
    w_off.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert!(!restored.config().enable_kinematic_containment);
    assert!(diff_world_state_3d(&restored, &w_on).is_some());
    assert_eq!(diff_world_state_3d(&restored, &w_off), None);

    // Disabling kinematic containment skips the post-CCD two-sided projection pass cleanly.
    let sp = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
    let mut ids = [BodyId::from_raw(0, 0); 4];
    for (k, (x, y)) in [
        (-0.191, -0.01),
        (-0.061, -0.01),
        (0.061, 0.01),
        (0.191, 0.01),
    ]
    .into_iter()
    .enumerate()
    {
        ids[k] = w_off
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, y, 0.0)))
            .unwrap();
        w_off.attach_shape(ids[k], sp.clone()).unwrap();
    }
    for (sign, x0) in [(-1.0f32, -0.771f32), (1.0f32, 0.771f32)] {
        let plate = w_off
            .create_body(BodyDesc3d {
                linear_velocity: Vec3::X * (-sign * 0.088 * 60.0),
                ..BodyDesc3d::kinematic_at(Vec3::X * x0)
            })
            .unwrap();
        w_off
            .attach_shape(
                plate,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.5, 1.0, 1.0)).unwrap(),
                )),
            )
            .unwrap();
    }
    w_off.step(DT).unwrap();
    // Without post-CCD containment, the kinematic plate (inner face at x = -0.183)
    // embeds into outer sphere `ids[0]` instead of projecting the 4-sphere chain inward.
    let wall_pen_off = (-0.183 + 0.05) - w_off.body_transform(ids[0]).unwrap().p.x;
    assert!(
        wall_pen_off > 0.015,
        "disabling enable_kinematic_containment should skip post-CCD wall projection (wall_pen={wall_pen_off:.5}m)"
    );
}

#[test]
fn narrowphase_end_followed_by_same_step_ccd_impact_never_emits_duplicate_begin() {
    const DT: f32 = 1.0 / 60.0;
    let mut w = World3d::new();
    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    let floor_s = w
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(12.0, 0.5, 12.0)).unwrap(),
            )),
        )
        .unwrap();
    let body = w
        .create_body(BodyDesc3d {
            is_bullet: true,
            ..BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.49, 0.0))
        })
        .unwrap();
    let body_s = w
        .attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    let mut active = alloc::collections::BTreeSet::new();
    let check_events = |active: &mut alloc::collections::BTreeSet<(ShapeId, ShapeId)>,
                        events: &StepEvents,
                        tick: usize| {
        for e in &events.contacts {
            let key = (e.shape_a, e.shape_b);
            match e.kind {
                ContactEventKind::Begin => {
                    assert!(
                        active.insert(key),
                        "tick {tick}: duplicate Begin for {key:?}"
                    );
                }
                ContactEventKind::End => {
                    assert!(
                        active.remove(&key),
                        "tick {tick}: unmatched End for {key:?}"
                    );
                }
                ContactEventKind::Hit { .. } => {}
            }
        }
    };
    // Tick 0: establish initial touching contact with floor (top at y = 0.0).
    w.step(DT).unwrap();
    check_events(&mut active, w.events(), 0);
    assert!(active.contains(&(floor_s, body_s)));

    // Use non-teleporting pose sync so contact history is retained (zero pre-step pending End).
    // Lift 0.25 m above floor (past speculative distance -> narrowphase emits End) while firing
    // downward at 40 m/s (0.67 m/step -> same-step CCD impact re-establishes touching & emits Begin).
    w.sync_body_transform(body, Vec3::new(0.0, 0.75, 0.0), Quat::IDENTITY, false)
        .unwrap();
    assert_eq!(
        w.s.pending.contacts().len(),
        0,
        "precondition failed: test requires intra-step End+Begin with empty pending queue"
    );
    w.set_body_velocity(body, Vec3::new(0.0, -40.0, 0.0), Vec3::ZERO)
        .unwrap();
    w.step(DT).unwrap();
    w.validate_invariants().unwrap();
    check_events(&mut active, w.events(), 1);
    assert!(
        w.s.contacts
            .live_pairs()
            .any(|p| p.shapes == [floor_s, body_s] && p.touching),
        "tick 1 CCD sweep must re-establish touching contact"
    );
    assert!(
        active.contains(&(floor_s, body_s)),
        "tick 1 must cancel intra-step End+Begin and keep contact active"
    );

    // Launch upward clear of the floor and verify clean single End.
    w.set_body_velocity(body, Vec3::new(0.0, 40.0, 0.0), Vec3::ZERO)
        .unwrap();
    for tick in 2..=6 {
        w.step(DT).unwrap();
        w.validate_invariants().unwrap();
        check_events(&mut active, w.events(), tick);
    }
    assert!(
        active.is_empty(),
        "contact leaked after flying clear: {active:?}"
    );
}

#[test]
fn zero_page_quarantine_failure_preserves_pending_end_for_retry() {
    const DT: f32 = 1.0 / 60.0;
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    let floor_s = w
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
            )),
        )
        .unwrap();
    let doomed = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.4, 0.0)))
        .unwrap();
    let doomed_s = w
        .attach_shape(
            doomed,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    let runaway = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(3.0, 5.0, 0.0)))
        .unwrap();
    w.attach_shape(
        runaway,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();

    w.step(DT).unwrap();
    assert!(w.events().contacts.iter().any(|e| e.shape_a == floor_s
        && e.shape_b == doomed_s
        && e.kind == ContactEventKind::Begin));

    // Destroy `doomed` so a pending End is queued, then configure `runaway` to trigger
    // finite-overflow quarantine on the next step under a strict 0-page CoW budget.
    w.destroy_body(doomed).unwrap();
    w.set_gravity(Vec3::new(0.0, -1.0e20, 0.0)).unwrap();
    w.set_body_gravity_scale(runaway, 1.0e20).unwrap();
    w.reserve_rollback_capacity(8, 8, 8, 0).unwrap();

    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let digest_before = w.state_digest(DigestMode::ExactInternal).unwrap();

    // Shared snapshot + 0 CoW pages must reject late quarantine atomically without losing pending End.
    assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        digest_before
    );
    assert_eq!(w.s.pending.contacts().len(), 1);
    w.validate_invariants().unwrap();

    // Drop the shared snapshot and retry -> pending End must be emitted cleanly alongside quarantine.
    drop(snap);
    w.step(DT).unwrap();
    w.validate_invariants().unwrap();
    assert!(
        w.events().contacts.iter().any(|e| e.shape_a == floor_s
            && e.shape_b == doomed_s
            && e.kind == ContactEventKind::End),
        "pending End lost after failed 0-page quarantine retry: {:?}",
        w.events().contacts
    );
    assert!(w.events().quarantined.iter().any(|q| q.body_id == runaway));
}

#[cfg(feature = "std")]
#[test]
fn filtered_static_impacts_preserve_threshold_and_worker_replay() {
    use baryx_core::scheduler::ScopedThreadScheduler;
    let mut expected = None;
    for workers in 1..=16 {
        let modes = [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ];
        let mut world = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: modes[(workers - 1) % modes.len()],
                restitution_threshold: 120.,
                enable_dynamic_ccd: true,
                min_parallel_color_constraints: 64,
                ..Default::default()
            },
        )
        .unwrap();
        let wall = world
            .create_body(BodyDesc3d::static_at(Vec3::ZERO))
            .unwrap();
        let mut slab = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.01, 160., 1.)).unwrap(),
        ));
        slab.restitution = 1.;
        slab.filter = CollisionFilter::new(1, 2);
        world.attach_shape(wall, slab).unwrap();
        let mut ids = Vec::new();
        for i in 0..256 {
            let id = world
                .create_body(BodyDesc3d {
                    is_bullet: true,
                    linear_velocity: Vec3::X * if i % 2 == 0 { 120. } else { 240. },
                    ..BodyDesc3d::dynamic_at(-Vec3::X + Vec3::Y * (i as f32 - 128.))
                })
                .unwrap();
            let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
            shape.restitution = 1.;
            shape.filter = CollisionFilter::new(2, 1);
            world.attach_shape(id, shape).unwrap();
            ids.push(id);
        }
        let mut snapshot = World3dSnapshot::default();
        world.capture_snapshot(&mut snapshot);
        for replay in 0..2 {
            if replay == 1 {
                world.restore_snapshot(&snapshot).unwrap();
            }
            world
                .step_with_scheduler(1. / 60., &ScopedThreadScheduler::new(workers))
                .unwrap();
            assert!(world.broad.ccd.moving.leaves.is_empty());
            assert!(world.solver.path(0).is_empty());
            for (i, &id) in ids.iter().enumerate() {
                let x = world.body_transform(id).unwrap().p.x;
                assert!((-0.07..-0.05).contains(&x), "{i} {x}");
                let vx = world.body_velocity(id).unwrap().0.x;
                let wanted = if i % 2 == 0 { 0. } else { -240. };
                assert!((vx - wanted).abs() < 0.001, "{i} {vx}");
            }
            let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
            assert_eq!(*expected.get_or_insert(digest), digest);
        }
    }
}

#[test]
fn compound_filter_keeps_the_only_matching_dynamic_target() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_dynamic_ccd: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
    shape.filter = CollisionFilter::new(2, 1);
    let mut first = None;
    for i in 0..10_000 {
        let id = world
            .create_body(BodyDesc3d {
                is_bullet: true,
                linear_velocity: Vec3::X * 240.,
                ..BodyDesc3d::dynamic_at(Vec3::Y * i as f32 - Vec3::X * 2.)
            })
            .unwrap();
        world.attach_shape(id, shape.clone()).unwrap();
        first.get_or_insert(id);
    }
    let target = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    let mut allowed = shape.clone();
    allowed.filter = CollisionFilter::new(1, 2);
    world.attach_shape(target, allowed).unwrap();
    // A disjoint head fixture cannot hide the allowed sibling.
    shape.local_transform.p = -Vec3::Y;
    world.attach_shape(target, shape).unwrap();
    world.step(1. / 60.).unwrap();
    assert!(world.body_transform(first.unwrap()).unwrap().p.x < -0.19);
    assert!(world.body_velocity(target).unwrap().0.x > 0.);
}

#[test]
fn cascade_of_parked_bullets_blocks_each_follower() {
    cascade(false);
}

#[test]
fn distant_kinematic_keeps_bullet_rescheduling_with_containment() {
    cascade(true);
}

fn cascade(containment: bool) {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_dynamic_ccd: true,
            enable_kinematic_containment: containment,
            ..Default::default()
        },
    )
    .unwrap();
    if containment {
        let mut d = BodyDesc3d::kinematic_at(Vec3::Y * 100.);
        d.linear_velocity = Vec3::X;
        let id = world.create_body(d).unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap())),
            )
            .unwrap();
    }
    let wall = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(
            wall,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.02)).unwrap())),
        )
        .unwrap();
    let mut ids = Vec::new();
    for offset in [1., 2., 3.] {
        let id = world
            .create_body(BodyDesc3d {
                is_bullet: true,
                linear_velocity: Vec3::X * 240.,
                ..BodyDesc3d::dynamic_at(-Vec3::X * offset)
            })
            .unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap())),
            )
            .unwrap();
        ids.push(id);
    }
    world.step(1. / 60.).unwrap();
    for (i, id) in ids.into_iter().enumerate() {
        let x = world.body_transform(id).unwrap().p.x;
        assert!((x + 0.12 + i as f32 * 0.2).abs() < 0.01, "{i} {x}");
    }
}

#[test]
fn isolated_bullet_does_not_disable_kinematic_containment_projection() {
    let run = |with_isolated_bullet: bool| {
        let mut world = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_dynamic_ccd: true,
                enable_kinematic_containment: true,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        let mut floor_shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(20.0, 0.5, 20.0)).unwrap(),
        ));
        floor_shape.filter = CollisionFilter::new(1, 1);
        world.attach_shape(floor, floor_shape).unwrap();

        let mut ball_a_desc = BodyDesc3d::dynamic_at(Vec3::new(-1.0, 1.0, 0.0));
        ball_a_desc.linear_velocity = Vec3::new(60.0, -120.0, 0.0);
        let ball_a = world.create_body(ball_a_desc).unwrap();
        let mut sphere_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
        sphere_desc.filter = CollisionFilter::new(1, 1);
        world.attach_shape(ball_a, sphere_desc.clone()).unwrap();

        let ball_b = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.15, 0.13, 0.0)))
            .unwrap();
        world.attach_shape(ball_b, sphere_desc).unwrap();

        let mut kin_desc = BodyDesc3d::kinematic_at(Vec3::new(10.0, 10.0, 0.0));
        kin_desc.linear_velocity = Vec3::new(1.0, 0.0, 0.0);
        let kin = world.create_body(kin_desc).unwrap();
        let mut kin_shape =
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        kin_shape.filter = CollisionFilter::new(2, 2);
        world.attach_shape(kin, kin_shape).unwrap();

        if with_isolated_bullet {
            let mut b_desc = BodyDesc3d::dynamic_at(Vec3::new(-10.0, 10.0, 0.0));
            b_desc.is_bullet = true;
            b_desc.linear_velocity = Vec3::new(0.0, 10.0, 0.0);
            let bullet = world.create_body(b_desc).unwrap();
            let mut b_shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
            b_shape.filter = CollisionFilter::new(4, 8);
            world.attach_shape(bullet, b_shape).unwrap();
        }
        world.step(1.0 / 60.0).unwrap();
        (
            world.body_transform(ball_a).unwrap(),
            world.body_transform(ball_b).unwrap(),
        )
    };
    let without = run(false);
    let with = run(true);
    assert_eq!(
        with, without,
        "isolated bullet must not alter carried containment projection of unrelated dynamics"
    );
}

#[test]
fn bullet_grazing_clamped_dynamic_carries_while_slam_stops_at_toi_3d() {
    const DT: f32 = 1. / 60.;
    let cfg = SolverConfig {
        substeps: 1,
        speculative_distance: 0.,
        ..Default::default()
    };

    // 1. Bullet grazing a dynamic box already clamped against the floor (`version != 0`)
    // must carry tangentially instead of pinning at dx = 0.
    let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0., -0.5, 0.)))
        .unwrap();
    let mut floor_shape = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(10., 0.5, 10.)).unwrap(),
    ));
    floor_shape.friction = 0.;
    w.attach_shape(floor, floor_shape).unwrap();

    let mut box_desc = BodyDesc3d::dynamic_at(Vec3::new(0., 0.5, 0.));
    box_desc.linear_velocity = Vec3::new(0., -60., 0.);
    let clamped_box = w.create_body(box_desc).unwrap();
    let mut box_shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    box_shape.friction = 0.;
    w.attach_shape(clamped_box, box_shape).unwrap();

    let mut bullet_desc = BodyDesc3d::dynamic_at(Vec3::new(0., 1.249, 0.));
    bullet_desc.is_bullet = true;
    bullet_desc.linear_velocity = Vec3::new(120., 0., 0.);
    let bullet = w.create_body(bullet_desc).unwrap();
    let mut bullet_shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
    bullet_shape.friction = 0.;
    w.attach_shape(bullet, bullet_shape).unwrap();

    w.step(DT).unwrap();
    let bx = w.body_transform(bullet).unwrap().p.x;
    assert!(
        bx > 1.5,
        "3D bullet grazing clamped dynamic box stalled at x={bx}"
    );

    // 2. High-speed normal slam into an already-clamped dynamic sphere stops at TOI.
    let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let wall = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.1875, 0., 0.)))
        .unwrap();
    w.attach_shape(
        wall,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.0625, 0.5, 0.5)).unwrap(),
        )),
    )
    .unwrap();
    let mut a_desc = BodyDesc3d::dynamic_at(Vec3::new(-1., 0., 0.));
    a_desc.is_bullet = true;
    a_desc.linear_velocity = Vec3::new(2. / DT, 0., 0.);
    let a = w.create_body(a_desc).unwrap();
    let ball = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.125).unwrap()));
    w.attach_shape(a, ball.clone()).unwrap();

    let mut b_desc = BodyDesc3d::dynamic_at(Vec3::new(-0.0625, -1.625, 0.));
    b_desc.is_bullet = true;
    b_desc.linear_velocity = Vec3::new(0., 2. / DT, 0.);
    let b = w.create_body(b_desc).unwrap();
    w.attach_shape(b, ball).unwrap();

    w.step(DT).unwrap();
    let by = w.body_transform(b).unwrap().p.y;
    assert!(
        (by - -0.24206).abs() < 0.005,
        "3D ballistic slam into clamped dynamic target must stop at TOI: y={by}"
    );
}

#[cfg(feature = "std")]
fn three_box_pile(mode: SimdMode) -> World3d {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: mode,
            min_parallel_color_constraints: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = world
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(20., 0.25, 20.)).unwrap(),
            )),
        )
        .unwrap();
    for i in 0..96 {
        let p = Vec3::new(
            (i % 8) as f32 * 1.5,
            0.25 + (i / 32) as f32 * 0.5,
            ((i / 8) % 4) as f32 * 1.5,
        );
        let id = world
            .create_body(BodyDesc3d {
                linear_velocity: Vec3::X * 0.001,
                ..BodyDesc3d::dynamic_at(p)
            })
            .unwrap();
        for offset in [Vec3::ZERO, Vec3::X, Vec3::Z] {
            let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()));
            d.local_transform.p = offset * 0.5;
            world.attach_shape(id, d).unwrap();
        }
    }
    world
}

#[cfg(feature = "std")]
#[test]
fn slow_three_box_pile_skips_static_sweeps_and_replays_across_widths_and_workers() {
    let mut reference = None;
    for workers in [1, 4, 8, 16] {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let mut world = three_box_pile(mode);
            let mut replay = Vec::new();
            for tick in 0..4 {
                if tick == 2 {
                    world.set_gravity(-Vec3::Y * 9.81).unwrap();
                }
                world.step_with_scheduler(1. / 60., &pool).unwrap();
                assert!(!world.s.contacts.pairs.is_empty());
                assert!(world.events().quarantined.is_empty());
                assert!((0..96).all(|i| world.solver.path(i).is_empty()));
                // This buffer is only populated by stage_static_sweeps.
                assert!(world.broad.ccd.static_impacts.is_empty());
                world.validate_invariants().unwrap();
                replay.push(world.state_digest(DigestMode::ExactInternal).unwrap());
            }
            assert_eq!(
                reference.get_or_insert_with(|| replay.clone()),
                &replay,
                "{mode:?} {workers}"
            );
        }
    }
}

#[test]
fn fast_compound_translation_and_spin_stop_at_thin_static_wall() {
    for spin in [false, true] {
        let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let wall = world
            .create_body(BodyDesc3d::static_at(Vec3::Y * 0.6))
            .unwrap();
        world
            .attach_shape(
                wall,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(2., 0.005, 1.)).unwrap(),
                )),
            )
            .unwrap();
        let body = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
            .unwrap();
        for p in [Vec3::X, -Vec3::X, Vec3::ZERO] {
            let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
            d.local_transform.p = p;
            world.attach_shape(body, d).unwrap();
        }
        if spin {
            world
                .set_body_angular_velocity(body, Vec3::Z * 80.)
                .unwrap();
        } else {
            world
                .set_body_linear_velocity(body, Vec3::Y * 120.)
                .unwrap();
        }
        world.step(1. / 60.).unwrap();
        assert_eq!(!world.solver.path(0).is_empty(), spin);
        assert!(world.broad.ccd.solid_time[0] < 1.);
        let pose = world.body_transform(body).unwrap();
        let tip = pose.p + pose.q.rotate(Vec3::X);
        assert!((0.53..0.55).contains(&tip.y), "{spin} {tip:?}");
    }
}

#[cfg(feature = "std")]
#[test]
fn dynamic_wall_soak_worker_parity() {
    let mut reference = None;
    for workers in [1, 8] {
        let pool = ResidentThreadPool::new(workers);
        let mut world = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bodies = Vec::new();
        for i in 0..566 {
            let (p, h) = match i {
                0 => (Vec3::new(0., -0.5, 0.), Vec3::new(256., 0.5, 256.)),
                1 => (Vec3::new(0., 10., 3.), Vec3::new(30., 10., 1.)),
                2..=501 => {
                    let k = i - 2;
                    (
                        Vec3::new(
                            ((k % 25) as f32 - 12.) * 0.8 + 0.4 * ((k / 25) % 2) as f32,
                            0.2 + 0.4 * (k / 25) as f32,
                            0.,
                        ),
                        Vec3::new(0.399, 0.2, 0.22),
                    )
                }
                _ => {
                    let k = i - 502;
                    (
                        Vec3::new(
                            ((k % 8) as f32 - 3.5) * 2.4,
                            0.6 + 0.9 * (k / 8) as f32,
                            -3.,
                        ),
                        Vec3::splat(0.14),
                    )
                }
            };
            let mut b = if i < 2 {
                BodyDesc3d::static_at(p)
            } else {
                BodyDesc3d::dynamic_at(p)
            };
            b.enable_sleep = false;
            b.is_bullet = i >= 502;
            if b.is_bullet {
                b.linear_velocity = Vec3::Z * 120.;
            }
            let id = world.create_body(b).unwrap();
            let sphere = i >= 502 && i % 2 == 1;
            let mut d = ShapeDesc3d::new(if sphere {
                Shape3d::Sphere(Sphere3d::try_new(h.x).unwrap())
            } else {
                Shape3d::Box(Box3d::try_new(h).unwrap())
            });
            d.filter = CollisionFilter::new(if i < 2 { 1 } else { 2 }, 3);
            d.friction = 0.6;
            if i >= 2 {
                let [x, y, z] = [h.x, h.y, h.z].map(f64::from);
                let volume = if sphere {
                    ::core::f64::consts::PI * x * x * (4. * x / 3.)
                } else {
                    8. * x * y * z
                };
                d.density = (1. / volume) as f32;
                bodies.push((id, p));
            }
            world.attach_shape(id, d).unwrap();
        }
        let mut peak = 0;
        let mut replay = Vec::new();
        for tick in 1..=120 {
            world.step_with_scheduler(1. / 60., &pool).unwrap();
            assert!(world.events().quarantined.is_empty());
            let mut moved = 0;
            for (i, &(id, start)) in bodies.iter().enumerate() {
                let p = world.body_transform(id).unwrap().p;
                assert!(
                    p.y >= 0. && p.z <= 4.,
                    "tick {tick}, body {} at {p:?}",
                    i + 3
                );
                let delta = p - start;
                if i < 500 && delta.x * delta.x + delta.z * delta.z > 0.01 {
                    moved += 1;
                }
            }
            peak = peak.max(moved);
            replay.push(world.state_digest(DigestMode::ExactInternal).unwrap());
        }
        assert!(peak >= 20, "{peak}");
        assert_eq!(reference.get_or_insert_with(|| replay.clone()), &replay);
    }
}

#[test]
fn fast_ordinary_brick_strikes_slow_bullet() {
    for speed in [0., 2.] {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let bullet = w
            .create_body(BodyDesc3d {
                is_bullet: true,
                linear_velocity: Vec3::X * speed,
                ..BodyDesc3d::dynamic_at(Vec3::ZERO)
            })
            .unwrap();
        w.attach_shape(
            bullet,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.14).unwrap())),
        )
        .unwrap();
        let brick = w
            .create_body(BodyDesc3d {
                linear_velocity: Vec3::X * 120.,
                ..BodyDesc3d::dynamic_at(-Vec3::X)
            })
            .unwrap();
        w.attach_shape(
            brick,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.22, 0.2, 0.399)).unwrap(),
            )),
        )
        .unwrap();
        w.step(1. / 60.).unwrap();
        assert!(
            w.body_transform(bullet).unwrap().p.x - w.body_transform(brick).unwrap().p.x > 0.35
        );
        assert!(w.body_velocity(bullet).unwrap().0.x > speed);
        assert!(w.events().quarantined.is_empty());
    }
}

#[cfg(feature = "std")]
#[test]
fn dynamic_wall_tail_bullets_replay_across_widths_and_workers_without_allocations() {
    extern crate std;
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let mut expected = None;
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let config = SolverConfig {
                simd_mode: mode,
                enable_dynamic_ccd: true,
                enable_sleeping: false,
                ..Default::default()
            };
            let mut w = World3d::try_with_config(Vec3::ZERO, config).unwrap();
            for i in 0..564 {
                let bullet = i >= 500;
                let (x, y) = if bullet {
                    (3 * ((i - 500) % 8), 2 * ((i - 500) / 8))
                } else {
                    (i % 25, i / 25)
                };
                let z = if bullet { -1.5 } else { 0. };
                let p = Vec3::new(x as f32 * 0.82, y as f32 * 0.45, z);
                let mut body = BodyDesc3d::dynamic_at(p);
                body.is_bullet = bullet;
                body.angular_velocity = Vec3::Y * 2.;
                let shape = if bullet {
                    body.linear_velocity = Vec3::Z * 120.;
                    if i % 2 == 0 {
                        Shape3d::Sphere(Sphere3d::try_new(0.14).unwrap())
                    } else {
                        Shape3d::Box(Box3d::try_new(Vec3::splat(0.14)).unwrap())
                    }
                } else {
                    Shape3d::Box(Box3d::try_new(Vec3::new(0.399, 0.2, 0.22)).unwrap())
                };
                let id = w.create_body(body).unwrap();
                w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
                assert_eq!(w.s.slot(id).unwrap().local_index, i);
            }
            let mut snap = World3dSnapshot::default();
            w.capture_snapshot(&mut snap);
            for step in 0..3 {
                let before = COUNTER.counts();
                w.restore_snapshot(&snap).unwrap();
                w.step_with_scheduler(1. / 60., &pool).unwrap();
                if isolated && step == 2 {
                    assert_eq!(before, COUNTER.counts());
                }
                assert!(w.events().quarantined.is_empty());
                assert!(
                    w.broad.ccd.solid_time[500..564]
                        .iter()
                        .all(|&t| t > 0. && t < 1.)
                );
                let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
                assert_eq!(*expected.get_or_insert(digest), digest);
            }
        }
    }
}
