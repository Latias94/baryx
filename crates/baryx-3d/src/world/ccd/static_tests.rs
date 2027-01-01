use super::*;

fn flat_grid() -> geom::TriMesh3d {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for z in 0..5 {
        for x in 0..5 {
            vertices.push(Vec3::new(x as f32, 0., z as f32));
            if x < 4 && z < 4 {
                let i = 5 * z + x;
                indices.extend([[i, i + 5, i + 1], [i + 1, i + 5, i + 6]]);
            }
        }
    }
    geom::TriMesh3d::try_new(vertices, indices).unwrap()
}

#[test]
fn smooth_core_budget_requires_continuous_finite_support() {
    let mesh = flat_grid();
    let half = Vec3::splat(0.125);
    let shape = Shape3d::Box(Box3d::try_new(half).unwrap());
    let check = |surface: &geom::TriMesh3d, x, delta: Vec3| {
        let start = Transform3 {
            p: Vec3::new(x, 0.109375, 2.25),
            q: Quat::IDENTITY,
        };
        let path = [
            (delta, Quat::IDENTITY),
            (Vec3::X * delta.x - Vec3::Y * 0.03125, Quat::IDENTITY),
        ];
        let swept = sweep_path::<true>(&shape, start, Vec3::ZERO, path.into_iter(), |_| {
            half.length()
        });
        smooth_support_within_budget(
            surface,
            swept.bounds,
            start,
            Vec3::ZERO,
            half,
            &path,
            0.005,
            SimdMode::Scalar4,
        )
    };
    assert!(check(&mesh, 2.25, Vec3::ZERO));
    assert!(!check(&mesh, 2.25, Vec3::Y * 0.03125));
    // A ghost makes the boundary smooth but cannot supply a finite start
    // witness. The box stays below the plane throughout this lateral entry.
    let tiled = mesh
        .with_active_halo(alloc::vec![[
            Vec3::new(0., 0., 3.),
            Vec3::new(0., 0., 2.),
            Vec3::new(-1., 0., 2.),
        ]])
        .unwrap();
    assert_eq!(tiled.edge_angles()[16], [-1; 3]);
    assert!(!check(&tiled, -0.25, Vec3::X * 0.5));
}

#[test]
fn landing_from_outside_finite_grid_matches_ordered_cast() {
    struct Noop;
    impl PhysicsHooks3d for Noop {}
    let mesh = Shape3d::TriMesh(flat_grid().into());
    let run = |ordered| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 320.,
            SolverConfig {
                substeps: 4,
                linear_slop: 0.005,
                ..Default::default()
            },
        )
        .unwrap();
        let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut floor = ShapeDesc3d::new(mesh.clone());
        floor.enable_contact_hooks = true;
        w.attach_shape(ground, floor).unwrap();
        let body = w
            .create_body(BodyDesc3d {
                linear_velocity: Vec3::new(64., 12., 0.),
                ..BodyDesc3d::dynamic_at(Vec3::new(-1.25, 0.109375, 2.25))
            })
            .unwrap();
        w.attach_shape(
            body,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.125)).unwrap())),
        )
        .unwrap();
        // Ordered hook traversal always casts the finite triangles.
        if ordered {
            w.step_with_hooks(1. / 16., &InlineScheduler, &Noop)
                .unwrap();
        } else {
            w.step(1. / 16.).unwrap();
        }
        (
            w.broad.ccd.solid_time[0],
            w.body_transform(body).unwrap().p,
            w.body_velocity(body).unwrap(),
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };
    let reference = run(true);
    assert!((reference.0 - 0.90625).abs() < 1e-5, "{reference:?}");
    let impact_x = -1.25 + 4. * reference.0;
    assert!((impact_x - 2.375).abs() < 1e-5, "{reference:?}");
    assert!((reference.1.y - 0.125).abs() < 1e-5, "{reference:?}");
    assert_eq!(run(false), reference);
}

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

fn brick_scene(mode: SimdMode, bullet: bool) -> (World3d, BodyId) {
    let f = f32::from_bits;
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    for (p, h) in [
        (Vec3::new(0., -0.5, 0.), Vec3::new(256., 0.5, 256.)),
        (Vec3::new(0., 10., 3.), Vec3::new(30., 10., 1.)),
    ] {
        let id = w.create_body(BodyDesc3d::static_at(p)).unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(h).unwrap())),
        )
        .unwrap();
    }
    let id = w
        .create_body(BodyDesc3d {
            rotation: Quat::from_xyzw(f(0x3cf40c48), f(0x3c60cf58), f(0x3befe468), f(0x3f7fdafc)),
            linear_velocity: Vec3::new(f(0x3d415f86), f(0xbb1f6129), f(0x3e09ac3b)) * 60.,
            angular_velocity: Vec3::new(f(0xbdb469c4), f(0xbeb01c4f), f(0xbd88cb90)) * 60.,
            ..BodyDesc3d::dynamic_at(
                Vec3::new(0., 10., 3.) - Vec3::new(f(0x404c9ec7), f(0x411c7fa0), f(0x3f9f01ea)),
            )
        })
        .unwrap();
    w.attach_shape(
        id,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.399, 0.2, 0.22)).unwrap(),
        )),
    )
    .unwrap();
    if bullet {
        let b = w
            .create_body(BodyDesc3d {
                is_bullet: true,
                ..BodyDesc3d::dynamic_at(Vec3::splat(50.))
            })
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.14).unwrap())),
        )
        .unwrap();
    }
    (w, id)
}

#[test]
fn rotating_brick_cannot_enter_rear_wall_after_floor_contact() {
    for bullet in [false, true] {
        let (mut world, id) = brick_scene(SimdMode::Scalar4, bullet);
        for _ in 0..8 {
            world.step(1. / 60.).unwrap();
            let pose = world.body_transform(id).unwrap();
            let bounds = Shape3d::Box(Box3d::try_new(Vec3::new(0.399, 0.2, 0.22)).unwrap())
                .compute_aabb(pose.into());
            assert!(
                bounds.max.z <= 2.005 && bounds.min.y >= -0.005,
                "bullet={bullet} {bounds:?}"
            );
            assert!(world.events().quarantined.is_empty());
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn rotating_brick_replays_across_widths_and_workers_without_allocations() {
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
            let (mut world, _) = brick_scene(mode, false);
            let mut snap = World3dSnapshot::default();
            world.capture_snapshot(&mut snap);
            for step in 0..4 {
                let before = COUNTER.counts();
                world.restore_snapshot(&snap).unwrap();
                world.step_with_scheduler(1. / 60., &pool).unwrap();
                if isolated && step >= 2 {
                    assert_eq!(before, COUNTER.counts());
                }
                let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
                assert_eq!(*expected.get_or_insert(digest), digest);
            }
        }
    }
}

#[test]
fn rotation_radius_tracks_only_the_perpendicular_core() {
    let (w, id) = brick_scene(SimdMode::Scalar4, false);
    let mut sim = *w.s.sim(w.s.slot(id).unwrap());
    sim.rotation = Quat::IDENTITY;
    sim.center = Vec3::X * 0.25;
    let mut d = ShapeDesc3d::new(Shape3d::Sphere(
        Sphere3d::try_new_at(Vec3::X * 0.125, 0.4).unwrap(),
    ));
    d.local_transform.p = Vec3::X * 0.125;
    assert_eq!(rotation_radius(&sim, &d, Vec3::Z), 0.);
    d.local_transform.p = sim.center;
    assert_eq!(rotation_radius(&sim, &d, Vec3::Z), 0.125);
    assert_eq!(rotation_radius(&sim, &d, Vec3::X), 0.);
    d.shape = Shape3d::Capsule(Capsule3d::try_vertical(0.35, 0.15).unwrap());
    assert_eq!(rotation_radius(&sim, &d, Vec3::Y), 0.);
    assert_eq!(rotation_radius(&sim, &d, Vec3::Z), 0.35);
    let arc = |axis| [(Vec3::ZERO, Quat::from_axis_angle(axis, 0.7))];
    assert_eq!(sampled_travel(&sim, &d, &arc(Vec3::Y)), 0.);
    assert!(sampled_travel(&sim, &d, &arc(Vec3::Z)) > 0.24);
    let points = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z].map(|v| v * 0.32);
    d.shape = Shape3d::ConvexHull(ConvexHull3d::try_from_points(&points, 0.).unwrap().into());
    assert!((rotation_radius(&sim, &d, Vec3::Y) - 0.32).abs() < 1e-6);
    d.shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap());
    let threshold = sweep_threshold(&d.shape);
    let spin = |axis| sampled_travel(&sim, &d, &[(Vec3::ZERO, Quat::from_axis_angle(axis, 0.2))]);
    assert!(spin(Vec3::Y) < threshold && spin(Vec3::Z) > threshold);
}

#[test]
fn switching_support_requires_a_finite_face() {
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.1, 0.1)).unwrap());
    let query = Support {
        shape: &shape,
        arm: Vec3::ZERO,
        base: Quat::from_axis_angle(Vec3::Z, -0.6),
    };
    let gap = -0.001;
    let start = Transform3 {
        p: Vec3::Y * (query.height(Quat::IDENTITY, -Vec3::Y) + gap),
        q: query.base,
    };
    let check = |width| {
        let hit = geom::sweep::cast_shape_about_pivot_3d(
            query.shape,
            start,
            -Vec3::Y * 0.53,
            Vec3::Z * 0.7,
            query.arm,
            &Shape3d::Box(Box3d::try_new(Vec3::new(width, 0.1, 2.)).unwrap()),
            Transform3 {
                p: Vec3::new(0.9, -0.1, 0.),
                q: Quat::IDENTITY,
            },
            1.,
            SimdMode::Scalar4,
        )
        .unwrap();
        assert_ne!(hit.status, ShapeCastStatus::IterationCap);
        (hit.status == ShapeCastStatus::Hit).then_some(hit)
    };
    let edge = check(1.5).unwrap();
    assert!(
        (0.95..0.96).contains(&edge.fraction) && (edge.witness_query.x + 0.6).abs() < 0.001,
        "{edge:?}"
    );
    let hit = check(3.).unwrap();
    assert!(
        (0.86..0.95).contains(&hit.fraction) && hit.witness_query.x < -0.9,
        "{hit:?}"
    );
    assert!(check(0.3).is_none());
}

#[test]
fn axial_spin_skips_sweeps_but_a_clear_endpoint_does_not_hide_a_mid_arc_impact() {
    for (shape, angle) in [
        (
            Shape3d::Capsule(Capsule3d::try_vertical(0.35, 0.15).unwrap()),
            0.9,
        ),
        (
            Shape3d::Box(Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap()),
            0.2,
        ),
    ] {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
        let slot = w.s.slot(id).unwrap();
        let sim = w.s.sim(slot);
        let needs = |axis| {
            World3dCore::body_needs_sweep(
                sim,
                &BodyState3d {
                    delta_rot: Quat::from_axis_angle(axis, angle),
                    ang_vel: axis * (angle * 60.),
                    ..Default::default()
                },
                slot,
                &w.s.shapes,
                &w.solver,
                1. / 60.,
            )
        };
        assert!(!needs(Vec3::Y));
        assert!(needs(Vec3::Z));
    }
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let wall = w
        .create_body(BodyDesc3d::static_at(Vec3::X * 0.66))
        .unwrap();
    w.attach_shape(
        wall,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.005, 1., 1.)).unwrap(),
        )),
    )
    .unwrap();
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap());
    let rotation = Quat::from_axis_angle(Vec3::Z, 0.8);
    let delta_rot = Quat::from_axis_angle(Vec3::Z, 1.5);
    for q in [rotation, delta_rot * rotation] {
        assert!(shape.compute_aabb(Transform3 { p: Vec3::ZERO, q }).max.x < 0.655);
    }
    let id = w
        .create_body(BodyDesc3d {
            rotation,
            ..BodyDesc3d::dynamic_at(Vec3::ZERO)
        })
        .unwrap();
    w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
    w.publish_with(&InlineScheduler).unwrap();
    let sim = *w.s.sim(w.s.slot(id).unwrap());
    let v = BodyState3d {
        delta_rot,
        ..Default::default()
    };
    let hit = w
        .search_ordered(&sim, &v, &AllowAllContactFilter, None, None)
        .unwrap()
        .unwrap();
    assert!(
        !hit.capped && (0.1..0.3).contains(&hit.time),
        "{}",
        hit.time
    );
}

#[test]
fn prior_touching_matches_vertex_crease_cast_even_on_overflow() {
    for count in [8, 16, 24] {
        let mut vertices = alloc::vec![Vec3::ZERO];
        let mut indices = Vec::new();
        for i in 0..count {
            let q =
                Quat::from_axis_angle(Vec3::Y, ::core::f32::consts::TAU * i as f32 / count as f32);
            vertices.push(q.rotate(Vec3::X) + Vec3::Y * (i % 2) as f32 * 0.03);
            indices.push([0, i + 1, 1 + (i + 1) % count]);
        }
        let mesh = Shape3d::TriMesh(geom::TriMesh3d::try_new(vertices, indices).unwrap().into());
        let shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.2)).unwrap());
        for y in [0.18, 0.5] {
            let query = |emit: &mut dyn FnMut(ShapeCastHit3d)| {
                geom::sweep::visit_cast_hits_3d(
                    &shape,
                    Transform3 {
                        p: Vec3::Y * y,
                        ..Transform3::IDENTITY
                    },
                    Vec3::ZERO,
                    Vec3::ZERO,
                    &mesh,
                    Transform3::IDENTITY,
                    0.,
                    1,
                    SimdMode::Scalar4,
                    emit,
                );
            };
            let mut ids = Vec::new();
            query(&mut |hit| {
                if hit.separation <= 0. && hit.status != ShapeCastStatus::IterationCap {
                    ids.push(hit.subshape);
                }
            });
            assert_eq!(ids.len(), if y < 0.2 { count as usize } else { 0 });
            let mut cache = search::PriorTouching::Uncomputed;
            let mut calls = 0;
            for id in ids.iter().rev().copied().chain(0..=count) {
                let actual = cache.contains(id, |emit| {
                    calls += 1;
                    query(&mut |hit| {
                        emit(hit);
                        emit(hit);
                    });
                });
                assert_eq!(actual, ids.contains(&id));
            }
            assert_eq!(calls, if ids.len() > 16 { 17 } else { 1 });
        }
    }
}

#[test]
fn smooth_path_only_discards_unreachable_edges_and_folds() {
    // At (1,1) the opposite half of the first cell has an exposed edge.
    // Its AABB overlaps the box but its diagonal strictly separates them.
    let check = |x: f32, z: f32, fold: f32, seam: bool| {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for j in 0..5 {
            for i in 0..5 {
                vertices.push(Vec3::new(
                    i as f32,
                    if i == 4 { fold } else { 0. },
                    j as f32,
                ));
                if i < 4 && j < 4 {
                    let a = j * 5 + i;
                    if (i + j) % 2 == 0 {
                        indices.extend([[a, a + 5, a + 1], [a + 1, a + 5, a + 6]]);
                    } else {
                        indices.extend([[a, a + 5, a + 6], [a, a + 6, a + 1]]);
                    }
                }
            }
        }
        let mut materials = alloc::vec![0; indices.len()];
        materials[1] = u16::from(seam);
        let mesh = geom::TriMesh3d::try_new(vertices, indices)
            .unwrap()
            .with_triangle_materials(materials)
            .unwrap();
        let half = Vec3::splat(0.15);
        let shape = Shape3d::Box(Box3d::try_new(half).unwrap());
        let start = Transform3 {
            p: Vec3::new(x, 0.15, z),
            q: Quat::IDENTITY,
        };
        let path = [
            (Vec3::X * 0.02, Quat::from_axis_angle(Vec3::Z, 0.01)),
            (Vec3::ZERO, Quat::IDENTITY),
        ];
        let swept = sweep_path::<true>(&shape, start, Vec3::ZERO, path.into_iter(), |_| {
            half.length()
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
    assert!(check(1., 1., 0., false));
    assert!(!check(0.1, 1., 0., false));
    assert!(!check(3., 1., 0.5, false));
    assert!(!check(1., 1., 0., true));
}

#[test]
fn sleeping_aggregate_matches_single_target_toi_and_shape_key() {
    let run = |aggregate| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_dynamic_ccd: true,
                ..Default::default()
            },
        )
        .unwrap();
        let target = w
            .create_body(BodyDesc3d {
                start_asleep: true,
                ..BodyDesc3d::dynamic_at(Vec3::ZERO)
            })
            .unwrap();
        let ball = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap()));
        let near = w.attach_shape(target, ball.clone()).unwrap();
        let source = w
            .create_body(BodyDesc3d::dynamic_at(-Vec3::X * 2.))
            .unwrap();
        let bullet = w.attach_shape(source, ball.clone()).unwrap();
        w.set_body_bullet(source, true).unwrap();
        if aggregate {
            let mut far = ball;
            far.local_transform.p = Vec3::Y * 3.;
            w.attach_shape(target, far).unwrap();
        }
        w.publish().unwrap();
        assert_eq!(w.layers.sleeping.active_count(), 1);
        w.solver.tracks.bullets = true;
        let sim = *w.s.sim(w.s.slot(source).unwrap());
        let state = BodyState3d {
            delta_pos: Vec3::X * 4.,
            ..Default::default()
        };
        let hit = w
            .search_ordered(&sim, &state, &AllowAllContactFilter, None, None)
            .unwrap()
            .unwrap();
        assert!([hit.key.0, hit.key.1].contains(&near) && [hit.key.0, hit.key.1].contains(&bullet));
        assert!((0.35..0.45).contains(&hit.time));
        (hit.time.to_bits(), hit.key)
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn grazing_pivot_on_static_box_floor_does_not_pin_rotation_or_pump_energy() {
    let mesh_floor = Shape3d::TriMesh(
        geom::TriMesh3d::try_new(
            alloc::vec![
                Vec3::new(-15., 0., -15.),
                Vec3::new(-15., 0., 15.),
                Vec3::new(15., 0., 15.),
                Vec3::new(15., 0., -15.),
            ],
            alloc::vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap()
        .into(),
    );
    for (floor_pos, floor_shape) in [
        (
            Vec3::new(0., -0.5, 0.),
            Shape3d::Box(Box3d::try_new(Vec3::new(15., 0.5, 15.)).unwrap()),
        ),
        (Vec3::ZERO, mesh_floor),
    ] {
        let mut w = World3d::new();
        let floor = w.create_body(BodyDesc3d::static_at(floor_pos)).unwrap();
        w.attach_shape(floor, ShapeDesc3d::new(floor_shape))
            .unwrap();
        let box_id = w
            .create_body(BodyDesc3d {
                rotation: Quat::from_xyzw(0.011974623, -0.032858763, 0.00041305707, 0.9993883)
                    .normalize(),
                linear_velocity: Vec3::new(0.16357881, -1.367321, -1.3707825),
                angular_velocity: Vec3::new(-3.0502748, -0.13756847, -0.22214681),
                ..BodyDesc3d::dynamic_at(Vec3::new(-0.16909806, 0.4606723, -0.11762372))
            })
            .unwrap();
        w.attach_shape(
            box_id,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45)).unwrap())),
        )
        .unwrap();
        let mut max_speed = 0.0f32;
        for _ in 0..360 {
            w.step(1. / 60.).unwrap();
            let (v, _) = w.body_velocity(box_id).unwrap();
            max_speed = max_f32(max_speed, v.length());
        }
        let pose = w.body_transform(box_id).unwrap();
        assert_eq!(
            w.is_body_awake(box_id),
            Some(false),
            "pose={pose:?} max_speed={max_speed}"
        );
        assert!(
            pose.p.y > 0.4 && pose.p.z.abs() < 5.0,
            "box drifted/fell: {pose:?}"
        );
        assert!(max_speed < 3.0, "energy pumped: max_speed={max_speed}");
    }
}
