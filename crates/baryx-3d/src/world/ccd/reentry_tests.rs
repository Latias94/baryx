use super::*;

const DT: f32 = 1. / 60.;
fn scene(substeps: u32) -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps,
            ..Default::default()
        },
    )
    .unwrap()
}
fn ball(r: f32) -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(r).unwrap())
}
fn cube(h: Vec3) -> Shape3d {
    Shape3d::Box(Box3d::try_new(h).unwrap())
}
fn add(w: &mut World3d, body: BodyDesc3d, shape: Shape3d) -> BodyId {
    let id = w.create_body(body).unwrap();
    w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
    id
}
fn bullet(p: Vec3, translation: Vec3, spin: Vec3) -> BodyDesc3d {
    BodyDesc3d {
        is_bullet: true,
        linear_velocity: translation * 60.,
        angular_velocity: spin * 60.,
        ..BodyDesc3d::dynamic_at(p)
    }
}

#[test]
fn grazing_bullet_hits_thick_targets_with_or_without_unrelated_sensors_and_hooks() {
    struct NoOp;
    impl PhysicsHooks3d for NoOp {}
    for kind in 0..3 {
        let mut expected = None;
        for option in 0..4 {
            let mut w = scene(1);
            let mover = add(
                &mut w,
                bullet(Vec3::new(-2., 19.96, 0.), Vec3::X * 4., Vec3::ZERO),
                ball(10.),
            );
            let mut target = if kind == 0 {
                BodyDesc3d::static_at(Vec3::ZERO)
            } else {
                BodyDesc3d::dynamic_at(Vec3::ZERO)
            };
            target.is_bullet = kind == 2;
            add(&mut w, target, ball(10.));
            if option & 1 != 0 {
                let sensor = w
                    .create_body(BodyDesc3d::static_at(Vec3::splat(100.)))
                    .unwrap();
                let mut d = ShapeDesc3d::new(ball(1.));
                d.is_sensor = true;
                w.attach_shape(sensor, d).unwrap();
            }
            if option & 2 != 0 {
                w.step_with_hooks(DT, &InlineScheduler, &NoOp).unwrap();
            } else {
                w.step(DT).unwrap();
            }
            let t = w.broad.ccd.solid_time[0];
            let v = w.body_velocity(mover).unwrap();
            assert!(
                (0.18..0.19).contains(&t) && v.0.y > 0.,
                "{kind} {option}: {t} {v:?}"
            );
            let actual = (t, w.body_transform(mover).unwrap().p, v);
            assert_eq!(*expected.get_or_insert(actual), actual);
        }
    }
}

#[test]
fn gyroscopic_precession_sweeps_the_eccentric_sphere() {
    let mut w = scene(2);
    let id = add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::ZERO),
        Shape3d::Sphere(Sphere3d::try_new_at(Vec3::Y * 4., 0.015).unwrap()),
    );
    w.set_body_mass_properties(
        id,
        1.,
        Vec3::ZERO,
        SymMat3 {
            xy: 0.5,
            ..SymMat3::from_diagonal(Vec3::ONE)
        },
    )
    .unwrap();
    w.set_body_velocity(id, Vec3::ZERO, Vec3::Y * 90.).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(-0.899649, 3.87061, 0.457172)),
        ball(0.015),
    );
    w.step(DT).unwrap();
    assert_eq!(w.solver.path(0).len(), 2);
    assert!(w.broad.ccd.solid_time[0] < 1.);
    assert!(w.events().quarantined.is_empty());
}

#[test]
fn principal_axis_capsule_spin_keeps_single_chord_path() {
    let mut w = scene(4);
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::Y * -2.),
        cube(Vec3::new(10., 0.5, 10.)),
    );
    let mut bd = BodyDesc3d::dynamic_at(Vec3::Y * 2.);
    bd.rotation = Quat::from_axis_angle(Vec3::X, ::core::f32::consts::FRAC_PI_2);
    bd.linear_velocity = Vec3::X;
    bd.angular_velocity = -Vec3::Z * 5.;
    add(
        &mut w,
        bd,
        Shape3d::Capsule(Capsule3d::try_vertical(0.2, 0.35).unwrap()),
    );
    w.step(DT).unwrap();
    assert!(w.solver.path(0).is_empty());
    assert!(w.events().quarantined.is_empty());
}

#[test]
fn large_local_com_does_not_absorb_the_rotating_core() {
    let mut w = scene(1);
    let id = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), ball(1.));
    let mut sim = *w.s.sim(w.s.slot(id).unwrap());
    sim.center = Vec3::X * 4194304.;
    for shape in [
        Shape3d::Sphere(Sphere3d::try_new_at(Vec3::X * 0.2, 0.015).unwrap()),
        Shape3d::Capsule(
            Capsule3d::try_from_segment(Vec3::X * 0.2, Vec3::X * 0.2 + Vec3::Y, 0.015).unwrap(),
        ),
    ] {
        let mut d = ShapeDesc3d::new(shape);
        d.local_transform.p = sim.center;
        assert!(rotation_radius(&sim, &d, Vec3::Y) >= 0.2);
    }
    let mut d = ShapeDesc3d::new(Shape3d::Sphere(
        Sphere3d::try_new_at(-sim.center, 0.015).unwrap(),
    ));
    d.local_transform.p = sim.center;
    sim.center = -Vec3::X * 0.2;
    assert!(rotation_radius(&sim, &d, Vec3::Y) >= 0.2);
    let arc = [(Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.2))];
    assert!(sampled_travel(&sim, &d, &arc) > 0.039);
}

#[test]
fn dynamic_rod_records_a_full_revolution_in_one_substep() {
    for bullet in [false, true] {
        for logged in [false, true] {
            let mut w = scene(1);
            w.set_config(SolverConfig {
                enable_determinism_log: logged,
                ..*w.config()
            })
            .unwrap();
            let id = add(
                &mut w,
                BodyDesc3d {
                    is_bullet: bullet,
                    angular_velocity: Vec3::Z * (::core::f32::consts::TAU * 60.),
                    max_angular_velocity: 500.,
                    ..BodyDesc3d::dynamic_at(Vec3::ZERO)
                },
                cube(Vec3::new(2., 0.04, 0.04)),
            );
            add(&mut w, BodyDesc3d::static_at(Vec3::Y * 1.5), ball(0.15));
            w.step(DT).unwrap();
            assert!(w.solver.path(0).len() >= 4);
            let t = w.broad.ccd.solid_time[0];
            assert!((0.21..0.25).contains(&t), "{bullet} {logged}: {t}");
            assert!(w.body_transform(id).unwrap().q.rotate(Vec3::X).y > 0.98);
        }
    }
}

#[test]
fn axial_capsule_bullet_slides_away_from_sphere() {
    let mut w = scene(1);
    let delta = Vec3::new(1e-6, 0., 0.4);
    let id = add(
        &mut w,
        bullet(Vec3::X, delta, Vec3::Y * 0.1),
        Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.5).unwrap()),
    );
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), ball(0.5));
    w.step(DT).unwrap();
    assert!((w.body_transform(id).unwrap().p.z - 0.4).abs() < 1e-6);
}

fn mesh(vertices: Vec<Vec3>, indices: Vec<[u32; 3]>) -> Shape3d {
    Shape3d::TriMesh(geom::TriMesh3d::try_new(vertices, indices).unwrap().into())
}
#[test]
fn bullet_sliding_along_two_triangle_crease_keeps_both_contacts() {
    for reverse in [false, true] {
        let mut w = scene(2);
        let id = add(
            &mut w,
            bullet(Vec3::new(0.49, 0.49, 0.), Vec3::Z * 0.4, Vec3::Z * 0.2),
            ball(0.5),
        );
        let mut faces = alloc::vec![[0, 1, 2], [3, 4, 5]];
        if reverse {
            faces.reverse();
        }
        add(
            &mut w,
            BodyDesc3d::static_at(Vec3::ZERO),
            mesh(
                alloc::vec![
                    Vec3::new(0., -3., -3.),
                    Vec3::new(0., 3., -3.),
                    Vec3::new(0., 0., 3.),
                    Vec3::new(-3., 0., -3.),
                    Vec3::new(0., 0., 3.),
                    Vec3::new(3., 0., -3.)
                ],
                faces,
            ),
        );
        w.step(DT).unwrap();
        assert_eq!(w.solver.path(0).len(), 2);
        assert!(
            w.body_transform(id).unwrap().p.z > 0.35,
            "{:?}",
            w.body_transform(id)
        );
    }
}

fn rotating_box() -> BodyDesc3d {
    BodyDesc3d {
        rotation: Quat::from_axis_angle(Vec3::Z, -0.6),
        linear_velocity: -Vec3::Y * (0.53 * 60.),
        angular_velocity: Vec3::Z * (0.7 * 60.),
        ..BodyDesc3d::dynamic_at(Vec3::Y * 0.646176)
    }
}
#[test]
fn rotating_dynamic_target_reenters_a_stationary_bullet_plate() {
    let mut w = scene(1);
    add(
        &mut w,
        bullet(Vec3::new(0.9, -0.1, 0.), Vec3::ZERO, Vec3::ZERO),
        cube(Vec3::new(3., 0.1, 2.)),
    );
    add(&mut w, rotating_box(), cube(Vec3::new(1., 0.1, 0.1)));
    w.step(DT).unwrap();
    let t = w.broad.ccd.solid_time[0];
    assert!((0.91..0.95).contains(&t), "{t}");
}

#[test]
fn finite_ledge_catches_the_lower_edge_after_the_corner_misses() {
    for dz in [0., 2.16] {
        let mut w = scene(1);
        let mut body = rotating_box();
        body.linear_velocity.z = dz * 60.;
        add(&mut w, body, cube(Vec3::new(1., 0.1, 0.1)));
        add(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(0.9, -0.1, 0.)),
            cube(Vec3::new(1.5, 0.1, 2.)),
        );
        w.step(DT).unwrap();
        let t = w.broad.ccd.solid_time[0];
        assert!((0.95..0.96).contains(&t), "{dz}: {t}");
    }
}

#[test]
fn lifting_box_clears_a_finite_triangle() {
    let mut w = scene(1);
    let id = add(&mut w, rotating_box(), cube(Vec3::new(1., 0.1, 0.1)));
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        mesh(
            alloc::vec![
                Vec3::new(0.6, 0., -2.),
                Vec3::new(0.6, 0., 2.),
                Vec3::new(1.2, 0., 0.)
            ],
            alloc::vec![[0, 1, 2]],
        ),
    );
    w.step(DT).unwrap();
    assert!(w.body_transform(id).unwrap().p.y < 0.13);
    assert_eq!(w.broad.ccd.solid_time[0], 1.);
}

#[cfg(feature = "std")]
#[test]
fn negative_multi_turn_replays_across_widths_and_workers_without_allocations() {
    extern crate std;
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let mut expected = None;
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for simd_mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let mut w = scene(1);
            w.set_config(SolverConfig {
                enable_determinism_log: true,
                simd_mode,
                ..*w.config()
            })
            .unwrap();
            let id = add(
                &mut w,
                BodyDesc3d {
                    angular_velocity: -Vec3::Z * (::core::f32::consts::TAU * 120.),
                    max_angular_velocity: 800.,
                    ..BodyDesc3d::dynamic_at(Vec3::ZERO)
                },
                cube(Vec3::new(2., 0.04, 0.04)),
            );
            add(&mut w, BodyDesc3d::static_at(Vec3::Y * 1.5), ball(0.15));
            let mut snapshot = World3dSnapshot::default();
            w.capture_snapshot(&mut snapshot);
            for run in 0..4 {
                let before = COUNTER.counts();
                w.restore_snapshot(&snapshot).unwrap();
                w.step_with_scheduler(DT, &pool).unwrap();
                if isolated && run >= 2 {
                    assert_eq!(before, COUNTER.counts());
                }
                assert!((0.105..0.125).contains(&w.broad.ccd.solid_time[0]));
                assert!(w.body_transform(id).unwrap().q.rotate(Vec3::X).y < -0.98);
                let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
                assert_eq!(*expected.get_or_insert(digest), digest);
            }
        }
    }
}
