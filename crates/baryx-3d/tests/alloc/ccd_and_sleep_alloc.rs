//! Regression oracles for moving walls, bounded TOI, mixed targets and sleep windows.
use baryx_3d::*;
use std::f32::consts::{FRAC_PI_6, TAU};
const DT: f32 = 1. / 60.;
fn cube(h: Vec3) -> Shape3d {
    Shape3d::Box(Box3d::try_new(h).unwrap())
}
fn sphere(r: f32) -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(r).unwrap())
}
fn add(w: &mut World3d, d: BodyDesc3d, s: Shape3d) -> BodyId {
    let id = w.create_body(d).unwrap();
    w.attach_shape(id, ShapeDesc3d::new(s)).unwrap();
    id
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
fn parity(run: impl Fn(SimdMode, usize) -> [u8; 32]) {
    let expected = run(SimdMode::Scalar4, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(run(mode, 8), expected, "{mode:?}");
    }
}
#[test]
fn repeated_kinematic_sensor_crossings_reuse_storage_across_widths() {
    crate::measure();
    struct Sensor;
    impl PhysicsHooks3d for Sensor {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.mode = ContactResponseMode::Sensor;
        }
    }
    parity(|simd_mode, workers| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let pool = ResidentThreadPool::new(workers);
        // Exercise the reverse shape order as well as alternating travel directions.
        let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
        d.start_asleep = true;
        let sleeper = add(&mut w, d, sphere(0.5));
        let mover = w
            .create_body(BodyDesc3d::kinematic_at(-Vec3::X * 2.))
            .unwrap();
        let mut shape = ShapeDesc3d::new(sphere(0.5));
        shape.enable_contact_hooks = true;
        w.attach_shape(mover, shape).unwrap();
        for tick in 0..16 {
            let x = if tick % 2 == 0 { 2. } else { -2. };
            w.set_kinematic_target(mover, Vec3::X * x, Quat::IDENTITY)
                .unwrap();
            let before = crate::ALLOC.counts();
            w.step_with_hooks(DT, &pool, &Sensor).unwrap();
            if tick >= 8 {
                assert_eq!(before, crate::ALLOC.counts());
            }
            assert_eq!(w.is_body_awake(sleeper), Some(false));
            assert_eq!(w.events().sensors.len(), 2);
            assert!(w.events().sensors[0].entered && !w.events().sensors[1].entered);
        }
        digest(&w)
    });
}

#[test]
fn packed_rotating_drum_contains_every_corner() {
    crate::measure();
    for speed in [FRAC_PI_6, 2.] {
        parity(|mode, workers| {
            let mut w = World3d::try_with_config(
                -Vec3::Y * 9.81,
                SolverConfig {
                    simd_mode: mode,
                    min_parallel_color_constraints: 2,
                    ..Default::default()
                },
            )
            .unwrap();
            let pool = ResidentThreadPool::new(workers);
            let drum = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                for sign in [-1., 1.] {
                    let mut d = ShapeDesc3d::new(cube(Vec3::splat(6.) - axis * 5.75));
                    d.local_transform.p = axis * (sign * 6.25);
                    w.attach_shape(drum, d).unwrap();
                }
            }
            let mut ids = vec![];
            for i in 0..32 {
                let p = Vec3::new(
                    5.84 - 0.305 * (i % 4) as f32,
                    -5.84 + 0.305 * ((i / 4) % 4) as f32,
                    0.305 * (i / 16) as f32,
                );
                ids.push(add(
                    &mut w,
                    BodyDesc3d::dynamic_at(p),
                    cube(Vec3::splat(0.15)),
                ));
            }
            let mut peak = 0.0f32;
            let mut escapes = 0;
            for tick in 1..=36 {
                let q = Quat::from_axis_angle(Vec3::Z, speed * DT * tick as f32);
                w.set_kinematic_target(drum, Vec3::ZERO, q).unwrap();
                w.step_with_scheduler(DT, &pool).unwrap();
                assert!(w.events().quarantined.is_empty());
                for &id in &ids {
                    let t = w.body_transform(id).unwrap();
                    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                        let n = q.rotate(axis);
                        let p = t.p.dot(n).abs();
                        let support = t.q.inv_rotate(n).abs().dot(Vec3::splat(0.15));
                        peak = baryx_foundation::math::max_f32(peak, p + support - 6.);
                        escapes += usize::from(p > 6.);
                    }
                }
            }
            assert_eq!(escapes, 0);
            assert!(peak <= 0.025, "speed={speed} peak={peak}");
            assert!(w.body_transform(ids[0]).unwrap().p.y > -5.0);
            digest(&w)
        });
    }
}
#[test]
fn two_hundred_incoming_bullets_cannot_cross() {
    crate::measure();
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let mut ids = vec![];
    for i in 0..200 {
        let side = if i % 2 == 0 { -1. } else { 1. };
        let mut d = BodyDesc3d::dynamic_at(Vec3::new(
            side * (1. + (i / 20) as f32 * 0.25),
            (i / 2 % 10) as f32,
            0.,
        ));
        d.is_bullet = true;
        d.linear_velocity = Vec3::X * (-side * 360.);
        ids.push((add(&mut w, d, sphere(0.1)), side));
    }
    w.step(DT).unwrap();
    assert!(w.events().quarantined.is_empty());
    for &(id, side) in &ids {
        assert!(w.body_transform(id).unwrap().p.x * side > 0.);
        assert!(w.body_velocity(id).unwrap().0.length() <= 361.);
    }
    assert!(w.body_transform(ids[0].0).unwrap().p.x > -0.2);
}
#[test]
fn full_turn_centered_rod_hits_mid_arc_and_wakes() {
    crate::measure();
    for kinematic in [true, false] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bar = if kinematic {
            BodyDesc3d::kinematic_at(Vec3::ZERO)
        } else {
            BodyDesc3d::dynamic_at(Vec3::ZERO)
        };
        bar.angular_velocity = Vec3::Z * (TAU / DT);
        let rod = add(&mut w, bar, cube(Vec3::new(2., 0.04, 0.04)));
        let mut target = if kinematic {
            BodyDesc3d::dynamic_at(Vec3::Y * 1.5)
        } else {
            BodyDesc3d::static_at(Vec3::Y * 1.5)
        };
        target.start_asleep = kinematic;
        let ball = add(&mut w, target, sphere(0.15));
        w.step(DT).unwrap();
        if kinematic {
            assert_eq!(w.is_body_awake(ball), Some(true));
            assert!(w.body_velocity(ball).unwrap().0.x < -1.);
        } else {
            let tip = w.body_transform(rod).unwrap().q.rotate(Vec3::X);
            assert!(tip.y > 0.8 && tip.x > 0., "{tip:?}");
        }
    }
}
#[test]
fn deep_start_blocks_inward_motion_but_permits_escape() {
    crate::measure();
    for sign in [-1., 1.] {
        let mut w = World3d::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        add(
            &mut w,
            BodyDesc3d::static_at(Vec3::ZERO),
            cube(Vec3::new(0.05, 2., 2.)),
        );
        let mut d = BodyDesc3d::dynamic_at(-Vec3::X * 0.17);
        d.is_bullet = true;
        d.linear_velocity = Vec3::X * (sign * 300.);
        let id = add(&mut w, d, sphere(0.2));
        w.step(DT).unwrap();
        let x = w.body_transform(id).unwrap().p.x;
        assert!(x.is_finite() && x < 0.);
        if sign < 0. {
            assert!(x < -1.);
        }
    }
}
#[test]
fn slow_drift_survives_both_forks_while_stack_sleeps() {
    crate::measure();
    parity(|mode, workers| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let pool = ResidentThreadPool::new(workers);
        let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 5.);
        d.gravity_scale = 0.;
        d.linear_velocity = Vec3::X * 0.03;
        let id = add(&mut w, d, sphere(0.1));
        let mut spin = BodyDesc3d::dynamic_at(Vec3::Y * 8.);
        spin.gravity_scale = 0.;
        spin.angular_velocity = Vec3::X * 0.022;
        let rotor = add(&mut w, spin, cube(Vec3::new(0.1, 1., 0.1)));
        add(
            &mut w,
            BodyDesc3d::static_at(-Vec3::Y * 0.5),
            cube(Vec3::new(2., 0.5, 2.)),
        );
        let stack = [0.5, 1.5].map(|y| {
            add(
                &mut w,
                BodyDesc3d::dynamic_at(Vec3::Y * y),
                cube(Vec3::splat(0.5)),
            )
        });
        for _ in 0..7 {
            w.step_with_scheduler(DT, &pool).unwrap();
        }
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        assert!(bytes.windows(4).any(|w| w == b"SLP3"));
        let finish = |w: &mut World3d| {
            let mut history = Vec::new();
            for _ in 0..90 {
                w.step_with_scheduler(DT, &pool).unwrap();
                assert_eq!(w.is_body_awake(id), Some(true));
                assert_eq!(w.is_body_awake(rotor), Some(true));
                history.push(digest(w));
            }
            for b in stack {
                assert_eq!(w.is_body_awake(b), Some(false));
            }
            history
        };
        let expected = finish(&mut w);
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(finish(&mut w), expected);
        w.decode_binary_state(&bytes).unwrap();
        assert_eq!(finish(&mut w), expected);
        digest(&w)
    });
}
#[cfg(feature = "articulation")]
#[test]
fn mixed_queries_and_all_three_loads_follow_link_motion_without_allocating() {
    crate::measure();
    parity(|mode, workers| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let pool = ResidentThreadPool::new(workers);
        let body = add(&mut w, BodyDesc3d::dynamic_at(-Vec3::X * 0.2), sphere(0.3));
        let tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(0.1))),
            Transform3 {
                p: Vec3::X * 0.2,
                ..Transform3::IDENTITY
            },
        )
        .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(id, 0).unwrap();
        for r in [0.3, 0.25] {
            w.attach_articulation_shape(link, ShapeDesc3d::new(sphere(r)))
                .unwrap();
        }
        let both = [
            QueryTarget3d::RigidBody(body),
            QueryTarget3d::ArticulationLink(link),
        ];
        let mut out = vec![];
        let area = Aabb3::new(Vec3::splat(-1.), Vec3::splat(1.));
        let water = BuoyancySurface3d::try_new(Vec3::Y, Vec3::Y, 10.).unwrap();
        let mut areas = PhysicsAreaSystem3d::new();
        areas
            .add_area(PhysicsAreaDesc3d {
                linear_force: Vec3::Z,
                ..Default::default()
            })
            .unwrap();
        let desc = ExplosionDesc3d::new(-Vec3::X * 2., 4., 0., 0.1);
        let mut scratch = ExplosionScratch3d::default();
        let mut cycle = |w: &mut World3d| {
            w.query_aabb_all_targets(area, QueryFilter3d::ALL, &mut out)
                .unwrap();
            assert_eq!(out, both);
            w.overlap_shape_all_targets(
                &sphere(0.1),
                Transform3::IDENTITY,
                QueryFilter3d::ALL,
                &mut out,
            )
            .unwrap();
            assert_eq!(out, both);
            w.overlap_point_all_targets(Vec3::ZERO, QueryFilter3d::ALL, &mut out)
                .unwrap();
            assert_eq!(out, both);
            let old = w.articulation_link_velocity(link).unwrap().linear;
            assert_eq!(
                w.explode_with_scratch(desc, &mut scratch)
                    .unwrap()
                    .affected_bodies,
                2
            );
            assert!(w.body_velocity(body).unwrap().0.x > 0.);
            assert!(w.articulation_link_velocity(link).unwrap().linear.x > old.x);
            assert!(
                w.apply_articulation_buoyancy(link, &water, DT)
                    .unwrap()
                    .applied
            );
            assert!(w.articulation_link_velocity(link).unwrap().linear.y > old.y);
            assert!(w.apply_buoyancy_impulse(body, &water, DT).unwrap().applied);
            assert_eq!(areas.apply(w, DT).unwrap(), 2);
            assert!(w.articulation_link_velocity(link).unwrap().linear.z > old.z);
        };
        cycle(&mut w);
        let before = crate::ALLOC.counts();
        cycle(&mut w);
        let after = crate::ALLOC.counts();
        assert_eq!(before, after);
        w.step_with_scheduler(DT, &pool).unwrap();
        let v = w.body_velocity(body).unwrap().0;
        assert!(v.y > 0. && v.z > 0., "{v:?}");
        w.apply_articulation_link_impulse(link, Vec3::ZERO, Vec3::Z * 120., Vec3::ZERO)
            .unwrap();
        w.step_with_scheduler(DT, &pool).unwrap();
        let p = w.articulation_link_pose(link).unwrap().p;
        assert!(p.z > 1.);
        w.overlap_point_all_targets(p, QueryFilter3d::ALL, &mut out)
            .unwrap();
        assert_eq!(out, [both[1]]);
        w.destroy_articulation(id).unwrap();
        w.overlap_point_all_targets(p, QueryFilter3d::ALL, &mut out)
            .unwrap();
        assert!(out.is_empty());
        digest(&w)
    });
}
#[test]
fn slow_bobber_and_active_area_stay_awake_at_turns() {
    crate::measure();
    let mut w = World3d::try_with_config(
        -Vec3::Y * 0.5,
        SolverConfig {
            sleep_linear_threshold: 0.5,
            ..Default::default()
        },
    )
    .unwrap();
    let bob = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.05), sphere(0.2));
    let mut d = BodyDesc3d::dynamic_at(Vec3::X * 3.);
    d.gravity_scale = 0.;
    let active = add(&mut w, d, sphere(0.2));
    let mut fields = PhysicsAreaSystem3d::new();
    fields
        .add_area(PhysicsAreaDesc3d {
            pose: BodyPose3d::new(Vec3::X * 3., Quat::IDENTITY),
            linear_force: Vec3::X * 0.00001,
            ..Default::default()
        })
        .unwrap();
    let surface = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 2.).unwrap();
    let mut last = 0.;
    let mut turns = 0;
    for _ in 0..360 {
        w.apply_buoyancy_impulse(bob, &surface, DT).unwrap();
        fields.apply(&mut w, DT).unwrap();
        w.step(DT).unwrap();
        let v = w.body_velocity(bob).unwrap().0.y;
        if last * v < 0. {
            turns += 1;
        }
        last = v;
        assert_eq!(w.is_body_awake(bob), Some(true));
        assert_eq!(w.is_body_awake(active), Some(true));
    }
    assert!(turns >= 2, "turns={turns}");
}

#[test]
fn unresolved_rotating_cast_wakes_the_sleeping_target() {
    crate::measure();
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            speculative_distance: 0.,
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let wall = cube(Vec3::new(0.005, 3., 3.));
    let projectile = cube(Vec3::splat(0.5));
    let p = -Vec3::X * 0.512;
    let d = Vec3::X * 0.01;
    let spin = Vec3::X * 1.5;
    let mut status = None;
    geom::visit_pivot_hits_3d(
        &wall,
        Transform3 {
            p: -p,
            q: Quat::IDENTITY,
        },
        -d,
        Vec3::ZERO,
        Vec3::ZERO,
        &projectile,
        Transform3::IDENTITY,
        spin,
        Vec3::ZERO,
        1.,
        SimdMode::Scalar4,
        |h| status = Some(h.status),
    );
    assert_eq!(status, Some(ShapeCastStatus::IterationCap));
    let mut shot = BodyDesc3d::dynamic_at(p);
    shot.is_bullet = true;
    shot.angular_velocity = spin * (1. / DT);
    shot.linear_velocity = d * (1. / DT);
    add(&mut w, shot, projectile);
    let mut sleeper = BodyDesc3d::dynamic_at(Vec3::ZERO);
    sleeper.start_asleep = true;
    let id = add(&mut w, sleeper, wall);
    assert_eq!(w.is_body_awake(id), Some(false));
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
}

#[test]
fn warmed_bullet_queues_and_replay_do_not_allocate() {
    crate::measure();
    for dynamic in [false, true] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_dynamic_ccd: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut ids = Vec::new();
        for lane in 0..64 {
            let p = Vec3::Y * lane as f32;
            for sign in [-1., 1.] {
                let mut desc = BodyDesc3d::dynamic_at(p + Vec3::X * sign);
                desc.linear_velocity = -Vec3::X * (sign * 180.);
                desc.is_bullet = true;
                if !dynamic && sign > 0. {
                    desc = BodyDesc3d::static_at(p);
                }
                let id = w.create_body(desc).unwrap();
                let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
                if !dynamic && sign < 0. {
                    shape.filter = CollisionFilter::new(2, 1);
                }
                w.attach_shape(id, shape).unwrap();
                ids.push(id);
            }
        }
        w.reserve_rollback_capacity(128, 128, 512, 16).unwrap();
        let mut anchor = World3dSnapshot::default();
        w.capture_snapshot(&mut anchor);
        for iteration in 0..8 {
            w.restore_snapshot(&anchor).unwrap();
            let before = crate::ALLOC.counts();
            w.step(1. / 60.).unwrap();
            if iteration >= 4 {
                assert_eq!(before, crate::ALLOC.counts(), "dynamic={dynamic}");
            }
            for pair in ids.as_chunks::<2>().0 {
                let a = w.body_transform(pair[0]).unwrap().p.x;
                let b = w.body_transform(pair[1]).unwrap().p.x;
                assert!((0.19..0.21).contains(&(b - a)), "{a} {b}");
            }
        }
    }
}
