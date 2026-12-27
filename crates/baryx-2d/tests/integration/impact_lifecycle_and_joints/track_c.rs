//! Regression scenes for 2D contacts, casts, forces and joint options.
use super::*;

#[test]
fn solid_kinematic_static_pairs_are_silent_in_both_orders() {
    for reverse in [false, true] {
        let mut w = world(0.);
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::X * 0.5))
            .unwrap();
        for id in if reverse { [a, b] } else { [b, a] } {
            w.attach_shape(id, rect(0.4, 0.4)).unwrap();
        }
        for p in [Vec2::X * 0.5, Vec2::X * 3.] {
            w.set_body_transform(b, at(p)).unwrap();
            w.step_default(DT).unwrap();
            assert!(w.events().contacts.is_empty());
            w.visit_contact_manifolds(|_, _, _| panic!("unexpected solid manifold"));
        }
    }
}

#[test]
fn sleeping_spawn_enters_once_and_sensor_edits_do_not_wake() {
    let mut w = world(0.);
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut sensor = rect(0.6, 0.5);
    sensor.is_sensor = true;
    let id = w.attach_shape(a, sensor.clone()).unwrap();
    w.step_default(DT).unwrap();
    let b = add(
        &mut w,
        BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        },
        disk(0.1),
    );
    w.step_default(DT).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(w.events().sensors[0].entered);
    assert_eq!(w.is_body_awake(b), Some(false));
    w.step_default(DT).unwrap();
    assert!(w.events().sensors.is_empty());
    w.replace_shape(id, sensor.clone()).unwrap();
    w.step_default(DT).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    w.detach_shape(id).unwrap();
    w.step_default(DT).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(!w.events().sensors[0].entered);
    assert_eq!(w.is_body_awake(b), Some(false));
    w.attach_shape(a, sensor.clone()).unwrap();
    w.step_default(DT).unwrap();
    w.destroy_body(a).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    let own = w.attach_shape(b, sensor).unwrap();
    w.set_shape_material(own, 0.3, 0., 0., 0.).unwrap();
    w.detach_shape(own).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
}

#[test]
fn dirty_shape_queries_match_synced_after_slot_reuse_and_motion() {
    let mut w = world(0.);
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let old = w.attach_shape(a, disk(0.5)).unwrap();
    w.sync_queries().unwrap();
    w.detach_shape(old).unwrap();
    let id = w.attach_shape(a, disk(0.3)).unwrap();
    assert_ne!(id, old);
    let p = Vec2::X * 4.;
    w.set_body_transform(a, at(p)).unwrap();
    let probe = disk(0.1).shape;
    let read = |w: &World2d| {
        let f = QueryFilter2d::ALL;
        let mut overlap = Vec::new();
        let mut contacts = Vec::new();
        w.overlap_shape(&probe, at(p), f, &mut overlap).unwrap();
        w.collide_shape(&probe, at(p), 0., f, &mut contacts)
            .unwrap();
        let cast = w
            .cast_shape(&probe, at(p + Vec2::Y), -Vec2::Y, f)
            .unwrap()
            .unwrap();
        let projection = w.project_point(p + Vec2::Y, f).unwrap().unwrap();
        assert_eq!(overlap, [id]);
        assert_eq!(contacts[0].shape, id);
        assert_eq!(cast.shape, id);
        assert_eq!(projection.shape, id);
        assert!(
            w.project_point_within(Vec2::ZERO, 0.5, f)
                .unwrap()
                .is_none()
        );
        (overlap, contacts, cast, projection)
    };
    let dirty = read(&w);
    w.sync_queries().unwrap();
    assert_eq!(dirty, read(&w));
}

#[test]
fn door_carry_stops_at_static_corner_without_one_way_fixtures() {
    let mut w = world(0.);
    let b = projectile(&mut w, Vec2::ZERO, Vec2::Y * 24., true);
    add(
        &mut w,
        BodyDesc2d {
            linear_velocity: Vec2::X * 120.,
            ..BodyDesc2d::kinematic_at(-Vec2::X * 0.6)
        },
        rect(0.05, 1.),
    );
    add(&mut w, BodyDesc2d::static_at(Vec2::X), rect(0.05, 1.));
    w.step_default(DT).unwrap();
    let p = w.body_transform(b).unwrap().p;
    assert!((p.x - 0.83).abs() < 0.006, "{p:?}");
}

#[test]
fn grazing_target_recasts_its_retained_translation_against_wall() {
    let mut w = world(0.);
    let b = projectile(&mut w, Vec2::ZERO, Vec2::X * 120., false);
    let a = projectile(&mut w, Vec2::new(-0.15, 0.23995), Vec2::X * 150., true);
    add(&mut w, BodyDesc2d::static_at(Vec2::X), rect(0.05, 0.1));
    w.step_default(DT).unwrap();
    let x = w.body_transform(b).unwrap().p.x;
    assert!(
        (x - 0.83).abs() < 0.006,
        "target {x}, bullet {:?}",
        w.body_transform(a)
    );
    assert!(
        w.events()
            .contacts
            .iter()
            .any(|e| (e.body_a == a && e.body_b == b) || (e.body_a == b && e.body_b == a))
    );
}

use std::sync::atomic::{AtomicUsize, Ordering};
struct Counter(AtomicUsize);
impl PureParallelContactFilter for Counter {
    fn should_collide(&self, _: ShapeId, _: BodyId, _: u64, _: ShapeId, _: BodyId, _: u64) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        true
    }
}

#[test]
fn one_distant_fast_bullet_does_not_expand_unrelated_queries() {
    let mut w = world(0.);
    for i in 0..80 {
        add(
            &mut w,
            BodyDesc2d {
                is_bullet: true,
                ..BodyDesc2d::dynamic_at(Vec2::X * (i as f32 * 0.1))
            },
            disk(0.01),
        );
    }
    let fast = projectile(&mut w, Vec2::Y * 50., Vec2::X * 500., true);
    let calls = Counter(AtomicUsize::new(0));
    w.step_with_filter(DT, &InlineScheduler, &calls).unwrap();
    assert_eq!(calls.0.load(Ordering::Relaxed), 0);
    // The integrator caps the requested speed at 400 m/s.
    assert!((w.body_transform(fast).unwrap().p.x - 400. * DT).abs() < 1e-5);
}

#[test]
fn jammed_500_bullets_have_bounded_recast_work() {
    let mut w = world(0.);
    add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), rect(0.025, 1.));
    let mut ids = Vec::new();
    for i in 0..500 {
        ids.push(add(
            &mut w,
            BodyDesc2d {
                linear_velocity: Vec2::X * 500.,
                is_bullet: true,
                ..BodyDesc2d::dynamic_at(-Vec2::X * (0.1 + i as f32 * 0.016))
            },
            disk(0.007),
        ));
    }
    let calls = Counter(AtomicUsize::new(0));
    let start = std::time::Instant::now();
    w.step_with_filter(DT, &InlineScheduler, &calls).unwrap();
    assert!(start.elapsed().as_secs() < 15, "{:?}", start.elapsed());
    // Initial unordered pairs, the wall, up to three speculative neighbors
    // on either side and a bounded number of frozen-target retries.
    let count = calls.0.load(Ordering::Relaxed);
    assert!(count <= 500 * 499 / 2 + 500 * 23, "{count} filter calls");
    assert!(ids.iter().all(|&id| w.body_transform(id).unwrap().p.x < 0.));
    assert!(w.body_transform(ids[0]).unwrap().p.x > -0.04);
}

#[test]
fn floor_tiles_weld_for_discrete_and_continuous_slides_but_keep_steps() {
    for kind in 0..3 {
        for bullet in [false, true] {
            let mut w = world(0.);
            for i in 0..6 {
                let mut tile = match kind {
                    0 => rect(0.5, 0.5),
                    1 => ShapeDesc2d::new(Shape2d::Polygon(
                        Box2d::try_new(Vec2::splat(0.5)).unwrap().to_polygon(),
                    )),
                    _ => ShapeDesc2d::new(Shape2d::ChainSegment(
                        ChainSegment2d::try_new(
                            Vec2::new(-1.5, 0.5),
                            Vec2::new(-0.5, 0.5),
                            Vec2::new(0.5, 0.5),
                            Vec2::new(1.5, 0.5),
                        )
                        .unwrap(),
                    )),
                };
                tile.friction = 0.;
                add(
                    &mut w,
                    BodyDesc2d::static_at(Vec2::new(i as f32, -0.5)),
                    tile,
                );
            }
            let mut slider = if bullet { rect(0.2, 0.2) } else { disk(0.2) };
            slider.friction = 0.;
            let speed = if bullet { 180. } else { 0.6 };
            let b = add(
                &mut w,
                BodyDesc2d {
                    linear_velocity: Vec2::X * speed,
                    is_bullet: bullet,
                    fixed_rotation: true,
                    ..BodyDesc2d::dynamic_at(Vec2::new(0.49, 0.199))
                },
                slider,
            );
            w.step_default(DT).unwrap();
            let p = w.body_transform(b).unwrap().p;
            assert!(
                (p.x - 0.49 - speed * DT).abs() < 1e-4,
                "kind {kind}, bullet {bullet}, {p:?}"
            );
            w.visit_contact_manifolds(|_, _, m| assert!(m.normal.x.abs() < 0.001, "{kind} {m:?}"));
            add(
                &mut w,
                BodyDesc2d::static_at(Vec2::new(4.5, -0.3)),
                rect(0.5, 0.5),
            );
            w.set_body_velocity(b, Vec2::X * 300., 0.).unwrap();
            w.step_default(DT).unwrap();
            assert!(w.body_transform(b).unwrap().p.x < 4.);
        }
    }
}

#[test]
fn active_buoyancy_and_wind_keep_quiet_bodies_awake_only_when_requested() {
    for mode in 0..3 {
        for wake in [false, true] {
            let mut w = world(0.);
            let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
            let s = w.attach_shape(b, rect(0.5, 0.5)).unwrap();
            let mut water = BuoyancySurface2d::try_new(Vec2::Y * 2., Vec2::Y, 1.).unwrap();
            water.fluid_velocity = Vec2::X * 0.01;
            water.linear_drag = 0.1;
            let wind = WindDesc2d {
                wake,
                ..WindDesc2d::new(Vec2::X * 0.01, 1., 0.)
            };
            for _ in 0..90 {
                match mode {
                    0 => {
                        let r = w.query_buoyancy(b, &water).unwrap();
                        let policy = if wake {
                            BuoyancyWakePolicy::Wake
                        } else {
                            BuoyancyWakePolicy::PreserveSleep
                        };
                        let result = w
                            .apply_buoyancy_with_options(b, r, &water, DT, policy, 0.)
                            .unwrap();
                        if wake {
                            assert!(result.applied);
                        }
                    }
                    1 => w.apply_wind(s, wind).unwrap(),
                    _ => w.apply_wind_to_body(b, wind).unwrap(),
                }
                w.step_default(DT).unwrap();
                if wake {
                    assert_eq!(w.is_body_awake(b), Some(true), "mode {mode}");
                }
            }
            assert_eq!(w.is_body_awake(b), Some(wake));
        }
    }
}

#[test]
fn compressed_wheel_and_pogo_stay_awake_at_low_speed() {
    for pogo in [false, true] {
        let mut w = world(0.);
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = add(
            &mut w,
            BodyDesc2d::dynamic_at(Vec2::Y * if pogo { 0.8 } else { -0.2 }),
            disk(0.2),
        );
        let z = Vec2::ZERO;
        let joint = if pogo {
            JointDesc2d::pogo(a, b, z, z, Vec2::Y, 1., 0.02, 0.7)
        } else {
            let mut j = JointDesc2d::wheel(a, b, z, z, Vec2::Y);
            if let JointKind2d::Wheel { spring_hertz, .. } = &mut j.kind {
                *spring_hertz = 0.02;
            }
            j
        };
        w.create_joint(joint).unwrap();
        for _ in 0..60 {
            w.step_default(DT).unwrap();
        }
        assert_eq!(w.is_body_awake(b), Some(true), "pogo {pogo}");
        let v = w.body_velocity(b).unwrap().0.y;
        assert!(v > 0. && v < 0.05, "{v}");
    }
}

#[test]
fn motor_gain_composes_over_equal_elapsed_time() {
    for (frames, substeps) in [(1, 1), (2, 4), (4, 3), (8, 2)] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                substeps,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
        w.create_joint(JointDesc2d {
            kind: JointKind2d::Motor {
                linear_offset: Vec2::ZERO,
                angular_offset: 0.,
                max_force: 1e7,
                max_torque: 0.,
                correction_factor: 0.36,
            },
            ..JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO)
        })
        .unwrap();
        for _ in 0..frames {
            w.step_default(2. * DT / frames as f32).unwrap();
        }
        let x = w.body_transform(b).unwrap().p.x;
        assert!((x - 0.64 * 0.64).abs() < 2e-5, "{frames} {substeps} {x}");
    }
}

fn limited(kind: u32, a: BodyId, b: BodyId) -> JointDesc2d {
    let z = Vec2::ZERO;
    match kind {
        0 => {
            let mut j = JointDesc2d::revolute(a, b, z, z);
            if let JointKind2d::Revolute {
                enable_limit,
                lower_angle,
                upper_angle,
                ..
            } = &mut j.kind
            {
                *enable_limit = true;
                *lower_angle = 0.25;
                *upper_angle = 0.75;
            }
            j
        }
        1 => {
            let mut j = JointDesc2d::prismatic(a, b, z, z, Vec2::X);
            if let JointKind2d::Prismatic {
                enable_limit,
                lower_translation,
                upper_translation,
                ..
            } = &mut j.kind
            {
                *enable_limit = true;
                *lower_translation = 0.25;
                *upper_translation = 0.75;
            }
            j
        }
        _ => JointDesc2d {
            kind: JointKind2d::Distance {
                local_anchor_a: z,
                local_anchor_b: z,
                length: 0.5,
                min_length: 0.25,
                max_length: 0.75,
            },
            ..JointDesc2d::distance(a, b, z, z, 0.5)
        },
    }
}

#[test]
fn independent_soft_stops_push_only_outside_the_range() {
    for kind in 0..3 {
        for x in [0.1, 0.5, 0.9] {
            let speed = |soft: bool| {
                let mut w = world(0.);
                let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
                let b = add(
                    &mut w,
                    BodyDesc2d {
                        rotation: Rot2::from_radians(if kind == 0 { x } else { 0. }),
                        ..BodyDesc2d::dynamic_at(if kind == 0 { Vec2::ZERO } else { Vec2::X * x })
                    },
                    disk(0.2),
                );
                let mut d = JointOptions2d::from(limited(kind, a, b));
                if soft {
                    d = d.with_limit_spring(LimitSpring2d::new(1., 0.5));
                }
                w.create_joint(d).unwrap();
                w.step_default(DT).unwrap();
                let (v, omega) = w.body_velocity(b).unwrap();
                if kind == 0 { omega } else { v.x }
            };
            let soft = speed(true);
            if x == 0.5 {
                assert_eq!(soft, 0.);
            } else {
                assert!(soft * (0.5 - x) > 0., "kind {kind} x {x} speed {soft}");
                assert!((soft - speed(false)).abs() > 0.01);
            }
        }
    }
}

#[test]
fn joint_options_survive_snapshot_and_wire_then_break_on_impulse() {
    for kind in 0..3 {
        let mut w = world(0.);
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = add(
            &mut w,
            BodyDesc2d::dynamic_at(if kind == 0 { Vec2::ZERO } else { Vec2::X * 0.5 }),
            rect(0.5, 0.5),
        );
        let joint = limited(kind, a, b);
        assert_eq!(
            w.create_joint(joint.with_limit_spring(LimitSpring2d::new(1., -1.))),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            w.create_joint(joint.with_break_impulse(f32::NAN)),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(
            w.create_joint(joint.with_break_impulse(0.)),
            Err(PhysicsError::InvalidParameter)
        );
        let j = w
            .create_joint(
                joint
                    .with_break_force(1e7)
                    .with_break_impulse(0.5)
                    .with_limit_spring(LimitSpring2d::new(5., 0.7)),
            )
            .unwrap();
        w.set_joint_spring(j, Some(JointSpring2d::new(1., 0.5, 0.5)))
            .unwrap();
        w.reset_joint_warm_start(j).unwrap();
        let mut snapshot = World2dSnapshot::default();
        w.capture_snapshot(&mut snapshot);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut decoded = World2d::new();
        decoded.decode_binary_state(&bytes).unwrap();
        w.destroy_joint(j).unwrap();
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(diff_world_state_2d(&w, &decoded), None);
        for peer in [&mut w, &mut decoded] {
            peer.step_default(DT).unwrap();
            assert!(peer.broken_joints().is_empty());
            peer.set_body_velocity(
                b,
                if kind == 2 {
                    Vec2::X * 120.
                } else {
                    Vec2::Y * 120.
                },
                0.,
            )
            .unwrap();
            peer.step_default(DT).unwrap();
            assert_eq!(peer.broken_joints().len(), 1, "kind {kind}");
            assert_eq!(peer.broken_joints()[0].joint_id, j);
            assert!(peer.joint_desc(j).is_none());
        }
        assert_eq!(diff_world_state_2d(&w, &decoded), None);
    }
}

#[test]
fn solid_filter_edits_still_wake_supported_bodies() {
    let mut w = world(0.);
    let ground = w
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    let id = w.attach_shape(ground, rect(1., 0.5)).unwrap();
    let b = add(
        &mut w,
        BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::Y * 0.2)
        },
        disk(0.2),
    );
    w.step_default(DT).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    w.set_shape_filter(id, CollisionFilter::NONE).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
}

#[cfg(feature = "std")]
#[test]
fn jam_and_compliant_stop_replay_identically_across_widths_and_workers() {
    let mut reference = None;
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for simd_mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let mut w = World2d::try_with_config(
                Vec2::ZERO,
                SolverConfig {
                    simd_mode,
                    ..Default::default()
                },
            )
            .unwrap();
            let ground = add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), rect(0.025, 0.5));
            for i in 0..28 {
                projectile(
                    &mut w,
                    -Vec2::X * (0.2 + i as f32 * 0.26),
                    Vec2::X * 400.,
                    true,
                );
            }
            let b = add(&mut w, BodyDesc2d::dynamic_at(Vec2::Y * 2.), disk(0.1));
            w.create_joint(
                limited(2, ground, b)
                    .with_limit_spring(LimitSpring2d::new(2., 0.8))
                    .with_break_impulse(100.),
            )
            .unwrap();
            let mut snapshot = World2dSnapshot::default();
            w.capture_snapshot(&mut snapshot);
            for _ in 0..2 {
                w.restore_snapshot(&snapshot).unwrap();
                w.step_with_scheduler(DT, &pool).unwrap();
                let digest = w.canonical_digest(DigestMode::ExactInternal).unwrap();
                assert_eq!(
                    *reference.get_or_insert(digest),
                    digest,
                    "{workers} {simd_mode:?}"
                );
            }
        }
    }
}
