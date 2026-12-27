//! Mechanical constraints, substep reactions and deterministic retirement.
use baryx_3d::*;

const DT: f32 = 1. / 60.;
fn world(mode: SimdMode) -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: false,
            enable_determinism_log: true,
            min_parallel_color_constraints: 2,
            ..Default::default()
        },
    )
    .unwrap()
}
fn body<P: WorldPos3>(w: &mut World3dCore<P>, pos: P, m: f32) -> BodyId {
    let b = w.create_body(BodyDesc3d::dynamic_at(pos)).unwrap();
    w.set_body_mass_properties(b, m, Vec3::ZERO, SymMat3::from_diagonal(Vec3::splat(m)))
        .unwrap();
    b
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
fn close(v: f32, w: f32, tol: f32) {
    assert!((v - w).abs() <= tol, "{v} expected {w} within {tol}");
}
#[test]
fn validate_descriptors_and_thresholds() {
    crate::measure();
    let mut w = World3d::new();
    let a = body(&mut w, Vec3::ZERO, 1.);
    let b = body(&mut w, Vec3::Y, 1.);
    let d = JointDesc3d::gear(a, b, Vec3::X, Vec3::Y, -2.);
    let id = w.create_joint(d).unwrap();
    let before = digest(&w);
    for v in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(w.create_joint(d.with_break_force(v)).is_err());
        assert!(w.set_joint_break_thresholds(id, None, Some(v)).is_err());
        assert!(
            w.create_joint(JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Y, v))
                .is_err()
        );
        assert!(
            w.create_joint(JointDesc3d::pulley(
                a,
                b,
                Vec3::Y,
                Vec3::Y,
                Vec3::ZERO,
                Vec3::ZERO,
                v,
                1.,
                false
            ))
            .is_err()
        );
    }
    for d in [
        JointDesc3d::gear(a, b, Vec3::ZERO, Vec3::Y, 1.),
        JointDesc3d::gear(a, b, Vec3::X, Vec3::Y, 0.),
        JointDesc3d::pulley(
            a,
            b,
            Vec3::Y,
            Vec3::Y,
            Vec3::ZERO,
            Vec3::ZERO,
            1.,
            -1.,
            true,
        ),
    ] {
        assert!(w.create_joint(d).is_err());
    }
    assert_eq!(before, digest(&w));
    w.set_joint_break_thresholds(id, None, Some(1.)).unwrap();
    assert_ne!(before, digest(&w));
    w.set_joint_break_thresholds(id, None, None).unwrap();
    assert_eq!(before, digest(&w));
}

#[test]
fn hanging_load_threshold_and_failed_transaction() {
    crate::measure();
    let mut w = world(SimdMode::Auto);
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = body(&mut w, Vec3::ZERO, 2.);
    let d = JointDesc3d::spherical(a, b, Default::default()).with_break_force(20.);
    let id = w.create_joint(d).unwrap();
    for tick in 1..=602 {
        w.set_gravity(
            -Vec3::Y
                * if tick <= 600 {
                    9.
                } else if tick == 601 {
                    10.
                } else {
                    11.
                },
        )
        .unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.broken_joints().len(), usize::from(tick == 602));
    }
    let event = w.broken_joints()[0];
    assert_eq!(
        event,
        JointBrokenEvent {
            joint_id: id,
            body_a: a,
            body_b: b,
            force: 22.,
            torque: 0.
        }
    );
    assert!(w.destroy_joint(id).is_err());
    let next = w.create_joint(d).unwrap();
    assert_eq!(id.index, next.index);
    assert_ne!(id.generation, next.generation);
    let before = digest(&w);
    let result = w.try_core_transaction(&mut CoreCheckpoint3d::default(), |w| {
        w.step(DT)?;
        assert_eq!(w.broken_joints()[0].joint_id, next);
        Err::<(), _>(PhysicsError::InvalidParameter)
    });
    assert_eq!(result, Err(PhysicsError::InvalidParameter));
    assert_eq!(before, digest(&w));
    assert_eq!(w.events().broken_joints, [event]);
}

#[test]
fn earliest_substep_loads_in_all_joint_rows() {
    crate::measure();
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        for warm in [true, false] {
            let mut w = world(mode);
            let mut cfg = *w.config();
            cfg.enable_warm_starting = warm;
            w.set_config(cfg).unwrap();
            let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
            let mut expected = Vec::new();
            for i in 0..9 {
                for kind in 0..10 {
                    let b = body(&mut w, if kind == 1 { -Vec3::Y } else { Vec3::ZERO }, 1.);
                    let f = JointFrame3d::default();
                    let mut d = match kind {
                        0 => JointDesc3d::spherical(a, b, f),
                        1 => JointDesc3d::distance(a, b, f, 1., 1.),
                        2 => JointDesc3d::fixed(a, b, f),
                        3 => JointDesc3d::revolute(a, b, f, None, None),
                        4 => JointDesc3d::prismatic(a, b, f, None, None),
                        5 => JointDesc3d::generic_6dof(a, b, f, [JointAxis3d::Locked; 6]),
                        6 => JointDesc3d::motor(a, b, f, Vec3::ZERO, Vec3::ZERO, 1000., 1000.),
                        7 => JointDesc3d::gear(a, b, Vec3::X, Vec3::Z, 2.),
                        8 => JointDesc3d::rack_and_pinion(b, a, Vec3::Y, Vec3::Z, 0.5),
                        _ => JointDesc3d::pulley(
                            a,
                            b,
                            Vec3::Y,
                            Vec3::Y,
                            Vec3::ZERO,
                            Vec3::ZERO,
                            1.,
                            2.,
                            false,
                        ),
                    };
                    d.extra_substeps = i % 3;
                    d.extra_solver_iterations = i % 2;
                    let h = DT / (4 + d.extra_substeps) as f32;
                    let linear = kind != 7;
                    let angular = (2..=7).contains(&kind);
                    w.set_body_velocity(
                        b,
                        if linear { -Vec3::Y } else { Vec3::ZERO },
                        if angular { Vec3::Z * 2. } else { Vec3::ZERO },
                    )
                    .unwrap();
                    if i % 2 == 0 && angular {
                        d = d.with_break_torque(1.9 / h);
                    } else if linear {
                        d = d.with_break_force(0.9 / h);
                    } else {
                        d = d.with_break_torque(1.);
                    }
                    let id = w.create_joint(d).unwrap();
                    expected.push((
                        id,
                        if linear { 1. / h } else { 0. },
                        if angular {
                            2. / h
                        } else if kind == 8 {
                            0.5 / h
                        } else {
                            0.
                        },
                    ));
                }
            }
            w.step(DT).unwrap();
            assert_eq!(
                w.broken_joints().len(),
                expected.len(),
                "{mode:?} warm={warm}"
            );
            for (e, (id, f, t)) in w.broken_joints().iter().zip(expected) {
                assert_eq!(e.joint_id, id);
                close(e.force, f, 0.001);
                close(e.torque, t, 0.001);
            }
        }
    }
}

#[test]
fn multi_turn_gear_and_rack() {
    crate::measure();
    for warm in [true, false] {
        let mut w = world(SimdMode::Auto);
        let mut cfg = *w.config();
        cfg.enable_warm_starting = warm;
        w.set_config(cfg).unwrap();
        let [a, b, c, d] = [3., 2., 2., 1.].map(|m| body(&mut w, Vec3::ZERO, m));
        w.create_joint(JointDesc3d::gear(a, b, Vec3::X, Vec3::Z, 0.5))
            .unwrap();
        w.create_joint(JointDesc3d::rack_and_pinion(c, d, Vec3::X, Vec3::Z, 0.25))
            .unwrap();
        w.set_body_angular_velocity(a, Vec3::X * 55.).unwrap();
        w.set_body_angular_velocity(d, Vec3::Z * 18.).unwrap();
        let mut angles = [0.; 3];
        let mut snap = World3dSnapshot::default();
        for tick in 0..120 {
            if tick == 90 {
                w.capture_snapshot(&mut snap);
            }
            let q = [a, b, d].map(|id| w.body_transform(id).unwrap().q);
            w.step(DT).unwrap();
            for (i, id) in [a, b, d].into_iter().enumerate() {
                let delta = q[i].inv_mul(w.body_transform(id).unwrap().q);
                angles[i] += delta.twist_angle(if i == 0 { Vec3::X } else { Vec3::Z });
            }
            close(w.body_velocity(a).unwrap().1.x, 15., 0.001);
            close(w.body_velocity(b).unwrap().1.z, -30., 0.001);
            close(angles[0] + 0.5 * angles[1], 0., 0.0002);
            close(w.body_transform(c).unwrap().p.x, 0.25 * angles[2], 0.0002);
        }
        assert!(angles.iter().all(|a| a.abs() > 4. * std::f32::consts::TAU));
        let end = digest(&w);
        w.restore_snapshot(&snap).unwrap();
        for _ in 90..120 {
            w.step(DT).unwrap();
        }
        assert_eq!(end, digest(&w));
    }
}

#[test]
fn atwood_and_slack_rope() {
    crate::measure();
    for ratio in [1., 2.] {
        for slack in [false, true] {
            let mut w = World3d::new();
            let a = body(&mut w, Vec3::ZERO, 2.);
            let b = body(&mut w, Vec3::ZERO, 5.);
            w.create_joint(JointDesc3d::pulley(
                a,
                b,
                Vec3::Y,
                Vec3::Y,
                Vec3::ZERO,
                Vec3::ZERO,
                ratio,
                1. + ratio,
                slack,
            ))
            .unwrap();
            w.step(DT).unwrap();
            let expected = 9.81 * (5. - ratio * 2.) / (5. + ratio * ratio * 2.);
            close(-w.body_velocity(b).unwrap().0.y / DT, expected, 0.0001);
            close(
                w.body_velocity(a).unwrap().0.y / DT,
                ratio * expected,
                0.0001,
            );
        }
    }
    let mut w = World3d::new();
    let [a, b] = [(); 2].map(|_| body(&mut w, Vec3::ZERO, 1.));
    w.create_joint(JointDesc3d::pulley(
        a,
        b,
        Vec3::Y,
        Vec3::Y,
        Vec3::ZERO,
        Vec3::ZERO,
        1.,
        3.,
        true,
    ))
    .unwrap();
    for tick in 1..=60 {
        w.step(DT).unwrap();
        if tick <= 15 {
            close(
                w.body_velocity(b).unwrap().0.y,
                -9.81 * DT * tick as f32,
                0.00001,
            );
        }
        assert!(w.body_transform(a).unwrap().p.y >= -0.50001);
    }
    close(w.body_transform(b).unwrap().p.y, -0.5, 0.00001);
    w.set_body_linear_velocity(a, Vec3::Y * 2.).unwrap();
    w.step(DT).unwrap();
    close(w.body_velocity(a).unwrap().0.y, 2. - 9.81 * DT, 0.00001);
}

#[cfg(feature = "f64-world")]
#[test]
fn rebased_live_and_sleeping_pulley_supports() {
    crate::measure();
    let delta = DVec3::splat(1e10);
    for asleep in [true, false] {
        let mut w = World3dF64::new();
        let a = body(&mut w, delta, 2.);
        let b = body(&mut w, delta, 5.);
        let id = w
            .create_joint(JointDesc3d::pulley(
                a,
                b,
                delta.offset(Vec3::Y),
                delta.offset(Vec3::Y * 2.),
                Vec3::ZERO,
                Vec3::ZERO,
                2.,
                5.,
                false,
            ))
            .unwrap();
        if asleep {
            w.set_body_sleeping(a, true).unwrap();
        }
        w.shift_origin(delta).unwrap();
        assert_eq!(w.is_body_awake(b), Some(!asleep));
        let JointKind3d::Pulley(p) = w.joint_desc(id).unwrap().kind else {
            panic!()
        };
        assert_eq!(p.ground_anchor_a, DVec3::from(Vec3::Y));
        assert_eq!(p.ground_anchor_b, DVec3::from(Vec3::Y * 2.));
        w.wake_body(b).unwrap();
        w.step(DT).unwrap();
        close(-w.body_velocity(b).unwrap().0.y / DT, 9.81 / 13., 0.00001);
    }
}

#[test]
fn collision_resumes_after_last_suppressing_link_breaks() {
    crate::measure();
    let mut w = world(SimdMode::Auto);
    let [a, b] = [(); 2].map(|_| body(&mut w, Vec3::ZERO, 1.));
    for id in [a, b] {
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    let j = w
        .create_joint(JointDesc3d::spherical(a, b, Default::default()).with_break_force(1.))
        .unwrap();
    w.set_body_linear_velocity(a, Vec3::X).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.broken_joints()[0].joint_id, j);
    assert!(w.events().contacts.is_empty());
    w.step(DT).unwrap();
    assert!(w.broken_joints().is_empty());
    assert!(
        w.events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::Begin)
    );
    assert!(!w.step_profile().reused_solver_plan);
}

fn bridge(
    mode: SimdMode,
    workers: usize,
) -> (
    [u8; 32],
    Vec<foundation::hash::StageDigest>,
    Vec<JointBrokenEvent>,
) {
    let mut w = world(mode);
    let pool = ResidentThreadPool::new(workers);
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut prev = ground;
    for i in 1..=48 {
        let b = body(&mut w, -Vec3::Y * i as f32, 1.);
        let frame = JointFrame3d {
            local_anchor_a: -Vec3::Y,
            ..Default::default()
        };
        let mut d = if i % 2 == 0 {
            JointDesc3d::spherical(prev, b, frame)
        } else {
            JointDesc3d::fixed(prev, b, frame)
        };
        d.extra_solver_iterations = 2;
        w.create_joint(d.with_break_force(0.01)).unwrap();
        w.set_body_linear_velocity(b, Vec3::Y * if i % 2 == 0 { 1. } else { -1. })
            .unwrap();
        prev = b;
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let tick = |w: &mut World3d| {
        w.step_with_scheduler(DT, &pool).unwrap();
        let events = w.broken_joints().to_vec();
        assert!(events.len() > 16 && events.windows(2).all(|p| p[0].joint_id < p[1].joint_id));
        let log = w.last_determinism_log().entries().to_vec();
        w.step_with_scheduler(DT, &pool).unwrap();
        (digest(w), log, events)
    };
    let result = tick(&mut w);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(result, tick(&mut w));
    result
}
#[test]
fn overloaded_chain_replays_across_all_worker_counts() {
    crate::measure();
    let baseline = bridge(SimdMode::Scalar4, 1);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        for workers in 1..=16 {
            assert_eq!(baseline, bridge(mode, workers));
        }
    }
}

#[test]
fn local_islands_and_serial_overflow() {
    crate::measure();
    for overflow in [true, false] {
        let mut w = world(SimdMode::Auto);
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let hub = body(&mut w, Vec3::ZERO, 1.);
        let count = if overflow { 48 } else { 512 };
        for i in 0..count {
            let b = body(&mut w, Vec3::ZERO, 1.);
            let mut d = if overflow {
                JointDesc3d::spherical(hub, b, Default::default())
            } else if i % 2 == 0 {
                JointDesc3d::spherical(a, b, Default::default())
            } else {
                JointDesc3d::fixed(a, b, Default::default())
            };
            d.extra_substeps = i % 3;
            w.create_joint(d.with_break_force(0.01)).unwrap();
            w.set_body_linear_velocity(b, Vec3::X * if i % 2 == 0 { 1. } else { -1. })
                .unwrap();
        }
        w.step_with_scheduler(DT, &ResidentThreadPool::new(4))
            .unwrap();
        assert_eq!(w.broken_joints().len(), count as usize);
    }
}

#[test]
fn steady_state_break_replay_allocates_nothing() {
    crate::measure();
    // Preserve the isolated-process audit and also run it in the shared process.
    if std::env::var_os("NEXTEST").is_none() && std::env::var_os("BARYX_BREAK_AUDIT").is_none() {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--test-threads=1",
                    "--exact",
                    "breakable_and_mechanical_joints::steady_state_break_replay_allocates_nothing"
                ])
                .env("BARYX_BREAK_AUDIT", "1")
                .status()
                .unwrap()
                .success()
        );
    }
    for journal in [false, true] {
        for recycle in [false, true] {
            let mut w = world(SimdMode::Auto);
            if journal {
                w.reserve_rollback_capacity(8, 8, 8, 4).unwrap();
            }
            let [a, b, c, d, e, f] = [(); 6].map(|_| body(&mut w, Vec3::ZERO, 1.));
            let support = w.create_body(BodyDesc3d::static_at(Vec3::X * 10.)).unwrap();
            let mut compound = MutableCompoundShape3d::new();
            let child = compound
                .add_child(
                    Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()),
                    Transform3::IDENTITY,
                    1.,
                )
                .unwrap();
            let binding = w.attach_mutable_compound(support, &compound).unwrap();
            let shape = w.compound_child_shape_id(binding, child).unwrap();
            let mut after = World3dSnapshot::default();
            w.create_joint(JointDesc3d::gear(a, b, Vec3::Z, Vec3::Z, 2.).with_break_torque(1.))
                .unwrap();
            w.create_joint(JointDesc3d::rack_and_pinion(c, d, Vec3::X, Vec3::Z, 0.5))
                .unwrap();
            w.create_joint(JointDesc3d::pulley(
                e,
                f,
                Vec3::Y,
                Vec3::Y,
                Vec3::ZERO,
                Vec3::ZERO,
                1.,
                2.,
                false,
            ))
            .unwrap();
            w.set_body_angular_velocity(a, Vec3::Z).unwrap();
            let mut snap = World3dSnapshot::default();
            w.capture_snapshot(&mut snap);
            for i in 0..8 {
                let before = crate::ALLOC.counts();
                w.step(DT).unwrap();
                assert_eq!(w.broken_joints().len(), 1);
                assert_eq!(w.compound_child_shape_id(binding, child).unwrap(), shape);
                // Keeping a post-break checkpoint through restore leaves it
                // as the sole owner of the detached directory until recycling.
                if recycle {
                    w.capture_snapshot(&mut after);
                }
                w.restore_snapshot(&snap).unwrap();
                if recycle {
                    w.recycle_snapshot(&mut after);
                }
                if i >= 4 {
                    assert_eq!(
                        before,
                        crate::ALLOC.counts(),
                        "journal={journal} recycle={recycle}"
                    );
                }
            }
        }
    }
}

#[test]
fn rack_reference_survives_mass_edits_and_teleports() {
    crate::measure();
    let mut w = world(SimdMode::Auto);
    let rack = body(&mut w, Vec3::ZERO, 1.);
    let pinion = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.create_joint(JointDesc3d::rack_and_pinion(
        rack,
        pinion,
        Vec3::X,
        Vec3::Z,
        0.5,
    ))
    .unwrap();
    w.set_body_transform(pinion, Vec3::ZERO, Quat::from_axis_angle(Vec3::Z, 1.))
        .unwrap();
    w.set_body_mass_properties(
        rack,
        2.,
        Vec3::ZERO,
        SymMat3::from_diagonal(Vec3::splat(2.)),
    )
    .unwrap();
    for _ in 0..30 {
        w.step(DT).unwrap();
    }
    close(w.body_transform(rack).unwrap().p.x, 0.5, 0.00001);
}

#[test]
fn pure_rows_do_not_trip_the_other_threshold() {
    crate::measure();
    let mut w = world(SimdMode::Auto);
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for angular in [false, true] {
        let b = body(&mut w, Vec3::ZERO, 1.);
        let f = JointFrame3d::default();
        let drive = Some(JointDrive3d {
            speed: 4.,
            max_effort: 10.,
        });
        let d = if angular {
            JointDesc3d::revolute(a, b, f, None, drive).with_break_force(0.01)
        } else {
            JointDesc3d::prismatic(a, b, f, None, drive).with_break_torque(0.01)
        };
        w.create_joint(d).unwrap();
    }
    w.step(DT).unwrap();
    assert!(w.broken_joints().is_empty());
}

#[test]
fn off_center_pulley_applies_tension_at_the_anchor() {
    crate::measure();
    let mut w = world(SimdMode::Auto);
    let a = body(&mut w, Vec3::ZERO, 1.);
    let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.create_joint(
        JointDesc3d::pulley(
            a,
            b,
            Vec3::X + Vec3::Y,
            Vec3::Y,
            Vec3::X,
            Vec3::ZERO,
            1.,
            2.,
            false,
        )
        .with_break_torque(0.001),
    )
    .unwrap();
    w.set_body_linear_velocity(a, -Vec3::Y).unwrap();
    w.step(DT).unwrap();
    let (v, omega) = w.body_velocity(a).unwrap();
    close(v.y, -0.5, 0.0001);
    close(omega.z, 0.5, 0.0001);
    assert!(w.broken_joints().is_empty());
}

#[test]
fn broken_support_cannot_put_the_load_to_sleep() {
    crate::measure();
    let mut w = World3d::new();
    let mut cfg = *w.config();
    cfg.sleep_time_threshold = DT;
    w.set_config(cfg).unwrap();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = body(&mut w, Vec3::ZERO, 1.);
    w.create_joint(JointDesc3d::fixed(a, b, Default::default()).with_break_force(1.))
        .unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.broken_joints().len(), 1);
    assert_eq!(w.is_body_awake(b), Some(true));
    w.step(DT).unwrap();
    close(w.body_velocity(b).unwrap().0.y, -9.81 * DT, 0.00001);
}
