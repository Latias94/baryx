use super::*;

fn bike<P: WorldPos3 + 'static>(
    w: &mut World3dCore<P>,
    mut body: BodyDesc3d<P>,
    desc: MotorcycleDesc3d,
) -> MotorcycleController3d<P> {
    body.enable_sleep = false;
    let id = box_body(w, body, Vec3::new(0.18, 0.32, 0.76), 240.0);
    MotorcycleController3d::try_new(w, 10, id, desc).unwrap()
}

fn tracks<P: WorldPos3 + 'static>(
    w: &mut World3dCore<P>,
    mut body: BodyDesc3d<P>,
    desc: TrackedVehicleDesc3d,
) -> TrackedVehicleController3d<P> {
    body.enable_sleep = false;
    let id = box_body(w, body, Vec3::new(0.88, 0.22, 1.5), 1600.0);
    TrackedVehicleController3d::try_new(w, 11, id, desc).unwrap()
}

#[test]
fn motorcycle_accelerates_and_banks_into_a_steady_turn() {
    let mut w = world();
    floor(&mut w);
    let mut b = bike(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * 0.71),
        Default::default(),
    );
    for tick in 0..270 {
        let input = if tick < 120 {
            MotorcycleInput3d {
                throttle: 0.7,
                ..Default::default()
            }
        } else {
            MotorcycleInput3d {
                throttle: 0.02,
                steer: 0.28,
                brake: 0.0,
            }
        };
        b.step(&mut w, DT, input).unwrap();
        let t = b.telemetry(&w).unwrap();
        let (v, spin) = w.body_velocity(b.chassis()).unwrap();
        let pose = w.body_transform(b.chassis()).unwrap();
        assert!(t.balance_active && t.lean_torque.abs() <= b.descriptor().max_lean_torque);
        if tick == 120 {
            assert!(t.front.steer_angle < input.steer * b.descriptor().max_steer_angle);
            assert!(t.filtered_lean_angle > 0.0 && t.filtered_lean_angle < t.target_lean_angle);
        }
        if tick == 119 {
            assert!(v.z > 4.0);
            near(t.lean_angle, 0.0, 0.001);
        }
        if tick >= 220 {
            assert!(
                pose.q
                    .rotate(Vec3::Y)
                    .dot(pose.q.rotate(Vec3::Z).cross(Vec3::Y))
                    < -0.18
            );
            near(v.length() / spin.y, 11.0, 0.5);
            near(t.lean_angle, t.target_lean_angle, 0.015);
            near(
                t.lean_angle,
                foundation::math::atan2(v.length() * spin.y, G),
                0.02,
            );
        }
    }
}

#[test]
fn tracks_pivot_and_differential() {
    for throttle in [0.0, 0.65] {
        let mut w = world();
        floor(&mut w);
        let mut t = tracks(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * 0.69),
            Default::default(),
        );
        for tick in 0..100 {
            let input = TrackedVehicleInput3d::from_throttle_steer(
                throttle,
                if throttle == 0.0 { 0.7 } else { 0.35 },
            );
            t.step(&mut w, DT, input).unwrap();
            let (v, spin) = w.body_velocity(t.chassis()).unwrap();
            let pose = w.body_transform(t.chassis()).unwrap();
            if throttle == 0.0 {
                assert!(pose.p.x.abs() + pose.p.z.abs() < 0.002 && v.length() < 0.02);
                let sample = t.telemetry(&w).unwrap();
                assert!(sample.left.angular_velocity > 0.0 && sample.right.angular_velocity < 0.0);
                if tick == 90 {
                    assert!(
                        spin.y > 1.5 && pose.q.rotate(Vec3::Z).x > 0.95,
                        "{spin:?} {pose:?}"
                    );
                }
            } else if tick > 90 {
                assert!(
                    spin.y > 0.05 && pose.p.x > 0.2 && pose.p.z > 3.0,
                    "{spin:?} {pose:?}"
                );
            }
        }
    }
}

#[test]
fn motorcycle_balances_initial_lean_while_driving_on_articulated_bridge() {
    let mut w = world();
    let link = bridge(&mut w, 30_000., Vec3::new(0.08, -0.1, 0.));
    let mut chassis = BodyDesc3d::dynamic_at(Vec3::Y * 0.70);
    chassis.rotation = Quat::from_axis_angle(Vec3::Z, 0.18);
    let mut motorcycle = bike(&mut w, chassis, Default::default());
    for tick in 0..45 {
        motorcycle
            .step(
                &mut w,
                DT,
                MotorcycleInput3d {
                    throttle: 0.2,
                    ..Default::default()
                },
            )
            .unwrap();
        let state = motorcycle.telemetry(&w).unwrap();
        for wheel in [state.front, state.rear] {
            assert!(wheel.grounded && wheel.suspension_force > 0.);
            assert_eq!(
                w.articulation_shape(wheel.shape_id.unwrap()).unwrap().0,
                link
            );
        }
        assert!(state.balance_active, "tick={tick} state={state:?}");
        if tick == 0 {
            assert!(state.lean_torque.abs() > 1.);
        }
    }
    let pose = w.body_transform(motorcycle.chassis()).unwrap();
    assert!(pose.q.rotate(Vec3::Y).dot(Vec3::Y) > 0.99, "{pose:?}");
    assert!(pose.p.z > 0.2, "{pose:?}");
}

#[test]
fn tracked_reconcile_rejects_conflicting_side_wheel_speeds() {
    let mut w = world();
    let mut t = tracks(&mut w, BodyDesc3d::dynamic_at(Vec3::Y), Default::default());
    let pose = w.body_transform(t.chassis()).unwrap();
    let mut samples = [WheelCorrection3d {
        angular_velocity: 2.,
        ..Default::default()
    }; 8];
    samples[1].angular_velocity = 3.;
    assert_eq!(
        t.reconcile_state(
            &mut w,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &samples,
            ReconcilePolicy::default(),
        ),
        Err(PhysicsError::InvalidParameter)
    );
}

#[test]
fn tracked_teleport_canonicalizes_zero_compression_and_wheel_pose() {
    let mut w = world();
    let mut t = tracks(&mut w, BodyDesc3d::dynamic_at(Vec3::Y), Default::default());
    let mut pose = w.body_transform(t.chassis()).unwrap();
    pose.p.x += 1.;
    let samples = [WheelCorrection3d {
        angular_velocity: 1.,
        compression: 0.2,
        ..Default::default()
    }; 8];
    assert_eq!(
        t.reconcile_state(
            &mut w,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &samples,
            ReconcilePolicy::default(),
        ),
        Ok(ReconcileOutcome::Teleported)
    );
    for i in 0..8 {
        let wheel = t.wheel_state(&w, i).unwrap();
        assert_eq!(wheel.compression, 0.);
        assert_eq!(
            wheel.suspension_length,
            t.descriptor().roadwheel.suspension.rest_length
        );
        assert_eq!(
            wheel.world_wheel_transform,
            t.wheel_transform(&w, i).unwrap()
        );
    }
}

#[test]
fn tracked_climb() {
    let mut w = world();
    terrain(&mut w, Vec3::new(-7.0, 0.0, -5.0), 48, |row| {
        if row < 8 {
            0.0
        } else {
            (row - 8) as f32 * 0.09 + if row % 4 == 0 { 0.055 } else { 0.0 }
        }
    });
    let mut t = tracks(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * 0.69),
        TrackedVehicleDesc3d::new(5, 1.8, 2.6),
    );
    for tick in 0..170 {
        t.step(
            &mut w,
            DT,
            TrackedVehicleInput3d::from_throttle_steer(0.7, 0.0),
        )
        .unwrap();
        let pose = w.body_transform(t.chassis()).unwrap();
        let sample = t.telemetry(&w).unwrap();
        for i in 0..10 {
            let wheel = t.wheel_state(&w, i).unwrap();
            let bank = if i < 5 { sample.left } else { sample.right };
            assert_eq!(
                wheel.angular_velocity.to_bits(),
                bank.angular_velocity.to_bits()
            );
        }
        assert!(pose.p.x.abs() < 0.02);
        if tick == 169 {
            assert!(pose.p.y > 1.3 && pose.p.z > 10.0);
        }
    }
}

#[test]
fn jump_disables_balance_through_droop_and_recovers_on_landing() {
    for mode in MODES {
        let mut w = world();
        floor(&mut w);
        let mut desc = MotorcycleDesc3d::default();
        desc.front.probe = mode;
        desc.rear.probe = mode;
        let mut b = bike(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.71), desc);
        b.step(&mut w, DT, Default::default()).unwrap();
        w.set_body_velocity(b.chassis(), Vec3::Y * 3.5, Vec3::Z * 0.12)
            .unwrap();
        let mut air = 0;
        for _ in 0..155 {
            b.step(&mut w, DT, Default::default()).unwrap();
            let t = b.telemetry(&w).unwrap();
            if !t.front.grounded && !t.rear.grounded {
                air += 1;
            }
            if t.front.suspension_force == 0.0 || t.rear.suspension_force == 0.0 {
                assert!(!t.balance_active);
                assert_eq!(t.lean_torque, 0.0);
            }
        }
        let t = b.telemetry(&w).unwrap();
        assert!(air > 20 && t.balance_active, "{mode:?} {air} {t:?}");
        near(t.lean_angle, 0.0, 0.035);
        near(w.body_transform(b.chassis()).unwrap().p.y, 0.713, 0.02);
    }
}

#[test]
fn crash_gate_stops_self_righting_even_on_two_loaded_wheels() {
    let mut w = world();
    floor(&mut w);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.52);
    body.rotation = Quat::from_axis_angle(Vec3::Z, 0.78);
    let mut b = bike(
        &mut w,
        body,
        MotorcycleDesc3d {
            max_lean_angle: 0.5,
            crash_angle: 0.72,
            ..Default::default()
        },
    );
    b.prepare_step(&mut w, DT, Default::default()).unwrap();
    let t = b.telemetry(&w).unwrap();
    assert!(t.front.suspension_force > 0.0 && t.rear.suspension_force > 0.0);
    assert!(!t.balance_active && t.lean_angle.abs() > b.descriptor().crash_angle);
    assert_eq!(t.lean_torque, 0.0);
    w.step(DT).unwrap();
    assert!(w.body_velocity(b.chassis()).unwrap().1.z > 0.0);
}

#[test]
fn high_speed_lock_is_limited_and_countersteers_before_turn_in() {
    let mut w = world();
    floor(&mut w);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.71);
    body.linear_velocity = Vec3::Z * 18.0;
    let mut b = bike(
        &mut w,
        body,
        MotorcycleDesc3d {
            max_lean_torque: 50.0,
            ..Default::default()
        },
    );
    b.set_input(
        &mut w,
        MotorcycleInput3d {
            steer: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    b.step_stored(&mut w, DT).unwrap();
    let t = b.telemetry(&w).unwrap();
    assert_eq!(t.target_lean_angle, b.descriptor().max_lean_angle);
    assert!(t.front.steer_angle < 0.0 && t.lean_torque.abs() <= 50.0);
}

#[test]
fn single_track_support_and_independent_brakes() {
    for mode in MODES {
        let mut w = world();
        box_body(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(-0.9, -0.5, 0.0)),
            Vec3::new(0.45, 0.5, 8.0),
            0.0,
        );
        let mut desc = TrackedVehicleDesc3d::default();
        desc.roadwheel.probe = mode;
        let mut t = tracks(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.69), desc);
        for tick in 0..10 {
            let mut input = TrackedVehicleInput3d::from_throttle_steer(0.6, 0.0);
            if tick >= 5 {
                input.right_brake = 1.0;
            }
            t.step(&mut w, DT, input).unwrap();
            let s = t.telemetry(&w).unwrap();
            assert_eq!(s.left.grounded_wheels, 4);
            assert!(s.left.suspension_force > 0.0 && s.left.longitudinal_force > 0.0);
            assert_eq!(s.right.grounded_wheels, 0);
            assert_eq!(s.right.suspension_force, 0.0);
            assert_eq!(s.right.longitudinal_force, 0.0);
            if tick == 4 {
                assert_eq!(s.right.belt_velocity, s.left.belt_velocity);
            }
            if tick == 9 {
                assert_eq!(s.right.angular_velocity, 0.0);
            }
            assert!(w.body_velocity(t.chassis()).unwrap().1.is_finite());
        }
    }
}

fn digest<P: WorldPos3>(w: &World3dCore<P>) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

fn pair<P: WorldPos3 + 'static>(
    w: &mut World3dCore<P>,
    origin: P,
) -> (MotorcycleController3d<P>, TrackedVehicleController3d<P>) {
    box_body(
        w,
        BodyDesc3d::static_at(origin.add_f32(-Vec3::Y * 0.5)),
        Vec3::new(60.0, 0.5, 60.0),
        0.0,
    );
    let mut desc = MotorcycleDesc3d::default();
    desc.front.probe = WheelProbeMode::SphereCast;
    let b = bike(
        w,
        BodyDesc3d::dynamic_at(origin.add_f32(Vec3::new(-5.0, 0.71, 0.0))),
        desc,
    );
    let mut desc = TrackedVehicleDesc3d::new(3, 1.8, 2.6);
    desc.roadwheel.probe = WheelProbeMode::CylinderCast;
    let t = tracks(
        w,
        BodyDesc3d::dynamic_at(origin.add_f32(Vec3::new(5.0, 0.69, 0.0))),
        desc,
    );
    (b, t)
}

fn shared_tick<P: WorldPos3 + 'static>(
    w: &mut World3dCore<P>,
    b: &mut MotorcycleController3d<P>,
    t: &mut TrackedVehicleController3d<P>,
    scheduler: &dyn TaskScheduler,
) {
    let tick = w.step_index();
    let turn = if tick < 32 { 0.25 } else { -0.3 };
    b.prepare_step(
        w,
        DT,
        MotorcycleInput3d {
            throttle: 0.72,
            steer: turn,
            brake: 0.0,
        },
    )
    .unwrap();
    t.prepare_step(w, DT, TrackedVehicleInput3d::from_throttle_steer(0.6, turn))
        .unwrap();
    assert_eq!(w.step_index(), tick);
    w.step_with_scheduler(DT, scheduler).unwrap();
}

#[test]
fn shared_world_restores_every_controller_sample_and_digest() {
    let mut w = world();
    let (mut b, mut t) = pair(&mut w, Vec3::ZERO);
    for _ in 0..28 {
        shared_tick(&mut w, &mut b, &mut t, &InlineScheduler);
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut trace = Vec::new();
    for _ in 0..24 {
        trace.push((
            digest(&w),
            b.capture_state(&w).unwrap(),
            t.capture_state(&w).unwrap(),
        ));
        shared_tick(&mut w, &mut b, &mut t, &InlineScheduler);
    }
    let end = digest(&w);
    w.restore_snapshot(&snap).unwrap();
    for (stamp, before_b, before_t) in trace {
        assert_eq!(digest(&w), stamp);
        assert_eq!(b.capture_state(&w).unwrap(), before_b);
        assert_eq!(t.capture_state(&w).unwrap(), before_t);
        shared_tick(&mut w, &mut b, &mut t, &InlineScheduler);
    }
    assert_eq!(digest(&w), end);
}

#[cfg(feature = "std")]
#[test]
fn shared_world_matches_each_tick_across_simd_and_worker_counts() {
    let run = |simd_mode, workers| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * G,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let (mut b, mut t) = pair(&mut w, Vec3::ZERO);
        let scheduler = ScopedThreadScheduler::new(workers);
        (0..52)
            .map(|_| {
                shared_tick(&mut w, &mut b, &mut t, &scheduler);
                digest(&w)
            })
            .collect::<Vec<_>>()
    };
    let oracle = run(SimdMode::Scalar4, 1);
    assert_eq!(run(SimdMode::Wide4, 4), oracle);
    assert_eq!(run(SimdMode::Auto, 8), oracle);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run(SimdMode::Avx2, 16), oracle);
}

#[test]
fn world_shift_rebases_all_witnesses_and_meshes_and_rewinds() {
    let mut w = world();
    let (mut b, mut t) = pair(&mut w, Vec3::ZERO);
    shared_tick(&mut w, &mut b, &mut t, &InlineScheduler);
    let before = digest(&w);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let delta = Vec3::new(3.5, -0.25, 1.25);
    let samples = |w: &World3d| {
        (0..2)
            .map(|i| b.wheel_state(w, i).unwrap())
            .chain((0..6).map(|i| t.wheel_state(w, i).unwrap()))
            .collect::<Vec<_>>()
    };
    let original = samples(&w);
    w.shift_origin(delta).unwrap();
    b.shift_origin(&mut w, delta).unwrap();
    t.shift_origin(&mut w, delta).unwrap();
    for (mut a, shifted) in original.iter().copied().zip(samples(&w)) {
        assert!(a.grounded);
        a.contact_point -= delta;
        a.world_wheel_transform.p -= delta;
        assert_eq!(a, shifted);
    }
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(samples(&w), original);
    assert_eq!(digest(&w), before);
}

#[cfg(feature = "f64-world")]
#[test]
fn distant_double_precision_banks_and_motorcycle_rebase_and_replay() {
    let mut w = World3dF64::try_with_config(-Vec3::Y * G, SolverConfig::default()).unwrap();
    let origin = DVec3::new(50_000.123456, 50_000.234567, -50_000.345678);
    let (mut b, mut t) = pair(&mut w, origin);
    for _ in 0..15 {
        shared_tick(&mut w, &mut b, &mut t, &InlineScheduler);
    }
    let mut snapshot = World3dF64Snapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut run = |w: &mut World3dF64| {
        let bike = b.telemetry(w).unwrap().front;
        let bank = t.telemetry(w).unwrap().right.rear;
        for wheel in [bike, bank] {
            assert!((wheel.contact_point.y - origin.y).abs() < 1.0e-6);
        }
        w.shift_origin(origin).unwrap();
        b.shift_origin(w, origin).unwrap();
        t.shift_origin(w, origin).unwrap();
        assert_eq!(
            b.wheel_state(w, 0).unwrap().contact_point.x,
            bike.contact_point.x - origin.x
        );
        assert_eq!(
            t.wheel_state(w, 5).unwrap().world_wheel_transform.p.z,
            bank.world_wheel_transform.p.z - origin.z
        );
        for _ in 0..8 {
            shared_tick(w, &mut b, &mut t, &InlineScheduler);
        }
        digest(w)
    };
    let first = run(&mut w);
    w.restore_snapshot(&snapshot).unwrap();
    assert_eq!(run(&mut w), first);
}

#[test]
fn invalid_settings_and_commands_are_rejected_without_publishing_changes() {
    let mut w = world();
    let (mut b, mut t) = pair(&mut w, Vec3::ZERO);
    let stamp = digest(&w);
    for n in [0, 1, 17, usize::MAX] {
        let desc = TrackedVehicleDesc3d::new(n, 1.0, 1.0);
        assert_eq!(desc.validate(), Err(PhysicsError::InvalidParameter));
        assert!(TrackedVehicleController3d::register(&mut w, 12, t.chassis(), desc).is_err());
    }
    let desc = MotorcycleDesc3d {
        crash_angle: 0.2,
        ..Default::default()
    };
    assert!(MotorcycleController3d::register(&mut w, 12, b.chassis(), desc).is_err());
    assert!(
        MotorcycleDesc3d {
            lean_damping: f32::NAN,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        TrackedVehicleDesc3d {
            lateral_grip: f32::INFINITY,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    for bad in [f32::NAN, f32::INFINITY, -1.1, 1.1] {
        let rider = MotorcycleInput3d {
            steer: bad,
            ..Default::default()
        };
        let driver = TrackedVehicleInput3d {
            left_drive: bad,
            ..Default::default()
        };
        assert!(b.set_input(&mut w, rider).is_err());
        assert!(t.set_input(&mut w, driver).is_err());
        assert!(b.step(&mut w, DT, rider).is_err());
        assert!(t.step(&mut w, DT, driver).is_err());
    }
    assert!(b.step(&mut w, f32::NAN, Default::default()).is_err());
    assert!(t.step(&mut w, 0.0, Default::default()).is_err());
    assert!(b.wheel_state(&w, 2).is_err());
    assert!(t.wheel_state(&w, 6).is_err());
    assert_eq!(digest(&w), stamp);
}

#[test]
fn local_restore_tracks_inputs_configuration_and_prepared_tick() {
    let mut w = world();
    let (mut b, mut t) = pair(&mut w, Vec3::ZERO);
    let rider = MotorcycleInput3d {
        throttle: 0.7,
        steer: -0.24,
        brake: 0.0,
    };
    let driver = TrackedVehicleInput3d::from_throttle_steer(0.0, -1.0);
    b.set_input(&mut w, rider).unwrap();
    t.set_input(&mut w, driver).unwrap();
    b.prepare_stored(&mut w, DT).unwrap();
    t.prepare_stored(&mut w, DT).unwrap();
    let stamp = digest(&w);
    let bs = b.capture_state(&w).unwrap();
    let ts = t.capture_state(&w).unwrap();
    b.set_input(&mut w, Default::default()).unwrap();
    t.set_input(&mut w, Default::default()).unwrap();
    assert_ne!(digest(&w), stamp);
    b.restore_state(&mut w, &bs).unwrap();
    t.restore_state(&mut w, &ts).unwrap();
    assert_eq!(b.input(&w).unwrap(), rider);
    assert_eq!(t.input(&w).unwrap(), driver);
    assert!(b.prepare_stored(&mut w, DT).is_err());
    assert!(t.prepare_stored(&mut w, DT).is_err());
    assert_eq!(digest(&w), stamp);
    let mut other_b = MotorcycleController3d::register(
        &mut w,
        12,
        b.chassis(),
        MotorcycleDesc3d {
            lean_stiffness: 1.0,
            ..*b.descriptor()
        },
    )
    .unwrap();
    let mut other_t = TrackedVehicleController3d::register(
        &mut w,
        13,
        t.chassis(),
        TrackedVehicleDesc3d {
            lateral_grip: 0.1,
            ..*t.descriptor()
        },
    )
    .unwrap();
    assert!(other_b.restore_state(&mut w, &bs).is_err());
    assert!(other_t.restore_state(&mut w, &ts).is_err());
}

#[test]
fn fully_airborne_banks_spin_independently_and_brake_to_rest() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let mut t = tracks(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::ZERO),
        TrackedVehicleDesc3d::new(16, 1.8, 5.0),
    );
    let input = TrackedVehicleInput3d::from_throttle_steer(-0.5, -1.0);
    assert_eq!(input.left_drive, -1.0);
    near(input.right_drive, 1.0 / 3.0, 1.0e-6);
    for _ in 0..12 {
        t.step(&mut w, DT, input).unwrap();
    }
    let sample = t.telemetry(&w).unwrap();
    assert!(sample.left.angular_velocity < 0.0 && sample.right.angular_velocity > 0.0);
    assert_eq!(
        sample.left.front.angular_velocity,
        sample.left.rear.angular_velocity
    );
    t.step(
        &mut w,
        DT,
        TrackedVehicleInput3d {
            left_brake: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(t.telemetry(&w).unwrap().left.angular_velocity, 0.0);
    near(
        t.telemetry(&w).unwrap().right.angular_velocity,
        sample.right.angular_velocity / (1. + DT * t.descriptor().roadwheel.angular_damping),
        2e-6,
    );
    assert_eq!(
        w.body_velocity(t.chassis()).unwrap(),
        (Vec3::ZERO, Vec3::ZERO)
    );
}
#[test]
fn signed_lean_airborne_decay_and_high_speed_lock() {
    for speed in [-4., 30.] {
        let mut w = world();
        floor(&mut w);
        let mut body = BodyDesc3d::dynamic_at(Vec3::new(0., 0.71, -30.));
        body.linear_velocity = Vec3::Z * speed;
        let mut bike = bike(&mut w, body, Default::default());
        let input = MotorcycleInput3d {
            steer: if speed < 0. { 0.4 } else { 1. },
            ..Default::default()
        };
        for i in 0..if speed < 0. { 60 } else { 240 } {
            let pose = w.body_transform(bike.chassis()).unwrap();
            let v = w
                .body_velocity(bike.chassis())
                .unwrap()
                .0
                .dot(pose.q.rotate(Vec3::Z));
            bike.step(&mut w, DT, input).unwrap();
            let t = bike.telemetry(&w).unwrap();
            let (s, c) = foundation::math::sin_cos(bike.descriptor().max_lean_angle);
            let lock = foundation::math::atan2(G * 1.6 * s, v * v * c);
            assert!(t.front.steer_angle.abs() <= lock + 1e-6, "{i} {t:?}");
            assert!(pose.q.rotate(Vec3::Y).y > 0.5, "{speed} {i} {t:?}");
            if speed < 0. && i == 59 {
                assert!(t.lean_angle > 0., "{t:?}");
            }
        }
        let pose = w.body_transform(bike.chassis()).unwrap();
        w.set_body_transform(bike.chassis(), pose.p + Vec3::Y * 30., pose.q)
            .unwrap();
        let mut previous = bike.telemetry(&w).unwrap().filtered_lean_angle.abs();
        for _ in 0..60 {
            bike.step(&mut w, DT, input).unwrap();
            let t = bike.telemetry(&w).unwrap();
            assert!(
                !t.balance_active && t.lean_torque == 0. && t.filtered_lean_angle.abs() <= previous
            );
            previous = t.filtered_lean_angle.abs();
        }
    }
}
#[test]
fn bank_feedback_and_loaded_pivot_only() {
    for front_loaded in [true, false] {
        let mut w = world();
        let q = Quat::from_axis_angle(Vec3::Z, 0.12);
        let mut ground = BodyDesc3d::static_at(q.rotate(-Vec3::Y * 0.5));
        ground.rotation = q;
        let road = w.create_body(ground).unwrap();
        let mut shape = box_shape(Vec3::new(20., 0.5, 20.), 0.);
        shape.friction = 0.;
        w.attach_shape(road, shape).unwrap();
        let mut body = BodyDesc3d::dynamic_at(q.rotate(Vec3::Y * 0.69));
        body.rotation = q;
        let mut d = MotorcycleDesc3d::default();
        if !front_loaded {
            d.front.mount.y += 0.5;
        }
        let mut bike = bike(&mut w, body, d);
        bike.step(&mut w, DT, Default::default()).unwrap();
        let s = bike.telemetry(&w).unwrap();
        assert_eq!(s.balance_active, front_loaded);
        if front_loaded {
            let (v, a) = w.body_velocity(bike.chassis()).unwrap();
            let arm = s.front.contact_point - w.body_transform(bike.chassis()).unwrap().p;
            let lateral = q.rotate(Vec3::X);
            let patch = (v + Vec3::Y * (G * DT) + a.cross(arm)).dot(lateral);
            assert!(
                a.z.abs() > 0.01 && patch.abs() < 0.01,
                "{v:?} {a:?} {patch}"
            );
            bike.step(&mut w, DT, Default::default()).unwrap();
            assert!(bike.telemetry(&w).unwrap().target_lean_angle < 0.);
        } else {
            assert_eq!(s.lean_torque, 0.);
        }
    }
}

#[test]
fn empty_world_hot_join_rebinds_both_specialized_models_and_continues_exactly() {
    let mut w = world();
    let (mut b, mut t) = pair(&mut w, Vec3::ZERO);
    for _ in 0..10 {
        shared_tick(&mut w, &mut b, &mut t, &InlineScheduler);
    }
    let mut registry = CustomConstraintRegistry3d::new();
    registry
        .register(VehicleCodec3d::<Vec3>::default())
        .unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state_with_registry(&mut bytes, &registry)
        .unwrap();
    let mut peer = World3d::new();
    peer.decode_binary_state_with_registry(&bytes, &registry)
        .unwrap();
    let mut again = Vec::new();
    peer.encode_binary_state_with_registry(&mut again, &registry)
        .unwrap();
    assert_eq!(again, bytes);
    let bike_id = peer.constraint_handle(b.constraint_id().raw()).unwrap();
    let tank_id = peer.constraint_handle(t.constraint_id().raw()).unwrap();
    assert!(MotorcycleController3d::rebind(&peer, b.constraint_id(), Default::default()).is_err());
    assert!(VehicleController3d::rebind(&peer, bike_id, Default::default()).is_err());
    assert!(TrackedVehicleController3d::rebind(&peer, bike_id, Default::default()).is_err());
    let mut bike = MotorcycleController3d::rebind(&peer, bike_id, Default::default()).unwrap();
    let mut tank = TrackedVehicleController3d::rebind(&peer, tank_id, Default::default()).unwrap();
    for _ in 0..12 {
        assert_eq!(
            b.capture_state(&w).unwrap(),
            bike.capture_state(&peer).unwrap()
        );
        assert_eq!(
            t.capture_state(&w).unwrap(),
            tank.capture_state(&peer).unwrap()
        );
        shared_tick(&mut w, &mut b, &mut t, &InlineScheduler);
        shared_tick(&mut peer, &mut bike, &mut tank, &InlineScheduler);
        assert_eq!(digest(&w), digest(&peer));
    }
    peer.decode_binary_state_with_registry(&bytes, &registry)
        .unwrap();
    assert_eq!(bike.telemetry(&peer), Err(PhysicsError::InvalidHandle));
}

#[test]
fn canonical_inputs_match_stored_commands_and_binary_continuation() {
    let run = |tiny: f32, stored: bool| {
        let mut w = world();
        let (mut b, mut t) = pair(&mut w, Vec3::ZERO);
        let mut c = car(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * 3.),
            settings(MODES[0]),
        );
        let rider = MotorcycleInput3d {
            throttle: tiny,
            brake: -0.,
            steer: -tiny,
        };
        let driver = TrackedVehicleInput3d {
            left_drive: tiny,
            right_drive: -tiny,
            left_brake: -0.,
            right_brake: tiny,
        };
        if stored {
            b.set_input(&mut w, rider).unwrap();
            t.set_input(&mut w, driver).unwrap();
            assert_eq!(t.input(&w).unwrap().right_drive.to_bits(), 0);
            assert_eq!(b.input(&w).unwrap().brake.to_bits(), 0);
            b.prepare_stored(&mut w, DT).unwrap();
            t.prepare_stored(&mut w, DT).unwrap();
        } else {
            b.prepare_step(&mut w, DT, rider).unwrap();
            t.prepare_step(&mut w, DT, driver).unwrap();
        }
        c.prepare_step(
            &mut w,
            DT,
            VehicleInput {
                throttle: tiny,
                steer: -tiny,
                brake: -0.,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(b.input(&w).unwrap().steer.to_bits(), 0);
        assert_eq!(t.input(&w).unwrap().left_drive.to_bits(), 0);
        let mut reg = CustomConstraintRegistry3d::new();
        c.register_codec(&mut reg).unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state_with_registry(&mut bytes, &reg)
            .unwrap();
        let mut dst = World3d::new();
        dst.decode_binary_state_with_registry(&bytes, &reg).unwrap();
        let id = dst.constraint_handle(b.constraint_id().raw()).unwrap();
        MotorcycleController3d::rebind(&dst, id, Default::default())
            .unwrap()
            .prepare_step(&mut dst, DT, Default::default())
            .unwrap();
        let id = dst.constraint_handle(t.constraint_id().raw()).unwrap();
        TrackedVehicleController3d::rebind(&dst, id, Default::default())
            .unwrap()
            .prepare_step(&mut dst, DT, Default::default())
            .unwrap();
        let id = dst.constraint_handle(c.constraint_id().raw()).unwrap();
        VehicleController3d::rebind(&dst, id, Default::default())
            .unwrap()
            .prepare_step(&mut dst, DT, Default::default())
            .unwrap();
        assert_eq!(digest(&w), digest(&dst));
        w.step(DT).unwrap();
        dst.step(DT).unwrap();
        assert_eq!(digest(&w), digest(&dst));
        (bytes, digest(&w))
    };
    let expected = run(0., false);
    for stored in [false, true] {
        assert_eq!(run(1e-21, stored), expected);
    }
}

#[test]
fn sleeping_prepare_records_tick_without_wake_and_survives_failed_import() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let body = box_body(&mut w, BodyDesc3d::default(), Vec3::splat(0.5), MASS);
    let mut c = VehicleController3d::register(&mut w, 1, body, settings(MODES[0])).unwrap();
    let id = c.constraint_id();
    w.set_body_sleeping(body, true).unwrap();
    let mut bytes = Vec::new();
    World3d::new().encode_binary_state(&mut bytes).unwrap();
    let result = w.try_sync_transaction(|world| {
        world.decode_binary_state(&bytes)?;
        Err::<(), _>(PhysicsError::InvalidParameter)
    });
    assert_eq!(
        result,
        Err(baryx_3d::TransactionError::Operation(
            PhysicsError::InvalidParameter
        ))
    );
    assert_eq!(w.constraint_handle(id.raw()), Some(id));
    c.prepare_step(&mut w, DT, Default::default()).unwrap();
    assert_eq!(w.is_body_awake(body), Some(false));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let stamp = digest(&w);
    assert!(c.prepare_step(&mut w, DT, Default::default()).is_err());
    assert_eq!(digest(&w), stamp);
    w.step(DT).unwrap();
    c.prepare_step(&mut w, DT, Default::default()).unwrap();
    w.restore_snapshot(&snap).unwrap();
    assert!(c.prepare_step(&mut w, DT, Default::default()).is_err());
    assert_eq!(w.is_body_awake(body), Some(false));
    let mut registry = CustomConstraintRegistry3d::new();
    c.register_codec(&mut registry).unwrap();
    bytes.clear();
    w.encode_binary_state_with_registry(&mut bytes, &registry)
        .unwrap();
    let mut peer = World3d::new();
    peer.decode_binary_state_with_registry(&bytes, &registry)
        .unwrap();
    let fresh = peer.constraint_handle(id.raw()).unwrap();
    assert_ne!(fresh, id);
    let mut rebound = VehicleController3d::rebind(&peer, fresh, Default::default()).unwrap();
    rebound
        .prepare_step(&mut peer, DT, Default::default())
        .unwrap();
    assert!(
        rebound
            .prepare_step(&mut peer, DT, Default::default())
            .is_err()
    );
    assert_eq!(peer.is_body_awake(body), Some(false));
}

#[cfg(feature = "f64-world")]
#[test]
fn vehicle_codec_rejects_opposite_position_precision_before_rebind() {
    fn check<P: WorldPos3 + 'static, Q: WorldPos3 + 'static>() {
        let mut w = World3dCore::<P>::default();
        let c = car(
            &mut w,
            BodyDesc3d::dynamic_at(P::from_dvec3(DVec3::ZERO)),
            settings(MODES[0]),
        );
        let mut reg = CustomConstraintRegistry3d::new();
        c.register_codec(&mut reg).unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state_with_registry(&mut bytes, &reg)
            .unwrap();
        let mut wrong = CustomConstraintRegistry3d::new();
        wrong.register(VehicleCodec3d::<Q>::default()).unwrap();
        let mut peer = World3dCore::<P>::default();
        assert!(
            peer.decode_binary_state_with_registry(&bytes, &wrong)
                .is_err()
        );
        assert_eq!(peer.user_constraint_count(), 0);
        peer.decode_binary_state_with_registry(&bytes, &reg)
            .unwrap();
    }
    check::<Vec3, DVec3>();
    check::<DVec3, Vec3>();
}

#[test]
fn stored_input_preserves_wake_error_and_retries_after_reader_release() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let body = box_body(&mut w, BodyDesc3d::default(), Vec3::splat(0.5), MASS);
    let mut bike = MotorcycleController3d::try_new(&mut w, 1, body, Default::default()).unwrap();
    w.set_body_sleeping(body, true).unwrap();
    w.reserve_rollback_capacity(1, 1, 1, 0).unwrap();
    let reader = w.capture_query_snapshot();
    let before = digest(&w);
    let input = MotorcycleInput3d {
        throttle: 0.5,
        ..Default::default()
    };
    assert_eq!(
        bike.set_input(&mut w, input),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(digest(&w), before);
    assert_eq!(w.is_body_awake(body), Some(false));
    assert_eq!(bike.input(&w).unwrap().throttle, 0.);
    drop(reader);
    bike.set_input(&mut w, input).unwrap();
    assert_eq!(w.is_body_awake(body), Some(true));
    assert_eq!(bike.input(&w).unwrap().throttle, 0.5);
}

fn split_bridge() -> World3d {
    let mut w = world();
    let body = LinkBody::from_diagonal(500., Vec3::ZERO, Vec3::splat(500.));
    let mut tree = ArticulationTree::new(Base::Floating(body), Transform3::IDENTITY).unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    let tree = w.create_articulation(tree).unwrap();
    for (i, z) in [0.8, -0.8].into_iter().enumerate() {
        let link = w.articulation_link(tree, i).unwrap();
        let mut road = box_shape(Vec3::new(2., 0.1, 0.7), 0.);
        road.local_transform.p = Vec3::new(0., -0.1, z);
        w.attach_articulation_shape(link, road).unwrap();
    }
    w
}

macro_rules! check_support_checkpoint {
    ($factory:ident, $desc:expr) => {{
        let mut w = split_bridge();
        let mut controller = $factory(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.7), $desc);
        let unprepared = controller.capture_state(&w).unwrap();
        controller
            .prepare_step(&mut w, DT, Default::default())
            .unwrap();
        let link = |i| {
            let wheel = controller.wheel_state(&w, i).unwrap();
            w.articulation_shape(wheel.shape_id.unwrap()).unwrap().0
        };
        assert_ne!(link(0), link(1));
        let prepared = controller.capture_state(&w).unwrap();
        let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        let mut snapshot = World3dSnapshot::default();
        w.capture_snapshot(&mut snapshot);
        w.step(DT).unwrap();
        let after = w.state_digest(DigestMode::ExactInternal).unwrap();
        w.restore_snapshot(&snapshot).unwrap();
        controller.restore_state(&mut w, &unprepared).unwrap();
        controller.restore_state(&mut w, &prepared).unwrap();
        assert_eq!(digest, w.state_digest(DigestMode::ExactInternal).unwrap());

        w.step(DT).unwrap();
        assert_eq!(after, w.state_digest(DigestMode::ExactInternal).unwrap());
    }};
}

#[test]
fn motorcycle_checkpoint_restores_coupled_supports_and_replays() {
    check_support_checkpoint!(bike, MotorcycleDesc3d::default());
}

#[test]
fn tracked_checkpoint_restores_coupled_supports_and_replays() {
    check_support_checkpoint!(tracks, TrackedVehicleDesc3d::new(2, 1.8, 1.6));
}

#[test]
fn identical_controller_checkpoints_preserve_chassis_sleep() {
    let mut w = World3d::new();
    let a = box_body(&mut w, BodyDesc3d::default(), Vec3::splat(0.5), MASS);
    let b = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::X * 5.),
        Vec3::splat(0.5),
        MASS,
    );
    let mut bike = MotorcycleController3d::try_new(&mut w, 10, a, Default::default()).unwrap();
    let mut tank = TrackedVehicleController3d::try_new(&mut w, 11, b, Default::default()).unwrap();
    for id in [a, b] {
        w.set_body_sleeping(id, true).unwrap();
    }
    let before = digest(&w);
    let rider = bike.capture_state(&w).unwrap();
    let driver = tank.capture_state(&w).unwrap();
    bike.restore_state(&mut w, &rider).unwrap();
    tank.restore_state(&mut w, &driver).unwrap();
    for id in [a, b] {
        assert_eq!(w.is_body_awake(id), Some(false));
    }
    assert_eq!(before, digest(&w));
}

#[test]
fn motorcycle_teleport_discards_previous_lateral_resultant() {
    let mut w = world();
    floor(&mut w);
    let mut bike = bike(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * 0.71),
        Default::default(),
    );
    w.set_body_linear_velocity(bike.chassis(), Vec3::X * 3.)
        .unwrap();
    bike.step(&mut w, DT, Default::default()).unwrap();
    let previous = bike.telemetry(&w).unwrap();
    assert!((previous.front.lateral_force + previous.rear.lateral_force).abs() > 1.);
    let pose = BodyPose3d::new(Vec3::new(100., 0.71, 0.), Quat::IDENTITY);
    assert_eq!(
        bike.reconcile_state(
            &mut w,
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            &[WheelCorrection3d::default(); 2],
            Default::default()
        )
        .unwrap(),
        ReconcileOutcome::Teleported
    );
    bike.prepare_step(&mut w, DT, Default::default()).unwrap();
    assert_eq!(bike.telemetry(&w).unwrap().target_lean_angle, 0.);
}
