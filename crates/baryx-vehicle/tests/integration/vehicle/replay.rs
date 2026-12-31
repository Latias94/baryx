use super::*;

fn input(tick: u64) -> VehicleInput {
    VehicleInput {
        throttle: if tick < 108 { 0.8 } else { 0.3 },
        steer: if tick < 60 {
            0.0
        } else if tick < 122 {
            0.29
        } else {
            -0.17
        },
        brake: if tick < 140 { 0.0 } else { 0.7 },
        ..Default::default()
    }
}

fn digest<P: WorldPos3>(w: &World3dCore<P>) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

#[test]
fn vehicle_configuration_and_ticks_match_an_explicit_canonical_fp_scope() {
    use baryx_3d::core::scheduler::TaskKind;
    use baryx_3d::foundation::fp_guard::DeterministicFpGuard;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct CheckThreadFp(AtomicBool);

    impl TaskScheduler for CheckThreadFp {
        fn worker_count(&self) -> usize {
            assert!(DeterministicFpGuard::is_canonical_thread_state());
            self.0.store(true, Ordering::Relaxed);
            1
        }

        fn scope_workers(&self, kind: TaskKind, count: usize, run: &(dyn Fn(usize) + Send + Sync)) {
            InlineScheduler.scope_workers(kind, count, run);
        }
    }

    let run = |outer_guard| {
        let _fp = bool::then(outer_guard, DeterministicFpGuard::enter);
        let mut w = world();
        floor(&mut w);
        let mut desc = settings(WheelProbeMode::CylinderCast);
        desc.wheels[0].suspension.spring = SpringSettings::Frequency {
            frequency_hz: 1.65,
            damping_ratio: 0.6,
            sprung_mass: 300.0,
        };
        desc.validate().unwrap();
        let mut car = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), desc);
        let registered = digest(&w);
        let scheduler = CheckThreadFp(AtomicBool::new(false));
        let mut states = vec![registered];
        for tick in 0..12 {
            car.step_with_scheduler(&mut w, DT, input(tick), &scheduler)
                .unwrap();
            assert!(DeterministicFpGuard::is_canonical_thread_state());
            states.push(digest(&w));
        }
        assert!(scheduler.0.load(Ordering::Relaxed));
        states
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn ggpo_mid_turn_replay_restores_every_stamp_and_telemetry_bit() {
    let mut w = world();
    floor(&mut w);
    w.reserve_rollback_capacity(12, 12, 32, 12).unwrap();
    let mut desc = settings(WheelProbeMode::CylinderCast);
    desc.differentials[0].kind = DifferentialKind::Locked;
    desc.anti_roll_bars.push(AntiRollBarDesc {
        left: 0,
        right: 1,
        stiffness: 12_000.0,
    });
    let mut car = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), desc);
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(12).unwrap();
    let rewind = 84;
    let mut trace = Vec::new();
    for tick in 0..160 {
        if tick <= rewind {
            w.capture_snapshot(ring.capture_slot_for_step(tick));
        }
        if tick >= rewind {
            let wheels = std::array::from_fn::<_, 4, _>(|i| car.wheel_state(&w, i).unwrap());
            trace.push((digest(&w), wheels, car.drivetrain_state(&w).unwrap()));
        }
        car.step(&mut w, DT, input(tick)).unwrap();
    }
    let end = digest(&w);
    assert!(position(&w, &car).x > 0.5);
    w.restore_snapshot(ring.find_step(rewind).unwrap()).unwrap();
    for (tick, (stamp, wheels, drivetrain)) in (rewind..160).zip(trace) {
        assert_eq!(digest(&w), stamp, "tick {tick}");
        assert_eq!(
            std::array::from_fn::<_, 4, _>(|i| car.wheel_state(&w, i).unwrap()),
            wheels
        );
        assert_eq!(car.drivetrain_state(&w).unwrap(), drivetrain);
        car.step(&mut w, DT, input(tick)).unwrap();
    }
    assert_eq!(digest(&w), end);
}

#[cfg(feature = "std")]
#[test]
fn probe_and_vehicle_digests_agree_across_backends_and_workers() {
    let run = |mode, workers, mixed| {
        let cfg = SolverConfig {
            simd_mode: mode,
            ..Default::default()
        };
        let mut w = World3d::try_with_config(-Vec3::Y * G, cfg).unwrap();
        terrain(&mut w, Vec3::new(-7.0, 0.0, -10.0), 42, |row| {
            if row == 16 { 0.04 } else { 0.0 }
        });
        let mut desc = settings(WheelProbeMode::SphereCast);
        if mixed {
            for (i, wheel) in desc.wheels.iter_mut().enumerate() {
                if i % 2 == 0 {
                    wheel.probe = WheelProbeMode::CylinderCast;
                    wheel.shoulder_radius = 0.04;
                } else {
                    wheel.probe = WheelProbeMode::MultiRayPatch;
                }
            }
        }
        let mut car = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), desc);
        let scheduler = ScopedThreadScheduler::new(workers);
        (0..125)
            .map(|tick| {
                car.step_with_scheduler(&mut w, DT, input(tick), &scheduler)
                    .unwrap();
                digest(&w)
            })
            .collect::<Vec<_>>()
    };
    for mixed in [false, true] {
        let scalar = run(SimdMode::Scalar4, 1, mixed);
        for workers in 1..=16 {
            assert_eq!(run(SimdMode::Wide4, workers, mixed), scalar);
            #[cfg(target_arch = "x86_64")]
            assert_eq!(run(SimdMode::Avx2, workers, mixed), scalar);
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_vehicle_preserves_local_travel_and_replays_at_fifty_kilometres() {
    let origin = DVec3::new(50_000.123_456, 50_000.234_567, -50_000.345_678);
    for mode in MODES.into_iter().chain([WheelProbeMode::MultiRayPatch]) {
        let mut w = World3dF64::try_with_config(-Vec3::Y * G, SolverConfig::default()).unwrap();
        let floor = box_body(
            &mut w,
            BodyDesc3d::static_at(origin.offset(-Vec3::Y * 0.5)),
            Vec3::new(50.0, 0.5, 50.0),
            0.0,
        );
        let mut car = car(
            &mut w,
            BodyDesc3d::dynamic_at(origin.offset(Vec3::Y * RIDE)),
            settings(mode),
        );
        for _ in 0..90 {
            car.step(&mut w, DT, VehicleInput::default()).unwrap();
        }
        let wheel = car.wheel_state(&w, 0).unwrap();
        assert_eq!(wheel.contact_body, Some(floor));
        assert!(
            (wheel.contact_point.y - origin.y).abs() < 3.0e-7,
            "{mode:?}: {wheel:?}"
        );
        near(wheel.compression, MASS * G / (4.0 * STIFFNESS), 2.0e-5);
        near(
            wheel.world_wheel_transform.p.sub_to_f32(origin).y,
            0.35,
            3.0e-5,
        );

        let mut registry = CustomConstraintRegistry3d::new();
        car.register_codec(&mut registry).unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state_with_registry(&mut bytes, &registry)
            .unwrap();
        let mut snap = World3dF64Snapshot::default();
        w.capture_snapshot(&mut snap);
        let run = |w: &mut World3dF64, car: &mut VehicleController3d<DVec3>| {
            for tick in 0..100 {
                car.step(w, DT, input(tick)).unwrap();
            }
            (digest(w), car.wheel_state(w, 0).unwrap())
        };
        let first = run(&mut w, &mut car);
        w.decode_binary_state_with_registry(&bytes, &registry)
            .unwrap();
        let local = w.constraint_handle(car.constraint_id().raw()).unwrap();
        let mut joined = VehicleController3d::rebind(&w, local, Default::default()).unwrap();
        assert_eq!(run(&mut w, &mut joined), first);
        w.restore_snapshot(&snap).unwrap();
        let local = w.constraint_handle(car.constraint_id().raw()).unwrap();
        let mut restored = VehicleController3d::rebind(&w, local, Default::default()).unwrap();
        assert_eq!(restored.wheel_state(&w, 0).unwrap(), wheel);
        assert_eq!(run(&mut w, &mut restored), first);
    }
}

#[test]
fn origin_rebase_moves_only_world_space_fields_and_is_rollback_state() {
    let mut w = world();
    floor(&mut w);
    let mut car = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE + Vec3::Z * 10.0),
        settings(WheelProbeMode::Raycast),
    );
    car.step(&mut w, DT, VehicleInput::default()).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = digest(&w);
    let wheel = car.wheel_state(&w, 0).unwrap();
    let delta = Vec3::new(3.25, -0.5, 8.0);
    car.shift_origin(&mut w, delta).unwrap();
    let shifted = car.wheel_state(&w, 0).unwrap();
    assert_eq!(shifted.contact_point, wheel.contact_point - delta);
    assert_eq!(
        shifted.world_wheel_transform.p,
        wheel.world_wheel_transform.p - delta
    );
    assert_eq!(
        shifted.world_wheel_transform.q,
        wheel.world_wheel_transform.q
    );
    assert_eq!(shifted.contact_body, wheel.contact_body);
    assert_eq!(shifted.compression, wheel.compression);
    assert_ne!(digest(&w), before);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(car.wheel_state(&w, 0).unwrap(), wheel);
    assert_eq!(digest(&w), before);
}

#[test]
fn final_checkpoint_includes_this_ticks_wheel_loads() {
    let mut w = World3d::try_with_config(
        -Vec3::Y * G,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    floor(&mut w);
    let mut car = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
        settings(WheelProbeMode::Raycast),
    );
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    assert_eq!(car.wheel_state(&w, 0).unwrap().suspension_force, 0.);
    car.prepare_step(&mut w, DT, input(0)).unwrap();
    let load = car.wheel_state(&w, 0).unwrap().suspension_force;
    assert!(load > 0.);
    w.step(DT).unwrap();
    let load = car.wheel_state(&w, 0).unwrap().suspension_force;
    assert!(load > 0.);
    let expected = w.last_determinism_log().entries().to_vec();
    assert_eq!(
        expected.last().unwrap().stage,
        foundation::hash::DeterminismStage::PostSleepAndEvents
    );
    w.restore_snapshot(&snap).unwrap();
    car.step(&mut w, DT, input(0)).unwrap();
    assert_eq!(car.wheel_state(&w, 0).unwrap().suspension_force, load);
    assert_eq!(w.last_determinism_log().entries(), expected);
}

#[cfg(feature = "f64-world")]
#[test]
fn rebase_keeps_sub_float_wheel_offsets() {
    let mut w = World3dF64::new();
    let origin = DVec3::new(50_000.125_001, 0., 0.);
    let car = car(
        &mut w,
        BodyDesc3d::dynamic_at(origin),
        settings(WheelProbeMode::Raycast),
    );
    let wheel = car.wheel_state(&w, 0).unwrap();
    car.shift_origin(&mut w, origin).unwrap();
    assert_eq!(
        car.wheel_state(&w, 0).unwrap().world_wheel_transform.p.x,
        wheel.world_wheel_transform.p.x - origin.x
    );
}

#[test]
fn stacked_deck_exclusions_survive_checkpoints_world_rollback_and_binary_replay() {
    for mode in MODES {
        let mut w = world();
        let road = floor(&mut w);
        let decks: [BodyId; 12] = std::array::from_fn(|i| {
            box_body(
                &mut w,
                BodyDesc3d::static_at(Vec3::Y * (0.01 + i as f32 * 0.02)),
                Vec3::new(3., 0.005, 4.),
                0.,
            )
        });
        let mut vehicle = car(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
            settings(mode),
        );
        let mut registry = CustomConstraintRegistry3d::new();
        vehicle.register_codec(&mut registry).unwrap();
        let encode = |world: &World3d| {
            let mut bytes = Vec::new();
            world
                .encode_binary_state_with_registry(&mut bytes, &registry)
                .unwrap();
            bytes
        };
        vehicle.set_excluded_bodies(&mut w, &decks).unwrap();
        let state: VehicleState3d = vehicle.capture_state(&w).unwrap();
        let bytes = encode(&w);
        let mut reordered = decks.to_vec();
        reordered.reverse();
        reordered.extend([vehicle.chassis(), decks[4]]);
        vehicle.set_excluded_bodies(&mut w, &reordered).unwrap();
        assert_eq!(encode(&w), bytes);
        for invalid in [BodyId::NULL, BodyId::from_raw(decks[0].index, 0)] {
            assert_eq!(
                vehicle.set_excluded_bodies(&mut w, &[road, invalid]),
                Err(PhysicsError::InvalidHandle)
            );
            assert_eq!(vehicle.capture_state(&w).unwrap(), state);
        }
        let mut snapshot = World3dSnapshot::default();
        w.capture_snapshot(&mut snapshot);
        vehicle.set_excluded_bodies(&mut w, &[]).unwrap();
        vehicle
            .prepare_step(&mut w, DT, Default::default())
            .unwrap();
        assert_eq!(
            vehicle.wheel_state(&w, 0).unwrap().contact_body,
            Some(decks[11]),
            "{mode:?}"
        );
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(vehicle.capture_state(&w).unwrap(), state);
        let run = |w: &mut World3d, car: &mut VehicleController3d| {
            car.step(w, DT, Default::default()).unwrap();
            for i in 0..4 {
                assert_eq!(
                    car.wheel_state(w, i).unwrap().contact_body,
                    Some(road),
                    "{mode:?}"
                );
            }
            digest(w)
        };
        let expected = run(&mut w, &mut vehicle);
        w.restore_snapshot(&snapshot).unwrap();
        vehicle.set_excluded_bodies(&mut w, &[road]).unwrap();
        vehicle.restore_state(&mut w, &state).unwrap();
        assert_eq!(run(&mut w, &mut vehicle), expected);
        let mut peer = world();
        peer.decode_binary_state_with_registry(&bytes, &registry)
            .unwrap();
        assert_eq!(encode(&peer), bytes);
        let id = peer
            .constraint_handle(vehicle.constraint_id().raw())
            .unwrap();
        let mut joined = VehicleController3d::rebind(&peer, id, Default::default()).unwrap();
        assert_eq!(joined.capture_state(&peer).unwrap(), state);
        assert_eq!(run(&mut peer, &mut joined), expected);
    }
}
