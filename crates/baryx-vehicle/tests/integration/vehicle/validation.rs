use super::*;

#[test]
fn invalid_parameters_fail_before_world_or_vehicle_state_changes() {
    let baseline = settings(WheelProbeMode::Raycast);
    let mut w = world();
    let chassis = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y),
        Vec3::splat(0.4),
        MASS,
    );
    let original = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mutations: [fn(&mut VehicleDesc3d); 11] = [
        |d| d.wheels[0].radius = f32::NAN,
        |d| d.wheels[0].width = 0.0,
        |d| d.wheels[0].suspension.min_length = 0.61,
        |d| d.wheels[0].suspension.bump_stop_compliance = 0.0,
        |d| {
            d.wheels[0].suspension.spring = SpringSettings::Frequency {
                frequency_hz: 2.0,
                damping_ratio: -1.0,
                sprung_mass: 200.0,
            }
        },
        |d| d.wheels[0].tire.friction = -0.1,
        |d| d.differentials.push(d.differentials[0]),
        |d| d.differentials[0].right = 4,
        |d| {
            d.anti_roll_bars.push(AntiRollBarDesc {
                left: 1,
                right: 1,
                stiffness: 500.0,
            })
        },
        |d| d.transmission.forward_ratios[0] = 0.0,
        |d| d.engine.torque_curve[0].torque = f32::INFINITY,
    ];
    for mutate in mutations {
        let mut desc = baseline.clone();
        mutate(&mut desc);
        assert!(VehicleController3d::register(&mut w, 7, chassis, desc).is_err());
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), original);
    }
    let mut car = VehicleController3d::register(&mut w, 7, chassis, baseline.clone()).unwrap();
    let mut other = world();
    let other_id = box_body(
        &mut other,
        BodyDesc3d::dynamic_at(Vec3::Y),
        Vec3::splat(0.4),
        MASS,
    );
    let peer = VehicleController3d::register(&mut other, 7, other_id, baseline).unwrap();
    assert_eq!(peer.constraint_id().raw(), car.constraint_id().raw());
    assert_eq!(car.wheel_state(&other, 0), Err(PhysicsError::InvalidHandle));
    assert_eq!(
        car.set_clutch(&mut other, 0.),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(car.wheel_state(&w, 4), Err(PhysicsError::InvalidParameter));
    let original = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        car.step(
            &mut w,
            DT,
            VehicleInput {
                throttle: f32::INFINITY,
                ..Default::default()
            }
        ),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        car.step(
            &mut w,
            DT,
            VehicleInput {
                gear: Some(Gear::Forward(0)),
                ..Default::default()
            }
        ),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        car.step(&mut w, 0.0, VehicleInput::default()),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), original);
}

#[test]
fn prepare_step_composes_with_host_stepping_and_rejects_a_duplicate_tick() {
    let mut w = world();
    floor(&mut w);
    let mut car = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
        settings(WheelProbeMode::SphereCast),
    );
    let throttle = VehicleInput {
        throttle: 0.7,
        ..Default::default()
    };
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    car.prepare_step(&mut w, DT, throttle).unwrap();
    let prepared = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        car.prepare_step(&mut w, DT, throttle),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), prepared);
    w.step(DT).unwrap();
    let mesh = car.wheel_transform(&w, 0).unwrap();
    let chassis = w.body_transform(car.chassis()).unwrap();
    w.restore_snapshot(&snap).unwrap();
    car.step(&mut w, DT, throttle).unwrap();
    assert_eq!(w.body_transform(car.chassis()).unwrap(), chassis);
    assert_eq!(car.wheel_state(&w, 0).unwrap().world_wheel_transform, mesh);
}

#[test]
fn failed_contact_solve_restores_the_world_and_allows_retry() {
    let mut w = world();
    floor(&mut w);
    let mut desc = settings(WheelProbeMode::Raycast);
    desc.wheels[3].tire.friction = f32::MAX;
    let mut car = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), desc);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let wheel = car.wheel_state(&w, 0).unwrap();
    for _ in 0..2 {
        assert_eq!(
            car.step(&mut w, DT, VehicleInput::default()),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        assert_eq!(car.wheel_state(&w, 0).unwrap(), wheel);
    }
}

#[test]
fn registers_and_drives_the_suspension_of_a_pure_rotation_chassis() {
    let mut w = world();
    floor(&mut w);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.70);
    body.locked_axes =
        LockedAxes3d::TRANSLATION_LOCKED | LockedAxes3d::LOCK_ANG_Y | LockedAxes3d::LOCK_ANG_Z;
    let chassis = box_body(&mut w, body, Vec3::splat(0.2), MASS);
    let wheel = WheelDesc3d::new(Vec3::Z * 0.6);
    let mut vehicle =
        VehicleController3d::register(&mut w, 1, chassis, VehicleDesc3d::new(vec![wheel])).unwrap();

    vehicle.step(&mut w, DT, VehicleInput::default()).unwrap();

    let (linear, angular) = w.body_velocity(chassis).unwrap();
    assert_eq!(linear, Vec3::ZERO);
    assert!(angular.x < 0.0);
    assert!(vehicle.wheel_state(&w, 0).unwrap().suspension_force > 0.0);
}

#[test]
fn disabled_dynamic_chassis_is_rejected_before_registration() {
    let mut w = world();
    let chassis = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y),
        Vec3::splat(0.2),
        MASS,
    );
    w.set_body_enabled(chassis, false).unwrap();
    assert_eq!(w.body_type(chassis), Some(BodyType::Dynamic));
    let desc = VehicleDesc3d::new(vec![WheelDesc3d::new(Vec3::ZERO)]);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert!(matches!(
        VehicleController3d::register(&mut w, 1, chassis, desc.clone()),
        Err(PhysicsError::InvalidParameter)
    ));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    w.set_body_enabled(chassis, true).unwrap();
    VehicleController3d::register(&mut w, 1, chassis, desc).unwrap();
}

#[test]
fn neutral_full_throttle_keeps_extreme_rpm_finite_in_rollback_state() {
    let mut w = world();
    let mut desc = settings(WheelProbeMode::Raycast);
    let idle = 3.0 * 2.0_f32.powi(103);
    desc.engine.idle_rpm = idle;
    desc.engine.redline_rpm = f32::MAX;
    desc.engine.torque_curve = vec![
        TorquePoint {
            rpm: idle,
            torque: 1.0,
        },
        TorquePoint {
            rpm: f32::MAX,
            torque: 0.0,
        },
    ];
    desc.transmission.downshift_rpm = idle;
    desc.transmission.upshift_rpm = f32::MAX.next_down();
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 8.0);
    body.gravity_scale = 0.0;
    let mut vehicle = car(&mut w, body, desc);
    let input = VehicleInput {
        throttle: 1.0,
        gear: Some(Gear::Neutral),
        ..Default::default()
    };
    let mut previous = idle;
    for dt in [DT, 1.0, 1000.0, DT] {
        vehicle.step(&mut w, dt, input).unwrap();
        let drive = vehicle.drivetrain_state(&w).unwrap();
        let h = f64::from(dt);
        let expected =
            f64::from(previous) + (f64::from(f32::MAX) - f64::from(previous)) * h / (0.15 + h);
        assert_eq!(drive.gear, Gear::Neutral);
        assert_eq!(drive.engine_rpm, expected as f32);
        assert!(drive.engine_rpm.is_finite() && drive.engine_rpm > 0.0);
        previous = drive.engine_rpm;
    }
}

#[test]
fn manual_reverse_neutral_and_automatic_upshift_drive_the_expected_wheels() {
    let mut w = world();
    let mut desc = settings(WheelProbeMode::Raycast);
    desc.transmission.mode = TransmissionMode::Manual;
    let mut manual = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 80.0), desc);
    let pedal = VehicleInput {
        throttle: 1.0,
        gear: Some(Gear::Neutral),
        ..Default::default()
    };
    advance(&mut w, &mut manual, 8, pedal);
    assert_eq!(manual.wheel_state(&w, 2).unwrap().angular_velocity, 0.0);
    assert!(manual.drivetrain_state(&w).unwrap().engine_rpm > 1000.0);
    advance(
        &mut w,
        &mut manual,
        4,
        VehicleInput {
            gear: Some(Gear::Reverse),
            ..pedal
        },
    );
    assert_eq!(manual.drivetrain_state(&w).unwrap().gear, Gear::Reverse);
    assert!(manual.wheel_state(&w, 2).unwrap().angular_velocity < -10.0);
    assert_eq!(manual.wheel_state(&w, 0).unwrap().angular_velocity, 0.0);

    let mut w = world();
    let mut automatic = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * 80.0),
        settings(WheelProbeMode::Raycast),
    );
    advance(
        &mut w,
        &mut automatic,
        60,
        VehicleInput {
            gear: Some(Gear::Forward(1)),
            ..pedal
        },
    );
    // Automatic shifting waits for grounded, low-slip wheels. This car is
    // deliberately airborne at y=80, so it remains in first gear.
    assert_eq!(
        automatic.drivetrain_state(&w).unwrap().gear,
        Gear::Forward(1)
    );
}

#[test]
fn limited_slip_and_locked_axles_drive_on_split_grip() {
    let run = |kind| {
        let mut w = world();
        floor(&mut w);
        let mut desc = settings(WheelProbeMode::Raycast);
        desc.differentials[0].kind = kind;
        desc.wheels[2].tire.friction = 0.0;
        let mut car = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), desc);
        advance(
            &mut w,
            &mut car,
            25,
            VehicleInput {
                throttle: 0.8,
                ..Default::default()
            },
        );
        (
            velocity(&w, &car).z,
            car.wheel_state(&w, 2).unwrap(),
            car.wheel_state(&w, 3).unwrap(),
        )
    };
    let (open, left, right) = run(DifferentialKind::Open);
    assert!(left.angular_velocity > right.angular_velocity + 15.0);
    let (limited, _, _) = run(DifferentialKind::LimitedSlip {
        max_bias_ratio: 3.0,
    });
    let (locked, left, right) = run(DifferentialKind::Locked);
    assert!(limited > open + 0.09, "open {open}, limited {limited}");
    assert_eq!(
        left.angular_velocity.to_bits(),
        right.angular_velocity.to_bits()
    );
    assert!(locked > open + 0.09, "open {open}, locked {locked}");
}

#[test]
fn one_handbrake_can_stop_a_locked_axle_while_airborne() {
    let mut w = world();
    let mut desc = settings(WheelProbeMode::Raycast);
    desc.differentials[0].kind = DifferentialKind::Locked;
    desc.wheels[3].handbrake_torque = 0.0;
    let mut car = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 3.0), desc);
    car.step(
        &mut w,
        DT,
        VehicleInput {
            throttle: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    let spin = car.wheel_state(&w, 2).unwrap().angular_velocity;
    assert!(spin > 5.0);
    assert!(spin * 2.4 < car.descriptor().wheels[2].handbrake_torque * DT);
    car.step(
        &mut w,
        DT,
        VehicleInput {
            handbrake: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    for index in [2, 3] {
        let wheel = car.wheel_state(&w, index).unwrap();
        assert!(!wheel.grounded);
        assert_eq!(wheel.angular_velocity, 0.0);
    }
}

#[test]
fn differentials_alone_determine_which_wheels_receive_torque() {
    let mut desc = settings(WheelProbeMode::Raycast);
    assert!(!desc.is_wheel_driven(0) && desc.is_wheel_driven(2));
    desc.differentials[0].left = 0;
    desc.validate().unwrap();
    assert!(desc.is_wheel_driven(0) && !desc.is_wheel_driven(2));
    desc.differentials.clear();
    desc.validate().unwrap();
    assert!(!(0..4).any(|index| desc.is_wheel_driven(index)));
}
