use super::*;
use baryx_3d::foundation::math::{max_zero_f32, min_f32};

const TEST_MASS: f32 = 1024.0;
const REST_HEIGHT: f32 = 0.75;

fn zero_gravity() -> World3d {
    World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap()
}

fn single_wheel(w: &mut World3d, mut body: BodyDesc3d, wheel: WheelDesc3d) -> VehicleController3d {
    body.enable_sleep = false;
    let hull = box_body(w, body, Vec3::splat(0.125), TEST_MASS);
    VehicleController3d::register(w, 1, hull, VehicleDesc3d::new(vec![wheel])).unwrap()
}

#[test]
fn equal_gravity_free_fall_has_no_contact_impulse_or_relative_velocity() {
    for gravity_scale in [1.0, 0.625] {
        let mut w = world();
        let mut platform = BodyDesc3d::dynamic_at(-Vec3::Y * 0.125);
        platform.gravity_scale = gravity_scale;
        platform.fixed_rotation = true;
        let ground = box_body(&mut w, platform, Vec3::new(2.0, 0.125, 2.0), TEST_MASS);
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT);
        body.gravity_scale = gravity_scale;
        body.fixed_rotation = true;
        let mut vehicle = single_wheel(&mut w, body, WheelDesc3d::new(Vec3::ZERO));

        vehicle.step(&mut w, DT, VehicleInput::default()).unwrap();

        let wheel = vehicle.wheel_state(&w, 0).unwrap();
        assert_eq!(wheel.contact_body, Some(ground));
        assert_eq!(wheel.compression, 0.0);
        assert_eq!(wheel.suspension_force, 0.0);
        assert_eq!(w.body_velocity(ground), w.body_velocity(vehicle.chassis()));
        near(velocity(&w, &vehicle).y, -G * gravity_scale * DT, 2.0e-7);
    }
}

// Independently integrate the implicit spring on the host time grid.
fn spring_oracle(steps: u32, mut load: f32, mut speed: f32, damping: f32) -> f32 {
    let h = DT / steps as f32;
    let mut total = 0.;
    for _ in 0..steps {
        let d = damping + STIFFNESS * h;
        let j = h * (load - d * speed) / (1. + h * d / TEST_MASS);
        speed += j / TEST_MASS;
        load -= h * STIFFNESS * speed;
        total += j;
    }
    total
}

fn kinematic_deck(w: &mut World3d) -> BodyId {
    box_body(
        w,
        BodyDesc3d::kinematic_at(-Vec3::Y * 0.125),
        Vec3::new(3.0, 0.125, 3.0),
        0.0,
    )
}

fn braked_on_target(translation: Vec3, rotation: Quat, mount: Vec3) -> (Vec3, Vec3, WheelState3d) {
    let mut w = zero_gravity();
    let ground = kinematic_deck(&mut w);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT);
    body.locked_axes = LockedAxes3d::LOCK_LIN_Y | LockedAxes3d::ROTATION_LOCKED;
    let mut wheel = WheelDesc3d::new(mount);
    wheel.suspension.preload = 30_000.0;
    wheel.brake_torque = 100_000.0;
    let mut vehicle = single_wheel(&mut w, body, wheel);
    w.set_kinematic_target(ground, -Vec3::Y * 0.125 + translation, rotation)
        .unwrap();
    assert_eq!(w.body_velocity(ground), Some((Vec3::ZERO, Vec3::ZERO)));
    let expected = w
        .try_predicted_velocity_at_point(ground, mount, DT)
        .unwrap();
    vehicle
        .step(
            &mut w,
            DT,
            VehicleInput {
                brake: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
    let wheel = vehicle.wheel_state(&w, 0).unwrap();
    assert_eq!(wheel.contact_body, Some(ground));
    assert!(expected.length() > 0.05);
    assert_eq!(wheel.angular_velocity, 0.0);
    near(wheel.longitudinal_slip, 0.0, 1.0e-6);
    near(wheel.lateral_slip, 0.0, 1.0e-6);
    (velocity(&w, &vehicle), expected, wheel)
}

#[test]
fn translating_kinematic_target_carries_a_braked_wheel() {
    let target_speed = Vec3::new(0.1, 0.0, 0.12);
    let (actual, expected, wheel) = braked_on_target(target_speed * DT, Quat::IDENTITY, Vec3::ZERO);
    assert!((actual - target_speed).length() < 1.0e-6);
    assert_eq!(expected, target_speed);
    near(
        wheel.longitudinal_force * DT,
        TEST_MASS * target_speed.z,
        2.0e-5,
    );
    near(wheel.lateral_force * DT, TEST_MASS * target_speed.x, 2.0e-5);
}

#[test]
fn lifting_kinematic_target_contributes_to_suspension_damping() {
    let mut w = zero_gravity();
    let ground = kinematic_deck(&mut w);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT);
    body.fixed_rotation = true;
    let mut wheel = WheelDesc3d::new(Vec3::ZERO);
    wheel.suspension.spring = SpringSettings::Rates {
        stiffness: STIFFNESS,
        bump_damping: 3400.0,
        rebound_damping: 4200.0,
    };
    let mut vehicle = single_wheel(&mut w, body, wheel);
    let lift = 0.2;
    w.set_kinematic_target(ground, Vec3::Y * (-0.125 + lift * DT), Quat::IDENTITY)
        .unwrap();

    vehicle.step(&mut w, DT, VehicleInput::default()).unwrap();

    let impulse = spring_oracle(w.config().substeps, 0., -lift, 3400.);
    let expected_force = impulse / DT;
    let wheel = vehicle.wheel_state(&w, 0).unwrap();
    assert_eq!(wheel.contact_body, Some(ground));
    near(wheel.suspension_force, expected_force, 0.004);
    near(
        velocity(&w, &vehicle).y,
        expected_force * DT / TEST_MASS,
        1.0e-6,
    );
}

#[test]
fn rotating_kinematic_target_supplies_off_center_tire_velocity() {
    let target = Quat::from_axis_angle(Vec3::Y, 0.2 * DT);
    let (actual, expected, wheel) = braked_on_target(Vec3::ZERO, target, Vec3::new(0.8, 0.0, 0.6));
    assert!((actual - expected).length() < 1.0e-6);
    near(
        wheel.longitudinal_force * DT,
        TEST_MASS * expected.z,
        2.0e-5,
    );
    near(wheel.lateral_force * DT, TEST_MASS * expected.x, 2.0e-5);
    assert!(expected.x > 0.1 && expected.z < -0.1);
}

#[test]
fn steered_rank_one_tangent_block_fully_brakes_the_free_axis() {
    for steer in [
        -1.57, -1.2, -0.55, -0.2, -0.0001, 0.0, 0.0001, 0.35, 0.55, 1.2, 1.57,
    ] {
        let mut w = zero_gravity();
        floor(&mut w);
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.69);
        body.locked_axes = LockedAxes3d::LOCK_LIN_X | LockedAxes3d::ROTATION_LOCKED;
        body.linear_velocity = Vec3::Z * 0.015625;
        let chassis = box_body(&mut w, body, Vec3::splat(0.125), TEST_MASS);
        let mut wheel = WheelDesc3d::new(Vec3::ZERO);
        wheel.steer = true;
        let mut desc = VehicleDesc3d::new(vec![wheel]);
        desc.steering = SteeringSettings::Direct { max_angle: 1.57 };
        let mut vehicle = VehicleController3d::register(&mut w, 1, chassis, desc).unwrap();

        vehicle
            .step(
                &mut w,
                DT,
                VehicleInput {
                    steer: steer / 1.57,
                    brake: 1.0,
                    ..Default::default()
                },
            )
            .unwrap();

        let v = velocity(&w, &vehicle);
        assert!(v.z.abs() < 1.0e-7, "steer={steer}, v={v:?}");
        assert_eq!(v.x, 0.0);
        let wheel = vehicle.wheel_state(&w, 0).unwrap();
        assert_eq!(wheel.angular_velocity, 0.0);
        assert!(wheel.longitudinal_force < 0.0);
    }
}

#[test]
fn passive_small_inertia_tire_stays_below_zero_slip_and_dissipates_energy() {
    let mut w = zero_gravity();
    floor(&mut w);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT);
    body.fixed_rotation = true;
    body.linear_velocity = Vec3::Z * 2.0;
    let mut desc = WheelDesc3d::new(Vec3::ZERO);
    desc.inertia = 1.0e-6;
    desc.suspension.preload = 50.0 / DT + (4200.0 + STIFFNESS * DT) * 50.0 / TEST_MASS;
    let mut vehicle = single_wheel(&mut w, body, desc);

    vehicle.step(&mut w, DT, VehicleInput::default()).unwrap();

    let wheel = vehicle.wheel_state(&w, 0).unwrap();
    let v = velocity(&w, &vehicle).z;
    assert!(wheel.angular_velocity > 0.0);
    assert!(wheel.angular_velocity * desc.radius <= v);
    assert!(wheel.longitudinal_slip.abs() < 1.0e-6);
    near(
        wheel.suspension_force * DT,
        spring_oracle(w.config().substeps, desc.suspension.preload, 0., 4200.),
        0.002,
    );
    let spin_energy = 0.5 * desc.inertia * wheel.angular_velocity * wheel.angular_velocity;
    assert!(0.5 * TEST_MASS * v * v + spin_energy <= 0.5 * TEST_MASS * 4.0);
    // The chassis delta is below one f32 ULP here. Recover it from the
    // integrated tire force to check dissipation in f64 as well.
    let mass = f64::from(TEST_MASS);
    let resolved = 2.0 + f64::from(wheel.longitudinal_force) * f64::from(DT) / mass;
    assert!(0.5 * mass * resolved * resolved + f64::from(spin_energy) < 0.5 * mass * 4.0);
}

#[test]
fn planar_chassis_keeps_load_for_drive_and_braking_with_vertical_axis_locked() {
    let mut w = zero_gravity();
    floor(&mut w);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.65);
    body.locked_axes = LockedAxes3d::LOCK_LIN_Y | LockedAxes3d::ROTATION_LOCKED;
    let mut vehicle = car(&mut w, body, settings(WheelProbeMode::Raycast));

    advance(
        &mut w,
        &mut vehicle,
        60,
        VehicleInput {
            throttle: 0.8,
            ..Default::default()
        },
    );
    assert!(velocity(&w, &vehicle).z > 2.0);
    assert!(vehicle.wheel_state(&w, 2).unwrap().suspension_force > 3000.0);
    assert!(vehicle.wheel_state(&w, 2).unwrap().longitudinal_force > 0.0);
    grip_is_bounded(&w, &vehicle);

    advance(
        &mut w,
        &mut vehicle,
        90,
        VehicleInput {
            brake: 1.0,
            ..Default::default()
        },
    );
    near(velocity(&w, &vehicle).z, 0.0, 1.0e-5);
    assert_eq!(position(&w, &vehicle).y, 0.65);
    grip_is_bounded(&w, &vehicle);
}

fn bump_crossing(initial_length: f32, initial_speed: f32, enters: bool) {
    let mut w = zero_gravity();
    floor(&mut w);
    let dt = 0.03125;
    let min_length = 0.125;
    let rest_length = 0.375;
    let spring = 16_384.0;
    let bump = 262_144.0;
    let damper = 1024.0;
    let mut wheel = WheelDesc3d::new(Vec3::ZERO);
    wheel.radius = 0.375;
    wheel.tire.friction = 0.0;
    wheel.suspension = SuspensionSettings {
        spring: SpringSettings::Rates {
            stiffness: spring,
            bump_damping: damper,
            rebound_damping: damper,
        },
        min_length,
        rest_length,
        bump_stop_compliance: 1.0 / bump,
        ..SuspensionSettings::default()
    };
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * (initial_length + wheel.radius));
    body.fixed_rotation = true;
    body.linear_velocity = Vec3::Y * initial_speed;
    let mut vehicle = single_wheel(&mut w, body, wheel);
    let mut expected_speed = initial_speed;
    let mut length = initial_length;
    let mut stopped = false;
    let h = dt / w.config().substeps as f32;
    for _ in 0..w.config().substeps {
        let velocity = (TEST_MASS * expected_speed + h * spring * (rest_length - length))
            / (TEST_MASS + h * damper + h * h * spring);
        let bound = min_f32(min_length - length, 0.) / h;
        stopped |= velocity < bound;
        // Below the limit the compliant stop and spring act in parallel.
        expected_speed = if length < min_length && length + h * velocity < min_length {
            (TEST_MASS * expected_speed
                + h * (spring * (rest_length - length) + bump * (min_length - length)))
                / (TEST_MASS + h * damper + h * h * (spring + bump))
        } else if length < min_length {
            velocity
        } else {
            baryx_foundation::math::max_f32(velocity, bound)
        };
        length += expected_speed * h;
    }
    assert_eq!(stopped, enters);
    vehicle.step(&mut w, dt, VehicleInput::default()).unwrap();

    near(velocity(&w, &vehicle).y, expected_speed, 3.0e-6);
    near(
        vehicle.wheel_state(&w, 0).unwrap().suspension_force,
        TEST_MASS * (expected_speed - initial_speed) / dt,
        0.03,
    );
}

#[test]
fn implicit_suspension_enters_bump_stop_in_the_same_step() {
    bump_crossing(0.15625, -4.0, true);
}

#[test]
fn implicit_suspension_exits_bump_stop_in_the_same_step() {
    bump_crossing(0.109375, 2.0, false);
}

#[test]
fn anti_roll_transfers_load_between_extended_suspensions_and_respects_the_floor() {
    for preload in [10_000.0, 2_000.0] {
        let mut w = zero_gravity();
        floor(&mut w);
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT);
        body.locked_axes = LockedAxes3d::LOCK_LIN_Y | LockedAxes3d::ROTATION_LOCKED;
        let wheels = [(-0.6, 0.45), (0.6, 0.50)].map(|(x, length)| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, length - 0.4, 0.0));
            wheel.suspension.preload = preload;
            wheel
        });
        let mut desc = VehicleDesc3d::new(wheels.into());
        desc.anti_roll_bars.push(AntiRollBarDesc {
            left: 0,
            right: 1,
            stiffness: 20_000.0,
        });
        let mut vehicle = car(&mut w, body, desc);

        vehicle
            .prepare_step(&mut w, DT, VehicleInput::default())
            .unwrap();

        let left = vehicle.wheel_state(&w, 0).unwrap();
        let right = vehicle.wheel_state(&w, 1).unwrap();
        assert!(left.grounded && right.grounded);
        assert_eq!([left.compression, right.compression], [0.0; 2]);
        near(left.suspension_length, 0.45, 1.0e-6);
        near(right.suspension_length, 0.50, 1.0e-6);
        let right_base = max_zero_f32(preload - STIFFNESS * 0.10);
        let transfer = 1000.0;
        near(
            left.suspension_force,
            preload - STIFFNESS * 0.05 + transfer,
            0.005,
        );
        near(
            right.suspension_force,
            max_zero_f32(right_base - transfer),
            0.005,
        );
    }
}

#[test]
fn sleeping_prepare_after_horizontal_teleport_round_trips_fresh_wheel_geometry() {
    let mut w = zero_gravity();
    let floor = floor(&mut w);
    let chassis = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT),
        Vec3::splat(0.125),
        TEST_MASS,
    );
    let mut car = VehicleController3d::register(
        &mut w,
        1,
        chassis,
        VehicleDesc3d::new(vec![WheelDesc3d::new(Vec3::ZERO)]),
    )
    .unwrap();
    car.prepare_step(&mut w, DT, Default::default()).unwrap();
    w.step(DT).unwrap();
    let old = car.wheel_state(&w, 0).unwrap();
    assert_eq!(old.contact_body, Some(floor));
    let pose = w.body_transform(chassis).unwrap();
    let shift = Vec3::X * 3.;
    w.set_body_transform(chassis, pose.p + shift, pose.q)
        .unwrap();
    w.set_body_sleeping(chassis, true).unwrap();
    car.prepare_step(&mut w, DT, Default::default()).unwrap();
    assert_eq!(w.is_body_awake(chassis), Some(false));
    let mut registry = CustomConstraintRegistry3d::new();
    car.register_codec(&mut registry).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state_with_registry(&mut bytes, &registry)
        .unwrap();
    let mut peer = World3d::new();
    peer.decode_binary_state_with_registry(&bytes, &registry)
        .unwrap();
    let id = peer.constraint_handle(car.constraint_id().raw()).unwrap();
    let mut rebound = VehicleController3d::rebind(&peer, id, Default::default()).unwrap();
    rebound
        .prepare_step(&mut peer, DT, Default::default())
        .unwrap();
    assert_eq!(peer.is_body_awake(chassis), Some(false));
    let wheel = rebound.wheel_state(&peer, 0).unwrap();
    assert_eq!(wheel.contact_body, Some(floor));
    assert_eq!(wheel.contact_point, old.contact_point + shift);
    let mut encoded = Vec::new();
    peer.encode_binary_state_with_registry(&mut encoded, &registry)
        .unwrap();
    assert_eq!(encoded, bytes);
}

#[test]
fn unloaded_wheel_rebinds_when_another_wheel_wakes_the_same_deck() {
    let mut w = zero_gravity();
    let deck = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(-Vec3::Y * 0.125),
        Vec3::new(2., 0.125, 2.),
        TEST_MASS,
    );
    w.set_body_sleeping(deck, true).unwrap();
    let chassis = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT),
        Vec3::splat(0.125),
        TEST_MASS,
    );
    let wheels = vec![
        WheelDesc3d::new(-Vec3::X),
        WheelDesc3d::new(Vec3::X - Vec3::Y * 0.1),
    ];
    let mut car =
        VehicleController3d::register(&mut w, 1, chassis, VehicleDesc3d::new(wheels)).unwrap();
    car.prepare_step(&mut w, DT, Default::default()).unwrap();
    assert_eq!(car.wheel_state(&w, 0).unwrap().contact_body, Some(deck));
    assert_eq!(car.wheel_state(&w, 0).unwrap().suspension_force, 0.);
    assert!(car.wheel_state(&w, 1).unwrap().suspension_force > 0.);
    assert_eq!(w.is_body_awake(deck), Some(true));
}

#[test]
fn zero_load_vehicle_never_wakes_a_sleeping_dynamic_platform() {
    let mut w = zero_gravity();
    let ground = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(-Vec3::Y * 0.125),
        Vec3::new(2.0, 0.125, 2.0),
        TEST_MASS,
    );
    for _ in 0..120 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.is_body_awake(ground), Some(false));
    let body = BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT);
    let mut vehicle = single_wheel(&mut w, body, WheelDesc3d::new(Vec3::ZERO));
    w.reserve_rollback_capacity(8, 8, 16, 0).unwrap();

    vehicle
        .prepare_step(&mut w, DT, Default::default())
        .unwrap();

    assert_eq!(w.is_body_awake(ground), Some(false));
    w.step(DT).unwrap();
    for _ in 0..5 {
        vehicle.step(&mut w, DT, VehicleInput::default()).unwrap();
        let wheel = vehicle.wheel_state(&w, 0).unwrap();
        assert_eq!(wheel.contact_body, Some(ground));
        assert_eq!(wheel.suspension_force, 0.0);
        assert_eq!(w.is_body_awake(ground), Some(false));
    }
}

fn sliding_platform(w: &mut World3d) -> ArticulationId {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    for index in 0..3 {
        let joint = if index == 0 {
            ArticulationJoint::Prismatic {
                axis: Vec3::Y,
                limits: None,
                drive: None,
            }
        } else {
            ArticulationJoint::Fixed
        };
        tree.add_link(
            index,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(if index == 0 { 0.5 } else { 0.25 }, Vec3::ZERO, Vec3::ONE),
            joint,
            JointState::default(),
        )
        .unwrap();
    }
    let tree = w.create_articulation(tree).unwrap();
    for (i, x) in [-1., 0., 1.].into_iter().enumerate() {
        let link = w.articulation_link(tree, i + 1).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.4, 0.1, 0.4)).unwrap(),
        ));
        shape.local_transform.p = Vec3::new(x, -0.1, 0.);
        w.attach_articulation_shape(link, shape).unwrap();
    }
    tree
}

#[test]
fn welded_wheel_supports_share_one_normal_impulse_and_replay() {
    for iterations in 0..=3 {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 1,
                extra_solver_iterations: iterations,
                ..Default::default()
            },
        )
        .unwrap();
        let tree = sliding_platform(&mut w);
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT);
        body.fixed_rotation = true;
        body.linear_velocity = -Vec3::Y;
        let chassis = box_body(&mut w, body, Vec3::splat(0.125), 1000.);
        let wheels = [-1., 0., 1.].map(|x| {
            let mut wheel = WheelDesc3d::new(Vec3::X * x);
            wheel.suspension.spring = SpringSettings::Rates {
                stiffness: 100.,
                bump_damping: 1e7,
                rebound_damping: 1e7,
            };
            wheel
        });
        let mut car =
            VehicleController3d::register(&mut w, 1, chassis, VehicleDesc3d::new(wheels.into()))
                .unwrap();
        car.prepare_step(&mut w, DT, Default::default()).unwrap();
        for i in 0..3 {
            let sid = car.wheel_state(&w, i).unwrap().shape_id.unwrap();
            assert_eq!(
                w.articulation_shape(sid).unwrap().0,
                w.articulation_link(tree, i + 1).unwrap()
            );
        }
        let mut snapshot = World3dSnapshot::default();
        w.capture_snapshot(&mut snapshot);
        let mut registry = CustomConstraintRegistry3d::new();
        car.register_codec(&mut registry).unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state_with_registry(&mut bytes, &registry)
            .unwrap();
        let mut peer = World3d::new();
        peer.decode_binary_state_with_registry(&bytes, &registry)
            .unwrap();
        let id = peer.constraint_handle(car.constraint_id().raw()).unwrap();
        let mut rebound = VehicleController3d::rebind(&peer, id, Default::default()).unwrap();
        rebound
            .prepare_step(&mut peer, DT, Default::default())
            .unwrap();
        let mut encoded = Vec::new();
        peer.encode_binary_state_with_registry(&mut encoded, &registry)
            .unwrap();
        assert_eq!(bytes, encoded);
        let run = |w: &mut World3d| {
            w.step(DT).unwrap();
            let speed = w
                .articulation_link_velocity(w.articulation_link(tree, 1).unwrap())
                .unwrap()
                .linear
                .y;
            assert!(
                (speed + 1000. / 1001.).abs() < 2e-5,
                "{iterations}: {speed}"
            );
            w.state_digest(DigestMode::ExactInternal).unwrap()
        };
        let expected = run(&mut w);
        assert_eq!(expected, run(&mut peer));
        w.restore_snapshot(&snapshot).unwrap();
        assert_eq!(expected, run(&mut w));
    }
}

#[test]
fn destroying_prepared_link_support_removes_suspension_impulse() {
    let mut w = zero_gravity();
    let tree = sliding_platform(&mut w);
    let mut car = single_wheel(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * 0.6),
        WheelDesc3d::new(Vec3::ZERO),
    );
    car.prepare_step(&mut w, DT, Default::default()).unwrap();
    let before = car.wheel_state(&w, 0).unwrap();
    assert!(before.grounded && before.compression > 0.);
    w.destroy_articulation(tree).unwrap();
    w.step(DT).unwrap();
    assert_eq!(velocity(&w, &car), Vec3::ZERO);
    let after = car.wheel_state(&w, 0).unwrap();
    assert!(!after.grounded && after.contact_body.is_none() && after.shape_id.is_none());
    assert_eq!(after.suspension_force, 0.);
}

fn light_deck(sleeping: bool) -> (World3d, BodyId) {
    let mut w = zero_gravity();
    let mut body = BodyDesc3d::dynamic_at(-Vec3::Y * 0.125);
    body.fixed_rotation = true;
    let deck = box_body(&mut w, body, Vec3::new(2., 0.125, 2.), 16.);
    if sleeping {
        w.set_body_sleeping(deck, true).unwrap();
    }
    (w, deck)
}

fn deck_vehicle(
    w: &mut World3d,
    order: u32,
    x: f32,
    load: f32,
    threshold: f32,
) -> VehicleController3d {
    let chassis = box_body(
        w,
        BodyDesc3d::dynamic_at(Vec3::new(x, REST_HEIGHT, 0.)),
        Vec3::splat(0.125),
        TEST_MASS,
    );
    let mut wheel = WheelDesc3d::new(Vec3::ZERO);
    wheel.suspension.preload = load;
    let mut desc = VehicleDesc3d::new(vec![wheel]);
    desc.rubble_mass_ratio_threshold = threshold;
    VehicleController3d::register(w, order, chassis, desc).unwrap()
}

fn replay_prepared_tick(w: &mut World3d, cars: &[&VehicleController3d]) {
    let mut registry = CustomConstraintRegistry3d::new();
    cars[0].register_codec(&mut registry).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state_with_registry(&mut bytes, &registry)
        .unwrap();
    let mut peer = World3d::new();
    peer.decode_binary_state_with_registry(&bytes, &registry)
        .unwrap();
    for car in cars {
        let id = peer.constraint_handle(car.constraint_id().raw()).unwrap();
        let mut rebound = VehicleController3d::rebind(&peer, id, Default::default()).unwrap();
        rebound
            .prepare_step(&mut peer, DT, Default::default())
            .unwrap();
    }
    let mut rebound = Vec::new();
    peer.encode_binary_state_with_registry(&mut rebound, &registry)
        .unwrap();
    assert_eq!(bytes, rebound);
    w.step(DT).unwrap();
    peer.step(DT).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        peer.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

struct DownwardImpulse {
    after_collide: bool,
}
impl VehicleStepHooks for DownwardImpulse {
    fn post_collide(&mut self, ctx: &mut VehicleHookContext<'_>) {
        if self.after_collide {
            ctx.add_chassis_impulse(-Vec3::Y * TEST_MASS);
        }
    }
    fn post_step(&mut self, ctx: &mut VehicleHookContext<'_>) {
        if !self.after_collide {
            ctx.add_chassis_impulse(-Vec3::Y * TEST_MASS);
        }
    }
}

fn hook_deck_response(after_collide: bool, sleeping: bool, threshold: f32) -> (f32, f32) {
    let (mut w, deck) = light_deck(sleeping);
    let mut car = deck_vehicle(&mut w, 1, 0., 0., threshold);
    car.prepare_step_with_hooks(
        &mut w,
        DT,
        Default::default(),
        &mut DownwardImpulse { after_collide },
    )
    .unwrap();
    replay_prepared_tick(&mut w, &[&car]);
    let deck_speed = w.body_velocity(deck).unwrap().0.y;
    let chassis_speed = w.body_velocity(car.chassis()).unwrap().0.y;
    assert!(deck_speed < 0. && chassis_speed > -1.);
    near(deck_speed * 16., -(chassis_speed + 1.) * TEST_MASS, 0.001);
    (deck_speed, chassis_speed)
}

#[test]
fn post_step_impulse_replays_with_dynamic_deck_reaction() {
    assert_eq!(
        hook_deck_response(false, true, 4.),
        hook_deck_response(false, false, 4.)
    );
}

#[test]
fn post_collide_wake_preserves_light_deck_attenuation() {
    let response = hook_deck_response(true, true, 4.);
    assert_eq!(response, hook_deck_response(true, false, 4.));
    assert_ne!(response, hook_deck_response(true, true, 0.));
}

#[test]
fn unloaded_vehicle_couples_when_a_second_vehicle_wakes_the_deck() {
    let run = |sleeping, threshold| {
        let (mut w, deck) = light_deck(sleeping);
        let mut a = deck_vehicle(&mut w, 1, -1., 0., threshold);
        let mut b = deck_vehicle(&mut w, 2, 1., 64., 0.);
        // A force changes velocity during integration, leaving the probe unloaded.
        w.apply_force(a.chassis(), -Vec3::Y * (TEST_MASS / DT))
            .unwrap();
        a.prepare_step(&mut w, DT, Default::default()).unwrap();
        assert_eq!(a.wheel_state(&w, 0).unwrap().suspension_force, 0.);
        assert_eq!(w.is_body_awake(deck), Some(!sleeping));
        b.prepare_step(&mut w, DT, Default::default()).unwrap();
        assert_eq!(w.is_body_awake(deck), Some(true));
        replay_prepared_tick(&mut w, &[&a, &b]);
        let forces = [a, b].map(|car| car.wheel_state(&w, 0).unwrap().suspension_force);
        let speed = w.body_velocity(deck).unwrap().0.y;
        assert!(forces[0] > 0. && speed < 0.);
        near(-speed * 16., (forces[0] + forces[1]) * DT, 0.001);
        (speed, forces)
    };
    let response = run(true, 4.);
    assert_eq!(response, run(false, 4.));
    assert_ne!(response, run(true, 0.));
}

#[test]
fn fully_locked_sleeping_deck_detaches_without_phantom_load() {
    for destroy in [true, false] {
        let (mut w, deck) = light_deck(false);
        w.set_body_locked_axes(
            deck,
            LockedAxes3d::TRANSLATION_LOCKED | LockedAxes3d::ROTATION_LOCKED,
        )
        .unwrap();
        w.set_body_sleeping(deck, true).unwrap();
        let mut car = deck_vehicle(&mut w, 1, 0., 0., 0.);
        car.prepare_step(&mut w, DT, Default::default()).unwrap();
        assert_eq!(w.is_body_awake(deck), Some(false));
        assert!(car.wheel_state(&w, 0).unwrap().grounded);
        if destroy {
            w.destroy_body(deck).unwrap();
        } else {
            w.set_body_enabled(deck, false).unwrap();
        }
        w.apply_force(car.chassis(), -Vec3::Y * (TEST_MASS / DT))
            .unwrap();
        w.step(DT).unwrap();
        let after = car.wheel_state(&w, 0).unwrap();
        assert!(
            !after.grounded && after.contact_body.is_none() && after.suspension_force == 0.,
            "destroy={destroy}: expected detached wheel, got {after:?}"
        );
        near(w.body_velocity(car.chassis()).unwrap().0.y, -1.0, 1e-4);
    }
}

#[test]
fn destroyed_or_disabled_passive_support_detaches_without_phantom_load() {
    for destroy in [true, false] {
        let (mut w, deck) = light_deck(true);
        let mut car = deck_vehicle(&mut w, 1, 0., 0., 0.);
        car.prepare_step(&mut w, DT, Default::default()).unwrap();
        assert_eq!(w.is_body_awake(deck), Some(false));
        assert!(car.wheel_state(&w, 0).unwrap().grounded);
        if destroy {
            w.destroy_body(deck).unwrap();
        } else {
            w.set_body_enabled(deck, false).unwrap();
        }
        w.apply_force(car.chassis(), -Vec3::Y * (TEST_MASS / DT))
            .unwrap();
        w.step(DT).unwrap();
        let after = car.wheel_state(&w, 0).unwrap();
        assert!(
            !after.grounded && after.contact_body.is_none() && after.suspension_force == 0.,
            "destroy={destroy}: expected detached wheel, got {after:?}"
        );
        near(w.body_velocity(car.chassis()).unwrap().0.y, -1.0, 1e-4);
    }
}

#[test]
fn post_step_lateral_impulse_updates_tire_speed_parameters() {
    struct LateralImpulse(f32);
    impl VehicleStepHooks for LateralImpulse {
        fn post_step(&mut self, ctx: &mut VehicleHookContext<'_>) {
            ctx.add_chassis_impulse(Vec3::X * (TEST_MASS * self.0));
        }
    }

    let run = |use_post_step: bool, custom: bool| {
        let mut w = zero_gravity();
        let _floor = box_body(
            &mut w,
            BodyDesc3d::static_at(-Vec3::Y * 0.125),
            Vec3::new(4., 0.125, 4.),
            TEST_MASS,
        );
        let chassis = box_body(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * REST_HEIGHT),
            Vec3::splat(0.125),
            TEST_MASS,
        );
        let mut wheel = WheelDesc3d::new(Vec3::ZERO);
        wheel.suspension.preload = 200.;
        let mut desc = VehicleDesc3d::new(vec![wheel]);
        if custom {
            desc.aero.drag_coefficient = 1.;
        }
        let mut car = VehicleController3d::register(&mut w, 1, chassis, desc).unwrap();
        if custom {
            car.set_tire_force_callback(Some(std::sync::Arc::new(|input: &TireForceInput| {
                TireForceOutput {
                    aligning_torque: input.lateral_slip,
                    ..Default::default()
                }
            })));
        }
        if !use_post_step {
            w.apply_impulse(chassis, Vec3::X * (TEST_MASS * 2.0))
                .unwrap();
            car.prepare_step(&mut w, DT, Default::default()).unwrap();
        } else {
            car.prepare_step_with_hooks(&mut w, DT, Default::default(), &mut LateralImpulse(2.0))
                .unwrap();
        }
        if custom {
            w.step(DT).unwrap();
        } else {
            replay_prepared_tick(&mut w, &[&car]);
        }
        let torque = car.wheel_state(&w, 0).unwrap().aligning_torque;
        if custom {
            assert_ne!(torque, 0.);
        }
        (w.body_velocity(chassis).unwrap(), torque)
    };
    for custom in [false, true] {
        assert_eq!(run(false, custom), run(true, custom));
    }
}

#[test]
fn spin_is_exported_once_at_the_host_final_substep() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 7,
            ..Default::default()
        },
    )
    .unwrap();
    let mut car = single_wheel(&mut w, BodyDesc3d::default(), WheelDesc3d::new(Vec3::ZERO));
    let pose = w.body_transform(car.chassis()).unwrap();
    let correction = WheelCorrection3d {
        angular_velocity: 2.,
        ..Default::default()
    };
    car.reconcile_state(
        &mut w,
        pose,
        Vec3::ZERO,
        Vec3::ZERO,
        &[correction],
        Default::default(),
    )
    .unwrap();
    car.prepare_step(&mut w, DT, Default::default()).unwrap();
    // Deliberately skew the host clock to distinguish the final index from elapsed time.
    w.step(DT * 0.5).unwrap();
    let sample = car.wheel_state(&w, 0).unwrap();
    assert!(sample.angular_velocity > 0.);
    assert_eq!(sample.spin_angle, sample.angular_velocity * DT);
}

fn rebind_prepared_vehicle(
    world: &World3d,
    car: &VehicleController3d,
    callbacks: VehicleCallbacks3d,
) -> (World3d, VehicleController3d) {
    let mut registry = CustomConstraintRegistry3d::new();
    car.register_codec(&mut registry).unwrap();
    let mut bytes = Vec::new();
    world
        .encode_binary_state_with_registry(&mut bytes, &registry)
        .unwrap();
    let mut peer = World3d::new();
    peer.decode_binary_state_with_registry(&bytes, &registry)
        .unwrap();
    let id = peer.constraint_handle(car.constraint_id().raw()).unwrap();
    let mut joined = VehicleController3d::rebind(&peer, id, callbacks).unwrap();
    joined
        .prepare_step(&mut peer, DT, Default::default())
        .unwrap();
    (peer, joined)
}

#[test]
fn prepared_wheel_detaches_on_hot_join_after_deck_removal_or_disable() {
    for destroy in [false, true] {
        let (mut world, deck) = light_deck(false);
        let mut car = deck_vehicle(&mut world, 1, 0., 200., 0.);
        car.prepare_step(
            &mut world,
            DT,
            VehicleInput {
                brake: 0.6,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(car.wheel_state(&world, 0).unwrap().contact_body, Some(deck));
        if destroy {
            world.destroy_body(deck).unwrap();
        } else {
            world.set_body_enabled(deck, false).unwrap();
        }
        let (mut peer, joined) = rebind_prepared_vehicle(&world, &car, Default::default());
        assert!(!joined.wheel_state(&peer, 0).unwrap().grounded);
        world.step(DT).unwrap();
        peer.step(DT).unwrap();
        assert_eq!(
            car.wheel_state(&world, 0).unwrap(),
            joined.wheel_state(&peer, 0).unwrap()
        );
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            peer.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[test]
fn prepared_tire_speeds_survive_external_chassis_impulses_and_hot_join() {
    for initial in [Vec3::ZERO, Vec3::new(1., 0., -3.)] {
        let (mut world, _) = light_deck(false);
        let mut car = deck_vehicle(&mut world, 1, 0., 200., 0.);
        let callback = std::sync::Arc::new(|input: &TireForceInput| TireForceOutput {
            aligning_torque: input.lateral_slip + input.longitudinal_slip,
            ..Default::default()
        });
        car.set_tire_force_callback(Some(callback.clone()));
        world
            .set_body_linear_velocity(car.chassis(), initial)
            .unwrap();
        car.prepare_step(&mut world, DT, Default::default())
            .unwrap();
        assert!(car.wheel_state(&world, 0).unwrap().grounded);
        world
            .apply_impulse(car.chassis(), Vec3::X * (TEST_MASS * 2.))
            .unwrap();
        let (mut peer, joined) = rebind_prepared_vehicle(
            &world,
            &car,
            VehicleCallbacks3d {
                tire_force_callback: Some(callback),
                ..Default::default()
            },
        );
        world.step(DT).unwrap();
        peer.step(DT).unwrap();
        let wheel = car.wheel_state(&world, 0).unwrap();
        assert_eq!(wheel.aligning_torque == 0., initial == Vec3::ZERO);
        assert_eq!(wheel, joined.wheel_state(&peer, 0).unwrap());
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            peer.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}
