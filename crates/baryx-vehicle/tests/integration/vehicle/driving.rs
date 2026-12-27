use baryx_foundation::math::max_f32;

use super::*;

#[test]
fn accelerates_and_turns_under_the_combined_grip_budget() {
    let mut w = world();
    floor(&mut w);
    let mut car = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
        settings(WheelProbeMode::Raycast),
    );
    advance(
        &mut w,
        &mut car,
        85,
        VehicleInput {
            throttle: 1.0,
            ..Default::default()
        },
    );
    assert!(velocity(&w, &car).z > 3.5);
    assert!(position(&w, &car).z > 2.5);
    let mut combined = false;
    for _ in 0..45 {
        car.step(
            &mut w,
            DT,
            VehicleInput {
                throttle: 0.9,
                steer: 0.55,
                ..Default::default()
            },
        )
        .unwrap();
        grip_is_bounded(&w, &car);
        let rear = car.wheel_state(&w, 2).unwrap();
        combined |= rear.longitudinal_force.abs() > 100.0 && rear.lateral_force.abs() > 100.0;
    }
    let pose = w.body_transform(car.chassis()).unwrap();
    assert!(pose.q.rotate(Vec3::Z).x > 0.12);
    assert!(position(&w, &car).x > 0.25);
    assert!(combined);
    assert!(
        car.wheel_state(&w, 1).unwrap().steer_angle > car.wheel_state(&w, 0).unwrap().steer_angle
    );
}

#[test]
fn service_brakes_hold_a_stopped_car_on_a_grade() {
    let mut w = world();
    let slope = Quat::from_axis_angle(Vec3::X, 0.18);
    let mut ground = BodyDesc3d::static_at(slope.rotate(-Vec3::Y * 0.5));
    ground.rotation = slope;
    box_body(&mut w, ground, Vec3::new(40.0, 0.5, 40.0), 0.0);

    let mut chassis = BodyDesc3d::dynamic_at(slope.rotate(Vec3::Y * RIDE - Vec3::Z * 4.0));
    chassis.rotation = slope;
    chassis.linear_velocity = slope.rotate(Vec3::Z * 5.0);
    let mut car = car(&mut w, chassis, settings(WheelProbeMode::Raycast));
    let brakes = VehicleInput {
        brake: 1.0,
        handbrake: 1.0,
        ..Default::default()
    };
    advance(&mut w, &mut car, 180, brakes);
    assert!(
        velocity(&w, &car).length() < 8.0e-5,
        "{:?}",
        velocity(&w, &car)
    );
    let stopped = position(&w, &car);
    for _ in 0..200 {
        car.step(&mut w, DT, brakes).unwrap();
        grip_is_bounded(&w, &car);
        assert!((position(&w, &car) - stopped).length() < 8.0e-5);
        for i in 0..4 {
            assert_eq!(car.wheel_state(&w, i).unwrap().angular_velocity, 0.0);
        }
    }
}

#[test]
fn anti_roll_bars_reduce_body_roll_in_the_same_maneuver() {
    let maneuver = |stiffness| {
        let mut w = world();
        floor(&mut w);
        let mut desc = settings(WheelProbeMode::Raycast);
        if stiffness > 0.0 {
            desc.anti_roll_bars.extend([
                AntiRollBarDesc {
                    left: 0,
                    right: 1,
                    stiffness,
                },
                AntiRollBarDesc {
                    left: 2,
                    right: 3,
                    stiffness,
                },
            ]);
        }
        let mut chassis = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
        chassis.linear_velocity = Vec3::Z * 9.0;
        let mut car = car(&mut w, chassis, desc);
        let mut roll = 0.0_f32;
        for _ in 0..100 {
            car.step(
                &mut w,
                DT,
                VehicleInput {
                    steer: 0.24,
                    ..Default::default()
                },
            )
            .unwrap();
            let q = w.body_transform(car.chassis()).unwrap().q;
            roll = max_f32(roll, q.rotate(Vec3::X).y.abs());
        }
        let q = w.body_transform(car.chassis()).unwrap().q;
        assert!(q.rotate(Vec3::Z).x > 0.1);
        roll
    };
    let free = maneuver(0.0);
    let coupled = maneuver(28_000.0);
    assert!(
        free > 0.015 && coupled < 0.8 * free,
        "free {free}, coupled {coupled}"
    );
}

#[test]
fn hard_landings_compress_the_bump_stops_and_recover_ride_height() {
    for mode in MODES {
        let mut w = world();
        floor(&mut w);
        let mut chassis = BodyDesc3d::dynamic_at(Vec3::Y * 1.8);
        chassis.linear_velocity = -Vec3::Y * 7.0;
        let mut car = car(&mut w, chassis, settings(mode));
        let suspension = car.descriptor().wheels[0].suspension;
        let mut hit_bump_stop = false;
        for _ in 0..210 {
            car.step(&mut w, DT, VehicleInput::default()).unwrap();
            let wheel = car.wheel_state(&w, 0).unwrap();
            hit_bump_stop |= wheel.grounded
                && wheel.suspension_length <= suspension.min_length + 1e-4
                || wheel.bump_impulse > 0.;
            assert!(position(&w, &car).y > 0.2, "{mode:?}");
            assert!(velocity(&w, &car).y < 3.0, "{mode:?}");
        }
        assert!(hit_bump_stop, "{mode:?}");
        near(position(&w, &car).y, RIDE, 5.0e-5);
        assert!(velocity(&w, &car).length() < 3.0e-5, "{mode:?}");
    }
}

#[test]
fn crosses_a_suspended_dynamic_bridge_and_depresses_the_deck() {
    let mut w = world();
    for z in [-8.0, 8.0] {
        box_body(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(0.0, -0.5, z)),
            Vec3::new(5.0, 0.5, 5.0),
            0.0,
        );
    }
    let anchor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.1))
        .unwrap();
    let mut deck_body = BodyDesc3d::dynamic_at(-Vec3::Y * 0.1);
    deck_body.gravity_scale = 0.0;
    deck_body.enable_sleep = false;
    let deck = box_body(&mut w, deck_body, Vec3::new(3.0, 0.1, 2.98), 800.0);
    let mut suspension = JointDesc3d::fixed(anchor, deck, JointFrame3d::default());
    suspension.hertz = 4.0;
    suspension.zeta = 1.5;
    w.create_joint(suspension).unwrap();

    let mut body = BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE, -7.0));
    body.linear_velocity = Vec3::Z * 4.0;
    let mut car = car(&mut w, body, settings(WheelProbeMode::SphereCast));
    let mut depressed = 0.0_f32;
    let mut load = 0.0_f32;
    for _ in 0..215 {
        car.step(
            &mut w,
            DT,
            VehicleInput {
                throttle: 0.24,
                ..Default::default()
            },
        )
        .unwrap();
        depressed = max_f32(depressed, -0.1 - w.body_transform(deck).unwrap().p.y);
        for index in 0..4 {
            let wheel = car.wheel_state(&w, index).unwrap();
            if wheel.contact_body == Some(deck) {
                load = max_f32(load, wheel.suspension_force);
            }
        }
        assert!(position(&w, &car).y > 0.35);
        if position(&w, &car).z > 6.0 {
            break;
        }
    }
    assert!(position(&w, &car).z > 5.0);
    assert!(
        load > 2000.0 && depressed > 0.005,
        "load {load}, displacement {depressed}"
    );
}

#[test]
fn free_plank_receives_equal_and_opposite_patch_momentum() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let plank_mass = 600.0;
    let plank = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(-Vec3::Y * 0.1),
        Vec3::new(6.0, 0.1, 5.0),
        plank_mass,
    );
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.55);
    body.linear_velocity = Vec3::new(0.8, -0.5, 2.0);
    let momentum = body.linear_velocity * MASS;
    let mut car = car(&mut w, body, settings(WheelProbeMode::Raycast));
    car.step(
        &mut w,
        DT,
        VehicleInput {
            brake: 0.5,
            steer: 0.2,
            ..Default::default()
        },
    )
    .unwrap();
    let reaction = w.body_velocity(plank).unwrap().0 * plank_mass;
    assert!(
        reaction.y < -10.0 && reaction.z > 1.0 && reaction.x.abs() > 1.0,
        "{reaction:?}"
    );
    assert!((velocity(&w, &car) * MASS + reaction - momentum).length() < 0.003);
}

#[test]
fn rolls_over_irregular_heightfield_and_a_low_curb_in_every_mode() {
    for mode in MODES {
        let mut w = world();
        terrain(&mut w, Vec3::new(-7.0, 0.0, -7.0), 34, |z| match z {
            8 => 0.045,
            9 => -0.02,
            10 => 0.05,
            20 => 0.04,
            _ => 0.0,
        });
        let curb = box_body(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(0.0, 0.04, 7.0)),
            Vec3::new(3.0, 0.04, 0.5),
            0.0,
        );
        let mut body = BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE, -4.0));
        body.linear_velocity = Vec3::Z * 3.0;
        let mut car = car(&mut w, body, settings(mode));
        let mut curb_hit = false;
        for _ in 0..275 {
            car.step(
                &mut w,
                DT,
                VehicleInput {
                    throttle: 0.24,
                    ..Default::default()
                },
            )
            .unwrap();
            let p = position(&w, &car);
            let v = velocity(&w, &car);
            assert!(
                p.y > 0.48 && p.y < 0.89 && v.y.abs() < 2.0 && v.z > 1.5,
                "{mode:?}: {p:?}, {v:?}"
            );
            curb_hit |= (0..4).any(|i| car.wheel_state(&w, i).unwrap().contact_body == Some(curb));
            if p.z > 13.0 {
                break;
            }
        }
        assert!(position(&w, &car).z > 12.0 && curb_hit, "{mode:?}");
        assert!(
            position(&w, &car).x.abs() < 0.25,
            "{mode:?}: {:?}",
            position(&w, &car)
        );
    }
}

#[test]
fn service_brakes_cancel_pending_lateral_force() {
    let mut w = world();
    floor(&mut w);
    let mut chassis = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
    // Isolate static friction from suspension roll during damped substeps.
    chassis.fixed_rotation = true;
    chassis.linear_damping = 0.4;
    let mut car = car(&mut w, chassis, settings(WheelProbeMode::Raycast));
    let brakes = VehicleInput {
        brake: 1.,
        handbrake: 1.,
        ..Default::default()
    };
    advance(&mut w, &mut car, 120, brakes);
    let start = position(&w, &car);
    for _ in 0..120 {
        w.apply_force(car.chassis(), Vec3::X * 1000.).unwrap();
        car.step(&mut w, DT, brakes).unwrap();
        grip_is_bounded(&w, &car);
        assert!((position(&w, &car).x - start.x).abs() < 1e-5);
        assert!(
            velocity(&w, &car).x.abs() < 1e-5,
            "{:?}",
            velocity(&w, &car)
        );
    }
}

#[test]
fn free_motion_includes_torque_damping_and_prior_impulse_once() {
    let mut w = world();
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.linear_damping = 1.5;
    d.angular_damping = 2.;
    let id = box_body(&mut w, d, Vec3::new(0.7, 0.5, 1.), 10.);
    w.apply_force(id, Vec3::X * 1000.).unwrap();
    w.apply_torque(id, Vec3::new(3., 20., 15.)).unwrap();
    w.apply_impulse(id, Vec3::Z * 10.).unwrap();
    let predicted = w.try_free_velocity_at_point(id, Vec3::X, DT).unwrap();
    w.step(DT).unwrap();
    let (v, spin) = w.body_velocity(id).unwrap();
    assert_eq!(predicted, v + spin.cross(Vec3::X));
}
