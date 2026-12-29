//! Physical invariants measured through the public controller and host APIs.
use baryx_3d::*;
use baryx_foundation::math::{atan2, max_f32, sin_cos};
use baryx_vehicle::*;
use std::sync::Arc;

const DT: f32 = 1. / 60.;
const MASS: f32 = 1400.;
const G: f32 = 9.81;
const R: f32 = 0.35;
const RIDE: f32 = R + 0.4 - MASS * G / (4. * 32000.);
const BANK: f32 = std::f32::consts::PI / 12.;
const MODES: [WheelProbeMode; 3] = [
    WheelProbeMode::Raycast,
    WheelProbeMode::SphereCast,
    WheelProbeMode::CylinderCast,
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rig {
    Car(WheelProbeMode),
    Bike,
    Tank,
}

#[track_caller]
fn near(a: f32, b: f32, epsilon: f32) {
    assert!((a - b).abs() < epsilon, "{a} vs {b}, tolerance {epsilon}");
}
fn block(w: &mut World3d, body: BodyDesc3d, half: Vec3, mass: f32) -> BodyId {
    let id = w.create_body(body).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
    shape.friction = 1.;
    if mass > 0. {
        shape.density = mass / (8. * half.x * half.y * half.z);
    }
    w.attach_shape(id, shape).unwrap();
    id
}
fn road(origin: Vec3, q: Quat, gravity: Vec3) -> World3d {
    let mut w = World3d::try_with_config(gravity, Default::default()).unwrap();
    let mut body = BodyDesc3d::static_at(origin - q.rotate(Vec3::Y) * 0.25);
    body.rotation = q;
    block(&mut w, body, Vec3::new(80., 0.25, 80.), 0.);
    w
}
fn flat() -> World3d {
    road(Vec3::ZERO, Quat::IDENTITY, -Vec3::Y * G)
}
fn body_at(height: f32) -> BodyDesc3d {
    let mut b = BodyDesc3d::dynamic_at(Vec3::Y * height);
    b.enable_sleep = false;
    b
}
fn chassis(w: &mut World3d, b: BodyDesc3d) -> BodyId {
    block(w, b, Vec3::new(0.8, 0.18, 1.45), MASS)
}
fn car_desc() -> VehicleDesc3d {
    let wheels = [(-0.8, 1.25), (0.8, 1.25), (-0.8, -1.25), (0.8, -1.25)].map(|(x, z)| {
        let mut d = WheelDesc3d::new(Vec3::new(x, 0., z));
        d.steer = z > 0.;
        if z < 0. {
            d.handbrake_torque = 2200.;
        }
        d
    });
    let mut desc = VehicleDesc3d::new(wheels.into());
    desc.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::Open,
        torque_share: 1.,
    });
    desc
}
fn car(w: &mut World3d, b: BodyDesc3d, d: VehicleDesc3d) -> VehicleController3d {
    let id = chassis(w, b);
    VehicleController3d::register(w, 1, id, d).unwrap()
}
fn rolling(w: &mut World3d, c: &mut VehicleController3d, v: Vec3) {
    let pose = w.body_transform(c.chassis()).unwrap();
    let wheel = WheelCorrection3d {
        angular_velocity: v.z / R,
        ..Default::default()
    };
    c.reconcile_state(
        w,
        pose,
        v,
        Vec3::ZERO,
        &[wheel; 32][..c.descriptor().wheels.len()],
        Default::default(),
    )
    .unwrap();
}
fn bike(w: &mut World3d, b: BodyDesc3d) -> MotorcycleController3d {
    let id = block(w, b, Vec3::new(0.28, 0.26, 0.9), 210.);
    MotorcycleController3d::register(w, 1, id, Default::default()).unwrap()
}
fn tank(w: &mut World3d, b: BodyDesc3d) -> TrackedVehicleController3d {
    let id = block(w, b, Vec3::new(1., 0.3, 1.6), 2800.);
    TrackedVehicleController3d::register(w, 1, id, Default::default()).unwrap()
}
fn velocity(w: &World3d, id: BodyId) -> Vec3 {
    w.body_velocity(id).unwrap().0
}
fn position(w: &World3d, id: BodyId) -> Vec3 {
    w.body_transform(id).unwrap().p
}

#[test]
fn bump_stop_compliance_matches_hookes_law_and_dt_invariance() {
    let forces = [DT, DT / 2.].map(|dt| {
        // Balance the independent Hooke loads to keep depth fixed during the sample.
        let depth = 0.05;
        let spring = 32000. * (0.4 - 0.12 + depth);
        let mut w = road(
            Vec3::ZERO,
            Quat::IDENTITY,
            -Vec3::Y * ((spring + 7000.) / 350.),
        );
        let mut d = car_desc();
        for wheel in &mut d.wheels {
            wheel.suspension.bump_stop_compliance = 1. / 140000.;
        }
        let mut c = car(&mut w, body_at(R + 0.12 - depth), d);
        c.step(&mut w, dt, Default::default()).unwrap();
        let mut sum = 0.;
        for i in 0..4 {
            let s = c.wheel_state(&w, i).unwrap();
            let f = s.bump_impulse / dt;
            near(f, 7000., 350.);
            near(s.suspension_force, spring + 7000., 350.);
            sum += f;
        }
        near(velocity(&w, c.chassis()).y, 0., 0.005);
        sum / 4.
    });
    near(forces[0], forces[1], 140.);
}

#[test]
fn droop_zone_touchdown_preserves_bump_damping() {
    let mut w = flat();
    let mut b = body_at(R + 0.54);
    b.linear_velocity = -Vec3::Y;
    let mut c = car(&mut w, b, car_desc());
    c.step(&mut w, DT, Default::default()).unwrap();
    for i in 0..4 {
        let s = c.wheel_state(&w, i).unwrap();
        near(s.suspension_length, 0.54, 1e-5);
        assert!(s.suspension_force > 2000., "{s:?}");
    }
}

#[test]
fn motorcycle_reverse_turn_leans_inward_and_bank_zero_speed_continuity() {
    let mut w = flat();
    let mut b = body_at(0.718);
    b.linear_velocity = -Vec3::Z * 5.;
    let mut c = bike(&mut w, b);
    for _ in 0..60 {
        c.step(
            &mut w,
            DT,
            MotorcycleInput3d {
                steer: 0.35,
                ..Default::default()
            },
        )
        .unwrap();
    }
    let t = c.telemetry(&w).unwrap();
    assert!(t.lean_angle > 0.05 && t.balance_active, "{t:?}");
    let q = Quat::from_axis_angle(Vec3::Z, std::f32::consts::PI / 18.);
    let mut w = road(Vec3::ZERO, q, -Vec3::Y * G);
    let mut b = body_at(0.718);
    b.linear_velocity = Vec3::Z * 0.2;
    let mut c = bike(&mut w, b);
    // Low grip leaves a measurable bank component in the contact resultant.
    let mut targets = [0.; 2];
    for (i, v) in [0.2, -0.2].into_iter().enumerate() {
        w.set_body_velocity(c.chassis(), Vec3::Z * v, Vec3::ZERO)
            .unwrap();
        c.step_with_hooks(
            &mut w,
            DT,
            Default::default(),
            |_| {},
            |_, g| g.fill([1., 0.]),
            |_| {},
        )
        .unwrap();
        if i == 0 {
            c.step_with_hooks(
                &mut w,
                DT,
                Default::default(),
                |_| {},
                |_, g| g.fill([1., 0.]),
                |_| {},
            )
            .unwrap();
        }
        targets[i] = c.telemetry(&w).unwrap().target_lean_angle;
    }
    assert!(targets[0].abs() > 0.03);
    near(targets[0], targets[1], 0.02);
}

#[test]
fn pacejka_closed_loop_acceleration_under_lateral_drift_and_15deg_slope_hold() {
    // Seed a known 10% tread overspeed for a single tick so that an initially
    // large lateral stop impulse cannot be hidden by later closed-loop recovery.
    let [pure, combined] = [0., 0.05].map(|lat| {
        let mut w = flat();
        let mut c = car(&mut w, body_at(RIDE), car_desc());
        rolling(&mut w, &mut c, Vec3::Z * 11.);
        w.set_body_velocity(c.chassis(), Vec3::new(lat, 0., 10.), Vec3::ZERO)
            .unwrap();
        c.set_tire_force_callback(Some(Arc::new(PacejkaTireParams::default())));
        c.step(
            &mut w,
            DT,
            VehicleInput {
                // Isolate the contact response from spinning up the idle engine.
                gear: Some(Gear::Neutral),
                ..Default::default()
            },
        )
        .unwrap();
        velocity(&w, c.chassis()).z - 10.
    });
    assert!(
        pure > 0.01 && combined >= 0.9 * pure,
        "{pure} vs {combined}"
    );
    let [straight, drift] = [0., 0.05].map(|lat| {
        let mut w = flat();
        let mut c = car(&mut w, body_at(RIDE), car_desc());
        rolling(&mut w, &mut c, Vec3::new(lat, 0., 10.));
        c.set_tire_force_callback(Some(Arc::new(PacejkaTireParams::default())));
        for _ in 0..60 {
            c.step(
                &mut w,
                DT,
                VehicleInput {
                    throttle: 1.,
                    ..Default::default()
                },
            )
            .unwrap();
        }
        velocity(&w, c.chassis()).z - 10.
    });
    assert!(
        straight > 0.5 && drift >= 0.9 * straight,
        "{straight} vs {drift}"
    );
    let q = Quat::from_axis_angle(Vec3::X, BANK);
    let mut w = road(Vec3::ZERO, q, -Vec3::Y * G);
    let mut b = BodyDesc3d::dynamic_at(q.rotate(Vec3::Y) * RIDE);
    b.rotation = q;
    b.enable_sleep = false;
    let mut c = car(&mut w, b, car_desc());
    c.set_tire_force_callback(Some(Arc::new(PacejkaTireParams::default())));
    let input = VehicleInput {
        handbrake: 1.,
        ..Default::default()
    };
    // Allow the pitch change from transferring weight onto the downhill axle.
    for _ in 0..120 {
        c.step(&mut w, DT, input).unwrap();
    }
    let start = position(&w, c.chassis());
    near(start.dot(q.rotate(Vec3::Z)), 0., 0.06);
    for _ in 0..300 {
        c.step(&mut w, DT, input).unwrap();
        let drift = (position(&w, c.chassis()) - start).length();
        assert!(drift < 1e-3, "drift {drift}");
    }
}

#[test]
fn tracked_full_throttle_steer_and_single_stick_coast_no_infinite_lockup() {
    for (throttle, steer) in [(1., 0.5), (0.5, 0.5), (0.5, -0.5)] {
        let mut w = flat();
        let mut c = tank(&mut w, body_at(RIDE));
        let id = c.chassis();
        let pose = w.body_transform(id).unwrap();
        c.reconcile_state(
            &mut w,
            pose,
            Vec3::Z * 10.,
            Vec3::ZERO,
            &[WheelCorrection3d {
                angular_velocity: 10. / R,
                ..Default::default()
            }; 8],
            Default::default(),
        )
        .unwrap();
        let input = TrackedVehicleInput3d::from_throttle_steer(throttle, steer);
        c.step(&mut w, DT, input).unwrap();
        let t = c.telemetry(&w).unwrap();
        let (l, r) = (t.left.belt_velocity, t.right.belt_velocity);
        if throttle == 1. {
            assert!(l > r && r > 0.);
            near(l, 3. * r, 1e-4);
        } else {
            let coast = if steer > 0. { r } else { l };
            near(coast, 10., 0.5);
        }
    }
}

#[test]
fn sleeping_car_on_15deg_slope_wakes_on_handbrake_release() {
    // A dynamic deck at zero world gravity still has to receive the opposite
    // suspension impulse when only the car has a gravity override.
    let mut world = World3d::try_with_config(Vec3::ZERO, Default::default()).unwrap();
    let deck = block(
        &mut world,
        BodyDesc3d::dynamic_at(-Vec3::Y * 0.25),
        Vec3::new(3., 0.25, 3.),
        MASS,
    );
    world.set_body_sleeping(deck, true).unwrap();
    let mut desc = car_desc();
    desc.gravity_override = Some(-Vec3::Y * G);
    let mut vehicle = car(&mut world, body_at(R + 0.4), desc);
    vehicle.step(&mut world, DT, Default::default()).unwrap();
    assert!(velocity(&world, deck).y < 0.);

    let q = Quat::from_axis_angle(Vec3::X, BANK);
    let downhill = q.rotate(Vec3::Z);
    type BrakeStep = Box<dyn FnMut(&mut World3d, f32)>;
    for kind in [Rig::Car(WheelProbeMode::Raycast), Rig::Bike, Rig::Tank] {
        let mut w = road(Vec3::ZERO, q, -Vec3::Y * G);
        let mut b = BodyDesc3d::dynamic_at(
            q.rotate(Vec3::Y) * if kind == Rig::Bike { 0.718 } else { RIDE },
        );
        b.rotation = q;
        b.enable_sleep = true;
        let id;
        let mut step: BrakeStep = match kind {
            Rig::Car(_) => {
                let mut c = car(&mut w, b, car_desc());
                id = c.chassis();
                Box::new(move |w, brake| {
                    c.step(
                        w,
                        DT,
                        VehicleInput {
                            handbrake: brake,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                })
            }
            Rig::Bike => {
                let mut c = bike(&mut w, b);
                id = c.chassis();
                Box::new(move |w, brake| {
                    c.step(
                        w,
                        DT,
                        MotorcycleInput3d {
                            brake,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                })
            }
            Rig::Tank => {
                let mut c = tank(&mut w, b);
                id = c.chassis();
                Box::new(move |w, brake| {
                    c.step(
                        w,
                        DT,
                        TrackedVehicleInput3d {
                            left_brake: brake,
                            right_brake: brake,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                })
            }
        };
        for _ in 0..300 {
            step(&mut w, 1.);
            if w.is_body_awake(id) == Some(false) {
                break;
            }
        }
        assert_eq!(
            w.is_body_awake(id),
            Some(false),
            "vehicle {kind:?}: {:?}",
            w.body_velocity(id)
        );
        let start = position(&w, id);
        step(&mut w, 0.);
        assert_eq!(w.is_body_awake(id), Some(true), "{kind:?}");
        for _ in 1..90 {
            step(&mut w, 0.);
        }
        let distance = (position(&w, id) - start).dot(downhill);
        assert!(distance > 1., "vehicle {kind:?}: {distance}");
    }
}

#[test]
fn probe_skip_ticks_on_15deg_slope_and_shoulder_droop_cutoff() {
    for mode in MODES {
        for axis in [Vec3::X, Vec3::Z] {
            let q = Quat::from_axis_angle(axis, BANK);
            let (sin, cos) = sin_cos(BANK);
            let mut wheel = WheelDesc3d::new(Vec3::ZERO);
            wheel.probe = mode;
            wheel.shoulder_radius = 0.04;
            if mode == WheelProbeMode::SphereCast {
                wheel.probe_radius = Some(0.18);
            }
            let support = match mode {
                WheelProbeMode::Raycast => R,
                WheelProbeMode::SphereCast => R - 0.18 + 0.18 / cos,
                WheelProbeMode::CylinderCast if axis == Vec3::Z => {
                    ((R - 0.04) * cos + (wheel.width * 0.5 - 0.04) * sin + 0.04) / cos
                }
                _ => R / cos,
            };
            for length in [0.30, 0.555] {
                let mut w = road(Vec3::ZERO, q, Vec3::ZERO);
                let mut b = body_at(length + support);
                b.locked_axes = LockedAxes3d::ROTATION_LOCKED | LockedAxes3d::LOCK_LIN_Y;
                let mut d = VehicleDesc3d::new(vec![wheel]);
                d.probe_skip_ticks = 2;
                let mut c = car(&mut w, b, d);
                for _ in 0..6 {
                    c.step(&mut w, DT, Default::default()).unwrap();
                    let s = c.wheel_state(&w, 0).unwrap();
                    assert_eq!(s.grounded, length < 0.55, "{mode:?} {axis:?} {s:?}");
                    if s.grounded {
                        near(s.suspension_length, length, 1e-3);
                    }
                }
            }
        }
    }
}

#[test]
fn high_speed_cornering_arb_monotonicity_past_inside_unload_and_16_wheel_cross_batch_arb() {
    // A prescribed series of roll displacements isolates bar response from tire saturation.
    let sample = |roll: f32, partner: usize| {
        let mut w = flat();
        let mut b = body_at(RIDE);
        b.linear_velocity = Vec3::Z * 15.;
        b.rotation = Quat::from_axis_angle(Vec3::Z, roll);
        let mut d = car_desc();
        d.differentials.clear();
        // Six additional loaded axles keep both blocks active while the
        // reference permutation moves just the bar endpoint across the split.
        for axle in 0..6 {
            for x in [-0.55, 0.55] {
                let mut wheel = WheelDesc3d::new(Vec3::new(x, 0., axle as f32 * 0.4 - 1.));
                wheel.suspension.spring = SpringSettings::Frequency {
                    frequency_hz: 1.5,
                    damping_ratio: 0.7,
                    sprung_mass: 60.,
                };
                d.wheels.push(wheel);
            }
        }
        d.wheels.swap(1, partner);
        d.anti_roll_bars.push(AntiRollBarDesc {
            left: 0,
            right: partner,
            stiffness: 32000.,
        });
        let mut c = car(&mut w, b, d);
        rolling(&mut w, &mut c, Vec3::Z * 15.);
        c.prepare_step(
            &mut w,
            DT,
            VehicleInput {
                steer: 0.25,
                ..Default::default()
            },
        )
        .unwrap();
        let outside = c.wheel_state(&w, 0).unwrap().suspension_force;
        let inside = c.wheel_state(&w, partner).unwrap().suspension_force;
        w.step(DT).unwrap();
        (
            outside,
            inside,
            c.wheel_state(&w, 0).unwrap().suspension_force,
            c.wheel_state(&w, partner).unwrap().suspension_force,
        )
    };
    let mut previous = (0., 0.);
    for roll in [0., 0.025, 0.05, 0.075, 0.10, 0.125] {
        let (outer, inner, solved, other) = sample(roll, 15);
        let reference = sample(roll, 1);
        assert!(
            outer > previous.0 && solved > previous.1,
            "{roll}: {outer} {solved} vs {previous:?}"
        );
        if roll >= 0.05 {
            near(inner, 0., 1e-3);
        }
        near(solved, reference.2, 5.);
        near(other, reference.3, 5.);
        previous = (outer, solved);
    }
}

#[test]
fn se3_rotated_heading_and_offset_origin_invariance() {
    for kind in MODES
        .map(Rig::Car)
        .into_iter()
        .chain([Rig::Bike, Rig::Tank])
    {
        let run = |origin: Vec3, yaw: f32| {
            let q = Quat::from_axis_angle(Vec3::Y, yaw);
            let mut w = road(origin, q, -Vec3::Y * G);
            let mut b = BodyDesc3d::dynamic_at(
                origin + Vec3::Y * if kind == Rig::Bike { 0.718 } else { RIDE },
            );
            b.rotation = q;
            b.linear_velocity = q.rotate(Vec3::Z * 4.);
            let id = match kind {
                Rig::Bike => {
                    let mut c = bike(&mut w, b);
                    for _ in 0..6 {
                        c.step(
                            &mut w,
                            DT,
                            MotorcycleInput3d {
                                steer: 0.2,
                                throttle: 0.4,
                                brake: 0.,
                            },
                        )
                        .unwrap();
                    }
                    c.chassis()
                }
                Rig::Tank => {
                    let mut c = tank(&mut w, b);
                    for _ in 0..6 {
                        c.step(
                            &mut w,
                            DT,
                            TrackedVehicleInput3d::from_throttle_steer(0.6, 0.1),
                        )
                        .unwrap();
                    }
                    c.chassis()
                }
                Rig::Car(mode) => {
                    let mut d = car_desc();
                    for wheel in &mut d.wheels {
                        wheel.probe = mode;
                    }
                    let mut c = car(&mut w, b, d);
                    for _ in 0..6 {
                        c.step(
                            &mut w,
                            DT,
                            VehicleInput {
                                steer: 0.2,
                                throttle: 0.4,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    }
                    c.chassis()
                }
            };
            let pose = w.body_transform(id).unwrap();
            let (v, omega) = w.body_velocity(id).unwrap();
            [
                pose.p - origin,
                pose.q.rotate(Vec3::Z),
                pose.q.rotate(Vec3::Y),
                v,
                omega,
            ]
            .map(|a| q.conjugate().rotate(a))
        };
        let baseline = run(Vec3::ZERO, 0.);
        let transformed = run(
            Vec3::new(13.7, -4.2, 8.9),
            137. * std::f32::consts::PI / 180.,
        );
        for (a, b) in baseline.into_iter().zip(transformed) {
            assert!((a - b).length() < 1e-4, "vehicle {kind:?}: {a:?} vs {b:?}");
        }
    }
}

fn warm_flags(w: &World3d, c: &VehicleController3d) -> Vec<u32> {
    let mut registry = CustomConstraintRegistry3d::new();
    c.register_codec(&mut registry).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state_with_registry(&mut bytes, &registry)
        .unwrap();
    // A converged solve can mask a stale seed. Read the histories preceding the first wheel.
    let wheel = c.wheel_state(w, 0).unwrap();
    let body = wheel.contact_body.unwrap();
    let shape = wheel.shape_id.unwrap();
    let witness = [
        body.index,
        body.generation,
        shape.index,
        shape.generation,
        wheel.subshape_id,
        wheel.material_id,
        wheel.effect_id,
        wheel.was_grounded as u32
            | (wheel.was_bottomed as u32) << 1
            | (wheel.was_slipping as u32) << 2,
        wheel.friction.to_bits(),
        wheel.grip[0].to_bits(),
        wheel.grip[1].to_bits(),
    ]
    .map(u32::to_le_bytes);
    let end = bytes
        .windows(witness.as_flattened().len())
        .position(|b| b == witness.as_flattened())
        .unwrap();
    const HISTORY_BYTES: usize = 7 * 4;
    bytes[end - HISTORY_BYTES * c.descriptor().wheels.len()..end]
        .as_chunks::<HISTORY_BYTES>()
        .0
        .iter()
        .map(|part| u32::from_le_bytes(part[8..12].try_into().unwrap()))
        .collect()
}
#[test]
fn auto_upshift_no_rpm_flare_and_direct_teleport_clears_warm_start() {
    let mut d = car_desc();
    d.transmission.upshift_rpm = d.engine.redline_rpm;
    assert!(d.validate().is_err());
    let mut w = flat();
    let mut c = car(&mut w, body_at(RIDE), car_desc());
    rolling(&mut w, &mut c, Vec3::Z * 17.);
    let gas = VehicleInput {
        throttle: 1.,
        ..Default::default()
    };
    let mut before = c.drivetrain_state(&w).unwrap();
    for _ in 0..300 {
        c.step(&mut w, DT, gas).unwrap();
        let after = c.drivetrain_state(&w).unwrap();
        if after.gear == Gear::Forward(2) {
            break;
        }
        assert_eq!(after.gear, Gear::Forward(1));
        before = after;
    }
    let open = c.drivetrain_state(&w).unwrap();
    assert_eq!(open.gear, Gear::Forward(2));
    c.step(&mut w, DT, gas).unwrap();
    let after = c.drivetrain_state(&w).unwrap();
    assert!(
        after.engine_rpm <= open.engine_rpm && open.engine_rpm <= before.engine_rpm,
        "{before:?} -> {open:?} -> {after:?}"
    );
    c.prepare_step(&mut w, DT, gas).unwrap();
    assert_eq!(warm_flags(&w, &c), [1; 4]);
    w.step(DT).unwrap();
    let id = c.chassis();
    let p = w.body_transform(id).unwrap();
    w.set_body_transform(id, p.p + Vec3::X * 8., p.q).unwrap();
    c.prepare_step(&mut w, DT, gas).unwrap();
    assert_eq!(warm_flags(&w, &c), [0; 4]);
}

fn stopping_distance(dt: f32, pacejka: bool) -> f32 {
    let mut w = flat();
    let mut c = car(&mut w, body_at(RIDE), car_desc());
    rolling(&mut w, &mut c, Vec3::Z * 20.);
    if pacejka {
        c.set_tire_force_callback(Some(Arc::new(PacejkaTireParams::default())));
    }
    for _ in 0..720 {
        c.step(
            &mut w,
            dt,
            VehicleInput {
                brake: 1.,
                ..Default::default()
            },
        )
        .unwrap();
        if velocity(&w, c.chassis()).z.abs() < 0.03 {
            return position(&w, c.chassis()).z;
        }
    }
    panic!("did not stop at dt {dt}, pacejka={pacejka}")
}
fn drop_stroke(dt: f32) -> f32 {
    let mut w = flat();
    let mut c = car(&mut w, body_at(1.1), car_desc());
    let mut stroke = 0_f32;
    for _ in 0..(1. / dt).round() as usize {
        c.step(&mut w, dt, Default::default()).unwrap();
        stroke = max_f32(stroke, R + 0.4 - position(&w, c.chassis()).y);
    }
    stroke
}
fn corner_roll(dt: f32) -> f32 {
    let mut w = flat();
    let mut d = car_desc();
    for left in [0, 2] {
        d.anti_roll_bars.push(AntiRollBarDesc {
            left,
            right: left + 1,
            stiffness: 16000.,
        });
    }
    let mut c = car(&mut w, body_at(RIDE), d);
    rolling(&mut w, &mut c, Vec3::Z * 15.);
    let mut roll = 0_f32;
    for _ in 0..(1. / dt).round() as usize {
        c.step(
            &mut w,
            dt,
            VehicleInput {
                steer: 0.18,
                ..Default::default()
            },
        )
        .unwrap();
        let q = w.body_transform(c.chassis()).unwrap().q;
        roll = max_f32(roll, atan2(q.rotate(Vec3::X).y, q.rotate(Vec3::Y).y).abs());
    }
    roll
}
fn rubble_speed(dt: f32) -> f32 {
    let mut w = World3d::try_with_config(Vec3::ZERO, Default::default()).unwrap();
    let deck = block(
        &mut w,
        BodyDesc3d::dynamic_at(-Vec3::Y * 0.08),
        Vec3::new(0.25, 0.08, 0.25),
        0.5,
    );
    let mut d = VehicleDesc3d::new(vec![WheelDesc3d::new(Vec3::ZERO)]);
    d.rubble_mass_ratio_threshold = 100.;
    let mut c = car(&mut w, body_at(R + 0.15), d);
    for _ in 0..(DT / dt).round() as usize {
        c.step(&mut w, dt, Default::default()).unwrap();
    }
    -velocity(&w, deck).y
}
fn lean_settling(dt: f32) -> f32 {
    let mut w = flat();
    let mut b = body_at(0.718);
    b.rotation = Quat::from_axis_angle(Vec3::Z, 0.18);
    let mut c = bike(&mut w, b);
    let mut time = 0.;
    let mut previous = 0.18;
    let mut crossing = None;
    for _ in 0..(1. / dt).round() as usize {
        c.step(&mut w, dt, Default::default()).unwrap();
        let q = w.body_transform(c.chassis()).unwrap().q;
        let lean = atan2(q.rotate(Vec3::X).y, q.rotate(Vec3::Y).y).abs();
        if previous >= 0.018 && lean < 0.018 {
            crossing = Some(time + dt * (previous - 0.018) / (previous - lean));
        }
        previous = lean;
        time += dt;
    }
    assert!(previous < 0.005);
    crossing.unwrap()
}
#[test]
fn dt_60_vs_120_invariance_suite() {
    // Neither the ABS/TCS input nor the tire callback should see the trial
    // torque from this tick as real slip at an initially rolling contact.
    struct CheckSlip(bool);
    impl VehicleStepHooks<Vec3> for CheckSlip {
        fn post_collide(&mut self, ctx: &mut VehicleHookContext<'_, Vec3>) {
            near(ctx.wheels[2].longitudinal_slip, 0., 1e-6);
            self.0 = true;
        }
    }
    for dt in [DT, DT / 2.] {
        for (throttle, brake) in [(1., 0.), (0., 1.)] {
            let mut w = flat();
            let mut c = car(&mut w, body_at(RIDE), car_desc());
            rolling(&mut w, &mut c, Vec3::Z * 10.);
            c.set_tire_force_callback(Some(Arc::new(|input: &TireForceInput| {
                near(input.longitudinal_slip, 0., 1e-6);
                TireForceOutput {
                    aligning_torque: 3.,
                    ..Default::default()
                }
            })));
            let mut hooks = CheckSlip(false);
            c.step_with_stage_hooks(
                &mut w,
                dt,
                VehicleInput {
                    throttle,
                    brake,
                    ..Default::default()
                },
                &mut hooks,
            )
            .unwrap();
            assert!(hooks.0);
            assert_eq!(c.wheel_state(&w, 2).unwrap().aligning_torque, 3.);
        }
    }
    let sample = |dt| {
        [
            drop_stroke(dt),
            stopping_distance(dt, false),
            stopping_distance(dt, true),
            corner_roll(dt),
            rubble_speed(dt),
            lean_settling(dt),
        ]
    };
    let a = sample(DT);
    let b = sample(DT / 2.);
    for (i, (min, max)) in [
        (0.12, 0.3),
        (19., 40.),
        (19., 45.),
        (0.01, 0.2),
        (11.9, 12.1),
        (0.1, 0.8),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            (min..max).contains(&a[i]) && (min..max).contains(&b[i]),
            "metric {i}: {a:?} vs {b:?}"
        );
        let tolerance = if i == 0 { 0.05 } else { 0.03 };
        near(a[i], b[i], tolerance * b[i]);
    }
}
