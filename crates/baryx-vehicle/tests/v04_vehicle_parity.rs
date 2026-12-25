//! Wave 3 / v0.4 Vehicle Parity 6-Layer Test Suite:
//! 1. ISO Vehicle Dynamics (0-100 km/h, skidpad ARB + load sensitivity + pneumatic trail,
//!    asphalt -> ice FrictionCombiner + ABS/TCS/ESC, 20-deg handbrake hold, aero downforce &
//!    terminal velocity drag, Pacejka Magic Formula analytical & closed-loop parity).
//! 2. Terrain & Coupling Torture (CylinderCast vs Raycast curb climb, jump bump-stop,
//!    20 light dynamic rubble boxes, upside-down self-righting, articulated tractor+trailer).
//! 3. Motorcycle centripetal lean equilibrium & tracked 360-deg pivot COM drift.
//! 4. Determinism (Scalar4/Wide4/Avx2/Auto x 1..=16 workers), f64-world 50 km parity,
//!    and mid-maneuver GGPO rollback bit-exactness.

#![forbid(unsafe_code)]

use std::sync::Arc;

use baryx_3d::*;
use baryx_foundation::math::{abs_f32, atan2, cos, max_f32, sin, sqrt_f32, tan};
use baryx_vehicle::*;

const DT: f32 = 1.0 / 60.0;
const MASS: f32 = 1200.0;
const STIFFNESS: f32 = 32_000.0;
const G: f32 = 9.81;
const RIDE: f32 = 0.35 + 0.4 - MASS * G / (4.0 * STIFFNESS);

fn world() -> World3d {
    World3d::try_with_config(-Vec3::Y * G, SolverConfig::default()).unwrap()
}

fn box_shape(half: Vec3, mass: f32) -> ShapeDesc3d {
    let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
    if mass > 0.0 {
        shape.density = mass / (8.0 * half.x * half.y * half.z);
    }
    shape
}

fn box_body<P: WorldPos3>(
    w: &mut World3dCore<P>,
    body: BodyDesc3d<P>,
    half: Vec3,
    mass: f32,
) -> BodyId {
    let id = w.create_body(body).unwrap();
    w.attach_shape(id, box_shape(half, mass)).unwrap();
    id
}

fn large_floor<P: WorldPos3>(w: &mut World3dCore<P>, origin: P) -> BodyId {
    box_body(
        w,
        BodyDesc3d::static_at(origin.add_f32(-Vec3::Y * 0.5)),
        Vec3::new(600.0, 0.5, 600.0),
        0.0,
    )
}

fn car_desc(probe: WheelProbeMode) -> VehicleDesc3d {
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)]
        .into_iter()
        .enumerate()
        .map(|(i, (x, z))| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
            wheel.probe = probe;
            wheel.steer = i < 2;
            wheel.handbrake_torque = if i >= 2 { 3200.0 } else { 0.0 };
            wheel
        })
        .collect();
    let mut desc = VehicleDesc3d::new(wheels);
    desc.steering = SteeringSettings::Ackermann {
        max_angle: 0.55,
        wheelbase: 2.5,
    };
    desc.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::Open,
        torque_share: 1.0,
    });
    desc
}

fn spawn_car<P: WorldPos3 + 'static>(
    w: &mut World3dCore<P>,
    ext_id: u32,
    mut body: BodyDesc3d<P>,
    desc: VehicleDesc3d,
) -> VehicleController3d<P> {
    body.enable_sleep = false;
    let id = box_body(w, body, Vec3::new(0.8, 0.2, 1.45), MASS);
    VehicleController3d::register(w, ext_id, id, desc).unwrap()
}

fn digest<P: WorldPos3>(w: &World3dCore<P>) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

// ============================================================================
// Layer 1: ISO Vehicle Dynamics Suite
// ============================================================================

#[test]
fn iso_0_to_100_kmh_acceleration_upshifts_and_rolling_kinematics() {
    let mut w = world();
    large_floor(&mut w, Vec3::ZERO);
    let mut desc = car_desc(WheelProbeMode::Raycast);
    desc.transmission.final_drive = 4.2;
    desc.differentials = vec![
        DifferentialDesc {
            left: 0,
            right: 1,
            kind: DifferentialKind::Open,
            torque_share: 0.4,
        },
        DifferentialDesc {
            left: 2,
            right: 3,
            kind: DifferentialKind::Open,
            torque_share: 0.6,
        },
    ];
    let mut car = spawn_car(&mut w, 1, BodyDesc3d::dynamic_at(Vec3::Y * RIDE), desc);
    let redline = car.descriptor().engine.redline_rpm;
    let idle = car.descriptor().engine.idle_rpm;
    let radius = car.descriptor().wheels[2].radius;

    let mut max_gear = 1u8;
    let mut reached_100_kmh = false;
    let mut rolling_checked = false;

    for tick in 0..720 {
        car.step(
            &mut w,
            DT,
            VehicleInput {
                throttle: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        let drive = car.drivetrain_state().unwrap();
        assert!(
            drive.engine_rpm >= idle - 1.0 && drive.engine_rpm <= redline + 1.0,
            "tick {tick}: rpm {} out of [{idle}, {redline}]",
            drive.engine_rpm
        );
        if let Gear::Forward(g) = drive.gear {
            assert!(
                g >= max_gear,
                "unexpected downshift under WOT: {g} < {max_gear}"
            );
            max_gear = g;
        }
        let v = w.body_velocity(car.chassis()).unwrap().0.z;
        if tick > 120 && v > 12.0 {
            let rear = car.wheel_state(2).unwrap();
            let wheel_speed = rear.angular_velocity * radius;
            let rel_err = abs_f32(wheel_speed - v) / max_f32(v, 1.0);
            assert!(
                rel_err < 0.2,
                "tick {tick}: wheel speed {wheel_speed} diverged from v={v}"
            );
            rolling_checked = true;
        }
        if v >= 100.0 / 3.6 {
            reached_100_kmh = true;
            break;
        }
    }
    assert!(reached_100_kmh, "car failed to reach 100 km/h");
    assert!(
        max_gear >= 3,
        "expected upshift progression to >= 3rd gear, got {max_gear}"
    );
    assert!(rolling_checked);
}

#[test]
fn iso_skidpad_arb_monotonicity_load_sensitivity_and_pneumatic_trail() {
    let run_skidpad = |front_arb: f32, rear_arb: f32, load_sensitivity: f32, trail: f32| {
        let mut w = world();
        large_floor(&mut w, Vec3::ZERO);
        let mut desc = car_desc(WheelProbeMode::Raycast);
        for wheel in &mut desc.wheels {
            wheel.tire.load_sensitivity = load_sensitivity;
            wheel.tire.reference_load = MASS * G * 0.25;
            wheel.tire.pneumatic_trail = trail;
        }
        if front_arb > 0.0 {
            desc.anti_roll_bars.push(AntiRollBarDesc {
                left: 0,
                right: 1,
                stiffness: front_arb,
            });
        }
        if rear_arb > 0.0 {
            desc.anti_roll_bars.push(AntiRollBarDesc {
                left: 2,
                right: 3,
                stiffness: rear_arb,
            });
        }
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
        body.linear_velocity = Vec3::Z * 14.0;
        let mut car = spawn_car(&mut w, 2, body, desc);
        let mut max_roll = 0.0f32;
        let mut yaw_sum = 0.0f32;
        let mut aligning_sum = 0.0f32;
        let mut lat_sum = 0.0f32;
        for tick in 0..120 {
            car.step(
                &mut w,
                DT,
                VehicleInput {
                    throttle: 0.25,
                    steer: 0.32,
                    ..Default::default()
                },
            )
            .unwrap();
            let pose = w.body_transform(car.chassis()).unwrap();
            let (_, omega) = w.body_velocity(car.chassis()).unwrap();
            max_roll = max_f32(max_roll, abs_f32(pose.q.rotate(Vec3::X).y));
            if tick >= 60 {
                yaw_sum += omega.y;
                let fl = car.wheel_state(0).unwrap();
                let fr = car.wheel_state(1).unwrap();
                aligning_sum += fl.aligning_torque + fr.aligning_torque;
                lat_sum += fl.lateral_force + fr.lateral_force;
                if trail > 0.0 {
                    // Exact M_z = -t_p * F_lat contract on each grounded wheel.
                    for i in 0..4 {
                        let ws = car.wheel_state(i).unwrap();
                        if ws.grounded {
                            assert!(
                                abs_f32(ws.aligning_torque + trail * ws.lateral_force) < 1.0e-3,
                                "wheel {i}: aligning={} vs -trail*lat={}",
                                ws.aligning_torque,
                                -trail * ws.lateral_force
                            );
                        }
                    }
                }
            }
        }
        (
            max_roll,
            yaw_sum / 60.0,
            aligning_sum / 60.0,
            lat_sum / 60.0,
        )
    };

    // Monotonic roll reduction with stiffer anti-roll bars.
    let (roll_0, _, _, _) = run_skidpad(0.0, 0.0, 0.0, 0.0);
    let (roll_12k, _, _, _) = run_skidpad(12_000.0, 12_000.0, 0.0, 0.0);
    let (roll_28k, _, _, _) = run_skidpad(28_000.0, 28_000.0, 0.0, 0.0);
    let (roll_48k, _, _, _) = run_skidpad(48_000.0, 48_000.0, 0.0, 0.0);
    assert!(
        roll_0 > roll_12k && roll_12k > roll_28k && roll_28k > roll_48k,
        "ARB roll not strictly monotonic: {roll_0} -> {roll_12k} -> {roll_28k} -> {roll_48k}"
    );

    // Load sensitivity shifts steady-state balance under asymmetric ARB load transfer:
    // stiffer front ARB reduces front axle total grip (more understeer -> lower yaw rate)
    // compared to stiffer rear ARB (more oversteer -> higher yaw rate).
    let (_, yaw_front_stiff, aligning_mz, front_lat) = run_skidpad(40_000.0, 2_000.0, 0.35, 0.04);
    let (_, yaw_rear_stiff, _, _) = run_skidpad(2_000.0, 40_000.0, 0.35, 0.04);
    assert!(
        yaw_rear_stiff > yaw_front_stiff + 0.02,
        "load sensitivity ARB balance shift too weak: front_stiff={yaw_front_stiff}, rear_stiff={yaw_rear_stiff}"
    );
    // Turning right (+steer) produces positive lateral force and negative self-aligning torque.
    assert!(
        front_lat > 500.0,
        "expected positive lateral force, got {front_lat}"
    );
    assert!(
        aligning_mz < -20.0,
        "expected negative self-aligning torque opposing right steer, got {aligning_mz}"
    );
}

#[test]
fn iso_asphalt_to_ice_friction_combiner_and_abs_tcs_esc_hooks() {
    // 1. HeightField surface transition: z < 0 is material 1 (asphalt mu=1.0),
    //    z >= 0 is material 2 (ice mu=0.15), driven by FrictionCombiner.
    let run_braking = |surface_material: u16, use_abs: bool, steer: f32| {
        let mut w = world();
        let rows = 80u32;
        let cols = 16u32;
        let mut mats = vec![surface_material; ((rows - 1) * (cols - 1)) as usize];
        // Also populate a mixed strip when material == 0 to test live asphalt->ice transition.
        if surface_material == 0 {
            for r in 0..(rows - 1) {
                for c in 0..(cols - 1) {
                    let mat = if r < 10 { 1 } else { 2 };
                    mats[(r * (cols - 1) + c) as usize] = mat;
                }
            }
        }
        let hf = HeightField3d::try_new(
            rows,
            cols,
            Vec3::new(4.0, 1.0, 2.0),
            vec![0.0; (rows * cols) as usize],
            None,
            Some(mats),
        )
        .unwrap();
        let ground = w
            .create_body(BodyDesc3d::static_at(Vec3::new(-30.0, 0.0, -10.0)))
            .unwrap();
        w.attach_shape(ground, ShapeDesc3d::new(Shape3d::HeightField(Arc::new(hf))))
            .unwrap();

        let mut body = BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE, 2.0));
        body.linear_velocity = Vec3::Z * 14.0;
        let mut car = spawn_car(&mut w, 3, body, car_desc(WheelProbeMode::Raycast));
        car.set_friction_combiner(Some(Arc::new(|c: &WheelSurfaceContact| {
            let mu = match c.ground_material_id {
                1 => 1.0,
                2 => 0.15,
                _ => c.ground_friction,
            };
            (mu, mu)
        })));

        let mut assist = AbsTcsEscAssist {
            abs_enabled: use_abs,
            tcs_enabled: false,
            esc_enabled: false,
            ..AbsTcsEscAssist::default()
        };
        let start_z = w.body_transform(car.chassis()).unwrap().p.z;
        let mut locked_ticks = 0u32;
        let mut abs_triggered = false;
        let mut saw_asphalt = false;
        let mut saw_ice = false;
        for _ in 0..420 {
            let cmd = VehicleInput {
                brake: 1.0,
                steer,
                ..Default::default()
            };
            if use_abs {
                car.step_with_stage_hooks(&mut w, DT, cmd, &mut assist)
                    .unwrap();
                abs_triggered |= assist.abs_active;
            } else {
                car.step(&mut w, DT, cmd).unwrap();
            }
            let p = w.body_transform(car.chassis()).unwrap().p;
            let v = w.body_velocity(car.chassis()).unwrap().0;
            assert!(p.is_finite() && v.is_finite());
            let ws = car.wheel_state(0).unwrap();
            if ws.grounded {
                if abs_f32(ws.friction - 1.0) < 0.01 {
                    saw_asphalt = true;
                }
                if abs_f32(ws.friction - 0.15) < 0.01 {
                    saw_ice = true;
                }
                if v.z > 2.5 && ws.angular_velocity < 0.5 {
                    locked_ticks += 1;
                }
            }
            if v.length() < 0.25 {
                break;
            }
        }
        let end_p = w.body_transform(car.chassis()).unwrap().p;
        (
            end_p.z - start_z,
            end_p.x,
            locked_ticks,
            abs_triggered,
            saw_asphalt,
            saw_ice,
        )
    };

    let (dist_asphalt, _, _, _, _, _) = run_braking(1, false, 0.0);
    let (dist_ice, _, locked_no_abs, _, _, _) = run_braking(2, false, 0.0);
    let (_, _, _, _, saw_asphalt, saw_ice) = run_braking(0, true, 0.0);
    assert!(
        saw_asphalt && saw_ice,
        "transition run did not sample both asphalt and ice materials"
    );
    assert!(
        dist_ice > dist_asphalt * 3.5,
        "ice braking distance ({dist_ice}) should elongate proportionally vs asphalt ({dist_asphalt})"
    );
    assert!(
        locked_no_abs > 30,
        "expected wheel lockup without ABS on ice, got {locked_no_abs} ticks"
    );

    // Braking + steering on ice:
    // (a) Built-in brush tire: ABS eliminates wheel lockup (0 locked ticks vs >30) and improves
    //     braking efficiency on ice by holding slip near peak rather than sliding.
    let (dist_ice_abs, _, locked_steer_abs, abs_active, _, _) = run_braking(2, true, 0.5);
    let (dist_ice_no_abs, _, locked_steer_no_abs, _, _, _) = run_braking(2, false, 0.5);
    assert!(abs_active, "ABS should activate on ice hard braking");
    assert!(
        locked_steer_no_abs > 30 && locked_steer_abs == 0,
        "ABS should eliminate wheel lockup: no_abs={locked_steer_no_abs}, abs={locked_steer_abs}"
    );
    assert!(
        dist_ice_abs < dist_ice_no_abs,
        "ABS peak-slip modulation should stop shorter on ice than locked sliding: abs={dist_ice_abs}, no_abs={dist_ice_no_abs}"
    );

    // (b) Combined-slip tire callback (where locked wheels lose lateral cornering authority):
    //     ABS prevents lockup and preserves steerability during emergency ice braking.
    let run_ice_avoidance = |use_abs: bool| {
        let mut w = world();
        large_floor(&mut w, Vec3::ZERO);
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
        body.linear_velocity = Vec3::Z * 14.0;
        let mut car = spawn_car(&mut w, 33, body, car_desc(WheelProbeMode::Raycast));
        car.set_friction_combiner(Some(Arc::new(|_: &WheelSurfaceContact| (0.15, 0.15))));
        car.set_tire_force_callback(Some(Arc::new(|i: &TireForceInput| {
            // Lateral steering grip decays strongly as longitudinal wheel lock approaches |slip|=1.
            let lock = baryx_foundation::math::clamp_f32(abs_f32(i.longitudinal_slip), 0.0, 1.0);
            let long_factor = if lock <= 0.16 {
                max_f32(0.15, lock / 0.16)
            } else {
                1.0 - 0.25 * (lock - 0.16) / 0.84
            };
            let lat_factor = 1.0 - 0.85 * lock * lock;
            TireForceOutput {
                max_longitudinal_impulse: i.suspension_impulse
                    * i.longitudinal_friction
                    * long_factor,
                max_lateral_impulse: i.suspension_impulse * i.lateral_friction * lat_factor,
                aligning_torque: 0.0,
            }
        })));
        let mut assist = AbsTcsEscAssist {
            abs_enabled: use_abs,
            tcs_enabled: false,
            esc_enabled: false,
            ..AbsTcsEscAssist::default()
        };
        for _ in 0..240 {
            let cmd = VehicleInput {
                brake: 1.0,
                steer: 0.55,
                ..Default::default()
            };
            if use_abs {
                car.step_with_stage_hooks(&mut w, DT, cmd, &mut assist)
                    .unwrap();
            } else {
                car.step(&mut w, DT, cmd).unwrap();
            }
        }
        w.body_transform(car.chassis()).unwrap().p.x
    };
    let steer_x_no_abs = run_ice_avoidance(false);
    let steer_x_abs = run_ice_avoidance(true);
    assert!(
        steer_x_abs > steer_x_no_abs * 1.8,
        "ABS should preserve steering authority under combined-slip ice braking: abs={steer_x_abs}, no_abs={steer_x_no_abs}"
    );

    // 2. TCS test: WOT launch on ice (mu=0.15) limits excessive wheelspin.
    let run_tcs = |use_tcs: bool| {
        let mut w = world();
        large_floor(&mut w, Vec3::ZERO);
        let mut car = spawn_car(
            &mut w,
            4,
            BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
            car_desc(WheelProbeMode::Raycast),
        );
        car.set_friction_combiner(Some(Arc::new(|_: &WheelSurfaceContact| (0.15, 0.15))));
        let mut assist = AbsTcsEscAssist {
            abs_enabled: false,
            tcs_enabled: use_tcs,
            esc_enabled: false,
            ..AbsTcsEscAssist::default()
        };
        let mut max_spin = 0.0f32;
        let mut tcs_active = false;
        for _ in 0..45 {
            let cmd = VehicleInput {
                throttle: 1.0,
                ..Default::default()
            };
            if use_tcs {
                car.step_with_stage_hooks(&mut w, DT, cmd, &mut assist)
                    .unwrap();
                tcs_active |= assist.tcs_active;
            } else {
                car.step(&mut w, DT, cmd).unwrap();
            }
            max_spin = max_f32(max_spin, car.wheel_state(2).unwrap().angular_velocity);
        }
        (max_spin, tcs_active)
    };
    let (spin_open, _) = run_tcs(false);
    let (spin_tcs, tcs_active) = run_tcs(true);
    assert!(tcs_active, "TCS should intervene during ice WOT wheelspin");
    assert!(
        spin_tcs < spin_open * 0.75,
        "TCS should curb wheelspin: tcs={spin_tcs}, open={spin_open}"
    );

    // 3. ESC test: yaw disturbance while driving straight gets damped via differential braking.
    let run_esc = |use_esc: bool| {
        let mut w = world();
        large_floor(&mut w, Vec3::ZERO);
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
        body.linear_velocity = Vec3::Z * 16.0;
        body.angular_velocity = Vec3::Y * 1.4;
        let mut car = spawn_car(&mut w, 5, body, car_desc(WheelProbeMode::Raycast));
        let mut assist = AbsTcsEscAssist {
            abs_enabled: false,
            tcs_enabled: false,
            esc_enabled: use_esc,
            esc_gain: 3_000.0,
            esc_max_brake_torque: 2_000.0,
            ..AbsTcsEscAssist::default()
        };
        let mut esc_active = false;
        let mut yaw_energy = 0.0f32;
        for _ in 0..45 {
            let cmd = VehicleInput::default();
            if use_esc {
                car.step_with_stage_hooks(&mut w, DT, cmd, &mut assist)
                    .unwrap();
                esc_active |= assist.esc_active;
            } else {
                car.step(&mut w, DT, cmd).unwrap();
            }
            let (_, omega) = w.body_velocity(car.chassis()).unwrap();
            yaw_energy += abs_f32(omega.y);
        }
        (yaw_energy, esc_active)
    };
    let (yaw_no_esc, _) = run_esc(false);
    let (yaw_esc, esc_active) = run_esc(true);
    assert!(esc_active, "ESC should intervene on yaw disturbance");
    assert!(
        yaw_esc < yaw_no_esc * 0.9,
        "ESC should damp yaw perturbation: esc={yaw_esc}, no_esc={yaw_no_esc}"
    );
}

#[test]
fn iso_three_stage_hooks_midair_control_persistent_and_transactional_errors() {
    struct AirAndBoostHooks {
        pre_ran: u32,
        collide_ran: u32,
        post_ran: u32,
    }
    impl VehicleStepHooks for AirAndBoostHooks {
        fn pre_step(&mut self, ctx: &mut VehicleHookContext<'_>) {
            self.pre_ran += 1;
            ctx.input.steer = 0.25;
        }
        fn post_collide(&mut self, _ctx: &mut VehicleHookContext<'_>) {
            self.collide_ran += 1;
        }
        fn post_step(&mut self, ctx: &mut VehicleHookContext<'_>) {
            self.post_ran += 1;
            if ctx.wheels.iter().all(|w| !w.grounded) {
                ctx.add_chassis_angular_impulse(Vec3::X * 80.0);
                ctx.add_chassis_impulse(Vec3::Z * 120.0);
            }
        }
    }

    let mut w = world();
    let mut car = spawn_car(
        &mut w,
        6,
        BodyDesc3d::dynamic_at(Vec3::Y * 15.0),
        car_desc(WheelProbeMode::Raycast),
    );
    let mut hooks = AirAndBoostHooks {
        pre_ran: 0,
        collide_ran: 0,
        post_ran: 0,
    };
    car.step_with_stage_hooks(&mut w, DT, VehicleInput::default(), &mut hooks)
        .unwrap();
    assert_eq!(
        (hooks.pre_ran, hooks.collide_ran, hooks.post_ran),
        (1, 1, 1)
    );
    let (v, omega) = w.body_velocity(car.chassis()).unwrap();
    assert!(
        v.z > 0.05 && omega.x > 0.05,
        "mid-air post_step impulse not applied: v={v:?}, w={omega:?}"
    );

    // Also verify prepare_step_with_hooks composes cleanly with external world.step.
    car.prepare_step_with_hooks(&mut w, DT, VehicleInput::default(), &mut hooks)
        .unwrap();
    w.step(DT).unwrap();
    assert_eq!(
        (hooks.pre_ran, hooks.collide_ran, hooks.post_ran),
        (2, 2, 2)
    );

    // Persistent hooks registered via set_step_hooks fire automatically on plain step().
    car.set_step_hooks(Some(Box::new(AirAndBoostHooks {
        pre_ran: 0,
        collide_ran: 0,
        post_ran: 0,
    })));
    let prev_vz = w.body_velocity(car.chassis()).unwrap().0.z;
    car.step(&mut w, DT, VehicleInput::default()).unwrap();
    assert!(w.body_velocity(car.chassis()).unwrap().0.z > prev_vz + 0.05);
    car.set_step_hooks(None);

    // Transactional rollback on invalid callback values (negative friction / NaN tire impulse).
    large_floor(&mut w, Vec3::ZERO);
    let mut car2 = spawn_car(
        &mut w,
        7,
        BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
        car_desc(WheelProbeMode::Raycast),
    );
    let before = digest(&w);
    car2.set_friction_combiner(Some(Arc::new(|_: &WheelSurfaceContact| (-0.5, 1.0))));
    assert!(car2.step(&mut w, DT, VehicleInput::default()).is_err());
    assert_eq!(digest(&w), before);
    car2.set_friction_combiner(None);

    car2.set_tire_force_callback(Some(Arc::new(|_: &TireForceInput| TireForceOutput {
        max_longitudinal_impulse: f32::NAN,
        max_lateral_impulse: 0.0,
        aligning_torque: 0.0,
    })));
    assert!(car2.step(&mut w, DT, VehicleInput::default()).is_err());
    assert_eq!(digest(&w), before);
}

#[test]
fn iso_20_degree_slope_handbrake_hold_600_ticks_zero_creep() {
    let mut w = world();
    let angle = 20.0 * ::core::f32::consts::PI / 180.0;
    let slope = Quat::from_axis_angle(Vec3::X, angle);
    let mut road = BodyDesc3d::static_at(slope.rotate(-Vec3::Y * 0.5));
    road.rotation = slope;
    let road_id = w.create_body(road).unwrap();
    let mut road_shape = box_shape(Vec3::new(40.0, 0.5, 40.0), 0.0);
    road_shape.friction = 1.0;
    w.attach_shape(road_id, road_shape).unwrap();

    let mut desc = car_desc(WheelProbeMode::Raycast);
    for wheel in &mut desc.wheels {
        wheel.tire.friction = 1.0;
        wheel.handbrake_torque = 4_000.0;
    }
    let mut body = BodyDesc3d::dynamic_at(slope.rotate(Vec3::Y * RIDE));
    body.rotation = slope;
    let mut car = spawn_car(&mut w, 8, body, desc);

    let hold = VehicleInput {
        handbrake: 1.0,
        ..Default::default()
    };
    // Settle suspension on slope.
    for _ in 0..90 {
        car.step(&mut w, DT, hold).unwrap();
    }
    let settled = w.body_transform(car.chassis()).unwrap().p;
    for tick in 0..600 {
        car.step(&mut w, DT, hold).unwrap();
        let p = w.body_transform(car.chassis()).unwrap().p;
        assert!(
            (p - settled).length() < 5.0e-4,
            "slope creep at tick {tick}: delta={}",
            (p - settled).length()
        );
    }
}

#[test]
fn iso_aero_downforce_compression_grip_and_drag_terminal_velocity() {
    // 1. Terminal velocity under constant horizontal thrust force F vs aero drag:
    //    F = 0.5 * rho * C_D * A * v_term^2  =>  v_term = sqrt(2 * F / (rho * C_D * A))
    let cd = 0.85f32;
    let area = 2.4f32;
    let rho = 1.225f32;
    let thrust = 3_000.0f32;
    let expected_v_term = sqrt_f32((2.0 * thrust) / (rho * cd * area));

    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let mut desc = car_desc(WheelProbeMode::Raycast);
    desc.aero = AeroSettings {
        drag_coefficient: cd,
        downforce_coefficient: 0.0,
        frontal_area: area,
        air_density: rho,
        pressure_center_local: Vec3::ZERO,
    };
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 2.0);
    body.fixed_rotation = true;
    body.linear_velocity = Vec3::Z * (expected_v_term * 0.7);
    let mut car = spawn_car(&mut w, 9, body, desc);
    for _ in 0..2400 {
        w.apply_force(car.chassis(), Vec3::Z * thrust).unwrap();
        car.step(&mut w, DT, VehicleInput::default()).unwrap();
    }
    let v_final = w.body_velocity(car.chassis()).unwrap().0.z;
    assert!(
        abs_f32(v_final - expected_v_term) / expected_v_term < 0.01,
        "terminal velocity mismatch: actual={v_final}, expected={expected_v_term}"
    );

    // 2. Downforce compresses suspension deeper at high speed and increases cornering lateral G.
    let run_high_speed_corner = |cl: f32| {
        let mut w = world();
        large_floor(&mut w, Vec3::ZERO);
        let mut desc = car_desc(WheelProbeMode::Raycast);
        desc.aero = AeroSettings {
            drag_coefficient: 0.0,
            downforce_coefficient: cl,
            frontal_area: 2.2,
            air_density: 1.225,
            pressure_center_local: Vec3::new(0.0, 0.0, -0.1),
        };
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
        body.linear_velocity = Vec3::Z * 35.0;
        let mut car = spawn_car(&mut w, 10, body, desc);
        for _ in 0..30 {
            car.step(&mut w, DT, VehicleInput::default()).unwrap();
        }
        let straight_comp: f32 = (0..4)
            .map(|i| car.wheel_state(i).unwrap().compression)
            .sum::<f32>()
            * 0.25;
        let straight_load: f32 = (0..4)
            .map(|i| car.wheel_state(i).unwrap().suspension_force)
            .sum();
        let mut peak_lat_force = 0.0f32;
        for _ in 0..45 {
            car.step(
                &mut w,
                DT,
                VehicleInput {
                    steer: 0.25,
                    ..Default::default()
                },
            )
            .unwrap();
            let total_lat: f32 = (0..4)
                .map(|i| abs_f32(car.wheel_state(i).unwrap().lateral_force))
                .sum();
            peak_lat_force = max_f32(peak_lat_force, total_lat);
        }
        (straight_comp, straight_load, peak_lat_force)
    };
    let (comp_0, load_0, lat_0) = run_high_speed_corner(0.0);
    let (comp_df, load_df, lat_df) = run_high_speed_corner(2.2);
    assert!(
        comp_df > comp_0 + 0.025 && load_df > load_0 + 2_500.0,
        "downforce should compress suspension: comp {comp_0}->{comp_df}, load {load_0}->{load_df}"
    );
    assert!(
        lat_df > lat_0 * 1.15,
        "downforce should raise cornering lateral force: {lat_0}->{lat_df}"
    );
}

#[test]
fn iso_pacejka_magic_formula_analytical_and_closed_loop_tire_callback() {
    let params = PacejkaTireParams::default();
    params.validate().unwrap();
    let c = params.longitudinal;

    // Odd symmetry and zero crossing.
    assert_eq!(c.evaluate(0.0), 0.0);
    assert_eq!(c.evaluate(-0.15), -c.evaluate(0.15));

    // Analytical peak check: peak value reaches D and post-peak high slip drops off.
    let mut peak_val = 0.0f32;
    let mut peak_slip = 0.0f32;
    for step in 1..=400 {
        let s = step as f32 * 0.002;
        let y = c.evaluate(s);
        if y > peak_val {
            peak_val = y;
            peak_slip = s;
        }
    }
    let high_slip_val = c.evaluate(0.75);
    assert!(
        abs_f32(peak_val - c.peak) < 5.0e-4,
        "Pacejka peak {peak_val} != D={}",
        c.peak
    );
    assert!(
        (0.10..=0.30).contains(&peak_slip),
        "unexpected peak slip {peak_slip}"
    );
    assert!(
        high_slip_val < peak_val * 0.92,
        "expected Pacejka drop-off at high slip: peak={peak_val}, high={high_slip_val}"
    );

    // Closed-loop TireForceCallback test: measure lateral tire force at small, peak, and excessive
    // lateral slip angles and verify it matches Pacejka peak + drop-off + aligning torque.
    let sample_lat_force = |slip_angle: f32| {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        large_floor(&mut w, Vec3::ZERO);
        let speed = 15.0f32;
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.65);
        body.locked_axes = LockedAxes3d::LOCK_LIN_Y | LockedAxes3d::ROTATION_LOCKED;
        body.linear_velocity = Vec3::new(speed * sin(slip_angle), 0.0, speed * cos(slip_angle));
        let mut wheel = WheelDesc3d::new(Vec3::ZERO);
        wheel.suspension.preload = 3_000.0;
        wheel.tire.friction = 1.0;
        let mut desc = VehicleDesc3d::new(vec![wheel]);
        desc.wheels[0].suspension.rest_length = 0.30;
        let mut car = spawn_car(&mut w, 11, body, desc);
        car.set_friction_combiner(Some(Arc::new(|_: &WheelSurfaceContact| (1.0, 1.0))));
        car.set_tire_force_callback(Some(Arc::new(params)));
        car.step(&mut w, DT, VehicleInput::default()).unwrap();
        let ws = car.wheel_state(0).unwrap();
        (
            abs_f32(ws.lateral_force),
            ws.aligning_torque,
            ws.suspension_force,
        )
    };

    let (f_low, mz_low, fz_low) = sample_lat_force(0.04);
    let (f_peak, mz_peak, fz_peak) = sample_lat_force(0.22);
    let (f_high, _, fz_high) = sample_lat_force(0.75);
    assert!(
        f_peak / fz_peak > f_low / fz_low && f_peak / fz_peak > f_high / fz_high,
        "Pacejka closed-loop lateral normalized force should peak then drop: low={}, peak={}, high={}",
        f_low / fz_low,
        f_peak / fz_peak,
        f_high / fz_high
    );
    assert!(
        abs_f32(f_peak / fz_peak - abs_f32(params.evaluate_lateral(0.22))) < 0.05,
        "closed-loop Pacejka ratio {} diverged from analytical {}",
        f_peak / fz_peak,
        abs_f32(params.evaluate_lateral(0.22))
    );
    assert!(mz_low.is_finite() && abs_f32(mz_peak) > 20.0);
}

// ============================================================================
// Layer 2: Terrain & Coupling Torture
// ============================================================================

#[test]
fn torture_curb_climb_cylinder_vs_raycast_and_jump_bump_stop() {
    // 1. Sharp 0.14 m curb climb: CylinderCast sweeps smoothly onto the curb deck,
    //    whereas centerline Raycast experiences a sharp vertical discontinuity/snag.
    let climb_curb = |mode: WheelProbeMode| {
        let mut w = world();
        large_floor(&mut w, Vec3::ZERO);
        let curb = box_body(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(0.0, 0.07, 6.0)),
            Vec3::new(6.0, 0.07, 3.0),
            0.0,
        );
        let mut body = BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE, -2.0));
        body.linear_velocity = Vec3::Z * 4.5;
        let mut desc = car_desc(mode);
        for wheel in &mut desc.wheels {
            wheel.shoulder_radius = 0.04;
        }
        let mut car = spawn_car(&mut w, 12, body, desc);
        let mut peak_bump = 0.0f32;
        let mut hit_curb = false;
        for _ in 0..180 {
            car.step(
                &mut w,
                DT,
                VehicleInput {
                    throttle: 0.45,
                    ..Default::default()
                },
            )
            .unwrap();
            for i in 0..4 {
                let ws = car.wheel_state(i).unwrap();
                peak_bump = max_f32(peak_bump, ws.bump_impulse);
                hit_curb |= ws.contact_body == Some(curb);
            }
            if w.body_transform(car.chassis()).unwrap().p.z > 7.5 {
                break;
            }
        }
        let p = w.body_transform(car.chassis()).unwrap().p;
        (p.z, p.y, peak_bump, hit_curb)
    };
    let (cyl_z, cyl_y, cyl_bump, cyl_hit) = climb_curb(WheelProbeMode::CylinderCast);
    let (ray_z, _, ray_bump, _) = climb_curb(WheelProbeMode::Raycast);
    assert!(
        cyl_hit && cyl_z > 6.5 && cyl_y > RIDE + 0.08,
        "CylinderCast failed to climb 0.14m curb smoothly: z={cyl_z}, y={cyl_y}"
    );
    assert!(
        cyl_bump <= ray_bump + 50.0 && cyl_z >= ray_z - 0.5,
        "CylinderCast curb climb unexpected vs Raycast: cyl=({cyl_z},{cyl_bump}) ray=({ray_z},{ray_bump})"
    );

    // 2. High jump landing: bump_stop_compliance prevents chassis bottom-out.
    let mut w = world();
    large_floor(&mut w, Vec3::ZERO);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 2.4);
    body.linear_velocity = Vec3::new(0.0, -8.0, 4.0);
    let mut car = spawn_car(&mut w, 13, body, car_desc(WheelProbeMode::CylinderCast));
    let mut min_y = f32::MAX;
    let mut max_bump = 0.0f32;
    for _ in 0..180 {
        car.step(&mut w, DT, VehicleInput::default()).unwrap();
        let y = w.body_transform(car.chassis()).unwrap().p.y;
        min_y = baryx_foundation::math::min_f32(min_y, y);
        for i in 0..4 {
            max_bump = max_f32(max_bump, car.wheel_state(i).unwrap().bump_impulse);
        }
    }
    assert!(
        max_bump > 10.0,
        "expected bump stop impulse on hard jump landing"
    );
    assert!(
        min_y > 0.25,
        "chassis bottomed out on jump landing: min_y={min_y}"
    );
}

#[test]
fn torture_heavy_on_light_20_rubble_boxes_without_chassis_collapse() {
    let mut w = world();
    large_floor(&mut w, Vec3::ZERO);
    // Scatter 20 light dynamic rubble boxes (4 kg each, 300:1 mass ratio vs 1200 kg car).
    let mut rubble_ids = Vec::with_capacity(20);
    for i in 0..20usize {
        let row = (i / 2) as f32;
        let side = if i % 2 == 0 { -0.82 } else { 0.82 };
        let jitter = ((i * 7) % 5) as f32 * 0.04 - 0.08;
        let pos = Vec3::new(side + jitter, 0.06, 2.5 + row * 0.95);
        let id = box_body(
            &mut w,
            BodyDesc3d::dynamic_at(pos),
            Vec3::new(0.22, 0.06, 0.22),
            4.0,
        );
        rubble_ids.push(id);
    }

    let mut desc = car_desc(WheelProbeMode::SphereCast);
    desc.rubble_mass_ratio_threshold = 10.0;
    desc.min_solver_substeps = 8;
    desc.max_wheel_impulse = Some(160.0);
    let mut body = BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE, -1.5));
    body.linear_velocity = Vec3::Z * 6.0;
    let mut car = spawn_car(&mut w, 14, body, desc);

    let mut min_y = f32::MAX;
    let mut max_y = 0.0f32;
    let mut touched_rubble = false;
    for _ in 0..220 {
        car.step(
            &mut w,
            DT,
            VehicleInput {
                throttle: 0.45,
                ..Default::default()
            },
        )
        .unwrap();
        let pose = w.body_transform(car.chassis()).unwrap();
        let (v, omega) = w.body_velocity(car.chassis()).unwrap();
        assert!(pose.p.is_finite() && v.is_finite() && omega.is_finite());
        min_y = baryx_foundation::math::min_f32(min_y, pose.p.y);
        max_y = max_f32(max_y, pose.p.y);
        for i in 0..4 {
            if let Some(cb) = car.wheel_state(i).unwrap().contact_body
                && rubble_ids.contains(&cb)
            {
                touched_rubble = true;
            }
        }
        if pose.p.z > 15.0 {
            break;
        }
    }
    let end_p = w.body_transform(car.chassis()).unwrap().p;
    assert!(
        touched_rubble,
        "car should drive directly over rubble boxes"
    );
    assert!(end_p.z > 13.0, "car stalled on rubble: z={}", end_p.z);
    assert!(
        min_y > 0.45 && max_y < 1.25,
        "chassis dipped/collapsed or vaulted over rubble: y in [{min_y}, {max_y}]"
    );
    for id in rubble_ids {
        let p = w.body_transform(id).unwrap().p;
        let (v, _) = w.body_velocity(id).unwrap();
        assert!(p.is_finite() && v.is_finite() && v.length() < 40.0);
    }
}

#[test]
fn torture_self_righting_from_upside_down() {
    let mut w = world();
    large_floor(&mut w, Vec3::ZERO);
    let mut desc = car_desc(WheelProbeMode::Raycast);
    desc.self_righting = SelfRightingSettings {
        enabled: true,
        trigger_angle: 1.0,
        max_speed: 3.0,
        torque: 18_000.0,
        damping: 1_800.0,
    };
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.55);
    body.rotation = Quat::from_axis_angle(Vec3::Z, ::core::f32::consts::PI);
    let mut car = spawn_car(&mut w, 15, body, desc);

    for _ in 0..240 {
        car.step(&mut w, DT, VehicleInput::default()).unwrap();
    }
    let pose = w.body_transform(car.chassis()).unwrap();
    let up_y = pose.q.rotate(Vec3::Y).y;
    assert!(
        up_y > 0.95,
        "car failed to self-right from upside-down: up_y={up_y}, p={:?}",
        pose.p
    );
    assert!((0..4).all(|i| car.wheel_state(i).unwrap().grounded));
}

#[test]
fn torture_tractor_and_trailer_turning_without_jackknife_and_rollback() {
    let mut w = world();
    large_floor(&mut w, Vec3::ZERO);

    // Tractor at z = 0, rear hitch at local (0, 0, -1.6) => world z = -1.6.
    let mut tractor_body = BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE, 0.0));
    tractor_body.linear_velocity = Vec3::Z * 6.0;
    let mut tractor = spawn_car(&mut w, 20, tractor_body, car_desc(WheelProbeMode::Raycast));

    // Trailer at z = -3.8, front tongue anchor at local (0, 0, 2.2) => world z = -1.6.
    let trailer_wheels = [(-0.8, -0.8), (0.8, -0.8)]
        .into_iter()
        .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0.0, z)))
        .collect();
    let trailer_desc = VehicleDesc3d::new(trailer_wheels);
    let mut trailer_body = BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE, -3.8));
    trailer_body.enable_sleep = false;
    trailer_body.linear_velocity = Vec3::Z * 6.0;
    let trailer_id = box_body(&mut w, trailer_body, Vec3::new(0.75, 0.2, 1.5), 600.0);
    let mut trailer = VehicleController3d::register(&mut w, 21, trailer_id, trailer_desc).unwrap();

    let max_yaw = 0.85f32;
    let hitch_desc = TrailerHitchDesc3d {
        tractor_anchor: Vec3::new(0.0, 0.0, -1.6),
        trailer_anchor: Vec3::new(0.0, 0.0, 2.2),
        max_yaw_angle: max_yaw,
        max_pitch_angle: 0.45,
        max_roll_angle: 0.25,
        ..TrailerHitchDesc3d::default()
    };
    let _joint =
        couple_trailer_controllers(&mut w, &mut tractor, &mut trailer, hitch_desc).unwrap();

    let mut snap = World3dSnapshot::default();
    let mut max_observed_yaw = 0.0f32;
    for tick in 0..200 {
        if tick == 90 {
            w.capture_snapshot(&mut snap);
        }
        let cmd = VehicleInput {
            throttle: 0.45,
            steer: 0.65,
            ..Default::default()
        };
        tractor.prepare_step(&mut w, DT, cmd).unwrap();
        trailer
            .prepare_step(&mut w, DT, VehicleInput::default())
            .unwrap();
        w.step(DT).unwrap();

        let yaw = abs_f32(trailer_yaw_angle(&w, tractor.chassis(), trailer.chassis()).unwrap());
        max_observed_yaw = max_f32(max_observed_yaw, yaw);
        assert!(
            yaw <= max_yaw + 0.15,
            "tick {tick}: trailer jackknifed past limit {max_yaw}: yaw={yaw}"
        );
        // Verify hitch anchors remain coupled.
        let pa = w.body_transform(tractor.chassis()).unwrap();
        let pb = w.body_transform(trailer.chassis()).unwrap();
        let anchor_a = pa.p + pa.q.rotate(hitch_desc.tractor_anchor);
        let anchor_b = pb.p + pb.q.rotate(hitch_desc.trailer_anchor);
        assert!(
            (anchor_a - anchor_b).length() < 0.08,
            "tick {tick}: hitch separation {}",
            (anchor_a - anchor_b).length()
        );
    }
    let end_digest = digest(&w);
    assert!(
        max_observed_yaw > 0.15,
        "trailer should articulate during turn"
    );

    // Verify rollback bit-exactness of coupled tractor+trailer.
    w.restore_snapshot(&snap).unwrap();
    for _ in 90..200 {
        let cmd = VehicleInput {
            throttle: 0.45,
            steer: 0.65,
            ..Default::default()
        };
        tractor.prepare_step(&mut w, DT, cmd).unwrap();
        trailer
            .prepare_step(&mut w, DT, VehicleInput::default())
            .unwrap();
        w.step(DT).unwrap();
    }
    assert_eq!(digest(&w), end_digest);
}

// ============================================================================
// Layer 3: Motorcycle & Tracked Verification
// ============================================================================

#[test]
fn motorcycle_centripetal_lean_equilibrium_and_friction_combiner() {
    let mut w = world();
    large_floor(&mut w, Vec3::ZERO);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.71);
    body.enable_sleep = false;
    let id = box_body(&mut w, body, Vec3::new(0.18, 0.32, 0.76), 240.0);
    let mut bike = MotorcycleController3d::register(&mut w, 30, id, Default::default()).unwrap();
    bike.set_friction_combiner(Some(Arc::new(|_: &WheelSurfaceContact| (1.1, 1.1))));

    for tick in 0..270 {
        let input = if tick < 110 {
            MotorcycleInput3d {
                throttle: 0.7,
                ..Default::default()
            }
        } else {
            MotorcycleInput3d {
                throttle: 0.03,
                steer: 0.28,
                brake: 0.0,
            }
        };
        bike.step(&mut w, DT, input).unwrap();
    }
    let tel = bike.telemetry().unwrap();
    let (v, omega) = w.body_velocity(bike.chassis()).unwrap();
    let speed = v.length();
    let radius = speed / abs_f32(omega.y);
    let expected_tan = (speed * speed) / (G * radius);
    let actual_tan = tan(abs_f32(tel.lean_angle));
    assert!(
        tel.balance_active && abs_f32(actual_tan - expected_tan) < 0.06,
        "motorcycle lean tan(theta)={actual_tan} vs v^2/(gR)={expected_tan} (v={speed}, R={radius})"
    );
}

#[test]
fn tracked_tank_360_degree_counter_rotating_pivot_low_com_drift() {
    let mut w = world();
    large_floor(&mut w, Vec3::ZERO);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.69);
    body.enable_sleep = false;
    let id = box_body(&mut w, body, Vec3::new(0.88, 0.22, 1.5), 1600.0);
    let mut tank =
        TrackedVehicleController3d::register(&mut w, 31, id, Default::default()).unwrap();
    tank.set_friction_combiner(Some(Arc::new(|_: &WheelSurfaceContact| (1.0, 1.0))));

    let start = w.body_transform(tank.chassis()).unwrap().p;
    let mut prev_yaw = 0.0f32;
    let mut total_yaw = 0.0f32;
    let pivot = TrackedVehicleInput3d::from_throttle_steer(0.0, 0.8);
    for _ in 0..420 {
        tank.step(&mut w, DT, pivot).unwrap();
        let pose = w.body_transform(tank.chassis()).unwrap();
        let fwd = pose.q.rotate(Vec3::Z);
        let yaw = atan2(fwd.x, fwd.z);
        let mut dy = yaw - prev_yaw;
        if dy > ::core::f32::consts::PI {
            dy -= ::core::f32::consts::TAU;
        } else if dy < -::core::f32::consts::PI {
            dy += ::core::f32::consts::TAU;
        }
        total_yaw += abs_f32(dy);
        prev_yaw = yaw;
        if total_yaw >= ::core::f32::consts::TAU {
            break;
        }
    }
    let end = w.body_transform(tank.chassis()).unwrap().p;
    let com_drift = sqrt_f32((end.x - start.x).powi(2) + (end.z - start.z).powi(2));
    assert!(
        total_yaw >= ::core::f32::consts::TAU,
        "tank did not complete 360-deg pivot: total_yaw={total_yaw}"
    );
    assert!(
        com_drift < 0.15,
        "tank 360-deg pivot COM drift {com_drift} m exceeded 0.15 m"
    );
}

// ============================================================================
// Layer 4: Determinism (SIMD x Workers), Rollback & f64-world 50 km Parity
// ============================================================================

fn build_v04_combo_scene<P: WorldPos3 + 'static>(
    origin: P,
    simd_mode: SimdMode,
) -> (
    World3dCore<P>,
    VehicleController3d<P>,
    VehicleController3d<P>,
    AbsTcsEscAssist,
) {
    let mut w = World3dCore::<P>::try_with_config(
        -Vec3::Y * G,
        SolverConfig {
            simd_mode,
            ..Default::default()
        },
    )
    .unwrap();
    large_floor(&mut w, origin);
    // Light rubble box ahead of tractor.
    box_body(
        &mut w,
        BodyDesc3d::dynamic_at(origin.add_f32(Vec3::new(0.82, 0.06, 3.5))),
        Vec3::new(0.22, 0.06, 0.22),
        5.0,
    );

    let mut desc = car_desc(WheelProbeMode::CylinderCast);
    desc.aero = AeroSettings {
        drag_coefficient: 0.35,
        downforce_coefficient: 1.2,
        frontal_area: 2.2,
        air_density: 1.225,
        pressure_center_local: Vec3::new(0.0, 0.0, -0.1),
    };
    desc.rubble_mass_ratio_threshold = 10.0;
    desc.min_solver_substeps = 8;
    desc.max_wheel_impulse = Some(180.0);
    for wheel in &mut desc.wheels {
        wheel.tire.load_sensitivity = 0.22;
        wheel.tire.reference_load = MASS * G * 0.25;
        wheel.tire.pneumatic_trail = 0.035;
    }
    let mut tractor_body = BodyDesc3d::dynamic_at(origin.add_f32(Vec3::new(0.0, RIDE, 0.0)));
    tractor_body.linear_velocity = Vec3::Z * 8.0;
    let mut tractor = spawn_car(&mut w, 40, tractor_body, desc);
    tractor.set_friction_combiner(Some(Arc::new(|c: &WheelSurfaceContact| {
        let mu = if c.wheel_index < 2 { 0.95 } else { 0.85 };
        (mu, mu)
    })));
    tractor.set_tire_force_callback(Some(Arc::new(
        PacejkaTireParams::default().with_static_floor(0.1),
    )));

    let trailer_wheels = [(-0.8, -0.8), (0.8, -0.8)]
        .into_iter()
        .map(|(x, z)| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
            wheel.tire.pneumatic_trail = 0.025;
            wheel
        })
        .collect();
    let mut trailer_body = BodyDesc3d::dynamic_at(origin.add_f32(Vec3::new(0.0, RIDE, -3.8)));
    trailer_body.enable_sleep = false;
    trailer_body.linear_velocity = Vec3::Z * 8.0;
    let trailer_id = box_body(&mut w, trailer_body, Vec3::new(0.75, 0.2, 1.5), 600.0);
    let mut trailer =
        VehicleController3d::register(&mut w, 41, trailer_id, VehicleDesc3d::new(trailer_wheels))
            .unwrap();
    couple_trailer_controllers(
        &mut w,
        &mut tractor,
        &mut trailer,
        TrailerHitchDesc3d {
            tractor_anchor: Vec3::new(0.0, 0.0, -1.6),
            trailer_anchor: Vec3::new(0.0, 0.0, 2.2),
            ..TrailerHitchDesc3d::default()
        },
    )
    .unwrap();

    (w, tractor, trailer, AbsTcsEscAssist::default())
}

fn step_combo<P: WorldPos3 + 'static>(
    w: &mut World3dCore<P>,
    tractor: &mut VehicleController3d<P>,
    trailer: &mut VehicleController3d<P>,
    assist: &mut AbsTcsEscAssist,
    tick: usize,
    scheduler: &dyn TaskScheduler,
) {
    let cmd = VehicleInput {
        throttle: if tick < 40 { 0.7 } else { 0.0 },
        brake: if tick >= 40 { 0.85 } else { 0.0 },
        steer: if tick < 20 { 0.25 } else { -0.35 },
        ..Default::default()
    };
    tractor.prepare_step_with_hooks(w, DT, cmd, assist).unwrap();
    trailer
        .prepare_step(w, DT, VehicleInput::default())
        .unwrap();
    w.step_with_scheduler(DT, scheduler).unwrap();
}

#[cfg(feature = "std")]
#[test]
fn determinism_v04_combo_bit_exact_across_simd_modes_and_1_to_16_workers() {
    let run = |mode: SimdMode, workers: usize| {
        let (mut w, mut tractor, mut trailer, mut assist) = build_v04_combo_scene(Vec3::ZERO, mode);
        let scheduler = ScopedThreadScheduler::new(workers);
        (0..65)
            .map(|tick| {
                step_combo(
                    &mut w,
                    &mut tractor,
                    &mut trailer,
                    &mut assist,
                    tick,
                    &scheduler,
                );
                digest(&w)
            })
            .collect::<Vec<_>>()
    };
    let oracle = run(SimdMode::Scalar4, 1);
    assert_eq!(run(SimdMode::Auto, 1), oracle);
    for workers in 1..=16 {
        assert_eq!(
            run(SimdMode::Wide4, workers),
            oracle,
            "Wide4 workers={workers} diverged"
        );
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            run(SimdMode::Avx2, workers),
            oracle,
            "Avx2 workers={workers} diverged"
        );
    }
}

#[test]
fn rollback_v04_combo_restores_aligning_torque_and_all_telemetry_bits() {
    let (mut w, mut tractor, mut trailer, mut assist) =
        build_v04_combo_scene(Vec3::ZERO, SimdMode::Scalar4);
    let mut snap = World3dSnapshot::default();
    let mut trace = Vec::new();
    let mut nonzero_aligning = false;
    for tick in 0..70 {
        if tick == 25 {
            w.capture_snapshot(&mut snap);
        }
        if tick >= 25 {
            let wheels = std::array::from_fn::<_, 4, _>(|i| tractor.wheel_state(i).unwrap());
            nonzero_aligning |= wheels.iter().any(|ws| abs_f32(ws.aligning_torque) > 1.0);
            trace.push((digest(&w), wheels, tractor.drivetrain_state().unwrap()));
        }
        step_combo(
            &mut w,
            &mut tractor,
            &mut trailer,
            &mut assist,
            tick,
            &InlineScheduler,
        );
    }
    let end = digest(&w);
    assert!(
        nonzero_aligning,
        "expected nonzero aligning torque during turn"
    );

    w.restore_snapshot(&snap).unwrap();
    for (offset, (stamp, wheels, drive)) in trace.into_iter().enumerate() {
        assert_eq!(digest(&w), stamp, "digest mismatch at offset {offset}");
        assert_eq!(
            std::array::from_fn::<_, 4, _>(|i| tractor.wheel_state(i).unwrap()),
            wheels,
            "wheel telemetry mismatch at offset {offset}"
        );
        assert_eq!(tractor.drivetrain_state().unwrap(), drive);
        step_combo(
            &mut w,
            &mut tractor,
            &mut trailer,
            &mut assist,
            25 + offset,
            &InlineScheduler,
        );
    }
    assert_eq!(digest(&w), end);
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_world_50km_v04_combo_parity_binary_codec_and_rollback() {
    let origin = DVec3::new(50_000.123_456, 50_000.234_567, -50_000.345_678);
    let (mut w, mut tractor, mut trailer, mut assist) =
        build_v04_combo_scene(origin, SimdMode::Auto);
    for tick in 0..20 {
        step_combo(
            &mut w,
            &mut tractor,
            &mut trailer,
            &mut assist,
            tick,
            &InlineScheduler,
        );
    }
    let ws0 = tractor.wheel_state(0).unwrap();
    assert!(ws0.grounded);
    assert!((ws0.contact_point.y - origin.y).abs() < 1.0e-5);
    assert!(abs_f32(ws0.aligning_torque) > 0.5);

    let mut reg = CustomConstraintRegistry3d::new();
    tractor.register_codec(&mut reg).unwrap();
    trailer.register_codec(&mut reg).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state_with_registry(&mut bytes, &reg)
        .unwrap();
    let mut snap = World3dF64Snapshot::default();
    w.capture_snapshot(&mut snap);

    let run = |w: &mut World3dF64,
               tr: &mut VehicleController3dF64,
               tl: &mut VehicleController3dF64,
               asst: &mut AbsTcsEscAssist| {
        for tick in 20..55 {
            step_combo(w, tr, tl, asst, tick, &InlineScheduler);
        }
        (digest(w), tr.wheel_state(0).unwrap())
    };
    let expected = run(&mut w, &mut tractor, &mut trailer, &mut assist);

    w.decode_binary_state_with_registry(&bytes, &reg).unwrap();
    assert_eq!(
        run(&mut w, &mut tractor, &mut trailer, &mut assist),
        expected
    );

    w.restore_snapshot(&snap).unwrap();
    assert_eq!(
        run(&mut w, &mut tractor, &mut trailer, &mut assist),
        expected
    );
}

#[test]
fn validation_rejects_invalid_v04_settings_atomically() {
    let base = car_desc(WheelProbeMode::Raycast);
    let mutations: [fn(&mut VehicleDesc3d); 10] = [
        |d| d.aero.drag_coefficient = -0.1,
        |d| d.aero.downforce_coefficient = f32::NAN,
        |d| d.aero.pressure_center_local = Vec3::new(f32::INFINITY, 0.0, 0.0),
        |d| d.self_righting.trigger_angle = 4.0,
        |d| d.self_righting.torque = -10.0,
        |d| d.rubble_mass_ratio_threshold = -1.0,
        |d| d.min_solver_substeps = 65,
        |d| d.max_wheel_impulse = Some(0.0),
        |d| {
            d.wheels[0].tire.load_sensitivity = 0.2;
            d.wheels[0].tire.reference_load = 0.0;
        },
        |d| d.wheels[0].tire.pneumatic_trail = -0.01,
    ];
    for mutate in mutations {
        let mut desc = base.clone();
        mutate(&mut desc);
        assert!(desc.validate().is_err());
    }

    assert!(
        PacejkaTireParams {
            longitudinal: PacejkaCurve::new(10.0, 1.6, 1.0, 1.5),
            ..PacejkaTireParams::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        TrailerHitchDesc3d {
            max_yaw_angle: 4.0,
            ..TrailerHitchDesc3d::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        TrailerHitchDesc3d {
            break_force: Some(0.0),
            ..TrailerHitchDesc3d::default()
        }
        .validate()
        .is_err()
    );
    let mut w = world();
    let body = box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y),
        Vec3::splat(0.5),
        100.0,
    );
    assert!(attach_trailer_hitch(&mut w, body, body, TrailerHitchDesc3d::default()).is_err());
}
