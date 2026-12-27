#![forbid(unsafe_code)]
use super::*;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
}

fn drive(mode: WheelProbeMode, seeds: std::ops::Range<u64>) {
    for seed in seeds {
        let mut rng = SplitMix64(seed);
        let mut w = world();
        floor(&mut w);
        let bump = box_body(
            &mut w,
            BodyDesc3d::static_at(Vec3::Z * 1.85),
            Vec3::new(3., 0.045, 0.25),
            0.,
        );
        let mut chassis = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
        chassis.linear_velocity = Vec3::Z * 6.;
        let mut car = car(&mut w, chassis, settings(mode));
        let mut crossed = false;
        let inputs: Vec<_> = (0..24)
            .map(|_| VehicleInput {
                throttle: rng.unit(),
                steer: rng.unit() * 2. - 1.,
                brake: if rng.unit() < 0.25 { rng.unit() } else { 0. },
                handbrake: if rng.unit() < 0.125 { 1. } else { 0. },
                ..Default::default()
            })
            .collect();
        let mut snapshot = World3dSnapshot::default();
        let mut trace = Vec::new();
        for replay in [false, true] {
            if replay {
                w.restore_snapshot(&snapshot).unwrap();
            }
            let mut grounded = false;
            for (tick, &input) in inputs.iter().enumerate().skip(if replay { 12 } else { 0 }) {
                if !replay && tick == 12 {
                    w.capture_snapshot(&mut snapshot);
                }
                car.step(&mut w, DT, input)
                    .unwrap_or_else(|e| panic!("{mode:?} seed={seed} tick={tick}: {e:?}"));
                grip_is_bounded(&w, &car);
                let chassis = w.body_transform(car.chassis()).unwrap();
                assert!(chassis.p.is_finite() && chassis.q.is_finite());
                let wheels = std::array::from_fn::<_, 4, _>(|i| car.wheel_state(&w, i).unwrap());
                for wheel in &wheels {
                    let t = wheel.world_wheel_transform;
                    assert!(t.p.is_finite() && t.q.is_finite());
                    grounded |= wheel.grounded;
                    crossed |= wheel.contact_body == Some(bump);
                }
                let frame = (
                    w.state_digest(DigestMode::ExactInternal).unwrap(),
                    chassis,
                    wheels,
                    car.drivetrain_state(&w).unwrap(),
                );
                if replay {
                    assert_eq!(frame, trace[tick], "{mode:?} seed={seed} tick={tick}");
                } else {
                    trace.push(frame);
                }
            }
            assert!(grounded);
        }
        assert!(crossed, "{mode:?} seed={seed}");
    }
}

#[test]
fn ray_driving_replay_seeds_0_1() {
    drive(WheelProbeMode::Raycast, 0..2);
}

#[test]
fn ray_driving_replay_seeds_2_3() {
    drive(WheelProbeMode::Raycast, 2..4);
}

#[test]
fn sphere_driving_replay_seeds_0_1() {
    drive(WheelProbeMode::SphereCast, 0..2);
}

#[test]
fn sphere_driving_replay_seeds_2_3() {
    drive(WheelProbeMode::SphereCast, 2..4);
}

#[test]
fn cylinder_driving_replay_seeds_0_1() {
    drive(WheelProbeMode::CylinderCast, 0..2);
}

#[test]
fn cylinder_driving_replay_seeds_2_3() {
    drive(WheelProbeMode::CylinderCast, 2..4);
}

#[test]
fn rejected_descriptors_and_driver_inputs_are_atomic() {
    use PhysicsError::{InvalidHandle, InvalidParameter, NonFinite};
    for mode in MODES {
        let mut w = world();
        floor(&mut w);
        let id = box_body(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
            Vec3::new(0.8, 0.2, 1.45),
            MASS,
        );
        let digest = |w: &World3d| w.state_digest(DigestMode::ExactInternal).unwrap();
        let before = digest(&w);
        for i in 0..3 {
            let mut desc = settings(mode);
            let wheel = &mut desc.wheels[3];
            match i {
                0 => wheel.radius = -1.,
                1 => wheel.suspension.min_length = -1.,
                _ => wheel.tire.friction = -1.,
            }
            assert_eq!(
                VehicleController3d::register(&mut w, 7, id, desc).err(),
                Some(InvalidParameter)
            );
            assert_eq!(digest(&w), before);
        }
        let mut car = VehicleController3d::register(&mut w, 7, id, settings(mode)).unwrap();
        car.step(&mut w, DT, VehicleInput::default()).unwrap();
        let telemetry = |w: &World3d, c: &VehicleController3d| {
            (
                c.drivetrain_state(w).unwrap(),
                std::array::from_fn::<_, 4, _>(|i| c.wheel_state(w, i).unwrap()),
            )
        };
        let saved = telemetry(&w, &car);
        for i in 0..6 {
            let mut input = VehicleInput::default();
            let mut dt = DT;
            match i {
                0 => input.throttle = f32::NAN,
                1 => input.brake = f32::NAN,
                2 => input.steer = f32::NAN,
                3 => input.handbrake = f32::NAN,
                4 => dt = -DT,
                _ => w.destroy_body(id).unwrap(),
            }
            let before = digest(&w);
            let error = match i {
                4 => InvalidParameter,
                5 => InvalidHandle,
                _ => NonFinite,
            };
            assert_eq!(car.step(&mut w, dt, input), Err(error));
            assert_eq!(digest(&w), before);
            if i == 5 {
                assert_eq!(car.drivetrain_state(&w), Err(InvalidHandle));
            } else {
                assert_eq!(telemetry(&w, &car), saved);
            }
        }
    }
}
