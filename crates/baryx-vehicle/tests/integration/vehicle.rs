//! Public API vehicle integration and replay gates.

use std::sync::Arc;

use baryx_3d::*;
use baryx_vehicle::*;

mod atomic;
mod contact_regressions;
mod driving;
mod fuzz;
mod island;
mod probe_polish;
mod probe_regressions;
mod replay;
mod specialized;
mod validation;
mod world_owned;

const DT: f32 = 1.0 / 60.0;
const MASS: f32 = 1200.0;
const STIFFNESS: f32 = 32_000.0;
const G: f32 = 9.81;
const RIDE: f32 = 0.35 + 0.4 - MASS * G / (4.0 * STIFFNESS);

const MODES: [WheelProbeMode; 3] = [
    WheelProbeMode::Raycast,
    WheelProbeMode::SphereCast,
    WheelProbeMode::CylinderCast,
];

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

fn floor(w: &mut World3d) -> BodyId {
    box_body(
        w,
        BodyDesc3d::static_at(-Vec3::Y * 0.5),
        Vec3::new(80.0, 0.5, 80.0),
        0.0,
    )
}

fn bridge(w: &mut World3d, mass: f32, com: Vec3) -> ArticulationLinkId {
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(mass, com, Vec3::splat(10. * mass))),
        Transform3::IDENTITY,
    )
    .unwrap();
    let tree = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(tree, 0).unwrap();
    let mut plank = box_shape(Vec3::new(4., 0.1, 8.), 0.);
    plank.local_transform.p = Vec3::new(0., -0.1, 3.);
    w.attach_articulation_shape(link, plank).unwrap();
    let lift = Vec3::Y * (mass * G);
    w.set_articulation_link_external_wrench(
        link,
        SpatialVec6 {
            linear: lift,
            angular: com.cross(lift),
        },
    )
    .unwrap();
    link
}

fn terrain(w: &mut World3d, origin: Vec3, rows: u32, height: impl Fn(u32) -> f32) -> BodyId {
    let cols = 8;
    let heights = (0..rows).flat_map(|z| [height(z); 8]).collect();
    let grid =
        HeightField3d::try_new(rows, cols, Vec3::new(2.0, 1.0, 1.0), heights, None, None).unwrap();
    let id = w.create_body(BodyDesc3d::static_at(origin)).unwrap();
    w.attach_shape(id, ShapeDesc3d::new(Shape3d::HeightField(Arc::new(grid))))
        .unwrap();
    id
}

fn settings(probe: WheelProbeMode) -> VehicleDesc3d {
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)]
        .into_iter()
        .enumerate()
        .map(|(i, (x, z))| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
            wheel.probe = probe;
            wheel.steer = i < 2;
            wheel.handbrake_torque = if i >= 2 { 2200.0 } else { 0.0 };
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

fn car<P: WorldPos3 + 'static>(
    w: &mut World3dCore<P>,
    mut body: BodyDesc3d<P>,
    desc: VehicleDesc3d,
) -> VehicleController3d<P> {
    body.enable_sleep = false;
    let id = box_body(w, body, Vec3::new(0.8, 0.2, 1.45), MASS);
    VehicleController3d::register(w, 0x63617231, id, desc).unwrap()
}

fn advance(w: &mut World3d, car: &mut VehicleController3d, ticks: usize, input: VehicleInput) {
    for _ in 0..ticks {
        car.step(w, DT, input).unwrap();
    }
}

fn position(w: &World3d, car: &VehicleController3d) -> Vec3 {
    w.body_transform(car.chassis()).unwrap().p
}

fn velocity(w: &World3d, car: &VehicleController3d) -> Vec3 {
    w.body_velocity(car.chassis()).unwrap().0
}

#[track_caller]
fn near(actual: f32, expected: f32, epsilon: f32) {
    assert!(
        (actual - expected).abs() <= epsilon,
        "{actual} differs from {expected} by more than {epsilon}"
    );
}

#[track_caller]
fn grip_is_bounded(w: &World3d, car: &VehicleController3d) {
    for (i, desc) in car.descriptor().wheels.iter().enumerate() {
        let s = car.wheel_state(w, i).unwrap();
        let long = f64::from(s.longitudinal_force);
        let lat = f64::from(s.lateral_force);
        let budget = f64::from(desc.tire.friction) * f64::from(s.suspension_force);
        assert!(
            long * long + lat * lat <= budget * budget,
            "wheel {i}: ({long}, {lat}) exceeds {budget}"
        );
    }
}

#[test]
fn equilibrium_on_flat_floor_and_heightfield() {
    for (mode, grid) in MODES
        .into_iter()
        .flat_map(|mode| [false, true].map(|grid| (mode, grid)))
    {
        let mut w = world();
        let ground = if grid {
            terrain(&mut w, Vec3::new(-7.0, 0.0, -9.0), 25, |_| 0.0)
        } else {
            floor(&mut w)
        };
        let mut car = car(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * 1.35),
            settings(mode),
        );
        advance(&mut w, &mut car, 240, VehicleInput::default());

        let settled = position(&w, &car);
        near(settled.y, RIDE, 5.0e-5);
        for _ in 0..60 {
            car.step(&mut w, DT, VehicleInput::default()).unwrap();
            assert!(
                (position(&w, &car) - settled).length() < 2.0e-5,
                "{mode:?} terrain={grid}"
            );
            assert!(
                velocity(&w, &car).length() < 3.0e-5,
                "{mode:?} terrain={grid}"
            );
        }
        for i in 0..4 {
            let wheel = car.wheel_state(&w, i).unwrap();
            assert!(wheel.grounded);
            assert_eq!(wheel.contact_body, Some(ground));
            near(wheel.compression, MASS * G / (4.0 * STIFFNESS), 5.0e-5);
            near(wheel.suspension_force, MASS * G / 4.0, 2.0);
            near(wheel.world_wheel_transform.p.y, 0.35, 6.0e-5);
        }
    }
}

#[test]
fn probes_exclude_chassis_and_sensors_in_all_modes() {
    for mode in MODES {
        let mut w = world();
        let ground = floor(&mut w);
        let sensor_body = w
            .create_body(BodyDesc3d::static_at(Vec3::Y * 0.22))
            .unwrap();
        let mut sensor = box_shape(Vec3::new(2.0, 0.05, 2.0), 0.0);
        sensor.is_sensor = true;
        w.attach_shape(sensor_body, sensor).unwrap();
        let mut car = car(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
            settings(mode),
        );
        car.prepare_step(&mut w, DT, VehicleInput::default())
            .unwrap();
        for i in 0..4 {
            assert_eq!(car.wheel_state(&w, i).unwrap().contact_body, Some(ground));
        }
    }
}

#[test]
fn reconciliation_changes_spin_without_differentiating_compression() {
    let run = |compression| {
        let mut w = world();
        floor(&mut w);
        let mut car = car(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
            settings(MODES[0]),
        );
        advance(&mut w, &mut car, 3, VehicleInput::default());
        let mut pose = w.body_transform(car.chassis()).unwrap();
        pose.p.x += 0.003;
        let samples = [WheelCorrection3d {
            compression,
            spin_angle: 0.3,
            angular_velocity: 0.5,
        }; 4];
        let gear = car.drivetrain_state(&w).unwrap();
        let ground = car.wheel_state(&w, 0).unwrap().contact_body;
        assert!(ground.is_some());
        let policy = ReconcilePolicy::default();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        let mut bad = samples;
        bad[3].compression = f32::NAN;
        assert!(
            car.reconcile_state(&mut w, pose, Vec3::ZERO, Vec3::ZERO, &bad, policy)
                .is_err()
        );
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        assert_eq!(
            car.reconcile_state(&mut w, pose, Vec3::ZERO, Vec3::ZERO, &samples, policy),
            Ok(ReconcileOutcome::SoftReconciled)
        );
        assert_eq!(w.body_transform(car.chassis()), Some(pose));
        assert_eq!(car.drivetrain_state(&w).unwrap(), gear);
        let wheel = car.wheel_state(&w, 0).unwrap();
        assert_eq!(wheel.contact_body, ground);
        assert_eq!(
            (wheel.angular_velocity, wheel.spin_angle, wheel.compression),
            (0.5, 0.3, compression)
        );
        assert_eq!(
            wheel.world_wheel_transform,
            car.wheel_transform(&w, 0).unwrap()
        );
        car.prepare_step(&mut w, DT, VehicleInput::default())
            .unwrap();
        car.wheel_state(&w, 0).unwrap().suspension_force
    };
    let load = run(0.01);
    assert!(load > 0.);
    assert_eq!(load, run(0.25));
}
