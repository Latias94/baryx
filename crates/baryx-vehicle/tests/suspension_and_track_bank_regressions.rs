//! Moving supports, damped suspension and resolved track bank limits.
#![forbid(unsafe_code)]
use baryx_3d::{
    BodyDesc3d, BodyId, Box3d, PhysicsError, Quat, Shape3d, ShapeDesc3d, Vec3, World3d,
};
use baryx_vehicle::{MotorcycleController3d, MotorcycleInput3d, TrackedVehicleDesc3d};

const DT: f32 = 1. / 60.;
fn bike(height: f32, deck_speed: f32, velocity: Vec3) -> (World3d, MotorcycleController3d, BodyId) {
    let mut world = World3d::new();
    world.set_gravity(-Vec3::Y * 9.81).unwrap();
    let deck = world
        .create_body(BodyDesc3d::kinematic_at(-Vec3::Y * 0.25))
        .unwrap();
    let chassis = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * height))
        .unwrap();
    for (body, half) in [
        (deck, Vec3::new(10., 0.25, 10.)),
        (chassis, Vec3::new(0.18, 0.32, 0.76)),
    ] {
        let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
        shape.density = 240.;
        world.attach_shape(body, shape).unwrap();
    }
    world
        .set_body_linear_velocity(deck, Vec3::Z * deck_speed)
        .unwrap();
    world.set_body_linear_velocity(chassis, velocity).unwrap();
    let bike =
        MotorcycleController3d::register(&mut world, 1, chassis, Default::default()).unwrap();
    (world, bike, deck)
}
fn steer() -> MotorcycleInput3d {
    MotorcycleInput3d {
        steer: 0.6,
        ..Default::default()
    }
}
#[test]
fn motorcycle_parked_on_moving_ferry_stays_upright() {
    let (mut world, mut bike, _) = bike(0.71, 20., Vec3::Z * 20.);
    bike.prepare_step(&mut world, DT, steer()).unwrap();
    let t = bike.telemetry(&world).unwrap();
    assert!(t.front.grounded && t.rear.grounded);
    assert_eq!(t.target_lean_angle, 0.);
    assert_eq!(t.filtered_lean_angle, 0.);
    assert_eq!(
        t.front.steer_angle,
        steer().steer * bike.descriptor().max_steer_angle
    );
    world.step(DT).unwrap();
    for _ in 0..60 {
        bike.step(&mut world, DT, steer()).unwrap();
        assert!(bike.telemetry(&world).unwrap().lean_angle.abs() < 1e-3);
    }
}
#[test]
fn turntable_motion_does_not_bias_lean_or_lock() {
    let sample = |yaw: f32| {
        let (mut world, mut bike, deck) = bike(0.71, 0., Vec3::ZERO);
        world
            .set_body_transform(deck, Vec3::new(2., -0.25, 0.), Quat::IDENTITY)
            .unwrap();
        // Seed a solved resultant so the yaw feedback term is active.
        bike.step(&mut world, DT, Default::default()).unwrap();
        assert!(bike.telemetry(&world).unwrap().front.suspension_force > 0.);
        world
            .set_body_angular_velocity(deck, Vec3::Y * yaw)
            .unwrap();
        world
            .set_body_angular_velocity(bike.chassis(), Vec3::Y * yaw)
            .unwrap();
        world
            .set_body_linear_velocity(bike.chassis(), Vec3::Z * (4. + 2. * yaw))
            .unwrap();
        bike.prepare_step(&mut world, DT, steer()).unwrap();
        let t = bike.telemetry(&world).unwrap();
        assert!(t.target_lean_angle > 0.);
        [t.target_lean_angle, t.front.steer_angle].map(f32::to_bits)
    };
    assert_eq!(sample(0.), sample(2.));
}

#[test]
fn motorcycle_supported_filter_matches_damped_load_over_bump() {
    for (height, vy, supported) in [(0.84, -3., true), (0.71, 3., false), (1.5, -3., false)] {
        let (mut world, mut bike, _) = bike(height, 0., Vec3::new(0., vy, 8.));
        bike.prepare_step(&mut world, DT, steer()).unwrap();
        let t = bike.telemetry(&world).unwrap();
        assert_eq!(t.front.grounded, height < 1.);
        assert_eq!(t.front.suspension_force > 0., height < 0.8);
        assert_eq!(t.target_lean_angle > 0., supported);
        assert_eq!(t.filtered_lean_angle > 0., supported);
    }
}
#[test]
fn tracked_vehicle_rejects_overridden_bank_brake_inertia_drag_overflow() {
    for start in [0, 2] {
        for mode in 0..5 {
            let mut d = TrackedVehicleDesc3d::new(2, 1.8, 2.6);
            let mut w = d.roadwheel;
            w.radius = if mode < 2 { 2. } else { 0.5 };
            w.inertia = 1.;
            match mode {
                0 => w.brake_torque = f32::MAX * 0.75,
                1 => w.inertia = f32::MAX * 0.75,
                2 => w.brake_torque = f32::MAX * 0.375,
                3 => w.inertia = f32::MAX * 0.1875,
                _ => w.angular_damping = f32::MAX * 0.1875,
            }
            d.wheels[start] = Some(w);
            d.validate().unwrap();
            d.wheels[start + 1] = Some(w);
            assert_eq!(
                d.validate(),
                Err(PhysicsError::NonFinite),
                "bank {start} mode {mode}"
            );
        }
    }
    let mut d = TrackedVehicleDesc3d::default();
    d.wheels.fill(Some(d.roadwheel));
    d.roadwheel.brake_torque = f32::MAX;
    d.validate().unwrap();
}
