//! Probe an undulating road with four virtual wheels. The chassis faces +Z.

use baryx::{d3::prelude::*, vehicle::*};
use std::sync::Arc;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    // Each eighth row creates a 6 cm bump across the road.
    let heights = (0..64)
        .flat_map(|row| [if row % 8 == 0 { 0.06 } else { 0.0 }; 16])
        .collect();
    let road = HeightField3d::try_new(64, 16, Vec3::new(2.0, 1.0, 1.0), heights, None, None)?;
    let ground = world.create_body(BodyDesc3d::static_at(Vec3::new(-15.0, 0.0, -4.0)))?;
    world.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::HeightField(Arc::new(road))),
    )?;

    // Set the density from a 1,200 kg chassis and its full volume.
    let chassis = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.95))?;
    let half = Vec3::new(0.8, 0.2, 1.45);
    let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half)?));
    hull.density = 1200.0 / (8.0 * half.x * half.y * half.z);
    world.attach_shape(chassis, hull)?;

    // Front wheels steer. All four wheels probe bumps with a five-ray contact patch,
    // and the open differential drives the rear pair.
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)].map(|(x, z)| {
        let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
        wheel.steer = z > 0.0;
        wheel.probe = WheelProbeMode::MultiRayPatch;
        wheel
    });
    let mut desc = VehicleDesc3d::new(wheels.into());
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
    let mut car = VehicleController3d::register(&mut world, 1, chassis, desc)?;
    for (phase, ticks, throttle, steer, brake) in [
        ("settle", 120, 0.0, 0.0, 0.0),
        ("accelerate", 90, 1.0, 0.0, 0.0),
        ("turn", 45, 0.9, 0.5, 0.0),
        ("brake", 120, 0.0, 0.0, 1.0),
    ] {
        let input = VehicleInput {
            throttle,
            steer,
            brake,
            ..Default::default()
        };
        // step advances both the controller and the world once.
        for _ in 0..ticks {
            car.step(&mut world, 1.0 / 60.0, input)?;
        }
        let p = world.body_transform(chassis).unwrap().p;
        let speed = world.body_velocity(chassis).unwrap().0.length();
        println!(
            "phase={phase} speed_mps={speed:.2} xyz=({:.2},{:.2},{:.2}) front_load_n={:.0}",
            p.x,
            p.y,
            p.z,
            car.wheel_state(&world, 0)?.suspension_force
        );
    }
    Ok(())
}
