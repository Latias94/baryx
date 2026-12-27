//! Step a leaning `MotorcycleController3d` and a ramp-climbing, pivot-turning
//! `TrackedVehicleController3d` together inside one deterministic `World3d`.

use baryx::d3::prelude::*;
use baryx::vehicle::{
    MotorcycleController3d, MotorcycleDesc3d, MotorcycleInput3d, SpringSettings,
    TrackedVehicleController3d, TrackedVehicleDesc3d, TrackedVehicleInput3d,
};

const DT: f32 = 1.0 / 60.0;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();

    // Level test pad plus a gentle 10-degree ramp in the tracked vehicle's lane.
    let ground = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))?;
    world.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(80.0, 0.25, 80.0))?)),
    )?;

    let mut ramp_desc = BodyDesc3d::static_at(Vec3::new(14.0, 0.55, 8.0));
    ramp_desc.rotation = Quat::from_axis_angle(Vec3::X, -0.16);
    let ramp = world.create_body(ramp_desc)?;
    world.attach_shape(
        ramp,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(3.5, 0.25, 6.0))?)),
    )?;

    // 1. Rear-driven leaning motorcycle on the left lane (x = -4 m).
    let bike_body = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-4.0, 0.88, -6.0)))?;
    let bike_half = Vec3::new(0.28, 0.26, 0.90);
    let mut bike_hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(bike_half)?));
    bike_hull.density = 210.0 / (8.0 * bike_half.x * bike_half.y * bike_half.z);
    world.attach_shape(bike_body, bike_hull)?;
    let mut bike_desc = MotorcycleDesc3d::default();
    // Equal static axle loads give about 8 cm of sag at 1.75 Hz.
    for wheel in [&mut bike_desc.front, &mut bike_desc.rear] {
        wheel.suspension.spring = SpringSettings::Frequency {
            frequency_hz: 1.75,
            damping_ratio: 0.7,
            sprung_mass: 105.0,
        };
    }
    let mut bike = MotorcycleController3d::register(&mut world, 1, bike_body, bike_desc)?;

    // 2. Skid-steered tracked vehicle on the right lane (x = +14 m).
    let tank_body = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(14.0, 0.92, -2.5)))?;
    let tank_half = Vec3::new(1.05, 0.35, 1.75);
    let mut tank_hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(tank_half)?));
    tank_hull.density = 2800.0 / (8.0 * tank_half.x * tank_half.y * tank_half.z);
    world.attach_shape(tank_body, tank_hull)?;
    let mut tank_desc = TrackedVehicleDesc3d::new(4, 1.9, 2.8);
    tank_desc.drive_torque = 3200.0;
    let mut tank = TrackedVehicleController3d::register(&mut world, 2, tank_body, tank_desc)?;

    let mut peak_lean = 0.0_f32;
    let mut peak_tank_y = 0.0_f32;
    let mut tank_forward_before_pivot = Vec3::Z;

    for tick in 0..330u32 {
        let bike_input = if tick < 45 {
            MotorcycleInput3d {
                brake: 0.4,
                ..Default::default()
            }
        } else if tick < 135 {
            MotorcycleInput3d {
                throttle: 0.75,
                ..Default::default()
            }
        } else {
            MotorcycleInput3d {
                throttle: 0.65,
                steer: 0.55,
                brake: 0.0,
            }
        };

        let tank_input = if tick < 45 {
            TrackedVehicleInput3d {
                left_brake: 0.5,
                right_brake: 0.5,
                ..Default::default()
            }
        } else if tick < 210 {
            TrackedVehicleInput3d::from_throttle_steer(0.85, 0.0)
        } else {
            // Neutral pivot turn: opposite track drives in place.
            TrackedVehicleInput3d::from_throttle_steer(0.0, 0.85)
        };

        if tick == 210 {
            tank_forward_before_pivot = world.body_transform(tank_body).unwrap().q.rotate(Vec3::Z);
        }

        bike.prepare_step(&mut world, DT, bike_input)?;
        tank.prepare_step(&mut world, DT, tank_input)?;
        world.step(DT)?;

        let bt = bike.telemetry(&world)?;
        if bt.lean_angle.abs() > peak_lean {
            peak_lean = bt.lean_angle.abs();
        }
        let ty = world.body_transform(tank_body).unwrap().p.y;
        if ty > peak_tank_y {
            peak_tank_y = ty;
        }
    }

    let bike_tel = bike.telemetry(&world)?;
    let tank_tel = tank.telemetry(&world)?;
    let tank_forward_after = world.body_transform(tank_body).unwrap().q.rotate(Vec3::Z);
    let pivot_cos = tank_forward_before_pivot.dot(tank_forward_after);

    assert!(
        peak_lean > 0.05 && bike_tel.balance_active,
        "motorcycle should actively lean through the turn: peak_lean={peak_lean} active={}",
        bike_tel.balance_active
    );
    assert!(
        peak_tank_y > 1.05,
        "tracked vehicle should climb the ramp: peak_tank_y={peak_tank_y}"
    );
    assert!(
        pivot_cos < 0.96,
        "tracked vehicle should pivot-turn on opposite tracks: dot={pivot_cos}"
    );

    println!(
        "bike_peak_lean_rad={peak_lean:.3} bike_balanced={} tank_peak_y={peak_tank_y:.3} tank_pivot_dot={pivot_cos:.3} tracks_grounded=({},{})",
        bike_tel.balance_active, tank_tel.left.grounded_wheels, tank_tel.right.grounded_wheels
    );
    Ok(())
}
