//! Isolated allocator test including the world, control, terrain queries and rollback.

#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use std::sync::Arc;

use baryx_3d::{core::disjoint::CountingSystem, *};
use baryx_vehicle::*;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn warmed_vehicle_step_snapshot_and_restore_do_not_allocate() {
    for mode in [
        WheelProbeMode::Raycast,
        WheelProbeMode::SphereCast,
        WheelProbeMode::CylinderCast,
    ] {
        let mut world = World3d::new();
        world.reserve_rollback_capacity(8, 8, 16, 12).unwrap();
        let ground = world
            .create_body(BodyDesc3d::static_at(Vec3::new(-8.0, 0.0, -8.0)))
            .unwrap();
        let terrain =
            HeightField3d::try_new(5, 5, Vec3::splat(4.0), vec![0.0; 25], None, None).unwrap();
        world
            .attach_shape(
                ground,
                ShapeDesc3d::new(Shape3d::HeightField(Arc::new(terrain))),
            )
            .unwrap();
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.66);
        body.enable_sleep = false;
        let id = world.create_body(body).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.8, 0.2, 1.45)).unwrap(),
        ));
        shape.density = 650.0;
        world.attach_shape(id, shape).unwrap();
        let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)].map(|(x, z)| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
            wheel.probe = mode;
            wheel.steer = z > 0.0;
            wheel.driven = z < 0.0;
            wheel
        });
        let mut desc = VehicleDesc3d::new(wheels.into());
        desc.differentials.push(DifferentialDesc {
            left: 2,
            right: 3,
            kind: DifferentialKind::Open,
            torque_share: 1.0,
        });
        let mut vehicle = VehicleController3d::register(&mut world, 1, id, desc).unwrap();
        let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(4).unwrap();
        let mut advance = || {
            vehicle
                .step(
                    &mut world,
                    1.0 / 60.0,
                    VehicleInput {
                        throttle: 0.45,
                        steer: 0.12,
                        ..Default::default()
                    },
                )
                .unwrap();
            let tick = world.step_index();
            world.capture_snapshot(ring.capture_slot_for_step(tick));
            world
                .restore_snapshot(ring.find_step(tick).unwrap())
                .unwrap();
            assert_eq!(vehicle.wheel_state(0).unwrap().contact_body, Some(ground));
        };
        for _ in 0..32 {
            advance();
        }
        let before = COUNTER.counts();
        for _ in 0..100 {
            advance();
        }
        assert_eq!(COUNTER.counts(), before, "{mode:?}");
        assert!(world.body_transform(id).unwrap().p.z > 1.0, "{mode:?}");
    }
}
