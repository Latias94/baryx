//! Isolated allocator regression for sweeps that spill their inline hit buffer.

#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use baryx_3d::{core::disjoint::CountingSystem, *};
use baryx_vehicle::*;

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[test]
fn warm_dense_convex_wheel_probes_never_allocate_or_reallocate() {
    const HITS: usize = 28;
    const DT: f32 = 1.0 / 60.0;
    for mode in [WheelProbeMode::SphereCast, WheelProbeMode::CylinderCast] {
        let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        world.reserve_rollback_capacity(32, 32, 64, 1).unwrap();
        let deck = Shape3d::Box(Box3d::try_new(Vec3::new(2.0, 0.125, 2.0)).unwrap());
        for _ in 0..HITS {
            let ground = world
                .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.125))
                .unwrap();
            world
                .attach_shape(ground, ShapeDesc3d::new(deck.clone()))
                .unwrap();
        }
        let mut body = BodyDesc3d::dynamic_at(Vec3::Y * 0.7);
        body.enable_sleep = false;
        body.locked_axes = LockedAxes3d::LOCK_LIN_Y | LockedAxes3d::ROTATION_LOCKED;
        let chassis = world.create_body(body).unwrap();
        let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.125)).unwrap()));
        hull.density = 1024.0;
        world.attach_shape(chassis, hull).unwrap();
        let mut wheel = WheelDesc3d::new(Vec3::ZERO);
        wheel.probe = mode;
        let wheel_shape = if mode == WheelProbeMode::SphereCast {
            Shape3d::Sphere(Sphere3d::try_new(wheel.radius).unwrap())
        } else {
            Shape3d::Cylinder(Cylinder3d::try_new(wheel.width * 0.5, wheel.radius).unwrap())
        };
        let mut hits = 0;
        world
            .sync_queries()
            .unwrap()
            .cast_shape_with_scratch(
                &wheel_shape,
                BodyPose3d::new(
                    body.position,
                    Quat::from_axis_angle(-Vec3::Z, std::f32::consts::FRAC_PI_2),
                ),
                -Vec3::Y * wheel.suspension.max_length,
                QueryFilter3d {
                    exclude_body: Some(chassis),
                    ..QueryFilter3d::ALL
                },
                &mut ShapeCastScratch3d::default(),
                |_| {
                    hits += 1;
                    true
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(hits, HITS, "{mode:?}");
        let mut vehicle =
            VehicleController3d::register(&mut world, 1, chassis, VehicleDesc3d::new(vec![wheel]))
                .unwrap();
        let mut advance = || {
            vehicle
                .step(&mut world, DT, VehicleInput::default())
                .unwrap();
            let contact = vehicle.wheel_state(&world, 0).unwrap();
            assert!(contact.grounded && contact.suspension_force > 0.0);
        };
        for _ in 0..16 {
            advance();
        }
        let before = COUNTER.counts();
        for _ in 0..100 {
            advance();
        }
        assert_eq!(
            COUNTER.counts(),
            before,
            "{mode:?} allocations and reallocations"
        );
    }
}
