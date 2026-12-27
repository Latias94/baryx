//! One process owns the allocation counter, including snapshot replay.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_3d::{
    BodyDesc3d, Box3d, Quat, Shape3d, ShapeDesc3d, SolverConfig, Vec3, World3d, World3dSnapshot,
};
use baryx_core::disjoint::CountingSystem;
use baryx_vehicle::*;
use std::sync::Arc;
#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();
const DT: f32 = 1. / 60.;
const ID: u32 = 70001;
fn scene(height: f32, surface: VehicleSurface3d) -> (World3d, VehicleController3d) {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            hit_event_speed_threshold: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = world
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))
        .unwrap();
    let mut road = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(20., 0.25, 20.)).unwrap(),
    ));
    road.user_data = ID.into();
    road.enable_hit_events = true;
    world.attach_shape(floor, road).unwrap();
    let id = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * height))
        .unwrap();
    let mut hull = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.8, 0.2, 1.5)).unwrap(),
    ));
    hull.density = 600.;
    hull.enable_hit_events = true;
    world.attach_shape(id, hull).unwrap();
    let wheels = [(-0.8, -1.), (0.8, -1.), (-0.8, 1.), (0.8, 1.)]
        .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0., z)));
    let mut desc = VehicleDesc3d::new(wheels.into());
    desc.air_control = AirControl3d {
        pitch_torque: 1e6,
        roll_torque: 1e6,
        yaw_torque: 1e6,
        max_angular_speed: 2.,
        enabled: true,
    };
    desc.surface_table = Some(Arc::new(
        VehicleSurfaceTable3d::new(
            vec![surface, VehicleSurface3d::default()],
            Default::default(),
        )
        .unwrap(),
    ));
    let car = VehicleController3d::register(&mut world, 3, id, desc).unwrap();
    (world, car)
}
#[test]
fn vehicle_surface_feedback_rollback_and_air_control() {
    use VehicleFeedbackKind3d::*;
    let surface = VehicleSurface3d {
        material_id: ID,
        effect_id: 92,
        longitudinal_grip: 0.25,
        lateral_grip: 0.75,
        rolling_resistance: 0.2,
        viscous_drag: 25.,
        sinkage: 0.02,
    };
    assert!(VehicleSurfaceTable3d::new(vec![surface; 2], surface).is_err());
    let (mut world, mut car) = scene(0.65, surface);
    assert_eq!(
        car.descriptor().surface_table.as_ref().unwrap().lookup(55),
        VehicleSurface3d::default()
    );
    let mut saved = World3dSnapshot::default();
    world.capture_snapshot(&mut saved);
    let input = VehicleInput {
        air_pitch: 5.,
        ..Default::default()
    };
    let mut advance = || {
        world.restore_snapshot(&saved).unwrap();
        car.step(&mut world, DT, input).unwrap();
        let feedback = car.feedback_events(&world).unwrap();
        assert_eq!(feedback.events().len(), 4);
        for (i, event) in feedback.events().iter().enumerate() {
            assert_eq!(
                (event.kind, event.wheel, event.material_id, event.effect_id),
                (WheelTouchdown, Some(i as u8), ID, 92)
            );
        }
        let w = car.wheel_state(&world, 0).unwrap();
        assert_eq!(w.effect_id, 92);
        assert!((w.suspension_length - 0.32).abs() < 1e-5);
        assert!(w.grip[0] > 0. && w.grip[0] < w.grip[1]);
        assert!(world.body_velocity(car.chassis()).unwrap().1.length() < 0.01);
        car.step(&mut world, DT, input).unwrap();
        assert!(car.feedback_events(&world).unwrap().events().is_empty());
        feedback
    };
    let first = advance();
    for _ in 0..5 {
        advance();
    }
    let counts = COUNTER.counts();
    for _ in 0..32 {
        assert_eq!(advance().events(), first.events());
    }
    assert_eq!(counts, COUNTER.counts());
    let id = car.chassis();
    world
        .set_body_transform(id, Vec3::Y * 5., Quat::IDENTITY)
        .unwrap();
    world.set_body_velocity(id, Vec3::ZERO, Vec3::ZERO).unwrap();
    car.step(&mut world, DT, input).unwrap();
    let lift = car.feedback_events(&world).unwrap();
    assert_eq!(lift.events().len(), 4);
    assert!(
        lift.events()
            .iter()
            .all(|e| e.kind == WheelLiftOff && e.effect_id == 92)
    );
    for _ in 0..10 {
        car.step(&mut world, DT, input).unwrap();
        assert!(car.feedback_events(&world).unwrap().events().is_empty());
        let w = world.body_velocity(id).unwrap().1;
        assert!(w.x > 0. && w.length() <= 2.001, "{w:?}");
    }
    let high_drag = VehicleSurface3d {
        viscous_drag: 1e9,
        rolling_resistance: 1e5,
        longitudinal_grip: 0.,
        lateral_grip: 0.,
        ..surface
    };
    for speed in [0., 0.01, -0.01] {
        let (mut world, mut car) = scene(0.65, high_drag);
        world
            .set_body_linear_velocity(car.chassis(), Vec3::Z * speed)
            .unwrap();
        car.step(&mut world, DT, Default::default()).unwrap();
        let end = world.body_velocity(car.chassis()).unwrap().0.z;
        assert!(
            speed * end >= 0. && (speed == 0. && end == 0. || end.abs() < speed.abs()),
            "{speed} to {end}"
        );
    }
    let (mut world, mut car) = scene(0.42, surface);
    car.step(&mut world, DT, Default::default()).unwrap();
    assert!(
        car.feedback_events(&world)
            .unwrap()
            .events()
            .iter()
            .any(|e| e.kind == SuspensionBottomOut)
    );
}

#[test]
fn vehicle_trimesh_per_triangle_surface_materials() {
    let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    // Two coplanar triangles covering x in [-4, 0] (material 11) and [0, 4] (material 22).
    let verts = vec![
        Vec3::new(-4.0, 0.0, -4.0),
        Vec3::new(0.0, 0.0, -4.0),
        Vec3::new(4.0, 0.0, -4.0),
        Vec3::new(-4.0, 0.0, 4.0),
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(4.0, 0.0, 4.0),
    ];
    let tris = vec![[0, 3, 1], [1, 3, 4], [1, 4, 2], [2, 4, 5]];
    let mesh = baryx_3d::TriMesh3d::try_new(verts, tris)
        .unwrap()
        .with_triangle_materials(vec![11, 11, 22, 22])
        .unwrap();
    let floor = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(floor, ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh))))
        .unwrap();
    let chassis = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.65))
        .unwrap();
    let mut hull = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.8, 0.2, 1.5)).unwrap(),
    ));
    hull.density = 600.0;
    world.attach_shape(chassis, hull).unwrap();
    let wheels = [(-0.8, -1.0), (0.8, -1.0), (-0.8, 1.0), (0.8, 1.0)]
        .map(|(x, z)| WheelDesc3d::new(Vec3::new(x, 0.0, z)));
    let mut desc = VehicleDesc3d::new(wheels.into());
    desc.surface_table = Some(Arc::new(
        VehicleSurfaceTable3d::new(
            vec![
                VehicleSurface3d {
                    material_id: 11,
                    effect_id: 110,
                    longitudinal_grip: 0.3,
                    ..Default::default()
                },
                VehicleSurface3d {
                    material_id: 22,
                    effect_id: 220,
                    longitudinal_grip: 1.0,
                    ..Default::default()
                },
            ],
            Default::default(),
        )
        .unwrap(),
    ));
    world
        .register_material(
            11u16,
            baryx_3d::PhysicsMaterial3d {
                friction: 0.,
                ..Default::default()
            },
        )
        .unwrap();
    let mut car = VehicleController3d::register(&mut world, 5, chassis, desc).unwrap();
    car.step(&mut world, DT, VehicleInput::default()).unwrap();
    assert_eq!(car.wheel_state(&world, 0).unwrap().grip, [0.; 2]);
    assert!(car.wheel_state(&world, 1).unwrap().friction > 0.);
    // Left wheels (x = -0.8) hit material 11 -> effect_id 110; right wheels (x = +0.8) hit 22 -> 220.
    assert_eq!(car.wheel_state(&world, 0).unwrap().effect_id, 110);
    assert_eq!(car.wheel_state(&world, 2).unwrap().effect_id, 110);
    assert_eq!(car.wheel_state(&world, 1).unwrap().effect_id, 220);
    assert_eq!(car.wheel_state(&world, 3).unwrap().effect_id, 220);
}
