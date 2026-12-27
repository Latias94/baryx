//! Single-sided probes, material witnesses, drivetrain and moving support regressions.
#![forbid(unsafe_code)]
use baryx_3d::{BodyDesc3d, BodyId, Box3d, Quat, Shape3d, ShapeDesc3d, TriMesh3d, Vec3, World3d};
use baryx_vehicle::*;
use std::sync::Arc;
const DT: f32 = 1. / 60.;
fn desc() -> VehicleDesc3d {
    VehicleDesc3d::new(
        [-0.8, 0.8]
            .into_iter()
            .map(|x| WheelDesc3d::new(Vec3::X * x))
            .collect(),
    )
}
fn car(world: &mut World3d, height: f32, desc: VehicleDesc3d) -> VehicleController3d {
    world.set_gravity(Vec3::ZERO).unwrap();
    let id = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * height))
        .unwrap();
    let mut hull = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.8, 0.2, 1.5)).unwrap(),
    ));
    hull.density = 600.;
    world.attach_shape(id, hull).unwrap();
    VehicleController3d::register(world, 3, id, desc).unwrap()
}
fn deck(world: &mut World3d) -> BodyId {
    let id = world
        .create_body(BodyDesc3d::kinematic_at(-Vec3::Y * 0.25))
        .unwrap();
    world
        .attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10., 0.25, 10.)).unwrap(),
            )),
        )
        .unwrap();
    id
}
fn mesh(world: &mut World3d, reversed: bool) {
    let vertices = [-4., 4.]
        .into_iter()
        .flat_map(|z| [-4., 0., 4.].map(|x| Vec3::new(x, 0., z)))
        .collect();
    let mut triangles = vec![[0, 3, 1], [1, 3, 4], [1, 4, 2], [2, 4, 5]];
    if reversed {
        for t in &mut triangles {
            t.swap(1, 2);
        }
    }
    let mesh = TriMesh3d::try_new(vertices, triangles)
        .unwrap()
        .with_triangle_materials(vec![11, 11, 22, 22])
        .unwrap();
    let id = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(id, ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh))))
        .unwrap();
}
struct Hooks;
impl VehicleStepHooks for Hooks {
    fn post_collide(&mut self, ctx: &mut VehicleHookContext<'_, Vec3>) {
        ctx.drive_torque_scales[0] = 0.75;
    }
}
fn prepare(car: &mut VehicleController3d, world: &mut World3d, hooks: bool) {
    if hooks {
        car.prepare_step_with_hooks(world, DT, Default::default(), &mut Hooks)
            .unwrap();
    } else {
        car.prepare_step(world, DT, Default::default()).unwrap();
    }
}
#[test]
fn back_facing_mesh_cannot_support_any_default_probe() {
    for mode in [
        WheelProbeMode::Raycast,
        WheelProbeMode::SphereCast,
        WheelProbeMode::CylinderCast,
    ] {
        for reversed in [false, true] {
            for hooks in [false, true] {
                let mut world = World3d::new();
                mesh(&mut world, reversed);
                let mut d = desc();
                for w in &mut d.wheels {
                    w.probe = mode;
                }
                let mut car = car(&mut world, 0.65, d);
                prepare(&mut car, &mut world, hooks);
                for i in 0..2 {
                    assert_eq!(
                        car.wheel_state(&world, i).unwrap().grounded,
                        !reversed,
                        "{mode:?} {reversed} {hooks}"
                    );
                }
            }
        }
    }
}
#[test]
fn cylinder_median_witness_and_material_agree_across_seam() {
    let mut world = World3d::new();
    mesh(&mut world, false);
    let mut d = desc();
    for w in &mut d.wheels {
        w.mount.x *= 0.05;
        w.probe = WheelProbeMode::CylinderCast;
    }
    let mut car = car(&mut world, 0.65, d);
    prepare(&mut car, &mut world, false);
    for (i, expected) in [11, 22].into_iter().enumerate() {
        let w = car.wheel_state(&world, i).unwrap();
        assert!((w.contact_point.x - car.descriptor().wheels[i].mount.x).abs() < 1e-4);
        assert_eq!(w.material_id, expected);
        assert_eq!(w.subshape_id, [1, 2][i]);
    }
}
fn driven() -> VehicleDesc3d {
    let mut d = desc();
    d.differentials.push(DifferentialDesc {
        left: 0,
        right: 1,
        kind: DifferentialKind::Locked,
        torque_share: 1.,
    });
    d
}
fn spin(world: &mut World3d, car: &mut VehicleController3d, speed: f32) {
    let pose = world.body_transform(car.chassis()).unwrap();
    car.reconcile_state(
        world,
        pose,
        Vec3::ZERO,
        Vec3::ZERO,
        &[WheelCorrection3d {
            angular_velocity: speed,
            ..Default::default()
        }; 2],
        Default::default(),
    )
    .unwrap();
}
#[test]
fn locked_axis_damping_matches_inertia_weighted_implicit_solution() {
    for inertias in [[1., 1.], [1., 3.]] {
        let solve = |reverse: bool| {
            let mut world = World3d::new();
            let mut d = driven();
            for (i, w) in d.wheels.iter_mut().enumerate() {
                let side = if reverse { 1 - i } else { i };
                w.inertia = inertias[side];
                w.angular_damping = [0., 12.][side];
            }
            let mut car = car(&mut world, 3., d);
            spin(&mut world, &mut car, 10.);
            car.prepare_step(
                &mut world,
                DT,
                VehicleInput {
                    gear: Some(Gear::Neutral),
                    ..Default::default()
                },
            )
            .unwrap();
            let w = car.wheel_state(&world, 0).unwrap().angular_velocity;
            assert_eq!(w, car.wheel_state(&world, 1).unwrap().angular_velocity);
            w
        };
        let w = solve(false);
        assert_eq!(w.to_bits(), solve(true).to_bits());
        let sum = inertias[0] + inertias[1];
        assert!((w - 10. * sum / (sum + DT * 12. * inertias[1])).abs() < 1e-5);
    }
}
#[test]
fn moving_ferry_and_rotating_deck_add_no_surface_drag() {
    for (spin, target) in [(0., false), (1., false), (0., true)] {
        let run = |drag| {
            let mut world = World3d::new();
            let ferry = deck(&mut world);
            let mut d = desc();
            d.surface_table = Some(Arc::new(
                VehicleSurfaceTable3d::new(
                    vec![],
                    VehicleSurface3d {
                        viscous_drag: drag,
                        rolling_resistance: drag,
                        longitudinal_grip: 0.,
                        lateral_grip: 0.,
                        ..Default::default()
                    },
                )
                .unwrap(),
            ));
            let mut car = car(&mut world, 0.65, d);
            for id in [ferry, car.chassis()] {
                world
                    .set_body_velocity(id, Vec3::Z * 5., Vec3::Y * spin)
                    .unwrap();
            }
            if target {
                world
                    .set_body_velocity(ferry, Vec3::ZERO, Vec3::ZERO)
                    .unwrap();
                let p = world.body_transform(ferry).unwrap().p;
                world
                    .set_kinematic_target(ferry, p + Vec3::Z * (5. * DT), Quat::IDENTITY)
                    .unwrap();
                let v = world.try_predicted_velocity_at_point(ferry, p, DT).unwrap();
                world
                    .set_body_velocity(car.chassis(), v, Vec3::ZERO)
                    .unwrap();
            }
            car.step(&mut world, DT, Default::default()).unwrap();
            assert!(car.wheel_state(&world, 0).unwrap().suspension_force > 0.);
            world.body_velocity(car.chassis()).unwrap()
        };
        assert_eq!(run(0.), run(1000.));
    }
}
#[test]
fn first_touch_bump_damping_disables_air_torque() {
    let run = |air_pitch| {
        let mut world = World3d::new();
        deck(&mut world);
        let mut d = desc();
        d.air_control = AirControl3d {
            enabled: true,
            pitch_torque: 1e6,
            roll_torque: 1e6,
            yaw_torque: 1e6,
            max_angular_speed: 2.,
        };
        let mut car = car(&mut world, 0.76, d);
        world
            .set_body_linear_velocity(car.chassis(), -Vec3::Y * 3.)
            .unwrap();
        car.step(
            &mut world,
            DT,
            VehicleInput {
                air_pitch,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(car.wheel_state(&world, 0).unwrap().suspension_force > 0.);
        world.body_velocity(car.chassis()).unwrap().1
    };
    assert_eq!(run(0.), run(1.));
}
#[test]
fn automatic_upshift_checks_new_probe_epoch() {
    for hooks in [false, true] {
        for airborne in [false, true] {
            let mut world = World3d::new();
            let road = deck(&mut world);
            let mut car = car(&mut world, 0.65, driven());
            car.step(&mut world, DT, Default::default()).unwrap();
            assert!(car.wheel_state(&world, 0).unwrap().grounded);
            spin(&mut world, &mut car, 100.);
            if airborne {
                world
                    .set_body_transform(road, -Vec3::Y * 5., Quat::IDENTITY)
                    .unwrap();
            }
            prepare(&mut car, &mut world, hooks);
            assert_eq!(car.wheel_state(&world, 0).unwrap().grounded, !airborne);
            assert_eq!(
                car.drivetrain_state(&world).unwrap().gear,
                Gear::Forward(if airborne { 1 } else { 2 })
            );
        }
    }
}

#[test]
fn post_step_mesh_overflow_restores_sibling_and_world() {
    use baryx_3d::{DigestMode, PhysicsError};
    for published in [false, true] {
        let mut w = World3d::new();
        let mut sibling = car(&mut w, 1., desc());
        let mut chassis = BodyDesc3d::dynamic_at(Vec3::X * 2.6e38);
        chassis.angular_velocity = Vec3::Z * 50.;
        let id = w.create_body(chassis).unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::ONE).unwrap())),
        )
        .unwrap();
        // The suspension initially points down. Its integrated X offset overflows
        // only when the wheel mesh is updated after the chassis has turned.
        let mut wheel = WheelDesc3d::new(Vec3::ZERO);
        wheel.probe = WheelProbeMode::Raycast;
        wheel.suspension.max_length = 1.6e38;
        let mut vehicle =
            VehicleController3d::register(&mut w, 4, id, VehicleDesc3d::new(vec![wheel])).unwrap();
        sibling
            .prepare_step(
                &mut w,
                DT,
                VehicleInput {
                    throttle: 1.,
                    ..Default::default()
                },
            )
            .unwrap();
        if published {
            w.sync_queries().unwrap();
        } else {
            w.set_body_transform(id, Vec3::X * 2.6e38, Quat::IDENTITY)
                .unwrap();
        }
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        let drive = sibling.drivetrain_state(&w).unwrap();
        let mut probed = false;
        let result = vehicle.step_with_hooks(
            &mut w,
            DT,
            Default::default(),
            |_| {},
            |_, _| probed = true,
            |_| panic!("unexpected mesh success"),
        );
        assert!(probed);
        assert_eq!(result, Err(PhysicsError::NonFinite));
        assert_eq!(w.step_index(), 0);
        assert_eq!(sibling.drivetrain_state(&w).unwrap(), drive);
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    }
}
