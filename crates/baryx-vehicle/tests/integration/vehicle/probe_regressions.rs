use super::*;

#[test]
fn terrain_cell_without_override_inherits_collider_material() {
    for voxels in [false, true] {
        let mut w = world();
        let shape = if voxels {
            Shape3d::Voxels(
                VoxelGrid3d::try_new([2, 1, 1], Vec3::splat(4.), vec![3], Some(vec![0, 9]))
                    .unwrap()
                    .into(),
            )
        } else {
            Shape3d::HeightField(
                HeightField3d::try_new(2, 3, Vec3::splat(4.), vec![0.; 6], None, Some(vec![0, 9]))
                    .unwrap()
                    .into(),
            )
        };
        let id = w
            .create_body(BodyDesc3d::static_at(Vec3::new(
                -4.,
                if voxels { -4. } else { 0. },
                -2.,
            )))
            .unwrap();
        let mut shape = ShapeDesc3d::new(shape);
        shape.material_id = 7;
        w.attach_shape(id, shape).unwrap();
        let mut car = car(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
            settings(WheelProbeMode::Raycast),
        );
        car.prepare_step(&mut w, DT, Default::default()).unwrap();
        for (i, expected) in [7, 9, 7, 9].into_iter().enumerate() {
            let wheel = car.wheel_state(&w, i).unwrap();
            assert!(
                wheel.grounded && wheel.contact_body == Some(id),
                "{voxels} {wheel:?}"
            );
            assert_eq!(wheel.material_id, expected, "{voxels} {wheel:?}");
        }
    }
}

#[test]
fn reversed_and_mixed_triangle_winding_supports_all_probe_modes() {
    for mode in MODES {
        for indices in [[[0, 1, 2], [0, 2, 3]], [[0, 1, 2], [0, 3, 2]]] {
            let mut w = world();
            let vertices = [(-3.0, -3.0), (3.0, -3.0), (3.0, 3.0), (-3.0, 3.0)]
                .map(|(x, z)| Vec3::new(x, 0.0, z));
            let mesh = TriMesh3d::try_new(vertices.into(), indices.into()).unwrap();
            let road = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
            w.attach_shape(road, ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh))))
                .unwrap();
            let wheels = [Vec3::new(1.0, 0.0, -1.0), Vec3::new(-1.0, 0.0, 1.0)].map(|mount| {
                let mut wheel = WheelDesc3d::new(mount);
                wheel.probe = mode;
                wheel
            });
            // Reversed and mixed authoring explicitly requires two-sided roads.
            let mut desc = VehicleDesc3d::new(wheels.into());
            desc.probe_back_face_mode = BackFaceMode::CollideWithBackFaces;
            let mut vehicle = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.69), desc);

            vehicle
                .prepare_step(&mut w, DT, VehicleInput::default())
                .unwrap();

            for index in 0..2 {
                let wheel = vehicle.wheel_state(&w, index).unwrap();
                assert_eq!(
                    wheel.contact_body,
                    Some(road),
                    "{mode:?}, {indices:?}, wheel {index}"
                );
                assert!(wheel.contact_normal.dot(Vec3::Y) > 0.999);
                assert!(wheel.suspension_force > 0.0);
                near(wheel.suspension_length, 0.34, 2.0e-5);
            }
        }
    }
}

#[test]
fn partial_cylinder_tread_uses_a_witness_on_the_platform_and_applies_its_moment() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let locks = LockedAxes3d::LOCK_ANG_X | LockedAxes3d::LOCK_ANG_Y;
    let platform_origin = Vec3::new(0.12, -0.125, 0.0);
    let platform_half = Vec3::new(0.05, 0.125, 1.0);
    let mut platform = BodyDesc3d::dynamic_at(platform_origin);
    platform.locked_axes = locks;
    let platform_mass = 1024.0;
    let ground = box_body(&mut w, platform, platform_half, platform_mass);
    let chassis_origin = Vec3::Y * 0.70;
    let mut body = BodyDesc3d::dynamic_at(chassis_origin);
    body.locked_axes = locks;
    let hull_half = Vec3::new(0.25, 0.125, 0.25);
    let chassis = box_body(&mut w, body, hull_half, MASS);
    let mut wheel = WheelDesc3d::new(Vec3::ZERO);
    wheel.probe = WheelProbeMode::CylinderCast;
    wheel.tire.friction = 0.0;
    let mut vehicle =
        VehicleController3d::register(&mut w, 1, chassis, VehicleDesc3d::new(vec![wheel])).unwrap();

    vehicle.step(&mut w, DT, VehicleInput::default()).unwrap();

    let contact = vehicle.wheel_state(&w, 0).unwrap();
    assert_eq!(contact.contact_body, Some(ground));
    assert!(contact.suspension_force > 0.0);
    assert!(contact.contact_point.x >= platform_origin.x - platform_half.x - 1.0e-5);
    assert!(contact.contact_point.x <= wheel.width * 0.5 + 1.0e-4);
    near(contact.contact_point.y, 0.0, 1.0e-4);
    let impulse = contact.contact_normal * (contact.suspension_force * DT);
    for (body, origin, half, mass, impulse) in [
        (chassis, chassis_origin, hull_half, MASS, impulse),
        (
            ground,
            platform_origin,
            platform_half,
            platform_mass,
            -impulse,
        ),
    ] {
        let inertia_z = mass * (half.x * half.x + half.y * half.y) / 3.0;
        let omega_z = (contact.contact_point - origin).cross(impulse).z / inertia_z;
        assert!(omega_z > 0.01);
        near(w.body_velocity(body).unwrap().1.z, omega_z, 1.0e-5);
    }
}

#[test]
fn ray_from_inside_a_side_wall_continues_to_the_road() {
    let mut w = world();
    let ground = floor(&mut w);
    box_body(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.09, 1.0, 0.0)),
        Vec3::new(0.1, 1.0, 3.0),
        0.0,
    );
    let mut vehicle = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * 0.7),
        VehicleDesc3d::new(vec![WheelDesc3d::new(Vec3::ZERO)]),
    );

    vehicle
        .prepare_step(&mut w, DT, VehicleInput::default())
        .unwrap();

    let wheel = vehicle.wheel_state(&w, 0).unwrap();
    assert_eq!(wheel.contact_body, Some(ground));
    assert_eq!(wheel.contact_normal, Vec3::Y);
    near(wheel.suspension_length, 0.35, 1.0e-6);
}

#[test]
fn ray_from_inside_the_road_preserves_deep_compression() {
    let mut w = world();
    let ground = floor(&mut w);
    let wheel = WheelDesc3d::new(-Vec3::Y * 0.8);
    let mut vehicle = car(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::Y * 0.7),
        VehicleDesc3d::new(vec![wheel]),
    );

    vehicle
        .prepare_step(&mut w, DT, VehicleInput::default())
        .unwrap();

    let contact = vehicle.wheel_state(&w, 0).unwrap();
    assert_eq!(contact.contact_body, Some(ground));
    assert_eq!(contact.contact_normal, Vec3::Y);
    near(contact.contact_point.y, 0.0, 1.0e-6);
    assert_eq!(contact.suspension_length, wheel.suspension.min_length);
    assert!(contact.compression > wheel.suspension.rest_length);
    assert!(contact.suspension_force > 0.0);
}
