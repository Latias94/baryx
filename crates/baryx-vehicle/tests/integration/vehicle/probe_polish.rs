use super::*;

#[test]
fn veh3_probe_tags_are_stable_and_unknown_modes_are_rejected() {
    let mut registry = CustomConstraintRegistry3d::new();
    let mut size = None;
    for (tag, mode) in MODES
        .into_iter()
        .chain([WheelProbeMode3d::MultiRayPatch])
        .enumerate()
    {
        let mut w = world();
        let mut wheel = WheelDesc3d::new(Vec3::ZERO);
        wheel.probe = mode;
        let vehicle = car(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * RIDE),
            VehicleDesc3d::new(vec![wheel]),
        );
        if tag == 0 {
            vehicle.register_codec(&mut registry).unwrap();
        }
        let mut bytes = Vec::new();
        w.encode_binary_state_with_registry(&mut bytes, &registry)
            .unwrap();
        let mut peer = world();
        peer.decode_binary_state_with_registry(&bytes, &registry)
            .unwrap();
        let mut again = Vec::new();
        peer.encode_binary_state_with_registry(&mut again, &registry)
            .unwrap();
        assert_eq!(again, bytes);
        // One chassis, followed by the row count and eight f32 fields per row.
        let codec = bytes.windows(4).position(|s| s == b"VEH3").unwrap();
        let word = |i| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap()) as usize;
        let length = codec + 44 + 32 * word(codec + 36);
        let mut payload = bytes[length + 8..length + 8 + word(length)].to_vec();
        assert_eq!(*size.get_or_insert(payload.len()), payload.len());
        let codec = VehicleCodec3d::<Vec3>::default();
        codec.validate_payload(&payload).unwrap();
        let mut hash = baryx_foundation::hash::CanonicalHasher::default();
        for &byte in &payload {
            hash.push_u32(u32::from(byte));
        }
        let signature = u64::from_le_bytes(hash.finalize()[..8].try_into().unwrap());
        // Frozen signatures of the original schema-v1, single-wheel payloads.
        if let Some(expected) =
            [0xd3c230c46fa26623, 0x9a3447605358b34d, 0x35c1a28c612b004c].get(tag)
        {
            assert_eq!(signature, *expected);
        }
        let offset = 124;
        assert_eq!(payload[offset], tag as u8);
        payload[offset] = 4;
        assert_eq!(
            codec.validate_payload(&payload),
            Err(PhysicsError::InvalidParameter)
        );
    }
}

fn sample(w: &mut World3d, wheel: WheelDesc3d, height: f32) -> WheelState3d {
    let mut vehicle = car(
        w,
        BodyDesc3d::dynamic_at(Vec3::Y * height),
        VehicleDesc3d::new(vec![wheel]),
    );
    vehicle.prepare_step(w, DT, Default::default()).unwrap();
    vehicle.wheel_state(w, 0).unwrap()
}

fn curb(edge: f32, shoulder: f32, top: f32) -> WheelState3d {
    let mut w = world();
    floor(&mut w);
    box_body(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(edge + 1., top - 0.25, 0.)),
        Vec3::new(1., 0.25, 1.),
        0.,
    );
    let mut wheel = WheelDesc3d::new(Vec3::ZERO);
    wheel.radius = 0.6;
    wheel.width = 0.8;
    wheel.shoulder_radius = shoulder;
    wheel.probe = WheelProbeMode::CylinderCast;
    sample(&mut w, wheel, 0.975)
}

#[test]
fn rounded_rim_picks_the_first_surface_and_climbs_the_curb_arc() {
    // At 6 cm lateral offset from the inset core, the 10 cm shoulder loses
    // 2 cm of vertical reach. A 1 cm step therefore still clears the wheel.
    let low = curb(0.36, 0.1, 0.01);
    near(low.suspension_length, 0.375, 1e-4);
    near(low.contact_point.y, 0., 1e-4);
    let mut previous = 0.375;
    for i in (0..=8).rev() {
        let dx = i as f32 * 0.01;
        let dy = baryx_foundation::math::sqrt_f32(0.1 * 0.1 - dx * dx);
        let edge = 0.3 + dx;
        let s = curb(edge, 0.1, 0.05);
        assert!(s.grounded, "{s:?}");
        near(s.suspension_length, 0.975 - 0.05 - 0.5 - dy, 0.0002);
        near(s.contact_point.x, edge, 0.001);
        near(s.contact_point.y, 0.05, 0.0002);
        near(s.contact_normal.x, -dx / 0.1, 0.015);
        near(s.contact_normal.y, dy / 0.1, 0.015);
        assert!((0.0..0.013).contains(&(previous - s.suspension_length)));
        previous = s.suspension_length;
    }
}

#[test]
fn zero_shoulder_keeps_sharp_cylinder_reach_to_the_cap() {
    for edge in [0.31, 0.36, 0.39] {
        let s = curb(edge, 0., 0.05);
        assert!(s.grounded && s.contact_normal.y > 0.99999, "{s:?}");
        near(s.suspension_length, 0.325, 0.0001);
        assert!((edge - 1e-4..=0.4001).contains(&s.contact_point.x));
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn distant_tread_never_snaps_to_a_lower_triangle_of_the_same_mesh() {
    fn contact(origin: DVec3, drop: f32) -> Vec3 {
        let mut w = World3dF64::new();
        let ground = w.create_body(BodyDesc3d::static_at(origin)).unwrap();
        let mut vertices = Vec::new();
        for (lo, hi, y) in [(-1., 0.05, -drop), (0.05, 1., 0.)] {
            vertices.extend([
                Vec3::new(lo, y, -1.),
                Vec3::new(lo, y, 1.),
                Vec3::new(hi, y, 1.),
                Vec3::new(hi, y, -1.),
            ]);
        }
        let mesh =
            TriMesh3d::try_new(vertices, vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]).unwrap();
        w.attach_shape(ground, ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh))))
            .unwrap();
        let mut wheel = WheelDesc3d::new(Vec3::ZERO);
        wheel.probe = WheelProbeMode::CylinderCast;
        let mut vehicle = car(
            &mut w,
            BodyDesc3d::dynamic_at(origin.offset(Vec3::Y * 0.7)),
            VehicleDesc3d::new(vec![wheel]),
        );
        vehicle
            .prepare_step(&mut w, DT, Default::default())
            .unwrap();
        let s = vehicle.wheel_state(&w, 0).unwrap();
        assert!(s.grounded);
        s.contact_point.sub_to_f32(origin)
    }
    let far = DVec3::new(50_000.123, 50_000.25, -50_000.45);
    for drop in [0., 0.0008, 0.006, 0.015] {
        let local = contact(DVec3::ZERO, drop);
        let distant = contact(far, drop);
        assert!(
            (local - distant).length() < 1e-5,
            "{drop} {local:?} {distant:?}"
        );
        near(distant.y, 0., 1e-5);
        if drop == 0. {
            near(distant.x, 0., 1e-5);
        } else {
            assert!(distant.x >= 0.0499);
        }
    }
}

fn patch_wheel() -> WheelDesc3d {
    let mut wheel = WheelDesc3d::new(Vec3::ZERO);
    wheel.probe = WheelProbeMode::MultiRayPatch;
    wheel
}

#[test]
fn five_rays_match_a_single_flat_road_contact_bit_for_bit() {
    for height in [0.6, 0.7, 0.75, 0.875] {
        let flat = |wheel| {
            let mut w = world();
            floor(&mut w);
            sample(&mut w, wheel, height)
        };
        let ray = flat(WheelDesc3d::new(Vec3::ZERO));
        assert!(ray.grounded);
        for width in [0.22, 0.] {
            let mut wheel = patch_wheel();
            wheel.width = width;
            assert_eq!(flat(wheel), ray);
        }
        let mut neg = patch_wheel();
        neg.width = -0.5;
        let mut w = world();
        floor(&mut w);
        let chassis = box_body(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::Y * height),
            Vec3::new(0.8, 0.2, 1.45),
            MASS,
        );
        assert_eq!(
            VehicleController3d::register(
                &mut w,
                0x63617232,
                chassis,
                VehicleDesc3d::new(vec![neg])
            )
            .err(),
            Some(baryx_3d::PhysicsError::InvalidParameter)
        );
    }
}

#[test]
fn fore_and_aft_rays_bridge_a_trench_and_detect_a_step_at_the_arc_height() {
    let wheel = patch_wheel();
    let dx = 0.35 * wheel.radius;
    let reach = baryx_foundation::math::sqrt_f32(wheel.radius * wheel.radius - dx * dx);
    for direction in [-1., 1.] {
        for step in [false, true] {
            let mut w = world();
            if step {
                floor(&mut w);
            }
            let top = if step { 0.08 } else { 0. };
            let near_bank = box_body(
                &mut w,
                BodyDesc3d::static_at(Vec3::new(0., top - 0.125, direction * 0.55)),
                Vec3::new(1., 0.125, 0.5),
                0.,
            );
            if !step {
                box_body(
                    &mut w,
                    BodyDesc3d::static_at(Vec3::new(0., -0.125, -direction * 0.55)),
                    Vec3::new(1., 0.125, 0.5),
                    0.,
                );
            }
            let s = sample(&mut w, wheel, 0.7);
            assert_eq!(s.contact_body, Some(near_bank));
            near(s.contact_point.z, direction * dx, 1e-6);
            near(s.suspension_length, 0.7 - top - reach, 1e-6);
        }
    }
}

#[test]
fn only_compatible_shoulders_share_grip_and_force_on_split_surfaces() {
    let wheel = patch_wheel();
    let x = 0.4 * wheel.width;
    for (separate, drop, tilt, merge) in [
        (false, 0., 0., true),
        (true, 0., 0., false),
        (false, 0.05, 0., false),
        (false, 0., 0.55, false),
    ] {
        let mut w = world();
        let mut platform = |speed| {
            let mut body = BodyDesc3d::dynamic_at(Vec3::ZERO);
            body.linear_velocity = Vec3::Z * speed;
            w.create_body(body).unwrap()
        };
        // Put the first body on the positive side, opposite sample order.
        let a = platform(2.);
        let b = if separate { platform(-3.) } else { a };
        for (body, position, angle, material) in [
            (a, Vec3::X * x, 0., 7),
            (b, -Vec3::X * x - Vec3::Y * drop, tilt, 9),
        ] {
            let mut shape = box_shape(Vec3::new(0.025, 0.05, 1.), 100.);
            let q = Quat::from_axis_angle(Vec3::Z, angle);
            shape.local_transform = Transform3 {
                p: position - q.rotate(Vec3::Y * 0.05),
                q,
            };
            shape.material_id = material;
            w.attach_shape(body, shape).unwrap();
        }
        let mut desc = VehicleDesc3d::new(vec![wheel]);
        desc.surface_table = Some(Arc::new(
            VehicleSurfaceTable3d::new(
                vec![VehicleSurface3d {
                    material_id: 9,
                    longitudinal_grip: 0.5,
                    lateral_grip: 0.25,
                    ..Default::default()
                }],
                Default::default(),
            )
            .unwrap(),
        ));
        let mut vehicle = car(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.7), desc);
        vehicle.set_friction_combiner(Some(Arc::new(|c: &WheelSurfaceContact| {
            if c.ground_material_id == 7 {
                (1., 1.)
            } else {
                (0.5, 0.25)
            }
        })));
        vehicle
            .prepare_step(&mut w, DT, Default::default())
            .unwrap();
        let s = vehicle.wheel_state(&w, 0).unwrap();
        assert_eq!(s.contact_body, Some(a), "{s:?}");
        assert_eq!(s.material_id, 7);
        assert_eq!(s.contact_normal, Vec3::Y);
        near(s.contact_point.x, if merge { 0. } else { x }, 1e-6);
        if merge {
            assert_eq!(s.grip, [0.625, 0.53125]);
            assert_eq!(s.friction, 0.6875);
        } else {
            assert_eq!(s.grip, [1., 1.]);
            assert_eq!(s.friction, 1.);
        }
    }
}
