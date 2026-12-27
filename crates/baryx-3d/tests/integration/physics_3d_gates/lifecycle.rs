use super::*;
#[test]
fn lifecycle() {
    for sensor in [true, false] {
        for op in 0..3 {
            let mut w = world(Vec3::ZERO);
            floor(&mut w);
            let mut d = unit();
            d.is_sensor = sensor;
            let (b, s) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), d);
            tick(&mut w, 1);
            match op {
                0 => w.destroy_body(b),
                1 => w.detach_shape(s),
                _ => w.set_body_enabled(b, false),
            }
            .unwrap();
            tick(&mut w, 1);
            if sensor {
                assert_eq!(w.events().sensors.len(), 1);
                assert!(!w.events().sensors[0].entered);
            } else {
                assert_eq!(w.events().contacts.len(), 1);
                assert_eq!(w.events().contacts[0].kind, ContactEventKind::End);
            }
            tick(&mut w, 1);
            assert!(w.events().sensors.is_empty() && w.events().contacts.is_empty());
        }
    }
}
#[test]
fn commands_and_invalid_inputs() {
    let mut w = World3d::new();
    assert!(
        w.create_body(BodyDesc3d::dynamic_at(Vec3::splat(f32::NAN)))
            .is_err()
    );
    assert!(w.step(-DT).is_err());
    let mut c = *w.config();
    c.substeps = 0;
    assert!(w.set_config(c).is_err());
    c.substeps = 4;
    c.enable_determinism_log = true;
    w.set_config(c).unwrap();
    let mut first = CommandBuffer3d::new(0, 0, 1);
    let deferred = first.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO));
    first.push(deferred, BodyWrite3d::Velocity(Vec3::X, Vec3::ZERO));
    w.apply_batch_ordered(std::slice::from_mut(&mut first))
        .unwrap();
    let id = first.resolve(deferred).unwrap();
    let mut buffers = [CommandBuffer3d::new(0, 0, 2), CommandBuffer3d::new(0, 0, 1)];
    buffers[1].push(id, BodyWrite3d::Velocity(Vec3::Y, Vec3::ZERO));
    buffers[0].push(id, BodyWrite3d::Velocity(Vec3::Z, Vec3::ZERO));
    w.apply_batch_ordered(&mut buffers).unwrap();
    assert_eq!(w.body_velocity(id).unwrap().0, Vec3::Z);
    assert!(
        w.create_joint(JointDesc3d::spherical(id, id, Default::default()))
            .is_err()
    );
    assert!(w.attach_shape(id, cube_invalid()).is_err());
    let a = w.attach_shape(id, unit()).unwrap();
    assert!(w.set_shape_density(a, 0.).is_err());
    assert!(w.set_body_locked_axes(id, LockedAxes3d(255)).is_err());
    w.detach_shape(a).unwrap();
    assert_eq!(
        w.inverse_mass_at_point(id, Vec3::ZERO, Vec3::Y).unwrap(),
        0.
    );
    assert!(w.detach_shape(a).is_err());
    tick(&mut w, 1);
    assert_eq!(w.last_determinism_log().entries().len(), 6);
    w.destroy_body(id).unwrap();
    assert!(w.apply_force(id, Vec3::X).is_err());
}
fn cube_invalid() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d {
        half_extents: Vec3::ZERO,
    }))
}
