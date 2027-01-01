use baryx_3d::{foundation::math::max_f32, *};

// Match the six distinct wall leaves and the mixed 20 x 10 x 10 drop in fixtures.c.
// The first quarter turn covers free flight, impact and a compressed moving pile.
#[test]
fn soak_tumbler_2k_first_quarter_turn() {
    let mut w = World3d::new();
    let frame = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        for sign in [-1., 1.] {
            let mut wall = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::splat(6.) - axis * 5.75).unwrap(),
            ));
            wall.local_transform.p = axis * (sign * 6.25);
            wall.filter = CollisionFilter::new(2, 3);
            w.attach_shape(frame, wall).unwrap();
        }
    }
    let shapes = [
        Shape3d::Box(Box3d::try_new(Vec3::splat(0.15)).unwrap()),
        Shape3d::Sphere(Sphere3d::try_new(0.15).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.075, 0.075).unwrap()),
    ]
    .map(|shape| {
        let mut d = ShapeDesc3d::new(shape);
        d.filter = CollisionFilter::new(2, 3);
        d.density = d.shape.mass_properties(1.).inv_mass;
        d
    });
    let mut bodies = Vec::new();
    for i in 0..2000 {
        let mut body = BodyDesc3d::dynamic_at(Vec3::new(
            ((i % 20) as f32 - 9.5) * 0.54,
            ((i / 20 % 10) as f32 - 4.5) * 0.55,
            ((i / 200) as f32 - 4.5) * 0.55,
        ));
        body.enable_sleep = false;
        let shape = &shapes[[0, 0, 1, 2][i % 4]];
        let id = w.create_body(body).unwrap();
        w.attach_shape(id, shape.clone()).unwrap();
        bodies.push((id, &shape.shape));
    }
    let mut peak = 0.0_f32;
    for tick in 1..=180 {
        let q = Quat::from_axis_angle(Vec3::Z, tick as f32 * (::core::f32::consts::PI / 360.));
        w.set_kinematic_target(frame, Vec3::ZERO, q).unwrap();
        w.step(1. / 60.).unwrap();
        assert!(w.events().quarantined.is_empty());
        let inv = w.body_transform(frame).unwrap().q.conjugate();
        for &(id, shape) in &bodies {
            let pose = w.body_transform(id).unwrap();
            let area = shape.compute_aabb(Transform3 {
                p: inv.rotate(pose.p),
                q: inv * pose.q,
            });
            let extent = area.max.max(-area.min);
            let depth = max_f32(max_f32(extent.x, extent.y), extent.z) - 6.;
            assert!(
                depth <= 0.025,
                "tick {tick}, {id:?}, wall penetration {depth}"
            );
            peak = max_f32(peak, depth);
        }
    }
    println!("peak wall penetration {peak} m");
    assert!(peak > 0.);
}
