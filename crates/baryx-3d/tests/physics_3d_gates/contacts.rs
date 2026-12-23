use super::*;
#[test]
fn flat_restitution() {
    for h in [
        Vec3::splat(0.5),
        Vec3::new(0.5, 2., 0.5),
        Vec3::new(2., 0.25, 2.),
    ] {
        for e in [0., 0.5, 1.] {
            for v in [2., 10., 50.] {
                let mut w = world(Vec3::ZERO);
                floor(&mut w);
                let mut d = cube(h);
                d.restitution = e;
                d.enable_hit_events = true;
                let mut desc = BodyDesc3d::dynamic_at(Vec3::Y * h.y);
                desc.linear_velocity = -Vec3::Y * v;
                let (id, _) = add(&mut w, desc, d);
                tick(&mut w, 1);
                let (u, spin) = w.body_velocity(id).unwrap();
                let i = Shape3d::Box(Box3d { half_extents: h }).compute_mass_properties(1.);
                assert!(
                    (u.length_squared() + spin.dot(i.inertia.mul_vec3(spin)) * i.inv_mass)
                        / (v * v)
                        <= 1.001
                );
                assert!(
                    spin.length() <= 0.01 && abs_f32(u.y / v - e) <= 0.01,
                    "{h:?} {e} {v} {u:?} {spin:?}"
                );
                assert_eq!(
                    w.events()
                        .contacts
                        .iter()
                        .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                        .count(),
                    1
                );
            }
        }
    }
}
#[test]
fn heavy_on_light() {
    for (m, extra, limit) in [(100., 0, 0.01), (1000., 12, 0.02)] {
        let mut w = world(-Vec3::Y * 9.81);
        floor(&mut w);
        let (a, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), unit());
        let mut d = unit();
        d.density = m;
        let mut b = BodyDesc3d::dynamic_at(Vec3::Y * 1.5);
        b.extra_substeps = extra;
        let (b, _) = add(&mut w, b, d);
        if extra > 0 {
            let mut c = *w.config();
            c.contact_hertz = 120.;
            w.set_config(c).unwrap();
        }
        for i in 0..600 {
            w.step(DT).unwrap();
            let (x, y) = (pos(&w, a), pos(&w, b));
            if i >= 500 {
                assert!(
                    0.5 - x.y <= limit && 1. + x.y - y.y <= limit,
                    "{m} {i} {x:?} {y:?}"
                );
            }
        }
    }
}
#[test]
fn pyramid_sleep_and_impact() {
    let mut w = World3d::new();
    floor(&mut w);
    let mut ids = Vec::new();
    for y in 0..3 {
        for x in 0..3 - y {
            let p = Vec3::new(x as f32 + y as f32 * 0.5, y as f32 + 0.5, 0.);
            ids.push(add(&mut w, BodyDesc3d::dynamic_at(p), unit()).0);
        }
    }
    tick(&mut w, 180);
    assert_eq!(w.awake_dynamic_body_count(), 0);
    assert!(pos(&w, ids[5]).y > 2.47);
    let mut d = BodyDesc3d::dynamic_at(Vec3::new(1., 3.5, 0.));
    d.linear_velocity = -Vec3::Y * 4.;
    add(&mut w, d, unit());
    tick(&mut w, 1);
    assert!(ids.iter().all(|&i| w.is_body_awake(i) == Some(true)));
    assert!(
        !w.events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::End)
    );
}
#[test]
fn spinning_rigid_body() {
    for (h, spin) in [
        (Vec3::new(1., 1., 0.57735026), Vec3::new(2., 0., 24.)),
        (Vec3::new(1.5, 1., 0.5), Vec3::new(0.05, 10., 0.)),
    ] {
        let mut w = world(Vec3::ZERO);
        let d = cube(h);
        let inertia = d.shape.compute_mass_properties(1.).inertia;
        let mut b = BodyDesc3d::dynamic_at(Vec3::ZERO);
        b.angular_velocity = spin;
        let (id, _) = add(&mut w, b, d);
        let l = inertia.mul_vec3(spin);
        let mut flip = false;
        for _ in 0..600 {
            tick(&mut w, 1);
            let local = w
                .body_transform(id)
                .unwrap()
                .q
                .inv_rotate(w.body_velocity(id).unwrap().1);
            let m = inertia.mul_vec3(local);
            assert!(abs_f32(m.length() / l.length() - 1.) < 0.01);
            assert!(abs_f32(m.dot(local) / l.dot(spin) - 1.) < 0.01);
            if spin.z > 0. {
                assert!(abs_f32(sqrt_f32(local.x * local.x + local.y * local.y) / 2. - 1.) < 0.02);
            }
            flip |= local.y < -9.;
        }
        assert!(spin.z > 0. || flip);
    }
}
#[test]
fn slope_and_contact_cone() {
    for spin in [0., 10.] {
        let mut w = world(Vec3::new(0.8, -9.81, 0.));
        let mut c = *w.config();
        c.extra_solver_iterations = 4;
        w.set_config(c).unwrap();
        let (_, a) = add(
            &mut w,
            BodyDesc3d::static_at(Vec3::Y * (-0.5)),
            cube(Vec3::new(10., 0.5, 10.)),
        );
        let mut d = unit();
        d.twist_resistance = 0.1;
        d.rolling_resistance = 0.01;
        let mut desc = BodyDesc3d::dynamic_at(Vec3::Y * 0.5);
        desc.angular_velocity = Vec3::Y * spin;
        let (id, b) = add(&mut w, desc, d);
        for _ in 0..180 {
            tick(&mut w, 1);
            let p = w.contact_impulse(a, b, 0).unwrap();
            assert!(
                p.friction.length() <= 0.6 * p.load + 1e-5
                    && abs_f32(p.rolling.dot(p.normal)) <= 1e-5
                    && abs_f32(p.twist) <= 0.1 * p.load + 1e-5
            );
        }
        let v = w.body_velocity(id).unwrap();
        assert!(
            abs_f32(pos(&w, id).x) < 0.01 && v.0.length() < 0.01 && v.1.length() < 0.01,
            "{spin} {:?} {v:?}",
            pos(&w, id)
        );
    }
}
#[test]
fn mesh_patches_and_seam() {
    let mut w = world(Vec3::ZERO);
    let (_, s) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(planes(1)),
    );
    let (id, a) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), ball());
    for n in [1, 2, 4, 8, 4, 2, 1] {
        w.replace_shape(s, planes(n)).unwrap();
        w.set_body_transform(id, Vec3::ZERO, Quat::IDENTITY)
            .unwrap();
        tick(&mut w, 1);
        assert_eq!(w.manifold_count(a, s), n);
        let hash = w.state_digest(DigestMode::ExactInternal).unwrap();
        w.clear_triangle_cache();
        assert_eq!(hash, w.state_digest(DigestMode::ExactInternal).unwrap());
    }
    let mut w = world(-Vec3::Y * 9.81);
    let v = vec![
        Vec3::new(-5., 0., -5.),
        Vec3::new(-5., 0., 5.),
        Vec3::new(5., 0., 5.),
        Vec3::new(5., 0., -5.),
    ];
    let mesh = TriMesh3d::try_new(v, vec![[0, 1, 2], [0, 2, 3]]).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())),
    );
    let mut d = ball();
    d.friction = 0.;
    let mut b = BodyDesc3d::dynamic_at(Vec3::new(-1., 0.5, 0.));
    b.linear_velocity = Vec3::X * 2.;
    let (id, _) = add(&mut w, b, d);
    tick(&mut w, 60);
    assert!(
        (pos(&w, id) - Vec3::new(1., 0.5, 0.)).length() < 0.01,
        "{:?}",
        pos(&w, id)
    );
}
