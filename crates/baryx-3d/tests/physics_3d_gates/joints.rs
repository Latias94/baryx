use super::*;

#[test]
fn spherical_respects_partially_locked_translation() {
    for bits in 1..=7 {
        let mut w = world(Vec3::ZERO);
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::splat(0.25));
        d.locked_axes = LockedAxes3d(bits);
        let (b, _) = add(&mut w, d, unit());
        w.create_joint(JointDesc3d::spherical(a, b, JointFrame3d::default()))
            .unwrap();
        tick(&mut w, 60);
        let p = pos(&w, b);
        for (bit, value) in [(1, p.x), (2, p.y), (4, p.z)] {
            if bits & bit == 0 {
                assert!(abs_f32(value) < 0.001, "locks {bits}, pose {p:?}");
            } else {
                assert_eq!(value, 0.25);
            }
        }
    }
}

#[test]
fn joint_families() {
    use JointKind3d::*;
    for kind in [
        Spherical,
        Distance(1., 1.),
        Revolute(Some((3., -3.)), None),
        Prismatic(Some((-0.5, 0.5)), None),
        Fixed,
        Motor(Vec3::X, Vec3::ZERO, 100., 1.),
        Generic6Dof([JointAxis3d::Locked; 6]),
    ] {
        let mut w = world(Vec3::ZERO);
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 0.25);
        if matches!(kind, Revolute(..)) {
            d.rotation = Quat::from_axis_angle(Vec3::X, 3.13);
            d.angular_velocity = Vec3::X;
        }
        let (b, _) = add(&mut w, d, unit());
        w.create_joint(JointDesc3d::new(a, b, JointFrame3d::default(), kind))
            .unwrap();
        tick(&mut w, 90);
        let p = pos(&w, b);
        match kind {
            Distance(..) => assert!(abs_f32(p.length() - 1.) < 0.01),
            Motor(..) => assert!(p.x > 1.),
            Revolute(..) => {
                let angle = w.body_transform(b).unwrap().q.twist_angle(Vec3::X);
                assert!(abs_f32(angle) >= 2.99 && p.length() < 0.01, "{angle}");
            }
            _ => assert!(p.length() < 0.01, "{kind:?} {p:?}"),
        }
    }
}
#[test]
fn mini_joint_grid() {
    let mut w = world(Vec3::Y * (-9.81));
    let mut ids = Vec::new();
    let mut joints = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            let p = Vec3::new(x as f32, -(y as f32), 0.);
            let mut d = if y == 0 {
                BodyDesc3d::static_at(p)
            } else {
                BodyDesc3d::dynamic_at(p)
            };
            if x == 3 && y == 3 {
                d.extra_solver_iterations = 3;
            }
            let (b, _) = add(
                &mut w,
                d,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap())),
            );
            for (offset, n, yes) in [(1, Vec3::X, x > 0), (4, -Vec3::Y, y > 0)] {
                if yes {
                    let a = ids[ids.len() - offset];
                    let f = JointFrame3d {
                        local_anchor_a: n * 0.5,
                        local_anchor_b: n * (-0.5),
                        ..Default::default()
                    };
                    w.create_joint(JointDesc3d::spherical(a, b, f)).unwrap();
                    joints.push((a, b, n));
                }
            }
            ids.push(b);
        }
    }
    tick(&mut w, 120);
    for (a, b, n) in joints {
        let qa = w.body_transform(a).unwrap().q;
        let qb = w.body_transform(b).unwrap().q;
        let e = (pos(&w, b) - pos(&w, a)) - (qa.rotate(n) + qb.rotate(n)) * 0.5;
        assert!(e.length() < 0.01, "{e:?}");
    }
}
