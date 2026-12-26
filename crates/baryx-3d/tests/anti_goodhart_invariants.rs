//! Physical oracles independent of solver caches and iteration traces.
#![forbid(unsafe_code)]
use baryx_3d::*;
fn frame() -> Quat {
    Quat::from_axis_angle(
        Vec3::new(0.3, 0.7, -0.6).normalize_or_zero(),
        137_f32.to_radians(),
    )
}
fn solid(size: Vec3, density: f32) -> ShapeDesc3d {
    let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(size * 0.5).unwrap()));
    d.density = density;
    d.friction = 1.;
    d
}
fn world(g: Vec3) -> World3d {
    World3d::try_with_config(
        g,
        SolverConfig {
            substeps: 4,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn buoyancy_light_cork_dt_convergence() {
    for (length, height, depth, rho) in [
        (0.8, 0.04, 0.4, 150.),
        (0.6, 0.12, 0.3, 700.),
        (0.8, 0.04, 0.4, 30.),
    ] {
        let ys = [60, 120].map(|hz| {
            let dt = 1. / hz as f32;
            let mut w = world(-Vec3::Y * 9.81);
            let b = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.12))
                .unwrap();
            w.attach_shape(b, solid(Vec3::new(length, height, depth), rho))
                .unwrap();
            let mut fluid = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.).unwrap();
            fluid.linear_drag = 1.5;
            let mut apex = f32::NEG_INFINITY;
            let mut wet = false;
            for i in 1..=2 * hz {
                let r = w.apply_buoyancy_impulse(b, &fluid, dt).unwrap();
                if r.waterplane_area > 0. {
                    assert!(
                        (r.waterplane_area as f32 - length * depth).abs() < 1e-5,
                        "{rho} {hz} {i} {r:?}"
                    );
                    wet = true;
                }
                w.step(dt).unwrap();
                if i > hz / 5 {
                    apex =
                        baryx_3d::foundation::math::max_f32(apex, w.body_transform(b).unwrap().p.y);
                }
            }
            let y = w.body_transform(b).unwrap().p.y;
            let eq = height * (0.5 - rho / 1000.);
            assert!(
                wet && apex < 0.12 && (y - eq).abs() < 0.005,
                "rho={rho} hz={hz} apex={apex} y={y} expected={eq}"
            );
            y
        });
        assert!((ys[0] - ys[1]).abs() < 0.006, "{ys:?}");
    }
}

#[test]
fn mutable_compound_heavy_detach_zero_hop_and_se3_ramp_and_empty_arrest() {
    for (origin, frame, ramp) in [
        (Vec3::ZERO, Quat::IDENTITY, 0.),
        (Vec3::new(13.7, -4.2, 8.9), frame(), 25_f32.to_radians()),
    ] {
        let q = frame * Quat::from_axis_angle(Vec3::Z, ramp);
        let n = q.rotate(Vec3::Y);
        let mut w = world(frame.rotate(-Vec3::Y * 9.81));
        let mut floor = BodyDesc3d::static_at(origin - n * 0.5);
        floor.rotation = q;
        let a = w.create_body(floor).unwrap();
        let floor = w
            .attach_shape(a, solid(Vec3::new(12., 1., 12.), 1.))
            .unwrap();
        let mut desc = BodyDesc3d::dynamic_at(origin + n * 0.4);
        desc.rotation = q;
        let b = w.create_body(desc).unwrap();
        let h = w
            .attach_mutable_compound(b, &MutableCompoundShape3d::new())
            .unwrap();
        let size = Vec3::new(1.2, 0.8, 1.);
        let child = w.add_compound_child(h, solid(size, 150.)).unwrap();
        let base = w.compound_child_shape_id(h, child).unwrap();
        let mut steel = solid(size, 7850.);
        steel.local_transform.p = Vec3::Y * 0.8;
        let heavy = w.add_compound_child(h, steel).unwrap();
        for _ in 0..120 {
            w.step(1. / 60.).unwrap();
        }
        let rest = w.body_transform(b).unwrap().p;
        assert!(((rest - origin).dot(n) - 0.4).abs() < 0.01);
        assert!(w.contact_impulse(floor, base, 0).unwrap().load > 0.);
        w.remove_compound_child(h, heavy).unwrap();
        let patch = w.contact_impulse(floor, base, 0).unwrap();
        assert_eq!(
            (patch.load, patch.friction, patch.rolling, patch.twist),
            (0., Vec3::ZERO, Vec3::ZERO, 0.)
        );
        for i in 0..60 {
            w.step(1. / 60.).unwrap();
            let hop = (w.body_transform(b).unwrap().p - rest).dot(n);
            let speed = w.body_velocity(b).unwrap().0.dot(n);
            assert!(
                hop < 0.002 && speed.abs() < 0.02,
                "ramp={ramp} tick={i} hop={hop} speed={speed}"
            );
            assert!(w.events().contacts.is_empty(), "{:?}", w.events().contacts);
        }
    }
    let mut w = world(-Vec3::Y * 9.81);
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let h = w
        .attach_mutable_compound(b, &MutableCompoundShape3d::new())
        .unwrap();
    let mut d = solid(Vec3::splat(1.), 150.);
    d.local_transform.p = Vec3::X * 1.5;
    let child = w.add_compound_child(h, d).unwrap();
    let dry = BuoyancySurface3d::try_new(-Vec3::Y, Vec3::Y, 1000.).unwrap();
    let r = w.query_buoyancy(b, &dry).unwrap();
    assert_eq!(r.waterplane_area, 0.);
    assert_eq!(r.relative_center_of_buoyancy, Vec3::X * 1.5);
    w.set_body_velocity(b, Vec3::Y, Vec3::Z * 4.).unwrap();
    w.remove_compound_child(h, child).unwrap();
    for _ in 0..4 {
        assert_eq!(w.body_velocity(b), Some((Vec3::ZERO, Vec3::ZERO)));
        w.step(1. / 60.).unwrap();
    }
    assert_eq!(w.body_transform(b).unwrap().p, Vec3::ZERO);
}
#[test]
fn breakable_3d_saturated_actuators_never_false_break() {
    for cap in [31., 61., 62., 97., 101., 250.] {
        for hz in [60., 90., 120.] {
            for substeps in [1, 4, 6, 8] {
                for kind in 0..4 {
                    for factor in [1., 0.999] {
                        let mut w = World3d::try_with_config(
                            Vec3::ZERO,
                            SolverConfig {
                                substeps,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
                        let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
                        w.set_body_mass_properties(
                            b,
                            10.,
                            Vec3::ZERO,
                            SymMat3::from_diagonal(Vec3::splat(10.)),
                        )
                        .unwrap();
                        let drive = JointDrive3d {
                            speed: 20.,
                            max_effort: cap,
                        };
                        let f = JointFrame3d::default();
                        let d = match kind {
                            0 => JointDesc3d::motor(a, b, f, Vec3::X * 20., Vec3::ZERO, cap, cap),
                            1 => JointDesc3d::revolute(a, b, f, None, Some(drive)),
                            2 => JointDesc3d::prismatic(a, b, f, None, Some(drive)),
                            _ => {
                                let mut axes = [JointAxis3d::Free; 6];
                                axes[0] = JointAxis3d::Motorized(drive);
                                JointDesc3d::generic_6dof(a, b, f, axes)
                            }
                        };
                        let id = w
                            .create_joint(if kind == 1 {
                                d.with_break_torque(cap * factor)
                            } else {
                                d.with_break_force(cap * factor)
                            })
                            .unwrap();
                        w.step(1. / hz).unwrap();
                        assert!(w.events().quarantined.is_empty());
                        assert_eq!(
                            w.broken_joints().len(),
                            usize::from(factor < 1.),
                            "kind={kind} cap={cap} hz={hz} steps={substeps} factor={factor} {:?}",
                            w.broken_joints()
                        );
                        if let Some(e) = w.broken_joints().first() {
                            assert_eq!(e.joint_id, id);
                            assert!(
                                ((if kind == 1 { e.torque } else { e.force }) - cap).abs() < 1e-4
                            );
                        }
                        let (v, spin) = w.body_velocity(b).unwrap();
                        assert!(
                            ((if kind == 1 { spin.x } else { v.x }).abs() * hz * 10. - cap).abs()
                                < 0.001
                        );
                    }
                }
            }
        }
    }
    // A representable momentum change can imply a force beyond f32::MAX.
    let mut w = world(Vec3::ZERO);
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.set_body_mass_properties(b, 1e15, Vec3::ZERO, SymMat3::from_diagonal(Vec3::splat(1.)))
        .unwrap();
    w.set_body_velocity(b, Vec3::X * 1e18, Vec3::ZERO).unwrap();
    w.create_joint(JointDesc3d::spherical(a, b, JointFrame3d::default()).with_break_force(1.))
        .unwrap();
    w.step(1e-6).unwrap();
    assert!(w.events().quarantined.is_empty());
    assert_eq!(w.broken_joints().len(), 1);
    assert_eq!(w.broken_joints()[0].force, f32::MAX);
}

#[test]
fn buoyancy_se3_tilted_oak_plank_drag_continuity_and_compound_drag_invariance() {
    let run = |origin: Vec3, q: Quat, omega: f32| {
        let mut w = world(Vec3::ZERO);
        let mut desc = BodyDesc3d::dynamic_at(origin);
        desc.rotation = q;
        let b = w.create_body(desc).unwrap();
        w.attach_shape(b, solid(Vec3::new(0.8, 0.12, 0.4), 700.))
            .unwrap();
        let v = Vec3::new(8., -1., 0.);
        w.set_body_velocity(b, q.rotate(v), q.rotate(Vec3::Z * omega))
            .unwrap();
        let mut f = BuoyancySurface3d::try_new(origin, q.rotate(Vec3::Y), 1000.).unwrap();
        f.linear_drag = 1.5;
        f.angular_drag = 1.5;
        let r = w.apply_buoyancy_impulse(b, &f, 1. / 60.).unwrap();
        assert!((r.waterplane_area - 0.32).abs() < 1e-6);
        let (next, spin) = w.body_velocity(b).unwrap();
        let next = q.inv_rotate(next);
        let spin = q.inv_rotate(spin);
        let inertia = Vec3::new(
            0.12 * 0.12 + 0.4 * 0.4,
            0.8 * 0.8 + 0.4 * 0.4,
            0.8 * 0.8 + 0.12 * 0.12,
        ) * (1. / 12.);
        assert!(
            next.length_squared()
                + inertia.dot(Vec3::new(spin.x * spin.x, spin.y * spin.y, spin.z * spin.z))
                < v.length_squared() + inertia.z * omega * omega
        );
        (next, spin)
    };
    let spins = [-0.05, 0., 0.05].map(|omega| {
        let (v, a) = run(Vec3::ZERO, Quat::IDENTITY, omega);
        let (u, b) = run(Vec3::new(13.7, -4.2, 8.9), frame(), omega);
        assert!((v - u).length() < 1e-4 && (a - b).length() < 1e-4);
        b.z
    });
    assert!(
        spins[0] < spins[1] && spins[1] < spins[2] && spins[2] < 0.,
        "{spins:?}"
    );
    let drag = |count| {
        let mut w = world(Vec3::ZERO);
        let b = w.create_body(BodyDesc3d::dynamic_at(-Vec3::Y)).unwrap();
        let h = w
            .attach_mutable_compound(b, &MutableCompoundShape3d::new())
            .unwrap();
        let width = 4. / count as f32;
        for i in 0..count {
            let mut d = solid(Vec3::new(width, 1., 1.), 700.);
            d.local_transform.p = Vec3::X * ((i as f32 + 0.5) * width - 2.);
            w.add_compound_child(h, d).unwrap();
        }
        w.set_body_linear_velocity(b, Vec3::X * 4.).unwrap();
        let f = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.).unwrap();
        let r = w.query_buoyancy(b, &f).unwrap();
        -w.apply_buoyancy_with_options(b, r, &f, 1. / 60., BuoyancyWakePolicy::PreserveSleep, 1.)
            .unwrap()
            .linear_drag_impulse
            .x
    };
    let one = drag(1);
    assert!(one > 0. && (drag(8) / one - 1.).abs() < 0.01);
}

#[test]
fn waterplane_sections_match_analytic_disks_and_stadium() {
    let pi = std::f64::consts::PI;
    for (shape, n, expected) in [
        (Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()), Vec3::Y, pi),
        (
            Shape3d::Cylinder(Cylinder3d::try_new(2., 1.).unwrap()),
            Vec3::Y,
            pi,
        ),
        (
            Shape3d::Cylinder(Cylinder3d::try_new(2., 1.).unwrap()),
            Vec3::X,
            8.,
        ),
        (
            Shape3d::Capsule(Capsule3d::try_vertical(2., 1.).unwrap()),
            Vec3::X,
            8. + pi,
        ),
        (
            Shape3d::Capsule(Capsule3d::try_vertical(2., 1.).unwrap()),
            Vec3::Y,
            pi,
        ),
    ] {
        let mut w = world(Vec3::ZERO);
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
        let f = BuoyancySurface3d::try_new(Vec3::ZERO, n, 1000.).unwrap();
        let r = w.query_buoyancy(id, &f).unwrap();
        assert!((r.waterplane_area - expected).abs() < 1e-10, "{r:?}");
    }
}
