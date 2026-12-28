//! Contact mechanics laws: 3D multi-point torsional friction, turntable coupling, single-point
//! spin/rolling isolation, inclined-plane static/kinetic friction thresholds, tall stack stability,
//! and restitution rebound height bounds across 2D and 3D.

use baryx::d2::{BodyDesc2d, Box2d, Circle2d, Shape2d, ShapeDesc2d, SolverConfig, World2d};
use baryx::d3::{
    BodyDesc3d, Box3d, ConvexHull3d, Cylinder3d, DigestMode, Shape3d, ShapeDesc3d, Sphere3d,
    World3d,
};
use baryx::foundation::math::{Quat, Rot2, Vec2, Vec3, abs_f32, max_f32, sin_cos};
use baryx::foundation::simd::SimdMode;

use crate::DT;

fn hex_prism_shape(radius: f32, half_h: f32) -> Shape3d {
    let mut pts = Vec::with_capacity(12);
    for i in 0..6 {
        let a = i as f32 * (core::f32::consts::TAU / 6.0);
        let (s, c) = sin_cos(a);
        pts.push(Vec3::new(radius * c, -half_h, radius * s));
        pts.push(Vec3::new(radius * c, half_h, radius * s));
    }
    Shape3d::ConvexHull(ConvexHull3d::try_from_points(&pts, 0.0).unwrap().into())
}

#[test]
fn flat_contact_patch_torsional_friction_stops_spinning_shapes_3d() {
    let shapes: [(&str, Shape3d, f32); 4] = [
        (
            "cube",
            Shape3d::Box(Box3d::try_new(Vec3::splat(0.36)).unwrap()),
            0.36,
        ),
        (
            "flat_plank",
            Shape3d::Box(Box3d::try_new(Vec3::new(0.6, 0.1, 0.3)).unwrap()),
            0.1,
        ),
        (
            "cylinder",
            Shape3d::Cylinder(Cylinder3d::try_new(0.3, 0.4).unwrap()),
            0.3,
        ),
        ("hex_prism", hex_prism_shape(0.45, 0.25), 0.25),
    ];

    for (name, shape, half_y) in shapes {
        // Default ShapeDesc3d has twist_resistance == 0.0 and friction == 0.6.
        let mut w = World3d::try_with_config(
            Vec3::new(0.0, -9.81, 0.0),
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            fl,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
            )),
        )
        .unwrap();

        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, half_y, 0.0));
        bd.angular_velocity = Vec3::new(0.0, 8.0, 0.0);
        let id = w.create_body(bd).unwrap();
        w.attach_shape(id, ShapeDesc3d::new(shape.clone())).unwrap();

        let mut prev_wy = 8.0_f32;
        for t in 0..90 {
            w.step(DT).unwrap();
            let (v, ang) = w.body_velocity(id).unwrap();
            let wy = ang.y;
            assert!(
                wy >= -1e-3 && wy <= prev_wy + 1e-3,
                "{name} torsional friction non-passive at t={t}: wy={wy} prev={prev_wy}"
            );
            let horiz_speed = Vec2::new(v.x, v.z).length();
            assert!(
                horiz_speed < 0.02,
                "{name} gained spurious lateral speed at t={t}: v={v:?}"
            );
            prev_wy = wy;
        }
        let (_, w_end) = w.body_velocity(id).unwrap();
        let p_end = w.body_transform(id).unwrap().p;
        assert!(
            Vec2::new(p_end.x, p_end.z).length() < 0.01,
            "{name} drifted horizontally while spinning in place: p={p_end:?}"
        );
        assert!(
            w_end.length() < 0.05,
            "{name} failed to stop spinning under default friction: w={w_end:?}"
        );
    }

    // Frictionless floor preserves yaw spin; higher friction stops strictly faster.
    let spin_after = |friction: f32, ticks: usize, mode: SimdMode| {
        let mut w = World3d::try_with_config(
            Vec3::new(0.0, -9.81, 0.0),
            SolverConfig {
                enable_sleeping: false,
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        let mut fsh = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
        ));
        fsh.friction = friction;
        w.attach_shape(fl, fsh).unwrap();
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.36, 0.0));
        bd.angular_velocity = Vec3::new(0.0, 12.0, 0.0);
        let id = w.create_body(bd).unwrap();
        let mut bsh = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.36)).unwrap()));
        bsh.friction = friction;
        w.attach_shape(id, bsh).unwrap();
        for _ in 0..ticks {
            w.step(DT).unwrap();
        }
        (
            w.body_velocity(id).unwrap().1.y,
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };

    let (w_zero, _) = spin_after(0.0, 60, SimdMode::Auto);
    assert!(
        abs_f32(w_zero - 12.0) < 0.02,
        "frictionless box lost yaw spin: wy={w_zero}"
    );
    let (w_low, _) = spin_after(0.2, 8, SimdMode::Auto);
    let (w_high, d_auto) = spin_after(0.8, 8, SimdMode::Auto);
    assert!(
        w_high < w_low && w_low < 12.0,
        "higher friction should brake yaw faster: low={w_low} high={w_high}"
    );
    let (_, d_scalar) = spin_after(0.8, 8, SimdMode::Scalar4);
    let (_, d_wide4) = spin_after(0.8, 8, SimdMode::Wide4);
    assert_eq!(d_scalar, d_wide4);
    assert_eq!(d_scalar, d_auto);
}

#[test]
fn kinematic_turntable_rotates_box_resting_on_top_via_patch_twist_friction_3d() {
    let mut w = World3d::new();
    let mut disk_desc = BodyDesc3d::kinematic_at(Vec3::new(0.0, -0.25, 0.0));
    disk_desc.angular_velocity = Vec3::new(0.0, 1.5, 0.0);
    let table = w.create_body(disk_desc).unwrap();
    w.attach_shape(
        table,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(4.0, 0.25, 4.0)).unwrap(),
        )),
    )
    .unwrap();

    let box_id = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        box_id,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
    )
    .unwrap();

    for _ in 0..60 {
        w.step(DT).unwrap();
    }
    let (_, omega) = w.body_velocity(box_id).unwrap();
    assert!(
        abs_f32(omega.y - 1.5) < 0.05,
        "box on rotating turntable failed to co-rotate via patch twist friction: w={omega:?}"
    );
}

#[test]
fn single_point_sphere_isolates_explicit_twist_and_rolling_resistance_3d() {
    let run_spin = |twist: f32| {
        let mut w = World3d::try_with_config(
            Vec3::new(0.0, -9.81, 0.0),
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            fl,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
            )),
        )
        .unwrap();
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
        bd.angular_velocity = Vec3::new(0.0, 6.0, 0.0);
        let s = w.create_body(bd).unwrap();
        let mut sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        sh.twist_resistance = twist;
        w.attach_shape(s, sh).unwrap();
        for _ in 0..120 {
            w.step(DT).unwrap();
        }
        w.body_velocity(s).unwrap().1.y
    };

    // Single-point contact has zero geometric lever arm: twist == 0 preserves spin; twist > 0 stops it.
    assert!(
        abs_f32(run_spin(0.0) - 6.0) < 0.02,
        "sphere with zero twist_resistance lost spin"
    );
    assert!(
        run_spin(0.08) < 0.05,
        "sphere with explicit twist_resistance failed to stop"
    );

    // Rolling resistance slows rolling sphere monotonically without affecting zero-resistance roll.
    let run_roll = |rolling: f32| {
        let mut w = World3d::try_with_config(
            Vec3::new(0.0, -9.81, 0.0),
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            fl,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(40.0, 0.5, 5.0)).unwrap(),
            )),
        )
        .unwrap();
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
        bd.linear_velocity = Vec3::new(5.0, 0.0, 0.0);
        let s = w.create_body(bd).unwrap();
        let mut sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        sh.rolling_resistance = rolling;
        w.attach_shape(s, sh).unwrap();
        for _ in 0..120 {
            w.step(DT).unwrap();
        }
        w.body_velocity(s).unwrap().0.x
    };
    let v_free = run_roll(0.0);
    let v_drag = run_roll(0.05);
    // Analytical rolling deceleration: a = (5/7) * (c_r / R) * g -> dv ~= 1.40 m/s over 2 s.
    let expected_free = 5.0 * (5.0 / 7.0);
    let expected_drag = expected_free - (5.0 / 7.0) * (0.05 / 0.5) * 9.81 * 2.0;
    assert!(
        abs_f32(v_free - expected_free) < 0.15 && abs_f32(v_drag - expected_drag) < 0.15,
        "rolling resistance contract failed: free={v_free} (exp {expected_free}) drag={v_drag} (exp {expected_drag})"
    );
}

#[test]
fn inclined_plane_static_and_kinetic_friction_threshold_2d_and_3d() {
    // mu = 0.6 -> critical angle atan(0.6) ~= 30.96 deg.
    // At 20 deg (tan = 0.364 < 0.6), box must stay pinned; at 40 deg (tan = 0.839 > 0.6), it slides.
    let mu = 0.6_f32;
    let hold_angle = 20.0_f32.to_radians();
    let slide_angle = 40.0_f32.to_radians();

    for &(angle, should_slide) in &[(hold_angle, false), (slide_angle, true)] {
        let (s, c) = sin_cos(angle);
        // 3D ramp + box.
        let mut w3 = World3d::new();
        let mut r3d = BodyDesc3d::static_at(Vec3::ZERO);
        r3d.rotation = Quat::from_axis_angle(Vec3::Z, -angle);
        let r3 = w3.create_body(r3d).unwrap();
        let mut r3s = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(15.0, 0.25, 3.0)).unwrap(),
        ));
        r3s.friction = mu;
        w3.attach_shape(r3, r3s).unwrap();

        let n3 = Vec3::new(s, c, 0.0);
        let t3 = Vec3::new(c, -s, 0.0);
        let start3 = n3 * 0.75;
        let mut b3d = BodyDesc3d::dynamic_at(start3);
        b3d.rotation = Quat::from_axis_angle(Vec3::Z, -angle);
        let b3 = w3.create_body(b3d).unwrap();
        let mut b3s = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        b3s.friction = mu;
        w3.attach_shape(b3, b3s).unwrap();

        for _ in 0..90 {
            w3.step(DT).unwrap();
        }
        let travel3 = (w3.body_transform(b3).unwrap().p - start3).dot(t3);
        if should_slide {
            let expected = 0.5 * 9.81 * (s - mu * c) * 1.5 * 1.5;
            assert!(
                abs_f32(travel3 - expected) < expected * 0.2,
                "3D kinetic slide mismatch: travel={travel3:.3} expected={expected:.3}"
            );
        } else {
            assert!(
                abs_f32(travel3) < 0.03,
                "3D static friction failed to hold on 20-deg slope: travel={travel3:.4}"
            );
        }

        // 2D ramp + box.
        let mut w2 = World2d::new();
        let mut r2d = BodyDesc2d::static_at(Vec2::ZERO);
        r2d.rotation = Rot2::from_radians(-angle);
        let r2 = w2.create_body(r2d).unwrap();
        let mut r2s =
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(15.0, 0.25)).unwrap()));
        r2s.friction = mu;
        w2.attach_shape(r2, r2s).unwrap();

        let n2 = Vec2::new(s, c);
        let t2 = Vec2::new(c, -s);
        let start2 = n2 * 0.75;
        let mut b2d = BodyDesc2d::dynamic_at(start2);
        b2d.rotation = Rot2::from_radians(-angle);
        let b2 = w2.create_body(b2d).unwrap();
        let mut b2s = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
        b2s.friction = mu;
        w2.attach_shape(b2, b2s).unwrap();

        for _ in 0..90 {
            w2.step_default(DT).unwrap();
        }
        let travel2 = (w2.body_transform(b2).unwrap().p - start2).dot(t2);
        if should_slide {
            let expected = 0.5 * 9.81 * (s - mu * c) * 1.5 * 1.5;
            assert!(
                abs_f32(travel2 - expected) < expected * 0.2,
                "2D kinetic slide mismatch: travel={travel2:.3} expected={expected:.3}"
            );
        } else {
            assert!(
                abs_f32(travel2) < 0.03,
                "2D static friction failed to hold on 20-deg slope: travel={travel2:.4}"
            );
        }
    }
}

#[test]
fn tall_stack_and_heavy_on_light_stack_settle_stably_2d_and_3d() {
    // 3D: 10-box vertical tower + separate 10:1 heavy-on-light 3-box stack.
    let mut w3 = World3d::new();
    let fl3 = w3
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    w3.attach_shape(
        fl3,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(20.0, 0.5, 20.0)).unwrap(),
        )),
    )
    .unwrap();

    let mut tower3 = Vec::new();
    for i in 0..10 {
        let b = w3
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5 + i as f32, 0.0)))
            .unwrap();
        w3.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
        tower3.push(b);
    }
    let mut heavy3 = Vec::new();
    for (i, density) in [1.0_f32, 1.0, 10.0].into_iter().enumerate() {
        let b = w3
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, 0.5 + i as f32, 0.0)))
            .unwrap();
        let mut sh = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        sh.density = density;
        w3.attach_shape(b, sh).unwrap();
        heavy3.push(b);
    }
    for _ in 0..240 {
        w3.step(DT).unwrap();
    }
    for (i, &b) in tower3.iter().enumerate() {
        let p = w3.body_transform(b).unwrap().p;
        let (v, omega) = w3.body_velocity(b).unwrap();
        assert!(
            abs_f32(p.x) < 0.05
                && abs_f32(p.z) < 0.05
                && abs_f32(p.y - (0.5 + i as f32)) < 0.08
                && v.length() < 0.05
                && omega.length() < 0.05,
            "3D tower box {i} unstable: p={p:?} v={v:?} w={omega:?}"
        );
    }
    let top_h3 = w3.body_transform(heavy3[2]).unwrap().p;
    assert!(
        abs_f32(top_h3.x - 5.0) < 0.05 && top_h3.y > 2.35,
        "3D 10:1 heavy-on-light stack collapsed: {top_h3:?}"
    );

    // 2D: 10-box vertical tower + 10:1 heavy-on-light 3-box stack.
    let mut w2 = World2d::new();
    let fl2 = w2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w2.attach_shape(
        fl2,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20.0, 0.5)).unwrap())),
    )
    .unwrap();
    let mut tower2 = Vec::new();
    for i in 0..10 {
        let b = w2
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5 + i as f32)))
            .unwrap();
        w2.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
        )
        .unwrap();
        tower2.push(b);
    }
    let mut heavy2 = Vec::new();
    for (i, density) in [1.0_f32, 1.0, 10.0].into_iter().enumerate() {
        let b = w2
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.5 + i as f32)))
            .unwrap();
        let mut sh = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
        sh.density = density;
        w2.attach_shape(b, sh).unwrap();
        heavy2.push(b);
    }
    for _ in 0..240 {
        w2.step_default(DT).unwrap();
    }
    for (i, &b) in tower2.iter().enumerate() {
        let p = w2.body_transform(b).unwrap().p;
        let (v, omega) = w2.body_velocity(b).unwrap();
        assert!(
            abs_f32(p.x) < 0.05
                && abs_f32(p.y - (0.5 + i as f32)) < 0.08
                && v.length() < 0.05
                && abs_f32(omega) < 0.05,
            "2D tower box {i} unstable: p={p:?} v={v:?} w={omega}"
        );
    }
    let top_h2 = w2.body_transform(heavy2[2]).unwrap().p;
    assert!(
        abs_f32(top_h2.x - 5.0) < 0.05 && top_h2.y > 2.35,
        "2D 10:1 heavy-on-light stack collapsed: {top_h2:?}"
    );
}

#[test]
fn bouncing_ball_obeys_restitution_height_law_and_passivity_2d_and_3d() {
    let r = 0.5_f32;
    let drop_h = 4.0_f32;
    for e in [0.0_f32, 0.5, 0.8] {
        // 3D ball drop from y = r + drop_h.
        let mut w3 = World3d::try_with_config(
            Vec3::new(0.0, -9.81, 0.0),
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let fl3 = w3
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w3.attach_shape(
            fl3,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(10.0, 0.5, 10.0)).unwrap(),
            )),
        )
        .unwrap();
        let b3 = w3
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, r + drop_h, 0.0)))
            .unwrap();
        let mut s3 = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()));
        s3.restitution = e;
        w3.attach_shape(b3, s3).unwrap();
        let mut touched = false;
        let mut peak3 = 0.0_f32;
        for _ in 0..180 {
            w3.step(DT).unwrap();
            let h = w3.body_transform(b3).unwrap().p.y - r;
            if h < 0.08 {
                touched = true;
            } else if touched {
                peak3 = max_f32(peak3, h);
            }
        }
        let expected = e * e * drop_h;
        assert!(
            touched && peak3 <= drop_h + 0.02 && abs_f32(peak3 - expected) < 0.35,
            "3D restitution height law violated (e={e}): peak={peak3:.3} expected={expected:.3}"
        );

        // 2D ball drop.
        let mut w2 = World2d::try_with_config(
            Vec2::new(0.0, -9.81),
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let fl2 = w2
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w2.attach_shape(
            fl2,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
        )
        .unwrap();
        let b2 = w2
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, r + drop_h)))
            .unwrap();
        let mut s2 = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()));
        s2.restitution = e;
        w2.attach_shape(b2, s2).unwrap();
        let mut touched2 = false;
        let mut peak2 = 0.0_f32;
        for _ in 0..180 {
            w2.step_default(DT).unwrap();
            let h = w2.body_transform(b2).unwrap().p.y - r;
            if h < 0.08 {
                touched2 = true;
            } else if touched2 {
                peak2 = max_f32(peak2, h);
            }
        }
        assert!(
            touched2 && peak2 <= drop_h + 0.02 && abs_f32(peak2 - expected) < 0.35,
            "2D restitution height law violated (e={e}): peak={peak2:.3} expected={expected:.3}"
        );
    }
}
