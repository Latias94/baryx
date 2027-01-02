//! Continuous collision detection under gravity: rolling, sliding, slopes, dynamic momentum
//! transfer, and thin-wall anti-tunneling across 2D and 3D.

use baryx::d2::geom::ChainSegment2d;
use baryx::d2::{
    BodyDesc2d, Box2d, Circle2d, DigestMode, Shape2d, ShapeDesc2d, SolverConfig, World2d,
};
use baryx::d3::{BodyDesc3d, Box3d, Shape3d, ShapeDesc3d, Sphere3d, TriMesh3d, World3d};
use baryx::foundation::math::{Quat, Rot2, Vec2, Vec3, abs_f32, min_f32, sin_cos};
use baryx::foundation::simd::SimdMode;

use crate::DT;

#[test]
fn rolling_bullet_under_gravity_matches_analytical_rolling_2d_and_3d() {
    // 3D: solid sphere (I = 2/5 m R^2) launched horizontally at v0 = 8 m/s on Box and TriMesh
    // floors, both dropped from air and starting in contact, across 4 and 8 substeps.
    for use_mesh in [false, true] {
        for start_touching in [false, true] {
            for substeps in [4_u32, 8] {
                let mut w = World3d::try_with_config(
                    Vec3::new(0.0, -9.81, 0.0),
                    SolverConfig {
                        substeps,
                        enable_sleeping: false,
                        ..Default::default()
                    },
                )
                .unwrap();
                if use_mesh {
                    let verts = vec![
                        Vec3::new(-2.0, 0.0, -4.0),
                        Vec3::new(30.0, 0.0, -4.0),
                        Vec3::new(30.0, 0.0, 4.0),
                        Vec3::new(-2.0, 0.0, 4.0),
                    ];
                    let mesh = TriMesh3d::try_new(verts, vec![[0, 2, 1], [0, 3, 2]]).unwrap();
                    let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
                    w.attach_shape(fl, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
                        .unwrap();
                } else {
                    let fl = w
                        .create_body(BodyDesc3d::static_at(Vec3::new(14.0, -0.5, 0.0)))
                        .unwrap();
                    w.attach_shape(
                        fl,
                        ShapeDesc3d::new(Shape3d::Box(
                            Box3d::try_new(Vec3::new(25.0, 0.5, 5.0)).unwrap(),
                        )),
                    )
                    .unwrap();
                }
                // Thin 1 cm stopping wall at x = 22.0.
                let wall = w
                    .create_body(BodyDesc3d::static_at(Vec3::new(22.0, 2.0, 0.0)))
                    .unwrap();
                w.attach_shape(
                    wall,
                    ShapeDesc3d::new(Shape3d::Box(
                        Box3d::try_new(Vec3::new(0.005, 3.0, 4.0)).unwrap(),
                    )),
                )
                .unwrap();

                let r = 0.46_f32;
                let mut desc = BodyDesc3d::dynamic_at(Vec3::new(
                    0.0,
                    if start_touching { r } else { 1.5 },
                    0.0,
                ));
                desc.is_bullet = true;
                desc.linear_velocity = Vec3::new(8.0, 0.0, 0.0);
                let ball = w.create_body(desc).unwrap();
                let mut sp = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()));
                sp.density = 4.0;
                w.attach_shape(ball, sp).unwrap();

                // Sample free rolling at t = 2.5s (150 ticks, before reaching wall at x = 22).
                for _ in 0..150 {
                    w.step(DT).unwrap();
                }
                let p_mid = w.body_transform(ball).unwrap().p;
                let (v_mid, w_mid) = w.body_velocity(ball).unwrap();
                let expected_v = 8.0 * (5.0 / 7.0);
                assert!(
                    p_mid.x > 13.0 && p_mid.y > r - 0.03 && p_mid.y < r + 0.03,
                    "3D bullet glued or sank (mesh={use_mesh} touch={start_touching} sub={substeps}): pos={p_mid:?}"
                );
                assert!(
                    abs_f32(v_mid.x - expected_v) < 0.2,
                    "3D bullet rolling speed mismatch (mesh={use_mesh} touch={start_touching} sub={substeps}): vx={} expected={expected_v}",
                    v_mid.x
                );
                assert!(
                    abs_f32(w_mid.z + v_mid.x / r) < 0.4,
                    "3D bullet pure-rolling condition violated: vx={} wz={}",
                    v_mid.x,
                    w_mid.z
                );

                // Continue until it hits the thin wall at x = 22.0 — must not tunnel through!
                for _ in 0..180 {
                    w.step(DT).unwrap();
                }
                let p_end = w.body_transform(ball).unwrap().p;
                assert!(
                    p_end.x < 22.0,
                    "3D rolling bullet tunneled through thin wall: x={}",
                    p_end.x
                );
            }
        }
    }

    // 2D: solid disk (I = 1/2 m R^2) launched at v0 = 8 m/s on Box and Chain floors.
    for use_chain in [false, true] {
        for start_touching in [false, true] {
            let mut w = World2d::try_with_config(
                Vec2::new(0.0, -9.81),
                SolverConfig {
                    enable_sleeping: false,
                    ..Default::default()
                },
            )
            .unwrap();
            if use_chain {
                let fl = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
                let seg = ChainSegment2d::try_new(
                    Vec2::new(-10.0, 0.0),
                    Vec2::new(-2.0, 0.0),
                    Vec2::new(30.0, 0.0),
                    Vec2::new(40.0, 0.0),
                )
                .unwrap();
                w.attach_shape(fl, ShapeDesc2d::new(Shape2d::ChainSegment(seg)))
                    .unwrap();
            } else {
                let fl = w
                    .create_body(BodyDesc2d::static_at(Vec2::new(14.0, -0.5)))
                    .unwrap();
                w.attach_shape(
                    fl,
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(25.0, 0.5)).unwrap())),
                )
                .unwrap();
            }
            let wall = w
                .create_body(BodyDesc2d::static_at(Vec2::new(22.0, 2.0)))
                .unwrap();
            w.attach_shape(
                wall,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.005, 3.0)).unwrap())),
            )
            .unwrap();

            let r = 0.5_f32;
            let mut desc =
                BodyDesc2d::dynamic_at(Vec2::new(0.0, if start_touching { r } else { 1.5 }));
            desc.is_bullet = true;
            desc.linear_velocity = Vec2::new(8.0, 0.0);
            let ball = w.create_body(desc).unwrap();
            w.attach_shape(
                ball,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap())),
            )
            .unwrap();

            for _ in 0..150 {
                w.step(DT).unwrap();
            }
            let p_mid = w.body_transform(ball).unwrap().p;
            let (v_mid, w_mid) = w.body_velocity(ball).unwrap();
            let expected_v = 8.0 * (2.0 / 3.0);
            assert!(
                p_mid.x > 12.0 && abs_f32(p_mid.y - r) < 0.03,
                "2D bullet glued or sank (chain={use_chain} touch={start_touching}): pos={p_mid:?}"
            );
            assert!(
                abs_f32(v_mid.x - expected_v) < 0.2,
                "2D bullet rolling speed mismatch (chain={use_chain} touch={start_touching}): vx={} expected={expected_v}",
                v_mid.x
            );
            assert!(
                abs_f32(w_mid + v_mid.x / r) < 0.4,
                "2D bullet pure-rolling condition violated: vx={} w={w_mid}",
                v_mid.x
            );

            for _ in 0..180 {
                w.step(DT).unwrap();
            }
            assert!(
                w.body_transform(ball).unwrap().p.x < 22.0,
                "2D rolling bullet tunneled through thin wall"
            );
        }
    }
}

#[test]
fn bullet_sliding_box_under_gravity_follows_coulomb_stopping_distance_2d_and_3d() {
    let v0 = 6.0_f32;
    let mu = 0.5_f32;
    let expected_d = (v0 * v0) / (2.0 * mu * 9.81); // ~3.67 m

    // 3D sliding bullet box.
    let mut w3 = World3d::new();
    let fl3 = w3
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    let mut fl3_sh = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(30.0, 0.5, 5.0)).unwrap(),
    ));
    fl3_sh.friction = mu;
    w3.attach_shape(fl3, fl3_sh).unwrap();
    let mut b3d = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
    b3d.is_bullet = true;
    b3d.linear_velocity = Vec3::new(v0, 0.0, 0.0);
    let b3 = w3.create_body(b3d).unwrap();
    let mut b3_sh = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    b3_sh.friction = mu;
    w3.attach_shape(b3, b3_sh).unwrap();
    for _ in 0..120 {
        w3.step(DT).unwrap();
    }
    let p3 = w3.body_transform(b3).unwrap().p;
    let (v3, _) = w3.body_velocity(b3).unwrap();
    assert!(
        v3.length() < 0.05 && abs_f32(p3.x - expected_d) < 0.4,
        "3D bullet box glued or drifted: pos={p3:?} vel={v3:?} expected_x={expected_d:.2}"
    );

    // 2D sliding bullet box.
    let mut w2 = World2d::new();
    let fl2 = w2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let mut fl2_sh = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(30.0, 0.5)).unwrap()));
    fl2_sh.friction = mu;
    w2.attach_shape(fl2, fl2_sh).unwrap();
    let mut b2d = BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5));
    b2d.is_bullet = true;
    b2d.linear_velocity = Vec2::new(v0, 0.0);
    let b2 = w2.create_body(b2d).unwrap();
    let mut b2_sh = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
    b2_sh.friction = mu;
    w2.attach_shape(b2, b2_sh).unwrap();
    for _ in 0..120 {
        w2.step(DT).unwrap();
    }
    let p2 = w2.body_transform(b2).unwrap().p;
    let (v2, _) = w2.body_velocity(b2).unwrap();
    assert!(
        v2.length() < 0.05 && abs_f32(p2.x - expected_d) < 0.4,
        "2D bullet box glued or drifted: pos={p2:?} vel={v2:?} expected_x={expected_d:.2}"
    );
}

#[test]
fn bullet_cannonball_knocks_pyramid_and_keeps_rolling_with_cross_simd_parity() {
    let run = |mode: SimdMode| {
        let mut w = World3d::try_with_config(
            Vec3::new(0.0, -9.81, 0.0),
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.2, 0.0)))
            .unwrap();
        w.attach_shape(
            fl,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(40.0, 0.2, 40.0)).unwrap(),
            )),
        )
        .unwrap();

        let mut pyramid = Vec::new();
        for row in 0..5 {
            let width = 5 - row;
            for i in 0..width {
                let p = Vec3::new(
                    (i as f32 - (width - 1) as f32 * 0.5) * 1.08,
                    row as f32 + 0.5,
                    0.0,
                );
                let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
                w.attach_shape(
                    id,
                    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                )
                .unwrap();
                pyramid.push((id, p));
            }
        }
        for _ in 0..30 {
            w.step(DT).unwrap();
        }

        let dir = Vec3::new(0.0, -0.1, -1.0).normalize_or_zero();
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.2, 0.0) - dir * 6.0);
        bd.is_bullet = true;
        let ball = w.create_body(bd).unwrap();
        let mut sp = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.46).unwrap()));
        sp.density = 4.0;
        w.attach_shape(ball, sp).unwrap();
        w.apply_impulse(ball, dir * 35.0 + Vec3::Y * 2.0).unwrap();

        let mut p_120 = Vec3::ZERO;
        let mut min_y = f32::INFINITY;
        for t in 0..180 {
            w.step(DT).unwrap();
            let p = w.body_transform(ball).unwrap().p;
            min_y = min_f32(min_y, p.y);
            if t == 119 {
                p_120 = p;
            }
        }
        let p_180 = w.body_transform(ball).unwrap().p;
        let (v_180, w_180) = w.body_velocity(ball).unwrap();
        let moved_boxes = pyramid
            .iter()
            .filter(|&&(id, p0)| (w.body_transform(id).unwrap().p - p0).length() > 0.3)
            .count();
        assert!(
            moved_boxes >= 4,
            "bullet failed to transfer momentum to dynamic pyramid: only {moved_boxes} boxes moved"
        );
        assert!(
            min_y > 0.42,
            "bullet sank/tunneled through floor: min_y={min_y}"
        );
        let roll_dist = Vec3::new(p_180.x - p_120.x, 0.0, p_180.z - p_120.z).length();
        assert!(
            roll_dist > 0.5,
            "bullet froze on floor after pyramid impact: p120={p_120:?} p180={p_180:?}"
        );
        let horiz_v = Vec3::new(v_180.x, 0.0, v_180.z).length();
        assert!(
            abs_f32(horiz_v - w_180.length() * 0.46) < 0.5,
            "bullet not cleanly rolling on floor: horiz_v={horiz_v} w={w_180:?}"
        );
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };

    let d_scalar = run(SimdMode::Scalar4);
    let d_wide4 = run(SimdMode::Wide4);
    let d_auto = run(SimdMode::Auto);
    assert_eq!(d_scalar, d_wide4);
    assert_eq!(d_scalar, d_auto);
}

#[test]
fn bullet_rolls_smoothly_down_inclined_ramp_2d_and_3d() {
    let angle = 20.0_f32.to_radians();
    let (s, c) = sin_cos(angle);
    let t_sim = 1.5_f32;
    let steps = (t_sim / DT) as usize;

    // 3D sphere on 20-deg ramp: a = (5/7) g sin(theta), d = 0.5 * a * t^2.
    let mut w3 = World3d::new();
    let mut ramp3 = BodyDesc3d::static_at(Vec3::ZERO);
    ramp3.rotation = Quat::from_axis_angle(Vec3::Z, -angle);
    let r3 = w3.create_body(ramp3).unwrap();
    let mut r3_sh = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(15.0, 0.25, 3.0)).unwrap(),
    ));
    r3_sh.friction = 0.8;
    w3.attach_shape(r3, r3_sh).unwrap();

    let radius = 0.4_f32;
    let normal3 = Vec3::new(s, c, 0.0);
    let tangent3 = Vec3::new(c, -s, 0.0);
    let start3 = tangent3 * (-8.0) + normal3 * (0.25 + radius);
    let mut b3d = BodyDesc3d::dynamic_at(start3);
    b3d.is_bullet = true;
    let b3 = w3.create_body(b3d).unwrap();
    let mut b3_sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(radius).unwrap()));
    b3_sh.friction = 0.8;
    w3.attach_shape(b3, b3_sh).unwrap();
    for _ in 0..steps {
        w3.step(DT).unwrap();
    }
    let travel3 = (w3.body_transform(b3).unwrap().p - start3).dot(tangent3);
    let expected3 = 0.5 * (5.0 / 7.0) * 9.81 * s * t_sim * t_sim;
    assert!(
        abs_f32(travel3 - expected3) < expected3 * 0.12,
        "3D ramp bullet travel={travel3:.3} expected={expected3:.3}"
    );

    // 2D disk on 20-deg ramp: a = (2/3) g sin(theta).
    let mut w2 = World2d::new();
    let mut ramp2 = BodyDesc2d::static_at(Vec2::ZERO);
    ramp2.rotation = Rot2::from_radians(-angle);
    let r2 = w2.create_body(ramp2).unwrap();
    let mut r2_sh = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(15.0, 0.25)).unwrap()));
    r2_sh.friction = 0.8;
    w2.attach_shape(r2, r2_sh).unwrap();

    let normal2 = Vec2::new(s, c);
    let tangent2 = Vec2::new(c, -s);
    let start2 = tangent2 * (-8.0) + normal2 * (0.25 + radius);
    let mut b2d = BodyDesc2d::dynamic_at(start2);
    b2d.is_bullet = true;
    let b2 = w2.create_body(b2d).unwrap();
    let mut b2_sh = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(radius).unwrap()));
    b2_sh.friction = 0.8;
    w2.attach_shape(b2, b2_sh).unwrap();
    for _ in 0..steps {
        w2.step(DT).unwrap();
    }
    let travel2 = (w2.body_transform(b2).unwrap().p - start2).dot(tangent2);
    let expected2 = 0.5 * (2.0 / 3.0) * 9.81 * s * t_sim * t_sim;
    assert!(
        abs_f32(travel2 - expected2) < expected2 * 0.12,
        "2D ramp bullet travel={travel2:.3} expected={expected2:.3}"
    );
}

#[test]
fn high_speed_bullets_never_tunnel_thin_walls_or_floors_under_gravity_2d_and_3d() {
    for speed in [50.0_f32, 150.0, 300.0] {
        // 3D thin vertical wall + thin floor under gravity.
        let mut w3 = World3d::new();
        let wall3 = w3
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        w3.attach_shape(
            wall3,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.005, 5.0, 5.0)).unwrap(),
            )),
        )
        .unwrap();
        let mut bd3 = BodyDesc3d::dynamic_at(Vec3::new(-1.5, 2.0, 0.0));
        bd3.is_bullet = true;
        bd3.linear_velocity = Vec3::new(speed, 0.0, 0.0);
        let id3 = w3.create_body(bd3).unwrap();
        w3.attach_shape(
            id3,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap())),
        )
        .unwrap();
        for tick in 0..5 {
            w3.step(DT).unwrap();
            let p = w3.body_transform(id3).unwrap().p;
            assert!(
                p.is_finite() && p.x <= -0.1025,
                "3D bullet at {speed} m/s exceeded the 2.5 mm wall budget on tick {tick}: {p:?}"
            );
        }

        // 2D thin vertical wall under gravity.
        let mut w2 = World2d::new();
        let wall2 = w2
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 2.0)))
            .unwrap();
        w2.attach_shape(
            wall2,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.005, 5.0)).unwrap())),
        )
        .unwrap();
        let mut bd2 = BodyDesc2d::dynamic_at(Vec2::new(-1.5, 2.0));
        bd2.is_bullet = true;
        bd2.linear_velocity = Vec2::new(speed, 0.0);
        let id2 = w2.create_body(bd2).unwrap();
        w2.attach_shape(
            id2,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
        )
        .unwrap();
        for tick in 0..5 {
            w2.step(DT).unwrap();
            let p = w2.body_transform(id2).unwrap().p;
            assert!(
                p.is_finite() && p.x <= -0.1025,
                "2D bullet at {speed} m/s exceeded the 2.5 mm wall budget on tick {tick}: {p:?}"
            );
        }
    }
}

#[test]
fn bvh_topology_change_ccd_rollback_replay_is_bit_exact_2d_and_3d() {
    use baryx::d2::{DigestMode, World2dSnapshot};
    use baryx::d3::World3dSnapshot;

    // 3D: >16 rotating dynamic targets force MovingShapes::reuse (committed awake BVH),
    // while spawning a bullet after capture makes restore_snapshot tear down and rebuild
    // the awake BVH with a fresh topology. Replaying the bullet must stay 0-bit identical.
    let mut w3 = World3d::new();
    w3.set_determinism_log_enabled(true);
    let floor3 = w3
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    w3.attach_shape(
        floor3,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(20.0, 0.5, 20.0)).unwrap(),
        )),
    )
    .unwrap();
    for row in 0..7usize {
        for col in 0..(7 - row) {
            let x = (col as f32 - 0.5 * (6 - row) as f32) * 1.04;
            let y = 0.52 + row as f32 * 1.02;
            let mut bd = BodyDesc3d::dynamic_at(Vec3::new(x, y, 0.0));
            bd.angular_velocity = Vec3::new(0.15, 0.35, -0.2);
            let id = w3.create_body(bd).unwrap();
            w3.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
            )
            .unwrap();
        }
    }
    for _ in 0..12 {
        w3.step(DT).unwrap();
    }
    let mut snap3 = World3dSnapshot::default();
    w3.capture_snapshot(&mut snap3);
    let spawn_bullet_3d = |w: &mut World3d| {
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.3, 3.0, 5.5));
        bd.is_bullet = true;
        bd.linear_velocity = Vec3::new(-1.8, -0.5, -26.0);
        let id = w.create_body(bd).unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.45).unwrap())),
        )
        .unwrap();
    };
    spawn_bullet_3d(&mut w3);
    let mut run1_3d = Vec::new();
    for _ in 0..30 {
        w3.step(DT).unwrap();
        run1_3d.push((
            w3.state_digest(DigestMode::ExactInternal).unwrap(),
            w3.last_determinism_log().entries().to_vec(),
        ));
    }
    w3.restore_snapshot(&snap3).unwrap();
    spawn_bullet_3d(&mut w3);
    for (step, (expected_digest, expected_log)) in run1_3d.iter().enumerate() {
        w3.step(DT).unwrap();
        assert_eq!(
            w3.last_determinism_log().entries(),
            expected_log.as_slice(),
            "3D BVH-rebuild CCD rollback stage log diverged at step {step}"
        );
        assert_eq!(
            w3.state_digest(DigestMode::ExactInternal).unwrap(),
            *expected_digest,
            "3D BVH-rebuild CCD rollback digest diverged at step {step}"
        );
    }

    // 2D symmetric contract with >16 rotating dynamic boxes + bullet after restore.
    let mut w2 = World2d::new();
    w2.set_determinism_log_enabled(true);
    let floor2 = w2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w2.attach_shape(
        floor2,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20.0, 0.5)).unwrap())),
    )
    .unwrap();
    for row in 0..6usize {
        for col in 0..(6 - row) {
            let x = (col as f32 - 0.5 * (5 - row) as f32) * 1.04;
            let y = 0.52 + row as f32 * 1.02;
            let mut bd = BodyDesc2d::dynamic_at(Vec2::new(x, y));
            bd.angular_velocity = 0.4;
            let id = w2.create_body(bd).unwrap();
            w2.attach_shape(
                id,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
            )
            .unwrap();
        }
    }
    for _ in 0..12 {
        w2.step(DT).unwrap();
    }
    let mut snap2 = World2dSnapshot::default();
    w2.capture_snapshot(&mut snap2);
    let spawn_bullet_2d = |w: &mut World2d| {
        let mut bd = BodyDesc2d::dynamic_at(Vec2::new(-5.5, 2.5));
        bd.is_bullet = true;
        bd.linear_velocity = Vec2::new(26.0, -0.4);
        let id = w.create_body(bd).unwrap();
        w.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.45).unwrap())),
        )
        .unwrap();
    };
    spawn_bullet_2d(&mut w2);
    let mut run1_2d = Vec::new();
    for _ in 0..30 {
        w2.step(DT).unwrap();
        run1_2d.push((
            w2.state_digest(DigestMode::ExactInternal).unwrap(),
            w2.last_determinism_log().entries().to_vec(),
        ));
    }
    w2.restore_snapshot(&snap2).unwrap();
    spawn_bullet_2d(&mut w2);
    for (step, (expected_digest, expected_log)) in run1_2d.iter().enumerate() {
        w2.step(DT).unwrap();
        assert_eq!(
            w2.last_determinism_log().entries(),
            expected_log.as_slice(),
            "2D BVH-rebuild CCD rollback stage log diverged at step {step}"
        );
        assert_eq!(
            w2.state_digest(DigestMode::ExactInternal).unwrap(),
            *expected_digest,
            "2D BVH-rebuild CCD rollback digest diverged at step {step}"
        );
    }
}
