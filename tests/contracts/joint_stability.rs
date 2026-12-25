//! Long-chain joint convergence, catenary bridges, energy passivity, high mass ratios, and
//! wide-SIMD joint parity across 2D and 3D.

use baryx::d2::{
    BodyDesc2d, Box2d, DigestMode, JointDesc2d, Shape2d, ShapeDesc2d, SolverConfig, World2d,
};
use baryx::d3::{
    BodyDesc3d, Box3d, JointDesc3d, JointDrive3d, JointFrame3d, Shape3d, ShapeDesc3d, Sphere3d,
    World3d,
};
use baryx::foundation::math::{Quat, Rot2, Vec2, Vec3, abs_f32, max_f32, min_f32, sin_cos};
use baryx::foundation::simd::SimdMode;

use crate::DT;

fn run_3d_bridge(
    spherical: bool,
    substeps: u32,
    extra_iters: u32,
    hertz: f32,
    zeta: f32,
    simd_mode: SimdMode,
) -> (f32, f32, f32, [u8; 32]) {
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            substeps,
            extra_solver_iterations: extra_iters,
            simd_mode,
            ..Default::default()
        },
    )
    .unwrap();

    let angles = [-0.28_f32, -0.20, -0.12, -0.04, 0.04, 0.12, 0.20, 0.28];
    let half_span: f32 = angles.iter().map(|a| sin_cos(*a).1).sum::<f32>() * 0.5;
    let anchor_y = 2.48;
    let left = w
        .create_body(BodyDesc3d::static_at(Vec3::new(
            -half_span - 0.5,
            anchor_y,
            0.0,
        )))
        .unwrap();
    let right = w
        .create_body(BodyDesc3d::static_at(Vec3::new(
            half_span + 0.5,
            anchor_y,
            0.0,
        )))
        .unwrap();
    let hinge_rot = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
    let mut prev = left;
    let mut cursor = Vec3::new(-half_span, anchor_y, 0.0);
    let mut planks = Vec::with_capacity(angles.len());
    for &angle in &angles {
        let (s, c) = sin_cos(angle);
        let dir = Vec3::new(c, s, 0.0);
        let mut desc = BodyDesc3d::dynamic_at(cursor + dir * 0.5);
        desc.rotation = Quat::from_axis_angle(Vec3::Z, angle);
        desc.linear_damping = 0.4;
        desc.angular_damping = 1.5;
        let plank = w.create_body(desc).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.46, 0.08, 0.9)).unwrap(),
        ));
        shape.density = 1.6;
        w.attach_shape(plank, shape).unwrap();
        let frame = JointFrame3d {
            local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
            local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
            local_rot_a: hinge_rot,
            local_rot_b: hinge_rot,
        };
        let mut jd = if spherical {
            JointDesc3d::spherical(prev, plank, frame)
        } else {
            JointDesc3d::revolute(prev, plank, frame, None, None)
        };
        jd.hertz = hertz;
        jd.zeta = zeta;
        w.create_joint(jd).unwrap();
        planks.push(plank);
        prev = plank;
        cursor += dir;
    }
    let end_frame = JointFrame3d {
        local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
        local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
        local_rot_a: hinge_rot,
        local_rot_b: hinge_rot,
    };
    let mut jd = if spherical {
        JointDesc3d::spherical(prev, right, end_frame)
    } else {
        JointDesc3d::revolute(prev, right, end_frame, None, None)
    };
    jd.hertz = hertz;
    jd.zeta = zeta;
    w.create_joint(jd).unwrap();

    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_tail_speed = 0.0_f32;
    let mut max_gap = 0.0_f32;
    // Compliant user springs (`hertz > 0`) retain real spring momentum in Pass::Relax (M2-01),
    // so an 8-plank 30 Hz elastic catenary decays under its true physical damping rate (~3.25x / 2s).
    for t in 0..600 {
        w.step(DT).unwrap();
        if t >= 480 {
            let mid_y = w.body_transform(planks[4]).unwrap().p.y;
            min_y = min_f32(min_y, mid_y);
            max_y = max_f32(max_y, mid_y);
            let mut prev_b = left;
            for &b in &planks {
                let (v, omega) = w.body_velocity(b).unwrap();
                max_tail_speed = max_f32(max_tail_speed, max_f32(v.length(), omega.length()));
                let pa = w.body_transform(prev_b).unwrap();
                let pb = w.body_transform(b).unwrap();
                let wa = pa.p + pa.q.rotate(Vec3::new(0.5, 0.0, 0.0));
                let wb = pb.p + pb.q.rotate(Vec3::new(-0.5, 0.0, 0.0));
                max_gap = max_f32(max_gap, (wb - wa).length());
                prev_b = b;
            }
        }
    }
    (
        max_y - min_y,
        max_tail_speed,
        max_gap,
        w.state_digest(DigestMode::ExactInternal).unwrap(),
    )
}

#[test]
fn catenary_bridge_3d_converges_across_joint_kinds_iterations_and_simd_widths() {
    for spherical in [false, true] {
        for (substeps, extra_iters, hertz, zeta) in [
            (8, 0, 0.0, 1.0),
            (8, 0, 30.0, 1.0),
            (8, 2, 30.0, 1.0),
            (8, 0, 60.0, 2.0),
            (4, 0, 30.0, 1.0),
        ] {
            let (span, tail_speed, max_gap, _) = run_3d_bridge(
                spherical,
                substeps,
                extra_iters,
                hertz,
                zeta,
                SimdMode::Auto,
            );
            assert!(
                span < 0.003 && tail_speed < 0.05 && max_gap < 0.015,
                "3D bridge self-excited (spherical={spherical} sub={substeps} it={extra_iters} hz={hertz} z={zeta}): span={:.2}mm tail_speed={tail_speed:.4} gap={:.2}mm",
                span * 1000.0,
                max_gap * 1000.0
            );
        }

        // Cross-SIMD bit-exact parity for both scalar Revolute and wide-SIMD Spherical paths.
        let (_, _, _, d_scalar) = run_3d_bridge(spherical, 8, 0, 30.0, 1.0, SimdMode::Scalar4);
        let (_, _, _, d_wide4) = run_3d_bridge(spherical, 8, 0, 30.0, 1.0, SimdMode::Wide4);
        let (_, _, _, d_auto) = run_3d_bridge(spherical, 8, 0, 30.0, 1.0, SimdMode::Auto);
        assert_eq!(d_scalar, d_wide4);
        assert_eq!(d_scalar, d_auto);
    }
}

#[test]
fn loaded_3d_revolute_bridge_keeps_boxes_on_deck_and_settles_cleanly() {
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            substeps: 8,
            ..Default::default()
        },
    )
    .unwrap();
    let fl = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.2))
        .unwrap();
    w.attach_shape(
        fl,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(9.0, 0.2, 7.0)).unwrap(),
        )),
    )
    .unwrap();

    let angles = [-0.28_f32, -0.20, -0.12, -0.04, 0.04, 0.12, 0.20, 0.28];
    let half_span: f32 = angles.iter().map(|a| sin_cos(*a).1).sum::<f32>() * 0.5;
    let pillar_y = 1.3;
    let anchor_y = 2.48;
    let left = w
        .create_body(BodyDesc3d::static_at(Vec3::new(
            -half_span - 0.5,
            pillar_y,
            0.0,
        )))
        .unwrap();
    w.attach_shape(
        left,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.5, pillar_y, 1.1)).unwrap(),
        )),
    )
    .unwrap();
    let right = w
        .create_body(BodyDesc3d::static_at(Vec3::new(
            half_span + 0.5,
            pillar_y,
            0.0,
        )))
        .unwrap();
    w.attach_shape(
        right,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.5, pillar_y, 1.1)).unwrap(),
        )),
    )
    .unwrap();

    let hinge_rot = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
    let mut prev = left;
    let mut cursor = Vec3::new(-half_span, anchor_y, 0.0);
    let mut planks = Vec::new();
    for (i, &angle) in angles.iter().enumerate() {
        let (s, c) = sin_cos(angle);
        let dir = Vec3::new(c, s, 0.0);
        let mut desc = BodyDesc3d::dynamic_at(cursor + dir * 0.5);
        desc.rotation = Quat::from_axis_angle(Vec3::Z, angle);
        desc.linear_damping = 0.4;
        desc.angular_damping = 1.5;
        let plank = w.create_body(desc).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.46, 0.08, 0.9)).unwrap(),
        ));
        shape.density = 1.6;
        w.attach_shape(plank, shape).unwrap();
        let anchor_a = if i == 0 {
            Vec3::new(0.5, anchor_y - pillar_y, 0.0)
        } else {
            Vec3::new(0.5, 0.0, 0.0)
        };
        w.create_joint(JointDesc3d::revolute(
            prev,
            plank,
            JointFrame3d {
                local_anchor_a: anchor_a,
                local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                local_rot_a: hinge_rot,
                local_rot_b: hinge_rot,
            },
            None,
            None,
        ))
        .unwrap();
        planks.push(plank);
        prev = plank;
        cursor += dir;
    }
    w.create_joint(JointDesc3d::revolute(
        prev,
        right,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.5, 0.0, 0.0),
            local_anchor_b: Vec3::new(-0.5, anchor_y - pillar_y, 0.0),
            local_rot_a: hinge_rot,
            local_rot_b: hinge_rot,
        },
        None,
        None,
    ))
    .unwrap();

    let mut boxes = Vec::new();
    for i in 0..3 {
        let id = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                (i as f32 - 1.0) * 1.1,
                2.55,
                0.0,
            )))
            .unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.36)).unwrap())),
        )
        .unwrap();
        boxes.push(id);
    }

    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for t in 0..540 {
        w.step(DT).unwrap();
        if t >= 420 {
            let y = w.body_transform(planks[4]).unwrap().p.y;
            min_y = min_f32(min_y, y);
            max_y = max_f32(max_y, y);
        }
    }
    assert!(
        max_y - min_y < 0.002,
        "loaded 3D bridge failed to settle: span={:.2}mm",
        (max_y - min_y) * 1000.0
    );
    for (i, &b) in boxes.iter().enumerate() {
        let p = w.body_transform(b).unwrap().p;
        let (v, omega) = w.body_velocity(b).unwrap();
        assert!(
            p.y > 1.8 && v.length() < 0.05 && omega.length() < 0.05,
            "box {i} slipped off or kept moving on loaded bridge: p={p:?} v={v:?} w={omega:?}"
        );
    }
}

#[test]
fn catenary_bridge_2d_wide_pin_kernel_and_scalar_both_settle_with_simd_parity() {
    let run = |hertz: f32, substeps: u32, simd_mode: SimdMode| {
        let mut w = World2d::try_with_config(
            Vec2::new(0.0, -9.81),
            SolverConfig {
                substeps,
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let angles = [-0.28_f32, -0.20, -0.12, -0.04, 0.04, 0.12, 0.20, 0.28];
        let half_span: f32 = angles.iter().map(|a| sin_cos(*a).1).sum::<f32>() * 0.5;
        let anchor_y = 2.48;
        let left = w
            .create_body(BodyDesc2d::static_at(Vec2::new(-half_span - 0.5, anchor_y)))
            .unwrap();
        let right = w
            .create_body(BodyDesc2d::static_at(Vec2::new(half_span + 0.5, anchor_y)))
            .unwrap();
        let mut prev = left;
        let mut cursor = Vec2::new(-half_span, anchor_y);
        let mut planks = Vec::new();
        for &angle in &angles {
            let (s, c) = sin_cos(angle);
            let dir = Vec2::new(c, s);
            let mut desc = BodyDesc2d::dynamic_at(cursor + dir * 0.5);
            desc.rotation = Rot2::from_radians(angle);
            desc.linear_damping = 0.4;
            desc.angular_damping = 1.5;
            let plank = w.create_body(desc).unwrap();
            let mut shape =
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.46, 0.08)).unwrap()));
            shape.density = 1.6;
            w.attach_shape(plank, shape).unwrap();
            let mut jd =
                JointDesc2d::revolute(prev, plank, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0));
            jd.hertz = hertz;
            jd.damping_ratio = 2.0;
            w.create_joint(jd).unwrap();
            planks.push(plank);
            prev = plank;
            cursor += dir;
        }
        let mut jd = JointDesc2d::revolute(prev, right, Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0));
        jd.hertz = hertz;
        jd.damping_ratio = 2.0;
        w.create_joint(jd).unwrap();

        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for t in 0..480 {
            w.step_default(DT).unwrap();
            if t >= 360 {
                let y = w.body_transform(planks[4]).unwrap().p.y;
                min_y = min_f32(min_y, y);
                max_y = max_f32(max_y, y);
            }
        }
        (
            max_y - min_y,
            w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        )
    };

    // hertz = 0.0 exercises the wide SIMD PinKernel fast path; hertz > 0 exercises scalar joints.
    for hertz in [0.0_f32, 30.0, 60.0] {
        for substeps in [4_u32, 8] {
            let (span, _) = run(hertz, substeps, SimdMode::Auto);
            let limit = if substeps == 8 { 0.001 } else { 0.005 };
            assert!(
                span < limit,
                "2D bridge self-excited (hz={hertz} sub={substeps}): span={:.2}mm",
                span * 1000.0
            );
        }
    }
    let (_, d_scalar) = run(0.0, 8, SimdMode::Scalar4);
    let (_, d_wide4) = run(0.0, 8, SimdMode::Wide4);
    let (_, d_auto) = run(0.0, 8, SimdMode::Auto);
    assert_eq!(d_scalar, d_wide4);
    assert_eq!(d_scalar, d_auto);
}

#[test]
fn undamped_multi_link_swinging_chain_stays_energy_passive_2d_and_3d() {
    // Undamped 5-link pendulum released at 45 degrees — large rotations (> 90 deg total) catch
    // any non-conservative energy pump from frozen lever arms.
    let g = 9.81_f32;
    let angle = core::f32::consts::FRAC_PI_4;
    let (s, c) = sin_cos(angle);

    // 3D (both Revolute and Spherical).
    for spherical in [false, true] {
        let mut w = World3d::try_with_config(
            Vec3::new(0.0, -g, 0.0),
            SolverConfig {
                substeps: 8,
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let anchor = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 8.0, 0.0)))
            .unwrap();
        let hinge_rot = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
        let dir = Vec3::new(s, -c, 0.0);
        let mut prev = anchor;
        let mut cursor = Vec3::new(0.0, 8.0, 0.0);
        let mut links = Vec::new();
        let mut masses = Vec::new();
        for i in 0..5 {
            let mut desc = BodyDesc3d::dynamic_at(cursor + dir * 0.5);
            desc.rotation = Quat::from_axis_angle(Vec3::Z, angle);
            let b = w.create_body(desc).unwrap();
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.08, 0.45, 0.08)).unwrap(),
                )),
            )
            .unwrap();
            let frame = JointFrame3d {
                local_anchor_a: if i == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new(0.0, -0.5, 0.0)
                },
                local_anchor_b: Vec3::new(0.0, 0.5, 0.0),
                local_rot_a: hinge_rot,
                local_rot_b: hinge_rot,
            };
            let mut jd = if spherical {
                JointDesc3d::spherical(prev, b, frame)
            } else {
                JointDesc3d::revolute(prev, b, frame, None, None)
            };
            jd.hertz = 60.0;
            jd.zeta = 2.0;
            w.create_joint(jd).unwrap();
            let m = 8.0 * 0.08 * 0.45 * 0.08;
            let iz = m * ((0.16 * 0.16 + 0.9 * 0.9) / 12.0);
            masses.push((m, iz));
            links.push(b);
            prev = b;
            cursor += dir;
        }

        let total_energy = |world: &World3d| -> f32 {
            links
                .iter()
                .zip(&masses)
                .map(|(&b, &(m, iz))| {
                    let y = world.body_transform(b).unwrap().p.y;
                    let (v, omega) = world.body_velocity(b).unwrap();
                    m * g * y + 0.5 * m * v.length_squared() + 0.5 * iz * omega.length_squared()
                })
                .sum()
        };
        let e0 = total_energy(&w);
        let mut max_e = e0;
        let mut max_gap = 0.0_f32;
        for _ in 0..240 {
            w.step(DT).unwrap();
            max_e = max_f32(max_e, total_energy(&w));
            let mut prev_b = anchor;
            for (i, &b) in links.iter().enumerate() {
                let pa = w.body_transform(prev_b).unwrap();
                let pb = w.body_transform(b).unwrap();
                let la = if i == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new(0.0, -0.5, 0.0)
                };
                let wa = pa.p + pa.q.rotate(la);
                let wb = pb.p + pb.q.rotate(Vec3::new(0.0, 0.5, 0.0));
                max_gap = max_f32(max_gap, (wb - wa).length());
                prev_b = b;
            }
        }
        assert!(
            max_e <= e0 * 1.02,
            "3D swinging chain gained energy (spherical={spherical}): max_e={max_e:.4} > e0={e0:.4}"
        );
        assert!(
            max_gap < 0.05,
            "3D swinging chain stretched excessively (spherical={spherical}): max_gap={max_gap:.4}"
        );
    }

    // 2D undamped 5-link pendulum using wide PinKernel (hertz = 0.0).
    let mut w2 = World2d::try_with_config(
        Vec2::new(0.0, -g),
        SolverConfig {
            substeps: 8,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let anchor2 = w2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 8.0)))
        .unwrap();
    let dir2 = Vec2::new(s, -c);
    let mut prev2 = anchor2;
    let mut cursor2 = Vec2::new(0.0, 8.0);
    let mut links2 = Vec::new();
    let m2 = 4.0 * 0.08 * 0.45;
    let i2 = m2 * ((0.16 * 0.16 + 0.9 * 0.9) / 12.0);
    for i in 0..5 {
        let mut desc = BodyDesc2d::dynamic_at(cursor2 + dir2 * 0.5);
        desc.rotation = Rot2::from_radians(angle);
        let b = w2.create_body(desc).unwrap();
        w2.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.08, 0.45)).unwrap())),
        )
        .unwrap();
        let la = if i == 0 {
            Vec2::ZERO
        } else {
            Vec2::new(0.0, -0.5)
        };
        w2.create_joint(JointDesc2d::revolute(prev2, b, la, Vec2::new(0.0, 0.5)))
            .unwrap();
        links2.push(b);
        prev2 = b;
        cursor2 += dir2;
    }
    let total_e2 = |world: &World2d| -> f32 {
        links2
            .iter()
            .map(|&b| {
                let y = world.body_transform(b).unwrap().p.y;
                let (v, omega) = world.body_velocity(b).unwrap();
                m2 * g * y + 0.5 * m2 * v.length_squared() + 0.5 * i2 * omega * omega
            })
            .sum()
    };
    let e2_0 = total_e2(&w2);
    let mut max_e2 = e2_0;
    for _ in 0..240 {
        w2.step_default(DT).unwrap();
        max_e2 = max_f32(max_e2, total_e2(&w2));
    }
    assert!(
        max_e2 <= e2_0 * 1.02,
        "2D PinKernel swinging chain gained energy: max_e={max_e2:.4} > e0={e2_0:.4}"
    );
}

#[test]
fn heavy_wrecking_ball_chain_and_driven_joints_converge_without_jitter_3d() {
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            substeps: 8,
            ..Default::default()
        },
    )
    .unwrap();

    // 1. 4-link light chain holding a 10x heavier wrecking ball (spherical joints).
    let ceiling = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 6.0, 0.0)))
        .unwrap();
    let mut prev = ceiling;
    for i in 0..4 {
        let mut desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 5.5 - i as f32, 0.0));
        desc.linear_damping = 0.5;
        desc.angular_damping = 1.0;
        let link = w.create_body(desc).unwrap();
        w.attach_shape(
            link,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.1, 0.45, 0.1)).unwrap(),
            )),
        )
        .unwrap();
        let frame = JointFrame3d {
            local_anchor_a: if i == 0 {
                Vec3::ZERO
            } else {
                Vec3::new(0.0, -0.5, 0.0)
            },
            local_anchor_b: Vec3::new(0.0, 0.5, 0.0),
            ..Default::default()
        };
        let mut jd = JointDesc3d::spherical(prev, link, frame);
        jd.hertz = 60.0;
        jd.zeta = 2.0;
        w.create_joint(jd).unwrap();
        prev = link;
    }
    let mut ball_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.5, 0.0));
    ball_desc.linear_damping = 0.5;
    let ball = w.create_body(ball_desc).unwrap();
    let mut sp = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    sp.density = 10.0;
    w.attach_shape(ball, sp).unwrap();
    let mut jd = JointDesc3d::spherical(
        prev,
        ball,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.0, -0.5, 0.0),
            local_anchor_b: Vec3::new(0.0, 0.5, 0.0),
            ..Default::default()
        },
    );
    jd.hertz = 60.0;
    jd.zeta = 2.0;
    w.create_joint(jd).unwrap();

    // 2. Motorized revolute hinge driving a horizontal arm to target speed 3.0 rad/s.
    let base = w
        .create_body(BodyDesc3d::static_at(Vec3::new(5.0, 3.0, 0.0)))
        .unwrap();
    let arm = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, 3.0, 0.0)))
        .unwrap();
    w.attach_shape(
        arm,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.15, 0.6, 0.15)).unwrap(),
        )),
    )
    .unwrap();
    w.create_joint(JointDesc3d::revolute(
        base,
        arm,
        JointFrame3d::default(),
        None,
        Some(JointDrive3d {
            speed: 3.0,
            max_effort: 60.0,
        }),
    ))
    .unwrap();

    for _ in 0..300 {
        w.step(DT).unwrap();
    }
    let ball_p = w.body_transform(ball).unwrap().p;
    let (ball_v, _) = w.body_velocity(ball).unwrap();
    assert!(
        ball_p.y > 1.3 && ball_p.y < 1.65 && ball_v.length() < 0.05,
        "heavy wrecking ball chain unstable: pos={ball_p:?} vel={ball_v:?}"
    );
    let (_, arm_w) = w.body_velocity(arm).unwrap();
    assert!(
        abs_f32(arm_w.x - 3.0) < 0.05 && abs_f32(arm_w.y) < 0.05 && abs_f32(arm_w.z) < 0.05,
        "revolute motor did not converge cleanly: w={arm_w:?}"
    );
}
