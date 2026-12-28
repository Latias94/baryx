//! Comprehensive 2D/3D Physics Behavior Zoo: Cartesian shape × terrain stability matrices,
//! all joint kinds under real gravity, conveyor/platform carry, and mesh-seam smooth motion.

use baryx::d2::geom::{ChainSegment2d, ConvexPolygon2d};
use baryx::d2::{
    BodyDesc2d, Box2d, Capsule2d, Circle2d, JointDesc2d, JointKind2d, Shape2d, ShapeDesc2d,
    SolverConfig, World2d,
};
use baryx::d3::{
    BodyDesc3d, Box3d, Capsule3d, ConvexHull3d, Cylinder3d, HeightField3d, JointAxis3d,
    JointDesc3d, JointDrive3d, JointFrame3d, ScaledShape3d, Shape3d, ShapeDesc3d, Sphere3d,
    TriMesh3d, VoxelGrid3d, World3d,
};
use baryx::foundation::math::{
    Quat, Rot2, Transform2, Transform3, Vec2, Vec3, abs_f32, max_f32, sin_cos,
};

use crate::DT;

fn flat_trimesh_grid(nx: usize, nz: usize, tile: f32) -> Shape3d {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let ox = -(nx as f32) * tile * 0.5;
    let oz = -(nz as f32) * tile * 0.5;
    for iz in 0..=nz {
        for ix in 0..=nx {
            verts.push(Vec3::new(ox + ix as f32 * tile, 0.0, oz + iz as f32 * tile));
        }
    }
    let stride = (nx + 1) as u32;
    for iz in 0..nz as u32 {
        for ix in 0..nx as u32 {
            let a = iz * stride + ix;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            tris.push([a, c, b]);
            tris.push([b, c, d]);
        }
    }
    Shape3d::TriMesh(TriMesh3d::try_new(verts, tris).unwrap().into())
}

fn flat_heightfield_floor() -> Shape3d {
    let hf =
        HeightField3d::try_new(5, 5, Vec3::new(2.0, 1.0, 2.0), vec![0.0; 25], None, None).unwrap();
    Shape3d::HeightField(hf.into())
}

fn flat_voxel_floor() -> Shape3d {
    let grid = VoxelGrid3d::try_new([8, 1, 8], Vec3::splat(1.0), vec![0xFF; 8], None).unwrap();
    Shape3d::Voxels(grid.into())
}

fn hex_prism_3d(r: f32, half_h: f32) -> Shape3d {
    let mut pts = Vec::with_capacity(12);
    for i in 0..6 {
        let (s, c) = sin_cos(i as f32 * (core::f32::consts::TAU / 6.0));
        pts.push(Vec3::new(r * c, -half_h, r * s));
        pts.push(Vec3::new(r * c, half_h, r * s));
    }
    Shape3d::ConvexHull(ConvexHull3d::try_from_points(&pts, 0.0).unwrap().into())
}

#[test]
fn all_3d_shapes_rest_stably_and_sleep_on_box_trimesh_and_heightfield() {
    #[derive(Clone, Copy)]
    enum FloorKind {
        Box,
        TriMesh,
        HeightField,
        VoxelGrid,
    }
    #[derive(Clone, Copy)]
    enum BodyKind {
        Box,
        Sphere,
        LyingCapsule,
        StandingCylinder,
        LyingCylinder,
        HexHull,
        ScaledBox,
        ScaledCylinder,
        CompoundBarbell,
    }

    let floors = [
        ("box", FloorKind::Box),
        ("trimesh", FloorKind::TriMesh),
        ("heightfield", FloorKind::HeightField),
        ("voxel_grid", FloorKind::VoxelGrid),
    ];
    let bodies = [
        ("box", BodyKind::Box),
        ("sphere", BodyKind::Sphere),
        ("lying_capsule", BodyKind::LyingCapsule),
        ("standing_cylinder", BodyKind::StandingCylinder),
        ("lying_cylinder", BodyKind::LyingCylinder),
        ("hex_hull", BodyKind::HexHull),
        ("scaled_box", BodyKind::ScaledBox),
        ("scaled_cylinder", BodyKind::ScaledCylinder),
        ("compound_barbell", BodyKind::CompoundBarbell),
    ];

    for (floor_name, floor_kind) in floors {
        for (body_name, body_kind) in bodies {
            let mut w = World3d::new();
            match floor_kind {
                FloorKind::Box => {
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
                }
                FloorKind::TriMesh => {
                    let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
                    w.attach_shape(fl, ShapeDesc3d::new(flat_trimesh_grid(4, 4, 2.0)))
                        .unwrap();
                }
                FloorKind::HeightField => {
                    let fl = w
                        .create_body(BodyDesc3d::static_at(Vec3::new(-4.0, 0.0, -4.0)))
                        .unwrap();
                    w.attach_shape(fl, ShapeDesc3d::new(flat_heightfield_floor()))
                        .unwrap();
                }
                FloorKind::VoxelGrid => {
                    let fl = w
                        .create_body(BodyDesc3d::static_at(Vec3::new(-4.0, -1.0, -4.0)))
                        .unwrap();
                    w.attach_shape(fl, ShapeDesc3d::new(flat_voxel_floor()))
                        .unwrap();
                }
            }

            let mut desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.65, 0.0));
            if matches!(body_kind, BodyKind::LyingCylinder) {
                desc.rotation = Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2);
            }
            let id = w.create_body(desc).unwrap();
            match body_kind {
                BodyKind::Box => {
                    w.attach_shape(
                        id,
                        ShapeDesc3d::new(Shape3d::Box(
                            Box3d::try_new(Vec3::new(0.4, 0.25, 0.5)).unwrap(),
                        )),
                    )
                    .unwrap();
                }
                BodyKind::Sphere => {
                    w.attach_shape(
                        id,
                        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.35).unwrap())),
                    )
                    .unwrap();
                }
                BodyKind::LyingCapsule => {
                    w.attach_shape(
                        id,
                        ShapeDesc3d::new(Shape3d::Capsule(
                            Capsule3d::try_from_segment(
                                Vec3::new(-0.3, 0.0, 0.0),
                                Vec3::new(0.3, 0.0, 0.0),
                                0.22,
                            )
                            .unwrap(),
                        )),
                    )
                    .unwrap();
                }
                BodyKind::StandingCylinder => {
                    w.attach_shape(
                        id,
                        ShapeDesc3d::new(Shape3d::Cylinder(
                            Cylinder3d::try_new(0.3, 0.35).unwrap(),
                        )),
                    )
                    .unwrap();
                }
                BodyKind::LyingCylinder => {
                    w.attach_shape(
                        id,
                        ShapeDesc3d::new(Shape3d::Cylinder(
                            Cylinder3d::try_new(0.4, 0.25).unwrap(),
                        )),
                    )
                    .unwrap();
                }
                BodyKind::HexHull => {
                    w.attach_shape(id, ShapeDesc3d::new(hex_prism_3d(0.4, 0.25)))
                        .unwrap();
                }
                BodyKind::ScaledBox => {
                    let s = ScaledShape3d::try_new(
                        Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()),
                        Vec3::new(1.6, 1.0, 2.0),
                    )
                    .unwrap();
                    w.attach_shape(id, ShapeDesc3d::new(Shape3d::Scaled(s.into())))
                        .unwrap();
                }
                BodyKind::ScaledCylinder => {
                    let s = ScaledShape3d::try_new(
                        Shape3d::Cylinder(Cylinder3d::try_new(0.2, 0.25).unwrap()),
                        Vec3::new(1.5, 1.5, 1.5),
                    )
                    .unwrap();
                    w.attach_shape(id, ShapeDesc3d::new(Shape3d::Scaled(s.into())))
                        .unwrap();
                }
                BodyKind::CompoundBarbell => {
                    for x in [-0.45_f32, 0.45] {
                        let mut sh = ShapeDesc3d::new(Shape3d::Box(
                            Box3d::try_new(Vec3::splat(0.22)).unwrap(),
                        ));
                        sh.local_transform = Transform3 {
                            p: Vec3::new(x, 0.0, 0.0),
                            q: Quat::IDENTITY,
                        };
                        w.attach_shape(id, sh).unwrap();
                    }
                }
            }

            for _ in 0..240 {
                w.step(DT).unwrap();
            }
            let p = w.body_transform(id).unwrap().p;
            let (v, omega) = w.body_velocity(id).unwrap();
            assert!(
                p.is_finite()
                    && p.y > 0.15
                    && p.y < 0.7
                    && v.length() < 0.05
                    && omega.length() < 0.05,
                "3D ({body_name} on {floor_name}) unstable: p={p:?} v={v:?} w={omega:?}"
            );
            assert_eq!(
                w.is_body_awake(id),
                Some(false),
                "3D ({body_name} on {floor_name}) failed to sleep: p={p:?} v={v:?} w={omega:?}"
            );
        }
    }
}

#[test]
fn stacked_cylinders_and_mixed_shape_tower_settle_upright_3d() {
    let mut w = World3d::new();
    let fl = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        fl,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(15.0, 0.5, 15.0)).unwrap(),
        )),
    )
    .unwrap();

    // 4-cylinder vertical barrel stack at x = -2.
    let mut cyls = Vec::new();
    for i in 0..4 {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                -2.0,
                0.3 + i as f32 * 0.6,
                0.0,
            )))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.3, 0.4).unwrap())),
        )
        .unwrap();
        cyls.push(b);
    }

    // Mixed tower (Box -> Cylinder -> HexHull -> Box) at x = +2.
    let shapes = [
        Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 0.3, 0.5)).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.3, 0.42).unwrap()),
        hex_prism_3d(0.42, 0.3),
        Shape3d::Box(Box3d::try_new(Vec3::new(0.35, 0.3, 0.35)).unwrap()),
    ];
    let mut mixed = Vec::new();
    for (i, sh) in shapes.into_iter().enumerate() {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                2.0,
                0.3 + i as f32 * 0.6,
                0.0,
            )))
            .unwrap();
        w.attach_shape(b, ShapeDesc3d::new(sh)).unwrap();
        mixed.push(b);
    }

    for _ in 0..240 {
        w.step(DT).unwrap();
    }
    for (i, &b) in cyls.iter().enumerate() {
        let p = w.body_transform(b).unwrap().p;
        let (v, omega) = w.body_velocity(b).unwrap();
        assert!(
            abs_f32(p.x + 2.0) < 0.08
                && abs_f32(p.z) < 0.08
                && abs_f32(p.y - (0.3 + i as f32 * 0.6)) < 0.06
                && v.length() < 0.05
                && omega.length() < 0.05,
            "cylinder stack {i} unstable: p={p:?} v={v:?} w={omega:?}"
        );
    }
    for (i, &b) in mixed.iter().enumerate() {
        let p = w.body_transform(b).unwrap().p;
        let (v, omega) = w.body_velocity(b).unwrap();
        assert!(
            abs_f32(p.x - 2.0) < 0.08
                && abs_f32(p.z) < 0.08
                && abs_f32(p.y - (0.3 + i as f32 * 0.6)) < 0.06
                && v.length() < 0.05
                && omega.length() < 0.05,
            "mixed tower {i} unstable: p={p:?} v={v:?} w={omega:?}"
        );
    }
}

#[test]
fn all_3d_joint_kinds_respect_limits_drives_and_gravity_stability() {
    let mut w = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            substeps: 8,
            ..Default::default()
        },
    )
    .unwrap();

    // 1. Distance slack rope [0.2, 1.5] catches a falling ball cleanly without explosion.
    let rope_top = w
        .create_body(BodyDesc3d::static_at(Vec3::new(-10.0, 5.0, 0.0)))
        .unwrap();
    let rope_ball = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-10.0, 4.5, 0.0)))
        .unwrap();
    w.attach_shape(
        rope_ball,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc3d::distance(
        rope_top,
        rope_ball,
        JointFrame3d::default(),
        0.2,
        1.5,
    ))
    .unwrap();

    // 2. Revolute with symmetric angle limits [-0.4, 0.4] holds a horizontal arm at the stop.
    let hinge_anchor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(-5.0, 5.0, 0.0)))
        .unwrap();
    let mut arm_desc = BodyDesc3d::dynamic_at(Vec3::new(-4.5, 5.0, 0.0));
    arm_desc.angular_damping = 1.5;
    let hinge_arm = w.create_body(arm_desc).unwrap();
    w.attach_shape(
        hinge_arm,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.5, 0.1, 0.1)).unwrap(),
        )),
    )
    .unwrap();
    let z_hinge = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
    w.create_joint(JointDesc3d::revolute(
        hinge_anchor,
        hinge_arm,
        JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
            local_rot_a: z_hinge,
            local_rot_b: z_hinge,
        },
        Some((-0.4, 0.4)),
        None,
    ))
    .unwrap();

    // 3. Prismatic slider with limits [-0.8, 0.8] driven to upper stop +0.8.
    let rail = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 5.0, 0.0)))
        .unwrap();
    let slider = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 5.0, 0.0)))
        .unwrap();
    w.attach_shape(
        slider,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc3d::prismatic(
        rail,
        slider,
        JointFrame3d::default(),
        Some((-0.8, 0.8)),
        Some(JointDrive3d {
            speed: 3.0,
            max_effort: 80.0,
        }),
    ))
    .unwrap();

    // 4. Fixed 4-link horizontal cantilever beam under gravity.
    let wall = w
        .create_body(BodyDesc3d::static_at(Vec3::new(4.0, 5.0, 0.0)))
        .unwrap();
    let mut prev = wall;
    let mut beam_tip = wall;
    for i in 0..4 {
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(4.5 + i as f32, 5.0, 0.0));
        bd.linear_damping = 0.5;
        bd.angular_damping = 1.5;
        let seg = w.create_body(bd).unwrap();
        w.attach_shape(
            seg,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.45, 0.12, 0.25)).unwrap(),
            )),
        )
        .unwrap();
        let mut jd = JointDesc3d::fixed(
            prev,
            seg,
            JointFrame3d {
                local_anchor_a: if i == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new(0.5, 0.0, 0.0)
                },
                local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                ..Default::default()
            },
        );
        jd.hertz = 60.0;
        jd.zeta = 2.0;
        w.create_joint(jd).unwrap();
        prev = seg;
        beam_tip = seg;
    }

    // 5. Motor joint holding velocity zero against gravity.
    let motor_base = w
        .create_body(BodyDesc3d::static_at(Vec3::new(11.0, 5.0, 0.0)))
        .unwrap();
    let motor_body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(11.0, 5.0, 0.0)))
        .unwrap();
    w.attach_shape(
        motor_body,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.3)).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc3d::motor(
        motor_base,
        motor_body,
        JointFrame3d::default(),
        Vec3::ZERO,
        Vec3::new(0.0, 2.0, 0.0),
        100.0,
        50.0,
    ))
    .unwrap();

    // 6. Generic6Dof planar lock: X/Y limited [-0.6, 0.6], Z locked, rot X/Y locked, rot Z limited.
    let g_base = w
        .create_body(BodyDesc3d::static_at(Vec3::new(15.0, 5.0, 0.0)))
        .unwrap();
    let mut gd = BodyDesc3d::dynamic_at(Vec3::new(15.0, 5.0, 0.0));
    gd.linear_velocity = Vec3::new(1.5, 0.0, 2.0);
    gd.angular_velocity = Vec3::new(3.0, 3.0, 4.0);
    let g_body = w.create_body(gd).unwrap();
    w.attach_shape(
        g_body,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc3d::generic_6dof(
        g_base,
        g_body,
        JointFrame3d::default(),
        [
            JointAxis3d::Limited(-0.6, 0.6),
            JointAxis3d::Limited(-0.6, 0.6),
            JointAxis3d::Locked,
            JointAxis3d::Locked,
            JointAxis3d::Locked,
            JointAxis3d::Limited(-0.5, 0.5),
        ],
    ))
    .unwrap();

    for _ in 0..240 {
        w.step(DT).unwrap();
    }

    // Verify all 6 joints.
    let rope_dist = (w.body_transform(rope_ball).unwrap().p - Vec3::new(-10.0, 5.0, 0.0)).length();
    assert!(
        rope_dist > 1.35 && rope_dist < 1.65,
        "Distance rope failed: dist={rope_dist}"
    );
    let arm_p = w.body_transform(hinge_arm).unwrap().p;
    // Lower limit -0.4 rad -> arm center at y ~= 5.0 - 0.5 * sin(0.4) ~= 4.805.
    assert!(
        arm_p.y > 4.72 && arm_p.y < 4.88,
        "Revolute angle limit violated: arm_p={arm_p:?}"
    );
    let slider_p = w.body_transform(slider).unwrap().p;
    assert!(
        abs_f32(slider_p.x - 0.8) < 0.05 && abs_f32(slider_p.y - 5.0) < 0.05,
        "Prismatic limit/drive failed: slider_p={slider_p:?}"
    );
    let tip_p = w.body_transform(beam_tip).unwrap().p;
    let (tip_v, tip_w) = w.body_velocity(beam_tip).unwrap();
    assert!(
        tip_p.y > 4.4 && tip_v.length() < 0.05 && tip_w.length() < 0.05,
        "Fixed cantilever beam sagged or jittered: p={tip_p:?} v={tip_v:?} w={tip_w:?}"
    );
    let (mv, mw) = w.body_velocity(motor_body).unwrap();
    assert!(
        mv.length() < 0.1 && abs_f32(mw.y - 2.0) < 0.1,
        "Motor joint failed to hold/spin: v={mv:?} w={mw:?}"
    );
    let gp = w.body_transform(g_body).unwrap();
    let g_rel = gp.p - Vec3::new(15.0, 5.0, 0.0);
    let g_up = gp.q.rotate(Vec3::Z);
    assert!(
        abs_f32(g_rel.z) < 0.03
            && g_rel.x >= -0.68
            && g_rel.x <= 0.68
            && g_rel.y >= -0.68
            && g_rel.y <= 0.68
            && g_up.z > 0.99,
        "Generic6Dof constraints violated: rel={g_rel:?} up_z={}",
        g_up.z
    );
}

#[test]
fn all_2d_shapes_and_all_2d_joint_kinds_behave_stably_under_gravity() {
    // 1. All 2D shapes resting on Box and ChainSegment floors must settle and sleep.
    let hex2d = Shape2d::Polygon(
        ConvexPolygon2d::try_from_points(
            &(0..6)
                .map(|i| {
                    let (s, c) = sin_cos(i as f32 * (core::f32::consts::TAU / 6.0));
                    Vec2::new(0.35 * c, 0.35 * s)
                })
                .collect::<Vec<_>>(),
            0.0,
        )
        .unwrap(),
    );
    for use_chain in [false, true] {
        for kind in 0..5 {
            let mut w = World2d::new();
            if use_chain {
                let fl = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
                let seg = ChainSegment2d::try_new(
                    Vec2::new(-10.0, 0.0),
                    Vec2::new(-6.0, 0.0),
                    Vec2::new(6.0, 0.0),
                    Vec2::new(10.0, 0.0),
                )
                .unwrap();
                w.attach_shape(fl, ShapeDesc2d::new(Shape2d::ChainSegment(seg)))
                    .unwrap();
            } else {
                let fl = w
                    .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
                    .unwrap();
                w.attach_shape(
                    fl,
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
                )
                .unwrap();
            }
            let id = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.7)))
                .unwrap();
            match kind {
                0 => {
                    w.attach_shape(
                        id,
                        ShapeDesc2d::new(Shape2d::Box(
                            Box2d::try_new(Vec2::new(0.4, 0.25)).unwrap(),
                        )),
                    )
                    .unwrap();
                }
                1 => {
                    w.attach_shape(
                        id,
                        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35).unwrap())),
                    )
                    .unwrap();
                }
                2 => {
                    w.attach_shape(
                        id,
                        ShapeDesc2d::new(Shape2d::Capsule(
                            Capsule2d::try_from_segment(
                                Vec2::new(-0.3, 0.0),
                                Vec2::new(0.3, 0.0),
                                0.22,
                            )
                            .unwrap(),
                        )),
                    )
                    .unwrap();
                }
                3 => {
                    w.attach_shape(id, ShapeDesc2d::new(hex2d.clone())).unwrap();
                }
                _ => {
                    for x in [-0.4_f32, 0.4] {
                        let mut sh = ShapeDesc2d::new(Shape2d::Box(
                            Box2d::try_new(Vec2::splat(0.2)).unwrap(),
                        ));
                        sh.local_transform = Transform2 {
                            p: Vec2::new(x, 0.0),
                            q: Rot2::IDENTITY,
                        };
                        w.attach_shape(id, sh).unwrap();
                    }
                }
            }
            for _ in 0..240 {
                w.step_default(DT).unwrap();
            }
            let p = w.body_transform(id).unwrap().p;
            let (v, omega) = w.body_velocity(id).unwrap();
            assert!(
                p.y > 0.15 && p.y < 0.7 && v.length() < 0.05 && abs_f32(omega) < 0.05,
                "2D shape kind={kind} chain={use_chain} unstable: p={p:?} v={v:?} w={omega}"
            );
            assert!(
                !w.is_body_awake(id).unwrap(),
                "2D shape kind={kind} chain={use_chain} failed to sleep"
            );
        }
    }

    // 2. All 5 JointKind2d variants under gravity.
    let mut w = World2d::try_with_config(
        Vec2::new(0.0, -9.81),
        SolverConfig {
            substeps: 8,
            ..Default::default()
        },
    )
    .unwrap();
    // Revolute with limits.
    let rev_a = w
        .create_body(BodyDesc2d::static_at(Vec2::new(-6.0, 5.0)))
        .unwrap();
    let mut rev_bd = BodyDesc2d::dynamic_at(Vec2::new(-5.5, 5.0));
    rev_bd.angular_damping = 1.5;
    let rev_b = w.create_body(rev_bd).unwrap();
    w.attach_shape(
        rev_b,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.1)).unwrap())),
    )
    .unwrap();
    let mut rev_j = JointDesc2d::revolute(rev_a, rev_b, Vec2::ZERO, Vec2::new(-0.5, 0.0));
    if let JointKind2d::Revolute {
        enable_limit,
        lower_angle,
        upper_angle,
        ..
    } = &mut rev_j.kind
    {
        *enable_limit = true;
        *lower_angle = -0.4;
        *upper_angle = 0.4;
    }
    w.create_joint(rev_j).unwrap();

    // Distance interval rope.
    let dist_a = w
        .create_body(BodyDesc2d::static_at(Vec2::new(-2.0, 5.0)))
        .unwrap();
    let dist_b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-2.0, 4.5)))
        .unwrap();
    w.attach_shape(
        dist_b,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    let mut dist_j = JointDesc2d::distance(dist_a, dist_b, Vec2::ZERO, Vec2::ZERO, 1.5);
    if let JointKind2d::Distance {
        min_length,
        max_length,
        ..
    } = &mut dist_j.kind
    {
        *min_length = 0.2;
        *max_length = 1.5;
    }
    w.create_joint(dist_j).unwrap();

    // Weld 3-link cantilever beam.
    let weld_base = w
        .create_body(BodyDesc2d::static_at(Vec2::new(2.0, 5.0)))
        .unwrap();
    let mut prev = weld_base;
    let mut weld_tip = weld_base;
    for i in 0..3 {
        let mut bd = BodyDesc2d::dynamic_at(Vec2::new(2.5 + i as f32, 5.0));
        bd.linear_damping = 0.5;
        bd.angular_damping = 1.5;
        let seg = w.create_body(bd).unwrap();
        w.attach_shape(
            seg,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.45, 0.12)).unwrap())),
        )
        .unwrap();
        w.create_joint(JointDesc2d::weld(
            prev,
            seg,
            if i == 0 {
                Vec2::ZERO
            } else {
                Vec2::new(0.5, 0.0)
            },
            Vec2::new(-0.5, 0.0),
        ))
        .unwrap();
        prev = seg;
        weld_tip = seg;
    }

    // Prismatic limited slider with motor.
    let pris_a = w
        .create_body(BodyDesc2d::static_at(Vec2::new(8.0, 5.0)))
        .unwrap();
    let pris_b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(8.0, 5.0)))
        .unwrap();
    w.attach_shape(
        pris_b,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.25)).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d {
        break_force: None,
        break_torque: None,
        break_impulse: None,
        limit_spring: None,
        body_a: pris_a,
        body_b: pris_b,
        kind: JointKind2d::Prismatic {
            local_anchor_a: Vec2::ZERO,
            local_anchor_b: Vec2::ZERO,
            local_axis_a: Vec2::X,
            reference_angle: 0.0,
            enable_limit: true,
            lower_translation: -0.8,
            upper_translation: 0.8,
            enable_motor: true,
            motor_speed: 3.0,
            max_motor_force: 80.0,
        },
        hertz: 0.0,
        damping_ratio: 1.0,
        collide_connected: false,
        user_data: 0,
    })
    .unwrap();

    // Motor tracking offset (0, 0.5).
    let mot_a = w
        .create_body(BodyDesc2d::static_at(Vec2::new(12.0, 5.0)))
        .unwrap();
    let mot_b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(12.0, 4.0)))
        .unwrap();
    w.attach_shape(
        mot_b,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.25)).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d {
        break_force: None,
        break_torque: None,
        break_impulse: None,
        limit_spring: None,
        body_a: mot_a,
        body_b: mot_b,
        kind: JointKind2d::Motor {
            linear_offset: Vec2::new(0.0, 0.5),
            angular_offset: 0.0,
            max_force: 100.0,
            max_torque: 50.0,
            correction_factor: 0.3,
        },
        hertz: 0.0,
        damping_ratio: 1.0,
        collide_connected: false,
        user_data: 0,
    })
    .unwrap();

    for _ in 0..240 {
        w.step_default(DT).unwrap();
    }

    assert!(
        w.body_transform(rev_b).unwrap().p.y > 4.72 && w.body_transform(rev_b).unwrap().p.y < 4.88,
        "2D revolute limit failed: {:?}",
        w.body_transform(rev_b).unwrap().p
    );
    let d_len = (w.body_transform(dist_b).unwrap().p - Vec2::new(-2.0, 5.0)).length();
    assert!(
        d_len > 1.35 && d_len < 1.65,
        "2D distance rope failed: len={d_len}"
    );
    let wt_p = w.body_transform(weld_tip).unwrap().p;
    let (wt_v, wt_w) = w.body_velocity(weld_tip).unwrap();
    assert!(
        wt_p.y > 4.5 && wt_v.length() < 0.05 && abs_f32(wt_w) < 0.05,
        "2D weld cantilever unstable: p={wt_p:?} v={wt_v:?} w={wt_w}"
    );
    let pp = w.body_transform(pris_b).unwrap().p;
    assert!(
        abs_f32(pp.x - 8.8) < 0.05 && abs_f32(pp.y - 5.0) < 0.05,
        "2D prismatic limit/drive failed: {pp:?}"
    );
    let mp = w.body_transform(mot_b).unwrap().p;
    assert!(
        (mp - Vec2::new(12.0, 5.5)).length() < 0.15,
        "2D motor joint failed to track target: {mp:?}"
    );
}

#[test]
fn conveyor_belt_and_kinematic_platform_carry_boxes_2d_and_3d() {
    // 3D conveyor belt (tangent_speed = 3.0 m/s) + kinematic sliding platform.
    let mut w3 = World3d::new();
    let belt3 = w3
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    let mut belt3_sh = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(15.0, 0.5, 3.0)).unwrap(),
    ));
    belt3_sh.tangent_speed = 3.0;
    belt3_sh.friction = 0.8;
    w3.attach_shape(belt3, belt3_sh).unwrap();
    let cargo3 = w3
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
        .unwrap();
    w3.attach_shape(
        cargo3,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
    )
    .unwrap();

    let plat3 = w3
        .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, -0.5, 8.0)))
        .unwrap();
    w3.attach_shape(
        plat3,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(2.0, 0.5, 2.0)).unwrap(),
        )),
    )
    .unwrap();
    let rider3 = w3
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 8.0)))
        .unwrap();
    w3.attach_shape(
        rider3,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
    )
    .unwrap();

    for t in 0..90 {
        // Smooth zero-initial-velocity oscillation: max accel 2.0 * 1.5^2 = 4.5 m/s^2 < mu*g (5.89).
        let px = 2.0 * (1.0 - sin_cos((t + 1) as f32 * DT * 1.5).1);
        w3.set_kinematic_target(plat3, Vec3::new(px, -0.5, 8.0), Quat::IDENTITY)
            .unwrap();
        w3.step(DT).unwrap();
    }
    let cargo3_v = w3.body_velocity(cargo3).unwrap().0;
    assert!(
        cargo3_v.length() > 2.5 && cargo3_v.length() < 3.4,
        "3D conveyor belt failed to accelerate box: v={cargo3_v:?}"
    );
    let plat3_p = w3.body_transform(plat3).unwrap().p;
    let rider3_p = w3.body_transform(rider3).unwrap().p;
    assert!(
        abs_f32(rider3_p.x - plat3_p.x) < 0.15 && abs_f32(rider3_p.y - 0.5) < 0.05,
        "3D kinematic platform dropped rider: plat={plat3_p:?} rider={rider3_p:?}"
    );

    // 2D conveyor belt + kinematic sliding platform.
    let mut w2 = World2d::new();
    let belt2 = w2
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let mut belt2_sh =
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(15.0, 0.5)).unwrap()));
    belt2_sh.tangent_speed = 3.0;
    belt2_sh.friction = 0.8;
    w2.attach_shape(belt2, belt2_sh).unwrap();
    let cargo2 = w2
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    w2.attach_shape(
        cargo2,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
    )
    .unwrap();
    for _ in 0..90 {
        w2.step_default(DT).unwrap();
    }
    let cargo2_v = w2.body_velocity(cargo2).unwrap().0;
    assert!(
        abs_f32(abs_f32(cargo2_v.x) - 3.0) < 0.3,
        "2D conveyor belt failed to accelerate box: v={cargo2_v:?}"
    );
}

#[test]
fn bullet_shapes_glide_smoothly_across_trimesh_internal_seams_under_gravity_3d() {
    // 10x2 tessellated TriMesh floor (40 triangles, 9 internal seams along X).
    let mut w = World3d::new();
    let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut fl_sh = ShapeDesc3d::new(flat_trimesh_grid(10, 2, 2.0));
    fl_sh.friction = 0.0; // frictionless slide isolates ghost-edge bumps
    w.attach_shape(fl, fl_sh).unwrap();

    let mut box_desc = BodyDesc3d::dynamic_at(Vec3::new(-8.0, 0.4, -0.8));
    box_desc.is_bullet = true;
    box_desc.linear_velocity = Vec3::new(6.0, 0.0, 0.0);
    let b = w.create_body(box_desc).unwrap();
    let mut b_sh = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.4)).unwrap()));
    b_sh.friction = 0.0;
    w.attach_shape(b, b_sh).unwrap();

    let mut sp_desc = BodyDesc3d::dynamic_at(Vec3::new(-8.0, 0.4, 0.8));
    sp_desc.is_bullet = true;
    sp_desc.linear_velocity = Vec3::new(6.0, 0.0, 0.0);
    let s = w.create_body(sp_desc).unwrap();
    let mut s_sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap()));
    s_sh.friction = 0.0;
    w.attach_shape(s, s_sh).unwrap();

    let mut max_hop_b = 0.0_f32;
    let mut max_hop_s = 0.0_f32;
    for _ in 0..150 {
        w.step(DT).unwrap();
        max_hop_b = max_f32(max_hop_b, w.body_transform(b).unwrap().p.y - 0.4);
        max_hop_s = max_f32(max_hop_s, w.body_transform(s).unwrap().p.y - 0.4);
    }
    let pb = w.body_transform(b).unwrap().p;
    let ps = w.body_transform(s).unwrap().p;
    assert!(
        pb.x > 6.0 && max_hop_b < 0.02,
        "bullet box hit TriMesh ghost edge or glued: pos={pb:?} max_hop={max_hop_b}"
    );
    assert!(
        ps.x > 6.0 && max_hop_s < 0.02,
        "bullet sphere hit TriMesh ghost edge or glued: pos={ps:?} max_hop={max_hop_s}"
    );
}

#[cfg(all(feature = "character", feature = "vehicle", feature = "ragdoll"))]
#[test]
fn extensions_operate_cleanly_on_voxel_terrain_3d() {
    use baryx::character::{CharacterVirtual3d, GroundState3d, UpdateSettings};
    use baryx::d3::{BodyPose3d, CommandBuffer3d};
    use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
    use baryx::vehicle::{
        DifferentialDesc, DifferentialKind, Gear, SteeringSettings, VehicleController3d,
        VehicleDesc3d, VehicleInput, WheelDesc3d, WheelProbeMode,
    };

    // 1. CharacterVirtual3d walks across a flat voxel deck and climbs a 4-step voxel staircase.
    {
        let mut coords = Vec::new();
        for z in 0..4 {
            for x in 0..16 {
                coords.push([x, 0, z]);
                if x >= 6 {
                    coords.push([x, 1, z]);
                }
                if x >= 8 {
                    coords.push([x, 2, z]);
                }
                if x >= 10 {
                    coords.push([x, 3, z]);
                }
            }
        }
        let stairs = VoxelGrid3d::try_from_coords(Vec3::new(0.6, 0.22, 0.6), &coords).unwrap();
        let mut w = World3d::new();
        let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(fl, ShapeDesc3d::new(Shape3d::Voxels(stairs.into())))
            .unwrap();
        w.sync_queries().unwrap();

        let mut actor = CharacterVirtual3d::new(
            baryx::character::CharacterSettings3d {
                step_forward_test: 0.35,
                ..Default::default()
            },
            Vec3::new(1.2, 1.2, 1.2),
        )
        .unwrap();
        let mut cmds = CommandBuffer3d::new(0, 0, 1);
        for tick in 0..180_u64 {
            cmds.clear(tick);
            actor
                .set_relative_velocity(Vec3::new(2.5, 0.0, 0.0))
                .unwrap();
            actor
                .extended_update(
                    DT,
                    Vec3::new(0.0, -9.81, 0.0),
                    UpdateSettings::default(),
                    &w.query_view().unwrap(),
                    &mut cmds,
                )
                .unwrap();
            w.apply_batch_ordered(core::slice::from_mut(&mut cmds))
                .unwrap();
        }
        let pos = actor.position();
        assert!(
            pos.x > 6.5 && pos.y > 0.85 && actor.ground_state() == GroundState3d::OnGround,
            "character failed to climb voxel stairs: pos={pos:?} ground={:?}",
            actor.ground_state()
        );
    }

    // 2. VehicleController3d drives smoothly over a 24x1x8 voxel road across all 3 probe modes.
    for probe_mode in [
        WheelProbeMode::Raycast,
        WheelProbeMode::SphereCast,
        WheelProbeMode::CylinderCast,
    ] {
        let road =
            VoxelGrid3d::try_new([8, 1, 24], Vec3::splat(1.0), vec![0xFF; 24], None).unwrap();
        let mut w = World3d::new();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(-4.0, -1.0, -12.0)))
            .unwrap();
        w.attach_shape(fl, ShapeDesc3d::new(Shape3d::Voxels(road.into())))
            .unwrap();
        let chassis = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.9, -6.0)))
            .unwrap();
        let half = Vec3::new(0.8, 0.22, 1.45);
        let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
        hull.density = 1200.0 / (8.0 * half.x * half.y * half.z);
        w.attach_shape(chassis, hull).unwrap();

        let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)].map(|(x, z)| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
            wheel.steer = z > 0.0;
            wheel.probe = probe_mode;
            wheel
        });
        let mut desc = VehicleDesc3d::new(wheels.into());
        desc.steering = SteeringSettings::Ackermann {
            max_angle: 0.5,
            wheelbase: 2.5,
        };
        desc.differentials.push(DifferentialDesc {
            left: 2,
            right: 3,
            kind: DifferentialKind::Open,
            torque_share: 1.0,
        });
        let mut car = VehicleController3d::register(&mut w, 1, chassis, desc).unwrap();
        for _ in 0..120 {
            car.step(
                &mut w,
                DT,
                VehicleInput {
                    throttle: 0.55,
                    gear: Some(Gear::Forward(1)),
                    ..Default::default()
                },
            )
            .unwrap();
        }
        let pose = w.body_transform(chassis).unwrap();
        assert!(
            pose.p.z > -1.5 && pose.p.y > 0.3 && pose.q.rotate(Vec3::Y).y > 0.85,
            "vehicle failed on voxel road ({probe_mode:?}): pose={pose:?}"
        );
    }

    // 3. RagdollPool3d falls and settles cleanly on a voxel floor.
    {
        let mut w = World3d::new();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(-4.0, -1.0, -4.0)))
            .unwrap();
        w.attach_shape(fl, ShapeDesc3d::new(flat_voxel_floor()))
            .unwrap();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = BodyPose3d::new(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY);
        let mut poses = vec![origin; asset.bones().len()];
        asset.write_bind_poses(origin, &mut poses).unwrap();
        let mut pool = RagdollPool3d::new(&mut w, asset, 1, origin).unwrap();
        pool.spawn(&mut w, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        for _ in 0..180 {
            pool.step(&mut w, DT).unwrap();
        }
        let mut out = vec![Transform3::IDENTITY; pool.asset().bones().len()];
        pool.instance(0)
            .unwrap()
            .read_world_poses_relative_to(&w, Vec3::ZERO, &mut out)
            .unwrap();
        for (i, pose) in out.iter().enumerate() {
            assert!(
                pose.p.is_finite() && pose.p.y > -0.15 && pose.p.y < 3.0,
                "ragdoll bone {i} unstable on voxel floor: {pose:?}"
            );
        }
    }

    // 4. CharacterVirtual3d also climbs a TriMesh3d staircase whose vertical risers have lower
    // triangle indices than the horizontal treads (locking the cmp_cast_hit_3d + same_ledge fix).
    {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        let mut push_quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
            let base = verts.len() as u32;
            verts.extend_from_slice(&[a, b, c, d]);
            tris.push([base, base + 1, base + 2]);
            tris.push([base, base + 2, base + 3]);
        };
        // Emit vertical risers BEFORE horizontal treads so riser subshape IDs < tread IDs.
        for step in 0..3 {
            let x0 = 2.0 + step as f32 * 0.9;
            let y0 = step as f32 * 0.22;
            let y1 = y0 + 0.22;
            push_quad(
                Vec3::new(x0, y0, -1.5),
                Vec3::new(x0, y0, 1.5),
                Vec3::new(x0, y1, 1.5),
                Vec3::new(x0, y1, -1.5),
            );
        }
        // Flat base + 3 horizontal treads (higher triangle indices than risers).
        push_quad(
            Vec3::new(-1.0, 0.0, -1.5),
            Vec3::new(-1.0, 0.0, 1.5),
            Vec3::new(2.0, 0.0, 1.5),
            Vec3::new(2.0, 0.0, -1.5),
        );
        for step in 0..3 {
            let x0 = 2.0 + step as f32 * 0.9;
            let x1 = if step == 2 { 8.0 } else { x0 + 0.9 };
            let y = (step + 1) as f32 * 0.22;
            push_quad(
                Vec3::new(x0, y, -1.5),
                Vec3::new(x0, y, 1.5),
                Vec3::new(x1, y, 1.5),
                Vec3::new(x1, y, -1.5),
            );
        }
        let mesh = TriMesh3d::try_new(verts, tris).unwrap();
        let mut w = World3d::new();
        let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(fl, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
            .unwrap();
        w.sync_queries().unwrap();

        let mut actor =
            CharacterVirtual3d::new(Default::default(), Vec3::new(0.5, 1.0, 0.0)).unwrap();
        let mut cmds = CommandBuffer3d::new(0, 0, 1);
        for tick in 0..160_u64 {
            cmds.clear(tick);
            actor
                .set_relative_velocity(Vec3::new(2.5, 0.0, 0.0))
                .unwrap();
            actor
                .extended_update(
                    DT,
                    Vec3::new(0.0, -9.81, 0.0),
                    UpdateSettings::default(),
                    &w.query_view().unwrap(),
                    &mut cmds,
                )
                .unwrap();
            w.apply_batch_ordered(core::slice::from_mut(&mut cmds))
                .unwrap();
        }
        let pos = actor.position();
        assert!(
            pos.x > 5.0 && pos.y > 1.2 && actor.ground_state() == GroundState3d::OnGround,
            "character failed to climb TriMesh stairs: pos={pos:?} ground={:?}",
            actor.ground_state()
        );
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let t = (self.next_u64() >> 40) as f32 * (1.0 / ((1u64 << 24) as f32));
        lo + (hi - lo) * t
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn quat(&mut self) -> Quat {
        let q = Quat::from_xyzw(
            self.f32(-1.0, 1.0),
            self.f32(-1.0, 1.0),
            self.f32(-1.0, 1.0),
            self.f32(-1.0, 1.0),
        );
        let n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        if n2 < 1.0e-6 {
            Quat::IDENTITY
        } else {
            q.normalize()
        }
    }
    fn shape_3d(&mut self) -> Shape3d {
        match self.usize(7) {
            0 => Shape3d::Sphere(Sphere3d::try_new(self.f32(0.15, 0.8)).unwrap()),
            1 => Shape3d::Box(
                Box3d::try_new(Vec3::new(
                    self.f32(0.12, 0.8),
                    self.f32(0.12, 0.8),
                    self.f32(0.12, 0.8),
                ))
                .unwrap(),
            ),
            2 => Shape3d::Capsule(
                Capsule3d::try_vertical(self.f32(0.1, 0.6), self.f32(0.12, 0.45)).unwrap(),
            ),
            3 => Shape3d::Cylinder(
                Cylinder3d::try_new(self.f32(0.12, 0.6), self.f32(0.12, 0.5)).unwrap(),
            ),
            4 => hex_prism_3d(self.f32(0.18, 0.55), self.f32(0.12, 0.55)),
            5 => {
                let s = Vec3::new(
                    if self.usize(2) == 0 { 1.0 } else { -1.0 } * self.f32(0.5, 1.8),
                    if self.usize(2) == 0 { 1.0 } else { -1.0 } * self.f32(0.5, 1.8),
                    if self.usize(2) == 0 { 1.0 } else { -1.0 } * self.f32(0.5, 1.8),
                );
                let base = Shape3d::Box(Box3d::try_new(Vec3::splat(0.35)).unwrap());
                Shape3d::Scaled(ScaledShape3d::try_new(base, s).unwrap().into())
            }
            _ => {
                let r = self.f32(0.6, 1.6);
                let sy = if self.usize(2) == 0 { 1.0 } else { -1.0 } * self.f32(0.6, 1.6);
                let base = Shape3d::Cylinder(Cylinder3d::try_new(0.35, 0.3).unwrap());
                Shape3d::Scaled(
                    ScaledShape3d::try_new(base, Vec3::new(r, sy, r))
                        .unwrap()
                        .into(),
                )
            }
        }
    }
    fn shape_2d(&mut self) -> Shape2d {
        match self.usize(4) {
            0 => Shape2d::Circle(Circle2d::try_new(self.f32(0.15, 0.8)).unwrap()),
            1 => Shape2d::Box(
                Box2d::try_new(Vec2::new(self.f32(0.12, 0.8), self.f32(0.12, 0.8))).unwrap(),
            ),
            2 => Shape2d::Capsule(
                Capsule2d::try_vertical(self.f32(0.1, 0.6), self.f32(0.12, 0.45)).unwrap(),
            ),
            _ => {
                let r = self.f32(0.18, 0.6);
                let n = 5 + self.usize(3);
                let pts: Vec<_> = (0..n)
                    .map(|i| {
                        let (s, c) = sin_cos(i as f32 * (core::f32::consts::TAU / n as f32));
                        Vec2::new(r * c, r * s)
                    })
                    .collect();
                Shape2d::Polygon(ConvexPolygon2d::try_from_points(&pts, 0.0).unwrap())
            }
        }
    }
}

#[test]
fn randomized_shape_pair_commutativity_zero_nan_and_simd_parity_2d_and_3d() {
    use baryx::d2::geom::collide_shapes_2d;
    use baryx::d3::geom::collide_shapes_3d;
    use baryx::foundation::simd::SimdMode;

    let mut rng = Rng(0xB4A9_7F13_9C21_55D7);

    // 256 randomized 3D ShapeA x ShapeB pairs across random poses and scales (including negative mirror).
    for case in 0..256 {
        let sa = rng.shape_3d();
        let sb = rng.shape_3d();
        let ta = Transform3 {
            p: Vec3::new(rng.f32(-0.5, 0.5), rng.f32(-0.5, 0.5), rng.f32(-0.5, 0.5)),
            q: rng.quat(),
        };
        let tb = Transform3 {
            p: ta.p + Vec3::new(rng.f32(-0.9, 0.9), rng.f32(-0.9, 0.9), rng.f32(-0.9, 0.9)),
            q: rng.quat(),
        };
        let margin = 0.02;

        let ab_scalar = collide_shapes_3d(&sa, ta, &sb, tb, margin, SimdMode::Scalar4);
        let ab_auto = collide_shapes_3d(&sa, ta, &sb, tb, margin, SimdMode::Auto);
        let ba_auto = collide_shapes_3d(&sb, tb, &sa, ta, margin, SimdMode::Auto);

        // Bit-exact cross-SIMD parity.
        assert_eq!(ab_scalar.point_count, ab_auto.point_count, "3D case {case}");
        let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        assert_eq!(
            bits(ab_scalar.normal),
            bits(ab_auto.normal),
            "3D case {case} SIMD normal mismatch"
        );
        for i in 0..ab_scalar.point_count as usize {
            assert_eq!(
                ab_scalar.points[i].separation.to_bits(),
                ab_auto.points[i].separation.to_bits(),
                "3D case {case} SIMD sep mismatch"
            );
        }

        // Zero NaN/Inf + unit normal + sane witness geometry.
        for m in [ab_auto, ba_auto] {
            if m.point_count > 0 {
                assert!(
                    m.normal.is_finite() && abs_f32(m.normal.length() - 1.0) < 2.0e-3,
                    "3D case {case} non-unit/NaN normal: {:?}",
                    m.normal
                );
                for p in m.points() {
                    assert!(
                        p.point.is_finite()
                            && p.local_anchor_a.is_finite()
                            && p.local_anchor_b.is_finite()
                            && p.separation.is_finite()
                            && p.separation <= margin + 1.0e-3,
                        "3D case {case} invalid manifold point: {p:?}"
                    );
                }
            }
        }

        // Swap symmetry: deepest penetration / separation agrees across (A, B) and (B, A).
        let min_sep = |m: &baryx::d3::geom::Manifold3d| {
            m.points()
                .iter()
                .map(|p| p.separation)
                .fold(f32::INFINITY, baryx::foundation::math::min_f32)
        };
        if ab_auto.point_count > 0 && ba_auto.point_count > 0 {
            let da = min_sep(&ab_auto);
            let db = min_sep(&ba_auto);
            assert!(
                abs_f32(da - db) < 0.02,
                "3D case {case} swap separation mismatch: ab={da} ba={db}"
            );
        } else if ab_auto.point_count > 0 {
            assert!(
                min_sep(&ab_auto) > margin - 0.015,
                "3D case {case} deep AB contact missed by BA: sep={}",
                min_sep(&ab_auto)
            );
        } else if ba_auto.point_count > 0 {
            assert!(
                min_sep(&ba_auto) > margin - 0.015,
                "3D case {case} deep BA contact missed by AB: sep={}",
                min_sep(&ba_auto)
            );
        }
    }

    // 256 randomized 2D ShapeA x ShapeB pairs across random poses and scales.
    for case in 0..256 {
        let sa = rng.shape_2d();
        let sb = rng.shape_2d();
        let ta = Transform2 {
            p: Vec2::new(rng.f32(-0.5, 0.5), rng.f32(-0.5, 0.5)),
            q: Rot2::from_radians(rng.f32(-core::f32::consts::PI, core::f32::consts::PI)),
        };
        let tb = Transform2 {
            p: ta.p + Vec2::new(rng.f32(-0.9, 0.9), rng.f32(-0.9, 0.9)),
            q: Rot2::from_radians(rng.f32(-core::f32::consts::PI, core::f32::consts::PI)),
        };
        let margin = 0.02;

        let ab = collide_shapes_2d(&sa, ta, &sb, tb, margin);
        let ba = collide_shapes_2d(&sb, tb, &sa, ta, margin);
        for m in [ab, ba] {
            if m.point_count > 0 {
                assert!(
                    m.normal.is_finite() && abs_f32(m.normal.length() - 1.0) < 2.0e-3,
                    "2D case {case} non-unit/NaN normal: {:?}",
                    m.normal
                );
                for p in &m.points[..m.point_count as usize] {
                    assert!(
                        p.point.is_finite()
                            && p.local_anchor_a.is_finite()
                            && p.local_anchor_b.is_finite()
                            && p.separation.is_finite()
                            && p.separation <= margin + 1.0e-3,
                        "2D case {case} invalid manifold point: {p:?}"
                    );
                }
            }
        }
        let min_sep = |m: &baryx::d2::geom::Manifold2d| {
            m.points[..m.point_count as usize]
                .iter()
                .map(|p| p.separation)
                .fold(f32::INFINITY, baryx::foundation::math::min_f32)
        };
        if ab.point_count > 0 && ba.point_count > 0 {
            assert!(
                abs_f32(min_sep(&ab) - min_sep(&ba)) < 0.015,
                "2D case {case} swap separation mismatch: ab={} ba={}",
                min_sep(&ab),
                min_sep(&ba)
            );
        } else if ab.point_count > 0 {
            assert!(
                min_sep(&ab) > margin - 0.015,
                "2D case {case} deep AB contact missed by BA: sep={}",
                min_sep(&ab)
            );
        } else if ba.point_count > 0 {
            assert!(
                min_sep(&ba) > margin - 0.015,
                "2D case {case} deep BA contact missed by AB: sep={}",
                min_sep(&ba)
            );
        }
    }
}

#[test]
fn randomized_zero_gravity_collisions_stay_finite_passive_and_simd_exact_2d_and_3d() {
    use baryx::d2::DigestMode as DigestMode2d;
    use baryx::d3::DigestMode as DigestMode3d;
    use baryx::foundation::simd::SimdMode;

    let mut rng = Rng(0x5EED_CAFE_1234_9876);

    // 32 randomized 3D free-space collisions across arbitrary shapes, orientations, friction & restitution.
    for case in 0..32 {
        let sa = rng.shape_3d();
        let sb = rng.shape_3d();
        let qa = rng.quat();
        let qb = rng.quat();
        let va = Vec3::new(rng.f32(2.0, 7.0), rng.f32(-1.5, 1.5), rng.f32(-1.5, 1.5));
        let vb = Vec3::new(rng.f32(-7.0, -2.0), rng.f32(-1.5, 1.5), rng.f32(-1.5, 1.5));
        let wa = Vec3::new(rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0));
        let wb = Vec3::new(rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0));
        let friction = rng.f32(0.0, 0.9);
        let restitution = rng.f32(0.0, 0.95);
        let ma = sa.compute_mass_properties(1.0);
        let mb = sb.compute_mass_properties(1.0);

        let run = |mode: SimdMode| -> (f32, f32, [u8; 32]) {
            let mut w = World3d::try_with_config(
                Vec3::ZERO,
                SolverConfig {
                    simd_mode: mode,
                    enable_sleeping: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut da = BodyDesc3d::dynamic_at(Vec3::new(-1.8, 0.0, 0.0));
            da.rotation = qa;
            da.linear_velocity = va;
            da.angular_velocity = wa;
            let a = w.create_body(da).unwrap();
            let mut sha = ShapeDesc3d::new(sa.clone());
            sha.friction = friction;
            sha.restitution = restitution;
            w.attach_shape(a, sha).unwrap();

            let mut db = BodyDesc3d::dynamic_at(Vec3::new(1.8, 0.0, 0.0));
            db.rotation = qb;
            db.linear_velocity = vb;
            db.angular_velocity = wb;
            let b = w.create_body(db).unwrap();
            let mut shb = ShapeDesc3d::new(sb.clone());
            shb.friction = friction;
            shb.restitution = restitution;
            w.attach_shape(b, shb).unwrap();

            let ke = |world: &World3d| -> f32 {
                let mut sum = 0.0;
                for (id, mp) in [(a, ma), (b, mb)] {
                    let tf = world.body_transform(id).unwrap();
                    let (v, omega) = world.body_velocity(id).unwrap();
                    assert!(
                        tf.p.is_finite() && tf.q.is_finite() && v.is_finite() && omega.is_finite(),
                        "3D fuzz case {case} produced NaN/Inf"
                    );
                    let w_local = tf.q.inv_rotate(omega);
                    sum += 0.5 * mp.mass * v.length_squared()
                        + 0.5 * w_local.dot(mp.inertia.mul_vec3(w_local));
                }
                sum
            };
            let e0 = ke(&w);
            let mut max_e = e0;
            for _ in 0..40 {
                w.step(DT).unwrap();
                max_e = max_f32(max_e, ke(&w));
            }
            (
                e0,
                max_e,
                w.state_digest(DigestMode3d::ExactInternal).unwrap(),
            )
        };
        let (e0, max_e, d_scalar) = run(SimdMode::Scalar4);
        let (_, _, d_auto) = run(SimdMode::Auto);
        assert_eq!(d_scalar, d_auto, "3D fuzz case {case} SIMD parity mismatch");
        assert!(
            max_e <= e0 * 1.04 + 1.0e-2,
            "3D fuzz case {case} injected energy: e0={e0:.4} max_e={max_e:.4}"
        );
    }

    // 32 randomized 2D free-space collisions across arbitrary shapes, angles, friction & restitution.
    for case in 0..32 {
        let sa = rng.shape_2d();
        let sb = rng.shape_2d();
        let ra = Rot2::from_radians(rng.f32(-core::f32::consts::PI, core::f32::consts::PI));
        let rb = Rot2::from_radians(rng.f32(-core::f32::consts::PI, core::f32::consts::PI));
        let va = Vec2::new(rng.f32(2.0, 7.0), rng.f32(-1.5, 1.5));
        let vb = Vec2::new(rng.f32(-7.0, -2.0), rng.f32(-1.5, 1.5));
        let wa = rng.f32(-3.0, 3.0);
        let wb = rng.f32(-3.0, 3.0);
        let friction = rng.f32(0.0, 0.9);
        let restitution = rng.f32(0.0, 0.95);
        let ma = sa.compute_mass_properties(1.0);
        let mb = sb.compute_mass_properties(1.0);

        let run = |mode: SimdMode| -> (f32, f32, [u8; 32]) {
            let mut w = World2d::try_with_config(
                Vec2::ZERO,
                SolverConfig {
                    simd_mode: mode,
                    enable_sleeping: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut da = BodyDesc2d::dynamic_at(Vec2::new(-1.8, 0.0));
            da.rotation = ra;
            da.linear_velocity = va;
            da.angular_velocity = wa;
            let a = w.create_body(da).unwrap();
            let mut sha = ShapeDesc2d::new(sa.clone());
            sha.friction = friction;
            sha.restitution = restitution;
            w.attach_shape(a, sha).unwrap();

            let mut db = BodyDesc2d::dynamic_at(Vec2::new(1.8, 0.0));
            db.rotation = rb;
            db.linear_velocity = vb;
            db.angular_velocity = wb;
            let b = w.create_body(db).unwrap();
            let mut shb = ShapeDesc2d::new(sb.clone());
            shb.friction = friction;
            shb.restitution = restitution;
            w.attach_shape(b, shb).unwrap();

            let ke = |world: &World2d| -> f32 {
                let mut sum = 0.0;
                for (id, mp) in [(a, ma), (b, mb)] {
                    let tf = world.body_transform(id).unwrap();
                    let (v, omega) = world.body_velocity(id).unwrap();
                    assert!(
                        tf.p.is_finite() && v.is_finite() && omega.is_finite(),
                        "2D fuzz case {case} produced NaN/Inf"
                    );
                    sum += 0.5 * mp.mass * v.length_squared() + 0.5 * mp.inertia * omega * omega;
                }
                sum
            };
            let e0 = ke(&w);
            let mut max_e = e0;
            for _ in 0..40 {
                w.step_default(DT).unwrap();
                max_e = max_f32(max_e, ke(&w));
            }
            (
                e0,
                max_e,
                w.canonical_digest(DigestMode2d::ExactInternal).unwrap(),
            )
        };
        let (e0, max_e, d_scalar) = run(SimdMode::Scalar4);
        let (_, _, d_auto) = run(SimdMode::Auto);
        assert_eq!(d_scalar, d_auto, "2D fuzz case {case} SIMD parity mismatch");
        assert!(
            max_e <= e0 * 1.04 + 1.0e-2,
            "2D fuzz case {case} injected energy: e0={e0:.4} max_e={max_e:.4}"
        );
    }
}
