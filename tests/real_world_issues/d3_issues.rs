//! Landed 3D real-world production regressions (JoltPhysics, Rapier 3D, Box3D, SoftBody,
//! ArticulationTree, CharacterVirtual3d, and VHACD).

use std::f32::consts::{FRAC_PI_4, PI};
use std::sync::Arc;

use baryx::character::{
    CharacterSettings3d, CharacterVirtual3d, DefaultContactListener, GroundState3d, UpdateSettings,
};
use baryx::core::scheduler::ScopedThreadScheduler;
use baryx::core::solver_sets::SolverConfig;
use baryx::d3::{
    AngularMotor3d, AngularMotorSpring3d, ArticulationJoint, ArticulationTree, BackFaceMode, Base,
    BodyDesc3d, BodyId, BodyPose3d, Box3d, Capsule3d, CommandBuffer3d, Cylinder3d, DigestMode,
    HalfSpace3d, HeightField3d, InlineScheduler, JointDesc3d, JointFrame3d, JointState, LinkBody,
    Quat, QueryFilter3d, Ray3d, Shape3d, ShapeCastStatus, ShapeDesc3d, Sphere3d, SwingTwistJoint3d,
    SymMat3, TaperedCapsule3d, Transform3, TriMesh3d, Vec3, World3d,
};
#[cfg(feature = "f64-world")]
use baryx::d3::{DVec3, World3dF64};
use baryx::foundation::simd::SimdMode;
use baryx::geom3d::{HullDispatchTier, cast_shape_3d, collide_shape_trimesh_3d};
use baryx::math::{Mat3, abs_f32, abs_f64, acos, clamp_f32, max_f32, min_f32, sin_cos};
use baryx::softbody::{
    LraDistanceMode, SkinnedConstraint3d, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d,
};
use baryx::vhacd::{FillMode, VhacdParams, decompose_mesh};

use crate::{DT, GRAVITY_3D};

const SIMD_MODES: &[SimdMode] = &[
    SimdMode::Scalar4,
    SimdMode::Wide4,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
];

fn box_sd(hx: f32, hy: f32, hz: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(hx, hy, hz)).unwrap()))
}

fn sphere_sd(r: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
}

fn static_floor_3d(world: &mut World3d, half: f32, y_top: f32, friction: f32) -> BodyId {
    let id = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, y_top - 0.5, 0.0)))
        .unwrap();
    let mut sd = box_sd(half, 0.5, half);
    sd.friction = friction;
    world.attach_shape(id, sd).unwrap();
    id
}

// 17. Upstream: Rapier #1070 (S1)
#[test]
fn rapier_1070_rolling_3d_sphere_and_capsule_zero_sink() {
    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let mut fsd = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
    ));
    fsd.friction = 0.5;
    world.attach_shape(floor, fsd).unwrap();

    // Fast pure-rolling 3D sphere (R = 0.2, vx = 15.0, wz = -75.0).
    let mut sdesc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.2, 0.0));
    sdesc.linear_velocity = Vec3::new(15.0, 0.0, 0.0);
    sdesc.angular_velocity = Vec3::new(0.0, 0.0, -75.0);
    let ball = world.create_body(sdesc).unwrap();
    let mut bsd = sphere_sd(0.2);
    bsd.friction = 0.5;
    world.attach_shape(ball, bsd).unwrap();

    // Fast rolling horizontal 3D capsule (axis along Z, rolling along +X, R = 0.5, omega = 40).
    let mut cdesc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 3.0));
    cdesc.rotation = Quat::from_axis_angle(Vec3::X, core::f32::consts::FRAC_PI_2);
    cdesc.linear_velocity = Vec3::new(20.0, 0.0, 0.0);
    cdesc.angular_velocity = Vec3::new(0.0, 0.0, -40.0);
    let roller = world.create_body(cdesc).unwrap();
    let mut rsd = ShapeDesc3d::new(Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.5).unwrap()));
    rsd.friction = 0.5;
    world.attach_shape(roller, rsd).unwrap();

    let mut min_ball_y = f32::MAX;
    let mut min_cap_y = f32::MAX;
    let mut max_abs_vy = 0.0_f32;
    let mut cap_y_at_30 = 0.0_f32;
    for tick in 0..180 {
        world.step(DT).unwrap();
        let by = world.body_transform(ball).unwrap().p.y;
        let cy = world.body_transform(roller).unwrap().p.y;
        min_ball_y = min_f32(min_ball_y, by);
        min_cap_y = min_f32(min_cap_y, cy);
        if tick == 30 {
            cap_y_at_30 = cy;
        }
        if tick >= 30 {
            max_abs_vy = max_f32(max_abs_vy, abs_f32(world.body_velocity(ball).unwrap().0.y));
        }
    }
    let cap_y_end = world.body_transform(roller).unwrap().p.y;
    assert!(
        min_ball_y >= 0.2 - 0.004,
        "Rapier #1070: rolling 3D sphere sank: min_y={min_ball_y}"
    );
    assert!(
        min_cap_y >= 0.5 - 0.005,
        "Rapier #1070: rolling 3D capsule sank: min_y={min_cap_y} (y30={cap_y_at_30}, y180={cap_y_end})"
    );
    assert!(
        max_abs_vy < 0.05,
        "Rapier #1070: rolling 3D sphere vertical bounce: max_abs_vy={max_abs_vy}"
    );
}

// 18. Upstream: Jolt #2220, Jolt #2250 (D1)
#[test]
fn jolt_2220_2250_small_inertia_symmat3_pd_and_rotation() {
    // Direct SymMat3 f64 positive-definite & scaled rotation invariants at 1e-20.
    let tiny = SymMat3::from_diagonal(Vec3::new(2.0e-20, 1.0e-20, 1.5e-20));
    assert!(
        tiny.is_positive_definite_f64(),
        "Jolt #2220: valid 1e-20 inertia tensor must pass f64 PD check"
    );
    let rot = Mat3::from_quat(Quat::from_axis_angle(
        Vec3::new(1.0, 2.0, -1.0).normalize_or_zero(),
        1.1,
    ));
    let rotated = SymMat3::rotate_sym(rot, tiny);
    assert!(
        rotated.is_positive_definite_f64(),
        "Jolt #2250: rotated 1e-20 inertia flushed to zero / lost PD: {rotated:?}"
    );
    let inv = rotated.inverse_or_zero();
    assert!(
        inv.xx.is_finite() && inv.xx > 1e19,
        "Jolt #2250: tiny inverse inertia vanished: {inv:?}"
    );

    // End-to-end 4 g bullet cylinder (r=5 mm, hh=4.5 mm, I ~ 5e-8) in World3d.
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let bullet = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(
            bullet,
            ShapeDesc3d::new(Shape3d::Cylinder(
                Cylinder3d::try_new(0.0045, 0.005).unwrap(),
            )),
        )
        .unwrap();
    let bullet_i = SymMat3::from_diagonal(Vec3::new(5.2e-8, 5.0e-8, 5.2e-8));
    world
        .set_body_mass_properties(bullet, 0.004, Vec3::ZERO, bullet_i)
        .unwrap();
    world
        .apply_angular_impulse(bullet, Vec3::new(0.0, 5.0e-7, 0.0))
        .unwrap();
    world.step(DT).unwrap();
    let (_, w) = world.body_velocity(bullet).unwrap();
    assert!(
        w.is_finite() && abs_f32(w.y - 10.0) < 1e-2,
        "Jolt #2220: 4 g small-inertia body failed spin response: w={w:?}"
    );
}

// 19. Upstream: Jolt #1008 (N1)
#[test]
#[allow(clippy::excessive_precision)]
fn jolt_1008_200m_needle_triangle_vs_cylinder_and_tapered_capsule() {
    let v0 = Vec3::new(0.252283931, -172.936920, -0.093847394);
    let v1 = Vec3::new(0.242991686, 27.608593, -0.127187848);
    let v2 = Vec3::new(0.228017807, 27.608591, -0.140446782);
    let tri_n = (v1 - v0).cross(v2 - v0);
    let mesh = Arc::new(TriMesh3d::try_new(vec![v0, v1, v2], vec![[0, 1, 2]]).unwrap());

    let shapes = [
        Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.3).unwrap()),
        Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.5, 0.3, 0.2).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.3).unwrap()),
    ];
    let mut ref_out = Vec::new();
    let mut cmp_out = Vec::new();
    for shape in &shapes {
        collide_shape_trimesh_3d(
            shape,
            Transform3::IDENTITY,
            &mesh,
            Transform3::IDENTITY,
            0.0,
            SimdMode::Scalar4,
            &mut ref_out,
        );
        assert!(!ref_out.is_empty() && ref_out[0].point_count >= 1);
        let m = ref_out[0];
        let p = m.points[0];
        let pen = -p.separation;
        assert!(
            pen > 0.0 && pen < 0.3 && (p.local_anchor_a - p.local_anchor_b).length() < 0.3,
            "Jolt #1008: needle triangle witness exploded: {m:?}"
        );
        assert!(m.normal.dot(tri_n) < 0.0);

        for &mode in SIMD_MODES {
            collide_shape_trimesh_3d(
                shape,
                Transform3::IDENTITY,
                &mesh,
                Transform3::IDENTITY,
                0.0,
                mode,
                &mut cmp_out,
            );
            assert_eq!(cmp_out, ref_out, "Jolt #1008 SIMD mismatch for {mode:?}");
        }
    }
}

// 20. Upstream: Jolt #2237, Jolt #886, Jolt #2190 (C1)
#[test]
#[allow(clippy::excessive_precision)]
fn jolt_2237_886_2190_shapecast_initial_overlap_and_degenerate_tris() {
    // Jolt #2237: initial overlap sweeping AWAY (+X) must still report geometric +X normal.
    let target = Shape3d::Box(Box3d::try_new(Vec3::ONE).unwrap());
    let cyl = Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.3).unwrap());
    for disp in [Vec3::X, Vec3::Y, Vec3::new(1.0, 1.0, 0.0)] {
        let hit = cast_shape_3d(
            &cyl,
            Transform3 {
                p: Vec3::new(1.1, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            disp,
            &target,
            Transform3::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        )
        .expect("initial overlap must return hit");
        assert_eq!(hit.status, ShapeCastStatus::InitialOverlap);
        assert!(
            hit.contact_normal.dot(Vec3::X) > 0.99,
            "Jolt #2237: initial overlap returned cast dir instead of +X: {hit:?}"
        );
    }

    // Jolt #886: skinny triangle far from sphere must return None.
    let skinny = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(14.5536213, 10.5973721, -0.00600051880),
                Vec3::new(14.5536213, 10.5969315, -3.18638134),
                Vec3::new(14.5536213, 10.5969315, -5.18637228),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    ));
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap());
    assert!(
        cast_shape_3d(
            &ball,
            Transform3 {
                p: Vec3::new(14.8314590, 8.19055080, -4.30825043),
                q: Quat::IDENTITY,
            },
            Vec3::new(-0.0988006592, 5.96046448e-8, 0.000732421875),
            &skinny,
            Transform3::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        )
        .is_none(),
        "Jolt #886: phantom hit on skinny triangle"
    );

    // Jolt #2190: perpendicular in-plane edge hit on IgnoreBackFaces triangle must NOT be culled.
    let one_sided = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(0.0, 0.0, -2.0),
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(2.0, 0.0, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap()
        .with_back_face_mode(BackFaceMode::IgnoreBackFaces),
    ));
    let edge_hit = cast_shape_3d(
        &ball,
        Transform3 {
            p: Vec3::new(-1.0, 0.0, 0.0),
            q: Quat::IDENTITY,
        },
        Vec3::new(1.5, 0.0, 0.0),
        &one_sided,
        Transform3::IDENTITY,
        1.0,
        SimdMode::Scalar4,
    )
    .expect("Jolt #2190: perpendicular edge hit wrongly back-face culled");
    assert!(edge_hit.contact_normal.dot(-Vec3::X) > 0.99);
}

// 21. Upstream: Jolt #830
#[test]
fn jolt_830_capsule_inertia_formula_3d() {
    let density = 2.5_f64;
    let pi = core::f64::consts::PI;
    for &(hh, r) in &[(0.0_f64, 0.5_f64), (0.25, 0.5), (1.0, 0.5), (2.5, 0.5)] {
        let cap = Shape3d::Capsule(Capsule3d::try_vertical(hh as f32, r as f32).unwrap());
        let mp = cap.try_mass_properties(density as f32).unwrap();

        // Exact solid capsule mass & inertia (cylinder of height 2*hh + two hemispheres of radius r).
        let h = 2.0 * hh;
        let m_cyl = density * pi * r * r * h;
        let m_sph = density * (4.0 / 3.0) * pi * r * r * r;
        let m_ref = m_cyl + m_sph;
        let i_yy_ref = m_cyl * (0.5 * r * r) + m_sph * (0.4 * r * r);
        // Parallel-axis theorem for hemispheres: centroid of each hemisphere is at hh + 3r/8;
        // I_about_cap_center = (2/5) m_h r^2 + m_h * hh^2 + (3/4) m_h * hh * r (for two hemispheres = m_sph).
        let i_xx_ref =
            m_cyl * (h * h / 12.0 + 0.25 * r * r) + m_sph * (0.4 * r * r + hh * hh + 0.75 * hh * r);

        assert!(
            ((mp.mass as f64) - m_ref).abs() / m_ref < 1e-4,
            "Jolt #830 mass mismatch for hh={hh}, r={r}: got={} ref={m_ref}",
            mp.mass
        );
        assert!(
            ((mp.inertia.yy as f64) - i_yy_ref).abs() / i_yy_ref < 1e-4,
            "Jolt #830 I_yy mismatch for hh={hh}, r={r}: got={} ref={i_yy_ref}",
            mp.inertia.yy
        );
        assert!(
            ((mp.inertia.xx as f64) - i_xx_ref).abs() / i_xx_ref < 1e-4,
            "Jolt #830 I_xx mismatch for hh={hh}, r={r}: got={} ref={i_xx_ref}",
            mp.inertia.xx
        );
        assert!(abs_f32(mp.inertia.xx - mp.inertia.zz) < 1e-5);
    }
}

// 22. Upstream: Jolt #492, Rapier #952 (S11)
#[test]
fn jolt_492_rapier_952_joint_com_shift_and_simd_offset_com_3d() {
    // Part A (Jolt #492): shifting door CoM by attaching heavy armor plate preserves hinge pivot.
    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let frame_body = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let door = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.5, 0.0, 0.0)))
        .unwrap();
    world.attach_shape(door, box_sd(0.5, 1.0, 0.05)).unwrap();
    let jf = JointFrame3d {
        local_anchor_a: Vec3::ZERO,
        local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
        local_rot_a: Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2),
        local_rot_b: Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2),
    };
    world
        .create_joint(JointDesc3d::revolute(frame_body, door, jf, None, None))
        .unwrap();

    for _ in 0..10 {
        world.step(DT).unwrap();
    }
    // Attach heavy armor plate at local (+0.4, 0, 0) shifting local_com > 0.2 m.
    let mut armor = box_sd(0.2, 0.2, 0.2);
    armor.density = 15.0;
    armor.local_transform = Transform3 {
        p: Vec3::new(0.4, 0.0, 0.0),
        q: Quat::IDENTITY,
    };
    world.attach_shape(door, armor).unwrap();
    world
        .apply_angular_impulse(door, Vec3::new(0.0, 2.0, 0.0))
        .unwrap();
    for _ in 0..45 {
        world.step(DT).unwrap();
        let tf = world.body_transform(door).unwrap();
        let pivot_world = tf.p + tf.q.rotate(Vec3::new(-0.5, 0.0, 0.0));
        assert!(
            pivot_world.length() < 0.005,
            "Jolt #492: CoM shift yanked door off hinge pivot: err={}",
            pivot_world.length()
        );
    }

    // Part B (Rapier #952): 72 wide-SIMD parallel offset-CoM pendulums match 1-pendulum reference.
    let run_pendulums = |count: usize, mode: SimdMode| -> Vec3 {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut first = None;
        for i in 0..count {
            let x = (i as f32) * 5.0;
            let anchor = w
                .create_body(BodyDesc3d::static_at(Vec3::new(x, 0.0, 0.0)))
                .unwrap();
            let bob = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 0.0, 0.0)))
                .unwrap();
            let mut sd = sphere_sd(0.25);
            sd.local_transform = Transform3 {
                p: Vec3::new(1.5, 0.0, 0.0),
                q: Quat::IDENTITY,
            };
            w.attach_shape(bob, sd).unwrap();
            let pf = JointFrame3d {
                local_anchor_a: Vec3::ZERO,
                local_anchor_b: Vec3::ZERO,
                local_rot_a: Quat::from_axis_angle(Vec3::Y, -core::f32::consts::FRAC_PI_2),
                local_rot_b: Quat::from_axis_angle(Vec3::Y, -core::f32::consts::FRAC_PI_2),
            };
            w.create_joint(JointDesc3d::revolute(anchor, bob, pf, None, None))
                .unwrap();
            if i == 0 {
                first = Some(bob);
            }
        }
        for _ in 0..60 {
            w.step(DT).unwrap();
        }
        w.body_transform(first.unwrap()).unwrap().p
    };
    let single_ref = run_pendulums(1, SimdMode::Scalar4);
    assert!(
        single_ref.length() < 0.005,
        "Rapier #952: single offset-CoM pendulum drifted from anchor: {single_ref:?}"
    );
    for &mode in SIMD_MODES {
        let wide_p0 = run_pendulums(72, mode);
        assert!(
            (wide_p0 - single_ref).length() < 1e-4,
            "Rapier #952: 72-pendulum SIMD ({mode:?}) diverged from scalar ref: wide={wide_p0:?} ref={single_ref:?}"
        );
    }
}

// 23. Upstream: Rapier #1116, Box3D #219 (C2)
#[test]
fn rapier_1116_halfspace_ccd_anti_tunneling_3d() {
    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();

    // Target 1: HalfSpace floor at y = 0.
    let hs = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(
            hs,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();

    // Target 2: Thin 2 cm static box plate at y = 5.0 (x = 10.0).
    let plate = world
        .create_body(BodyDesc3d::static_at(Vec3::new(10.0, 5.0, 0.0)))
        .unwrap();
    world.attach_shape(plate, box_sd(5.0, 0.01, 5.0)).unwrap();

    let mut b1_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.0, 0.0));
    b1_desc.is_bullet = true;
    b1_desc.linear_velocity = Vec3::new(10.0, -250.0, 0.0);
    let b1 = world.create_body(b1_desc).unwrap();
    world.attach_shape(b1, sphere_sd(0.05)).unwrap();

    let mut b2_desc = BodyDesc3d::dynamic_at(Vec3::new(10.0, 8.0, 0.0));
    b2_desc.is_bullet = true;
    b2_desc.linear_velocity = Vec3::new(5.0, -200.0, 0.0);
    let b2 = world.create_body(b2_desc).unwrap();
    world.attach_shape(b2, sphere_sd(0.05)).unwrap();

    for tick in 0..20 {
        world.step(DT).unwrap();
        let y1 = world.body_transform(b1).unwrap().p.y;
        let y2 = world.body_transform(b2).unwrap().p.y;
        assert!(
            y1 >= 0.04,
            "Rapier #1116: bullet tunneled HalfSpace at tick {tick}: y={y1}"
        );
        assert!(
            y2 >= 4.99,
            "Box3D #219: bullet tunneled thin 2 cm plate at tick {tick}: y={y2}"
        );
    }
}

// 24. Upstream: Jolt #2236, Rapier #217 (C4)
#[test]
fn jolt_2236_deterministic_ccd_tie_break_3d() {
    let run_scene = |mode: SimdMode, workers: usize| -> [u8; 32] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        // Twin symmetric dynamic target boxes at identical X distance from bullet.
        for z in [0.55_f32, -0.55] {
            let t = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, 0.0, z)))
                .unwrap();
            w.attach_shape(t, box_sd(0.5, 0.5, 0.5)).unwrap();
        }
        let mut bdesc = BodyDesc3d::dynamic_at(Vec3::ZERO);
        bdesc.is_bullet = true;
        bdesc.linear_velocity = Vec3::new(300.0, 0.0, 0.0);
        let bullet = w.create_body(bdesc).unwrap();
        w.attach_shape(bullet, sphere_sd(0.1)).unwrap();

        let sched = ScopedThreadScheduler::new(workers);
        for _ in 0..5 {
            if workers <= 1 {
                w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            } else {
                w.step_with_scheduler(DT, &sched).unwrap();
            }
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };

    let ref_digest = run_scene(SimdMode::Scalar4, 1);
    for &mode in SIMD_MODES {
        assert_eq!(
            run_scene(mode, 1),
            ref_digest,
            "Jolt #2236: CCD tie-break diverged for {mode:?}"
        );
    }
    assert_eq!(
        run_scene(SimdMode::Auto, 4),
        ref_digest,
        "Jolt #2236: CCD tie-break diverged on 4 workers"
    );

    // Rapier #217: fast bullet gliding parallel to wall at large dt = 1/20 must not hitch.
    let mut wg = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor_3d(&mut wg, 100.0, -0.201, 0.0);
    let mut gd = BodyDesc3d::dynamic_at(Vec3::ZERO);
    gd.is_bullet = true;
    gd.linear_velocity = Vec3::new(40.0, 0.0, 0.0);
    let glider = wg.create_body(gd).unwrap();
    let mut gsd = sphere_sd(0.2);
    gsd.friction = 0.0;
    wg.attach_shape(glider, gsd).unwrap();
    for _ in 0..10 {
        wg.step(1.0 / 20.0).unwrap();
    }
    let gx = wg.body_transform(glider).unwrap().p.x;
    assert!(
        gx >= 19.5,
        "Rapier #217: grazing bullet hitched at large dt: x={gx}"
    );
}

// 25. Upstream: Rapier #1069, Jolt #2234 (C6, N6)
#[test]
fn rapier_1069_watertight_f64_heightfield_vertical_raycast() {
    let rows = 13u32;
    let cols = 19u32;
    let sx = 1.3_f32;
    let sz = 1.7_f32;
    let mut heights = Vec::with_capacity((rows * cols) as usize);
    for r in 0..rows {
        for c in 0..cols {
            let (sr, _) = sin_cos((r as f32) * 0.6);
            let (_, cc) = sin_cos((c as f32) * 0.45);
            heights.push(0.5 * sr + 0.3 * cc);
        }
    }
    let hf = Arc::new(
        HeightField3d::try_new(rows, cols, Vec3::new(sx, 1.0, sz), heights, None, None).unwrap(),
    );

    let mut world = World3d::new();
    let terrain = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(terrain, ShapeDesc3d::new(Shape3d::HeightField(hf)))
        .unwrap();
    let view = world.sync_queries().unwrap();

    // Shoot vertical downward rays onto EVERY interior grid vertex, edge midpoint, and diagonal.
    let mut ray_count = 0usize;
    for r in 1..(rows - 1) {
        for c in 1..(cols - 1) {
            let pts = [
                ((c as f32) * sx, (r as f32) * sz),
                (((c as f32) + 0.5) * sx, (r as f32) * sz),
                ((c as f32) * sx, ((r as f32) + 0.5) * sz),
                (((c as f32) + 0.5) * sx, ((r as f32) + 0.5) * sz),
            ];
            for (x, z) in pts {
                ray_count += 1;
                let hit = view
                    .cast_ray(
                        Ray3d {
                            origin: Vec3::new(x, 50.0, z),
                            dir: -Vec3::Y,
                            max_t: 100.0,
                        },
                        QueryFilter3d::ALL,
                    )
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("Rapier #1069: vertical ray missed heightfield seam at ({x}, {z})")
                    });
                assert!(
                    hit.normal.y > 0.0 && hit.point.y.is_finite(),
                    "bad hit at ({x}, {z}): {hit:?}"
                );
            }
        }
    }
    assert!(ray_count > 600);

    // Jolt #2234: outside non-power-of-two grid boundaries must report zero phantom hits.
    let max_x = ((cols - 1) as f32) * sx;
    let max_z = ((rows - 1) as f32) * sz;
    for (x, z) in [
        (-0.5, 5.0),
        (max_x + 0.5, 5.0),
        (5.0, -0.5),
        (5.0, max_z + 0.5),
    ] {
        assert!(
            view.cast_ray(
                Ray3d {
                    origin: Vec3::new(x, 50.0, z),
                    dir: -Vec3::Y,
                    max_t: 100.0,
                },
                QueryFilter3d::ALL,
            )
            .unwrap()
            .is_none(),
            "Jolt #2234: phantom hit outside non-POT heightfield edge at ({x}, {z})"
        );
    }
}

// 26. Upstream: Jolt #2271 (D6)
#[test]
fn jolt_2271_micro_rotation_integration_3d() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut bd = BodyDesc3d::dynamic_at(Vec3::ZERO);
    bd.angular_velocity = Vec3::new(0.0, 5.0e-4, 0.0);
    let body = world.create_body(bd).unwrap();
    world.attach_shape(body, box_sd(0.5, 0.5, 0.5)).unwrap();

    let small_dt = 1.0 / 240.0;
    for _ in 0..600 {
        world.step(small_dt).unwrap();
    }
    let q = world.body_transform(body).unwrap().q;
    let yaw = 2.0 * baryx::math::atan2(q.y, q.w);
    let expected = 5.0e-4 * 600.0 * small_dt; // 1.25e-3 rad
    assert!(
        abs_f32(yaw - expected) / expected < 0.01,
        "Jolt #2271: micro-rotation froze/drifted: got={yaw} expected={expected}"
    );
}

// 27. Upstream: Rapier #921, Rapier #749 (C8)
#[test]
fn rapier_921_project_point_radius_bound_and_post_detach_query_3d() {
    let mut world = World3d::new();
    let b1 = world
        .create_body(BodyDesc3d::static_at(Vec3::new(10.0, 0.0, 0.0)))
        .unwrap();
    let s1 = world.attach_shape(b1, box_sd(1.0, 1.0, 1.0)).unwrap();
    let b2 = world
        .create_body(BodyDesc3d::static_at(Vec3::new(10.0, 0.0, 6.0)))
        .unwrap();
    world.attach_shape(b2, box_sd(1.0, 1.0, 1.0)).unwrap();

    {
        let view = world.sync_queries().unwrap();
        // Surface of b1 is at distance 9.0 from origin.
        assert!(
            view.project_point(Vec3::ZERO, 5.0, QueryFilter3d::ALL)
                .unwrap()
                .is_none(),
            "Rapier #921: project_point violated max_dist radius bound"
        );
        let hit = view
            .project_point(Vec3::ZERO, 9.5, QueryFilter3d::ALL)
            .unwrap()
            .expect("project_point within 9.5 m must hit b1");
        assert_eq!(hit.body, b1);
        assert!(abs_f32(hit.distance - 9.0) < 1e-4);

        // Near-vertical grazing ray with tiny x component 1e-11 must still hit b2 cleanly.
        let ray_hit = view
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(10.0, 5.0, 6.0),
                    dir: Vec3::new(1e-11, -1.0, 0.0),
                    max_t: 10.0,
                },
                QueryFilter3d::ALL,
            )
            .unwrap()
            .expect("tiny-component ray missed box");
        assert_eq!(ray_hit.body_id, b2);
        assert!(abs_f64(ray_hit.t - 4.0) < 1e-4);
    }

    // Rapier #749: detach_shape + sync_queries leaves zero ghost hits without calling step().
    world.detach_shape(s1).unwrap();
    let view = world.sync_queries().unwrap();
    assert!(
        view.cast_ray(
            Ray3d {
                origin: Vec3::ZERO,
                dir: Vec3::X,
                max_t: 20.0,
            },
            QueryFilter3d::ALL,
        )
        .unwrap()
        .is_none(),
        "Rapier #749: raycast hit detached ghost collider"
    );
}

// 28. Upstream: Box3D #208 (D4)
#[test]
fn box3d_208_parallel_kinematic_joint_fan_3d() {
    let run_fan = |mode: SimdMode, workers: usize| -> [u8; 32] {
        let mut world = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let hub = world
            .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, 6.0, 0.0)))
            .unwrap();
        world.attach_shape(hub, sphere_sd(0.3)).unwrap();

        for i in 0..128 {
            let angle = (i as f32) * (2.0 * PI / 128.0);
            let (s, c) = sin_cos(angle);
            let offset = Vec3::new(c * 2.0, -1.5, s * 2.0);
            let bob = world
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 6.0, 0.0) + offset))
                .unwrap();
            world.attach_shape(bob, sphere_sd(0.15)).unwrap();
            let frame = JointFrame3d {
                local_anchor_a: Vec3::new(c * 0.3, 0.0, s * 0.3),
                local_anchor_b: Vec3::ZERO,
                local_rot_a: Quat::IDENTITY,
                local_rot_b: Quat::IDENTITY,
            };
            world
                .create_joint(JointDesc3d::distance(hub, bob, frame, 2.2, 2.2))
                .unwrap();
        }

        let sched = ScopedThreadScheduler::new(workers);
        for tick in 1..=20 {
            let (st, ct) = sin_cos((tick as f32) * 0.15);
            world
                .set_kinematic_target(
                    hub,
                    Vec3::new(st * 1.5, 6.0 + 0.3 * ct, 0.0),
                    Quat::from_axis_angle(Vec3::Y, (tick as f32) * 0.08),
                )
                .unwrap();
            if workers <= 1 {
                world.step_with_scheduler(DT, &InlineScheduler).unwrap();
            } else {
                world.step_with_scheduler(DT, &sched).unwrap();
            }
        }
        world.state_digest(DigestMode::ExactInternal).unwrap()
    };

    let expected = run_fan(SimdMode::Scalar4, 1);
    for &mode in SIMD_MODES {
        assert_eq!(
            run_fan(mode, 1),
            expected,
            "Box3D #208: 128-joint kinematic fan diverged for {mode:?}"
        );
    }
    for workers in [4usize, 8] {
        assert_eq!(
            run_fan(SimdMode::Auto, workers),
            expected,
            "Box3D #208: 128-joint kinematic fan diverged on {workers} workers"
        );
    }
}

// 29. Upstream: Rapier #1087, Rapier #499, Jolt Ellipse::GetClosestPoint (S4)
#[test]
fn rapier_1087_499_swing_twist_elliptical_cone_and_pi_wrap() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let root = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let limb = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.6, 0.0, 0.0)))
        .unwrap();
    world
        .attach_shape(
            limb,
            ShapeDesc3d::new(Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.1).unwrap())),
        )
        .unwrap();

    let st = SwingTwistJoint3d::new(
        60.0_f32.to_radians(),
        30.0_f32.to_radians(),
        -20.0_f32.to_radians(),
        20.0_f32.to_radians(),
    )
    .with_motor(AngularMotor3d::position_and_velocity(
        Quat::IDENTITY,
        Vec3::ZERO,
        AngularMotorSpring3d::OFF,
        AngularMotorSpring3d::OFF,
    ));
    let frame = JointFrame3d {
        local_anchor_a: Vec3::ZERO,
        local_anchor_b: Vec3::new(-0.6, 0.0, 0.0),
        local_rot_a: Quat::IDENTITY,
        local_rot_b: Quat::IDENTITY,
    };
    world
        .create_joint(JointDesc3d::swing_twist(root, limb, frame, st))
        .unwrap();

    // Drive hard diagonally against elliptical cone & tight twist limits, then let settle.
    for _ in 0..60 {
        world.apply_torque(limb, Vec3::new(3.0, 3.0, 3.0)).unwrap();
        world.step(DT).unwrap();
    }
    for _ in 0..20 {
        world.step(DT).unwrap();
    }
    let q = world.body_transform(limb).unwrap().q;
    let twist = q.twist_angle(Vec3::X);
    let swing_x = q.rotate(Vec3::X);
    let swing_angle = acos(clamp_f32(swing_x.x, -1.0, 1.0));
    assert!(
        abs_f32(twist) <= 23.0_f32.to_radians(),
        "Rapier #1087: twist violated ±20 deg bound: {} deg",
        twist.to_degrees()
    );
    assert!(
        swing_angle <= 64.0_f32.to_radians(),
        "Rapier #1087: swing exceeded 60 deg major cone axis: {} deg",
        swing_angle.to_degrees()
    );

    // Near ±PI singularity stress: 179 deg swing + 175 deg twist must recover cleanly without NaN/hang.
    let q_extreme = Quat::from_axis_angle(Vec3::Z, 179.0_f32.to_radians())
        * Quat::from_axis_angle(Vec3::X, 175.0_f32.to_radians());
    world
        .set_body_transform(limb, q_extreme.rotate(Vec3::new(0.6, 0.0, 0.0)), q_extreme)
        .unwrap();
    world
        .set_body_velocity(limb, Vec3::ZERO, Vec3::ZERO)
        .unwrap();
    for _ in 0..30 {
        world.step(DT).unwrap();
        assert!(world.events().quarantined.is_empty());
        let (v, om) = world.body_velocity(limb).unwrap();
        assert!(v.is_finite() && om.is_finite());
    }
}

// 30. Upstream: Rapier #400, Rapier #656, Baryx CPR-P1-5 / CA3-P0-1 / M8-A7
#[test]
fn articulation_two_slider_release_sleeping_stack_hit_and_100km_recenter() {
    // Part A (CPR-P1-5): 2 coaxial 1 kg sliders with M^-1 = [[1,-1],[-1,2]], v0 = (1, -4).
    // Parent at upper stop q1 = 0 (limits [-1, 0]), child at lower stop q2 = 0 (limits [0, 1]).
    // Feasible unilateral solution releases parent stop -> exact (-1, 0).
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let l1 = tree
        .add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Prismatic {
                axis: Vec3::X,
                limits: Some((-1.0, 0.0)),
                drive: None,
            },
            JointState {
                position: 0.0,
                velocity: Vec3::new(1.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    let l2 = tree
        .add_link(
            l1,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Prismatic {
                axis: Vec3::X,
                limits: Some((0.0, 1.0)),
                drive: None,
            },
            JointState {
                position: 0.0,
                velocity: Vec3::new(-4.0, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    tree.substep(DT, Vec3::ZERO).unwrap();
    let v1 = tree.joint_state(l1).unwrap().velocity.x;
    let v2 = tree.joint_state(l2).unwrap().velocity.x;
    assert!(
        abs_f32(v1 - (-1.0)) < 1e-3 && abs_f32(v2) < 1e-3,
        "CPR-P1-5: 2-slider unilateral release failed: v1={v1} (expected -1), v2={v2} (expected 0)"
    );

    // Part B (CA3-P0-1): Sleeping 5-box rigid stack struck by floating ArticulationTree (zero panic).
    let mut world = World3d::new();
    static_floor_3d(&mut world, 40.0, 0.0, 0.5);
    let mut boxes = Vec::new();
    for i in 0..5 {
        let b = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                0.0,
                0.5 + (i as f32),
                0.0,
            )))
            .unwrap();
        world.attach_shape(b, box_sd(0.5, 0.5, 0.5)).unwrap();
        boxes.push(b);
    }
    for _ in 0..180 {
        world.step(DT).unwrap();
    }
    assert!(boxes.iter().all(|&b| world.is_body_awake(b) == Some(false)));

    let striker = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(5.0, Vec3::ZERO, Vec3::splat(2.0))),
        Transform3 {
            p: Vec3::new(-1.3, 1.5, 0.0),
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let tid = world.create_articulation(striker).unwrap();
    let link0 = world.articulation_link(tid, 0).unwrap();
    world
        .attach_articulation_shape(link0, sphere_sd(0.5))
        .unwrap();
    world
        .apply_articulation_link_impulse(
            link0,
            Vec3::new(-1.3, 1.5, 0.0),
            Vec3::new(75.0, 0.0, 0.0),
            Vec3::ZERO,
        )
        .unwrap();
    for _ in 0..15 {
        world.step(DT).unwrap();
    }
    assert!(boxes.iter().any(|&b| world.is_body_awake(b) == Some(true)));
    assert!(
        boxes
            .iter()
            .any(|&b| world.body_transform(b).unwrap().p.x > 0.05)
    );

    // Part C (M8-A7): 100 km floating ArticulationTree recenter precision in World3dF64.
    #[cfg(feature = "f64-world")]
    {
        let mut wf = World3dF64::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let origin = DVec3::new(100_000.0, 0.0, 0.0);
        let ftree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE)),
            Transform3::IDENTITY,
        )
        .unwrap();
        let ftid = wf.create_articulation_at(ftree, origin).unwrap();
        let flink = wf.articulation_link(ftid, 0).unwrap();
        wf.apply_articulation_link_impulse(flink, origin, Vec3::new(60.0, 0.0, 0.0), Vec3::ZERO)
            .unwrap();
        for _ in 0..20 {
            wf.step(DT).unwrap();
        }
        let p = wf.articulation_link_pose(flink).unwrap().p;
        let expected_x = 100_000.0 + 60.0 * 20.0 * (DT as f64);
        assert!(
            (p.x - expected_x).abs() < 1e-3,
            "M8-A7: 100 km articulation recenter drift: got={} expected={expected_x}",
            p.x
        );
    }
}

// 31. Upstream: Jolt #895, Jolt #1016, Rapier soft_recovery3, Baryx SB1/SB2/SB5
#[test]
fn softbody_split_impulse_50m_inverted_tet_and_lra_backstop() {
    // Part A (SB1): Split-impulse static overlap -> zero velocity ejection.
    {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        static_floor_3d(&mut w, 5.0, 0.0, 0.4);
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO],
            vec![1.0],
            vec![0.05],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut sb = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 4,
                iterations: 2,
                damping: 0.0,
                restitution: 0.0,
                collision_margin: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        sb.step(&mut w, DT).unwrap();
        assert!(sb.particle_positions()[0].y >= 0.049);
        assert!(
            sb.particle_velocities()[0].length() < 1e-3,
            "SB1: split-impulse leaked ejection vel: {:?}",
            sb.particle_velocities()[0]
        );
    }

    // Part B (SB2): 50 m rotated inverted tet recovers locally without teleporting to origin.
    {
        let cell = 0.25;
        let asset = SoftBodyAsset3d::tetrahedral_box(1, 1, 1, cell, 0.1, 1e-5, 1e-8).unwrap();
        let tv = asset.volume_constraints()[0].vertices;
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let mut sb = SoftBodyController3d::register(
            &mut w,
            2,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, PI)),
            SoftBodyConfig3d {
                auto_recenter_origin: false,
                substeps: 2,
                iterations: 6,
                ..Default::default()
            },
        )
        .unwrap();
        let shifted: Vec<Vec3> = sb
            .particle_positions()
            .iter()
            .map(|&p| p + Vec3::new(0.0, -50.0, 0.0))
            .collect();
        for (i, &p) in shifted.iter().enumerate() {
            sb.set_particle_pin(i, p).unwrap();
            sb.clear_particle_pin(i).unwrap();
        }
        let opp_c = (shifted[tv[0]] + shifted[tv[1]] + shifted[tv[2]]) * (1.0 / 3.0);
        let inv_p = opp_c - (shifted[tv[3]] - opp_c) * 0.5;
        sb.set_particle_pin(tv[3], inv_p).unwrap();
        sb.clear_particle_pin(tv[3]).unwrap();

        sb.step(&mut w, DT).unwrap();
        let after = sb.particle_positions();
        for &p in after {
            assert!(
                p.is_finite() && p.y < -48.0,
                "SB2: inverted tet teleported back toward origin: {p:?}"
            );
        }
        let [a, b, c, d] = tv.map(|i| after[i]);
        let vol = (b - a).cross(c - a).dot(d - a) / 6.0;
        assert!(
            vol > 0.0,
            "SB2: inverted tet failed to recover positive vol={vol}"
        );
    }

    // Part C (SB5): Hanging cloth LRA < 0.5% stretch + Skinned Backstop sphere containment.
    {
        let mut w = World3d::new();
        let (nx, ny, sp) = (12, 12, 0.08);
        let rest_h = ((ny - 1) as f32) * sp;
        let asset = SoftBodyAsset3d::cloth_grid(nx, ny, sp, 0.02, 1e-4, 0.1)
            .unwrap()
            .with_generated_lra(LraDistanceMode::Geodesic, 1.0)
            .unwrap();
        let mut sb = SoftBodyController3d::register(
            &mut w,
            3,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 2,
                iterations: 2,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        for _ in 0..75 {
            sb.step(&mut w, DT).unwrap();
        }
        let min_y = sb
            .particle_positions()
            .iter()
            .map(|p| p.y)
            .fold(0.0_f32, min_f32);
        let stretch = (-min_y - rest_h) / rest_h;
        assert!(
            stretch < 0.006,
            "SB5: LRA cloth over-stretched by {:.2}%",
            stretch * 100.0
        );

        // Skinned cape with backstop sphere under strong opposing wind.
        let cape_asset =
            SoftBodyAsset3d::cloth_grid_with_options(3, 4, 0.15, 0.02, 1e-5, 1e-5, 0.05, Some(&[]))
                .unwrap();
        let rest = cape_asset.rest_positions().to_vec();
        let skinned: Vec<_> = (0..rest.len())
            .map(|i| {
                if i < 3 {
                    SkinnedConstraint3d::new(i, 0.0, 0.0, 0.0)
                } else {
                    SkinnedConstraint3d::new(i, 0.25, 0.0, 0.3)
                }
            })
            .collect();
        let cape_asset = cape_asset.with_skinned_constraints(skinned).unwrap();
        let mut cape = SoftBodyController3d::register(
            &mut w,
            4,
            cape_asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 4,
                iterations: 3,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        let normals = vec![Vec3::Z; rest.len()];
        cape.update_skinned_targets(&rest, &normals).unwrap();
        cape.set_wind(Vec3::new(0.0, 0.0, -15.0)).unwrap();
        for _ in 0..15 {
            cape.update_skinned_targets(&rest, &normals).unwrap();
            cape.step(&mut w, DT).unwrap();
        }
        let pos = cape.particle_positions();
        for i in 3..rest.len() {
            let center = rest[i] - Vec3::Z * 0.3;
            assert!(
                (pos[i] - center).length() >= 0.299,
                "SB5: cape vertex {i} penetrated backstop sphere"
            );
        }
    }
}

// 32. Upstream: Jolt #211, Jolt #736, Jolt #1498, Jolt #2218, Rapier #492 (E3, E4)
#[test]
fn character_3d_cliff_slide_stairwell_and_peer_blocking() {
    // Part A: 60-degree steep cliff slide while falling (must accelerate downward, not glue).
    let mut w1 = World3d::new();
    let mut cliff_desc = BodyDesc3d::static_at(Vec3::new(1.5, 2.0, 0.0));
    cliff_desc.rotation = Quat::from_axis_angle(Vec3::Z, 60.0_f32.to_radians());
    let cliff = w1.create_body(cliff_desc).unwrap();
    w1.attach_shape(cliff, box_sd(4.0, 0.2, 4.0)).unwrap();
    let q1 = w1.sync_queries().unwrap();

    let mut faller =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.2, 3.5, 0.0)).unwrap();
    let mut cmds = CommandBuffer3d::default();
    let mut saw_steep_slide = false;
    faller
        .set_relative_velocity(Vec3::new(6.0, -4.0, 0.0))
        .unwrap();
    for tick in 0..45 {
        cmds.clear(tick);
        let cur_vy = min_f32(faller.linear_velocity().y, -4.0);
        faller
            .set_relative_velocity(Vec3::new(6.0, cur_vy, 0.0))
            .unwrap();
        faller
            .extended_update(DT, GRAVITY_3D, UpdateSettings::default(), &q1, &mut cmds)
            .unwrap();
        if faller.ground_state() == GroundState3d::OnSteepGround
            && faller.linear_velocity().y < -0.5
        {
            saw_steep_slide = true;
        }
    }
    assert!(
        saw_steep_slide && faller.position().y < 2.2,
        "Jolt #211: falling character glued to 60 deg cliff: saw_steep_slide={saw_steep_slide} pos={:?}",
        faller.position()
    );

    // Part B: 8-step stairwell bounded by side wall + floating sensor pass-through.
    let mut w2 = World3d::new();
    static_floor_3d(&mut w2, 20.0, 0.0, 0.5);
    for s in 0..8 {
        let top = ((s + 1) as f32) * 0.20;
        let step = w2
            .create_body(BodyDesc3d::static_at(Vec3::new(
                0.0,
                top * 0.5,
                1.0 + (s as f32) * 0.35,
            )))
            .unwrap();
        w2.attach_shape(step, box_sd(1.5, top * 0.5, 0.175))
            .unwrap();
    }
    let side_wall = w2
        .create_body(BodyDesc3d::static_at(Vec3::new(0.65, 2.0, 2.5)))
        .unwrap();
    w2.attach_shape(side_wall, box_sd(0.15, 2.5, 4.0)).unwrap();

    let sensor_b = w2
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 1.0, -3.0)))
        .unwrap();
    let mut sens_sd = box_sd(2.0, 0.4, 2.0);
    sens_sd.is_sensor = true;
    w2.attach_shape(sensor_b, sens_sd).unwrap();
    let q2 = w2.sync_queries().unwrap();

    let mut climber =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.1, 0.85, 0.0)).unwrap();
    for tick in 0..120 {
        cmds.clear(tick);
        climber
            .set_relative_velocity(Vec3::new(1.5, 0.0, 3.5))
            .unwrap();
        climber
            .extended_update(DT, GRAVITY_3D, UpdateSettings::default(), &q2, &mut cmds)
            .unwrap();
    }
    assert!(
        climber.position().y >= 2.2,
        "Jolt #736: stairwell side-wall snagged climb: pos={:?}",
        climber.position()
    );

    // Floating sensor must NEVER support a falling character.
    let mut dropper =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(0.0, 2.6, -3.0)).unwrap();
    for tick in 0..60 {
        cmds.clear(tick);
        dropper
            .extended_update(DT, GRAVITY_3D, UpdateSettings::default(), &q2, &mut cmds)
            .unwrap();
    }
    assert!(
        dropper.position().y < 1.0 && dropper.ground_state() == GroundState3d::OnGround,
        "Jolt #1498: character stood on floating sensor: pos={:?}",
        dropper.position()
    );

    // Part C (Jolt #2218): Two peer CharacterVirtual3d walking head-on block cleanly.
    let mut w3 = World3d::new();
    static_floor_3d(&mut w3, 20.0, 0.0, 0.5);
    let q3 = w3.sync_queries().unwrap();
    let mut alice =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-1.5, 0.85, 0.0))
            .unwrap();
    let mut bob =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(1.5, 0.85, 0.0)).unwrap();
    let mut listener = DefaultContactListener;
    for tick in 0..90 {
        let bob_peer = [bob.as_peer(2)];
        cmds.clear(tick);
        alice
            .set_relative_velocity(Vec3::new(3.0, 0.0, 0.0))
            .unwrap();
        alice
            .extended_update_with(
                DT,
                GRAVITY_3D,
                UpdateSettings::default(),
                &q3,
                &bob_peer,
                &mut listener,
                &mut cmds,
            )
            .unwrap();

        let alice_peer = [alice.as_peer(1)];
        cmds.clear(tick);
        bob.set_relative_velocity(Vec3::new(-3.0, 0.0, 0.0))
            .unwrap();
        bob.extended_update_with(
            DT,
            GRAVITY_3D,
            UpdateSettings::default(),
            &q3,
            &alice_peer,
            &mut listener,
            &mut cmds,
        )
        .unwrap();
    }
    let sep = (bob.position() - alice.position()).length();
    assert!(
        sep >= 0.55 && alice.position().x < bob.position().x,
        "Jolt #2218: virtual character peers passed through each other: sep={sep} a={:?} b={:?}",
        alice.position(),
        bob.position()
    );
}

// 33. Upstream: Rapier #377, Baryx V1-V7 (E10)
#[test]
fn vhacd_duplicate_face_parity_65_boxes_and_100m_l_beam() {
    let append_box = |v: &mut Vec<Vec3>, t: &mut Vec<[u32; 3]>, lo: Vec3, hi: Vec3| {
        let b = v.len() as u32;
        v.extend_from_slice(&[
            Vec3::new(lo.x, lo.y, lo.z),
            Vec3::new(hi.x, lo.y, lo.z),
            Vec3::new(hi.x, hi.y, lo.z),
            Vec3::new(lo.x, hi.y, lo.z),
            Vec3::new(lo.x, lo.y, hi.z),
            Vec3::new(hi.x, lo.y, hi.z),
            Vec3::new(hi.x, hi.y, hi.z),
            Vec3::new(lo.x, hi.y, hi.z),
        ]);
        for f in [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ] {
            t.push([b + f[0], b + f[1], b + f[2]]);
        }
    };

    // Case A: Duplicate-face unit cube under RaycastParity must deduplicate faces and fill solid interior.
    let (mut dv, mut dt) = (Vec::new(), Vec::new());
    append_box(&mut dv, &mut dt, Vec3::ZERO, Vec3::ONE);
    let orig_len = dt.len();
    for i in 0..orig_len {
        dt.push(dt[i]); // duplicate every face!
    }
    let dup_out = decompose_mesh(
        &dv,
        &dt,
        &VhacdParams {
            resolution: 16,
            fill_mode: FillMode::RaycastParity,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        dup_out.total_volume > 0.85 && dup_out.total_volume < 1.15,
        "VHACD RaycastParity failed on duplicate-face cube: vol={}",
        dup_out.total_volume
    );

    // Case B: 65 disjoint boxes with max_convex_hulls = 65 must NOT prematurely pre-cluster below budget.
    let (mut bv, mut bt) = (Vec::new(), Vec::new());
    for i in 0..65usize {
        let gx = (i % 9) as f32 * 2.5;
        let gz = (i / 9) as f32 * 2.5;
        append_box(
            &mut bv,
            &mut bt,
            Vec3::new(gx, 0.0, gz),
            Vec3::new(gx + 0.8, 0.8, gz + 0.8),
        );
    }
    let boxes_out = decompose_mesh(
        &bv,
        &bt,
        &VhacdParams {
            resolution: 48,
            max_convex_hulls: 65,
            max_recursion_depth: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        boxes_out.hulls.len(),
        65,
        "VHACD 65 disjoint boxes should retain all 65 islands within budget"
    );

    // Case C: 100 m x 0.1 m x 0.1 m L-beam + degenerate sliver triangle -> tight volume & FastSimdSat.
    let (mut lv, mut lt) = (Vec::new(), Vec::new());
    append_box(
        &mut lv,
        &mut lt,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(100.0, 0.1, 0.1),
    );
    append_box(
        &mut lv,
        &mut lt,
        Vec3::new(0.0, 0.0, 0.1),
        Vec3::new(0.1, 0.1, 20.0),
    );
    lt.push([0, 1, 1]); // zero-area sliver must be skipped cleanly
    let l_out = decompose_mesh(
        &lv,
        &lt,
        &VhacdParams {
            resolution: 32,
            max_convex_hulls: 8,
            max_vertices_per_hull: 64,
            enforce_fast_sat_tier: true,
            ..Default::default()
        },
    )
    .unwrap();
    let analytical_vol = 100.0 * 0.1 * 0.1 + 19.9 * 0.1 * 0.1; // 1.199 m^3
    assert!(
        l_out.total_volume < analytical_vol * 2.5,
        "VHACD 100 m L-beam suffered massive cubic bloat: vol={} vs analytical={analytical_vol}",
        l_out.total_volume
    );
    for h in &l_out.hulls {
        assert_eq!(
            h.tier(),
            HullDispatchTier::FastSimdSat,
            "VHACD emitted hull outside FastSimdSat tier"
        );
    }
    let _ = FRAC_PI_4;
}
