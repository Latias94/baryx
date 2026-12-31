//! Landed 3D real-world production regressions (JoltPhysics, Rapier 3D, Box3D, SoftBody,
//! ArticulationTree, CharacterVirtual3d, and VHACD).

use std::f32::consts::{FRAC_PI_4, PI};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use baryx::character::{
    CharacterSettings3d, CharacterVirtual3d, DefaultContactListener, GroundState3d, UpdateSettings,
};
use baryx::core::events::ContactEventKind;
use baryx::core::scheduler::ScopedThreadScheduler;
use baryx::core::solver_sets::SolverConfig;
use baryx::d3::{
    AngularMotor3d, AngularMotorSpring3d, ArticulationJoint, ArticulationTree, BackFaceMode, Base,
    BodyDesc3d, BodyId, BodyPose3d, Box3d, BuoyancySurface3d, Capsule3d, CommandBuffer3d,
    ConvexHull3d, Cylinder3d, DigestMode, HalfSpace3d, HeightField3d, InlineScheduler, JointDesc3d,
    JointFrame3d, JointState, LinkBody, PhysicsHooks3d, Quat, QueryFilter3d, Ray3d, ScaledShape3d,
    Shape3d, ShapeCastStatus, ShapeDesc3d, SolverContact3d, Sphere3d, SwingTwistJoint3d, SymMat3,
    TaperedCapsule3d, Transform3, TriMesh3d, Vec3, World3d, World3dSnapshot,
};
#[cfg(feature = "f64-world")]
use baryx::d3::{DVec3, World3dF64};
use baryx::foundation::simd::SimdMode;
use baryx::geom3d::{HullDispatchTier, cast_shape_3d, collide_shape_trimesh_3d};
use baryx::math::{Mat3, abs_f32, abs_f64, acos, clamp_f32, max_f32, min_f32, sin_cos, sqrt_f32};
use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d, StabilizeParams};
use baryx::softbody::{
    LraDistanceMode, SkinnedConstraint3d, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d,
};
use baryx::vehicle::{
    DifferentialDesc, DifferentialKind, SteeringSettings, VehicleController3d, VehicleDesc3d,
    VehicleInput, WheelDesc3d, WheelProbeMode,
};
use baryx::vhacd::{FillMode, VhacdParams, decompose_mesh};

use super::{DT, GRAVITY_3D};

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

#[test]
fn mesh_drop_replays_impact_and_steady_contact_after_restore() {
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for z in 0..=66 {
        for x in 0..=8 {
            vertices.push(Vec3::new(x as f32, (x as f32 - 4.).abs() / 16., z as f32));
            if x < 8 && z < 66 {
                let a = z * 9 + x;
                let b = a + 9;
                faces.extend(if (x + z) % 2 == 0 {
                    [[a, b, a + 1], [a + 1, b, b + 1]]
                } else {
                    [[a, b, b + 1], [a, b + 1, a + 1]]
                });
            }
        }
    }
    let mesh = Arc::new(TriMesh3d::try_new(vertices, faces).unwrap());
    let checkpoints = |reverse: bool| {
        let mut world = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                enable_determinism_log: true,
                simd_mode: SimdMode::Scalar4,
                ..Default::default()
            },
        )
        .unwrap();
        let add_floor = |world: &mut World3d| {
            let floor = world
                .create_body(BodyDesc3d::static_at(Vec3::ZERO))
                .unwrap();
            world
                .attach_shape(floor, ShapeDesc3d::new(Shape3d::TriMesh(mesh.clone())))
                .unwrap();
        };
        if !reverse {
            add_floor(&mut world);
        }
        for i in 0..132 {
            let p = Vec3::new((1 + 2 * (i % 4)) as f32, 3., (1 + 2 * (i / 4)) as f32);
            let id = world.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            world.attach_shape(id, box_sd(0.18, 0.65, 0.18)).unwrap();
        }
        if reverse {
            add_floor(&mut world);
        }
        // The logged scalar solve disables fusion. Save one independent oracle
        // for each phase so the worker matrix need not repeat the free fall.
        let mut tick = 0;
        [39, 80, 110].map(|start| {
            while tick < start {
                world.step(1. / 60.).unwrap();
                tick += 1;
            }
            let mut snapshot = World3dSnapshot::default();
            world.capture_snapshot(&mut snapshot);
            let expected = (0..12)
                .map(|_| {
                    world.step(1. / 60.).unwrap();
                    assert!(world.events().quarantined.is_empty());
                    world.state_digest(DigestMode::ExactInternal).unwrap()
                })
                .collect::<Vec<_>>();
            tick += 12;
            (snapshot, expected)
        })
    };
    for reverse in [false, true] {
        let phases = checkpoints(reverse);
        for workers in 1..=16 {
            if reverse && workers != 8 {
                continue;
            }
            let scheduler = baryx::core::scheduler::ResidentThreadPool::new(workers);
            for &mode in SIMD_MODES {
                for (snapshot, expected) in &phases {
                    let mut world = World3d::new();
                    // Repeat on a warm world as well as a cold restore at 8T.
                    for _ in 0..if workers == 8 { 2 } else { 1 } {
                        world.restore_snapshot(snapshot).unwrap();
                        world
                            .set_config(SolverConfig {
                                enable_determinism_log: false,
                                simd_mode: mode,
                                ..*world.config()
                            })
                            .unwrap();
                        for digest in expected {
                            world.step_with_scheduler(1. / 60., &scheduler).unwrap();
                            assert!(world.events().quarantined.is_empty());
                            assert!(world.step_profile().island_groups > 1);
                            assert_eq!(
                                &world.state_digest(DigestMode::ExactInternal).unwrap(),
                                digest,
                                "{mode:?} {workers} workers, reversed={reverse}"
                            );
                        }
                    }
                }
            }
        }
    }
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
        let mut sb = SoftBodyController3d::new(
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
        let mut sb = SoftBodyController3d::new(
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
        let mut sb = SoftBodyController3d::new(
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
        let mut cape = SoftBodyController3d::new(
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
    // Top landing flush with step 7 (`top = 1.60`, starting at `z = 3.625`) so a fast,
    // unsnagged climber stays supported on the top floor instead of walking off into air.
    let landing = w2
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 0.80, 5.625)))
        .unwrap();
    w2.attach_shape(landing, box_sd(1.5, 0.80, 2.0)).unwrap();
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
        climber.position().y >= 2.38 && climber.ground_state() == GroundState3d::OnGround,
        "Jolt #736: stairwell side-wall snagged climb: pos={:?} state={:?}",
        climber.position(),
        climber.ground_state()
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
}

// 34. Upstream: Rapier #545/#666, Jolt #424 (I1)
#[test]
fn rapier_545_666_jolt_424_zero_density_dynamic_sensor_attachment_3d() {
    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();

    // Two static solid pillars beside x = 1.2: upper overlaps the sensor at spawn,
    // lower catches the sensor during free-fall once a solid shape is attached.
    let upper = world
        .create_body(BodyDesc3d::static_at(Vec3::new(1.2, 5.0, 0.0)))
        .unwrap();
    let upper_shape = world.attach_shape(upper, box_sd(0.3, 0.4, 0.3)).unwrap();
    let lower = world
        .create_body(BodyDesc3d::static_at(Vec3::new(1.2, 2.5, 0.0)))
        .unwrap();
    let lower_shape = world.attach_shape(lower, box_sd(0.3, 0.5, 0.3)).unwrap();

    // Dynamic body with ONLY a zero-density sensor shape.
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 5.0, 0.0)))
        .unwrap();
    let mut sensor_sd = box_sd(1.1, 0.5, 0.5);
    sensor_sd.is_sensor = true;
    sensor_sd.density = 0.0;
    let sensor_shape = world.attach_shape(body, sensor_sd).unwrap();

    assert_eq!(
        world.inverse_mass_at_point(body, Vec3::new(0.0, 5.0, 0.0), Vec3::Y),
        Some(0.0),
        "I1: sensor-only dynamic body must have zero inverse mass"
    );

    let mut saw_upper_enter = false;
    for tick in 0..30 {
        world.step(DT).unwrap();
        assert!(
            world.events().quarantined.is_empty(),
            "I1: zero-density sensor triggered quarantine at tick {tick}"
        );
        for e in &world.events().sensors {
            if e.entered && e.sensor_shape == sensor_shape && e.visitor_shape == upper_shape {
                saw_upper_enter = true;
            }
        }
        let tf = world.body_transform(body).unwrap();
        let (v, w) = world.body_velocity(body).unwrap();
        assert!(
            tf.p.is_finite() && tf.q.is_finite() && v.is_finite() && w.is_finite(),
            "I1: non-finite state on sensor-only dynamic body"
        );
        assert_eq!(
            tf.p,
            Vec3::new(0.0, 5.0, 0.0),
            "I1: zero-mass sensor-only dynamic body fell under gravity at tick {tick}"
        );
        assert_eq!(v, Vec3::ZERO);
    }
    assert!(
        saw_upper_enter,
        "I1: zero-density sensor failed to emit initial overlap event"
    );

    // Attaching a positive-density solid shape activates normal free-fall while keeping sensor events.
    let mut solid_sd = sphere_sd(0.3);
    solid_sd.density = 2.0;
    world.attach_shape(body, solid_sd).unwrap();
    let inv_mass = world
        .inverse_mass_at_point(body, Vec3::new(0.0, 5.0, 0.0), Vec3::Y)
        .unwrap();
    assert!(
        inv_mass > 0.0 && inv_mass.is_finite(),
        "I1: attaching solid shape failed to activate positive inverse mass: {inv_mass}"
    );

    let mut saw_upper_exit = false;
    let mut saw_lower_enter = false;
    let mut y_at_30 = 0.0_f32;
    let mut vy_at_30 = 0.0_f32;
    for tick in 1..=60 {
        world.step(DT).unwrap();
        assert!(world.events().quarantined.is_empty());
        for e in &world.events().sensors {
            if e.sensor_shape == sensor_shape && e.visitor_shape == upper_shape && !e.entered {
                saw_upper_exit = true;
            }
            if e.sensor_shape == sensor_shape && e.visitor_shape == lower_shape && e.entered {
                saw_lower_enter = true;
            }
        }
        if tick == 30 {
            y_at_30 = world.body_transform(body).unwrap().p.y;
            vy_at_30 = world.body_velocity(body).unwrap().0.y;
        }
    }

    // Free-fall oracle at t = 0.5 s: vy = -9.81 * 0.5 = -4.905 m/s, y ~= 5.0 - 0.5 * 9.81 * 0.25 = 3.77375 m.
    let expected_vy = -9.81 * 0.5;
    let expected_y = 5.0 - 0.5 * 9.81 * 0.25;
    assert!(
        abs_f32(vy_at_30 - expected_vy) < 0.05 && abs_f32(y_at_30 - expected_y) < 0.08,
        "I1: free-fall kinematics mismatch after solid attach: y={y_at_30} (exp {expected_y}), vy={vy_at_30} (exp {expected_vy})"
    );
    assert!(
        saw_upper_exit && saw_lower_enter,
        "I1: sensor events broke after solid attach: upper_exit={saw_upper_exit} lower_enter={saw_lower_enter}"
    );
}

// 35. Upstream: Jolt #1138 (I2)
#[test]
fn jolt_1138_halfspace_sensor_detects_spawned_sleeping_dynamic_3d() {
    let mut world = World3d::try_with_config(GRAVITY_3D, SolverConfig::default()).unwrap();

    let plane = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let mut plane_sd = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
    ));
    plane_sd.is_sensor = true;
    let sensor_shape = world.attach_shape(plane, plane_sd).unwrap();

    let mut intersecting_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.25, 0.0));
    intersecting_desc.start_asleep = true;
    let intersecting = world.create_body(intersecting_desc).unwrap();
    let intersecting_shape = world.attach_shape(intersecting, sphere_sd(0.5)).unwrap();

    let mut submerged_desc = BodyDesc3d::dynamic_at(Vec3::new(3.0, -2.0, 0.0));
    submerged_desc.start_asleep = true;
    let submerged = world.create_body(submerged_desc).unwrap();
    let submerged_shape = world
        .attach_shape(submerged, box_sd(0.5, 0.5, 0.5))
        .unwrap();

    let mut above_desc = BodyDesc3d::dynamic_at(Vec3::new(-3.0, 2.0, 0.0));
    above_desc.start_asleep = true;
    let above = world.create_body(above_desc).unwrap();
    let above_shape = world.attach_shape(above, sphere_sd(0.5)).unwrap();

    for id in [intersecting, submerged, above] {
        assert_eq!(world.is_body_awake(id), Some(false));
    }

    // Tick 1 must emit Enter events for both intersecting sleeping bodies without waking them.
    world.step(DT).unwrap();
    let events = &world.events().sensors;
    assert_eq!(
        events.len(),
        2,
        "Jolt #1138: expected exactly 2 HalfSpace sensor enter events on tick 1, got {events:?}"
    );
    assert!(events.iter().any(|e| {
        e.entered && e.sensor_shape == sensor_shape && e.visitor_shape == intersecting_shape
    }));
    assert!(events.iter().any(|e| {
        e.entered && e.sensor_shape == sensor_shape && e.visitor_shape == submerged_shape
    }));
    assert!(events.iter().all(|e| e.visitor_shape != above_shape));

    for (id, pos) in [
        (intersecting, Vec3::new(0.0, 0.25, 0.0)),
        (submerged, Vec3::new(3.0, -2.0, 0.0)),
        (above, Vec3::new(-3.0, 2.0, 0.0)),
    ] {
        assert_eq!(
            world.is_body_awake(id),
            Some(false),
            "Jolt #1138: HalfSpace sensor woke sleeping body {id:?}"
        );
        assert_eq!(world.body_transform(id).unwrap().p, pos);
    }

    // Tick 2 emits no duplicate Enter events and keeps bodies asleep.
    world.step(DT).unwrap();
    assert!(world.events().sensors.is_empty());
    assert_eq!(world.is_body_awake(intersecting), Some(false));

    // Launch `intersecting` upward out of the HalfSpace and verify clean Exit bookending.
    world
        .set_body_velocity(intersecting, Vec3::new(0.0, 12.0, 0.0), Vec3::ZERO)
        .unwrap();
    let mut saw_exit = false;
    for _ in 0..20 {
        world.step(DT).unwrap();
        if world.events().sensors.iter().any(|e| {
            !e.entered && e.sensor_shape == sensor_shape && e.visitor_shape == intersecting_shape
        }) {
            saw_exit = true;
            break;
        }
    }
    assert!(
        saw_exit,
        "Jolt #1138: exiting HalfSpace sensor failed to emit matched Exit event"
    );
}

// 36. Upstream: Rapier #1106 (S2 / CQ-04)
#[test]
fn rapier_1106_thin_static_wall_speculative_occlusion_3d() {
    for angle in [0.0_f32, FRAC_PI_4] {
        let mut world = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                speculative_distance: 0.05,
                ..Default::default()
            },
        )
        .unwrap();

        let rot = Quat::from_axis_angle(Vec3::Y, angle);
        let axis = rot.rotate(Vec3::X);

        // Thin 2 cm static slab (< 5 cm speculative margin).
        let mut wall_desc = BodyDesc3d::static_at(Vec3::ZERO);
        wall_desc.rotation = rot;
        let wall = world.create_body(wall_desc).unwrap();
        world.attach_shape(wall, box_sd(0.01, 2.0, 2.0)).unwrap();

        // Striker approaches wall from -axis within speculative range of bystander on +axis:
        // surface-to-surface distance between A and B is 0.445 - 0.400 = 0.045 m < 0.05 m margin.
        let mut striker_desc = BodyDesc3d::dynamic_at(-axis * 0.23);
        striker_desc.linear_velocity = axis * 2.0;
        striker_desc.is_bullet = false;
        let striker = world.create_body(striker_desc).unwrap();
        world.attach_shape(striker, sphere_sd(0.2)).unwrap();

        let bystander_pos = axis * 0.215;
        let bystander = world
            .create_body(BodyDesc3d::dynamic_at(bystander_pos))
            .unwrap();
        world.attach_shape(bystander, sphere_sd(0.2)).unwrap();

        for tick in 0..30 {
            world.step(DT).unwrap();
            let (vb, wb) = world.body_velocity(bystander).unwrap();
            let pb = world.body_transform(bystander).unwrap().p;
            let pa = world.body_transform(striker).unwrap().p;
            assert_eq!(
                vb,
                Vec3::ZERO,
                "Rapier #1106: speculative impulse leaked across thin wall at angle={angle} tick={tick}: vb={vb:?}"
            );
            assert_eq!(wb, Vec3::ZERO);
            assert!(
                (pb - bystander_pos).length() < 1e-6,
                "Rapier #1106: bystander moved behind thin wall: pb={pb:?}"
            );
            assert!(
                pa.dot(axis) < -0.19,
                "Rapier #1106: striker penetrated thin wall at tick={tick}: proj={}",
                pa.dot(axis)
            );
        }
    }
}

// 37. Upstream: Box2D #872 (LC-04, 3D)
#[test]
fn box2d_872_set_shape_material_conveyor_zero_contact_flicker_3d() {
    // Part A: In-place `World3d::set_shape_material` repeated edits across ticks on a conveyor floor.
    {
        let mut world = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();

        let floor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        let mut floor_sd = box_sd(100.0, 0.5, 100.0);
        floor_sd.friction = 0.0;
        floor_sd.tangent_speed = 4.0;
        let floor_shape = world.attach_shape(floor, floor_sd).unwrap();

        let mut box_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
        box_desc.fixed_rotation = true;
        let crate_id = world.create_body(box_desc).unwrap();
        let mut crate_sd = box_sd(0.5, 0.5, 0.5);
        crate_sd.friction = 0.8;
        let crate_shape = world.attach_shape(crate_id, crate_sd).unwrap();

        let mut begin_count = 0usize;
        let mut end_count = 0usize;
        for _ in 0..15 {
            world.step(DT).unwrap();
            for e in &world.events().contacts {
                match e.kind {
                    ContactEventKind::Begin => begin_count += 1,
                    ContactEventKind::End => end_count += 1,
                    ContactEventKind::Hit { .. } => {}
                }
            }
        }
        assert_eq!(begin_count, 1, "box should establish one floor contact");
        assert_eq!(end_count, 0);
        let (v0, _) = world.body_velocity(crate_id).unwrap();
        let h_speed_0 = sqrt_f32(v0.x * v0.x + v0.z * v0.z);
        assert!(
            h_speed_0 < 1e-4,
            "frictionless conveyor must not move box before material edit: v={v0:?}"
        );

        // Repeatedly edit material on both floor and dynamic box every tick — zero End/Begin flicker!
        let frictions = [0.25_f32, 0.5, 0.85, 0.4, 0.9, 0.65];
        for tick in 0..60 {
            let mu = frictions[tick % frictions.len()];
            world.set_shape_material(floor_shape, mu, 0.0, 0.0).unwrap();
            world
                .set_shape_material(crate_shape, 0.7 + 0.1 * ((tick % 3) as f32), 0.0, 0.0)
                .unwrap();
            world.step(DT).unwrap();
            for e in &world.events().contacts {
                assert!(
                    !matches!(e.kind, ContactEventKind::Begin | ContactEventKind::End),
                    "Box2D #872: set_shape_material emitted contact flicker on tick {tick}: {e:?}"
                );
            }
        }

        let (v_end, _) = world.body_velocity(crate_id).unwrap();
        let h_speed_end = sqrt_f32(v_end.x * v_end.x + v_end.z * v_end.z);
        let pos_end = world.body_transform(crate_id).unwrap().p;
        let h_disp = sqrt_f32(pos_end.x * pos_end.x + pos_end.z * pos_end.z);
        assert!(
            h_speed_end > 3.5 && h_disp > 1.5,
            "Box2D #872: box failed to accelerate along conveyor after in-place material edits: speed={h_speed_end} disp={h_disp}"
        );
    }

    // Part B: Dynamic conveyor speed + friction updates via PhysicsHooks3d with zero End/Begin flicker.
    {
        struct DynamicConveyor {
            friction_bits: AtomicU32,
            speed_bits: AtomicU32,
        }
        impl PhysicsHooks3d for DynamicConveyor {
            fn modify_solver_contacts(&self, contact: &mut SolverContact3d) {
                contact.friction = f32::from_bits(self.friction_bits.load(Ordering::Relaxed));
                contact.tangent_velocity = f32::from_bits(self.speed_bits.load(Ordering::Relaxed));
            }
        }

        let mut world = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        static_floor_3d(&mut world, 100.0, 0.0, 0.5);
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
        bd.fixed_rotation = true;
        let crate_id = world.create_body(bd).unwrap();
        let mut crate_sd = box_sd(0.5, 0.5, 0.5);
        crate_sd.enable_contact_hooks = true;
        world.attach_shape(crate_id, crate_sd).unwrap();

        let hook = DynamicConveyor {
            friction_bits: AtomicU32::new(0.8_f32.to_bits()),
            speed_bits: AtomicU32::new(3.0_f32.to_bits()),
        };
        world
            .step_with_hooks(DT, &baryx::d3::InlineScheduler, &hook)
            .unwrap();
        assert_eq!(world.events().contacts.len(), 1);
        assert_eq!(world.events().contacts[0].kind, ContactEventKind::Begin);

        let mut vx_mid = 0.0_f32;
        for tick in 0..70 {
            let speed = if tick < 25 { 3.0_f32 } else { -3.0_f32 };
            let mu = if tick % 2 == 0 { 0.8_f32 } else { 0.6_f32 };
            hook.speed_bits.store(speed.to_bits(), Ordering::Relaxed);
            hook.friction_bits.store(mu.to_bits(), Ordering::Relaxed);
            world
                .step_with_hooks(DT, &baryx::d3::InlineScheduler, &hook)
                .unwrap();
            for e in &world.events().contacts {
                assert!(
                    !matches!(e.kind, ContactEventKind::Begin | ContactEventKind::End),
                    "Box2D #872 hook conveyor emitted flicker on tick {tick}: {e:?}"
                );
            }
            if tick == 24 {
                vx_mid = world.body_velocity(crate_id).unwrap().0.x;
            }
        }
        let v_final = world.body_velocity(crate_id).unwrap().0;
        assert!(
            vx_mid > 1.5 && v_final.x < -1.5,
            "Box2D #872 hook conveyor failed to drive and reverse box: vx_mid={vx_mid} v_final={v_final:?}"
        );
    }
}

// 38. Upstream: Box2D #1046, Rapier #866 (LC-06, 3D)
#[test]
fn box2d_1046_rapier_866_set_joint_collide_connected_toggle_and_replay_3d() {
    let mut world = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();

    // Two deeply overlapping dynamic spheres (radii 0.5 + 0.5 = 1.0, initial distance = 0.4).
    let a = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-0.2, 0.0, 0.0)))
        .unwrap();
    let sa = world.attach_shape(a, sphere_sd(0.5)).unwrap();
    let b = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.2, 0.0, 0.0)))
        .unwrap();
    let sb = world.attach_shape(b, sphere_sd(0.5)).unwrap();

    // Soft Distance spring targeting 0.40 m (< 1.0 m diameter sum) so enabling collision pushes
    // them apart against the spring while maintaining active contact, and toggling back to false
    // retires the contact and lets the spring pull them back into overlap.
    let mut jd = JointDesc3d::distance(a, b, JointFrame3d::default(), 0.40, 0.40);
    jd.hertz = 3.0;
    jd.zeta = 0.9;
    jd.collide_connected = false;
    let joint = world.create_joint(jd).unwrap();

    // Phase 1 (`collide_connected == false`): bodies pass through each other with zero contacts.
    for _ in 0..10 {
        world.step(DT).unwrap();
        assert!(
            world.events().contacts.is_empty(),
            "LC-06: unexpected contact while collide_connected == false"
        );
    }
    assert_eq!(world.manifold_count(sa, sb), 0);
    let d_phase1 =
        (world.body_transform(b).unwrap().p - world.body_transform(a).unwrap().p).length();
    assert!(
        abs_f32(d_phase1 - 0.4) < 1e-4,
        "LC-06: overlapping bodies pushed apart while collide_connected == false: d={d_phase1}"
    );

    // Capture rollback snapshot right before toggling collide_connected true -> false.
    let mut snap = World3dSnapshot::default();
    world.capture_snapshot(&mut snap);

    let run_toggle_sequence = |w: &mut World3d| -> ([u8; 32], usize, usize) {
        w.set_joint_collide_connected(joint, true).unwrap();
        let mut begins = 0usize;
        let mut ends = 0usize;
        for _ in 0..25 {
            w.step(DT).unwrap();
            for e in &w.events().contacts {
                if (e.shape_a == sa && e.shape_b == sb) || (e.shape_a == sb && e.shape_b == sa) {
                    match e.kind {
                        ContactEventKind::Begin => begins += 1,
                        ContactEventKind::End => ends += 1,
                        ContactEventKind::Hit { .. } => {}
                    }
                }
            }
        }
        let d_phase2 = (w.body_transform(b).unwrap().p - w.body_transform(a).unwrap().p).length();
        assert!(
            d_phase2 > 0.85,
            "LC-06: enabling collide_connected failed to separate overlapping spheres: d={d_phase2}"
        );
        assert!(
            begins >= 1 && w.manifold_count(sa, sb) > 0,
            "LC-06: expected active touching contact after enabling collide_connected: begins={begins} manifolds={}",
            w.manifold_count(sa, sb)
        );

        // Phase 3: toggle back to `false` -> contact retires cleanly and emits matched End event.
        w.set_joint_collide_connected(joint, false).unwrap();
        for _ in 0..15 {
            w.step(DT).unwrap();
            for e in &w.events().contacts {
                if (e.shape_a == sa && e.shape_b == sb) || (e.shape_a == sb && e.shape_b == sa) {
                    match e.kind {
                        ContactEventKind::Begin => begins += 1,
                        ContactEventKind::End => ends += 1,
                        ContactEventKind::Hit { .. } => {}
                    }
                }
            }
        }
        assert_eq!(
            w.manifold_count(sa, sb),
            0,
            "LC-06: disabling collide_connected left stale active manifold"
        );
        assert_eq!(
            begins, ends,
            "LC-06: unbalanced Begin/End after toggling collide_connected off: begins={begins} ends={ends}"
        );
        let d_phase3 = (w.body_transform(b).unwrap().p - w.body_transform(a).unwrap().p).length();
        assert!(
            d_phase3 < d_phase2 - 0.15,
            "LC-06: spheres failed to pull back into overlap after disabling collide_connected: d2={d_phase2} d3={d_phase3}"
        );
        (
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            begins,
            ends,
        )
    };

    let (digest_1, begins_1, ends_1) = run_toggle_sequence(&mut world);

    // Rollback replay determinism check: restore pre-toggle snapshot and replay identically.
    world.restore_snapshot(&snap).unwrap();
    let (digest_2, begins_2, ends_2) = run_toggle_sequence(&mut world);
    assert_eq!(
        digest_1, digest_2,
        "LC-06: rollback replay digest diverged across set_joint_collide_connected toggle"
    );
    assert_eq!((begins_1, ends_1), (begins_2, ends_2));
}

// 39. Upstream: Baryx M7-P0-BU2 (BU2)
#[test]
fn baryx_bu2_four_substep_seabed_buoyancy_zero_hover_and_sleep_3d() {
    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            substeps: 4,
            enable_sleeping: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(world.config().substeps, 4);

    // Static seabed top surface at y = -2.0.
    static_floor_3d(&mut world, 20.0, -2.0, 0.6);

    let mut fluid = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.0).unwrap();
    fluid.linear_drag = 1.5;
    fluid.angular_drag = 1.5;

    // Dense cube (1.0 m^3, 1500 kg/m^3 > water 1000 kg/m^3) starts submerged above seabed.
    let sinker = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, -0.8, 0.0)))
        .unwrap();
    let mut cube_sd = box_sd(0.5, 0.5, 0.5);
    cube_sd.density = 1500.0;
    world.attach_shape(sinker, cube_sd).unwrap();

    // Neutral cube (1000 kg/m^3) submerged well clear of seabed stays motionless and sleeps.
    let neutral = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, -1.0, 0.0)))
        .unwrap();
    let mut neutral_sd = box_sd(0.5, 0.5, 0.5);
    neutral_sd.density = 1000.0;
    world.attach_shape(neutral, neutral_sd).unwrap();

    for _ in 0..300 {
        world.apply_buoyancy_impulse(sinker, &fluid, DT).unwrap();
        world.apply_buoyancy_impulse(neutral, &fluid, DT).unwrap();
        world.step(DT).unwrap();
    }

    let y_sinker = world.body_transform(sinker).unwrap().p.y;
    let gap_mm = abs_f32(y_sinker - (-1.5)) * 1000.0;
    assert!(
        gap_mm < 5.0,
        "BU2: submerged dense body hovered above seabed under 4 substeps: y={y_sinker} (gap={gap_mm:.3} mm)"
    );
    assert_eq!(
        world.is_body_awake(sinker),
        Some(false),
        "BU2: settled seabed body failed to enter sleep under 4 substeps"
    );
    assert_eq!(
        world.is_body_awake(neutral),
        Some(false),
        "BU2: neutrally buoyant body failed to enter sleep under 4 substeps"
    );
    assert!(
        (world.body_transform(neutral).unwrap().p - Vec3::new(5.0, -1.0, 0.0)).length() < 1e-4,
        "BU2: neutrally buoyant body drifted under 4 substeps"
    );

    // Continued buoyancy sampling preserves sleep and keeps seabed gap < 5 mm.
    for _ in 0..30 {
        world.apply_buoyancy_impulse(sinker, &fluid, DT).unwrap();
        world.step(DT).unwrap();
        assert_eq!(world.is_body_awake(sinker), Some(false));
    }
    assert!(abs_f32(world.body_transform(sinker).unwrap().p.y - (-1.5)) < 0.005);
}

// 40. Upstream: Baryx CPR-P0-1
#[test]
fn baryx_cpr_p0_1_mirrored_convex_hull_binary_roundtrip_3d() {
    // Asymmetric beveled prism so odd-parity reflections flip real face winding and inertia axes.
    let raw_pts = [
        Vec3::new(-0.6, -0.4, -0.5),
        Vec3::new(0.8, -0.4, -0.4),
        Vec3::new(0.7, -0.4, 0.6),
        Vec3::new(-0.5, -0.4, 0.5),
        Vec3::new(-0.3, 0.5, -0.2),
        Vec3::new(0.5, 0.6, -0.1),
        Vec3::new(0.2, 0.45, 0.55),
    ];
    let base_hull = Arc::new(ConvexHull3d::try_from_points(&raw_pts, 0.0).unwrap());

    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor_3d(&mut world, 60.0, 0.0, 0.5);

    let mut dyn_bodies = Vec::with_capacity(8);
    for bits in 0..8usize {
        let sx = if bits & 1 == 0 { 1.15_f32 } else { -1.15_f32 };
        let sy = if bits & 2 == 0 { 0.90_f32 } else { -0.90_f32 };
        let sz = if bits & 4 == 0 { 1.05_f32 } else { -1.05_f32 };
        let scale = Vec3::new(sx, sy, sz);
        let x = (bits as f32) * 5.0;

        // Static mirrored anvil hull.
        let anvil_shape = ScaledShape3d::try_new(
            Shape3d::ConvexHull(Arc::clone(&base_hull)),
            Vec3::new(sx.signum(), sy.signum(), sz.signum()),
        )
        .unwrap();
        let anvil = world
            .create_body(BodyDesc3d::static_at(Vec3::new(x, 0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                anvil,
                ShapeDesc3d::new(Shape3d::Scaled(Arc::new(anvil_shape))),
            )
            .unwrap();

        // Dynamic mirrored hull dropping onto the mirrored anvil.
        let dyn_shape =
            ScaledShape3d::try_new(Shape3d::ConvexHull(Arc::clone(&base_hull)), scale).unwrap();
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(x + 0.15, 2.2, 0.05));
        bd.rotation = Quat::from_axis_angle(Vec3::new(0.3, 1.0, -0.2).normalize_or_zero(), 0.35);
        let body = world.create_body(bd).unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(Shape3d::Scaled(Arc::new(dyn_shape))))
            .unwrap();
        dyn_bodies.push(body);
    }

    // Step through active collisions with all 8 reflection parities.
    for _ in 0..25 {
        world.step(DT).unwrap();
        assert!(world.events().quarantined.is_empty());
    }

    let before_digest = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).unwrap();
    assert!(bytes.starts_with(b"BARYXWLD"));

    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        before_digest,
        restored.state_digest(DigestMode::ExactInternal).unwrap(),
        "CPR-P0-1: immediate ExactInternal digest mismatch after mirrored hull binary decode"
    );

    let mut reencoded = Vec::new();
    restored.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(
        bytes, reencoded,
        "CPR-P0-1: re-encoded BARYXWLD stream diverged on mirrored ConvexHull3d"
    );

    // Step both worlds 60 ticks forward and assert 0-bit identical trajectory.
    for tick in 0..60 {
        world.step(DT).unwrap();
        restored.step(DT).unwrap();
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            restored.state_digest(DigestMode::ExactInternal).unwrap(),
            "CPR-P0-1: stepped trajectory diverged at tick {tick} after binary round-trip"
        );
    }
    for &b in &dyn_bodies {
        assert_eq!(world.body_transform(b), restored.body_transform(b));
        assert_eq!(world.body_velocity(b), restored.body_velocity(b));
    }
}

// 41. Upstream: Baryx CPR-P0-2
#[test]
fn baryx_cpr_p0_2_fast_kinematic_concave_trimesh_heightfield_ccd_3d() {
    // Part A: Fast kinematic TriMesh paddle sweeping across a dynamic sphere (bullet & non-bullet).
    for is_bullet in [false, true] {
        let mut world = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();

        let mut ball_desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
        ball_desc.is_bullet = is_bullet;
        let ball = world.create_body(ball_desc).unwrap();
        world.attach_shape(ball, sphere_sd(0.2)).unwrap();

        let paddle_mesh = Arc::new(
            TriMesh3d::try_new(
                vec![
                    Vec3::new(0.0, -3.0, -3.0),
                    Vec3::new(0.0, 3.0, -3.0),
                    Vec3::new(0.0, 3.0, 3.0),
                    Vec3::new(0.0, -3.0, 3.0),
                ],
                vec![[0, 1, 2], [0, 2, 3]],
            )
            .unwrap(),
        );
        let paddle = world
            .create_body(BodyDesc3d::kinematic_at(Vec3::new(-2.0, 0.0, 0.0)))
            .unwrap();
        world
            .attach_shape(paddle, ShapeDesc3d::new(Shape3d::TriMesh(paddle_mesh)))
            .unwrap();

        // Sweep 4.0 m in one tick (240 m/s = 10x sphere diameter).
        world
            .set_kinematic_target(paddle, Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY)
            .unwrap();
        world.step(DT).unwrap();

        let pos = world.body_transform(ball).unwrap().p;
        let (vel, _) = world.body_velocity(ball).unwrap();
        assert!(world.events().quarantined.is_empty());
        assert!(
            pos.x > 2.15 && vel.x > 0.0 && vel.is_finite(),
            "CPR-P0-2 TriMesh (bullet={is_bullet}): sphere tunneled through fast kinematic paddle: pos={pos:?} vel={vel:?}"
        );
    }

    // Part B: Fast kinematic HeightField platform sweeping upward into a dynamic sphere.
    {
        let mut world = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();

        let ball = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 0.5, 2.0)))
            .unwrap();
        world.attach_shape(ball, sphere_sd(0.2)).unwrap();

        let hf = Arc::new(
            HeightField3d::try_new(5, 5, Vec3::ONE, vec![0.0_f32; 25], None, None).unwrap(),
        );
        let lift = world
            .create_body(BodyDesc3d::kinematic_at(Vec3::new(0.0, -1.0, 0.0)))
            .unwrap();
        world
            .attach_shape(lift, ShapeDesc3d::new(Shape3d::HeightField(hf)))
            .unwrap();

        world
            .set_kinematic_target(lift, Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY)
            .unwrap();
        world.step(DT).unwrap();

        let pos = world.body_transform(ball).unwrap().p;
        let (vel, _) = world.body_velocity(ball).unwrap();
        assert!(world.events().quarantined.is_empty());
        assert!(
            pos.y > 2.15 && vel.y > 0.0 && vel.is_finite(),
            "CPR-P0-2 HeightField: sphere tunneled through fast kinematic lift: pos={pos:?} vel={vel:?}"
        );
    }
}

// 42. Upstream: Baryx M6-01/02 (Vehicle)
#[test]
fn baryx_m6_vehicle_dynamic_ferry_coupling_sleep_and_removal_3d() {
    const MASS: f32 = 1200.0;
    const STIFFNESS: f32 = 32_000.0;
    const RIDE: f32 = 0.35 + 0.4 - MASS * 9.81 / (4.0 * STIFFNESS);

    let make_box_sd = |half: Vec3, mass: f32| -> ShapeDesc3d {
        let mut sd = box_sd(half.x, half.y, half.z);
        if mass > 0.0 {
            sd.density = mass / (8.0 * half.x * half.y * half.z);
        }
        sd
    };
    let make_vehicle_desc = || -> VehicleDesc3d {
        let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)]
            .into_iter()
            .enumerate()
            .map(|(i, (x, z))| {
                let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
                wheel.probe = WheelProbeMode::Raycast;
                wheel.steer = i < 2;
                wheel.handbrake_torque = if i >= 2 { 2200.0 } else { 0.0 };
                wheel
            })
            .collect();
        let mut desc = VehicleDesc3d::new(wheels);
        desc.steering = SteeringSettings::Ackermann {
            max_angle: 0.55,
            wheelbase: 2.5,
        };
        desc.differentials.push(DifferentialDesc {
            left: 2,
            right: 3,
            kind: DifferentialKind::Open,
            torque_share: 1.0,
        });
        desc
    };

    // Part A: Floating dynamic ferry plank (gravity_scale = 0) receives measurable downward reaction load.
    {
        let mut world = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut ferry_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, -0.1, 0.0));
        ferry_desc.gravity_scale = 0.0;
        ferry_desc.fixed_rotation = true;
        let ferry = world.create_body(ferry_desc).unwrap();
        world
            .attach_shape(ferry, make_box_sd(Vec3::new(3.0, 0.1, 5.0), 2000.0))
            .unwrap();

        let chassis = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE, 0.0)))
            .unwrap();
        world
            .attach_shape(chassis, make_box_sd(Vec3::new(0.8, 0.2, 1.45), MASS))
            .unwrap();
        let mut car =
            VehicleController3d::register(&mut world, 1, chassis, make_vehicle_desc()).unwrap();

        for _ in 0..30 {
            car.step(&mut world, DT, VehicleInput::default()).unwrap();
        }
        let ferry_tf = world.body_transform(ferry).unwrap();
        let (ferry_v, _) = world.body_velocity(ferry).unwrap();
        let car_tf = world.body_transform(chassis).unwrap();
        assert!(
            ferry_v.y < -1.0 && ferry_tf.p.y < -0.3,
            "M6-01: vehicle failed to impart measurable downward reaction load onto floating ferry: v={ferry_v:?} p={ferry_tf:?}"
        );
        assert!(
            car_tf.q.rotate(Vec3::Y).y > 0.995,
            "M6-01: vehicle pitched/rolled on floating ferry: up={:?}",
            car_tf.q.rotate(Vec3::Y)
        );
        for i in 0..4 {
            let ws = car.wheel_state(&world, i).unwrap();
            assert!(ws.grounded && ws.contact_body == Some(ferry));
            assert!(ws.suspension_force > 500.0);
        }
    }

    // Part B: Rest-sleep convergence on dynamic ferry plank, coupled wake, and safe plank removal.
    {
        let mut world = World3d::try_with_config(GRAVITY_3D, SolverConfig::default()).unwrap();
        static_floor_3d(&mut world, 80.0, 0.0, 0.8);

        let ferry = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.1, 0.0)))
            .unwrap();
        world
            .attach_shape(ferry, make_box_sd(Vec3::new(3.0, 0.1, 5.0), 400.0))
            .unwrap();

        let chassis = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, RIDE + 0.2, 0.0)))
            .unwrap();
        world
            .attach_shape(chassis, make_box_sd(Vec3::new(0.8, 0.2, 1.45), MASS))
            .unwrap();
        let mut car =
            VehicleController3d::register(&mut world, 2, chassis, make_vehicle_desc()).unwrap();

        for _ in 0..240 {
            car.step(&mut world, DT, VehicleInput::default()).unwrap();
        }
        let car_tf = world.body_transform(chassis).unwrap();
        let ferry_tf = world.body_transform(ferry).unwrap();
        assert!(
            abs_f32((car_tf.p.y - ferry_tf.p.y) - (RIDE + 0.1)) < 0.015,
            "M6-02: vehicle ride height drifted on ferry: car_y={} ferry_y={}",
            car_tf.p.y,
            ferry_tf.p.y
        );
        assert!(car_tf.q.rotate(Vec3::Y).y > 0.999);
        assert_eq!(
            world.is_body_awake(chassis),
            Some(false),
            "M6-02: resting vehicle on dynamic ferry failed to sleep"
        );
        assert_eq!(
            world.is_body_awake(ferry),
            Some(false),
            "M6-02: ferry supporting resting vehicle failed to sleep"
        );

        // Moving ferry wakes vehicle cleanly; removing ferry mid-sim drops vehicle safely onto floor.
        world
            .apply_impulse(ferry, Vec3::new(0.0, 0.0, 400.0))
            .unwrap();
        car.step(&mut world, DT, VehicleInput::default()).unwrap();
        assert_eq!(world.is_body_awake(chassis), Some(true));
        assert_eq!(world.is_body_awake(ferry), Some(true));

        world.destroy_body(ferry).unwrap();
        for tick in 0..120 {
            car.step(&mut world, DT, VehicleInput::default()).unwrap();
            let tf = world.body_transform(chassis).unwrap();
            let (v, w) = world.body_velocity(chassis).unwrap();
            assert!(
                tf.p.is_finite()
                    && tf.q.is_finite()
                    && v.is_finite()
                    && w.is_finite()
                    && world.events().quarantined.is_empty(),
                "M6-02: ferry removal caused NaN/quarantine at tick {tick}"
            );
        }
        let landed_tf = world.body_transform(chassis).unwrap();
        assert!(
            abs_f32(landed_tf.p.y - RIDE) < 0.015 && landed_tf.q.rotate(Vec3::Y).y > 0.99,
            "M6-02: vehicle failed to settle upright after ferry removal: tf={landed_tf:?}"
        );
        for i in 0..4 {
            assert_ne!(
                car.wheel_state(&world, i).unwrap().contact_body,
                Some(ferry)
            );
        }
    }
}

// 43. Upstream: Baryx M8-R2/R5 (Ragdoll)
#[test]
fn baryx_m8_ragdoll_swing_twist_drive_park_mass_and_replay_3d() {
    const RAGDOLL_DT: f32 = 1.0 / 120.0;

    // Build an extreme 400:1 mass-ratio humanoid and stabilize via `asset.stabilized()`.
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut bones = preset.bones().to_vec();
    for (i, mass) in [(2usize, 20.0_f32), (4, 0.05), (6, 0.05)] {
        bones[i].density *= mass / preset.mass_properties()[i].mass;
    }
    let raw = RagdollAsset3d::new(bones, preset.disabled_pairs()).unwrap();
    let raw_total: f32 = raw.mass_properties().iter().map(|m| m.mass).sum();
    let asset = raw.stabilized(StabilizeParams::default()).unwrap();
    let stable_total: f32 = asset.mass_properties().iter().map(|m| m.mass).sum();
    assert!(
        abs_f32(stable_total - raw_total) < raw_total * 1e-4,
        "M8-R5: stabilization failed to conserve total mass: {stable_total} vs {raw_total}"
    );

    let mut world = World3d::new();
    static_floor_3d(&mut world, 12.0, 0.0, 0.9);

    let origin = BodyPose3d::new(Vec3::new(0.0, 0.876, 0.0), Quat::IDENTITY);
    let mut animation = vec![origin; asset.bones().len()];
    asset.write_bind_poses(origin, &mut animation).unwrap();

    let mut target: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    target[5].q = Quat::from_axis_angle(Vec3::X, -0.55);

    let active_mode = RagdollMode::ActiveDrive {
        stiffness: 1400.0,
        damping: 75.0,
        max_torque: 290.0,
    };

    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 1, origin).unwrap();
    let slot = pool
        .spawn(&mut world, active_mode, &animation, &animation, RAGDOLL_DT)
        .unwrap();
    pool.set_active_target(slot, &target).unwrap();

    let body_ids = pool.instance(slot).unwrap().body_ids().to_vec();
    let root = body_ids[0];

    let assert_stabilized_masses = |w: &World3d, stage: &str| {
        for (idx, (&id, m)) in body_ids.iter().zip(asset.mass_properties()).enumerate() {
            let pose = w.body_transform(id).unwrap();
            let world_com = pose.p + pose.q.rotate(m.center);
            assert_eq!(
                w.inverse_mass_at_point(id, world_com, Vec3::X),
                Some(m.inv_mass),
                "M8-R5: bone {idx} lost stabilized inverse mass at stage '{stage}'"
            );
        }
    };
    let balanced_step = |w: &mut World3d, p: &mut RagdollPool3d| {
        let pose = w.body_transform(root).unwrap();
        let (lin, ang) = w.body_velocity(root).unwrap();
        let force =
            Vec3::new(pose.p.x, 0.0, pose.p.z) * -300.0 - Vec3::new(lin.x, 0.0, lin.z) * 90.0;
        let forward = pose.q.rotate(Vec3::Z);
        let torque = pose.q.rotate(Vec3::Y).cross(Vec3::Y) * 150.0 + Vec3::Y * (-forward.x * 80.0)
            - ang * 7.0;
        w.apply_force(root, force).unwrap();
        w.apply_torque(root, torque).unwrap();
        p.step(w, RAGDOLL_DT).unwrap();
    };

    assert_stabilized_masses(&world, "initial_spawn");

    // Step active drive and verify native SwingTwist elbow tracking accuracy.
    for _ in 0..80 {
        balanced_step(&mut world, &mut pool);
        assert!(world.events().quarantined.is_empty());
    }
    let mut poses = vec![Transform3::IDENTITY; asset.bones().len()];
    pool.instance(slot)
        .unwrap()
        .read_local_bone_poses(&world, &mut poses)
        .unwrap();
    assert!(
        abs_f32(poses[5].q.dot(target[5].q)) > 0.99,
        "M8-R2: native SwingTwist active drive missed elbow target: got={:?} target={:?}",
        poses[5].q,
        target[5].q
    );

    // Park -> re-spawn cycle must preserve stabilized mass properties on every bone.
    pool.park(&mut world, slot).unwrap();
    assert_eq!(pool.instance(slot).unwrap().mode(), RagdollMode::Parked);
    pool.step(&mut world, RAGDOLL_DT).unwrap();

    let slot2 = pool
        .spawn(&mut world, active_mode, &animation, &animation, RAGDOLL_DT)
        .unwrap();
    assert_eq!(slot2, slot);
    pool.set_active_target(slot2, &target).unwrap();
    assert_stabilized_masses(&world, "after_park_and_respawn");

    // Capture rollback snapshot, run perturbed active-drive replay, park, restore, and verify 0-bit match.
    let mut snapshot = World3dSnapshot::default();
    use baryx::RollbackParticipant;
    world.capture_snapshot(&mut snapshot);
    let mut saved = Vec::new();
    pool.capture_state(&mut saved);
    let before_digest = world.state_digest(DigestMode::ExactInternal).unwrap();

    let run_replay = |w: &mut World3d, p: &mut RagdollPool3d| -> ([u8; 32], Vec<Transform3>) {
        w.apply_impulse(root, Vec3::new(1.5, 0.0, 0.5)).unwrap();
        for _ in 0..120 {
            balanced_step(w, p);
            assert!(w.events().quarantined.is_empty());
        }
        let mut out = vec![Transform3::IDENTITY; asset.bones().len()];
        p.instance(slot2)
            .unwrap()
            .read_local_bone_poses(w, &mut out)
            .unwrap();
        assert!(
            out[0].p.y > 0.72 && out[0].q.rotate(Vec3::Y).y > 0.90,
            "M8-R2: active-drive ragdoll collapsed during replay: root={:?}",
            out[0]
        );
        assert!(
            abs_f32(out[5].q.dot(target[5].q)) > 0.99,
            "M8-R2: elbow tracking drifted after park/spawn: elbow={:?}",
            out[5].q
        );
        (w.state_digest(DigestMode::ExactInternal).unwrap(), out)
    };

    let (expected_digest, expected_poses) = run_replay(&mut world, &mut pool);

    // Park and overwrite targets, then restore snapshot and assert exact mass & bit-identical replay.
    pool.set_active_target(slot2, &vec![Transform3::IDENTITY; asset.bones().len()])
        .unwrap();
    pool.park(&mut world, slot2).unwrap();
    pool.validate_state(&saved).unwrap();
    world.restore_snapshot(&snapshot).unwrap();
    pool.restore_state(&saved).unwrap();

    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        before_digest,
        "M8-R5: snapshot restore digest mismatch"
    );
    assert_eq!(pool.instance(slot2).unwrap().mode(), active_mode);
    assert_stabilized_masses(&world, "after_snapshot_restore");

    let (replayed_digest, replayed_poses) = run_replay(&mut world, &mut pool);
    assert_eq!(
        expected_digest, replayed_digest,
        "M8-R5: rollback replay diverged from live run"
    );
    assert_eq!(expected_poses, replayed_poses);
}
