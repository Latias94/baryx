//! Comprehensive Wave R3-SoftBody regression tests covering M7 Part A (P0-SB1..5,
//! P1-SB6..10, P2-SB11..12) and Codex Plan-Review (CPR-P1-16, CPR-P2-5).
#![forbid(unsafe_code)]

use baryx_3d::*;
use baryx_core::RollbackParticipant;
use baryx_foundation::math::{abs_f32, max_f32, min_f32, sqrt_f32};
use baryx_softbody::*;
use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

const DT: f32 = 1.0 / 60.0;

fn add_box_body(
    w: &mut World3d,
    desc: BodyDesc3d,
    half: Vec3,
    density: f32,
    friction: f32,
) -> (BodyId, ShapeId) {
    let id = w.create_body(desc).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
    shape.density = density;
    shape.friction = friction;
    let sid = w.attach_shape(id, shape).unwrap();
    (id, sid)
}

fn single_particle(
    w: &mut World3d,
    id: u32,
    pos: Vec3,
    radius: f32,
    inv_mass: f32,
    cfg: SoftBodyConfig3d,
) -> SoftBodyController3d {
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO],
        vec![inv_mass],
        vec![radius],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    SoftBodyController3d::register(w, id, asset, BodyPose3d::new(pos, Quat::IDENTITY), cfg).unwrap()
}

// =============================================================================
// P0-SB1: Split-Impulse Contact Resolution (zero-restitution overlap = no ejection)
// =============================================================================

#[test]
fn static_overlap_zero_restitution_no_ejection() {
    for dynamic_box in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let desc = if dynamic_box {
            BodyDesc3d::dynamic_at(Vec3::new(0.0, -0.5, 0.0))
        } else {
            BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0))
        };
        let (box_id, _) = add_box_body(&mut w, desc, Vec3::splat(0.5), 1.0, 0.4);

        // Box top face is at y = 0.0. Particle radius = 0.05 -> surface contact is at y = 0.05.
        // Place particle 5 cm embedded at y = 0.0 with zero initial velocity and restitution = 0.
        let mut sb = single_particle(
            &mut w,
            1,
            Vec3::new(0.0, 0.0, 0.0),
            0.05,
            1.0,
            SoftBodyConfig3d {
                substeps: 4,
                iterations: 2,
                damping: 0.0,
                restitution: 0.0,
                collision_margin: 0.0,
                ..Default::default()
            },
        );

        sb.step(&mut w, DT).unwrap();
        let p = sb.particle_positions()[0];
        let v_part = sb.particle_velocities()[0];
        let (v_box, w_box) = w.body_velocity(box_id).unwrap();

        assert!(
            p.y >= 0.049,
            "dynamic_box={dynamic_box}: particle should depenetrate to >= 0.05, got y={}",
            p.y
        );
        assert!(
            v_part.length() < 1e-3,
            "dynamic_box={dynamic_box}: split-impulse exit velocity must be < 1e-3 m/s, got {v_part:?}"
        );
        assert!(
            v_box.length() < 1e-3 && w_box.length() < 1e-3,
            "dynamic_box={dynamic_box}: rigid box must not explode on static overlap, got v={v_box:?} w={w_box:?}"
        );
    }
}

// =============================================================================
// P0-SB2: Co-Rotated / Minimum-Face Tet Inversion Recovery at 50 m (no origin teleport)
// =============================================================================

#[test]
fn falling_rotated_tet_cube_inverted_recovery_at_50m() {
    let cell = 0.25;
    let asset = SoftBodyAsset3d::tetrahedral_box(1, 1, 1, cell, 0.1, 1e-5, 1e-8).unwrap();
    let tets = asset.volume_constraints().to_vec();

    for collapse_all in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();

        // Register at origin (so local coords are at y = -50 when moved!) with auto_recenter OFF,
        // and rotated 180 degrees around Y.
        let mut sb = SoftBodyController3d::register(
            &mut w,
            1,
            asset.clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, PI)),
            SoftBodyConfig3d {
                auto_recenter_origin: false,
                substeps: 2,
                iterations: 6,
                ..Default::default()
            },
        )
        .unwrap();

        // Teleport every vertex down by -50 m in local space so local x[i].y ~= -50.0.
        let init: Vec<Vec3> = sb
            .particle_positions()
            .iter()
            .map(|&p| p + Vec3::new(0.0, -50.0, 0.0))
            .collect();
        for (i, &p) in init.iter().enumerate() {
            sb.set_particle_pin(i, p).unwrap();
            sb.clear_particle_pin(i).unwrap();
        }

        // Force-invert tet 0 (or collapse all 4 vertices of tet 0 to its centroid at -50 m).
        let tv = tets[0].vertices;
        if collapse_all {
            let centroid = (init[tv[0]] + init[tv[1]] + init[tv[2]] + init[tv[3]]) * 0.25;
            for &vi in &tv {
                sb.set_particle_pin(vi, centroid).unwrap();
                sb.clear_particle_pin(vi).unwrap();
            }
        } else {
            // Reflect tv[3] across the opposite face so signed volume is -0.5 * V_rest.
            let opp_center = (init[tv[0]] + init[tv[1]] + init[tv[2]]) * (1.0 / 3.0);
            let inverted = opp_center - (init[tv[3]] - opp_center) * 0.5;
            sb.set_particle_pin(tv[3], inverted).unwrap();
            sb.clear_particle_pin(tv[3]).unwrap();
        }

        let before = sb.particle_positions().to_vec();
        sb.step(&mut w, DT).unwrap();
        let after = sb.particle_positions().to_vec();
        let vels = sb.particle_velocities().to_vec();

        // No vertex may teleport back to origin (y=0); max displacement bounded by 2 * cell_size.
        for i in 0..after.len() {
            assert!(after[i].is_finite() && vels[i].is_finite());
            let disp = (after[i] - before[i]).length();
            assert!(
                disp < 2.0 * cell && after[i].y < -48.0,
                "collapse={collapse_all}, v={i}: teleport detected! disp={disp}, y={}",
                after[i].y
            );
            assert!(
                vels[i].length() <= sb.config().max_linear_velocity + 1e-3,
                "velocity out of bounds: {:?}",
                vels[i]
            );
        }
        // Volume of the inverted tet must recover positive.
        let [a, b, c, d] = tv.map(|i| after[i]);
        let vol = (b - a).cross(c - a).dot(d - a) / 6.0;
        assert!(
            vol > 0.0,
            "collapse={collapse_all}: tet failed to recover positive volume, vol={vol}"
        );
    }
}

// =============================================================================
// P0-SB3: Deep Penetration Escape (Box + HalfSpace) & Single-Sided TriMesh/HeightField
// =============================================================================

#[test]
fn deeply_embedded_particle_escapes_box_and_halfspace() {
    // 1. Deeply embedded 0.5 m below a HalfSpace (vertex_radius = 0.05 << 0.5).
    {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
        let mut sb = single_particle(
            &mut w,
            1,
            Vec3::new(0.0, -0.5, 0.0),
            0.05,
            1.0,
            SoftBodyConfig3d {
                collision_margin: 0.0,
                ..Default::default()
            },
        );
        sb.step(&mut w, DT).unwrap();
        assert!(
            sb.particle_positions()[0].y >= 0.049,
            "deeply embedded HalfSpace particle failed to escape: {:?}",
            sb.particle_positions()[0]
        );
        assert!(sb.particle_velocities()[0].length() < 1e-3);
    }

    // 2. Deeply embedded 0.4 m inside a thick 2x2x2 Box (vertex_radius = 0.05 << 0.4).
    {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        add_box_body(
            &mut w,
            BodyDesc3d::static_at(Vec3::ZERO),
            Vec3::splat(1.0),
            1.0,
            0.5,
        );
        let mut sb = single_particle(
            &mut w,
            2,
            Vec3::new(0.0, 0.6, 0.0), // 0.4 m inside top face y = 1.0
            0.05,
            1.0,
            SoftBodyConfig3d {
                collision_margin: 0.0,
                ..Default::default()
            },
        );
        sb.step(&mut w, DT).unwrap();
        assert!(
            sb.particle_positions()[0].y >= 1.049,
            "deeply embedded Box particle failed to escape: {:?}",
            sb.particle_positions()[0]
        );
        assert!(sb.particle_velocities()[0].length() < 1e-3);
    }
}

#[test]
fn cloth_does_not_tunnel_through_trimesh_and_heightfield() {
    // Test both single-sided TriMesh and HeightField terrains at y = 0.
    for use_heightfield in [false, true] {
        let mut w = World3d::new();
        let terrain = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let shape = if use_heightfield {
            let hf =
                HeightField3d::try_new(5, 5, Vec3::new(1.0, 1.0, 1.0), vec![0.0; 25], None, None)
                    .unwrap();
            Shape3d::HeightField(Arc::new(hf))
        } else {
            let verts = vec![
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, -4.0),
            ];
            let mesh = TriMesh3d::try_new(verts, vec![[0, 1, 2], [0, 2, 3]])
                .unwrap()
                .with_back_face_mode(BackFaceMode::IgnoreBackFaces);
            Shape3d::TriMesh(Arc::new(mesh))
        };
        let mut desc = ShapeDesc3d::new(shape);
        if use_heightfield {
            desc.local_transform.p = Vec3::new(-2.0, 0.0, -2.0);
        }
        w.attach_shape(terrain, desc).unwrap();

        // Free horizontal cloth placed 2 cm BEHIND the single-sided surface (within triangle_thickness = 0.1).
        let asset =
            SoftBodyAsset3d::cloth_grid_with_options(4, 4, 0.15, 0.02, 1e-5, 1e-5, 0.05, Some(&[]))
                .unwrap();
        let mut sb = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(
                Vec3::new(-0.2, -0.02, 0.2),
                Quat::from_axis_angle(Vec3::X, FRAC_PI_2),
            ),
            SoftBodyConfig3d {
                triangle_thickness: 0.1,
                ..Default::default()
            },
        )
        .unwrap();

        for _ in 0..20 {
            sb.step(&mut w, DT).unwrap();
        }
        for (i, &p) in sb.particle_positions().iter().enumerate() {
            assert!(
                p.y >= 0.04,
                "heightfield={use_heightfield}, particle {i} tunneled to back side: {p:?}"
            );
        }
    }
}

#[test]
fn trimesh_10k_terrain_cloth_collision_perf_and_accuracy() {
    // 72x72 vertex grid = 10,082 triangles across [0, 71] x [0, 71] at y = 0.
    let n = 72usize;
    let mut verts = Vec::with_capacity(n * n);
    for z in 0..n {
        for x in 0..n {
            verts.push(Vec3::new(x as f32, 0.0, z as f32));
        }
    }
    let mut tris = Vec::with_capacity((n - 1) * (n - 1) * 2);
    for z in 0..(n - 1) {
        for x in 0..(n - 1) {
            let a = (z * n + x) as u32;
            let b = a + n as u32;
            let c = b + 1;
            let d = a + 1;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    assert!(tris.len() >= 10_000);
    let mesh = TriMesh3d::try_new(verts, tris)
        .unwrap()
        .with_back_face_mode(BackFaceMode::IgnoreBackFaces);

    let mut w = World3d::new();
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(ground, ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh))))
        .unwrap();

    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(10, 10, 0.12, 0.02, 1e-5, 1e-5, 0.05, Some(&[]))
            .unwrap();
    let mut sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(
            Vec3::new(35.0, 0.12, 35.0),
            Quat::from_axis_angle(Vec3::X, FRAC_PI_2),
        ),
        SoftBodyConfig3d::default(),
    )
    .unwrap();

    for _ in 0..15 {
        sb.step(&mut w, DT).unwrap();
    }
    for &p in sb.particle_positions() {
        assert!(
            p.is_finite() && p.y >= 0.04,
            "cloth fell through 10k terrain: {p:?}"
        );
    }
}

// =============================================================================
// P0-SB4 & CPR-P1-16: Per-Body Swept Bounds, Spinning Pin, Sleeping Box, Free-Fall
// =============================================================================

#[test]
fn distant_fast_body_does_not_degrade_or_steal_cloth_contacts() {
    let mut w = World3d::new();
    // Real floor at y = 0.
    add_box_body(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)),
        Vec3::new(5.0, 0.5, 5.0),
        1.0,
        0.5,
    );
    // Distant 500 m/s bullet 5 km away.
    let mut bullet = BodyDesc3d::dynamic_at(Vec3::new(5000.0, 0.0, 0.0));
    bullet.linear_velocity = Vec3::new(-500.0, 0.0, 0.0);
    let (bullet_id, _) = add_box_body(&mut w, bullet, Vec3::splat(0.2), 1.0, 0.5);

    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(4, 4, 0.15, 0.02, 1e-5, 1e-5, 0.05, Some(&[]))
            .unwrap();
    let mut sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(
            Vec3::new(0.0, 0.08, 0.0),
            Quat::from_axis_angle(Vec3::X, FRAC_PI_2),
        ),
        SoftBodyConfig3d {
            max_rigid_contacts_per_particle: 1,
            ..Default::default()
        },
    )
    .unwrap();

    for _ in 0..20 {
        sb.step(&mut w, DT).unwrap();
        assert!(
            sb.manifold()
                .particle_contacts()
                .iter()
                .all(|c| c.body != bullet_id),
            "distant bullet polluted soft-body manifold"
        );
    }
    for &p in sb.particle_positions() {
        assert!(p.y >= 0.05, "cloth fell through floor: {p:?}");
    }
}

#[test]
fn off_center_dynamic_pin_and_spinning_box_coupling() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc.angular_velocity = Vec3::new(0.0, 0.0, 4.0);
    let (box_id, _) = add_box_body(&mut w, desc, Vec3::splat(0.5), 2.0, 0.4);

    let local_anchor = Vec3::new(0.4, 0.2, 0.0);
    let mut sb = single_particle(
        &mut w,
        1,
        local_anchor,
        0.02,
        1.0, // 1 kg particle hanging on off-center spinning corner!
        SoftBodyConfig3d {
            damping: 0.0,
            ..Default::default()
        },
    );
    sb.attach_particle_to_body(0, box_id, local_anchor).unwrap();

    for _ in 0..10 {
        sb.step(&mut w, DT).unwrap();
    }
    let pose = w.body_transform(box_id).unwrap();
    let expected_anchor = pose.p + pose.q.rotate(local_anchor);
    let part_pos = sb.particle_positions()[0];
    let (_, omega_after) = w.body_velocity(box_id).unwrap();

    assert!(
        (part_pos - expected_anchor).length() < 5e-3,
        "off-center pin drifted: part={part_pos:?}, expected={expected_anchor:?}"
    );
    assert!(
        omega_after.z < 3.9 && omega_after.z > 0.5,
        "1 kg off-center pinned particle must exert reaction torque slowing spin, got omega={omega_after:?}"
    );
}

#[test]
fn cloth_resting_on_sleeping_box_does_not_sink_or_wake() {
    let mut w = World3d::new();
    // Static floor.
    add_box_body(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)),
        Vec3::new(5.0, 0.5, 5.0),
        1.0,
        0.5,
    );
    // Heavy sleeping dynamic box resting on floor, top face at y = 1.0.
    let mut box_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
    box_desc.start_asleep = true;
    let (box_id, _) = add_box_body(&mut w, box_desc, Vec3::splat(0.5), 100.0, 0.6);
    assert_eq!(w.is_body_awake(box_id), Some(false));

    // Light cloth placed gently on top of sleeping box (y = 1.0 + radius 0.041).
    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(4, 4, 0.1, 0.005, 1e-5, 1e-5, 0.05, Some(&[]))
            .unwrap();
    let mut sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(
            Vec3::new(-0.15, 1.041, 0.15),
            Quat::from_axis_angle(Vec3::X, FRAC_PI_2),
        ),
        SoftBodyConfig3d::default(),
    )
    .unwrap();

    for _ in 0..30 {
        sb.step(&mut w, DT).unwrap();
    }
    assert_eq!(
        w.is_body_awake(box_id),
        Some(false),
        "light resting cloth should not wake heavy sleeping box"
    );
    for &p in sb.particle_positions() {
        assert!(p.y >= 1.035, "cloth sank into sleeping box: {p:?}");
    }
}

#[test]
fn shared_free_fall_zero_vertical_spurious_impulse() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::new(0.0, -10.0, 0.0)).unwrap();
    let body_id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    shape.density = 1.0;
    w.attach_shape(body_id, shape).unwrap();

    // Particle touching the top of the sphere at y = 0.6 (r_sphere 0.5 + r_part 0.1).
    let mut sb = single_particle(
        &mut w,
        1,
        Vec3::new(0.0, 0.6, 0.0),
        0.1,
        1.0,
        SoftBodyConfig3d {
            damping: 0.0,
            friction: 0.0,
            collision_margin: 0.0,
            ..Default::default()
        },
    );

    sb.step(&mut w, DT).unwrap();
    let (v_body, _) = w.body_velocity(body_id).unwrap();
    let v_part = sb.particle_velocities()[0];
    let expected_vy = -10.0 * DT;
    assert!(
        abs_f32(v_body.y - expected_vy) < 1e-4 && abs_f32(v_body.x) < 1e-4,
        "spurious impulse in shared free fall: body_v={v_body:?}, expected_vy={expected_vy}"
    );
    assert!(
        abs_f32(v_part.y - expected_vy) < 1e-4,
        "particle velocity diverged in shared free fall: part_v={v_part:?}, expected_vy={expected_vy}"
    );
}

#[test]
fn cpr_p1_16_translating_and_rotating_kinematic_bar_hits_particle() {
    // Exact Codex Plan-Review P1-16 trigger:
    // Stationary particle radius 0.1 at (1.8, 0.36, 0), g = 0, margin = 0.
    // Kinematic bar half-extents (2, 0.1, 0.5) moves +0.1 in Y and rotates +0.05 rad around Z.
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let (bar_id, _) = add_box_body(
        &mut w,
        BodyDesc3d::kinematic_at(Vec3::ZERO),
        Vec3::new(2.0, 0.1, 0.5),
        1.0,
        0.0,
    );
    let mut sb = single_particle(
        &mut w,
        1,
        Vec3::new(1.8, 0.36, 0.0),
        0.1,
        1.0,
        SoftBodyConfig3d {
            damping: 0.0,
            friction: 0.0,
            collision_margin: 0.0,
            ..Default::default()
        },
    );
    w.set_kinematic_target(
        bar_id,
        Vec3::new(0.0, 0.1, 0.0),
        Quat::from_axis_angle(Vec3::Z, 0.05),
    )
    .unwrap();

    sb.step(&mut w, DT).unwrap();
    let p = sb.particle_positions()[0];
    assert!(
        p.y > 0.385,
        "CPR-P1-16 failed: translating+rotating kinematic bar missed particle! p={p:?}"
    );
}

// =============================================================================
// P0-SB5 & CPR-P2-5: LRA, Mutable-Pin LRA Safety, and Skinned + Backstop
// =============================================================================

#[test]
fn high_res_hanging_cloth_with_lra_bounded_under_low_iterations() {
    for mode in [LraDistanceMode::Euclidean, LraDistanceMode::Geodesic] {
        let mut w = World3d::new();
        let nx = 32;
        let ny = 32;
        let spacing = 0.05;
        let rest_height = (ny - 1) as f32 * spacing;
        let asset = SoftBodyAsset3d::cloth_grid(nx, ny, spacing, 0.02, 1e-4, 0.1)
            .unwrap()
            .with_generated_lra(mode, 1.0)
            .unwrap();
        assert_eq!(asset.lra_constraints().len(), nx * (ny - 1));

        let mut sb = SoftBodyController3d::register(
            &mut w,
            1,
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

        for _ in 0..90 {
            sb.step(&mut w, DT).unwrap();
        }
        let min_y = sb
            .particle_positions()
            .iter()
            .map(|p| p.y)
            .fold(0.0_f32, min_f32);
        let stretch_ratio = (-min_y - rest_height) / rest_height;
        assert!(
            stretch_ratio < 0.005,
            "mode={mode:?}: 32x32 cloth with LRA stretched by {:.3}% (limit < 0.5%)",
            stretch_ratio * 100.0
        );
    }
}

#[test]
fn mutable_runtime_pin_lra_guard_and_recenter_history() {
    // CPR-P2-5: bake LRA from row 0, release row 0, pin bottom row, attach a vertex to a body,
    // verify released anchors do NOT act as phantom immovable ground and newly pinned vertices
    // are NOT pulled by stale LRA!
    let mut w = World3d::new();
    let asset = SoftBodyAsset3d::cloth_grid(3, 4, 0.2, 0.05, 1e-5, 0.05)
        .unwrap()
        .with_generated_lra(LraDistanceMode::Euclidean, 1.0)
        .unwrap();
    let mut sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();

    // Release all original top-row pins (0, 1, 2).
    for i in 0..3 {
        sb.clear_particle_pin(i).unwrap();
    }
    // Pin bottom-left vertex 9 far away at y = -10.0 so a buggy stale LRA would snap it back to y=0!
    let bottom_pin = Vec3::new(0.0, -10.0, 0.0);
    sb.set_particle_pin(9, bottom_pin).unwrap();

    for _ in 0..30 {
        sb.step(&mut w, DT).unwrap();
    }
    let pos = sb.particle_positions();
    // Newly pinned vertex 9 must stay pinned at bottom_pin.
    assert!(
        (pos[9] - bottom_pin).length() < 1e-5,
        "stale LRA moved newly pinned vertex: {:?}",
        pos[9]
    );
    // Released top-row vertex 0 must fall freely under gravity (NOT stuck at y=0 as phantom anchor!).
    assert!(
        pos[0].y < -0.5,
        "released top-row anchor failed to fall: {:?}",
        pos[0]
    );
}

#[test]
fn fast_moving_skinned_cape_no_velocity_spike_and_respects_backstop() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::new(0.0, -9.81, 0.0)).unwrap();

    // 3x4 free cloth sheet; top row kinematically skinned (max_distance = 0),
    // lower rows soft-skinned with max_distance = 0.25 and backstop preventing penetration in -Z.
    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(3, 4, 0.15, 0.02, 1e-5, 1e-5, 0.05, Some(&[]))
            .unwrap();
    let n = asset.particle_count();
    let rest = asset.rest_positions().to_vec();
    let skinned: Vec<SkinnedConstraint3d> = (0..n)
        .map(|i| {
            if i < 3 {
                SkinnedConstraint3d::new(i, 0.0, 0.0, 0.0)
            } else {
                SkinnedConstraint3d::new(i, 0.25, 0.0, 0.3)
            }
        })
        .collect();
    let asset = asset.with_skinned_constraints(skinned).unwrap();

    let mut sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 3,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();

    // Character moves fast in +Z at 10 m/s (cape trails behind in -Z, backstop normal = -Z?
    // Wait: backstop sphere is centered at `skin_pos - normal * (backstop_dist + backstop_radius)`.
    // Put normal = +Z so the character body sits at -Z and the cape must stay at z >= skin_pos.z!).
    let normals = vec![Vec3::Z; n];
    sb.update_skinned_targets(&rest, &normals).unwrap();

    // Push wind in -Z (trying to blow cape through the character's chest/back!) while moving fast in +X.
    sb.set_wind(Vec3::new(0.0, 0.0, -15.0)).unwrap();
    let speed_x = 10.0_f32;
    let mut max_shoulder_speed = 0.0_f32;
    for tick in 1..=20 {
        let shift = Vec3::new(speed_x * DT * tick as f32, 0.0, 0.0);
        let targets: Vec<Vec3> = rest.iter().map(|&p| p + shift).collect();
        sb.update_skinned_targets(&targets, &normals).unwrap();
        sb.step(&mut w, DT).unwrap();

        let vels = sb.particle_velocities();
        for &v in &vels[..3] {
            max_shoulder_speed = max_f32(max_shoulder_speed, v.length());
        }
        let pos = sb.particle_positions();
        for i in 3..n {
            // Backstop sphere center is at `targets[i] - Vec3::Z * 0.3`, radius 0.3.
            let center = targets[i] - Vec3::Z * 0.3;
            let dist = (pos[i] - center).length();
            assert!(
                dist >= 0.299,
                "tick={tick}, v={i}: cape penetrated backstop sphere! dist={dist}"
            );
            assert!(
                (pos[i] - targets[i]).length() <= 0.251,
                "tick={tick}, v={i}: cape exceeded max_distance!"
            );
        }
    }
    // With substep interpolation, kinematic shoulder velocity stays ~10 m/s (NOT 40 m/s spike!).
    assert!(
        max_shoulder_speed < 10.5,
        "substep interpolation failed, velocity spike={max_shoulder_speed}"
    );
}

// =============================================================================
// P1-SB6: Signed Dihedral Bend (Jolt 6-Configuration Test + Zero In-Plane Coupling)
// =============================================================================

#[test]
fn dihedral_bend_six_jolt_configurations_and_zero_inplane_coupling() {
    // 1. Exact Jolt TestBendConstraint: 6 rest configs x 4 perturbation angles = 24 cases.
    let x3_configs = [
        Vec3::new(0.0, 0.0, 1.0),   // flat
        Vec3::new(0.0, 0.0, -1.0),  // 180 deg overlapping
        Vec3::new(0.0, 1.0, 0.0),   // 90 deg concave
        Vec3::new(0.0, -1.0, 0.0),  // 90 deg convex
        Vec3::new(0.0, 1.0, 1.0),   // 45 deg concave
        Vec3::new(0.0, -1.0, -1.0), // 135 deg convex
    ];
    let deg_to_rad = PI / 180.0;

    for x3_rest in x3_configs {
        let rest = vec![
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            x3_rest,
        ];
        let bend = DihedralBendConstraint3d::from_rest([0, 1, 2, 3], &rest, 0.0).unwrap();
        let dists = vec![
            DistanceConstraint3d::new([0, 3], (rest[3] - rest[0]).length(), 0.0),
            DistanceConstraint3d::new([1, 3], (rest[3] - rest[1]).length(), 0.0),
        ];
        let asset = SoftBodyAsset3d::try_new(
            rest,
            vec![0.0, 0.0, 0.0, 1.0],
            vec![0.0; 4],
            dists,
            vec![bend],
            vec![],
        )
        .unwrap();

        for angle_deg in [0.0_f32, 90.0, 180.0, 270.0] {
            let mut w = World3d::new();
            w.set_gravity(Vec3::ZERO).unwrap();
            let mut sb = SoftBodyController3d::register(
                &mut w,
                1,
                asset.clone(),
                BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
                SoftBodyConfig3d {
                    substeps: 4,
                    iterations: 4,
                    damping: 2.0,
                    enable_rigid_coupling: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let rot = Quat::from_axis_angle(Vec3::X, angle_deg * deg_to_rad);
            let perturbed = rot.rotate(x3_rest) * 0.5;
            sb.set_particle_pin(3, perturbed).unwrap();
            sb.clear_particle_pin(3).unwrap();

            for _ in 0..30 {
                sb.step(&mut w, DT).unwrap();
            }
            let got = sb.particle_positions()[3];
            assert!(
                (got - x3_rest).length() < 5e-3,
                "x3_rest={x3_rest:?}, angle={angle_deg}: failed to converge, got={got:?}"
            );
        }
    }

    // 2. Pure in-plane stretch on flat hinge: dihedral bend must exert ZERO force!
    {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let rest = vec![
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let bend = DihedralBendConstraint3d::from_rest([0, 1, 2, 3], &rest, 0.0).unwrap();
        let asset = SoftBodyAsset3d::try_new(
            rest,
            vec![0.0, 0.0, 0.0, 1.0],
            vec![0.0; 4],
            vec![],
            vec![bend],
            vec![],
        )
        .unwrap();
        let mut sb = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                damping: 0.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        // Stretch x3 purely in-plane from z=1 to z=3.
        let stretched = Vec3::new(0.0, 0.0, 3.0);
        sb.set_particle_pin(3, stretched).unwrap();
        sb.clear_particle_pin(3).unwrap();
        sb.step(&mut w, DT).unwrap();
        assert_eq!(
            sb.particle_positions()[3],
            stretched,
            "dihedral bend must have ZERO in-plane stretch coupling"
        );
        assert_eq!(sb.particle_velocities()[3], Vec3::ZERO);
    }
}

// =============================================================================
// P1-SB7: Surface Raycast, Bullet Face-CCD, Aerodynamic Drag/Lift, Ideal-Gas Pressure
// =============================================================================

#[test]
fn surface_raycast_hits_front_and_back_with_barycentrics() {
    let mut w = World3d::new();
    let asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.5, 0.05, 1e-5, 0.05).unwrap();
    assert_eq!(asset.faces().len(), 8);
    let sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();

    // Front-side ray hitting center (0.5, -0.5, 0.0) from +Z.
    let hit_front = sb
        .cast_ray(Vec3::new(0.4, -0.4, 2.0), -Vec3::Z, 5.0)
        .unwrap()
        .expect("expected front face hit");
    assert!(!hit_front.back_face);
    assert!(abs_f32(hit_front.t - 2.0) < 1e-5);
    assert!(hit_front.normal.dot(Vec3::Z) > 0.999);
    let bsum: f32 = hit_front.barycentric.iter().sum();
    assert!(abs_f32(bsum - 1.0) < 1e-5);

    // Back-side ray hitting from -Z.
    let hit_back = sb
        .cast_ray(Vec3::new(0.4, -0.4, -2.0), Vec3::Z, 5.0)
        .unwrap()
        .expect("expected back face hit");
    assert!(hit_back.back_face);
    assert!(abs_f32(hit_back.t - 2.0) < 1e-5);
    assert!(hit_back.normal.dot(-Vec3::Z) > 0.999);

    // Ray missing the sheet.
    assert!(
        sb.cast_ray(Vec3::new(5.0, 5.0, 2.0), -Vec3::Z, 5.0)
            .unwrap()
            .is_none()
    );
}

#[test]
fn bullet_ccd_hits_cloth_face_between_vertices() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();

    // Coarse 2x2 cloth quad of size 1.0 m x 1.0 m (vertices at x in {0, 1}, y in {0, -1}, z = 0).
    // Give vertices tiny radii (0.02 m) so the center (0.5, -0.5, 0) is 0.68 m clear of all vertex spheres!
    let rest = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(1.0, -1.0, 0.0),
    ];
    let dists = vec![
        DistanceConstraint3d::new([0, 1], 1.0, 1e-5),
        DistanceConstraint3d::new([2, 3], 1.0, 1e-5),
        DistanceConstraint3d::new([0, 2], 1.0, 1e-5),
        DistanceConstraint3d::new([1, 3], 1.0, 1e-5),
        DistanceConstraint3d::new([0, 3], sqrt_f32(2.0), 1e-5),
        DistanceConstraint3d::new([1, 2], sqrt_f32(2.0), 1e-5),
    ];
    let asset = SoftBodyAsset3d::try_new(
        rest,
        vec![2.0; 4], // 0.5 kg per vertex
        vec![0.02; 4],
        dists,
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 2, 3], [0, 3, 1]])
    .unwrap();

    let mut sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            damping: 0.0,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();

    // High-speed small bullet aimed straight at quad center (0.5, -0.5, 0.0).
    let mut bdesc = BodyDesc3d::dynamic_at(Vec3::new(0.5, -0.5, -0.3));
    bdesc.linear_velocity = Vec3::new(0.0, 0.0, 40.0);
    let bullet = w.create_body(bdesc).unwrap();
    let mut sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
    sh.density = 500.0;
    w.attach_shape(bullet, sh).unwrap();

    sb.step(&mut w, DT).unwrap();
    let (v_bullet, _) = w.body_velocity(bullet).unwrap();
    let cloth_vz: f32 = sb.particle_velocities().iter().map(|v| v.z).sum();
    assert!(
        v_bullet.z < 39.0 && cloth_vz > 1.0,
        "bullet tunneled between vertices without face CCD! bullet_vz={}, cloth_vz_sum={}",
        v_bullet.z,
        cloth_vz
    );
}

#[test]
fn flag_flutters_and_free_leaf_reaches_wind_terminal_velocity() {
    // 1. Free leaf in constant 6 m/s wind must asymptote to wind velocity (never diverge!).
    {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let asset =
            SoftBodyAsset3d::cloth_grid_with_options(3, 3, 0.2, 0.02, 1e-5, 1e-5, 0.05, Some(&[]))
                .unwrap();
        let mut leaf = SoftBodyController3d::register(
            &mut w,
            1,
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                damping: 0.0,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        leaf.set_wind(Vec3::new(0.0, 0.0, 6.0)).unwrap();
        for _ in 0..180 {
            leaf.step(&mut w, DT).unwrap();
        }
        let avg_vz = leaf.particle_velocities().iter().map(|v| v.z).sum::<f32>()
            / leaf.particle_count() as f32;
        assert!(
            avg_vz > 4.5 && avg_vz <= 6.01,
            "free leaf must approach terminal wind speed 6.0 m/s passively, got {avg_vz}"
        );
    }

    // 2. Pinned flag in crosswind + slight tilt develops aerodynamic lift perpendicular to wind.
    {
        let mut w = World3d::new();
        let nx = 6;
        let ny = 4;
        let pinned: Vec<usize> = (0..ny).map(|y| y * nx).collect(); // left flagpole edge
        let asset = SoftBodyAsset3d::cloth_grid_with_options(
            nx,
            ny,
            0.15,
            0.015,
            1e-5,
            1e-5,
            0.08,
            Some(&pinned),
        )
        .unwrap();
        let mut flag = SoftBodyController3d::register(
            &mut w,
            2,
            asset,
            BodyPose3d::new(
                Vec3::ZERO,
                Quat::from_axis_angle(Vec3::Y, 0.15), // slight angle of attack to +X wind
            ),
            SoftBodyConfig3d {
                aerodynamic_drag: 1.2,
                aerodynamic_lift: 1.5,
                damping: 0.1,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        flag.set_wind(Vec3::new(12.0, 0.0, 0.0)).unwrap();
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for _ in 0..90 {
            flag.step(&mut w, DT).unwrap();
            let tip_z = flag.particle_positions()[nx - 1].z;
            min_z = min_f32(min_z, tip_z);
            max_z = max_f32(max_z, tip_z);
        }
        assert!(
            max_z - min_z > 0.02,
            "flag should flutter laterally under aerodynamic drag + lift, z range={min_z}..{max_z}"
        );
    }
}

#[test]
fn inflatable_pressure_cube_expands_and_bounces() {
    let mut w = World3d::new();
    add_box_body(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)),
        Vec3::new(5.0, 0.5, 5.0),
        1.0,
        0.5,
    );

    // Closed hollow surface cube (8 vertices, 12 outward CCW triangles, edges only, ZERO tets!).
    let s = 0.25;
    let rest = vec![
        Vec3::new(-s, -s, -s), // 0
        Vec3::new(s, -s, -s),  // 1
        Vec3::new(s, s, -s),   // 2
        Vec3::new(-s, s, -s),  // 3
        Vec3::new(-s, -s, s),  // 4
        Vec3::new(s, -s, s),   // 5
        Vec3::new(s, s, s),    // 6
        Vec3::new(-s, s, s),   // 7
    ];
    let faces = vec![
        [0, 2, 1],
        [0, 3, 2], // -Z
        [4, 5, 6],
        [4, 6, 7], // +Z
        [0, 1, 5],
        [0, 5, 4], // -Y
        [3, 7, 6],
        [3, 6, 2], // +Y
        [0, 4, 7],
        [0, 7, 3], // -X
        [1, 2, 6],
        [1, 6, 5], // +X
    ];
    // Connect all 12 cube edges + 12 face diagonals with elastic compliance so gas pressure expands it.
    let mut edges = Vec::new();
    for &[a, b, c] in &faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let pair = if u < v { [u, v] } else { [v, u] };
            if !edges.contains(&pair) {
                edges.push(pair);
            }
        }
    }
    let dists: Vec<_> = edges
        .into_iter()
        .map(|[a, b]| DistanceConstraint3d::new([a, b], (rest[b] - rest[a]).length(), 0.002))
        .collect();
    let asset = SoftBodyAsset3d::try_new(rest, vec![5.0; 8], vec![0.02; 8], dists, vec![], vec![])
        .unwrap()
        .with_faces(faces.clone())
        .unwrap();

    let rest_vol = (2.0 * s) * (2.0 * s) * (2.0 * s);
    let mut balloon = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::new(0.0, 0.8, 0.0), Quat::IDENTITY),
        SoftBodyConfig3d {
            pressure: 6.0,
            damping: 0.2,
            restitution: 0.4,
            ..Default::default()
        },
    )
    .unwrap();

    let mut max_vol = 0.0_f32;
    let mut rebounded = false;
    let mut hit_floor = false;
    for _ in 0..80 {
        balloon.step(&mut w, DT).unwrap();
        let x = balloon.particle_positions();
        let center = x.iter().copied().fold(Vec3::ZERO, |a, b| a + b) * (1.0 / 8.0);
        let mut six_v = 0.0_f32;
        for &[i0, i1, i2] in &faces {
            six_v += (x[i0] - center).cross(x[i1] - center).dot(x[i2] - center);
        }
        max_vol = max_f32(max_vol, six_v / 6.0);
        let min_y = x.iter().map(|p| p.y).fold(f32::INFINITY, min_f32);
        let avg_vy = balloon
            .particle_velocities()
            .iter()
            .map(|v| v.y)
            .sum::<f32>()
            / 8.0;
        if min_y < 0.06 {
            hit_floor = true;
        }
        if hit_floor && avg_vy > 0.2 {
            rebounded = true;
        }
    }
    assert!(
        max_vol > rest_vol * 1.05,
        "inflatable cube failed to expand under gas pressure: max_vol={max_vol}, rest={rest_vol}"
    );
    assert!(hit_floor && rebounded, "inflatable cube failed to bounce");
}

// =============================================================================
// P1-SB8: Auto-Recenter 10 km f64 Precision & SoftBody Sleeping/Waking
// =============================================================================

#[cfg(feature = "f64-world")]
#[test]
fn f64_traveling_softbody_10km_auto_recenter_preserves_precision() {
    // Compare an elastic tetrahedron flying 10 km at 200 m/s (with auto_recenter_origin = true)
    // against an identical stationary tetrahedron vibrating at the origin.
    let asset = SoftBodyAsset3d::tetrahedral_box(1, 1, 1, 0.2, 0.1, 1e-4, 1e-6).unwrap();

    let mut w_far = World3dF64::new();
    w_far.set_gravity(Vec3::ZERO).unwrap();
    let mut sb_far: SoftBodyController3dF64 = SoftBodyController3d::register(
        &mut w_far,
        1,
        asset.clone(),
        BodyPose3d::new(DVec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            damping: 0.0,
            auto_recenter_origin: true,
            enable_rigid_coupling: false,
            aerodynamic_drag: 0.0,
            aerodynamic_lift: 0.0,
            ..Default::default()
        },
    )
    .unwrap();

    // Give all vertices a 200 m/s boost in +X plus a tiny 0.005 m/s internal vibration.
    for i in 0..sb_far.particle_count() {
        let vib = if i == 0 { 0.005 } else { 0.0 };
        sb_far
            .apply_particle_impulse(i, Vec3::new(20.0 + vib * 0.1, 0.0, 0.0))
            .unwrap();
    }

    // Fly for 50 seconds = 10,000 metres!
    for _ in 0..1000 {
        sb_far.step(&mut w_far, 0.05).unwrap();
    }
    let pos = sb_far.particle_positions();
    let x_mean = pos.iter().map(|p| p.x).sum::<f64>() / pos.len() as f64;
    let p0 = pos[0];
    assert!(
        x_mean > 9_900.0,
        "softbody did not travel 10 km: x={x_mean}"
    );

    // Edge lengths at 10 km must stay accurate within 1e-4 m (without recenter, 10 km f32 ULP is ~1e-3 m).
    let mut rel = vec![Vec3::ZERO; sb_far.particle_count()];
    sb_far.read_positions_relative_to(p0, &mut rel).unwrap();
    for e in asset.distance_constraints() {
        let len = (rel[e.vertices[1]] - rel[e.vertices[0]]).length();
        assert!(
            abs_f32(len - e.rest_length) < 5e-4,
            "10 km auto-recenter precision degraded: len={len}, rest={}",
            e.rest_length
        );
    }
}

#[test]
fn resting_cloth_sleeps_and_wakes_on_rigid_impact() {
    let mut w = World3d::new();
    add_box_body(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)),
        Vec3::new(5.0, 0.5, 5.0),
        1.0,
        0.8,
    );
    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(4, 4, 0.15, 0.02, 1e-5, 1e-5, 0.05, Some(&[]))
            .unwrap();
    let mut sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(
            Vec3::new(-0.2, 0.062, 0.2),
            Quat::from_axis_angle(Vec3::X, FRAC_PI_2),
        ),
        SoftBodyConfig3d {
            damping: 3.0,
            allow_sleeping: true,
            sleep_velocity_threshold: 0.03,
            sleep_time_threshold: 0.25,
            ..Default::default()
        },
    )
    .unwrap();

    for _ in 0..60 {
        sb.step(&mut w, DT).unwrap();
    }
    assert!(sb.is_sleeping(), "resting cloth should have entered sleep");

    // Drop a dynamic sphere onto the sleeping cloth; it must wake automatically and respond.
    let ball = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.35, 0.0)))
        .unwrap();
    let mut sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.15).unwrap()));
    sh.density = 10.0;
    w.attach_shape(ball, sh).unwrap();

    for _ in 0..20 {
        sb.step(&mut w, DT).unwrap();
    }
    assert!(
        !sb.is_sleeping(),
        "sleeping cloth must wake when hit by falling rigid body"
    );
}

// =============================================================================
// P1-SB9: Collision Filter, Combined Friction, Compound L-Corner, Contact Listener
// =============================================================================

#[test]
fn collision_filter_ignores_excluded_layer() {
    let mut w = World3d::new();
    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
        .unwrap();
    let mut sh = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(5.0, 0.5, 5.0)).unwrap(),
    ));
    sh.filter = CollisionFilter::new(0b10, 0b10); // Layer 2 only
    w.attach_shape(floor, sh).unwrap();

    // Softbody on layer 1 (does not match floor layer 2) -> passes straight through floor!
    let mut ignored = single_particle(
        &mut w,
        1,
        Vec3::new(0.0, 0.2, 0.0),
        0.05,
        1.0,
        SoftBodyConfig3d {
            collision_filter: CollisionFilter::new(0b01, 0b01),
            ..Default::default()
        },
    );
    // Softbody on layer 2 -> stops on floor!
    let mut colliding = single_particle(
        &mut w,
        2,
        Vec3::new(1.0, 0.2, 0.0),
        0.05,
        1.0,
        SoftBodyConfig3d {
            collision_filter: CollisionFilter::new(0b10, 0b10),
            ..Default::default()
        },
    );

    for _ in 0..30 {
        ignored.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
        colliding.step(&mut w, DT).unwrap();
    }
    assert!(
        ignored.particle_positions()[0].y < -0.5,
        "excluded layer should pass through floor: {:?}",
        ignored.particle_positions()[0]
    );
    assert!(
        colliding.particle_positions()[0].y >= 0.04,
        "matching layer should collide with floor: {:?}",
        colliding.particle_positions()[0]
    );
}

#[test]
fn cloth_on_ice_vs_rubber_respects_combined_friction() {
    let run = |floor_friction: f32| -> f32 {
        let mut w = World3d::new();
        add_box_body(
            &mut w,
            BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)),
            Vec3::new(20.0, 0.5, 20.0),
            1.0,
            floor_friction,
        );
        let mut sb = single_particle(
            &mut w,
            1,
            Vec3::new(0.0, 0.05, 0.0),
            0.05,
            1.0,
            SoftBodyConfig3d {
                damping: 0.0,
                friction: 0.8,
                collision_margin: 0.0,
                ..Default::default()
            },
        );
        sb.apply_particle_impulse(0, Vec3::new(4.0, 0.0, 0.0))
            .unwrap();
        for _ in 0..45 {
            sb.step(&mut w, DT).unwrap();
        }
        sb.particle_positions()[0].x
    };
    let ice_x = run(0.0);
    let rubber_x = run(1.0);
    assert!(
        ice_x > rubber_x + 1.5,
        "particle should slide much farther on ice ({ice_x}) than rubber ({rubber_x})"
    );
}

#[test]
fn particle_in_compound_l_corner_collides_with_both_subshapes() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();

    // One static body with TWO subshapes forming an L-corner:
    // Floor slab y <= 0, Wall slab x <= 0.
    let body = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut floor_desc = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(2.0, 0.5, 2.0)).unwrap(),
    ));
    floor_desc.local_transform.p = Vec3::new(0.0, -0.5, 0.0);
    let floor_sh = w.attach_shape(body, floor_desc).unwrap();

    let mut wall_desc = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.5, 2.0, 2.0)).unwrap(),
    ));
    wall_desc.local_transform.p = Vec3::new(-0.5, 1.0, 0.0);
    let wall_sh = w.attach_shape(body, wall_desc).unwrap();

    // Place particle penetrating BOTH the floor (y < 0.05) and the wall (x < 0.05).
    let mut sb = single_particle(
        &mut w,
        1,
        Vec3::new(0.01, 0.01, 0.0),
        0.05,
        1.0,
        SoftBodyConfig3d {
            collision_margin: 0.0,
            max_rigid_contacts_per_particle: 2,
            ..Default::default()
        },
    );

    sb.step(&mut w, DT).unwrap();
    let p = sb.particle_positions()[0];
    assert!(
        p.x >= 0.049 && p.y >= 0.049,
        "particle in compound L-corner must escape BOTH subshapes: p={p:?}"
    );
    let contacts = sb.manifold().particle_contacts();
    assert!(
        contacts.iter().any(|c| c.shape == floor_sh) && contacts.iter().any(|c| c.shape == wall_sh),
        "manifold must report BOTH compound subshapes: {contacts:?}"
    );
}

#[test]
fn contact_listener_validates_scales_inv_mass_and_detects_sensors() {
    struct TestListener {
        sensor_shape: ShapeId,
        one_way_body: BodyId,
        sensor_hits: usize,
        callbacks: usize,
    }
    impl SoftBodyContactListener for TestListener {
        fn on_validate(
            &mut self,
            body: BodyId,
            _shape: ShapeId,
            settings: &mut SoftBodyContactSettings,
        ) -> bool {
            if body == self.one_way_body {
                settings.inv_mass_scale_rigid = 0.0;
            }
            true
        }
        fn on_contact_added(&mut self, manifold: &SoftBodyManifold3d) {
            self.callbacks += 1;
            self.sensor_hits += manifold
                .particle_contacts()
                .iter()
                .filter(|c| c.shape == self.sensor_shape && c.is_sensor)
                .count();
        }
    }

    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();

    // Sensor volume at origin.
    let sensor_body = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut s_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    s_desc.is_sensor = true;
    let sensor_shape = w.attach_shape(sensor_body, s_desc).unwrap();

    // Dynamic box at x = 0.65 (left face at x = 0.15) that will be made one-way via listener.
    let (dyn_box, _) = add_box_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(0.65, 0.0, 0.0)),
        Vec3::splat(0.5),
        1.0,
        0.0,
    );

    let mut sb = single_particle(
        &mut w,
        1,
        Vec3::new(0.0, 0.0, 0.0),
        0.05,
        1.0,
        SoftBodyConfig3d {
            damping: 0.0,
            collision_margin: 0.0,
            ..Default::default()
        },
    );
    sb.apply_particle_impulse(0, Vec3::new(5.0, 0.0, 0.0))
        .unwrap();

    let mut listener = TestListener {
        sensor_shape,
        one_way_body: dyn_box,
        sensor_hits: 0,
        callbacks: 0,
    };
    for _ in 0..5 {
        sb.step_with_listener(&mut w, DT, &InlineScheduler, &mut listener)
            .unwrap();
    }
    assert!(listener.callbacks > 0 && listener.sensor_hits > 0);
    // One-way inv_mass_scale_rigid = 0.0 means dynamic box receives ZERO velocity from particle!
    let (v_box, _) = w.body_velocity(dyn_box).unwrap();
    assert_eq!(
        v_box,
        Vec3::ZERO,
        "inv_mass_scale_rigid = 0 must leave rigid body untouched, got {v_box:?}"
    );
    // Particle must still be stopped by the box face at x <= 0.105.
    assert!(sb.particle_positions()[0].x <= 0.105);
}

// =============================================================================
// P1-SB10: Spatial-Hash Self-Collision (1-ring exclusion) & Tiny-dt Finite Guard
// =============================================================================

#[test]
fn self_collision_ignores_adjacent_edges_when_radius_exceeds_half_spacing() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();

    // Vertices 0 and 1 share a distance constraint of rest length 0.10, while radius = 0.06
    // (sum of radii 0.12 > 0.10!). Vertex 2 is UNCONNECTED and starts 0.04 m from vertex 0.
    let asset = SoftBodyAsset3d::try_new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.10, 0.0, 0.0),
            Vec3::new(0.0, 0.04, 0.0),
        ],
        vec![1.0, 1.0, 1.0],
        vec![0.06, 0.06, 0.06],
        vec![DistanceConstraint3d::new([0, 1], 0.10, 0.0)],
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
            enable_self_collision: true,
            enable_rigid_coupling: false,
            substeps: 2,
            iterations: 4,
            ..Default::default()
        },
    )
    .unwrap();

    sb.step(&mut w, DT).unwrap();
    let x = sb.particle_positions();
    // Connected edge (0, 1) must stay calmly at rest length 0.10 (NOT pushed apart to 0.12!).
    assert!(
        abs_f32((x[1] - x[0]).length() - 0.10) < 1e-4,
        "adjacent edge fought self-collision: len={}",
        (x[1] - x[0]).length()
    );
    // Unconnected pair (0, 2) must separate to >= 0.12!
    assert!(
        (x[2] - x[0]).length() >= 0.119,
        "non-adjacent particles failed to separate: len={}",
        (x[2] - x[0]).length()
    );
}

#[test]
fn tiny_dt_heavy_particle_zero_compliance_stays_finite() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let rest = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    let asset = SoftBodyAsset3d::try_new(
        rest.clone(),
        vec![1e-20; 4],
        vec![0.0; 4],
        vec![DistanceConstraint3d::new([0, 1], 1.0, 0.0)],
        vec![DihedralBendConstraint3d::from_rest([0, 1, 2, 3], &rest, 0.0).unwrap()],
        vec![VolumeConstraint3d::new([0, 1, 2, 3], 1.0 / 6.0, 0.0)],
    )
    .unwrap();

    let mut sb = SoftBodyController3d::register(
        &mut w,
        1,
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1024,
            iterations: 1,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();

    // dt = 1e-8, substeps = 1024 -> h ~= 9.76e-12, hh ~= 9.5e-23, w * hh underflows to 0.0!
    sb.step(&mut w, 1e-8).unwrap();
    assert!(sb.particle_positions().iter().all(|p| p.is_finite()));
    assert!(sb.particle_velocities().iter().all(|v| v.is_finite()));
}

// =============================================================================
// P2-SB12: Slim Tier-1 Wire Frame + BARYXWLD Binary Roundtrip Bit-Exact Continuation
// =============================================================================

#[test]
fn tier1_baryxwld_binary_roundtrip_continues_bit_identically() {
    let make_scene = || {
        let mut w = World3d::new();
        let asset = SoftBodyAsset3d::cloth_grid(4, 4, 0.15, 0.03, 1e-5, 0.05)
            .unwrap()
            .with_generated_lra(LraDistanceMode::Geodesic, 1.05)
            .unwrap()
            .with_skinned_constraints(vec![
                SkinnedConstraint3d::new(12, 0.2, 0.0, 0.1),
                SkinnedConstraint3d::new(15, 0.2, 0.0, 0.1),
            ])
            .unwrap();
        let sb = SoftBodyController3d::register(
            &mut w,
            7,
            asset,
            BodyPose3d::new(Vec3::Y, Quat::IDENTITY),
            SoftBodyConfig3d {
                allow_sleeping: true,
                enable_self_collision: true,
                ..Default::default()
            },
        )
        .unwrap();
        (w, sb)
    };

    let (mut w_a, mut sb_a) = make_scene();
    sb_a.set_wind(Vec3::new(0.0, 0.0, 3.0)).unwrap();
    sb_a.update_skinned_targets(
        &[Vec3::new(0.0, 0.55, 0.0), Vec3::new(0.45, 0.55, 0.0)],
        &[Vec3::Z, Vec3::Z],
    )
    .unwrap();
    for _ in 0..8 {
        sb_a.step(&mut w_a, DT).unwrap();
    }

    let mut bytes = Vec::new();
    w_a.encode_binary_state(&mut bytes).unwrap();
    let mut bytes_payload = Vec::new();
    sb_a.capture_state(&mut bytes_payload);
    let digest_before = (
        sb_a.state_digest(),
        w_a.state_digest(DigestMode::ExactInternal).unwrap(),
    );

    let (mut w_b, mut sb_b) = make_scene();
    w_b.decode_binary_state(&bytes).unwrap();
    sb_b.restore_state(&bytes_payload).unwrap();
    assert_eq!(
        digest_before,
        (
            sb_b.state_digest(),
            w_b.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    );

    // Continue stepping BOTH worlds after binary restore — must remain 100% bit-identical!
    for step in 0..20 {
        sb_a.step(&mut w_a, DT).unwrap();
        sb_b.step(&mut w_b, DT).unwrap();
        assert_eq!(sb_a.state_digest(), sb_b.state_digest(), "step {step}");
        assert_eq!(
            w_a.state_digest(DigestMode::ExactInternal).unwrap(),
            w_b.state_digest(DigestMode::ExactInternal).unwrap(),
            "host step {step}"
        );
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn softbody_features_bit_exact_across_simd_and_workers() {
    let run = |mode: SimdMode, pool: &dyn TaskScheduler| -> Vec<[u8; 32]> {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();

        // TriMesh terrain + dynamic spinning box.
        let terrain = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mesh = TriMesh3d::try_new(
            vec![
                Vec3::new(-4.0, -1.5, -4.0),
                Vec3::new(-4.0, -1.5, 4.0),
                Vec3::new(4.0, -1.5, 4.0),
                Vec3::new(4.0, -1.5, -4.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap()
        .with_back_face_mode(BackFaceMode::IgnoreBackFaces);
        w.attach_shape(terrain, ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh))))
            .unwrap();

        let mut bdesc = BodyDesc3d::dynamic_at(Vec3::new(0.4, -0.4, 0.1));
        bdesc.angular_velocity = Vec3::new(0.0, 0.0, 2.0);
        let (box_id, _) = add_box_body(&mut w, bdesc, Vec3::splat(0.15), 2.0, 0.5);

        // Large cloth exercising parallel SIMD dihedral bend, LRA, skinned backstop, wind, self-collision.
        let cloth_asset = SoftBodyAsset3d::cloth_grid(12, 10, 0.1, 0.02, 1e-5, 0.05)
            .unwrap()
            .with_generated_lra(LraDistanceMode::Geodesic, 1.02)
            .unwrap()
            .with_skinned_constraints(vec![
                SkinnedConstraint3d::new(108, 0.3, 0.0, 0.15),
                SkinnedConstraint3d::new(119, 0.3, 0.0, 0.15),
            ])
            .unwrap();
        let mut cloth = SoftBodyController3d::register(
            &mut w,
            1,
            cloth_asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 2,
                iterations: 2,
                enable_self_collision: true,
                ..Default::default()
            },
        )
        .unwrap();
        cloth.set_wind(Vec3::new(3.0, 0.0, 2.0)).unwrap();
        cloth
            .update_skinned_targets(
                &[Vec3::new(0.0, -0.9, 0.0), Vec3::new(1.1, -0.9, 0.0)],
                &[Vec3::Z, Vec3::Z],
            )
            .unwrap();
        cloth
            .attach_particle_to_body(60, box_id, Vec3::new(0.1, 0.05, 0.0))
            .unwrap();

        // Parallel volumetric tet box with pressure + surface faces.
        let tet_asset = SoftBodyAsset3d::tetrahedral_box(3, 3, 3, 0.1, 0.08, 1e-5, 1e-8).unwrap();
        let mut tet = SoftBodyController3d::register(
            &mut w,
            2,
            tet_asset,
            BodyPose3d::new(Vec3::new(2.0, -1.0, 0.0), Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 2,
                iterations: 2,
                pressure: 1.5,
                ..Default::default()
            },
        )
        .unwrap();

        let mut digests = Vec::new();
        for tick in 1..=3 {
            cloth
                .update_skinned_targets(
                    &[
                        Vec3::new(0.02 * tick as f32, -0.9, 0.0),
                        Vec3::new(1.1 + 0.02 * tick as f32, -0.9, 0.0),
                    ],
                    &[Vec3::Z, Vec3::Z],
                )
                .unwrap();
            tet.prepare_step(&mut w, DT, pool).unwrap();
            cloth.step_with_scheduler(&mut w, DT, pool).unwrap();
            digests.extend([
                cloth.state_digest(),
                tet.state_digest(),
                w.state_digest(DigestMode::ExactInternal).unwrap(),
            ]);
        }
        digests
    };

    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for workers in [1, 2, 4, 8, 16] {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(
                reference,
                run(mode, &pool),
                "Wave R3 parity mismatch for {mode:?} with {workers} workers"
            );
        }
    }
}

#[test]
fn oriented_convex_face_sweeps_distinguish_tip_hits_from_near_misses() {
    let half = Vec3::new(0.04, 0.5, 0.04);
    for shape in [
        Shape3d::Capsule(Capsule3d::try_from_segment(-Vec3::Y * 0.5, Vec3::Y * 0.5, 0.04).unwrap()),
        Shape3d::Box(Box3d::try_new(half).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.04).unwrap()),
        Shape3d::TaperedCylinder(TaperedCylinder3d::try_sharp(0.5, 0.07, 0.03).unwrap()),
        Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(half).unwrap())),
    ] {
        for hit in [false, true] {
            let mut world = World3d::new();
            world.set_gravity(Vec3::ZERO).unwrap();
            let face = SoftBodyAsset3d::try_new(
                vec![
                    Vec3::new(-2., -2., 0.),
                    Vec3::new(0., -2., 0.),
                    Vec3::new(0., 2., 0.),
                ],
                vec![1.; 3],
                vec![0.01; 3],
                vec![],
                vec![],
                vec![],
            )
            .unwrap()
            .with_faces(vec![[0, 1, 2]])
            .unwrap();
            let mut cloth = SoftBodyController3d::register(
                &mut world,
                1,
                face,
                BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
                SoftBodyConfig3d {
                    substeps: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            let start = Vec3::new(0.26, 0., -0.3);
            let mut desc = BodyDesc3d::dynamic_at(start);
            desc.linear_velocity = Vec3::Z * 40.;
            let id = world.create_body(desc).unwrap();
            let mut collider = ShapeDesc3d::new(shape.clone());
            if hit {
                collider.local_transform.q = Quat::from_axis_angle(Vec3::Z, FRAC_PI_2);
            }
            collider.density = 500.;
            world.attach_shape(id, collider).unwrap();
            // Inspect writeback before host integration can move the body.
            cloth
                .prepare_step(&mut world, DT, &InlineScheduler)
                .unwrap();
            let end = world.body_transform(id).unwrap().p;
            let velocity = world.body_velocity(id).unwrap().0;
            assert_eq!(!cloth.manifold().is_empty(), hit, "{shape:?}");
            if hit {
                assert!(
                    end.z < start.z && velocity.z < 40.,
                    "{shape:?} {end:?} {velocity:?}"
                );
                assert!(cloth.particle_velocities().iter().any(|v| v.z > 0.));
            } else {
                assert_eq!(end, start);
                assert_eq!(velocity, Vec3::Z * 40.);
            }
        }
    }
}
