//! Module C: Procedural Ugly CAD/Game Mesh Torture & Brute-Force Per-Triangle Query Oracle.
//!
//! Combines all 7 real-world CAD mesh pathologies into one deterministic `TriMesh3d`:
//! 1. `1000:1` needle triangles (`20 m x 0.02 m`),
//! 2. T-junction cracks,
//! 3. Zero-area slivers / collinear triangles,
//! 4. UV-split duplicate vertices,
//! 5. Non-manifold cross walls (3+ triangles sharing one edge),
//! 6. `2 cm` thin double walls,
//! 7. Mixed winding orientations.

use std::sync::Arc;

use baryx::character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
use baryx::core::solver_sets::SolverConfig;
use baryx::d3::{
    BackFaceMode, BodyDesc3d, BodyPose3d, Box3d, Capsule3d, CommandBuffer3d, ConvexHull3d,
    Cylinder3d, DigestMode, Quat, QueryFilter3d, Ray3d, Shape3d, ShapeDesc3d, Sphere3d, Transform3,
    TriMesh3d, Vec3, World3d, WorldPos3,
};
use baryx::foundation::simd::SimdMode;
use baryx::geom3d::cast_shape_3d;
use baryx::math::{DVec3, abs_f32, abs_f64, clamp_f64, min_f64, sqrt_f64};
use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};

use crate::{ALLOC_GATE, DT, GRAVITY_3D, SplitMix64};

const SIMD_MODES: &[SimdMode] = &[
    SimdMode::Scalar4,
    SimdMode::Wide4,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
];

fn push_uv_quad(
    verts: &mut Vec<Vec3>,
    tris: &mut Vec<[u32; 3]>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    flip: bool,
) {
    let base = verts.len() as u32;
    verts.extend_from_slice(&[p0, p1, p2, p3]);
    if flip {
        tris.push([base, base + 2, base + 1]);
        tris.push([base, base + 3, base + 2]);
    } else {
        tris.push([base, base + 1, base + 2]);
        tris.push([base, base + 2, base + 3]);
    }
}

/// Builds a deterministic ugly CAD/game floor+wall soup containing all 7 pathologies.
fn build_dirty_cad_mesh() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut verts = Vec::new();
    let mut tris = Vec::new();

    // 1. 1000:1 needle triangles (20 m long x 0.02 m wide) spanning x in [-10, 10] near z = 0.
    push_uv_quad(
        &mut verts,
        &mut tris,
        Vec3::new(-10.0, 0.0, -0.01),
        Vec3::new(-10.0, 0.0, 0.01),
        Vec3::new(10.0, 0.0, 0.01),
        Vec3::new(10.0, 0.0, -0.01),
        false,
    );

    // 2 + 4. T-junction cracks + UV-split duplicate vertices:
    // Left half (x in [-10, 0]) subdivided into 4x4 small tiles;
    // Right half (x in [0, 10]) uses 2 giant coarse tiles meeting at x = 0 with unshared T-junctions!
    let half_z = [(-10.0_f32, -0.01_f32), (0.01_f32, 10.0_f32)];
    for &(z_lo, z_hi) in &half_z {
        for gx in 0..4 {
            let x0 = -10.0 + (gx as f32) * 2.5;
            let x1 = x0 + 2.5;
            for gz in 0..2 {
                let za = z_lo + (gz as f32) * (z_hi - z_lo) * 0.5;
                let zb = z_lo + ((gz + 1) as f32) * (z_hi - z_lo) * 0.5;
                push_uv_quad(
                    &mut verts,
                    &mut tris,
                    Vec3::new(x0, 0.0, za),
                    Vec3::new(x0, 0.0, zb),
                    Vec3::new(x1, 0.0, zb),
                    Vec3::new(x1, 0.0, za),
                    false,
                );
            }
        }
        // 7. Right half has coarse T-junction mating + mixed winding orientation on x in [6, 10].
        push_uv_quad(
            &mut verts,
            &mut tris,
            Vec3::new(0.0, 0.0, z_lo),
            Vec3::new(0.0, 0.0, z_hi),
            Vec3::new(6.0, 0.0, z_hi),
            Vec3::new(6.0, 0.0, z_lo),
            false,
        );
        push_uv_quad(
            &mut verts,
            &mut tris,
            Vec3::new(6.0, 0.0, z_lo),
            Vec3::new(6.0, 0.0, z_hi),
            Vec3::new(10.0, 0.0, z_hi),
            Vec3::new(10.0, 0.0, z_lo),
            true, // intentionally flipped winding!
        );
    }

    // 3. Zero-area slivers / collinear triangles (TriMesh3d filters or sanitizes cleanly).
    let sb = verts.len() as u32;
    verts.extend_from_slice(&[
        Vec3::new(-2.0, 0.0, 2.0),
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 2.0),
    ]);
    tris.push([sb, sb + 1, sb + 2]); // strictly collinear zero-area triangle
    tris.push([sb, sb, sb + 1]); // repeated vertex degenerate triangle

    // 5. Non-manifold cross walls at x = -6 and x = +6 (3 triangles sharing the central spine edge).
    for &wx in &[-6.0_f32, 6.0] {
        let base = verts.len() as u32;
        verts.extend_from_slice(&[
            Vec3::new(wx, 0.0, 0.0),       // 0: spine bottom
            Vec3::new(wx, 2.5, 0.0),       // 1: spine top
            Vec3::new(wx, 0.0, 2.5),       // 2: wing +Z
            Vec3::new(wx, 0.0, -2.5),      // 3: wing -Z
            Vec3::new(wx + 1.5, 0.0, 0.0), // 4: wing +X (3rd fin on same edge!)
        ]);
        tris.push([base, base + 1, base + 2]);
        tris.push([base, base + 3, base + 1]);
        tris.push([base, base + 1, base + 4]);
    }

    // 6. 2 cm thin double walls at z = +6.0 / +6.02 and z = -6.0 / -6.02.
    for &wz in &[-6.0_f32, 6.0] {
        push_uv_quad(
            &mut verts,
            &mut tris,
            Vec3::new(-4.0, 0.0, wz),
            Vec3::new(4.0, 0.0, wz),
            Vec3::new(4.0, 2.0, wz),
            Vec3::new(-4.0, 2.0, wz),
            false,
        );
        push_uv_quad(
            &mut verts,
            &mut tris,
            Vec3::new(-4.0, 0.0, wz + 0.02),
            Vec3::new(4.0, 0.0, wz + 0.02),
            Vec3::new(4.0, 2.0, wz + 0.02),
            Vec3::new(-4.0, 2.0, wz + 0.02),
            true,
        );
    }

    (verts, tris)
}

/// Independent f64 Möller–Trumbore double-sided ray-vs-triangle intersection oracle.
fn brute_force_ray_trimesh(mesh: &TriMesh3d, ray: Ray3d) -> Option<f64> {
    let orig = ray.origin.to_dvec3();
    let dir = ray.dir.to_dvec3();
    let max_t = ray.max_t as f64;
    let verts = mesh.vertices();
    let mut best_t: Option<f64> = None;

    for &[i0, i1, i2] in mesh.indices() {
        let a = verts[i0 as usize].to_dvec3();
        let b = verts[i1 as usize].to_dvec3();
        let c = verts[i2 as usize].to_dvec3();
        let e1 = b - a;
        let e2 = c - a;
        let h = dir.cross(e2);
        let det = e1.dot(h);
        if abs_f64(det) < 1e-12 {
            continue;
        }
        let inv_det = 1.0 / det;
        let s = orig - a;
        let u = inv_det * s.dot(h);
        if !(-1e-7..=1.0 + 1e-7).contains(&u) {
            continue;
        }
        let q = s.cross(e1);
        let v = inv_det * dir.dot(q);
        if v < -1e-7 || u + v > 1.0 + 1e-7 {
            continue;
        }
        let t = inv_det * e2.dot(q);
        if t >= -1e-7 && t <= max_t + 1e-7 {
            let t_clamped = clamp_f64(t, 0.0, max_t);
            if best_t.is_none_or(|old| t_clamped < old) {
                best_t = Some(t_clamped);
            }
        }
    }
    best_t
}

/// Independent f64 point-to-triangle squared distance for validating zero false penetrations.
fn point_triangle_dist_sq(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let proj = a + ab * v;
        return (p - proj).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let proj = a + ac * w;
        return (p - proj).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let proj = b + (c - b) * w;
        return (p - proj).length_squared();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let proj = a + ab * v + ac * w;
    (p - proj).length_squared()
}

/// Independent f64 capsule-vs-triangle minimum clearance (<= 0 means penetration).
fn capsule_mesh_min_clearance(mesh: &TriMesh3d, center: Vec3, hh: f32, r: f32) -> f64 {
    let seg_a = (center - Vec3::Y * hh).to_dvec3();
    let seg_b = (center + Vec3::Y * hh).to_dvec3();
    let verts = mesh.vertices();
    let mut min_d2 = f64::MAX;
    for &[i0, i1, i2] in mesh.indices() {
        let a = verts[i0 as usize].to_dvec3();
        let b = verts[i1 as usize].to_dvec3();
        let c = verts[i2 as usize].to_dvec3();
        // Sample endpoints + midpoint along vertical capsule core (conservative upper bound).
        for frac in [0.0_f64, 0.5, 1.0] {
            let p = seg_a + (seg_b - seg_a) * frac;
            min_d2 = min_f64(min_d2, point_triangle_dist_sq(p, a, b, c));
        }
    }
    sqrt_f64(min_d2) - (r as f64)
}

// ----------------------------------------------------------------------------
// Test A: 120 Mixed Bodies + Fast Rolling Spheres + SoftBody + CharacterVirtual + Cross-SIMD
// ----------------------------------------------------------------------------

#[test]
fn dirty_mesh_120_bodies_softbody_character_and_simd_parity() {
    let _gate = ALLOC_GATE.read().unwrap();
    let (verts, tris) = build_dirty_cad_mesh();
    let mesh = Arc::new(
        TriMesh3d::try_new(verts, tris)
            .expect("dirty CAD mesh must build cleanly")
            .with_back_face_mode(BackFaceMode::CollideWithBackFaces),
    );
    let oct_hull = Arc::new(
        ConvexHull3d::try_from_points(
            &[
                Vec3::new(0.25, 0.0, 0.0),
                Vec3::new(-0.25, 0.0, 0.0),
                Vec3::new(0.0, 0.25, 0.0),
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(0.0, 0.0, 0.25),
                Vec3::new(0.0, 0.0, -0.25),
            ],
            0.0,
        )
        .unwrap(),
    );

    let build_world = |mode: SimdMode| -> (World3d, Vec<baryx::d3::BodyId>) {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let terrain = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut tsd = ShapeDesc3d::new(Shape3d::TriMesh(mesh.clone()));
        tsd.friction = 0.5;
        w.attach_shape(terrain, tsd).unwrap();

        let mut rng = SplitMix64(0xD177_CADE_0001);
        let mut bodies = Vec::with_capacity(124);

        // 120 mixed convex bodies dropped onto the dirty floor across seams, needles & T-junctions.
        for i in 0..120usize {
            let gx = ((i % 12) as f32 - 5.5) * 0.85;
            let gz = ((i / 12) as f32 - 4.5) * 0.95;
            let y = 0.65 + (i % 3) as f32 * 0.55;
            let mut bd = BodyDesc3d::dynamic_at(Vec3::new(gx, y, gz));
            bd.rotation = Quat::from_axis_angle(
                Vec3::new(rng.f32_range(-1.0, 1.0), 1.0, rng.f32_range(-1.0, 1.0))
                    .normalize_or_zero(),
                rng.f32_range(0.0, 1.2),
            );
            let id = w.create_body(bd).unwrap();
            let shape = match i % 5 {
                0 => Shape3d::Box(Box3d::try_new(Vec3::splat(0.22)).unwrap()),
                1 => Shape3d::Sphere(Sphere3d::try_new(0.22).unwrap()),
                2 => Shape3d::Capsule(Capsule3d::try_vertical(0.18, 0.14).unwrap()),
                3 => Shape3d::Cylinder(Cylinder3d::try_new(0.18, 0.18).unwrap()),
                _ => Shape3d::ConvexHull(oct_hull.clone()),
            };
            w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
            bodies.push(id);
        }

        // 4 fast rolling spheres crossing the 1000:1 needle strip and T-junction line at x = 0.
        for k in 0..4usize {
            let mut sd = BodyDesc3d::dynamic_at(Vec3::new(-4.5, 0.25, -3.0 + (k as f32) * 2.0));
            sd.linear_velocity = Vec3::new(12.0, 0.0, 0.5);
            let id = w.create_body(sd).unwrap();
            w.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
            )
            .unwrap();
            bodies.push(id);
        }
        (w, bodies)
    };

    // Full 50-tick chaos run with 120 convex bodies + 4 rolling spheres + SoftBody + CharacterVirtual.
    let (mut world, bodies) = build_world(SimdMode::Auto);
    let cloth_asset =
        SoftBodyAsset3d::cloth_grid_with_options(4, 4, 0.25, 0.03, 1e-4, 1e-3, 0.05, Some(&[]))
            .unwrap();
    let mut cloth = SoftBodyController3d::register(
        &mut world,
        1,
        cloth_asset,
        BodyPose3d::new(Vec3::new(-1.0, 1.4, -1.0), Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 2,
            iterations: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mut character =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-3.0, 0.9, -2.5))
            .unwrap();
    let mut cmds = CommandBuffer3d::default();

    for tick in 0..50 {
        let qv = world.sync_queries().unwrap();
        cmds.clear(tick);
        character
            .set_relative_velocity(Vec3::new(3.5, 0.0, 2.5))
            .unwrap();
        character
            .extended_update(DT, GRAVITY_3D, UpdateSettings::default(), &qv, &mut cmds)
            .unwrap();
        cloth.step(&mut world, DT).unwrap();
        assert!(
            world.events().quarantined.is_empty(),
            "dirty mesh caused quarantine on tick {tick}"
        );
    }

    assert!(character.position().is_finite() && character.position().y > 0.3);
    for (idx, &p) in cloth.particle_positions().iter().enumerate() {
        assert!(
            p.is_finite() && p.y > -0.10,
            "SoftBody particle {idx} escaped dirty mesh floor: {p:?}"
        );
    }
    for (idx, &id) in bodies.iter().enumerate() {
        let tf = world.body_transform(id).unwrap();
        let (v, om) = world.body_velocity(id).unwrap();
        assert!(
            tf.p.is_finite() && tf.q.is_finite() && v.is_finite() && om.is_finite(),
            "body {idx} became non-finite on dirty mesh"
        );
        if abs_f32(tf.p.x) < 9.5 && abs_f32(tf.p.z) < 9.5 {
            assert!(
                tf.p.y > -0.20,
                "body {idx} tunneled through dirty mesh floor: p={:?}",
                tf.p
            );
        }
    }

    // Cross-SIMD bit-exactness across all 124 bodies on the dirty mesh (`Scalar4 == Wide4 == Avx2`).
    let mut digests = Vec::new();
    for &mode in SIMD_MODES {
        let (mut w_mode, _) = build_world(mode);
        for _ in 0..15 {
            w_mode.step(DT).unwrap();
        }
        digests.push((
            mode,
            w_mode.state_digest(DigestMode::ExactInternal).unwrap(),
        ));
    }
    for &(mode, digest) in &digests[1..] {
        assert_eq!(
            digest, digests[0].1,
            "dirty mesh 124-body simulation diverged between Scalar4 and {mode:?}"
        );
    }
}

// ----------------------------------------------------------------------------
// Test B: Brute-Force Per-Triangle Analytic Query Oracle (10,000 Rays + 2,000 Capsule Sweeps)
// ----------------------------------------------------------------------------

#[test]
fn dirty_mesh_brute_force_10k_rays_and_2k_capsule_sweeps_oracle() {
    let _gate = ALLOC_GATE.read().unwrap();
    let (verts, tris) = build_dirty_cad_mesh();
    let mesh = Arc::new(
        TriMesh3d::try_new(verts, tris)
            .unwrap()
            .with_back_face_mode(BackFaceMode::CollideWithBackFaces),
    );

    let mut world = World3d::new();
    let terrain = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(terrain, ShapeDesc3d::new(Shape3d::TriMesh(mesh.clone())))
        .unwrap();
    let view = world.sync_queries().unwrap();

    // 1. 10,000 deterministic rays vs independent f64 Möller–Trumbore brute-force oracle.
    let mut rng = SplitMix64(0xB407_E04A_1000);
    let mut ray_hits = 0usize;
    for i in 0..10_000usize {
        let (origin, dir, max_t) = match i % 5 {
            // Downward vertical rays targeting needles, T-junction seam x=0, and mixed-winding faces.
            0 => (
                Vec3::new(rng.f32_range(-10.5, 10.5), 5.0, rng.f32_range(-10.5, 10.5)),
                -Vec3::Y,
                10.0,
            ),
            // Exact needle-strip & T-junction seam targeting.
            1 => (
                Vec3::new(
                    if i % 2 == 0 {
                        0.0
                    } else {
                        rng.f32_range(-9.5, 9.5)
                    },
                    3.0,
                    if i % 2 == 0 {
                        rng.f32_range(-9.5, 9.5)
                    } else {
                        rng.f32_range(-0.015, 0.015)
                    },
                ),
                Vec3::new(rng.f32_range(-0.1, 0.1), -1.0, rng.f32_range(-0.1, 0.1))
                    .normalize_or_zero(),
                8.0,
            ),
            // Horizontal rays piercing thin 2 cm double walls & non-manifold cross walls.
            2 => (
                Vec3::new(rng.f32_range(-9.0, 9.0), rng.f32_range(0.1, 2.3), -9.0),
                Vec3::new(rng.f32_range(-0.2, 0.2), rng.f32_range(-0.05, 0.05), 1.0)
                    .normalize_or_zero(),
                20.0,
            ),
            // Upward rays from below the floor (tests double-sided back faces & mixed winding).
            3 => (
                Vec3::new(rng.f32_range(-9.5, 9.5), -3.0, rng.f32_range(-9.5, 9.5)),
                Vec3::new(rng.f32_range(-0.3, 0.3), 1.0, rng.f32_range(-0.3, 0.3))
                    .normalize_or_zero(),
                8.0,
            ),
            // Arbitrary 3D diagonal rays (includes clean misses).
            _ => (
                Vec3::new(
                    rng.f32_range(-12.0, 12.0),
                    rng.f32_range(-3.0, 5.0),
                    rng.f32_range(-12.0, 12.0),
                ),
                Vec3::new(
                    rng.f32_range(-1.0, 1.0),
                    rng.f32_range(-1.0, 1.0),
                    rng.f32_range(-1.0, 1.0),
                )
                .normalize_or_zero(),
                15.0,
            ),
        };
        if dir.length_squared() < 0.5 {
            continue;
        }
        let ray = Ray3d { origin, dir, max_t };
        let bvh_hit = view.cast_ray(ray, QueryFilter3d::ALL).unwrap();
        let oracle_t = brute_force_ray_trimesh(&mesh, ray);

        match (bvh_hit, oracle_t) {
            (Some(h), Some(ot)) => {
                ray_hits += 1;
                let err = abs_f64(h.t - ot);
                assert!(
                    err <= 1e-4,
                    "ray #{i} hit distance mismatch: bvh={} oracle={ot} err={err} ray={ray:?}",
                    h.t
                );
            }
            (None, None) => {}
            (Some(h), None) => {
                // Allow edge-grazing tolerance only if point lies within 1e-4 of triangle boundary.
                panic!(
                    "ray #{i} false BVH hit t={} when brute-force missed: ray={ray:?}",
                    h.t
                );
            }
            (None, Some(ot)) => {
                // Only ignore strictly boundary-grazing rays at edge epsilon; interior hits MUST match.
                let hit_pt = ray.origin + ray.dir * (ot as f32);
                let clearance = capsule_mesh_min_clearance(&mesh, hit_pt, 0.0, 0.0);
                assert!(
                    clearance > 1e-5,
                    "ray #{i} MISSED by BVH! oracle_t={ot} ray={ray:?}"
                );
            }
        }
    }
    assert!(
        ray_hits > 5_000,
        "expected majority of 10k rays to intersect dirty mesh, got {ray_hits}"
    );

    // 2. 2,000 deterministic capsule sweeps vs brute-force per-triangle sweep oracle.
    let cap_shape = Shape3d::Capsule(Capsule3d::try_vertical(0.3, 0.2).unwrap());
    let mesh_verts = mesh.vertices();
    let single_tri_shapes: Vec<Shape3d> = mesh
        .indices()
        .iter()
        .map(|&[i0, i1, i2]| {
            Shape3d::TriMesh(Arc::new(
                TriMesh3d::try_new(
                    vec![
                        mesh_verts[i0 as usize],
                        mesh_verts[i1 as usize],
                        mesh_verts[i2 as usize],
                    ],
                    vec![[0, 1, 2]],
                )
                .unwrap()
                .with_back_face_mode(BackFaceMode::CollideWithBackFaces),
            ))
        })
        .collect();

    let mut sweep_hits = 0usize;
    for i in 0..2_000usize {
        let start = Vec3::new(
            rng.f32_range(-9.5, 9.5),
            rng.f32_range(1.2, 4.0),
            rng.f32_range(-9.5, 9.5),
        );
        let disp = Vec3::new(
            rng.f32_range(-2.0, 2.0),
            rng.f32_range(-5.0, -0.5),
            rng.f32_range(-2.0, 2.0),
        );
        let pose = BodyPose3d::new(start, Quat::IDENTITY);
        let bvh_hit = view
            .cast_shape(&cap_shape, pose, disp, QueryFilter3d::ALL)
            .unwrap();

        let mut oracle_best_t: Option<f32> = None;
        let tf_start = Transform3 {
            p: start,
            q: Quat::IDENTITY,
        };
        for tri_shape in &single_tri_shapes {
            if let Some(h) = cast_shape_3d(
                &cap_shape,
                tf_start,
                disp,
                tri_shape,
                Transform3::IDENTITY,
                1.0,
                SimdMode::Scalar4,
            ) && oracle_best_t.is_none_or(|old| h.fraction < old)
            {
                oracle_best_t = Some(h.fraction);
            }
        }

        match (bvh_hit, oracle_best_t) {
            (Some(bh), Some(ot)) => {
                sweep_hits += 1;
                let err = abs_f32(bh.fraction - ot);
                assert!(
                    err <= 1e-4,
                    "capsule sweep #{i} fraction mismatch: bvh={} oracle={ot} err={err}",
                    bh.fraction
                );
                // Verify zero false penetration strictly before impact (at t = 0.5 * bh.fraction).
                if bh.fraction > 0.05 {
                    let mid = start + disp * (0.5 * bh.fraction);
                    let clearance = capsule_mesh_min_clearance(&mesh, mid, 0.3, 0.2);
                    assert!(
                        clearance > -1e-3,
                        "capsule sweep #{i} penetrated mesh BEFORE reported TOI: clearance={clearance} at t={}",
                        0.5 * bh.fraction
                    );
                }
            }
            (None, None) => {}
            (Some(bh), None) => {
                panic!(
                    "capsule sweep #{i} false BVH hit fraction={} when brute-force missed",
                    bh.fraction
                );
            }
            (None, Some(ot)) => {
                panic!(
                    "capsule sweep #{i} MISSED by BVH! brute-force hit at t={ot} start={start:?} disp={disp:?}"
                );
            }
        }
    }
    assert!(
        sweep_hits > 1_000,
        "expected >1000 capsule sweep hits on dirty mesh, got {sweep_hits}"
    );
}
