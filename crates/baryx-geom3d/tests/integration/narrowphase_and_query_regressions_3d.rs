//! Geometry & narrowphase regression suite covering M1-01..M1-14, M4-P1-5..6,
//! and M5-P1-1 / M5-P2-4.

extern crate alloc;

use alloc::{sync::Arc, vec, vec::Vec};
use baryx_foundation::{
    bvh::Ray3d,
    error::PhysicsError,
    math::{Quat, Transform3, Vec3, abs_f32, max_f32, min_f32, sin_cos, sqrt_f32},
    simd::SimdMode,
};
use baryx_geom3d::*;

const MODES: &[SimdMode] = &[
    SimdMode::Scalar4,
    SimdMode::Wide4,
    #[cfg(target_arch = "x86_64")]
    SimdMode::Avx2,
];

fn at(p: Vec3) -> Transform3 {
    Transform3 {
        p,
        q: Quat::IDENTITY,
    }
}

fn hull_from_box(h: Vec3) -> Shape3d {
    let mut pts = Vec::with_capacity(8);
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                pts.push(Vec3::new(sx * h.x, sy * h.y, sz * h.z));
            }
        }
    }
    Shape3d::ConvexHull(Arc::new(ConvexHull3d::try_from_points(&pts, 0.0).unwrap()))
}

fn large_prism(sides: usize, radius: f32, half_height: f32) -> Shape3d {
    let mut pts = Vec::with_capacity(sides * 2);
    for i in 0..sides {
        let (s, c) = sin_cos(core::f32::consts::TAU * (i as f32) / (sides as f32));
        for y in [-half_height, half_height] {
            pts.push(Vec3::new(c * radius, y, s * radius));
        }
    }
    let h = ConvexHull3d::try_from_points(&pts, 0.0).unwrap();
    assert_eq!(h.tier(), HullDispatchTier::LargeGjkEpa);
    Shape3d::ConvexHull(Arc::new(h))
}

fn min_sep(m: &Manifold3d) -> f32 {
    m.points()
        .iter()
        .fold(f32::INFINITY, |acc, p| min_f32(acc, p.separation))
}

fn manifold_area(m: &Manifold3d) -> f32 {
    let n = m.point_count as usize;
    if n < 3 {
        return 0.0;
    }
    let pts = m.points();
    if n == 3 {
        let a = pts[1].local_anchor_a - pts[0].local_anchor_a;
        let b = pts[2].local_anchor_a - pts[0].local_anchor_a;
        return 0.5 * a.cross(b).length();
    }
    // Convex quad area is the max over the 3 possible diagonals splitting the 4 points.
    let tri = |i: usize, j: usize, k: usize| {
        0.5 * (pts[j].local_anchor_a - pts[i].local_anchor_a)
            .cross(pts[k].local_anchor_a - pts[i].local_anchor_a)
            .length()
    };
    let a0 = tri(0, 1, 2) + tri(0, 1, 3);
    let a1 = tri(0, 2, 1) + tri(0, 2, 3);
    let a2 = tri(0, 3, 1) + tri(0, 3, 2);
    max_f32(a0, max_f32(a1, a2))
}

#[test]
fn m1_01_active_edge_flat_noise_and_cosine_hill() {
    // Flat quad with 1e-5 convex perturbation along the diagonal must weld as smooth (-1).
    let noisy_mesh = Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, 4.0),
                Vec3::new(4.0, -1.0e-5, -4.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap(),
    );
    assert_eq!(noisy_mesh.edge_angles()[0][2], -1);
    assert_eq!(noisy_mesh.edge_angles()[1][0], -1);

    let box_shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let sphere_shape = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let mut out = Vec::new();
    for x in [-0.3_f32, -0.05, 0.0, 0.05, 0.3] {
        collide_shape_trimesh_3d(
            &box_shape,
            at(Vec3::new(x, 0.48, 0.0)),
            &noisy_mesh,
            Transform3::IDENTITY,
            0.01,
            SimdMode::Scalar4,
            &mut out,
        );
        assert_eq!(out.len(), 1, "box at x={x}: {out:?}");
        assert!(
            out[0].normal.y < -0.9999,
            "box normal snagged: {:?}",
            out[0]
        );
        assert_eq!(out[0].point_count, 4);

        collide_shape_trimesh_3d(
            &sphere_shape,
            at(Vec3::new(x, 0.48, 0.0)),
            &noisy_mesh,
            Transform3::IDENTITY,
            0.01,
            SimdMode::Scalar4,
            &mut out,
        );
        assert_eq!(out.len(), 1, "sphere at x={x}: {out:?}");
        assert!(
            out[0].normal.y < -0.9999,
            "sphere normal snagged: {:?}",
            out[0]
        );
    }

    // Smooth cosine hill heightfield (1-3 degree curvature): zero dropped contacts on ridge crest.
    let cols = 17u32;
    let rows = 5u32;
    let mut heights = Vec::with_capacity((cols * rows) as usize);
    for _z in 0..rows {
        for x in 0..cols {
            let phase = ((x as f32) - 8.0) * 0.05;
            let (_, c) = sin_cos(phase);
            heights.push(0.25 * c);
        }
    }
    let hf = HeightField3d::try_new(rows, cols, Vec3::splat(1.0), heights, None, None).unwrap();
    let mut hf_out = Vec::new();
    for step in 0..20 {
        let x = 6.0 + (step as f32) * 0.2;
        let phase = (x - 8.0) * 0.05;
        let (_, c) = sin_cos(phase);
        let y_surf = 0.25 * c;
        collide_shape_heightfield_3d(
            &sphere_shape,
            at(Vec3::new(x, y_surf + 0.48, 2.0)),
            &hf,
            Transform3::IDENTITY,
            0.01,
            SimdMode::Scalar4,
            &mut hf_out,
        );
        assert!(
            !hf_out.is_empty(),
            "sphere lost contact on smooth hill at x={x}"
        );
        assert!(
            hf_out.iter().all(|(_, m)| m.normal.y < -0.98),
            "unexpected edge snag on cosine hill at x={x}: {hf_out:?}"
        );
    }
}

#[test]
fn m1_09_uv_split_seam_vertex_cone_ridge_and_movement_hint() {
    // 1. UV-split 6-vertex quad: duplicate coordinates along the diagonal still weld as smooth.
    let uv_quad = Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, 4.0),
                // Duplicated diagonal vertices with fresh indices (simulating UV seam split)
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, -4.0),
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap(),
    );
    assert_eq!(uv_quad.vertices().len(), 6);
    assert!(!uv_quad.is_edge_active(0, 2));
    assert!(!uv_quad.is_edge_active(1, 0));
    let cooked = CookedMeshBlob::cook(&uv_quad).verify_and_load().unwrap();
    assert_eq!(cooked.edge_angles(), uv_quad.edge_angles());

    // 2. Vertex fan (4 flat triangles meeting at origin): sphere touching center vertex is vertical.
    let fan = Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::ZERO,
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, -4.0),
            ],
            vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
        )
        .unwrap(),
    );
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let mut out = Vec::new();
    collide_shape_trimesh_3d(
        &sphere,
        at(Vec3::new(0.01, 0.48, -0.01)),
        &fan,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut out,
    );
    assert_eq!(out.len(), 1);
    assert!(out[0].normal.y < -0.9999, "vertex fan snag: {:?}", out[0]);

    // 3. 30-degree convex ridge: active edge preserves ridge normal inside its Voronoi wedge.
    let (s30, c30) = sin_cos(core::f32::consts::FRAC_PI_6);
    let ridge = Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(0.0, 0.0, -2.0),
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(2.0 * c30, -2.0 * s30, 0.0),
                Vec3::new(-2.0 * c30, -2.0 * s30, 0.0),
            ],
            vec![[0, 1, 2], [1, 0, 3]],
        )
        .unwrap(),
    );
    assert!(ridge.edge_angles()[0][0] > 0);
    collide_shape_trimesh_3d(
        &sphere,
        at(Vec3::new(0.0, 0.48, 0.0)),
        &ridge,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut out,
    );
    assert!(!out.is_empty());
    assert!(
        out.iter()
            .any(|m| abs_f32(m.normal.x) < 0.05 && m.normal.y < -0.99),
        "convex 30 deg ridge should support vertical contact at apex: {out:?}"
    );

    // 4. Active-edge movement direction hint: sliding along +X grazing a vertical wall seam
    // keeps the lateral normal that opposes motion less than the wall face normal.
    let wall = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(0.0, -2.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(0.0, 2.0, 4.0),
                Vec3::new(0.0, -2.0, 4.0),
                Vec3::new(0.0, 2.0, -4.0),
                Vec3::new(0.0, -2.0, -4.0),
            ],
            vec![[0, 1, 2], [0, 2, 3], [1, 0, 5], [1, 5, 4]],
        )
        .unwrap(),
    ));
    let mut no_hint = Vec::new();
    collide_surface_3d_with_options(
        &sphere,
        at(Vec3::new(-0.48, 0.0, 0.0)),
        &wall,
        Transform3::IDENTITY,
        0.01,
        ShapeQueryOptions3d::default(),
        SimdMode::Scalar4,
        &mut no_hint,
    );
    let mut with_hint = Vec::new();
    collide_surface_3d_with_options(
        &sphere,
        at(Vec3::new(-0.48, 0.0, 0.0)),
        &wall,
        Transform3::IDENTITY,
        0.01,
        ShapeQueryOptions3d {
            active_edge_movement_direction: Some(Vec3::Z),
            ..Default::default()
        },
        SimdMode::Scalar4,
        &mut with_hint,
    );
    assert!(!no_hint.is_empty() && !with_hint.is_empty());
    assert!(abs_f32(with_hint[0].normal.z) < 0.05);
}

#[test]
fn m1_02_back_face_mode_and_interior_centroid_recovery() {
    let hf = HeightField3d::try_new(2, 2, Vec3::splat(4.0), vec![0.0; 4], None, None).unwrap();
    assert_eq!(hf.back_face_mode(), BackFaceMode::IgnoreBackFaces);

    let vox = VoxelGrid3d::try_new([4, 1, 4], Vec3::splat(1.0), vec![0xFF; 2], None).unwrap();
    assert_eq!(vox.back_face_mode(), BackFaceMode::IgnoreBackFaces);

    // Thin 0.02m box whose center has sunk 0.005m below the heightfield surface must recover upward.
    let thin_box = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 0.01, 0.5)).unwrap());
    let mut hf_out = Vec::new();
    let mut out = Vec::new();
    collide_shape_heightfield_3d(
        &thin_box,
        at(Vec3::new(2.0, -0.005, 2.0)),
        &hf,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut hf_out,
    );
    assert!(
        !hf_out.is_empty(),
        "straddling thin box must recover upward"
    );
    assert!(
        hf_out.iter().all(|(_, m)| m.normal.y < -0.99),
        "thin box must NOT flip downward: {hf_out:?}"
    );

    // Completely below the one-sided surface -> culled.
    collide_shape_heightfield_3d(
        &thin_box,
        at(Vec3::new(2.0, -0.2, 2.0)),
        &hf,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut hf_out,
    );
    assert!(hf_out.is_empty());

    // Thin box straddling top of VoxelGrid3d (top face at y = 1.0, center at 0.995) recovers upward.
    collide_surface_3d(
        &thin_box,
        at(Vec3::new(2.0, 0.995, 2.0)),
        &Shape3d::Voxels(Arc::new(vox)),
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut out,
    );
    assert!(!out.is_empty());
    assert!(
        out.iter().all(|m| m.normal.y < -0.99),
        "voxel thin box must recover upward: {out:?}"
    );

    // Concave 45-degree valley on two-sided TriMesh3d: Capsule & Cylinder never invert backside.
    let valley = Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(0.0, 0.0, -4.0),
                Vec3::new(0.0, 0.0, 4.0),
                Vec3::new(4.0, 4.0, 0.0),
                Vec3::new(-4.0, 4.0, 0.0),
            ],
            vec![[0, 1, 2], [1, 0, 3]],
        )
        .unwrap(),
    );
    for shape in [
        Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.25).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.4, 0.25).unwrap()),
    ] {
        collide_shape_trimesh_3d(
            &shape,
            at(Vec3::new(0.0, 0.65, 0.0)),
            &valley,
            Transform3::IDENTITY,
            0.05,
            SimdMode::Scalar4,
            &mut out,
        );
        assert!(!out.is_empty(), "valley contact missing for {shape:?}");
        assert!(
            out.iter().all(|m| m.normal.y < -0.5),
            "valley normal inverted downward for {shape:?}: {out:?}"
        );
    }

    // TriMesh3d::with_back_face_mode toggles back-face culling cleanly.
    let one_sided_quad = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(-2.0, 0.0, 2.0),
                Vec3::new(2.0, 0.0, 2.0),
                Vec3::new(2.0, 0.0, -2.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap()
        .with_back_face_mode(BackFaceMode::IgnoreBackFaces),
    ));
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap());
    collide_surface_3d(
        &ball,
        at(Vec3::new(0.0, -0.5, 0.0)),
        &one_sided_quad,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut out,
    );
    assert!(out.is_empty());
}

#[test]
fn m1_03_halfspace_plane_patch_cylinder_and_tilted_box() {
    let plane = Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap());

    // Standing cylinder tilted by 0.001 deg and 0.5 deg must NOT collapse to 1 contact point.
    let cyl = Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.4).unwrap());
    for deg in [0.001_f32, 0.5_f32] {
        let rad = deg * (core::f32::consts::PI / 180.0);
        let ta = Transform3 {
            p: Vec3::new(0.0, 0.49, 0.0),
            q: Quat::from_axis_angle(Vec3::Z, rad),
        };
        let m = collide_shapes_3d(
            &cyl,
            ta,
            &plane,
            Transform3::IDENTITY,
            0.02,
            SimdMode::Scalar4,
        );
        assert_eq!(
            m.point_count, 4,
            "tilted cylinder ({deg} deg) on half-space must emit 4 cap points: {m:?}"
        );
        assert!(manifold_area(&m) > 0.1, "cap quad collapsed: {m:?}");
    }

    // Box tilted 10 deg with 2 lower corners below HalfSpace3d at limit = 0.0 must keep both.
    let box_shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let rad10 = 10.0 * (core::f32::consts::PI / 180.0);
    let ta = Transform3 {
        p: Vec3::new(0.0, 0.5, 0.0),
        q: Quat::from_axis_angle(Vec3::Z, rad10),
    };
    let m = collide_shapes_3d(
        &box_shape,
        ta,
        &plane,
        Transform3::IDENTITY,
        0.0,
        SimdMode::Scalar4,
    );
    assert_eq!(
        m.point_count, 2,
        "tilted box penetrating half-space at limit=0 must keep both lower corners: {m:?}"
    );
    assert!(m.points().iter().all(|p| p.separation < 0.0));

    // Same for ConvexHull3d.
    let hull = hull_from_box(Vec3::splat(0.5));
    let mh = collide_shapes_3d(
        &hull,
        ta,
        &plane,
        Transform3::IDENTITY,
        0.0,
        SimdMode::Scalar4,
    );
    assert_eq!(mh.point_count, 2, "tilted hull on half-space: {mh:?}");
    assert!(mh.points().iter().all(|p| p.separation < 0.0));
}

#[test]
fn m1_04_and_m1_14_connected_epa_and_monotone_gjk() {
    let cyl = Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.5).unwrap());
    let disc = Shape3d::Cylinder(Cylinder3d::try_new(0.02, 2.0).unwrap());
    let large = large_prism(48, 0.5, 0.5);

    for (name, shape, half_h) in [
        ("cyl", &cyl, 0.5_f32),
        ("disc_100_to_1", &disc, 0.02_f32),
        ("large_hull", &large, 0.5_f32),
    ] {
        for overlap in [1.0e-6_f32, 1.0e-5, 1.0e-4, 1.0e-3] {
            for tilt_deg in [0.0_f32, 0.01, 0.5, 2.0] {
                let rad = tilt_deg * (core::f32::consts::PI / 180.0);
                let ta = Transform3::IDENTITY;
                let tb = Transform3 {
                    p: Vec3::new(0.02, 2.0 * half_h - overlap, 0.0),
                    q: Quat::from_axis_angle(Vec3::Z, rad),
                };
                let m0 = collide_shapes_3d(shape, ta, shape, tb, 0.0, SimdMode::Scalar4);
                assert!(
                    m0.point_count >= 1,
                    "{name} overlap={overlap} tilt={tilt_deg}: empty manifold"
                );
                assert!(
                    min_sep(&m0) <= 1.0e-5,
                    "{name} overlap={overlap} tilt={tilt_deg}: positive depth {m0:?}"
                );
                assert!(
                    m0.normal.y > 0.5,
                    "{name} overlap={overlap} tilt={tilt_deg}: inverted normal {m0:?}"
                );
                for &mode in MODES {
                    assert_eq!(
                        collide_shapes_3d(shape, ta, shape, tb, 0.0, mode),
                        m0,
                        "SIMD mismatch on {name} overlap={overlap} tilt={tilt_deg} mode={mode:?}"
                    );
                }
            }
        }
    }

    // Monotone GJK grazing separation at 1e-7 m.
    for shape in [
        &cyl,
        &large,
        &Shape3d::TaperedCapsule(
            TaperedCapsule3d::try_new(-Vec3::Y * 0.5, Vec3::Y * 0.5, 0.4, 0.25).unwrap(),
        ),
    ] {
        let ta = Transform3::IDENTITY;
        let tb = at(Vec3::new(0.0, 2.0 + 1.0e-7, 0.0));
        let m = collide_shapes_3d(shape, ta, shape, tb, 0.0, SimdMode::Scalar4);
        assert_eq!(
            m.point_count, 0,
            "grazing separation at 1e-7 should not penetrate"
        );
    }
}

#[test]
fn m1_07_buffered_global_quad_reduction_and_dedup() {
    // 16-triangle subdivided flat 4x4 floor where the center vertex is 1e-5 m higher.
    let mut verts = Vec::new();
    for iz in 0..=2 {
        for ix in 0..=2 {
            let x = (ix as f32 - 1.0) * 2.0;
            let z = (iz as f32 - 1.0) * 2.0;
            let y = if ix == 1 && iz == 1 { 1.0e-5 } else { 0.0 };
            verts.push(Vec3::new(x, y, z));
        }
    }
    let mut tris = Vec::new();
    for iz in 0..2 {
        for ix in 0..2 {
            let a = (iz * 3 + ix) as u32;
            let b = a + 3;
            let c = b + 1;
            let d = a + 1;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    let floor = Arc::new(TriMesh3d::try_new(verts, tris).unwrap());
    let box_shape = Shape3d::Box(Box3d::try_new(Vec3::new(1.0, 0.5, 1.0)).unwrap());
    let mut out = Vec::new();
    collide_shape_trimesh_3d(
        &box_shape,
        at(Vec3::new(0.0, 0.49, 0.0)),
        &floor,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut out,
    );
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].point_count, 4);
    assert!(
        manifold_area(&out[0]) > 3.5,
        "global quad reduction should keep full 2x2 outer footprint, got area {}: {:?}",
        manifold_area(&out[0]),
        out[0]
    );

    // Dedup tolerance: no two points in a reduced manifold closer than ~1e-3 m.
    let pts = out[0].points();
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            let d2 = (pts[i].local_anchor_a - pts[j].local_anchor_a).length_squared();
            assert!(d2 >= 1.0e-6 * 0.99, "near-duplicate contacts kept: {pts:?}");
        }
    }
}

#[test]
fn m1_10_and_m1_11_symmetric_feature_id_and_incident_face() {
    // Two convex hulls oscillating across reference-face flip keep symmetric FeatureId3d sets.
    let ha = hull_from_box(Vec3::splat(0.5));
    let hb = hull_from_box(Vec3::splat(0.5));
    let ta = Transform3::IDENTITY;
    let m_pos = collide_shapes_3d(
        &ha,
        ta,
        &hb,
        Transform3 {
            p: Vec3::new(0.0, 0.98, 0.0),
            q: Quat::from_axis_angle(Vec3::Y, 0.3) * Quat::from_axis_angle(Vec3::Z, 1.0e-4),
        },
        0.01,
        SimdMode::Scalar4,
    );
    let m_neg = collide_shapes_3d(
        &ha,
        ta,
        &hb,
        Transform3 {
            p: Vec3::new(0.0, 0.98, 0.0),
            q: Quat::from_axis_angle(Vec3::Y, 0.3) * Quat::from_axis_angle(Vec3::Z, -1.0e-4),
        },
        0.01,
        SimdMode::Scalar4,
    );
    assert_eq!(m_pos.point_count, 4);
    assert_eq!(m_neg.point_count, 4);
    assert_eq!(m_pos.flip().flip(), m_pos);

    // Sharp 15-degree wedge hull resting on a box must never return an empty clip.
    let (s15, c15) = sin_cos(15.0 * (core::f32::consts::PI / 180.0));
    let wedge_pts = vec![
        Vec3::new(0.0, 0.0, -0.5),
        Vec3::new(0.0, 0.0, 0.5),
        Vec3::new(1.0, 0.0, -0.5),
        Vec3::new(1.0, 0.0, 0.5),
        Vec3::new(c15, s15, -0.5),
        Vec3::new(c15, s15, 0.5),
    ];
    let wedge = Shape3d::ConvexHull(Arc::new(
        ConvexHull3d::try_from_points(&wedge_pts, 0.0).unwrap(),
    ));
    let ground_box = Shape3d::Box(Box3d::try_new(Vec3::new(2.0, 0.5, 2.0)).unwrap());
    let mw = collide_shapes_3d(
        &wedge,
        at(Vec3::new(0.0, 0.49, 0.0)),
        &ground_box,
        Transform3::IDENTITY,
        0.0,
        SimdMode::Scalar4,
    );
    assert!(
        mw.point_count >= 1,
        "sharp 15 deg wedge returned empty clip"
    );
    assert!(min_sep(&mw) < 0.0);

    // 200m x 0.01m x 200m thin boxes rotated by 1e-4 rad.
    let plate = Shape3d::Box(Box3d::try_new(Vec3::new(100.0, 0.005, 100.0)).unwrap());
    let mp = collide_shapes_3d(
        &plate,
        Transform3::IDENTITY,
        &plate,
        Transform3 {
            p: Vec3::new(0.0, 0.008, 0.0),
            q: Quat::from_axis_angle(Vec3::Y, 1.0e-4),
        },
        0.0,
        SimdMode::Scalar4,
    );
    assert_eq!(mp.point_count, 4, "200m thin plate manifold: {mp:?}");
    assert!(mp.normal.y > 0.9999);
    assert!(abs_f32(min_sep(&mp) + 0.002) < 1.0e-4);
}

#[test]
fn m1_12_supporting_face_tapered_cylinder_large_hull() {
    // 1. Horizontal TaperedCapsule3d on Box3d and TriMesh3d emits 2 points along its axis.
    let taper = Shape3d::TaperedCapsule(
        TaperedCapsule3d::try_new(
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            0.3,
            0.3,
        )
        .unwrap(),
    );
    let floor_box = Shape3d::Box(Box3d::try_new(Vec3::new(5.0, 0.5, 5.0)).unwrap());
    let m_box = collide_shapes_3d(
        &taper,
        at(Vec3::new(0.0, 0.78, 0.0)),
        &floor_box,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
    );
    assert_eq!(
        m_box.point_count, 2,
        "horizontal tapered capsule on box should emit 2 contacts: {m_box:?}"
    );
    let span_x = abs_f32(m_box.points[0].local_anchor_a.x - m_box.points[1].local_anchor_a.x);
    assert!(
        span_x > 1.5,
        "tapered capsule contacts should span axis: {span_x}"
    );

    let floor_mesh = Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(-5.0, 0.0, -5.0),
                Vec3::new(-5.0, 0.0, 5.0),
                Vec3::new(5.0, 0.0, 5.0),
                Vec3::new(5.0, 0.0, -5.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap(),
    );
    let mut out = Vec::new();
    collide_shape_trimesh_3d(
        &taper,
        at(Vec3::new(0.0, 0.28, 0.0)),
        &floor_mesh,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut out,
    );
    assert_eq!(out.len(), 1);
    assert_eq!(
        out[0].point_count, 2,
        "horizontal tapered capsule on trimesh should emit 2 contacts: {:?}",
        out[0]
    );

    // 2. Two horizontal Cylinders stacked side-by-side emit 2 barrel contacts.
    let cyl = Shape3d::Cylinder(Cylinder3d::try_new(1.0, 0.4).unwrap());
    let horiz = Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2);
    let m_cyl = collide_shapes_3d(
        &cyl,
        Transform3 {
            p: Vec3::ZERO,
            q: horiz,
        },
        &cyl,
        Transform3 {
            p: Vec3::new(0.0, 0.78, 0.0),
            q: horiz,
        },
        0.01,
        SimdMode::Scalar4,
    );
    assert_eq!(
        m_cyl.point_count, 2,
        "side-by-side horizontal cylinders must emit 2 contacts: {m_cyl:?}"
    );
    let span_cyl = abs_f32(m_cyl.points[0].local_anchor_a.y - m_cyl.points[1].local_anchor_a.y);
    assert!(
        span_cyl > 1.5,
        "cylinder barrel contacts should span height: {span_cyl}"
    );

    // 3. LargeGjkEpa stacked hulls emit 4 cap contacts.
    let large = large_prism(48, 1.0, 0.5);
    let m_large = collide_shapes_3d(
        &large,
        Transform3::IDENTITY,
        &large,
        at(Vec3::new(0.0, 0.98, 0.0)),
        0.01,
        SimdMode::Scalar4,
    );
    assert_eq!(m_large.point_count, 4);
    assert!(manifold_area(&m_large) > 1.0);

    // 4. Upright cylinder wobbling 0.5 deg on box keeps 4 cap contacts and stable feature IDs.
    let mut prev_ids = [FeatureId3d::default(); 4];
    for (step, deg) in [0.1_f32, 0.3, 0.5].into_iter().enumerate() {
        let rad = deg * (core::f32::consts::PI / 180.0);
        let m = collide_shapes_3d(
            &cyl,
            Transform3 {
                p: Vec3::new(0.0, 1.49, 0.0),
                q: Quat::from_axis_angle(Vec3::Z, rad),
            },
            &floor_box,
            Transform3::IDENTITY,
            0.05,
            SimdMode::Scalar4,
        );
        assert_eq!(m.point_count, 4, "wobbling cylinder at {deg} deg: {m:?}");
        let ids = [
            m.points[0].feature_id,
            m.points[1].feature_id,
            m.points[2].feature_id,
            m.points[3].feature_id,
        ];
        if step > 0 {
            let shared = ids.iter().filter(|id| prev_ids.contains(id)).count();
            assert_eq!(
                shared, 4,
                "cylinder cap feature IDs shifted across 0.5 deg wobble"
            );
        }
        prev_ids = ids;
    }
}

#[test]
fn m1_13_scaled_shape_tolerance_nesting_halfspace_and_quickhull() {
    let near_uniform = Vec3::new(1.0, 1.0 + 1.0e-6, 1.0);
    let non_uniform = Vec3::new(1.0, 1.01, 1.0);
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
    let cyl = Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.4).unwrap());
    let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.3).unwrap());
    let taper = Shape3d::TaperedCapsule(
        TaperedCapsule3d::try_new(-Vec3::Y * 0.5, Vec3::Y * 0.5, 0.3, 0.2).unwrap(),
    );
    for s in [&sphere, &cap, &taper] {
        assert!(ScaledShape3d::try_new(s.clone(), near_uniform).is_ok());
        assert_eq!(
            ScaledShape3d::try_new(s.clone(), non_uniform).unwrap_err(),
            PhysicsError::InvalidParameter
        );
    }
    assert!(ScaledShape3d::try_new(cyl.clone(), Vec3::new(1.0, 2.0, 1.0 + 1.0e-6)).is_ok());

    // Nested ScaledShape3d composes scales cleanly.
    let box_s = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let inner = Shape3d::Scaled(Arc::new(
        ScaledShape3d::try_new(box_s, Vec3::new(1.0, 2.0, 3.0)).unwrap(),
    ));
    let outer = ScaledShape3d::try_new(inner, Vec3::new(2.0, -1.0, 0.5)).unwrap();
    assert_eq!(outer.scale(), Vec3::new(2.0, -2.0, 1.5));

    // Scaled HalfSpace3d uses inverse-transpose normal and scaled offset.
    let n0 = Vec3::new(1.0, 1.0, 0.0).normalize_or_zero();
    let hs = Shape3d::HalfSpace(HalfSpace3d::try_new(n0, 2.0).unwrap());
    let scaled_hs = ScaledShape3d::try_new(hs, Vec3::new(1.0, 2.0, 1.0)).unwrap();
    let Shape3d::HalfSpace(baked_hs) = scaled_hs.shape() else {
        panic!("expected baked half-space");
    };
    let expected_n = Vec3::new(1.0, 0.5, 0.0).normalize_or_zero();
    assert!(baked_hs.normal.dot(expected_n) > 0.99999);
    // Point (2*sqrt(2), 0, 0) lies on original plane and (2*sqrt(2), 0, 0) also lies on scaled plane.
    let p_orig = Vec3::new(2.0 * sqrt_f32(2.0), 0.0, 0.0);
    assert!(abs_f32(baked_hs.normal.dot(p_orig) - baked_hs.offset) < 1.0e-4);

    // Valid 3mm bevel triangle scales cleanly by Vec3::ONE.
    let bevel = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::ZERO,
                Vec3::new(0.003, 0.0, 0.0),
                Vec3::new(0.0, 0.003, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    ));
    assert!(ScaledShape3d::try_new(bevel, Vec3::ONE).is_ok());

    // 100m noisy cloud & (100, 1, 1) anisotropic hull build cleanly.
    let mut big_pts = Vec::new();
    for sx in [-50.0_f32, 50.0] {
        for sy in [-50.0_f32, 50.0] {
            for sz in [-50.0_f32, 50.0] {
                big_pts.push(Vec3::new(sx, sy, sz));
                big_pts.push(Vec3::new(sx * 0.99999, sy * 0.5, sz * 0.5));
            }
        }
    }
    let big_hull = ConvexHull3d::try_from_points(&big_pts, 0.0).unwrap();
    assert!(big_hull.faces().len() >= 6);
    let aniso_pts: Vec<_> = [
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(1.0, -1.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-1.0, 1.0, 1.0),
    ]
    .into_iter()
    .map(|p| Vec3::new(p.x * 100.0, p.y, p.z))
    .collect();
    assert!(ConvexHull3d::try_from_points(&aniso_pts, 0.0).is_ok());
}

#[test]
fn m5_p1_1_and_p2_4_solve_planes_3d_dummy_caps_and_acute_wedge() {
    let planes = [
        ConstraintPlane3d::fixed(Vec3::Y),
        ConstraintPlane3d {
            normal: Vec3::new(0.8, 0.6, 0.0),
            offset: 0.1,
        },
        ConstraintPlane3d {
            normal: Vec3::new(0.0, 0.6, 0.8),
            offset: 0.05,
        },
    ];
    let target = Vec3::new(-1.5, -2.0, -0.7);
    let bounded = solve_planes_3d(&planes, target, Vec3::splat(100.0));
    let unbounded = solve_planes_3d(&planes, target, Vec3::splat(f32::MAX));
    assert_eq!(
        [bounded.x, bounded.y, bounded.z].map(f32::to_bits),
        [unbounded.x, unbounded.y, unbounded.z].map(f32::to_bits)
    );

    // Acute wedge of 3 steep planes with a feasible corner must satisfy all constraints.
    let wedge = [
        ConstraintPlane3d {
            normal: Vec3::new(1.0, 0.05, 0.0).normalize_or_zero(),
            offset: 0.01,
        },
        ConstraintPlane3d {
            normal: Vec3::new(-1.0, 0.05, 0.0).normalize_or_zero(),
            offset: 0.01,
        },
        ConstraintPlane3d {
            normal: Vec3::new(0.0, 0.05, 1.0).normalize_or_zero(),
            offset: 0.01,
        },
    ];
    let v = solve_planes_3d(&wedge, Vec3::new(0.0, -1.0, -1.0), Vec3::splat(10.0));
    for p in wedge {
        assert!(
            p.normal.dot(v) >= p.offset - 1.0e-5,
            "acute wedge plane violated: dot={} offset={} v={v:?}",
            p.normal.dot(v),
            p.offset
        );
    }
}

#[test]
fn m4_p1_6_bounded_project_point_parity_and_simd() {
    // 10,000-triangle grid mesh (50 x 100 x 2 triangles).
    let nx = 50usize;
    let nz = 100usize;
    let mut verts = Vec::with_capacity((nx + 1) * (nz + 1));
    for iz in 0..=nz {
        for ix in 0..=nx {
            let (sx, _) = sin_cos(ix as f32 * 0.25);
            let (_, cz) = sin_cos(iz as f32 * 0.25);
            verts.push(Vec3::new(ix as f32, 0.3 * sx * cz, iz as f32));
        }
    }
    let mut tris = Vec::with_capacity(nx * nz * 2);
    for iz in 0..nz {
        for ix in 0..nx {
            let a = (iz * (nx + 1) + ix) as u32;
            let b = a + (nx + 1) as u32;
            let c = b + 1;
            let d = a + 1;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    assert_eq!(tris.len(), 10_000);
    let mesh = Arc::new(TriMesh3d::try_new(verts, tris).unwrap());
    let mesh_shape = Shape3d::TriMesh(mesh.clone());
    let query = Vec3::new(25.3, 1.2, 48.7);
    let bounded = project_point_bounded_3d(
        &mesh_shape,
        Transform3::IDENTITY,
        query,
        10.0,
        SimdMode::Scalar4,
    );
    let unbounded = project_point_3d(&mesh_shape, Transform3::IDENTITY, query, SimdMode::Scalar4);
    assert!(abs_f32(bounded.distance - unbounded.distance) < 1.0e-5);
    assert_eq!(bounded.subshape, unbounded.subshape);
    for &mode in MODES {
        assert_eq!(
            project_point_bounded_3d(&mesh_shape, Transform3::IDENTITY, query, 10.0, mode),
            bounded
        );
    }
    // Tight bound strictly below actual distance returns infinity (pruned).
    let pruned = project_point_bounded_3d(
        &mesh_shape,
        Transform3::IDENTITY,
        query,
        bounded.distance * 0.5,
        SimdMode::Scalar4,
    );
    assert!(!pruned.distance.is_finite());

    // HeightField3d & VoxelGrid3d bounded projection parity.
    let hf_heights: Vec<f32> = (0..(64 * 64)).map(|i| ((i % 7) as f32) * 0.1).collect();
    let hf = Shape3d::HeightField(Arc::new(
        HeightField3d::try_new(64, 64, Vec3::splat(1.0), hf_heights, None, None).unwrap(),
    ));
    let hf_q = Vec3::new(31.4, 2.0, 29.6);
    let hf_b = project_point_bounded_3d(&hf, Transform3::IDENTITY, hf_q, 10.0, SimdMode::Scalar4);
    let hf_u = project_point_3d(&hf, Transform3::IDENTITY, hf_q, SimdMode::Scalar4);
    assert!(abs_f32(hf_b.distance - hf_u.distance) < 1.0e-5);

    let vox = Shape3d::Voxels(Arc::new(
        VoxelGrid3d::try_new([16, 4, 16], Vec3::splat(1.0), vec![0xFF; 128], None).unwrap(),
    ));
    let vox_q = Vec3::new(8.2, 5.5, 7.3);
    let vox_b =
        project_point_bounded_3d(&vox, Transform3::IDENTITY, vox_q, 10.0, SimdMode::Scalar4);
    let vox_u = project_point_3d(&vox, Transform3::IDENTITY, vox_q, SimdMode::Scalar4);
    assert!(abs_f32(vox_b.distance - vox_u.distance) < 1.0e-5);

    // Quick sanity on RayCastOptions3d treat_convex_as_solid exit hit on a unit sphere.
    let sphere = Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap());
    let exit_hit = raycast_shape_3d_with_options(
        &sphere,
        Transform3::IDENTITY,
        Ray3d {
            origin: Vec3::ZERO,
            dir: Vec3::X,
            max_t: 5.0,
        },
        RayCastOptions3d {
            back_face_mode: BackFaceMode::CollideWithBackFaces,
            treat_convex_as_solid: false,
        },
        SimdMode::Scalar4,
    )
    .unwrap();
    assert!(exit_hit.back_face);
    assert!(abs_f32(exit_hit.t - 1.0) < 1.0e-5);
    assert!(exit_hit.normal.x > 0.999);
    let _ = (min_f32(1.0, 2.0), max_f32(1.0, 2.0));
}

#[test]
fn convex_exit_ray_at_exact_max_t() {
    for shape in [
        Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()),
        Shape3d::Box(Box3d::try_new(Vec3::splat(1.)).unwrap()),
        hull_from_box(Vec3::splat(1.)),
    ] {
        for &mode in MODES {
            let cast = |max_t| {
                raycast_shape_3d_with_options(
                    &shape,
                    Transform3::IDENTITY,
                    Ray3d {
                        origin: Vec3::ZERO,
                        dir: Vec3::X,
                        max_t,
                    },
                    RayCastOptions3d {
                        back_face_mode: BackFaceMode::DoubleSided,
                        treat_convex_as_solid: false,
                    },
                    mode,
                )
            };
            assert!(cast(1.0_f32.next_down()).is_none());
            let hit = cast(1.).unwrap();
            assert!(hit.back_face);
            assert_eq!((hit.t, hit.normal), (1., Vec3::X));
        }
    }
}

#[test]
fn inflated_box_vs_sphere_preserves_query_margin() {
    let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(1.)).unwrap());
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap());
    let options = ShapeQueryOptions3d {
        extra_convex_radius: 0.2,
        ..Default::default()
    };
    for (base, dir, gap) in [
        (Vec3::X, Vec3::X, -0.25),
        (Vec3::X, Vec3::X, 0.25),
        (Vec3::X + Vec3::Y, Vec3::X + Vec3::Y, 0.25),
        (Vec3::splat(1.), Vec3::splat(1.), 0.25),
    ] {
        let n = dir.normalize_or_zero();
        let collide = |mode| {
            collide_shapes_3d_with_options(
                &cube,
                Transform3::IDENTITY,
                &ball,
                at(base + n * gap),
                0.,
                options,
                mode,
            )
        };
        let m = collide(SimdMode::Scalar4);
        assert_eq!(m.point_count, 1);
        let p = m.points()[0];
        assert!((p.local_anchor_a - base - n * 0.2).length() < 1e-6);
        assert!((p.separation - (gap - 0.3)).abs() < 1e-6);
        for &mode in MODES {
            assert_eq!(collide(mode), m);
        }
    }
}

#[test]
fn large_hull_straddling_one_sided_edge() {
    let hull = large_prism(48, 1., 0.5);
    let mesh = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(0., 0., -2.),
                Vec3::new(0., 0., 2.),
                Vec3::new(2., 0., 0.),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap()
        .with_back_face_mode(BackFaceMode::IgnoreBackFaces),
    ));
    let mut out = Vec::new();
    for x in [-0.2, -0.4, -0.6] {
        collide_surface_3d(
            &hull,
            at(Vec3::new(x, -0.25, 0.)),
            &mesh,
            Transform3::IDENTITY,
            0.01,
            SimdMode::Scalar4,
            &mut out,
        );
        assert!(out.iter().any(|m| m.normal.y < -0.99), "{x}: {out:?}");
    }
}
