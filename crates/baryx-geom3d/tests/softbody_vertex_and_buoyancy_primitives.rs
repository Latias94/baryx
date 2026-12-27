//! Wave R1.5 geometry & narrowphase primitive regression suite:
//! - M7-P0-SB3: `Shape3d::collide_softbody_vertex` (deep penetration, single-sided thickness, BVH)
//! - M7-P1-BU6 / M7-P2-BU7 / CPR-P1-17: `MutableCompoundShape3d::submerged_volume`, relative CoB,
//!   and `f64` far-plane `±1e39` early-out
//! - CPR-P0-1: `ConvexHull3d::from_verified_topology` bit-exact round-trip & validation
//! - N1: 200 m needle triangle & parallel cylinder vs triangle precision
//! - C1: `ShapeCast` initial-overlap geometric normal & degenerate triangle rejection
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::{sync::Arc, vec, vec::Vec};
use baryx_foundation::{
    error::PhysicsError,
    math::{Aabb3, DVec3, Quat, Transform3, Vec3, abs_f32, sin_cos},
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

struct CustomBall {
    center: Vec3,
    radius: f32,
}

impl CustomConvexShape3d for CustomBall {
    fn support(&self, _: Vec3) -> Vec3 {
        self.center
    }
    fn radius(&self) -> f32 {
        self.radius
    }
    fn compute_aabb(&self, tf: Transform3) -> Aabb3 {
        let c = tf.transform_point(self.center);
        Aabb3::new(c - Vec3::splat(self.radius), c + Vec3::splat(self.radius))
    }
}

// ---------------------------------------------------------------------------
// 1. M7-P0-SB3: Concrete Shape3d::collide_softbody_vertex
// ---------------------------------------------------------------------------

#[test]
fn sb3_deeply_embedded_box_and_halfspace_and_all_convex_shapes() {
    // 1. Box3d: vertex buried 0.5 m inside the +X face (half_extents = (1, 1, 1), x = 0.5).
    let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(1.0)).unwrap());
    let hit = cube
        .collide_softbody_vertex(Vec3::new(0.5, 0.0, 0.0), 0.02, 0.1)
        .expect("deeply buried box vertex must collide with NO radius cutoff");
    assert_eq!(hit.normal, Vec3::X);
    assert!(abs_f32(hit.penetration - 0.52) < 1.0e-5, "hit={hit:?}");
    assert_eq!(hit.sub_shape_id, 0);

    // Zero vertex radius buried 0.5 m deep still recovers cleanly.
    let hit0 = cube
        .collide_softbody_vertex(Vec3::new(0.0, -0.5, 0.0), 0.0, 0.1)
        .expect("zero-radius deeply buried box vertex must collide");
    assert_eq!(hit0.normal, -Vec3::Y);
    assert!(abs_f32(hit0.penetration - 0.5) < 1.0e-5, "hit0={hit0:?}");

    // Outside box beyond radius -> None.
    assert!(
        cube.collide_softbody_vertex(Vec3::new(1.05, 0.0, 0.0), 0.02, 0.1)
            .is_none()
    );

    // 2. HalfSpace3d: vertex buried 0.5 m below y = 0.
    let ground = Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap());
    let gh = ground
        .collide_softbody_vertex(Vec3::new(3.0, -0.5, -2.0), 0.05, 0.1)
        .expect("vertex 0.5 m below HalfSpace must collide");
    assert_eq!(gh.normal, Vec3::Y);
    assert!(abs_f32(gh.penetration - 0.55) < 1.0e-5, "gh={gh:?}");
    assert!(
        ground
            .collide_softbody_vertex(Vec3::new(0.0, 0.1, 0.0), 0.05, 0.1)
            .is_none()
    );

    // World-space transform check on rotated Box3d.
    let rot_tf = Transform3 {
        p: Vec3::new(10.0, 2.0, -5.0),
        q: Quat::from_axis_angle(Vec3::Z, core::f32::consts::FRAC_PI_2),
    };
    // Local +X rotated 90 deg around Z maps to world +Y.
    let wh = cube
        .collide_softbody_vertex_world(rot_tf, rot_tf.p + Vec3::new(0.0, 0.5, 0.0), 0.0, 0.1)
        .expect("rotated world box hit");
    assert!(wh.normal.dot(Vec3::Y) > 0.9999, "wh={wh:?}");
    assert!(abs_f32(wh.penetration - 0.5) < 1.0e-5, "wh={wh:?}");

    // 3. Remaining convex primitives (deep interior, shallow overlap, and miss).
    let sphere = Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap());
    let sh = sphere
        .collide_softbody_vertex(Vec3::new(0.4, 0.0, 0.0), 0.05, 0.1)
        .unwrap();
    assert_eq!(sh.normal, Vec3::X);
    assert!(abs_f32(sh.penetration - 0.65) < 1.0e-5);

    let capsule = Shape3d::Capsule(Capsule3d::try_vertical(1.0, 0.5).unwrap());
    let ch = capsule
        .collide_softbody_vertex(Vec3::new(0.2, 0.3, 0.0), 0.01, 0.1)
        .unwrap();
    assert_eq!(ch.normal, Vec3::X);
    assert!(abs_f32(ch.penetration - 0.31) < 1.0e-5);

    let taper = Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(1.0, 0.8, 0.4).unwrap());
    let th = taper
        .collide_softbody_vertex(Vec3::new(0.0, -1.2, 0.0), 0.05, 0.1)
        .unwrap();
    assert!(th.normal.dot(-Vec3::Y) > 0.999, "th={th:?}");
    assert!(abs_f32(th.penetration - 0.65) < 1.0e-4, "th={th:?}");

    let cyl = Shape3d::Cylinder(Cylinder3d::try_new(1.0, 0.6).unwrap());
    let yh = cyl
        .collide_softbody_vertex(Vec3::new(0.4, 0.0, 0.0), 0.02, 0.1)
        .unwrap();
    assert_eq!(yh.normal, Vec3::X);
    assert!(abs_f32(yh.penetration - 0.22) < 1.0e-5);

    let hull = Shape3d::ConvexHull(Arc::new(
        ConvexHull3d::try_from_points(
            ConvexHull3d::from_box(Vec3::splat(1.0)).unwrap().vertices(),
            0.1,
        )
        .unwrap(),
    ));
    let hh = hull
        .collide_softbody_vertex(Vec3::new(0.5, 0.0, 0.0), 0.02, 0.1)
        .unwrap();
    assert_eq!(hh.normal, Vec3::X);
    assert!(abs_f32(hh.penetration - 0.62) < 1.0e-5, "hh={hh:?}");

    let scaled = Shape3d::Scaled(Arc::new(
        ScaledShape3d::try_new(cube.clone(), Vec3::new(-2.0, 1.0, 1.0)).unwrap(),
    ));
    let sch = scaled
        .collide_softbody_vertex(Vec3::new(1.5, 0.0, 0.0), 0.0, 0.1)
        .unwrap();
    assert_eq!(sch.normal, Vec3::X);
    assert!(abs_f32(sch.penetration - 0.5) < 1.0e-5);

    let custom = CustomBall {
        center: Vec3::ZERO,
        radius: 1.0,
    };
    let cuh = collide_softbody_vertex_custom_convex(&custom, Vec3::new(0.3, 0.0, 0.0), 0.05)
        .expect("custom convex deep hit");
    assert!(cuh.normal.dot(Vec3::X) > 0.999, "cuh={cuh:?}");
    assert!(abs_f32(cuh.penetration - 0.75) < 1.0e-4, "cuh={cuh:?}");
}

#[test]
fn sb3_single_sided_thickness_trimesh_heightfield_voxels_and_simd_parity() {
    // Single-sided flat quad floor at y = 0, front normal = +Y.
    let floor_mesh = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(-4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, 4.0),
                Vec3::new(4.0, 0.0, -4.0),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap()
        .with_back_face_mode(BackFaceMode::IgnoreBackFaces),
    ));

    // Cloth vertex 2 cm behind single-sided TriMesh -> pushed forward along +Y (NEVER flipped!).
    let ref_hit = floor_mesh
        .collide_softbody_vertex_with_mode(
            Vec3::new(0.5, -0.02, 0.3),
            0.01,
            0.10,
            SimdMode::Scalar4,
        )
        .expect("vertex 2 cm behind single-sided TriMesh must recover forward");
    assert!(ref_hit.normal.dot(Vec3::Y) > 0.9999, "ref_hit={ref_hit:?}");
    assert!(abs_f32(ref_hit.penetration - 0.03) < 1.0e-5);
    for &mode in MODES {
        assert_eq!(
            floor_mesh.collide_softbody_vertex_with_mode(
                Vec3::new(0.5, -0.02, 0.3),
                0.01,
                0.10,
                mode
            ),
            Some(ref_hit)
        );
    }

    // Beyond triangle_thickness (0.15 m behind) -> ignored on IgnoreBackFaces!
    assert!(
        floor_mesh
            .collide_softbody_vertex(Vec3::new(0.5, -0.15, 0.3), 0.01, 0.10)
            .is_none()
    );

    // Off open cliff edge (5 cm past X = -4, 2 cm below) -> must NOT teleport onto cliff.
    assert!(
        floor_mesh
            .collide_softbody_vertex(Vec3::new(-4.05, -0.02, 0.0), 0.01, 0.10)
            .is_none()
    );

    // Single-sided HeightField (IgnoreBackFaces by default): vertex 2 cm below y = 0 pushes +Y.
    let hf = Shape3d::HeightField(Arc::new(
        HeightField3d::try_new(9, 9, Vec3::splat(1.0), vec![0.0; 81], None, None).unwrap(),
    ));
    let hfh = hf
        .collide_softbody_vertex(Vec3::new(4.2, -0.02, 3.8), 0.01, 0.10)
        .expect("vertex 2 cm behind HeightField must push forward along +Y");
    assert!(hfh.normal.dot(Vec3::Y) > 0.9999, "hfh={hfh:?}");
    assert!(abs_f32(hfh.penetration - 0.03) < 1.0e-5, "hfh={hfh:?}");
    assert!(
        hf.collide_softbody_vertex(Vec3::new(4.2, -0.20, 3.8), 0.01, 0.10)
            .is_none()
    );

    // VoxelGrid top face at y = 1.0: vertex 2 cm inside top face pushes +Y.
    let vox = Shape3d::Voxels(Arc::new(
        VoxelGrid3d::try_new([4, 1, 4], Vec3::splat(1.0), vec![0xFF; 2], None).unwrap(),
    ));
    let vh = vox
        .collide_softbody_vertex(Vec3::new(2.3, 0.98, 2.4), 0.01, 0.10)
        .expect("vertex 2 cm behind voxel top face must push +Y");
    assert!(vh.normal.dot(Vec3::Y) > 0.9999, "vh={vh:?}");
    assert!(abs_f32(vh.penetration - 0.03) < 1.0e-5, "vh={vh:?}");

    // Thin double-sided mesh wall (6 cm thick, front x=+0.03 (+X), back x=-0.03 (-X)):
    // vertex outside front face at x=+0.06 must NOT be sucked through by back face!
    let thin_wall = Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                // Front face (+X)
                Vec3::new(0.03, -2.0, -2.0),
                Vec3::new(0.03, 2.0, -2.0),
                Vec3::new(0.03, 2.0, 2.0),
                Vec3::new(0.03, -2.0, 2.0),
                // Back face (-X)
                Vec3::new(-0.03, -2.0, -2.0),
                Vec3::new(-0.03, -2.0, 2.0),
                Vec3::new(-0.03, 2.0, 2.0),
                Vec3::new(-0.03, 2.0, -2.0),
            ],
            vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
        )
        .unwrap()
        .with_back_face_mode(BackFaceMode::IgnoreBackFaces),
    ));
    assert!(
        thin_wall
            .collide_softbody_vertex(Vec3::new(0.06, 0.0, 0.0), 0.02, 0.10)
            .is_none(),
        "vertex outside thin wall must not be pulled through by opposite face"
    );
    let inside_front = thin_wall
        .collide_softbody_vertex(Vec3::new(0.02, 0.0, 0.0), 0.02, 0.10)
        .expect("vertex 1 cm inside front face must push +X");
    assert!(inside_front.normal.dot(Vec3::X) > 0.9999);
    assert!(abs_f32(inside_front.penetration - 0.03) < 1.0e-5);
}

// ---------------------------------------------------------------------------
// 2. M7-P1-BU6 / M7-P2-BU7 / CPR-P1-17: SubmergedVolume Compound, Relative, Far-Plane
// ---------------------------------------------------------------------------

#[test]
fn bu6_bu7_p1_17_compound_relative_1e6_and_far_plane_1e39() {
    // Build asymmetric compound: 2x2x2 box at (-2, 0, 0) + 1x2x1 box at (+3, 0, 0).
    let mut compound = MutableCompoundShape3d::new();
    let big_box = Shape3d::Box(Box3d::try_new(Vec3::new(1.0, 1.0, 1.0)).unwrap());
    let small_box = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 1.0, 0.5)).unwrap());
    compound
        .add_child(big_box.clone(), at(Vec3::new(-2.0, 0.0, 0.0)), 1.0)
        .unwrap();
    compound
        .add_child(small_box.clone(), at(Vec3::new(3.0, 0.0, 0.0)), 1.0)
        .unwrap();

    // Half-submerged along y = 0: big vol = 8 (4 wet, cob (-2, -0.5, 0)), small vol = 2 (1 wet, cob (3, -0.5, 0)).
    // Combined: total = 10, wet = 5, cob = (4*(-2) + 1*(3))/5 = -1.0, y = -0.5.
    let world_tf = Transform3 {
        p: Vec3::new(10.0, 0.0, -4.0),
        q: Quat::IDENTITY,
    };
    let sub = compound
        .submerged_volume(world_tf, Vec3::new(10.0, 0.0, -4.0), Vec3::Y)
        .unwrap();
    assert!((sub.total_volume - 10.0).abs() < 1.0e-11);
    assert!((sub.submerged_volume - 5.0).abs() < 1.0e-11);
    assert!(abs_f32(sub.submerged_fraction - 0.5) < 1.0e-6);
    assert!(
        (sub.center_of_buoyancy - Vec3::new(9.0, -0.5, -4.0)).length() < 1.0e-5,
        "sub={sub:?}"
    );
    assert!(sub.exact);

    // CPR-P1-17: At x = 1_048_576 m (2^20 m, where f32 ULP = 0.0625 m) and x = 1_000_000 m,
    // an offset local_com = (1/32, 0, 0) preserves the exact moment arm via `submerged_volume_relative`!
    let local_com = Vec3::new(1.0 / 32.0, 0.0, 0.0);
    for far_x in [1_000_000.0_f64, 1_048_576.0_f64] {
        let origin = DVec3::new(far_x, 0.0, 0.0);
        let plane_pt = DVec3::new(far_x, 10.0, 0.0); // fully submerged
        let rel_box = big_box
            .submerged_volume_relative(origin, Transform3::IDENTITY, plane_pt, Vec3::Y)
            .unwrap();
        assert!((rel_box.submerged_volume - 8.0).abs() < 1.0e-11);
        let arm = rel_box.center_of_buoyancy - local_com;
        assert!(
            abs_f32(arm.x - (-1.0 / 32.0)) < 1.0e-7,
            "moment arm lost at x={far_x}: arm={arm:?}"
        );

        let rel_comp = compound
            .submerged_volume_relative(origin, Quat::IDENTITY, DVec3::new(far_x, 0.0, 0.0), Vec3::Y)
            .unwrap();
        assert!((rel_comp.submerged_volume - 5.0).abs() < 1.0e-11);
        let comp_arm = rel_comp.center_of_buoyancy - local_com;
        assert!(
            (comp_arm - Vec3::new(-1.0 - 1.0 / 32.0, -0.5, 0.0)).length() < 1.0e-6,
            "compound arm lost at x={far_x}: comp_arm={comp_arm:?}"
        );
    }

    // M7-P2-BU7: Far-away planes at ±1e39 m (> f32::MAX) early-out cleanly in f64 without NonFinite!
    let shapes = [
        big_box.clone(),
        Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(1.0, 0.5).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(1.0, 0.5).unwrap()),
        Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(1.0, 0.6, 0.3).unwrap()),
        Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(Vec3::splat(1.0)).unwrap())),
    ];
    for shape in &shapes {
        let dry = shape
            .submerged_volume_relative(
                DVec3::ZERO,
                Transform3::IDENTITY,
                DVec3::new(0.0, -1.0e39, 0.0),
                Vec3::Y,
            )
            .expect("far dry plane 1e39 must not return NonFinite");
        assert_eq!(dry.submerged_volume, 0.0);
        assert_eq!(dry.submerged_fraction, 0.0);
        assert!(dry.total_volume > 0.0);

        let wet = shape
            .submerged_volume_relative(
                DVec3::ZERO,
                Transform3::IDENTITY,
                DVec3::new(0.0, 1.0e39, 0.0),
                Vec3::Y,
            )
            .expect("far immersed plane 1e39 must not return NonFinite");
        assert_eq!(wet.submerged_volume, wet.total_volume);
        assert_eq!(wet.submerged_fraction, 1.0);
    }

    let comp_dry = compound
        .submerged_volume_relative(
            DVec3::ZERO,
            Quat::IDENTITY,
            DVec3::new(0.0, -1.0e39, 0.0),
            Vec3::Y,
        )
        .unwrap();
    assert_eq!(comp_dry.submerged_volume, 0.0);
    assert!((comp_dry.total_volume - 10.0).abs() < 1.0e-11);
    // Dry centroid = (8*(-2) + 2*(3)) / 10 = -1.0
    assert!((comp_dry.center_of_buoyancy - Vec3::new(-1.0, 0.0, 0.0)).length() < 1.0e-6);

    let comp_wet = compound
        .submerged_volume_relative(
            DVec3::ZERO,
            Quat::IDENTITY,
            DVec3::new(0.0, 1.0e39, 0.0),
            Vec3::Y,
        )
        .unwrap();
    assert_eq!(comp_wet.submerged_volume, comp_wet.total_volume);
    assert_eq!(comp_wet.submerged_fraction, 1.0);
}

// ---------------------------------------------------------------------------
// 3. CPR-P0-1: Ordered-Topology ConvexHull3d Persistence
// ---------------------------------------------------------------------------

fn assert_hull_bit_exact(a: &ConvexHull3d, b: &ConvexHull3d, label: &str) {
    assert_eq!(
        a.vertices().len(),
        b.vertices().len(),
        "{label}: vertex len"
    );
    for (va, vb) in a.vertices().iter().zip(b.vertices()) {
        assert_eq!(
            [va.x.to_bits(), va.y.to_bits(), va.z.to_bits()],
            [vb.x.to_bits(), vb.y.to_bits(), vb.z.to_bits()],
            "{label}: vertex bits"
        );
    }
    assert_eq!(a.faces(), b.faces(), "{label}: faces");
    assert_eq!(a.half_edges(), b.half_edges(), "{label}: half_edges");
    assert_eq!(a.edge_ids(), b.edge_ids(), "{label}: edge_ids");
    assert_eq!(a.planes().len(), b.planes().len(), "{label}: plane len");
    for (pa, pb) in a.planes().iter().zip(b.planes()) {
        assert_eq!(
            [
                pa.normal.x.to_bits(),
                pa.normal.y.to_bits(),
                pa.normal.z.to_bits(),
                pa.offset.to_bits()
            ],
            [
                pb.normal.x.to_bits(),
                pb.normal.y.to_bits(),
                pb.normal.z.to_bits(),
                pb.offset.to_bits()
            ],
            "{label}: plane bits"
        );
    }
    assert_eq!(
        a.radius().to_bits(),
        b.radius().to_bits(),
        "{label}: radius"
    );
    assert_eq!(a.tier(), b.tier(), "{label}: tier");
    assert_eq!(a.centroid(), b.centroid(), "{label}: centroid");
    assert_eq!(
        a.inscribed_radius().to_bits(),
        b.inscribed_radius().to_bits(),
        "{label}: inscribed_radius"
    );
    assert_eq!(a.unit_mass(), b.unit_mass(), "{label}: unit_mass");
}

#[test]
fn p0_1_convex_hull_verified_topology_roundtrip_all_8_mirror_signs_and_rejections() {
    let base_box = Shape3d::ConvexHull(Arc::new(
        ConvexHull3d::from_box(Vec3::new(0.3, 0.7, 1.1)).unwrap(),
    ));

    // Round-trip base canonical box (including non-dyadic extents).
    if let Shape3d::ConvexHull(h) = &base_box {
        let (indices, counts) = h.face_loops_flat();
        // Verify iterator matches flat export.
        let mut iter_indices = Vec::new();
        for f in 0..h.faces().len() {
            iter_indices.extend(h.face_vertex_indices(f));
        }
        assert_eq!(iter_indices, indices);
        let reloaded =
            ConvexHull3d::from_verified_topology(h.vertices(), &indices, &counts, h.radius())
                .unwrap();
        assert_hull_bit_exact(h, &reloaded, "canonical_box");
    }

    // Round-trip ALL 8 sign combinations of ScaledShape3d(±1, ±1, ±1) AND non-uniform scales.
    for mask in 0..8u8 {
        let sx = if mask & 1 == 0 { 1.0 } else { -1.0 };
        let sy = if mask & 2 == 0 { 1.0 } else { -1.0 };
        let sz = if mask & 4 == 0 { 1.0 } else { -1.0 };
        for scale in [
            Vec3::new(sx, sy, sz),
            Vec3::new(sx * 1.5, sy * 0.75, sz * 2.25),
        ] {
            let scaled = ScaledShape3d::try_new(base_box.clone(), scale).unwrap();
            let Shape3d::ConvexHull(h) = scaled.shape() else {
                panic!("expected ConvexHull");
            };
            let (indices, counts) = h.face_loops_flat();
            let reloaded =
                ConvexHull3d::from_verified_topology(h.vertices(), &indices, &counts, h.radius())
                    .unwrap();
            assert_hull_bit_exact(h, &reloaded, &alloc::format!("scaled_{scale:?}"));
        }
    }

    // General hulls: tetrahedron, rounded hull, FastSimdSat prism, LargeGjkEpa prism.
    let tetra = ConvexHull3d::try_from_points(
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        0.05,
    )
    .unwrap();
    let (ti, tc) = tetra.face_loops_flat();
    let tetra_rt =
        ConvexHull3d::from_verified_topology(tetra.vertices(), &ti, &tc, tetra.radius()).unwrap();
    assert_hull_bit_exact(&tetra, &tetra_rt, "rounded_tetra");

    for sides in [12usize, 50usize] {
        let mut pts = Vec::with_capacity(sides * 2);
        for i in 0..sides {
            let (s, c) = sin_cos(core::f32::consts::TAU * (i as f32) / (sides as f32));
            pts.push(Vec3::new(c, -0.5, s));
            pts.push(Vec3::new(c, 0.5, s));
        }
        let prism = ConvexHull3d::try_from_points(&pts, 0.0).unwrap();
        let (pi, pc) = prism.face_loops_flat();
        let rt = ConvexHull3d::from_verified_topology(prism.vertices(), &pi, &pc, 0.0).unwrap();
        assert_hull_bit_exact(&prism, &rt, &alloc::format!("prism_{sides}"));
    }

    // Hostile / malformed topology rejections.
    let good = ConvexHull3d::from_box(Vec3::splat(1.0)).unwrap();
    let (good_idx, good_cnt) = good.face_loops_flat();

    // 1. Inverted CW winding (reverse every face loop).
    let mut reversed_idx = Vec::new();
    let mut cur = 0usize;
    for &c in &good_cnt {
        let mut f = good_idx[cur..cur + c as usize].to_vec();
        f.reverse();
        reversed_idx.extend_from_slice(&f);
        cur += c as usize;
    }
    assert!(
        ConvexHull3d::from_verified_topology(good.vertices(), &reversed_idx, &good_cnt, 0.0)
            .is_err()
    );

    // 2. Non-planar / non-convex warped vertex (push corner 0 inward by 0.4 m -> breaks planarity).
    let mut warped_v = good.vertices().to_vec();
    warped_v[0] = Vec3::new(-0.6, -0.6, -0.6);
    assert!(ConvexHull3d::from_verified_topology(&warped_v, &good_idx, &good_cnt, 0.0).is_err());

    // 3. Mismatched counts vs indices length.
    assert_eq!(
        ConvexHull3d::from_verified_topology(
            good.vertices(),
            &good_idx[..good_idx.len() - 1],
            &good_cnt,
            0.0
        )
        .unwrap_err(),
        PhysicsError::InvalidParameter
    );

    // 4. Open mesh (drop last face).
    assert!(
        ConvexHull3d::from_verified_topology(good.vertices(), &good_idx[..20], &good_cnt[..5], 0.0)
            .is_err()
    );

    // 5. Out-of-bounds vertex index.
    let mut oob = good_idx.clone();
    oob[0] = 99;
    assert!(ConvexHull3d::from_verified_topology(good.vertices(), &oob, &good_cnt, 0.0).is_err());

    // 6. Non-finite vertex & negative radius.
    let mut nan_v = good.vertices().to_vec();
    nan_v[0].x = f32::NAN;
    assert_eq!(
        ConvexHull3d::from_verified_topology(&nan_v, &good_idx, &good_cnt, 0.0).unwrap_err(),
        PhysicsError::NonFinite
    );
    assert!(
        ConvexHull3d::from_verified_topology(good.vertices(), &good_idx, &good_cnt, -0.1).is_err()
    );

    // 7. Orphan unused vertex.
    let mut extra_v = good.vertices().to_vec();
    extra_v.push(Vec3::ZERO);
    assert!(ConvexHull3d::from_verified_topology(&extra_v, &good_idx, &good_cnt, 0.0).is_err());
}

// ---------------------------------------------------------------------------
// 4. N1: 200 m Needle Triangle & Parallel Cylinder vs TriMesh
// ---------------------------------------------------------------------------

#[test]
#[allow(clippy::excessive_precision)]
fn n1_needle_triangle_and_parallel_cylinder_precision() {
    // Case A (Jolt #1008): 200 m long needle triangle vs Capsule, Cylinder, TaperedCapsule.
    let v0 = Vec3::new(0.252283931, -172.936920, -0.093847394);
    let v1 = Vec3::new(0.242991686, 27.608593, -0.127187848);
    let v2 = Vec3::new(0.228017807, 27.608591, -0.140446782);
    let tri_n = (v1 - v0).cross(v2 - v0);
    let needle_mesh = Arc::new(TriMesh3d::try_new(vec![v0, v1, v2], vec![[0, 1, 2]]).unwrap());

    let shapes = [
        (
            "capsule",
            Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.3).unwrap()),
        ),
        (
            "cylinder",
            Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.3).unwrap()),
        ),
        (
            "tapered_capsule",
            Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.5, 0.3, 0.2).unwrap()),
        ),
    ];

    let mut out = Vec::new();
    for (name, shape) in &shapes {
        collide_shape_trimesh_3d(
            shape,
            Transform3::IDENTITY,
            &needle_mesh,
            Transform3::IDENTITY,
            0.0,
            SimdMode::Scalar4,
            &mut out,
        );
        assert!(
            !out.is_empty() && out[0].point_count >= 1,
            "{name} missed 200 m needle triangle"
        );
        let m = out[0];
        let p = m.points[0];
        let pen = -p.separation;
        assert!(
            pen > 0.0 && pen < 0.3,
            "{name} bad penetration {pen} on needle triangle: {m:?}"
        );
        let dist_ab = (p.local_anchor_a - p.local_anchor_b).length();
        assert!(
            dist_ab < 0.3,
            "{name} bogus far-out witness distance {dist_ab}: {m:?}"
        );
        assert!(
            m.normal.dot(tri_n) < 0.0,
            "{name} wrong normal sign vs needle triangle: {m:?}"
        );

        // Cross-SIMD bit-exactness across Scalar4 / Wide4 / Avx2.
        let mut mode_out = Vec::new();
        for &mode in MODES {
            collide_shape_trimesh_3d(
                shape,
                Transform3::IDENTITY,
                &needle_mesh,
                Transform3::IDENTITY,
                0.0,
                mode,
                &mut mode_out,
            );
            assert_eq!(mode_out, out, "{name} SIMD mismatch on needle ({mode:?})");
        }
    }

    // Case B (Jolt TestCollideParallelTriangleVsCylinder): 13 m parallel triangle vs Cylinder.
    let pv0 = Vec3::new(-42.7954292, -0.647318780, 12.4227943);
    let pv1 = Vec3::new(-29.9111290, -0.647318780, 12.4227943);
    let pv2 = Vec3::new(-42.7954292, -4.86970234, 12.4227943);
    let parallel_mesh = Arc::new(TriMesh3d::try_new(vec![pv0, pv1, pv2], vec![[0, 1, 2]]).unwrap());
    let cyl = Shape3d::Cylinder(Cylinder3d::try_new(0.85, 0.25).unwrap());

    // Exact Jolt edge-grazing speculative configuration (gap ≈ +0.176 mm < 1 mm speculative margin).
    collide_shape_trimesh_3d(
        &cyl,
        at(Vec3::new(-42.8155518, -4.32299995, 12.1734285)),
        &parallel_mesh,
        Transform3::IDENTITY,
        0.001,
        SimdMode::Scalar4,
        &mut out,
    );
    assert!(
        !out.is_empty() && out[0].point_count >= 1,
        "parallel cylinder missed"
    );
    assert!(
        -out[0].points[0].separation < 1.0e-4,
        "unexpected deep spike: {:?}",
        out[0]
    );
    assert!(
        abs_f32(out[0].normal.dot(Vec3::Z)) > 0.995,
        "parallel cylinder normal skewed: {:?}",
        out[0]
    );

    // Interior overlapping parallel cylinder against the same 13 m triangle.
    collide_shape_trimesh_3d(
        &cyl,
        at(Vec3::new(-42.0, -2.5, 12.1734285)),
        &parallel_mesh,
        Transform3::IDENTITY,
        0.001,
        SimdMode::Scalar4,
        &mut out,
    );
    assert!(!out.is_empty() && out[0].point_count >= 1);
    assert!(out[0].points[0].separation < 0.0);
    assert!(
        abs_f32(out[0].normal.dot(Vec3::Z)) > 0.999,
        "interior parallel normal: {:?}",
        out[0]
    );
}

// ---------------------------------------------------------------------------
// 5. C1: ShapeCast Initial-Overlap Geometric Normal & Degenerate Triangle Skip
// ---------------------------------------------------------------------------

#[test]
#[allow(clippy::excessive_precision)]
fn c1_shapecast_initial_overlap_away_and_degenerate_triangles() {
    // Case A (Jolt #2237): Overlapping Box(1,1,1) at +X face, sweeping AWAY (+X) and GRAZING (+Y).
    let target_box = Shape3d::Box(Box3d::try_new(Vec3::splat(1.0)).unwrap());
    let movers = [
        Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.3).unwrap()),
        Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap()),
        Shape3d::Box(Box3d::try_new(Vec3::splat(0.3)).unwrap()),
        Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.4, 0.3, 0.25).unwrap()),
    ];
    for mover in &movers {
        for d in [Vec3::X, Vec3::Y, Vec3::new(1.0, 1.0, 0.0)] {
            let hit = cast_shape_3d(
                mover,
                at(Vec3::new(1.1, 0.0, 0.0)),
                d,
                &target_box,
                Transform3::IDENTITY,
                1.0,
                SimdMode::Scalar4,
            )
            .expect("initial overlap must return hit");
            assert_eq!(hit.status, ShapeCastStatus::InitialOverlap);
            assert!(
                hit.contact_normal.dot(Vec3::X) > 0.99,
                "initial overlap normal must be +X (not -d={:?}): {hit:?}",
                -d
            );
            assert!(hit.separation < 0.0);
        }
    }

    // Case B (Jolt #886): Skinny triangle far from sphere must return None.
    let skinny_mesh = Shape3d::TriMesh(Arc::new(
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
            at(Vec3::new(14.8314590, 8.19055080, -4.30825043)),
            Vec3::new(-0.0988006592, 5.96046448e-8, 0.000732421875),
            &skinny_mesh,
            Transform3::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        )
        .is_none(),
        "Jolt #886 skinny triangle cast must not report a phantom hit"
    );

    // Decimal coordinates round to a sliver with nonzero area. Use exact
    // binary fractions for the separate zero-area construction case.
    for (triangle, expected_hit) in [
        (
            [
                Vec3::new(0.1, 0.2, 0.3),
                Vec3::new(1.1, 1.2, 1.3),
                Vec3::new(2.1, 2.2, 2.3),
            ],
            true,
        ),
        (
            [
                Vec3::new(0.125, 0.25, 0.375),
                Vec3::new(1.125, 1.25, 1.375),
                Vec3::new(2.125, 2.25, 2.375),
            ],
            false,
        ),
    ] {
        let degen_and_valid = Shape3d::TriMesh(Arc::new(
            TriMesh3d::try_new(
                vec![
                    triangle[0],
                    triangle[1],
                    triangle[2],
                    // Valid faraway anchor triangle so TriMesh3d::try_new succeeds even if line is kept.
                    Vec3::new(100.0, 0.0, 0.0),
                    Vec3::new(101.0, 0.0, 0.0),
                    Vec3::new(100.0, 0.0, 1.0),
                ],
                vec![[0, 1, 2], [3, 4, 5]],
            )
            .unwrap(),
        ));
        assert!(
            cast_shape_3d(
                &ball,
                at(Vec3::new(1.1, 2.0, 1.3)),
                Vec3::new(0.0, -2.0, 0.0),
                &degen_and_valid,
                Transform3::IDENTITY,
                1.0,
                SimdMode::Scalar4,
            )
            .is_some()
                == expected_hit,
            "construction and sweep must agree on {triangle:?}"
        );
    }

    // Jolt #2190: Perpendicular edge hit on IgnoreBackFaces triangle must NOT be wrongly culled.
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
        at(Vec3::new(-1.0, 0.0, 0.0)),
        Vec3::new(1.5, 0.0, 0.0),
        &one_sided,
        Transform3::IDENTITY,
        1.0,
        SimdMode::Scalar4,
    )
    .expect("perpendicular in-plane edge hit must not be culled as back-face");
    assert!(!edge_hit.back_face);
    assert!(edge_hit.contact_normal.dot(-Vec3::X) > 0.99);
}
