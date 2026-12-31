//! Track 1B 6-layer verification suite:
//! 1. Geometric through-hole & thin-shell corpus (Voxel vs MeshCut, raycasts, volume bloat).
//! 2. Permutation, winding & translation invariance.
//! 3. `CookedCompoundBlob` (`BARYXVHC` v1) roundtrip & hostile mutation corpus.
//! 4. `VhacdObserver` monotonic progress & cooperative cancellation.
//! 5. `sanitize_mesh` topology welding, sliver/duplicate cleanup, non-manifold & T-junction diagnostics.
//! 6. Budget limits & hostile inputs across both modes.

use baryx_foundation::{
    bvh::Ray3d,
    error::PhysicsError::*,
    hash::CanonicalHasher,
    math::{DVec3, Transform3, Vec3, max_f64, sin_cos},
    simd::SimdMode,
};
use baryx_geom3d::{
    ConvexHull3d, HullDispatchTier, MAX_FAST_HULL_EDGES, MAX_FAST_HULL_FACES,
    MAX_FAST_HULL_VERTICES, Shape3d, TriMesh3d, raycast_shape_3d,
};
use baryx_vhacd::{
    COOKED_COMPOUND_MAGIC, COOKED_COMPOUND_VERSION, CookedCompoundBlob, DecomposeMode, FillMode,
    SanitizeParams, VhacdObserver, VhacdOutput, VhacdParams, VhacdStage, decode_cooked_hulls,
    decompose_mesh, decompose_mesh_with_observer, decompose_trimesh_with_observer,
    encode_cooked_hulls, sanitize_mesh,
};
use core::f32::consts::{FRAC_PI_2, TAU};

mod split_baselines;

#[derive(Default, Clone)]
struct MeshFixture {
    vertices: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
}

impl MeshFixture {
    fn add_box(&mut self, lo: [f32; 3], hi: [f32; 3]) {
        let base = self.vertices.len() as u32;
        for i in 0..8 {
            let coord = |k: usize| if i & (1 << k) == 0 { lo[k] } else { hi[k] };
            self.vertices.push(Vec3::new(coord(0), coord(1), coord(2)));
        }
        // Outward CCW faces.
        for [a, b, c, d] in [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ] {
            self.triangles.extend([
                [base + a, base + b, base + c],
                [base + a, base + c, base + d],
            ]);
        }
    }

    fn signed_volume(&self) -> f64 {
        let mut sum = 0.0;
        for &[i0, i1, i2] in &self.triangles {
            let a = DVec3::from(self.vertices[i0 as usize]);
            let b = DVec3::from(self.vertices[i1 as usize]);
            let c = DVec3::from(self.vertices[i2 as usize]);
            sum += a.dot(b.cross(c));
        }
        (sum / 6.0).abs()
    }
}

fn build_torus(major_r: f32, minor_r: f32, major_seg: u32, minor_seg: u32) -> MeshFixture {
    let mut m = MeshFixture::default();
    for i in 0..minor_seg {
        let (s, c) = sin_cos(TAU * i as f32 / minor_seg as f32);
        let r = major_r + minor_r * c;
        let z = minor_r * s;
        for j in 0..major_seg {
            let (y, x) = sin_cos(TAU * j as f32 / major_seg as f32);
            m.vertices.push(Vec3::new(x * r, y * r, z));
            let k = (i + 1) % minor_seg;
            let l = (j + 1) % major_seg;
            m.triangles
                .push([i * major_seg + j, i * major_seg + l, k * major_seg + j]);
            m.triangles
                .push([k * major_seg + j, i * major_seg + l, k * major_seg + l]);
        }
    }
    m
}

fn build_arch() -> (MeshFixture, f64) {
    let mut m = MeshFixture::default();
    // Non-grid-aligned architectural arch (aspect ~5.5 <= 8.0 so coarse Voxel uses isotropic cells)
    // with wide doorway [0.45, 4.55] x [0.0, 4.25] x [0.0, 0.9].
    m.add_box([0.0, 0.0, 0.0], [0.45, 4.7, 0.9]);
    m.add_box([4.55, 0.0, 0.0], [5.0, 4.7, 0.9]);
    m.add_box([0.45, 4.25, 0.0], [4.55, 4.7, 0.9]);
    let vol = 2.0 * (0.45 * 4.7 * 0.9) + (4.1 * 0.45 * 0.9);
    (m, vol)
}

/// Closed thick-walled hemispherical bowl: outer radius `r_out`, inner radius `r_in`, `z in [-r_out, 0]`.
fn build_thin_walled_bowl(
    r_out: f32,
    r_in: f32,
    lat_steps: u32,
    lon_steps: u32,
) -> (MeshFixture, f64) {
    let mut m = MeshFixture::default();
    let mut add_hemi = |radius: f32, flip: bool| -> u32 {
        let base = m.vertices.len() as u32;
        // Ring 0 is the rim (z = 0, theta = 0); ring `lat_steps` is the bottom pole (z = -radius).
        for i in 0..lat_steps {
            let theta = FRAC_PI_2 * i as f32 / lat_steps as f32;
            let (s, c) = sin_cos(theta);
            let r = radius * c;
            let z = -radius * s;
            for j in 0..lon_steps {
                let (y, x) = sin_cos(TAU * j as f32 / lon_steps as f32);
                m.vertices.push(Vec3::new(x * r, y * r, z));
            }
        }
        let pole = m.vertices.len() as u32;
        m.vertices.push(Vec3::new(0.0, 0.0, -radius));

        for i in 0..lat_steps - 1 {
            for j in 0..lon_steps {
                let l = (j + 1) % lon_steps;
                let a = base + i * lon_steps + j;
                let b = base + i * lon_steps + l;
                let c = base + (i + 1) * lon_steps + j;
                let d = base + (i + 1) * lon_steps + l;
                if flip {
                    m.triangles.push([a, c, b]);
                    m.triangles.push([b, c, d]);
                } else {
                    m.triangles.push([a, b, c]);
                    m.triangles.push([b, d, c]);
                }
            }
        }
        let last_ring = base + (lat_steps - 1) * lon_steps;
        for j in 0..lon_steps {
            let l = (j + 1) % lon_steps;
            let a = last_ring + j;
            let b = last_ring + l;
            if flip {
                m.triangles.push([a, pole, b]);
            } else {
                m.triangles.push([a, b, pole]);
            }
        }
        base
    };

    let outer_rim = add_hemi(r_out, false);
    let inner_rim = add_hemi(r_in, true);
    // Stitch top rim annulus between outer_rim and inner_rim at z = 0.
    for j in 0..lon_steps {
        let l = (j + 1) % lon_steps;
        let o0 = outer_rim + j;
        let o1 = outer_rim + l;
        let i0 = inner_rim + j;
        let i1 = inner_rim + l;
        m.triangles.push([o0, i0, o1]);
        m.triangles.push([o1, i0, i1]);
    }

    let vol = m.signed_volume();
    (m, vol)
}

fn build_chair() -> (MeshFixture, f64) {
    let mut m = MeshFixture::default();
    m.add_box([0.0, 3.0, 0.0], [5.0, 4.0, 5.0]); // seat
    m.add_box([0.0, 4.0, 4.0], [5.0, 7.0, 5.0]); // backrest
    for x in [0.0, 4.0] {
        for z in [0.0, 4.0] {
            m.add_box([x, 0.0, z], [x + 1.0, 3.0, z + 1.0]); // 4 legs
        }
    }
    let vol = 25.0 + 15.0 + 4.0 * 3.0;
    (m, vol)
}

fn build_l_bracket() -> (MeshFixture, f64) {
    let mut m = MeshFixture::default();
    m.add_box([0.0, 0.0, 0.0], [0.55, 4.0, 0.7]);
    m.add_box([0.55, 0.0, 0.0], [4.0, 0.55, 0.7]);
    let vol = 0.55 * 4.0 * 0.7 + 3.45 * 0.55 * 0.7;
    (m, vol)
}

fn build_debris_1000() -> MeshFixture {
    let mut m = MeshFixture::default();
    for x in 0..10 {
        for y in 0..10 {
            for z in 0..10 {
                let p = [x as f32, y as f32, z as f32];
                m.add_box(p, [p[0] + 0.3, p[1] + 0.3, p[2] + 0.3]);
            }
        }
    }
    m
}

fn build_pinhole_non_manifold_arch() -> MeshFixture {
    let (mut m, _) = build_arch();
    // Remove 1 triangle (pinhole crack) on the lintel.
    m.triangles.pop();
    // Attach a non-manifold fin sharing an existing vertical edge on the left pillar.
    let base = m.vertices.len() as u32;
    m.vertices.extend([
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::new(-0.3, 2.0, -0.2),
    ]);
    m.triangles.push([base, base + 1, base + 2]);
    // Duplicate an edge with 3 incident triangles (non-manifold).
    m.triangles.push([base, base + 1, 2]);
    m
}

fn assert_valid_output(out: &VhacdOutput, params: &VhacdParams) {
    assert!(
        !out.hulls.is_empty() && out.hulls.len() <= params.max_convex_hulls,
        "hull count {} outside 1..={}",
        out.hulls.len(),
        params.max_convex_hulls
    );
    assert!(out.total_volume.is_finite() && out.total_volume > 0.0);
    assert!(out.total_concavity.is_finite() && out.total_concavity >= 0.0);
    for h in &out.hulls {
        assert!(h.vertices().len() >= 4 && h.vertices().len() <= params.max_vertices_per_hull);
        assert!(h.vertices().iter().all(|v| v.is_finite()));
        assert_eq!(h.radius(), params.convex_radius);
        assert!(h.unit_mass().mass > 0.0 && h.centroid().is_finite());
        if params.enforce_fast_sat_tier {
            assert_eq!(h.tier(), HullDispatchTier::FastSimdSat);
            assert!(h.vertices().len() <= MAX_FAST_HULL_VERTICES);
            assert!(h.faces().len() <= MAX_FAST_HULL_FACES);
            assert!(h.half_edges().len() / 2 <= MAX_FAST_HULL_EDGES);
        }
    }
}

fn ray_hits_any_hull(hulls: &[ConvexHull3d], origin: Vec3, dir: Vec3, max_t: f32) -> bool {
    let ray = Ray3d { origin, dir, max_t };
    hulls.iter().any(|h| {
        raycast_shape_3d(
            &Shape3d::ConvexHull(h.clone().into()),
            Transform3::IDENTITY,
            ray,
            SimdMode::Scalar4,
        )
        .is_some()
    })
}

fn canonical_output_digest(out: &VhacdOutput, shift: Vec3) -> [u8; 32] {
    let mut h = CanonicalHasher::new("baryx.vhacd.test.v1");
    h.push_u32(out.hulls.len() as u32);
    for hull in &out.hulls {
        h.push_u32(hull.vertices().len() as u32);
        h.push_u32(hull.faces().len() as u32);
        h.push_u32(hull.half_edges().len() as u32);
        let mut verts: Vec<Vec3> = hull.vertices().iter().map(|&v| v - shift).collect();
        verts.sort_unstable_by(|a, b| {
            a.x.total_cmp(&b.x)
                .then(a.y.total_cmp(&b.y))
                .then(a.z.total_cmp(&b.z))
        });
        for v in verts {
            h.push_vec3(v).unwrap();
        }
        h.push_f32(hull.unit_mass().mass).unwrap();
    }
    h.finalize()
}

// =============================================================================
// LAYER 1: Geometric Through-Hole & Thin-Shell Corpus (Voxel vs MeshCut)
// =============================================================================

#[test]
fn layer1_through_hole_and_thin_shell_corpus_voxel_vs_meshcut() {
    // 1. Torus: raycast through center hole must get 0 hits in BOTH modes.
    let torus = build_torus(2.0, 0.65, 24, 14);
    let torus_vol = torus.signed_volume();
    let torus_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: 20,
        max_convex_hulls: 16,
        ..Default::default()
    };
    let torus_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 16,
        hausdorff_threshold: 0.04,
        ..Default::default()
    };
    let torus_voxel =
        decompose_mesh(&torus.vertices, &torus.triangles, &torus_voxel_params).unwrap();
    let torus_cut = decompose_mesh(&torus.vertices, &torus.triangles, &torus_cut_params).unwrap();
    assert_valid_output(&torus_voxel, &torus_voxel_params);
    assert_valid_output(&torus_cut, &torus_cut_params);
    assert!(
        torus_cut.total_volume / torus_vol < torus_voxel.total_volume / torus_vol,
        "MeshCut {} vs Voxel {}",
        torus_cut.total_volume / torus_vol,
        torus_voxel.total_volume / torus_vol
    );
    for offset in [
        Vec3::ZERO,
        Vec3::new(0.4, 0.0, 0.0),
        Vec3::new(-0.4, 0.0, 0.0),
        Vec3::new(0.0, 0.4, 0.0),
        Vec3::new(0.0, -0.4, 0.0),
    ] {
        assert!(
            !ray_hits_any_hull(
                &torus_voxel.hulls,
                offset + Vec3::new(0.0, 0.0, -3.0),
                Vec3::Z,
                6.0
            ),
            "Voxel torus plugged center hole at {offset:?}"
        );
        assert!(
            !ray_hits_any_hull(
                &torus_cut.hulls,
                offset + Vec3::new(0.0, 0.0, -3.0),
                Vec3::Z,
                6.0
            ),
            "MeshCut torus plugged center hole at {offset:?}"
        );
    }
    // Sanity: ray hitting solid tube at x = 2.0 MUST hit!
    assert!(ray_hits_any_hull(
        &torus_cut.hulls,
        Vec3::new(2.0, 0.0, -3.0),
        Vec3::Z,
        6.0
    ));
    println!(
        "[METRIC] Torus (exact={torus_vol:.3}): Voxel hulls={} vol={:.3} bloat={:.3}x conc={:.4} | MeshCut hulls={} vol={:.3} bloat={:.3}x conc={:.4}",
        torus_voxel.hulls.len(),
        torus_voxel.total_volume,
        torus_voxel.total_volume / torus_vol,
        torus_voxel.total_concavity,
        torus_cut.hulls.len(),
        torus_cut.total_volume,
        torus_cut.total_volume / torus_vol,
        torus_cut.total_concavity,
    );
    assert!(
        [&torus_cut, &torus_voxel]
            .iter()
            .all(|out| (out.total_volume / torus_vol - 1.).abs() < 0.2),
        "both methods must approximate the exact torus volume"
    );

    // 2. Both pipelines should recover the doorway and the exact arch volume.
    let (arch, arch_vol) = build_arch();
    let arch_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: 16,
        max_convex_hulls: 8,
        ..Default::default()
    };
    let arch_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 8,
        hausdorff_threshold: 0.03,
        ..Default::default()
    };
    let arch_voxel = decompose_mesh(&arch.vertices, &arch.triangles, &arch_voxel_params).unwrap();
    let arch_cut = decompose_mesh(&arch.vertices, &arch.triangles, &arch_cut_params).unwrap();
    assert_valid_output(&arch_voxel, &arch_voxel_params);
    assert_valid_output(&arch_cut, &arch_cut_params);
    for x in [1.2_f32, 2.5, 3.8] {
        for y in [0.5_f32, 2.0, 3.5] {
            assert!(
                !ray_hits_any_hull(&arch_voxel.hulls, Vec3::new(x, y, -2.0), Vec3::Z, 4.0),
                "Voxel arch plugged doorway at ({x}, {y})"
            );
            assert!(
                !ray_hits_any_hull(&arch_cut.hulls, Vec3::new(x, y, -2.0), Vec3::Z, 4.0),
                "MeshCut arch plugged doorway at ({x}, {y})"
            );
        }
    }
    assert!(ray_hits_any_hull(
        &arch_cut.hulls,
        Vec3::new(0.25, 2.0, -2.0),
        Vec3::Z,
        4.0
    ));
    assert!(ray_hits_any_hull(
        &arch_cut.hulls,
        Vec3::new(2.5, 4.45, -2.0),
        Vec3::Z,
        4.0
    ));
    let arch_voxel_bloat = arch_voxel.total_volume / arch_vol;
    let arch_cut_bloat = arch_cut.total_volume / arch_vol;
    println!(
        "[METRIC] Arch (exact={arch_vol:.3}): Voxel hulls={} vol={:.3} bloat={arch_voxel_bloat:.3}x conc={:.4} | MeshCut hulls={} vol={:.3} bloat={arch_cut_bloat:.3}x conc={:.4}",
        arch_voxel.hulls.len(),
        arch_voxel.total_volume,
        arch_voxel.total_concavity,
        arch_cut.hulls.len(),
        arch_cut.total_volume,
        arch_cut.total_concavity,
    );
    assert!(
        (arch_cut_bloat - 1.).abs() < 0.01 && (arch_voxel_bloat - 1.).abs() < 0.01,
        "arch volume mismatch"
    );

    // 3. Both approximations must bound volume inflation on the thin-walled bowl.
    let (bowl, bowl_vol) = build_thin_walled_bowl(2.0, 1.85, 8, 16);
    let bowl_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: 18,
        max_convex_hulls: 16,
        ..Default::default()
    };
    let bowl_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 16,
        hausdorff_threshold: 0.05,
        ..Default::default()
    };
    let bowl_voxel = decompose_mesh(&bowl.vertices, &bowl.triangles, &bowl_voxel_params).unwrap();
    let bowl_cut = decompose_mesh(&bowl.vertices, &bowl.triangles, &bowl_cut_params).unwrap();
    assert_valid_output(&bowl_voxel, &bowl_voxel_params);
    assert_valid_output(&bowl_cut, &bowl_cut_params);
    // Horizontal ray across interior cavity at z = -0.5 must NOT hit near center (stop short of walls).
    assert!(
        !ray_hits_any_hull(&bowl_cut.hulls, Vec3::new(-0.8, 0.0, -0.5), Vec3::X, 1.6),
        "MeshCut bowl plugged upper cavity!"
    );
    // Vertical ray from above straight down into bowl interior stops only at the bottom wall (z ~ -1.85),
    // NOT at the rim (z = 0.0)!
    let down_ray = Ray3d {
        origin: Vec3::new(0.0, 0.0, 1.0),
        dir: -Vec3::Z,
        max_t: 4.0,
    };
    let min_hit_t = bowl_cut
        .hulls
        .iter()
        .filter_map(|h| {
            raycast_shape_3d(
                &Shape3d::ConvexHull(h.clone().into()),
                Transform3::IDENTITY,
                down_ray,
                SimdMode::Scalar4,
            )
            .map(|hit| hit.t)
        })
        .fold(f32::INFINITY, |a, b| if a < b { a } else { b });
    assert!(
        min_hit_t > 2.2,
        "MeshCut bowl rim was plugged (downward ray hit at t={min_hit_t}, expected > 2.2 near bottom z=-1.85)"
    );
    let bowl_voxel_bloat = bowl_voxel.total_volume / bowl_vol;
    let bowl_cut_bloat = bowl_cut.total_volume / bowl_vol;
    println!(
        "[METRIC] ThinBowl (exact={bowl_vol:.3}): Voxel hulls={} vol={:.3} bloat={bowl_voxel_bloat:.3}x conc={:.4} | MeshCut hulls={} vol={:.3} bloat={bowl_cut_bloat:.3}x conc={:.4}",
        bowl_voxel.hulls.len(),
        bowl_voxel.total_volume,
        bowl_voxel.total_concavity,
        bowl_cut.hulls.len(),
        bowl_cut.total_volume,
        bowl_cut.total_concavity,
    );
    assert!(
        (1.0..2.25).contains(&bowl_cut_bloat) && (1.0..2.25).contains(&bowl_voxel_bloat),
        "excessive bowl volume"
    );

    // 4. Chair-frame & L-bracket.
    let (chair, chair_vol) = build_chair();
    let chair_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: 24,
        max_convex_hulls: 12,
        ..Default::default()
    };
    let chair_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 12,
        hausdorff_threshold: 0.03,
        ..Default::default()
    };
    let chair_voxel =
        decompose_mesh(&chair.vertices, &chair.triangles, &chair_voxel_params).unwrap();
    let chair_cut = decompose_mesh(&chair.vertices, &chair.triangles, &chair_cut_params).unwrap();
    assert_valid_output(&chair_voxel, &chair_voxel_params);
    assert_valid_output(&chair_cut, &chair_cut_params);
    assert!(!ray_hits_any_hull(
        &chair_cut.hulls,
        Vec3::new(2.5, 1.5, -1.0),
        Vec3::Z,
        7.0
    ));
    assert!(!ray_hits_any_hull(
        &chair_cut.hulls,
        Vec3::new(2.5, 5.5, -1.0),
        Vec3::Z,
        4.5
    ));
    println!(
        "[METRIC] Chair (exact={chair_vol:.3}): Voxel hulls={} vol={:.3} bloat={:.3}x conc={:.4} | MeshCut hulls={} vol={:.3} bloat={:.3}x conc={:.4}",
        chair_voxel.hulls.len(),
        chair_voxel.total_volume,
        chair_voxel.total_volume / chair_vol,
        chair_voxel.total_concavity,
        chair_cut.hulls.len(),
        chair_cut.total_volume,
        chair_cut.total_volume / chair_vol,
        chair_cut.total_concavity,
    );
    assert!(chair_cut.total_volume < chair_voxel.total_volume);
    assert!(
        [&chair_voxel, &chair_cut]
            .iter()
            .all(|out| (out.total_volume / chair_vol - 1.).abs() < 0.1),
        "chair volume mismatch"
    );

    let (l_br, l_vol) = build_l_bracket();
    let l_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: 18,
        max_convex_hulls: 8,
        ..Default::default()
    };
    let l_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 8,
        hausdorff_threshold: 0.03,
        ..Default::default()
    };
    let l_voxel = decompose_mesh(&l_br.vertices, &l_br.triangles, &l_voxel_params).unwrap();
    let l_cut = decompose_mesh(&l_br.vertices, &l_br.triangles, &l_cut_params).unwrap();
    assert_valid_output(&l_voxel, &l_voxel_params);
    assert_valid_output(&l_cut, &l_cut_params);
    assert!(!ray_hits_any_hull(
        &l_cut.hulls,
        Vec3::new(2.0, 2.0, -1.0),
        Vec3::Z,
        3.0
    ));
    println!(
        "[METRIC] L-Bracket (exact={l_vol:.3}): Voxel hulls={} vol={:.3} bloat={:.3}x conc={:.4} | MeshCut hulls={} vol={:.3} bloat={:.3}x conc={:.4}",
        l_voxel.hulls.len(),
        l_voxel.total_volume,
        l_voxel.total_volume / l_vol,
        l_voxel.total_concavity,
        l_cut.hulls.len(),
        l_cut.total_volume,
        l_cut.total_volume / l_vol,
        l_cut.total_concavity,
    );
    assert!(
        [&l_cut, &l_voxel]
            .iter()
            .all(|out| (out.total_volume / l_vol - 1.).abs() < 0.01),
        "L-bracket volume mismatch"
    );

    // 5. 1,000 debris islands in BOTH modes.
    let debris = build_debris_1000();
    let d_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: 36,
        max_convex_hulls: 24,
        ..Default::default()
    };
    let d_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 24,
        ..Default::default()
    };
    let d_voxel = decompose_mesh(&debris.vertices, &debris.triangles, &d_voxel_params).unwrap();
    let d_cut = decompose_mesh(&debris.vertices, &debris.triangles, &d_cut_params).unwrap();
    let d_cut_repeat = decompose_mesh(&debris.vertices, &debris.triangles, &d_cut_params).unwrap();
    assert_valid_output(&d_voxel, &d_voxel_params);
    assert_valid_output(&d_cut, &d_cut_params);
    assert_eq!(
        canonical_output_digest(&d_cut, Vec3::ZERO),
        canonical_output_digest(&d_cut_repeat, Vec3::ZERO)
    );
    println!(
        "[METRIC] Debris1000: Voxel hulls={} vol={:.3} conc={:.4} | MeshCut hulls={} vol={:.3} conc={:.4}",
        d_voxel.hulls.len(),
        d_voxel.total_volume,
        d_voxel.total_concavity,
        d_cut.hulls.len(),
        d_cut.total_volume,
        d_cut.total_concavity,
    );

    // 6. Pinhole non-manifold mesh in BOTH modes.
    let pinhole = build_pinhole_non_manifold_arch();
    let p_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: 28,
        fill_mode: FillMode::RaycastParity,
        max_convex_hulls: 8,
        ..Default::default()
    };
    let p_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 8,
        hausdorff_threshold: 0.04,
        ..Default::default()
    };
    let p_voxel = decompose_mesh(&pinhole.vertices, &pinhole.triangles, &p_voxel_params).unwrap();
    let p_cut = decompose_mesh(&pinhole.vertices, &pinhole.triangles, &p_cut_params).unwrap();
    assert_valid_output(&p_voxel, &p_voxel_params);
    assert_valid_output(&p_cut, &p_cut_params);
    assert!(!ray_hits_any_hull(
        &p_cut.hulls,
        Vec3::new(2.5, 2.0, -2.0),
        Vec3::Z,
        4.0
    ));
}

// =============================================================================
// LAYER 2: Permutation, Winding & Translation Invariance
// =============================================================================

#[test]
fn layer2_permutation_winding_and_translation_invariance() {
    let (base_mesh, _) = build_chair();
    let shift = Vec3::new(12.5, -7.25, 31.0);

    // Deterministically shuffle vertices, shuffle triangles, flip ~50% triangle windings, and translate.
    let mut state = 0x5EED_1234_ABCD_EF01_u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let nv = base_mesh.vertices.len();
    let mut v_perm: Vec<usize> = (0..nv).collect();
    for i in (1..nv).rev() {
        let j = (next_u64() as usize) % (i + 1);
        v_perm.swap(i, j);
    }
    let mut inv_perm = vec![0u32; nv];
    let mut shuffled_verts = Vec::with_capacity(nv);
    for (new_idx, &old_idx) in v_perm.iter().enumerate() {
        inv_perm[old_idx] = new_idx as u32;
        shuffled_verts.push(base_mesh.vertices[old_idx] + shift);
    }

    let mut shuffled_tris: Vec<[u32; 3]> = base_mesh
        .triangles
        .iter()
        .map(|&[a, b, c]| {
            let mut t = [
                inv_perm[a as usize],
                inv_perm[b as usize],
                inv_perm[c as usize],
            ];
            if next_u64() & 1 == 1 {
                t.swap(1, 2);
            }
            t
        })
        .collect();
    for i in (1..shuffled_tris.len()).rev() {
        let j = (next_u64() as usize) % (i + 1);
        shuffled_tris.swap(i, j);
    }

    for mode in [DecomposeMode::Voxel, DecomposeMode::MeshCut] {
        // resolution = 28 gives exact dyadic voxel_size = 7.0 / 28 = 0.25 on the 5x7x5 chair,
        // so both Voxel and MeshCut must match bit-for-bit after shuffle + winding flip + translation!
        let params = VhacdParams {
            mode,
            resolution: 28,
            max_convex_hulls: 12,
            hausdorff_threshold: 0.03,
            ..Default::default()
        };
        let expected = decompose_mesh(&base_mesh.vertices, &base_mesh.triangles, &params).unwrap();
        let transformed = decompose_mesh(&shuffled_verts, &shuffled_tris, &params).unwrap();

        assert_eq!(
            expected.hulls.len(),
            transformed.hulls.len(),
            "mode={mode:?}"
        );
        assert_eq!(
            expected.total_volume.to_bits(),
            transformed.total_volume.to_bits(),
            "mode={mode:?} volume mismatch: {} vs {}",
            expected.total_volume,
            transformed.total_volume
        );
        assert_eq!(
            canonical_output_digest(&expected, Vec3::ZERO),
            canonical_output_digest(&transformed, shift),
            "mode={mode:?} canonical digest diverged after shuffle + winding flip + translation"
        );
    }
}

// =============================================================================
// LAYER 3: CookedCompoundBlob (BARYXVHC v1) Roundtrip & Hostile Corpus
// =============================================================================

#[test]
fn layer3_cooked_compound_blob_roundtrip_and_hostile_corpus() {
    let (arch, _) = build_arch();
    for mode in [DecomposeMode::Voxel, DecomposeMode::MeshCut] {
        let params = VhacdParams {
            mode,
            resolution: 24,
            max_convex_hulls: 8,
            convex_radius: 0.02,
            ..Default::default()
        };
        let output = decompose_mesh(&arch.vertices, &arch.triangles, &params).unwrap();
        let blob = CookedCompoundBlob::encode(&output).unwrap();
        assert_eq!(&blob.as_bytes()[..8], COOKED_COMPOUND_MAGIC);
        assert_eq!(
            u32::from_le_bytes(blob.as_bytes()[8..12].try_into().unwrap()),
            COOKED_COMPOUND_VERSION
        );
        let decoded = blob.decode().unwrap();
        assert_eq!(output.hulls.len(), decoded.hulls.len());
        assert_eq!(output.voxel_count, decoded.voxel_count);
        assert_eq!(output.grid_dims, decoded.grid_dims);
        assert_eq!(output.voxel_size.to_bits(), decoded.voxel_size.to_bits());
        assert_eq!(
            output.total_volume.to_bits(),
            decoded.total_volume.to_bits()
        );
        assert_eq!(
            output.total_concavity.to_bits(),
            decoded.total_concavity.to_bits()
        );
        for (a, b) in output.hulls.iter().zip(&decoded.hulls) {
            assert_eq!(a.tier(), HullDispatchTier::FastSimdSat);
            assert_eq!(b.tier(), HullDispatchTier::FastSimdSat);
            assert_eq!(a.radius().to_bits(), b.radius().to_bits());
            assert_eq!(a.vertices().len(), b.vertices().len());
            for (va, vb) in a.vertices().iter().zip(b.vertices()) {
                assert_eq!(va.x.to_bits(), vb.x.to_bits());
                assert_eq!(va.y.to_bits(), vb.y.to_bits());
                assert_eq!(va.z.to_bits(), vb.z.to_bits());
            }
            assert_eq!(a.planes().len(), b.planes().len());
            for (pa, pb) in a.planes().iter().zip(b.planes()) {
                assert_eq!(pa.normal.x.to_bits(), pb.normal.x.to_bits());
                assert_eq!(pa.normal.y.to_bits(), pb.normal.y.to_bits());
                assert_eq!(pa.normal.z.to_bits(), pb.normal.z.to_bits());
                assert_eq!(pa.offset.to_bits(), pb.offset.to_bits());
            }
            assert_eq!(a.faces(), b.faces());
            assert_eq!(a.half_edges(), b.half_edges());
            assert_eq!(a.unit_mass(), b.unit_mass());
        }
        // Re-encoding decoded output must produce byte-identical wire image.
        let reencoded = encode_cooked_hulls(&decoded).unwrap();
        assert_eq!(blob.as_bytes(), reencoded.as_slice());
        assert!(CookedCompoundBlob::from_bytes(reencoded).is_ok());
    }

    // Hostile rejection tests on a valid encoded archive.
    let output = decompose_mesh(
        &arch.vertices,
        &arch.triangles,
        &VhacdParams {
            mode: DecomposeMode::MeshCut,
            ..Default::default()
        },
    )
    .unwrap();
    let valid = encode_cooked_hulls(&output).unwrap();

    // Wrong magic -> BinarySchema.
    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(decode_cooked_hulls(&bad_magic).unwrap_err(), BinarySchema);

    // Wrong version -> BinarySchema.
    let mut bad_ver = valid.clone();
    bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(decode_cooked_hulls(&bad_ver).unwrap_err(), BinarySchema);

    // Truncated slices -> BinaryMalformed.
    for len in [
        0,
        1,
        7,
        8,
        11,
        12,
        63,
        64,
        95,
        valid.len() / 2,
        valid.len() - 1,
    ] {
        assert_eq!(
            decode_cooked_hulls(&valid[..len]).unwrap_err(),
            BinaryMalformed,
            "truncated len={len}"
        );
    }
    // Trailing garbage byte -> BinaryMalformed.
    let mut trailing = valid.clone();
    trailing.push(0xAA);
    assert_eq!(decode_cooked_hulls(&trailing).unwrap_err(), BinaryMalformed);

    // Single-bit flips in header metadata, hull payload, and checksum -> BinaryChecksum.
    for &byte_idx in &[12, 16, 20, 44, 64, 80, valid.len() - 1, valid.len() - 16] {
        let mut flipped = valid.clone();
        flipped[byte_idx] ^= 0x01;
        assert_eq!(
            decode_cooked_hulls(&flipped).unwrap_err(),
            BinaryChecksum,
            "bit flip at byte {byte_idx}"
        );
    }

    // Unsigned OOM-bomb header with inflated payload_len -> BinaryMalformed (never allocates!).
    let mut oom_header = vec![0u8; 96];
    oom_header[..8].copy_from_slice(COOKED_COMPOUND_MAGIC);
    oom_header[8..12].copy_from_slice(&COOKED_COMPOUND_VERSION.to_le_bytes());
    oom_header[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    oom_header[60..64].copy_from_slice(&u32::MAX.to_le_bytes());
    let oom_err = decode_cooked_hulls(&oom_header).unwrap_err();
    assert!(
        matches!(oom_err, BinaryMalformed | CapacityExceeded),
        "unexpected OOM error {oom_err:?}"
    );

    // 1,000 deterministically mutated hostile buffers: zero panics guaranteed!
    let mut rng = 0xDEAD_BEEF_CAFE_BABE_u64;
    let mut next = || {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for case in 0..1000 {
        let mut buf = valid.clone();
        match case % 4 {
            0 => {
                // Random byte flip
                let idx = (next() as usize) % buf.len();
                buf[idx] ^= (next() as u8) | 1;
            }
            1 => {
                // Random truncation
                let new_len = (next() as usize) % buf.len();
                buf.truncate(new_len);
            }
            2 => {
                // Random multi-byte overwrite
                let pos = (next() as usize) % buf.len().saturating_sub(4).max(1);
                let val = (next() as u32).to_le_bytes();
                for k in 0..4 {
                    if pos + k < buf.len() {
                        buf[pos + k] = val[k];
                    }
                }
            }
            _ => {
                // Completely random slice
                let len = (next() as usize) % 256;
                buf = (0..len).map(|_| next() as u8).collect();
            }
        }
        let _ = decode_cooked_hulls(&buf);
    }
}

// =============================================================================
// LAYER 4: Observer Progress Monotonicity & Cancellation
// =============================================================================

struct RecordingObserver {
    events: Vec<(f32, VhacdStage)>,
    cancel_on_call: Option<usize>,
    cancel_on_stage: Option<VhacdStage>,
}

impl RecordingObserver {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            cancel_on_call: None,
            cancel_on_stage: None,
        }
    }
}

impl VhacdObserver for RecordingObserver {
    fn on_progress(&mut self, fraction: f32, stage: VhacdStage) -> bool {
        self.events.push((fraction, stage));
        if let Some(n) = self.cancel_on_call
            && self.events.len() >= n
        {
            return false;
        }
        if let Some(s) = self.cancel_on_stage
            && stage == s
        {
            return false;
        }
        true
    }
}

#[test]
fn layer4_observer_monotonicity_and_cancellation() {
    let torus = build_torus(2.0, 0.65, 20, 12);

    for mode in [DecomposeMode::Voxel, DecomposeMode::MeshCut] {
        let params = VhacdParams {
            mode,
            resolution: 20,
            max_convex_hulls: 8,
            ..Default::default()
        };

        // 1. Full run: strictly monotonic in [0.0, 1.0], reaches 1.0, hits expected stages.
        let mut rec = RecordingObserver::new();
        let out =
            decompose_mesh_with_observer(&torus.vertices, &torus.triangles, &params, &mut rec)
                .unwrap()
                .expect("uncancelled run must return Some");
        assert_valid_output(&out, &params);
        assert!(
            rec.events.len() >= 5,
            "mode={mode:?} too few progress events"
        );
        assert_eq!(rec.events.first().unwrap().0, 0.0);
        assert_eq!(rec.events.last().unwrap().0, 1.0);
        for w in rec.events.windows(2) {
            assert!(
                w[0].0 >= 0.0 && w[0].0 <= w[1].0 && w[1].0 <= 1.0,
                "non-monotonic progress in {mode:?}: {:?} -> {:?}",
                w[0],
                w[1]
            );
        }
        assert!(rec.events.iter().any(|&(_, s)| s == VhacdStage::Sanitize));
        assert!(rec.events.iter().any(|&(_, s)| s == VhacdStage::Split));
        assert!(rec.events.iter().any(|&(_, s)| s == VhacdStage::Merge));
        assert!(rec.events.iter().any(|&(_, s)| s == VhacdStage::Cook));

        // 2. Cancel on step 1 -> returns Ok(None) immediately with exactly 1 callback.
        let mut cancel_first = RecordingObserver::new();
        cancel_first.cancel_on_call = Some(1);
        let res = decompose_mesh_with_observer(
            &torus.vertices,
            &torus.triangles,
            &params,
            &mut cancel_first,
        )
        .unwrap();
        assert!(res.is_none());
        assert_eq!(cancel_first.events.len(), 1);

        // 3. Cancel mid-split -> returns Ok(None) promptly without reaching Cook.
        let mut cancel_split = RecordingObserver::new();
        cancel_split.cancel_on_stage = Some(VhacdStage::Split);
        let res = decompose_mesh_with_observer(
            &torus.vertices,
            &torus.triangles,
            &params,
            &mut cancel_split,
        )
        .unwrap();
        assert!(res.is_none());
        assert!(
            !cancel_split
                .events
                .iter()
                .any(|&(_, s)| s == VhacdStage::Cook)
        );
    }

    // 4. Verify decompose_trimesh_with_observer entry point.
    let (arch, _) = build_arch();
    let trimesh = TriMesh3d::try_new(arch.vertices, arch.triangles).unwrap();
    let mut rec = RecordingObserver::new();
    let out = decompose_trimesh_with_observer(
        &trimesh,
        &VhacdParams {
            mode: DecomposeMode::MeshCut,
            ..Default::default()
        },
        &mut rec,
    )
    .unwrap()
    .unwrap();
    assert!(!out.hulls.is_empty());
    assert_eq!(rec.events.last().unwrap().0, 1.0);
}

// =============================================================================
// LAYER 5: Sanitizer Diagnostics
// =============================================================================

#[test]
fn layer5_sanitizer_welding_cleanup_and_topology_diagnostics() {
    // Build a mesh containing:
    // - 2 near-duplicate vertices straddling x = 0 (within weld_tolerance = 1e-4)
    // - 1 degenerate sliver triangle (collinear / tiny area)
    // - 1 collapsed-index triangle
    // - 2 duplicate faces (1 exact, 1 reversed winding)
    // - 1 non-manifold edge (3 triangles sharing edge (0, 1))
    // - 1 T-junction (vertex at midpoint (0.5, 0.0, 0.0) lying strictly on edge (0, 1))
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),     // 0
        Vec3::new(1.0, 0.0, 0.0),     // 1
        Vec3::new(0.0, 1.0, 0.0),     // 2
        Vec3::new(-1.0e-5, 0.0, 0.0), // 3 -> welds with 0!
        Vec3::new(0.5, 0.0, 0.0),     // 4 -> T-junction strictly inside edge (0, 1)!
        Vec3::new(0.5, -1.0, 0.0),    // 5
        Vec3::new(0.0, 0.0, 1.0),     // 6 -> 3rd triangle on edge (0, 1) (non-manifold!)
        Vec3::new(0.5, 0.0, 1.0e-12), // 7 -> sliver vertex (also near 4)
    ];
    let tris = vec![
        [0, 1, 2], // main tri A (uses edge (0, 1))
        [3, 1, 2], // duplicate of A after welding 3 -> 0!
        [1, 0, 2], // reversed duplicate of A!
        [0, 1, 6], // 2nd tri on edge (0, 1)
        [0, 1, 5], // 3rd tri on edge (0, 1) -> non-manifold edge!
        [4, 1, 5], // uses midpoint vertex 4 (which sits on edge (0, 1) -> T-junction!)
        [0, 3, 2], // collapses to [0, 0, 2] after weld -> degenerate!
        [0, 4, 7], // ultra-thin sliver -> degenerate!
    ];

    let params = SanitizeParams {
        weld_tolerance: 1.0e-4,
        min_triangle_area: 1.0e-8,
        t_junction_tolerance: 1.0e-3,
        remove_duplicate_faces: true,
    };

    let (out_v, out_t, diag) = sanitize_mesh(&verts, &tris, &params).unwrap();
    assert_eq!(diag.input_vertices, 8);
    assert_eq!(diag.input_triangles, 8);
    assert!(
        diag.welded_vertices >= 2,
        "expected vertices 3->0 and 7->4 welded, got {}",
        diag.welded_vertices
    );
    assert_eq!(diag.degenerate_triangles_removed, 2);
    assert_eq!(diag.duplicate_triangles_removed, 2);
    assert_eq!(diag.output_triangles, 4);
    assert_eq!(out_t.len(), 4);
    assert_eq!(out_v.len(), diag.output_vertices);
    assert!(
        diag.non_manifold_edges >= 1,
        "expected non-manifold edge (0, 1)"
    );
    assert!(
        diag.boundary_edges >= 1,
        "open sheet should have boundary edges"
    );
    assert!(
        diag.t_junction_count >= 1,
        "expected T-junction from midpoint vertex 4 on edge (0, 1), got {}",
        diag.t_junction_count
    );

    // Order-independence: reversing vertex order must produce identical diagnostics and vertex set.
    let rev_verts: Vec<Vec3> = verts.iter().rev().copied().collect();
    let nv = verts.len() as u32;
    let rev_tris: Vec<[u32; 3]> = tris
        .iter()
        .map(|&[a, b, c]| [nv - 1 - a, nv - 1 - b, nv - 1 - c])
        .collect();
    let (out_v2, out_t2, diag2) = sanitize_mesh(&rev_verts, &rev_tris, &params).unwrap();
    assert_eq!(diag, diag2);
    assert_eq!(out_v, out_v2);
    assert_eq!(out_t.len(), out_t2.len());

    // Error rejection.
    assert_eq!(
        sanitize_mesh(&[Vec3::new(f32::NAN, 0.0, 0.0)], &[], &params).unwrap_err(),
        NonFinite
    );
    assert_eq!(
        sanitize_mesh(&[Vec3::ZERO, Vec3::X, Vec3::Y], &[[0, 1, 9]], &params).unwrap_err(),
        InvalidParameter
    );
    assert_eq!(
        sanitize_mesh(
            &[],
            &[],
            &SanitizeParams {
                weld_tolerance: -0.1,
                ..params
            }
        )
        .unwrap_err(),
        InvalidParameter
    );
    assert_eq!(
        sanitize_mesh(
            &[],
            &[],
            &SanitizeParams {
                t_junction_tolerance: f32::INFINITY,
                ..params
            }
        )
        .unwrap_err(),
        NonFinite
    );
}

// =============================================================================
// LAYER 6: Budget & Hostile Inputs (Voxel + MeshCut)
// =============================================================================

#[test]
fn layer6_budget_and_hostile_inputs() {
    let tet_v = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
    let tet_t = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3]];

    for mode in [DecomposeMode::Voxel, DecomposeMode::MeshCut] {
        let p = VhacdParams {
            mode,
            ..Default::default()
        };

        // NaN / Inf vertices -> NonFinite
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = tet_v;
            v[2].y = bad;
            assert_eq!(decompose_mesh(&v, &tet_t, &p).unwrap_err(), NonFinite);
        }

        // OOB triangle indices -> InvalidParameter
        let mut bad_t = tet_t;
        bad_t[0][2] = 99;
        assert_eq!(
            decompose_mesh(&tet_v, &bad_t, &p).unwrap_err(),
            InvalidParameter
        );

        // New MeshCut parameter bounds validation -> InvalidParameter / NonFinite
        for invalid in [
            VhacdParams {
                mcts_iterations: 0,
                ..p
            },
            VhacdParams {
                mcts_iterations: 513,
                ..p
            },
            VhacdParams {
                mcts_max_depth: 0,
                ..p
            },
            VhacdParams {
                mcts_max_depth: 7,
                ..p
            },
            VhacdParams {
                hausdorff_threshold: -0.01,
                ..p
            },
            VhacdParams {
                hausdorff_threshold: 1.01,
                ..p
            },
        ] {
            assert_eq!(invalid.validate(), Err(InvalidParameter));
            assert_eq!(
                decompose_mesh(&tet_v, &tet_t, &invalid).unwrap_err(),
                InvalidParameter
            );
        }
        assert_eq!(
            VhacdParams {
                hausdorff_threshold: f64::NAN,
                ..p
            }
            .validate(),
            Err(NonFinite)
        );
        assert_eq!(
            VhacdParams {
                hausdorff_threshold: f64::INFINITY,
                ..p
            }
            .validate(),
            Err(NonFinite)
        );
    }

    // Over-budget max_voxels in Voxel mode -> CapacityExceeded.
    assert_eq!(
        decompose_mesh(
            &tet_v,
            &tet_t,
            &VhacdParams {
                mode: DecomposeMode::Voxel,
                resolution: 64,
                max_voxels: 1000,
                ..Default::default()
            }
        )
        .unwrap_err(),
        CapacityExceeded
    );

    // Over-budget vertex count (> 1<<20) -> CapacityExceeded in both modes.
    let huge_verts = vec![Vec3::ZERO; (1 << 20) + 1];
    for mode in [DecomposeMode::Voxel, DecomposeMode::MeshCut] {
        assert_eq!(
            decompose_mesh(
                &huge_verts,
                &[[0, 1, 2]],
                &VhacdParams {
                    mode,
                    ..Default::default()
                }
            )
            .unwrap_err(),
            CapacityExceeded
        );
    }
}

// =============================================================================
// LAYER 7: Cross-Audit P1/P2 Regression Suite
// =============================================================================

fn point_covered_by_any_hull(hulls: &[ConvexHull3d], p: Vec3, tol: f32) -> bool {
    hulls
        .iter()
        .any(|h| h.planes().iter().all(|pl| pl.separation(p) <= tol))
}

#[test]
fn audit_finding1_small_solid_next_to_far_solid_preserved() {
    // 0.005-side cube near origin + unit cube at x = 1000: exact indexing must NOT weld
    // away the small solid with a global extent-proportional weld tolerance.
    let mut m = MeshFixture::default();
    m.add_box([0.0, 0.0, 0.0], [0.005, 0.005, 0.005]);
    m.add_box([1000.0, 0.0, 0.0], [1001.0, 1.0, 1.0]);

    let params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 4,
        ..Default::default()
    };
    let out = decompose_mesh(&m.vertices, &m.triangles, &params).unwrap();
    assert_valid_output(&out, &params);
    assert_eq!(
        out.hulls.len(),
        2,
        "both the 0.005-side cube and the far unit cube must survive as distinct hulls"
    );
    for &v in &m.vertices {
        assert!(
            point_covered_by_any_hull(&out.hulls, v, 1.0e-3),
            "vertex {v:?} was dropped or uncovered by output hulls"
        );
    }
    assert!(ray_hits_any_hull(
        &out.hulls,
        Vec3::new(0.0025, 0.0025, -1.0),
        Vec3::Z,
        2.0
    ));
    assert!(ray_hits_any_hull(
        &out.hulls,
        Vec3::new(1000.5, 0.5, -1.0),
        Vec3::Z,
        2.0
    ));
}

#[test]
fn audit_finding2_and_11_uniform_scaling_invariance_1x_vs_001x_and_1mm_bridge() {
    // Uniform scaling invariance (1.0x vs 0.01x): thick L-bracket where 0.01x arms are 0.008 m
    // (> MIN_SHAPE_THICKNESS_3D = 0.005 m). Removing `< 1.0` scale floors and fixing `tri_area_sq`
    // dimensions yields matching hull count, relative volume, and concavity across 100x scale.
    let mut base = MeshFixture::default();
    base.add_box([0.0, 0.0, 0.0], [0.8, 4.0, 0.8]);
    base.add_box([0.8, 0.0, 0.0], [4.0, 0.8, 0.8]);

    let scale = 0.01_f32;
    let scaled_verts: Vec<Vec3> = base.vertices.iter().map(|&v| v * scale).collect();

    let params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 8,
        hausdorff_threshold: 0.03,
        ..Default::default()
    };
    let out_1x = decompose_mesh(&base.vertices, &base.triangles, &params).unwrap();
    let out_001x = decompose_mesh(&scaled_verts, &base.triangles, &params).unwrap();
    assert_valid_output(&out_1x, &params);
    assert_valid_output(&out_001x, &params);

    assert_eq!(
        out_1x.hulls.len(),
        out_001x.hulls.len(),
        "hull count diverged between 1.0x ({}) and 0.01x ({})",
        out_1x.hulls.len(),
        out_001x.hulls.len()
    );
    let expected_vol = out_1x.total_volume * (scale as f64).powi(3);
    let rel_err = (out_001x.total_volume - expected_vol).abs() / max_f64(expected_vol, 1.0e-18);
    assert!(
        rel_err <= 1.0e-4,
        "0.01x scaled volume mismatch: got {}, expected {expected_vol} (rel_err={rel_err})",
        out_001x.total_volume
    );
    assert!(
        (out_1x.total_concavity - out_001x.total_concavity).abs() <= 1.0e-4,
        "concavity diverged between 1.0x ({}) and 0.01x ({})",
        out_1x.total_concavity,
        out_001x.total_concavity
    );

    // 1 mm x 1 mm connecting bridge between two blocks stays covered through decomposition.
    let mut bridged = MeshFixture::default();
    bridged.add_box([0.0, 0.0, 0.0], [0.499, 0.5, 0.5]);
    bridged.add_box([0.501, 0.0, 0.0], [1.0, 0.5, 0.5]);
    bridged.add_box([0.499, 0.25, 0.25], [0.501, 0.251, 0.251]);
    let bridge_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 4,
        hausdorff_threshold: 0.02,
        ..Default::default()
    };
    let out_bridge = decompose_mesh(&bridged.vertices, &bridged.triangles, &bridge_params).unwrap();
    assert_valid_output(&out_bridge, &bridge_params);
    for &v in &bridged.vertices {
        assert!(
            point_covered_by_any_hull(&out_bridge.hulls, v, 2.0e-3),
            "1 mm bridge mesh vertex {v:?} uncovered"
        );
    }
}

#[test]
fn audit_finding3_unbuildable_triangle_absorbed_not_dropped() {
    // Unit tetrahedron + separate non-zero triangle at z = 2.
    let verts = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(1.0, 0.0, 2.0),
        Vec3::new(0.0, 1.0, 2.0),
    ];
    let tris = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 2, 3], [4, 5, 6]];

    for max_hulls in [1usize, 4] {
        let params = VhacdParams {
            mode: DecomposeMode::MeshCut,
            max_convex_hulls: max_hulls,
            ..Default::default()
        };
        let out = decompose_mesh(&verts, &tris, &params).unwrap();
        assert_valid_output(&out, &params);
        if max_hulls == 1 {
            assert_eq!(out.hulls.len(), 1);
        }
        for &v in &verts {
            assert!(
                point_covered_by_any_hull(&out.hulls, v, 1.0e-3),
                "max_hulls={max_hulls}: vertex {v:?} was silently dropped!"
            );
        }
    }

    // Purely flat tilted triangle (non-zero 3D AABB, zero 3D volume) must return DegenerateShape.
    let flat_v = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 1.0),
    ];
    assert_eq!(
        decompose_mesh(
            &flat_v,
            &[[0, 1, 2]],
            &VhacdParams {
                mode: DecomposeMode::MeshCut,
                ..Default::default()
            }
        )
        .unwrap_err(),
        DegenerateShape
    );
}

#[test]
fn audit_finding4_extreme_aspect_forced_merge_respects_max_convex_hulls() {
    // Exact Codex counterexample: two identical tetrahedra at x = -500_000 and +500_000
    // with max_convex_hulls = 1 where combined aspect ratio exceeds 1e6:1.
    let base_tet = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(20.0, 0.75, 0.75),
        Vec3::new(40.0, 0.75, 0.0),
        Vec3::new(60.0, 0.0, 0.75),
    ];
    let mut verts = Vec::with_capacity(8);
    let mut tris = Vec::with_capacity(8);
    for shift_x in [-500_000.0_f32, 500_000.0_f32] {
        let base = verts.len() as u32;
        for v in base_tet {
            verts.push(v + Vec3::new(shift_x, 0.0, 0.0));
        }
        tris.extend([
            [base, base + 1, base + 2],
            [base, base + 2, base + 3],
            [base, base + 3, base + 1],
            [base + 1, base + 2, base + 3],
        ]);
    }

    let params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 1,
        ..Default::default()
    };
    let out = decompose_mesh(&verts, &tris, &params).unwrap();
    assert_valid_output(&out, &params);
    assert_eq!(out.hulls.len(), 1);
    for &v in &verts {
        assert!(
            point_covered_by_any_hull(&out.hulls, v, 1.0),
            "vertex {v:?} uncovered by forced-merge hull"
        );
    }
}

#[test]
fn audit_finding10_mid_mcts_cooperative_cancellation() {
    // With max_convex_hulls = 2 and max_recursion_depth = 1, only ONE MCTS cut can run.
    // Cancelling on the 3rd Split callback triggers inside `mcts_select_cut` itself!
    struct MidMctsCancelObserver {
        split_calls: usize,
        reached_post_split: bool,
        events: Vec<(f32, VhacdStage)>,
    }
    impl VhacdObserver for MidMctsCancelObserver {
        fn on_progress(&mut self, fraction: f32, stage: VhacdStage) -> bool {
            self.events.push((fraction, stage));
            if matches!(stage, VhacdStage::Merge | VhacdStage::Cook) {
                self.reached_post_split = true;
            }
            if stage == VhacdStage::Split {
                self.split_calls += 1;
                if self.split_calls >= 3 {
                    return false;
                }
            }
            true
        }
    }

    let torus = build_torus(2.0, 0.65, 20, 12);
    let params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 2,
        max_recursion_depth: 1,
        mcts_iterations: 256,
        hausdorff_threshold: 0.01,
        ..Default::default()
    };
    let mut obs = MidMctsCancelObserver {
        split_calls: 0,
        reached_post_split: false,
        events: Vec::new(),
    };
    let res =
        decompose_mesh_with_observer(&torus.vertices, &torus.triangles, &params, &mut obs).unwrap();
    assert!(res.is_none(), "mid-MCTS cancellation must return Ok(None)");
    assert_eq!(obs.split_calls, 3);
    assert!(
        !obs.reached_post_split,
        "cancellation must abort inside MCTS before reaching Merge/Cook"
    );
    for w in obs.events.windows(2) {
        assert!(w[0].0 <= w[1].0, "progress must remain monotonic");
    }
}

#[test]
fn audit_finding11_sanitizer_extreme_outlier_and_zero_tol_t_junction() {
    // 1. Extreme-coordinate outlier (`+/- 1e25`) must adapt grid cell size and avoid O(N^2)
    // bucket collapse while still welding nearby pairs cleanly.
    let mut verts = Vec::with_capacity(2004);
    for i in 0..1000 {
        let x = i as f32 * 0.01;
        verts.push(Vec3::new(x, 0.0, 0.0));
        verts.push(Vec3::new(x + 1.0e-5, 0.0, 0.0)); // welds with previous!
    }
    verts.push(Vec3::new(-1.0e25, 0.0, 0.0));
    verts.push(Vec3::new(1.0e25, 0.0, 0.0));
    let params = SanitizeParams {
        weld_tolerance: 1.0e-4,
        min_triangle_area: 0.0,
        t_junction_tolerance: 0.0,
        remove_duplicate_faces: true,
    };
    let (out_v, _, diag) = sanitize_mesh(&verts, &[], &params).unwrap();
    assert_eq!(diag.welded_vertices, 1000);
    assert_eq!(out_v.len(), 1002);

    // 2. Zero-tolerance T-junction check detects exact collinear interior vertices (including
    // non-dyadic t = 1/7!) while excluding off-edge vertices and endpoint coincidences.
    let tj_verts = vec![
        Vec3::new(0.0, 0.0, 0.0),    // 0
        Vec3::new(7.0, 0.0, 0.0),    // 1
        Vec3::new(0.0, 2.0, 0.0),    // 2
        Vec3::new(1.0, 0.0, 0.0),    // 3: exact collinear at t = 1/7 on edge (0, 1)!
        Vec3::new(3.5, 0.0, 0.0),    // 4: exact midpoint at t = 1/2 on edge (0, 1)!
        Vec3::new(2.0, -1.0, 0.0),   // 5
        Vec3::new(5.0, 1.0e-4, 0.0), // 6: slightly off edge -> must NOT count at tol = 0.0!
        Vec3::new(5.0, -1.0, 0.0),   // 7
    ];
    let tj_tris = vec![
        [0, 1, 2], // creates edge (0, 1)
        [3, 5, 4], // references interior vertices 3 and 4
        [4, 7, 6], // references off-edge vertex 6
    ];
    let zero_tol_params = SanitizeParams {
        weld_tolerance: 0.0,
        min_triangle_area: 0.0,
        t_junction_tolerance: 0.0,
        remove_duplicate_faces: true,
    };
    let (_, _, tj_diag) = sanitize_mesh(&tj_verts, &tj_tris, &zero_tol_params).unwrap();
    assert_eq!(
        tj_diag.t_junction_count, 2,
        "zero-tolerance T-junction check must detect exact vertices 3 and 4 on edge (0, 1)"
    );
    let loose_tol_params = SanitizeParams {
        t_junction_tolerance: 2.0e-4,
        ..zero_tol_params
    };
    let (_, _, tj_diag_loose) = sanitize_mesh(&tj_verts, &tj_tris, &loose_tol_params).unwrap();
    assert_eq!(
        tj_diag_loose.t_junction_count, 3,
        "positive tolerance 2e-4 should additionally catch off-edge vertex 6 at y = 1e-4"
    );
}
