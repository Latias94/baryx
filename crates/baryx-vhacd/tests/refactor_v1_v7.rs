//! Regression suite covering M8 VHACD audit findings V1–V7.
use baryx_foundation::{
    math::{Transform3, Vec3, abs_f32, sin_cos},
    simd::SimdMode,
};
use baryx_geom3d::{
    ConvexHull3d, HullDispatchTier, MAX_FAST_HULL_EDGES, MAX_FAST_HULL_FACES,
    MAX_FAST_HULL_VERTICES, Shape3d, Sphere3d, cast_shape_3d, collide_shapes_3d,
};
use baryx_vhacd::{FillMode, VhacdOutput, VhacdParams, decompose_mesh};
use core::f32::consts::{FRAC_PI_4, PI, TAU};

#[derive(Default, Clone)]
struct MeshBuilder {
    vertices: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
}

impl MeshBuilder {
    fn add_box(&mut self, lo: [f32; 3], hi: [f32; 3]) {
        let base = self.vertices.len() as u32;
        for i in 0..8 {
            let coord = |k: usize| if i & (1 << k) == 0 { lo[k] } else { hi[k] };
            self.vertices.push(Vec3::new(coord(0), coord(1), coord(2)));
        }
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

    fn rotate_z(&mut self, angle: f32) {
        let (s, c) = sin_cos(angle);
        for v in &mut self.vertices {
            *v = Vec3::new(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
        }
    }

    fn cook(&self, params: VhacdParams) -> VhacdOutput {
        let out = decompose_mesh(&self.vertices, &self.triangles, &params).unwrap();
        assert!(!out.hulls.is_empty() && out.hulls.len() <= params.max_convex_hulls);
        for h in &out.hulls {
            assert!(h.vertices().len() <= params.max_vertices_per_hull);
            if params.enforce_fast_sat_tier {
                assert_fast_sat(h);
            }
        }
        out
    }
}

fn assert_fast_sat(h: &ConvexHull3d) {
    assert_eq!(h.tier(), HullDispatchTier::FastSimdSat);
    assert!(h.vertices().len() <= MAX_FAST_HULL_VERTICES);
    assert!(h.faces().len() <= MAX_FAST_HULL_FACES);
    assert!(h.half_edges().len() / 2 <= MAX_FAST_HULL_EDGES);
}

fn dense_sphere() -> MeshBuilder {
    // 20 lat rings x 32 lon sectors -> > 1,150 triangles
    let mut m = MeshBuilder::default();
    let n = 32u32;
    let rings = 21u32;
    for i in 0..rings {
        let (s, c) = sin_cos(PI * i as f32 / (rings - 1) as f32);
        let (r, z) = if i == 0 {
            (0.0, 1.0)
        } else if i == rings - 1 {
            (0.0, -1.0)
        } else {
            (s, c)
        };
        for j in 0..n {
            let (y, x) = sin_cos(TAU * j as f32 / n as f32);
            m.vertices.push(Vec3::new(x * r, y * r, z));
            if i < rings - 1 {
                let k = i + 1;
                let l = (j + 1) % n;
                if i != 0 {
                    m.triangles.push([i * n + j, i * n + l, k * n + j]);
                }
                if i != rings - 2 {
                    m.triangles.push([k * n + j, i * n + l, k * n + l]);
                }
            }
        }
    }
    assert!(m.triangles.len() >= 1000);
    m
}

fn dense_torus() -> MeshBuilder {
    // 20 tube rings x 32 major sectors -> 1,280 triangles
    let mut m = MeshBuilder::default();
    let major = 32u32;
    let minor = 20u32;
    for i in 0..minor {
        let (s, c) = sin_cos(TAU * i as f32 / minor as f32);
        let r = 2.0 + 0.65 * c;
        let z = 0.65 * s;
        for j in 0..major {
            let (y, x) = sin_cos(TAU * j as f32 / major as f32);
            m.vertices.push(Vec3::new(x * r, y * r, z));
            let k = (i + 1) % minor;
            let l = (j + 1) % major;
            m.triangles
                .push([i * major + j, i * major + l, k * major + j]);
            m.triangles
                .push([k * major + j, i * major + l, k * major + l]);
        }
    }
    assert!(m.triangles.len() >= 1000);
    m
}

fn hits_sphere(out: &VhacdOutput, center: Vec3, radius: f32) -> bool {
    let ball = Shape3d::Sphere(Sphere3d::try_new(radius).unwrap());
    out.hulls.iter().any(|h| {
        collide_shapes_3d(
            &Shape3d::ConvexHull(h.clone().into()),
            Transform3::IDENTITY,
            &ball,
            Transform3 {
                p: center,
                ..Transform3::IDENTITY
            },
            0.0,
            SimdMode::Scalar4,
        )
        .point_count
            > 0
    })
}

fn assert_bit_identical(a: &VhacdOutput, b: &VhacdOutput) {
    assert_eq!(a.grid_dims, b.grid_dims);
    assert_eq!(a.voxel_count, b.voxel_count);
    assert_eq!(a.voxel_size.to_bits(), b.voxel_size.to_bits());
    assert_eq!(a.total_volume.to_bits(), b.total_volume.to_bits());
    assert_eq!(a.total_concavity.to_bits(), b.total_concavity.to_bits());
    assert_eq!(a.hulls.len(), b.hulls.len());
    for (x, y) in a.hulls.iter().zip(&b.hulls) {
        let bits = |v: &Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        assert!(
            x.vertices()
                .iter()
                .map(bits)
                .eq(y.vertices().iter().map(bits))
        );
        assert_eq!(x.faces(), y.faces());
        assert_eq!(x.half_edges(), y.half_edges());
        assert_eq!(x.unit_mass(), y.unit_mass());
    }
}

#[test]
fn v1_fast_sat_tier_and_conservative_containment_sphere_and_torus() {
    let sphere = dense_sphere();
    for max_v in [32, 64, 128] {
        let out = sphere.cook(VhacdParams {
            max_vertices_per_hull: max_v,
            enforce_fast_sat_tier: true,
            ..Default::default()
        });
        assert_eq!(out.hulls.len(), 1);
        assert_fast_sat(&out.hulls[0]);
        assert!(out.hulls[0].vertices().len() <= max_v);
        // Every input sphere vertex must be conservatively contained.
        for &v in &sphere.vertices {
            for plane in out.hulls[0].planes() {
                assert!(
                    plane.separation(v) <= 1.0e-3,
                    "sphere vertex {v:?} escaped hull (max_v={max_v}) by {}",
                    plane.separation(v)
                );
            }
        }
    }

    let torus = dense_torus();
    let out = torus.cook(VhacdParams {
        resolution: 28,
        max_vertices_per_hull: 64,
        enforce_fast_sat_tier: true,
        ..Default::default()
    });
    assert!(out.hulls.len() >= 4);
    for h in &out.hulls {
        assert_fast_sat(h);
        assert!(h.vertices().len() <= 64);
    }
    // Every input torus vertex must be contained in at least one conservative hull.
    for &v in &torus.vertices {
        let contained = out
            .hulls
            .iter()
            .any(|h| h.planes().iter().all(|p| p.separation(v) <= 2.5e-2));
        assert!(contained, "torus vertex {v:?} not enclosed by any hull");
    }
    assert!(!hits_sphere(&out, Vec3::ZERO, 0.25));
}

#[test]
fn v2_extreme_aspect_l_beam_and_rotated_doorway_wall() {
    // 1. 100m x 0.1m x 0.1m L-profile steel beam (extruded 100m along X).
    let mut l_profile = MeshBuilder::default();
    l_profile.add_box([0.0, 0.0, 0.0], [100.0, 0.1, 0.03]);
    l_profile.add_box([0.0, 0.0, 0.03], [100.0, 0.03, 0.1]);
    let analytic_profile = 100.0 * (0.1 * 0.03 + 0.03 * 0.07); // 0.51 m^3
    let out_profile = l_profile.cook(Default::default());
    assert!(
        out_profile.hulls.len() >= 2,
        "L-profile beam should decompose into flanges, got {} hulls",
        out_profile.hulls.len()
    );
    assert!(
        out_profile.total_volume >= analytic_profile * 0.90
            && out_profile.total_volume <= analytic_profile * 1.15,
        "L-profile volume {} outside <=15% of analytic {analytic_profile}",
        out_profile.total_volume
    );

    // 2. 100m x 0.1m x 0.1m L-shaped beam with perpendicular elbow arm.
    let mut l_beam = MeshBuilder::default();
    l_beam.add_box([0.0, 0.0, 0.0], [100.0, 0.1, 0.1]);
    l_beam.add_box([0.0, 0.1, 0.0], [0.1, 5.0, 0.1]);
    let analytic_l = 100.0 * 0.01 + 4.9 * 0.01; // 1.049 m^3
    let out_l = l_beam.cook(Default::default());
    assert!(
        out_l.hulls.len() >= 2,
        "100m L-beam should split at elbow, got {} hulls",
        out_l.hulls.len()
    );
    assert!(
        out_l.total_volume >= analytic_l * 0.90 && out_l.total_volume <= analytic_l * 1.15,
        "100m L-beam volume {} outside <=15% of analytic {analytic_l}",
        out_l.total_volume
    );

    // 3. 45°-rotated 10m x 0.05m x 2m wall with a 1.2m x 1.6m doorway cut in the middle.
    let mut wall = MeshBuilder::default();
    // Left wall segment: x in [-5.0, -0.6], y in [-0.025, 0.025], z in [0.0, 2.0]
    wall.add_box([-5.0, -0.025, 0.0], [-0.6, 0.025, 2.0]);
    // Right wall segment: x in [0.6, 5.0], y in [-0.025, 0.025], z in [0.0, 2.0]
    wall.add_box([0.6, -0.025, 0.0], [5.0, 0.025, 2.0]);
    // Lintel above doorway: x in [-0.6, 0.6], y in [-0.025, 0.025], z in [1.6, 2.0]
    wall.add_box([-0.6, -0.025, 1.6], [0.6, 0.025, 2.0]);
    let analytic_wall = 10.0 * 0.05 * 2.0 - 1.2 * 0.05 * 1.6; // 0.904 m^3
    wall.rotate_z(FRAC_PI_4);

    let out_wall = wall.cook(Default::default());
    assert!(
        out_wall.total_volume >= analytic_wall * 0.90
            && out_wall.total_volume <= analytic_wall * 1.15,
        "rotated doorway wall volume {} outside <=15% of analytic {analytic_wall}",
        out_wall.total_volume
    );

    // Sweep a sphere normal to the 45°-rotated wall right through the doorway center (0, 0, 0.8).
    let (s, c) = sin_cos(FRAC_PI_4);
    let wall_normal = Vec3::new(-s, c, 0.0);
    let wall_tangent = Vec3::new(c, s, 0.0);
    let probe = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    let sweep_hits = |along_wall: f32, z: f32| {
        let center = wall_tangent * along_wall + Vec3::new(0.0, 0.0, z);
        let start = Transform3 {
            p: center - wall_normal * 1.0,
            ..Transform3::IDENTITY
        };
        out_wall.hulls.iter().any(|h| {
            cast_shape_3d(
                &probe,
                start,
                wall_normal * 2.0,
                &Shape3d::ConvexHull(h.clone().into()),
                Transform3::IDENTITY,
                1.0,
                SimdMode::Scalar4,
            )
            .is_some()
        })
    };
    assert!(!sweep_hits(0.0, 0.8), "doorway center must remain passable");
    assert!(sweep_hits(-2.5, 0.8), "solid left wall must block sweep");
    assert!(sweep_hits(2.5, 0.8), "solid right wall must block sweep");
    assert!(sweep_hits(0.0, 1.8), "doorway lintel must block sweep");
}

#[test]
fn v3_narrow_u_channel_shrink_wrap_preserves_gap_and_prevents_overlap() {
    // Part A: Gap of 0.8 * voxel_size (0.08m at voxel_size = 0.10m) under RaycastParity + shrink_wrap.
    // Left tooth x in [0.0, 1.91], right tooth x in [1.99, 4.0], base y in [0.0, 1.0].
    let mut u_narrow = MeshBuilder::default();
    u_narrow.add_box([0.0, 0.0, 0.0], [4.0, 1.0, 1.0]);
    u_narrow.add_box([0.0, 1.0, 0.0], [1.91, 4.0, 1.0]);
    u_narrow.add_box([1.99, 1.0, 0.0], [4.0, 4.0, 1.0]);

    let out_narrow = u_narrow.cook(VhacdParams {
        resolution: 40,
        fill_mode: FillMode::RaycastParity,
        shrink_wrap: true,
        ..Default::default()
    });
    assert!(out_narrow.hulls.len() >= 3);
    let vs = out_narrow.voxel_size;
    // A sphere of radius 0.025 (diameter 0.05 < 0.08 gap) must pass cleanly through x = 1.95.
    let small_ball = Shape3d::Sphere(Sphere3d::try_new(0.025).unwrap());
    let blocked_narrow = out_narrow.hulls.iter().any(|h| {
        cast_shape_3d(
            &small_ball,
            Transform3 {
                p: Vec3::new(1.95, 2.5, -1.0),
                ..Transform3::IDENTITY
            },
            Vec3::Z * 3.0,
            &Shape3d::ConvexHull(h.clone().into()),
            Transform3::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        )
        .is_some()
    });
    assert!(
        !blocked_narrow,
        "0.8 * voxel_size U-channel gap must remain passable under shrink_wrap"
    );
    assert_max_pairwise_overlap(&out_narrow.hulls, 0.01 * vs);

    // Part B: Gap of 1.4 * voxel_size (< sqrt(3) * voxel_size where old global snap bridged!)
    // centered on empty cell 19 [1.90, 2.00] under default FloodFill + shrink_wrap.
    let mut u_flood = MeshBuilder::default();
    u_flood.add_box([0.0, 0.0, 0.0], [4.0, 1.0, 1.0]);
    u_flood.add_box([0.0, 1.0, 0.0], [1.88, 4.0, 1.0]);
    u_flood.add_box([2.02, 1.0, 0.0], [4.0, 4.0, 1.0]);
    let out_flood = u_flood.cook(VhacdParams {
        resolution: 40,
        fill_mode: FillMode::FloodFill,
        shrink_wrap: true,
        ..Default::default()
    });
    let ball_flood = Shape3d::Sphere(Sphere3d::try_new(0.04).unwrap());
    let blocked_flood = out_flood.hulls.iter().any(|h| {
        cast_shape_3d(
            &ball_flood,
            Transform3 {
                p: Vec3::new(1.95, 2.5, -1.0),
                ..Transform3::IDENTITY
            },
            Vec3::Z * 3.0,
            &Shape3d::ConvexHull(h.clone().into()),
            Transform3::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        )
        .is_some()
    });
    assert!(
        !blocked_flood,
        "1.4 * voxel_size U-channel gap under FloodFill + shrink_wrap must stay open"
    );
    assert_max_pairwise_overlap(&out_flood.hulls, 0.01 * out_flood.voxel_size);
}

fn assert_max_pairwise_overlap(hulls: &[ConvexHull3d], limit: f32) {
    for i in 0..hulls.len() {
        for j in (i + 1)..hulls.len() {
            let m = collide_shapes_3d(
                &Shape3d::ConvexHull(hulls[i].clone().into()),
                Transform3::IDENTITY,
                &Shape3d::ConvexHull(hulls[j].clone().into()),
                Transform3::IDENTITY,
                0.0,
                SimdMode::Scalar4,
            );
            for p in &m.points[..m.point_count as usize] {
                let depth = -p.separation;
                assert!(
                    depth <= limit,
                    "hulls {i} and {j} interpenetrate by {depth} > limit {limit}"
                );
            }
        }
    }
}

#[test]
fn v4_degenerate_sliver_skipped_and_pinhole_cube_solid_under_raycast_parity() {
    // 1. Adding zero-area / duplicate-index sliver triangles to a valid torus must succeed
    //    and match the clean torus bit-for-bit.
    let clean = dense_torus();
    let mut dirty = clean.clone();
    dirty.triangles.push([0, 1, 1]);
    dirty.triangles.push([5, 5, 5]);
    let base = dirty.vertices.len() as u32;
    dirty.vertices.extend([
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.5, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
    ]);
    dirty.triangles.push([base, base + 1, base + 2]);

    let params = VhacdParams {
        resolution: 24,
        ..Default::default()
    };
    let out_clean = clean.cook(params);
    let out_dirty = dirty.cook(params);
    assert_bit_identical(&out_clean, &out_dirty);

    // 2. Subdivided 2x2x2 cube with a small pinhole triangle removed from the +Z face.
    let mut pinhole = MeshBuilder::default();
    let n = 4u32;
    let step = 2.0 / n as f32;
    // Build all 6 faces as 4x4 grids, omitting one small triangle on +Z (center pinhole).
    let add_face = |m: &mut MeshBuilder, origin: Vec3, du: Vec3, dv: Vec3, drop_hole: bool| {
        let base = m.vertices.len() as u32;
        for iu in 0..=n {
            for iv in 0..=n {
                m.vertices
                    .push(origin + du * (iu as f32 * step) + dv * (iv as f32 * step));
            }
        }
        let idx = |iu: u32, iv: u32| base + iu * (n + 1) + iv;
        for iu in 0..n {
            for iv in 0..n {
                let a = idx(iu, iv);
                let b = idx(iu + 1, iv);
                let c = idx(iu + 1, iv + 1);
                let d = idx(iu, iv + 1);
                if !(drop_hole && iu == 1 && iv == 1) {
                    m.triangles.push([a, b, c]);
                }
                m.triangles.push([a, c, d]);
            }
        }
    };
    add_face(
        &mut pinhole,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::Y,
        Vec3::X,
        false,
    ); // -Z
    add_face(
        &mut pinhole,
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::X,
        Vec3::Y,
        true,
    ); // +Z (pinhole!)
    add_face(
        &mut pinhole,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::X,
        Vec3::Z,
        false,
    ); // -Y
    add_face(
        &mut pinhole,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::Z,
        Vec3::X,
        false,
    ); // +Y
    add_face(
        &mut pinhole,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::Z,
        Vec3::Y,
        false,
    ); // -X
    add_face(
        &mut pinhole,
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::Y,
        Vec3::Z,
        false,
    ); // +X

    let solid = pinhole.cook(VhacdParams {
        resolution: 32,
        fill_mode: FillMode::RaycastParity,
        ..Default::default()
    });
    assert_eq!(
        solid.hulls.len(),
        1,
        "pinhole cube must stay 1 solid hull under RaycastParity"
    );
    assert_eq!(solid.voxel_count, 32 * 32 * 32);
    assert!(abs_f32((solid.total_volume - 8.0) as f32) < 0.05);
}

#[test]
fn v5_thousand_debris_islands_and_26_connectivity() {
    // 1. 1,000 disconnected debris fragments (10x10x10 grid, > 512 old hard cliff).
    let mut debris = MeshBuilder::default();
    for x in 0..10 {
        for y in 0..10 {
            for z in 0..10 {
                let p = [x as f32 * 1.0, y as f32 * 1.0, z as f32 * 1.0];
                debris.add_box(p, [p[0] + 0.3, p[1] + 0.3, p[2] + 0.3]);
            }
        }
    }
    let params = VhacdParams {
        resolution: 40,
        max_convex_hulls: 32,
        ..Default::default()
    };
    let out_a = debris.cook(params);
    let out_b = debris.cook(params);
    assert!(out_a.hulls.len() <= 32 && !out_a.hulls.is_empty());
    assert_bit_identical(&out_a, &out_b);

    // 2. Thin diagonal surface strip stays 1 connected component in SurfaceOnly (26-connectivity).
    let mut diag = MeshBuilder::default();
    diag.vertices.extend([
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(4.0, 4.0, 0.0),
        Vec3::new(4.0, 4.0, 1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ]);
    diag.triangles.extend([[0, 1, 2], [0, 2, 3]]);
    let out_diag = diag.cook(VhacdParams {
        resolution: 32,
        fill_mode: FillMode::SurfaceOnly,
        max_recursion_depth: 0,
        ..Default::default()
    });
    assert_eq!(
        out_diag.hulls.len(),
        1,
        "diagonal surface strip must remain 1 connected component under 26-connectivity"
    );
}

#[test]
fn v6_twenty_disconnected_arches_and_rotated_x_cross() {
    // 1. 20 disconnected U-arches with max_convex_hulls = 16 (previously 0 splits because 20 >= 16!).
    let mut arches = MeshBuilder::default();
    for i in 0..20 {
        let gx = (i % 4) as f32 * 6.0;
        let gz = (i / 4) as f32 * 1.5;
        arches.add_box([gx, 0.0, gz], [gx + 1.0, 6.0, gz + 1.0]);
        arches.add_box([gx + 4.0, 0.0, gz], [gx + 5.0, 6.0, gz + 1.0]);
        arches.add_box([gx + 1.0, 5.0, gz], [gx + 4.0, 6.0, gz + 1.0]);
    }
    let unsplit = arches.cook(VhacdParams {
        resolution: 48,
        max_convex_hulls: 16,
        max_recursion_depth: 0,
        ..Default::default()
    });
    let split = arches.cook(VhacdParams {
        resolution: 48,
        max_convex_hulls: 16,
        ..Default::default()
    });
    assert!(split.hulls.len() <= 16);
    assert!(
        split.total_concavity < unsplit.total_concavity * 0.5,
        "20 arches with budget 16 should strongly reduce concavity: {} vs unsplit {}",
        split.total_concavity,
        unsplit.total_concavity
    );

    // 2. 45°-rotated X-cross (both symmetric and asymmetric arms).
    for (len_a, len_b) in [(4.0, 4.0), (5.0, 3.0)] {
        let mut cross = MeshBuilder::default();
        cross.add_box([-len_a, -0.5, 0.0], [len_a, 0.5, 1.0]);
        cross.add_box([-0.5, -len_b, 0.0], [0.5, len_b, 1.0]);
        cross.rotate_z(FRAC_PI_4);

        let single = cross.cook(VhacdParams {
            resolution: 32,
            max_convex_hulls: 1,
            max_recursion_depth: 0,
            ..Default::default()
        });
        let decomp = cross.cook(VhacdParams {
            resolution: 32,
            max_convex_hulls: 8,
            ..Default::default()
        });
        assert!(
            decomp.total_concavity < single.total_concavity * 0.15,
            "45°-rotated X-cross ({len_a}x{len_b}) concavity {} not < 15% of single {}",
            decomp.total_concavity,
            single.total_concavity
        );
        // Empty quadrant notches between arms at (+2, 0, 0.5), (-2, 0, 0.5), (0, +2, 0.5), (0, -2, 0.5)
        // must remain open!
        for notch in [
            Vec3::new(2.0, 0.0, 0.5),
            Vec3::new(-2.0, 0.0, 0.5),
            Vec3::new(0.0, 2.0, 0.5),
            Vec3::new(0.0, -2.0, 0.5),
        ] {
            assert!(
                !hits_sphere(&decomp, notch, 0.2),
                "rotated X-cross notch {notch:?} must remain open"
            );
        }
    }
}

#[test]
fn v7_arch_with_ultra_thin_decorative_fin_recovers_gracefully() {
    // 1. 2 m tall arch with an attached 0.002 m (< MIN_SHAPE_THICKNESS_3D = 0.005 m) decorative fin.
    let mut m = MeshBuilder::default();
    m.add_box([0.0, 0.0, 0.0], [0.4, 2.0, 0.4]);
    m.add_box([1.6, 0.0, 0.0], [2.0, 2.0, 0.4]);
    m.add_box([0.4, 1.6, 0.0], [1.6, 2.0, 0.4]);
    // 0.002 m thin decorative fin protruding along +X from the right pillar.
    m.add_box([2.0, 0.8, 0.199], [2.3, 1.2, 0.201]);

    for resolution in [40, 96] {
        let out = m.cook(VhacdParams {
            resolution,
            shrink_wrap: true,
            ..Default::default()
        });
        assert!(out.hulls.len() >= 2);
        assert!(
            !hits_sphere(&out, Vec3::new(1.0, 0.8, 0.2), 0.2),
            "arch opening must stay open at resolution {resolution}"
        );
    }

    // 2. Compact 0.4 m arch + detached 0.002 m sliver at resolution = 128 where a single
    //    voxel (0.0031 m) is thinner than MIN_SHAPE_THICKNESS_3D (0.005 m), forcing
    //    output::cook's sub-part recovery path to absorb/recover the degenerate sliver.
    let mut compact = MeshBuilder::default();
    compact.add_box([0.0, 0.0, 0.0], [0.08, 0.4, 0.08]);
    compact.add_box([0.32, 0.0, 0.0], [0.4, 0.4, 0.08]);
    compact.add_box([0.08, 0.32, 0.0], [0.32, 0.4, 0.08]);
    compact.add_box([0.42, 0.15, 0.039], [0.44, 0.20, 0.041]); // detached 0.002 m sliver
    let out_compact = compact.cook(VhacdParams {
        resolution: 128,
        ..Default::default()
    });
    assert!(out_compact.hulls.len() >= 2);
}

#[test]
fn permutation_winding_and_simd_invariance() {
    let mut wall = MeshBuilder::default();
    wall.add_box([-5.0, -0.025, 0.0], [-0.6, 0.025, 2.0]);
    wall.add_box([0.6, -0.025, 0.0], [5.0, 0.025, 2.0]);
    wall.add_box([-0.6, -0.025, 1.6], [0.6, 0.025, 2.0]);
    wall.rotate_z(FRAC_PI_4);
    wall.triangles.push([0, 1, 1]); // degenerate sliver

    let params = VhacdParams {
        resolution: 32,
        shrink_wrap: true,
        ..Default::default()
    };
    let expected = wall.cook(params);

    // Reverse vertices, rotate triangles, flip winding.
    let mut permuted = wall.clone();
    permuted.vertices.reverse();
    let nv = permuted.vertices.len() as u32;
    permuted.triangles.rotate_left(13);
    for tri in &mut permuted.triangles {
        tri.reverse();
        *tri = tri.map(|i| nv - 1 - i);
    }
    let actual = permuted.cook(params);
    assert_bit_identical(&expected, &actual);

    // Verify SIMD-mode invariance on cooked hulls' support queries.
    let dirs = [
        Vec3::new(1.0, 0.3, -0.7),
        Vec3::new(-0.5, 0.9, 0.2),
        Vec3::new(0.2, -0.8, 0.6),
    ];
    for h in &expected.hulls {
        for d in dirs {
            let s4 = h.support_vertex_simd(d, SimdMode::Scalar4);
            let auto = h.support_vertex_simd(d, SimdMode::Auto);
            assert_eq!(s4.0, auto.0);
            assert_eq!(s4.1.x.to_bits(), auto.1.x.to_bits());
            assert_eq!(s4.1.y.to_bits(), auto.1.y.to_bits());
            assert_eq!(s4.1.z.to_bits(), auto.1.z.to_bits());
        }
    }
}

#[test]
fn cpr_p0_3_duplicate_faces_do_not_erase_component_under_raycast_parity() {
    // Three separated closed cubes; duplicate every triangle of the 3rd cube (both
    // same-winding and flipped-winding double-sided export). Without deduplication,
    // parity XOR cancels out the 3rd cube and silently deletes its collision hull.
    let mut b = MeshBuilder::default();
    b.add_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    b.add_box([3.0, 0.0, 0.0], [4.0, 1.0, 1.0]);
    let start_tris = b.triangles.len();
    b.add_box([6.0, 0.0, 0.0], [7.0, 1.0, 1.0]);
    let third_cube_tris: Vec<[u32; 3]> = b.triangles[start_tris..].to_vec();
    for &[i0, i1, i2] in &third_cube_tris {
        b.triangles.push([i0, i2, i1]); // reversed double-sided duplicate
        b.triangles.push([i0, i1, i2]); // exact same-winding duplicate
    }
    let out = b.cook(VhacdParams {
        resolution: 32,
        fill_mode: FillMode::RaycastParity,
        max_convex_hulls: 8,
        ..Default::default()
    });
    assert_eq!(out.hulls.len(), 3, "all three cubes must survive");
    for cx in [0.5_f32, 3.5, 6.5] {
        assert!(
            hits_sphere(&out, Vec3::new(cx, 0.5, 0.5), 0.1),
            "cube centered at x={cx} must remain solid"
        );
    }
}

#[test]
fn cpr_p1_23_65_separated_boxes_with_128_budget_stay_distinct() {
    // 65 separated small boxes in a 13x5 grid with max_convex_hulls = 128 must NOT
    // prematurely Morton-cluster down to 64; gaps between boxes must stay open.
    let mut b = MeshBuilder::default();
    for ix in 0..13 {
        for iy in 0..5 {
            let x = ix as f32 * 3.0;
            let y = iy as f32 * 3.0;
            b.add_box([x, y, 0.0], [x + 1.0, y + 1.0, 1.0]);
        }
    }
    let out = b.cook(VhacdParams {
        resolution: 64,
        max_convex_hulls: 128,
        ..Default::default()
    });
    assert_eq!(
        out.hulls.len(),
        65,
        "all 65 distinct boxes must remain separate when max_convex_hulls = 128"
    );
    // Spot-check gaps between adjacent boxes remain passable.
    assert!(!hits_sphere(&out, Vec3::new(2.0, 0.5, 0.5), 0.2));
    assert!(!hits_sphere(&out, Vec3::new(0.5, 2.0, 0.5), 0.2));
}
