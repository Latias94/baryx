//! Analytical volumes, open passages and deterministic cooking regressions.
use baryx_foundation::{
    math::{Transform3, Vec3, sin_cos},
    simd::SimdMode,
};
use baryx_geom3d::{
    HullDispatchTier, Shape3d, Sphere3d, TriMesh3d, cast_shape_3d, collide_shapes_3d,
};
use baryx_vhacd::{FillMode, VhacdOutput, VhacdParams, decompose_mesh, decompose_trimesh};
use core::f32::consts::{PI, TAU};

#[derive(Default)]
struct Mesh {
    vertices: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
}
impl Mesh {
    fn block(&mut self, lo: [i32; 3], hi: [i32; 3]) {
        let base = self.vertices.len() as u32;
        for i in 0..8 {
            let coord = |k: usize| {
                if i & (1 << k) == 0 {
                    lo[k] as f32
                } else {
                    hi[k] as f32
                }
            };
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
    fn cook(&self, params: VhacdParams) -> VhacdOutput {
        let out = decompose_mesh(&self.vertices, &self.triangles, &params).unwrap();
        assert!(!out.hulls.is_empty() && out.hulls.len() <= params.max_convex_hulls);
        assert!(out.total_concavity.is_finite() && out.total_volume > 0.0);
        let mut mass = 0.0;
        for h in &out.hulls {
            assert!(h.vertices().len() <= params.max_vertices_per_hull);
            assert!(h.vertices().iter().all(|p| p.is_finite()));
            assert_eq!(h.radius(), params.convex_radius);
            assert!(h.unit_mass().mass > 0.0 && h.centroid().is_finite());
            if params.max_vertices_per_hull <= 32 {
                assert_eq!(h.tier(), HullDispatchTier::FastSimdSat);
            }
            mass += h.unit_mass().mass as f64;
        }
        assert!((out.total_volume - mass).abs() < mass * 1e-5);
        out
    }
}

fn rounded(torus: bool) -> Mesh {
    let mut mesh = Mesh::default();
    let n = 32;
    let rings = if torus { 16 } else { 17 };
    for i in 0..rings {
        let (s, c) = sin_cos(if torus {
            TAU * i as f32 / 16.0
        } else {
            PI * i as f32 / 16.0
        });
        let (r, z) = if torus {
            (2.0 + 0.7 * c, 0.7 * s)
        } else if i == 0 {
            (0.0, 1.0)
        } else if i == 16 {
            (0.0, -1.0)
        } else {
            (s, c)
        };
        for j in 0..n {
            let (y, x) = sin_cos(TAU * j as f32 / n as f32);
            mesh.vertices.push(Vec3::new(x * r, y * r, z));
            if torus || i < 16 {
                let k = (i + 1) % rings;
                let l = (j + 1) % n;
                if torus || i != 0 {
                    mesh.triangles.push([i * n + j, i * n + l, k * n + j]);
                }
                if torus || i != 15 {
                    mesh.triangles.push([k * n + j, i * n + l, k * n + l]);
                }
            }
        }
    }
    mesh
}

#[test]
fn translated_box_and_margin() {
    let mut mesh = Mesh::default();
    mesh.block([10, -3, 4], [12, 1, 5]);
    let out = mesh.cook(VhacdParams {
        convex_radius: 0.03,
        ..Default::default()
    });
    assert_eq!(out.grid_dims, [20, 40, 10]);
    assert_eq!(out.voxel_count, 8000);
    assert_eq!(out.hulls.len(), 1);
    assert_eq!(out.hulls[0].vertices().len(), 8);
    assert_eq!(out.total_volume, 8.0);
    assert_eq!(out.total_concavity, 0.0);
}

#[test]
fn sphere_is_one_convex_solid() {
    let mesh = rounded(false);
    let out = mesh.cook(Default::default());
    println!(
        "sphere: {} hulls, volume {}, error {}",
        out.hulls.len(),
        out.total_volume,
        out.total_concavity
    );
    assert_eq!(out.hulls.len(), 1);
    assert_eq!(out.hulls[0].tier(), HullDispatchTier::FastSimdSat);
    assert!(out.total_concavity <= 0.0025);
    // Conservative outer thinning encloses the full mesh (volume >= exact UV-sphere volume 4.12)
    // while staying close to the Fejes Toth lower bound for 32-vertex outer polyhedra.
    let analytic = 4.0 * core::f64::consts::PI / 3.0;
    assert!(out.total_volume >= 4.12 && out.total_volume <= analytic * 1.16);
    for &v in &mesh.vertices {
        for plane in out.hulls[0].planes() {
            assert!(
                plane.separation(v) <= 1.0e-3,
                "sphere vertex {v:?} escaped outer hull by {}",
                plane.separation(v)
            );
        }
    }
}

fn passage(arch: bool) -> Mesh {
    let mut mesh = Mesh::default();
    mesh.block([0, 0, 0], [1, 5, 1]);
    mesh.block([4, 0, 0], [5, 5, 1]);
    let y = if arch { 4 } else { 0 };
    mesh.block([1, y, 0], [4, y + 1, 1]);
    mesh
}

fn improved(name: &str, mesh: &Mesh, params: VhacdParams) -> VhacdOutput {
    let single = mesh.cook(VhacdParams {
        max_convex_hulls: 1,
        ..params
    });
    let out = mesh.cook(params);
    println!(
        "{name}: {} hulls, {:.8} -> {:.8}, volume {:.6}",
        out.hulls.len(),
        single.total_concavity,
        out.total_concavity,
        out.total_volume
    );
    assert_eq!(single.hulls.len(), 1);
    assert!(out.hulls.len() >= 2);
    assert!(out.total_concavity < single.total_concavity * 0.2);
    out
}

fn hits(out: &VhacdOutput, p: Vec3) -> bool {
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    out.hulls.iter().any(|h| {
        collide_shapes_3d(
            &Shape3d::ConvexHull(h.clone().into()),
            Transform3::IDENTITY,
            &ball,
            Transform3 {
                p,
                ..Transform3::IDENTITY
            },
            0.0,
            SimdMode::Scalar4,
        )
        .point_count
            > 0
    })
}

#[test]
fn arch_and_u_channel_pass_a_sphere() {
    let ball = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
    for arch in [true, false] {
        let mesh = passage(arch);
        let out = improved(if arch { "arch" } else { "U" }, &mesh, Default::default());
        let blocked = |x| {
            let start = Transform3 {
                p: Vec3::new(x, 2.5, -1.0),
                ..Transform3::IDENTITY
            };
            out.hulls.iter().any(|h| {
                cast_shape_3d(
                    &ball,
                    start,
                    Vec3::Z * 3.0,
                    &Shape3d::ConvexHull(h.clone().into()),
                    Transform3::IDENTITY,
                    1.0,
                    SimdMode::Scalar4,
                )
                .is_some()
            })
        };
        assert!(!blocked(2.5));
        assert!(blocked(0.5));
        assert!(hits(&out, Vec3::new(1.1, 2.5, 0.5)));
        assert!(hits(
            &out,
            Vec3::new(2.5, if arch { 3.9 } else { 1.1 }, 0.5)
        ));
    }
}

#[test]
fn l_c_and_hollow_frame() {
    let mut m = Mesh::default();
    m.block([0, 0, 0], [1, 5, 1]);
    m.block([1, 0, 0], [5, 1, 1]);
    improved("L", &m, Default::default());
    m.block([1, 4, 0], [5, 5, 1]);
    improved("C", &m, Default::default());
    m.block([4, 1, 0], [5, 4, 1]);
    let out = improved("frame", &m, Default::default());
    assert!(!hits(&out, Vec3::new(2.5, 2.5, 0.5)));
}

#[test]
fn chair_legs_and_back() {
    let mut m = Mesh::default();
    m.block([0, 3, 0], [5, 4, 5]);
    m.block([0, 4, 4], [5, 7, 5]);
    for x in [0, 4] {
        for z in [0, 4] {
            m.block([x, 0, z], [x + 1, 3, z + 1]);
        }
    }
    let out = improved(
        "chair",
        &m,
        VhacdParams {
            resolution: 28,
            ..Default::default()
        },
    );
    assert!(!hits(&out, Vec3::new(2.5, 1.5, 2.5)));
}

#[test]
fn torus_hole_stays_open() {
    let out = improved(
        "torus",
        &rounded(true),
        VhacdParams {
            resolution: 24,
            ..Default::default()
        },
    );
    assert!(!hits(&out, Vec3::ZERO));
    assert!(hits(&out, Vec3::new(2.0, 0.0, 0.7)));
}

#[test]
fn islands_and_forced_merge() {
    let mut m = Mesh::default();
    m.block([4, 0, 0], [5, 1, 1]);
    m.block([0, 0, 0], [1, 1, 1]);
    let out = m.cook(Default::default());
    assert_eq!(out.hulls.len(), 2);
    assert!(out.hulls[0].centroid().x < out.hulls[1].centroid().x);
    assert!(!hits(&out, Vec3::new(2.5, 0.5, 0.5)));
    let merged = m.cook(VhacdParams {
        max_convex_hulls: 1,
        ..Default::default()
    });
    assert_eq!(merged.hulls.len(), 1);
    assert!(merged.total_concavity > 0.5);
}

#[test]
fn open_sheet_and_surface_only_box() {
    let p = VhacdParams {
        fill_mode: FillMode::SurfaceOnly,
        shrink_wrap: true,
        ..Default::default()
    };
    let m = Mesh {
        vertices: vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y],
        triangles: vec![[0, 1, 2], [2, 3, 0]],
    };
    let out = m.cook(p);
    assert_eq!(out.voxel_count, 1600);
    assert!((out.total_volume - 0.025).abs() < 1e-6);
    let mut cube = Mesh::default();
    cube.block([0; 3], [1; 3]);
    let skin = cube.cook(VhacdParams {
        max_convex_hulls: 1,
        ..p
    });
    assert_eq!(skin.voxel_count, 40usize.pow(3) - 38usize.pow(3));
}

fn identical(a: &VhacdOutput, b: &VhacdOutput) {
    assert_eq!(a.grid_dims, b.grid_dims);
    assert_eq!(a.voxel_count, b.voxel_count);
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
fn repeated_reindexed_rewound_and_compacted() {
    let mut m = passage(true);
    let p = VhacdParams {
        resolution: 23,
        shrink_wrap: true,
        ..Default::default()
    };
    let expected = m.cook(p);
    identical(&expected, &m.cook(p));
    m.vertices.reverse();
    m.triangles.rotate_left(7);
    for t in &mut m.triangles {
        t.reverse();
        *t = t.map(|i| m.vertices.len() as u32 - 1 - i);
    }
    identical(&expected, &m.cook(p));
    let mesh = TriMesh3d::try_new(m.vertices, m.triangles).unwrap();
    identical(&expected, &decompose_trimesh(&mesh, &p).unwrap());
}

#[test]
fn limits_control_splitting_and_thinning() {
    let m = passage(false);
    for p in [
        VhacdParams {
            max_recursion_depth: 0,
            ..Default::default()
        },
        VhacdParams {
            min_edge_length: 30,
            ..Default::default()
        },
        VhacdParams {
            concavity: 1.0,
            ..Default::default()
        },
    ] {
        assert_eq!(m.cook(p).hulls.len(), 1);
    }
    let out = m.cook(VhacdParams {
        max_vertices_per_hull: 4,
        max_recursion_depth: 1,
        ..Default::default()
    });
    assert_eq!(out.hulls.len(), 2);
    assert!(out.hulls.iter().all(|h| h.vertices().len() == 4));
}

#[test]
fn shrink_wrap_recovers_source_box_and_ignores_unused_vertices() {
    let mut m = Mesh::default();
    m.block([0, 0, 0], [7, 3, 2]);
    m.vertices.push(Vec3::splat(100.0));
    let unwrapped = m.cook(Default::default());
    let wrapped = m.cook(VhacdParams {
        shrink_wrap: true,
        ..Default::default()
    });
    // Both paths should recover exact source faces even on a non-integral grid.
    assert_eq!(unwrapped.total_volume, 42.0);
    assert!(
        unwrapped.hulls[0]
            .vertices()
            .iter()
            .all(|p| m.vertices.contains(p))
    );
    assert_eq!(wrapped.total_volume, 42.0);
    assert!(
        wrapped.hulls[0]
            .vertices()
            .iter()
            .all(|p| m.vertices.contains(p))
    );
}

#[test]
fn larger_vertex_budget_routes_to_geometry_dispatch() {
    let enforced = rounded(false).cook(VhacdParams {
        max_vertices_per_hull: 128,
        ..Default::default()
    });
    assert_eq!(enforced.hulls.len(), 1);
    assert_eq!(enforced.hulls[0].tier(), HullDispatchTier::FastSimdSat);

    let unenforced = rounded(false).cook(VhacdParams {
        max_vertices_per_hull: 128,
        enforce_fast_sat_tier: false,
        ..Default::default()
    });
    assert_eq!(unenforced.hulls.len(), 1);
    assert_eq!(unenforced.hulls[0].tier(), HullDispatchTier::LargeGjkEpa);
}

#[test]
fn rotated_channel() {
    let mut mesh = passage(false);
    for v in &mut mesh.vertices {
        *v = Vec3::new(v.x * 0.8 - v.y * 0.6, v.y * 0.8 + v.x * 0.6, v.z);
    }
    let out = improved("rotated U", &mesh, Default::default());
    assert!(!hits(&out, Vec3::new(0.5, 3.5, 0.5)));
}

#[test]
fn equal_cost_merges_prefer_the_first_pair() {
    let mut m = Mesh::default();
    for x in [4, 2, 0] {
        m.block([x, 0, 0], [x + 1, 1, 1]);
    }
    let out = m.cook(VhacdParams {
        max_convex_hulls: 2,
        ..Default::default()
    });
    assert_eq!(out.hulls.len(), 2);
    assert!(hits(&out, Vec3::new(1.5, 0.5, 0.5)));
    assert!(!hits(&out, Vec3::new(3.5, 0.5, 0.5)));
}

#[test]
fn maximum_axis_and_exact_grid_budget() {
    let mut m = Mesh::default();
    m.block([0; 3], [128, 1, 2]);
    let out = m.cook(VhacdParams {
        resolution: 128,
        max_voxels: 256,
        ..Default::default()
    });
    assert_eq!(out.grid_dims, [128, 1, 2]);
    assert_eq!(out.voxel_count, 256);
    assert_eq!(out.total_volume, 256.0);
}

#[test]
fn triangle_sat_includes_exact_corner_touches_only_on_the_inside_diagonal() {
    let mesh = Mesh {
        vertices: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
        triangles: vec![[0, 1, 2]],
    };
    let out = mesh.cook(VhacdParams {
        resolution: 16,
        fill_mode: FillMode::SurfaceOnly,
        ..Default::default()
    });
    // A cell intersects x+y <= 16 precisely when its lower corner does.
    let expected = (0..16)
        .flat_map(|x| (0..16).map(move |y| x + y))
        .filter(|&s| s <= 16)
        .count();
    assert_eq!(out.voxel_count, expected);
    assert_eq!(out.total_concavity, 0.0);
}
