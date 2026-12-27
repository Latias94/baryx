//! Geometry oracles measured on the cooked solids, independent of split decisions.
use baryx_foundation::{
    bvh::Ray3d,
    math::{Transform3, Vec3, sin_cos},
    simd::SimdMode,
};
use baryx_geom3d::{Shape3d, raycast_shape_3d};
use baryx_vhacd::{DecomposeMode, FillMode, VhacdOutput, VhacdParams, decompose_mesh};
use core::f32::consts::{FRAC_PI_2, TAU};

const MODES: [DecomposeMode; 2] = [DecomposeMode::Voxel, DecomposeMode::MeshCut];

#[derive(Default)]
struct Mesh {
    vertices: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
}

impl Mesh {
    fn quad(&mut self, [a, b, c, d]: [u32; 4]) {
        self.triangles.extend([[a, b, c], [a, c, d]]);
    }

    // Extrude one continuous boundary, with no internal box faces or T-junctions.
    fn prism(profile: &[[f32; 2]], caps: &[[u32; 4]], depth: f32) -> Self {
        let mut m = Self::default();
        let n = profile.len() as u32;
        for z in [0.0, depth] {
            m.vertices
                .extend(profile.iter().map(|&[x, y]| Vec3::new(x, y, z)));
        }
        for &[a, b, c, d] in caps {
            m.quad([d, c, b, a]);
            m.quad([a + n, b + n, c + n, d + n]);
        }
        for i in 0..n {
            let j = (i + 1) % n;
            m.quad([i, j, j + n, i + n]);
        }
        m
    }

    fn add_box(&mut self, lo: Vec3, size: Vec3) {
        let base = self.vertices.len() as u32;
        let b = Self::prism(
            &[[0., 0.], [size.x, 0.], [size.x, size.y], [0., size.y]],
            &[[0, 1, 2, 3]],
            size.z,
        );
        self.vertices.extend(b.vertices.into_iter().map(|p| p + lo));
        self.triangles
            .extend(b.triangles.into_iter().map(|t| t.map(|i| i + base)));
    }

    fn cook(&self, params: VhacdParams, transform: impl Fn(Vec3) -> Vec3) -> VhacdOutput {
        let points: Vec<_> = self.vertices.iter().copied().map(transform).collect();
        let out = decompose_mesh(&points, &self.triangles, &params).unwrap();
        assert!(!out.hulls.is_empty() && out.hulls.len() <= params.max_convex_hulls);
        assert!(out.total_volume > 0. && out.total_volume.is_finite());
        out
    }
}

fn arch() -> Mesh {
    Mesh::prism(
        &[
            [0., 0.],
            [0.6, 0.],
            [0.6, 3.4],
            [3.4, 3.4],
            [3.4, 0.],
            [4., 0.],
            [4., 4.],
            [0., 4.],
        ],
        &[[0, 1, 2, 7], [7, 2, 3, 6], [3, 4, 5, 6]],
        1.,
    )
}

fn torus() -> Mesh {
    let mut m = Mesh::default();
    let (rings, sides) = (16, 8);
    for i in 0..rings {
        let (s, c) = sin_cos(TAU * i as f32 / rings as f32);
        for j in 0..sides {
            let (z, r) = sin_cos(TAU * j as f32 / sides as f32);
            let radius = 2.5 + r;
            m.vertices.push(Vec3::new(c * radius, s * radius, z));
            let a = i * sides;
            let b = (i + 1) % rings * sides;
            let k = (j + 1) % sides;
            m.quad([a + j, b + j, b + k, a + k]);
        }
    }
    m
}

fn bowl() -> Mesh {
    let mut m = Mesh::default();
    m.vertices.push(Vec3::new(0., 0., -2.));
    for i in 0..16 {
        let (r, h) = sin_cos(FRAC_PI_2 * (i + 1) as f32 / 16.);
        for j in 0..32 {
            let (s, c) = sin_cos(TAU * j as f32 / 32.);
            m.vertices.push(Vec3::new(r * c, r * s, -h) * 2.);
            let a = 1 + i * 32 + j;
            let b = 1 + i * 32 + (j + 1) % 32;
            if i == 0 {
                m.triangles.push([0, a, b]);
            } else {
                m.quad([a - 32, a, b, b - 32]);
            }
        }
    }
    assert_eq!(m.triangles.len(), 992);
    m
}

fn hits(out: &VhacdOutput, origin: Vec3, dir: Vec3, max_t: f32) -> usize {
    let ray = Ray3d { origin, dir, max_t };
    out.hulls
        .iter()
        .filter(|&h| {
            raycast_shape_3d(
                &Shape3d::ConvexHull(h.clone().into()),
                Transform3::IDENTITY,
                ray,
                SimdMode::Scalar4,
            )
            .is_some()
        })
        .count()
}

#[test]
fn vhacd_scale_invariance_cm_m_hm() {
    let bracket = Mesh::prism(
        &[[0., 0.], [4., 0.], [4., 1.], [1., 1.], [1., 4.], [0., 4.]],
        &[[0, 1, 2, 3], [0, 3, 4, 5]],
        1.,
    );
    for (name, mesh) in [("L", bracket), ("torus", torus())] {
        for mode in MODES {
            let params = VhacdParams {
                mode,
                ..Default::default()
            };
            let mut reference = None;
            for scale in [1.0_f32, 0.01, 100.] {
                let out = mesh.cook(params, |p| p * scale);
                let vol = out.total_volume / f64::from(scale).powi(3);
                let (count, base) = *reference.get_or_insert((out.hulls.len(), vol));
                let escaped = mesh
                    .vertices
                    .iter()
                    .filter(|&&p| {
                        !out.hulls.iter().any(|h| {
                            h.planes()
                                .iter()
                                .all(|pl| pl.separation(p * scale) <= 1.0e-3 * scale)
                        })
                    })
                    .count();
                let gap = if name == "L" {
                    Vec3::new(2.5, 2.5, -2.)
                } else {
                    -Vec3::Z * 2.
                };
                assert_eq!(
                    hits(&out, gap * scale, Vec3::Z, 4. * scale),
                    0,
                    "sealed {name} {mode:?} {scale}"
                );
                assert!(count > 1, "sealed {name} {mode:?}");
                assert_eq!(out.hulls.len(), count, "{name} {mode:?} {scale}");
                assert!(
                    (vol - base).abs() / base < 0.03,
                    "{name} {mode:?} {scale} volume {vol} vs {base}"
                );
                assert_eq!(escaped, 0, "{name} {mode:?} {scale}");
            }
        }
    }
}

#[test]
fn vhacd_se3_137deg_volume_and_passage_invariance() {
    let channel = Mesh::prism(
        &[
            [0., 0.],
            [2.4, 0.],
            [2.4, 0.3],
            [0.3, 0.3],
            [0.3, 1.5],
            [2.4, 1.5],
            [2.4, 1.8],
            [0., 1.8],
        ],
        &[[0, 1, 2, 3], [0, 3, 4, 7], [4, 5, 6, 7]],
        1.2,
    );
    let n = Vec3::new(0.3, 0.7, -0.6).normalize_or_zero();
    let (s, c) = sin_cos(137_f32.to_radians());
    let rotate = |p: Vec3| p * c + n.cross(p) * s + n * (n.dot(p) * (1. - c));
    let transform = |p| rotate(p) + Vec3::new(13.7, -4.2, 8.9);
    for (name, mesh, ray) in [
        ("arch", arch(), Vec3::new(2., 2., -1.)),
        ("channel", channel, Vec3::new(1.2, 0.9, -1.)),
    ] {
        for mode in MODES {
            let params = VhacdParams {
                mode,
                ..Default::default()
            };
            let orig = mesh.cook(params, |p| p);
            let moved = mesh.cook(params, transform);

            assert_eq!(hits(&orig, ray, Vec3::Z, 4.), 0, "{name} {mode:?}");
            assert_eq!(
                hits(&moved, transform(ray), rotate(Vec3::Z), 4.),
                0,
                "{name} {mode:?}"
            );
            assert!(
                (moved.total_volume - orig.total_volume).abs() / orig.total_volume < 0.06,
                "{name} {mode:?} volumes {} vs {}",
                orig.total_volume,
                moved.total_volume
            );
        }
    }
}

#[test]
fn vhacd_raycast_parity_thin_fin_open_bowl_and_concave_plus_debris() {
    let mut fin = Mesh::default();
    fin.add_box(Vec3::ZERO, Vec3::new(4., 4., 1.));
    // Both faces lie between cell centers at x=1.95 and x=2.05.
    fin.add_box(Vec3::new(1.98, 0.5, 1.), Vec3::new(0.04, 3., 2.));
    let out = fin.cook(
        VhacdParams {
            resolution: 40,
            fill_mode: FillMode::RaycastParity,
            ..Default::default()
        },
        |p| p,
    );
    assert!(hits(&out, Vec3::new(0., 2., 2.5), Vec3::X, 4.) > 0);

    let out = bowl().cook(
        VhacdParams {
            mode: DecomposeMode::MeshCut,
            ..Default::default()
        },
        |p| p,
    );
    let eye = Vec3::Z;
    assert_eq!(
        hits(&out, eye, -Vec3::Z, 2.8),
        0,
        "artificial lid above the bottom"
    );
    assert!(hits(&out, eye, -Vec3::Z, 3.1) > 0, "missing bottom");

    let mut debris = arch();
    for i in 0..65 {
        let x = 0.16 + 0.3 * (i % 13) as f32;
        let y = 0.16 + 0.3 * (i / 13) as f32;
        debris.add_box(Vec3::new(x, y, 1.5), Vec3::splat(0.05));
    }
    for mode in MODES {
        let out = debris.cook(
            VhacdParams {
                mode,
                max_convex_hulls: 16,
                ..Default::default()
            },
            |p| p,
        );
        assert_eq!(
            hits(&out, Vec3::new(2., 2., -1.), Vec3::Z, 4.),
            0,
            "sealed arch {mode:?}"
        );
        assert!(
            hits(&out, Vec3::new(0.3, 2., -1.), Vec3::Z, 4.) > 0,
            "missing jamb {mode:?}"
        );
    }
}
