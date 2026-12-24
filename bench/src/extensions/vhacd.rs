use super::*;
use baryx::foundation::math::sin_cos;
use baryx_vhacd::{VhacdOutput, VhacdParams, decompose_mesh};
use std::f32::consts::TAU;

#[derive(Default)]
struct Mesh {
    vertices: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
}
impl Mesh {
    // Touching closed solids form one connected voxel component.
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
    fn channel(arch: bool) -> Self {
        let mut m = Self::default();
        let depth = if arch { 1 } else { 6 };
        let y = if arch { 4 } else { 0 };
        m.block([0, 0, 0], [1, 5, depth]);
        m.block([4, 0, 0], [5, 5, depth]);
        m.block([1, y, 0], [4, y + 1, depth]);
        m
    }
    fn chair() -> Self {
        let mut m = Self::default();
        m.block([0, 3, 0], [5, 4, 5]);
        m.block([0, 4, 4], [5, 7, 5]);
        for x in [0, 4] {
            for z in [0, 4] {
                m.block([x, 0, z], [x + 1, 3, z + 1]);
            }
        }
        m
    }
    fn torus() -> Self {
        let mut m = Self::default();
        for i in 0..16 {
            let (s, c) = sin_cos(TAU * i as f32 / 16.);
            let r = 2. + 0.7 * c;
            for j in 0..32 {
                let (y, x) = sin_cos(TAU * j as f32 / 32.);
                m.vertices.push(Vec3::new(x * r, y * r, 0.7 * s));
                let at = |u: u32, v: u32| (u % 16) * 32 + v % 32;
                let (a, b, c, d) = (at(i, j), at(i, j + 1), at(i + 1, j), at(i + 1, j + 1));
                m.triangles.extend([[a, b, c], [c, b, d]]);
            }
        }
        m
    }
    fn decompose(&self, params: &VhacdParams) -> VhacdOutput {
        decompose_mesh(&self.vertices, &self.triangles, params).unwrap()
    }
}
fn identical(a: &VhacdOutput, b: &VhacdOutput) -> bool {
    let bits = |v: &Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
    a.grid_dims == b.grid_dims
        && a.voxel_count == b.voxel_count
        && a.voxel_size.to_bits() == b.voxel_size.to_bits()
        && a.total_volume.to_bits() == b.total_volume.to_bits()
        && a.total_concavity.to_bits() == b.total_concavity.to_bits()
        && a.hulls.len() == b.hulls.len()
        && a.hulls.iter().zip(&b.hulls).all(|(x, y)| {
            x.vertices()
                .iter()
                .map(bits)
                .eq(y.vertices().iter().map(bits))
                && x.faces() == y.faces()
                && x.half_edges() == y.half_edges()
                && x.unit_mass() == y.unit_mass()
        })
}

pub(super) fn cook(scale: Scale) -> ExtensionRecord {
    let mut meshes = vec![("arch_reduction", Mesh::channel(true))];
    if scale == Scale::Full {
        meshes.extend([
            ("u_channel_reduction", Mesh::channel(false)),
            ("chair_reduction", Mesh::chair()),
            ("torus_reduction", Mesh::torus()),
        ]);
    }
    let mut m = Meter::default();
    let mut metrics = Vec::new();
    let mut peak_hulls = 0;
    let mut baseline = f64::INFINITY;
    for (name, mesh) in meshes {
        let params = VhacdParams {
            resolution: scale.size(16, 28) as u32,
            concavity: 0.001,
            max_convex_hulls: 24,
            ..Default::default()
        };
        let single = mesh.decompose(&VhacdParams {
            max_convex_hulls: 1,
            max_recursion_depth: 0,
            ..params
        });
        let reference = mesh.decompose(&params);
        m.check(single.hulls.len() == 1 && single.total_concavity > 0.);
        baseline = min_f64(baseline, single.total_concavity);
        let mut reduction = 1.;
        for _ in 0..scale.size(2, 5) {
            let cooked = m.sample(|| mesh.decompose(&params));
            let quality = 1. - cooked.total_concavity / single.total_concavity;
            m.check(
                (0.9..=1.).contains(&quality)
                    && (2..=params.max_convex_hulls).contains(&cooked.hulls.len())
                    && identical(&reference, &cooked),
            );
            reduction = min_f64(reduction, quality);
            peak_hulls = peak_hulls.max(cooked.hulls.len());
        }
        metrics.push((name, reduction));
    }
    metrics.push(("min_unsplit_concavity", baseline));
    metrics.push(("max_hulls", peak_hulls as f64));
    m.finish("E9", true, metrics)
}
