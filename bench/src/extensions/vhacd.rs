use super::*;
use baryx::foundation::math::sin_cos;
use baryx::geom3d::{
    ConvexHull3d, HullDispatchTier, MAX_FAST_HULL_EDGES, MAX_FAST_HULL_FACES,
    MAX_FAST_HULL_VERTICES, raycast_shape_3d,
};
use baryx_vhacd::{CookedCompoundBlob, DecomposeMode, VhacdOutput, VhacdParams, decompose_mesh};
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
            x.radius().to_bits() == y.radius().to_bits()
                && x.vertices()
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

impl Mesh {
    fn block_f32(&mut self, lo: [f32; 3], hi: [f32; 3]) {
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

    fn doorway_arch() -> (Self, f64) {
        let mut m = Self::default();
        m.block_f32([0.0, 0.0, 0.0], [0.45, 4.7, 0.9]);
        m.block_f32([4.55, 0.0, 0.0], [5.0, 4.7, 0.9]);
        m.block_f32([0.45, 4.25, 0.0], [4.55, 4.7, 0.9]);
        let exact = 2.0 * (0.45 * 4.7 * 0.9) + (4.1 * 0.45 * 0.9);
        (m, exact)
    }

    fn hollow_torus(major_r: f32, minor_r: f32, major_seg: u32, minor_seg: u32) -> (Self, f64) {
        let mut m = Self::default();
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
        let vol = m.signed_volume();
        (m, vol)
    }
}

fn all_fast_simd_sat(hulls: &[ConvexHull3d]) -> bool {
    !hulls.is_empty()
        && hulls.iter().all(|h| {
            h.tier() == HullDispatchTier::FastSimdSat
                && h.vertices().len() <= MAX_FAST_HULL_VERTICES
                && h.faces().len() <= MAX_FAST_HULL_FACES
                && h.half_edges().len() / 2 <= MAX_FAST_HULL_EDGES
        })
}

fn ray_hits_any(hulls: &[ConvexHull3d], origin: Vec3, dir: Vec3, max_t: f32) -> bool {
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

pub(super) fn meshcut_quality_gate(scale: Scale) -> ExtensionRecord {
    let (torus, torus_vol) = Mesh::hollow_torus(
        2.0,
        0.65,
        scale.size(16, 24) as u32,
        scale.size(10, 14) as u32,
    );
    let (arch, arch_vol) = Mesh::doorway_arch();

    let torus_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: scale.size(16, 20) as u32,
        max_convex_hulls: 16,
        enforce_fast_sat_tier: true,
        ..Default::default()
    };
    let torus_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 16,
        hausdorff_threshold: 0.04,
        enforce_fast_sat_tier: true,
        ..Default::default()
    };
    let arch_voxel_params = VhacdParams {
        mode: DecomposeMode::Voxel,
        resolution: 16,
        max_convex_hulls: 8,
        enforce_fast_sat_tier: true,
        ..Default::default()
    };
    let arch_cut_params = VhacdParams {
        mode: DecomposeMode::MeshCut,
        max_convex_hulls: 8,
        hausdorff_threshold: 0.03,
        enforce_fast_sat_tier: true,
        ..Default::default()
    };

    let torus_voxel = torus.decompose(&torus_voxel_params);
    let arch_voxel = arch.decompose(&arch_voxel_params);
    let torus_cut_ref = torus.decompose(&torus_cut_params);
    let arch_cut_ref = arch.decompose(&arch_cut_params);

    let mut m = Meter::default();
    let repeats = scale.size(2, 4);
    for _ in 0..repeats {
        let t_cut = m.sample(|| torus.decompose(&torus_cut_params));
        m.check(identical(&torus_cut_ref, &t_cut));
        let a_cut = m.sample(|| arch.decompose(&arch_cut_params));
        m.check(identical(&arch_cut_ref, &a_cut));
    }

    let mut false_hits = 0usize;
    for offset in [
        Vec3::ZERO,
        Vec3::new(0.4, 0.0, 0.0),
        Vec3::new(-0.4, 0.0, 0.0),
        Vec3::new(0.0, 0.4, 0.0),
        Vec3::new(0.0, -0.4, 0.0),
    ] {
        let origin = offset + Vec3::new(0.0, 0.0, -3.0);
        false_hits += usize::from(ray_hits_any(&torus_voxel.hulls, origin, Vec3::Z, 6.0));
        false_hits += usize::from(ray_hits_any(&torus_cut_ref.hulls, origin, Vec3::Z, 6.0));
    }
    for x in [1.2_f32, 2.5, 3.8] {
        for y in [0.5_f32, 2.0, 3.5] {
            let origin = Vec3::new(x, y, -2.0);
            false_hits += usize::from(ray_hits_any(&arch_voxel.hulls, origin, Vec3::Z, 4.0));
            false_hits += usize::from(ray_hits_any(&arch_cut_ref.hulls, origin, Vec3::Z, 4.0));
        }
    }
    // Solid positive-hit probe rays: 4 azimuths around the torus ring + left pillar, right pillar,
    // and lintel of the doorway arch, verified on BOTH MeshCut and Voxel decompositions.
    let solid_probes = [
        (&torus_cut_ref.hulls, Vec3::new(2.0, 0.0, -3.0), 6.0_f32),
        (&torus_cut_ref.hulls, Vec3::new(0.0, 2.0, -3.0), 6.0_f32),
        (&torus_cut_ref.hulls, Vec3::new(-2.0, 0.0, -3.0), 6.0_f32),
        (&torus_cut_ref.hulls, Vec3::new(0.0, -2.0, -3.0), 6.0_f32),
        (&arch_cut_ref.hulls, Vec3::new(0.225, 2.0, -2.0), 4.0_f32),
        (&arch_cut_ref.hulls, Vec3::new(4.775, 2.0, -2.0), 4.0_f32),
        (&arch_cut_ref.hulls, Vec3::new(2.5, 4.475, -2.0), 4.0_f32),
        (&torus_voxel.hulls, Vec3::new(2.0, 0.0, -3.0), 6.0_f32),
        (&torus_voxel.hulls, Vec3::new(0.0, 2.0, -3.0), 6.0_f32),
        (&torus_voxel.hulls, Vec3::new(-2.0, 0.0, -3.0), 6.0_f32),
        (&torus_voxel.hulls, Vec3::new(0.0, -2.0, -3.0), 6.0_f32),
        (&arch_voxel.hulls, Vec3::new(0.225, 2.0, -2.0), 4.0_f32),
        (&arch_voxel.hulls, Vec3::new(4.775, 2.0, -2.0), 4.0_f32),
        (&arch_voxel.hulls, Vec3::new(2.5, 4.475, -2.0), 4.0_f32),
    ];
    let solid_hits = solid_probes
        .iter()
        .filter(|&&(hulls, origin, max_t)| ray_hits_any(hulls, origin, Vec3::Z, max_t))
        .count();
    let solid_hits_ok = solid_hits == solid_probes.len();

    let fast_sat_ok = all_fast_simd_sat(&torus_voxel.hulls)
        && all_fast_simd_sat(&torus_cut_ref.hulls)
        && all_fast_simd_sat(&arch_voxel.hulls)
        && all_fast_simd_sat(&arch_cut_ref.hulls);

    let torus_voxel_bloat = torus_voxel.total_volume / torus_vol;
    let torus_cut_bloat = torus_cut_ref.total_volume / torus_vol;
    let arch_voxel_bloat = arch_voxel.total_volume / arch_vol;
    let arch_cut_bloat = arch_cut_ref.total_volume / arch_vol;

    let torus_blob = CookedCompoundBlob::encode(&torus_cut_ref).unwrap();
    let torus_rt = torus_blob.decode().unwrap();
    let torus_reencoded = CookedCompoundBlob::encode(&torus_rt).unwrap();
    let arch_blob = CookedCompoundBlob::encode(&arch_cut_ref).unwrap();
    let arch_rt = arch_blob.decode().unwrap();
    let arch_reencoded = CookedCompoundBlob::encode(&arch_rt).unwrap();
    let blob_roundtrip_ok = identical(&torus_cut_ref, &torus_rt)
        && identical(&arch_cut_ref, &arch_rt)
        && torus_blob.as_bytes() == torus_reencoded.as_bytes()
        && arch_blob.as_bytes() == arch_reencoded.as_bytes()
        && torus_blob.checksum() == torus_reencoded.checksum()
        && arch_blob.checksum() == arch_reencoded.checksum();

    let volume_retention_ok =
        torus_cut_bloat >= 0.85 && torus_voxel_bloat >= 0.85 && arch_cut_bloat >= 0.85;
    let torus_tight_ok = torus_cut_bloat <= 1.09 && torus_voxel_bloat <= 1.12;
    let arch_exact_ok =
        (arch_cut_bloat - 1.0).abs() < 0.01 && (arch_voxel_bloat - 1.0).abs() < 0.01;
    let passed = false_hits == 0
        && solid_hits_ok
        && fast_sat_ok
        && blob_roundtrip_ok
        && volume_retention_ok
        && torus_tight_ok
        && arch_exact_ok;

    m.finish(
        "V1",
        passed,
        vec![
            ("torus_meshcut_bloat", torus_cut_bloat),
            ("torus_voxel_bloat", torus_voxel_bloat),
            ("arch_meshcut_bloat", arch_cut_bloat),
            ("arch_voxel_bloat", arch_voxel_bloat),
            ("false_hole_hits", false_hits as f64),
            ("solid_probe_hits", solid_hits as f64),
            ("fast_sat_ok", f64::from(u8::from(fast_sat_ok))),
            ("blob_roundtrip_ok", f64::from(u8::from(blob_roundtrip_ok))),
            ("torus_hulls", torus_cut_ref.hulls.len() as f64),
            ("arch_hulls", arch_cut_ref.hulls.len() as f64),
        ],
    )
}
