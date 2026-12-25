//! Shared panic-free fuzz entry points and deterministic seed-corpus harness for Baryx.

#![forbid(unsafe_code)]

use std::sync::Arc;

use baryx_2d::World2d;
use baryx_3d::{
    BodyDesc3d, Box3d, Capsule3d, ConvexHull3d, CookedMeshBlob, Cylinder3d, Quat, Shape3d,
    ShapeDesc3d, Sphere3d, Transform3, TriMesh3d, Vec3, World3d,
};
use baryx_foundation::simd::SimdMode;
use baryx_geom3d::{closest_points, collide_convex_gjk_epa, collide_shapes_3d};
use baryx_vhacd::{FillMode, VhacdParams, decompose_mesh};

/// Simple deterministic SplitMix64 generator for seed-corpus mutation outside `cargo-fuzz`.
#[derive(Copy, Clone, Debug)]
pub struct SeedRng(pub u64);

impl SeedRng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let w = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&w[..n]);
        }
    }
}

fn read_f32(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_vec3(bytes: &[u8]) -> Vec3 {
    Vec3::new(
        read_f32(&bytes[0..4]),
        read_f32(&bytes[4..8]),
        read_f32(&bytes[8..12]),
    )
}

/// Fuzz target 1: untrusted `BARYXWLD` binary decode for both 2D & 3D worlds.
pub fn fuzz_baryxwld_decode(data: &[u8]) {
    let mut w3 = World3d::new();
    if w3.decode_binary_state(data).is_ok() {
        let mut re = Vec::new();
        let _ = w3.encode_binary_state(&mut re);
    }
    let mut w2 = World2d::new();
    if w2.decode_binary_state(data).is_ok() {
        let mut re = Vec::new();
        let _ = w2.encode_binary_state(&mut re);
    }
}

/// Fuzz target 2: untrusted `BARYXMSH` cooked mesh verification & load.
pub fn fuzz_baryxmsh_decode(data: &[u8]) {
    if let Ok(mesh) = CookedMeshBlob::load_bytes(data) {
        assert!(!mesh.indices().is_empty());
        let recooked = CookedMeshBlob::cook(&mesh);
        let _ = CookedMeshBlob::load_bytes(recooked.to_bytes());
    }
}

/// Fuzz target 3: arbitrary / degenerate point clouds fed to `ConvexHull3d::try_from_points`.
pub fn fuzz_convex_hull_points(data: &[u8]) {
    if data.len() < 4 {
        return;
    }
    let raw_radius = read_f32(&data[0..4]);
    let radius = if raw_radius.is_finite() && (0.0..=10.0).contains(&raw_radius) {
        raw_radius
    } else {
        0.0
    };
    let mut pts = Vec::new();
    for chunk in data[4..].as_chunks::<12>().0.iter().take(128) {
        pts.push(read_vec3(chunk));
    }
    if let Ok(hull) = ConvexHull3d::try_from_points(&pts, radius) {
        assert!(hull.vertices().len() >= 4 && hull.faces().len() >= 4);
    }
}

/// Fuzz target 4: hostile triangle soups fed to `baryx_vhacd::decompose_mesh` (bounded resolution).
pub fn fuzz_vhacd_decompose(data: &[u8]) {
    if data.len() < 16 {
        return;
    }
    let fill_mode = match data[0] % 3 {
        0 => FillMode::FloodFill,
        1 => FillMode::SurfaceOnly,
        _ => FillMode::RaycastParity,
    };
    let shrink_wrap = (data[1] & 1) != 0;
    let v_count = ((data[2] as usize) % 24).max(3);
    let t_count = ((data[3] as usize) % 32).max(1);
    let rest = &data[4..];
    if rest.len() < v_count * 12 {
        return;
    }
    let mut verts = Vec::with_capacity(v_count);
    for i in 0..v_count {
        verts.push(read_vec3(&rest[i * 12..(i + 1) * 12]));
    }
    let idx_bytes = &rest[v_count * 12..];
    let mut tris = Vec::with_capacity(t_count);
    for chunk in idx_bytes.as_chunks::<3>().0.iter().take(t_count) {
        tris.push([
            (chunk[0] as usize % v_count) as u32,
            (chunk[1] as usize % v_count) as u32,
            (chunk[2] as usize % v_count) as u32,
        ]);
    }
    if tris.is_empty() {
        return;
    }
    let params = VhacdParams {
        resolution: 16,
        max_voxels: 16 * 16 * 16,
        max_convex_hulls: 4,
        max_recursion_depth: 3,
        fill_mode,
        shrink_wrap,
        ..Default::default()
    };
    let _ = decompose_mesh(&verts, &tris, &params);
}

/// Fuzz target 5: GJK/EPA & narrowphase on degenerate overlapping point clouds and primitives.
pub fn fuzz_gjk_epa_clouds(data: &[u8]) {
    if data.len() < 96 {
        return;
    }
    let mode = match data[0] % 2 {
        0 => SimdMode::Scalar4,
        _ => SimdMode::Wide4,
    };
    let pos_b = read_vec3(&data[4..16]);
    let q_raw = Quat::from_xyzw(
        read_f32(&data[16..20]),
        read_f32(&data[20..24]),
        read_f32(&data[24..28]),
        read_f32(&data[28..32]),
    );
    let q_b = q_raw.normalize();
    let tf_a = Transform3::IDENTITY;
    let tf_b = Transform3 { p: pos_b, q: q_b };

    let mut pts_a = Vec::new();
    let mut pts_b = Vec::new();
    for (i, chunk) in data[32..].as_chunks::<12>().0.iter().take(32).enumerate() {
        if i % 2 == 0 {
            pts_a.push(read_vec3(chunk));
        } else {
            pts_b.push(read_vec3(chunk));
        }
    }

    if let (Ok(ha), Ok(hb)) = (
        ConvexHull3d::try_from_points(&pts_a, 0.0),
        ConvexHull3d::try_from_points(&pts_b, 0.0),
    ) {
        let _ = closest_points(&ha, tf_a, &hb, tf_b);
        let _ = collide_convex_gjk_epa(&ha, tf_a, &hb, tf_b, 0.02);
        let sa = Shape3d::ConvexHull(Arc::new(ha));
        let sb = Shape3d::ConvexHull(Arc::new(hb));
        let m = collide_shapes_3d(&sa, tf_a, &sb, tf_b, 0.02, mode);
        for pt in m.points.iter().take(m.point_count as usize) {
            assert!(pt.separation.is_finite());
        }
    } else {
        // Fallback: stress primitives with arbitrary fuzz transforms.
        let sa = Shape3d::Cylinder(Cylinder3d::try_new(0.4, 0.25).unwrap());
        let sb = match data[1] % 3 {
            0 => Shape3d::Box(Box3d::try_new(Vec3::new(0.3, 0.2, 0.4)).unwrap()),
            1 => Shape3d::Capsule(Capsule3d::try_vertical(0.3, 0.15).unwrap()),
            _ => Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()),
        };
        let _ = collide_shapes_3d(&sa, tf_a, &sb, tf_b, 0.02, mode);
    }
}

/// Generates valid mutated seed payloads for `baryxwld_decode` deterministic harness.
pub fn run_seed_harness_baryxwld() {
    let mut w = World3d::new();
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    w.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w.step(1.0 / 60.0).unwrap();
    let mut seed = Vec::new();
    w.encode_binary_state(&mut seed).unwrap();

    fuzz_baryxwld_decode(&[]);
    fuzz_baryxwld_decode(&seed);
    let mut rng = SeedRng(0x5EED_0001);
    for i in 0..128 {
        let mut mutated = seed.clone();
        if i % 3 == 0 && !mutated.is_empty() {
            let cut = (rng.next_u64() as usize) % mutated.len();
            mutated.truncate(cut);
        } else if !mutated.is_empty() {
            for _ in 0..4 {
                let idx = (rng.next_u64() as usize) % mutated.len();
                mutated[idx] ^= (rng.next_u64() & 0xFF) as u8;
            }
        }
        fuzz_baryxwld_decode(&mutated);
    }
}

/// Generates valid mutated seed payloads for `baryxmsh_decode` deterministic harness.
pub fn run_seed_harness_baryxmsh() {
    let mesh = TriMesh3d::try_new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
        vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    .unwrap();
    let blob = CookedMeshBlob::cook(&mesh);
    let seed = blob.to_bytes().to_vec();

    fuzz_baryxmsh_decode(&[]);
    fuzz_baryxmsh_decode(&seed);
    let mut rng = SeedRng(0x5EED_0002);
    for i in 0..128 {
        let mut mutated = seed.clone();
        if i % 3 == 0 && !mutated.is_empty() {
            let cut = (rng.next_u64() as usize) % mutated.len();
            mutated.truncate(cut);
        } else if !mutated.is_empty() {
            for _ in 0..4 {
                let idx = (rng.next_u64() as usize) % mutated.len();
                mutated[idx] ^= (rng.next_u64() & 0xFF) as u8;
            }
        }
        fuzz_baryxmsh_decode(&mutated);
    }
}

/// Deterministic seed harness for `convex_hull_points`.
pub fn run_seed_harness_convex_hull() {
    let mut rng = SeedRng(0x5EED_0003);
    let mut buf = vec![0u8; 512];
    for _ in 0..128 {
        rng.fill_bytes(&mut buf);
        fuzz_convex_hull_points(&buf);
    }
}

/// Deterministic seed harness for `vhacd_decompose`.
pub fn run_seed_harness_vhacd() {
    let mut rng = SeedRng(0x5EED_0004);
    let mut buf = vec![0u8; 384];
    for _ in 0..64 {
        rng.fill_bytes(&mut buf);
        fuzz_vhacd_decompose(&buf);
    }
}

/// Deterministic seed harness for `gjk_epa_clouds`.
pub fn run_seed_harness_gjk_epa() {
    let mut rng = SeedRng(0x5EED_0005);
    let mut buf = vec![0u8; 512];
    for _ in 0..128 {
        rng.fill_bytes(&mut buf);
        fuzz_gjk_epa_clouds(&buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_seed_harnesses_never_panic() {
        run_seed_harness_baryxwld();
        run_seed_harness_baryxmsh();
        run_seed_harness_convex_hull();
        run_seed_harness_vhacd();
        run_seed_harness_gjk_epa();
    }
}
