//! Projected entry points in the same integer domain as the decoded-slab
//! thresholds in the walker. No float-to-grid estimates enter the proof.
use super::{Accel, EMPTY, LEAF, Node, xyz};
use alloc::vec::Vec;

#[derive(Debug, PartialEq)]
pub(super) struct Table {
    axis: u8,
    shift: u8,
    guard: u16,
    entries: Vec<u32>,
}

impl Table {
    pub(super) fn build(tree: &Accel, root: &Node) -> Option<Self> {
        let packet_count = tree.packets.len();
        if packet_count < 1024 {
            return None;
        }
        tree.fast_quant_params()?;
        let lo = xyz(tree.bounds.min);
        let hi = xyz(tree.bounds.max);
        let span = |k: usize| f64::from(hi[k]) - f64::from(lo[k]);
        let axis = (0..3).find(|&k| {
            let width = baryx_foundation::math::min_f64(span((k + 1) % 3), span((k + 2) % 3));
            width > 0. && span(k) * 4. <= width
        })?;
        // Scale tile resolution with mesh size while keeping the table a tiny
        // fraction of packet memory (16 KiB / 64 KiB / 256 KiB).
        // Leave a seam (`guard`) on either side of each tile for outward-rounded child bounds.
        let (shift, guard) = if packet_count >= 24_576 {
            (8u8, 4u16)
        } else if packet_count >= 8_192 {
            (9u8, 6u16)
        } else {
            (10u8, 8u16)
        };
        let shift_usize = usize::from(shift);
        let side = 1usize << (16 - shift_usize);
        let tile_len = 1u16 << shift;
        let width = tile_len - 1 - 2 * guard;
        let mut entries = Vec::new();
        entries.try_reserve_exact(side * side).ok()?;
        let mut non_empty = 0usize;
        for tile in 0..side * side {
            let x = (((tile % side) << shift_usize) as u16) + guard;
            let y = (((tile / side) << shift_usize) as u16) + guard;
            let entry = descend_unique(tree, root, axis, EMPTY, [x, y], [x + width, y + width]);
            if entry != EMPTY {
                non_empty += 1;
            }
            entries.push(entry);
        }
        // Drop tables on overlapping multi-deck slabs where almost every tile
        // falls back to root, avoiding wasted RAM and cold lookup overhead.
        if non_empty * 8 < entries.len() {
            return None;
        }
        Some(Self {
            axis: axis as u8,
            shift,
            guard,
            entries,
        })
    }
}

#[inline(always)]
fn descend_unique(
    tree: &Accel,
    root: &Node,
    axis: usize,
    seed: u32,
    low: [u16; 2],
    high: [u16; 2],
) -> u32 {
    if seed != EMPTY && seed & LEAF != 0 {
        return seed;
    }
    let mut entry = seed;
    let mut node = if seed == EMPTY {
        root
    } else {
        &tree.nodes[seed as usize]
    };
    while let Some(child) = unique_child(node, axis, low, high) {
        entry = child;
        if child & LEAF != 0 {
            break;
        }
        node = &tree.nodes[child as usize];
    }
    entry
}

fn unique_child(node: &Node, axis: usize, low: [u16; 2], high: [u16; 2]) -> Option<u32> {
    let mut found = None;
    let i = (axis + 1) % 3;
    let j = (axis + 2) % 3;
    for (lane, &id) in node.child.iter().enumerate() {
        if id == EMPTY
            || node.planes[0][i][lane] > high[0]
            || node.planes[1][i][lane] < low[0]
            || node.planes[0][j][lane] > high[1]
            || node.planes[1][j][lane] < low[1]
        {
            continue;
        }
        if found.is_some()
            || node.planes[0][i][lane] > low[0]
            || node.planes[1][i][lane] < high[0]
            || node.planes[0][j][lane] > low[1]
            || node.planes[1][j][lane] < high[1]
        {
            return None;
        }
        found = Some(id);
    }
    found
}

impl Accel {
    #[inline(always)]
    pub(in crate::trimesh) fn axial_entry(&self, axis: usize, x: (u16, u16), y: (u16, u16)) -> u32 {
        let root = (self.nodes.len() - 1) as u32;
        let Some(table) = &self.axial else {
            return root;
        };
        if usize::from(table.axis) != axis {
            return root;
        }
        let shift = usize::from(table.shift);
        let side = 1usize << (16 - shift);
        let tile_len = 1u16 << table.shift;
        let guard = table.guard;
        let interior = tile_len - 2 * guard;
        // Between grid planes first_ge may exceed last_le by one. Check both
        // endpoints, including plateaus on large translated meshes.
        let tile = |(a, b): (u16, u16)| {
            let idx = a >> shift;
            let start = idx << shift;
            let inside = |q: u16| q.wrapping_sub(start + guard) < interior;
            (inside(a) && inside(b)).then_some(usize::from(idx))
        };
        if let (Some(i), Some(j)) = (tile(x), tile(y)) {
            let entry = table.entries[i + side * j];
            if entry != EMPTY {
                return entry;
            }
        }
        root
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BackFaceMode, CookedMeshBlob, TriMesh3d};
    use alloc::sync::Arc;
    use baryx_foundation::{
        math::{DVec3, Transform3, Vec3},
        simd::SimdMode,
    };

    #[test]
    fn projected_columns_match_root_across_axes_seams_and_overhangs() {
        let mut seed = 0xa831u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(seed) / f64::from(u32::MAX)
        };
        for axis in 0..3 {
            let orient = |x, y, z| match axis {
                0 => Vec3::new(y, z, x),
                1 => Vec3::new(x, y, z),
                _ => Vec3::new(z, x, y),
            };
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            for layer in 0..=usize::from(axis == 2) {
                let n = if layer == 0 { 65 } else { 30 };
                let base = vertices.len() as u32;
                for z in 0..n {
                    for x in 0..n {
                        let jitter = if axis == 0 {
                            0.
                        } else {
                            0.18 * random() as f32
                        };
                        let u = x as f32 + jitter + layer as f32 * 17.;
                        let v = z as f32 - jitter + layer as f32 * 13.;
                        let y = if axis == 0 {
                            0.
                        } else {
                            u * 0.04 + v * 0.015 + layer as f32 * 1.5
                        };
                        vertices.push(orient(u, y, v));
                        if x + 1 < n && z + 1 < n {
                            let i = base + z * n + x;
                            indices.extend([[i, i + n, i + 1], [i + 1, i + n, i + n + 1]]);
                        }
                    }
                }
            }
            let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
            let mut root = CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
            assert_eq!(mesh.accel.axial, root.accel.axial);
            let table = mesh.accel.axial.as_ref().unwrap();
            assert_eq!(usize::from(table.axis), axis);
            assert!(table.entries.iter().any(|&i| i != EMPTY));
            Arc::get_mut(&mut root.accel).unwrap().axial = None;
            let bits = |(t, n, id, back): (f64, Vec3, u32, bool)| {
                (t.to_bits(), xyz(n).map(f32::to_bits), id, back)
            };
            for i in 0..1200 {
                let (x, z) = match i % 5 {
                    0 => ((i % 65) as f64, (i % 61) as f64),
                    1 => ((i % 64) as f64 + 0.5, (i % 63) as f64 + 0.5),
                    2 => ((i % 65) as f64 + 1e-9, random() * 64.),
                    _ => (random() * 66. - 1., random() * 66. - 1.),
                };
                let sign = if i % 2 == 0 { 1. } else { -1. };
                let dir = orient(0., sign, 0.);
                let start = if i % 13 == 0 {
                    0.
                } else {
                    -10. * f64::from(sign)
                };
                let o = match axis {
                    0 => DVec3::new(start, z, x),
                    1 => DVec3::new(x, start, z),
                    _ => DVec3::new(z, x, start),
                };
                let limit = if i % 13 == 0 {
                    0.
                } else if i % 7 == 0 {
                    9.
                } else {
                    20.
                };
                for bf in [
                    BackFaceMode::CollideWithBackFaces,
                    BackFaceMode::IgnoreBackFaces,
                ] {
                    let cast = |m: &TriMesh3d, mode| {
                        m.closest_ray_f64_with_mode(Transform3::IDENTITY, o, dir, limit, bf, mode)
                            .map(bits)
                    };
                    let expected = cast(&root, SimdMode::Scalar4);
                    for mode in [SimdMode::Scalar4, SimdMode::Auto] {
                        assert_eq!(cast(&mesh, mode), expected, "axis {axis} ray {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn large_terrain_uses_fine_table_reaches_leaves_and_matches_root() {
        check_terrain(225, 8);
    }

    #[test]
    fn middle_terrain_uses_128_squared_table_and_matches_root() {
        check_terrain(129, 9);
    }

    fn check_terrain(side: u32, shift: u8) {
        let mut vertices = Vec::with_capacity((side * side) as usize);
        let mut indices = Vec::with_capacity(((side - 1) * (side - 1) * 2) as usize);
        for z in 0..side {
            for x in 0..side {
                let y = ((x.wrapping_mul(17) ^ z.wrapping_mul(31)) & 7) as f32 * 0.125;
                vertices.push(Vec3::new(x as f32, y, z as f32));
                if x + 1 < side && z + 1 < side {
                    let i = z * side + x;
                    indices.extend([[i, i + side, i + 1], [i + 1, i + side, i + side + 1]]);
                }
            }
        }
        let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
        let table = mesh.accel.axial.as_ref().unwrap();
        assert_eq!(table.axis, 1);
        assert_eq!(table.shift, shift);
        if shift == 9 {
            assert!((8192..24576).contains(&mesh.accel.packets.len()));
            assert_eq!(table.entries.len(), 128 * 128);
        }
        let non_empty = table.entries.iter().filter(|&&e| e != EMPTY).count();
        let direct_leaves = table
            .entries
            .iter()
            .filter(|&&e| e != EMPTY && (e & LEAF) != 0)
            .count();
        assert!(
            non_empty * 100 / table.entries.len() >= 90,
            "expected >=90% non-empty tiles, got {non_empty}/{}",
            table.entries.len()
        );
        assert!(
            shift != 8 || direct_leaves > 0,
            "expected fine table to reach direct leaf packets, got 0/{}",
            table.entries.len()
        );
        let mut root = CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
        assert_eq!(mesh.accel.axial, root.accel.axial);
        Arc::get_mut(&mut root.accel).unwrap().axial = None;
        let bits = |(t, n, id, back): (f64, Vec3, u32, bool)| {
            (t.to_bits(), xyz(n).map(f32::to_bits), id, back)
        };
        let mut seed = 0x51a7_9b23u32;
        for i in 0..400 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = f64::from(seed) / f64::from(u32::MAX) * f64::from(side - 1);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let z = f64::from(seed) / f64::from(u32::MAX) * f64::from(side - 1);
            let o = DVec3::new(x, 12.0, z);
            let expected = root
                .closest_ray_f64_with_mode(
                    Transform3::IDENTITY,
                    o,
                    -Vec3::Y,
                    25.0,
                    BackFaceMode::CollideWithBackFaces,
                    SimdMode::Scalar4,
                )
                .map(bits);
            for mode in [SimdMode::Scalar4, SimdMode::Auto] {
                let got = mesh
                    .closest_ray_f64_with_mode(
                        Transform3::IDENTITY,
                        o,
                        -Vec3::Y,
                        25.0,
                        BackFaceMode::CollideWithBackFaces,
                        mode,
                    )
                    .map(bits);
                assert_eq!(got, expected, "large terrain ray {i}");
            }
        }
    }

    #[test]
    fn full_span_overlapping_flat_triangles_drop_low_utility_axial_table() {
        // Every triangle spans the full diagonal [0, span] x [0, span], so all root
        // children overlap across every projected XZ tile and non_empty == 0.
        let count = 4200u32;
        let span = 64.0f32;
        let mut vertices = Vec::with_capacity((count * 3) as usize);
        let mut indices = Vec::with_capacity(count as usize);
        for i in 0..count {
            let y = (i % 9) as f32 * 0.05;
            let mid = (i as f32 + 0.5) / count as f32 * span;
            let base = vertices.len() as u32;
            vertices.extend([
                Vec3::new(0.0, y, 0.0),
                Vec3::new(span, y, span),
                Vec3::new(mid, y, span - mid),
            ]);
            indices.push([base, base + 1, base + 2]);
        }
        let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
        assert!(mesh.accel.packets.len() >= 1024);
        assert!(
            mesh.accel.axial.is_none(),
            "fully overlapping flat triangles should drop low-utility axial table"
        );
        let reloaded = CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
        assert!(reloaded.accel.axial.is_none());
        let hit = mesh
            .closest_ray_f64_with_mode(
                Transform3::IDENTITY,
                DVec3::new(32.0, 5.0, 32.0),
                -Vec3::Y,
                10.0,
                BackFaceMode::CollideWithBackFaces,
                SimdMode::Auto,
            )
            .expect("must hit overlapping flat mesh");
        assert!(hit.0 > 4.0 && hit.0 < 5.5);
    }

    #[test]
    fn oblique_coarse_mip_pyramid_matches_root_bit_exact_across_diagonal_grazing_and_boundary_rays()
    {
        // Build a 129x129 terrain (32,768 triangles, 8,192+ packets) so `axial::Table`
        // builds a multi-level coarse mip pyramid, then stress-test thousands of diagonal,
        // shallow grazing, boundary-crossing, zero-axis, exact-origin, and non-exact-origin
        // rays against full root QBVH traversal (`axial = None`).
        let side = 129u32;
        let mut vertices = Vec::with_capacity((side * side) as usize);
        let mut indices = Vec::with_capacity(((side - 1) * (side - 1) * 2) as usize);
        for z in 0..side {
            for x in 0..side {
                let h = ((x.wrapping_mul(29) ^ z.wrapping_mul(43)) & 15) as f32 * 0.125;
                vertices.push(Vec3::new(x as f32 - 64.0, h, z as f32 - 64.0));
                if x + 1 < side && z + 1 < side {
                    let i = z * side + x;
                    indices.extend([[i, i + side, i + 1], [i + 1, i + side, i + side + 1]]);
                }
            }
        }
        let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
        let _table = mesh
            .accel
            .axial
            .as_ref()
            .expect("terrain builds axial table");

        let mut root = CookedMeshBlob::cook(&mesh).verify_and_load().unwrap();
        assert_eq!(mesh.accel.axial, root.accel.axial);
        Arc::get_mut(&mut root.accel).unwrap().axial = None;

        let bits = |(t, n, id, back): (f64, Vec3, u32, bool)| {
            (t.to_bits(), xyz(n).map(f32::to_bits), id, back)
        };
        let mut seed = 0x9e37_79b9_u32;
        let mut rand01 = || -> f64 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(seed) / f64::from(u32::MAX)
        };
        let mut hits = 0usize;

        for i in 0..3000 {
            let (ox, oy, oz, dx, dy, dz, limit) = match i % 6 {
                // Classic diagonal rays from above terrain (like 3D-RayMeshDiag-128k).
                0 => {
                    let x = rand01() * 140.0 - 70.0;
                    let z = rand01() * 140.0 - 70.0;
                    let dx = (rand01() - 0.5) * 1.4;
                    let dz = (rand01() - 0.5) * 1.4;
                    (x, 12.0 + rand01() * 10.0, z, dx, -1.0, dz, 80.0)
                }
                // Boundary-crossing rays aimed straight through power-of-2 cell seams (x=0, z=0, ±32).
                1 => {
                    let seam = [-32.0, 0.0, 32.0][i % 3];
                    let x = seam - 0.3 + rand01() * 0.6;
                    let z = rand01() * 120.0 - 60.0;
                    let dx = if i % 2 == 0 { 0.35 } else { -0.35 };
                    (x, 8.0, z, dx, -1.0, 0.15, 40.0)
                }
                // Shallow grazing diagonal rays skimming across terrain height band.
                2 => {
                    let x = rand01() * 128.0 - 64.0;
                    let z = rand01() * 128.0 - 64.0;
                    let y = rand01() * 2.5 - 0.2;
                    let dx = rand01() * 2.0 - 1.0;
                    let dy = (rand01() - 0.5) * 0.12;
                    let dz = rand01() * 2.0 - 1.0;
                    (x, y, z, dx, dy, dz, 35.0)
                }
                // 2D oblique rays with one zero direction component (parallel to X or Z).
                3 => {
                    let x = rand01() * 128.0 - 64.0;
                    let z = rand01() * 128.0 - 64.0;
                    if i % 2 == 0 {
                        (x, 6.0, z, 0.0, -0.8, 0.6, 40.0)
                    } else {
                        (x, 6.0, z, -0.6, -0.8, 0.0, 40.0)
                    }
                }
                // Non-exact f64 origin (cannot round cleanly to f32) + upward oblique rays.
                4 => {
                    let x = (rand01() * 120.0 - 60.0) + 1.0e-9;
                    let z = (rand01() * 120.0 - 60.0) - 1.0e-9;
                    (x, -5.0 + 1.0e-8, z, 0.4, 0.9, -0.3, 40.0)
                }
                // Misses & short-limit clipped rays.
                _ => {
                    let x = rand01() * 180.0 - 90.0;
                    let z = rand01() * 180.0 - 90.0;
                    let lim = if i % 12 == 5 { 0.5 } else { 25.0 };
                    (x, 10.0, z, 0.7, -0.5, -0.6, lim)
                }
            };
            let origin = DVec3::new(ox, oy, oz);
            let dir = Vec3::new(dx as f32, dy as f32, dz as f32);
            if dir == Vec3::ZERO {
                continue;
            }
            let bf = if i % 3 == 0 {
                BackFaceMode::IgnoreBackFaces
            } else {
                BackFaceMode::CollideWithBackFaces
            };
            let expected = root
                .closest_ray_f64_with_mode(
                    Transform3::IDENTITY,
                    origin,
                    dir,
                    limit,
                    bf,
                    SimdMode::Scalar4,
                )
                .map(bits);
            hits += usize::from(expected.is_some());
            for mode in [SimdMode::Scalar4, SimdMode::Auto] {
                let got = mesh
                    .closest_ray_f64_with_mode(Transform3::IDENTITY, origin, dir, limit, bf, mode)
                    .map(bits);
                assert_eq!(
                    got, expected,
                    "oblique ray {i} o={origin:?} d={dir:?} lim={limit}"
                );
            }
        }
        assert!(hits > 500, "expected abundant terrain hits, got {hits}");
    }
}
