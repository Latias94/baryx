//! Projected entry points in the same integer domain as the decoded-slab
//! thresholds in the walker. No float-to-grid estimates enter the proof.
use super::{Accel, EMPTY, LEAF, Node, quantize_interval, xyz};
use alloc::{vec, vec::Vec};
use baryx_foundation::math::{DVec3, max_f64, min_f64, narrow_down_f32, narrow_up_f32};

/// Entry point(s) selected by the projected coarse mip pyramid for an oblique ray.
#[derive(Clone, Copy, Debug)]
pub(in crate::trimesh) enum ObliqueEntry {
    /// Single QBVH node (or leaf) covering the entire clipped ray footprint.
    Single(u32),
    /// Two adjacent mip cells split at one crossed power-of-2 boundary, ordered near -> far.
    /// `t_split_min` is a conservative lower bound on `t` when entering `far`:
    /// if `limit < t_split_min`, `far` can be skipped soundly.
    Split {
        near: u32,
        far: u32,
        t_split_min: f64,
    },
}

#[derive(Debug, PartialEq)]
pub(super) struct Table {
    axis: u8,
    shift: u8,
    guard: u16,
    entries: Vec<u32>,
    /// Up to 3 coarse mip levels (`64² + 32² + 16²` = 21 KiB max), ordered finest to coarsest.
    /// Each cell covers its full closed quantized square without guard seams.
    mips: Vec<u32>,
    mip_count: u8,
    mip_shifts: [u8; 3],
    mip_offsets: [u32; 3],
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
        // Coarse mip pyramid: `shift+2` up to `12` (`64² + 32² + 16²` = 5,376 entries = 21 KiB max).
        let mut mip_shifts = [0u8; 3];
        let mut mip_offsets = [0u32; 3];
        let mut mip_count = 0usize;
        let mut total_mips = 0usize;
        let mut s_mip = shift + 2;
        while s_mip <= 12 && mip_count < 3 {
            mip_shifts[mip_count] = s_mip;
            mip_offsets[mip_count] = total_mips as u32;
            let mip_side = 1usize << (16 - usize::from(s_mip));
            total_mips += mip_side * mip_side;
            mip_count += 1;
            s_mip += 1;
        }
        let mut mips = vec![EMPTY; total_mips];
        // Build top-down from coarsest to finest: every child cell is a subset of its
        // parent cell, so `unique_child` can resume directly from the parent's entry.
        for lvl in (0..mip_count).rev() {
            let s = usize::from(mip_shifts[lvl]);
            let mip_side = 1usize << (16 - s);
            let cell_span = (1u16 << s) - 1;
            let off = mip_offsets[lvl] as usize;
            let has_parent = lvl + 1 < mip_count;
            let parent_side = if has_parent {
                1usize << (16 - usize::from(mip_shifts[lvl + 1]))
            } else {
                0
            };
            let parent_off = if has_parent {
                mip_offsets[lvl + 1] as usize
            } else {
                0
            };
            for cy in 0..mip_side {
                let y0 = (cy << s) as u16;
                let y1 = y0 + cell_span;
                for cx in 0..mip_side {
                    let x0 = (cx << s) as u16;
                    let x1 = x0 + cell_span;
                    let seed = if has_parent {
                        mips[parent_off + (cx >> 1) + parent_side * (cy >> 1)]
                    } else {
                        EMPTY
                    };
                    mips[off + cx + mip_side * cy] =
                        descend_unique(tree, root, axis, seed, [x0, y0], [x1, y1]);
                }
            }
        }

        let shift_usize = usize::from(shift);
        let side = 1usize << (16 - shift_usize);
        let tile_len = 1u16 << shift;
        let width = tile_len - 1 - 2 * guard;
        let mut entries = Vec::new();
        entries.try_reserve_exact(side * side).ok()?;
        let fine_parent_side = 1usize << (16 - usize::from(mip_shifts[0]));
        let fine_parent_off = mip_offsets[0] as usize;
        let mut non_empty = 0usize;
        for tile in 0..side * side {
            let tx = tile % side;
            let ty = tile / side;
            let x = ((tx << shift_usize) as u16) + guard;
            let y = ((ty << shift_usize) as u16) + guard;
            let seed = mips[fine_parent_off + (tx >> 2) + fine_parent_side * (ty >> 2)];
            let entry = descend_unique(tree, root, axis, seed, [x, y], [x + width, y + width]);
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
            mips,
            mip_count: mip_count as u8,
            mip_shifts,
            mip_offsets,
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

    /// Clips `[0.0, limit]` conservatively against `self.bounds` in `f64`, returning `None`
    /// when the ray segment misses the root AABB.
    #[inline(always)]
    pub(in crate::trimesh) fn clip_root_ray(
        &self,
        origin: DVec3,
        dir: DVec3,
        limit: f64,
    ) -> Option<(f64, f64)> {
        let o = [origin.x, origin.y, origin.z];
        let d = [dir.x, dir.y, dir.z];
        let b_lo = xyz(self.bounds.min);
        let b_hi = xyz(self.bounds.max);
        let mut t_enter = 0.0_f64;
        let mut t_exit = limit;
        for k in 0..3 {
            let lo = f64::from(b_lo[k]);
            let hi = f64::from(b_hi[k]);
            let pad_k = 32.0 * f64::EPSILON * (1.0 + o[k].abs() + max_f64(lo.abs(), hi.abs()));
            let lo_p = lo - pad_k;
            let hi_p = hi + pad_k;
            if d[k] == 0.0 {
                if o[k] < lo_p || o[k] > hi_p {
                    return None;
                }
            } else {
                let t0 = (lo_p - o[k]) / d[k];
                let t1 = (hi_p - o[k]) / d[k];
                t_enter = max_f64(t_enter, min_f64(t0, t1).next_down().next_down());
                t_exit = min_f64(t_exit, max_f64(t0, t1).next_up().next_up());
                if t_enter > t_exit {
                    return None;
                }
            }
        }
        Some((t_enter, t_exit))
    }

    /// Selects the deepest containing mip entry (or a single near/far boundary split)
    /// for an oblique ray clipped to `[t_enter, t_exit]`. Returns `None` iff the clipped
    /// transverse footprint lies completely outside the mesh's quantized bounds.
    #[inline(always)]
    pub(in crate::trimesh) fn oblique_entry(
        &self,
        origin: DVec3,
        dir: DVec3,
        t_enter: f64,
        t_exit: f64,
        base: [f32; 3],
        step: [f32; 3],
    ) -> Option<ObliqueEntry> {
        let root = (self.nodes.len() - 1) as u32;
        let Some(table) = &self.axial else {
            return Some(ObliqueEntry::Single(root));
        };
        let t_axis = usize::from(table.axis);
        let ti = (t_axis + 1) % 3;
        let tj = (t_axis + 2) % 3;
        let o = [origin.x, origin.y, origin.z];
        let d = [dir.x, dir.y, dir.z];

        let quant_span = |a: usize| -> Option<(u16, u16)> {
            let p0 = o[a] + d[a] * t_enter;
            let p1 = o[a] + d[a] * t_exit;
            let span_est = f64::from(step[a]) * 65536.0;
            let slack = 64.0
                * f64::EPSILON
                * (1.0 + o[a].abs() + (d[a] * t_enter).abs() + (d[a] * t_exit).abs() + span_est);
            let lo = narrow_down_f32(min_f64(p0, p1) - slack);
            let hi = narrow_up_f32(max_f64(p0, p1) + slack);
            quantize_interval(base[a], step[a], self.inverse[a], lo, hi)
        };
        let (qi_lo, qi_hi) = quant_span(ti)?;
        let (qj_lo, qj_hi) = quant_span(tj)?;
        let min_i = qi_lo.min(qi_hi);
        let max_i = qi_lo.max(qi_hi);
        let min_j = qj_lo.min(qj_hi);
        let max_j = qj_lo.max(qj_hi);

        // 1. Try fine guarded tile first for steep nearly-axial rays with tiny footprint.
        let fine_shift = usize::from(table.shift);
        let fi0 = min_i >> fine_shift;
        let fi1 = max_i >> fine_shift;
        let fj0 = min_j >> fine_shift;
        let fj1 = max_j >> fine_shift;
        if fi0 == fi1 && fj0 == fj1 {
            let tile_len = 1u16 << table.shift;
            let guard = table.guard;
            let interior = tile_len - 2 * guard;
            let start_i = fi0 << fine_shift;
            let start_j = fj0 << fine_shift;
            let inside = |q: u16, start: u16| q.wrapping_sub(start + guard) < interior;
            if inside(min_i, start_i)
                && inside(max_i, start_i)
                && inside(min_j, start_j)
                && inside(max_j, start_j)
            {
                let fine_side = 1usize << (16 - fine_shift);
                let entry = table.entries[usize::from(fi0) + fine_side * usize::from(fj0)];
                if entry != EMPTY {
                    return Some(ObliqueEntry::Single(entry));
                }
            }
        }

        // 2. Walk coarse mip pyramid (finest -> coarsest: 64², 32², 16²), allowing either
        // a single containing cell or a single crossed power-of-2 boundary split near -> far.
        let split_entry = |axis_idx: usize, e0: u32, e1: u32, split_q: u16| -> ObliqueEntry {
            if e0 == e1 {
                return ObliqueEntry::Single(e0);
            }
            let da = d[axis_idx];
            if da == 0.0 {
                return ObliqueEntry::Split {
                    near: e0,
                    far: e1,
                    t_split_min: f64::NEG_INFINITY,
                };
            }
            let (near, far, bound_q) = if da > 0.0 {
                (e0, e1, split_q)
            } else {
                (e1, e0, split_q - 1)
            };
            let bound_x = f64::from(base[axis_idx] + step[axis_idx] * f32::from(bound_q));
            let t_raw = (bound_x - o[axis_idx]) / da;
            let t_slack =
                64.0 * f64::EPSILON * (1.0 + o[axis_idx].abs() + bound_x.abs()) / da.abs();
            ObliqueEntry::Split {
                near,
                far,
                t_split_min: (t_raw - t_slack).next_down(),
            }
        };

        for lvl in 0..usize::from(table.mip_count) {
            let s = usize::from(table.mip_shifts[lvl]);
            let side = 1usize << (16 - s);
            let off = table.mip_offsets[lvl] as usize;
            let ci0 = usize::from(min_i >> s);
            let ci1 = usize::from(max_i >> s);
            let cj0 = usize::from(min_j >> s);
            let cj1 = usize::from(max_j >> s);
            let span_cells = (ci1 - ci0) + (cj1 - cj0);
            if span_cells == 0 {
                let entry = table.mips[off + ci0 + side * cj0];
                return Some(ObliqueEntry::Single(if entry != EMPTY {
                    entry
                } else {
                    root
                }));
            }
            if span_cells == 1 {
                if ci1 == ci0 + 1 {
                    let e0 = table.mips[off + ci0 + side * cj0];
                    let e1 = table.mips[off + ci1 + side * cj0];
                    if e0 != EMPTY && e1 != EMPTY {
                        return Some(split_entry(ti, e0, e1, (ci1 << s) as u16));
                    }
                } else {
                    let e0 = table.mips[off + ci0 + side * cj0];
                    let e1 = table.mips[off + ci0 + side * cj1];
                    if e0 != EMPTY && e1 != EMPTY {
                        return Some(split_entry(tj, e0, e1, (cj1 << s) as u16));
                    }
                }
            }
        }
        Some(ObliqueEntry::Single(root))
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
        let table = mesh
            .accel
            .axial
            .as_ref()
            .expect("terrain builds axial table");
        assert!(table.mip_count >= 2);
        assert!(table.mips.len() * size_of::<u32>() <= 22 * 1024);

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
        let mut single_jumps = 0usize;
        let mut split_jumps = 0usize;
        let mut hits = 0usize;
        let root_id = (mesh.accel.nodes.len() - 1) as u32;
        let (base, step) = mesh.accel.fast_quant_params().unwrap();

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
            let dir_64 = crate::precision::wide(dir);
            if let Some((t_enter, t_exit)) = mesh.accel.clip_root_ray(origin, dir_64, limit)
                && let Some(entry) = mesh
                    .accel
                    .oblique_entry(origin, dir_64, t_enter, t_exit, base, step)
            {
                match entry {
                    ObliqueEntry::Single(id) if id != root_id => single_jumps += 1,
                    ObliqueEntry::Split { .. } => split_jumps += 1,
                    _ => {}
                }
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
        assert!(
            single_jumps > 500 && split_jumps > 100,
            "expected coarse mip single ({single_jumps}) and split ({split_jumps}) jumps"
        );
    }
}
