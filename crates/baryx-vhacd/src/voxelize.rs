use crate::{FillMode, PhysicsError, VhacdParams, input::Mesh};
use alloc::{vec, vec::Vec};
use baryx_foundation::math::{DVec3, abs_f64, clamp_f64, max_f64, min_f64};

pub(crate) type Cell = [u8; 3];

pub(crate) fn index([x, y, z]: Cell, [_, ny, nz]: [u32; 3]) -> usize {
    ((x as u32 * ny + y as u32) * nz + z as u32) as usize
}

pub(crate) fn coords(i: usize, [_, ny, nz]: [u32; 3]) -> Cell {
    let i = i as u32;
    [(i / nz / ny) as u8, (i / nz % ny) as u8, (i % nz) as u8]
}

// Mark on enqueue so every cell enters the queue at most once. Supports both
// 6-connectivity (solid interiors / flood exterior) and 26-connectivity (thin shells).
pub(crate) fn flood(
    grid: &mut [u8],
    dims: [u32; 3],
    queue: &mut Vec<Cell>,
    from: u8,
    to: u8,
    diagonal: bool,
) {
    let mut head = 0;
    while head < queue.len() {
        let p = queue[head];
        head += 1;
        if !diagonal {
            for axis in 0..3 {
                for delta in [-1, 1] {
                    let next = p[axis] as i32 + delta;
                    if !(0..dims[axis] as i32).contains(&next) {
                        continue;
                    }
                    let mut q = p;
                    q[axis] = next as u8;
                    let value = &mut grid[index(q, dims)];
                    if *value == from {
                        *value = to;
                        queue.push(q);
                    }
                }
            }
        } else {
            for dx in -1..=1 {
                let nx = p[0] as i32 + dx;
                if !(0..dims[0] as i32).contains(&nx) {
                    continue;
                }
                for dy in -1..=1 {
                    let ny = p[1] as i32 + dy;
                    if !(0..dims[1] as i32).contains(&ny) {
                        continue;
                    }
                    for dz in -1..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let nz = p[2] as i32 + dz;
                        if !(0..dims[2] as i32).contains(&nz) {
                            continue;
                        }
                        let q = [nx as u8, ny as u8, nz as u8];
                        let value = &mut grid[index(q, dims)];
                        if *value == from {
                            *value = to;
                            queue.push(q);
                        }
                    }
                }
            }
        }
    }
}

// The three coordinate intervals bound the raster loop. Cache the other
// ten separating axes as slabs expanded by the support radius of a unit cube.
fn paint(grid: &mut [u8], dims: [u32; 3], tri: [DVec3; 3], shift: u8) {
    visit_triangle_cells(dims, tri, shift, |idx| grid[idx] = 1);
}

fn visit_triangle_cells(
    dims: [u32; 3],
    [a, b, c]: [DVec3; 3],
    shift: u8,
    mut visit: impl FnMut(usize),
) {
    let shift_f = shift as f64;
    let [a, b, c] = [a, b, c].map(|v| v + DVec3::splat(shift_f));
    let edges = [b - a, c - b, a - c];
    let mut axes = [DVec3::ZERO; 10];
    axes[0] = edges[0].cross(c - a);
    for (i, e) in edges.into_iter().enumerate() {
        for (j, axis) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
            axes[1 + 3 * i + j] = e.cross(axis);
        }
    }
    // Round outward at exact grid contacts, including shared triangle edges.
    const EPS: f64 = 1.0e-10;
    let slabs = axes.map(|n| {
        let [p, q, r] = [a, b, c].map(|v| v.dot(n));
        let support = (0.5 + EPS) * (abs_f64(n.x) + abs_f64(n.y) + abs_f64(n.z));
        (
            n,
            min_f64(p, min_f64(q, r)) - support,
            max_f64(p, max_f64(q, r)) + support,
        )
    });
    let inner_lo = shift as i32;
    let range = |k: usize| {
        let inner_hi = dims[k] as i32 - 1 - shift as i32;
        let [p, q, r] = [a, b, c].map(|v| v.to_array()[k]);
        let lo = (min_f64(p, min_f64(q, r)) - EPS) as i32;
        let hi = (max_f64(p, max_f64(q, r)) + EPS) as i32;
        lo.clamp(inner_lo, inner_hi) as u8..=hi.clamp(inner_lo, inner_hi) as u8
    };
    for x in range(0) {
        for y in range(1) {
            for z in range(2) {
                let center = DVec3::new(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5);
                if slabs.iter().all(|&(n, lo, hi)| {
                    let d = n.dot(center);
                    lo <= d && d <= hi
                }) {
                    visit(index([x, y, z], dims));
                }
            }
        }
    }
}

fn compare_2d(a: [f64; 2], b: [f64; 2]) -> core::cmp::Ordering {
    a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1]))
}

// Simulation-of-Simplicity edge predicate for ray at (r + (eps, eps^2)).
// Canonical vertex ordering ensures shared edges between adjacent triangles
// evaluate identically and claim exactly one triangle without double counting.
fn sos_edge_positive(p: [f64; 2], q: [f64; 2], r: [f64; 2]) -> bool {
    let (a, b, flip) = if compare_2d(p, q).is_le() {
        (p, q, false)
    } else {
        (q, p, true)
    };
    let e0 = (b[0] - a[0]) * (r[1] - a[1]) - (b[1] - a[1]) * (r[0] - a[0]);
    let pos = if e0 != 0.0 {
        e0 > 0.0
    } else {
        let e1 = a[1] - b[1];
        if e1 != 0.0 {
            e1 > 0.0
        } else {
            b[0] - a[0] > 0.0
        }
    };
    if flip { !pos } else { pos }
}

// 3-axis odd-even raycast parity voting using watertight SoS 2D triangle tests
// and scanline prefix-XOR sweeps. Majority (>= 2 of 3 axes) classifies interior cells.
fn rasterize_raycast_parity(mesh: &Mesh, gaps: &mut Vec<usize>) -> Vec<u8> {
    let dims = mesh.dims;
    let total_cells = dims.iter().product::<u32>() as usize;
    let mut votes = vec![0u8; total_cells];
    let mut diff = vec![0u8; total_cells];

    for axis in 0..3 {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        let na = dims[axis] as usize;
        let nu = dims[u] as usize;
        let nv = dims[v] as usize;
        diff.fill(0);

        for tri in &mesh.local_tris {
            let g = tri.map(|p| mesh.to_grid(p).to_array());
            let p0 = [g[0][u], g[0][v]];
            let mut p1 = [g[1][u], g[1][v]];
            let mut p2 = [g[2][u], g[2][v]];
            let a0 = g[0][axis];
            let mut a1 = g[1][axis];
            let mut a2 = g[2][axis];

            let mut area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if area2 == 0.0 {
                continue;
            }
            if area2 < 0.0 {
                core::mem::swap(&mut p1, &mut p2);
                core::mem::swap(&mut a1, &mut a2);
                area2 = -area2;
            }
            let inv_area2 = 1.0 / area2;

            let min_u = min_f64(p0[0], min_f64(p1[0], p2[0]));
            let max_u = max_f64(p0[0], max_f64(p1[0], p2[0]));
            let min_v = min_f64(p0[1], min_f64(p1[1], p2[1]));
            let max_v = max_f64(p0[1], max_f64(p1[1], p2[1]));

            let iu_lo = (clamp_f64(min_u - 0.5, 0.0, nu as f64) as usize).min(nu);
            let iu_hi = ((clamp_f64(max_u + 0.5, 0.0, nu as f64) as usize) + 1).min(nu);
            let iv_lo = (clamp_f64(min_v - 0.5, 0.0, nv as f64) as usize).min(nv);
            let iv_hi = ((clamp_f64(max_v + 0.5, 0.0, nv as f64) as usize) + 1).min(nv);

            for iu in iu_lo..iu_hi {
                let ru = iu as f64 + 0.5;
                for iv in iv_lo..iv_hi {
                    let rv = iv as f64 + 0.5;
                    let r = [ru, rv];
                    if sos_edge_positive(p0, p1, r)
                        && sos_edge_positive(p1, p2, r)
                        && sos_edge_positive(p2, p0, r)
                    {
                        let w0 =
                            ((p1[0] - ru) * (p2[1] - rv) - (p1[1] - rv) * (p2[0] - ru)) * inv_area2;
                        let w1 =
                            ((p2[0] - ru) * (p0[1] - rv) - (p2[1] - rv) * (p0[0] - ru)) * inv_area2;
                        let w2 = 1.0 - w0 - w1;
                        let t_hit = w0 * a0 + w1 * a1 + w2 * a2;
                        let ia = if t_hit < 0.5 {
                            0
                        } else {
                            ((t_hit + 0.5) as usize).min(na)
                        };
                        if ia < na {
                            let mut cell = [0u8; 3];
                            cell[axis] = ia as u8;
                            cell[u] = iu as u8;
                            cell[v] = iv as u8;
                            diff[index(cell, dims)] ^= 1;
                        }
                    }
                }
            }
        }

        for iu in 0..nu {
            for iv in 0..nv {
                let mut parity = 0u8;
                let mut cell = [0u8; 3];
                cell[u] = iu as u8;
                cell[v] = iv as u8;
                for ia in 0..na {
                    cell[axis] = ia as u8;
                    let idx = index(cell, dims);
                    parity ^= diff[idx];
                    votes[idx] += parity;
                }
            }
        }
    }

    let mut grid: Vec<u8> = votes.iter().map(|&v| u8::from(v >= 2)).collect();
    // Parity samples cell centers. Always include intersected cells for sub-cell walls.
    for tri in &mesh.local_tris {
        paint(&mut grid, dims, tri.map(|p| mesh.to_grid(p)), 0);
    }
    // Keep sub-cell slots visible to split scoring. A surface cell whose
    // outside center lies between two inside centers can straddle both walls.
    // Connectivity and triangle ownership still use the entire painted grid.
    let strides = [(dims[1] * dims[2]) as usize, dims[2] as usize, 1];
    for (i, &filled) in grid.iter().enumerate() {
        if filled == 0 || votes[i] >= 2 {
            continue;
        }
        let c = coords(i, dims);
        if (0..3).any(|k| {
            c[k] > 0
                && u32::from(c[k]) + 1 < dims[k]
                && votes[i - strides[k]] >= 2
                && votes[i + strides[k]] >= 2
        }) {
            gaps.push(i);
        }
    }
    grid
}

pub(crate) fn rasterize(
    mesh: &Mesh,
    params: &VhacdParams,
) -> Result<(Vec<u8>, Vec<usize>), PhysicsError> {
    let mut gaps = Vec::new();
    let dims = mesh.dims;
    let grid = match params.fill_mode {
        FillMode::SurfaceOnly => {
            let mut grid = vec![0u8; dims.iter().product::<u32>() as usize];
            for tri in &mesh.local_tris {
                paint(&mut grid, dims, tri.map(|p| mesh.to_grid(p)), 0);
            }
            grid
        }
        FillMode::FloodFill => {
            // Pad by a 1-cell exterior sentinel ring (+2 per axis) so boundary-touching
            // concavities seed uniformly from every side before unpadding.
            let pad_dims = [dims[0] + 2, dims[1] + 2, dims[2] + 2];
            let mut pad = vec![0u8; pad_dims.iter().product::<u32>() as usize];
            for tri in &mesh.local_tris {
                paint(&mut pad, pad_dims, tri.map(|p| mesh.to_grid(p)), 1);
            }
            let mut queue = Vec::with_capacity(pad.len());
            pad[0] = 2;
            queue.push([0, 0, 0]);
            flood(&mut pad, pad_dims, &mut queue, 0, 2, false);
            let mut grid = vec![0u8; dims.iter().product::<u32>() as usize];
            for x in 0..dims[0] as u8 {
                for y in 0..dims[1] as u8 {
                    for z in 0..dims[2] as u8 {
                        let p = pad[index([x + 1, y + 1, z + 1], pad_dims)];
                        grid[index([x, y, z], dims)] = u8::from(p != 2);
                    }
                }
            }
            grid
        }
        FillMode::RaycastParity => rasterize_raycast_parity(mesh, &mut gaps),
    };
    if !grid.contains(&1) {
        return Err(PhysicsError::DegenerateShape);
    }
    Ok((grid, gaps))
}

/// Associates each valid mesh triangle with the connected island(s) it touches.
pub(crate) fn assign_triangles(
    mesh: &Mesh,
    cell_to_island: &[u32],
    island_count: usize,
) -> Vec<Vec<[DVec3; 3]>> {
    let mut out = vec![Vec::new(); island_count];
    if island_count == 1 {
        out[0] = mesh.local_tris.clone();
        return out;
    }
    // Reuse the full raster footprint. Vertex/centroid samples can miss islands,
    // while an unfiltered AABB includes unrelated cells beyond a diagonal edge.
    let mut last_seen = vec![usize::MAX; island_count];
    for (i, &tri) in mesh.local_tris.iter().enumerate() {
        visit_triangle_cells(mesh.dims, tri.map(|p| mesh.to_grid(p)), 0, |idx| {
            let id = cell_to_island[idx] as usize;
            if id < island_count && last_seen[id] != i {
                last_seen[id] = i;
                out[id].push(tri);
            }
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_foundation::math::DMat3;

    #[test]
    fn triangle_assignment_includes_interior_contacts_only_inside_the_triangle() {
        let tri = [DVec3::ZERO, DVec3::X * 8.0, DVec3::Y * 8.0];
        let mesh = Mesh {
            local_tris: vec![tri],
            frame_rot: DMat3::IDENTITY,
            scale: 8.0,
            anisotropic: false,
            origin: DVec3::ZERO,
            cell_size: DVec3::splat(1.0),
            dims: [8, 8, 1],
        };
        let mut labels = vec![u32::MAX; 64];
        labels[index([0, 0, 0], mesh.dims)] = 0;
        labels[index([1, 5, 0], mesh.dims)] = 1;
        labels[index([1, 4, 0], mesh.dims)] = 1;
        labels[index([7, 7, 0], mesh.dims)] = 2;
        let assigned = assign_triangles(&mesh, &labels, 3);
        assert_eq!(assigned, [vec![tri], vec![tri], vec![]]);
    }
}
