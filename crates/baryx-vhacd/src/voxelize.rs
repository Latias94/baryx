use crate::{
    FillMode, PhysicsError, VhacdParams,
    input::{Mesh, compare},
};
use alloc::{vec, vec::Vec};
use baryx_foundation::math::{DVec3, abs_f64, max_f64, min_f64};

pub(crate) type Cell = [u8; 3];
fn index([x, y, z]: Cell, [_, ny, nz]: [u32; 3]) -> usize {
    ((x as u32 * ny + y as u32) * nz + z as u32) as usize
}
pub(crate) fn coords(i: usize, [_, ny, nz]: [u32; 3]) -> Cell {
    let i = i as u32;
    [(i / nz / ny) as u8, (i / nz % ny) as u8, (i % nz) as u8]
}

// Mark on enqueue so every cell enters the queue at most once. The initial
// queue contains either all exterior seeds or one unvisited component seed.
pub(crate) fn flood(grid: &mut [u8], dims: [u32; 3], queue: &mut Vec<Cell>, from: u8, to: u8) {
    let mut head = 0;
    while head < queue.len() {
        let p = queue[head];
        head += 1;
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
    }
}

// The three coordinate intervals bound the raster loop. Cache the other
// ten separating axes as slabs expanded by the support radius of a unit cube.
fn paint(grid: &mut [u8], dims: [u32; 3], [a, b, c]: [DVec3; 3]) {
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
    let range = |k: usize| {
        let [p, q, r] = [a, b, c].map(|v| v.to_array()[k]);
        let lo = (min_f64(p, min_f64(q, r)) - EPS) as u8;
        let hi = (max_f64(p, max_f64(q, r)) + EPS) as u8;
        lo..=hi.min(dims[k] as u8 - 1)
    };
    for x in range(0) {
        for y in range(1) {
            for z in range(2) {
                let cell = &mut grid[index([x, y, z], dims)];
                if *cell != 0 {
                    continue;
                }
                let center = DVec3::new(x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5);
                if slabs.iter().all(|&(n, lo, hi)| {
                    let d = n.dot(center);
                    lo <= d && d <= hi
                }) {
                    *cell = 1;
                }
            }
        }
    }
}

pub(crate) fn rasterize(mesh: &Mesh<'_>, params: &VhacdParams) -> Result<Vec<u8>, PhysicsError> {
    let dims = mesh.dims;
    let mut grid = vec![0; dims.iter().product::<u32>() as usize];
    for &ids in mesh.indices {
        let mut triangle = ids.map(|i| mesh.vertices[i as usize]);
        triangle.sort_unstable_by(compare);
        paint(
            &mut grid,
            dims,
            triangle.map(|p| (DVec3::from(p) - mesh.origin) / mesh.size),
        );
    }
    if !grid.contains(&1) {
        return Err(PhysicsError::DegenerateShape);
    }
    if params.fill_mode == FillMode::FloodFill {
        let mut queue = Vec::with_capacity(grid.len());
        for (i, cell) in grid.iter_mut().enumerate() {
            let p = coords(i, dims);
            if *cell == 0 && (0..3).any(|k| p[k] == 0 || p[k] as u32 + 1 == dims[k]) {
                *cell = 2;
                queue.push(p);
            }
        }
        flood(&mut grid, dims, &mut queue, 0, 2);
        for cell in &mut grid {
            *cell = u8::from(*cell != 2);
        }
    }
    Ok(grid)
}
