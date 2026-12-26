use crate::{
    hull::{Envelope, boundary},
    voxelize::Cell,
};
use alloc::vec::Vec;
use baryx_foundation::math::DVec3;

pub(crate) struct Part {
    pub cells: Vec<Cell>,
    pub hull: Envelope,
    pub depth: u32,
    pub aabb: [[i32; 3]; 2],
    pub polys: Vec<Vec<DVec3>>,
    pub slabs: Vec<(DVec3, f64)>,
}

pub(crate) fn cells_aabb(cells: &[Cell]) -> [[i32; 3]; 2] {
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for &c in cells {
        for k in 0..3 {
            let v = c[k] as i32;
            lo[k] = lo[k].min(v);
            hi[k] = hi[k].max(v + 1);
        }
    }
    [lo, hi]
}

pub(crate) fn union_aabb(a: [[i32; 3]; 2], b: [[i32; 3]; 2]) -> [[i32; 3]; 2] {
    [
        [
            a[0][0].min(b[0][0]),
            a[0][1].min(b[0][1]),
            a[0][2].min(b[0][2]),
        ],
        [
            a[1][0].max(b[1][0]),
            a[1][1].max(b[1][1]),
            a[1][2].max(b[1][2]),
        ],
    ]
}

pub(crate) fn aabb_dist_sq(a: [[i32; 3]; 2], b: [[i32; 3]; 2]) -> i64 {
    let mut d2 = 0i64;
    for k in 0..3 {
        let gap = if a[1][k] < b[0][k] {
            (b[0][k] - a[1][k]) as i64
        } else if b[1][k] < a[0][k] {
            (a[0][k] - b[1][k]) as i64
        } else {
            0
        };
        d2 += gap * gap;
    }
    d2
}

impl Part {
    pub fn new(
        cells: Vec<Cell>,
        depth: u32,
        polys: Vec<Vec<DVec3>>,
        slabs: Vec<(DVec3, f64)>,
    ) -> Self {
        let aabb = cells_aabb(&cells);
        let hull = Envelope::build(boundary(&cells));
        Self {
            cells,
            hull,
            depth,
            aabb,
            polys,
            slabs,
        }
    }

    pub fn error(&self) -> usize {
        self.hull.volume.saturating_sub(self.cells.len())
    }

    pub fn outer_error(&self) -> usize {
        self.hull.outer_volume.saturating_sub(self.cells.len())
    }

    pub fn union(&self, other: &Self) -> Envelope {
        Envelope::build(
            self.hull
                .corners
                .iter()
                .chain(&other.hull.corners)
                .copied()
                .collect(),
        )
    }
}

pub(crate) fn total_volume(parts: &[Part]) -> usize {
    if let [part] = parts {
        return part.hull.volume;
    }
    if parts.is_empty() {
        return 0;
    }
    Envelope::build(
        parts
            .iter()
            .flat_map(|p| p.hull.corners.iter().copied())
            .collect(),
    )
    .volume
}

/// Exact Voronoi-region closest point on triangle `(a, b, c)` in `f64`
/// (Ericson, *Real-Time Collision Detection*).
pub(crate) fn closest_point_on_triangle(p: DVec3, [a, b, c]: [DVec3; 3]) -> DVec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}
