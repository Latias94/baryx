//! Exact grid predicates. Coordinates in 0..=128 keep determinants below
//! 6 * 128^3. Squared normal lengths and normalized distances use f64.
use crate::voxelize::Cell;
use alloc::{collections::BTreeMap, vec::Vec};

pub(crate) type Point = [i32; 3];
fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross([x, y, z]: Point, [u, v, w]: Point) -> Point {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}
fn dot(a: Point, b: Point) -> i32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm2([x, y, z]: Point) -> f64 {
    x as f64 * x as f64 + y as f64 * y as f64 + z as f64 * z as f64
}

// For each fixed (x,y), only the first and last occupied z can contribute
// extreme corners. Combine adjacent rows and drop collinear/interior points
// with a planar monotone chain before building the spatial envelope.
pub(crate) fn boundary(cells: &[Cell]) -> Vec<Point> {
    let mut points = Vec::new();
    let mut rows = [[129, -1]; 129];
    let mut layer = Vec::new();
    let mut chain = Vec::new();
    for slice in cells.chunk_by(|a, b| a[0] == b[0]) {
        rows.fill([129, -1]);
        let x = slice[0][0] as i32;
        for row in slice.chunk_by(|a, b| a[1] == b[1]) {
            let y = row[0][1] as usize;
            for r in &mut rows[y..=y + 1] {
                r[0] = r[0].min(row[0][2] as i32);
                r[1] = r[1].max(row[row.len() - 1][2] as i32 + 1);
            }
        }
        layer.clear();
        for (y, &[lo, hi]) in rows.iter().enumerate() {
            if lo <= hi {
                layer.extend([[x, y as i32, lo], [x, y as i32, hi]]);
            }
        }
        for _ in 0..2 {
            chain.clear();
            for &p in &layer {
                while chain.len() >= 2 {
                    let a = chain[chain.len() - 2];
                    let b = chain[chain.len() - 1];
                    if cross(sub(b, a), sub(p, a))[0] > 0 {
                        break;
                    }
                    chain.pop();
                }
                chain.push(p);
            }
            chain.pop();
            for &[x, y, z] in &chain {
                points.extend([[x, y, z], [x + 1, y, z]]);
            }
            layer.reverse();
        }
    }
    points
}

struct Face {
    triangle: [Point; 3],
    normal: Point,
    offset: i32,
    eye: Point,
    score: f64,
}
impl Face {
    fn new([a, b, c]: [Point; 3], points: &[Point]) -> Self {
        let normal = cross(sub(b, a), sub(c, a));
        let offset = dot(normal, a);
        let mut eye = a;
        let mut gap = 0;
        for &p in points {
            let d = dot(normal, p) - offset;
            if d > gap {
                gap = d;
                eye = p;
            }
        }
        // A surviving face keeps the same farthest point after an expansion.
        let score = if gap == 0 {
            0.0
        } else {
            gap as f64 * gap as f64 / norm2(normal)
        };
        Self {
            triangle: [a, b, c],
            normal,
            offset,
            eye,
            score,
        }
    }
}

pub(crate) struct Envelope {
    pub corners: Vec<Point>,
    pub volume: usize,
}

impl Envelope {
    pub fn build(mut points: Vec<Point>) -> Self {
        points.sort_unstable();
        points.dedup();
        let (corners, faces) = Self::expand(&points, points.len());
        let volume = digital_volume(&faces, &corners);
        Self { corners, volume }
    }

    pub fn into_corners(self, limit: usize) -> Vec<Point> {
        if self.corners.len() <= limit {
            self.corners
        } else {
            Self::expand(&self.corners, limit).0
        }
    }

    // Each nonempty set includes the corners of a full-dimensional cell.
    // Seed with a tetrahedron and add the farthest exterior point each time.
    // Stopping early implements the same deterministic thinning for output.
    fn expand(points: &[Point], limit: usize) -> (Vec<Point>, Vec<Face>) {
        let a = points[0];
        let farthest = |score: &dyn Fn(Point) -> f64| {
            points
                .iter()
                .copied()
                .max_by_key(|&p| score(p).to_bits())
                .unwrap_or(a)
        };
        let b = farthest(&|p| norm2(sub(p, a)));
        let c = farthest(&|p| norm2(cross(sub(b, a), sub(p, a))));
        let normal = cross(sub(b, a), sub(c, a));
        let d = farthest(&|p| dot(normal, sub(p, a)).abs() as f64);
        let mut faces = Vec::new();
        for [i, j, k, opposite] in [[a, b, c, d], [a, d, b, c], [a, c, d, b], [b, d, c, a]] {
            let mut tri = [i, j, k];
            if dot(cross(sub(j, i), sub(k, i)), sub(opposite, i)) > 0 {
                tri.swap(0, 1);
            }
            faces.push(Face::new(tri, points));
        }
        for _ in 4..limit {
            let Some(best) = faces.iter().max_by_key(|f| (f.score.to_bits(), f.eye)) else {
                break;
            };
            if best.score == 0.0 {
                break;
            }
            let eye = best.eye;
            let mut horizon = BTreeMap::new();
            faces.retain(|face| {
                if dot(face.normal, eye) <= face.offset {
                    return true;
                }
                let [a, b, c] = face.triangle;
                for (i, j) in [(a, b), (b, c), (c, a)] {
                    if horizon.remove(&(j, i)).is_none() {
                        horizon.insert((i, j), ());
                    }
                }
                false
            });
            for ((i, j), ()) in horizon {
                faces.push(Face::new([i, j, eye], points));
            }
        }
        let mut corners: Vec<_> = faces.iter().flat_map(|f| f.triangle).collect();
        corners.sort_unstable();
        corners.dedup();
        (corners, faces)
    }
}

// Erode the hull of unit cubes by the same cube to recover the convex hull
// of their centers. Count its lattice points by clipping each integer Z line
// to the supporting half-spaces. This avoids staircase error on convex input.
fn digital_volume(faces: &[Face], points: &[Point]) -> usize {
    let mut lo = [128; 3];
    let mut hi = [0; 3];
    for p in points {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let mut volume = 0;
    for x in lo[0]..hi[0] {
        'row: for y in lo[1]..hi[1] {
            let (mut first, mut last) = (lo[2], hi[2] - 1);
            for f in faces {
                let [u, v, w] = f.normal;
                let gap = f.offset - u * x - v * y - u.max(0) - v.max(0) - w.max(0);
                if w > 0 {
                    last = last.min(gap.div_euclid(w));
                } else if w < 0 {
                    first = first.max(gap.div_euclid(w));
                } else if gap < 0 {
                    continue 'row;
                }
                if first > last {
                    continue 'row;
                }
            }
            volume += (last - first + 1) as usize;
        }
    }
    volume
}
