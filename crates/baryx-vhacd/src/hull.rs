//! Exact integer grid predicates for concavity scoring, plus deterministic `f64`
//! conservative outer hull simplification enforcing vertex and `FastSimdSat` budgets.
use crate::{pca, voxelize::Cell};
use alloc::{collections::BTreeMap, vec, vec::Vec};
use baryx_foundation::{
    error::PhysicsError,
    math::{DMat3, DVec3, Vec3, abs_f32, abs_f64, flush_subnormal_f32, max_f64, min_f64},
};
use baryx_geom3d::{
    ConvexHull3d, HullDispatchTier, MAX_FAST_HULL_EDGES, MAX_FAST_HULL_FACES,
    MAX_FAST_HULL_VERTICES,
};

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
    pub outer_volume: usize,
}

impl Envelope {
    pub fn build(mut points: Vec<Point>) -> Self {
        points.sort_unstable();
        points.dedup();
        let (corners, faces) = Self::expand(&points, points.len());
        let volume = digital_volume(&faces, &corners);
        let outer_volume = polyhedron_volume(&faces, &corners);
        Self {
            corners,
            volume,
            outer_volume,
        }
    }

    // Each nonempty set includes the corners of a full-dimensional cell.
    // Seed with a tetrahedron and add the farthest exterior point each time.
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

fn polyhedron_volume(faces: &[Face], corners: &[Point]) -> usize {
    let Some(&origin) = corners.first() else {
        return 0;
    };
    let mut vol6 = 0i64;
    for f in faces {
        let a = sub(f.triangle[0], origin).map(i64::from);
        let b = sub(f.triangle[1], origin).map(i64::from);
        let c = sub(f.triangle[2], origin).map(i64::from);
        let bc = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        vol6 += a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
    }
    ((vol6.unsigned_abs() + 3) / 6) as usize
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
    let mut z_first = lo[2];
    let mut z_last = hi[2] - 1;
    let mut vertical: Vec<[i32; 3]> = Vec::new(); // [u, v, eroded] for w == 0
    let mut slanted: Vec<[i32; 4]> = Vec::new(); // [u, v, w, eroded] for w != 0 && (u != 0 || v != 0)

    for f in faces {
        let [u, v, w] = f.normal;
        let eroded = f.offset - u.max(0) - v.max(0) - w.max(0);
        if w == 0 {
            let entry = [u, v, eroded];
            if !vertical.contains(&entry) {
                vertical.push(entry);
            }
        } else if u == 0 && v == 0 {
            if w > 0 {
                z_last = z_last.min(eroded.div_euclid(w));
            } else {
                z_first = z_first.max(eroded.div_euclid(w));
            }
        } else {
            let entry = [u, v, w, eroded];
            if !slanted.contains(&entry) {
                slanted.push(entry);
            }
        }
    }
    if z_first > z_last {
        return 0;
    }

    let mut volume = 0;
    'slice: for x in lo[0]..hi[0] {
        let mut y_first = lo[1];
        let mut y_last = hi[1] - 1;
        for &[u, v, eroded] in &vertical {
            let rhs = eroded - u * x;
            if v > 0 {
                y_last = y_last.min(rhs.div_euclid(v));
            } else if v < 0 {
                y_first = y_first.max(rhs.div_euclid(v));
            } else if rhs < 0 {
                continue 'slice;
            }
            if y_first > y_last {
                continue 'slice;
            }
        }
        if slanted.is_empty() {
            volume += (y_last - y_first + 1) as usize * (z_last - z_first + 1) as usize;
            continue;
        }
        'row: for y in y_first..=y_last {
            let (mut first, mut last) = (z_first, z_last);
            for &[u, v, w, eroded] in &slanted {
                let gap = eroded - u * x - v * y;
                if w > 0 {
                    last = last.min(gap.div_euclid(w));
                } else {
                    first = first.max(gap.div_euclid(w));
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

// --- Conservative Outer Hull Simplification (V1) ---

/// Exact translated `f64` volume of a cooked `ConvexHull3d`.
pub(crate) fn hull_volume(hull: &ConvexHull3d) -> f64 {
    let origin = DVec3::from(hull.vertices()[0]);
    let mut sum = 0.0;
    for face in hull.faces() {
        let mut edge = face.first_edge;
        let mut next = || {
            let e = hull.half_edges()[edge as usize];
            edge = e.next;
            DVec3::from(hull.vertices()[e.origin as usize]) - origin
        };
        let a = next();
        let mut b = next();
        for _ in 2..face.edge_count {
            let c = next();
            sum += a.dot(b.cross(c));
            b = c;
        }
    }
    sum / 6.0
}

pub(crate) fn compare_dvec3(a: &DVec3, b: &DVec3) -> core::cmp::Ordering {
    a.x.total_cmp(&b.x)
        .then(a.y.total_cmp(&b.y))
        .then(a.z.total_cmp(&b.z))
}

fn dvec3_to_vec3(p: DVec3) -> Vec3 {
    p.sub_to_f32(DVec3::ZERO).flush_subnormal()
}

fn meets_limits(hull: &ConvexHull3d, max_vertices: usize, enforce_fast_sat: bool) -> bool {
    hull.vertices().len() <= max_vertices
        && (!enforce_fast_sat || hull.tier() == HullDispatchTier::FastSimdSat)
}

fn contains_all(hull: &ConvexHull3d, points: &[Vec3], tol: f32) -> bool {
    for &p in points {
        for plane in hull.planes() {
            if plane.separation(p) > tol {
                return false;
            }
        }
    }
    true
}

fn points_scale(points: &[DVec3]) -> f64 {
    let mut lo = DVec3::splat(f64::MAX);
    let mut hi = DVec3::splat(f64::MIN);
    for &p in points {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let span = hi - lo;
    max_f64(1.0e-15, max_f64(span.x, max_f64(span.y, span.z)))
}

#[derive(Clone)]
struct Polyhedron {
    verts: Vec<DVec3>,
    faces: Vec<Vec<usize>>,
}

impl Polyhedron {
    fn edge_count(&self) -> usize {
        self.faces.iter().map(Vec::len).sum::<usize>() / 2
    }

    fn from_obb(points: &[DVec3], axes: [DVec3; 3], pad: f64) -> Option<Self> {
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for &p in points {
            for k in 0..3 {
                let d = axes[k].dot(p);
                lo[k] = min_f64(lo[k], d);
                hi[k] = max_f64(hi[k], d);
            }
        }
        for k in 0..3 {
            lo[k] -= pad;
            hi[k] += pad;
            if hi[k] <= lo[k] {
                return None;
            }
        }
        let mut verts = Vec::with_capacity(8);
        for i in 0..8 {
            let x = if i & 1 == 0 { lo[0] } else { hi[0] };
            let y = if i & 2 == 0 { lo[1] } else { hi[1] };
            let z = if i & 4 == 0 { lo[2] } else { hi[2] };
            verts.push(axes[0] * x + axes[1] * y + axes[2] * z);
        }
        // Outward CCW face loops matching right-handed (axes[0], axes[1], axes[2]).
        let faces = vec![
            vec![0, 4, 6, 2],
            vec![1, 3, 7, 5],
            vec![0, 1, 5, 4],
            vec![2, 6, 7, 3],
            vec![0, 2, 3, 1],
            vec![4, 5, 7, 6],
        ];
        Some(Self { verts, faces })
    }

    fn from_outer_tetrahedron(points: &[DVec3], pad: f64) -> Option<Self> {
        let [a, b, c, d] = farthest_simplex(points)?;
        let mut normals = [DVec3::ZERO; 4];
        for (idx, [i, j, k, opp]) in [[a, b, c, d], [a, d, b, c], [a, c, d, b], [b, d, c, a]]
            .into_iter()
            .enumerate()
        {
            let mut n = (j - i).cross(k - i).normalize_or_zero();
            if n.length_squared() == 0.0 {
                return None;
            }
            if n.dot(opp - i) > 0.0 {
                n = -n;
            }
            normals[idx] = n;
        }
        let offsets = normals.map(|n| {
            let mut mx = f64::NEG_INFINITY;
            for &p in points {
                mx = max_f64(mx, n.dot(p));
            }
            mx + pad
        });
        let triples = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)];
        let mut verts = Vec::with_capacity(4);
        for (p, q, r) in triples {
            let m = DMat3::from_cols(normals[p], normals[q], normals[r]).transpose();
            let inv = m.inverse_or_zero();
            if inv == DMat3::ZERO {
                return None;
            }
            verts.push(inv * DVec3::new(offsets[p], offsets[q], offsets[r]));
        }
        let mut faces = Vec::with_capacity(4);
        for (face_idx, (u, v, w)) in [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]
            .into_iter()
            .enumerate()
        {
            let mut tri = vec![u, v, w];
            let face_n = (verts[v] - verts[u]).cross(verts[w] - verts[u]);
            if face_n.dot(normals[face_idx]) < 0.0 {
                tri.swap(1, 2);
            }
            faces.push(tri);
        }
        Some(Self { verts, faces })
    }
}

fn clip_polyhedron(
    poly: &Polyhedron,
    normal: DVec3,
    offset: f64,
    scale: f64,
) -> Option<Polyhedron> {
    let eps = 1.0e-9 * scale;
    let dists: Vec<f64> = poly.verts.iter().map(|&v| normal.dot(v) - offset).collect();
    let any_out = dists.iter().any(|&d| d > eps);
    let any_in = dists.iter().any(|&d| d < -eps);
    if !any_out || !any_in {
        return None;
    }

    let mut new_verts = poly.verts.clone();
    let mut edge_cuts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut new_faces: Vec<Vec<usize>> = Vec::with_capacity(poly.faces.len() + 1);

    for face in &poly.faces {
        let mut clipped = Vec::with_capacity(face.len() + 1);
        let m = face.len();
        let mut has_strict_in = false;
        for idx in 0..m {
            let u = face[idx];
            let v = face[(idx + 1) % m];
            let du = dists[u];
            let dv = dists[v];
            let u_in = du <= eps;
            let v_in = dv <= eps;
            if du < -eps {
                has_strict_in = true;
            }
            if u_in {
                if clipped.last() != Some(&u) {
                    clipped.push(u);
                }
                if !v_in {
                    let key = if u < v { (u, v) } else { (v, u) };
                    let w = *edge_cuts.entry(key).or_insert_with(|| {
                        let t = du / (du - dv);
                        let p = poly.verts[u] + (poly.verts[v] - poly.verts[u]) * t;
                        let id = new_verts.len();
                        new_verts.push(p);
                        id
                    });
                    if clipped.last() != Some(&w) {
                        clipped.push(w);
                    }
                }
            } else if v_in {
                let key = if u < v { (u, v) } else { (v, u) };
                let w = *edge_cuts.entry(key).or_insert_with(|| {
                    let t = du / (du - dv);
                    let p = poly.verts[u] + (poly.verts[v] - poly.verts[u]) * t;
                    let id = new_verts.len();
                    new_verts.push(p);
                    id
                });
                if clipped.last() != Some(&w) {
                    clipped.push(w);
                }
            }
        }
        if clipped.len() >= 2 && clipped[0] == clipped[clipped.len() - 1] {
            clipped.pop();
        }
        if clipped.len() >= 3 && has_strict_in {
            new_faces.push(clipped);
        }
    }

    // Reconstruct the single CCW cap polygon from unmatched directed half-edges.
    let mut directed: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for face in &new_faces {
        let m = face.len();
        for idx in 0..m {
            let a = face[idx];
            let b = face[(idx + 1) % m];
            *directed.entry((a, b)).or_insert(0) += 1;
        }
    }
    let mut cap_next: BTreeMap<usize, usize> = BTreeMap::new();
    for (&(a, b), &count) in &directed {
        if count != 1 {
            return None;
        }
        if !directed.contains_key(&(b, a)) && cap_next.insert(b, a).is_some() {
            return None;
        }
    }
    if cap_next.len() < 3 {
        return None;
    }
    let start = *cap_next.keys().next()?;
    let mut cap = Vec::with_capacity(cap_next.len());
    let mut cur = start;
    while let Some(next) = cap_next.remove(&cur) {
        cap.push(cur);
        cur = next;
    }
    if !cap_next.is_empty() || cur != start || cap.len() < 3 {
        return None;
    }
    new_faces.push(cap);

    // Compact used vertices and verify manifold Euler invariant V - E + F == 2.
    let mut remap = vec![usize::MAX; new_verts.len()];
    let mut compact_verts = Vec::new();
    for face in &mut new_faces {
        for vid in face.iter_mut() {
            if remap[*vid] == usize::MAX {
                remap[*vid] = compact_verts.len();
                compact_verts.push(new_verts[*vid]);
            }
            *vid = remap[*vid];
        }
    }
    let v_cnt = compact_verts.len();
    let f_cnt = new_faces.len();
    let dir_edges: usize = new_faces.iter().map(Vec::len).sum();
    if !dir_edges.is_multiple_of(2) || v_cnt + f_cnt != dir_edges / 2 + 2 {
        return None;
    }
    // Reject grazing clips creating collapsed edges that break f32 hull assembly.
    let min_edge_sq = (1.0e-5 * scale) * (1.0e-5 * scale);
    for face in &new_faces {
        let m = face.len();
        for idx in 0..m {
            let a = compact_verts[face[idx]];
            let b = compact_verts[face[(idx + 1) % m]];
            if (b - a).length_squared() < min_edge_sq {
                return None;
            }
        }
    }
    Some(Polyhedron {
        verts: compact_verts,
        faces: new_faces,
    })
}

fn farthest_simplex(points: &[DVec3]) -> Option<[DVec3; 4]> {
    if points.len() < 4 {
        return None;
    }
    let a = points[0];
    let b = *points
        .iter()
        .max_by_key(|&&p| (p - a).length_squared().to_bits())?;
    let ab = b - a;
    if ab.length_squared() <= 0.0 {
        return None;
    }
    let c = *points
        .iter()
        .max_by_key(|&&p| ab.cross(p - a).length_squared().to_bits())?;
    let n = ab.cross(c - a);
    if n.length_squared() <= 0.0 {
        return None;
    }
    let d = *points
        .iter()
        .max_by_key(|&&p| abs_f64(n.dot(p - a)).to_bits())?;
    if abs_f64(n.dot(d - a)) <= 0.0 {
        return None;
    }
    Some([a, b, c, d])
}

struct F64Face {
    tri: [usize; 3],
    normal: DVec3,
    offset: f64,
    eye: usize,
    score: f64,
}

impl F64Face {
    fn new([i, j, k]: [usize; 3], points: &[DVec3]) -> Option<Self> {
        let normal = (points[j] - points[i])
            .cross(points[k] - points[i])
            .normalize_or_zero();
        if normal.length_squared() == 0.0 {
            return None;
        }
        let offset = normal.dot(points[i]);
        let mut eye = i;
        let mut gap = 0.0;
        for (idx, &p) in points.iter().enumerate() {
            let d = normal.dot(p) - offset;
            if d > gap {
                gap = d;
                eye = idx;
            }
        }
        Some(Self {
            tri: [i, j, k],
            normal,
            offset,
            eye,
            score: gap,
        })
    }
}

// Deterministic farthest-vertex Quickhull subset in f64 (used as seed for conservative push).
fn select_farthest_vertices(points: &[DVec3], limit: usize, eps: f64) -> Option<Vec<DVec3>> {
    if points.len() < 4 || limit < 4 {
        return None;
    }
    let a = 0usize;
    let b =
        (0..points.len()).max_by_key(|&i| (points[i] - points[a]).length_squared().to_bits())?;
    let ab = points[b] - points[a];
    let c = (0..points.len())
        .max_by_key(|&i| ab.cross(points[i] - points[a]).length_squared().to_bits())?;
    let n = ab.cross(points[c] - points[a]);
    let d = (0..points.len()).max_by_key(|&i| abs_f64(n.dot(points[i] - points[a])).to_bits())?;

    let mut faces = Vec::new();
    for [i, j, k, opp] in [[a, b, c, d], [a, d, b, c], [a, c, d, b], [b, d, c, a]] {
        let mut tri = [i, j, k];
        if (points[j] - points[i])
            .cross(points[k] - points[i])
            .dot(points[opp] - points[i])
            > 0.0
        {
            tri.swap(0, 1);
        }
        faces.push(F64Face::new(tri, points)?);
    }

    let mut used = vec![false; points.len()];
    for i in [a, b, c, d] {
        used[i] = true;
    }

    for _ in 4..limit {
        let Some(best) = faces
            .iter()
            .filter(|f| f.score > eps && !used[f.eye])
            .max_by_key(|f| (f.score.to_bits(), f.eye))
        else {
            break;
        };
        let eye = best.eye;
        used[eye] = true;
        let visible = |face: &F64Face| face.normal.dot(points[eye]) - face.offset > eps;
        let mut horizon = BTreeMap::new();
        for face in faces.iter().filter(|f| visible(f)) {
            let [i, j, k] = face.tri;
            for (u, v) in [(i, j), (j, k), (k, i)] {
                if horizon.remove(&(v, u)).is_none() {
                    horizon.insert((u, v), ());
                }
            }
        }
        // Commit only after the entire horizon can be capped without a flat face.
        if horizon.len() < 3 {
            continue;
        }
        let Some(cap) = horizon
            .into_keys()
            .map(|(u, v)| F64Face::new([u, v, eye], points))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        faces.retain(|face| !visible(face));
        faces.extend(cap);
    }

    let mut ids: Vec<usize> = faces.iter().flat_map(|f| f.tri).collect();
    ids.sort_unstable();
    ids.dedup();
    Some(ids.into_iter().map(|i| points[i]).collect())
}

fn candidate_planes(
    full_hull: Option<&ConvexHull3d>,
    extreme_pts: &[DVec3],
    pad: f64,
) -> Vec<(DVec3, f64)> {
    let mut normals = Vec::new();
    if let Some(hull) = full_hull {
        let verts = hull.vertices();
        for face in hull.faces() {
            let mut edge = face.first_edge;
            let e0 = hull.half_edges()[edge as usize];
            let p0 = DVec3::from(verts[e0.origin as usize]);
            edge = e0.next;
            let mut area = DVec3::ZERO;
            let mut prev = DVec3::from(verts[hull.half_edges()[edge as usize].origin as usize]);
            for _ in 2..face.edge_count {
                edge = hull.half_edges()[edge as usize].next;
                let cur = DVec3::from(verts[hull.half_edges()[edge as usize].origin as usize]);
                area += (prev - p0).cross(cur - p0);
                prev = cur;
            }
            let n = area.normalize_or_zero();
            if n.length_squared() > 0.0 {
                normals.push(n);
            }
        }
    }
    // Supplement with canonical 26-axis directions when no full hull was available.
    if normals.is_empty() {
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    normals.push(DVec3::new(dx as f64, dy as f64, dz as f64).normalize_or_zero());
                }
            }
        }
    }
    normals.sort_unstable_by(compare_dvec3);
    let mut unique: Vec<(DVec3, f64)> = Vec::with_capacity(normals.len());
    for n in normals {
        if unique.iter().any(|&(u, _)| u.dot(n) > 0.99999) {
            continue;
        }
        let mut d = f64::NEG_INFINITY;
        for &p in extreme_pts {
            d = max_f64(d, n.dot(p));
        }
        unique.push((n, d + pad));
    }
    unique
}

// Builder A: Exact f64 outer half-space polyhedron clipping starting from tight PCA OBB
// (or 4-plane outer tetrahedron when max_vertices < 8).
fn outer_halfspace_hull(
    extreme_pts: &[DVec3],
    verify_f32: &[Vec3],
    full_hull: Option<&ConvexHull3d>,
    max_vertices: usize,
    enforce_fast_sat: bool,
    radius: f32,
) -> Option<ConvexHull3d> {
    let scale = points_scale(extreme_pts);
    let pad = 2.0e-5 * scale;
    let max_v = if enforce_fast_sat {
        max_vertices.min(MAX_FAST_HULL_VERTICES)
    } else {
        max_vertices
    };
    let max_f = if enforce_fast_sat {
        MAX_FAST_HULL_FACES
    } else {
        usize::MAX
    };
    let max_e = if enforce_fast_sat {
        MAX_FAST_HULL_EDGES
    } else {
        usize::MAX
    };

    let mut poly = if max_v < 8 {
        Polyhedron::from_outer_tetrahedron(extreme_pts, pad)?
    } else {
        let basis = pca::from_points(extreme_pts);
        Polyhedron::from_obb(extreme_pts, basis.axes, pad)?
    };
    let planes = candidate_planes(full_hull, extreme_pts, pad);
    let mut used = vec![false; planes.len()];
    let mut history: Vec<Vec<DVec3>> = Vec::with_capacity(64);
    history.push(poly.verts.clone());

    let tol_excess = 1.0e-5 * scale;
    for _ in 0..96 {
        let mut ranked: Vec<(f64, usize)> = Vec::new();
        for (idx, &(n, d)) in planes.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let mut excess = f64::NEG_INFINITY;
            for &v in &poly.verts {
                excess = max_f64(excess, n.dot(v) - d);
            }
            if excess > tol_excess {
                ranked.push((excess, idx));
            }
        }
        if ranked.is_empty() {
            break;
        }
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut accepted = false;
        for &(_, idx) in ranked.iter().take(12) {
            let (n, d) = planes[idx];
            if let Some(next) = clip_polyhedron(&poly, n, d, scale)
                && next.verts.len() <= max_v
                && next.faces.len() <= max_f
                && next.edge_count() <= max_e
            {
                poly = next;
                used[idx] = true;
                history.push(poly.verts.clone());
                accepted = true;
                break;
            }
        }
        if !accepted {
            break;
        }
    }

    let contain_tol = 5.0e-4 * scale as f32;
    for verts in history.into_iter().rev() {
        let pts_f32: Vec<Vec3> = verts.into_iter().map(dvec3_to_vec3).collect();
        if let Ok(hull) = ConvexHull3d::try_from_points(&pts_f32, radius)
            && meets_limits(&hull, max_vertices, enforce_fast_sat)
            && contains_all(&hull, verify_f32, contain_tol)
        {
            return Some(hull);
        }
    }
    None
}

// Deterministic farthest-point sampling for quasi-uniform vertex distribution on curved surfaces.
fn select_well_spaced_vertices(points: &[DVec3], limit: usize) -> Option<Vec<DVec3>> {
    if points.len() <= limit {
        return Some(points.to_vec());
    }
    if limit < 4 || points.len() < 4 {
        return None;
    }
    let a = 0usize;
    let b =
        (0..points.len()).max_by_key(|&i| (points[i] - points[a]).length_squared().to_bits())?;
    let mut selected = Vec::with_capacity(limit);
    selected.push(a);
    if b != a {
        selected.push(b);
    }
    let mut min_dist_sq: Vec<f64> = points
        .iter()
        .map(|&p| {
            let da = (p - points[a]).length_squared();
            let db = (p - points[b]).length_squared();
            min_f64(da, db)
        })
        .collect();
    min_dist_sq[a] = -1.0;
    min_dist_sq[b] = -1.0;

    while selected.len() < limit {
        let mut best_idx = None;
        let mut best_d2 = 0.0;
        for (i, &d2) in min_dist_sq.iter().enumerate() {
            if d2 > best_d2 {
                best_d2 = d2;
                best_idx = Some(i);
            }
        }
        let Some(next) = best_idx else {
            break;
        };
        selected.push(next);
        min_dist_sq[next] = -1.0;
        let p_next = points[next];
        for (i, d2) in min_dist_sq.iter_mut().enumerate() {
            if *d2 >= 0.0 {
                *d2 = min_f64(*d2, (points[i] - p_next).length_squared());
            }
        }
    }
    Some(selected.into_iter().map(|i| points[i]).collect())
}

fn push_seed_conservatively(
    seed_pts: &[DVec3],
    extreme_pts: &[DVec3],
    verify_f32: &[Vec3],
    max_vertices: usize,
    enforce_fast_sat: bool,
    scale: f64,
    radius: f32,
) -> Option<ConvexHull3d> {
    let contain_tol = 5.0e-4 * scale as f32;
    let seed_f32: Vec<Vec3> = seed_pts.iter().copied().map(dvec3_to_vec3).collect();
    let mut cur = ConvexHull3d::try_from_points(&seed_f32, radius).ok()?;
    if !meets_limits(&cur, max_vertices, enforce_fast_sat) {
        return None;
    }

    // Damped per-vertex iterative outward push: scale each vertex gently toward the worst
    // violation among its incident faces, avoiding spikes and global worst-face bloat.
    for _ in 0..6 {
        let c = DVec3::from(cur.centroid());
        let mut vert_scale = vec![1.0_f64; cur.vertices().len()];
        let mut max_ratio = 1.0_f64;
        let mut valid = true;

        for (face_idx, face) in cur.faces().iter().enumerate() {
            let plane = cur.planes()[face_idx];
            let n = DVec3::from(plane.normal);
            let h_inner = plane.offset as f64 - n.dot(c);
            if h_inner <= 1.0e-9 * scale {
                valid = false;
                break;
            }
            let mut h_need = h_inner;
            for &p in extreme_pts {
                h_need = max_f64(h_need, n.dot(p - c));
            }
            let ratio = max_f64(1.0, h_need / h_inner);
            max_ratio = max_f64(max_ratio, ratio);
            if ratio > 1.0 {
                let mut edge = face.first_edge;
                for _ in 0..face.edge_count {
                    let e = cur.half_edges()[edge as usize];
                    let vi = e.origin as usize;
                    vert_scale[vi] = max_f64(vert_scale[vi], ratio);
                    edge = e.next;
                }
            }
        }
        if !valid {
            break;
        }
        if max_ratio <= 1.0 + 1.0e-5 {
            break;
        }
        let pushed: Vec<Vec3> = cur
            .vertices()
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let step = 1.0 + 0.5 * (vert_scale[i] - 1.0);
                dvec3_to_vec3(c + (DVec3::from(v) - c) * step)
            })
            .collect();
        if let Ok(next) = ConvexHull3d::try_from_points(&pushed, radius)
            && meets_limits(&next, max_vertices, enforce_fast_sat)
        {
            cur = next;
        } else {
            break;
        }
    }

    // Final exact uniform certification pass guarantees 100% containment in f32.
    let c = DVec3::from(cur.centroid());
    let mut factor = 1.0_f64;
    for plane in cur.planes() {
        let n = DVec3::from(plane.normal);
        let h_inner = plane.offset as f64 - n.dot(c);
        if h_inner <= 1.0e-9 * scale {
            return None;
        }
        let mut h_need = h_inner;
        for &p in extreme_pts {
            h_need = max_f64(h_need, n.dot(p - c));
        }
        factor = max_f64(factor, h_need / h_inner);
    }
    if !factor.is_finite() {
        return None;
    }
    let inflate = if factor > 1.0 {
        factor * (1.0 + 1.0e-4)
    } else {
        1.0
    };
    let final_pts: Vec<Vec3> = cur
        .vertices()
        .iter()
        .map(|&v| dvec3_to_vec3(c + (DVec3::from(v) - c) * inflate))
        .collect();
    let outer = ConvexHull3d::try_from_points(&final_pts, radius).ok()?;
    if meets_limits(&outer, max_vertices, enforce_fast_sat)
        && contains_all(&outer, verify_f32, contain_tol)
    {
        Some(outer)
    } else {
        None
    }
}

// Builder B: Vertex-preserving conservative outer hull using both well-spaced FPS and
// farthest-vertex Quickhull seeds with per-vertex outward push.
fn outer_pushed_hull(
    extreme_pts: &[DVec3],
    verify_f32: &[Vec3],
    max_vertices: usize,
    enforce_fast_sat: bool,
    radius: f32,
) -> Option<ConvexHull3d> {
    let scale = points_scale(extreme_pts);
    // Euler's formula E <= 3V - 6 gives E <= 128 for all V <= 44 (and E <= 120 for V <= 42).
    let start_cap = if enforce_fast_sat {
        max_vertices.min(44)
    } else {
        max_vertices
    };

    let mut cap = start_cap;
    loop {
        let mut best: Option<ConvexHull3d> = None;
        let fps = select_well_spaced_vertices(extreme_pts, cap);
        let qh = select_farthest_vertices(extreme_pts, cap, 1.0e-7 * scale);
        for seed in [fps, qh].into_iter().flatten() {
            if let Some(cand) = push_seed_conservatively(
                &seed,
                extreme_pts,
                verify_f32,
                max_vertices,
                enforce_fast_sat,
                scale,
                radius,
            ) {
                let replace = match &best {
                    None => true,
                    Some(prev) => hull_volume(&cand) < hull_volume(prev),
                };
                if replace {
                    best = Some(cand);
                }
            }
        }
        if best.is_some() {
            return best;
        }
        if cap <= 4 {
            break;
        }
        cap = (cap - 2).max(4);
    }
    None
}

/// Cooks a conservative outer `ConvexHull3d` enclosing `points_world` while strictly
/// enforcing `max_vertices` and (when `enforce_fast_sat` is true) `FastSimdSat`.
pub(crate) fn simplify_outer_hull(
    points_world: &[DVec3],
    max_vertices: usize,
    enforce_fast_sat: bool,
    radius: f32,
) -> Result<ConvexHull3d, PhysicsError> {
    let radius = flush_subnormal_f32(radius);
    if points_world.len() < 4 {
        return Err(PhysicsError::DegenerateShape);
    }

    let mut sorted = points_world.to_vec();
    sorted.sort_unstable_by(compare_dvec3);
    sorted.dedup();
    if sorted.len() < 4 {
        return Err(PhysicsError::DegenerateShape);
    }

    let raw_f32: Vec<Vec3> = sorted.iter().copied().map(dvec3_to_vec3).collect();
    let full_hull = ConvexHull3d::try_from_points(&raw_f32, radius);
    if let Ok(ref hull) = full_hull
        && meets_limits(hull, max_vertices, enforce_fast_sat)
    {
        return Ok(hull.clone());
    }

    // A rotated planar face can pick up f32 noise at its interior cut points.
    // Retry with its supporting vertices before falling back to outer expansion.
    {
        let tol = 1.0e-5 * points_scale(&sorted);
        if let Some(seed) = select_farthest_vertices(&sorted, max_vertices.min(sorted.len()), tol) {
            let vertices: Vec<_> = seed.into_iter().map(dvec3_to_vec3).collect();
            if let Ok(hull) = ConvexHull3d::try_from_points(&vertices, radius)
                && meets_limits(&hull, max_vertices, enforce_fast_sat)
                && contains_all(&hull, &raw_f32, tol as f32)
            {
                return Ok(hull);
            }
        }
    }
    // By convexity, maxima of linear functionals over `sorted` occur at the vertices of
    // its convex hull; use them when available to keep simplification fast on dense clouds.
    let extreme_pts: Vec<DVec3> = match &full_hull {
        Ok(hull) => {
            let mut v: Vec<DVec3> = hull.vertices().iter().copied().map(DVec3::from).collect();
            v.sort_unstable_by(compare_dvec3);
            v.dedup();
            v
        }
        Err(_) => sorted,
    };
    let verify_f32: Vec<Vec3> = extreme_pts.iter().copied().map(dvec3_to_vec3).collect();

    let cand_a = outer_halfspace_hull(
        &extreme_pts,
        &verify_f32,
        full_hull.as_ref().ok(),
        max_vertices,
        enforce_fast_sat,
        radius,
    );
    let cand_b = outer_pushed_hull(
        &extreme_pts,
        &verify_f32,
        max_vertices,
        enforce_fast_sat,
        radius,
    );

    match (cand_a, cand_b) {
        (Some(a), Some(b)) => {
            let va = hull_volume(&a);
            let vb = hull_volume(&b);
            if abs_f32((va - vb) as f32) == 0.0 || va <= vb {
                Ok(a)
            } else {
                Ok(b)
            }
        }
        (Some(a), None) => Ok(a),
        (None, Some(b)) => Ok(b),
        (None, None) => match full_hull {
            Err(e) => Err(e),
            Ok(_) => Err(PhysicsError::DegenerateShape),
        },
    }
}
