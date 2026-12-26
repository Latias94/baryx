//! Plane cuts and deterministic enclosing volumes.
use crate::{
    export::{Writer, key},
    precision::{Vector64, sqrt, wide},
    *,
};
use alloc::{collections::BTreeMap, vec::Vec};
use baryx_foundation::{
    error::PhysicsError,
    math::{DVec3, Mat3, Vec3, max_f32, max_f64, min_f64, narrow_up_f32},
};
/// Cooks a convex point cloud using the standard hull validation and margin rules.
pub fn convex_hull_from_points_3d(
    points: &[Vec3],
    radius: f32,
) -> Result<ConvexHull3d, PhysicsError> {
    ConvexHull3d::try_from_points(points, radius)
}
fn valid(p: Plane3) -> bool {
    p.normal != Vec3::ZERO && p.normal.is_finite() && p.offset.is_finite()
}
fn distance(p: Plane3, v: Vec3) -> f64 {
    wide(p.normal).dot(wide(v)) - p.offset as f64
}
// Canonical endpoint order makes shared cut vertices bit-identical.
fn cut(p: Plane3, a: Vec3, b: Vec3) -> Vec3 {
    let (a, b) = if key(a) < key(b) { (a, b) } else { (b, a) };
    let x = distance(p, a);
    let y = distance(p, b);
    (wide(a) + (wide(b) - wide(a)).scale(x / (x - y))).narrow()
}
/// Splits the polyhedral core, retaining the collision margin. Positive half first.
/// Empty halves and pieces below the hull cooker's thickness limit are absent.
pub fn split_convex_by_plane_3d(
    h: &ConvexHull3d,
    p: Plane3,
) -> (Option<ConvexHull3d>, Option<ConvexHull3d>) {
    if !valid(p) {
        return (None, None);
    }
    let mut plus = Vec::new();
    let mut minus = Vec::new();
    for &v in h.vertices() {
        let d = distance(p, v);
        if d >= 0. {
            plus.push(v)
        }
        if d <= 0. {
            minus.push(v)
        }
    }
    if plus.len() == h.vertices().len() {
        return (Some(h.clone()), None);
    }
    if minus.len() == h.vertices().len() {
        return (None, Some(h.clone()));
    }
    // Rehulling the retained vertices and unique edge intersections constructs the cap.
    for (i, e) in h.half_edges().iter().enumerate() {
        if i >= e.twin as usize {
            continue;
        }
        let a = h.vertices()[e.origin as usize];
        let b = h.vertices()[h.half_edges()[e.twin as usize].origin as usize];
        if distance(p, a) * distance(p, b) < 0. {
            let v = cut(p, a, b);
            plus.push(v);
            minus.push(v);
        }
    }
    let build = |v: &[Vec3]| ConvexHull3d::try_from_points(v, h.radius()).ok();
    (build(&plus), build(&minus))
}
/// Clips each triangle, returning positive and negative meshes. Invalid faces are skipped.
/// Coplanar faces go to the positive side. Optional caps triangulate closed simple cut loops.
pub fn split_mesh_by_plane_3d(
    vertices: &[Vec3],
    indices: &[[u32; 3]],
    p: Plane3,
    cap_cut: bool,
) -> (TriangulatedMesh3d, TriangulatedMesh3d) {
    let mut pos = TriangulatedMesh3d::default();
    let mut neg = TriangulatedMesh3d::default();
    if !valid(p) {
        return (pos, neg);
    }
    let mut a = Writer::new(&mut pos.vertices, &mut pos.indices);
    let mut b = Writer::new(&mut neg.vertices, &mut neg.indices);
    let mut lines = BTreeMap::new();
    for &ids in indices {
        if ids.iter().any(|&id| id as usize >= vertices.len()) {
            continue;
        }
        let t = ids.map(|i| vertices[i as usize]);
        if !t.iter().all(|v| v.is_finite()) || trimesh::area_vector(t).norm2() == 0. {
            continue;
        }
        let d = t.map(|v| distance(p, v));
        if d.iter().all(|&x| x >= 0.) {
            a.push(t);
            continue;
        }
        let mut split = [Vec3::ZERO; 4];
        let mut count = 0;
        for i in 0..3 {
            let j = (i + 1) % 3;
            if d[i] == 0. {
                split[count] = t[i];
                count += 1;
            } else if d[i] * d[j] < 0. {
                split[count] = cut(p, t[i], t[j]);
                count += 1;
            }
        }
        if cap_cut && count == 2 && split[0] != split[1] {
            let (x, y) = (split[0], split[1]);
            let edge = if key(x) < key(y) {
                (key(x), key(y))
            } else {
                (key(y), key(x))
            };
            if lines.insert(edge, (x, y)).is_some() {
                lines.remove(&edge);
            }
        }
        for (sign, w) in [(1., &mut a), (-1., &mut b)] {
            let mut poly = [Vec3::ZERO; 4];
            let mut n = 0;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if d[i] * sign >= 0. {
                    poly[n] = t[i];
                    n += 1;
                }
                if d[i] * d[j] < 0. {
                    poly[n] = cut(p, t[i], t[j]);
                    n += 1;
                }
            }
            for i in 2..n {
                w.push([poly[0], poly[i - 1], poly[i]])
            }
        }
    }
    let mut edges: Vec<_> = lines.into_values().collect();
    while let Some((start, mut end)) = edges.pop() {
        let mut path = alloc::vec![start];
        while end != start {
            path.push(end);
            let Some(i) = edges.iter().position(|&(x, y)| x == end || y == end) else {
                break;
            };
            let (x, y) = edges.swap_remove(i);
            end = if x == end { y } else { x };
        }
        if end == start {
            cap(path, wide(p.normal), &mut a, &mut b);
        }
    }
    (pos, neg)
}
fn cap(mut path: Vec<Vec3>, normal: DVec3, pos: &mut Writer<'_>, neg: &mut Writer<'_>) {
    let orient = |a, b, c| (wide(b) - wide(a)).cross(wide(c) - wide(a)).dot(normal);
    if path
        .windows(2)
        .map(|w| orient(path[0], w[0], w[1]))
        .sum::<f64>()
        < 0.
    {
        path.reverse();
    }
    while path.len() >= 3 {
        let n = path.len();
        let ear = (0..n).find(|&i| {
            let [a, b, c] = [path[(i + n - 1) % n], path[i], path[(i + 1) % n]];
            orient(a, b, c) > 0.
                && !path.iter().any(|&v| {
                    v != a
                        && v != b
                        && v != c
                        && orient(a, b, v) >= 0.
                        && orient(b, c, v) >= 0.
                        && orient(c, a, v) >= 0.
                })
        });
        let Some(i) = ear else {
            break;
        };
        let (a, b, c) = (path[(i + n - 1) % n], path[i], path[(i + 1) % n]);
        neg.push([a, b, c]);
        pos.push([c, b, a]);
        path.remove(i);
    }
}

/// Bounding sphere in the input coordinate frame, including zero-radius point clouds.
pub type BoundingSphere3d = Sphere3d;
fn extrema(points: &[Vec3], axis: Vec3) -> (Vec3, Vec3) {
    let dot = |v| wide(axis).dot(wide(v));
    let (mut a, mut b) = (points[0], points[0]);
    for &p in points {
        if dot(p) < dot(a) {
            a = p
        }
        if dot(p) > dot(b) {
            b = p
        }
    }
    (a, b)
}
/// Ritter sphere seeded by directional extrema, refined toward farthest points.
pub fn bounding_sphere_3d(points: &[Vec3]) -> Option<Sphere3d> {
    if points.is_empty() || points.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let mut pair = (points[0], points[0]);
    let mut diameter = 0.;
    for axis in [
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::splat(1.),
        Vec3::new(-1., 1., 1.),
        Vec3::new(1., -1., 1.),
        Vec3::new(1., 1., -1.),
    ] {
        let (a, b) = extrema(points, axis);
        let d = (wide(a) - wide(b)).norm2();
        if d > diameter {
            pair = (a, b);
            diameter = d;
        }
    }
    let mut c = (wide(pair.0) + wide(pair.1)).scale(0.5);
    let mut r = 0.5 * sqrt(diameter);
    for &v in points {
        let d = wide(v) - c;
        let len = sqrt(d.norm2());
        if len > r {
            r = (r + len) * 0.5;
            c += d.scale(1. - r / len);
        }
    }
    let mut best = c;
    let mut radius = f64::INFINITY;
    for i in 0..32 {
        let mut far = c;
        let mut rr = 0.;
        for &v in points {
            let d = (wide(v) - c).norm2();
            if d > rr {
                rr = d;
                far = wide(v);
            }
        }
        if rr < radius {
            radius = rr;
            best = c;
        }
        c = c + (far - c).scale(1. / (i + 2) as f64);
    }
    let center = best.narrow();
    let mut radius = 0.;
    for &p in points {
        let d = (wide(p) - wide(center)).norm2();
        radius = max_f32(radius, narrow_up_f32(sqrt(d)));
        if (p - center).length().is_finite() {
            radius = max_f32(radius, (p - center).length())
        }
    }
    if radius > 0. {
        radius = radius.next_up()
    }
    radius.is_finite().then_some(Sphere3d { center, radius })
}
/// Oriented box with a right-handed orthonormal basis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obb3d {
    /// World center.
    pub center: Vec3,
    /// Unit axes in local X, Y, Z order.
    pub axes: [Vec3; 3],
    /// Distance from the center to each pair of faces.
    pub half_extents: Vec3,
}
impl Obb3d {
    /// Rotation matrix with basis vectors as columns.
    pub fn rotation(&self) -> Mat3 {
        Mat3 {
            x_axis: self.axes[0],
            y_axis: self.axes[1],
            z_axis: self.axes[2],
        }
    }
    /// Inclusive point containment.
    pub fn contains(&self, p: Vec3) -> bool {
        let h = self.half_extents;
        self.axes
            .iter()
            .zip([h.x, h.y, h.z])
            .all(|(&n, r)| (p - self.center).dot(n).abs() <= r)
    }
}
/// Selects a tight hull-face frame and recomputes extents about the rounded center.
pub fn oriented_bounding_box_3d(points: &[Vec3]) -> Option<Obb3d> {
    if points.is_empty() || points.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let mut score = (f64::INFINITY, f64::INFINITY);
    let mut best = None;
    let mut test = |x: Vec3, z: Vec3| {
        let y = wide(z).cross(wide(x)).unit();
        if y == Vec3::ZERO {
            return;
        }
        let axes = [wide(y).cross(wide(z)).unit(), y, z];
        let mut center = wide(points[0]);
        let mut extent = [0.; 3];
        for (i, n) in axes.iter().copied().enumerate() {
            let mut lo = 0.;
            let mut hi = 0.;
            for &v in points {
                let d = wide(n).dot(wide(v) - wide(points[0]));
                lo = min_f64(lo, d);
                hi = max_f64(hi, d);
            }
            center += wide(n).scale((lo + hi) * 0.5);
            extent[i] = hi - lo;
        }
        let [a, b, c] = extent;
        let cost = (a * b * c, a * b + b * c + c * a);
        if cost < score {
            score = cost;
            best = Some((axes, center.narrow()));
        }
    };
    test(Vec3::X, Vec3::Z);
    if let Ok(h) = ConvexHull3d::try_from_points(points, 0.) {
        for edge in h.half_edges() {
            let a = h.vertices()[edge.origin as usize];
            let b = h.vertices()[h.half_edges()[edge.twin as usize].origin as usize];
            test(b - a, h.planes()[edge.face as usize].normal)
        }
    } else {
        let mut x = Vec3::X;
        let mut d = 0.;
        for v in points {
            let u = wide(*v) - wide(points[0]);
            if u.norm2() > d {
                d = u.norm2();
                x = u.unit();
            }
        }
        let mut z = perpendicular(x);
        d = 0.;
        for v in points {
            let u = wide(x).cross(wide(*v) - wide(points[0]));
            if u.norm2() > d {
                d = u.norm2();
                z = u.unit();
            }
        }
        test(x, z);
        for &v in points {
            test(v - points[0], z)
        }
    }
    let (axes, center) = best?;
    let [x, y, z] = axes.map(|n| {
        let mut e = 0.;
        for &v in points {
            e = max_f64(e, (wide(v) - wide(center)).dot(wide(n)).abs());
            e = max_f64(e, (v - center).dot(n).abs() as f64);
        }
        narrow_up_f32(e)
    });
    let half_extents = Vec3::new(x, y, z);
    (center.is_finite() && half_extents.is_finite()).then_some(Obb3d {
        axes,
        center,
        half_extents,
    })
}
