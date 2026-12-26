//! Point-set bounds and half-plane clipping in double precision.
use crate::{
    Circle2d,
    precision::{Vector64, wide},
};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec2, Vec2, max_f64, narrow_up_f32, sqrt_f64};

/// Split a convex ring by dot(normal, point) = offset, positive half first.
/// Boundary vertices belong to both outputs. Invalid inputs yield empty rings.
pub fn split_polygon_by_line_2d(
    vertices: &[Vec2],
    line_normal: Vec2,
    line_offset: f32,
) -> (Vec<Vec2>, Vec<Vec2>) {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    if vertices.is_empty()
        || !line_normal.is_finite()
        || line_normal == Vec2::ZERO
        || !line_offset.is_finite()
        || vertices.iter().any(|v| !v.is_finite())
    {
        return (pos, neg);
    }
    let dist = |v| wide(line_normal).dot(wide(v)) - line_offset as f64;
    let mut a = vertices[vertices.len() - 1];
    let mut da = dist(a);
    for &b in vertices {
        let db = dist(b);
        if da * db < 0. {
            let q = wide(a)
                .add(wide(b).sub(wide(a)).scale(da / (da - db)))
                .narrow();
            pos.push(q);
            neg.push(q)
        }
        if db >= 0. {
            pos.push(b)
        }
        if db <= 0. {
            neg.push(b)
        }
        a = b;
        da = db;
    }
    for v in [&mut pos, &mut neg] {
        v.dedup();
        if v.len() > 1 && v.first() == v.last() {
            v.pop();
        }
    }
    (pos, neg)
}
/// Andrew monotone chain in CCW order with collinear interior points removed.
/// Non-finite input returns an empty hull.
pub fn convex_hull_points_2d(points: &[Vec2]) -> Vec<Vec2> {
    if points.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let mut p = points.to_vec();
    for v in &mut p {
        *v = v.flush_subnormal()
    }
    p.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let mut hull = Vec::new();
    for rev in [false, true] {
        let start = hull.len();
        for i in 0..p.len() {
            let v = p[if rev { p.len() - 1 - i } else { i }];
            while hull.len() >= start + 2 {
                let n = hull.len();
                let a = wide(hull[n - 2]);
                let b = wide(hull[n - 1]);
                if b.sub(a).cross(wide(v).sub(a)) > 0. {
                    break;
                }
                hull.pop();
            }
            hull.push(v)
        }
        hull.pop();
    }
    hull
}
/// Alias for the unrestricted convex hull of a point cloud.
pub use convex_hull_points_2d as convex_hull_2d;
/// Enclosing circle, possibly of radius zero for a singleton.
pub type BoundingCircle2d = Circle2d;

#[derive(Clone, Copy)]
struct Disk {
    center: DVec2,
    sq: f64,
}
impl Disk {
    fn outside(self, p: DVec2) -> bool {
        self.center.sub(p).norm2() > self.sq * (1. + 8. * f64::EPSILON)
    }
    fn diameter(a: DVec2, b: DVec2) -> Self {
        let center = a.add(b).scale(0.5);
        Self {
            center,
            sq: center.sub(a).norm2(),
        }
    }
    fn through(a: DVec2, b: DVec2, c: DVec2) -> Self {
        let u = b.sub(a);
        let v = c.sub(a);
        let det = 2. * u.cross(v);
        if det == 0. {
            let mut best = Self::diameter(a, b);
            for pair in [Self::diameter(a, c), Self::diameter(b, c)] {
                if pair.sq > best.sq {
                    best = pair
                }
            }
            return best;
        }
        let delta = DVec2::new(
            u.norm2() * v.y - v.norm2() * u.y,
            u.x * v.norm2() - v.x * u.norm2(),
        )
        .scale(1. / det);
        Self {
            center: a.add(delta),
            sq: delta.norm2(),
        }
    }
}
/// Minimal enclosing disk via deterministic incremental support sets. The
/// radius is rounded outward after storing the center as f32.
pub fn bounding_circle_2d(points: &[Vec2]) -> Option<BoundingCircle2d> {
    let mut v = convex_hull_points_2d(points);
    let first = wide(*v.first()?);
    // Fixed shuffle of the canonical hull avoids worst-case circular input order.
    let mut seed = 0x6d2b79f5u32;
    for i in (1..v.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        v.swap(i, seed as usize % (i + 1))
    }
    let mut disk = Disk::diameter(first, first);
    for (i, &a) in v.iter().enumerate() {
        let a = wide(a);
        if !disk.outside(a) {
            continue;
        }
        disk = Disk::diameter(a, a);
        for (j, &b) in v[..i].iter().enumerate() {
            let b = wide(b);
            if !disk.outside(b) {
                continue;
            }
            disk = Disk::diameter(a, b);
            for &c in &v[..j] {
                let c = wide(c);
                if disk.outside(c) {
                    disk = Disk::through(a, b, c)
                }
            }
        }
    }
    let center = disk.center.narrow();
    let radius = narrow_up_f32(sqrt_f64(
        points
            .iter()
            .map(|&p| wide(center).sub(wide(p)).norm2())
            .fold(0., max_f64),
    ));
    (center.is_finite() && radius.is_finite()).then_some(Circle2d { center, radius })
}
/// Minimum-area oriented rectangle, allowing zero extents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obb2d {
    /// World center.
    pub center: Vec2,
    /// First unit axis.
    pub axis_x: Vec2,
    /// Left perpendicular of the first axis.
    pub axis_y: Vec2,
    /// Half widths along the two axes.
    pub half_extents: Vec2,
}
/// Rotate four supporting calipers around the convex hull in linear time after sorting.
pub fn oriented_bounding_box_2d(points: &[Vec2]) -> Option<Obb2d> {
    let h = convex_hull_points_2d(points);
    let o = wide(*h.first()?);
    let n = h.len();
    if n == 1 {
        return Some(Obb2d {
            center: h[0],
            axis_x: Vec2::X,
            axis_y: Vec2::Y,
            half_extents: Vec2::ZERO,
        });
    }
    let at = |i: usize| wide(h[i % n]).sub(o);
    let mut support = [0; 4];
    let mut best = f64::INFINITY;
    let mut center = Vec2::ZERO;
    let mut axis = Vec2::X;
    for i in 0..n {
        let e = at(i + 1).sub(at(i));
        let u = e.scale(1. / sqrt_f64(e.norm2()));
        let v = DVec2::new(-u.y, u.x);
        let mut d = [0.; 4];
        for (j, a) in [u, v, u.scale(-1.), v.scale(-1.)].into_iter().enumerate() {
            let k = &mut support[j];
            if i == 0 {
                for l in 1..n {
                    if at(l).dot(a) > at(*k).dot(a) {
                        *k = l
                    }
                }
            }
            while at(*k + 1).dot(a) > at(*k).dot(a) {
                *k = (*k + 1) % n
            }
            d[j] = at(*k).dot(a);
        }
        let area = (d[0] + d[2]) * (d[1] + d[3]);
        if area < best {
            best = area;
            axis = u.narrow();
            center = o
                .add(u.scale((d[0] - d[2]) * 0.5))
                .add(v.scale((d[1] - d[3]) * 0.5))
                .narrow()
        }
    }
    let axis_y = Vec2::new(-axis.y, axis.x).flush_subnormal();
    let extent = |a| {
        narrow_up_f32(
            points
                .iter()
                .map(|&p| wide(p).sub(wide(center)).dot(wide(a)).abs())
                .fold(0., max_f64),
        )
    };
    let half_extents = Vec2::new(extent(axis), extent(axis_y));
    (center.is_finite() && half_extents.is_finite()).then_some(Obb2d {
        center,
        axis_x: axis,
        axis_y,
        half_extents,
    })
}
