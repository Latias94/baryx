//! Double-precision intermediates for cancellation-sensitive geometric predicates.
use baryx_foundation::math::{Aabb3, DVec3, Quat, Vec3, clamp_f64, narrow_down_f32, narrow_up_f32};

pub(crate) fn wide(v: Vec3) -> DVec3 {
    DVec3::new(v.x as f64, v.y as f64, v.z as f64)
}

pub(crate) fn narrow(v: DVec3) -> Vec3 {
    v.sub_to_f32(DVec3::ZERO).flush_subnormal()
}

pub(crate) fn unit(v: DVec3) -> Vec3 {
    let len = sqrt(v.length_squared());
    if len > 0.0 {
        narrow(v * (1.0 / len))
    } else {
        Vec3::ZERO
    }
}

pub(crate) use baryx_foundation::math::sqrt_f64 as sqrt;

pub(crate) fn rotate(q: Quat, v: DVec3) -> DVec3 {
    let axis = wide(Vec3::new(q.x, q.y, q.z));
    let t = axis.cross(v) * 2.;
    v + t * (q.w as f64) + axis.cross(t)
}

pub(crate) fn outward(lo: DVec3, hi: DVec3) -> Aabb3 {
    Aabb3::new(
        Vec3::new(
            narrow_down_f32(lo.x),
            narrow_down_f32(lo.y),
            narrow_down_f32(lo.z),
        ),
        Vec3::new(
            narrow_up_f32(hi.x),
            narrow_up_f32(hi.y),
            narrow_up_f32(hi.z),
        ),
    )
}

pub(crate) fn closest_segment(a: DVec3, b: DVec3, p: DVec3) -> DVec3 {
    let ab = b - a;
    if ab.length_squared() == 0. {
        return a;
    }
    a + ab * clamp_f64((p - a).dot(ab) / ab.length_squared(), 0., 1.)
}

// atan(t) = t - t³ tail(t²). After octant reduction |t| <= sqrt(2)-1,
// so the first omitted term is below 2e-17. No platform trigonometry.
pub(crate) fn atan_tail(t2: f64) -> f64 {
    let mut sum = 0.;
    for i in (1..=20).rev() {
        sum = 1. / (2 * i + 1) as f64 - t2 * sum;
    }
    sum
}

// Project along the dominant axis. Shared vertices use exactly the same shear,
// so reversing a shared edge only negates its determinant. Defer division to
// preserve zero edge functions for rays aimed directly at a vertex.
pub(crate) struct TriangleRay {
    origin: DVec3,
    direction: [f64; 3],
    axes: [usize; 3],
    limit: f64,
}
impl TriangleRay {
    #[inline(always)]
    pub(crate) fn new(origin: DVec3, dir: DVec3, limit: f64) -> Self {
        let d = [dir.x, dir.y, dir.z];
        let mut axis = 0;
        for k in 1..3 {
            if d[k].abs() > d[axis].abs() {
                axis = k;
            }
        }
        Self::with_axis(origin, dir, axis, limit)
    }
    #[inline(always)]
    pub(crate) fn with_axis(origin: DVec3, dir: DVec3, axis: usize, limit: f64) -> Self {
        let d = [dir.x, dir.y, dir.z];
        let axes = [(axis + 1) % 3, (axis + 2) % 3, axis];
        Self {
            origin,
            direction: axes.map(|i| d[i]),
            axes,
            limit,
        }
    }
    #[inline(always)]
    fn resolve_t([u, v, w]: [f64; 3], [az, bz, cz]: [f64; 3], dk: f64, limit: f64) -> Option<f64> {
        if (u < 0. || v < 0. || w < 0.) && (u > 0. || v > 0. || w > 0.) {
            return None;
        }
        let det = u + v + w;
        if det == 0. {
            return None;
        }
        // Cancel the opposite area at a vertex so all incident triangles
        // produce exactly the same time for the packed-ID tie break.
        let t = match (u == 0., v == 0., w == 0.) {
            _ if az == bz && bz == cz => az / dk,
            (_, true, true) => az / dk,
            (true, _, true) => bz / dk,
            (true, true, _) => cz / dk,
            _ => (u * az + v * bz + w * cz) / (det * dk),
        };
        if t >= 0. && t <= limit {
            Some(if t == 0. { 0. } else { t })
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn triangle(&self, vertices: [Vec3; 3]) -> Option<f64> {
        let [i, j, k] = self.axes;
        let [di, dj, dk] = self.direction;
        let [a, b, c] = vertices.map(|v| {
            let v = wide(v) - self.origin;
            let p = [v.x, v.y, v.z];
            [p[i] * dk - p[k] * di, p[j] * dk - p[k] * dj, p[k]]
        });
        let edge = |a: [f64; 3], b: [f64; 3]| a[0] * b[1] - a[1] * b[0];
        let (u, v, w) = (edge(b, c), edge(c, a), edge(a, b));
        Self::resolve_t([u, v, w], [a[2], b[2], c[2]], dk, self.limit)
    }

    #[inline(always)]
    pub(crate) fn triangle_packet<const I: usize, const J: usize, const K: usize>(
        &self,
        v: &[[[f32; 4]; 3]; 3],
        lane: usize,
        limit: f64,
    ) -> Option<f64> {
        let o = [self.origin.x, self.origin.y, self.origin.z];
        let (oi, oj, ok) = (o[I], o[J], o[K]);
        let [di, dj, dk] = self.direction;
        let p0i = v[0][I][lane] as f64 - oi;
        let p0j = v[0][J][lane] as f64 - oj;
        let p0k = v[0][K][lane] as f64 - ok;
        let ax = p0i * dk - p0k * di;
        let ay = p0j * dk - p0k * dj;

        let p1i = v[1][I][lane] as f64 - oi;
        let p1j = v[1][J][lane] as f64 - oj;
        let p1k = v[1][K][lane] as f64 - ok;
        let bx = p1i * dk - p1k * di;
        let by = p1j * dk - p1k * dj;

        let p2i = v[2][I][lane] as f64 - oi;
        let p2j = v[2][J][lane] as f64 - oj;
        let p2k = v[2][K][lane] as f64 - ok;
        let cx = p2i * dk - p2k * di;
        let cy = p2j * dk - p2k * dj;

        let u = bx * cy - by * cx;
        let v_ = cx * ay - cy * ax;
        let w = ax * by - ay * bx;
        Self::resolve_t([u, v_, w], [p0k, p1k, p2k], dk, limit)
    }

    #[inline(always)]
    pub(crate) fn triangle_axial<const I: usize, const J: usize, const K: usize>(
        &self,
        v: &[[[f32; 4]; 3]; 3],
        lane: usize,
        limit: f64,
    ) -> Option<f64> {
        let o = [self.origin.x, self.origin.y, self.origin.z];
        let (oi, oj, ok) = (o[I], o[J], o[K]);
        let dk = self.direction[2];
        let ax = (v[0][I][lane] as f64 - oi) * dk;
        let ay = (v[0][J][lane] as f64 - oj) * dk;
        let az = v[0][K][lane] as f64 - ok;
        let bx = (v[1][I][lane] as f64 - oi) * dk;
        let by = (v[1][J][lane] as f64 - oj) * dk;
        let bz = v[1][K][lane] as f64 - ok;
        let cx = (v[2][I][lane] as f64 - oi) * dk;
        let cy = (v[2][J][lane] as f64 - oj) * dk;
        let cz = v[2][K][lane] as f64 - ok;
        let u = bx * cy - by * cx;
        let v_ = cx * ay - cy * ax;
        let w = ax * by - ay * bx;
        Self::resolve_t([u, v_, w], [az, bz, cz], dk, limit)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum TriFeature {
    Face,
    Edge(usize),
    Vertex(usize),
}

/// Use signed edge volumes for the open face, then minimize on the closed
/// edges. This preserves vertex/edge attribution even for slender triangles.
pub(crate) fn closest_point_on_triangle_f64(
    p: DVec3,
    a: DVec3,
    b: DVec3,
    c: DVec3,
) -> (DVec3, TriFeature) {
    let edges = [(a, b), (b, c), (c, a)];
    let n = (b - a).cross(c - a);
    if n.length_squared() > 0. && edges.iter().all(|&(u, v)| (v - u).cross(p - u).dot(n) > 0.) {
        return (
            p - n * ((p - a).dot(n) / n.length_squared()),
            TriFeature::Face,
        );
    }
    let mut result = (a, TriFeature::Vertex(0));
    let mut best = f64::INFINITY;
    for (i, (u, v)) in edges.into_iter().enumerate() {
        let q = closest_segment(u, v, p);
        let d = (p - q).length_squared();
        if d < best {
            best = d;
            result = (
                q,
                if q == u {
                    TriFeature::Vertex(i)
                } else if q == v {
                    TriFeature::Vertex((i + 1) % 3)
                } else {
                    TriFeature::Edge(i)
                },
            );
        }
    }
    result
}
