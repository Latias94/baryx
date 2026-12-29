//! Offline face interfaces between placed convex hulls.
use super::clip::{ClipVertex, clip_plane};
use crate::{
    ConvexHull3d,
    precision::{narrow, rotate, wide},
    valid_tf,
};
use alloc::{vec, vec::Vec};
use baryx_foundation::math::{DVec3, Quat, Transform3, Vec3, max_f64, min_f64};

/// Positive-area contact between two hulls, in the frame of their poses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvexInterface3d {
    /// Outward unit normal from the first hull towards the second.
    pub normal: Vec3,
    /// Area-weighted centroid midway between the supporting surfaces.
    pub centroid: Vec3,
    /// Area of the common polygon.
    pub area: f32,
}

struct Placed<'a> {
    hull: &'a ConvexHull3d,
    vertices: Vec<DVec3>,
    normals: Vec<DVec3>,
    quantization: DVec3,
}
impl<'a> Placed<'a> {
    fn new(hull: &'a ConvexHull3d, t: Transform3, origin: DVec3) -> Self {
        let delta = wide(t.p) - origin;
        let vertices = hull
            .vertices()
            .iter()
            .map(|&v| delta + rotate(t.q, wide(v)))
            .collect();
        let normals = hull
            .planes()
            .iter()
            .map(|p| rotate(t.q, wide(p.normal)).normalize_or_zero())
            .collect();
        let magnitude = hull
            .vertices()
            .iter()
            .map(|&v| wide(v).abs())
            .fold(DVec3::ZERO, DVec3::max);
        let quantization = magnitude * f64::from(f32::EPSILON);
        Self {
            quantization,
            hull,
            vertices,
            normals,
        }
    }
    fn face(&self, i: usize) -> Vec<DVec3> {
        self.hull
            .face_vertex_indices(i)
            .map(|k| self.vertices[k as usize])
            .collect()
    }
    // Perturbing the vertices by one coordinate ulp changes the area
    // vector in proportion to the perimeter. Thin faces amplify this error.
    fn angular_error(&self, face: &[DVec3], normal_error: f64) -> f64 {
        let mut perimeter = 0.;
        let mut area = DVec3::ZERO;
        for (i, &p) in face.iter().enumerate() {
            let q = face[(i + 1) % face.len()];
            perimeter += (q - p).length();
            area += (p - face[0]).cross(q - face[0]);
        }
        min_f64(0.0025, 2. * normal_error * perimeter / area.length())
    }
    fn lower(&self, n: DVec3) -> f64 {
        self.vertices
            .iter()
            .map(|p| p.dot(n))
            .fold(f64::INFINITY, min_f64)
            - f64::from(self.hull.radius())
    }
    fn edges(&self) -> impl Iterator<Item = DVec3> + '_ {
        let edges = self.hull.half_edges();
        edges
            .iter()
            .enumerate()
            .filter(|(i, e)| *i < e.twin as usize)
            .map(|(_, e)| {
                self.vertices[e.origin as usize]
                    - self.vertices[edges[e.twin as usize].origin as usize]
            })
    }
}

/// Compute the common supporting polygon for offline cooking. Allocates scratch
/// proportional to hull size so large faces are never sampled or truncated.
/// Point and edge contacts have zero area and return no interface.
pub fn convex_interface_3d(
    a: &ConvexHull3d,
    ta: Transform3,
    b: &ConvexHull3d,
    tb: Transform3,
    proximity: f32,
) -> Option<ConvexInterface3d> {
    if !valid_tf(ta) || !valid_tf(tb) || !proximity.is_finite() || proximity < 0. {
        return None;
    }
    let origin = wide(ta.p);
    let a = Placed::new(a, ta, origin);
    let b = Placed::new(b, tb, origin);
    let mut best = f64::NEG_INFINITY;
    let mut n = DVec3::ZERO;
    let gap = |axis: DVec3| b.lower(axis) + a.lower(-axis);
    // A positive-area closest pair must have parallel opposing support faces.
    // The maximum face gap provides the normal. Intersection below supplies
    // the matching upper bound by exhibiting points separated by that gap.
    for axis in a
        .normals
        .iter()
        .copied()
        .chain(b.normals.iter().map(|&v| -v))
    {
        let d = gap(axis);
        if d > best {
            best = d;
            n = axis;
        }
    }
    let hi = -a.lower(-n);
    let lo = b.lower(n);
    let scale = max_f64(hi - a.lower(n), -b.lower(-n) - lo).abs();
    // The support vertices already share ta's frame. Bound rotation and
    // vertex rounding at shard scale, and projection error on the relative
    // displacement in f64. A common translation contributes no uncertainty.
    let delta = wide(tb.p) - origin;
    let projection_error = 4. * f64::EPSILON * n.abs().dot(delta.abs());
    // Project local coordinate uncertainty onto the separating normal.
    let qa = rotate(ta.q.conjugate(), n).abs().dot(a.quantization);
    let qb = rotate(tb.q.conjugate(), n).abs().dot(b.quantization);
    let tol = 4. * f64::from(f32::EPSILON) * scale
        + min_f64(0.01 * scale, projection_error + 4. * (qa + qb));
    let excess = best - f64::from(proximity);
    if ta.q.canonical_hemisphere() == Quat::IDENTITY
        && tb.q.canonical_hemisphere() == Quat::IDENTITY
        && (n.abs() == DVec3::X || n.abs() == DVec3::Y || n.abs() == DVec3::Z)
    {
        // An axis-aligned projection is exact. A translated flush pose can
        // still round away from contact, but a representable gap must survive.
        let pa = origin.dot(n);
        let pb = wide(tb.p).dot(n);
        let spacing = max_f64(
            f64::from((pa as f32).next_up()) - pa,
            pb - f64::from((pb as f32).next_down()),
        );
        if excess > min_f64(0.01 * scale, 0.5 * spacing)
            || excess > 0.
                && (pa == pb
                    || ((pa + excess) as f32 != pa as f32 && (pb - excess) as f32 != pb as f32))
        {
            return None;
        }
    } else if excess > tol {
        return None;
    }
    // For penetration, a shallower edge cross axis rules out a face patch.
    if best < -tol {
        for u in a.edges() {
            for v in b.edges() {
                let axis = u.cross(v).normalize_or_zero();
                if axis != DVec3::ZERO && max_f64(gap(axis), gap(-axis)) > best + tol {
                    return None;
                }
            }
        }
    }
    let facing = |h: &Placed<'_>, dir: DVec3| {
        let (i, &normal) = h
            .normals
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.dot(dir).total_cmp(&y.dot(dir)))?;
        (normal.dot(dir) > 0.).then(|| (h.face(i), normal))
    };
    let (reference, na) = facing(&a, n)?;
    let (subject, nb) = facing(&b, -n)?;
    let angle_tol = 8. * f64::from(f32::EPSILON)
        + a.angular_error(&reference, qa)
        + b.angular_error(&subject, qb);
    if na.dot(nb) >= 0. || na.cross(nb).length_squared() > angle_tol * angle_tol {
        return None;
    }
    let mut src = vec![ClipVertex::default(); reference.len() + subject.len()];
    let mut dst = src.clone();
    let mut count = subject.len();
    let plane = (hi + lo) * 0.5;
    for (slot, p) in src.iter_mut().zip(subject) {
        slot.p = p + n * (plane - p.dot(n));
    }
    for (i, &p) in reference.iter().enumerate() {
        let inward = n.cross(reference[(i + 1) % reference.len()] - p);
        count = clip_plane(&src[..count], &mut dst, 0, |q| inward.dot(q - p), |q| q)?;
        if count < 3 {
            return None;
        }
        core::mem::swap(&mut src, &mut dst);
    }
    let p = src[0].p;
    let mut twice_area = 0.;
    let mut moment = DVec3::ZERO;
    for pair in src[1..count].windows(2) {
        let u = pair[0].p - p;
        let v = pair[1].p - p;
        let w = u.cross(v).dot(n).abs();
        twice_area += w;
        moment += (u + v) * w;
    }
    let area = (twice_area * 0.5) as f32;
    if area <= 0. || !area.is_finite() {
        return None;
    }
    let centroid = narrow(origin + p + moment / (3. * twice_area));
    centroid.is_finite().then_some(ConvexInterface3d {
        normal: narrow(n),
        centroid,
        area,
    })
}
