use super::{
    capsule::segment_point,
    cylinder::OCT,
    types::{
        CONTACT_DEDUP_SQ, CYLINDER_TILT_ALIGN_TAN_SQ, FeatureId3d, LINEAR_SLOP, Manifold3d,
        ManifoldPoint3d, reduce_cluster_points,
    },
};
use crate::{
    Shape3d,
    hull::{BOX_FACES, box_vertex},
    local,
    precision::{narrow, wide},
    world,
};
use baryx_foundation::{
    math::{DVec3, Transform3, Vec3, abs_f32, max_f32, min_f32, sqrt_f32},
    simd::SimdMode,
};

// Intersecting two convex polygons can retain as many vertices as both inputs combined.
const FACE_SAMPLES: usize = 32;
const CLIP_CAPACITY: usize = 2 * FACE_SAMPLES;

/// Stack-allocated world-space supporting face or clipped polygon.
pub(super) struct SupportingFace<const N: usize = CLIP_CAPACITY> {
    vertices: [Vec3; N],
    count: usize,
    // Sampling domain survives polygon clipping, independent of vertex order.
    cap_domain: u8,
    flat_cap: Option<(Vec3, Vec3, f32)>,
}
impl<const N: usize> SupportingFace<N> {
    pub(super) const EMPTY: Self = Self {
        vertices: [Vec3::ZERO; N],
        count: 0,
        cap_domain: 0,
        flat_cap: None,
    };
    pub(super) fn push(&mut self, v: Vec3) {
        if self.count < self.vertices.len() {
            self.vertices[self.count] = v;
            self.count += 1;
        }
    }
    // Fit the plane from the whole loop, avoiding a nearly collinear first triple.
    fn projector(&self, dir: Vec3) -> Option<impl Fn(DVec3) -> Vec3> {
        let origin = wide(self.vertices[0]);
        let normal = self.slice()[1..].windows(2).fold(DVec3::ZERO, |sum, e| {
            sum + (wide(e[0]) - origin).cross(wide(e[1]) - origin)
        });
        let dir = wide(dir);
        let d = dir.dot(normal);
        (d * d > 1e-6 * normal.length_squared())
            .then_some(move |p: DVec3| narrow(p - dir * ((p - origin).dot(normal) / d)))
    }
    pub(super) fn slice(&self) -> &[Vec3] {
        &self.vertices[..self.count]
    }
}

/// Extracts the world-space supporting polygon or segment facing `+outward_dir`.
pub(super) fn supporting_face_along(
    shape: &Shape3d,
    tf: Transform3,
    outward_dir: Vec3,
    extra_radius: f32,
    mode: SimdMode,
    out: &mut SupportingFace,
) {
    out.count = 0;
    out.cap_domain = 0;
    out.flat_cap = None;
    let d = tf.q.inv_rotate(outward_dir).normalize_or_zero();
    if d == Vec3::ZERO {
        return;
    }
    let inflate = outward_dir * extra_radius;
    match shape.baked() {
        Shape3d::Sphere(_) | Shape3d::HalfSpace(_) | Shape3d::Empty(_) => {}
        Shape3d::Capsule(c) => {
            let axis = c.b - c.a;
            let len = axis.length();
            if len > 1.0e-6 && abs_f32(d.dot(axis)) <= 0.087 * len {
                let r = c.radius + extra_radius;
                out.push(world(tf, c.a + d * r));
                out.push(world(tf, c.b + d * r));
            }
        }
        Shape3d::TaperedCapsule(c) => {
            // Jolt TaperedCapsuleShape::GetSupportingFace: emit 2-point conical generator
            // whenever both end spheres tie within `cCapsuleProjectionSlop` (0.02 m).
            let sa = c.a + d * (c.radius_a + extra_radius);
            let sb = c.b + d * (c.radius_b + extra_radius);
            if abs_f32(sa.dot(d) - sb.dot(d)) <= 0.02 {
                out.push(world(tf, sa));
                out.push(world(tf, sb));
            }
        }
        Shape3d::Cylinder(c) => {
            // Jolt CylinderShape::GetSupportingFace: 8-point cap up to 45 deg, 2-point barrel beyond.
            let xz_sq = d.x * d.x + d.z * d.z;
            let y_sq = d.y * d.y;
            if xz_sq > y_sq {
                let f = c.radius / sqrt_f32(xz_sq);
                let vx = d.x * f;
                let vz = d.z * f;
                out.push(world(tf, Vec3::new(vx, -c.half_height, vz)) + inflate);
                out.push(world(tf, Vec3::new(vx, c.half_height, vz)) + inflate);
            } else {
                let cap_y = if d.y >= 0.0 {
                    c.half_height
                } else {
                    -c.half_height
                };
                let aligned = xz_sq > CYLINDER_TILT_ALIGN_TAN_SQ * y_sq;
                out.cap_domain = 1 + u8::from(aligned) + 2 * u8::from(d.y >= 0.);
                let u = if aligned {
                    Vec3::new(d.x, 0.0, d.z) * (1.0 / sqrt_f32(xz_sq))
                } else {
                    Vec3::X
                };
                if !aligned {
                    out.flat_cap = Some((
                        world(tf, Vec3::Y * cap_y) + inflate,
                        tf.q.rotate(Vec3::Y) * if d.y >= 0. { 1. } else { -1. },
                        c.radius,
                    ));
                }
                // CCW winding when viewed from outside (+outward_dir).
                let v = if d.y >= 0.0 {
                    Vec3::new(u.z, 0.0, -u.x)
                } else {
                    Vec3::new(-u.z, 0.0, u.x)
                };
                for &(cx, sy) in &OCT {
                    let local_p = Vec3::Y * cap_y + (u * cx + v * sy) * c.radius;
                    out.push(world(tf, local_p) + inflate);
                }
            }
        }
        Shape3d::TaperedCylinder(c) => {
            // Jolt TaperedCylinderShape::GetSupportingFace: 2-point generator when side is
            // more aligned than caps, else 8-point cap polygon (aligned to tilt beyond 5 deg),
            // evaluated on the shrunken core and inflated by `c.convex_radius + extra_radius`.
            let core = c.core_frustum();
            let shift = outward_dir * (c.convex_radius + extra_radius);
            let xz_sq = d.x * d.x + d.z * d.z;
            let y_sq = d.y * d.y;
            let normal_xz = if xz_sq > 0.0 {
                Vec3::new(d.x, 0.0, d.z) * (1.0 / sqrt_f32(xz_sq))
            } else {
                Vec3::X
            };
            let side_n = c.side_normal_from_xz(normal_xz);
            let y_top = core.y_top as f32;
            let y_bot = core.y_bot as f32;
            let r_top = core.r_top as f32;
            let r_bot = core.r_bot as f32;
            if abs_f32(side_n.dot(d)) > abs_f32(d.y) {
                // Offset the entire generator along its actual flank normal.
                let shift = tf.q.rotate(side_n) * (c.convex_radius + extra_radius);
                out.push(world(tf, normal_xz * r_top + Vec3::Y * y_top) + shift);
                out.push(world(tf, normal_xz * r_bot + Vec3::Y * y_bot) + shift);
            } else {
                let aligned = xz_sq > CYLINDER_TILT_ALIGN_TAN_SQ * y_sq;
                out.cap_domain = 1 + u8::from(aligned) + 2 * u8::from(d.y >= 0.);
                let u = if aligned { normal_xz } else { Vec3::X };
                if d.y >= 0.0 {
                    if r_top > 1.0e-3 {
                        let v = Vec3::new(u.z, 0.0, -u.x);
                        let cap = Vec3::Y * y_top;
                        for &(cx, sy) in &OCT {
                            out.push(world(tf, cap + (u * cx + v * sy) * r_top) + shift);
                        }
                    }
                } else if r_bot > 1.0e-3 {
                    let v = Vec3::new(-u.z, 0.0, u.x);
                    let cap = Vec3::Y * y_bot;
                    for &(cx, sy) in &OCT {
                        out.push(world(tf, cap + (u * cx + v * sy) * r_bot) + shift);
                    }
                }
            }
        }
        Shape3d::Box(b) => {
            let ad = d.abs();
            let face = if ad.x >= ad.y && ad.x >= ad.z {
                usize::from(d.x > 0.0)
            } else if ad.y >= ad.z {
                2 + usize::from(d.y > 0.0)
            } else {
                4 + usize::from(d.z > 0.0)
            };
            for &vid in &BOX_FACES[face] {
                out.push(world(tf, box_vertex(b.half_extents, vid)) + inflate);
            }
        }
        Shape3d::ConvexHull(h) => {
            // Vertex-rooted face most aligned with +d (most anti-parallel to -d).
            let face_idx = h.find_incident_face(-d, mode);
            let f = h.faces()[face_idx];
            let margin = h.radius() + extra_radius;
            let shift = outward_dir * margin;
            let count = f.edge_count as usize;
            let ring = || {
                let mut edge = f.first_edge;
                (0..count).map(move |_| {
                    let e = h.half_edges()[edge as usize];
                    edge = e.next;
                    h.vertices()[e.origin as usize]
                })
            };
            if count <= FACE_SAMPLES {
                for v in ring() {
                    out.push(world(tf, v) + shift);
                }
            } else {
                // Reserve each distinct axial extreme, then distribute the remaining
                // samples uniformly around the ring without changing its winding.
                let mut extremes = [0usize; 6];
                let mut best = [f32::NEG_INFINITY; 6];
                for (i, v) in ring().enumerate() {
                    for (k, x) in [v.x, -v.x, v.y, -v.y, v.z, -v.z].into_iter().enumerate() {
                        if x > best[k] {
                            best[k] = x;
                            extremes[k] = i;
                        }
                    }
                }
                extremes.sort_unstable();
                let reserved = 1 + extremes.windows(2).filter(|w| w[0] != w[1]).count();
                let mut stride = 0;
                for (i, v) in ring().enumerate() {
                    if !extremes.contains(&i) {
                        stride += FACE_SAMPLES - reserved;
                        if stride < count - reserved {
                            continue;
                        }
                        stride -= count - reserved;
                    }
                    out.push(world(tf, v) + shift);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn supporting_face_triangle(
    v: [Vec3; 3],
    tri_normal: Vec3,
    tf: Transform3,
    outward_dir: Vec3,
    out: &mut SupportingFace,
) {
    out.count = 0;
    out.cap_domain = 0;
    out.flat_cap = None;
    let wn = tf.q.rotate(tri_normal);
    if wn.dot(outward_dir) >= 0.0 {
        for p in v {
            out.push(world(tf, p));
        }
    } else {
        for p in [v[0], v[2], v[1]] {
            out.push(world(tf, p));
        }
    }
}

// Incident and reference edges occupy disjoint ranges. An original vertex
// has a separate tag. A new intersection is keyed by the two source edges,
// including intersections on boundaries introduced by an earlier clip.
const REFERENCE: u8 = FACE_SAMPLES as u8;
const VERTEX: u8 = CLIP_CAPACITY as u8;
#[derive(Clone, Copy, Default)]
pub(super) struct ClipVertex {
    pub p: DVec3,
    pub incoming: u8,
    pub tag: [u8; 2],
}

// One Sutherland-Hodgman step. Strict crossings avoid emitting a vertex
// twice at a plane boundary. Keep intersections wide until the final plane.
pub(super) fn clip_plane(
    src: &[ClipVertex],
    dst: &mut [ClipVertex],
    plane: u8,
    distance: impl Fn(DVec3) -> f64,
    pin: impl Fn(DVec3) -> DVec3,
) -> Option<usize> {
    let Some(last) = src.last() else {
        return Some(0);
    };
    let mut prev = last.p;
    let mut x = distance(prev);
    let mut len = 0;
    for &cur in src {
        let y = distance(cur.p);
        if (x < 0. && y > 0.) || (x > 0. && y < 0.) {
            *dst.get_mut(len)? = ClipVertex {
                p: pin(prev + (cur.p - prev) * (x / (x - y))),
                incoming: if x < 0. { plane } else { cur.incoming },
                tag: [cur.incoming, plane],
            };
            len += 1;
        }
        if y >= 0. {
            *dst.get_mut(len)? = if x < 0. && y == 0. {
                ClipVertex {
                    incoming: plane,
                    ..cur
                }
            } else {
                cur
            };
            len += 1;
        }
        prev = cur.p;
        x = y;
    }
    Some(len)
}

pub(super) fn clip_polygon<'a>(
    incident: &[Vec3],
    reference: &[Vec3],
    dir: Vec3,
    mut src: &'a mut [ClipVertex],
    mut dst: &'a mut [ClipVertex],
    edge: impl Fn(bool, usize) -> u8,
) -> Option<&'a [ClipVertex]> {
    let mut count = incident.len();
    for (i, &p) in incident.iter().enumerate() {
        *src.get_mut(i)? = ClipVertex {
            p: wide(p),
            incoming: edge(false, (i + count - 1) % count),
            tag: [VERTEX, i as u8],
        };
    }
    let m = reference.len();
    for i in 0..m {
        if count == 0 {
            return Some(&[]);
        }
        let p = wide(reference[i]);
        let mut side = (wide(reference[(i + 1) % m]) - p).cross(wide(dir));
        if side.dot(wide(reference[(i + 2) % m]) - p) < 0. {
            side = -side;
        }
        count = clip_plane(
            &src[..count],
            dst,
            edge(true, i),
            |q| side.dot(q - p),
            |q| q,
        )?;
        core::mem::swap(&mut src, &mut dst);
    }
    Some(&src[..count])
}
fn clip_poly_vs_poly<'a>(
    incident: &[Vec3],
    reference: &[Vec3],
    dir: Vec3,
    src: &'a mut [ClipVertex],
    dst: &'a mut [ClipVertex],
) -> &'a [ClipVertex] {
    clip_polygon(incident, reference, dir, src, dst, |r, i| {
        if r { REFERENCE + i as u8 } else { i as u8 }
    })
    .unwrap_or(&[])
}

fn clip_segment_vs_poly(
    seg: [Vec3; 2],
    clip_poly: &[Vec3],
    proj_dir: Vec3,
) -> Option<[(Vec3, u8); 2]> {
    clip_segment(seg, clip_poly.len(), |i| clip_poly[i], proj_dir)
}

pub(super) fn clip_segment(
    seg: [Vec3; 2],
    m: usize,
    vertex: impl Fn(usize) -> Vec3,
    proj_dir: Vec3,
) -> Option<[(Vec3, u8); 2]> {
    let mut tags = [0, 1];
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let [p, q] = seg.map(wide);
    let d = q - p;

    for i in 0..m {
        let e1 = wide(vertex(i));
        let e2 = wide(vertex((i + 1) % m));
        let mut outward = (e2 - e1).cross(wide(proj_dir));
        let probe = wide(vertex((i + 2) % m)) - e1;
        if outward.dot(probe) > 0.0 {
            outward = -outward;
        }
        let x = outward.dot(p - e1);
        let y = outward.dot(q - e1);
        if x > 0.0 && y > 0.0 {
            return None;
        }
        if x > 0.0 && x / (x - y) > lo {
            lo = x / (x - y);
            tags[0] = REFERENCE.wrapping_add(i as u8);
        } else if y > 0.0 && x / (x - y) < hi {
            hi = x / (x - y);
            tags[1] = REFERENCE.wrapping_add(i as u8);
        }
        if lo > hi {
            return None;
        }
    }
    Some([(narrow(p + d * lo), tags[0]), (narrow(p + d * hi), tags[1])])
}

/// Unified multi-point manifold enrichment from two supporting faces (Jolt `ManifoldBetweenTwoFaces`
/// + parallel segment-vs-segment support for stacked horizontal cylinders & tapered capsules).
pub(super) fn clip_supporting_faces(
    ta: Transform3,
    tb: Transform3,
    face_a: &SupportingFace,
    face_b: &SupportingFace,
    base: Manifold3d,
    limit: f32,
) -> Manifold3d {
    if face_a.count < 2 || face_b.count < 2 {
        return base;
    }
    let n = base.normal;
    // A flat circular face has no preferred azimuth. Anchor its samples to
    // the reference edge so spinning the cylinder does not shuffle contacts.
    let mut aligned = SupportingFace::EMPTY;
    let face_b = if let Some((center, axis, radius)) = face_b.flat_cap
        && face_a.count >= 3
    {
        let tangent = face_a.vertices[1] - face_a.vertices[0];
        let u = crate::unit_or(
            tangent - axis * tangent.dot(axis),
            crate::perpendicular(axis),
        );
        let v = axis.cross(u);
        for (x, y) in OCT {
            aligned.push(center + (u * x + v * y) * radius);
        }
        aligned.cap_domain = face_b.cap_domain;
        &aligned
    } else {
        face_b
    };
    let mut cands = [ManifoldPoint3d::default(); CLIP_CAPACITY + 4];
    let mut cand_count = 0usize;
    let mut push_pair = |wa: Vec3, wb: Vec3, tag: [u8; 2]| {
        let sep = (wb - wa).dot(n);
        if sep <= limit
            && sep.is_finite()
            && wa.is_finite()
            && wb.is_finite()
            && cand_count < cands.len()
        {
            cands[cand_count] = ManifoldPoint3d {
                subshape_a: 0,
                subshape_b: 0,
                local_anchor_a: local(ta, wa),
                local_anchor_b: local(tb, wb),
                point: wa + (wb - wa) * 0.5,
                separation: sep + 0.0,
                normal_impulse: 0.0,
                feature_id: FeatureId3d(
                    FeatureId3d::new(9, tag[0], tag[1], false).0
                        | (u32::from(face_a.cap_domain) << 24)
                        | (u32::from(face_b.cap_domain) << 27),
                ),
            };
            cand_count += 1;
        }
    };

    if face_a.count == 2 && face_b.count == 2 {
        // Segment vs segment (e.g. horizontal side-vs-side cylinders or tapered capsules).
        let [a0, a1] = [face_a.vertices[0], face_a.vertices[1]];
        let [b0, b1] = [face_b.vertices[0], face_b.vertices[1]];
        let ua = a1 - a0;
        let ub = b1 - b0;
        let la2 = ua.length_squared();
        let lb2 = ub.length_squared();
        if la2 > 1.0e-10 && lb2 > 1.0e-10 && ua.cross(ub).length_squared() <= 1.0e-8 * la2 * lb2 {
            let axis = ua * (1.0 / sqrt_f32(la2));
            let len_a = sqrt_f32(la2);
            let t0 = axis.dot(b0 - a0);
            let t1 = axis.dot(b1 - a0);
            let lo = max_f32(0.0, min_f32(t0, t1));
            let hi = min_f32(len_a, max_f32(t0, t1));
            let drift = (hi - lo) * axis.cross(ub).length();
            if hi > lo + 1.0e-4 && drift <= sqrt_f32(CONTACT_DEDUP_SQ) * abs_f32(axis.dot(ub)) {
                for h in [lo, hi] {
                    let pa = a0 + axis * h;
                    let pb = segment_point(b0, b1, pa);
                    // A projected endpoint must still lie on both generators
                    // after removing normal separation. Otherwise keep GJK.
                    let delta = pb - pa;
                    if (delta - n * delta.dot(n)).length_squared() > LINEAR_SLOP * LINEAR_SLOP {
                        return base;
                    }
                    let endpoint = if h == 0. {
                        0
                    } else if h == len_a {
                        1
                    } else if h == t0 {
                        2
                    } else {
                        3
                    };
                    push_pair(pa, pb, [VERTEX + 1, endpoint]);
                }
            }
        }
    } else if face_a.count >= 3 && face_b.count >= 3 {
        // Polygon vs polygon: clip B onto A along `n`, project back onto A's plane.
        let mut src = [ClipVertex::default(); CLIP_CAPACITY];
        let mut dst = [ClipVertex::default(); CLIP_CAPACITY];
        let clipped = clip_poly_vs_poly(face_b.slice(), face_a.slice(), n, &mut src, &mut dst);
        let Some(project) = face_a.projector(n) else {
            return base;
        };
        for &ClipVertex { p, tag, .. } in clipped {
            push_pair(project(p), narrow(p), tag);
        }
    } else {
        let flip = face_a.count == 2;
        let (poly, line) = if flip {
            (face_b, face_a)
        } else {
            (face_a, face_b)
        };
        if let Some(seg) =
            clip_segment_vs_poly([line.vertices[0], line.vertices[1]], poly.slice(), n)
        {
            let Some(project) = poly.projector(n) else {
                return base;
            };
            for (p, tag) in seg {
                let q = project(wide(p));
                if flip {
                    push_pair(p, q, [VERTEX + 3, tag]);
                } else {
                    push_pair(q, p, [VERTEX + 2, tag]);
                }
            }
        }
    }

    if cand_count == 0 {
        return base;
    }
    // Retain the original EPA witness if strictly deeper than all clipped points.
    for &p in base.points() {
        if cands[..cand_count]
            .iter()
            .all(|q| q.separation > p.separation + 1.0e-5)
            && cand_count < cands.len()
        {
            cands[cand_count] = p;
            cand_count += 1;
        }
    }
    let kept = reduce_cluster_points(&mut cands, cand_count, n);
    let mut out = Manifold3d::with_normal(n);
    out.point_count = kept as u8;
    out.points[..kept].copy_from_slice(&cands[..kept]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{sync::Arc, vec::Vec};
    use baryx_foundation::math::{Quat, sin_cos};

    #[test]
    fn clipping_retains_source_vertices_and_edge_pairs_across_count_changes() {
        let patch = |x| {
            let mut a = SupportingFace::EMPTY;
            let mut b = SupportingFace::EMPTY;
            for (x, z) in [(x, -2.), (x, 2.), (2., 2.), (2., -2.)] {
                a.push(Vec3::new(x, 0., z));
            }
            for (x, z) in [(-1., -1.), (1., -1.), (0., 1.)] {
                b.push(Vec3::new(x, -0.1, z));
            }
            let mut base = Manifold3d::with_normal(Vec3::Y);
            base.point_count = 1;
            clip_supporting_faces(Transform3::IDENTITY, Transform3::IDENTITY, &a, &b, base, 0.)
        };
        let mut prev = patch(-0.5);
        let mut next = patch(0.5);
        assert_eq!((prev.point_count, next.point_count), (4, 3));
        for p in prev.points_mut() {
            let v = p.local_anchor_b;
            p.normal_impulse = if v.x == 1. {
                1.
            } else if v.z == -1. {
                2.
            } else {
                3.
            };
        }
        next.match_warm_start(&prev);
        for p in next.points() {
            let v = p.local_anchor_b;
            let expected = if v.x == 1. {
                1.
            } else if v.z == -1. {
                2.
            } else {
                0.
            };
            assert_eq!(p.normal_impulse, expected);
        }
    }

    #[test]
    fn large_64gon_prism_support_face_covers_full_footprint() {
        let mut points = Vec::new();
        for i in 0..64 {
            let (s, c) = sin_cos(core::f32::consts::TAU * (i as f32 / 64.));
            for y in [-1., 1.] {
                points.push(Vec3::new(c, y, s));
            }
        }
        let h = crate::ConvexHull3d::try_from_points(&points, 0.).unwrap();
        assert!(h.faces().iter().any(|f| f.edge_count == 64));
        let shape = Shape3d::ConvexHull(Arc::new(h));
        let face = |q, mode| {
            let mut out = SupportingFace::EMPTY;
            supporting_face_along(
                &shape,
                Transform3 { p: Vec3::ZERO, q },
                Vec3::Y,
                0.,
                mode,
                &mut out,
            );
            out
        };
        let a = face(Quat::IDENTITY, SimdMode::Scalar4);
        assert_eq!(a.count, FACE_SAMPLES);
        for mode in [
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(a.slice(), face(Quat::IDENTITY, mode).slice());
        }
        let b = face(Quat::from_axis_angle(Vec3::Y, 0.05), SimdMode::Scalar4);
        let mut src = [ClipVertex::default(); CLIP_CAPACITY];
        let mut dst = [ClipVertex::default(); CLIP_CAPACITY];
        let clipped = clip_poly_vs_poly(a.slice(), b.slice(), Vec3::Y, &mut src, &mut dst);
        assert!(clipped.len() > FACE_SAMPLES);
        for n in [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z] {
            assert!(a.slice().iter().any(|v| v.dot(n) > 0.9999));
            assert!(clipped.iter().any(|v| v.p.dot(wide(n)) > 0.98));
        }
    }
}
