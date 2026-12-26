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
    local, world,
};
use baryx_foundation::{
    math::{Transform3, Vec3, abs_f32, max_f32, min_f32, sqrt_f32},
    simd::SimdMode,
};

/// Stack-allocated world-space supporting face (up to 32 vertices: polygon >= 3, segment == 2, point == 0).
#[derive(Clone, Copy)]
pub(super) struct SupportingFace {
    vertices: [Vec3; 32],
    count: usize,
    // Sampling domain survives polygon clipping, independent of vertex order.
    cap_domain: u8,
}
impl SupportingFace {
    pub(super) const EMPTY: Self = Self {
        vertices: [Vec3::ZERO; 32],
        count: 0,
        cap_domain: 0,
    };
    pub(super) fn push(&mut self, v: Vec3) {
        if self.count < 32 {
            self.vertices[self.count] = v;
            self.count += 1;
        }
    }
    fn slice(&self) -> &[Vec3] {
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
) -> SupportingFace {
    let mut out = SupportingFace::EMPTY;
    let d = tf.q.inv_rotate(outward_dir).normalize_or_zero();
    if d == Vec3::ZERO {
        return out;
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
            let count = (f.edge_count as usize).min(32);
            let mut e_idx = f.first_edge;
            for _ in 0..count {
                let e = h.half_edges()[e_idx as usize];
                out.push(world(tf, h.vertices()[e.origin as usize]) + shift);
                e_idx = e.next;
            }
        }
        _ => {}
    }
    out
}

pub(super) fn supporting_face_triangle(
    v: [Vec3; 3],
    tri_normal: Vec3,
    tf: Transform3,
    outward_dir: Vec3,
) -> SupportingFace {
    let mut out = SupportingFace::EMPTY;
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
    out
}

fn clip_poly_vs_poly(poly_to_clip: &[Vec3], clip_poly: &[Vec3], proj_dir: Vec3) -> SupportingFace {
    let mut bufs = [SupportingFace::EMPTY; 2];
    for &v in poly_to_clip {
        bufs[0].push(v);
    }
    let mut src = 0usize;
    let m = clip_poly.len();
    for i in 0..m {
        if bufs[src].count < 2 {
            return SupportingFace::EMPTY;
        }
        let e1 = clip_poly[i];
        let e2 = clip_poly[(i + 1) % m];
        // Inward plane normal when clip_poly is CCW viewed from -proj_dir or +proj_dir:
        // verify orientation against clip_poly's third vertex so winding never inverts clipping!
        let mut clip_n = (e2 - e1).cross(proj_dir);
        let probe = clip_poly[(i + 2) % m] - e1;
        if clip_n.dot(probe) < 0.0 {
            clip_n = -clip_n;
        }
        if clip_n.length_squared() <= 1.0e-12 {
            continue;
        }
        let dst = 1 - src;
        bufs[dst].count = 0;
        let n_in = bufs[src].count;
        let mut prev = bufs[src].vertices[n_in - 1];
        let mut prev_d = (prev - e1).dot(clip_n);
        let mut prev_in = prev_d >= 0.0;
        for j in 0..n_in {
            let cur = bufs[src].vertices[j];
            let cur_d = (cur - e1).dot(clip_n);
            let cur_in = cur_d >= 0.0;
            if cur_in != prev_in {
                let denom = prev_d - cur_d;
                if abs_f32(denom) > 1.0e-20 {
                    bufs[dst].push(prev + (cur - prev) * (prev_d / denom));
                }
            }
            if cur_in {
                bufs[dst].push(cur);
            }
            prev = cur;
            prev_d = cur_d;
            prev_in = cur_in;
        }
        src = dst;
    }
    if bufs[src].count < 2 {
        SupportingFace::EMPTY
    } else {
        bufs[src]
    }
}

fn clip_segment_vs_poly(seg: [Vec3; 2], clip_poly: &[Vec3], proj_dir: Vec3) -> Option<[Vec3; 2]> {
    let mut lo = 0.0_f32;
    let mut hi = 1.0_f32;
    let [p, q] = seg;
    let d = q - p;
    let m = clip_poly.len();
    for i in 0..m {
        let e1 = clip_poly[i];
        let e2 = clip_poly[(i + 1) % m];
        let mut outward = (e2 - e1).cross(proj_dir);
        let probe = clip_poly[(i + 2) % m] - e1;
        if outward.dot(probe) > 0.0 {
            outward = -outward;
        }
        let x = outward.dot(p - e1);
        let y = outward.dot(q - e1);
        if x > 0.0 && y > 0.0 {
            return None;
        }
        if x > 0.0 {
            lo = max_f32(lo, x / (x - y));
        } else if y > 0.0 {
            hi = min_f32(hi, x / (x - y));
        }
        if lo > hi {
            return None;
        }
    }
    Some([p + d * lo, p + d * hi])
}

/// Unified multi-point manifold enrichment from two supporting faces (Jolt `ManifoldBetweenTwoFaces`
/// + parallel segment-vs-segment support for stacked horizontal cylinders & tapered capsules).
pub(super) fn clip_supporting_faces(
    ta: Transform3,
    tb: Transform3,
    face_a: SupportingFace,
    face_b: SupportingFace,
    base: Manifold3d,
    limit: f32,
) -> Manifold3d {
    if base.point_count == 0 || face_a.count < 2 || face_b.count < 2 {
        return base;
    }
    let n = base.normal;
    let mut cands = [ManifoldPoint3d::default(); 36];
    let mut cand_count = 0usize;
    let mut push_pair = |wa: Vec3, wb: Vec3, tag: u8| {
        let sep = (wb - wa).dot(n);
        if sep <= limit && sep.is_finite() && wa.is_finite() && wb.is_finite() && cand_count < 36 {
            cands[cand_count] = ManifoldPoint3d {
                subshape_a: 0,
                subshape_b: 0,
                local_anchor_a: local(ta, wa),
                local_anchor_b: local(tb, wb),
                point: wa + (wb - wa) * 0.5,
                separation: sep + 0.0,
                normal_impulse: 0.0,
                feature_id: FeatureId3d::new(
                    9,
                    tag,
                    face_a.cap_domain | (face_b.cap_domain << 4),
                    false,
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
                for (k, h) in [lo, hi].into_iter().enumerate() {
                    let pa = a0 + axis * h;
                    let pb = segment_point(b0, b1, pa);
                    // A projected endpoint must still lie on both generators
                    // after removing normal separation. Otherwise keep GJK.
                    let delta = pb - pa;
                    if (delta - n * delta.dot(n)).length_squared() > LINEAR_SLOP * LINEAR_SLOP {
                        return base;
                    }
                    push_pair(pa, pb, k as u8);
                }
            }
        }
    } else if face_a.count >= 3 && face_b.count >= 3 {
        // Polygon vs polygon: clip B onto A along `n`, project back onto A's plane.
        let clipped = clip_poly_vs_poly(face_b.slice(), face_a.slice(), n);
        let origin = face_a.vertices[0];
        let plane_n = (face_a.vertices[1] - origin).cross(face_a.vertices[2] - origin);
        let denom = n.dot(plane_n);
        if abs_f32(denom) > 1.0e-3 * plane_n.length() {
            for (k, &pb) in clipped.slice().iter().enumerate() {
                let dist = (pb - origin).dot(plane_n) / denom;
                let pa = pb - n * dist;
                push_pair(pa, pb, k as u8);
            }
        }
    } else if face_a.count >= 3 && face_b.count == 2 {
        // Polygon A vs segment B.
        if let Some(seg) =
            clip_segment_vs_poly([face_b.vertices[0], face_b.vertices[1]], face_a.slice(), n)
        {
            let origin = face_a.vertices[0];
            let plane_n = (face_a.vertices[1] - origin).cross(face_a.vertices[2] - origin);
            let denom = n.dot(plane_n);
            if abs_f32(denom) > 1.0e-3 * plane_n.length() {
                for (k, pb) in seg.into_iter().enumerate() {
                    let dist = (pb - origin).dot(plane_n) / denom;
                    let pa = pb - n * dist;
                    push_pair(pa, pb, k as u8);
                }
            }
        }
    } else if face_a.count == 2 && face_b.count >= 3 {
        // Segment A vs polygon B.
        if let Some(seg) =
            clip_segment_vs_poly([face_a.vertices[0], face_a.vertices[1]], face_b.slice(), n)
        {
            let origin = face_b.vertices[0];
            let plane_n = (face_b.vertices[1] - origin).cross(face_b.vertices[2] - origin);
            let denom = n.dot(plane_n);
            if abs_f32(denom) > 1.0e-3 * plane_n.length() {
                for (k, pa) in seg.into_iter().enumerate() {
                    let dist = (origin - pa).dot(plane_n) / denom;
                    let pb = pa + n * dist;
                    push_pair(pa, pb, k as u8);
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
            && cand_count < 36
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
