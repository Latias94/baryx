#[cfg(doc)]
use super::collide_shapes_3d;
use crate::{MIN_SHAPE_THICKNESS_3D, local, perpendicular};
use baryx_foundation::math::{Transform3, Vec3, abs_f32, max_f32, min_f32};

/// Minimum squared distance between distinct manifold points (`1.0 mm` squared).
pub(super) const CONTACT_DEDUP_SQ: f32 = 1.0e-6;
/// Penetration tolerance for deepest-point override during 4-point quad reduction (`5.0 mm`).
pub(super) const LINEAR_SLOP: f32 = MIN_SHAPE_THICKNESS_3D;
/// Scale-aware face-vs-edge SAT preference bias (`5.0 mm` for standard bodies, scaled down for
/// miniature shapes, floored at `1e-5`). Prevents near-parallel cross-edge axes on tilted rotated
/// stacks from hijacking 4-point face manifolds into unstable 1-point edge-edge contacts while
/// keeping exact separation rejection (`> limit`) unbiased.
#[inline]
pub(super) fn edge_axis_bias(radius_a: f32, radius_b: f32) -> f32 {
    max_f32(
        1.0e-5,
        min_f32(LINEAR_SLOP, 0.1 * min_f32(radius_a, radius_b)),
    )
}
/// Squared sine tolerance for parallel edges (`0.005^2`, Box3D `B3_PARALLEL_EDGE_TOL`).
pub(super) const PARALLEL_EDGE_SIN_SQ: f32 = 2.5e-5;
/// Tilt threshold (`tan^2(5 deg)`) for aligning cylinder cap octagons toward tilt (Jolt).
pub(super) const CYLINDER_TILT_ALIGN_TAN_SQ: f32 = 0.007_654_27;

/// Persistent key identifying the features responsible for a contact.
///
/// For a four-corner box patch in [collide_shapes_3d], use
/// `new(1, 8 * face_a + face_b, 0xf0 | corner, false)` in input order.
/// Faces are -X, +X, -Y, +Y, -Z, +Z. For B's face axis k, corner bits 0 and 1
/// select B's vertex along local (k+1)%3 and (k+2)%3, respectively.
/// When all four vertices come from A, the prefix is 0xe0 and the axes are A's.
/// Other face clips retain reference/incident order, supporting plane mask
/// and reference flip. Call [collide_shapes_3d] directly for the analytic OBB path.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FeatureId3d(pub u32);
impl FeatureId3d {
    /// Persistent corner of a four-point box patch. The packed face pair is
    /// `8 * face_a + face_b` and the low two corner bits select the tangent signs.
    pub const fn box_corner(face_pair: u8, from_a: bool, corner: u8) -> Self {
        let domain = if from_a { 0xe0 } else { 0xf0 };
        Self::new(1, face_pair, domain | (corner & 3), false)
    }
    /// Packs a contact class, two feature indices and the reference-shape flip bit.
    pub const fn new(kind: u8, a: u8, b: u8, flip: bool) -> Self {
        Self(((flip as u32) << 31) | ((kind as u32) << 16) | ((a as u32) << 8) | b as u32)
    }
}
/// One contact with a surface witness on each body.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ManifoldPoint3d {
    /// Original triangle, grid cell or compound child index on A. Zero for simple shapes.
    pub subshape_a: u32,
    /// Original triangle, grid cell or compound child index on B. Zero for simple shapes.
    pub subshape_b: u32,
    /// Surface witness in A's frame.
    pub local_anchor_a: Vec3,
    /// Surface witness in B's frame.
    pub local_anchor_b: Vec3,
    /// World midpoint of the witnesses.
    pub point: Vec3,
    /// Signed gap along the manifold normal. Penetration is negative.
    pub separation: f32,
    /// Accumulated normal impulse.
    pub normal_impulse: f32,
    /// Stable topological key.
    pub feature_id: FeatureId3d,
}
/// A contact patch with up to four surface pairs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Manifold3d {
    /// World unit normal from A toward B.
    pub normal: Vec3,
    /// Active prefix length.
    pub point_count: u8,
    /// Material IDs on the contacted sub-shapes in manifold order.
    pub subshape_materials: [u16; 2],
    /// Fixed-capacity contact storage.
    pub points: [ManifoldPoint3d; 4],
    /// World-space tangential impulse.
    pub friction_impulse: Vec3,
    /// Accumulated twist impulse.
    pub twist_impulse: f32,
    /// World-space rolling resistance impulse.
    pub rolling_impulse: Vec3,
}
impl Manifold3d {
    /// Active points, clamped even if the count was externally modified.
    pub fn points(&self) -> &[ManifoldPoint3d] {
        &self.points[..usize::from(self.point_count).min(4)]
    }
    /// Mutable active points with the same defensive bound.
    pub fn points_mut(&mut self) -> &mut [ManifoldPoint3d] {
        &mut self.points[..usize::from(self.point_count).min(4)]
    }
    /// Restores patch impulses and transfers normal impulses by feature, independent of order.
    pub fn match_warm_start(&mut self, prev: &Self) {
        let active = self.point_count != 0 && prev.point_count != 0;
        self.friction_impulse = if active {
            prev.friction_impulse
        } else {
            Vec3::ZERO
        };
        self.twist_impulse = if active { prev.twist_impulse } else { 0.0 };
        self.rolling_impulse = if active {
            prev.rolling_impulse
        } else {
            Vec3::ZERO
        };
        for p in self.points_mut() {
            p.normal_impulse = prev
                .points()
                .iter()
                .find(|old| old.feature_id == p.feature_id)
                .map_or(0.0, |old| old.normal_impulse)
        }
    }
    /// Exchanges shape order and reverses all oriented patch quantities.
    pub fn flip(mut self) -> Self {
        self.subshape_materials.swap(0, 1);
        self.normal = (-self.normal).flush_subnormal();
        self.friction_impulse = -self.friction_impulse;
        self.twist_impulse = -self.twist_impulse;
        self.rolling_impulse = -self.rolling_impulse;
        for p in self.points_mut() {
            core::mem::swap(&mut p.subshape_a, &mut p.subshape_b);
            core::mem::swap(&mut p.local_anchor_a, &mut p.local_anchor_b);
            if ((p.feature_id.0 >> 16) & 0xff) == 2 {
                // Symmetric canonical edge-pair key: swap owner bits and re-sort.
                let a = ((p.feature_id.0 >> 8) & 0xff) ^ 0x80;
                let b = (p.feature_id.0 & 0xff) ^ 0x80;
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                p.feature_id.0 = (2 << 16) | (lo << 8) | hi;
            } else {
                p.feature_id.0 ^= 1 << 31
            }
        }
        self
    }
    pub(crate) fn translated(mut self, origin: Vec3) -> Self {
        for point in self.points_mut() {
            point.point += origin;
        }
        self
    }
    pub(super) fn with_normal(n: Vec3) -> Self {
        Self {
            normal: n.flush_subnormal(),
            ..Self::default()
        }
    }
    pub(crate) fn add(
        &mut self,
        ta: Transform3,
        tb: Transform3,
        a: Vec3,
        b: Vec3,
        id: FeatureId3d,
        limit: f32,
    ) {
        let separation = (b - a).dot(self.normal);
        if separation > limit || !separation.is_finite() || !a.is_finite() || !b.is_finite() {
            return;
        }
        self.insert(ManifoldPoint3d {
            subshape_a: 0,
            subshape_b: 0,
            local_anchor_a: local(ta, a),
            local_anchor_b: local(tb, b),
            point: a + (b - a) * 0.5,
            separation: separation + 0.0,
            normal_impulse: 0.0,
            feature_id: id,
        })
    }
    pub(super) fn insert(&mut self, p: ManifoldPoint3d) {
        for old in self.points_mut() {
            if (p.point - old.point).length_squared() < CONTACT_DEDUP_SQ {
                if p.separation < old.separation
                    || (p.separation == old.separation && p.feature_id < old.feature_id)
                {
                    *old = p
                }
                return;
            }
        }
        if self.point_count < 4 {
            self.points[self.point_count as usize] = p;
            self.point_count += 1;
            return;
        }
        // Only hard-pin a deepest point when it is genuinely deeper by more than LINEAR_SLOP.
        // Avoid letting 1-ULP interior depth jitter evict an outer support corner.
        let deepest = self
            .points
            .iter()
            .fold(f32::MAX, |d, q| min_f32(d, q.separation));
        let force_incoming = p.separation < deepest - LINEAR_SLOP;
        let current_area = area(&self.points, self.normal);
        let mut score = if force_incoming {
            -1.0
        } else {
            current_area * 1.01
        };
        let mut choice = None;
        for i in 0..4 {
            let other_min = self
                .points
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .fold(f32::MAX, |d, (_, q)| min_f32(d, q.separation));
            if !force_incoming && self.points[i].separation < other_min - LINEAR_SLOP {
                continue;
            }
            let mut quad = self.points;
            quad[i] = p;
            let a = area(&quad, self.normal);
            if a > score {
                score = a;
                choice = Some(i)
            }
        }
        if let Some(i) = choice {
            self.points[i] = p
        }
    }
    pub(super) fn depth(&self) -> f32 {
        self.points()
            .iter()
            .fold(f32::MAX, |d, p| min_f32(d, p.separation))
    }
}
pub(super) fn area(q: &[ManifoldPoint3d; 4], n: Vec3) -> f32 {
    let [a, b, c, d] = q.map(|p| p.point);
    let score = |x: Vec3, y: Vec3| abs_f32(x.cross(y).dot(n));
    max_f32(
        score(a - b, c - d),
        max_f32(score(a - c, b - d), score(a - d, b - c)),
    )
}

/// Global buffered 2D quad reduction modeled after Box3D `b3ReduceCluster` + `b3KeepDeepestPoint`:
/// deduplicates points within `1 mm`, selects the maximum-span outer pair, third vertex for
/// maximum triangle area, fourth vertex for maximum outward extension (dropping collinear/interior
/// duplicates), and overrides with the overall deepest point only if deeper by `> LINEAR_SLOP`.
pub(super) fn reduce_cluster_points(pts: &mut [ManifoldPoint3d], count: usize, n: Vec3) -> usize {
    if count == 0 {
        return 0;
    }
    // Deduplicate near-coincident points (< 1 mm), keeping the deeper sample (tie by feature ID).
    let mut unique = 0usize;
    for i in 0..count {
        let cand = pts[i];
        let mut merged = false;
        for existing in &mut pts[..unique] {
            if (cand.point - existing.point).length_squared() < CONTACT_DEDUP_SQ {
                if cand.separation < existing.separation
                    || (cand.separation == existing.separation
                        && cand.feature_id < existing.feature_id)
                {
                    *existing = cand;
                }
                merged = true;
                break;
            }
        }
        if !merged {
            pts[unique] = cand;
            unique += 1;
        }
    }
    if unique <= 1 {
        return unique;
    }
    let u = perpendicular(n);
    let v = n.cross(u);
    let origin = pts[0].point;
    let proj = |p: Vec3| -> [f32; 2] {
        let d = p - origin;
        [d.dot(u), d.dot(v)]
    };
    let cross2 = |a: [f32; 2], b: [f32; 2]| a[0] * b[1] - a[1] * b[0];
    let sub2 = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
    let dist2 = |a: [f32; 2], b: [f32; 2]| {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        dx * dx + dy * dy
    };
    let better = |score: f32, sep: f32, best_score: f32, best_sep: f32, tol: f32| -> bool {
        if score > best_score + tol {
            true
        } else if score + tol < best_score {
            false
        } else if sep < best_sep - LINEAR_SLOP {
            true
        } else if sep > best_sep + LINEAR_SLOP {
            false
        } else {
            score > best_score
        }
    };

    // Step 1: farthest pair in 2D contact plane.
    let mut best_score = 0.0_f32;
    let mut best_sep = f32::MAX;
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    for i in 0..unique {
        let pi = proj(pts[i].point);
        for j in (i + 1)..unique {
            let d2 = dist2(pi, proj(pts[j].point));
            let sep = pts[i].separation + pts[j].separation;
            if better(d2, sep, best_score, best_sep, CONTACT_DEDUP_SQ) {
                best_score = d2;
                best_sep = sep;
                i1 = i;
                i2 = j;
            }
        }
    }
    if best_score < CONTACT_DEDUP_SQ {
        let mut deepest = 0usize;
        for i in 1..unique {
            if pts[i].separation < pts[deepest].separation {
                deepest = i;
            }
        }
        pts[0] = pts[deepest];
        return 1;
    }

    let mut kept = [i1, i2, 0, 0];
    let mut kept_count = 2usize;

    if unique >= 3 {
        let a = proj(pts[i1].point);
        let b = proj(pts[i2].point);
        let ba = sub2(b, a);
        let mut best_area = 0.0_f32;
        let mut best_signed = 0.0_f32;
        let mut best_s3 = f32::MAX;
        let mut i3 = usize::MAX;
        for (i, pt) in pts.iter().enumerate().take(unique) {
            if i == i1 || i == i2 {
                continue;
            }
            let signed = cross2(ba, sub2(proj(pt.point), a));
            let a_abs = abs_f32(signed);
            if a_abs > CONTACT_DEDUP_SQ
                && better(a_abs, pt.separation, best_area, best_s3, CONTACT_DEDUP_SQ)
            {
                best_area = a_abs;
                best_signed = signed;
                best_s3 = pt.separation;
                i3 = i;
            }
        }
        if i3 != usize::MAX {
            kept[2] = i3;
            kept_count = 3;
            if unique >= 4 {
                let (pa, mut pb, mut pc) = (a, b, proj(pts[i3].point));
                if best_signed < 0.0 {
                    core::mem::swap(&mut pb, &mut pc);
                }
                let e_ab = sub2(pb, pa);
                let e_bc = sub2(pc, pb);
                let e_ca = sub2(pa, pc);
                let mut best_ext = 0.0_f32;
                let mut best_s4 = f32::MAX;
                let mut i4 = usize::MAX;
                for (i, pt) in pts.iter().enumerate().take(unique) {
                    if i == i1 || i == i2 || i == i3 {
                        continue;
                    }
                    let p = proj(pt.point);
                    let u1 = cross2(sub2(p, pa), e_ab);
                    let u2 = cross2(sub2(p, pb), e_bc);
                    let u3 = cross2(sub2(p, pc), e_ca);
                    let ext = max_f32(u1, max_f32(u2, u3));
                    if ext > CONTACT_DEDUP_SQ
                        && better(ext, pt.separation, best_ext, best_s4, CONTACT_DEDUP_SQ)
                    {
                        best_ext = ext;
                        best_s4 = pt.separation;
                        i4 = i;
                    }
                }
                if i4 != usize::MAX {
                    kept[3] = i4;
                    kept_count = 4;
                }
            }
        }
    }

    // Override only if the global deepest sample is strictly deeper by > LINEAR_SLOP.
    let mut deepest = 0usize;
    for i in 1..unique {
        if pts[i].separation < pts[deepest].separation {
            deepest = i;
        }
    }
    if !kept[..kept_count].contains(&deepest) {
        let min_kept = kept[..kept_count]
            .iter()
            .fold(f32::MAX, |d, &k| min_f32(d, pts[k].separation));
        if pts[deepest].separation < min_kept - LINEAR_SLOP {
            if kept_count < 4 {
                kept[kept_count] = deepest;
                kept_count += 1;
            } else {
                let mut replace = 0usize;
                let mut best_quad_area = -1.0_f32;
                for slot in 0..4 {
                    let mut cand_quad = [pts[kept[0]], pts[kept[1]], pts[kept[2]], pts[kept[3]]];
                    cand_quad[slot] = pts[deepest];
                    let a_val = area(&cand_quad, n);
                    if a_val > best_quad_area {
                        best_quad_area = a_val;
                        replace = slot;
                    }
                }
                kept[replace] = deepest;
            }
        }
    }

    let mut out = [ManifoldPoint3d::default(); 4];
    for i in 0..kept_count {
        out[i] = pts[kept[i]];
    }
    pts[..kept_count].copy_from_slice(&out[..kept_count]);
    kept_count
}
