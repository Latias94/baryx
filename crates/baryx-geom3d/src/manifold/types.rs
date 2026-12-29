#[cfg(doc)]
use super::collide_shapes_3d;
use crate::{MIN_SHAPE_THICKNESS_3D, local, precision::wide};
use baryx_foundation::math::{DVec3, Transform3, Vec3, max_f32, min_f32};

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

/// Select the persistent corner frame for a four-point box patch in input order.
/// Supply XYZ half extents and local face indices (-X, +X, -Y, +Y, -Z, +Z).
/// Use the smaller supporting face, breaking area ties in favor of B. Pass the
/// result to [FeatureId3d::box_corner] and use the same box's local tangent
/// signs for the corner bits. True selects A (0xe0), false selects B (0xf0),
/// independently of which face SAT or an aligned or extruded path clips.
#[inline]
pub fn box_corner_from_a(ha: [f32; 3], face_a: usize, hb: [f32; 3], face_b: usize) -> bool {
    let area = |h: [f32; 3], face: usize| {
        let k = face / 2;
        f64::from(h[(k + 1) % 3]) * f64::from(h[(k + 2) % 3])
    };
    area(ha, face_a) < area(hb, face_b)
}

/// Persistent key identifying the features responsible for a contact.
///
/// For a four-corner box patch in [collide_shapes_3d], use
/// `new(1, 8 * face_a + face_b, 0xf0 | corner, false)` in input order.
/// Faces are -X, +X, -Y, +Y, -Z, +Z. For B's face axis k, corner bits 0 and 1
/// select B's vertex along local (k+1)%3 and (k+2)%3, respectively.
/// When A has the smaller face area, the prefix is 0xe0 and the axes are A's.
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
        let mut candidates = [p; 5];
        candidates[..4].copy_from_slice(&self.points);
        let kept = reduce_cluster_points(&mut candidates, 5, self.normal);
        self.points[..kept].copy_from_slice(&candidates[..kept]);
        self.point_count = kept as u8;
    }
    pub(super) fn depth(&self) -> f32 {
        self.points()
            .iter()
            .fold(f32::MAX, |d, p| min_f32(d, p.separation))
    }
}
#[cfg(test)]
pub(super) fn area(q: &[ManifoldPoint3d; 4], n: Vec3) -> f32 {
    let [a, b, c, d] = q.map(|p| p.point);
    let score = |x: Vec3, y: Vec3| baryx_foundation::math::abs_f32(x.cross(y).dot(n));
    max_f32(
        score(a - b, c - d),
        max_f32(score(a - c, b - d), score(a - d, b - c)),
    )
}

/// Keep a deepest witness and maximize projected quadrilateral area.
/// Ties prefer an outer witness, then input order. No cyclic ordering required.
pub(super) fn reduce_cluster_points(pts: &mut [ManifoldPoint3d], count: usize, n: Vec3) -> usize {
    if count == 0 {
        return 0;
    }
    let normal = wide(n).normalize_or_zero();
    let tangent = |d: DVec3| d - normal * d.dot(normal);
    // A triangle or quad keeps input order unless it merges or collapses.
    // Compute each unordered pair once. Reverse the difference when the
    // eligible endpoint is second, preserving the original (i,j) tie order.
    if (3..=4).contains(&count) {
        let input = &mut pts[..count];
        let deepest = input.iter().fold(f32::MAX, |d, q| min_f32(d, q.separation));
        let clustered = input
            .iter()
            .any(|p| p.subshape_a != input[0].subshape_a || p.subshape_b != input[0].subshape_b);
        let cutoff = deepest + if clustered { LINEAR_SLOP } else { 0. };
        let mut best = (0, 0);
        let mut longest = 0.;
        let mut dir = DVec3::ZERO;
        let mut distinct = true;
        'pairs: for i in 0..count {
            for j in i + 1..count {
                let delta = tangent(wide(input[j].point) - wide(input[i].point));
                let d = delta.length_squared();
                if d < f64::from(CONTACT_DEDUP_SQ) {
                    distinct = false;
                    break 'pairs;
                }
                let pair = if input[i].separation <= cutoff {
                    (i, j)
                } else if input[j].separation <= cutoff {
                    (j, i)
                } else {
                    continue;
                };
                if d > longest || (d == longest && pair < best) {
                    best = pair;
                    longest = d;
                    dir = if best.0 == i { delta } else { -delta };
                }
            }
        }
        if distinct {
            let p = wide(input[best.0].point);
            let side = normal.cross(dir);
            for q in input.iter() {
                let h = side.dot(tangent(wide(q.point) - p));
                if h * h > f64::from(CONTACT_DEDUP_SQ) * longest {
                    return count;
                }
            }
            return reduce_collinear_points(input, best.0, p, dir);
        }
    }
    // Deduplicate near-coincident points (< 1 mm), keeping the deeper sample (tie by feature ID).
    let mut unique = 0usize;
    for i in 0..count {
        let cand = pts[i];
        let mut merged = false;
        for existing in &mut pts[..unique] {
            if tangent(wide(cand.point) - wide(existing.point)).length_squared()
                < f64::from(CONTACT_DEDUP_SQ)
            {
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
    if unique <= 2 {
        return unique;
    }
    let pts = &mut pts[..unique];
    // Interior mesh seams can be microns deeper than the support corners.
    // Treat the existing linear slop as a depth tie for clustered triangles.
    let deepest = pts.iter().fold(f32::MAX, |d, q| min_f32(d, q.separation));
    let clustered = pts
        .iter()
        .any(|p| p.subshape_a != pts[0].subshape_a || p.subshape_b != pts[0].subshape_b);
    let cutoff = deepest + if clustered { LINEAR_SLOP } else { 0. };
    let mut first = 0;
    let mut longest = 0.;
    let mut dir = DVec3::ZERO;
    for (i, p) in pts.iter().enumerate() {
        if p.separation > cutoff {
            continue;
        }
        for q in pts.iter() {
            let delta = tangent(wide(q.point) - wide(p.point));
            let d = delta.length_squared();
            if d > longest {
                first = i;
                longest = d;
                dir = delta;
            }
        }
    }
    let p = wide(pts[first].point);
    let side = normal.cross(dir);
    if pts.iter().all(|q| {
        let h = side.dot(tangent(wide(q.point) - p));
        h * h <= f64::from(CONTACT_DEDUP_SQ) * longest
    }) {
        return reduce_collinear_points(pts, first, p, dir);
    }
    if unique <= 4 {
        return unique;
    }
    const AREA_TIE_RATIO: f64 = 1.0 - 1.0e-4;
    let mut triangle = [first; 3];
    let mut triangle_area = 0.;
    let mut max_score = 0.;
    // Cache the exact tangent projections shared by both area passes.
    let mut deltas = [DVec3::ZERO; 16];
    for (out, q) in deltas.iter_mut().zip(pts.iter()) {
        *out = tangent(wide(q.point) - p);
    }
    let projected = |i: usize| {
        deltas
            .get(i)
            .copied()
            .unwrap_or_else(|| tangent(wide(pts[i].point) - p))
    };
    // Pass 1: find the global maximum projected quadrilateral area and the
    // largest witness triangle across all candidate diagonals from `first`.
    // Strict opposite signs keep exact triangle/quad areas without pulling in
    // a same-side point.
    for i in 0..unique {
        if i == first {
            continue;
        }
        let dx = projected(i);
        let side = normal.cross(dx);
        let (mut lo, mut hi) = (0., 0.);
        for j in 0..unique {
            if i == j || j == first {
                continue;
            }
            let signed = side.dot(projected(j));
            if signed > triangle_area {
                triangle_area = signed;
                triangle = [first, i, j];
            }
            if signed < lo {
                lo = signed;
            }
            if signed > hi {
                hi = signed;
            }
        }
        let score = hi - lo;
        if score > max_score {
            max_score = score;
        }
    }
    // A jittered edge sample can increase quad area by a few ulps, or
    // displace a true corner on a tied diagonal. Prefer the largest triangle
    // if its three inward half-spaces already cover the patch within 1 mm.
    let corners = triangle.map(|i| pts[i]);
    if triangle_area > 0.
        && (0..3).all(|i| {
            let a = wide(corners[i].point);
            let edge = tangent(wide(corners[(i + 1) % 3].point) - a);
            let inward = normal.cross(edge);
            let tol2 = f64::from(CONTACT_DEDUP_SQ) * edge.length_squared();
            pts.iter().all(|q| {
                let h = inward.dot(tangent(wide(q.point) - a));
                h >= 0. || h * h <= tol2
            })
        })
    {
        pts[..3].copy_from_slice(&corners);
        return 3;
    }
    // Pass 2: among diagonals achieving maximal area within floating-point
    // tie tolerance (e.g. rotated regular hexagons / 10-gons / parallel edges),
    // choose the opposite side-extremes that maximize combined diagonal span
    // (`|q - p|^2 + |h - l|^2`), preferring balanced symmetric rectangles over
    // equal-area asymmetric kites whose off-center centroids bias patch friction.
    let score_floor = max_score * AREA_TIE_RATIO;
    let mut best_score = 0.;
    let mut best_diag = first;
    let mut best_l = first;
    let mut best_h = first;
    let mut best_quad = false;
    let mut best_span = -1.;
    let mut best_length = 0.;
    for i in 0..unique {
        if i == first {
            continue;
        }
        let dx = projected(i);
        let side = normal.cross(dx);
        let (mut lo, mut hi) = (0., 0.);
        let (mut l_ext, mut h_ext) = (first, first);
        for j in 0..unique {
            if i == j || j == first {
                continue;
            }
            let signed = side.dot(projected(j));
            if signed < lo {
                lo = signed;
                l_ext = j;
            }
            if signed > hi {
                hi = signed;
                h_ext = j;
            }
        }
        if hi - lo < score_floor {
            continue;
        }
        let lo_bound = lo * AREA_TIE_RATIO;
        let hi_bound = hi * AREA_TIE_RATIO;
        let (mut l_lo, mut l_hi) = ((first, 0.), (first, 0.));
        let (mut l_min_proj, mut l_max_proj) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut h_lo, mut h_hi) = ((first, 0.), (first, 0.));
        let (mut h_min_proj, mut h_max_proj) = (f64::INFINITY, f64::NEG_INFINITY);
        for j in 0..unique {
            if i == j || j == first {
                continue;
            }
            let dp = projected(j);
            let signed = side.dot(dp);
            if lo < 0. && signed < 0. && signed <= lo_bound {
                let proj = dx.dot(dp);
                if proj < l_min_proj {
                    l_min_proj = proj;
                    l_lo = (j, signed);
                }
                if proj > l_max_proj {
                    l_max_proj = proj;
                    l_hi = (j, signed);
                }
            }
            if hi > 0. && signed > 0. && signed >= hi_bound {
                let proj = dx.dot(dp);
                if proj < h_min_proj {
                    h_min_proj = proj;
                    h_lo = (j, signed);
                }
                if proj > h_max_proj {
                    h_max_proj = proj;
                    h_hi = (j, signed);
                }
            }
        }
        // A true peak can project between both ends of a nearly flat side.
        // Rank each pair by its own span and area, including the exact extrema.
        let l_cands = [(l_ext, lo), l_lo, l_hi];
        let h_cands = [(h_ext, hi), h_lo, h_hi];
        let (mut l, mut h) = (l_ext, h_ext);
        let mut score = hi - lo;
        let mut best_cross = -1.;
        for (li, &(cl, low)) in l_cands.iter().enumerate() {
            if l_cands[..li].iter().any(|&(id, _)| id == cl) {
                continue;
            }
            let pl = wide(pts[cl].point);
            for (hi_idx, &(ch, high)) in h_cands.iter().enumerate() {
                let actual_score = high - low;
                if actual_score < score_floor || h_cands[..hi_idx].iter().any(|&(id, _)| id == ch) {
                    continue;
                }
                let cross = tangent(wide(pts[ch].point) - pl).length_squared();
                if cross > best_cross || (cross == best_cross && actual_score > score) {
                    best_cross = cross;
                    score = actual_score;
                    l = cl;
                    h = ch;
                }
            }
        }
        let diag_sq = dx.length_squared();
        let span = diag_sq + best_cross;
        let is_quad = l != first && h != first;
        let better = best_diag == first
            || (is_quad && !best_quad)
            || (is_quad == best_quad
                && (span > best_span
                    || (span == best_span
                        && (score > best_score
                            || (score == best_score && diag_sq > best_length)))));
        if better {
            best_score = score;
            best_diag = i;
            best_l = l;
            best_h = h;
            best_quad = is_quad;
            best_span = span;
            best_length = diag_sq;
        }
    }
    let mut out = [pts[first]; 4];
    let mut kept = 1;
    if best_l != first {
        out[kept] = pts[best_l];
        kept += 1;
    }
    out[kept] = pts[best_diag];
    kept += 1;
    if best_h != first {
        out[kept] = pts[best_h];
        kept += 1;
    }
    pts[..kept].copy_from_slice(&out[..kept]);
    kept
}

fn reduce_collinear_points(
    pts: &mut [ManifoldPoint3d],
    first: usize,
    start: baryx_foundation::math::DVec3,
    dir: baryx_foundation::math::DVec3,
) -> usize {
    let mut lo_i = first;
    let mut hi_i = first;
    let mut lo_t = 0.;
    let mut hi_t = 0.;
    for (i, q) in pts.iter().enumerate() {
        let t = (wide(q.point) - start).dot(dir);
        if t < lo_t {
            lo_t = t;
            lo_i = i;
        }
        if t > hi_t {
            hi_t = t;
            hi_i = i;
        }
    }
    if lo_i == hi_i {
        pts[0] = pts[first];
        return 1;
    }
    if first != lo_i
        && first != hi_i
        && pts[first].separation < min_f32(pts[lo_i].separation, pts[hi_i].separation) - LINEAR_SLOP
    {
        let triple = [pts[lo_i], pts[first], pts[hi_i]];
        pts[..3].copy_from_slice(&triple);
        return 3;
    }
    let ends = [pts[lo_i], pts[hi_i]];
    pts[..2].copy_from_slice(&ends);
    2
}
