use super::types::{ShapeCastHit3d, ShapeCastStatus, cmp_cast_hit_3d};
use crate::precision::{narrow, sqrt, wide};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec3, Vec3, abs_f32, max_f64, narrow_down_f32, narrow_up_f32};

/// Velocity half-space: dot(normal, velocity) >= offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintPlane3d {
    /// Outward direction. Need not have unit length.
    pub normal: Vec3,
    /// Minimum normal speed times normal length, zero for a fixed wall.
    pub offset: f32,
}
impl ConstraintPlane3d {
    /// Stationary plane.
    pub fn fixed(normal: Vec3) -> Self {
        Self { normal, offset: 0. }
    }
}
/// Euclidean projection onto the feasible velocity region with absolute per-axis
/// speed caps. Enumerates independent active sets, including the cap planes, so
/// a later slide cannot reintroduce motion into an earlier wall. Infeasible
/// systems and invalid inputs stop the body. Use finite caps.
pub fn solve_planes_3d(planes: &[ConstraintPlane3d], velocity: Vec3, max_velocity: Vec3) -> Vec3 {
    if !velocity.is_finite()
        || !max_velocity.is_finite()
        || planes.iter().any(|p| {
            !p.normal.is_finite()
                || !p.offset.is_finite()
                || (p.normal == Vec3::ZERO && p.offset > 0.)
        })
    {
        return Vec3::ZERO;
    }
    // Skip dummy `+-f32::MAX` cap planes so uncapped solves avoid 6.5x wasted O(N^3) work.
    const UNBOUNDED_CAP: f32 = f32::MAX * 0.5;
    // Use the same sentinel for enumeration, rounding and feasibility.
    let bound = |v: f32| {
        if v.abs() < UNBOUNDED_CAP {
            v.abs()
        } else {
            f32::MAX
        }
    };
    let cap = Vec3::new(
        bound(max_velocity.x),
        bound(max_velocity.y),
        bound(max_velocity.z),
    );
    let mut stack_buf = [(DVec3::ZERO, 0.0_f64); 64];
    let mut heap_buf: Vec<(DVec3, f64)> = Vec::new();
    let mut stack_len = 0usize;
    let mut push_plane = |normal: Vec3, offset: f32| {
        let n = wide(normal);
        let scale = max_f64(n.x.abs(), max_f64(n.y.abs(), n.z.abs()));
        if scale <= 0.0 {
            return;
        }
        let item = ((n * (1.0 / scale)), offset as f64 / scale);
        if heap_buf.is_empty() && stack_len < stack_buf.len() {
            stack_buf[stack_len] = item;
            stack_len += 1;
        } else {
            if heap_buf.is_empty() {
                heap_buf.extend_from_slice(&stack_buf[..stack_len]);
            }
            heap_buf.push(item);
        }
    };
    for &p in planes {
        push_plane(p.normal, p.offset);
    }
    for (n, c) in [(Vec3::X, cap.x), (Vec3::Y, cap.y), (Vec3::Z, cap.z)] {
        if c < UNBOUNDED_CAP {
            push_plane(n, -c);
            push_plane(-n, -c);
        }
    }
    let all: &[(DVec3, f64)] = if heap_buf.is_empty() {
        &stack_buf[..stack_len]
    } else {
        &heap_buf
    };
    let input = wide(velocity);
    if all.iter().all(|&(n, o)| n.dot(input) >= o) {
        return velocity.min(cap).max(-cap).flush_subnormal();
    }
    let mut best = DVec3::ZERO;
    let mut cost = f64::INFINITY;
    let mut consider = |mut v: DVec3| {
        if !v.is_finite() {
            return;
        }
        // Allow only dot-product roundoff, repair in wide precision (up to 2 passes),
        // then strictly re-verify every earlier constraint so nudging cannot violate one.
        for _pass in 0..2 {
            let mut repaired = false;
            for &(n, o) in all {
                let deficit = o - n.dot(v);
                if deficit > 0.0 {
                    let magnitude =
                        o.abs() + (n.x * v.x).abs() + (n.y * v.y).abs() + (n.z * v.z).abs();
                    if deficit > 32.0 * f64::EPSILON * magnitude {
                        return;
                    }
                    v += n * (deficit / n.length_squared());
                    repaired = true;
                }
            }
            if !repaired {
                break;
            }
        }
        for &(n, o) in all {
            let deficit = o - n.dot(v);
            let magnitude = o.abs() + (n.x * v.x).abs() + (n.y * v.y).abs() + (n.z * v.z).abs();
            if deficit > 32.0 * f64::EPSILON * magnitude {
                return;
            }
        }
        let d = (v - input).length_squared();
        if d < cost {
            best = v;
            cost = d;
        }
    };
    for (i, &(n, h)) in all.iter().enumerate() {
        // Build the tangent component directly to avoid cancellation near rest.
        let tangent = n.cross(input.cross(n));
        consider((tangent + (n * h)) * (1.0 / n.length_squared()));
        for (j, &(m, k)) in all[..i].iter().enumerate() {
            let line = n.cross(m);
            let denom = line.length_squared();
            if denom == 0.0 {
                continue;
            }
            // The intersection line's point nearest zero, plus the free velocity along it.
            let rhs = (m.cross(line) * h) + (line.cross(n) * k);
            consider((rhs + (line * line.dot(input))) * (1.0 / denom));
            for &(l, r) in &all[..j] {
                let det = line.dot(l);
                if det != 0.0 {
                    consider((((m.cross(l) * h) + (l.cross(n) * k)) + (line * r)) * (1.0 / det));
                }
            }
        }
    }
    if !cost.is_finite() {
        return Vec3::ZERO;
    }
    // Nearest rounding can put a boundary solution just outside a wall.
    // Search the immediate f32 rounding cell, then small inward ULP nudges if needed.
    let feasible = |v: Vec3| {
        v.is_finite()
            && (cap.x >= UNBOUNDED_CAP || v.x.abs() <= cap.x)
            && (cap.y >= UNBOUNDED_CAP || v.y.abs() <= cap.y)
            && (cap.z >= UNBOUNDED_CAP || v.z.abs() <= cap.z)
            && all.iter().all(|&(n, o)| n.dot(wide(v)) >= o)
    };
    let rounded = narrow(best).min(cap).max(-cap).flush_subnormal();
    if feasible(rounded) {
        return rounded;
    }
    let search_cell = |center: DVec3| -> Option<Vec3> {
        let ends = |x| [narrow_down_f32(x), narrow_up_f32(x)];
        let mut best_v = None;
        let mut error = f64::INFINITY;
        for x in ends(center.x) {
            for y in ends(center.y) {
                for z in ends(center.z) {
                    let v = Vec3::new(x, y, z).flush_subnormal();
                    let diff = (wide(v) - best).length_squared();
                    if diff < error && feasible(v) {
                        best_v = Some(v);
                        error = diff;
                    }
                }
            }
        }
        best_v
    };
    if let Some(v) = search_cell(best) {
        return v;
    }
    // Nudge slightly inward along violated constraint normals in increasing f32 ULP steps.
    let ulp = max_f64(
        1.0e-7,
        max_f64(best.x.abs(), max_f64(best.y.abs(), best.z.abs())) * f32::EPSILON as f64,
    );
    let mut probe = best;
    for step in [1.0, 2.0, 4.0, 8.0] {
        let mut push = DVec3::ZERO;
        for &(n, o) in all {
            if n.dot(probe) < o + step * ulp {
                push += n * (1.0 / sqrt(n.length_squared()));
            }
        }
        let plen = sqrt(push.length_squared());
        if plen > 0.0 {
            probe = best + (push * (step * ulp / plen));
            if let Some(v) = search_cell(probe) {
                return v;
            }
        }
    }
    if feasible(Vec3::ZERO) {
        Vec3::ZERO
    } else {
        rounded
    }
}
/// Moving-query scratch. Retain across all target bodies and flush once. The caller
/// identifies supporting face hits and candidate edge/vertex hits explicitly.
/// Assign each hit its stable target_id before collecting across bodies.
/// Welding requires equal material and layer, a nearby coplanar witness and an
/// oblique normal in the face's outward hemisphere. Vertical steps survive.
#[derive(Default, Debug)]
pub struct InternalEdgeRemovingCollector3d {
    faces: Vec<(ShapeCastHit3d, u16, u32)>,
    edges: Vec<(ShapeCastHit3d, u16, u32)>,
}
impl InternalEdgeRemovingCollector3d {
    /// Test an edge against a supporting face with compatible material and layer.
    pub fn hides(
        face: ShapeCastHit3d,
        edge: ShapeCastHit3d,
        radius: f32,
        compatible: bool,
    ) -> bool {
        let delta = edge.witness_target - face.witness_target;
        let n = face.surface_normal;
        let cos = n.dot(edge.contact_normal);
        // A buried edge leans back into the supporting patch. A normal
        // pointing away from it can be a genuine outside corner.
        let tangent = edge.contact_normal - n * cos;
        let dt = edge.fraction - face.fraction;
        // A linear slide into a coplanar seam may reach the edge later.
        // Extrapolate the same support and require it to remain on this patch.
        let supported = dt == 0.
            || (dt > 0.
                && face.translation == edge.translation
                && face.translation.is_some_and(|d| {
                    let shift = d * dt;
                    let centers = edge.witness_query - face.witness_query
                        + (edge.contact_normal - face.contact_normal) * radius;
                    shift.dot(n) <= 0.
                        && shift.length_squared() <= radius * radius
                        && (centers - shift).length_squared() <= 1.0e-8
                }));
        compatible
            && radius.is_finite()
            && radius >= 0.
            && supported
            && abs_f32(delta.dot(n)) <= 1.0e-4
            && delta.length_squared() <= radius * radius
            && cos > 1.0e-5
            && tangent.length_squared() > 1.0e-12
            && tangent.dot(delta) <= 1.0e-6
            && !matches!(
                face.status,
                ShapeCastStatus::IterationCap | ShapeCastStatus::Separating
            )
            && edge.status != ShapeCastStatus::IterationCap
    }
    /// Empty moving-body collector.
    pub fn new() -> Self {
        Self::default()
    }
    /// Record a supporting face, regardless of which body provided it.
    pub fn add_face(&mut self, hit: ShapeCastHit3d, material: u16, layer: u32) {
        self.faces.push((hit, material, layer))
    }
    /// Defer an edge or vertex until all adjacent faces have been visited.
    pub fn add_edge(&mut self, hit: ShapeCastHit3d, material: u16, layer: u32) {
        self.edges.push((hit, material, layer))
    }
    /// Replace output with surviving hits. Radius bounds the tangential extent of
    /// a supporting patch. The normal tolerance is 0.1 mm. Reuses all scratch.
    pub fn flush(&mut self, radius: f32, out: &mut Vec<ShapeCastHit3d>) {
        out.clear();
        self.drain_with(radius, |hit| out.push(hit));
        out.sort_unstable_by(cmp_cast_hit_3d);
    }
    /// Discard an unfinished batch while retaining capacity.
    pub fn clear(&mut self) {
        self.faces.clear();
        self.edges.clear();
    }
    /// Visit surviving samples before sorting, allowing a world to lift their coordinates.
    pub fn drain_with(&mut self, radius: f32, mut emit: impl FnMut(ShapeCastHit3d)) {
        for (edge, mat, layer) in self.edges.drain(..) {
            let hidden = self
                .faces
                .iter()
                .any(|&(face, m, l)| Self::hides(face, edge, radius, mat == m && layer == l));
            if !hidden {
                emit(edge)
            }
        }
        for (hit, _, _) in self.faces.drain(..) {
            emit(hit)
        }
    }
}
