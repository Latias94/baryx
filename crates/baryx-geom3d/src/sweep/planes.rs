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
// Polish only the current dual support. Nearly opposing walls can take billions
// of scalar steps. Certify the direct solution by its multipliers and feasibility.
fn polish(input: DVec3, active: &[(DVec3, f64)]) -> Option<DVec3> {
    match *active {
        [(n, h)] => Some((n.cross(input.cross(n)) + n * h) * (1. / n.length_squared())),
        [(n, h), (m, k)] => {
            let line = n.cross(m);
            let denom = line.length_squared();
            if denom == 0. {
                return None;
            }
            let a = m.cross(line);
            let b = line.cross(n);
            let v = (a * h + b * k + line * line.dot(input)) * (1. / denom);
            let d = v - input;
            (d.dot(a) >= 0. && d.dot(b) >= 0.).then_some(v)
        }
        [(n, h), (m, k), (l, r)] => {
            let a = m.cross(l);
            let b = l.cross(n);
            let c = n.cross(m);
            let det = c.dot(l);
            if det == 0. {
                return None;
            }
            let v = (a * h + b * k + c * r) * (1. / det);
            let d = v - input;
            ([a, b, c].iter().all(|&u| d.dot(u) * det >= 0.)).then_some(v)
        }
        _ => None,
    }
}

/// Bounded half-space projection with absolute per-axis velocity caps. Up to
/// 64 walls retain dual impulses. Larger sets use cyclic primal projection.
/// Invalid inputs or failure to find a feasible velocity stop the body.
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
    const UNBOUNDED_CAP: f32 = f32::MAX * 0.5;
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
    let input = wide(velocity);
    let dual = planes.len() <= 64;
    let mut pushes = [0.0_f64; 64];
    let mut slide_inward = None;
    let mut box_push = DVec3::ZERO;
    let mut best = input;
    let walls = || planes.iter().map(|p| (wide(p.normal), f64::from(p.offset)));
    let within = |v: DVec3| {
        v.x.abs() <= cap.x as f64 && v.y.abs() <= cap.y as f64 && v.z.abs() <= cap.z as f64
    };
    for _ in 0..96 {
        let before = best;
        let mut changed = false;
        let mut active = [(DVec3::ZERO, 0.); 3];
        let mut count = 0;
        let mut record = |n: DVec3, h: f64| {
            // Parallel constraints of the same sense contribute only their
            // tightest bound. Keep opposite walls distinct, even in a thin wedge.
            for (m, k) in active.iter_mut().take(count) {
                let dot = n.dot(*m);
                if dot > 0. && n.cross(*m) == DVec3::ZERO {
                    if h * m.length_squared() > *k * dot {
                        (*m, *k) = (n, h);
                    }
                    return;
                }
            }
            if let Some(slot) = active.get_mut(count) {
                *slot = (n, h);
            }
            count += 1;
        };
        for (i, (n, h)) in walls().enumerate() {
            let norm2 = n.length_squared();
            if norm2 == 0. {
                continue;
            }
            let old = if dual { pushes[i] } else { 0. };
            let next = max_f64(0., old + (h - n.dot(best)) / norm2);
            changed |= next != old;
            if dual {
                pushes[i] = next;
            }
            if next > 0. {
                record(n, h);
            }
            best += n * (next - old);
        }
        // The box is one Dykstra set with three signed corrections.
        let free = best - box_push;
        let clamp = |x: f64, c: f32| {
            if c >= UNBOUNDED_CAP {
                x
            } else {
                baryx_foundation::math::clamp_f64(x, -f64::from(c), f64::from(c))
            }
        };
        best = DVec3::new(
            clamp(free.x, cap.x),
            clamp(free.y, cap.y),
            clamp(free.z, cap.z),
        );
        if !best.is_finite() {
            return Vec3::ZERO;
        }
        if dual {
            box_push = best - free;
            for (axis, push, c) in [
                (Vec3::X, box_push.x, cap.x),
                (Vec3::Y, box_push.y, cap.y),
                (Vec3::Z, box_push.z, cap.z),
            ] {
                if push != 0. {
                    record(wide(axis) * push.signum(), -f64::from(c));
                }
            }
            if count <= 3
                && let Some(v) = polish(input, &active[..count])
                && within(v)
                && walls().all(|(n, h)| {
                    // Only the analytic f64 candidate gets roundoff slack.
                    // The returned velocity passes both exact checks below.
                    let scale = h.abs() + (n.x * v.x).abs() + (n.y * v.y).abs() + (n.z * v.z).abs();
                    n.dot(v) - h >= -16. * f64::EPSILON * scale
                })
            {
                if let [(n, _), (m, _)] = active[..count] {
                    slide_inward =
                        Some((n.normalize_or_zero() + m.normalize_or_zero()).normalize_or_zero());
                }
                best = v;
                break;
            }
        }
        if before == best && !changed {
            break;
        }
    }
    // Nearest rounding can put a boundary solution just outside a wall.
    // Search the immediate f32 rounding cell, then small inward ULP nudges if needed.
    let feasible = |v: Vec3| {
        v.is_finite()
            && (cap.x >= UNBOUNDED_CAP || v.x.abs() <= cap.x)
            && (cap.y >= UNBOUNDED_CAP || v.y.abs() <= cap.y)
            && (cap.z >= UNBOUNDED_CAP || v.z.abs() <= cap.z)
            && planes.iter().all(|p| {
                wide(p.normal).dot(wide(v)) >= p.offset as f64 && p.normal.dot(v) >= p.offset
            })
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
    // In a narrow wedge the rounding cell may be wider than the gap.
    // Walk the bisector of the two distinct walls, independent of duplicates.
    if let Some(dir) = slide_inward {
        for step in [1., 2., 4., 8., 16., 32., 64., 128., 256., 512., 1024.] {
            if let Some(v) = search_cell(best + dir * (step * ulp)) {
                return v;
            }
        }
    }
    let mut probe = best;
    for step in [1.0, 2.0, 4.0, 8.0] {
        let mut push = DVec3::ZERO;
        for (n, o) in walls() {
            let len = sqrt(n.length_squared());
            if len > 0. && n.dot(probe) < o + step * ulp * len {
                push += n * (1.0 / len);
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
    Vec3::ZERO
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

#[test]
fn rotated_acute_wedges_slide_with_duplicate_parallel_walls() {
    use baryx_foundation::math::Quat;
    let mut seed = 41u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as f32 / u32::MAX as f32
    };
    for trial in 0..1000 {
        let axis = Vec3::new(random() - 0.5, random() - 0.5, random() - 0.5).normalize_or_zero();
        let q = Quat::from_axis_angle(axis, random() * core::f32::consts::TAU);
        let slope = 0.002 + 0.05 * random();
        let n = q.rotate(Vec3::X + Vec3::Y * slope);
        let m = q.rotate(-Vec3::X + Vec3::Y * slope);
        let planes = [n, m, n * 2., m, n].map(ConstraintPlane3d::fixed);
        let input = q.rotate(Vec3::Z - Vec3::Y);
        for walls in [&planes[..2], &planes[..]] {
            let v = solve_planes_3d(walls, input, Vec3::splat(10.));
            assert!(
                (v - q.rotate(Vec3::Z)).length() < 0.001,
                "trial {trial}: {v:?}"
            );
            for p in walls {
                assert!(
                    p.normal.dot(v) >= p.offset
                        && wide(p.normal).dot(wide(v)) >= f64::from(p.offset)
                );
            }
        }
    }
}
