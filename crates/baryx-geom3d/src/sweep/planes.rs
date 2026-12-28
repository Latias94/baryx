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
// Nearly opposing walls can take billions of scalar steps. Certify the
// direct solution by its multipliers and feasibility.
fn polish(input: DVec3, active: &[(DVec3, f64)]) -> Option<DVec3> {
    match *active {
        [(n, h)] => (n.dot(input) <= h)
            .then(|| (n.cross(input.cross(n)) + n * h) * (1. / n.length_squared())),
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

// Compare squared sines independently of normal scale. A zero threshold
// keeps every tilt: products of widened f32 components are exact in f64.
fn insert_wall(walls: &mut [(DVec3, f64)], count: &mut usize, n: DVec3, h: f64, sin_sq: f64) {
    let nn = n.length_squared();
    if nn == 0. || *count > walls.len() {
        return;
    }
    for (m, k) in &mut walls[..*count] {
        let mm = m.length_squared();
        if n.dot(*m) > 0. && n.cross(*m).length_squared() <= sin_sq * nn * mm {
            if h * sqrt(mm) > *k * sqrt(nn) {
                (*m, *k) = (n, h);
            }
            return;
        }
    }
    if let Some(slot) = walls.get_mut(*count) {
        *slot = (n, h);
    }
    *count += 1;
}

// Equal positive normal speeds give the bisector for two unit rows. For
// three rows use the adjugate of U times [1, 1, 1], retaining only det's
// sign because the final direction is normalized. Box faces are rows too.
fn inward_direction(active: &[(DVec3, f64)]) -> Option<DVec3> {
    let [(n, _), (m, _), rest @ ..] = active else {
        return None;
    };
    let unit = |v: DVec3| v / sqrt(v.length_squared());
    let (a, b) = (unit(*n), unit(*m));
    let mut dir = a + b;
    if let [(l, _)] = rest {
        let c = unit(*l);
        let ab = a.cross(b);
        let det = ab.dot(c);
        dir = if det == 0. {
            dir + c
        } else {
            (ab + b.cross(c) + c.cross(a)) * det.signum()
        };
    }
    (dir.length_squared() > 0.).then(|| unit(dir))
}

const UNBOUNDED_CAP: f32 = f32::MAX * 0.5;

// In three dimensions at most three independent rows are needed to express
// the optimal correction. Include both sides of each cap: the slow primal
// iterate may not yet have reached the face that clips the optimum.
fn polish_subsets(
    input: DVec3,
    planes: &[ConstraintPlane3d],
    cap: Vec3,
    active: impl Iterator<Item = (DVec3, f64)>,
) -> Option<(DVec3, Option<DVec3>)> {
    let mut rows = [(DVec3::ZERO, 0.); 64 + 6];
    let mut len = 0;
    for row in active {
        rows[len] = row;
        len += 1;
    }
    for (axis, c) in [(DVec3::X, cap.x), (DVec3::Y, cap.y), (DVec3::Z, cap.z)] {
        if c < UNBOUNDED_CAP {
            rows[len] = (axis, -f64::from(c));
            rows[len + 1] = (-axis, -f64::from(c));
            len += 2;
        }
    }
    let mut closest = None;
    let mut distance = f64::INFINITY;
    let mut consider = |subset: &[(DVec3, f64)]| {
        let Some(v) = polish(input, subset) else {
            return;
        };
        let d = (v - input).length_squared();
        let original = planes.iter().map(|p| (wide(p.normal), f64::from(p.offset)));
        if d < distance && feasible_projection(v, original, cap) {
            distance = d;
            closest = Some((v, inward_direction(subset)));
        }
    };
    let rows = &rows[..len];
    for (i, &a) in rows.iter().enumerate() {
        consider(&[a]);
        for (j, &b) in rows.iter().enumerate().skip(i + 1) {
            consider(&[a, b]);
            for &c in &rows[j + 1..] {
                consider(&[a, b, c]);
            }
        }
    }
    closest
}

fn within_cap(v: DVec3, cap: Vec3) -> bool {
    let inside = |x: f64, c: f32| x.abs() <= f64::from(c) * (1. + 16. * f64::EPSILON);
    inside(v.x, cap.x) && inside(v.y, cap.y) && inside(v.z, cap.z)
}

// Only the analytic f64 candidate gets roundoff slack. The returned f32
// velocity must pass both exact feasibility checks below.
fn feasible_projection(v: DVec3, mut walls: impl Iterator<Item = (DVec3, f64)>, cap: Vec3) -> bool {
    within_cap(v, cap)
        && walls.all(|(n, h)| {
            let scale = h.abs() + (n.x * v.x).abs() + (n.y * v.y).abs() + (n.z * v.z).abs();
            n.dot(v) - h >= -16. * f64::EPSILON * scale
        })
}

/// Bounded half-space projection with absolute per-axis velocity caps. Up to
/// 64 distinct directions retain dual impulses. Larger sets use cyclic primal projection.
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
    // The reduced solve stabilizes nearly duplicate rows. A tiny tilt can
    // still constrain tangential motion, so retry with exact collinearity
    // if no rounded candidate satisfies every original half-space.
    let input = wide(velocity);
    project_planes(planes, input, cap, 1e-12)
        .or_else(|| project_planes(planes, input, cap, 0.))
        .unwrap_or(Vec3::ZERO)
}

fn project_planes(
    planes: &[ConstraintPlane3d],
    input: DVec3,
    cap: Vec3,
    sin_sq: f64,
) -> Option<Vec3> {
    // Count distinct directions before choosing the bounded dual solver.
    // Keep the original planes for the exact f32 and f64 feasibility tests.
    let mut distinct = [(DVec3::ZERO, 0.); 64];
    let mut len = 0;
    for p in planes {
        insert_wall(
            &mut distinct,
            &mut len,
            wide(p.normal),
            f64::from(p.offset),
            sin_sq,
        );
        if len > distinct.len() {
            break;
        }
    }
    let dual = len <= distinct.len();
    let mut pushes = [0.0_f64; 64];
    let mut slide_inward = None;
    let mut box_push = DVec3::ZERO;
    let mut best = input;
    let walls = || {
        (0..if dual { len } else { planes.len() }).map(|i| {
            if dual {
                distinct[i]
            } else {
                (wide(planes[i].normal), f64::from(planes[i].offset))
            }
        })
    };
    let mut retry_subsets = false;
    let mut rejected = None;
    for _ in 0..96 {
        let before = best;
        let mut changed = false;
        let mut active = [(DVec3::ZERO, 0.); 3];
        let mut count = 0;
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
                insert_wall(&mut active, &mut count, n, h, sin_sq);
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
            return None;
        }
        if dual {
            box_push = best - free;
            for (axis, push, c) in [
                (Vec3::X, box_push.x, cap.x),
                (Vec3::Y, box_push.y, cap.y),
                (Vec3::Z, box_push.z, cap.z),
            ] {
                if push != 0. {
                    insert_wall(
                        &mut active,
                        &mut count,
                        wide(axis) * push.signum(),
                        -f64::from(c),
                        sin_sq,
                    );
                }
            }
            // The two-wall optimum may already cross a cap even when the
            // slowly converging primal iterate has not reached it yet.
            let mut candidate = active.get(..count).and_then(|rows| polish(input, rows));
            if count == 2
                && let Some(v) = candidate
                && !within_cap(v, cap)
            {
                for (axis, x, c) in [
                    (Vec3::X, v.x, cap.x),
                    (Vec3::Y, v.y, cap.y),
                    (Vec3::Z, v.z, cap.z),
                ] {
                    if x.abs() > f64::from(c) {
                        active[2] = (wide(axis) * -x.signum(), -f64::from(c));
                        candidate = polish(input, &active);
                        if candidate.is_some_and(|v| within_cap(v, cap)) {
                            count = 3;
                            break;
                        }
                    }
                }
            }
            if let Some(v) = candidate
                && feasible_projection(v, walls(), cap)
            {
                slide_inward = inward_direction(&active[..count]);
                best = v;
                retry_subsets = false;
                break;
            }
            rejected = candidate.or(rejected);
            retry_subsets = count >= 3;
        }
        if before == best && !changed {
            break;
        }
    }
    // An inactive wall can block the analytic solution long before the
    // slow primal iterate reaches it. Include both sets of violations.
    if dual && (retry_subsets || !feasible_projection(best, walls(), cap)) {
        let mut omitted = false;
        let active = walls().zip(pushes).filter_map(|((n, h), push)| {
            let include = push > 0. || n.dot(best) < h || rejected.is_some_and(|v| n.dot(v) < h);
            omitted |= !include;
            include.then_some((n, h))
        });
        let solution = polish_subsets(input, planes, cap, active).or_else(|| {
            // The distinct rows already keep the strictest parallel offset.
            // Bound the exhaustive retry, including its original-plane checks.
            if omitted && planes.len() <= distinct.len() {
                polish_subsets(input, planes, cap, walls())
            } else {
                None
            }
        });
        if let Some((v, dir)) = solution {
            best = v;
            slide_inward = dir;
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
        return Some(rounded);
    }
    let search_cell = |center: DVec3| -> Option<Vec3> {
        let ends = |x| [narrow_down_f32(x), narrow_up_f32(x)];
        let mut best_v = None;
        let mut error = f64::INFINITY;
        for x in ends(center.x) {
            for y in ends(center.y) {
                for z in ends(center.z) {
                    let v = Vec3::new(x, y, z).min(cap).max(-cap).flush_subnormal();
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
        return Some(v);
    }
    // Nudge slightly inward along violated constraint normals in increasing f32 ULP steps.
    let ulp = max_f64(
        1.0e-7,
        max_f64(best.x.abs(), max_f64(best.y.abs(), best.z.abs())) * f32::EPSILON as f64,
    );
    // In a narrow wedge the rounding cell may be wider than the gap.
    // Increase the clearance of every active constraint simultaneously.
    if let Some(dir) = slide_inward {
        for step in [1., 2., 4., 8., 16., 32., 64., 128., 256., 512., 1024.] {
            if let Some(v) = search_cell(best + dir * (step * ulp)) {
                return Some(v);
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
                return Some(v);
            }
        }
    }
    None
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

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_foundation::math::Quat;

    fn rotated_wedges(trials: usize, mut check: impl FnMut(usize, Quat, Vec3, Vec3)) {
        let mut seed = 41u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32
        };
        for trial in 0..trials {
            let axis =
                Vec3::new(random() - 0.5, random() - 0.5, random() - 0.5).normalize_or_zero();
            let q = Quat::from_axis_angle(axis, random() * core::f32::consts::TAU);
            let slope = 0.002 + 0.05 * random();
            let n = q.rotate(Vec3::X + Vec3::Y * slope);
            let m = q.rotate(-Vec3::X + Vec3::Y * slope);
            check(trial, q, n, m);
        }
    }

    fn check_projection(
        trial: usize,
        walls: &[ConstraintPlane3d],
        input: Vec3,
        cap: Vec3,
        target: Vec3,
    ) {
        let v = solve_planes_3d(walls, input, cap);
        assert!(
            (v - target).length() < 0.001,
            "trial {trial}: {v:?}, expected {target:?}"
        );
        assert!(v.x.abs() <= cap.x && v.y.abs() <= cap.y && v.z.abs() <= cap.z);
        for p in walls {
            assert!(
                p.normal.dot(v) >= p.offset && wide(p.normal).dot(wide(v)) >= f64::from(p.offset)
            );
        }
    }

    #[test]
    fn rotated_acute_wedges_slide_with_duplicate_parallel_walls() {
        rotated_wedges(1000, |trial, q, n, m| {
            let planes = [n, m, n * 2., m, n].map(ConstraintPlane3d::fixed);
            for walls in [&planes[..2], &planes[..]] {
                check_projection(
                    trial,
                    walls,
                    q.rotate(Vec3::Z - Vec3::Y),
                    Vec3::splat(10.),
                    q.rotate(Vec3::Z),
                );
            }
        });
    }

    #[test]
    fn rescaled_and_ulp_shifted_walls_preserve_the_wedge_slide() {
        rotated_wedges(200, |trial, q, n, m| {
            let shifted = Vec3::new(n.x.next_up(), n.y, n.z);
            for normals in [[n, m, n * 3., m * 3.], [n, m, shifted, m]] {
                check_projection(
                    trial,
                    &normals.map(ConstraintPlane3d::fixed),
                    q.rotate(Vec3::Z - Vec3::Y),
                    Vec3::splat(10.),
                    q.rotate(Vec3::Z),
                );
            }
        });
    }

    #[test]
    fn rotated_acute_corners_move_inside_all_three_walls() {
        rotated_wedges(200, |trial, q, n, m| {
            let target = q.rotate(Vec3::Z);
            let mut walls = [n, m, -target].map(ConstraintPlane3d::fixed);
            walls[2].offset = -1.;
            check_projection(
                trial,
                &walls,
                q.rotate(Vec3::Z * 2. - Vec3::Y),
                Vec3::splat(10.),
                target,
            );
        });
    }

    #[test]
    fn inactive_wall_blocks_the_two_wall_projection_without_losing_slide() {
        let eps = 1. / 1024.;
        let walls = [
            ConstraintPlane3d {
                normal: Vec3::X,
                offset: 1.,
            },
            ConstraintPlane3d {
                normal: Vec3::new(-1., eps, 0.),
                offset: -1.,
            },
            ConstraintPlane3d {
                normal: Vec3::new(-1., eps / 4., 0.),
                offset: -1. + eps / 4.,
            },
        ];
        let input = Vec3::new(0., -1., 1.);
        let cap = Vec3::splat(10.);
        check_projection(0, &walls, input, cap, Vec3::splat(1.));

        // Above the exhaustive retry limit, the rejected candidate alone
        // must bring the third wall into the reduced search.
        let mut repeated = [walls[0]; 65];
        repeated[..3].copy_from_slice(&walls);
        check_projection(1, &repeated, input, cap, Vec3::splat(1.));

        // z - y >= 1 accepts both the iterate and the two-wall optimum.
        // Only the full retry can see that the third wall also forces z >= 2.
        let fourth = ConstraintPlane3d {
            normal: Vec3::Z - Vec3::Y,
            offset: 1.,
        };
        let extended = [walls[0], walls[1], walls[2], fourth];
        check_projection(2, &extended, input, cap, Vec3::new(1., 1., 2.));
    }

    #[test]
    fn velocity_cap_is_the_third_active_wedge_plane() {
        rotated_wedges(200, |trial, q, n, m| {
            let target = q.rotate(Vec3::Z);
            let (cap, outward) =
                if target.x.abs() >= target.y.abs() && target.x.abs() >= target.z.abs() {
                    (
                        Vec3::new(target.x.abs(), 10., 10.),
                        Vec3::X * target.x.signum(),
                    )
                } else if target.y.abs() >= target.z.abs() {
                    (
                        Vec3::new(10., target.y.abs(), 10.),
                        Vec3::Y * target.y.signum(),
                    )
                } else {
                    (
                        Vec3::new(10., 10., target.z.abs()),
                        Vec3::Z * target.z.signum(),
                    )
                };
            let input = target - q.rotate(Vec3::Y) + outward * 0.25;
            check_projection(
                trial,
                &[n, m].map(ConstraintPlane3d::fixed),
                input,
                cap,
                target,
            );
        });
    }

    #[test]
    fn tilted_wall_constrains_motion_between_opposing_planes() {
        let planes = [
            ConstraintPlane3d {
                normal: Vec3::X,
                offset: 1.,
            },
            ConstraintPlane3d {
                normal: Vec3::new(1., 1. / 2_097_152., 0.),
                offset: 1.,
            },
            ConstraintPlane3d {
                normal: -Vec3::X,
                offset: -1.,
            },
        ];
        for x in [2., 0.] {
            let input = Vec3::new(x, -1., 1.);
            assert_eq!(
                solve_planes_3d(&planes, input, Vec3::splat(10.)),
                Vec3::new(1., 0., 1.)
            );
            assert_eq!(
                solve_planes_3d(&planes, input, Vec3::new(10., 10., 0.5)),
                Vec3::new(1., 0., 0.5)
            );
        }
    }

    #[test]
    fn duplicate_walls_do_not_exhaust_the_dual_solver_budget() {
        let n = Vec3::X + Vec3::Y * 0.002;
        let m = -Vec3::X + Vec3::Y * 0.002;
        let mut walls = [ConstraintPlane3d::fixed(n); 128];
        walls[127] = ConstraintPlane3d::fixed(m);
        check_projection(0, &walls, Vec3::Z - Vec3::Y, Vec3::splat(10.), Vec3::Z);

        // A later, shorter normal can impose the tighter speed despite its
        // smaller offset. Retain it even after the first 64 input rows.
        walls.fill(ConstraintPlane3d {
            normal: Vec3::Y * 4.,
            offset: 2.,
        });
        walls[100] = ConstraintPlane3d {
            normal: Vec3::Y,
            offset: 1.,
        };
        check_projection(1, &walls, Vec3::Z, Vec3::splat(10.), Vec3::Z + Vec3::Y);
    }
}
