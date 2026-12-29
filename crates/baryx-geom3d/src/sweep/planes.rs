use super::types::{ShapeCastHit3d, ShapeCastStatus, cmp_cast_hit_3d};
use crate::precision::{narrow, wide};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec3, Vec3, abs_f32, narrow_down_f32, narrow_up_f32};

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
const UNBOUNDED_CAP: f32 = f32::MAX * 0.5;

// A violated half-space forces the new minimum onto its boundary. Repeat
// on that plane and clip each intersection line against the earlier rows.
fn project(input: DVec3, rows: impl Iterator<Item = (DVec3, f64)> + Clone) -> Option<DVec3> {
    let mut v = input;
    for (i, (n, h)) in rows.clone().enumerate() {
        if n.dot(v) >= h - 32. * f64::EPSILON * (n.abs().dot(v.abs()) + h.abs()) {
            continue;
        }
        v = input + n * ((h - n.dot(input)) / n.length_squared());
        for (j, (m, k)) in rows.clone().take(i).enumerate() {
            if m.dot(v) >= k - 32. * f64::EPSILON * (m.abs().dot(v.abs()) + k.abs()) {
                continue;
            }
            let line = n.cross(m);
            let len2 = line.length_squared();
            if len2 == 0. {
                continue;
            }
            let origin = (m * h - n * k).cross(line) / len2;
            let mut t = line.dot(input - origin) / len2;
            for (q, b) in rows.clone().take(j) {
                let rate = q.dot(line);
                if rate.abs() > 32. * f64::EPSILON * q.abs().dot(line.abs()) {
                    let bound = (b - q.dot(origin)) / rate;
                    if (rate > 0. && t < bound) || (rate < 0. && t > bound) {
                        t = bound;
                    }
                }
            }
            v = origin + line * t;
        }
    }
    v.is_finite().then_some(v)
}
/// Closest velocity satisfying all walls and absolute per-axis speed caps.
/// Invalid inputs or absence of a feasible rounded solution stop the body.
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
    let input = wide(velocity);
    let caps = [(DVec3::X, cap.x), (DVec3::Y, cap.y), (DVec3::Z, cap.z)]
        .into_iter()
        .filter(|&(_, c)| c < UNBOUNDED_CAP)
        .flat_map(|(n, c)| [(n, -f64::from(c)), (-n, -f64::from(c))]);
    let solve = |margin: DVec3| {
        project(
            input,
            planes
                .iter()
                .map(|p| {
                    let n = wide(p.normal);
                    (n, f64::from(p.offset) + n.abs().dot(margin))
                })
                .chain(caps.clone()),
        )
    };
    let Some(best) = solve(DVec3::ZERO) else {
        return Vec3::ZERO;
    };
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
        return v;
    }
    // Reserve componentwise f32 roundoff in each offset. Reprojection
    // amplifies clearance by the reciprocal opening angle of narrow wedges.
    for step in [0.25, 0.5, 1., 2., 4., 8.] {
        let margin = best.abs() * (step * f64::from(f32::EPSILON));
        if let Some(v) = solve(margin).and_then(search_cell) {
            return v;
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

        let mut repeated = [walls[0]; 65];
        repeated[..3].copy_from_slice(&walls);
        check_projection(1, &repeated, input, cap, Vec3::splat(1.));

        // z - y >= 1 accepts both the iterate and the two-wall optimum.
        // The third wall also forces z >= 2.
        let fourth = ConstraintPlane3d {
            normal: Vec3::Z - Vec3::Y,
            offset: 1.,
        };
        let extended = [walls[0], walls[1], walls[2], fourth];
        check_projection(2, &extended, input, cap, Vec3::new(1., 1., 2.));
        repeated[..4].copy_from_slice(&extended);
        assert_eq!(
            solve_planes_3d(&repeated, input, cap),
            Vec3::new(1., 1., 2.)
        );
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
    fn duplicate_walls_preserve_the_strictest_constraint() {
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

    #[test]
    fn distant_walls_preserve_an_acute_slide() {
        let mut walls = [ConstraintPlane3d {
            normal: Vec3::Z,
            offset: -100.,
        }; 65];
        for (i, p) in walls.iter_mut().enumerate().skip(2) {
            p.normal.x = i as f32 / 65.;
        }
        walls[0] = ConstraintPlane3d::fixed(Vec3::X + Vec3::Y * 1e-4);
        walls[1] = ConstraintPlane3d::fixed(-Vec3::X + Vec3::Y * 1e-4);
        assert_eq!(
            solve_planes_3d(&walls, Vec3::Z - Vec3::Y, Vec3::splat(10.)),
            Vec3::Z
        );
        rotated_wedges(200, |trial, q, _, _| {
            for (i, sign) in [1., -1.].into_iter().enumerate() {
                walls[i].normal = q.rotate(Vec3::X * sign + Vec3::Y * 1e-4);
            }
            let v = solve_planes_3d(&walls, q.rotate(Vec3::Z - Vec3::Y), Vec3::splat(10.));
            assert!((v - q.rotate(Vec3::Z)).length() < 0.01, "{trial} {v:?}");
            assert!(
                walls.iter().all(|p| p.normal.dot(v) >= p.offset
                    && wide(p.normal).dot(wide(v)) >= p.offset as f64)
            );
        });
    }
}
