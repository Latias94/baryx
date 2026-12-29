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
const MIN_NONFLUSHED: f32 = 1.0e-20;

// Randomized Seidel projection in 3D using a zero-alloc deterministic bijection.
// A violated half-space forces the minimum onto its boundary; each 1D intersection
// line explicitly tracks [t_lo, t_hi] and aborts immediately when infeasible.
fn project(input: DVec3, total: usize, row_at: impl Fn(usize) -> (DVec3, f64)) -> Option<DVec3> {
    use baryx_foundation::math::{DeterministicPermutation, clamp_f64, max_f64, min_f64};
    let mut v = input;
    let perm = DeterministicPermutation::new(total);
    for (step_i, idx_i) in perm.clone().enumerate() {
        let (n, h) = row_at(idx_i);
        let n2 = n.length_squared();
        if n2 == 0. {
            if h > 0. {
                return None;
            }
            continue;
        }
        if n.dot(v) >= h - 32. * f64::EPSILON * (n.abs().dot(v.abs()) + h.abs()) {
            continue;
        }
        v = input + n * ((h - n.dot(input)) / n2);
        for (step_j, idx_j) in perm.clone().take(step_i).enumerate() {
            let (m, k) = row_at(idx_j);
            let m2 = m.length_squared();
            if m2 == 0. {
                if k > 0. {
                    return None;
                }
                continue;
            }
            if m.dot(v) >= k - 32. * f64::EPSILON * (m.abs().dot(v.abs()) + k.abs()) {
                continue;
            }
            let line = n.cross(m);
            let len2 = line.length_squared();
            if len2 <= 1.0e-28 * n2 * m2 {
                // Parallel or anti-parallel planes: check strict opposite-normal infeasibility.
                let dot_nm = n.dot(m);
                let ratio = dot_nm / n2;
                let k_on_n = h * ratio;
                if dot_nm < 0. && k > k_on_n + 32. * f64::EPSILON * (k.abs() + k_on_n.abs()) {
                    return None;
                }
                continue;
            }
            let origin = (m * h - n * k).cross(line) / len2;
            let t_opt = line.dot(input - origin) / len2;
            let mut t_lo = f64::NEG_INFINITY;
            let mut t_hi = f64::INFINITY;
            for idx_r in perm.clone().take(step_j) {
                #[cfg(test)]
                tests::PLANE_STEPS_3D.with(|c| c.set(c.get() + 1));
                let (q, b) = row_at(idx_r);
                let rate = q.dot(line);
                let rhs = b - q.dot(origin);
                if rate.abs() <= 32. * f64::EPSILON * q.abs().dot(line.abs()) {
                    let ptol = 32. * f64::EPSILON * (q.abs().dot(origin.abs()) + b.abs());
                    if rhs > ptol {
                        return None;
                    }
                    continue;
                }
                let bound = rhs / rate;
                if rate > 0. {
                    t_lo = max_f64(t_lo, bound);
                } else {
                    t_hi = min_f64(t_hi, bound);
                }
                if t_lo > t_hi
                    && (!t_lo.is_finite()
                        || !t_hi.is_finite()
                        || t_lo - t_hi > 32. * f64::EPSILON * (t_lo.abs() + t_hi.abs() + 1.))
                {
                    return None;
                }
            }
            let t = if t_lo <= t_hi {
                clamp_f64(t_opt, t_lo, t_hi)
            } else {
                0.5 * (t_lo + t_hi)
            };
            v = origin + line * t;
            if !v.is_finite() {
                return None;
            }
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
    let mut cap_planes = [(DVec3::ZERO, 0.0f64); 6];
    let mut cap_count = 0usize;
    for (n, c) in [(DVec3::X, cap.x), (DVec3::Y, cap.y), (DVec3::Z, cap.z)] {
        if c < UNBOUNDED_CAP {
            cap_planes[cap_count] = (n, -f64::from(c));
            cap_planes[cap_count + 1] = (-n, -f64::from(c));
            cap_count += 2;
        }
    }
    let input = wide(velocity);
    let total = planes.len() + cap_count;
    let solve = |margin: DVec3| {
        project(input, total, |idx| {
            if idx < planes.len() {
                let p = planes[idx];
                let n = wide(p.normal);
                (n, f64::from(p.offset) + n.abs().dot(margin))
            } else {
                cap_planes[idx - planes.len()]
            }
        })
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
        let scale = baryx_foundation::math::max_f64(
            baryx_foundation::math::max_f64(center.x.abs(), center.y.abs()),
            center.z.abs(),
        );
        let zero_noise = 64. * f64::EPSILON * (scale + 1.);
        let ends = |x: f64| {
            let lo = narrow_down_f32(x);
            let hi = narrow_up_f32(x);
            let nonflushed = if x > 0. && hi < MIN_NONFLUSHED {
                MIN_NONFLUSHED
            } else if x < 0. && lo > -MIN_NONFLUSHED {
                -MIN_NONFLUSHED
            } else {
                hi
            };
            let snap_zero = if x.abs() <= zero_noise { 0. } else { lo };
            [lo, hi, nonflushed, snap_zero]
        };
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
    extern crate std;
    use super::*;
    std::thread_local! {
        pub(super) static PLANE_STEPS_3D: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }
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

    #[test]
    fn golden_spiral_cone_and_infeasible_early_exit_stay_linear_in_3d() {
        const N: usize = 600;
        let golden = 2.3999632f32;
        let mut planes = alloc::vec::Vec::with_capacity(N + 2);
        for i in 0..N {
            let theta = (i as f32) * golden;
            let (s, c) = baryx_foundation::math::sin_cos(theta);
            let tilt = 0.25 + 0.5 * (i as f32 / N as f32);
            let n = Vec3::new(c * tilt, 1.0, s * tilt).normalize_or_zero();
            planes.push(ConstraintPlane3d {
                normal: n,
                offset: -1.0,
            });
        }
        PLANE_STEPS_3D.set(0);
        let v = solve_planes_3d(&planes, Vec3::new(0.0, -5.0, 0.0), Vec3::splat(100.0));
        let steps_feasible = PLANE_STEPS_3D.get();
        assert!(v.is_finite());
        assert!(
            steps_feasible < 200_000,
            "3D Seidel degraded to cubic on {N} spiral planes: {steps_feasible} inner steps"
        );

        // Add contradicting half-spaces -> infeasible must abort immediately without 6 retries.
        planes.push(ConstraintPlane3d {
            normal: Vec3::Y,
            offset: 2.0,
        });
        planes.push(ConstraintPlane3d {
            normal: -Vec3::Y,
            offset: 2.0,
        });
        PLANE_STEPS_3D.set(0);
        assert_eq!(
            solve_planes_3d(&planes, Vec3::new(0.0, -5.0, 0.0), Vec3::splat(100.0)),
            Vec3::ZERO
        );
        assert!(
            PLANE_STEPS_3D.get() < 200_000,
            "infeasible 3D planes triggered retry amplification: {}",
            PLANE_STEPS_3D.get()
        );

        // Subnormal positive offset must not lock to zero under flush_subnormal.
        let sub_plane = [ConstraintPlane3d {
            normal: Vec3::Y,
            offset: 5e-21,
        }];
        let out = solve_planes_3d(&sub_plane, Vec3::ZERO, Vec3::splat(10.0));
        assert!(
            out.y >= 1e-20,
            "expected non-flushed positive y, got {out:?}"
        );
    }
}
