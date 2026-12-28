//! Deterministic f64 Quickhull shared by conservative cooking and mesh cutting.
use alloc::{collections::BTreeMap, vec, vec::Vec};
use baryx_foundation::math::{DVec3, abs_f64, sqrt_f64};

#[derive(Clone, Copy)]
/// Seed tolerance and tie breaking for ordered point clouds.
pub enum HullPolicy {
    /// Preserve every nondegenerate seed and prefer the first tied conflict.
    Voxel,
    /// Process faces in creation order with first-index ties for polygon assembly.
    Ordered,
    /// Reject thin seeds and prefer the last tied conflict.
    MeshCut,
}

/// Select an initial tetrahedron with policy-specific distance ties.
pub fn farthest_simplex(points: &[DVec3], eps: f64, policy: HullPolicy) -> Option<[usize; 4]> {
    if points.len() < 4 || !eps.is_finite() || eps < 0. || points.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let a = 0;
    let origin = points[a];
    let farthest = |score: &dyn Fn(DVec3) -> f64| {
        (0..points.len()).max_by_key(|&i| {
            (
                score(points[i]).to_bits(),
                if matches!(policy, HullPolicy::Ordered) {
                    usize::MAX - i
                } else {
                    i
                },
            )
        })
    };
    let b = farthest(&|p| (p - origin).length_squared())?;
    let ab = points[b] - origin;
    let seed_eps = match policy {
        HullPolicy::Voxel | HullPolicy::Ordered => 0.0,
        HullPolicy::MeshCut => eps,
    };
    if ab.length_squared() <= seed_eps * seed_eps {
        return None;
    }
    let c = farthest(&|p| ab.cross(p - origin).length_squared())?;
    let normal = ab.cross(points[c] - origin);
    let normal = match policy {
        HullPolicy::Voxel | HullPolicy::Ordered => {
            if normal.length_squared() <= 0.0 {
                return None;
            }
            normal
        }
        HullPolicy::MeshCut => {
            let len = normal.length();
            if len <= eps * eps {
                return None;
            }
            normal / len
        }
    };
    let height = |p| abs_f64(normal.dot(p - origin));
    let d = farthest(&height)?;
    (height(points[d]) > seed_eps).then_some([a, b, c, d])
}

/// A triangular supporting plane.
pub struct Face {
    /// Counterclockwise input indices viewed from outside.
    pub tri: [usize; 3],
    /// Outward unit normal.
    pub normal: DVec3,
    /// Signed plane offset along the normal.
    pub offset: f64,
    outside: Vec<usize>,
    eye: usize,
    score: f64,
}

impl Face {
    fn distance(&self, point: DVec3) -> f64 {
        self.normal.dot(point) - self.offset
    }

    fn edges(&self) -> [(usize, usize); 3] {
        let [a, b, c] = self.tri;
        [(a, b), (b, c), (c, a)]
    }
}

// Skinny triangles can lose most of their normal to cancellation. Recover
// the low terms of the two products (Dekker split, no fused operations).
fn product_error(a: f64, b: f64, product: f64) -> f64 {
    let split = |x: f64| {
        let c = 134_217_729. * x;
        let hi = c - (c - x);
        (hi, x - hi)
    };
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (((ah * bh - product) + al * bh) + ah * bl) + al * bl
}

fn triangle_area(a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let u = b - a;
    let v = c - a;
    let det = |x, y, z, w| {
        let p = x * y;
        let q = z * w;
        (p - q) + (product_error(x, y, p) - product_error(z, w, q))
    };
    let area = DVec3::new(
        det(u.y, v.z, u.z, v.y),
        det(u.z, v.x, u.x, v.z),
        det(u.x, v.y, u.y, v.x),
    );
    // TwoDiff residuals of the edges contribute at first order as well.
    let residual = |p: DVec3, d: DVec3| {
        let r = p - d;
        (p - (d + r)) + (r - a)
    };
    area + (residual(b, u).cross(v) + u.cross(residual(c, v)))
}

struct Builder<'a> {
    points: &'a [DVec3],
    policy: HullPolicy,
    eps: f64,
    interior: DVec3,
    used: Vec<bool>,
}

impl Builder<'_> {
    fn face(
        &self,
        mut tri: [usize; 3],
        opposite: Option<usize>,
        candidates: impl Iterator<Item = usize>,
    ) -> Option<Face> {
        let cross =
            |[i, j, k]: [usize; 3]| triangle_area(self.points[i], self.points[j], self.points[k]);
        let mut normal = cross(tri);
        let mesh_cut = matches!(self.policy, HullPolicy::MeshCut);
        if mesh_cut {
            let len2 = normal.length_squared();
            if len2 <= 0.0 || !len2.is_finite() {
                return None;
            }
            if normal.dot(self.interior - self.points[tri[0]]) > 0.0 {
                opposite?;
                tri.swap(1, 2);
                normal = -normal;
            }
            normal *= 1.0 / sqrt_f64(len2);
        } else {
            if let Some(opp) = opposite
                && normal.dot(self.points[opp] - self.points[tri[0]]) > 0.0
            {
                tri.swap(0, 1);
                normal = cross(tri);
            }
            normal = normal.normalize_or_zero();
            if normal.length_squared() == 0.0 {
                return None;
            }
        }
        if !normal.is_finite()
            || (opposite.is_none() && normal.dot(self.interior - self.points[tri[0]]) >= 0.0)
        {
            return None;
        }
        let mut face = Face {
            tri,
            normal,
            offset: normal.dot(self.points[tri[0]]),
            outside: Vec::new(),
            eye: tri[0],
            score: 0.0,
        };
        self.conflicts(&mut face, candidates);
        Some(face)
    }

    fn conflicts(&self, face: &mut Face, candidates: impl Iterator<Item = usize>) {
        let mesh_cut = matches!(self.policy, HullPolicy::MeshCut);
        face.score = 0.;
        face.outside.clear();
        for idx in candidates {
            if self.used[idx] || face.tri.contains(&idx) {
                continue;
            }
            let distance = if matches!(self.policy, HullPolicy::Voxel) {
                // Match the accelerated support query's evaluation order.
                face.distance(self.points[idx])
            } else {
                face.normal.dot(self.points[idx] - self.points[face.tri[0]])
            };
            if distance > self.eps {
                face.outside.push(idx);
                if distance > face.score || (mesh_cut && distance == face.score && idx > face.eye) {
                    face.eye = idx;
                    face.score = distance;
                }
            }
        }
    }
}

// A unique successor and a traversal covering every edge exactly once prove
// unit indegree and connectedness. A second loop would pinch the apex.
fn single_cycle(next: &BTreeMap<usize, usize>) -> bool {
    let Some(&start) = next.keys().next() else {
        return false;
    };
    let mut at = start;
    for step in 1..=next.len() {
        let Some(&to) = next.get(&at) else {
            return false;
        };
        at = to;
        if at == start {
            return step >= 3 && step == next.len();
        }
    }
    false
}

/// Closed triangulation of a possibly vertex-limited hull.
pub struct Hull {
    /// Surviving faces in creation order.
    pub faces: Vec<Face>,
    /// Centroid of the initial tetrahedron.
    pub interior: DVec3,
}

impl Hull {
    /// Gather referenced vertices in input order from the original point cloud.
    pub fn vertices(&self, points: &[DVec3]) -> Vec<DVec3> {
        let mut ids: Vec<_> = self.faces.iter().flat_map(|face| face.tri).collect();
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter()
            .filter_map(|i| points.get(i).copied())
            .collect()
    }
}

/// Build a hull from an ordered cloud with a vertex cap.
/// Returns no hull for invalid input, a degenerate seed, or a cap whose
/// closure or supporting half-spaces cannot be certified.
pub fn build(points: &[DVec3], limit: usize, eps: f64, policy: HullPolicy) -> Option<Hull> {
    build_with_support(points, limit, eps, policy, |n, h, prior, used| {
        let mut best = prior;
        for (i, &p) in points.iter().enumerate() {
            let d = n.dot(p - points[0]) - h;
            if !used[i] && d > eps && best.is_none_or(|(s, j)| d > s || (d == s && i < j)) {
                best = Some((d, i));
            }
        }
        best
    })
}

/// As [build], with an accelerated farthest-point query for voxel caps.
/// The callback receives normal, offset, best conflict and consumed flags.
/// The plane is relative to the seed anchor: score each point as
/// `normal.dot(point - points[0]) - offset`. Returned faces use input coordinates.
/// Return the greatest positive distance above tolerance and its unused index.
pub fn build_with_support(
    points: &[DVec3],
    limit: usize,
    eps: f64,
    policy: HullPolicy,
    mut support: impl FnMut(DVec3, f64, Option<(f64, usize)>, &[bool]) -> Option<(f64, usize)>,
) -> Option<Hull> {
    if limit < 4 {
        return None;
    }
    let [a, b, c, d] = farthest_simplex(points, eps, policy)?;
    // Keep the original indices and coordinates for export. In particular,
    // the centroid may not be representable between adjacent world positions.
    let world = points;
    let origin = world[a];
    let local: Vec<_> = world.iter().map(|&p| p - origin).collect();
    let points = local.as_slice();
    let interior = (points[a] + points[b] + points[c] + points[d]) * 0.25;
    if !interior.is_finite() {
        return None;
    }
    let mut builder = Builder {
        points,
        policy,
        eps,
        interior,
        used: vec![false; points.len()],
    };
    // Stable face IDs keep twin lookups valid across local changes to the cap.
    let mut faces = BTreeMap::new();
    let mut twins = BTreeMap::new();
    let mut next_id = 0usize;
    for [i, j, k, opp] in [[a, b, c, d], [a, d, b, c], [a, c, d, b], [b, d, c, a]] {
        let face = builder.face([i, j, k], Some(opp), 0..points.len())?;
        for e in face.edges() {
            twins.insert(e, next_id);
        }
        faces.insert(next_id, face);
        next_id += 1;
    }
    for i in [a, b, c, d] {
        builder.used[i] = true;
    }

    let mut orphans = Vec::new();
    let mut visible = alloc::collections::BTreeSet::new();
    let mut cap = Vec::new();

    let mut stack = Vec::new();
    let mut accepted = vec![a, b, c, d];
    // Seed faces saw the entire cloud. A surviving face never gains unused
    // points, so each later face needs at most one exhaustive check.
    let mut checked_until = next_id;
    while accepted.len() < limit.min(points.len()) {
        // Several faces may name the same eye. Rebuild stale lists even if
        // the last cap was rejected. Voxel support may have supplied only
        // the winning point, so its local list alone is insufficient.
        for face in faces.values_mut() {
            if face.score > eps && builder.used[face.eye] {
                builder.conflicts(face, 0..points.len());
            }
        }
        let mut active = faces.iter().filter(|(_, f)| f.score > eps);
        let best = if matches!(policy, HullPolicy::Ordered) {
            active.next()
        } else {
            active.max_by_key(|(_, f)| (f.score.to_bits(), f.eye))
        };
        let Some((&start, best)) = best else {
            // A grazing cap can expose a point within eps of every old face.
            // Voxel already runs its support query when each cap is created.
            if matches!(policy, HullPolicy::Voxel) || checked_until == next_id {
                break;
            }
            for (_, face) in faces.range_mut(checked_until..) {
                builder.conflicts(face, 0..points.len());
            }
            checked_until = next_id;
            continue;
        };
        let eye = best.eye;
        let mut horizon = BTreeMap::new();
        let mut simple = true;
        orphans.clear();
        visible.clear();
        stack.push(start);
        while let Some(id) = stack.pop() {
            if !visible.insert(id) {
                continue;
            }
            let face = &faces[&id];
            orphans.extend(face.outside.iter().copied());
            for (u, v) in face.edges() {
                let twin = *twins.get(&(v, u))?;
                if visible.contains(&twin) {
                    continue;
                }
                // The cap and the neighbor give the same signed tetrahedral
                // volume. Use the smaller area to avoid amplifying roundoff
                // at a nearly collinear rim. Only strict visibility matters.
                let opposite = faces[&twin].tri.into_iter().find(|&i| i != u && i != v)?;
                let cap_area = triangle_area(points[u], points[v], points[eye]);
                let twin_area = triangle_area(points[u], points[opposite], points[v]);
                let sees_eye = if cap_area.length_squared() < twin_area.length_squared() {
                    cap_area.dot(points[opposite] - points[u]) > 0.
                } else {
                    twin_area.dot(points[eye] - points[u]) > 0.
                };
                if sees_eye {
                    stack.push(twin);
                } else {
                    simple &= horizon.insert(u, v).is_none();
                }
            }
        }
        if !simple || !single_cycle(&horizon) {
            return None;
        }
        orphans.retain(|&id| !builder.used[id]);
        orphans.sort_unstable();
        orphans.dedup();

        cap.clear();
        for (u, v) in horizon {
            if !twins.get(&(u, v)).is_some_and(|id| visible.contains(id))
                || twins.contains_key(&(v, eye))
                || twins.contains_key(&(eye, u))
            {
                return None;
            }
            let face = builder.face([u, v, eye], None, orphans.iter().copied())?;
            // A centroid only establishes orientation. Certify support for
            // every previously inserted vertex before consuming the eye.
            // Allow only rounding in the local plane evaluation, never eps.
            for &id in &accepted {
                let delta = points[id] - points[u];
                let distance = face.normal.dot(delta);
                let roundoff = 64. * f64::EPSILON * (delta.x.abs() + delta.y.abs() + delta.z.abs());
                if !distance.is_finite() || distance > roundoff {
                    return None;
                }
            }
            cap.push(face);
        }
        builder.used[eye] = true;
        if matches!(policy, HullPolicy::Voxel)
            && !cap.iter_mut().all(|face| {
                // A grazing cap can expose points absent from visible lists.
                let prior = (face.score > eps).then_some((face.score, face.eye));
                if let Some((score, index)) =
                    support(face.normal, face.offset, prior, &builder.used)
                {
                    if index >= points.len() || builder.used[index] || !score.is_finite() {
                        return false;
                    }
                    if prior != Some((score, index)) {
                        face.outside.push(index);
                    }
                    face.score = score;
                    face.eye = index;
                }
                true
            })
        {
            // An invalid external support result vetoes this candidate only.
            continue;
        }
        accepted.push(eye);
        for &id in &visible {
            for e in faces.remove(&id)?.edges() {
                twins.remove(&e);
            }
        }
        for face in cap.drain(..) {
            for e in face.edges() {
                twins.insert(e, next_id);
            }
            faces.insert(next_id, face);
            next_id += 1;
        }
    }
    if twins.keys().any(|&(u, v)| !twins.contains_key(&(v, u))) {
        return None;
    }
    for face in faces.values_mut() {
        face.offset = face.normal.dot(world[face.tri[0]]);
    }
    Some(Hull {
        faces: faces.into_values().collect(),
        interior: origin + interior,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_eye_preserves_the_next_conflict_and_vertex_budget() {
        let points = [
            DVec3::ZERO,
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            DVec3::new(0.45, 0.45, 0.45),
            DVec3::new(0.4, 0.4, 0.4),
        ];
        let mut reject = true;
        let hull = build_with_support(&points, 5, 1e-8, HullPolicy::Voxel, |_, _, prior, _| {
            if core::mem::take(&mut reject) {
                Some((1., usize::MAX))
            } else {
                prior
            }
        })
        .unwrap();
        let vertices = hull.vertices(&points);
        assert_eq!(vertices.len(), 5);
        assert!(vertices.contains(&points[5]));
        assert!(!vertices.contains(&points[4]));
    }
    #[test]
    fn grazing_cap_exposes_a_point_inside_both_seed_tolerances() {
        let eps = 1e-5;
        // Both negative coordinates of the last point are within eps, but
        // the new diagonal plane y + z = 0 excludes it by 0.9 * sqrt(2) eps.
        let points = [
            DVec3::ZERO,
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            DVec3::new(0.5, -2. * eps, 2. * eps),
            DVec3::new(0.5, -0.9 * eps, -0.9 * eps),
        ];
        for policy in [HullPolicy::Ordered, HullPolicy::Voxel, HullPolicy::MeshCut] {
            let hull = build(&points, points.len(), eps, policy).unwrap();
            assert_eq!(hull.vertices(&points), points);
            for face in &hull.faces {
                assert!(
                    points
                        .iter()
                        .all(|&p| face.normal.dot(p - points[face.tri[0]]) <= 1e-12)
                );
            }
        }
    }

    #[test]
    fn grazing_eye_removes_every_visible_neighbor_independent_of_conflict_tolerance() {
        let points = [
            DVec3::ZERO,
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            DVec3::new(0.5, -2e-6, -5e-7),
        ];
        for policy in [HullPolicy::Ordered, HullPolicy::Voxel, HullPolicy::MeshCut] {
            let cook = |shift| {
                let cloud = points.map(|p| p + shift);
                let hull = build(&cloud, 5, 1e-6, policy).unwrap();
                assert_eq!(hull.vertices(&cloud), cloud);
                for f in &hull.faces {
                    let a = cloud[f.tri[0]];
                    assert!(cloud.iter().all(|&p| f.normal.dot(p - a) <= 1e-14));
                }
                hull.faces.into_iter().map(|f| f.tri).collect::<Vec<_>>()
            };
            assert_eq!(cook(DVec3::ZERO), cook(DVec3::X * 131_072.));
        }
    }

    #[test]
    fn voxel_cap_survives_a_seed_centroid_below_world_precision() {
        let origin = DVec3::splat(4_503_599_627_370_496.);
        let points = [
            DVec3::ZERO,
            DVec3::X * 2.,
            DVec3::Y * 2.,
            DVec3::Z * 2.,
            DVec3::new(1., 1., -1.),
        ]
        .map(|p| origin + p);
        let hull = build(&points, 5, 1e-7, HullPolicy::Voxel).unwrap();
        assert_eq!(hull.vertices(&points), points);
    }

    #[test]
    fn horizon_excludes_disconnected_loops_and_pinches() {
        assert!(!single_cycle(&BTreeMap::from([
            (0, 1),
            (1, 2),
            (2, 0),
            (3, 4),
            (4, 5),
            (5, 3)
        ])));
        assert!(!single_cycle(&BTreeMap::from([(0, 1), (1, 2), (2, 1)])));
    }
}
