//! Deterministic f64 Quickhull shared by conservative cooking and mesh cutting.
use alloc::{vec, vec::Vec};
use baryx_foundation::math::{DVec3, max_f64, sqrt_f64};

fn magnitude(v: DVec3) -> f64 {
    max_f64(v.x.abs(), max_f64(v.y.abs(), v.z.abs()))
}
fn unit(v: DVec3) -> Option<DVec3> {
    let m = magnitude(v);
    if m == 0. || !m.is_finite() {
        return None;
    }
    let scaled = v / m;
    Some(scaled / sqrt_f64(scaled.length_squared()))
}
// Scale by powers of two to leave room for products and their residuals.
fn scale_for(points: &[DVec3]) -> Option<f64> {
    if points.len() < 4 || points.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let m = points.iter().copied().map(magnitude).fold(0., max_f64);
    if m == 0. {
        return None;
    }
    Some(power_scale(m))
}
fn power_scale(m: f64) -> f64 {
    let exponent = (m.to_bits() >> 52) as i32 - 1023;
    if exponent.abs() > 180 {
        f64::from_bits(((1023 - exponent).clamp(1, 2046) as u64) << 52)
    } else {
        1.
    }
}
/// Select a nondegenerate tetrahedron with the given minimum altitude.
pub fn farthest_simplex(points: &[DVec3], min_height: f64) -> Option<[usize; 4]> {
    simplex(points, min_height, scale_for(points)?)
}
fn simplex(points: &[DVec3], min_height: f64, scale: f64) -> Option<[usize; 4]> {
    if !min_height.is_finite() || min_height < 0. {
        return None;
    }
    let p = |i: usize| points[i] * scale;
    let farthest =
        |score: &dyn Fn(DVec3) -> f64| (1..points.len()).max_by_key(|&i| score(p(i)).to_bits());
    let a = p(0);
    let b = farthest(&|x| (x - a).length_squared())?;
    let c = farthest(&|x| triangle_area(a, p(b), x).length_squared())?;
    let n = unit(triangle_area(a, p(b), p(c)))?;
    let height = |x: DVec3| n.dot(x - a).abs();
    let mut d = farthest(&height)?;
    // The dot product can round a defining vertex above a very thin cloud.
    if height(p(d)) <= min_height * scale || orient(a, p(b), p(c), p(d)) == 0. {
        let volume = |x| orient(a, p(b), p(c), x).abs();
        d = farthest(&volume)?;
        if volume(p(d))
            <= min_height * scale * sqrt_f64(triangle_area(a, p(b), p(c)).length_squared())
        {
            return None;
        }
    }
    Some([0, b, c, d])
}
/// A triangular supporting plane.
pub struct Face {
    /// Counterclockwise input indices viewed from outside.
    pub tri: [usize; 3],
    /// Outward unit normal.
    pub normal: DVec3,
    /// Signed plane offset along the normal.
    pub offset: f64,
}
// Skinny triangles can lose most of their normal to cancellation. Recover
// the low terms of the two products (Dekker split, no fused operations).
fn product_error(a: f64, b: f64, product: f64) -> f64 {
    let split = |x: f64| {
        let scale = if x.abs() > 1e150 {
            1. / 4294967296.
        } else {
            1.
        };
        let y = x * scale;
        let c = 134_217_729. * y;
        let hi = (c - (c - y)) / scale;
        (hi, x - hi)
    };
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (((ah * bh - product) + al * bh) + ah * bl) + al * bl
}

fn triangle_area(a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    // Callers normally scale the entire cloud once. Also protect isolated
    // triangles at extreme exponents, where only the area direction fits.
    let m = max_f64(magnitude(a), max_f64(magnitude(b), magnitude(c)));
    let scale = power_scale(m);
    let (a, b, c) = if scale == 1. {
        (a, b, c)
    } else {
        (a * scale, b * scale, c * scale)
    };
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

// Near coplanarity, sum the determinant as a non-overlapping expansion.
// Six terms, eight triples per term and four components per triple.
#[cold]
fn exact_orientation(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> f64 {
    let mut terms = [0.; 192];
    let mut len = 0;
    let mut add = |mut x: f64| {
        if x == 0. {
            return;
        }
        let mut out = 0;
        for i in 0..len {
            let y = terms[i];
            let sum = x + y;
            let t = sum - x;
            let residual = (x - (sum - t)) + (y - t);
            if residual != 0. {
                terms[out] = residual;
                out += 1;
            }
            x = sum;
        }
        if x != 0. {
            terms[out] = x;
            out += 1;
        }
        len = out;
    };
    // TwoDiff keeps exact edge components. Binary32 inputs usually have
    // zero residual, so their determinant needs only six triple products.
    let difference = |x: f64, y: f64| {
        let delta = x - y;
        let r = x - delta;
        [delta, (x - (delta + r)) + (r - y)]
    };
    let vals = |v: DVec3| {
        [
            difference(v.x, a.x),
            difference(v.y, a.y),
            difference(v.z, a.z),
        ]
    };
    let (u, v, w) = (vals(b), vals(c), vals(d));
    for [i, j, k] in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
        for (l, m, sign) in [(i, j, 1.), (j, i, -1.)] {
            for x in u[l] {
                if x == 0. {
                    continue;
                }
                for y in v[m] {
                    if y == 0. {
                        continue;
                    }
                    let xy = x * y;
                    for part in [product_error(x, y, xy), xy] {
                        if part == 0. {
                            continue;
                        }
                        for z in w[k] {
                            if z == 0. {
                                continue;
                            }
                            let prod = part * z;
                            add(sign * product_error(part, z, prod));
                            add(sign * prod);
                        }
                    }
                }
            }
        }
    }
    terms[..len].iter().sum()
}
fn orient(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> f64 {
    if d == a || d == b || d == c {
        return 0.;
    }
    let (u, v, w) = (b - a, c - a, d - a);
    let det = u.cross(v).dot(w);
    let bound = 64. * f64::EPSILON * magnitude(u) * magnitude(v) * magnitude(w);
    if det.abs() > bound {
        det
    } else {
        exact_orientation(a, b, c, d)
    }
}
// Slots remain stable until the new cap is staged. Each slot owns three
// consecutive half-edges, addressed by face index and local side.
#[derive(Clone, Copy, Default)]
struct Edge {
    face: usize,
    side: usize,
}
struct Slot {
    face: Face,
    twins: [Edge; 3],
    conflict: Option<(f64, usize)>,
    visible: bool,
}
impl Slot {
    fn new(points: &[DVec3], tri: [usize; 3]) -> Option<Self> {
        let [a, b, c] = tri.map(|i| points[i]);
        let normal = unit(triangle_area(a, b, c))?;
        Some(Self {
            face: Face {
                tri,
                normal,
                offset: normal.dot(a),
            },
            twins: [Edge::default(); 3],
            conflict: None,
            visible: false,
        })
    }
    fn edge(&self, e: usize) -> (usize, usize) {
        (self.face.tri[e], self.face.tri[(e + 1) % 3])
    }
    fn sees(&self, points: &[DVec3], p: DVec3) -> bool {
        let [a, b, c] = self.face.tri.map(|i| points[i]);
        orient(a, b, c, p) > 0.
    }
    fn scan(&mut self, points: &[DVec3], used: &[bool], eps: f64) {
        self.conflict = None;
        let a = points[self.face.tri[0]];
        let mut best = eps;
        for (i, &p) in points.iter().enumerate() {
            if used[i] {
                continue;
            }
            let delta = p - a;
            let dist = self.face.normal.dot(delta);
            if dist > best && self.sees(points, p) {
                best = dist;
                self.conflict = Some((dist, i));
            } else if best == 0.
                && dist <= 0.
                && dist >= -16. * f64::EPSILON * magnitude(delta)
                && self.sees(points, p)
            {
                // A true positive can round to zero on a coplanar ridge.
                // Any representably positive conflict still takes precedence.
                self.conflict = Some((0., i));
            }
        }
    }
}
fn cycle(
    next: &mut [Option<(usize, Edge)>],
    start: usize,
    count: usize,
    rim: &mut Vec<(usize, usize, Edge)>,
) -> bool {
    rim.clear();
    let mut u = start;
    for _ in 0..count {
        let Some((v, twin)) = next[u].take() else {
            return false;
        };
        rim.push((u, v, twin));
        u = v;
    }
    count >= 3 && u == start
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

/// Build a hull in input coordinates. The conflict tolerance does not apply
/// to the seed or to the strict visibility predicate.
pub fn build(points: &[DVec3], limit: usize, eps: f64) -> Option<Hull> {
    build_with_support(points, limit, eps, None)
}
/// Return the farthest unused point above a plane relative to `points[0]`.
pub type Support<'a> = dyn FnMut(DVec3, f64, &[bool]) -> Option<(f64, usize)> + 'a;
/// Build with an optional accelerated support query for newly formed caps.
pub fn build_with_support(
    world: &[DVec3],
    limit: usize,
    eps: f64,
    mut support: Option<&mut Support<'_>>,
) -> Option<Hull> {
    if limit < 4 || eps < 0. || !eps.is_finite() {
        return None;
    }
    let scale = scale_for(world)?;
    let [a, b, c, d] = simplex(world, 0., scale)?;
    let scaled: Vec<_>;
    let points = if scale == 1. {
        world
    } else {
        scaled = world.iter().map(|&p| p * scale).collect();
        &scaled
    };
    let eps = eps * scale;
    let origin = points[a];
    let interior = ((points[b] - origin) + (points[c] - origin) + (points[d] - origin)) * 0.25;
    let mut used = vec![false; points.len()];
    for i in [a, b, c, d] {
        used[i] = true;
    }
    let mut accepted = vec![a, b, c, d];
    let mut arena = Vec::new();
    let mut live = Vec::new();
    let mut free = Vec::new();
    let flip = orient(points[a], points[b], points[c], points[d]) > 0.;
    for mut tri in [[a, b, c], [a, d, b], [a, c, d], [b, d, c]] {
        if flip {
            tri.swap(1, 2);
        }
        let mut slot = Slot::new(points, tri)?;
        slot.scan(points, &used, eps);
        live.push(arena.len());
        arena.push(slot);
    }
    for i in 0..4 {
        for e in 0..3 {
            let (u, v) = arena[i].edge(e);
            let twin = (0..4).find_map(|face| {
                (0..3)
                    .find(|&side| arena[face].edge(side) == (v, u))
                    .map(|side| Edge { face, side })
            })?;
            arena[i].twins[e] = twin;
        }
    }
    let use_oracle = support.is_some() && scale == 1. && eps > 0. && {
        let max_rel = world.iter().fold(0.0_f64, |acc, &p| {
            let rel = p - world[0];
            if rel.is_finite() {
                baryx_foundation::math::max_f64(acc, magnitude(rel))
            } else {
                f64::INFINITY
            }
        });
        max_rel.is_finite() && 64. * f64::EPSILON * max_rel < eps
    };
    let mut next = vec![None; points.len()];
    let mut cavity = Vec::new();
    let mut rim = Vec::new();
    let mut cap = Vec::new();
    let mut refresh_conflict = |f: &mut Slot, used: &[bool]| -> bool {
        let u = f.face.tri[0];
        if use_oracle && let Some(oracle) = support.as_mut() {
            let n = f.face.normal;
            let h = n.dot(world[u] - world[0]);
            if h.is_finite() {
                match oracle(n, h, used) {
                    Some((score, index)) => {
                        if index >= points.len() || used[index] || !score.is_finite() {
                            return false;
                        }
                        if score * scale > eps && f.sees(points, points[index]) {
                            f.conflict = Some((score * scale, index));
                            return true;
                        }
                    }
                    None => {
                        f.conflict = None;
                        return true;
                    }
                }
            }
        }
        f.scan(points, used, eps);
        true
    };
    while accepted.len() < limit.min(points.len()) {
        let mut best = None;
        for &i in &live {
            let f = &mut arena[i];
            if f.conflict.is_some_and(|(_, j)| used[j]) && !refresh_conflict(f, &used) {
                f.scan(points, &used, eps);
            }
            if let Some((score, eye)) = f.conflict {
                let key = (score.to_bits(), eye, i);
                if best.is_none_or(|old| key > old) {
                    best = Some(key);
                }
            }
        }
        let Some((_, eye, start)) = best else {
            break;
        };
        let p = points[eye];
        used[eye] = true;
        // Close visibility before inspecting the boundary. A collinear or
        // inverted cap requires crossing the twin even on a coplanar patch.
        cavity.clear();
        cavity.push(start);
        arena[start].visible = true;
        let mut cursor = 0;
        while cursor < cavity.len() {
            let id = cavity[cursor];
            cursor += 1;
            for e in 0..3 {
                let nb = arena[id].twins[e].face;
                if arena[nb].visible {
                    continue;
                }
                let (u, v) = arena[id].edge(e);
                let area = triangle_area(points[u], points[v], p);
                if area == DVec3::ZERO
                    || area.dot(interior - (points[u] - origin)) >= 0.
                    || arena[nb].sees(points, p)
                {
                    arena[nb].visible = true;
                    cavity.push(nb);
                }
            }
        }
        // Only cross-set twins contribute to the directed boundary.
        let mut first = usize::MAX;
        let mut count = 0;
        for &id in &cavity {
            for (e, twin) in arena[id].twins.into_iter().enumerate() {
                if arena[twin.face].visible {
                    continue;
                }
                let (u, v) = arena[id].edge(e);
                if next[u].replace((v, twin)).is_some() {
                    return None;
                }
                first = first.min(u);
                count += 1;
            }
        }
        if !cycle(&mut next, first, count, &mut rim) {
            return None;
        }
        cap.clear();
        for &(u, v, _) in &rim {
            let mut f = Slot::new(points, [u, v, eye])?;
            // A cap must support every point already accepted, including
            // older vertices no longer present on the boundary.
            for &index in &accepted {
                let delta = points[index] - points[u];
                if f.face.normal.dot(delta) > 64. * f64::EPSILON * magnitude(delta) {
                    return None;
                }
            }
            // A grazing cap can expose points absent from every old list.
            if !refresh_conflict(&mut f, &used) {
                break;
            }
            cap.push(f);
        }
        if cap.len() != count {
            for &id in &cavity {
                arena[id].visible = false;
            }
            continue;
        }
        accepted.push(eye);
        live.retain(|&id| !arena[id].visible);
        free.extend_from_slice(&cavity);
        let base = live.len();
        for f in cap.drain(..) {
            if let Some(id) = free.pop() {
                arena[id] = f;
                live.push(id);
            } else {
                live.push(arena.len());
                arena.push(f);
            }
        }
        for (i, &(_, _, twin)) in rim.iter().enumerate() {
            let face = live[base + i];
            arena[twin.face].twins[twin.side] = Edge { face, side: 0 };
            arena[face].twins = [
                twin,
                Edge {
                    face: live[base + (i + 1) % count],
                    side: 2,
                },
                Edge {
                    face: live[base + (i + count - 1) % count],
                    side: 1,
                },
            ];
        }
        // Keep the original creation order for stratified surface sampling.
        // Radial twins above follow CCW order independently of export order.
        live[base..].sort_unstable_by_key(|&id| arena[id].face.tri[0]);
    }
    let faces = live
        .into_iter()
        .map(|id| {
            let Face { tri, normal, .. } = arena[id].face;
            Face {
                tri,
                normal,
                offset: normal.dot(world[tri[0]]),
            }
        })
        .collect();
    Some(Hull {
        faces,
        interior: (origin + interior) / scale,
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
        let hull = build_with_support(
            &points,
            5,
            1e-8,
            Some(&mut |n, h, used| {
                if core::mem::take(&mut reject) {
                    Some((1., usize::MAX))
                } else {
                    points
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| !used[i])
                        .map(|(i, &p)| (n.dot(p - points[0]) - h, i))
                        .filter(|&(d, _)| d > 1e-8)
                        .max_by(|a, b| a.0.total_cmp(&b.0))
                }
            }),
        )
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
        let hull = build(&points, points.len(), eps).unwrap();
        assert_eq!(hull.vertices(&points), points);
        for face in &hull.faces {
            assert!(
                points
                    .iter()
                    .all(|&p| face.normal.dot(p - points[face.tri[0]]) <= 1e-12)
            );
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
        let cook = |shift| {
            let cloud = points.map(|p| p + shift);
            let hull = build(&cloud, 5, 1e-6).unwrap();
            assert_eq!(hull.vertices(&cloud), cloud);
            for f in &hull.faces {
                let a = cloud[f.tri[0]];
                assert!(cloud.iter().all(|&p| f.normal.dot(p - a) <= 1e-14));
            }
            hull.faces.into_iter().map(|f| f.tri).collect::<Vec<_>>()
        };
        assert_eq!(cook(DVec3::ZERO), cook(DVec3::X * 131_072.));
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
        let hull = build(&points, 5, 1e-7).unwrap();
        assert_eq!(hull.vertices(&points), points);
    }

    #[test]
    fn horizon_excludes_disconnected_loops_and_pinches() {
        for edges in [&[1, 2, 0, 4, 5, 3][..], &[1, 2, 1]] {
            let mut next: Vec<_> = edges.iter().map(|&v| Some((v, Edge::default()))).collect();
            assert!(!cycle(&mut next, 0, edges.len(), &mut Vec::new()));
        }
    }

    #[test]
    fn grazing_ridge_wins_the_last_vertex_over_a_smaller_existing_conflict() {
        let e = 1e-5;
        let points = [
            DVec3::ZERO,
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            DVec3::new(0.5, -2. * e, 2. * e),
            DVec3::new(0.5, -0.9 * e, -0.9 * e),
            DVec3::new(-1.1 * e, 0.3, 0.3),
        ];
        assert_eq!(build(&points, 6, e).unwrap().vertices(&points), points[..6]);
    }
    #[test]
    fn extreme_coordinate_exponents_preserve_finite_unit_planes() {
        for scale in [1.4e300, 1e-300] {
            let cloud =
                [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z, DVec3::splat(1.)].map(|p| p * scale);
            let area = triangle_area(cloud[0], cloud[1], cloud[2]);
            assert_eq!(unit(area), Some(DVec3::Z));
            let h = build(&cloud, 5, 0.).unwrap();
            assert_eq!(h.vertices(&cloud), cloud);
            for f in h.faces {
                assert!(f.offset.is_finite() && (f.normal.length_squared() - 1.).abs() < 1e-14);
            }
        }
        let x = 1.4e300;
        let y = 1e-300;
        assert!(product_error(x, y, x * y).is_finite());
    }
    fn rotated_cubes(n: i32, rounded: bool) {
        let axis = DVec3::splat(1. / sqrt_f64(3.));
        let (mut sin, mut cos) = (0., 1.);
        // One-degree rotation in double precision, without platform trig.
        let (s, c) = (0.01745240643728351, 0.9998476951563913);
        for degree in 0..=360 {
            let mut cloud = Vec::new();
            let (sin32, cos32) = baryx_foundation::math::sin_cos((degree as f32).to_radians());
            for x in 0..=n {
                for y in 0..=n {
                    for z in 0..=n {
                        if ![x, y, z].iter().any(|&k| k == 0 || k == n) {
                            continue;
                        }
                        let p = DVec3::new(x as f64, y as f64, z as f64) / n as f64;
                        let r = p * cos + axis.cross(p) * sin + axis * (axis.dot(p) * (1. - cos));
                        cloud.push(if rounded {
                            let axis = crate::precision::narrow(axis);
                            let p = crate::precision::narrow(p);
                            let (sin, cos) = (sin32, cos32);
                            crate::precision::wide(
                                p * cos + axis.cross(p) * sin + axis * (axis.dot(p) * (1. - cos)),
                            )
                        } else {
                            r
                        });
                    }
                }
            }
            if rounded {
                let input: Vec<_> = cloud
                    .iter()
                    .copied()
                    .map(crate::precision::narrow)
                    .collect();
                let h = crate::ConvexHull3d::try_from_points(&input, 0.)
                    .unwrap_or_else(|e| panic!("{degree} {n}: {e:?}"));
                assert_eq!(
                    h.vertices().len() + h.faces().len(),
                    h.half_edges().len() / 2 + 2
                );
                assert!(
                    h.planes()
                        .iter()
                        .all(|plane| input.iter().all(|&p| plane.separation(p) < 3e-6))
                );
            }
            for eps in [1e-6, 1e-12, 0.] {
                let h = build(&cloud, cloud.len(), eps).unwrap_or_else(|| panic!("{degree} {eps}"));
                let vertices = h.vertices(&cloud);
                let mut edges = Vec::new();
                for f in &h.faces {
                    let [a, b, c] = f.tri;
                    edges.extend([(a, b), (b, c), (c, a)]);
                    assert!(f.normal.dot(h.interior - cloud[a]) < 0.);
                    for &p in &vertices {
                        assert!(
                            orient(cloud[a], cloud[b], cloud[c], p) <= 0.
                                && f.normal.dot(p - cloud[a]) <= 2e-13,
                            "{degree} {eps} {:?} {:?} n={:?}, p={p:?}, dist={}, det={}",
                            f.tri,
                            f.tri.map(|i| cloud[i]),
                            f.normal,
                            f.normal.dot(p - cloud[a]),
                            orient(cloud[a], cloud[b], cloud[c], p)
                        );
                    }
                    assert!(
                        cloud
                            .iter()
                            .all(|&p| f.normal.dot(p - cloud[a]) <= eps + 2e-13
                                && (eps != 0. || orient(cloud[a], cloud[b], cloud[c], p) <= 0.))
                    );
                }
                edges.sort_unstable();
                edges.dedup();
                assert_eq!(edges.len(), 3 * h.faces.len());
                assert!(
                    edges
                        .iter()
                        .all(|&(a, b)| edges.binary_search(&(b, a)).is_ok())
                );
                assert_eq!(vertices.len() + h.faces.len(), 2 + edges.len() / 2);
            }
            (sin, cos) = (sin * c + cos * s, cos * c - sin * s);
        }
    }
    #[test]
    fn rotated_subdivided_cubes_preserve_convexity_in_single_precision() {
        for n in [4, 6] {
            rotated_cubes(n, true);
        }
    }
    #[test]
    fn rotated_subdivided_cubes_preserve_convexity_in_double_precision() {
        for n in [4, 6] {
            rotated_cubes(n, false);
        }
    }

    #[test]
    fn support_oracle_falls_back_to_scaled_scan_on_extreme_and_large_coordinates() {
        // 1) Extreme coordinates (scale != 1.0): oracle must be bypassed so world[u] - world[0] never overflows.
        let extreme =
            [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z, DVec3::splat(1.)].map(|p| p * 1.0e308);
        let mut called = false;
        let hull = build_with_support(
            &extreme,
            5,
            0.0,
            Some(&mut |_, _, _| {
                called = true;
                None
            }),
        )
        .unwrap();
        assert!(!called);
        assert_eq!(hull.vertices(&extreme), extreme);

        // 2) Large coordinate span where points[0]-relative cancellation exceeds eps:
        // must fall back to face-relative scan even if an oracle would miss via None.
        let far = DVec3::splat(1.0e12);
        let cloud = [
            DVec3::ZERO,
            far,
            far + DVec3::X,
            far + DVec3::Y,
            far + DVec3::Z,
            far + DVec3::new(0.5, 0.5, 0.5),
            far + DVec3::new(1.0, 1.0, 1.0),
        ];
        let mut far_called = false;
        let hull = build_with_support(
            &cloud,
            cloud.len(),
            1.0e-5,
            Some(&mut |_, _, _| {
                far_called = true;
                None
            }),
        )
        .unwrap();
        assert!(!far_called);
        let verts = hull.vertices(&cloud);
        assert!(verts.contains(&cloud[6]));
    }
}
