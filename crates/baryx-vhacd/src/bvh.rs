//! Deterministic median-split BVH for point and triangle queries.
use crate::{concavity::closest_point_on_triangle, hull::compare_dvec3};
use alloc::vec::Vec;
use baryx_foundation::math::{DVec3, Vec3, sqrt_f64};
use core::cmp::Ordering;

struct Node {
    lo: DVec3,
    hi: DVec3,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

impl Node {
    fn dist_sq(&self, p: DVec3) -> f64 {
        (p - p.clamp(self.lo, self.hi)).length_squared()
    }
}

pub(crate) trait BvhItem {
    fn vertices(&self) -> &[DVec3];
    fn centroid(&self) -> DVec3;
    fn tie_cmp(&self, other: &Self) -> Ordering;
}

impl BvhItem for (DVec3, u32) {
    fn vertices(&self) -> &[DVec3] {
        core::slice::from_ref(&self.0)
    }

    fn centroid(&self) -> DVec3 {
        self.0
    }

    fn tie_cmp(&self, other: &Self) -> Ordering {
        self.1.cmp(&other.1)
    }
}

impl BvhItem for [DVec3; 3] {
    fn vertices(&self) -> &[DVec3] {
        self
    }

    fn centroid(&self) -> DVec3 {
        (self[0] + self[1] + self[2]) / 3.0
    }

    fn tie_cmp(&self, other: &Self) -> Ordering {
        compare_dvec3(&self[0], &other[0])
            .then_with(|| compare_dvec3(&self[1], &other[1]))
            .then_with(|| compare_dvec3(&self[2], &other[2]))
    }
}

pub(crate) struct Bvh<T> {
    items: Vec<T>,
    nodes: Vec<Node>,
}

pub(crate) type PointBvh = Bvh<(DVec3, u32)>;
pub(crate) type TriBvh = Bvh<[DVec3; 3]>;

impl<T: BvhItem> Bvh<T> {
    fn build(items: Vec<T>) -> Self {
        let count = items.len();
        let mut bvh = Self {
            items,
            // A split leaves at least four items per child, so the tree has
            // at most two nodes per four items (or one node for a small root).
            nodes: Vec::with_capacity(count.div_ceil(2)),
        };
        if count > 0 {
            bvh.build_node(0, count);
        }
        bvh
    }

    fn build_node(&mut self, start: usize, end: usize) -> u32 {
        let mut lo = DVec3::splat(f64::MAX);
        let mut hi = DVec3::splat(f64::MIN);
        let mut cent_lo = lo;
        let mut cent_hi = hi;
        for item in &self.items[start..end] {
            for &v in item.vertices() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let c = item.centroid();
            cent_lo = cent_lo.min(c);
            cent_hi = cent_hi.max(c);
        }
        let node_idx = self.nodes.len();
        let count = end - start;
        self.nodes.push(Node {
            lo,
            hi,
            left: 0,
            right: 0,
            start: start as u32,
            count: count as u32,
        });
        if count > 8 {
            let span = cent_hi - cent_lo;
            let axis = if span.x >= span.y && span.x >= span.z {
                0
            } else if span.y >= span.z {
                1
            } else {
                2
            };
            self.items[start..end].sort_unstable_by(|a, b| {
                a.centroid().to_array()[axis]
                    .total_cmp(&b.centroid().to_array()[axis])
                    .then_with(|| a.tie_cmp(b))
            });
            let mid = start + count / 2;
            let left = self.build_node(start, mid);
            let right = self.build_node(mid, end);
            let node = &mut self.nodes[node_idx];
            node.count = 0;
            node.left = left;
            node.right = right;
        }
        node_idx as u32
    }
}

impl PointBvh {
    pub(crate) fn from_points(points: &[DVec3], origin: DVec3) -> Self {
        Self::build(
            points
                .iter()
                .enumerate()
                .map(|(i, &p)| (p - origin, i as u32))
                .collect(),
        )
    }

    pub(crate) fn from_vertices(verts: &[Vec3]) -> Self {
        Self::build(
            verts
                .iter()
                .enumerate()
                .map(|(i, &v)| (DVec3::from(v), i as u32))
                .collect(),
        )
    }

    /// Refines a conflict-list maximum, choosing the earliest input on ties.
    pub(crate) fn farthest_above_plane(
        &self,
        normal: DVec3,
        offset: f64,
        eps: f64,
        mut best: Option<(f64, usize)>,
        used: &[bool],
        stack: &mut Vec<u32>,
    ) -> Option<(f64, usize)> {
        stack.clear();
        if !self.nodes.is_empty() {
            stack.push(0);
        }
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            // Each product is maximized independently. Use the same addition
            // and subtraction order as the point score to bound rounded values.
            let corner = DVec3::new(
                if normal.x < 0.0 { node.lo.x } else { node.hi.x },
                if normal.y < 0.0 { node.lo.y } else { node.hi.y },
                if normal.z < 0.0 { node.lo.z } else { node.hi.z },
            );
            if normal.dot(corner) - offset < best.map_or(eps, |(score, _)| score) {
                continue;
            }
            if node.count == 0 {
                stack.push(node.right);
                stack.push(node.left);
                continue;
            }
            let start = node.start as usize;
            for &(point, id) in &self.items[start..start + node.count as usize] {
                let score = normal.dot(point) - offset;
                let id = id as usize;
                if !used.get(id).copied().unwrap_or(false)
                    && score > eps
                    && best.is_none_or(|(d, i)| score > d || (score == d && id < i))
                {
                    best = Some((score, id));
                }
            }
        }
        best
    }

    pub(crate) fn count_t_junctions_on_edge(
        &self,
        u: u32,
        v: u32,
        a: DVec3,
        b: DVec3,
        tol: f64,
        stack: &mut Vec<u32>,
    ) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let ab = b - a;
        let len_sq = ab.length_squared();
        if len_sq <= 0.0 || !len_sq.is_finite() {
            return 0;
        }
        let len = sqrt_f64(len_sq);
        let tol_sq = tol * tol;
        // Require the vertex to stay strictly inside the open edge (more than tol away from endpoints).
        if len <= 2.0 * tol {
            return 0;
        }
        let pad = DVec3::splat(tol);
        let q_lo = a.min(b) - pad;
        let q_hi = a.max(b) + pad;

        stack.clear();
        stack.push(0u32);
        let mut found = 0usize;
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if node.hi.x < q_lo.x
                || node.lo.x > q_hi.x
                || node.hi.y < q_lo.y
                || node.lo.y > q_hi.y
                || node.hi.z < q_lo.z
                || node.lo.z > q_hi.z
            {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for &(p, wid) in &self.items[s..e] {
                    if wid == u || wid == v {
                        continue;
                    }
                    let ap = p - a;
                    let dot = ap.dot(ab);
                    if dot <= 0.0 || dot >= len_sq {
                        continue;
                    }
                    if ap.length_squared() <= tol_sq || (p - b).length_squared() <= tol_sq {
                        continue;
                    }
                    if tol == 0.0 {
                        if ap.cross(ab).length_squared() == 0.0 {
                            found += 1;
                        }
                    } else {
                        let t = dot / len_sq;
                        let proj = a + ab * t;
                        if (p - proj).length_squared() <= tol_sq {
                            found += 1;
                        }
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        found
    }
}

impl TriBvh {
    pub(crate) fn from_triangles(tris: Vec<[DVec3; 3]>) -> Self {
        Self::build(tris)
    }

    pub(crate) fn closest_point(
        &self,
        p: DVec3,
        max_dist_sq: f64,
        stack: &mut Vec<u32>,
    ) -> Option<DVec3> {
        self.nearest::<true>(p, max_dist_sq, stack).1
    }

    pub(crate) fn dist_sq(&self, p: DVec3, stack: &mut Vec<u32>) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        self.nearest::<false>(p, f64::MAX, stack).0
    }

    fn nearest<const KEEP_TIES: bool>(
        &self,
        p: DVec3,
        mut best_d2: f64,
        stack: &mut Vec<u32>,
    ) -> (f64, Option<DVec3>) {
        let mut best_pt = None;
        stack.clear();
        if !self.nodes.is_empty() {
            stack.push(0);
        }
        let within = |distance, bound| distance < bound || (KEEP_TIES && distance == bound);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if !within(node.dist_sq(p), best_d2) {
                continue;
            }
            if node.count > 0 {
                let start = node.start as usize;
                for &tri in &self.items[start..start + node.count as usize] {
                    let q = closest_point_on_triangle(p, tri);
                    let d2 = (q - p).length_squared();
                    if d2 < best_d2
                        || (KEEP_TIES
                            && d2 == best_d2
                            && best_pt.is_none_or(|b| compare_dvec3(&q, &b).is_lt()))
                    {
                        best_d2 = d2;
                        best_pt = Some(q);
                    }
                }
            } else {
                let l = self.nodes[node.left as usize].dist_sq(p);
                let r = self.nodes[node.right as usize].dist_sq(p);
                let (near, far) = if l <= r {
                    ((node.left, l), (node.right, r))
                } else {
                    ((node.right, r), (node.left, l))
                };
                for (child, distance) in [far, near] {
                    if within(distance, best_d2) {
                        stack.push(child);
                    }
                }
            }
        }
        (best_d2, best_pt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noisy_cube_caps_are_outward_and_form_a_closed_sphere() {
        use crate::quickhull::build_with_support;
        use alloc::collections::BTreeMap;
        let mut seed = 913u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(seed) / f64::from(u32::MAX)
        };
        for (accelerated, trials) in [(true, 200), (false, 300)] {
            for trial in 0..trials {
                let mut points = Vec::new();
                for i in 0..60 {
                    let mut p = [random(), random(), random()];
                    p[i % 3] = (i % 2) as f64 + (random() - 0.5) * 4e-5;
                    points.push(DVec3::new(p[0], p[1], p[2]));
                }
                let bvh = PointBvh::from_points(&points, points[0]);
                let mut stack = Vec::new();
                let eps = 1e-5;
                let mut query = |n, h, used: &[bool]| {
                    bvh.farthest_above_plane(n, h, eps, None, used, &mut stack)
                };
                let hull = build_with_support(
                    &points,
                    points.len(),
                    eps,
                    if accelerated { Some(&mut query) } else { None },
                )
                .unwrap();
                let vertices = hull.vertices(&points);
                let mut edges = BTreeMap::new();
                for (id, face) in hull.faces.iter().enumerate() {
                    let [a, b, c] = face.tri;
                    assert!(
                        face.normal.dot(hull.interior - points[a]) < 0.,
                        "trial {trial}"
                    );
                    for &vertex in &vertices {
                        assert!(
                            face.normal.dot(vertex - points[a]) <= 1e-9,
                            "trial {trial}, face {id}, vertex {vertex:?}"
                        );
                    }
                    for edge in [(a, b), (b, c), (c, a)] {
                        assert!(edges.insert(edge, id).is_none());
                    }
                }
                // Every twin exists and every face is reachable through twins.
                let mut seen = alloc::vec![false; hull.faces.len()];
                let mut pending = alloc::vec![0];
                while let Some(id) = pending.pop() {
                    if core::mem::replace(&mut seen[id], true) {
                        continue;
                    }
                    let [a, b, c] = hull.faces[id].tri;
                    pending.extend([edges[&(b, a)], edges[&(c, b)], edges[&(a, c)]]);
                }
                assert!(seen.into_iter().all(|v| v), "trial {trial}");
                assert_eq!(
                    vertices.len() + hull.faces.len(),
                    edges.len() / 2 + 2,
                    "trial {trial}"
                );
            }
        }
    }
    #[test]
    fn zero_distance_projection() {
        let bvh = TriBvh::from_triangles(alloc::vec![[DVec3::ZERO, DVec3::X, DVec3::Y]]);
        assert_eq!(
            bvh.closest_point(DVec3::ZERO, 0., &mut Vec::new()),
            Some(DVec3::ZERO)
        );
    }
    #[test]
    fn voxel_eye_skips_consumed_tie() {
        let pts = [DVec3::X, DVec3::X + DVec3::Y, DVec3::Z, DVec3::ZERO];
        let bvh = PointBvh::from_points(&pts, DVec3::ZERO);
        let used = [true, false, false, false];
        let (_, eye) = bvh
            .farthest_above_plane(DVec3::X, 0., 0., None, &used, &mut Vec::new())
            .unwrap();
        assert!(!used[eye]);
        let pts: Vec<_> = (0..27)
            .map(|i| DVec3::new((i % 3) as f64, ((i / 3) % 3) as f64, (i / 9) as f64))
            .collect();
        let hull = crate::quickhull::build(&pts, pts.len(), 1e-10).unwrap();
        assert!(
            hull.faces
                .iter()
                .all(|f| pts.iter().all(|&p| f.normal.dot(p) - f.offset <= 1e-10))
        );
    }
    #[test]
    fn farthest_plane_query_resolves_ties_across_leaves() {
        let normal = -DVec3::Y;
        let points: Vec<_> = (0..24)
            .map(|i| DVec3::new(f64::from(i), if i % 2 == 0 { -3.0 } else { 1.0 }, 0.0))
            .collect();
        let bvh = PointBvh::from_points(&points, DVec3::ZERO);
        let mut stack = Vec::new();
        assert_eq!(
            bvh.farthest_above_plane(normal, 1.0, 0.5, Some((2.0, 22)), &[], &mut stack),
            Some((2.0, 0))
        );
        assert_eq!(
            bvh.farthest_above_plane(normal, 1.0, 2.0, None, &[], &mut stack),
            None
        );
    }
}
