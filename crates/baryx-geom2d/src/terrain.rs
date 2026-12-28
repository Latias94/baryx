//! One-sided regularly sampled terrain and welded tile loops.
use crate::{
    ChainSegment2d, Manifold2d, Outline2d, PointProjection2d, ProjectPoint2d, QueryHit2d, Shape2d,
    TessellationConfig2d,
    bounds::{slab, valid_box},
    build_chain_segments_2d, collide_shape_2d,
    distance::project_core,
    indexed::ray_edge,
    outline::{emit, local_bounds, local_box},
    precision::wide,
    valid_tf,
};
use alloc::{collections::BTreeSet, vec::Vec};
use baryx_foundation::{
    bvh::{Bvh4Leaf2d, Bvh4Tree2d, CollisionFilter, Ray2d},
    error::PhysicsError,
    math::{Aabb2, Transform2, Vec2, atan2},
    simd::SimdMode,
};

/// A closed boundary with the tile material to the right of each directed edge.
#[derive(Clone, Debug)]
pub struct ChainLoop2d {
    /// Ordered ring without a repeated closing vertex.
    pub vertices: Vec<Vec2>,
    /// One-sided edges with cyclic ghost neighbors.
    pub segments: Vec<ChainSegment2d>,
}
/// Weld adjacent convex tile rings of either orientation. Splits T junctions,
/// cancels opposite edges, and merges straight runs. Overlapping tile interiors
/// are outside this operation's contract.
pub fn compute_chains_2d(
    polygons: &[&[Vec2]],
    weld_tolerance: f32,
) -> Result<Vec<ChainLoop2d>, PhysicsError> {
    if !weld_tolerance.is_finite() || weld_tolerance < 0. {
        return Err(PhysicsError::InvalidParameter);
    }
    let tol = Vec2::splat(weld_tolerance);
    let sq = f64::from(weld_tolerance) * f64::from(weld_tolerance);
    let mut points = Vec::new();
    let mut leaves = Vec::new();
    for &ring in polygons {
        if ring.len() < 3 {
            return Err(PhysicsError::DegenerateShape);
        }
        for &p in ring {
            if !p.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            leaves.push(Bvh4Leaf2d {
                bounds: Aabb2::new(p, p),
                leaf_id: points.len() as u32,
                tie_key: points.len() as u64,
                filter: CollisionFilter::ALL,
            });
            points.push(p)
        }
    }
    let tree = Bvh4Tree2d::try_build_sah(leaves)?;
    let near = |a: Vec2, b: Vec2, visit: &mut dyn FnMut(usize)| {
        tree.query_aabb_with(
            Aabb2::new(a.min(b) - tol, a.max(b) + tol),
            CollisionFilter::ALL,
            SimdMode::Auto,
            |i| visit(i as usize),
        )
    };
    let mut ids = Vec::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        let mut id = i;
        near(p, p, &mut |j| {
            if j < id && ids[j] == j && (wide(p) - wide(points[j])).length_squared() <= sq {
                id = j
            }
        });
        ids.push(id)
    }
    let mut start = 0;
    let mut edges = BTreeSet::new();
    let mut split = Vec::new();
    let mut member = alloc::vec![usize::MAX; points.len()];
    for (ring_id, &ring) in polygons.iter().enumerate() {
        let mut face = ids[start..start + ring.len()].to_vec();
        start += ring.len();
        face.dedup();
        if face.first() == face.last() {
            face.pop();
        }
        let n = face.len();
        if n < 3 {
            return Err(PhysicsError::DegenerateShape);
        }
        let vertex = |i: usize| wide(points[face[i % n]]);
        let mut sign = 0.;
        for i in 0..n {
            let cross = (vertex(i + 1) - vertex(i)).perp_dot(vertex(i + 2) - vertex(i + 1));
            if cross * sign < 0. {
                return Err(PhysicsError::InvalidParameter);
            }
            if cross != 0. {
                sign = cross
            }
        }
        if sign == 0. {
            return Err(PhysicsError::DegenerateShape);
        }
        if sign > 0. {
            face.reverse()
        }
        // Mark welded representatives, which may originate in an earlier tile.
        for &id in &face {
            member[id] = ring_id;
        }
        let mut perimeter = BTreeSet::new();
        for i in 0..n {
            let a = face[i];
            let b = face[(i + 1) % n];
            let x = points[a];
            let y = points[b];
            let e = wide(y) - wide(x);
            split.clear();
            split.push((0., a));
            split.push((1., b));
            near(x, y, &mut |j| {
                if ids[j] != j || j == a || j == b {
                    return;
                }
                let d = wide(points[j]) - wide(x);
                let t = d.dot(e) / e.length_squared();
                let area = e.perp_dot(d);
                if member[j] == ring_id && area != 0. {
                    return;
                }
                if t > 0. && t < 1. && area * area <= sq * e.length_squared() {
                    split.push((t, j))
                }
            });
            split.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for w in split.windows(2) {
                let u = w[0].1;
                let v = w[1].1;
                if !perimeter.remove(&(v, u)) && !perimeter.insert((u, v)) {
                    return Err(PhysicsError::InvalidParameter);
                }
            }
        }
        if perimeter.is_empty() {
            return Err(PhysicsError::DegenerateShape);
        }
        for (u, v) in perimeter {
            if !edges.remove(&(v, u)) && !edges.insert((u, v)) {
                return Err(PhysicsError::InvalidParameter);
            }
        }
    }
    if !polygons.is_empty() && edges.is_empty() {
        return Err(PhysicsError::DegenerateShape);
    }
    let mut loops = Vec::new();
    while let Some((first, mut cur)) = edges.pop_first() {
        let mut prev = first;
        let mut ring = alloc::vec![points[first]];
        while cur != first {
            ring.push(points[cur]);
            let incoming = (points[cur] - points[prev]).normalize_or_zero();
            // At a corner shared by two islands, keep the same material on the right.
            let angle = |i: usize| {
                let d = (points[i] - points[cur]).normalize_or_zero();
                atan2(incoming.perp_dot(d), incoming.dot(d))
            };
            let &(_, next) = edges
                .range((cur, 0)..=(cur, usize::MAX))
                .min_by(|a, b| angle(a.1).total_cmp(&angle(b.1)))
                .ok_or(PhysicsError::InvalidParameter)?;
            edges.remove(&(cur, next));
            prev = cur;
            cur = next;
        }
        let n = ring.len();
        let vertices: Vec<_> = (0..n)
            .filter_map(|i| {
                let a = wide(ring[(i + n - 1) % n]);
                let b = wide(ring[i]);
                let c = wide(ring[(i + 1) % n]);
                let u = b - a;
                let v = c - b;
                (u.perp_dot(v) != 0. || u.dot(v) <= 0.).then_some(ring[i])
            })
            .collect();
        let segments = build_chain_segments_2d(&vertices, true, None, None)?;
        loops.push(ChainLoop2d { vertices, segments })
    }
    Ok(loops)
}

/// Open, upward-facing chain with uniformly spaced local X coordinates.
#[derive(Clone, Debug)]
pub struct HeightField2d {
    heights: Vec<f32>,
    step_x: f32,
    offset: Vec2,
    local_bounds: Aabb2,
}
impl HeightField2d {
    /// Validate samples, spacing and the representability of each column.
    pub fn try_new(
        heights: impl Into<Vec<f32>>,
        step_x: f32,
        offset: Vec2,
    ) -> Result<Self, PhysicsError> {
        let mut h = Self {
            heights: heights.into(),
            step_x,
            offset,
            local_bounds: Aabb2::EMPTY,
        };
        h.local_bounds = h.checked_bounds()?;
        Ok(h)
    }
    /// Untranslated sample heights.
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }
    /// Local distance between samples.
    pub fn step_x(&self) -> f32 {
        self.step_x
    }
    /// Translation of the sample grid.
    pub fn offset(&self) -> Vec2 {
        self.offset
    }
    fn vertex(&self, i: usize) -> Vec2 {
        self.offset + Vec2::new(i as f32 * self.step_x, self.heights[i])
    }
    fn last(&self) -> usize {
        self.heights.len() - 1
    }
    /// Check sample count and all generated chain edges.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        self.checked_bounds().map(|_| ())
    }
    fn checked_bounds(&self) -> Result<Aabb2, PhysicsError> {
        if !self.offset.is_finite() || !self.step_x.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.step_x <= 0. || self.heights.len() < 2 || self.heights.len() > u32::MAX as usize {
            return Err(PhysicsError::InvalidParameter);
        }
        let mut a = self.vertex(0);
        let mut bounds = Aabb2::new(a, a);
        for i in 0..self.last() {
            let b = self.vertex(i + 1);
            crate::Segment2d::try_new(a, b)?;
            if a.x >= b.x {
                return Err(PhysicsError::DegenerateShape);
            }
            bounds = bounds.union(Aabb2::new(b, b));
            a = b;
        }
        Ok(bounds)
    }
    /// World bounds of the cached local box. Tight for axis-aligned poses,
    /// conservative under rotation and empty for an invalid transform.
    pub fn aabb(&self, t: Transform2) -> Aabb2 {
        if !valid_tf(t) {
            return Aabb2::EMPTY;
        }
        let Aabb2 { min, max } = self.local_bounds;
        if t == Transform2::IDENTITY {
            return self.local_bounds;
        }
        let mut b = Aabb2::EMPTY;
        for corner in [min, max, Vec2::new(min.x, max.y), Vec2::new(max.x, min.y)] {
            let v = t.transform_point(corner);
            if !v.is_finite() {
                return Aabb2::EMPTY;
            }
            b = b.union(Aabb2::new(v, v))
        }
        b
    }
    fn columns(&self, b: Aabb2) -> core::ops::Range<usize> {
        // Binary search the rounded coordinates, including both neighbors at a knot.
        let partition = |x: f32, inclusive: bool| {
            let mut lo = 0;
            let mut hi = self.heights.len();
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let q = self.vertex(mid).x;
                if q < x || (inclusive && q == x) {
                    lo = mid + 1
                } else {
                    hi = mid
                }
            }
            lo
        };
        partition(b.min.x, false).saturating_sub(1)..partition(b.max.x, true).min(self.last())
    }
    /// Interpolated local height including the offset. No extrapolation.
    pub fn height_at_x(&self, x: f32) -> Option<f32> {
        if !x.is_finite() {
            return None;
        }
        let p = Vec2::new(x, 0.);
        let i = self.columns(Aabb2::new(p, p)).next()?;
        let a = wide(self.vertex(i));
        let d = wide(self.vertex(i + 1)) - a;
        Some((a.y + d.y * ((x as f64 - a.x) / d.x)) as f32)
    }
    /// First front-facing hit, with original column index.
    pub fn raycast(&self, t: Transform2, r: Ray2d) -> Option<QueryHit2d> {
        if !valid_tf(t)
            || !r.origin.is_finite()
            || !r.dir.is_finite()
            || !r.max_t.is_finite()
            || r.max_t < 0.
        {
            return None;
        }
        let dir = wide(r.dir);
        let (lo, hi) = slab(self.aabb(t), r.origin, dir, r.max_t.into())?;
        let at = |time| wide(r.origin) + dir * time;
        // Step through the rounded column coordinates in ray order. Restrict
        // the interval again on each improvement, retaining both sides of knots.
        let span = |end| self.columns(local_bounds(t, [at(lo), at(end)]));
        let mut columns = span(hi);
        let forward = dir.x * f64::from(t.q.cos) + dir.y * f64::from(t.q.sin) >= 0.;
        let mut best: Option<QueryHit2d> = None;
        while let Some(i) = if forward {
            columns.next()
        } else {
            columns.next_back()
        } {
            let a = t.transform_point(self.vertex(i));
            let b = t.transform_point(self.vertex(i + 1));
            if (wide(b) - wide(a)).perp_dot(dir) < 0.
                && let Some(h) = ray_edge(r, a, b)
                && best.is_none_or(|v| (h.t, i as u32) < (v.t, v.item_index))
            {
                let clipped = span(baryx_foundation::math::min_f64(
                    f64::from(h.t.next_up()),
                    hi,
                ));
                columns.start = columns.start.max(clipped.start);
                columns.end = columns.end.min(clipped.end);
                best = Some(QueryHit2d::new(h, i as u32));
            }
        }
        best
    }
    /// Nearest surface point. Open terrain has no solid interior.
    pub fn project_point(&self, t: Transform2, p: Vec2) -> Option<PointProjection2d> {
        self.project_at(t, p, SimdMode::Auto)
    }
    /// Append clipped world-space terrain edges.
    pub fn get_segments_in_aabb(&self, t: Transform2, b: Aabb2, out: &mut Vec<[Vec2; 2]>) {
        crate::get_segments_in_aabb_2d(self, t, b, TessellationConfig2d::default(), out)
    }
}
impl ProjectPoint2d for HeightField2d {
    fn project_at(&self, t: Transform2, p: Vec2, _: SimdMode) -> Option<PointProjection2d> {
        if !valid_tf(t) || !p.is_finite() {
            return None;
        }
        let p = t.q.inv_rotate(p - t.p);
        // Start at the nearest column and expand both ways until even the
        // horizontal distance alone exceeds the current best distance.
        let pivot = self.columns(Aabb2::new(p, p)).start.min(self.last() - 1);
        let mut best: Option<PointProjection2d> = None;
        let mut visit = |i: usize| {
            let a = self.vertex(i);
            let b = self.vertex(i + 1);
            if best.is_some_and(|h| a.x - p.x > h.distance || p.x - b.x > h.distance) {
                return false;
            }
            if let Some(h) = project_core(&[a, b], 0., p, i as u32)
                && best.is_none_or(|v| (h.distance, h.subshape_id) < (v.distance, v.subshape_id))
            {
                best = Some(h)
            }
            true
        };
        for i in pivot..self.last() {
            if !visit(i) {
                break;
            }
        }
        for i in (0..pivot).rev() {
            if !visit(i) {
                break;
            }
        }
        best?.transformed(t)
    }
}
impl Outline2d for HeightField2d {
    fn append_outline(
        &self,
        t: Transform2,
        r: Option<Aabb2>,
        _: TessellationConfig2d,
        out: &mut Vec<[Vec2; 2]>,
    ) {
        if !valid_tf(t) {
            return;
        }
        for i in r.map_or(0..self.last(), |b| self.columns(local_box(t, b))) {
            emit(t, r, self.vertex(i), self.vertex(i + 1), out)
        }
    }
}
/// Replace output with (column, manifold) contacts in column order. Normals
/// point from the query shape to the one-sided ghost-connected terrain.
pub fn collide_shape_heightfield_2d(
    s: &Shape2d,
    t: Transform2,
    h: &HeightField2d,
    terrain: Transform2,
    margin: f32,
    mode: SimdMode,
    out: &mut Vec<(u32, Manifold2d)>,
) {
    out.clear();
    if !valid_tf(t)
        || !valid_tf(terrain)
        || s.validate().is_err()
        || !margin.is_finite()
        || margin < 0.
    {
        return;
    }
    let b = s.compute_aabb(t);
    if !valid_box(b) {
        return;
    }
    let pad = Vec2::splat(margin);
    for i in h.columns(local_box(terrain, Aabb2::new(b.min - pad, b.max + pad))) {
        if let Ok(edge) = ChainSegment2d::try_new(
            h.vertex(i.saturating_sub(1)),
            h.vertex(i),
            h.vertex(i + 1),
            h.vertex((i + 2).min(h.last())),
        ) {
            let m = collide_shape_2d(s, t, &Shape2d::ChainSegment(edge), terrain, margin, mode);
            if m.point_count > 0 {
                out.push((i as u32, m))
            }
        }
    }
}
