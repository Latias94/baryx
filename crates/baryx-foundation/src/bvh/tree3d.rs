//! 3D 4-wide `Bvh4` tree: binned-SAH builder, chunk-local `f64` BLAS, 4-wide SIMD ray/AABB queries,
//! single-pass deterministic tie-breaking, and zero-duplicate dual-tree BVTT (ADR-0005).

use crate::error::PhysicsError;
use alloc::sync::Arc;
use alloc::vec::Vec;

use super::node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node3d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT, IS_LEAF_BIT,
};
use super::slab::{PreparedSweep3d, padded_limit};
use crate::math::{
    Aabb3, DVec3, Vec3, canonicalize_zero_f32, max_f32, max_f64, min_f32, narrow_down_f32,
    narrow_up_f32,
};
use crate::simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4};

const SAH_BINS: usize = 8;
const MAX_SAH_DEPTH: usize = 12;
use super::{TraversalStack, VisitControl, visit_ordered};

/// Input leaf descriptor for [`crate::bvh::Bvh4Tree3d::build_sah`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Bvh4Leaf3d {
    /// Leaf world or chunk-local AABB.
    pub bounds: Aabb3,
    /// Caller-owned leaf identifier (e.g. `ShapeId.index` or triangle cluster index).
    pub leaf_id: u32,
    /// Deterministic tie-breaking key for equidistant spatial queries.
    pub tie_key: u64,
    /// Bilateral 32-bit collision filter for internal subtree pruning.
    pub filter: CollisionFilter,
}

/// 3D ray for `Bvh4` slab traversal.
#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct Ray3d {
    /// Ray origin.
    pub origin: Vec3,
    /// Ray direction (need not be unit length; `t` is measured in multiples of `dir`).
    pub dir: Vec3,
    /// Maximum ray parameter `t` (`>= 0.0`).
    pub max_t: f32,
}

const _: () = {
    use ::core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Ray3d>() == 28);
    assert!(align_of::<Ray3d>() == 4);
    assert!(offset_of!(Ray3d, origin) == 0);
    assert!(offset_of!(Ray3d, dir) == 12);
    assert!(offset_of!(Ray3d, max_t) == 24);
};

/// Deterministic nearest AABB hit returned by [`crate::bvh::Bvh4Tree3d::cast_ray`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayHit3d {
    /// Entry parameter `t` in `[0.0, ray.max_t]`.
    pub t: f32,
    /// Winning leaf identifier.
    pub leaf_id: u32,
    /// Winning leaf tie-break key.
    pub tie_key: u64,
}

/// Reusable scratch buffers allowing zero-allocation steady-state 3D `Bvh4` rebuilds.
#[derive(Clone, Debug, Default)]
pub struct Bvh4BuildScratch3d {
    indices: Vec<u32>,
    left_buf: Vec<u32>,
    right_buf: Vec<u32>,
}

/// Shared static and dynamic 3D 4-wide `Bvh4` tree.
#[derive(Clone, Debug, Default)]
pub struct Bvh4Tree3d {
    pub(super) dynamic: bool,
    pub(super) nodes: Vec<Bvh4Node3d>,
    /// Cold per-node `filters` touched only when `!ALL_FILTERS_OPEN_BIT`.
    pub(super) node_filters: Vec<[u32; 4]>,
    pub(super) leaves: Vec<Bvh4Leaf3d>,
    pub(super) root_bounds: Aabb3,
    pub(super) root_filter: CollisionFilter,
}

impl Bvh4Tree3d {
    /// Build a hierarchy after checking index and allocation limits.
    pub fn try_build_sah(leaves: Vec<Bvh4Leaf3d>) -> Result<Self, PhysicsError> {
        let mut tree = Self::default();
        tree.try_rebuild_sah_with_scratch(&leaves, &mut Bvh4BuildScratch3d::default())?;
        Ok(tree)
    }
    /// Reserve the full build before discarding the current hierarchy.
    pub fn try_rebuild_sah_with_scratch(
        &mut self,
        leaves: &[Bvh4Leaf3d],
        scratch: &mut Bvh4BuildScratch3d,
    ) -> Result<(), PhysicsError> {
        self.reserve_build(leaves.len(), scratch)?;
        self.rebuild_sah_with_scratch(leaves, scratch);
        Ok(())
    }
    fn reserve_build(
        &mut self,
        count: usize,
        scratch: &mut Bvh4BuildScratch3d,
    ) -> Result<(), PhysicsError> {
        if count > CHILD_INDEX_MASK as usize / 2 {
            return Err(PhysicsError::CapacityExceeded);
        }
        fn reserve<T>(v: &mut Vec<T>, count: usize) -> Result<(), PhysicsError> {
            v.try_reserve(count.saturating_sub(v.len()))
                .map_err(|_| PhysicsError::CapacityExceeded)
        }
        // Each internal node branches at least twice except a single-leaf root.
        reserve(&mut self.nodes, count)?;
        reserve(&mut self.node_filters, count)?;
        reserve(&mut self.leaves, count)?;
        reserve(&mut scratch.indices, count)?;
        reserve(&mut scratch.left_buf, count)?;
        reserve(&mut scratch.right_buf, count)
    }

    /// Builds a DFS-ordered 3D `Bvh4` tree using an 8-bin SAH splitter.
    pub fn build_sah(leaves: Vec<Bvh4Leaf3d>) -> Self {
        let mut tree = Self::default();
        let mut scratch = Bvh4BuildScratch3d::default();
        tree.rebuild_sah_with_scratch(&leaves, &mut scratch);
        tree
    }

    /// Rebuilds this tree in-place using reusable `scratch`, performing zero steady-state
    /// heap allocations once capacities are warmed.
    pub fn rebuild_sah_with_scratch(
        &mut self,
        input_leaves: &[Bvh4Leaf3d],
        scratch: &mut Bvh4BuildScratch3d,
    ) {
        assert!(
            input_leaves.len() <= (CHILD_INDEX_MASK as usize) / 2,
            "Bvh4Tree3d leaf count exceeds 29-bit index space"
        );
        self.dynamic = false;
        self.nodes.clear();
        self.node_filters.clear();
        self.leaves.clear();
        if input_leaves.is_empty() {
            self.root_bounds = Aabb3::EMPTY;
            self.root_filter = CollisionFilter::NONE;
            return;
        }
        let est_nodes = input_leaves.len().div_ceil(3).max(1);
        if self.nodes.capacity() < est_nodes {
            self.nodes.reserve(est_nodes - self.nodes.len());
        }
        if self.node_filters.capacity() < est_nodes {
            self.node_filters
                .reserve(est_nodes - self.node_filters.len());
        }
        scratch.indices.clear();
        scratch.indices.reserve(input_leaves.len());
        for i in 0..input_leaves.len() {
            scratch.indices.push(i as u32);
        }
        let ((root_bounds, root_filter), _) = build_node_3d(
            input_leaves,
            &mut scratch.indices,
            0,
            0,
            &mut self.nodes,
            &mut self.node_filters,
            &mut scratch.left_buf,
            &mut scratch.right_buf,
        );
        self.leaves.reserve(input_leaves.len());
        for &idx in &scratch.indices {
            self.leaves.push(input_leaves[idx as usize]);
        }
        self.root_bounds = root_bounds;
        self.root_filter = root_filter;
    }

    /// Number of stored leaves.
    #[inline(always)]
    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    /// Number of internal 128B `Bvh4Node3d` nodes.
    #[inline(always)]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Union bounding box of all leaves in this tree.
    #[inline(always)]
    pub fn root_bounds(&self) -> Aabb3 {
        self.root_bounds
    }

    /// Union bilateral filter of all leaves in this tree.
    #[inline(always)]
    pub fn root_filter(&self) -> CollisionFilter {
        self.root_filter
    }

    /// Returns stored leaves in DFS order.
    #[inline(always)]
    pub fn leaves(&self) -> &[Bvh4Leaf3d] {
        &self.leaves
    }

    /// Returns hot 128B `Bvh4Node3d` slice.
    #[inline(always)]
    pub fn nodes(&self) -> &[Bvh4Node3d] {
        &self.nodes
    }

    /// 4-wide SIMD AABB overlap query invoking `visit` for each matching `leaf_id` with zero alloc.
    pub fn query_aabb_with<F>(
        &self,
        aabb: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: F,
    ) where
        F: FnMut(u32),
    {
        if self.nodes.is_empty()
            || !aabb.min.is_finite()
            || !aabb.max.is_finite()
            || !self.root_filter.matches(filter)
            || !self.root_bounds.intersects(aabb)
        {
            return;
        }
        dispatch_simd4(
            mode,
            AabbQuery3d {
                tree: self,
                aabb,
                filter,
                visit: &mut visit,
            },
        );
    }

    /// 4-wide SIMD AABB overlap query with internal-node bilateral 32-bit filter pruning.
    pub fn query_aabb(
        &self,
        aabb: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<u32>,
    ) {
        self.query_aabb_with(aabb, filter, mode, |id| out.push(id));
    }

    /// 4-wide SIMD raycast against leaf AABBs with internal-node bilateral pruning and
    /// single-pass deterministic tie-breaking (`node_t_min > best_t`, ADR-0005).
    ///
    /// `leaf_eval` allows callers to refine leaf hits (e.g. exact shape raycast) or return
    /// `Some(aabb_t)` for AABB-only hits.
    pub fn cast_ray<F>(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        mode: SimdMode,
        leaf_eval: F,
    ) -> Option<RayHit3d>
    where
        F: FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    {
        self.cast_ray_bounded(ray, ray.max_t, filter, mode, leaf_eval)
    }

    /// Prune against a prior best distance while preserving the ray's refinement interval.
    pub fn cast_ray_bounded<F>(
        &self,
        ray: Ray3d,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: F,
    ) -> Option<RayHit3d>
    where
        F: FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    {
        let mut best = None;
        self.visit_ray_bounded::<true>(ray, ray.origin, limit, filter, mode, |leaf, entry, max| {
            record_hit(&mut best, leaf, leaf_eval(leaf, entry, max), max)
        });
        best.filter(|hit| hit.t <= limit)
    }

    /// Visits ray candidates in front-to-back sibling order. The callback receives
    /// the leaf, conservative slab entry and current maximum t. Only leaves
    /// intersecting the closed ray interval reach the callback.
    pub fn visit_ray(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Bvh4Leaf3d, f32, f32) -> VisitControl,
    ) {
        self.visit_ray_bounded::<false>(ray, ray.origin, ray.max_t, filter, mode, visit);
    }

    /// Visits leaves by increasing squared point-to-box distance within each node.
    /// The callback receives the leaf, squared distance and current squared limit.
    pub fn visit_closest_point(
        &self,
        point: Vec3,
        max_dist_sq: f32,
        filter: CollisionFilter,
        visit: impl FnMut(&Bvh4Leaf3d, f32, f32) -> VisitControl,
    ) {
        if self.nodes.is_empty()
            || !point.is_finite()
            || max_dist_sq.is_nan()
            || max_dist_sq < 0.0
            || !self.root_filter.matches(filter)
        {
            return;
        }
        visit_ordered(
            &self.leaves,
            max_dist_sq,
            core::convert::identity,
            |index, _| {
                let ids = self.nodes[index].child_id;
                let mut distances = [0.0; 4];
                let mut mask = 0;
                for (slot, &id) in ids.iter().enumerate() {
                    if id != EMPTY_SLOT && self.slot_filter(index, slot).matches(filter) {
                        let b = self.slot_aabb(index, slot);
                        let q = point.max(b.min).min(b.max);
                        distances[slot] = super::distance_lower_bound([
                            (q.x, point.x),
                            (q.y, point.y),
                            (q.z, point.z),
                        ]);
                        mask |= 1 << slot;
                    }
                }
                (ids, distances, mask)
            },
            visit,
        );
    }

    fn visit_ray_bounded<const ROUNDED_HITS: bool>(
        &self,
        ray: Ray3d,
        upper: Vec3,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Bvh4Leaf3d, f32, f32) -> VisitControl,
    ) {
        let mut tied_entry = None;
        self.visit_candidates(ray, upper, limit, filter, mode, |leaf, _, max| {
            let b = leaf.bounds;
            let Some((entry, _)) = super::slab::ray_interval(
                [
                    (f64::from(ray.origin.x), f64::from(upper.x)),
                    (f64::from(ray.origin.y), f64::from(upper.y)),
                    (f64::from(ray.origin.z), f64::from(upper.z)),
                ],
                [
                    f64::from(ray.dir.x),
                    f64::from(ray.dir.y),
                    f64::from(ray.dir.z),
                ],
                [(b.min.x, b.max.x), (b.min.y, b.max.y), (b.min.z, b.max.z)],
                f64::from(ray.max_t),
                0.,
            ) else {
                return VisitControl::Continue;
            };
            // Only refined hits compete in f32 rounding bins. A visitor's
            // explicit clip is a closed endpoint in the original interval.
            if !super::slab::within_clip::<ROUNDED_HITS>(entry, crate::math::min_f32(max, limit))
                && tied_entry != Some(entry)
            {
                return VisitControl::Continue;
            }
            // Keep equal exact entries eligible when refinement returns the
            // directed lower neighbor itself. External clips never get widened.
            let lower = canonicalize_zero_f32(narrow_down_f32(entry));
            let control = visit(leaf, lower, max);
            if ROUNDED_HITS
                && let VisitControl::Clip(t) = control
                && t < max
                && t >= 0.
            {
                tied_entry = (t == lower).then_some(entry);
            }
            control
        });
    }

    fn visit_candidates(
        &self,
        ray: Ray3d,
        upper: Vec3,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Bvh4Leaf3d, f32, f32) -> VisitControl,
    ) {
        if self.nodes.is_empty()
            || !limit.is_finite()
            || limit < 0.0
            || !ray.origin.is_finite()
            || !ray.dir.is_finite()
            || !ray.max_t.is_finite()
            || ray.max_t < 0.0
            || !self.root_filter.matches(filter)
        {
            return;
        }
        dispatch_simd4(
            mode,
            RayQuery3d {
                upper,
                limit,
                tree: self,
                ray,
                filter,
                visit,
            },
        );
    }

    /// 4-wide SIMD Minkowski-inflated AABB sweep traversal visiting candidate leaf IDs
    /// nearest-first within each node.
    ///
    /// At parameter `t` in `[0.0, max_t]`, the moving box occupies
    /// `[bounds.min + t * dir, bounds.max + t * dir]`. Returning `Some(next_limit)` from
    /// `refine` tightens the conservative upper bound on `t` to prune farther subtrees.
    pub fn visit_aabb_sweep_closest<F>(
        &self,
        bounds: Aabb3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        refine: F,
    ) where
        F: FnMut(u32) -> Option<f32>,
    {
        if self.nodes.is_empty()
            || !bounds.min.is_finite()
            || !bounds.max.is_finite()
            || bounds.min.x > bounds.max.x
            || bounds.min.y > bounds.max.y
            || bounds.min.z > bounds.max.z
            || !dir.is_finite()
            || !max_t.is_finite()
            || max_t < 0.0
            || !self.root_filter.matches(filter)
        {
            return;
        }
        dispatch_simd4(
            mode,
            ClosestAabbSweep3d {
                nodes: &self.nodes,
                node_filters: &self.node_filters,
                leaves: &self.leaves,
                root_bounds: self.root_bounds,
                bounds,
                dir,
                max_t,
                filter,
                refine,
            },
        );
    }

    /// 4-wide SIMD Minkowski-inflated AABB sweep returning the deterministic nearest hit.
    ///
    /// `leaf_eval` receives `(leaf, entry_t, best_t)` and returns the refined hit parameter
    /// in `[0.0, best_t]`, or `None` on a leaf miss.
    pub fn cast_aabb_sweep<F>(
        &self,
        bounds: Aabb3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: F,
    ) -> Option<RayHit3d>
    where
        F: FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    {
        if !bounds.max.is_finite()
            || bounds.min.x > bounds.max.x
            || bounds.min.y > bounds.max.y
            || bounds.min.z > bounds.max.z
        {
            return None;
        }
        let mut best = None;
        self.visit_ray_bounded::<true>(
            Ray3d {
                origin: bounds.min,
                dir,
                max_t,
            },
            bounds.max,
            max_t,
            filter,
            mode,
            |leaf, entry, max| record_hit(&mut best, leaf, leaf_eval(leaf, entry, max), max),
        );
        best
    }

    /// Zero-duplicate self-overlap BVTT across unordered child pairs `(0 <= i < j < 4)`.
    ///
    /// Emits canonical `(min_leaf_id, max_leaf_id)` pairs passing bilateral filter checks.
    pub fn query_self_pairs(&self, out: &mut Vec<(u32, u32)>) {
        if self.nodes.is_empty() {
            return;
        }
        self.self_pairs_node(0, out);
    }

    /// Zero-duplicate cross-tree BVTT between `self` and `other` with bilateral filter pruning.
    pub fn query_cross_pairs(&self, other: &Self, out: &mut Vec<(u32, u32)>) {
        if self.nodes.is_empty()
            || other.nodes.is_empty()
            || !self.root_filter.matches(other.root_filter)
            || !self.root_bounds.intersects(other.root_bounds)
        {
            return;
        }
        self.cross_nodes(0, other, 0, out);
    }

    fn slot_filter(&self, node_idx: usize, slot: usize) -> CollisionFilter {
        let cid = self.nodes[node_idx].child_id[slot];
        let filters = if (cid & ALL_FILTERS_OPEN_BIT) != 0 {
            u32::MAX
        } else {
            self.node_filters[node_idx][slot]
        };
        CollisionFilter::new(self.nodes[node_idx].memberships[slot], filters)
    }

    fn slot_aabb(&self, node_idx: usize, slot: usize) -> Aabb3 {
        let n = &self.nodes[node_idx];
        Aabb3::new(
            Vec3::new(n.min_x[slot], n.min_y[slot], n.min_z[slot]),
            Vec3::new(n.max_x[slot], n.max_y[slot], n.max_z[slot]),
        )
    }

    fn self_pairs_node(&self, node_idx: usize, out: &mut Vec<(u32, u32)>) {
        let node = &self.nodes[node_idx];
        // Recurse into internal children first.
        for &cid in &node.child_id {
            if cid != EMPTY_SLOT && (cid & IS_LEAF_BIT) == 0 {
                self.self_pairs_node((cid & CHILD_INDEX_MASK) as usize, out);
            }
        }
        // Test the 6 unordered child pairs (i < j) -> strictly zero duplicates.
        for i in 0..4 {
            let ci = node.child_id[i];
            if ci == EMPTY_SLOT {
                continue;
            }
            let fi = self.slot_filter(node_idx, i);
            let bi = self.slot_aabb(node_idx, i);
            for (j, &cj) in node.child_id.iter().enumerate().skip(i + 1) {
                if cj == EMPTY_SLOT {
                    continue;
                }
                let fj = self.slot_filter(node_idx, j);
                if !fi.matches(fj) {
                    continue;
                }
                let bj = self.slot_aabb(node_idx, j);
                if !bi.intersects(bj) {
                    continue;
                }
                self.collide_pair_slots(ci, bi, fi, self, cj, bj, fj, true, out);
            }
        }
    }

    fn cross_nodes(&self, idx_a: usize, other: &Self, idx_b: usize, out: &mut Vec<(u32, u32)>) {
        let na = &self.nodes[idx_a];
        let nb = &other.nodes[idx_b];
        for (i, &ci) in na.child_id.iter().enumerate() {
            if ci == EMPTY_SLOT {
                continue;
            }
            let fi = self.slot_filter(idx_a, i);
            let bi = self.slot_aabb(idx_a, i);
            for (j, &cj) in nb.child_id.iter().enumerate() {
                if cj == EMPTY_SLOT {
                    continue;
                }
                let fj = other.slot_filter(idx_b, j);
                if !fi.matches(fj) {
                    continue;
                }
                let bj = other.slot_aabb(idx_b, j);
                if !bi.intersects(bj) {
                    continue;
                }
                self.collide_pair_slots(ci, bi, fi, other, cj, bj, fj, false, out);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collide_pair_slots(
        &self,
        ci: u32,
        bi: Aabb3,
        fi: CollisionFilter,
        other: &Self,
        cj: u32,
        bj: Aabb3,
        fj: CollisionFilter,
        canonicalize_order: bool,
        out: &mut Vec<(u32, u32)>,
    ) {
        let i_leaf = (ci & IS_LEAF_BIT) != 0;
        let j_leaf = (cj & IS_LEAF_BIT) != 0;
        let idx_i = (ci & CHILD_INDEX_MASK) as usize;
        let idx_j = (cj & CHILD_INDEX_MASK) as usize;

        match (i_leaf, j_leaf) {
            (true, true) => {
                let a = self.leaves[idx_i].leaf_id;
                let b = other.leaves[idx_j].leaf_id;
                if canonicalize_order && a > b {
                    out.push((b, a));
                } else {
                    out.push((a, b));
                }
            }
            (true, false) => {
                self.collide_leaf_vs_node(
                    idx_i,
                    bi,
                    fi,
                    other,
                    idx_j,
                    canonicalize_order,
                    false,
                    out,
                );
            }
            (false, true) => {
                other.collide_leaf_vs_node(
                    idx_j,
                    bj,
                    fj,
                    self,
                    idx_i,
                    canonicalize_order,
                    true,
                    out,
                );
            }
            (false, false) => {
                if bi.half_area() >= bj.half_area() {
                    let na = &self.nodes[idx_i];
                    for (slot, &c) in na.child_id.iter().enumerate() {
                        if c == EMPTY_SLOT {
                            continue;
                        }
                        let f = self.slot_filter(idx_i, slot);
                        if !f.matches(fj) {
                            continue;
                        }
                        let b = self.slot_aabb(idx_i, slot);
                        if b.intersects(bj) {
                            self.collide_pair_slots(
                                c,
                                b,
                                f,
                                other,
                                cj,
                                bj,
                                fj,
                                canonicalize_order,
                                out,
                            );
                        }
                    }
                } else {
                    let nb = &other.nodes[idx_j];
                    for (slot, &c) in nb.child_id.iter().enumerate() {
                        if c == EMPTY_SLOT {
                            continue;
                        }
                        let f = other.slot_filter(idx_j, slot);
                        if !fi.matches(f) {
                            continue;
                        }
                        let b = other.slot_aabb(idx_j, slot);
                        if bi.intersects(b) {
                            self.collide_pair_slots(
                                ci,
                                bi,
                                fi,
                                other,
                                c,
                                b,
                                f,
                                canonicalize_order,
                                out,
                            );
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collide_leaf_vs_node(
        &self,
        leaf_slot: usize,
        leaf_aabb: Aabb3,
        leaf_filter: CollisionFilter,
        other: &Self,
        node_idx: usize,
        canonicalize_order: bool,
        swapped: bool,
        out: &mut Vec<(u32, u32)>,
    ) {
        let mut stack = TraversalStack::<usize>::new();
        stack.push(node_idx);
        let leaf_id = self.leaves[leaf_slot].leaf_id;

        while let Some(cur) = stack.pop() {
            let node = &other.nodes[cur];
            for (slot, &cid) in node.child_id.iter().enumerate() {
                if cid == EMPTY_SLOT {
                    continue;
                }
                let f = other.slot_filter(cur, slot);
                if !leaf_filter.matches(f) {
                    continue;
                }
                let b = other.slot_aabb(cur, slot);
                if !leaf_aabb.intersects(b) {
                    continue;
                }
                if (cid & IS_LEAF_BIT) != 0 {
                    let other_id = other.leaves[(cid & CHILD_INDEX_MASK) as usize].leaf_id;
                    let (a, b_id) = if swapped {
                        (other_id, leaf_id)
                    } else {
                        (leaf_id, other_id)
                    };
                    if canonicalize_order && a > b_id {
                        out.push((b_id, a));
                    } else {
                        out.push((a, b_id));
                    }
                } else {
                    stack.push((cid & CHILD_INDEX_MASK) as usize);
                }
            }
        }
    }
}

/// Closest deterministic 3D raycast hit with full `f64` global distance (ADR-0011).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayHit3dF64 {
    /// Global distance along the caller's ray direction in `f64`.
    pub t: f64,
    /// Winning leaf identifier.
    pub leaf_id: u32,
    /// Deterministic tie-breaking key.
    pub tie_key: u64,
}

/// Immutable `Arc`-sharable static terrain chunk BLAS in chunk-local `f32` coordinates anchored
/// to a global discrete `f64` chunk origin (ADR-0002, ADR-0005).
#[derive(Clone, Debug)]
pub struct StaticChunkBvh4_3d {
    /// Global discrete chunk origin (`f64`, e.g. 256 m aligned grid).
    pub origin: DVec3,
    /// Chunk-local immutable `Bvh4` built off-thread via binned SAH.
    pub tree: Arc<Bvh4Tree3d>,
}

impl StaticChunkBvh4_3d {
    /// Whether the local hierarchy was built as an immutable static BLAS.
    pub fn is_static_blas(&self) -> bool {
        !self.tree.dynamic
    }
    /// Validates a prebuilt static hierarchy before mounting it at a world origin.
    pub fn try_from_tree(origin: DVec3, tree: Arc<Bvh4Tree3d>) -> Result<Self, PhysicsError> {
        if !origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let chunk = Self { origin, tree };
        if !chunk.is_static_blas() {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok(chunk)
    }
    /// Prepares an immutable static chunk BLAS completely off-thread.
    pub fn prepare(origin: DVec3, local_leaves: Vec<Bvh4Leaf3d>) -> Self {
        Self {
            origin,
            tree: Arc::new(Bvh4Tree3d::build_sah(local_leaves)),
        }
    }

    /// World-space conservative `f32` bounding box for static TLAS insertion.
    #[inline]
    pub fn world_bounds_f32(&self) -> Aabb3 {
        Aabb3::from_f64_offset(self.tree.root_bounds(), self.origin)
    }

    /// Executes an `f64`-origin raycast by subtracting `self.origin` in `f64` before `f32` BLAS
    /// traversal (for near-chunk rays; use [`Self::cast_ray_f64_rebased`] for far rays >1 km).
    pub fn cast_ray_f64<F>(
        &self,
        world_origin: DVec3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        leaf_eval: F,
    ) -> Option<RayHit3d>
    where
        F: FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    {
        if !self.origin.is_finite() {
            return None;
        }
        let local_ray = Ray3d {
            origin: world_origin.sub_to_f32(self.origin),
            dir,
            max_t,
        };
        self.tree.cast_ray(local_ray, filter, mode, leaf_eval)
    }

    /// Visits nearby ray candidates after subtracting the chunk origin in f64.
    /// Entries and clips use the original ray parameter.
    pub fn visit_ray_f64(
        &self,
        world_origin: DVec3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Bvh4Leaf3d, f32, f32) -> VisitControl,
    ) {
        if !self.origin.is_finite() {
            return;
        }
        let local_ray = Ray3d {
            origin: world_origin.sub_to_f32(self.origin),
            dir,
            max_t,
        };
        self.tree.visit_ray(local_ray, filter, mode, visit);
    }

    /// Executes an `f64` raycast that clips to the chunk's `f64` entry interval `t_enter`, rebases
    /// the local ray origin near the chunk for sub-millimeter `f32` SIMD BLAS traversal, and
    /// reconstructs `t_global = t_enter + t_local` in `f64` (ADR-0011).
    ///
    /// `leaf_eval` receives `(leaf, rebased_local_origin, local_entry_t, local_best_t)` and
    /// returns the exact local hit distance relative to `rebased_local_origin`.
    pub fn cast_ray_f64_rebased<F>(
        &self,
        world_origin: DVec3,
        dir: Vec3,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: F,
    ) -> Option<RayHit3dF64>
    where
        F: FnMut(&Bvh4Leaf3d, Vec3, f32, f32) -> Option<f32>,
    {
        let mut best = super::slab::RebasedBest::default();
        self.visit_ray_f64_rebased_with_base(
            world_origin,
            dir,
            max_t,
            filter,
            mode,
            |leaf, origin, entry, limit, base| {
                best.record(
                    base,
                    leaf_eval(leaf, origin, entry, limit),
                    limit,
                    max_t,
                    leaf.tie_key,
                    leaf.leaf_id,
                )
            },
        )?;
        let (t, tie_key, leaf_id) = best.finish()?;
        Some(RayHit3dF64 {
            t,
            tie_key,
            leaf_id,
        })
    }

    /// Visits distant ray candidates and returns the global parameter of the
    /// rebased origin, or None if the ray could not be rebased. Entries, limits
    /// and clips are local to the supplied origin. Add the returned offset to
    /// a refined local parameter in f64 to obtain its global value.
    /// If the moving span exceeds f32 range, each leaf gets its own origin at
    /// entry. The returned base then corresponds to Stop or the last accepted
    /// Clip, falling back to the chunk start when the visitor only continues.
    pub fn visit_ray_f64_rebased(
        &self,
        world_origin: DVec3,
        dir: Vec3,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Bvh4Leaf3d, Vec3, f32, f32) -> VisitControl,
    ) -> Option<f64> {
        self.visit_ray_f64_rebased_with_base(
            world_origin,
            dir,
            max_t,
            filter,
            mode,
            |leaf, origin, entry, limit, _| visit(leaf, origin, entry, limit),
        )
    }

    /// Like [Self::visit_ray_f64_rebased], passing the global base time as the
    /// final argument on each visit. Use this to reconstruct every candidate's
    /// time even when the chunk spans more than one local parameter range.
    pub fn visit_ray_f64_rebased_with_base(
        &self,
        world_origin: DVec3,
        dir: Vec3,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Bvh4Leaf3d, Vec3, f32, f32, f64) -> VisitControl,
    ) -> Option<f64> {
        if !world_origin.is_finite()
            || !self.origin.is_finite()
            || !dir.is_finite()
            || !max_t.is_finite()
            || max_t < 0.0
            || self.tree.leaves.is_empty()
        {
            return None;
        }
        let rel = DVec3::new(
            world_origin.x - self.origin.x,
            world_origin.y - self.origin.y,
            world_origin.z - self.origin.z,
        );
        let d64 = DVec3::new(dir.x as f64, dir.y as f64, dir.z as f64);
        let rb = self.tree.root_bounds();
        // Pad the chunk root slightly in f64 so grazing entries never miss before rebasing.
        let pad = 1.0e-3_f64;
        let orig_arr = [rel.x, rel.y, rel.z].map(|x| (x, x));
        let dir_arr = [d64.x, d64.y, d64.z];
        let (t_enter, t_exit) = super::slab::ray_interval(
            orig_arr,
            dir_arr,
            [
                (rb.min.x, rb.max.x),
                (rb.min.y, rb.max.y),
                (rb.min.z, rb.max.z),
            ],
            max_t,
            pad,
        )?;
        let t_enter = super::slab::rebase_start(t_enter, max_t);
        let mut local_max_t = super::slab::local_limit(t_enter, t_exit, max_t, pad);
        if dir == Vec3::ZERO {
            local_max_t = crate::math::min_f32(local_max_t, f32::MAX);
        }
        let [x, y, z] =
            core::array::from_fn(|i| super::slab::rebase_axis(orig_arr[i].0, dir_arr[i], t_enter));
        let rebased_origin = Vec3::new(x.0, y.0, z.0);
        let query = Aabb3::new(Vec3::new(x.1, y.1, z.1), Vec3::new(x.2, y.2, z.2));
        if !local_max_t.is_finite() || !query.min.is_finite() || !query.max.is_finite() {
            return Some(super::slab::visit_wide(
                orig_arr,
                dir_arr,
                t_enter,
                max_t,
                |index, slot| {
                    let id = self.tree.nodes[index].child_id[slot];
                    if id == EMPTY_SLOT || !self.tree.slot_filter(index, slot).matches(filter) {
                        return None;
                    }
                    let b = self.tree.slot_aabb(index, slot);
                    Some((
                        id,
                        [(b.min.x, b.max.x), (b.min.y, b.max.y), (b.min.z, b.max.z)],
                    ))
                },
                |index, point, limit, base| {
                    visit(
                        &self.tree.leaves[index],
                        Vec3::new(point[0], point[1], point[2]),
                        0.,
                        limit,
                        base,
                    )
                },
            ));
        }
        let ray = Ray3d {
            origin: query.min,
            dir,
            max_t: local_max_t,
        };
        self.tree.visit_candidates(
            ray,
            query.max,
            local_max_t,
            filter,
            mode,
            |leaf, _, limit| {
                let b = leaf.bounds;
                let Some((entry, _)) = super::slab::ray_interval(
                    orig_arr,
                    dir_arr,
                    [(b.min.x, b.max.x), (b.min.y, b.max.y), (b.min.z, b.max.z)],
                    max_t,
                    0.,
                ) else {
                    return VisitControl::Continue;
                };
                let local = narrow_down_f32(max_f64(0., entry - t_enter));
                if local > limit {
                    return VisitControl::Continue;
                }
                visit(
                    leaf,
                    rebased_origin,
                    canonicalize_zero_f32(local),
                    limit,
                    t_enter,
                )
            },
        );
        Some(t_enter)
    }
}

struct AabbQuery3d<'a, F> {
    tree: &'a Bvh4Tree3d,
    aabb: Aabb3,
    filter: CollisionFilter,
    visit: &'a mut F,
}

impl<F: FnMut(u32)> Simd4Dispatch for AabbQuery3d<'_, F> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) {
        let q_min_x = s.splat_f32(self.aabb.min.x);
        let q_min_y = s.splat_f32(self.aabb.min.y);
        let q_min_z = s.splat_f32(self.aabb.min.z);
        let q_max_x = s.splat_f32(self.aabb.max.x);
        let q_max_y = s.splat_f32(self.aabb.max.y);
        let q_max_z = s.splat_f32(self.aabb.max.z);
        let q_filters = s.splat_u32(self.filter.filters);
        let zero_u = s.splat_u32(0);

        let mut stack = TraversalStack::<usize>::new();
        stack.push(0);

        while let Some(node_idx) = stack.pop() {
            let node = &self.tree.nodes[node_idx];

            let n_min_x = s.load_f32s(&node.min_x);
            let n_min_y = s.load_f32s(&node.min_y);
            let n_min_z = s.load_f32s(&node.min_z);
            let n_max_x = s.load_f32s(&node.max_x);
            let n_max_y = s.load_f32s(&node.max_y);
            let n_max_z = s.load_f32s(&node.max_z);

            let ox = s.mask_and(s.cmp_le(n_min_x, q_max_x), s.cmp_ge(n_max_x, q_min_x));
            let oy = s.mask_and(s.cmp_le(n_min_y, q_max_y), s.cmp_ge(n_max_y, q_min_y));
            let oz = s.mask_and(s.cmp_le(n_min_z, q_max_z), s.cmp_ge(n_max_z, q_min_z));
            let mut hit = s.mask_and(s.mask_and(ox, oy), oz);

            // Internal-node 32-bit membership filter.
            let mem = s.load_u32s(&node.memberships);
            let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, q_filters), zero_u));
            hit = s.mask_and(hit, mem_ok);

            let mut mask = s.bitmask(hit);
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
                }
                if (cid & ALL_FILTERS_OPEN_BIT) == 0 {
                    let f = self.tree.node_filters[node_idx][slot];
                    if (f & self.filter.memberships) == 0 {
                        continue;
                    }
                }
                if (cid & IS_LEAF_BIT) != 0 {
                    (self.visit)(self.tree.leaves[(cid & CHILD_INDEX_MASK) as usize].leaf_id);
                } else {
                    stack.push((cid & CHILD_INDEX_MASK) as usize);
                }
            }
        }
    }
}

#[inline(always)]
fn sweep_node_prepared<S: Simd4>(
    s: S,
    node: &Bvh4Node3d,
    ray: PreparedSweep3d<S>,
    q_filters: S::U32s,
    best_t_pad: S::F32s,
) -> (u32, S::F32s) {
    let (t_enter, t_exit, vx) = ray.x.slab(
        s,
        s.load_f32s(&node.min_x),
        s.load_f32s(&node.max_x),
        (ray.zero_f, best_t_pad),
    );
    let (t_enter, t_exit, vy) = ray.y.slab(
        s,
        s.load_f32s(&node.min_y),
        s.load_f32s(&node.max_y),
        (t_enter, t_exit),
    );
    let (t_enter, t_exit, vz) = ray.z.slab(
        s,
        s.load_f32s(&node.min_z),
        s.load_f32s(&node.max_z),
        (t_enter, t_exit),
    );

    let mem = s.load_u32s(&node.memberships);
    let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, q_filters), ray.zero_u));
    let hit = s.mask_and(
        s.mask_and(s.mask_and(vx, vy), vz),
        s.mask_and(s.cmp_le(t_enter, t_exit), mem_ok),
    );

    (s.bitmask(hit), t_enter)
}

struct ClosestAabbSweep3d<'a, F> {
    nodes: &'a [Bvh4Node3d],
    node_filters: &'a [[u32; 4]],
    leaves: &'a [Bvh4Leaf3d],
    root_bounds: Aabb3,
    bounds: Aabb3,
    dir: Vec3,
    max_t: f32,
    filter: CollisionFilter,
    refine: F,
}

impl<F: FnMut(u32) -> Option<f32>> Simd4Dispatch for ClosestAabbSweep3d<'_, F> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(mut self, s: S) {
        let filters = s.splat_u32(self.filter.filters);
        let zero_u = s.splat_u32(0);
        let check_node_filters = self.filter.memberships != u32::MAX;
        let dir = self.dir;
        let px = dir.x == 0.0;
        let py = dir.y == 0.0;
        let pz = dir.z == 0.0;
        let parallel_axes = px as u8 + py as u8 + pz as u8;

        // Stationary or zero-length sweep: pure 6-compare overlap traversal.
        if parallel_axes == 3 || self.max_t == 0.0 {
            if !self.root_bounds.intersects(self.bounds) {
                return;
            }
            let q_min_x = s.splat_f32(self.bounds.min.x);
            let q_min_y = s.splat_f32(self.bounds.min.y);
            let q_min_z = s.splat_f32(self.bounds.min.z);
            let q_max_x = s.splat_f32(self.bounds.max.x);
            let q_max_y = s.splat_f32(self.bounds.max.y);
            let q_max_z = s.splat_f32(self.bounds.max.z);
            let mut stack = TraversalStack::new();
            let mut cur_id = 0u32;
            loop {
                let i = (cur_id & CHILD_INDEX_MASK) as usize;
                if cur_id & IS_LEAF_BIT != 0 {
                    let leaf = &self.leaves[i];
                    if check_node_filters || leaf.filter.filters != 0 {
                        let _ = (self.refine)(leaf.leaf_id);
                    }
                } else {
                    let node = &self.nodes[i];
                    let hit_x = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_x), q_max_x),
                        s.cmp_ge(s.load_f32s(&node.max_x), q_min_x),
                    );
                    let hit_y = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_y), q_max_y),
                        s.cmp_ge(s.load_f32s(&node.max_y), q_min_y),
                    );
                    let hit_z = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_z), q_max_z),
                        s.cmp_ge(s.load_f32s(&node.max_z), q_min_z),
                    );
                    let mem = s.load_u32s(&node.memberships);
                    let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, filters), zero_u));
                    let mut mask =
                        s.bitmask(s.mask_and(s.mask_and(hit_x, hit_y), s.mask_and(hit_z, mem_ok)));
                    if mask != 0 {
                        if mask & (mask - 1) == 0 {
                            let k = mask.trailing_zeros() as usize;
                            let child = node.child_id[k];
                            if child != EMPTY_SLOT
                                && (!check_node_filters
                                    || child & ALL_FILTERS_OPEN_BIT != 0
                                    || self.node_filters[i][k] & self.filter.memberships != 0)
                            {
                                cur_id = child;
                                continue;
                            }
                        } else {
                            let start = stack.len;
                            while mask != 0 {
                                let k = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let child = node.child_id[k];
                                if child == EMPTY_SLOT
                                    || (check_node_filters
                                        && child & ALL_FILTERS_OPEN_BIT == 0
                                        && self.node_filters[i][k] & self.filter.memberships == 0)
                                {
                                    continue;
                                }
                                stack.push(child);
                            }
                            if stack.len > start
                                && let Some(next) = stack.pop()
                            {
                                cur_id = next;
                                continue;
                            }
                        }
                    }
                }
                let Some(next) = stack.pop() else {
                    return;
                };
                cur_id = next;
            }
        }

        // Fast path for axis-aligned linear sweeps (e.g. vertical capsule ground sweeps):
        // 6 SIMD compares per node, zero divisions/multiplies, nearest-first ordering by
        // active-axis entry face, single/dual-hit direct descent, and dynamic bound tightening.
        if parallel_axes == 2 {
            let axis = if !px {
                0usize
            } else if !py {
                1usize
            } else {
                2usize
            };
            let bmin_axis = [self.bounds.min.x, self.bounds.min.y, self.bounds.min.z][axis];
            let bmax_axis = [self.bounds.max.x, self.bounds.max.y, self.bounds.max.z][axis];
            let d_axis = [dir.x, dir.y, dir.z][axis];
            let positive = d_axis >= 0.0;
            let mut limit = self.max_t;
            let active_bounds = |t_lim: f32| -> (f32, f32, S::F32s, S::F32s) {
                let (lo, hi) = if positive {
                    let end = f64::from(bmax_axis) + f64::from(d_axis) * f64::from(t_lim);
                    (bmin_axis, narrow_up_f32(end))
                } else {
                    let end = f64::from(bmin_axis) + f64::from(d_axis) * f64::from(t_lim);
                    (narrow_down_f32(end), bmax_axis)
                };
                (lo, hi, s.splat_f32(lo), s.splat_f32(hi))
            };
            let (mut active_lo, mut active_hi, lo0, hi0) = active_bounds(limit);
            let (mut q_min_x, mut q_max_x) = (
                s.splat_f32(self.bounds.min.x),
                s.splat_f32(self.bounds.max.x),
            );
            let (mut q_min_y, mut q_max_y) = (
                s.splat_f32(self.bounds.min.y),
                s.splat_f32(self.bounds.max.y),
            );
            let (mut q_min_z, mut q_max_z) = (
                s.splat_f32(self.bounds.min.z),
                s.splat_f32(self.bounds.max.z),
            );
            let root_hit = match axis {
                0 => {
                    q_min_x = lo0;
                    q_max_x = hi0;
                    self.root_bounds.min.x <= active_hi
                        && self.root_bounds.max.x >= active_lo
                        && self.root_bounds.min.y <= self.bounds.max.y
                        && self.root_bounds.max.y >= self.bounds.min.y
                        && self.root_bounds.min.z <= self.bounds.max.z
                        && self.root_bounds.max.z >= self.bounds.min.z
                }
                1 => {
                    q_min_y = lo0;
                    q_max_y = hi0;
                    self.root_bounds.min.x <= self.bounds.max.x
                        && self.root_bounds.max.x >= self.bounds.min.x
                        && self.root_bounds.min.y <= active_hi
                        && self.root_bounds.max.y >= active_lo
                        && self.root_bounds.min.z <= self.bounds.max.z
                        && self.root_bounds.max.z >= self.bounds.min.z
                }
                _ => {
                    q_min_z = lo0;
                    q_max_z = hi0;
                    self.root_bounds.min.x <= self.bounds.max.x
                        && self.root_bounds.max.x >= self.bounds.min.x
                        && self.root_bounds.min.y <= self.bounds.max.y
                        && self.root_bounds.max.y >= self.bounds.min.y
                        && self.root_bounds.min.z <= active_hi
                        && self.root_bounds.max.z >= active_lo
                }
            };
            if !root_hit {
                return;
            }
            let mut stack = TraversalStack::new();
            let mut cur_id = 0u32;
            loop {
                let i = (cur_id & CHILD_INDEX_MASK) as usize;
                if cur_id & IS_LEAF_BIT != 0 {
                    let leaf = &self.leaves[i];
                    if (check_node_filters || leaf.filter.filters != 0)
                        && let Some(t) = (self.refine)(leaf.leaf_id)
                        && t >= 0.0
                        && t < limit
                    {
                        limit = t;
                        let (lo, hi, vlo, vhi) = active_bounds(limit);
                        active_lo = lo;
                        active_hi = hi;
                        match axis {
                            0 => {
                                q_min_x = vlo;
                                q_max_x = vhi;
                            }
                            1 => {
                                q_min_y = vlo;
                                q_max_y = vhi;
                            }
                            _ => {
                                q_min_z = vlo;
                                q_max_z = vhi;
                            }
                        }
                    }
                } else {
                    let node = &self.nodes[i];
                    let hit_x = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_x), q_max_x),
                        s.cmp_ge(s.load_f32s(&node.max_x), q_min_x),
                    );
                    let hit_y = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_y), q_max_y),
                        s.cmp_ge(s.load_f32s(&node.max_y), q_min_y),
                    );
                    let hit_z = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_z), q_max_z),
                        s.cmp_ge(s.load_f32s(&node.max_z), q_min_z),
                    );
                    let mem = s.load_u32s(&node.memberships);
                    let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, filters), zero_u));
                    let mut mask =
                        s.bitmask(s.mask_and(s.mask_and(hit_x, hit_y), s.mask_and(hit_z, mem_ok)));
                    if mask != 0 {
                        let rem = mask & (mask - 1);
                        if rem == 0 {
                            let k = mask.trailing_zeros() as usize;
                            let child = node.child_id[k];
                            if child != EMPTY_SLOT
                                && (!check_node_filters
                                    || child & ALL_FILTERS_OPEN_BIT != 0
                                    || self.node_filters[i][k] & self.filter.memberships != 0)
                            {
                                cur_id = child;
                                continue;
                            }
                        } else if rem & (rem - 1) == 0 {
                            let k0 = mask.trailing_zeros() as usize;
                            let k1 = rem.trailing_zeros() as usize;
                            let c0 = node.child_id[k0];
                            let c1 = node.child_id[k1];
                            let ok0 = c0 != EMPTY_SLOT
                                && (!check_node_filters
                                    || c0 & ALL_FILTERS_OPEN_BIT != 0
                                    || self.node_filters[i][k0] & self.filter.memberships != 0);
                            let ok1 = c1 != EMPTY_SLOT
                                && (!check_node_filters
                                    || c1 & ALL_FILTERS_OPEN_BIT != 0
                                    || self.node_filters[i][k1] & self.filter.memberships != 0);
                            match (ok0, ok1) {
                                (true, true) => {
                                    let keys: &[f32; 4] = match (axis, positive) {
                                        (0, true) => &node.min_x,
                                        (0, false) => &node.max_x,
                                        (1, true) => &node.min_y,
                                        (1, false) => &node.max_y,
                                        (_, true) => &node.min_z,
                                        (_, false) => &node.max_z,
                                    };
                                    let v0 = keys[k0];
                                    let v1 = keys[k1];
                                    let c0_nearer = if positive { v0 <= v1 } else { v0 >= v1 };
                                    let (near, far, far_key) = if c0_nearer {
                                        (c0, c1, v1)
                                    } else {
                                        (c1, c0, v0)
                                    };
                                    stack.push((far, far_key));
                                    cur_id = near;
                                    continue;
                                }
                                (true, false) => {
                                    cur_id = c0;
                                    continue;
                                }
                                (false, true) => {
                                    cur_id = c1;
                                    continue;
                                }
                                (false, false) => {}
                            }
                        } else {
                            let keys: &[f32; 4] = match (axis, positive) {
                                (0, true) => &node.min_x,
                                (0, false) => &node.max_x,
                                (1, true) => &node.min_y,
                                (1, false) => &node.max_y,
                                (_, true) => &node.min_z,
                                (_, false) => &node.max_z,
                            };
                            let start = stack.len;
                            while mask != 0 {
                                let k = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let child = node.child_id[k];
                                if child == EMPTY_SLOT
                                    || (check_node_filters
                                        && child & ALL_FILTERS_OPEN_BIT == 0
                                        && self.node_filters[i][k] & self.filter.memberships == 0)
                                {
                                    continue;
                                }
                                let key = keys[k];
                                stack.insert(start, (child, key), |a, b| {
                                    if positive { a.1 > b.1 } else { a.1 < b.1 }
                                });
                            }
                            if stack.len > start
                                && let Some(next) = stack.pop()
                            {
                                cur_id = next.0;
                                continue;
                            }
                        }
                    }
                }
                loop {
                    let Some((id, key)) = stack.pop() else {
                        return;
                    };
                    if if positive {
                        key <= active_hi
                    } else {
                        key >= active_lo
                    } {
                        cur_id = id;
                        break;
                    }
                }
            }
        }

        // General 3D Minkowski-inflated 4-wide SIMD slab sweep.
        let prepared = PreparedSweep3d::new(s, self.bounds, dir, self.root_bounds, self.max_t);
        let mut limit = padded_limit(self.max_t);
        let mut limit_v = s.splat_f32(limit);
        let mut stack = TraversalStack::new();
        let mut cur_id = 0u32;
        loop {
            let i = (cur_id & CHILD_INDEX_MASK) as usize;
            if cur_id & IS_LEAF_BIT != 0 {
                let leaf = &self.leaves[i];
                if (check_node_filters || leaf.filter.filters != 0)
                    && let Some(t) = (self.refine)(leaf.leaf_id)
                    && t >= 0.0
                    && t < limit
                {
                    let next = padded_limit(t);
                    if next < limit {
                        limit = next;
                        limit_v = s.splat_f32(limit);
                    }
                }
            } else {
                let node = &self.nodes[i];
                let (mut mask, t) = sweep_node_prepared(s, node, prepared, filters, limit_v);
                if mask != 0 {
                    let rem = mask & (mask - 1);
                    if rem == 0 {
                        let k = mask.trailing_zeros() as usize;
                        let child = node.child_id[k];
                        if child != EMPTY_SLOT
                            && (!check_node_filters
                                || child & ALL_FILTERS_OPEN_BIT != 0
                                || self.node_filters[i][k] & self.filter.memberships != 0)
                        {
                            cur_id = child;
                            continue;
                        }
                    } else {
                        let mut entries = [0.0; 4];
                        s.store_f32s(t, &mut entries);
                        let start = stack.len;
                        while mask != 0 {
                            let k = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let child = node.child_id[k];
                            if child == EMPTY_SLOT
                                || (check_node_filters
                                    && child & ALL_FILTERS_OPEN_BIT == 0
                                    && self.node_filters[i][k] & self.filter.memberships == 0)
                            {
                                continue;
                            }
                            stack.insert(start, (child, entries[k]), |a, b| a.1 > b.1);
                        }
                        if stack.len > start
                            && let Some(next) = stack.pop()
                        {
                            cur_id = next.0;
                            continue;
                        }
                    }
                }
            }
            loop {
                let Some((id, entry)) = stack.pop() else {
                    return;
                };
                if entry <= limit {
                    cur_id = id;
                    break;
                }
            }
        }
    }
}

struct RayQuery3d<'a, F> {
    tree: &'a Bvh4Tree3d,
    ray: Ray3d,
    upper: Vec3,
    limit: f32,
    filter: CollisionFilter,
    visit: F,
}

impl<F> Simd4Dispatch for RayQuery3d<'_, F>
where
    F: FnMut(&Bvh4Leaf3d, f32, f32) -> VisitControl,
{
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) -> Self::Output {
        let q_filters = s.splat_u32(self.filter.filters);
        let prepared = PreparedSweep3d::new(
            s,
            Aabb3::new(self.ray.origin, self.upper),
            self.ray.dir,
            self.tree.root_bounds,
            self.ray.max_t,
        );
        visit_ordered(
            &self.tree.leaves,
            self.ray.max_t,
            |t| padded_limit(crate::math::min_f32(t, self.limit)),
            |node_idx, best_t_pad| {
                let node = &self.tree.nodes[node_idx];
                let (mask, t_enter) =
                    sweep_node_prepared(s, node, prepared, q_filters, s.splat_f32(best_t_pad));
                let mut entries = [0.0; 4];
                s.store_f32s(t_enter, &mut entries);
                let mut mask = mask;
                let mut lanes = mask;
                while lanes != 0 {
                    let slot = lanes.trailing_zeros() as usize;
                    lanes &= lanes - 1;
                    if node.child_id[slot] & ALL_FILTERS_OPEN_BIT == 0
                        && self.tree.node_filters[node_idx][slot] & self.filter.memberships == 0
                    {
                        mask &= !(1 << slot);
                    }
                }
                (node.child_id, entries, mask)
            },
            self.visit,
        );
    }
}

fn record_hit(
    best: &mut Option<RayHit3d>,
    leaf: &Bvh4Leaf3d,
    hit: Option<f32>,
    limit: f32,
) -> VisitControl {
    if let Some(t) = hit
        && t >= 0.0
        && t <= limit
        && best.is_none_or(|prev| {
            t < prev.t
                || (t == prev.t && (leaf.tie_key, leaf.leaf_id) < (prev.tie_key, prev.leaf_id))
        })
    {
        let t = canonicalize_zero_f32(t);
        *best = Some(RayHit3d {
            t,
            leaf_id: leaf.leaf_id,
            tie_key: leaf.tie_key,
        });
        VisitControl::Clip(t)
    } else {
        VisitControl::Continue
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node_3d(
    leaves: &[Bvh4Leaf3d],
    indices: &mut [u32],
    base_offset: usize,
    depth: usize,
    nodes: &mut Vec<Bvh4Node3d>,
    node_filters: &mut Vec<[u32; 4]>,
    left_buf: &mut Vec<u32>,
    right_buf: &mut Vec<u32>,
) -> ((Aabb3, CollisionFilter), u32) {
    let node_idx = nodes.len();
    nodes.push(Bvh4Node3d::EMPTY);
    node_filters.push([0; 4]);

    let mut ranges: [(usize, usize); 4] = [(0, 0); 4];
    let mut range_count = 0usize;

    if indices.len() <= 4 {
        for (i, slot) in ranges.iter_mut().enumerate().take(indices.len()) {
            *slot = (i, i + 1);
        }
        range_count = indices.len();
    } else if depth >= MAX_SAH_DEPTH {
        let n = indices.len();
        let q1 = n / 4;
        let q2 = n / 2;
        let q3 = (3 * n) / 4;
        for (a, b) in [(0, q1), (q1, q2), (q2, q3), (q3, n)] {
            if b > a {
                ranges[range_count] = (a, b);
                range_count += 1;
            }
        }
    } else {
        let mid = sah_partition_3d(leaves, indices, left_buf, right_buf);
        let (left, right) = indices.split_at_mut(mid);
        if left.len() <= 1 {
            ranges[range_count] = (0, mid);
            range_count += 1;
        } else {
            let lmid = sah_partition_3d(leaves, left, left_buf, right_buf);
            ranges[range_count] = (0, lmid);
            ranges[range_count + 1] = (lmid, mid);
            range_count += 2;
        }
        if right.len() <= 1 {
            ranges[range_count] = (mid, indices.len());
            range_count += 1;
        } else {
            let rmid = sah_partition_3d(leaves, right, left_buf, right_buf);
            ranges[range_count] = (mid, mid + rmid);
            ranges[range_count + 1] = (mid + rmid, indices.len());
            range_count += 2;
        }
    }

    let mut total_bounds = Aabb3::EMPTY;
    let mut total_mem = 0u32;
    let mut total_fil = 0u32;

    for (slot, &(start, end)) in ranges.iter().take(range_count).enumerate() {
        let count = end - start;
        let (child_bounds, child_filter, child_id) = if count == 1 {
            let leaf = &leaves[indices[start] as usize];
            let leaf_slot = (base_offset + start) as u32;
            let open = if leaf.filter.filters == u32::MAX {
                ALL_FILTERS_OPEN_BIT
            } else {
                0
            };
            (leaf.bounds, leaf.filter, IS_LEAF_BIT | open | leaf_slot)
        } else {
            let ((b, f), child_node) = build_node_3d(
                leaves,
                &mut indices[start..end],
                base_offset + start,
                depth + 1,
                nodes,
                node_filters,
                left_buf,
                right_buf,
            );
            let open = if f.filters == u32::MAX {
                ALL_FILTERS_OPEN_BIT
            } else {
                0
            };
            (b, f, open | child_node)
        };

        let n = &mut nodes[node_idx];
        n.min_x[slot] = child_bounds.min.x;
        n.min_y[slot] = child_bounds.min.y;
        n.min_z[slot] = child_bounds.min.z;
        n.max_x[slot] = child_bounds.max.x;
        n.max_y[slot] = child_bounds.max.y;
        n.max_z[slot] = child_bounds.max.z;
        n.child_id[slot] = child_id;
        n.memberships[slot] = child_filter.memberships;
        node_filters[node_idx][slot] = child_filter.filters;

        total_bounds = total_bounds.union(child_bounds);
        total_mem |= child_filter.memberships;
        total_fil |= child_filter.filters;
    }

    (
        (total_bounds, CollisionFilter::new(total_mem, total_fil)),
        node_idx as u32,
    )
}

fn sah_partition_3d(
    leaves: &[Bvh4Leaf3d],
    indices: &mut [u32],
    left_buf: &mut Vec<u32>,
    right_buf: &mut Vec<u32>,
) -> usize {
    let mut centroid_bounds = Aabb3::EMPTY;
    for &idx in indices.iter() {
        let c = leaves[idx as usize].bounds.center();
        centroid_bounds = centroid_bounds.union(Aabb3::new(c, c));
    }
    let ext = centroid_bounds.max - centroid_bounds.min;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    let axis_min = match axis {
        0 => centroid_bounds.min.x,
        1 => centroid_bounds.min.y,
        _ => centroid_bounds.min.z,
    };
    let axis_ext = match axis {
        0 => ext.x,
        1 => ext.y,
        _ => ext.z,
    };

    if axis_ext <= 1.0e-12 {
        return indices.len() / 2;
    }

    let mut bin_bounds = [Aabb3::EMPTY; SAH_BINS];
    let mut bin_counts = [0usize; SAH_BINS];
    let scale = (SAH_BINS as f32) / axis_ext;

    let bin_of = |c: Vec3| -> usize {
        let v = match axis {
            0 => c.x,
            1 => c.y,
            _ => c.z,
        };
        let b = ((v - axis_min) * scale) as isize;
        b.clamp(0, (SAH_BINS - 1) as isize) as usize
    };

    for &idx in indices.iter() {
        let b = bin_of(leaves[idx as usize].bounds.center());
        bin_bounds[b] = bin_bounds[b].union(leaves[idx as usize].bounds);
        bin_counts[b] += 1;
    }

    let mut left_area = [0.0f32; SAH_BINS - 1];
    let mut left_count = [0usize; SAH_BINS - 1];
    let mut acc_b = Aabb3::EMPTY;
    let mut acc_c = 0usize;
    for i in 0..(SAH_BINS - 1) {
        acc_b = acc_b.union(bin_bounds[i]);
        acc_c += bin_counts[i];
        left_area[i] = acc_b.half_area();
        left_count[i] = acc_c;
    }

    let mut best_cost = f32::INFINITY;
    let mut best_split = 0usize;
    let mut r_b = Aabb3::EMPTY;
    let mut r_c = 0usize;
    for i in (0..(SAH_BINS - 1)).rev() {
        r_b = r_b.union(bin_bounds[i + 1]);
        r_c += bin_counts[i + 1];
        if left_count[i] > 0 && r_c > 0 {
            let cost = (left_area[i] * (left_count[i] as f32)) + (r_b.half_area() * (r_c as f32));
            if cost < best_cost {
                best_cost = cost;
                best_split = i;
            }
        }
    }

    if !best_cost.is_finite() {
        return indices.len() / 2;
    }

    // In-place stable-order deterministic partition reusing caller scratch buffers.
    left_buf.clear();
    right_buf.clear();
    for &idx in indices.iter() {
        if bin_of(leaves[idx as usize].bounds.center()) <= best_split {
            left_buf.push(idx);
        } else {
            right_buf.push(idx);
        }
    }
    if left_buf.is_empty() || right_buf.is_empty() {
        return indices.len() / 2;
    }
    let split = left_buf.len();
    indices[..split].copy_from_slice(left_buf);
    indices[split..].copy_from_slice(right_buf);
    let _ = (min_f32, max_f32);
    split
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_queries_visit_every_sibling_beyond_inline_capacity() {
        let filter = CollisionFilter::ALL;
        let mode = SimdMode::Scalar4;
        let bounds = Aabb3::new(-Vec3::ONE, Vec3::ONE);
        let leaf = Bvh4Leaf3d {
            bounds,
            filter,
            leaf_id: 7,
            tie_key: 0,
        };
        // Ordered queries descend the first tied slot, overlap queries the last.
        for spine in [0, 3] {
            let mut tree = Bvh4Tree3d::build_sah(alloc::vec![leaf;4]);
            let terminal = tree.nodes[0];
            let mut parent = 0;
            let levels = 64;
            for _ in 0..levels {
                let next = tree.nodes.len();
                for slot in 0..4 {
                    tree.nodes[parent].child_id[slot] =
                        tree.nodes.len() as u32 | ALL_FILTERS_OPEN_BIT;
                    tree.nodes.push(terminal);
                    tree.node_filters.push([u32::MAX; 4]);
                }
                parent = next + spine;
            }
            let expected = (levels * 3 + 1) * 4;
            let mut count = 0;
            tree.query_aabb_with(bounds, filter, mode, |_| count += 1);
            assert_eq!(count, expected);
            count = 0;
            tree.visit_ray(
                Ray3d {
                    origin: Vec3::ZERO,
                    dir: Vec3::X,
                    max_t: 1.,
                },
                filter,
                mode,
                |_, _, _| {
                    count += 1;
                    VisitControl::Continue
                },
            );
            assert_eq!(count, expected);
            let mut pairs = Vec::new();
            Bvh4Tree3d::build_sah(alloc::vec![leaf]).query_cross_pairs(&tree, &mut pairs);
            assert_eq!(pairs.len(), expected);
            for dir in [Vec3::ZERO, Vec3::X, -Vec3::Y, Vec3::X + Vec3::Y] {
                count = 0;
                tree.visit_aabb_sweep_closest(bounds, dir, 1., filter, mode, |_| {
                    count += 1;
                    None
                });
                assert_eq!(count, expected);
            }
        }
    }

    #[test]
    fn deep_four_way_stack_and_bounded_publications() {
        use crate::bvh::{Bvh4Tree3d as Published, DynamicBvh4_3d};
        assert_eq!(crate::bvh::TRAVERSAL_STACK_CAP, 128);
        let mode = SimdMode::Scalar4;
        let filter = CollisionFilter::ALL;
        let bounds = Aabb3::new(Vec3::splat(-1.), Vec3::splat(1.));
        let leaf = Bvh4Leaf3d {
            bounds,
            filter,
            leaf_id: 5,
            tie_key: 1,
        };
        let ray = Ray3d {
            origin: Vec3::X * -3.,
            dir: Vec3::X,
            max_t: 10.,
        };
        let mut tree = Bvh4Tree3d::build_sah(alloc::vec![leaf; 4]);
        let terminal = tree.nodes[0];
        let mut parent = 0;
        for _ in 0..36 {
            for slot in 0..4 {
                tree.nodes[parent].child_id[slot] = tree.nodes.len() as u32 | ALL_FILTERS_OPEN_BIT;
                tree.nodes.push(terminal);
                tree.node_filters.push([u32::MAX; 4]);
            }
            parent = tree.nodes.len() - 1;
        }
        let mut count = 0;
        tree.cast_ray(ray, filter, mode, |_, _, _| {
            count += 1;
            None
        });
        assert_eq!(count, (36 * 3 + 1) * 4);
        let mut visits = 0;
        tree.cast_aabb_sweep(bounds, Vec3::X, 1., filter, mode, |_, _, _| {
            visits += 1;
            None
        });
        assert_eq!(visits, count);
        let mut closest = 0;
        tree.visit_aabb_sweep_closest(bounds, Vec3::X, 1., filter, mode, |_| {
            closest += 1;
            None
        });
        assert_eq!(closest, count);
        let mut dynamic = DynamicBvh4_3d::new(0.);
        dynamic
            .insert_proxy(bounds, Vec3::ZERO, filter, 5, 1)
            .unwrap();
        dynamic.commit_updates(0.);
        let sah = Published::build_sah(alloc::vec![leaf]);
        for published in [&sah, dynamic.committed()] {
            assert!(
                published
                    .cast_ray_bounded(ray, 1., filter, mode, |_, _, _| Some(2.))
                    .is_none()
            );
            let hit = published
                .cast_ray_bounded(ray, 2., filter, mode, |_, _, best| {
                    assert_eq!(best, 10.);
                    Some(2.)
                })
                .unwrap();
            assert_eq!(hit.leaf_id, 5);
            assert!(
                published
                    .cast_ray_bounded(ray, 2., filter, mode, |_, _, _| Some(2.5))
                    .is_none()
            );
        }
    }
    use alloc::collections::BTreeSet;
    use alloc::vec;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rand_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
        let u = ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    #[test]
    fn self_pairs_and_aabb_query_match_brute_force_oracle_with_bilateral_filters() {
        let mut rng = 0xB4A9_3D01_u64;
        let mut leaves = Vec::new();
        for id in 0..96u32 {
            let p = Vec3::new(
                rand_f32(&mut rng, -20.0, 20.0),
                rand_f32(&mut rng, -20.0, 20.0),
                rand_f32(&mut rng, -20.0, 20.0),
            );
            let h = Vec3::splat(rand_f32(&mut rng, 0.5, 3.0));
            let mem = 1u32 << (id % 6);
            let fil = if id % 5 == 0 {
                u32::MAX
            } else {
                (1u32 << ((id + 1) % 6)) | (1u32 << (id % 6))
            };
            leaves.push(Bvh4Leaf3d {
                bounds: Aabb3::new(p - h, p + h),
                leaf_id: id,
                tie_key: (id as u64) * 17,
                filter: CollisionFilter::new(mem, fil),
            });
        }

        let tree = Bvh4Tree3d::build_sah(leaves.clone());
        let mut got_pairs = Vec::new();
        tree.query_self_pairs(&mut got_pairs);

        // Ensure zero duplicates and 100% recall against O(N^2) brute force.
        let mut expected = BTreeSet::new();
        for i in 0..leaves.len() {
            for j in (i + 1)..leaves.len() {
                if leaves[i].filter.matches(leaves[j].filter)
                    && leaves[i].bounds.intersects(leaves[j].bounds)
                {
                    expected.insert((leaves[i].leaf_id, leaves[j].leaf_id));
                }
            }
        }
        let got_set: BTreeSet<(u32, u32)> = got_pairs.iter().copied().collect();
        assert_eq!(
            got_pairs.len(),
            got_set.len(),
            "BVTT emitted duplicate pairs"
        );
        assert_eq!(got_set, expected);

        // Verify Scalar4 == Wide4 on filtered AABB query.
        let query_box = Aabb3::new(Vec3::splat(-8.0), Vec3::splat(8.0));
        let qf = CollisionFilter::new(1 << 2, (1 << 1) | (1 << 2));
        let mut hits_s = Vec::new();
        let mut hits_w = Vec::new();
        tree.query_aabb(query_box, qf, SimdMode::Scalar4, &mut hits_s);
        tree.query_aabb(query_box, qf, SimdMode::Wide4, &mut hits_w);
        hits_s.sort_unstable();
        hits_w.sort_unstable();
        assert_eq!(hits_s, hits_w);

        let mut oracle_aabb: Vec<u32> = leaves
            .iter()
            .filter(|l| l.filter.matches(qf) && l.bounds.intersects(query_box))
            .map(|l| l.leaf_id)
            .collect();
        oracle_aabb.sort_unstable();
        assert_eq!(hits_w, oracle_aabb);
    }

    #[test]
    fn tiny_nonzero_direction_crosses_slab() {
        let bounds = Aabb3::new(Vec3::new(0.5, -1.0, -1.0), Vec3::new(1.5, 1.0, 1.0));
        let tree = Bvh4Tree3d::build_sah(alloc::vec![Bvh4Leaf3d {
            bounds,
            filter: CollisionFilter::ALL,
            leaf_id: 17,
            tie_key: 0
        }]);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let ray = Ray3d {
                origin: Vec3::ZERO,
                dir: Vec3::new(1.0e-20, -0.0, 0.0),
                max_t: 1.0e20,
            };
            let hit = tree
                .cast_ray(ray, CollisionFilter::ALL, mode, |_, t, _| Some(t))
                .unwrap();
            assert_eq!(hit.leaf_id, 17);
            assert!(hit.t > 0.0 && hit.t <= ray.max_t);
            let point = Aabb3::new(ray.origin, ray.origin);
            let sweep = tree
                .cast_aabb_sweep(
                    point,
                    ray.dir,
                    ray.max_t,
                    CollisionFilter::ALL,
                    mode,
                    |_, t, _| Some(t),
                )
                .unwrap();
            assert_eq!(hit, sweep);
            let stationary = Ray3d {
                dir: Vec3::ZERO,
                ..ray
            };
            assert!(
                tree.cast_ray(stationary, CollisionFilter::ALL, mode, |_, t, _| Some(t))
                    .is_none()
            );
        }
    }
    #[test]
    fn bvh3d_rays_narrow_overflowing_slab_entries_conservatively() {
        let lo = 2.0e38;
        let hi = 3.0e38;
        let tree = Bvh4Tree3d::build_sah(vec![Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(-1.0, lo, -1.0), Vec3::new(1.0, hi, 1.0)),
            leaf_id: 7,
            tie_key: 0,
            filter: CollisionFilter::ALL,
        }]);
        let ray = Ray3d {
            origin: Vec3::new(0.0, -lo, 0.0),
            dir: Vec3::new(0.0, hi, 0.0),
            max_t: 2.0,
        };
        let exact_entry = (f64::from(lo) - f64::from(ray.origin.y)) / f64::from(ray.dir.y);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let hit = tree
                .cast_ray(ray, CollisionFilter::ALL, mode, |_, entry, _| Some(entry))
                .expect("expected a hit at finite distance");
            assert_eq!(hit.leaf_id, 7);
            assert!(f64::from(hit.t) <= exact_entry);
            assert!(f64::from(hit.t.next_up()) > exact_entry);
        }
    }

    #[test]
    fn raycast_breaks_equidistant_ties_deterministically_and_handles_100000km_f64_chunk() {
        // Two identical overlapping boxes at identical t=2.0 with reversed insertion vs tie_key.
        let leaves = vec![
            Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
                leaf_id: 10,
                tie_key: 200,
                filter: CollisionFilter::ALL,
            },
            Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
                leaf_id: 20,
                tie_key: 50,
                filter: CollisionFilter::ALL,
            },
        ];

        // Place chunk at 100,000 km (`1e8 m`) where raw f32 ULP would be ~8 m!
        let chunk_origin = DVec3::new(100_000_000.0, 0.0, 0.0);
        let chunk = StaticChunkBvh4_3d::prepare(chunk_origin, leaves);

        let hit_s = chunk
            .cast_ray_f64(
                DVec3::new(100_000_000.0, 0.0, 0.0),
                Vec3::X,
                10.0,
                CollisionFilter::ALL,
                SimdMode::Scalar4,
                |_leaf, t, _best| Some(t),
            )
            .expect("expected hit");
        let hit_w = chunk
            .cast_ray_f64(
                DVec3::new(100_000_000.0, 0.0, 0.0),
                Vec3::X,
                10.0,
                CollisionFilter::ALL,
                SimdMode::Wide4,
                |_leaf, t, _best| Some(t),
            )
            .expect("expected hit");

        assert_eq!(hit_s, hit_w);
        assert_eq!(hit_w.leaf_id, 20, "lowest tie_key must win equidistant tie");
        assert_eq!(hit_w.t, 2.0);
    }

    #[test]
    fn rebased_f64_ray_distinguishes_1mm_surfaces_from_50km_away() {
        // Two leaves at x = 2.000 m and x = 2.001 m inside a chunk; put smaller tie_key on the
        // FARTHER leaf so collapsing distances to f32(50002.0) would pick the wrong leaf!
        let leaves = vec![
            Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::new(2.000, -1.0, -1.0), Vec3::new(2.0005, 1.0, 1.0)),
                leaf_id: 1,
                tie_key: 999,
                filter: CollisionFilter::ALL,
            },
            Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::new(2.001, -1.0, -1.0), Vec3::new(2.0015, 1.0, 1.0)),
                leaf_id: 2,
                tie_key: 1,
                filter: CollisionFilter::ALL,
            },
        ];
        let chunk_origin = DVec3::new(100_000_000.0, 0.0, 0.0);
        let chunk = StaticChunkBvh4_3d::prepare(chunk_origin, leaves);
        let ray_origin = DVec3::new(100_000_000.0 - 50_000.0, 0.0, 0.0);

        let hit = chunk
            .cast_ray_f64_rebased(
                ray_origin,
                Vec3::X,
                60_000.0,
                CollisionFilter::ALL,
                SimdMode::Wide4,
                |_leaf, _rebased_o, entry_t, _best| Some(entry_t),
            )
            .expect("expected 50 km far ray hit");
        assert_eq!(hit.leaf_id, 1, "nearer 2.000 m leaf must beat 2.001 m leaf");
        assert!(
            crate::math::abs_f64(hit.t - 50_002.0) < 1.0e-4,
            "t={}",
            hit.t
        );
    }

    fn brute_force_sweep_entry(bounds: Aabb3, dir: Vec3, max_t: f32, leaf: Aabb3) -> Option<f64> {
        let mut enter = 0.0_f64;
        let mut exit = f64::from(max_t);
        for (q_lo, q_hi, d, b_lo, b_hi) in [
            (bounds.min.x, bounds.max.x, dir.x, leaf.min.x, leaf.max.x),
            (bounds.min.y, bounds.max.y, dir.y, leaf.min.y, leaf.max.y),
            (bounds.min.z, bounds.max.z, dir.z, leaf.min.z, leaf.max.z),
        ] {
            let lo = f64::from(b_lo) - f64::from(q_hi);
            let hi = f64::from(b_hi) - f64::from(q_lo);
            if d == 0.0 {
                if lo > 0.0 || hi < 0.0 {
                    return None;
                }
            } else {
                let d64 = f64::from(d);
                let (t0, t1) = if d64 > 0.0 {
                    (lo / d64, hi / d64)
                } else {
                    (hi / d64, lo / d64)
                };
                enter = max_f64(enter, t0);
                exit = crate::math::min_f64(exit, t1);
                if enter > exit {
                    return None;
                }
            }
        }
        Some(enter)
    }

    #[test]
    fn aabb_sweep_matches_brute_force_oracle_across_axial_diagonal_stationary_and_filters() {
        let mut rng = 0x5EED_C495_3D01_u64;
        let mut leaves = Vec::new();
        for id in 0..128u32 {
            let p = Vec3::new(
                rand_f32(&mut rng, -25.0, 25.0),
                rand_f32(&mut rng, -25.0, 25.0),
                rand_f32(&mut rng, -25.0, 25.0),
            );
            let h = Vec3::new(
                rand_f32(&mut rng, 0.3, 2.0),
                rand_f32(&mut rng, 0.3, 2.0),
                rand_f32(&mut rng, 0.3, 2.0),
            );
            let mem = 1u32 << (id % 6);
            let fil = match id % 7 {
                0 => 0,
                1 => u32::MAX,
                _ => (1u32 << (id % 6)) | (1u32 << ((id + 2) % 6)),
            };
            leaves.push(Bvh4Leaf3d {
                bounds: Aabb3::new(p - h, p + h),
                leaf_id: id,
                tie_key: u64::from(id) * 13 + 7,
                filter: CollisionFilter::new(mem, fil),
            });
        }
        let tree = Bvh4Tree3d::build_sah(leaves.clone());
        let dirs = [
            Vec3::new(0.0, -30.0, 0.0),
            Vec3::new(0.0, 30.0, 0.0),
            Vec3::new(25.0, 0.0, 0.0),
            Vec3::new(-25.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 20.0),
            Vec3::new(0.0, 0.0, -20.0),
            Vec3::new(15.0, -18.0, 9.0),
            Vec3::new(-12.0, -7.0, -14.0),
            Vec3::ZERO,
        ];
        let filters = [
            CollisionFilter::ALL,
            CollisionFilter::new(1 << 2, (1 << 2) | (1 << 4)),
            CollisionFilter::new(1 << 0, 1 << 0),
        ];

        for (case_idx, &dir) in dirs.iter().enumerate() {
            for &filter in &filters {
                let c = Vec3::new(
                    rand_f32(&mut rng, -15.0, 15.0),
                    rand_f32(&mut rng, -15.0, 15.0),
                    rand_f32(&mut rng, -15.0, 15.0),
                );
                let ext = Vec3::new(0.25, 0.45, 0.25);
                let qbox = Aabb3::new(c - ext, c + ext);
                let max_t = if case_idx == dirs.len() - 1 { 0.0 } else { 1.0 };

                let mut oracle: Option<(f64, u64, u32)> = None;
                for leaf in &leaves {
                    if !leaf.filter.matches(filter) {
                        continue;
                    }
                    if let Some(t) = brute_force_sweep_entry(qbox, dir, max_t, leaf.bounds) {
                        let cand = (t, leaf.tie_key, leaf.leaf_id);
                        if oracle.is_none_or(|prev| {
                            cand.0
                                .total_cmp(&prev.0)
                                .then((cand.1, cand.2).cmp(&(prev.1, prev.2)))
                                .is_lt()
                        }) {
                            oracle = Some(cand);
                        }
                    }
                }

                let eval = |leaf: &Bvh4Leaf3d, _entry: f32, best_t: f32| -> Option<f32> {
                    let t = brute_force_sweep_entry(qbox, dir, best_t, leaf.bounds)?;
                    let tf = narrow_down_f32(t);
                    (tf <= best_t).then_some(tf)
                };
                let hit_s = tree.cast_aabb_sweep(qbox, dir, max_t, filter, SimdMode::Scalar4, eval);
                let hit_w = tree.cast_aabb_sweep(qbox, dir, max_t, filter, SimdMode::Wide4, eval);
                assert_eq!(hit_s, hit_w, "Scalar4 vs Wide4 mismatch on case {case_idx}");

                // Verify visit_aabb_sweep_closest finds the exact same winner as oracle.
                let mut visit_best_s: Option<(f64, u64, u32)> = None;
                let mut visit_best_w: Option<(f64, u64, u32)> = None;
                for (mode, dst) in [
                    (SimdMode::Scalar4, &mut visit_best_s),
                    (SimdMode::Wide4, &mut visit_best_w),
                ] {
                    tree.visit_aabb_sweep_closest(qbox, dir, max_t, filter, mode, |id| {
                        let leaf = &leaves[id as usize];
                        assert!(leaf.filter.matches(filter));
                        let t = brute_force_sweep_entry(qbox, dir, max_t, leaf.bounds)?;
                        let cand = (t, leaf.tie_key, leaf.leaf_id);
                        if dst.is_none_or(|prev| {
                            cand.0
                                .total_cmp(&prev.0)
                                .then((cand.1, cand.2).cmp(&(prev.1, prev.2)))
                                .is_lt()
                        }) {
                            *dst = Some(cand);
                        }
                        dst.map(|b| narrow_up_f32(b.0))
                    });
                }
                assert_eq!(visit_best_s, visit_best_w);
                assert_eq!(
                    visit_best_w, oracle,
                    "visit oracle mismatch on case {case_idx}"
                );
                match (hit_w, oracle) {
                    (None, None) => {}
                    (Some(h), Some((ot, _, _))) => {
                        assert!(
                            crate::math::abs_f64(f64::from(h.t) - ot) <= 1.0e-5,
                            "{h:?} vs {ot}"
                        );
                    }
                    other => panic!("hit/miss mismatch on case {case_idx}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn aabb_sweep_handles_overflowing_extreme_slabs_and_equidistant_ties() {
        let lo = 2.0e38;
        let hi = 3.0e38;
        let tree = Bvh4Tree3d::build_sah(vec![Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(-1.0, lo, -1.0), Vec3::new(1.0, hi, 1.0)),
            leaf_id: 9,
            tie_key: 0,
            filter: CollisionFilter::ALL,
        }]);
        let qbox = Aabb3::new(
            Vec3::new(-0.2, -lo - 1.0, -0.2),
            Vec3::new(0.2, -lo + 1.0, 0.2),
        );
        let dir = Vec3::new(1.0e-6, hi, 0.0);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let hit = tree
                .cast_aabb_sweep(qbox, dir, 2.0, CollisionFilter::ALL, mode, |_, entry, _| {
                    Some(entry)
                })
                .expect("expected extreme slab sweep hit");
            assert_eq!(hit.leaf_id, 9);
            assert!(hit.t.is_finite() && hit.t > 1.0 && hit.t < 2.0);
        }

        // Equidistant ties must pick the lowest (tie_key, leaf_id).
        let tied = Bvh4Tree3d::build_sah(vec![
            Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
                leaf_id: 10,
                tie_key: 200,
                filter: CollisionFilter::ALL,
            },
            Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
                leaf_id: 20,
                tie_key: 50,
                filter: CollisionFilter::ALL,
            },
        ]);
        let q = Aabb3::new(Vec3::splat(-0.5), Vec3::splat(0.5));
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let hit = tied
                .cast_aabb_sweep(
                    q,
                    Vec3::X * 10.0,
                    1.0,
                    CollisionFilter::ALL,
                    mode,
                    |_, t, _| Some(t),
                )
                .expect("expected tied sweep hit");
            assert_eq!(hit.leaf_id, 20);
            assert_eq!(hit.t, narrow_down_f32(1.5 / 10.));
        }
    }

    #[test]
    fn grazing_at_half_the_smallest_subnormal_survives_simd_pruning() {
        // Both true times are 2^-150. Multiplying by the rounded reciprocal
        // of 3 rounds entry up to 2^-149, while the exact exit rounds to zero.
        let scale = (1u32 << 30) as f32;
        let distance = 0.5 * (f32::from_bits(1) * scale);
        let filter = CollisionFilter::ALL;
        let leaf = Bvh4Leaf3d {
            bounds: Aabb3::new(
                Vec3::new(3. * distance, -1., -1.),
                Vec3::new(1., distance, 1.),
            ),
            leaf_id: 7,
            tie_key: 1,
            filter,
        };
        // Clipping to the rounded zero must preserve the exact tie.
        let tree = Bvh4Tree3d::build_sah(alloc::vec![
            leaf,
            Bvh4Leaf3d {
                leaf_id: 8,
                tie_key: 0,
                ..leaf
            }
        ]);
        let ray = Ray3d {
            origin: Vec3::ZERO,
            dir: Vec3::new(3., 1., 0.) * scale,
            max_t: f32::from_bits(1),
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let hit = tree.cast_ray(ray, filter, mode, |_, t, _| Some(t)).unwrap();
            assert_eq!(hit.t, 0.);
            assert_eq!(hit.leaf_id, 8);
            assert!(
                tree.cast_ray(Ray3d { max_t: 0., ..ray }, filter, mode, |_, t, _| Some(t))
                    .is_none()
            );
        }
    }

    #[test]
    fn refined_hit_preserves_rounded_tie_at_a_later_slab_entry() {
        let filter = CollisionFilter::ALL;
        let leaf = |x, leaf_id| Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(x, -1., -1.), Vec3::new(2., 1., 1.)),
            leaf_id,
            tie_key: 0,
            filter,
        };
        let tree = Bvh4Tree3d::build_sah(alloc::vec![leaf(0., 1), leaf(1., 0)]);
        let ray = Ray3d {
            origin: Vec3::ZERO,
            dir: Vec3::X * 25.,
            max_t: 1.,
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let hit = tree
                .cast_ray(ray, filter, mode, |_, _, _| Some(1. / 25.))
                .unwrap();
            assert_eq!(hit.leaf_id, 0);
        }
    }

    #[test]
    fn downward_rounding_cannot_admit_an_entry_past_the_clip() {
        let filter = CollisionFilter::ALL;
        let tree = Bvh4Tree3d::build_sah(alloc::vec![Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::new(1., -1., -1.), Vec3::new(2., 1., 1.)),
            leaf_id: 7,
            tie_key: 1,
            filter,
        }]);
        let ray = Ray3d {
            origin: Vec3::ZERO,
            dir: Vec3::X * 3.,
            max_t: f32::from_bits(0x3eaaaaaa),
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            assert!(
                tree.cast_ray(ray, filter, mode, |_, t, _| Some(t))
                    .is_none()
            );
            let longer = Ray3d { max_t: 1., ..ray };
            assert!(
                tree.cast_ray_bounded(longer, ray.max_t, filter, mode, |_, t, _| Some(t))
                    .is_none()
            );
        }
    }

    #[test]
    fn rebased_rays_keep_grazing_corners_exact_endpoints_and_initial_overlap() {
        let filter = CollisionFilter::ALL;
        let corner = Aabb3::new(Vec3::new(0., -2., -1.), Vec3::new(1., -1., 1.));
        let slab = Aabb3::new(Vec3::new(1. / 256., -1., -1.), Vec3::ONE);
        let end = 50_000. + 1. / 256.;
        for (bounds, origin, dir, max_t, expected) in [
            (
                corner,
                DVec3::new(-50_000., -50_001., 0.),
                Vec3::X + Vec3::Y,
                50_000.8,
                50_000.,
            ),
            (slab, DVec3::X * -50_000., Vec3::X, end, end),
            (slab, DVec3::X * 0.5, Vec3::ZERO, 1e40, 0.),
            (slab, DVec3::X * 0.5, Vec3::X * 1e-40, 1e40, 0.),
        ] {
            let chunk = StaticChunkBvh4_3d::prepare(
                DVec3::ZERO,
                alloc::vec![Bvh4Leaf3d {
                    bounds,
                    leaf_id: 7,
                    tie_key: 1,
                    filter,
                }],
            );
            for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
                let hit = chunk
                    .cast_ray_f64_rebased(origin, dir, max_t, filter, mode, |_, _, entry, _| {
                        Some(entry)
                    })
                    .unwrap();
                if bounds == corner {
                    // The callback returns the lower f32 neighbor of a local
                    // entry near 0.001. The global error is at most one local ULP.
                    assert!(
                        (0.0..=f64::from(0.001_f32.next_up() - 0.001))
                            .contains(&(expected - hit.t))
                    );
                } else {
                    assert_eq!(hit.t, expected);
                }
            }
        }
    }

    #[test]
    fn rebased_ray_includes_only_hits_within_the_closed_global_interval() {
        let filter = CollisionFilter::ALL;
        let chunk = StaticChunkBvh4_3d::prepare(
            DVec3::ZERO,
            alloc::vec![Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::new(2., -1., -1.), Vec3::new(3., 1., 1.)),
                leaf_id: 7,
                tie_key: 1,
                filter,
            }],
        );
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let cast = |max_t| {
                chunk.cast_ray_f64_rebased(
                    DVec3::X * -49_998.,
                    Vec3::X,
                    max_t,
                    filter,
                    mode,
                    |_, _, entry, _| Some(entry),
                )
            };
            assert_eq!(cast(50_000.).unwrap().t, 50_000.);
            assert!(cast(50_000_f64.next_down()).is_none());
        }
    }

    #[test]
    fn ray_exact_endpoint_does_not_drop_internal_nodes_across_leaf_counts_and_simd() {
        // Exact CPR-P1-1 repro: 5.25 * f32(1/7) rounds to 0.7500000596 > max_t (0.75).
        // Internal-node stack push must use padded_limit(best_t) so >4 leaf trees never drop
        // exact endpoint hits, while leaf evaluation still enforces strict unpadded `<= max_t`.
        let ray = Ray3d {
            origin: Vec3::ZERO,
            dir: Vec3::new(7.0, 0.0, 0.0),
            max_t: 0.75,
        };
        let bounds = Aabb3::new(Vec3::new(5.25, -1.0, -1.0), Vec3::new(6.25, 1.0, 1.0));
        let modes = [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
            SimdMode::Auto,
        ];
        for count in [4usize, 5, 8, 16] {
            let leaves: Vec<Bvh4Leaf3d> = (0..count)
                .map(|i| Bvh4Leaf3d {
                    bounds,
                    leaf_id: (count - i) as u32,
                    tie_key: (count - i) as u64,
                    filter: CollisionFilter::ALL,
                })
                .collect();
            let tree = Bvh4Tree3d::build_sah(leaves);
            for mode in modes {
                let hit = tree
                    .cast_ray(ray, CollisionFilter::ALL, mode, |_, _, _| Some(0.75))
                    .unwrap_or_else(|| {
                        panic!("dropped exact endpoint hit for count={count}, mode={mode:?}")
                    });
                assert_eq!(hit.t, 0.75);
                assert_eq!(hit.leaf_id, 1);
                assert_eq!(hit.tie_key, 1);

                // Strictly beyond `max_t` must still be rejected by unpadded leaf check.
                let miss = tree.cast_ray(ray, CollisionFilter::ALL, mode, |_, _, _| {
                    Some(f32::from_bits(0.75f32.to_bits() + 1))
                });
                assert!(
                    miss.is_none(),
                    "leaf beyond max_t must miss for count={count}, mode={mode:?}"
                );
            }
        }
    }
}

#[test]
fn oversized_rebuild_preserves_tree() {
    let mut tree = Bvh4Tree3d::try_build_sah(alloc::vec![Bvh4Leaf3d {
        bounds: Aabb3::new(Vec3::ZERO, Vec3::X),
        leaf_id: 1,
        tie_key: 1,
        filter: CollisionFilter::ALL,
    }])
    .unwrap();
    let before = tree.leaves.clone();
    assert_eq!(
        tree.reserve_build(CHILD_INDEX_MASK as usize / 2 + 1, &mut Default::default()),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(tree.leaves, before);
    assert_eq!(tree.nodes.len(), 1);
}
