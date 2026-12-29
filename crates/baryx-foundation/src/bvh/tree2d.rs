//! 2D 4-wide `Bvh4` tree: binned-SAH builder, chunk-local `f64` BLAS, 4-wide SIMD ray/AABB queries,
//! inline bilateral 32-bit filter pruning, and zero-duplicate dual-tree BVTT (ADR-0005).

use crate::error::PhysicsError;
use alloc::sync::Arc;
use alloc::vec::Vec;

use super::node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node2d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT, IS_LEAF_BIT,
};
use super::slab::{PreparedAxis, padded_limit};
use crate::math::{Aabb2, DVec2, Vec2, canonicalize_zero_f32, max_f64, narrow_down_f32};
use crate::simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4};

const SAH_BINS: usize = 8;
const MAX_SAH_DEPTH: usize = 12;
use super::{TraversalStack, VisitControl, visit_ordered};

/// Input leaf descriptor for building a [`Bvh4Tree2d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Bvh4Leaf2d {
    /// Leaf world or chunk-local AABB.
    pub bounds: Aabb2,
    /// Caller-owned leaf identifier.
    pub leaf_id: u32,
    /// Deterministic tie-breaking key for equidistant spatial queries.
    pub tie_key: u64,
    /// Bilateral 32-bit collision filter stored inline in [`Bvh4Node2d`].
    pub filter: CollisionFilter,
}

/// 2D ray for `Bvh4` slab traversal.
#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct Ray2d {
    /// Ray origin.
    pub origin: Vec2,
    /// Ray direction.
    pub dir: Vec2,
    /// Maximum ray parameter `t` (`>= 0.0`).
    pub max_t: f32,
}

const _: () = {
    use ::core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Ray2d>() == 20);
    assert!(align_of::<Ray2d>() == 4);
    assert!(offset_of!(Ray2d, origin) == 0);
    assert!(offset_of!(Ray2d, dir) == 8);
    assert!(offset_of!(Ray2d, max_t) == 16);
};

/// Deterministic nearest AABB hit returned by [`Bvh4Tree2d::cast_ray`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayHit2d {
    /// Entry parameter `t` in `[0.0, ray.max_t]`.
    pub t: f32,
    /// Winning leaf identifier.
    pub leaf_id: u32,
    /// Winning leaf tie-break key.
    pub tie_key: u64,
}

/// Reusable scratch buffers allowing zero-allocation steady-state 2D `Bvh4` rebuilds.
#[derive(Clone, Debug, Default)]
pub struct Bvh4BuildScratch2d {
    indices: Vec<u32>,
    left_buf: Vec<u32>,
    right_buf: Vec<u32>,
}

/// Compact 2D 4-wide `Bvh4` tree with inline bilateral 32-bit filters.
#[derive(Clone, Debug, Default)]
pub struct Bvh4Tree2d {
    pub(super) nodes: Vec<Bvh4Node2d>,
    pub(super) leaves: Vec<Bvh4Leaf2d>,
    pub(super) root_bounds: Aabb2,
    pub(super) root_filter: CollisionFilter,
}

impl Bvh4Tree2d {
    /// Published nodes (depth-first after a full build), with up to four child bounds per node.
    pub fn nodes(&self) -> &[Bvh4Node2d] {
        &self.nodes
    }

    /// Build a hierarchy after checking index and allocation limits.
    pub fn try_build_sah(leaves: Vec<Bvh4Leaf2d>) -> Result<Self, PhysicsError> {
        let mut tree = Self::default();
        tree.try_rebuild_sah_with_scratch(&leaves, &mut Bvh4BuildScratch2d::default())?;
        Ok(tree)
    }
    /// Reserve the full build before discarding the current hierarchy.
    pub fn try_rebuild_sah_with_scratch(
        &mut self,
        leaves: &[Bvh4Leaf2d],
        scratch: &mut Bvh4BuildScratch2d,
    ) -> Result<(), PhysicsError> {
        self.reserve_build(leaves.len(), scratch)?;
        self.rebuild_sah_with_scratch(leaves, scratch);
        Ok(())
    }
    fn reserve_build(
        &mut self,
        count: usize,
        scratch: &mut Bvh4BuildScratch2d,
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

        reserve(&mut self.leaves, count)?;
        reserve(&mut scratch.indices, count)?;
        reserve(&mut scratch.left_buf, count)?;
        reserve(&mut scratch.right_buf, count)
    }

    /// Builds a DFS-ordered 2D `Bvh4` tree using an 8-bin SAH splitter.
    pub fn build_sah(leaves: Vec<Bvh4Leaf2d>) -> Self {
        let mut tree = Self::default();
        let mut scratch = Bvh4BuildScratch2d::default();
        tree.rebuild_sah_with_scratch(&leaves, &mut scratch);
        tree
    }

    /// Rebuilds this tree in-place using reusable `scratch`, performing zero heap allocations
    /// once capacities are warmed.
    pub fn rebuild_sah_with_scratch(
        &mut self,
        input_leaves: &[Bvh4Leaf2d],
        scratch: &mut Bvh4BuildScratch2d,
    ) {
        assert!(
            input_leaves.len() <= (CHILD_INDEX_MASK as usize) / 2,
            "Bvh4Tree2d leaf count exceeds 29-bit index space"
        );
        self.nodes.clear();
        self.leaves.clear();
        if input_leaves.is_empty() {
            self.root_bounds = Aabb2::EMPTY;
            self.root_filter = CollisionFilter::NONE;
            return;
        }
        let est_nodes = input_leaves.len().div_ceil(3).max(1);
        if self.nodes.capacity() < est_nodes {
            self.nodes.reserve(est_nodes - self.nodes.len());
        }
        scratch.indices.clear();
        scratch.indices.reserve(input_leaves.len());
        for i in 0..input_leaves.len() {
            scratch.indices.push(i as u32);
        }
        let ((root_bounds, root_filter), _) = build_node_2d(
            input_leaves,
            &mut scratch.indices,
            0,
            0,
            &mut self.nodes,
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

    /// Union bounding box of all leaves.
    #[inline(always)]
    pub fn root_bounds(&self) -> Aabb2 {
        self.root_bounds
    }

    /// 4-wide SIMD 2D AABB query invoking `visit` for each matching `leaf_id` with zero alloc.
    pub fn query_aabb_with<F>(
        &self,
        aabb: Aabb2,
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
            AabbQuery2d {
                tree: self,
                aabb,
                filter,
                visit: &mut visit,
            },
        );
    }

    /// 4-wide SIMD 2D AABB query with inline bilateral 32-bit filter pruning.
    pub fn query_aabb(
        &self,
        aabb: Aabb2,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<u32>,
    ) {
        self.query_aabb_with(aabb, filter, mode, |id| out.push(id));
    }

    /// Number of internal nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    /// Union of the leaf collision masks.
    pub fn root_filter(&self) -> CollisionFilter {
        self.root_filter
    }
    /// Leaf records in tree order.
    pub fn leaves(&self) -> &[Bvh4Leaf2d] {
        &self.leaves
    }

    /// 4-wide SIMD 2D raycast with inline bilateral pruning and single-pass tie-breaking.
    pub fn cast_ray<F>(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        mode: SimdMode,
        leaf_eval: F,
    ) -> Option<RayHit2d>
    where
        F: FnMut(&Bvh4Leaf2d, f32, f32) -> Option<f32>,
    {
        self.cast_ray_bounded(ray, ray.max_t, filter, mode, leaf_eval)
    }

    /// Prune using an existing closest distance, keeping the original per-tree
    /// refinement limit. Clamping a normalized shape hit to another tree's
    /// distance could otherwise turn a slightly farther hit into a false tie.
    pub fn cast_ray_bounded<F>(
        &self,
        ray: Ray2d,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: F,
    ) -> Option<RayHit2d>
    where
        F: FnMut(&Bvh4Leaf2d, f32, f32) -> Option<f32>,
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
        ray: Ray2d,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Bvh4Leaf2d, f32, f32) -> VisitControl,
    ) {
        self.visit_ray_bounded::<false>(ray, ray.origin, ray.max_t, filter, mode, visit);
    }

    /// Visits leaves by increasing squared point-to-box distance within each node.
    /// The callback receives the leaf, squared distance and current squared limit.
    pub fn visit_closest_point(
        &self,
        point: Vec2,
        max_dist_sq: f32,
        filter: CollisionFilter,
        visit: impl FnMut(&Bvh4Leaf2d, f32, f32) -> VisitControl,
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
                        distances[slot] =
                            super::distance_lower_bound([(q.x, point.x), (q.y, point.y)]);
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
        ray: Ray2d,
        upper: Vec2,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Bvh4Leaf2d, f32, f32) -> VisitControl,
    ) {
        let mut tied_entry = None;
        self.visit_candidates(ray, upper, limit, filter, mode, |leaf, _, max| {
            let b = leaf.bounds;
            let Some((entry, _)) = super::slab::ray_interval(
                [
                    (f64::from(ray.origin.x), f64::from(upper.x)),
                    (f64::from(ray.origin.y), f64::from(upper.y)),
                ],
                [f64::from(ray.dir.x), f64::from(ray.dir.y)],
                [(b.min.x, b.max.x), (b.min.y, b.max.y)],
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
        ray: Ray2d,
        upper: Vec2,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Bvh4Leaf2d, f32, f32) -> VisitControl,
    ) {
        if self.nodes.is_empty()
            || !limit.is_finite()
            || limit < 0.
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
            RayQuery2d {
                upper,
                tree: self,
                ray,
                limit,
                filter,
                visit,
            },
        );
    }

    /// Sweep a box along `dir` and refine each candidate against the current best hit.
    pub fn cast_aabb_sweep(
        &self,
        bounds: Aabb2,
        dir: Vec2,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: impl FnMut(&Bvh4Leaf2d, f32, f32) -> Option<f32>,
    ) -> Option<RayHit2d> {
        if !bounds.max.is_finite() || bounds.min.x > bounds.max.x || bounds.min.y > bounds.max.y {
            return None;
        }
        let mut best = None;
        self.visit_ray_bounded::<true>(
            Ray2d {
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

    /// Visit sweep candidates and prune using the closest distance returned by the visitor.
    pub fn visit_aabb_sweep_closest(
        &self,
        bounds: Aabb2,
        dir: Vec2,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut refine: impl FnMut(u32) -> Option<f32>,
    ) {
        self.cast_aabb_sweep(bounds, dir, max_t, filter, mode, |leaf, _, _| {
            refine(leaf.leaf_id)
        });
    }

    /// Zero-duplicate self-overlap BVTT across unordered child pairs `(0 <= i < j < 4)`.
    pub fn query_self_pairs(&self, out: &mut Vec<(u32, u32)>) {
        if !self.nodes.is_empty() {
            self.self_pairs_node(0, out);
        }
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
        let n = &self.nodes[node_idx];
        CollisionFilter::new(n.memberships[slot], n.filters[slot])
    }

    fn slot_aabb(&self, node_idx: usize, slot: usize) -> Aabb2 {
        let n = &self.nodes[node_idx];
        Aabb2::new(
            Vec2::new(n.min_x[slot], n.min_y[slot]),
            Vec2::new(n.max_x[slot], n.max_y[slot]),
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
        bi: Aabb2,
        fi: CollisionFilter,
        other: &Self,
        cj: u32,
        bj: Aabb2,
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
                if bi.half_perimeter() >= bj.half_perimeter() {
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
        leaf_aabb: Aabb2,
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

/// Immutable `Arc`-sharable 2D static chunk BLAS anchored to a discrete `f64` chunk origin.
#[derive(Clone, Debug)]
pub struct StaticChunkBvh4_2d {
    /// Global discrete 2D chunk origin (`f64`).
    pub origin: DVec2,
    /// Chunk-local immutable 2D `Bvh4`.
    pub tree: Arc<Bvh4Tree2d>,
}

/// Nearest chunk hit measured from the original double-precision ray origin.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayHit2dF64 {
    /// Global ray parameter.
    pub t: f64,
    /// Winning leaf identifier.
    pub leaf_id: u32,
    /// Deterministic tie-breaking key.
    pub tie_key: u64,
}

impl StaticChunkBvh4_2d {
    /// Share a prebuilt local hierarchy at a finite world origin.
    pub fn try_from_tree(origin: DVec2, tree: Arc<Bvh4Tree2d>) -> Result<Self, PhysicsError> {
        if !origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Self { origin, tree })
    }
    /// Executes an `f64`-origin raycast by subtracting `self.origin` in `f64` before `f32` BLAS
    /// traversal (for near-chunk rays; use [`Self::cast_ray_f64_rebased`] for far rays >1 km).
    pub fn cast_ray_f64<F>(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        leaf_eval: F,
    ) -> Option<RayHit2d>
    where
        F: FnMut(&Bvh4Leaf2d, f32, f32) -> Option<f32>,
    {
        if !self.origin.is_finite() {
            return None;
        }
        let local_ray = Ray2d {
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
        world_origin: DVec2,
        dir: Vec2,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Bvh4Leaf2d, f32, f32) -> VisitControl,
    ) {
        if !self.origin.is_finite() {
            return;
        }
        let local_ray = Ray2d {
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
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: F,
    ) -> Option<RayHit2dF64>
    where
        F: FnMut(&Bvh4Leaf2d, Vec2, f32, f32) -> Option<f32>,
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
        Some(RayHit2dF64 {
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
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Bvh4Leaf2d, Vec2, f32, f32) -> VisitControl,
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
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Bvh4Leaf2d, Vec2, f32, f32, f64) -> VisitControl,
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
        let rel = DVec2::new(
            world_origin.x - self.origin.x,
            world_origin.y - self.origin.y,
        );
        let d64 = DVec2::new(dir.x as f64, dir.y as f64);
        let rb = self.tree.root_bounds();
        // Pad the chunk root slightly in f64 so grazing entries never miss before rebasing.
        let pad = 1.0e-3_f64;
        let orig_arr = [rel.x, rel.y].map(|x| (x, x));
        let dir_arr = [d64.x, d64.y];
        let (t_enter, t_exit) = super::slab::ray_interval(
            orig_arr,
            dir_arr,
            [(rb.min.x, rb.max.x), (rb.min.y, rb.max.y)],
            max_t,
            pad,
        )?;
        let t_enter = super::slab::rebase_start(t_enter, max_t);
        let mut local_max_t = super::slab::local_limit(t_enter, t_exit, max_t, pad);
        if dir == Vec2::ZERO {
            local_max_t = crate::math::min_f32(local_max_t, f32::MAX);
        }
        let [x, y] =
            core::array::from_fn(|i| super::slab::rebase_axis(orig_arr[i].0, dir_arr[i], t_enter));
        let rebased_origin = Vec2::new(x.0, y.0);
        let query = Aabb2::new(Vec2::new(x.1, y.1), Vec2::new(x.2, y.2));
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
                    Some((id, [(b.min.x, b.max.x), (b.min.y, b.max.y)]))
                },
                |index, point, limit, base| {
                    visit(
                        &self.tree.leaves[index],
                        Vec2::new(point[0], point[1]),
                        0.,
                        limit,
                        base,
                    )
                },
            ));
        }
        let ray = Ray2d {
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
                    [(b.min.x, b.max.x), (b.min.y, b.max.y)],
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

    /// Prepares an immutable 2D chunk BLAS off-thread.
    pub fn prepare(origin: DVec2, local_leaves: Vec<Bvh4Leaf2d>) -> Self {
        Self {
            origin,
            tree: Arc::new(Bvh4Tree2d::build_sah(local_leaves)),
        }
    }

    /// World-space conservative `f32` bounding box for static TLAS insertion.
    #[inline]
    pub fn world_bounds_f32(&self) -> Aabb2 {
        Aabb2::from_f64_offset(self.tree.root_bounds(), self.origin)
    }
}

struct AabbQuery2d<'a, F> {
    tree: &'a Bvh4Tree2d,
    aabb: Aabb2,
    filter: CollisionFilter,
    visit: &'a mut F,
}

impl<F: FnMut(u32)> Simd4Dispatch for AabbQuery2d<'_, F> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) {
        let q_min_x = s.splat_f32(self.aabb.min.x);
        let q_min_y = s.splat_f32(self.aabb.min.y);
        let q_max_x = s.splat_f32(self.aabb.max.x);
        let q_max_y = s.splat_f32(self.aabb.max.y);
        let q_filters = s.splat_u32(self.filter.filters);
        let q_memberships = s.splat_u32(self.filter.memberships);
        let zero_u = s.splat_u32(0);

        let mut stack = TraversalStack::<usize>::new();
        stack.push(0);

        while let Some(node_idx) = stack.pop() {
            let node = &self.tree.nodes[node_idx];
            let ox = s.mask_and(
                s.cmp_le(s.load_f32s(&node.min_x), q_max_x),
                s.cmp_ge(s.load_f32s(&node.max_x), q_min_x),
            );
            let oy = s.mask_and(
                s.cmp_le(s.load_f32s(&node.min_y), q_max_y),
                s.cmp_ge(s.load_f32s(&node.max_y), q_min_y),
            );
            let mem_ok = s.mask_not(s.cmp_eq_u32(
                s.bit_and_u32(s.load_u32s(&node.memberships), q_filters),
                zero_u,
            ));
            let fil_ok = s.mask_not(s.cmp_eq_u32(
                s.bit_and_u32(s.load_u32s(&node.filters), q_memberships),
                zero_u,
            ));
            let hit = s.mask_and(s.mask_and(ox, oy), s.mask_and(mem_ok, fil_ok));
            let mut mask = s.bitmask(hit);
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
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

struct RayQuery2d<'a, F> {
    tree: &'a Bvh4Tree2d,
    ray: Ray2d,
    upper: Vec2,
    limit: f32,
    filter: CollisionFilter,
    visit: F,
}

impl<F> Simd4Dispatch for RayQuery2d<'_, F>
where
    F: FnMut(&Bvh4Leaf2d, f32, f32) -> VisitControl,
{
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) -> Self::Output {
        let q_filters = s.splat_u32(self.filter.filters);
        let q_memberships = s.splat_u32(self.filter.memberships);
        let zero_u = s.splat_u32(0);
        let zero_f = s.splat_f32(0.0);

        let root = self.tree.root_bounds;
        let o = self.ray.origin;
        let x = PreparedAxis::new(
            s,
            (o.x, self.upper.x),
            self.ray.dir.x,
            (root.min.x, root.max.x),
            self.ray.max_t,
        );
        let y = PreparedAxis::new(
            s,
            (o.y, self.upper.y),
            self.ray.dir.y,
            (root.min.y, root.max.y),
            self.ray.max_t,
        );
        visit_ordered(
            &self.tree.leaves,
            self.ray.max_t,
            |t| padded_limit(crate::math::min_f32(t, self.limit)),
            |node_idx, best_t_pad| {
                let node = &self.tree.nodes[node_idx];
                let (enter, exit, vx) = x.slab(
                    s,
                    s.load_f32s(&node.min_x),
                    s.load_f32s(&node.max_x),
                    (zero_f, s.splat_f32(best_t_pad)),
                );
                let (t_enter, t_exit, vy) = y.slab(
                    s,
                    s.load_f32s(&node.min_y),
                    s.load_f32s(&node.max_y),
                    (enter, exit),
                );
                let mem_ok = s.mask_not(s.cmp_eq_u32(
                    s.bit_and_u32(s.load_u32s(&node.memberships), q_filters),
                    zero_u,
                ));
                let fil_ok = s.mask_not(s.cmp_eq_u32(
                    s.bit_and_u32(s.load_u32s(&node.filters), q_memberships),
                    zero_u,
                ));
                let hit = s.mask_and(
                    s.mask_and(vx, vy),
                    s.mask_and(s.cmp_le(t_enter, t_exit), s.mask_and(mem_ok, fil_ok)),
                );
                let mask = s.bitmask(hit);
                let mut entries = [0.0; 4];
                s.store_f32s(t_enter, &mut entries);
                (node.child_id, entries, mask)
            },
            self.visit,
        );
    }
}

fn record_hit(
    best: &mut Option<RayHit2d>,
    leaf: &Bvh4Leaf2d,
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
        *best = Some(RayHit2d {
            t,
            leaf_id: leaf.leaf_id,
            tie_key: leaf.tie_key,
        });
        VisitControl::Clip(t)
    } else {
        VisitControl::Continue
    }
}

fn build_node_2d(
    leaves: &[Bvh4Leaf2d],
    indices: &mut [u32],
    base_offset: usize,
    depth: usize,
    nodes: &mut Vec<Bvh4Node2d>,
    left_buf: &mut Vec<u32>,
    right_buf: &mut Vec<u32>,
) -> ((Aabb2, CollisionFilter), u32) {
    let node_idx = nodes.len();
    nodes.push(Bvh4Node2d::EMPTY);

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
        let mid = sah_partition_2d(leaves, indices, left_buf, right_buf);
        let (left, right) = indices.split_at_mut(mid);
        if left.len() <= 1 {
            ranges[range_count] = (0, mid);
            range_count += 1;
        } else {
            let lmid = sah_partition_2d(leaves, left, left_buf, right_buf);
            ranges[range_count] = (0, lmid);
            ranges[range_count + 1] = (lmid, mid);
            range_count += 2;
        }
        if right.len() <= 1 {
            ranges[range_count] = (mid, indices.len());
            range_count += 1;
        } else {
            let rmid = sah_partition_2d(leaves, right, left_buf, right_buf);
            ranges[range_count] = (mid, mid + rmid);
            ranges[range_count + 1] = (mid + rmid, indices.len());
            range_count += 2;
        }
    }

    let mut total_bounds = Aabb2::EMPTY;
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
            let ((b, f), child_node) = build_node_2d(
                leaves,
                &mut indices[start..end],
                base_offset + start,
                depth + 1,
                nodes,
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
        n.max_x[slot] = child_bounds.max.x;
        n.max_y[slot] = child_bounds.max.y;
        n.child_id[slot] = child_id;
        n.memberships[slot] = child_filter.memberships;
        n.filters[slot] = child_filter.filters;

        total_bounds = total_bounds.union(child_bounds);
        total_mem |= child_filter.memberships;
        total_fil |= child_filter.filters;
    }

    (
        (total_bounds, CollisionFilter::new(total_mem, total_fil)),
        node_idx as u32,
    )
}

fn sah_partition_2d(
    leaves: &[Bvh4Leaf2d],
    indices: &mut [u32],
    left_buf: &mut Vec<u32>,
    right_buf: &mut Vec<u32>,
) -> usize {
    let mut centroid_bounds = Aabb2::EMPTY;
    for &idx in indices.iter() {
        let b = leaves[idx as usize].bounds;
        let c = b.center();
        centroid_bounds = centroid_bounds.union(Aabb2::new(c, c));
    }
    let ext = centroid_bounds.max - centroid_bounds.min;
    let use_x = ext.x >= ext.y;
    let axis_min = if use_x {
        centroid_bounds.min.x
    } else {
        centroid_bounds.min.y
    };
    let axis_ext = if use_x { ext.x } else { ext.y };
    if axis_ext <= 1.0e-12 {
        return indices.len() / 2;
    }

    let scale = (SAH_BINS as f32) / axis_ext;
    let bin_of = |b: Aabb2| -> usize {
        let c = b.center();
        let v = if use_x { c.x } else { c.y };
        (((v - axis_min) * scale) as isize).clamp(0, (SAH_BINS - 1) as isize) as usize
    };

    let mut bin_bounds = [Aabb2::EMPTY; SAH_BINS];
    let mut bin_counts = [0usize; SAH_BINS];
    for &idx in indices.iter() {
        let b = bin_of(leaves[idx as usize].bounds);
        bin_bounds[b] = bin_bounds[b].union(leaves[idx as usize].bounds);
        bin_counts[b] += 1;
    }

    let mut left_perim = [0.0f32; SAH_BINS - 1];
    let mut left_count = [0usize; SAH_BINS - 1];
    let mut acc_b = Aabb2::EMPTY;
    let mut acc_c = 0usize;
    for i in 0..(SAH_BINS - 1) {
        acc_b = acc_b.union(bin_bounds[i]);
        acc_c += bin_counts[i];
        left_perim[i] = acc_b.half_perimeter();
        left_count[i] = acc_c;
    }

    let mut best_cost = f32::INFINITY;
    let mut best_split = 0usize;
    let mut r_b = Aabb2::EMPTY;
    let mut r_c = 0usize;
    for i in (0..(SAH_BINS - 1)).rev() {
        r_b = r_b.union(bin_bounds[i + 1]);
        r_c += bin_counts[i + 1];
        if left_count[i] > 0 && r_c > 0 {
            let cost =
                (left_perim[i] * (left_count[i] as f32)) + (r_b.half_perimeter() * (r_c as f32));
            if cost < best_cost {
                best_cost = cost;
                best_split = i;
            }
        }
    }
    if !best_cost.is_finite() {
        return indices.len() / 2;
    }

    left_buf.clear();
    right_buf.clear();
    for &idx in indices.iter() {
        if bin_of(leaves[idx as usize].bounds) <= best_split {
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
    split
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_queries_visit_every_sibling_beyond_inline_capacity() {
        let filter = CollisionFilter::ALL;
        let mode = SimdMode::Scalar4;
        let bounds = Aabb2::new(-Vec2::ONE, Vec2::ONE);
        let leaf = Bvh4Leaf2d {
            bounds,
            filter,
            leaf_id: 7,
            tie_key: 0,
        };
        // Ordered queries descend the first tied slot, overlap queries the last.
        for spine in [0, 3] {
            let mut tree = Bvh4Tree2d::build_sah(alloc::vec![leaf;4]);
            let terminal = tree.nodes[0];
            let mut parent = 0;
            let levels = 64;
            for _ in 0..levels {
                let next = tree.nodes.len();
                for slot in 0..4 {
                    tree.nodes[parent].child_id[slot] =
                        tree.nodes.len() as u32 | ALL_FILTERS_OPEN_BIT;
                    tree.nodes.push(terminal);
                }
                parent = next + spine;
            }
            let expected = (levels * 3 + 1) * 4;
            let mut count = 0;
            tree.query_aabb_with(bounds, filter, mode, |_| count += 1);
            assert_eq!(count, expected);
            count = 0;
            tree.visit_ray(
                Ray2d {
                    origin: Vec2::ZERO,
                    dir: Vec2::X,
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
            Bvh4Tree2d::build_sah(alloc::vec![leaf]).query_cross_pairs(&tree, &mut pairs);
            assert_eq!(pairs.len(), expected);
        }
    }

    #[test]
    fn chunk_rebase_and_box_sweep_preserve_local_precision() {
        let origin = DVec2::new(1.0e12, 45.0);
        let mode = SimdMode::Scalar4;
        let filter = CollisionFilter::ALL;
        let chunk = StaticChunkBvh4_2d::prepare(
            origin,
            alloc::vec![Bvh4Leaf2d {
                bounds: Aabb2::new(Vec2::new(0.25, -1.), Vec2::new(1., 1.)),
                leaf_id: 7,
                tie_key: 1,
                filter,
            }],
        );
        let tree = &chunk.tree;
        assert_eq!(tree.root_filter(), filter);
        assert_eq!(tree.node_count(), 1);
        assert_eq!(tree.leaves()[0].leaf_id, 7);
        let hit = chunk
            .cast_ray_f64_rebased(
                DVec2::new(0., 45.),
                Vec2::X,
                2.0e12,
                filter,
                mode,
                |leaf, local, _, _| Some(leaf.bounds.min.x - local.x),
            )
            .unwrap();
        assert_eq!(hit.t, origin.x + 0.25);
        let mut near = StaticChunkBvh4_2d::try_from_tree(origin, tree.clone()).unwrap();
        assert_eq!(
            near.cast_ray_f64(origin, Vec2::X, 1., filter, mode, |_, entry, _| Some(entry))
                .unwrap()
                .t,
            0.25
        );
        near.origin.x = f64::NAN;
        assert!(
            near.cast_ray_f64_rebased(origin, Vec2::X, 1., filter, mode, |_, _, _, _| Some(0.))
                .is_none()
        );
        assert!(StaticChunkBvh4_2d::try_from_tree(near.origin, tree.clone()).is_err());
        let bounds = Aabb2::new(Vec2::new(-3., -0.5), Vec2::new(-1., 0.5));
        let sweep = tree
            .cast_aabb_sweep(bounds, Vec2::X, 2., filter, mode, |_, entry, _| Some(entry))
            .unwrap();
        assert_eq!((sweep.t, sweep.leaf_id), (1.25, 7));
        let mut seen = None;
        tree.visit_aabb_sweep_closest(bounds, Vec2::X, 2., filter, mode, |id| {
            seen = Some(id);
            Some(1.25)
        });
        assert_eq!(seen, Some(7));
    }
    use alloc::collections::BTreeSet;

    #[test]
    fn tiny_nonzero_direction_crosses_slab() {
        let bounds = Aabb2::new(Vec2::new(0.5, -1.0), Vec2::new(1.5, 1.0));
        let tree = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
            bounds,
            filter: CollisionFilter::ALL,
            leaf_id: 17,
            tie_key: 0
        }]);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let ray = Ray2d {
                origin: Vec2::ZERO,
                dir: Vec2::new(1.0e-20, -0.0),
                max_t: 1.0e20,
            };
            let hit = tree
                .cast_ray(ray, CollisionFilter::ALL, mode, |_, t, _| Some(t))
                .unwrap();
            assert_eq!(hit.leaf_id, 17);
            assert!(hit.t > 0.0 && hit.t <= ray.max_t);

            let stationary = Ray2d {
                dir: Vec2::ZERO,
                ..ray
            };
            assert!(
                tree.cast_ray(stationary, CollisionFilter::ALL, mode, |_, t, _| Some(t))
                    .is_none()
            );
        }
    }
    #[test]
    fn bvh2d_rays_handle_overflowing_slab_displacements() {
        let largest = f32::MAX;
        for (min, max, origin, dir) in [
            (largest * 0.5, largest, -largest, largest),
            (-largest, -largest * 0.5, largest, -largest),
        ] {
            let tree = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
                bounds: Aabb2::new(Vec2::new(min, -1.0), Vec2::new(max, 1.0)),
                leaf_id: 17,
                tie_key: 0,
                filter: CollisionFilter::ALL,
            }]);
            let ray = Ray2d {
                origin: Vec2::new(origin, 0.0),
                dir: Vec2::new(dir, 0.0),
                max_t: 1.5,
            };
            for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
                let hit = tree
                    .cast_ray(ray, CollisionFilter::ALL, mode, |_, entry, _| Some(entry))
                    .expect("expected a hit at the ray limit");
                assert_eq!(hit.leaf_id, 17);
                assert_eq!(hit.t.to_bits(), 1.5_f32.to_bits());
            }
        }
    }

    #[test]
    fn bvh2d_self_pairs_and_raycast_match_brute_force() {
        let mut leaves = Vec::new();
        for i in 0..48u32 {
            let x = ((i % 8) as f32) * 2.0;
            let y = ((i / 8) as f32) * 2.0;
            let f = CollisionFilter::new(1 << (i % 4), 1 << (i % 4));
            leaves.push(Bvh4Leaf2d {
                bounds: Aabb2::new(Vec2::new(x - 1.2, y - 1.2), Vec2::new(x + 1.2, y + 1.2)),
                leaf_id: i,
                tie_key: i as u64,
                filter: f,
            });
        }
        let tree = Bvh4Tree2d::build_sah(leaves.clone());
        let mut got = Vec::new();
        tree.query_self_pairs(&mut got);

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
        let got_set: BTreeSet<_> = got.iter().copied().collect();
        assert_eq!(got.len(), got_set.len());
        assert_eq!(got_set, expected);

        let ray = Ray2d {
            origin: Vec2::new(-5.0, 0.0),
            dir: Vec2::X,
            max_t: 30.0,
        };
        let hit_s = tree
            .cast_ray(ray, CollisionFilter::ALL, SimdMode::Scalar4, |_, t, _| {
                Some(t)
            })
            .expect("expected 2D hit");
        let hit_w = tree
            .cast_ray(ray, CollisionFilter::ALL, SimdMode::Wide4, |_, t, _| {
                Some(t)
            })
            .expect("expected 2D hit");
        assert_eq!(hit_s, hit_w);
        assert_eq!(hit_w.leaf_id, 0);
    }

    #[test]
    fn bvh2d_handles_188_coincident_leaves_boundary_ray_and_nan_rejection() {
        // 188 degenerate overlapping leaves (previously could exceed fixed traversal depth).
        let leaves: Vec<Bvh4Leaf2d> = (0..188u32)
            .map(|i| Bvh4Leaf2d {
                bounds: Aabb2::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0)),
                leaf_id: i,
                tie_key: i as u64,
                filter: CollisionFilter::ALL,
            })
            .collect();
        let tree = Bvh4Tree2d::build_sah(leaves);
        let mut pairs = Vec::new();
        tree.query_self_pairs(&mut pairs);
        assert_eq!(pairs.len(), 188 * 187 / 2);

        let mut aabb_hits = 0usize;
        tree.query_aabb_with(
            Aabb2::new(Vec2::new(0.25, 0.25), Vec2::new(0.75, 0.75)),
            CollisionFilter::ALL,
            SimdMode::Wide4,
            |_| aabb_hits += 1,
        );
        assert_eq!(aabb_hits, 188);

        // Conservative 4-ULP outward slab: grazing corner at `21 * (1/7)` must not miss due to
        // reciprocal rounding.
        let corner_tree = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(3.0, 3.0), Vec2::new(3.0, 3.0)),
            leaf_id: 7,
            tie_key: 7,
            filter: CollisionFilter::ALL,
        }]);
        let grazing_ray = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::new(1.0 / 7.0, 1.0 / 7.0),
            max_t: 25.0,
        };
        let hit = corner_tree.cast_ray(
            grazing_ray,
            CollisionFilter::ALL,
            SimdMode::Wide4,
            |_, t, _| Some(t),
        );
        assert!(
            hit.is_some(),
            "grazing 21*(1/7) ray must not miss AABB slab"
        );

        // NaN ray parameters must be rejected safely.
        assert!(
            corner_tree
                .cast_ray(
                    Ray2d {
                        origin: Vec2::ZERO,
                        dir: Vec2::new(f32::NAN, 1.0),
                        max_t: 10.0,
                    },
                    CollisionFilter::ALL,
                    SimdMode::Wide4,
                    |_, t, _| Some(t),
                )
                .is_none()
        );
        assert!(
            corner_tree
                .cast_ray(
                    Ray2d {
                        origin: Vec2::ZERO,
                        dir: Vec2::X,
                        max_t: f32::NAN,
                    },
                    CollisionFilter::ALL,
                    SimdMode::Wide4,
                    |_, t, _| Some(t),
                )
                .is_none()
        );

        // Cross-tree pairs preserve `(self_id, other_id)` order even when `self_id > other_id`.
        let tree_a = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::ZERO, Vec2::splat(1.0)),
            leaf_id: 99,
            tie_key: 99,
            filter: CollisionFilter::ALL,
        }]);
        let tree_b = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::ZERO, Vec2::splat(1.0)),
            leaf_id: 3,
            tie_key: 3,
            filter: CollisionFilter::ALL,
        }]);
        let mut cross = Vec::new();
        tree_a.query_cross_pairs(&tree_b, &mut cross);
        assert_eq!(cross, alloc::vec![(99, 3)]);
    }

    #[test]
    fn grazing_at_half_the_smallest_subnormal_survives_simd_pruning() {
        // Both true times are 2^-150. Multiplying by the rounded reciprocal
        // of 3 rounds entry up to 2^-149, while the exact exit rounds to zero.
        let scale = (1u32 << 30) as f32;
        let distance = 0.5 * (f32::from_bits(1) * scale);
        let filter = CollisionFilter::ALL;
        let leaf = Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(3. * distance, -1.), Vec2::new(1., distance)),
            leaf_id: 7,
            tie_key: 1,
            filter,
        };
        // Clipping to the rounded zero must preserve the exact tie.
        let tree = Bvh4Tree2d::build_sah(alloc::vec![
            leaf,
            Bvh4Leaf2d {
                leaf_id: 8,
                tie_key: 0,
                ..leaf
            }
        ]);
        let ray = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::new(3., 1.) * scale,
            max_t: f32::from_bits(1),
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let hit = tree.cast_ray(ray, filter, mode, |_, t, _| Some(t)).unwrap();
            assert_eq!(hit.t, 0.);
            assert_eq!(hit.leaf_id, 8);
            assert!(
                tree.cast_ray(Ray2d { max_t: 0., ..ray }, filter, mode, |_, t, _| Some(t))
                    .is_none()
            );
        }
    }

    #[test]
    fn downward_rounding_cannot_admit_an_entry_past_the_clip() {
        let filter = CollisionFilter::ALL;
        let tree = Bvh4Tree2d::build_sah(alloc::vec![Bvh4Leaf2d {
            bounds: Aabb2::new(Vec2::new(1., -1.), Vec2::new(2., 1.)),
            leaf_id: 7,
            tie_key: 1,
            filter,
        }]);
        let ray = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::X * 3.,
            max_t: f32::from_bits(0x3eaaaaaa),
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            assert!(
                tree.cast_ray(ray, filter, mode, |_, t, _| Some(t))
                    .is_none()
            );
            let longer = Ray2d { max_t: 1., ..ray };
            assert!(
                tree.cast_ray_bounded(longer, ray.max_t, filter, mode, |_, t, _| Some(t))
                    .is_none()
            );
        }
    }

    #[test]
    fn rebased_rays_keep_grazing_corners_exact_endpoints_and_initial_overlap() {
        let filter = CollisionFilter::ALL;
        let corner = Aabb2::new(Vec2::new(0., -2.), Vec2::new(1., -1.));
        let slab = Aabb2::new(Vec2::new(1. / 256., -1.), Vec2::ONE);
        let end = 50_000. + 1. / 256.;
        for (bounds, origin, dir, max_t, expected) in [
            (
                corner,
                DVec2::new(-50_000., -50_001.),
                Vec2::X + Vec2::Y,
                50_000.8,
                50_000.,
            ),
            (slab, DVec2::X * -50_000., Vec2::X, end, end),
            (slab, DVec2::X * 0.5, Vec2::ZERO, 1e40, 0.),
            (slab, DVec2::X * 0.5, Vec2::X * 1e-40, 1e40, 0.),
        ] {
            let chunk = StaticChunkBvh4_2d::prepare(
                DVec2::ZERO,
                alloc::vec![Bvh4Leaf2d {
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
        let chunk = StaticChunkBvh4_2d::prepare(
            DVec2::ZERO,
            alloc::vec![Bvh4Leaf2d {
                bounds: Aabb2::new(Vec2::new(2., -1.), Vec2::new(3., 1.)),
                leaf_id: 7,
                tie_key: 1,
                filter,
            }],
        );
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let cast = |max_t| {
                chunk.cast_ray_f64_rebased(
                    DVec2::X * -49_998.,
                    Vec2::X,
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
        let ray = Ray2d {
            origin: Vec2::ZERO,
            dir: Vec2::new(7.0, 0.0),
            max_t: 0.75,
        };
        let bounds = Aabb2::new(Vec2::new(5.25, -1.0), Vec2::new(6.25, 1.0));
        let modes = [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
            SimdMode::Auto,
        ];
        for count in [4usize, 5, 8, 16] {
            let leaves: Vec<Bvh4Leaf2d> = (0..count)
                .map(|i| Bvh4Leaf2d {
                    bounds,
                    leaf_id: (count - i) as u32,
                    tie_key: (count - i) as u64,
                    filter: CollisionFilter::ALL,
                })
                .collect();
            let tree = Bvh4Tree2d::build_sah(leaves);
            for mode in modes {
                // Exact analytical hit at t = 5.25 / 7.0 == 0.75 must be found with deterministic
                // lowest `(tie_key, leaf_id) == (1, 1)` tie-breaking.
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
    let mut tree = Bvh4Tree2d::try_build_sah(alloc::vec![Bvh4Leaf2d {
        bounds: Aabb2::new(Vec2::ZERO, Vec2::X),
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
