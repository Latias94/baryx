// Included by tree2d and tree3d, like dynamic.rs. Type imports select concrete
// layouts. The dimension modules provide the cost metric, axis conversion,
// filter storage and SIMD kernels. No dimension checks occur during traversal.
use super::slab::padded_limit;
use super::{TraversalStack, VisitControl, visit_ordered};
use crate::math::{canonicalize_zero_f32, narrow_down_f32};
use crate::simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4};

include!("axial.rs");

const SAH_BINS: usize = 8;
const MAX_SAH_DEPTH: usize = 12;
// After the SAH budget, quartering removes two index bits per level.
const _: () = assert!(
    MAX_SAH_DEPTH + (CHILD_INDEX_MASK.ilog2() as usize).div_ceil(2) <= super::MAX_BVH_DEPTH
);

#[inline(always)]
fn axes(lo: Vector, hi: Vector) -> [(f32, f32); DIM] {
    let lo = components(lo);
    let hi = components(hi);
    core::array::from_fn(|i| (lo[i], hi[i]))
}

// Dynamic publication can replay raw node copies into an old back buffer.
// Keep the proof with the node storage so that *any* untracked mutable
// access (including replay) revokes it. A checked refit can only weaken it.
#[derive(Clone, Debug, Default)]
pub(super) struct NodeStorage {
    data: Vec<Node>,
    all_leaves_accept_all_filters: bool,
}
// Node equality is structural. A replayed back buffer may conservatively
// lack the traversal shortcut even when every node field is identical.
impl PartialEq for NodeStorage {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}
impl core::ops::Deref for NodeStorage {
    type Target = Vec<Node>;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}
impl core::ops::DerefMut for NodeStorage {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.all_leaves_accept_all_filters = false;
        &mut self.data
    }
}

impl Tree {
    // Both SAH construction and incremental refits publish the same tagged slot.
    #[inline(always)]
    pub(super) fn write_slot(
        &mut self,
        i: usize,
        k: usize,
        child: u32,
        area: Area,
        filter: CollisionFilter,
    ) {
        let proven = self.nodes.all_leaves_accept_all_filters
            && (child == EMPTY_SLOT
                || child & IS_LEAF_BIT == 0
                || filter.matches(CollisionFilter::ALL));
        let n = &mut self.nodes[i];
        n.child_id[k] = if child == EMPTY_SLOT {
            EMPTY_SLOT
        } else if filter.filters == u32::MAX {
            child | ALL_FILTERS_OPEN_BIT
        } else {
            child & !ALL_FILTERS_OPEN_BIT
        };
        n.min_x[k] = area.min.x;
        n.min_y[k] = area.min.y;
        n.max_x[k] = area.max.x;
        n.max_y[k] = area.max.y;
        n.memberships[k] = filter.memberships;
        self.write_layout_fields(i, k, area, filter.filters);
        self.nodes.all_leaves_accept_all_filters = proven;
    }

    #[inline(always)]
    fn visit_aabb<const PASS_SLOT: bool>(
        &self,
        filter: CollisionFilter,
        mask_for: impl Fn(&Node) -> u32,
        visit: &mut impl FnMut(u32),
    ) {
        // ALL still rejects leaves with a zero mask on either side. Checking
        // those at the leaf avoids touching filter storage on internal nodes.
        let all = filter == CollisionFilter::ALL;
        let proven = all && self.nodes.all_leaves_accept_all_filters;
        let mut emit = |child: usize| {
            if PASS_SLOT {
                if proven || !all || self.leaves[child].filter.matches(filter) {
                    visit(child as u32);
                }
            } else {
                let leaf = &self.leaves[child];
                if proven || !all || leaf.filter.matches(filter) {
                    visit(leaf.leaf_id);
                }
            }
        };
        let mut stack = TraversalStack::<u32>::new();
        let mut index = 0usize;
        loop {
            let node = &self.nodes[index];
            let mut mask = mask_for(node);
            if mask != 0 {
                if mask & (mask - 1) == 0 {
                    let slot = mask.trailing_zeros() as usize;
                    let cid = node.child_id[slot];
                    if cid != EMPTY_SLOT && (all || self.accepts_lane(index, slot, filter)) {
                        let child = (cid & CHILD_INDEX_MASK) as usize;
                        if cid & IS_LEAF_BIT != 0 {
                            emit(child);
                        } else {
                            index = child;
                            continue;
                        }
                    }
                } else {
                    let mut direct = None;
                    while mask != 0 {
                        let slot = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let cid = node.child_id[slot];
                        if cid == EMPTY_SLOT || (!all && !self.accepts_lane(index, slot, filter)) {
                            continue;
                        }
                        let child = cid & CHILD_INDEX_MASK;
                        if cid & IS_LEAF_BIT != 0 {
                            emit(child as usize);
                        } else if let Some(previous) = direct.replace(child) {
                            stack.push(previous);
                        }
                    }
                    if let Some(child) = direct {
                        index = child as usize;
                        continue;
                    }
                }
            }
            let Some(next) = stack.pop() else {
                return;
            };
            index = next as usize;
        }
    }

    /// Build a hierarchy after checking index and allocation limits.
    pub fn try_build_sah(leaves: Vec<Leaf>) -> Result<Self, PhysicsError> {
        let mut tree = Self::default();
        tree.try_rebuild_sah_with_scratch(&leaves, &mut Scratch::default())?;
        Ok(tree)
    }
    /// Reserve the full build before discarding the current hierarchy.
    pub fn try_rebuild_sah_with_scratch(
        &mut self,
        leaves: &[Leaf],
        scratch: &mut Scratch,
    ) -> Result<(), PhysicsError> {
        self.reserve_build(leaves.len(), scratch)?;
        self.rebuild_sah_with_scratch(leaves, scratch);
        Ok(())
    }
    fn reserve_build(&mut self, count: usize, scratch: &mut Scratch) -> Result<(), PhysicsError> {
        if count > CHILD_INDEX_MASK as usize / 2 {
            return Err(PhysicsError::CapacityExceeded);
        }
        // Each internal node branches at least twice except a single-leaf root.
        self.reserve_nodes(count)?;
        reserve(&mut self.leaves, count)?;
        Self::reserve_scratch(scratch, count)
    }

    pub(super) fn reserve_scratch(scratch: &mut Scratch, count: usize) -> Result<(), PhysicsError> {
        reserve(&mut scratch.indices, count)?;
        reserve(&mut scratch.left_buf, count)?;
        reserve(&mut scratch.right_buf, count)?;
        Self::reserve_scratch_extra(scratch)
    }

    /// Builds a DFS-ordered `Bvh4` tree using an 8-bin SAH splitter.
    pub fn build_sah(leaves: Vec<Leaf>) -> Self {
        let mut tree = Self::default();
        let mut scratch = Scratch::default();
        tree.rebuild_sah_with_scratch(&leaves, &mut scratch);
        tree
    }

    /// Rebuilds this tree in-place using reusable `scratch`, performing zero steady-state
    /// heap allocations once capacities are warmed.
    pub fn rebuild_sah_with_scratch(&mut self, input_leaves: &[Leaf], scratch: &mut Scratch) {
        assert!(
            input_leaves.len() <= (CHILD_INDEX_MASK as usize) / 2,
            "BVH leaf count exceeds 29-bit index space"
        );
        self.clear_nodes();
        self.leaves.clear();
        if input_leaves.is_empty() {
            self.root_bounds = Area::EMPTY;
            self.root_filter = CollisionFilter::NONE;
            return;
        }
        let est_nodes = input_leaves.len().div_ceil(3).max(1);
        self.reserve_static_nodes(est_nodes);
        scratch.indices.clear();
        scratch.indices.reserve(input_leaves.len());
        for i in 0..input_leaves.len() {
            scratch.indices.push(i as u32);
        }
        let ((root_bounds, root_filter), _) = build_node(
            input_leaves,
            &mut scratch.indices,
            0,
            0,
            self,
            &mut scratch.left_buf,
            &mut scratch.right_buf,
        );
        self.pack_top_levels(scratch);
        self.leaves.reserve(input_leaves.len());
        let mut all = true;
        for &idx in &scratch.indices {
            let leaf = input_leaves[idx as usize];
            all &= leaf.filter.matches(CollisionFilter::ALL);
            self.leaves.push(leaf);
        }
        self.nodes.all_leaves_accept_all_filters = all;
        self.root_bounds = root_bounds;
        self.root_filter = root_filter;
    }

    /// Number of stored leaves.
    #[inline(always)]
    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    /// Number of internal 128B `Node` nodes.
    #[inline(always)]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Union bounding box of all leaves in this tree.
    #[inline(always)]
    pub fn root_bounds(&self) -> Area {
        self.root_bounds
    }

    /// Union bilateral filter of all leaves in this tree.
    #[inline(always)]
    pub fn root_filter(&self) -> CollisionFilter {
        self.root_filter
    }

    /// Returns stored leaves in DFS order.
    #[inline(always)]
    pub fn leaves(&self) -> &[Leaf] {
        &self.leaves
    }

    /// Returns hot 128B `Node` slice.
    #[inline(always)]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Verifies structural BVH4 hierarchy, reachability, bounds containment, and filter invariants.
    pub fn validate_invariants(&self) -> Result<(), PhysicsError> {
        if !self.node_filters_len_ok() {
            return Err(PhysicsError::BinaryMalformed);
        }
        if self.leaves.is_empty() {
            if !self.nodes.is_empty()
                || self.root_bounds != Area::EMPTY
                || self.root_filter != CollisionFilter::NONE
            {
                return Err(PhysicsError::BinaryMalformed);
            }
            return Ok(());
        }
        if self.nodes.is_empty()
            || !self.root_bounds.min.is_finite()
            || !self.root_bounds.max.is_finite()
            || !self.root_bounds.intersects(self.root_bounds)
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut seen_nodes = alloc::vec![false; self.nodes.len()];
        let mut seen_leaves = alloc::vec![false; self.leaves.len()];
        let mut stack = alloc::vec![(0usize, self.root_bounds, self.root_filter, 1usize)];
        while let Some((node_idx, parent_bounds, parent_filter, depth)) = stack.pop() {
            if depth > super::MAX_BVH_DEPTH || core::mem::replace(&mut seen_nodes[node_idx], true) {
                return Err(PhysicsError::BinaryMalformed);
            }
            let node = &self.nodes[node_idx];
            let mut union = Area::EMPTY;
            let mut filter = CollisionFilter::NONE;
            for (k, &cid) in node.child_id.iter().enumerate() {
                if cid == EMPTY_SLOT {
                    let empty = self.slot_aabb(node_idx, k);
                    if empty != Area::EMPTY
                        || self.raw_slot_filter(node_idx, k) != CollisionFilter::NONE
                    {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    continue;
                }
                let slot_aabb = self.slot_aabb(node_idx, k);
                if !slot_aabb.min.is_finite()
                    || !slot_aabb.max.is_finite()
                    || !slot_aabb.intersects(slot_aabb)
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let raw_filter = self.raw_slot_filter(node_idx, k);
                let slot_filter = self.slot_filter(node_idx, k);
                if ((cid & ALL_FILTERS_OPEN_BIT) != 0 && raw_filter.filters != u32::MAX)
                    || slot_filter != raw_filter
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
                union = union.union(slot_aabb);
                filter.memberships |= raw_filter.memberships;
                filter.filters |= raw_filter.filters;
                let child = (cid & CHILD_INDEX_MASK) as usize;
                if (cid & IS_LEAF_BIT) != 0 {
                    if child >= self.leaves.len()
                        || core::mem::replace(&mut seen_leaves[child], true)
                    {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    let leaf = self.leaves[child];
                    if slot_aabb != leaf.bounds
                        || raw_filter != leaf.filter
                        || (self.nodes.all_leaves_accept_all_filters
                            && !leaf.filter.matches(CollisionFilter::ALL))
                    {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                } else {
                    if child >= self.nodes.len() || seen_nodes[child] {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    stack.push((child, slot_aabb, raw_filter, depth + 1));
                }
            }
            if union != parent_bounds || filter != parent_filter {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        if !seen_nodes.into_iter().all(|v| v) || !seen_leaves.into_iter().all(|v| v) {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(())
    }

    /// 4-wide SIMD AABB overlap query invoking `visit` for each matching `leaf_id` with zero alloc.
    pub fn query_aabb_with<F>(
        &self,
        aabb: Area,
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
            AabbQuery::<false, _> {
                tree: self,
                aabb,
                filter,
                visit: &mut visit,
            },
        );
    }

    /// 4-wide SIMD AABB overlap query invoking `visit` with each matching BVH leaf slot index
    /// (`0..self.leaf_count()`), skipping leaf-array reads when filters are open.
    pub fn visit_aabb_slots_with<F>(
        &self,
        aabb: Area,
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
            AabbQuery::<true, _> {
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
        aabb: Area,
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
        ray: Ray,
        filter: CollisionFilter,
        mode: SimdMode,
        leaf_eval: F,
    ) -> Option<Hit>
    where
        F: FnMut(&Leaf, f32, f32) -> Option<f32>,
    {
        self.cast_ray_bounded(ray, ray.max_t, filter, mode, leaf_eval)
    }

    /// Prune against a prior best distance while preserving the ray's refinement interval.
    pub fn cast_ray_bounded<F>(
        &self,
        ray: Ray,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: F,
    ) -> Option<Hit>
    where
        F: FnMut(&Leaf, f32, f32) -> Option<f32>,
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
        ray: Ray,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Leaf, f32, f32) -> VisitControl,
    ) {
        self.visit_ray_bounded::<false>(ray, ray.origin, ray.max_t, filter, mode, visit);
    }

    /// Visits conservative SIMD-pruned ray candidates in front-to-back sibling order without
    /// a redundant per-leaf `f64` AABB slab re-test. Intended for callers that immediately
    /// perform exact geometric refinement on each leaf's shape.
    pub fn visit_ray_candidates(
        &self,
        ray: Ray,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Leaf, f32, f32) -> VisitControl,
    ) {
        self.visit_candidates(ray, ray.origin, ray.max_t, filter, mode, visit);
    }

    /// Visits leaves by increasing squared point-to-box distance within each node.
    /// The callback receives the leaf, squared distance and current squared limit.
    pub fn visit_closest_point(
        &self,
        point: Vector,
        max_dist_sq: f32,
        filter: CollisionFilter,
        visit: impl FnMut(&Leaf, f32, f32) -> VisitControl,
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
                        distances[slot] = super::distance_lower_bound(axes(q, point));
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
        ray: Ray,
        upper: Vector,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Leaf, f32, f32) -> VisitControl,
    ) {
        self.visit_ray_bounded_indexed::<ROUNDED_HITS>(
            ray,
            upper,
            limit,
            filter,
            mode,
            |_, leaf, lower, max| visit(leaf, lower, max),
        );
    }

    fn visit_ray_bounded_indexed<const ROUNDED_HITS: bool>(
        &self,
        ray: Ray,
        upper: Vector,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(u32, &Leaf, f32, f32) -> VisitControl,
    ) {
        let origin = axes(ray.origin, upper).map(|(lo, hi)| (f64::from(lo), f64::from(hi)));
        let direction = components(ray.dir).map(f64::from);
        let mut tied_entry = None;
        self.visit_candidates_indexed(ray, upper, limit, filter, mode, |slot, leaf, _, max| {
            let b = leaf.bounds;
            let Some((entry, _)) = super::slab::ray_interval(
                origin,
                direction,
                axes(b.min, b.max),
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
            let control = visit(slot, leaf, lower, max);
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
        ray: Ray,
        upper: Vector,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Leaf, f32, f32) -> VisitControl,
    ) {
        self.visit_candidates_indexed(ray, upper, limit, filter, mode, |_, leaf, entry, max| {
            visit(leaf, entry, max)
        });
    }

    fn visit_candidates_indexed(
        &self,
        ray: Ray,
        upper: Vector,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(u32, &Leaf, f32, f32) -> VisitControl,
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
            RayQuery {
                upper,
                limit,
                tree: self,
                ray,
                filter,
                visit,
            },
        );
    }

    /// Zero-duplicate self-overlap BVTT across unordered child pairs `(0 <= i < j < 4)`.
    ///
    /// Emits canonical `(min_leaf_id, max_leaf_id)` pairs passing bilateral filter checks.
    pub fn query_self_pairs(&self, out: &mut Vec<(u32, u32)>) {
        self.query_self_pairs_with(|a, b| {
            out.push((a, b));
            true
        });
    }

    /// Streams canonical self-overlaps. Returning false stops traversal immediately.
    /// Returns true if the traversal completed.
    pub fn query_self_pairs_with(&self, mut visit: impl FnMut(u32, u32) -> bool) -> bool {
        self.nodes.is_empty() || self.self_pairs_node(0, &mut visit).is_some()
    }

    /// Zero-duplicate cross-tree BVTT between self and other with bilateral filter pruning.
    pub fn query_cross_pairs(&self, other: &Self, out: &mut Vec<(u32, u32)>) {
        self.query_cross_pairs_with(other, |a, b| {
            out.push((a, b));
            true
        });
    }

    /// Streams directed cross-tree overlaps until the visitor returns false.
    /// Returns true if the traversal completed.
    pub fn query_cross_pairs_with(
        &self,
        other: &Self,
        mut visit: impl FnMut(u32, u32) -> bool,
    ) -> bool {
        self.nodes.is_empty()
            || other.nodes.is_empty()
            || !self.root_filter.matches(other.root_filter)
            || !self.root_bounds.intersects(other.root_bounds)
            || self.cross_nodes(0, other, 0, &mut visit).is_some()
    }

    fn self_pairs_node(
        &self,
        node_idx: usize,
        out: &mut impl FnMut(u32, u32) -> bool,
    ) -> Option<()> {
        let node = &self.nodes[node_idx];
        // Recurse into internal children first.
        for &cid in &node.child_id {
            if cid != EMPTY_SLOT && (cid & IS_LEAF_BIT) == 0 {
                self.self_pairs_node((cid & CHILD_INDEX_MASK) as usize, out)?;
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
                self.collide_pair_slots(ci, bi, fi, self, cj, bj, fj, true, out)?;
            }
        }
        Some(())
    }

    fn cross_nodes(
        &self,
        idx_a: usize,
        other: &Self,
        idx_b: usize,
        out: &mut impl FnMut(u32, u32) -> bool,
    ) -> Option<()> {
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
                self.collide_pair_slots(ci, bi, fi, other, cj, bj, fj, false, out)?;
            }
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn collide_pair_slots(
        &self,
        ci: u32,
        bi: Area,
        fi: CollisionFilter,
        other: &Self,
        cj: u32,
        bj: Area,
        fj: CollisionFilter,
        canonicalize_order: bool,
        out: &mut impl FnMut(u32, u32) -> bool,
    ) -> Option<()> {
        let i_leaf = (ci & IS_LEAF_BIT) != 0;
        let j_leaf = (cj & IS_LEAF_BIT) != 0;
        let idx_i = (ci & CHILD_INDEX_MASK) as usize;
        let idx_j = (cj & CHILD_INDEX_MASK) as usize;

        match (i_leaf, j_leaf) {
            (true, true) => {
                let a = self.leaves[idx_i].leaf_id;
                let b = other.leaves[idx_j].leaf_id;
                if canonicalize_order && a > b {
                    out(b, a).then_some(())?;
                } else {
                    out(a, b).then_some(())?;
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
                )?;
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
                )?;
            }
            (false, false) => {
                if metric(bi) >= metric(bj) {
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
                            )?;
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
                            )?;
                        }
                    }
                }
            }
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn collide_leaf_vs_node(
        &self,
        leaf_slot: usize,
        leaf_aabb: Area,
        leaf_filter: CollisionFilter,
        other: &Self,
        node_idx: usize,
        canonicalize_order: bool,
        swapped: bool,
        out: &mut impl FnMut(u32, u32) -> bool,
    ) -> Option<()> {
        let mut stack = TraversalStack::<u32>::new();
        stack.push(node_idx as u32);
        let leaf_id = self.leaves[leaf_slot].leaf_id;

        while let Some(cur) = stack.pop() {
            let cur = cur as usize;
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
                        out(b_id, a).then_some(())?;
                    } else {
                        out(a, b_id).then_some(())?;
                    }
                } else {
                    stack.push(cid & CHILD_INDEX_MASK);
                }
            }
        }
        Some(())
    }
}

impl Chunk {
    /// Prepares an immutable static chunk BLAS completely off-thread.
    pub fn prepare(origin: DVector, local_leaves: Vec<Leaf>) -> Self {
        Self {
            origin,
            tree: Arc::new(Tree::build_sah(local_leaves)),
        }
    }

    /// World-space conservative `f32` bounding box for static TLAS insertion.
    #[inline]
    pub fn world_bounds_f32(&self) -> Area {
        Area::from_f64_offset(self.tree.root_bounds(), self.origin)
    }

    /// Executes an `f64`-origin raycast by subtracting `self.origin` in `f64` before `f32` BLAS
    /// traversal (for near-chunk rays; use [`Self::cast_ray_f64_rebased`] for far rays >1 km).
    pub fn cast_ray_f64<F>(
        &self,
        world_origin: DVector,
        dir: Vector,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        leaf_eval: F,
    ) -> Option<Hit>
    where
        F: FnMut(&Leaf, f32, f32) -> Option<f32>,
    {
        if !self.origin.is_finite() {
            return None;
        }
        let local_ray = Ray {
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
        world_origin: DVector,
        dir: Vector,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(&Leaf, f32, f32) -> VisitControl,
    ) {
        if !self.origin.is_finite() {
            return;
        }
        let local_ray = Ray {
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
        world_origin: DVector,
        dir: Vector,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: F,
    ) -> Option<Hit64>
    where
        F: FnMut(&Leaf, Vector, f32, f32) -> Option<f32>,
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
        Some(Hit64 {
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
        world_origin: DVector,
        dir: Vector,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Leaf, Vector, f32, f32) -> VisitControl,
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
        world_origin: DVector,
        dir: Vector,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(&Leaf, Vector, f32, f32, f64) -> VisitControl,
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
        let origin = world_origin.to_array();
        let chunk = self.origin.to_array();
        let orig_arr = core::array::from_fn(|i| {
            let x = origin[i] - chunk[i];
            (x, x)
        });
        let dir_arr = components(dir).map(f64::from);
        let rb = self.tree.root_bounds();
        // Pad the chunk root slightly in f64 so grazing entries never miss before rebasing.
        let pad = 1.0e-3_f64;
        let (t_enter, t_exit) =
            super::slab::ray_interval(orig_arr, dir_arr, axes(rb.min, rb.max), max_t, pad)?;
        let t_enter = super::slab::rebase_start(t_enter, max_t);
        let mut local_max_t = super::slab::local_limit(t_enter, t_exit, max_t, pad);
        if dir == Vector::ZERO {
            local_max_t = crate::math::min_f32(local_max_t, f32::MAX);
        }
        let rebased: [_; DIM] =
            core::array::from_fn(|i| super::slab::rebase_axis(orig_arr[i].0, dir_arr[i], t_enter));
        let rebased_origin = vector(rebased.map(|a| a.0));
        let query = Area::new(vector(rebased.map(|a| a.1)), vector(rebased.map(|a| a.2)));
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
                    Some((id, axes(b.min, b.max)))
                },
                |index, point, limit, base| {
                    visit(&self.tree.leaves[index], vector(point), 0., limit, base)
                },
            ));
        }
        let ray = Ray {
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
                let Some((local_f64, _)) = super::slab::ray_interval_from_base(
                    orig_arr,
                    dir_arr,
                    t_enter,
                    axes(b.min, b.max),
                    max_t,
                ) else {
                    return VisitControl::Continue;
                };
                let local = narrow_down_f32(local_f64);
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

struct AabbQuery<'a, const PASS_SLOT: bool, F> {
    tree: &'a Tree,
    aabb: Area,
    filter: CollisionFilter,
    visit: &'a mut F,
}

struct RayQuery<'a, F> {
    tree: &'a Tree,
    ray: Ray,
    upper: Vector,
    limit: f32,
    filter: CollisionFilter,
    visit: F,
}

impl<F: FnMut(u32, &Leaf, f32, f32) -> VisitControl> Simd4Dispatch for RayQuery<'_, F> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) {
        let intersect = self.tree.ray_kernel(s, self.ray, self.upper, self.filter);
        super::visit_ordered_indexed(
            &self.tree.leaves,
            self.ray.max_t,
            |t| padded_limit(crate::math::min_f32(t, self.limit)),
            |index, cutoff| {
                let (mask, entry) = intersect(index, cutoff);
                let mut entries = [0.; 4];
                s.store_f32s(entry, &mut entries);
                (self.tree.nodes[index].child_id, entries, mask)
            },
            self.visit,
        );
    }
}

#[inline(always)]
fn record_hit(best: &mut Option<Hit>, leaf: &Leaf, hit: Option<f32>, limit: f32) -> VisitControl {
    if let Some(t) = hit
        && t >= 0.0
        && t <= limit
        && best.is_none_or(|prev| {
            t < prev.t
                || (t == prev.t && (leaf.tie_key, leaf.leaf_id) < (prev.tie_key, prev.leaf_id))
        })
    {
        let t = canonicalize_zero_f32(t);
        *best = Some(Hit {
            t,
            leaf_id: leaf.leaf_id,
            tie_key: leaf.tie_key,
        });
        VisitControl::Clip(t)
    } else {
        VisitControl::Continue
    }
}

fn build_node(
    leaves: &[Leaf],
    indices: &mut [u32],
    base_offset: usize,
    depth: usize,
    tree: &mut Tree,
    left_buf: &mut Vec<u32>,
    right_buf: &mut Vec<u32>,
) -> ((Area, CollisionFilter), u32) {
    let node_idx = tree.append_node();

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
        let mid = sah_partition(leaves, indices, left_buf, right_buf);
        let (left, right) = indices.split_at_mut(mid);
        if left.len() <= 1 {
            ranges[range_count] = (0, mid);
            range_count += 1;
        } else {
            let lmid = sah_partition(leaves, left, left_buf, right_buf);
            ranges[range_count] = (0, lmid);
            ranges[range_count + 1] = (lmid, mid);
            range_count += 2;
        }
        if right.len() <= 1 {
            ranges[range_count] = (mid, indices.len());
            range_count += 1;
        } else {
            let rmid = sah_partition(leaves, right, left_buf, right_buf);
            ranges[range_count] = (mid, mid + rmid);
            ranges[range_count + 1] = (mid + rmid, indices.len());
            range_count += 2;
        }
    }

    let mut total_bounds = Area::EMPTY;
    let mut total_mem = 0u32;
    let mut total_fil = 0u32;

    for (slot, &(start, end)) in ranges.iter().take(range_count).enumerate() {
        let count = end - start;
        let (child_bounds, child_filter, child_id) = if count == 1 {
            let leaf = &leaves[indices[start] as usize];
            let leaf_slot = (base_offset + start) as u32;
            (leaf.bounds, leaf.filter, IS_LEAF_BIT | leaf_slot)
        } else {
            let ((b, f), child_node) = build_node(
                leaves,
                &mut indices[start..end],
                base_offset + start,
                depth + 1,
                tree,
                left_buf,
                right_buf,
            );
            (b, f, child_node)
        };
        tree.write_slot(node_idx, slot, child_id, child_bounds, child_filter);

        total_bounds = total_bounds.union(child_bounds);
        total_mem |= child_filter.memberships;
        total_fil |= child_filter.filters;
    }

    (
        (total_bounds, CollisionFilter::new(total_mem, total_fil)),
        node_idx as u32,
    )
}

fn sah_partition(
    leaves: &[Leaf],
    indices: &mut [u32],
    left_buf: &mut Vec<u32>,
    right_buf: &mut Vec<u32>,
) -> usize {
    let mut centroid_bounds = Area::EMPTY;
    for &idx in indices.iter() {
        let c = leaves[idx as usize].bounds.center();
        centroid_bounds = centroid_bounds.union(Area::new(c, c));
    }
    let ext = centroid_bounds.max - centroid_bounds.min;
    let axis = longest_axis(ext);
    let axis_min = components(centroid_bounds.min)[axis];
    let axis_ext = components(ext)[axis];

    if axis_ext <= 1.0e-12 {
        return indices.len() / 2;
    }

    let mut bin_bounds = [Area::EMPTY; SAH_BINS];
    let mut bin_counts = [0usize; SAH_BINS];
    let scale = (SAH_BINS as f32) / axis_ext;

    let bin_of = |c: Vector| -> usize {
        let v = components(c)[axis];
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
    let mut acc_b = Area::EMPTY;
    let mut acc_c = 0usize;
    for i in 0..(SAH_BINS - 1) {
        acc_b = acc_b.union(bin_bounds[i]);
        acc_c += bin_counts[i];
        left_area[i] = metric(acc_b);
        left_count[i] = acc_c;
    }

    let mut best_cost = f32::INFINITY;
    let mut best_split = 0usize;
    let mut r_b = Area::EMPTY;
    let mut r_c = 0usize;
    for i in (0..(SAH_BINS - 1)).rev() {
        r_b = r_b.union(bin_bounds[i + 1]);
        r_c += bin_counts[i + 1];
        if left_count[i] > 0 && r_c > 0 {
            let cost = (left_area[i] * (left_count[i] as f32)) + (metric(r_b) * (r_c as f32));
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
    split
}

#[cfg(test)]
include!("tree_invariant_tests.rs");

#[test]
fn oversized_rebuild_preserves_tree() {
    let mut tree = Tree::try_build_sah(alloc::vec![Leaf {
        bounds: Area::new(Vector::ZERO, Vector::X),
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
