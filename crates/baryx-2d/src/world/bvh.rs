//! Flat, allocation-free-in-steady-state incremental 4-wide 2D BVH (`DynamicBvh4_2d`).
//!
//! Built directly on [`Bvh4Node2d`] and [`Bvh4Leaf2d`] with:
//! - 8-bin SAH construction and perimeter-ratio SAH rebalance watchdog (`M3-P1-9`),
//! - O(k log N) incremental leaf refitting on fat-AABB escape,
//! - scale-invariant `f64`-slab raycast traversal for both `f32` and conservative `f64` origins
//!   (`M4-P0-5`, `M4-P1-7`), and
//! - zero-allocation best-first squared-distance `project_point` traversal (`M4-P1-6`).

use alloc::vec::Vec;
use baryx_foundation::bvh::{
    Bvh4Leaf2d, Bvh4Node2d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT, IS_LEAF_BIT,
};
use baryx_foundation::math::{
    Aabb2, DVec2, Vec2, canonicalize_zero_f32, max_f32, max_f64, min_f64,
};
use baryx_foundation::simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4};

const SAH_BINS: usize = 8;
const MAX_SAH_DEPTH: usize = 12;
const TRAVERSAL_STACK_CAP: usize = 128;

/// Reusable scratch buffers for zero-allocation steady-state 2D SAH builds.
#[derive(Clone, Debug, Default)]
pub(super) struct DynamicBvhScratch2d {
    indices: Vec<u32>,
    left_buf: Vec<u32>,
    right_buf: Vec<u32>,
}

/// Incremental 4-wide 2D `Bvh4` tree with O(log N) leaf refits, SAH watchdog, conservative
/// `f64` ray-slab traversal, and best-first point-projection pruning.
#[derive(Clone, Debug, Default)]
pub(super) struct DynamicBvh4_2d {
    nodes: Vec<Bvh4Node2d>,
    leaves: Vec<Bvh4Leaf2d>,
    /// Parent `(node_idx, slot)` for each internal node (`u32::MAX` for root).
    node_parent: Vec<(u32, u8)>,
    /// Parent `(node_idx, slot)` for each stored leaf.
    leaf_parent: Vec<(u32, u8)>,
    /// Direct map from `leaf_id` to index in `self.leaves` (`u32::MAX` if absent).
    id_to_leaf: Vec<u32>,
    root_bounds: Aabb2,
    root_filter: CollisionFilter,
    build_perimeter: f32,
    rebuild_count: u64,
    refit_count: usize,
}

impl DynamicBvh4_2d {
    #[inline(always)]
    pub(super) fn nodes(&self) -> &[Bvh4Node2d] {
        &self.nodes
    }

    #[inline(always)]
    pub(super) fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    #[cfg(test)]
    #[inline(always)]
    pub(super) fn rebuild_count(&self) -> u64 {
        self.rebuild_count
    }

    #[inline(always)]
    pub(super) fn leaf_bounds(&self, leaf_id: u32) -> Option<Aabb2> {
        let idx = *self.id_to_leaf.get(leaf_id as usize)?;
        (idx != u32::MAX).then(|| self.leaves[idx as usize].bounds)
    }

    /// Rebuilds the entire hierarchy in-place using an 8-bin SAH splitter.
    /// Performs zero heap allocations once internal capacities are warmed.
    pub(super) fn rebuild_sah_with_scratch(
        &mut self,
        input_leaves: &[Bvh4Leaf2d],
        scratch: &mut DynamicBvhScratch2d,
    ) {
        self.nodes.clear();
        self.leaves.clear();
        self.node_parent.clear();
        self.leaf_parent.clear();
        self.id_to_leaf.fill(u32::MAX);
        self.refit_count = 0;

        if input_leaves.is_empty() {
            self.root_bounds = Aabb2::EMPTY;
            self.root_filter = CollisionFilter::NONE;
            self.build_perimeter = 0.0;
            return;
        }

        let est_nodes = input_leaves.len().div_ceil(3).max(1);
        if self.nodes.capacity() < est_nodes {
            self.nodes.reserve(est_nodes - self.nodes.len());
        }
        scratch.indices.clear();
        if scratch.indices.capacity() < input_leaves.len() {
            scratch
                .indices
                .reserve(input_leaves.len() - scratch.indices.len());
        }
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

        if self.leaves.capacity() < input_leaves.len() {
            self.leaves.reserve(input_leaves.len() - self.leaves.len());
        }
        let mut max_id = 0usize;
        for &idx in &scratch.indices {
            let leaf = input_leaves[idx as usize];
            max_id = max_id.max(leaf.leaf_id as usize + 1);
            self.leaves.push(leaf);
        }
        if self.id_to_leaf.len() < max_id {
            self.id_to_leaf.resize(max_id, u32::MAX);
        }
        for (pos, leaf) in self.leaves.iter().enumerate() {
            self.id_to_leaf[leaf.leaf_id as usize] = pos as u32;
        }

        self.node_parent.resize(self.nodes.len(), (u32::MAX, 0));
        self.leaf_parent.resize(self.leaves.len(), (u32::MAX, 0));
        let mut perimeter = 0.0f32;
        for (ni, node) in self.nodes.iter().enumerate() {
            for slot in 0..4 {
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
                }
                let w = max_f32(node.max_x[slot] - node.min_x[slot], 0.0);
                let h = max_f32(node.max_y[slot] - node.min_y[slot], 0.0);
                perimeter += w + h;
                let idx = (cid & CHILD_INDEX_MASK) as usize;
                if (cid & IS_LEAF_BIT) != 0 {
                    self.leaf_parent[idx] = (ni as u32, slot as u8);
                } else {
                    self.node_parent[idx] = (ni as u32, slot as u8);
                }
            }
        }
        self.root_bounds = root_bounds;
        self.root_filter = root_filter;
        self.build_perimeter = perimeter;
        self.rebuild_count = self.rebuild_count.wrapping_add(1);
    }

    /// Incrementally updates a single leaf's bounds and refits its ancestor chain in O(log N).
    /// Returns `false` if `leaf_id` is not present in the tree.
    pub(super) fn refit_leaf(&mut self, leaf_id: u32, bounds: Aabb2) -> bool {
        let Some(&leaf_idx) = self.id_to_leaf.get(leaf_id as usize) else {
            return false;
        };
        if leaf_idx == u32::MAX {
            return false;
        }
        let li = leaf_idx as usize;
        self.leaves[li].bounds = bounds;
        let (mut parent, mut slot) = self.leaf_parent[li];
        let mut child_bounds = bounds;

        while parent != u32::MAX {
            let pi = parent as usize;
            let s = slot as usize;
            let node = &mut self.nodes[pi];
            let old_same = node.min_x[s] == child_bounds.min.x
                && node.min_y[s] == child_bounds.min.y
                && node.max_x[s] == child_bounds.max.x
                && node.max_y[s] == child_bounds.max.y;
            if old_same {
                break;
            }
            node.min_x[s] = child_bounds.min.x;
            node.min_y[s] = child_bounds.min.y;
            node.max_x[s] = child_bounds.max.x;
            node.max_y[s] = child_bounds.max.y;

            let mut union = Aabb2::EMPTY;
            for k in 0..4 {
                if node.child_id[k] != EMPTY_SLOT {
                    union = union.union(Aabb2::new(
                        Vec2::new(node.min_x[k], node.min_y[k]),
                        Vec2::new(node.max_x[k], node.max_y[k]),
                    ));
                }
            }
            child_bounds = union;
            let (next_p, next_s) = self.node_parent[pi];
            if next_p == u32::MAX {
                self.root_bounds = child_bounds;
                break;
            }
            parent = next_p;
            slot = next_s;
        }
        self.refit_count += 1;
        true
    }

    /// Returns `true` when incremental refits have bloated SAH perimeter past `1.5x` baseline.
    pub(super) fn needs_rebalance(&self) -> bool {
        if self.leaves.len() < 8 || self.refit_count < (self.leaves.len() / 8).max(4) {
            return false;
        }
        let current = self.current_perimeter();
        current > 1.5 * max_f32(self.build_perimeter, 1.0e-4)
    }

    /// Total half-perimeter of all occupied child slots (SAH cost proxy).
    pub(super) fn current_perimeter(&self) -> f32 {
        let mut total = 0.0f32;
        for node in &self.nodes {
            for slot in 0..4 {
                if node.child_id[slot] != EMPTY_SLOT {
                    let w = max_f32(node.max_x[slot] - node.min_x[slot], 0.0);
                    let h = max_f32(node.max_y[slot] - node.min_y[slot], 0.0);
                    total += w + h;
                }
            }
        }
        total
    }

    /// 4-wide SIMD 2D AABB query invoking `visit` for each matching `leaf_id` with zero alloc.
    pub(super) fn query_aabb_with<F>(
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

    /// Scale-invariant, `f64`-slab ray traversal supporting both exact `f32` rays (`rel_pad == 0.0`)
    /// and conservatively padded `f64`-origin rays (`M4-P0-5`, `M4-P1-7`).
    ///
    /// `leaf_eval(leaf, entry_t, current_limit)` returns `Some(new_limit)` whenever a closer hit
    /// tightens the traversal distance bound.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cast_ray_slab<F>(
        &self,
        origin: DVec2,
        dir: Vec2,
        max_t: f64,
        rel_pad: f64,
        filter: CollisionFilter,
        mut leaf_eval: F,
    ) where
        F: FnMut(&Bvh4Leaf2d, f64, f64) -> Option<f64>,
    {
        if self.nodes.is_empty()
            || !origin.is_finite()
            || !dir.is_finite()
            || (dir.x == 0.0 && dir.y == 0.0)
            || !max_t.is_finite()
            || max_t < 0.0
            || !self.root_filter.matches(filter)
        {
            return;
        }
        let ox = origin.x;
        let oy = origin.y;
        let dx = f64::from(dir.x);
        let dy = f64::from(dir.y);
        let inv_dx = if dx != 0.0 { 1.0 / dx } else { 0.0 };
        let inv_dy = if dy != 0.0 { 1.0 / dy } else { 0.0 };

        let mut limit = max_t;
        let mut stack = [(0usize, 0.0f64); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_t) = stack[sp];
            let limit_pad = padded_limit_f64(limit);
            if node_t > limit_pad {
                continue;
            }
            let node = &self.nodes[node_idx];
            let mut child_hits = [(0usize, 0.0f64); 4];
            let mut child_count = 0usize;

            for slot in 0..4 {
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
                }
                if !CollisionFilter::new(node.memberships[slot], node.filters[slot]).matches(filter)
                {
                    continue;
                }
                let min_x = f64::from(node.min_x[slot]);
                let max_x = f64::from(node.max_x[slot]);
                let min_y = f64::from(node.min_y[slot]);
                let max_y = f64::from(node.max_y[slot]);
                let px = if rel_pad > 0.0 {
                    rel_pad * max_f64(max_f64(min_x.abs(), max_x.abs()), 1.0)
                } else {
                    0.0
                };
                let py = if rel_pad > 0.0 {
                    rel_pad * max_f64(max_f64(min_y.abs(), max_y.abs()), 1.0)
                } else {
                    0.0
                };
                let Some(entry_t) = slab_intersect_2d_f64(
                    ox,
                    oy,
                    dx,
                    dy,
                    inv_dx,
                    inv_dy,
                    min_x - px,
                    max_x + px,
                    min_y - py,
                    max_y + py,
                    padded_limit_f64(limit),
                ) else {
                    continue;
                };
                if (cid & IS_LEAF_BIT) != 0 {
                    let leaf = &self.leaves[(cid & CHILD_INDEX_MASK) as usize];
                    if let Some(new_limit) = leaf_eval(leaf, entry_t, limit)
                        && new_limit >= 0.0
                        && new_limit < limit
                    {
                        limit = new_limit;
                    }
                } else {
                    child_hits[child_count] = ((cid & CHILD_INDEX_MASK) as usize, entry_t);
                    child_count += 1;
                }
            }

            // Sort descending by `entry_t` so the nearest child is popped first from LIFO stack.
            for i in 1..child_count {
                let key = child_hits[i];
                let mut j = i;
                while j > 0 && child_hits[j - 1].1 < key.1 {
                    child_hits[j] = child_hits[j - 1];
                    j -= 1;
                }
                child_hits[j] = key;
            }
            let cur_pad = padded_limit_f64(limit);
            for &(child_idx, entry_t) in child_hits.iter().take(child_count) {
                if entry_t <= cur_pad && sp < stack.len() {
                    stack[sp] = (child_idx, entry_t);
                    sp += 1;
                }
            }
        }
    }

    /// Best-first bounded squared-distance traversal for `project_point` (`M4-P1-6`),
    /// pruning subtrees whose padded AABB lies farther than the current best squared distance.
    ///
    /// `leaf_eval(leaf, current_best_d2)` returns `Some(new_d2)` when the leaf improves the bound.
    pub(super) fn project_point_best_first<F>(
        &self,
        point: DVec2,
        rel_pad: f64,
        initial_max_d2: f64,
        filter: CollisionFilter,
        mut leaf_eval: F,
    ) -> f64
    where
        F: FnMut(&Bvh4Leaf2d, f64) -> Option<f64>,
    {
        if self.nodes.is_empty()
            || !point.is_finite()
            || initial_max_d2 < 0.0
            || !self.root_filter.matches(filter)
        {
            return initial_max_d2;
        }
        let qx = point.x;
        let qy = point.y;

        let mut best_d2 = initial_max_d2;
        let rmin_x = f64::from(self.root_bounds.min.x);
        let rmax_x = f64::from(self.root_bounds.max.x);
        let rmin_y = f64::from(self.root_bounds.min.y);
        let rmax_y = f64::from(self.root_bounds.max.y);
        let rpx = if rel_pad > 0.0 {
            rel_pad * max_f64(max_f64(rmin_x.abs(), rmax_x.abs()), 1.0)
        } else {
            0.0
        };
        let rpy = if rel_pad > 0.0 {
            rel_pad * max_f64(max_f64(rmin_y.abs(), rmax_y.abs()), 1.0)
        } else {
            0.0
        };
        let root_d2 = point_aabb_dist_sq_f64(
            qx,
            qy,
            rmin_x - rpx,
            rmax_x + rpx,
            rmin_y - rpy,
            rmax_y + rpy,
        );
        if root_d2 > padded_d2_f64(best_d2) {
            return best_d2;
        }

        let mut stack = [(0usize, 0.0f64); TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = (0, root_d2);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_d2) = stack[sp];
            if node_d2 > padded_d2_f64(best_d2) {
                continue;
            }
            let node = &self.nodes[node_idx];
            let mut child_hits = [(0usize, 0.0f64); 4];
            let mut child_count = 0usize;

            for slot in 0..4 {
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
                }
                if !CollisionFilter::new(node.memberships[slot], node.filters[slot]).matches(filter)
                {
                    continue;
                }
                let min_x = f64::from(node.min_x[slot]);
                let max_x = f64::from(node.max_x[slot]);
                let min_y = f64::from(node.min_y[slot]);
                let max_y = f64::from(node.max_y[slot]);
                let px = if rel_pad > 0.0 {
                    rel_pad * max_f64(max_f64(min_x.abs(), max_x.abs()), 1.0)
                } else {
                    0.0
                };
                let py = if rel_pad > 0.0 {
                    rel_pad * max_f64(max_f64(min_y.abs(), max_y.abs()), 1.0)
                } else {
                    0.0
                };
                let d2 =
                    point_aabb_dist_sq_f64(qx, qy, min_x - px, max_x + px, min_y - py, max_y + py);
                if d2 > padded_d2_f64(best_d2) {
                    continue;
                }
                if (cid & IS_LEAF_BIT) != 0 {
                    let leaf = &self.leaves[(cid & CHILD_INDEX_MASK) as usize];
                    if let Some(new_d2) = leaf_eval(leaf, best_d2)
                        && new_d2 < best_d2
                    {
                        best_d2 = new_d2;
                    }
                } else {
                    child_hits[child_count] = ((cid & CHILD_INDEX_MASK) as usize, d2);
                    child_count += 1;
                }
            }

            // Sort descending by `d2` so closest child is popped first.
            for i in 1..child_count {
                let key = child_hits[i];
                let mut j = i;
                while j > 0 && child_hits[j - 1].1 < key.1 {
                    child_hits[j] = child_hits[j - 1];
                    j -= 1;
                }
                child_hits[j] = key;
            }
            let limit_d2 = padded_d2_f64(best_d2);
            for &(child_idx, d2) in child_hits.iter().take(child_count) {
                if d2 <= limit_d2 && sp < stack.len() {
                    stack[sp] = (child_idx, d2);
                    sp += 1;
                }
            }
        }
        best_d2
    }

    /// Zero-duplicate self-overlap BVTT across unordered child pairs `(0 <= i < j < 4)`.
    pub(super) fn query_self_pairs(&self, out: &mut Vec<(u32, u32)>) {
        if !self.nodes.is_empty() {
            self.self_pairs_node(0, out);
        }
    }

    /// Zero-duplicate cross-tree BVTT between `self` and `other` with bilateral filter pruning.
    pub(super) fn query_cross_pairs(&self, other: &Self, out: &mut Vec<(u32, u32)>) {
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
                if bi.intersects(bj) {
                    self.collide_pair_slots_cross(ci, bi, fi, other, cj, bj, fj, out);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collide_pair_slots_cross(
        &self,
        ci: u32,
        bi: Aabb2,
        fi: CollisionFilter,
        other: &Self,
        cj: u32,
        bj: Aabb2,
        fj: CollisionFilter,
        out: &mut Vec<(u32, u32)>,
    ) {
        let i_leaf = (ci & IS_LEAF_BIT) != 0;
        let j_leaf = (cj & IS_LEAF_BIT) != 0;
        let idx_i = (ci & CHILD_INDEX_MASK) as usize;
        let idx_j = (cj & CHILD_INDEX_MASK) as usize;
        match (i_leaf, j_leaf) {
            (true, true) => {
                out.push((self.leaves[idx_i].leaf_id, other.leaves[idx_j].leaf_id));
            }
            (true, false) => other.collide_leaf_vs_node_ext(
                self.leaves[idx_i].leaf_id,
                bi,
                fi,
                idx_j,
                false,
                out,
            ),
            (false, true) => {
                self.collide_leaf_vs_node_ext(other.leaves[idx_j].leaf_id, bj, fj, idx_i, true, out)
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
                            self.collide_pair_slots_cross(c, b, f, other, cj, bj, fj, out);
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
                            self.collide_pair_slots_cross(ci, bi, fi, other, c, b, f, out);
                        }
                    }
                }
            }
        }
    }

    fn collide_leaf_vs_node_ext(
        &self,
        ext_leaf_id: u32,
        leaf_aabb: Aabb2,
        leaf_filter: CollisionFilter,
        node_idx: usize,
        swapped: bool,
        out: &mut Vec<(u32, u32)>,
    ) {
        let mut stack = [0usize; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = node_idx;
        while sp > 0 {
            sp -= 1;
            let cur = stack[sp];
            let node = &self.nodes[cur];
            for (slot, &cid) in node.child_id.iter().enumerate() {
                if cid == EMPTY_SLOT {
                    continue;
                }
                if !leaf_filter.matches(self.slot_filter(cur, slot)) {
                    continue;
                }
                if !leaf_aabb.intersects(self.slot_aabb(cur, slot)) {
                    continue;
                }
                if (cid & IS_LEAF_BIT) != 0 {
                    let other_id = self.leaves[(cid & CHILD_INDEX_MASK) as usize].leaf_id;
                    out.push(if swapped {
                        (other_id, ext_leaf_id)
                    } else {
                        (ext_leaf_id, other_id)
                    });
                } else if sp < stack.len() {
                    stack[sp] = (cid & CHILD_INDEX_MASK) as usize;
                    sp += 1;
                }
            }
        }
    }

    fn self_pairs_node(&self, node_idx: usize, out: &mut Vec<(u32, u32)>) {
        let node = &self.nodes[node_idx];
        for &cid in &node.child_id {
            if cid != EMPTY_SLOT && (cid & IS_LEAF_BIT) == 0 {
                self.self_pairs_node((cid & CHILD_INDEX_MASK) as usize, out);
            }
        }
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
                if bi.intersects(bj) {
                    self.collide_pair_slots(ci, bi, fi, cj, bj, fj, out);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collide_pair_slots(
        &self,
        ci: u32,
        bi: Aabb2,
        fi: CollisionFilter,
        cj: u32,
        bj: Aabb2,
        fj: CollisionFilter,
        out: &mut Vec<(u32, u32)>,
    ) {
        let i_leaf = (ci & IS_LEAF_BIT) != 0;
        let j_leaf = (cj & IS_LEAF_BIT) != 0;
        let idx_i = (ci & CHILD_INDEX_MASK) as usize;
        let idx_j = (cj & CHILD_INDEX_MASK) as usize;
        match (i_leaf, j_leaf) {
            (true, true) => {
                let a = self.leaves[idx_i].leaf_id;
                let b = self.leaves[idx_j].leaf_id;
                out.push(if a <= b { (a, b) } else { (b, a) });
            }
            (true, false) => self.collide_leaf_vs_node(idx_i, bi, fi, idx_j, out),
            (false, true) => self.collide_leaf_vs_node(idx_j, bj, fj, idx_i, out),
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
                            self.collide_pair_slots(c, b, f, cj, bj, fj, out);
                        }
                    }
                } else {
                    let nb = &self.nodes[idx_j];
                    for (slot, &c) in nb.child_id.iter().enumerate() {
                        if c == EMPTY_SLOT {
                            continue;
                        }
                        let f = self.slot_filter(idx_j, slot);
                        if !fi.matches(f) {
                            continue;
                        }
                        let b = self.slot_aabb(idx_j, slot);
                        if bi.intersects(b) {
                            self.collide_pair_slots(ci, bi, fi, c, b, f, out);
                        }
                    }
                }
            }
        }
    }

    fn collide_leaf_vs_node(
        &self,
        leaf_slot: usize,
        leaf_aabb: Aabb2,
        leaf_filter: CollisionFilter,
        node_idx: usize,
        out: &mut Vec<(u32, u32)>,
    ) {
        let mut stack = [0usize; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = node_idx;
        let leaf_id = self.leaves[leaf_slot].leaf_id;
        while sp > 0 {
            sp -= 1;
            let cur = stack[sp];
            let node = &self.nodes[cur];
            for (slot, &cid) in node.child_id.iter().enumerate() {
                if cid == EMPTY_SLOT {
                    continue;
                }
                if !leaf_filter.matches(self.slot_filter(cur, slot)) {
                    continue;
                }
                if !leaf_aabb.intersects(self.slot_aabb(cur, slot)) {
                    continue;
                }
                if (cid & IS_LEAF_BIT) != 0 {
                    let other_id = self.leaves[(cid & CHILD_INDEX_MASK) as usize].leaf_id;
                    out.push(if leaf_id <= other_id {
                        (leaf_id, other_id)
                    } else {
                        (other_id, leaf_id)
                    });
                } else if sp < stack.len() {
                    stack[sp] = (cid & CHILD_INDEX_MASK) as usize;
                    sp += 1;
                }
            }
        }
    }
}

#[inline(always)]
fn padded_limit_f64(limit: f64) -> f64 {
    if limit == f64::INFINITY {
        f64::INFINITY
    } else {
        limit * (1.0 + 64.0 * f64::EPSILON) + 1.0e-12
    }
}

#[inline(always)]
fn padded_d2_f64(d2: f64) -> f64 {
    if d2 == f64::INFINITY {
        f64::INFINITY
    } else {
        d2 * (1.0 + 64.0 * f64::EPSILON) + 1.0e-12
    }
}

#[inline(always)]
fn point_aabb_dist_sq_f64(qx: f64, qy: f64, min_x: f64, max_x: f64, min_y: f64, max_y: f64) -> f64 {
    let dx = if qx < min_x {
        min_x - qx
    } else if qx > max_x {
        qx - max_x
    } else {
        0.0
    };
    let dy = if qy < min_y {
        min_y - qy
    } else if qy > max_y {
        qy - max_y
    } else {
        0.0
    };
    dx * dx + dy * dy
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn slab_intersect_2d_f64(
    ox: f64,
    oy: f64,
    dx: f64,
    dy: f64,
    inv_dx: f64,
    inv_dy: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    limit: f64,
) -> Option<f64> {
    let (tx_lo, tx_hi) = if dx == 0.0 {
        if ox < min_x || ox > max_x {
            return None;
        }
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        let t0 = (min_x - ox) * inv_dx;
        let t1 = (max_x - ox) * inv_dx;
        if t0 <= t1 { (t0, t1) } else { (t1, t0) }
    };
    let (ty_lo, ty_hi) = if dy == 0.0 {
        if oy < min_y || oy > max_y {
            return None;
        }
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        let t0 = (min_y - oy) * inv_dy;
        let t1 = (max_y - oy) * inv_dy;
        if t0 <= t1 { (t0, t1) } else { (t1, t0) }
    };
    let t_enter = max_f64(max_f64(tx_lo, ty_lo), 0.0);
    let t_exit = min_f64(min_f64(tx_hi, ty_hi), limit);
    if t_enter <= t_exit {
        Some(t_enter)
    } else {
        None
    }
}

struct AabbQuery2d<'a, F> {
    tree: &'a DynamicBvh4_2d,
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

        let mut stack = [0usize; TRAVERSAL_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.tree.nodes[stack[sp]];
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
                } else if sp < stack.len() {
                    stack[sp] = (cid & CHILD_INDEX_MASK) as usize;
                    sp += 1;
                }
            }
        }
    }
}

fn build_node_2d(
    leaves: &[Bvh4Leaf2d],
    indices: &mut [u32],
    leaf_offset: usize,
    depth: usize,
    nodes: &mut Vec<Bvh4Node2d>,
    left_buf: &mut Vec<u32>,
    right_buf: &mut Vec<u32>,
) -> ((Aabb2, CollisionFilter), u32) {
    let node_idx = nodes.len() as u32;
    nodes.push(Bvh4Node2d::EMPTY);

    let mut groups: [(usize, usize); 4] = [(0, indices.len()), (0, 0), (0, 0), (0, 0)];
    let mut group_count = 1usize;

    if indices.len() <= 4 {
        group_count = indices.len();
        for (k, g) in groups.iter_mut().enumerate().take(group_count) {
            *g = (k, k + 1);
        }
    } else {
        while group_count < 4 {
            let mut best_g = None;
            let mut best_len = 1usize;
            for (g, &(start, end)) in groups.iter().enumerate().take(group_count) {
                let len = end - start;
                if len > best_len {
                    best_len = len;
                    best_g = Some(g);
                }
            }
            let Some(g) = best_g else { break };
            let (start, end) = groups[g];
            let mid =
                partition_sah_2d(leaves, &mut indices[start..end], depth, left_buf, right_buf);
            groups[g] = (start, start + mid);
            groups[group_count] = (start + mid, end);
            group_count += 1;
        }
        groups[..group_count].sort_unstable_by_key(|&(s, _)| s);
    }

    let mut node = Bvh4Node2d::EMPTY;
    let mut union_bounds = Aabb2::EMPTY;
    let mut union_memberships = 0u32;
    let mut union_filters = 0u32;

    for (slot, &(start, end)) in groups.iter().enumerate().take(group_count) {
        let len = end - start;
        if len == 0 {
            continue;
        }
        let (child_bounds, child_filter, child_id) = if len == 1 {
            let leaf_pos = leaf_offset + start;
            let leaf = leaves[indices[start] as usize];
            (leaf.bounds, leaf.filter, IS_LEAF_BIT | (leaf_pos as u32))
        } else {
            let ((b, f), cid) = build_node_2d(
                leaves,
                &mut indices[start..end],
                leaf_offset + start,
                depth + 1,
                nodes,
                left_buf,
                right_buf,
            );
            (b, f, cid)
        };
        node.min_x[slot] = canonicalize_zero_f32(child_bounds.min.x);
        node.min_y[slot] = canonicalize_zero_f32(child_bounds.min.y);
        node.max_x[slot] = canonicalize_zero_f32(child_bounds.max.x);
        node.max_y[slot] = canonicalize_zero_f32(child_bounds.max.y);
        node.child_id[slot] = child_id;
        node.memberships[slot] = child_filter.memberships;
        node.filters[slot] = child_filter.filters;

        union_bounds = union_bounds.union(child_bounds);
        union_memberships |= child_filter.memberships;
        union_filters |= child_filter.filters;
    }

    nodes[node_idx as usize] = node;
    (
        (
            union_bounds,
            CollisionFilter::new(union_memberships, union_filters),
        ),
        node_idx,
    )
}

fn partition_sah_2d(
    leaves: &[Bvh4Leaf2d],
    indices: &mut [u32],
    depth: usize,
    left_buf: &mut Vec<u32>,
    right_buf: &mut Vec<u32>,
) -> usize {
    let n = indices.len();
    if n <= 2 || depth >= MAX_SAH_DEPTH {
        return n / 2;
    }
    let mut c_min = Vec2::splat(f32::INFINITY);
    let mut c_max = Vec2::splat(f32::NEG_INFINITY);
    for &idx in indices.iter() {
        let b = leaves[idx as usize].bounds;
        let c = (b.min + b.max) * 0.5;
        c_min = c_min.min(c);
        c_max = c_max.max(c);
    }
    let extent = c_max - c_min;
    if extent.x <= 1.0e-7 && extent.y <= 1.0e-7 {
        return n / 2;
    }

    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_bin = 1usize;

    for axis in 0..2 {
        let ext = if axis == 0 { extent.x } else { extent.y };
        if ext <= 1.0e-7 {
            continue;
        }
        let base = if axis == 0 { c_min.x } else { c_min.y };
        let scale = (SAH_BINS as f32) / ext;
        let mut bin_bounds = [Aabb2::EMPTY; SAH_BINS];
        let mut bin_counts = [0u32; SAH_BINS];

        for &idx in indices.iter() {
            let b = leaves[idx as usize].bounds;
            let c = (b.min + b.max) * 0.5;
            let cv = if axis == 0 { c.x } else { c.y };
            let bin = (((cv - base) * scale) as usize).min(SAH_BINS - 1);
            bin_bounds[bin] = bin_bounds[bin].union(b);
            bin_counts[bin] += 1;
        }

        let mut left_area = [0.0f32; SAH_BINS - 1];
        let mut left_cnt = [0u32; SAH_BINS - 1];
        let mut cur_b = Aabb2::EMPTY;
        let mut cur_c = 0u32;
        for i in 0..(SAH_BINS - 1) {
            cur_b = cur_b.union(bin_bounds[i]);
            cur_c += bin_counts[i];
            left_area[i] = cur_b.half_perimeter();
            left_cnt[i] = cur_c;
        }

        let mut cur_rb = Aabb2::EMPTY;
        let mut cur_rc = 0u32;
        for i in (1..SAH_BINS).rev() {
            cur_rb = cur_rb.union(bin_bounds[i]);
            cur_rc += bin_counts[i];
            let lc = left_cnt[i - 1];
            if lc == 0 || cur_rc == 0 {
                continue;
            }
            let cost = (lc as f32) * left_area[i - 1] + (cur_rc as f32) * cur_rb.half_perimeter();
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_bin = i;
            }
        }
    }

    if !best_cost.is_finite() {
        return n / 2;
    }

    let base = if best_axis == 0 { c_min.x } else { c_min.y };
    let ext = if best_axis == 0 { extent.x } else { extent.y };
    let scale = (SAH_BINS as f32) / ext;

    left_buf.clear();
    right_buf.clear();
    for &idx in indices.iter() {
        let b = leaves[idx as usize].bounds;
        let c = (b.min + b.max) * 0.5;
        let cv = if best_axis == 0 { c.x } else { c.y };
        let bin = (((cv - base) * scale) as usize).min(SAH_BINS - 1);
        if bin < best_bin {
            left_buf.push(idx);
        } else {
            right_buf.push(idx);
        }
    }
    if left_buf.is_empty() || right_buf.is_empty() {
        return n / 2;
    }
    let mid = left_buf.len();
    indices[..mid].copy_from_slice(left_buf);
    indices[mid..].copy_from_slice(right_buf);
    mid
}
