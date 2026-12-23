//! 2D 4-wide `Bvh4` tree: binned-SAH builder, chunk-local `f64` BLAS, 4-wide SIMD ray/AABB queries,
//! inline bilateral 32-bit filter pruning, and zero-duplicate dual-tree BVTT (ADR-0005).

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node2d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT, IS_LEAF_BIT,
};
use crate::math::{Aabb2, DVec2, Vec2, abs_f32};
use crate::simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4};

const SAH_BINS: usize = 8;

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
pub struct Ray2d {
    /// Ray origin.
    pub origin: Vec2,
    /// Ray direction.
    pub dir: Vec2,
    /// Maximum ray parameter `t` (`>= 0.0`).
    pub max_t: f32,
}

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

/// Compact DFS-ordered 2D 4-wide `Bvh4` tree with inline bilateral 32-bit filters.
#[derive(Clone, Debug, Default)]
pub struct Bvh4Tree2d {
    nodes: Vec<Bvh4Node2d>,
    leaves: Vec<Bvh4Leaf2d>,
    root_bounds: Aabb2,
    root_filter: CollisionFilter,
}

impl Bvh4Tree2d {
    /// Builds a DFS-ordered 2D `Bvh4` tree using an 8-bin SAH splitter.
    pub fn build_sah(mut leaves: Vec<Bvh4Leaf2d>) -> Self {
        if leaves.is_empty() {
            return Self::default();
        }
        let mut nodes = Vec::with_capacity(leaves.len().div_ceil(3).max(1));
        let mut indices: Vec<u32> = (0..leaves.len() as u32).collect();
        let ((root_bounds, root_filter), _) = build_node_2d(&leaves, &mut indices, 0, &mut nodes);
        let mut ordered = Vec::with_capacity(leaves.len());
        for &idx in &indices {
            ordered.push(leaves[idx as usize]);
        }
        leaves = ordered;
        Self {
            nodes,
            leaves,
            root_bounds,
            root_filter,
        }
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

    /// 4-wide SIMD 2D AABB query with inline bilateral 32-bit filter pruning.
    pub fn query_aabb(
        &self,
        aabb: Aabb2,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<u32>,
    ) {
        if self.nodes.is_empty()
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
                out,
            },
        );
    }

    /// 4-wide SIMD 2D raycast with inline bilateral pruning and single-pass tie-breaking.
    pub fn cast_ray<F>(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: F,
    ) -> Option<RayHit2d>
    where
        F: FnMut(&Bvh4Leaf2d, f32, f32) -> Option<f32>,
    {
        if self.nodes.is_empty() || ray.max_t < 0.0 || !self.root_filter.matches(filter) {
            return None;
        }
        dispatch_simd4(
            mode,
            RayQuery2d {
                tree: self,
                ray,
                filter,
                leaf_eval: &mut leaf_eval,
            },
        )
    }

    /// Zero-duplicate self-overlap BVTT across unordered child pairs `(0 <= i < j < 4)`.
    pub fn query_self_pairs(&self, out: &mut Vec<(u32, u32)>) {
        if !self.nodes.is_empty() {
            self.self_pairs_node(0, out);
        }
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
        let mut stack = [0usize; 64];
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
                let f = self.slot_filter(cur, slot);
                if !leaf_filter.matches(f) {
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
                } else {
                    stack[sp] = (cid & CHILD_INDEX_MASK) as usize;
                    sp += 1;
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

impl StaticChunkBvh4_2d {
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

struct AabbQuery2d<'a> {
    tree: &'a Bvh4Tree2d,
    aabb: Aabb2,
    filter: CollisionFilter,
    out: &'a mut Vec<u32>,
}

impl Simd4Dispatch for AabbQuery2d<'_> {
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

        let mut stack = [0usize; 128];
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
                    self.out
                        .push(self.tree.leaves[(cid & CHILD_INDEX_MASK) as usize].leaf_id);
                } else {
                    stack[sp] = (cid & CHILD_INDEX_MASK) as usize;
                    sp += 1;
                }
            }
        }
    }
}

struct RayQuery2d<'a, F> {
    tree: &'a Bvh4Tree2d,
    ray: Ray2d,
    filter: CollisionFilter,
    leaf_eval: &'a mut F,
}

#[inline(always)]
fn ray_axis_slab_2d<S: Simd4>(
    s: S,
    orig: f32,
    dir: f32,
    bmin: S::F32s,
    bmax: S::F32s,
) -> (S::F32s, S::F32s, S::Mask) {
    let vo = s.splat_f32(orig);
    if abs_f32(dir) > 1.0e-20 {
        let inv = s.splat_f32(1.0 / dir);
        let t0 = s.mul(s.sub(bmin, vo), inv);
        let t1 = s.mul(s.sub(bmax, vo), inv);
        (s.min(t0, t1), s.max(t0, t1), s.cmp_le(bmin, bmax))
    } else {
        let inside = s.mask_and(s.cmp_le(bmin, vo), s.cmp_le(vo, bmax));
        (
            s.splat_f32(f32::NEG_INFINITY),
            s.splat_f32(f32::INFINITY),
            inside,
        )
    }
}

impl<F> Simd4Dispatch for RayQuery2d<'_, F>
where
    F: FnMut(&Bvh4Leaf2d, f32, f32) -> Option<f32>,
{
    type Output = Option<RayHit2d>;

    #[inline(always)]
    fn call<S: Simd4>(self, s: S) -> Self::Output {
        let q_filters = s.splat_u32(self.filter.filters);
        let q_memberships = s.splat_u32(self.filter.memberships);
        let zero_u = s.splat_u32(0);
        let zero_f = s.splat_f32(0.0);

        let mut best: Option<RayHit2d> = None;
        let mut best_t = self.ray.max_t;
        let mut stack = [(0usize, 0.0f32); 128];
        let mut sp = 1usize;
        stack[0] = (0, 0.0);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_t) = stack[sp];
            if node_t > best_t {
                continue;
            }
            let node = &self.tree.nodes[node_idx];
            let (tx_min, tx_max, vx) = ray_axis_slab_2d(
                s,
                self.ray.origin.x,
                self.ray.dir.x,
                s.load_f32s(&node.min_x),
                s.load_f32s(&node.max_x),
            );
            let (ty_min, ty_max, vy) = ray_axis_slab_2d(
                s,
                self.ray.origin.y,
                self.ray.dir.y,
                s.load_f32s(&node.min_y),
                s.load_f32s(&node.max_y),
            );
            let t_enter = s.max(s.max(tx_min, ty_min), zero_f);
            let t_exit = s.min(s.min(tx_max, ty_max), s.splat_f32(best_t));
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
            if mask == 0 {
                continue;
            }
            let mut t_arr = [0.0f32; 4];
            s.store_f32s(t_enter, &mut t_arr);

            let mut child_hits = [(0usize, 0.0f32); 4];
            let mut child_count = 0usize;
            let mut m = mask;
            while m != 0 {
                let slot = m.trailing_zeros() as usize;
                m &= m - 1;
                let cid = node.child_id[slot];
                if cid == EMPTY_SLOT {
                    continue;
                }
                let entry_t = t_arr[slot];
                if entry_t > best_t {
                    continue;
                }
                if (cid & IS_LEAF_BIT) != 0 {
                    let leaf = &self.tree.leaves[(cid & CHILD_INDEX_MASK) as usize];
                    if let Some(hit_t) = (self.leaf_eval)(leaf, entry_t, best_t)
                        && hit_t >= 0.0
                        && hit_t <= best_t
                    {
                        let better = match best {
                            None => true,
                            Some(prev) => {
                                hit_t < prev.t
                                    || (hit_t == prev.t
                                        && (leaf.tie_key, leaf.leaf_id)
                                            < (prev.tie_key, prev.leaf_id))
                            }
                        };
                        if better {
                            best_t = hit_t;
                            best = Some(RayHit2d {
                                t: hit_t,
                                leaf_id: leaf.leaf_id,
                                tie_key: leaf.tie_key,
                            });
                        }
                    }
                } else {
                    child_hits[child_count] = ((cid & CHILD_INDEX_MASK) as usize, entry_t);
                    child_count += 1;
                }
            }
            for i in 1..child_count {
                let key = child_hits[i];
                let mut j = i;
                while j > 0 && child_hits[j - 1].1 < key.1 {
                    child_hits[j] = child_hits[j - 1];
                    j -= 1;
                }
                child_hits[j] = key;
            }
            for item in child_hits.iter().take(child_count) {
                if item.1 <= best_t {
                    stack[sp] = *item;
                    sp += 1;
                }
            }
        }
        best
    }
}

fn build_node_2d(
    leaves: &[Bvh4Leaf2d],
    indices: &mut [u32],
    base_offset: usize,
    nodes: &mut Vec<Bvh4Node2d>,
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
    } else {
        let mid = sah_partition_2d(leaves, indices);
        let (left, right) = indices.split_at_mut(mid);
        if left.len() <= 1 {
            ranges[range_count] = (0, mid);
            range_count += 1;
        } else {
            let lmid = sah_partition_2d(leaves, left);
            ranges[range_count] = (0, lmid);
            ranges[range_count + 1] = (lmid, mid);
            range_count += 2;
        }
        if right.len() <= 1 {
            ranges[range_count] = (mid, indices.len());
            range_count += 1;
        } else {
            let rmid = sah_partition_2d(leaves, right);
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
            let ((b, f), child_node) =
                build_node_2d(leaves, &mut indices[start..end], base_offset + start, nodes);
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

fn sah_partition_2d(leaves: &[Bvh4Leaf2d], indices: &mut [u32]) -> usize {
    let mut centroid_bounds = Aabb2::EMPTY;
    for &idx in indices.iter() {
        let b = leaves[idx as usize].bounds;
        let c = (b.min + b.max) * 0.5;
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
        let c = (b.min + b.max) * 0.5;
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

    let mut left_buf = Vec::with_capacity(indices.len());
    let mut right_buf = Vec::with_capacity(indices.len());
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
    indices[..split].copy_from_slice(&left_buf);
    indices[split..].copy_from_slice(&right_buf);
    split
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeSet;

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
}
