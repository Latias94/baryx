//! 3D 4-wide `Bvh4` tree: binned-SAH builder, chunk-local `f64` BLAS, 4-wide SIMD ray/AABB queries,
//! single-pass deterministic tie-breaking, and zero-duplicate dual-tree BVTT (ADR-0005).

use crate::error::PhysicsError;
use alloc::sync::Arc;
use alloc::vec::Vec;

use super::node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node3d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT, IS_LEAF_BIT,
};
use super::reserve;
use super::slab::PreparedSweep3d;
#[cfg(test)]
use crate::math::narrow_up_f32;
use crate::math::{Aabb3, DVec3, Vec3};
use Aabb3 as Area;
use Bvh4BuildScratch3d as Scratch;
use Bvh4Leaf3d as Leaf;
use Bvh4Node3d as Node;
use Bvh4Tree3d as Tree;
use DVec3 as DVector;
use Ray3d as Ray;
use RayHit3d as Hit;
use RayHit3dF64 as Hit64;
use StaticChunkBvh4_3d as Chunk;
use Vec3 as Vector;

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
    bfs_nodes: Vec<Bvh4Node3d>,
    bfs_filters: Vec<[u32; 4]>,
}

/// Shared static and dynamic 3D 4-wide `Bvh4` tree.
#[derive(Clone, Debug)]
pub struct Bvh4Tree3d {
    pub(super) dynamic: bool,
    pub(super) nodes: NodeStorage,
    /// Cold per-node `filters` touched only when `!ALL_FILTERS_OPEN_BIT`.
    pub(super) node_filters: Vec<[u32; 4]>,
    pub(super) leaves: Vec<Bvh4Leaf3d>,
    pub(super) root_bounds: Aabb3,
    pub(super) root_filter: CollisionFilter,
}

impl Default for Bvh4Tree3d {
    fn default() -> Self {
        Self {
            dynamic: false,
            nodes: NodeStorage::default(),
            node_filters: Vec::new(),
            leaves: Vec::new(),
            root_bounds: Aabb3::EMPTY,
            root_filter: CollisionFilter::NONE,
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

include!("tree.rs");

const DIM: usize = 3;
#[inline(always)]
fn node_axis(node: &Node, axis: usize) -> (&[f32; 4], &[f32; 4]) {
    match axis {
        0 => (&node.min_x, &node.max_x),
        1 => (&node.min_y, &node.max_y),
        _ => (&node.min_z, &node.max_z),
    }
}
#[inline(always)]
fn components(v: Vec3) -> [f32; DIM] {
    [v.x, v.y, v.z]
}
#[inline(always)]
fn vector([x, y, z]: [f32; DIM]) -> Vec3 {
    Vec3::new(x, y, z)
}
#[inline(always)]
fn longest_axis(ext: Vec3) -> usize {
    if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    }
}
#[inline(always)]
fn metric(area: Aabb3) -> f32 {
    area.half_area()
}
#[inline(always)]
fn area_contains(outer: Aabb3, inner: Aabb3) -> bool {
    inner.min.x >= outer.min.x
        && inner.min.y >= outer.min.y
        && inner.min.z >= outer.min.z
        && inner.max.x <= outer.max.x
        && inner.max.y <= outer.max.y
        && inner.max.z <= outer.max.z
}

impl Tree {
    pub(super) fn reserve_nodes(&mut self, n: usize) -> Result<(), PhysicsError> {
        reserve(&mut self.nodes, n)?;
        reserve(&mut self.node_filters, n)
    }
    fn reserve_scratch_extra(scratch: &mut Scratch) -> Result<(), PhysicsError> {
        const MAX_TOP_NODES: usize = 85;
        reserve(&mut scratch.bfs_nodes, MAX_TOP_NODES)?;
        reserve(&mut scratch.bfs_filters, MAX_TOP_NODES)
    }
    /// Packs the top 4 levels (`0..=3`, up to 85 nodes = 10.9 KB) in BFS order at `nodes[0..85]`
    /// while preserving `parent_idx < child_idx` for every internal edge (required by `dynamic.rs`).
    fn pack_top_levels(&mut self, scratch: &mut Scratch) {
        const TOP_MAX_DEPTH: usize = 3;
        const MAX_TOP_NODES: usize = 85;
        let n = self.nodes.len();
        if n <= 2 {
            return;
        }
        let mut top_bfs = [0u32; MAX_TOP_NODES];
        top_bfs[0] = 0;
        let mut top_len = 1usize;
        let mut level_start = 0usize;
        for _ in 0..TOP_MAX_DEPTH {
            let level_end = top_len;
            if level_start == level_end {
                break;
            }
            for cursor in level_start..level_end {
                let node = &self.nodes[top_bfs[cursor] as usize];
                for cid in node.child_id {
                    if cid != EMPTY_SLOT && (cid & IS_LEAF_BIT) == 0 {
                        debug_assert!(top_len < MAX_TOP_NODES);
                        top_bfs[top_len] = cid & CHILD_INDEX_MASK;
                        top_len += 1;
                    }
                }
            }
            level_start = level_end;
        }
        let remap = &mut scratch.left_buf;
        remap.clear();
        remap.resize(n, u32::MAX);
        for (new_i, &old_id) in top_bfs[..top_len].iter().enumerate() {
            remap[old_id as usize] = new_i as u32;
        }
        let mut dst = top_len;
        for entry in remap.iter_mut() {
            if *entry == u32::MAX {
                *entry = dst as u32;
                dst += 1;
            }
        }
        debug_assert_eq!(dst, n);

        scratch.bfs_nodes.clear();
        scratch.bfs_filters.clear();
        for &old_id in &top_bfs[..top_len] {
            let idx = old_id as usize;
            scratch.bfs_nodes.push(self.nodes[idx]);
            scratch.bfs_filters.push(self.node_filters[idx]);
        }
        for old_idx in (0..n).rev() {
            let new_idx = remap[old_idx] as usize;
            if new_idx >= top_len {
                debug_assert!(new_idx >= old_idx);
                if new_idx != old_idx {
                    self.nodes[new_idx] = self.nodes[old_idx];
                    self.node_filters[new_idx] = self.node_filters[old_idx];
                }
            }
        }
        self.nodes[..top_len].copy_from_slice(&scratch.bfs_nodes);
        self.node_filters[..top_len].copy_from_slice(&scratch.bfs_filters);
        for (parent_idx, node) in self.nodes.iter_mut().enumerate() {
            for cid in &mut node.child_id {
                if *cid != EMPTY_SLOT && (*cid & IS_LEAF_BIT) == 0 {
                    let flags = *cid & !CHILD_INDEX_MASK;
                    let mapped = remap[(*cid & CHILD_INDEX_MASK) as usize];
                    debug_assert!((mapped as usize) > parent_idx);
                    *cid = mapped | flags;
                }
            }
        }
    }
    fn clear_nodes(&mut self) {
        self.dynamic = false;
        self.nodes.clear();
        self.node_filters.clear();
    }
    fn reserve_static_nodes(&mut self, count: usize) {
        self.nodes.reserve(count);
        self.node_filters.reserve(count);
    }
    fn append_node(&mut self) -> usize {
        let i = self.nodes.len();
        self.nodes.push(Node::EMPTY);
        self.node_filters.push([0; 4]);
        i
    }
    #[inline(always)]
    fn write_layout_fields(&mut self, i: usize, k: usize, area: Area, filters: u32) {
        self.nodes[i].min_z[k] = area.min.z;
        self.nodes[i].max_z[k] = area.max.z;
        self.node_filters[i][k] = filters;
    }
    #[inline(always)]
    fn accepts_lane(&self, i: usize, k: usize, filter: CollisionFilter) -> bool {
        self.nodes[i].child_id[k] & ALL_FILTERS_OPEN_BIT != 0
            || self.node_filters[i][k] & filter.memberships != 0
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
            ClosestAabbSweep3d::<false, _> {
                tree: self,
                bounds,
                dir,
                max_t,
                filter,
                refine,
            },
        );
    }

    /// 4-wide SIMD Minkowski-inflated AABB sweep traversal visiting candidate BVH leaf slots
    /// (`0..self.leaf_count()`) nearest-first within each node, skipping leaf-array reads
    /// when filters are open.
    pub fn visit_aabb_sweep_closest_slots<F>(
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
            ClosestAabbSweep3d::<true, _> {
                tree: self,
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
    #[inline(always)]
    fn slot_filter(&self, node_idx: usize, slot: usize) -> CollisionFilter {
        let cid = self.nodes[node_idx].child_id[slot];
        let filters = if (cid & ALL_FILTERS_OPEN_BIT) != 0 {
            u32::MAX
        } else {
            self.node_filters[node_idx][slot]
        };
        CollisionFilter::new(self.nodes[node_idx].memberships[slot], filters)
    }

    #[inline(always)]
    fn raw_slot_filter(&self, node_idx: usize, slot: usize) -> CollisionFilter {
        CollisionFilter::new(
            self.nodes[node_idx].memberships[slot],
            self.node_filters[node_idx][slot],
        )
    }

    #[inline(always)]
    fn slot_aabb(&self, node_idx: usize, slot: usize) -> Aabb3 {
        let n = &self.nodes[node_idx];
        Aabb3::new(
            Vec3::new(n.min_x[slot], n.min_y[slot], n.min_z[slot]),
            Vec3::new(n.max_x[slot], n.max_y[slot], n.max_z[slot]),
        )
    }

    #[inline(always)]
    fn node_filters_len_ok(&self) -> bool {
        self.node_filters.len() == self.nodes.len()
    }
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
}

impl<const PASS_SLOT: bool, F: FnMut(u32)> Simd4Dispatch for AabbQuery<'_, PASS_SLOT, F> {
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

        self.tree.visit_aabb::<PASS_SLOT>(
            self.filter,
            |node| {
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

                if self.filter == CollisionFilter::ALL {
                    return s.bitmask(hit);
                }
                // Internal-node 32-bit membership filter.
                let mem = s.load_u32s(&node.memberships);
                let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, q_filters), zero_u));
                hit = s.mask_and(hit, mem_ok);

                s.bitmask(hit)
            },
            self.visit,
        );
    }
}
#[inline(always)]
fn sweep_node_prepared<S: Simd4, const SKIP_MEMBERSHIPS: bool>(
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

    let geom = s.mask_and(
        s.mask_and(s.mask_and(vx, vy), vz),
        s.cmp_le(t_enter, t_exit),
    );
    let hit = if SKIP_MEMBERSHIPS {
        geom
    } else {
        let mem = s.load_u32s(&node.memberships);
        let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, q_filters), ray.zero_u));
        s.mask_and(geom, mem_ok)
    };

    (s.bitmask(hit), t_enter)
}

struct ClosestAabbSweep3d<'a, const PASS_SLOT: bool, F> {
    tree: &'a Tree,
    bounds: Aabb3,
    dir: Vec3,
    max_t: f32,
    filter: CollisionFilter,
    refine: F,
}

impl<const PASS_SLOT: bool, F: FnMut(u32) -> Option<f32>> Simd4Dispatch
    for ClosestAabbSweep3d<'_, PASS_SLOT, F>
{
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(mut self, s: S) {
        let all = self.filter == CollisionFilter::ALL;
        let proven = all && self.tree.nodes.all_leaves_accept_all_filters;
        let filters = s.splat_u32(self.filter.filters);
        let zero_u = s.splat_u32(0);
        let check_node_filters = !all;
        let dir = self.dir;
        let px = dir.x == 0.0;
        let py = dir.y == 0.0;
        let pz = dir.z == 0.0;
        let parallel_axes = px as u8 + py as u8 + pz as u8;

        // Stationary or zero-length sweep: pure 6-compare overlap traversal.
        if parallel_axes == 3 || self.max_t == 0.0 {
            if !self.tree.root_bounds.intersects(self.bounds) {
                return;
            }
            let root = &self.tree.nodes[0];
            if root.child_id[0] != EMPTY_SLOT
                && root.child_id[0] & IS_LEAF_BIT != 0
                && root.child_id[1] == EMPTY_SLOT
                && root.child_id[2] == EMPTY_SLOT
                && root.child_id[3] == EMPTY_SLOT
            {
                let slot = (root.child_id[0] & CHILD_INDEX_MASK) as usize;
                if self.tree.slot_aabb(0, 0).intersects(self.bounds)
                    && (proven
                        || if all {
                            self.tree.leaves[slot].filter.matches(self.filter)
                        } else {
                            self.tree.slot_filter(0, 0).matches(self.filter)
                        })
                {
                    let arg = if PASS_SLOT {
                        slot as u32
                    } else {
                        self.tree.leaves[slot].leaf_id
                    };
                    let _ = (self.refine)(arg);
                }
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
                    if proven || !all || self.tree.leaves[i].filter.matches(self.filter) {
                        let arg = if PASS_SLOT {
                            i as u32
                        } else {
                            self.tree.leaves[i].leaf_id
                        };
                        let _ = (self.refine)(arg);
                    }
                } else {
                    let node = &self.tree.nodes[i];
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
                    let mut hit = s.mask_and(s.mask_and(hit_x, hit_y), hit_z);
                    if !all {
                        let mem = s.load_u32s(&node.memberships);
                        let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, filters), zero_u));
                        hit = s.mask_and(hit, mem_ok);
                    }
                    let mut mask = s.bitmask(hit);
                    if mask != 0 {
                        if mask & (mask - 1) == 0 {
                            let k = mask.trailing_zeros() as usize;
                            let child = node.child_id[k];
                            if child != EMPTY_SLOT
                                && (!check_node_filters
                                    || child & ALL_FILTERS_OPEN_BIT != 0
                                    || self.tree.node_filters[i][k] & self.filter.memberships != 0)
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
                                        && self.tree.node_filters[i][k] & self.filter.memberships
                                            == 0)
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

        if parallel_axes == 2 {
            return Axial::<PASS_SLOT, _> {
                tree: self.tree,
                bounds: self.bounds,
                dir,
                max_t: self.max_t,
                filter: self.filter,
                refine: self.refine,
            }
            .call(s);
        }

        // General 3D Minkowski-inflated 4-wide SIMD slab sweep.
        let prepared = PreparedSweep3d::new(s, self.bounds, dir, self.tree.root_bounds, self.max_t);
        let mut limit = padded_limit(self.max_t);
        let mut limit_v = s.splat_f32(limit);

        // 1-leaf fast-out before zero-initializing `TraversalStack`.
        let root = &self.tree.nodes[0];
        if root.child_id[0] != EMPTY_SLOT
            && root.child_id[0] & IS_LEAF_BIT != 0
            && root.child_id[1] == EMPTY_SLOT
            && root.child_id[2] == EMPTY_SLOT
            && root.child_id[3] == EMPTY_SLOT
        {
            let (mask, _) = if all {
                sweep_node_prepared::<S, true>(s, root, prepared, filters, limit_v)
            } else {
                sweep_node_prepared::<S, false>(s, root, prepared, filters, limit_v)
            };
            if mask & 1 != 0 {
                let slot = (root.child_id[0] & CHILD_INDEX_MASK) as usize;
                let accepted = proven
                    || if all {
                        self.tree.leaves[slot].filter.matches(self.filter)
                    } else {
                        self.tree.accepts_lane(0, 0, self.filter)
                    };
                if accepted {
                    let arg = if PASS_SLOT {
                        slot as u32
                    } else {
                        self.tree.leaves[slot].leaf_id
                    };
                    let _ = (self.refine)(arg);
                }
            }
            return;
        }

        let mut stack = TraversalStack::<(u32, f32)>::new();
        let mut cur_id = 0u32;
        loop {
            let i = (cur_id & CHILD_INDEX_MASK) as usize;
            if cur_id & IS_LEAF_BIT != 0 {
                if (proven || !all || self.tree.leaves[i].filter.matches(self.filter))
                    && let Some(t) = (self.refine)(if PASS_SLOT {
                        i as u32
                    } else {
                        self.tree.leaves[i].leaf_id
                    })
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
                let node = &self.tree.nodes[i];
                let (mut mask, t) = if all {
                    sweep_node_prepared::<S, true>(s, node, prepared, filters, limit_v)
                } else {
                    sweep_node_prepared::<S, false>(s, node, prepared, filters, limit_v)
                };
                if mask != 0 {
                    let rem = mask & (mask - 1);
                    if rem == 0 {
                        let k = mask.trailing_zeros() as usize;
                        let child = node.child_id[k];
                        if child != EMPTY_SLOT
                            && (!check_node_filters
                                || child & ALL_FILTERS_OPEN_BIT != 0
                                || self.tree.node_filters[i][k] & self.filter.memberships != 0)
                        {
                            cur_id = child;
                            continue;
                        }
                    } else {
                        let mut entries = [0.0; 4];
                        s.store_f32s(t, &mut entries);
                        if rem & (rem - 1) == 0 {
                            let k = mask.trailing_zeros() as usize;
                            let l = rem.trailing_zeros() as usize;
                            let (near, far) = if entries[k] <= entries[l] {
                                (k, l)
                            } else {
                                (l, k)
                            };
                            let c_near = node.child_id[near];
                            let c_far = node.child_id[far];
                            let near_ok = c_near != EMPTY_SLOT
                                && (!check_node_filters
                                    || c_near & ALL_FILTERS_OPEN_BIT != 0
                                    || self.tree.node_filters[i][near] & self.filter.memberships
                                        != 0);
                            let far_ok = c_far != EMPTY_SLOT
                                && (!check_node_filters
                                    || c_far & ALL_FILTERS_OPEN_BIT != 0
                                    || self.tree.node_filters[i][far] & self.filter.memberships
                                        != 0);
                            if near_ok {
                                if far_ok {
                                    stack.push((c_far, entries[far]));
                                }
                                cur_id = c_near;
                                continue;
                            } else if far_ok {
                                cur_id = c_far;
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
                                        && self.tree.node_filters[i][k] & self.filter.memberships
                                            == 0)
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

impl Tree {
    #[inline(always)]
    fn ray_kernel<S: Simd4>(
        &self,
        s: S,
        ray: Ray,
        upper: Vector,
        filter: CollisionFilter,
    ) -> impl Fn(usize, f32) -> (u32, S::F32s) {
        let q_filters = s.splat_u32(filter.filters);
        let skip_filters =
            filter == CollisionFilter::ALL && self.nodes.all_leaves_accept_all_filters;
        let prepared = PreparedSweep3d::new(
            s,
            Aabb3::new(ray.origin, upper),
            ray.dir,
            self.root_bounds,
            ray.max_t,
        );
        move |node_idx, best_t_pad| {
            let node = &self.nodes[node_idx];
            if skip_filters {
                return sweep_node_prepared::<S, true>(
                    s,
                    node,
                    prepared,
                    q_filters,
                    s.splat_f32(best_t_pad),
                );
            }
            let (mut mask, t_enter) = sweep_node_prepared::<S, false>(
                s,
                node,
                prepared,
                q_filters,
                s.splat_f32(best_t_pad),
            );
            let mut lanes = mask;
            while lanes != 0 {
                let slot = lanes.trailing_zeros() as usize;
                lanes &= lanes - 1;
                if !self.accepts_lane(node_idx, slot, filter) {
                    mask &= !(1 << slot);
                }
            }
            (mask, t_enter)
        }
    }
}

#[cfg(test)]
mod validate_bit_tests {
    use super::*;

    #[test]
    fn validate_invariants_rejects_spurious_all_filters_open_bit_on_restricted_leaf() {
        let leaves = [
            Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::ZERO, Vec3::ONE),
                leaf_id: 0,
                tie_key: 0,
                filter: CollisionFilter::new(1, 0b01),
            },
            Bvh4Leaf3d {
                bounds: Aabb3::new(Vec3::new(3.0, 0.0, 0.0), Vec3::new(4.0, 1.0, 1.0)),
                leaf_id: 1,
                tie_key: 1,
                filter: CollisionFilter::ALL,
            },
        ];
        let mut tree = Bvh4Tree3d::build_sah(leaves.to_vec());
        tree.validate_invariants().unwrap();
        // Flip ALL_FILTERS_OPEN_BIT on the restricted leaf slot -> raw mask != u32::MAX must fail.
        let slot = (0..4)
            .find(|&k| {
                let cid = tree.nodes[0].child_id[k];
                (cid & IS_LEAF_BIT) != 0 && (cid & CHILD_INDEX_MASK) == 0
            })
            .unwrap();
        tree.nodes[0].child_id[slot] |= ALL_FILTERS_OPEN_BIT;
        assert!(tree.validate_invariants().is_err());
    }
}

#[cfg(test)]
#[path = "tree3d_tests.rs"]
mod tests;
