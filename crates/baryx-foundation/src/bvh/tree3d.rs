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
use crate::math::{Aabb3, DVec3, Vec3, narrow_up_f32};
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

impl Tree {
    pub(super) fn reserve_nodes(&mut self, n: usize) -> Result<(), PhysicsError> {
        reserve(&mut self.nodes, n)?;
        reserve(&mut self.node_filters, n)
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
    fn slot_aabb(&self, node_idx: usize, slot: usize) -> Aabb3 {
        let n = &self.nodes[node_idx];
        Aabb3::new(
            Vec3::new(n.min_x[slot], n.min_y[slot], n.min_z[slot]),
            Vec3::new(n.max_x[slot], n.max_y[slot], n.max_z[slot]),
        )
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

impl<F: FnMut(u32)> Simd4Dispatch for AabbQuery<'_, F> {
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

        self.tree.visit_aabb(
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
        let prepared = PreparedSweep3d::new(
            s,
            Aabb3::new(ray.origin, upper),
            ray.dir,
            self.root_bounds,
            ray.max_t,
        );
        move |node_idx, best_t_pad| {
            let node = &self.nodes[node_idx];
            let (mask, t_enter) =
                sweep_node_prepared(s, node, prepared, q_filters, s.splat_f32(best_t_pad));
            let mut mask = mask;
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
#[path = "tree3d_tests.rs"]
mod tests;
