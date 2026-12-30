//! 2D 4-wide `Bvh4` tree: binned-SAH builder, chunk-local `f64` BLAS, 4-wide SIMD ray/AABB queries,
//! inline bilateral 32-bit filter pruning, and zero-duplicate dual-tree BVTT (ADR-0005).

use crate::error::PhysicsError;
use alloc::sync::Arc;
use alloc::vec::Vec;

use super::node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node2d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT, IS_LEAF_BIT,
};
use super::reserve;
use super::slab::PreparedAxis;
use crate::math::{Aabb2, DVec2, Vec2};
use Aabb2 as Area;
use Bvh4BuildScratch2d as Scratch;
use Bvh4Leaf2d as Leaf;
use Bvh4Node2d as Node;
use Bvh4Tree2d as Tree;
use DVec2 as DVector;
use Ray2d as Ray;
use RayHit2d as Hit;
use RayHit2dF64 as Hit64;
use StaticChunkBvh4_2d as Chunk;
use Vec2 as Vector;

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
    pub(super) nodes: NodeStorage,
    pub(super) leaves: Vec<Bvh4Leaf2d>,
    pub(super) root_bounds: Aabb2,
    pub(super) root_filter: CollisionFilter,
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

include!("tree.rs");

const DIM: usize = 2;
#[inline(always)]
fn node_axis(node: &Node, axis: usize) -> (&[f32; 4], &[f32; 4]) {
    match axis {
        0 => (&node.min_x, &node.max_x),
        _ => (&node.min_y, &node.max_y),
    }
}
#[inline(always)]
fn components(v: Vec2) -> [f32; DIM] {
    [v.x, v.y]
}
#[inline(always)]
fn vector([x, y]: [f32; DIM]) -> Vec2 {
    Vec2::new(x, y)
}
#[inline(always)]
fn longest_axis(ext: Vec2) -> usize {
    if ext.x >= ext.y { 0 } else { 1 }
}
#[inline(always)]
fn metric(area: Aabb2) -> f32 {
    area.half_perimeter()
}

impl Tree {
    pub(super) fn reserve_nodes(&mut self, n: usize) -> Result<(), PhysicsError> {
        reserve(&mut self.nodes, n)
    }
    fn reserve_scratch_extra(_scratch: &mut Scratch) -> Result<(), PhysicsError> {
        Ok(())
    }
    fn pack_top_levels(&mut self, _scratch: &mut Scratch) {}
    fn clear_nodes(&mut self) {
        self.nodes.clear();
    }
    fn reserve_static_nodes(&mut self, count: usize) {
        self.nodes.reserve(count);
    }
    fn append_node(&mut self) -> usize {
        let i = self.nodes.len();
        self.nodes.push(Node::EMPTY);
        i
    }
    #[inline(always)]
    fn write_layout_fields(&mut self, i: usize, k: usize, _area: Area, filters: u32) {
        self.nodes[i].filters[k] = filters;
    }
    // The SIMD mask already includes both halves of the inline filter.
    #[inline(always)]
    fn accepts_lane(&self, _i: usize, _k: usize, _filter: CollisionFilter) -> bool {
        true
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
        if (dir.x == 0.) != (dir.y == 0.) {
            if !self.nodes.is_empty()
                && self.root_filter.matches(filter)
                && bounds.min.is_finite()
                && bounds.max.is_finite()
                && bounds.min.x <= bounds.max.x
                && bounds.min.y <= bounds.max.y
                && dir.is_finite()
                && max_t.is_finite()
                && max_t >= 0.
            {
                dispatch_simd4(
                    mode,
                    Axial::<false, _> {
                        tree: self,
                        bounds,
                        dir,
                        max_t,
                        filter,
                        refine,
                    },
                );
            }
            return;
        }
        self.cast_aabb_sweep(bounds, dir, max_t, filter, mode, |leaf, _, _| {
            refine(leaf.leaf_id)
        });
    }

    /// Visit sweep candidates by BVH leaf slot (`0..self.leaf_count()`) and prune using the
    /// closest distance returned by the visitor, skipping leaf-array reads when filters are open.
    pub fn visit_aabb_sweep_closest_slots(
        &self,
        bounds: Aabb2,
        dir: Vec2,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        refine: impl FnMut(u32) -> Option<f32>,
    ) {
        if self.nodes.is_empty()
            || !self.root_filter.matches(filter)
            || !bounds.min.is_finite()
            || !bounds.max.is_finite()
            || bounds.min.x > bounds.max.x
            || bounds.min.y > bounds.max.y
            || !dir.is_finite()
            || !max_t.is_finite()
            || max_t < 0.
        {
            return;
        }
        if (dir.x == 0.) != (dir.y == 0.) {
            dispatch_simd4(
                mode,
                Axial::<true, _> {
                    tree: self,
                    bounds,
                    dir,
                    max_t,
                    filter,
                    refine,
                },
            );
            return;
        }
        dispatch_simd4(
            mode,
            ClosestAabbSweep2d {
                tree: self,
                bounds,
                dir,
                max_t,
                filter,
                refine,
            },
        );
    }

    #[inline(always)]
    fn slot_filter(&self, node_idx: usize, slot: usize) -> CollisionFilter {
        let n = &self.nodes[node_idx];
        CollisionFilter::new(n.memberships[slot], n.filters[slot])
    }

    #[inline(always)]
    fn slot_aabb(&self, node_idx: usize, slot: usize) -> Aabb2 {
        let n = &self.nodes[node_idx];
        Aabb2::new(
            Vec2::new(n.min_x[slot], n.min_y[slot]),
            Vec2::new(n.max_x[slot], n.max_y[slot]),
        )
    }
}

impl StaticChunkBvh4_2d {
    /// Share a prebuilt local hierarchy at a finite world origin.
    pub fn try_from_tree(origin: DVec2, tree: Arc<Bvh4Tree2d>) -> Result<Self, PhysicsError> {
        if !origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Self { origin, tree })
    }
}

impl<const PASS_SLOT: bool, F: FnMut(u32)> Simd4Dispatch for AabbQuery<'_, PASS_SLOT, F> {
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

        self.tree.visit_aabb::<PASS_SLOT>(
            self.filter,
            |node| {
                let ox = s.mask_and(
                    s.cmp_le(s.load_f32s(&node.min_x), q_max_x),
                    s.cmp_ge(s.load_f32s(&node.max_x), q_min_x),
                );
                let oy = s.mask_and(
                    s.cmp_le(s.load_f32s(&node.min_y), q_max_y),
                    s.cmp_ge(s.load_f32s(&node.max_y), q_min_y),
                );
                if self.filter == CollisionFilter::ALL {
                    return s.bitmask(s.mask_and(ox, oy));
                }
                let mem_ok = s.mask_not(s.cmp_eq_u32(
                    s.bit_and_u32(s.load_u32s(&node.memberships), q_filters),
                    zero_u,
                ));
                let fil_ok = s.mask_not(s.cmp_eq_u32(
                    s.bit_and_u32(s.load_u32s(&node.filters), q_memberships),
                    zero_u,
                ));
                let hit = s.mask_and(s.mask_and(ox, oy), s.mask_and(mem_ok, fil_ok));
                s.bitmask(hit)
            },
            self.visit,
        );
    }
}

struct ClosestAabbSweep2d<'a, F> {
    tree: &'a Tree,
    bounds: Aabb2,
    dir: Vec2,
    max_t: f32,
    filter: CollisionFilter,
    refine: F,
}

impl<F: FnMut(u32) -> Option<f32>> Simd4Dispatch for ClosestAabbSweep2d<'_, F> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd4>(mut self, s: S) {
        let all = self.filter == CollisionFilter::ALL;
        let proven = all && self.tree.nodes.all_leaves_accept_all_filters;
        let ray = Ray2d {
            origin: self.bounds.min,
            dir: self.dir,
            max_t: self.max_t,
        };
        let intersect = self.tree.ray_kernel(s, ray, self.bounds.max, self.filter);
        let mut limit = padded_limit(self.max_t);
        let mut stack = TraversalStack::<(u32, f32)>::new();
        let mut cur_id = 0u32;
        loop {
            let i = (cur_id & CHILD_INDEX_MASK) as usize;
            if cur_id & IS_LEAF_BIT != 0 {
                if (proven || !all || self.tree.leaves[i].filter.matches(self.filter))
                    && let Some(t) = (self.refine)(i as u32)
                    && t >= 0.0
                    && t < limit
                {
                    let next = padded_limit(t);
                    if next < limit {
                        limit = next;
                    }
                }
            } else {
                let node = &self.tree.nodes[i];
                let (mut mask, entry) = intersect(i, limit);
                if mask != 0 {
                    let rem = mask & (mask - 1);
                    if rem == 0 {
                        let k = mask.trailing_zeros() as usize;
                        let child = node.child_id[k];
                        if child != EMPTY_SLOT {
                            cur_id = child;
                            continue;
                        }
                    } else {
                        let mut entries = [0.0; 4];
                        s.store_f32s(entry, &mut entries);
                        let start = stack.len;
                        while mask != 0 {
                            let k = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let child = node.child_id[k];
                            if child != EMPTY_SLOT && entries[k] <= limit {
                                stack.insert(start, (child, entries[k]), |a, b| a.1 > b.1);
                            }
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
        let q_memberships = s.splat_u32(filter.memberships);
        let zero_u = s.splat_u32(0);
        let zero_f = s.splat_f32(0.0);

        let root = self.root_bounds;
        let o = ray.origin;
        let mut x = PreparedAxis::new(
            s,
            (o.x, upper.x),
            ray.dir.x,
            (root.min.x, root.max.x),
            ray.max_t,
        );
        let mut y = PreparedAxis::new(
            s,
            (o.y, upper.y),
            ray.dir.y,
            (root.min.y, root.max.y),
            ray.max_t,
        );
        if x.is_wide() || y.is_wide() {
            x.set_wide();
            y.set_wide();
        }
        move |node_idx, best_t_pad| {
            let node = &self.nodes[node_idx];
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
            (mask, t_enter)
        }
    }
}

#[cfg(test)]
#[path = "tree2d_tests.rs"]
mod tests;
