//! Incremental fat bounds with immutable Mode-A publication (ADR-0005).
#![warn(missing_docs)]
use super::tree3d::TRAVERSAL_STACK_CAP;
use super::{
    ALL_FILTERS_OPEN_BIT, Bvh4BuildScratch3d, Bvh4Leaf3d, Bvh4Node3d, CHILD_INDEX_MASK,
    CollisionFilter, DynamicProxyId, EMPTY_SLOT, IS_LEAF_BIT, Ray3d, RayHit3d,
    tree3d::Bvh4Tree3d as SahTree,
};
use super::{RayHit3dF64, tree3d::StaticChunkBvh4_3d as SahChunk};
use crate::math::{DVec3, canonicalize_zero_f64, max_f64, min_f64};
use crate::{
    error::PhysicsError,
    math::{Aabb3, Vec3, canonicalize_zero_f32, max_f32, min_f32},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};
use alloc::{sync::Arc, vec::Vec};

/// Immutable chunk with a double-precision world origin and a local query tree.
#[derive(Clone, Debug)]
pub struct StaticChunkBvh4_3d {
    /// Chunk anchor in world space.
    pub origin: DVec3,
    /// Local hierarchy, usable directly by moved-proxy queries.
    pub tree: Arc<Bvh4Tree3d>,
}
impl StaticChunkBvh4_3d {
    /// Whether the local hierarchy was built as an immutable static BLAS.
    pub fn is_static_blas(&self) -> bool {
        matches!(self.tree.storage, Storage::Static(_))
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
    /// Builds a static BLAS from chunk-local bounds.
    pub fn prepare(origin: DVec3, local_leaves: Vec<Bvh4Leaf3d>) -> Self {
        let chunk = SahChunk::prepare(origin, local_leaves);
        Self {
            origin,
            tree: Arc::new(Bvh4Tree3d {
                storage: Storage::Static(chunk),
            }),
        }
    }
    /// Conservative world bounds for TLAS insertion.
    pub fn world_bounds_f32(&self) -> Aabb3 {
        if let Storage::Static(chunk) = &self.tree.storage
            && chunk.origin == self.origin
        {
            return chunk.world_bounds_f32();
        }
        Aabb3::from_f64_offset(self.tree.root_bounds(), self.origin)
    }
    /// Evaluates a nearby ray in chunk-local coordinates.
    pub fn cast_ray_f64(
        &self,
        world_origin: DVec3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        leaf_eval: impl FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    ) -> Option<RayHit3d> {
        if let Storage::Static(chunk) = &self.tree.storage
            && chunk.origin == self.origin
        {
            return chunk.cast_ray_f64(world_origin, dir, max_t, filter, mode, leaf_eval);
        }
        self.tree.cast_ray(
            Ray3d {
                origin: world_origin.sub_to_f32(self.origin),
                dir,
                max_t,
            },
            filter,
            mode,
            leaf_eval,
        )
    }
    /// Clips and rebases distant rays at the chunk boundary in double precision.
    /// Also accepts a dynamic publication mounted through the public fields.
    pub fn cast_ray_f64_rebased(
        &self,
        world_origin: DVec3,
        dir: Vec3,
        max_t: f64,
        filter: CollisionFilter,
        mode: SimdMode,
        mut leaf_eval: impl FnMut(&Bvh4Leaf3d, Vec3, f32, f32) -> Option<f32>,
    ) -> Option<RayHit3dF64> {
        if let Storage::Static(chunk) = &self.tree.storage {
            if chunk.origin == self.origin {
                return chunk.cast_ray_f64_rebased(
                    world_origin,
                    dir,
                    max_t,
                    filter,
                    mode,
                    leaf_eval,
                );
            }
            return SahChunk {
                origin: self.origin,
                tree: chunk.tree.clone(),
            }
            .cast_ray_f64_rebased(world_origin, dir, max_t, filter, mode, leaf_eval);
        }
        // Match the SAH chunk's padded root clip before narrowing to local coordinates.
        if !world_origin.is_finite()
            || !self.origin.is_finite()
            || !dir.is_finite()
            || !max_t.is_finite()
            || max_t < 0.
            || self.tree.leaf_count() == 0
        {
            return None;
        }
        let rel = DVec3::new(
            world_origin.x - self.origin.x,
            world_origin.y - self.origin.y,
            world_origin.z - self.origin.z,
        );
        let b = self.tree.root_bounds();
        let pad = 1.0e-3;
        let (mut enter, mut exit) = (0., max_t);
        for (o, d, lo, hi) in [
            (rel.x, dir.x, b.min.x, b.max.x),
            (rel.y, dir.y, b.min.y, b.max.y),
            (rel.z, dir.z, b.min.z, b.max.z),
        ] {
            let (lo, hi) = (lo as f64 - pad, hi as f64 + pad);
            if d == 0.0 {
                if o < lo || o > hi {
                    return None;
                }
                continue;
            }
            let (a, z) = ((lo - o) / d as f64, (hi - o) / d as f64);
            enter = max_f64(enter, min_f64(a, z).next_down());
            exit = min_f64(exit, max_f64(a, z).next_up());
            if enter > exit {
                return None;
            }
        }
        let origin = Vec3::new(
            (rel.x + dir.x as f64 * enter) as f32,
            (rel.y + dir.y as f64 * enter) as f32,
            (rel.z + dir.z as f64 * enter) as f32,
        );
        let ray = Ray3d {
            origin,
            dir,
            max_t: min_f64(max_t - enter, exit - enter + pad) as f32,
        };
        let hit = self.tree.cast_ray(ray, filter, mode, |leaf, t, limit| {
            leaf_eval(leaf, origin, t, limit)
        })?;
        let t = canonicalize_zero_f64(enter + hit.t as f64);
        (t <= max_t).then_some(RayHit3dF64 {
            t,
            leaf_id: hit.leaf_id,
            tie_key: hit.tie_key,
        })
    }
}

/// Immutable query tree. Static builds use the compact SAH implementation directly.
/// Dynamic publications support sparse topology changes and ancestor refits.
#[derive(Clone, Debug, Default)]
pub struct Bvh4Tree3d {
    storage: Storage,
}
#[derive(Clone, Debug)]
enum Storage {
    Static(SahChunk),
    Dynamic(RefitTree),
}
impl Default for Storage {
    fn default() -> Self {
        Self::Static(SahChunk {
            origin: DVec3::ZERO,
            tree: Arc::default(),
        })
    }
}

#[derive(Clone, Debug, Default)]
struct RefitTree {
    nodes: Vec<Bvh4Node3d>,
    leaves: Vec<Bvh4Leaf3d>,
    bounds: Aabb3,
    filter: CollisionFilter,
    filters: Vec<[u32; 4]>,
}
fn bounds(n: &Bvh4Node3d, s: usize) -> Aabb3 {
    Aabb3::new(
        Vec3::new(n.min_x[s], n.min_y[s], n.min_z[s]),
        Vec3::new(n.max_x[s], n.max_y[s], n.max_z[s]),
    )
}
impl RefitTree {
    // The open tag describes the same union mask as the static SAH builder.
    fn write_child(&mut self, parent: Parent, child: u32, area: Aabb3, filter: CollisionFilter) {
        let (i, k) = (parent.node as usize, parent.slot as usize);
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
        n.min_z[k] = area.min.z;
        n.max_x[k] = area.max.x;
        n.max_y[k] = area.max.y;
        n.max_z[k] = area.max.z;
        n.memberships[k] = filter.memberships;
        self.filters[i][k] = filter.filters;
    }

    #[cfg(test)]
    fn refit(&mut self, leaf: usize, updated: Aabb3, links: &Topology) {
        self.leaves[leaf].bounds = updated;
        let mut parent = links.leaf_parent[leaf];
        let mut next = updated;
        loop {
            let i = parent.node as usize;
            let slot = parent.slot as usize;
            let node = &mut self.nodes[i];
            if bounds(node, slot) == next {
                return;
            }
            node.min_x[slot] = next.min.x;
            node.min_y[slot] = next.min.y;
            node.min_z[slot] = next.min.z;
            node.max_x[slot] = next.max.x;
            node.max_y[slot] = next.max.y;
            node.max_z[slot] = next.max.z;
            next = (0..4).fold(Aabb3::EMPTY, |b, j| b.union(bounds(node, j)));
            if i == 0 {
                self.bounds = next;
                break;
            }
            parent = links.node_parent[i];
        }
    }
    fn cast(
        &self,
        ray: Ray3d,
        bound: f32,
        filter: CollisionFilter,
        mut eval: impl FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    ) -> Option<RayHit3d> {
        if self.nodes.is_empty()
            || !ray.origin.is_finite()
            || !ray.dir.is_finite()
            || !ray.max_t.is_finite()
            || ray.max_t < 0.0
        {
            return None;
        }
        let mut best: Option<RayHit3d> = None;
        let mut limit = ray.max_t;
        let mut stack = [0usize; TRAVERSAL_STACK_CAP];
        let mut sp = 1;
        while sp != 0 {
            sp -= 1;
            let i = stack[sp];
            let node = &self.nodes[i];
            for (slot, &child) in node.child_id.iter().enumerate() {
                if child == EMPTY_SLOT
                    || !CollisionFilter::new(node.memberships[slot], self.filters[i][slot])
                        .matches(filter)
                {
                    continue;
                }
                let Some(entry) = ray_entry(ray, bounds(node, slot), min_f32(limit, bound)) else {
                    continue;
                };
                let index = (child & CHILD_INDEX_MASK) as usize;
                if child & IS_LEAF_BIT == 0 {
                    debug_assert!(sp < stack.len(), "BVH4 stack overflow");
                    if sp < stack.len() {
                        stack[sp] = index;
                        sp += 1;
                    }
                    continue;
                }
                let leaf = &self.leaves[index];
                if let Some(t) = eval(leaf, entry, limit)
                    && t >= 0.0
                    && t <= limit
                    && best.is_none_or(|hit| {
                        t < limit || (leaf.tie_key, leaf.leaf_id) < (hit.tie_key, hit.leaf_id)
                    })
                {
                    limit = canonicalize_zero_f32(t);
                    best = Some(RayHit3d {
                        t: limit,
                        leaf_id: leaf.leaf_id,
                        tie_key: leaf.tie_key,
                    });
                }
            }
        }
        best.filter(|hit| hit.t <= bound)
    }
}
fn ray_entry(ray: Ray3d, b: Aabb3, limit: f32) -> Option<f32> {
    let mut entry = 0.0;
    let mut exit = limit + limit * (4.0 * f32::EPSILON);
    for (o, d, lo, hi) in [
        (ray.origin.x, ray.dir.x, b.min.x, b.max.x),
        (ray.origin.y, ray.dir.y, b.min.y, b.max.y),
        (ray.origin.z, ray.dir.z, b.min.z, b.max.z),
    ] {
        if d == 0.0 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d;
        let (a, b) = ((lo - o) * inv, (hi - o) * inv);
        let (near, far) = if crate::math::abs_f32(d) <= 1.0e-20
            || ray.max_t >= 1.0e20
            || !a.is_finite()
            || !b.is_finite()
        {
            super::slab::wide_interval((o, o), d, lo, hi)
        } else {
            let far = max_f32(a, b);
            (
                min_f32(a, b),
                far + crate::math::abs_f32(far) * (4.0 * f32::EPSILON),
            )
        };
        entry = max_f32(entry, near);
        exit = min_f32(exit, far);
        if entry > exit {
            return None;
        }
    }
    Some(entry)
}
// Keep tagged leaves on the same stack as internal nodes so even a leaf in
// a mixed node can be culled by a nearer subtree.
struct ClosestRay<'a, F> {
    tree: &'a RefitTree,
    ray: Ray3d,
    filter: CollisionFilter,
    refine: F,
}
impl<F: FnMut(u32) -> Option<f32>> Simd4Dispatch for ClosestRay<'_, F> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd4>(mut self, s: S) {
        use super::slab::{PreparedSweep3d, padded_limit};
        let filters = s.splat_u32(self.filter.filters);
        let zero_u = s.splat_u32(0);
        let orig = self.ray.origin;
        let dir = self.ray.dir;
        let px = dir.x == 0.0;
        let py = dir.y == 0.0;
        let pz = dir.z == 0.0;

        // Fast path for axis-aligned rays (e.g. vertical ground probes): 6 SIMD compares per node,
        // zero divisions/multiplies, dynamic active-axis bound tightening, and direct leaf eval.
        if (px as u8 + py as u8 + pz as u8) == 2 {
            let axis = if !px {
                0usize
            } else if !py {
                1usize
            } else {
                2usize
            };
            let o_axis = [orig.x, orig.y, orig.z][axis];
            let d_axis = [dir.x, dir.y, dir.z][axis];
            let mut limit = self.ray.max_t;
            let active_bounds = |t_lim: f32| -> (f32, f32, S::F32s, S::F32s) {
                let end = f64::from(o_axis) + f64::from(d_axis) * f64::from(t_lim);
                let (lo, hi) = if d_axis >= 0.0 {
                    (o_axis, crate::math::narrow_up_f32(end))
                } else {
                    (crate::math::narrow_down_f32(end), o_axis)
                };
                (lo, hi, s.splat_f32(lo), s.splat_f32(hi))
            };
            let ox = s.splat_f32(orig.x);
            let oy = s.splat_f32(orig.y);
            let oz = s.splat_f32(orig.z);
            let (mut q_min_x, mut q_max_x) = (ox, ox);
            let (mut q_min_y, mut q_max_y) = (oy, oy);
            let (mut q_min_z, mut q_max_z) = (oz, oz);
            let (mut active_lo, mut active_hi, lo0, hi0) = active_bounds(limit);
            match axis {
                0 => {
                    q_min_x = lo0;
                    q_max_x = hi0;
                }
                1 => {
                    q_min_y = lo0;
                    q_max_y = hi0;
                }
                _ => {
                    q_min_z = lo0;
                    q_max_z = hi0;
                }
            }
            let positive = d_axis >= 0.0;
            let mut stack = [(0u32, 0.0f32); TRAVERSAL_STACK_CAP];
            let mut sp = 0usize;
            let mut cur_id = 0u32;
            loop {
                let i = (cur_id & CHILD_INDEX_MASK) as usize;
                if cur_id & IS_LEAF_BIT != 0 {
                    if let Some(t) = (self.refine)(self.tree.leaves[i].leaf_id)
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
                    let mem = s.load_u32s(&node.memberships);
                    let mem_ok = s.mask_not(s.cmp_eq_u32(s.bit_and_u32(mem, filters), zero_u));
                    let mut mask =
                        s.bitmask(s.mask_and(s.mask_and(hit_x, hit_y), s.mask_and(hit_z, mem_ok)));
                    if mask != 0 {
                        if mask & (mask - 1) == 0 {
                            let k = mask.trailing_zeros() as usize;
                            let child = node.child_id[k];
                            if child != EMPTY_SLOT
                                && (child & ALL_FILTERS_OPEN_BIT != 0
                                    || self.tree.filters[i][k] & self.filter.memberships != 0)
                            {
                                cur_id = child;
                                continue;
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
                            let start = sp;
                            while mask != 0 {
                                let k = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let child = node.child_id[k];
                                if child == EMPTY_SLOT
                                    || (child & ALL_FILTERS_OPEN_BIT == 0
                                        && self.tree.filters[i][k] & self.filter.memberships == 0)
                                {
                                    continue;
                                }
                                let key = keys[k];
                                if sp < stack.len() {
                                    // Push farthest first so nearest sits on top of stack.
                                    let mut j = sp;
                                    while j > start
                                        && if positive {
                                            stack[j - 1].1 < key
                                        } else {
                                            stack[j - 1].1 > key
                                        }
                                    {
                                        stack[j] = stack[j - 1];
                                        j -= 1;
                                    }
                                    stack[j] = (child, key);
                                    sp += 1;
                                }
                            }
                        }
                    }
                }
                loop {
                    if sp == 0 {
                        return;
                    }
                    sp -= 1;
                    let (id, key) = stack[sp];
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

        let prepared = PreparedSweep3d::new(
            s,
            Aabb3::new(orig, orig),
            dir,
            self.tree.bounds,
            self.ray.max_t,
        );
        let mut limit = padded_limit(self.ray.max_t);
        let mut limit_v = s.splat_f32(limit);
        // Each level needs at most three pending siblings.
        let mut stack = [(0u32, 0.0f32); TRAVERSAL_STACK_CAP];
        let mut sp = 0usize;
        let mut cur_id = 0u32;
        loop {
            let i = (cur_id & CHILD_INDEX_MASK) as usize;
            if cur_id & IS_LEAF_BIT != 0 {
                if let Some(t) = (self.refine)(self.tree.leaves[i].leaf_id)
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
                let (mut mask, t) =
                    super::tree3d::sweep_node_prepared(s, node, prepared, filters, limit_v);
                if mask != 0 {
                    // Single-hit fast path: avoid store_f32s, sorting, and stack traffic.
                    if mask & (mask - 1) == 0 {
                        let k = mask.trailing_zeros() as usize;
                        let child = node.child_id[k];
                        if child != EMPTY_SLOT
                            && (child & ALL_FILTERS_OPEN_BIT != 0
                                || self.tree.filters[i][k] & self.filter.memberships != 0)
                        {
                            let idx = (child & CHILD_INDEX_MASK) as usize;
                            if child & IS_LEAF_BIT != 0 {
                                if let Some(t) = (self.refine)(self.tree.leaves[idx].leaf_id)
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
                                cur_id = child;
                                continue;
                            }
                        }
                    } else {
                        let mut entries = [0.; 4];
                        s.store_f32s(t, &mut entries);
                        let start = sp;
                        while mask != 0 {
                            let k = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let child = node.child_id[k];
                            if child == EMPTY_SLOT
                                || (child & ALL_FILTERS_OPEN_BIT == 0
                                    && self.tree.filters[i][k] & self.filter.memberships == 0)
                            {
                                continue;
                            }
                            if sp < stack.len() {
                                // Insertion sort only this node's hits, farthest first.
                                let mut j = sp;
                                while j > start && stack[j - 1].1 < entries[k] {
                                    stack[j] = stack[j - 1];
                                    j -= 1;
                                }
                                stack[j] = (child, entries[k]);
                                sp += 1;
                            }
                        }
                    }
                }
            }
            loop {
                if sp == 0 {
                    return;
                }
                sp -= 1;
                let (id, entry) = stack[sp];
                if entry <= limit {
                    cur_id = id;
                    break;
                }
            }
        }
    }
}

struct Overlap<'a, F> {
    tree: &'a RefitTree,
    area: Aabb3,
    filter: CollisionFilter,
    visit: F,
}
impl<F: FnMut(u32)> Simd4Dispatch for Overlap<'_, F> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd4>(mut self, s: S) {
        // Both the cold builder and incremental descent bound the depth.
        let mut stack = [0usize; TRAVERSAL_STACK_CAP];
        let mut sp = 1;
        let q = self.area;
        while sp != 0 {
            sp -= 1;
            let i = stack[sp];
            let n = &self.tree.nodes[i];
            let axis = |lo, hi, min: &[f32; 4], max: &[f32; 4]| {
                s.mask_and(
                    s.cmp_ge(s.load_f32s(max), s.splat_f32(lo)),
                    s.cmp_le(s.load_f32s(min), s.splat_f32(hi)),
                )
            };
            let xy = s.mask_and(
                axis(q.min.x, q.max.x, &n.min_x, &n.max_x),
                axis(q.min.y, q.max.y, &n.min_y, &n.max_y),
            );
            let mut mask = s.bitmask(s.mask_and(xy, axis(q.min.z, q.max.z, &n.min_z, &n.max_z)));
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let child = n.child_id[slot];
                if child == EMPTY_SLOT
                    || !CollisionFilter::new(n.memberships[slot], self.tree.filters[i][slot])
                        .matches(self.filter)
                {
                    continue;
                }
                let index = (child & CHILD_INDEX_MASK) as usize;
                if child & IS_LEAF_BIT != 0 {
                    (self.visit)(self.tree.leaves[index].leaf_id);
                } else {
                    debug_assert!(sp < stack.len(), "BVH4 stack overflow");
                    if sp < stack.len() {
                        stack[sp] = index;
                        sp += 1;
                    }
                }
            }
        }
    }
}

impl Bvh4Tree3d {
    /// Build a static hierarchy with checked index and buffer capacities.
    pub fn try_build_sah(leaves: Vec<Bvh4Leaf3d>) -> Result<Self, PhysicsError> {
        let tree = super::tree3d::Bvh4Tree3d::try_build_sah(leaves)?;
        Ok(Self {
            storage: Storage::Static(SahChunk {
                origin: DVec3::ZERO,
                tree: Arc::new(tree),
            }),
        })
    }
    /// Retain the previous static or dynamic publication if preflight fails.
    pub fn try_rebuild_sah_with_scratch(
        &mut self,
        leaves: &[Bvh4Leaf3d],
        scratch: &mut Bvh4BuildScratch3d,
    ) -> Result<(), PhysicsError> {
        if let Storage::Static(chunk) = &mut self.storage
            && let Some(tree) = Arc::get_mut(&mut chunk.tree)
        {
            return tree.try_rebuild_sah_with_scratch(leaves, scratch);
        }
        let mut next = super::tree3d::Bvh4Tree3d::default();
        next.try_rebuild_sah_with_scratch(leaves, scratch)?;
        self.storage = Storage::Static(SahChunk {
            origin: DVec3::ZERO,
            tree: Arc::new(next),
        });
        Ok(())
    }
    /// Builds an immutable static hierarchy using the binned SAH builder.
    pub fn build_sah(leaves: Vec<Bvh4Leaf3d>) -> Self {
        Self {
            storage: Storage::Static(SahChunk::prepare(DVec3::ZERO, leaves)),
        }
    }
    /// Rebuilds a static hierarchy with reusable buffers.
    pub fn rebuild_sah_with_scratch(
        &mut self,
        leaves: &[Bvh4Leaf3d],
        scratch: &mut Bvh4BuildScratch3d,
    ) {
        if !matches!(self.storage, Storage::Static(_)) {
            self.storage = Storage::default();
        }
        if let Storage::Static(tree) = &mut self.storage {
            Arc::make_mut(&mut tree.tree).rebuild_sah_with_scratch(leaves, scratch);
        }
    }
    /// Number of active leaves.
    pub fn leaf_count(&self) -> usize {
        match &self.storage {
            Storage::Static(t) => t.tree.leaf_count(),
            Storage::Dynamic(t) => t.leaves.len(),
        }
    }
    /// Number of internal nodes.
    pub fn node_count(&self) -> usize {
        match &self.storage {
            Storage::Static(t) => t.tree.node_count(),
            Storage::Dynamic(t) => t.nodes.len(),
        }
    }
    /// Dense leaf data (DFS order immediately after a full build).
    pub fn leaves(&self) -> &[Bvh4Leaf3d] {
        match &self.storage {
            Storage::Static(t) => t.tree.leaves(),
            Storage::Dynamic(t) => &t.leaves,
        }
    }
    /// Dense node data (DFS order immediately after a full build).
    pub fn nodes(&self) -> &[Bvh4Node3d] {
        match &self.storage {
            Storage::Static(t) => t.tree.nodes(),
            Storage::Dynamic(t) => &t.nodes,
        }
    }
    /// Conservative world bounds.
    pub fn root_bounds(&self) -> Aabb3 {
        match &self.storage {
            Storage::Static(t) => t.tree.root_bounds(),
            Storage::Dynamic(t) => t.bounds,
        }
    }
    /// Bilateral filter union.
    pub fn root_filter(&self) -> CollisionFilter {
        match &self.storage {
            Storage::Static(t) => t.tree.root_filter(),
            Storage::Dynamic(t) => t.filter,
        }
    }
    /// Visits every matching leaf without allocation.
    pub fn query_aabb_with(
        &self,
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(u32),
    ) {
        match &self.storage {
            Storage::Static(t) => t.tree.query_aabb_with(area, filter, mode, visit),
            Storage::Dynamic(tree) => {
                if !tree.nodes.is_empty()
                    && area.min.is_finite()
                    && area.max.is_finite()
                    && tree.filter.matches(filter)
                    && tree.bounds.intersects(area)
                {
                    dispatch_simd4(
                        mode,
                        Overlap {
                            tree,
                            area,
                            filter,
                            visit,
                        },
                    );
                }
            }
        }
    }
    /// Appends matching leaf IDs.
    pub fn query_aabb(
        &self,
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        out: &mut Vec<u32>,
    ) {
        if let Storage::Static(t) = &self.storage {
            return t.tree.query_aabb(area, filter, mode, out);
        }
        self.query_aabb_with(area, filter, mode, |id| out.push(id));
    }
    /// Finds the nearest refined hit with deterministic tie breaking.
    pub fn cast_ray(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        mode: SimdMode,
        eval: impl FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    ) -> Option<RayHit3d> {
        self.cast_ray_bounded(ray, ray.max_t, filter, mode, eval)
    }
    /// Bound traversal by a previous hit while refining against the original ray.
    pub fn cast_ray_bounded(
        &self,
        ray: Ray3d,
        limit: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        eval: impl FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    ) -> Option<RayHit3d> {
        if !limit.is_finite() || limit < 0.0 {
            return None;
        }
        match &self.storage {
            Storage::Static(t) => t.tree.cast_ray_bounded(ray, limit, filter, mode, eval),
            Storage::Dynamic(t) => t.cast(ray, limit, filter, eval),
        }
    }
    /// Finds the nearest refined Minkowski-inflated AABB sweep hit with deterministic tie breaking.
    pub fn cast_aabb_sweep(
        &self,
        bounds: Aabb3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        mut eval: impl FnMut(&Bvh4Leaf3d, f32, f32) -> Option<f32>,
    ) -> Option<RayHit3d> {
        match &self.storage {
            Storage::Static(t) => t
                .tree
                .cast_aabb_sweep(bounds, dir, max_t, filter, mode, eval),
            Storage::Dynamic(tree) => {
                if tree.nodes.is_empty()
                    || !bounds.min.is_finite()
                    || !bounds.max.is_finite()
                    || bounds.min.x > bounds.max.x
                    || bounds.min.y > bounds.max.y
                    || bounds.min.z > bounds.max.z
                    || !dir.is_finite()
                    || !max_t.is_finite()
                    || max_t < 0.0
                    || !tree.filter.matches(filter)
                {
                    return None;
                }
                dispatch_simd4(
                    mode,
                    super::tree3d::AabbSweepQuery3d {
                        nodes: &tree.nodes,
                        node_filters: &tree.filters,
                        leaves: &tree.leaves,
                        root_bounds: tree.bounds,
                        bounds,
                        dir,
                        max_t,
                        filter,
                        leaf_eval: &mut eval,
                    },
                )
            }
        }
    }
    /// Visits candidate leaf IDs nearest-first along a Minkowski-inflated linear AABB sweep
    /// `[bounds + t * dir]` for `t` in `[0.0, max_t]`.
    pub fn visit_aabb_sweep_closest(
        &self,
        bounds: Aabb3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        refine: impl FnMut(u32) -> Option<f32>,
    ) {
        match &self.storage {
            Storage::Static(t) => t
                .tree
                .visit_aabb_sweep_closest(bounds, dir, max_t, filter, mode, refine),
            Storage::Dynamic(tree) => {
                if !tree.nodes.is_empty()
                    && bounds.min.is_finite()
                    && bounds.max.is_finite()
                    && bounds.min.x <= bounds.max.x
                    && bounds.min.y <= bounds.max.y
                    && bounds.min.z <= bounds.max.z
                    && dir.is_finite()
                    && max_t.is_finite()
                    && max_t >= 0.0
                    && tree.filter.matches(filter)
                {
                    dispatch_simd4(
                        mode,
                        super::tree3d::ClosestAabbSweep3d {
                            nodes: &tree.nodes,
                            node_filters: &tree.filters,
                            leaves: &tree.leaves,
                            root_bounds: tree.bounds,
                            bounds,
                            dir,
                            max_t,
                            filter,
                            refine,
                        },
                    );
                }
            }
        }
    }
    /// Appends all unordered overlapping pairs.
    pub fn query_self_pairs(&self, out: &mut Vec<(u32, u32)>) {
        if let Storage::Static(t) = &self.storage {
            return t.tree.query_self_pairs(out);
        }
        for leaf in self.leaves() {
            self.query_aabb_with(leaf.bounds, leaf.filter, SimdMode::Auto, |id| {
                if id > leaf.leaf_id {
                    out.push((leaf.leaf_id, id));
                }
            });
        }
    }
    /// Appends all overlapping pairs in tree order.
    pub fn query_cross_pairs(&self, other: &Self, out: &mut Vec<(u32, u32)>) {
        if let (Storage::Static(a), Storage::Static(b)) = (&self.storage, &other.storage) {
            return a.tree.query_cross_pairs(&b.tree, out);
        }
        for leaf in self.leaves() {
            other.query_aabb_with(leaf.bounds, leaf.filter, SimdMode::Auto, |id| {
                out.push((leaf.leaf_id, id))
            });
        }
    }
}
use Aabb3 as Area;
use Bvh4BuildScratch3d as Scratch;
use Bvh4Leaf3d as Leaf;
use Bvh4Node3d as Node;
use Bvh4Tree3d as Tree;
pub use Manager as DynamicBvh4_3d;
pub use Proxy as DynamicProxy3d;
use Vec3 as Vector;

impl Tree {
    fn writable(&mut self) -> Option<&mut RefitTree> {
        if matches!(self.storage, Storage::Static(_)) {
            // Only the initial empty publication has static storage.
            self.storage = Storage::Dynamic(RefitTree::default());
        }
        match &mut self.storage {
            Storage::Dynamic(t) => Some(t),
            Storage::Static(_) => None,
        }
    }
}

impl RefitTree {
    fn set_root(&mut self, area: Area, filter: CollisionFilter) {
        self.bounds = area;
        self.filter = filter;
    }
    fn mask(&self, i: usize, slot: usize) -> u32 {
        self.filters[i][slot]
    }
    fn resize_nodes(&mut self, n: usize) {
        self.nodes.resize(n, Node::EMPTY);
        self.filters.resize(n, [0; 4]);
    }
    fn reserve_nodes(&mut self, n: usize) -> Result<(), PhysicsError> {
        reserve(&mut self.nodes, n)?;
        reserve(&mut self.filters, n)
    }
    fn swap_remove_node(&mut self, i: usize) {
        self.nodes.swap_remove(i);
        self.filters.swap_remove(i);
    }
    fn copy_node(&mut self, src: &Tree, i: usize) {
        if let Storage::Dynamic(t) = &src.storage {
            self.nodes[i] = t.nodes[i];
            self.filters[i] = t.filters[i];
        }
    }
}

include!("dynamic.rs");

impl Manager {
    /// Visit candidate IDs nearest first within each node. Return a conservative
    /// upper bound on the closest refined distance to prune later candidates.
    /// The caller retains the exact hit and resolves equal-distance ties.
    pub fn visit_ray_closest(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        mode: SimdMode,
        refine: impl FnMut(u32) -> Option<f32>,
    ) {
        // Only the initial, empty publication has static storage.
        if let Storage::Dynamic(tree) = &self.committed().storage
            && !tree.nodes.is_empty()
            && tree.filter.matches(filter)
            && ray.origin.is_finite()
            && ray.dir.is_finite()
            && ray.max_t.is_finite()
            && ray.max_t >= 0.
        {
            dispatch_simd4(
                mode,
                ClosestRay {
                    tree,
                    ray,
                    filter,
                    refine,
                },
            );
        }
    }
    /// Visit candidate IDs nearest first along a Minkowski-inflated linear AABB sweep
    /// `[bounds + t * dir]` for `t` in `[0.0, max_t]`. Return a conservative upper bound on
    /// the closest refined parameter to prune farther subtrees dynamically.
    pub fn visit_aabb_sweep_closest(
        &self,
        bounds: Aabb3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        refine: impl FnMut(u32) -> Option<f32>,
    ) {
        if let Storage::Dynamic(tree) = &self.committed().storage
            && !tree.nodes.is_empty()
            && bounds.min.is_finite()
            && bounds.max.is_finite()
            && bounds.min.x <= bounds.max.x
            && bounds.min.y <= bounds.max.y
            && bounds.min.z <= bounds.max.z
            && dir.is_finite()
            && max_t.is_finite()
            && max_t >= 0.0
            && tree.filter.matches(filter)
        {
            dispatch_simd4(
                mode,
                super::tree3d::ClosestAabbSweep3d {
                    nodes: &tree.nodes,
                    node_filters: &tree.filters,
                    leaves: &tree.leaves,
                    root_bounds: tree.bounds,
                    bounds,
                    dir,
                    max_t,
                    filter,
                    refine,
                },
            );
        }
    }
}
#[inline(always)]
fn contains_aabb(outer: Aabb3, inner: Aabb3) -> bool {
    inner.min.x >= outer.min.x
        && inner.min.y >= outer.min.y
        && inner.min.z >= outer.min.z
        && inner.max.x <= outer.max.x
        && inner.max.y <= outer.max.y
        && inner.max.z <= outer.max.z
}

fn surface_cost(b: Aabb3) -> f64 {
    let x = b.max.x as f64 - b.min.x as f64;
    let y = b.max.y as f64 - b.min.y as f64;
    let z = b.max.z as f64 - b.min.z as f64;
    x * y + y * z + z * x
}
#[cfg(test)]
mod tests {
    use super::*;
    fn area(x: f32) -> Aabb3 {
        Aabb3::new(Vec3::new(x, 0., 0.), Vec3::new(x + 1., 1., 1.))
    }

    #[test]
    fn dynamic_bvh3d_batched_refit_matches_leaf_refit_bit_exact() {
        let mut tree = DynamicBvh4_3d::default();
        let ids: Vec<_> = (0..1024)
            .map(|i| {
                tree.insert_proxy(
                    area(i as f32),
                    Vec3::ZERO,
                    CollisionFilter::new(1 << (i % 16), !(1 << (i % 12))),
                    i,
                    i as u64,
                )
                .unwrap()
            })
            .collect();
        tree.commit_updates(1.);
        let mut reference = (*tree.front).clone();
        let quality = tree.quality_cost.to_bits();
        for tick in 0..5 {
            let Storage::Dynamic(expected) = &mut reference.storage else {
                panic!()
            };
            for (i, &id) in ids.iter().enumerate() {
                if (i + tick) % 4 == 0 {
                    continue;
                }
                let updated = area(i as f32 + (tick + 1) as f32 * 0.5);
                assert!(tree.try_update_proxy(id, updated, Vec3::ZERO).unwrap());
                let proxy = tree.proxy(id).unwrap();
                expected.refit(proxy.leaf, proxy.fat_aabb, &tree.links);
            }
            tree.commit_updates(1.);
            let Storage::Dynamic(actual) = &tree.front.storage else {
                panic!()
            };
            assert_eq!(tree.quality_cost.to_bits(), quality);
            assert_eq!(actual.nodes, expected.nodes);
            assert_eq!(actual.filters, expected.filters);
            assert_eq!(actual.filter, expected.filter);
            assert_eq!(actual.bounds, expected.bounds);
            assert_eq!(
                tree_cost(&tree.front).to_bits(),
                tree_cost(&reference).to_bits()
            );
            assert!(tree.dirty_nodes.iter().all(|&v| v == 0));
            for x in [1., 300., 715., 1024.] {
                let ray = Ray3d {
                    origin: Vec3::new(x, 2., 0.5),
                    dir: -Vec3::Y,
                    max_t: 4.,
                };
                let query = |tree: &Bvh4Tree3d| {
                    let mut hits = Vec::new();
                    tree.query_aabb(area(x), CollisionFilter::ALL, SimdMode::Auto, &mut hits);
                    (
                        hits,
                        tree.cast_ray(ray, CollisionFilter::ALL, SimdMode::Auto, |_, t, _| Some(t)),
                    )
                };
                assert_eq!(query(&tree.front), query(&reference));
            }
        }
    }

    fn check_filters(tree: &RefitTree, index: usize) -> CollisionFilter {
        let node = &tree.nodes[index];
        let mut union = CollisionFilter::NONE;
        for (slot, &child) in node.child_id.iter().enumerate() {
            if child == EMPTY_SLOT {
                assert_eq!(tree.filters[index][slot], 0);
                assert_eq!(node.memberships[slot], 0);
                continue;
            }
            let i = (child & CHILD_INDEX_MASK) as usize;
            let filter = if child & IS_LEAF_BIT != 0 {
                tree.leaves[i].filter
            } else {
                check_filters(tree, i)
            };
            assert_eq!(
                child & ALL_FILTERS_OPEN_BIT != 0,
                filter.filters == u32::MAX
            );
            assert_eq!(tree.filters[index][slot], filter.filters);
            assert_eq!(node.memberships[slot], filter.memberships);
            union.memberships |= filter.memberships;
            union.filters |= filter.filters;
        }
        union
    }

    #[test]
    fn rebuild_then_sparse_edit_clears_unused_filters_and_repairs_tags() {
        let mut tree = DynamicBvh4_3d::default();
        let narrow = CollisionFilter::new(1, 1);
        let insert = |tree: &mut DynamicBvh4_3d, i, filter| {
            tree.insert_proxy(area(0.), Vec3::ZERO, filter, i, i as u64)
                .unwrap()
        };
        for i in 0..12 {
            insert(&mut tree, i, CollisionFilter::ALL);
        }
        tree.commit_updates(1.);
        while let Some(id) = tree.active_proxy(0) {
            assert!(tree.remove_proxy(id));
        }
        for i in 0..8 {
            insert(&mut tree, i, narrow);
        }
        tree.commit_updates(1.);
        assert_eq!(tree.front.root_filter(), narrow);
        let id = tree.proxy_for_leaf(0).unwrap();
        tree.remove_proxy(id);
        tree.commit_sparse_updates();
        assert_eq!(tree.front.root_filter(), narrow);
        for filter in [CollisionFilter::ALL, narrow] {
            let id = insert(&mut tree, 9, filter);
            tree.commit_sparse_updates();
            for buffer in [&tree.front, tree.back.as_ref().unwrap()] {
                let Storage::Dynamic(t) = &buffer.storage else {
                    panic!()
                };
                assert_eq!(check_filters(t, 0), buffer.root_filter());
                assert_eq!(buffer.root_filter(), filter);
            }
            tree.remove_proxy(id);
            tree.commit_sparse_updates();
            assert_eq!(tree.front.root_filter(), narrow);
        }
        assert_eq!(tree.rebuild_count(), 2);
    }

    #[test]
    fn checked_updates_distinguish_containment_escape_and_failure() {
        let mut tree = DynamicBvh4_3d::new(0.25);
        let id = tree
            .insert_proxy(area(0.), Vec3::ZERO, CollisionFilter::ALL, 1, 1)
            .unwrap();
        tree.commit_updates(1.);
        let fat = tree.proxy(id).unwrap().fat_aabb;
        assert_eq!(tree.try_update_proxy(id, area(0.1), Vec3::ZERO), Ok(false));
        for (tight, d, error) in [
            (area(1.), Vec3::splat(f32::NAN), PhysicsError::NonFinite),
            (
                Aabb3::new(Vec3::X, Vec3::ZERO),
                Vec3::ZERO,
                PhysicsError::DegenerateShape,
            ),
        ] {
            assert_eq!(tree.try_update_proxy(id, tight, d), Err(error));
            assert_eq!(tree.proxy(id).unwrap().tight_aabb, area(0.1));
            assert_eq!(tree.proxy(id).unwrap().fat_aabb, fat);
            assert!(tree.pending.is_empty());
        }
        assert_eq!(tree.try_update_proxy(id, area(2.), Vec3::ZERO), Ok(true));
        assert_eq!(tree.pending, [id]);
        let large = area(f32::MAX);
        assert_eq!(
            tree.try_update_proxy(id, large, Vec3::splat(f32::MAX)),
            Ok(true)
        );
        assert_eq!(tree.proxy(id).unwrap().fat_aabb, large);
        tree.remove_proxy(id);
        assert_eq!(
            tree.try_update_proxy(id, area(3.), Vec3::ZERO),
            Err(PhysicsError::InvalidHandle)
        );
    }

    #[test]
    fn checked_mount_rejects_dynamic_but_legacy_chunk_still_rebases() {
        let mut tree = DynamicBvh4_3d::default();
        tree.insert_proxy(area(2.), Vec3::ZERO, CollisionFilter::ALL, 5, 7)
            .unwrap();
        tree.commit_updates(1.);
        let origin = DVec3::new(1.0e11, 0., 0.);
        let dynamic = StaticChunkBvh4_3d {
            origin,
            tree: tree.snapshot(),
        };
        assert!(!dynamic.is_static_blas());
        assert_eq!(
            StaticChunkBvh4_3d::try_from_tree(origin, tree.snapshot()).unwrap_err(),
            PhysicsError::InvalidHandle
        );
        let sah = Arc::new(Bvh4Tree3d::build_sah(tree.front.leaves().to_vec()));
        let chunk = StaticChunkBvh4_3d::try_from_tree(origin, sah).unwrap();
        assert!(chunk.is_static_blas());
        let cast = |chunk: &StaticChunkBvh4_3d| {
            chunk.cast_ray_f64_rebased(
                DVec3::new(0., 0.5, 0.5),
                Vec3::X,
                2.0e11,
                CollisionFilter::ALL,
                SimdMode::Auto,
                |_, _, t, _| Some(t),
            )
        };
        assert_eq!(cast(&dynamic), cast(&chunk));
        assert_eq!(cast(&dynamic).unwrap().t, 1.0e11 + 2.);
    }

    #[test]
    fn closest_visits_equal_entries_and_prunes_farther_leaves() {
        let mut tree = DynamicBvh4_3d::default();
        for i in (0..64).rev() {
            tree.insert_proxy(
                area((i / 2) as f32 * 2.),
                Vec3::ZERO,
                CollisionFilter::ALL,
                i,
                u64::from(i),
            )
            .unwrap();
        }
        tree.commit_updates(1.);
        let snapshot = tree.snapshot();
        let ray = Ray3d {
            origin: Vec3::new(-21., 0.5, 0.5),
            dir: Vec3::X * 7.,
            max_t: 20.,
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let mut visits = Vec::new();
            tree.visit_ray_closest(ray, CollisionFilter::ALL, mode, |id| {
                assert_eq!(Arc::strong_count(&snapshot), 2);
                visits.push(id);
                Some(3.)
            });
            visits.sort_unstable();
            assert_eq!(visits, [0, 1]);
        }
    }
    #[test]
    fn ray_crossing_opposite_extremes_has_finite_entry() {
        let mut tree = DynamicBvh4_3d::default();
        tree.insert_proxy(area(2.0e38), Vec3::ZERO, CollisionFilter::ALL, 1, 1)
            .unwrap();
        tree.commit_updates(1.);
        let ray = Ray3d {
            origin: Vec3::new(-2.0e38, 0.5, 0.5),
            dir: Vec3::new(2.0e38, 0., 0.),
            max_t: 3.,
        };
        let hit = tree
            .front
            .cast_ray(ray, CollisionFilter::ALL, SimdMode::Auto, |_, t, _| Some(t));
        assert_eq!(hit.map(|h| h.t), Some(2.));
    }
    #[test]
    fn sparse_churn_preserves_leaf_map_filters_and_snapshots() {
        let mut tree = DynamicBvh4_3d::default();
        let mut ids = Vec::new();
        for i in 0..128 {
            ids.push(
                tree.insert_proxy(
                    area(i as f32),
                    Vec3::ZERO,
                    CollisionFilter::ALL,
                    i,
                    i as u64,
                )
                .unwrap(),
            );
        }
        tree.commit_sparse_updates();
        for step in 0..30 {
            for i in 0..8 {
                assert!(tree.remove_proxy(ids[(step * 7 + i) % 128]));
            }
            tree.commit_sparse_updates();
            assert_eq!(tree.snapshot().leaf_count(), 120);
            // The first deletion batch relocates all-open leaves by swap removal.
            let Storage::Dynamic(t) = &tree.front.storage else {
                panic!()
            };
            assert_eq!(check_filters(t, 0), tree.front.root_filter());
            for i in 0..8 {
                let k = (step * 7 + i) % 128;
                ids[k] = tree
                    .insert_proxy(
                        area(-(k as f32)),
                        Vec3::ZERO,
                        CollisionFilter::new(2, 4),
                        k as u32,
                        k as u64,
                    )
                    .unwrap();
            }
            tree.commit_sparse_updates();
            let snap = tree.snapshot();
            for &id in &ids {
                let p = tree.proxy(id).unwrap();
                assert_eq!(snap.leaves()[p.leaf].leaf_id, p.leaf_id);
                assert_eq!(tree.proxy_for_leaf(p.leaf), Some(id));
            }
            let rebuilt = Bvh4Tree3d::build_sah(snap.leaves().to_vec());
            assert_eq!(snap.root_bounds(), rebuilt.root_bounds());
            assert_eq!(snap.root_filter(), rebuilt.root_filter());
            for filter in [
                CollisionFilter::ALL,
                CollisionFilter::new(4, 2),
                CollisionFilter::new(1, 1),
            ] {
                let query = |tree: &Bvh4Tree3d| {
                    let mut out = Vec::new();
                    tree.query_aabb(area(-(step as f32)), filter, SimdMode::Auto, &mut out);
                    out.sort_unstable();
                    out
                };
                assert_eq!(query(&snap), query(&rebuilt));
            }
        }
        assert_eq!(tree.rebuild_count(), 1);
        let pinned = tree.snapshot();
        tree.remove_proxy(ids[0]);
        tree.commit_sparse_updates();
        assert_eq!(pinned.leaf_count(), 128);
        assert_eq!(tree.snapshot().leaf_count(), 127);
    }
    #[test]
    fn sparse_escape_and_rebuild_match_brute_force() {
        let mut tree = DynamicBvh4_3d::new(0.2);
        let mut ids = Vec::new();
        for i in 0..100 {
            let filter = CollisionFilter::new(1 << (i % 3), if i % 5 == 0 { 1 } else { 7 });
            ids.push(
                tree.insert_proxy(area(i as f32 * 0.6), Vec3::ZERO, filter, 100 - i, i as u64)
                    .unwrap(),
            );
        }
        tree.commit_updates(0.35);
        let first = tree.snapshot();
        let old_nodes = first.nodes().to_vec();
        let mut pairs = Vec::new();
        for frame in 0..20 {
            let n = if frame % 5 == 0 { 60 } else { 7 };
            for i in 0..n {
                let id = ids[(frame + 7 * i) % 100];
                let tight = area(((frame * 17 + i * 13) % 100) as f32 * 0.45);
                tree.try_update_proxy(id, tight, Vec3::new(-0.4, 0., 0.))
                    .unwrap();
                assert!(!tree.try_update_proxy(id, tight, Vec3::ZERO).unwrap());
            }
            tree.commit_updates(0.35);
            let snap = tree.snapshot();
            let mut expected = Vec::new();
            for &id in tree.moved_proxies() {
                let a = tree.proxy(id).unwrap();
                assert_eq!(
                    tree.proxy_for_leaf(tree.leaf_for_proxy(id).unwrap()),
                    Some(id)
                );
                for &other in &ids {
                    let b = tree.proxy(other).unwrap();
                    if id != other
                        && a.filter.matches(b.filter)
                        && a.fat_aabb.intersects(b.fat_aabb)
                    {
                        expected.push((a.leaf_id.min(b.leaf_id), a.leaf_id.max(b.leaf_id)));
                    }
                }
            }
            expected.sort_unstable();
            expected.dedup();
            for mode in [SimdMode::Scalar4, SimdMode::Auto] {
                tree.query_moved_self_pairs(mode, &mut pairs);
                assert_eq!(pairs, expected);
            }
            let rebuilt = Bvh4Tree3d::build_sah(snap.leaves().to_vec());
            assert_eq!(snap.root_bounds(), rebuilt.root_bounds());
            let ray = Ray3d {
                origin: Vec3::new(-1., 0.5, 0.5),
                dir: Vec3::X,
                max_t: 100.,
            };
            let cast = |t: &Bvh4Tree3d| {
                t.cast_ray(ray, CollisionFilter::ALL, SimdMode::Auto, |_, t, _| Some(t))
            };
            assert_eq!(cast(&snap), cast(&rebuilt));
        }
        assert_eq!(first.nodes(), old_nodes);
        assert!(tree.remove_proxy(ids[0]));
        assert!(!tree.remove_proxy(ids[0]));
        assert_eq!(tree.active_index(ids[99]), Some(0));
        let mut saved = DynamicBvh4_3d::default();
        tree.copy_into(&mut saved);
        tree.commit_updates(0.35);
        saved.commit_updates(0.35);
        assert_eq!(tree.snapshot().leaf_count(), 99);
        assert_eq!(tree.snapshot().leaves(), saved.snapshot().leaves());
        assert!(tree.moved_proxies().is_empty());
    }
    #[test]
    fn fifty_thousand_sleepers_only_two_hundred_query_seeds() {
        let mut tree = DynamicBvh4_3d::new(0.1);
        for i in 0..50200 {
            tree.insert_proxy(
                area(i as f32 * 4.),
                Vec3::ZERO,
                CollisionFilter::ALL,
                i,
                i as u64,
            )
            .unwrap();
        }
        tree.commit_updates(0.35);
        let spare = Arc::as_ptr(tree.back.as_ref().unwrap());
        let sleeping = tree.snapshot();
        let captured = tree.snapshot();
        assert!(Arc::ptr_eq(&sleeping, &captured));
        assert_eq!(Arc::strong_count(&sleeping), 3);
        for i in 0..200 {
            let id = DynamicProxyId(50000 + i);
            assert!(
                tree.try_update_proxy(id, area(i as f32 * 4.), Vec3::ZERO)
                    .unwrap()
            );
        }
        tree.commit_updates(0.35);
        assert_eq!(Arc::as_ptr(&tree.front), spare);
        assert_eq!(tree.moved_proxies().len(), 200);
        assert_eq!(tree.moved_leaves.len(), 200);
        let mut out = Vec::new();
        tree.query_moved_self_pairs(SimdMode::Auto, &mut out);
        assert_eq!(out, (0..200).map(|i| (i, i + 50000)).collect::<Vec<_>>());
        tree.query_moved_vs_tree(&sleeping, SimdMode::Auto, &mut out);
        assert_eq!(out, (0..200).map(|i| (i + 50000, i)).collect::<Vec<_>>());
        tree.commit_updates(0.35);
        tree.query_moved_self_pairs(SimdMode::Auto, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn static_chunk_remains_a_cross_query_target() {
        let chunk = StaticChunkBvh4_3d::prepare(
            DVec3::new(100_000_000.0, 0.0, 0.0),
            alloc::vec![Bvh4Leaf3d {
                leaf_id: 3,
                tie_key: 1,
                bounds: area(2.),
                filter: CollisionFilter::ALL
            }],
        );
        let hit = chunk
            .cast_ray_f64_rebased(
                DVec3::new(99_950_000.0, 0.0, 0.0),
                Vec3::X,
                60_000.0,
                CollisionFilter::ALL,
                SimdMode::Auto,
                |_, _, t, _| Some(t),
            )
            .unwrap();
        assert!(crate::math::abs_f64(hit.t - 50_002.0) < 1.0e-4);
        let mut tree = DynamicBvh4_3d::new(0.1);
        tree.insert_proxy(area(2.), Vec3::ZERO, CollisionFilter::ALL, 7, 1)
            .unwrap();
        tree.commit_updates(0.35);
        let mut out = Vec::new();
        tree.query_moved_vs_tree(&chunk.tree, SimdMode::Auto, &mut out);
        assert_eq!(out, [(7, 3)]);
    }

    #[test]
    fn containment_and_reused_slots_preserve_published_metadata() {
        let mut tree = DynamicBvh4_3d::new(0.25);
        let id = tree
            .insert_proxy(area(1.), Vec3::X, CollisionFilter::ALL, 5, 5)
            .unwrap();
        tree.commit_updates(0.35);
        let snapshot = tree.snapshot();
        let fat = tree.proxy(id).unwrap().fat_aabb;
        assert!(!tree.try_update_proxy(id, area(2.), Vec3::X).unwrap());
        assert_eq!(tree.proxy(id).unwrap().tight_aabb, area(2.));
        assert_eq!(tree.proxy(id).unwrap().fat_aabb, fat);
        assert_eq!(
            tree.try_update_proxy(id, area(f32::NAN), Vec3::ZERO),
            Err(PhysicsError::NonFinite)
        );
        tree.commit_updates(0.35);
        assert!(Arc::ptr_eq(&snapshot, &tree.snapshot()));
        assert!(tree.moved_proxies().is_empty());
        tree.remove_proxy(id);
        let replacement = tree
            .insert_proxy(area(7.), Vec3::ZERO, CollisionFilter::ALL, 9, 9)
            .unwrap();
        assert_eq!(replacement, id);
        assert_eq!(tree.proxy_for_leaf(0), None);
        tree.commit_updates(0.35);
        assert_eq!(snapshot.leaves()[0].leaf_id, 5);
        assert_eq!(tree.snapshot().leaves()[0].leaf_id, 9);
    }

    #[test]
    fn aabb_sweep_closest_prunes_farther_layers_and_respects_zero_filter_leaves() {
        let mut tree = DynamicBvh4_3d::default();
        // 4 stacked layers along Y at y = 0, -4, -8, -12, plus a zero-mask leaf above at y = 4.
        tree.insert_proxy(
            Aabb3::new(Vec3::new(-0.5, 3.5, -0.5), Vec3::new(0.5, 4.5, 0.5)),
            Vec3::ZERO,
            CollisionFilter::new(1, 0),
            999,
            0,
        )
        .unwrap();
        for layer in 0..4u32 {
            let y = -(layer as f32) * 4.0;
            for x in 0..8u32 {
                let cx = (x as f32) * 2.0;
                let id = layer * 100 + x;
                tree.insert_proxy(
                    Aabb3::new(
                        Vec3::new(cx - 0.5, y - 0.5, -0.5),
                        Vec3::new(cx + 0.5, y + 0.5, 0.5),
                    ),
                    Vec3::ZERO,
                    CollisionFilter::new(1, 3),
                    id,
                    u64::from(id),
                )
                .unwrap();
            }
        }
        tree.commit_updates(1.0);

        let qbox = Aabb3::new(Vec3::new(-0.2, 5.5, -0.2), Vec3::new(0.2, 6.5, 0.2));
        let dir = Vec3::new(0.0, -20.0, 0.0);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let mut visited = Vec::new();
            tree.visit_aabb_sweep_closest(qbox, dir, 1.0, CollisionFilter::ALL, mode, |id| {
                visited.push(id);
                // Top valid layer is id == 0 at y = 0.5 -> entry t = (5.5 - 0.5) / 20.0 = 0.25.
                (id == 0).then_some(0.25)
            });
            assert!(
                visited.contains(&0),
                "must visit top layer box: {visited:?}"
            );
            assert!(
                !visited.contains(&999),
                "zero-filter leaf must be rejected: {visited:?}"
            );
            assert!(
                !visited.contains(&200) && !visited.contains(&300),
                "deep layers must be pruned after top hit: {visited:?}"
            );
        }
    }
    #[test]
    fn tiny_nonzero_direction_crosses_slab() {
        let bounds = Aabb3::new(Vec3::new(0.5, -1.0, -1.0), Vec3::new(1.5, 1.0, 1.0));
        let mut dynamic = DynamicBvh4_3d::default();
        dynamic
            .insert_proxy(bounds, Vec3::ZERO, CollisionFilter::ALL, 17, 0)
            .unwrap();
        dynamic.commit_sparse_updates();
        let tree = &dynamic.front;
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
    fn proxy_contains_and_contained_tight_update() {
        let mut tree = DynamicBvh4_3d::new(0.25);
        let b0 = Aabb3::new(Vec3::ZERO, Vec3::ONE);
        let id = tree
            .insert_proxy(b0, Vec3::ZERO, CollisionFilter::ALL, 3, 3)
            .unwrap();
        tree.commit_updates(1.0);
        let inside = Aabb3::new(Vec3::splat(0.1), Vec3::splat(1.1));
        assert!(tree.proxy_contains(id, inside));
        assert!(tree.try_update_proxy_tight_contained(id, inside));
        assert_eq!(tree.proxy(id).unwrap().tight_aabb, inside);
        let escaped = Aabb3::new(Vec3::splat(0.5), Vec3::splat(1.5));
        assert!(!tree.proxy_contains(id, escaped));
        assert!(!tree.try_update_proxy_tight_contained(id, escaped));
        assert_eq!(tree.try_update_proxy(id, escaped, Vec3::ZERO), Ok(true));
        assert_eq!(tree.proxy(id).unwrap().tight_aabb, escaped);
    }
}
