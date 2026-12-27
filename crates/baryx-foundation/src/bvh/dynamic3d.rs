//! Incremental fat bounds with immutable Mode-A publication (ADR-0005).
#![warn(missing_docs)]
use super::tree3d::TRAVERSAL_STACK_CAP;
use super::{
    ALL_FILTERS_OPEN_BIT, Bvh4BuildScratch3d, Bvh4Leaf3d, Bvh4Node3d, CHILD_INDEX_MASK,
    CollisionFilter, EMPTY_SLOT, IS_LEAF_BIT, Ray3d, RayHit3d, tree3d::Bvh4Tree3d as SahTree,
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
/// Dynamic publications retain its DFS layout and support sparse ancestor refits.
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

    // Update bounds and both halves of the bilateral filter along one path.
    fn change_child(
        &mut self,
        links: &Topology,
        mut parent: Parent,
        mut child: u32,
        mut area: Aabb3,
        mut filter: CollisionFilter,
    ) {
        loop {
            self.write_child(parent, child, area, filter);
            let i = parent.node as usize;
            let n = &self.nodes[i];
            area = Aabb3::EMPTY;
            filter = CollisionFilter::NONE;
            for (j, &id) in n.child_id.iter().enumerate() {
                if id == EMPTY_SLOT {
                    continue;
                }
                area = area.union(bounds(n, j));
                filter.memberships |= n.memberships[j];
                filter.filters |= self.filters[i][j];
            }
            if i == 0 {
                self.bounds = area;
                self.filter = filter;
                break;
            }
            parent = links.node_parent[i];
            child = self.nodes[parent.node as usize].child_id[parent.slot as usize];
        }
    }
    fn stage_leaf(&mut self, leaf: usize, area: Aabb3, links: &Topology, dirty: &mut [u64]) {
        let record = &mut self.leaves[leaf];
        if record.bounds == area {
            return;
        }
        record.bounds = area;
        let filter = record.filter;
        let parent = links.leaf_parent[leaf];
        self.write_child(parent, IS_LEAF_BIT | leaf as u32, area, filter);
        dirty[parent.node as usize / 64] |= 1 << (parent.node % 64);
    }

    fn refit_ancestors(&mut self, links: &Topology, dirty: &mut [u64]) {
        // A parent may share a word with its child. Re-read the word after propagation.
        for word in (0..dirty.len()).rev() {
            while dirty[word] != 0 {
                let bit = 63 - dirty[word].leading_zeros();
                dirty[word] &= !(1 << bit);
                let i = word * 64 + bit as usize;
                let node = &self.nodes[i];
                let mut area = Aabb3::EMPTY;
                let mut filter = CollisionFilter::NONE;
                for (slot, &child) in node.child_id.iter().enumerate() {
                    if child != EMPTY_SLOT {
                        area = area.union(bounds(node, slot));
                        filter.memberships |= node.memberships[slot];
                        filter.filters |= self.filters[i][slot];
                    }
                }
                if i == 0 {
                    self.bounds = area;
                    self.filter = filter;
                    continue;
                }
                let parent = links.node_parent[i];
                let (p, k) = (parent.node as usize, parent.slot as usize);
                debug_assert!(p < i);
                if bounds(&self.nodes[p], k) != area
                    || self.nodes[p].memberships[k] != filter.memberships
                    || self.filters[p][k] != filter.filters
                {
                    self.write_child(parent, i as u32, area, filter);
                    dirty[p / 64] |= 1 << (p % 64);
                }
            }
        }
    }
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
        // Bounded SAH depth (<= 12) needs at most 3 pending siblings per level.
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
        // Same bounded depth as the SAH builder. Refit never changes connectivity.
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
    /// DFS node data.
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
/// Manager-local proxy slot. Invalid after removal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DynamicProxyId(pub u32);
/// Persistent fat bounds and user metadata for an active proxy.
#[derive(Clone, Copy, Debug)]
pub struct DynamicProxy3d {
    /// Latest validated tight bounds.
    pub tight_aabb: Aabb3,
    /// Conservative swept bounds at last insertion or escape.
    pub fat_aabb: Aabb3,
    /// Bilateral layer mask.
    pub filter: CollisionFilter,
    /// Caller-owned shape slot, unique within the tree.
    pub leaf_id: u32,
    /// Stable ray tie key.
    pub tie_key: u64,
    /// Queued for the next publication.
    pub moved: bool,
    active: usize,
    leaf: usize,
}
#[derive(Clone, Copy, Debug, Default)]
struct Parent {
    node: u32,
    slot: u8,
}
#[derive(Clone, Debug, Default)]
struct Topology {
    node_parent: Vec<Parent>,
    leaf_parent: Vec<Parent>,
    leaf_proxy: Vec<DynamicProxyId>,
}
#[derive(Clone, Debug, Default)]
struct Build {
    scratch: Bvh4BuildScratch3d,
    tree: SahTree,
    input: Vec<Bvh4Leaf3d>,
    filters: Vec<u32>,
}

/// Persistent proxy manager. Mutations affect the next commit only. Readers hold an Arc
/// to the last publication, including its leaf metadata, independently of live slot reuse.
#[derive(Clone, Debug, Default)]
pub struct DynamicBvh4_3d {
    margin: f32,
    proxies: Vec<Option<DynamicProxy3d>>,
    active: Vec<DynamicProxyId>,
    free: Vec<DynamicProxyId>,
    pending: Vec<DynamicProxyId>,
    moved: Vec<DynamicProxyId>,
    moved_leaves: Vec<usize>,
    topology_dirty: bool,
    removed: Vec<usize>,
    vacant: Vec<Parent>,
    rebuilds: u64,
    quality_cost: f64,
    dirty_paths: usize,
    links: Topology,
    build: Build,
    front: Arc<Bvh4Tree3d>,
    // The idle buffer trails the front by exactly one dirty path list. Neither is modified
    // while a reader holds it. A rollback invalidates this optional acceleration cache.
    back: Option<Arc<Bvh4Tree3d>>,
    back_dirty: Vec<usize>,
    // One bit per internal node. Draining in reverse DFS order clears the scratch.
    dirty_nodes: Vec<u64>,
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

fn fatten(tight: Aabb3, d: Vec3, margin: f32) -> Aabb3 {
    let pad = Vec3::splat(margin);
    let fat = Aabb3::new(
        tight.min - pad + d.min(Vec3::ZERO),
        tight.max + pad + d.max(Vec3::ZERO),
    );
    if fat.min.is_finite() && fat.max.is_finite() {
        fat
    } else {
        tight
    }
}
impl DynamicBvh4_3d {
    /// Creates an empty manager. Negative or nonfinite margins are treated as zero.
    pub fn new(margin: f32) -> Self {
        Self {
            margin: if margin.is_finite() && margin > 0.0 {
                margin
            } else {
                0.0
            },
            ..Self::default()
        }
    }
    /// Borrow the last publication without retaining an independent snapshot.
    pub fn committed(&self) -> &Bvh4Tree3d {
        &self.front
    }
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
    /// Immutable Mode-A capture in O(1).
    pub fn snapshot(&self) -> Arc<Bvh4Tree3d> {
        self.front.clone()
    }
    /// Returns the current live proxy, including uncommitted changes.
    pub fn proxy(&self, id: DynamicProxyId) -> Option<&DynamicProxy3d> {
        self.proxies.get(id.0 as usize)?.as_ref()
    }
    /// Returns the proxy at a dense active index.
    pub fn active_proxy(&self, index: usize) -> Option<DynamicProxyId> {
        self.active.get(index).copied()
    }
    /// Dense index for a live proxy.
    pub fn active_index(&self, id: DynamicProxyId) -> Option<usize> {
        Some(self.proxy(id)?.active)
    }
    /// Proxy at a DFS leaf in the last publication.
    pub fn proxy_for_leaf(&self, index: usize) -> Option<DynamicProxyId> {
        let id = *self.links.leaf_proxy.get(index)?;
        (self.leaf_for_proxy(id) == Some(index)).then_some(id)
    }
    /// Published DFS leaf for a live proxy, if it was already committed.
    pub fn leaf_for_proxy(&self, id: DynamicProxyId) -> Option<usize> {
        let slot = self.proxy(id)?.leaf;
        (slot != usize::MAX).then_some(slot)
    }
    /// Inserts a new shape and queues it for pair discovery. Shape IDs must be unique.
    pub fn insert_proxy(
        &mut self,
        tight_aabb: Aabb3,
        displacement: Vec3,
        filter: CollisionFilter,
        leaf_id: u32,
        tie_key: u64,
    ) -> Result<DynamicProxyId, PhysicsError> {
        if self.active.len() >= (CHILD_INDEX_MASK / 2) as usize {
            return Err(PhysicsError::CapacityExceeded);
        }
        if !tight_aabb.min.is_finite() || !tight_aabb.max.is_finite() || !displacement.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !tight_aabb.intersects(tight_aabb) {
            return Err(PhysicsError::DegenerateShape);
        }
        let fat_aabb = fatten(tight_aabb, displacement, self.margin);
        let id = self.free.pop().unwrap_or_else(|| {
            let id = DynamicProxyId(self.proxies.len() as u32);
            self.proxies.push(None);
            id
        });
        self.proxies[id.0 as usize] = Some(DynamicProxy3d {
            tight_aabb,
            fat_aabb,
            filter,
            leaf_id,
            tie_key,
            moved: true,
            active: self.active.len(),
            leaf: usize::MAX,
        });
        self.active.push(id);
        self.pending.push(id);
        // Pre-reserve per-frame dirty/moved queues during topology insertion so steady-state
        // `refit_pending()` never triggers a late Vec realloc when all active proxies move together.
        let need = self.active.len();
        if self.back_dirty.capacity() < need {
            self.back_dirty
                .reserve(need.saturating_sub(self.back_dirty.len()));
        }
        if self.moved.capacity() < need {
            self.moved.reserve(need.saturating_sub(self.moved.len()));
        }
        if self.moved_leaves.capacity() < need {
            self.moved_leaves
                .reserve(need.saturating_sub(self.moved_leaves.len()));
        }
        self.topology_dirty = true;
        Ok(id)
    }
    /// Unlinks in O(1) and repairs the reverse active index after swap removal.
    pub fn remove_proxy(&mut self, id: DynamicProxyId) -> bool {
        let Some(p) = self.proxies.get_mut(id.0 as usize).and_then(Option::take) else {
            return false;
        };
        if p.leaf != usize::MAX {
            self.removed.push(p.leaf);
        }
        self.active.swap_remove(p.active);
        if let Some(moved) = self.active.get(p.active)
            && let Some(proxy) = &mut self.proxies[moved.0 as usize]
        {
            proxy.active = p.active;
        }
        self.free.push(id);
        self.topology_dirty = true;
        true
    }

    /// Reports whether `id` exists and its current fat bounds already enclose `tight`.
    #[inline]
    pub fn proxy_contains(&self, id: DynamicProxyId, tight: Aabb3) -> bool {
        self.proxy(id)
            .is_some_and(|p| contains_aabb(p.fat_aabb, tight))
    }

    /// Updates `tight_aabb` in place when `id` is live and `fat_aabb` already encloses `tight`.
    /// Returns `true` if updated without escaping, or `false` if a full `try_update_proxy` is needed.
    #[inline]
    pub fn try_update_proxy_tight_contained(&mut self, id: DynamicProxyId, tight: Aabb3) -> bool {
        let Some(p) = self.proxies.get_mut(id.0 as usize).and_then(Option::as_mut) else {
            return false;
        };
        if contains_aabb(p.fat_aabb, tight) {
            p.tight_aabb = tight;
            true
        } else {
            false
        }
    }

    /// Reports escape (true) or containment (false). Errors leave the proxy and queue intact.
    pub fn try_update_proxy(
        &mut self,
        id: DynamicProxyId,
        tight: Aabb3,
        displacement: Vec3,
    ) -> Result<bool, PhysicsError> {
        let p = self
            .proxies
            .get_mut(id.0 as usize)
            .and_then(Option::as_mut)
            .ok_or(PhysicsError::InvalidHandle)?;
        if !tight.min.is_finite() || !tight.max.is_finite() || !displacement.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !tight.intersects(tight) {
            return Err(PhysicsError::DegenerateShape);
        }
        if contains_aabb(p.fat_aabb, tight) {
            p.tight_aabb = tight;
            return Ok(false);
        }
        let fat = fatten(tight, displacement, self.margin);
        p.tight_aabb = tight;
        p.fat_aabb = fat;
        if !p.moved {
            self.pending.push(id);
            p.moved = true;
        }
        Ok(true)
    }
    /// Queue a contained edit for pair rediscovery without changing tree topology.
    pub fn mark_proxy_moved(&mut self, id: DynamicProxyId) -> Result<(), PhysicsError> {
        let p = self
            .proxies
            .get_mut(id.0 as usize)
            .and_then(Option::as_mut)
            .ok_or(PhysicsError::InvalidHandle)?;
        if !p.moved {
            p.moved = true;
            self.pending.push(id);
        }
        Ok(())
    }
    /// Flush bounds for a cold query while retaining the moved set for publication.
    pub fn flush_sparse_bounds(&mut self) {
        if self.pending.is_empty() && !self.topology_dirty {
            return;
        }
        self.commit_sparse_updates();
        for &id in &self.moved {
            if let Some(p) = &mut self.proxies[id.0 as usize] {
                p.moved = true;
                self.pending.push(id);
            }
        }
    }
    /// Number of full SAH builds, excluding sparse path updates.
    pub fn rebuild_count(&self) -> u64 {
        self.rebuilds
    }
    fn rebuild(&mut self) {
        self.rebuilds = self.rebuilds.wrapping_add(1);
        self.vacant.clear();
        let b = &mut self.build;
        b.input.clear();
        for &id in &self.active {
            if let Some(p) = self.proxies[id.0 as usize] {
                // Carry the proxy through the SAH permutation without a reverse hash lookup.
                b.input.push(Bvh4Leaf3d {
                    bounds: p.fat_aabb,
                    filter: p.filter,
                    tie_key: p.tie_key,
                    leaf_id: id.0,
                });
            }
        }
        b.tree.rebuild_sah_with_scratch(&b.input, &mut b.scratch);
        let Storage::Dynamic(t) = Self::writable_tree(&mut self.front) else {
            return;
        };
        t.nodes.clear();
        t.nodes.resize(b.tree.nodes().len(), Bvh4Node3d::EMPTY);
        t.bounds = b.tree.root_bounds();
        t.filter = b.tree.root_filter();
        t.leaves.clear();
        self.links.leaf_proxy.clear();
        for (i, &leaf) in b.tree.leaves().iter().enumerate() {
            if let Some(p) = &mut self.proxies[leaf.leaf_id as usize] {
                p.leaf = i;
                self.links.leaf_proxy.push(DynamicProxyId(leaf.leaf_id));
                t.leaves.push(Bvh4Leaf3d {
                    leaf_id: p.leaf_id,
                    ..leaf
                });
            }
        }
        self.links
            .leaf_parent
            .resize(t.leaves.len(), Parent::default());
        self.links
            .node_parent
            .resize(t.nodes.len(), Parent::default());
        t.filters.clear();
        t.filters.resize(t.nodes.len(), [0; 4]);
        b.filters.resize(t.nodes.len(), 0);
        // DFS children have larger indices. Recover the cold filter union bottom up once.
        for (i, node) in b.tree.nodes().iter().enumerate().rev() {
            let mut union = 0;
            for (slot, &child) in node.child_id.iter().enumerate() {
                if child == EMPTY_SLOT {
                    continue;
                }
                let idx = (child & CHILD_INDEX_MASK) as usize;
                let parent = Parent {
                    node: i as u32,
                    slot: slot as u8,
                };
                let mask = if child & IS_LEAF_BIT != 0 {
                    self.links.leaf_parent[idx] = parent;
                    t.leaves[idx].filter.filters
                } else {
                    debug_assert!(idx > i, "internal links must follow DFS allocation order");
                    self.links.node_parent[idx] = parent;
                    b.filters[idx]
                };
                t.write_child(
                    parent,
                    child,
                    bounds(node, slot),
                    CollisionFilter::new(node.memberships[slot], mask),
                );
                union |= mask;
            }
            b.filters[i] = union;
        }
        let Storage::Dynamic(other) =
            Self::writable_tree(self.back.get_or_insert_with(Arc::default))
        else {
            return;
        };
        other.bounds = t.bounds;
        other.filter = t.filter;
        other.nodes.clone_from(&t.nodes);
        other.leaves.clone_from(&t.leaves);
        other.filters.clone_from(&t.filters);
        self.back_dirty.clear();
        if self.back_dirty.capacity() < self.active.len() {
            self.back_dirty.reserve(self.active.len());
        }
        self.dirty_nodes.resize(t.nodes.len().div_ceil(64), 0);
        self.quality_cost = tree_cost(&self.front);
        self.dirty_paths = 0;
        debug_assert!(tree_depth(&self.front) <= 20);
    }
    fn writable_tree(buffer: &mut Arc<Bvh4Tree3d>) -> &mut Storage {
        if Arc::get_mut(buffer).is_none() || !matches!(buffer.storage, Storage::Dynamic(_)) {
            *buffer = Arc::new(Bvh4Tree3d {
                storage: Storage::Dynamic(RefitTree::default()),
            });
        }
        &mut Arc::make_mut(buffer).storage
    }
    fn refit_pending(&mut self) {
        let back = self
            .back
            .get_or_insert_with(|| Arc::new((*self.front).clone()));
        // A reader retaining two or more generations can pin both buffers. Detach from the
        // newer publication in that case, avoiding a stale-path replay on the new copy.
        if Arc::get_mut(back).is_none() {
            *back = Arc::new((*self.front).clone());
            self.back_dirty.clear();
            if self.back_dirty.capacity() < self.active.len() {
                self.back_dirty.reserve(self.active.len());
            }
        }
        let Storage::Dynamic(t) = Self::writable_tree(back) else {
            return;
        };
        for slot in self.back_dirty.drain(..) {
            t.stage_leaf(
                slot,
                self.front.leaves()[slot].bounds,
                &self.links,
                &mut self.dirty_nodes,
            );
        }
        for id in &self.pending {
            if let Some(p) = self.proxies[id.0 as usize] {
                t.stage_leaf(p.leaf, p.fat_aabb, &self.links, &mut self.dirty_nodes);
                self.back_dirty.push(p.leaf);
            }
        }
        t.refit_ancestors(&self.links, &mut self.dirty_nodes);
        core::mem::swap(&mut self.front, back);
    }
    // Sparse edits reuse child slots in two unpinned buffers. A moved last
    // leaf retains its parent and only the dense index in the child changes.
    fn edit_sparse(&mut self) -> bool {
        let inserts = self
            .pending
            .iter()
            .filter(|id| self.proxies[id.0 as usize].is_some_and(|p| p.leaf == usize::MAX))
            .count();
        if inserts > self.vacant.len() + self.removed.len()
            || self.removed.len() + inserts > self.active.len() / 4
        {
            return false;
        }
        let Some(back) = self.back.as_mut().and_then(Arc::get_mut) else {
            return false;
        };
        let Some(front) = Arc::get_mut(&mut self.front) else {
            return false;
        };
        let (Storage::Dynamic(a), Storage::Dynamic(b)) = (&mut front.storage, &mut back.storage)
        else {
            return false;
        };
        for slot in self.back_dirty.drain(..) {
            b.refit(slot, a.leaves[slot].bounds, &self.links);
        }
        self.removed.sort_unstable();
        for slot in self.removed.drain(..).rev() {
            let parent = self.links.leaf_parent.swap_remove(slot);
            self.links.leaf_proxy.swap_remove(slot);
            self.vacant.push(parent);
            for t in [&mut *a, &mut *b] {
                t.leaves.swap_remove(slot);
                if let Some(p) = self.links.leaf_parent.get(slot) {
                    let leaf = t.leaves[slot];
                    t.write_child(*p, IS_LEAF_BIT | slot as u32, leaf.bounds, leaf.filter);
                }
                t.change_child(
                    &self.links,
                    parent,
                    EMPTY_SLOT,
                    Aabb3::EMPTY,
                    CollisionFilter::NONE,
                );
            }
            if let Some(id) = self.links.leaf_proxy.get(slot)
                && let Some(p) = &mut self.proxies[id.0 as usize]
            {
                p.leaf = slot;
            }
        }
        for &id in &self.pending {
            let Some(p) = &mut self.proxies[id.0 as usize] else {
                continue;
            };
            if p.leaf != usize::MAX {
                for t in [&mut *a, &mut *b] {
                    t.refit(p.leaf, p.fat_aabb, &self.links);
                }
                continue;
            }
            // Prefer a nearby empty lane over the last unrelated removal.
            let score = |parent: &Parent| {
                let node = &a.nodes[parent.node as usize];
                let mut merged = p.fat_aabb;
                for (slot, &child) in node.child_id.iter().enumerate() {
                    if child != EMPTY_SLOT {
                        merged = merged.union(bounds(node, slot));
                    }
                }
                surface_cost(merged)
            };
            if let Some((k, _)) = self
                .vacant
                .iter()
                .enumerate()
                .rev()
                .take(32)
                .min_by(|a, b| score(a.1).total_cmp(&score(b.1)))
            {
                let last = self.vacant.len() - 1;
                self.vacant.swap(k, last);
            }
            let Some(parent) = self.vacant.pop() else {
                return false;
            };
            p.leaf = self.links.leaf_proxy.len();
            self.links.leaf_proxy.push(id);
            self.links.leaf_parent.push(parent);
            for t in [&mut *a, &mut *b] {
                t.leaves.push(Bvh4Leaf3d {
                    leaf_id: p.leaf_id,
                    tie_key: p.tie_key,
                    filter: p.filter,
                    bounds: p.fat_aabb,
                });
                t.change_child(
                    &self.links,
                    parent,
                    IS_LEAF_BIT | p.leaf as u32,
                    p.fat_aabb,
                    p.filter,
                );
            }
        }
        true
    }
    /// Publish sparse insertions and removals in cold trees. Leaf indices
    /// are dense but may no longer be in DFS order. Pinned readers, growth
    /// beyond available slots and high churn fall back to a full build.
    pub fn commit_sparse_updates(&mut self) {
        self.commit(1., true);
    }
    /// Rebuilds on topology changes or high churn. Otherwise refits only dirty paths, detaching
    /// only when readers pin both buffers.
    pub fn commit_updates(&mut self, full_rebuild_fraction: f32) {
        self.commit(full_rebuild_fraction, false);
    }
    fn commit(&mut self, full_rebuild_fraction: f32, sparse: bool) {
        self.pending.sort_unstable();
        self.pending.dedup();
        self.pending
            .retain(|id| self.proxies[id.0 as usize].is_some());
        let threshold =
            crate::math::clamp_f32(full_rebuild_fraction, 0.0, 1.0) * self.active.len() as f32;
        if self.topology_dirty || self.pending.len() as f32 > threshold {
            if !sparse || !self.edit_sparse() {
                self.rebuild();
            }
            self.removed.clear();
        } else if !self.pending.is_empty() {
            self.refit_pending();
        }
        // Refits and vacant-slot replacement never change internal links or
        // height. Amortize the quality scan over a batch of dirty paths.
        self.dirty_paths = self.dirty_paths.saturating_add(self.pending.len());
        if self.active.len() >= 32 && self.dirty_paths >= self.active.len().div_ceil(2) {
            self.dirty_paths = 0;
            // The deepest traversal has a 64-slot stack with at most
            // three siblings per level. Refit preserves the whole topology.
            if tree_depth(&self.front) > 20 || tree_cost(&self.front) > self.quality_cost * 4. {
                self.rebuild();
            }
        }
        self.topology_dirty = false;
        self.moved_leaves.clear();
        self.moved.clear();
        for id in self.pending.drain(..) {
            if let Some(p) = &mut self.proxies[id.0 as usize] {
                p.moved = false;
                self.moved.push(id);
                self.moved_leaves.push(p.leaf);
            }
        }
    }
    /// Unique dirty proxy slots at the last commit, sorted by slot.
    pub fn moved_proxies(&self) -> &[DynamicProxyId] {
        &self.moved
    }
    /// Replaces output with canonical sorted pairs involving at least one moved leaf.
    pub fn query_moved_self_pairs(&self, mode: SimdMode, out: &mut Vec<(u32, u32)>) {
        self.query(&self.front, mode, true, out);
    }
    /// Replaces output with sorted pairs (moved shape, other shape), preserving tree order.
    pub fn query_moved_vs_tree(
        &self,
        other: &Bvh4Tree3d,
        mode: SimdMode,
        out: &mut Vec<(u32, u32)>,
    ) {
        self.query(other, mode, false, out);
    }
    fn query(&self, other: &Bvh4Tree3d, mode: SimdMode, same: bool, out: &mut Vec<(u32, u32)>) {
        out.clear();
        for &slot in &self.moved_leaves {
            let leaf = &self.front.leaves()[slot];
            let a = leaf.leaf_id;
            other.query_aabb_with(leaf.bounds, leaf.filter, mode, |b| {
                if !same {
                    out.push((a, b));
                } else if a != b {
                    out.push((a.min(b), a.max(b)));
                }
            });
        }
        out.sort_unstable();
        out.dedup();
    }
    /// Shares the published tree and copies mutable metadata into prewarmed rollback buffers.
    pub fn copy_into(&self, dst: &mut Self) {
        dst.removed.clone_from(&self.removed);
        dst.vacant.clone_from(&self.vacant);
        dst.rebuilds = self.rebuilds;
        dst.margin = self.margin;
        dst.quality_cost = self.quality_cost;
        dst.dirty_paths = self.dirty_paths;
        dst.topology_dirty = self.topology_dirty;
        dst.front.clone_from(&self.front);
        dst.back = None;
        dst.back_dirty.clear();
        dst.dirty_nodes.clone_from(&self.dirty_nodes);
        dst.proxies.clone_from(&self.proxies);
        dst.free.clone_from(&self.free);
        dst.active.clone_from(&self.active);
        dst.pending.clone_from(&self.pending);
        dst.moved.clone_from(&self.moved);
        dst.moved_leaves.clone_from(&self.moved_leaves);
        dst.links.node_parent.clone_from(&self.links.node_parent);
        dst.links.leaf_parent.clone_from(&self.links.leaf_parent);
        dst.links.leaf_proxy.clone_from(&self.links.leaf_proxy);
    }
}

fn surface_cost(b: Aabb3) -> f64 {
    let x = b.max.x as f64 - b.min.x as f64;
    let y = b.max.y as f64 - b.min.y as f64;
    let z = b.max.z as f64 - b.min.z as f64;
    x * y + y * z + z * x
}
fn tree_cost(tree: &Bvh4Tree3d) -> f64 {
    let mut cost = 0.;
    for node in tree.nodes() {
        for (slot, &child) in node.child_id.iter().enumerate() {
            if child != EMPTY_SLOT && child & IS_LEAF_BIT == 0 {
                let b = bounds(node, slot);
                if b.intersects(b) {
                    cost += surface_cost(b);
                }
            }
        }
    }
    cost
}
fn tree_depth(tree: &Bvh4Tree3d) -> usize {
    let nodes = tree.nodes();
    if nodes.is_empty() {
        return 0;
    }
    fn visit(nodes: &[Bvh4Node3d], index: usize, parent: usize) -> usize {
        let node = &nodes[index];
        let mut best = parent;
        for &child in &node.child_id {
            if child == EMPTY_SLOT || child & IS_LEAF_BIT != 0 {
                continue;
            }
            best = best.max(visit(
                nodes,
                (child & CHILD_INDEX_MASK) as usize,
                parent + 1,
            ));
        }
        best
    }
    visit(nodes, 0, 1)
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
