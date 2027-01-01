//! The first finite child is the dense key of a moving root. Pair adjacency
//! indexes a Vec by key, so a high-bit body tag would require 2^31 slots.
//! The immutable shape chain doubles as the decoder for frozen query views.
use super::*;
type Shapes = PagedCowVec<ShapeSlot3d, 256>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SpatialLeaf {
    Shape(u32),
    Body(u32),
}
impl SpatialLeaf {
    fn next(shapes: &Shapes, sh: &ShapeSlot3d) -> Option<u32> {
        if sh.next.is_none() || !matches!(sh.proxy_owner, ProxyOwner::Awake | ProxyOwner::Sleeping)
        {
            return None;
        }
        let mut next = sh.next;
        while let Some(id) = next {
            let child = shapes.get(id.index as usize)?;
            if child.proxy_owner != ProxyOwner::Disabled {
                return Some(id.index);
            }
            next = child.next;
        }
        None
    }
    pub(super) fn resolve(shapes: &Shapes, root: u32) -> Self {
        let Some(sh) = shapes.get(root as usize) else {
            return Self::Shape(root);
        };
        if Self::next(shapes, sh).is_some() {
            Self::Body(sh.owner.index)
        } else {
            Self::Shape(root)
        }
    }
    pub(super) fn members(shapes: &Shapes, root: u32) -> impl Iterator<Item = u32> + '_ {
        ::core::iter::successors(Some(root), move |&i| {
            Self::next(shapes, shapes.get(i as usize)?)
        })
    }
}

pub(super) trait SpatialQuery {
    fn query_shapes(
        &self,
        shapes: &Shapes,
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        visit: impl FnMut(u32),
    );
}
impl SpatialQuery for Bvh4Tree3d {
    fn query_shapes(
        &self,
        shapes: &Shapes,
        area: Aabb3,
        filter: CollisionFilter,
        mode: SimdMode,
        mut visit: impl FnMut(u32),
    ) {
        self.query_aabb_with(area, filter, mode, |root| {
            if let SpatialLeaf::Shape(i) = SpatialLeaf::resolve(shapes, root) {
                visit(i);
                return;
            }
            for i in SpatialLeaf::members(shapes, root) {
                if shapes
                    .get(i as usize)
                    .is_some_and(|sh| filter.matches(sh.data().filter))
                {
                    visit(i);
                }
            }
        });
    }
}

// Same four-lane SoA layout and inclusive tests as geom::compound. Invalid
// lanes are inverted so no sentinel shape index can reach narrowphase.
#[derive(Clone, Copy)]
#[repr(align(16))]
struct Slab {
    lo: [[f32; 4]; 3],
    hi: [[f32; 4]; 3],
    ids: [u32; 4],
}
impl Slab {
    const EMPTY: Self = Self {
        lo: [[f32::INFINITY; 4]; 3],
        hi: [[f32::NEG_INFINITY; 4]; 3],
        ids: [u32::MAX; 4],
    };
    fn put(&mut self, lane: usize, id: u32, a: Aabb3) {
        self.ids[lane] = id;
        for (k, (lo, hi)) in [(a.min.x, a.max.x), (a.min.y, a.max.y), (a.min.z, a.max.z)]
            .into_iter()
            .enumerate()
        {
            self.lo[k][lane] = lo;
            self.hi[k][lane] = hi;
        }
    }
    fn bounds(&self, i: usize) -> Aabb3 {
        let v = |p: &[[f32; 4]; 3]| Vec3::new(p[0][i], p[1][i], p[2][i]);
        Aabb3::new(v(&self.lo), v(&self.hi))
    }
    #[inline(always)]
    fn mask<S: Simd4>(&self, s: S, b: Aabb3) -> u32 {
        let invalid = s.cmp_eq_u32(s.load_u32s(&self.ids), s.splat_u32(u32::MAX));
        let mut mask = s.bitmask(s.mask_not(invalid));
        for (k, (lo, hi)) in [(b.min.x, b.max.x), (b.min.y, b.max.y), (b.min.z, b.max.z)]
            .into_iter()
            .enumerate()
        {
            mask &= s.bitmask(s.mask_and(
                s.cmp_le(s.load_f32s(&self.lo[k]), s.splat_f32(hi)),
                s.cmp_ge(s.load_f32s(&self.hi[k]), s.splat_f32(lo)),
            ));
        }
        mask
    }
}
#[derive(Default)]
pub(super) struct Aggregates {
    // Retain each body's capacity through sleep, wake, teardown and rollback.
    bodies: Vec<Vec<Slab>>,
    active: usize,
    #[cfg(test)]
    fail_reserve: Option<u32>,
}
impl Aggregates {
    pub(super) fn has(&self, body: u32) -> bool {
        self.bodies
            .get(body as usize)
            .is_some_and(|s| !s.is_empty())
    }
    pub(super) fn count(&self) -> usize {
        self.active
    }
    pub(super) fn any(&self) -> bool {
        self.active != 0
    }
    pub(super) fn clear(&mut self, body: u32) {
        if let Some(slabs) = self.bodies.get_mut(body as usize)
            && !slabs.is_empty()
        {
            slabs.clear();
            self.active -= 1;
        }
    }
    pub(super) fn reserve_for(&mut self, body: u32, count: usize) -> Res {
        if count < 2 {
            return Ok(());
        }
        let n = body as usize + 1;
        if self.bodies.len() < n {
            rollback::reserve(&mut self.bodies, n)?;
            self.bodies.resize_with(n, Vec::new);
        }
        let slabs = &mut self.bodies[body as usize];
        #[cfg(test)]
        if self.fail_reserve == Some(body) && slabs.capacity() < count.div_ceil(4) {
            return Err(PhysicsError::CapacityExceeded);
        }
        rollback::reserve(slabs, count.div_ceil(4))
    }
    pub(super) fn reserve_for_state<P: WorldPos3>(&mut self, s: &State<P>) -> Res {
        let sleepers = s
            .sets
            .sleeping_directory()
            .iter()
            .flatten()
            .flat_map(|slab| &slab.bodies);
        for sim in s.sets.awake_set.sims.iter().chain(sleepers) {
            let count = s.slot(sim.id)?.shape_count as usize;
            if count > 1
                && self
                    .bodies
                    .get(sim.id.index as usize)
                    .is_none_or(|slabs| slabs.capacity() < count.div_ceil(4))
            {
                self.reserve_for(sim.id.index, s.finite_children(sim)?)?;
            }
        }
        Ok(())
    }
    fn install_reserved(&mut self, body: u32, count: usize) {
        self.clear(body);
        if count >= 2 {
            let slabs = &mut self.bodies[body as usize];
            debug_assert!(slabs.capacity() >= count.div_ceil(4));
            slabs.resize(count.div_ceil(4), Slab::EMPTY);
            self.active += 1;
        }
    }
    fn slabs(&self, body: u32) -> &[Slab] {
        self.bodies.get(body as usize).map_or(&[], Vec::as_slice)
    }
    pub(super) fn lane(&self, body: u32, k: usize) -> Option<(u32, Aabb3)> {
        let slab = self.slabs(body).get(k / 4)?;
        Some((slab.ids[k % 4], slab.bounds(k % 4)))
    }
    // The caller checks each live lane against the independent shape chain.
    // Inspect the full tail, including any lanes hidden behind an early sentinel.
    pub(super) fn valid_layout(&self, body: u32, count: usize) -> bool {
        let slabs = self.slabs(body);
        if count < 2 {
            return slabs.is_empty();
        }
        slabs.len() == count.div_ceil(4)
            && (count..slabs.len() * 4).all(|k| {
                let slab = &slabs[k / 4];
                let lane = k % 4;
                slab.ids[lane] == u32::MAX
                    && (0..3).all(|axis| {
                        slab.lo[axis][lane] == f32::INFINITY
                            && slab.hi[axis][lane] == f32::NEG_INFINITY
                    })
            })
    }
    pub(super) fn valid_directory(&self, expected: usize) -> bool {
        self.count() == expected
            && self.bodies.iter().filter(|slabs| !slabs.is_empty()).count() == expected
    }
    pub(super) fn put(&mut self, body: u32, k: usize, id: u32, a: Aabb3) {
        self.bodies[body as usize][k / 4].put(k % 4, id, a);
    }
    pub(super) fn children(&self, body: u32) -> impl Iterator<Item = (u32, Aabb3)> + '_ {
        self.bodies
            .get(body as usize)
            .into_iter()
            .flatten()
            .flat_map(|slab| {
                slab.ids
                    .iter()
                    .enumerate()
                    .take_while(|(_, id)| **id != u32::MAX)
                    .map(|(i, &id)| (id, slab.bounds(i)))
            })
    }
}

impl<P: WorldPos3> State<P> {
    pub(super) fn finite_children(&self, sim: &BodySim3d<P>) -> Res<usize> {
        let mut next = sim.head;
        let mut n = 0;
        while let Some(id) = next {
            let sh = self.shape(id)?;
            next = sh.next;
            n += usize::from(!sh.data().shape.is_empty());
        }
        Ok(n)
    }
}

impl<P: WorldPos3> World3dCore<P> {
    // Shape pages describe desired membership. Handles, filters and slab order
    // are runtime data and must agree before a refit can reuse a root.
    pub(super) fn has_moving_proxy(&self, sim: &BodySim3d<P>, owner: ProxyOwner) -> Res<bool> {
        let mut next = sim.head;
        let mut root = None;
        let mut count = 0;
        let mut filter = CollisionFilter::NONE;
        let aggregates = &self.layers.aggregates;
        while let Some(id) = next {
            let sh = self.s.shape(id)?;
            next = sh.next;
            let handle = self
                .proxies_by_shape
                .get(id.index as usize)
                .copied()
                .flatten();
            if sh.data().shape.is_empty() {
                if sh.proxy_owner != ProxyOwner::Disabled || handle.is_some() {
                    return Ok(false);
                }
                continue;
            }
            let Some(handle) = handle else {
                return Ok(false);
            };
            if sh.proxy_owner != owner || root.get_or_insert((id, handle)).1 != handle {
                return Ok(false);
            }
            if aggregates.has(sim.id.index)
                && aggregates.lane(sim.id.index, count).map(|l| l.0) != Some(id.index)
            {
                return Ok(false);
            }
            count += 1;
            filter.memberships |= sh.data().filter.memberships;
            filter.filters |= sh.data().filter.filters;
        }
        Ok(aggregates.valid_layout(sim.id.index, count)
            && root.is_none_or(|(id, handle)| {
                self.layers.tree(owner).proxy(handle).is_some_and(|p| {
                    p.leaf_id == id.index && p.tie_key == id.raw() && p.filter == filter
                })
            }))
    }
    // Remove the runtime root once, without dirtying shared shape pages.
    pub(super) fn unlink_moving(&mut self, sim: &BodySim3d<P>) -> Res {
        let mut next = sim.head;
        let mut removed = false;
        while let Some(id) = next {
            let sh = self.s.shape(id)?;
            next = sh.next;
            if let Some(p) = self.proxies_by_shape[id.index as usize].take()
                && !removed
                && self
                    .layers
                    .tree(sh.proxy_owner)
                    .proxy(p)
                    .is_some_and(|leaf| {
                        self.s
                            .shapes
                            .get(leaf.leaf_id as usize)
                            .is_some_and(|root| root.owner == sim.id)
                    })
            {
                removed = self
                    .layers
                    .edit(sh.proxy_owner, &mut self.broad)
                    .remove_proxy(p);
            }
        }
        self.layers.aggregates.clear(sim.id.index);
        self.dirty = true;
        Ok(())
    }
    pub(super) fn remove_moving(&mut self, sim: &BodySim3d<P>) -> Res {
        self.rebuild_moving(sim, ProxyOwner::Disabled)
    }
    pub(super) fn rebuild_moving(&mut self, sim: &BodySim3d<P>, owner: ProxyOwner) -> Res {
        let enabled = owner != ProxyOwner::Disabled;
        if enabled && self.has_moving_proxy(sim, owner)? {
            self.forget(sim.id.index, None);
            self.refit_moving(sim, owner, Vec3::ZERO, true)?;
            self.dirty = true;
            return Ok(());
        }
        let count = if enabled {
            self.s.finite_children(sim)?
        } else {
            0
        };
        self.layers.aggregates.reserve_for(sim.id.index, count)?;
        // Split every changed page before touching the tree. The old layer is
        // still needed to unlink the handle, so commit ownership afterwards.
        let desired = |sh: &ShapeSlot3d| {
            if sh.data().shape.is_empty() {
                ProxyOwner::Disabled
            } else {
                owner
            }
        };
        let mut next = sim.head;
        while let Some(id) = next {
            let sh = self.s.shape(id)?;
            next = sh.next;
            if sh.proxy_owner != desired(sh) {
                self.shape_mut(id)?;
            }
        }
        if enabled {
            self.forget(sim.id.index, None);
        }
        self.unlink_moving(sim)?;
        let mut next = sim.head;
        while let Some(id) = next {
            let sh = self.s.shape(id)?;
            next = sh.next;
            let target = desired(sh);
            if sh.proxy_owner != target {
                self.shape_mut(id)?.proxy_owner = target;
            }
        }
        if enabled {
            self.insert_moving(sim, owner)?;
        }
        Ok(())
    }
    // Check the reverse direction once per affected layer before reinstalling
    // missing roots. An unclaimed live leaf must never be inserted twice.
    pub(super) fn check_root_bindings(&self, owner: ProxyOwner) -> Res {
        let tree = self.layers.tree(owner);
        for k in 0..tree.active_count() {
            let handle = tree.active_proxy(k).ok_or(BAD)?;
            let root = tree.proxy(handle).ok_or(BAD)?.leaf_id;
            if self.proxies_by_shape.get(root as usize) != Some(&Some(handle)) {
                return Err(BAD);
            }
        }
        Ok(())
    }
    // Restore calls this after swapping in the original immutable shape pages.
    pub(super) fn insert_moving(&mut self, sim: &BodySim3d<P>, owner: ProxyOwner) -> Res {
        let mut next = sim.head;
        let mut root = None;
        let mut count = 0;
        let mut filter = CollisionFilter::NONE;
        while let Some(id) = next {
            let sh = self.s.shape(id)?;
            next = sh.next;
            if sh.proxy_owner == ProxyOwner::Disabled {
                continue;
            }
            root.get_or_insert(id);
            count += 1;
            filter.memberships |= sh.data().filter.memberships;
            filter.filters |= sh.data().filter.filters;
        }
        self.layers.aggregates.install_reserved(sim.id.index, count);
        let Some(root) = root else { return Ok(()) };
        let mut bounds = Aabb3::EMPTY;
        for (k, i) in SpatialLeaf::members(&self.s.shapes, root.index).enumerate() {
            let a = self.s.bounds(self.s.by_index(i));
            if count > 1 {
                self.layers.aggregates.put(sim.id.index, k, i, a);
            }
            bounds = bounds.union(a);
        }
        let p = self.layers.edit(owner, &mut self.broad).insert_proxy(
            bounds,
            Vec3::ZERO,
            filter,
            root.index,
            root.raw(),
        )?;
        for i in SpatialLeaf::members(&self.s.shapes, root.index) {
            self.proxies_by_shape[i as usize] = Some(p);
        }
        Ok(())
    }
    pub(super) fn refit_moving(
        &mut self,
        sim: &BodySim3d<P>,
        owner: ProxyOwner,
        movement: Vec3,
        force: bool,
    ) -> Res<bool> {
        let mut next = sim.head;
        let mut proxy = None;
        let mut bounds = Aabb3::EMPTY;
        let mut k = 0;
        while let Some(id) = next {
            let sh = self.s.shape(id)?;
            next = sh.next;
            if sh.proxy_owner == ProxyOwner::Disabled {
                continue;
            }
            proxy = Some(self.proxies_by_shape[id.index as usize].ok_or(BAD)?);
            let a = proxy_bounds(sim, sh.data(), self.s.config.speculative_distance);
            if k > 0 || SpatialLeaf::next(&self.s.shapes, sh).is_some() {
                self.layers.aggregates.put(sim.id.index, k, id.index, a);
            }
            bounds = bounds.union(a);
            k += 1;
        }
        let Some(p) = proxy else { return Ok(false) };
        let tree = self.layers.edit(owner, &mut self.broad);
        let moved = tree.try_update_proxy(p, bounds, movement)?;
        if force && !moved {
            tree.mark_proxy_moved(p)?;
        }
        Ok(moved || force)
    }
}

// Fat root pairs survive contained motion. Always intersect the *current*
// tight lanes, even when the union and its world proxy did not change.
pub(super) struct Roots<'a, P> {
    pub state: &'a State<P>,
    // Bounded worlds bill every tight candidate before applying body exclusions.
    pub early_exclusions: Option<&'a [(BodyId, BodyId)]>,
    pub layers: &'a SpatialLayers3d,
    pub proxies: &'a [Option<DynamicProxyId>],
}
impl<P: WorldPos3> Roots<'_, P> {
    fn tight(&self, i: u32) -> (Aabb3, usize) {
        let sh = self.state.by_index(i);
        let bounds = self.proxies[i as usize]
            .and_then(|p| self.layers.tree(sh.proxy_owner).proxy(p))
            .map_or_else(|| self.state.bounds(sh), |p| p.tight_aabb);
        (bounds, usize::from(sh.proxy_owner.cold()))
    }
    pub(super) fn collect(
        &self,
        keys: &[PairKey],
        out: &mut Vec<PairKey>,
        limit: usize,
    ) -> Res<usize> {
        dispatch_simd4(
            self.state.config.simd_mode,
            Scan {
                roots: self,
                keys,
                out,
                limit,
            },
        )
    }
}
struct Scan<'a, P> {
    roots: &'a Roots<'a, P>,
    keys: &'a [PairKey],
    out: &'a mut Vec<PairKey>,
    limit: usize,
}
impl<P: WorldPos3> Simd4Dispatch for Scan<'_, P> {
    type Output = Res<usize>;
    #[inline(always)]
    fn call<S: Simd4>(self, s: S) -> Self::Output {
        let roots = self.roots;
        let shapes = &roots.state.shapes;
        let aggregates = &roots.layers.aggregates;
        let mut inactive = 0;
        let mut emit = |a, b| -> Res {
            if roots
                .state
                .by_index(a)
                .data()
                .filter
                .matches(roots.state.by_index(b).data().filter)
            {
                if self.out.len() >= self.limit {
                    return Err(PhysicsError::CapacityExceeded);
                }
                self.out.push(PairKey::new(a, b));
            }
            Ok(())
        };
        for &key in self.keys {
            let (x, y) = key.shapes();
            let (ax, ix) = roots.tight(x);
            let (ay, iy) = roots.tight(y);
            inactive += ix + iy;
            if !ax.intersects(ay) {
                continue;
            }
            if let Some(suppressed) = roots.early_exclusions
                && roots.state.excludes_pair(
                    roots.state.by_index(x).owner,
                    roots.state.by_index(y).owner,
                    suppressed,
                )
            {
                continue;
            }
            let (body, other, area) = match (
                SpatialLeaf::resolve(shapes, x),
                SpatialLeaf::resolve(shapes, y),
            ) {
                (SpatialLeaf::Body(body), other) => (body, other, ay),
                (other, SpatialLeaf::Body(body)) => (body, other, ax),
                _ => {
                    emit(x, y)?;
                    continue;
                }
            };
            let mut test = |id, bounds| -> Res {
                for slab in &aggregates.bodies[body as usize] {
                    let mut mask = slab.mask(s, bounds);
                    while mask != 0 {
                        let i = mask.trailing_zeros() as usize;
                        emit(slab.ids[i], id)?;
                        mask &= mask - 1;
                    }
                }
                Ok(())
            };
            match other {
                SpatialLeaf::Shape(id) => test(id, area)?,
                SpatialLeaf::Body(body) => aggregates
                    .children(body)
                    .try_for_each(|(id, bounds)| test(id, bounds))?,
            }
        }
        Ok(inactive)
    }
}
#[derive(Default)]
pub(super) struct Run {
    pairs: Vec<PairKey>,
    inactive: Option<Res<usize>>,
}
impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn refine_roots(&mut self, limit: usize, scheduler: &dyn TaskScheduler) -> Res {
        let b = &mut self.broad;
        b.compact_keys();
        let roots = Roots {
            state: &self.s,
            early_exclusions: self.limits.is_none().then_some(&b.suppressed),
            layers: &self.layers,
            proxies: &self.proxies_by_shape,
        };
        b.candidates.clear();
        // Bounded worlds use their single pre-reserved candidate buffer. An
        // individual root can consume the entire budget on its own.
        if scheduler.worker_count() > 1
            && self.limits.is_none()
            && b.keys.len() >= self.s.config.min_parallel_color_constraints.max(256)
        {
            let width = b.keys.len().div_ceil(32).max(128);
            let n = b.keys.len().div_ceil(width);
            if b.root_runs.len() < n {
                b.root_runs.resize_with(n, Run::default);
            }
            let runs = &mut b.root_runs[..n];
            for_each_dense_chunk(
                runs,
                1,
                TaskKind::NarrowPhaseCollide,
                scheduler,
                |base, batch| {
                    for (k, run) in batch.iter_mut().enumerate() {
                        let start = (base + k) * width;
                        let keys = &b.keys[start..(start + width).min(b.keys.len())];
                        run.pairs.clear();
                        run.inactive = Some(roots.collect(keys, &mut run.pairs, limit));
                    }
                },
            )?;
            for run in runs {
                self.profile.inactive_touches += run.inactive.take().ok_or(BAD)??;
                b.candidates.extend_from_slice(&run.pairs);
            }
        } else {
            self.profile.inactive_touches += roots.collect(&b.keys, &mut b.candidates, limit)?;
        }
        b.candidates.sort_unstable();
        Ok(())
    }
}

#[cfg(test)]
impl World3d {
    pub(super) fn slab_bounds(&self, shape: u32) -> Aabb3 {
        self.layers
            .aggregates
            .children(self.s.by_index(shape).owner.index)
            .find(|x| x.0 == shape)
            .unwrap()
            .1
    }
}
#[cfg(test)]
mod tests;
