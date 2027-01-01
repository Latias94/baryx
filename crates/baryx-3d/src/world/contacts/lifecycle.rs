use super::*;

impl WakeQueue {
    pub(in crate::world) fn clear(&mut self) {
        self.bodies.clear();
        #[cfg(feature = "articulation")]
        self.trees.clear();
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Current number of contact patches for a shape pair.
    pub fn manifold_count(&self, a: ShapeId, b: ShapeId) -> usize {
        self.s
            .contacts
            .live_pairs()
            .find(|p| p.shapes == [a.min(b), a.max(b)])
            .map_or(0, |p| p.count as usize)
    }
    /// Drop ephemeral mesh traversal results without changing physics.
    pub fn clear_triangle_cache(&mut self) {
        self.broad.preview.triangle_cache.clear();
        self.broad.has_mesh_cache = false;
        self.broad.mesh_cache_keys.clear();
        self.broad.mesh_cache_scratch.clear();
        for block in &mut self.broad.blocks {
            block.has_mesh = false;
            block.mesh.clear();
            block.triangle_cache.clear();
        }
    }
    // Reverse edges include suspended joints whose anchors may be far outside
    // either shape. Geometry additions query the sleeping layer separately.
    pub(in crate::world) fn index_slab(&mut self, slab: &SleepingIslandSlab3d<P>) {
        let key = slab.bodies[0].id;
        let custom = self.s.custom.slab_supports(&self.s, |id| {
            slab.bodies
                .binary_search_by_key(&id, |b| b.id)
                .ok()
                .map(|_| key)
        });
        Self::index_supports(&self.s, &mut self.broad.supports, custom);
        self.index_slab_edges(slab);
    }
    pub(super) fn index_slab_edges(&mut self, slab: &SleepingIslandSlab3d<P>) {
        let key = slab.bodies[0].id;
        let edges = slab
            .contacts
            .pairs
            .iter()
            .flat_map(|p| p.bodies)
            .chain(
                slab.joints
                    .iter()
                    .flat_map(|j| [j.desc.body_a, j.desc.body_b]),
            )
            .filter(|&id| Self::is_support(&self.s, id));
        self.broad.supports.index_root(key, edges);
    }
    fn is_support(s: &State<P>, id: BodyId) -> bool {
        !s.slot(id)
            .is_ok_and(|s| s.body_type() == BodyType::Dynamic && s.set_index != SET_DISABLED)
    }
    pub(super) fn index_supports(
        s: &State<P>,
        lists: &mut SupportIndex,
        edges: impl Iterator<Item = (BodyId, BodyId)>,
    ) {
        for (key, id) in edges {
            if Self::is_support(s, id) {
                lists.stage_custom(key, id);
            }
        }
    }
    pub(in crate::world) fn plan_static_shape(
        &mut self,
        b: BodySim3d<P>,
        shape: &ShapeDesc3d,
    ) -> Res {
        self.broad.wakes.clear();
        if shape.is_sensor {
            return Ok(());
        }
        if matches!(shape.shape.baked(), Shape3d::HalfSpace(_)) {
            self.collect_plane(b, shape);
            return self.preflight_wakes();
        }
        if shape.shape.is_empty() {
            return Ok(());
        }
        self.collect_aabb(
            proxy_bounds(&b, shape, self.s.config.speculative_distance),
            shape.filter,
        );
        self.preflight_wakes()
    }
    pub(in crate::world) fn plan_static_body(&mut self, b: BodySim3d<P>) -> Res {
        self.collect_static_body(b)?;
        self.preflight_wakes()
    }
    pub(in crate::world) fn collect_static_body(&mut self, b: BodySim3d<P>) -> Res {
        self.broad.wakes.clear();
        self.append_static_body(b)
    }
    pub(in crate::world) fn append_static_body(&mut self, b: BodySim3d<P>) -> Res {
        let mut cursor = b.head;
        while let Some(id) = cursor {
            let sh = self.s.shape(id)?;
            cursor = sh.next;
            // Sensors track exits independently and never provide physical support.
            if sh.data().is_sensor {
                continue;
            }
            if matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_)) {
                self.collect_plane(b, &sh.data().clone());
                continue;
            }
            if sh.data().shape.is_empty() {
                continue;
            }
            self.collect_aabb(
                proxy_bounds(&b, sh.data(), self.s.config.speculative_distance),
                sh.data().filter,
            );
        }
        Ok(())
    }
    pub(in crate::world) fn collect_aabb(&mut self, area: Aabb3, filter: CollisionFilter) {
        #[cfg(feature = "articulation")]
        self.s.trees.collect_wakes(
            &mut self.broad.wakes.trees,
            filter,
            self.s.config.speculative_distance,
            |bounds| area.intersects(bounds),
        );
        if self.layers.sleeping.active_proxy(0).is_none() {
            return;
        }
        if self.broad.sleeping_changed {
            self.layers.sleeping.flush_sparse_bounds();
        }
        self.layers.sleeping.snapshot().query_shapes(
            &self.s.shapes,
            area,
            filter,
            self.s.config.simd_mode,
            |i| {
                let sh = self.s.by_index(i);
                if let Ok(slot) = self.s.slot(sh.owner)
                    && slot.set_index >= FIRST_SLEEPING_SET
                    && filter.matches(sh.data().filter)
                    && self.s.bounds(sh).intersects(area)
                {
                    self.broad.wakes.bodies.push(sh.owner);
                }
            },
        );
    }
    pub(in crate::world) fn preflight_wakes(&mut self) -> Res {
        self.broad.wakes.bodies.sort_unstable();
        self.broad.wakes.bodies.dedup();
        if self.limits.is_none() || self.broad.wakes.bodies.is_empty() {
            return Ok(());
        }
        let mut plan = ::core::mem::take(&mut self.pools.plan);
        plan.clear();
        let result = (|| {
            for &body in &self.broad.wakes.bodies {
                plan.wake(&self.s, self.s.slot(body)?)?;
            }
            plan.check(self)
        })();
        self.pools.plan = plan;
        result
    }
    pub(in crate::world) fn commit_wakes(&mut self) -> Res {
        self.flush_wakes(false)
    }
    // The batch owns one invalidation for the entire set of topology edits.
    pub(in crate::world) fn commit_batch_wakes(&mut self) -> Res {
        self.flush_wakes(true)
    }
    fn flush_wakes(&mut self, invalidated: bool) -> Res {
        for i in 0..self.broad.wakes.bodies.len() {
            self.wake_body_inner(self.broad.wakes.bodies[i], invalidated)?;
        }
        #[cfg(feature = "articulation")]
        self.s.trees.commit_wakes(&self.broad.wakes.trees);
        self.broad.wakes.clear();
        Ok(())
    }
    pub(in crate::world) fn preflight_wake(&mut self, id: BodyId) -> Res {
        if self.limits.is_none() {
            return Ok(());
        }
        let slot = self.s.slot(id)?;
        if slot.set_index >= FIRST_SLEEPING_SET {
            let slab = self.s.sets.sleeping_directory()
                [(slot.set_index - FIRST_SLEEPING_SET) as usize]
                .clone()
                .ok_or(BAD)?;
            for b in &slab.bodies {
                self.preflight_body(b.id)?;
            }
        }
        Ok(())
    }
    pub(in crate::world) fn wake_all(&mut self) -> Res {
        self.cold_scans += 1;
        self.broad.wakes.clear();
        self.broad.wakes.bodies.extend(
            self.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .map(|s| s.bodies[0].id),
        );
        #[cfg(feature = "articulation")]
        self.s.trees.collect_all_wakes(&mut self.broad.wakes.trees);
        self.preflight_wakes()?;
        self.commit_wakes()
    }

    pub(in crate::world) fn collect_body_and_dependents(&mut self, id: BodyId) {
        self.broad.wakes.bodies.push(id);
        if let Some(dependents) = self.broad.supports.get(id.index as usize) {
            self.broad.wakes.bodies.extend_from_slice(dependents);
        }
        #[cfg(feature = "articulation")]
        {
            let _ = self.collect_loop_component(ArticulationLoopEndpoint3d::Body(id));
        }
    }
    /// Restore every member and cached constraint in the sleeping component.
    pub fn wake_body(&mut self, id: BodyId) -> Res {
        check(self.s.slot(id)?.flags() & body_flags::QUARANTINED == 0)?;
        #[cfg(feature = "articulation")]
        self.wake_loop_component(ArticulationLoopEndpoint3d::Body(id))?;
        self.wake_body_inner(id, false)
    }
    fn wake_body_inner(&mut self, id: BodyId, invalidated: bool) -> Res {
        let slot = self.s.slot(id)?;
        if slot.set_index < FIRST_SLEEPING_SET {
            if slot.set_index == SET_AWAKE {
                self.sim_mut(slot).reset_sleep();
            }
            return Ok(());
        }
        if self.limits.is_some() {
            // Probe every required page before removing a sleeping slab.
            // Multi-body edit preflights separately reserve their pages up front.
            let mut plan = ::core::mem::take(&mut self.pools.plan);
            plan.clear();
            let result = plan.wake(&self.s, slot).and_then(|()| plan.check(self));
            self.pools.plan = plan;
            result?;
        }
        if !invalidated {
            self.solver.invalidate_plan();
        }
        self.s.sets.prepare_sleeping_write(&mut self.pools.roots);
        let slab = self.s.sets.take_sleeping_set(slot.set_index).ok_or(BAD)?;
        self.broad.supports.detach(slab.bodies[0].id);
        for &b in &slab.bodies {
            self.note_move(&b, false, true, false);
            let mut s = self.s.slot(b.id)?;
            if s.shape_count > 1 {
                self.remove_moving(&b)?;
            } else if let Some(id) = b.head {
                self.proxy(id, false)?;
            }
            s.set_index = SET_AWAKE;
            self.put(
                s,
                BodySim3d {
                    sleep: 0.0,
                    sleep_drift: Default::default(),
                    ..b
                },
                Default::default(),
            )?;
            self.proxies(self.s.slot(b.id)?, true)?;
        }
        for &p in &slab.contacts.pairs {
            self.s
                .contacts
                .append_wake(Pair { start: 0, ..p }, slab.contacts.warm(&p));
        }
        self.s.contacts.mutated = true;
        if !slab.joints.is_empty() {
            self.broad.link_order = Default::default();
            self.s.links.append(&slab.joints);
        }
        if Arc::strong_count(&slab) == 1 && self.pools.sleep.len() < self.pools.sleep.capacity() {
            self.pools.sleep.push(slab);
        }
        Ok(())
    }
    pub(in crate::world) fn unlink(&mut self, a: BodyId, b: BodyId) {
        if let Some(i) = self.islands.island_of(a.index)
            && self.islands.island_of(b.index) == Some(i)
            && self.islands.body_count(i) > 1
        {
            self.islands.mark_edge_removed(i);
        }
    }
    pub(in crate::world) fn forget(&mut self, i: u32, sh: Option<ShapeId>) {
        let b = &mut self.broad;
        b.clear_sat_cache();
        b.candidates.clear();
        b.table.visit_body_pairs(i, |k| {
            let (x, y) = k.shapes();
            if sh.is_none_or(|h| h.index == x || h.index == y) {
                b.found.push((x, y));
            }
        });
        for (x, y) in b.found.drain(..) {
            b.table.remove_pair(PairKey::new(x, y));
        }
        b.dirty_keys = true;
    }
    pub(in crate::world) fn plan_dependents(&mut self, id: BodyId) -> Res {
        if self.limits.is_some()
            && let Some(list) = self.broad.supports.get(id.index as usize)
        {
            for i in 0..list.len() {
                self.preflight_wake(self.broad.supports[id.index as usize][i])?;
            }
        }
        Ok(())
    }
    pub(in crate::world) fn wake_dependents(&mut self, id: BodyId) -> Res {
        self.broad.wakes.clear();
        self.collect_body_and_dependents(id);
        self.preflight_wakes()?;
        self.commit_wakes()
    }
    pub(in crate::world) fn collect_shape_wakes(&mut self, id: BodyId, shape: ShapeId) -> Res {
        let slot = self.s.slot(id)?;
        // A compound static body may support many unrelated islands. Merge
        // the old footprint with any proposed footprint before waking.
        let old = self.s.shape(shape)?;
        if old.data().is_sensor {
            if matches!(old.data().shape.baked(), Shape3d::HalfSpace(_)) {
                return Ok(());
            }
            // A last-tick witness may have already left before freezing. Retire
            // that stale support only, without waking visitors still inside.
            for event in &self.s.sensors.prev {
                if event.sensor_shape == shape
                    && self
                        .s
                        .slot(event.visitor_body)
                        .is_ok_and(|s| s.set_index >= FIRST_SLEEPING_SET)
                    && let Ok(visitor) = self.s.shape(event.visitor_shape)
                    && !self.s.bounds(old).intersects(self.s.bounds(visitor))
                {
                    self.broad.wakes.bodies.push(event.visitor_body);
                }
            }
            return Ok(());
        }
        if matches!(old.data().shape.baked(), Shape3d::HalfSpace(_)) {
            self.collect_plane(*self.s.sim(slot), &old.data().clone())
        } else {
            self.collect_aabb(self.s.bounds(old), old.data().filter);
        }
        for event in &self.s.sensors.prev {
            if event.sensor_shape == shape || event.visitor_shape == shape {
                for other in [event.sensor_body, event.visitor_body] {
                    if self
                        .s
                        .slot(other)
                        .is_ok_and(|slot| slot.set_index >= FIRST_SLEEPING_SET)
                    {
                        self.broad.wakes.bodies.push(other);
                    }
                }
            }
        }
        // A cached sensor witness can outlive geometric overlap at freeze.
        if let Some(list) = self.broad.supports.get(id.index as usize) {
            for &other in list {
                let set = self.s.slot(other)?.set_index;
                let slab = self.s.sets.sleeping_directory()[(set - FIRST_SLEEPING_SET) as usize]
                    .as_ref()
                    .ok_or(BAD)?;
                if slab
                    .contacts
                    .pairs
                    .iter()
                    .any(|p| p.shapes.contains(&shape))
                {
                    self.broad.wakes.bodies.push(other);
                }
            }
        }
        Ok(())
    }
    pub(in crate::world) fn invalidate(&mut self, id: BodyId, shape: Option<ShapeId>) -> Res {
        self.invalidate_inner(id, shape, false)
    }
    pub(in crate::world) fn invalidate_inner(
        &mut self,
        id: BodyId,
        shape: Option<ShapeId>,
        to_events: bool,
    ) -> Res {
        let slot = self.s.editable(id)?;
        if let Some(shape) = shape
            && slot.set_index == SET_STATIC
        {
            self.collect_shape_wakes(id, shape)?;
            self.preflight_wakes()?;
            self.commit_wakes()?;
        } else {
            self.broad.wakes.clear();
            self.collect_body_and_dependents(id);
            self.preflight_wakes()?;
            self.commit_wakes()?;
        }
        self.reset_links(id);
        self.retire_contacts_inner(id, shape, to_events);
        Ok(())
    }
    pub(in crate::world) fn retire_contacts(&mut self, id: BodyId, shape: Option<ShapeId>) {
        self.retire_contacts_inner(id, shape, false);
    }
    pub(in crate::world) fn retire_contacts_inner(
        &mut self,
        id: BodyId,
        shape: Option<ShapeId>,
        to_events: bool,
    ) {
        self.broad.contacts_mutated = true;
        self.forget(id.index, shape);
        if to_events {
            self.s.sensors.retire_to_events(id, shape, &mut self.events);
        } else {
            self.s.sensors.retire(id, shape, &mut self.s.pending);
        }
        let s = &mut self.s;
        let b = &mut self.broad;
        if s.contacts.len() == 0 {
            return;
        }
        let pairs = &mut s.contacts.pairs;
        b.contact_index.update(pairs, s.slots.len());
        b.retiring.extend(
            b.contact_index
                .incident(pairs, id)
                .filter(|&i| shape.is_none_or(|v| pairs[i].shapes.contains(&v))),
        );
        for i in b.retiring.drain(..).rev() {
            let p = &mut pairs[i];
            if p.touching {
                if to_events {
                    p.event(&mut self.events, ContactEventKind::End);
                } else {
                    s.pending.push(p);
                }
            }
            if let Some(i) = self.islands.island_of(p.bodies[0].index)
                && self.islands.island_of(p.bodies[1].index) == Some(i)
                && self.islands.body_count(i) > 1
            {
                self.islands.mark_edge_removed(i);
            }
            p.shapes[0] = ShapeId::NULL;
            s.contacts.retired += 1;
        }
    }
    fn ingest(&mut self) -> Res<bool> {
        let b = &mut self.broad;
        let limit = self.limits.map_or(usize::MAX, |v| v.2);
        if b.keys.len().saturating_add(b.found.len()) > limit {
            b.compact_keys();
        }
        for (x, y) in b.found.drain(..) {
            let key = PairKey::new(x, y);
            if b.table.find(key).is_some() {
                continue;
            }
            let (x, y) = key.shapes();
            let a = self.s.by_index(x);
            let c = self.s.by_index(y);
            if a.owner == c.owner || a.id.is_null() || c.id.is_null() {
                continue;
            }
            if self.s.slot(a.owner)?.set_index != SET_AWAKE
                && self.s.slot(c.owner)?.set_index != SET_AWAKE
            {
                continue;
            }
            if b.keys.len() >= limit {
                return Ok(false);
            }
            b.table.insert_or_touch(key, a.owner.index, c.owner.index)?;
            b.keys.push(key);
            b.dirty_keys = true;
        }
        Ok(true)
    }
    pub(in crate::world) fn publish(&mut self) -> Res {
        self.publish_with(&InlineScheduler)
    }
    pub(in crate::world) fn publish_with(&mut self, scheduler: &dyn TaskScheduler) -> Res {
        self.publish_with_optimization(scheduler, None)
    }
    pub(in crate::world) fn publish_with_optimization(
        &mut self,
        scheduler: &dyn TaskScheduler,
        optimization_tick: Option<u64>,
    ) -> Res {
        self.s.prepare_shape_order();
        if !self.dirty {
            return Ok(());
        }
        let mode = self.s.config.simd_mode;
        let sleeping = self.broad.sleeping_changed;
        let statics = self.broad.static_changed;
        let layers = &mut self.layers;
        if (sleeping || statics)
            && self.proxies_by_shape.len() >= 128
            && scheduler.worker_count() > 1
        {
            let mut jobs = [
                (0u8, Some(&mut layers.awake)),
                (1u8, sleeping.then_some(&mut layers.sleeping)),
                (2u8, statics.then_some(&mut layers.static_tree)),
            ];
            if !sleeping {
                jobs.swap(1, 2);
            }
            for_each_dense_chunk(
                &mut jobs[..1 + sleeping as usize + statics as usize],
                1,
                TaskKind::TreeRebuild,
                scheduler,
                |_, jobs| {
                    for (kind, job) in jobs.iter_mut() {
                        if let Some(tree) = job {
                            match *kind {
                                0 => tree.commit_updates_with_optimization(1.0, optimization_tick),
                                2 => tree.commit_updates(0.25),
                                _ => tree.commit_sparse_updates(),
                            }
                        }
                    }
                },
            )?;
        } else {
            layers
                .awake
                .commit_updates_with_optimization(1.0, optimization_tick);
            if sleeping {
                layers.sleeping.commit_sparse_updates();
            }
            if statics {
                layers.static_tree.commit_updates(0.25);
            }
        }
        self.broad.sleeping_changed = false;
        self.broad.static_changed = false;
        self.update_parked_sensors(sleeping, statics)?;
        let b = &mut self.broad;
        b.moved.clear();
        for &p in self.layers.awake.moved_proxies() {
            if let Some(sh) = self.layers.awake.proxy(p) {
                b.moved.push(sh.leaf_id);
            }
        }
        let awake_moved = b.moved.len();
        for (changed, tree) in [
            (statics, &self.layers.static_tree),
            (sleeping, &self.layers.sleeping),
        ] {
            if changed {
                b.moved.extend(
                    tree.moved_proxies()
                        .iter()
                        .filter_map(|&p| tree.proxy(p).map(|sh| sh.leaf_id)),
                );
            }
        }
        let s = &self.s;
        let fat = |i| {
            let sh = s.by_index(i);
            let Some(p) = self.proxies_by_shape[i as usize] else {
                return Some(s.bounds(sh));
            };
            let tree = self.layers.tree(sh.proxy_owner);
            Some(tree.proxy(p)?.fat_aabb)
        };
        if b.table.prune_separated_for_moved(&b.moved, |a, c| {
            fat(a).zip(fat(c)).is_some_and(|(x, y)| x.intersects(y))
        }) != 0
        {
            b.dirty_keys = true;
        }
        b.moved.truncate(awake_moved);
        if !self.cache_moved_pairs(mode, scheduler, sleeping, statics)? {
            // Fat overlaps are a cache, not the tight candidate budget. Keep
            // the trees published and retry all awake leaves on the next commit.
            // Until then detection streams tight overlaps from the live trees.
            let awake = &mut self.layers.awake;
            for i in 0..awake.active_count() {
                awake.mark_proxy_moved(awake.active_proxy(i).ok_or(BAD)?)?;
            }
        }
        self.broad.chunks_changed = false;
        self.broad.chunk_dirty_bounds.clear();
        #[cfg(feature = "articulation")]
        self.s.trees.prepare_ab_caches()?;
        self.dirty = false;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }
    fn cache_moved_pairs(
        &mut self,
        mode: SimdMode,
        scheduler: &dyn TaskScheduler,
        sleeping: bool,
        statics: bool,
    ) -> Res<bool> {
        let mut query = |from, to: Option<ProxyOwner>| -> Res<bool> {
            let source = self.layers.tree(from);
            let target = to.map(|owner| self.layers.tree(owner).committed());
            if !self.broad.query_moved(
                source,
                target,
                mode,
                scheduler,
                self.s.body_storage(),
                self.limits.map(|v| v.2),
            )? {
                return Ok(false);
            }
            self.ingest()
        };
        if !query(ProxyOwner::Awake, None)? {
            return Ok(false);
        }
        for (owner, changed) in [
            (ProxyOwner::Sleeping, sleeping),
            (ProxyOwner::Static, statics),
        ] {
            if !query(ProxyOwner::Awake, Some(owner))?
                || (changed && !query(owner, Some(ProxyOwner::Awake))?)
            {
                return Ok(false);
            }
        }
        if !self.s.chunks.entries.is_empty() {
            let b = &mut self.broad;
            // Reuse the moved shape list, including proxies that moved outside
            // the changed regions. Overlapping old/new bounds query each proxy once.
            if b.chunks_changed {
                b.moved.clear();
                b.moved.extend(
                    self.layers
                        .awake
                        .committed()
                        .leaves()
                        .iter()
                        .map(|p| p.leaf_id),
                );
            } else if !b.chunk_dirty_bounds.is_empty() {
                for &area in &b.chunk_dirty_bounds {
                    self.layers.awake.committed().query_aabb_with(
                        chunk_search(area, self.s.config.speculative_distance),
                        CollisionFilter::ALL,
                        mode,
                        |id| {
                            if b.moved.len() == b.moved.capacity() {
                                b.moved.sort_unstable();
                                b.moved.dedup();
                                if b.moved.binary_search(&id).is_ok() {
                                    return;
                                }
                            }
                            b.moved.push(id);
                        },
                    );
                }
                b.moved.sort_unstable();
                b.moved.dedup();
            }
            let limit = self.limits.map_or(usize::MAX, |v| v.2);
            for &i in &b.moved {
                let id = self.proxies_by_shape[i as usize].ok_or(BAD)?;
                let p = self.layers.awake.proxy(id).ok_or(BAD)?;
                b.chunk_awake_queries = b.chunk_awake_queries.wrapping_add(1);
                let mut overflow = false;
                self.s.chunks.visit(
                    chunk_search(p.fat_aabb, self.s.config.speculative_distance),
                    p.filter,
                    mode,
                    |j| {
                        if self.s.by_index(i).owner != self.s.by_index(j).owner {
                            if b.found.len() >= limit {
                                overflow = true;
                            } else {
                                b.found.push((i, j));
                            }
                        }
                    },
                );
                if overflow {
                    b.found.clear();
                    return Ok(false);
                }
            }
            return self.ingest();
        }
        Ok(true)
    }
}

impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn wake_swept(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let has_sleepers = self.layers.sleeping.active_proxy(0).is_some();
        #[cfg(feature = "articulation")]
        let has_sleepers = has_sleepers || self.s.trees.has_sleepers();
        if !has_sleepers {
            return Ok(());
        }
        self.broad.wakes.clear();
        if self.broad.sleeping_changed {
            self.layers.sleeping.flush_sparse_bounds();
        }
        let mode = self.s.config.simd_mode;
        for index in 0..self.s.continuous.len() {
            let body = self.s.continuous[index];
            let slot = self.s.slot(body)?;
            if slot.body_type() == BodyType::Dynamic && !self.s.config.enable_dynamic_ccd {
                continue;
            }
            let b = *self.s.sim(slot);
            let v = self.s.state(slot);
            let d = b
                .target
                .map_or(v.lin_vel * dt, |t| t.0.sub_to_f32(b.position));
            let spin = b.target.map_or(v.ang_vel * dt, |(_, q)| {
                crate::joint::angular_error(Quat::IDENTITY, q * b.rotation.conjugate())
            });
            if d == Vec3::ZERO && spin == Vec3::ZERO {
                continue;
            }
            // Existing supports must wake even when a departing lift has no incoming TOI.
            let kinematic = slot.body_type() == BodyType::Kinematic;
            if kinematic && let Some(ids) = self.broad.supports.get(body.index as usize) {
                self.broad.wakes.bodies.extend_from_slice(ids);
            }
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let a = sh.data();
                if a.is_sensor || a.shape.is_empty() {
                    continue;
                }
                let bounds = self.s.bounds(sh);
                // New rigid overlaps go through discrete filtering and hooks before waking.
                #[cfg(feature = "articulation")]
                if kinematic {
                    self.s.trees.collect_wakes(
                        &mut self.broad.wakes.trees,
                        a.filter,
                        self.s.config.speculative_distance,
                        |other| bounds.intersects(other),
                    );
                }
                let anchor = fixture_origin(&b, a);
                let source = LocalFrameCollider3d::new(&b, a, anchor);
                let ta = source.pose;
                let arm = b.rotation.rotate(a.local_transform.p - b.center);
                let area = if spin == Vec3::ZERO {
                    bounds.union(Aabb3::new(bounds.min + d, bounds.max + d))
                } else {
                    let local = a.shape.compute_aabb(Transform3::default());
                    let e =
                        Vec3::splat(arm.length() + local.min.abs().max(local.max.abs()).length());
                    b.com().conservative_world_aabb(Aabb3::new(
                        d.min(Vec3::ZERO) - e,
                        d.max(Vec3::ZERO) + e,
                    ))
                };
                let mut error = None;
                self.layers.sleeping.snapshot().query_shapes(
                    &self.s.shapes,
                    area,
                    a.filter,
                    mode,
                    |i| {
                        let other = self.s.by_index(i);
                        let Ok(slot) = self.s.slot(other.owner) else {
                            return;
                        };
                        let c = other.data();
                        if slot.set_index < FIRST_SLEEPING_SET
                            || (slot.shape_count > 1 && !self.s.bounds(other).intersects(area))
                            || c.is_sensor
                            || self.s.ignored.contains(sh.owner, other.owner)
                            || !a.filter.matches(c.filter)
                        {
                            return;
                        }
                        let (x, y) = if id < other.id {
                            (sh, other)
                        } else {
                            (other, sh)
                        };
                        if !filter.should_collide(
                            x.id,
                            x.owner,
                            x.data().user_data,
                            y.id,
                            y.owner,
                            y.data().user_data,
                        ) {
                            return;
                        }
                        let target = LocalFrameCollider3d::new(self.s.sim(slot), c, anchor);
                        let tb = target.pose;
                        if self.s.passage.ignores(id, other.owner)
                            || self.s.passage.behind_surface(
                                id,
                                source.surface,
                                source.plane(),
                                target.shape(c),
                                tb,
                                self.s.config.linear_slop,
                            )
                        {
                            return;
                        }
                        let mut pending_sensor = None;
                        geom::visit_pivot_hits_3d(
                            target.shape(c),
                            tb,
                            -d,
                            Vec3::ZERO,
                            Vec3::ZERO,
                            source.shape(a),
                            ta,
                            spin,
                            arm,
                            1.,
                            mode,
                            |hit| {
                                if hit.status != ShapeCastStatus::IterationCap
                                    && (hit.status != ShapeCastStatus::Hit
                                        || hit
                                            .contact_normal
                                            .dot(d + spin.cross(arm + (hit.witness_target - ta.p)))
                                            <= 0.)
                                {
                                    return;
                                }
                                if let Some(h) = hooks
                                    && hooks::accepts(h, x.data(), y.data())
                                {
                                    let edit = match SolverContact3d::from_slots(
                                        x,
                                        y,
                                        if x.id == id {
                                            hit.contact_normal
                                        } else {
                                            -hit.contact_normal
                                        },
                                        hit.separation,
                                        [x, y].map(|slot| {
                                            if slot.id == id {
                                                subshape_material(slot.data(), hit.subshape)
                                            } else {
                                                slot.data().material_id
                                            }
                                        }),
                                        &self.s.materials,
                                        self.combiners,
                                    ) {
                                        Ok(mut edit) => {
                                            edit.subshapes[0] = [x, y].map(|slot| {
                                                if slot.id == id {
                                                    ccd::contact_subshape(&a.shape, hit.subshape)
                                                } else {
                                                    0
                                                }
                                            });
                                            edit.positions[0] = anchor
                                                .offset(hit.witness_target + d * hit.fraction);
                                            edit
                                        }
                                        Err(e) => {
                                            error = Some(e);
                                            return;
                                        }
                                    };
                                    match self.broad.hook_cache.apply(
                                        h,
                                        edit,
                                        if a.shape.is_concave() {
                                            8 + hit.subshape as usize
                                        } else {
                                            0
                                        },
                                        self.s.passage.get(edit.shapes),
                                    ) {
                                        Ok(e) if e.solves() => {}
                                        Ok(e) => {
                                            if kinematic && let Some(event) = e.sensor_event() {
                                                pending_sensor = Some((hit.fraction, event));
                                            }
                                            return;
                                        }
                                        Err(e) => {
                                            error = Some(e);
                                            return;
                                        }
                                    }
                                }
                                self.broad.wakes.bodies.push(other.owner);
                            },
                        );
                        // Multiple primitives can report the same shape pair.
                        if let Some((time, event)) = pending_sensor {
                            self.broad.hook_cache.swept_sensors.push((
                                time,
                                event,
                                ccd::SensorLeg::Wake(body),
                            ));
                        }
                    },
                );
                if let Some(e) = error {
                    return Err(e);
                }
            }
        }
        self.preflight_wakes()?;
        self.commit_wakes()
    }
}

impl Broad {
    // Match DynamicBvh4's directed cross-layer pairs and undirected self pairs.
    // Only the joined, canonical stream is allowed to touch the pair table.
    fn query_moved<P: WorldPos3>(
        &mut self,
        source: &DynamicBvh4_3d,
        target: Option<&Bvh4Tree3d>,
        mode: SimdMode,
        scheduler: &dyn TaskScheduler,
        bodies: BodyStorageView<'_, P>,
        budget: Option<usize>,
    ) -> Res<bool> {
        let moved = source.moved_proxies();
        let bounded = budget.is_some();
        let limit = budget.unwrap_or(usize::MAX);
        let distinct = |a, b| a != b && bodies.by_index(a).owner != bodies.by_index(b).owner;
        let other = target.unwrap_or_else(|| source.committed());
        if moved.is_empty()
            || other.leaf_count() == 0
            || !source
                .committed()
                .root_filter()
                .matches(other.root_filter())
        {
            self.found.clear();
            return Ok(true);
        }
        // Both schedulers use dual-tree traversal for a full publication. Split
        // the canonical sort, never the traversal into N redundant leaf probes.
        if moved.len() == source.committed().leaf_count() {
            self.found.clear();
            let collect = |a, b| {
                if distinct(a, b) {
                    if self.found.len() >= limit {
                        return false;
                    }
                    self.found.push((a, b));
                }
                true
            };
            let complete = if target.is_some() {
                source.committed().query_cross_pairs_with(other, collect)
            } else {
                source.committed().query_self_pairs_with(collect)
            };
            if !complete {
                self.found.clear();
                return Ok(false);
            }
            let mid = self.found.len().div_ceil(2);
            let scratch = &mut self.query_chunks[0];
            if self.found.len() >= 64
                && scheduler.worker_count() > 1
                && (!bounded || mid <= scratch.capacity())
            {
                let (a, b) = self.found.split_at_mut(mid);
                for_each_dense_chunk(
                    &mut [a, b],
                    1,
                    TaskKind::TreeRebuild,
                    scheduler,
                    |_, runs| {
                        for run in runs {
                            run.sort_unstable();
                        }
                    },
                )?;
                scratch.clear();
                scratch.extend_from_slice(&self.found[..mid]);
                let (mut left, mut right) = (0, mid);
                while left < mid {
                    let dst = left + right - mid;
                    if right < self.found.len() && self.found[right] < scratch[left] {
                        self.found[dst] = self.found[right];
                        right += 1;
                    } else {
                        self.found[dst] = scratch[left];
                        left += 1;
                    }
                }
            } else {
                self.found.sort_unstable();
            }
            self.found.dedup();
            return Ok(true);
        }
        // Sparse self queries can visit a pair twice. Apply exactly the same
        // owner filter and bounds in each worker and in the pooled retry.
        let collect = |range: ::core::ops::Range<usize>, out: &mut Vec<(u32, u32)>| {
            out.clear();
            let mut complete = true;
            for &id in &moved[range] {
                let Some(slot) = source.leaf_for_proxy(id) else {
                    continue;
                };
                let leaf = &source.committed().leaves()[slot];
                let a = leaf.leaf_id;
                other.query_aabb_with(leaf.bounds, leaf.filter, mode, |b| {
                    if !distinct(a, b) {
                        return;
                    }
                    if bounded
                        && (out.len() >= out.capacity() || out.len() >= limit.saturating_mul(2))
                    {
                        complete = false;
                    } else if target.is_some() || a < b {
                        out.push((a, b));
                    } else {
                        out.push((b, a));
                    }
                });
                if !complete {
                    break;
                }
            }
            complete
        };
        self.found.clear();
        let mut pooled = true;
        if moved.len() >= 128 && scheduler.worker_count() > 1 {
            let width = moved.len().div_ceil(self.query_chunks.len()).max(64);
            let overflow = ::core::sync::atomic::AtomicBool::new(false);
            let chunks = &mut self.query_chunks[..moved.len().div_ceil(width)];
            for_each_dense_chunk(chunks, 1, TaskKind::TreeRebuild, scheduler, |base, outs| {
                for (i, out) in outs.iter_mut().enumerate() {
                    let start = (base + i) * width;
                    if !collect(start..(start + width).min(moved.len()), out) {
                        overflow.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                }
            })?;
            pooled = overflow.into_inner();
            if !pooled {
                for out in chunks {
                    if bounded && out.len() > self.found.capacity() - self.found.len() {
                        self.found.clear();
                        return Ok(false);
                    }
                    self.found.append(out);
                }
            }
        }
        if pooled && !collect(0..moved.len(), &mut self.found) {
            self.found.clear();
            return Ok(false);
        }
        self.found.sort_unstable();
        self.found.dedup();
        if self.found.len() > limit {
            self.found.clear();
            return Ok(false);
        }
        Ok(true)
    }
}
