use super::*;

impl HullBounds {
    fn reserve(&mut self, slots: usize, live: usize) -> Res {
        reserve(&mut self.slots, slots)?;
        reserve(&mut self.active, live)
    }

    fn prepare<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        keys: &[PairKey],
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        self.active.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slots.clear();
            self.epoch = 1;
        }
        if keys.is_empty() {
            return Ok(());
        }
        self.reserve(
            s.shapes.len(),
            s.ids.shape.live_count().min(keys.len().saturating_mul(2)),
        )?;
        if self.slots.len() < s.shapes.len() {
            self.slots.resize(s.shapes.len(), (0, 0));
        }
        for key in keys {
            let (x, y) = key.shapes();
            let a = s.by_index(x).data().shape.baked();
            let b = s.by_index(y).data().shape.baked();
            if !uses_local_hull_aabb(a, b) {
                continue;
            }
            for (id, shape) in [(x, a), (y, b)] {
                if !matches!(shape, Shape3d::ConvexHull(_)) {
                    continue;
                }
                let (epoch, slot) = &mut self.slots[id as usize];
                if *epoch == self.epoch {
                    continue;
                }
                *epoch = self.epoch;
                *slot = self.active.len() as u32;
                self.active.push((id, [DVec3::ZERO; 2]));
            }
        }
        for_each_dense_chunk(
            &mut self.active,
            64,
            TaskKind::NarrowPhaseCollide,
            scheduler,
            |_, chunk| {
                for (id, bounds) in chunk {
                    let sh = s.by_index(*id);
                    let d = sh.data();
                    if let Shape3d::ConvexHull(h) = d.shape.baked()
                        && let Ok(slot) = s.slot(sh.owner)
                    {
                        *bounds = h.rotated_bounds(s.sim(slot).rotation * d.local_transform.q);
                    }
                }
            },
        )
    }
}

impl Broad {
    pub(in crate::world) fn reserve_hull_bounds(&mut self, slots: usize, live: usize) -> Res {
        reserve(&mut self.awake_rots, slots.max(live))?;
        self.hull_bounds.reserve(slots, live)
    }

    pub(in crate::world) fn clear_sat_cache(&mut self) {
        self.hull_bounds.active.clear();
        for block in &mut self.blocks[..self.sat_keys.len().div_ceil(BLOCK)] {
            block.axes.clear();
            block.boxes.clear();
        }
        self.sat_keys.clear();
    }

    fn move_sat(&mut self, from: usize, to: Option<usize>) {
        let src = &mut self.blocks[from / BLOCK];
        let axis = src.axes.get_mut(from % BLOCK).and_then(Option::take);
        // Empty and moving pairs never read the manifold buffer.
        let memo = src.boxes.get_mut(from % BLOCK).and_then(Option::take);
        if let Some(i) = to {
            let dst = &mut self.blocks[i / BLOCK];
            if axis.is_some() {
                dst.axes.resize(BLOCK, None);
                dst.axes[i % BLOCK] = axis;
            }
            if let Some(memo) = memo {
                dst.boxes.resize(BLOCK, None);
                dst.boxes[i % BLOCK] = Some(memo);
                if memo.has_patch {
                    let patch = self.blocks[from / BLOCK].patches[from % BLOCK];
                    self.blocks[i / BLOCK].save_patch(i % BLOCK, patch);
                }
            }
        }
    }

    // Matching indices are monotone in both sorted lists. Left moves can be
    // consumed in order, right moves in reverse, without staging whole patches.
    pub(super) fn remap_sat(&mut self) {
        if self.sat_keys.is_empty() || self.sat_keys == self.candidates {
            return;
        }
        let mut new = 0;
        for old in 0..self.sat_keys.len() {
            let key = self.sat_keys[old];
            while self.candidates.get(new).is_some_and(|&k| k < key) {
                new += 1;
            }
            if self.candidates.get(new) != Some(&key) {
                self.move_sat(old, None);
                continue;
            }
            if new < old {
                self.move_sat(old, Some(new));
            }
            if new > old {
                self.right_shifts.push((old, new));
            }
            new += 1;
        }
        while let Some((old, new)) = self.right_shifts.pop() {
            self.move_sat(old, Some(new));
        }
        self.sat_keys.clone_from(&self.candidates);
    }

    // Keep the persistent pair table and dirty proxy lists for the retry.
    pub(in crate::world) fn discard_step_scratch(&mut self) {
        self.clear_sat_cache();
        self.awake_rots.clear();
        self.candidates.clear();
        self.candidate_mask.clear();
        self.moved.clear();
        self.found.clear();
        for chunk in &mut self.query_chunks {
            chunk.clear();
        }
        self.wakes.clear();
        self.wakes.sets.clear();
        self.wakes.pairs.clear();
        self.next.clear();
    }

    pub(in crate::world) fn sync_suppressed(&mut self, links: &[Link]) {
        // Sleep retains a subset and body teardown swap-removes. Every insertion
        // (including waking a slab) invalidates even if the net length is unchanged.
        if self.link_order.len != links.len() {
            self.link_order = Default::default();
        }
        if self.link_order.suppressed_dirty {
            self.suppressed.clear();
            self.suppressed.extend(
                links
                    .iter()
                    .filter(|j| !j.desc.collide_connected)
                    .map(|j| sorted(j.desc.body_a, j.desc.body_b)),
            );
            self.suppressed.sort_unstable();
            self.link_order.len = links.len();
            self.link_order.suppressed_dirty = false;
        }
    }

    #[inline(always)]
    pub(in crate::world) fn compact_keys(&mut self) {
        if self.dirty_keys {
            self.keys.retain(|k| self.table.find(*k).is_some());
            self.keys.sort_unstable();
            self.keys.dedup();
            self.dirty_keys = false;
        }
    }
    pub(in crate::world) fn partition(&mut self, pairs: usize) -> Res<usize> {
        let n = pairs.div_ceil(BLOCK);
        if n >= 1 << 31 {
            return Err(PhysicsError::CapacityExceeded);
        }
        if n > self.blocks.len() {
            let add = n - self.blocks.len();
            self.blocks
                .try_reserve(add)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            while self.blocks.len() < n {
                let mut manifolds = Vec::new();
                manifolds
                    .try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut mesh = Vec::new();
                mesh.try_reserve_exact(8)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut hits = Vec::new();
                let mut hooked_hits = Vec::new();
                reserve(&mut hooked_hits, BLOCK)?;
                hits.try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut seams = Vec::new();
                seams
                    .try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut axes = Vec::new();
                reserve(&mut axes, BLOCK)?;
                let mut boxes = Vec::new();
                reserve(&mut boxes, BLOCK)?;
                let mut patches = Vec::new();
                reserve(&mut patches, BLOCK)?;
                let mut triangle_cache = Vec::new();
                triangle_cache
                    .try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut predictions = Vec::new();
                predictions
                    .try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                self.blocks.push(NarrowBlock {
                    manifolds,
                    mesh,
                    predictions,
                    hits,
                    hooked_hits,
                    seams,
                    boxes,
                    patches,
                    axes,
                    triangle_cache,
                    ..Default::default()
                });
            }
        }
        self.offsets.clear();
        self.offsets
            .try_reserve(n.saturating_add(1))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.offsets.extend((0..n).map(|i| i * BLOCK));
        self.offsets.push(pairs);
        if self.candidate_mask.capacity() < pairs {
            reserve(&mut self.candidate_mask, pairs)?;
        }
        reserve(&mut self.seam_entries, pairs.saturating_mul(8))?;
        reserve(&mut self.seams, pairs.saturating_mul(8))?;
        reserve(&mut self.merge_pair_offsets, n.saturating_add(1))?;
        reserve(&mut self.end_flags, pairs)?;
        reserve(&mut self.retiring, pairs)?;
        reserve(&mut self.transitions, pairs)?;
        reserve(&mut self.wakes.sets, pairs.min(256))?;
        reserve(&mut self.wakes.pairs, pairs)?;
        reserve(&mut self.sat_keys, pairs)?;
        reserve(&mut self.right_shifts, pairs)?;
        reserve(&mut self.mesh_cache_keys, pairs)?;
        reserve(&mut self.mesh_cache_scratch, pairs)?;
        Ok(n)
    }
    pub(in crate::world) fn modified(&self, index: usize) -> Option<&SolverContact3d> {
        override_at(&self.override_indices, &self.override_pool, index)
    }
    pub(in crate::world) fn manifold(&self, index: usize) -> &Manifold3d {
        &self.blocks[index / BLOCK_STRIDE].manifolds[index % BLOCK_STRIDE]
    }
}

impl<P: WorldPos3> World3dCore<P> {
    // Simulate discovery from each newly awake island while all proxies are
    // still in the sleeping layer. Walls cannot extend the wake closure.
    fn preflight_detection(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        limit: usize,
    ) -> Res {
        let s = &self.s;
        let b = &mut self.broad;
        b.wakes.sets.clear();
        b.wakes.pairs.clear();
        for &id in &b.wakes.bodies {
            b.wakes.sets.push(s.slot(id)?.set_index);
        }
        b.wakes.sets.sort_unstable();
        b.wakes.sets.dedup();
        let tree = self.layers.sleeping.committed();
        let mode = s.config.simd_mode;
        let mut index = 0;
        while index < b.wakes.sets.len() {
            let set = b.wakes.sets[index];
            index += 1;
            let slab = s.sets.sleeping_directory()[(set - FIRST_SLEEPING_SET) as usize]
                .as_ref()
                .ok_or(BAD)?;
            for body in &slab.bodies {
                let mut cursor = body.head;
                while let Some(id) = cursor {
                    let sh = s.shape(id)?;
                    cursor = sh.next;
                    if sh.data().shape.is_empty() {
                        continue;
                    }
                    let area = s.bounds(sh);
                    let mask = sh.data().filter;
                    let start = b.wakes.pairs.len();
                    let mut overflow = false;
                    tree.query_shapes(&s.shapes, area, mask, mode, |i| {
                        let other = s.by_index(i);
                        if other.owner == body.id
                            || !mask.matches(other.data().filter)
                            || !area.intersects(s.bounds(other))
                        {
                            return;
                        }
                        let key = PairKey::new(id.index, i);
                        // Parked sensor overlaps already occupy candidate slots.
                        if b.candidates.binary_search(&key).is_ok() || b.wakes.pairs.contains(&key)
                        {
                            return;
                        }
                        if b.wakes.pairs.len() >= limit.saturating_sub(b.candidates.len()) {
                            overflow = true;
                        } else {
                            b.wakes.pairs.push(key);
                        }
                    });
                    if overflow {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    for key in &b.wakes.pairs[start..] {
                        let (x, y) = key.shapes();
                        if s.by_index(x).data().is_sensor || s.by_index(y).data().is_sensor {
                            continue;
                        }
                        b.preview.collide(
                            s,
                            ::core::slice::from_ref(key),
                            None,
                            false,
                            &[],
                            self.layers.static_tree.committed(),
                            &b.suppressed,
                            false,
                            filter,
                            None,
                            dt,
                        )?;
                        if b.preview.hits.is_empty() {
                            continue;
                        }
                        let owner = s.by_index(if x == id.index { y } else { x }).owner;
                        let other = s.slot(owner)?.set_index;
                        if other >= FIRST_SLEEPING_SET && !b.wakes.sets.contains(&other) {
                            b.wakes.sets.push(other);
                        }
                    }
                }
            }
        }
        let mut plan = ::core::mem::take(&mut self.pools.plan);
        plan.clear();
        for &set in &b.wakes.sets {
            let slab = s.sets.sleeping_directory()[(set - FIRST_SLEEPING_SET) as usize]
                .as_ref()
                .ok_or(BAD)?;
            plan.wake(s, s.slot(slab.bodies[0].id)?)?;
        }
        let result = plan.check(self);
        self.pools.plan = plan;
        result
    }
    // Only used if fat overlaps exhausted the reserved cache. Each awake
    // pair is visited once, independently of which proxy moved. Never charge
    // storage for a loose overlap or for two fixtures of the same body.
    fn collect_tight_pairs(&mut self, limit: usize) -> Res {
        let s = &self.s;
        let layers = &self.layers;
        let mode = s.config.simd_mode;
        let candidates = &mut self.broad.candidates;
        candidates.clear();
        let roots = spatial::Roots {
            state: s,
            early_exclusions: self.limits.is_none().then_some(&self.broad.suppressed),
            layers,
            proxies: &self.proxies_by_shape,
        };
        let mut accept = |a: u32, b: u32| {
            s.by_index(a).owner == s.by_index(b).owner
                || roots
                    .collect(&[PairKey::new(a, b)], candidates, limit)
                    .is_ok()
        };
        let awake = layers.awake.committed();
        if !awake.query_self_pairs_with(&mut accept)
            || !awake.query_cross_pairs_with(layers.sleeping.committed(), &mut accept)
            || !awake.query_cross_pairs_with(layers.static_tree.committed(), &mut accept)
        {
            return Err(PhysicsError::CapacityExceeded);
        }
        if !s.chunks.entries.is_empty() {
            for leaf in awake.leaves() {
                let mut complete = true;
                s.chunks.visit(
                    chunk_search(leaf.bounds, s.config.speculative_distance),
                    leaf.filter,
                    mode,
                    |b| {
                        complete = complete && accept(leaf.leaf_id, b);
                    },
                );
                if !complete {
                    return Err(PhysicsError::CapacityExceeded);
                }
            }
        }
        candidates.sort_unstable();
        Ok(())
    }
    pub(in crate::world) fn detect(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        self.s.materialize_moves();
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            if self.articulation_loop_count() != 0 {
                self.close_loop_wakes()?;
            }
            self.preflight_trees(dt, true)?;
        }
        self.broad.hook_cache.clear();
        let compacted = self.s.contacts.compact();
        if compacted {
            self.broad.contact_index.reset();
        }
        let mutated = compacted
            || ::core::mem::take(&mut self.broad.contacts_mutated)
            || ::core::mem::take(&mut self.s.contacts.mutated);
        self.broad.persistent_contacts = false;
        self.wake_swept(dt, filter, hooks)?;
        self.s.materialize_moves();
        self.wake_custom_supports()?;
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            self.publish_with(scheduler)?;
            // Articulation support probes and row generation both binary-search
            // the start poses. Each preceding wake batch may have appended rows.
            self.s.materialize_moves();
            self.wake_tree_swept(dt, filter, hooks)?;
            if self.s.trees.any_awake() {
                self.s.materialize_moves();
                let pair_limit = self.limits.map_or(usize::MAX, |v| v.2);
                self.s.tree_rows_with_bvh(
                    &self.layers,
                    trees::Policy {
                        filter,
                        hooks,
                        combiners: self.combiners,
                        pairs: pair_limit,
                    },
                )?;
                self.wake_tree_contacts()?;
            } else {
                self.s.trees.pairs_emitted = 0;
            }
        }
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            self.close_support_wakes()?;
        }
        let mut unchanged;
        let mut persistent;
        let mut parallel_begin_ready;
        let mut has_begin;
        loop {
            self.s.materialize_moves();
            self.publish_with(scheduler)?;
            unchanged = true;
            parallel_begin_ready = false;
            has_begin = false;
            let limit = self.limits.map_or(usize::MAX, |v| v.2);
            // After publication, only leaves requeued by a full pair cache
            // can remain pending. Tight tests also cover stationary proxies.
            self.broad.sync_suppressed(&self.s.links);
            let refined = self.layers.awake.has_pending() || self.layers.aggregates.any();
            if self.layers.awake.has_pending() {
                self.collect_tight_pairs(limit)?;
            } else if self.layers.aggregates.any() {
                self.refine_roots(limit, scheduler)?;
            } else {
                let b = &mut self.broad;
                b.compact_keys();
                // Fat bounds only accelerate discovery. Expose the same tight pairs
                // to capacity checks, filters, scheduling and logging after a refit.
                b.candidates.clear();
                let parallel_filter = scheduler.worker_count() > 1
                    && b.keys.len() >= self.s.config.min_parallel_color_constraints.max(256)
                    && (self.limits.is_none() || b.keys.len() <= b.candidate_mask.capacity());
                if parallel_filter {
                    b.candidate_mask.resize(b.keys.len(), 0);
                    let s = &self.s;
                    let layers = &self.layers;
                    let proxies = &self.proxies_by_shape;
                    let keys = &b.keys;
                    for_each_dense_chunk(
                        &mut b.candidate_mask,
                        256,
                        TaskKind::NarrowPhaseCollide,
                        scheduler,
                        |base, flags| {
                            let tight = |i: u32| -> (Aabb3, u8) {
                                let sh = s.by_index(i);
                                let tree = layers.tree(sh.proxy_owner);
                                let inactive_flag = u8::from(sh.proxy_owner.cold());
                                let aabb = proxies[i as usize]
                                    .and_then(|p| tree.proxy(p))
                                    .map_or_else(|| s.bounds(sh), |p| p.tight_aabb);
                                (aabb, inactive_flag)
                            };
                            for (j, flag) in flags.iter_mut().enumerate() {
                                let (x, y) = keys[base + j].shapes();
                                let (ax, ix) = tight(x);
                                let (ay, iy) = tight(y);
                                *flag = u8::from(ax.intersects(ay)) | ((ix + iy) << 1);
                            }
                        },
                    )?;
                    for (&key, &flag) in b.keys.iter().zip(&b.candidate_mask) {
                        self.profile.inactive_touches += (flag >> 1) as usize;
                        if flag & 1 != 0 {
                            if b.candidates.len() == limit {
                                return Err(PhysicsError::CapacityExceeded);
                            }
                            b.candidates.push(key);
                        }
                    }
                } else {
                    let mut tight = |i| {
                        let sh = self.s.by_index(i);
                        let tree = self.layers.tree(sh.proxy_owner);
                        self.profile.inactive_touches += usize::from(sh.proxy_owner.cold());
                        self.proxies_by_shape[i as usize]
                            .and_then(|p| tree.proxy(p))
                            .map_or_else(|| self.s.bounds(sh), |p| p.tight_aabb)
                    };
                    for &key in &b.keys {
                        let (x, y) = key.shapes();
                        if tight(x).intersects(tight(y)) {
                            if b.candidates.len() == limit {
                                return Err(PhysicsError::CapacityExceeded);
                            }
                            b.candidates.push(key);
                        }
                    }
                }
            }
            let b = &mut self.broad;
            let refined_len = b.candidates.len();
            if !b.parked_sensors.is_empty() {
                // Parked pairs have two inactive endpoints, disjoint from the
                // awake pair stream. Check capacity before extending scratch.
                if b.parked_sensors.len() > limit.saturating_sub(b.candidates.len()) {
                    return Err(PhysicsError::CapacityExceeded);
                }
                b.candidates.extend_from_slice(&b.parked_sensors);
                b.candidates.sort_unstable();
            }
            // Hook sensors have no permanent sensor proxy. Recheck parked
            // overlaps until separation or a change in hook policy.
            if !self.s.sensors.prev.is_empty() && !self.s.sets.sleeping_directory().is_empty() {
                for e in &self.s.sensors.prev {
                    #[cfg(feature = "articulation")]
                    if e.sensor_shape.generation & 1 == 0 || e.visitor_shape.generation & 1 == 0 {
                        continue;
                    }
                    if self.s.slot(e.sensor_body)?.set_index != SET_AWAKE
                        && self.s.slot(e.visitor_body)?.set_index != SET_AWAKE
                        && !self.s.shape(e.sensor_shape)?.data().is_sensor
                    {
                        b.candidates
                            .push(PairKey::new(e.sensor_shape.index, e.visitor_shape.index));
                    }
                }
                b.candidates.sort_unstable();
                b.candidates.dedup();
                if b.candidates.len() > limit {
                    return Err(PhysicsError::CapacityExceeded);
                }
            }
            if !self.s.ids.planes.is_empty() {
                for body in &self.s.sets.awake_set.sims {
                    self.s.plane_pairs(body, &mut b.candidates, limit)?;
                }
                b.candidates.sort_unstable();
            }
            #[cfg(feature = "articulation")]
            if self
                .s
                .trees
                .pairs_emitted
                .saturating_add(b.candidates.len())
                > limit
            {
                return Err(PhysicsError::CapacityExceeded);
            }
            b.wakes.bodies.clear();
            b.next.clear();
            let s = &mut self.s;
            let prefiltered = self.limits.is_none() && refined && refined_len == b.candidates.len();
            let n = b.partition(b.candidates.len())?;
            b.remap_sat();
            if P::DOUBLE {
                b.hull_bounds.prepare(s, &b.candidates, scheduler)?;
            } else {
                b.hull_bounds.active.clear();
            }
            let awake_sims = &s.sets.awake_set.sims;
            let rot_len = if b.candidates.is_empty() {
                0
            } else if self.limits.is_some() {
                awake_sims.len().min(b.awake_rots.capacity())
            } else {
                if b.awake_rots.capacity() < awake_sims.len() {
                    reserve(&mut b.awake_rots, awake_sims.len())?;
                }
                awake_sims.len()
            };
            b.awake_rots.resize(rot_len, Mat3::IDENTITY);
            let to_mat = |q: Quat| {
                if q == Quat::IDENTITY {
                    Mat3::IDENTITY
                } else {
                    Mat3::from_quat(q)
                }
            };
            if rot_len >= 256 && scheduler.worker_count() > 1 {
                for_each_dense_chunk(
                    &mut b.awake_rots,
                    128,
                    TaskKind::NarrowPhaseCollide,
                    scheduler,
                    |base, chunk| {
                        for (j, dst) in chunk.iter_mut().enumerate() {
                            *dst = to_mat(awake_sims[base + j].rotation);
                        }
                    },
                )?;
            } else {
                for (dst, sim) in b.awake_rots.iter_mut().zip(awake_sims) {
                    *dst = to_mat(sim.rotation);
                }
            }
            let hull_bounds = P::DOUBLE.then_some(&b.hull_bounds);
            let awake_rots = &b.awake_rots[..];
            if b.has_mesh_cache && b.mesh_cache_keys != b.candidates {
                // Remap persistent TriMesh candidate caches by PairKey so candidate
                // insertions/removals never thrash QBVH4 caches on slot shifts.
                b.mesh_cache_scratch.clear();
                let old_blocks = b.mesh_cache_keys.len().div_ceil(BLOCK).min(b.blocks.len());
                for (block_idx, block) in b.blocks[..old_blocks].iter_mut().enumerate() {
                    let base = block_idx * BLOCK;
                    for (slot, entry) in block.triangle_cache.iter_mut().enumerate() {
                        let i = base + slot;
                        // A changed suffix need not move unchanged mesh pairs.
                        if b.mesh_cache_keys.get(i) == b.candidates.get(i) {
                            continue;
                        }
                        if let Some((ids, cache)) = entry.take()
                            && let Some(&key) = b.mesh_cache_keys.get(i)
                        {
                            b.mesh_cache_scratch.push((key, ids, cache));
                        }
                    }
                }
                let mut new_i = 0;
                for (old_key, ids, cache) in b.mesh_cache_scratch.drain(..) {
                    while new_i < b.candidates.len() && b.candidates[new_i] < old_key {
                        new_i += 1;
                    }
                    if new_i < b.candidates.len() && b.candidates[new_i] == old_key {
                        let block = &mut b.blocks[new_i / BLOCK];
                        let slot = new_i % BLOCK;
                        if block.triangle_cache.len() <= slot {
                            block.triangle_cache.resize_with(BLOCK, || None);
                        }
                        block.triangle_cache[slot] = Some((ids, cache));
                        new_i += 1;
                    }
                }
                b.mesh_cache_keys.clone_from(&b.candidates);
            }
            let keys = &b.candidates;
            let suppressed = &b.suppressed;
            let reuse = !mutated
                && s.contacts.delta.is_empty()
                && s.config.enable_warm_starting
                && keys.len() == s.contacts.pairs.len();
            let clock = self.profile.clock;
            let block_chunk = if keys.len() < s.config.min_parallel_color_constraints {
                n.max(1)
            } else if b.has_mesh_cache {
                1
            } else {
                2
            };
            let offsets = &b.offsets;
            let collision = for_each_dense_chunk(
                &mut b.blocks[..n],
                block_chunk,
                TaskKind::NarrowPhaseCollide,
                scheduler,
                |block_base, blocks| {
                    for (local_i, block) in blocks.iter_mut().enumerate() {
                        let idx = block_base + local_i;
                        let lo = offsets[idx];
                        let hi = offsets[idx + 1];
                        block.error = block
                            .collide(
                                s,
                                &keys[lo..hi],
                                hull_bounds,
                                true,
                                awake_rots,
                                self.layers.static_tree.committed(),
                                suppressed,
                                prefiltered,
                                filter,
                                clock,
                                dt,
                            )
                            .err();
                        block.persistent = reuse
                            && block.error.is_none()
                            && block.persistent_pairs(
                                &s.contacts.pairs[lo..hi],
                                &s.contacts,
                                s.config.warm_start_anchor_tol_sq(),
                            );
                    }
                },
            );
            // Register even partially processed blocks so an aborted step clears them.
            if b.sat_keys.is_empty() && b.blocks[..n].iter().any(|block| !block.axes.is_empty()) {
                b.sat_keys.clone_from(&b.candidates);
            }
            collision?;
            if !b.has_mesh_cache && b.blocks[..n].iter().any(|block| block.has_mesh) {
                b.has_mesh_cache = true;
                b.mesh_cache_keys.clone_from(&b.candidates);
            }
            persistent = reuse && b.blocks[..n].iter().all(|block| block.persistent);
            self.profile.mark(1);
            self.profile.candidates = keys.len();
            self.profile.active = 0;
            self.profile.box_nanos = 0;
            self.profile.box_pairs = 0;
            self.profile.recycled_boxes = 0;
            self.profile.refreshed_slabs = 0;
            self.profile.tight = 0;
            self.profile.penetration = 0.;
            if let Some(err) = b.blocks[..n].iter().find_map(|block| block.error) {
                return Err(err);
            }
            let mut first_seam_target: Option<ShapeId> = None;
            let mut multi_seam_targets = false;
            for block in &b.blocks[..n] {
                if block.multi_seam_targets {
                    multi_seam_targets = true;
                    break;
                }
                if let Some(target) = block.seam_target {
                    match first_seam_target {
                        None => first_seam_target = Some(target),
                        Some(first) if first != target => {
                            multi_seam_targets = true;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            s.sensors.next.clear();
            b.override_pool.clear();
            b.modified_contacts = false;
            // An overlapping rear child can suppress a front child in any block.
            if !s.passage.surfaces.is_empty() {
                for block in &b.blocks[..n] {
                    hooks::latch_passages(s, &block.hits)?;
                }
            }
            if hooks.is_some() || !s.passage.surfaces.is_empty() {
                if n > b.override_indices.len() {
                    b.override_indices.resize_with(n, Vec::new);
                }
                let mut topology_changed = false;
                for (block, indices) in b.blocks[..n].iter_mut().zip(&mut b.override_indices) {
                    let before = block.manifolds.len();
                    hooks::modify(
                        s,
                        &mut b.hook_cache,
                        block,
                        (indices, &mut b.override_pool),
                        hooks,
                        self.combiners,
                    )?;
                    topology_changed |= before != block.manifolds.len();
                }
                if let Some(h) = hooks {
                    for (block, indices) in b.blocks[..n].iter_mut().zip(&mut b.override_indices) {
                        let before = block.manifolds.len();
                        hooks::order_and_pack(
                            s,
                            &mut b.hook_cache,
                            block,
                            indices,
                            &mut b.override_pool,
                            h,
                        )?;
                        topology_changed |= before != block.manifolds.len();
                    }
                }
                b.modified_contacts = !b.override_pool.is_empty();
                persistent &= !topology_changed;
            }
            if multi_seam_targets
                && weld(
                    s,
                    &mut b.blocks[..n],
                    b.modified_contacts
                        .then_some((&mut b.override_indices[..], &mut b.override_pool[..])),
                    &mut b.seam_entries,
                    &mut b.seams,
                    dt,
                )?
            {
                persistent = false;
            }
            // Delay even canonical sorting of live constraints until every
            // capacity check succeeds. A failed retry must preserve their order.
            if !persistent && !s.sets.sleeping_directory().is_empty() {
                for block in &b.blocks[..n] {
                    for &(key, _) in &block.hits {
                        let (x, y) = key.shapes();
                        if s.by_index(x).data().is_sensor || s.by_index(y).data().is_sensor {
                            continue;
                        }
                        let sa = s.slot(s.by_index(x).owner)?;
                        let sc = s.slot(s.by_index(y).owner)?;
                        if [sa, sc].iter().any(|&sl| {
                            sl.body_type() == BodyType::Kinematic
                                && s.state(sl).lin_vel == Vec3::ZERO
                                && s.state(sl).ang_vel == Vec3::ZERO
                                && s.sim(sl).target.is_none()
                        }) {
                            continue;
                        }
                        for i in [x, y] {
                            let id = s.by_index(i).owner;
                            if s.slot(id)?.set_index >= FIRST_SLEEPING_SET {
                                b.wakes.bodies.push(id);
                            }
                        }
                    }
                }
                if !b.wakes.bodies.is_empty() {
                    self.profile.mark(2);
                    b.wakes
                        .bodies
                        .sort_unstable_by_key(|id| ::core::cmp::Reverse(*id));
                    b.wakes.bodies.dedup();
                    if self.limits.is_some() {
                        self.preflight_detection(dt, filter, limit)?;
                    }
                    self.broad.wakes.bodies.reverse();
                    self.commit_wakes()?;
                    self.close_support_wakes()?;
                    continue;
                }
            }
            for block in &mut b.blocks[..n] {
                block.predict_anchors(s, dt)?;
            }
            if let Some(h) = hooks {
                b.hook_cache.notify(h);
            }
            if s.contacts.materialize() {
                b.contact_index.reset();
            }
            s.links.materialize();
            #[cfg(test)]
            {
                b.link_order.links_order_dirty = !s.links.is_sorted_by_key(|j| j.id);
            }
            s.sensors.passes.clear();
            if persistent {
                if b.hook_cache.reports_solved() {
                    b.merge_pair_offsets.clone_from(&b.offsets);
                }
                let pairs = &mut s.contacts.pairs;
                b.transitions.resize(pairs.len(), false);
                let chunk = if pairs.len() < s.config.min_parallel_color_constraints
                    || scheduler.worker_count() <= 1
                {
                    pairs.len().max(1)
                } else {
                    BLOCK * 4
                };
                let transfers = ::core::sync::atomic::AtomicUsize::new(0);
                let any_transition = ::core::sync::atomic::AtomicBool::new(false);
                let anchor_tol_sq = s.config.warm_start_anchor_tol_sq();
                for_each_dense_pair(
                    pairs,
                    &mut b.transitions,
                    chunk,
                    TaskKind::NarrowPhaseCollide,
                    scheduler,
                    |base, pairs, flags| {
                        let mut local_changed = false;
                        let mut moved = 0;
                        // Serial execution can coalesce multiple whole blocks.
                        for (j, (pairs, flags)) in pairs
                            .chunks_mut(BLOCK)
                            .zip(flags.chunks_mut(BLOCK))
                            .enumerate()
                        {
                            let index = base / BLOCK + j;
                            local_changed |= b.blocks[index].refresh(
                                index * BLOCK_STRIDE,
                                pairs,
                                flags,
                                &mut moved,
                                anchor_tol_sq,
                            );
                        }
                        if moved > 0 {
                            transfers.fetch_add(moved, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if local_changed {
                            any_transition.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                    },
                )?;
                self.profile.warm_transfers += transfers.into_inner();
                if any_transition.load(::core::sync::atomic::Ordering::Relaxed) {
                    for (&changed, p) in b.transitions.iter().zip(pairs) {
                        if changed {
                            p.event(
                                &mut self.events,
                                if p.touching {
                                    ContactEventKind::Begin
                                } else {
                                    ContactEventKind::End
                                },
                            );
                        }
                    }
                }
                // Slab offsets need not be dense after retirements. Keep the
                // sparse writes ordered while inline refresh runs in parallel.
                for (index, block) in b.blocks[..n]
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.has_multi_manifold)
                {
                    for (j, &(_, count)) in block.hits.iter().enumerate() {
                        if count == 1 {
                            continue;
                        }
                        let k = index * BLOCK + j;
                        let start = s.contacts.pairs[k].start - index * BLOCK_STRIDE;
                        // The parallel slab proof predates ordered geometry edits.
                        // Re-match edited slabs against the original warm rows.
                        if b.modified_contacts
                            && b.override_indices[index]
                                .get(start)
                                .is_some_and(|&i| i != u32::MAX)
                        {
                            let rows = s.contacts.warm_mut(k);
                            let mut old = [Warm::default(); 8];
                            old[..count].copy_from_slice(rows);
                            self.profile.warm_transfers += migrate_warm(
                                &old[..count],
                                &block.manifolds[start..start + count],
                                rows,
                                anchor_tol_sq,
                                |i| block.prediction(start + i),
                            );
                            self.profile.refreshed_slabs += 1;
                            continue;
                        }
                        for (w, m) in s
                            .contacts
                            .warm_mut(k)
                            .iter_mut()
                            .zip(&block.manifolds[start..start + count])
                        {
                            // IDs, order and live point counts matched. The ordinary
                            // transfer retains loads and clears transient reports.
                            w.reported = [0.; 4];
                            w.bounced = false;
                            w.set_geometry(m);
                        }
                        self.profile.refreshed_slabs += 1;
                    }
                }
            }
            let mut total_hits = 0usize;
            for block in &b.blocks[..n] {
                self.profile.active += block.manifolds.len();
                self.profile.box_nanos += block.box_nanos;
                self.profile.box_pairs += block.box_pairs;
                self.profile.recycled_boxes += block.recycled_boxes;
                self.profile.tight += block.tight;
                self.profile.penetration = max_f32(self.profile.penetration, block.penetration);
                total_hits += block.hits.len();
            }
            if !persistent
                && scheduler.worker_count() > 1
                && total_hits >= s.config.min_parallel_color_constraints.max(1)
            {
                // Pass 1 (serial over n blocks): prefix-sum live contact pair counts
                // and publish any touching sensors in canonical ascending order.
                b.merge_pair_offsets.clear();
                b.merge_pair_offsets.push(0);
                let mut running_pairs = 0usize;
                let mut any_multi_manifold = false;
                for block in &b.blocks[..n] {
                    any_multi_manifold |= block.has_multi_manifold;
                    if !block.has_sensor && !block.has_sleep {
                        running_pairs += block.hits.len();
                    } else {
                        let mut cursor = 0usize;
                        for &(key, count) in &block.hits {
                            let ms = &block.manifolds[cursor..cursor + count];
                            cursor += count;
                            let (x, y) = key.shapes();
                            let a = s.by_index(x);
                            let c = s.by_index(y);
                            let sensor = if a.data().is_sensor {
                                Some(0)
                            } else if c.data().is_sensor {
                                Some(1)
                            } else {
                                None
                            };
                            if let Some(i) = sensor {
                                let [sensor, visitor] = if i == 0 { [a, c] } else { [c, a] };
                                if ms.iter().any(|m| is_touching(m, false)) {
                                    s.sensors.next.push(SensorEvent {
                                        sensor_shape: sensor.id,
                                        visitor_shape: visitor.id,
                                        sensor_body: sensor.owner,
                                        visitor_body: visitor.owner,
                                        entered: true,
                                    });
                                }
                                continue;
                            }
                            if s.slot(a.owner)?.set_index >= FIRST_SLEEPING_SET
                                || s.slot(c.owner)?.set_index >= FIRST_SLEEPING_SET
                            {
                                continue;
                            }
                            running_pairs += 1;
                        }
                    }
                    b.merge_pair_offsets.push(running_pairs);
                }
                // Pass 2 (parallel over disjoint output pair slices): binary-search old
                // pairs once per chunk and transfer warm starts directly in place.
                b.next.pairs.resize(running_pairs, Pair::empty());
                b.transitions.resize(running_pairs, false);
                let any_relink = ::core::sync::atomic::AtomicBool::new(false);
                let all_unchanged = ::core::sync::atomic::AtomicBool::new(true);
                let any_begin = ::core::sync::atomic::AtomicBool::new(false);
                let warm_transfers = ::core::sync::atomic::AtomicUsize::new(0);
                let blocks = &b.blocks[..n];
                let pair_offsets = &b.merge_pair_offsets;
                let old_contacts = &s.contacts;
                let old_pairs = &s.contacts.pairs;
                let enable_warm = s.config.enable_warm_starting;
                let anchor_tol_sq = s.config.warm_start_anchor_tol_sq();
                let state_ref = &*s;
                for_each_dense_pair(
                    &mut b.next.pairs,
                    &mut b.transitions,
                    128,
                    TaskKind::NarrowPhaseCollide,
                    scheduler,
                    |base, out_pairs, out_begin| {
                        let mut block_idx = pair_offsets
                            .partition_point(|&off| off <= base)
                            .saturating_sub(1);
                        let mut skip = base - pair_offsets[block_idx];
                        let mut hit_idx = 0usize;
                        let mut cursor = 0usize;
                        {
                            let blk = &blocks[block_idx];
                            if !blk.has_sensor && !blk.has_sleep && !blk.has_multi_manifold {
                                hit_idx = skip;
                                cursor = skip;
                            } else {
                                while hit_idx < blk.hits.len() {
                                    let (key, count) = blk.hits[hit_idx];
                                    let (x, y) = key.shapes();
                                    let a = state_ref.by_index(x);
                                    let c = state_ref.by_index(y);
                                    let live = !a.data().is_sensor
                                        && !c.data().is_sensor
                                        && state_ref
                                            .slot(a.owner)
                                            .is_ok_and(|sl| sl.set_index < FIRST_SLEEPING_SET)
                                        && state_ref
                                            .slot(c.owner)
                                            .is_ok_and(|sl| sl.set_index < FIRST_SLEEPING_SET);
                                    if live {
                                        if skip == 0 {
                                            break;
                                        }
                                        skip -= 1;
                                    }
                                    cursor += count;
                                    hit_idx += 1;
                                }
                            }
                        }
                        let mut prev = 0usize;
                        let mut local_relink = false;
                        let mut local_unchanged = true;
                        let mut local_begin = false;
                        let mut local_transfers = 0usize;
                        for (out_i, (dst_pair, dst_begin)) in
                            out_pairs.iter_mut().zip(out_begin.iter_mut()).enumerate()
                        {
                            let (key, count, a, c) = loop {
                                while hit_idx >= blocks[block_idx].hits.len() {
                                    block_idx += 1;
                                    hit_idx = 0;
                                    cursor = 0;
                                }
                                let blk = &blocks[block_idx];
                                let (key, count) = blk.hits[hit_idx];
                                let (x, y) = key.shapes();
                                let a = state_ref.by_index(x);
                                let c = state_ref.by_index(y);
                                if blk.has_sensor || blk.has_sleep {
                                    let live = !a.data().is_sensor
                                        && !c.data().is_sensor
                                        && state_ref
                                            .slot(a.owner)
                                            .is_ok_and(|sl| sl.set_index < FIRST_SLEEPING_SET)
                                        && state_ref
                                            .slot(c.owner)
                                            .is_ok_and(|sl| sl.set_index < FIRST_SLEEPING_SET);
                                    if !live {
                                        cursor += count;
                                        hit_idx += 1;
                                        continue;
                                    }
                                }
                                break (key, count, a, c);
                            };
                            let start = block_idx * BLOCK_STRIDE + cursor;
                            let ms = &blocks[block_idx].manifolds[cursor..cursor + count];
                            cursor += count;
                            hit_idx += 1;
                            if out_i == 0 {
                                prev = old_pairs.partition_point(|p| p.key < key);
                            } else {
                                while prev < old_pairs.len() && old_pairs[prev].key < key {
                                    prev += 1;
                                }
                            }
                            let old = old_pairs.get(prev).filter(|p| p.key == key);
                            local_relink |= old.is_none_or(|p| p.count == 0);
                            let was_touching = old.is_some_and(|p| p.touching);
                            let touching = ms.iter().any(|m| is_touching(m, was_touching));
                            local_unchanged &= old.is_some_and(|o| o.touching == touching);
                            let is_begin = touching && !was_touching;
                            *dst_begin = is_begin;
                            local_begin |= is_begin;
                            let mut p = Pair {
                                key,
                                shapes: [a.id, c.id],
                                bodies: [a.owner, c.owner],
                                sensor: None,
                                touching,
                                count: ms.len() as u8,
                                start,
                                storage: Storage::Inline1(Default::default()),
                            };
                            if ms.len() == 1 {
                                let mut warm = Warm::default();
                                let previous = old
                                    .filter(|_| enable_warm)
                                    .map_or(&[][..], |p| old_contacts.warm(p));
                                local_transfers += migrate_warm(
                                    previous,
                                    ms,
                                    ::core::slice::from_mut(&mut warm),
                                    anchor_tol_sq,
                                    |i| blocks[block_idx].prediction(cursor - count + i),
                                );
                                p.storage = Storage::Inline1(warm);
                            }
                            *dst_pair = p;
                        }
                        if local_relink {
                            any_relink.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if !local_unchanged {
                            all_unchanged.store(false, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if local_begin {
                            any_begin.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                        if local_transfers != 0 {
                            warm_transfers.fetch_add(
                                local_transfers,
                                ::core::sync::atomic::Ordering::Relaxed,
                            );
                        }
                    },
                )?;
                b.relink |= any_relink.load(::core::sync::atomic::Ordering::Relaxed);
                unchanged &= all_unchanged.load(::core::sync::atomic::Ordering::Relaxed);
                self.profile.warm_transfers +=
                    warm_transfers.load(::core::sync::atomic::Ordering::Relaxed);
                has_begin = any_begin.load(::core::sync::atomic::Ordering::Relaxed);
                parallel_begin_ready = true;
                // Sparse multi-manifold slab fixup (only blocks with count != 1, in ascending order).
                if any_multi_manifold {
                    for (index, block) in b.blocks[..n].iter().enumerate() {
                        if !block.has_multi_manifold {
                            continue;
                        }
                        let mut out_i = b.merge_pair_offsets[index];
                        let mut cursor = 0usize;
                        let mut prev = 0usize;
                        let mut primed = false;
                        for &(key, count) in &block.hits {
                            let ms = &block.manifolds[cursor..cursor + count];
                            cursor += count;
                            let (x, y) = key.shapes();
                            let a = s.by_index(x);
                            let c = s.by_index(y);
                            if a.data().is_sensor
                                || c.data().is_sensor
                                || s.slot(a.owner)?.set_index >= FIRST_SLEEPING_SET
                                || s.slot(c.owner)?.set_index >= FIRST_SLEEPING_SET
                            {
                                continue;
                            }
                            if count != 1 {
                                if !primed {
                                    prev = s.contacts.pairs.partition_point(|p| p.key < key);
                                    primed = true;
                                } else {
                                    while prev < s.contacts.pairs.len()
                                        && s.contacts.pairs[prev].key < key
                                    {
                                        prev += 1;
                                    }
                                }
                                let old = s.contacts.pairs.get(prev).filter(|p| p.key == key);
                                let warm = b.next.allocate_slab_at(out_i);
                                let previous = old
                                    .filter(|_| s.config.enable_warm_starting)
                                    .map_or(&[][..], |p| s.contacts.warm(p));
                                self.profile.warm_transfers +=
                                    migrate_warm(previous, ms, warm, anchor_tol_sq, |i| {
                                        block.prediction(cursor - count + i)
                                    });
                            }
                            out_i += 1;
                        }
                    }
                }
            } else if !persistent {
                let mut prev = 0;
                let reporting = b.hook_cache.reports_solved();
                b.merge_pair_offsets.clear();
                b.merge_pair_offsets.push(0);
                for (index, block) in b.blocks[..n].iter().enumerate() {
                    let mut cursor = 0;
                    for &(key, count) in &block.hits {
                        let start = index * BLOCK_STRIDE + cursor;
                        let ms = &block.manifolds[cursor..cursor + count];
                        cursor += count;
                        let (x, y) = key.shapes();
                        let a = s.by_index(x);
                        let c = s.by_index(y);
                        let sensor = if a.data().is_sensor {
                            Some(0)
                        } else if c.data().is_sensor {
                            Some(1)
                        } else {
                            None
                        };
                        if let Some(i) = sensor {
                            let [sensor, visitor] = if i == 0 { [a, c] } else { [c, a] };
                            if ms.iter().any(|m| is_touching(m, false)) {
                                s.sensors.next.push(SensorEvent {
                                    sensor_shape: sensor.id,
                                    visitor_shape: visitor.id,
                                    sensor_body: sensor.owner,
                                    visitor_body: visitor.owner,
                                    entered: true,
                                });
                            }
                            continue;
                        }
                        if s.slot(a.owner)?.set_index >= FIRST_SLEEPING_SET
                            || s.slot(c.owner)?.set_index >= FIRST_SLEEPING_SET
                        {
                            continue;
                        }
                        while prev < s.contacts.pairs.len() && s.contacts.pairs[prev].key < key {
                            prev += 1;
                        }
                        let old = s.contacts.pairs.get(prev).filter(|p| p.key == key);
                        b.relink |= old.is_none_or(|p| p.count == 0);
                        let was_touching = old.is_some_and(|p| p.touching) && sensor.is_none();
                        let touching = ms.iter().any(|m| is_touching(m, was_touching));
                        unchanged &= old.is_some_and(|o| o.touching == touching);
                        let p = Pair {
                            key,
                            shapes: [a.id, c.id],
                            bodies: [a.owner, c.owner],
                            sensor,
                            touching,
                            count: ms.len() as u8,
                            start,
                            storage: Storage::Inline1(Default::default()),
                        };
                        let previous = old
                            .filter(|_| s.config.enable_warm_starting)
                            .map_or(&[][..], |p| s.contacts.warm(p));
                        let anchor_tol_sq = s.config.warm_start_anchor_tol_sq();
                        self.profile.warm_transfers +=
                            migrate_warm(previous, ms, b.next.allocate(p), anchor_tol_sq, |i| {
                                block.prediction(cursor - count + i)
                            });
                    }
                    if reporting {
                        b.merge_pair_offsets.push(b.next.pairs.len());
                    }
                }
            }
            break;
        }
        let b = &mut self.broad;
        let s = &mut self.s;
        if !persistent && (!unchanged || s.contacts.pairs.len() != b.next.pairs.len()) {
            if parallel_begin_ready {
                if has_begin {
                    for (&is_begin, p) in b.transitions.iter().zip(&b.next.pairs) {
                        if is_begin {
                            p.event(&mut self.events, ContactEventKind::Begin);
                        }
                    }
                }
            } else {
                let mut prev = 0;
                for p in &b.next.pairs {
                    while prev < s.contacts.pairs.len() && s.contacts.pairs[prev].key < p.key {
                        prev += 1;
                    }
                    if p.touching
                        && !s
                            .contacts
                            .pairs
                            .get(prev)
                            .is_some_and(|o| o.key == p.key && o.touching)
                    {
                        p.event(&mut self.events, ContactEventKind::Begin);
                    }
                }
            }
            let parallel_end = scheduler.worker_count() > 1
                && s.contacts.pairs.len() >= s.config.min_parallel_color_constraints.max(1)
                && (self.limits.is_none() || s.contacts.pairs.len() <= b.end_flags.capacity());
            if parallel_end {
                b.end_flags.resize(s.contacts.pairs.len(), 0);
                let any_end = ::core::sync::atomic::AtomicBool::new(false);
                let old_pairs = &s.contacts.pairs;
                let next_pairs = &b.next.pairs;
                for_each_dense_chunk(
                    &mut b.end_flags,
                    256,
                    TaskKind::NarrowPhaseCollide,
                    scheduler,
                    |base, flags| {
                        let mut next = next_pairs.partition_point(|q| q.key < old_pairs[base].key);
                        let mut local_any = false;
                        for (j, flag) in flags.iter_mut().enumerate() {
                            let p = &old_pairs[base + j];
                            while next < next_pairs.len() && next_pairs[next].key < p.key {
                                next += 1;
                            }
                            let q = next_pairs.get(next).filter(|q| q.key == p.key);
                            let mut f = 0u8;
                            if p.touching && !q.is_some_and(|q| q.touching) {
                                f |= 1;
                            }
                            if q.is_none() && p.sensor.is_none() {
                                f |= 2;
                            }
                            *flag = f;
                            local_any |= f != 0;
                        }
                        if local_any {
                            any_end.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                    },
                )?;
                if any_end.load(::core::sync::atomic::Ordering::Relaxed) {
                    for (&flag, p) in b.end_flags.iter().zip(&s.contacts.pairs) {
                        if flag & 1 != 0 {
                            p.event(&mut self.events, ContactEventKind::End);
                        }
                        if flag & 2 != 0
                            && let Some(i) = self.islands.island_of(p.bodies[0].index)
                            && self.islands.island_of(p.bodies[1].index) == Some(i)
                            && self.islands.body_count(i) > 1
                        {
                            self.islands.mark_edge_removed(i);
                        }
                    }
                }
            } else {
                let mut next = 0;
                for p in &s.contacts.pairs {
                    while next < b.next.pairs.len() && b.next.pairs[next].key < p.key {
                        next += 1;
                    }
                    let q = b.next.pairs.get(next).filter(|q| q.key == p.key);
                    if p.touching && !q.is_some_and(|p| p.touching) {
                        p.event(&mut self.events, ContactEventKind::End);
                    }
                    if q.is_none()
                        && p.sensor.is_none()
                        && let Some(i) = self.islands.island_of(p.bodies[0].index)
                        && self.islands.island_of(p.bodies[1].index) == Some(i)
                        && self.islands.body_count(i) > 1
                    {
                        self.islands.mark_edge_removed(i);
                    }
                }
            }
        }
        if !persistent {
            ::core::mem::swap(&mut s.contacts, &mut b.next);
            b.contact_index.reset();
        }
        #[cfg(feature = "articulation")]
        if hooks.is_some() && !s.trees.is_empty() {
            s.trees.drain_initial_sensors(&mut s.sensors.next);
        }
        s.sensors.advance(&mut self.events);
        b.persistent_contacts = persistent && !mutated;
        if s.config.enable_determinism_log {
            let mut h = CanonicalHasher::new("pairs");
            for k in &b.candidates {
                h.push_u32(k.shapes().0);
                h.push_u32(k.shapes().1);
            }
            self.log.record(
                s.next_tick()?,
                DeterminismStage::BroadPhasePairs,
                h.finalize(),
            );
            for m in b.blocks[..b.candidates.len().div_ceil(BLOCK)]
                .iter()
                .flat_map(|block| &block.manifolds)
            {
                h.push_vec3(m.normal)?;
                for p in m.points() {
                    h.push_u32(p.feature_id.0);
                    h.push_f32(p.separation)?;
                }
            }
            self.log.record(
                s.next_tick()?,
                DeterminismStage::NarrowPhaseManifolds,
                h.finalize(),
            );
        }
        self.profile.mark(2);
        Ok(())
    }
}
