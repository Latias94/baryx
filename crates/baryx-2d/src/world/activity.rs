//! Active slot indices, sleeping components and contact migration.
use super::*;

pub(super) fn append_shapes(
    b: &BodyData2d,
    shapes: &mut [ShapeRecord2d],
    pad: Vec2,
    out: &mut Vec<Bvh4Leaf2d>,
) {
    let mut id = b.first_shape;
    while let Some(s) = shapes.get_mut(id as usize) {
        // A closed bilateral mask cannot participate in any pair, sweep or
        // scene query. Keep the fixture (including its mass) on the body.
        if b.awake && !s.filter.matches(CollisionFilter::ALL) {
            id = s.next_body_shape;
            continue;
        }
        let tf = compose_transform_2d(b.transform, s.local_transform);
        let aabb = s.shape.compute_aabb(tf);
        s.aabb = aabb;
        out.push(Bvh4Leaf2d {
            bounds: Aabb2::new(aabb.min - pad, aabb.max + pad),
            leaf_id: id,
            tie_key: id as u64,
            filter: s.filter,
        });
        id = s.next_body_shape;
    }
}

// Static trigger pairs stay in the live table even if the visitor is parked.
fn live_contact(
    c: &ContactRecord2d,
    bodies: &[BodyData2d],
    slots: &PagedCowVec<BodySlot, 256>,
) -> bool {
    bodies[c.body_a.index as usize].awake
        || bodies[c.body_b.index as usize].awake
        || (c.is_sensor
            && [c.body_a, c.body_b].iter().any(|id| {
                slots
                    .get(id.index as usize)
                    .is_some_and(|s| s.body_type() == BodyType::Static)
            }))
}

impl World2d {
    pub(super) fn wake_contact_neighbors(&mut self, id: BodyId) {
        for c in self.contacts.iter().chain(&self.sleeping_contacts) {
            if c.retired || c.is_sensor {
                continue;
            }
            if c.body_a == id {
                self.wake_queue.push(c.body_b.index as usize);
            }
            if c.body_b == id {
                self.wake_queue.push(c.body_a.index as usize);
            }
        }
        if self
            .body_slots
            .get(id.index as usize)
            .is_some_and(|slot| slot.body_type() != BodyType::Dynamic)
        {
            self.wake_joint_neighbors(id);
        } else {
            self.flush_wakes();
        }
    }
    pub(super) fn wake_shape_contact_neighbors(&mut self, shape_id: ShapeId) {
        for c in self.contacts.iter().chain(&self.sleeping_contacts) {
            if c.retired || c.is_sensor {
                continue;
            }
            if c.shape_a == shape_id {
                self.wake_queue.push(c.body_b.index as usize);
            } else if c.shape_b == shape_id {
                self.wake_queue.push(c.body_a.index as usize);
            }
        }
        self.flush_wakes();
    }
    pub(super) fn wake_joint_neighbors(&mut self, id: BodyId) {
        for j in &self.joints {
            if j.alive && j.desc.body_a == id {
                self.wake_queue.push(j.desc.body_b.index as usize);
            } else if j.alive && j.desc.body_b == id {
                self.wake_queue.push(j.desc.body_a.index as usize);
            }
        }
        self.flush_wakes();
    }
    pub(super) fn flush_wakes(&mut self) {
        while let Some(i) = self.wake_queue.pop() {
            self.wake_body_internal(i);
        }
    }
    pub(super) fn resume_contacts(&mut self) {
        self.compact_contacts();
        self.undo.save_parked(&self.sleeping_contacts);
        let len = self.contacts.len();
        self.sleeping_contacts.retain(|c| {
            if live_contact(c, &self.bodies, &self.body_slots) {
                self.contacts.push(*c);
                false
            } else {
                true
            }
        });
        if self.contacts.len() != len {
            self.contacts.sort_unstable_by_key(|c| c.key);
        }
    }
    pub(super) fn park_contacts(&mut self) {
        self.compact_contacts();
        let len = self.sleeping_contacts.len();
        self.contacts.retain(|c| {
            if live_contact(c, &self.bodies, &self.body_slots) {
                true
            } else {
                self.undo.save_parked(&self.sleeping_contacts);
                self.sleeping_contacts.push(*c);
                false
            }
        });
        if len != 0 && self.sleeping_contacts.len() != len {
            self.sleeping_contacts.sort_unstable_by_key(|c| c.key);
        }
    }
    pub(super) fn refresh_joints(&mut self) {
        if !self.joints_dirty {
            return;
        }
        self.joint_topology_len = None;
        self.active_joints.clear();
        self.excluded_joints.clear();
        for (i, j) in self.joints.iter().enumerate() {
            if j.alive && !j.desc.collide_connected {
                let (a, b) = (j.desc.body_a.index, j.desc.body_b.index);
                self.excluded_joints.push((a.min(b), a.max(b)));
            }
            if j.alive
                && !self.bodies[j.desc.body_a.index as usize].disabled
                && !self.bodies[j.desc.body_b.index as usize].disabled
                && (self.bodies[j.desc.body_a.index as usize].awake
                    || self.bodies[j.desc.body_b.index as usize].awake)
            {
                self.active_joints.push(i);
            }
        }
        self.excluded_joints.sort_unstable();
        self.joints_dirty = false;
    }
    // A newly parked body may have no contact graph yet. Visit the old support
    // footprints while the shape list and transform are still intact.
    pub(super) fn wake_body_footprint_sleepers(&mut self, i: usize) {
        let mut cursor = self.bodies[i].first_shape;
        while let Some(shape) = self.shapes.get(cursor as usize) {
            let id = cursor;
            cursor = shape.next_body_shape;
            self.wake_shape_footprint(id);
        }
    }

    pub(super) fn wake_shape_footprint(&mut self, shape_id: u32) {
        let shape = &self.shapes[shape_id as usize];
        let body = &self.bodies[shape.body_id.index as usize];
        if body.disabled || shape.is_sensor {
            return;
        }
        let tf = compose_transform_2d(body.transform, shape.local_transform);
        let bounds = shape.shape.compute_aabb(tf);
        let pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));
        self.wake_sleepers_in_aabb(Aabb2::new(bounds.min - pad, bounds.max + pad));
    }

    pub(super) fn wake_sleepers_in_aabb(&mut self, area: Aabb2) {
        if !area.min.is_finite() || !area.max.is_finite() {
            return;
        }
        if !self.sleeping_bvh_dirty {
            if self.sleeping_bvh.leaf_count() == 0 {
                return;
            }
            let mut queue = core::mem::take(&mut self.wake_queue);
            self.sleeping_bvh.query_aabb_with(
                area,
                CollisionFilter::ALL,
                self.config.simd_mode,
                |other| {
                    let other = &self.shapes[other as usize];
                    if !other.is_sensor {
                        queue.push(other.body_id.index as usize);
                    }
                },
            );
            self.wake_queue = queue;
        } else {
            for (bi, b) in self.bodies.iter().enumerate() {
                if b.awake
                    || b.disabled
                    || b.quarantined
                    || !self
                        .body_slots
                        .get(bi)
                        .is_some_and(|s| s.is_alive() && s.body_type() == BodyType::Dynamic)
                {
                    continue;
                }
                let mut sid = b.first_shape;
                while let Some(s) = self.shapes.get(sid as usize) {
                    if s.alive && !s.is_sensor {
                        let tf = compose_transform_2d(b.transform, s.local_transform);
                        if s.shape.compute_aabb(tf).intersects(area) {
                            self.wake_queue.push(bi);
                            break;
                        }
                    }
                    sid = s.next_body_shape;
                }
            }
        }
        self.flush_wakes();
    }

    // Static edits need a one-time overlap check even if sync_queries already
    // published the new tree. Unchanged ground never visits parked bodies.
    pub(super) fn check_static_edits(&mut self, filter: &dyn PureParallelContactFilter) {
        self.changed_statics.sort_unstable();
        self.changed_statics.dedup();
        if self.sleeping_bvh.leaf_count() == 0 {
            return;
        }
        for &i in &self.changed_statics {
            let body = &self.bodies[i];
            let mut id = body.first_shape;
            while let Some(s) = self.shapes.get(id as usize) {
                let mut queue = core::mem::take(&mut self.wake_queue);
                self.sleeping_bvh.query_aabb_with(
                    s.aabb,
                    s.filter,
                    self.config.simd_mode,
                    |other| {
                        let o = &self.shapes[other as usize];
                        let j = o.body_id.index as usize;
                        if !s.is_sensor
                            && !o.is_sensor
                            && self
                                .allowed_pair(ContactKey2d::new(id, other), filter)
                                .is_some()
                            && collide_shapes_2d(
                                &s.shape,
                                compose_transform_2d(body.transform, s.local_transform),
                                &o.shape,
                                compose_transform_2d(self.bodies[j].transform, o.local_transform),
                                self.config.linear_slop,
                            )
                            .point_count
                                != 0
                        {
                            queue.push(j);
                        }
                    },
                );
                self.wake_queue = queue;
                id = s.next_body_shape;
            }
        }
        self.flush_wakes();
    }
    pub(super) fn update_awake_bounds(&mut self) {
        let spec_pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));
        let fat_pad = spec_pad + Vec2::splat(self.config.speculative_distance);
        self.moved_awake_shapes.clear();
        for leaf in &mut self.awake_leaves_scratch {
            let s = &mut self.shapes[leaf.leaf_id as usize];
            let b = &self.bodies[s.body_id.index as usize];
            let tf = compose_transform_2d(b.transform, s.local_transform);
            let bounds = s.shape.compute_aabb(tf);
            s.aabb = bounds;
            let lo = bounds.min - spec_pad;
            let hi = bounds.max + spec_pad;
            if !(leaf.bounds.min.x <= lo.x
                && leaf.bounds.min.y <= lo.y
                && leaf.bounds.max.x >= hi.x
                && leaf.bounds.max.y >= hi.y)
            {
                let new_fat = Aabb2::new(bounds.min - fat_pad, bounds.max + fat_pad);
                leaf.bounds = new_fat;
                if self.awake_bvh.refit_leaf(leaf.leaf_id, new_fat) {
                    self.moved_awake_shapes.push(leaf.leaf_id);
                } else {
                    self.awake_bvh_dirty = true;
                }
            }
        }
        if self.awake_bvh_dirty || self.moved_awake_shapes.is_empty() {
            return;
        }
        if self.awake_bvh.needs_rebalance()
            || self.moved_awake_shapes.len() * 4 > self.awake_leaves_scratch.len().max(16)
        {
            self.awake_bvh_dirty = true;
            return;
        }
        if !self.pairs_dirty {
            if self.moved_mask.len() < self.shapes.len() {
                self.moved_mask.resize(self.shapes.len(), false);
            }
            for &id in &self.moved_awake_shapes {
                self.moved_mask[id as usize] = true;
            }
            let mask = &self.moved_mask;
            self.pair_cache
                .retain(|&(a, b)| !mask[a as usize] && !mask[b as usize]);

            let mut pairs = core::mem::take(&mut self.pair_cache);
            for &id in &self.moved_awake_shapes {
                let Some(fat) = self.awake_bvh.leaf_bounds(id) else {
                    continue;
                };
                let filter = self.shapes[id as usize].filter;
                let moved_mask = &self.moved_mask;
                self.awake_bvh
                    .query_aabb_with(fat, filter, self.config.simd_mode, |other| {
                        if other == id || (moved_mask[other as usize] && other < id) {
                            return;
                        }
                        pairs.push(if id < other { (id, other) } else { (other, id) });
                    });
                self.sleeping_bvh
                    .query_aabb_with(fat, filter, self.config.simd_mode, |other| {
                        pairs.push(if id < other { (id, other) } else { (other, id) });
                    });
                self.static_bvh
                    .query_aabb_with(fat, filter, self.config.simd_mode, |other| {
                        pairs.push(if id < other { (id, other) } else { (other, id) });
                    });
            }
            pairs.sort_unstable();
            pairs.dedup();
            self.pair_cache = pairs;

            for &id in &self.moved_awake_shapes {
                self.moved_mask[id as usize] = false;
            }
        }
    }
    pub(super) fn gather_pairs(&mut self) {
        if self.pairs_dirty {
            self.pair_cache.clear();
            self.awake_bvh.query_self_pairs(&mut self.pair_cache);
            self.awake_bvh
                .query_cross_pairs(&self.sleeping_bvh, &mut self.pair_cache);
            self.awake_bvh
                .query_cross_pairs(&self.static_bvh, &mut self.pair_cache);
            // Track static/sleeping sensor pairs in the live stream for exit
            // detection without resuming any parked solid contacts.
            if self.sleeping_bvh.leaf_count() != 0 && self.static_bvh.leaf_count() != 0 {
                for (id, s) in self.shapes.iter().enumerate() {
                    if !s.alive || !s.is_sensor {
                        continue;
                    }
                    let i = s.body_id.index as usize;
                    let body = &self.bodies[i];
                    if body.disabled || body.quarantined || body.awake {
                        continue;
                    }
                    let tree = if self
                        .body_slots
                        .get(i)
                        .is_some_and(|v| v.body_type() == BodyType::Static)
                    {
                        &self.sleeping_bvh
                    } else {
                        &self.static_bvh
                    };
                    tree.query_aabb_with(s.aabb, s.filter, self.config.simd_mode, |other| {
                        if !self.shapes[other as usize].is_sensor {
                            self.pair_cache.push((id as u32, other));
                        }
                    });
                }
            }
            for pair in &mut self.pair_cache {
                if pair.0 > pair.1 {
                    core::mem::swap(&mut pair.0, &mut pair.1);
                }
            }
            self.pair_cache.sort_unstable();
            self.pairs_dirty = false;
        }
        // The tree's extra margin is historical. Only exact padded overlaps may
        // enter the canonical pair stream, including immediately after rollback.
        let pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));
        let padded = |i: u32| {
            let a = self.shapes[i as usize].aabb;
            Aabb2::new(a.min - pad, a.max + pad)
        };
        self.candidate_pairs.clear();
        self.candidate_pairs.extend(
            self.pair_cache
                .iter()
                .copied()
                .filter(|&(a, b)| padded(a).intersects(padded(b))),
        );
    }

    pub(super) fn wake_from_contacts(&mut self) {
        for c in &self.contacts {
            if c.is_sensor || !c.has_manifold {
                continue;
            }
            let (a, b) = (c.body_a.index as usize, c.body_b.index as usize);
            let (ba, bb) = (&self.bodies[a], &self.bodies[b]);
            if ba.awake == bb.awake {
                continue;
            }
            let (moving, other) = if ba.awake { (a, b) } else { (b, a) };
            let source = &self.bodies[moving];
            if self
                .body_slots
                .get(other)
                .is_some_and(|s| s.body_type() == BodyType::Static)
            {
                if (c.touching && !c.was_touching) || self.bodies[other].teleported {
                    self.wake_queue.push(moving);
                }
            } else if self
                .body_slots
                .get(moving)
                .is_some_and(|s| s.body_type() == BodyType::Kinematic)
            {
                if source.teleported || source.lin_vel != Vec2::ZERO || source.ang_vel != 0. {
                    self.wake_queue.push(other);
                }
            } else if c.touching || c.manifold.normal.dot(bb.lin_vel - ba.lin_vel) < -1.0e-4 {
                self.wake_queue.push(other);
            }
        }
        self.flush_wakes();
    }
    // Support and powered drives propagate through the whole connected island.
    pub(super) fn classify_sleep(&mut self) {
        self.sleep_flags.clear();
        self.sleep_flags
            .resize(self.active.len(), SleepFlags::default());
        let root = |id: BodyId| self.islands.island_root(self.dense[id.index as usize]);
        let mut edge = |a, b, motor| {
            let (ra, rb) = (root(a), root(b));
            if let Some(flags) = self.sleep_flags.get_mut(ra.min(rb) as usize) {
                flags.supported |= ra == u32::MAX || rb == u32::MAX;
                flags.driven |= motor;
            }
        };
        for c in &self.contacts {
            // A touching wall with no load cannot support a falling body.
            if !c.is_sensor && c.total_normal_impulse > 0. {
                edge(c.body_a, c.body_b, false);
            }
        }
        for e in &self.events.broken_joints {
            edge(e.body_a, e.body_b, true);
        }
        let tol = max_f32(self.config.linear_slop, 1.0e-3);
        for &i in &self.active_joints {
            let j = &self.joints[i].desc;
            if matches!(j.kind, JointKind2d::Filter) {
                continue;
            }
            let ba = &self.bodies[j.body_a.index as usize];
            let bb = &self.bodies[j.body_b.index as usize];
            let driven = j.prevents_sleep(ba, bb, tol, self.joints[i].spring);
            edge(j.body_a, j.body_b, driven);
        }
        for id in self
            .custom
            .sleep_preventing_bodies(&self.body_ids, &self.bodies)
        {
            let d = self.dense[id.index as usize];
            if d != u32::MAX {
                let r = self.islands.island_root(d);
                if let Some(flags) = self.sleep_flags.get_mut(r as usize) {
                    flags.driven = true;
                }
            }
        }
    }

    pub(super) fn connect_active(&mut self, sleep: bool) -> Result<(), PhysicsError> {
        self.islands.try_begin_frame(self.active.len())?;
        for (d, &i) in self.active.iter().enumerate() {
            let b = &self.bodies[i];
            let Some(slot) = self.body_slots.get(i) else {
                continue;
            };
            if slot.body_type() != BodyType::Dynamic || b.quarantined {
                continue;
            }
            let max_vel = b.lin_vel.length() + abs_f32(b.ang_vel) * b.max_extent;
            let can_sleep = sleep
                && slot.flags() & body_flags::ENABLE_SLEEP != 0
                && b.sleep_time >= self.config.sleep_time_threshold
                && max_vel <= self.config.sleep_linear_threshold
                && abs_f32(b.ang_vel) <= self.config.sleep_angular_threshold;
            self.islands
                .try_register_dynamic(d as u32, true, can_sleep)?;
        }
        for c in &self.contacts {
            if !c.is_sensor && c.touching {
                self.islands.union_dynamic(
                    self.dense[c.body_a.index as usize],
                    self.dense[c.body_b.index as usize],
                );
            }
        }
        for &ji in &self.active_joints {
            let j = &self.joints[ji].desc;
            self.islands.union_dynamic(
                self.dense[j.body_a.index as usize],
                self.dense[j.body_b.index as usize],
            );
        }
        self.extensions.connect(
            &mut self.islands,
            &self.body_slots,
            &self.bodies,
            &self.dense,
        );
        self.custom.connect(
            &mut self.islands,
            &self.body_ids,
            &self.body_slots,
            &self.bodies,
            &self.dense,
        );
        self.finalize_islands(sleep, true);
        Ok(())
    }
    pub(super) fn finalize_islands(&mut self, sleep: bool, update_roots: bool) {
        self.islands.finalize(sleep);
        if !update_roots {
            return;
        }
        for (d, &i) in self.active.iter().enumerate() {
            let root = self.islands.island_root(d as u32);
            if root != u32::MAX {
                self.bodies[i].island_root = self.active[root as usize] as u32;
            }
        }
    }
}
