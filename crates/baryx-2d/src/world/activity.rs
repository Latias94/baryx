//! Active slot indices, sleeping components and contact migration.
use super::*;

// Sensor transitions remain live regardless of either body's sleep state.
fn live_contact(c: &ContactRecord2d, bodies: &[BodyData2d]) -> bool {
    c.is_sensor || bodies[c.body_a.index as usize].awake || bodies[c.body_b.index as usize].awake
}

impl BodyData2d {
    pub(super) fn reset_sleep(&mut self) {
        self.sleep_time = 0.;
        self.sleep_drift = [Vec2::ZERO; 2];
    }

    // Fixed-center spheres at the COM and two orthogonal radius endpoints.
    // Integrate relative displacements so a floating-origin shift cannot move the
    // window, and a large world coordinate cannot swallow small solver deltas.
    pub(super) fn within_sleep_window(
        &mut self,
        delta: Vec2,
        config: &SolverConfig,
        dt: f32,
    ) -> bool {
        let radius = max_f32(config.linear_slop, 1.0e-5);
        let q = self.transform.q;
        let start = self.prev_transform.q;
        // Suppress solver jitter only at the start of a window. Even if every
        // sample is suppressed, their total travel is at most a quarter radius.
        let jitter = 0.25 * radius * (dt / max_f32(dt, config.sleep_time_threshold));
        if self.sleep_drift == [Vec2::ZERO; 2]
            && q == start
            && delta.length_squared() <= jitter * jitter
        {
            return true;
        }
        let center = (self.sleep_drift[0] + delta).flush_subnormal();
        let axis = (self.sleep_drift[1] + Vec2::new(q.cos - start.cos, q.sin - start.sin))
            .flush_subnormal();
        self.sleep_drift = [center, axis];
        let dx = axis * self.max_extent;
        let dy = Vec2::new(-dx.y, dx.x);
        [center, center + dx, center + dy]
            .into_iter()
            .all(|d| d.is_finite() && d.length_squared() <= radius * radius)
    }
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
            if live_contact(c, &self.bodies) {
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
            if live_contact(c, &self.bodies) {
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
        self.sleeping_bvh.committed().query_aabb_with(
            area,
            CollisionFilter::ALL,
            self.config.simd_mode,
            |other| {
                let other = &self.shapes[other as usize];
                if !other.is_sensor
                    && contacts::padded_bounds(other.aabb, &self.config).intersects(area)
                {
                    self.wake_queue.push(other.body_id.index as usize);
                }
            },
        );
        self.flush_wakes();
    }

    // Static edits need a one-time overlap check even if sync_queries already
    // published the new tree. Unchanged ground never visits parked bodies.
    pub(super) fn check_static_edits(&mut self, filter: &dyn PureParallelContactFilter) {
        self.changed_statics.sort_unstable();
        self.changed_statics.dedup();
        if self.sleeping_bvh.committed().leaf_count() == 0 {
            return;
        }
        for &i in &self.changed_statics {
            let body = &self.bodies[i];
            let mut id = body.first_shape;
            while let Some(s) = self.shapes.get(id as usize) {
                let mut queue = core::mem::take(&mut self.wake_queue);
                self.sleeping_bvh.committed().query_aabb_with(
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
    pub(super) fn gather_pairs(&mut self) {
        self.refresh_pairs();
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
