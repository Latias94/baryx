//! Active slot indices, sleeping components and contact migration.
use super::*;

type Pair = (u32, u32);

#[derive(Clone, Default, Debug)]
pub(super) struct PairStream {
    pub raw: Vec<Pair>,
    pub removed: Vec<Pair>,
    pub inserted: Vec<Pair>,
    merged: Vec<Pair>,
    #[cfg(test)]
    pub(super) merge_reserve_override: Option<usize>,
}
impl PairStream {
    pub fn reserve(&mut self, count: usize) -> Result<(), PhysicsError> {
        for v in [
            &mut self.raw,
            &mut self.removed,
            &mut self.inserted,
            &mut self.merged,
        ] {
            v.try_reserve(count.saturating_sub(v.len()))
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        Ok(())
    }
    pub fn reset(&mut self) {
        self.raw.clear();
        self.removed.clear();
        self.inserted.clear();
        self.merged.clear();
    }
    // Each delta is unique. A slot rebind can put the same key in both:
    // discard its old occurrence before consuming the new one.
    pub fn try_merge(&mut self, count: usize) -> bool {
        if self.removed.is_empty() && self.inserted.is_empty() {
            return true;
        }
        self.merged.clear();
        #[cfg(test)]
        let count = self.merge_reserve_override.take().unwrap_or(count);
        if self.merged.try_reserve(count).is_err() {
            return false;
        }
        self.removed.sort_unstable();
        self.inserted.sort_unstable();
        let mut minus = self.removed.as_slice();
        let mut plus = self.inserted.as_slice();
        for &key in &self.raw {
            if minus.first() == Some(&key) {
                minus = &minus[1..];
                continue;
            }
            while let Some(&new) = plus.first()
                && new < key
            {
                self.merged.push(new);
                plus = &plus[1..];
            }
            self.merged.push(key);
        }
        self.merged.extend_from_slice(plus);
        debug_assert!(minus.is_empty());
        debug_assert_eq!(self.merged.len(), count);
        core::mem::swap(&mut self.raw, &mut self.merged);
        true
    }
}

// Sensor transitions remain live regardless of either body's sleep state.
fn live_contact(
    c: &ContactRecord2d,
    bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
) -> bool {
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
        let radius = baryx_core::sleep::sleep_window_radius(config.linear_slop);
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

impl<Pos: WorldPos2> storage::World2d<Pos> {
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
    pub(super) fn count_parked(&mut self) {
        self.sleeping_totals = self
            .sleeping_contacts
            .iter()
            .filter(|c| !c.retired)
            .fold((0, 0), |(n, p), c| (n + 1, p + c.manifold.points().len()));
    }
    pub(super) fn resume_contacts(&mut self) {
        self.compact_contacts();
        // Only a wake can make a parked contact live. Unrelated joint edits
        // and rollback cache invalidation must not walk the cold stream.
        self.islands.ownership_changed |= self.pending_contact_wake;
        if !core::mem::take(&mut self.pending_contact_wake)
            || self.sleeping_contacts.is_empty()
            || !self
                .sleeping_contacts
                .iter()
                .any(|c| live_contact(c, &self.bodies))
        {
            return;
        }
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
            self.count_parked();
        }
    }
    pub(super) fn park_contacts(&mut self) {
        self.islands.ownership_changed = false;
        self.compact_contacts();
        let len = self.sleeping_contacts.len();
        self.contacts.retain(|c| {
            if live_contact(c, &self.bodies) {
                true
            } else {
                self.undo.save_parked(&self.sleeping_contacts);
                self.sleeping_totals.0 += 1;
                self.sleeping_totals.1 += c.manifold.points().len();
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
        self.wake_shape_footprint_filtered(shape_id, CollisionFilter::ALL);
    }

    pub(super) fn wake_shape_footprint_filtered(&mut self, shape_id: u32, filter: CollisionFilter) {
        let shape = &self.shapes[shape_id as usize];
        let body = &self.bodies[shape.body_id.index as usize];
        if body.disabled || shape.is_sensor {
            return;
        }
        let tf = self.fixture_transform(shape);
        let bounds = baryx_geom2d::compute_validated_aabb_2d(&shape.shape, tf);
        let pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));
        self.wake_sleepers_in_aabb_filtered(Aabb2::new(bounds.min - pad, bounds.max + pad), filter);
    }

    pub(super) fn wake_sleepers_in_aabb(&mut self, area: Aabb2) {
        self.wake_sleepers_in_aabb_filtered(area, CollisionFilter::ALL);
    }

    fn wake_sleepers_in_aabb_filtered(&mut self, area: Aabb2, filter: CollisionFilter) {
        if !area.min.is_finite() || !area.max.is_finite() || self.sleeping_bvh.active_count() == 0 {
            return;
        }
        let mut wakes = core::mem::take(&mut self.wake_queue);
        self.visit_aabb_layers(contacts::LAYER_SLEEPING, area, filter, |other| {
            let other = &self.shapes[other as usize];
            if !other.is_sensor
                && contacts::padded_bounds(other.aabb, &self.config).intersects(area)
            {
                wakes.push(other.body_id.index as usize);
            }
        });
        self.wake_queue = wakes;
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
                            && collide_validated_shapes_2d(
                                &s.shape,
                                self.fixture_transform(s),
                                &o.shape,
                                self.fixture_transform(o),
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
    pub(super) fn gather_pairs(&mut self) -> Result<(), PhysicsError> {
        self.refresh_pairs()?;
        if self.pair_table.is_empty() {
            self.candidate_pairs.clear();
            self.islands.stream.raw.clear();
            self.islands.complete_pairs = true;
            return self.include_sleeping_hook_overlaps();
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
        // Excess fat overlaps must not consume bounded tight-pair capacity.
        // A partial stream cannot serve as a base for the next delta.
        let pair_limit = self.limits.map_or(usize::MAX, |l| l.2);
        let cacheable = self.pair_table.len() <= pair_limit;
        let raw = &mut self.islands.stream.raw;
        if !self.islands.complete_pairs || !cacheable {
            self.islands.complete_pairs = false;
            raw.clear();
            let mut overflow = false;
            let mut push = |a, b| {
                if cacheable || padded(a).intersects(padded(b)) {
                    if raw.len() == pair_limit {
                        return false;
                    }
                    raw.push((a, b));
                }
                true
            };
            for &i in &self.active {
                if overflow {
                    break;
                }
                self.pair_table.visit_body_pairs(i as u32, |key| {
                    if overflow {
                        return;
                    }
                    let (a, b) = key.shapes();
                    let first = self.shapes[a as usize].body_id.index as usize;
                    if (first == i || !self.bodies[first].awake) && !push(a, b) {
                        overflow = true;
                    }
                });
            }
            for &sensor in &self.inactive_sensors {
                if overflow {
                    break;
                }
                let owner = self.shapes[sensor as usize].body_id.index;
                self.pair_table.visit_body_pairs(owner, |key| {
                    if overflow {
                        return;
                    }
                    let (a, b) = key.shapes();
                    let sa = &self.shapes[a as usize];
                    let sb = &self.shapes[b as usize];
                    if sensor == if sa.is_sensor { a } else { b }
                        && !self.bodies[sa.body_id.index as usize].awake
                        && !self.bodies[sb.body_id.index as usize].awake
                        && !push(a, b)
                    {
                        overflow = true;
                    }
                });
            }
            if overflow {
                return Err(PhysicsError::CapacityExceeded);
            }
            raw.sort_unstable();
            self.islands.complete_pairs = cacheable;
        }
        self.candidate_pairs.clear();
        if cacheable {
            for &(a, b) in raw.iter() {
                if padded(a).intersects(padded(b)) {
                    self.candidate_pairs.push((a, b));
                }
            }
        } else {
            self.candidate_pairs.extend_from_slice(raw);
        }
        self.include_sleeping_hook_overlaps()
    }

    pub(super) fn sleeping_hook_overlap(&self, c: &ContactRecord2d) -> bool {
        !c.has_manifold
            && c.is_sensor
            && !c.retired
            && !self.bodies[c.body_a.index as usize].awake
            && !self.bodies[c.body_b.index as usize].awake
    }

    // Solid fixtures have no inactive sensor proxy. Keep an existing hook overlap
    // in the live stream even if both owners have since gone to sleep.
    fn include_sleeping_hook_overlaps(&mut self) -> Result<(), PhysicsError> {
        if self.bodies.sleeping_count() == 0 {
            return Ok(());
        }
        let original = self.candidate_pairs.len();
        let limit = self.limits.map_or(usize::MAX, |l| l.2);
        for c in &self.contacts {
            if self.sleeping_hook_overlap(c) {
                if self.candidate_pairs.len() >= limit {
                    return Err(PhysicsError::CapacityExceeded);
                }
                self.candidate_pairs.push((c.key.shape_a, c.key.shape_b));
            }
        }
        if original > 0 && self.candidate_pairs.len() != original {
            self.candidate_pairs.sort_unstable();
        }
        Ok(())
    }

    pub(super) fn wake_dropped_supports(&mut self) {
        if !self.config.enable_sleeping
            && !self.islands.sleep_candidates
            && self.sleeping_bvh.active_count() == 0
            && !self.sleeping_bvh.has_pending()
        {
            return;
        }
        let mut current = 0;
        for i in 0..self.next_contacts.len() {
            let old = &self.next_contacts[i];
            if (old.is_sensor && old.has_manifold) || !old.touching {
                continue;
            }
            while current < self.contacts.len() && self.contacts[current].key < old.key {
                current += 1
            }
            let solid = self
                .contacts
                .get(current)
                .is_some_and(|c| c.key == old.key && !c.is_sensor);
            let was_solid = !old.is_sensor;
            if solid != was_solid {
                let (a, b) = (old.body_a, old.body_b);
                self.wake_body_internal(a.index as usize);
                self.wake_body_internal(b.index as usize);
            }
        }
    }
    pub(super) fn wake_from_contacts(&mut self) {
        let edges = &mut self.islands.contact_edges;
        let mut same = edges.len() == self.contacts.len();
        edges.truncate(self.contacts.len());
        let mut count = 0;
        let mut peak = 0.;
        let check_wake = self.config.enable_sleeping
            || self.islands.sleep_candidates
            || self.sleeping_bvh.active_count() != 0
            || self.sleeping_bvh.has_pending();
        for (ordinal, c) in self.contacts.iter().enumerate() {
            let edge = islands::ContactEdge::from(c);
            if let Some(last) = edges.get_mut(ordinal) {
                if *last != edge {
                    same = false;
                    *last = edge;
                }
            } else {
                edges.push(edge);
            }
            if !c.retired && !c.is_sensor && c.has_manifold && c.manifold.point_count > 0 {
                count += 1;
                for p in c.manifold.points() {
                    if p.separation < 0. {
                        peak = max_f32(peak, -p.separation);
                    }
                }
            }
            if !check_wake || c.is_sensor || !c.has_manifold {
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
        self.islands.same_edges = same;
        self.profile.narrowphase_manifolds = count;
        self.profile.max_penetration = peak;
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
            let delta = if Pos::DOUBLE {
                self.bodies
                    .history(j.body_b.index as usize)
                    .current
                    .relative(self.bodies.history(j.body_a.index as usize).current)
            } else {
                DVec2::from(bb.transform.p) - DVec2::from(ba.transform.p)
            };
            let driven = j.prevents_sleep(ba, bb, delta, tol, self.joints[i].spring);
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
                && baryx_core::sleep::sleep_ready(b.sleep_time, self.config.sleep_time_threshold)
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
                self.bodies
                    .set_awake_root(i, self.active[root as usize] as u32);
            }
        }
    }
}

#[test]
fn disabled_two_point_batches_and_spills_have_no_sleep_support() {
    use baryx_foundation::simd::SimdMode;
    use baryx_geom2d::Box2d;
    struct Disabled;
    impl PhysicsHooks2d for Disabled {
        fn modify_solver_contacts(&self, _: ContactContext2d, out: &mut SolverContact2d) {
            out.mass_scale = ContactMassScale2d::new(0., 0., 0., 0.);
        }
    }
    for simd_mode in [SimdMode::Scalar4, SimdMode::Auto] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                simd_mode,
                enable_sleeping: true,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        // Eight independent boxes fill a batch. Eight coincident fixtures on the
        // same floor exhaust the seven static colors for each box.
        for _ in 0..8 {
            let mut slab =
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(12., 0.5)).unwrap()));
            slab.enable_contact_hooks = true;
            slab.rolling_resistance = 1.;
            w.attach_shape(floor, slab).unwrap();
        }
        for i in 0..8 {
            let body = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(2. * i as f32 - 7., 1.001)))
                .unwrap();
            w.attach_shape(
                body,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
            )
            .unwrap();
        }
        let dt = 1. / 60.;
        w.step(dt).unwrap();
        assert_eq!(w.contacts.len(), 64);
        // Seed every matched feature, including rows which share the same load.
        for c in &mut w.contacts {
            assert!(c.last_h > 0. && c.manifold.point_count == 2);
            c.manifold.rolling_impulse = 0.1;
            for p in c.manifold.points_mut() {
                assert!(p.separation > 0.);
                p.normal_impulse = 1.;
                p.tangent_impulse = 0.2;
            }
        }
        w.step_with_hooks(dt, &crate::InlineScheduler, &Disabled)
            .unwrap();
        assert!(w.solver_scratch.batches.iter().any(|b| b.lane_count == 8));
        assert!(!w.graph.static_overflow().contacts.is_empty());
        assert_eq!(w.contacts.len(), 64);
        for c in &w.contacts {
            assert_eq!(c.total_normal_impulse, 0.);
            assert_eq!(c.manifold.rolling_impulse, 0.);
            for p in c.manifold.points() {
                assert_eq!((p.normal_impulse, p.tangent_impulse), (0., 0.));
            }
        }
        assert_eq!(w.sleep_flags.len(), 8);
        assert!(w.sleep_flags.iter().all(|f| !f.supported));
    }
}
