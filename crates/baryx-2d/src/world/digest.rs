//! Canonical rollback encoding. Excludes derived query caches, scratch and execution identities.

use super::*;

#[derive(Default)]
pub(super) struct ShapeRanks(pub baryx_core::binary::ShapeOrderCache);
impl core::fmt::Debug for ShapeRanks {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ShapeRanks")
            .field("epoch", &self.0.epoch)
            .finish_non_exhaustive()
    }
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn prepare_shape_order(&mut self) {
        if self.config.enable_determinism_log
            && self.rank_cache.0.epoch != Some(self.shape_ids.epoch())
        {
            self.rank_cache.0.fill(
                self.shape_ids.epoch(),
                self.shapes
                    .iter()
                    .filter(|s| s.alive)
                    .map(|s| s.attached_at),
            );
        }
    }
    // A read-only diff cannot refresh the cache. Ascending live slots already
    // encode their ordinal, so only cold, inverted streams need a rank scan.
    pub(super) fn shape_rank_reader(&self) -> impl Fn(usize, usize) -> Option<u32> + '_ {
        let cache = &self.rank_cache.0;
        let current = cache.epoch == Some(self.shape_ids.epoch());
        let live = self.shapes.iter().enumerate().filter(|(_, s)| s.alive);
        let inverted = !current && !live.clone().map(|(_, s)| s.attached_at).is_sorted();
        move |slot, ordinal| {
            if current {
                cache.ranks.get(ordinal).copied()
            } else if inverted {
                let key = (self.shapes[slot].attached_at, slot);
                Some(
                    1 + live
                        .clone()
                        .filter(|(i, s)| (s.attached_at, *i) < key)
                        .count() as u32,
                )
            } else {
                None
            }
        }
    }
    pub(super) fn shape_order_ranks(&self) -> alloc::borrow::Cow<'_, [u32]> {
        if self.rank_cache.0.epoch == Some(self.shape_ids.epoch()) {
            return alloc::borrow::Cow::Borrowed(&self.rank_cache.0.ranks);
        }
        let mut scratch = baryx_core::binary::ShapeOrderCache::default();
        scratch.fill(
            self.shape_ids.epoch(),
            self.shapes
                .iter()
                .filter(|s| s.alive)
                .map(|s| s.attached_at),
        );
        alloc::borrow::Cow::Owned(scratch.ranks)
    }

    pub(super) fn hash_pool_state(&self, h: &mut CanonicalHasher) {
        for pool in [&self.body_ids, &self.shape_ids, &self.joint_ids] {
            // Nonzero even generations are the free list in ascending reuse order.
            // Zero is retired. Heap layout and process-local version are irrelevant.
            h.push_u32(pool.live_count() as u32);
            h.push_u32(pool.high_water_mark() as u32);
            for &generation in pool.generations() {
                h.push_u32(generation);
            }
        }
    }
    pub(super) fn hash_queued_edits(&self, h: &mut CanonicalHasher) {
        if !self.unstepped_start_asleep.is_empty() {
            h.push_u64(u64::MAX - 1);
            h.push_u64(self.unstepped_start_asleep.len() as u64);
            for &index in &self.unstepped_start_asleep {
                h.push_u32(index);
            }
        }
        if !self.changed_statics.is_empty() {
            h.push_u64(self.changed_statics.len() as u64);
            for &i in &self.changed_statics {
                h.push_u32(i as u32);
            }
        }
    }
    pub(super) fn hash_policies(&self, h: &mut CanonicalHasher) {
        h.push_u64(self.latches.len() as u64);
        for l in &self.latches {
            h.push_u64(l.a.raw());
            h.push_u64(l.b.raw());
            h.push_u32(l.value);
        }
        h.push_u64(self.passages.len() as u64);
        for p in &self.passages {
            h.push_u64(p.body.raw());
            h.push_u64(p.surface.raw());
            h.push_u32(p.pending.into());
            h.push_u64(p.trigger.map_or(0, |s| s.raw()));
        }
    }
    pub(super) fn hash_island_state(&self, h: &mut CanonicalHasher) {
        h.push_u64(self.islands.islands().len() as u64);
        for island in self.islands.islands() {
            h.push_u32(island.root_body);
            h.push_u32(island.body_count);
            h.push_u32(u32::from(island.awake));
            h.push_u32(island.min_sleep_time_bits);
        }
    }
    pub(super) fn hash_pending_ends(&self, h: &mut CanonicalHasher) {
        // Only contact ends and sensor exits can be queued. Each stream implies its kind.
        let pending = &self.pending_lifecycle_events;
        h.push_u64(pending.contacts().len() as u64);
        for e in ordered_ends(pending.contacts(), |e| (e.shape_a.raw(), e.shape_b.raw())) {
            h.push_u64(e.shape_a.raw());
            h.push_u64(e.shape_b.raw());
            h.push_u64(e.body_a.raw());
            h.push_u64(e.body_b.raw());
        }
        h.push_u64(pending.sensors().len() as u64);
        for e in ordered_ends(pending.sensors(), |e| {
            (e.sensor_shape.raw(), e.visitor_shape.raw())
        }) {
            h.push_u64(e.sensor_shape.raw());
            h.push_u64(e.visitor_shape.raw());
            h.push_u64(e.sensor_body.raw());
            h.push_u64(e.visitor_body.raw());
            h.push_u32(u32::from(e.entered));
        }
    }
    pub(super) fn hash_state(
        &self,
        h: &mut CanonicalHasher,
        mode: DigestMode,
    ) -> Result<(), PhysicsError> {
        let exact = mode == DigestMode::ExactInternal;
        self.ignored.encode_canonical(h);
        h.push_u64(self.step_index);
        h.push_vec2(self.gravity)?;
        if exact {
            if self.prev_substep_h > 0.0 {
                h.push_f32(self.prev_substep_h)?;
            }
            hash_config(h, &self.config)?;
            self.hash_pool_state(h);
        }
        for (idx, b) in self.bodies.iter().enumerate() {
            let Some(slot) = self.body_slots.get(idx) else {
                continue;
            };
            if !slot.is_alive() || (!exact && b.quarantined) {
                continue;
            }
            h.push_u32(idx as u32);
            h.push_u32(slot.body_type() as u32);
            h.push_u32(u32::from(b.awake) | (u32::from(b.disabled) << 1));
            if Pos::DOUBLE {
                h.push_dvec2(self.bodies.position(idx))?;
            }
            if exact || !Pos::DOUBLE {
                h.push_vec2(b.transform.p)?;
            }
            h.push_rot2(b.transform.q)?;
            h.push_vec2(b.lin_vel)?;
            h.push_f32(b.ang_vel)?;
            if exact {
                h.push_u32(slot.flags());
                h.push_u32(slot.shape_count);
                h.push_u32(slot.set_index);
                h.push_u32(slot.local_index);
                h.push_u32(u32::from(slot.locked_axes().0));
                h.push_u64(self.body_user_data.get(idx).copied().unwrap_or_default());
                if Pos::DOUBLE {
                    h.push_dvec2(self.bodies.previous(idx))?;
                    let low = &self.bodies.history(idx)[2..];
                    if low != [DVec2::ZERO; 2] {
                        h.push_u32(u32::from_le_bytes(*b"BP64"));
                        for &e in low {
                            h.push_dvec2(e)?;
                        }
                    }
                }
                h.push_vec2(b.prev_transform.p)?;
                h.push_rot2(b.prev_transform.q)?;
                h.push_vec2(b.local_center)?;
                h.push_vec2(b.world_center)?;
                h.push_vec2(b.force)?;
                h.push_f32(b.torque)?;
                if b.velocity_limits != BodyData2d::UNLIMITED {
                    h.push_u32(u32::from_le_bytes(*b"LIM2"));
                    h.push_f32(b.velocity_limits.0)?;
                    h.push_f32(b.velocity_limits.1)?;
                }
                h.push_f32(b.mass)?;
                h.push_f32(b.inv_mass)?;
                h.push_f32(b.inertia)?;
                h.push_f32(b.inv_inertia)?;
                h.push_f32(b.linear_damping)?;
                h.push_f32(b.angular_damping)?;
                h.push_f32(b.gravity_scale)?;
                h.push_f32(b.sleep_time)?;
                if b.sleep_drift != [Vec2::ZERO; 2] {
                    h.push_u32(u32::from_le_bytes(*b"SLP2"));
                    h.push_vec2(b.sleep_drift[0])?;
                    h.push_vec2(b.sleep_drift[1])?;
                }
                h.push_u32(b.island_root);
                if b.sleep_next != u32::MAX {
                    h.push_u32(b.sleep_next);
                }
                h.push_u32(u32::from(b.motion_flags_v1()));
                h.push_u32(u32::from(b.quarantined));
                h.push_u32(b.first_shape);
                h.push_u32(b.non_colliding_joint_count);
            }
        }
        if !exact {
            return Ok(());
        }
        self.hash_queued_edits(h);
        // Preserve the existing encoding for worlds without target-driven motion.
        if !self.targets.is_empty() {
            h.push_u64(u64::MAX);
            h.push_u64(self.targets.len() as u64);
            for target in &self.targets {
                h.push_u64(target.id.raw());
                h.push_dvec2(target.world)?;
                if target.error != DVec2::ZERO {
                    h.push_u32(u32::from_le_bytes(*b"TP64"));
                    h.push_dvec2(target.error)?;
                }
                h.push_vec2(target.local.p)?;
                h.push_rot2(target.local.q)?;
                h.push_vec2(target.displacement)?;
            }
        }
        let shape_ranks = self.shape_rank_reader();
        for (live_idx, (idx, s)) in self
            .shapes
            .iter()
            .enumerate()
            .filter(|(_, s)| s.alive)
            .enumerate()
        {
            h.push_u32(idx as u32);
            h.push_u64(s.body_id.raw());
            h.push_u32(s.next_body_shape);
            if let Some(rank) = shape_ranks(idx, live_idx) {
                h.push_u32(u32::from_le_bytes(*b"ORD2"));
                h.push_u32(rank);
            }
            hash_geometry(h, &s.shape)?;
            h.push_u32(s.material.into());
            h.push_u32(s.one_way.is_some().into());
            if let Some(p) = s.one_way {
                h.push_vec2(p.normal)?;
                h.push_f32(p.tolerance)?;
            }
            h.push_vec2(s.local_transform.p)?;
            h.push_rot2(s.local_transform.q)?;
            h.push_f32(s.density)?;
            h.push_f32(s.friction)?;
            h.push_f32(s.restitution)?;
            h.push_f32(s.rolling_resistance)?;
            h.push_f32(s.tangent_speed)?;
            h.push_u32(s.filter.memberships);
            h.push_u32(s.filter.filters);
            h.push_u32(u32::from(s.is_sensor));
            h.push_u32(u32::from(s.enable_hit_events));
            h.push_u64(s.user_data);
            if s.friction_combine_rule != baryx_core::CoefficientCombineRule::DEFAULT_FRICTION
                || s.restitution_combine_rule
                    != baryx_core::CoefficientCombineRule::DEFAULT_RESTITUTION
            {
                h.push_u32(u32::from_le_bytes(*b"CMB2"));
                h.push_u32(
                    u32::from(s.friction_combine_rule as u8)
                        | (u32::from(s.restitution_combine_rule as u8) << 8),
                );
            }
        }
        self.hash_policies(h);
        for (contacts, parked) in [(&self.contacts, false), (&self.sleeping_contacts, true)] {
            let live = contacts.iter().filter(|c| !c.retired);
            let count = if self.removals.retired {
                live.clone().count()
            } else {
                contacts.len()
            };
            if !parked || count != 0 {
                h.push_u64(count as u64);
                for c in live {
                    hash_contact(h, c)?;
                    h.push_f32(c.last_h)?;
                }
            }
        }
        if !self.compounds.0.is_empty() {
            h.push_u32(u32::from_le_bytes(*b"COMP"));
            self.compounds.hash(h);
        }
        for (idx, j) in self.joints.iter().enumerate().filter(|(_, j)| j.alive) {
            h.push_u32(idx as u32);
            h.push_u64(j.desc.body_a.raw());
            h.push_u64(j.desc.body_b.raw());
            hash_joint_kind(h, j.desc.kind)?;
            h.push_f32(j.desc.hertz)?;
            h.push_f32(j.desc.damping_ratio)?;
            h.push_u32(u32::from(j.desc.collide_connected));
            h.push_u64(j.desc.user_data);
            if let Some(sp) = j.desc.limit_spring {
                h.push_u32(u32::from_le_bytes(*b"LSP2"));
                h.push_f32(sp.hertz)?;
                h.push_f32(sp.damping_ratio)?;
            }
            if let Some(x) = j.desc.break_impulse {
                h.push_u32(u32::from_le_bytes(*b"BIM2"));
                h.push_f32(x)?;
            }
            if j.desc.has_reaction_limits() {
                h.push_u32(u32::from_le_bytes(*b"BRK2"));
                h.push_u32(j.desc.break_force.unwrap_or(0.).to_bits());
                h.push_u32(j.desc.break_torque.unwrap_or(0.).to_bits());
            }
            h.push_vec2(j.linear_impulse)?;
            h.push_f32(j.angular_impulse)?;
            h.push_f32(j.motor_impulse)?;
            h.push_f32(j.limit_impulse)?;
            if let Some(sp) = j.spring {
                h.push_u32(u32::from_le_bytes(*b"SPR2"));
                h.push_f32(sp.hertz)?;
                h.push_f32(sp.damping_ratio)?;
                h.push_f32(sp.target)?;
                h.push_u32(u32::from(sp.max_effort.is_some()));
                if let Some(m) = sp.max_effort {
                    h.push_f32(m)?;
                }
            }
            if j.desc.effective_spring(j.spring).is_some() {
                h.push_f32(j.spring_impulse)?;
            }
            h.push_f32(j.last_h)?;
        }
        if self.custom.has_state() {
            h.push_u32(u32::from_le_bytes(*b"CST2"));
            self.custom.hash(h)?;
        }
        self.hash_island_state(h);
        self.hash_pending_ends(h);
        Ok(())
    }
}
impl World2d {
    /// Hashes public kinematics or the full simulation state for deterministic replay.
    pub fn state_digest(&self, mode: DigestMode) -> Result<[u8; 32], PhysicsError> {
        self.canonical_digest(mode)
    }
    /// Compatibility alias for the canonical state digest.
    pub fn canonical_digest(&self, mode: DigestMode) -> Result<[u8; 32], PhysicsError> {
        let mut h = CanonicalHasher::new(match mode {
            DigestMode::Semantic => "baryx.world2d.v1",
            DigestMode::ExactInternal => "baryx.world2d.exact.v4",
        });
        self.hash_state(&mut h, mode)?;
        Ok(h.finalize())
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Hashes authoritative world positions. Exact replay also includes origin and local state.
    pub fn state_digest(&self, mode: DigestMode) -> Result<[u8; 32], PhysicsError> {
        self.canonical_digest(mode)
    }
    /// Compatibility alias for the canonical state digest.
    pub fn canonical_digest(&self, mode: DigestMode) -> Result<[u8; 32], PhysicsError> {
        let mut h = CanonicalHasher::new(match mode {
            DigestMode::Semantic => "baryx.world2d.f64.v1",
            DigestMode::ExactInternal => "baryx.world2d.f64.exact.v3",
        });
        if mode == DigestMode::ExactInternal {
            h.push_dvec2(self.origin)?;
        }
        self.hash_state(&mut h, mode)?;
        Ok(h.finalize())
    }
}

// Each shape pair can end only once before publication. Snapshots already
// store canonical order. For an exact read in the middle of a destruction batch,
// select the next unique pair without allocating or mutating the live queue.
fn ordered_ends<T>(events: &[T], key: impl Fn(&T) -> (u64, u64)) -> impl Iterator<Item = &T> {
    let sorted = events.is_sorted_by_key(&key);
    let mut previous = None;
    let mut direct = events.iter();
    core::iter::from_fn(move || {
        if sorted {
            return direct.next();
        }
        let next = events
            .iter()
            .filter(|e| previous.is_none_or(|p| key(e) > p))
            .min_by_key(|e| key(e))?;
        previous = Some(key(next));
        Some(next)
    })
}

/// StepEvents has already been sorted by the canonical key of each stream.
pub(super) fn hash_events(h: &mut CanonicalHasher, events: &StepEvents) {
    h.push_u64(events.contacts.len() as u64);
    for e in &events.contacts {
        h.push_u64(e.shape_a.raw());
        h.push_u64(e.shape_b.raw());
        h.push_u64(e.body_a.raw());
        h.push_u64(e.body_b.raw());
        match e.kind {
            ContactEventKind::Begin => h.push_u32(0),
            ContactEventKind::Hit {
                normal_impulse,
                approach_speed,
            } => {
                h.push_u32(1);
                let _ = h.push_f32(normal_impulse);
                let _ = h.push_f32(approach_speed);
            }
            ContactEventKind::End => h.push_u32(2),
        }
    }
    h.push_u64(events.sensors.len() as u64);
    for e in &events.sensors {
        h.push_u64(e.sensor_shape.raw());
        h.push_u64(e.visitor_shape.raw());
        h.push_u64(e.sensor_body.raw());
        h.push_u64(e.visitor_body.raw());
        h.push_u32(u32::from(e.entered));
    }
    for e in &events.broken_joints {
        h.push_u64(e.joint_id.raw());
        h.push_u64(e.body_a.raw());
        h.push_u64(e.body_b.raw());
        let _ = h.push_f32(e.force);
        let _ = h.push_f32(e.torque);
    }
    h.push_u64(events.quarantined.len() as u64);
    for e in &events.quarantined {
        h.push_u64(e.body_id.raw());
        h.push_u32(e.reason.category_code());
    }
}

fn hash_config(h: &mut CanonicalHasher, c: &SolverConfig) -> Result<(), PhysicsError> {
    // Exclude SIMD selection and diagnostic logging.
    h.push_u32(c.substeps);
    h.push_u32(c.extra_substeps);
    h.push_u32(c.extra_solver_iterations);
    h.push_f32(c.contact_hertz)?;
    h.push_f32(c.contact_damping_ratio)?;
    h.push_f32(c.static_hertz_multiplier)?;
    h.push_f32(c.max_contact_push_speed)?;
    h.push_f32(c.restitution_threshold)?;
    h.push_f32(c.speculative_distance)?;
    h.push_f32(c.linear_slop)?;
    h.push_f32(c.sleep_linear_threshold)?;
    h.push_f32(c.sleep_angular_threshold)?;
    h.push_f32(c.sleep_time_threshold)?;
    h.push_u64(c.min_parallel_color_constraints as u64);
    h.push_u32(u32::from(c.enable_warm_starting));
    h.push_u32(u32::from(c.enable_sleeping));
    h.push_f32(c.hit_event_speed_threshold)?;
    h.push_u32(u32::from(c.enable_restitution_propagation));
    h.push_u32(c.restitution_iterations);
    h.push_u32(u32::from(c.enable_dynamic_ccd));
    Ok(())
}

fn hash_contact(h: &mut CanonicalHasher, c: &ContactRecord2d) -> Result<(), PhysicsError> {
    h.push_u32(c.key.shape_a);
    h.push_u32(c.key.shape_b);
    h.push_u64(c.shape_a.raw());
    h.push_u64(c.shape_b.raw());
    h.push_u64(c.body_a.raw());
    h.push_u64(c.body_b.raw());
    h.push_u32(u32::from(c.touching));
    h.push_u32(u32::from(c.was_touching));
    h.push_u32(u32::from(c.has_manifold));
    h.push_u32(u32::from(c.is_sensor));
    h.push_u32(u32::from(c.sensor_is_b));
    h.push_u32(u32::from(c.enable_hit_events));
    h.push_f32(c.friction)?;
    h.push_f32(c.restitution)?;
    h.push_f32(c.rolling_resistance)?;
    h.push_f32(c.tangent_speed)?;
    h.push_f32(c.max_approach_speed)?;
    h.push_f32(c.total_normal_impulse)?;
    h.push_vec2(c.manifold.normal)?;
    h.push_u32(u32::from(c.manifold.point_count));
    h.push_f32(c.manifold.rolling_impulse)?;
    #[cfg(feature = "f64-world")]
    if c.point_error != [DVec2::ZERO; 2] {
        h.push_u32(u32::from_le_bytes(*b"CP64"));
        for e in c.point_error {
            h.push_dvec2(e)?;
        }
    }
    for pt in c.manifold.points() {
        h.push_u32(u32::from(pt.feature_id.0));
        h.push_vec2(pt.local_anchor_a)?;
        h.push_vec2(pt.local_anchor_b)?;
        h.push_vec2(pt.point)?;
        h.push_f32(pt.separation)?;
        h.push_f32(pt.normal_impulse)?;
        h.push_f32(pt.tangent_impulse)?;
    }
    Ok(())
}

fn hash_geometry(h: &mut CanonicalHasher, shape: &Shape2d) -> Result<(), PhysicsError> {
    match shape {
        Shape2d::Scaled(s) => {
            h.push_u32(6);
            h.push_vec2(s.scale())?;
            hash_geometry(h, s.shape())?;
        }
        Shape2d::Circle(s) => {
            h.push_u32(0);
            h.push_vec2(s.center)?;
            h.push_f32(s.radius)?;
        }
        Shape2d::Box(s) => {
            h.push_u32(1);
            h.push_vec2(s.half_extents)?;
        }
        Shape2d::Capsule(s) => {
            h.push_u32(2);
            h.push_vec2(s.a)?;
            h.push_vec2(s.b)?;
            h.push_f32(s.radius)?;
        }
        Shape2d::Segment(s) => {
            h.push_u32(3);
            h.push_vec2(s.a)?;
            h.push_vec2(s.b)?;
        }
        Shape2d::ChainSegment(s) => {
            h.push_u32(4);
            h.push_vec2(s.ghost1)?;
            h.push_vec2(s.a)?;
            h.push_vec2(s.b)?;
            h.push_vec2(s.ghost2)?;
        }
        Shape2d::Polygon(s) => {
            h.push_u32(5);
            h.push_f32(s.radius)?;
            h.push_u32(u32::from(s.count));
            for (&vertex, &normal) in s.vertices().iter().zip(s.normals()) {
                h.push_vec2(vertex)?;
                h.push_vec2(normal)?;
            }
        }
    }
    Ok(())
}

fn hash_joint_kind(h: &mut CanonicalHasher, kind: JointKind2d) -> Result<(), PhysicsError> {
    match kind {
        JointKind2d::Revolute {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
            enable_limit,
            lower_angle,
            upper_angle,
            enable_motor,
            motor_speed,
            max_motor_torque,
        } => {
            h.push_u32(0);
            h.push_vec2(local_anchor_a)?;
            h.push_vec2(local_anchor_b)?;
            h.push_f32(reference_angle)?;
            h.push_u32(u32::from(enable_limit));
            h.push_f32(lower_angle)?;
            h.push_f32(upper_angle)?;
            h.push_u32(u32::from(enable_motor));
            h.push_f32(motor_speed)?;
            h.push_f32(max_motor_torque)?;
        }
        JointKind2d::Distance {
            local_anchor_a,
            local_anchor_b,
            length,
            min_length,
            max_length,
        } => {
            h.push_u32(1);
            h.push_vec2(local_anchor_a)?;
            h.push_vec2(local_anchor_b)?;
            h.push_f32(length)?;
            h.push_f32(min_length)?;
            h.push_f32(max_length)?;
        }
        JointKind2d::Weld {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
        } => {
            h.push_u32(2);
            h.push_vec2(local_anchor_a)?;
            h.push_vec2(local_anchor_b)?;
            h.push_f32(reference_angle)?;
        }
        JointKind2d::Prismatic {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            reference_angle,
            enable_limit,
            lower_translation,
            upper_translation,
            enable_motor,
            motor_speed,
            max_motor_force,
        } => {
            h.push_u32(3);
            h.push_vec2(local_anchor_a)?;
            h.push_vec2(local_anchor_b)?;
            h.push_vec2(local_axis_a)?;
            h.push_f32(reference_angle)?;
            h.push_u32(u32::from(enable_limit));
            h.push_f32(lower_translation)?;
            h.push_f32(upper_translation)?;
            h.push_u32(u32::from(enable_motor));
            h.push_f32(motor_speed)?;
            h.push_f32(max_motor_force)?;
        }
        JointKind2d::Motor {
            linear_offset,
            angular_offset,
            max_force,
            max_torque,
            correction_factor,
        } => {
            h.push_u32(4);
            h.push_vec2(linear_offset)?;
            h.push_f32(angular_offset)?;
            h.push_f32(max_force)?;
            h.push_f32(max_torque)?;
            h.push_f32(correction_factor)?;
        }
        JointKind2d::Wheel {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            enable_limit,
            lower_translation,
            upper_translation,
            enable_motor,
            motor_speed,
            max_motor_torque,
            spring_hertz,
            spring_damping_ratio,
        } => {
            h.push_u32(5);
            h.push_vec2(local_anchor_a)?;
            h.push_vec2(local_anchor_b)?;
            h.push_vec2(local_axis_a)?;
            h.push_u32(u32::from(enable_limit));
            h.push_f32(lower_translation)?;
            h.push_f32(upper_translation)?;
            h.push_u32(u32::from(enable_motor));
            h.push_f32(motor_speed)?;
            h.push_f32(max_motor_torque)?;
            h.push_f32(spring_hertz)?;
            h.push_f32(spring_damping_ratio)?;
        }
        JointKind2d::Filter => {
            h.push_u32(6);
        }
        JointKind2d::Mover {
            target_linear_velocity,
            max_force,
        } => {
            h.push_u32(7);
            h.push_vec2(target_linear_velocity)?;
            h.push_vec2(max_force)?;
        }
        JointKind2d::Pogo {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            rest_length,
            spring_hertz,
            spring_damping_ratio,
        } => {
            h.push_u32(8);
            h.push_vec2(local_anchor_a)?;
            h.push_vec2(local_anchor_b)?;
            h.push_vec2(local_axis_a)?;
            h.push_f32(rest_length)?;
            h.push_f32(spring_hertz)?;
            h.push_f32(spring_damping_ratio)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn pending_ends_affect_only_exact_replay() {
    let mut world = World2d::new();
    let semantic = world.canonical_digest(DigestMode::Semantic).unwrap();
    let empty = world.canonical_digest(DigestMode::ExactInternal).unwrap();
    let shape_a = ShapeId::from_raw(0, 1);
    let shape_b = ShapeId::from_raw(1, 1);
    let body_a = BodyId::from_raw(0, 1);
    let body_b = BodyId::from_raw(1, 1);
    world
        .pending_lifecycle_events
        .push_contact_end(shape_a, shape_b, body_a, body_b);
    let contact = world.canonical_digest(DigestMode::ExactInternal).unwrap();
    assert_ne!(contact, empty);
    world
        .pending_lifecycle_events
        .push_sensor_exit(shape_a, shape_b, body_a, body_b);
    assert_ne!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        contact
    );
    assert_eq!(
        world.canonical_digest(DigestMode::Semantic).unwrap(),
        semantic
    );
}
