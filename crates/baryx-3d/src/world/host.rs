use super::*;
impl<P: WorldPos3> World3dCore<P> {
    /// Suppress contacts and sweeps for two distinct bodies until removal or destruction.
    pub fn ignore_body_pair(&mut self, a: BodyId, b: BodyId) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, 0, true)
    }
    /// Allow the pair again, subject to other filters and joint exclusions.
    pub fn remove_ignored_body_pair(&mut self, a: BodyId, b: BodyId) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, 0, false)
    }
    /// Test a persistent exclusion in either order.
    pub fn is_body_pair_ignored(&self, a: BodyId, b: BodyId) -> bool {
        self.s.ignored.contains(a, b)
    }
    /// Add an idempotent exclusion in layer 0 (host) or 1..=63 (independent sources).
    pub fn ignore_pair_in_layer(
        &mut self,
        a: BodyId,
        b: BodyId,
        layer: u8,
    ) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, layer, true)
    }
    /// Release only this source's exclusion, retaining all other layers.
    pub fn unignore_pair_in_layer(
        &mut self,
        a: BodyId,
        b: BodyId,
        layer: u8,
    ) -> Result<(), PhysicsError> {
        self.edit_pair(a, b, layer, false)
    }
    fn edit_pair(
        &mut self,
        a: BodyId,
        b: BodyId,
        layer: u8,
        value: bool,
    ) -> Result<(), PhysicsError> {
        if a == b {
            return Err(PhysicsError::InvalidParameter);
        }
        self.s.slot(a)?;
        self.s.slot(b)?;
        let bit = 1u64
            .checked_shl(layer.into())
            .ok_or(PhysicsError::InvalidParameter)?;
        let old = self.s.ignored.mask(a, b);
        let new = if value { old | bit } else { old & !bit };
        if (old == 0) != (new == 0) {
            self.preflight_wake(a)?;
            self.preflight_wake(b)?;
            self.wake_body(a)?;
            self.wake_body(b)?;
        }
        self.s.ignored.set_mask(a, b, new);
        Ok(())
    }
}

/// One body changed pose or activity since the previous successful step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyMoveRecord3d<P = Vec3> {
    /// Stable generational handle.
    pub body_id: BodyId,
    /// Host entity bits.
    pub user_data: u64,
    /// Pose before integration or the first pending teleport.
    pub prev_pose: BodyPose3d<P>,
    /// Published pose.
    pub pose: BodyPose3d<P>,
    /// Center-of-mass velocity after integration.
    pub linear_velocity: Vec3,
    /// Angular velocity after integration.
    pub angular_velocity: Vec3,
    /// Entered a sleeping set.
    pub went_to_sleep: bool,
    /// Left a sleeping set.
    pub woke_up: bool,
    /// The host explicitly changed the pose.
    pub teleported: bool,
}
impl<P: WorldPos3> BodyMoveRecord3d<P> {
    pub(super) fn empty() -> Self {
        let pose = BodyPose3d::new(P::default(), Quat::IDENTITY);
        Self {
            body_id: BodyId::NULL,
            user_data: 0,
            prev_pose: pose,
            pose,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            went_to_sleep: false,
            woke_up: false,
            teleported: false,
        }
    }
    pub(super) fn initial(b: &BodySim3d<P>) -> Self {
        let pose = BodyPose3d::new(b.position, b.rotation);
        Self {
            body_id: b.id,
            user_data: 0,
            prev_pose: pose,
            pose,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            went_to_sleep: false,
            woke_up: false,
            teleported: false,
        }
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Changes published by the last successful step.
    pub fn moved_bodies(&self) -> &[BodyMoveRecord3d<P>] {
        &self.moves
    }
    /// Replace a caller-owned buffer, reusing its capacity.
    pub fn copy_moved_bodies_into(&self, out: &mut Vec<BodyMoveRecord3d<P>>) {
        out.clone_from(&self.moves);
    }
    pub(super) fn note_move(&mut self, b: &BodySim3d<P>, sleep: bool, wake: bool, teleport: bool) {
        let pending = &mut self.s.pending_moves;
        let i = match pending.binary_search_by_key(&b.id, |m| m.body_id) {
            Ok(i) => i,
            Err(i) => {
                pending.insert(i, BodyMoveRecord3d::initial(b));
                i
            }
        };
        let m = &mut pending[i];
        m.went_to_sleep |= sleep;
        m.woke_up |= wake;
        m.teleported |= teleport;
    }
    pub(super) fn stage_moves(&mut self) {
        if self.s.pending_moves.is_empty() {
            // Retain the initialized prefix for the parallel overwrite in finalize.
            self.broad.deferred_stage_moves = true;
            return;
        }
        self.broad.deferred_stage_moves = false;
        self.staging.clone_from(&self.s.pending_moves);
        for b in &self.s.sets.awake_set.sims {
            if self
                .s
                .pending_moves
                .binary_search_by_key(&b.id, |m| m.body_id)
                .is_err()
            {
                self.staging.push(BodyMoveRecord3d::initial(b));
            }
        }
    }
    pub(super) fn finish_moves(&mut self) {
        let s = &self.s;
        self.staging.retain_mut(|m| {
            let Ok(slot) = s.slot(m.body_id) else {
                return false;
            };
            if matches!(slot.set_index, SET_STATIC | SET_DISABLED) {
                return false;
            }
            let b = s.sim(slot);
            m.pose = BodyPose3d::new(b.position, b.rotation);
            if !m.teleported && !m.woke_up && !m.went_to_sleep && m.pose == m.prev_pose {
                return false;
            }
            m.user_data = s
                .users
                .get(m.body_id.index as usize)
                .copied()
                .unwrap_or_default();
            let v = s.state(slot);
            m.linear_velocity = v.lin_vel;
            m.angular_velocity = v.ang_vel;
            true
        });
        self.s.pending_moves.clear();
        ::core::mem::swap(&mut self.moves, &mut self.staging);
    }
    /// Set both velocities atomically, respecting world-axis locks.
    pub fn set_body_velocity(&mut self, id: BodyId, linear: Vec3, angular: Vec3) -> Res {
        finite(linear.is_finite() && angular.is_finite())?;
        let s = self.movable(id)?;
        let v = &mut self.s.sets.awake_set.states[s.local_index as usize];
        v.lin_vel = mask(linear, s.locked_axes().0);
        v.ang_vel = mask(angular, s.locked_axes().0 >> 3);
        Ok(())
    }
    fn dynamic_slot(&self, id: BodyId) -> Res<BodySlot> {
        let s = self.s.editable(id)?;
        check(s.body_type() == BodyType::Dynamic && s.set_index != SET_DISABLED)?;
        Ok(s)
    }
    /// Whether predicted travel guides edge removal for this body.
    pub fn body_enhanced_internal_edge_removal(&self, id: BodyId) -> Option<bool> {
        Some(self.s.sim(self.s.slot(id).ok()?).motion.enhanced_edges)
    }
    /// Enable movement-aware seam removal on a dynamic body.
    pub fn set_body_enhanced_internal_edge_removal(&mut self, id: BodyId, enabled: bool) -> Res {
        self.dynamic_slot(id)?;
        let slot = self.movable(id)?;
        self.sim_mut(slot).motion.enhanced_edges = enabled;
        Ok(())
    }
    /// Whether the body uses torque-free gyroscopic motion.
    pub fn body_apply_gyroscopic_force(&self, id: BodyId) -> Option<bool> {
        Some(self.s.sim(self.s.slot(id).ok()?).motion.gyro)
    }
    /// Enables or disables torque-free gyroscopic motion of a dynamic body.
    pub fn set_body_apply_gyroscopic_force(&mut self, id: BodyId, enabled: bool) -> Res {
        self.dynamic_slot(id)?;
        let slot = self.movable(id)?;
        self.sim_mut(slot).motion.gyro = enabled;
        Ok(())
    }
    /// Additional linear and angular speed limits of a body.
    pub fn body_velocity_limits(&self, id: BodyId) -> Option<(f32, f32)> {
        let limits = self.s.sim(self.s.slot(id).ok()?).motion;
        Some((limits.linear, limits.angular))
    }
    /// Sets finite, nonnegative linear and angular speed caps on a dynamic body.
    pub fn set_body_velocity_limits(&mut self, id: BodyId, linear: f32, angular: f32) -> Res {
        finite(linear.is_finite() && angular.is_finite())?;
        check(linear >= 0. && angular >= 0.)?;
        self.dynamic_slot(id)?;
        let slot = self.movable(id)?;
        let limits = &mut self.sim_mut(slot).motion;
        limits.linear = flush_subnormal_f32(linear);
        limits.angular = flush_subnormal_f32(angular);
        Ok(())
    }
    /// Set nonnegative Pade damping rates in inverse seconds.
    pub fn set_body_damping(&mut self, id: BodyId, linear: f32, angular: f32) -> Res {
        finite(linear.is_finite() && angular.is_finite())?;
        check(linear >= 0. && angular >= 0.)?;
        self.dynamic_slot(id)?;
        let s = self.movable(id)?;
        let b = self.sim_mut(s);
        b.linear_damping = flush_subnormal_f32(linear);
        b.angular_damping = flush_subnormal_f32(angular);
        Ok(())
    }
    /// Set the body's gravity multiplier and wake its sleeping component.
    pub fn set_body_gravity_scale(&mut self, id: BodyId, scale: f32) -> Res {
        finite(scale.is_finite())?;
        self.dynamic_slot(id)?;
        let s = self.movable(id)?;
        self.sim_mut(s).gravity_scale = flush_subnormal_f32(scale);
        Ok(())
    }
    fn change_flag(&mut self, id: BodyId, flag: u32, enabled: bool) -> Res {
        self.dynamic_slot(id)?;
        self.preflight_body(id)?;
        let s = self.movable(id)?;
        let slot = self.slot_mut(id.index)?;
        slot.set_flags(if enabled {
            s.flags() | flag
        } else {
            s.flags() & !flag
        });
        let after = Self::sleep_eligible(*slot);
        if after != Self::sleep_eligible(s)
            && let Some(count) = &mut self.awake_sleep_eligible_count
        {
            if after {
                *count += 1;
            } else {
                *count -= 1;
            }
        }
        Ok(())
    }
    /// Toggle automatic sleep and wake the connected island.
    pub fn set_body_can_sleep(&mut self, id: BodyId, enabled: bool) -> Res {
        self.change_flag(id, body_flags::ENABLE_SLEEP, enabled)
    }
    /// Toggle bullet CCD and update the swept body directory.
    pub fn set_body_bullet(&mut self, id: BodyId, enabled: bool) -> Res {
        self.change_flag(id, body_flags::IS_BULLET, enabled)?;
        match self.s.continuous.binary_search(&id) {
            Ok(i) if !enabled => {
                self.s.continuous.remove(i);
            }
            Err(i) if enabled => self.s.continuous.insert(i, id),
            _ => {}
        }
        Ok(())
    }
    /// Override mass, body-local center and positive definite central inertia until a fixture rebuild.
    pub fn set_body_mass_properties(
        &mut self,
        id: BodyId,
        mass: f32,
        center: Vec3,
        inertia: SymMat3,
    ) -> Res {
        let s = self.dynamic_slot(id)?;
        let b = self.s.sim(s);
        finite(
            mass.is_finite()
                && center.is_finite()
                && finite_tensor(inertia)
                && valid_pos(b.position.add_f32(b.rotation.rotate(center))),
        )?;

        check(mass > 0. && (1. / mass).is_finite() && valid_inertia(inertia))?;
        finite(self.shifted_velocity(s, center).is_finite())?;
        self.invalidate(id, None)?;
        let s = self.s.slot(id)?;
        let value = (center, 1. / mass, inertia);
        let table = &mut Arc::make_mut(&mut self.s.ids).overrides;
        match table.binary_search_by_key(&id, |x| x.0) {
            Ok(i) => table[i].1 = value,
            Err(i) => table.insert(i, (id, value)),
        }
        self.commit_mass(s, value);
        self.proxies(s, true)
    }
    /// Park an entire connected dynamic component immediately, or wake its sleeping set.
    pub fn set_body_sleeping(&mut self, id: BodyId, sleeping: bool) -> Res {
        let slot = self.dynamic_slot(id)?;
        if !sleeping {
            return self.wake_body(id);
        }
        if slot.set_index >= FIRST_SLEEPING_SET {
            check(slot.flags() & body_flags::ENABLE_SLEEP != 0)?;
            let slab = self
                .s
                .sets
                .sleeping_directory()
                .get((slot.set_index - FIRST_SLEEPING_SET) as usize)
                .and_then(Option::as_ref)
                .ok_or(BAD)?;
            let in_slab = |b: BodyId| slab.bodies.binary_search_by_key(&b, |s| s.id).is_ok();
            let mut live_supports = Vec::new();
            for obj in self.s.custom.sleep_preventing_objects(&self.s) {
                check(!obj.bodies().iter().copied().any(in_slab))?;
                live_supports.clear();
                obj.dynamic_support_bodies(&mut live_supports);
                check(!live_supports.iter().copied().any(|id| {
                    self.s.slot(id).is_ok_and(|slot| {
                        slot.body_type() == BodyType::Dynamic
                            && slot.set_index != SET_DISABLED
                            && slot.flags() & body_flags::QUARANTINED == 0
                    }) && in_slab(id)
                }))?;
            }
            return Ok(());
        }
        self.resolve_custom_supports();
        self.refresh_islands()?;
        let root = self.islands.island_of(id.index).ok_or(BAD)?;
        self.broad.members.clear();
        self.islands
            .visit_bodies(root, |i| self.broad.members.push(i));
        check(
            !self
                .s
                .custom
                .sleep_preventing_bodies(&self.s)
                .any(|b| self.islands.island_of(b.index) == Some(root)),
        )?;
        for k in 0..self.broad.members.len() {
            let i = self.broad.members[k];
            let s = *self.s.slots.get(i as usize).ok_or(BAD)?;
            check(s.body_type() == BodyType::Dynamic && s.flags() & body_flags::ENABLE_SLEEP != 0)?;
            self.preflight_body(self.s.sim(s).id)?;
        }
        if self.limits.is_some() {
            for k in 0..self.broad.members.len() {
                let i = self.s.sets.awake_set.sims[self.s.sets.awake_set.sims.len() - 1 - k]
                    .id
                    .index;
                self.slot_mut(i)?;
            }
        }
        let prefix = self.s.pending_moves.len();
        for k in 0..self.broad.members.len() {
            let i = self.broad.members[k];
            let s = *self.s.slots.get(i as usize).ok_or(BAD)?;
            let threshold = self.s.config.sleep_time_threshold;
            let b = self.sim_mut(s);
            b.clear_forces();
            b.sleep = threshold;
            let b = *self.s.sim(s);
            let pending = &mut self.s.pending_moves;
            if let Ok(i) = pending[..prefix].binary_search_by_key(&b.id, |m| m.body_id) {
                pending[i].went_to_sleep = true;
            } else {
                let mut m = BodyMoveRecord3d::initial(&b);
                m.went_to_sleep = true;
                pending.push(m);
            }
        }
        self.s.pending_moves.sort_unstable_by_key(|m| m.body_id);
        self.broad.sleep.clear();
        self.broad.sleep.push(root);
        self.freeze_ready()
    }
}

pub(super) fn subtract(p: DVec3, d: DVec3) -> DVec3 {
    DVec3::new(p.x - d.x, p.y - d.y, p.z - d.z)
}
impl<P: WorldPos3> World3dCore<P> {
    /// Subtract a world displacement from all poses, pending targets and spatial frames.
    /// Fixed pulley supports move with the world, including sleeping islands.
    /// The subtraction uses world precision.
    /// Queries are immediately available on success. Velocities and sleep membership are preserved.
    pub fn shift_origin(&mut self, delta: P) -> Res {
        finite(valid_pos(delta))?;
        let d = delta.to_dvec3();
        let shift = |p: P| P::from_dvec3(subtract(p.to_dvec3(), d));
        for i in 0..self.s.ids.body.high_water_mark() {
            let s = *self.s.slots.get(i).ok_or(BAD)?;
            if !s.is_alive() {
                continue;
            }
            let b = self.s.sim(s);
            let p = shift(b.position);
            finite(valid_pos(p))?;
            self.validate_pose(b, p, b.rotation)?;
            if let Some((p, q)) = b.target {
                self.validate_pose(b, shift(p), q)?;
            }
        }
        for m in &self.moves {
            finite(valid_pos(shift(m.prev_pose.p)) && valid_pos(shift(m.pose.p)))?;
        }
        self.transaction(|world| {
            let disabled_set = world.pools.disabled_set_mut(&mut world.s.cold);
            let rebase = |b: &mut BodySim3d<P>| {
                b.position = shift(b.position);
                if let Some((p, _)) = &mut b.target {
                    *p = shift(*p);
                }
            };
            world
                .s
                .sets
                .awake_set
                .sims
                .iter_mut()
                .chain(&mut disabled_set.sims)
                .for_each(rebase);
            Arc::make_mut(&mut world.s.cold.static_set)
                .sims
                .iter_mut()
                .for_each(rebase);
            let s = &mut world.s;
            let shift_joints = |links: &mut [Link]| -> Res {
                for link in links {
                    if let JointKind3d::Pulley(p) = &mut link.desc.kind {
                        p.ground_anchor_a = subtract(p.ground_anchor_a, d);
                        p.ground_anchor_b = subtract(p.ground_anchor_b, d);
                        finite(p.ground_anchor_a.is_finite() && p.ground_anchor_b.is_finite())?;
                    }
                }
                Ok(())
            };
            shift_joints(&mut s.links)?;
            for slab in Arc::make_mut(s.sets.sleeping_directory_mut())
                .iter_mut()
                .flatten()
            {
                let slab = Arc::make_mut(slab);
                slab.bodies.iter_mut().for_each(rebase);
                shift_joints(&mut slab.joints)?;
            }
            for m in &mut s.pending_moves {
                m.prev_pose.p = shift(m.prev_pose.p);
                m.pose.p = shift(m.pose.p);
                finite(valid_pos(m.prev_pose.p))?;
            }
            #[cfg(feature = "articulation")]
            {
                let pad = s.config.speculative_distance;
                s.trees.rebase(d, pad)?;
            }
            for op in &mut s.queue {
                op.rebase::<P>(d)?;
            }
            if !s.chunks.entries.is_empty() {
                let chunks = Arc::make_mut(&mut s.chunks);
                for c in &mut chunks.entries {
                    c.blas.origin = shift(P::from_dvec3(c.blas.origin)).to_dvec3();
                    if let Some((_, _, blob)) = &mut c.stream {
                        Arc::make_mut(blob).set_origin(c.blas.origin);
                    }
                    if c.blas.tree.leaf_count() > 0 {
                        let bounds = c.blas.world_bounds_f32();
                        finite(bounds.min.is_finite() && bounds.max.is_finite())?;
                    } else {
                        finite(c.blas.origin.is_finite())?;
                    }
                }
                chunks.rebuild();
                world.broad.chunks_changed = true;
                world.dirty = true;
            }
            world.refresh_all()?;
            world.publish()?;
            world.s.custom.shift_origin(d)
        })?;
        for m in &mut self.moves {
            m.prev_pose.p = shift(m.prev_pose.p);
            m.pose.p = shift(m.pose.p);
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.epoch_kind = QueryEpoch3d::Synced;
        Ok(())
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Borrow a live descriptor, including constraints in frozen islands.
    pub fn joint_desc(&self, id: JointId) -> Option<&JointDesc3d> {
        self.joint_link(id).map(|j| &j.desc)
    }
    fn joint_link(&self, id: JointId) -> Option<&Link> {
        self.s
            .links
            .iter()
            .chain(
                self.s
                    .sets
                    .sleeping_directory()
                    .iter()
                    .flatten()
                    .flat_map(|slab| &slab.joints),
            )
            .find(|j| j.id == id)
    }
    /// Seconds accumulated towards sleep for a live body.
    pub fn body_sleep_time(&self, id: BodyId) -> Option<f32> {
        Some(self.s.sim(self.s.slot(id).ok()?).sleep)
    }
    /// Pose before the pending edit or last published move, or the current pose if stationary.
    pub fn body_prev_transform(&self, id: BodyId) -> Option<BodyPose3d<P>> {
        let current = self.body_transform(id)?;
        Some(
            self.s
                .pending_moves
                .iter()
                .chain(&self.moves)
                .find(|m| m.body_id == id)
                .map_or(current, |m| m.prev_pose),
        )
    }
    /// Cached linear, angular and scalar impulses, phase and last substep duration.
    pub fn joint_warm_start(&self, id: JointId) -> Option<JointWarmStart3d> {
        Some(self.joint_link(id)?.cache)
    }
    /// Stored contact hook latch, or zero if unset.
    pub fn one_way_latch(&self, a: ShapeId, b: ShapeId) -> u64 {
        self.s.passage.get([a.min(b), a.max(b)])
    }

    fn edit_joint(&mut self, id: JointId, mut d: JointDesc3d, row: Option<usize>) -> Res {
        let prev = *self.joint_desc(id).ok_or(BAD)?;
        check(
            prev.body_a == d.body_a
                && prev.body_b == d.body_b
                && ::core::mem::discriminant(&prev.kind) == ::core::mem::discriminant(&d.kind),
        )?;
        let unchanged_kind = prev.kind == d.kind;
        let unchanged_frame = prev.frame == d.frame;
        d.validate()?;
        if let JointKind3d::Path(pc) = &mut d.kind {
            let path = self.s.paths.get(pc.path_id).ok_or(BAD)?;
            pc.validate_against_path(path)?;
        }
        if unchanged_kind {
            d.kind = prev.kind;
        }
        if unchanged_frame {
            d.frame = prev.frame;
        }
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let i = self.joint_index(id)?;
        let j = &mut self.s.links[i];
        j.desc = d;
        if prev.collide_connected != d.collide_connected {
            self.broad.link_order.suppressed_dirty = true;
            self.broad.relink = true;
        }
        if let Some(k) = row {
            j.cache.rows[k] = 0.;
        } else {
            let phase = if unchanged_kind { j.cache.phase } else { 0. };
            j.cache = Cache {
                phase,
                ..Default::default()
            };
        }
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Return the force and torque break limits in N and N m, or `None` for a stale handle.
    pub fn joint_break_limits(&self, id: JointId) -> Option<(Option<f32>, Option<f32>)> {
        self.joint_desc(id).map(|d| (d.break_force, d.break_torque))
    }
    /// Set both failure limits in N and N m. None disables that limit.
    /// Preserves cached impulses and the current mechanical reference phase.
    pub fn set_joint_break_limits(
        &mut self,
        id: JointId,
        force: Option<f32>,
        torque: Option<f32>,
    ) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        d.break_force = force;
        d.break_torque = torque;
        d.validate()?;
        let i = self.joint_index(id)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        self.s.links[i].desc.break_force = force;
        self.s.links[i].desc.break_torque = torque;
        Ok(())
    }
    /// Update target frames, motor vectors, per-axis drives, frequency and damping in place.
    /// Start from a copy of the current descriptor. Endpoints and joint kind must be preserved.
    pub fn set_joint_parameters(&mut self, id: JointId, d: JointDesc3d) -> Res {
        self.edit_joint(id, d, None)
    }
    /// Set or disable a hinge or slider speed drive and its maximum torque or force.
    pub fn set_joint_drive(&mut self, id: JointId, drive: Option<JointDrive3d>) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        match &mut d.kind {
            JointKind3d::Revolute(r) => r.drive = drive,
            JointKind3d::Prismatic(_, m) => *m = drive,
            _ => return Err(PhysicsError::InvalidParameter),
        }
        self.edit_joint(id, d, Some(6))
    }
    /// Set the passive torque cap (N m) for inactive hinge or swing-twist channels.
    pub fn set_joint_max_friction_torque(&mut self, id: JointId, torque: f32) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        let cap = match &mut d.kind {
            JointKind3d::Revolute(r) => &mut r.max_friction_torque,
            JointKind3d::SwingTwist(st) => &mut st.max_friction_torque,
            _ => return Err(PhysicsError::InvalidParameter),
        };
        finite(torque.is_finite())?;
        check(torque >= 0.0)?;
        let torque = flush_subnormal_f32(torque);
        if *cap == torque {
            return Ok(());
        }
        *cap = torque;
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let i = self.joint_index(id)?;
        let j = &mut self.s.links[i];
        j.desc.kind = d.kind;
        if let JointKind3d::SwingTwist(st) = d.kind {
            let m = st.motor.unwrap_or_default();
            if m.twist.max_torque == 0.0 {
                j.cache.angular.x = 0.;
            }
            if m.swing.max_torque == 0.0 {
                j.cache.angular.y = 0.;
                j.cache.angular.z = 0.;
            }
        } else {
            j.cache.rows[6] = 0.;
        }
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Update soft constraint frequency in Hz and damping ratio.
    pub fn set_joint_softness(&mut self, id: JointId, hertz: f32, damping_ratio: f32) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        d.hertz = hertz;
        d.zeta = damping_ratio;
        self.edit_joint(id, d, None)
    }
    /// Change the maximum weighted rope length and clear the cached tension.
    pub fn set_pulley_max_length(&mut self, id: JointId, max_length: f32) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        let JointKind3d::Pulley(p) = &mut d.kind else {
            return Err(PhysicsError::InvalidParameter);
        };
        p.max_length = max_length;
        self.edit_joint(id, d, Some(0))
    }
    /// Set a distance interval (equal bounds give a target) or optional hinge/slider limits.
    pub fn set_joint_limits(&mut self, id: JointId, limits: Option<(f32, f32)>) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        let k = match &mut d.kind {
            JointKind3d::Revolute(r) => {
                r.limits = limits;
                3
            }
            JointKind3d::Prismatic(l, _) => {
                *l = limits;
                0
            }
            JointKind3d::Distance(a, b) => {
                (*a, *b) = limits.ok_or(PhysicsError::InvalidParameter)?;
                0
            }
            _ => return Err(PhysicsError::InvalidParameter),
        };
        self.edit_joint(id, d, Some(k))
    }
    /// Read the opaque host tag stored on a live joint.
    pub fn joint_user_data(&self, id: JointId) -> Option<u64> {
        self.joint_desc(id).map(|d| d.user_data)
    }
    /// Update the opaque host tag stored on a live joint without waking or resetting warm starts.
    pub fn set_joint_user_data(&mut self, id: JointId, user_data: u64) -> Res {
        if let Some(j) = self.s.links.iter_mut().find(|j| j.id == id) {
            j.desc.user_data = user_data;
            return Ok(());
        }
        for slab in Arc::make_mut(self.s.sets.sleeping_directory_mut())
            .iter_mut()
            .flatten()
        {
            if slab.joints.iter().any(|j| j.id == id) {
                let slab = Arc::make_mut(slab);
                if let Some(j) = slab.joints.iter_mut().find(|j| j.id == id) {
                    j.desc.user_data = user_data;
                    return Ok(());
                }
            }
        }
        Err(BAD)
    }
    /// Clear cached warm-start impulses for one joint while preserving its mechanical phase.
    pub fn reset_joint_warm_start(&mut self, id: JointId) -> Res {
        let d = *self.joint_desc(id).ok_or(BAD)?;
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let i = self.joint_index(id)?;
        let j = &mut self.s.links[i];
        let phase = j.cache.phase;
        j.cache = Cache {
            phase,
            ..Default::default()
        };
        Ok(())
    }
    /// Update the angular motor target and gains on a [`JointKind3d::SwingTwist`] joint
    /// while preserving its pivot and limit warm starts.
    pub fn set_joint_swing_twist_motor(
        &mut self,
        id: JointId,
        motor: Option<AngularMotor3d>,
    ) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        let JointKind3d::SwingTwist(st) = &mut d.kind else {
            return Err(PhysicsError::InvalidParameter);
        };
        let old = st.motor.unwrap_or_default();
        let new = motor.unwrap_or_default();
        st.motor = motor;
        d.validate()?;
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let i = self.joint_index(id)?;
        let j = &mut self.s.links[i];
        j.desc.kind = d.kind;
        if (old.twist.max_torque > 0.) != (new.twist.max_torque > 0.) {
            j.cache.angular.x = 0.;
        }
        if (old.swing.max_torque > 0.) != (new.swing.max_torque > 0.) {
            j.cache.angular.y = 0.;
            j.cache.angular.z = 0.;
        }
        Ok(())
    }
    /// Update elliptical half-cone and twist limits on a [`JointKind3d::SwingTwist`] joint.
    pub fn set_joint_swing_twist_limits(
        &mut self,
        id: JointId,
        normal_half_cone_angle: f32,
        plane_half_cone_angle: f32,
        twist_min: f32,
        twist_max: f32,
    ) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        let JointKind3d::SwingTwist(st) = &mut d.kind else {
            return Err(PhysicsError::InvalidParameter);
        };
        st.normal_half_cone_angle = normal_half_cone_angle;
        st.plane_half_cone_angle = plane_half_cone_angle;
        st.twist_min = twist_min;
        st.twist_max = twist_max;
        d.validate()?;
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let i = self.joint_index(id)?;
        let j = &mut self.s.links[i];
        j.desc.kind = d.kind;
        j.cache.rows[0] = 0.0;
        j.cache.rows[1] = 0.0;
        j.cache.rows[2] = 0.0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn passive_friction_toggle_drops_only_repurposed_warm_slots() {
        let mut w = World3d::new();
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let id = w
            .create_joint(
                JointDesc3d::swing_twist(a, b, Default::default(), Default::default())
                    .with_max_friction_torque(1.),
            )
            .unwrap();
        let motor = AngularMotor3d {
            twist: AngularMotorSpring3d::new(0., 0., 1.),
            ..Default::default()
        };
        for mode in [Some(motor), None] {
            w.s.links[0].cache.angular = Vec3::ONE;
            w.s.links[0].cache.rows[0] = 0.25;
            w.set_joint_swing_twist_motor(id, mode).unwrap();
            assert_eq!(w.s.links[0].cache.angular, Vec3::new(0., 1., 1.));
            assert_eq!(w.s.links[0].cache.rows[0], 0.25);
        }
        w.set_joint_max_friction_torque(id, 2.).unwrap();
        assert_eq!(w.s.links[0].cache.angular, Vec3::ZERO);
        w.destroy_joint(id).unwrap();
        let id = w
            .create_joint(
                JointDesc3d::revolute(a, b, Default::default(), None, None)
                    .with_max_friction_torque(1.),
            )
            .unwrap();
        for mode in [
            Some(JointDrive3d {
                speed: 1.,
                max_effort: 2.,
            }),
            None,
        ] {
            w.s.links[0].cache.rows[6] = 0.5;
            w.set_joint_drive(id, mode).unwrap();
            assert_eq!(w.s.links[0].cache.rows[6], 0.);
        }
    }
    fn rebase<P: WorldPos3>(o: P) {
        let mut w = World3dCore::<P>::new();
        let k = w.create_body(BodyDesc3d::kinematic_at(o)).unwrap();
        w.set_kinematic_target(k, o.add_f32(Vec3::X), Quat::IDENTITY)
            .unwrap();
        let disabled = w.create_body(BodyDesc3d::dynamic_at(o)).unwrap();
        w.set_body_enabled(disabled, false).unwrap();
        let mut snap = Snapshot::default();
        w.capture_snapshot(&mut snap);
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert!(
            w.shift_origin(P::from_dvec3(DVec3::new(f64::INFINITY, 0., 0.)))
                .is_err()
        );
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        w.shift_origin(o).unwrap();
        assert_eq!(w.body_transform(disabled).unwrap().p, P::default());
        w.step(1. / 60.).unwrap();
        assert_eq!(
            w.body_transform(k).unwrap().p,
            P::default().add_f32(Vec3::X)
        );
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    }
    #[test]
    fn shift_origin_f32() {
        rebase(Vec3::X * 512.);
    }
    #[cfg(feature = "f64-world")]
    #[test]
    fn shift_origin_f64() {
        rebase(DVec3::new(1e10 + 0.25, 0., 0.));
    }
    #[test]
    fn repeated_sync_compacts_keys_and_final_log_matches_published_state() {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_determinism_log: true,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        for id in [a, b] {
            w.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        }
        for i in 0..32 {
            w.set_body_transform(
                a,
                Vec3::X * if i % 2 == 0 { 0.25 } else { 0.75 },
                Quat::IDENTITY,
            )
            .unwrap();
            w.sync_queries().unwrap();
            assert_eq!(w.broad.keys.len(), w.broad.table.len());
        }
        w.step(1. / 60.).unwrap();
        assert!(!w.moved_bodies().is_empty());
        assert_eq!(
            w.last_determinism_log().entries().last().unwrap().digest,
            w.final_stage_digest(w.s.tick).unwrap()
        );
    }
    #[test]
    fn automatic_sleep_publishes_once() {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let mut config = *w.config();
        config.sleep_time_threshold = 0.01;
        w.set_config(config).unwrap();
        let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        w.step(0.02).unwrap();
        assert_eq!(w.moved_bodies().len(), 1);
        let m = w.moved_bodies()[0];
        assert!(m.went_to_sleep && !m.woke_up);
        assert_eq!(m.body_id, id);
        w.step(0.02).unwrap();
        assert!(w.moved_bodies().is_empty());
    }
    #[test]
    fn chunk_origins_and_queued_terrain_follow_the_frame() {
        let mut w = World3d::new();
        let o = DVec3::new(100., 0., 0.);
        let chunk = StaticChunkBvh4_3d::prepare(
            o,
            alloc::vec![Bvh4Leaf3d {
                bounds: Aabb3::new(-Vec3::splat(0.5), Vec3::splat(0.5)),
                leaf_id: 7,
                tie_key: 7,
                filter: CollisionFilter::ALL
            }],
        );
        w.mount_static_chunk(chunk).unwrap();
        let field =
            HeightField3d::try_new(3, 3, Vec3::splat(2.), alloc::vec![0.;9], None, None).unwrap();
        w.queue_static_chunk_mount(
            0,
            42,
            1,
            prepare_static_chunk_heightfield(field, o.offset(Vec3::X * 10.)).unwrap(),
        )
        .unwrap();
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let hash = w.state_digest(DigestMode::ExactInternal).unwrap();
        w.shift_origin(Vec3::X * 100.).unwrap();
        let ray = |x| Ray3d {
            origin: Vec3::new(x, 2., 0.25),
            dir: -Vec3::Y,
            max_t: 4.,
        };
        let hit = w.cast_ray(ray(0.), QueryFilter3d::ALL).unwrap().unwrap();
        assert_eq!(hit.subshape_id, 7);
        assert!(
            w.cast_ray(
                ray(0.),
                QueryFilter3d {
                    exclude_shape: Some(hit.shape_id),
                    ..QueryFilter3d::ALL
                }
            )
            .unwrap()
            .is_none()
        );
        w.commit_static_chunks().unwrap();
        assert!(
            w.cast_ray(ray(10.25), QueryFilter3d::ALL)
                .unwrap()
                .is_some()
        );
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), hash);
        assert!(w.cast_ray(ray(100.), QueryFilter3d::ALL).unwrap().is_some());
    }
}
