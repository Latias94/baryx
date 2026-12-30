//! Corrections at the boundary between network ticks and simulation ticks.
use super::*;

impl<P: WorldPos3> Snapshot<P> {
    /// Captured simulation tick, or zero for an empty slot.
    pub fn tick(&self) -> u64 {
        self.step_index()
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Apply a correction and an optional authoritative sleep decision atomically.
    /// A sleeping body has zero velocity. None keeps the policy's normal wake rules.
    ///
    /// When [`ReconcilePolicy::on_exceed_threshold`] is [`OverThresholdAction::RejectWithoutMutation`]
    /// and the authoritative delta exceeds soft tolerances, returns
    /// [`ReconcileOutcome::ExceededThreshold`] without mutating the body or capturing a rollback
    /// snapshot.
    pub fn reconcile_body_state_with_sleep(
        &mut self,
        id: BodyId,
        pose: BodyPose3d<P>,
        lin_vel: Vec3,
        ang_vel: Vec3,
        mut policy: ReconcilePolicy,
        authoritative_sleeping: Option<bool>,
    ) -> Result<ReconcileOutcome, PhysicsError> {
        let Some(sleep) = authoritative_sleeping else {
            return self.reconcile_body_state(id, pose, lin_vel, ang_vel, policy);
        };
        if !sleep {
            policy.preserve_sleep = false;
            return self.reconcile_body_state(id, pose, lin_vel, ang_vel, policy);
        }
        if policy.on_exceed_threshold == OverThresholdAction::RejectWithoutMutation
            && self.reconcile_exceeds_threshold(id, pose, lin_vel, ang_vel, policy)?
        {
            return Ok(ReconcileOutcome::ExceededThreshold);
        }
        self.shape_transaction(|world| {
            let outcome = world.reconcile_body_state(id, pose, lin_vel, ang_vel, policy)?;
            if outcome == ReconcileOutcome::ExceededThreshold {
                return Ok(outcome);
            }
            let changed = world.is_body_awake(id) == Some(true);
            world.set_body_sleeping(id, true)?;
            Ok(if changed && outcome == ReconcileOutcome::Skipped {
                ReconcileOutcome::SoftReconciled
            } else {
                outcome
            })
        })
    }

    fn reconcile_exceeds_threshold(
        &self,
        id: BodyId,
        pose: BodyPose3d<P>,
        lin_vel: Vec3,
        ang_vel: Vec3,
        policy: ReconcilePolicy,
    ) -> Res<bool> {
        policy.validate()?;
        finite(valid_pos(pose.p) && lin_vel.is_finite() && ang_vel.is_finite())?;
        let slot = self.s.editable(id)?;
        check(slot.body_type() != BodyType::Static && slot.set_index != SET_DISABLED)?;
        let old = *self.s.sim(slot);
        let q = if pose.q == old.rotation {
            old.rotation
        } else {
            rotation(pose.q)?
        };
        self.validate_pose(&old, pose.p, q)?;
        let d = host::subtract(pose.p.to_dvec3(), old.position.to_dvec3());
        let r = old.rotation.inv_mul(q);
        let angle = if q == old.rotation {
            0.
        } else {
            2. * atan2(Vec3::new(r.x, r.y, r.z).length(), abs_f32(r.w))
        };
        Ok(!policy.allows_soft(d.length_squared(), angle))
    }

    fn new_sleep_overlap(&mut self, old: BodySim3d<P>, position: P, rotation: Quat) -> Res<bool> {
        if self.broad.sleeping_changed {
            self.layers.sleeping.flush_sparse_bounds();
        }
        if self.broad.static_changed {
            self.layers.static_tree.flush_sparse_bounds();
        }
        let next = BodySim3d {
            position,
            rotation,
            ..old
        };
        let set = self.s.slot(old.id)?.set_index;
        let slab = self.s.sets.sleeping_directory()[(set - FIRST_SLEEPING_SET) as usize]
            .as_ref()
            .ok_or(BAD)?;
        let slop = self.s.config.linear_slop;
        for pair in slab
            .contacts
            .live_pairs()
            .chain(self.s.contacts.live_pairs())
        {
            if !pair.bodies.contains(&old.id) || pair.sensor.is_some() {
                continue;
            }
            let first = self.s.shape(pair.shapes[0])?;
            let second = self.s.shape(pair.shapes[1])?;
            let bodies = [
                self.s.sim(self.s.slot(first.owner)?),
                self.s.sim(self.s.slot(second.owner)?),
            ];
            let separation = |candidate: &BodySim3d<P>| {
                let [left, right] =
                    bodies.map(|body| if body.id == old.id { candidate } else { body });
                geom::collide_shapes_3d(
                    &first.data().shape,
                    pose(left, position.to_dvec3(), first.data()),
                    &second.data().shape,
                    pose(right, position.to_dvec3(), second.data()),
                    slop,
                    self.s.config.simd_mode,
                )
                .points()
                .iter()
                .map(|point| point.separation)
                .fold(f32::INFINITY, min_f32)
            };
            let after = separation(&next);
            if (pair.touching && after > slop)
                || (after < -slop && after < separation(&old) - 1.0e-4)
            {
                return Ok(true);
            }
        }
        let mut cursor = old.head;
        while let Some(id) = cursor {
            let sh = self.s.shape(id)?;
            cursor = sh.next;
            let a = sh.data();
            if a.shape.is_empty() {
                continue;
            }
            let area = proxy_bounds(&next, a, 0.).union(proxy_bounds(&old, a, 0.));
            let mut found = false;
            let mut test = |i| {
                let other = self.s.by_index(i);
                let d = other.data();
                if found
                    || other.owner == old.id
                    || !a.filter.matches(d.filter)
                    || self.s.ignored.contains(old.id, other.owner)
                {
                    return;
                }
                let Ok(slot) = self.s.slot(other.owner) else {
                    return;
                };
                if slot.set_index < FIRST_SLEEPING_SET
                    && slot.body_type() != BodyType::Static
                    && !d.is_sensor
                    && !a.is_sensor
                {
                    return;
                }
                let tb = pose(self.s.sim(slot), position.to_dvec3(), d);
                let overlaps = |body| {
                    geom::overlap_shape_3d(
                        &a.shape,
                        pose(body, position.to_dvec3(), a),
                        &d.shape,
                        tb,
                        self.s.config.simd_mode,
                    )
                };
                found = if a.is_sensor || d.is_sensor {
                    overlaps(&next) != overlaps(&old)
                } else {
                    overlaps(&next) && !overlaps(&old)
                };
            };
            self.layers.sleeping.committed().query_aabb_with(
                area,
                a.filter,
                self.s.config.simd_mode,
                &mut test,
            );
            self.layers.static_tree.committed().query_aabb_with(
                area,
                a.filter,
                self.s.config.simd_mode,
                &mut test,
            );
            for plane in &self.s.ids.planes {
                test(plane.index);
            }
            if a.is_sensor {
                for body in &self.s.sets.awake_set.sims {
                    let mut shape = body.head;
                    while let Some(visitor) = shape {
                        let other = self.s.shape(visitor)?;
                        shape = other.next;
                        if !other.data().shape.is_empty() && area.intersects(self.s.bounds(other)) {
                            test(visitor.index);
                        }
                    }
                }
            } else {
                for sensor in &self.s.sensors.ids {
                    if self.s.slot(self.s.shape(*sensor)?.owner)?.set_index == SET_AWAKE {
                        test(sensor.index);
                    }
                }
            }
            self.s
                .chunks
                .visit(area, a.filter, self.s.config.simd_mode, test);
            if found {
                return Ok(true);
            }
        }
        Ok(false)
    }
    /// Correct a dynamic or kinematic body, preserving contact history inside
    /// the policy tolerances. Velocities respect axis locks. Parked islands
    /// have no velocity buffer, so sub-threshold noise is treated as rest.
    /// Synchronize queries after a pose edit to publish a fresh query view.
    pub fn reconcile_body_state(
        &mut self,
        id: BodyId,
        pose: BodyPose3d<P>,
        lin_vel: Vec3,
        ang_vel: Vec3,
        policy: ReconcilePolicy,
    ) -> Res<ReconcileOutcome> {
        policy.validate()?;
        finite(valid_pos(pose.p) && lin_vel.is_finite() && ang_vel.is_finite())?;
        let slot = self.s.editable(id)?;
        check(slot.body_type() != BodyType::Static && slot.set_index != SET_DISABLED)?;
        let old = *self.s.sim(slot);
        let q = if pose.q == old.rotation {
            old.rotation
        } else {
            rotation(pose.q)?
        };
        self.validate_pose(&old, pose.p, q)?;
        // Pre-validate every non-empty, non-plane shape has a live proxy BEFORE mutating pose or
        // velocities so reconciliation fails atomically if internal proxy invariants are broken.
        {
            let mut check_cur = old.head;
            while let Some(sid) = check_cur {
                let sh = self.s.shape(sid)?;
                check_cur = sh.next;
                if !sh.data().shape.is_empty()
                    && !matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_))
                    && self.proxies_by_shape[sid.index as usize].is_none()
                {
                    return Err(BAD);
                }
            }
        }
        let bits = slot.locked_axes().0;
        let v = mask(lin_vel.flush_subnormal(), bits);
        let w = mask(ang_vel.flush_subnormal(), bits >> 3);
        let d = host::subtract(pose.p.to_dvec3(), old.position.to_dvec3());
        let r = old.rotation.inv_mul(q);
        let angle = if q == old.rotation {
            0.
        } else {
            2. * atan2(Vec3::new(r.x, r.y, r.z).length(), abs_f32(r.w))
        };
        if !policy.allows_soft(d.length_squared(), angle) {
            if policy.on_exceed_threshold == OverThresholdAction::RejectWithoutMutation {
                return Ok(ReconcileOutcome::ExceededThreshold);
            }
            self.preflight_wake(id)?;
            self.plan_dependents(id)?;
            self.set_body_transform(id, pose.p, pose.q)?;
            self.set_body_velocity(id, v, w)?;
            return Ok(ReconcileOutcome::Teleported);
        }
        let state = self.s.state(slot);
        let moved = old.position != pose.p || old.rotation != q;
        let wake = (moved
            && slot.set_index >= FIRST_SLEEPING_SET
            && self.new_sleep_overlap(old, pose.p, q)?)
            || !policy.preserve_sleep
            || (v - state.lin_vel).length() > policy.wake_velocity_threshold
            || (w - state.ang_vel).length() > policy.wake_velocity_threshold;
        if !moved
            && old.target.is_none()
            && ((slot.set_index == SET_AWAKE && v == state.lin_vel && w == state.ang_vel)
                || (slot.set_index >= FIRST_SLEEPING_SET && !wake))
        {
            return Ok(ReconcileOutcome::Skipped);
        }
        if wake {
            self.wake_body(id)?;
        }
        let slot = self.s.slot(id)?;
        if slot.set_index == SET_AWAKE {
            let state = &mut self.s.sets.awake_set.states[slot.local_index as usize];
            state.lin_vel = v;
            state.ang_vel = w;
            let sim = self.sim_mut(slot);
            sim.target = None;
            sim.position = pose.p;
            sim.rotation = q;
            if moved {
                let travel = sim.com().sub_to_f32(old.com());
                adjust_phases(&mut self.s.links, id, old.rotation, q, travel);
            }
        } else {
            // A changed inactive proxy must split its shape page so sparse
            // snapshot restore can discover the change even with the same owner.
            let mut shape = old.head;
            while let Some(id) = shape {
                shape = self.shape_mut(id)?.next;
            }
            self.s.sets.prepare_sleeping_write(&mut self.pools.roots);
            let directory = Arc::get_mut(self.s.sets.sleeping_directory_mut()).ok_or(BAD)?;
            let slab = directory[(slot.set_index - FIRST_SLEEPING_SET) as usize]
                .as_mut()
                .ok_or(BAD)?;
            if Arc::get_mut(slab).is_none() {
                let mut spare = self.pools.sleep.pop().unwrap_or_default();
                let dst = Arc::get_mut(&mut spare).ok_or(BAD)?;
                dst.bodies.clone_from(&slab.bodies);
                dst.joints.clone_from(&slab.joints);
                slab.contacts.copy_into(&mut dst.contacts);
                *slab = spare;
            }
            let slab = Arc::get_mut(slab).ok_or(BAD)?;
            let sim = &mut slab.bodies[slot.local_index as usize];
            sim.position = pose.p;
            sim.rotation = q;
            if moved {
                adjust_phases(
                    &mut slab.joints,
                    id,
                    old.rotation,
                    q,
                    sim.com().sub_to_f32(old.com()),
                );
            }
        }
        if moved {
            self.note_move(&old, false, false, false);
            self.dirty = true;
            // Unlike a teleport, a contained edit has not retired any pair
            // edges. Keep its proxy and let the tree queue only escaped bounds.
            let awake = slot.set_index == SET_AWAKE;
            let tree = if awake {
                &mut self.layers.awake
            } else {
                &mut self.layers.sleeping
            };
            let mut next = old.head;
            while let Some(id) = next {
                let sh = self.s.shape(id)?;
                next = sh.next;
                if sh.data().shape.is_empty()
                    || matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_))
                {
                    continue;
                }
                let proxy = self.proxies_by_shape[id.index as usize].ok_or(BAD)?;
                if tree.try_update_proxy(proxy, self.s.bounds(sh), Vec3::ZERO)? {
                    self.dirty = true;
                    self.broad.sleeping_changed |= !awake;
                } else {
                    tree.mark_proxy_moved(proxy)?;
                    self.broad.sleeping_changed |= !awake;
                }
            }
        }
        Ok(ReconcileOutcome::SoftReconciled)
    }
}

impl<P: WorldPos3> Snapshot<P> {
    fn live_slot(&self, id: BodyId) -> Option<BodySlot> {
        if !self.valid {
            return None;
        }
        self.state().slot(id).ok()
    }
    /// Pose of the exact generation at capture, including parked bodies.
    pub fn body_transform(&self, id: BodyId) -> Option<BodyPose3d<P>> {
        let sim = self.state().sim(self.live_slot(id)?);
        Some(BodyPose3d::new(sim.position, sim.rotation))
    }
    /// Captured linear and angular velocity. Parked bodies are at rest.
    pub fn body_velocity(&self, id: BodyId) -> Option<(Vec3, Vec3)> {
        let v = self.state().state(self.live_slot(id)?);
        Some((v.lin_vel, v.ang_vel))
    }
    /// Captured awake membership.
    pub fn is_body_awake(&self, id: BodyId) -> Option<bool> {
        Some(self.live_slot(id)?.set_index == SET_AWAKE)
    }
    /// Compare a single generational handle without restoring the checkpoint.
    pub fn body_change_flags(&self, current: &World3dCore<P>, id: BodyId) -> BodyChangeFlags {
        BodyChangeFlags::between(
            self.body_transform(id)
                .and_then(|p| Some((p, self.body_velocity(id)?, self.is_body_awake(id)?))),
            current
                .body_transform(id)
                .and_then(|p| Some((p, current.body_velocity(id)?, current.is_body_awake(id)?))),
        )
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Invalidate an evicted checkpoint. Return exclusive CoW pages and sleeping
    /// slabs to their originating world, retaining hot buffers for the next capture.
    /// Warm the slot once before entering the allocation-free loop.
    pub fn recycle_snapshot(&mut self, snap: &mut Snapshot<P>) {
        if !snap.valid {
            return;
        }
        snap.valid = false;
        let d = snap.state_mut();
        let journal = self.journal.get_or_insert_with(Default::default);
        let empty = &journal.empty;
        d.tick = 0;
        d.queue.clear();
        #[cfg(feature = "articulation")]
        d.trees.release_checkpoint_roots(&empty.topology);
        d.release_cold_roots(empty);
        recycle_ids(&mut d.ids, &empty.ids, &mut self.spare_ids);
        let disabled =
            ::core::mem::replace(&mut d.cold.disabled_set, empty.cold.disabled_set.clone());
        self.pools.recycle_disabled(disabled);
        d.cold.static_set.clone_from(&empty.cold.static_set);
        d.slots
            .restore_from_pooled(&empty.slots, &mut self.pools.cow.body);
        d.users
            .restore_from_pooled(&empty.users, &mut self.pools.cow.user);
        d.shapes
            .restore_from_pooled(&empty.shapes, &mut self.pools.cow.shape);
        empty.sets.copy_sleeping_into_pooled(
            &mut d.sets,
            &mut self.pools.roots,
            &mut self.pools.sleep,
        );
    }
}
