//! Corrections at the boundary between network ticks and simulation ticks.
use super::*;

impl<P: WorldPos3> Snapshot<P> {
    /// Captured simulation tick, or zero for an empty slot.
    pub fn tick(&self) -> u64 {
        self.step_index()
    }
}

impl<P: WorldPos3> World3dCore<P> {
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
            self.preflight_wake(id)?;
            self.plan_dependents(id)?;
            self.set_body_transform(id, pose.p, pose.q)?;
            self.set_body_velocity(id, v, w)?;
            return Ok(ReconcileOutcome::Teleported);
        }
        let state = self.s.state(slot);
        let moved = old.position != pose.p || old.rotation != q;
        let wake = !policy.preserve_sleep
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
            let sim = self.s.sim_mut(slot);
            sim.target = None;
            sim.position = pose.p;
            sim.rotation = q;
            if moved {
                self.note_move(&old, false, false, false);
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
            let sim = &mut Arc::get_mut(slab).ok_or(BAD)?.bodies[slot.local_index as usize];
            sim.position = pose.p;
            sim.rotation = q;
        }
        if moved {
            // Unlike a teleport, a contained edit has not retired any pair
            // edges. Keep its proxy and let the tree queue only escaped bounds.
            let awake = slot.set_index == SET_AWAKE;
            let tree = if awake {
                &mut self.awake
            } else {
                &mut self.inactive
            };
            let mut next = old.head;
            while let Some(id) = next {
                let sh = self.s.shape(id)?;
                let proxy = self.proxies_by_shape[id.index as usize].ok_or(BAD)?;
                if tree.try_update_proxy(proxy, self.s.bounds(sh), Vec3::ZERO)? {
                    self.dirty = true;
                    self.broad.cold_changed |= !awake;
                }
                next = sh.next;
            }
        }
        Ok(ReconcileOutcome::SoftReconciled)
    }
}
