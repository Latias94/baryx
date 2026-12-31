use super::*;

impl<P: WorldPos3> RagdollPool3d<P> {
    /// Activates the lowest-numbered vacant slot, or returns `CapacityExceeded`.
    pub fn spawn(
        &mut self,
        world: &mut World3dCore<P>,
        mode: RagdollMode,
        previous: &[BodyPose3d<P>],
        current: &[BodyPose3d<P>],
        dt: f32,
    ) -> Res<usize> {
        let slot = self
            .state
            .slots
            .iter()
            .position(|instance| instance.mode() == RagdollMode::Parked)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.activate(world, slot, mode, previous, current, dt)?;
        Ok(slot)
    }

    /// Snaps a slot to the current world-space animation poses and transfers animation velocity.
    ///
    /// Both samples must be in bone order and exactly sized. The angular delta is the shortest
    /// arc, in world coordinates. Any detached limbs are cleanly restored and reattached with
    /// zero residual warm-start impulses.
    pub fn activate(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        mode: RagdollMode,
        previous: &[BodyPose3d<P>],
        current: &[BodyPose3d<P>],
        dt: f32,
    ) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mode = mode.validated()?;
        check(mode != RagdollMode::Parked)?;
        let centers =
            (body_type(mode) == BodyType::Dynamic).then_some(self.asset.mass_properties());
        fill_velocities(&mut self.velocity_scratch, previous, current, centers, dt)?;

        for (child, bone) in self.asset.bones().iter().enumerate() {
            instance.pose(world, child)?;
            self.target_scratch[child] =
                if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
                    joint.sample(
                        mode.drive().map(|_| {
                            previous[parent]
                                .q
                                .normalize()
                                .inv_mul(previous[child].q.normalize())
                        }),
                        current[parent]
                            .q
                            .normalize()
                            .inv_mul(current[child].q.normalize()),
                        dt,
                    )
                } else {
                    Target::default()
                };
        }

        let state = &instance.state;
        instance.check_joint_owners(world)?;
        let needs_reattach = state.any_detached()
            || (0..instance.joints.len()).any(|j| {
                state
                    .live_joint(j)
                    .is_none_or(|id| world.joint_desc(id).is_none())
            });
        for (idx, dst) in self.joint_scratch.iter_mut().enumerate() {
            *dst = state.live_joint(idx);
        }
        let target_type = body_type(mode);
        let joint_scratch = &mut self.joint_scratch;
        let clamped = world.try_core_transaction(&mut self.checkpoint, |world| {
            for (&body, pose) in instance.bodies.iter().zip(current) {
                if world.body_type(body) != Some(target_type) {
                    world.set_body_type(body, target_type)?;
                }
                if world.body_transform(body) != Some(*pose) {
                    world.set_body_transform(body, pose.p, pose.q)?;
                }
            }
            for (index, (&body, &(linear, angular))) in instance
                .bodies
                .iter()
                .zip(&self.velocity_scratch)
                .enumerate()
            {
                world.set_body_enabled(body, true)?;
                apply_mass(world, &self.asset, index, body, mode)?;
                world.clear_body_forces(body)?;
                world.set_body_linear_velocity(body, linear)?;
                world.set_body_angular_velocity(body, angular)?;
            }
            if needs_reattach {
                restore_slot_joints(world, &self.asset, &instance.bodies, joint_scratch)?;
                for &(a, b) in self.asset.disabled_pairs() {
                    world.ignore_pair_in_layer(
                        instance.bodies[a],
                        instance.bodies[b],
                        RAGDOLL_IGNORED_PAIRS_LAYER,
                    )?;
                }
            }
            // Reset any prior-life break thresholds back to asset defaults (unbreakable).
            for (j, &joint) in joint_scratch.iter().enumerate() {
                let jid = joint.ok_or(PhysicsError::InvalidHandle)?;
                let desc = world.joint_desc(jid).ok_or(PhysicsError::InvalidHandle)?;
                instance.check_joint_owner(j, desc)?;
                let breakable = desc.break_force.is_some() || desc.break_torque.is_some();
                world.reset_joint_warm_start(jid)?;
                if breakable {
                    world.set_joint_break_limits(jid, None, None)?;
                }
            }
            let clamped = instance.sync_motors(
                world,
                instance.state.control(),
                HitReactionBlend3d::default(),
                |_| mode,
                |j| joint_scratch[j],
                |i| self.target_scratch[i],
            )?;
            instance
                .state
                .control
                .set_world_targets_from_poses(current, false)?;
            Ok(clamped)
        })?;
        let state = &mut instance.state;
        state.set_sweep_tick(None);
        state.set_targets(&self.target_scratch);
        state.set_mode(mode);
        state.set_hit_reaction(HitReactionBlend3d::default());
        if needs_reattach {
            for (idx, &jid) in self.joint_scratch.iter().enumerate() {
                state.set_live_joint(idx, jid);
            }
        }
        state.set_motors_dirty(clamped);
        Ok(())
    }

    /// Disables all limbs without retiring any IDs, making the slot vacant.
    pub fn park(&mut self, world: &mut World3dCore<P>, slot: usize) -> Res {
        self.set_mode(world, slot, RagdollMode::Parked)
    }

    /// Changes a live slot's mode uniformly without snapping poses. Use [Self::activate] to unpark
    /// or to transfer velocity directly from a fresh animation sample.
    pub fn set_mode(&mut self, world: &mut World3dCore<P>, slot: usize, mode: RagdollMode) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mode = mode.validated()?;
        let old = instance.mode();
        let state = &instance.state;
        let was_partial = state.is_partial();
        check(old != RagdollMode::Parked || old == mode)?;
        let parking = mode == RagdollMode::Parked;
        for (index, &body) in instance.bodies.iter().enumerate() {
            let pose = instance.pose(world, index)?;
            let old_bone = state.bone_mode(index);
            let migrate = !parking && body_type(old_bone) != body_type(mode);
            if migrate {
                self.velocity_scratch[index] = migration_velocity(
                    world,
                    body,
                    state,
                    index,
                    pose.q.rotate(self.asset.mass_properties()[index].center),
                    mode,
                )?;
            }
        }
        if old == mode && !was_partial {
            return Ok(());
        }
        let control = state.control();
        let hit = if parking {
            HitReactionBlend3d::default()
        } else {
            state.hit_reaction()
        };
        let clamped = world.try_core_transaction(&mut self.checkpoint, |world| {
            for (index, &body) in instance.bodies.iter().enumerate() {
                if parking {
                    world.set_body_enabled(body, false)?;
                } else {
                    let migrate = body_type(state.bone_mode(index)) != body_type(mode);
                    if migrate {
                        world.set_body_type(body, body_type(mode))?;
                    }
                    apply_mass(world, &self.asset, index, body, mode)?;
                    if migrate {
                        world.set_body_velocity(
                            body,
                            self.velocity_scratch[index].0,
                            self.velocity_scratch[index].1,
                        )?;
                    }
                }
            }
            if !parking {
                instance.sync_motors(
                    world,
                    control,
                    hit,
                    |_| mode,
                    |j| state.live_joint(j),
                    |i| state.target(i),
                )
            } else {
                Ok(false)
            }
        })?;
        let state = &mut instance.state;
        if mode != RagdollMode::Kinematic {
            state.set_sweep_tick(None);
        }
        state.set_mode(mode);
        if parking {
            state.set_hit_reaction(HitReactionBlend3d::default());
            state.set_motors_dirty(false);
        } else {
            state.set_motors_dirty(clamped || hit.is_active());
        }
        Ok(())
    }

    /// Switches the simulation mode of the subtree rooted at `bone_index` for partial ragdoll
    /// simulation (e.g., kinematic lower body with dynamic or active-drive upper body).
    ///
    /// Preserves exact center-of-mass velocities across `Kinematic <-> Dynamic` transitions
    /// without velocity spikes.
    pub fn set_subtree_mode(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        bone_index: usize,
        mode: RagdollMode,
    ) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mode = mode.validated()?;
        check(
            mode != RagdollMode::Parked
                && instance.mode() != RagdollMode::Parked
                && bone_index < self.asset.bones().len(),
        )?;
        if bone_index == 0 {
            return self.set_mode(world, slot, mode);
        }
        let state = &instance.state;
        let control = state.control();
        let hit = state.hit_reaction();
        for (index, &body) in instance.bodies.iter().enumerate() {
            if !self.asset.is_in_subtree(index, bone_index) {
                continue;
            }
            let pose = instance.pose(world, index)?;
            let old_bone = state.bone_mode(index);
            if body_type(old_bone) != body_type(mode) {
                self.velocity_scratch[index] = migration_velocity(
                    world,
                    body,
                    state,
                    index,
                    pose.q.rotate(self.asset.mass_properties()[index].center),
                    mode,
                )?;
            }
        }
        let clamped = world.try_core_transaction(&mut self.checkpoint, |world| {
            for (index, &body) in instance.bodies.iter().enumerate() {
                if !self.asset.is_in_subtree(index, bone_index) {
                    continue;
                }
                let old_bone = state.bone_mode(index);
                let migrate = body_type(old_bone) != body_type(mode);
                if migrate {
                    world.set_body_type(body, body_type(mode))?;
                }
                apply_mass(world, &self.asset, index, body, mode)?;
                if migrate {
                    world.set_body_velocity(
                        body,
                        self.velocity_scratch[index].0,
                        self.velocity_scratch[index].1,
                    )?;
                }
            }
            instance.sync_motors(
                world,
                control,
                hit,
                |b| {
                    if self.asset.is_in_subtree(b, bone_index) {
                        mode
                    } else {
                        state.bone_mode(b)
                    }
                },
                |j| state.live_joint(j),
                |i| state.target(i),
            )
        })?;
        let state = &mut instance.state;
        let bone_count = self.asset.bones().len();
        for index in 0..bone_count {
            if self.asset.is_in_subtree(index, bone_index) {
                if state.bone_mode(index) != mode {
                    state.set_sweep(index, (Vec3::ZERO, Vec3::ZERO));
                }
                state.set_bone_mode(index, mode);
            }
        }
        if !state.has_any_kinematic() {
            state.set_sweep_tick(None);
        }
        if (0..bone_count).all(|b| state.bone_mode(b) == mode) {
            state.set_mode(mode);
        }
        state.set_motors_dirty(clamped || hit.is_active());
        Ok(())
    }

    /// Configures breakable inboard joint force (N) and torque (N m) thresholds for `bone_index`.
    /// When the joint breaks during a world step, cross-cut torso collisions are automatically
    /// re-enabled on the next [`Self::prepare_step`] / [`Self::step`].
    pub fn set_limb_break_thresholds(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        bone_index: usize,
        break_force: Option<f32>,
        break_torque: Option<f32>,
    ) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        check(bone_index > 0 && bone_index < self.asset.bones().len())?;
        instance.check_joint_owners(world)?;
        let jid = instance
            .state
            .live_joint(bone_index - 1)
            .ok_or(PhysicsError::InvalidHandle)?;
        world.set_joint_break_limits(jid, break_force, break_torque)
    }

    /// Cleanly detaches the limb rooted at `bone_index` (`> 0`), removing its inboard constraint
    /// (and any loop braces crossing the cut) and re-enabling collisions between the detached
    /// subtree and the rest of the body. Fully rollback-safe and restored on `park -> spawn`.
    pub fn detach_limb(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        bone_index: usize,
    ) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        check(
            bone_index > 0
                && bone_index < self.asset.bones().len()
                && instance.mode() != RagdollMode::Parked,
        )?;
        let state = &instance.state;
        instance.check_joint_owners(world)?;
        if state.is_detached(bone_index) {
            return Ok(());
        }
        for (idx, dst) in self.joint_scratch.iter_mut().enumerate() {
            *dst = state.live_joint(idx);
        }
        let joint_scratch = &mut self.joint_scratch;
        world.try_core_transaction(&mut self.checkpoint, |world| {
            cleanup_detached_limb_cut(world, &self.asset, &instance.bodies, bone_index, |idx| {
                joint_scratch[idx].take()
            })
        })?;
        let state = &mut instance.state;
        for (idx, &jid) in self.joint_scratch.iter().enumerate() {
            state.set_live_joint(idx, jid);
        }
        Ok(())
    }

    /// Returns whether `bone_index` in `slot` is currently detached.
    pub fn is_limb_detached(&self, slot: usize, bone_index: usize) -> Option<bool> {
        self.state.slots.get(slot)?.is_limb_detached(bone_index)
    }

    /// Discard every live joint warm start in a slot, including passive loop braces.
    pub fn reset_warm_start(&self, world: &mut World3dCore<P>, slot: usize) -> Res {
        let instance = self
            .state
            .slots
            .get(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        instance.check_joint_owners(world)?;
        for idx in 0..instance.joints.len() {
            let joint = instance.state.live_joint(idx);
            if let Some(joint) = joint
                && world.joint_desc(joint).is_some()
            {
                world.reset_joint_warm_start(joint)?;
            }
        }
        Ok(())
    }
}

fn migration_velocity<P: WorldPos3>(
    world: &World3dCore<P>,
    body: BodyId,
    slot: &SlotState,
    index: usize,
    arm: Vec3,
    mode: RagdollMode,
) -> Res<(Vec3, Vec3)> {
    let (linear, angular) = world
        .body_velocity(body)
        .ok_or(PhysicsError::InvalidHandle)?;
    let shift = angular.cross(arm);
    let adjusted = if body_type(mode) == BodyType::Dynamic {
        // finish_body consumes a kinematic target and zeros the live twist.
        if linear == Vec3::ZERO
            && angular == Vec3::ZERO
            && let Some(cached) = slot.sweep(index, world.step_index())
        {
            return Ok(cached);
        }
        linear + shift
    } else {
        linear - shift
    }
    .flush_subnormal();
    finite(adjusted.is_finite())?;
    Ok((adjusted, angular))
}

fn tree_joint_desc(asset: &RagdollAsset3d, bodies: &[BodyId], child: usize) -> Res<JointDesc3d> {
    let bone = &asset.bones()[child];
    let (Some(parent), Some(joint)) = (bone.parent, bone.joint) else {
        return Err(PhysicsError::InvalidParameter);
    };
    let mut desc = JointDesc3d::swing_twist(
        bodies[parent],
        bodies[child],
        joint.frame(),
        joint
            .limits
            .settings()
            .with_max_friction_torque(joint.max_friction_torque),
    );
    if asset.has_constraint_priorities() {
        let min_prio = asset
            .constraint_priorities()
            .iter()
            .copied()
            .min()
            .unwrap_or(0);
        let rank = asset.constraint_priorities()[child].saturating_sub(min_prio);
        desc.extra_solver_iterations = (4 + rank * 2).min(16);
    } else {
        desc.extra_solver_iterations = 2;
    }
    Ok(desc)
}

fn additional_joint_desc(asset: &RagdollAsset3d, bodies: &[BodyId], k: usize) -> JointDesc3d {
    let brace = asset.additional_joints()[k];
    let mut desc = JointDesc3d::swing_twist(
        bodies[brace.bone_a],
        bodies[brace.bone_b],
        brace.frame,
        brace
            .limits
            .settings()
            .with_max_friction_torque(brace.max_friction_torque),
    );
    if asset.has_constraint_priorities() {
        desc.extra_solver_iterations = 4;
    }
    desc
}

fn restore_slot_joints<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    bodies: &[BodyId],
    joint_scratch: &mut [Option<JointId>],
) -> Res {
    let tree_joints = asset.bones().len() - 1;
    for &child in asset.constraint_creation_order() {
        let idx = child - 1;
        let alive = joint_scratch[idx].is_some_and(|id| world.joint_desc(id).is_some());
        if !alive {
            let desc = tree_joint_desc(asset, bodies, child)?;
            joint_scratch[idx] = Some(world.create_joint(desc)?);
        }
    }
    for &k in asset.additional_joint_creation_order() {
        let idx = tree_joints + k;
        let alive = joint_scratch[idx].is_some_and(|id| world.joint_desc(id).is_some());
        if !alive {
            let desc = additional_joint_desc(asset, bodies, k);
            joint_scratch[idx] = Some(world.create_joint(desc)?);
        }
    }
    Ok(())
}

fn apply_mass<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    index: usize,
    body: BodyId,
    mode: RagdollMode,
) -> Res {
    if asset.is_stabilized() && body_type(mode) == BodyType::Dynamic {
        let m = asset.mass_properties()[index];
        world.set_body_mass_properties(body, m.mass, m.center, m.inertia)?;
    }
    Ok(())
}

fn body_type(mode: RagdollMode) -> BodyType {
    if mode == RagdollMode::Kinematic {
        BodyType::Kinematic
    } else {
        BodyType::Dynamic
    }
}

pub(super) fn create_slot<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    bind: &[BodyPose3d<P>],
    targets: &[Target],
) -> Res<RagdollInstance3d> {
    let mut bodies = Vec::with_capacity(bind.len());
    let tree_joints = bind.len() - 1;
    let total_joints = tree_joints + asset.additional_joints().len();
    let mut joints = vec![JointId::NULL; total_joints];
    for (bone, pose) in asset.bones().iter().zip(bind) {
        let mut desc = BodyDesc3d::dynamic_at(pose.p);
        desc.rotation = pose.q;
        desc.linear_damping = 0.12;
        desc.angular_damping = 0.8;
        let body = world.create_body(desc)?;
        world.attach_shape(body, bone.collider())?;
        apply_mass(world, asset, bodies.len(), body, RagdollMode::Dynamic)?;
        bodies.push(body);
    }
    for &child in asset.constraint_creation_order() {
        let desc = tree_joint_desc(asset, &bodies, child)?;
        joints[child - 1] = world.create_joint(desc)?;
    }
    for &k in asset.additional_joint_creation_order() {
        let desc = additional_joint_desc(asset, &bodies, k);
        joints[tree_joints + k] = world.create_joint(desc)?;
    }
    for &(a, b) in asset.disabled_pairs() {
        world.ignore_pair_in_layer(bodies[a], bodies[b], RAGDOLL_IGNORED_PAIRS_LAYER)?;
    }
    for &body in &bodies {
        world.set_body_enabled(body, false)?;
    }
    let state = SlotState::new(targets, &joints, bind)?;
    Ok(RagdollInstance3d {
        asset: asset.clone(),
        bodies: bodies.into(),
        joints: joints.into_boxed_slice(),
        state,
    })
}
