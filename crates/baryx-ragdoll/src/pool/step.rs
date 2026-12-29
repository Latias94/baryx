use super::*;

impl<P: WorldPos3> RagdollPool3d<P> {
    /// Sweep kinematic bones from live poses without snapping, even if animation samples drift.
    /// In partial ragdoll mode, only bones currently set to [`RagdollMode::Kinematic`] are swept.
    /// Pass the same time interval to the next world step.
    pub fn drive_kinematic_to(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        target_poses: &[BodyPose3d<P>],
        dt: f32,
    ) -> Res {
        self.sweep_kinematic(world, slot, None, target_poses, dt)
    }

    fn sweep_kinematic(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        previous: Option<&[BodyPose3d<P>]>,
        target_poses: &[BodyPose3d<P>],
        dt: f32,
    ) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        {
            let state = &instance.state;
            check(
                state.has_any_kinematic()
                    && instance.mode() != RagdollMode::Parked
                    && target_poses.len() == instance.bodies.len(),
            )?;
            if let Some(previous) = previous {
                fill_velocities(&mut self.velocity_scratch, previous, target_poses, None, dt)?;
            } else {
                timestep(dt)?;
            }
            self.commands.clear(world.step_index());
            for (i, &to) in target_poses.iter().enumerate() {
                if state.bone_mode(i) != RagdollMode::Kinematic {
                    continue;
                }
                let (v, w) = if previous.is_some() {
                    self.velocity_scratch[i]
                } else {
                    sample_velocity(instance.pose(world, i)?, to, Vec3::ZERO, dt)?
                };
                let com = v + w.cross(
                    to.q.normalize()
                        .rotate(self.asset.mass_properties()[i].center),
                );
                finite(com.is_finite())?;
                self.velocity_scratch[i] = (com.flush_subnormal(), w);
                self.commands
                    .push(instance.bodies[i], BodyWrite3d::Target(to.p, to.q));
            }
        }
        world.apply_batch_ordered(core::slice::from_mut(&mut self.commands))?;
        let state = &mut instance.state;
        for (i, &velocity) in self.velocity_scratch.iter().enumerate() {
            state.set_sweep(
                i,
                if state.bone_mode(i) == RagdollMode::Kinematic {
                    velocity
                } else {
                    (Vec3::ZERO, Vec3::ZERO)
                },
            );
        }
        state.set_sweep_tick(Some(world.step_index()));
        Ok(())
    }

    /// Validate both animation samples and sweep kinematic bones from the live pose to `current`.
    /// Use activation for a cut to a different starting pose.
    pub fn drive_kinematic(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        previous: &[BodyPose3d<P>],
        current: &[BodyPose3d<P>],
        dt: f32,
    ) -> Res {
        self.sweep_kinematic(world, slot, Some(previous), current, dt)
    }

    /// Caches parent-local animation targets for a slot with at least one active-drive bone.
    /// Translations are validated but do not change the joint offsets, and the root is not driven.
    /// Targets are projected into each joint's admissible swing/twist or hinge range before use.
    pub fn set_active_target(&mut self, slot: usize, local_poses: &[Transform3]) -> Res {
        self.cache_targets(slot, None, local_poses, 1.)
    }

    /// Cache a pose and the shortest-arc parent-space velocity between two animation samples.
    pub fn set_active_target_with_velocity(
        &mut self,
        slot: usize,
        prev_local: &[Transform3],
        curr_local: &[Transform3],
        dt: f32,
    ) -> Res {
        timestep(dt)?;
        self.cache_targets(slot, Some(prev_local), curr_local, dt)
    }

    fn cache_targets(
        &mut self,
        slot: usize,
        previous: Option<&[Transform3]>,
        current: &[Transform3],
        dt: f32,
    ) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        let state = &mut instance.state;
        check(
            state.has_any_active_drive()
                && current.len() == self.asset.bones().len()
                && previous.is_none_or(|p| p.len() == current.len()),
        )?;
        for (i, bone) in self.asset.bones().iter().enumerate() {
            let q = transform(current[i])?.q;
            let prev = previous.map(|p| transform(p[i])).transpose()?.map(|p| p.q);
            self.target_scratch[i] = bone
                .joint
                .map_or(Target::default(), |j| j.sample(prev, q, dt));
        }
        state.set_targets(&self.target_scratch);
        Ok(())
    }

    fn preflight_prepare(&self, world: &World3dCore<P>, dt: f32) -> Res<bool> {
        timestep(dt)?;
        let tick = world.step_index();
        check(self.state.tick != Some(tick))?;
        let gravity = world.gravity();
        let mut needs_world_mutation = false;
        for instance in &self.state.slots {
            for &body in instance.body_ids() {
                world.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
            }
            instance.check_joint_owners(world)?;
            if instance.mode() == RagdollMode::Parked {
                continue;
            }
            let slot = &instance.state;
            if needs_joint_journal(world, &self.asset, slot) {
                needs_world_mutation = true;
            }
            let hit = slot.hit_reaction();
            let had_hit = hit.is_active();
            if had_hit {
                needs_world_mutation = true;
            }
            if (slot.motors_dirty() || had_hit || self.has_wide_twist_joint)
                && (slot.has_any_active_drive() || had_hit)
            {
                needs_world_mutation = true;
            }
            let control = slot.control();
            if control.control_enabled()
                && ((control.gravity_compensation() > 0.0 && gravity != Vec3::ZERO)
                    || control.world_control_count() > 0)
            {
                needs_world_mutation = true;
            }
        }
        Ok(needs_world_mutation)
    }

    /// Publish changed motor targets, evaluate dual-space `PhysicsControl` balance forces and
    /// gravity compensation torques, and advance hit-reaction recovery timers once before stepping.
    ///
    /// With multiple pools, call this on each pool, then call `world.step(dt)` once.
    /// Call [Self::finish_step] on every pool before capturing world and pool snapshots.
    pub fn prepare_step(&mut self, world: &mut World3dCore<P>, dt: f32) -> Res {
        let needs_world_mutation = self.preflight_prepare(world, dt)?;
        let tick = world.step_index();
        if !needs_world_mutation {
            for instance in &mut self.state.slots {
                if instance.mode() == RagdollMode::Parked {
                    continue;
                }
                let slot = &mut instance.state;
                if slot.sweep_tick().is_some_and(|last| last != tick) {
                    slot.set_sweep_tick(None);
                }
            }
            self.state.tick = Some(tick);
            return Ok(());
        }
        let previous = self.state.tick;
        for (instance, journal) in self.state.slots.iter().zip(&mut self.slot_journals) {
            journal.capture(&instance.state);
        }
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            Self::prepare(
                world,
                dt,
                &self.asset,
                self.has_wide_twist_joint,
                &mut self.state.slots,
                &mut self.state.tick,
                &mut self.grav_force_scratch,
                &mut self.grav_moment_scratch,
            )
        });
        if result.is_err() {
            self.state.tick = previous;
            for (instance, journal) in self.state.slots.iter_mut().zip(&self.slot_journals) {
                journal.restore(&mut instance.state);
            }
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        world: &mut World3dCore<P>,
        dt: f32,
        asset: &RagdollAsset3d,
        has_wide_twist_joint: bool,
        instances: &mut [RagdollInstance3d],
        prepared_tick: &mut Option<u64>,
        grav_force_scratch: &mut [Vec3],
        grav_moment_scratch: &mut [Vec3],
    ) -> Res {
        timestep(dt)?;
        let tick = world.step_index();
        check(*prepared_tick != Some(tick))?;
        let gravity = world.gravity();
        for instance in instances {
            for &body in instance.body_ids() {
                world.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
            }
            if instance.mode() == RagdollMode::Parked {
                continue;
            }
            let slot = &mut instance.state;
            if slot.sweep_tick().is_some_and(|last| last != tick) {
                slot.set_sweep_tick(None);
            }
            sync_broken_joints(world, asset, instance)?;
            let slot = &instance.state;
            let mut dirty = None;
            let control = slot.control();
            let mut hit = slot.hit_reaction();
            let had_hit = hit.is_active();
            if (slot.motors_dirty() || had_hit || has_wide_twist_joint)
                && (slot.has_any_active_drive() || had_hit)
            {
                let clamped = instance.sync_motors(
                    world,
                    control,
                    hit,
                    |b| slot.bone_mode(b),
                    |j| slot.live_joint(j),
                    |i| slot.target(i),
                )?;
                dirty = Some(clamped || had_hit);
            }
            if control.control_enabled() {
                if control.gravity_compensation() > 0.0 && gravity != Vec3::ZERO {
                    apply_gravity_compensation(
                        world,
                        asset,
                        instance,
                        slot,
                        control,
                        hit,
                        gravity,
                        grav_force_scratch,
                        grav_moment_scratch,
                    )?;
                }
                if control.world_control_count() > 0 {
                    apply_world_controls(world, asset, instance, slot, control, hit, dt)?;
                }
            }
            if let Some(dirty) = dirty {
                instance.state.set_motors_dirty(dirty);
            }
            if had_hit {
                hit.advance(dt);
                instance.state.set_hit_reaction(hit);
            }
        }
        *prepared_tick = Some(tick);
        Ok(())
    }

    /// Project anchor separation in stable slot and joint order after a step.
    /// Solve only translation so angular limits, locks and velocities are preserved.
    /// Sleeping bones retain their residual drift.
    pub fn project_joint_positions(&mut self, world: &mut World3dCore<P>, iterations: u32) -> Res {
        // Avoid even checkpointing the world when every active slot is asleep.
        if iterations == 0
            || self.state.slots.iter().all(|instance| {
                instance.mode() == RagdollMode::Parked
                    || instance
                        .bodies
                        .iter()
                        .all(|&body| world.is_body_awake(body) == Some(false))
            })
        {
            return Ok(());
        }
        world.try_core_transaction(&mut self.checkpoint, |world| {
            for instance in &self.state.slots {
                if instance.mode() == RagdollMode::Parked {
                    continue;
                }
                let poses = &mut self.projection;
                poses.clear();
                for &body in &instance.bodies {
                    let pose = world
                        .body_transform(body)
                        .ok_or(PhysicsError::InvalidHandle)?;
                    let mobility = if world.is_body_awake(body) == Some(true) {
                        world
                            .body_mobility_world(body)
                            .ok_or(PhysicsError::InvalidHandle)?
                            .1
                    } else {
                        Vec3::ZERO
                    };
                    poses.push((pose, mobility));
                }
                if poses.iter().all(|(_, m)| *m == Vec3::ZERO) {
                    continue;
                }
                for _ in 0..iterations {
                    for j in 0..instance.joints.len() {
                        let Some(desc) = instance
                            .live_joint_id(j)
                            .and_then(|id| world.joint_desc(id))
                            .copied()
                        else {
                            continue;
                        };
                        let (a, b) = instance.joint_bones(j)?;
                        check(
                            desc.body_a == instance.bodies[a] && desc.body_b == instance.bodies[b],
                        )?;
                        project_anchors(poses, a, b, &desc)?;
                    }
                }
                for (&body, &(pose, mobility)) in instance.bodies.iter().zip(poses.iter()) {
                    if mobility != Vec3::ZERO && world.body_transform(body) != Some(pose) {
                        world.sync_body_transform(body, pose.p, pose.q, false)?;
                    }
                }
            }
            Ok(())
        })
    }

    /// Reconcile broken joints and collision exclusions after a shared world step.
    /// Call once per pool after the host steps the world and before taking snapshots.
    /// Repeated calls are harmless. Intact pools need no transaction or allocation.
    pub fn finish_step(&mut self, world: &mut World3dCore<P>) -> Res {
        let mut missing = false;
        for instance in &self.state.slots {
            // The event list only covers the most recent tick. Also catch joints
            // removed by the host, and validate surviving braces before cutting.
            missing |= instance.check_joint_owners(world)?;
        }
        if !missing {
            return Ok(());
        }
        for (instance, journal) in self.state.slots.iter().zip(&mut self.slot_journals) {
            journal.capture(&instance.state);
        }
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            sync_pool_joints(world, &self.asset, &mut self.state.slots)
        });
        if result.is_err() {
            for (instance, journal) in self.state.slots.iter_mut().zip(&self.slot_journals) {
                journal.restore(&mut instance.state);
            }
        }
        result
    }

    /// Drives and steps a world containing this pool on the calling thread.
    pub fn step(&mut self, world: &mut World3dCore<P>, dt: f32) -> Res {
        self.step_with_scheduler(world, dt, &InlineScheduler)
    }

    /// Drives and steps using the given scheduler. With several pools or other filters,
    /// call each pool's [Self::prepare_step], step the world once, then call each
    /// pool's [Self::finish_step] before capturing any snapshots.
    pub fn step_with_scheduler(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        let needs_world_mutation = self.preflight_prepare(world, dt)?;
        let previous = self.state.tick;
        let tick = world.step_index();
        if !needs_world_mutation {
            // Steady-state fast path: `prepare` has no world mutations to roll back, and
            // `world.step_with_scheduler` already handles its own transactionality when needed.
            let mut cleared_any_sweep = false;
            for (instance, journal) in self.state.slots.iter_mut().zip(&mut self.slot_journals) {
                if instance.mode() == RagdollMode::Parked {
                    journal.sweep_tick = None;
                    continue;
                }
                let slot = &mut instance.state;
                let saved = slot.sweep_tick();
                journal.sweep_tick = saved;
                if saved.is_some_and(|last| last != tick) {
                    slot.set_sweep_tick(None);
                    cleared_any_sweep = true;
                }
            }
            self.state.tick = Some(tick);
            let result = world.step_with_scheduler(dt, scheduler);
            if result.is_err() {
                self.state.tick = previous;
                if cleared_any_sweep {
                    for (instance, journal) in self.state.slots.iter_mut().zip(&self.slot_journals)
                    {
                        if journal.sweep_tick.is_some_and(|last| last != tick) {
                            instance.state.set_sweep_tick(journal.sweep_tick);
                        }
                    }
                }
                return result;
            }
            return self.finish_step(world);
        }
        for (instance, journal) in self.state.slots.iter().zip(&mut self.slot_journals) {
            journal.capture(&instance.state);
        }
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            Self::prepare(
                world,
                dt,
                &self.asset,
                self.has_wide_twist_joint,
                &mut self.state.slots,
                &mut self.state.tick,
                &mut self.grav_force_scratch,
                &mut self.grav_moment_scratch,
            )?;
            world.step_with_scheduler(dt, scheduler)?;
            sync_pool_joints(world, &self.asset, &mut self.state.slots)?;
            Ok(())
        });
        if result.is_err() {
            // The core journal undoes world edits; restore extension SlotState atomically too.
            self.state.tick = previous;
            for (instance, journal) in self.state.slots.iter_mut().zip(&self.slot_journals) {
                journal.restore(&mut instance.state);
            }
        }
        result
    }
}

fn project_anchors<P: WorldPos3>(
    poses: &mut [(BodyPose3d<P>, Vec3)],
    a: usize,
    b: usize,
    joint: &JointDesc3d,
) -> Res {
    let (pa, ma) = poses[a];
    let (pb, mb) = poses[b];
    let residual = pb.p.sub_to_f32(pa.p) + pb.q.rotate(joint.frame.local_anchor_b)
        - pa.q.rotate(joint.frame.local_anchor_a);
    let distance = residual.length();
    finite(distance.is_finite())?;
    if distance <= 1e-6 {
        return Ok(());
    }
    let mass = ma + mb;
    finite(mass.is_finite())?;
    let share = |w, total| if total > 0. { w / total } else { 0. };
    for (i, sign) in [(a, 1.), (b, -1.)] {
        let (pose, m) = &mut poses[i];
        let dx = Vec3::new(
            residual.x * share(m.x, mass.x),
            residual.y * share(m.y, mass.y),
            residual.z * share(m.z, mass.z),
        )
        .flush_subnormal();
        if dx != Vec3::ZERO {
            pose.p = pose.p.add_f32(dx * sign);
        }
    }
    Ok(())
}

fn needs_joint_journal<P: WorldPos3>(
    world: &World3dCore<P>,
    asset: &RagdollAsset3d,
    slot: &SlotState,
) -> bool {
    // A break during the host step requires a second, fallible pass that cuts
    // braces and releases collision exclusions. Journal that pass as well.
    let count = asset.bones().len() - 1 + asset.additional_joints().len();
    (0..count).filter_map(|i| slot.live_joint(i)).any(|id| {
        world
            .joint_desc(id)
            .is_none_or(|desc| desc.break_force.is_some() || desc.break_torque.is_some())
    })
}

fn sync_pool_joints<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    instances: &mut [RagdollInstance3d],
) -> Res {
    for instance in instances {
        sync_broken_joints(world, asset, instance)?;
    }
    Ok(())
}

fn sync_broken_joints<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    instance: &mut RagdollInstance3d,
) -> Res {
    let slot = &mut instance.state;
    let tree_joints = asset.bones().len() - 1;
    for idx in 0..tree_joints {
        let bone = idx + 1;
        if let Some(jid) = slot.live_joint(idx)
            && world.joint_desc(jid).is_none()
        {
            cleanup_detached_limb_cut(world, asset, &instance.bodies, bone, |j| {
                let prev = slot.live_joint(j);
                slot.set_live_joint(j, None);
                prev
            })?;
        }
    }
    for k in 0..asset.additional_joints().len() {
        let idx = tree_joints + k;
        if let Some(jid) = slot.live_joint(idx)
            && world.joint_desc(jid).is_none()
        {
            slot.set_live_joint(idx, None);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_gravity_compensation<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    instance: &RagdollInstance3d,
    slot: &SlotState,
    control: &ControlStorage,
    hit: HitReactionBlend3d,
    gravity: Vec3,
    force_acc: &mut [Vec3],
    moment_acc: &mut [Vec3],
) -> Res {
    force_acc.fill(Vec3::ZERO);
    moment_acc.fill(Vec3::ZERO);
    let bones = asset.bones();
    let masses = asset.mass_properties();
    let hit_active = hit.is_active();
    let hit_scale = hit.stiffness_scale();
    let gc = control.gravity_compensation();
    for i in (1..bones.len()).rev() {
        let mode = slot.bone_mode(i);
        if mode == RagdollMode::Kinematic || mode == RagdollMode::Parked {
            continue;
        }
        let bone = &bones[i];
        let (Some(parent), Some(joint)) = (bone.parent, bone.joint) else {
            continue;
        };
        let pose_i = instance.pose(world, i)?;
        let com_i = pose_i.p.add_f32(pose_i.q.rotate(masses[i].center));
        let pivot_i = pose_i.p.add_f32(pose_i.q.rotate(joint.child_frame.p));
        let weight_cancel = -gravity * masses[i].mass;
        let total_f = weight_cancel + force_acc[i];
        let total_m = com_i.sub_to_f32(pivot_i).cross(weight_cancel) + moment_acc[i];
        if slot.is_detached(i) {
            continue;
        }
        if parent > 0
            && !slot.is_detached(parent)
            && let Some(parent_joint) = bones[parent].joint
        {
            let pose_p = instance.pose(world, parent)?;
            let pivot_p = pose_p
                .p
                .add_f32(pose_p.q.rotate(parent_joint.child_frame.p));
            force_acc[parent] += total_f;
            moment_acc[parent] += total_m + pivot_i.sub_to_f32(pivot_p).cross(total_f);
        }
        // Limp descendants still contribute their load to driven ancestors.
        let Some(drive) = mode.drive() else {
            continue;
        };
        let bc = control.bone_control(i);
        let cap = baryx_foundation::math::min_f32(
            joint.drive.max_torque,
            drive.limited_by(joint.drive).max_torque * bc.max_torque_scale,
        );
        if cap <= 0.0 {
            continue;
        }
        let mut scale = gc * bc.gravity_compensation_scale;
        if hit_active && asset.is_in_subtree(i, hit.bone_index) {
            scale *= hit_scale;
        }
        if scale <= 0.0 {
            continue;
        }
        let mut tau = total_m * scale;
        let st = joint.limits.settings();
        if st.normal_half_cone_angle == 0.0 && st.plane_half_cone_angle == 0.0 {
            let axis = pose_i.q.rotate(joint.child_frame.q.rotate(Vec3::X));
            tau = axis * tau.dot(axis);
        }
        tau = clamp_vec3_len(tau, cap).flush_subnormal();
        if tau != Vec3::ZERO && world.is_body_awake(instance.bodies[i]) == Some(true) {
            world.apply_torque(instance.bodies[i], tau)?;
            if slot.bone_mode(parent) != RagdollMode::Kinematic {
                world.apply_torque(instance.bodies[parent], -tau)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_world_controls<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    instance: &RagdollInstance3d,
    slot: &SlotState,
    control: &ControlStorage,
    hit: HitReactionBlend3d,
    dt: f32,
) -> Res {
    let detached = slot.any_detached();
    // A cut disconnects the entire subtree, including unflagged descendants.
    let component = |mut bone: usize| {
        if detached {
            while let Some(parent) = asset.bones()[bone].parent {
                if slot.is_detached(bone) {
                    break;
                }
                bone = parent;
            }
            bone
        } else {
            0
        }
    };
    let hit_active = hit.is_active();
    let hit_scale = hit.stiffness_scale();
    let wc_count = control.world_control_count();
    for wc_idx in 0..wc_count {
        let ctrl = control.world_control(wc_idx);
        let i = ctrl.bone_index;
        let mode = slot.bone_mode(i);
        if mode == RagdollMode::Kinematic || mode == RagdollMode::Parked {
            continue;
        }
        let endpoint = ClosedLoopEndpoint3d::RigidBody {
            body: instance.bodies[i],
            local_anchor: Vec3::ZERO,
            local_rot: baryx_3d::Quat::IDENTITY,
        };
        let (target_d, target_lin, target_ang) = control.world_target(i);
        let target_pose = BodyPose3d::new(P::from_dvec3(target_d.p), target_d.q);
        let relax_scale = if hit_active && asset.is_in_subtree(i, hit.bone_index) {
            hit_scale
        } else {
            1.0
        };
        let root = component(i);
        let supported = || {
            asset
                .mass_properties()
                .iter()
                .enumerate()
                .filter(|&(b, _)| {
                    !matches!(
                        slot.bone_mode(b),
                        RagdollMode::Kinematic | RagdollMode::Parked
                    ) && component(b) == root
                })
        };
        let total_mass: f32 = supported().map(|(_, m)| m.mass).sum();
        let support = ctrl.solve(
            world,
            endpoint,
            target_pose,
            target_lin,
            target_ang,
            total_mass,
            relax_scale,
            dt,
        )?;
        if support == Vec3::ZERO || world.is_body_awake(instance.bodies[i]) != Some(true) {
            continue;
        }
        if !slot.has_any_active_drive() && !slot.has_any_kinematic() {
            // A limp floating skeleton has no joint torques to transmit a
            // concentrated support load. Support its weight at each COM while
            // leaving the six feedback rows at the requested bone origin.
            for (b, mass) in supported() {
                world.apply_force(instance.bodies[b], support * (mass.mass / total_mass))?;
            }
        } else {
            world.apply_force_at_point(instance.bodies[i], support, instance.pose(world, i)?.p)?;
        }
    }
    Ok(())
}
