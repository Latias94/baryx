use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use baryx_3d::{
    BodyDesc3d, BodyId, BodyPose3d, BodyType, BodyWrite3d, CommandBuffer3d, CoreCheckpoint3d,
    InlineScheduler, JointAxis3d, JointDesc3d, JointId, JointKind3d, PhysicsError, Quat,
    TaskScheduler, Transform3, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::hash::CanonicalHasher;
use core::f32::consts::PI;

use crate::drive::{AngularMotion, joint_impulse};
use crate::math::{Res, check, finite, read_poses, rotation, sample_velocity, timestep, transform};
use crate::state::{PoolExtension, PoolState, SlotState};
use crate::{RagdollAsset3d, RagdollCollisionFilter, RagdollJointLimits3d, RagdollMode};

const DEFAULT_EXTENSION_ID: u32 = u32::from_le_bytes(*b"RAG3");

/// Stable body and joint handles belonging to a single pool slot.
/// The handles are valid only in the world that created the pool.
pub struct RagdollInstance3d {
    asset: RagdollAsset3d,
    bodies: Arc<[BodyId]>,
    joints: Box<[JointId]>,
    state: Arc<SlotState>,
}

impl RagdollInstance3d {
    /// Persistent body IDs in bone order, including disabled limbs.
    pub fn body_ids(&self) -> &[BodyId] {
        &self.bodies
    }

    /// Persistent inboard joint IDs in child bone order (bone one first).
    pub fn joint_ids(&self) -> &[JointId] {
        &self.joints
    }

    /// Reports the current mode, including changes made by restoring a world snapshot.
    pub fn mode(&self) -> RagdollMode {
        self.state.lock().mode()
    }

    /// Writes current bone transforms into an exactly sized output slice.
    /// Use the relative variant to retain precision when rendering large worlds.
    pub fn read_world_poses<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        out: &mut [Transform3],
    ) -> Res {
        self.read_world_poses_relative_to(world, P::default(), out)
    }

    /// Writes skinning transforms relative to a render origin, subtracting before narrowing.
    pub fn read_world_poses_relative_to<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        origin: P,
        out: &mut [Transform3],
    ) -> Res {
        read_poses(
            self.bodies.len(),
            out,
            |index| self.pose(world, index),
            |_| None,
            origin,
        )
    }

    /// Writes parent-local bone transforms, with the root relative to the world origin.
    pub fn read_local_bone_poses<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        out: &mut [Transform3],
    ) -> Res {
        self.read_local_bone_poses_relative_to(world, P::default(), out)
    }

    /// Writes parent-local bone transforms, with only the root relative to the supplied origin.
    pub fn read_local_bone_poses_relative_to<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        origin: P,
        out: &mut [Transform3],
    ) -> Res {
        read_poses(
            self.bodies.len(),
            out,
            |index| self.pose(world, index),
            |index| self.asset.bones()[index].parent,
            origin,
        )
    }

    /// Copies bone transforms without narrowing world positions.
    pub fn read_precise_world_poses<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        out: &mut [BodyPose3d<P>],
    ) -> Res {
        check(out.len() == self.bodies.len())?;
        for (index, output) in out.iter_mut().enumerate() {
            *output = self.pose(world, index)?;
        }
        Ok(())
    }

    fn pose<P: WorldPos3>(&self, world: &World3dCore<P>, index: usize) -> Res<BodyPose3d<P>> {
        world
            .body_transform(self.bodies[index])
            .ok_or(PhysicsError::InvalidHandle)
    }
}

/// A fixed-capacity, rollback-aware pool of maximal-coordinate ragdolls.
///
/// Use only with the originating world. Keep the registered topology and its collider
/// mass properties intact during rollback; callers can still apply impulses through body IDs.
/// The default precision is f32, and `RagdollPool3d<DVec3>` is inferred for an f64 world.
///
/// Reuse the pose arrays and pool between ticks. Once warmed up, drives and readback reuse
/// storage sized for the skeleton, even when a slot is parked and reactivated.
///
/// ```
/// # use baryx_3d::{BodyPose3d, PhysicsError, Quat, Vec3, World3d};
/// # use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let asset = RagdollAsset3d::humanoid_preset()?;
/// let root = BodyPose3d::new(Vec3::Y, Quat::IDENTITY);
/// let mut pose = vec![root; asset.bones().len()];
/// asset.write_bind_poses(root, &mut pose)?;
/// let mut pool = RagdollPool3d::new(&mut world, asset, 1, root)?;
/// let slot = pool.spawn(&mut world, RagdollMode::Dynamic, &pose, &pose, 0.01)?;
/// pool.park(&mut world, slot)?;
/// assert_eq!(pool.instance(slot).unwrap().mode(), RagdollMode::Parked);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Spawning fails if all slots are occupied or a pose sample is invalid. Prepare each pool
/// once per tick. A failed [Self::step] rolls back impulses and allows a retry.
pub struct RagdollPool3d<P: WorldPos3 = Vec3> {
    asset: RagdollAsset3d,
    instances: Vec<RagdollInstance3d>,
    filter: RagdollCollisionFilter,
    state: Arc<PoolState>,
    checkpoint: CoreCheckpoint3d<P>,
    commands: CommandBuffer3d<P>,
    velocity_scratch: Vec<(Vec3, Vec3)>,
    angular_scratch: Vec<AngularMotion>,
    target_scratch: Vec<Quat>,
}

impl<P: WorldPos3> RagdollPool3d<P> {
    /// Preallocates every body and joint, parks the slots, and installs the rollback extension.
    /// Call before taking gameplay snapshots. Use an origin clear of invalid world bounds.
    pub fn new(
        world: &mut World3dCore<P>,
        asset: RagdollAsset3d,
        capacity: usize,
        origin: BodyPose3d<P>,
    ) -> Res<Self> {
        Self::with_extension_id(world, asset, capacity, origin, DEFAULT_EXTENSION_ID)
    }

    /// Creates a pool with a host-assigned extension ID, allowing several assets in one world.
    pub fn with_extension_id(
        world: &mut World3dCore<P>,
        asset: RagdollAsset3d,
        capacity: usize,
        origin: BodyPose3d<P>,
        extension_id: u32,
    ) -> Res<Self> {
        let bone_count = asset.bones().len();
        let body_count = capacity
            .checked_mul(bone_count)
            .ok_or(PhysicsError::CapacityExceeded)?;
        check(capacity != 0)?;
        if body_count > baryx_core::MAX_DENSE_SLOTS.saturating_sub(world.body_count()) {
            return Err(PhysicsError::CapacityExceeded);
        }

        let mut bind = vec![origin; bone_count];
        asset.write_bind_poses(origin, &mut bind)?;
        let target_scratch: Vec<_> = asset
            .bones()
            .iter()
            .map(|bone| {
                bone.joint
                    .map_or(Quat::IDENTITY, |joint| joint.target(bone.bind_pose.q))
            })
            .collect();
        let mut instances = Vec::new();
        instances
            .try_reserve_exact(capacity)
            .map_err(|_| PhysicsError::CapacityExceeded)?;

        let mut filter = RagdollCollisionFilter::with_capacity(capacity)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let mut checkpoint = CoreCheckpoint3d::default();
        let state = world.try_core_transaction(&mut checkpoint, |world| {
            for _ in 0..capacity {
                let instance = create_slot(world, &asset, &bind, &target_scratch)?;
                filter.add_slot(&asset, &instance.bodies);
                slots.push(instance.state.clone());
                instances.push(instance);
            }
            filter.index_slots();
            let topology = topology_digest(&asset, &instances)?;
            let state = Arc::new(PoolState::new(slots.into_boxed_slice()));
            world.register_extension(Box::new(PoolExtension {
                id: extension_id,
                topology,
                state: state.clone(),
            }))?;
            Ok(state)
        })?;

        Ok(Self {
            asset,
            instances,
            filter,
            state,
            checkpoint,
            commands: CommandBuffer3d::default(),
            velocity_scratch: vec![(Vec3::ZERO, Vec3::ZERO); bone_count],
            angular_scratch: Vec::with_capacity(bone_count),
            target_scratch,
        })
    }

    /// Immutable skeleton shared by all slots.
    pub fn asset(&self) -> &RagdollAsset3d {
        &self.asset
    }

    /// Total number of slots, occupied or vacant.
    pub fn capacity(&self) -> usize {
        self.instances.len()
    }

    /// Borrows an instance by slot number, even when it is parked.
    pub fn instance(&self, slot: usize) -> Option<&RagdollInstance3d> {
        self.instances.get(slot)
    }

    /// Contact predicate for every slot of this pool.
    pub fn collision_filter(&self) -> &RagdollCollisionFilter {
        &self.filter
    }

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
            .instances
            .iter()
            .position(|instance| instance.mode() == RagdollMode::Parked)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.activate(world, slot, mode, previous, current, dt)?;
        Ok(slot)
    }

    /// Snaps a slot to the current world-space animation poses and transfers animation velocity.
    ///
    /// Both samples must be in bone order and exactly sized. The angular delta is the shortest
    /// arc, in world coordinates. Use this also for an animated-to-dynamic handoff on a live slot.
    /// Validation or world errors leave the activation uncommitted.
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
            .instances
            .get(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mode = mode.validated()?;
        check(mode != RagdollMode::Parked)?;
        let centers = (body_type(mode) == BodyType::Dynamic).then_some(self.asset.centers());
        fill_velocities(&mut self.velocity_scratch, previous, current, centers, dt)?;

        for (child, bone) in self.asset.bones().iter().enumerate() {
            instance.pose(world, child)?;
            self.target_scratch[child] =
                if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
                    joint.target(
                        current[parent]
                            .q
                            .normalize()
                            .inv_mul(current[child].q.normalize()),
                    )
                } else {
                    Quat::IDENTITY
                };
        }

        // Resuming a single body in place needs just one preflighted migration.
        // A checkpoint would share the disabled set and force a cold copy on every resume.
        if let &[body] = instance.body_ids()
            && world.is_body_enabled(body) == Some(false)
            && world.body_type(body) == Some(body_type(mode))
            && instance.pose(world, 0)? == current[0]
        {
            world.set_body_enabled(body, true)?;
            world.clear_body_forces(body)?;
            // The body is now awake and both velocities have already passed validation.
            let (linear, angular) = self.velocity_scratch[0];
            world.set_body_linear_velocity(body, linear)?;
            world.set_body_angular_velocity(body, angular)?;
        } else {
            world.try_core_transaction(&mut self.checkpoint, |world| {
                for (&body, pose) in instance.bodies.iter().zip(current) {
                    world.set_body_type(body, body_type(mode))?;
                    world.set_body_transform(body, pose.p, pose.q)?;
                }
                for (&body, &(linear, angular)) in
                    instance.bodies.iter().zip(&self.velocity_scratch)
                {
                    world.set_body_enabled(body, true)?;
                    world.clear_body_forces(body)?;
                    world.set_body_linear_velocity(body, linear)?;
                    world.set_body_angular_velocity(body, angular)?;
                }
                Ok(())
            })?;
        }
        let state = instance.state.lock();
        state.set_targets(&self.target_scratch);
        state.set_mode(mode);
        Ok(())
    }

    /// Disables all limbs without retiring any IDs, making the slot vacant.
    pub fn park(&mut self, world: &mut World3dCore<P>, slot: usize) -> Res {
        self.set_mode(world, slot, RagdollMode::Parked)
    }

    /// Changes a live slot's mode without snapping poses. Use [Self::activate] to unpark or
    /// to transfer velocity directly from a fresh animation sample.
    pub fn set_mode(&mut self, world: &mut World3dCore<P>, slot: usize, mode: RagdollMode) -> Res {
        let instance = self
            .instances
            .get(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mode = mode.validated()?;
        let old = instance.mode();
        check(old != RagdollMode::Parked || old == mode)?;
        let parking = mode == RagdollMode::Parked;
        let migrate = !parking && body_type(old) != body_type(mode);
        for (index, &body) in instance.bodies.iter().enumerate() {
            let pose = instance.pose(world, index)?;
            if migrate {
                let (linear, angular) = world
                    .body_velocity(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let shift = angular.cross(pose.q.rotate(self.asset.centers()[index]));
                let adjusted = if body_type(mode) == BodyType::Dynamic {
                    linear + shift
                } else {
                    linear - shift
                }
                .flush_subnormal();
                finite(adjusted.is_finite())?;
                self.velocity_scratch[index] = (adjusted, angular);
            }
        }
        if old == mode {
            return Ok(());
        }
        // Disabling a body clears pending force and torque in the same migration.
        // Clearing separately first would lose loads if the migration failed.
        if parking
            && let &[body] = instance.body_ids()
            && world.is_body_awake(body) == Some(true)
        {
            // A single awake body can be disabled atomically by the world itself.
            world.set_body_enabled(body, false)?;
        } else if parking || migrate {
            world.try_core_transaction(&mut self.checkpoint, |world| {
                for (index, &body) in instance.bodies.iter().enumerate() {
                    if parking {
                        world.set_body_enabled(body, false)?;
                    } else {
                        world.set_body_type(body, body_type(mode))?;
                        world.set_body_linear_velocity(body, self.velocity_scratch[index].0)?;
                    }
                }
                Ok(())
            })?;
        }
        instance.state.lock().set_mode(mode);
        Ok(())
    }

    /// Schedules a kinematic sweep from the previous to the current world-space sample.
    /// Pass the same time interval to the next world step. The engine includes the sweep
    /// velocity in contacts and ends the step at the exact target transforms.
    pub fn drive_kinematic(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        previous: &[BodyPose3d<P>],
        current: &[BodyPose3d<P>],
        dt: f32,
    ) -> Res {
        let instance = self
            .instances
            .get(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        check(instance.mode() == RagdollMode::Kinematic)?;
        fill_velocities(&mut self.velocity_scratch, previous, current, None, dt)?;
        self.commands.clear(world.step_index());
        for (index, &body) in instance.bodies.iter().enumerate() {
            let from = previous[index];
            let to = current[index];
            let pose = instance.pose(world, index)?;
            if pose.p != from.p || pose.q != rotation(from.q)? {
                self.commands.push(body, BodyWrite3d::Pose(from.p, from.q));
            }
            let (linear, angular) = self.velocity_scratch[index];
            self.commands
                .push(body, BodyWrite3d::Velocity(linear, angular));
            self.commands.push(body, BodyWrite3d::Target(to.p, to.q));
        }
        world.apply_batch_ordered(core::slice::from_mut(&mut self.commands))
    }

    /// Caches parent-local animation targets for an active slot. Translations are validated
    /// but do not change the joint offsets, and the root is not driven. Targets are projected
    /// into each joint's admissible swing/twist or hinge range before use.
    pub fn set_active_target(&mut self, slot: usize, local_poses: &[Transform3]) -> Res {
        let instance = self
            .instances
            .get(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        check(instance.mode().drive().is_some() && local_poses.len() == self.asset.bones().len())?;
        for ((target, &pose), bone) in self
            .target_scratch
            .iter_mut()
            .zip(local_poses)
            .zip(self.asset.bones())
        {
            let pose = transform(pose)?;
            *target = bone
                .joint
                .map_or(Quat::IDENTITY, |joint| joint.target(pose.q));
        }
        instance.state.lock().set_targets(&self.target_scratch);
        Ok(())
    }

    /// Queues the active PD and passive circular swing-limit impulses for the next tick.
    /// Call once per world step, before solving contacts. Hinge and twist limits are native
    /// joint rows; the circular swing limit is sampled once per tick rather than per substep.
    pub fn prepare_step(&mut self, world: &mut World3dCore<P>, dt: f32) -> Res {
        Self::prepare(
            world,
            dt,
            &self.asset,
            &self.instances,
            &self.state,
            &mut self.commands,
            &mut self.angular_scratch,
        )
    }

    fn prepare(
        world: &mut World3dCore<P>,
        dt: f32,
        asset: &RagdollAsset3d,
        instances: &[RagdollInstance3d],
        state: &PoolState,
        commands: &mut CommandBuffer3d<P>,
        angular_scratch: &mut Vec<AngularMotion>,
    ) -> Res {
        timestep(dt)?;
        let tick = world.step_index();
        check(state.prepared_tick() != Some(tick))?;
        commands.clear(tick);
        let mut any_impulse = false;
        for instance in instances {
            let state = instance.state.lock();
            let mode = state.mode();
            if matches!(mode, RagdollMode::Parked | RagdollMode::Kinematic) {
                continue;
            }
            let drive = mode.drive();
            angular_scratch.clear();
            for (index, (&body, &inverse_inertia)) in instance
                .bodies
                .iter()
                .zip(asset.inverse_inertias())
                .enumerate()
            {
                let (_, angular_velocity) = world
                    .body_velocity(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                angular_scratch.push(AngularMotion::new(
                    instance.pose(world, index)?.q,
                    angular_velocity,
                    inverse_inertia,
                ));
            }
            for (child, bone) in asset.bones().iter().enumerate() {
                let (Some(parent), Some(joint)) = (bone.parent, bone.joint) else {
                    continue;
                };
                if drive.is_none() {
                    let awake = |index: usize| {
                        world
                            .is_body_awake(instance.bodies[index])
                            .ok_or(PhysicsError::InvalidHandle)
                    };
                    if !matches!(joint.limits, RagdollJointLimits3d::SwingTwist { swing, .. } if swing > 0.0 && swing < PI)
                        || (!awake(parent)? && !awake(child)?)
                    {
                        continue;
                    }
                }
                let impulse = joint_impulse(
                    joint,
                    [angular_scratch[parent], angular_scratch[child]],
                    drive.map(|drive| (drive, state.target(child))),
                    dt,
                )?;
                if impulse != Vec3::ZERO {
                    angular_scratch[parent].apply_impulse(-impulse);
                    angular_scratch[child].apply_impulse(impulse);
                    commands.push(
                        instance.bodies[parent],
                        BodyWrite3d::AngularImpulse(-impulse),
                    );
                    commands.push(instance.bodies[child], BodyWrite3d::AngularImpulse(impulse));
                    any_impulse = true;
                }
            }
        }
        if any_impulse {
            world.apply_batch_ordered(core::slice::from_mut(commands))?;
        }
        state.set_prepared_tick(Some(tick));
        Ok(())
    }

    /// Drives and steps a world containing this pool on the calling thread.
    pub fn step(&mut self, world: &mut World3dCore<P>, dt: f32) -> Res {
        self.step_with_scheduler(world, dt, &InlineScheduler)
    }

    /// Drives and steps using the given scheduler. With several pools or other filters,
    /// call each pool's [Self::prepare_step], then step once with a combined filter.
    pub fn step_with_scheduler(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        let previous = self.state.prepared_tick();
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            Self::prepare(
                world,
                dt,
                &self.asset,
                &self.instances,
                &self.state,
                &mut self.commands,
                &mut self.angular_scratch,
            )?;
            world.step_with_filter(dt, scheduler, &self.filter)
        });
        if result.is_err() {
            // The core journal undoes impulses but excludes extension state.
            self.state.set_prepared_tick(previous);
        }
        result
    }
}

fn fill_velocities<P: WorldPos3>(
    out: &mut [(Vec3, Vec3)],
    previous: &[BodyPose3d<P>],
    current: &[BodyPose3d<P>],
    centers: Option<&[Vec3]>,
    dt: f32,
) -> Res {
    check(previous.len() == out.len() && current.len() == out.len())?;
    timestep(dt)?;
    for (index, output) in out.iter_mut().enumerate() {
        let center = centers.map_or(Vec3::ZERO, |centers| centers[index]);
        *output = sample_velocity(previous[index], current[index], center, dt)?;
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

fn create_slot<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    bind: &[BodyPose3d<P>],
    targets: &[Quat],
) -> Res<RagdollInstance3d> {
    let mut bodies = Vec::with_capacity(bind.len());
    let mut joints = Vec::with_capacity(bind.len() - 1);
    for (bone, pose) in asset.bones().iter().zip(bind) {
        let mut desc = BodyDesc3d::dynamic_at(pose.p);
        desc.rotation = pose.q;
        desc.linear_damping = 0.12;
        desc.angular_damping = 0.45;
        let body = world.create_body(desc)?;
        world.attach_shape(body, bone.collider())?;
        bodies.push(body);
    }
    for (child, bone) in asset.bones().iter().enumerate() {
        let (Some(parent), Some(joint)) = (bone.parent, bone.joint) else {
            continue;
        };
        let kind = match joint.limits {
            RagdollJointLimits3d::Revolute { angle }
            | RagdollJointLimits3d::SwingTwist {
                swing: 0.0,
                twist: angle,
            } => JointKind3d::Revolute(Some(angle), None),
            RagdollJointLimits3d::SwingTwist {
                twist: (lower, upper),
                ..
            } => {
                use JointAxis3d::{Free, Limited, Locked};
                JointKind3d::Generic6Dof([
                    Locked,
                    Locked,
                    Locked,
                    Limited(lower, upper),
                    Free,
                    Free,
                ])
            }
        };
        let mut desc = JointDesc3d::new(bodies[parent], bodies[child], joint.frame(), kind);
        desc.extra_solver_iterations = 2;
        joints.push(world.create_joint(desc)?);
    }
    for &body in &bodies {
        world.set_body_enabled(body, false)?;
    }
    Ok(RagdollInstance3d {
        asset: asset.clone(),
        bodies: bodies.into(),
        joints: joints.into_boxed_slice(),
        state: Arc::new(SlotState::new(targets)),
    })
}

fn topology_digest(asset: &RagdollAsset3d, instances: &[RagdollInstance3d]) -> Res<[u8; 32]> {
    let mut hash = CanonicalHasher::new("baryx.ragdoll.topology.v1");
    hash.push_u64(asset.bones().len() as u64);
    for (bone, &center) in asset.bones().iter().zip(asset.centers()) {
        hash.push_vec3(center)?;
        hash.push_vec3(bone.bind_pose.p)?;
        hash.push_quat(bone.bind_pose.q)?;
        if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
            hash.push_u64(parent as u64);
            for frame in [joint.parent_frame, joint.child_frame] {
                hash.push_vec3(frame.p)?;
                hash.push_quat(frame.q)?;
            }
            match joint.limits {
                RagdollJointLimits3d::Revolute { angle } => {
                    hash.push_u32(0);
                    hash.push_f32(angle.0)?;
                    hash.push_f32(angle.1)?;
                }
                RagdollJointLimits3d::SwingTwist { swing, twist } => {
                    hash.push_u32(1);
                    hash.push_f32(swing)?;
                    hash.push_f32(twist.0)?;
                    hash.push_f32(twist.1)?;
                }
            }
            for gain in [
                joint.drive.stiffness,
                joint.drive.damping,
                joint.drive.max_torque,
            ] {
                hash.push_f32(gain)?;
            }
        }
    }
    for tensor in asset.inverse_inertias() {
        for value in [
            tensor.xx, tensor.yy, tensor.zz, tensor.xy, tensor.xz, tensor.yz,
        ] {
            hash.push_f32(value)?;
        }
    }
    hash.push_u64(asset.disabled_pairs().len() as u64);
    for &(first, second) in asset.disabled_pairs() {
        hash.push_u64(first as u64);
        hash.push_u64(second as u64);
    }
    hash.push_u64(instances.len() as u64);
    for instance in instances {
        for &body in instance.body_ids() {
            hash.push_u64(body.raw());
        }
        for &joint in instance.joint_ids() {
            hash.push_u64(joint.raw());
        }
    }
    Ok(hash.finalize())
}
