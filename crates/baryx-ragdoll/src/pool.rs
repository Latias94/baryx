use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use baryx_3d::{
    BodyDesc3d, BodyId, BodyPose3d, BodyType, BodyWrite3d, CommandBuffer3d, CoreCheckpoint3d,
    InlineScheduler, JointDesc3d, JointId, JointKind3d, PhysicsError, TaskScheduler, Transform3,
    Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::hash::CanonicalHasher;

use crate::drive::{MotorMass, Target};
use crate::math::{Res, check, finite, read_poses, sample_velocity, timestep, transform};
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

    /// Inboard joints in child order (bone one first), followed by additional joints.
    pub fn joint_ids(&self) -> &[JointId] {
        &self.joints
    }

    /// Reports the current mode, including changes made by restoring a world snapshot.
    pub fn mode(&self) -> RagdollMode {
        self.state.mode()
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

    fn sync_motors<P: WorldPos3>(
        &self,
        world: &mut World3dCore<P>,
        mode: RagdollMode,
        masses: &[MotorMass],
        target: impl Fn(usize) -> Target,
    ) -> Res {
        for (index, &mass) in masses.iter().enumerate() {
            let child = index + 1;
            let id = self.joints[index];
            let JointKind3d::SwingTwist(st) = world
                .joint_desc(id)
                .ok_or(PhysicsError::InvalidHandle)?
                .kind
            else {
                return Err(PhysicsError::InvalidParameter);
            };
            let desired = if let Some(g) = mode.drive() {
                let bone = &self.asset.bones()[child];
                let joint = bone.joint.ok_or(PhysicsError::InvalidParameter)?;
                let parent = bone.parent.ok_or(PhysicsError::InvalidParameter)?;
                let mut sample = target(child);
                if st.twist_max - st.twist_min >= core::f32::consts::PI - 1e-5
                    && st.twist_max - st.twist_min < core::f32::consts::TAU - 1e-5
                {
                    let local = self
                        .pose(world, parent)?
                        .q
                        .inv_mul(self.pose(world, child)?.q);
                    sample.orientation =
                        joint.legal_goal(joint.joint_rotation(local), sample.orientation);
                }
                mass.motor(
                    g.limited_by(joint.drive),
                    sample,
                    st.normal_half_cone_angle == 0. && st.plane_half_cone_angle == 0.,
                )
            } else {
                None
            };
            // The setter wakes both bodies. Identical animation samples must allow sleep.
            let stored = desired.map(|mut motor| {
                // Mirror JointDesc3d validation, including its extra normalization round.
                motor.target_orientation =
                    motor.target_orientation.normalize().canonical_hemisphere();
                motor
            });
            if st.motor != stored {
                world.set_joint_swing_twist_motor(id, desired)?;
            }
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
/// once per tick. A failed [Self::step] rolls back motor edits and allows a retry.
pub struct RagdollPool3d<P: WorldPos3 = Vec3> {
    asset: RagdollAsset3d,
    instances: Vec<RagdollInstance3d>,
    filter: RagdollCollisionFilter,
    state: Arc<PoolState>,
    checkpoint: CoreCheckpoint3d<P>,
    commands: CommandBuffer3d<P>,
    velocity_scratch: Vec<(Vec3, Vec3)>,
    motor_mass: Vec<MotorMass>,
    target_scratch: Vec<Target>,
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
                bone.joint.map_or(Target::default(), |joint| {
                    joint.sample(None, bone.bind_pose.q, 1.)
                })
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

        let motor_mass = asset
            .bones()
            .iter()
            .enumerate()
            .filter_map(|(i, b)| Some(MotorMass::new(&asset, b.parent?, i, b.joint?)))
            .collect();
        Ok(Self {
            asset,
            instances,
            filter,
            state,
            checkpoint,
            commands: CommandBuffer3d::default(),
            velocity_scratch: vec![(Vec3::ZERO, Vec3::ZERO); bone_count],
            motor_mass,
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
        let centers =
            (body_type(mode) == BodyType::Dynamic).then_some(self.asset.mass_properties());
        fill_velocities(&mut self.velocity_scratch, previous, current, centers, dt)?;

        for (child, bone) in self.asset.bones().iter().enumerate() {
            instance.pose(world, child)?;
            self.target_scratch[child] =
                if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
                    joint.sample(
                        None,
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

        // Resuming a single body in place needs just one preflighted migration.
        // A checkpoint would share the disabled set and force a cold copy on every resume.
        if let &[body] = instance.body_ids()
            && !self.asset.is_stabilized()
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
                instance.sync_motors(world, mode, &self.motor_mass, |i| self.target_scratch[i])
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
                let shift =
                    angular.cross(pose.q.rotate(self.asset.mass_properties()[index].center));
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
        } else {
            let state = instance.state.lock();
            world.try_core_transaction(&mut self.checkpoint, |world| {
                for (index, &body) in instance.bodies.iter().enumerate() {
                    if parking {
                        world.set_body_enabled(body, false)?;
                    } else {
                        if migrate {
                            world.set_body_type(body, body_type(mode))?;
                        }
                        apply_mass(world, &self.asset, index, body, mode)?;
                        if !migrate {
                            continue;
                        }
                        world.set_body_linear_velocity(body, self.velocity_scratch[index].0)?;
                    }
                }
                if !parking {
                    instance.sync_motors(world, mode, &self.motor_mass, |i| state.target(i))?;
                }
                Ok(())
            })?;
        }
        instance.state.lock().set_mode(mode);
        Ok(())
    }

    /// Discard every joint warm start in a slot, including passive loop braces.
    pub fn reset_warm_start(&self, world: &mut World3dCore<P>, slot: usize) -> Res {
        let instance = self
            .instances
            .get(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        for &joint in instance.joint_ids() {
            world.reset_joint_warm_start(joint)?;
        }
        Ok(())
    }

    /// Sweep from live poses without snapping, even if the animation samples drift.
    /// Pass the same time interval to the next world step.
    pub fn drive_kinematic_to(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        target_poses: &[BodyPose3d<P>],
        dt: f32,
    ) -> Res {
        let instance = self
            .instances
            .get(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        check(
            instance.mode() == RagdollMode::Kinematic
                && target_poses.len() == instance.bodies.len(),
        )?;
        timestep(dt)?;
        self.commands.clear(world.step_index());
        for (i, &to) in target_poses.iter().enumerate() {
            sample_velocity(instance.pose(world, i)?, to, Vec3::ZERO, dt)?;
            self.commands
                .push(instance.bodies[i], BodyWrite3d::Target(to.p, to.q));
        }
        world.apply_batch_ordered(core::slice::from_mut(&mut self.commands))
    }

    /// Validate both animation samples and sweep from the live pose to the current sample.
    /// Use activation for a cut to a different starting pose.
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
        fill_velocities(&mut self.velocity_scratch, previous, current, None, dt)?;
        self.drive_kinematic_to(world, slot, current, dt)
    }

    /// Caches parent-local animation targets for an active slot. Translations are validated
    /// but do not change the joint offsets, and the root is not driven. Targets are projected
    /// into each joint's admissible swing/twist or hinge range before use.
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
            .instances
            .get(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        check(
            instance.mode().drive().is_some()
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
        instance.state.lock().set_targets(&self.target_scratch);
        Ok(())
    }

    /// Publish changed motor targets once before stepping the world. Native joint rows
    /// solve both motors and limits on every substep. Passive slots need no preparation.
    pub fn prepare_step(&mut self, world: &mut World3dCore<P>, dt: f32) -> Res {
        world.try_core_transaction(&mut self.checkpoint, |world| {
            Self::prepare(world, dt, &self.instances, &self.state, &self.motor_mass)
        })
    }

    fn prepare(
        world: &mut World3dCore<P>,
        dt: f32,
        instances: &[RagdollInstance3d],
        state: &PoolState,
        mass: &[MotorMass],
    ) -> Res {
        timestep(dt)?;
        let tick = world.step_index();
        check(state.prepared_tick() != Some(tick))?;
        for instance in instances {
            for &body in instance.body_ids() {
                world.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
            }
            if instance.mode().drive().is_some() {
                let slot = instance.state.lock();
                instance.sync_motors(world, slot.mode(), mass, |i| slot.target(i))?;
            }
        }
        state.set_prepared_tick(Some(tick));
        Ok(())
    }

    /// Drives and steps a world containing this pool on the calling thread.
    pub fn step(&mut self, world: &mut World3dCore<P>, dt: f32) -> Res {
        self.step_with_scheduler(world, dt, &InlineScheduler)
    }

    /// Drives and steps using the given scheduler. With several pools or other filters,
    /// call each pool's [Self::prepare_step], then step the world once.
    pub fn step_with_scheduler(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        let previous = self.state.prepared_tick();
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            Self::prepare(world, dt, &self.instances, &self.state, &self.motor_mass)?;
            world.step_with_scheduler(dt, scheduler)
        });
        if result.is_err() {
            // The core journal undoes motor edits but excludes extension state.
            self.state.set_prepared_tick(previous);
        }
        result
    }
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

fn fill_velocities<P: WorldPos3>(
    out: &mut [(Vec3, Vec3)],
    previous: &[BodyPose3d<P>],
    current: &[BodyPose3d<P>],
    centers: Option<&[baryx_geom3d::MassProperties3d]>,
    dt: f32,
) -> Res {
    check(previous.len() == out.len() && current.len() == out.len())?;
    timestep(dt)?;
    for (index, output) in out.iter_mut().enumerate() {
        let center = centers.map_or(Vec3::ZERO, |centers| centers[index].center);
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
    targets: &[Target],
) -> Res<RagdollInstance3d> {
    let mut bodies = Vec::with_capacity(bind.len());
    let mut joints = Vec::with_capacity(bind.len() - 1 + asset.additional_joints().len());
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
    for (child, bone) in asset.bones().iter().enumerate() {
        let (Some(parent), Some(joint)) = (bone.parent, bone.joint) else {
            continue;
        };
        let mut desc = JointDesc3d::swing_twist(
            bodies[parent],
            bodies[child],
            joint.frame(),
            joint.limits.settings(),
        );
        desc.extra_solver_iterations = 2;
        joints.push(world.create_joint(desc)?);
    }
    for brace in asset.additional_joints() {
        let desc = JointDesc3d::swing_twist(
            bodies[brace.bone_a],
            bodies[brace.bone_b],
            brace.frame,
            brace.limits.settings(),
        );
        joints.push(world.create_joint(desc)?);
    }
    for &(a, b) in asset.disabled_pairs() {
        world.ignore_body_pair(bodies[a], bodies[b])?;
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
    let mut hash = CanonicalHasher::new("baryx.ragdoll.topology.v2");
    hash.push_u64(asset.bones().len() as u64);
    hash.push_u32(asset.is_stabilized() as u32);
    for (bone, mass) in asset.bones().iter().zip(asset.mass_properties()) {
        hash.push_vec3(mass.center)?;
        hash.push_f32(mass.mass)?;
        hash.push_vec3(bone.bind_pose.p)?;
        hash.push_quat(bone.bind_pose.q)?;
        if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
            hash.push_u64(parent as u64);
            for frame in [joint.parent_frame, joint.child_frame] {
                hash.push_vec3(frame.p)?;
                hash.push_quat(frame.q)?;
            }
            hash_limits(&mut hash, joint.limits)?;
            for gain in [
                joint.drive.stiffness,
                joint.drive.damping,
                joint.drive.max_torque,
            ] {
                hash.push_f32(gain)?;
            }
        }
    }
    hash.push_u64(asset.additional_joints().len() as u64);
    for brace in asset.additional_joints() {
        hash.push_u64(brace.bone_a as u64);
        hash.push_u64(brace.bone_b as u64);
        hash.push_vec3(brace.frame.local_anchor_a)?;
        hash.push_vec3(brace.frame.local_anchor_b)?;
        hash.push_quat(brace.frame.local_rot_a)?;
        hash.push_quat(brace.frame.local_rot_b)?;
        hash_limits(&mut hash, brace.limits)?;
    }
    for mass in asset.mass_properties() {
        let tensor = mass.inertia;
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

fn hash_limits(hash: &mut CanonicalHasher, limits: RagdollJointLimits3d) -> Res {
    let st = limits.settings();
    for value in [
        st.normal_half_cone_angle,
        st.plane_half_cone_angle,
        st.twist_min,
        st.twist_max,
    ] {
        hash.push_f32(value)?;
    }
    Ok(())
}
