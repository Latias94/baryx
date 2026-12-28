use alloc::{boxed::Box, vec, vec::Vec};
use baryx_3d::{
    BodyDesc3d, BodyId, BodyPose3d, BodyType, BodyWrite3d, CommandBuffer3d, CoreCheckpoint3d,
    InlineScheduler, JointDesc3d, JointId, JointKind3d, PhysicsError, TaskScheduler, Transform3,
    Vec3, World3dCore, WorldPos3,
};
use baryx_core::RollbackParticipant;
use baryx_foundation::hash::CanonicalHasher;

use crate::control::{
    ClosedLoopEndpoint3d, HitReactionBlend3d, PhysicsControlSettings3d, clamp_vec3_len,
};
use crate::drive::{Target, controlled_gains, motor};
use crate::math::{Res, check, finite, read_poses, sample_velocity, timestep, transform};
use crate::state::{ControlStorage, PoolState, SlotState};
use crate::{RagdollAsset3d, RagdollCollisionFilter, RagdollJointLimits3d, RagdollMode};

const RAGDOLL_IGNORED_PAIRS_LAYER: u8 = 1;

/// Stable body and joint handles belonging to a single pool slot.
/// The handles are valid only in the world that created the pool.
pub struct RagdollInstance3d {
    asset: RagdollAsset3d,
    bodies: Box<[BodyId]>,
    joints: Box<[JointId]>,
    pub(crate) state: SlotState,
}

impl AsMut<SlotState> for RagdollInstance3d {
    fn as_mut(&mut self) -> &mut SlotState {
        &mut self.state
    }
}
impl AsRef<SlotState> for RagdollInstance3d {
    fn as_ref(&self) -> &SlotState {
        &self.state
    }
}
impl RagdollInstance3d {
    fn joint_bones(&self, j: usize) -> Res<(usize, usize)> {
        Ok(if j + 1 < self.bodies.len() {
            (
                self.asset.bones()[j + 1]
                    .parent
                    .ok_or(PhysicsError::InvalidParameter)?,
                j + 1,
            )
        } else {
            let brace = self.asset.additional_joints()[j + 1 - self.bodies.len()];
            (brace.bone_a, brace.bone_b)
        })
    }

    fn check_joint_owner(&self, j: usize, desc: &JointDesc3d) -> Res {
        let (a, b) = self.joint_bones(j)?;
        check((desc.body_a, desc.body_b) == (self.bodies[a], self.bodies[b]))
    }

    // Detached participant validation has no world reference. Check the paired
    // world as well before using a restored handle for any mutation. Missing
    // handles are reported separately so finish_step can reconcile them.
    fn check_joint_owners<P: WorldPos3>(&self, world: &World3dCore<P>) -> Res<bool> {
        let mut missing = false;
        for j in 0..self.joints.len() {
            if let Some(id) = self.state.live_joint(j) {
                match world.joint_desc(id) {
                    Some(desc) => self.check_joint_owner(j, desc)?,
                    None => missing = true,
                }
            }
        }
        Ok(missing)
    }

    /// Persistent body IDs in bone order, including disabled limbs.
    pub fn body_ids(&self) -> &[BodyId] {
        &self.bodies
    }

    /// Initial inboard joints in child order (bone one first), followed by additional joints.
    /// When limbs may have been detached and reattached, prefer [`Self::live_joint_id`].
    pub fn joint_ids(&self) -> &[JointId] {
        &self.joints
    }

    /// Returns the rollback-authoritative live joint handle at `joint_index`, or `None` if detached.
    pub fn live_joint_id(&self, joint_index: usize) -> Option<JointId> {
        if joint_index >= self.joints.len() {
            return None;
        }
        self.state.live_joint(joint_index)
    }

    /// Reports the current slot mode, including changes made by restoring the pool payload.
    pub fn mode(&self) -> RagdollMode {
        self.state.mode()
    }

    /// Reports the active mode of an individual bone (supporting partial ragdolls).
    pub fn bone_mode(&self, bone_index: usize) -> Option<RagdollMode> {
        if bone_index >= self.bodies.len() {
            return None;
        }
        Some(self.state.bone_mode(bone_index))
    }

    /// Returns `true` when individual subtrees of this slot run in different modes.
    pub fn is_partial(&self) -> bool {
        self.state.is_partial()
    }

    /// Returns `true` when `bone_index`'s inboard joint has been detached or broken.
    pub fn is_limb_detached(&self, bone_index: usize) -> Option<bool> {
        if bone_index >= self.bodies.len() {
            return None;
        }
        Some(self.state.is_detached(bone_index))
    }

    /// Returns the currently active localized hit-reaction blend state for this slot.
    pub fn hit_reaction(&self) -> HitReactionBlend3d {
        self.state.hit_reaction()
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

    #[allow(clippy::too_many_arguments)]
    fn sync_motors<P: WorldPos3>(
        &self,
        world: &mut World3dCore<P>,
        control: &ControlStorage,
        hit: HitReactionBlend3d,
        bone_mode: impl Fn(usize) -> RagdollMode,
        live_joint: impl Fn(usize) -> Option<JointId>,
        target: impl Fn(usize) -> Target,
    ) -> Res<bool> {
        self.check_joint_owners(world)?;
        let mut any_clamped = false;
        for index in 0..self.bodies.len() - 1 {
            let child = index + 1;
            let Some(id) = live_joint(index) else {
                continue;
            };
            let JointKind3d::SwingTwist(st) = world
                .joint_desc(id)
                .ok_or(PhysicsError::InvalidHandle)?
                .kind
            else {
                return Err(PhysicsError::InvalidParameter);
            };
            let mode = bone_mode(child);
            let desired = if let Some(gains) = mode.drive() {
                let gains = controlled_gains(gains, &self.asset, child, control, hit);
                let bone = &self.asset.bones()[child];
                let joint = bone.joint.ok_or(PhysicsError::InvalidParameter)?;
                let parent = bone.parent.ok_or(PhysicsError::InvalidParameter)?;
                let mut sample = target(child);
                if st.twist_max - st.twist_min < core::f32::consts::TAU - 1e-5 {
                    let local = self
                        .pose(world, parent)?
                        .q
                        .inv_mul(self.pose(world, child)?.q);
                    let legal = joint.legal_goal(joint.joint_rotation(local), sample.orientation);
                    if legal != sample.orientation {
                        any_clamped = true;
                        sample.orientation = legal;
                    }
                }
                motor(
                    gains.limited_by(joint.drive),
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
        Ok(any_clamped)
    }

    fn pose<P: WorldPos3>(&self, world: &World3dCore<P>, index: usize) -> Res<BodyPose3d<P>> {
        world
            .body_transform(self.bodies[index])
            .ok_or(PhysicsError::InvalidHandle)
    }
}

struct SlotJournal {
    motors_dirty: bool,
    hit_reaction: HitReactionBlend3d,
    sweep_tick: Option<u64>,
    detached: Vec<bool>,
    live_joints: Vec<Option<JointId>>,
}

impl SlotJournal {
    fn new(bone_count: usize, joint_count: usize) -> Self {
        Self {
            motors_dirty: true,
            hit_reaction: HitReactionBlend3d::default(),
            sweep_tick: None,
            detached: vec![false; bone_count],
            live_joints: vec![None; joint_count],
        }
    }

    fn capture(&mut self, slot: &SlotState) {
        self.motors_dirty = slot.motors_dirty();
        self.sweep_tick = slot.sweep_tick();
        self.hit_reaction = slot.hit_reaction();
        for (b, dst) in self.detached.iter_mut().enumerate() {
            *dst = slot.is_detached(b);
        }
        for (j, dst) in self.live_joints.iter_mut().enumerate() {
            *dst = slot.live_joint(j);
        }
    }

    fn restore(&self, slot: &mut SlotState) {
        slot.set_sweep_tick(self.sweep_tick);
        slot.set_hit_reaction(self.hit_reaction);
        for (b, &det) in self.detached.iter().enumerate() {
            slot.set_detached(b, det);
        }
        for (j, &jid) in self.live_joints.iter().enumerate() {
            slot.set_live_joint(j, jid);
        }
        slot.set_motors_dirty(self.motors_dirty);
    }
}

/// A fixed-capacity, rollback-aware pool of maximal-coordinate ragdolls.
///
/// Use only with the originating world. Keep the pool topology and its collider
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
    has_wide_twist_joint: bool,
    state: PoolState<RagdollInstance3d>,
    body_index: Vec<(BodyId, usize, usize)>,
    checkpoint: CoreCheckpoint3d<P>,
    commands: CommandBuffer3d<P>,
    projection: Vec<(BodyPose3d<P>, Vec3)>,
    velocity_scratch: Vec<(Vec3, Vec3)>,
    target_scratch: Vec<Target>,
    grav_force_scratch: Vec<Vec3>,
    grav_moment_scratch: Vec<Vec3>,
    joint_scratch: Vec<Option<JointId>>,
    slot_journals: Vec<SlotJournal>,
}

impl<P: WorldPos3> RagdollPool3d<P> {
    /// Replace the buffer with one snapshot. Use [RollbackParticipant::capture_state]
    /// explicitly to append to a shared buffer.
    pub fn capture_state(&self, out: &mut Vec<u8>) {
        out.clear();
        <Self as RollbackParticipant<P>>::capture_state(self, out);
    }

    /// Preallocates every body and joint, parks the slots, and prepares rollback storage.
    /// Call before taking gameplay snapshots. Use an origin clear of invalid world bounds.
    pub fn new(
        world: &mut World3dCore<P>,
        asset: RagdollAsset3d,
        capacity: usize,
        origin: BodyPose3d<P>,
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

        let mut body_index = Vec::with_capacity(body_count);
        let joint_count = bone_count - 1 + asset.additional_joints().len();
        let is_f64 = core::mem::size_of::<P>() == core::mem::size_of::<baryx_3d::DVec3>();
        let mut checkpoint = CoreCheckpoint3d::default();
        let topology = world.try_core_transaction(&mut checkpoint, |world| {
            for slot in 0..capacity {
                let instance = create_slot(world, &asset, &bind, &target_scratch)?;
                for (bone, &id) in instance.body_ids().iter().enumerate() {
                    body_index.push((id, slot, bone));
                }
                instances.push(instance);
            }
            topology_digest(&asset, &instances)
        })?;
        body_index.sort_unstable_by_key(|entry| entry.0.index);
        let state = PoolState {
            slots: instances,
            tick: None,
            topology,
            is_f64,
        };

        let has_wide_twist_joint = asset.bones().iter().skip(1).any(|bone| {
            bone.joint.is_some_and(|j| {
                let st = j.limits.settings();
                matches!(
                    baryx_3d::normalize_angular_limits(st.twist_min, st.twist_max),
                    baryx_3d::AngularLimitRange3d::Limited(lo, hi)
                        if hi - lo >= core::f32::consts::PI - 1.0e-4
                )
            })
        });
        let slot_journals = (0..capacity)
            .map(|_| SlotJournal::new(bone_count, joint_count))
            .collect();
        Ok(Self {
            asset,
            has_wide_twist_joint,
            body_index,
            state,
            checkpoint,
            commands: CommandBuffer3d::default(),
            projection: Vec::with_capacity(bone_count),
            velocity_scratch: vec![(Vec3::ZERO, Vec3::ZERO); bone_count],
            target_scratch,
            grav_force_scratch: vec![Vec3::ZERO; bone_count],
            grav_moment_scratch: vec![Vec3::ZERO; bone_count],
            joint_scratch: vec![None; joint_count],
            slot_journals,
        })
    }

    /// Restores a checkpoint after its matching world snapshot has been installed.
    /// For a shared world, capture both snapshots only after calling [Self::prepare_step]
    /// on every pool, stepping the world once, and calling [Self::finish_step] on every pool.
    /// Every live joint must exist in that world and connect the expected ordered
    /// bone pair. A mismatch leaves the entire pool unchanged.
    pub fn restore_with_world(&mut self, world: &World3dCore<P>, bytes: &[u8]) -> Res {
        self.state.restore_tier1_with(bytes, |instance, j, id| {
            let desc = world.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
            instance.check_joint_owner(j, desc)
        })
    }

    /// Immutable skeleton shared by all slots.
    pub fn asset(&self) -> &RagdollAsset3d {
        &self.asset
    }

    /// Total number of slots, occupied or vacant.
    pub fn capacity(&self) -> usize {
        self.state.slots.len()
    }

    /// Borrows an instance by slot number, even when it is parked.
    pub fn instance(&self, slot: usize) -> Option<&RagdollInstance3d> {
        self.state.slots.get(slot)
    }

    /// Contact predicate for every slot of this pool.
    pub fn collision_filter(&self) -> RagdollCollisionFilter<'_> {
        RagdollCollisionFilter::new(&self.asset, &self.state.slots, &self.body_index)
    }

    /// Configures dual-space `PhysicsControl` (world-space balance, parent-space per-bone gains,
    /// and gravity-compensation feedforward) for `slot`.
    pub fn set_physics_control(&mut self, slot: usize, settings: PhysicsControlSettings3d) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidParameter)?;
        let validated = settings.validated(self.asset.bones().len())?;
        let state = &mut instance.state;
        state.control.set_settings(&validated)?;
        state.set_motors_dirty(true);
        Ok(())
    }

    /// Reads the rollback-authoritative `PhysicsControlSettings3d` for `slot`.
    pub fn physics_control(&self, slot: usize) -> Option<PhysicsControlSettings3d> {
        self.state
            .slots
            .get(slot)
            .map(|instance| instance.state.control().to_settings())
    }

    /// Updates the desired world-space target pose and velocity for a bone controlled by
    /// [`crate::WorldSpaceControl3d`] without allocating.
    pub fn set_world_control_target(
        &mut self,
        slot: usize,
        bone_index: usize,
        pose: BodyPose3d<P>,
        linear_vel: Vec3,
        angular_vel: Vec3,
    ) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        instance
            .state
            .control
            .set_world_target(bone_index, pose, linear_vel, angular_vel, true)
    }

    /// Atomically validates and updates all bone world-space control targets from a world-space
    /// animation pose slice. Any invalid pose leaves existing targets untouched.
    pub fn set_world_control_poses(&mut self, slot: usize, poses: &[BodyPose3d<P>]) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        instance
            .state
            .control
            .set_world_targets_from_poses(poses, true)
    }

    /// Applies an impact impulse to `bone_index` and temporarily relaxes parent-space stiffness
    /// across the struck subtree, smoothly recovering back to full control over `recovery_seconds`.
    pub fn apply_hit_reaction(
        &mut self,
        world: &mut World3dCore<P>,
        slot: usize,
        bone_index: usize,
        impulse: Vec3,
        relax_strength: f32,
        recovery_seconds: f32,
    ) -> Res {
        let instance = self
            .state
            .slots
            .get_mut(slot)
            .ok_or(PhysicsError::InvalidHandle)?;
        check(instance.mode() != RagdollMode::Parked)?;
        finite(impulse.is_finite())?;
        let hit = HitReactionBlend3d::new_active(
            bone_index,
            self.asset.bones().len(),
            relax_strength,
            recovery_seconds,
        )?;
        let body = instance.bodies[bone_index];
        let state = &instance.state;
        let control = state.control();
        world.try_core_transaction(&mut self.checkpoint, |world| {
            let impulse = impulse.flush_subnormal();
            if state.bone_mode(bone_index) != RagdollMode::Kinematic && impulse != Vec3::ZERO {
                world.apply_impulse(body, impulse)?;
            }
            let _ = instance.sync_motors(
                world,
                control,
                hit,
                |b| state.bone_mode(b),
                |j| state.live_joint(j),
                |b| state.target(b),
            )?;
            Ok(())
        })?;
        instance.state.set_hit_reaction(hit);
        Ok(())
    }

    /// Returns the currently active localized hit-reaction state for `slot`.
    pub fn hit_reaction(&self, slot: usize) -> Option<HitReactionBlend3d> {
        self.state.slots.get(slot).map(|inst| inst.hit_reaction())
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
                    world.set_joint_break_thresholds(jid, None, None)?;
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
            for bone in 0..self.asset.bones().len() {
                state.set_detached(bone, false);
            }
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
        world.set_joint_break_thresholds(jid, break_force, break_torque)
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
        state.set_detached(bone_index, true);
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
            if instance.mode() == RagdollMode::Parked {
                continue;
            }
            let slot = &instance.state;
            instance.check_joint_owners(world)?;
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
            if instance.mode() == RagdollMode::Parked {
                continue;
            }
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
            sync_active_joints(world, &self.asset, &mut self.state.slots)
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
            if !world.events().broken_joints.is_empty() {
                return self.finish_step(world);
            }
            return Ok(());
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
            if !world.events().broken_joints.is_empty() {
                sync_active_joints(world, &self.asset, &mut self.state.slots)?;
            }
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

impl<P: WorldPos3> RollbackParticipant<P> for RagdollPool3d<P> {
    fn capture_state(&self, out: &mut Vec<u8>) {
        self.state.capture_tier1(out);
    }

    fn validate_state(&self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.state.validate(bytes, |_, _, _| Ok(())).map(|_| ())
    }
    fn restore_state(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
        self.state.restore_tier1(bytes)
    }

    fn shift_origin(&mut self, delta: P) -> Result<(), PhysicsError> {
        self.state.on_shift_origin_3d(delta.to_dvec3())
    }

    fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
        self.state.encode_deterministic(hasher);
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

fn cleanup_detached_limb_cut<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    bodies: &[BodyId],
    bone_index: usize,
    mut take_live_joint: impl FnMut(usize) -> Option<JointId>,
) -> Res {
    let tree_joints = asset.bones().len() - 1;
    if let Some(jid) = take_live_joint(bone_index - 1)
        && world.joint_desc(jid).is_some()
    {
        world.destroy_joint(jid)?;
    }
    for (k, brace) in asset.additional_joints().iter().enumerate() {
        let in_a = asset.is_in_subtree(brace.bone_a, bone_index);
        let in_b = asset.is_in_subtree(brace.bone_b, bone_index);
        if in_a != in_b {
            let idx = tree_joints + k;
            if let Some(jid) = take_live_joint(idx)
                && world.joint_desc(jid).is_some()
            {
                world.destroy_joint(jid)?;
            }
        }
    }
    for &(a, b) in asset.disabled_pairs() {
        let in_a = asset.is_in_subtree(a, bone_index);
        let in_b = asset.is_in_subtree(b, bone_index);
        if in_a != in_b {
            world.unignore_pair_in_layer(bodies[a], bodies[b], RAGDOLL_IGNORED_PAIRS_LAYER)?;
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

fn sync_active_joints<P: WorldPos3>(
    world: &mut World3dCore<P>,
    asset: &RagdollAsset3d,
    instances: &mut [RagdollInstance3d],
) -> Res {
    for instance in instances {
        if instance.mode() != RagdollMode::Parked {
            sync_broken_joints(world, asset, instance)?;
        }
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
        if slot.is_detached(bone) {
            continue;
        }
        if let Some(jid) = slot.live_joint(idx)
            && world.joint_desc(jid).is_none()
        {
            slot.set_detached(bone, true);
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

fn tree_joint_desc(asset: &RagdollAsset3d, bodies: &[BodyId], child: usize) -> Res<JointDesc3d> {
    let bone = &asset.bones()[child];
    let (Some(parent), Some(joint)) = (bone.parent, bone.joint) else {
        return Err(PhysicsError::InvalidParameter);
    };
    let mut desc = JointDesc3d::swing_twist(
        bodies[parent],
        bodies[child],
        joint.frame(),
        joint.limits.settings(),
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
        brace.limits.settings(),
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

fn topology_digest(asset: &RagdollAsset3d, instances: &[RagdollInstance3d]) -> Res<[u8; 32]> {
    let mut hash = CanonicalHasher::new("baryx.ragdoll.topology.v1");
    hash_asset(&mut hash, asset)?;
    hash.push_u64(instances.len() as u64);
    // All slots share one bind pose. Default control payloads omit these targets.
    if let Some(instance) = instances.first() {
        instance.state.control().hash_initial_targets(&mut hash);
    }
    for instance in instances {
        for &body in instance.body_ids() {
            hash.push_u64(body.raw());
        }
        for &joint in instance.joint_ids() {
            hash.push_u64(joint.raw());
        }
    }
    hash_priorities(&mut hash, asset);
    Ok(hash.finalize())
}

pub(crate) fn hash_asset(hash: &mut CanonicalHasher, asset: &RagdollAsset3d) -> Res {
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
            hash_limits(hash, joint.limits)?;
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
        hash_limits(hash, brace.limits)?;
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
    Ok(())
}

pub(crate) fn hash_priorities(hash: &mut CanonicalHasher, asset: &RagdollAsset3d) {
    if asset.has_constraint_priorities() {
        hash.push_u32(0x5052_494F);
        for &p in asset.constraint_priorities() {
            hash.push_u32(p);
        }
    }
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
