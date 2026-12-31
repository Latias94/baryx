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

mod lifecycle;
mod step;
use lifecycle::create_slot;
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
    live_joints: Vec<Option<JointId>>,
}

impl SlotJournal {
    fn new(joint_count: usize) -> Self {
        Self {
            motors_dirty: true,
            hit_reaction: HitReactionBlend3d::default(),
            sweep_tick: None,
            live_joints: vec![None; joint_count],
        }
    }

    fn capture(&mut self, slot: &SlotState) {
        self.motors_dirty = slot.motors_dirty();
        self.sweep_tick = slot.sweep_tick();
        self.hit_reaction = slot.hit_reaction();
        for (j, dst) in self.live_joints.iter_mut().enumerate() {
            *dst = slot.live_joint(j);
        }
    }

    fn restore(&self, slot: &mut SlotState) {
        slot.set_sweep_tick(self.sweep_tick);
        slot.set_hit_reaction(self.hit_reaction);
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
            .map(|_| SlotJournal::new(joint_count))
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
            if joint.max_friction_torque > 0. {
                hash.push_u32(u32::MAX);
                hash.push_f32(joint.max_friction_torque)?;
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
    hash.push_u64(asset.additional_joints().len() as u64);
    for brace in asset.additional_joints() {
        hash.push_u64(brace.bone_a as u64);
        hash.push_u64(brace.bone_b as u64);
        hash.push_vec3(brace.frame.local_anchor_a)?;
        hash.push_vec3(brace.frame.local_anchor_b)?;
        hash.push_quat(brace.frame.local_rot_a)?;
        hash.push_quat(brace.frame.local_rot_b)?;
        hash_limits(hash, brace.limits)?;
        if brace.max_friction_torque > 0. {
            hash.push_u32(u32::MAX);
            hash.push_f32(brace.max_friction_torque)?;
        }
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
