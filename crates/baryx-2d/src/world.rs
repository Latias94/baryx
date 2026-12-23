//! Concrete `World2d` (`f32`) and additive `World2dF64` (hybrid `f64` world positions, `f32` local
//! solver), Two-Tier CoW zero-allocation rollback snapshots, and deterministic spatial queries
//! (ADR-0002, ADR-0004, ADR-0005, ADR-0008).

use alloc::vec::Vec;

use baryx_core::disjoint::{
    STATIC_DUMMY_ENCODED, decode_state_index, encode_dynamic_state, encode_readonly_state,
    is_dynamic_state,
};
use baryx_core::events::{
    AllowAllContactFilter, ContactEvent, ContactEventKind, PureParallelContactFilter,
    QuarantineEvent, SensorEvent, StepEvents,
};
use baryx_core::graph::ConstraintGraph;
use baryx_core::island::IslandTracker;
use baryx_core::rollback::{DigestMode, RollbackSnapshot};
use baryx_core::scheduler::TaskScheduler;
use baryx_core::solver_sets::{BodySlot, BodyType, SolverConfig, body_flags};
use baryx_foundation::bvh::{Bvh4BuildScratch2d, Bvh4Leaf2d, Bvh4Tree2d, CollisionFilter, Ray2d};
use baryx_foundation::cow::PagedCowVec;
use baryx_foundation::error::PhysicsError;
use baryx_foundation::fp_guard::DeterministicFpGuard;
use baryx_foundation::hash::{CanonicalHasher, DeterminismLog, DeterminismStage};
use baryx_foundation::id::{BodyId, IdPool, JointId, ShapeId};
use baryx_foundation::math::{
    Aabb2, Rot2, Transform2, Vec2, abs_f32, canonicalize_zero_f32, flush_subnormal_f32, max_f32,
    min_f32,
};
use baryx_foundation::simd::{Provenance, runtime_provenance};
use baryx_geom2d::{Shape2d, collide_shapes_2d, point_in_shape_2d, raycast_shape_2d};

#[cfg(feature = "f64-world")]
use baryx_foundation::math::{DVec2, WorldTransform2F64};

use crate::body::{
    BodyData2d, BodyDesc2d, BodyMoveRecord2d, BodyState2d, ShapeDesc2d, ShapeRecord2d,
};
use crate::contact::{ContactKey2d, ContactRecord2d};
use crate::joint::{JointDesc2d, JointKind2d, JointRecord2d};
use crate::solver::{ScratchSolver2d, solve_2d_step};

/// Exact raycast hit returned by [`World2d::cast_ray`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WorldRayHit2d {
    /// Hit ray parameter `t` in `[0.0, ray.max_t]`.
    pub t: f32,
    /// Hit point in world coordinates.
    pub point: Vec2,
    /// Outward surface normal at hit point.
    pub normal: Vec2,
    /// Hit shape handle.
    pub shape_id: ShapeId,
    /// Owning rigid body handle.
    pub body_id: BodyId,
    /// Shape user data.
    pub user_data: u64,
}

/// Two-Tier CoW zero-allocation rollback snapshot of [`World2d`] (ADR-0008).
#[derive(Clone, Debug, Default)]
pub struct World2dSnapshot {
    step_index: u64,
    gravity: Vec2,
    config: SolverConfig,
    /// Tier-0 CoW structural body slots (`Arc` pages shared unless bodies are added/removed).
    body_slots: PagedCowVec<BodySlot, 256>,
    body_user_data: PagedCowVec<u64, 512>,
    /// Tier-1 flat POD pools and state buffers copied in-place without heap churn.
    body_ids: IdPool,
    shape_ids: IdPool,
    joint_ids: IdPool,
    bodies: Vec<BodyData2d>,
    shapes: Vec<ShapeRecord2d>,
    joints: Vec<JointRecord2d>,
    contacts: Vec<ContactRecord2d>,
    graph: ConstraintGraph,
    islands: IslandTracker,
}

impl RollbackSnapshot for World2dSnapshot {
    #[inline(always)]
    fn step_index(&self) -> u64 {
        self.step_index
    }
}

/// Concrete `f32` 2D rigid-body physics world.
///
/// Enabling `feature = "f64-world"` never mutates `World2d`; it additively exposes `World2dF64`.
#[derive(Clone, Debug)]
pub struct World2d {
    step_index: u64,
    gravity: Vec2,
    config: SolverConfig,
    /// Tier-0 CoW structural directory (mutated only on create/destroy/attach/detach).
    body_slots: PagedCowVec<BodySlot, 256>,
    body_user_data: PagedCowVec<u64, 512>,
    body_ids: IdPool,
    shape_ids: IdPool,
    joint_ids: IdPool,
    /// Tier-1 flat POD arrays.
    bodies: Vec<BodyData2d>,
    shapes: Vec<ShapeRecord2d>,
    joints: Vec<JointRecord2d>,
    contacts: Vec<ContactRecord2d>,
    graph: ConstraintGraph,
    islands: IslandTracker,
    /// Broadphase trees (`static_bvh` rebuilt lazily only when static shapes change).
    static_bvh: Bvh4Tree2d,
    dynamic_bvh: Bvh4Tree2d,
    static_bvh_dirty: bool,
    dynamic_bvh_dirty: bool,
    /// Pre-allocated scratch buffers keeping `step()` allocation-free in steady state.
    static_leaves_scratch: Vec<Bvh4Leaf2d>,
    dynamic_leaves_scratch: Vec<Bvh4Leaf2d>,
    bvh_scratch: Bvh4BuildScratch2d,
    candidate_pairs: Vec<(u32, u32)>,
    next_contacts: Vec<ContactRecord2d>,
    solver_scratch: ScratchSolver2d,
    moved_bodies: Vec<BodyMoveRecord2d>,
    events: StepEvents,
    last_log: DeterminismLog,
}

impl Default for World2d {
    fn default() -> Self {
        Self::new()
    }
}

impl World2d {
    /// Creates an empty 2D world with standard downward gravity `(0.0, -9.81)`.
    pub fn new() -> Self {
        Self::with_config(Vec2::new(0.0, -9.81), SolverConfig::default())
    }

    /// Creates an empty 2D world with custom `gravity` and [`SolverConfig`].
    pub fn with_config(gravity: Vec2, config: SolverConfig) -> Self {
        Self {
            step_index: 0,
            gravity,
            config,
            body_slots: PagedCowVec::new(),
            body_user_data: PagedCowVec::new(),
            body_ids: IdPool::new(),
            shape_ids: IdPool::new(),
            joint_ids: IdPool::new(),
            bodies: Vec::new(),
            shapes: Vec::new(),
            joints: Vec::new(),
            contacts: Vec::new(),
            graph: ConstraintGraph::new(),
            islands: IslandTracker::new(),
            static_bvh: Bvh4Tree2d::default(),
            dynamic_bvh: Bvh4Tree2d::default(),
            static_bvh_dirty: true,
            dynamic_bvh_dirty: true,
            static_leaves_scratch: Vec::new(),
            dynamic_leaves_scratch: Vec::new(),
            bvh_scratch: Bvh4BuildScratch2d::default(),
            candidate_pairs: Vec::new(),
            next_contacts: Vec::new(),
            solver_scratch: ScratchSolver2d::default(),
            moved_bodies: Vec::new(),
            events: StepEvents::default(),
            last_log: DeterminismLog::default(),
        }
    }

    /// Validated constructor rejecting non-finite gravity or invalid [`SolverConfig`] fields.
    pub fn try_with_config(gravity: Vec2, config: SolverConfig) -> Result<Self, PhysicsError> {
        if !gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        validate_solver_config(&config)?;
        Ok(Self::with_config(gravity, config))
    }

    /// Replaces the world's [`SolverConfig`] after validating all numeric fields.
    pub fn set_config(&mut self, config: SolverConfig) -> Result<(), PhysicsError> {
        validate_solver_config(&config)?;
        self.config = config;
        Ok(())
    }

    /// Rebuilds any dirty static or dynamic query BVHs immediately so spatial queries reflect
    /// freshly spawned, destroyed, or teleported shapes prior to calling [`Self::step`].
    pub fn sync_queries(&mut self) {
        self.rebuild_broadphase(false);
    }

    /// Runtime provenance metadata reflecting the active SIMD backend.
    #[inline]
    pub fn provenance(&self) -> Provenance {
        runtime_provenance(self.config.simd_mode)
    }

    /// Current fixed simulation tick count.
    #[inline(always)]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    /// Current gravity vector.
    #[inline(always)]
    pub const fn gravity(&self) -> Vec2 {
        self.gravity
    }

    /// Updates world gravity vector (rejects non-finite inputs).
    pub fn set_gravity(&mut self, gravity: Vec2) -> Result<(), PhysicsError> {
        if !gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.gravity = gravity;
        Ok(())
    }

    /// Current solver configuration.
    #[inline(always)]
    pub const fn config(&self) -> &SolverConfig {
        &self.config
    }

    /// Mutable access to solver configuration.
    #[inline(always)]
    pub fn config_mut(&mut self) -> &mut SolverConfig {
        &mut self.config
    }

    /// Number of live rigid bodies.
    #[inline]
    pub fn body_count(&self) -> usize {
        self.body_ids.live_count()
    }

    /// Number of currently awake dynamic bodies.
    pub fn awake_dynamic_body_count(&self) -> usize {
        let mut count = 0usize;
        for idx in 0..self.bodies.len() {
            if let Some(slot) = self.body_slots.get(idx)
                && slot.is_alive()
                && slot.body_type() == BodyType::Dynamic
                && self.bodies[idx].awake
            {
                count += 1;
            }
        }
        count
    }

    /// Creates a rigid body, validating all finite transform and velocity fields.
    pub fn create_body(&mut self, desc: BodyDesc2d) -> Result<BodyId, PhysicsError> {
        if !desc.position.is_finite()
            || !desc.rotation.is_finite()
            || !desc.linear_velocity.is_finite()
            || !desc.angular_velocity.is_finite()
            || !desc.linear_damping.is_finite()
            || !desc.angular_damping.is_finite()
            || !desc.gravity_scale.is_finite()
            || desc.linear_damping < 0.0
            || desc.angular_damping < 0.0
        {
            return Err(PhysicsError::NonFinite);
        }

        let (index, generation) = self.body_ids.alloc();
        let idx = index as usize;
        if self.body_slots.len() <= idx {
            self.body_slots.resize_default(idx + 1);
        }
        if self.bodies.len() <= idx {
            self.bodies.resize(idx + 1, BodyData2d::default());
        }

        let mut flags = 0u32;
        if desc.enable_sleep {
            flags |= body_flags::ENABLE_SLEEP;
        }
        if desc.fixed_rotation {
            flags |= body_flags::FIXED_ROTATION;
        }
        if desc.is_bullet {
            flags |= body_flags::IS_BULLET;
        }

        if let Some(slot) = self.body_slots.get_mut(idx) {
            *slot = BodySlot::default();
            slot.set_body_type(desc.body_type);
            slot.set_flags(flags);
            slot.set_alive(true);
        }
        self.body_user_data.resize_default(idx + 1);
        if let Some(data) = self.body_user_data.get_mut(idx) {
            *data = desc.user_data;
        }

        let rot = desc.rotation.normalize();
        let tf = Transform2 {
            p: desc.position,
            q: rot,
        };
        let is_dyn = desc.body_type == BodyType::Dynamic;
        self.bodies[idx] = BodyData2d {
            transform: tf,
            prev_transform: tf,
            lin_vel: if desc.body_type == BodyType::Static {
                Vec2::ZERO
            } else {
                desc.linear_velocity
            },
            ang_vel: if desc.body_type == BodyType::Static || desc.fixed_rotation {
                0.0
            } else {
                desc.angular_velocity
            },
            world_center: desc.position,
            mass: if is_dyn { 1.0 } else { 0.0 },
            inv_mass: if is_dyn { 1.0 } else { 0.0 },
            inertia: if is_dyn && !desc.fixed_rotation {
                1.0
            } else {
                0.0
            },
            inv_inertia: if is_dyn && !desc.fixed_rotation {
                1.0
            } else {
                0.0
            },
            linear_damping: desc.linear_damping,
            angular_damping: desc.angular_damping,
            gravity_scale: desc.gravity_scale,
            awake: desc.body_type != BodyType::Static,
            ..BodyData2d::default()
        };

        Ok(BodyId::from_raw(index, generation))
    }

    /// Destroys a body together with its attached shapes and connected joints.
    pub fn destroy_body(&mut self, body_id: BodyId) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let b_idx = body_id.index as usize;
        let was_static = self
            .body_slots
            .get(b_idx)
            .is_some_and(|s| s.body_type() == BodyType::Static);

        // Detach owned shapes in O(k) via intrusive per-body shape list.
        let mut s_cursor = self.bodies[b_idx].first_shape;
        while s_cursor != u32::MAX {
            let s_idx = s_cursor as usize;
            let next = self.shapes[s_idx].next_body_shape;
            if self.shapes[s_idx].alive {
                self.shapes[s_idx].alive = false;
                self.shapes[s_idx].next_body_shape = u32::MAX;
                if let Some(gen_val) = self.shape_ids.generation_of(s_cursor) {
                    self.shape_ids.free(s_cursor, gen_val);
                }
            }
            s_cursor = next;
        }
        // Destroy connected joints, update partner non-colliding joint counts, and wake partners.
        for j_idx in 0..self.joints.len() {
            if self.joints[j_idx].alive
                && (self.joints[j_idx].desc.body_a == body_id
                    || self.joints[j_idx].desc.body_b == body_id)
            {
                let partner = if self.joints[j_idx].desc.body_a == body_id {
                    self.joints[j_idx].desc.body_b
                } else {
                    self.joints[j_idx].desc.body_a
                };
                if !self.joints[j_idx].desc.collide_connected {
                    let p_idx = partner.index as usize;
                    if p_idx < self.bodies.len() {
                        self.bodies[p_idx].non_colliding_joint_count = self.bodies[p_idx]
                            .non_colliding_joint_count
                            .saturating_sub(1);
                    }
                }
                self.joints[j_idx].alive = false;
                if let Some(gen_val) = self.joint_ids.generation_of(j_idx as u32) {
                    self.joint_ids.free(j_idx as u32, gen_val);
                }
                self.wake_body_internal(partner.index as usize);
            }
        }
        // Emit End events for any active touching contacts referencing this body, wake dynamic
        // partners, and prune them.
        let mut wake_partners = Vec::new();
        for c in &self.contacts {
            if c.body_a == body_id || c.body_b == body_id {
                if c.touching {
                    emit_contact_end(&mut self.events, c);
                }
                let partner = if c.body_a == body_id {
                    c.body_b
                } else {
                    c.body_a
                };
                wake_partners.push(partner.index as usize);
            }
        }
        for p_idx in wake_partners {
            self.wake_body_internal(p_idx);
        }
        self.contacts
            .retain(|c| c.body_a != body_id && c.body_b != body_id);

        if let Some(slot) = self.body_slots.get_mut(b_idx) {
            slot.set_alive(false);
            slot.shape_count = 0;
        }
        self.bodies[b_idx] = BodyData2d::default();
        self.body_ids.free(body_id.index, body_id.generation);
        if was_static {
            self.static_bvh_dirty = true;
        } else {
            self.dynamic_bvh_dirty = true;
        }
        Ok(())
    }

    /// Attaches a shape to `body_id` (`1:N` topology) and recomputes body mass properties.
    pub fn attach_shape(
        &mut self,
        body_id: BodyId,
        desc: ShapeDesc2d,
    ) -> Result<ShapeId, PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        desc.shape.validate()?;
        if !desc.local_transform.p.is_finite()
            || !desc.local_transform.q.is_finite()
            || !desc.density.is_finite()
            || !desc.friction.is_finite()
            || !desc.restitution.is_finite()
            || !desc.rolling_resistance.is_finite()
            || !desc.tangent_speed.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if desc.density < 0.0
            || desc.friction < 0.0
            || !(0.0..=1.0).contains(&desc.restitution)
            || desc.rolling_resistance < 0.0
        {
            return Err(PhysicsError::DegenerateShape);
        }
        let b_idx = body_id.index as usize;
        let body_type = self
            .body_slots
            .get(b_idx)
            .map(|s| s.body_type())
            .unwrap_or(BodyType::Static);
        if body_type == BodyType::Dynamic
            && matches!(desc.shape, Shape2d::Segment(_) | Shape2d::ChainSegment(_))
        {
            return Err(PhysicsError::DegenerateShape);
        }

        let (index, generation) = self.shape_ids.alloc();
        let s_idx = index as usize;
        if self.shapes.len() <= s_idx {
            self.shapes.resize(s_idx + 1, ShapeRecord2d::default());
        }

        let body_tf = self.bodies[b_idx].transform;
        let local_tf = Transform2 {
            p: desc.local_transform.p,
            q: desc.local_transform.q.normalize(),
        };
        let world_tf = compose_transform_2d(body_tf, local_tf);
        let aabb = desc.shape.compute_aabb(world_tf);

        let prev_head = self.bodies[b_idx].first_shape;
        self.bodies[b_idx].first_shape = index;
        self.shapes[s_idx] = ShapeRecord2d {
            alive: true,
            body_id,
            shape: desc.shape,
            local_transform: local_tf,
            density: desc.density,
            friction: desc.friction,
            restitution: desc.restitution,
            rolling_resistance: desc.rolling_resistance,
            tangent_speed: desc.tangent_speed,
            filter: desc.filter,
            is_sensor: desc.is_sensor,
            enable_hit_events: desc.enable_hit_events,
            user_data: desc.user_data,
            aabb,
            next_body_shape: prev_head,
        };

        if let Some(slot) = self.body_slots.get_mut(b_idx) {
            slot.shape_count += 1;
        }

        if body_type == BodyType::Static {
            self.static_bvh_dirty = true;
        } else {
            self.dynamic_bvh_dirty = true;
            self.recompute_body_mass(body_id);
        }
        Ok(ShapeId::from_raw(index, generation))
    }

    /// Creates a 2D constraint joint connecting `desc.body_a` and `desc.body_b`.
    pub fn create_joint(&mut self, desc: JointDesc2d) -> Result<JointId, PhysicsError> {
        if desc.body_a == desc.body_b
            || !self
                .body_ids
                .is_valid(desc.body_a.index, desc.body_a.generation)
            || !self
                .body_ids
                .is_valid(desc.body_b.index, desc.body_b.generation)
        {
            return Err(PhysicsError::InvalidHandle);
        }
        if !desc.hertz.is_finite() || !desc.damping_ratio.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if desc.hertz < 0.0 || desc.damping_ratio < 0.0 {
            return Err(PhysicsError::DegenerateShape);
        }
        validate_joint_kind(&desc.kind)?;

        let (index, generation) = self.joint_ids.alloc();
        let j_idx = index as usize;
        if self.joints.len() <= j_idx {
            self.joints.resize(j_idx + 1, JointRecord2d::default());
        }
        self.joints[j_idx] = JointRecord2d {
            alive: true,
            desc,
            linear_impulse: Vec2::ZERO,
            angular_impulse: 0.0,
            motor_impulse: 0.0,
            limit_impulse: 0.0,
        };
        if !desc.collide_connected {
            self.bodies[desc.body_a.index as usize].non_colliding_joint_count += 1;
            self.bodies[desc.body_b.index as usize].non_colliding_joint_count += 1;
        }
        // Wake joined dynamic bodies.
        self.wake_body_internal(desc.body_a.index as usize);
        self.wake_body_internal(desc.body_b.index as usize);
        Ok(JointId::from_raw(index, generation))
    }

    /// Destroys a previously created joint.
    pub fn destroy_joint(&mut self, joint_id: JointId) -> Result<(), PhysicsError> {
        if !self.joint_ids.is_valid(joint_id.index, joint_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let j_idx = joint_id.index as usize;
        let ba = self.joints[j_idx].desc.body_a.index as usize;
        let bb = self.joints[j_idx].desc.body_b.index as usize;
        if !self.joints[j_idx].desc.collide_connected {
            self.bodies[ba].non_colliding_joint_count =
                self.bodies[ba].non_colliding_joint_count.saturating_sub(1);
            self.bodies[bb].non_colliding_joint_count =
                self.bodies[bb].non_colliding_joint_count.saturating_sub(1);
        }
        self.joints[j_idx].alive = false;
        self.joint_ids.free(joint_id.index, joint_id.generation);
        self.wake_body_internal(ba);
        self.wake_body_internal(bb);
        Ok(())
    }

    /// Reads the current world transform of `body_id`.
    #[inline]
    pub fn body_transform(&self, body_id: BodyId) -> Option<Transform2> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return None;
        }
        Some(self.bodies[body_id.index as usize].transform)
    }

    /// Reads `(linear_velocity, angular_velocity)` of `body_id`.
    #[inline]
    pub fn body_velocity(&self, body_id: BodyId) -> Option<(Vec2, f32)> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return None;
        }
        let b = &self.bodies[body_id.index as usize];
        Some((b.lin_vel, b.ang_vel))
    }

    /// Returns `true` if `body_id` is currently awake.
    #[inline]
    pub fn is_body_awake(&self, body_id: BodyId) -> Option<bool> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return None;
        }
        Some(self.bodies[body_id.index as usize].awake)
    }

    /// Teleports `body_id` to `transform` and wakes it.
    pub fn set_body_transform(
        &mut self,
        body_id: BodyId,
        transform: Transform2,
    ) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if !transform.p.is_finite() || !transform.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let idx = body_id.index as usize;
        let tf = Transform2 {
            p: transform.p,
            q: transform.q.normalize(),
        };
        let b = &mut self.bodies[idx];
        b.transform = tf;
        b.world_center = tf.p + tf.q.rotate(b.local_center);
        b.teleported = true;
        self.wake_body_internal(idx);

        // Wake any sleeping dynamic bodies currently touching this body (e.g. moving a static
        // floor or teleporting a kinematic platform out from under a sleeping stack).
        let mut partners = Vec::new();
        for c in &self.contacts {
            if c.body_a == body_id {
                partners.push(c.body_b.index as usize);
            } else if c.body_b == body_id {
                partners.push(c.body_a.index as usize);
            }
        }
        for p_idx in partners {
            self.wake_body_internal(p_idx);
        }

        if self
            .body_slots
            .get(idx)
            .is_some_and(|s| s.body_type() == BodyType::Static)
        {
            self.static_bvh_dirty = true;
        } else {
            self.dynamic_bvh_dirty = true;
        }
        Ok(())
    }

    /// Sets linear and angular velocities of a dynamic or kinematic body.
    pub fn set_body_velocity(
        &mut self,
        body_id: BodyId,
        linear: Vec2,
        angular: f32,
    ) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if !linear.is_finite() || !angular.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let idx = body_id.index as usize;
        let slot = self.body_slots.get(idx).copied().unwrap_or_default();
        if slot.body_type() == BodyType::Static {
            return Ok(());
        }
        let b = &mut self.bodies[idx];
        b.lin_vel = linear;
        b.ang_vel = if (slot.flags() & body_flags::FIXED_ROTATION) != 0 {
            0.0
        } else {
            angular
        };
        if linear.length_squared() > 0.0 || abs_f32(angular) > 0.0 {
            self.wake_body_internal(idx);
        }
        Ok(())
    }

    /// Applies a continuous force (Newtons) to `body_id`'s center of mass for the next step.
    pub fn apply_force(&mut self, body_id: BodyId, force: Vec2) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if !force.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let idx = body_id.index as usize;
        if self
            .body_slots
            .get(idx)
            .is_some_and(|s| s.body_type() == BodyType::Dynamic)
        {
            self.bodies[idx].force += force;
            self.wake_body_internal(idx);
        }
        Ok(())
    }

    /// Applies an instantaneous linear impulse (N*s) at `body_id`'s center of mass.
    pub fn apply_impulse(&mut self, body_id: BodyId, impulse: Vec2) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if !impulse.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let idx = body_id.index as usize;
        if self
            .body_slots
            .get(idx)
            .is_some_and(|s| s.body_type() == BodyType::Dynamic)
        {
            let inv_m = self.bodies[idx].inv_mass;
            self.bodies[idx].lin_vel += impulse * inv_m;
            self.wake_body_internal(idx);
        }
        Ok(())
    }

    /// Shifts all body transforms by `-delta` for seamless floating-origin rebasing.
    pub fn shift_origin(&mut self, delta: Vec2) -> Result<(), PhysicsError> {
        if !delta.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        // Pre-validate finiteness so an extreme shift never leaves half-shifted NaN/Inf state.
        for idx in 0..self.bodies.len() {
            if self.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.bodies[idx].quarantined
            {
                let b = &self.bodies[idx];
                if !(b.transform.p - delta).is_finite()
                    || !(b.prev_transform.p - delta).is_finite()
                    || !(b.world_center - delta).is_finite()
                {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        for idx in 0..self.bodies.len() {
            if self.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.bodies[idx].quarantined
            {
                let b = &mut self.bodies[idx];
                b.transform.p -= delta;
                b.prev_transform.p -= delta;
                b.world_center -= delta;
            }
        }
        self.static_bvh_dirty = true;
        self.dynamic_bvh_dirty = true;
        Ok(())
    }

    /// Contiguous slice of bodies moved during the most recent `step` (zero-scan ECS sync).
    #[inline(always)]
    pub fn moved_bodies(&self) -> &[BodyMoveRecord2d] {
        &self.moved_bodies
    }

    /// Canonically sorted deterministic events from the most recent `step`.
    #[inline(always)]
    pub fn events(&self) -> &StepEvents {
        &self.events
    }

    /// Empty unless SolverConfig::enable_determinism_log was enabled for the most recent `step`.
    #[inline(always)]
    pub fn last_determinism_log(&self) -> &DeterminismLog {
        &self.last_log
    }

    /// Advances the simulation by fixed timestep `dt` (`> 0.0`) using `scheduler`.
    ///
    /// Performs **zero heap allocations in steady state** once internal scratch capacities warm up.
    pub fn step(&mut self, dt: f32, scheduler: &dyn TaskScheduler) -> Result<(), PhysicsError> {
        self.step_with_filter(dt, scheduler, &AllowAllContactFilter)
    }

    /// Advances the simulation by `dt` with a pure read-only [`PureParallelContactFilter`].
    pub fn step_with_filter(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
    ) -> Result<(), PhysicsError> {
        if !dt.is_finite() || dt <= 0.0 || !self.gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        validate_solver_config(&self.config)?;
        let _fp_guard = DeterministicFpGuard::enter();

        self.events.clear_preserving_capacity();
        self.moved_bodies.clear();
        self.last_log.clear();

        // Stage 0: Input Quarantine NaN firewall & prev_transform snapshot.
        for idx in 0..self.bodies.len() {
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            let b = &mut self.bodies[idx];
            b.prev_transform = b.transform;
            if !b.transform.p.is_finite()
                || !b.transform.q.is_finite()
                || !b.lin_vel.is_finite()
                || !b.ang_vel.is_finite()
                || !b.force.is_finite()
                || !b.torque.is_finite()
            {
                if !b.transform.p.is_finite() || !b.transform.q.is_finite() {
                    b.transform = Transform2::default();
                    b.prev_transform = Transform2::default();
                    b.world_center = Vec2::ZERO;
                }
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.0;
                b.force = Vec2::ZERO;
                b.torque = 0.0;
                b.awake = false;
                b.quarantined = true;
                if slot.body_type() == BodyType::Static {
                    self.static_bvh_dirty = true;
                } else {
                    self.dynamic_bvh_dirty = true;
                }
                if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: BodyId::from_raw(idx as u32, gen_val),
                        reason: PhysicsError::NonFinite,
                    });
                }
            }
        }

        // Stage 1: Broadphase (`Bvh4Tree2d` static lazy rebuild + dynamic rebuild + dual-tree BVTT).
        self.rebuild_broadphase(true);
        self.candidate_pairs.clear();
        self.dynamic_bvh.query_self_pairs(&mut self.candidate_pairs);
        self.dynamic_bvh
            .query_cross_pairs(&self.static_bvh, &mut self.candidate_pairs);
        // Canonicalize & sort candidate pairs so narrowphase & contact table stay width/thread-invariant.
        for pair in &mut self.candidate_pairs {
            if pair.0 > pair.1 {
                core::mem::swap(&mut pair.0, &mut pair.1);
            }
        }
        self.candidate_pairs.sort_unstable();
        self.candidate_pairs.dedup();
        self.record_stage_digest(DeterminismStage::BroadPhasePairs);

        // Stage 2: Narrowphase & sorted $O(C + P)$ merge-join persistence with warm-start matching.
        self.update_contacts_narrowphase(filter);
        self.record_stage_digest(DeterminismStage::NarrowPhaseManifolds);

        // Stage 3: Persistent island connectivity & wake propagation across touching contacts/joints.
        self.build_islands_and_propagate_wake();

        // Stage 4: Build awake solver states + 32-color `ConstraintGraph`.
        self.build_constraint_graph_and_states();
        self.record_stage_digest(DeterminismStage::IslandsAndColoring);

        // Stage 5: TGS Soft wide-SIMD substep solver.
        let post_warm_digest = solve_2d_step(
            self.step_index,
            dt,
            self.gravity,
            &self.config,
            &mut self.bodies,
            &mut self.contacts,
            &mut self.joints,
            &self.graph,
            &mut self.solver_scratch,
            scheduler,
        )?;
        if self.config.enable_determinism_log {
            self.last_log.record(
                self.step_index,
                DeterminismStage::PostWarmStart,
                post_warm_digest,
            );
        }
        self.record_stage_digest(DeterminismStage::PostIntegration);

        // Stage 6: Finalize transforms, CCD, output quarantine, sleep timers, events, MovedBodies.
        self.finalize_step(dt);
        // Refresh dynamic BVH after final post-step transforms so immediate queries are exact.
        self.dynamic_bvh_dirty = true;
        self.rebuild_broadphase(false);
        self.step_index += 1;
        self.record_stage_digest(DeterminismStage::PostSleepAndEvents);
        Ok(())
    }

    /// Captures a Two-Tier CoW rollback snapshot in-place into `dst` (**0 steady-state allocations**).
    pub fn capture_snapshot(&self, dst: &mut World2dSnapshot) {
        dst.step_index = self.step_index;
        dst.gravity = self.gravity;
        dst.config = self.config;
        dst.body_slots.restore_from(&self.body_slots);
        dst.body_user_data.restore_from(&self.body_user_data);
        self.body_ids.copy_into(&mut dst.body_ids);
        self.shape_ids.copy_into(&mut dst.shape_ids);
        self.joint_ids.copy_into(&mut dst.joint_ids);

        dst.bodies.clear();
        dst.bodies.extend_from_slice(&self.bodies);
        dst.shapes.clear();
        dst.shapes.extend_from_slice(&self.shapes);
        dst.joints.clear();
        dst.joints.extend_from_slice(&self.joints);
        dst.contacts.clear();
        dst.contacts.extend_from_slice(&self.contacts);
        self.graph.copy_into(&mut dst.graph);
        self.islands.copy_into(&mut dst.islands);
    }

    /// Restores the world state bit-for-bit from `snapshot` (**0 steady-state allocations**).
    pub fn restore_snapshot(&mut self, snapshot: &World2dSnapshot) {
        self.step_index = snapshot.step_index;
        self.gravity = snapshot.gravity;
        self.config = snapshot.config;
        self.body_slots.restore_from(&snapshot.body_slots);
        self.body_user_data.restore_from(&snapshot.body_user_data);
        snapshot.body_ids.copy_into(&mut self.body_ids);
        snapshot.shape_ids.copy_into(&mut self.shape_ids);
        snapshot.joint_ids.copy_into(&mut self.joint_ids);

        self.bodies.clear();
        self.bodies.extend_from_slice(&snapshot.bodies);
        self.shapes.clear();
        self.shapes.extend_from_slice(&snapshot.shapes);
        self.joints.clear();
        self.joints.extend_from_slice(&snapshot.joints);
        self.contacts.clear();
        self.contacts.extend_from_slice(&snapshot.contacts);
        snapshot.graph.copy_into(&mut self.graph);
        snapshot.islands.copy_into(&mut self.islands);

        self.events.clear_preserving_capacity();
        self.moved_bodies.clear();
        self.last_log.clear();

        // Rebuild both query BVHs in-place using reusable scratch (0 steady-state allocations)
        // so immediate post-rollback spatial queries never observe stale or out-of-bounds leaves.
        self.static_bvh_dirty = true;
        self.dynamic_bvh_dirty = true;
        self.rebuild_broadphase(false);
    }

    /// Computes a canonical BLAKE3 digest of this world's state (ADR-0002, ADR-0008).
    pub fn canonical_digest(&self, mode: DigestMode) -> Result<[u8; 32], PhysicsError> {
        let mut h = CanonicalHasher::new("baryx.world2d.v1");
        h.push_u64(self.step_index);
        h.push_vec2(self.gravity)?;

        for idx in 0..self.bodies.len() {
            let Some(slot) = self.body_slots.get(idx) else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            let b = &self.bodies[idx];
            h.push_u32(idx as u32);
            h.push_u32(slot.body_type() as u32);
            h.push_u32(u32::from(b.awake));
            h.push_vec2(b.transform.p)?;
            h.push_rot2(b.transform.q)?;
            h.push_vec2(b.lin_vel)?;
            h.push_f32(b.ang_vel)?;
            if mode == DigestMode::ExactInternal {
                h.push_u32(self.body_ids.generation_of(idx as u32).unwrap_or(0));
                h.push_vec2(b.force)?;
                h.push_f32(b.torque)?;
                h.push_f32(b.mass)?;
                h.push_f32(b.inertia)?;
                h.push_f32(b.linear_damping)?;
                h.push_f32(b.angular_damping)?;
                h.push_f32(b.sleep_time)?;
                h.push_u32(b.island_root);
            }
        }

        if mode == DigestMode::ExactInternal {
            // Hash live shapes and materials.
            h.push_u32(self.shapes.len() as u32);
            for (s_idx, s) in self.shapes.iter().enumerate() {
                if !s.alive {
                    continue;
                }
                h.push_u32(s_idx as u32);
                h.push_u32(self.shape_ids.generation_of(s_idx as u32).unwrap_or(0));
                h.push_u64(s.body_id.raw());
                h.push_vec2(s.local_transform.p)?;
                h.push_rot2(s.local_transform.q)?;
                h.push_f32(s.friction)?;
                h.push_f32(s.restitution)?;
                h.push_f32(s.rolling_resistance)?;
                h.push_f32(s.tangent_speed)?;
                h.push_u32(s.filter.memberships);
                h.push_u32(s.filter.filters);
                h.push_u32(u32::from(s.is_sensor));
            }
            h.push_u32(self.contacts.len() as u32);
            for c in &self.contacts {
                h.push_u32(c.key.shape_a);
                h.push_u32(c.key.shape_b);
                h.push_u32(c.latch_state);
                h.push_u32(u32::from(c.touching));
                h.push_u32(c.manifold.point_count as u32);
                h.push_f32(c.manifold.rolling_impulse)?;
                for pt in c.manifold.points() {
                    h.push_u32(pt.feature_id.0 as u32);
                    h.push_f32(pt.normal_impulse)?;
                    h.push_f32(pt.tangent_impulse)?;
                }
            }
            h.push_u32(self.joints.len() as u32);
            for (j_idx, j) in self.joints.iter().enumerate() {
                if !j.alive {
                    continue;
                }
                h.push_u32(j_idx as u32);
                h.push_u32(self.joint_ids.generation_of(j_idx as u32).unwrap_or(0));
                h.push_u64(j.desc.body_a.raw());
                h.push_u64(j.desc.body_b.raw());
                h.push_f32(j.desc.hertz)?;
                h.push_f32(j.desc.damping_ratio)?;
                h.push_vec2(j.linear_impulse)?;
                h.push_f32(j.angular_impulse)?;
                h.push_f32(j.motor_impulse)?;
                h.push_f32(j.limit_impulse)?;
            }
            for &m in self.graph.body_color_masks() {
                h.push_u32(m);
            }
        }
        Ok(h.finalize())
    }

    /// Deterministic nearest 2D raycast across both static and dynamic trees (**0 allocations**).
    pub fn cast_ray(&self, ray: Ray2d, filter: CollisionFilter) -> Option<WorldRayHit2d> {
        self.cast_ray_with_predicate(ray, filter, |_, _| true)
    }

    /// Deterministic nearest 2D raycast with a read-only filter predicate.
    pub fn cast_ray_with_predicate<P>(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        mut predicate: P,
    ) -> Option<WorldRayHit2d>
    where
        P: FnMut(ShapeId, BodyId) -> bool,
    {
        let mut best: Option<WorldRayHit2d> = None;
        let mut cur_ray = ray;

        let mut test_tree = |tree: &Bvh4Tree2d| {
            let mut local_best: Option<WorldRayHit2d> = None;
            let _ = tree.cast_ray(cur_ray, filter, self.config.simd_mode, |leaf, _, max_t| {
                let s_idx = leaf.leaf_id as usize;
                let srec = self.shapes.get(s_idx)?;
                if !srec.alive {
                    return None;
                }
                let b_idx = srec.body_id.index as usize;
                let bdata = self.bodies.get(b_idx)?;
                if bdata.quarantined {
                    return None;
                }
                let gen_val = self.shape_ids.generation_of(leaf.leaf_id)?;
                let sid = ShapeId::from_raw(leaf.leaf_id, gen_val);
                if !predicate(sid, srec.body_id) {
                    return None;
                }
                let w_tf = compose_transform_2d(bdata.transform, srec.local_transform);
                let sub_ray = Ray2d {
                    origin: cur_ray.origin,
                    dir: cur_ray.dir,
                    max_t,
                };
                let hit = raycast_shape_2d(&srec.shape, w_tf, sub_ray)?;
                let candidate = WorldRayHit2d {
                    t: hit.t,
                    point: hit.point,
                    normal: hit.normal,
                    shape_id: sid,
                    body_id: srec.body_id,
                    user_data: srec.user_data,
                };
                let take = match local_best {
                    None => true,
                    Some(prev) => {
                        candidate.t < prev.t
                            || (candidate.t == prev.t
                                && candidate.shape_id.raw() < prev.shape_id.raw())
                    }
                };
                if take {
                    local_best = Some(candidate);
                }
                Some(hit.t)
            });

            if let Some(cand) = local_best {
                let take = match best {
                    None => true,
                    Some(prev) => {
                        cand.t < prev.t
                            || (cand.t == prev.t && cand.shape_id.raw() < prev.shape_id.raw())
                    }
                };
                if take {
                    cur_ray.max_t = cand.t;
                    best = Some(cand);
                }
            }
        };

        test_tree(&self.static_bvh);
        test_tree(&self.dynamic_bvh);
        best
    }

    /// Queries all shapes whose exact AABB overlaps `aabb` and matches `filter` (**0 allocations**
    /// once caller's `out` buffer has capacity).
    pub fn query_aabb(&self, aabb: Aabb2, filter: CollisionFilter, out: &mut Vec<ShapeId>) {
        out.clear();
        if !aabb.min.is_finite() || !aabb.max.is_finite() {
            return;
        }
        let mut push_if_exact = |idx: u32| {
            let Some(srec) = self.shapes.get(idx as usize) else {
                return;
            };
            if !srec.alive || !srec.aabb.intersects(aabb) {
                return;
            }
            let b_idx = srec.body_id.index as usize;
            if self.bodies.get(b_idx).is_some_and(|b| b.quarantined) {
                return;
            }
            if let Some(gen_val) = self.shape_ids.generation_of(idx) {
                out.push(ShapeId::from_raw(idx, gen_val));
            }
        };
        self.static_bvh
            .query_aabb_with(aabb, filter, self.config.simd_mode, &mut push_if_exact);
        self.dynamic_bvh
            .query_aabb_with(aabb, filter, self.config.simd_mode, &mut push_if_exact);
        out.sort_unstable_by_key(|sid| sid.raw());
        out.dedup();
    }

    /// Returns all shapes containing `point` and matching `filter` (**0 allocations** once `out`
    /// has capacity).
    pub fn overlap_point(&self, point: Vec2, filter: CollisionFilter, out: &mut Vec<ShapeId>) {
        out.clear();
        if !point.is_finite() {
            return;
        }
        let eps = Vec2::splat(1.0e-5);
        self.query_aabb(Aabb2::new(point - eps, point + eps), filter, out);
        out.retain(|sid| {
            let Some(srec) = self.shapes.get(sid.index as usize) else {
                return false;
            };
            let Some(bdata) = self.bodies.get(srec.body_id.index as usize) else {
                return false;
            };
            let w_tf = compose_transform_2d(bdata.transform, srec.local_transform);
            point_in_shape_2d(&srec.shape, w_tf, point)
        });
    }

    fn wake_body_internal(&mut self, idx: usize) {
        if let Some(slot) = self.body_slots.get(idx)
            && slot.is_alive()
            && slot.body_type() != BodyType::Static
            && !self.bodies[idx].quarantined
        {
            self.bodies[idx].awake = true;
            self.bodies[idx].sleep_time = 0.0;
        }
    }

    /// Cancellation-free two-pass O(k) mass property computation over a body's intrusive shape list.
    fn recompute_body_mass(&mut self, body_id: BodyId) {
        let b_idx = body_id.index as usize;
        let Some(slot) = self.body_slots.get(b_idx).copied() else {
            return;
        };
        if slot.body_type() != BodyType::Dynamic {
            return;
        }

        // Pass 1: total mass & center of mass.
        let mut total_mass = 0.0f32;
        let mut weighted_center = Vec2::ZERO;
        let mut s_cursor = self.bodies[b_idx].first_shape;
        while s_cursor != u32::MAX {
            let s = &self.shapes[s_cursor as usize];
            if s.alive && !s.is_sensor {
                let mp = s.shape.compute_mass_properties(s.density);
                if mp.mass > 0.0 {
                    let c_in_body = s.local_transform.p + s.local_transform.q.rotate(mp.center);
                    total_mass += mp.mass;
                    weighted_center += c_in_body * mp.mass;
                }
            }
            s_cursor = s.next_body_shape;
        }

        if total_mass <= 1.0e-8 {
            return;
        }
        let local_c = weighted_center * (1.0 / total_mass);

        // Pass 2: inertia directly about `local_c` (eliminates parallel-axis cancellation).
        let mut inertia_about_com = 0.0f32;
        let mut s_cursor = self.bodies[b_idx].first_shape;
        while s_cursor != u32::MAX {
            let s = &self.shapes[s_cursor as usize];
            if s.alive && !s.is_sensor {
                let mp = s.shape.compute_mass_properties(s.density);
                if mp.mass > 0.0 {
                    let c_in_body = s.local_transform.p + s.local_transform.q.rotate(mp.center);
                    let dc = c_in_body - local_c;
                    inertia_about_com += mp.inertia + (mp.mass * dc.length_squared());
                }
            }
            s_cursor = s.next_body_shape;
        }

        let b = &mut self.bodies[b_idx];
        let old_world_c = b.world_center;
        let new_world_c = b.transform.p + b.transform.q.rotate(local_c);
        let d_wc = new_world_c - old_world_c;
        // Adjust linear velocity for COM shift on a rotating rigid body.
        b.lin_vel += Vec2::new(-b.ang_vel * d_wc.y, b.ang_vel * d_wc.x);
        b.local_center = local_c;
        b.world_center = new_world_c;
        b.mass = total_mass;
        b.inv_mass = 1.0 / total_mass;
        if (slot.flags() & body_flags::FIXED_ROTATION) != 0 {
            b.inertia = 0.0;
            b.inv_inertia = 0.0;
        } else {
            let inertia = max_f32(inertia_about_com, 1.0e-6 * total_mass);
            b.inertia = inertia;
            b.inv_inertia = 1.0 / inertia;
        }
    }

    fn rebuild_broadphase(&mut self, force_dynamic: bool) {
        let spec_pad = Vec2::splat(self.config.speculative_distance);

        if self.static_bvh_dirty {
            self.static_leaves_scratch.clear();
            for s_idx in 0..self.shapes.len() {
                let s = &mut self.shapes[s_idx];
                if !s.alive {
                    continue;
                }
                let b_idx = s.body_id.index as usize;
                let Some(slot) = self.body_slots.get(b_idx) else {
                    continue;
                };
                if !slot.is_alive()
                    || slot.body_type() != BodyType::Static
                    || self.bodies[b_idx].quarantined
                {
                    continue;
                }
                let w_tf = compose_transform_2d(self.bodies[b_idx].transform, s.local_transform);
                let aabb = s.shape.compute_aabb(w_tf);
                s.aabb = aabb;
                self.static_leaves_scratch.push(Bvh4Leaf2d {
                    bounds: Aabb2::new(aabb.min - spec_pad, aabb.max + spec_pad),
                    leaf_id: s_idx as u32,
                    tie_key: s_idx as u64,
                    filter: s.filter,
                });
            }
            self.static_bvh
                .rebuild_sah_with_scratch(&self.static_leaves_scratch, &mut self.bvh_scratch);
            self.static_bvh_dirty = false;
        }

        if force_dynamic || self.dynamic_bvh_dirty {
            self.dynamic_leaves_scratch.clear();
            for s_idx in 0..self.shapes.len() {
                let s = &mut self.shapes[s_idx];
                if !s.alive {
                    continue;
                }
                let b_idx = s.body_id.index as usize;
                let Some(slot) = self.body_slots.get(b_idx) else {
                    continue;
                };
                if !slot.is_alive()
                    || slot.body_type() == BodyType::Static
                    || self.bodies[b_idx].quarantined
                {
                    continue;
                }
                let w_tf = compose_transform_2d(self.bodies[b_idx].transform, s.local_transform);
                let aabb = s.shape.compute_aabb(w_tf);
                s.aabb = aabb;
                self.dynamic_leaves_scratch.push(Bvh4Leaf2d {
                    bounds: Aabb2::new(aabb.min - spec_pad, aabb.max + spec_pad),
                    leaf_id: s_idx as u32,
                    tie_key: s_idx as u64,
                    filter: s.filter,
                });
            }
            self.dynamic_bvh
                .rebuild_sah_with_scratch(&self.dynamic_leaves_scratch, &mut self.bvh_scratch);
            self.dynamic_bvh_dirty = false;
        }
    }

    fn update_contacts_narrowphase(&mut self, filter: &dyn PureParallelContactFilter) {
        self.next_contacts.clear();
        let mut old_cursor = 0usize;
        let old_len = self.contacts.len();

        for i in 0..self.candidate_pairs.len() {
            let (idx_a, idx_b) = self.candidate_pairs[i];
            if idx_a == idx_b {
                continue;
            }
            let key = ContactKey2d::new(idx_a, idx_b);

            // Advance previous sorted contacts strictly before `key` -> emit End events.
            while old_cursor < old_len && self.contacts[old_cursor].key < key {
                let dropped = &self.contacts[old_cursor];
                if dropped.touching {
                    emit_contact_end(&mut self.events, dropped);
                }
                old_cursor += 1;
            }

            let prev_rec = if old_cursor < old_len && self.contacts[old_cursor].key == key {
                let rec = self.contacts[old_cursor];
                old_cursor += 1;
                Some(rec)
            } else {
                None
            };

            let sa = &self.shapes[key.shape_a as usize];
            let sb = &self.shapes[key.shape_b as usize];
            if !sa.alive || !sb.alive || sa.body_id == sb.body_id {
                if let Some(prev) = &prev_rec
                    && prev.touching
                {
                    emit_contact_end(&mut self.events, prev);
                }
                continue;
            }
            let ba_idx = sa.body_id.index as usize;
            let bb_idx = sb.body_id.index as usize;
            let slot_a = self.body_slots.get(ba_idx).copied().unwrap_or_default();
            let slot_b = self.body_slots.get(bb_idx).copied().unwrap_or_default();
            if self.bodies[ba_idx].quarantined
                || self.bodies[bb_idx].quarantined
                || (slot_a.body_type() == BodyType::Static
                    && slot_b.body_type() == BodyType::Static)
                || !sa.filter.matches(sb.filter)
            {
                if let Some(prev) = &prev_rec
                    && prev.touching
                {
                    emit_contact_end(&mut self.events, prev);
                }
                continue;
            }

            // O(1) fast-path joint suppression: scan joints only when BOTH bodies have a
            // non-colliding joint attached.
            let mut suppressed_by_joint = false;
            if self.bodies[ba_idx].non_colliding_joint_count > 0
                && self.bodies[bb_idx].non_colliding_joint_count > 0
            {
                for j in &self.joints {
                    if j.alive
                        && !j.desc.collide_connected
                        && ((j.desc.body_a == sa.body_id && j.desc.body_b == sb.body_id)
                            || (j.desc.body_a == sb.body_id && j.desc.body_b == sa.body_id))
                    {
                        suppressed_by_joint = true;
                        break;
                    }
                }
            }
            if suppressed_by_joint {
                if let Some(prev) = &prev_rec
                    && prev.touching
                {
                    emit_contact_end(&mut self.events, prev);
                }
                continue;
            }

            let sid_a = ShapeId::from_raw(
                key.shape_a,
                self.shape_ids.generation_of(key.shape_a).unwrap_or(0),
            );
            let sid_b = ShapeId::from_raw(
                key.shape_b,
                self.shape_ids.generation_of(key.shape_b).unwrap_or(0),
            );
            if !filter.should_collide(
                sid_a,
                sa.body_id,
                self.body_user_data.get(ba_idx).copied().unwrap_or_default(),
                sid_b,
                sb.body_id,
                self.body_user_data.get(bb_idx).copied().unwrap_or_default(),
            ) {
                if let Some(prev) = &prev_rec
                    && prev.touching
                {
                    emit_contact_end(&mut self.events, prev);
                }
                continue;
            }

            let tf_a = compose_transform_2d(self.bodies[ba_idx].transform, sa.local_transform);
            let tf_b = compose_transform_2d(self.bodies[bb_idx].transform, sb.local_transform);
            let is_sensor = sa.is_sensor || sb.is_sensor;
            let sensor_is_b = !sa.is_sensor && sb.is_sensor;
            let spec = if is_sensor {
                0.0
            } else {
                self.config.speculative_distance
            };
            let mut manifold = collide_shapes_2d(&sa.shape, tf_a, &sb.shape, tf_b, spec);
            // Lift contact anchors from shape-local into body-local coordinates so 1:N compound
            // and offset shapes compute exact solver lever arms (`r = q * (anchor_body - local_center)`).
            for pt in manifold.points_mut() {
                pt.local_anchor_a =
                    sa.local_transform.p + sa.local_transform.q.rotate(pt.local_anchor_a);
                pt.local_anchor_b =
                    sb.local_transform.p + sb.local_transform.q.rotate(pt.local_anchor_b);
            }
            if let Some(prev) = &prev_rec
                && !self.bodies[ba_idx].teleported
                && !self.bodies[bb_idx].teleported
            {
                manifold.match_warm_start(&prev.manifold);
            }

            let has_manifold = manifold.point_count > 0;
            let min_sep = manifold
                .points()
                .iter()
                .map(|p| p.separation)
                .fold(f32::INFINITY, min_f32);
            let touching = if is_sensor {
                has_manifold && min_sep <= 0.0
            } else {
                has_manifold && min_sep <= 1.0e-4
            };
            let was_touching = prev_rec.is_some_and(|p| p.touching);

            if touching && !was_touching {
                if is_sensor {
                    let (sens_s, vis_s, sens_b, vis_b) = if sensor_is_b {
                        (sid_b, sid_a, sb.body_id, sa.body_id)
                    } else {
                        (sid_a, sid_b, sa.body_id, sb.body_id)
                    };
                    self.events.sensors.push(SensorEvent {
                        sensor_shape: sens_s,
                        visitor_shape: vis_s,
                        sensor_body: sens_b,
                        visitor_body: vis_b,
                        entered: true,
                    });
                } else {
                    self.events.contacts.push(ContactEvent {
                        shape_a: sid_a,
                        shape_b: sid_b,
                        body_a: sa.body_id,
                        body_b: sb.body_id,
                        kind: ContactEventKind::Begin,
                    });
                }
            } else if !touching
                && was_touching
                && let Some(prev) = &prev_rec
            {
                emit_contact_end(&mut self.events, prev);
            }

            let keep = if is_sensor { touching } else { has_manifold };
            if keep {
                self.next_contacts.push(ContactRecord2d {
                    key,
                    shape_a: sid_a,
                    shape_b: sid_b,
                    body_a: sa.body_id,
                    body_b: sb.body_id,
                    manifold,
                    friction: ContactRecord2d::mix_friction(sa.friction, sb.friction),
                    restitution: ContactRecord2d::mix_restitution(sa.restitution, sb.restitution),
                    rolling_resistance: ContactRecord2d::mix_rolling(
                        sa.rolling_resistance,
                        sb.rolling_resistance,
                    ),
                    tangent_speed: sa.tangent_speed + sb.tangent_speed,
                    has_manifold,
                    touching,
                    was_touching,
                    is_sensor,
                    sensor_is_b,
                    enable_hit_events: sa.enable_hit_events || sb.enable_hit_events,
                    latch_state: prev_rec.map_or(0, |p| p.latch_state),
                    max_approach_speed: 0.0,
                    total_normal_impulse: 0.0,
                });
            }
        }

        // Flush remaining dropped old contacts as End events.
        while old_cursor < old_len {
            let dropped = &self.contacts[old_cursor];
            if dropped.touching {
                emit_contact_end(&mut self.events, dropped);
            }
            old_cursor += 1;
        }

        core::mem::swap(&mut self.contacts, &mut self.next_contacts);
    }

    fn build_islands_and_propagate_wake(&mut self) {
        // Pre-pass: wake sleeping dynamic bodies in contact with or joined to a moving/teleported
        // kinematic body.
        for c in &self.contacts {
            if c.is_sensor || !c.has_manifold {
                continue;
            }
            let ba = c.body_a.index as usize;
            let bb = c.body_b.index as usize;
            let sa = self.body_slots.get(ba).copied().unwrap_or_default();
            let sb = self.body_slots.get(bb).copied().unwrap_or_default();
            if !sa.is_alive()
                || !sb.is_alive()
                || self.bodies[ba].quarantined
                || self.bodies[bb].quarantined
            {
                continue;
            }
            let kin_a = sa.body_type() == BodyType::Kinematic
                && (self.bodies[ba].teleported
                    || self.bodies[ba].lin_vel.length_squared() > 0.0
                    || abs_f32(self.bodies[ba].ang_vel) > 0.0);
            let kin_b = sb.body_type() == BodyType::Kinematic
                && (self.bodies[bb].teleported
                    || self.bodies[bb].lin_vel.length_squared() > 0.0
                    || abs_f32(self.bodies[bb].ang_vel) > 0.0);
            if sa.body_type() == BodyType::Dynamic && kin_b {
                self.bodies[ba].awake = true;
                self.bodies[ba].sleep_time = 0.0;
            } else if sb.body_type() == BodyType::Dynamic && kin_a {
                self.bodies[bb].awake = true;
                self.bodies[bb].sleep_time = 0.0;
            }
        }
        for j in &self.joints {
            if !j.alive {
                continue;
            }
            let ba = j.desc.body_a.index as usize;
            let bb = j.desc.body_b.index as usize;
            let sa = self.body_slots.get(ba).copied().unwrap_or_default();
            let sb = self.body_slots.get(bb).copied().unwrap_or_default();
            if !sa.is_alive()
                || !sb.is_alive()
                || self.bodies[ba].quarantined
                || self.bodies[bb].quarantined
            {
                continue;
            }
            let kin_a = sa.body_type() == BodyType::Kinematic
                && (self.bodies[ba].teleported
                    || self.bodies[ba].lin_vel.length_squared() > 0.0
                    || abs_f32(self.bodies[ba].ang_vel) > 0.0);
            let kin_b = sb.body_type() == BodyType::Kinematic
                && (self.bodies[bb].teleported
                    || self.bodies[bb].lin_vel.length_squared() > 0.0
                    || abs_f32(self.bodies[bb].ang_vel) > 0.0);
            if sa.body_type() == BodyType::Dynamic && kin_b {
                self.bodies[ba].awake = true;
                self.bodies[ba].sleep_time = 0.0;
            } else if sb.body_type() == BodyType::Dynamic && kin_a {
                self.bodies[bb].awake = true;
                self.bodies[bb].sleep_time = 0.0;
            }
        }

        self.islands.begin_frame(self.bodies.len());
        for idx in 0..self.bodies.len() {
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive()
                || slot.body_type() != BodyType::Dynamic
                || self.bodies[idx].quarantined
            {
                continue;
            }
            let b = &self.bodies[idx];
            let can_sleep = !b.awake;
            self.islands
                .register_dynamic(idx as u32, b.awake, can_sleep);
        }

        for c in &self.contacts {
            if c.is_sensor || !c.has_manifold {
                continue;
            }
            let ba = c.body_a.index as usize;
            let bb = c.body_b.index as usize;
            let da = self
                .body_slots
                .get(ba)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                && !self.bodies[ba].quarantined;
            let db = self
                .body_slots
                .get(bb)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                && !self.bodies[bb].quarantined;
            if da && db {
                let approaching = (self.bodies[ba].awake ^ self.bodies[bb].awake)
                    && c.manifold
                        .normal
                        .dot(self.bodies[bb].lin_vel - self.bodies[ba].lin_vel)
                        < -1.0e-4;
                if c.touching || approaching {
                    self.islands.union_dynamic(ba as u32, bb as u32);
                }
            }
        }
        for j in &self.joints {
            if !j.alive {
                continue;
            }
            let ba = j.desc.body_a.index as usize;
            let bb = j.desc.body_b.index as usize;
            let da = self
                .body_slots
                .get(ba)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                && !self.bodies[ba].quarantined;
            let db = self
                .body_slots
                .get(bb)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                && !self.bodies[bb].quarantined;
            if da && db {
                self.islands.union_dynamic(ba as u32, bb as u32);
            }
        }

        // Propagate wake flags without putting awake islands to sleep yet (sleep happens post-solve).
        self.islands.finalize(false);
        for idx in 0..self.bodies.len() {
            let Some(slot) = self.body_slots.get(idx) else {
                continue;
            };
            if slot.is_alive()
                && slot.body_type() == BodyType::Dynamic
                && !self.bodies[idx].quarantined
            {
                let root = self.islands.island_root(idx as u32);
                let island_awake = self.islands.is_island_awake(idx as u32);
                self.bodies[idx].island_root = root;
                if island_awake && !self.bodies[idx].awake {
                    self.bodies[idx].awake = true;
                    self.bodies[idx].sleep_time = 0.0;
                }
            }
        }
    }

    fn build_constraint_graph_and_states(&mut self) {
        let scratch = &mut self.solver_scratch;
        scratch.dynamic_awake_bodies.clear();
        scratch.awake_states.clear();
        scratch.readonly_states.clear();
        scratch.readonly_states.push(BodyState2d::default()); // Index 0 = static dummy.
        scratch.body_to_encoded.clear();
        scratch
            .body_to_encoded
            .resize(self.bodies.len(), STATIC_DUMMY_ENCODED);

        for idx in 0..self.bodies.len() {
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            let b = &self.bodies[idx];
            match slot.body_type() {
                BodyType::Static => {
                    scratch.body_to_encoded[idx] = STATIC_DUMMY_ENCODED;
                }
                BodyType::Kinematic => {
                    let ro_idx = scratch.readonly_states.len() as u32;
                    scratch.readonly_states.push(BodyState2d {
                        lin_vel: b.lin_vel,
                        ang_vel: b.ang_vel,
                        delta_pos: Vec2::ZERO,
                        delta_rot: Rot2::IDENTITY,
                        flags: 0,
                    });
                    scratch.body_to_encoded[idx] = encode_readonly_state(ro_idx);
                }
                BodyType::Dynamic => {
                    if b.awake {
                        let awake_idx = scratch.awake_states.len() as u32;
                        scratch.dynamic_awake_bodies.push(idx as u32);
                        scratch.awake_states.push(BodyState2d {
                            lin_vel: b.lin_vel,
                            ang_vel: b.ang_vel,
                            delta_pos: Vec2::ZERO,
                            delta_rot: Rot2::IDENTITY,
                            flags: 0,
                        });
                        scratch.body_to_encoded[idx] = encode_dynamic_state(awake_idx);
                    } else {
                        scratch.body_to_encoded[idx] = STATIC_DUMMY_ENCODED;
                    }
                }
            }
        }

        // Populate 32-color `ConstraintGraph` in canonical contact/joint index order.
        self.graph.ensure_body_capacity(self.bodies.len());
        self.graph.clear_preserving_capacity();

        for (ci, c) in self.contacts.iter().enumerate() {
            if c.is_sensor || !c.has_manifold || c.manifold.point_count == 0 {
                continue;
            }
            let ba = c.body_a.index as usize;
            let bb = c.body_b.index as usize;
            if self.bodies[ba].quarantined || self.bodies[bb].quarantined {
                continue;
            }
            let da = self
                .body_slots
                .get(ba)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                && self.bodies[ba].awake;
            let db = self
                .body_slots
                .get(bb)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                && self.bodies[bb].awake;
            match (da, db) {
                (true, true) => {
                    self.graph.add_contact(ci as u32, &[ba as u32, bb as u32]);
                }
                (true, false) => {
                    self.graph.add_contact(ci as u32, &[ba as u32]);
                }
                (false, true) => {
                    self.graph.add_contact(ci as u32, &[bb as u32]);
                }
                (false, false) => {}
            }
        }

        for (ji, j) in self.joints.iter().enumerate() {
            if !j.alive {
                continue;
            }
            let ba = j.desc.body_a.index as usize;
            let bb = j.desc.body_b.index as usize;
            if self.bodies[ba].quarantined || self.bodies[bb].quarantined {
                continue;
            }
            let da = self
                .body_slots
                .get(ba)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                && self.bodies[ba].awake;
            let db = self
                .body_slots
                .get(bb)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                && self.bodies[bb].awake;
            match (da, db) {
                (true, true) => {
                    self.graph.add_joint(ji as u32, &[ba as u32, bb as u32]);
                }
                (true, false) => {
                    self.graph.add_joint(ji as u32, &[ba as u32]);
                }
                (false, true) => {
                    self.graph.add_joint(ji as u32, &[bb as u32]);
                }
                (false, false) => {}
            }
        }
    }

    /// Computes conservative minimum half-extent and combined collision filter of a bullet body's
    /// non-sensor shapes (O(k), zero allocations).
    fn bullet_extent_and_filter(&self, body_idx: usize) -> (f32, CollisionFilter) {
        let mut min_ext = f32::INFINITY;
        let mut mem = 0u32;
        let mut fil = 0u32;
        let mut s_cursor = self.bodies[body_idx].first_shape;
        while s_cursor != u32::MAX {
            let s = &self.shapes[s_cursor as usize];
            if s.alive && !s.is_sensor {
                let half = (s.aabb.max - s.aabb.min) * 0.5;
                min_ext = min_f32(min_ext, min_f32(half.x, half.y));
                mem |= s.filter.memberships;
                fil |= s.filter.filters;
            }
            s_cursor = s.next_body_shape;
        }
        let ext = if min_ext.is_finite() { min_ext } else { 0.0 };
        (ext, CollisionFilter::new(mem, fil))
    }

    fn finalize_step(&mut self, dt: f32) {
        let lin_sq_thresh = self.config.sleep_linear_threshold * self.config.sleep_linear_threshold;
        let ang_thresh = self.config.sleep_angular_threshold;

        // 1. Write back awake dynamic transforms (with M1 Tier-1 Dynamic-vs-Static CCD for bullets),
        // clear forces, check output quarantine, and update rest timers.
        for slot_i in 0..self.solver_scratch.dynamic_awake_bodies.len() {
            let body_idx = self.solver_scratch.dynamic_awake_bodies[slot_i];
            let idx = body_idx as usize;
            let st = self.solver_scratch.awake_states[slot_i];
            let slot = self.body_slots.get(idx).copied().unwrap_or_default();

            let mut delta_pos = st.delta_pos;
            let mut next_v = Vec2::new(
                flush_subnormal_f32(st.lin_vel.x),
                flush_subnormal_f32(st.lin_vel.y),
            );
            let next_w = flush_subnormal_f32(st.ang_vel);

            // Tier-1 Dynamic-vs-Static Continuous CCD (`is_bullet`): prevent high-speed tunneling
            // across thin static walls by clamping displacement to conservative static TOI.
            if (slot.flags() & body_flags::IS_BULLET) != 0 && delta_pos.is_finite() {
                let disp_len = delta_pos.length();
                let (min_ext, bullet_filter) = self.bullet_extent_and_filter(idx);
                if disp_len > max_f32(min_ext * 0.5, 0.01) && bullet_filter != CollisionFilter::NONE
                {
                    let start_c = self.bodies[idx].world_center;
                    let ray = Ray2d {
                        origin: start_c,
                        dir: delta_pos,
                        max_t: 1.0,
                    };
                    let mut best_hit: Option<(f32, Vec2)> = None;
                    let _ = self.static_bvh.cast_ray(
                        ray,
                        bullet_filter,
                        self.config.simd_mode,
                        |leaf, _, max_t| {
                            let srec = self.shapes.get(leaf.leaf_id as usize)?;
                            if !srec.alive || srec.is_sensor {
                                return None;
                            }
                            let bdata = self.bodies.get(srec.body_id.index as usize)?;
                            if bdata.quarantined {
                                return None;
                            }
                            let w_tf = compose_transform_2d(bdata.transform, srec.local_transform);
                            let h = raycast_shape_2d(
                                &srec.shape,
                                w_tf,
                                Ray2d {
                                    origin: ray.origin,
                                    dir: ray.dir,
                                    max_t,
                                },
                            )?;
                            if best_hit.is_none_or(|(prev_t, _)| h.t < prev_t) {
                                best_hit = Some((h.t, h.normal));
                            }
                            Some(h.t)
                        },
                    );
                    if let Some((toi, hit_n)) = best_hit {
                        let pullback_t = if disp_len > 1.0e-6 {
                            min_f32(min_ext / disp_len, toi)
                        } else {
                            0.0
                        };
                        let safe_t = max_f32(0.0, toi - pullback_t);
                        delta_pos = delta_pos * safe_t;
                        let vn = next_v.dot(hit_n);
                        if vn < 0.0 {
                            next_v -= hit_n * vn;
                        }
                    }
                }
            }

            let b = &mut self.bodies[idx];
            let next_q = (st.delta_rot * b.transform.q).normalize();
            let next_world_center = b.world_center + delta_pos;
            let next_p = next_world_center - next_q.rotate(b.local_center);

            if !next_p.is_finite()
                || !next_q.is_finite()
                || !next_v.is_finite()
                || !next_w.is_finite()
            {
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.0;
                b.force = Vec2::ZERO;
                b.torque = 0.0;
                b.awake = false;
                b.quarantined = true;
                if let Some(gen_val) = self.body_ids.generation_of(body_idx) {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: BodyId::from_raw(body_idx, gen_val),
                        reason: PhysicsError::NonFinite,
                    });
                }
                continue;
            }

            b.world_center = next_world_center;
            b.transform = Transform2 {
                p: Vec2::new(
                    canonicalize_zero_f32(next_p.x),
                    canonicalize_zero_f32(next_p.y),
                ),
                q: next_q,
            };
            b.lin_vel = next_v;
            b.ang_vel = next_w;
            b.force = Vec2::ZERO;
            b.torque = 0.0;

            let allow_sleep =
                self.config.enable_sleeping && (slot.flags() & body_flags::ENABLE_SLEEP) != 0;
            if allow_sleep
                && b.lin_vel.length_squared() <= lin_sq_thresh
                && abs_f32(b.ang_vel) <= ang_thresh
            {
                b.sleep_time += dt;
            } else {
                b.sleep_time = 0.0;
            }
        }

        // Advance kinematic transforms using the solver's exact substep trajectory (`readonly_states`)
        // and check finiteness / emit MovedBodies on movement or stationary teleport.
        for idx in 0..self.bodies.len() {
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            if slot.body_type() == BodyType::Static {
                if self.bodies[idx].teleported {
                    let b = &mut self.bodies[idx];
                    if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                        self.moved_bodies.push(BodyMoveRecord2d {
                            body_id: BodyId::from_raw(idx as u32, gen_val),
                            user_data: self.body_user_data.get(idx).copied().unwrap_or_default(),
                            prev_transform: b.prev_transform,
                            transform: b.transform,
                            linear_velocity: Vec2::ZERO,
                            angular_velocity: 0.0,
                            fell_asleep: false,
                            teleported: true,
                        });
                    }
                    b.teleported = false;
                }
                continue;
            }
            if slot.body_type() != BodyType::Kinematic {
                continue;
            }
            let enc = self.solver_scratch.body_to_encoded[idx];
            let ro = if !is_dynamic_state(enc) {
                self.solver_scratch.readonly_states[decode_state_index(enc)]
            } else {
                BodyState2d::default()
            };
            let moved = ro.delta_pos.length_squared() > 0.0
                || abs_f32(ro.delta_rot.sin) > 0.0
                || self.bodies[idx].teleported;
            if moved {
                let b = &mut self.bodies[idx];
                let next_q = (ro.delta_rot * b.transform.q).normalize();
                let next_wc = b.world_center + ro.delta_pos;
                let next_p = next_wc - next_q.rotate(b.local_center);
                if !next_p.is_finite() || !next_q.is_finite() {
                    b.lin_vel = Vec2::ZERO;
                    b.ang_vel = 0.0;
                    b.awake = false;
                    b.quarantined = true;
                    b.teleported = false;
                    if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                        self.events.quarantined.push(QuarantineEvent {
                            body_id: BodyId::from_raw(idx as u32, gen_val),
                            reason: PhysicsError::NonFinite,
                        });
                    }
                    continue;
                }
                b.world_center = next_wc;
                b.transform = Transform2 {
                    p: Vec2::new(
                        canonicalize_zero_f32(next_p.x),
                        canonicalize_zero_f32(next_p.y),
                    ),
                    q: next_q,
                };
                if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                    self.moved_bodies.push(BodyMoveRecord2d {
                        body_id: BodyId::from_raw(idx as u32, gen_val),
                        user_data: self.body_user_data.get(idx).copied().unwrap_or_default(),
                        prev_transform: b.prev_transform,
                        transform: b.transform,
                        linear_velocity: b.lin_vel,
                        angular_velocity: b.ang_vel,
                        fell_asleep: false,
                        teleported: b.teleported,
                    });
                }
                b.teleported = false;
            }
        }

        // 2. Atomic island sleep evaluation (all bodies in an island must meet `sleep_time_threshold`).
        if self.config.enable_sleeping {
            self.islands.begin_frame(self.bodies.len());
            for idx in 0..self.bodies.len() {
                let Some(slot) = self.body_slots.get(idx).copied() else {
                    continue;
                };
                if !slot.is_alive()
                    || slot.body_type() != BodyType::Dynamic
                    || self.bodies[idx].quarantined
                {
                    continue;
                }
                let b = &self.bodies[idx];
                let can_sleep = (slot.flags() & body_flags::ENABLE_SLEEP) != 0
                    && (!b.awake || b.sleep_time >= self.config.sleep_time_threshold);
                self.islands
                    .register_dynamic(idx as u32, b.awake, can_sleep);
            }
            for c in &self.contacts {
                if c.is_sensor || !c.touching {
                    continue;
                }
                let ba = c.body_a.index as usize;
                let bb = c.body_b.index as usize;
                let da = self
                    .body_slots
                    .get(ba)
                    .is_some_and(|s| s.body_type() == BodyType::Dynamic);
                let db = self
                    .body_slots
                    .get(bb)
                    .is_some_and(|s| s.body_type() == BodyType::Dynamic);
                if da && db {
                    self.islands.union_dynamic(ba as u32, bb as u32);
                }
            }
            for j in &self.joints {
                if !j.alive {
                    continue;
                }
                let ba = j.desc.body_a.index as usize;
                let bb = j.desc.body_b.index as usize;
                let da = self
                    .body_slots
                    .get(ba)
                    .is_some_and(|s| s.body_type() == BodyType::Dynamic);
                let db = self
                    .body_slots
                    .get(bb)
                    .is_some_and(|s| s.body_type() == BodyType::Dynamic);
                if da && db {
                    self.islands.union_dynamic(ba as u32, bb as u32);
                }
            }
            self.islands.finalize(true);
        }

        // 3. Emit `MovedBodies` (skipping quarantined bodies) and apply sleep transitions.
        for &body_idx in &self.solver_scratch.dynamic_awake_bodies {
            let idx = body_idx as usize;
            if self.bodies[idx].quarantined {
                continue;
            }
            let b = &mut self.bodies[idx];
            let fell_asleep =
                self.config.enable_sleeping && !self.islands.is_island_awake(body_idx);
            if fell_asleep {
                b.awake = false;
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.0;
                b.sleep_time = 0.0;
            }
            if let Some(gen_val) = self.body_ids.generation_of(body_idx) {
                self.moved_bodies.push(BodyMoveRecord2d {
                    body_id: BodyId::from_raw(body_idx, gen_val),
                    user_data: self.body_user_data.get(idx).copied().unwrap_or_default(),
                    prev_transform: b.prev_transform,
                    transform: b.transform,
                    linear_velocity: b.lin_vel,
                    angular_velocity: b.ang_vel,
                    fell_asleep,
                    teleported: b.teleported,
                });
            }
            b.teleported = false;
        }
        self.moved_bodies.sort_unstable_by_key(|r| r.body_id.raw());

        // 4. Promote speculative contacts that transferred real impulse to touching + emit Hit events.
        for c in &mut self.contacts {
            if !c.is_sensor && !c.touching && c.total_normal_impulse > 0.0 {
                c.touching = true;
                if !c.was_touching {
                    self.events.contacts.push(ContactEvent {
                        shape_a: c.shape_a,
                        shape_b: c.shape_b,
                        body_a: c.body_a,
                        body_b: c.body_b,
                        kind: ContactEventKind::Begin,
                    });
                }
            }
            if c.enable_hit_events
                && !c.is_sensor
                && c.max_approach_speed >= self.config.restitution_threshold
                && c.total_normal_impulse > 0.0
            {
                self.events.contacts.push(ContactEvent {
                    shape_a: c.shape_a,
                    shape_b: c.shape_b,
                    body_a: c.body_a,
                    body_b: c.body_b,
                    kind: ContactEventKind::Hit {
                        normal_impulse: c.total_normal_impulse,
                        approach_speed: c.max_approach_speed,
                    },
                });
            }
        }
        self.events.sort_canonical();
    }

    fn record_stage_digest(&mut self, stage: DeterminismStage) {
        if !self.config.enable_determinism_log {
            return;
        }
        let step_num = self.step_index;
        let mut h = CanonicalHasher::new("baryx.stage2d.v1");
        h.push_u64(step_num);
        match stage {
            DeterminismStage::BroadPhasePairs => {
                h.push_u32(self.candidate_pairs.len() as u32);
                for &(a, b) in &self.candidate_pairs {
                    h.push_u32(a);
                    h.push_u32(b);
                }
            }
            DeterminismStage::NarrowPhaseManifolds => {
                h.push_u32(self.contacts.len() as u32);
                for c in &self.contacts {
                    h.push_u32(c.key.shape_a);
                    h.push_u32(c.key.shape_b);
                    h.push_u32(c.manifold.point_count as u32);
                }
            }
            DeterminismStage::IslandsAndColoring => {
                h.push_u32(self.islands.islands().len() as u32);
                for isl in self.islands.islands() {
                    h.push_u32(isl.root_body);
                    h.push_u32(isl.body_count);
                    h.push_u32(u32::from(isl.awake));
                }
                for &m in self.graph.body_color_masks() {
                    h.push_u32(m);
                }
            }
            DeterminismStage::PostWarmStart | DeterminismStage::PostIntegration => {
                for st in &self.solver_scratch.awake_states {
                    let _ = h.push_vec2(st.lin_vel);
                    let _ = h.push_f32(st.ang_vel);
                }
            }
            DeterminismStage::PostSleepAndEvents => {
                if let Ok(d) = self.canonical_digest(DigestMode::ExactInternal) {
                    self.last_log.record(step_num, stage, d);
                    return;
                }
            }
        }
        self.last_log.record(step_num, stage, h.finalize());
    }
}

fn emit_contact_end(events: &mut StepEvents, c: &ContactRecord2d) {
    if c.is_sensor {
        let (sens_s, vis_s, sens_b, vis_b) = if c.sensor_is_b {
            (c.shape_b, c.shape_a, c.body_b, c.body_a)
        } else {
            (c.shape_a, c.shape_b, c.body_a, c.body_b)
        };
        events.sensors.push(SensorEvent {
            sensor_shape: sens_s,
            visitor_shape: vis_s,
            sensor_body: sens_b,
            visitor_body: vis_b,
            entered: false,
        });
    } else {
        events.contacts.push(ContactEvent {
            shape_a: c.shape_a,
            shape_b: c.shape_b,
            body_a: c.body_a,
            body_b: c.body_b,
            kind: ContactEventKind::End,
        });
    }
}

fn validate_solver_config(config: &SolverConfig) -> Result<(), PhysicsError> {
    if !config.contact_hertz.is_finite()
        || !config.static_hertz_multiplier.is_finite()
        || !config.contact_damping_ratio.is_finite()
        || !config.max_contact_push_speed.is_finite()
        || !config.speculative_distance.is_finite()
        || !config.restitution_threshold.is_finite()
        || !config.sleep_linear_threshold.is_finite()
        || !config.sleep_angular_threshold.is_finite()
        || !config.sleep_time_threshold.is_finite()
    {
        return Err(PhysicsError::NonFinite);
    }
    if config.substeps == 0
        || config.contact_hertz < 0.0
        || config.static_hertz_multiplier <= 0.0
        || config.contact_damping_ratio < 0.0
        || config.max_contact_push_speed < 0.0
        || config.speculative_distance < 0.0
        || config.restitution_threshold < 0.0
        || config.sleep_linear_threshold < 0.0
        || config.sleep_angular_threshold < 0.0
        || config.sleep_time_threshold < 0.0
    {
        return Err(PhysicsError::DegenerateShape);
    }
    Ok(())
}

fn validate_joint_kind(kind: &JointKind2d) -> Result<(), PhysicsError> {
    match *kind {
        JointKind2d::Revolute {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
            enable_limit,
            lower_angle,
            upper_angle,
            motor_speed,
            max_motor_torque,
            ..
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !reference_angle.is_finite()
                || !lower_angle.is_finite()
                || !upper_angle.is_finite()
                || !motor_speed.is_finite()
                || !max_motor_torque.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if max_motor_torque < 0.0 || (enable_limit && lower_angle > upper_angle) {
                return Err(PhysicsError::DegenerateShape);
            }
        }
        JointKind2d::Distance {
            local_anchor_a,
            local_anchor_b,
            length,
            min_length,
            max_length,
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !length.is_finite()
                || !min_length.is_finite()
                || !max_length.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if length < 0.0 || min_length < 0.0 || max_length < min_length {
                return Err(PhysicsError::DegenerateShape);
            }
        }
        JointKind2d::Weld {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !reference_angle.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
        }
        JointKind2d::Prismatic {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            reference_angle,
            enable_limit,
            lower_translation,
            upper_translation,
            motor_speed,
            max_motor_force,
            ..
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !local_axis_a.is_finite()
                || !reference_angle.is_finite()
                || !lower_translation.is_finite()
                || !upper_translation.is_finite()
                || !motor_speed.is_finite()
                || !max_motor_force.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if local_axis_a.length_squared() < 1.0e-8
                || max_motor_force < 0.0
                || (enable_limit && lower_translation > upper_translation)
            {
                return Err(PhysicsError::DegenerateShape);
            }
        }
        JointKind2d::Motor {
            linear_offset,
            angular_offset,
            max_force,
            max_torque,
            correction_factor,
        } => {
            if !linear_offset.is_finite()
                || !angular_offset.is_finite()
                || !max_force.is_finite()
                || !max_torque.is_finite()
                || !correction_factor.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if max_force < 0.0 || max_torque < 0.0 || !(0.0..=1.0).contains(&correction_factor) {
                return Err(PhysicsError::DegenerateShape);
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn compose_transform_2d(parent: Transform2, local: Transform2) -> Transform2 {
    Transform2 {
        p: parent.p + parent.q.rotate(local.p),
        q: parent.q * local.q,
    }
}

/// Zero-allocation rollback snapshot for [`World2dF64`].
#[cfg(feature = "f64-world")]
#[derive(Clone, Debug, Default)]
pub struct World2dF64Snapshot {
    origin: DVec2,
    world_positions: Vec<DVec2>,
    inner: World2dSnapshot,
}

#[cfg(feature = "f64-world")]
impl RollbackSnapshot for World2dF64Snapshot {
    #[inline(always)]
    fn step_index(&self) -> u64 {
        self.inner.step_index()
    }
}

/// Additive hybrid double-precision (`f64` world position, `f32` local SIMD solver) 2D world
/// enabled strictly by `feature = "f64-world"` (ADR-0002).
///
/// Stores authoritative `DVec2` world positions per body so arbitrary repeated
/// [`Self::shift_origin`] rebasing (`0 -> 1e8 -> 0`) is 100% lossless.
#[cfg(feature = "f64-world")]
#[derive(Clone, Debug)]
pub struct World2dF64 {
    origin: DVec2,
    world_positions: Vec<DVec2>,
    inner: World2d,
}

#[cfg(feature = "f64-world")]
impl Default for World2dF64 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Creates an empty hybrid `f64`-position 2D physics world anchored at `(0.0, 0.0)`.
    pub fn new() -> Self {
        Self {
            origin: DVec2::ZERO,
            world_positions: Vec::new(),
            inner: World2d::new(),
        }
    }

    /// Creates a hybrid 2D world anchored at `origin: DVec2` (e.g. `100_000_000.0` m).
    pub fn with_origin(origin: DVec2, gravity: Vec2, config: SolverConfig) -> Self {
        Self {
            origin,
            world_positions: Vec::new(),
            inner: World2d::with_config(gravity, config),
        }
    }

    /// Active floating world origin (`DVec2`).
    #[inline(always)]
    pub const fn origin(&self) -> DVec2 {
        self.origin
    }

    /// Current fixed simulation tick index.
    #[inline(always)]
    pub const fn step_index(&self) -> u64 {
        self.inner.step_index()
    }

    /// Creates a body using an `f64` world position, storing the authoritative `DVec2` and
    /// converting to local `f32` relative to [`Self::origin`].
    pub fn create_body_f64(
        &mut self,
        world_pos: DVec2,
        mut desc: BodyDesc2d,
    ) -> Result<BodyId, PhysicsError> {
        if !world_pos.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        desc.position = world_pos.sub_to_f32(self.origin);
        let id = self.inner.create_body(desc)?;
        let idx = id.index as usize;
        if self.world_positions.len() <= idx {
            self.world_positions.resize(idx + 1, DVec2::ZERO);
        }
        self.world_positions[idx] = world_pos;
        Ok(id)
    }

    /// Destroys a body and its attached shapes/joints.
    #[inline]
    pub fn destroy_body(&mut self, body_id: BodyId) -> Result<(), PhysicsError> {
        self.inner.destroy_body(body_id)?;
        let idx = body_id.index as usize;
        if idx < self.world_positions.len() {
            self.world_positions[idx] = DVec2::ZERO;
        }
        Ok(())
    }

    /// Attaches a shape to `body_id`.
    #[inline]
    pub fn attach_shape(
        &mut self,
        body_id: BodyId,
        desc: ShapeDesc2d,
    ) -> Result<ShapeId, PhysicsError> {
        self.inner.attach_shape(body_id, desc)
    }

    /// Creates a 2D constraint joint between two bodies.
    #[inline]
    pub fn create_joint(&mut self, desc: JointDesc2d) -> Result<JointId, PhysicsError> {
        self.inner.create_joint(desc)
    }

    /// Destroys a previously created joint.
    #[inline]
    pub fn destroy_joint(&mut self, joint_id: JointId) -> Result<(), PhysicsError> {
        self.inner.destroy_joint(joint_id)
    }

    /// Teleports `body_id` to an authoritative `f64` world transform.
    pub fn set_body_transform_f64(
        &mut self,
        body_id: BodyId,
        transform: WorldTransform2F64,
    ) -> Result<(), PhysicsError> {
        if !transform.p.is_finite() || !transform.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let local_tf = Transform2 {
            p: transform.p.sub_to_f32(self.origin),
            q: transform.q,
        };
        self.inner.set_body_transform(body_id, local_tf)?;
        let idx = body_id.index as usize;
        if self.world_positions.len() <= idx {
            self.world_positions.resize(idx + 1, DVec2::ZERO);
        }
        self.world_positions[idx] = transform.p;
        Ok(())
    }

    /// Returns the authoritative `f64` world transform of `body_id`.
    #[inline]
    pub fn body_transform_f64(&self, body_id: BodyId) -> Option<WorldTransform2F64> {
        let local = self.inner.body_transform(body_id)?;
        let p = self
            .world_positions
            .get(body_id.index as usize)
            .copied()
            .unwrap_or_else(|| self.origin.offset(local.p));
        Some(WorldTransform2F64 { p, q: local.q })
    }

    /// Rebases the internal `f32` simulation frame onto `new_origin` (`f64`) losslessly from
    /// authoritative `DVec2` positions (zero `f32` rounding drift across repeated shifts).
    pub fn shift_origin(&mut self, new_origin: DVec2) -> Result<(), PhysicsError> {
        if !new_origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        for idx in 0..self.inner.bodies.len() {
            if self.inner.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.inner.bodies[idx].quarantined
            {
                let wp = self.world_positions[idx];
                let local_p = wp.sub_to_f32(new_origin);
                if !local_p.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        for idx in 0..self.inner.bodies.len() {
            if self.inner.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.inner.bodies[idx].quarantined
            {
                let wp = self.world_positions[idx];
                let local_p = wp.sub_to_f32(new_origin);
                let b = &mut self.inner.bodies[idx];
                let prev_delta = b.prev_transform.p - b.transform.p;
                b.transform.p = local_p;
                b.prev_transform.p = local_p + prev_delta;
                b.world_center = local_p + b.transform.q.rotate(b.local_center);
            }
        }
        self.origin = new_origin;
        self.inner.static_bvh_dirty = true;
        self.inner.dynamic_bvh_dirty = true;
        self.inner.rebuild_broadphase(false);
        Ok(())
    }

    /// Rebuilds dirty query BVHs before calling [`Self::cast_ray_f64`].
    #[inline]
    pub fn sync_queries(&mut self) {
        self.inner.sync_queries();
    }

    /// Executes a raycast with an `f64` world origin by subtracting [`Self::origin`] in `f64`.
    pub fn cast_ray_f64(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f32,
        filter: CollisionFilter,
    ) -> Option<WorldRayHit2d> {
        if !world_origin.is_finite() {
            return None;
        }
        let local_ray = Ray2d {
            origin: world_origin.sub_to_f32(self.origin),
            dir,
            max_t,
        };
        self.inner.cast_ray(local_ray, filter)
    }

    /// Captures a rollback snapshot of this `World2dF64` in-place.
    pub fn capture_snapshot(&self, dst: &mut World2dF64Snapshot) {
        dst.origin = self.origin;
        dst.world_positions.clear();
        dst.world_positions.extend_from_slice(&self.world_positions);
        self.inner.capture_snapshot(&mut dst.inner);
    }

    /// Restores this `World2dF64` bit-for-bit from `snapshot`.
    pub fn restore_snapshot(&mut self, snapshot: &World2dF64Snapshot) {
        self.origin = snapshot.origin;
        self.world_positions.clear();
        self.world_positions
            .extend_from_slice(&snapshot.world_positions);
        self.inner.restore_snapshot(&snapshot.inner);
    }

    /// Advances the hybrid-precision 2D world by `dt` and updates authoritative `DVec2` positions.
    pub fn step(&mut self, dt: f32, scheduler: &dyn TaskScheduler) -> Result<(), PhysicsError> {
        self.inner.step(dt, scheduler)?;
        for rec in self.inner.moved_bodies() {
            let idx = rec.body_id.index as usize;
            if idx < self.world_positions.len() {
                let dp = rec.transform.p - rec.prev_transform.p;
                self.world_positions[idx] = self.world_positions[idx].offset(dp);
            }
        }
        Ok(())
    }

    /// Read-only access to the underlying `f32` local world.
    #[inline(always)]
    pub fn inner(&self) -> &World2d {
        &self.inner
    }
}

#[cfg(test)]
#[test]
fn diagnostic_stage_hashes_are_opt_in() {
    let mut world = World2d::with_config(Vec2::ZERO, SolverConfig::default());
    let scheduler = baryx_core::scheduler::InlineScheduler;
    for enabled in [false, true, false] {
        world.config.enable_determinism_log = enabled;
        world.step(1.0 / 60.0, &scheduler).unwrap();
        assert_eq!(
            world.last_determinism_log().entries().len(),
            if enabled { 6 } else { 0 }
        );
    }
}

#[cfg(test)]
#[test]
fn slot_reuse_does_not_overwrite_snapshot_user_data() {
    let mut world = World2d::with_config(Vec2::ZERO, SolverConfig::default());
    let mut desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
    desc.user_data = 42;
    let original = world.create_body(desc).unwrap();
    let mut snap = World2dSnapshot::default();
    world.capture_snapshot(&mut snap);
    world.destroy_body(original).unwrap();
    desc.user_data = 77;
    assert_eq!(world.create_body(desc).unwrap().index, original.index);
    world.restore_snapshot(&snap);
    world
        .step(1.0 / 60.0, &baryx_core::scheduler::InlineScheduler)
        .unwrap();
    assert!(
        world
            .moved_bodies()
            .iter()
            .any(|b| b.body_id == original && b.user_data == 42)
    );
}
