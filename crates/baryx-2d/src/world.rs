//! Concrete `World2d` (`f32`) and additive `World2dF64` (hybrid `f64` world positions, `f32` local
//! solver), Two-Tier CoW zero-allocation rollback snapshots, and deterministic spatial queries
//! (ADR-0002, ADR-0004, ADR-0005, ADR-0008).

#[derive(Clone, Copy, Debug, Default)]
struct SleepFlags {
    supported: bool,
    driven: bool,
}

mod activity;
mod binary;
mod breakage;
mod buoyancy;
pub use buoyancy::*;
mod chain;
pub use chain::*;
mod compound;
pub use compound::CompoundHandle2d;
mod boxes;
mod bvh;
mod ccd;
mod commands;
pub use commands::*;
pub(crate) mod custom;
pub use custom::{
    CustomConstraint2d, CustomConstraintRegistry2d, DecodedConstraint2d,
    MAX_USER_CONSTRAINT_ROWS_2D, UserConstraintCodec2d, UserConstraintId, solve_tgs_row,
};
mod diff;
pub use diff::*;
pub(crate) mod extension;
mod forces;
pub use forces::*;
mod hooks;
mod inspect;
mod lifecycle;
pub use inspect::*;
mod host;
pub use host::JointDrive2d;
mod prediction;
use prediction::KinematicTarget;
mod pull_step;
pub use pull_step::{StepProgress2d, StepStatus2d};
mod query;
mod reconcile;
pub use baryx_core::{BodyChangeFlags, ReconcileOutcome, ReconcilePolicy};
mod trial;
pub use extension::*;
use hooks::Passage;
pub use hooks::*;
pub use query::*;
mod digest;
#[cfg(test)]
mod tests;

use alloc::{sync::Arc, vec::Vec};

use baryx_core::disjoint::{
    STATIC_DUMMY_ENCODED, decode_state_index, encode_dynamic_state, encode_readonly_state,
    is_dynamic_state,
};
use baryx_core::events::{
    AllowAllContactFilter, ContactEvent, ContactEventKind, PendingEndEvents,
    PureParallelContactFilter, QuarantineEvent, SensorEvent, StepEvents,
};
use baryx_core::graph::ConstraintGraph;
use baryx_core::island::IslandTracker;
use baryx_core::rollback::{DigestMode, RollbackSnapshot};
use baryx_core::scheduler::TaskScheduler;

// Avoid staging a parallel narrow phase and dependent color sweeps on small worlds.
const PARALLEL_WORLD_BODIES: usize = 1024;
use baryx_core::solver_sets::{BodySlot, BodyType, SolverConfig, body_flags};
use baryx_foundation::bvh::{Bvh4Leaf2d, CollisionFilter, Ray2d};
use baryx_foundation::cow::PagedCowVec;
use baryx_foundation::error::PhysicsError;
use baryx_foundation::fp_guard::DeterministicFpGuard;
use baryx_foundation::hash::{CanonicalHasher, DeterminismLog, DeterminismStage};
#[cfg(not(test))]
use baryx_foundation::id::IdPool;
use baryx_foundation::id::{BodyId, JointId, ShapeId};
use baryx_foundation::math::{
    Aabb2, DVec2, Rot2, Transform2, Vec2, abs_f32, canonicalize_zero_f32, flush_subnormal_f32,
    max_f32, min_f32,
};
use baryx_foundation::simd::{Provenance, runtime_provenance};
use baryx_geom2d::{Shape2d, collide_shapes_2d, point_in_shape_2d, query::RayDirection2d};
#[cfg(test)]
use tests::TestPool as IdPool;

#[cfg(feature = "f64-world")]
use baryx_foundation::math::WorldTransform2F64;

use crate::body::{
    BodyData2d, BodyDesc2d, BodyMoveRecord2d, BodyState2d, ShapeDesc2d, ShapeRecord2d,
};
use crate::contact::{ContactKey2d, ContactRecord2d};
use crate::joint::{BreakableJointDesc2d, JointDesc2d, JointKind2d, JointRecord2d};
use crate::solver::ScratchSolver2d;

/// Deterministic world-level callback combining two shapes' surface coefficients:
/// `(value_a, material_a, value_b, material_b) -> combined_value`.
pub type MaterialCombinerFn = Arc<dyn Fn(f32, u32, f32, u32) -> f32 + Send + Sync>;

#[derive(Clone)]
struct Combiner2d(MaterialCombinerFn);

impl core::fmt::Debug for Combiner2d {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("MaterialCombinerFn(..)")
    }
}

/// Exact raycast hit returned by [`World2d::cast_ray`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WorldRayHit2d {
    /// Hit ray parameter `t` in `[0.0, ray.max_t]`.
    pub t: f32,
    /// Hit point in world coordinates.
    pub point: Vec2,
    /// True for an origin contained in the solid, including its boundary.
    pub started_inside: bool,
    /// Surface normal. An inside hit uses a fallback direction with no unique surface normal.
    pub normal: Vec2,
    /// Hit shape handle.
    pub shape_id: ShapeId,
    /// Owning rigid body handle.
    pub body_id: BodyId,
    /// Shape user data.
    pub user_data: u64,
}

/// Ray hit with an authoritative double-precision world point.
#[cfg(feature = "f64-world")]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WorldRayHit2dF64 {
    /// Double-precision parameter along the input ray.
    pub t: f64,
    /// World-space hit point.
    pub point: DVec2,
    /// True for an origin contained in the solid, including its boundary.
    pub started_inside: bool,
    /// Surface normal. An inside hit uses a fallback direction with no unique surface normal.
    pub normal: Vec2,
    /// Hit shape.
    pub shape_id: ShapeId,
    /// Owner of the hit shape.
    pub body_id: BodyId,
    /// Hit shape's user data.
    pub user_data: u64,
}

/// Optional authoritative positions, borrowed only during hybrid integration.
struct WorldPositions<'a> {
    origin: DVec2,
    positions: &'a mut [DVec2],
    previous: &'a mut Vec<DVec2>,
}

impl WorldPositions<'_> {
    fn borrow(&mut self) -> WorldPositions<'_> {
        WorldPositions {
            origin: self.origin,
            positions: self.positions,
            previous: self.previous,
        }
    }
}

/// Two-Tier CoW zero-allocation rollback snapshot of [`World2d`] (ADR-0008).
#[derive(Clone, Debug, Default)]
pub struct World2dSnapshot {
    valid: bool,
    bvh_dirty: (bool, bool, bool),
    extensions: Vec<extension::Payload>,
    custom: custom::Custom2d,
    step_index: u64,
    prev_substep_h: f32,
    gravity: Vec2,
    config: SolverConfig,
    /// Tier-0 CoW structural body slots (`Arc` pages shared unless bodies are added/removed).
    body_slots: PagedCowVec<BodySlot, 256>,
    body_user_data: PagedCowVec<u64, 512>,
    /// Tier-1 flat POD pools and state buffers copied in-place without heap churn.
    ignored: baryx_core::IgnoredPairs,
    body_ids: IdPool,
    shape_ids: IdPool,
    joint_ids: IdPool,
    bodies: Vec<BodyData2d>,
    targets: Vec<KinematicTarget>,
    // Geometry and descriptors change only at topology boundaries. AABB caches
    // are rebuilt on restore and never participate in a snapshot digest.
    shape_revision: Arc<()>,
    compounds: Arc<compound::Bindings>,
    shapes: Vec<ShapeRecord2d>,
    joints: Vec<JointRecord2d>,
    active: Vec<usize>,
    unstepped_start_asleep: Vec<u32>,
    sleeping_contacts: Vec<ContactRecord2d>,
    changed_statics: Vec<usize>,
    contacts: Vec<ContactRecord2d>,
    passages: Vec<Passage>,
    latches: Vec<hooks::ContactLatch>,
    pending_lifecycle_events: PendingEndEvents,
    islands: IslandTracker,
}

impl RollbackSnapshot for World2dSnapshot {
    #[inline(always)]
    fn step_index(&self) -> u64 {
        self.step_index
    }
}

/// Owns the bodies, shapes and contacts of one `f32` simulation.
///
/// Keep body handles between ticks. Apply edits, advance by a fixed duration
/// with [Self::step_default] or a host scheduler via [Self::step], then read
/// [Self::events] before the next tick. Use [Self::sync_queries] to see edits
/// before stepping. The `f64-world` feature adds a separate `World2dF64`.
///
/// ```rust
/// use baryx_2d::prelude::*;
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World2d::new();
/// let body = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y))?;
/// world.step_default(1.0 / 60.0)?;
/// assert!(world.body_transform(body).unwrap().p.y < 1.0);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Stepping returns [PhysicsError::NonFinite] for a non-finite duration and
/// [PhysicsError::InvalidParameter] for a finite duration at or below zero.
/// Reuse the world and warm its scratch buffers for allocation-free steady-state steps.
#[derive(Debug)]
pub struct World2d {
    empty_roots: reconcile::EmptyRoots,
    extensions: Extensions,
    custom: custom::Custom2d,
    friction_combiner: Option<Combiner2d>,
    restitution_combiner: Option<Combiner2d>,
    pull_step: pull_step::PullStepState2d,
    step_index: u64,
    prev_substep_h: f32,
    gravity: Vec2,
    config: SolverConfig,
    /// Tier-0 CoW structural directory (mutated only on create/destroy/attach/detach).
    body_slots: PagedCowVec<BodySlot, 256>,
    body_user_data: PagedCowVec<u64, 512>,
    ignored: baryx_core::IgnoredPairs,
    body_ids: IdPool,
    shape_ids: IdPool,
    joint_ids: IdPool,
    /// Tier-1 flat POD arrays.
    bodies: Vec<BodyData2d>,
    targets: Vec<KinematicTarget>,
    // Geometry and descriptors change only at topology boundaries. AABB caches
    // are rebuilt on restore and never participate in a snapshot digest.
    shape_revision: Arc<()>,
    compounds: Arc<compound::Bindings>,
    shapes: Vec<ShapeRecord2d>,
    joints: Vec<JointRecord2d>,
    active: Vec<usize>,
    unstepped_start_asleep: Vec<u32>,
    sleeping_contacts: Vec<ContactRecord2d>,
    changed_statics: Vec<usize>,
    contacts: Vec<ContactRecord2d>,
    passages: Vec<Passage>,
    latches: Vec<hooks::ContactLatch>,
    pending_lifecycle_events: PendingEndEvents,
    // Graph and topology reuse are transient and invalidated on restore.
    removals: lifecycle::RemovalIndex,
    graph: ConstraintGraph,
    joint_topology_len: Option<usize>,
    trial: trial::StepTrial,
    undo: trial::Undo,
    islands: IslandTracker,
    sleep_flags: Vec<SleepFlags>,
    sweep_hits: Vec<ccd::Impact>,
    sweep_followups: Vec<ccd::Impact>,
    sweep_blocked: Vec<bool>,
    sweep_sensor_hits: Vec<ccd::SensorSweepHit>,
    final_solid_time: Vec<f32>,
    one_way_count: usize,
    epoch: u64,
    epoch_kind: QueryEpoch2d,
    /// Static trees rebuild lazily when static fixtures change.
    static_bvh: bvh::DynamicBvh4_2d,
    awake_bvh: bvh::DynamicBvh4_2d,
    sleeping_bvh: bvh::DynamicBvh4_2d,
    sleeping_bvh_dirty: bool,
    dense: Vec<u32>,
    active_joints: Vec<usize>,
    excluded_joints: Vec<(u32, u32)>,
    joints_dirty: bool,
    wake_queue: Vec<usize>,
    static_bvh_dirty: bool,
    awake_bvh_dirty: bool,
    /// Pre-allocated scratch buffers keeping `step()` allocation-free in steady state.
    static_leaves_scratch: Vec<Bvh4Leaf2d>,
    awake_leaves_scratch: Vec<Bvh4Leaf2d>,
    bvh_scratch: bvh::DynamicBvhScratch2d,
    moved_awake_shapes: Vec<u32>,
    moved_mask: Vec<bool>,
    hook_cache: Vec<(ContactKey2d, SolverContact2d)>,
    pair_cache: Vec<(u32, u32)>,
    pairs_dirty: bool,
    candidate_pairs: Vec<(u32, u32)>,
    next_contacts: Vec<ContactRecord2d>,
    previous_indices: Vec<usize>,
    disabled_pairs: Vec<ContactKey2d>,
    solver_scratch: ScratchSolver2d,
    pairs_by_color: crate::solver::ColorPairs,
    moved_bodies: Vec<BodyMoveRecord2d>,
    events: StepEvents,
    last_log: DeterminismLog,
    profile: StepProfile2d,
}

struct SyncPublication {
    events: StepEvents,
    moves: Vec<BodyMoveRecord2d>,
    log: DeterminismLog,
    profile: StepProfile2d,
    epoch: u64,
    kind: QueryEpoch2d,
    friction: Option<Combiner2d>,
    restitution: Option<Combiner2d>,
}

/// Per-step observations excluded from snapshots and deterministic state.
#[derive(Default, Clone, Debug)]
pub struct StepProfile2d {
    clock: Option<fn() -> u64>,
    last: u64,
    /// Wall time in nanoseconds indexed by [`Self::PHASES`].
    pub nanos: [u64; 7],
    /// Candidate shape pairs emitted by broadphase.
    pub broadphase_pairs: usize,
    /// Active non-empty solid contact manifolds after narrowphase.
    pub narrowphase_manifolds: usize,
    /// Active joints solved during the step.
    pub active_joints: usize,
    /// Solver substeps executed during the step.
    pub substeps: u32,
    /// Awake dynamic bodies solved during the step.
    pub awake_bodies: usize,
    /// Islands finalized during the step.
    pub islands: usize,
    /// Live sleeping dynamic bodies after sleep transitions.
    pub sleeping_bodies: usize,
    /// Deepest detected contact penetration in metres, sampled before solving.
    pub max_penetration: f32,
}

impl StepProfile2d {
    /// Non-overlapping wall clock intervals recorded during a 2D step.
    pub const PHASES: [&'static str; 7] = [
        "broadphase",
        "narrowphase",
        "islands",
        "graph",
        "solve",
        "finalize",
        "republish",
    ];

    fn begin(&mut self) {
        self.broadphase_pairs = 0;
        self.narrowphase_manifolds = 0;
        self.active_joints = 0;
        self.substeps = 0;
        self.awake_bodies = 0;
        self.islands = 0;
        self.sleeping_bodies = 0;
        self.max_penetration = 0.0;
        if let Some(clock) = self.clock {
            self.nanos.fill(0);
            self.last = clock();
        }
    }

    fn mark(&mut self, i: usize) {
        if let Some(clock) = self.clock {
            let t = clock();
            self.nanos[i] += t.saturating_sub(self.last);
            self.last = t;
        }
    }
}

impl Clone for World2d {
    fn clone(&self) -> Self {
        let mut cloned = Self {
            empty_roots: self.empty_roots.clone(),
            extensions: self.extensions.clone(),
            custom: self.custom.clone(),
            friction_combiner: self.friction_combiner.clone(),
            restitution_combiner: self.restitution_combiner.clone(),
            pull_step: pull_step::PullStepState2d::default(),
            step_index: self.step_index,
            prev_substep_h: self.prev_substep_h,
            gravity: self.gravity,
            config: self.config,
            body_slots: self.body_slots.clone(),
            body_user_data: self.body_user_data.clone(),
            ignored: self.ignored.clone(),
            body_ids: self.body_ids.clone(),
            shape_ids: self.shape_ids.clone(),
            joint_ids: self.joint_ids.clone(),
            bodies: self.bodies.clone(),
            targets: self.targets.clone(),
            shape_revision: self.shape_revision.clone(),
            compounds: self.compounds.clone(),
            shapes: self.shapes.clone(),
            joints: self.joints.clone(),
            active: self.active.clone(),
            unstepped_start_asleep: self.unstepped_start_asleep.clone(),
            sleeping_contacts: self.sleeping_contacts.clone(),
            changed_statics: self.changed_statics.clone(),
            contacts: self.contacts.clone(),
            passages: self.passages.clone(),
            latches: self.latches.clone(),
            pending_lifecycle_events: self.pending_lifecycle_events.clone(),
            removals: self.removals.clone(),
            graph: self.graph.clone(),
            joint_topology_len: self.joint_topology_len,
            trial: self.trial.clone(),
            undo: self.undo.clone(),
            islands: self.islands.clone(),
            sleep_flags: self.sleep_flags.clone(),
            sweep_hits: self.sweep_hits.clone(),
            sweep_followups: self.sweep_followups.clone(),
            sweep_blocked: self.sweep_blocked.clone(),
            sweep_sensor_hits: self.sweep_sensor_hits.clone(),
            final_solid_time: self.final_solid_time.clone(),
            one_way_count: self.one_way_count,
            epoch: self.epoch,
            epoch_kind: self.epoch_kind,
            static_bvh: self.static_bvh.clone(),
            awake_bvh: self.awake_bvh.clone(),
            sleeping_bvh: self.sleeping_bvh.clone(),
            sleeping_bvh_dirty: self.sleeping_bvh_dirty,
            dense: self.dense.clone(),
            active_joints: self.active_joints.clone(),
            excluded_joints: self.excluded_joints.clone(),
            joints_dirty: self.joints_dirty,
            wake_queue: self.wake_queue.clone(),
            static_bvh_dirty: self.static_bvh_dirty,
            awake_bvh_dirty: self.awake_bvh_dirty,
            static_leaves_scratch: self.static_leaves_scratch.clone(),
            awake_leaves_scratch: self.awake_leaves_scratch.clone(),
            bvh_scratch: self.bvh_scratch.clone(),
            moved_awake_shapes: self.moved_awake_shapes.clone(),
            moved_mask: self.moved_mask.clone(),
            hook_cache: self.hook_cache.clone(),
            pair_cache: self.pair_cache.clone(),
            pairs_dirty: self.pairs_dirty,
            candidate_pairs: self.candidate_pairs.clone(),
            next_contacts: self.next_contacts.clone(),
            previous_indices: self.previous_indices.clone(),
            disabled_pairs: self.disabled_pairs.clone(),
            solver_scratch: self.solver_scratch.clone(),
            pairs_by_color: self.pairs_by_color.clone(),
            moved_bodies: self.moved_bodies.clone(),
            events: self.events.clone(),
            last_log: self.last_log.clone(),
            profile: self.profile.clone(),
        };
        if self.pull_step.is_active() {
            cloned.abort_trial_attempt(None, true);
        }
        cloned
    }
}

impl Default for World2d {
    fn default() -> Self {
        Self::new()
    }
}

impl World2d {
    /// Creates an empty 2D world with standard downward gravity `(0.0, -9.81)`.
    pub fn new() -> Self {
        Self::from_validated(Vec2::new(0.0, -9.81), SolverConfig::default())
    }

    fn from_validated(gravity: Vec2, config: SolverConfig) -> Self {
        Self {
            step_index: 0,
            prev_substep_h: 0.0,
            gravity,
            config,
            empty_roots: Default::default(),
            body_slots: PagedCowVec::new(),
            body_user_data: PagedCowVec::new(),
            ignored: Default::default(),
            body_ids: IdPool::new(),
            shape_ids: IdPool::new(),
            joint_ids: IdPool::new(),
            bodies: Vec::new(),
            targets: Vec::new(),
            shape_revision: Arc::default(),
            compounds: Arc::default(),
            shapes: Vec::new(),
            joints: Vec::new(),
            active: Vec::new(),
            unstepped_start_asleep: Vec::new(),
            sleeping_contacts: Vec::new(),
            changed_statics: Vec::new(),
            contacts: Vec::new(),
            passages: Vec::new(),
            latches: Vec::new(),
            disabled_pairs: Vec::new(),
            pending_lifecycle_events: PendingEndEvents::default(),
            removals: Default::default(),
            joint_topology_len: None,
            graph: ConstraintGraph::new(),
            trial: Default::default(),
            undo: Default::default(),
            islands: IslandTracker::new(),
            extensions: Extensions::default(),
            custom: custom::Custom2d::default(),
            friction_combiner: None,
            restitution_combiner: None,
            pull_step: pull_step::PullStepState2d::default(),
            epoch: 0,
            epoch_kind: QueryEpoch2d::Committed,
            one_way_count: 0,
            sleep_flags: Vec::new(),
            sweep_hits: Vec::new(),
            sweep_followups: Vec::new(),
            sweep_blocked: Vec::new(),
            sweep_sensor_hits: Vec::new(),
            final_solid_time: Vec::new(),
            static_bvh: bvh::DynamicBvh4_2d::default(),
            awake_bvh: bvh::DynamicBvh4_2d::default(),
            static_bvh_dirty: true,
            awake_bvh_dirty: true,
            dense: Vec::new(),
            active_joints: Vec::new(),
            excluded_joints: Vec::new(),
            joints_dirty: true,
            wake_queue: Vec::new(),
            sleeping_bvh: bvh::DynamicBvh4_2d::default(),
            sleeping_bvh_dirty: false,
            static_leaves_scratch: Vec::new(),
            awake_leaves_scratch: Vec::new(),
            bvh_scratch: bvh::DynamicBvhScratch2d::default(),
            moved_awake_shapes: Vec::new(),
            moved_mask: Vec::new(),
            hook_cache: Vec::new(),
            pair_cache: Vec::new(),
            pairs_dirty: true,
            candidate_pairs: Vec::new(),
            next_contacts: Vec::new(),
            previous_indices: Vec::new(),
            solver_scratch: ScratchSolver2d::default(),
            pairs_by_color: Default::default(),
            moved_bodies: Vec::new(),
            events: StepEvents::default(),
            last_log: DeterminismLog::default(),
            profile: StepProfile2d::default(),
        }
    }

    /// Validated constructor rejecting non-finite gravity or invalid [`SolverConfig`] fields.
    pub fn try_with_config(gravity: Vec2, config: SolverConfig) -> Result<Self, PhysicsError> {
        if !gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        config.validate()?;
        Ok(Self::from_validated(gravity, config))
    }

    #[inline]
    pub(super) fn reject_if_stepping(&self) -> Result<(), PhysicsError> {
        if self.pull_step.is_active() {
            Err(PhysicsError::InvalidParameter)
        } else {
            Ok(())
        }
    }

    /// Replaces the configuration only after validating all numeric fields.
    /// Returns [`PhysicsError::NonFinite`] for NaN or infinity and
    /// [`PhysicsError::InvalidParameter`] for finite values outside their allowed ranges.
    pub fn set_config(&mut self, config: SolverConfig) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
        config.validate()?;
        if self.config.speculative_distance != config.speculative_distance
            || self.config.linear_slop != config.linear_slop
        {
            self.static_bvh_dirty = true;
            self.sleeping_bvh_dirty = true;
            self.awake_bvh_dirty = true;
        }
        if self.config.enable_sleeping && !config.enable_sleeping {
            self.wake_sleepers(false);
        }
        self.config = config;
        Ok(())
    }

    /// Rebuilds any dirty query BVHs immediately so spatial queries reflect
    /// freshly spawned, destroyed, or teleported shapes prior to calling [`Self::step`].
    /// No-op while a pull-model step is in progress.
    pub fn sync_queries(&mut self) {
        if self.pull_step.is_active() {
            return;
        }
        self.rebuild_broadphase();
        self.epoch_kind = QueryEpoch2d::Synced;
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
        self.reject_if_stepping()?;
        if !gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.gravity != gravity {
            self.wake_sleepers(true);
        }
        self.gravity = gravity;
        Ok(())
    }

    /// Current solver configuration.
    #[inline(always)]
    pub const fn config(&self) -> &SolverConfig {
        &self.config
    }

    /// Number of live rigid bodies.
    #[inline]
    pub fn body_count(&self) -> usize {
        self.body_ids.live_count()
    }

    /// Number of currently awake dynamic bodies.
    pub fn awake_dynamic_body_count(&self) -> usize {
        let mut count = 0usize;
        for &idx in &self.active {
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
        self.reject_if_stepping()?;
        if !desc.position.is_finite()
            || !desc.rotation.is_finite()
            || !desc.linear_velocity.is_finite()
            || !desc.angular_velocity.is_finite()
            || !desc.linear_damping.is_finite()
            || !desc.angular_damping.is_finite()
            || !desc.gravity_scale.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if (desc.start_asleep && (desc.body_type != BodyType::Dynamic || !desc.enable_sleep))
            || desc.linear_damping < 0.0
            || desc.angular_damping < 0.0
        {
            return Err(PhysicsError::InvalidParameter);
        }

        if self.body_ids.next_slot() >= baryx_core::MAX_DENSE_SLOTS {
            return Err(PhysicsError::CapacityExceeded);
        }
        let len = self.body_ids.next_slot() + 1;
        self.body_slots.try_resize_default(len)?;
        self.body_user_data.try_resize_default(len)?;
        let (index, generation) = self.body_ids.try_alloc()?;
        let idx = index as usize;
        if self.bodies.len() <= idx {
            self.removals.invalidate();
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
                desc.linear_velocity.flush_subnormal()
            },
            ang_vel: if desc.body_type == BodyType::Static || desc.fixed_rotation {
                0.0
            } else {
                flush_subnormal_f32(desc.angular_velocity)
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
            linear_damping: flush_subnormal_f32(desc.linear_damping),
            angular_damping: flush_subnormal_f32(desc.angular_damping),
            gravity_scale: flush_subnormal_f32(desc.gravity_scale),
            awake: desc.body_type != BodyType::Static,
            ..BodyData2d::default()
        };

        if desc.start_asleep {
            let b = &mut self.bodies[idx];
            b.awake = false;
            b.lin_vel = Vec2::ZERO;
            b.ang_vel = 0.;
            b.sleep_next = index;
            b.island_root = index;
            self.unstepped_start_asleep.push(index);
            self.sleeping_bvh_dirty = true;
        } else if desc.body_type != BodyType::Static {
            if self.active.last().is_some_and(|&last| last > idx) {
                self.awake_bvh_dirty = true;
            }
            self.push_active(idx);
        }
        Ok(BodyId::from_raw(index, generation))
    }

    /// Destroys a body together with its attached shapes and connected joints.
    /// Active contact ends and sensor exits are delivered by the next step, with their
    /// original handles even if the slots have since been reused.
    pub fn destroy_body(&mut self, body_id: BodyId) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let b_idx = body_id.index as usize;
        self.wake_static_neighbors(b_idx);
        self.unstepped_start_asleep
            .retain(|&idx| idx != body_id.index);
        self.wake_body_internal(b_idx);
        self.remove_body_edges(b_idx);
        self.joints_dirty = true;
        let was_static = self
            .body_slots
            .get(b_idx)
            .is_some_and(|s| s.body_type() == BodyType::Static);

        if was_static {
            self.changed_statics.retain(|&i| i != b_idx);
        }
        self.passages.retain(|p| {
            p.body != body_id && self.shapes[p.surface.index as usize].body_id != body_id
        });
        self.latches.retain(|l| {
            self.shapes[l.a.index as usize].body_id != body_id
                && self.shapes[l.b.index as usize].body_id != body_id
        });
        self.ignored.retire(body_id);
        if !self.compounds.0.is_empty() {
            Arc::make_mut(&mut self.compounds).retire(body_id);
        }
        self.extensions.destroy(body_id);
        self.custom.remove_body(body_id);
        self.cancel_target(body_id);
        Arc::make_mut(&mut self.shape_revision);
        // Detach owned shapes in O(k) via intrusive per-body shape list.
        let mut s_cursor = self.bodies[b_idx].first_shape;
        while s_cursor != u32::MAX {
            let s_idx = s_cursor as usize;
            let next = self.shapes[s_idx].next_body_shape;
            if self.shapes[s_idx].alive {
                self.one_way_count -= usize::from(self.shapes[s_idx].one_way.is_some());
                self.shapes[s_idx] = ShapeRecord2d::default();
                if let Some(gen_val) = self.shape_ids.generation_of(s_cursor) {
                    self.shape_ids.free(s_cursor, gen_val);
                }
            }
            s_cursor = next;
        }
        if let Some(slot) = self.body_slots.get_mut(b_idx) {
            slot.set_alive(false);
            slot.shape_count = 0;
        }
        self.bodies[b_idx] = BodyData2d::default();
        self.body_ids.free(body_id.index, body_id.generation);
        if was_static {
            self.static_bvh_dirty = true;
        } else {
            self.awake_bvh_dirty = true;
        }
        Ok(())
    }

    fn prepare_shape(
        &self,
        body_id: BodyId,
        desc: ShapeDesc2d,
    ) -> Result<(ShapeRecord2d, BodyType), PhysicsError> {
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
            return Err(PhysicsError::InvalidParameter);
        }
        let b_idx = body_id.index as usize;
        let body_type = self
            .body_slots
            .get(b_idx)
            .map(|s| s.body_type())
            .unwrap_or(BodyType::Static);
        if body_type == BodyType::Dynamic
            && matches!(
                desc.shape.primitive(),
                Shape2d::Segment(_) | Shape2d::ChainSegment(_)
            )
        {
            return Err(PhysicsError::DegenerateShape);
        }

        let body_tf = self.bodies[b_idx].transform;
        let local_tf = Transform2 {
            p: desc.local_transform.p,
            q: desc.local_transform.q.normalize(),
        };
        let world_tf = compose_transform_2d(body_tf, local_tf);
        let aabb = desc.shape.compute_aabb(world_tf);

        if !aabb.min.is_finite() || !aabb.max.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let body = self.bodies[b_idx];
        let shape = ShapeRecord2d {
            one_way: None,
            alive: true,
            body_id,
            shape: desc.shape,
            material: desc.material,
            local_transform: local_tf,
            density: desc.density,
            friction: desc.friction,
            restitution: desc.restitution,
            friction_combine_rule: baryx_core::CoefficientCombineRule::DEFAULT_FRICTION,
            restitution_combine_rule: baryx_core::CoefficientCombineRule::DEFAULT_RESTITUTION,
            rolling_resistance: desc.rolling_resistance,
            tangent_speed: desc.tangent_speed,
            filter: desc.filter,
            is_sensor: desc.is_sensor,
            enable_hit_events: desc.enable_hit_events,
            user_data: desc.user_data,
            aabb,
            next_body_shape: body.first_shape,
        };
        Ok((shape, body_type))
    }
    /// Attaches a shape to `body_id` (`1:N` topology) and recomputes body mass properties.
    /// The first non-sensor shape on a dynamic body must supply positive mass.
    pub fn attach_shape(
        &mut self,
        body_id: BodyId,
        desc: ShapeDesc2d,
    ) -> Result<ShapeId, PhysicsError> {
        self.reject_if_stepping()?;
        let (shape, body_type) = self.prepare_shape(body_id, desc)?;
        let b_idx = body_id.index as usize;
        let mut body = self.bodies[b_idx];
        if body_type == BodyType::Dynamic && !shape.is_sensor {
            self.recompute_body_mass(&mut body, &shape, false)?;
        }
        if self.shape_ids.next_slot() >= baryx_core::MAX_DENSE_SLOTS {
            return Err(PhysicsError::CapacityExceeded);
        }
        let (index, generation) = self.shape_ids.try_alloc()?;
        let s_idx = index as usize;
        if self.shapes.len() <= s_idx {
            self.shapes.resize(s_idx + 1, ShapeRecord2d::default());
        }
        body.first_shape = index;
        self.commit_fixture_mass(body_id, body);
        Arc::make_mut(&mut self.shape_revision);
        self.shapes[s_idx] = shape;
        self.finish_attach(body_id, body_type, 1);
        Ok(ShapeId::from_raw(index, generation))
    }
    fn finish_attach(&mut self, body_id: BodyId, body_type: BodyType, count: u32) {
        let b_idx = body_id.index as usize;
        let body = self.bodies[b_idx];
        self.bodies[b_idx].max_extent = self.compute_body_max_extent(&body);

        if let Some(slot) = self.body_slots.get_mut(b_idx) {
            slot.shape_count += count;
        }

        if body_type == BodyType::Static {
            self.wake_joint_neighbors(body_id);
            if self.has_sleeping_dynamic_shape() {
                self.changed_statics.push(b_idx);
            }
            self.static_bvh_dirty = true;
        } else if body.awake {
            self.awake_bvh_dirty = true;
            self.wake_body_internal(b_idx);
        } else if self.unstepped_start_asleep.contains(&body_id.index) {
            self.sleeping_bvh_dirty = true;
        } else {
            // Auto-slept or manually-slept dynamic body gained a fixture: wake it (`M3-P0-6`).
            self.wake_body_internal(b_idx);
            self.awake_bvh_dirty = true;
        }
    }

    /// Creates a 2D constraint joint connecting `desc.body_a` and `desc.body_b`.
    pub fn create_joint(
        &mut self,
        desc: impl Into<BreakableJointDesc2d>,
    ) -> Result<JointId, PhysicsError> {
        self.reject_if_stepping()?;
        let desc = desc.into();
        desc.validate_limits()?;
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
            return Err(PhysicsError::InvalidParameter);
        }
        if matches!(desc.kind, JointKind2d::Filter) && desc.collide_connected {
            return Err(PhysicsError::InvalidParameter);
        }
        validate_joint_kind(&desc.kind)?;

        let (index, generation) = self.joint_ids.try_alloc()?;
        let j_idx = index as usize;
        if self.joints.len() <= j_idx {
            self.joints.resize(j_idx + 1, JointRecord2d::default());
        }
        self.removals.invalidate();
        self.joints[j_idx] = JointRecord2d {
            alive: true,
            desc,
            linear_impulse: Vec2::ZERO,
            angular_impulse: 0.0,
            motor_impulse: 0.0,
            limit_impulse: 0.0,
            spring: None,
            spring_impulse: 0.0,
        };
        if !desc.collide_connected {
            self.bodies[desc.body_a.index as usize].non_colliding_joint_count += 1;
            self.bodies[desc.body_b.index as usize].non_colliding_joint_count += 1;
        }
        self.joints_dirty = true;
        // Wake joined dynamic bodies.
        self.wake_body_internal(desc.body_a.index as usize);
        self.wake_body_internal(desc.body_b.index as usize);
        Ok(JointId::from_raw(index, generation))
    }

    /// Destroys a previously created joint.
    pub fn destroy_joint(&mut self, joint_id: JointId) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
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
        self.joints_dirty = true;
        self.joints[j_idx].alive = false;
        self.joint_ids.free(joint_id.index, joint_id.generation);
        // Both push and pull stepping retire broken links after sleep publication.
        // Waking one endpoint can move its entire component into the awake BVH.
        let before = self.active.len();
        self.wake_body_internal(ba);
        self.wake_body_internal(bb);
        if self.active.len() > before
            && self
                .events
                .broken_joints
                .binary_search_by_key(&joint_id, |e| e.joint_id)
                .is_ok()
        {
            self.profile.sleeping_bodies = self
                .profile
                .sleeping_bodies
                .saturating_sub(self.active.len() - before);
        }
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
        self.sync_body_transform(body_id, transform, true)
    }

    /// Apply an authoritative pose, preserving contact history on ordinary motion.
    pub fn sync_body_transform(
        &mut self,
        body_id: BodyId,
        transform: Transform2,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if !transform.p.is_finite() || !transform.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let idx = body_id.index as usize;
        let tf = Transform2 {
            p: transform.p,
            // A position-only update or teleport notification must leave rotation bits intact.
            q: if transform.q == self.bodies[idx].transform.q {
                self.bodies[idx].transform.q
            } else {
                transform.q.normalize()
            },
        };
        let center = tf.p + tf.q.rotate(self.bodies[idx].local_center);
        if !center.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.wake_static_neighbors(idx);
        let b = &mut self.bodies[idx];
        b.transform = tf;
        b.world_center = center;
        b.teleported |= teleported;
        let disabled = b.disabled;
        self.cancel_target(body_id);
        if !disabled {
            self.wake_body_internal(idx);
            self.wake_contact_neighbors(body_id);
            if self
                .body_slots
                .get(idx)
                .is_some_and(|s| s.body_type() == BodyType::Static)
            {
                self.changed_statics.push(idx);
                self.static_bvh_dirty = true;
            } else {
                self.awake_bvh_dirty = true;
            }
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
        self.reject_if_stepping()?;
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
        b.lin_vel = linear.flush_subnormal();
        b.ang_vel = if (slot.flags() & body_flags::FIXED_ROTATION) != 0 {
            0.0
        } else {
            flush_subnormal_f32(angular)
        };
        if b.lin_vel != Vec2::ZERO || b.ang_vel != 0.0 {
            self.wake_body_internal(idx);
        }
        Ok(())
    }

    /// Applies a continuous force (Newtons) to `body_id`'s center of mass for the next step.
    pub fn apply_force(&mut self, body_id: BodyId, force: Vec2) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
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
            if self.bodies[idx].quarantined {
                return Err(PhysicsError::NonFinite);
            }
            let next = self.bodies[idx].force + force;
            if !next.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            self.bodies[idx].force = next.flush_subnormal();
            self.wake_body_internal(idx);
        }
        Ok(())
    }

    /// Applies an instantaneous linear impulse (N*s) at `body_id`'s center of mass.
    pub fn apply_impulse(&mut self, body_id: BodyId, impulse: Vec2) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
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
            if self.bodies[idx].quarantined {
                return Err(PhysicsError::NonFinite);
            }
            let inv_m = self.bodies[idx].inv_mass;
            let next = self.bodies[idx].lin_vel + impulse * inv_m;
            if !next.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            self.bodies[idx].lin_vel = next.flush_subnormal();
            self.wake_body_internal(idx);
        }
        Ok(())
    }

    // Validate all local publications before invoking a fallible extension or changing poses.
    fn rebase_publications(
        &mut self,
        delta: Vec2,
        moved: impl Fn(usize, &BodyMoveRecord2d) -> (Vec2, Vec2),
    ) -> Result<(), PhysicsError> {
        if self
            .contacts
            .iter()
            .chain(&self.sleeping_contacts)
            .any(|c| {
                c.manifold
                    .points()
                    .iter()
                    .any(|p| !(p.point - delta).is_finite())
            })
            || self.moved_bodies.iter().enumerate().any(|(i, m)| {
                let (prev, next) = moved(i, m);
                !prev.is_finite() || !next.is_finite()
            })
        {
            return Err(PhysicsError::NonFinite);
        }
        self.extensions.shift(delta)?;
        for c in self.contacts.iter_mut().chain(&mut self.sleeping_contacts) {
            for p in c.manifold.points_mut() {
                p.point -= delta;
            }
        }
        for (i, m) in self.moved_bodies.iter_mut().enumerate() {
            (m.prev_transform.p, m.transform.p) = moved(i, m);
        }
        Ok(())
    }

    /// Shifts all body transforms by `-delta` for seamless floating-origin rebasing.
    pub fn shift_origin(&mut self, delta: Vec2) -> Result<(), PhysicsError> {
        self.reject_if_stepping()?;
        if !delta.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        // Pre-validate finiteness so an extreme shift never leaves half-shifted NaN/Inf state.
        if self.targets.iter().any(|t| {
            let p = t.local.p - delta;
            !p.is_finite()
                || !(p - (self.bodies[t.id.index as usize].transform.p - delta)).is_finite()
        }) {
            return Err(PhysicsError::NonFinite);
        }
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
        self.rebase_publications(delta, |_, m| {
            (m.prev_transform.p - delta, m.transform.p - delta)
        })?;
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
        for t in &mut self.targets {
            t.local.p -= delta;
            t.world = DVec2::ZERO.offset(t.local.p);
            t.displacement = t.local.p - self.bodies[t.id.index as usize].transform.p;
        }
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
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

    /// Enable optional wall time sampling using a monotonic nanosecond clock.
    pub fn set_profile_clock(&mut self, clock: Option<fn() -> u64>) {
        self.profile = StepProfile2d {
            clock,
            ..Default::default()
        };
    }

    /// Diagnostics from the last step. Timing is disabled by default.
    #[inline(always)]
    pub fn step_profile(&self) -> &StepProfile2d {
        &self.profile
    }

    /// Advances the simulation by fixed timestep `dt` (`> 0.0`) using `scheduler`.
    ///
    /// Performs **zero heap allocations in steady state** once internal scratch capacities warm up.
    pub fn step(&mut self, dt: f32, scheduler: &dyn TaskScheduler) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, None, None, None)
    }

    /// Advances the simulation by `dt` with a pure read-only [`PureParallelContactFilter`].
    pub fn step_with_filter(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, Some(filter), None, None)
    }

    fn step_internal(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
        mut positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        if self.pull_step.is_active() {
            return Err(PhysicsError::InvalidParameter);
        }
        if !dt.is_finite() || !self.gravity.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if !(1.0e-8..=1.0e3).contains(&dt) {
            return Err(PhysicsError::InvalidParameter);
        }
        self.config.validate()?;
        let _fp_guard = DeterministicFpGuard::enter();

        self.compact_contacts();
        if hooks.is_some() || self.extensions.has_blocks() || !self.custom.is_empty() {
            self.step_trial(
                dt,
                scheduler,
                filter,
                hooks,
                positions.as_mut().map(WorldPositions::borrow),
            )?;
        } else {
            self.advance(
                dt,
                scheduler,
                filter,
                hooks,
                positions.as_mut().map(WorldPositions::borrow),
                &[],
            )?;
        }
        self.commit_breakage()?;
        self.targets.clear();
        self.record_stage_digest(
            self.step_index,
            DeterminismStage::PostSleepAndEvents,
            positions.as_ref(),
        );
        Ok(())
    }

    fn step_stage_broadphase(
        &mut self,
        tick: u64,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        positions: Option<&WorldPositions<'_>>,
        isolated: &[BodyId],
    ) -> Result<(), PhysicsError> {
        self.profile.begin();
        if !self.targets.is_empty() {
            self.drive_targets(dt)?;
        }
        self.events.clear_preserving_capacity();

        self.moved_bodies.clear();
        self.last_log.clear();

        // Count during validation so a rollback, retry or slot reuse cannot leave
        // a stale count. Only parked dynamics can join the active set below.
        let mut active_kinematics = 0usize;
        // Keep prior poses through both discrete and continuous one-way tests.
        for &idx in &self.active {
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            let b = &mut self.bodies[idx];
            if isolated.iter().any(|id| id.index as usize == idx)
                || !b.transform.p.is_finite()
                || !b.transform.q.is_finite()
                || !b.lin_vel.is_finite()
                || !b.ang_vel.is_finite()
                || !b.world_center.is_finite()
                || !b.force.is_finite()
                || !b.torque.is_finite()
            {
                if !b.transform.p.is_finite()
                    || !b.transform.q.is_finite()
                    || !b.world_center.is_finite()
                {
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
                    self.awake_bvh_dirty = true;
                }
                if let Some(gen_val) = self.body_ids.generation_of(idx as u32) {
                    self.events.quarantined.push(QuarantineEvent {
                        body_id: BodyId::from_raw(idx as u32, gen_val),
                        reason: PhysicsError::NonFinite,
                    });
                }
            } else if slot.body_type() == BodyType::Kinematic {
                active_kinematics += 1;
            }
        }

        // Stage 1: publish edits and sweep kinematics before collecting awake pairs.
        if !self.events.quarantined.is_empty() {
            self.active.retain(|&i| self.bodies[i].awake);
        }
        self.extensions.dependencies(
            &self.body_ids,
            &mut self.bodies,
            &self.body_slots,
            &mut self.wake_queue,
        )?;
        self.custom
            .refresh_supports(&self.body_ids, &self.body_slots, &self.bodies);
        self.flush_wakes();
        if self.joints_dirty {
            self.resume_contacts();
        }
        self.rebuild_broadphase();
        self.refresh_joints();
        self.check_static_edits(filter);
        if active_kinematics != 0 {
            self.wake_swept_sleepers(dt);
        }
        if self.custom.is_empty() {
            for &ji in &self.active_joints {
                let j = &self.joints[ji].desc;
                for (a, b) in [(j.body_a, j.body_b), (j.body_b, j.body_a)] {
                    let ia = a.index as usize;
                    let ib = b.index as usize;
                    let source = &self.bodies[ia];
                    if !source.awake || self.bodies[ib].awake {
                        continue;
                    }
                    let wake_partner = match self.body_slots.get(ia).map(|s| s.body_type()) {
                        Some(BodyType::Dynamic) => true,
                        Some(BodyType::Kinematic) => {
                            source.teleported
                                || source.lin_vel != Vec2::ZERO
                                || source.ang_vel != 0.
                        }
                        _ => false,
                    };
                    if wake_partner {
                        self.wake_queue.push(ib);
                    }
                }
            }
            self.flush_wakes();
        } else {
            loop {
                let before = self.active.len();
                for &ji in &self.active_joints {
                    let j = &self.joints[ji].desc;
                    for (a, b) in [(j.body_a, j.body_b), (j.body_b, j.body_a)] {
                        let ia = a.index as usize;
                        let ib = b.index as usize;
                        let source = &self.bodies[ia];
                        if !source.awake || self.bodies[ib].awake {
                            continue;
                        }
                        let wake_partner = match self.body_slots.get(ia).map(|s| s.body_type()) {
                            Some(BodyType::Dynamic) => true,
                            Some(BodyType::Kinematic) => {
                                source.teleported
                                    || source.lin_vel != Vec2::ZERO
                                    || source.ang_vel != 0.
                            }
                            _ => false,
                        };
                        if wake_partner {
                            self.wake_queue.push(ib);
                        }
                    }
                }
                self.custom.collect_wakes(
                    &self.body_ids,
                    &self.body_slots,
                    &self.bodies,
                    &mut self.wake_queue,
                );
                self.flush_wakes();
                if self.active.len() == before {
                    break;
                }
                self.refresh_joints();
            }
        }
        if self.awake_bvh_dirty {
            self.resume_contacts();
            self.rebuild_broadphase();
        }
        self.gather_pairs();
        self.profile.broadphase_pairs = self.candidate_pairs.len();
        self.profile.mark(0);
        self.record_stage_digest(tick, DeterminismStage::BroadPhasePairs, positions);
        Ok(())
    }

    fn step_stage_narrowphase(
        &mut self,
        tick: u64,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        scheduler: &dyn TaskScheduler,
        positions: Option<&WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        // Stage 2: Narrowphase & sorted $O(C + P)$ merge-join persistence with warm-start matching.
        self.prune_passages(true);
        self.prune_latches();
        self.hook_cache.clear();
        self.update_contacts_narrowphase(filter, scheduler)?;
        // A new impact or withdrawn support can wake a whole component. Rejoin the previous
        // sorted table before rebuilding manifolds so warm starts, hooks (cached per pair),
        // and BVH coherence survive across wake retries (`M3-P1-7`).
        loop {
            if let Some(hooks) = hooks {
                self.modify_contacts(hooks)?;
            }
            let mut current = 0;
            for i in 0..self.next_contacts.len() {
                let old = &self.next_contacts[i];
                if old.is_sensor || !old.touching {
                    continue;
                }
                while current < self.contacts.len() && self.contacts[current].key < old.key {
                    current += 1
                }
                if self.contacts.get(current).is_none_or(|c| c.key != old.key) {
                    let (a, b) = (old.body_a, old.body_b);
                    self.wake_body_internal(a.index as usize);
                    self.wake_body_internal(b.index as usize);
                }
            }
            self.wake_from_contacts();
            if !self.custom.is_empty() {
                loop {
                    let before = self.active.len();
                    self.refresh_joints();
                    for &ji in &self.active_joints {
                        let j = &self.joints[ji].desc;
                        for (a, b) in [(j.body_a, j.body_b), (j.body_b, j.body_a)] {
                            let ia = a.index as usize;
                            let ib = b.index as usize;
                            let source = &self.bodies[ia];
                            if !source.awake || self.bodies[ib].awake {
                                continue;
                            }
                            let wake_partner = match self.body_slots.get(ia).map(|s| s.body_type())
                            {
                                Some(BodyType::Dynamic) => true,
                                Some(BodyType::Kinematic) => {
                                    source.teleported
                                        || source.lin_vel != Vec2::ZERO
                                        || source.ang_vel != 0.
                                }
                                _ => false,
                            };
                            if wake_partner {
                                self.wake_queue.push(ib);
                            }
                        }
                    }
                    self.custom.collect_wakes(
                        &self.body_ids,
                        &self.body_slots,
                        &self.bodies,
                        &mut self.wake_queue,
                    );
                    self.flush_wakes();
                    if self.active.len() == before {
                        break;
                    }
                }
            }
            if !self.awake_bvh_dirty {
                break;
            }
            core::mem::swap(&mut self.contacts, &mut self.next_contacts);
            self.resume_contacts();
            self.rebuild_broadphase();
            self.gather_pairs();
            self.update_contacts_narrowphase(filter, scheduler)?;
        }
        self.profile.broadphase_pairs = self.candidate_pairs.len();
        let mut active_manifolds = 0usize;
        let mut max_penetration = 0.0_f32;
        for c in &self.contacts {
            if !c.retired && !c.is_sensor && c.has_manifold && c.manifold.point_count > 0 {
                active_manifolds += 1;
                for p in c.manifold.points() {
                    if p.separation < 0.0 {
                        max_penetration = max_f32(max_penetration, -p.separation);
                    }
                }
            }
        }
        self.profile.narrowphase_manifolds = active_manifolds;
        self.profile.max_penetration = max_penetration;
        self.profile.mark(1);
        self.record_stage_digest(tick, DeterminismStage::NarrowPhaseManifolds, positions);
        Ok(())
    }

    fn step_stage_islands_and_prepare(
        &mut self,
        tick: u64,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        positions: Option<&WorldPositions<'_>>,
    ) -> Result<(bool, crate::solver::PreparedStep2d), PhysicsError> {
        // Stage 3: Persistent island connectivity & wake propagation across touching contacts/joints.
        self.refresh_joints();
        if self.awake_bvh_dirty {
            self.active.sort_unstable();
        }
        self.dense.resize(self.bodies.len(), u32::MAX);
        for (d, &i) in self.active.iter().enumerate() {
            self.dense[i] = d as u32;
        }
        // With no contact edges, sleeping, extensions, or custom constraints, the sorted active
        // slots and the joint list completely determine islands and colors.
        let cacheable = !self.config.enable_sleeping
            && self.contacts.is_empty()
            && !self.active_joints.is_empty()
            && self.extensions.is_empty()
            && self.custom.is_empty()
            && self.events.quarantined.is_empty();
        let reuse = cacheable && self.joint_topology_len == Some(self.active.len());
        self.joint_topology_len = None;
        if !reuse {
            self.connect_active(false)?;
        }
        self.profile.islands = self.islands.islands().len();
        self.profile.mark(2);

        // Stage 4: Build awake solver states + 32-color `ConstraintGraph`.
        self.build_constraint_graph_and_states(reuse)?;
        self.extensions.reserve(&mut self.graph, &self.dense)?;
        let total_substeps = self
            .config
            .substeps
            .saturating_add(self.config.extra_substeps)
            .max(1);
        let substep_h = dt / (total_substeps as f32);
        self.custom.prepare(
            &self.body_ids,
            &self.body_slots,
            &self.bodies,
            &self.dense,
            &self.solver_scratch,
            &mut self.graph,
            tick,
            substep_h,
            self.config.enable_warm_starting,
        )?;
        self.profile.awake_bodies = self.solver_scratch.dynamic_awake_bodies.len();
        self.profile.active_joints = self.active_joints.len();
        self.profile.mark(3);
        self.record_stage_digest(tick, DeterminismStage::IslandsAndColoring, positions);

        if self.undo.recording {
            for &ji in &self.active_joints {
                self.undo.joints.push((ji, self.joints[ji]));
            }
            if let Some(p) = positions {
                for &i in &self.active {
                    self.undo.positions.push((i, p.positions[i]));
                }
            }
        }
        let inline = baryx_core::scheduler::InlineScheduler;
        let solver_scheduler: &dyn TaskScheduler = if self.active.len() < PARALLEL_WORLD_BODIES
            && (!self.graph.color(1).contacts.is_empty() || !self.graph.color(1).joints.is_empty())
        {
            &inline
        } else {
            scheduler
        };
        let prep = crate::solver::prepare_2d_step(
            tick,
            dt,
            self.prev_substep_h,
            self.gravity,
            &self.config,
            &mut self.bodies,
            &self.shapes,
            &self.contacts,
            &self.joints,
            &self.graph,
            &mut self.solver_scratch,
            &mut self.pairs_by_color,
            &mut self.extensions,
            solver_scheduler,
        )?;
        Ok((cacheable, prep))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_stage_finalize_and_republish(
        &mut self,
        tick: u64,
        dt: f32,
        cacheable: bool,
        post_warm_digest: [u8; 32],
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        self.collect_breakage();
        self.joint_topology_len = cacheable.then_some(self.active.len());
        let total_substeps = self
            .config
            .substeps
            .saturating_add(self.config.extra_substeps)
            .max(1);
        self.profile.substeps = total_substeps;
        self.profile.mark(4);
        if self.config.enable_determinism_log {
            self.last_log
                .record(tick, DeterminismStage::PostWarmStart, post_warm_digest);
        }

        // Stage 6: Finalize transforms, CCD, output quarantine, sleep timers, events, MovedBodies.
        self.finalize_step(tick, dt, filter, hooks, positions)?;
        self.prune_passages(false);
        self.prune_latches();
        self.pending_lifecycle_events.clear_preserving_capacity();
        self.profile.islands = self.islands.islands().len();
        let mut sleeping_bodies = 0usize;
        for (idx, b) in self.bodies.iter().enumerate() {
            if let Some(slot) = self.body_slots.get(idx)
                && slot.is_alive()
                && slot.body_type() == BodyType::Dynamic
                && !b.disabled
                && !b.quarantined
                && !b.awake
            {
                sleeping_bodies += 1;
            }
        }
        self.profile.sleeping_bodies = sleeping_bodies;
        self.profile.mark(5);
        // Keep exact fixture bounds current. Reuse the tree while every padded
        // bound still fits the proxy used for its last build.
        if self.sleeping_bvh_dirty || !self.events.quarantined.is_empty() {
            self.awake_bvh_dirty = true;
        }
        if !self.awake_bvh_dirty {
            self.update_awake_bounds();
        }
        self.rebuild_broadphase();
        self.prev_substep_h = dt / (total_substeps as f32);
        self.unstepped_start_asleep.clear();
        self.step_index = tick;
        self.profile.mark(6);
        Ok(())
    }

    fn advance(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
        mut positions: Option<WorldPositions<'_>>,
        isolated: &[BodyId],
    ) -> Result<(), PhysicsError> {
        let filter = filter.unwrap_or(&AllowAllContactFilter);
        let tick = self.step_index + 1;
        self.step_stage_broadphase(tick, dt, filter, positions.as_ref(), isolated)?;
        self.step_stage_narrowphase(tick, filter, hooks, scheduler, positions.as_ref())?;
        let (cacheable, mut prep) =
            self.step_stage_islands_and_prepare(tick, dt, scheduler, positions.as_ref())?;

        // Stage 5: TGS Soft wide-SIMD substep solver.
        let inline = baryx_core::scheduler::InlineScheduler;
        let solver_scheduler: &dyn TaskScheduler = if self.active.len() < PARALLEL_WORLD_BODIES
            && (!self.graph.color(1).contacts.is_empty() || !self.graph.color(1).joints.is_empty())
        {
            &inline
        } else {
            scheduler
        };
        let substeps = prep.substeps;
        crate::solver::solve_2d_substep_range(
            &mut prep,
            0..substeps,
            &self.config,
            &mut self.bodies,
            &self.graph,
            &mut self.solver_scratch,
            &self.pairs_by_color,
            &mut self.extensions,
            &mut self.custom,
            solver_scheduler,
        )?;
        let post_warm_digest = crate::solver::finish_2d_step(
            &prep,
            &self.config,
            &mut self.bodies,
            &mut self.contacts,
            &mut self.joints,
            &self.graph,
            &mut self.solver_scratch,
            &self.pairs_by_color,
            &mut self.extensions,
            &mut self.custom,
            solver_scheduler,
        )?;
        self.step_stage_finalize_and_republish(
            tick,
            dt,
            cacheable,
            post_warm_digest,
            filter,
            hooks,
            positions.as_mut().map(WorldPositions::borrow),
        )
    }

    /// Captures a Two-Tier CoW rollback snapshot in-place into `dst` (**0 steady-state allocations**).
    /// While a pull-model step is in progress, captures the exact committed pre-step state.
    pub fn capture_snapshot(&self, dst: &mut World2dSnapshot) {
        if self.pull_step.is_active() {
            let t = &self.trial;
            dst.valid = true;
            dst.bvh_dirty = (
                t.publication.static_bvh_dirty,
                t.publication.sleeping_bvh_dirty,
                t.publication.awake_bvh_dirty,
            );
            if self.extensions.has_blocks() {
                dst.extensions.clone_from(&t.payloads);
            } else {
                self.extensions.capture(&mut dst.extensions);
            }
            t.custom.copy_to(&mut dst.custom);
            dst.ignored.clone_from(&self.ignored);
            dst.step_index = t.publication.step_index;
            dst.prev_substep_h = t.publication.prev_substep_h;
            dst.gravity = self.gravity;
            dst.config = self.config;
            dst.body_slots.restore_from(&self.body_slots);
            dst.body_user_data.restore_from(&self.body_user_data);
            self.body_ids.copy_into(&mut dst.body_ids);
            self.shape_ids.copy_into(&mut dst.shape_ids);
            self.joint_ids.copy_into(&mut dst.joint_ids);
            dst.compounds.clone_from(&self.compounds);

            dst.bodies.clear();
            dst.bodies.extend_from_slice(&self.bodies);
            for &(i, v) in self.undo.bodies.iter().rev() {
                dst.bodies[i] = v;
            }
            dst.targets.clone_from(&self.targets);
            if !Arc::ptr_eq(&dst.shape_revision, &self.shape_revision) {
                dst.shapes.clone_from(&self.shapes);
                dst.shape_revision.clone_from(&self.shape_revision);
            }
            dst.joints.clear();
            dst.joints.extend_from_slice(&self.joints);
            for &(i, v) in self.undo.joints.iter().rev() {
                dst.joints[i] = v;
            }
            dst.passages.clone_from(&t.passages);
            dst.latches.clone_from(&t.latches);
            dst.active.clone_from(&t.active);
            dst.unstepped_start_asleep
                .clone_from(&t.unstepped_start_asleep);
            let sleeping = if self.undo.saved_parked {
                &self.undo.parked
            } else {
                &self.sleeping_contacts
            };
            self.copy_live_contacts(&mut dst.sleeping_contacts, sleeping);
            dst.changed_statics.clone_from(&t.changed_statics);
            self.copy_live_contacts(&mut dst.contacts, &t.contacts);
            dst.pending_lifecycle_events.copy_from(&t.pending);
            dst.pending_lifecycle_events.sort_canonical();
            t.islands.copy_into(&mut dst.islands);
            return;
        }
        dst.valid = true;
        dst.bvh_dirty = (
            self.static_bvh_dirty,
            self.sleeping_bvh_dirty,
            self.awake_bvh_dirty,
        );
        self.extensions.capture(&mut dst.extensions);
        self.custom.copy_to(&mut dst.custom);
        dst.ignored.clone_from(&self.ignored);
        dst.step_index = self.step_index;
        dst.prev_substep_h = self.prev_substep_h;
        dst.gravity = self.gravity;
        dst.config = self.config;
        dst.body_slots.restore_from(&self.body_slots);
        dst.body_user_data.restore_from(&self.body_user_data);
        self.body_ids.copy_into(&mut dst.body_ids);
        self.shape_ids.copy_into(&mut dst.shape_ids);
        self.joint_ids.copy_into(&mut dst.joint_ids);
        dst.compounds.clone_from(&self.compounds);

        dst.bodies.clear();
        dst.bodies.extend_from_slice(&self.bodies);
        dst.targets.clone_from(&self.targets);
        if !Arc::ptr_eq(&dst.shape_revision, &self.shape_revision) {
            dst.shapes.clone_from(&self.shapes);
            dst.shape_revision.clone_from(&self.shape_revision);
        }
        dst.joints.clear();
        dst.joints.extend_from_slice(&self.joints);
        dst.passages.clone_from(&self.passages);
        dst.latches.clone_from(&self.latches);
        dst.active.clone_from(&self.active);
        dst.unstepped_start_asleep
            .clone_from(&self.unstepped_start_asleep);
        self.copy_live_contacts(&mut dst.sleeping_contacts, &self.sleeping_contacts);
        dst.changed_statics.clone_from(&self.changed_statics);
        self.copy_live_contacts(&mut dst.contacts, &self.contacts);
        dst.pending_lifecycle_events
            .copy_from(&self.pending_lifecycle_events);
        dst.pending_lifecycle_events.sort_canonical();

        self.islands.copy_into(&mut dst.islands);
    }

    /// Run a fallible synchronization batch, including steps or keyframe restores.
    /// On error restore the prior publication as well as the simulation and extensions.
    /// A failed rollback takes precedence over the original error.
    pub fn try_sync_transaction<T, E: From<PhysicsError>>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        self.reject_if_stepping()?;
        let mut before = World2dSnapshot::default();
        self.capture_snapshot(&mut before);
        let publication = self.sync_publication();
        let result = run(self);
        if result.is_err() {
            self.restore_snapshot(&before)?;
            self.restore_publication(publication, &before);
        }
        result
    }

    fn sync_publication(&self) -> SyncPublication {
        SyncPublication {
            events: self.events.clone(),
            moves: self.moved_bodies.clone(),
            log: self.last_log.clone(),
            profile: self.profile.clone(),
            epoch: self.epoch,
            kind: self.epoch_kind,
            friction: self.friction_combiner.clone(),
            restitution: self.restitution_combiner.clone(),
        }
    }

    fn restore_publication(&mut self, saved: SyncPublication, before: &World2dSnapshot) {
        self.events = saved.events;
        self.moved_bodies = saved.moves;
        self.last_log = saved.log;
        self.profile = saved.profile;
        self.epoch = saved.epoch;
        self.epoch_kind = saved.kind;
        self.friction_combiner = saved.friction;
        self.restitution_combiner = saved.restitution;
        (
            self.static_bvh_dirty,
            self.sleeping_bvh_dirty,
            self.awake_bvh_dirty,
        ) = before.bvh_dirty;
    }

    /// Restores the world state bit-for-bit from `snapshot` (**0 steady-state allocations**).
    /// Decode all extensions before committing any state. Registration schemas must match.
    pub fn restore_snapshot(&mut self, snapshot: &World2dSnapshot) -> Result<(), PhysicsError> {
        self.restore_state(snapshot)?;
        self.finish_snapshot_restore();
        Ok(())
    }

    fn finish_snapshot_restore(&mut self) {
        self.events.clear_preserving_capacity();
        self.moved_bodies.clear();
        self.last_log.clear();

        // A public restore publishes a new query epoch with rebuilt caches.
        self.static_bvh_dirty = true;
        self.sleeping_bvh_dirty = true;
        self.awake_bvh_dirty = true;
        self.rebuild_broadphase();
    }

    // Command rollback restores simulation state within the same committed tick.
    fn restore_state(&mut self, snapshot: &World2dSnapshot) -> Result<(), PhysicsError> {
        if !snapshot.valid {
            return Err(PhysicsError::InvalidHandle);
        }
        if let Err(e) = self.extensions.restore(&snapshot.extensions) {
            if self.pull_step.is_active() && self.extensions.has_blocks() {
                self.extensions.rehydrate_staging(&self.trial.payloads);
            }
            return Err(e);
        }
        snapshot.custom.copy_to(&mut self.custom);
        self.pull_step.reset();
        self.undo.recording = false;
        self.dense.clear();
        self.solver_scratch.body_to_encoded.clear();
        self.wake_queue.clear();
        self.joint_topology_len = None;
        self.ignored.clone_from(&snapshot.ignored);
        self.step_index = snapshot.step_index;
        self.prev_substep_h = snapshot.prev_substep_h;
        self.gravity = snapshot.gravity;
        self.config = snapshot.config;
        self.body_slots.restore_from(&snapshot.body_slots);
        self.body_user_data.restore_from(&snapshot.body_user_data);
        snapshot.body_ids.copy_into(&mut self.body_ids);
        snapshot.shape_ids.copy_into(&mut self.shape_ids);
        snapshot.joint_ids.copy_into(&mut self.joint_ids);
        self.compounds.clone_from(&snapshot.compounds);

        self.bodies.clear();
        self.bodies.extend_from_slice(&snapshot.bodies);
        self.targets.clone_from(&snapshot.targets);
        if !Arc::ptr_eq(&self.shape_revision, &snapshot.shape_revision) {
            self.shapes.clone_from(&snapshot.shapes);
            self.shape_revision.clone_from(&snapshot.shape_revision);
        }
        self.one_way_count = self
            .shapes
            .iter()
            .filter(|s| s.alive && s.one_way.is_some())
            .count();
        self.joints.clear();
        self.joints.extend_from_slice(&snapshot.joints);
        self.passages.clone_from(&snapshot.passages);
        self.latches.clone_from(&snapshot.latches);
        self.removals.invalidate();
        self.removals.retired = false;
        self.active.clone_from(&snapshot.active);
        self.unstepped_start_asleep
            .clone_from(&snapshot.unstepped_start_asleep);
        self.sleeping_contacts
            .clone_from(&snapshot.sleeping_contacts);
        self.changed_statics.clone_from(&snapshot.changed_statics);
        self.contacts.clear();
        self.joints_dirty = true;
        self.contacts.extend_from_slice(&snapshot.contacts);
        self.pending_lifecycle_events
            .copy_from(&snapshot.pending_lifecycle_events);
        self.graph.clear_preserving_capacity();
        snapshot.islands.copy_into(&mut self.islands);

        // Commands only mark trees dirty. The published trees and epoch remain intact.
        (
            self.static_bvh_dirty,
            self.sleeping_bvh_dirty,
            self.awake_bvh_dirty,
        ) = snapshot.bvh_dirty;
        Ok(())
    }

    /// Deterministic nearest 2D raycast across all three trees (**0 allocations**).
    pub fn cast_ray(&self, ray: Ray2d, filter: impl Into<QueryFilter2d>) -> Option<WorldRayHit2d> {
        self.cast_ray_impl::<true>(ray, filter.into(), |_, _| true)
    }

    /// Deterministic nearest 2D raycast with a read-only filter predicate.
    pub fn cast_ray_with_predicate<P>(
        &self,
        ray: Ray2d,
        filter: impl Into<QueryFilter2d>,
        predicate: P,
    ) -> Option<WorldRayHit2d>
    where
        P: FnMut(ShapeId, BodyId) -> bool,
    {
        self.cast_ray_impl::<false>(ray, filter.into(), predicate)
    }

    fn cast_ray_impl<const CLOSEST: bool>(
        &self,
        ray: Ray2d,
        filter: QueryFilter2d,
        mut predicate: impl FnMut(ShapeId, BodyId) -> bool,
    ) -> Option<WorldRayHit2d> {
        let direction = RayDirection2d::new(ray.dir);
        let mut best: Option<WorldRayHit2d> = None;
        let mut test = |index: u32, max_t: f32| {
            let s = self.shapes.get(index as usize)?;
            if !s.alive || !filter.accepts(self, index, s) {
                return None;
            }
            let b = self.bodies.get(s.body_id.index as usize)?;
            let id = ShapeId::from_raw(index, self.shape_ids.generation_of(index)?);
            if b.quarantined || !predicate(id, s.body_id) {
                return None;
            }
            let tf = compose_transform_2d(b.transform, s.local_transform);
            let h = direction.cast(&s.shape, tf, ray.origin, max_t)?;
            if best.is_none_or(|prev| (h.t, id.raw()) < (prev.t, prev.shape_id.raw())) {
                best = Some(WorldRayHit2d {
                    started_inside: point_in_shape_2d(&s.shape, tf, ray.origin),
                    t: h.t,
                    point: h.point,
                    normal: h.normal,
                    shape_id: id,
                    body_id: s.body_id,
                    user_data: s.user_data,
                });
            }
            Some(h.t)
        };
        if self.static_bvh_dirty || self.sleeping_bvh_dirty || self.awake_bvh_dirty {
            for i in 0..self.shapes.len() {
                test(i as u32, ray.max_t);
            }
        } else {
            let origin_f64 = DVec2::new(f64::from(ray.origin.x), f64::from(ray.origin.y));
            let mut limit = f64::from(ray.max_t);
            for tree in [&self.static_bvh, &self.sleeping_bvh, &self.awake_bvh] {
                let mut tree_limit = limit;
                tree.cast_ray_slab(
                    origin_f64,
                    ray.dir,
                    limit,
                    0.0,
                    filter.collision,
                    |leaf, _, cur_limit| {
                        let max_f32 = baryx_foundation::math::narrow_up_f32(cur_limit);
                        let t = f64::from(test(leaf.leaf_id, max_f32)?);
                        if t < tree_limit {
                            tree_limit = t;
                        }
                        Some(t)
                    },
                );
                // Ordered predicates must still see the original candidate stream across trees.
                if CLOSEST && tree_limit < limit {
                    limit = tree_limit;
                }
            }
        }
        best
    }

    /// Queries all shapes whose exact AABB overlaps `aabb` and matches `filter` (**0 allocations**
    /// once caller's `out` buffer has capacity).
    pub fn query_aabb(
        &self,
        aabb: Aabb2,
        filter: impl Into<QueryFilter2d>,
        out: &mut Vec<ShapeId>,
    ) {
        out.clear();
        let filter = filter.into();
        if !aabb.min.is_finite() || !aabb.max.is_finite() {
            return;
        }
        let dirty = self.static_bvh_dirty || self.sleeping_bvh_dirty || self.awake_bvh_dirty;
        let mut push_if_exact = |idx: u32| {
            let Some(srec) = self.shapes.get(idx as usize) else {
                return;
            };
            if !srec.alive || !filter.accepts(self, idx, srec) {
                return;
            }
            let b_idx = srec.body_id.index as usize;
            if self.bodies.get(b_idx).is_some_and(|b| b.quarantined) {
                return;
            }
            let bounds = if dirty {
                srec.shape.compute_aabb(compose_transform_2d(
                    self.bodies[b_idx].transform,
                    srec.local_transform,
                ))
            } else {
                srec.aabb
            };
            if !bounds.intersects(aabb) {
                return;
            }
            if let Some(gen_val) = self.shape_ids.generation_of(idx) {
                out.push(ShapeId::from_raw(idx, gen_val));
            }
        };
        if dirty {
            for i in 0..self.shapes.len() {
                push_if_exact(i as u32)
            }
        } else {
            self.static_bvh.query_aabb_with(
                aabb,
                filter.collision,
                self.config.simd_mode,
                &mut push_if_exact,
            );
            self.sleeping_bvh.query_aabb_with(
                aabb,
                filter.collision,
                self.config.simd_mode,
                &mut push_if_exact,
            );
            self.awake_bvh.query_aabb_with(
                aabb,
                filter.collision,
                self.config.simd_mode,
                &mut push_if_exact,
            );
        }
        out.sort_unstable_by_key(|sid| sid.raw());
        out.dedup();
    }

    /// Returns all shapes containing `point` and matching `filter` (**0 allocations** once `out`
    /// has capacity).
    pub fn overlap_point(
        &self,
        point: Vec2,
        filter: impl Into<QueryFilter2d>,
        out: &mut Vec<ShapeId>,
    ) {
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

    fn has_sleeping_dynamic_shape(&self) -> bool {
        if !self.sleeping_bvh_dirty {
            return self.sleeping_bvh.leaf_count() > 0;
        }
        self.bodies.iter().enumerate().any(|(i, b)| {
            !b.awake
                && !b.disabled
                && !b.quarantined
                && b.first_shape != u32::MAX
                && self
                    .body_slots
                    .get(i)
                    .is_some_and(|s| s.is_alive() && s.body_type() == BodyType::Dynamic)
        })
    }

    fn wake_sleepers(&mut self, gravity_only: bool) {
        for idx in 0..self.bodies.len() {
            let b = &self.bodies[idx];
            if (!gravity_only && !b.awake) || (gravity_only && b.gravity_scale != 0.0) {
                self.wake_body_internal(idx);
            }
        }
    }

    pub(super) fn compute_body_max_extent(&self, b: &BodyData2d) -> f32 {
        let mut max_ext = 0.0f32;
        let mut cursor = b.first_shape;
        while let Some(s) = self.shapes.get(cursor as usize) {
            if s.alive {
                let aabb = s.shape.compute_aabb(s.local_transform);
                let ext = (aabb.max - b.local_center)
                    .abs()
                    .max((aabb.min - b.local_center).abs())
                    .length();
                if ext.is_finite() {
                    max_ext = max_f32(max_ext, ext);
                }
            }
            cursor = s.next_body_shape;
        }
        max_ext
    }

    pub(super) fn recompute_all_max_extents(&mut self) {
        for i in 0..self.bodies.len() {
            if self.body_slots.get(i).is_some_and(|s| s.is_alive()) {
                let b_copy = self.bodies[i];
                self.bodies[i].max_extent = self.compute_body_max_extent(&b_copy);
            }
        }
    }

    fn wake_body_internal(&mut self, idx: usize) {
        if let Some(slot) = self.body_slots.get(idx)
            && slot.is_alive()
            && slot.body_type() != BodyType::Static
            && !self.bodies[idx].quarantined
            && !self.bodies[idx].disabled
        {
            if !self.bodies[idx].awake {
                // A circular list lets any member wake its entire parked component.
                let mut member = idx;
                loop {
                    let body = &mut self.bodies[member];
                    if self.undo.recording {
                        self.undo.bodies.push((member, *body));
                    }
                    body.awake = true;
                    body.sleep_time = 0.;
                    let next = core::mem::replace(&mut body.sleep_next, u32::MAX);
                    if !self.unstepped_start_asleep.is_empty() {
                        self.unstepped_start_asleep.retain(|&u| u != member as u32);
                    }
                    self.push_active(member);
                    member = next as usize;
                    if member == idx {
                        break;
                    }
                }
                self.sleeping_bvh_dirty = true;
                self.awake_bvh_dirty = true;
                self.joints_dirty = true;
            }
            self.bodies[idx].sleep_time = 0.0;
        }
    }

    // A cached impulse belongs to the previous inverse mass matrix. Keep
    // witnesses and lifecycle flags on every unaffected fixture pair.
    fn commit_fixture_mass(&mut self, owner: BodyId, next: BodyData2d) {
        let old = core::mem::replace(&mut self.bodies[owner.index as usize], next);
        if (old.mass, old.inertia, old.local_center) == (next.mass, next.inertia, next.local_center)
        {
            return;
        }
        for j in &mut self.joints {
            if j.alive && (j.desc.body_a == owner || j.desc.body_b == owner) {
                *j = JointRecord2d {
                    alive: true,
                    desc: j.desc,
                    spring: j.spring,
                    ..Default::default()
                };
            }
        }
        for c in self.contacts.iter_mut().chain(&mut self.sleeping_contacts) {
            if c.body_a == owner || c.body_b == owner {
                for p in c.manifold.points_mut() {
                    p.normal_impulse = 0.;
                    p.tangent_impulse = 0.;
                }
                c.manifold.rolling_impulse = 0.;
            }
        }
    }

    /// Stage the new head and both mass passes before allocating a handle or mutating the world.
    fn recompute_body_mass(
        &self,
        b: &mut BodyData2d,
        head: &ShapeRecord2d,
        allow_empty: bool,
    ) -> Result<(), PhysicsError> {
        let parts =
            core::iter::successors(Some(head), |s| self.shapes.get(s.next_body_shape as usize))
                .filter(|s| s.alive && !s.is_sensor && s.density > 0.0)
                .map(|s| {
                    let mp = s.shape.compute_mass_properties(s.density);
                    let center = s.local_transform.p + s.local_transform.q.rotate(mp.center);
                    (mp, center)
                });
        let (mut total, mut x, mut y) = (0.0, 0.0, 0.0);
        for (mp, c) in parts.clone() {
            if !mp.mass.is_finite() || !mp.inertia.is_finite() || !c.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if mp.mass <= 0.0 || mp.inertia <= 0.0 {
                return Err(PhysicsError::InvalidParameter);
            }
            let mass = f64::from(mp.mass);
            total += mass;
            x += mass * f64::from(c.x);
            y += mass * f64::from(c.y);
        }
        // A zero-density fixture may decorate a massive compound, but cannot
        // supply the first physical mass of a dynamic body.
        if total == 0.0 {
            if allow_empty
                && !core::iter::successors(Some(head), |s| {
                    self.shapes.get(s.next_body_shape as usize)
                })
                .any(|s| s.alive && !s.is_sensor)
            {
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.;
                b.force = Vec2::ZERO;
                b.torque = 0.;
                b.local_center = Vec2::ZERO;
                b.world_center = b.transform.p;
                b.mass = 0.;
                b.inv_mass = 0.;
                b.inertia = 0.;
                b.inv_inertia = 0.;
                return Ok(());
            }
            return Err(PhysicsError::InvalidParameter);
        }
        b.mass = total as f32;
        b.inv_mass = 1.0 / b.mass;
        let old_local_center = b.local_center;
        b.local_center = Vec2::new((x / total) as f32, (y / total) as f32);
        let mut inertia = 0.0;
        for (mp, c) in parts {
            let dx = f64::from(c.x) - f64::from(b.local_center.x);
            let dy = f64::from(c.y) - f64::from(b.local_center.y);
            inertia += f64::from(mp.inertia) + f64::from(mp.mass) * (dx * dx + dy * dy);
        }
        let inertia = inertia as f32;
        if !inertia.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if let Some(slot) = self.body_slots.get(head.body_id.index as usize)
            && slot.flags() & body_flags::FIXED_ROTATION == 0
        {
            b.inertia = inertia;
            b.inv_inertia = 1.0 / inertia;
        }
        let center = b.transform.p + b.transform.q.rotate(b.local_center);
        // Subtract in local space before a large world translation can round away the edit.
        let shift = b.transform.q.rotate(b.local_center - old_local_center);
        b.lin_vel += Vec2::new(-b.ang_vel * shift.y, b.ang_vel * shift.x);
        b.world_center = center;
        if !b.mass.is_finite()
            || !b.inv_mass.is_finite()
            || !b.inv_inertia.is_finite()
            || !b.local_center.is_finite()
            || !center.is_finite()
            || !b.lin_vel.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }

    fn rebuild_broadphase(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.epoch_kind = QueryEpoch2d::Committed;
        let spec_pad = Vec2::splat(max_f32(
            self.config.speculative_distance,
            self.config.linear_slop,
        ));

        self.pairs_dirty |=
            self.static_bvh_dirty || self.sleeping_bvh_dirty || self.awake_bvh_dirty;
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
                    || self.bodies[b_idx].disabled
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

        if self.sleeping_bvh_dirty {
            self.static_leaves_scratch.clear();
            for (i, b) in self.bodies.iter().enumerate() {
                if !b.awake
                    && !b.disabled
                    && !b.quarantined
                    && self
                        .body_slots
                        .get(i)
                        .is_some_and(|s| s.is_alive() && s.body_type() == BodyType::Dynamic)
                {
                    activity::append_shapes(
                        b,
                        &mut self.shapes,
                        spec_pad,
                        &mut self.static_leaves_scratch,
                    );
                }
            }
            self.sleeping_bvh
                .rebuild_sah_with_scratch(&self.static_leaves_scratch, &mut self.bvh_scratch);
            self.sleeping_bvh_dirty = false;
        }
        if self.awake_bvh_dirty {
            self.awake_leaves_scratch.clear();
            self.removals.invalidate();
            self.active.sort_unstable();
            for &i in &self.active {
                let b = &self.bodies[i];
                if b.awake && !b.quarantined {
                    activity::append_shapes(
                        b,
                        &mut self.shapes,
                        spec_pad + Vec2::splat(self.config.speculative_distance),
                        &mut self.awake_leaves_scratch,
                    );
                }
            }
            self.awake_bvh
                .rebuild_sah_with_scratch(&self.awake_leaves_scratch, &mut self.bvh_scratch);
            self.awake_bvh_dirty = false;
        }
    }

    // Narrowphase and CCD must see the same handles, order, masks, and joint policy.
    fn allowed_pair(
        &self,
        key: ContactKey2d,
        filter: &dyn PureParallelContactFilter,
    ) -> Option<(ShapeId, ShapeId)> {
        let sa = &self.shapes[key.shape_a as usize];
        let sb = &self.shapes[key.shape_b as usize];
        let a = sa.body_id;
        let b = sb.body_id;
        let ba = &self.bodies[a.index as usize];
        let bb = &self.bodies[b.index as usize];
        if !sa.alive
            || !sb.alive
            || a == b
            || ba.disabled
            || bb.disabled
            || ba.quarantined
            || bb.quarantined
            || self.ignored.contains(a, b)
            || !sa.filter.matches(sb.filter)
        {
            return None;
        }
        if ba.non_colliding_joint_count > 0
            && bb.non_colliding_joint_count > 0
            && self
                .excluded_joints
                .binary_search(&(a.index.min(b.index), a.index.max(b.index)))
                .is_ok()
        {
            return None;
        }
        let sid_a = ShapeId::from_raw(key.shape_a, self.shape_ids.generation_of(key.shape_a)?);
        let sid_b = ShapeId::from_raw(key.shape_b, self.shape_ids.generation_of(key.shape_b)?);
        filter
            .should_collide(
                sid_a,
                a,
                *self.body_user_data.get(a.index as usize)?,
                sid_b,
                b,
                *self.body_user_data.get(b.index as usize)?,
            )
            .then_some((sid_a, sid_b))
    }

    pub(super) fn mix_contact_material(
        &self,
        a: &ShapeRecord2d,
        b: &ShapeRecord2d,
    ) -> SolverContact2d {
        use baryx_core::CoefficientCombineRule;
        let friction = if let Some(cb) = &self.friction_combiner {
            let raw = (cb.0)(
                a.friction,
                u32::from(a.material),
                b.friction,
                u32::from(b.material),
            );
            if raw.is_finite() {
                flush_subnormal_f32(max_f32(raw, 0.0))
            } else {
                0.0
            }
        } else if a.friction_combine_rule == CoefficientCombineRule::DEFAULT_FRICTION
            && b.friction_combine_rule == CoefficientCombineRule::DEFAULT_FRICTION
        {
            let raw = ContactRecord2d::mix_friction(a.friction, b.friction);
            if raw.is_finite() {
                raw
            } else if raw.is_sign_positive() {
                f32::MAX
            } else {
                0.0
            }
        } else {
            let raw = CoefficientCombineRule::resolve_friction(
                a.friction_combine_rule,
                b.friction_combine_rule,
            )
            .combine(a.friction, b.friction);
            if raw.is_finite() {
                raw
            } else if raw.is_sign_positive() {
                f32::MAX
            } else {
                0.0
            }
        };
        let restitution = if let Some(cb) = &self.restitution_combiner {
            let raw = (cb.0)(
                a.restitution,
                u32::from(a.material),
                b.restitution,
                u32::from(b.material),
            );
            if raw.is_finite() {
                flush_subnormal_f32(baryx_foundation::math::clamp_f32(raw, 0.0, 1.0))
            } else {
                0.0
            }
        } else if a.restitution_combine_rule == CoefficientCombineRule::DEFAULT_RESTITUTION
            && b.restitution_combine_rule == CoefficientCombineRule::DEFAULT_RESTITUTION
        {
            ContactRecord2d::mix_restitution(a.restitution, b.restitution)
        } else {
            CoefficientCombineRule::resolve_restitution(
                a.restitution_combine_rule,
                b.restitution_combine_rule,
            )
            .combine(a.restitution, b.restitution)
        };
        SolverContact2d {
            friction,
            restitution,
            tangent_velocity: baryx_foundation::math::clamp_f32(
                a.tangent_speed + b.tangent_speed,
                -f32::MAX,
                f32::MAX,
            ),
            enabled: true,
            latch_state: 0,
        }
    }

    #[inline]
    fn contact_for_pair(
        &self,
        key: ContactKey2d,
        prev_rec: Option<&ContactRecord2d>,
        filter: &dyn PureParallelContactFilter,
        passage: &mut Option<(BodyId, ShapeId, ShapeId)>,
    ) -> Option<ContactRecord2d> {
        let sa = &self.shapes[key.shape_a as usize];
        let sb = &self.shapes[key.shape_b as usize];
        if sa.is_sensor && sb.is_sensor {
            return None;
        }
        let (sid_a, sid_b) = self.allowed_pair(key, filter)?;
        let ba_idx = sa.body_id.index as usize;
        let bb_idx = sb.body_id.index as usize;
        let tf_a = compose_transform_2d(self.bodies[ba_idx].transform, sa.local_transform);
        let tf_b = compose_transform_2d(self.bodies[bb_idx].transform, sb.local_transform);
        let is_sensor = sa.is_sensor || sb.is_sensor;
        let sensor_is_b = !sa.is_sensor && sb.is_sensor;
        let spec = if is_sensor {
            0.0
        } else {
            max_f32(self.config.speculative_distance, self.config.linear_slop)
        };
        if !is_sensor && (sa.one_way.is_some() || sb.one_way.is_some()) {
            let (surface, id, ts, moving, tm) = if sa.one_way.is_some() {
                (sa, sid_a, tf_a, sb, tf_b)
            } else {
                (sb, sid_b, tf_b, sa, tf_a)
            };
            if hooks::passing(&self.passages, moving.body_id, id) {
                return None;
            }
            if let Some(policy) = surface.one_way
                && hooks::behind(surface, ts, moving, tm, policy, &self.bodies)
            {
                let body = moving.body_id;
                if collide_shapes_2d(&moving.shape, tm, &hooks::two_sided(&surface.shape), ts, 0.)
                    .point_count
                    != 0
                {
                    *passage = Some((body, id, if id == sid_a { sid_b } else { sid_a }));
                }
                return None;
            }
        }
        let mut manifold = boxes::collide(&sa.shape, tf_a, &sb.shape, tf_b, spec);
        if manifold.point_count == 0 {
            return None;
        }
        // Lift contact anchors from shape-local into body-local coordinates so 1:N compound
        // and offset shapes compute exact solver lever arms (`r = q * (anchor_body - local_center)`).
        // Most box fixtures are centered and unrotated. Adding the zero
        // translation still canonicalizes signed zeros as in the full lift.
        let identity = |tf: Transform2| {
            tf.q == Rot2::IDENTITY && tf.p.x.to_bits() == 0 && tf.p.y.to_bits() == 0
        };
        if identity(sa.local_transform) && identity(sb.local_transform) {
            for pt in manifold.points_mut() {
                pt.local_anchor_a = Vec2::ZERO + pt.local_anchor_a;
                pt.local_anchor_b = Vec2::ZERO + pt.local_anchor_b;
            }
        } else {
            for pt in manifold.points_mut() {
                pt.local_anchor_a =
                    sa.local_transform.p + sa.local_transform.q.rotate(pt.local_anchor_a);
                pt.local_anchor_b =
                    sb.local_transform.p + sb.local_transform.q.rotate(pt.local_anchor_b);
            }
        }
        if let Some(prev) = prev_rec
            && !self.bodies[ba_idx].teleported
            && !self.bodies[bb_idx].teleported
        {
            manifold.match_warm_start(&prev.manifold);
        }

        let min_sep = manifold
            .points()
            .iter()
            .map(|p| p.separation)
            .fold(f32::INFINITY, min_f32);
        let touching = min_sep
            <= if is_sensor {
                0.0
            } else {
                self.config.linear_slop
            };
        let was_touching = prev_rec.is_some_and(|p| p.touching);

        if !is_sensor || touching {
            let mixed = self.mix_contact_material(sa, sb);
            return Some(ContactRecord2d {
                retired: false,
                key,
                shape_a: sid_a,
                shape_b: sid_b,
                body_a: sa.body_id,
                body_b: sb.body_id,
                manifold,
                friction: mixed.friction,
                restitution: mixed.restitution,
                rolling_resistance: ContactRecord2d::mix_rolling(
                    sa.rolling_resistance,
                    sb.rolling_resistance,
                ),
                tangent_speed: mixed.tangent_velocity,
                has_manifold: true,
                touching,
                was_touching,
                is_sensor,
                sensor_is_b,
                enable_hit_events: sa.enable_hit_events || sb.enable_hit_events,
                max_approach_speed: 0.0,
                total_normal_impulse: 0.0,
            });
        }
        None
    }

    fn update_contacts_narrowphase(
        &mut self,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        // The merge is linear and canonical. Independent geometry can then be
        // distributed in contiguous ranges. One-way latches require key order.
        let distribute = self.one_way_count == 0
            && self.active.len() >= PARALLEL_WORLD_BODIES
            && self.candidate_pairs.len() >= 512;
        if !distribute {
            self.next_contacts.clear();
        }
        self.previous_indices.clear();
        let mut old = 0;
        for i in 0..self.candidate_pairs.len() {
            let (a, b) = self.candidate_pairs[i];
            let key = ContactKey2d::new(a, b);
            while old < self.contacts.len() && self.contacts[old].key < key {
                old += 1;
            }
            let previous = if old < self.contacts.len() && self.contacts[old].key == key {
                old
            } else {
                usize::MAX
            };
            if distribute {
                self.previous_indices.push(previous);
            } else {
                let mut passage = None;
                if let Some(c) =
                    self.contact_for_pair(key, self.contacts.get(previous), filter, &mut passage)
                {
                    self.next_contacts.push(c);
                }
                if let Some((body, surface, trigger)) = passage {
                    self.latch(body, surface, Some(trigger));
                }
            }
        }
        if distribute {
            let mut pairs = core::mem::take(&mut self.candidate_pairs);
            let mut previous = core::mem::take(&mut self.previous_indices);
            let mut results = core::mem::take(&mut self.next_contacts);
            results.resize_with(pairs.len(), ContactRecord2d::default);
            let status = baryx_core::disjoint::for_each_dense_range(
                &mut pairs,
                &mut previous,
                &mut results,
                scheduler,
                |keys, indices, out| {
                    for ((&(a, b), &index), slot) in keys.iter().zip(indices.iter()).zip(out) {
                        if let Some(c) = self.contact_for_pair(
                            ContactKey2d::new(a, b),
                            self.contacts.get(index),
                            filter,
                            &mut None,
                        ) {
                            *slot = c;
                        } else {
                            slot.has_manifold = false;
                        }
                    }
                },
            );
            self.candidate_pairs = pairs;
            self.previous_indices = previous;
            self.next_contacts = results;
            status?;
            self.next_contacts.retain(|c| c.has_manifold);
        }

        // A later fixture in the same compound can establish a passage. Apply
        // that decision to earlier pairs as well, independent of shape order.
        if !self.passages.is_empty() {
            let passages = &self.passages;
            self.next_contacts.retain(|c| {
                c.is_sensor
                    || !(hooks::passing(passages, c.body_a, c.shape_b)
                        || hooks::passing(passages, c.body_b, c.shape_a))
            });
        }
        core::mem::swap(&mut self.contacts, &mut self.next_contacts);
        Ok(())
    }

    fn build_constraint_graph_and_states(&mut self, reuse: bool) -> Result<(), PhysicsError> {
        let scratch = &mut self.solver_scratch;
        scratch.reset_reaction_iterations(self.config.extra_solver_iterations as usize);
        scratch.reuse_joint_graph = reuse;
        scratch.need_sweep = self.one_way_count != 0;
        scratch.dynamic_awake_bodies.clear();
        scratch.awake_allow_fast_rot.clear();
        scratch.awake_states.clear();
        scratch.readonly_states.clear();
        scratch.readonly_states.push(BodyState2d::default()); // Index 0 = static dummy.
        scratch.target_angles.clear();

        scratch
            .body_to_encoded
            .resize(self.bodies.len(), STATIC_DUMMY_ENCODED);

        for &idx in &self.active {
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
                        signed_angle: 0.,
                    });
                    scratch.body_to_encoded[idx] = encode_readonly_state(ro_idx);
                }
                BodyType::Dynamic => {
                    if b.awake {
                        let is_bullet = slot.flags() & body_flags::IS_BULLET != 0;
                        scratch.need_sweep |= is_bullet;
                        let awake_idx = scratch.awake_states.len() as u32;
                        scratch.dynamic_awake_bodies.push(idx as u32);
                        scratch.awake_allow_fast_rot.push(is_bullet);
                        scratch.awake_states.push(BodyState2d {
                            lin_vel: b.lin_vel,
                            ang_vel: b.ang_vel,
                            delta_pos: Vec2::ZERO,
                            delta_rot: Rot2::IDENTITY,
                            signed_angle: 0.,
                        });
                        scratch.body_to_encoded[idx] = encode_dynamic_state(awake_idx);
                    } else {
                        scratch.body_to_encoded[idx] = STATIC_DUMMY_ENCODED;
                    }
                }
            }
        }

        for target in &self.targets {
            let index = target.id.index as usize;
            let encoded = scratch.body_to_encoded[index];
            if encoded != STATIC_DUMMY_ENCODED && !is_dynamic_state(encoded) {
                scratch.target_angles.push((
                    decode_state_index(encoded),
                    target.angle(self.bodies[index].transform.q),
                ));
            }
        }

        if reuse {
            return Ok(());
        }
        // Populate 32-color `ConstraintGraph` in canonical contact/joint index order.
        self.graph.clear_for_awake_set(self.active.len());
        self.graph.try_ensure_body_capacity(self.active.len())?;

        for (ci, c) in self.contacts.iter().enumerate() {
            if c.is_sensor || !c.has_manifold || c.manifold.point_count == 0 {
                continue;
            }
            let ba = c.body_a.index as usize;
            let bb = c.body_b.index as usize;
            if self.bodies[ba].quarantined || self.bodies[bb].quarantined {
                continue;
            }
            let da = is_dynamic_state(scratch.body_to_encoded[ba]);
            let db = is_dynamic_state(scratch.body_to_encoded[bb]);
            match (da, db) {
                (true, true) => {
                    self.graph
                        .try_add_contact(ci as u32, &[self.dense[ba], self.dense[bb]])?;
                }
                (true, false) => {
                    self.graph.try_add_contact(ci as u32, &[self.dense[ba]])?;
                }
                (false, true) => {
                    self.graph.try_add_contact(ci as u32, &[self.dense[bb]])?;
                }
                (false, false) => {}
            }
        }

        for &ji in &self.active_joints {
            let j = &self.joints[ji];
            if !j.alive || matches!(j.desc.kind, JointKind2d::Filter) {
                continue;
            }
            let ba = j.desc.body_a.index as usize;
            let bb = j.desc.body_b.index as usize;
            if self.bodies[ba].quarantined || self.bodies[bb].quarantined {
                continue;
            }
            let da = is_dynamic_state(scratch.body_to_encoded[ba]);
            let db = is_dynamic_state(scratch.body_to_encoded[bb]);
            match (da, db) {
                (true, true) => {
                    self.graph
                        .try_add_joint(ji as u32, &[self.dense[ba], self.dense[bb]])?;
                }
                (true, false) => {
                    self.graph.try_add_joint(ji as u32, &[self.dense[ba]])?;
                }
                (false, true) => {
                    self.graph.try_add_joint(ji as u32, &[self.dense[bb]])?;
                }
                (false, false) => {}
            }
        }
        Ok(())
    }

    /// Commit solver motion, then resolve sleep and contact transitions.
    fn finalize_step(
        &mut self,
        tick: u64,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks2d>,
        mut positions: Option<WorldPositions<'_>>,
    ) -> Result<(), PhysicsError> {
        let lin_thresh = self.config.sleep_linear_threshold;
        let ang_thresh = self.config.sleep_angular_threshold;
        let inv_dt = 1.0 / dt;
        let resting = |b: &BodyData2d, delta_pos: Vec2, delta_rot: Rot2| {
            let max_vel = b.lin_vel.length() + abs_f32(b.ang_vel) * b.max_extent;
            let rot_chord =
                baryx_foundation::math::sqrt_f32(max_f32(0.0, 2.0 * (1.0 - delta_rot.cos)));
            let max_delta = delta_pos.length() + rot_chord * b.max_extent;
            let sleep_vel = max_f32(max_vel, 0.5 * inv_dt * max_delta);
            sleep_vel <= lin_thresh && abs_f32(b.ang_vel) <= ang_thresh
        };

        self.resolve_sweeps(dt, filter, hooks)?;
        if let Some(world) = &mut positions {
            world.previous.resize(world.positions.len(), DVec2::ZERO);
            for &i in self.active.iter().chain(&self.changed_statics) {
                world.previous[i] = world.positions[i];
            }
        }
        if self.config.enable_sleeping {
            self.classify_sleep();
        }
        let mut any_eligible = false;
        // 1. Write back awake dynamic transforms and velocities,
        // clear forces, check output quarantine, and update rest timers.
        for slot_i in 0..self.solver_scratch.dynamic_awake_bodies.len() {
            let body_idx = self.solver_scratch.dynamic_awake_bodies[slot_i];
            let idx = body_idx as usize;
            let st = self.solver_scratch.awake_states[slot_i];
            let slot = self.body_slots.get(idx).copied().unwrap_or_default();

            let delta_pos = st.delta_pos;
            let delta_rot = st.delta_rot;
            let next_v = st.lin_vel.flush_subnormal();
            let next_w = flush_subnormal_f32(st.ang_vel);
            let b = &mut self.bodies[idx];
            b.prev_transform = b.transform;
            if !next_v.is_finite()
                || !next_w.is_finite()
                || !commit_motion(
                    b,
                    delta_pos,
                    delta_rot,
                    positions
                        .as_mut()
                        .map(|world| (&mut world.positions[idx], world.origin)),
                )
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

            b.lin_vel = next_v;
            b.ang_vel = next_w;
            b.force = Vec2::ZERO;
            b.torque = 0.0;

            // CCD can wake a body after the discrete islands were built.
            let allow_sleep = self.config.enable_sleeping
                && self.dense[idx] != u32::MAX
                && (slot.flags() & body_flags::ENABLE_SLEEP) != 0;
            if allow_sleep && resting(b, delta_pos, delta_rot) && {
                let flags = self.sleep_flags[self.islands.island_root(self.dense[idx]) as usize];
                !flags.driven
                    && (flags.supported
                        || self.gravity == Vec2::ZERO
                        || b.gravity_scale == 0.
                        || b.inv_mass == 0.)
            } {
                b.sleep_time = min_f32(b.sleep_time + dt, f32::MAX);
                if b.sleep_time >= self.config.sleep_time_threshold {
                    // All eligibility bits were reset before the solve. Registering
                    // a member updates its flags without resetting its parent.
                    self.islands
                        .try_register_dynamic(self.dense[idx], true, true)?;
                    any_eligible = true;
                }
            } else {
                b.sleep_time = 0.0;
            }
        }

        // Advance kinematic transforms using the solver's exact substep trajectory (`readonly_states`)
        // and check finiteness / emit MovedBodies on movement or stationary teleport.
        let moving = if self.solver_scratch.readonly_states.len() > 1 {
            self.active.as_slice()
        } else {
            &[]
        };
        for &idx in moving.iter().chain(&self.changed_statics) {
            let Some(slot) = self.body_slots.get(idx).copied() else {
                continue;
            };
            if !slot.is_alive() || self.bodies[idx].quarantined {
                continue;
            }
            if slot.body_type() != BodyType::Dynamic || !self.bodies[idx].awake {
                self.bodies[idx].prev_transform = self.bodies[idx].transform;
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
            let b = &mut self.bodies[idx];
            if let Some(target) = prediction::target_for(&self.targets, idx) {
                b.transform = target.local;
                b.world_center = target.local.p;
                b.lin_vel = Vec2::ZERO;
                b.ang_vel = 0.;
                if let Some(world) = positions.as_mut() {
                    world.positions[idx] = target.world;
                }
            } else if !commit_motion(
                b,
                ro.delta_pos,
                ro.delta_rot,
                positions
                    .as_mut()
                    .map(|world| (&mut world.positions[idx], world.origin)),
            ) {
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
            if b.transform != b.prev_transform
                || b.teleported
                || positions
                    .as_ref()
                    .is_some_and(|world| world.positions[idx] != world.previous[idx])
            {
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

        // A non-finite solve may have contaminated the constraint caches as well as
        // its output velocities. Retire affected contacts before sleep and events.
        if !self.events.quarantined.is_empty() {
            self.joint_topology_len = None;
            let isolated = |id: BodyId| self.bodies[id.index as usize].quarantined;
            self.contacts
                .retain(|c| !isolated(c.body_a) && !isolated(c.body_b));
            for (ji, joint) in self.joints.iter_mut().enumerate() {
                if joint.alive && (isolated(joint.desc.body_a) || isolated(joint.desc.body_b)) {
                    if self.undo.recording {
                        self.undo.joints.push((ji, *joint));
                    }
                    joint.linear_impulse = Vec2::ZERO;
                    joint.angular_impulse = 0.0;
                    joint.motor_impulse = 0.0;
                    joint.limit_impulse = 0.0;
                    joint.spring_impulse = 0.0;
                }
            }
        }
        self.record_stage_digest(tick, DeterminismStage::PostIntegration, positions.as_ref());

        // The solve can promote speculative contacts. Joints and extension
        // dependencies are fixed for this trial, so only add new dynamic edges.
        let mut merged = false;
        for c in &mut self.contacts {
            if !c.touching && !c.is_sensor && c.total_normal_impulse > 0.0 {
                c.touching = true;
                if self.config.enable_sleeping {
                    let a = self.dense[c.body_a.index as usize];
                    let b = self.dense[c.body_b.index as usize];
                    let ra = self.islands.island_root(a);
                    let rb = self.islands.island_root(b);
                    if ra != u32::MAX && rb != u32::MAX && ra != rb {
                        self.islands.union_dynamic(a, b);
                        merged = true;
                    }
                }
            }
        }
        if self.config.enable_sleeping && !self.events.quarantined.is_empty() {
            // Removing a quarantined member can split a component.
            self.connect_active(true)?;
        } else if merged || any_eligible {
            self.finalize_islands(any_eligible, merged);
        }

        // 3. Emit `MovedBodies` (skipping quarantined bodies) and apply sleep transitions.
        for &body_idx in &self.solver_scratch.dynamic_awake_bodies {
            let idx = body_idx as usize;
            if self.bodies[idx].quarantined {
                continue;
            }
            let b = &mut self.bodies[idx];
            let fell_asleep = self.config.enable_sleeping
                && self.dense[idx] != u32::MAX
                && !self.islands.is_island_awake(self.dense[idx]);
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
            if fell_asleep {
                let root = b.island_root as usize;
                b.sleep_next = body_idx;
                if root != idx {
                    let next = self.bodies[root].sleep_next;
                    self.bodies[root].sleep_next = body_idx;
                    self.bodies[idx].sleep_next = next;
                }
                self.sleeping_bvh_dirty = true;
                self.joints_dirty = true;
            }
        }
        self.moved_bodies.sort_unstable_by_key(|r| r.body_id.raw());

        self.emit_step_events();
        self.changed_statics.clear();
        for &i in &self.active {
            self.dense[i] = u32::MAX;
            self.solver_scratch.body_to_encoded[i] = STATIC_DUMMY_ENCODED;
        }
        if self.sleeping_bvh_dirty || !self.events.quarantined.is_empty() {
            self.active.retain(|&i| self.bodies[i].awake);
        }
        if self.sleeping_bvh_dirty && self.active.is_empty() && self.sleeping_bvh.leaf_count() == 0
        {
            // A whole-world sleep can reuse the old awake tree's allocation.
            core::mem::swap(&mut self.sleeping_bvh, &mut self.awake_bvh);
        }
        if self.sleeping_bvh_dirty || self.sleeping_bvh.leaf_count() != 0 {
            self.park_contacts();
        }
        Ok(())
    }

    fn emit_step_events(&mut self) {
        // The scratch table holds the previous sorted frame after the narrowphase swap.
        // Walk both tables once, after promotion and quarantine are final.
        let mut previous = self.next_contacts.iter().peekable();
        for c in &self.contacts {
            while let Some(dropped) = previous.next_if(|old| old.key < c.key) {
                if dropped.touching {
                    emit_transition(&mut self.events, dropped, false);
                }
            }
            let _ = previous.next_if(|old| old.key == c.key);
            if c.touching != c.was_touching {
                emit_transition(&mut self.events, c, c.touching);
            }
            if c.is_sensor {
                continue;
            }
            let hit_threshold = if self.config.hit_event_speed_threshold > 0.0 {
                self.config.hit_event_speed_threshold
            } else {
                self.config.restitution_threshold
            };
            if c.enable_hit_events
                && c.max_approach_speed >= hit_threshold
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
        for dropped in previous {
            if dropped.touching {
                emit_transition(&mut self.events, dropped, false);
            }
        }
        self.events
            .finalize_with_pending(&mut self.pending_lifecycle_events);
    }

    fn record_stage_digest(
        &mut self,
        step_num: u64,
        stage: DeterminismStage,
        positions: Option<&WorldPositions<'_>>,
    ) {
        if !self.config.enable_determinism_log {
            return;
        }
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
                    let _ = h.push_vec2(c.manifold.normal);
                    for pt in c.manifold.points() {
                        h.push_u32(u32::from(pt.feature_id.0));
                        let _ = h.push_vec2(pt.local_anchor_a);
                        let _ = h.push_vec2(pt.local_anchor_b);
                        let _ = h.push_f32(pt.separation);
                    }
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
            // Recorded inside the solver before the first bias pass.
            DeterminismStage::PostWarmStart => return,
            DeterminismStage::PostIntegration => {
                for (idx, b) in self.bodies.iter().enumerate() {
                    if self.body_slots.get(idx).is_some_and(|slot| slot.is_alive()) {
                        h.push_u32(idx as u32);
                        if let Some(world) = positions {
                            let _ = h.push_dvec2(world.positions[idx]);
                        }
                        let _ = h.push_vec2(b.transform.p);
                        let _ = h.push_rot2(b.transform.q);
                        let _ = h.push_vec2(b.lin_vel);
                        let _ = h.push_f32(b.ang_vel);
                    }
                }
            }
            DeterminismStage::PostSleepAndEvents => {
                if let Some(world) = positions {
                    let _ = h.push_dvec2(world.origin);
                }
                let _ = self.hash_state(
                    &mut h,
                    DigestMode::ExactInternal,
                    positions.map(|world| &*world.positions),
                );
                digest::hash_events(&mut h, &self.events);
            }
        }
        self.last_log.record(step_num, stage, h.finalize());
    }
}

// Compute the body-origin displacement before adding it to a potentially large f32 position.
fn commit_motion(
    b: &mut BodyData2d,
    delta: Vec2,
    rotation: Rot2,
    world_position: Option<(&mut DVec2, DVec2)>,
) -> bool {
    let old_q = b.transform.q;
    let q = if rotation.cos != 1.0 || rotation.sin != 0.0 {
        (rotation * old_q).normalize()
    } else {
        old_q
    };
    let arm = q.rotate(b.local_center);
    let (p, center, update) = if let Some((position, origin)) = world_position {
        let displacement = delta + (old_q.rotate(b.local_center) - arm);
        let next = position.offset(displacement);
        let p = next.sub_to_f32(origin);
        let center = p + arm;
        (p, center, Some((position, next)))
    } else {
        let center = b.world_center + delta;
        (center - arm, center, None)
    };
    if !p.is_finite() || !center.is_finite() || !q.is_finite() {
        return false;
    }
    if let Some((position, next)) = update {
        *position = next;
    }
    b.transform = Transform2 {
        p: Vec2::new(canonicalize_zero_f32(p.x), canonicalize_zero_f32(p.y)),
        q,
    };
    b.world_center = center;
    true
}

fn emit_pending_end(pending: &mut PendingEndEvents, c: &ContactRecord2d) {
    if c.is_sensor {
        let (sens_s, vis_s, sens_b, vis_b) = if c.sensor_is_b {
            (c.shape_b, c.shape_a, c.body_b, c.body_a)
        } else {
            (c.shape_a, c.shape_b, c.body_a, c.body_b)
        };
        pending.push_sensor_exit(sens_s, vis_s, sens_b, vis_b);
    } else {
        pending.push_contact_end(c.shape_a, c.shape_b, c.body_a, c.body_b);
    }
}

fn emit_transition(events: &mut StepEvents, c: &ContactRecord2d, entered: bool) {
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
            entered,
        });
    } else {
        events.contacts.push(ContactEvent {
            shape_a: c.shape_a,
            shape_b: c.shape_b,
            body_a: c.body_a,
            body_b: c.body_b,
            kind: if entered {
                ContactEventKind::Begin
            } else {
                ContactEventKind::End
            },
        });
    }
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
            if max_motor_torque < 0.0
                || (enable_limit
                    && (lower_angle > upper_angle
                        || abs_f32(lower_angle) > core::f32::consts::PI
                        || abs_f32(upper_angle) > core::f32::consts::PI))
            {
                return Err(PhysicsError::InvalidParameter);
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
            if length < 0.0
                || min_length < 0.0
                || max_length < min_length
                || (min_length == max_length && min_length != length)
            {
                return Err(PhysicsError::InvalidParameter);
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
                return Err(PhysicsError::InvalidParameter);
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
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Wheel {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            enable_limit,
            lower_translation,
            upper_translation,
            motor_speed,
            max_motor_torque,
            spring_hertz,
            spring_damping_ratio,
            ..
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !local_axis_a.is_finite()
                || !lower_translation.is_finite()
                || !upper_translation.is_finite()
                || !motor_speed.is_finite()
                || !max_motor_torque.is_finite()
                || !spring_hertz.is_finite()
                || !spring_damping_ratio.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if local_axis_a.length_squared() < 1.0e-8
                || max_motor_torque < 0.0
                || spring_hertz < 0.0
                || spring_damping_ratio < 0.0
                || (enable_limit && lower_translation > upper_translation)
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Filter => {}
        JointKind2d::Mover {
            target_linear_velocity,
            max_force,
        } => {
            if !target_linear_velocity.is_finite() || !max_force.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if max_force.x < 0.0 || max_force.y < 0.0 {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Pogo {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            rest_length,
            spring_hertz,
            spring_damping_ratio,
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !local_axis_a.is_finite()
                || !rest_length.is_finite()
                || !spring_hertz.is_finite()
                || !spring_damping_ratio.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if local_axis_a.length_squared() < 1.0e-8
                || rest_length < 0.0
                || spring_hertz < 0.0
                || spring_damping_ratio < 0.0
            {
                return Err(PhysicsError::InvalidParameter);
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
#[derive(Debug)]
pub struct World2dF64 {
    origin: DVec2,
    world_positions: Vec<DVec2>,
    previous: Vec<DVec2>,
    moves: Vec<BodyMoveRecord2d<WorldTransform2F64>>,
    inner: World2d,
}

#[cfg(feature = "f64-world")]
impl Clone for World2dF64 {
    fn clone(&self) -> Self {
        let mut world_positions = self.world_positions.clone();
        if self.inner.pull_step.is_active() {
            for &(i, v) in self.inner.undo.positions.iter().rev() {
                world_positions[i] = v;
            }
        }
        Self {
            origin: self.origin,
            world_positions,
            previous: self.previous.clone(),
            moves: self.moves.clone(),
            inner: self.inner.clone(),
        }
    }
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
            previous: Vec::new(),
            moves: Vec::new(),
            inner: World2d::new(),
        }
    }

    /// Creates a hybrid 2D world anchored at `origin: DVec2` (e.g. `100_000_000.0` m).
    pub fn try_with_origin(
        origin: DVec2,
        gravity: Vec2,
        config: SolverConfig,
    ) -> Result<Self, PhysicsError> {
        if !origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(Self {
            origin,
            world_positions: Vec::new(),
            previous: Vec::new(),
            moves: Vec::new(),
            inner: World2d::try_with_config(gravity, config)?,
        })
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

    /// Current solver configuration.
    pub const fn config(&self) -> &SolverConfig {
        self.inner.config()
    }

    /// Validates and replaces the local solver configuration atomically.
    pub fn set_config(&mut self, config: SolverConfig) -> Result<(), PhysicsError> {
        self.inner.set_config(config)
    }

    /// Canonically ordered events from the last completed step.
    pub fn events(&self) -> &StepEvents {
        self.inner.events()
    }

    /// Creates a body using an `f64` world position, storing the authoritative `DVec2` and
    /// converting to local `f32` relative to [`Self::origin`].
    pub fn create_body_f64(
        &mut self,
        world_pos: DVec2,
        mut desc: BodyDesc2d,
    ) -> Result<BodyId, PhysicsError> {
        self.inner.reject_if_stepping()?;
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
    pub fn create_joint(
        &mut self,
        desc: impl Into<BreakableJointDesc2d>,
    ) -> Result<JointId, PhysicsError> {
        self.inner.create_joint(desc)
    }

    /// Destroys a previously created joint.
    #[inline]
    pub fn destroy_joint(&mut self, joint_id: JointId) -> Result<(), PhysicsError> {
        self.inner.destroy_joint(joint_id)
    }

    /// Updates shape friction, restitution, rolling resistance, and conveyor tangent speed in place
    /// without retiring existing contacts.
    #[inline]
    pub fn set_shape_material(
        &mut self,
        id: ShapeId,
        friction: f32,
        restitution: f32,
        rolling_resistance: f32,
        tangent_speed: f32,
    ) -> Result<(), PhysicsError> {
        self.inner
            .set_shape_material(id, friction, restitution, rolling_resistance, tangent_speed)
    }

    /// Toggles endpoint collision suppression on a live joint without destroying it.
    #[inline]
    pub fn set_joint_collide_connected(
        &mut self,
        id: JointId,
        collide_connected: bool,
    ) -> Result<(), PhysicsError> {
        self.inner
            .set_joint_collide_connected(id, collide_connected)
    }

    /// Updates per-shape friction and restitution [`baryx_core::CoefficientCombineRule`]s in place.
    #[inline]
    pub fn set_shape_combine_rules(
        &mut self,
        id: ShapeId,
        friction_rule: baryx_core::CoefficientCombineRule,
        restitution_rule: baryx_core::CoefficientCombineRule,
    ) -> Result<(), PhysicsError> {
        self.inner
            .set_shape_combine_rules(id, friction_rule, restitution_rule)
    }

    /// Installs or clears a world-level custom friction combiner callback.
    #[inline]
    pub fn set_friction_combiner(&mut self, combiner: Option<MaterialCombinerFn>) {
        self.inner.set_friction_combiner(combiner);
    }

    /// Installs or clears a world-level custom restitution combiner callback.
    #[inline]
    pub fn set_restitution_combiner(&mut self, combiner: Option<MaterialCombinerFn>) {
        self.inner.set_restitution_combiner(combiner);
    }

    /// Configures or clears a unified [`crate::joint::JointSpring2d`] on a live `Revolute`,
    /// `Prismatic`, or `Distance` joint.
    #[inline]
    pub fn set_joint_spring(
        &mut self,
        id: JointId,
        spring: Option<crate::joint::JointSpring2d>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_spring(id, spring)
    }

    /// Updates the target angle/translation/length of an active [`crate::joint::JointSpring2d`].
    #[inline]
    pub fn set_joint_spring_target(
        &mut self,
        id: JointId,
        target: f32,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_spring_target(id, target)
    }

    /// Updates the maximum effort cap of an active [`crate::joint::JointSpring2d`].
    #[inline]
    pub fn set_joint_spring_limits(
        &mut self,
        id: JointId,
        max_effort: Option<f32>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_spring_limits(id, max_effort)
    }

    /// Sets or clears a hinge, slider, or wheel motor.
    #[inline]
    pub fn set_joint_drive(
        &mut self,
        id: JointId,
        drive: Option<JointDrive2d>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_drive(id, drive)
    }

    /// Updates distance bounds or optional hinge, slider, or wheel limits.
    #[inline]
    pub fn set_joint_limits(
        &mut self,
        id: JointId,
        limits: Option<(f32, f32)>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_limits(id, limits)
    }

    /// Updates frequency in Hz and dimensionless damping ratio of a live joint.
    #[inline]
    pub fn set_joint_softness(
        &mut self,
        id: JointId,
        hertz: f32,
        damping_ratio: f32,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_softness(id, hertz, damping_ratio)
    }

    /// Teleports `body_id` to an authoritative `f64` world transform.
    pub fn set_body_transform_f64(
        &mut self,
        body_id: BodyId,
        transform: WorldTransform2F64,
    ) -> Result<(), PhysicsError> {
        self.sync_body_transform_f64(body_id, transform, true)
    }

    /// Apply an authoritative pose, preserving contact history on ordinary motion.
    pub fn sync_body_transform_f64(
        &mut self,
        body_id: BodyId,
        transform: WorldTransform2F64,
        teleported: bool,
    ) -> Result<(), PhysicsError> {
        self.inner.reject_if_stepping()?;
        if !transform.p.is_finite() || !transform.q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let local_tf = Transform2 {
            p: transform.p.sub_to_f32(self.origin),
            q: transform.q,
        };
        self.inner
            .sync_body_transform(body_id, local_tf, teleported)?;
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

    /// Advances the floating origin by a relative displacement. Local positions
    /// move by the opposite delta. Absolute world positions remain unchanged.
    /// Use [Self::set_origin] for an absolute destination.
    pub fn shift_origin(&mut self, delta: DVec2) -> Result<(), PhysicsError> {
        self.set_origin(self.origin + delta)
    }

    /// Rebase to an absolute origin, rebuilding local coordinates from the
    /// authoritative double-precision positions without accumulating drift.
    pub fn set_origin(&mut self, new_origin: DVec2) -> Result<(), PhysicsError> {
        self.inner.reject_if_stepping()?;
        if !new_origin.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        for idx in 0..self.inner.bodies.len() {
            if self.inner.body_slots.get(idx).is_some_and(|s| s.is_alive())
                && !self.inner.bodies[idx].quarantined
            {
                let wp = self.world_positions[idx];
                let local_p = wp.sub_to_f32(new_origin);
                let b = &self.inner.bodies[idx];
                if !local_p.is_finite()
                    || !(local_p + (b.prev_transform.p - b.transform.p)).is_finite()
                    || !(local_p + b.transform.q.rotate(b.local_center)).is_finite()
                {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        let delta = new_origin.sub_to_f32(self.origin);
        if !delta.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self
            .inner
            .targets
            .iter()
            .any(|t| !t.world.sub_to_f32(new_origin).is_finite())
        {
            return Err(PhysicsError::NonFinite);
        }
        self.inner.rebase_publications(delta, |i, m| {
            if let Some(record) = self.moves.get(i) {
                (
                    record.prev_transform.p.sub_to_f32(new_origin),
                    record.transform.p.sub_to_f32(new_origin),
                )
            } else {
                (m.prev_transform.p - delta, m.transform.p - delta)
            }
        })?;
        for t in &mut self.inner.targets {
            t.local.p = t.world.sub_to_f32(new_origin);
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
        self.inner.sleeping_bvh_dirty = true;
        self.inner.awake_bvh_dirty = true;
        self.inner.sync_queries();
        Ok(())
    }

    /// Rebuilds dirty query BVHs before calling [`Self::cast_ray_f64`].
    #[inline]
    pub fn sync_queries(&mut self) {
        self.inner.sync_queries();
    }

    /// Raycast relative to each authoritative fixture position using conservative `f64`-slab
    /// BVH traversal with dynamic `limit` tightening (`M4-P0-5`, `M4-P1-7`).
    pub fn cast_ray_f64(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f32,
        filter: impl Into<QueryFilter2d>,
    ) -> Option<WorldRayHit2dF64> {
        self.cast_ray_f64_impl::<true>(
            world_origin,
            dir,
            f64::from(max_t),
            filter.into(),
            |_, _| true,
        )
    }

    /// Raycast relative to each authoritative fixture position with a read-only predicate
    /// and `f64` maximum distance.
    pub fn cast_ray_f64_with_predicate<P>(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: impl Into<QueryFilter2d>,
        predicate: P,
    ) -> Option<WorldRayHit2dF64>
    where
        P: FnMut(ShapeId, BodyId) -> bool,
    {
        self.cast_ray_f64_impl::<false>(world_origin, dir, max_t, filter.into(), predicate)
    }

    fn cast_ray_f64_impl<const CLOSEST: bool>(
        &self,
        world_origin: DVec2,
        dir: Vec2,
        max_t: f64,
        filter: QueryFilter2d,
        mut predicate: impl FnMut(ShapeId, BodyId) -> bool,
    ) -> Option<WorldRayHit2dF64> {
        if !world_origin.is_finite()
            || !dir.is_finite()
            || (dir.x == 0.0 && dir.y == 0.0)
            || !max_t.is_finite()
            || max_t < 0.0
        {
            return None;
        }
        let direction = RayDirection2d::new(dir);
        let mut best: Option<WorldRayHit2dF64> = None;
        let dx = f64::from(dir.x);
        let dy = f64::from(dir.y);
        let mut limit = max_t;
        let mut test = |i: u32, cur_limit: f64| -> Option<f64> {
            let s = &self.inner.shapes[i as usize];
            if !s.alive || !filter.accepts(&self.inner, i, s) {
                return None;
            }
            let bi = s.body_id.index as usize;
            let b = &self.inner.bodies[bi];
            if b.quarantined {
                return None;
            }
            let generation = self.inner.shape_ids.generation_of(i)?;
            let shape_id = ShapeId::from_raw(i, generation);
            if !predicate(shape_id, s.body_id) {
                return None;
            }
            let tf = Transform2 {
                p: Vec2::ZERO,
                q: b.transform.q * s.local_transform.q,
            };
            let pos = self.world_positions[bi].offset(b.transform.q.rotate(s.local_transform.p));
            let x = world_origin.x - pos.x;
            let y = world_origin.y - pos.y;
            let bounds = s.shape.compute_aabb(tf);
            let mut base = 0_f64;
            for (o, d, lo, hi) in [
                (x, dx, bounds.min.x, bounds.max.x),
                (y, dy, bounds.min.y, bounds.max.y),
            ] {
                if d != 0. {
                    let near = if d > 0. { lo } else { hi };
                    let t = (f64::from(near) - o) / d - 1. / d.abs();
                    if t > base {
                        base = t
                    }
                }
            }
            if base > cur_limit {
                return None;
            }
            let origin = Vec2::new((x + dx * base) as f32, (y + dy * base) as f32);
            let local_max_t = baryx_foundation::math::narrow_up_f32(cur_limit - base);
            let hit = direction.cast(&s.shape, tf, origin, local_max_t)?;
            let t = base + f64::from(hit.t);
            if t > cur_limit
                || (t == cur_limit && best.is_some_and(|old| old.shape_id.raw() <= shape_id.raw()))
            {
                return None;
            }
            if best.is_none_or(|old| (t, shape_id.raw()) < (old.t, old.shape_id.raw())) {
                best = Some(WorldRayHit2dF64 {
                    started_inside: base == 0. && point_in_shape_2d(&s.shape, tf, origin),
                    t,
                    point: DVec2::new(world_origin.x + dx * t, world_origin.y + dy * t),
                    normal: hit.normal,
                    shape_id,
                    body_id: s.body_id,
                    user_data: s.user_data,
                });
            }
            Some(t)
        };
        let local_origin = DVec2::new(
            world_origin.x - self.origin.x,
            world_origin.y - self.origin.y,
        );
        if self.inner.static_bvh_dirty
            || self.inner.sleeping_bvh_dirty
            || self.inner.awake_bvh_dirty
            || !local_origin.is_finite()
        {
            for i in 0..self.inner.shapes.len() {
                if let Some(t) = test(i as u32, limit)
                    && t < limit
                {
                    limit = t;
                }
            }
        } else {
            let rel_pad = 8.0 * f64::from(f32::EPSILON);
            for tree in [
                &self.inner.static_bvh,
                &self.inner.sleeping_bvh,
                &self.inner.awake_bvh,
            ] {
                let mut tree_limit = limit;
                tree.cast_ray_slab(
                    local_origin,
                    dir,
                    limit,
                    rel_pad,
                    filter.collision,
                    |leaf, _, cur_limit| {
                        let t = test(leaf.leaf_id, cur_limit)?;
                        if t < tree_limit {
                            tree_limit = t;
                        }
                        Some(t)
                    },
                );
                if CLOSEST && tree_limit < limit {
                    limit = tree_limit;
                }
            }
        }
        best
    }

    /// Captures a rollback snapshot of this `World2dF64` in-place.
    /// While a pull-model step is in progress, captures the exact committed pre-step state.
    pub fn capture_snapshot(&self, dst: &mut World2dF64Snapshot) {
        dst.origin = self.origin;
        dst.world_positions.clear();
        dst.world_positions.extend_from_slice(&self.world_positions);
        if self.inner.pull_step.is_active() {
            for &(i, v) in self.inner.undo.positions.iter().rev() {
                dst.world_positions[i] = v;
            }
        }
        self.inner.capture_snapshot(&mut dst.inner);
    }

    /// Run a fallible synchronization batch, including steps or keyframe restores.
    /// On error restore the prior publication as well as the simulation and extensions.
    /// A failed rollback takes precedence over the original error.
    pub fn try_sync_transaction<T, E: From<PhysicsError>>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        self.inner.reject_if_stepping()?;
        let mut before = World2dF64Snapshot::default();
        self.capture_snapshot(&mut before);
        let moves = self.moves.clone();
        let publication = self.inner.sync_publication();
        let result = run(self);
        if result.is_err() {
            self.restore_snapshot(&before)?;
            self.inner.restore_publication(publication, &before.inner);
            self.moves = moves;
        }
        result
    }

    /// Restores this `World2dF64` bit-for-bit from `snapshot`.
    /// Restore authoritative positions only after successful extension decoding.
    pub fn restore_snapshot(&mut self, snapshot: &World2dF64Snapshot) -> Result<(), PhysicsError> {
        self.restore_state(snapshot)?;
        self.previous.clear();
        self.moves.clear();
        self.inner.finish_snapshot_restore();
        Ok(())
    }

    fn restore_state(&mut self, snapshot: &World2dF64Snapshot) -> Result<(), PhysicsError> {
        self.inner.restore_state(&snapshot.inner)?;
        self.origin = snapshot.origin;
        self.world_positions.clear();
        self.world_positions
            .extend_from_slice(&snapshot.world_positions);
        Ok(())
    }

    /// Advances the hybrid-precision 2D world by `dt` and updates authoritative `DVec2` positions.
    pub fn step(&mut self, dt: f32, scheduler: &dyn TaskScheduler) -> Result<(), PhysicsError> {
        self.step_hybrid(dt, scheduler, None, None)
    }
    /// Published moves in absolute world coordinates, independent of the floating origin.
    pub fn moved_bodies_f64(&self) -> &[BodyMoveRecord2d<WorldTransform2F64>] {
        &self.moves
    }
    pub(super) fn publish_moves_f64(&mut self) {
        self.moves.clear();
        self.moves.extend(self.inner.moved_bodies().iter().map(|m| {
            let i = m.body_id.index as usize;
            BodyMoveRecord2d {
                body_id: m.body_id,
                user_data: m.user_data,
                prev_transform: WorldTransform2F64 {
                    p: self.previous[i],
                    q: m.prev_transform.q,
                },
                transform: WorldTransform2F64 {
                    p: self.world_positions[i],
                    q: m.transform.q,
                },
                linear_velocity: m.linear_velocity,
                angular_velocity: m.angular_velocity,
                fell_asleep: m.fell_asleep,
                teleported: m.teleported,
            }
        }));
    }

    fn step_hybrid(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: Option<&dyn PureParallelContactFilter>,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<(), PhysicsError> {
        self.inner.step_internal(
            dt,
            scheduler,
            filter,
            hooks,
            Some(WorldPositions {
                origin: self.origin,
                positions: &mut self.world_positions,
                previous: &mut self.previous,
            }),
        )?;
        self.publish_moves_f64();
        Ok(())
    }

    /// Read-only access to the underlying `f32` local world.
    #[inline(always)]
    pub fn inner(&self) -> &World2d {
        &self.inner
    }

    /// Enable optional wall time sampling using a monotonic nanosecond clock.
    #[inline]
    pub fn set_profile_clock(&mut self, clock: Option<fn() -> u64>) {
        self.inner.set_profile_clock(clock);
    }

    /// Diagnostics from the last step. Timing is disabled by default.
    #[inline(always)]
    pub fn step_profile(&self) -> &StepProfile2d {
        self.inner.step_profile()
    }

    /// Live entity, constraint, island, and broadphase statistics.
    #[inline]
    pub fn stats(&self) -> WorldStats2d {
        self.inner.stats()
    }
}

#[cfg(test)]
#[test]
fn diagnostic_stage_hashes_are_opt_in() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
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
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let mut desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
    desc.user_data = 42;
    let original = world.create_body(desc).unwrap();
    let mut snap = World2dSnapshot::default();
    world.capture_snapshot(&mut snap);
    world.destroy_body(original).unwrap();
    desc.user_data = 77;
    assert_eq!(world.create_body(desc).unwrap().index, original.index);
    world.restore_snapshot(&snap).unwrap();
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

#[cfg(test)]
#[test]
fn reused_contact_lanes_clear_old_points_and_rolling_impulses() {
    use baryx_core::scheduler::InlineScheduler;
    use baryx_geom2d::{Box2d, Circle2d};
    let dt = 1. / 60.;
    let mut w = World2d::try_with_config(-Vec2::Y * 10., SolverConfig::default()).unwrap();
    let ground = w
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    let rect = |x| ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(x, 0.5)).unwrap()));
    w.attach_shape(ground, rect(5.)).unwrap();
    let a = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0., 0.49)))
        .unwrap();
    let shape = w.attach_shape(a, rect(0.5)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(3., 0.49)))
        .unwrap();
    let other = w.attach_shape(b, rect(0.5)).unwrap();
    w.step(dt, &InlineScheduler).unwrap();
    assert_eq!(w.contacts[0].manifold.point_count, 2);
    assert_eq!(
        w.solver_scratch
            .batches_by_color
            .iter()
            .flatten()
            .next()
            .unwrap()
            .lane_count,
        2
    );
    // Force the full rolling kernel through a second independent lane.
    let mut mixed = w.clone();
    mixed.shapes[other.index as usize].rolling_resistance = 0.3;
    for old in [0., 0.125, 0.] {
        for world in [&mut w, &mut mixed] {
            world.contacts[0].manifold.rolling_impulse = old;
            world.step(dt, &InlineScheduler).unwrap();
            assert_eq!(world.contacts[0].manifold.rolling_impulse.to_bits(), 0);
        }
        let bits = |world: &World2d| {
            let (v, r) = world.body_velocity(a).unwrap();
            let tf = world.body_transform(a).unwrap();
            [v.x, v.y, r, tf.p.x, tf.p.y, tf.q.cos, tf.q.sin].map(f32::to_bits)
        };
        assert_eq!(bits(&w), bits(&mixed));
    }
    w.replace_shape(
        shape,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    let mut fresh = w.clone();
    fresh.solver_scratch = ScratchSolver2d::default();
    for world in [&mut w, &mut fresh] {
        world.step(dt, &InlineScheduler).unwrap();
        assert_eq!(world.contacts[0].manifold.point_count, 1);
    }
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        fresh.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
}
