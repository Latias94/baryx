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
    CustomConstraintRegistry2d, DecodedConstraint2d, MAX_USER_CONSTRAINT_ROWS_2D, UserConstraint2d,
    UserConstraintCodec2d, UserConstraintId, solve_tgs_row,
};
mod diff;
pub use diff::*;
mod forces;
pub use forces::*;
mod hooks;
mod inspect;
mod lifecycle;
pub use inspect::*;
mod host;
mod ingestion;
pub use host::JointWarmStart2d;
pub use host::{ContactImpulse2d, JointDrive2d};
mod prediction;
use prediction::KinematicTarget;
mod pull_step;
pub use pull_step::{WorldStep2d, WorldStepExecutor2d};
#[cfg(feature = "f64-world")]
pub use pull_step::{WorldStep2dF64, WorldStepExecutor2dF64};
mod query;
mod reconcile;
pub use baryx_core::{BodyChangeFlags, ReconcileOutcome, ReconcilePolicy};
mod trial;
mod welding;
use hooks::Passage;
pub use hooks::*;
pub use query::*;
mod digest;
#[cfg(test)]
mod tests;

mod bodies;
mod contacts;
#[cfg(test)]
mod core_tests;
mod finalize;
mod islands;
mod solve_groups;
mod start_asleep;
pub(crate) use solve_groups::SolveGroups2d;
mod joints;
mod precision;
mod raycast;
mod rollback;
mod shapes;
mod step;
mod storage;
pub(crate) use storage::BodyStore;

pub use precision::WorldPos2;
/// Simulation with single-precision positions.
pub type World2d = World2dCore<Vec2>;
/// Simulation with authoritative double-precision positions.
#[cfg(feature = "f64-world")]
pub type World2dF64 = World2dCore<DVec2>;
/// Reusable snapshot of the single-precision world.
pub type World2dSnapshot = World2dCoreSnapshot<Vec2>;
/// Reusable snapshot of the double-precision world.
#[cfg(feature = "f64-world")]
pub type World2dF64Snapshot = World2dCoreSnapshot<DVec2>;
#[cfg(feature = "f64-world")]
pub use raycast::WorldRayHit2dF64;
pub use raycast::{CastControl2d, WorldRayHit2d};
pub use rollback::{
    CoreCheckpoint2d, SyncTransactionScratch2d, World2dCoreCheckpoint, World2dCoreSnapshot,
};
#[cfg(feature = "f64-world")]
pub use rollback::{CoreCheckpoint2dF64, SyncTransactionScratch2dF64, World2dF64CoreCheckpoint};

use finalize::{commit_motion, emit_pending_end};
use joints::validate_joint_kind;

use alloc::{boxed::Box, sync::Arc, vec::Vec};

use baryx_core::disjoint::{
    STATIC_DUMMY_ENCODED, decode_state_index, encode_dynamic_state, encode_readonly_state,
    is_dynamic_state,
};
use baryx_core::events::{
    AllowAllContactFilter, ContactEvent, ContactEventKind, PendingEndEvents,
    PureParallelContactFilter, QuarantineEvent, SensorEvent, StepEvents,
};
use baryx_core::graph::ConstraintGraph;
use baryx_core::rollback::{DigestMode, RollbackSnapshot};
use baryx_core::scheduler::TaskScheduler;
use islands::ActiveIslands;

use baryx_core::solver_sets::{BodySlot, BodyType, SolverConfig, body_flags};
use baryx_foundation::bvh::{
    Bvh4BuildScratch2d, Bvh4Leaf2d, Bvh4Tree2d, CollisionFilter, DynamicBvh4_2d, DynamicProxyId,
    Ray2d, VisitControl,
};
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
#[cfg(test)]
use baryx_geom2d::collide_shapes_2d;
use baryx_geom2d::{
    Shape2d, ValidatedShape2d, collide_validated_shapes_2d, point_in_shape_2d,
    query::RayDirection2d,
};

use contacts::ShapeProxy;
#[cfg(test)]
use tests::TestPool as IdPool;

#[cfg(feature = "f64-world")]
use baryx_foundation::math::WorldTransform2F64;

use crate::body::{
    BodyBatchItem2d, BodyData2d, BodyDesc2d, BodyMoveRecord2d, BodyState2d, LockedAxes2d,
    ShapeDesc2d, ShapeRecord2d,
};
use crate::contact::{ContactKey2d, ContactRecord2d};
use crate::joint::{JointDesc2d, JointKind2d, JointRecord2d};
use crate::solver::ScratchSolver2d;

pub use baryx_core::MaterialCombiner as MaterialCombiner2d;

/// Owns the bodies, shapes and contacts of a simulation in position precision P.
///
/// Keep body handles between ticks. Apply edits, advance by a fixed duration
/// with [Self::step] or a host scheduler via [Self::step_with_scheduler], then read
/// [Self::events] before the next tick. Spatial queries also see edits
/// before stepping. The `f64-world` feature adds a separate `World2dF64`.
///
/// ```rust
/// use baryx_2d::prelude::*;
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World2d::new();
/// let body = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y))?;
/// world.step(1.0 / 60.0)?;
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
pub struct World2dCore<Pos: WorldPos2 = Vec2> {
    origin: Pos,

    moves: Vec<BodyMoveRecord2d<Pos::Transform>>,
    move_errors: Vec<[DVec2; 2]>,
    empty_roots: Box<reconcile::EmptyRoots<Pos>>,
    reconcile_checkpoint: Option<Box<rollback::CoreCheckpoint2d<Pos>>>,
    custom: custom::Custom2d,
    friction_combiner: Option<MaterialCombiner2d>,
    restitution_combiner: Option<MaterialCombiner2d>,
    step_session: baryx_core::scheduler::StepSession,
    step_index: u64,
    prev_substep_h: f32,
    gravity: Vec2,
    config: SolverConfig,
    limits: Option<(usize, usize, usize)>,
    /// Tier-0 CoW structural directory (mutated only on create/destroy/attach/detach).
    user_pool: baryx_foundation::cow::CowPagePool<u64, 512>,
    slot_pool: baryx_foundation::cow::CowPagePool<BodySlot, 256>,
    body_slots: PagedCowVec<BodySlot, 256>,
    body_user_data: PagedCowVec<u64, 512>,
    ignored: baryx_core::IgnoredPairs,
    body_ids: IdPool,
    shape_ids: IdPool,
    joint_ids: IdPool,
    /// Dense awake rows and shared cold sets.
    bodies: Box<BodyStore<Pos>>,
    targets: Vec<KinematicTarget>,
    // Geometry and descriptors change only at topology boundaries. AABB caches
    // are rebuilt on restore and never participate in a snapshot digest.
    shape_revision: Arc<()>,
    rank_cache: digest::ShapeOrderIndex,
    compounds: Arc<compound::Bindings>,
    shapes: Vec<ShapeRecord2d>,
    joints: storage::SharedRows<JointRecord2d>,
    active: Vec<usize>,
    pending_sleep: Vec<BodyId>,
    unstepped_start_asleep: start_asleep::Pending,
    sleeping_contacts: storage::SharedRows<ContactRecord2d>,
    sleeping_totals: (usize, usize),
    pending_contact_wake: bool,
    changed_statics: Vec<usize>,
    contacts: Vec<ContactRecord2d>,
    passages: Vec<Passage>,
    latches: Vec<hooks::ContactLatch>,
    pending_lifecycle_events: PendingEndEvents,
    // Graph and topology reuse are transient and invalidated on restore.
    removals: lifecycle::RemovalIndex,
    graph: ConstraintGraph,
    joint_topology_len: Option<usize>,
    trial: Option<Box<trial::StepTrial>>,
    undo: trial::Undo,
    islands: ActiveIslands,
    sleep_flags: Vec<SleepFlags>,
    sweep_hits: Vec<ccd::ImpactOrder>,
    sweep_bvh: Box<Bvh4Tree2d>,
    recasts: Box<ccd::RecastScratch>,
    ccd_contacts: Vec<ContactRecord2d>,
    wind_shapes: Vec<ShapeId>,
    slides: Vec<ccd::Slide>,
    sweep_segments: Vec<ccd::Segment>,
    blocked_slots: Vec<usize>,
    sweep_sensor_hits: Vec<ccd::SensorSweepHit>,
    final_solid_time: Vec<f32>,
    one_way_count: usize,
    epoch: u64,
    epoch_kind: QueryEpoch2d,
    /// Published immediately on edits. Dirty flags track simulation bookkeeping.
    static_leaves: Vec<Option<query::StaticQueryLeaf2d>>,
    static_bvh: Box<DynamicBvh4_2d>,
    awake_bvh: Box<DynamicBvh4_2d>,
    sleeping_bvh: Box<DynamicBvh4_2d>,
    sleeping_bvh_dirty: bool,
    dense: Vec<u32>,
    active_joints: Vec<usize>,
    excluded_joints: Vec<(u32, u32)>,
    joints_dirty: bool,
    wake_queue: Vec<usize>,
    static_bvh_dirty: bool,
    awake_bvh_dirty: bool,
    has_unplaced_awake_proxies: bool,
    /// Pre-allocated scratch buffers keeping `step()` allocation-free in steady state.
    sweep_leaves: Vec<Bvh4Leaf2d>,
    shape_proxies: Vec<Option<ShapeProxy>>,
    inactive_sensors: Vec<u32>,
    sensor_count: usize,
    hooked_shape_count: u32,
    sweep_scratch: Box<Bvh4BuildScratch2d>,
    changed_shapes: Vec<u32>,
    moved_mask: Vec<contacts::Movement>,
    ccd_hook_start: usize,
    hook_cache: Vec<(ContactKey2d, SolverContact2d)>,
    pair_table: baryx_core::pair_table::PersistentPairTable,
    candidate_pairs: Vec<(u32, u32)>,
    next_contacts: Vec<ContactRecord2d>,
    welded_indices: Vec<usize>,
    disabled_pairs: Vec<ContactKey2d>,
    solver_scratch: Box<ScratchSolver2d>,
    pairs_by_color: Box<crate::solver::ColorPairs>,
    moved_bodies: Vec<BodyMoveRecord2d>,
    events: StepEvents,
    last_log: DeterminismLog,
    profile: StepProfile2d,
}

/// Per-step observations excluded from snapshots and deterministic state.
#[derive(Default, Clone, Debug)]
pub struct StepProfile2d {
    clock: Option<fn() -> u64>,
    last: u64,
    /// Wall time in nanoseconds indexed by [`Self::PHASES`].
    pub nanos: [u64; 7],
    ccd_nanos: u64,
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

    /// Broadphase time in nanoseconds.
    pub fn broadphase_ns(&self) -> u64 {
        self.nanos[0]
    }
    /// Narrowphase time in nanoseconds.
    pub fn narrowphase_ns(&self) -> u64 {
        self.nanos[1]
    }
    /// Solver time in nanoseconds.
    pub fn solver_ns(&self) -> u64 {
        self.nanos[4]
    }
    /// Republish time in nanoseconds.
    pub fn republish_ns(&self) -> u64 {
        self.nanos[6]
    }
    /// Total time across non-overlapping phases, saturating at u64::MAX.
    pub fn total_ns(&self) -> u64 {
        self.nanos.iter().copied().fold(0, u64::saturating_add)
    }

    /// Broadphase phase time in microseconds.
    pub fn broadphase_us(&self) -> f64 {
        self.nanos[0] as f64 / 1000.0
    }
    /// Narrowphase phase time in microseconds.
    pub fn narrowphase_us(&self) -> f64 {
        self.nanos[1] as f64 / 1000.0
    }
    /// Islands phase time in microseconds.
    pub fn islands_us(&self) -> f64 {
        self.nanos[2] as f64 / 1000.0
    }
    /// Graph phase time in microseconds.
    pub fn graph_us(&self) -> f64 {
        self.nanos[3] as f64 / 1000.0
    }
    /// Solver phase time in microseconds.
    pub fn solver_us(&self) -> f64 {
        self.nanos[4] as f64 / 1000.0
    }
    /// Finalize phase time, including CCD in microseconds.
    pub fn finalize_us(&self) -> f64 {
        self.nanos[5] as f64 / 1000.0
    }
    /// Republish phase time in microseconds.
    pub fn republish_us(&self) -> f64 {
        self.nanos[6] as f64 / 1000.0
    }
    /// CCD time within finalization in microseconds.
    pub fn ccd_us(&self) -> f64 {
        self.ccd_nanos as f64 / 1000.0
    }
    /// Total time across all non-overlapping phases in microseconds.
    pub fn total_us(&self) -> f64 {
        self.nanos.iter().map(|&ns| ns as f64).sum::<f64>() / 1000.0
    }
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
            self.ccd_nanos = 0;
            self.last = clock();
        }
    }

    fn mark(&mut self, i: usize) {
        if let Some(clock) = self.clock {
            let t = clock();
            self.nanos[i] = self.nanos[i].saturating_add(t.saturating_sub(self.last));
            self.last = t;
        }
    }
}

impl<Pos: WorldPos2> Clone for World2dCore<Pos> {
    fn clone(&self) -> Self {
        Self {
            origin: self.origin,
            moves: self.moves.clone(),
            move_errors: self.move_errors.clone(),
            empty_roots: self.empty_roots.clone(),
            reconcile_checkpoint: None,
            custom: {
                let mut copy = self.custom.clone();
                copy.adopt_handles();
                copy
            },
            friction_combiner: self.friction_combiner,
            restitution_combiner: self.restitution_combiner,
            step_session: baryx_core::scheduler::StepSession::default(),
            step_index: self.step_index,
            prev_substep_h: self.prev_substep_h,
            gravity: self.gravity,
            config: self.config,
            limits: self.limits,
            slot_pool: Default::default(),
            user_pool: Default::default(),
            body_slots: self.body_slots.clone(),
            body_user_data: self.body_user_data.clone(),
            ignored: self.ignored.clone(),
            body_ids: self.body_ids.clone(),
            shape_ids: self.shape_ids.clone(),
            joint_ids: self.joint_ids.clone(),
            bodies: self.bodies.clone(),
            targets: self.targets.clone(),
            shape_revision: self.shape_revision.clone(),
            rank_cache: self.rank_cache.clone(),
            compounds: self.compounds.clone(),
            shapes: self.shapes.clone(),
            joints: self.joints.clone(),
            active: self.active.clone(),
            pending_sleep: self.pending_sleep.clone(),
            unstepped_start_asleep: self.unstepped_start_asleep.clone(),
            sleeping_contacts: self.sleeping_contacts.clone(),
            sleeping_totals: self.sleeping_totals,
            pending_contact_wake: self.pending_contact_wake,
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
            sweep_bvh: self.sweep_bvh.clone(),
            ccd_contacts: Vec::new(),
            recasts: self.recasts.clone(),
            wind_shapes: self.wind_shapes.clone(),
            slides: self.slides.clone(),
            sweep_segments: self.sweep_segments.clone(),
            blocked_slots: self.blocked_slots.clone(),
            sweep_sensor_hits: self.sweep_sensor_hits.clone(),
            final_solid_time: self.final_solid_time.clone(),
            one_way_count: self.one_way_count,
            epoch: self.epoch,
            epoch_kind: self.epoch_kind,
            static_leaves: self.static_leaves.clone(),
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
            has_unplaced_awake_proxies: self.has_unplaced_awake_proxies,
            sweep_leaves: self.sweep_leaves.clone(),
            shape_proxies: self.shape_proxies.clone(),
            inactive_sensors: self.inactive_sensors.clone(),
            sensor_count: self.sensor_count,
            hooked_shape_count: self.hooked_shape_count,
            sweep_scratch: self.sweep_scratch.clone(),
            changed_shapes: self.changed_shapes.clone(),
            moved_mask: self.moved_mask.clone(),
            ccd_hook_start: 0,
            hook_cache: self.hook_cache.clone(),
            pair_table: self.pair_table.clone(),
            candidate_pairs: self.candidate_pairs.clone(),
            next_contacts: self.next_contacts.clone(),
            welded_indices: self.welded_indices.clone(),
            disabled_pairs: self.disabled_pairs.clone(),
            solver_scratch: self.solver_scratch.clone(),
            pairs_by_color: self.pairs_by_color.clone(),
            moved_bodies: self.moved_bodies.clone(),
            events: self.events.clone(),
            last_log: self.last_log.clone(),
            profile: self.profile.clone(),
        }
    }
}

impl<Pos: WorldPos2> Default for World2dCore<Pos> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Creates an empty 2D world with standard downward gravity `(0.0, -9.81)`.
    pub fn new() -> Self {
        Self::from_validated(Vec2::new(0.0, -9.81), SolverConfig::default())
    }

    fn from_validated(gravity: Vec2, config: SolverConfig) -> Self {
        Self {
            origin: Pos::default(),
            moves: Vec::new(),
            move_errors: Vec::new(),
            step_index: 0,
            prev_substep_h: 0.0,
            gravity,
            config,
            limits: None,
            empty_roots: Box::default(),
            reconcile_checkpoint: None,
            slot_pool: Default::default(),
            user_pool: Default::default(),
            body_slots: PagedCowVec::new(),
            body_user_data: PagedCowVec::new(),
            ignored: Default::default(),
            body_ids: IdPool::new(),
            shape_ids: IdPool::new(),
            joint_ids: IdPool::new(),
            bodies: Box::default(),
            targets: Vec::new(),
            shape_revision: Arc::default(),
            rank_cache: Default::default(),
            compounds: Arc::default(),
            shapes: Vec::new(),
            joints: Default::default(),
            active: Vec::new(),
            pending_sleep: Vec::new(),
            unstepped_start_asleep: Default::default(),
            sleeping_contacts: Default::default(),
            sleeping_totals: (0, 0),
            pending_contact_wake: false,
            changed_statics: Vec::new(),
            contacts: Vec::new(),
            passages: Vec::new(),
            latches: Vec::new(),
            disabled_pairs: Vec::new(),
            pending_lifecycle_events: PendingEndEvents::with_sorted_runs(),
            removals: Default::default(),
            joint_topology_len: None,
            graph: ConstraintGraph::new(),
            trial: Default::default(),
            undo: Default::default(),
            islands: ActiveIslands::default(),
            custom: custom::Custom2d::default(),
            friction_combiner: None,
            restitution_combiner: None,
            step_session: baryx_core::scheduler::StepSession::default(),
            epoch: 0,
            epoch_kind: QueryEpoch2d::Committed,
            one_way_count: 0,
            sleep_flags: Vec::new(),
            sweep_hits: Vec::new(),
            sweep_bvh: Box::default(),
            ccd_contacts: Vec::new(),
            recasts: Default::default(),
            wind_shapes: Vec::new(),
            slides: Vec::new(),
            sweep_segments: Vec::new(),
            blocked_slots: Vec::new(),
            sweep_sensor_hits: Vec::new(),
            final_solid_time: Vec::new(),
            static_leaves: Vec::new(),
            static_bvh: Box::default(),
            awake_bvh: Box::new(DynamicBvh4_2d::new(config.awake_bvh_margin())),
            static_bvh_dirty: true,
            awake_bvh_dirty: true,
            has_unplaced_awake_proxies: false,
            dense: Vec::new(),
            active_joints: Vec::new(),
            excluded_joints: Vec::new(),
            joints_dirty: true,
            wake_queue: Vec::new(),
            sleeping_bvh: Box::default(),
            sleeping_bvh_dirty: false,
            sweep_leaves: Vec::new(),
            shape_proxies: Vec::new(),
            inactive_sensors: Vec::new(),
            sensor_count: 0,
            hooked_shape_count: 0,
            sweep_scratch: Box::default(),
            changed_shapes: Vec::new(),
            moved_mask: Vec::new(),
            ccd_hook_start: 0,
            hook_cache: Vec::new(),
            pair_table: Default::default(),
            candidate_pairs: Vec::new(),
            next_contacts: Vec::new(),
            welded_indices: Vec::new(),
            solver_scratch: ScratchSolver2d::new_boxed(),
            pairs_by_color: crate::solver::ColorPairs::new_boxed(),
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

    /// Replaces the configuration only after validating all numeric fields.
    /// Returns [`PhysicsError::NonFinite`] for NaN or infinity and
    /// [`PhysicsError::InvalidParameter`] for finite values outside their allowed ranges.
    pub fn set_config(&mut self, config: SolverConfig) -> Result<(), PhysicsError> {
        config.validate()?;
        let previous = self.config;
        self.config = config;
        self.awake_bvh.set_margin(config.awake_bvh_margin());
        if previous.speculative_distance != config.speculative_distance
            || previous.linear_slop != config.linear_slop
        {
            self.refresh_all_proxies();
            self.static_bvh_dirty = true;
            self.sleeping_bvh_dirty = true;
            self.awake_bvh_dirty = true;
        }
        if previous.enable_sleeping && !config.enable_sleeping {
            self.wake_sleepers(false);
        }
        Ok(())
    }

    /// Toggles [`SolverConfig::enable_determinism_log`] in O(1) without re-validating
    /// solver parameters or refreshing broadphase proxies.
    #[inline]
    pub fn set_determinism_log_enabled(&mut self, enabled: bool) {
        self.config.enable_determinism_log = enabled;
    }

    /// Start an explicit query epoch. Edits are also visible before synchronization.
    pub fn sync_queries(&mut self) -> Result<QueryView2d<'_, Self>, PhysicsError> {
        self.commit_query_epoch();
        self.epoch_kind = QueryEpoch2d::Synced;
        self.query_view()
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

    /// Published moves include every active dynamic body, even at rest, and moved kinematics.
    #[inline(always)]
    pub fn moved_bodies(&self) -> &[BodyMoveRecord2d<Pos::Transform>] {
        Pos::moved_bodies(self)
    }

    /// Replace the caller's move buffer, retaining its capacity.
    pub fn copy_moved_bodies_into(&self, out: &mut Vec<BodyMoveRecord2d<Pos::Transform>>) {
        out.clear();
        out.extend_from_slice(Pos::moved_bodies(self));
    }
}

#[inline(always)]
fn compose_transform_2d(parent: Transform2, local: Transform2) -> Transform2 {
    Transform2 {
        p: parent.p + parent.q.rotate(local.p),
        q: parent.q * local.q,
    }
}
