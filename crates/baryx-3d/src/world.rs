//! Dense awake storage and immutable cold topology.
use crate::body::*;
use crate::*;
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_core::{
    disjoint::*,
    events::{ContactEvent, PendingEndEvents, SensorEvent},
    graph::{ColorStage, ConstraintGraph, SolverOwner},
    island::PersistentIslandGraph,
    pair_table::{PairKey, PersistentPairTable},
    solver_sets::*,
};
use foundation::{bvh::*, cow::*, hash::*, id::IdPool, math::*, simd::*};
use geom::Manifold3d;
pub(crate) mod areas;
mod buoyancy;
mod explosion;
mod pull_step;
mod sensors;
pub use buoyancy::*;
pub use explosion::*;
pub use pull_step::*;
mod commands;
pub use commands::*;
mod cell_stream;
pub use cell_stream::*;
mod binary;
mod breakage;
pub(crate) mod cable;
mod ccd;
mod compound;
mod contacts;
mod weld;
use weld::ContactWelder;
mod fracture;
mod planes;
pub use compound::CompoundHandle3d;
pub use fracture::*;
use planes::LocalFrameCollider3d;
#[cfg(feature = "articulation")]
mod trees;
#[cfg(feature = "articulation")]
pub use trees::*;
mod custom;
pub use custom::*;
mod diff;
pub use diff::*;
mod hooks;

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static COUNTER: baryx_core::disjoint::CountingSystem = baryx_core::disjoint::CountingSystem::new();

pub use hooks::*;
mod materials;
pub use materials::*;
mod inspect;
pub use inspect::*;
mod order;
#[cfg(all(test, feature = "std"))]
mod wakestorm;
use order::{ActiveLinks, LinkIter, PendingMoveIndex};
mod host;
pub use host::*;
mod prediction;
mod query;
mod rollback;
mod rollback_tx;
mod solver;
pub use contacts::ContactImpulse3d;
use contacts::*;
pub use query::*;
pub use rollback::*;
pub use rollback_tx::*;
mod bodies;
mod impulses;
pub use impulses::{ImpulseTarget3d, PointImpulse3d};
mod ingestion;
pub use ingestion::BodyBatchItem3d;
mod joints;
mod lifecycle;
mod shapes;
mod spatial;
use spatial::{SpatialLeaf, SpatialQuery};
#[cfg(test)]
mod tests;
use bodies::{finite_tensor, next_indices, pooled, valid_inertia, valid_pos, validate_body};
pub use lifecycle::StepProfile3d;
use shapes::validate_shape;
type Res<T = ()> = Result<T, PhysicsError>;
const MOUNTED: u32 = 1 << 12;
const BAD: PhysicsError = PhysicsError::InvalidHandle;
// Use the requested SIMD mode directly; Wave A eliminated out-of-line AVX2
// trampolines so native 8-wide beats 4-wide across B1, B2, B3, and B6.
fn solver_mode(mode: SimdMode) -> SimdMode {
    mode
}
/// A 3D simulation with `f32` positions, velocities and solver arithmetic.
///
/// Apply inputs in stable order and call [World3dCore::step] once per fixed tick.
/// Save a snapshot before a predicted tick to replay it with corrected inputs.
/// The `f64-world` feature adds `World3dF64` for larger position ranges.
///
/// ```rust
/// use baryx_3d::{PhysicsError, World3d, World3dSnapshot};
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let mut saved = World3dSnapshot::default();
/// let tick = world.step_index();
/// world.capture_snapshot(&mut saved);
/// world.step(1.0 / 60.0)?;
/// assert_eq!(world.step_index(), tick + 1);
/// world.restore_snapshot(&saved)?;
/// assert_eq!(world.step_index(), tick);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Stepping returns [PhysicsError::NonFinite] for non-finite durations and
/// [PhysicsError::InvalidParameter] outside `1e-8..=1e3` seconds. Reuse snapshot
/// slots and warm scratch buffers to keep steps, capture and restore allocation-free
/// in steady state.
pub type World3d = World3dCore<Vec3>;
/// Hybrid precision physics world.
#[cfg(feature = "f64-world")]
pub type World3dF64 = World3dCore<DVec3>;
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ProxyOwner {
    #[default]
    Disabled,
    Awake,
    Sleeping,
    Static,
}
impl ProxyOwner {
    fn cold(self) -> bool {
        matches!(self, Self::Sleeping | Self::Static)
    }
    fn from_set(set: u32) -> Self {
        match set {
            SET_STATIC => Self::Static,
            SET_AWAKE => Self::Awake,
            SET_DISABLED => Self::Disabled,
            _ => Self::Sleeping,
        }
    }
}
pub(super) struct SpatialLayers3d {
    aggregates: spatial::Aggregates,
    pub(super) awake: DynamicBvh4_3d,
    pub(super) sleeping: DynamicBvh4_3d,
    pub(super) static_tree: DynamicBvh4_3d,
}
impl Default for SpatialLayers3d {
    fn default() -> Self {
        Self {
            aggregates: Default::default(),
            awake: DynamicBvh4_3d::new(SolverConfig::default().awake_bvh_margin()),
            sleeping: DynamicBvh4_3d::new(0.),
            static_tree: DynamicBvh4_3d::new(0.),
        }
    }
}
impl SpatialLayers3d {
    #[inline(never)]
    fn new_boxed() -> Box<Self> {
        Box::new(Self::default())
    }
    fn tree(&self, owner: ProxyOwner) -> &DynamicBvh4_3d {
        match owner {
            ProxyOwner::Sleeping => &self.sleeping,
            ProxyOwner::Static => &self.static_tree,
            _ => &self.awake,
        }
    }
    fn edit(&mut self, owner: ProxyOwner, broad: &mut Broad) -> &mut DynamicBvh4_3d {
        match owner {
            ProxyOwner::Sleeping => {
                broad.sleeping_changed = true;
                &mut self.sleeping
            }
            ProxyOwner::Static => {
                broad.static_changed = true;
                &mut self.static_tree
            }
            _ => &mut self.awake,
        }
    }
}
#[derive(Clone, Default)]
struct ShapeSlot3d {
    desc: Option<ShapeDesc3d>,
    // Derived on every descriptor write, copied with its snapshot page.
    sqrt_friction: f32,
    id: ShapeId,
    owner: BodyId,
    next: Option<ShapeId>,
    // Runtime BVH handles live outside snapshot pages. Track tree membership
    // here so page sharing remains a valid shortcut for sparse restore.
    proxy_owner: ProxyOwner,
}
impl ShapeSlot3d {
    fn data(&self) -> &ShapeDesc3d {
        self.desc.as_ref().expect("live shape")
    }
}
#[derive(Clone, Default)]
struct Ids {
    // Shared by State::copy_to along with the shape allocator.
    planes: Vec<ShapeId>,
    compounds: compound::Bindings,
    overrides: Vec<(BodyId, (Vec3, f32, SymMat3))>,
    body: IdPool,
    shape: IdPool,
    joint: IdPool,
}
/// Persistent solver cache for an awake or frozen joint.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointWarmStart3d {
    /// Linear impulse.
    pub linear: Vec3,
    /// Angular impulse.
    pub angular: Vec3,
    /// Scalar impulses in joint row order.
    pub rows: [f32; 7],
    /// Accumulated mechanical phase.
    pub phase: f32,
    /// Last substep duration.
    pub last_h: f32,
}
type Cache = JointWarmStart3d;
#[derive(Clone, Copy, Debug)]
struct Link {
    id: JointId,
    desc: JointDesc3d,
    cache: Cache,
}
impl Link {
    fn adjust_phase(&mut self, first: bool, from: Quat, to: Quat, travel: Vec3) {
        let delta = self.desc.kind.phase_delta(first, from, to, travel);
        self.cache.phase = flush_subnormal_f32(self.cache.phase + delta);
    }
}
// Pose edits change the mechanical coordinate without invalidating impulses.
fn adjust_phases(links: &mut [Link], id: BodyId, from: Quat, to: Quat, travel: Vec3) {
    for link in links {
        let first = link.desc.body_a == id;
        if first || link.desc.body_b == id {
            link.adjust_phase(first, from, to, travel);
        }
    }
}
#[derive(Default, Clone)]
struct SleepingIslandSlab3d<P> {
    bodies: Vec<BodySim3d<P>>,
    contacts: Contacts,
    joints: Vec<Link>,
}
type SleepDirectory<P> = Vec<Option<Arc<SleepingIslandSlab3d<P>>>>;
type Sets<P> = SolverSets<BodySim3d<P>, BodyState3d, SleepingIslandSlab3d<P>>;
#[derive(Default, Clone)]
pub(super) struct ColdSets<P> {
    pub(super) static_set: Arc<DenseBodySet<BodySim3d<P>>>,
    pub(super) disabled_set: Arc<DenseBodySet<BodySim3d<P>>>,
    disabled_publisher: Option<Arc<()>>,
}
impl<P> ColdSets<P> {
    pub(super) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.static_set, &other.static_set)
            && Arc::ptr_eq(&self.disabled_set, &other.disabled_set)
    }
}
#[derive(Default)]
struct State<P> {
    tick: u64,
    gravity: Vec3,
    config: SolverConfig,
    ignored: baryx_core::IgnoredPairs,
    pending_moves: Vec<BodyMoveRecord3d<P>>,
    move_index: PendingMoveIndex,
    ids: Arc<Ids>,
    slots: PagedCowVec<BodySlot, 256>,
    shapes: PagedCowVec<ShapeSlot3d, 256>,
    hooked_shape_count: u32,
    users: PagedCowVec<u64, 512>,
    sets: Sets<P>,
    cold: ColdSets<P>,

    #[cfg(feature = "articulation")]
    trees: trees::Trees<P>,
    continuous: Vec<BodyId>,
    custom: custom::Custom,
    passage: hooks::Passage,
    materials: Arc<Vec<(u16, PhysicsMaterial3d)>>,
    chunks: Arc<Chunks>,
    paths: Arc<crate::path::PathRegistry>,
    queue: Vec<query::streaming::Operation>,
    watermark: Option<(u64, u64, u64)>,
    links: ActiveLinks,
    contacts: Contacts,
    pending: PendingEvents,
    sensors: sensors::SensorTable,
}
// Shared read path for live state, frozen queries and the articulation solver.
// Only the latter two need to borrow these fields independently of mutable state.
struct BodyStorageView<'a, P> {
    config: SolverConfig,
    chunks: &'a Chunks,
    ids: &'a Ids,
    slots: &'a PagedCowVec<BodySlot, 256>,
    shapes: &'a PagedCowVec<ShapeSlot3d, 256>,
    cold: &'a ColdSets<P>,
    directory: &'a SleepDirectory<P>,
    sims: &'a [BodySim3d<P>],
}
impl<'a, P: WorldPos3> BodyStorageView<'a, P> {
    fn slot(&self, id: BodyId) -> Res<BodySlot> {
        if !self.ids.body.is_valid(id.index, id.generation) {
            return Err(BAD);
        }
        self.slots.get(id.index as usize).copied().ok_or(BAD)
    }
    fn shape(&self, id: ShapeId) -> Res<&'a ShapeSlot3d> {
        self.shapes
            .get(id.index as usize)
            .filter(|s| s.id == id && !id.is_null())
            .ok_or(BAD)
    }
    fn by_index(&self, i: u32) -> &'a ShapeSlot3d {
        self.shapes.get(i as usize).expect("live proxy")
    }
    fn sim(&self, s: BodySlot) -> &'a BodySim3d<P> {
        let i = s.local_index as usize;
        match s.set_index {
            SET_AWAKE => &self.sims[i],
            SET_DISABLED => &self.cold.disabled_set.sims[i],
            SET_STATIC => &self.cold.static_set.sims[i],
            k => {
                &self.directory[(k - FIRST_SLEEPING_SET) as usize]
                    .as_ref()
                    .expect("live island")
                    .bodies[i]
            }
        }
    }
}
impl<P: WorldPos3> State<P> {
    #[inline(never)]
    fn new_default_boxed() -> Box<Self> {
        Box::new(Self::default())
    }
    #[inline(never)]
    fn new_world_boxed() -> Box<Self> {
        let mut s = Box::new(Self::default());
        s.gravity = Vec3::new(0.0, -9.81, 0.0);
        s
    }
    fn body_storage(&self) -> BodyStorageView<'_, P> {
        BodyStorageView {
            config: self.config,
            chunks: &self.chunks,
            ids: &self.ids,
            slots: &self.slots,
            shapes: &self.shapes,
            cold: &self.cold,
            directory: self.sets.sleeping_directory(),
            sims: &self.sets.awake_set.sims,
        }
    }
    fn editable(&self, id: BodyId) -> Res<BodySlot> {
        let s = self.unmounted(id)?;
        check(s.flags() & body_flags::QUARANTINED == 0)?;
        Ok(s)
    }
    fn unmounted(&self, id: BodyId) -> Res<BodySlot> {
        let s = self.slot(id)?;
        if s.flags() & MOUNTED != 0 {
            return Err(BAD);
        }
        Ok(s)
    }
    fn slot(&self, id: BodyId) -> Res<BodySlot> {
        self.body_storage().slot(id)
    }
    fn shape(&self, id: ShapeId) -> Res<&ShapeSlot3d> {
        self.body_storage().shape(id)
    }
    fn by_index(&self, i: u32) -> &ShapeSlot3d {
        self.body_storage().by_index(i)
    }
    fn sim(&self, slot: BodySlot) -> &BodySim3d<P> {
        self.body_storage().sim(slot)
    }
    fn state(&self, s: BodySlot) -> BodyState3d {
        if s.set_index == SET_AWAKE {
            self.sets.awake_set.states[s.local_index as usize]
        } else {
            BodyState3d::default()
        }
    }
    fn bounds(&self, sh: &ShapeSlot3d) -> Aabb3 {
        self.body_storage().bounds(sh)
    }
}
fn proxy_bounds<P: WorldPos3>(sim: &BodySim3d<P>, d: &ShapeDesc3d, distance: f32) -> Aabb3 {
    if matches!(d.shape.baked(), Shape3d::HalfSpace(_)) || d.shape.is_empty() {
        return Aabb3::EMPTY;
    }
    let pad = Vec3::splat(distance * 0.5);
    if P::DOUBLE {
        let p = query::instance(sim, d);
        let a = d.shape.compute_aabb(Transform3 {
            p: Vec3::ZERO,
            q: sim.rotation * d.local_transform.q,
        });
        return P::from_dvec3(p).conservative_world_aabb(Aabb3::new(a.min - pad, a.max + pad));
    }
    let a = d.shape.compute_aabb(pose(sim, sim.position.to_dvec3(), d));
    sim.position
        .conservative_world_aabb(Aabb3::new(a.min - pad, a.max + pad))
}
// Keep geometry near a fixture, independently of the body's pivot and COM.
fn fixture_origin<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d) -> DVec3 {
    if P::DOUBLE || d.local_transform.p != Vec3::ZERO {
        query::instance(b, d)
    } else {
        b.position.to_dvec3()
    }
}
fn contact_origin<P: WorldPos3>(
    a: &BodySim3d<P>,
    da: &ShapeDesc3d,
    b: &BodySim3d<P>,
    db: &ShapeDesc3d,
) -> DVec3 {
    if (P::DOUBLE || da.local_transform.p != Vec3::ZERO || db.local_transform.p != Vec3::ZERO)
        && matches!(da.shape.baked(), Shape3d::HalfSpace(_))
    {
        fixture_origin(b, db)
    } else {
        fixture_origin(a, da)
    }
}
fn pose<P: WorldPos3>(s: &BodySim3d<P>, o: DVec3, d: &ShapeDesc3d) -> Transform3 {
    if P::DOUBLE || d.local_transform.p != Vec3::ZERO {
        return query::relative_instance(s, d, o);
    }
    Transform3 {
        p: s.position.to_dvec3().sub_to_f32(o),
        q: s.rotation * d.local_transform.q,
    }
}
// Keep room for the live writer and transactional checkpoints in addition
// to the reserved snapshots. Unbudgeted external readers cannot grow this.
fn recycle_limit(slots: usize) -> usize {
    slots.saturating_add(4).max(64)
}

#[derive(Default)]
struct Pools<P> {
    publications: QueryPublications<P>,
    roots: Vec<Arc<SleepDirectory<P>>>,
    writes: Vec<Option<(BodySim3d<P>, BodyState3d, u8)>>,
    plan: WritePlan,
    cow: CowPools,
    spare_cow: Option<CowPools>,
    cow_undo: Option<CowPoolUndo>,
    sleep: Vec<Arc<SleepingIslandSlab3d<P>>>,
    freezing: Vec<Arc<SleepingIslandSlab3d<P>>>,
    disabled: Vec<Arc<DenseBodySet<BodySim3d<P>>>>,
    disabled_writer: Arc<()>,
    reserved_slots: usize,
}
impl<P: WorldPos3> Pools<P> {
    #[inline(never)]
    fn new_boxed() -> Box<Self> {
        Box::new(Self::default())
    }
    pub(super) fn disabled_set_mut<'a>(
        &mut self,
        cold: &'a mut ColdSets<P>,
    ) -> &'a mut DenseBodySet<BodySim3d<P>> {
        let set = &mut cold.disabled_set;
        if Arc::strong_count(set) > 1 {
            let mut next = self
                .disabled
                .iter()
                .position(|b| Arc::strong_count(b) == 1)
                .map(|i| self.disabled.swap_remove(i))
                .unwrap_or_default();
            let dst = Arc::make_mut(&mut next);
            dst.sims.clone_from(&set.sims);
            dst.body_indices.clone_from(&set.body_indices);
            let old = ::core::mem::replace(set, next);
            // Only the publisher waits for readers. A replica retaining the
            // same buffer would prevent either writer from reclaiming it.
            if old.sims.capacity() > 0
                && cold
                    .disabled_publisher
                    .as_ref()
                    .is_some_and(|p| Arc::ptr_eq(p, &self.disabled_writer))
            {
                self.stash_disabled(old);
            }
        }
        cold.disabled_publisher = Some(self.disabled_writer.clone());
        Arc::make_mut(set)
    }

    // A restore may retire a writer while an anchor or mirror still holds
    // it. Only the original publisher retains a shared buffer for later use.
    fn retire_disabled(
        &mut self,
        old: Arc<DenseBodySet<BodySim3d<P>>>,
        publisher: Option<&Arc<()>>,
    ) {
        if old.sims.capacity() > 0
            && (Arc::strong_count(&old) == 1
                || publisher.is_some_and(|id| Arc::ptr_eq(id, &self.disabled_writer)))
            && !self.disabled.iter().any(|s| Arc::ptr_eq(s, &old))
        {
            self.stash_disabled(old);
        }
    }
    pub(super) fn recycle_disabled(&mut self, old: Arc<DenseBodySet<BodySim3d<P>>>) {
        if Arc::strong_count(&old) == 1 && old.sims.capacity() > 0 {
            self.stash_disabled(old);
        }
    }

    fn stash_disabled(&mut self, old: Arc<DenseBodySet<BodySim3d<P>>>) {
        if self.disabled.len() >= recycle_limit(self.reserved_slots) {
            // Excess readers may pin old generations. Keep exclusive writers reusable.
            let Some(i) = self.disabled.iter().position(|b| Arc::strong_count(b) > 1) else {
                return;
            };
            self.disabled.remove(i);
        }
        self.disabled.push(old);
    }
}
#[derive(Default)]
struct CowPools {
    budget: Option<usize>,
    widths: (usize, usize, usize),
    body: CowPagePool<BodySlot, 256>,
    shape: CowPagePool<ShapeSlot3d, 256>,
    user: CowPagePool<u64, 512>,
}
#[derive(Default)]
struct CowPoolUndo {
    original: Option<CowPools>,
}
#[inline(never)]
fn new_boxed_islands() -> Box<PersistentIslandGraph> {
    Box::new(PersistentIslandGraph::default())
}

/// Shared implementation for the two supported position types.
pub struct World3dCore<P: WorldPos3> {
    s: Box<State<P>>,
    moves: Vec<BodyMoveRecord3d<P>>,
    staging: Vec<BodyMoveRecord3d<P>>,
    pools: Box<Pools<P>>,
    journal: Option<Box<CoreCheckpoint3d<P>>>,
    proxies_by_shape: Vec<Option<DynamicProxyId>>,
    layers: Box<SpatialLayers3d>,
    static_query: query::StaticQueryCache3d<P>,
    broad: Box<Broad>,
    // Derived from awake slots. A decoded world starts with an unbuilt count.
    awake_sleep_eligible_count: Option<usize>,
    finalized: Vec<Option<Finalized<P>>>,
    islands: Box<PersistentIslandGraph>,
    events: StepEvents,
    log: DeterminismLog,
    session: StepSession,
    solver: Box<solver::Scratch>,
    combiners: hooks::MaterialCombiners,
    profile: StepProfile3d,
    solver_started: bool,
    spare_contacts: Contacts,
    spare_passage: hooks::Passage,
    cold_scans: u64,
    dirty: bool,
    epoch: u64,
    epoch_kind: QueryEpoch3d,
    spare_ids: [Option<Arc<Ids>>; 2],
    spare_events: StepEvents,
    spare_log: DeterminismLog,
    limits: Option<(usize, usize, usize)>,
    pages: usize,
}
impl<P: WorldPos3> ::core::fmt::Debug for World3dCore<P> {
    fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        f.debug_struct("World3d")
            .field("tick", &self.s.tick)
            .field("bodies", &self.body_count())
            .finish_non_exhaustive()
    }
}
impl<P: WorldPos3> Default for World3dCore<P> {
    fn default() -> Self {
        Self {
            moves: Vec::new(),
            staging: Vec::new(),
            s: State::new_world_boxed(),
            pools: Pools::new_boxed(),
            journal: None,
            proxies_by_shape: Vec::new(),
            layers: SpatialLayers3d::new_boxed(),
            static_query: Default::default(),
            broad: Broad::new_boxed(),
            awake_sleep_eligible_count: None,
            finalized: Vec::new(),
            islands: new_boxed_islands(),
            events: Default::default(),
            log: Default::default(),
            session: StepSession::default(),
            solver: solver::Scratch::new_boxed(),
            combiners: Default::default(),
            profile: Default::default(),
            solver_started: false,
            spare_contacts: Default::default(),
            spare_passage: Default::default(),
            cold_scans: 0,
            dirty: false,
            epoch: 0,
            epoch_kind: QueryEpoch3d::Committed,
            spare_ids: [None, None],
            spare_events: Default::default(),
            spare_log: Default::default(),
            limits: None,
            pages: 0,
        }
    }
}
/// Body origin and orientation in the world's position precision.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BodyPose3d<P = Vec3> {
    /// World position.
    pub p: P,
    /// Orientation.
    pub q: Quat,
}

impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn sim_mut(&mut self, s: BodySlot) -> &mut BodySim3d<P> {
        let i = s.local_index as usize;
        match s.set_index {
            SET_AWAKE => &mut self.s.sets.awake_set.sims[i],
            SET_DISABLED => &mut self.pools.disabled_set_mut(&mut self.s.cold).sims[i],
            _ => &mut Arc::make_mut(&mut self.s.cold.static_set).sims[i],
        }
    }
    /// Step synchronously on the calling thread.
    pub fn step(&mut self, dt: f32) -> Res {
        self.step_with_scheduler(dt, &InlineScheduler)
    }
    /// Cumulative full broadphase builds for the awake and inactive trees.
    pub fn broadphase_rebuilds(&self) -> (u64, u64) {
        (
            self.layers.awake.rebuild_count(),
            self.layers.sleeping.rebuild_count() + self.layers.static_tree.rebuild_count(),
        )
    }
    /// Full SAH builds of the non-mounted static layer.
    pub fn static_tree_rebuilds(&self) -> u64 {
        self.layers.static_tree.rebuild_count()
    }
    /// Enable optional wall time sampling using a monotonic nanosecond clock.
    pub fn set_profile_clock(&mut self, clock: Option<fn() -> u64>) {
        self.profile = StepProfile3d {
            clock,
            ..Default::default()
        };
    }
    /// Cumulative bulk traversals of shape or sleeping directories during world maintenance.
    pub fn cold_directory_scans(&self) -> u64 {
        self.cold_scans
    }
    /// Diagnostics from the last step. Timing is disabled by default.
    pub fn step_profile(&self) -> &StepProfile3d {
        &self.profile
    }
    /// Step using a host scheduler.
    pub fn step_with_scheduler(&mut self, dt: f32, scheduler: &dyn TaskScheduler) -> Res {
        self.step_with_filter(dt, scheduler, &AllowAllContactFilter)
    }
    /// Step with a pure pair filter and host scheduler.
    pub fn step_with_filter(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
    ) -> Res {
        self.step_with_options(dt, scheduler, filter, None)
    }
    /// Run a tick with ordered per-manifold overrides.
    pub fn step_with_hooks(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        hooks: &dyn PhysicsHooks3d,
    ) -> Res {
        self.step_with_options(dt, scheduler, hooks.pair_filter(), Some(hooks))
    }
    /// Combine a host scheduler, parallel pair filter and optional ordered hooks.
    pub fn step_with_options(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        finite(dt.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        self.s.next_tick()?;
        let hooks = self.s.effective_hooks(hooks);
        if self.needs_step_journal(dt, hooks) {
            self.step_transaction(|w| w.step_inner(dt, scheduler, filter, hooks, true))
        } else {
            let publication = (
                self.epoch,
                self.epoch_kind,
                self.dirty,
                self.profile.clone(),
            );
            self.s.passage.copy_to(&mut self.spare_passage);
            self.swap_outputs();
            let result = self.step_inner(dt, scheduler, filter, hooks, false);
            if result.is_err() {
                (self.epoch, self.epoch_kind, self.dirty, self.profile) = publication;
                ::core::mem::swap(&mut self.s.passage, &mut self.spare_passage);
                self.swap_outputs();
                self.broad.discard_step_scratch();
            }
            result
        }
    }
    fn swap_outputs(&mut self) {
        ::core::mem::swap(&mut self.events, &mut self.spare_events);
        ::core::mem::swap(&mut self.log, &mut self.spare_log);
    }
    // The in-place narrowphase is possible only when all candidates persist.
    // If the previous frame had misses, use the ordinary double-buffered merge
    // for one more tick. This avoids copying the contact table in dense piles.
    fn prepare_contact_undo(&mut self) -> Res {
        let n = self.s.contacts.pairs.len();
        if n == 0 || self.s.contacts.mutated || !self.s.config.enable_warm_starting {
            return Ok(());
        }
        if self.profile.candidates != n {
            self.s.contacts.mutated = true;
            return Ok(());
        }
        let spare = if let Some(j) = &mut self.journal {
            &mut j.before.state_mut().contacts
        } else {
            &mut self.spare_contacts
        };
        // Inline pairs need no slab capacity. Bound the number of slabs by
        // their actual payload, including holes left by retired pairs.
        let slab_bytes = self.s.contacts.bytes() - n * size_of::<Pair>();
        if slab_bytes != 0 {
            spare.reserve_rows(slab_bytes / size_of::<[Warm; 2]>())?;
        }
        reserve(&mut spare.pairs, n)?;
        self.s.contacts.copy_into(spare);
        Ok(())
    }

    #[cold]
    fn undo_detection(&mut self) {
        let old = if self.broad.persistent_contacts {
            if let Some(j) = &mut self.journal {
                &mut j.before.state_mut().contacts
            } else {
                &mut self.spare_contacts
            }
        } else {
            &mut self.broad.next
        };
        if !self.broad.persistent_contacts || !self.s.contacts.pairs.is_empty() {
            ::core::mem::swap(&mut self.s.contacts, old);
        }
        self.broad.contact_index.reset();
        self.broad.persistent_contacts = false;
        ::core::mem::swap(&mut self.s.sensors.prev, &mut self.s.sensors.next);
        // Failed topology refresh may have both merged and split components.
        // Reconstruct from the restored edges, including joints and custom rows.
        for b in &self.s.sets.awake_set.sims {
            if let Some(root) = self.islands.island_of(b.id.index) {
                self.islands.mark_edge_removed(root);
            }
        }
        self.broad.relink = true;
        let _ = self.refresh_islands();
    }

    fn step_inner(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
        journaled: bool,
    ) -> Res {
        self.prepare_step_stages(dt)?;
        if !journaled {
            self.prepare_contact_undo()?;
        }
        let mut session = ::core::mem::take(&mut self.session);
        session.begin_step(
            self.s.tick,
            &[
                TaskKind::BroadPhasePairs,
                TaskKind::NarrowPhaseCollide,
                TaskKind::SolverGang,
                TaskKind::FinalizeBodies,
            ]
            .map(|kind| StepStage { kind, units: 1 }),
        );
        let mut result = Ok(());
        while let StepPoll::Work(work) = session.poll_work() {
            work.execute(|kind, _, _| {
                result = self.execute_step_stage(kind, dt, scheduler, filter, hooks);
                // Reaching SolverGang proves detection advanced both tables.
                if result.is_err()
                    && !journaled
                    && kind == TaskKind::SolverGang
                    && !self.solver_started
                {
                    self.undo_detection();
                }
            });
            if result.is_err() {
                break;
            }
        }
        self.session = session;
        result?;
        self.commit_step_stages(hooks)
    }
}
