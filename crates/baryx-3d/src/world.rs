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
mod buoyancy;
mod explosion;
mod pull_step;
mod sensors;
pub use buoyancy::*;
pub use explosion::*;
pub use pull_step::*;
mod commands;
pub use commands::*;
mod binary;
mod breakage;
mod ccd;
mod compound;
mod contacts;
mod planes;
pub use compound::CompoundHandle3d;
#[cfg(feature = "articulation")]
mod trees;
#[cfg(feature = "articulation")]
pub use trees::*;
mod custom;
pub use custom::*;
mod diff;
pub use diff::*;
mod hooks;
pub use hooks::*;
mod inspect;
pub use inspect::*;
mod host;
pub use host::*;
mod prediction;
mod query;
mod rollback;
mod solver;
pub use contacts::ContactImpulse3d;
use contacts::*;
pub use query::*;
pub use rollback::*;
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
    Inactive,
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
#[derive(Clone, Copy, Debug, Default)]
struct Cache {
    linear: Vec3,
    angular: Vec3,
    rows: [f32; 7],
    phase: f32,
    last_h: f32,
}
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
#[derive(Default)]
struct State<P> {
    tick: u64,
    gravity: Vec3,
    config: SolverConfig,
    ignored: baryx_core::IgnoredPairs,
    pending_moves: Vec<BodyMoveRecord3d<P>>,
    ids: Arc<Ids>,
    slots: PagedCowVec<BodySlot, 256>,
    shapes: PagedCowVec<ShapeSlot3d, 256>,
    users: PagedCowVec<u64, 512>,
    sets: Sets<P>,
    cold: Arc<Sets<P>>,

    #[cfg(feature = "articulation")]
    trees: trees::Trees<P>,
    continuous: Vec<BodyId>,
    custom: custom::Custom,
    passage: hooks::Passage,
    chunks: Arc<Chunks>,
    paths: Arc<crate::path::PathRegistry>,
    queue: Vec<query::streaming::Operation>,
    watermark: Option<(u64, u64, u64)>,
    links: Vec<Link>,
    contacts: Contacts,
    pending: PendingEvents,
    sensors: sensors::SensorTable,
}
impl<P: WorldPos3> State<P> {
    fn editable(&self, id: BodyId) -> Res<BodySlot> {
        let s = self.slot(id)?;
        if s.flags() & MOUNTED != 0 {
            return Err(BAD);
        }
        Ok(s)
    }
    fn slot(&self, id: BodyId) -> Res<BodySlot> {
        if !self.ids.body.is_valid(id.index, id.generation) {
            return Err(BAD);
        }
        self.slots.get(id.index as usize).copied().ok_or(BAD)
    }
    fn shape(&self, id: ShapeId) -> Res<&ShapeSlot3d> {
        self.shapes
            .get(id.index as usize)
            .filter(|s| s.id == id && !id.is_null())
            .ok_or(BAD)
    }
    fn by_index(&self, i: u32) -> &ShapeSlot3d {
        self.shapes.get(i as usize).expect("live proxy")
    }
    fn sim(&self, s: BodySlot) -> &BodySim3d<P> {
        let i = s.local_index as usize;
        match s.set_index {
            SET_AWAKE => &self.sets.awake_set.sims[i],
            SET_DISABLED => &self.cold.disabled_set.sims[i],
            SET_STATIC => &self.cold.static_set.sims[i],
            k => {
                &self.sets.sleeping_directory()[(k - FIRST_SLEEPING_SET) as usize]
                    .as_ref()
                    .expect("live island")
                    .bodies[i]
            }
        }
    }
    fn sim_mut(&mut self, s: BodySlot) -> &mut BodySim3d<P> {
        let i = s.local_index as usize;
        match s.set_index {
            SET_AWAKE => &mut self.sets.awake_set.sims[i],
            SET_DISABLED => &mut Arc::make_mut(&mut self.cold).disabled_set.sims[i],
            _ => &mut Arc::make_mut(&mut self.cold).static_set.sims[i],
        }
    }
    fn state(&self, s: BodySlot) -> BodyState3d {
        if s.set_index == SET_AWAKE {
            self.sets.awake_set.states[s.local_index as usize]
        } else {
            BodyState3d::default()
        }
    }
    fn bounds(&self, sh: &ShapeSlot3d) -> Aabb3 {
        let sim = self.sim(
            *self
                .slots
                .get(sh.owner.index as usize)
                .expect("shape owner"),
        );
        proxy_bounds(sim, sh.data(), self.config.speculative_distance)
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
    let a = d.shape.compute_aabb(pose(sim, sim.position, d));
    sim.position
        .conservative_world_aabb(Aabb3::new(a.min - pad, a.max + pad))
}
fn pose<P: WorldPos3>(s: &BodySim3d<P>, o: P, d: &ShapeDesc3d) -> Transform3 {
    if P::DOUBLE {
        return query::relative_instance(s, d, o.to_dvec3());
    }
    Transform3 {
        p: s.position.sub_to_f32(o) + s.rotation.rotate(d.local_transform.p),
        q: s.rotation * d.local_transform.q,
    }
}
#[derive(Default)]
struct Pools<P> {
    roots: Vec<Arc<SleepDirectory<P>>>,
    extension_backup: Vec<Vec<u8>>,
    writes: Vec<Option<(BodySim3d<P>, BodyState3d, u8)>>,
    plan: WritePlan,
    cow: CowPools,
    spare_cow: Option<CowPools>,
    cow_undo: Option<CowPoolUndo>,
    sleep: Vec<Arc<SleepingIslandSlab3d<P>>>,
    freezing: Vec<Arc<SleepingIslandSlab3d<P>>>,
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
type OwnerCheck = fn(&[u8], &dyn Fn(BodyId) -> bool) -> Res;
/// Shared implementation for the two supported position types.
pub struct World3dCore<P: WorldPos3> {
    s: State<P>,
    moves: Vec<BodyMoveRecord3d<P>>,
    staging: Vec<BodyMoveRecord3d<P>>,
    pools: Pools<P>,
    journal: Option<Box<CoreCheckpoint3d<P>>>,
    proxies_by_shape: Vec<Option<DynamicProxyId>>,
    awake: DynamicBvh4_3d,
    inactive: DynamicBvh4_3d,
    broad: Broad,
    finalized: Vec<Option<Finalized<P>>>,
    islands: PersistentIslandGraph,
    events: StepEvents,
    log: DeterminismLog,
    extensions: Vec<Box<dyn WorldExtension + Send + Sync>>,
    owner_checks: Vec<Option<OwnerCheck>>,
    session: StepSession,
    solver: solver::Scratch<P>,
    combiners: hooks::MaterialCombiners,
    profile: StepProfile3d,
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
            s: State {
                gravity: Vec3::new(0.0, -9.81, 0.0),
                ..Default::default()
            },
            pools: Default::default(),
            journal: None,
            proxies_by_shape: Vec::new(),
            awake: DynamicBvh4_3d::new(0.04),
            inactive: Default::default(),
            broad: Default::default(),
            finalized: Vec::new(),
            islands: Default::default(),
            events: Default::default(),
            log: Default::default(),
            extensions: Vec::new(),
            owner_checks: Vec::new(),
            session: StepSession::default(),
            solver: Default::default(),
            combiners: Default::default(),
            profile: Default::default(),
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
    /// Retire a registered extension and its owner validator together. Existing
    /// snapshots require the same extension topology to be restored.
    pub fn unregister_extension(&mut self, id: u32) -> Res {
        let index = self
            .extensions
            .binary_search_by_key(&id, |e| e.extension_id())
            .map_err(|_| PhysicsError::InvalidHandle)?;
        self.extensions.remove(index);
        self.owner_checks.remove(index);
        Ok(())
    }

    /// Empty world with Earth gravity along negative Y.
    pub fn new() -> Self {
        Self::default()
    }
    /// Build a world with validated parameters.
    pub fn try_with_config(gravity: Vec3, c: SolverConfig) -> Res<Self> {
        let mut w = Self::new();
        w.set_gravity(gravity)?;
        w.set_config(c)?;
        Ok(w)
    }
    /// Current step settings.
    pub fn config(&self) -> &SolverConfig {
        &self.s.config
    }
    /// Validate and apply solver settings.
    pub fn set_config(&mut self, c: SolverConfig) -> Res {
        c.validate()?;
        if self.limits.is_some() && self.s.config.speculative_distance != c.speculative_distance {
            for i in 0..self.s.ids.shape.high_water_mark() {
                let sh = self.s.by_index(i as u32);
                if sh.proxy_owner == ProxyOwner::Inactive {
                    self.shape_mut(sh.id)?;
                }
            }
        }
        if !c.enable_sleeping && self.s.config.enable_sleeping {
            self.wake_all()?;
        }
        let changed = self.s.config.speculative_distance != c.speculative_distance;
        self.s.config = c;
        if changed {
            self.refresh_all()?;
        }
        Ok(())
    }
    /// Gravity acceleration.
    pub fn gravity(&self) -> Vec3 {
        self.s.gravity
    }
    /// Update world gravity.
    pub fn set_gravity(&mut self, v: Vec3) -> Res {
        finite(v.is_finite())?;
        if self.s.gravity != v {
            self.wake_all()?;
            for body in &mut self.s.sets.awake_set.sims {
                body.sleep = 0.;
            }
            #[cfg(feature = "articulation")]
            self.s.trees.wake_all();
            self.s.gravity = v;
        }
        Ok(())
    }
    /// Runtime solver backend and width.
    pub fn provenance(&self) -> Provenance {
        runtime_provenance(solver_mode(self.s.config.simd_mode))
    }
    /// Completed fixed ticks.
    pub fn step_index(&self) -> u64 {
        self.s.tick
    }
    /// Number of live bodies.
    pub fn body_count(&self) -> usize {
        self.s.ids.body.live_count()
    }
    /// Number of dynamic awake bodies.
    pub fn awake_dynamic_body_count(&self) -> usize {
        self.s
            .sets
            .awake_set
            .sims
            .iter()
            .filter(|b| {
                self.s
                    .slot(b.id)
                    .is_ok_and(|s| s.body_type() == BodyType::Dynamic)
            })
            .count()
    }
    /// Last completed event stream.
    pub fn events(&self) -> &StepEvents {
        &self.events
    }
    /// Joint failures published by the last completed step.
    pub fn broken_joints(&self) -> &[JointBrokenEvent] {
        &self.events.broken_joints
    }
    /// Last diagnostic checkpoints, empty when tracing is off.
    pub fn last_determinism_log(&self) -> &DeterminismLog {
        &self.log
    }
    /// Current pose of a live body.
    pub fn body_transform(&self, id: BodyId) -> Option<BodyPose3d<P>> {
        let b = self.s.sim(self.s.slot(id).ok()?);
        Some(BodyPose3d {
            p: b.position,
            q: b.rotation,
        })
    }
    /// Linear and angular velocity.
    pub fn body_velocity(&self, id: BodyId) -> Option<(Vec3, Vec3)> {
        let v = self.s.state(self.s.slot(id).ok()?);
        Some((v.lin_vel, v.ang_vel))
    }
    /// Whether a body belongs to a host-managed static chunk.
    pub fn is_body_mounted(&self, id: BodyId) -> Option<bool> {
        Some(self.s.slot(id).ok()?.flags() & MOUNTED != 0)
    }
    /// Host metadata.
    pub fn body_user_data(&self, id: BodyId) -> Option<u64> {
        self.s.slot(id).ok()?;
        self.s.users.get(id.index as usize).copied()
    }
    /// Membership of the awake set.
    pub fn is_body_awake(&self, id: BodyId) -> Option<bool> {
        Some(self.s.slot(id).ok()?.set_index == SET_AWAKE)
    }
    /// Read an instance without exposing proxy internals.
    pub fn shape(&self, id: ShapeId) -> Option<&ShapeDesc3d> {
        self.s.shape(id).ok()?.desc.as_ref()
    }
    fn slot_mut(&mut self, i: u32) -> Res<&mut BodySlot> {
        pooled(
            &mut self.s.slots,
            i as usize,
            &mut self.pools.cow.body,
            self.limits.is_some(),
        )
    }
    fn shape_mut(&mut self, id: ShapeId) -> Res<&mut ShapeSlot3d> {
        pooled(
            &mut self.s.shapes,
            id.index as usize,
            &mut self.pools.cow.shape,
            self.limits.is_some(),
        )
    }
    // Split every required shared page before editing topology. A failed split
    // can leave an identical private page, but never a partially edited record.
    fn preflight_body(&mut self, id: BodyId) -> Res {
        if self.limits.is_none() {
            return Ok(());
        }
        let s = self.s.slot(id)?;
        let mut cursor = self.s.sim(s).head;
        self.slot_mut(id.index)?;
        while let Some(sh) = cursor {
            cursor = self.shape_mut(sh)?.next;
        }
        Ok(())
    }
    fn preflight_swap(&mut self, s: BodySlot) -> Res {
        if self.limits.is_none() {
            return Ok(());
        }
        let last = match s.set_index {
            SET_STATIC => self.s.cold.static_set.sims.last(),
            SET_DISABLED => self.s.cold.disabled_set.sims.last(),
            SET_AWAKE => self.s.sets.awake_set.sims.last(),
            _ => None,
        };
        if let Some(b) = last {
            self.slot_mut(b.id.index)?;
        }
        Ok(())
    }
    fn preflight_creates(&mut self, count: usize) -> Res {
        if self.limits.is_none() || count == 0 {
            return Ok(());
        }
        for i in next_indices(&self.s.ids.body).take(count) {
            pooled(&mut self.s.slots, i, &mut self.pools.cow.body, true)?;
            pooled(&mut self.s.users, i, &mut self.pools.cow.user, true)?;
        }
        Ok(())
    }
    fn preflight_attach(&mut self, id: BodyId) -> Res {
        if self.limits.is_none() {
            return Ok(());
        }
        self.slot_mut(id.index)?;
        let i = next_indices(&self.s.ids.shape).next().ok_or(BAD)?;
        pooled(&mut self.s.shapes, i, &mut self.pools.cow.shape, true)?;
        Ok(())
    }
    fn put(&mut self, mut s: BodySlot, b: BodySim3d<P>, state: BodyState3d) -> Res {
        let i = b.id.index;
        s.local_index = match s.set_index {
            SET_STATIC => Arc::make_mut(&mut self.s.cold).static_set.push(i, b),
            SET_DISABLED => Arc::make_mut(&mut self.s.cold).disabled_set.push(i, b),
            _ => {
                // Moving kinematic endpoints share the component time grid,
                // but remain read-only during impulse scatter.
                self.broad.relink = true;
                self.islands.try_add_body(i, true)?;
                if s.body_type() == BodyType::Kinematic || s.flags() & body_flags::IS_BULLET != 0 {
                    let index = self.s.continuous.partition_point(|&id| id < b.id);
                    self.s.continuous.insert(index, b.id);
                }
                self.s.sets.awake_set.push(i, b, state)
            }
        };
        *self.slot_mut(i)? = s;
        Ok(())
    }
    fn take(&mut self, s: BodySlot) -> Res {
        let i = s.local_index;
        let swap = match s.set_index {
            SET_STATIC => Arc::make_mut(&mut self.s.cold).static_set.swap_remove(i),
            SET_DISABLED => Arc::make_mut(&mut self.s.cold).disabled_set.swap_remove(i),
            _ => {
                let id = self.s.sim(s).id;
                self.islands.remove_body(id.index);
                if let Ok(k) = self.s.continuous.binary_search(&id) {
                    self.s.continuous.remove(k);
                }
                self.s.sets.awake_set.swap_remove(i)
            }
        };
        if let Some((id, k)) = swap {
            self.slot_mut(id)?.local_index = k;
        }
        Ok(())
    }
    /// Allocate a generational body handle.
    pub fn create_body(&mut self, d: BodyDesc3d<P>) -> Res<BodyId> {
        let rotation = validate_body(&d)?;
        if self.limits.is_some_and(|v| self.body_count() >= v.0) {
            return Err(PhysicsError::CapacityExceeded);
        }
        self.preflight_creates(1)?;
        if self.s.ids.body.next_slot() >= baryx_core::MAX_DENSE_SLOTS {
            return Err(PhysicsError::CapacityExceeded);
        }
        let (i, g) = Arc::make_mut(&mut self.s.ids).body.try_alloc()?;
        let id = BodyId::from_raw(i, g);
        let k = i as usize;
        if k >= self.s.slots.len() {
            self.s.slots.push(Default::default());
            self.s.users.push(0);
        }
        *pooled(
            &mut self.s.users,
            k,
            &mut self.pools.cow.user,
            self.limits.is_some(),
        )? = d.user_data;
        let mut slot = BodySlot::default();
        slot.set_body_type(d.body_type);
        slot.set_alive(true);
        slot.set_flags(
            (u32::from(d.enable_sleep) * body_flags::ENABLE_SLEEP)
                | (u32::from(d.is_bullet) * body_flags::IS_BULLET),
        );
        let bits = d.locked_axes.0 | if d.fixed_rotation { 56 } else { 0 };
        slot.set_locked_axes(LockedAxes3d(bits));
        slot.set_index = if d.body_type == BodyType::Static {
            SET_STATIC
        } else {
            SET_AWAKE
        };
        self.put(
            slot,
            BodySim3d {
                id,
                position: d.position,
                rotation,
                gravity_scale: d.gravity_scale,
                linear_damping: flush_subnormal_f32(d.linear_damping),
                angular_damping: flush_subnormal_f32(d.angular_damping),
                steps: d.extra_substeps,
                iters: d.extra_solver_iterations,
                ..Default::default()
            },
            BodyState3d {
                lin_vel: mask(d.linear_velocity, bits),
                ang_vel: mask(d.angular_velocity, bits >> 3),
                ..Default::default()
            },
        )?;
        if d.start_asleep {
            self.freeze_single(id)?;
        }
        Ok(id)
    }
    fn proxy(&mut self, id: ShapeId, insert: bool) -> Res {
        self.set_proxy(id, |state, shape| insert.then(|| state.bounds(shape)))
    }
    fn set_proxy(
        &mut self,
        id: ShapeId,
        bounds: impl FnOnce(&State<P>, &ShapeSlot3d) -> Option<Aabb3>,
    ) -> Res {
        let sh = self.s.shape(id)?;
        let slot = self.s.slot(sh.owner)?;
        let awake = slot.set_index == SET_AWAKE;
        let filter = sh.data().filter;
        let p = self.proxies_by_shape[id.index as usize];
        let old_owner = sh.proxy_owner;
        let plane = matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_));
        let empty = sh.data().shape.is_empty();
        let bounds = bounds(&self.s, sh);
        let register = plane && bounds.is_some() && slot.set_index == SET_STATIC;
        let bounds = bounds.filter(|_| !plane && !empty);
        let disabled = slot.set_index == SET_DISABLED;
        // Private pages record inactive proxy edits for rollback, even if ownership stays fixed.
        let owner = if bounds.is_none() || disabled {
            ProxyOwner::Disabled
        } else if awake {
            ProxyOwner::Awake
        } else {
            ProxyOwner::Inactive
        };
        if owner != old_owner || owner == ProxyOwner::Inactive {
            self.shape_mut(id)?;
        }
        if !awake {
            self.broad.cold_changed = true;
        }
        let tree = if awake {
            &mut self.awake
        } else {
            &mut self.inactive
        };
        // An escaped proxy is already queued for rediscovery. A contained
        // edit must requeue it too because invalidation retired its pair edges.
        let keep = if let Some(p) = p {
            if let Some(bounds) = bounds
                && tree.proxy(p).is_some_and(|old| old.filter == filter)
            {
                if !tree.try_update_proxy(p, bounds, Vec3::ZERO)? {
                    tree.mark_proxy_moved(p)?;
                }
                true
            } else {
                tree.remove_proxy(p);
                false
            }
        } else {
            false
        };
        let new = if keep {
            p
        } else if let Some(bounds) = bounds
            && !disabled
        {
            Some(tree.insert_proxy(bounds, Vec3::ZERO, filter, id.index, id.raw())?)
        } else {
            None
        };
        self.proxies_by_shape[id.index as usize] = new;
        self.s.register_plane(id, register);
        if owner != old_owner || owner == ProxyOwner::Inactive {
            self.shape_mut(id)?.proxy_owner = owner;
        }
        self.dirty = true;
        Ok(())
    }
    fn proxies(&mut self, slot: BodySlot, insert: bool) -> Res {
        let mut next = self.s.sim(slot).head;
        while let Some(id) = next {
            next = self.s.shape(id)?.next;
            self.proxy(id, insert)?;
        }
        Ok(())
    }
    fn refresh_all(&mut self) -> Res {
        if self.limits.is_some() {
            for i in 0..self.s.shapes.len() {
                let sh = self.s.by_index(i as u32);
                if !sh.id.is_null() && sh.proxy_owner == ProxyOwner::Inactive {
                    self.shape_mut(sh.id)?;
                }
            }
        }
        self.cold_scans += 1;
        for i in 0..self.s.shapes.len() {
            let id = self.s.by_index(i as u32).id;
            if !id.is_null() && self.s.slot(self.s.by_index(i as u32).owner)?.flags() & MOUNTED == 0
            {
                self.proxy(id, true)?;
            }
        }
        Ok(())
    }
    // Evaluate the proposed list in its final traversal order, without publishing
    // handles or changing the old mass, cached contacts or proxy tree.
    fn proposed_mass(
        &self,
        s: BodySlot,
        ty: BodyType,
        replace: Option<ShapeId>,
        new: Option<&ShapeDesc3d>,
    ) -> Res<(Vec3, f32, SymMat3)> {
        if ty != BodyType::Dynamic {
            return Ok((Vec3::ZERO, 0., SymMat3::ZERO));
        }
        let mut m = 0.;
        let mut center = Vec3::ZERO;
        let mut inertia = SymMat3::ZERO;
        let mut include = |d: &ShapeDesc3d| -> Res {
            if d.shape.is_concave() {
                return Err(PhysicsError::ConcaveDynamicBody);
            }
            if d.is_sensor && d.density == 0. {
                return Ok(());
            }
            let props = d.shape.compute_mass_properties(d.density);
            finite(
                props.mass.is_finite() && finite_tensor(props.inertia) && props.center.is_finite(),
            )?;
            check(props.mass > 0. && props.inv_mass.is_finite())?;

            if d.is_sensor {
                return Ok(());
            }
            let q = d.local_transform.q;
            let c = d.local_transform.p + q.rotate(props.center);
            let total = m + props.mass;
            finite(total.is_finite())?;
            let delta = c - center;
            let ratio = props.mass / total;
            inertia = inertia + SymMat3::rotate_sym(Mat3::from_quat(q), props.inertia);
            if m > 0. {
                inertia = inertia + parallel(delta, m * ratio);
            }
            center += delta * ratio;
            m = total;
            Ok(())
        };
        if replace.is_none()
            && let Some(d) = new
        {
            include(d)?;
        }
        let mut cursor = self.s.sim(s).head;
        while let Some(id) = cursor {
            let sh = self.s.shape(id)?;
            cursor = sh.next;
            if replace == Some(id) {
                if let Some(d) = new {
                    include(d)?;
                }
            } else {
                include(sh.data())?;
            }
        }
        if m == 0. {
            return Ok((center, 0., inertia));
        }
        finite(self.shifted_velocity(s, center).is_finite())?;
        let inv = 1. / m;
        finite(center.is_finite() && finite_tensor(inertia) && inv.is_finite())?;
        let sim = self.s.sim(s);
        finite(valid_pos(sim.position.add_f32(sim.rotation.rotate(center))))?;
        let inverse = inertia.inverse_or_zero();
        finite(finite_tensor(inverse))?;
        check(
            inv > 0.
                && [inertia, inverse]
                    .into_iter()
                    .all(|i| i.xx > 0. && i.yy > 0. && i.zz > 0.),
        )?;
        Ok((center, inv, inertia))
    }
    fn reset_links(&mut self, id: BodyId) {
        for l in &mut self.s.links {
            if l.desc.body_a == id || l.desc.body_b == id {
                // Editing mass or fixtures only invalidates warm impulses.
                l.cache = Cache {
                    phase: l.cache.phase,
                    ..Default::default()
                };
            }
        }
    }
    fn shifted_velocity(&self, s: BodySlot, center: Vec3) -> Vec3 {
        let b = self.s.sim(s);
        let v = self.s.state(s);
        mask(
            v.lin_vel + v.ang_vel.cross(b.rotation.rotate(center - b.center)),
            s.locked_axes().0,
        )
    }
    fn clear_mass_override(&mut self, id: BodyId) {
        if let Ok(i) = self.s.ids.overrides.binary_search_by_key(&id, |x| x.0) {
            Arc::make_mut(&mut self.s.ids).overrides.remove(i);
        }
    }
    fn commit_mass(&mut self, s: BodySlot, mass: (Vec3, f32, SymMat3)) {
        let old = self.s.sim(s);
        let changed =
            s.body_type() == BodyType::Dynamic && (old.center, old.inv_mass, old.inertia) != mass;
        let empty = changed && mass.1 == 0.;
        if changed && s.set_index == SET_AWAKE {
            if empty {
                let state = &mut self.s.sets.awake_set.states[s.local_index as usize];
                state.lin_vel = Vec3::ZERO;
                state.ang_vel = Vec3::ZERO;
            } else if old.center != mass.0 {
                self.s.sets.awake_set.states[s.local_index as usize].lin_vel =
                    self.shifted_velocity(s, mass.0);
            }
        }
        let b = self.s.sim_mut(s);
        if empty {
            b.force = Vec3::ZERO;
            b.torque = Vec3::ZERO;
        }
        (b.center, b.inv_mass, b.inertia) = mass;
        let id = b.id;
        if changed {
            self.s.contacts.reset_body_impulses(id);
        }
        self.reset_links(id);
    }
    fn validate_bounds(&self, b: &BodySim3d<P>, d: &ShapeDesc3d) -> Res<Aabb3> {
        if matches!(d.shape.baked(), Shape3d::HalfSpace(_)) || d.shape.is_empty() {
            return Ok(Aabb3::EMPTY);
        }
        let bounds = proxy_bounds(b, d, self.s.config.speculative_distance);
        finite(bounds.min.is_finite() && bounds.max.is_finite())?;
        if !bounds.intersects(bounds) {
            return Err(PhysicsError::DegenerateShape);
        }
        Ok(bounds)
    }
    fn validate_pose(&self, b: &BodySim3d<P>, p: P, q: Quat) -> Res {
        let next = BodySim3d {
            position: p,
            rotation: q,
            ..*b
        };
        finite(valid_pos(next.com()))?;
        let mut cursor = b.head;
        while let Some(i) = cursor {
            let sh = self.s.shape(i)?;
            self.validate_bounds(&next, sh.data())?;
            cursor = sh.next;
        }
        Ok(())
    }
    /// Attach an independently filtered shape.
    pub fn attach_shape(&mut self, owner: BodyId, d: ShapeDesc3d) -> Res<ShapeId> {
        self.attach_instance(owner, d, true)
    }
    fn attach_instance(
        &mut self,
        owner: BodyId,
        mut d: ShapeDesc3d,
        standalone: bool,
    ) -> Res<ShapeId> {
        let s = self.s.editable(owner)?;
        validate_shape(&mut d, s.body_type())?;
        if self
            .limits
            .is_some_and(|v| self.s.ids.shape.live_count() >= v.1)
        {
            return Err(PhysicsError::CapacityExceeded);
        }
        let bounds = self.validate_bounds(self.s.sim(s), &d)?;
        let mass = self.proposed_mass(s, s.body_type(), None, Some(&d))?;
        if standalone && s.set_index == SET_STATIC {
            self.plan_static_shape(*self.s.sim(s), &d)?;
            // Building an initial scene must preserve explicitly parked bodies
            // regardless of whether the floor or the stack was inserted first.
            if self.s.tick == 0
                && !matches!(d.shape.baked(), Shape3d::HalfSpace(_))
                && !d.shape.is_empty()
            {
                self.broad
                    .static_wakes
                    .retain(|id| self.s.slot(*id).is_ok_and(|s| self.s.sim(s).sleep > 0.));
            }
        }
        self.preflight_attach(owner)?;
        if standalone && s.set_index == SET_STATIC {
            self.commit_wakes()?;
        }
        let parked = s.set_index >= FIRST_SLEEPING_SET && self.s.sim(s).sleep == 0.;
        if !parked {
            self.wake_body(owner)?;
        }
        if standalone && !parked && s.set_index != SET_STATIC {
            self.wake_dependents(owner)?;
        }
        let s = self.s.slot(owner)?;
        if self.s.ids.shape.next_slot() >= baryx_core::MAX_DENSE_SLOTS {
            return Err(PhysicsError::CapacityExceeded);
        }
        let (i, g) = Arc::make_mut(&mut self.s.ids).shape.try_alloc()?;
        let id = ShapeId::from_raw(i, g);
        if i as usize >= self.s.shapes.len() {
            self.s.shapes.push(Default::default());
        }
        if self.proxies_by_shape.len() <= i as usize {
            self.proxies_by_shape.resize(i as usize + 1, None);
        }
        self.clear_mass_override(owner);
        self.s.sensors.register(id, d.is_sensor);
        let next = self.s.sim(s).head;
        *self.shape_mut(id)? = ShapeSlot3d {
            sqrt_friction: sqrt_f32(d.friction),
            desc: Some(d),
            id,
            owner,
            next,
            proxy_owner: ProxyOwner::Disabled,
        };
        if parked {
            let slab = self.s.sets.sleeping_set_mut(s.set_index).ok_or(BAD)?;
            let body = &mut slab.bodies[s.local_index as usize];
            body.head = Some(id);
            let changed = (body.center, body.inv_mass, body.inertia) != mass;
            (body.center, body.inv_mass, body.inertia) = mass;
            if changed {
                slab.contacts.reset_body_impulses(owner);
                self.reset_links(owner);
            }
        } else {
            self.s.sim_mut(s).head = Some(id);
        }
        self.slot_mut(owner.index)?.shape_count += 1;
        if standalone {
            if !parked {
                self.commit_mass(s, mass);
            }
            self.set_proxy(id, |_, _| Some(bounds))?;
        }
        Ok(id)
    }
    /// Remove a shape and enqueue its final lifecycle transitions.
    pub fn detach_shape(&mut self, id: ShapeId) -> Res {
        let owner = self.s.shape(id)?.owner;
        let s = self.s.editable(owner)?;
        let mass = self.proposed_mass(s, s.body_type(), Some(id), None)?;
        if s.set_index == SET_STATIC {
            self.broad.static_wakes.clear();
        }
        self.preflight_body(owner)?;
        self.invalidate(owner, Some(id))?;
        let s = self.s.slot(owner)?;
        self.proxy(id, false)?;
        let next = self.s.shape(id)?.next;
        let mut cursor = self.s.sim(s).head;
        if cursor == Some(id) {
            self.s.sim_mut(s).head = next;
        } else {
            while let Some(i) = cursor {
                cursor = self.s.shape(i)?.next;
                if cursor == Some(id) {
                    self.shape_mut(i)?.next = next;
                    break;
                }
            }
        }
        self.s.passage.detach(id, owner);
        Arc::make_mut(&mut self.s.ids).compounds.detach(owner, id);
        self.clear_mass_override(owner);
        self.s.sensors.register(id, false);
        *self.shape_mut(id)? = Default::default();
        Arc::make_mut(&mut self.s.ids)
            .shape
            .free(id.index, id.generation);
        self.slot_mut(owner.index)?.shape_count -= 1;
        self.commit_mass(s, mass);
        Ok(())
    }
    fn edit(&mut self, id: ShapeId, f: impl FnOnce(&mut ShapeDesc3d)) -> Res {
        let sh = self.s.shape(id)?;
        let owner = sh.owner;
        let mut d = sh.data().clone();
        f(&mut d);
        let s = self.s.editable(owner)?;
        validate_shape(&mut d, s.body_type())?;
        self.validate_bounds(self.s.sim(s), &d)?;
        let mass = self.proposed_mass(s, s.body_type(), Some(id), Some(&d))?;
        if s.set_index == SET_STATIC {
            self.plan_static_shape(*self.s.sim(s), &d)?;
        }
        self.preflight_body(owner)?;
        self.invalidate(owner, Some(id))?;
        self.clear_mass_override(owner);
        self.s.sensors.register(id, d.is_sensor);
        let slot = self.shape_mut(id)?;
        slot.sqrt_friction = sqrt_f32(d.friction);
        slot.desc = Some(d);
        self.commit_mass(self.s.slot(owner)?, mass);
        self.proxy(id, true)
    }
    /// Replace geometry while preserving the handle.
    pub fn replace_shape(&mut self, id: ShapeId, shape: Shape3d) -> Res {
        check(
            !matches!(shape.baked(), Shape3d::HalfSpace(_) | Shape3d::Empty(_))
                || !self
                    .s
                    .ids
                    .compounds
                    .0
                    .iter()
                    .any(|b| b.shapes.iter().flatten().any(|&x| x == id)),
        )?;
        self.edit(id, |d| d.shape = shape)?;
        self.s.passage.detach(id, self.s.shape(id)?.owner);
        Ok(())
    }
    /// Update local pose.
    pub fn set_shape_local_transform(&mut self, id: ShapeId, t: Transform3) -> Res {
        self.edit(id, |d| d.local_transform = t)
    }
    /// Update layer masks.
    pub fn set_shape_filter(&mut self, id: ShapeId, f: CollisionFilter) -> Res {
        self.edit(id, |d| d.filter = f)
    }
    /// Toggle sensor response.
    pub fn set_shape_sensor(&mut self, id: ShapeId, v: bool) -> Res {
        check(!v || !self.s.passage.surfaces.iter().any(|s| s.0 == id))?;
        self.edit(id, |d| d.is_sensor = v)
    }
    /// Update friction, restitution and resistance lengths.
    pub fn set_shape_material(
        &mut self,
        id: ShapeId,
        friction: f32,
        restitution: f32,
        twist: f32,
        rolling: f32,
    ) -> Res {
        let shape = self.s.shape(id)?;
        let owner = shape.owner;
        let mut d = shape.data().clone();
        d.friction = friction;
        d.restitution = restitution;
        d.twist_resistance = twist;
        d.rolling_resistance = rolling;
        validate_shape(&mut d, self.s.editable(owner)?.body_type())?;
        self.preflight_body(owner)?;
        self.plan_dependents(owner)?;
        self.wake_body(owner)?;
        self.wake_dependents(owner)?;
        let sh = self.shape_mut(id)?;
        sh.sqrt_friction = sqrt_f32(friction);
        sh.desc = Some(d);
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Set volumetric density and recompute inertia.
    pub fn set_shape_density(&mut self, id: ShapeId, v: f32) -> Res {
        self.edit(id, |d| d.density = v)
    }
    /// Update a shape's friction and restitution combine rules and wake dependent bodies.
    pub fn set_shape_combine_rules(
        &mut self,
        id: ShapeId,
        friction: CoefficientCombineRule,
        restitution: CoefficientCombineRule,
    ) -> Res {
        let shape = self.s.shape(id)?;
        let owner = shape.owner;
        self.s.editable(owner)?;
        let mut d = shape.data().clone();
        d.friction_combine_rule = friction;
        d.restitution_combine_rule = restitution;
        self.preflight_body(owner)?;
        self.plan_dependents(owner)?;
        self.wake_body(owner)?;
        self.wake_dependents(owner)?;
        self.shape_mut(id)?.desc = Some(d);
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Returns a shape's `(friction_combine_rule, restitution_combine_rule)`.
    pub fn shape_combine_rules(
        &self,
        id: ShapeId,
    ) -> Option<(CoefficientCombineRule, CoefficientCombineRule)> {
        let d = self.shape(id)?;
        Some((d.friction_combine_rule, d.restitution_combine_rule))
    }
    fn wake_for_material_change(&mut self) -> Res {
        self.wake_all()?;
        for body in &mut self.s.sets.awake_set.sims {
            body.sleep = 0.;
        }
        #[cfg(feature = "articulation")]
        self.s.trees.wake_all();
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Install or clear a world-level custom friction combiner callback.
    ///
    /// Returns false without changing the rule if waking fails.
    /// Takes precedence over per-shape [`CoefficientCombineRule`] and runs before
    /// [`PhysicsHooks3d::modify_solver_contacts`]. Wakes sleeping islands and articulation trees.
    pub fn set_friction_combiner(&mut self, combiner: Option<MaterialCombiner3d>) -> bool {
        self.try_set_friction_combiner(combiner).is_ok()
    }
    /// Install the friction rule only after all required islands can wake.
    pub fn try_set_friction_combiner(&mut self, combiner: Option<MaterialCombiner3d>) -> Res {
        self.wake_for_material_change()?;
        self.combiners.friction = combiner;
        Ok(())
    }
    /// Returns the active world-level custom friction combiner, if any.
    pub fn friction_combiner(&self) -> Option<MaterialCombiner3d> {
        self.combiners.friction
    }
    /// Install or clear a world-level custom restitution combiner callback.
    ///
    /// Returns false without changing the rule if waking fails.
    /// Takes precedence over per-shape [`CoefficientCombineRule`] and runs before
    /// [`PhysicsHooks3d::modify_solver_contacts`]. Wakes sleeping islands and articulation trees.
    pub fn set_restitution_combiner(&mut self, combiner: Option<MaterialCombiner3d>) -> bool {
        self.try_set_restitution_combiner(combiner).is_ok()
    }
    /// Install the restitution rule only after all required islands can wake.
    pub fn try_set_restitution_combiner(&mut self, combiner: Option<MaterialCombiner3d>) -> Res {
        self.wake_for_material_change()?;
        self.combiners.restitution = combiner;
        Ok(())
    }
    /// Returns the active world-level custom restitution combiner, if any.
    pub fn restitution_combiner(&self) -> Option<MaterialCombiner3d> {
        self.combiners.restitution
    }
    /// Register an immutable cubic Hermite spline path for use with [`PathConstraint3d`].
    pub fn register_path(&mut self, path: Arc<PathConstraintPathHermite3d>) -> Res<PathId> {
        Arc::make_mut(&mut self.s.paths).register(path)
    }
    /// Unregister a spline path that is no longer referenced by any live joint.
    pub fn unregister_path(&mut self, id: PathId) -> Res {
        if self.s.paths.get(id).is_none() {
            return Err(BAD);
        }
        let in_use = self
            .s
            .links
            .iter()
            .chain(
                self.s
                    .sets
                    .sleeping_directory()
                    .iter()
                    .flatten()
                    .flat_map(|slab| &slab.joints),
            )
            .any(|j| matches!(j.desc.kind, JointKind3d::Path(pc) if pc.path_id == id));
        if in_use {
            return Err(PhysicsError::InvalidParameter);
        }
        Arc::make_mut(&mut self.s.paths).unregister(id)
    }
    /// Look up a registered cubic Hermite spline path by handle.
    pub fn path(&self, id: PathId) -> Option<&Arc<PathConstraintPathHermite3d>> {
        self.s.paths.get(id)
    }
    /// Update the along-path motor on a live [`JointKind3d::Path`] joint without resetting its
    /// perpendicular rail warm starts or current path fraction.
    pub fn set_path_motor(&mut self, id: JointId, motor: Option<PathMotor3d>) -> Res {
        let mut d = *self.joint_desc(id).ok_or(BAD)?;
        let JointKind3d::Path(pc) = &mut d.kind else {
            return Err(PhysicsError::InvalidParameter);
        };
        pc.motor = motor;
        let checked_pc = *pc;
        d.validate()?;
        let path = self.s.paths.get(checked_pc.path_id).ok_or(BAD)?;
        checked_pc.validate_against_path(path)?;
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let idx = self.joint_index(id)?;
        let link = &mut self.s.links[idx];
        link.desc.kind = d.kind;
        if motor.is_none() {
            link.cache.rows[2] = 0.0;
        }
        Ok(())
    }
    /// Returns the last solved path fraction for a live [`JointKind3d::Path`] joint.
    pub fn path_joint_fraction(&self, id: JointId) -> Option<f32> {
        self.s
            .links
            .iter()
            .chain(
                self.s
                    .sets
                    .sleeping_directory()
                    .iter()
                    .flatten()
                    .flat_map(|slab| &slab.joints),
            )
            .find(|j| j.id == id && matches!(j.desc.kind, JointKind3d::Path(_)))
            .map(|j| j.cache.phase)
    }
    /// Locally modifies a rectangular window of [`HeightField3d`] (or `Scaled(HeightField3d)`)
    /// sample heights in place (copy-on-write for rollback snapshots), refits affected BVH4
    /// bounds, refreshes broadphase proxies, and wakes sleeping dynamic bodies overlapping the
    /// modified region.
    pub fn modify_heightfield_samples(
        &mut self,
        shape_id: ShapeId,
        start_row: u32,
        start_col: u32,
        rows: u32,
        cols: u32,
        heights: &[f32],
    ) -> Res {
        let sh = self.s.shape(shape_id)?;
        let owner = sh.owner;
        let slot = self.s.editable(owner)?;
        let sim = *self.s.sim(slot);
        let filter = sh.data().filter;
        let local_tf = sh.data().local_transform;
        let hf = match &sh.data().shape {
            Shape3d::HeightField(hf) => hf,
            Shape3d::Scaled(sc) => match sc.shape() {
                Shape3d::HeightField(hf) => hf,
                _ => return Err(PhysicsError::InvalidParameter),
            },
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let Some((local_dirty, new_local_bounds)) =
            hf.preflight_modify_samples(start_row, start_col, rows, cols, heights)?
        else {
            return Ok(());
        };
        self.commit_terrain_hot_update(
            shape_id,
            owner,
            slot,
            sim,
            filter,
            local_tf,
            &[local_dirty],
            new_local_bounds,
            |desc| match &mut desc.shape {
                Shape3d::HeightField(hf_arc) => {
                    Arc::make_mut(hf_arc)
                        .try_modify_samples(start_row, start_col, rows, cols, heights)?;
                    Ok(())
                }
                Shape3d::Scaled(sc_arc) => {
                    Arc::make_mut(sc_arc).try_modify_heightfield_samples(
                        start_row, start_col, rows, cols, heights,
                    )?;
                    Ok(())
                }
                _ => Err(PhysicsError::InvalidParameter),
            },
        )
    }
    /// Locally modifies solid/empty occupancy of [`VoxelGrid3d`] (or `Scaled(VoxelGrid3d)`) cells
    /// in place (copy-on-write for rollback snapshots), refits affected BVH4 blocks, refreshes
    /// broadphase proxies, and wakes sleeping dynamic bodies overlapping each modified cluster.
    pub fn modify_voxel_cells(&mut self, shape_id: ShapeId, edits: &[([u32; 3], bool)]) -> Res {
        let sh = self.s.shape(shape_id)?;
        let owner = sh.owner;
        let slot = self.s.editable(owner)?;
        let sim = *self.s.sim(slot);
        let filter = sh.data().filter;
        let local_tf = sh.data().local_transform;
        let vg = match &sh.data().shape {
            Shape3d::Voxels(vg) => vg,
            Shape3d::Scaled(sc) => match sc.shape() {
                Shape3d::Voxels(vg) => vg,
                _ => return Err(PhysicsError::InvalidParameter),
            },
            _ => return Err(PhysicsError::InvalidParameter),
        };
        let Some((dirty_regions, new_local_bounds)) = vg.preflight_modify_cells(edits)? else {
            return Ok(());
        };
        self.commit_terrain_hot_update(
            shape_id,
            owner,
            slot,
            sim,
            filter,
            local_tf,
            &dirty_regions,
            new_local_bounds,
            |desc| match &mut desc.shape {
                Shape3d::Voxels(vg_arc) => {
                    Arc::make_mut(vg_arc).try_modify_cells(edits)?;
                    Ok(())
                }
                Shape3d::Scaled(sc_arc) => {
                    Arc::make_mut(sc_arc).try_modify_voxel_cells(edits)?;
                    Ok(())
                }
                _ => Err(PhysicsError::InvalidParameter),
            },
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn commit_terrain_hot_update(
        &mut self,
        shape_id: ShapeId,
        owner: BodyId,
        slot: BodySlot,
        sim: BodySim3d<P>,
        filter: CollisionFilter,
        local_tf: Transform3,
        dirty_regions: &[Aabb3],
        new_local_bounds: Aabb3,
        mutate: impl FnOnce(&mut ShapeDesc3d) -> Res,
    ) -> Res {
        let tf = Transform3 {
            p: sim.rotation.rotate(local_tf.p),
            q: sim.rotation * local_tf.q,
        };
        let transform_aabb = |local: Aabb3| -> Aabb3 {
            let mut out = Aabb3::EMPTY;
            for x in [local.min.x, local.max.x] {
                for y in [local.min.y, local.max.y] {
                    for z in [local.min.z, local.max.z] {
                        let pt = tf.transform_point(Vec3::new(x, y, z));
                        out = out.union(Aabb3::new(pt, pt));
                    }
                }
            }
            out
        };
        // Validate proposed world bounds BEFORE mutating any terrain state.
        let proposed_rel = transform_aabb(new_local_bounds);
        let pad_proxy = Vec3::splat(self.s.config.speculative_distance * 0.5);
        let proposed_world = sim.position.conservative_world_aabb(Aabb3::new(
            proposed_rel.min - pad_proxy,
            proposed_rel.max + pad_proxy,
        ));
        finite(proposed_world.min.is_finite() && proposed_world.max.is_finite())?;
        if !proposed_world.intersects(proposed_world) {
            return Err(PhysicsError::DegenerateShape);
        }

        self.broad.static_wakes.clear();
        if slot.set_index != SET_DISABLED {
            let pad = Vec3::splat(max_f32(self.s.config.speculative_distance, 0.05));
            let has_sleeping = !self.s.sets.sleeping_directory().is_empty();
            if has_sleeping && self.broad.cold_changed {
                self.inactive.flush_sparse_bounds();
            }
            for &local_dirty in dirty_regions {
                if !local_dirty.intersects(local_dirty) {
                    continue;
                }
                let rel = transform_aabb(local_dirty);
                let rel_padded = Aabb3::new(rel.min - pad, rel.max + pad);
                let world_box = sim.position.conservative_world_aabb(rel_padded);
                finite(world_box.min.is_finite() && world_box.max.is_finite())?;
                if has_sleeping {
                    self.inactive.snapshot().query_aabb_with(
                        world_box,
                        filter,
                        self.s.config.simd_mode,
                        |i| {
                            let other = self.s.by_index(i);
                            if let Ok(other_slot) = self.s.slot(other.owner)
                                && other_slot.set_index >= FIRST_SLEEPING_SET
                                && filter.matches(other.data().filter)
                                && self.s.bounds(other).intersects(world_box)
                            {
                                // Re-verify exact overlap in shared local origin (`sim.position`)
                                // for `World3dF64` far-origin wake parity.
                                let other_sim = self.s.sim(other_slot);
                                let other_rel = other.data().shape.compute_aabb(pose(
                                    other_sim,
                                    sim.position,
                                    other.data(),
                                ));
                                if other_rel.intersects(rel_padded) {
                                    self.broad.static_wakes.push(other.owner);
                                }
                            }
                        },
                    );
                }
            }
            self.plan_wakes()?;
        }
        self.preflight_body(owner)?;
        if slot.set_index != SET_STATIC && slot.set_index != SET_DISABLED {
            self.preflight_wake(owner)?;
        }
        // Mutate terrain directly in place (true CoW; avoids cloning ShapeDesc3d beforehand).
        mutate(self.shape_mut(shape_id)?.desc.as_mut().ok_or(BAD)?)?;
        if slot.set_index != SET_DISABLED {
            if slot.set_index != SET_STATIC {
                self.wake_body(owner)?;
            }
            self.commit_wakes()?;
            self.retire_contacts(owner, Some(shape_id));
            self.solver.invalidate_plan();
            self.proxy(shape_id, true)?;
            self.publish()?;
            self.epoch = self.epoch.wrapping_add(1);
            self.epoch_kind = QueryEpoch3d::Synced;
        }
        Ok(())
    }
    /// Retire a body, its joints, and every attached instance.
    pub fn destroy_body(&mut self, id: BodyId) -> Res {
        self.teardown_with_slot(id, self.s.editable(id)?)
    }
    // Also used by chunk unmount. Gather the complete write set before
    // changing ownership, waking supports or retiring a single handle.
    fn teardown(&mut self, id: BodyId) -> Res {
        self.teardown_with_slot(id, self.s.slot(id)?)
    }
    fn teardown_with_slot(&mut self, id: BodyId, slot: BodySlot) -> Res {
        self.solver.invalidate_plan();
        if slot.set_index == SET_STATIC {
            self.collect_static_body(*self.s.sim(slot))?;
        } else {
            self.broad.static_wakes.clear();
        }
        if let Some(keys) = self.broad.supports.get(id.index as usize) {
            self.broad.static_wakes.extend_from_slice(keys);
        }
        self.broad.static_wakes.sort_unstable();
        self.broad.static_wakes.dedup();
        if self.limits.is_some() {
            let mut plan = ::core::mem::take(&mut self.pools.plan);
            plan.clear();
            plan.body(&self.s, self.s.sim(slot))?;
            plan.wake(&self.s, slot)?;
            for &key in &self.broad.static_wakes {
                plan.wake(&self.s, self.s.slot(key)?)?;
            }
            let tail = match slot.set_index {
                SET_STATIC => self.s.cold.static_set.sims.last(),
                SET_DISABLED => self.s.cold.disabled_set.sims.last(),
                SET_AWAKE => self.s.sets.awake_set.sims.last(),
                // Waking appends the entire island, including the swap tail.
                _ => None,
            };
            if let Some(b) = tail {
                plan.slot(b.id);
            }
            let result = plan.check(self);
            self.pools.plan = plan;
            result?;
        }
        if slot.flags() & MOUNTED != 0 {
            self.slot_mut(id.index)?.set_flags(slot.flags() & !MOUNTED);
        }
        self.commit_wakes()?;
        let slot = if slot.set_index >= FIRST_SLEEPING_SET {
            self.wake_body(id)?;
            self.s.slot(id)?
        } else {
            slot
        };
        self.retire_contacts(id, None);
        // No intermediate compound mass needs to be invertible during teardown.
        let mut cursor = self.s.sim(slot).head;
        let awake = slot.set_index == SET_AWAKE;
        while let Some(sh) = cursor {
            cursor = self.s.shape(sh)?.next;
            if let Some(proxy) = self.proxies_by_shape[sh.index as usize].take() {
                let tree = if awake {
                    &mut self.awake
                } else {
                    &mut self.inactive
                };
                tree.remove_proxy(proxy);
            }
            self.dirty = true;
            self.broad.cold_changed |= !awake;
            self.s.register_plane(sh, false);
            self.s.sensors.register(sh, false);
            self.s.passage.detach(sh, id);
            *self.shape_mut(sh)? = Default::default();
            Arc::make_mut(&mut self.s.ids)
                .shape
                .free(sh.index, sh.generation);
        }
        for i in (0..self.s.links.len()).rev() {
            let j = self.s.links[i];
            if j.desc.body_a == id || j.desc.body_b == id {
                self.s.links.swap_remove(i);
                self.unlink(j.desc.body_a, j.desc.body_b);
                Arc::make_mut(&mut self.s.ids)
                    .joint
                    .free(j.id.index, j.id.generation);
            }
        }
        if let Ok(i) = self
            .s
            .pending_moves
            .binary_search_by_key(&id, |m| m.body_id)
        {
            self.s.pending_moves.remove(i);
        }
        self.s.ignored.retire(id);
        Arc::make_mut(&mut self.s.ids)
            .overrides
            .retain(|x| x.0 != id);
        Arc::make_mut(&mut self.s.ids).compounds.retire(id);
        self.s.custom.remove_body(id, &mut self.islands);
        self.s.passage.remove_body(id);
        self.take(slot)?;
        *self.slot_mut(id.index)? = Default::default();
        Arc::make_mut(&mut self.s.ids)
            .body
            .free(id.index, id.generation);
        Ok(())
    }
    fn migrate(&mut self, id: BodyId, ty: BodyType, enabled: bool) -> Res {
        let s = self.s.editable(id)?;
        let b = self.s.sim(s);
        self.validate_pose(b, b.position, b.rotation)?;
        if ty != BodyType::Static && s.body_type() == BodyType::Static {
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                check(!matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_)))?;
                cursor = sh.next;
            }
        }
        let mass = if ty == s.body_type() {
            None
        } else {
            let calculated = self.proposed_mass(s, ty, None, None)?;
            Some(if ty == BodyType::Dynamic {
                self.s
                    .ids
                    .overrides
                    .iter()
                    .find(|x| x.0 == id)
                    .map_or(calculated, |x| x.1)
            } else {
                calculated
            })
        };
        if enabled && ty == BodyType::Static {
            self.plan_static_body(*b)?;
        }
        self.preflight_body(id)?;
        self.preflight_swap(s)?;
        self.invalidate(id, None)?;
        let mut s = self.s.slot(id)?;
        let mut b = *self.s.sim(s);
        b.target = None;
        if !enabled || ty != BodyType::Dynamic {
            b.clear_forces();
        }
        let st = self.s.state(s);
        self.proxies(s, false)?;
        self.broad.relink |= self.s.custom.participant_changed(id, &mut self.islands);
        self.take(s)?;
        s.set_index = if !enabled {
            SET_DISABLED
        } else if ty == BodyType::Static {
            SET_STATIC
        } else {
            SET_AWAKE
        };
        s.set_body_type(ty);
        self.put(s, b, st)?;
        let s = self.s.slot(id)?;
        if let Some(mass) = mass {
            self.commit_mass(s, mass);
        }
        if s.set_index == SET_STATIC {
            self.commit_wakes()?;
        }
        self.proxies(s, true)
    }
    /// Change mobility, preserving the enabled flag.
    pub fn set_body_type(&mut self, id: BodyId, ty: BodyType) -> Res {
        let s = self.s.slot(id)?;
        if s.body_type() == ty {
            return Ok(());
        }
        check(ty != BodyType::Dynamic || !self.s.passage.surfaces.iter().any(|x| x.1 == id))?;
        self.migrate(id, ty, s.set_index != SET_DISABLED)
    }
    /// Park or reactivate a body.
    pub fn set_body_enabled(&mut self, id: BodyId, v: bool) -> Res {
        let s = self.s.slot(id)?;
        if v == (s.set_index != SET_DISABLED) {
            return Ok(());
        }
        self.migrate(id, s.body_type(), v)
    }
    /// Set the six world-space velocity locks.
    pub fn set_body_locked_axes(&mut self, id: BodyId, locks: LockedAxes3d) -> Res {
        check(locks.0 < 64)?;
        if self.s.editable(id)?.locked_axes() == locks {
            return Ok(());
        }
        if self.limits.is_some() {
            self.slot_mut(id.index)?;
        }
        self.wake_body(id)?;
        self.wake_dependents(id)?;
        self.reset_links(id);
        self.slot_mut(id.index)?.set_locked_axes(locks);
        let s = self.s.slot(id)?;
        if s.set_index == SET_AWAKE {
            self.s.sim_mut(s).target = None;
            let v = &mut self.s.sets.awake_set.states[s.local_index as usize];
            v.lin_vel = mask(v.lin_vel, locks.0);
            v.ang_vel = mask(v.ang_vel, locks.0 >> 3);
        }
        Ok(())
    }
    /// Teleport an origin and clear its previous contact cache.
    pub fn set_body_transform(&mut self, id: BodyId, p: P, q: Quat) -> Res {
        self.sync_body_transform(id, p, q, true)
    }
    /// Apply an authoritative pose. Ordinary motion retains contact history and
    /// records a move without generating a teleport notification.
    pub fn sync_body_transform(&mut self, id: BodyId, p: P, q: Quat, teleported: bool) -> Res {
        finite(valid_pos(p))?;
        let old = self.s.editable(id)?;
        let sim = *self.s.sim(old);
        // A position-only update or teleport notification must leave rotation bits intact.
        let q = if q == sim.rotation {
            sim.rotation
        } else {
            rotation(q)?
        };
        self.validate_pose(&sim, p, q)?;
        if old.set_index == SET_STATIC {
            self.plan_static_body(BodySim3d {
                position: p,
                rotation: q,
                ..sim
            })?;
            self.preflight_body(id)?;
        }
        if teleported {
            self.invalidate(id, None)?;
        } else {
            self.wake_body(id)?;
            self.wake_dependents(id)?;
        }
        let s = self.s.slot(id)?;
        let b = self.s.sim_mut(s);
        b.position = p;
        b.rotation = q;
        b.target = None;
        let travel = b.com().sub_to_f32(sim.com());
        adjust_phases(&mut self.s.links, id, sim.rotation, q, travel);
        if s.set_index == SET_AWAKE {
            self.note_move(&sim, false, false, teleported);
        }
        if s.set_index == SET_STATIC {
            self.commit_wakes()?;
        }
        self.proxies(s, true)
    }
    fn movable(&mut self, id: BodyId) -> Res<BodySlot> {
        self.wake_body(id)?;
        let s = self.s.slot(id)?;
        if s.set_index != SET_AWAKE {
            return Err(BAD);
        }
        Ok(s)
    }
    /// Set velocity at the centre of mass.
    pub fn set_body_linear_velocity(&mut self, id: BodyId, v: Vec3) -> Res {
        finite(v.is_finite())?;
        let s = self.movable(id)?;
        self.s.sets.awake_set.states[s.local_index as usize].lin_vel = mask(v, s.locked_axes().0);
        Ok(())
    }
    /// Set world angular velocity.
    pub fn set_body_angular_velocity(&mut self, id: BodyId, v: Vec3) -> Res {
        finite(v.is_finite())?;
        let s = self.movable(id)?;
        self.s.sets.awake_set.states[s.local_index as usize].ang_vel =
            mask(v, s.locked_axes().0 >> 3);
        Ok(())
    }
    /// Set the end pose of the next kinematic step.
    pub fn set_kinematic_target(&mut self, id: BodyId, p: P, q: Quat) -> Res {
        let s = self.s.slot(id)?;
        check(s.body_type() == BodyType::Kinematic && s.set_index == SET_AWAKE)?;
        let target = self.locked_target(self.s.sim(s), s.locked_axes().0, p, q)?;
        self.s.sim_mut(s).target = Some(target);
        Ok(())
    }
    fn locked_target(&self, b: &BodySim3d<P>, bits: u8, p: P, q: Quat) -> Res<(P, Quat)> {
        finite(valid_pos(p))?;
        let q = rotation(q)?;
        let p = b.position.locked_translation(p, bits);
        let q = if bits & 56 == 0 {
            q
        } else {
            let a = mask(
                b.rotation
                    .rotate(crate::joint::angular_error(b.rotation, q)),
                bits >> 3,
            );
            if a.length_squared() > 1e-20 {
                rotation(Quat::from_axis_angle(a.normalize_or_zero(), a.length()) * b.rotation)?
            } else {
                b.rotation
            }
        };
        finite(valid_pos(p) && p.sub_to_f32(b.position).is_finite())?;
        self.validate_pose(b, p, q)?;
        Ok((p, q))
    }
    /// Discard pending force and torque without waking a sleeping body.
    pub fn clear_body_forces(&mut self, id: BodyId) -> Res {
        let slot = self.s.editable(id)?;
        if slot.set_index == SET_AWAKE {
            self.s.sim_mut(slot).clear_forces();
        }
        Ok(())
    }
    fn load(&mut self, id: BodyId, v: Vec3, t: Vec3, point: Option<P>, instant: bool) -> Res {
        finite(v.is_finite() && t.is_finite() && point.is_none_or(valid_pos))?;
        let s = self.s.slot(id)?;
        check(s.body_type() == BodyType::Dynamic)?;
        let torque = point.map_or(t, |p| p.sub_to_f32(self.s.sim(s).com()).cross(v));
        finite(torque.is_finite())?;
        let s = self.movable(id)?;
        let b = self.s.sim_mut(s);
        if instant {
            let r = b.rigid(s.locked_axes().0);
            let st = &mut self.s.sets.awake_set.states[s.local_index as usize];
            let l = st.lin_vel + product(v, r.inv_mass);
            let a = st.ang_vel + r.inv_i.mul_vec3(torque);
            finite(l.is_finite() && a.is_finite())?;
            st.lin_vel = l.flush_subnormal();
            st.ang_vel = a.flush_subnormal();
        } else {
            finite((b.force + v).is_finite() && (b.torque + torque).is_finite())?;
            b.force += v;
            b.torque += torque;
        }
        Ok(())
    }
    /// Apply force in world coordinates.
    pub fn apply_force(&mut self, id: BodyId, v: Vec3) -> Res {
        self.load(id, v, Vec3::ZERO, None, false)
    }
    /// Apply force at point in world coordinates.
    pub fn apply_force_at_point(&mut self, id: BodyId, v: Vec3, p: P) -> Res {
        self.load(id, v, Vec3::ZERO, Some(p), false)
    }
    /// Apply torque in world coordinates.
    pub fn apply_torque(&mut self, id: BodyId, v: Vec3) -> Res {
        self.load(id, Vec3::ZERO, v, None, false)
    }
    /// Apply impulse in world coordinates.
    pub fn apply_impulse(&mut self, id: BodyId, v: Vec3) -> Res {
        self.load(id, v, Vec3::ZERO, None, true)
    }
    /// Apply impulse at point in world coordinates.
    pub fn apply_impulse_at_point(&mut self, id: BodyId, v: Vec3, p: P) -> Res {
        self.load(id, v, Vec3::ZERO, Some(p), true)
    }
    /// Apply angular impulse in world coordinates.
    pub fn apply_angular_impulse(&mut self, id: BodyId, v: Vec3) -> Res {
        self.load(id, Vec3::ZERO, v, None, true)
    }
    /// World velocity at a point.
    pub fn velocity_at_point(&self, id: BodyId, p: P) -> Option<Vec3> {
        self.try_velocity_at_point(id, p).ok()
    }
    /// Checked variant distinguishing bad handles and invalid points.
    pub fn try_velocity_at_point(&self, id: BodyId, p: P) -> Res<Vec3> {
        finite(valid_pos(p))?;
        let s = self.s.slot(id)?;
        let st = self.s.state(s);
        let v = st.lin_vel + st.ang_vel.cross(p.sub_to_f32(self.s.sim(s).com()));
        finite(v.is_finite())?;
        Ok(v)
    }
    /// Effective inverse mass along a direction at a point.
    pub fn inverse_mass_at_point(&self, id: BodyId, p: P, n: Vec3) -> Option<f32> {
        self.try_inverse_mass_at_point(id, p, n).ok()
    }
    /// Checked directional inverse effective mass.
    pub fn try_inverse_mass_at_point(&self, id: BodyId, p: P, n: Vec3) -> Res<f32> {
        finite(valid_pos(p) && n.is_finite())?;
        let n = n.normalize_or_zero();
        check(n != Vec3::ZERO)?;
        let s = self.s.slot(id)?;
        let b = self.s.sim(s);
        let r = b.rigid(s.locked_axes().0);
        let t = p.sub_to_f32(b.com()).cross(n);
        let x = n.dot(product(n, r.inv_mass)) + t.dot(r.inv_i.mul_vec3(t));
        finite(x.is_finite())?;
        Ok(x)
    }
    /// Validate both endpoints and insert a joint.
    pub fn create_joint(&mut self, mut d: JointDesc3d) -> Res<JointId> {
        d.validate()?;
        let sa = self.s.slot(d.body_a)?;
        let sb = self.s.slot(d.body_b)?;
        let initial_phase = if let JointKind3d::Path(pc) = d.kind {
            let path = self.s.paths.get(pc.path_id).ok_or(BAD)?;
            pc.validate_against_path(path)?;
            let ba = self.s.sim(sa);
            let bb = self.s.sim(sb);
            let qa = ba.rotation * d.frame.local_rot_a;
            let delta = bb.position.sub_to_f32(ba.position)
                + bb.rotation.rotate(d.frame.local_anchor_b)
                - ba.rotation.rotate(d.frame.local_anchor_a);
            path.closest_point(qa.inv_rotate(delta), 0.0)
        } else {
            0.0
        };
        self.preflight_wake(d.body_a)?;
        self.preflight_wake(d.body_b)?;
        self.wake_body(d.body_a)?;
        self.wake_body(d.body_b)?;
        let (i, g) = Arc::make_mut(&mut self.s.ids).joint.try_alloc()?;
        let id = JointId::from_raw(i, g);
        self.broad.relink = true;
        self.s.links.push(Link {
            id,
            desc: d,
            cache: Cache {
                phase: initial_phase,
                ..Default::default()
            },
        });
        Ok(id)
    }
    fn joint_index(&mut self, id: JointId) -> Res<usize> {
        if !self.s.ids.joint.is_valid(id.index, id.generation) {
            return Err(BAD);
        }
        if let Some(b) = self
            .s
            .sets
            .sleeping_directory()
            .iter()
            .flatten()
            .find_map(|s| s.joints.iter().find(|j| j.id == id).map(|_| s.bodies[0].id))
        {
            self.wake_body(b)?;
        }
        self.s.links.iter().position(|j| j.id == id).ok_or(BAD)
    }
    /// Retire a joint.
    pub fn destroy_joint(&mut self, id: JointId) -> Res {
        let i = self.joint_index(id)?;
        let j = self.s.links.swap_remove(i);
        self.unlink(j.desc.body_a, j.desc.body_b);
        Arc::make_mut(&mut self.s.ids)
            .joint
            .free(id.index, id.generation);
        Ok(())
    }
    /// Toggle endpoint collision suppression.
    pub fn set_joint_collide_connected(&mut self, id: JointId, v: bool) -> Res {
        let i = self.joint_index(id)?;
        let d = self.s.links[i].desc;
        if d.collide_connected != v {
            self.preflight_wake(d.body_a)?;
            self.preflight_wake(d.body_b)?;
            self.wake_body(d.body_a)?;
            self.wake_body(d.body_b)?;
            self.s.links[i].desc.collide_connected = v;
            self.broad.relink = true;
            self.solver.invalidate_plan();
        }
        Ok(())
    }
    /// Step synchronously on the calling thread.
    pub fn step(&mut self, dt: f32) -> Res {
        self.step_with_scheduler(dt, &InlineScheduler)
    }
    /// Cumulative full broadphase builds for the awake and inactive trees.
    pub fn broadphase_rebuilds(&self) -> (u64, u64) {
        (self.awake.rebuild_count(), self.inactive.rebuild_count())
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
    pub fn step_with_hooks(&mut self, dt: f32, hooks: &dyn PhysicsHooks3d) -> Res {
        self.step_with_options(dt, &InlineScheduler, &AllowAllContactFilter, Some(hooks))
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
        if self.needs_step_journal(dt, hooks) {
            self.transaction(|w| w.step_inner(dt, scheduler, filter, hooks))
        } else {
            self.swap_outputs();
            let result = self.step_inner(dt, scheduler, filter, hooks);
            if result.is_err() {
                self.swap_outputs();
            }
            result
        }
    }
    fn swap_outputs(&mut self) {
        ::core::mem::swap(&mut self.events, &mut self.spare_events);
        ::core::mem::swap(&mut self.log, &mut self.spare_log);
    }
    fn step_inner(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        self.prepare_step_stages(dt)?;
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

/// Per-step observations excluded from snapshots and deterministic state.
#[derive(Default, Clone, Debug)]
pub struct StepProfile3d {
    clock: Option<fn() -> u64>,
    last: u64,
    /// Wall time in nanoseconds indexed by [Self::PHASES].
    pub nanos: [u64; 10],
    /// Tight proxy pairs including the speculative margin before narrow phase.
    pub candidates: usize,
    /// Pairs reaching geometry tests.
    pub tight: usize,
    /// Sum of worker nanoseconds spent in the general box/box narrow phase.
    pub box_nanos: u64,
    /// Full box/box geometry calls, excluding the aligned-face fast path.
    pub box_pairs: usize,
    /// Number of components whose edges were traversed for a split.
    pub splits: usize,
    /// Number of edges visited to establish island connectivity.
    pub links: usize,
    /// Nonempty manifolds.
    pub active: usize,
    /// The canonical coloring and packed lane plan both matched this step.
    pub reused_solver_plan: bool,
    /// Serial dynamic contact constraints.
    pub overflow: usize,
    /// Inactive proxy lookups during tight candidate filtering, including static supports.
    pub inactive_touches: usize,
    /// Loaded patches transferred to a different manifold count before solving.
    pub warm_transfers: usize,
    /// Deepest detected contact in metres, sampled before integration.
    pub penetration: f32,
}
impl StepProfile3d {
    /// Non-overlapping wall clock intervals, accumulated across wake retries.
    pub const PHASES: [&'static str; 10] = [
        "publish",
        "narrow",
        "merge",
        "graph",
        "prepare_verify",
        "solve",
        "store",
        "finalize",
        "republish",
        "events",
    ];
    fn begin(&mut self) {
        self.inactive_touches = 0;
        self.warm_transfers = 0;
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
fn valid_pos<P: WorldPos3>(p: P) -> bool {
    p.to_dvec3().sub_to_f32(DVec3::ZERO).is_finite()
}
fn parallel(v: Vec3, m: f32) -> SymMat3 {
    let Vec3 { x, y, z } = v;
    SymMat3 {
        xx: m * (y * y + z * z),
        yy: m * (x * x + z * z),
        zz: m * (x * x + y * y),
        xy: -m * x * y,
        xz: -m * x * z,
        yz: -m * y * z,
    }
}
fn validate_shape(d: &mut ShapeDesc3d, ty: BodyType) -> Res {
    d.shape.validate()?;
    check(ty == BodyType::Static || !matches!(d.shape.baked(), Shape3d::HalfSpace(_)))?;
    if ty == BodyType::Dynamic && d.shape.is_concave() {
        return Err(PhysicsError::ConcaveDynamicBody);
    }
    d.local_transform.q = rotation(d.local_transform.q)?;
    finite(
        d.local_transform.p.is_finite()
            && [
                d.density,
                d.restitution,
                d.friction,
                d.rolling_resistance,
                d.twist_resistance,
                d.tangent_speed,
            ]
            .iter()
            .all(|x| x.is_finite()),
    )?;
    check(
        (d.density > 0.0 || (d.is_sensor && d.density == 0.))
            && (0.0..=1.0).contains(&d.restitution)
            && d.friction >= 0.0
            && d.rolling_resistance >= 0.0
            && d.twist_resistance >= 0.0,
    )?;
    if ty == BodyType::Dynamic && !d.is_sensor {
        let m = d.shape.compute_mass_properties(d.density);
        finite(finite_tensor(m.inertia) && m.mass.is_finite() && m.center.is_finite())?;
        check(m.mass > 0.0 && (1.0 / m.mass).is_finite())?;
    }
    Ok(())
}

fn validate_body<P: WorldPos3>(d: &BodyDesc3d<P>) -> Res<Quat> {
    finite(
        valid_pos(d.position)
            && d.linear_velocity.is_finite()
            && d.angular_velocity.is_finite()
            && d.linear_damping.is_finite()
            && d.angular_damping.is_finite()
            && d.gravity_scale.is_finite(),
    )?;
    check(
        d.linear_damping >= 0.0
            && d.angular_damping >= 0.0
            && d.locked_axes.0 < 64
            && d.extra_substeps <= 64
            && d.extra_solver_iterations <= 64,
    )?;
    check(!d.start_asleep || (d.enable_sleep && d.body_type == BodyType::Dynamic))?;
    rotation(d.rotation)
}

fn valid_inertia(i: SymMat3) -> bool {
    let inv = i.inverse_or_zero();
    i.is_positive_definite_f64() && inv.xx > 0. && inv.yy > 0. && inv.zz > 0. && finite_tensor(inv)
}
fn finite_tensor(i: SymMat3) -> bool {
    [i.xx, i.xy, i.xz, i.yy, i.yz, i.zz]
        .iter()
        .all(|v| v.is_finite())
}

fn next_indices(ids: &IdPool) -> impl Iterator<Item = usize> + '_ {
    let start = if ids.live_count() == ids.high_water_mark() {
        ids.high_water_mark()
    } else {
        0
    };
    ids.generations()
        .iter()
        .enumerate()
        .skip(start)
        .filter_map(|(i, &g)| (g != 0 && g & 1 == 0).then_some(i))
        .chain(ids.high_water_mark()..)
}
fn pooled<'a, T: Clone + Default, const N: usize>(
    v: &'a mut PagedCowVec<T, N>,
    i: usize,
    pool: &mut CowPagePool<T, N>,
    hard: bool,
) -> Res<&'a mut T> {
    if hard {
        v.try_get_mut_pooled(i, pool)?
            .ok_or(PhysicsError::CapacityExceeded)
    } else {
        v.get_mut_pooled(i, pool).ok_or(BAD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_time_hits_ignore_opposite_leaf_orders() {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        let mut targets = Vec::new();
        for i in 0..12 {
            let p = match i {
                0 => Vec3::Y * 20.,
                1 => -Vec3::Y * 20.,
                _ => Vec3::Y * (i as f32 * 2. - 13.) + Vec3::Z * 5.,
            };
            let b = w.create_body(BodyDesc3d::static_at(p)).unwrap();
            let mut d = sphere.clone();
            d.restitution = if i == 1 { 1. } else { 0. };
            let sh = w.attach_shape(b, d).unwrap();
            targets.push((b, sh));
        }
        w.sync_queries().unwrap();
        for &(b, _) in &targets[..2] {
            w.set_body_transform(b, Vec3::ZERO, Quat::IDENTITY).unwrap();
        }
        let mut d = BodyDesc3d::dynamic_at(-Vec3::X * 2.);
        d.linear_velocity = Vec3::X * 240.;
        d.is_bullet = true;
        let bullet = w.create_body(d).unwrap();
        w.attach_shape(bullet, sphere).unwrap();
        w.sync_queries().unwrap();
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let mut other = World3d::new();
        other.restore_snapshot(&snap).unwrap();
        let order = |world: &World3d| {
            let mut ids = Vec::new();
            world.inactive.snapshot().query_aabb_with(
                Aabb3::new(-Vec3::splat(1.), Vec3::splat(1.)),
                CollisionFilter::ALL,
                SimdMode::Scalar4,
                |i| ids.push(i),
            );
            ids
        };
        assert_eq!(order(&w).len(), 2);
        assert_ne!(order(&w), order(&other));
        for world in [&mut w, &mut other] {
            world.step(1. / 60.).unwrap();
            assert_eq!(world.events().contacts[0].shape_a, targets[0].1);
            assert!(abs_f32(world.body_velocity(bullet).unwrap().0.x) < 0.001);
        }
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            other.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
    #[test]
    fn kinematic_half_turn_is_integrated_before_finalize() {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let id = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
        let q = Quat::from_axis_angle(Vec3::Z, ::core::f32::consts::PI);
        w.set_kinematic_target(id, Vec3::ZERO, q).unwrap();
        w.solve(
            1. / 60.,
            &InlineScheduler,
            #[cfg(feature = "articulation")]
            trees::Policy {
                filter: &AllowAllContactFilter,
                hooks: None,
                combiners: hooks::MaterialCombiners::default(),
                pairs: usize::MAX,
            },
        )
        .unwrap();
        let st = w.s.state(w.s.slot(id).unwrap());
        assert!(abs_f32(st.delta_rot.dot(q)) > 0.99999);
        assert!(abs_f32(st.ang_vel.length() / 60. - ::core::f32::consts::PI) < 1e-5);
    }
    #[test]
    fn soft_reconcile_preserves_impulses_and_updates_gear_and_rack_phase() {
        for sleeping in [false, true] {
            for gear in [false, true] {
                let mut w = World3d::new();
                let a = w.create_body(BodyDesc3d::default()).unwrap();
                let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
                let desc = if gear {
                    JointDesc3d::gear(b, a, Vec3::Z, Vec3::Z, 2.)
                } else {
                    JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 0.5)
                };
                w.create_joint(desc).unwrap();
                w.s.links[0].cache.rows[0] = 3.;
                if sleeping {
                    w.set_body_sleeping(a, true).unwrap();
                }
                let mut snap = World3dSnapshot::default();
                w.capture_snapshot(&mut snap);
                let pose = BodyPose3d::new(Vec3::X * 0.03, Quat::from_axis_angle(Vec3::Z, 0.04));
                assert_eq!(
                    w.reconcile_body_state(
                        a,
                        pose,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        ReconcilePolicy::default()
                    ),
                    Ok(ReconcileOutcome::SoftReconciled)
                );
                assert_eq!(w.is_body_awake(a), Some(!sleeping));
                if sleeping {
                    w.set_body_sleeping(a, false).unwrap();
                }
                let cache = w.s.links[0].cache;
                assert_eq!(cache.rows[0], 3.);
                let expected = if gear { 0.08 } else { 0.03 };
                assert!(abs_f32(cache.phase - expected) < 1e-5, "{cache:?}");
                w.restore_snapshot(&snap).unwrap();
                if sleeping {
                    w.set_body_sleeping(a, false).unwrap();
                }
                assert_eq!(w.s.links[0].cache.phase, 0.);
            }
        }
    }
    #[test]
    fn ccd_corrects_mechanical_phase_to_committed_bullet_pose() {
        let dt = 1. / 60.;
        for gear in [false, true] {
            let mut w = World3d::try_with_config(
                Vec3::ZERO,
                SolverConfig {
                    substeps: 1,
                    speculative_distance: 0.,
                    ..Default::default()
                },
            )
            .unwrap();
            let wall = w
                .create_body(BodyDesc3d::static_at(Vec3::X * 0.75))
                .unwrap();
            w.attach_shape(
                wall,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.005, 1., 1.)).unwrap(),
                )),
            )
            .unwrap();
            let mut rack = BodyDesc3d::dynamic_at(Vec3::ZERO);
            rack.is_bullet = true;
            rack.linear_velocity = Vec3::X * (1. / dt);
            if gear {
                rack.angular_velocity = -Vec3::Z * (1. / dt);
            }
            let a = w.create_body(rack).unwrap();
            let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
            w.attach_shape(a, sphere.clone()).unwrap();
            let mut shaft = BodyDesc3d::dynamic_at(Vec3::Y * 4.);
            shaft.angular_velocity = Vec3::Z * (1. / dt);
            let b = w.create_body(shaft).unwrap();
            w.attach_shape(b, sphere).unwrap();
            w.create_joint(if gear {
                JointDesc3d::gear(a, b, Vec3::Z, Vec3::Z, 1.)
            } else {
                JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 1.)
            })
            .unwrap();
            w.step(dt).unwrap();
            let pose = w.body_transform(a).unwrap();
            assert!(abs_f32(pose.p.x - 0.495) < 1e-4);
            let angle = w.body_transform(b).unwrap().q.twist_angle(Vec3::Z);
            let expected = if gear {
                pose.q.twist_angle(Vec3::Z) + angle
            } else {
                pose.p.x - angle
            };
            assert!(abs_f32(expected) > 0.4);
            assert!(
                abs_f32(w.s.links[0].cache.phase - expected) < 1e-5,
                "{} vs {expected}",
                w.s.links[0].cache.phase
            );
        }
    }
    #[test]
    fn mechanical_sleep_uses_phase_and_weighted_rope_error() {
        let mut w = World3d::new();
        let a = w.create_body(BodyDesc3d::default()).unwrap();
        let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::X * 3.)).unwrap();
        let bodies = [a, b].map(|id| w.s.sim(w.s.slot(id).unwrap()));
        let blocks = |d: JointDesc3d, phase| {
            d.prevents_sleep(bodies[0], bodies[1], phase, 0.005, &w.s.paths)
        };
        for joint in [
            JointDesc3d::gear(a, b, Vec3::X, Vec3::X, 1.),
            JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 1.),
        ] {
            assert!(!blocks(joint, 0.));
            assert!(blocks(joint, -0.2));
        }
        let rope = |length, slack| {
            JointDesc3d::pulley(
                a,
                b,
                Vec3::Y,
                Vec3::X * 3. + Vec3::Y,
                Vec3::ZERO,
                Vec3::ZERO,
                2.,
                length,
                slack,
            )
        };
        assert!(!blocks(rope(3., false), 0.));
        assert!(blocks(rope(2., true), 0.));
        assert!(!blocks(rope(4., true), 0.));
        assert!(blocks(rope(4., false), 0.));
    }
    #[test]
    fn edits_retire_joint_warm_cache() {
        let mut w = World3d::new();
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let b = w.create_body(BodyDesc3d::default()).unwrap();
        let sh = w
            .attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
            )
            .unwrap();
        w.create_joint(JointDesc3d::fixed(a, b, Default::default()))
            .unwrap();
        for edit in 0..7 {
            w.s.links[0].cache = Cache {
                linear: Vec3::X,
                angular: Vec3::Y,
                rows: [1.; 7],
                phase: 0.,
                last_h: 0.,
            };
            match edit {
                0 => w.set_body_transform(b, Vec3::Z, Quat::IDENTITY),
                1 => w.set_shape_density(sh, 2.),
                2 => w.set_body_locked_axes(b, LockedAxes3d(1)),
                3 => w.set_body_enabled(b, false),
                4 => w.set_body_enabled(b, true),
                5 => w.set_body_type(b, BodyType::Kinematic),
                _ => w.detach_shape(sh),
            }
            .unwrap();
            let c = w.s.links[0].cache;
            assert_eq!(
                (c.linear, c.angular, c.rows),
                (Vec3::ZERO, Vec3::ZERO, [0.; 7])
            );
        }
    }
    #[test]
    fn dynamic_tree_rejected_before_mount() {
        let mut w = World3d::new();
        let mut tree = DynamicBvh4_3d::default();
        tree.insert_proxy(
            Aabb3::new(-Vec3::X, Vec3::splat(1.)),
            Vec3::ZERO,
            CollisionFilter::ALL,
            1,
            1,
        )
        .unwrap();
        tree.commit_updates(1.);
        assert!(
            w.mount_static_chunk(StaticChunkBvh4_3d {
                origin: DVec3::ZERO,
                tree: tree.snapshot()
            })
            .is_err()
        );
        assert_eq!(w.body_count(), 0);
    }
}
