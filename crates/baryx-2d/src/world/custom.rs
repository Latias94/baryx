//! Symmetric 3D-style registry-backed custom 2D constraints (`UserConstraint2d`,
//! `CustomConstraintRegistry2d`, `UserConstraintCodec2d`, `UserConstraintId`, `solve_tgs_row`).

use super::*;
use alloc::boxed::Box;
use alloc::vec;
pub use baryx_core::extension::{ConstraintRow, ConstraintStageContext, UserConstraint};
use baryx_core::graph::SolverOwner;
use baryx_foundation::binary::{BinaryBudget, BinaryReader, BinaryWriter};
use baryx_foundation::math::clamp_f32;
use core::any::Any;

/// Maximum number of scalar constraint rows supported per [`UserConstraint2d`] block.
pub const MAX_USER_CONSTRAINT_ROWS_2D: usize = 64;

/// Apply one TGS Projected Gauss-Seidel step to a [`ConstraintRow`] using its effective mass,
/// softness (`mass_scale`, `bias_rate`, `impulse_scale`), and clamp bounds.
///
/// Pass `use_bias = true` in `Push` (`ctx.use_bias`) and `use_bias = false` in `Relax` (zero-bias
/// velocity relaxation). Returns the applied impulse delta.
pub fn solve_tgs_row(row: &mut ConstraintRow, velocity: f32, use_bias: bool) -> f32 {
    if row.effective_mass <= 0.0 || !row.effective_mass.is_finite() {
        return 0.0;
    }
    let old = row.impulse;
    let delta = if use_bias {
        -(velocity + row.bias) * row.effective_mass * row.softness.mass_scale
            - old * row.softness.impulse_scale
    } else {
        -velocity * row.effective_mass
    };
    let next = clamp_f32(old + delta, row.min_impulse, row.max_impulse);
    row.impulse = next;
    next - old
}

pub use baryx_core::UserConstraintId;

/// Registry-backed 2D K-body custom constraint mirroring `baryx_3d::UserConstraint3d`.
///
/// Solved inside every TGS Soft substep alongside built-in contacts and joints, rollback-safe via
/// `Clone` / `clone_from`, and serializable in `BARYXWLD` frames via [`CustomConstraintRegistry2d`].
pub trait UserConstraint2d: UserConstraint + Send + Sync {
    /// Rebase world-space data after a translation of the authoritative frame.
    fn shift_origin(&mut self, _delta: DVec2) -> Result<(), PhysicsError> {
        Ok(())
    }
    /// Stable execution order within a dynamic or ground pass. Ties break by registration ID.
    fn block_order(&self) -> u32 {
        0
    }
    /// Whether this constraint keeps its participating islands awake (default `true`).
    fn prevents_sleep(&self) -> bool {
        true
    }
    /// Appends transient dynamic support bodies coupled to this constraint (e.g. dynamic ground
    /// beneath a 2D vehicle wheel). Destroying a support never destroys this constraint.
    fn dynamic_support_bodies(&self, _out: &mut Vec<BodyId>) {}
    /// Opt into sequential `solve_row` calls instead of batch `solve_rows`.
    fn sequential_rows(&self) -> bool {
        false
    }
    /// Update one accumulated impulse using `Jv` after previous rows.
    fn solve_row(&mut self, _row: usize, _velocity: f32, _ctx: &mut ConstraintStageContext<'_>) {}
    /// Number of scalar rows in this ordered block (`1..=MAX_USER_CONSTRAINT_ROWS_2D`).
    fn row_count(&self) -> usize {
        1
    }
    /// Linear and angular Jacobians `(J_lin, J_ang)` about the center of mass of `body`.
    fn jacobian(&self, row: usize, body: BodyId) -> (Vec2, f32);
    /// Receives `Jv` before `solve_rows` when `sequential_rows() == false`.
    fn row_velocity(&mut self, _row: usize, _velocity: f32) {}
    /// Encodes all deterministic state outside the engine-owned row cache.
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError>;
}

/// Versioned host codec registration for serializing a [`UserConstraint2d`] in `BARYXWLD` frames.
pub trait UserConstraintCodec2d: Send + Sync {
    /// Stable codec identifier.
    fn codec_id(&self) -> u32;
    /// Schema version understood by this codec.
    fn schema_version(&self) -> u32;
    /// Validates a detached Tier-1 payload before committing a decoded frame.
    fn validate_payload(&self, bytes: &[u8]) -> Result<(), PhysicsError>;
    /// Encodes application state for matching concrete types; returns `Ok(false)` otherwise.
    fn encode_payload(&self, _object: &dyn Any, _out: &mut Vec<u8>) -> Result<bool, PhysicsError> {
        Ok(false)
    }
    /// Reconstructs a cloneable custom constraint block from `bodies` and `bytes`.
    fn decode_payload(
        &self,
        _bodies: &[BodyId],
        _bytes: &[u8],
    ) -> Result<DecodedConstraint2d, PhysicsError> {
        Err(PhysicsError::BinaryCapabilityMissing)
    }
}

/// Registry authorizing versioned custom-constraint payloads in 2D binary state frames.
#[derive(Default)]
pub struct CustomConstraintRegistry2d {
    codecs: Vec<Box<dyn UserConstraintCodec2d>>,
}

impl CustomConstraintRegistry2d {
    /// Creates an empty codec registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a codec, rejecting duplicate `(codec_id, schema_version)` pairs.
    pub fn register<T: UserConstraintCodec2d + 'static>(
        &mut self,
        codec: T,
    ) -> Result<(), PhysicsError> {
        if self.codecs.iter().any(|x| {
            x.codec_id() == codec.codec_id() && x.schema_version() == codec.schema_version()
        }) {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        self.codecs.push(Box::new(codec));
        Ok(())
    }
}

/// Type-erased custom constraint returned by [`UserConstraintCodec2d::decode_payload`].
pub struct DecodedConstraint2d(Box<dyn Erased2d>);

impl DecodedConstraint2d {
    /// Wraps the same concrete type used for live registration.
    pub fn new<T: UserConstraint2d + Clone + 'static>(value: T) -> Self {
        Self(Box::new(value))
    }
}

trait Erased2d: UserConstraint2d {
    fn duplicate(&self) -> Box<dyn Erased2d>;
    fn copy_into(&self, dst: &mut Box<dyn Erased2d>);
    fn any(&mut self) -> &mut dyn Any;
    fn as_any(&self) -> &dyn Any;
}

impl<T: UserConstraint2d + Clone + 'static> Erased2d for T {
    fn duplicate(&self) -> Box<dyn Erased2d> {
        Box::new(self.clone())
    }
    fn copy_into(&self, dst: &mut Box<dyn Erased2d>) {
        if let Some(t) = dst.any().downcast_mut::<T>() {
            t.clone_from(self);
        } else {
            *dst = self.duplicate();
        }
    }
    fn any(&mut self) -> &mut dyn Any {
        self
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Clone, Copy)]
struct Endpoint2d {
    body: BodyId,
    encoded: u32,
    inv_mass: Vec2,
    inv_inertia: f32,
    dynamic: bool,
}

struct CustomBlock2d {
    id: UserConstraintId,
    ordinal: u32,
    // The permanent body set is part of the registration contract, even for mutable blocks.
    permanent: Vec<BodyId>,
    object: Box<dyn Erased2d>,
    rows: Vec<ConstraintRow>,
    candidate: Vec<ConstraintRow>,
    before: Vec<f32>,
    count: usize,
    live: Vec<BodyId>,
    supports: Vec<BodyId>,
    owners: Vec<SolverOwner>,
    ends: Vec<Endpoint2d>,
    h: f32,
    steps: u32,
}

impl Clone for CustomBlock2d {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            ordinal: self.ordinal,
            permanent: self.permanent.clone(),
            object: self.object.duplicate(),
            rows: self.rows.clone(),
            candidate: vec![ConstraintRow::default(); self.count],
            before: vec![0.0; self.count],
            count: self.count,
            live: Vec::new(),
            supports: self.supports.clone(),
            owners: Vec::new(),
            ends: Vec::new(),
            h: 0.0,
            steps: 1,
        }
    }
    fn clone_from(&mut self, other: &Self) {
        self.id = other.id;
        self.ordinal = other.ordinal;
        self.permanent.clone_from(&other.permanent);
        self.rows.clone_from(&other.rows);
        self.candidate.resize(other.count, ConstraintRow::default());
        self.before.resize(other.count, 0.0);
        self.count = other.count;
        self.supports.clone_from(&other.supports);
        self.owners.clear();
        self.ends.clear();
        self.h = 0.0;
        other.object.copy_into(&mut self.object);
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CustomStage {
    Warm,
    Push,
    Relax,
    Store,
}

#[derive(Default)]
pub(crate) struct Custom2d {
    pub(super) owner: Option<Arc<baryx_core::ConstraintOwner>>,
    next: u64,
    blocks: Vec<CustomBlock2d>,
    spare: Vec<CustomBlock2d>,
    order: Vec<(bool, u32, u64, usize)>,
}

impl Clone for Custom2d {
    fn clone(&self) -> Self {
        Self {
            owner: Default::default(),
            next: self.next,
            blocks: self.blocks.clone(),
            spare: Vec::new(),
            order: Vec::new(),
        }
    }
}

impl core::fmt::Debug for Custom2d {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Custom2d")
            .field("next", &self.next)
            .field("blocks", &self.blocks.len())
            .finish()
    }
}

impl Custom2d {
    pub(super) fn adopt_handles(&mut self) {
        for block in &mut self.blocks {
            self.owner.get_or_insert_default().adopt(&mut block.id);
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    #[inline]
    pub(crate) fn has_state(&self) -> bool {
        !self.blocks.is_empty() || self.next != 0
    }

    #[inline]
    pub(crate) fn needs_sync(&self, other: &Self) -> bool {
        !self.blocks.is_empty() || !other.blocks.is_empty() || self.next != other.next
    }

    pub(crate) fn copy_to(&self, dst: &mut Self) {
        dst.next = self.next;
        while dst.blocks.len() > self.blocks.len() {
            if let Some(b) = dst.blocks.pop() {
                dst.spare.push(b);
            }
        }
        for (i, b) in self.blocks.iter().enumerate() {
            let tid = b.object.as_any().type_id();
            if i < dst.blocks.len() {
                if dst.blocks[i].object.as_any().type_id() != tid {
                    if let Some(j) = dst.blocks[(i + 1)..]
                        .iter()
                        .position(|x| x.object.as_any().type_id() == tid)
                    {
                        dst.blocks.swap(i, i + 1 + j);
                    } else if let Some(k) = dst
                        .spare
                        .iter()
                        .position(|x| x.object.as_any().type_id() == tid)
                    {
                        core::mem::swap(&mut dst.blocks[i], &mut dst.spare[k]);
                    } else {
                        let old = core::mem::replace(&mut dst.blocks[i], b.clone());
                        dst.spare.push(old);
                        continue;
                    }
                }
                dst.blocks[i].clone_from(b);
            } else if let Some(k) = dst
                .spare
                .iter()
                .position(|x| x.object.as_any().type_id() == tid)
            {
                dst.blocks.push(dst.spare.swap_remove(k));
                dst.blocks[i].clone_from(b);
            } else {
                dst.blocks.push(b.clone());
            }
        }
        dst.order.clear();
    }

    pub(crate) fn hash(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.next);
        h.push_u64(self.blocks.len() as u64);
        for b in &self.blocks {
            h.push_u64(b.id.raw());
            h.push_u32(b.ordinal);
            h.push_u64(b.object.bodies().len() as u64);
            for id in b.object.bodies() {
                h.push_u64(id.raw());
            }
            h.push_u64(b.supports.len() as u64);
            for id in &b.supports {
                h.push_u64(id.raw());
            }
            h.push_u32(b.count as u32);
            for r in &b.rows[..b.count] {
                for x in [
                    r.impulse,
                    r.effective_mass,
                    r.bias,
                    r.min_impulse,
                    r.max_impulse,
                    r.softness.mass_scale,
                    r.softness.bias_rate,
                    r.softness.impulse_scale,
                ] {
                    h.push_f32(x)?;
                }
            }
            b.object.encode_deterministic(h)?;
        }
        Ok(())
    }

    pub(crate) fn remove_body(&mut self, id: BodyId) {
        for i in (0..self.blocks.len()).rev() {
            if self.blocks[i].object.bodies().contains(&id) {
                self.blocks.remove(i).object.on_removed();
            } else {
                self.blocks[i].supports.retain(|&s| s != id);
            }
        }
    }

    pub(crate) fn affected(&self, id: BodyId) -> bool {
        self.blocks
            .iter()
            .any(|b| b.object.bodies().contains(&id) || b.supports.contains(&id))
    }

    pub(super) fn refresh_supports(
        &mut self,
        body_ids: &IdPool,
        body_slots: &PagedCowVec<BodySlot, 256>,
        bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
    ) -> Result<(), PhysicsError> {
        for b in &mut self.blocks {
            if b.object.bodies() != b.permanent {
                return Err(PhysicsError::InvalidHandle);
            }
            b.supports.clear();
            if !b.block_is_active(body_ids, bodies) {
                continue;
            }
            let permanent = b.object.bodies();
            b.object.dynamic_support_bodies(&mut b.supports);
            b.supports.retain(|&id| {
                !permanent.contains(&id)
                    && body_ids.is_valid(id.index, id.generation)
                    && !bodies[id.index as usize].disabled
                    && !bodies[id.index as usize].quarantined
                    && body_slots
                        .get(id.index as usize)
                        .is_some_and(|s| s.body_type() == BodyType::Dynamic)
            });
            b.supports.sort_unstable_by_key(|id| id.raw());
            b.supports.dedup();
        }
        Ok(())
    }

    pub(super) fn collect_wakes(
        &self,
        body_ids: &IdPool,
        body_slots: &PagedCowVec<BodySlot, 256>,
        bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
        wake_queue: &mut Vec<usize>,
    ) {
        for b in &self.blocks {
            if !b.block_is_active(body_ids, bodies) {
                continue;
            }
            let permanent = b.object.bodies();
            // Match built-in joints: only awake dynamic bodies or moving/teleported kinematics
            // wake sleeping partners; stationary kinematic bodies must not prevent or break sleep.
            let any_wake_source = permanent.iter().chain(b.supports.iter()).any(|&id| {
                if !body_ids.is_valid(id.index, id.generation) {
                    return false;
                }
                let i = id.index as usize;
                let body = &bodies[i];
                if !body.awake || body.disabled || body.quarantined {
                    return false;
                }
                match body_slots.get(i).map(|s| s.body_type()) {
                    Some(BodyType::Dynamic) => true,
                    Some(BodyType::Kinematic) => {
                        body.teleported || body.lin_vel != Vec2::ZERO || body.ang_vel != 0.0
                    }
                    _ => false,
                }
            });
            if any_wake_source {
                for &id in permanent.iter().chain(b.supports.iter()) {
                    if !body_ids.is_valid(id.index, id.generation) {
                        continue;
                    }
                    let i = id.index as usize;
                    if !bodies[i].awake
                        && !bodies[i].disabled
                        && !bodies[i].quarantined
                        && body_slots
                            .get(i)
                            .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                    {
                        wake_queue.push(i);
                    }
                }
            }
        }
    }

    pub(super) fn visit_solve_edges(
        &self,
        ids: &IdPool,
        bodies: &BodyStore<impl WorldPos2>,
        mut join: impl FnMut(BodyId, BodyId),
        dense: impl Fn(BodyId) -> Option<usize>,
    ) {
        for block in &self.blocks {
            if !block.block_is_active(ids, bodies) {
                continue;
            }
            let mut active = block
                .object
                .bodies()
                .iter()
                .chain(&block.supports)
                .copied()
                .filter(|id| ids.is_valid(id.index, id.generation) && dense(*id).is_some());
            if let Some(first) = active.next() {
                for id in active {
                    join(first, id);
                }
            }
        }
    }
    pub(super) fn connect(
        &self,
        islands: &mut ActiveIslands,
        body_ids: &IdPool,
        body_slots: &PagedCowVec<BodySlot, 256>,
        bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
        dense: &[u32],
    ) {
        for b in &self.blocks {
            if !b.block_is_active(body_ids, bodies) {
                continue;
            }
            let mut first = None;
            for &id in b.object.bodies().iter().chain(b.supports.iter()) {
                if !body_ids.is_valid(id.index, id.generation) {
                    continue;
                }
                let i = id.index as usize;
                if body_slots
                    .get(i)
                    .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                    && !bodies[i].disabled
                    && !bodies[i].quarantined
                {
                    let d = dense[i];
                    if d != u32::MAX {
                        islands.union_dynamic(*first.get_or_insert(d), d);
                    }
                }
            }
        }
    }

    pub(super) fn sleep_preventing_bodies<'a>(
        &'a self,
        body_ids: &'a IdPool,
        bodies: &'a crate::world::BodyStore<impl crate::WorldPos2>,
    ) -> impl Iterator<Item = BodyId> + 'a {
        self.blocks
            .iter()
            .filter(move |b| b.block_is_active(body_ids, bodies) && b.object.prevents_sleep())
            .flat_map(|b| b.object.bodies().iter().chain(b.supports.iter()).copied())
    }

    /// Read-only sleep-prevention check querying live `dynamic_support_bodies` so
    /// already-sleeping bodies observe newly registered or edited constraints before
    /// the next step without mutating cached support lists.
    pub(super) fn has_sleep_preventing_for(
        &self,
        body_ids: &IdPool,
        body_slots: &PagedCowVec<BodySlot, 256>,
        bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
        predicate: impl Fn(BodyId) -> bool,
    ) -> bool {
        let mut live_supports = Vec::new();
        for b in &self.blocks {
            if !b.block_is_active(body_ids, bodies) || !b.object.prevents_sleep() {
                continue;
            }
            if b.object.bodies().iter().copied().any(&predicate) {
                return true;
            }
            live_supports.clear();
            b.object.dynamic_support_bodies(&mut live_supports);
            if live_supports.iter().copied().any(|id| {
                body_ids.is_valid(id.index, id.generation)
                    && body_slots
                        .get(id.index as usize)
                        .is_some_and(|s| s.body_type() == BodyType::Dynamic)
                    && !bodies[id.index as usize].disabled
                    && !bodies[id.index as usize].quarantined
                    && predicate(id)
            }) {
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        body_ids: &IdPool,
        body_slots: &PagedCowVec<BodySlot, 256>,
        bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
        dense: &[u32],
        scratch: &ScratchSolver2d,
        graph: &mut ConstraintGraph,
        tick: u64,
        h: f32,
        substeps: u32,
        enable_warm_starting: bool,
    ) -> Result<(), PhysicsError> {
        self.order.clear();
        for (index, b) in self.blocks.iter_mut().enumerate() {
            b.owners.clear();
            b.ends.clear();
            if !b.block_is_active(body_ids, bodies) {
                continue;
            }
            let permanent = b.object.bodies();
            validate_custom_dependencies(
                b.object.as_ref(),
                &b.supports,
                body_ids,
                body_slots,
                &mut b.owners,
            )?;
            b.owners.clear();

            let mut active = false;
            for &body in permanent {
                let i = body.index as usize;
                let slot = body_slots.get(i).ok_or(PhysicsError::InvalidHandle)?;
                let is_dyn = slot.body_type() == BodyType::Dynamic;
                let enc = scratch
                    .body_to_encoded
                    .get(i)
                    .copied()
                    .unwrap_or(STATIC_DUMMY_ENCODED);
                let is_active_dyn =
                    is_dyn && bodies[i].awake && is_dynamic_state(enc) && dense[i] != u32::MAX;
                if is_active_dyn {
                    active = true;
                    let owner = SolverOwner::Rigid(dense[i]);
                    if !b.owners.contains(&owner) {
                        b.owners.push(owner);
                    }
                }
                b.ends.push(Endpoint2d {
                    body,
                    encoded: enc,
                    inv_mass: bodies[i].mobility(),
                    inv_inertia: bodies[i].inv_inertia,
                    dynamic: is_active_dyn,
                });
            }
            if !active {
                continue;
            }
            b.live.clear();
            for &support in &b.supports {
                let i = support.index as usize;
                if !body_ids.is_valid(support.index, support.generation)
                    || bodies[i].disabled
                    || bodies[i].quarantined
                    || !bodies[i].awake
                {
                    continue;
                }
                let enc = scratch
                    .body_to_encoded
                    .get(i)
                    .copied()
                    .unwrap_or(STATIC_DUMMY_ENCODED);
                if !is_dynamic_state(enc) || dense[i] == u32::MAX {
                    continue;
                }
                let owner = SolverOwner::Rigid(dense[i]);
                if !b.owners.contains(&owner) {
                    b.owners.push(owner);
                }
                b.live.push(support);
                b.ends.push(Endpoint2d {
                    body: support,
                    encoded: enc,
                    inv_mass: bodies[i].mobility(),
                    inv_inertia: bodies[i].inv_inertia,
                    dynamic: true,
                });
            }
            b.h = h;
            b.steps = substeps.max(1);
            graph.try_reserve_color_owners(&b.owners)?;
            if b.invalid(&scratch.awake_states) {
                b.clear();
                continue;
            }
            let is_ground = b.owners.len() == 1 || b.ends.iter().any(|e| !e.dynamic);
            self.order.push((is_ground, b.ordinal, b.id.raw(), index));
        }
        self.order.sort_unstable();
        for &(_, _, _, index) in &self.order {
            let b = &mut self.blocks[index];
            if !enable_warm_starting {
                b.clear();
            }
            b.candidate.resize(b.count, ConstraintRow::default());
            b.candidate[..b.count].copy_from_slice(&b.rows[..b.count]);
            b.object.prepare_step(
                &mut ConstraintStageContext::new(
                    tick,
                    0,
                    b.steps,
                    b.h,
                    b.ordinal,
                    false,
                    &mut b.candidate[..b.count],
                )
                .with_live_supports(&b.live),
            );
            validate_custom_rows(&b.candidate[..b.count])?;
            b.rows[..b.count].copy_from_slice(&b.candidate[..b.count]);
        }
        Ok(())
    }

    pub(super) fn shift_origin(&mut self, delta: DVec2) -> Result<(), PhysicsError> {
        if self.blocks.is_empty() {
            return Ok(());
        }
        let mut staged = self.blocks.clone();
        for block in &mut staged {
            block.object.shift_origin(delta)?;
        }
        self.blocks = staged;
        Ok(())
    }
    pub(crate) fn clear_impulses(&mut self) {
        for b in &mut self.blocks {
            b.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &mut self,
        awake_states: &mut [BodyState2d],
        readonly_states: &[BodyState2d],
        tick: u64,
        step: u32,
        phase: CustomStage,
        warm: bool,
        ground: bool,
    ) -> Result<(), PhysicsError> {
        if self.order.is_empty() {
            return Ok(());
        }
        for &(static_pass, _, _, index) in &self.order {
            if static_pass != ground {
                continue;
            }
            let b = &mut self.blocks[index];
            if b.invalid(awake_states) {
                b.clear();
                continue;
            }
            let count = b.count;
            b.candidate.resize(count, ConstraintRow::default());
            b.candidate[..count].copy_from_slice(&b.rows[..count]);
            let apply_bias = matches!(phase, CustomStage::Push);
            match phase {
                CustomStage::Warm => {
                    b.object.prepare_substep(
                        &mut ConstraintStageContext::new(
                            tick,
                            step,
                            b.steps,
                            b.h,
                            b.ordinal,
                            apply_bias,
                            &mut b.candidate[..count],
                        )
                        .with_live_supports(&b.live),
                    );
                    validate_custom_rows(&b.candidate[..count])?;
                    if !warm {
                        b.rows[..count].copy_from_slice(&b.candidate[..count]);
                        b.clear();
                        continue;
                    }
                    b.object.warm_start(
                        &mut ConstraintStageContext::new(
                            tick,
                            step,
                            b.steps,
                            b.h,
                            b.ordinal,
                            apply_bias,
                            &mut b.candidate[..count],
                        )
                        .with_live_supports(&b.live),
                    );
                    validate_custom_rows(&b.candidate[..count])?;
                    for i in 0..count {
                        let row = &mut b.candidate[i];
                        if row.effective_mass <= 0.0 {
                            row.impulse = 0.0;
                        } else {
                            row.impulse = clamp_f32(row.impulse, row.min_impulse, row.max_impulse);
                        }
                        let imp = row.impulse;
                        if imp != 0.0 {
                            b.scatter(i, imp, awake_states)?;
                        }
                    }
                }
                CustomStage::Push | CustomStage::Relax if b.object.sequential_rows() => {
                    b.before.resize(count, 0.0);
                    for i in 0..count {
                        let velocity = b.velocity(i, awake_states, readonly_states)?;
                        for j in 0..count {
                            b.before[j] = b.candidate[j].impulse;
                        }
                        b.object.solve_row(
                            i,
                            velocity,
                            &mut ConstraintStageContext::new(
                                tick,
                                step,
                                b.steps,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live),
                        );
                        validate_custom_rows(&b.candidate[..count])?;
                        if !(0..count).all(|j| j == i || b.candidate[j].impulse == b.before[j]) {
                            return Err(PhysicsError::InvalidParameter);
                        }
                        if b.candidate[i].effective_mass <= 0.0 {
                            b.candidate[i].impulse = 0.0;
                        } else {
                            b.candidate[i].impulse = clamp_f32(
                                b.candidate[i].impulse,
                                b.candidate[i].min_impulse,
                                b.candidate[i].max_impulse,
                            );
                        }
                        let delta = b.candidate[i].impulse - b.before[i];
                        if delta != 0.0 {
                            b.scatter(i, delta, awake_states)?;
                        }
                    }
                }
                CustomStage::Push | CustomStage::Relax => {
                    for i in 0..count {
                        let v = b.velocity(i, awake_states, readonly_states)?;
                        b.object.row_velocity(i, v);
                    }
                    b.object.solve_rows(
                        &mut ConstraintStageContext::new(
                            tick,
                            step,
                            b.steps,
                            b.h,
                            b.ordinal,
                            apply_bias,
                            &mut b.candidate[..count],
                        )
                        .with_live_supports(&b.live),
                    );
                    validate_custom_rows(&b.candidate[..count])?;
                    for i in 0..count {
                        let row = &mut b.candidate[i];
                        if row.effective_mass <= 0.0 {
                            row.impulse = 0.0;
                        } else {
                            row.impulse = clamp_f32(row.impulse, row.min_impulse, row.max_impulse);
                        }
                        let delta = row.impulse - b.rows[i].impulse;
                        if delta != 0.0 {
                            b.scatter(i, delta, awake_states)?;
                        }
                    }
                }
                CustomStage::Store => {
                    b.object.store_impulses(
                        &ConstraintStageContext::new(
                            tick,
                            step,
                            b.steps,
                            b.h,
                            b.ordinal,
                            apply_bias,
                            &mut b.candidate[..count],
                        )
                        .with_live_supports(&b.live),
                    );
                    continue;
                }
            }
            b.rows[..count].copy_from_slice(&b.candidate[..count]);
        }
        Ok(())
    }

    pub(in crate::world) fn encode_binary(
        &self,
        w: &mut BinaryWriter<'_>,
        reg: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError> {
        w.u64(self.next)?;
        w.u64(self.blocks.len() as u64)?;
        let mut payload = Vec::new();
        for b in &self.blocks {
            let mut found = None;
            for codec in &reg.codecs {
                payload.clear();
                if codec.encode_payload(b.object.as_any(), &mut payload)? {
                    found = Some(codec);
                    break;
                }
            }
            let codec = found.ok_or(PhysicsError::BinaryCapabilityMissing)?;
            codec.validate_payload(&payload)?;
            w.u32(codec.codec_id())?;
            w.u32(codec.schema_version())?;
            w.u64(b.id.raw())?;
            w.u32(b.ordinal)?;
            w.u64(b.object.bodies().len() as u64)?;
            for id in b.object.bodies() {
                w.u64(id.raw())?;
            }
            w.u64(b.supports.len() as u64)?;
            for id in &b.supports {
                w.u64(id.raw())?;
            }
            w.u64(b.count as u64)?;
            for row in &b.rows[..b.count] {
                for f in [
                    row.impulse,
                    row.effective_mass,
                    row.bias,
                    row.min_impulse,
                    row.max_impulse,
                    row.softness.mass_scale,
                    row.softness.bias_rate,
                    row.softness.impulse_scale,
                ] {
                    w.finite_f32(f)?;
                }
            }
            w.u64(payload.len() as u64)?;
            w.bytes(&payload)?;
        }
        Ok(())
    }

    pub(in crate::world) fn decode_binary(
        r: &mut BinaryReader<'_>,
        budget: &mut BinaryBudget,
        reg: &CustomConstraintRegistry2d,
        world: &World2dCore<impl WorldPos2>,
    ) -> Result<Self, PhysicsError> {
        let limits = budget.limits();
        let next = r.u64()?;
        let n = r.budget_records(budget, baryx_foundation::BinaryLimitKind::Joints, 60)?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve(n)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..n {
            let key = (r.u32()?, r.u32()?);
            let codec = reg
                .codecs
                .iter()
                .find(|x| (x.codec_id(), x.schema_version()) == key)
                .ok_or(PhysicsError::BinaryCapabilityMissing)?;
            let id = UserConstraintId::from_raw(r.u64()?);
            let ordinal = r.u32()?;
            if id.raw() >= next
                || blocks
                    .last()
                    .is_some_and(|b: &CustomBlock2d| b.id.raw() >= id.raw())
            {
                return Err(PhysicsError::BinaryMalformed);
            }
            let body_count = r.limited_records(
                baryx_foundation::BinaryLimitKind::Bodies,
                limits.max_bodies,
                8,
            )?;
            let mut ids = Vec::new();
            ids.try_reserve(body_count)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            let mut dynamic = false;
            for _ in 0..body_count {
                let raw = r.u64()?;
                let bid = BodyId::from_raw((raw >> 32) as u32, raw as u32);
                if ids.contains(&bid) || !world.body_ids.is_valid(bid.index, bid.generation) {
                    return Err(PhysicsError::InvalidHandle);
                }
                dynamic |= world
                    .body_slots
                    .get(bid.index as usize)
                    .is_some_and(|s| s.body_type() == BodyType::Dynamic);
                ids.push(bid);
            }
            if !dynamic {
                return Err(PhysicsError::InvalidParameter);
            }
            let support_count = r.limited_records(
                baryx_foundation::BinaryLimitKind::Bodies,
                limits.max_bodies,
                8,
            )?;
            let mut supports = Vec::new();
            supports
                .try_reserve(support_count)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            let mut prev_support: Option<u64> = None;
            for _ in 0..support_count {
                let raw = r.u64()?;
                if prev_support.is_some_and(|p| p >= raw) {
                    return Err(PhysicsError::BinaryMalformed);
                }
                prev_support = Some(raw);
                let sid = BodyId::from_raw((raw >> 32) as u32, raw as u32);
                if ids.contains(&sid) || !world.body_ids.is_valid(sid.index, sid.generation) {
                    return Err(PhysicsError::InvalidHandle);
                }
                supports.push(sid);
            }
            let nr = binary::read_len(r, MAX_USER_CONSTRAINT_ROWS_2D)?;
            if nr == 0 {
                return Err(PhysicsError::BinaryMalformed);
            }
            let mut rows = vec![ConstraintRow::default(); nr];
            for row in &mut rows {
                row.impulse = r.finite_f32()?;
                row.effective_mass = r.finite_f32()?;
                row.bias = r.finite_f32()?;
                row.min_impulse = r.finite_f32()?;
                row.max_impulse = r.finite_f32()?;
                row.softness.mass_scale = r.finite_f32()?;
                row.softness.bias_rate = r.finite_f32()?;
                row.softness.impulse_scale = r.finite_f32()?;
            }
            validate_custom_rows(&rows)?;
            let len = binary::read_len(r, limits.max_total_bytes)?;
            let bytes = r.bytes(len)?;
            codec.validate_payload(bytes)?;
            let object = codec.decode_payload(&ids, bytes)?.0;
            if object.bodies() != ids || object.row_count() != nr || object.block_order() != ordinal
            {
                return Err(PhysicsError::InvalidParameter);
            }
            let mut dep_supports = supports.clone();
            object.dynamic_support_bodies(&mut dep_supports);
            let mut owners = Vec::new();
            validate_custom_dependencies(
                object.as_ref(),
                &dep_supports,
                &world.body_ids,
                &world.body_slots,
                &mut owners,
            )?;
            blocks.push(CustomBlock2d {
                id,
                ordinal,
                permanent: ids,
                object,
                rows,
                candidate: vec![ConstraintRow::default(); nr],
                before: vec![0.0; nr],
                count: nr,
                live: Vec::new(),
                supports,
                owners,
                ends: Vec::new(),
                h: 0.0,
                steps: 1,
            });
        }
        Ok(Self {
            owner: Default::default(),
            next,
            blocks,
            spare: Vec::new(),
            order: Vec::new(),
        })
    }
}

impl CustomBlock2d {
    #[inline]
    fn block_is_active(
        &self,
        body_ids: &IdPool,
        bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
    ) -> bool {
        !self.object.bodies().iter().any(|&id| {
            !body_ids.is_valid(id.index, id.generation)
                || bodies[id.index as usize].disabled
                || bodies[id.index as usize].quarantined
        })
    }

    fn invalid(&self, awake: &[BodyState2d]) -> bool {
        self.ends.iter().any(|e| {
            e.dynamic && {
                let st = awake[decode_state_index(e.encoded)];
                !st.lin_vel.is_finite()
                    || !st.ang_vel.is_finite()
                    || !st.delta_pos.is_finite()
                    || !st.delta_rot.is_finite()
            }
        })
    }
    fn clear(&mut self) {
        for row in &mut self.rows {
            row.impulse = 0.0;
        }
    }
    fn velocity(
        &self,
        row: usize,
        awake: &[BodyState2d],
        readonly: &[BodyState2d],
    ) -> Result<f32, PhysicsError> {
        let mut v = 0.0f32;
        for e in &self.ends {
            let st = if e.dynamic {
                awake[decode_state_index(e.encoded)]
            } else {
                readonly[decode_state_index(e.encoded)]
            };
            let (j_lin, j_ang) = self.object.jacobian(row, e.body);
            if !j_lin.is_finite() || !j_ang.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            v += j_lin.dot(st.lin_vel) + (j_ang * st.ang_vel);
        }
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(v)
    }
    fn scatter(
        &self,
        row: usize,
        impulse: f32,
        awake: &mut [BodyState2d],
    ) -> Result<(), PhysicsError> {
        if !impulse.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        for e in &self.ends {
            if !e.dynamic {
                continue;
            }
            let (j_lin, j_ang) = self.object.jacobian(row, e.body);
            if !j_lin.is_finite() || !j_ang.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let st = &mut awake[decode_state_index(e.encoded)];
            st.lin_vel += crate::body::response(j_lin, e.inv_mass * impulse);
            st.ang_vel += e.inv_inertia * (j_ang * impulse);
            if !st.lin_vel.is_finite() || !st.ang_vel.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
        }
        Ok(())
    }
}

fn validate_custom_dependencies(
    object: &dyn UserConstraint2d,
    supports: &[BodyId],
    body_ids: &IdPool,
    body_slots: &PagedCowVec<BodySlot, 256>,
    owners: &mut Vec<SolverOwner>,
) -> Result<(), PhysicsError> {
    object.collect_dependencies(owners);
    for owner in owners.iter() {
        let SolverOwner::Rigid(i) = *owner else {
            return Err(PhysicsError::InvalidParameter);
        };
        let id = object
            .bodies()
            .iter()
            .chain(supports.iter())
            .find(|b| b.index == i)
            .ok_or(PhysicsError::InvalidHandle)?;
        if !body_ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        if body_slots
            .get(id.index as usize)
            .is_none_or(|s| s.body_type() != BodyType::Dynamic)
        {
            return Err(PhysicsError::InvalidParameter);
        }
    }
    Ok(())
}

fn validate_custom_rows(rows: &[ConstraintRow]) -> Result<(), PhysicsError> {
    for r in rows {
        if ![
            r.impulse,
            r.effective_mass,
            r.bias,
            r.min_impulse,
            r.max_impulse,
            r.softness.mass_scale,
            r.softness.bias_rate,
            r.softness.impulse_scale,
        ]
        .into_iter()
        .all(f32::is_finite)
        {
            return Err(PhysicsError::NonFinite);
        }
        if r.min_impulse > r.max_impulse || r.effective_mass < 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
    }
    Ok(())
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Number of active world-owned user constraint blocks.
    pub fn user_constraint_count(&self) -> usize {
        self.custom.blocks.len()
    }

    /// Registers a registry-serializable K-body [`UserConstraint2d`] block.
    /// At least one declared body must be dynamic.
    pub fn register_user_constraint<T: UserConstraint2d + Clone + 'static>(
        &mut self,
        object: T,
    ) -> Result<UserConstraintId, PhysicsError> {
        let count = object.row_count();
        if !(1..=MAX_USER_CONSTRAINT_ROWS_2D).contains(&count) {
            return Err(PhysicsError::InvalidParameter);
        }
        let bodies = object.bodies();
        let mut dynamic = false;
        for (i, &id) in bodies.iter().enumerate() {
            if bodies[..i].contains(&id) || !self.body_ids.is_valid(id.index, id.generation) {
                return Err(PhysicsError::InvalidHandle);
            }
            dynamic |= self
                .body_slots
                .get(id.index as usize)
                .is_some_and(|s| s.body_type() == BodyType::Dynamic);
        }
        if !dynamic {
            return Err(PhysicsError::InvalidParameter);
        }
        let mut initial_supports = Vec::new();
        object.dynamic_support_bodies(&mut initial_supports);
        let mut owners = Vec::new();
        validate_custom_dependencies(
            &object,
            &initial_supports,
            &self.body_ids,
            &self.body_slots,
            &mut owners,
        )?;

        let id = self
            .custom
            .owner
            .get_or_insert_default()
            .bind(self.custom.next);
        let next = id
            .raw()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        for &bid in bodies {
            self.wake_body_internal(bid.index as usize);
        }
        self.custom.next = next;
        self.custom.blocks.push(CustomBlock2d {
            id,
            permanent: bodies.to_vec(),
            ordinal: object.block_order(),
            object: Box::new(object),
            rows: vec![ConstraintRow::default(); count],
            candidate: vec![ConstraintRow::default(); count],
            before: vec![0.0; count],
            count,
            live: Vec::new(),
            supports: Vec::new(),
            owners,
            ends: Vec::new(),
            h: 0.0,
            steps: 1,
        });
        Ok(id)
    }

    /// Removes a previously registered [`UserConstraint2d`] block and invokes `on_removed`.
    pub fn remove_user_constraint(&mut self, id: UserConstraintId) -> Result<(), PhysicsError> {
        let pos = self
            .custom
            .blocks
            .iter()
            .position(|b| b.id == id)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mut block = self.custom.blocks.remove(pos);
        for &bid in block.object.bodies().iter().chain(&block.supports) {
            self.wake_queue.push(bid.index as usize);
        }
        block.object.on_removed();
        self.flush_wakes();
        Ok(())
    }

    /// Resolve a portable constraint ordinal after importing a snapshot.
    pub fn constraint_handle(&self, ordinal: u64) -> Option<UserConstraintId> {
        let blocks = &self.custom.blocks;
        blocks
            .binary_search_by_key(&ordinal, |b| b.id.raw())
            .ok()
            .map(|i| blocks[i].id)
    }
    /// Borrows a live registered [`UserConstraint2d`] by ID and concrete type.
    pub fn user_constraint<T: UserConstraint2d + 'static>(
        &self,
        id: UserConstraintId,
    ) -> Option<&T> {
        self.custom
            .blocks
            .iter()
            .find(|b| b.id == id)?
            .object
            .as_any()
            .downcast_ref()
    }

    /// Mutably borrows a live registered [`UserConstraint2d`] by ID and concrete type.
    pub fn user_constraint_mut<T: UserConstraint2d + 'static>(
        &mut self,
        id: UserConstraintId,
    ) -> Option<&mut T> {
        let i = self
            .custom
            .blocks
            .iter()
            .position(|b| b.id == id && b.object.as_any().is::<T>())?;
        let block = &self.custom.blocks[i];
        for &body in block.object.bodies().iter().chain(&block.supports) {
            if self.body_ids.is_valid(body.index, body.generation) {
                self.wake_queue.push(body.index as usize);
            }
        }
        self.flush_wakes();
        self.custom.blocks[i].object.any().downcast_mut()
    }
}
