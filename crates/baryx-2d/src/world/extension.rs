//! Versioned, ordered extension slots. Each has an independent decode buffer.
use super::*;
use alloc::boxed::Box;
pub use baryx_core::{
    extension::{ConstraintRow, ConstraintStageContext, UserConstraint, WorldExtension},
    graph::SolverOwner,
};

/// One body's contribution to a custom row. Coefficients are in world axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jacobian2d {
    /// Zero-based scalar row within the block.
    pub row: u8,
    /// Must be declared by UserConstraint::bodies.
    pub body: BodyId,
    /// Linear impulse per unit row impulse.
    pub linear: Vec2,
    /// Angular impulse per unit row impulse.
    pub angular: f32,
}
/// A declared body's current solver pose, velocity and inverse inertia.
#[derive(Clone, Copy, Debug)]
pub struct SolverBody2d {
    /// Generational identity in registration order.
    pub id: BodyId,
    /// Body origin in the local simulation frame.
    pub pose: Transform2,
    /// Center of mass in the same frame.
    pub center: Vec2,
    /// Linear velocity of the center of mass.
    pub linear: Vec2,
    /// Angular velocity in radians per second.
    pub angular: f32,
    /// Inverse mass, zero for read-only bodies.
    pub inv_mass: f32,
    /// Inverse rotational inertia.
    pub inv_inertia: f32,
}
/// Host-solved rows. The host samples live poses after velocity integration and
/// runs sequential impulses after each built-in pass. Set bias to the desired
/// Jv (including any position correction), effective_mass to zero for automatic
/// inertia, and use Softness::RIGID for hard rows. The host owns impulse and
/// replaces UserConstraint::solve_rows. Other lifecycle callbacks still run.
pub trait UserConstraint2d: UserConstraint {
    /// Fill coefficients and limits. Each term must reference a declared body.
    /// Use at most one term per body per row. Terms reset to registration values
    /// on each substep. The body slice follows the declared body order.
    fn prepare_rows(
        &mut self,
        ctx: &mut ConstraintStageContext<'_>,
        bodies: &[SolverBody2d],
        terms: &mut [Jacobian2d],
    );
}
trait Module: Send + Sync {
    fn state(&self) -> &dyn WorldExtension;
    fn value(&self) -> &dyn core::any::Any;
    fn state_mut(&mut self) -> &mut dyn WorldExtension;
    fn constraint(&mut self) -> Option<&mut dyn UserConstraint> {
        None
    }
    fn solver(&mut self) -> Option<&mut dyn UserConstraint2d> {
        None
    }
    fn duplicate(&self) -> Box<dyn Module>;
}
struct Plain<T>(T);
struct Block<T>(T);
impl<T: WorldExtension + Clone + Send + Sync + 'static> Module for Plain<T> {
    fn value(&self) -> &dyn core::any::Any {
        &self.0
    }
    fn state(&self) -> &dyn WorldExtension {
        &self.0
    }
    fn state_mut(&mut self) -> &mut dyn WorldExtension {
        &mut self.0
    }
    fn duplicate(&self) -> Box<dyn Module> {
        Box::new(Self(self.0.clone()))
    }
}
impl<T: WorldExtension + UserConstraint + Clone + Send + Sync + 'static> Module for Block<T> {
    fn value(&self) -> &dyn core::any::Any {
        &self.0
    }
    fn state(&self) -> &dyn WorldExtension {
        &self.0
    }
    fn state_mut(&mut self) -> &mut dyn WorldExtension {
        &mut self.0
    }
    fn constraint(&mut self) -> Option<&mut dyn UserConstraint> {
        Some(&mut self.0)
    }
    fn duplicate(&self) -> Box<dyn Module> {
        Box::new(Self(self.0.clone()))
    }
}
struct Solved<T>(T);
impl<T: WorldExtension + UserConstraint2d + Clone + Send + Sync + 'static> Module for Solved<T> {
    fn solver(&mut self) -> Option<&mut dyn UserConstraint2d> {
        Some(&mut self.0)
    }
    fn value(&self) -> &dyn core::any::Any {
        &self.0
    }
    fn state(&self) -> &dyn WorldExtension {
        &self.0
    }
    fn state_mut(&mut self) -> &mut dyn WorldExtension {
        &mut self.0
    }
    fn constraint(&mut self) -> Option<&mut dyn UserConstraint> {
        Some(&mut self.0)
    }
    fn duplicate(&self) -> Box<dyn Module> {
        Box::new(Self(self.0.clone()))
    }
}
impl Clone for Box<dyn Module> {
    fn clone(&self) -> Self {
        self.duplicate()
    }
}
#[derive(Clone, Debug, Default, PartialEq)]
struct Schema {
    id: u32,
    version: u32,
    order: u32,
    count: u8,
    solved: bool,
    bodies: Vec<BodyId>,
    terms: Vec<Jacobian2d>,
}
#[derive(Clone, Debug, Default)]
pub(super) struct Payload {
    schema: Schema,
    active: bool,
    bytes: Vec<u8>,
    owners: Vec<SolverOwner>,
    rows: [ConstraintRow; 6],
}
#[derive(Clone)]
struct Slot {
    live: Box<dyn Module>,
    staging: Box<dyn Module>,
    schema: Schema,
    active: bool,
    rows: [ConstraintRow; 6],
    owners: Vec<SolverOwner>,
    next_owners: Vec<SolverOwner>,
    terms: Vec<Jacobian2d>,
    samples: Vec<SolverBody2d>,
    applied: [f32; 6],
    disabled: bool,
}
#[derive(Clone, Default)]
pub(crate) struct Extensions {
    slots: Vec<Slot>,
    backup: Vec<Vec<u8>>,
    restore_check: Vec<u8>,
    blocks: Vec<usize>,
    pub(super) wake_requests: Vec<BodyId>,
}
impl core::fmt::Debug for Extensions {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list()
            .entries(self.slots.iter().map(|s| &s.schema))
            .finish()
    }
}
impl Slot {
    fn clear_impulses(&mut self) {
        for r in &mut self.rows {
            r.impulse = 0.
        }
        self.applied = [0.; 6];
    }
    fn remove(&mut self) {
        if self.active {
            if let Some(c) = self.live.constraint() {
                c.on_removed()
            }
            self.active = false;
        }
    }
}
impl Extensions {
    // A cloned module can still refer to the same host state through an Arc.
    // Capture every payload before the first edit, including the failing slot.
    fn edit_extensions(
        &mut self,
        mut edit: impl FnMut(usize, &mut Slot) -> Result<(), PhysicsError>,
    ) -> Result<(), PhysicsError> {
        self.backup.resize_with(self.slots.len(), Vec::new);
        for (slot, old) in self.slots.iter().zip(&mut self.backup) {
            old.clear();
            slot.live.state().capture_tier1(old);
        }
        for i in 0..self.slots.len() {
            if let Err(e) = edit(i, &mut self.slots[i]) {
                return Err(self.rollback_extensions(i + 1, e));
            }
        }
        Ok(())
    }
    fn rollback_extensions(&mut self, count: usize, mut error: PhysicsError) -> PhysicsError {
        for (slot, bytes) in self.slots[..count].iter_mut().zip(&self.backup).rev() {
            if let Err(restore_error) = slot.live.state_mut().restore_tier1(bytes) {
                self.restore_check.clear();
                slot.live.state().capture_tier1(&mut self.restore_check);
                if &self.restore_check != bytes {
                    error = restore_error;
                }
            }
        }
        error
    }
    pub(super) fn abort_decode(&mut self, error: PhysicsError) -> PhysicsError {
        self.rollback_extensions(self.slots.len(), error)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub(super) fn capture_binary(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
        let states: Vec<&dyn WorldExtension> = self.slots.iter().map(|s| s.live.state()).collect();
        // Plain extension frames retain the shared v1 representation verbatim.
        if !self.has_blocks() {
            return baryx_core::binary::encode_extensions(&states, out);
        }
        let mut records = Vec::new();
        baryx_core::binary::encode_extensions(&states, &mut records)?;
        let mut w = baryx_foundation::binary::BinaryWriter::new(out);
        w.u64(records.len() as u64)?;
        w.bytes(&records)?;
        // Hosts own Tier-1 bytes. The engine owns row caches and dependency order.
        for slot in self.slots.iter().filter(|s| s.schema.count != 0) {
            w.u8(slot.active as u8)?;
            w.u8(slot.schema.count)?;
            for row in &slot.rows[..slot.schema.count as usize] {
                for v in values(row) {
                    w.finite_f32(v)?;
                }
            }
            w.u64(slot.owners.len() as u64)?;
            for owner in &slot.owners {
                let (tag, id) = match owner {
                    SolverOwner::Rigid(i) => (0, i),
                    SolverOwner::Articulation(i) => (1, i),
                };
                w.u8(tag)?;
                w.u32(*id)?;
            }
        }
        Ok(())
    }

    pub(super) fn restore_binary(
        &mut self,
        bytes: &[u8],
        ids: &IdPool,
        budget: &mut baryx_foundation::binary::BinaryBudget,
    ) -> Result<(), PhysicsError> {
        use baryx_foundation::binary::BinaryReader;
        let limits = budget.limits();
        let mut r = BinaryReader::new(bytes);
        let len = if self.has_blocks() {
            binary::read_len(&mut r, limits.max_total_bytes)?
        } else {
            r.remaining()
        };
        let raw = r.bytes(len)?;
        let records = baryx_core::binary::decode_extensions_with_limits(raw, limits)?;
        budget.charge(
            baryx_foundation::error::BinaryLimitKind::Extensions,
            records.len(),
        )?;
        if records.len() != self.slots.len() {
            return Err(PhysicsError::BinaryCapabilityMissing);
        }
        // Stage engine-owned metadata first. Restore inactive payloads too,
        // without invoking a removal callback while validating a save.
        self.wake_requests.clear();
        for (slot, record) in self.slots.iter_mut().zip(&records) {
            let schema = &slot.schema;
            if schema.id != record.extension_id || schema.version != record.schema_version {
                return Err(PhysicsError::BinaryCapabilityMissing);
            }
            if schema.count != 0 {
                let active = binary::read_bool(&mut r)?;
                if schema.count != r.u8()? {
                    return Err(PhysicsError::BinaryCapabilityMissing);
                }
                if active
                    && schema
                        .bodies
                        .iter()
                        .any(|id| !ids.is_valid(id.index, id.generation))
                {
                    return Err(PhysicsError::InvalidHandle);
                }
                slot.active = active;
                slot.owners.clear();
                slot.rows = Default::default();
                let rows = &mut slot.rows[..schema.count as usize];
                for row in rows.iter_mut() {
                    row.effective_mass = r.finite_f32()?;
                    row.bias = r.finite_f32()?;
                    row.softness.bias_rate = r.finite_f32()?;
                    row.softness.mass_scale = r.finite_f32()?;
                    row.softness.impulse_scale = r.finite_f32()?;
                    row.min_impulse = r.finite_f32()?;
                    row.max_impulse = r.finite_f32()?;
                    row.impulse = r.finite_f32()?;
                }
                validate_rows(rows)?;
                let owners = binary::count(&mut r, limits.max_total_bytes / 5, 5)?;
                for _ in 0..owners {
                    let tag = r.u8()?;
                    let id = r.u32()?;
                    slot.owners.push(match tag {
                        0 if schema.bodies.iter().any(|b| b.index == id) => SolverOwner::Rigid(id),
                        1 => SolverOwner::Articulation(id),
                        _ => return Err(PhysicsError::InvalidHandle),
                    });
                }
            }
        }
        binary::finish(&r)?;
        self.edit_extensions(|i, slot| {
            let schema = &slot.schema;
            slot.live.state_mut().restore_tier1(&records[i].payload)?;
            if slot.live.state().extension_id() != schema.id
                || slot.live.state().schema_version() != schema.version
                || slot
                    .live
                    .constraint()
                    .is_some_and(|c| c.bodies() != schema.bodies)
            {
                return Err(PhysicsError::InvalidParameter);
            }
            slot.staging = slot.live.duplicate();
            Ok(())
        })
    }
    fn insert(&mut self, module: Box<dyn Module>, mut schema: Schema) -> Result<(), PhysicsError> {
        schema.id = module.state().extension_id();
        schema.version = module.state().schema_version();
        if self.slots.iter().any(|s| s.schema.id == schema.id) {
            return Err(PhysicsError::InvalidParameter);
        }
        if schema.count > 0 {
            let pos = self
                .blocks
                .partition_point(|&i| self.slots[i].schema.order <= schema.order);
            self.blocks.insert(pos, self.slots.len());
        }
        self.slots.push(Slot {
            staging: module.clone(),
            live: module,
            schema,
            active: true,
            rows: [ConstraintRow::default(); 6],
            owners: Vec::new(),
            next_owners: Vec::new(),
            samples: Vec::new(),
            terms: Vec::new(),
            applied: [0.; 6],
            disabled: false,
        });
        Ok(())
    }
    pub(super) fn capture(&self, out: &mut Vec<Payload>) {
        out.resize_with(self.slots.len(), Payload::default);
        for (s, p) in self.slots.iter().zip(out) {
            if p.schema != s.schema {
                let Schema {
                    id,
                    version,
                    order,
                    count,
                    solved,
                    bodies,
                    terms,
                } = &s.schema;
                p.schema.id = *id;
                p.schema.version = *version;
                p.schema.order = *order;
                p.schema.count = *count;
                p.schema.solved = *solved;
                p.schema.bodies.clone_from(bodies);
                p.schema.terms.clone_from(terms);
            }
            p.active = s.active;
            p.rows = s.rows;
            p.owners.clone_from(&s.owners);
            p.bytes.clear();
            if s.active {
                s.live.state().capture_tier1(&mut p.bytes)
            }
        }
    }
    pub(super) fn restore(&mut self, src: &[Payload]) -> Result<(), PhysicsError> {
        if src.len() != self.slots.len()
            || self
                .slots
                .iter()
                .zip(src)
                .any(|(s, p)| s.schema != p.schema)
        {
            return Err(PhysicsError::InvalidParameter);
        }
        self.edit_extensions(|i, s| {
            let p = &src[i];
            if p.active {
                validate_rows(&p.rows[..s.schema.count as usize])?;
                s.live.state_mut().restore_tier1(&p.bytes)?;
                if s.live.state().extension_id() != s.schema.id
                    || s.live.state().schema_version() != s.schema.version
                    || s.live
                        .constraint()
                        .is_some_and(|c| c.bodies() != s.schema.bodies)
                {
                    return Err(PhysicsError::InvalidParameter);
                }
            }
            Ok(())
        })?;
        for (s, p) in self.slots.iter_mut().zip(src) {
            if !p.active {
                s.remove()
            }
            s.active = p.active;
            s.rows = p.rows;
            s.owners.clone_from(&p.owners);
        }
        Ok(())
    }
    pub(super) fn shift(&mut self, d: Vec2) -> Result<(), PhysicsError> {
        self.edit_extensions(|_, s| {
            if s.active {
                s.live.state_mut().on_shift_origin_2d(d)?;
            }
            Ok(())
        })
    }
    pub(super) fn destroy(&mut self, b: BodyId) {
        for s in &mut self.slots {
            if s.schema.bodies.contains(&b) {
                s.remove()
            }
        }
    }
    pub(super) fn hash(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.slots.len() as u64);
        for s in &self.slots {
            let m = &s.schema;
            h.push_u32(m.id);
            h.push_u32(m.version);
            h.push_u32(m.order);
            h.push_u32(m.count.into());
            h.push_u32(m.solved.into());
            h.push_u64(s.owners.len() as u64);
            for owner in &s.owners {
                match owner {
                    SolverOwner::Rigid(i) => {
                        h.push_u32(0);
                        h.push_u32(*i)
                    }
                    SolverOwner::Articulation(i) => {
                        h.push_u32(1);
                        h.push_u32(*i)
                    }
                }
            }
            h.push_u32(s.active.into());
            h.push_u64(m.bodies.len() as u64);
            for b in &m.bodies {
                h.push_u64(b.raw())
            }
            h.push_u64(m.terms.len() as u64);
            for t in &m.terms {
                h.push_u32(t.row.into());
                h.push_u64(t.body.raw());
                h.push_vec2(t.linear)?;
                h.push_f32(t.angular)?;
            }
            if !s.active {
                continue;
            }
            for row in &s.rows[..m.count as usize] {
                for x in values(row) {
                    h.push_f32(x)?;
                }
            }
            s.live.state().encode_deterministic(h);
        }
        Ok(())
    }
    pub(super) fn has_blocks(&self) -> bool {
        !self.blocks.is_empty()
    }
    pub(super) fn affected(&self, id: BodyId) -> bool {
        self.slots
            .iter()
            .any(|s| s.active && !s.disabled && s.schema.bodies.contains(&id))
    }
    // Keep live module state in the spare slot until all fallible stages succeed.
    pub(super) fn begin_trial(&mut self, backup: &[Payload]) -> Result<(), PhysicsError> {
        for &i in &self.blocks {
            let s = &mut self.slots[i];
            if s.active {
                s.staging.state_mut().restore_tier1(&backup[i].bytes)?;
            }
        }
        for &i in &self.blocks {
            let s = &mut self.slots[i];
            if s.active {
                core::mem::swap(&mut s.live, &mut s.staging)
            }
        }
        Ok(())
    }
    pub(super) fn abort_trial(&mut self, backup: &[Payload]) -> Result<(), PhysicsError> {
        let mut result = Ok(());
        for &i in &self.blocks {
            let s = &mut self.slots[i];
            if s.active {
                core::mem::swap(&mut s.live, &mut s.staging);
                // Clones can share host state, so swapping alone cannot undo callbacks.
                if let Err(err) = s.live.state_mut().restore_tier1(&backup[i].bytes) {
                    result = Err(err);
                }
                s.rows = backup[i].rows;
                s.owners.clone_from(&backup[i].owners);
            }
        }
        result
    }
    pub(crate) fn clear_impulses(&mut self) {
        for &i in &self.blocks {
            self.slots[i].clear_impulses()
        }
    }
    pub(super) fn dependencies(
        &mut self,
        ids: &IdPool,
        bodies: &mut [BodyData2d],
        slots: &PagedCowVec<BodySlot, 256>,
        wake: &mut Vec<usize>,
    ) -> Result<(), PhysicsError> {
        self.wake_requests.clear();
        for &index in &self.blocks {
            let s = &mut self.slots[index];
            if !s.active {
                continue;
            }
            let Some(c) = s.live.constraint() else {
                continue;
            };
            if c.bodies() != s.schema.bodies {
                return Err(PhysicsError::InvalidHandle);
            }
            s.next_owners.clear();
            c.collect_dependencies(&mut s.next_owners);
            let ids_in_block = &s.schema.bodies;
            if s.next_owners.iter().any(
                |o| matches!(o,SolverOwner::Rigid(i) if !ids_in_block.iter().any(|b| b.index==*i)),
            ) {
                return Err(PhysicsError::InvalidHandle);
            }
            s.disabled = false;
            for &id in ids_in_block {
                if !ids.is_valid(id.index, id.generation) {
                    return Err(PhysicsError::InvalidHandle);
                }
                let b = bodies
                    .get(id.index as usize)
                    .ok_or(PhysicsError::InvalidHandle)?;
                s.disabled |= b.disabled || b.quarantined;
                let owner = SolverOwner::Rigid(id.index);
                if !s.next_owners.contains(&owner) {
                    s.next_owners.push(owner)
                }
            }
            if s.disabled {
                s.clear_impulses();
                s.owners.clear();
                continue;
            }
            if s.next_owners != s.owners {
                for b in ids_in_block {
                    let i = b.index as usize;
                    if slots
                        .get(i)
                        .is_some_and(|slot| slot.body_type() == BodyType::Dynamic)
                    {
                        wake.push(i);
                    }
                }
                s.owners.clone_from(&s.next_owners);
            }
        }
        Ok(())
    }
    pub(super) fn connect(
        &self,
        islands: &mut IslandTracker,
        slots: &PagedCowVec<BodySlot, 256>,
        bodies: &[BodyData2d],
        dense: &[u32],
    ) {
        for s in self.slots.iter().filter(|s| s.active) {
            let mut first = None;
            for &owner in &s.owners {
                if let SolverOwner::Rigid(i) = owner
                    && slots
                        .get(i as usize)
                        .is_some_and(|b| b.body_type() == BodyType::Dynamic)
                    && !bodies[i as usize].quarantined
                {
                    let d = dense[i as usize];
                    if d != u32::MAX {
                        islands.union_dynamic(*first.get_or_insert(d), d);
                    }
                }
            }
        }
    }
    pub(super) fn reserve(
        &mut self,
        graph: &mut ConstraintGraph,
        dense: &[u32],
    ) -> Result<(), PhysicsError> {
        for &index in &self.blocks {
            let s = &mut self.slots[index];
            if s.active && !s.disabled {
                s.next_owners.clear();
                for &owner in &s.owners {
                    if let SolverOwner::Rigid(i) = owner {
                        let d = dense[i as usize];
                        if d != u32::MAX {
                            s.next_owners.push(SolverOwner::Rigid(d));
                        }
                    } else {
                        s.next_owners.push(owner);
                    }
                }
                if !s.next_owners.is_empty() {
                    graph.try_reserve_color_owners(&s.next_owners)?;
                }
            }
        }
        Ok(())
    }
    // A serial barrier after each built-in stage respects even overflow owners.
    // Explicit block order, then stable registration order for ties.
    pub(crate) fn run(
        &mut self,
        stage: Stage,
        step: u64,
        substep: u32,
        h: f32,
        scratch: &mut ScratchSolver2d,
        bodies: &mut [BodyData2d],
    ) -> Result<(), PhysicsError> {
        for &index in &self.blocks {
            let s = &mut self.slots[index];
            if !s.active || s.disabled {
                continue;
            }
            // Leave non-finite solver output to the world's quarantine/replay
            // path. Never feed it to a row builder or a healthy partner.
            let mut invalid = false;
            for &id in &s.schema.bodies {
                let (_, st) = read_body(id, bodies, scratch)?;
                invalid |= !st.lin_vel.is_finite()
                    || !st.ang_vel.is_finite()
                    || !st.delta_pos.is_finite()
                    || !st.delta_rot.is_finite();
            }
            if invalid {
                s.clear_impulses();
                continue;
            }
            let count = s.schema.count as usize;
            let mut candidate = s.rows;
            if matches!(stage, Stage::Substep) {
                s.applied = [0.; 6];
                s.terms.clone_from(&s.schema.terms);
                if s.schema.solved {
                    s.samples.clear();
                    for &id in &s.schema.bodies {
                        let (b, st) = read_body(id, bodies, scratch)?;
                        let center = b.world_center + st.delta_pos;
                        let q = (st.delta_rot * b.transform.q).normalize();
                        s.samples.push(SolverBody2d {
                            id,
                            pose: Transform2 {
                                p: center - q.rotate(b.local_center),
                                q,
                            },
                            center,
                            linear: st.lin_vel,
                            angular: st.ang_vel,
                            inv_mass: b.inv_mass,
                            inv_inertia: b.inv_inertia,
                        });
                    }
                }
            }
            {
                let mut ctx = ConstraintStageContext::new(
                    step,
                    substep,
                    h,
                    s.schema.order,
                    matches!(stage, Stage::Push),
                    &mut candidate[..count],
                );
                let c = s.live.constraint().ok_or(PhysicsError::InvalidHandle)?;
                match stage {
                    Stage::Step => c.prepare_step(&mut ctx),
                    Stage::Substep => c.prepare_substep(&mut ctx),
                    Stage::Warm => c.warm_start(&mut ctx),
                    Stage::Push | Stage::Relax if !s.schema.solved => c.solve_rows(&mut ctx),
                    Stage::Push | Stage::Relax => (),
                    Stage::Store => c.store_impulses(&ctx),
                }
                if matches!(stage, Stage::Substep)
                    && let Some(solver) = s.live.solver()
                {
                    validate_rows(&candidate[..count])?;
                    let mut ctx = ConstraintStageContext::new(
                        step,
                        substep,
                        h,
                        s.schema.order,
                        false,
                        &mut candidate[..count],
                    );
                    solver.prepare_rows(&mut ctx, &s.samples, &mut s.terms);
                    validate_terms(&s.terms, &s.schema.bodies, s.schema.count, true)?;
                }
            }
            validate_rows(&candidate[..count])?;
            if matches!(stage, Stage::Warm | Stage::Push | Stage::Relax) {
                s.apply_rows(
                    stage,
                    &mut candidate[..count],
                    scratch,
                    bodies,
                    &mut self.wake_requests,
                )?;
            }
            s.rows = candidate;
        }
        Ok(())
    }
}
impl Slot {
    fn apply_rows(
        &mut self,
        stage: Stage,
        rows: &mut [ConstraintRow],
        scratch: &mut ScratchSolver2d,
        bodies: &mut [BodyData2d],
        wake_requests: &mut Vec<BodyId>,
    ) -> Result<(), PhysicsError> {
        for (j, row) in rows.iter_mut().enumerate() {
            let terms = || self.terms.iter().filter(|t| t.row as usize == j);
            let old = self.applied[j];
            if self.schema.solved {
                if !matches!(stage, Stage::Warm) {
                    let mut jv = 0.;
                    let mut k = 0.;
                    for t in terms() {
                        let (b, st) = read_body(t.body, bodies, scratch)?;
                        jv += t.linear.dot(st.lin_vel) + t.angular * st.ang_vel;
                        k += t.linear.length_squared() * b.inv_mass
                            + t.angular * t.angular * b.inv_inertia;
                    }
                    let mass = if row.effective_mass == 0. && k > 0. {
                        1. / k
                    } else {
                        row.effective_mass
                    };
                    let soft = row.softness;
                    row.impulse =
                        old + soft.mass_scale * mass * (row.bias - jv) - soft.impulse_scale * old;
                }
                if !row.impulse.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                row.impulse = baryx_foundation::math::clamp_f32(
                    row.impulse,
                    row.min_impulse,
                    row.max_impulse,
                );
            }
            let delta = row.impulse - old;
            self.applied[j] = row.impulse;
            for t in terms() {
                let i = t.body.index as usize;
                let enc = *scratch
                    .body_to_encoded
                    .get(i)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let b = bodies.get_mut(i).ok_or(PhysicsError::InvalidHandle)?;
                if !is_dynamic_state(enc) {
                    if !b.awake
                        && b.inv_mass > 0.
                        && abs_f32(delta) > 1e-6
                        && !wake_requests.contains(&t.body)
                    {
                        wake_requests.push(t.body);
                    }
                    continue;
                }
                let state = scratch
                    .awake_states
                    .get_mut(decode_state_index(enc))
                    .ok_or(PhysicsError::InvalidHandle)?;
                state.lin_vel += t.linear * (delta * b.inv_mass);
                state.ang_vel += t.angular * (delta * b.inv_inertia);
                if abs_f32(delta) > 1e-6 {
                    b.sleep_time = 0.;
                }
            }
        }
        Ok(())
    }
}
fn read_body<'a>(
    id: BodyId,
    bodies: &'a [BodyData2d],
    scratch: &ScratchSolver2d,
) -> Result<(&'a BodyData2d, BodyState2d), PhysicsError> {
    let i = id.index as usize;
    let b = bodies.get(i).ok_or(PhysicsError::InvalidHandle)?;
    let enc = *scratch
        .body_to_encoded
        .get(i)
        .ok_or(PhysicsError::InvalidHandle)?;
    let states = if is_dynamic_state(enc) {
        &scratch.awake_states
    } else {
        &scratch.readonly_states
    };
    Ok((
        b,
        *states
            .get(decode_state_index(enc))
            .ok_or(PhysicsError::InvalidHandle)?,
    ))
}
fn validate_rows(rows: &[ConstraintRow]) -> Result<(), PhysicsError> {
    for row in rows {
        if values(row).iter().any(|v| !v.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        if row.min_impulse > row.max_impulse || row.effective_mass < 0. {
            return Err(PhysicsError::InvalidParameter);
        }
    }
    Ok(())
}
fn validate_terms(
    terms: &[Jacobian2d],
    bodies: &[BodyId],
    rows: u8,
    solved: bool,
) -> Result<(), PhysicsError> {
    if !(1..=6).contains(&rows)
        || terms.iter().enumerate().any(|(i, t)| {
            t.row >= rows
                || !t.linear.is_finite()
                || !t.angular.is_finite()
                || !bodies.contains(&t.body)
                || (solved
                    && terms[..i]
                        .iter()
                        .any(|v| v.row == t.row && v.body == t.body))
        })
    {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(())
}
fn values(r: &ConstraintRow) -> [f32; 8] {
    [
        r.effective_mass,
        r.bias,
        r.softness.bias_rate,
        r.softness.mass_scale,
        r.softness.impulse_scale,
        r.min_impulse,
        r.max_impulse,
        r.impulse,
    ]
}
#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Step,
    Substep,
    Warm,
    Push,
    Relax,
    Store,
}
impl World2d {
    /// Returns the number of currently active registered world extensions.
    #[inline]
    pub fn extension_count(&self) -> usize {
        self.extensions.slots.iter().filter(|s| s.active).count()
    }
    /// Read an active extension or constraint by its stable ID and concrete type.
    pub fn extension<T: WorldExtension + 'static>(&self, id: u32) -> Option<&T> {
        self.extensions
            .slots
            .iter()
            .find(|s| s.active && s.schema.id == id)?
            .live
            .value()
            .downcast_ref()
    }
    /// Register in deterministic order. Clone must create independent simulation state.
    /// Capture and restore must fully encode mutable state and reuse reserved buffers.
    pub fn register_extension<T: WorldExtension + Clone + Send + Sync + 'static>(
        &mut self,
        value: T,
    ) -> Result<(), PhysicsError> {
        self.extensions
            .insert(Box::new(Plain(value)), Schema::default())
    }
    /// Retire a registered extension by its stable ID. Existing snapshots require the same
    /// extension topology to be restored.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidHandle`] if no extension with `id` is registered.
    pub fn unregister_extension(&mut self, id: u32) -> Result<(), PhysicsError> {
        let pos = self
            .extensions
            .slots
            .iter()
            .position(|s| s.schema.id == id)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mut slot = self.extensions.slots.remove(pos);
        self.extensions.blocks.retain(|&i| i != pos);
        for i in &mut self.extensions.blocks {
            if *i > pos {
                *i -= 1;
            }
        }
        if slot.active && slot.schema.count > 0 {
            for &b in &slot.schema.bodies {
                self.wake_queue.push(b.index as usize);
            }
            slot.remove();
            self.flush_wakes();
        }
        Ok(())
    }
    /// Register lifecycle callbacks only. No impulses are applied without Jacobians.
    pub fn register_user_constraint<
        T: WorldExtension + UserConstraint + Clone + Send + Sync + 'static,
    >(
        &mut self,
        value: T,
        rows: u8,
        block_order: u32,
    ) -> Result<(), PhysicsError> {
        self.register_constraint_rows(value, rows, block_order, &[])
    }
    /// Register callback-solved constant world-space Jacobians. Warm impulses and solve deltas are
    /// applied to the declared bodies at the corresponding TGS barriers.
    pub fn register_constraint_rows<
        T: WorldExtension + UserConstraint + Clone + Send + Sync + 'static,
    >(
        &mut self,
        value: T,
        rows: u8,
        block_order: u32,
        terms: &[Jacobian2d],
    ) -> Result<(), PhysicsError> {
        let bodies = value.bodies().to_vec();
        self.register_block(
            Box::new(Block(value)),
            bodies,
            rows,
            block_order,
            terms,
            false,
        )
    }
    /// Register live coefficients for host evaluation, clamping and impulse application.
    /// See [UserConstraint2d] for coefficient conventions. For all constraint
    /// registrations, capture and restore must round-trip every mutable field.
    /// The world uses a spare instance to discard failed and quarantined solves.
    pub fn register_solved_rows<
        T: WorldExtension + UserConstraint2d + Clone + Send + Sync + 'static,
    >(
        &mut self,
        value: T,
        rows: u8,
        block_order: u32,
        terms: &[Jacobian2d],
    ) -> Result<(), PhysicsError> {
        let bodies = value.bodies().to_vec();
        self.register_block(
            Box::new(Solved(value)),
            bodies,
            rows,
            block_order,
            terms,
            true,
        )
    }
    fn register_block(
        &mut self,
        module: Box<dyn Module>,
        bodies: Vec<BodyId>,
        rows: u8,
        block_order: u32,
        terms: &[Jacobian2d],
        solved: bool,
    ) -> Result<(), PhysicsError> {
        validate_terms(terms, &bodies, rows, solved)?;
        if bodies
            .iter()
            .any(|b| !self.body_ids.is_valid(b.index, b.generation))
        {
            return Err(PhysicsError::InvalidHandle);
        }
        self.extensions.insert(
            module,
            Schema {
                solved,
                bodies,
                terms: terms.to_vec(),
                count: rows,
                order: block_order,
                ..Schema::default()
            },
        )
    }
    /// Deactivate a block. Its slot remains reserved for rollback into earlier ticks.
    pub fn remove_user_constraint(&mut self, id: u32) -> Result<(), PhysicsError> {
        let slot = self
            .extensions
            .slots
            .iter_mut()
            .find(|s| s.active && s.schema.id == id && s.schema.count > 0)
            .ok_or(PhysicsError::InvalidHandle)?;
        for &b in &slot.schema.bodies {
            self.wake_queue.push(b.index as usize);
        }
        slot.remove();
        self.flush_wakes();
        Ok(())
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Returns the number of currently active registered world extensions.
    #[inline]
    pub fn extension_count(&self) -> usize {
        self.inner.extension_count()
    }
    /// Register a versioned extension.
    pub fn register_extension<T: WorldExtension + Clone + Send + Sync + 'static>(
        &mut self,
        v: T,
    ) -> Result<(), PhysicsError> {
        self.inner.register_extension(v)
    }
    /// Retire a registered extension by its stable ID. Existing snapshots require the same
    /// extension topology to be restored.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::InvalidHandle`] if no extension with `id` is registered.
    pub fn unregister_extension(&mut self, id: u32) -> Result<(), PhysicsError> {
        self.inner.unregister_extension(id)
    }
    /// Register a rollback-aware scalar row block.
    pub fn register_user_constraint<
        T: WorldExtension + UserConstraint + Clone + Send + Sync + 'static,
    >(
        &mut self,
        v: T,
        n: u8,
        order: u32,
    ) -> Result<(), PhysicsError> {
        self.inner.register_user_constraint(v, n, order)
    }
    /// Register a row block with world-space Jacobians.
    pub fn register_constraint_rows<
        T: WorldExtension + UserConstraint + Clone + Send + Sync + 'static,
    >(
        &mut self,
        v: T,
        n: u8,
        order: u32,
        terms: &[Jacobian2d],
    ) -> Result<(), PhysicsError> {
        self.inner.register_constraint_rows(v, n, order, terms)
    }
    /// Register live coefficients for the local solver frame.
    pub fn register_solved_rows<
        T: WorldExtension + UserConstraint2d + Clone + Send + Sync + 'static,
    >(
        &mut self,
        value: T,
        rows: u8,
        order: u32,
        terms: &[Jacobian2d],
    ) -> Result<(), PhysicsError> {
        self.inner.register_solved_rows(value, rows, order, terms)
    }
    /// Deactivate a block, retaining its rollback slot.
    pub fn remove_user_constraint(&mut self, id: u32) -> Result<(), PhysicsError> {
        self.inner.remove_user_constraint(id)
    }
}

#[cfg(test)]
#[test]
fn poisoned_snapshot_row_is_rejected_before_commit() {
    #[derive(Clone)]
    struct Empty;
    impl UserConstraint for Empty {
        fn bodies(&self) -> &[BodyId] {
            &[]
        }
    }
    impl WorldExtension for Empty {
        fn extension_id(&self) -> u32 {
            17
        }
        fn capture_tier1(&self, _: &mut Vec<u8>) {}
        fn restore_tier1(&mut self, _: &[u8]) -> Result<(), PhysicsError> {
            Ok(())
        }
        fn encode_deterministic(&self, _: &mut CanonicalHasher) {}
    }
    let mut world = World2d::new();
    world.register_user_constraint(Empty, 1, 0).unwrap();
    let mut snapshot = World2dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    snapshot.extensions[0].rows[0].impulse = f32::NAN;
    world.set_gravity(Vec2::X).unwrap();
    let before = world.canonical_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        world.restore_snapshot(&snapshot),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
}
