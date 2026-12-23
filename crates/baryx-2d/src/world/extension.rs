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
trait Module: Send + Sync {
    fn state(&self) -> &dyn WorldExtension;
    fn value(&self) -> &dyn core::any::Any;
    fn state_mut(&mut self) -> &mut dyn WorldExtension;
    fn constraint(&mut self) -> Option<&mut dyn UserConstraint> {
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
    bodies: Vec<BodyId>,
    terms: Vec<Jacobian2d>,
}
#[derive(Clone, Debug, Default)]
pub(super) struct Payload {
    schema: Schema,
    active: bool,
    bytes: Vec<u8>,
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
}
#[derive(Clone, Default)]
pub(crate) struct Extensions {
    slots: Vec<Slot>,
    blocks: Vec<usize>,
}
impl core::fmt::Debug for Extensions {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list()
            .entries(self.slots.iter().map(|s| &s.schema))
            .finish()
    }
}
impl Slot {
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
        });
        Ok(())
    }
    pub(super) fn capture(&self, out: &mut Vec<Payload>) {
        out.resize_with(self.slots.len(), Payload::default);
        for (s, p) in self.slots.iter().zip(out) {
            if p.schema != s.schema {
                p.schema = s.schema.clone()
            }
            p.active = s.active;
            p.rows = s.rows;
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
        for (s, p) in self.slots.iter_mut().zip(src) {
            if p.active {
                s.staging.state_mut().restore_tier1(&p.bytes)?;
                if s.staging.state().extension_id() != s.schema.id
                    || s.staging.state().schema_version() != s.schema.version
                    || s.staging
                        .constraint()
                        .is_some_and(|c| c.bodies() != s.schema.bodies)
                {
                    return Err(PhysicsError::InvalidParameter);
                }
            }
        }
        for (s, p) in self.slots.iter_mut().zip(src) {
            if p.active {
                core::mem::swap(&mut s.live, &mut s.staging)
            } else {
                s.remove()
            }
            s.active = p.active;
            s.rows = p.rows;
        }
        Ok(())
    }
    pub(super) fn shift(&mut self, d: Vec2) {
        for s in &mut self.slots {
            if s.active {
                s.live.state_mut().on_shift_origin_2d(d)
            }
        }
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
    pub(super) fn dependencies(
        &mut self,
        ids: &IdPool,
        bodies: &mut [BodyData2d],
        slots: &PagedCowVec<BodySlot, 256>,
    ) -> Result<(), PhysicsError> {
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
            s.owners.clear();
            c.collect_dependencies(&mut s.owners);
            for &id in &s.schema.bodies {
                if !ids.is_valid(id.index, id.generation) {
                    return Err(PhysicsError::InvalidHandle);
                }
                let owner = SolverOwner::Rigid(id.index);
                if !s.owners.contains(&owner) {
                    s.owners.push(owner)
                }
            }
            for &owner in &s.owners {
                if let SolverOwner::Rigid(i) = owner {
                    let i = i as usize;
                    let slot = slots
                        .get(i)
                        .filter(|b| b.is_alive())
                        .ok_or(PhysicsError::InvalidHandle)?;
                    if slot.body_type() == BodyType::Dynamic && !bodies[i].quarantined {
                        bodies[i].awake = true;
                        bodies[i].sleep_time = 0.;
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn connect(
        &self,
        islands: &mut IslandTracker,
        slots: &PagedCowVec<BodySlot, 256>,
        bodies: &[BodyData2d],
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
                    islands.union_dynamic(*first.get_or_insert(i), i);
                }
            }
        }
    }
    pub(super) fn reserve(&self, graph: &mut ConstraintGraph) -> Result<(), PhysicsError> {
        for &index in &self.blocks {
            let s = &self.slots[index];
            if s.active {
                graph.try_reserve_color_owners(&s.owners)?;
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
        bodies: &[BodyData2d],
    ) -> Result<(), PhysicsError> {
        for &index in &self.blocks {
            let s = &mut self.slots[index];
            if !s.active {
                continue;
            }
            let Some(c) = s.live.constraint() else {
                continue;
            };
            let previous = s.rows;
            let mut ctx = ConstraintStageContext {
                step,
                substep,
                h,
                block_order: s.schema.order,
                use_bias: matches!(stage, Stage::Push),
                rows: &mut s.rows[..s.schema.count as usize],
            };
            match stage {
                Stage::Step => c.prepare_step(&mut ctx),
                Stage::Substep => c.prepare_substep(&mut ctx),
                Stage::Warm => c.warm_start(&mut ctx),
                Stage::Push | Stage::Relax => c.solve_rows(&mut ctx),
                Stage::Store => c.store_impulses(&ctx),
            }
            for row in ctx.rows.iter() {
                if values(row).iter().any(|v| !v.is_finite()) {
                    return Err(PhysicsError::NonFinite);
                }
                if row.min_impulse > row.max_impulse || row.effective_mass < 0. {
                    return Err(PhysicsError::InvalidParameter);
                }
            }
            if !matches!(stage, Stage::Warm | Stage::Push | Stage::Relax) {
                continue;
            }
            for t in &s.schema.terms {
                let i = t.body.index as usize;
                let enc = scratch.body_to_encoded[i];
                if !is_dynamic_state(enc) {
                    continue;
                }
                let j = t.row as usize;
                let delta = ctx.rows[j].impulse
                    - if matches!(stage, Stage::Warm) {
                        0.
                    } else {
                        previous[j].impulse
                    };
                let state = &mut scratch.awake_states[decode_state_index(enc)];
                state.lin_vel += t.linear * (delta * bodies[i].inv_mass);
                state.ang_vel += t.angular * (delta * bodies[i].inv_inertia);
            }
        }
        Ok(())
    }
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
    /// Register a rollback-aware scalar row block with host-managed impulse application.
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
    /// Register constant world-space Jacobians. Warm impulses and solve deltas are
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
        if !(1..=6).contains(&rows)
            || terms.iter().any(|t| {
                t.row >= rows
                    || !t.linear.is_finite()
                    || !t.angular.is_finite()
                    || !value.bodies().contains(&t.body)
            })
        {
            return Err(PhysicsError::InvalidParameter);
        }
        let bodies = value.bodies().to_vec();
        if bodies
            .iter()
            .any(|b| !self.body_ids.is_valid(b.index, b.generation))
        {
            return Err(PhysicsError::InvalidHandle);
        }
        self.extensions.insert(
            Box::new(Block(value)),
            Schema {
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
        slot.remove();
        Ok(())
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Register a versioned extension.
    pub fn register_extension<T: WorldExtension + Clone + Send + Sync + 'static>(
        &mut self,
        v: T,
    ) -> Result<(), PhysicsError> {
        self.inner.register_extension(v)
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
    /// Deactivate a block, retaining its rollback slot.
    pub fn remove_user_constraint(&mut self, id: u32) -> Result<(), PhysicsError> {
        self.inner.remove_user_constraint(id)
    }
}
