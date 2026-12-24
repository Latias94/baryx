//! Ordered scalar K-body blocks. The shared graph assigns conflicts before SIMD dispatch.
use super::*;
use ::core::any::Any;
pub use baryx_core::extension::{ConstraintRow, ConstraintStageContext, UserConstraint};
/// Stable registration key. Keys are never reused along one timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserConstraintId(u64);
/// Extension of the dimension-neutral seven-stage contract with world-space Jacobians.
/// Clone must independently preserve all mutable simulation state. Implement clone_from
/// with reusable storage for heap-backed state. The body list is immutable after registration.
/// Dynamic bodies automatically contribute graph owners. Additional rigid dependencies
/// must name dynamic members of bodies(). Raw articulation slots are rejected. Implementations
/// update the accumulated scalar impulse in each row, including limits and softness.
/// The world scatters only the impulse delta through the supplied Jacobians.
pub trait UserConstraint3d: UserConstraint + Send + Sync {
    /// Stable execution order within a dynamic or ground pass. Ties use registration ID.
    fn block_order(&self) -> u32 {
        0
    }
    /// Opt into sequential solve_row calls instead of solve_rows.
    fn sequential_rows(&self) -> bool {
        false
    }
    /// Update one accumulated impulse using Jv after previous rows.
    fn solve_row(&mut self, _row: usize, _velocity: f32, _ctx: &mut ConstraintStageContext<'_>) {}
    /// Number of scalar rows in this ordered block, from one to six.
    fn row_count(&self) -> usize {
        1
    }
    /// Linear and angular Jacobians about the center of mass of the named participant.
    fn jacobian(&self, row: usize, body: BodyId) -> (Vec3, Vec3);
    /// Receives Jv before each solve. The solver applies changes to row.impulse.
    fn row_velocity(&mut self, _row: usize, _velocity: f32) {}
    /// Encode all state outside the engine-owned row cache, including model parameters.
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Res;
}

/// Versioned host codec registration for a user constraint type.
pub trait UserConstraintCodec3d: Send + Sync {
    /// Stable codec identifier.
    fn codec_id(&self) -> u32;
    /// Schema version understood by this codec.
    fn schema_version(&self) -> u32;
    /// Validates a detached Tier-1 payload before a world transaction commits it.
    fn validate_payload(&self, bytes: &[u8]) -> Res;
    /// Encode all application state. Return false for unrelated concrete types.
    /// The world carries body handles and solver rows separately.
    fn encode_payload(&self, _object: &dyn Any, _out: &mut Vec<u8>) -> Res<bool> {
        Ok(false)
    }
    /// Reconstruct a cloneable block without access to the sending process.
    fn decode_payload(&self, _bodies: &[BodyId], _bytes: &[u8]) -> Res<DecodedConstraint3d> {
        Err(PhysicsError::BinaryCapabilityMissing)
    }
}

/// Registry used to authorize versioned custom-constraint payloads in binary state frames.
#[derive(Default)]
pub struct CustomConstraintRegistry3d {
    codecs: Vec<Box<dyn UserConstraintCodec3d>>,
}

impl CustomConstraintRegistry3d {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }
    /// Registers a codec, rejecting duplicate identifier and schema pairs.
    pub fn register<T: UserConstraintCodec3d + 'static>(&mut self, codec: T) -> Res {
        if self.codecs.iter().any(|x| {
            x.codec_id() == codec.codec_id() && x.schema_version() == codec.schema_version()
        }) {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        self.codecs.push(Box::new(codec));
        Ok(())
    }
}
/// A type-erased constraint returned by a binary codec.
pub struct DecodedConstraint3d(Box<dyn Erased>);
impl DecodedConstraint3d {
    /// Wrap the same concrete type used for live registration.
    pub fn new<T: UserConstraint3d + Clone + 'static>(value: T) -> Self {
        Self(Box::new(value))
    }
}
#[path = "binary/custom.rs"]
mod wire;
trait Erased: UserConstraint3d {
    fn duplicate(&self) -> Box<dyn Erased>;
    fn copy_into(&self, d: &mut Box<dyn Erased>);
    fn any(&mut self) -> &mut dyn Any;
    fn as_any(&self) -> &dyn Any;
}
impl<T: UserConstraint3d + Clone + 'static> Erased for T {
    fn duplicate(&self) -> Box<dyn Erased> {
        Box::new(self.clone())
    }
    fn copy_into(&self, d: &mut Box<dyn Erased>) {
        if let Some(t) = d.any().downcast_mut::<T>() {
            t.clone_from(self)
        } else {
            *d = self.duplicate()
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn any(&mut self) -> &mut dyn Any {
        self
    }
}
#[derive(Clone, Copy)]
struct Endpoint {
    body: BodyId,
    slot: BodySlot,
    rigid: Rigid,
}
struct Block {
    id: UserConstraintId,
    ordinal: u32,
    object: Box<dyn Erased>,
    rows: [ConstraintRow; 6],
    count: usize,
    owners: Vec<SolverOwner>,
    ends: Vec<Endpoint>,
    steps: u32,
    iters: u32,
    h: f32,
}
impl Clone for Block {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            ordinal: self.ordinal,
            object: self.object.duplicate(),
            rows: self.rows,
            count: self.count,
            owners: Vec::new(),
            ends: Vec::new(),
            steps: 0,
            iters: 0,
            h: 0.,
        }
    }
    fn clone_from(&mut self, b: &Self) {
        self.id = b.id;
        self.ordinal = b.ordinal;
        self.rows = b.rows;
        self.count = b.count;
        b.object.copy_into(&mut self.object);
    }
}
#[derive(Default)]
pub(super) struct Custom {
    next: u64,
    blocks: Vec<Block>,
    order: Vec<(bool, u32, u64, usize)>,
}
impl Custom {
    pub fn bytes(&self) -> usize {
        self.blocks.len() * size_of::<Block>()
            + self
                .blocks
                .iter()
                .map(|b| ::core::mem::size_of_val(b.object.as_ref()))
                .sum::<usize>()
    }
    pub fn copy_to(&self, d: &mut Self) {
        d.next = self.next;
        d.blocks.clone_from(&self.blocks);
        d.order.clear();
    }
    pub fn hash(&self, h: &mut CanonicalHasher) -> Res {
        h.push_u64(self.next);
        h.push_u64(self.blocks.len() as u64);
        for b in &self.blocks {
            h.push_u64(b.id.0);
            h.push_u32(b.ordinal);
            h.push_u64(b.object.bodies().len() as u64);
            for id in b.object.bodies() {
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
    pub fn edges<'a, P: WorldPos3>(
        &'a self,
        s: &'a State<P>,
    ) -> impl Iterator<Item = (u32, u32)> + 'a {
        self.blocks.iter().flat_map(move |b| {
            let ids = b.object.bodies();
            let enabled = ids
                .iter()
                .all(|&id| s.slot(id).is_ok_and(|slot| slot.set_index != SET_DISABLED));
            let active = ids.iter().copied().filter(move |&id| {
                enabled
                    && s.slot(id).is_ok_and(|slot| {
                        slot.body_type() == BodyType::Dynamic && slot.set_index == SET_AWAKE
                    })
            });
            active
                .clone()
                .zip(active.skip(1))
                .map(|(a, b)| (a.index, b.index))
        })
    }
    pub fn bodies(&self) -> impl Iterator<Item = BodyId> + '_ {
        self.blocks
            .iter()
            .flat_map(|b| b.object.bodies().iter().copied())
    }
    fn unlink_block(block: &Block, g: &mut PersistentIslandGraph) {
        for id in block.object.bodies() {
            if let Some(island) = g.island_of(id.index) {
                g.mark_edge_removed(island);
            }
        }
    }
    pub fn participant_changed(&self, id: BodyId, g: &mut PersistentIslandGraph) -> bool {
        let mut changed = false;
        for block in &self.blocks {
            if block.object.bodies().contains(&id) {
                Self::unlink_block(block, g);
                changed = true;
            }
        }
        changed
    }
    fn retire(&mut self, i: usize, g: &mut PersistentIslandGraph) {
        Self::unlink_block(&self.blocks[i], g);
        self.blocks.remove(i).object.on_removed();
    }
    pub fn remove_body(&mut self, id: BodyId, g: &mut PersistentIslandGraph) {
        for i in (0..self.blocks.len()).rev() {
            if self.blocks[i].object.bodies().contains(&id) {
                self.retire(i, g);
            }
        }
    }
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
    pub fn prepare<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        graph: &mut ConstraintGraph,
        g: &PersistentIslandGraph,
        dt: f32,
    ) -> Res {
        self.order.clear();
        for (index, b) in self.blocks.iter_mut().enumerate() {
            b.owners.clear();
            b.ends.clear();
            if b.object
                .bodies()
                .iter()
                .any(|&id| s.slot(id).is_ok_and(|x| x.set_index == SET_DISABLED))
            {
                continue;
            }
            dependencies(b.object.as_ref(), s, &mut b.owners)?;
            // Additional dependencies have already been validated as members.
            b.owners.clear();
            let mut active = false;
            let mut steps = s.config.extra_substeps;
            let mut iters = s.config.extra_solver_iterations;
            for &body in b.object.bodies() {
                let slot = s.slot(body)?;
                if slot.body_type() == BodyType::Dynamic {
                    check(slot.set_index == SET_AWAKE)?;
                    active = true;
                    let owner = SolverOwner::Rigid(slot.local_index);
                    if !b.owners.contains(&owner) {
                        b.owners.push(owner);
                    }
                    if let Some((_, _, x, y)) = g.island_of(body.index).and_then(|i| g.state(i)) {
                        steps = steps.max(x);
                        iters = iters.max(y);
                    }
                }
                b.ends.push(Endpoint {
                    body,
                    slot,
                    rigid: s.sim(slot).rigid(slot.locked_axes().0),
                });
            }
            if !active {
                continue;
            }
            b.steps = s.config.substeps + steps;
            b.iters = iters + 1;
            b.h = dt / b.steps as f32;
            graph.try_reserve_color_owners(&b.owners)?;
            if b.invalid(&s.sets.awake_set.states) {
                b.clear();
                continue;
            }
            self.order
                .push((b.owners.len() == 1, b.ordinal, b.id.0, index));
        }
        self.order.sort_unstable();
        for &(_, _, _, index) in &self.order {
            let b = &mut self.blocks[index];
            if !s.config.enable_warm_starting {
                b.clear();
            }
            let mut candidate = b.rows;
            b.object.prepare_step(&mut ConstraintStageContext::new(
                s.tick,
                0,
                b.h,
                b.ordinal,
                false,
                &mut candidate[..b.count],
            ));
            validate(&candidate[..b.count])?;
            b.rows = candidate;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn run<P: WorldPos3>(
        &mut self,
        states: &mut [BodyState3d],
        sims: &[BodySim3d<P>],
        tick: u64,
        step: u32,
        iter: u32,
        phase: Stage,
        warm: bool,
        ground: bool,
    ) -> Res {
        for &(static_pass, _, _, index) in &self.order {
            let b = &mut self.blocks[index];
            if static_pass != ground || step >= b.steps || iter >= b.iters {
                continue;
            }
            if b.invalid(states) {
                b.clear();
                continue;
            }
            for e in &mut b.ends {
                if e.slot.set_index == SET_AWAKE {
                    let i = e.slot.local_index as usize;
                    let mut sim = sims[i];
                    sim.rotation = states[i].delta_rot * sim.rotation;
                    e.rigid = sim.rigid(e.slot.locked_axes().0);
                    e.rigid.state = states[i];
                }
            }
            let mut candidate = b.rows;
            // Reborrow the host array for every callback. The public context can be rebound.
            macro_rules! ctx {
                () => {
                    ConstraintStageContext::new(
                        tick,
                        step,
                        b.h,
                        b.ordinal,
                        matches!(phase, Stage::Push),
                        &mut candidate[..b.count],
                    )
                };
            }
            match phase {
                Stage::Warm => {
                    b.object.prepare_substep(&mut ctx!());
                    validate(&candidate[..b.count])?;
                    if !warm {
                        b.rows = candidate;
                        b.clear();
                        continue;
                    }
                    b.object.warm_start(&mut ctx!());
                    validate(&candidate[..b.count])?;
                    for (i, row) in candidate[..b.count].iter().enumerate() {
                        b.scatter(i, row.impulse)?;
                    }
                }
                Stage::Push | Stage::Relax if b.object.sequential_rows() => {
                    for i in 0..b.count {
                        let velocity = b.velocity(i)?;
                        let before = candidate;
                        b.object.solve_row(i, velocity, &mut ctx!());
                        validate(&candidate[..b.count])?;
                        check(
                            (0..b.count)
                                .all(|j| j == i || candidate[j].impulse == before[j].impulse),
                        )?;
                        b.scatter(i, candidate[i].impulse - before[i].impulse)?;
                    }
                }
                Stage::Push | Stage::Relax => {
                    for i in 0..b.count {
                        let v = b.velocity(i)?;
                        b.object.row_velocity(i, v);
                    }
                    b.object.solve_rows(&mut ctx!());
                    validate(&candidate[..b.count])?;
                    for (i, row) in candidate[..b.count].iter().enumerate() {
                        b.scatter(i, row.impulse - b.rows[i].impulse)?;
                    }
                }
                Stage::Store => {
                    b.object.store_impulses(&ctx!());
                    continue;
                }
            }
            b.rows = candidate;
            for e in &b.ends {
                if e.slot.body_type() == BodyType::Dynamic {
                    states[e.slot.local_index as usize] = e.rigid.state;
                }
            }
        }
        Ok(())
    }
}
fn dependencies<P: WorldPos3>(
    object: &dyn UserConstraint3d,
    s: &State<P>,
    owners: &mut Vec<SolverOwner>,
) -> Res {
    object.collect_dependencies(owners);
    for owner in owners.iter_mut() {
        let SolverOwner::Rigid(i) = owner else {
            return Err(BAD);
        };
        let id = object
            .bodies()
            .iter()
            .find(|id| id.index == *i)
            .ok_or(BAD)?;
        let slot = s.slot(*id)?;
        check(slot.body_type() == BodyType::Dynamic)?;
        *i = slot.local_index;
    }
    Ok(())
}
fn validate(rows: &[ConstraintRow]) -> Res {
    for r in rows {
        finite(
            [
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
            .all(f32::is_finite),
        )?;
        check(r.min_impulse <= r.max_impulse)?;
    }
    Ok(())
}
impl Block {
    fn invalid(&self, states: &[BodyState3d]) -> bool {
        self.ends.iter().any(|e| {
            e.slot.set_index == SET_AWAKE && {
                let v = states[e.slot.local_index as usize];
                v.flags != 0
                    || !v.lin_vel.is_finite()
                    || !v.ang_vel.is_finite()
                    || !v.delta_pos.is_finite()
                    || !v.delta_rot.is_finite()
            }
        })
    }
    fn clear(&mut self) {
        for row in &mut self.rows {
            row.impulse = 0.;
        }
    }
    fn velocity(&self, i: usize) -> Res<f32> {
        let mut v = 0.;
        for e in &self.ends {
            if e.slot.set_index == SET_AWAKE {
                let (j, k) = self.object.jacobian(i, e.body);
                v += j.dot(e.rigid.state.lin_vel) + k.dot(e.rigid.state.ang_vel);
            }
        }
        finite(v.is_finite())?;
        Ok(v)
    }
    fn scatter(&mut self, i: usize, impulse: f32) -> Res {
        finite(impulse.is_finite())?;
        for e in &mut self.ends {
            if e.slot.body_type() != BodyType::Dynamic {
                continue;
            }
            let (j, k) = self.object.jacobian(i, e.body);
            let v = &mut e.rigid.state;
            v.lin_vel += product(e.rigid.inv_mass, j * impulse);
            v.ang_vel += e.rigid.inv_i.mul_vec3(k * impulse);
            finite(v.lin_vel.is_finite() && v.ang_vel.is_finite())?;
        }
        Ok(())
    }
}
#[derive(Clone, Copy)]
pub(super) enum Stage {
    Warm,
    Push,
    Relax,
    Store,
}
impl<P: WorldPos3> World3dCore<P> {
    /// Register a rollback-cloneable K-body block. At least one endpoint must be dynamic.
    pub fn register_user_constraint<T: UserConstraint3d + Clone + 'static>(
        &mut self,
        object: T,
    ) -> Res<UserConstraintId> {
        let count = object.row_count();
        check((1..=6).contains(&count))?;
        let bodies = object.bodies();
        let mut dynamic = false;
        for (i, &id) in bodies.iter().enumerate() {
            check(!bodies[..i].contains(&id))?;
            dynamic |= self.s.slot(id)?.body_type() == BodyType::Dynamic;
        }
        check(dynamic)?;
        let mut owners = Vec::new();
        if bodies
            .iter()
            .all(|&id| self.s.slot(id).is_ok_and(|x| x.set_index != SET_DISABLED))
        {
            dependencies(&object, &self.s, &mut owners)?;
        }
        if self.limits.is_some() {
            let mut plan = ::core::mem::take(&mut self.pools.plan);
            plan.clear();
            for &id in bodies {
                plan.wake(&self.s, self.s.slot(id)?)?;
            }
            let res = plan.check(self);
            self.pools.plan = plan;
            res?;
        }

        let id = UserConstraintId(self.s.custom.next);
        let next = id.0.checked_add(1).ok_or(PhysicsError::CapacityExceeded)?;
        for &id in bodies {
            self.wake_body(id)?;
        }
        self.s.custom.next = next;
        self.s.custom.blocks.push(Block {
            id,
            ordinal: object.block_order(),
            object: Box::new(object),
            rows: [ConstraintRow::default(); 6],
            count,
            ends: Vec::new(),
            owners,
            steps: 0,
            iters: 0,
            h: 0.,
        });
        self.broad.relink = true;
        Ok(id)
    }
    /// Release the block and retire its island edges.
    pub fn remove_user_constraint(&mut self, id: UserConstraintId) -> Res {
        let i = self
            .s
            .custom
            .blocks
            .iter()
            .position(|b| b.id == id)
            .ok_or(BAD)?;
        self.s.custom.retire(i, &mut self.islands);
        Ok(())
    }
}
