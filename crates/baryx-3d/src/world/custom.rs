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
/// use body slot indices and are translated to awake indices when coloring. Implementations
/// update the accumulated scalar impulse in each row, including limits and softness.
/// The world scatters only the impulse delta through the supplied Jacobians.
pub trait UserConstraint3d: UserConstraint + Send + Sync {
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
trait Erased: UserConstraint3d {
    fn duplicate(&self) -> Box<dyn Erased>;
    fn copy_into(&self, d: &mut Box<dyn Erased>);
    fn any(&mut self) -> &mut dyn Any;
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
        self.rows = b.rows;
        self.count = b.count;
        b.object.copy_into(&mut self.object);
    }
}
#[derive(Default)]
pub(super) struct Custom {
    next: u64,
    blocks: Vec<Block>,
    order: Vec<(usize, usize)>,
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
    pub fn edges(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.blocks.iter().flat_map(|b| {
            b.object
                .bodies()
                .windows(2)
                .map(|x| (x[0].index, x[1].index))
        })
    }
    pub fn bodies(&self) -> impl Iterator<Item = BodyId> + '_ {
        self.blocks
            .iter()
            .flat_map(|b| b.object.bodies().iter().copied())
    }
    pub fn remove_body(&mut self, id: BodyId) {
        self.blocks.retain_mut(|b| {
            if b.object.bodies().contains(&id) {
                b.object.on_removed();
                false
            } else {
                true
            }
        })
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
            b.object.collect_dependencies(&mut b.owners);
            for owner in &mut b.owners {
                if let SolverOwner::Rigid(i) = owner {
                    let slot = s.slots.get(*i as usize).ok_or(BAD)?;
                    check(slot.set_index == SET_AWAKE)?;
                    *i = slot.local_index;
                }
            }
            let mut active = false;
            let mut steps = s.config.extra_substeps;
            let mut iters = s.config.extra_solver_iterations;
            for &body in b.object.bodies() {
                let slot = s.slot(body)?;
                if slot.set_index == SET_DISABLED {
                    active = false;
                    break;
                }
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
            let color = graph.try_reserve_color_owners(&b.owners)?;
            self.order.push((color, index));
            if !s.config.enable_warm_starting {
                for row in &mut b.rows {
                    row.impulse = 0.;
                }
            }
            b.object.prepare_step(&mut ConstraintStageContext {
                step: s.tick,
                substep: 0,
                h: b.h,
                block_order: index as u32,
                use_bias: false,
                rows: &mut b.rows[..b.count],
            });
        }
        self.order.sort_unstable();
        Ok(())
    }
    pub fn run(
        &mut self,
        states: &mut [BodyState3d],
        tick: u64,
        step: u32,
        iter: u32,
        phase: Stage,
        warm: bool,
    ) -> Res {
        for &(_, index) in &self.order {
            let b = &mut self.blocks[index];
            if step >= b.steps || iter >= b.iters {
                continue;
            }
            let rows = &mut b.rows[..b.count];
            let mut ctx = ConstraintStageContext {
                step: tick,
                substep: step,
                h: b.h,
                block_order: index as u32,
                use_bias: matches!(phase, Stage::Push),
                rows,
            };
            let mut old = [0.; 6];
            match phase {
                Stage::Warm => {
                    b.object.prepare_substep(&mut ctx);
                    if !warm {
                        for r in ctx.rows.iter_mut() {
                            r.impulse = 0.;
                        }
                    }
                    b.object.warm_start(&mut ctx);
                }
                Stage::Push | Stage::Relax => {
                    for (i, r) in ctx.rows.iter().enumerate() {
                        old[i] = r.impulse;
                        let mut velocity = 0.;
                        for e in &b.ends {
                            if e.slot.set_index == SET_AWAKE {
                                let v = states[e.slot.local_index as usize];
                                let (j, k) = b.object.jacobian(i, e.body);
                                velocity += j.dot(v.lin_vel) + k.dot(v.ang_vel);
                            }
                        }
                        finite(velocity.is_finite())?;
                        b.object.row_velocity(i, velocity);
                    }
                    b.object.solve_rows(&mut ctx);
                }
                Stage::Store => {
                    b.object.store_impulses(&ctx);
                    continue;
                }
            }
            for (i, row) in ctx.rows.iter().enumerate() {
                let impulse = row.impulse - old[i];
                finite(impulse.is_finite())?;
                for e in &b.ends {
                    if e.slot.body_type() != BodyType::Dynamic {
                        continue;
                    }
                    let (j, k) = b.object.jacobian(i, e.body);
                    finite(j.is_finite() && k.is_finite())?;
                    let v = &mut states[e.slot.local_index as usize];
                    v.lin_vel += product(e.rigid.inv_mass, j * impulse);
                    v.ang_vel += e.rigid.inv_i.mul_vec3(k * impulse);
                }
            }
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
        for &id in bodies {
            self.wake_body(id)?;
        }
        let id = UserConstraintId(self.s.custom.next);
        self.s.custom.next = id.0.checked_add(1).ok_or(PhysicsError::CapacityExceeded)?;
        self.s.custom.blocks.push(Block {
            id,
            object: Box::new(object),
            rows: [ConstraintRow::default(); 6],
            count,
            ends: Vec::new(),
            owners: Vec::new(),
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
        let mut block = self.s.custom.blocks.remove(i);
        for pair in block.object.bodies().windows(2) {
            self.unlink(pair[0], pair[1]);
        }
        block.object.on_removed();
        Ok(())
    }
}
