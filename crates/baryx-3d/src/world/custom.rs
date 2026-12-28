//! Ordered scalar K-body blocks. The shared graph assigns conflicts before SIMD dispatch.
use super::*;
use ::core::any::Any;
use alloc::vec;
pub use baryx_core::extension::{ConstraintRow, ConstraintStageContext, UserConstraint};

/// Maximum number of scalar constraint rows supported per [`UserConstraint3d`] block.
pub use baryx_core::MAX_USER_CONSTRAINT_ROWS_3D;

/// Apply one TGS Projected Gauss-Seidel step to a [`ConstraintRow`] using its
/// effective mass, softness (`mass_scale`, `bias_rate`, `impulse_scale`), and clamp bounds.
///
/// Pass `use_bias = true` in `Push` (`ctx.use_bias`) and `use_bias = false`
/// in `Relax` (zero-bias velocity relaxation). Returns the applied impulse delta.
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
/// Extension of the dimension-neutral seven-stage contract with world-space Jacobians.
/// Clone must independently preserve all mutable simulation state. Implement clone_from
/// with reusable storage for heap-backed state. The permanent body list returned by `bodies()`
/// is immutable after registration; transient dynamic supports (such as ground bodies beneath
/// vehicle wheels) should be reported via [`Self::dynamic_support_bodies`] instead so destroying
/// or disabling a support never destroys the constraint. Dynamic bodies automatically contribute
/// graph owners. Additional rigid dependencies must name dynamic members of bodies(). Raw
/// articulation slots are rejected. Implementations update the accumulated scalar impulse in
/// each row, including limits and softness. The world scatters only the impulse delta through
/// the supplied Jacobians.
pub trait UserConstraint3d: UserConstraint + Send + Sync {
    /// Borrow a registered block for a fallible controller update. Pass false only
    /// for bookkeeping that leaves sleeping endpoints, support edges and rows unchanged.
    /// Parameter edits should wake the island as in [World3dCore::user_constraint_mut].
    fn edit_state<P: WorldPos3>(
        world: &mut World3dCore<P>,
        id: UserConstraintId,
        wake: bool,
    ) -> Res<&mut Self>
    where
        Self: Sized + 'static,
    {
        if wake {
            world.edit_registered(id)
        } else {
            world.registered_mut(id)
        }
    }

    /// Stable execution order within a dynamic or ground pass. Ties use registration ID.
    fn block_order(&self) -> u32 {
        0
    }
    /// Selects local quarantine for invalid row values or scatter impulses.
    ///
    /// The default propagates callback errors through a step transaction.
    /// With local quarantine, invalid rows are cleared and the dynamic endpoints
    /// are quarantined. The rest of the world completes the step.
    fn quarantine_on_solver_error(&self) -> bool {
        false
    }
    /// Whether this constraint keeps its participating islands awake.
    /// Defaults to `true` for conservative backwards compatibility; override to `false`
    /// when a constraint (such as a parked vehicle) allows its chassis and supports to sleep.
    fn prevents_sleep(&self) -> bool {
        true
    }
    /// Append any transient dynamic support bodies currently coupled to this constraint
    /// (for example, dynamic ferry planks beneath wheels). Called before island linking;
    /// the world deduplicates by full [`BodyId`] and ignores destroyed, disabled, or
    /// non-dynamic handles cleanly without retiring the constraint.
    fn dynamic_support_bodies(&self, _out: &mut Vec<BodyId>) {}
    /// Append dynamic bodies that may participate only if independently awake.
    /// These supports never propagate wakes. Active supports take precedence.
    fn passive_dynamic_support_bodies(&self, _out: &mut Vec<BodyId>) {}
    /// Append transient support links before island linking. Stale and quarantined
    /// links are ignored. Include persistent support choices in encode_deterministic.
    #[cfg(feature = "articulation")]
    fn articulation_support_links(&self, _out: &mut Vec<ArticulationLinkId>) {}
    /// Synchronize transient support state with the deduplicated live links before preparation.
    #[cfg(feature = "articulation")]
    fn sync_live_articulation_supports(&mut self, _live: &[ArticulationLinkId]) {}
    /// World-space row Jacobian at the link center of mass, linear part first.
    #[cfg(feature = "articulation")]
    fn link_jacobian(&self, _row: usize, _link: ArticulationLinkId) -> (Vec3, Vec3) {
        (Vec3::ZERO, Vec3::ZERO)
    }
    /// Opt into sequential solve_row calls instead of solve_rows.
    fn sequential_rows(&self) -> bool {
        false
    }
    /// Update one accumulated impulse using Jv after previous rows.
    fn solve_row(&mut self, _row: usize, _velocity: f32, _ctx: &mut ConstraintStageContext<'_>) {}
    /// Number of scalar rows in this ordered block, from `1` to [`MAX_USER_CONSTRAINT_ROWS_3D`].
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
    /// Validate and reconstruct a block inside a world whose position precision
    /// has already been checked against the binary header. Precision-dependent
    /// codecs may use this context to read older, untagged payloads.
    fn decode_world_payload(
        &self,
        bodies: &[BodyId],
        bytes: &[u8],
        _is_f64: bool,
    ) -> Res<DecodedConstraint3d> {
        self.validate_payload(bytes)?;
        self.decode_payload(bodies, bytes)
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
    fn codecs(&self) -> impl Iterator<Item = &dyn UserConstraintCodec3d> {
        ::core::iter::once(&cable::CableCodec as &dyn UserConstraintCodec3d)
            .chain(self.codecs.iter().map(Box::as_ref))
    }
    /// Registers a codec, rejecting duplicate identifier and schema pairs.
    pub fn register<T: UserConstraintCodec3d + 'static>(&mut self, codec: T) -> Res {
        if self.codecs().any(|x| {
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
#[cfg(feature = "articulation")]
#[derive(Default)]
struct SupportLinks {
    reported: Vec<ArticulationLinkId>,
    resolved: Vec<(usize, ArticulationLinkId)>,
}
struct Block {
    #[cfg(feature = "articulation")]
    links: SupportLinks,
    id: UserConstraintId,
    ordinal: u32,
    object: Box<dyn Erased>,
    rows: Vec<ConstraintRow>,
    candidate: Vec<ConstraintRow>,
    before: Vec<f32>,
    count: usize,
    live: Vec<BodyId>,
    sleeping_passive: Vec<BodyId>,
    supports: Vec<BodyId>,
    prev_supports: Vec<BodyId>,
    passive_supports: Vec<BodyId>,
    prev_passive_supports: Vec<BodyId>,
    owners: Vec<SolverOwner>,
    ends: Vec<Endpoint>,
    steps: u32,
    iters: u32,
    h: f32,
}
impl Block {
    fn reset_supports(&mut self) {
        self.live.clear();
        self.sleeping_passive.clear();
        self.supports.clear();
        self.prev_supports.clear();
        self.passive_supports.clear();
        self.prev_passive_supports.clear();
    }
    fn solver_members(&self) -> impl Iterator<Item = BodyId> + Clone + '_ {
        self.object
            .bodies()
            .iter()
            .chain(&self.supports)
            .chain(&self.passive_supports)
            .copied()
    }
    fn tracks_support(&self, id: BodyId) -> bool {
        self.supports.contains(&id)
            || self.prev_supports.contains(&id)
            || self.passive_supports.contains(&id)
            || self.prev_passive_supports.contains(&id)
    }
}
impl Clone for Block {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            ordinal: self.ordinal,
            object: self.object.duplicate(),
            rows: self.rows.clone(),
            candidate: vec![ConstraintRow::default(); self.count],
            before: vec![0.; self.count],
            count: self.count,
            live: Vec::new(),
            sleeping_passive: Vec::new(),
            supports: Vec::new(),
            prev_supports: Vec::new(),
            passive_supports: Vec::new(),
            prev_passive_supports: Vec::new(),
            #[cfg(feature = "articulation")]
            links: Default::default(),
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
        self.rows.clone_from(&b.rows);
        self.candidate.resize(b.count, ConstraintRow::default());
        self.before.resize(b.count, 0.);
        self.count = b.count;
        self.reset_supports();
        b.object.copy_into(&mut self.object);
    }
}
#[derive(Default)]
pub(super) struct Custom {
    pub(super) owner: Option<Arc<baryx_core::ConstraintOwner>>,
    next: u64,
    blocks: Vec<Block>,
    spare: Vec<Block>,
    order: Vec<(bool, u32, u64, usize)>,
}
impl Custom {
    fn index(&self, id: UserConstraintId) -> Res<usize> {
        self.blocks
            .binary_search_by_key(&id.raw(), |b| b.id.raw())
            .ok()
            .filter(|&i| self.blocks[i].id == id)
            .ok_or(BAD)
    }
    pub(super) fn adopt_handles(&mut self) {
        for block in &mut self.blocks {
            self.owner.get_or_insert_default().adopt(&mut block.id);
        }
    }

    pub(super) fn shift_cables(&mut self, delta: DVec3) -> Res {
        for block in &mut self.blocks {
            if let Some(c) = block.object.any().downcast_mut::<cable::CableConstraint>() {
                c.shift(delta)?;
            }
        }
        Ok(())
    }
    pub fn bytes(&self) -> usize {
        self.blocks.len() * size_of::<Block>()
            + self
                .blocks
                .iter()
                .map(|b| {
                    ::core::mem::size_of_val(b.object.as_ref())
                        + b.rows.len() * size_of::<ConstraintRow>()
                })
                .sum::<usize>()
    }
    pub fn copy_to(&self, d: &mut Self) {
        d.next = self.next;
        // Prefer the smallest compatible buffer, even when the larger buffer
        // is already at this index. Later rows may need its full capacity.
        for (i, src) in self.blocks.iter().enumerate() {
            let ty = src.object.as_any().type_id();
            if d.blocks.get(i).is_some_and(|x| {
                x.object.as_any().type_id() == ty && x.rows.capacity() == src.count
            }) {
                d.blocks[i].clone_from(src);
                continue;
            }
            let candidate = d.blocks[i..]
                .iter()
                .enumerate()
                .map(|(j, x)| (false, i + j, x))
                .chain(d.spare.iter().enumerate().map(|(j, x)| (true, j, x)))
                .filter(|(_, _, x)| {
                    x.object.as_any().type_id() == ty && x.rows.capacity() >= src.count
                })
                .min_by_key(|(_, _, x)| x.rows.capacity())
                .map(|(spare, j, _)| (spare, j));
            match candidate {
                Some((false, j)) => d.blocks.swap(i, j),
                Some((true, j)) if i < d.blocks.len() => {
                    ::core::mem::swap(&mut d.blocks[i], &mut d.spare[j])
                }
                Some((true, j)) => d.blocks.push(d.spare.swap_remove(j)),
                None => {
                    d.blocks.insert(i, src.clone());
                    continue;
                }
            }
            d.blocks[i].clone_from(src);
        }
        d.spare.extend(d.blocks.drain(self.blocks.len()..));
        // Prewarm space for deletion of all currently active blocks.
        d.spare.reserve(d.blocks.len());
        d.order.clear();
    }
    pub fn hash(&self, h: &mut CanonicalHasher) -> Res {
        h.push_u64(self.next);
        h.push_u64(self.blocks.len() as u64);
        for b in &self.blocks {
            h.push_u64(b.id.raw());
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
    // Collect deduplicated live dynamic transient support bodies per block before island linking.
    // Returns true if any block's active support set changed (signaling island relink).
    pub fn refresh_supports(
        &mut self,
        slots: &PagedCowVec<BodySlot, 256>,
        body_ids: &IdPool,
        #[cfg(feature = "articulation")] trees: &Trees<impl WorldPos3>,
        g: &mut PersistentIslandGraph,
    ) -> bool {
        let lookup = |id: BodyId| -> Option<BodySlot> {
            body_ids
                .is_valid(id.index, id.generation)
                .then(|| slots.get(id.index as usize).copied())
                .flatten()
        };
        let mut changed = false;
        for b in &mut self.blocks {
            ::core::mem::swap(&mut b.prev_supports, &mut b.supports);
            b.supports.clear();
            ::core::mem::swap(&mut b.prev_passive_supports, &mut b.passive_supports);
            b.passive_supports.clear();
            #[cfg(feature = "articulation")]
            {
                // A disabled chassis skips solving, but its cached support IDs
                // must still track tree quarantine and destruction.
                let links = &mut b.links;
                links.resolved.clear();
                links.reported.clear();
                b.object.articulation_support_links(&mut links.reported);
                links.reported.sort_unstable();
                links.reported.dedup();
            }
            let permanent = b.object.bodies();
            if permanent
                .iter()
                .any(|&id| lookup(id).is_some_and(|slot| slot.set_index == SET_DISABLED))
            {
                if !b.prev_supports.is_empty() || !b.prev_passive_supports.is_empty() {
                    Self::unlink_block(b, g);
                    changed = true;
                }
                continue;
            }
            #[cfg(feature = "articulation")]
            {
                let links = &mut b.links;
                links.resolved.extend(
                    links
                        .reported
                        .iter()
                        .filter_map(|&id| Some((trees.live_link(id).ok()?, id))),
                );
            }
            b.object.dynamic_support_bodies(&mut b.supports);
            b.object
                .passive_dynamic_support_bodies(&mut b.passive_supports);
            let eligible = |id: BodyId| {
                !permanent.contains(&id)
                    && lookup(id).is_some_and(|slot| {
                        slot.set_index != SET_DISABLED && slot.body_type() == BodyType::Dynamic
                    })
            };
            b.supports.retain(|&id| eligible(id));
            b.passive_supports
                .retain(|&id| eligible(id) && !b.supports.contains(&id));
            for supports in [&mut b.supports, &mut b.passive_supports] {
                supports.sort_unstable_by_key(|id| id.raw());
                supports.dedup();
            }
            if b.supports != b.prev_supports || b.passive_supports != b.prev_passive_supports {
                Self::unlink_block(b, g);
                changed = true;
            }
        }
        changed
    }
    pub(super) fn solver_bodies(&self) -> impl Iterator<Item = BodyId> + '_ {
        self.blocks.iter().flat_map(Block::solver_members)
    }
    pub(super) fn slab_supports<'a, P>(
        &'a self,
        slab: &'a SleepingIslandSlab3d<P>,
    ) -> impl Iterator<Item = BodyId> + 'a {
        self.blocks
            .iter()
            .filter(move |block| {
                block
                    .object
                    .bodies()
                    .iter()
                    .chain(&block.supports)
                    .any(|id| slab.bodies.iter().any(|b| b.id == *id))
            })
            .flat_map(|block| block.object.bodies().iter().chain(&block.supports).copied())
    }
    pub(super) fn has_active<P: WorldPos3>(&self, s: &State<P>) -> bool {
        self.blocks.iter().any(|b| {
            let mut active = false;
            for &id in b.object.bodies() {
                let Ok(slot) = s.slot(id) else { return true };
                if slot.set_index == SET_DISABLED {
                    return false;
                }
                active |= slot.body_type() == BodyType::Dynamic && slot.set_index == SET_AWAKE;
            }
            active
        })
    }
    pub(super) fn has_prepared_rows(&self) -> bool {
        !self.blocks.is_empty() && !self.order.is_empty()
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
            let active = b.solver_members().filter(move |&id| {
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
    /// Active (wake-propagating) dynamic edges, excluding passive-only supports.
    pub fn active_edges<'a, P: WorldPos3>(
        &'a self,
        s: &'a State<P>,
    ) -> impl Iterator<Item = (u32, u32)> + 'a {
        self.blocks.iter().flat_map(move |b| {
            let ids = b.object.bodies();
            let enabled = ids
                .iter()
                .all(|&id| s.slot(id).is_ok_and(|slot| slot.set_index != SET_DISABLED));
            let active = ids.iter().chain(&b.supports).copied().filter(move |&id| {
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
    pub fn has_passive_supports(&self) -> bool {
        self.blocks.iter().any(|b| !b.passive_supports.is_empty())
    }
    pub fn root_has_passive_support(&self, root: u32, g: &PersistentIslandGraph) -> bool {
        self.blocks.iter().any(|b| {
            !b.passive_supports.is_empty()
                && b.passive_supports
                    .iter()
                    .any(|id| g.island_of(id.index) == Some(root))
        })
    }
    pub fn kinematic_edges<'a, P: WorldPos3>(
        &'a self,
        s: &'a State<P>,
    ) -> impl Iterator<Item = [BodyId; 2]> + 'a {
        self.blocks.iter().flat_map(move |block| {
            let members = block.object.bodies();
            let enabled = members
                .iter()
                .all(|&id| s.slot(id).is_ok_and(|slot| slot.set_index != SET_DISABLED));
            let active = block.solver_members().filter(move |&id| {
                enabled && s.slot(id).is_ok_and(|slot| slot.set_index == SET_AWAKE)
            });
            active.clone().zip(active.skip(1)).map(|(a, b)| [a, b])
        })
    }
    pub fn sleep_preventing_bodies(&self) -> impl Iterator<Item = BodyId> + '_ {
        self.blocks
            .iter()
            .filter(|b| b.object.prevents_sleep())
            .flat_map(|b| b.object.bodies().iter().chain(b.supports.iter()).copied())
    }
    fn unlink_block(block: &Block, g: &mut PersistentIslandGraph) {
        for id in block
            .solver_members()
            .chain(block.prev_supports.iter().copied())
            .chain(block.prev_passive_supports.iter().copied())
        {
            if let Some(island) = g.island_of(id.index) {
                g.mark_edge_removed(island);
            }
        }
    }
    pub fn participant_changed(&self, id: BodyId, g: &mut PersistentIslandGraph) -> bool {
        let mut changed = false;
        for block in &self.blocks {
            if block.object.bodies().contains(&id) || block.tracks_support(id) {
                Self::unlink_block(block, g);
                changed = true;
            }
        }
        changed
    }
    fn retire(&mut self, i: usize, g: &mut PersistentIslandGraph) {
        self.order.clear();
        Self::unlink_block(&self.blocks[i], g);
        let mut old = self.blocks.remove(i);
        old.reset_supports();
        old.object.on_removed();
        self.spare.push(old);
    }
    pub fn remove_body(&mut self, id: BodyId, g: &mut PersistentIslandGraph) {
        for i in (0..self.blocks.len()).rev() {
            if self.blocks[i].object.bodies().contains(&id) {
                self.retire(i, g);
            } else if self.blocks[i].tracks_support(id) {
                // Transient support deletion must NOT destroy the constraint (CPR-P1-13).
                Self::unlink_block(&self.blocks[i], g);
                let block = &mut self.blocks[i];
                block.supports.retain(|&s| s != id);
                block.prev_supports.retain(|&s| s != id);
                block.passive_supports.retain(|&s| s != id);
                block.prev_passive_supports.retain(|&s| s != id);
                block.live.retain(|&s| s != id);
                block.sleeping_passive.retain(|&s| s != id);
            }
        }
    }
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
    pub fn requires_step_journal(&self) -> bool {
        self.blocks
            .iter()
            .any(|block| !block.object.quarantine_on_solver_error())
    }
    #[cfg(feature = "articulation")]
    pub(super) fn active_trees(&self, step: u32) -> impl Iterator<Item = (usize, bool)> + '_ {
        self.order
            .iter()
            .map(|x| &self.blocks[x.3])
            .filter(move |b| step < b.steps)
            .flat_map(|b| {
                b.links
                    .resolved
                    .iter()
                    .map(|&(tree, _)| (tree, b.object.prevents_sleep()))
            })
    }
    // Propagate the maximum substep count across transient supports together
    // with contact and kinematic edges. Rigid members already share an island.
    #[cfg(feature = "articulation")]
    pub(super) fn sync_link_budgets(
        &self,
        trees: &mut Trees<impl WorldPos3>,
        cfg: SolverConfig,
        g: &mut PersistentIslandGraph,
    ) -> bool {
        let mut changed = false;
        for b in &self.blocks {
            if b.links.resolved.is_empty() {
                continue;
            }
            let roots = || {
                b.object
                    .bodies()
                    .iter()
                    .chain(&b.supports)
                    .map(|id| id.index)
            };
            let mut steps = b
                .links
                .resolved
                .iter()
                .map(|&(i, _)| trees.support_steps(i))
                .max()
                .unwrap_or(0);
            if steps == 0 {
                continue;
            }
            for index in roots() {
                if let Some((_, _, extra, _)) = g.island_of(index).and_then(|r| g.state(r)) {
                    steps = steps.max(cfg.substeps + extra);
                }
            }
            for &(i, _) in &b.links.resolved {
                if trees.support_awake(i) {
                    changed |= trees.raise_support_steps(i, steps);
                }
            }
            for index in roots() {
                if let Some(root) = g.island_of(index)
                    && let Some((awake, time, extra, iters)) = g.state(root)
                    && cfg.substeps + extra < steps
                {
                    g.set_state(root, awake, time, steps - cfg.substeps, iters);
                    changed = true;
                }
            }
        }
        changed
    }
    pub fn prepare<P: WorldPos3>(
        &mut self,
        s: &mut State<P>,
        graph: &mut ConstraintGraph,
        g: &PersistentIslandGraph,
        kinematics: &[(u32, u32)],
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
            let mut any_sleeping = false;
            let mut steps = s.config.extra_substeps;
            let mut iters = s.config.extra_solver_iterations;
            for &body in b.object.bodies() {
                let slot = s.slot(body)?;
                if slot.body_type() == BodyType::Dynamic {
                    if slot.set_index >= FIRST_SLEEPING_SET {
                        any_sleeping = true;
                        continue;
                    }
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
                if let Some(i) = solver::kinematic_index(&s.slots, body.index) {
                    steps = steps.max(kinematics[i].0);
                    iters = iters.max(kinematics[i].1);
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
            // Permanent dynamic members share an island and must not be split awake/asleep.
            check(!any_sleeping)?;
            // Append live, awake transient dynamic support bodies cleanly without failing
            // if a support was destroyed, disabled, or sleeping.
            let first_support = b.ends.len();
            for &support in b.supports.iter().chain(&b.passive_supports) {
                let Ok(slot) = s.slot(support) else {
                    continue;
                };
                if slot.set_index != SET_AWAKE || slot.body_type() != BodyType::Dynamic {
                    continue;
                }
                let owner = SolverOwner::Rigid(slot.local_index);
                if !b.owners.contains(&owner) {
                    b.owners.push(owner);
                }
                if let Some((_, _, x, y)) = g.island_of(support.index).and_then(|i| g.state(i)) {
                    steps = steps.max(x);
                    iters = iters.max(y);
                }
                b.ends.push(Endpoint {
                    body: support,
                    slot,
                    rigid: s.sim(slot).rigid(slot.locked_axes().0),
                });
            }
            // The two sets are individually sorted. Keep the combined solver
            // order independent of which constraint woke each body.
            let supports = &mut b.ends[first_support..];
            if !b.supports.is_empty() && !b.passive_supports.is_empty() {
                supports.sort_unstable_by_key(|end| end.body.raw());
            }
            b.live.clear();
            b.live.extend(supports.iter().map(|end| end.body));
            b.sleeping_passive.clear();
            for &support in &b.passive_supports {
                if let Ok(slot) = s.slot(support)
                    && slot.set_index != SET_AWAKE
                    && slot.set_index != SET_DISABLED
                    && slot.body_type() == BodyType::Dynamic
                {
                    b.sleeping_passive.push(support);
                }
            }
            #[cfg(feature = "articulation")]
            {
                b.links.resolved.retain(|&(i, _)| s.trees.support_awake(i));
                b.links.reported.clear();
                b.links
                    .reported
                    .extend(b.links.resolved.iter().map(|&(_, id)| id));
                b.object.sync_live_articulation_supports(&b.links.reported);
                for &(i, link) in &b.links.resolved {
                    let owner = link.0.solver_owner();
                    if !b.owners.contains(&owner) {
                        b.owners.push(owner);
                    }
                    steps = steps.max(s.trees.support_steps(i) - s.config.substeps);
                }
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
                .push((b.owners.len() == 1, b.ordinal, b.id.raw(), index));
        }
        self.order.sort_unstable();
        for &(_, _, _, index) in &self.order {
            let b = &mut self.blocks[index];
            if !s.config.enable_warm_starting {
                b.clear();
            }
            b.candidate.resize(b.count, ConstraintRow::default());
            b.candidate[..b.count].copy_from_slice(&b.rows[..b.count]);
            b.object.prepare_step(
                &mut ConstraintStageContext::new(
                    s.tick,
                    0,
                    b.h,
                    b.ordinal,
                    false,
                    &mut b.candidate[..b.count],
                )
                .with_live_supports(&b.live)
                .with_sleeping_supports(&b.sleeping_passive),
            );
            if let Err(error) = validate(&b.candidate[..b.count]) {
                b.handle_solver_error(error, &mut s.sets.awake_set.states)?;
                continue;
            }
            b.rows[..b.count].copy_from_slice(&b.candidate[..b.count]);
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn run<P: WorldPos3>(
        &mut self,
        #[cfg(feature = "articulation")] trees: &mut Trees<P>,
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
            let count = b.count;
            b.candidate.resize(count, ConstraintRow::default());
            b.candidate[..count].copy_from_slice(&b.rows[..count]);
            #[cfg(feature = "articulation")]
            if !b.links.resolved.is_empty() {
                if b.links
                    .resolved
                    .iter()
                    .any(|&(tree, _)| !trees.support_awake(tree))
                {
                    b.clear();
                    continue;
                }
                if matches!(phase, Stage::Warm) {
                    for e in &b.ends {
                        if e.slot.body_type() == BodyType::Dynamic {
                            trees.checkpoint_support_body(
                                &b.links.resolved,
                                e.slot.local_index as usize,
                                states,
                            );
                        }
                    }
                }
                if !matches!(phase, Stage::Store) {
                    trees.checkpoint_supports(&b.links.resolved);
                }
            }
            let result = (|| {
                let apply_bias = matches!(phase, Stage::Push);
                match phase {
                    Stage::Warm => {
                        b.object.prepare_substep(
                            &mut ConstraintStageContext::new(
                                tick,
                                step,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live)
                            .with_sleeping_supports(&b.sleeping_passive),
                        );
                        validate(&b.candidate[..count])?;
                        #[cfg(feature = "articulation")]
                        b.report_support_velocities(trees)?;
                        if !warm {
                            b.rows[..count].copy_from_slice(&b.candidate[..count]);
                            b.clear();
                            return Ok(false);
                        }
                        b.object.warm_start(
                            &mut ConstraintStageContext::new(
                                tick,
                                step,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live)
                            .with_sleeping_supports(&b.sleeping_passive),
                        );
                        validate(&b.candidate[..count])?;
                        for i in 0..count {
                            let imp = b.candidate[i].impulse;
                            b.scatter(
                                i,
                                imp,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                        }
                    }
                    Stage::Push | Stage::Relax if b.object.sequential_rows() => {
                        b.before.resize(count, 0.);
                        for i in 0..count {
                            let velocity = b.velocity(
                                i,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                            for j in 0..count {
                                b.before[j] = b.candidate[j].impulse;
                            }
                            b.object.solve_row(
                                i,
                                velocity,
                                &mut ConstraintStageContext::new(
                                    tick,
                                    step,
                                    b.h,
                                    b.ordinal,
                                    apply_bias,
                                    &mut b.candidate[..count],
                                )
                                .with_live_supports(&b.live)
                                .with_sleeping_supports(&b.sleeping_passive),
                            );
                            validate(&b.candidate[..count])?;
                            check(
                                (0..count).all(|j| j == i || b.candidate[j].impulse == b.before[j]),
                            )?;
                            let delta = b.candidate[i].impulse - b.before[i];
                            b.scatter(
                                i,
                                delta,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                        }
                    }
                    Stage::Push | Stage::Relax => {
                        for i in 0..count {
                            let v = b.velocity(
                                i,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                            b.object.row_velocity(i, v);
                        }
                        b.object.solve_rows(
                            &mut ConstraintStageContext::new(
                                tick,
                                step,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live)
                            .with_sleeping_supports(&b.sleeping_passive),
                        );
                        validate(&b.candidate[..count])?;
                        for i in 0..count {
                            let delta = b.candidate[i].impulse - b.rows[i].impulse;
                            b.scatter(
                                i,
                                delta,
                                #[cfg(feature = "articulation")]
                                trees,
                            )?;
                        }
                    }
                    Stage::Store => {
                        #[cfg(feature = "articulation")]
                        b.report_support_velocities(trees)?;
                        b.object.store_impulses(
                            &ConstraintStageContext::new(
                                tick,
                                step,
                                b.h,
                                b.ordinal,
                                apply_bias,
                                &mut b.candidate[..count],
                            )
                            .with_live_supports(&b.live)
                            .with_sleeping_supports(&b.sleeping_passive),
                        );
                        validate(&b.candidate[..count])?;
                        return Ok(false);
                    }
                }
                Ok(true)
            })();
            match result {
                Ok(true) => (),
                Ok(false) => continue,
                Err(error) => {
                    #[cfg(feature = "articulation")]
                    if !b.links.resolved.is_empty() && !matches!(phase, Stage::Store) {
                        trees.restore_supports();
                    }
                    b.handle_solver_error(error, states)?;
                    continue;
                }
            }
            b.rows[..count].copy_from_slice(&b.candidate[..count]);
            for e in &b.ends {
                if e.slot.body_type() == BodyType::Dynamic {
                    states[e.slot.local_index as usize] = e.rigid.state;
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "articulation")]
    pub fn sync_live_articulation_supports<P: WorldPos3>(&mut self, trees: &Trees<P>) {
        for b in &mut self.blocks {
            let count = b.links.reported.len();
            b.links.reported.retain(|&id| trees.live_link(id).is_ok());
            if b.links.reported.len() != count {
                b.links
                    .resolved
                    .retain(|&(tree, _)| trees.support_live(tree));
                b.object.sync_live_articulation_supports(&b.links.reported);
                b.clear();
            }
        }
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
    fn handle_solver_error(&mut self, error: PhysicsError, states: &mut [BodyState3d]) -> Res {
        if !self.object.quarantine_on_solver_error() {
            return Err(error);
        }
        self.rows.fill(ConstraintRow::default());
        self.candidate.fill(ConstraintRow::default());
        for end in &self.ends {
            if end.slot.body_type() == BodyType::Dynamic && end.slot.set_index == SET_AWAKE {
                states[end.slot.local_index as usize] = BodyState3d {
                    flags: 1,
                    ..Default::default()
                };
            }
        }
        Ok(())
    }
    fn clear(&mut self) {
        for row in &mut self.rows {
            row.impulse = 0.;
        }
    }
    #[cfg(feature = "articulation")]
    fn report_support_velocities(&mut self, trees: &Trees<impl WorldPos3>) -> Res {
        if !self.links.resolved.is_empty() {
            for i in 0..self.count {
                let v = self.velocity(i, trees)?;
                self.object.row_velocity(i, v);
            }
        }
        Ok(())
    }
    fn velocity(
        &self,
        i: usize,
        #[cfg(feature = "articulation")] trees: &Trees<impl WorldPos3>,
    ) -> Res<f32> {
        let mut v = 0.;
        for e in &self.ends {
            if e.slot.set_index == SET_AWAKE {
                let (j, k) = self.object.jacobian(i, e.body);
                v += j.dot(e.rigid.state.lin_vel) + k.dot(e.rigid.state.ang_vel);
            }
        }
        #[cfg(feature = "articulation")]
        for &(tree, link) in &self.links.resolved {
            let (j, k) = self.object.link_jacobian(i, link);
            let velocity = trees.support_velocity(tree, link.1)?;
            v += j.dot(velocity.linear) + k.dot(velocity.angular);
        }
        finite(v.is_finite())?;
        Ok(v)
    }
    fn scatter(
        &mut self,
        i: usize,
        impulse: f32,
        #[cfg(feature = "articulation")] trees: &mut Trees<impl WorldPos3>,
    ) -> Res {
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
        #[cfg(feature = "articulation")]
        for &(tree, link) in &self.links.resolved {
            let (j, k) = self.object.link_jacobian(i, link);
            trees.scatter_support(tree, link.1, j * impulse, k * impulse)?;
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
    // Refresh transient dynamic support bodies for custom blocks and wake coupled islands
    // BEFORE rigid broadphase/narrowphase runs.
    pub(in crate::world) fn wake_custom_supports(&mut self) -> Res {
        if self.s.custom.is_empty() {
            return Ok(());
        }
        // A teleported support can release a cable without changing its endpoints.
        // Resample on wake so its cached path length reflects the new pose.
        if !self.s.pending_moves.is_empty() {
            for i in 0..self.s.custom.blocks.len() {
                let block = &self.s.custom.blocks[i];
                if block.object.as_any().is::<cable::CableConstraint>()
                    && block.object.bodies().iter().any(|id| {
                        self.s
                            .pending_moves
                            .binary_search_by_key(id, |m| m.body_id)
                            .is_ok_and(|k| self.s.pending_moves[k].woke_up)
                    })
                    && let Some(handle) = self.cable_handle(block.id.raw())
                {
                    handle.sync_geometry(self)?;
                }
            }
        }
        if self.s.custom.refresh_supports(
            &self.s.slots,
            &self.s.ids.body,
            #[cfg(feature = "articulation")]
            &self.s.trees,
            &mut self.islands,
        ) {
            self.broad.relink = true;
        }
        self.close_support_wakes()
    }

    // A contact or tree may wake another block after the initial support query.
    pub(super) fn close_support_wakes(&mut self) -> Res {
        if self.s.custom.is_empty() {
            return Ok(());
        }
        loop {
            self.broad.wakes.clear();
            for b in &self.s.custom.blocks {
                let members = b.object.bodies().iter().chain(&b.supports).copied();
                let active = members.clone().any(|id| {
                    self.s.slot(id).is_ok_and(|s| {
                        if s.set_index != SET_AWAKE {
                            return false;
                        }
                        if s.body_type() == BodyType::Dynamic {
                            return true;
                        }
                        let state = self.s.state(s);
                        self.s.sim(s).target.is_some()
                            || state.lin_vel != Vec3::ZERO
                            || state.ang_vel != Vec3::ZERO
                    })
                });
                #[cfg(feature = "articulation")]
                let active = active
                    || (!b.links.resolved.is_empty()
                        && (b.object.prevents_sleep()
                            || b.links
                                .resolved
                                .iter()
                                .any(|&(i, _)| self.s.trees.support_awake(i))));
                if active {
                    #[cfg(feature = "articulation")]
                    for &(tree, link) in &b.links.resolved {
                        if self.is_articulation_sleeping(link.0) == Some(true) {
                            self.broad.wakes.trees.push(tree);
                        }
                    }
                    self.broad.wakes.bodies.extend(members.filter(|&id| {
                        self.s
                            .slot(id)
                            .is_ok_and(|s| s.set_index >= FIRST_SLEEPING_SET)
                    }));
                }
            }
            let empty = self.broad.wakes.bodies.is_empty();
            #[cfg(feature = "articulation")]
            let empty = empty && self.broad.wakes.trees.is_empty();
            if empty {
                break;
            }
            self.preflight_wakes()?;
            self.commit_wakes()?;
            self.broad.relink = true;
        }
        Ok(())
    }
    /// Number of active world-owned constraint blocks.
    pub fn custom_constraint_count(&self) -> usize {
        self.s.custom.blocks.len()
    }
    /// Register a rollback-cloneable K-body block. At least one endpoint must be dynamic.
    pub fn register_user_constraint<T: UserConstraint3d + Clone + 'static>(
        &mut self,
        object: T,
    ) -> Res<UserConstraintId> {
        let count = object.row_count();
        check((1..=MAX_USER_CONSTRAINT_ROWS_3D).contains(&count))?;
        let bodies = object.bodies();
        let mut dynamic = false;
        for (i, &id) in bodies.iter().enumerate() {
            check(!bodies[..i].contains(&id))?;
            dynamic |= self.s.slot(id)?.body_type() == BodyType::Dynamic;
        }
        check(dynamic)?;
        let spare = self
            .s
            .custom
            .spare
            .iter()
            .enumerate()
            .filter(|(_, x)| x.object.as_any().is::<T>() && x.rows.capacity() >= count)
            .min_by_key(|(_, x)| x.rows.capacity())
            .map(|(i, _)| i);
        let mut owners = spare
            .map(|i| ::core::mem::take(&mut self.s.custom.spare[i].owners))
            .unwrap_or_default();
        owners.clear();
        if bodies
            .iter()
            .all(|&id| self.s.slot(id).is_ok_and(|x| x.set_index != SET_DISABLED))
        {
            dependencies(&object, &self.s, &mut owners)?;
        }
        let id = self
            .s
            .custom
            .owner
            .get_or_insert_default()
            .bind(self.s.custom.next);
        let next = id
            .raw()
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        self.broad.wakes.clear();
        for &id in bodies {
            self.collect_body_and_dependents(id);
        }
        self.preflight_wakes()?;
        self.commit_wakes()?;
        self.s.custom.next = next;
        if let Some(i) = spare {
            let mut block = self.s.custom.spare.swap_remove(i);
            block.id = id;
            block.ordinal = object.block_order();
            *block.object.any().downcast_mut::<T>().ok_or(BAD)? = object;
            block.count = count;
            block.rows.clear();
            block.rows.resize(count, ConstraintRow::default());
            block.before.resize(count, 0.);
            block.candidate.resize(count, ConstraintRow::default());
            block.reset_supports();
            block.owners = owners;
            block.ends.clear();
            self.s.custom.blocks.push(block);
        } else {
            self.s.custom.blocks.push(Block {
                id,
                ordinal: object.block_order(),
                object: Box::new(object),
                rows: vec![ConstraintRow::default(); count],
                candidate: vec![ConstraintRow::default(); count],
                before: vec![0.; count],
                count,
                live: Vec::new(),
                sleeping_passive: Vec::new(),
                supports: Vec::new(),
                prev_supports: Vec::new(),
                passive_supports: Vec::new(),
                prev_passive_supports: Vec::new(),
                #[cfg(feature = "articulation")]
                links: Default::default(),
                ends: Vec::new(),
                owners,
                steps: 0,
                iters: 0,
                h: 0.,
            });
            self.s.custom.spare.reserve(self.s.custom.blocks.len());
        }
        self.broad.relink = true;
        Ok(id)
    }
    /// Resolve a timeline ordinal to a fresh local binding after import.
    pub fn constraint_handle(&self, ordinal: u64) -> Option<UserConstraintId> {
        let blocks = &self.s.custom.blocks;
        blocks
            .binary_search_by_key(&ordinal, |b| b.id.raw())
            .ok()
            .map(|i| blocks[i].id)
    }
    /// Borrow a registered constraint by concrete type.
    pub fn user_constraint<T: 'static>(&self, id: UserConstraintId) -> Option<&T> {
        let custom = &self.s.custom;
        custom.blocks[custom.index(id).ok()?]
            .object
            .as_any()
            .downcast_ref()
    }
    /// Edit constraint parameters while preserving its endpoints and row count.
    pub fn user_constraint_mut<T: 'static>(&mut self, id: UserConstraintId) -> Option<&mut T> {
        self.edit_registered(id).ok()
    }
    pub(super) fn edit_registered<T: 'static>(&mut self, id: UserConstraintId) -> Res<&mut T> {
        let i = self.s.custom.index(id)?;
        if !self.s.custom.blocks[i].object.as_any().is::<T>() {
            return Err(BAD);
        }
        self.wake_constraint(i)?;
        self.s.custom.blocks[i]
            .object
            .any()
            .downcast_mut()
            .ok_or(BAD)
    }
    pub(super) fn registered_mut<T: 'static>(&mut self, id: UserConstraintId) -> Res<&mut T> {
        let i = self.s.custom.index(id)?;
        self.s.custom.blocks[i]
            .object
            .any()
            .downcast_mut()
            .ok_or(BAD)
    }
    /// Release the block and retire its island edges.
    pub fn remove_user_constraint(&mut self, id: UserConstraintId) -> Res {
        let i = self.s.custom.index(id)?;
        self.wake_constraint(i)?;
        self.s.custom.retire(i, &mut self.islands);
        self.broad.relink = true;
        self.solver.invalidate_plan();
        Ok(())
    }
    fn wake_constraint(&mut self, i: usize) -> Res {
        let block = &self.s.custom.blocks[i];
        self.broad.wakes.clear();
        self.broad.wakes.bodies.extend(
            block
                .object
                .bodies()
                .iter()
                .chain(&block.supports)
                .copied()
                .filter(|&body| {
                    self.s
                        .slot(body)
                        .is_ok_and(|slot| slot.set_index >= FIRST_SLEEPING_SET)
                }),
        );
        self.preflight_wakes()?;
        self.commit_wakes()
    }
}
