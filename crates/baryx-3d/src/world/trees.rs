//! Reduced-coordinate dynamics and scalar external contact blocks (ADR-0013).
use super::*;
use crate::articulation::ArticulationSweep;
#[path = "binary/articulation.rs"]
mod wire;
/// Generational tree handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArticulationId(u32, u32);
impl ArticulationId {
    /// Shared conflict domain for every link in this tree.
    pub fn solver_owner(self) -> SolverOwner {
        SolverOwner::Articulation(self.0)
    }
    /// Packs `(index, generation)` into a canonical 64-bit identifier.
    pub const fn raw(self) -> u64 {
        ((self.0 as u64) << 32) | (self.1 as u64)
    }
}
/// Link handle. Dense link indices are immutable for the lifetime of their tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArticulationLinkId(pub(super) ArticulationId, pub(super) usize);
impl ArticulationLinkId {
    /// Tree owning this link.
    pub fn articulation(self) -> ArticulationId {
        self.0
    }
    /// Dense index within the owning tree.
    pub fn link_index(self) -> usize {
        self.1
    }
    pub(super) fn hash(self, h: &mut CanonicalHasher) {
        h.push_u32(self.0.0);
        h.push_u32(self.0.1);
        h.push_u64(self.1 as u64);
    }
}
// Rigid handles always have odd generations. Even generations are reserved
// here for callback identity only and never resolve through the rigid pools.
impl ArticulationId {
    pub(super) fn body(self) -> BodyId {
        BodyId::from_raw(self.0, !self.1)
    }
}
#[derive(Clone)]
struct Collider {
    id: ShapeId,
    link: usize,
    desc: ShapeDesc3d,
}
#[derive(Clone, Copy)]
pub(super) struct Policy<'a> {
    pub filter: &'a dyn PureParallelContactFilter,
    pub hooks: Option<&'a dyn PhysicsHooks3d>,
    pub combiners: hooks::MaterialCombiners,
    pub pairs: usize,
}

#[derive(Default)]
pub(super) struct EmptyTopology {
    links: crate::articulation::EmptyLinks,
    shapes: Arc<Vec<Collider>>,
}

struct Entry<P> {
    id: ArticulationId,
    origin: P,
    tree: ArticulationTree,
    shapes: Arc<Vec<Collider>>,
    sleep_time: f32,
    sleeping: bool,
    cached_aabb: Aabb3,
    supported: bool,
    quarantined: bool,
    steps: u32,
    h: f32,
}
impl<P: WorldPos3> Entry<P> {
    fn wake(&mut self) {
        self.sleeping = false;
        self.sleep_time = 0.;
    }
    fn com_arm(&self, link: usize, offset: Vec3) -> Res<(usize, DVec3)> {
        finite(offset.is_finite())?;
        let pose = self.tree.link_world_pose(link)?;
        Ok((
            link,
            DVec3::from(pose.q.rotate(self.tree.links[link].com)).offset(offset),
        ))
    }
    fn world_arm(&self, link: usize, point: P) -> Res<(usize, DVec3)> {
        finite(valid_pos(point))?;
        let pivot = self.tree.link_world_pose(link)?.p;
        let arm = compensated_offset_3d(point.to_dvec3(), -pivot, self.origin.to_dvec3());
        finite(arm.is_finite())?;
        Ok((link, arm))
    }
    fn collider_bounds(&self, collider: &Collider, pad: f32) -> Res<Aabb3> {
        Self::bounds(
            &self.tree,
            ::core::slice::from_ref(collider),
            self.origin,
            pad,
        )
    }
    fn refresh_aabb(&mut self, pad: f32) -> Res {
        self.cached_aabb = Self::bounds(&self.tree, &self.shapes, self.origin, pad)?;
        Ok(())
    }
    fn bounds(tree: &ArticulationTree, shapes: &[Collider], origin: P, pad: f32) -> Res<Aabb3> {
        let expand = Vec3::splat(pad);
        let mut total = Aabb3::EMPTY;
        for c in shapes {
            if c.desc.shape.is_empty() {
                continue;
            }
            let frame = tree.link_world_pose(c.link)?;
            let local = c.desc.local_transform;
            let center = compensated_offset2_3d(
                origin.to_dvec3(),
                frame.p,
                frame.q.rotate(local.p),
                DVec3::ZERO,
            );
            let b = c.desc.shape.compute_aabb(Transform3 {
                p: Vec3::ZERO,
                q: frame.q * local.q,
            });
            let bounds = Aabb3::from_f64_offset(Aabb3::new(b.min - expand, b.max + expand), center);
            finite(bounds.min.is_finite() && bounds.max.is_finite())?;
            total = total.union(bounds);
        }
        Ok(total)
    }
}
impl<P: Copy> Clone for Entry<P> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            origin: self.origin,
            tree: self.tree.clone(),
            shapes: self.shapes.clone(),
            sleep_time: self.sleep_time,
            sleeping: self.sleeping,
            cached_aabb: self.cached_aabb,
            supported: false,
            quarantined: self.quarantined,
            steps: 0,
            h: 0.,
        }
    }
    fn clone_from(&mut self, b: &Self) {
        self.id = b.id;
        self.origin = b.origin;
        self.tree.clone_from(&b.tree);
        self.shapes.clone_from(&b.shapes);
        self.sleep_time = b.sleep_time;
        self.sleeping = b.sleeping;
        self.cached_aabb = b.cached_aabb;
        self.supported = false;
        self.quarantined = b.quarantined;
        self.steps = 0;
        self.h = 0.;
    }
}
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key([ShapeId; 2], u32, FeatureId3d);
#[derive(Clone, Copy)]
struct Impulse {
    key: Key,
    n: Vec3,
    lambda: f32,
    tangent: Vec3,
    angular: Vec3,
    last_h: f32,
}
#[derive(Clone, Copy)]
enum End {
    Link {
        tree: usize,
        link: usize,
        arm: Vec3,
        local_arm: Vec3,
        pivot: Vec3,
    },
    Body {
        id: BodyId,
        index: Option<usize>,
        arm: Vec3,
        local_arm: Vec3,
        prev_delta_pos: Vec3,
        base_rot: Quat,
        mass: Vec3,
        inertia: SymMat3,
    },
}
struct Row {
    point_index: usize,
    extra_load: f32,
    applied_tangent: Vec3,
    applied_angular: Vec3,
    cache: Impulse,
    ends: [End; 2],
    scale: ContactMassScale3d,
    gap: f32,
    soft: Softness,
    incoming: f32,
    force_delta: f32,
    propagate_lambda: f32,
    bounced: bool,
    friction: f32,
    bounce: f32,
    conveyor: Vec3,
    spin_speed: f32,
    roll: f32,
    spin: f32,
    hit: Option<([BodyId; 2], f32)>,
}
#[derive(Clone, Copy)]
enum TreeStep {
    Independent(Vec3),
    Coupled([f64; 6]),
}
#[derive(Default)]
struct LinkSweep {
    parts: usize,
    start: DVec3,
    last: DVec3,
    rotation: Quat,
    bounds: Aabb3,
}
pub(super) struct LinkPath<'a> {
    tree: &'a ArticulationTree,
    motion: &'a ArticulationSweep,
    link: usize,
    parts: usize,
}
impl LinkPath<'_> {
    pub(super) fn len(&self) -> usize {
        self.motion.steps().max(1) * self.parts
    }
    pub(super) fn origin(&self) -> DVec3 {
        self.motion.origin
    }
    // Keep the pivot local until the sweep's query origin is known.
    pub(super) fn at(&self, time: f32) -> Res<Transform3> {
        self.motion.pivot(self.tree, self.link, time)
    }
}

#[derive(Default)]
pub(super) struct Trees<P> {
    ids: IdPool,
    shape_ids: IdPool,
    shape_owners: Vec<BodyId>,
    entries: Vec<Entry<P>>,
    link_bvh: Arc<Bvh4Tree3d>,
    // Topology edits publish immediately. Substeps coalesce pose edits until finish_tick.
    links_dirty: bool,
    // Snapshots copy the publisher identity, never the writer's private pool.
    writer: Arc<()>,
    publisher: Option<Arc<()>>,
    link_buffers: Vec<Arc<Bvh4Tree3d>>,
    reserved_slots: usize,
    link_leaves: Vec<Bvh4Leaf3d>,
    link_indices: Vec<(usize, usize)>,
    link_build: Bvh4BuildScratch3d,
    spare: Vec<Entry<P>>,
    empty: EmptyTopology,
    cache: Vec<Impulse>,
    // Validity is tick-local. Both storage arrays retain their high-water capacity.
    sampling: bool,
    sweeps: Vec<LinkSweep>,
    motions: Vec<ArticulationSweep>,
    dt: f32,
    rows_ready: bool,
    rows: Vec<Row>,
    order: Vec<(usize, usize)>,
    graph: ConstraintGraph,
    bounds: Option<Box<contact::LinkBounds>>,
    targets: Vec<TreeStep>,
    transaction: supports::CouplingTransaction,
    finish_origins: Vec<P>,
    keep_awake: Vec<bool>,
    previous_drives: Vec<Option<Drive>>,
    pub steps: u32,
    pub pairs_emitted: usize,
    pub any_bounced: bool,
    hit_start: usize,
    solved: Vec<([ShapeId; 2], [BodyId; 2], usize, ContactImpulse3d)>,
    late: Vec<(BodyId, BodyState3d, u32)>,
}
impl<P: WorldPos3> Trees<P> {
    /// Pre-factors ABA impulse-response caches for all live non-quarantined trees
    /// so read-only query views evaluate directional and spatial responses without
    /// rebuilding per-tree mass factorizations.
    pub(super) fn prepare_ab_caches(&mut self) -> Res {
        for e in &mut self.entries {
            if !e.quarantined {
                e.tree.ensure_ab_cache()?;
            }
        }
        Ok(())
    }
    pub(super) fn validate_write(
        &self,
        link: ArticulationLinkId,
        op: &ArticulationWrite3d<P>,
    ) -> Res {
        let e = self.get(link.0)?;
        if let ArticulationWrite3d::ImpulseAtPoint {
            linear,
            angular,
            point,
        } = op
        {
            finite(linear.is_finite() && angular.is_finite())?;
            e.world_arm(link.1, *point)?;
        } else {
            e.tree.link_world_pose(link.1)?;
        }
        Ok(())
    }
    // Validate the entire ordered stream, including cumulative effects on
    // multiple links of a tree, without touching live articulation state.
    pub(super) fn validate_impulses(
        &self,
        trial: &mut Option<ArticulationTree>,
        loads: impl Iterator<Item = (ArticulationLinkId, P, Vec3, Vec3)>,
    ) -> Res {
        let mut current = None;
        for (id, p, j, t) in loads {
            let entry = &self.entries[self.live_link(id)?];
            if current != Some(id.0) {
                if let Some(tree) = trial {
                    tree.clone_from(&entry.tree);
                } else {
                    *trial = Some(entry.tree.clone());
                }
                current = Some(id.0);
            }
            let (link, arm) = entry.world_arm(id.1, p)?;
            trial.as_mut().ok_or(BAD)?.apply_at_arm(link, arm, j, t)?;
        }
        Ok(())
    }
    pub(super) fn rebuild_links(&mut self) -> Res {
        self.links_dirty = true;
        self.link_leaves.clear();
        self.link_indices.resize(self.shape_owners.len(), (0, 0));
        for (i, e) in self.entries.iter().enumerate() {
            for (j, c) in e.shapes.iter().enumerate() {
                self.link_indices[c.id.index as usize] = (i, j);
                if c.desc.shape.is_empty() {
                    continue;
                }
                self.link_leaves.push(Bvh4Leaf3d {
                    leaf_id: c.id.index,
                    bounds: e.collider_bounds(c, 0.)?,
                    tie_key: c.id.raw(),
                    filter: c.desc.filter,
                });
            }
        }
        if Arc::strong_count(&self.link_bvh) > 1 {
            let next = self
                .link_buffers
                .iter()
                .position(|b| Arc::strong_count(b) == 1)
                .map(|i| self.link_buffers.swap_remove(i))
                .unwrap_or_default();
            let old = ::core::mem::replace(&mut self.link_bvh, next);
            self.retire_links(old);
        }
        if !self.owns_publication() {
            self.publisher = Some(self.writer.clone());
        }
        Arc::make_mut(&mut self.link_bvh)
            .try_rebuild_sah_with_scratch(&self.link_leaves, &mut self.link_build)?;
        self.links_dirty = false;
        Ok(())
    }

    pub(super) fn link_solids(
        &self,
        id: ArticulationLinkId,
    ) -> Res<(
        &crate::articulation::Link,
        impl Iterator<Item = &ShapeDesc3d>,
    )> {
        let e = self.get(id.0)?;
        let link = e.tree.links.get(id.1).ok_or(BAD)?;
        Ok((
            link,
            e.shapes
                .iter()
                .filter(move |c| c.link == id.1)
                .map(|c| &c.desc),
        ))
    }
    pub(super) fn collider_at(
        &self,
        id: ShapeId,
        origin: DVec3,
    ) -> Res<(&ShapeDesc3d, Transform3)> {
        let (entry, collider) = self.collider(id)?;
        let desc = &collider.desc;
        let frame = entry.tree.link_world_pose(collider.link)?;
        let local = desc.local_transform;
        Ok((
            desc,
            Transform3 {
                p: compensated_offset2_3d(
                    entry.origin.to_dvec3(),
                    frame.p,
                    frame.q.rotate(local.p),
                    origin,
                )
                .sub_to_f32(DVec3::ZERO),
                q: frame.q * local.q,
            },
        ))
    }
    fn collider(&self, id: ShapeId) -> Res<(&Entry<P>, &Collider)> {
        let &(i, j) = self.link_indices.get(id.index as usize).ok_or(BAD)?;
        let entry = self.entries.get(i).ok_or(BAD)?;
        let shape = entry.shapes.get(j).filter(|c| c.id == id).ok_or(BAD)?;
        Ok((entry, shape))
    }
    pub(super) fn shape_desc(&self, id: ShapeId) -> Res<&ShapeDesc3d> {
        Ok(&self.collider(id)?.1.desc)
    }
    pub(super) fn accepts_area_load(&self, id: ArticulationLinkId) -> Res<bool> {
        let e = self.get(id.0)?;
        Ok(!e.quarantined && (id.1 != 0 || e.tree.is_floating()))
    }
    pub(super) fn fixed_base(&self, id: ArticulationLinkId) -> Res<bool> {
        Ok(id.1 == 0 && !self.get(id.0)?.tree.is_floating())
    }
    fn clear_step(&mut self) {
        self.sampling = false;
        self.rows.clear();
        self.solved.clear();
        self.transaction.clear();
        self.keep_awake.clear();
        self.order.clear();
        self.targets.clear();
        self.late.clear();
        self.steps = 0;
        self.pairs_emitted = 0;
        self.any_bounced = false;
        self.rows_ready = false;
    }
    // Record collider frames before the first push. All samples contribute to
    // the broad phase, including motion around an offset link pivot.
    fn sample_sweeps(&mut self, step: Option<u32>) -> Res {
        if step.is_none() {
            let n = self.shape_ids.high_water_mark();
            rollback::reserve(&mut self.sweeps, n)?;
            self.sweeps.resize_with(n, Default::default);
            rollback::reserve(&mut self.motions, self.entries.len())?;
            if self.entries.len() > self.motions.len() {
                self.motions
                    .resize_with(self.entries.len(), Default::default);
            }
        }
        for (e, motion) in self.entries.iter().zip(&mut self.motions) {
            if e.quarantined || e.shapes.is_empty() || step.is_some_and(|s| s >= e.steps) {
                continue;
            }
            motion.record(&e.tree, e.origin.to_dvec3(), step.is_none())?;
            let mut parts = 1;
            for c in e.shapes.iter() {
                if c.desc.shape.is_empty() {
                    continue;
                }
                let frame = e.tree.link_world_pose(c.link)?;
                let pivot = e.origin.to_dvec3().offset(frame.p);
                let b = c.desc.shape.compute_aabb(c.desc.local_transform);
                let radius = b.min.abs().max(b.max.abs()).length();
                let error = motion.chord_error(c.link, radius)?;
                let extent = Vec3::splat(radius + error);
                let bounds = |center| Aabb3::from_f64_offset(Aabb3::new(-extent, extent), center);
                let sweep = self.sweeps.get_mut(c.id.index as usize).ok_or(BAD)?;
                if step.is_some() {
                    sweep.bounds = sweep.bounds.union(bounds(pivot)).union(bounds(sweep.last));
                    // Halving a time interval quarters the chord error. Keep
                    // work bounded even for very long chains and tiny fixtures.
                    let size = b.max - b.min;
                    let tolerance = max_f32(1e-6, min_f32(size.x, min_f32(size.y, size.z)) * 0.01);
                    while sweep.parts < 256
                        && error > tolerance * (sweep.parts * sweep.parts) as f32
                    {
                        sweep.parts *= 2;
                    }
                } else {
                    sweep.parts = 1;
                    sweep.start = pivot;
                    sweep.rotation = frame.q;
                    sweep.bounds = bounds(pivot);
                }
                sweep.last = pivot;
                parts = parts.max(sweep.parts);
            }
            if step.is_some_and(|k| k + 1 == e.steps) {
                motion.prepare_grid(&e.tree, parts)?;
            }
        }
        Ok(())
    }
    pub(super) fn ccd_link_sweeps(
        &self,
        area: Aabb3,
        mut visit: impl FnMut(ArticulationLinkId, ShapeId, &ShapeDesc3d, LinkPath<'_>) -> Res,
    ) -> Res {
        if !self.sampling {
            return Ok(());
        }
        for (e, motion) in self.entries.iter().zip(&self.motions) {
            for c in e.shapes.iter() {
                if c.desc.is_sensor || c.desc.shape.is_empty() {
                    continue;
                }
                let sample = self.sweeps.get(c.id.index as usize).ok_or(BAD)?;
                if e.quarantined || !sample.bounds.intersects(area) {
                    continue;
                }
                visit(
                    ArticulationLinkId(e.id, c.link),
                    c.id,
                    &c.desc,
                    LinkPath {
                        tree: &e.tree,
                        motion,
                        link: c.link,
                        parts: sample.parts,
                    },
                )?;
            }
        }
        Ok(())
    }
    pub(super) fn release_checkpoint_roots(&mut self, empty: &EmptyTopology) {
        for entry in &mut self.entries {
            entry.shapes.clone_from(&empty.shapes);
            entry.tree.release_checkpoint_links(&empty.links);
        }
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
    pub(super) fn quarantined(&self, index: usize) -> bool {
        self.entries[index].quarantined
    }
    pub(super) fn entry_parts(
        &self,
        index: usize,
    ) -> (
        ArticulationId,
        P,
        &ArticulationTree,
        bool,
        f32,
        Aabb3,
        usize,
    ) {
        let e = &self.entries[index];
        (
            e.id,
            e.origin,
            &e.tree,
            e.sleeping,
            e.sleep_time,
            e.cached_aabb,
            e.shapes.len(),
        )
    }
    pub(super) fn entry_shape(
        &self,
        entry_index: usize,
        shape_index: usize,
    ) -> (ShapeId, usize, &ShapeDesc3d) {
        let c = &self.entries[entry_index].shapes[shape_index];
        (c.id, c.link, &c.desc)
    }
    pub(super) fn collider_body(&self, shape: ShapeId) -> Option<BodyId> {
        if !self.shape_ids.is_valid(shape.index, !shape.generation) {
            return None;
        }
        self.shape_owners.get(shape.index as usize).copied()
    }
    fn set_shape_owner(&mut self, shape: ShapeId, owner: BodyId) {
        let i = shape.index as usize;
        if i >= self.shape_owners.len() {
            self.shape_owners.resize(i + 1, BodyId::NULL);
        }
        self.shape_owners[i] = owner;
    }
    pub(super) fn has_sleepers(&self) -> bool {
        self.entries.iter().any(|entry| entry.sleeping)
    }
    pub fn any_awake(&self) -> bool {
        self.entries.iter().any(|e| !e.sleeping && !e.quarantined)
    }
    pub(super) fn collect_wakes(
        &self,
        out: &mut Vec<usize>,
        filter: CollisionFilter,
        pad: f32,
        intersects: impl Fn(Aabb3) -> bool,
    ) {
        for (index, entry) in self.entries.iter().enumerate() {
            if entry.sleeping
                && intersects(entry.cached_aabb)
                && entry.shapes.iter().any(|shape| {
                    !shape.desc.is_sensor
                        && filter.matches(shape.desc.filter)
                        && entry.collider_bounds(shape, pad).is_ok_and(&intersects)
                })
            {
                out.push(index);
            }
        }
    }
    pub(super) fn commit_wakes(&mut self, indices: &[usize]) {
        for &index in indices {
            self.entries[index].wake();
        }
    }
    pub(super) fn collect_all_wakes(&self, out: &mut Vec<usize>) {
        out.extend(0..self.entries.len());
    }
    pub(super) fn live_link(&self, id: ArticulationLinkId) -> Res<usize> {
        let i = self.index(id.0)?;
        let e = &self.entries[i];
        if e.quarantined || id.1 >= e.tree.link_count() {
            return Err(BAD);
        }
        Ok(i)
    }
    pub(super) fn point_velocity(&self, id: ArticulationLinkId, p: P) -> Res<Vec3> {
        let e = &self.entries[self.live_link(id)?];
        let (link, arm) = e.world_arm(id.1, p)?;
        let v = e.tree.link_velocity(link)?;
        let velocity =
            (DVec3::from(v.linear) + DVec3::from(v.angular).cross(arm)).sub_to_f32(DVec3::ZERO);
        finite(velocity.is_finite())?;
        Ok(velocity.flush_subnormal())
    }
    pub(super) fn stage_impulses(
        &mut self,
        tree: usize,
        a: (usize, P, Vec3, Vec3),
        b: Option<(usize, P, Vec3, Vec3)>,
    ) -> Res {
        let e = &mut self.entries[tree];
        let load =
            |(i, p, j, k): (usize, P, Vec3, Vec3)| e.world_arm(i, p).map(|(i, arm)| (i, arm, j, k));
        e.tree.stage_at_arms(load(a)?, b.map(load).transpose()?)
    }
    pub(super) fn commit_impulses(&mut self, tree: usize) {
        let e = &mut self.entries[tree];
        e.tree.commit_impulses();
        e.wake();
    }
    fn index(&self, id: ArticulationId) -> Res<usize> {
        self.entries
            .binary_search_by_key(&id, |e| e.id)
            .map_err(|_| BAD)
    }
    fn get(&self, id: ArticulationId) -> Res<&Entry<P>> {
        Ok(&self.entries[self.index(id)?])
    }
    fn get_mut(&mut self, id: ArticulationId) -> Res<&mut Entry<P>> {
        let i = self.index(id)?;
        Ok(&mut self.entries[i])
    }
    pub fn bytes(&self) -> usize {
        self.entries.len() * size_of::<Entry<P>>()
            + self.cache.len() * size_of::<Impulse>()
            + self
                .entries
                .iter()
                .map(|e| e.tree.state_bytes())
                .sum::<usize>()
    }
    pub(super) fn set_reserved_slots(&mut self, slots: usize) {
        self.reserved_slots = slots;
        self.link_buffers.truncate(recycle_limit(slots));
    }
    fn owns_publication(&self) -> bool {
        self.publisher
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, &self.writer))
    }
    // Only the original publisher may wait for snapshot readers. Two worlds
    // waiting for each other would keep both strong counts above one forever.
    fn retire_links(&mut self, old: Arc<Bvh4Tree3d>) {
        if old.leaf_count() == 0 {
            return;
        }
        if Arc::strong_count(&old) == 1 {
            if self.link_buffers.iter().any(|b| Arc::strong_count(b) == 1) {
                return;
            }
        } else if !self.owns_publication() {
            return;
        }
        // Limit retention even if external readers keep every publication alive.
        if self.link_buffers.len() >= recycle_limit(self.reserved_slots) {
            let Some(i) = self
                .link_buffers
                .iter()
                .position(|b| Arc::strong_count(b) > 1)
            else {
                return;
            };
            self.link_buffers.remove(i);
        }
        self.link_buffers.push(old);
    }
    pub fn copy_to(&self, d: &mut Self) {
        d.clear_step();
        self.ids.copy_into(&mut d.ids);
        self.shape_ids.copy_into(&mut d.shape_ids);
        d.shape_owners.clone_from(&self.shape_owners);
        while d.entries.len() > self.entries.len() {
            if let Some(mut entry) = d.entries.pop() {
                entry.shapes.clone_from(&d.empty.shapes);
                entry.tree.release_checkpoint_links(&d.empty.links);
                d.spare.push(entry);
            }
        }
        for (i, b) in self.entries.iter().enumerate() {
            if i == d.entries.len() {
                if let Some(entry) = d.spare.pop() {
                    d.entries.push(entry);
                } else {
                    d.entries.push(b.clone());
                    continue;
                }
            }
            d.entries[i].clone_from(b);
        }
        d.cache.clone_from(&self.cache);
        d.links_dirty = self.links_dirty;
        d.link_indices.clone_from(&self.link_indices);
        d.link_leaves.clone_from(&self.link_leaves);
        if !Arc::ptr_eq(&d.link_bvh, &self.link_bvh) {
            // Preserve the disjoint pool invariant (`link_bvh ∉ link_buffers`) so
            // restoring a previously published snapshot never self-aliases and forces
            // `rebuild_links` to allocate a fresh BVH after the snapshot is dropped.
            d.link_buffers.retain(|b| !Arc::ptr_eq(b, &self.link_bvh));
            let prev = ::core::mem::replace(&mut d.link_bvh, Arc::clone(&self.link_bvh));
            d.retire_links(prev);
            d.publisher.clone_from(&self.publisher);
        }
    }
    pub fn hash(&self, h: &mut CanonicalHasher, exact: bool) -> Res {
        if self.ids.epoch() == 0 {
            return Ok(());
        }
        h.push_u64(self.entries.len() as u64);
        for e in &self.entries {
            h.push_u32(e.id.0);
            h.push_u32(e.id.1);
            e.origin.encode_canonical(h)?;
            e.tree.hash(h, exact)?;
            if exact {
                h.push_f32(e.sleep_time)?;
                h.push_u32(e.sleeping as u32 | ((e.quarantined as u32) << 1));
                h.push_u64(e.shapes.len() as u64);
                for c in e.shapes.iter() {
                    h.push_u64(c.id.raw());
                    h.push_u64(c.link as u64);
                    rollback::hash_descriptor(h, &c.desc)?;
                }
            }
        }
        if exact {
            for pool in [&self.ids, &self.shape_ids] {
                h.push_u64(pool.epoch());
                h.push_u64(pool.high_water_mark() as u64);
                for &g in pool.generations() {
                    h.push_u32(g);
                }
            }
            h.push_u64(self.cache.len() as u64);
            for c in &self.cache {
                let Key(pair, sub, f) = c.key;
                for id in pair {
                    h.push_u64(id.raw());
                }
                h.push_u32(sub);
                h.push_u32(f.0);
                h.push_vec3(c.n)?;
                h.push_f32(c.lambda)?;
                h.push_vec3(c.tangent)?;
                h.push_vec3(c.angular)?;
                h.push_f32(c.last_h)?;
            }
        }
        Ok(())
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Insert a validated tree in world coordinates.
    pub fn create_articulation(&mut self, tree: ArticulationTree) -> Res<ArticulationId> {
        self.create_articulation_at(tree, P::default())
    }
    /// Insert a tree relative to a high-precision frame origin.
    pub fn create_articulation_at(
        &mut self,
        tree: ArticulationTree,
        origin: P,
    ) -> Res<ArticulationId> {
        finite(valid_pos(origin))?;
        let t = &mut self.s.trees;
        if t.ids.next_slot() >= baryx_core::MAX_DENSE_SLOTS {
            return Err(PhysicsError::CapacityExceeded);
        }
        let (i, g) = t.ids.try_alloc()?;
        let id = ArticulationId(i, g);
        let pos = t.entries.partition_point(|x| x.id < id);
        t.clear_step();
        t.entries.insert(
            pos,
            Entry {
                id,
                origin,
                tree,
                shapes: Arc::default(),
                sleep_time: 0.,
                sleeping: false,
                cached_aabb: Aabb3::EMPTY,
                supported: false,
                quarantined: false,
                steps: 0,
                h: 0.,
            },
        );
        if pos + 1 != t.entries.len() {
            t.rebuild_links()?;
        }
        Ok(id)
    }
    fn collect_articulation_wakes(
        &mut self,
        id: ArticulationId,
        candidate: Option<(&ArticulationTree, P)>,
    ) -> Res {
        let index = self.s.trees.index(id)?;
        let entry = &self.s.trees.entries[index];
        let shapes = entry.shapes.clone();
        let origin = entry.origin;
        let pad = self.s.config.speculative_distance;
        self.broad.wakes.clear();
        for c in shapes
            .iter()
            .filter(|c| !c.desc.is_sensor && !c.desc.shape.is_empty())
        {
            let shape = ::core::slice::from_ref(c);
            let old = Entry::bounds(&self.s.trees.entries[index].tree, shape, origin, pad)?;
            self.collect_aabb(old, c.desc.filter);
            if let Some((tree, origin)) = candidate {
                let new = Entry::bounds(tree, shape, origin, pad)?;
                self.collect_aabb(new, c.desc.filter);
            }
        }
        self.broad.wakes.trees.retain(|&other| other != index);
        self.preflight_wakes()
    }

    /// Retire every link, attached collider and cached impulse.
    pub fn destroy_articulation(&mut self, id: ArticulationId) -> Res {
        self.collect_articulation_wakes(id, None)?;
        self.commit_wakes()?;
        let t = &mut self.s.trees;
        let i = t.index(id)?;
        t.clear_step();
        let entry = t.entries.remove(i);
        self.s.sensors.retire(id.body(), None, &mut self.s.pending);
        for c in entry.shapes.iter() {
            t.shape_ids.free(c.id.index, !c.id.generation);
            t.cache.retain(|x| !x.key.0.contains(&c.id));
            self.s.passage.detach(c.id, id.body());
        }
        self.s.passage.remove_tree(id);
        t.ids.free(id.0, id.1);
        self.invalidate_link_queries()?;
        Ok(())
    }
    /// Resolve a dense link number, including base zero.
    pub fn articulation_link(&self, id: ArticulationId, index: usize) -> Res<ArticulationLinkId> {
        self.s.trees.get(id)?.tree.link_world_pose(index)?;
        Ok(ArticulationLinkId(id, index))
    }
    /// Add a convex collider. Density is metadata because the ABA model supplies mass.
    /// Rigid queries return rigid handles only. Use the articulation ray, cast and
    /// overlap queries for links. Callback shape handles use even generations.
    /// Sensor fixtures participate in scene queries without producing solver rows.
    pub fn attach_articulation_shape(
        &mut self,
        id: ArticulationLinkId,
        mut shape: ShapeDesc3d,
    ) -> Res {
        validate_shape(&mut shape, BodyType::Dynamic)?;

        let pad = self.s.config.speculative_distance;
        let trees = &mut self.s.trees;
        let i = trees.index(id.0)?;
        let e = &trees.entries[i];
        e.tree.link_world_pose(id.1)?;
        let mut collider = Collider {
            id: ShapeId::NULL,
            link: id.1,
            desc: shape,
        };
        let bounds = Entry::bounds(&e.tree, &e.shapes, e.origin, pad)?.union(Entry::bounds(
            &e.tree,
            ::core::slice::from_ref(&collider),
            e.origin,
            pad,
        )?);
        let (slot, generation) = trees.shape_ids.try_alloc()?;
        collider.id = ShapeId::from_raw(slot, !generation);
        trees.set_shape_owner(collider.id, id.0.body());
        trees.clear_step();
        let e = &mut trees.entries[i];
        Arc::make_mut(&mut e.shapes).push(collider);
        e.cached_aabb = bounds;
        e.wake();
        self.invalidate_link_queries()?;
        Ok(())
    }
    fn invalidate_link_queries(&mut self) -> Res {
        self.s.trees.rebuild_links()?;
        self.dirty = true;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }
    // Use the free link inertia to predict passive drag. Applying the resulting
    // wrench through ABA accounts for the joint response and coupled links.
    pub(super) fn link_rigid(&self, id: ArticulationLinkId) -> Res<(BodySim3d<P>, Rigid)> {
        let pose = self.articulation_link_pose(id)?;
        let v = self.articulation_link_velocity(id)?;
        let (link, _) = self.s.trees.link_solids(id)?;
        let m = link.centered_inertia().0;
        check(m[3][3] > 0.)?;
        let b = BodySim3d {
            position: pose.p,
            rotation: pose.q,
            center: link.com,
            gravity_scale: 1.,
            inv_mass: 1. / m[3][3] as f32,
            inertia: SymMat3 {
                xx: m[0][0] as f32,
                xy: m[0][1] as f32,
                xz: m[0][2] as f32,
                yy: m[1][1] as f32,
                yz: m[1][2] as f32,
                zz: m[2][2] as f32,
            },
            ..Default::default()
        };
        let mut rigid = b.rigid(0);
        rigid.state.lin_vel = v.linear + v.angular.cross(pose.q.rotate(link.com));
        rigid.state.ang_vel = v.angular;
        Ok((b, rigid))
    }
    /// Global pose of the inboard frame.
    pub fn articulation_link_pose(&self, id: ArticulationLinkId) -> Res<BodyPose3d<P>> {
        let e = self.s.trees.get(id.0)?;
        let t = e.tree.link_world_pose(id.1)?;
        Ok(BodyPose3d::new(e.origin.add_f32(t.p), t.q))
    }
    /// Predict one constrained substep without publishing changes. Poses are in
    /// the tree frame, in link order, including the base at index zero.
    pub fn predict_articulation_substep_poses(
        &self,
        id: ArticulationId,
        dt: f32,
        gravity: Vec3,
        scratch: &mut crate::ArticulationPredictScratch,
        out_poses: &mut [Transform3],
    ) -> Res {
        let e = self.s.trees.get(id)?;
        check(!e.quarantined)?;
        scratch.predict(&e.tree, dt, gravity, out_poses)
    }
    /// Apply simultaneous (link index, linear impulse at COM, angular impulse)
    /// loads to scratch. Write world-axis (COM linear, angular) velocity changes
    /// for every link and return whether any velocity changed.
    pub fn trial_articulation_impulses(
        &self,
        id: ArticulationId,
        impulses: &[(usize, Vec3, Vec3)],
        scratch: &mut crate::ArticulationPredictScratch,
        out_velocities: &mut [(Vec3, Vec3)],
    ) -> Res<bool> {
        let e = self.s.trees.get(id)?;
        check(!e.quarantined)?;
        scratch.trial(&e.tree, impulses, out_velocities)
    }
    /// World-axis vector from the inboard pivot to the link center of mass.
    pub fn articulation_link_com_offset(&self, link: ArticulationLinkId) -> Res<Vec3> {
        let tree = &self.s.trees.get(link.0)?.tree;
        let pose = tree.link_world_pose(link.1)?;
        Ok(pose.q.rotate(tree.links[link.1].com))
    }
    /// World twist about the inboard frame.
    pub fn articulation_link_velocity(&self, id: ArticulationLinkId) -> Res<SpatialVec6> {
        self.s.trees.get(id.0)?.tree.link_velocity(id.1)
    }
    /// Generalized child coordinates and rates.
    pub fn articulation_joint_state(&self, id: ArticulationLinkId) -> Res<JointState> {
        self.s.trees.get(id.0)?.tree.joint_state(id.1)
    }
    /// Atomically replaces all child drives in link order, excluding the base.
    /// See [ArticulationTree::set_targets] for the input format.
    pub fn set_articulation_targets(
        &mut self,
        id: ArticulationId,
        targets: impl IntoIterator<Item = Res<Option<Drive>>>,
    ) -> Res {
        let trees = &mut self.s.trees;
        let index = trees.index(id)?;
        let e = &mut trees.entries[index];
        let previous = &mut trees.previous_drives;
        previous.clear();
        previous.extend(e.tree.links[1..].iter().map(|link| link.joint.drive()));
        e.tree.set_targets(targets)?;
        if previous
            .iter()
            .copied()
            .ne(e.tree.links[1..].iter().map(|link| link.joint.drive()))
        {
            e.wake();
        }
        Ok(())
    }

    /// Read the active joint motor drive on a child link, if any.
    pub fn articulation_joint_drive(&self, id: ArticulationLinkId) -> Res<Option<Drive>> {
        let e = self.s.trees.get(id.0)?;
        let link = e.tree.links.get(id.1).ok_or(BAD)?;
        Ok(link.joint.drive())
    }

    /// Configure a joint motor, or disable it with None.
    pub fn set_articulation_joint_drive(
        &mut self,
        id: ArticulationLinkId,
        value: Option<Drive>,
    ) -> Res {
        let e = self.s.trees.get_mut(id.0)?;
        e.tree.set_joint_drive(id.1, value)?;
        e.wake();
        Ok(())
    }
    /// Set scalar or twist bounds and optional spherical swing limit.
    pub fn set_articulation_joint_limits(
        &mut self,
        id: ArticulationLinkId,
        value: Option<(f32, f32)>,
        swing: Option<f32>,
    ) -> Res {
        use ArticulationJoint::*;
        self.edit_limits(id, |tree| {
            tree.configure(id.1, |j| {
                match j {
                    Revolute { limits, .. } | Prismatic { limits, .. } if swing.is_none() => {
                        *limits = value
                    }
                    Spherical {
                        twist_limit,
                        swing_limit,
                        ..
                    } => {
                        *twist_limit = value;
                        *swing_limit = swing;
                    }
                    _ => return Err(PhysicsError::InvalidParameter),
                }
                Ok(())
            })
        })
    }
    /// Update passive joint armature, viscous damping, and Coulomb friction on a child link.
    pub fn set_articulation_joint_dynamics(
        &mut self,
        id: ArticulationLinkId,
        dynamics: ArticulationJointDynamics,
    ) -> Res {
        let e = self.s.trees.get_mut(id.0)?;
        e.tree.set_joint_dynamics(id.1, dynamics)?;
        e.wake();
        Ok(())
    }
    /// Read passive joint armature, viscous damping, and Coulomb friction on a child link.
    pub fn articulation_joint_dynamics(
        &self,
        id: ArticulationLinkId,
    ) -> Res<ArticulationJointDynamics> {
        self.s.trees.get(id.0)?.tree.joint_dynamics(id.1)
    }
    /// Enable or disable intra-tree self-collision between non-adjacent links.
    pub fn set_articulation_self_collision(&mut self, id: ArticulationId, enabled: bool) -> Res {
        let e = self.s.trees.get_mut(id)?;
        e.tree.set_self_collision(enabled);
        e.wake();
        Ok(())
    }
    /// Suppress intra-tree self-collision between two links in a tree.
    pub fn disable_articulation_self_collision_pair(
        &mut self,
        id: ArticulationId,
        link_a: usize,
        link_b: usize,
    ) -> Res {
        let e = self.s.trees.get_mut(id)?;
        e.tree.disable_self_collision_pair(link_a, link_b)?;
        e.wake();
        Ok(())
    }
    /// Re-enable intra-tree self-collision between two non-adjacent links in a tree.
    pub fn enable_articulation_self_collision_pair(
        &mut self,
        id: ArticulationId,
        link_a: usize,
        link_b: usize,
    ) -> Res {
        let e = self.s.trees.get_mut(id)?;
        e.tree.enable_self_collision_pair(link_a, link_b)?;
        e.wake();
        Ok(())
    }
    /// Returns whether the articulation tree is currently sleeping, or `None` if invalid.
    pub fn is_articulation_sleeping(&self, id: ArticulationId) -> Option<bool> {
        self.s.trees.get(id).ok().map(|e| e.sleeping)
    }
    /// Wakes a sleeping articulation tree and resets its sleep timer.
    pub fn wake_articulation(&mut self, id: ArticulationId) -> Res {
        self.s.trees.get_mut(id)?.wake();
        Ok(())
    }
    /// Apply a world point impulse and an independent angular impulse.
    pub fn apply_articulation_link_impulse(
        &mut self,
        id: ArticulationLinkId,
        p: P,
        linear: Vec3,
        angular: Vec3,
    ) -> Res {
        let i = self.s.trees.live_link(id)?;
        let e = &mut self.s.trees.entries[i];
        let (_, arm) = e.world_arm(id.1, p)?;
        e.tree.apply_at_arm(id.1, arm, linear, angular)?;
        e.wake();
        Ok(())
    }
    /// Apply an impulse at a world-axis displacement from the link COM.
    /// The independent angular impulse is also expressed in world axes.
    pub fn apply_articulation_link_impulse_at_com_offset(
        &mut self,
        id: ArticulationLinkId,
        offset: Vec3,
        linear: Vec3,
        angular: Vec3,
    ) -> Res {
        let index = self.s.trees.live_link(id)?;
        let e = &mut self.s.trees.entries[index];
        let (_, arm) = e.com_arm(id.1, offset)?;
        e.tree.apply_at_arm(id.1, arm, linear, angular)?;
        e.wake();
        Ok(())
    }
    /// Apply equal-and-opposite internal impulses between two distinct links in the same tree.
    pub fn apply_articulation_paired_impulse(
        &mut self,
        link_a: ArticulationLinkId,
        p_a: P,
        link_b: ArticulationLinkId,
        p_b: P,
        linear: Vec3,
        angular: Vec3,
    ) -> Res {
        check(link_a.0 == link_b.0)?;
        let i = self.s.trees.live_link(link_a)?;
        let e = &mut self.s.trees.entries[i];
        e.tree.apply_paired_at_arms(
            e.world_arm(link_a.1, p_a)?,
            e.world_arm(link_b.1, p_b)?,
            linear,
            angular,
        )?;
        e.wake();
        Ok(())
    }
    /// Directional inverse effective mass of an articulation link along `unit_dir` at `world_point`.
    pub fn articulation_link_impulse_response(
        &mut self,
        id: ArticulationLinkId,
        world_point: P,
        unit_dir: Vec3,
    ) -> Res<f32> {
        let e = self.s.trees.get_mut(id.0)?;
        e.tree
            .directional_at_arms(e.world_arm(id.1, world_point)?, None, unit_dir)
    }
    /// Read-only directional inverse effective mass of an articulation link along `unit_dir` at `world_point`.
    ///
    /// Callable on a published [`QueryView3d`] without mutating the world. Uses the pre-factored
    /// ABA cache prepared by [`Self::sync_queries`] and reuses caller-owned `scratch`.
    pub fn articulation_link_impulse_response_with_scratch(
        &self,
        id: ArticulationLinkId,
        world_point: P,
        unit_dir: Vec3,
        scratch: &mut crate::articulation::ArticulationResponseScratch,
    ) -> Res<f32> {
        let e = self.s.trees.get(id.0)?;
        e.tree
            .directional_at_arm_with_scratch(e.world_arm(id.1, world_point)?, unit_dir, scratch)
    }
    /// Rotational inverse effective inertia of an articulation link around `unit_axis`.
    pub fn articulation_link_angular_response(
        &mut self,
        id: ArticulationLinkId,
        unit_axis: Vec3,
    ) -> Res<f32> {
        finite(unit_axis.is_finite())?;
        check(abs_f32(unit_axis.length_squared() - 1.) <= 1e-5)?;
        let e = self.s.trees.get_mut(id.0)?;
        Ok(max_zero_f32(e.tree.angular_response(id.1, unit_axis)?))
    }
    /// Exact 6x6 symmetric positive-semidefinite inverse mass/inertia matrix at `world_point`
    /// in linear-first world coordinates `[vx, vy, vz, wx, wy, wz]` per `[px, py, pz, tx, ty, tz]`.
    pub fn articulation_link_spatial_response(
        &mut self,
        id: ArticulationLinkId,
        world_point: P,
    ) -> Res<[[f64; 6]; 6]> {
        let e = self.s.trees.get_mut(id.0)?;
        let a = e.world_arm(id.1, world_point)?;
        e.tree.cross_at_arms(a, a)
    }
    /// Linear-first inverse spatial mass at a world-axis displacement from the link COM.
    pub fn articulation_link_spatial_response_at_com_offset(
        &mut self,
        id: ArticulationLinkId,
        offset: Vec3,
    ) -> Res<[[f64; 6]; 6]> {
        self.articulation_cross_spatial_response_at_com_offset(id, offset, id, offset)
    }
    /// Read-only 6x6 symmetric positive-semidefinite inverse mass/inertia matrix at `world_point`
    /// using caller-owned `scratch`.
    pub fn articulation_link_spatial_response_with_scratch(
        &self,
        id: ArticulationLinkId,
        world_point: P,
        scratch: &mut crate::articulation::ArticulationResponseScratch,
    ) -> Res<[[f64; 6]; 6]> {
        let e = self.s.trees.get(id.0)?;
        e.tree
            .spatial_response_with_scratch(e.world_arm(id.1, world_point)?, scratch)
    }
    /// Paired same-tree directional inverse effective mass `(J_a - J_b) M⁻¹ (J_a - J_b)ᵀ` along `unit_dir`.
    pub fn articulation_paired_impulse_response(
        &mut self,
        link_a: ArticulationLinkId,
        p_a: P,
        link_b: ArticulationLinkId,
        p_b: P,
        unit_dir: Vec3,
    ) -> Res<f32> {
        check(link_a.0 == link_b.0)?;
        let e = self.s.trees.get_mut(link_a.0)?;
        e.tree.directional_at_arms(
            e.world_arm(link_a.1, p_a)?,
            Some(e.world_arm(link_b.1, p_b)?),
            unit_dir,
        )
    }
    /// Paired same-tree rotational inverse effective inertia around `unit_axis`.
    pub fn articulation_paired_angular_response(
        &mut self,
        link_a: ArticulationLinkId,
        link_b: ArticulationLinkId,
        unit_axis: Vec3,
    ) -> Res<f32> {
        check(link_a.0 == link_b.0)?;
        finite(unit_axis.is_finite())?;
        check(abs_f32(unit_axis.length_squared() - 1.) <= 1e-5)?;
        let e = self.s.trees.get_mut(link_a.0)?;
        e.tree
            .paired_angular_response(link_a.1, link_b.1, unit_axis)
    }
    /// Directed response J_b M^-1 J_a^T. Column j is the world velocity at B
    /// from unit impulse j at A, with linear components first on both axes.
    pub fn articulation_cross_spatial_response(
        &mut self,
        link_a: ArticulationLinkId,
        p_a: P,
        link_b: ArticulationLinkId,
        p_b: P,
    ) -> Res<[[f64; 6]; 6]> {
        check(link_a.0 == link_b.0)?;
        let e = self.s.trees.get_mut(link_a.0)?;
        e.tree
            .cross_at_arms(e.world_arm(link_a.1, p_a)?, e.world_arm(link_b.1, p_b)?)
    }
    /// Directed linear-first velocity response at B per impulse at A. Both offsets
    /// use world axes and are measured from their respective link COMs.
    pub fn articulation_cross_spatial_response_at_com_offset(
        &mut self,
        link_a: ArticulationLinkId,
        offset_a: Vec3,
        link_b: ArticulationLinkId,
        offset_b: Vec3,
    ) -> Res<[[f64; 6]; 6]> {
        check(link_a.0 == link_b.0)?;
        let index = self.s.trees.live_link(link_a)?;
        let e = &mut self.s.trees.entries[index];
        e.tree.cross_at_arms(
            e.com_arm(link_a.1, offset_a)?,
            e.com_arm(link_b.1, offset_b)?,
        )
    }
    /// Paired same-tree 6x6 symmetric positive-semidefinite inverse mass/inertia matrix in
    /// linear-first world coordinates `[vx, vy, vz, wx, wy, wz]` per `[px, py, pz, tx, ty, tz]`.
    pub fn articulation_paired_spatial_response(
        &mut self,
        link_a: ArticulationLinkId,
        p_a: P,
        link_b: ArticulationLinkId,
        p_b: P,
    ) -> Res<[[f64; 6]; 6]> {
        check(link_a.0 == link_b.0)?;
        let e = self.s.trees.get_mut(link_a.0)?;
        e.tree.spatial_at_arms(
            e.world_arm(link_a.1, p_a)?,
            Some(e.world_arm(link_b.1, p_b)?),
        )
    }
    /// Read the compliant soft-limit spring-damper descriptor on a child link.
    pub fn articulation_joint_soft_limit(
        &self,
        id: ArticulationLinkId,
    ) -> Res<ArticulationSoftLimit> {
        self.s.trees.get(id.0)?.tree.joint_soft_limit(id.1)
    }
    /// Configure compliant soft-limit parameters on a child link (clamping overshoot on `HARD`).
    pub fn set_articulation_joint_soft_limit(
        &mut self,
        id: ArticulationLinkId,
        soft_limit: ArticulationSoftLimit,
    ) -> Res {
        self.edit_limits(id, |tree| tree.set_joint_soft_limit(id.1, soft_limit))
    }

    fn edit_limits(
        &mut self,
        id: ArticulationLinkId,
        edit: impl FnOnce(&mut ArticulationTree) -> Res,
    ) -> Res {
        let pad = self.s.config.speculative_distance;
        let e = self.s.trees.get_mut(id.0)?;
        let mut tree = e.tree.clone();
        edit(&mut tree)?;
        let bounds = Entry::bounds(&tree, &e.shapes, e.origin, pad)?;
        let moved = tree.link_world_pose(id.1)? != e.tree.link_world_pose(id.1)?;
        let origin = e.origin;
        self.collect_articulation_wakes(id.0, Some((&tree, origin)))?;
        self.commit_wakes()?;
        let e = self.s.trees.get_mut(id.0)?;
        e.tree = tree;
        e.cached_aabb = bounds;
        e.wake();
        if moved {
            self.s.trees.clear_step();
            self.invalidate_link_queries()?;
        }
        Ok(())
    }
    /// Read the native RNEA gravity-compensation fraction on a tree (`0.0..=1.0`).
    pub fn articulation_gravity_compensation(&self, id: ArticulationId) -> Res<f32> {
        Ok(self.s.trees.get(id)?.tree.gravity_compensation())
    }
    /// Configure the native RNEA gravity-compensation fraction (`0.0..=1.0`) on a tree.
    pub fn set_articulation_gravity_compensation(
        &mut self,
        id: ArticulationId,
        factor: f32,
    ) -> Res {
        let e = self.s.trees.get_mut(id)?;
        e.tree.set_gravity_compensation(factor)?;
        e.wake();
        Ok(())
    }
    /// Read the persistent generalized feedforward torque/force vector on a child link.
    pub fn articulation_joint_feedforward_torque(&self, id: ArticulationLinkId) -> Res<Vec3> {
        self.s.trees.get(id.0)?.tree.joint_feedforward_torque(id.1)
    }
    /// Set a persistent generalized feedforward torque/force on a child link (1-DOF joints use `.x`).
    pub fn set_articulation_joint_feedforward_torque(
        &mut self,
        id: ArticulationLinkId,
        torque: Vec3,
    ) -> Res {
        let e = self.s.trees.get_mut(id.0)?;
        let prev = e.tree.joint_feedforward_torque(id.1)?;
        e.tree.set_joint_feedforward_torque(id.1, torque)?;
        if e.tree.joint_feedforward_torque(id.1)? != prev || torque != Vec3::ZERO {
            e.wake();
        }
        Ok(())
    }
    /// Copy tree state, quarantine and sleep metadata into a reusable scratch buffer.
    pub fn save_articulation_state(
        &self,
        id: ArticulationId,
        out: &mut ArticulationTree,
    ) -> Res<(bool, f32)> {
        let e = self.s.trees.get(id)?;
        out.copy_state_uniquely_from(&e.tree);
        out.saved_world_state = Some((e.origin.to_dvec3(), e.quarantined));
        Ok((e.sleeping, e.sleep_time))
    }
    /// Restore tree state, quarantine and sleep metadata from a matching snapshot buffer.
    pub fn restore_articulation_state(
        &mut self,
        id: ArticulationId,
        src: &ArticulationTree,
        sleeping: bool,
        sleep_time: f32,
    ) -> Res {
        finite(sleep_time.is_finite())?;
        check(sleep_time >= 0.)?;
        let pad = self.s.config.speculative_distance;
        let e = self.s.trees.get_mut(id)?;
        check(e.tree.link_count() == src.link_count())?;
        let (origin, quarantined) = src
            .saved_world_state
            .map_or((e.origin, e.quarantined), |(p, quarantined)| {
                (P::from_dvec3(p), quarantined)
            });
        finite(valid_pos(origin))?;
        let bounds = Entry::bounds(src, &e.shapes, origin, pad)?;
        if !e.quarantined || !quarantined {
            self.collect_articulation_wakes(id, Some((src, origin)))?;
            self.commit_wakes()?;
        }
        let e = self.s.trees.get_mut(id)?;
        e.tree.copy_state_uniquely_from(src);
        e.tree.saved_world_state = None;
        e.origin = origin;
        e.cached_aabb = bounds;
        e.sleeping = sleeping;
        e.quarantined = quarantined;
        e.sleep_time = sleep_time;
        self.s.trees.clear_step();
        self.invalidate_link_queries()?;
        Ok(())
    }
}

mod contact;
pub(super) use contact::RigidBodies;
mod coupling;
mod queries;
mod supports;
pub(super) use queries::{LinkSnapshot, LinkView};

impl<P: WorldPos3> Trees<P> {
    pub(super) fn rebase(&mut self, delta: DVec3, pad: f32) -> Res {
        for entry in &mut self.entries {
            entry.origin = P::from_dvec3(host::subtract(entry.origin.to_dvec3(), delta));
            finite(valid_pos(entry.origin))?;
            entry.refresh_aabb(pad)?;
        }
        self.rebuild_links()
    }
}

pub use queries::{QueryTarget3d, UnifiedRayHit3d, UnifiedShapeCastHit3d};

#[test]
fn link_snapshot_shares_publication() {
    use crate::{Base, LinkBody};
    let mut w = World3d::new();
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
        Transform3::IDENTITY,
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(
        link,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut snap = World3dSnapshot::default();
    for _ in 0..3 {
        w.capture_snapshot(&mut snap);
        let published = Arc::clone(&w.s.trees.link_bvh);
        assert!(Arc::strong_count(&published) >= 3);
        w.step(1. / 60.).unwrap();
        w.restore_snapshot(&snap).unwrap();
        assert!(Arc::ptr_eq(&published, &w.s.trees.link_bvh));
        assert!(
            !w.s.trees
                .link_buffers
                .iter()
                .any(|b| Arc::ptr_eq(b, &w.s.trees.link_bvh))
        );
        assert_eq!(before, w.state_digest(DigestMode::ExactInternal).unwrap());
        let mut hits = 0;
        w.s.trees.link_bvh.query_aabb_with(
            Aabb3::new(-Vec3::ONE, Vec3::ONE),
            CollisionFilter::ALL,
            SimdMode::Scalar4,
            |_| hits += 1,
        );
        assert_eq!(hits, 1);
    }
    drop(snap);
    assert_eq!(Arc::strong_count(&w.s.trees.link_bvh), 1);
}
