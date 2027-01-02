use super::*;

// Dense awake indices are valid for exactly one prepared topology. Passive
// writes connect solver rows without becoming wake or sleep dependencies.
#[derive(Default)]
pub(super) struct SolveComponents {
    pub(super) nodes: Vec<Node>,
    pub(super) budgets: SolveBudgets,
    has_kinematics: bool,
    #[cfg(feature = "articulation")]
    pub(super) scope: TreeScope,
}
#[derive(Default, Clone, Copy)]
pub(super) struct Node {
    parent: usize,
    size: usize,
    excluded: bool,
    #[cfg(feature = "articulation")]
    coupled: bool,
    next: usize,
}
// Kinematics synchronize clocks but do not own dynamic writeback. Their
// edges are added only after the dynamic component lists are frozen.
#[derive(Default)]
pub(in crate::world) struct SolveBudgets {
    roots: Vec<usize>,
    requests: Vec<(u32, u32)>,
}
impl SolveBudgets {
    pub(super) fn reserve(&mut self, n: usize) -> Res {
        reserve(&mut self.roots, n)?;
        reserve(&mut self.requests, n)
    }
    pub(in crate::world) fn get(&self, i: usize) -> (u32, u32) {
        self.requests[self.roots[i]]
    }
    pub(in crate::world) fn raise(&mut self, i: usize, steps: u32, iters: u32) -> bool {
        let current = &mut self.requests[self.roots[i]];
        let next = (current.0.max(steps), current.1.max(iters));
        let changed = *current != next;
        *current = next;
        changed
    }
    fn root(&mut self, mut i: usize) -> usize {
        while self.roots[i] != i {
            self.roots[i] = self.roots[self.roots[i]];
            i = self.roots[i];
        }
        i
    }
    fn join(&mut self, [a, b]: [BodySlot; 2]) {
        if a.set_index != SET_AWAKE || b.set_index != SET_AWAKE {
            return;
        }
        let a = self.root(a.local_index as usize);
        let b = self.root(b.local_index as usize);
        self.roots[a.max(b)] = a.min(b);
    }
}
impl SolveComponents {
    fn find(&mut self, mut i: usize) -> usize {
        while i != self.nodes[i].parent {
            let p = self.nodes[i].parent;
            self.nodes[i].parent = self.nodes[p].parent;
            i = self.nodes[i].parent;
        }
        i
    }
    pub(super) fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        contacts: &[ContactEdge],
        joints: &[JointKey],
    ) -> Res {
        self.nodes.clear();
        self.nodes
            .extend((0..s.sets.awake_set.sims.len()).map(|parent| Node {
                parent,
                next: parent,
                size: 1,
                ..Default::default()
            }));
        let edges = contacts
            .iter()
            .map(|c| c.slots)
            .chain(joints.iter().map(|j| j.slots))
            .chain(s.custom.solve_edges(s));
        for pair in edges {
            if pair
                .iter()
                .any(|slot| slot.set_index != SET_AWAKE || slot.body_type() != BodyType::Dynamic)
            {
                continue;
            }
            let [mut a, mut b] = pair.map(|slot| self.find(slot.local_index as usize));
            if a == b {
                continue;
            }
            if self.nodes[a].size < self.nodes[b].size {
                ::core::mem::swap(&mut a, &mut b);
            }
            let next = self.nodes[a].next;
            self.nodes[a].next = self.nodes[b].next;
            self.nodes[b].next = next;
            self.nodes[b].parent = a;
            self.nodes[a].size += self.nodes[b].size;
        }
        for i in 0..self.nodes.len() {
            self.nodes[i].parent = self.find(i);
        }
        for id in s.custom.solver_bodies(s) {
            let slot = s.slot(id)?;
            if slot.set_index == SET_AWAKE {
                let root = self.nodes[slot.local_index as usize].parent;
                self.nodes[root].excluded = true;
            }
        }
        self.has_kinematics = s.sets.awake_set.sims.iter().any(|b| {
            s.slots
                .get(b.id.index as usize)
                .is_some_and(|slot| slot.body_type() == BodyType::Kinematic)
        });
        let budgets = &mut self.budgets;
        budgets.roots.clear();
        budgets
            .roots
            .extend(self.nodes.iter().map(|node| node.parent));
        if self.has_kinematics {
            for pair in contacts
                .iter()
                .map(|c| c.slots)
                .chain(joints.iter().map(|j| j.slots))
            {
                if pair
                    .iter()
                    .any(|slot| slot.body_type() == BodyType::Kinematic)
                {
                    budgets.join(pair);
                }
            }
            for [a, b] in s.custom.kinematic_edges(s) {
                budgets.join([s.slot(a)?, s.slot(b)?]);
            }
            for i in 0..budgets.roots.len() {
                budgets.roots[i] = budgets.root(i);
            }
        }
        Ok(())
    }
    pub(super) fn root(&self, i: usize) -> usize {
        self.nodes[i].parent
    }
    pub(super) fn reset_requests(&mut self, cfg: SolverConfig) {
        self.budgets.requests.clear();
        self.budgets.requests.resize(
            self.nodes.len(),
            (cfg.extra_substeps, cfg.extra_solver_iterations),
        );
    }
}

#[cfg(feature = "articulation")]
#[derive(Default)]
pub(super) struct TreeScope {
    reach: Vec<f32>,
    bounds: Vec<Aabb3>,
    excluded: Vec<bool>,
    pub(super) custom_colors: bool,
}

#[cfg(feature = "articulation")]
impl SolveComponents {
    // Rigid graph edges already join contacts, joints and custom support
    // writes. Mark their roots without joining clocks or iteration budgets.
    pub(super) fn refresh_tree_scope<P: WorldPos3>(&mut self, s: &State<P>, dt: f32) -> Res<bool> {
        let scope = &mut self.scope;
        let awake = s.trees.any_awake();
        if !awake && scope.excluded.is_empty() {
            return Ok(false);
        }
        for node in &mut self.nodes {
            node.coupled = false;
        }
        if awake && !s.sets.awake_set.sims.is_empty() {
            s.trees.solver_envelopes(
                s.config.speculative_distance,
                &mut scope.reach,
                &mut scope.bounds,
            )?;
            // Include even rows deferred until a common clock boundary.
            for id in s.trees.coupled_bodies() {
                let slot = s.slot(id)?;
                if slot.set_index == SET_AWAKE {
                    let root = self.nodes[slot.local_index as usize].parent;
                    self.nodes[root].coupled = true;
                }
            }
            if !scope.bounds.is_empty() {
                for (i, b) in s.sets.awake_set.sims.iter().enumerate() {
                    let root = self.nodes[i].parent;
                    let slot = s.slot(b.id)?;
                    if self.nodes[root].coupled
                        || self.nodes[root].excluded
                        || slot.body_type() != BodyType::Dynamic
                    {
                        continue;
                    }
                    // Bound travel after arbitrary constraint impulses, using
                    // the same cap as Budget::integrate_position. Every fixture
                    // may rotate through its entire COM-relative support ball.
                    let speed = linear_cap(b.motion, slot.flags() & body_flags::IS_BULLET != 0);
                    let mut next = b.head;
                    while let Some(id) = next {
                        let sh = s.shape(id)?;
                        next = sh.next;
                        let d = sh.data();
                        if d.is_sensor || d.shape.is_empty() {
                            continue;
                        }
                        let support = extent(b, d);
                        let error =
                            (b.center.abs() + d.local_transform.p.abs()) * (16. * f32::EPSILON);
                        let half = Vec3::splat((support + speed * dt) * 1.01) + error;
                        let center = b.position.to_dvec3().offset(b.rotation.rotate(b.center));
                        let swept = Aabb3::from_f64_offset(Aabb3::new(-half, half), center);
                        if matches!(d.shape.baked(), Shape3d::HalfSpace(_))
                            || !half.is_finite()
                            || scope.bounds.iter().any(|a| a.intersects(swept))
                        {
                            self.nodes[root].coupled = true;
                            break;
                        }
                    }
                }
            }
        }
        // Compare the actual ownership partition, not coordinates, tree
        // handles or the order in which contacts happened to be discovered.
        let mut changed = false;
        scope.excluded.resize(self.nodes.len(), false);
        for (i, was) in scope.excluded.iter_mut().enumerate() {
            let root = &self.nodes[self.nodes[i].parent];
            let now = root.excluded || root.coupled;
            changed |= now != *was;
            *was = now;
        }
        if !awake {
            scope.excluded.clear();
        }
        Ok(changed)
    }
}

pub(super) const MAX_ISLAND_GROUP_BODIES: usize = 128;

const GLOBAL: usize = usize::MAX;
const UNASSIGNED: usize = GLOBAL - 1;

#[derive(Default)]
pub(super) struct PartitionedIslandPlan<const W: usize> {
    pub(super) built: bool,
    pub(super) count: usize,
    pub(super) global_count: usize,
    pub(super) large: bool,
    pub(super) groups: Vec<IslandGroup<W>>,
    pub(super) order: Vec<usize>,
    pub(super) body_owner: Vec<(usize, usize)>,
    pub(super) contact_order: Vec<usize>,
    pub(super) link_order: Vec<usize>,
}
#[derive(Default)]
pub(super) struct IslandGroup<const W: usize> {
    #[cfg(test)]
    pub(super) fused: bool,
    pub(super) fused_states: u128,
    pub(super) global: Vec<usize>,
    pub(super) modified: bool,
    pub(super) states: Vec<BodyState3d>,
    pub(super) budgets: Vec<Budget>,
    pub(super) free: Vec<(Vec3, Vec3)>,
    pub(super) warm: Vec<BodyState3d>,
    pub(super) samples: Vec<(Vec3, Quat)>,
    pub(super) contacts: Storage<W, Patches<W>>,
    pub(super) spherical: Storage<W, Anchors<W>>,
    pub(super) joints: Storage<W, Joints<W>>,
    pub(super) runs: Vec<Run>,
    contact_work: Vec<Work<'static, W, Patches<W>>>,
    spherical_work: Vec<Work<'static, W, Anchors<W>>>,
    joint_work: Vec<Work<'static, W, Joints<W>>>,
    pub(super) error: Option<PhysicsError>,
}

impl<const W: usize> IslandGroup<W> {
    // Only independent static contacts can enter the fused kernel. Its
    // interface takes owned columns, so lend it one stripe's scratch.
    pub(super) fn fused_capacity(&self, cfg: SolverConfig) -> usize {
        if self.contacts.arena.count != 0
            && cfg.enable_warm_starting
            && !cfg.enable_determinism_log
            && self.spherical.len == 0
            && self.joints.len == 0
            && self.contacts.items[..self.contacts.len]
                .iter()
                .all(|b| !is_dynamic_state(b.states.0[0]) || !is_dynamic_state(b.states.1[0]))
        {
            self.contacts.arena.count
        } else {
            0
        }
    }
    pub(super) fn reserve_refresh(
        &mut self,
        contacts: usize,
        spherical: usize,
        joints: usize,
    ) -> Res {
        reserve(&mut self.contact_work, contacts)?;
        reserve(&mut self.spherical_work, spherical)?;
        reserve(&mut self.joint_work, joints)
    }
}

impl<const W: usize> PartitionedIslandPlan<W> {
    pub(super) fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        topology: &Topology,
        graph: &ConstraintGraph,
    ) -> Res {
        self.built = false;
        self.count = 0;
        self.large = false;
        let sims = &s.sets.awake_set.sims;
        self.global_count = sims.len();
        reserve(&mut self.body_owner, sims.len())?;
        reserve(&mut self.order, sims.len())?;
        self.body_owner.clear();
        self.body_owner.resize(sims.len(), (UNASSIGNED, 0));
        // Mark individual endpoints first. A single marked member excludes
        // the whole dynamic component, including one-ended custom rows.
        let mut exclude = |slot: BodySlot| {
            if slot.set_index == SET_AWAKE {
                self.body_owner[slot.local_index as usize].0 = GLOBAL;
            }
        };
        for (node, (_, slot)) in topology.components.nodes.iter().zip(&topology.awake) {
            let root = topology.components.nodes[node.parent];
            #[cfg(feature = "articulation")]
            let excluded = root.excluded || root.coupled;
            #[cfg(not(feature = "articulation"))]
            let excluded = root.excluded;
            if excluded {
                exclude(*slot);
            }
        }
        for (_, slot) in &topology.awake {
            if slot.body_type() == BodyType::Kinematic {
                exclude(*slot);
            }
        }
        for (color, bucket) in graph.ordered_color_stages() {
            let overflow = matches!(
                color,
                ColorStage::DynamicOverflow | ColorStage::StaticOverflow
            );
            if !overflow && !topology.components.has_kinematics {
                continue;
            }
            for slots in bucket
                .contacts
                .iter()
                .chain(bucket.mesh_contacts.iter().map(|p| &p.0))
                .map(|&k| topology.groups.edges[k as usize].slots)
                .chain(
                    bucket
                        .joints
                        .iter()
                        .map(|&k| topology.joints[k as usize].slots),
                )
            {
                if overflow || slots.iter().any(|s| s.body_type() == BodyType::Kinematic) {
                    for slot in slots {
                        exclude(slot);
                    }
                }
            }
        }
        self.order.clear();
        self.order.extend(0..sims.len());
        if !self.order.is_sorted_by_key(|&i| sims[i].id.raw()) {
            self.order.sort_unstable_by_key(|&i| sims[i].id.raw());
        }
        // The first unvisited member is the component's minimum BodyId.
        // Root numbers and the island graph's linked-list order are immaterial.
        for &i in &self.order {
            if self.body_owner[i].0 != UNASSIGNED {
                continue;
            }
            let components = &topology.components;
            let n = components.nodes[components.root(i)].size;
            if n > 64 {
                self.large = true;
                self.body_owner[i].0 = GLOBAL;
                continue;
            }
            let mut members = [0usize; 64];
            let len = n;
            let mut blocked = false;
            let mut j = i;
            for member in &mut members[..n] {
                *member = j;
                blocked |= self.body_owner[j].0 == GLOBAL;
                j = components.nodes[j].next;
            }
            if blocked {
                for &j in &members[..len] {
                    self.body_owner[j].0 = GLOBAL;
                }
                continue;
            }
            if self.count == 0
                || self.groups[self.count - 1].global.len() + n > MAX_ISLAND_GROUP_BODIES
            {
                if self.groups.len() == self.count {
                    self.groups
                        .try_reserve(1)
                        .map_err(|_| PhysicsError::CapacityExceeded)?;
                    self.groups.push(Default::default());
                }
                let group = &mut self.groups[self.count];
                group.global.clear();
                self.count += 1;
            }
            let group = &mut self.groups[self.count - 1];
            group
                .global
                .try_reserve(len)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            for &j in &members[..len] {
                self.body_owner[j] = (self.count - 1, group.global.len());
                group.global.push(j);
            }
            self.global_count -= n;
        }
        self.built = true;
        Ok(())
    }

    pub(super) fn push(
        &mut self,
        kind: Kind,
        id: usize,
        stage: usize,
        [a, b]: [BodySlot; 2],
        edges: &[ContactEdge],
    ) -> Res<Option<(usize, usize, usize)>> {
        let (ids, n) = owners(a, b);
        let index = self.body_owner[ids[0] as usize].0;
        if index >= self.count {
            return Ok(None);
        }
        debug_assert!(n == 1 || self.body_owner[ids[1] as usize].0 == index);
        let encode = |slot: BodySlot| {
            if slot.set_index == SET_AWAKE {
                encode_dynamic_state(self.body_owner[slot.local_index as usize].1 as u32)
            } else {
                STATIC_DUMMY_ENCODED
            }
        };
        let g = &mut self.groups[index];
        let fresh = g
            .runs
            .last()
            .is_none_or(|r| r.stage != stage || r.kind != kind);
        let new = fresh
            || if kind == Kind::Contact {
                g.contacts.needs_batch(id, edges)
            } else {
                g.runs.last().is_some_and(|r| r.count.is_multiple_of(W))
            };
        macro_rules! push {
            ($storage:ident) => {{
                let end =
                    g.$storage
                        .push_local(id, new, encode(a), encode(b), STATIC_DUMMY_ENCODED)?;
                (end, g.$storage.items[end - 1].len - 1)
            }};
        }
        let (end, lane) = match kind {
            Kind::Contact => push!(contacts),
            Kind::Spherical => push!(spherical),
            _ => push!(joints),
        };
        if fresh {
            g.runs
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            g.runs.push(Run {
                kind,
                stage,
                first: end - 1,
                end,
                count: 0,
                offset: 0,
                grain: 0,
                all_static_a: false,
                all_isotropic: false,
            });
        }
        if let Some(r) = g.runs.last_mut() {
            r.count += 1;
            r.end = end;
        }
        Ok(Some((index, end - 1, lane)))
    }
}

// Split contiguous SIMD batches only. Neither the color proof nor the order of
// successive writes to any owner depends on the scheduler's worker count.
#[derive(Clone, Copy)]
pub(super) struct LargeIslandSplitter {
    workers: usize,
}
impl LargeIslandSplitter {
    pub(super) fn new(large: bool, scheduler: &dyn TaskScheduler) -> Self {
        Self {
            workers: if large {
                scheduler.worker_count().clamp(1, 16)
            } else {
                1
            },
        }
    }
    pub(super) fn preparation(self, batches: usize, fallback: usize) -> (TaskKind, usize) {
        if self.workers > 1 && batches > 1 {
            (TaskKind::IslandSplit, batches.div_ceil(self.workers * 2))
        } else {
            (TaskKind::SolverGang, fallback)
        }
    }
    pub(super) fn grain<const W: usize>(self, r: &Run) -> usize {
        let default = if r.kind == Kind::Spherical { 128 } else { 32 };
        if self.workers <= 1 {
            return default;
        }
        ((r.end - r.first).div_ceil(self.workers * 2) * W).clamp(W, default)
    }
}

impl<const W: usize> IslandGroup<W>
where
    Width<W>: LaneDispatch<W>,
{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        broad: &Broad,
        prep: &Preparation,
        budget: &[Budget],
        tracks: &Tracks,
        combiners: hooks::MaterialCombiners,
        level: SimdLevel,
        mut extra: ExtraSlices<'_, W>,
        scratch: &mut ExtraArena<W>,
    ) -> Res {
        let awake = &s.sets.awake_set;
        let cfg = s.config;
        let paths = s.paths.as_ref();
        self.states.clear();
        self.budgets.clear();
        let mut samples = 0;
        for &i in &self.global {
            self.states.push(awake.states[i]);
            self.budgets.push(budget[i]);
            if budget[i].sample {
                samples += budget[i].steps as usize;
            }
        }
        if cfg.enable_sleeping {
            self.free
                .resize(self.global.len(), (Vec3::ZERO, Vec3::ZERO));
        }
        let sample = samples != 0;
        debug_assert!(!sample || !tracks.offsets.is_empty());
        if sample {
            self.samples.resize(samples, (Vec3::ZERO, Quat::IDENTITY));
        }
        let mut endpoint = prep.batch_endpoints();
        macro_rules! prepare {
            ($batches:expr) => {
                for mut batch in $batches {
                    if !broad.override_pool.is_empty() {
                        self.modified |= batch.prepare::<P, true>(
                            s,
                            broad,
                            budget,
                            prep,
                            combiners,
                            false,
                            &mut endpoint,
                        )?;
                    } else {
                        batch.prepare::<P, false>(
                            s,
                            broad,
                            budget,
                            prep,
                            combiners,
                            false,
                            &mut endpoint,
                        )?;
                    }
                }
            };
        }
        #[cfg(test)]
        {
            self.fused = false;
        }
        // Only groups that consume an override must opt out of the fused solver.
        self.modified = false;
        let use_scratch = self.fused_capacity(cfg) != 0;
        let columns = if use_scratch {
            scratch.slices()
        } else {
            extra.reborrow()
        };
        prepare!(self.contacts.work_in(0..self.contacts.len, columns));
        prepare!(self.spherical.anchor_work(0..self.spherical.len));
        prepare!(self.joints.anchor_work(0..self.joints.len));
        self.fused_states = 0;
        if use_scratch || extra.hot.is_empty() {
            if use_scratch {
                ::core::mem::swap(&mut self.contacts.arena.extra, scratch);
            }
            <Width<W> as LaneDispatch<W>>::fuse(level, self, cfg);
            if use_scratch {
                ::core::mem::swap(&mut self.contacts.arena.extra, scratch);
                // Return every live column, including any unfused batches
                // still needed by the staged passes and ordered writeback.
                for batch in &self.contacts.items[..self.contacts.len] {
                    let span = batch.data.range();
                    extra.hot[span.clone()]
                        .swap_with_slice(&mut scratch.extra_patches[span.clone()]);
                    extra.cold[span.clone()].swap_with_slice(&mut scratch.extra_cold[span]);
                }
            }
            if self.fused_states.count_ones() as usize == self.states.len() {
                return Ok(());
            }
        }
        solve_prepared(level, self, cfg, paths, sample, extra);
        Ok(())
    }
}

pub(super) struct LocalRows<'a, const W: usize> {
    contacts: WorkList<'a, W, Patches<W>>,
    spherical: WorkList<'a, W, Anchors<W>>,
    joints: WorkList<'a, W, Joints<W>>,
    runs: &'a [Run],
    states: &'a mut [BodyState3d],
    fused_states: u128,
    cfg: SolverConfig,
    paths: &'a crate::path::PathRegistry,
}

fn solve_prepared<const W: usize>(
    level: SimdLevel,
    group: &mut IslandGroup<W>,
    cfg: SolverConfig,
    paths: &crate::path::PathRegistry,
    sample: bool,
    extra: ExtraSlices<'_, W>,
) where
    Width<W>: LaneDispatch<W>,
{
    let bounce = group.contacts.items[..group.contacts.len]
        .iter()
        .any(|b| b.bounce);
    let steps = group.budgets.iter().map(|r| r.steps).max().unwrap_or(0);
    let iters = group.budgets.iter().map(|r| r.iters).max().unwrap_or(1);
    // Each work list borrows a disjoint set of batches for the entire solve.
    // Refresh and all passes reuse the same views across substeps.
    let mut rows = LocalRows {
        contacts: WorkList::reserved(
            &mut group.contact_work,
            group.contacts.work_in(0..group.contacts.len, extra),
        ),
        spherical: WorkList::reserved(
            &mut group.spherical_work,
            group.spherical.anchor_work(0..group.spherical.len),
        ),
        joints: WorkList::reserved(
            &mut group.joint_work,
            group.joints.anchor_work(0..group.joints.len),
        ),
        runs: &group.runs,
        states: &mut group.states,
        fused_states: group.fused_states,
        cfg,
        paths,
    };
    for step in 0..steps {
        for (i, (v, r)) in rows.states.iter_mut().zip(&mut group.budgets).enumerate() {
            if step < r.steps && group.fused_states & (1 << i) == 0 {
                r.integrate_velocity(v);
                if cfg.enable_sleeping && step + 1 == r.steps {
                    group.free[i] = (v.lin_vel, v.ang_vel);
                }
            }
        }
        if cfg.enable_restitution_propagation && bounce {
            for i in 0..cfg.restitution_iterations {
                <Width<W> as LaneDispatch<W>>::local_pass(
                    level,
                    &mut rows,
                    Pass::Propagate,
                    step,
                    i,
                );
            }
        }
        if cfg.enable_warm_starting {
            <Width<W> as LaneDispatch<W>>::local_pass(level, &mut rows, Pass::Warm, step, 0);
        }
        if step == 0 {
            sanitize(rows.states);
            if cfg.enable_determinism_log {
                group.warm.clear();
                group.warm.extend_from_slice(rows.states);
            }
        }
        for i in 0..iters {
            <Width<W> as LaneDispatch<W>>::local_pass(level, &mut rows, Pass::Push, step, i);
        }
        let mut rotated = false;
        let mut offset = 0;
        for (i, (v, r)) in rows.states.iter_mut().zip(&mut group.budgets).enumerate() {
            if step < r.steps && group.fused_states & (1 << i) == 0 {
                if r.integrate_position(v) && r.rotating {
                    rotated |= r.refresh_inertia(v, step + 1);
                }
                if sample && r.sample {
                    group.samples[offset + step as usize] = (v.delta_pos, v.delta_rot);
                }
            }
            if r.sample {
                offset += r.steps as usize;
            }
        }
        if rotated {
            macro_rules! refresh {
                ($storage:ident, $dispatch:ident) => {
                    if !rows.$storage.entries.is_empty() {
                        <Width<W> as LaneDispatch<W>>::$dispatch(
                            level,
                            &group.budgets,
                            &mut rows.$storage.entries,
                            step + 1,
                        );
                    }
                };
            }
            refresh!(contacts, refresh_contacts);
            refresh!(spherical, refresh_spherical);
            refresh!(joints, refresh_joints);
        }
        for i in 0..iters {
            <Width<W> as LaneDispatch<W>>::local_pass(level, &mut rows, Pass::Relax, step, i);
        }
        if bounce && !cfg.enable_restitution_propagation {
            <Width<W> as LaneDispatch<W>>::local_pass(level, &mut rows, Pass::Finish, step, 0);
        }
        <Width<W> as LaneDispatch<W>>::local_pass(level, &mut rows, Pass::Finish, step, 1);
    }
    for (v, r) in rows.states.iter_mut().zip(&group.budgets) {
        r.finish_motion(v);
    }
}

// Keep the gather and the arithmetic in the same target-feature boundary.
// An out-of-line closure around batch.run would spill every AVX register.
struct LocalPass<'a, 'work, const W: usize, const PASS: u8> {
    group: &'a mut LocalRows<'work, W>,
    step: u32,
    iter: u32,
}
impl<const W: usize, const PASS: u8> SimdDispatch for LocalPass<'_, '_, W, PASS> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        if S::LANES != W {
            return;
        }
        let pass = decode_pass(PASS);
        let Self {
            group: g,
            step,
            iter,
        } = self;
        let cfg = g.cfg;
        let paths = g.paths;
        let states = ::core::cell::Cell::from_mut(&mut *g.states).as_slice_of_cells();
        let io = |indices| LocalIo { states, indices };
        for r in g.runs {
            let range = r.first..r.end;
            if r.kind == Kind::Contact {
                for b in &mut g.contacts.entries[range] {
                    if independent_static::selected(b.batch, g.fused_states) {
                        continue;
                    }
                    let (mut x, mut y) = (io(b.batch.states.0), io(b.batch.states.1));
                    macro_rules! contact {
                        ($mass:ty) => {
                            if b.batch.static_a {
                                b.run_contact::<S, $mass, StaticSideA, PASS, _, _>(
                                    s,
                                    &mut DummyIo,
                                    &mut y,
                                    step,
                                    iter,
                                    cfg,
                                );
                            } else {
                                b.run_contact::<S, $mass, DynSideA<S, $mass>, PASS, _, _>(
                                    s, &mut x, &mut y, step, iter, cfg,
                                );
                            }
                        };
                    }
                    if b.batch.isotropic {
                        contact!(IsoMass<S>);
                    } else {
                        contact!(FullMass<S>);
                    }
                }
            } else if PASS != Pass::Finish as u8 && PASS != Pass::Propagate as u8 {
                macro_rules! joints {
                    ($storage:ident) => {
                        for b in &mut g.$storage.entries[range] {
                            b.run(
                                s,
                                &mut io(b.batch.states.0),
                                &mut io(b.batch.states.1),
                                pass,
                                step,
                                iter,
                                cfg,
                                paths,
                            );
                        }
                    };
                }
                if r.kind == Kind::Spherical {
                    joints!(spherical);
                } else {
                    joints!(joints);
                }
            }
        }
    }
}

#[inline(always)]
fn run_local_w4<F: SimdDispatch<Output = ()>>(level: SimdLevel, f: F) {
    dispatch_simd_w4(level, f);
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn run_local_w8<F: SimdDispatch<Output = ()>>(_level: SimdLevel, f: F) {
    let _ = dispatch_simd_w8(f);
}

macro_rules! dispatch_local_pass {
    ($runner:ident, $level:expr, $W:literal, $group:expr, $pass:expr, $step:expr, $iter:expr) => {{
        macro_rules! go {
            ($phase:ident) => {
                $runner(
                    $level,
                    LocalPass::<$W, { Pass::$phase as u8 }> {
                        group: $group,
                        step: $step,
                        iter: $iter,
                    },
                )
            };
        }
        match $pass {
            Pass::Warm => go!(Warm),
            Pass::Push => go!(Push),
            Pass::Relax => go!(Relax),
            Pass::Finish => go!(Finish),
            Pass::Propagate => go!(Propagate),
        }
    }};
}

pub(super) fn run_local_pass_4(
    level: SimdLevel,
    group: &mut LocalRows<'_, 4>,
    pass: Pass,
    step: u32,
    iter: u32,
) {
    dispatch_local_pass!(run_local_w4, level, 4, group, pass, step, iter);
}

pub(super) fn fuse_4(level: SimdLevel, group: &mut IslandGroup<4>, cfg: SolverConfig) {
    group.fused_states = independent_static::eligible(group, cfg);
    if group.fused_states != 0 {
        run_local_w4(
            level,
            independent_static::IndependentStaticBatch { group, cfg },
        );
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(super) fn run_local_pass_8(group: &mut LocalRows<'_, 8>, pass: Pass, step: u32, iter: u32) {
    dispatch_local_pass!(run_local_w8, SimdLevel::Avx2, 8, group, pass, step, iter);
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(super) fn fuse_8(group: &mut IslandGroup<8>, cfg: SolverConfig) {
    group.fused_states = independent_static::eligible(group, cfg);
    if group.fused_states != 0 {
        run_local_w8(
            SimdLevel::Avx2,
            independent_static::IndependentStaticBatch { group, cfg },
        );
    }
}
