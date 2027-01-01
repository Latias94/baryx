use super::*;

impl<const W: usize> Storage<W, Patches<W>> {
    fn layout(&mut self, edges: &[ContactEdge]) -> Res {
        for batch in &mut self.items[..self.len] {
            let p = &mut batch.data;
            p.extra_len = 0;
            // Flat arena per SIMD batch, shared by every lane. Retain its high
            // water mark across repacks and reset live columns exactly once.
            let mut capacity = 0;
            for &id in &batch.ids[..batch.len] {
                let edge = &edges[id];
                capacity = capacity.max(edge.capacity - 1);
                p.extra_len = p.extra_len.max(edge.patches - 1);
            }
            if p.extra.len() < capacity {
                reserve(&mut p.extra, capacity)?;
                p.extra.resize_with(capacity, || Patch {
                    cold: Some(Box::default()),
                    ..Default::default()
                });
            }
        }
        Ok(())
    }

    pub(super) fn needs_batch(&self, k: usize, edges: &[ContactEdge]) -> bool {
        let last = &self.items[self.len - 1];
        last.len == W || edges[last.ids[0]].bucket() != edges[k].bucket()
    }
}

fn map_contact(
    reverse: &mut [Writeback],
    order: &mut Vec<usize>,
    t: &Topology,
    k: usize,
    group: usize,
    batch: usize,
    lane: usize,
) {
    for m in t.groups.members(&t.groups.edges[k]) {
        order.push(m.pair);
        reverse[m.pair] = Writeback {
            group,
            batch,
            lane,
            first_patch: m.first_patch,
            patch_count: t.contacts[m.pair].count,
            flipped: m.flipped,
            valid: None,
        };
    }
}

impl<const W: usize, D: Default> Storage<W, D> {
    fn reserve_batches(&mut self, slots: usize, prepare: impl Fn(&mut D)) -> Res {
        reserve(&mut self.items, slots)?;
        while self.items.len() < slots {
            self.items.push(Batch::default());
        }
        for batch in &mut self.items[..slots] {
            batch.a.ensure_extra();
            batch.b.ensure_extra();
            prepare(&mut batch.data);
        }
        Ok(())
    }
}

impl<const W: usize> Anchors<W> {
    fn reserve_columns(&mut self) {
        self.soft_cols.get_or_insert_with(Box::default);
        self.peaks.get_or_insert_with(Box::default);
    }
}

impl<const W: usize> Patches<W> {
    fn reserve_columns(&mut self) {
        self.first.cold.get_or_insert_with(Box::default);
        for patch in &mut self.extra {
            patch.cold.get_or_insert_with(Box::default);
        }
    }
}

impl<const W: usize> Pack<W> {
    pub(super) fn reserve(&mut self, pairs: usize) -> Res {
        reserve(&mut self.bucket_order, pairs)?;
        reserve(&mut self.reverse, pairs)?;
        reserve(&mut self.reverse_links, pairs)?;
        // Overflow colors preserve insertion order and can require one batch
        // per constraint, even on a wide backend. Kinds may alternate too.
        reserve(&mut self.runs, pairs.saturating_mul(2))?;
        reserve(&mut self.run_bad, pairs.saturating_mul(2))?;
        self.contacts
            .reserve_batches(pairs, Patches::reserve_columns)?;
        self.spherical
            .reserve_batches(pairs, Anchors::reserve_columns)?;
        self.joints
            .reserve_batches(pairs, |j| j.anchors.reserve_columns())?;
        self.verified
            .rebuild(|indices| reserve(indices, pairs.saturating_mul(3)))?;
        reserve(&mut self.islands.contact_order, pairs)?;
        reserve(&mut self.islands.link_order, pairs)
    }

    fn reserve_groups(&mut self, bodies: usize, pairs: usize) -> Res {
        reserve(&mut self.islands.order, bodies)?;
        reserve(&mut self.islands.body_owner, bodies)?;
        if bodies == 0 {
            return Ok(());
        }
        // Each completed group has at least 65 bodies since components have at most 64.
        let count = bodies.div_ceil(65);
        let rows = (pairs.div_ceil(bodies.div_ceil(128)) + 128).min(pairs);

        reserve(&mut self.islands.groups, count)?;
        while self.islands.groups.len() < count {
            self.islands.groups.push(Default::default());
        }
        for group in &mut self.islands.groups[..count] {
            reserve(&mut group.global, 128)?;
            reserve(&mut group.states, 128)?;
            reserve(&mut group.budgets, 128)?;
            reserve(&mut group.free, 128)?;
            reserve(&mut group.warm, 128)?;
            reserve(&mut group.samples, 128 * 16)?;
            reserve(&mut group.runs, 33 * 7)?;
            let slots = rows.div_ceil(W);
            group
                .contacts
                .reserve_batches((slots + 33).min(rows), Patches::reserve_columns)?;
            group
                .spherical
                .reserve_batches((slots + 33).min(rows), Anchors::reserve_columns)?;
            group
                .joints
                .reserve_batches((slots + 33 * 5).min(rows), |j| j.anchors.reserve_columns())?;
        }
        Ok(())
    }
}

impl Scratch {
    pub(in crate::world) fn reserve_groups(
        &mut self,
        bodies: usize,
        pairs: usize,
        mode: SimdMode,
    ) -> Res {
        #[cfg(target_arch = "x86_64")]
        if SimdLevel::resolve(mode) == SimdLevel::Avx2 {
            return self.w8.reserve_groups(bodies, pairs);
        }
        let _ = mode;
        self.w4.reserve_groups(bodies, pairs)
    }
}

pub(super) struct Pack<const W: usize> {
    pub(super) islands: PartitionedIslandPlan<W>,
    bucket_order: Vec<u32>,
    pub(super) reverse: Vec<Writeback>,
    pub(super) reverse_links: Vec<LinkWriteback>,
    pub(super) run_bad: Vec<::core::sync::atomic::AtomicU8>,
    pub(super) planned: bool,
    pub(super) any_bounce: bool,
    pub(super) breakable_count: usize,
    pub(super) contacts: Storage<W, Patches<W>>,
    pub(super) spherical: Storage<W, Anchors<W>>,
    pub(super) joints: Storage<W, Joints<W>>,

    pub(super) verified: VerifiedColorTable<W>,
    pub(super) stages: [Stage; 33],
    pub(super) runs: Vec<Run>,
}
impl<const W: usize> Default for Pack<W> {
    fn default() -> Self {
        Self {
            islands: Default::default(),
            planned: false,
            any_bounce: false,
            breakable_count: 0,
            bucket_order: Vec::new(),
            reverse: Vec::new(),
            reverse_links: Vec::new(),
            run_bad: Vec::new(),
            contacts: Default::default(),
            spherical: Default::default(),
            joints: Default::default(),

            verified: VerifiedColorTable::default(),
            stages: [Stage::default(); 33],
            runs: Vec::new(),
        }
    }
}

impl<const W: usize> Pack<W> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        graph: &ConstraintGraph,
        broad: &Broad,
        budget: &[Budget],
        scheduler: &dyn TaskScheduler,
        prep: &Preparation,
        combiners: hooks::MaterialCombiners,
    ) -> Res {
        let rebuild = !self.planned;
        if rebuild {
            let groups = &prep.topology.groups;
            let edges = &groups.edges;
            reserve(&mut self.bucket_order, edges.len())?;
            reserve(&mut self.reverse, s.contacts.pairs.len())?;
            reserve(&mut self.islands.contact_order, s.contacts.pairs.len())?;
            self.reverse.clear();
            self.reverse.resize(
                s.contacts.pairs.len(),
                Writeback {
                    group: usize::MAX,
                    batch: usize::MAX,
                    lane: 0,
                    first_patch: 0,
                    patch_count: 0,
                    flipped: false,
                    valid: None,
                },
            );
            self.reverse_links.clear();
            self.reverse_links.resize(
                s.links.len(),
                LinkWriteback {
                    group: usize::MAX,
                    batch: usize::MAX,
                    lane: 0,
                    spherical: false,
                },
            );
            self.islands.contact_order.clear();
            self.islands.link_order.clear();
            let mut total_indices = 0usize;
            self.runs.clear();
            self.contacts.len = 0;
            self.contacts.active = 0;
            self.spherical.len = 0;
            self.spherical.active = 0;
            self.joints.len = 0;
            self.joints.active = 0;
            for (idx, (stage, bucket)) in graph.ordered_color_stages().enumerate() {
                let overflow = matches!(
                    stage,
                    ColorStage::DynamicOverflow | ColorStage::StaticOverflow
                );
                let start = total_indices;
                let mut fresh = true;
                let joint_rows = Kind::partition(&bucket.joints, &prep.topology, overflow);
                // Only disjoint colors may be permuted. Overflow stays serial.
                let order = |&id: &u32| (edges[id as usize].bucket(), id);
                let ids = if overflow || bucket.contacts.is_sorted_by_key(order) {
                    &bucket.contacts
                } else {
                    self.bucket_order.clone_from(&bucket.contacts);
                    self.bucket_order.sort_unstable_by_key(order);
                    &self.bucket_order
                };
                for (kind, k) in ids
                    .iter()
                    .map(|&i| (Kind::Contact, i as usize))
                    .chain(joint_rows)
                {
                    let slots = if kind == Kind::Contact {
                        edges[k].slots
                    } else {
                        self.islands.link_order.push(k);
                        prep.topology.joints[k].slots
                    };
                    if self.islands.count != 0
                        && let Some((group, batch, lane)) =
                            self.islands.push(kind, k, idx, slots, edges)
                    {
                        if kind == Kind::Contact {
                            map_contact(
                                &mut self.reverse,
                                &mut self.islands.contact_order,
                                &prep.topology,
                                k,
                                group,
                                batch,
                                lane,
                            );
                        } else {
                            self.reverse_links[k] = LinkWriteback {
                                group,
                                batch,
                                lane,
                                spherical: kind == Kind::Spherical,
                            };
                        }
                        continue;
                    }
                    let next = fresh || self.runs.last().is_none_or(|r| r.kind != kind);
                    let new = next
                        || overflow
                        || if kind == Kind::Contact {
                            self.contacts.needs_batch(k, edges)
                        } else {
                            self.runs.last().is_some_and(|r| r.count.is_multiple_of(W))
                        };
                    let end = match kind {
                        Kind::Contact => self.contacts.push(k, new),
                        Kind::Spherical => self.spherical.push(k, new),
                        _ => self.joints.push(k, new),
                    };
                    let batch = end - 1;
                    let group = usize::MAX;
                    if kind == Kind::Contact {
                        map_contact(
                            &mut self.reverse,
                            &mut self.islands.contact_order,
                            &prep.topology,
                            k,
                            group,
                            batch,
                            self.contacts.items[batch].len - 1,
                        );
                    } else {
                        let spherical = kind == Kind::Spherical;
                        let lane = if spherical {
                            self.spherical.items[batch].len
                        } else {
                            self.joints.items[batch].len
                        } - 1;
                        self.reverse_links[k] = LinkWriteback {
                            group,
                            batch,
                            lane,
                            spherical,
                        };
                    }
                    if next {
                        self.runs.push(Run {
                            kind,
                            first: end - 1,
                            end,
                            count: 0,
                            stage: idx,
                            offset: total_indices - start,
                            grain: 0,
                            all_static_a: false,
                            all_isotropic: false,
                        });
                    }
                    let run_idx = self.runs.len() - 1;
                    if new {
                        match kind {
                            Kind::Contact => self.contacts.items[end - 1].run_idx = run_idx,
                            Kind::Spherical => self.spherical.items[end - 1].run_idx = run_idx,
                            _ => self.joints.items[end - 1].run_idx = run_idx,
                        }
                    }
                    let run = self.runs.last_mut().ok_or(BAD)?;
                    run.count += 1;
                    run.end = end;
                    fresh = false;
                    if new {
                        total_indices += 1;
                    }
                }
                self.stages[idx] = Stage {
                    start,
                    end: total_indices,
                    overflow,
                };
            }
            self.contacts.layout(edges)?;
            for g in &mut self.islands.groups[..self.islands.count] {
                g.contacts.layout(edges)?;
            }
            while self.run_bad.len() < self.runs.len() {
                self.run_bad.push(::core::sync::atomic::AtomicU8::new(0));
            }
            self.run_bad.truncate(self.runs.len());
            self.verified.rebuild(|indices| {
                indices.clear();
                indices.resize(total_indices, ([0; W], [0; W]));
                Ok(())
            })?;
        }
        for flag in &mut self.run_bad {
            *flag.get_mut() = 0;
        }
        let any_bounce = ::core::sync::atomic::AtomicBool::new(false);
        let breakable_total = ::core::sync::atomic::AtomicUsize::new(0);
        let splitter = LargeIslandSplitter::new(self.islands.large, scheduler);
        let run_bad = &self.run_bad;
        macro_rules! fill {
            ($storage:ident, $track_runs:expr, $track_bounce:expr, $track_break:expr) => {{
                let batches = &mut self.$storage.items[..self.$storage.len];
                let prepare = if broad.override_pool.is_empty() {
                    Batch::<W, _>::prepare::<P, false>
                } else {
                    Batch::<W, _>::prepare::<P, true>
                };
                let chunk = if self.$storage.active <= 64
                    || self.$storage.active < s.config.min_parallel_color_constraints
                {
                    batches.len().max(1)
                } else {
                    64 / W
                };
                let (kind, chunk) = splitter.preparation(batches.len(), chunk);
                let any_err = ::core::sync::atomic::AtomicBool::new(false);
                for_each_dense_chunk(batches, chunk, kind, scheduler, |_, batches| {
                    let mut endpoint = prep.batch_endpoints();
                    let mut local_err = false;
                    let mut local_bounce = false;
                    let mut local_break = 0usize;
                    let mut cur_run = usize::MAX;
                    let mut cur_bad = 0u8;
                    for batch in batches {
                        batch.error = prepare(
                            batch,
                            s,
                            broad,
                            budget,
                            prep,
                            combiners,
                            rebuild,
                            &mut endpoint,
                        )
                        .err();
                        local_err |= batch.error.is_some();
                        if $track_bounce {
                            local_bounce |= batch.bounce;
                        }
                        if $track_runs {
                            let bad = (!batch.static_a as u8) | ((!batch.isotropic as u8) << 1);
                            if batch.run_idx == cur_run {
                                cur_bad |= bad;
                            } else {
                                if cur_bad != 0 {
                                    run_bad[cur_run]
                                        .fetch_or(cur_bad, ::core::sync::atomic::Ordering::Relaxed);
                                }
                                cur_run = batch.run_idx;
                                cur_bad = bad;
                            }
                        }
                        if $track_break {
                            local_break += batch.breakable_lanes();
                        }
                    }
                    if $track_runs && cur_bad != 0 {
                        run_bad[cur_run].fetch_or(cur_bad, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    if $track_bounce && local_bounce {
                        any_bounce.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    if $track_break && local_break != 0 {
                        breakable_total
                            .fetch_add(local_break, ::core::sync::atomic::Ordering::Relaxed);
                    }
                    if local_err {
                        any_err.store(true, ::core::sync::atomic::Ordering::Relaxed);
                    }
                })?;
                if any_err.load(::core::sync::atomic::Ordering::Relaxed)
                    && let Some(err) = batches.iter().find_map(|b| b.error)
                {
                    return Err(err);
                }
            }};
        }
        fill!(contacts, true, true, false);
        fill!(spherical, true, false, true);
        fill!(joints, false, false, true);
        self.any_bounce = any_bounce.load(::core::sync::atomic::Ordering::Relaxed);
        self.breakable_count = breakable_total.load(::core::sync::atomic::Ordering::Relaxed);
        for (ri, r) in self.runs.iter_mut().enumerate() {
            // The scheduler can change on a reused plan. Resolve once per run,
            // outside the substep and iteration loops.
            r.grain = splitter.grain::<W>(r);
            if r.kind == Kind::Contact || r.kind == Kind::Spherical {
                let bad = *self.run_bad[ri].get_mut();
                let non_empty = r.end > r.first;
                r.all_static_a = non_empty && (bad & 1) == 0;
                r.all_isotropic = non_empty && (bad & 2) == 0;
            }
        }
        if rebuild {
            let contacts = &self.contacts.items[..self.contacts.len];
            let spherical = &self.spherical.items[..self.spherical.len];
            let joints = &self.joints.items[..self.joints.len];
            let stages = &self.stages;
            let runs = &self.runs;
            self.verified.rebuild(|indices| {
                for r in runs {
                    let start = stages[r.stage].start + r.offset;
                    match r.kind.storage() {
                        Kind::Contact => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&contacts[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                        Kind::Spherical => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&spherical[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                        _ => {
                            for (dst, batch) in
                                indices[start..].iter_mut().zip(&joints[r.first..r.end])
                            {
                                *dst = batch.states;
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }
        self.planned = true;
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn reserved_batches_include_cold_columns_and_local_plans() {
    fn check<const W: usize>() {
        let mut pack = Pack::<W>::default();
        let pairs = 513 * W;
        pack.reserve(pairs).unwrap();
        pack.reserve_groups(512, pairs).unwrap();
        for contacts in [&pack.contacts, &pack.islands.groups[0].contacts] {
            assert!(!contacts.items.is_empty());
            assert!(contacts.items.iter().all(|b| b.a.extra.is_some()
                && b.b.extra.is_some()
                && b.data.first.cold.is_some()));
        }
        assert!(pack.contacts.items.len() > 512 && pack.joints.items.len() > 128);
        for spherical in [&pack.spherical, &pack.islands.groups[0].spherical] {
            assert!(!spherical.items.is_empty());
            assert!(spherical.items.iter().all(|b| b.a.extra.is_some()
                && b.b.extra.is_some()
                && b.data.soft_cols.is_some()
                && b.data.peaks.is_some()));
        }
        for joints in [&pack.joints, &pack.islands.groups[0].joints] {
            assert!(
                joints
                    .items
                    .iter()
                    .all(|b| b.data.anchors.soft_cols.is_some() && b.data.anchors.peaks.is_some())
            );
        }
        pack.verified
            .rebuild(|indices| {
                assert!(indices.capacity() >= pairs * 3);
                Ok(())
            })
            .unwrap();
    }
    check::<4>();
    check::<8>();
}

// A prefix is reusable iff every input to the greedy algorithm up to its
// boundary is identical, including dense indices and generational endpoint identities.
// A checkpoint contains both the masks and all ordered buckets. Never patch
// a color in isolation: its first free bit may affect every subsequent row.
#[derive(Clone, Copy, PartialEq)]
struct ColorInput {
    owners: [u32; 2],
    count: usize,
    kind: Kind,
    index: u32,
    bodies: [BodyId; 2],
    slots: [BodySlot; 2],
}
#[derive(Default)]
pub(super) struct CanonicalColors {
    inputs: Vec<ColorInput>,
    checkpoint: ConstraintGraph,
    split: usize,
    valid: bool,
}
impl CanonicalColors {
    pub(super) fn reserve(&mut self, pairs: usize) -> Res {
        reserve(&mut self.inputs, pairs.saturating_mul(2))
    }
    pub(super) fn invalidate(&mut self) {
        self.valid = false;
    }
    pub(super) fn len(&self) -> usize {
        self.inputs.len()
    }
    pub(super) fn update(
        &mut self,
        graph: &mut ConstraintGraph,
        t: &Topology,
        cacheable: bool,
    ) -> Res<usize> {
        reserve(
            &mut self.inputs,
            t.groups.edges.len().saturating_add(t.joints.len()),
        )?;
        let old = self.inputs.len();
        let mut prefix = if ::core::mem::take(&mut self.valid) && cacheable {
            old
        } else {
            0
        };
        let mut len = 0;
        let mut add = |kind, index, slots: [BodySlot; 2], bodies| {
            let (owners, count) = owners(slots[0], slots[1]);
            if count != 0 {
                let row = ColorInput {
                    owners,
                    count,
                    kind,
                    index: index as u32,
                    bodies,
                    slots,
                };
                if !match_entry(&mut self.inputs, len, row) {
                    prefix = prefix.min(len);
                }
                len += 1;
            }
        };
        for (i, edge) in t.groups.edges.iter().enumerate() {
            add(Kind::Contact, i, edge.slots, edge.bodies);
        }
        for (i, p) in t.joints.iter().enumerate() {
            if p.slots.iter().all(|slot| slot.set_index < SET_DISABLED) {
                add(Kind::Joint, i, p.slots, p.bodies);
            }
        }
        self.inputs.truncate(len);
        prefix = prefix.min(len);
        let start = if prefix == old && old != 0 {
            old
        } else if self.split != 0 && prefix >= self.split {
            self.checkpoint.copy_into(graph);
            self.split
        } else {
            graph.clear_for_awake_set(t.awake.len());
            self.split = 0;
            0
        };
        // Keep a single midpoint for deletions and replacements near the tail.
        // Appends can continue directly from the previous complete graph.
        let middle = len / 2;
        for (i, row) in self.inputs.iter().enumerate().skip(start) {
            if cacheable
                && i == middle
                && i > self.split
                && (self.split == 0 || i >= self.split * 2)
            {
                graph.copy_into(&mut self.checkpoint);
                self.split = i;
            }
            let ids = &row.owners[..row.count];
            if row.kind == Kind::Joint {
                graph.try_add_joint(row.index, ids)?;
            } else {
                graph.try_add_contact(row.index, ids)?;
            }
        }
        self.valid = cacheable;
        Ok(start)
    }
}
