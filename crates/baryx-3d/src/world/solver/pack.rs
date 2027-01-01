use super::*;

fn reserve_cold<T>(values: &mut Vec<T>, count: usize) -> Res {
    if count > values.capacity() {
        let additional = count - values.len();
        #[cfg(test)]
        let additional = requested(Fault::Cold, additional);
        values
            .try_reserve(additional)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
    }
    Ok(())
}
fn grow<T: Default>(values: &mut Vec<T>, count: usize) {
    if values.len() < count {
        values.resize_with(count, T::default);
    }
}
impl<const W: usize, D: Rows<W>> Storage<W, D> {
    fn reserve_items(&mut self, count: usize) -> Res {
        reserve(&mut self.items, count)?;
        reserve_cold(&mut self.masses, count)?;
        grow(&mut self.items, count);
        grow(&mut self.masses, count);
        Ok(())
    }
}
impl<const W: usize> Patches<W> {
    pub(super) fn range(&self) -> ::core::ops::Range<usize> {
        let start = self.extra_start as usize;
        start..start + self.extra_len as usize
    }
}
impl<const W: usize> Storage<W, Patches<W>> {
    fn reserve_batches(&mut self, count: usize) -> Res {
        reserve_cold(&mut self.arena.first_cold, count)?;
        self.reserve_items(count)?;
        grow(&mut self.arena.first_cold, count);
        Ok(())
    }
    pub(super) fn work(
        &mut self,
        range: ::core::ops::Range<usize>,
    ) -> impl ExactSizeIterator<Item = Work<'_, W, Patches<W>>> {
        contact_views(
            &mut self.items,
            &mut self.masses,
            &mut self.arena.first_cold,
            self.arena.extra.slices(),
            range,
        )
    }
    pub(super) fn work_in<'a>(
        &'a mut self,
        range: ::core::ops::Range<usize>,
        extra: ExtraSlices<'a, W>,
    ) -> impl ExactSizeIterator<Item = Work<'a, W, Patches<W>>> {
        contact_views(
            &mut self.items,
            &mut self.masses,
            &mut self.arena.first_cold,
            extra,
            range,
        )
    }
    pub(super) fn needs_batch(&self, k: usize, edges: &[ContactEdge]) -> bool {
        let last = &self.items[self.len - 1];
        last.len == W || edges[last.ids[0]].bucket() != edges[k].bucket()
    }
}

#[derive(Default)]
pub(super) struct ExtraSlices<'a, const W: usize> {
    pub(super) hot: &'a mut [Patch<W>],
    pub(super) cold: &'a mut [PatchCold<W>],
}
impl<'a, const W: usize> ExtraSlices<'a, W> {
    pub(super) fn reborrow(&mut self) -> ExtraSlices<'_, W> {
        ExtraSlices {
            hot: self.hot,
            cold: self.cold,
        }
    }
    pub(super) fn take(&mut self, n: usize) -> Self {
        let (hot, tail) = ::core::mem::take(&mut self.hot).split_at_mut(n);
        self.hot = tail;
        let (cold, tail) = ::core::mem::take(&mut self.cold).split_at_mut(n);
        self.cold = tail;
        Self { hot, cold }
    }
}
impl<const W: usize> ExtraArena<W> {
    pub(super) fn slices(&mut self) -> ExtraSlices<'_, W> {
        ExtraSlices {
            hot: &mut self.extra_patches,
            cold: &mut self.extra_cold,
        }
    }
    pub(super) fn ensure(&mut self, total: usize) -> Res {
        let extra = &mut self.extra_patches;
        if total > extra.capacity() {
            let additional = total - extra.len();
            #[cfg(test)]
            let additional = requested(Fault::Buffer, additional);
            extra
                .try_reserve(additional)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        reserve_cold(&mut self.extra_cold, total)?;
        grow(extra, total);
        grow(&mut self.extra_cold, total);
        Ok(())
    }
}
fn contact_views<'a, const W: usize>(
    items: &'a mut [Batch<W, Patches<W>>],
    masses: &'a mut [[MassExtra<W>; 2]],
    first_cold: &'a mut [PatchCold<W>],
    slices: ExtraSlices<'a, W>,
    range: ::core::ops::Range<usize>,
) -> impl ExactSizeIterator<Item = Work<'a, W, Patches<W>>> {
    let mut slices = slices;
    let mut offset = 0;
    items[range.clone()]
        .iter_mut()
        .zip(&mut masses[range.clone()])
        .zip(&mut first_cold[range])
        .map(move |((batch, masses), first)| {
            let span = batch.data.range();
            let end = span.end - offset;
            let skip = span.start - offset;
            offset = span.end;
            let columns = slices.take(end);
            Work {
                batch,
                masses,
                cols: ContactCols {
                    first,
                    extra: &mut columns.hot[skip..],
                    cold: &mut columns.cold[skip..],
                },
            }
        })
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

impl<const W: usize, D> Storage<W, D>
where
    D: for<'a> Rows<W, Arena = AnchorArena<W>, Columns<'a> = AnchorCols<'a, W>>,
{
    fn reserve_anchors(&mut self, count: usize) -> Res {
        reserve_cold(&mut self.arena.soft_cols, count)?;
        reserve_cold(&mut self.arena.peaks, count)?;
        self.reserve_items(count)?;
        grow(&mut self.arena.soft_cols, count);
        grow(&mut self.arena.peaks, count);
        Ok(())
    }
    pub(super) fn anchor_work(
        &mut self,
        range: ::core::ops::Range<usize>,
    ) -> impl ExactSizeIterator<Item = Work<'_, W, D>> {
        self.items[range.clone()]
            .iter_mut()
            .zip(&mut self.masses[range.clone()])
            .zip(&mut self.arena.soft_cols[range.clone()])
            .zip(&mut self.arena.peaks[range])
            .map(|(((batch, masses), soft), peaks)| Work {
                batch,
                masses,
                cols: AnchorCols { soft, peaks },
            })
    }
}

pub(super) struct WorkList<'a, const W: usize, D: Rows<W>> {
    pub(super) entries: Vec<Work<'a, W, D>>,
    spare: &'a mut Vec<Work<'static, W, D>>,
}
#[expect(
    clippy::unnecessary_filter_map,
    reason = "filter cannot rebind the lifetime of the empty work buffer"
)]
fn empty_work<'a, 'b, const W: usize, D: Rows<W>>(
    mut buffer: Vec<Work<'a, W, D>>,
) -> Vec<Work<'b, W, D>> {
    buffer.clear();
    buffer.into_iter().filter_map(|_| None).collect()
}
impl<const W: usize, D: Rows<W>> Drop for WorkList<'_, W, D> {
    fn drop(&mut self) {
        *self.spare = empty_work(::core::mem::take(&mut self.entries));
    }
}
impl<'a, const W: usize, D: Rows<W>> WorkList<'a, W, D> {
    pub(super) fn new(
        spare: &'a mut Vec<Work<'static, W, D>>,
        work: impl ExactSizeIterator<Item = Work<'a, W, D>>,
    ) -> Res<Self> {
        reserve(spare, work.len())?;
        Ok(Self::reserved(spare, work))
    }
    pub(super) fn reserved(
        spare: &'a mut Vec<Work<'static, W, D>>,
        work: impl ExactSizeIterator<Item = Work<'a, W, D>>,
    ) -> Self {
        let mut list = Self {
            entries: empty_work(::core::mem::take(spare)),
            spare,
        };
        debug_assert!(list.entries.capacity() >= work.len());
        for item in work {
            list.entries.push(item);
        }
        list
    }
}
impl<const W: usize> Pack<W> {
    pub(super) fn reserve(&mut self, pairs: usize) -> Res {
        reserve(&mut self.contact_work, pairs)?;
        reserve(&mut self.spherical_work, pairs)?;
        reserve(&mut self.joint_work, pairs)?;
        reserve(&mut self.bucket_order, pairs)?;
        reserve(&mut self.reverse, pairs)?;
        reserve(&mut self.reverse_links, pairs)?;
        // Overflow colors preserve insertion order and can require one batch
        // per constraint, even on a wide backend. Kinds may alternate too.
        reserve(&mut self.runs, pairs.saturating_mul(2))?;
        reserve(&mut self.run_bad, pairs.saturating_mul(2))?;
        self.contacts.reserve_batches(pairs)?;
        self.spherical.reserve_anchors(pairs)?;
        self.joints.reserve_anchors(pairs)?;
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
            let batches = (slots + 33).min(rows);
            let joints = (slots + 33 * 5).min(rows);
            group.reserve_refresh(batches, batches, joints)?;
            group.contacts.reserve_batches(batches)?;
            group.spherical.reserve_anchors(batches)?;
            group.joints.reserve_anchors(joints)?;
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
    pub(super) extra: ExtraArena<W>,
    // The independent static kernel takes an owning group. Lend one buffer
    // per concurrent stripe, ranked by demand so a moving edge reuses slot 0.
    pub(super) fused_scratch: [ExtraArena<W>; 16],
    pub(super) contact_work: Vec<Work<'static, W, Patches<W>>>,
    pub(super) spherical_work: Vec<Work<'static, W, Anchors<W>>>,
    pub(super) joint_work: Vec<Work<'static, W, Joints<W>>>,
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
            extra: Default::default(),
            fused_scratch: Default::default(),
            planned: false,
            any_bounce: false,
            breakable_count: 0,
            contact_work: Vec::new(),
            spherical_work: Vec::new(),
            joint_work: Vec::new(),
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
    pub(super) fn layout(&mut self, edges: &[ContactEdge]) -> Res {
        let sizes = |batch: &Batch<W, Patches<W>>| {
            let mut capacity = 0;
            let mut live = 0;
            for &id in &batch.ids[..batch.len] {
                capacity = capacity.max(edges[id].capacity - 1);
                live = live.max(edges[id].patches - 1);
            }
            (capacity, live)
        };
        let groups = &mut self.islands.groups[..self.islands.count];
        let mut total = 0usize;
        // Reserve every column before publishing any new batch spans. Only
        // the active prefix participates, including on a smaller retry.
        for storage in
            ::core::iter::once(&mut self.contacts).chain(groups.iter_mut().map(|g| &mut g.contacts))
        {
            for batch in &storage.items[..storage.len] {
                let (capacity, live) = sizes(batch);
                total = total
                    .checked_add(capacity)
                    .ok_or(PhysicsError::CapacityExceeded)?;
                if live > capacity || total > u32::MAX as usize {
                    return Err(PhysicsError::CapacityExceeded);
                }
            }
            storage.reserve_batches(storage.len)?;
        }
        self.extra.ensure(total)?;
        let mut start = 0;
        for storage in
            ::core::iter::once(&mut self.contacts).chain(groups.iter_mut().map(|g| &mut g.contacts))
        {
            storage.arena.start = start;
            for batch in &mut storage.items[..storage.len] {
                let (capacity, live) = sizes(batch);
                batch.data.extra_start = (start - storage.arena.start) as u32;
                batch.data.extra_len = live as u32;
                start += capacity;
            }
            storage.arena.count = start - storage.arena.start;
        }
        Ok(())
    }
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
            // A partition can survive an abandoned build. Its constraint
            // lists belong to this build, independently of body ownership.
            for group in &mut self.islands.groups[..self.islands.count] {
                group.runs.clear();
                group.contacts.len = 0;
                group.contacts.active = 0;
                group.spherical.len = 0;
                group.spherical.active = 0;
                group.joints.len = 0;
                group.joints.active = 0;
            }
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
            reserve(&mut self.reverse_links, s.links.len())?;
            reserve(&mut self.islands.link_order, s.links.len())?;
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
                            self.islands.push(kind, k, idx, slots, edges)?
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
                        Kind::Contact => self.contacts.push(k, new)?,
                        Kind::Spherical => self.spherical.push(k, new)?,
                        _ => self.joints.push(k, new)?,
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
                        self.runs
                            .try_reserve(1)
                            .map_err(|_| PhysicsError::CapacityExceeded)?;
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
            self.layout(edges)?;
            reserve(&mut self.run_bad, self.runs.len())?;
            while self.run_bad.len() < self.runs.len() {
                self.run_bad.push(::core::sync::atomic::AtomicU8::new(0));
            }
            self.run_bad.truncate(self.runs.len());
            self.verified.rebuild(|indices| {
                indices.clear();
                reserve(indices, total_indices)?;
                indices.resize(total_indices, ([0; W], [0; W]));
                Ok(())
            })?;
        }
        if !rebuild {
            self.contacts.reserve_batches(self.contacts.len)?;
        }
        self.spherical.reserve_anchors(self.spherical.len)?;
        self.joints.reserve_anchors(self.joints.len)?;
        for group in &mut self.islands.groups[..self.islands.count] {
            if !rebuild {
                group.contacts.reserve_batches(group.contacts.len)?;
            }
            group.reserve_refresh(group.contacts.len, group.spherical.len, group.joints.len)?;
            group.spherical.reserve_anchors(group.spherical.len)?;
            group.joints.reserve_anchors(group.joints.len)?;
        }
        for flag in &mut self.run_bad {
            *flag.get_mut() = 0;
        }
        let any_bounce = ::core::sync::atomic::AtomicBool::new(false);
        let breakable_total = ::core::sync::atomic::AtomicUsize::new(0);
        let splitter = LargeIslandSplitter::new(self.islands.large, scheduler);
        let run_bad = &self.run_bad;
        macro_rules! fill {
            ($storage:ident, $spare:ident, $bind:ident $(($extra:expr))?, $track_runs:expr, $track_bounce:expr, $track_break:expr) => {{
                let count = self.$storage.len;
                let active = self.$storage.active;
                let mut work = WorkList::new(&mut self.$spare, self.$storage.$bind(0..count $(, $extra)?))?;
                let batches = &mut work.entries;
                let prepare = if broad.override_pool.is_empty() {
                    Work::<W, _>::prepare::<P, false>
                } else {
                    Work::<W, _>::prepare::<P, true>
                };
                let chunk = if active <= 64 || active < s.config.min_parallel_color_constraints {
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
                    for item in batches {
                        item.batch.error = prepare(
                            item,
                            s,
                            broad,
                            budget,
                            prep,
                            combiners,
                            rebuild,
                            &mut endpoint,
                        )
                        .err();
                        let batch = &item.batch;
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
                            local_break += item.breakable_lanes();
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
                    && let Some(err) = batches.iter().find_map(|b| b.batch.error)
                {
                    return Err(err);
                }
            }};
        }
        fill!(
            contacts,
            contact_work,
            work_in(self.extra.slices().take(self.contacts.arena.count)),
            true,
            true,
            false
        );
        fill!(spherical, spherical_work, anchor_work, true, false, true);
        fill!(joints, joint_work, anchor_work, false, false, true);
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
            assert_eq!(contacts.items.len(), contacts.masses.len());
            assert_eq!(contacts.items.len(), contacts.arena.first_cold.len());
        }
        assert!(pack.contacts.items.len() > 512 && pack.joints.items.len() > 128);
        for spherical in [&pack.spherical, &pack.islands.groups[0].spherical] {
            assert!(!spherical.items.is_empty());
            assert_eq!(spherical.items.len(), spherical.masses.len());
            assert_eq!(spherical.items.len(), spherical.arena.soft_cols.len());
            assert_eq!(spherical.items.len(), spherical.arena.peaks.len());
        }
        for joints in [&pack.joints, &pack.islands.groups[0].joints] {
            assert!(!joints.items.is_empty());
            assert_eq!(joints.items.len(), joints.masses.len());
            assert_eq!(joints.items.len(), joints.arena.soft_cols.len());
            assert_eq!(joints.items.len(), joints.arena.peaks.len());
        }
        let pointer = pack.spherical_work.as_ptr().cast::<()>();
        for _ in 0..2 {
            let list = WorkList::new(
                &mut pack.spherical_work,
                pack.spherical.anchor_work(0..pairs),
            )
            .unwrap();
            assert_eq!(list.entries.as_ptr().cast::<()>(), pointer);
            assert_eq!(list.entries.len(), pairs);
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
#[cfg(test)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Fault {
    Buffer,
    Cold,
}
#[cfg(test)]
pub(super) fn fail_next(f: Fault) {
    injection::NEXT.set(Some(f));
}
#[cfg(test)]
pub(super) fn requested(f: Fault, amount: usize) -> usize {
    if injection::NEXT.get() == Some(f) {
        injection::NEXT.set(None);
        usize::MAX
    } else {
        amount
    }
}
#[cfg(test)]
mod injection {
    extern crate std;
    use super::Fault;
    std::thread_local! { pub(super) static NEXT: ::core::cell::Cell<Option<Fault>> = const { ::core::cell::Cell::new(None) }; }
}
