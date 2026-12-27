use super::*;

#[derive(Clone, Copy)]
pub(super) struct LinkWriteback {
    pub(super) group: usize,
    pub(super) batch: usize,
    pub(super) lane: usize,
    pub(super) spherical: bool,
}

impl LinkWriteback {
    // Return whether ordered quarantine or breakage collection is needed.
    pub(super) fn write<const W: usize>(
        &self,
        link: &mut Link,
        spherical_batches: &[Batch<W, Anchors<W>>],
        joint_batches: &[Batch<W, Joints<W>>],
    ) -> Option<breakage::Peak> {
        let i = self.lane;
        let (invalid, cache, peak) = if self.spherical {
            let b = &spherical_batches[self.batch];
            (
                b.invalid[i],
                Cache {
                    linear: b.data.linear.get(i),
                    last_h: b.h.0[i],
                    ..Default::default()
                },
                b.data.peak_lane(i),
            )
        } else {
            let b = &joint_batches[self.batch];
            let joints = &b.data;
            let j = &joints.joint[i];
            (
                b.invalid[i],
                Cache {
                    linear: if joints.kind == Kind::Joint {
                        j.linear
                    } else {
                        joints.anchors.linear.get(i)
                    },
                    angular: j.angular,
                    rows: j.rows,
                    phase: j.phase,
                    last_h: b.h.0[i],
                },
                joints.anchors.peak_lane(i),
            )
        };
        let ok = !invalid
            && peak.is_finite()
            && cache.phase.is_finite()
            && cache.linear.is_finite()
            && cache.angular.is_finite()
            && cache.rows.iter().all(|v| v.is_finite());

        link.cache = if ok { cache } else { Cache::default() };
        ok.then_some(peak)
    }
}

fn store_contact<P: WorldPos3, const W: usize>(
    data: &Patches<W>,
    k: usize,
    i: usize,
    lane_h: f32,
    s: &mut State<P>,
    events: &mut StepEvents,
    written: &[Writeback],
) -> Res {
    let mut peak = 0.;
    let mut speed = 0.;
    let mut valid = true;
    if let Some(ok) = written.get(k).and_then(|slot| slot.valid) {
        valid = ok;
        peak = max_f32(peak, data.first.peak.0[i]);
        if data.first.any_measure
            && let Some(cold) = data.first.cold.as_deref()
        {
            speed = max_f32(speed, cold.approach.0[i]);
        }
    } else {
        for (w, c) in s
            .contacts
            .warm_mut(k)
            .iter_mut()
            .zip(::core::iter::once(&data.first).chain(&data.extra[..data.extra_len]))
        {
            valid &= c.write_warm(i, lane_h, w);
            peak = max_f32(peak, c.peak.0[i]);
            if c.any_measure
                && let Some(cold) = c.cold.as_deref()
            {
                speed = max_f32(speed, cold.approach.0[i]);
            }
        }
    }
    if !valid || !peak.is_finite() || !speed.is_finite() {
        for w in s.contacts.warm_mut(k) {
            w.lambda = [0.; 4];
            w.reported = [0.; 4];
            w.slide = Vec3::ZERO;
            w.roll = Vec3::ZERO;
            w.spin = 0.;
        }
        quarantine_pair(s, s.contacts.pairs[k].bodies)?;
        return Ok(());
    }
    if peak > 0.0
        && meets_hit_event_threshold(s.config, speed)
        && (s
            .shape(s.contacts.pairs[k].shapes[0])?
            .data()
            .enable_hit_events
            || s.shape(s.contacts.pairs[k].shapes[1])?
                .data()
                .enable_hit_events)
    {
        if !s.contacts.pairs[k].touching {
            s.contacts.pairs[k].touching = true;
            s.contacts.pairs[k].event(events, ContactEventKind::Begin);
        }
        s.contacts.pairs[k].event(
            events,
            ContactEventKind::Hit {
                normal_impulse: peak,
                approach_speed: speed,
            },
        );
    }
    Ok(())
}

impl<const W: usize, D: Rows<W>> Batch<W, D> {
    pub(super) fn breakable_lanes(&mut self) -> usize {
        match self.data.view() {
            View::Spherical(j) => j.peaks.as_deref().map_or(0, |p| {
                if p.any {
                    p.lanes[..self.len].iter().filter(|x| x.enabled).count()
                } else {
                    0
                }
            }),
            View::Joint(j) => j.anchors.peaks.as_deref().map_or(0, |p| {
                if p.any {
                    p.lanes[..self.len].iter().filter(|x| x.enabled).count()
                } else {
                    0
                }
            }),
            View::Contact(_) => 0,
        }
    }
}

impl<const W: usize> Storage<W, Patches<W>> {
    fn store<P: WorldPos3>(
        &self,
        slot: Writeback,
        k: usize,
        s: &mut State<P>,
        events: &mut StepEvents,
        written: &[Writeback],
    ) -> Res {
        let batch = &self.items[slot.batch];
        store_contact(
            &batch.data,
            k,
            slot.lane,
            batch.h.0[slot.lane],
            s,
            events,
            written,
        )
    }
}

// Split each destination exactly once. Stack-owned slices share one join for
// final velocities, pose deltas and warm caches, without borrowing State in a worker.
struct WriteStripe<'a> {
    base: usize,
    states: &'a mut [BodyState3d],
    mirror: &'a mut [BodyState3d],
    pairs: &'a mut [Pair],
    map: &'a mut [Writeback],
    links: &'a mut [Link],
    slots: &'a mut [LinkWriteback],
    ordered: bool,
    effects: bool,
}
fn stripe<'a, T>(remaining: &mut &'a mut [T], count: usize) -> &'a mut [T] {
    let n = remaining.len().div_ceil(count);
    let (head, tail) = ::core::mem::take(remaining).split_at_mut(n);
    *remaining = tail;
    head
}
impl<const W: usize> Pack<W> {
    pub(super) fn store<P: WorldPos3>(
        &mut self,
        s: &mut State<P>,
        events: &mut StepEvents,
        scheduler: &dyn TaskScheduler,
        read: &mut [BodyState3d],
        tracks: &mut Tracks,
    ) -> Res {
        let plan = &self.islands;
        let groups = &plan.groups[..plan.count];
        let cfg = s.config;
        let mut states = s.sets.awake_set.states.as_mut_slice();
        let mut mirror = &mut read[1..];
        let mut pairs = s.contacts.pairs.as_mut_slice();
        let mut map = self.reverse.as_mut_slice();
        let mut links = s.links.as_mut_slice();
        let mut slots = self.reverse_links.as_mut_slice();
        let count = states.len().max(pairs.len()).max(links.len());
        let n = if count < cfg.min_parallel_color_constraints {
            1
        } else {
            count
                .div_ceil(64)
                .clamp(1, scheduler.worker_count().clamp(1, 16))
        };
        let mut base = 0;
        let mut jobs: [_; 16] = from_fn(|i| {
            let left = n.saturating_sub(i).max(1);
            let start = base;
            let dst = stripe(&mut states, left);
            base += dst.len();
            WriteStripe {
                base: start,
                states: dst,
                mirror: stripe(&mut mirror, left),
                pairs: stripe(&mut pairs, left),
                map: stripe(&mut map, left),
                links: stripe(&mut links, left),
                slots: stripe(&mut slots, left),
                ordered: false,
                effects: false,
            }
        });
        let contacts = |g| {
            groups
                .get(g)
                .map_or(&self.contacts, |g: &IslandGroup<W>| &g.contacts)
        };
        let write_link = |slot: &LinkWriteback, link: &mut Link| {
            if let Some(g) = groups.get(slot.group) {
                slot.write(link, &g.spherical.items, &g.joints.items)
            } else {
                slot.write(link, &self.spherical.items, &self.joints.items)
            }
        };
        for_each_dense_chunk(
            &mut jobs[..n],
            1,
            TaskKind::SolverGang,
            scheduler,
            |_, chunk| {
                for WriteStripe {
                    base,
                    states,
                    mirror,
                    pairs,
                    map,
                    links,
                    slots,
                    ordered,
                    effects,
                } in chunk
                {
                    if !groups.is_empty() {
                        for (i, (v, out)) in states.iter_mut().zip(mirror.iter_mut()).enumerate() {
                            let (g, j) = plan.body_owner[*base + i];
                            if let Some(group) = groups.get(g) {
                                *v = group.states[j];
                                if cfg.enable_sleeping {
                                    out.lin_vel = group.free[j];
                                }
                            }
                        }
                    }
                    if plan.global_count != 0 {
                        sanitize(states);
                    }
                    for (p, slot) in pairs.iter_mut().zip(map.iter_mut()) {
                        if slot.batch == usize::MAX {
                            continue;
                        }
                        let Some(w) = p.inline_warm_mut() else {
                            slot.valid = None;
                            *ordered = true;
                            continue;
                        };
                        let b = &contacts(slot.group).items[slot.batch];
                        let first = &b.data.first;
                        let i = slot.lane;
                        let ok = first.write_warm(i, b.h.0[i], w);
                        slot.valid = Some(ok);
                        let peak = first.peak.0[i];
                        let speed = if first.any_measure {
                            first.cold.as_deref().map_or(0., |c| c.approach.0[i])
                        } else {
                            0.
                        };
                        *ordered |= !ok
                            || !peak.is_finite()
                            || !speed.is_finite()
                            || (peak > 0. && meets_hit_event_threshold(cfg, speed));
                    }
                    for (link, slot) in links.iter_mut().zip(slots.iter()) {
                        if slot.batch != usize::MAX {
                            *effects |= write_link(slot, link).is_none_or(|p| p.enabled);
                        }
                    }
                }
            },
        )?;
        let ordered = jobs.iter().any(|j| j.ordered);
        let effects = jobs.iter().any(|j| j.effects);
        if !tracks.offsets.is_empty() {
            for g in groups {
                let mut from = 0;
                for (&i, r) in g.global.iter().zip(&g.budgets) {
                    let start = tracks.offsets[i];
                    let len = r.steps as usize;
                    tracks.samples[start..start + len]
                        .copy_from_slice(&g.samples[from..from + len]);
                    from += len;
                }
            }
        }
        // Keep the original contact, spherical, general write order even
        // when adjacent constraints belong to different execution paths.
        if ordered {
            for &k in &plan.contact_order {
                let slot = self.reverse[k];
                contacts(slot.group).store(slot, k, s, events, &self.reverse)?;
            }
        }
        if effects {
            for spherical in [true, false] {
                for &k in &plan.link_order {
                    let slot = &self.reverse_links[k];
                    if slot.spherical != spherical {
                        continue;
                    }
                    let link = &mut s.links[k];
                    if let Some(peak) = write_link(slot, link) {
                        if peak.enabled {
                            peak.collect(link, events);
                        }
                    } else {
                        let d = link.desc;
                        quarantine_pair(s, [d.body_a, d.body_b])?;
                    }
                }
            }
        }
        Ok(())
    }
}
