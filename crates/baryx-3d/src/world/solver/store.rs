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
        spherical_batches: &Storage<W, Anchors<W>>,
        joint_batches: &Storage<W, Joints<W>>,
    ) -> Option<breakage::Peak> {
        let i = self.lane;
        let (invalid, cache, peak) = if self.spherical {
            let b = &spherical_batches.items[self.batch];
            (
                b.invalid[i],
                Cache {
                    linear: b.data.linear.get(i),
                    last_h: b.h.0[i],
                    ..Default::default()
                },
                spherical_batches.arena.peaks[self.batch].lanes[i],
            )
        } else {
            let b = &joint_batches.items[self.batch];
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
                joint_batches.arena.peaks[self.batch].lanes[i],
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

impl<const W: usize> Storage<W, Patches<W>> {
    #[inline]
    fn patch<'a>(
        &'a self,
        extra: &'a ExtraArena<W>,
        batch: usize,
        index: usize,
    ) -> (&'a Patch<W>, &'a PatchCold<W>) {
        let data = &self.items[batch].data;
        if index == 0 {
            (&data.first, &self.arena.first_cold[batch])
        } else {
            let column = self.arena.start + data.extra_start as usize + (index - 1);
            (&extra.extra_patches[column], &extra.extra_cold[column])
        }
    }
}

impl Writeback {
    #[inline]
    fn write<const W: usize>(
        &self,
        patch: &Patch<W>,
        cold: &PatchCold<W>,
        h: f32,
        w: &mut Warm,
    ) -> bool {
        let ok = patch.write_warm(cold, self.lane, h, w);
        if self.flipped {
            w.slide = (-w.slide).flush_subnormal();
            w.roll = (-w.roll).flush_subnormal();
        }
        ok
    }
}

fn store_contact<P: WorldPos3, const W: usize>(
    data: &Storage<W, Patches<W>>,
    extra: &ExtraArena<W>,
    k: usize,
    slot: Writeback,
    lane_h: f32,
    s: &mut State<P>,
    events: &mut StepEvents,
) -> Res {
    let i = slot.lane;
    let mut peak = 0.;
    let mut speed = 0.;
    let mut valid = true;
    if let Some(ok) = slot.valid {
        let (first, cold) = data.patch(extra, slot.batch, slot.first_patch);
        valid = ok;
        peak = max_f32(peak, first.peak.0[i]);
        if first.any_measure {
            speed = max_f32(speed, cold.approach.0[i]);
        }
    } else {
        let warm = s.contacts.warm_mut(k);
        debug_assert_eq!(warm.len(), usize::from(slot.patch_count));
        for (offset, w) in warm.iter_mut().enumerate() {
            let (c, cold) = data.patch(extra, slot.batch, slot.first_patch + offset);
            valid &= slot.write(c, cold, lane_h, w);
            peak += c.peak.0[i];
            if c.any_measure {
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

impl<const W: usize, D: Rows<W>> Work<'_, W, D> {
    pub(super) fn breakable_lanes(&mut self) -> usize {
        let cols = match self.batch.data.view(&mut self.cols) {
            View::Spherical(_, cols) | View::Joint(_, cols) => cols,
            View::Contact(..) => return 0,
        };
        if cols.peaks.any {
            cols.peaks.lanes[..self.batch.len]
                .iter()
                .filter(|peak| peak.enabled)
                .count()
        } else {
            0
        }
    }
}

impl<const W: usize> Storage<W, Patches<W>> {
    fn store<P: WorldPos3>(
        &self,
        extra: &ExtraArena<W>,
        slot: Writeback,
        k: usize,
        s: &mut State<P>,
        events: &mut StepEvents,
    ) -> Res {
        let batch = &self.items[slot.batch];
        store_contact(self, extra, k, slot, batch.h.0[slot.lane], s, events)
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
        budgets: &[Budget],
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
                slot.write(link, &g.spherical, &g.joints)
            } else {
                slot.write(link, &self.spherical, &self.joints)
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
                                    (out.lin_vel, out.ang_vel) = group.free[j];
                                }
                            }
                        }
                    }
                    if plan.global_count != 0 {
                        for (i, (v, r)) in states.iter_mut().zip(&budgets[*base..]).enumerate() {
                            if groups.is_empty() || plan.body_owner[*base + i].0 >= plan.count {
                                r.finish_motion(v);
                            }
                        }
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
                        let (first, cold) =
                            contacts(slot.group).patch(&self.extra, slot.batch, slot.first_patch);
                        let i = slot.lane;
                        let ok = slot.write(first, cold, b.h.0[i], w);
                        slot.valid = Some(ok);
                        let peak = first.peak.0[i];
                        let speed = if first.any_measure {
                            cold.approach.0[i]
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
                    if !r.sample {
                        continue;
                    }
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
                contacts(slot.group).store(&self.extra, slot, k, s, events)?;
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

#[test]
fn finish_projection_keeps_separated_warm_lane_out_of_events_and_digest() {
    struct Finish<'a>(&'a mut World3d);
    impl SimdDispatch for Finish<'_> {
        type Output = ();
        fn call<S: Simd>(self, s: S) {
            if S::LANES == 8 {
                run::<S, 8>(s, self.0)
            } else {
                run::<S, 4>(s, self.0)
            }
        }
    }
    fn run<S: Simd, const W: usize>(s: S, w: &mut World3d) {
        let z = X::splat(s, 0.);
        let one = X::splat(s, 1.);
        let zero = V(z, z, z);
        for start in (0..8).step_by(W) {
            let mut patches = Storage::<W, Patches<W>>::default();
            patches.items.push(Default::default());
            patches.arena.first_cold.push(Default::default());
            let c = &mut patches.items[0].data.first;
            c.max_points = 2;
            c.any_measure = true;
            let cold = &mut patches.arena.first_cold[0];
            for i in 0..W {
                let k = start + i;
                c.count.0[i] = if k == 5 { 2. } else { 1. };
                if k == 5 {
                    c.points[1].rb.set(i, Vec3::Y * 0.02);
                    c.points[1].separation.0[i] = 0.019;
                    c.points[1].mass.0[i] = 1.;
                    c.points[1].lambda.0[i] = 2.;
                }
                c.normal.set(i, Vec3::Y);
                c.points[0].separation.0[i] = if matches!(k, 4 | 5) { -0.001 } else { 0.01 };
                c.points[0].mass.0[i] = 1.;
                c.points[0].lambda.0[i] = if k == 0 { 3. } else { 0. };
                cold.approach.0[i] = 4.;
            }
            let mut b = ContactBody {
                v: V(z, -one, z),
                w: zero,
                p: zero,
                q: zero,
                qw: one,
                m: IsoMass {
                    inv_m: one,
                    inv_i: one,
                },
            };
            patch_finish(
                s,
                c,
                cold,
                &mut StaticSideA,
                &mut b,
                1,
                w.s.config,
                &[true; W],
                true,
            );
            for i in 0..W {
                store_contact(
                    &patches,
                    &ExtraArena::default(),
                    start + i,
                    Writeback {
                        lane: i,
                        group: 0,
                        batch: 0,
                        first_patch: 0,
                        patch_count: 1,
                        flipped: false,
                        valid: None,
                    },
                    1.,
                    &mut w.s,
                    &mut w.events,
                )
                .unwrap();
            }
        }
    }
    let case = |mode| {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        for i in 0..8 {
            let p = Vec3::X * (i as f32 * 3.);
            for d in [
                BodyDesc3d::static_at(p),
                BodyDesc3d::dynamic_at(p + Vec3::Y * 1.01),
            ] {
                let id = w.create_body(d).unwrap();
                let mut sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
                sphere.enable_hit_events = true;
                w.attach_shape(id, sphere).unwrap();
            }
        }
        w.step(1. / 60.).unwrap();
        assert_eq!(w.s.contacts.pairs.len(), 8);
        assert!(w.events.contacts.is_empty());
        dispatch_simd(SimdLevel::resolve(mode), Finish(&mut w));
        assert_eq!(w.s.contacts.warm_mut(0)[0].lambda[0], 3.);
        assert!(!w.s.contacts.pairs[0].touching);
        assert_eq!(w.events.contacts.len(), 4);
        for pair in w.events.contacts.as_chunks::<2>().0 {
            assert_eq!(pair[0].kind, ContactEventKind::Begin);
            assert!(matches!(
                pair[1].kind,
                ContactEventKind::Hit {
                    normal_impulse: 1.,
                    ..
                }
            ));
        }
        (
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            w.events.contacts,
        )
    };
    let expected = case(SimdMode::Scalar4);
    assert_eq!(case(SimdMode::Wide4), expected);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(case(SimdMode::Avx2), expected);
}
