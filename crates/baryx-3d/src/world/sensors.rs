//! Overlap identity survives independently parked solver components.
use super::*;
#[derive(Default)]
pub(super) struct SensorTable {
    // Indexed by shape slot. Shared with rollback checkpoints until attachment.
    pub attached_at: Arc<Vec<u64>>,
    pub rank_cache: baryx_core::binary::ShapeOrderCache,
    pub spare_order: Option<Arc<Vec<u64>>>,
    pub ids: Vec<ShapeId>,
    // v1 snapshots contain overlap events but omit transient non-bounce loads.
    pub decoded_output_tick: Option<u64>,
    pub prev: Vec<SensorEvent>,
    pub next: Vec<SensorEvent>,
    pub passes: Vec<(f32, SensorEvent)>,
}
pub(super) fn key(e: &SensorEvent) -> (ShapeId, ShapeId) {
    (e.sensor_shape, e.visitor_shape)
}
impl SensorTable {
    pub fn attach(&mut self, id: ShapeId, epoch: u64) {
        if Arc::strong_count(&self.attached_at) > 1
            && let Some(mut spare) = self.spare_order.take()
        {
            Arc::make_mut(&mut spare).clone_from(&self.attached_at);
            self.attached_at = spare;
        }
        let order = Arc::make_mut(&mut self.attached_at);
        let i = id.index as usize;
        if i >= order.len() {
            order.resize(i + 1, 0);
        }
        order[i] = epoch;
    }
    fn orient(&self, e: &mut SensorEvent) {
        let a = e.sensor_shape;
        let b = e.visitor_shape;
        let rank = |id: ShapeId| {
            (
                self.attached_at
                    .get(id.index as usize)
                    .copied()
                    .unwrap_or_default(),
                id.index,
            )
        };
        if self.ids.binary_search(&b).is_ok()
            && self.ids.binary_search(&a).is_ok()
            && rank(b) < rank(a)
        {
            ::core::mem::swap(&mut e.sensor_shape, &mut e.visitor_shape);
            ::core::mem::swap(&mut e.sensor_body, &mut e.visitor_body);
        }
    }
    pub fn register(&mut self, id: ShapeId, enabled: bool) {
        match self.ids.binary_search(&id) {
            Ok(i) if !enabled => {
                self.ids.remove(i);
            }
            Err(i) if enabled => self.ids.insert(i, id),
            _ => (),
        }
    }
    pub fn retire(&mut self, id: BodyId, shape: Option<ShapeId>, pending: &mut PendingEvents) {
        self.prev.retain(|e| {
            let remove = shape.map_or(e.sensor_body == id || e.visitor_body == id, |sh| {
                sh == e.sensor_shape || sh == e.visitor_shape
            });
            if remove {
                pending.sensor_exit(*e);
            }
            !remove
        });
    }
    /// Retire overlaps directly into the current step's event buffer during intra-step quarantine
    /// without touching `s.pending`. Cancels an intra-step `Enter` in-place so a quarantined
    /// first-tick overlap cannot masquerade as a swept `[Enter, Exit]` pass.
    pub fn retire_to_events(
        &mut self,
        id: BodyId,
        shape: Option<ShapeId>,
        events: &mut StepEvents,
    ) {
        self.prev.retain(|e| {
            let remove = shape.map_or(e.sensor_body == id || e.visitor_body == id, |sh| {
                sh == e.sensor_shape || sh == e.visitor_shape
            });
            if remove {
                if let Some(pos) = events.sensors.iter().position(|ev| {
                    ev.entered
                        && ev.sensor_shape == e.sensor_shape
                        && ev.visitor_shape == e.visitor_shape
                }) {
                    events.sensors.swap_remove(pos);
                } else {
                    events.sensors.push(SensorEvent {
                        entered: false,
                        ..*e
                    });
                }
            }
            !remove
        });
    }
    pub fn advance(&mut self, out: &mut StepEvents) {
        for i in 0..self.next.len() {
            let mut e = self.next[i];
            self.orient(&mut e);
            self.next[i] = e;
        }
        self.next.sort_unstable_by_key(key);
        self.next.dedup_by_key(|e| key(e));
        let mut old = self.prev.iter().peekable();
        for e in &self.next {
            while old.peek().is_some_and(|x| key(x) < key(e)) {
                if let Some(x) = old.next() {
                    out.sensors.push(SensorEvent {
                        entered: false,
                        ..*x
                    });
                }
            }
            if old.peek().is_some_and(|x| key(x) == key(e)) {
                old.next();
            } else {
                out.sensors.push(*e);
            }
        }
        out.sensors.extend(old.map(|e| SensorEvent {
            entered: false,
            ..*e
        }));
        ::core::mem::swap(&mut self.prev, &mut self.next);
    }
    pub fn publish_passes(&mut self, events: &mut StepEvents) {
        for i in 0..self.passes.len() {
            let mut e = self.passes[i].1;
            self.orient(&mut e);
            self.passes[i].1 = e;
        }
        self.passes
            .sort_unstable_by_key(|(t, e)| (key(e), t.to_bits()));
        self.passes.dedup_by_key(|(_, e)| key(e));
        self.passes
            .sort_unstable_by_key(|(t, e)| (t.to_bits(), key(e)));
        for (_, e) in self.passes.drain(..) {
            events.sensors.push(e);
            events.sensors.push(SensorEvent {
                entered: false,
                ..e
            });
        }
    }
}
impl<P: WorldPos3> State<P> {
    pub(super) fn prepare_shape_order(&mut self) {
        if self.sensors.rank_cache.epoch != Some(self.ids.shape.epoch()) {
            let mut cache = ::core::mem::take(&mut self.sensors.rank_cache);
            self.fill_shape_order(&mut cache);
            self.sensors.rank_cache = cache;
        }
    }
    pub(super) fn shape_order_ranks(&self) -> alloc::borrow::Cow<'_, [u32]> {
        let cache = &self.sensors.rank_cache;
        if cache.epoch == Some(self.ids.shape.epoch()) {
            return alloc::borrow::Cow::Borrowed(&cache.ranks);
        }
        let mut scratch = baryx_core::binary::ShapeOrderCache::default();
        self.fill_shape_order(&mut scratch);
        alloc::borrow::Cow::Owned(scratch.ranks)
    }
    // An empty rank vector implies ascending live slot order, including holes.
    fn fill_shape_order(&self, cache: &mut baryx_core::binary::ShapeOrderCache) {
        let attached_at = &self.sensors.attached_at;
        let epochs = (0..self.shapes.len())
            .filter(|&i| !self.by_index(i as u32).id.is_null())
            .map(|i| attached_at[i]);
        cache.fill(self.ids.shape.epoch(), epochs);
    }
}
impl<P: WorldPos3> World3dCore<P> {
    // Parked candidates survive ticks without broadphase work. Narrowphase still
    // evaluates filters and hooks, which can change independently of topology.
    pub(super) fn update_parked_sensors(&mut self, sleeping: bool, statics: bool) -> Res {
        let s = &self.s;
        let b = &mut self.broad;
        let planes = ::core::mem::take(&mut b.planes_changed);
        let chunks = b.chunks_changed || !b.chunk_dirty_bounds.is_empty();
        let out = &mut b.parked_sensors;
        if s.sensors.ids.is_empty() || self.layers.sleeping.committed().leaves().is_empty() {
            out.clear();
            return Ok(());
        }
        if !(sleeping || statics || planes || chunks) {
            return Ok(());
        }
        let eligible = |i: u32, j: u32| -> Option<bool> {
            let a = s.shapes.get(i as usize)?;
            let c = s.shapes.get(j as usize)?;
            let sa = s.slot(a.owner).ok()?;
            let sc = s.slot(c.owner).ok()?;
            if a.owner == c.owner
                || !(sa.set_index >= FIRST_SLEEPING_SET
                    && (sc.set_index >= FIRST_SLEEPING_SET || sc.set_index == SET_STATIC)
                    || sc.set_index >= FIRST_SLEEPING_SET && sa.set_index == SET_STATIC)
            {
                return None;
            }
            let da = a.desc.as_ref()?;
            let dc = c.desc.as_ref()?;
            if !(da.is_sensor || dc.is_sensor)
                || !da.filter.matches(dc.filter)
                || da.shape.is_empty()
                || dc.shape.is_empty()
            {
                return None;
            }
            Some(if matches!(da.shape.baked(), Shape3d::HalfSpace(_)) {
                planes::intersects(s.sim(sa), da, s.bounds(c), 0.)
            } else if matches!(dc.shape.baked(), Shape3d::HalfSpace(_)) {
                planes::intersects(s.sim(sc), dc, s.bounds(a), 0.)
            } else {
                s.bounds(a).intersects(s.bounds(c))
            })
        };
        out.retain(|k| {
            let (i, j) = k.shapes();
            eligible(i, j) == Some(true)
        });
        let mode = s.config.simd_mode;
        let mut discover = |i: u32| {
            let sh = s.by_index(i);
            let area = s.bounds(sh);
            let mask = sh.data().filter;
            let mut add = |j| {
                if eligible(i, j) == Some(true) {
                    // Multiple dirty regions can rediscover a parked pair. At
                    // capacity, compact and reject duplicates before growing.
                    let key = PairKey::new(i, j);
                    if out.len() == out.capacity() {
                        out.sort_unstable();
                        out.dedup();
                        if out.binary_search(&key).is_ok() {
                            return;
                        }
                    }
                    out.push(key)
                }
            };
            self.layers
                .sleeping
                .committed()
                .query_shapes(&s.shapes, area, mask, mode, &mut add);
            if sh.proxy_owner == ProxyOwner::Sleeping {
                self.layers
                    .static_tree
                    .committed()
                    .query_shapes(&s.shapes, area, mask, mode, &mut add);
                s.chunks.visit(
                    chunk_search(area, s.config.speculative_distance),
                    mask,
                    mode,
                    &mut add,
                );
                for p in &s.ids.planes {
                    add(p.index);
                }
            }
        };
        if planes || b.chunks_changed {
            for leaf in self.layers.sleeping.committed().leaves() {
                SpatialLeaf::members(&s.shapes, leaf.leaf_id).for_each(&mut discover);
            }
        } else {
            for (dirty, tree) in [
                (sleeping, &self.layers.sleeping),
                (statics, &self.layers.static_tree),
            ] {
                if dirty {
                    for &p in tree.moved_proxies() {
                        if let Some(leaf) = tree.proxy(p) {
                            SpatialLeaf::members(&s.shapes, leaf.leaf_id).for_each(&mut discover);
                        }
                    }
                }
            }
            for &area in &b.chunk_dirty_bounds {
                self.layers.sleeping.committed().query_shapes(
                    &s.shapes,
                    chunk_search(area, s.config.speculative_distance),
                    CollisionFilter::ALL,
                    mode,
                    &mut discover,
                );
            }
        }
        out.sort_unstable();
        out.dedup();
        Ok(())
    }
}

#[test]
fn recycled_sensor_roles_roundtrip() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()));
    d.is_sensor = true;
    let tmp = w.attach_shape(a, d.clone()).unwrap();
    let first = w.attach_shape(a, d.clone()).unwrap();
    w.detach_shape(tmp).unwrap();
    for _ in 0..2 {
        let second = w.attach_shape(b, d.clone()).unwrap();
        assert!(second.index < first.index && second.generation > first.generation);
        w.step(1. / 60.).unwrap();
        assert_eq!(key(&w.s.sensors.prev[0]), (first, second));
        let stamp = w.s.sensors.attached_at[first.index as usize];
        w.set_shape_density(first, 2.).unwrap();
        assert_eq!(stamp, w.s.sensors.attached_at[first.index as usize]);
        w.step(1. / 60.).unwrap();
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        w.detach_shape(second).unwrap();
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(key(&w.s.sensors.prev[0]), (first, second));
        assert_eq!(&*w.s.shape_order_ranks(), &[2, 1]);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut other = World3d::new();
        other.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            other.state_digest(DigestMode::ExactInternal),
            w.state_digest(DigestMode::ExactInternal)
        );
        w = other;
        w.detach_shape(second).unwrap();
    }
}

#[test]
fn static_and_single_sensor_roles() {
    let mut w = World3d::new();
    let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()));
    d.is_sensor = true;
    let mut ids = Vec::new();
    for _ in 0..2 {
        let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        ids.push(w.attach_shape(b, d.clone()).unwrap());
    }
    w.step(1. / 60.).unwrap();
    assert!(w.events().sensors.is_empty());
    let visitor = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    d.is_sensor = false;
    let sh = w.attach_shape(visitor, d).unwrap();
    w.step(1. / 60.).unwrap();
    assert_eq!(w.s.sensors.prev.len(), 2);
    for (id, e) in ids.into_iter().zip(&w.s.sensors.prev) {
        assert_eq!(key(e), (id, sh));
    }
}
