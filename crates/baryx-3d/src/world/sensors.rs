//! Overlap identity survives independently parked solver components.
use super::*;
#[derive(Default)]
pub(super) struct SensorTable {
    pub ids: Vec<ShapeId>,
    pub prev: Vec<SensorEvent>,
    pub next: Vec<SensorEvent>,
    pub passes: Vec<(f32, SensorEvent)>,
}
pub(super) fn key(e: &SensorEvent) -> (ShapeId, ShapeId) {
    (e.sensor_shape, e.visitor_shape)
}
impl SensorTable {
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
    pub fn advance(&mut self, out: &mut StepEvents) {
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
                    out.push(PairKey::new(i, j))
                }
            };
            self.layers
                .sleeping
                .committed()
                .query_aabb_with(area, mask, mode, &mut add);
            if sh.proxy_owner == ProxyOwner::Sleeping {
                self.layers
                    .static_tree
                    .committed()
                    .query_aabb_with(area, mask, mode, &mut add);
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
                discover(leaf.leaf_id);
            }
        } else {
            for (dirty, tree) in [
                (sleeping, &self.layers.sleeping),
                (statics, &self.layers.static_tree),
            ] {
                if dirty {
                    for &p in tree.moved_proxies() {
                        if let Some(leaf) = tree.proxy(p) {
                            discover(leaf.leaf_id);
                        }
                    }
                }
            }
            for &area in &b.chunk_dirty_bounds {
                self.layers.sleeping.committed().query_aabb_with(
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
