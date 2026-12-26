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
impl<P: WorldPos3> State<P> {
    pub(super) fn sleeping_sensor_pairs(
        &self,
        tree: &Bvh4Tree3d,
        out: &mut Vec<PairKey>,
        limit: usize,
    ) -> Res {
        if self.sensors.ids.is_empty() {
            return Ok(());
        }
        let n = out.len();
        for &id in &self.sensors.ids {
            let sensor = self.shape(id)?;
            let owner = self.slot(sensor.owner)?;
            let sleeping = owner.set_index >= FIRST_SLEEPING_SET;
            if !sleeping && owner.set_index != SET_STATIC {
                continue;
            }
            let d = sensor.data();
            if d.shape.is_empty() {
                continue;
            }
            if matches!(d.shape.baked(), Shape3d::HalfSpace(_)) {
                // Infinite sensors have no finite query box. Visit only live
                // inactive leaves, never the sleeping island directory.
                let sim = self.sim(owner);
                for leaf in tree.leaves() {
                    let shape = self.by_index(leaf.leaf_id);
                    if leaf.filter.matches(d.filter)
                        && self.slot(shape.owner)?.set_index >= FIRST_SLEEPING_SET
                        && planes::intersects(sim, d, self.bounds(shape), 0.)
                    {
                        out.push(PairKey::new(shape.id.index, id.index));
                    }
                }
                continue;
            }
            let a = self.bounds(sensor);
            let mut add = |i| {
                let other = self.by_index(i);
                if other.owner == sensor.owner || !d.filter.matches(other.data().filter) {
                    return;
                }
                let other_sleeping = self
                    .slot(other.owner)
                    .is_ok_and(|s| s.set_index >= FIRST_SLEEPING_SET);
                // Awake pairs are handled by publication. Static/static pairs
                // are ineligible, and two sleeping sensors emit one key.
                if (!sleeping && !other_sleeping)
                    || (sleeping && other_sleeping && other.data().is_sensor && id > other.id)
                {
                    return;
                }
                if self.bounds(other).intersects(a) {
                    out.push(PairKey::new(id.index, i));
                }
            };
            tree.query_aabb_with(a, d.filter, self.config.simd_mode, &mut add);
            if !sleeping {
                continue;
            }
            self.chunks.visit(
                chunk_search(a, self.config.speculative_distance),
                d.filter,
                self.config.simd_mode,
                &mut add,
            );
            for &plane in &self.ids.planes {
                let p = self.shape(plane)?;
                if p.owner != sensor.owner
                    && !p.data().is_sensor
                    && d.filter.matches(p.data().filter)
                    && planes::intersects(self.sim(self.slot(p.owner)?), p.data(), a, 0.)
                {
                    out.push(PairKey::new(id.index, plane.index));
                }
            }
        }
        if out.len() > n {
            out.sort_unstable();
            out.dedup();
            if out.len() > limit {
                return Err(PhysicsError::CapacityExceeded);
            }
        }
        Ok(())
    }
}
