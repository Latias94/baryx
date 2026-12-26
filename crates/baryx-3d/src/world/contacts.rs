use super::ccd::{CcdImpact, CcdScratch};
use super::*;
#[derive(Clone, Copy, Default)]
pub(super) struct Warm {
    pub normal: Vec3,
    pub ids: [u32; 4],
    pub anchors: [[Vec3; 2]; 4],
    pub count: usize,
    pub lambda: [f32; 4],
    pub slide: Vec3,
    pub roll: Vec3,
    pub spin: f32,
    pub last_h: f32,
}
impl Warm {
    // Populate only live witnesses. The rest of a fresh cache stays zero
    // even if geometry used the tail as scratch during clipping.
    fn set_geometry(&mut self, m: &Manifold3d) {
        self.count = m.point_count as usize;
        self.normal = m.normal;
        for (i, p) in m.points().iter().enumerate() {
            self.ids[i] = p.feature_id.0;
            self.anchors[i] = [p.local_anchor_a, p.local_anchor_b];
        }
    }
}
#[derive(Clone, Copy)]
enum Storage {
    Inline1(Warm),
    Slab2(usize),
    Slab4(usize),
    Slab8(usize),
}
#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub key: PairKey,
    pub shapes: [ShapeId; 2],
    pub bodies: [BodyId; 2],
    pub sensor: Option<usize>,
    pub touching: bool,
    pub count: u8,
    pub start: usize,
    storage: Storage,
}
impl Pair {
    fn is_live(&self) -> bool {
        !self.shapes[0].is_null()
    }
    pub(super) fn inline_warm_mut(&mut self) -> Option<&mut Warm> {
        match &mut self.storage {
            Storage::Inline1(w) if self.count == 1 => Some(w),
            _ => None,
        }
    }
    pub(super) fn event(&self, e: &mut StepEvents, kind: ContactEventKind) {
        if let Some(i) = self.sensor {
            e.sensors.push(SensorEvent {
                sensor_shape: self.shapes[i],
                visitor_shape: self.shapes[1 - i],
                sensor_body: self.bodies[i],
                visitor_body: self.bodies[1 - i],
                entered: matches!(kind, ContactEventKind::Begin),
            })
        } else {
            e.contacts.push(ContactEvent {
                shape_a: self.shapes[0],
                shape_b: self.shapes[1],
                body_a: self.bodies[0],
                body_b: self.bodies[1],
                kind,
            })
        }
    }
}

// Keep canonical views for exact digests and snapshots while queuing lifecycle
// events in constant payload space per removal. Only the small order indices
// move on insertion; StepEvents sorts and merges the payload once per tick.
#[derive(Default)]
pub(super) struct PendingEvents {
    events: PendingEndEvents,
    contact_order: Vec<usize>,
    sensor_order: Vec<usize>,
}
impl PendingEvents {
    pub(super) fn from_binary(contacts: Vec<ContactEvent>, sensors: Vec<SensorEvent>) -> Self {
        let mut out = Self::default();
        for e in contacts {
            out.events
                .push_contact_end(e.shape_a, e.shape_b, e.body_a, e.body_b);
        }
        for e in sensors {
            out.events.push_sensor_exit(
                e.sensor_shape,
                e.visitor_shape,
                e.sensor_body,
                e.visitor_body,
            );
        }
        out.contact_order.extend(0..out.events.contacts().len());
        out.sensor_order.extend(0..out.events.sensors().len());
        out
    }
    pub(super) fn sensor_exit(&mut self, e: SensorEvent) {
        let key = (e.sensor_shape, e.visitor_shape);
        let events = self.events.sensors();
        if let Err(i) = self
            .sensor_order
            .binary_search_by_key(&key, |&j| (events[j].sensor_shape, events[j].visitor_shape))
        {
            self.sensor_order.insert(i, events.len());
            self.events
                .push_sensor_exit(key.0, key.1, e.sensor_body, e.visitor_body);
        }
    }
    fn push(&mut self, p: &Pair) {
        if let Some(i) = p.sensor {
            let key = (p.shapes[i], p.shapes[1 - i]);
            let events = self.events.sensors();
            if let Err(index) = self
                .sensor_order
                .binary_search_by_key(&key, |&j| (events[j].sensor_shape, events[j].visitor_shape))
            {
                self.sensor_order.insert(index, events.len());
                self.events
                    .push_sensor_exit(key.0, key.1, p.bodies[i], p.bodies[1 - i]);
            }
        } else {
            let key = (p.shapes[0], p.shapes[1]);
            let events = self.events.contacts();
            if let Err(index) = self
                .contact_order
                .binary_search_by_key(&key, |&j| (events[j].shape_a, events[j].shape_b))
            {
                self.contact_order.insert(index, events.len());
                self.events
                    .push_contact_end(key.0, key.1, p.bodies[0], p.bodies[1]);
            }
        }
    }
    pub(super) fn contacts(&self) -> impl ExactSizeIterator<Item = &ContactEvent> {
        self.contact_order
            .iter()
            .map(|&i| &self.events.contacts()[i])
    }
    pub(super) fn sensors(&self) -> impl ExactSizeIterator<Item = &SensorEvent> {
        self.sensor_order.iter().map(|&i| &self.events.sensors()[i])
    }
    pub(super) fn bytes(&self) -> usize {
        ::core::mem::size_of_val(self.events.contacts())
            + ::core::mem::size_of_val(self.events.sensors())
            + (self.contact_order.len() + self.sensor_order.len()) * size_of::<usize>()
    }
    pub(super) fn copy_from(&mut self, source: &Self) {
        self.events.copy_from(&source.events);
        self.contact_order.clone_from(&source.contact_order);
        self.sensor_order.clone_from(&source.sensor_order);
    }
    pub(super) fn try_reserve(&mut self, pairs: usize) -> Res {
        self.events.try_reserve(pairs)?;
        reserve(&mut self.contact_order, pairs)?;
        reserve(&mut self.sensor_order, pairs)
    }
    pub(super) fn finish(&mut self, events: &mut StepEvents) {
        events.finalize_with_pending(&mut self.events);
        self.contact_order.clear();
        self.sensor_order.clear();
    }
}
#[derive(Clone, Default)]
pub(super) struct Contacts {
    pub pairs: Vec<Pair>,
    retired: usize,
    pub mutated: bool,
    two: Vec<[Warm; 2]>,
    four: Vec<[Warm; 4]>,
    eight: Vec<[Warm; 8]>,
}
impl Contacts {
    // Storage offsets and solver row offsets are rebuilt from live pairs.
    pub(super) fn push_binary(
        &mut self,
        shapes: [ShapeId; 2],
        bodies: [BodyId; 2],
        sensor: Option<usize>,
        touching: bool,
        warm: &[Warm],
    ) -> Res {
        check(warm.len() <= 8)?;
        self.mutated = true;
        self.add(
            Pair {
                key: PairKey::new(shapes[0].index, shapes[1].index),
                shapes,
                bodies,
                sensor,
                touching,
                count: warm.len() as u8,
                start: 0,
                storage: Storage::Inline1(Warm::default()),
            },
            warm,
        );
        Ok(())
    }
    pub(super) fn len(&self) -> usize {
        self.pairs.len() - self.retired
    }
    pub(super) fn live_pairs(&self) -> impl Iterator<Item = &Pair> {
        self.pairs.iter().filter(|p| p.is_live())
    }
    fn compact(&mut self) -> bool {
        if self.retired == 0 {
            return false;
        }
        self.pairs.retain(Pair::is_live);
        self.retired = 0;
        true
    }
    pub(super) fn reserve(&mut self, pairs: usize) -> Res {
        reserve(&mut self.pairs, pairs)?;
        reserve(&mut self.two, pairs)?;
        reserve(&mut self.four, pairs)?;
        reserve(&mut self.eight, pairs)
    }
    // A CCD hit is already touching when it enters next tick's narrowphase.
    // Seed lifecycle only, never replay the time-of-impact impulse as a warm start.
    pub(super) fn impact(
        &mut self,
        index: &mut ContactIndex,
        slots: usize,
        impact: CcdImpact,
        events: &mut StepEvents,
    ) {
        let CcdImpact {
            source,
            shapes,
            bodies,
            hit,
        } = impact;
        let key = PairKey::new(shapes[0].index, shapes[1].index);
        index.update(&self.pairs, slots);
        let existing = index
            .incident(&self.pairs, source)
            .find(|&i| self.pairs[i].key == key);
        let p = if let Some(i) = existing {
            let p = &mut self.pairs[i];
            if !p.touching {
                p.event(events, ContactEventKind::Begin);
                p.touching = true;
            }
            *p
        } else {
            let p = Pair {
                key,
                shapes,
                bodies,
                sensor: None,
                touching: true,
                count: 0,
                start: 0,
                storage: Storage::Inline1(Default::default()),
            };
            p.event(events, ContactEventKind::Begin);
            self.pairs.push(p);
            self.mutated = true;
            p
        };
        if let Some((approach_speed, normal_impulse)) = hit
            && (existing.is_none()
                || !events.contacts.iter().any(|e| {
                    e.shape_a == shapes[0]
                        && e.shape_b == shapes[1]
                        && matches!(e.kind, ContactEventKind::Hit { .. })
                }))
        {
            p.event(
                events,
                ContactEventKind::Hit {
                    approach_speed,
                    normal_impulse,
                },
            );
        }
    }

    pub fn copy_into(&self, d: &mut Self) {
        if self.retired == 0 {
            d.pairs.clone_from(&self.pairs);
        } else {
            d.pairs.clear();
            d.pairs.extend(self.live_pairs().copied());
        }
        d.retired = 0;
        d.mutated = true;
        d.two.clone_from(&self.two);
        d.four.clone_from(&self.four);
        d.eight.clone_from(&self.eight);
    }
    pub fn bytes(&self) -> usize {
        self.pairs.len() * size_of::<Pair>()
            + (2 * self.two.len() + 4 * self.four.len() + 8 * self.eight.len()) * size_of::<Warm>()
    }
    fn clear(&mut self) {
        self.pairs.clear();
        self.retired = 0;
        self.two.clear();
        self.four.clear();
        self.eight.clear();
    }
    pub fn warm<'a>(&'a self, p: &'a Pair) -> &'a [Warm] {
        let a: &[Warm] = match &p.storage {
            Storage::Inline1(w) => ::core::slice::from_ref(w),
            Storage::Slab2(i) => &self.two[*i],
            Storage::Slab4(i) => &self.four[*i],
            Storage::Slab8(i) => &self.eight[*i],
        };
        &a[..p.count as usize]
    }
    pub(super) fn reset_body_impulses(&mut self, owner: BodyId) {
        for i in 0..self.pairs.len() {
            if self.pairs[i].bodies.contains(&owner) {
                for w in self.warm_mut(i) {
                    w.lambda.fill(0.);
                    w.slide = Vec3::ZERO;
                    w.roll = Vec3::ZERO;
                    w.spin = 0.;
                }
            }
        }
    }
    pub fn warm_mut(&mut self, i: usize) -> &mut [Warm] {
        let p = &mut self.pairs[i];
        let a: &mut [Warm] = match &mut p.storage {
            Storage::Inline1(w) => ::core::slice::from_mut(w),
            Storage::Slab2(i) => &mut self.two[*i],
            Storage::Slab4(i) => &mut self.four[*i],
            Storage::Slab8(i) => &mut self.eight[*i],
        };
        &mut a[..p.count as usize]
    }
    fn add(&mut self, p: Pair, w: &[Warm]) {
        self.allocate(p).copy_from_slice(w);
    }
    fn allocate(&mut self, mut p: Pair) -> &mut [Warm] {
        p.storage = match p.count {
            0 | 1 => Storage::Inline1(Warm::default()),
            2 => {
                self.two.push(Default::default());
                Storage::Slab2(self.two.len() - 1)
            }
            3 | 4 => {
                self.four.push(Default::default());
                Storage::Slab4(self.four.len() - 1)
            }
            _ => {
                self.eight.push(Default::default());
                Storage::Slab8(self.eight.len() - 1)
            }
        };
        let i = self.pairs.len();
        self.pairs.push(p);
        self.warm_mut(i)
    }
}

// Reverse edges into the active cache. Retiring a pair leaves its position
// intact until detection compacts the cache, preserving warm-start order.
#[derive(Default)]
pub(super) struct ContactIndex {
    heads: Vec<usize>,
    previous: Vec<[usize; 2]>,
    valid: bool,
    used_by_edits: bool,
}
impl ContactIndex {
    pub(super) fn reset(&mut self) {
        self.valid = false;
    }
    fn update(&mut self, pairs: &[Pair], slots: usize) {
        const END: usize = usize::MAX;
        if !self.valid {
            self.previous.clear();
            self.heads.fill(END);
            self.valid = true;
        }
        self.heads.resize(slots, END);
        for (i, p) in pairs.iter().enumerate().skip(self.previous.len()) {
            let mut prev = [END; 2];
            if p.is_live() {
                for (body, prev) in p.bodies.into_iter().zip(&mut prev) {
                    *prev = ::core::mem::replace(&mut self.heads[body.index as usize], i);
                }
            }
            self.previous.push(prev);
        }
    }
    fn incident<'a>(&'a self, pairs: &'a [Pair], body: BodyId) -> impl Iterator<Item = usize> + 'a {
        let mut i = self.heads[body.index as usize];
        ::core::iter::from_fn(move || {
            while let Some(prev) = self.previous.get(i) {
                let p = &pairs[i];
                let edge = i;
                let side = usize::from(p.bodies[0].index != body.index);
                i = prev[side];
                if p.is_live() && p.bodies[side] == body {
                    return Some(edge);
                }
            }
            None
        })
    }
}
// Each block owns a contiguous run of canonical keys, independent of SIMD
// width and worker count. Persistent warm starts can refresh independently.
// Only the ordered merge touches the island graph or publishes events.
const BLOCK: usize = 32;
const BLOCK_STRIDE: usize = BLOCK * 8;
#[derive(Default)]
struct NarrowBlock {
    persistent: bool,
    has_mesh: bool,
    seams: Vec<(ShapeId, ShapeId, usize, bool)>,
    manifolds: Vec<Manifold3d>,
    mesh: Vec<Manifold3d>,
    // Slots follow the canonical block keys, regardless of worker assignment.
    triangle_cache: Vec<Option<([ShapeId; 2], geom::trimesh::MeshCandidateCache3d)>>,
    hits: Vec<(PairKey, usize)>,
    tight: usize,
    box_nanos: u64,
    box_pairs: usize,
    penetration: f32,
    error: Option<PhysicsError>,
}
fn is_touching(m: &Manifold3d, persisted: bool) -> bool {
    let limit = if persisted { 1e-5 } else { 0. };
    m.points().iter().any(|p| p.separation <= limit)
}
impl NarrowBlock {
    // An unchanged sequence of single manifolds has no new endpoints or
    // sleeping proxies. Verify the whole sequence before updating in place.
    fn persistent_pairs(&self, previous: &[Pair]) -> bool {
        self.hits.len() == previous.len()
            && self
                .hits
                .iter()
                .zip(previous)
                .all(|(&(key, n), p)| n == 1 && p.count == 1 && key == p.key)
    }
    fn refresh(&self, start: usize, pairs: &mut [Pair], transitions: &mut [bool]) -> bool {
        let mut any_changed = false;
        for (i, (p, m)) in pairs.iter_mut().zip(&self.manifolds).enumerate() {
            p.start = start + i;
            let touching = is_touching(m, p.touching && p.sensor.is_none());
            let changed = touching != p.touching;
            transitions[i] = changed;
            any_changed |= changed;
            p.touching = touching;
            if let Storage::Inline1(w) = &mut p.storage {
                let aligned = w.normal.dot(m.normal) > 0.9;
                if !aligned || w.count != 4 || m.point_count != 4 || !same_witnesses(w, m) {
                    let mut next = Warm::default();
                    if aligned {
                        next.slide = w.slide;
                        next.roll = w.roll;
                        next.spin = w.spin;
                        next.last_h = w.last_h;
                        transfer_loads(w, m, &mut next);
                    }
                    next.set_geometry(m);
                    *w = next;
                    continue;
                }
                w.normal = m.normal;
                w.anchors = m.points.map(|p| [p.local_anchor_a, p.local_anchor_b]);
            }
        }
        any_changed
    }
    fn collide<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        keys: &[PairKey],
        cold: &Bvh4Tree3d,
        suppressed: &[(BodyId, BodyId)],
        filter: &dyn PureParallelContactFilter,
        clock: Option<fn() -> u64>,
    ) -> Res {
        self.hits.clear();
        self.seams.clear();
        self.tight = 0;
        self.box_nanos = 0;
        self.box_pairs = 0;
        self.penetration = 0.;
        self.manifolds.clear();
        let mode = s.config.simd_mode;
        for (slot, &key) in keys.iter().enumerate() {
            let (x, y) = key.shapes();
            let a = s.by_index(x);
            let c = s.by_index(y);
            let da = a.data();
            let dc = c.data();
            let sa = s.slot(a.owner)?;
            let sc = s.slot(c.owner)?;
            let sensor = if da.is_sensor {
                Some(0)
            } else if dc.is_sensor {
                Some(1)
            } else {
                None
            };
            if (sensor.is_none()
                && sa.body_type() != BodyType::Dynamic
                && sc.body_type() != BodyType::Dynamic)
                || !da.filter.matches(dc.filter)
                || s.ignored.contains(a.owner, c.owner)
                || (!suppressed.is_empty()
                    && suppressed.binary_search(&sorted(a.owner, c.owner)).is_ok())
                || !filter.should_collide(a.id, a.owner, da.user_data, c.id, c.owner, dc.user_data)
            {
                continue;
            }
            let ba = s.sim(sa);
            let bc = s.sim(sc);
            let ta = pose(ba, ba.position, da);
            let tc = pose(bc, ba.position, dc);
            let limit = if sensor.is_some() {
                0.0
            } else {
                s.config.speculative_distance
            };
            // The box SAT starts with three face tests in the relative frame.
            // Recomputing both world AABBs first duplicates the candidate test.
            let (left, right) = (da.shape.baked(), dc.shape.baked());
            if left.is_empty() || right.is_empty() {
                continue;
            }
            let boxes = matches!((left, right), (Shape3d::Box(_), Shape3d::Box(_)));
            if !boxes
                && !matches!(left, Shape3d::HalfSpace(_))
                && !matches!(right, Shape3d::HalfSpace(_))
            {
                // Work in the same rebased coordinates as geometry (including f64 worlds).
                let aabb = left.compute_aabb(ta);
                let pad = Vec3::splat(limit);
                if !Aabb3::new(aabb.min - pad, aabb.max + pad).intersects(right.compute_aabb(tc)) {
                    continue;
                }
            }
            self.tight += 1;
            let start = self.manifolds.len();
            match (left, right) {
                (Shape3d::HalfSpace(_), _) | (_, Shape3d::HalfSpace(_)) => {
                    let flip = matches!(left, Shape3d::HalfSpace(_));
                    let (body, desc, ground, plane) = if flip {
                        (bc, dc, ba, da)
                    } else {
                        (ba, da, bc, dc)
                    };
                    let origin = query::instance(body, desc);
                    let local_plane = planes::relative(ground, plane, origin).ok_or(BAD)?;
                    let tf = Transform3 {
                        p: Vec3::ZERO,
                        q: body.rotation * desc.local_transform.q,
                    };
                    let mut m = geom::collide_shape_3d(
                        &desc.shape,
                        tf,
                        &local_plane,
                        Transform3::IDENTITY,
                        limit,
                        mode,
                    );
                    if m.point_count != 0 {
                        let surface = query::relative_instance(ground, plane, origin);
                        for p in &mut m.points[..m.point_count as usize] {
                            p.local_anchor_b = surface.q.inv_rotate(p.local_anchor_b - surface.p);
                            p.point += origin.sub_to_f32(ba.position.to_dvec3());
                        }
                        self.manifolds.push(if flip { m.flip() } else { m });
                    }
                }
                (Shape3d::TriMesh(mesh), other) | (other, Shape3d::TriMesh(mesh)) => {
                    self.has_mesh = true;
                    let flip = matches!(left, Shape3d::TriMesh(_));
                    let (query, surface) = if flip { (tc, ta) } else { (ta, tc) };
                    if self.triangle_cache.len() <= slot {
                        self.triangle_cache.resize_with(BLOCK, || None);
                    }
                    let ids = [a.id, c.id];
                    let (saved, cache) =
                        self.triangle_cache[slot].get_or_insert_with(|| (ids, Default::default()));
                    if *saved != ids {
                        *saved = ids;
                        *cache = Default::default();
                    }
                    geom::manifold::visit_cached_trimesh_3d(
                        other,
                        query,
                        mesh,
                        surface,
                        limit,
                        mode,
                        cache,
                        |m| self.manifolds.push(if flip { m.flip() } else { m }),
                    );
                }
                (m @ (Shape3d::HeightField(_) | Shape3d::Voxels(_)), other) => {
                    if let Some(patch) =
                        flat_grid(m, ta, other, tc, limit, true, mode, &mut self.mesh)
                    {
                        self.manifolds.push(patch);
                    } else {
                        geom::collide_surface_3d(other, tc, m, ta, limit, mode, &mut self.mesh);
                        self.manifolds
                            .extend(self.mesh.iter().copied().map(Manifold3d::flip));
                    }
                }
                (other, m @ (Shape3d::HeightField(_) | Shape3d::Voxels(_))) => {
                    if let Some(patch) =
                        flat_grid(m, tc, other, ta, limit, false, mode, &mut self.mesh)
                    {
                        self.manifolds.push(patch);
                    } else {
                        geom::collide_surface_3d(other, ta, m, tc, limit, mode, &mut self.mesh);
                        self.manifolds.extend_from_slice(&self.mesh);
                    }
                }
                _ => {
                    let mut m = aligned_faces(left, ta, right, tc, limit).unwrap_or_else(|| {
                        let time = clock.filter(|_| boxes);
                        let begin = time.map_or(0, |now| now());
                        let mut result = general_contact(left, ta, right, tc, limit, mode);
                        if let Some(now) = time {
                            self.box_nanos += now().saturating_sub(begin);
                            self.box_pairs += 1;
                        }
                        if result.point_count == 4 && boxes {
                            result.points.sort_unstable_by_key(|p| p.feature_id);
                        }
                        result
                    });
                    if m.point_count == 4
                        && !boxes
                        && (matches!(left, Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_))
                            || matches!(right, Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_)))
                    {
                        // Cap clips are cyclic. Pair opposite rim witnesses to balance
                        // the torque of a normal load without changing feature IDs.
                        m.points.swap(1, 2);
                    }
                    if m.point_count != 0 {
                        self.manifolds.push(m);
                    }
                }
            }

            // A speculative witness segment cannot transmit load across a wall.
            if sensor.is_none()
                && sa.body_type() == BodyType::Dynamic
                && sc.body_type() == BodyType::Dynamic
                && cold.leaf_count() != 0
            {
                for m in &mut self.manifolds[start..] {
                    let mut n = 0;
                    for i in 0..m.point_count as usize {
                        let p = m.points[i];
                        let mut blocked = false;
                        if p.separation > 0. {
                            let x = ta.transform_point(p.local_anchor_a);
                            let y = tc.transform_point(p.local_anchor_b);
                            let ray = Ray3d {
                                origin: x,
                                dir: y - x,
                                max_t: 1.,
                            };
                            let area = Aabb3::from_f64_offset(
                                Aabb3::new(x.min(y), x.max(y)),
                                ba.position.to_dvec3(),
                            );
                            cold.query_aabb_with(area, da.filter, mode, |j| {
                                let sh = s.by_index(j);
                                let d = sh.data();
                                if !blocked
                                    && !d.is_sensor
                                    && d.filter.matches(dc.filter)
                                    && let Ok(slot) = s.slot(sh.owner)
                                    && slot.body_type() == BodyType::Static
                                {
                                    blocked = geom::raycast_shape_3d(
                                        &d.shape,
                                        pose(s.sim(slot), ba.position, d),
                                        ray,
                                        mode,
                                    )
                                    .is_some_and(|h| h.t > 0. && h.t < 1.);
                                }
                            });
                        }
                        if !blocked {
                            m.points[n] = p;
                            n += 1;
                        }
                    }
                    m.point_count = n as u8;
                }
                let mut write = start;
                for read in start..self.manifolds.len() {
                    if self.manifolds[read].point_count != 0 {
                        if read != write {
                            self.manifolds[write] = self.manifolds[read];
                        }
                        write += 1;
                    }
                }
                self.manifolds.truncate(write);
            }
            let count = self.manifolds.len() - start;
            if count > 8 {
                return Err(PhysicsError::CapacityExceeded);
            }
            if count > 0 {
                for m in &self.manifolds[start..] {
                    for p in m.points() {
                        self.penetration = max_f32(self.penetration, -p.separation);
                    }
                }
                if sensor.is_none() {
                    for (target, query, slot, flip) in [(a, c, sa, true), (c, a, sc, false)] {
                        if slot.body_type() != BodyType::Dynamic
                            && matches!(
                                target.data().shape.baked(),
                                Shape3d::HeightField(_)
                                    | Shape3d::Voxels(_)
                                    | Shape3d::TriMesh(_)
                                    | Shape3d::Box(_)
                            )
                        {
                            for index in start..start + count {
                                self.seams.push((query.id, target.id, index, flip));
                            }
                        }
                    }
                }
                self.hits.push((key, count));
            }
        }
        Ok(())
    }
}
impl Broad {
    #[inline(always)]
    pub(super) fn compact_keys(&mut self) {
        if self.dirty_keys {
            self.keys.retain(|k| self.table.find(*k).is_some());
            self.keys.sort_unstable();
            self.keys.dedup();
            self.dirty_keys = false;
        }
    }
    pub(super) fn partition(&mut self, pairs: usize) -> Res<usize> {
        let n = pairs.div_ceil(BLOCK);
        if n >= 1 << 31 {
            return Err(PhysicsError::CapacityExceeded);
        }
        if n > self.blocks.len() {
            let add = n - self.blocks.len();
            self.blocks
                .try_reserve(add)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            while self.blocks.len() < n {
                let mut manifolds = Vec::new();
                manifolds
                    .try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut mesh = Vec::new();
                mesh.try_reserve_exact(8)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut hits = Vec::new();
                hits.try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut seams = Vec::new();
                seams
                    .try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                let mut triangle_cache = Vec::new();
                triangle_cache
                    .try_reserve_exact(BLOCK)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                self.blocks.push(NarrowBlock {
                    manifolds,
                    mesh,
                    hits,
                    seams,
                    triangle_cache,
                    ..Default::default()
                });
            }
        }
        self.offsets.clear();
        self.offsets
            .try_reserve(n.saturating_add(1))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.offsets.extend((0..n).map(|i| i * BLOCK));
        self.offsets.push(pairs);
        if self.candidate_mask.capacity() < pairs {
            reserve(&mut self.candidate_mask, pairs)?;
        }
        reserve(&mut self.seams, pairs.saturating_mul(8))?;
        reserve(&mut self.retiring, pairs)?;
        reserve(&mut self.transitions, pairs)?;
        reserve(&mut self.wake_sets, pairs.min(256))?;
        reserve(&mut self.mesh_cache_keys, pairs)?;
        reserve(&mut self.mesh_cache_scratch, pairs)?;
        Ok(n)
    }
    pub(super) fn modified(&self, index: usize) -> &SolverContact3d {
        &self.overrides[index / BLOCK_STRIDE][index % BLOCK_STRIDE]
    }
    pub(super) fn manifold(&self, index: usize) -> &Manifold3d {
        &self.blocks[index / BLOCK_STRIDE].manifolds[index % BLOCK_STRIDE]
    }
}
#[derive(Clone, Copy)]
pub(super) struct Finalized<P> {
    pub(super) sim: BodySim3d<P>,
    state: BodyState3d,
    single: Option<(DynamicProxyId, Aabb3)>,
    movement: Vec3,
    quarantined: bool,
}
fn extent<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d) -> f32 {
    if d.is_sensor || matches!(d.shape.baked(), Shape3d::HalfSpace(_)) || d.shape.is_empty() {
        return 0.;
    }
    let a = d.shape.compute_aabb(d.local_transform);
    (a.max - b.center)
        .abs()
        .max((a.min - b.center).abs())
        .length()
}
fn finish_body<P: WorldPos3>(
    b: BodySim3d<P>,
    mut v: BodyState3d,
    slot: BodySlot,
    c: SolverConfig,
    dt: f32,
    extent: f32,
) -> (BodySim3d<P>, BodyState3d, Vec3, bool) {
    let mut quarantined = false;
    let (p, q) = b.integrated_pose(v);
    let mut sim = b;
    if v.flags == 0
        && valid_pos(p)
        && q.is_finite()
        && v.ang_vel.is_finite()
        && v.lin_vel.is_finite()
    {
        sim.position = p;
        sim.rotation = q;
        v.finish_velocities(slot.locked_axes().0);
    } else {
        quarantined = true;
        sim.target = None;
        v = Default::default();
    }
    if let Some((p, q)) = sim.target.take()
        && slot.body_type() == BodyType::Kinematic
    {
        sim.position = p;
        sim.rotation = q;
        v = Default::default();
    }
    sim.clear_forces();
    let movement = sim.position.sub_to_f32(b.position);
    let turn = 2. * Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z).length();
    let drift = v.delta_pos.length() + turn * extent;
    v.delta_pos = Vec3::ZERO;
    v.delta_rot = Quat::IDENTITY;
    if c.enable_sleeping
        && slot.body_type() == BodyType::Dynamic
        && slot.flags() & body_flags::ENABLE_SLEEP != 0
        && drift <= 2. * dt * c.sleep_linear_threshold
        && v.lin_vel.length() + v.ang_vel.length() * extent <= c.sleep_linear_threshold
        && v.ang_vel.length_squared() <= c.sleep_angular_threshold * c.sleep_angular_threshold
    {
        sim.sleep += dt;
    } else {
        sim.sleep = 0.0;
    }
    (sim, v, movement, quarantined)
}

#[derive(Default)]
pub(super) struct Broad {
    pub contact_index: ContactIndex,
    pub sleep_graph: PersistentIslandGraph,
    pub sleep_nodes: Vec<u32>,
    retiring: Vec<usize>,
    pub ccd: CcdScratch,
    seams: Vec<Seam>,
    pub table: PersistentPairTable,
    pub keys: Vec<PairKey>,
    pub candidates: Vec<PairKey>,
    candidate_mask: Vec<u8>,
    pub found: Vec<(u32, u32)>,
    pub moved: Vec<u32>,
    blocks: Vec<NarrowBlock>,
    has_mesh_cache: bool,
    mesh_cache_keys: Vec<PairKey>,
    mesh_cache_scratch: Vec<(PairKey, [ShapeId; 2], geom::trimesh::MeshCandidateCache3d)>,
    offsets: Vec<usize>,
    pub next: Contacts,
    transitions: Vec<bool>,
    pub wake: Vec<BodyId>,
    wake_sets: Vec<u32>,
    wake_pairs: Vec<PairKey>,
    preview: NarrowBlock,
    pub static_wakes: Vec<BodyId>,
    pub supports: Vec<Vec<BodyId>>,
    pub members: Vec<u32>,
    pub sleep: Vec<u32>,
    pub suppressed: Vec<(BodyId, BodyId)>,
    pub dirty_keys: bool,
    pub relink: bool,
    pub cold_changed: bool,
    pub hook_cache: hooks::HookCache,
    pub modified_contacts: bool,
    pub overrides: Vec<Vec<SolverContact3d>>,
    pub chunks_changed: bool,
    pub persistent_contacts: bool,
    contacts_mutated: bool,
}
pub(super) fn sorted(a: BodyId, b: BodyId) -> (BodyId, BodyId) {
    (a.min(b), a.max(b))
}
impl<P: WorldPos3> World3dCore<P> {
    /// Current number of contact patches for a shape pair.
    pub fn manifold_count(&self, a: ShapeId, b: ShapeId) -> usize {
        self.s
            .contacts
            .live_pairs()
            .find(|p| p.shapes == [a.min(b), a.max(b)])
            .map_or(0, |p| p.count as usize)
    }
    /// Drop ephemeral mesh traversal results without changing physics.
    pub fn clear_triangle_cache(&mut self) {
        self.broad.preview.triangle_cache.clear();
        self.broad.has_mesh_cache = false;
        self.broad.mesh_cache_keys.clear();
        self.broad.mesh_cache_scratch.clear();
        for block in &mut self.broad.blocks {
            block.has_mesh = false;
            block.mesh.clear();
            block.triangle_cache.clear();
        }
    }
    // Reverse edges include suspended joints whose anchors may be far outside
    // either shape. Geometry additions use the inactive BVH separately.
    pub(super) fn index_slab(&mut self, slab: &SleepingIslandSlab3d<P>, insert: bool) {
        let key = slab.bodies[0].id;
        for id in slab.contacts.pairs.iter().flat_map(|p| p.bodies).chain(
            slab.joints
                .iter()
                .flat_map(|j| [j.desc.body_a, j.desc.body_b]),
        ) {
            if self
                .s
                .slot(id)
                .is_ok_and(|s| s.body_type() == BodyType::Dynamic && s.set_index != SET_DISABLED)
            {
                continue;
            }
            let i = id.index as usize;
            let lists = &mut self.broad.supports;
            if i >= lists.len() {
                lists.resize_with(i + 1, Vec::new);
            }
            let list = &mut lists[i];
            match (list.binary_search(&key), insert) {
                (Ok(k), false) => {
                    list.remove(k);
                }
                (Err(k), true) => list.insert(k, key),
                _ => {}
            }
        }
    }
    pub(super) fn plan_static_shape(&mut self, b: BodySim3d<P>, shape: &ShapeDesc3d) -> Res {
        self.broad.static_wakes.clear();
        if matches!(shape.shape.baked(), Shape3d::HalfSpace(_)) {
            self.collect_plane_wakes(b, shape);
            return self.plan_wakes();
        }
        if shape.shape.is_empty() {
            return Ok(());
        }
        self.collect_overlaps(
            proxy_bounds(&b, shape, self.s.config.speculative_distance),
            shape.filter,
        );
        self.plan_wakes()
    }
    pub(super) fn plan_static_body(&mut self, b: BodySim3d<P>) -> Res {
        self.collect_static_body(b)?;
        self.plan_wakes()
    }
    pub(super) fn collect_static_body(&mut self, b: BodySim3d<P>) -> Res {
        self.broad.static_wakes.clear();
        let mut cursor = b.head;
        while let Some(id) = cursor {
            let sh = self.s.shape(id)?;
            cursor = sh.next;
            if matches!(sh.data().shape.baked(), Shape3d::HalfSpace(_)) {
                self.collect_plane_wakes(b, &sh.data().clone());
                continue;
            }
            if sh.data().shape.is_empty() {
                continue;
            }
            self.collect_overlaps(
                proxy_bounds(&b, sh.data(), self.s.config.speculative_distance),
                sh.data().filter,
            );
        }
        Ok(())
    }
    pub(super) fn collect_overlaps(&mut self, area: Aabb3, filter: CollisionFilter) {
        if self.s.sets.sleeping_directory().is_empty() {
            return;
        }
        if self.broad.cold_changed {
            self.inactive.flush_sparse_bounds();
        }
        self.inactive
            .snapshot()
            .query_aabb_with(area, filter, self.s.config.simd_mode, |i| {
                let sh = self.s.by_index(i);
                if let Ok(slot) = self.s.slot(sh.owner)
                    && slot.set_index >= FIRST_SLEEPING_SET
                    && filter.matches(sh.data().filter)
                    && self.s.bounds(sh).intersects(area)
                {
                    self.broad.static_wakes.push(sh.owner);
                }
            });
    }
    pub(super) fn plan_wakes(&mut self) -> Res {
        self.broad.static_wakes.sort_unstable();
        self.broad.static_wakes.dedup();
        for i in 0..self.broad.static_wakes.len() {
            self.preflight_wake(self.broad.static_wakes[i])?;
        }
        Ok(())
    }
    pub(super) fn commit_wakes(&mut self) -> Res {
        for i in 0..self.broad.static_wakes.len() {
            self.wake_body(self.broad.static_wakes[i])?;
        }
        self.broad.static_wakes.clear();
        Ok(())
    }
    pub(super) fn preflight_wake(&mut self, id: BodyId) -> Res {
        if self.limits.is_none() {
            return Ok(());
        }
        let slot = self.s.slot(id)?;
        if slot.set_index >= FIRST_SLEEPING_SET {
            let slab = self.s.sets.sleeping_directory()
                [(slot.set_index - FIRST_SLEEPING_SET) as usize]
                .clone()
                .ok_or(BAD)?;
            for b in &slab.bodies {
                self.preflight_body(b.id)?;
            }
        }
        Ok(())
    }
    pub(super) fn wake_all(&mut self) -> Res {
        self.cold_scans += 1;
        if self.limits.is_some() {
            for i in 0..self.s.sets.sleeping_directory().len() {
                if let Some(s) = &self.s.sets.sleeping_directory()[i] {
                    self.preflight_wake(s.bodies[0].id)?;
                }
            }
        }
        for i in 0..self.s.sets.sleeping_directory().len() {
            if let Some(s) = &self.s.sets.sleeping_directory()[i] {
                self.wake_body(s.bodies[0].id)?;
            }
        }
        Ok(())
    }
    /// Restore every member and cached constraint in the sleeping component.
    pub fn wake_body(&mut self, id: BodyId) -> Res {
        let slot = self.s.slot(id)?;
        if slot.set_index < FIRST_SLEEPING_SET {
            if slot.set_index == SET_AWAKE {
                self.s.sim_mut(slot).sleep = 0.0;
            }
            return Ok(());
        }
        self.preflight_wake(id)?;
        self.solver.invalidate_plan();
        self.s.sets.prepare_sleeping_write(&mut self.pools.roots);
        let slab = self.s.sets.take_sleeping_set(slot.set_index).ok_or(BAD)?;
        self.index_slab(&slab, false);
        for &b in &slab.bodies {
            self.note_move(&b, false, true, false);
            let mut s = self.s.slot(b.id)?;
            let mut cur = b.head;
            while let Some(id) = cur {
                cur = self.s.shape(id)?.next;
                self.proxy(id, false)?;
            }
            s.set_index = SET_AWAKE;
            self.put(s, BodySim3d { sleep: 0.0, ..b }, Default::default())?;
            self.proxies(self.s.slot(b.id)?, true)?;
        }
        for &p in &slab.contacts.pairs {
            self.s
                .contacts
                .add(Pair { start: 0, ..p }, slab.contacts.warm(&p));
        }
        self.s.contacts.mutated = true;
        self.s.links.extend_from_slice(&slab.joints);
        if Arc::strong_count(&slab) == 1 && self.pools.sleep.len() < self.pools.sleep.capacity() {
            self.pools.sleep.push(slab);
        }
        Ok(())
    }
    pub(super) fn unlink(&mut self, a: BodyId, b: BodyId) {
        if let Some(i) = self.islands.island_of(a.index)
            && self.islands.island_of(b.index) == Some(i)
            && self.islands.body_count(i) > 1
        {
            self.islands.mark_edge_removed(i);
        }
    }
    fn forget(&mut self, i: u32, sh: Option<ShapeId>) {
        let b = &mut self.broad;
        b.candidates.clear();
        b.table.visit_body_pairs(i, |k| {
            let (x, y) = k.shapes();
            if sh.is_none_or(|h| h.index == x || h.index == y) {
                b.found.push((x, y));
            }
        });
        for (x, y) in b.found.drain(..) {
            b.table.remove_pair(PairKey::new(x, y));
        }
        b.dirty_keys = true;
    }
    pub(super) fn plan_dependents(&mut self, id: BodyId) -> Res {
        if self.limits.is_some()
            && let Some(list) = self.broad.supports.get(id.index as usize)
        {
            for i in 0..list.len() {
                self.preflight_wake(self.broad.supports[id.index as usize][i])?;
            }
        }
        Ok(())
    }
    pub(super) fn wake_dependents(&mut self, id: BodyId) -> Res {
        self.plan_dependents(id)?;
        while let Some(other) = self
            .broad
            .supports
            .get(id.index as usize)
            .and_then(|list| list.first())
            .copied()
        {
            self.wake_body(other)?;
        }
        Ok(())
    }
    pub(super) fn invalidate(&mut self, id: BodyId, shape: Option<ShapeId>) -> Res {
        let slot = self.s.editable(id)?;
        if let Some(shape) = shape
            && slot.set_index == SET_STATIC
        {
            // A compound static body may support many unrelated islands. Merge
            // the old footprint with any proposed footprint before waking.
            let old = self.s.shape(shape)?;
            if matches!(old.data().shape.baked(), Shape3d::HalfSpace(_)) {
                self.collect_plane_wakes(*self.s.sim(slot), &old.data().clone())
            } else {
                self.collect_overlaps(self.s.bounds(old), old.data().filter);
            }
            for event in &self.s.sensors.prev {
                if event.sensor_shape == shape || event.visitor_shape == shape {
                    for other in [event.sensor_body, event.visitor_body] {
                        if self
                            .s
                            .slot(other)
                            .is_ok_and(|slot| slot.set_index >= FIRST_SLEEPING_SET)
                        {
                            self.broad.static_wakes.push(other);
                        }
                    }
                }
            }
            // A cached sensor witness can outlive geometric overlap at freeze.
            if let Some(list) = self.broad.supports.get(id.index as usize) {
                for &other in list {
                    let set = self.s.slot(other)?.set_index;
                    let slab = self.s.sets.sleeping_directory()
                        [(set - FIRST_SLEEPING_SET) as usize]
                        .as_ref()
                        .ok_or(BAD)?;
                    if slab
                        .contacts
                        .pairs
                        .iter()
                        .any(|p| p.shapes.contains(&shape))
                    {
                        self.broad.static_wakes.push(other);
                    }
                }
            }
            self.plan_wakes()?;
            self.commit_wakes()?;
        } else {
            self.wake_body(id)?;
            self.wake_dependents(id)?;
        }
        self.reset_links(id);
        self.retire_contacts(id, shape);
        Ok(())
    }
    pub(super) fn retire_contacts(&mut self, id: BodyId, shape: Option<ShapeId>) {
        self.broad.contacts_mutated = true;
        self.forget(id.index, shape);
        self.s.sensors.retire(id, shape, &mut self.s.pending);
        let s = &mut self.s;
        let b = &mut self.broad;
        if s.contacts.len() == 0 {
            return;
        }
        let pairs = &mut s.contacts.pairs;
        b.contact_index.used_by_edits = true;
        b.contact_index.update(pairs, s.slots.len());
        b.retiring.extend(
            b.contact_index
                .incident(pairs, id)
                .filter(|&i| shape.is_none_or(|v| pairs[i].shapes.contains(&v))),
        );
        for i in b.retiring.drain(..).rev() {
            let p = &mut pairs[i];
            if p.touching {
                s.pending.push(p);
            }
            if let Some(i) = self.islands.island_of(p.bodies[0].index)
                && self.islands.island_of(p.bodies[1].index) == Some(i)
                && self.islands.body_count(i) > 1
            {
                self.islands.mark_edge_removed(i);
            }
            p.shapes[0] = ShapeId::NULL;
            s.contacts.retired += 1;
        }
    }
    fn ingest(&mut self) -> Res {
        let b = &mut self.broad;
        for (x, y) in b.found.drain(..) {
            let key = PairKey::new(x, y);
            if b.table.find(key).is_some() {
                continue;
            }
            let (x, y) = key.shapes();
            let a = self.s.by_index(x);
            let c = self.s.by_index(y);
            if a.owner == c.owner || a.id.is_null() || c.id.is_null() {
                continue;
            }
            if self.s.slot(a.owner)?.set_index != SET_AWAKE
                && self.s.slot(c.owner)?.set_index != SET_AWAKE
            {
                continue;
            }
            b.table.insert_or_touch(key, a.owner.index, c.owner.index)?;
            b.keys.push(key);
            b.dirty_keys = true;
        }
        Ok(())
    }
    pub(super) fn publish(&mut self) -> Res {
        if !self.dirty {
            return Ok(());
        }
        let mode = self.s.config.simd_mode;
        self.awake.commit_updates(1.0);
        let cold_changed = self.broad.cold_changed;
        if cold_changed {
            self.inactive.commit_sparse_updates();
            self.broad.cold_changed = false;
        }
        let cold = self.inactive.snapshot();
        let b = &mut self.broad;
        b.moved.clear();
        for &p in self.awake.moved_proxies() {
            if let Some(sh) = self.awake.proxy(p) {
                b.moved.push(sh.leaf_id);
            }
        }
        let s = &self.s;
        let awake = &self.awake;
        let fat = |i| {
            let sh = s.by_index(i);
            let Some(p) = self.proxies_by_shape[i as usize] else {
                return Some(s.bounds(sh));
            };
            let tree = if s.slot(sh.owner).ok()?.set_index == SET_AWAKE {
                awake
            } else {
                &self.inactive
            };
            Some(tree.proxy(p)?.fat_aabb)
        };
        if b.table.prune_separated_for_moved(&b.moved, |a, c| {
            fat(a).zip(fat(c)).is_some_and(|(x, y)| x.intersects(y))
        }) != 0
        {
            b.dirty_keys = true;
        }
        self.awake.query_moved_self_pairs(mode, &mut b.found);
        self.ingest()?;
        self.awake
            .query_moved_vs_tree(&cold, mode, &mut self.broad.found);
        self.ingest()?;
        if cold_changed {
            self.inactive
                .query_moved_vs_tree(&self.awake.snapshot(), mode, &mut self.broad.found);
            self.ingest()?;
        }
        if !self.s.chunks.entries.is_empty() {
            let b = &mut self.broad;
            let mut query = |p: &DynamicProxy3d| {
                self.s.chunks.visit(
                    chunk_search(p.fat_aabb, self.s.config.speculative_distance),
                    p.filter,
                    mode,
                    |i| b.found.push((p.leaf_id, i)),
                )
            };
            if b.chunks_changed {
                let mut i = 0;
                while let Some(id) = self.awake.active_proxy(i) {
                    if let Some(p) = self.awake.proxy(id) {
                        query(p)
                    }
                    i += 1;
                }
                b.chunks_changed = false;
            } else {
                for &id in self.awake.moved_proxies() {
                    if let Some(p) = self.awake.proxy(id) {
                        query(p)
                    }
                }
            }
            self.ingest()?;
        }
        self.dirty = false;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }
    // Simulate discovery from each newly awake island while all proxies are
    // still in the inactive tree. Only cold/cold pairs can be new on retry.
    fn preflight_detection(&mut self, filter: &dyn PureParallelContactFilter, limit: usize) -> Res {
        let s = &self.s;
        let b = &mut self.broad;
        b.wake_sets.clear();
        b.wake_pairs.clear();
        for &id in &b.wake {
            b.wake_sets.push(s.slot(id)?.set_index);
        }
        b.wake_sets.sort_unstable();
        b.wake_sets.dedup();
        let tree = self.inactive.snapshot();
        let mode = s.config.simd_mode;
        let mut index = 0;
        while index < b.wake_sets.len() {
            let set = b.wake_sets[index];
            index += 1;
            let slab = s.sets.sleeping_directory()[(set - FIRST_SLEEPING_SET) as usize]
                .as_ref()
                .ok_or(BAD)?;
            for body in &slab.bodies {
                if !s.ids.planes.is_empty() {
                    s.plane_pairs(
                        body,
                        &mut b.wake_pairs,
                        limit.saturating_sub(b.candidates.len()),
                    )?;
                }
                let mut cursor = body.head;
                while let Some(id) = cursor {
                    let sh = s.shape(id)?;
                    cursor = sh.next;
                    if sh.data().shape.is_empty() {
                        continue;
                    }
                    let area = s.bounds(sh);
                    let mask = sh.data().filter;
                    let start = b.wake_pairs.len();
                    let mut visit = |i| {
                        let other = s.by_index(i);
                        if other.owner != body.id
                            && mask.matches(other.data().filter)
                            && area.intersects(s.bounds(other))
                        {
                            let key = PairKey::new(id.index, i);
                            if !b.wake_pairs.contains(&key) {
                                b.wake_pairs.push(key);
                            }
                        }
                    };
                    tree.query_aabb_with(area, mask, mode, &mut visit);
                    s.chunks.visit(
                        chunk_search(area, s.config.speculative_distance),
                        mask,
                        mode,
                        visit,
                    );
                    if b.candidates.len() + b.wake_pairs.len() > limit {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    for key in &b.wake_pairs[start..] {
                        b.preview.collide(
                            s,
                            ::core::slice::from_ref(key),
                            self.inactive.committed(),
                            &b.suppressed,
                            filter,
                            None,
                        )?;
                        if b.preview.hits.is_empty() {
                            continue;
                        }
                        let (x, y) = key.shapes();
                        let owner = s.by_index(if x == id.index { y } else { x }).owner;
                        let other = s.slot(owner)?.set_index;
                        if other >= FIRST_SLEEPING_SET && !b.wake_sets.contains(&other) {
                            b.wake_sets.push(other);
                        }
                    }
                }
            }
        }
        let mut plan = ::core::mem::take(&mut self.pools.plan);
        plan.clear();
        for &set in &b.wake_sets {
            let slab = s.sets.sleeping_directory()[(set - FIRST_SLEEPING_SET) as usize]
                .as_ref()
                .ok_or(BAD)?;
            plan.wake(s, s.slot(slab.bodies[0].id)?)?;
        }
        let result = plan.check(self);
        self.pools.plan = plan;
        result
    }
    pub(super) fn detect(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        self.broad.hook_cache.clear();
        let compacted = self.s.contacts.compact();
        if compacted {
            self.broad.contact_index.reset();
        }
        let mutated = compacted
            || ::core::mem::take(&mut self.broad.contacts_mutated)
            || ::core::mem::take(&mut self.s.contacts.mutated);
        self.broad.persistent_contacts = false;
        self.wake_swept(dt, filter, hooks)?;
        self.wake_custom_supports()?;
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            self.publish()?;
            self.wake_tree_swept(dt, filter, hooks)?;
            if self.s.trees.any_awake() {
                let pair_limit = self.limits.map_or(usize::MAX, |v| v.2);
                self.s.tree_rows_with_bvh(
                    &self.awake,
                    &self.inactive,
                    trees::Policy {
                        filter,
                        hooks,
                        combiners: self.combiners,
                        pairs: pair_limit,
                    },
                    true,
                    true,
                )?;
                self.wake_tree_contacts()?;
            } else {
                self.s.trees.pairs_emitted = 0;
            }
        }
        #[cfg(feature = "articulation")]
        if !self.s.trees.is_empty() {
            self.close_support_wakes()?;
        }
        let mut unchanged;
        let mut persistent;
        loop {
            self.publish()?;
            unchanged = true;
            let b = &mut self.broad;
            b.compact_keys();
            // Fat bounds only accelerate discovery. Expose the same tight pairs
            // to capacity checks, filters, scheduling and logging after a refit.
            b.candidates.clear();
            let limit = self.limits.map_or(usize::MAX, |v| v.2);
            let parallel_filter = scheduler.worker_count() > 1
                && b.keys.len() >= self.s.config.min_parallel_color_constraints.max(256)
                && (self.limits.is_none() || b.keys.len() <= b.candidate_mask.capacity());
            if parallel_filter {
                b.candidate_mask.resize(b.keys.len(), 0);
                let s = &self.s;
                let awake = &self.awake;
                let inactive = &self.inactive;
                let proxies = &self.proxies_by_shape;
                let keys = &b.keys;
                for_each_dense_chunk(
                    &mut b.candidate_mask,
                    256,
                    TaskKind::NarrowPhaseCollide,
                    scheduler,
                    |base, flags| {
                        let tight = |i: u32| -> (Aabb3, u8) {
                            let sh = s.by_index(i);
                            let (tree, inactive_flag) = if sh.proxy_owner == ProxyOwner::Inactive {
                                (inactive, 1u8)
                            } else {
                                (awake, 0u8)
                            };
                            let aabb = proxies[i as usize]
                                .and_then(|p| tree.proxy(p))
                                .map_or_else(|| s.bounds(sh), |p| p.tight_aabb);
                            (aabb, inactive_flag)
                        };
                        for (j, flag) in flags.iter_mut().enumerate() {
                            let (x, y) = keys[base + j].shapes();
                            let (ax, ix) = tight(x);
                            let (ay, iy) = tight(y);
                            *flag = u8::from(ax.intersects(ay)) | ((ix + iy) << 1);
                        }
                    },
                )?;
                for (&key, &flag) in b.keys.iter().zip(&b.candidate_mask) {
                    self.profile.inactive_touches += (flag >> 1) as usize;
                    if flag & 1 != 0 {
                        if b.candidates.len() == limit {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        b.candidates.push(key);
                    }
                }
            } else {
                let mut tight = |i| {
                    let sh = self.s.by_index(i);
                    let tree = if sh.proxy_owner == ProxyOwner::Inactive {
                        self.profile.inactive_touches += 1;
                        &self.inactive
                    } else {
                        &self.awake
                    };
                    self.proxies_by_shape[i as usize]
                        .and_then(|p| tree.proxy(p))
                        .map_or_else(|| self.s.bounds(sh), |p| p.tight_aabb)
                };
                for &key in &b.keys {
                    let (x, y) = key.shapes();
                    if tight(x).intersects(tight(y)) {
                        if b.candidates.len() == limit {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        b.candidates.push(key);
                    }
                }
            }

            if !self.s.sets.sleeping_directory().is_empty() {
                self.s.sleeping_sensor_pairs(
                    self.inactive.committed(),
                    &mut b.candidates,
                    limit,
                )?;
            }
            if !self.s.ids.planes.is_empty() {
                for body in &self.s.sets.awake_set.sims {
                    self.s.plane_pairs(body, &mut b.candidates, limit)?;
                }
                b.candidates.sort_unstable();
            }
            #[cfg(feature = "articulation")]
            if self
                .s
                .trees
                .pairs_emitted
                .saturating_add(b.candidates.len())
                > limit
            {
                return Err(PhysicsError::CapacityExceeded);
            }
            b.wake.clear();
            b.next.clear();
            b.suppressed.clear();

            let s = &mut self.s;
            for j in &s.links {
                if !j.desc.collide_connected {
                    b.suppressed.push(sorted(j.desc.body_a, j.desc.body_b));
                }
            }
            b.suppressed.sort_unstable();
            let n = b.partition(b.candidates.len())?;
            if b.has_mesh_cache && b.mesh_cache_keys != b.candidates {
                // Remap persistent TriMesh candidate caches by PairKey so candidate
                // insertions/removals never thrash QBVH4 caches on slot shifts.
                b.mesh_cache_scratch.clear();
                let old_blocks = b.mesh_cache_keys.len().div_ceil(BLOCK).min(b.blocks.len());
                for (block_idx, block) in b.blocks[..old_blocks].iter_mut().enumerate() {
                    let base = block_idx * BLOCK;
                    for (slot, entry) in block.triangle_cache.iter_mut().enumerate() {
                        if let Some((ids, cache)) = entry.take()
                            && let Some(&key) = b.mesh_cache_keys.get(base + slot)
                        {
                            b.mesh_cache_scratch.push((key, ids, cache));
                        }
                    }
                }
                let mut new_i = 0;
                for (old_key, ids, cache) in b.mesh_cache_scratch.drain(..) {
                    while new_i < b.candidates.len() && b.candidates[new_i] < old_key {
                        new_i += 1;
                    }
                    if new_i < b.candidates.len() && b.candidates[new_i] == old_key {
                        let block = &mut b.blocks[new_i / BLOCK];
                        let slot = new_i % BLOCK;
                        if block.triangle_cache.len() <= slot {
                            block.triangle_cache.resize_with(BLOCK, || None);
                        }
                        block.triangle_cache[slot] = Some((ids, cache));
                        new_i += 1;
                    }
                }
                b.mesh_cache_keys.clone_from(&b.candidates);
            }
            let keys = &b.candidates;
            let suppressed = &b.suppressed;
            let reuse = s.config.enable_warm_starting && keys.len() == s.contacts.pairs.len();
            let clock = self.profile.clock;
            let block_chunk = if keys.len() < s.config.min_parallel_color_constraints {
                n.max(1)
            } else if b.has_mesh_cache {
                1
            } else {
                2
            };
            let offsets = &b.offsets;
            for_each_dense_chunk(
                &mut b.blocks[..n],
                block_chunk,
                TaskKind::NarrowPhaseCollide,
                scheduler,
                |block_base, blocks| {
                    for (local_i, block) in blocks.iter_mut().enumerate() {
                        let idx = block_base + local_i;
                        let lo = offsets[idx];
                        let hi = offsets[idx + 1];
                        block.error = block
                            .collide(
                                s,
                                &keys[lo..hi],
                                self.inactive.committed(),
                                suppressed,
                                filter,
                                clock,
                            )
                            .err();
                        block.persistent = reuse
                            && block.error.is_none()
                            && block.persistent_pairs(&s.contacts.pairs[lo..hi]);
                    }
                },
            )?;
            if !b.has_mesh_cache && b.blocks[..n].iter().any(|block| block.has_mesh) {
                b.has_mesh_cache = true;
                b.mesh_cache_keys.clone_from(&b.candidates);
            }
            persistent = reuse && b.blocks[..n].iter().all(|block| block.persistent);
            self.profile.mark(1);
            self.profile.candidates = keys.len();
            self.profile.active = 0;
            self.profile.box_nanos = 0;
            self.profile.box_pairs = 0;
            self.profile.tight = 0;
            self.profile.penetration = 0.;
            if let Some(err) = b.blocks[..n].iter().find_map(|block| block.error) {
                return Err(err);
            }
            let seams = b.blocks[..n].iter().any(|x| !x.seams.is_empty());
            if seams && weld(s, &mut b.blocks[..n], &mut b.seams)? {
                persistent = false;
            }
            b.modified_contacts = hooks.is_some() || !s.passage.surfaces.is_empty();
            if b.modified_contacts {
                persistent = false;
                if n > b.overrides.len() {
                    b.overrides.resize_with(n, Vec::new);
                }
                for (block, overrides) in b.blocks[..n].iter_mut().zip(&mut b.overrides) {
                    hooks::modify(
                        s,
                        &mut b.hook_cache,
                        &mut block.hits,
                        &mut block.manifolds,
                        overrides,
                        hooks,
                        self.combiners,
                    )?;
                }
            }
            // Delay even canonical sorting of live constraints until every
            // capacity check succeeds. A failed retry must preserve their order.
            if !persistent && !s.sets.sleeping_directory().is_empty() {
                for block in &b.blocks[..n] {
                    for &(key, _) in &block.hits {
                        let (x, y) = key.shapes();
                        if s.by_index(x).data().is_sensor || s.by_index(y).data().is_sensor {
                            continue;
                        }
                        let sa = s.slot(s.by_index(x).owner)?;
                        let sc = s.slot(s.by_index(y).owner)?;
                        if [sa, sc].iter().any(|&sl| {
                            sl.body_type() == BodyType::Kinematic
                                && s.state(sl).lin_vel == Vec3::ZERO
                                && s.state(sl).ang_vel == Vec3::ZERO
                                && s.sim(sl).target.is_none()
                        }) {
                            continue;
                        }
                        for i in [x, y] {
                            let id = s.by_index(i).owner;
                            if s.slot(id)?.set_index >= FIRST_SLEEPING_SET {
                                b.wake.push(id);
                            }
                        }
                    }
                }
                if !b.wake.is_empty() {
                    self.profile.mark(2);
                    b.wake.sort_unstable_by_key(|id| ::core::cmp::Reverse(*id));
                    b.wake.dedup();
                    if self.limits.is_some() {
                        self.preflight_detection(filter, limit)?;
                    }
                    while let Some(id) = self.broad.wake.pop() {
                        self.wake_body(id)?;
                    }
                    self.close_support_wakes()?;
                    continue;
                }
            }
            if let Some(h) = hooks {
                b.hook_cache.notify(h);
            }
            if !persistent && !s.contacts.pairs.is_sorted_by_key(|p| p.key) {
                s.contacts.pairs.sort_unstable_by_key(|p| p.key);
            }
            s.links.sort_unstable_by_key(|j| j.id);
            s.sensors.next.clear();
            s.sensors.passes.clear();
            if persistent {
                let pairs = &mut s.contacts.pairs;
                b.transitions.resize(pairs.len(), false);
                let chunk =
                    if seams || b.relink || pairs.len() < s.config.min_parallel_color_constraints {
                        pairs.len().max(1)
                    } else {
                        BLOCK * 2
                    };
                let any_transition = ::core::sync::atomic::AtomicBool::new(false);
                for_each_dense_pair(
                    pairs,
                    &mut b.transitions,
                    chunk,
                    TaskKind::NarrowPhaseCollide,
                    scheduler,
                    |base, pairs, flags| {
                        let mut local_changed = false;
                        // Serial execution can coalesce multiple whole blocks.
                        for (j, (pairs, flags)) in pairs
                            .chunks_mut(BLOCK)
                            .zip(flags.chunks_mut(BLOCK))
                            .enumerate()
                        {
                            let index = base / BLOCK + j;
                            local_changed |=
                                b.blocks[index].refresh(index * BLOCK_STRIDE, pairs, flags);
                        }
                        if local_changed {
                            any_transition.store(true, ::core::sync::atomic::Ordering::Relaxed);
                        }
                    },
                )?;
                if any_transition.load(::core::sync::atomic::Ordering::Relaxed) {
                    for (&changed, p) in b.transitions.iter().zip(pairs) {
                        if changed {
                            p.event(
                                &mut self.events,
                                if p.touching {
                                    ContactEventKind::Begin
                                } else {
                                    ContactEventKind::End
                                },
                            );
                        }
                    }
                }
            }
            let mut prev = 0;
            for (index, block) in b.blocks[..n].iter().enumerate() {
                self.profile.active += block.manifolds.len();
                self.profile.box_nanos += block.box_nanos;
                self.profile.box_pairs += block.box_pairs;
                self.profile.tight += block.tight;
                self.profile.penetration = max_f32(self.profile.penetration, block.penetration);
                if persistent {
                    continue;
                }
                let mut cursor = 0;
                for &(key, count) in &block.hits {
                    let start = index * BLOCK_STRIDE + cursor;
                    let ms = &block.manifolds[cursor..cursor + count];
                    cursor += count;
                    let (x, y) = key.shapes();
                    let a = s.by_index(x);
                    let c = s.by_index(y);
                    let sensor = if a.data().is_sensor {
                        Some(0)
                    } else if c.data().is_sensor {
                        Some(1)
                    } else {
                        None
                    };
                    if let Some(i) = sensor {
                        let [sensor, visitor] = if i == 0 { [a, c] } else { [c, a] };
                        if ms.iter().any(|m| is_touching(m, false)) {
                            s.sensors.next.push(SensorEvent {
                                sensor_shape: sensor.id,
                                visitor_shape: visitor.id,
                                sensor_body: sensor.owner,
                                visitor_body: visitor.owner,
                                entered: true,
                            });
                        }
                        continue;
                    }
                    if s.slot(a.owner)?.set_index >= FIRST_SLEEPING_SET
                        || s.slot(c.owner)?.set_index >= FIRST_SLEEPING_SET
                    {
                        continue;
                    }
                    while prev < s.contacts.pairs.len() && s.contacts.pairs[prev].key < key {
                        prev += 1;
                    }
                    let old = s.contacts.pairs.get(prev).filter(|p| p.key == key);
                    b.relink |= old.is_none_or(|p| p.count == 0);
                    let was_touching = old.is_some_and(|p| p.touching) && sensor.is_none();
                    let touching = ms.iter().any(|m| is_touching(m, was_touching));
                    unchanged &= old.is_some_and(|o| o.touching == touching);
                    let p = Pair {
                        key,
                        shapes: [a.id, c.id],
                        bodies: [a.owner, c.owner],
                        sensor,
                        touching,
                        count: ms.len() as u8,
                        start,
                        storage: Storage::Inline1(Default::default()),
                    };
                    if let [m] = ms
                        && let Some(Pair {
                            storage: Storage::Inline1(o),
                            count: 1,
                            ..
                        }) = old
                        && m.point_count == 4
                        && o.count == 4
                        && o.ids == m.points.map(|p| p.feature_id.0)
                        && s.config.enable_warm_starting
                        && o.normal.dot(m.normal) > 0.9
                    {
                        let w = Warm {
                            normal: m.normal,
                            anchors: m.points.map(|p| [p.local_anchor_a, p.local_anchor_b]),
                            ..*o
                        };
                        b.next.pairs.push(Pair {
                            storage: Storage::Inline1(w),
                            ..p
                        });
                        continue;
                    }
                    let warm = b.next.allocate(p);
                    let mut used = 0u8;
                    for (m, w) in ms.iter().zip(warm) {
                        if s.config.enable_warm_starting
                            && let Some((index, o)) = old.and_then(|p| {
                                s.contacts
                                    .warm(p)
                                    .iter()
                                    .enumerate()
                                    .filter(|(i, o)| {
                                        used & (1 << i) == 0 && o.normal.dot(m.normal) > 0.9
                                    })
                                    .max_by(|(_, a), (_, b)| {
                                        a.normal.dot(m.normal).total_cmp(&b.normal.dot(m.normal))
                                    })
                            })
                        {
                            used |= 1 << index;
                            w.slide = o.slide;
                            w.roll = o.roll;
                            w.spin = o.spin;
                            w.last_h = o.last_h;
                            transfer_loads(o, m, w);
                            if old.is_some_and(|p| p.count as usize != ms.len())
                                && w.lambda.iter().any(|&l| l > 0.)
                            {
                                self.profile.warm_transfers += 1;
                            }
                        }
                        w.set_geometry(m);
                    }
                }
            }
            break;
        }
        let b = &mut self.broad;
        let s = &mut self.s;
        if !persistent && (!unchanged || s.contacts.pairs.len() != b.next.pairs.len()) {
            let mut prev = 0;
            for p in &b.next.pairs {
                while prev < s.contacts.pairs.len() && s.contacts.pairs[prev].key < p.key {
                    prev += 1;
                }
                if p.touching
                    && !s
                        .contacts
                        .pairs
                        .get(prev)
                        .is_some_and(|o| o.key == p.key && o.touching)
                {
                    p.event(&mut self.events, ContactEventKind::Begin);
                }
            }
            let mut next = 0;
            for p in &s.contacts.pairs {
                while next < b.next.pairs.len() && b.next.pairs[next].key < p.key {
                    next += 1;
                }
                let q = b.next.pairs.get(next).filter(|q| q.key == p.key);
                if p.touching && !q.is_some_and(|p| p.touching) {
                    p.event(&mut self.events, ContactEventKind::End);
                }
                if q.is_none()
                    && p.sensor.is_none()
                    && let Some(i) = self.islands.island_of(p.bodies[0].index)
                    && self.islands.island_of(p.bodies[1].index) == Some(i)
                    && self.islands.body_count(i) > 1
                {
                    self.islands.mark_edge_removed(i);
                }
            }
        }
        if !persistent {
            ::core::mem::swap(&mut s.contacts, &mut b.next);
            b.contact_index.reset();
        }
        s.sensors.advance(&mut self.events);
        b.persistent_contacts = persistent && !mutated;
        if s.config.enable_determinism_log {
            let mut h = CanonicalHasher::new("pairs");
            for k in &b.candidates {
                h.push_u32(k.shapes().0);
                h.push_u32(k.shapes().1);
            }
            self.log
                .record(s.tick + 1, DeterminismStage::BroadPhasePairs, h.finalize());
            for m in b.blocks[..b.candidates.len().div_ceil(BLOCK)]
                .iter()
                .flat_map(|block| &block.manifolds)
            {
                h.push_vec3(m.normal)?;
                for p in m.points() {
                    h.push_u32(p.feature_id.0);
                    h.push_f32(p.separation)?;
                }
            }
            self.log.record(
                s.tick + 1,
                DeterminismStage::NarrowPhaseManifolds,
                h.finalize(),
            );
        }
        self.profile.mark(2);
        Ok(())
    }
    // Prescribed endpoints synchronize integration budgets but never join
    // independent stacks for sleeping. Reuse the graph's node storage.
    pub(super) fn sleep_components(&mut self) -> Res {
        let g = &mut self.broad.sleep_graph;
        for i in self.broad.sleep_nodes.drain(..) {
            g.remove_body(i);
        }
        for b in &self.s.sets.awake_set.sims {
            if self.s.slot(b.id)?.body_type() == BodyType::Dynamic {
                let root = g.try_add_body(b.id.index, true)?;
                g.set_state(root, true, f32::MAX, 0, 0);
                self.broad.sleep_nodes.push(b.id.index);
            }
        }
        for p in self.s.contacts.live_pairs().filter(|p| p.sensor.is_none()) {
            g.link_bodies(p.bodies[0].index, p.bodies[1].index);
        }
        for j in &self.s.links {
            g.link_bodies(j.desc.body_a.index, j.desc.body_b.index);
        }
        for (a, b) in self.s.custom.edges(&self.s) {
            g.link_bodies(a, b);
        }
        Ok(())
    }
    pub(super) fn finalize(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        let c = self.s.config;
        self.broad.sleep.clear();
        let staged = self.stage_sweeps(filter, scheduler, hooks)?;
        let awake = &mut self.s.sets.awake_set;
        let slots = &self.s.slots;
        let shapes = &self.s.shapes;
        let proxies = &self.proxies_by_shape;
        let output = &mut self.finalized;
        output.resize(awake.sims.len(), None);
        for_each_dense_range(
            &mut awake.sims,
            &mut awake.states,
            output,
            scheduler,
            |sims, states, results| {
                for ((sim, v), result) in sims.iter_mut().zip(states).zip(results) {
                    *result = None;
                    let Some(slot) = slots.get(sim.id.index as usize).copied() else {
                        continue;
                    };
                    let Some(sh) = sim.head.and_then(|id| shapes.get(id.index as usize)) else {
                        continue;
                    };
                    let Some(proxy) = proxies[sh.id.index as usize] else {
                        continue;
                    };
                    if sh.next.is_some() {
                        continue;
                    }
                    let d = sh.data();
                    if !staged
                        && slot.body_type() == BodyType::Dynamic
                        && !d.is_sensor
                        && !self.solver.path(slot.local_index as usize).is_empty()
                    {
                        // The endpoints alone cannot bound a sampled arc, even
                        // when a full turn returns to the original orientation.
                        continue;
                    }
                    if !staged
                        && slot.body_type() == BodyType::Dynamic
                        && (v.delta_pos != Vec3::ZERO || v.delta_rot != Quat::IDENTITY)
                        && !d.is_sensor
                    {
                        if slot.flags() & body_flags::IS_BULLET != 0 {
                            continue;
                        }
                        let dist_sq = v.delta_pos.length_squared();
                        let centered_sphere = matches!(
                            d.shape.baked(),
                            Shape3d::Sphere(s) if s.center == Vec3::ZERO && d.local_transform.p == sim.center
                        );
                        let tip_travel = if v.delta_rot != Quat::IDENTITY && !centered_sphere {
                            let sin_half =
                                Vec3::new(v.delta_rot.x, v.delta_rot.y, v.delta_rot.z).length();
                            let angle_bound = max_f32(
                                ::core::f32::consts::PI * sin_half,
                                v.ang_vel.length() * dt,
                            );
                            if angle_bound >= 0.25 {
                                continue;
                            }
                            angle_bound * extent(sim, d)
                        } else {
                            0.0
                        };
                        let travel = if tip_travel > 0.0 {
                            sqrt_f32(dist_sq) + tip_travel
                        } else {
                            0.0
                        };
                        let threshold = ccd::sweep_threshold(&d.shape, c);
                        if dist_sq >= threshold * threshold || travel >= threshold {
                            continue;
                        }
                    }
                    let (next, state, movement, quarantined) =
                        finish_body(*sim, *v, slot, c, dt, extent(sim, d));
                    let bounds = proxy_bounds(&next, d, c.speculative_distance);
                    if bounds.min.is_finite()
                        && bounds.max.is_finite()
                        && bounds.intersects(bounds)
                        && movement.is_finite()
                        && valid_pos(next.com())
                    {
                        *result = Some(Finalized {
                            sim: next,
                            state,
                            single: Some((proxy, bounds)),
                            movement,
                            quarantined,
                        });
                    }
                }
            },
        )?;
        // Complete CCD and validate every compound before publishing any pose.
        for i in 0..self.finalized.len() {
            if self.finalized[i].is_some() {
                continue;
            }
            let b = self.s.sets.awake_set.sims[i];
            let mut v = self.s.sets.awake_set.states[i];
            let slot = self.s.slot(b.id)?;
            if !staged && slot.body_type() == BodyType::Dynamic {
                self.sweep(&b, &mut v, filter, hooks)?;
            }
            let (mut sim, mut state, mut movement, mut quarantined) =
                finish_body(b, v, slot, c, dt, {
                    let mut e = 0.;
                    let mut cursor = b.head;
                    while let Some(id) = cursor {
                        let sh = self.s.shape(id)?;
                        cursor = sh.next;
                        e = max_f32(e, extent(&b, sh.data()));
                    }
                    e
                });
            if !movement.is_finite()
                || self
                    .validate_pose(&sim, sim.position, sim.rotation)
                    .is_err()
            {
                sim = b;
                sim.target = None;
                sim.clear_forces();
                state = BodyState3d::default();
                movement = Vec3::ZERO;
                quarantined = true;
            }
            self.finalized[i] = Some(Finalized {
                sim,
                state,
                single: None,
                movement,
                quarantined,
            });
        }
        self.sensor_sweeps(filter, staged)?;
        // Relax has accumulated the predicted substep motion. Apply only
        // the residual from that prediction to the final CCD pose, once per
        // endpoint, before replacing the tick-start sims.
        for link in &mut self.s.links {
            if !matches!(
                link.desc.kind,
                JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_)
            ) {
                continue;
            }
            for id in [link.desc.body_a, link.desc.body_b] {
                let slot = self.s.slots.get(id.index as usize).ok_or(BAD)?;
                if slot.set_index != SET_AWAKE || slot.body_type() != BodyType::Dynamic {
                    continue;
                }
                let i = slot.local_index as usize;
                let awake = &self.s.sets.awake_set;
                let predicted = if staged {
                    self.broad.ccd.predicted(i)
                } else {
                    awake.states[i]
                };
                let mut before = awake.sims[i];
                (before.position, before.rotation) = before.integrated_pose(predicted);
                let actual = self.finalized[i].ok_or(BAD)?.sim;
                if before.position != actual.position || before.rotation != actual.rotation {
                    link.adjust_phase(
                        id == link.desc.body_a,
                        before.rotation,
                        actual.rotation,
                        actual.com().sub_to_f32(before.com()),
                    );
                }
            }
        }
        if c.enable_sleeping {
            self.sleep_components()?;
        }
        // Publish in awake index order. Mark dirty before any fallible proxy write.
        let mut dirty = self.dirty;
        self.dirty = true;
        for i in 0..self.finalized.len() {
            let Finalized {
                mut sim,
                state,
                single,
                movement,
                quarantined,
            } = self.finalized[i].ok_or(BAD)?;
            if let Some((proxy, bounds)) = single {
                dirty |= self.awake.try_update_proxy(proxy, bounds, movement)?;
            } else {
                let mut next = sim.head;
                while let Some(id) = next {
                    let sh = self.s.shape(id)?;
                    next = sh.next;
                    if sh.data().shape.is_empty() {
                        continue;
                    }
                    dirty |= self.awake.try_update_proxy(
                        self.proxies_by_shape[sh.id.index as usize].ok_or(BAD)?,
                        proxy_bounds(&sim, sh.data(), c.speculative_distance),
                        movement,
                    )?;
                }
            }
            if sim.sleep > 0. && self.solver.prevents_sleep(i, state.lin_vel) {
                sim.sleep = 0.;
            }
            self.s.sets.awake_set.sims[i] = sim;
            self.s.sets.awake_set.states[i] = state;
            if quarantined {
                self.events.quarantined.push(QuarantineEvent {
                    body_id: sim.id,
                    reason: PhysicsError::NonFinite,
                });
            }
            if c.enable_sleeping
                && let Some(root) = self.broad.sleep_graph.island_of(sim.id.index)
            {
                let (_, time, steps, iters) = self.broad.sleep_graph.state(root).ok_or(BAD)?;
                self.broad.sleep_graph.set_state(
                    root,
                    true,
                    min_f32(time, sim.sleep),
                    steps,
                    iters,
                );
                if sim.sleep > 0.0 && sim.sleep >= c.sleep_time_threshold {
                    self.broad.sleep.push(root);
                }
            }
        }
        self.dirty = dirty;
        if c.enable_sleeping {
            for k in 0..self.s.links.len() {
                let d = self.s.links[k].desc;
                let sa = self.s.slot(d.body_a)?;
                let sb = self.s.slot(d.body_b)?;
                if sa.set_index >= SET_DISABLED || sb.set_index >= SET_DISABLED {
                    continue;
                }
                let a = self.s.sim(sa);
                let b = self.s.sim(sb);
                if d.prevents_sleep(
                    a,
                    b,
                    self.s.links[k].cache.phase,
                    c.linear_slop,
                    &self.s.paths,
                ) {
                    for slot in [sa, sb] {
                        if slot.set_index != SET_AWAKE {
                            continue;
                        }
                        let sim = self.s.sim_mut(slot);
                        sim.sleep = 0.;
                        if let Some(id) = self.broad.sleep_graph.island_of(sim.id.index)
                            && let Some((_, _, x, y)) = self.broad.sleep_graph.state(id)
                        {
                            self.broad.sleep_graph.set_state(id, true, 0., x, y);
                        }
                    }
                }
            }
        }
        for body in self.s.custom.sleep_preventing_bodies().chain(
            self.events
                .broken_joints
                .iter()
                .flat_map(|e| [e.body_a, e.body_b]),
        ) {
            if let Some(id) = self.broad.sleep_graph.island_of(body.index)
                && let Some((_, _, x, y)) = self.broad.sleep_graph.state(id)
            {
                self.broad.sleep_graph.set_state(id, true, 0., x, y);
            }
        }
        self.broad.sleep.sort_unstable();
        self.broad.sleep.dedup();

        let islands = &self.broad.sleep_graph;
        self.broad.sleep.retain(|&root| {
            islands
                .state(root)
                .is_some_and(|(_, t, _, _)| t > 0.0 && t >= c.sleep_time_threshold)
        });
        if !self.broad.sleep.is_empty() {
            // Only newly parked islands generate a transition. A soft pose
            // correction can also stage a body that was already asleep.
            for record in &mut self.staging {
                if let Some(root) = self.broad.sleep_graph.island_of(record.body_id.index)
                    && self.broad.sleep.binary_search(&root).is_ok()
                {
                    record.went_to_sleep = true;
                }
            }
            self.freeze_ready()?;
        }
        if self.broad.contact_index.used_by_edits {
            self.broad
                .contact_index
                .update(&self.s.contacts.pairs, self.s.slots.len());
        }
        Ok(())
    }
    // A body can accumulate at most dt of quiet time. Reserve writes for
    // every possible migration and swap-remove tail before integrating.
    // Bodies woken during detection already have private pages.
    pub(super) fn preflight_sleep(&mut self, dt: f32) -> Res {
        let cfg = self.s.config;
        if self.limits.is_none() || !cfg.enable_sleeping {
            return Ok(());
        }
        let count = self.s.sets.awake_set.sims.len();
        let mut eligible = 0;
        for i in 0..count {
            let b = &self.s.sets.awake_set.sims[i];
            if b.sleep + dt < cfg.sleep_time_threshold {
                continue;
            }
            let slot = self.s.slot(b.id)?;
            if slot.body_type() == BodyType::Dynamic && slot.flags() & body_flags::ENABLE_SLEEP != 0
            {
                self.preflight_body(b.id)?;
                eligible += 1;
            }
        }
        for i in count - eligible..count {
            self.slot_mut(self.s.sets.awake_set.sims[i].id.index)?;
        }
        Ok(())
    }
    // Partition constraints once even if thousands of independent stacks
    // fall asleep together. Island graph node IDs are allocation-local, so
    // assign sleeping set IDs in order of the lowest member handle.
    pub(super) fn freeze_ready(&mut self) -> Res {
        self.solver.invalidate_plan();
        let graph = &self.broad.sleep_graph;
        let members = &mut self.broad.members;
        members.clear();
        members.resize(self.s.sets.awake_set.sims.len(), NULL_INDEX);
        let jobs = &mut self.pools.freezing;
        jobs.clear();
        for &root in &self.broad.sleep {
            let mut slab = self.pools.sleep.pop().unwrap_or_default();
            let dst = Arc::get_mut(&mut slab).ok_or(BAD)?;
            dst.bodies.clear();
            dst.joints.clear();
            dst.contacts.clear();
            graph.visit_bodies(root, |i| {
                if let Some(s) = self.s.slots.get(i as usize) {
                    dst.bodies.push(*self.s.sim(*s));
                    members[s.local_index as usize] = jobs.len() as u32;
                }
            });
            dst.bodies.sort_unstable_by_key(|b| b.id);
            jobs.push(slab);
        }
        let job = |id: BodyId| {
            let s = self.s.slots.get(id.index as usize)?;
            if s.set_index != SET_AWAKE {
                return None;
            }
            let i = members[s.local_index as usize];
            (i != NULL_INDEX).then_some(i as usize)
        };
        let retained = &mut self.broad.next;
        retained.clear();
        let contacts = &mut self.s.contacts;
        for &p in contacts.live_pairs() {
            let w = contacts.warm(&p);
            if let Some(i) = p.bodies.into_iter().find_map(job) {
                Arc::get_mut(&mut jobs[i]).ok_or(BAD)?.contacts.add(p, w);
            } else {
                retained.add(p, w);
            }
        }
        ::core::mem::swap(contacts, retained);
        self.broad.contact_index.reset();
        self.s.links.retain(|j| {
            if let Some(i) = job(j.desc.body_a).or_else(|| job(j.desc.body_b))
                && let Some(dst) = Arc::get_mut(&mut jobs[i])
            {
                dst.joints.push(*j);
                false
            } else {
                true
            }
        });
        jobs.sort_unstable_by_key(|s| ::core::cmp::Reverse(s.bodies[0].id));
        while let Some(slab) = self.pools.freezing.pop() {
            self.install_slab(slab)?;
        }
        Ok(())
    }
    pub(super) fn freeze_single(&mut self, id: BodyId) -> Res {
        self.solver.invalidate_plan();
        let mut slab = self.pools.sleep.pop().unwrap_or_default();
        let dst = Arc::get_mut(&mut slab).ok_or(BAD)?;
        dst.bodies.clear();
        dst.contacts.clear();
        dst.joints.clear();
        dst.bodies.push(*self.s.sim(self.s.slot(id)?));
        self.install_slab(slab)
    }
    fn install_slab(&mut self, slab: Arc<SleepingIslandSlab3d<P>>) -> Res {
        self.index_slab(&slab, true);
        members_for_slab(&slab, &mut self.broad.members);
        for b in &slab.bodies {
            let s = self.s.slot(b.id)?;
            self.forget(b.id.index, None);
            self.proxies(s, false)?;
            self.take(s)?;
        }
        self.s.sets.prepare_sleeping_write(&mut self.pools.roots);
        let set = self.s.sets.alloc_sleeping_set(slab);
        for k in 0..self.broad.members.len() {
            let s = self.slot_mut(self.broad.members[k])?;
            s.set_index = set;
            s.local_index = k as u32;
            let s = *s;
            self.proxies(s, true)?;
        }
        Ok(())
    }
}
fn members_for_slab<P>(slab: &SleepingIslandSlab3d<P>, members: &mut Vec<u32>) {
    members.clear();
    members.extend(slab.bodies.iter().map(|b| b.id.index));
}

/// World-space cached patch impulses, in canonical shape order.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ContactImpulse3d {
    /// Unit normal from the lower handle to the higher one.
    pub normal: Vec3,
    /// Total compressive impulse.
    pub load: f32,
    /// Coulomb-limited tangential impulse.
    pub friction: Vec3,
    /// Rolling torque impulse in the contact plane.
    pub rolling: Vec3,
    /// Twist torque impulse about the contact normal.
    pub twist: f32,
}
impl<P: WorldPos3> World3dCore<P> {
    /// Inspect one active contact patch without mutating the solver cache.
    pub fn contact_impulse(
        &self,
        a: ShapeId,
        b: ShapeId,
        patch: usize,
    ) -> Option<ContactImpulse3d> {
        let c = &self.s.contacts;
        let p = c.live_pairs().find(|p| p.shapes == [a.min(b), a.max(b)])?;
        let w = c.warm(p).get(patch)?;
        Some(ContactImpulse3d {
            normal: w.normal,
            load: w.lambda.iter().sum(),
            friction: w.slide,
            rolling: w.roll,
            twist: w.spin,
        })
    }
}

fn general_contact(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
    mode: SimdMode,
) -> Manifold3d {
    let m = geom::collide_shapes_3d(a, ta, b, tb, limit, mode);
    // For coplanar co-rotated boxes, clipping can round a boundary witness
    // away in one reference frame. Check the opposite face before rejecting it.
    if m.point_count == 0
        && ta.q == tb.q
        && ta.q != Quat::IDENTITY
        && matches!((a, b), (Shape3d::Box(_), Shape3d::Box(_)))
    {
        return geom::collide_shapes_3d(b, tb, a, ta, limit, mode).flip();
    }
    m
}

// Boxes extruded along a common Z axis reduce to planar SAT and a Z interval.
// For opposing local Y faces, clip the incident edge once and duplicate its
// endpoints along the extrusion. Compute both Z intervals in their own frames
// so a large support cannot round away the symmetry of the smaller box.
fn extruded_faces(
    a: Vec3,
    ta: Transform3,
    b: Vec3,
    tb: Transform3,
    limit: f32,
) -> Option<Manifold3d> {
    if ta.q.x != 0. || ta.q.y != 0. || tb.q.x != 0. || tb.q.y != 0. {
        return None;
    }
    let d = tb.p - ta.p;
    let t = ta.q.inv_rotate(d);
    let r = ta.q.inv_rotate(tb.q.rotate(Vec3::X));
    if r.x <= r.y.abs() {
        return None;
    }
    // Use the same columns and dot-product order as box SAT on both faces.
    let ry = ta.q.inv_rotate(tb.q.rotate(Vec3::Y));
    let u = Vec3::new(-t.dot(r), -t.dot(ry), -t.z);
    let za = t.z.abs() - a.z - b.z;
    let gx = t.x.abs() - a.x - (r.x.abs() * b.x + ry.x.abs() * b.y);
    let gy = t.y.abs() - a.y - (r.y.abs() * b.x + ry.y.abs() * b.y);
    let hx = u.x.abs() - b.x - (r.x.abs() * a.x + r.y.abs() * a.y);
    let hy = u.y.abs() - b.y - (ry.x.abs() * a.x + ry.y.abs() * a.y);
    let best = max_f32(max_f32(gx, gy), max_f32(hx, hy));
    let band = 16. * f32::EPSILON * (a.x + a.y + a.z + b.x + b.y + b.z + limit);
    if [za, gx, gy, hx, hy]
        .iter()
        .any(|gap| (*gap - limit).abs() <= band)
    {
        return None;
    }
    if za > limit {
        return Some(Default::default());
    }
    if best > limit {
        return Some(Default::default());
    }
    if za >= best || za >= 0. || gx >= best || hx >= best {
        return None;
    }
    let swap = hy > gy + 1e-6;
    let (h, k, tr, c, s) = if swap {
        (b, a, tb, u, -r.y)
    } else {
        (a, b, ta, t, r.y)
    };
    let sign = if c.y > 0. { 1. } else { -1. };
    let x = c.x + s * sign * k.y;
    let lo = max_f32(-k.x, (-h.x - x) / r.x);
    let hi = min_f32(k.x, (h.x - x) / r.x);
    if lo >= hi {
        return None;
    }
    let n = tr.q.rotate(Vec3::Y * sign);
    let mut m = Manifold3d {
        normal: if swap { -n } else { n },
        point_count: 4,
        ..Default::default()
    };
    // Canonical local face codes for +Y/-Y and -Y/+Y in input order.
    let face = if (sign > 0.) != swap {
        8 * 3 + 2
    } else {
        8 * 2 + 3
    };
    let rx_ky_hy = r.x * k.y + h.y;
    let gap_lo = (c.y + s * lo) * sign - rx_ky_hy;
    let gap_hi = (c.y + s * hi) * sign - rx_ky_hy;
    if gap_lo > limit || gap_hi > limit {
        return None;
    }
    let z0 = [max_f32(-a.z, d.z - b.z), max_f32(-b.z, -d.z - a.z)];
    let z1 = [min_f32(a.z, d.z + b.z), min_f32(b.z, -d.z + a.z)];
    let z_first = [z0[usize::from(swap)], z1[usize::from(swap)]];
    let z_second = [z0[usize::from(!swap)], z1[usize::from(!swap)]];
    let sign_hy = sign * h.y;
    let neg_sign_ky = -sign * k.y;
    // Since `tr.q` is a pure Z rotation (`x == 0, y == 0`), rotating a point
    // leaves Z unchanged and depends only on (x, y). Compute once per edge end.
    let rot_lo = tr.q.rotate(Vec3::new(x + r.x * lo, sign_hy, 0.));
    let rot_hi = tr.q.rotate(Vec3::new(x + r.x * hi, sign_hy, 0.));
    let base_lo = tr.p + rot_lo + n * (gap_lo * 0.5);
    let base_hi = tr.p + rot_hi + n * (gap_hi * 0.5);
    for (i, p) in m.points.iter_mut().enumerate() {
        let zi = i & 1;
        let (q, gap, base_pt) = if i < 2 {
            (lo, gap_lo, base_lo)
        } else {
            (hi, gap_hi, base_hi)
        };
        let first = Vec3::new(x + r.x * q, sign_hy, z_first[zi]);
        let second = Vec3::new(q, neg_sign_ky, z_second[zi]);
        (p.local_anchor_a, p.local_anchor_b) = if swap {
            (second, first)
        } else {
            (first, second)
        };
        p.separation = gap;
        p.point = Vec3::new(base_pt.x, base_pt.y, base_pt.z + z_first[zi]);
        p.feature_id = geom::FeatureId3d::new(1, face, 0xf0 | i as u8, false);
    }
    Some(m)
}

// A flat unperforated surface can support a box or cylinder cap with four
// stable witnesses. Interior diagonals must not perturb the paired normal rows.
#[allow(clippy::too_many_arguments)]
fn flat_grid(
    surface: &Shape3d,
    tf: Transform3,
    other: &Shape3d,
    t: Transform3,
    limit: f32,
    first: bool,
    mode: SimdMode,
    scratch: &mut Vec<Manifold3d>,
) -> Option<Manifold3d> {
    if tf.q != Quat::IDENTITY || t.q != Quat::IDENTITY {
        return None;
    }
    let center = t.p - tf.p;
    let (bounds, h, cap) = match (surface, other) {
        (Shape3d::HeightField(grid), Shape3d::Box(b)) if grid.is_planar_rectangle() => {
            (grid.local_aabb(), b.half_extents, false)
        }
        (Shape3d::Voxels(grid), _) if grid.is_filled() => {
            let (h, cap) = match other {
                Shape3d::Box(b) => (b.half_extents, false),
                Shape3d::Cylinder(c) => (Vec3::new(c.radius, c.half_height, c.radius), true),
                _ => return None,
            };
            // Only replace triangles when the footprint is strictly inside one
            // horizontal face. Keep walls, rims and deep overlaps on the BVH path.
            let mut bounds = grid.local_aabb();
            let lo = center - h;
            let hi = center + h;
            if lo.x <= bounds.min.x
                || hi.x >= bounds.max.x
                || lo.z <= bounds.min.z
                || hi.z >= bounds.max.z
            {
                return None;
            }
            if center.y > bounds.max.y && lo.y > bounds.min.y + limit {
                bounds.min.y = bounds.max.y;
            } else if center.y < bounds.min.y && hi.y < bounds.max.y - limit {
                bounds.max.y = bounds.min.y;
            } else {
                return None;
            }
            (bounds, h, cap)
        }
        _ => return None,
    };
    let lo = (-h).max(bounds.min - center);
    let hi = h.min(bounds.max - center);
    let delta = center.y - bounds.min.y;
    let front = match surface {
        Shape3d::HeightField(grid)
            if grid.back_face_mode() == geom::BackFaceMode::IgnoreBackFaces =>
        {
            grid.scale().y.signum()
        }
        _ if delta < 0. => -1.,
        _ => 1.,
    };
    if delta * front < -h.y {
        return None;
    }
    let gap = delta * front - h.y;
    let near = (center - h) - bounds.min;
    let far = bounds.max - (center + h);
    if [near.x, near.z, far.x, far.z]
        .into_iter()
        .any(|side| side < 0.)
        || gap
            < -min_f32(
                min_f32(near.x, far.x) + 2. * h.x,
                min_f32(near.z, far.z) + 2. * h.z,
            )
        || gap > limit
    {
        return None;
    }
    let n = Vec3::Y * front;
    if [near.x, near.z, far.x, far.z].contains(&0.) {
        // A flush rim requires the full surface SAT. Preserve the four stable
        // support corners only after the general path confirms the plane.
        geom::collide_surface_3d(other, t, surface, tf, limit, mode, scratch);
        if scratch.is_empty() || scratch.iter().any(|m| m.normal.dot(-n) < 0.99999) {
            return None;
        }
    }
    let mut m = Manifold3d {
        normal: if first { n } else { -n },
        point_count: 4,
        ..Default::default()
    };
    for (i, p) in m.points.iter_mut().enumerate() {
        let corner = if cap {
            [-Vec3::X, -Vec3::Z, Vec3::Z, Vec3::X][i] * h.x
        } else {
            Vec3::new(
                if i & 2 == 0 { lo.x } else { hi.x },
                0.,
                if i & 1 == 0 { lo.z } else { hi.z },
            )
        };
        let a = Vec3::new(center.x + corner.x, bounds.min.y, center.z + corner.z);
        let b = corner - n * h.y;
        (p.local_anchor_a, p.local_anchor_b) = if first { (a, b) } else { (b, a) };
        p.point = t.p + b - n * (0.5 * gap);
        p.separation = gap;
        p.feature_id = FeatureId3d::new(1, 0x7f, 0xf0 | i as u8, false);
    }
    Some(m)
}
// For parallel world-axis faces SAT reduces to three interval gaps. Keep
// edge/corner degeneracies on the general geometry path.
fn aligned_faces(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    limit: f32,
) -> Option<Manifold3d> {
    let (Shape3d::Box(a), Shape3d::Box(b)) = (a, b) else {
        return None;
    };
    if ta.q != Quat::IDENTITY || tb.q != Quat::IDENTITY {
        return extruded_faces(a.half_extents, ta, b.half_extents, tb, limit);
    }
    let (a, b) = (a.half_extents, b.half_extents);
    let d = tb.p - ta.p;
    let gaps = d.abs() - (a + b);
    let (axis, u, v, face) = if gaps.x >= gaps.y && gaps.x >= gaps.z {
        (Vec3::X, Vec3::Y, Vec3::Z, 0)
    } else if gaps.y >= gaps.z {
        (Vec3::Y, Vec3::Z, Vec3::X, 1)
    } else {
        (Vec3::Z, Vec3::X, Vec3::Y, 2)
    };
    let gap = axis.dot(gaps);
    if gap > limit {
        return Some(Default::default());
    }
    let lo = (-a).max(d - b);
    let hi = a.min(d + b);
    let span = hi - lo;
    if span.dot(u) <= 0.0 || span.dot(v) <= 0.0 {
        return None;
    }
    let n = if axis.dot(d) < 0. { -axis } else { axis };
    let mut m = Manifold3d {
        normal: n,
        point_count: 4,
        ..Default::default()
    };
    let lo_b = (-b).max(-d - a);
    let hi_b = b.min(-d + a);
    let na = product(n, a);
    let nb = product(n, b);
    let half_gap_n = n * (gap * 0.5);
    let face_code = 8 * (2 * face + u8::from(n == axis)) + (2 * face + u8::from(n != axis));
    for (i, p) in m.points.iter_mut().enumerate() {
        let tangent = u * u.dot(if i & 1 == 0 { lo } else { hi })
            + v * v.dot(if i & 2 == 0 { lo } else { hi });
        p.local_anchor_a = tangent + na;
        p.local_anchor_b = u * u.dot(if i & 1 == 0 { lo_b } else { hi_b })
            + v * v.dot(if i & 2 == 0 { lo_b } else { hi_b })
            - nb;
        p.point = ta.p + p.local_anchor_a + half_gap_n;
        p.separation = gap;
        p.feature_id = geom::FeatureId3d::new(1, face_code, 0xf0 | i as u8, false);
    }
    Some(m)
}

// Give exact features first choice, then match unused local witnesses on both bodies.
fn nearby(anchors: [Vec3; 2], a: Vec3, b: Vec3) -> bool {
    let tol = 0.005 * 0.005;
    (anchors[0] - a).length_squared() <= tol && (anchors[1] - b).length_squared() <= tol
}
fn same_witnesses(old: &Warm, m: &Manifold3d) -> bool {
    old.ids == m.points.map(|p| p.feature_id.0)
        && m.points
            .iter()
            .enumerate()
            .all(|(i, p)| nearby(old.anchors[i], p.local_anchor_a, p.local_anchor_b))
}
fn transfer_loads(old: &Warm, m: &Manifold3d, new: &mut Warm) {
    if old.count == 4 && m.point_count == 4 && same_witnesses(old, m) {
        new.lambda = old.lambda;
        return;
    }
    let mut used = 0u8;
    let mut matched = 0u8;
    for (i, p) in m.points().iter().enumerate() {
        if let Some(j) = (0..old.count).find(|&j| {
            used & (1 << j) == 0
                && old.ids[j] == p.feature_id.0
                && nearby(old.anchors[j], p.local_anchor_a, p.local_anchor_b)
        }) {
            used |= 1 << j;
            matched |= 1 << i;
            new.lambda[i] = old.lambda[j];
        }
    }
    if old.normal.dot(m.normal) < 0.999 || used.count_ones() as usize == old.count {
        return;
    }
    for (i, p) in m.points().iter().enumerate() {
        if matched & (1 << i) != 0 {
            continue;
        }
        let mut best = 0.005 * 0.005;
        let mut index = None;
        for (j, [x, y]) in old.anchors[..old.count].iter().enumerate() {
            let dist = max_f32(
                (*x - p.local_anchor_a).length_squared(),
                (*y - p.local_anchor_b).length_squared(),
            );
            if used & (1 << j) == 0 && dist < best {
                best = dist;
                index = Some(j)
            }
        }
        if let Some(j) = index {
            used |= 1 << j;
            new.lambda[i] = old.lambda[j];
        }
    }
}

impl<P: WorldPos3> World3dCore<P> {
    fn wake_swept(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        hooks: Option<&dyn PhysicsHooks3d>,
    ) -> Res {
        if self.s.sets.sleeping_directory().is_empty() {
            return Ok(());
        }
        self.broad.static_wakes.clear();
        let mode = self.s.config.simd_mode;
        for &body in &self.s.continuous {
            let slot = self.s.slot(body)?;
            if slot.body_type() == BodyType::Dynamic && !self.s.config.enable_dynamic_ccd {
                continue;
            }
            let b = self.s.sim(slot);
            let v = self.s.state(slot);
            let d = b
                .target
                .map_or(v.lin_vel * dt, |t| t.0.sub_to_f32(b.position));
            let spin = b.target.map_or(v.ang_vel * dt, |(_, q)| {
                crate::joint::angular_error(Quat::IDENTITY, q * b.rotation.conjugate())
            });
            if d == Vec3::ZERO && spin == Vec3::ZERO {
                continue;
            }
            if slot.body_type() == BodyType::Kinematic
                && let Some(ids) = self.broad.supports.get(body.index as usize)
            {
                self.broad.static_wakes.extend_from_slice(ids);
            }
            let mut cursor = b.head;
            while let Some(id) = cursor {
                let sh = self.s.shape(id)?;
                cursor = sh.next;
                let a = sh.data();
                if a.is_sensor || a.shape.is_empty() {
                    continue;
                }
                let ta = pose(b, b.position, a);
                let bounds = self.s.bounds(sh);
                let arm = b.rotation.rotate(a.local_transform.p - b.center);
                let area = if spin == Vec3::ZERO {
                    bounds.union(Aabb3::new(bounds.min + d, bounds.max + d))
                } else {
                    let local = a.shape.compute_aabb(Transform3::default());
                    let e =
                        Vec3::splat(arm.length() + local.min.abs().max(local.max.abs()).length());
                    b.com().conservative_world_aabb(Aabb3::new(
                        d.min(Vec3::ZERO) - e,
                        d.max(Vec3::ZERO) + e,
                    ))
                };
                let mut error = None;
                self.inactive
                    .snapshot()
                    .query_aabb_with(area, a.filter, mode, |i| {
                        let other = self.s.by_index(i);
                        let Ok(slot) = self.s.slot(other.owner) else {
                            return;
                        };
                        let c = other.data();
                        if slot.set_index < FIRST_SLEEPING_SET
                            || c.is_sensor
                            || self.s.ignored.contains(sh.owner, other.owner)
                            || !a.filter.matches(c.filter)
                        {
                            return;
                        }
                        let (x, y) = if id < other.id {
                            (sh, other)
                        } else {
                            (other, sh)
                        };
                        if !filter.should_collide(
                            x.id,
                            x.owner,
                            x.data().user_data,
                            y.id,
                            y.owner,
                            y.data().user_data,
                        ) {
                            return;
                        }
                        let tb = pose(self.s.sim(slot), b.position, c);
                        if self.s.passage.ignores(id, other.owner)
                            || self.s.passage.behind(id, ta, hooks::center(&c.shape, tb))
                        {
                            return;
                        }
                        geom::visit_pivot_hits_3d(
                            &c.shape,
                            tb,
                            -d,
                            Vec3::ZERO,
                            Vec3::ZERO,
                            &a.shape,
                            ta,
                            spin,
                            arm,
                            1.,
                            mode,
                            |hit| {
                                if hit.status != ShapeCastStatus::Hit
                                    || hit
                                        .contact_normal
                                        .dot(d + spin.cross(arm + hit.witness_target - ta.p))
                                        <= 0.
                                {
                                    return;
                                }
                                if let Some(h) = hooks {
                                    let edit = match SolverContact3d::new(
                                        x,
                                        y,
                                        if x.id == id {
                                            hit.contact_normal
                                        } else {
                                            -hit.contact_normal
                                        },
                                        hit.separation,
                                        self.combiners,
                                    ) {
                                        Ok(edit) => edit,
                                        Err(e) => {
                                            error = Some(e);
                                            return;
                                        }
                                    };
                                    match self.broad.hook_cache.apply(
                                        h,
                                        edit,
                                        if a.shape.is_concave() {
                                            8 + hit.subshape as usize
                                        } else {
                                            0
                                        },
                                        self.s.passage.get(edit.shapes),
                                    ) {
                                        Ok(e) if e.enabled => {}
                                        Ok(_) => return,
                                        Err(e) => {
                                            error = Some(e);
                                            return;
                                        }
                                    }
                                }
                                self.broad.static_wakes.push(other.owner);
                            },
                        );
                    });
                if let Some(e) = error {
                    return Err(e);
                }
            }
        }
        self.plan_wakes()?;
        self.commit_wakes()
    }
}

struct Seam {
    mover: ShapeId,
    target: ShapeId,
    block: usize,
    index: usize,
    point: usize,
    hit: ShapeCastHit3d,
    material: u16,
    layer: CollisionFilter,
    radius: f32,
}
// Gather in the moving body's frame across all parallel blocks. A rim may
// only be suppressed by a different compatible instance at the same plane.
fn weld<P: WorldPos3>(
    s: &State<P>,
    blocks: &mut [NarrowBlock],
    items: &mut Vec<Seam>,
) -> Res<bool> {
    items.clear();
    for (block, b) in blocks.iter().enumerate() {
        for &(mover, target, index, flip) in &b.seams {
            let query = s.shape(mover)?;
            let a = query.data();
            let sh = s.shape(target)?;
            let d = sh.data();
            let body = s.sim(s.slot(query.owner)?);
            let ta = pose(body, body.position, a);
            let tb = pose(s.sim(s.slot(sh.owner)?), body.position, d);
            let m = b.manifolds[index];
            let m = if flip { m.flip() } else { m };
            for point in 0..m.point_count as usize {
                let Some(mut hit) = ShapeCastHit3d::from_manifold(&m, point, ta, tb, 0) else {
                    continue;
                };
                let local = tb.q.inv_rotate(hit.contact_normal);
                let (n, material) = match d.shape.baked() {
                    Shape3d::TriMesh(mesh) => {
                        let p = m.points[point].local_anchor_b;
                        let pad = Vec3::splat(0.0001);
                        let mut best = None;
                        mesh.bvh().query_aabb_with(
                            Aabb3::new(p - pad, p + pad),
                            CollisionFilter::ALL,
                            s.config.simd_mode,
                            |i| {
                                let k = i as usize;
                                let n = mesh.normals()[k];
                                let a = mesh.vertices()[mesh.indices()[k][0] as usize];
                                let dist = n.dot(p - a).abs();
                                if dist <= 0.0001 && best.is_none_or(|old| (dist, k) < old) {
                                    best = Some((dist, k));
                                }
                            },
                        );
                        let Some((_, k)) = best else {
                            continue;
                        };
                        (mesh.normals()[k], 0)
                    }
                    Shape3d::Voxels(grid) => {
                        let Some(surface) = grid.surface_at(m.points[point].local_anchor_b, local)
                        else {
                            continue;
                        };
                        surface
                    }
                    Shape3d::HeightField(grid) => {
                        let p = m.points[point].local_anchor_b;
                        let scale = grid.scale();
                        let x = ((p.x / scale.x) as u32).min(grid.cols() - 2);
                        let z = ((p.z / scale.z) as u32).min(grid.rows() - 2);
                        let side = u8::from(p.x / scale.x - x as f32 > p.z / scale.z - z as f32);
                        let Some([a, b, c]) = grid.triangle(x, z, side) else {
                            continue;
                        };
                        (
                            (b - a).cross(c - a).normalize_or_zero(),
                            grid.cell_material(x, z),
                        )
                    }
                    Shape3d::Box(_) => {
                        let v = local.abs();
                        (
                            if v.x >= v.y && v.x >= v.z {
                                Vec3::X
                            } else if v.y >= v.z {
                                Vec3::Y
                            } else {
                                Vec3::Z
                            },
                            0,
                        )
                    }
                    _ => continue,
                };
                hit.surface_normal = tb.q.rotate(if n.dot(local) < 0. { -n } else { n });
                let radius = match a.shape.baked() {
                    Shape3d::Sphere(ball) => ball.radius,
                    _ => {
                        let bounds = a.shape.compute_aabb(ta);
                        (bounds.max - bounds.min).length() * 0.5
                    }
                };
                items.push(Seam {
                    mover,
                    target,
                    block,
                    index,
                    hit,
                    material,
                    layer: d.filter,
                    radius,
                    point,
                });
            }
        }
    }
    items.sort_unstable_by_key(|x| (x.mover, x.block, x.index, ::core::cmp::Reverse(x.point)));
    let mut changed = false;
    for group in items.chunk_by(|a, b| a.mover == b.mover) {
        for e in group {
            if e.hit.contact_normal.dot(e.hit.surface_normal) < 0.99999
                && group.iter().any(|f| {
                    f.target != e.target
                        && f.hit.contact_normal.dot(f.hit.surface_normal) >= 0.99999
                        && InternalEdgeRemovingCollector3d::hides(
                            f.hit,
                            e.hit,
                            e.radius,
                            f.material == e.material && f.layer == e.layer,
                        )
                })
            {
                let m = &mut blocks[e.block].manifolds[e.index];
                m.points
                    .copy_within(e.point + 1..m.point_count as usize, e.point);
                m.point_count -= 1;
                changed = true;
            }
        }
    }
    if changed {
        for block in blocks {
            let mut read = 0;
            block.hits.retain_mut(|(_, count)| {
                let n = *count;
                *count = block.manifolds[read..read + n]
                    .iter()
                    .filter(|m| m.point_count != 0)
                    .count();
                read += n;
                *count > 0
            });
            block.manifolds.retain(|m| m.point_count != 0);
        }
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn near_boundary_eccentric_faces_defer_to_sat() {
        let a = Vec3::new(2., 200., 0.5);
        let b = Vec3::splat(0.5);
        let q = Quat::from_xyzw(0., 0., 1., 1.).normalize();
        let ta = Transform3 { p: Vec3::ZERO, q };
        let tb = Transform3 {
            p: Vec3::X * 200.5_f32.next_down(),
            q,
        };
        for (a, ta, b, tb) in [(a, ta, b, tb), (b, tb, a, ta)] {
            assert!(extruded_faces(a, ta, b, tb, 0.).is_none());
            let shape = |h| Shape3d::Box(Box3d::try_new(h).unwrap());
            let m = general_contact(&shape(a), ta, &shape(b), tb, 0., SimdMode::Scalar4);
            assert!(m.point_count > 0);
            assert!(m.points().iter().all(|p| p.separation <= 0.));
        }
    }
    #[test]
    fn planar_box_clip_matches_sat_and_preserves_shared_axis() {
        let h = Vec3::splat(0.5);
        let shape = Shape3d::Box(Box3d::try_new(h).unwrap());
        for angle in [-0.01, 0.01] {
            for dx in [-0.525, 0.525] {
                let a = Transform3::default();
                let b = Transform3 {
                    p: Vec3::new(dx, 0.998, 0.),
                    q: Quat::from_axis_angle(Vec3::Z, angle),
                };
                for (a, b) in [(a, b), (b, a)] {
                    let fast = extruded_faces(h, a, h, b, 0.02).unwrap();
                    let mut sat =
                        geom::collide_shapes_3d(&shape, a, &shape, b, 0.02, SimdMode::Scalar4);
                    sat.points.sort_unstable_by_key(|p| p.feature_id);
                    assert_eq!(fast.point_count, sat.point_count);
                    assert!((fast.normal - sat.normal).length() < 1e-5);
                    for (x, y) in fast.points.iter().zip(sat.points) {
                        assert_eq!(x.feature_id, y.feature_id);
                        assert_eq!(x.local_anchor_b.z.abs(), 0.5);
                        assert!((x.separation - y.separation).abs() < 1e-5);
                        assert!((x.local_anchor_a - y.local_anchor_a).length() < 1e-5);
                        assert!((x.local_anchor_b - y.local_anchor_b).length() < 1e-5);
                    }
                }
            }
        }
    }
    #[test]
    fn matching_ids_require_both_local_witnesses() {
        let mut patch = Manifold3d {
            normal: Vec3::Y,
            point_count: 4,
            ..Default::default()
        };
        for (i, p) in patch.points.iter_mut().enumerate() {
            p.feature_id = FeatureId3d::new(11, 0, i as u8, false);
            p.local_anchor_a = Vec3::X * i as f32;
        }
        let mut old = Warm {
            lambda: [2., 3., 4., 5.],
            ..Default::default()
        };
        old.set_geometry(&patch);
        patch.points[0].local_anchor_a += Vec3::Z * ::core::f32::consts::SQRT_2;
        patch.points[1].local_anchor_b += Vec3::Y * 0.007;
        let mut new = Warm::default();
        transfer_loads(&old, &patch, &mut new);
        assert_eq!(new.lambda, [0., 0., 4., 5.]);
    }
    #[test]
    fn box_warm_round_trip_and_unique_fallback() {
        let shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
        let ta = Transform3::default();
        let tb = Transform3 {
            p: Vec3::Y,
            q: Quat::IDENTITY,
        };
        let flat = aligned_faces(&shape, ta, &shape, tb, 0.02).unwrap();
        let cache = |m: &Manifold3d| Warm {
            normal: m.normal,
            ids: m.points.map(|p| p.feature_id.0),
            anchors: m.points.map(|p| [p.local_anchor_a, p.local_anchor_b]),
            lambda: [1., 2., 3., 4.],
            count: 4,
            ..Default::default()
        };
        for angle in [1e-7, 1e-5, 1e-3] {
            let q = Quat::from_axis_angle(Vec3::X, angle);
            let mut tilted = geom::collide_shapes_3d(
                &shape,
                ta,
                &shape,
                Transform3 { q, ..tb },
                0.02,
                SimdMode::Scalar4,
            );
            tilted.points.sort_unstable_by_key(|p| p.feature_id);
            assert_eq!(tilted.point_count, 4);
            for (a, b) in [(&flat, &tilted), (&tilted, &flat)] {
                let mut old = cache(a);
                let mut warm = Warm::default();
                transfer_loads(&old, b, &mut warm);
                assert_eq!(warm.lambda, old.lambda);
                old.ids.fill(0);
                warm.lambda.fill(0.);
                transfer_loads(&old, b, &mut warm);
                assert_eq!(warm.lambda, old.lambda);
                let mut duplicate = *b;
                duplicate.points[1] = duplicate.points[0];
                warm.lambda.fill(0.);
                transfer_loads(&old, &duplicate, &mut warm);
                assert_eq!(warm.lambda[1], 0.);
            }
        }
    }
}
