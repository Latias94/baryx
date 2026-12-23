use super::*;
#[derive(Clone, Copy, Default)]
pub(super) struct Warm {
    pub normal: Vec3,
    pub ids: [u32; 4],
    pub lambda: [f32; 4],
    pub slide: Vec3,
    pub roll: Vec3,
    pub spin: f32,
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
#[derive(Clone, Default)]
pub(super) struct Contacts {
    pub pairs: Vec<Pair>,
    two: Vec<[Warm; 2]>,
    four: Vec<[Warm; 4]>,
    eight: Vec<[Warm; 8]>,
}
impl Contacts {
    // A CCD hit is already touching when it enters next tick's narrowphase.
    // Seed lifecycle only, never replay the time-of-impact impulse as a warm start.
    pub(super) fn impact(
        &mut self,
        shapes: [ShapeId; 2],
        bodies: [BodyId; 2],
        events: &mut StepEvents,
        hit: Option<(f32, f32)>,
    ) {
        let key = PairKey::new(shapes[0].index, shapes[1].index);
        let p = if let Some(p) = self.pairs.iter_mut().find(|p| p.key == key) {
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
            p
        };
        if let Some((approach_speed, normal_impulse)) = hit
            && !events.contacts.iter().any(|e| {
                e.shape_a == shapes[0]
                    && e.shape_b == shapes[1]
                    && matches!(e.kind, ContactEventKind::Hit { .. })
            })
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
        d.pairs.clone_from(&self.pairs);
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
    fn add(&mut self, mut p: Pair, w: &[Warm]) {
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
        self.warm_mut(i).copy_from_slice(w)
    }
}
// Each block owns a contiguous run of canonical keys, independent of SIMD
// width and worker count. Only the ordered merge touches the island graph,
// warm starts or events. Use the core disjoint runner for scoped mutable
// output slices and worker FP guards, with read-only range endpoints.
const BLOCK: usize = 128;
const BLOCK_STRIDE: usize = BLOCK * 8;
#[derive(Default)]
struct NarrowBlock {
    manifolds: Vec<Manifold3d>,
    mesh: Vec<Manifold3d>,
    hits: Vec<(PairKey, usize)>,
    tight: usize,
    box_nanos: u64,
    box_pairs: usize,
    penetration: f32,
    error: Option<PhysicsError>,
}
impl NarrowBlock {
    fn collide<P: WorldPos3>(
        &mut self,
        s: &State<P>,
        keys: &[PairKey],
        awake: &DynamicBvh4_3d,
        suppressed: &[(BodyId, BodyId)],
        filter: &dyn PureParallelContactFilter,
        clock: Option<fn() -> u64>,
    ) -> Res {
        self.hits.clear();
        self.tight = 0;
        self.box_nanos = 0;
        self.box_pairs = 0;
        self.penetration = 0.;
        self.manifolds.clear();
        let mode = s.config.simd_mode;
        for &key in keys {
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
                || suppressed.binary_search(&sorted(a.owner, c.owner)).is_ok()
                || !filter.should_collide(a.id, a.owner, da.user_data, c.id, c.owner, dc.user_data)
            {
                continue;
            }
            // The live proxy already includes half the speculative margin.
            // Only reject clearly separated pairs here. Repeat the precise
            // rebased test below for nearby and far-coordinate pairs.
            if sa.set_index == SET_AWAKE
                && sc.set_index == SET_AWAKE
                && let Some(x) = a.proxy.and_then(|p| awake.proxy(p))
                && let Some(y) = c.proxy.and_then(|p| awake.proxy(p))
            {
                let r = x.tight_aabb;
                let pad = (r.min.abs() + r.max.abs() + Vec3::splat(1.)) * (8. * f32::EPSILON);
                if !Aabb3::new(r.min - pad, r.max + pad).intersects(y.tight_aabb) {
                    continue;
                }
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
            // Work in the same rebased coordinates as geometry (including f64 worlds).
            let aabb = da.shape.compute_aabb(ta);
            let pad = Vec3::splat(limit);
            if !Aabb3::new(aabb.min - pad, aabb.max + pad).intersects(dc.shape.compute_aabb(tc)) {
                continue;
            }
            self.tight += 1;
            let start = self.manifolds.len();
            match (&da.shape, &dc.shape) {
                (Shape3d::TriMesh(m), other) => {
                    geom::collide_shape_trimesh_3d(other, tc, m, ta, limit, mode, &mut self.mesh);
                    self.manifolds
                        .extend(self.mesh.iter().copied().map(Manifold3d::flip));
                }
                (other, Shape3d::TriMesh(m)) => {
                    geom::collide_shape_trimesh_3d(other, ta, m, tc, limit, mode, &mut self.mesh);
                    self.manifolds.extend_from_slice(&self.mesh);
                }
                _ => {
                    let m =
                        aligned_faces(&da.shape, ta, &dc.shape, tc, limit).unwrap_or_else(|| {
                            let time = clock.filter(|_| {
                                matches!((&da.shape, &dc.shape), (Shape3d::Box(_), Shape3d::Box(_)))
                            });
                            let begin = time.map_or(0, |now| now());
                            let result =
                                geom::collide_shapes_3d(&da.shape, ta, &dc.shape, tc, limit, mode);
                            if let Some(now) = time {
                                self.box_nanos += now().saturating_sub(begin);
                                self.box_pairs += 1;
                            }
                            result
                        });
                    if m.point_count != 0 {
                        self.manifolds.push(m);
                    }
                }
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
                self.hits.push((key, count));
            }
        }
        Ok(())
    }
}
impl Broad {
    pub(super) fn partition(&mut self, pairs: usize) -> Res<usize> {
        let n = pairs.div_ceil(BLOCK);
        if n >= 1 << 31 {
            return Err(PhysicsError::CapacityExceeded);
        }
        while self.blocks.len() < n {
            let i = self.blocks.len() as u32;
            self.ranges.push(([i], [i + 1]));
            self.blocks.push(NarrowBlock {
                manifolds: Vec::with_capacity(BLOCK),
                hits: Vec::with_capacity(BLOCK),
                ..Default::default()
            });
        }
        self.offsets.clear();
        self.offsets.extend((0..n).map(|i| i * BLOCK));
        self.offsets.push(pairs);
        Ok(n)
    }
    pub(super) fn manifold(&self, index: usize) -> &Manifold3d {
        &self.blocks[index / BLOCK_STRIDE].manifolds[index % BLOCK_STRIDE]
    }
}
#[derive(Clone, Copy, Default)]
enum Finalized {
    // CCD and compound shapes need the ordered path with access to world caches.
    #[default]
    Pending,
    Single {
        proxy: DynamicProxyId,
        bounds: Aabb3,
        movement: Vec3,
        quarantined: bool,
    },
}
fn finish_body<P: WorldPos3>(
    b: BodySim3d<P>,
    mut v: BodyState3d,
    slot: BodySlot,
    c: SolverConfig,
    dt: f32,
) -> (BodySim3d<P>, BodyState3d, Vec3, bool) {
    let mut quarantined = false;
    let q = (v.delta_rot * b.rotation)
        .normalize()
        .canonical_hemisphere();
    let p = b
        .position
        .add_f32(v.delta_pos + b.rotation.rotate(b.center) - q.rotate(b.center));
    let mut sim = b;
    if valid_pos(p) && q.is_finite() && v.ang_vel.is_finite() && v.lin_vel.is_finite() {
        sim.position = p;
        sim.rotation = q;
        v.ang_vel = mask(v.ang_vel.flush_subnormal(), slot.locked_axes().0 >> 3);
        v.lin_vel = mask(v.lin_vel.flush_subnormal(), slot.locked_axes().0);
    } else {
        quarantined = true;
        v = Default::default();
    }
    if let Some((p, q)) = sim.target.take()
        && slot.body_type() == BodyType::Kinematic
    {
        sim.position = p;
        sim.rotation = q;
        v = Default::default();
    }
    sim.force = Vec3::ZERO;
    sim.torque = Vec3::ZERO;
    let movement = sim.position.sub_to_f32(b.position);
    v.delta_pos = Vec3::ZERO;
    v.delta_rot = Quat::IDENTITY;
    if c.enable_sleeping
        && slot.body_type() == BodyType::Dynamic
        && slot.flags() & body_flags::ENABLE_SLEEP != 0
        && v.lin_vel.length_squared() <= c.sleep_linear_threshold * c.sleep_linear_threshold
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
    finalized: Vec<Finalized>,
    pub table: PersistentPairTable,
    pub keys: Vec<PairKey>,
    pub found: Vec<(u32, u32)>,
    pub moved: Vec<u32>,
    blocks: Vec<NarrowBlock>,
    ranges: Vec<([u32; 1], [u32; 1])>,
    offsets: Vec<usize>,
    verifier: DisjointVerifier,
    pub next: Contacts,
    pub wake: Vec<BodyId>,
    pub members: Vec<u32>,
    pub sleep: Vec<u32>,
    pub suppressed: Vec<(BodyId, BodyId)>,
    pub dirty_keys: bool,
    pub relink: bool,
    pub cold_changed: bool,
    pub chunks_changed: bool,
}
pub(super) fn sorted(a: BodyId, b: BodyId) -> (BodyId, BodyId) {
    (a.min(b), a.max(b))
}
impl<P: WorldPos3> World3dCore<P> {
    /// Current number of contact patches for a shape pair.
    pub fn manifold_count(&self, a: ShapeId, b: ShapeId) -> usize {
        self.s
            .contacts
            .pairs
            .iter()
            .find(|p| p.shapes == [a.min(b), a.max(b)])
            .map_or(0, |p| p.count as usize)
    }
    /// Drop ephemeral mesh traversal results without changing physics.
    pub fn clear_triangle_cache(&mut self) {
        for block in &mut self.broad.blocks {
            block.mesh.clear();
        }
    }
    pub(super) fn wake_all(&mut self) -> Res {
        for i in 0..self.s.sets.sleeping_sets.len() {
            if let Some(s) = &self.s.sets.sleeping_sets[i] {
                self.wake_body(s.bodies[0].id)?;
            }
        }
        Ok(())
    }
    // Pool both the directory and its slabs. The heap is a derived index,
    // so checkpoint writes never detach a shared BinaryHeap allocation.
    fn directory(&mut self) -> Res<&mut SleepDirectory<P>> {
        let root = &mut self.s.sets.sleeping_sets;
        if Arc::get_mut(root).is_none() {
            let mut spare = self.pools.roots.pop().unwrap_or_default();
            Arc::get_mut(&mut spare)
                .ok_or(BAD)?
                .clone_from(root.as_ref());
            *root = spare;
        }
        Arc::get_mut(root).ok_or(BAD)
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
        let index = slot.set_index - FIRST_SLEEPING_SET;
        let slab = self
            .directory()?
            .get_mut(index as usize)
            .and_then(Option::take)
            .ok_or(BAD)?;
        self.vacant.push(::core::cmp::Reverse(index));
        for &b in &slab.bodies {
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
            self.s.contacts.add(p, slab.contacts.warm(&p));
        }
        self.s.links.extend_from_slice(&slab.joints);
        if Arc::strong_count(&slab) == 1 {
            self.pools.sleep.push(slab);
        }
        Ok(())
    }
    pub(super) fn unlink(&mut self, a: BodyId, b: BodyId) {
        if let Some(i) = self
            .islands
            .island_of(a.index)
            .or_else(|| self.islands.island_of(b.index))
        {
            self.islands.mark_edge_removed(i);
        }
    }
    fn forget(&mut self, i: u32, sh: Option<ShapeId>) {
        let b = &mut self.broad;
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
    pub(super) fn invalidate(&mut self, id: BodyId, shape: Option<ShapeId>) -> Res {
        self.s.editable(id)?;
        self.wake_body(id)?;
        // Retiring an immovable support must not activate unrelated islands.
        // A disabled endpoint can also have a suspended joint.
        let slot = self.s.slot(id)?;
        if slot.body_type() != BodyType::Dynamic || slot.set_index == SET_DISABLED {
            for i in 0..self.s.sets.sleeping_sets.len() {
                if let Some(slab) = &self.s.sets.sleeping_sets[i]
                    && (slab.contacts.pairs.iter().any(|p| {
                        p.bodies.contains(&id) && shape.is_none_or(|s| p.shapes.contains(&s))
                    }) || slab
                        .joints
                        .iter()
                        .any(|j| j.desc.body_a == id || j.desc.body_b == id))
                {
                    self.wake_body(slab.bodies[0].id)?;
                }
            }
        }
        self.forget(id.index, shape);
        let s = &mut self.s;
        let islands = &mut self.islands;
        s.contacts.pairs.retain(|p| {
            if p.bodies.contains(&id) && shape.is_none_or(|v| p.shapes.contains(&v)) {
                if p.touching {
                    p.event(&mut s.pending, ContactEventKind::End);
                }
                for b in p.bodies {
                    if let Some(i) = islands.island_of(b.index) {
                        islands.mark_edge_removed(i);
                    }
                }
                false
            } else {
                true
            }
        });
        Ok(())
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
            let Some(p) = sh.proxy else {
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
                self.s
                    .chunks
                    .visit(p.fat_aabb, p.filter, mode, |i| b.found.push((p.leaf_id, i)))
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
    pub(super) fn detect(
        &mut self,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
    ) -> Res {
        loop {
            self.publish()?;
            let b = &mut self.broad;
            if b.dirty_keys {
                b.keys.retain(|k| b.table.find(*k).is_some());
                b.keys.sort_unstable();
                b.keys.dedup();
                b.dirty_keys = false;
            }
            if self.limits.is_some_and(|v| b.keys.len() > v.2) {
                return Err(PhysicsError::CapacityExceeded);
            }

            b.next.clear();
            b.suppressed.clear();
            let s = &mut self.s;
            if !s.contacts.pairs.is_sorted_by_key(|p| p.key) {
                s.contacts.pairs.sort_unstable_by_key(|p| p.key);
            }
            s.links.sort_unstable_by_key(|j| j.id);
            if !b.keys.is_empty() {
                for j in &s.links {
                    if !j.desc.collide_connected {
                        b.suppressed.push(sorted(j.desc.body_a, j.desc.body_b));
                    }
                }
                b.suppressed.sort_unstable();
            }
            let n = b.partition(b.keys.len())?;
            let keys = &b.keys;
            let suppressed = &b.suppressed;
            let clock = self.profile.clock;
            run_disjoint_color_stage(
                &mut [],
                &b.offsets,
                &b.ranges[..n],
                &mut b.blocks[..n],
                keys.len(),
                &mut b.verifier,
                scheduler,
                s.config.min_parallel_color_constraints,
                |mut chunk| {
                    chunk.for_each_batch(|block, lo, hi| {
                        block.error = block
                            .collide(
                                s,
                                &keys[lo[0]..hi[0]],
                                &self.awake,
                                suppressed,
                                filter,
                                clock,
                            )
                            .err();
                    })
                },
            )?;
            self.profile.mark(1);
            self.profile.candidates = keys.len();
            self.profile.active = 0;
            self.profile.box_nanos = 0;
            self.profile.box_pairs = 0;
            self.profile.tight = 0;
            self.profile.penetration = 0.;
            let mut prev = 0;
            for (index, block) in b.blocks[..n].iter().enumerate() {
                self.profile.active += block.manifolds.len();
                self.profile.box_nanos += block.box_nanos;
                self.profile.box_pairs += block.box_pairs;
                self.profile.tight += block.tight;
                self.profile.penetration = max_f32(self.profile.penetration, block.penetration);
                if let Some(err) = block.error {
                    return Err(err);
                }
                let mut cursor = 0;
                for &(key, count) in &block.hits {
                    let start = index * BLOCK_STRIDE + cursor;
                    let ms = &block.manifolds[cursor..cursor + count];
                    cursor += count;
                    let (x, y) = key.shapes();
                    let a = s.by_index(x);
                    let c = s.by_index(y);
                    let sa = s.slot(a.owner)?;
                    let sc = s.slot(c.owner)?;
                    let sensor = if a.data().is_sensor {
                        Some(0)
                    } else if c.data().is_sensor {
                        Some(1)
                    } else {
                        None
                    };
                    if sa.set_index >= FIRST_SLEEPING_SET || sc.set_index >= FIRST_SLEEPING_SET {
                        b.wake.push(if sa.set_index >= FIRST_SLEEPING_SET {
                            a.owner
                        } else {
                            c.owner
                        });
                        continue;
                    }
                    while prev < s.contacts.pairs.len() && s.contacts.pairs[prev].key < key {
                        prev += 1;
                    }
                    let old = s.contacts.pairs.get(prev).filter(|p| p.key == key);
                    b.relink |= old.is_none_or(|p| p.count == 0);
                    let mut warm = [Warm::default(); 8];
                    for (m, w) in ms.iter().zip(&mut warm) {
                        if s.config.enable_warm_starting
                            && let Some(o) = old.and_then(|p| {
                                s.contacts
                                    .warm(p)
                                    .iter()
                                    .filter(|o| o.normal.dot(m.normal) > 0.9)
                                    .max_by(|a, b| {
                                        a.normal.dot(m.normal).total_cmp(&b.normal.dot(m.normal))
                                    })
                            })
                        {
                            w.slide = o.slide;
                            w.roll = o.roll;
                            w.spin = o.spin;
                            for (i, p) in m.points().iter().enumerate() {
                                if let Some(j) = o.ids.iter().position(|&f| f == p.feature_id.0) {
                                    w.lambda[i] = o.lambda[j];
                                }
                            }
                        }
                        w.normal = m.normal;
                        for (i, p) in m.points().iter().enumerate() {
                            w.ids[i] = p.feature_id.0;
                        }
                    }
                    let touching = ms.iter().any(|m| {
                        m.points().iter().any(|p| {
                            p.separation
                                <= if old.is_some_and(|p| p.touching) && sensor.is_none() {
                                    1e-5
                                } else {
                                    0.0
                                }
                        })
                    });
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
                    b.next.add(p, &warm[..ms.len()]);
                }
            }
            if b.wake.is_empty() {
                break;
            }
            self.profile.mark(2);
            while let Some(id) = self.broad.wake.pop() {
                self.wake_body(id)?;
            }
        }
        let b = &mut self.broad;
        let s = &mut self.s;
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
                && let Some(i) = p
                    .bodies
                    .iter()
                    .find_map(|b| self.islands.island_of(b.index))
            {
                self.islands.mark_edge_removed(i);
            }
        }
        ::core::mem::swap(&mut s.contacts, &mut b.next);
        if s.config.enable_determinism_log {
            let mut h = CanonicalHasher::new("pairs");
            for k in &b.keys {
                h.push_u32(k.shapes().0);
                h.push_u32(k.shapes().1);
            }
            self.log
                .record(s.tick + 1, DeterminismStage::BroadPhasePairs, h.finalize());
            for m in b.blocks[..b.keys.len().div_ceil(BLOCK)]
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
    pub(super) fn finalize(
        &mut self,
        dt: f32,
        filter: &dyn PureParallelContactFilter,
        scheduler: &dyn TaskScheduler,
    ) -> Res {
        let c = self.s.config;
        self.broad.sleep.clear();
        let awake = &mut self.s.sets.awake_set;
        let slots = &self.s.slots;
        let shapes = &self.s.shapes;
        let output = &mut self.broad.finalized;
        output.resize(awake.sims.len(), Finalized::Pending);
        for_each_dense_range(
            &mut awake.sims,
            &mut awake.states,
            output,
            scheduler,
            |sims, states, results| {
                for ((sim, v), result) in sims.iter_mut().zip(states).zip(results) {
                    *result = Finalized::Pending;
                    let Some(slot) = slots.get(sim.id.index as usize).copied() else {
                        continue;
                    };
                    let Some(sh) = sim.head.and_then(|id| shapes.get(id.index as usize)) else {
                        continue;
                    };
                    let Some(proxy) = sh.proxy else { continue };
                    if sh.next.is_some() {
                        continue;
                    }
                    let d = sh.data();
                    if slot.body_type() == BodyType::Dynamic
                        && v.delta_pos != Vec3::ZERO
                        && !d.is_sensor
                    {
                        // Same threshold as sweep(). Only skip traversal when a sweep
                        // could not have reached its static-tree query.
                        let aabb = d.shape.compute_aabb(pose(sim, sim.position, d));
                        let size = aabb.max - aabb.min;
                        let width = min_f32(size.x, min_f32(size.y, size.z));
                        if slot.flags() & body_flags::IS_BULLET != 0
                            || v.delta_pos.length_squared() >= width * width * 0.0625
                        {
                            continue;
                        }
                    }
                    let (next, state, movement, quarantined) = finish_body(*sim, *v, slot, c, dt);
                    *sim = next;
                    *v = state;
                    let bounds = proxy_bounds(sim, d, c.speculative_distance);
                    *result = Finalized::Single {
                        proxy,
                        bounds,
                        movement,
                        quarantined,
                    };
                }
            },
        )?;
        // Publish changes in awake index order so proxy lists, impacts,
        // quarantine events and sleep reductions are scheduler-independent.
        for i in 0..self.broad.finalized.len() {
            let (quarantined, movement) = match self.broad.finalized[i] {
                Finalized::Single {
                    proxy,
                    bounds,
                    movement,
                    quarantined,
                } => {
                    self.dirty |= self.awake.update_proxy(proxy, bounds, movement);
                    if !quarantined && !c.enable_sleeping {
                        continue;
                    }
                    (quarantined, None)
                }
                Finalized::Pending => {
                    let b = self.s.sets.awake_set.sims[i];
                    let mut v = self.s.sets.awake_set.states[i];
                    let slot = self.s.slot(b.id)?;
                    if slot.body_type() == BodyType::Dynamic {
                        self.sweep(&b, &mut v, filter)?;
                    }
                    let (sim, state, movement, quarantined) = finish_body(b, v, slot, c, dt);
                    self.s.sets.awake_set.sims[i] = sim;
                    self.s.sets.awake_set.states[i] = state;
                    (quarantined, Some(movement))
                }
            };
            let sim = &self.s.sets.awake_set.sims[i];
            if quarantined {
                self.events.quarantined.push(QuarantineEvent {
                    body_id: sim.id,
                    reason: PhysicsError::NonFinite,
                });
            }
            if c.enable_sleeping
                && let Some(root) = self.islands.island_of(sim.id.index)
            {
                let (_, time, steps, iters) = self.islands.state(root).ok_or(BAD)?;
                self.islands
                    .set_state(root, true, min_f32(time, sim.sleep), steps, iters);
                if sim.sleep > 0.0 && sim.sleep >= c.sleep_time_threshold {
                    self.broad.sleep.push(root);
                }
            }
            if let Some(movement) = movement {
                let mut next = sim.head;
                while let Some(id) = next {
                    let sh = self.s.shape(id)?;
                    next = sh.next;
                    self.dirty |=
                        self.awake
                            .update_proxy(sh.proxy.ok_or(BAD)?, self.s.bounds(sh), movement);
                }
            }
        }
        self.broad.sleep.sort_unstable();
        self.broad.sleep.dedup();

        let islands = &self.islands;
        self.broad.sleep.retain(|&root| {
            islands
                .state(root)
                .is_some_and(|(_, t, _, _)| t > 0.0 && t >= c.sleep_time_threshold)
        });
        if !self.broad.sleep.is_empty() {
            self.freeze_ready()?;
        }
        Ok(())
    }
    // Partition constraints once even if thousands of independent stacks
    // fall asleep together. Island graph node IDs are allocation-local, so
    // assign sleeping set IDs in order of the lowest member handle.
    fn freeze_ready(&mut self) -> Res {
        let graph = &self.islands;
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
        for &p in &contacts.pairs {
            let w = contacts.warm(&p);
            if let Some(i) = p.bodies.into_iter().find_map(job) {
                Arc::get_mut(&mut jobs[i]).ok_or(BAD)?.contacts.add(p, w);
            } else {
                retained.add(p, w);
            }
        }
        ::core::mem::swap(contacts, retained);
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
            members_for_slab(&slab, &mut self.broad.members);
            for b in &slab.bodies {
                let s = self.s.slot(b.id)?;
                self.forget(b.id.index, None);
                self.proxies(s, false)?;
                self.take(s)?;
            }
            let index = if let Some(::core::cmp::Reverse(i)) = self.vacant.pop() {
                self.directory()?[i as usize] = Some(slab);
                i
            } else {
                let slots = self.directory()?;
                let i = slots.len() as u32;
                slots.push(Some(slab));
                i
            };
            for k in 0..self.broad.members.len() {
                let s = self.slot_mut(self.broad.members[k])?;
                s.set_index = FIRST_SLEEPING_SET + index;
                s.local_index = k as u32;
                let s = *s;
                self.proxies(s, true)?;
            }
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
        let p = c.pairs.iter().find(|p| p.shapes == [a.min(b), a.max(b)])?;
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
        return None;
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
    for (i, p) in m.points.iter_mut().enumerate() {
        let tangent = u * u.dot(if i & 1 == 0 { lo } else { hi })
            + v * v.dot(if i & 2 == 0 { lo } else { hi });
        p.local_anchor_a = tangent + product(n, a);
        p.local_anchor_b = tangent - (d - axis * axis.dot(d)) - product(n, b);
        p.point = ta.p + p.local_anchor_a + n * (gap * 0.5);
        p.separation = gap;
        p.feature_id = geom::FeatureId3d::new(254, face, i as u8, n != axis);
    }
    Some(m)
}
