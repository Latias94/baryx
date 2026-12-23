use super::*;
/// Solver material overrides for one contact patch. Geometry is read-only to the solver.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SolverContact3d {
    /// Persistent host bits for this generational shape pair. Zero releases the slot.
    pub latch_state: u64,
    /// Canonical shape pair.
    pub shapes: [ShapeId; 2],
    /// Body handles in shape order.
    pub bodies: [BodyId; 2],
    /// Direction from the first instance to the second.
    pub normal: Vec3,
    /// Deepest signed gap.
    pub separation: f32,
    /// Nonnegative Coulomb coefficient.
    pub friction: f32,
    /// Bounce coefficient in the unit interval.
    pub restitution: f32,
    /// Signed speed along the solver's first tangent in meters per second.
    pub tangent_velocity: f32,
    /// Disable this patch for the current solve.
    pub enabled: bool,
}
impl SolverContact3d {
    /// Stable identity across disabled manifolds and rollback.
    pub fn contact_id(&self) -> [ShapeId; 2] {
        self.shapes
    }
    pub(super) fn new(a: &ShapeSlot3d, b: &ShapeSlot3d, normal: Vec3, separation: f32) -> Self {
        let (x, y) = (a.data(), b.data());
        Self {
            latch_state: 0,
            shapes: [a.id, b.id],
            bodies: [a.owner, b.owner],
            normal,
            separation,
            friction: sqrt_f32(x.friction) * sqrt_f32(y.friction),
            restitution: max_f32(x.restitution, y.restitution),
            tangent_velocity: x.tangent_speed - y.tangent_speed,
            enabled: true,
        }
    }
    pub(super) fn validate(&self) -> Res {
        finite(
            self.friction.is_finite()
                && self.restitution.is_finite()
                && self.tangent_velocity.is_finite(),
        )?;
        check(self.friction >= 0. && (0.0..=1.).contains(&self.restitution))
    }
}
/// Tier-two callbacks run serially in canonical pair and patch order before packing.
pub trait PhysicsHooks3d {
    /// Override material response or disable this solver contact for one tick.
    fn modify_solver_contacts(&self, contact: &mut SolverContact3d);
    /// Ordered pre-solve notification after material validation, including disabled patches.
    fn pre_solve(&self, _contact: &SolverContact3d) {}
}
/// One-way solid side in shape-local coordinates.
#[derive(Clone, Copy, Debug)]
pub struct OneWaySurface3d {
    /// Nonzero outward direction, normalized at registration.
    pub normal: Vec3,
}
#[derive(Default)]
pub(super) struct Passage {
    pub surfaces: Vec<(ShapeId, BodyId, Vec3)>,
    // A latch spans the whole compound, including transitions across triangles.
    active: Vec<(ShapeId, BodyId, ShapeId)>,
    requests: Vec<(ShapeId, BodyId, ShapeId)>,
    latches: Vec<([ShapeId; 2], u64)>,
}
impl Passage {
    pub fn bytes(&self) -> usize {
        self.latches.len() * size_of::<([ShapeId; 2], u64)>()
            + (self.active.len() + self.requests.len()) * size_of::<(ShapeId, BodyId, ShapeId)>()
            + self.surfaces.len() * size_of::<(ShapeId, BodyId, Vec3)>()
    }
    pub fn remove_body(&mut self, id: BodyId) {
        self.active.retain(|x| x.1 != id);
        self.requests.retain(|x| x.1 != id);
    }
    pub fn copy_to(&self, d: &mut Self) {
        d.requests.clone_from(&self.requests);
        d.latches.clone_from(&self.latches);
        d.active.clone_from(&self.active);
        d.surfaces.clone_from(&self.surfaces);
    }
    pub fn hash(&self, h: &mut CanonicalHasher) -> Res {
        h.push_u64(self.surfaces.len() as u64);
        for &(id, b, n) in &self.surfaces {
            h.push_u64(id.raw());
            h.push_u64(b.raw());
            h.push_vec3(n)?;
        }
        h.push_u64(self.requests.len() as u64);
        for &(id, b, sh) in &self.requests {
            h.push_u64(id.raw());
            h.push_u64(b.raw());
            h.push_u64(sh.raw());
        }
        h.push_u64(self.active.len() as u64);
        h.push_u64(self.latches.len() as u64);
        for &(pair, value) in &self.latches {
            for id in pair {
                h.push_u64(id.raw());
            }
            h.push_u64(value);
        }
        for &(id, b, child) in &self.active {
            h.push_u64(child.raw());
            h.push_u64(id.raw());
            h.push_u64(b.raw());
        }
        Ok(())
    }
    pub fn detach(&mut self, id: ShapeId, _b: BodyId) {
        self.requests.retain(|x| x.0 != id && x.2 != id);
        self.latches.retain(|x| !x.0.contains(&id));
        self.surfaces.retain(|x| x.0 != id);
        self.active.retain(|x| x.0 != id && x.2 != id);
    }
    pub fn ignores(&self, id: ShapeId, b: BodyId) -> bool {
        self.active
            .binary_search_by_key(&(id, b), |x| (x.0, x.1))
            .is_ok()
    }
    pub fn behind(&self, id: ShapeId, tf: Transform3, p: Vec3) -> bool {
        self.surfaces
            .iter()
            .any(|&(s, _, n)| s == id && tf.q.rotate(n).dot(p - tf.p) < 0.)
    }
    pub(super) fn latch(&mut self, id: ShapeId, b: BodyId, child: ShapeId) {
        if let Err(i) = self.active.binary_search(&(id, b, child)) {
            self.active.insert(i, (id, b, child));
        }
    }
    pub(super) fn get(&self, id: [ShapeId; 2]) -> u64 {
        self.latches
            .binary_search_by_key(&id, |x| x.0)
            .map_or(0, |i| self.latches[i].1)
    }
    pub(super) fn set(&mut self, id: [ShapeId; 2], v: u64) {
        match self.latches.binary_search_by_key(&id, |x| x.0) {
            Ok(i) if v == 0 => {
                self.latches.remove(i);
            }
            Ok(i) => self.latches[i].1 = v,
            Err(i) if v != 0 => self.latches.insert(i, (id, v)),
            _ => {}
        }
    }
}
/// Classify the instance geometry, including intrinsic offsets, in a shared frame.
pub(super) fn center(shape: &Shape3d, t: Transform3) -> Vec3 {
    shape.compute_aabb(t).center()
}
impl<P: WorldPos3> State<P> {
    fn overlaps(&self, x: ShapeId, y: ShapeId) -> Res<bool> {
        let a = self.shape(x)?;
        let b = self.shape(y)?;
        let sa = self.slot(a.owner)?;
        let sb = self.slot(b.owner)?;
        if sa.set_index == SET_DISABLED
            || sb.set_index == SET_DISABLED
            || a.data().is_sensor
            || b.data().is_sensor
        {
            return Ok(false);
        }
        let ba = self.sim(sa);
        let bb = self.sim(sb);
        Ok(geom::overlap_shape_3d(
            &a.data().shape,
            pose(ba, ba.position, a.data()),
            &b.data().shape,
            pose(bb, ba.position, b.data()),
            self.config.simd_mode,
        ))
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Configure a solid static or kinematic instance. None restores two-sided contacts.
    pub fn set_one_way_surface(&mut self, id: ShapeId, surface: Option<OneWaySurface3d>) -> Res {
        let sh = self.s.shape(id)?;
        let b = sh.owner;
        check(self.s.editable(b)?.body_type() != BodyType::Dynamic && !sh.data().is_sensor)?;
        if let Some(s) = surface {
            finite(s.normal.is_finite())?;
        }
        let n = surface.map(|s| s.normal.normalize_or_zero());
        check(n.is_none_or(|n| n.is_finite() && n != Vec3::ZERO))?;
        if self.limits.is_some() {
            let mut plan = ::core::mem::take(&mut self.pools.plan);
            plan.clear();
            let slot = self.s.slot(b)?;
            plan.body(&self.s, self.s.sim(slot))?;
            plan.wake(&self.s, slot)?;
            if let Some(list) = self.broad.supports.get(b.index as usize) {
                for &id in list {
                    plan.wake(&self.s, self.s.slot(id)?)?;
                }
            }
            let result = plan.check(self);
            self.pools.plan = plan;
            result?;
        }
        self.preflight_body(b)?;
        self.broad.static_wakes.clear();
        self.invalidate(b, Some(id))?;
        self.proxy(id, true)?;
        self.s.passage.detach(id, b);
        if let Some(n) = n {
            self.s.passage.surfaces.push((id, b, n));
            self.s.passage.surfaces.sort_unstable_by_key(|x| x.0);
        }
        Ok(())
    }
    /// Wake a body and ignore a supporting platform until its last shape separates.
    pub fn request_drop_through(&mut self, body: BodyId, platform: ShapeId) -> Res {
        check(
            self.s.slot(body)?.body_type() == BodyType::Dynamic
                && self.s.passage.surfaces.iter().any(|x| x.0 == platform),
        )?;
        self.wake_body(body)?;
        let mut cursor = self.s.sim(self.s.slot(body)?).head;
        while let Some(id) = cursor {
            let sh = self.s.shape(id)?;
            cursor = sh.next;
            if !sh.data().is_sensor {
                let entry = (platform, body, id);
                if let Err(i) = self.s.passage.requests.binary_search(&entry) {
                    self.s.passage.requests.insert(i, entry);
                }
            }
        }
        Ok(())
    }
    pub(super) fn refresh_passage(&mut self) -> Res {
        for i in (0..self.s.passage.latches.len()).rev() {
            let [a, b] = self.s.passage.latches[i].0;
            if !self.s.overlaps(a, b)? {
                self.s.passage.latches.remove(i);
            }
        }
        for i in (0..self.s.passage.active.len()).rev() {
            let (id, body, child) = self.s.passage.active[i];
            if !self.s.overlaps(id, child)? {
                self.s.passage.active.remove(i);
                let mut cursor = self.s.sim(self.s.slot(body)?).head;
                while let Some(other) = cursor {
                    cursor = self.s.shape(other)?.next;
                    if self.s.overlaps(id, other)? {
                        self.s.passage.latch(id, body, other);
                    }
                }
            }
        }
        while let Some((platform, body, id)) = self.s.passage.requests.pop() {
            self.s.passage.latch(platform, body, id);
        }
        Ok(())
    }
}
#[derive(Default)]
pub(super) struct HookCache {
    edits: Vec<(([ShapeId; 2], usize), SolverContact3d)>,
}
impl HookCache {
    pub fn clear(&mut self) {
        self.edits.clear();
    }
    pub fn commit(&self, passage: &mut Passage) {
        for (_, edit) in &self.edits {
            passage.set(edit.shapes, edit.latch_state);
        }
    }
    pub fn notify(&self, h: &dyn PhysicsHooks3d) {
        for (_, edit) in &self.edits {
            h.pre_solve(edit);
        }
    }
    pub fn apply(
        &mut self,
        h: &dyn PhysicsHooks3d,
        mut edit: SolverContact3d,
        patch: usize,
        value: u64,
    ) -> Res<SolverContact3d> {
        let key = (edit.shapes, patch);
        match self.edits.binary_search_by_key(&key, |x| x.0) {
            Ok(i) => Ok(self.edits[i].1),
            Err(i) => {
                edit.latch_state = value;
                let original = edit;
                h.modify_solver_contacts(&mut edit);
                edit.validate()?;
                edit.shapes = original.shapes;
                edit.bodies = original.bodies;
                edit.normal = original.normal;
                edit.separation = original.separation;
                self.edits.insert(i, (key, edit));
                Ok(edit)
            }
        }
    }
}
pub(super) fn modify<P: WorldPos3>(
    s: &mut State<P>,
    cache: &mut HookCache,
    hits: &mut Vec<(PairKey, usize)>,
    patches: &mut Vec<Manifold3d>,
    overrides: &mut Vec<SolverContact3d>,
    hooks: Option<&dyn PhysicsHooks3d>,
) -> Res {
    overrides.clear();
    let mut read = 0;
    let mut write = 0;
    let mut pairs = 0;
    for i in 0..hits.len() {
        let (key, count) = hits[i];
        let (x, y) = key.shapes();
        let (a, b) = (s.by_index(x), s.by_index(y));
        let sensor = a.data().is_sensor || b.data().is_sensor;
        let mut latch = None;
        if !sensor {
            for (surface, other) in [(a, b), (b, a)] {
                if s.passage.ignores(surface.id, other.owner) {
                    latch = Some((surface.id, other.owner, other.id));
                    break;
                }
                if !s.passage.surfaces.is_empty() {
                    let t = s.sim(s.slot(surface.owner)?);
                    let mover = s.sim(s.slot(other.owner)?);
                    let p = mover.position;
                    if s.passage.behind(
                        surface.id,
                        pose(t, p, surface.data()),
                        center(&other.data().shape, pose(mover, p, other.data())),
                    ) {
                        latch = Some((surface.id, other.owner, other.id));
                        break;
                    }
                }
            }
        }
        let mut update = None;
        let first = write;
        for m in read..read + count {
            if latch.is_some() {
                continue;
            }
            let patch = patches[m];
            let gap = patch
                .points()
                .iter()
                .fold(f32::INFINITY, |x, p| min_f32(x, p.separation));
            let mut edit = SolverContact3d::new(a, b, patch.normal, gap);
            if !sensor && let Some(h) = hooks {
                edit = cache.apply(
                    h,
                    edit,
                    m - read,
                    update.unwrap_or_else(|| s.passage.get(edit.shapes)),
                )?;
                update = Some(edit.latch_state);
            }
            if edit.enabled {
                patches[write] = patch;
                overrides.push(edit);
                write += 1;
            }
        }

        if let Some((id, body, child)) = latch
            && s.overlaps(id, child)?
        {
            s.passage.latch(id, body, child);
        }
        if write > first {
            hits[pairs] = (key, write - first);
            pairs += 1;
        }
        read += count;
    }
    patches.truncate(write);
    hits.truncate(pairs);
    Ok(())
}
