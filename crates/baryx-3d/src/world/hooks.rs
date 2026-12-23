use super::*;
/// Solver material overrides for one contact patch. Geometry is read-only to the solver.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SolverContact3d {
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
    pub(super) fn new(a: &ShapeSlot3d, b: &ShapeSlot3d, normal: Vec3, separation: f32) -> Self {
        let (x, y) = (a.data(), b.data());
        Self {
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
    active: Vec<(ShapeId, BodyId)>,
}
impl Passage {
    pub fn bytes(&self) -> usize {
        self.active.len() * size_of::<(ShapeId, BodyId)>()
            + self.surfaces.len() * size_of::<(ShapeId, BodyId, Vec3)>()
    }
    pub fn remove_body(&mut self, id: BodyId) {
        self.active.retain(|x| x.1 != id);
    }
    pub fn copy_to(&self, d: &mut Self) {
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
        h.push_u64(self.active.len() as u64);
        for &(id, b) in &self.active {
            h.push_u64(id.raw());
            h.push_u64(b.raw());
        }
        Ok(())
    }
    pub fn detach(&mut self, id: ShapeId, b: BodyId) {
        self.surfaces.retain(|x| x.0 != id);
        self.active.retain(|x| x.0 != id && x.1 != b);
    }
    pub fn ignores(&self, id: ShapeId, b: BodyId) -> bool {
        self.active.binary_search(&(id, b)).is_ok()
    }
    pub fn behind(&self, id: ShapeId, tf: Transform3, p: Vec3) -> bool {
        self.surfaces
            .iter()
            .any(|&(s, _, n)| s == id && tf.q.rotate(n).dot(p - tf.p) < 0.)
    }
    pub(super) fn latch(&mut self, id: ShapeId, b: BodyId) {
        if let Err(i) = self.active.binary_search(&(id, b)) {
            self.active.insert(i, (id, b));
        }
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
        self.s.passage.latch(platform, body);
        Ok(())
    }
    pub(super) fn refresh_passage(&mut self) -> Res {
        if self.s.passage.surfaces.is_empty() {
            return Ok(());
        }
        let mut i = 0;
        while i < self.s.passage.active.len() {
            let (id, b) = self.s.passage.active[i];
            let surface = self.s.shape(id)?;
            let target = self.s.sim(self.s.slot(surface.owner)?);
            let mover = self.s.sim(self.s.slot(b)?);
            let mut cursor = mover.head;
            let mut keep = false;
            while let Some(sh) = cursor {
                let s = self.s.shape(sh)?;
                cursor = s.next;
                if !s.data().is_sensor
                    && geom::collide_shape_3d(
                        &s.data().shape,
                        pose(mover, mover.position, s.data()),
                        &surface.data().shape,
                        pose(target, mover.position, surface.data()),
                        self.s.config.speculative_distance,
                        self.s.config.simd_mode,
                    )
                    .point_count
                        != 0
                {
                    keep = true;
                    break;
                }
            }
            if keep {
                i += 1
            } else {
                self.s.passage.active.remove(i);
            }
        }
        Ok(())
    }
}
pub(super) fn modify<P: WorldPos3>(
    s: &mut State<P>,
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
                    latch = Some((surface.id, other.owner));
                    break;
                }
                if !s.passage.surfaces.is_empty() {
                    let t = s.sim(s.slot(surface.owner)?);
                    let p = s.sim(s.slot(other.owner)?).com();
                    if s.passage
                        .behind(surface.id, pose(t, p, surface.data()), Vec3::ZERO)
                    {
                        latch = Some((surface.id, other.owner));
                        break;
                    }
                }
            }
        }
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
                h.modify_solver_contacts(&mut edit);
                edit.validate()?;
            }
            if edit.enabled {
                patches[write] = patch;
                overrides.push(edit);
                write += 1;
            }
        }
        if let Some((id, body)) = latch {
            s.passage.latch(id, body);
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
