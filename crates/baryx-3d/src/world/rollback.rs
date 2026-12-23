use super::*;
/// Select the public or replay-sensitive digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigestMode {
    /// Pose, velocity and sleep status.
    PublicCanonical,
    /// All simulation inputs, topology and persistent caches.
    ExactInternal,
}
impl From<baryx_core::rollback::DigestMode> for DigestMode {
    fn from(v: baryx_core::rollback::DigestMode) -> Self {
        match v {
            baryx_core::rollback::DigestMode::Semantic => Self::PublicCanonical,
            _ => Self::ExactInternal,
        }
    }
}
/// Single precision rollback slot.
pub type World3dSnapshot = Snapshot<Vec3>;
/// Hybrid precision rollback slot.
#[cfg(feature = "f64-world")]
pub type World3dF64Snapshot = Snapshot<DVec3>;
#[derive(Default)]
struct ExtensionState {
    id: u32,
    version: u32,
    bytes: Vec<u8>,
}
/// Reusable two-tier checkpoint. Spatial acceleration scratch is reconstructed locally.
#[derive(Default)]
pub struct Snapshot<P: WorldPos3> {
    s: State<P>,
    extensions: Vec<ExtensionState>,
    valid: bool,
    cold_changed: bool,
    limits: Option<(usize, usize, usize)>,
}
impl<P: WorldPos3> RollbackSnapshot for Snapshot<P> {
    fn step_index(&self) -> u64 {
        self.s.tick
    }
}
impl<P: WorldPos3> Snapshot<P> {
    /// Live Tier-1 payload, excluding shared directories and unused capacity.
    pub fn estimated_tier1_bytes(&self) -> usize {
        self.s.bytes() + self.extensions.iter().map(|e| e.bytes.len()).sum::<usize>()
    }
}
impl<P: WorldPos3> State<P> {
    fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.sets.awake_set.sims.len()
                * (size_of::<BodySim3d<P>>() + size_of::<BodyState3d>() + 4)
            + self.contacts.bytes()
            + self.links.len() * size_of::<Link>()
            + self.pending.contacts.len() * size_of::<ContactEvent>()
            + self.pending.sensors.len() * size_of::<SensorEvent>()
    }
    fn copy_to(&self, d: &mut Self, pools: &mut Pools<P>) {
        d.tick = self.tick;
        d.gravity = self.gravity;
        d.config = self.config;
        d.ids.clone_from(&self.ids);
        d.cold.clone_from(&self.cold);

        d.chunks.clone_from(&self.chunks);
        ::core::mem::replace(&mut d.slots, self.slots.clone()).recycle_into(&mut pools.body);
        ::core::mem::replace(&mut d.users, self.users.clone()).recycle_into(&mut pools.user);
        ::core::mem::replace(&mut d.shapes, self.shapes.clone()).recycle_into(&mut pools.shape);
        if !Arc::ptr_eq(&self.sets.sleeping_sets, &d.sets.sleeping_sets) {
            let mut old =
                ::core::mem::replace(&mut d.sets.sleeping_sets, self.sets.sleeping_sets.clone());
            if let Some(slots) = Arc::get_mut(&mut old) {
                for slab in slots.drain(..).flatten() {
                    if Arc::strong_count(&slab) == 1 {
                        pools.sleep.push(slab);
                    }
                }
                pools.roots.push(old);
            }
        }
        let a = &self.sets.awake_set;
        let b = &mut d.sets.awake_set;
        b.sims.clone_from(&a.sims);
        b.body_indices.clone_from(&a.body_indices);
        b.states.clone_from(&a.states);
        self.contacts.copy_into(&mut d.contacts);
        d.links.clone_from(&self.links);
        d.pending.contacts.clone_from(&self.pending.contacts);
        d.pending.sensors.clone_from(&self.pending.sensors);
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Install a uniquely identified, versioned extension in registration order.
    pub fn register_extension(&mut self, e: Box<dyn WorldExtension + Send + Sync>) -> Res {
        if self
            .extensions
            .iter()
            .any(|x| x.extension_id() == e.extension_id())
        {
            return Err(PhysicsError::DuplicateOrderKey);
        }
        self.extensions.push(e);
        Ok(())
    }
    /// Estimate current hot payload before extension serialization.
    pub fn estimated_tier1_bytes(&self) -> usize {
        self.s.bytes()
    }
    /// Reserve hot and CoW buffers and bound live bodies, shapes and broadphase pairs.
    pub fn reserve_rollback_capacity(
        &mut self,
        bodies: usize,
        shapes: usize,
        pairs: usize,
        pages: usize,
    ) -> Res {
        if bodies < self.body_count()
            || shapes < self.s.ids.shape.live_count()
            || pairs < self.broad.table.len()
            || [bodies, shapes, pairs].into_iter().any(|v| v > 16_777_216)
            || pages > 8192
        {
            return Err(PhysicsError::CapacityExceeded);
        }
        let a = &mut self.s.sets.awake_set;
        reserve(&mut a.sims, bodies)?;
        reserve(&mut a.states, bodies)?;
        reserve(&mut a.body_indices, bodies)?;
        let b = &mut self.broad;
        reserve(&mut b.found, pairs)?;
        reserve(&mut b.keys, pairs)?;
        reserve(&mut b.moved, shapes)?;
        reserve(&mut b.members, bodies)?;
        reserve(&mut b.sleep, bodies)?;
        reserve(&mut self.pools.freezing, bodies)?;
        reserve(&mut b.wake, bodies)?;
        b.partition(pairs)?;
        reserve(&mut b.next.pairs, pairs)?;
        reserve(&mut self.s.contacts.pairs, pairs)?;
        for e in [&mut self.s.pending, &mut self.events] {
            reserve(&mut e.contacts, pairs)?;
            reserve(&mut e.sensors, pairs)?;
            reserve(&mut e.quarantined, bodies)?;
        }
        self.pools.body.reserve_pages(pages);
        self.pools.shape.reserve_pages(pages);
        self.pools.user.reserve_pages(pages);
        self.pools
            .body
            .reserve_directories(17, bodies.div_ceil(256));
        self.pools
            .shape
            .reserve_directories(17, shapes.div_ceil(256));
        self.pools
            .user
            .reserve_directories(17, bodies.div_ceil(512));
        self.vacant
            .try_reserve(bodies)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        while self.pools.roots.len() < 17 {
            self.pools.roots.push(Arc::new(Vec::with_capacity(bodies)));
        }
        while self.pools.sleep.len() < pages {
            self.pools.sleep.push(Arc::default());
        }
        self.limits = Some((bodies, shapes, pairs));
        Ok(())
    }
    /// Reuse an existing ring slot, returning obsolete unique pages to the pools.
    pub fn capture_snapshot(&mut self, out: &mut Snapshot<P>) {
        self.s.copy_to(&mut out.s, &mut self.pools);
        out.valid = true;
        out.limits = self.limits;
        out.cold_changed = self.broad.cold_changed;
        out.extensions
            .resize_with(self.extensions.len(), Default::default);
        for (e, x) in self.extensions.iter().zip(&mut out.extensions) {
            x.id = e.extension_id();
            x.version = e.schema_version();
            x.bytes.clear();
            e.capture_tier1(&mut x.bytes);
        }
    }
    /// Restore shared cold roots and active constraints. Refit unchanged proxy layouts in place.
    pub fn restore_snapshot(&mut self, snap: &Snapshot<P>) -> Res {
        if !snap.valid
            || snap.extensions.len() != self.extensions.len()
            || self
                .extensions
                .iter()
                .zip(&snap.extensions)
                .any(|(e, x)| e.extension_id() != x.id || e.schema_version() != x.version)
        {
            return Err(BAD);
        }
        for (e, x) in self.extensions.iter_mut().zip(&snap.extensions) {
            e.restore_tier1(&x.bytes)?;
        }
        let same = self.s.shapes.shares_directory_with(&snap.s.shapes)
            && Arc::ptr_eq(&self.s.chunks, &snap.s.chunks);
        for &i in &self.s.sets.awake_set.body_indices {
            self.islands.remove_body(i);
        }
        if !Arc::ptr_eq(&self.s.sets.sleeping_sets, &snap.s.sets.sleeping_sets) {
            self.vacant.clear();
            for (i, slab) in snap.s.sets.sleeping_sets.iter().enumerate() {
                if slab.is_none() {
                    self.vacant.push(::core::cmp::Reverse(i as u32));
                }
            }
        }
        // BVHs are runtime caches. Only changed cold instance pages can own
        // different inactive proxies. Never pin published trees in ring slots.
        let mut cold_changed = self.broad.cold_changed || snap.cold_changed;
        self.broad.moved.clear();
        if !same {
            let current = &self.s;
            let target = &snap.s;
            for page in 0..current.shapes.page_count().max(target.shapes.page_count()) {
                if current.shapes.shares_page_with(&target.shapes, page) {
                    continue;
                }
                for i in page * 256..(page + 1) * 256 {
                    let cold = |s: &State<P>| {
                        let sh = s.shapes.get(i)?;
                        let p = sh.proxy?;
                        (s.slot(sh.owner).ok()?.set_index != SET_AWAKE).then_some((
                            sh.id,
                            p,
                            s.bounds(sh),
                            sh.data().filter,
                        ))
                    };
                    let from = cold(current);
                    let to = cold(target);
                    if from == to {
                        continue;
                    }
                    if let Some((_, p, _, _)) = from {
                        self.inactive.remove_proxy(p);
                        cold_changed = true;
                    }
                    if to.is_some() {
                        self.broad.moved.push(i as u32);
                        cold_changed = true;
                    }
                }
            }
            for k in self.broad.keys.drain(..) {
                self.broad.table.remove_pair(k);
            }
            while let Some(p) = self.awake.active_proxy(0) {
                self.awake.remove_proxy(p);
            }
            self.broad.chunks_changed = true;
        }
        snap.s.copy_to(&mut self.s, &mut self.pools);
        self.broad.relink = true;
        self.limits = snap.limits;
        self.events.clear_preserving_capacity();
        self.log.clear();
        for k in 0..self.broad.moved.len() {
            let i = self.broad.moved[k];
            let sh = self.s.by_index(i);
            let id = sh.id;
            let proxy = self.inactive.insert_proxy(
                self.s.bounds(sh),
                Vec3::ZERO,
                sh.data().filter,
                i,
                id.raw(),
            )?;
            if sh.proxy != Some(proxy) {
                self.shape_mut(id)?.proxy = Some(proxy);
            }
        }
        self.broad.cold_changed = cold_changed;
        self.dirty = true;
        for i in 0..self.s.sets.awake_set.sims.len() {
            let b = self.s.sets.awake_set.sims[i];
            self.islands.add_body(b.id.index, true);
            let mut next = b.head;
            while let Some(id) = next {
                let sh = self.s.shape(id)?;
                next = sh.next;
                let bounds = self.s.bounds(sh);
                if same {
                    self.awake
                        .update_proxy(sh.proxy.ok_or(BAD)?, bounds, Vec3::ZERO);
                } else {
                    let p = self.awake.insert_proxy(
                        bounds,
                        Vec3::ZERO,
                        sh.data().filter,
                        id.index,
                        id.raw(),
                    )?;
                    if sh.proxy != Some(p) {
                        self.shape_mut(id)?.proxy = Some(p);
                    }
                }
            }
        }
        self.publish()
    }
    // Diagnostics remain proportional to the active set even on a cold map.
    pub(super) fn final_stage_digest(&self) -> Res<[u8; 32]> {
        let mut h = CanonicalHasher::new("baryx.post-sleep.v1");
        for b in &self.s.sets.awake_set.sims {
            h.push_u64(b.id.raw());
            b.position.encode_canonical(&mut h)?;
            h.push_quat(b.rotation)?;
            h.push_f32(b.sleep)?;
        }
        for e in &self.events.contacts {
            h.push_u64(e.shape_a.raw());
            h.push_u64(e.shape_b.raw());
            match e.kind {
                ContactEventKind::Begin => h.push_u32(0),
                ContactEventKind::End => h.push_u32(1),
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => {
                    h.push_u32(2);
                    h.push_f32(normal_impulse)?;
                    h.push_f32(approach_speed)?;
                }
            }
        }
        for e in &self.events.sensors {
            h.push_u64(e.sensor_shape.raw());
            h.push_u64(e.visitor_shape.raw());
            h.push_u32(e.entered as u32);
        }
        for e in &self.events.quarantined {
            h.push_u64(e.body_id.raw());
            h.push_u32(e.reason as u32);
        }
        Ok(h.finalize())
    }
    /// Compute a canonical, width-independent BLAKE3 state digest.
    pub fn state_digest(&self, mode: impl Into<DigestMode>) -> Res<[u8; 32]> {
        let exact = mode.into() == DigestMode::ExactInternal;
        let mut h = CanonicalHasher::new("baryx.world3d.v1");
        let s = &self.s;
        h.push_u64(s.tick);
        h.push_u32(exact as u32);
        if exact {
            let c = s.config;
            h.push_vec3(s.gravity)?;
            for v in [
                c.substeps,
                c.extra_substeps,
                c.extra_solver_iterations,
                c.enable_determinism_log as u32,
                c.enable_warm_starting as u32,
                c.enable_sleeping as u32,
            ] {
                h.push_u32(v);
            }
            h.push_u64(c.min_parallel_color_constraints as u64);
            for v in [
                c.contact_hertz,
                c.contact_damping_ratio,
                c.static_hertz_multiplier,
                c.max_contact_push_speed,
                c.restitution_threshold,
                c.speculative_distance,
                c.linear_slop,
                c.sleep_linear_threshold,
                c.sleep_angular_threshold,
                c.sleep_time_threshold,
            ] {
                h.push_f32(v)?;
            }
            for pool in [&s.ids.body, &s.ids.shape, &s.ids.joint, &s.chunks.ids] {
                h.push_u64(pool.epoch());
                h.push_u64(pool.high_water_mark() as u64);
                for &g in pool.generations() {
                    h.push_u32(g);
                }
            }
            if let Some((a, b, c)) = self.limits {
                h.push_u32(1);
                for n in [a, b, c] {
                    h.push_u64(n as u64)
                }
            } else {
                h.push_u32(0);
            }
        }
        for i in 0..s.slots.len() {
            let slot = *s.slots.get(i).ok_or(BAD)?;
            if !slot.is_alive() {
                continue;
            }
            let b = s.sim(slot);
            let v = s.state(slot);
            h.push_u64(b.id.raw());
            b.position.encode_canonical(&mut h)?;
            h.push_quat(b.rotation)?;
            h.push_vec3(v.lin_vel)?;
            h.push_vec3(v.ang_vel)?;
            h.push_u32(slot.set_index.min(FIRST_SLEEPING_SET));
            if exact {
                h.push_u32(slot.type_and_flags);
                h.push_u32(slot.set_index);
                h.push_u32(slot.local_index);
                h.push_u32(slot.shape_count);
                h.push_u64(b.head.unwrap_or_default().raw());
                h.push_u64(*s.users.get(i).ok_or(BAD)?);
                h.push_vec3(b.force)?;
                h.push_vec3(b.torque)?;
                h.push_vec3(b.center)?;
                let m = b.inertia;
                for f in [
                    m.xx,
                    m.xy,
                    m.xz,
                    m.yy,
                    m.yz,
                    m.zz,
                    b.inv_mass,
                    b.linear_damping,
                    b.angular_damping,
                    b.gravity_scale,
                    b.sleep,
                ] {
                    h.push_f32(f)?;
                }
                h.push_u32(b.steps);
                h.push_u32(b.iters);
                h.push_u32(b.target.is_some() as u32);
                if let Some((p, q)) = b.target {
                    p.encode_canonical(&mut h)?;
                    h.push_quat(q)?;
                }
            }
        }
        if !exact {
            return Ok(h.finalize());
        }
        for i in 0..s.shapes.len() {
            let sh = s.by_index(i as u32);
            if sh.id.is_null() {
                continue;
            }
            h.push_u64(sh.id.raw());
            h.push_u64(sh.owner.raw());
            h.push_u64(sh.next.unwrap_or_default().raw());
            let d = sh.data();
            h.push_vec3(d.local_transform.p)?;
            h.push_quat(d.local_transform.q)?;
            for v in [
                d.friction,
                d.restitution,
                d.rolling_resistance,
                d.twist_resistance,
                d.tangent_speed,
                d.density,
            ] {
                h.push_f32(v)?;
            }
            h.push_u32(d.filter.memberships);
            h.push_u32(d.filter.filters);
            h.push_u32(d.is_sensor as u32);
            h.push_u32(d.enable_hit_events as u32);
            h.push_u64(d.user_data);
            match &d.shape {
                Shape3d::Sphere(v) => {
                    h.push_u32(0);
                    h.push_vec3(v.center)?;
                    h.push_f32(v.radius)?
                }
                Shape3d::Box(v) => {
                    h.push_u32(1);
                    h.push_vec3(v.half_extents)?
                }
                Shape3d::Cylinder(v) => {
                    h.push_u32(2);
                    h.push_f32(v.radius)?;
                    h.push_f32(v.half_height)?
                }
                Shape3d::Capsule(v) => {
                    h.push_u32(3);
                    h.push_vec3(v.a)?;
                    h.push_vec3(v.b)?;
                    h.push_f32(v.radius)?
                }
                Shape3d::ConvexHull(v) => {
                    h.push_u32(4);
                    h.push_f32(v.radius())?;
                    h.push_u64(v.vertices().len() as u64);
                    for p in v.vertices() {
                        h.push_vec3(*p)?;
                    }
                }
                Shape3d::TriMesh(v) => {
                    h.push_u32(5);
                    h.push_u64(v.vertices().len() as u64);
                    for p in v.vertices() {
                        h.push_vec3(*p)?;
                    }
                    h.push_u64(v.indices().len() as u64);
                    for i in v.indices().iter().flatten() {
                        h.push_u32(*i);
                    }
                }
            }
        }
        h.push_u64(s.chunks.revision);
        h.push_u64(s.chunks.entries.len() as u64);
        for c in &s.chunks.entries {
            h.push_u32(c.id.0);
            h.push_u32(c.id.1);
            h.push_u64(c.body.raw());
            for l in c.blas.tree.leaves() {
                h.push_u32(l.leaf_id);
                h.push_u64(l.tie_key);
                h.push_vec3(l.bounds.min)?;
                h.push_vec3(l.bounds.max)?;
            }
            h.push_dvec3(c.blas.origin)?;
            h.push_u64(c.leaves.len() as u64);
            for &(k, id) in &c.leaves {
                h.push_u32(k);
                h.push_u64(id.raw());
            }
        }
        constraints(&mut h, &s.contacts, &s.links)?;
        h.push_u64(s.sets.sleeping_sets.len() as u64);
        for slab in s.sets.sleeping_sets.iter() {
            h.push_u32(slab.is_some() as u32);
            if let Some(b) = slab {
                constraints(&mut h, &b.contacts, &b.joints)?;
            }
        }
        h.push_u64(s.pending.contacts.len() as u64);
        for e in &s.pending.contacts {
            for i in [
                e.shape_a.raw(),
                e.shape_b.raw(),
                e.body_a.raw(),
                e.body_b.raw(),
            ] {
                h.push_u64(i);
            }
        }
        h.push_u64(s.pending.sensors.len() as u64);
        for e in &s.pending.sensors {
            for i in [
                e.sensor_shape.raw(),
                e.visitor_shape.raw(),
                e.sensor_body.raw(),
                e.visitor_body.raw(),
            ] {
                h.push_u64(i);
            }
        }
        h.push_u64(self.extensions.len() as u64);
        for e in &self.extensions {
            h.push_u32(e.extension_id());
            h.push_u32(e.schema_version());
            e.encode_deterministic(&mut h);
        }
        Ok(h.finalize())
    }
}
fn reserve<T>(v: &mut Vec<T>, n: usize) -> Res {
    v.try_reserve(n.saturating_sub(v.len()))
        .map_err(|_| PhysicsError::CapacityExceeded)
}
fn constraints(h: &mut CanonicalHasher, contacts: &Contacts, links: &[Link]) -> Res {
    h.push_u64(contacts.pairs.len() as u64);
    for p in &contacts.pairs {
        h.push_u64(p.shapes[0].raw());
        h.push_u64(p.shapes[1].raw());
        h.push_u32(p.count as u32);
        h.push_u32(p.touching as u32);
        for w in contacts.warm(p) {
            h.push_vec3(w.normal)?;
            h.push_vec3(w.slide)?;
            h.push_vec3(w.roll)?;
            h.push_f32(w.spin)?;
            for v in w.ids {
                h.push_u32(v);
            }
            for v in w.lambda {
                h.push_f32(v)?;
            }
        }
    }
    h.push_u64(links.len() as u64);
    for j in links {
        let d = j.desc;
        h.push_u64(j.id.raw());
        h.push_u64(d.body_a.raw());
        h.push_u64(d.body_b.raw());
        h.push_u32(d.collide_connected as u32);
        h.push_f32(d.hertz)?;
        h.push_f32(d.zeta)?;
        h.push_u32(d.extra_substeps);
        h.push_u32(d.extra_solver_iterations);
        h.push_vec3(d.frame.local_anchor_a)?;
        h.push_vec3(d.frame.local_anchor_b)?;
        h.push_quat(d.frame.local_rot_a)?;
        h.push_quat(d.frame.local_rot_b)?;
        use JointKind3d::*;
        match d.kind {
            Spherical => h.push_u32(0),
            Fixed => h.push_u32(1),
            Distance(l, u) => {
                h.push_u32(2);
                h.push_f32(l)?;
                h.push_f32(u)?
            }
            Revolute(b, m) | Prismatic(b, m) => {
                h.push_u32(if matches!(d.kind, Revolute(..)) { 3 } else { 4 });
                h.push_u32(b.is_some() as u32);
                if let Some((l, u)) = b {
                    h.push_f32(l)?;
                    h.push_f32(u)?;
                }
                h.push_u32(m.is_some() as u32);
                if let Some(v) = m {
                    h.push_f32(v.speed)?;
                    h.push_f32(v.max_effort)?;
                }
            }
            Motor(v, w, f, t) => {
                h.push_u32(5);
                h.push_vec3(v)?;
                h.push_vec3(w)?;
                h.push_f32(f)?;
                h.push_f32(t)?
            }
            Generic6Dof(spec) => {
                h.push_u32(6);
                for a in spec {
                    match a {
                        JointAxis3d::Free => h.push_u32(0),
                        JointAxis3d::Locked => h.push_u32(1),
                        JointAxis3d::Limited(l, u) => {
                            h.push_u32(2);
                            h.push_f32(l)?;
                            h.push_f32(u)?
                        }
                        JointAxis3d::Motorized(v) => {
                            h.push_u32(3);
                            h.push_f32(v.speed)?;
                            h.push_f32(v.max_effort)?
                        }
                    }
                }
            }
        }
        h.push_vec3(j.cache.linear)?;
        h.push_vec3(j.cache.angular)?;
        for v in j.cache.rows {
            h.push_f32(v)?;
        }
    }
    Ok(())
}
