//! Pair policy and one-way passage state live outside the solver contact cache.
use super::*;

/// Shape-local blocking direction and allowed penetration from above (meters).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneWaySurface2d {
    /// Outward normal of the solid side, normalized on registration.
    pub normal: Vec2,
    /// Nonnegative distance tolerance.
    pub tolerance: f32,
}
/// Inputs to contact hooks, in canonical shape order.
#[derive(Clone, Copy, Debug)]
pub struct ContactContext2d {
    /// First shape and its owner.
    pub a: (ShapeId, BodyId),
    /// Second shape and its owner.
    pub b: (ShapeId, BodyId),
    /// World direction from A to B.
    pub normal: Vec2,
    /// True for a continuous impact outside the discrete contact table.
    pub continuous: bool,
}
/// Editable solver parameters for this pair only.
#[derive(Clone, Copy, Debug)]
pub struct SolverContact2d {
    /// Nonnegative Coulomb coefficient.
    pub friction: f32,
    /// Restitution in the closed unit interval.
    pub restitution: f32,
    /// Signed conveyor velocity along the contact tangent.
    pub tangent_velocity: f32,
    /// Set to false to suppress response.
    pub enabled: bool,
    /// Exclusive per-pair state shared with the ordered callback until separation.
    pub latch_state: u32,
}
impl SolverContact2d {
    pub(super) fn mixed(a: &ShapeRecord2d, b: &ShapeRecord2d) -> Self {
        Self {
            friction: ContactRecord2d::mix_friction(a.friction, b.friction),
            restitution: ContactRecord2d::mix_restitution(a.restitution, b.restitution),
            tangent_velocity: baryx_foundation::math::clamp_f32(
                a.tangent_speed + b.tangent_speed,
                -f32::MAX,
                f32::MAX,
            ),
            enabled: true,
            latch_state: 0,
        }
    }
    pub(super) fn validate(self) -> Result<(), PhysicsError> {
        if !self.friction.is_finite()
            || !self.tangent_velocity.is_finite()
            || !self.restitution.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if self.friction < 0. || !(0.0..=1.).contains(&self.restitution) {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }
}
/// Deterministic callbacks. Keep pair tests and per-contact modifications pure.
pub trait PhysicsHooks2d {
    /// Tier 1, shared by discrete and continuous pair tests.
    fn pair_filter(&self) -> &dyn PureParallelContactFilter {
        &AllowAllContactFilter
    }
    /// Tier 2, invoked for each solid candidate, including bullet impacts.
    fn modify_solver_contacts(&self, _pair: ContactContext2d, _out: &mut SolverContact2d) {}
    /// Tier 3, ordered by shape pair after all discrete contact modifications.
    fn ordered_pre_solve(
        &self,
        _pair: ContactContext2d,
        _out: &mut SolverContact2d,
        _latch: &mut u32,
    ) {
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct ContactLatch {
    pub a: ShapeId,
    pub b: ShapeId,
    pub value: u32,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Passage {
    pub trigger: Option<ShapeId>,
    pub body: BodyId,
    pub surface: ShapeId,
    pub pending: bool,
}

// Rotate the world into a basis with +Y along the platform normal. The tight
// bounds give the extreme support planes even for offset, mirrored fixtures.
pub(super) fn behind(
    surface: &ShapeRecord2d,
    ts: Transform2,
    moving: &ShapeRecord2d,
    tm: Transform2,
    policy: OneWaySurface2d,
    bodies: &[BodyData2d],
) -> bool {
    let planes = |ts: Transform2, tm: Transform2| {
        let n = ts.q.rotate(policy.normal);
        let align = Rot2 { cos: n.y, sin: n.x };
        let top = surface
            .shape
            .compute_aabb(Transform2 {
                p: Vec2::ZERO,
                q: align * ts.q,
            })
            .max
            .y;
        let bounds = moving.shape.compute_aabb(Transform2 {
            p: align.rotate(tm.p - ts.p),
            q: align * tm.q,
        });
        (n, bounds.min.y - top, bounds.max.y - top)
    };
    let (n, support, upper) = planes(ts, tm);
    let m = &bodies[moving.body_id.index as usize];
    let s = &bodies[surface.body_id.index as usize];
    let speed = (m.lin_vel - s.lin_vel).dot(n);

    let height = upper - support;
    // Never extend the front-side tolerance through an entire small object.
    let slop = min_f32(policy.tolerance, height * 0.25);
    let was_above = !m.teleported && !s.teleported && {
        let prev_s = compose_transform_2d(s.prev_transform, surface.local_transform);
        let prev_m = compose_transform_2d(m.prev_transform, moving.local_transform);
        planes(prev_s, prev_m).1 >= -slop
    };
    !was_above
        && (upper < 0. || (support < -slop && (speed > 0. || support + height * 0.5 < -slop)))
}
pub(super) fn two_sided(shape: &Shape2d) -> Shape2d {
    match shape.primitive() {
        Shape2d::ChainSegment(c) => Shape2d::Segment(baryx_geom2d::Segment2d { a: c.a, b: c.b }),
        s => s.clone(),
    }
}
pub(super) fn passing(passages: &[Passage], body: BodyId, surface: ShapeId) -> bool {
    passages
        .binary_search_by_key(&(body.raw(), surface.raw()), |p| {
            (p.body.raw(), p.surface.raw())
        })
        .is_ok()
}
pub(super) fn latch_value(latches: &[ContactLatch], a: ShapeId, b: ShapeId) -> u32 {
    latches
        .binary_search_by_key(&(a.raw(), b.raw()), |l| (l.a.raw(), l.b.raw()))
        .map_or(0, |i| latches[i].value)
}
pub(super) fn set_latch(latches: &mut Vec<ContactLatch>, a: ShapeId, b: ShapeId, value: u32) {
    match latches.binary_search_by_key(&(a.raw(), b.raw()), |l| (l.a.raw(), l.b.raw())) {
        Ok(i) if value == 0 => {
            latches.remove(i);
        }
        Ok(i) => latches[i].value = value,
        Err(i) if value != 0 => latches.insert(i, ContactLatch { a, b, value }),
        _ => {}
    }
}
impl World2d {
    /// Install, update or remove the policy of a static or kinematic shape.
    pub fn set_one_way_surface(
        &mut self,
        id: ShapeId,
        mut surface: Option<OneWaySurface2d>,
    ) -> Result<(), PhysicsError> {
        if !self.shape_ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let s = &mut self.shapes[id.index as usize];
        if let Some(p) = &mut surface {
            if !p.normal.is_finite() || !p.tolerance.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            p.normal = p.normal.normalize_or_zero();
            if !p.normal.is_finite()
                || p.normal == Vec2::ZERO
                || p.tolerance < 0.
                || s.is_sensor
                || self
                    .body_slots
                    .get(s.body_id.index as usize)
                    .is_none_or(|b| b.body_type() == BodyType::Dynamic)
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        if s.one_way != surface {
            let owner = s.body_id;
            let owner_idx = owner.index as usize;
            let tf = compose_transform_2d(self.bodies[owner_idx].transform, s.local_transform);
            let bounds = s.shape.compute_aabb(tf);
            self.one_way_count -= usize::from(s.one_way.is_some());
            self.one_way_count += usize::from(surface.is_some());
            Arc::make_mut(&mut self.shape_revision);
            s.one_way = surface;
            self.passages.retain(|p| p.surface != id);
            let pad = Vec2::splat(max_f32(
                self.config.speculative_distance,
                self.config.linear_slop,
            ));
            self.wake_shape_contact_neighbors(id);
            self.wake_sleepers_in_aabb(Aabb2::new(bounds.min - pad, bounds.max + pad));
        }
        Ok(())
    }
    /// Ignore a platform for this body until all of its solid fixtures have separated.
    pub fn request_drop_through(
        &mut self,
        body: BodyId,
        surface: ShapeId,
    ) -> Result<(), PhysicsError> {
        if !self.body_ids.is_valid(body.index, body.generation)
            || !self.shape_ids.is_valid(surface.index, surface.generation)
        {
            return Err(PhysicsError::InvalidHandle);
        }
        if self.shapes[surface.index as usize].one_way.is_none()
            || self
                .body_slots
                .get(body.index as usize)
                .is_none_or(|b| b.body_type() != BodyType::Dynamic)
        {
            return Err(PhysicsError::InvalidParameter);
        }
        self.latch(body, surface, None);
        self.wake_body_internal(body.index as usize);
        Ok(())
    }
    pub(super) fn latch(&mut self, body: BodyId, surface: ShapeId, trigger: Option<ShapeId>) {
        if let Err(i) = self
            .passages
            .binary_search_by_key(&(body.raw(), surface.raw()), |p| {
                (p.body.raw(), p.surface.raw())
            })
        {
            self.passages.insert(
                i,
                Passage {
                    body,
                    surface,
                    pending: trigger.is_none(),
                    trigger,
                },
            )
        }
    }
    // A disabled manifold (including a chain's back face) cannot determine lifetime.
    pub(super) fn prune_passages(&mut self, before_sweep: bool) {
        self.passages.retain_mut(|p| {
            // A fresh request is valid for the next CCD evaluation even when
            // the character starts the tick just beyond the speculative band.
            if before_sweep && p.pending {
                return true;
            }
            let surface = &self.shapes[p.surface.index as usize];
            let ts = compose_transform_2d(
                self.bodies[surface.body_id.index as usize].transform,
                surface.local_transform,
            );
            let body = &self.bodies[p.body.index as usize];
            let mut cursor = body.first_shape;
            let mut near = false;
            while let Some(s) = self.shapes.get(cursor as usize) {
                cursor = s.next_body_shape;
                if s.is_sensor || !s.filter.matches(surface.filter) {
                    continue;
                }
                let tm = compose_transform_2d(body.transform, s.local_transform);
                let m = collide_shapes_2d(
                    &s.shape,
                    tm,
                    &two_sided(&surface.shape),
                    ts,
                    if p.pending {
                        max_f32(self.config.speculative_distance, self.config.linear_slop)
                    } else {
                        0.
                    },
                );
                if m.points().iter().any(|v| v.separation <= 0.) {
                    p.pending = false;
                    return true;
                }
                near |= m.point_count != 0;
            }
            near && p.pending
        });
    }
    pub(super) fn prune_latches(&mut self) {
        self.latches.retain(|l| {
            let a = &self.shapes[l.a.index as usize];
            let b = &self.shapes[l.b.index as usize];
            let tf = |s: &ShapeRecord2d| {
                compose_transform_2d(
                    self.bodies[s.body_id.index as usize].transform,
                    s.local_transform,
                )
            };
            collide_shapes_2d(&two_sided(&a.shape), tf(a), &two_sided(&b.shape), tf(b), 0.)
                .point_count
                > 0
        });
    }
    pub(super) fn modify_contacts(
        &mut self,
        hooks: &dyn PhysicsHooks2d,
    ) -> Result<(), PhysicsError> {
        self.disabled_pairs.clear();
        let cached_len = self.hook_cache.len();
        // Pass 1: Tier-2 `modify_solver_contacts` on uncached solid pairs; replay cached pairs.
        for c in &mut self.contacts {
            if c.is_sensor || !c.has_manifold {
                continue;
            }
            if let Ok(ci) = self.hook_cache[..cached_len].binary_search_by_key(&c.key, |e| e.0) {
                let out = self.hook_cache[ci].1;
                c.friction = out.friction;
                c.restitution = out.restitution;
                c.tangent_speed = out.tangent_velocity;
                if !out.enabled {
                    c.has_manifold = false;
                    self.disabled_pairs.push(c.key);
                }
                continue;
            }
            let pair = ContactContext2d {
                a: (c.shape_a, c.body_a),
                b: (c.shape_b, c.body_b),
                normal: c.manifold.normal,
                continuous: false,
            };
            let mut out = SolverContact2d {
                friction: c.friction,
                restitution: c.restitution,
                tangent_velocity: c.tangent_speed,
                enabled: true,
                latch_state: latch_value(&self.latches, c.shape_a, c.shape_b),
            };
            hooks.modify_solver_contacts(pair, &mut out);
            out.validate()?;
            set_latch(&mut self.latches, c.shape_a, c.shape_b, out.latch_state);
            c.friction = out.friction;
            c.restitution = out.restitution;
            c.tangent_speed = out.tangent_velocity;
            if !out.enabled {
                c.has_manifold = false;
                self.disabled_pairs.push(c.key);
            }
            self.hook_cache.push((c.key, out));
        }
        // Pass 2: Tier-3 `ordered_pre_solve` only for pairs newly evaluated in Pass 1.
        if self.hook_cache.len() > cached_len {
            let mut cursor = cached_len;
            for c in &mut self.contacts {
                while cursor < self.hook_cache.len() && self.hook_cache[cursor].0 < c.key {
                    cursor += 1;
                }
                if cursor >= self.hook_cache.len() || self.hook_cache[cursor].0 != c.key {
                    continue;
                }
                if !c.is_sensor && c.has_manifold {
                    let pair = ContactContext2d {
                        a: (c.shape_a, c.body_a),
                        b: (c.shape_b, c.body_b),
                        normal: c.manifold.normal,
                        continuous: false,
                    };
                    let mut out = self.hook_cache[cursor].1;
                    let mut latch = out.latch_state;
                    hooks.ordered_pre_solve(pair, &mut out, &mut latch);
                    out.latch_state = latch;
                    out.validate()?;
                    set_latch(&mut self.latches, c.shape_a, c.shape_b, out.latch_state);
                    c.friction = out.friction;
                    c.restitution = out.restitution;
                    c.tangent_speed = out.tangent_velocity;
                    if !out.enabled {
                        c.has_manifold = false;
                        self.disabled_pairs.push(c.key);
                    }
                    self.hook_cache[cursor].1 = out;
                }
                cursor += 1;
            }
            self.hook_cache.sort_unstable_by_key(|e| e.0);
        }
        self.disabled_pairs.sort_unstable();
        self.contacts.retain(|c| c.is_sensor || c.has_manifold);
        Ok(())
    }
    /// Step with pair, manifold and ordered pre-solve hooks.
    pub fn step_with_hooks(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        hooks: &dyn PhysicsHooks2d,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, Some(hooks.pair_filter()), Some(hooks), None)
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Set a local blocking normal on a platform.
    pub fn set_one_way_surface(
        &mut self,
        id: ShapeId,
        p: Option<OneWaySurface2d>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_one_way_surface(id, p)
    }
    /// Pass through the platform until full separation.
    pub fn request_drop_through(&mut self, b: BodyId, s: ShapeId) -> Result<(), PhysicsError> {
        self.inner.request_drop_through(b, s)
    }
    /// Step with all three contact hook tiers.
    pub fn step_with_hooks(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        hooks: &dyn PhysicsHooks2d,
    ) -> Result<(), PhysicsError> {
        self.step_hybrid(dt, scheduler, Some(hooks.pair_filter()), Some(hooks))
    }
    /// Step with the same pure pair filter as the local world.
    pub fn step_with_filter(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        filter: &dyn PureParallelContactFilter,
    ) -> Result<(), PhysicsError> {
        self.step_hybrid(dt, scheduler, Some(filter), None)
    }
}
