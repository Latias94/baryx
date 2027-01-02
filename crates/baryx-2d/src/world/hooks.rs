//! Pair policy and one-way passage state live outside the solver contact cache.
use super::*;
pub use baryx_core::{ContactHookScope, ContactResponseMode};

/// Linear and angular inverse-mass multipliers in canonical shape order.
pub type ContactMassScale2d = baryx_core::ContactMassScale;

pub(super) fn dispatch(
    scope: ContactHookScope,
    shapes: &[ShapeRecord2d],
    key: ContactKey2d,
) -> bool {
    scope == ContactHookScope::All
        || shapes[key.shape_a as usize].enable_contact_hooks
        || shapes[key.shape_b as usize].enable_contact_hooks
}

impl ContactContext2d {
    fn discrete(c: &ContactRecord2d) -> Self {
        Self {
            a: (c.shape_a, c.body_a),
            b: (c.shape_b, c.body_b),
            normal: c.manifold.normal,
            continuous: false,
        }
    }
}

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
#[non_exhaustive]
pub struct SolverContact2d {
    /// Coulomb coefficient in the range 0 to 1e6.
    pub friction: f32,
    /// Restitution in the closed unit interval.
    pub restitution: f32,
    /// Signed conveyor velocity along the contact tangent, bounded by 1e6 in magnitude.
    pub tangent_velocity: f32,
    /// Setting this to false turns Solve into Ignore. Explicit Sensor mode is retained.
    pub enabled: bool,
    /// Response multipliers from 0 to 1e6 for this contact only. Defaults to identity.
    pub mass_scale: ContactMassScale2d,
    /// Solve, report an overlap, or ignore the pair for this tick.
    pub mode: ContactResponseMode,
    /// Request a post-commit impulse callback for this pair. Defaults to false.
    pub report_solved: bool,
    /// Exclusive per-pair state shared with the ordered callback until separation.
    pub latch_state: u64,
}
impl Default for SolverContact2d {
    fn default() -> Self {
        Self {
            friction: 0.,
            restitution: 0.,
            tangent_velocity: 0.,
            enabled: true,
            mass_scale: Default::default(),
            mode: ContactResponseMode::Solve,
            report_solved: false,
            latch_state: 0,
        }
    }
}
impl SolverContact2d {
    pub(super) fn solves(self) -> bool {
        self.mode.solves(self.enabled)
    }

    // Unedited material combiners allow the entire finite coefficient range.
    pub(super) fn validate_material(self) -> Result<(), PhysicsError> {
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

    pub(super) fn validate(&mut self) -> Result<(), PhysicsError> {
        let edited = baryx_core::hooks::ContactEditScalars {
            friction: self.friction,
            restitution: self.restitution,
            tangent_velocity: self.tangent_velocity,
            mass_scale: self.mass_scale,
        }
        .validate_and_normalize()?;
        self.friction = edited.friction;
        self.restitution = edited.restitution;
        self.tangent_velocity = edited.tangent_velocity;
        self.mass_scale = edited.mass_scale;
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        hooks: &dyn PhysicsHooks2d,
        pair: ContactContext2d,
        bodies: &BodyStore<impl WorldPos2>,
    ) -> Result<(), PhysicsError> {
        let before = self.latch_state;
        let mut latch = before;
        hooks.ordered_pre_solve(pair, self, &mut latch);
        if latch != before {
            self.latch_state = latch;
        }
        self.mode = self.mode.normalize(self.enabled);
        self.validate()?;
        if !self.mass_scale.is_identity() {
            for (i, id) in [pair.a.1, pair.b.1].into_iter().enumerate() {
                let body = &bodies[id.index as usize];
                if !(body.inv_mass * self.mass_scale.inv_mass[i]).is_finite()
                    || !(body.inv_inertia * self.mass_scale.inv_inertia[i]).is_finite()
                {
                    return Err(PhysicsError::NonFinite);
                }
            }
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
    /// Select the solid pairs that receive Tier 2 and 3 callbacks.
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::OptInShapes
    }
    /// Called in canonical order after a successful commit for requested solver impulses.
    fn on_contact_solved(&self, _pair: ContactContext2d, _impulse: ContactImpulse2d) {}
    /// Tier 2, invoked for selected solid candidates, including bullet impacts.
    fn modify_solver_contacts(&self, _pair: ContactContext2d, _out: &mut SolverContact2d) {}
    /// Tier 3, ordered by shape pair after all discrete contact modifications.
    fn ordered_pre_solve(
        &self,
        _pair: ContactContext2d,
        _out: &mut SolverContact2d,
        _latch: &mut u64,
    ) {
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct ContactLatch {
    pub a: ShapeId,
    pub b: ShapeId,
    pub value: u64,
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
    bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
    origin: DVec2,
) -> bool {
    let planes = |ts: Transform2, tm: Transform2| {
        let n = ts.q.rotate(policy.normal);
        let align = Rot2 { cos: n.y, sin: n.x };
        let top = baryx_geom2d::compute_validated_aabb_2d(
            &surface.shape,
            Transform2 {
                p: Vec2::ZERO,
                q: align * ts.q,
            },
        )
        .max
        .y;
        let bounds = baryx_geom2d::compute_validated_aabb_2d(
            &moving.shape,
            Transform2 {
                p: align.rotate(tm.p - ts.p),
                q: align * tm.q,
            },
        );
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
        let (prev_s, prev_m) = bodies.pair_fixture_transforms(surface, moving, origin, true);
        planes(prev_s, prev_m).1 >= -slop
    };
    !was_above
        && (upper < 0. || (support < -slop && (speed > 0. || support + height * 0.5 < -slop)))
}
pub(super) fn two_sided(shape: &ValidatedShape2d) -> ValidatedShape2d {
    if let Shape2d::ChainSegment(c) = shape.primitive() {
        return ValidatedShape2d::try_new(Shape2d::Segment(baryx_geom2d::Segment2d {
            a: c.a,
            b: c.b,
        }))
        .unwrap_or_else(|_| shape.clone());
    }
    shape.clone()
}
pub(super) fn passing(passages: &[Passage], body: BodyId, surface: ShapeId) -> bool {
    passages
        .binary_search_by_key(&(body.raw(), surface.raw()), |p| {
            (p.body.raw(), p.surface.raw())
        })
        .is_ok()
}
pub(super) fn latch_value(latches: &[ContactLatch], a: ShapeId, b: ShapeId) -> u64 {
    latches
        .binary_search_by_key(&(a.raw(), b.raw()), |l| (l.a.raw(), l.b.raw()))
        .map_or(0, |i| latches[i].value)
}
pub(super) fn set_latch(latches: &mut Vec<ContactLatch>, a: ShapeId, b: ShapeId, value: u64) {
    match latches.binary_search_by_key(&(a.raw(), b.raw()), |l| (l.a.raw(), l.b.raw())) {
        Ok(i) if value == 0 => {
            latches.remove(i);
        }
        Ok(i) => latches[i].value = value,
        Err(i) if value != 0 => latches.insert(i, ContactLatch { a, b, value }),
        _ => {}
    }
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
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
        if self.bodies[s.body_id.index as usize].quarantined {
            return Err(PhysicsError::InvalidParameter);
        }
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
            self.one_way_count -= usize::from(s.one_way.is_some());
            self.one_way_count += usize::from(surface.is_some());
            Arc::make_mut(&mut self.shape_revision);
            s.one_way = surface;
            self.passages.retain(|p| p.surface != id);
            self.wake_shape_contact_neighbors(id);
            self.wake_shape_footprint(id.index);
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
        if self.bodies[body.index as usize].quarantined
            || self.shapes[surface.index as usize].one_way.is_none()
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
            let origin = self.origin.to_dvec2();
            let body = &self.bodies[p.body.index as usize];
            let mut cursor = body.first_shape;
            let mut near = false;
            while let Some(s) = self.shapes.get(cursor as usize) {
                cursor = s.next_body_shape;
                if s.is_sensor || !s.filter.matches(surface.filter) {
                    continue;
                }
                let (tm, ts) = self
                    .bodies
                    .pair_fixture_transforms(s, surface, origin, false);
                let m = collide_validated_shapes_2d(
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
            let (ta, tb) = self
                .bodies
                .pair_fixture_transforms(a, b, self.origin.to_dvec2(), false);
            collide_validated_shapes_2d(&two_sided(&a.shape), ta, &two_sided(&b.shape), tb, 0.)
                .point_count
                > 0
        });
    }
    pub(super) fn modify_contacts(
        &mut self,
        hooks: &dyn PhysicsHooks2d,
    ) -> Result<(), PhysicsError> {
        let scope = hooks.hook_scope();
        let cached_len = self.hook_cache.len();
        self.disabled_pairs.clear();
        self.recasts.extra.solved.clear();
        // Append new decisions in canonical order. Wake retries reuse the sorted prefix.
        for c in &self.contacts {
            if c.is_sensor || !c.has_manifold || !dispatch(scope, &self.shapes, c.key) {
                continue;
            }
            if self.hook_cache[..cached_len]
                .binary_search_by_key(&c.key, |e| e.0)
                .is_ok()
            {
                continue;
            }
            let mut out = SolverContact2d {
                friction: c.friction,
                restitution: c.restitution,
                tangent_velocity: c.tangent_speed,
                latch_state: latch_value(&self.latches, c.shape_a, c.shape_b),
                ..Default::default()
            };
            hooks.modify_solver_contacts(ContactContext2d::discrete(c), &mut out);
            out.validate()?;
            self.hook_cache.push((c.key, out));
        }
        if self.hook_cache.is_empty() {
            return Ok(());
        }
        // Run ordered edits only after every new Tier 2 callback has finished.
        let mut cursor = cached_len;
        for c in &mut self.contacts {
            if c.is_sensor || !c.has_manifold || !dispatch(scope, &self.shapes, c.key) {
                continue;
            }
            let pair = ContactContext2d::discrete(c);
            let out = if self.hook_cache.get(cursor).is_some_and(|e| e.0 == c.key) {
                let out = &mut self.hook_cache[cursor].1;
                cursor += 1;
                out.finish(hooks, pair, &self.bodies)?;
                set_latch(&mut self.latches, c.shape_a, c.shape_b, out.latch_state);
                *out
            } else if let Ok(i) =
                self.hook_cache[..cached_len].binary_search_by_key(&c.key, |e| e.0)
            {
                self.hook_cache[i].1
            } else {
                continue;
            };
            c.friction = out.friction;
            c.restitution = out.restitution;
            c.tangent_speed = out.tangent_velocity;
            if out.solves() {
                c.mass_scale = out.mass_scale;
                if out.report_solved {
                    self.recasts.extra.solved.push((pair, None));
                }
            } else {
                c.has_manifold = false;
                if out.mode == ContactResponseMode::Sensor {
                    // A speculative gap is still eligible for a later swept crossing.
                    if !c.manifold.points().iter().any(|p| p.separation <= 0.) {
                        continue;
                    }
                    c.is_sensor = true;
                    c.was_touching = self
                        .next_contacts
                        .binary_search_by_key(&c.key, |old| old.key)
                        .is_ok_and(|i| self.next_contacts[i].is_sensor);
                    c.touching = true;
                    c.last_h = 0.;
                    c.manifold.rolling_impulse = 0.;
                    for p in c.manifold.points_mut() {
                        p.normal_impulse = 0.;
                        p.tangent_impulse = 0.;
                    }
                }
                self.disabled_pairs.push(c.key);
            }
        }
        if cached_len != 0 && self.hook_cache.len() > cached_len {
            self.hook_cache.sort_unstable_by_key(|e| e.0);
        }
        self.contacts.retain(|c| c.is_sensor || c.has_manifold);
        Ok(())
    }

    pub(super) fn publish_solved(&mut self, hooks: Option<&dyn PhysicsHooks2d>) {
        let Some(hooks) = hooks else {
            return;
        };
        let solved = &mut self.recasts.extra.solved;
        if solved.is_empty() {
            return;
        }
        solved.sort_unstable_by_key(|(p, _)| (p.a.0, p.b.0, p.continuous));
        for &(pair, impact) in &self.recasts.extra.solved {
            // Quarantine can withdraw a pair during finalization.
            if let Some(c) = self.pair_contact(pair.a.0, pair.b.0) {
                let impulse = impact.unwrap_or_else(|| c.impulse());
                if baryx_core::hooks::should_publish_solved_contact(
                    pair.continuous,
                    c.touching,
                    impulse.load != 0. || impulse.friction != 0. || impulse.rolling != 0.,
                ) {
                    hooks.on_contact_solved(pair, impulse);
                }
            }
        }
    }
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Step with pair, manifold and ordered pre-solve hooks.
    pub fn step_with_hooks(
        &mut self,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        hooks: &dyn PhysicsHooks2d,
    ) -> Result<(), PhysicsError> {
        self.step_internal(dt, scheduler, Some(hooks.pair_filter()), Some(hooks))
    }
}

#[test]
fn mass_scale_validates_before_flushing_at_the_shared_threshold() {
    let mut contact = SolverContact2d {
        mass_scale: ContactMassScale2d::new(-1e-25, -0., 1e-25, 1e-20),
        ..Default::default()
    };
    assert_eq!(contact.validate(), Err(PhysicsError::InvalidParameter));
    contact.mass_scale.inv_mass[0] = 1.;
    contact.validate().unwrap();
    assert_eq!(
        contact.mass_scale.inv_mass.map(f32::to_bits),
        [1f32.to_bits(), 0]
    );
    assert_eq!(
        contact.mass_scale.inv_inertia.map(f32::to_bits),
        [0, 1e-20f32.to_bits()]
    );
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    pub(super) fn count_hooked_shapes(&self) -> u32 {
        self.shapes
            .iter()
            .filter(|s| s.alive && s.enable_contact_hooks)
            .count() as u32
    }
    pub(super) fn effective_hooks<'a>(
        &self,
        hooks: Option<&'a dyn PhysicsHooks2d>,
    ) -> Option<&'a dyn PhysicsHooks2d> {
        hooks.filter(|h| self.hooked_shape_count != 0 || h.hook_scope() == ContactHookScope::All)
    }
}
