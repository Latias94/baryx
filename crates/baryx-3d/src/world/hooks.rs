use super::*;
/// Deterministic world-level callback overriding how two shapes' surface coefficients
/// (friction or restitution) are combined into one contact coefficient.
///
/// Receives `(coeff_a, user_data_a, coeff_b, user_data_b)` in canonical shape order.
/// Must be pure, deterministic, and return finite nonnegative values (`0.0..=1.0` for restitution).
pub use baryx_core::MaterialCombiner as MaterialCombiner3d;
use baryx_core::hooks::{CONTACT_EDIT_LIMIT, ContactEditScalars};

#[derive(Clone, Copy, Default)]
pub(super) struct MaterialCombiners {
    pub friction: Option<MaterialCombiner3d>,
    pub restitution: Option<MaterialCombiner3d>,
}

pub(super) fn combine_material_coeffs(
    a: PhysicsMaterial3d,
    sqrt_fa: f32,
    b: PhysicsMaterial3d,
    sqrt_fb: f32,
    combiners: MaterialCombiners,
) -> Res<(f32, f32)> {
    let friction = if let Some(f) = combiners.friction {
        let v = flush_subnormal_f32(f(a.friction, a.user_data, b.friction, b.user_data));
        finite(v.is_finite())?;
        check(v >= 0.0)?;
        v
    } else if a.friction_rule == CoefficientCombineRule::DEFAULT_FRICTION
        && b.friction_rule == CoefficientCombineRule::DEFAULT_FRICTION
    {
        let prod = sqrt_fa * sqrt_fb;
        if prod.is_finite() { prod } else { f32::MAX }
    } else {
        let raw = CoefficientCombineRule::resolve_friction(a.friction_rule, b.friction_rule)
            .combine(a.friction, b.friction);
        if raw.is_finite() {
            raw
        } else if raw.is_sign_positive() {
            // Finite nonnegative Multiply overflow (e.g. 1e20 * 1e20) clamps cleanly.
            f32::MAX
        } else {
            return Err(PhysicsError::NonFinite);
        }
    };
    let restitution = if let Some(r) = combiners.restitution {
        let v = flush_subnormal_f32(r(a.restitution, a.user_data, b.restitution, b.user_data));
        finite(v.is_finite())?;
        check((0.0..=1.0).contains(&v))?;
        v
    } else if a.restitution_rule == CoefficientCombineRule::DEFAULT_RESTITUTION
        && b.restitution_rule == CoefficientCombineRule::DEFAULT_RESTITUTION
    {
        max_f32(a.restitution, b.restitution)
    } else {
        CoefficientCombineRule::resolve_restitution(a.restitution_rule, b.restitution_rule)
            .combine(a.restitution, b.restitution)
    };
    Ok((friction, restitution))
}

/// Linear and angular velocity of a contact surface.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SurfaceMotion3d {
    /// Linear velocity in world space.
    pub linear: Vec3,
    /// Angular velocity in world space.
    pub angular: Vec3,
    /// World-space origin for the angular term, evaluated at the contact centre.
    pub reference_offset: Vec3,
}

const _: () = {
    use ::core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<SurfaceMotion3d>() == 36);
    assert!(align_of::<SurfaceMotion3d>() == 4);
    assert!(offset_of!(SurfaceMotion3d, linear) == 0);
    assert!(offset_of!(SurfaceMotion3d, angular) == 12);
    assert!(offset_of!(SurfaceMotion3d, reference_offset) == 24);
};
/// Per-side inverse mass and inertia multipliers for one contact.
pub type ContactMassScale3d = baryx_core::ContactMassScale;
pub use baryx_core::{ContactHookScope, ContactResponseMode};

pub(super) fn apply_mass_scale(scale: ContactMassScale3d, r: &mut Rigid, side: usize) {
    r.inv_mass = r.inv_mass * scale.inv_mass[side];
    let k = scale.inv_inertia[side];
    let t = &mut r.inv_i;
    t.xx *= k;
    t.yy *= k;
    t.zz *= k;
    t.xy *= k;
    t.xz *= k;
    t.yz *= k;
}
/// Canonical identity of a solved contact patch.
#[derive(Clone, Copy, Debug)]
pub struct ContactContext3d {
    /// First shape and owner.
    pub a: (ShapeId, BodyId),
    /// Second shape and owner.
    pub b: (ShapeId, BodyId),
    /// Normal from A to B.
    pub normal: Vec3,
    /// Patch ordinal for contact_impulse.
    pub patch: usize,
    /// True for a continuous impact outside the discrete table.
    pub continuous: bool,
}
/// Editable geometry and response for one patch. Point identities and positions are read-only.
/// Gaps, coefficients, inverse mass and inertia scales, and surface speeds are
/// limited to a magnitude of 1e6. Invalid edits reject the step atomically.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct SolverContact3d {
    /// Persistent host bits for this generational shape pair. Zero releases the slot.
    pub latch_state: u64,
    /// Request a final impulse notification for this patch. Defaults to false.
    pub report_solved: bool,
    /// Canonical shape pair. Articulation colliders use even generations
    /// reserved for callbacks and hit events. Rigid handles have odd generations.
    pub shapes: [ShapeId; 2],
    /// Body handles in shape order.
    pub bodies: [BodyId; 2],
    /// Link identities for articulation endpoints. Their even-generation body
    /// and shape handles are callback keys, never live rigid handles.
    #[cfg(feature = "articulation")]
    pub articulation_links: [Option<ArticulationLinkId>; 2],
    /// Direction from the first instance to the second.
    pub normal: Vec3,
    /// Original world-space midpoints, valid up to point_count.
    pub positions: [DVec3; 4],
    /// Editable signed gaps, in metres. Negative denotes penetration.
    pub separations: [f32; 4],
    from_manifold: bool,
    normal_edited: bool,
    gap_edits: u8,
    /// Deepest signed gap. Changing it shifts all unedited point gaps.
    pub separation: f32,
    /// Nonnegative Coulomb coefficient.
    pub friction: f32,
    /// Bounce coefficient in the unit interval.
    pub restitution: f32,
    /// Signed speed along the solver's first tangent in meters per second.
    pub tangent_velocity: f32,
    /// Disable this patch for the current solve.
    pub enabled: bool,
    /// Effective rolling resistance length.
    pub rolling_resistance: f32,
    /// Effective twist resistance length.
    pub twist_resistance: f32,
    /// Sub-shape indices in canonical shape order, indexed by manifold point.
    pub subshapes: [[u32; 2]; 4],
    /// Target velocity of B relative to A, added to the legacy first-tangent speed.
    pub surface_motion: SurfaceMotion3d,
    /// Optional full-precision world pivot overriding the motion's f32 reference offset.
    pub reference_offset_f64: Option<DVec3>,
    /// Per-side inverse mass and inertia scaling. Each pair is ordered [A, B].
    pub mass_scale: ContactMassScale3d,
    /// Bit i disables point i. Only the low point_count bits are used.
    pub disabled_points: u8,
    /// Original number of points before masking, at most four.
    pub point_count: u8,
    /// Material IDs associated with the two sub-shapes.
    pub subshape_materials: [u16; 2],
    /// Requested contact response.
    pub mode: ContactResponseMode,
}
#[derive(Clone, Copy)]
pub(super) struct PairMaterialCoeffs {
    pub(super) friction: f32,
    pub(super) restitution: f32,
    pub(super) tangent_velocity: f32,
    pub(super) rolling_resistance: f32,
    pub(super) twist_resistance: f32,
}

#[inline]
pub(super) fn resolve_pair_material_descriptors(
    [x, y]: [&ShapeDesc3d; 2],
    roots: [f32; 2],
    ids: [u16; 2],
    table: &[(u16, PhysicsMaterial3d)],
    combiners: MaterialCombiners,
) -> Res<PairMaterialCoeffs> {
    let effective = |d: &ShapeDesc3d, i: usize| match materials::lookup(table, ids[i]) {
        Some(m) => (m, sqrt_f32(m.friction)),
        None => (PhysicsMaterial3d::shape(d), roots[i]),
    };
    let (ma, fa) = effective(x, 0);
    let (mb, fb) = effective(y, 1);
    let (friction, restitution) = combine_material_coeffs(ma, fa, mb, fb, combiners)?;
    Ok(PairMaterialCoeffs {
        friction,
        restitution,
        tangent_velocity: x.tangent_speed - y.tangent_speed,
        rolling_resistance: max_f32(ma.rolling_resistance, mb.rolling_resistance),
        twist_resistance: max_f32(ma.twist_resistance, mb.twist_resistance),
    })
}

#[inline]
pub(super) fn resolve_pair_material_slots(
    a: &ShapeSlot3d,
    b: &ShapeSlot3d,
    table: &[(u16, PhysicsMaterial3d)],
    combiners: MaterialCombiners,
) -> Res<PairMaterialCoeffs> {
    let (da, db) = (a.data(), b.data());
    resolve_pair_material_descriptors(
        [da, db],
        [a.sqrt_friction, b.sqrt_friction],
        [da.material_id, db.material_id],
        table,
        combiners,
    )
}

impl SolverContact3d {
    #[inline]
    pub(super) fn coeffs(&self) -> PairMaterialCoeffs {
        PairMaterialCoeffs {
            friction: self.friction,
            restitution: self.restitution,
            tangent_velocity: self.tangent_velocity,
            rolling_resistance: self.rolling_resistance,
            twist_resistance: self.twist_resistance,
        }
    }
    // Subtract the pivot before narrowing to contact space. The caller supplies
    // a local point relative to its own high-precision origin.
    pub(super) fn surface_at(&self, origin: DVec3, point: Vec3) -> Res<(Vec3, f32)> {
        let field = self.surface_motion;
        let mut velocity = field.linear;
        if field.angular != Vec3::ZERO {
            let pivot = self
                .reference_offset_f64
                .unwrap_or_else(|| field.reference_offset.to_dvec3());
            velocity += field.angular.cross(origin.sub_to_f32(pivot) + point);
        }
        let spin = self.normal.dot(field.angular);
        finite(velocity.is_finite() && spin.is_finite())?;
        check(velocity.length_squared() <= CONTACT_EDIT_LIMIT * CONTACT_EDIT_LIMIT)?;
        Ok((velocity.flush_subnormal(), flush_subnormal_f32(spin)))
    }
    pub(super) fn sensor_event(&self) -> Option<SensorEvent> {
        (self.mode.normalize(self.enabled) == ContactResponseMode::Sensor).then_some(SensorEvent {
            sensor_shape: self.shapes[0],
            visitor_shape: self.shapes[1],
            sensor_body: self.bodies[0],
            visitor_body: self.bodies[1],
            entered: true,
        })
    }
    pub(super) fn solves(&self) -> bool {
        self.mode.solves(self.enabled)
            && (!self.disabled_points & ((1u8 << self.point_count.min(4)) - 1)) != 0
    }
    /// Stable identity across disabled manifolds and rollback.
    pub fn contact_id(&self) -> [ShapeId; 2] {
        self.shapes
    }
    pub(super) fn from_slots(
        a: &ShapeSlot3d,
        b: &ShapeSlot3d,
        normal: Vec3,
        separation: f32,
        ids: [u16; 2],
        table: &[(u16, PhysicsMaterial3d)],
        combiners: MaterialCombiners,
    ) -> Res<Self> {
        Self::from_descriptors(
            [a.id, b.id],
            [a.owner, b.owner],
            [a.data(), b.data()],
            [a.sqrt_friction, b.sqrt_friction],
            normal,
            separation,
            ids,
            table,
            combiners,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_descriptors(
        shapes: [ShapeId; 2],
        bodies: [BodyId; 2],
        [x, y]: [&ShapeDesc3d; 2],
        roots: [f32; 2],
        normal: Vec3,
        separation: f32,
        ids: [u16; 2],
        table: &[(u16, PhysicsMaterial3d)],
        combiners: MaterialCombiners,
    ) -> Res<Self> {
        let coeffs = resolve_pair_material_descriptors([x, y], roots, ids, table, combiners)?;
        Ok(Self {
            latch_state: 0,
            report_solved: false,
            shapes,
            bodies,
            positions: [DVec3::ZERO; 4],
            separations: [separation; 4],
            from_manifold: false,
            normal_edited: false,
            gap_edits: 0,
            #[cfg(feature = "articulation")]
            articulation_links: [None; 2],
            normal,
            separation,
            friction: coeffs.friction,
            restitution: coeffs.restitution,
            tangent_velocity: coeffs.tangent_velocity,
            enabled: true,
            rolling_resistance: coeffs.rolling_resistance,
            twist_resistance: coeffs.twist_resistance,
            subshapes: [[0; 2]; 4],
            surface_motion: SurfaceMotion3d::default(),
            reference_offset_f64: None,
            mass_scale: ContactMassScale3d::default(),
            disabled_points: 0,
            point_count: 1,
            subshape_materials: ids,
            mode: ContactResponseMode::Solve,
        })
    }
    pub(super) fn geometry(&mut self, m: &Manifold3d, origin: DVec3) {
        self.from_manifold = true;
        self.point_count = m.point_count;
        self.subshapes = [[0; 2]; 4];
        for (i, p) in m.points().iter().enumerate() {
            self.subshapes[i] = [p.subshape_a, p.subshape_b];
            self.positions[i] = origin.offset(p.point);
            self.separations[i] = p.separation;
        }
    }
    pub(super) fn geometry_edited(&self) -> bool {
        self.normal_edited || self.gap_edits != 0
    }
    fn finish_geometry(&mut self, original: &Self) -> Res {
        self.positions = original.positions;
        self.normal = self.normal.flush_subnormal();
        self.normal_edited = self.normal != original.normal;
        self.separation = flush_subnormal_f32(self.separation);
        finite(self.normal.is_finite() && self.separation.is_finite())?;
        if self.normal_edited {
            self.normal = self.normal.normalize_or_zero().flush_subnormal();
            check(self.normal != Vec3::ZERO && self.normal.is_finite())?;
        }
        check(abs_f32(self.separation) <= CONTACT_EDIT_LIMIT)?;
        let shift = self.separation - original.separation;
        self.separations = self.separations.map(flush_subnormal_f32);
        // Never cache edits to slots outside the original manifold.
        check((1..=4).contains(&self.point_count))?;
        self.separations[self.point_count as usize..].fill(0.);
        self.separation = f32::INFINITY;
        for i in 0..self.point_count as usize {
            if self.separations[i] == original.separations[i] {
                self.separations[i] += shift;
            }
            finite(self.separations[i].is_finite())?;
            self.separations[i] = flush_subnormal_f32(self.separations[i]);
            check(abs_f32(self.separations[i]) <= CONTACT_EDIT_LIMIT)?;
            if self.separations[i] != original.separations[i] {
                self.gap_edits |= 1 << i;
            }
            self.separation = min_f32(self.separation, self.separations[i]);
        }
        Ok(())
    }
    fn run_tier(&mut self, callback: impl FnOnce(&mut Self)) -> Res {
        let original = *self;
        callback(self);
        #[cfg(feature = "articulation")]
        {
            self.articulation_links = original.articulation_links;
        }
        self.shapes = original.shapes;
        self.bodies = original.bodies;
        self.point_count = original.point_count;
        self.subshape_materials = original.subshape_materials;
        self.subshapes = original.subshapes;
        self.finish_geometry(&original)?;
        self.normal_edited |= original.normal_edited;
        self.validate()?;
        self.disabled_points &= (1 << self.point_count) - 1;
        Ok(())
    }
    pub(super) fn validate(&mut self) -> Res {
        let scalars = ContactEditScalars {
            friction: self.friction,
            restitution: self.restitution,
            tangent_velocity: self.tangent_velocity,
            mass_scale: self.mass_scale,
        }
        .validate_and_normalize()?;
        self.mass_scale = scalars.mass_scale;
        self.friction = scalars.friction;
        self.restitution = scalars.restitution;
        self.tangent_velocity = scalars.tangent_velocity;
        self.rolling_resistance = baryx_core::hooks::validate_nonnegative_hook_scalar(
            self.rolling_resistance,
            CONTACT_EDIT_LIMIT,
        )?;
        self.twist_resistance = baryx_core::hooks::validate_nonnegative_hook_scalar(
            self.twist_resistance,
            CONTACT_EDIT_LIMIT,
        )?;
        let field = &mut self.surface_motion;
        for v in [
            &mut field.linear,
            &mut field.angular,
            &mut field.reference_offset,
        ] {
            finite(v.is_finite())?;
            *v = v.flush_subnormal();
            finite(v.length_squared().is_finite())?;
            check(v.length_squared() <= CONTACT_EDIT_LIMIT * CONTACT_EDIT_LIMIT)?;
        }
        if let Some(p) = &mut self.reference_offset_f64 {
            finite(p.is_finite())?;
            for x in [&mut p.x, &mut p.y, &mut p.z] {
                *x = foundation::math::flush_subnormal_f64_eps(*x, 1e-20);
            }
        }
        check(self.point_count <= 4)
    }
}
/// Tier-two callbacks run serially in canonical pair and patch order before packing.
pub trait PhysicsHooks3d {
    /// Tier 1, shared by discrete and continuous pair tests unless explicitly overridden.
    fn pair_filter(&self) -> &dyn PureParallelContactFilter {
        &AllowAllContactFilter
    }
    /// Select solid pairs for ordered callbacks. Parallel pair filtering is independent.
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::OptInShapes
    }
    /// Override material response or disable this solver contact for one tick.
    fn modify_solver_contacts(&self, _contact: &mut SolverContact3d) {}
    /// Serial geometry and response edits after the initial modification.
    fn ordered_pre_solve(&self, _contact: &mut SolverContact3d) {}
    /// Final impulses for patches requesting [`SolverContact3d::report_solved`], in canonical order.
    fn on_contact_solved(&self, _pair: ContactContext3d, _impulse: ContactImpulse3d) {}
    /// Ordered pre-solve notification after material validation, including disabled patches.
    fn pre_solve(&self, _contact: &SolverContact3d) {}
}
pub(super) fn accepts(h: &dyn PhysicsHooks3d, a: &ShapeDesc3d, b: &ShapeDesc3d) -> bool {
    a.enable_contact_hooks || b.enable_contact_hooks || h.hook_scope() == ContactHookScope::All
}
/// One-way solid side in shape-local coordinates. The blocking support plane
/// tolerates twice the solver's linear slop to keep compressed contacts supported.
#[derive(Clone, Copy, Debug)]
pub struct OneWaySurface3d {
    /// Nonzero outward direction, normalized at registration.
    pub normal: Vec3,
}
#[derive(Default, PartialEq)]
pub(super) struct Passage {
    // The fourth field is derived once at registration and binary restore. Replacing
    // geometry detaches the surface. Local offsets remain valid across rigid motion.
    pub surfaces: Vec<(ShapeId, BodyId, Vec3, f32)>,
    // A latch spans the whole compound, including transitions across triangles.
    pub(super) active: Vec<(ShapeId, BodyId, ShapeId)>,
    pub(super) requests: Vec<(ShapeId, BodyId, ShapeId)>,
    pub(super) latches: Vec<([ShapeId; 2], u64)>,
    #[cfg(feature = "articulation")]
    pub links: Vec<(ShapeId, ArticulationLinkId)>,
    #[cfg(feature = "articulation")]
    pub requested_links: Vec<(ShapeId, ArticulationLinkId)>,
}
// Continuous host edits retain the first pose of the tick. Teleports reset it.
pub(super) fn passage_start<P: WorldPos3>(
    mut sim: BodySim3d<P>,
    moves: &[BodyMoveRecord3d<P>],
) -> BodySim3d<P> {
    if let Ok(i) = moves.binary_search_by_key(&sim.id, |m| m.body_id)
        && !moves[i].teleported
    {
        sim.position = moves[i].prev_pose.p;
        sim.rotation = moves[i].prev_pose.q;
    }
    sim
}

impl Passage {
    pub fn bytes(&self) -> usize {
        let extra = 0;
        #[cfg(feature = "articulation")]
        let extra = extra
            + (self.links.len() + self.requested_links.len())
                * size_of::<(ShapeId, ArticulationLinkId)>();
        extra
            + self.latches.len() * size_of::<([ShapeId; 2], u64)>()
            + (self.active.len() + self.requests.len()) * size_of::<(ShapeId, BodyId, ShapeId)>()
            + self.surfaces.len() * size_of::<(ShapeId, BodyId, Vec3, f32)>()
    }
    pub fn remove_body(&mut self, id: BodyId) {
        self.active.retain(|x| x.1 != id);
        self.requests.retain(|x| x.1 != id);
    }
    pub fn copy_to(&self, d: &mut Self) {
        #[cfg(feature = "articulation")]
        {
            d.links.clone_from(&self.links);
            d.requested_links.clone_from(&self.requested_links);
        }
        d.requests.clone_from(&self.requests);
        d.latches.clone_from(&self.latches);
        d.active.clone_from(&self.active);
        d.surfaces.clone_from(&self.surfaces);
    }
    pub fn hash(&self, h: &mut CanonicalHasher) -> Res {
        #[cfg(feature = "articulation")]
        if !self.links.is_empty() || !self.requested_links.is_empty() {
            h.push_u64(u64::MAX);
            for list in [&self.links, &self.requested_links] {
                h.push_u64(list.len() as u64);
                for &(platform, link) in list {
                    h.push_u64(platform.raw());
                    link.hash(h);
                }
            }
        }
        h.push_u64(self.surfaces.len() as u64);
        for &(id, b, n, _) in &self.surfaces {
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
    #[cfg(feature = "articulation")]
    pub fn remove_tree(&mut self, id: ArticulationId) {
        self.links.retain(|x| x.1.0 != id);
        self.requested_links.retain(|x| x.1.0 != id);
    }
    pub fn detach(&mut self, id: ShapeId, _b: BodyId) {
        #[cfg(feature = "articulation")]
        {
            self.links.retain(|x| x.0 != id);
            self.requested_links.retain(|x| x.0 != id);
        }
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
    pub(super) fn suppresses<P: WorldPos3>(
        &self,
        s: &State<P>,
        surface: &ShapeSlot3d,
        other: &ShapeSlot3d,
    ) -> Res<bool> {
        if self.ignores(surface.id, other.owner) {
            return Ok(true);
        }
        self.starts_passage(s, surface, other)
    }
    fn starts_passage<P: WorldPos3>(
        &self,
        s: &State<P>,
        surface: &ShapeSlot3d,
        other: &ShapeSlot3d,
    ) -> Res<bool> {
        if self.surfaces.is_empty() {
            return Ok(false);
        }
        let t = s.sim(s.slot(surface.owner)?);
        let mover = s.sim(s.slot(other.owner)?);
        let p = fixture_origin(mover, other.data());
        let ground = LocalFrameCollider3d::new(t, surface.data(), p);
        let moving = LocalFrameCollider3d::new(mover, other.data(), p);
        Ok(self.behind_surface(
            surface.id,
            ground.surface,
            ground.plane(),
            moving.shape(other.data()),
            moving.pose,
            s.config.linear_slop,
        ) && self.behind_at_start(s, surface, other)?)
    }
    fn behind_at_start<P: WorldPos3>(
        &self,
        s: &State<P>,
        surface: &ShapeSlot3d,
        other: &ShapeSlot3d,
    ) -> Res<bool> {
        let a = passage_start(*s.sim(s.slot(surface.owner)?), &s.pending_moves);
        let b = passage_start(*s.sim(s.slot(other.owner)?), &s.pending_moves);
        let p = fixture_origin(&b, other.data());
        let ground = LocalFrameCollider3d::new(&a, surface.data(), p);
        let moving = LocalFrameCollider3d::new(&b, other.data(), p);
        Ok(self.behind_surface(
            surface.id,
            ground.surface,
            ground.plane(),
            moving.shape(other.data()),
            moving.pose,
            s.config.linear_slop,
        ))
    }
    pub(super) fn behind_surface(
        &self,
        id: ShapeId,
        tf: Transform3,
        plane: Option<HalfSpace3d>,
        mover: &Shape3d,
        tm: Transform3,
        slop: f32,
    ) -> bool {
        self.surfaces.iter().any(|&(s, _, local, floor)| {
            if s != id {
                return false;
            }
            let n = tf.q.rotate(local);
            // A relocated half-space already includes the cancelled translation
            // and offset. Preserve explicitly configured non-geometric directions.
            if let Some(h) = plane
                && n.dot(h.normal) >= 1. - 4. * f32::EPSILON
            {
                let gap = h.normal.dot(tm.p) - h.offset;
                return Self::below_floor(
                    gap - support_height(mover, tm.q.inv_rotate(-h.normal)),
                    0.,
                    slop,
                );
            }
            let bottom = n.dot(tm.p - tf.p) - support_height(mover, tm.q.inv_rotate(-n));
            Self::below_floor(bottom, floor, slop)
        })
    }
    fn below_floor(bottom: f32, floor: f32, slop: f32) -> bool {
        // A resting contact may already be compressed by the speculative solver.
        let tolerance = 2. * slop + 8. * f32::EPSILON * (1. + floor.abs() + bottom.abs());
        bottom < floor - tolerance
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
/// Support distance in shape space, including each core's spherical margin.
pub(super) fn support_height(shape: &Shape3d, n: Vec3) -> f32 {
    use geom::ConvexSupport3d;
    let core: &dyn ConvexSupport3d = match shape.baked() {
        Shape3d::Box(x) => x,
        Shape3d::Sphere(x) => x,
        Shape3d::Capsule(x) => x,
        Shape3d::TaperedCapsule(x) => x,
        Shape3d::Cylinder(x) => x,
        Shape3d::TaperedCylinder(x) => x,
        Shape3d::ConvexHull(x) => x.as_ref(),
        Shape3d::HalfSpace(p) => return p.normal.dot(n) * p.offset,
        Shape3d::TriMesh(m) => {
            return m
                .indices()
                .iter()
                .flatten()
                .fold(f32::NEG_INFINITY, |h, &i| {
                    max_f32(h, m.vertices()[i as usize].dot(n))
                });
        }
        Shape3d::HeightField(grid) => {
            let mut high = f32::NEG_INFINITY;
            for z in 0..grid.rows() - 1 {
                for x in 0..grid.cols() - 1 {
                    for t in 0..2 {
                        if let Some(vertices) = grid.triangle(x, z, t) {
                            for p in vertices {
                                high = max_f32(high, n.dot(p));
                            }
                        }
                    }
                }
            }
            return high;
        }
        Shape3d::Voxels(grid) => {
            if !grid.has_exposed_surface() {
                return f32::NEG_INFINITY;
            }
            let [nx, ny, nz] = grid.dims();
            let size = grid.voxel_size();
            let corner = Vec3::ZERO.max(n).dot(size);
            let mut high = f32::NEG_INFINITY;
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        if grid.is_solid(x, y, z) {
                            high = max_f32(
                                high,
                                n.dot(product(Vec3::new(x as f32, y as f32, z as f32), size))
                                    + corner,
                            );
                        }
                    }
                }
            }
            return high;
        }
        _ => return 0.,
    };
    core.support(n).dot(n) + core.radius()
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
        let anchor = contact_origin(ba, a.data(), bb, b.data());
        let x = LocalFrameCollider3d::new(ba, a.data(), anchor);
        let y = LocalFrameCollider3d::new(bb, b.data(), anchor);
        Ok(geom::overlap_shape_3d(
            x.shape(a.data()),
            x.pose,
            y.shape(b.data()),
            y.pose,
            self.config.simd_mode,
        ))
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Configure a solid static or kinematic instance. None restores two-sided contacts.
    /// Editing an enabled surface wakes overlapping sleeping bodies and articulations.
    pub fn set_one_way_surface(&mut self, id: ShapeId, surface: Option<OneWaySurface3d>) -> Res {
        let sh = self.s.shape(id)?;
        let b = sh.owner;
        let slot = self.s.editable(b)?;
        if let Some(s) = surface {
            check(slot.body_type() != BodyType::Dynamic && !sh.data().is_sensor)?;
            finite(s.normal.is_finite())?;
        }
        let n = surface.map(|s| s.normal.normalize_or_zero());
        check(n.is_none_or(|n| n.is_finite() && n != Vec3::ZERO))?;
        if self
            .s
            .passage
            .surfaces
            .iter()
            .find(|entry| entry.0 == id)
            .map(|entry| entry.2)
            == n
        {
            return Ok(());
        }
        self.broad.wakes.clear();
        if slot.set_index != SET_DISABLED {
            self.collect_shape_wakes(b, id)?;
        }
        if self.limits.is_some() {
            let mut plan = ::core::mem::take(&mut self.pools.plan);
            plan.clear();
            plan.body(&self.s, self.s.sim(slot))?;
            for &other in &self.broad.wakes.bodies {
                plan.wake(&self.s, self.s.slot(other)?)?;
            }
            if slot.set_index != SET_STATIC
                && let Some(list) = self.broad.supports.get(b.index as usize)
            {
                for &other in list {
                    plan.wake(&self.s, self.s.slot(other)?)?;
                }
            }
            let result = plan.check(self);
            self.pools.plan = plan;
            result?;
        }
        self.preflight_body(b)?;
        self.preflight_wakes()?;
        self.commit_wakes()?;
        if slot.set_index == SET_STATIC {
            self.reset_links(b);
            self.retire_contacts(b, Some(id));
        } else {
            self.invalidate(b, Some(id))?;
        }
        self.proxy(id, true)?;
        self.s.passage.detach(id, b);
        if let Some(n) = n {
            let plane = support_height(&self.s.shape(id)?.data().shape, n);
            self.s.passage.surfaces.push((id, b, n, plane));
            self.s.passage.surfaces.sort_unstable_by_key(|x| x.0);
        }
        Ok(())
    }
    /// Wake a body and ignore a supporting platform until its last shape separates.
    pub fn request_drop_through(&mut self, body: BodyId, platform: ShapeId) -> Res {
        self.s.shape(platform)?;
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
            #[cfg(feature = "articulation")]
            if a.generation & 1 == 0 || b.generation & 1 == 0 {
                if !self.s.trees.pair_overlaps(&self.s, [a, b])? {
                    self.s.passage.latches.remove(i);
                }
                continue;
            }
            if !self.s.overlaps(a, b)? {
                self.s.passage.latches.remove(i);
            }
        }
        #[cfg(feature = "articulation")]
        self.s.refresh_link_passage()?;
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
// A sensor only needs one overlapping primitive. Avoid allocating the
// temporary mesh aggregation buffers used for a deepest-patch query.
pub(super) fn sensor_overlap(
    a: &Shape3d,
    ta: Transform3,
    b: &Shape3d,
    tb: Transform3,
    mode: SimdMode,
) -> bool {
    if !a.is_concave() && !b.is_concave() {
        return geom::overlap_shape_3d(a, ta, b, tb, mode);
    }
    let (query, start, target, end) = if a.is_concave() {
        (b, tb, a, ta)
    } else {
        (a, ta, b, tb)
    };
    let mut overlap = false;
    geom::manifold::visit_contact_patches_3d(query, start, target, end, 0., mode, |_, _, _| {
        overlap = true
    });
    overlap
}

mod edits;
#[cfg(test)]
mod scope_tests;
#[derive(Default)]
pub(super) struct HookCache {
    pub(super) swept_sensors: Vec<(f32, SensorEvent, ccd::SensorLeg)>,
    edits: edits::Edits,
    report_solved_count: usize,
    solved: Vec<(ContactContext3d, ContactImpulse3d)>,
}
impl HookCache {
    pub(super) fn record(
        &mut self,
        shapes: [ShapeId; 2],
        bodies: [BodyId; 2],
        patch: usize,
        continuous: bool,
        impulse: ContactImpulse3d,
    ) {
        self.solved.push((
            ContactContext3d {
                a: (shapes[0], bodies[0]),
                b: (shapes[1], bodies[1]),
                normal: impulse.normal,
                patch,
                continuous,
            },
            impulse,
        ));
    }
    pub(super) fn reports_solved(&self) -> bool {
        self.report_solved_count != 0
    }
    pub(super) fn collect_solved(
        &mut self,
        c: &Contacts,
        offsets: &[usize],
        indices: &[Vec<u32>],
        pool: &[SolverContact3d],
    ) {
        if !self.reports_solved() || pool.is_empty() {
            return;
        }
        // Merged pair ranges exclude skipped sleepers and sensors. They follow
        // canonical block order across both full merges and persistent refresh.
        let pairs = offsets
            .windows(2)
            .zip(indices)
            .filter(|(_, slots)| !slots.is_empty())
            .flat_map(|(range, _)| &c.pairs[range[0]..range[1]]);
        for p in pairs.filter(|p| !p.shapes[0].is_null() && p.sensor.is_none()) {
            for (i, w) in c.warm(p).iter().enumerate() {
                // Use the post-weld patch ordinal. A veto or a hidden seam can remove
                // arbitrary patches between the original edit and this warm row.
                if !contacts::override_at(indices, pool, p.start + i)
                    .is_some_and(|e| e.report_solved && e.shapes == p.shapes)
                {
                    continue;
                }
                let impulse = w.impulse();
                if baryx_core::hooks::should_publish_solved_contact(
                    false,
                    p.touching,
                    impulse.load != 0.
                        || impulse.friction != Vec3::ZERO
                        || impulse.rolling != Vec3::ZERO
                        || impulse.twist != 0.,
                ) {
                    self.record(p.shapes, p.bodies, i, false, impulse);
                }
            }
        }
    }
    #[cfg(feature = "articulation")]
    pub(super) fn discard_failed(&mut self, trees: &Trees<impl WorldPos3>) {
        self.solved
            .retain(|(pair, _)| !trees.failed_pair([pair.a.1, pair.b.1]));
    }
    pub(super) fn publish_solved(
        &mut self,
        h: &dyn PhysicsHooks3d,
        quarantined: &[QuarantineEvent],
    ) {
        if !quarantined.is_empty() {
            self.solved.retain(|(pair, _)| {
                !quarantined
                    .iter()
                    .any(|e| e.body_id == pair.a.1 || e.body_id == pair.b.1)
            });
        }
        if self.solved.is_empty() {
            return;
        }
        self.solved
            .sort_unstable_by_key(|(c, _)| (c.a.0, c.b.0, c.continuous, c.patch));
        for &(pair, impulse) in &self.solved {
            h.on_contact_solved(pair, impulse);
        }
    }
    // Only confirmed discrete supports may hide an impact with hooks enabled.
    // Probing must neither invoke callbacks nor depend on CCD traversal order.
    pub(super) fn can_occlude(&self, shapes: [ShapeId; 2], patch: usize) -> bool {
        self.edits
            .get((shapes, patch))
            .is_some_and(|edit| edit.from_manifold && edit.solves() && edit.disabled_points == 0)
    }
    // A retained substep can revisit a triangle already solved in a discrete
    // patch. Reuse only that triangle's decision, never a neighboring material
    // or a different primitive from the same mesh.
    pub(super) fn mesh_sweep_patch(&self, witness: &SolverContact3d) -> Option<usize> {
        self.mesh_patch(
            witness.shapes,
            witness.subshapes[0],
            witness.subshape_materials,
        )
    }
    fn mesh_patch(
        &self,
        shapes: [ShapeId; 2],
        subshape: [u32; 2],
        materials: [u16; 2],
    ) -> Option<usize> {
        self.edits
            .from(Some((shapes, 0)))
            .take_while(|((pair, patch), _)| *pair == shapes && *patch < 8)
            .find_map(|((_, patch), edit)| {
                (edit.from_manifold
                    && edit.subshape_materials == materials
                    && edit.subshapes[..edit.point_count as usize].contains(&subshape))
                .then_some(*patch)
            })
    }
    pub(super) fn can_occlude_mesh_primitive(
        &self,
        shapes: [ShapeId; 2],
        subshape: [u32; 2],
        materials: [u16; 2],
    ) -> bool {
        self.mesh_patch(shapes, subshape, materials)
            .is_some_and(|patch| self.can_occlude(shapes, patch))
    }
    // Sweeps and link rows can be discovered after the ordered discrete pass.
    pub fn apply_immediate(
        &mut self,
        h: &dyn PhysicsHooks3d,
        edit: SolverContact3d,
        patch: usize,
        latch: u64,
    ) -> Res<SolverContact3d> {
        let count = self.edits.len();
        let result = self.apply(h, edit, patch, latch)?;
        if self.edits.len() != count {
            h.pre_solve(&result);
        }
        Ok(result)
    }
    pub fn clear(&mut self) {
        self.edits.clear();
        self.solved.clear();
        self.report_solved_count = 0;
        self.swept_sensors.clear();
    }
    pub fn commit(&self, passage: &mut Passage) {
        for (_, edit) in self.edits.from(None) {
            passage.set(edit.shapes, edit.latch_state);
        }
    }
    pub fn notify(&self, h: &dyn PhysicsHooks3d) {
        for (_, edit) in self.edits.from(None) {
            h.pre_solve(edit);
        }
    }
    fn order(
        &mut self,
        h: &dyn PhysicsHooks3d,
        key: ([ShapeId; 2], usize),
        edit: &mut SolverContact3d,
    ) -> Res {
        edit.run_tier(|c| h.ordered_pre_solve(c))?;
        edit.mode = edit.mode.normalize(edit.enabled);
        self.report_solved_count += usize::from(edit.report_solved);
        self.edits.push(key, *edit);
        Ok(())
    }
    pub fn apply(
        &mut self,
        h: &dyn PhysicsHooks3d,
        mut edit: SolverContact3d,
        patch: usize,
        value: u64,
    ) -> Res<SolverContact3d> {
        let key = (edit.shapes, patch);
        match self.edits.get(key) {
            Some(previous) => {
                // The same decision can be reused for a later sweep or articulation substep.
                let mut cached = *previous;
                if !cached.normal_edited {
                    cached.normal = edit.normal.flush_subnormal();
                }
                if cached.gap_edits == 0 {
                    cached.separation = flush_subnormal_f32(edit.separation);
                }
                for i in 0..4 {
                    if cached.gap_edits & (1 << i) == 0 {
                        cached.separations[i] = flush_subnormal_f32(edit.separations[i]);
                    }
                }
                // A swept witness never inherits a discrete patch's point mask,
                // even if both happen to have one point and identical subshape IDs.
                if cached.from_manifold != edit.from_manifold
                    || cached.point_count != edit.point_count
                    || cached.subshapes != edit.subshapes
                {
                    cached.disabled_points = 0;
                }
                cached.subshapes = edit.subshapes;
                cached.positions = edit.positions;
                cached.point_count = edit.point_count;
                Ok(cached)
            }
            None => {
                edit.latch_state = value;
                edit.run_tier(|c| h.modify_solver_contacts(c))?;
                self.order(h, key, &mut edit)?;
                Ok(edit)
            }
        }
    }
}
mod discrete;
#[cfg(test)]
mod passage_tests;
pub(super) use discrete::{latch_passages, modify, order_and_pack};

#[test]
fn cached_mask_and_subshapes_are_patch_local() {
    struct Disable;
    impl PhysicsHooks3d for Disable {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.disabled_points = 1;
        }
    }
    let mut w = World3d::new();
    let [a, b] = [Vec3::ZERO, Vec3::Y].map(|p| {
        let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
        )
        .unwrap()
    });
    let mut cache = HookCache::default();
    let mut c = SolverContact3d::from_slots(
        w.s.shape(a).unwrap(),
        w.s.shape(b).unwrap(),
        Vec3::Y,
        0.,
        [0; 2],
        &[],
        w.combiners,
    )
    .unwrap();
    let sweep = c;
    c.point_count = 2;
    c.subshapes[1] = [7, 8];
    cache.apply(&Disable, c, 0, 0).unwrap();
    let mut m = Manifold3d {
        point_count: 1,
        ..Default::default()
    };
    m.points[1].subshape_a = 123;
    c.geometry(&m, DVec3::ZERO);
    let out = cache.apply(&Disable, c, 0, 0).unwrap();
    assert!(out.solves());
    assert_eq!(out.subshapes[1], [0, 0]);
    cache.clear();
    assert!(!cache.apply(&Disable, c, 0, 0).unwrap().solves());
    assert!(cache.apply(&Disable, sweep, 0, 0).unwrap().solves());
    assert_eq!(cache.mesh_sweep_patch(&sweep), Some(0));
    let mut other = sweep;
    other.subshapes[0] = [0, 1];
    assert_eq!(cache.mesh_sweep_patch(&other), None);
    other.subshapes[0] = [0, 0];
    other.subshape_materials = [0, 2];
    assert_eq!(cache.mesh_sweep_patch(&other), None);
}
#[test]
fn terrain_floor_follows_edits() {
    for voxels in [false, true] {
        let mut w = World3d::new();
        let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let shape = if voxels {
            Shape3d::Voxels(
                VoxelGrid3d::try_new([1, 2, 1], Vec3::ONE, alloc::vec![1], None)
                    .unwrap()
                    .into(),
            )
        } else {
            Shape3d::HeightField(
                HeightField3d::try_new(2, 2, Vec3::ONE, alloc::vec![0.;4], None, None)
                    .unwrap()
                    .into(),
            )
        };
        let sh = w.attach_shape(b, ShapeDesc3d::new(shape)).unwrap();
        w.set_one_way_surface(sh, Some(OneWaySurface3d { normal: Vec3::Y }))
            .unwrap();
        if voxels {
            w.modify_voxel_cells(sh, &[([0, 1, 0], true)]).unwrap();
        } else {
            w.modify_heightfield_samples(sh, 0, 0, 2, 2, &[2.; 4])
                .unwrap();
        }
        assert_eq!(w.s.passage.surfaces[0].3, 2.);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut other = World3d::new();
        other.decode_binary_state(&bytes).unwrap();
        assert_eq!(other.s.passage.surfaces, w.s.passage.surfaces);
        let mut back = Vec::new();
        other.encode_binary_state(&mut back).unwrap();
        assert_eq!(back, bytes);
        if voxels {
            w.modify_voxel_cells(sh, &[([0, 1, 0], false)]).unwrap();
        } else {
            w.modify_heightfield_samples(sh, 0, 0, 2, 2, &[1.; 4])
                .unwrap();
        }
        assert_eq!(w.s.passage.surfaces[0].3, 1.);
        bytes.clear();
        w.encode_binary_state(&mut bytes).unwrap();
        other.decode_binary_state(&bytes).unwrap();
        back.clear();
        other.encode_binary_state(&mut back).unwrap();
        assert_eq!(back, bytes);
    }
}

#[cfg(test)]
pub(super) fn seam_scene() -> (World3d, ShapeId, ShapeId, BodyId, ShapeId) {
    let mut w = World3d::new();
    let [left, right] = [-1., 1.].map(|x| {
        let id = w
            .create_body(BodyDesc3d::static_at(Vec3::new(x, -0.5, 0.)))
            .unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(1., 0.5, 1.)).unwrap(),
            )),
        )
        .unwrap()
    });
    let mut d = BodyDesc3d::dynamic_at(Vec3::new(-0.1, 0.45, 0.));
    d.enhanced_internal_edge_removal = true;
    let id = w.create_body(d).unwrap();
    let ball = w
        .attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    (w, left, right, id, ball)
}

#[test]
fn ignored_face_cannot_weld_away_solid_neighbor() {
    struct Ignore(ShapeId, ::core::cell::RefCell<Vec<[ShapeId; 2]>>);
    impl PhysicsHooks3d for Ignore {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            self.1.borrow_mut().push(c.shapes);
            if c.shapes.contains(&self.0) {
                c.mode = ContactResponseMode::Ignore;
            }
        }
    }
    let (mut w, left, right, _, ball) = seam_scene();
    let hook = Ignore(left, Default::default());
    w.step_with_hooks(1. / 64., &InlineScheduler, &hook)
        .unwrap();
    assert_eq!(w.manifold_count(left, ball), 0);
    assert_eq!(w.manifold_count(right, ball), 1);
    assert_eq!(*hook.1.borrow(), [[left, ball], [right, ball]]);
}

#[test]
fn back_side_first_touch_cannot_weld_away_solid_neighbor() {
    let (mut w, left, right, id, ball) = seam_scene();
    w.set_one_way_surface(left, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    w.step(1. / 64.).unwrap();
    assert!(w.s.passage.ignores(left, id));
    assert!(
        w.s.contacts
            .pairs
            .iter()
            .any(|p| p.shapes.contains(&right) && p.shapes.contains(&ball) && p.count > 0)
    );
}

impl<P: WorldPos3> State<P> {
    pub(super) fn count_hooked_shapes(&self) -> u32 {
        let count = (0..self.shapes.len())
            .filter_map(|i| self.shapes.get(i))
            .filter(|s| !s.id.is_null() && s.desc.as_ref().is_some_and(|d| d.enable_contact_hooks))
            .count() as u32;
        #[cfg(feature = "articulation")]
        let count = count + self.trees.count_hooked_shapes();
        count
    }
    pub(super) fn effective_hooks<'a>(
        &self,
        hooks: Option<&'a dyn PhysicsHooks3d>,
    ) -> Option<&'a dyn PhysicsHooks3d> {
        hooks.filter(|h| self.hooked_shape_count != 0 || h.hook_scope() == ContactHookScope::All)
    }
}

#[cfg(test)]
#[test]
fn compound_invalid_contact_edit_prioritizes_nonfinite() {
    let d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()));
    let mut contact = SolverContact3d::from_descriptors(
        [ShapeId::NULL; 2],
        [BodyId::NULL; 2],
        [&d, &d],
        [1.; 2],
        Vec3::X,
        0.,
        [0; 2],
        &[],
        Default::default(),
    )
    .unwrap();
    contact.friction = -1.;
    contact.restitution = f32::NAN;
    assert_eq!(contact.validate(), Err(PhysicsError::NonFinite));
}
