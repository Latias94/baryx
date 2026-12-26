use crate::state::{
    ActiveContacts, CharacterContact, CharacterContactListener, GroundState, LedgeHit,
    LedgeProbeSettings, Position, Result, Runtime, Surface, Tuning, UpdateSettings, Vector, check,
    finite,
};
use alloc::vec::Vec;
use baryx_core::solver_sets::BodyType;
use baryx_foundation::{
    error::PhysicsError,
    id::BodyId,
    math::{abs_f32, max_f32, min_f32, min_f64, sqrt_f32},
};

#[cfg(all(test, feature = "2d"))]
mod tests;

const DEPART_DEADBAND: f32 = 1.0e-4;
const GROUND_AVG_MIN_COS: f32 = 0.087_155_74; // cos(85 deg)
const PRIO_DYNAMIC: u8 = 0;
const PRIO_KINEMATIC: u8 = 1;
const PRIO_STATIC: u8 = 2;
// Tuning fractions are calibrated at 60 Hz, independent of sweep count.
const REFERENCE_HZ: f32 = 60.;
const PENETRATION_PUSH_RATE: f32 = 0.2 * REFERENCE_HZ;

pub(crate) type ContactKey = (bool, u64, u64, u64, u32);

#[derive(Clone, Copy)]
pub(crate) struct Hit<V, P> {
    pub(crate) contact: CharacterContact<V, P>,
    pub(crate) fraction: f32,
    pub(crate) status: CastStatus,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CastStatus {
    Hit,
    InitialOverlap,
    Separating,
    ZeroMotion,
    IterationCap,
}

macro_rules! cast_status {
    ($status:ty) => {
        impl From<$status> for CastStatus {
            fn from(status: $status) -> Self {
                match status {
                    <$status>::Hit => Self::Hit,
                    <$status>::InitialOverlap => Self::InitialOverlap,
                    <$status>::Separating => Self::Separating,
                    <$status>::ZeroMotion => Self::ZeroMotion,
                    <$status>::IterationCap => Self::IterationCap,
                }
            }
        }
    };
}

#[cfg(feature = "2d")]
cast_status!(baryx_2d::ShapeCastStatus2d);
#[cfg(feature = "3d")]
cast_status!(baryx_3d::ShapeCastStatus);

impl<V: Vector, P: Copy> Hit<V, P> {
    pub(crate) fn normal(self) -> V {
        if self.contact.normal.dot(self.contact.surface_normal) >= 0.99999 {
            self.contact.surface_normal
        } else {
            self.contact.normal
        }
    }

    fn confirmed(self) -> bool {
        self.status != CastStatus::IterationCap
    }

    pub(crate) fn key(self) -> ContactKey {
        (
            self.contact.peer.is_some(),
            self.contact.body.raw(),
            self.contact.shape.raw(),
            self.contact.peer.unwrap_or(0),
            self.contact.subshape,
        )
    }

    fn same_owner(self, other: Self) -> bool {
        match (self.contact.peer, other.contact.peer) {
            (Some(a), Some(b)) => a == b,
            (None, None) => self.contact.body == other.contact.body,
            _ => false,
        }
    }
}

pub(crate) trait Rotation<V>: Copy + PartialEq {
    const IDENTITY: Self;
    fn compose(self, rhs: Self) -> Self;
    fn inverse(self) -> Self;
    fn apply(self, vector: V) -> V;
    fn interpolate(self, fraction: f32) -> Self;
}

#[derive(Clone, Copy)]
pub(crate) struct StepMotion<V, P, R> {
    origin: P,
    translation: V,
    pub(crate) rotation: R,
}

impl<V: Vector, P: Position<V>, R: Rotation<V>> StepMotion<V, P, R> {
    pub(crate) fn new(start: P, end: P, start_rotation: R, end_rotation: R) -> Self {
        Self {
            origin: start,
            translation: end.difference(start),
            rotation: if start_rotation == end_rotation {
                R::IDENTITY
            } else {
                end_rotation.compose(start_rotation.inverse())
            },
        }
    }

    fn rotation_at(self, fraction: f32) -> R {
        if fraction == 1. {
            self.rotation
        } else if fraction == 0. || self.rotation == R::IDENTITY {
            R::IDENTITY
        } else {
            self.rotation.interpolate(fraction)
        }
    }

    pub(crate) fn displacement(self, point: P, fraction: f32) -> V {
        let arm = point.difference(self.origin);
        let rotated = self.rotation_at(fraction).apply(arm);
        self.translation * fraction + (rotated - arm)
    }

    pub(crate) fn rewind(self, point: P, fraction: f32) -> P {
        let translation = self.translation * fraction;
        let arm = point.difference(self.origin) - translation;
        let rotated = self.rotation_at(fraction).inverse().apply(arm);
        point.shifted((rotated - arm) - translation)
    }

    fn rewind_delta(self, point: P, delta: V, elapsed: f32) -> V {
        let from = self.rotation_at(elapsed).inverse();
        let to = self.rotation.inverse();
        let relative = delta - self.translation * (1. - elapsed);
        if from == to {
            to.apply(relative)
        } else {
            let arm = point.difference(self.origin) - self.translation * elapsed;
            to.apply(relative) + (to.apply(arm) - from.apply(arm))
        }
    }

    fn advance_contact(
        self,
        mut contact: CharacterContact<V, P>,
        fraction: f32,
    ) -> CharacterContact<V, P> {
        let rotation = self.rotation_at(fraction);
        contact.position = contact
            .position
            .shifted(self.displacement(contact.position, fraction));
        contact.normal = rotation.apply(contact.normal);
        contact.surface_normal = rotation.apply(contact.surface_normal);
        contact
    }
}

pub(crate) trait SceneVelocity<V: Vector, P: Position<V>> {
    fn predicted_contact_velocity(
        &self,
        contact: CharacterContact<V, P>,
        dt: f32,
    ) -> Result<Option<V>>;
    fn contact_velocity(&self, contact: CharacterContact<V, P>) -> Option<V>;
    fn conveyor_velocity(&self, contact: CharacterContact<V, P>) -> V;
    fn body_motion_state(&self, _body: BodyId, _dt: Option<f32>) -> Option<(P, V, V::Angular)> {
        None
    }
    fn adjusted_origin(&self, _body: BodyId, origin: P) -> P {
        origin
    }
    fn point_velocity_from_body(_origin: P, _point: P, linear: V, _angular: V::Angular) -> V {
        linear
    }
}

pub(crate) trait Scene<V: Vector, P: Position<V>>: SceneVelocity<V, P> {
    type Rotation: Rotation<V>;

    fn rotation(&self) -> Self::Rotation;
    fn foot_offset(&self, up: V) -> f32;
    fn shape_mid_up(&self, up: V) -> f32;
    fn shape_radius(&self) -> f32;
    /// World-relative offset of the active collision shape's geometric center from `position`
    /// (including rotated `shape_offset` and any non-zero shape-local center).
    fn shape_center(&self) -> V {
        V::ZERO
    }
    fn contacts_at(
        &mut self,
        position: P,
        rotation: Self::Rotation,
        margin: f32,
        movement_hint: Option<V>,
        out: &mut Vec<Hit<V, P>>,
    ) -> Result;
    fn contacts(
        &mut self,
        position: P,
        margin: f32,
        movement_hint: Option<V>,
        out: &mut Vec<Hit<V, P>>,
    ) -> Result {
        self.contacts_at(position, self.rotation(), margin, movement_hint, out)
    }
    /// Queries dynamic solid candidates within widened `margin` for fast-oncomer knockback sweeps.
    fn dynamic_candidates(
        &mut self,
        _position: P,
        _margin: f32,
        out: &mut Vec<Hit<V, P>>,
    ) -> Result {
        out.clear();
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn cast(
        &mut self,
        position: P,
        rotation: Self::Rotation,
        delta: V,
        extra_radius: f32,
        support: Option<CharacterContact<V, P>>,
        dt: Option<f32>,
        listener: &mut impl CharacterContactListener<V, P>,
        accept: impl FnMut(Hit<V, P>) -> bool,
    ) -> Result<Option<Hit<V, P>>>;
    fn step_motion(
        &self,
        body: BodyId,
        dt: f32,
    ) -> Result<Option<StepMotion<V, P, Self::Rotation>>>;
    fn follow_rotation(
        &mut self,
        cfg: Tuning<V>,
        position: P,
        body: BodyId,
        rotation: Self::Rotation,
    ) -> Result;
    fn body_type(&self, body: BodyId) -> Option<BodyType>;
    fn is_body_awake(&self, body: BodyId) -> Option<bool>;
    fn inverse_mass(&self, body: BodyId, point: P, direction: V) -> Option<f32>;
    fn step_motion_from_velocities(
        origin: P,
        linear: V,
        _angular: V::Angular,
        dt: f32,
    ) -> StepMotion<V, P, Self::Rotation> {
        StepMotion::new(
            origin,
            origin.shifted(linear * dt),
            Self::Rotation::IDENTITY,
            Self::Rotation::IDENTITY,
        )
    }
    fn directional_extent(&self, _direction: V) -> f32 {
        self.shape_radius()
    }
    fn shape_horiz_extent(&self, _up: V) -> f32 {
        self.shape_radius()
    }
    /// Sweeps a small `0.01 m` probe sphere/circle from `origin` along `delta` (upward or downward).
    fn probe_sphere(&mut self, _origin: P, _delta: V) -> Result<Option<Hit<V, P>>> {
        Ok(None)
    }
    fn track_passages(&mut self, _position: P, _travel: Option<(P, f32)>) -> Result {
        Ok(())
    }
    fn grazes_support(
        &self,
        _hit: Hit<V, P>,
        _support: CharacterContact<V, P>,
        _displacement: V,
    ) -> bool {
        false
    }
}

#[derive(Clone, Copy)]
struct Constraint<V> {
    normal: V,
    offset: f32,
    priority: u8,
}

struct Constraints<V: Vector> {
    entries: Vec<Constraint<V>>,
    planes: Vec<V::Plane>,
}

impl<V: Vector> Default for Constraints<V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            planes: Vec::new(),
        }
    }
}

impl<V: Vector> Constraints<V> {
    fn clear(&mut self) {
        self.entries.clear();
        self.planes.clear();
    }

    fn add(
        &mut self,
        normal: V,
        minimum: f32,
        priority: u8,
        limit: usize,
        current_vel: Option<V>,
    ) -> bool {
        if normal == V::ZERO || !normal.finite() || !minimum.is_finite() {
            return false;
        }
        // Tight normal dedup (~0.00018 deg) avoids the 140x gap against blocking()'s 1e-5 threshold.
        if let Some(index) = self
            .entries
            .iter()
            .position(|old| (old.normal - normal).length_squared() <= 1e-11)
        {
            let old = self.entries[index];
            let stricter_for_vel = current_vel.is_some_and(|vel| normal.dot(vel) < minimum - 1e-6);
            if old.offset >= minimum && !stricter_for_vel {
                return false;
            }
            let next_offset = max_f32(old.offset, minimum);
            let next_priority = old.priority.max(priority);
            self.entries[index] = Constraint {
                normal,
                offset: next_offset,
                priority: next_priority,
            };
            self.planes[index] = V::plane(normal, next_offset);
            return true;
        }
        if self.entries.len() < limit {
            self.entries.push(Constraint {
                normal,
                offset: minimum,
                priority,
            });
            self.planes.push(V::plane(normal, minimum));
            return true;
        }
        // Capacity full: evict the most-slack inactive constraint relative to current_vel if any.
        if let Some(vel) = current_vel {
            let mut best_slot = None;
            let mut best_slack = 1e-4_f32;
            for (index, entry) in self.entries.iter().enumerate() {
                let slack = entry.normal.dot(vel) - entry.offset;
                if slack > best_slack {
                    best_slack = slack;
                    best_slot = Some(index);
                }
            }
            if let Some(slot) = best_slot {
                self.entries[slot] = Constraint {
                    normal,
                    offset: minimum,
                    priority,
                };
                self.planes[slot] = V::plane(normal, minimum);
                return true;
            }
        }
        false
    }

    fn solve(&self, wish: V) -> V {
        if self.planes.is_empty() {
            return wish.clean();
        }
        // Reject directly opposing infeasible constraint pairs (e.g. closing corridor crush)
        // before `V::solve` can blow up on a near-parallel wedge intersection (P0-2).
        for i in 0..self.entries.len() {
            for j in (i + 1)..self.entries.len() {
                if self.entries[i].normal.dot(self.entries[j].normal) < -0.95
                    && self.entries[i].offset + self.entries[j].offset > 1e-4
                {
                    return self.solve_infeasible_fallback(wish);
                }
            }
        }
        let exact = V::solve(&self.planes, wish);
        // Near a cone apex the exact solution can round to a tiny infeasible vector.
        if exact.length_squared() <= 1e-12 * wish.length_squared()
            && self.entries.iter().all(|p| p.offset <= 0.)
        {
            return V::ZERO;
        }
        if exact.finite() && self.is_feasible(exact, wish) {
            return exact.clean();
        }
        self.solve_infeasible_fallback(wish)
    }

    fn is_feasible(&self, velocity: V, wish: V) -> bool {
        let wish_len = wish.length();
        let mut max_offset = 0.0_f32;
        for c in &self.entries {
            let a = c.offset.abs();
            if a > max_offset {
                max_offset = a;
            }
        }
        let bound = max_f32(wish_len, max_offset) * 8.0 + 16.0;
        let speed = velocity.length();
        if speed > bound {
            return false;
        }
        self.entries
            .iter()
            .all(|c| c.normal.dot(velocity) >= c.offset - 1e-5 * speed)
    }

    fn solve_infeasible_fallback(&self, wish: V) -> V {
        let count = self.entries.len().min(16);
        if count == 0 {
            return wish.clean();
        }
        let mut local = [Constraint {
            normal: V::ZERO,
            offset: 0.,
            priority: 0,
        }; 16];
        for (dst, &src) in local[..count].iter_mut().zip(&self.entries[..count]) {
            *dst = src;
        }
        // Neutralize conflicting opposing equal-priority planes (e.g., two closing pistons or
        // opposing static slab faces) so Gauss-Seidel converges to their midpoint instead of ping-ponging.
        for i in 0..count {
            for j in (i + 1)..count {
                if local[i].priority == local[j].priority
                    && local[i].normal.dot(local[j].normal) < -0.95
                {
                    let sum = local[i].offset + local[j].offset;
                    if sum > 0. {
                        let half = sum * 0.5;
                        local[i].offset -= half;
                        local[j].offset -= half;
                    }
                }
            }
        }
        // Sort ascending by priority so higher tiers (Static > Kinematic > Dynamic) run last and win.
        for i in 1..count {
            let item = local[i];
            let mut j = i;
            while j > 0 && local[j - 1].priority > item.priority {
                local[j] = local[j - 1];
                j -= 1;
            }
            local[j] = item;
        }
        let mut v = wish;
        // Opposing planes converge arbitrarily slowly along the wedge bisector.
        // Remove only inward travel, preserving the free tangent of a crushed corridor.
        for (i, a) in local[..count].iter().enumerate() {
            for b in &local[i + 1..count] {
                if a.normal.dot(b.normal) < -0.95 {
                    let sum = a.normal + b.normal;
                    if sum.length_squared() < 1e-8 {
                        continue;
                    }
                    let axis = sum.unit();
                    v = v - axis * min_f32(v.dot(axis), 0.);
                }
            }
        }
        for _ in 0..16 {
            let last_v = v;
            let mut changed = false;
            for c in &local[..count] {
                let deficit = c.offset - c.normal.dot(v);
                if deficit > 0. {
                    v = (v + c.normal * deficit).clean();
                    changed = true;
                }
            }
            if v.dot(last_v) < 0. {
                return V::ZERO;
            }
            if !changed {
                break;
            }
        }
        if v.finite() { v.clean() } else { V::ZERO }
    }
}

#[derive(Clone, Copy)]
struct Impact<V, P> {
    hit: Hit<V, P>,
    velocity: V,
    order: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Push<V, P> {
    pub(crate) body: BodyId,
    pub(crate) point: P,
    pub(crate) impulse: V,
}

pub(crate) struct Scratch<V: Vector, P> {
    hits: Vec<Hit<V, P>>,
    pub(crate) reduced: Vec<Hit<V, P>>,
    carrier_hits: Vec<Hit<V, P>>,
    dynamic_hits: Vec<Hit<V, P>>,
    edge_overrides: Vec<Option<(V, V)>>,
    knocked_bodies: Vec<BodyId>,
    ignored_contacts: Vec<ContactKey>,
    constraints: Constraints<V>,
    steep_constraints: Vec<Steep<V>>,
    uphill: Constraints<V>,
    vgroove_constraints: Constraints<V>,
    impacts: Vec<Impact<V, P>>,
    push_candidates: Vec<(f32, Push<V, P>)>,
    temp_active: ActiveContacts<V, P>,
    pub(crate) pushes: Vec<Push<V, P>>,
}

impl<V: Vector, P> Default for Scratch<V, P> {
    fn default() -> Self {
        Self {
            hits: Vec::new(),
            reduced: Vec::new(),
            carrier_hits: Vec::new(),
            dynamic_hits: Vec::new(),
            edge_overrides: Vec::new(),
            knocked_bodies: Vec::new(),
            ignored_contacts: Vec::new(),
            constraints: Constraints::default(),
            steep_constraints: Vec::new(),
            uphill: Constraints::default(),
            vgroove_constraints: Constraints::default(),
            impacts: Vec::new(),
            push_candidates: Vec::new(),
            temp_active: ActiveContacts::new(),
            pushes: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct Carrier<V, P, R> {
    surface: Surface,
    motion: StepMotion<V, P, R>,
    phys_velocity: V,
    total_velocity: V,
    follow_rotation: R,
}

#[derive(Clone, Copy)]
struct Travel<V, P, R> {
    wish: V,
    carrier: Option<Carrier<V, P, R>>,
    support: Option<CharacterContact<V, P>>,
    dt: f32,
}

fn contact_priority<V: Vector, P: Position<V>>(
    scene: &impl Scene<V, P>,
    contact: CharacterContact<V, P>,
) -> u8 {
    if contact.peer.is_some() {
        return PRIO_DYNAMIC;
    }
    match scene.body_type(contact.body) {
        Some(BodyType::Static) => PRIO_STATIC,
        Some(BodyType::Kinematic) => PRIO_KINEMATIC,
        _ => PRIO_DYNAMIC,
    }
}

struct AdjustedVelocity<V: Vector, P> {
    point_velocity: V,
    adjusted_linear: V,
    adjusted_angular: V::Angular,
    delta_linear: V,
    angular_adjusted: bool,
    body_origin: Option<P>,
}

fn adjusted_contact_velocity_view<V: Vector, P: Position<V>, S: SceneVelocity<V, P>>(
    scene: &S,
    listener: &mut impl CharacterContactListener<V, P>,
    mut contact: CharacterContact<V, P>,
    base_vel: V,
    dt: Option<f32>,
) -> Result<AdjustedVelocity<V, P>> {
    contact.velocity = base_vel;
    let (body_origin, raw_lin, raw_ang) = if contact.peer.is_none() {
        match scene.body_motion_state(contact.body, dt) {
            Some((origin, lin, ang)) => (Some(origin), lin, ang),
            None => (None, base_vel, V::Angular::default()),
        }
    } else {
        (None, base_vel, V::Angular::default())
    };
    let mut lin = raw_lin;
    let mut ang = raw_ang;
    listener.on_adjust_body_velocity(&contact, &mut lin, &mut ang);
    finite(lin.finite() && V::angular_is_finite(ang))?;
    let delta_ang = V::angular_sub(ang, raw_ang);
    let angular_adjusted = !V::angular_is_zero(delta_ang);
    let body_origin = if angular_adjusted && !V::angular_is_zero(ang) {
        body_origin.map(|p| scene.adjusted_origin(contact.body, p))
    } else {
        body_origin
    };
    let delta_lin = (lin - raw_lin).clean();
    let was_adjusted = angular_adjusted || lin != raw_lin;
    let point_velocity = if !was_adjusted {
        base_vel
    } else if angular_adjusted && let Some(origin) = body_origin {
        let shape_conv = scene.conveyor_velocity(contact);
        (S::point_velocity_from_body(origin, contact.position, lin, ang) + shape_conv).clean()
    } else {
        (base_vel + delta_lin).clean()
    };
    finite(point_velocity.finite())?;
    Ok(AdjustedVelocity {
        point_velocity,
        adjusted_linear: lin.clean(),
        adjusted_angular: ang,
        delta_linear: delta_lin,
        angular_adjusted,
        body_origin,
    })
}

fn adjusted_contact_velocity<V: Vector, P: Position<V>, S: Scene<V, P>>(
    scene: &S,
    listener: &mut impl CharacterContactListener<V, P>,
    contact: CharacterContact<V, P>,
    base_vel: V,
    dt: Option<f32>,
) -> Result<AdjustedVelocity<V, P>> {
    adjusted_contact_velocity_view(scene, listener, contact, base_vel, dt)
}

fn evaluate_contact<V: Vector, P: Position<V>, S: Scene<V, P>>(
    scene: &S,
    listener: &mut impl CharacterContactListener<V, P>,
    mut hit: Hit<V, P>,
    dt: Option<f32>,
) -> Result<Option<Hit<V, P>>> {
    let base_vel = point_velocity(scene, hit.contact, dt)?;
    let adjusted = adjusted_contact_velocity(scene, listener, hit.contact, base_vel, dt)?;
    hit.contact.velocity = adjusted.point_velocity;
    if !listener.validate(&hit.contact) {
        return Ok(None);
    }
    if hit.contact.is_sensor {
        hit.contact.can_push_character = false;
        hit.contact.can_receive_impulses = false;
    } else {
        let settings = listener.contact_settings(&hit.contact);
        hit.contact.can_push_character = settings.can_push_character;
        hit.contact.can_receive_impulses = settings.can_receive_impulses;
    }
    Ok(Some(hit))
}

/// Evaluates velocity adjustment, `validate`, and `contact_settings` on a sweep candidate BEFORE
/// accepting it so sweep queries stay 100% consistent with contact gathers.
pub(crate) fn evaluate_sweep_hit<V: Vector, P: Position<V>, S: SceneVelocity<V, P>>(
    scene: &S,
    listener: &mut impl CharacterContactListener<V, P>,
    hit: &mut Hit<V, P>,
    dt: Option<f32>,
) -> Result<bool> {
    if hit.contact.is_sensor {
        hit.contact.can_push_character = false;
        hit.contact.can_receive_impulses = false;
        return Ok(false);
    }
    let base_vel = point_velocity_view(scene, hit.contact, dt)?;
    let adjusted = adjusted_contact_velocity_view(scene, listener, hit.contact, base_vel, dt)?;
    hit.contact.velocity = adjusted.point_velocity;
    if !listener.validate(&hit.contact) {
        return Ok(false);
    }
    let settings = listener.contact_settings(&hit.contact);
    hit.contact.can_push_character = settings.can_push_character;
    hit.contact.can_receive_impulses = settings.can_receive_impulses;
    Ok(settings.can_push_character)
}

fn sort_hits_canonical<V: Vector, P: Position<V>>(hits: &mut [Hit<V, P>]) {
    hits.sort_unstable_by(|a, b| {
        a.contact
            .is_sensor
            .cmp(&b.contact.is_sensor)
            .then_with(|| a.contact.separation.total_cmp(&b.contact.separation))
            .then_with(|| a.contact.identity_key().cmp(&b.contact.identity_key()))
            .then_with(|| a.contact.position.total_cmp_coords(b.contact.position))
            .then_with(|| a.contact.normal.total_cmp_coords(b.contact.normal))
            .then_with(|| {
                a.contact
                    .surface_normal
                    .total_cmp_coords(b.contact.surface_normal)
            })
    });
}

/// Jolt-style enhanced internal edge removal across multi-triangle mesh and coplanar slab seams.
/// Operates in-place without steady-state heap allocations using a deterministic two-pass read/apply sweep.
fn filter_enhanced_internal_edges<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    contact_radius: f32,
    movement_hint: Option<V>,
    hits: &mut [Hit<V, P>],
    overrides: &mut Vec<Option<(V, V)>>,
) {
    const FACE_ALIGN_COS: f32 = 0.99985;
    let len = hits.len();
    if len < 2 {
        return;
    }
    sort_hits_canonical(hits);

    let plane_tol = max_f32(1.0e-3, cfg.tolerance * 2.0);
    let band_tol = cfg.band() + cfg.tolerance;
    let r = max_f32(contact_radius, 0.05);
    let r_inner = max_f32(r - cfg.tolerance, 0.0);
    let r_outer = r + band_tol;
    let chord = sqrt_f32(max_f32(r_outer * r_outer - r_inner * r_inner, 0.0));
    let max_face_seam_dist = min_f32(
        max_f32(chord * 1.05, cfg.band() * 2.0),
        max_f32(r * 0.5, 0.08),
    );
    let max_face_seam_dist_sq = max_face_seam_dist * max_face_seam_dist;
    let max_pass2_dist = max_f32(cfg.band() * 2.0, 0.04);
    let max_pass2_dist_sq = max_pass2_dist * max_pass2_dist;

    overrides.clear();
    overrides.resize(len, None);
    let hint_len = movement_hint.map_or(0.0, Vector::length);

    for i in 0..len {
        let edge = hits[i];
        if !edge.confirmed()
            || edge.contact.is_sensor
            || !edge.contact.can_push_character
            || edge.contact.peer.is_some()
            || edge.contact.separation > band_tol
        {
            continue;
        }
        let edge_n = edge.contact.normal;
        let edge_sn = edge.contact.surface_normal;
        if edge_n.dot(edge_sn) >= FACE_ALIGN_COS {
            continue;
        }
        // Pass 1: Pick the deterministic best supporting face hit that hides this internal seam
        // edge. Never overwrite walls, curbs, overhangs, steep barriers, or faces tilted into the
        // character, and require bounded tangential continuity so separated platforms keep edges.
        let mut best_face: Option<(f32, f32, f32, CharacterContact<V, P>)> = None;
        for (j, &face) in hits.iter().enumerate() {
            if j == i
                || !face.confirmed()
                || face.contact.is_sensor
                || !face.contact.can_push_character
                || face.contact.peer.is_some()
                || face.contact.separation > band_tol
            {
                continue;
            }
            let face_n = face.contact.normal;
            let face_sn = face.contact.surface_normal;
            if face_n.dot(face_sn) < FACE_ALIGN_COS {
                continue;
            }
            if (edge.contact.velocity - face.contact.velocity).length_squared() > 1.0e-6 {
                continue;
            }
            let sn_dot = edge_sn.dot(face_sn);
            if sn_dot <= 0.0 {
                continue;
            }
            if !cfg.steep(face_sn) && cfg.steep(edge_sn) {
                continue;
            }
            let delta = edge.contact.position.difference(face.contact.position);
            let normal_offset = delta.dot(face_sn);
            if !delta.finite() || abs_f32(normal_offset) > plane_tol {
                continue;
            }
            let delta_tan = (delta - face_sn * normal_offset).clean();
            let delta_tan_sq = delta_tan.length_squared();
            if delta_tan_sq > max_face_seam_dist_sq {
                continue;
            }
            let cos = edge_n.dot(face_sn);
            if cos <= 0.1 {
                continue;
            }
            let coplanar_seam = sn_dot >= 0.999;
            let edge_sn_tan = (edge_sn - face_sn * sn_dot).clean();
            let faces_into_character = edge_sn_tan.dot(delta_tan) < -1.0e-4;
            let tangent = (edge_n - face_sn * cos).clean();
            let buried_edge = !faces_into_character
                && sn_dot >= 0.5
                && tangent.length_squared() > 1.0e-12
                && tangent.dot(delta_tan) > 1.0e-5;
            if coplanar_seam || buried_edge {
                let is_better = best_face.is_none_or(|(b_cos, b_d2, b_sep, b_contact)| {
                    cos.total_cmp(&b_cos)
                        .then_with(|| b_d2.total_cmp(&delta_tan_sq))
                        .then_with(|| b_sep.total_cmp(&face.contact.separation))
                        .then_with(|| b_contact.identity_key().cmp(&face.contact.identity_key()))
                        .then_with(|| b_contact.position.total_cmp_coords(face.contact.position))
                        .then_with(|| {
                            b_contact
                                .surface_normal
                                .total_cmp_coords(face.contact.surface_normal)
                        })
                        .is_gt()
                });
                if is_better {
                    best_face = Some((cos, delta_tan_sq, face.contact.separation, face.contact));
                }
            }
        }
        let mut replacement = best_face.map(|(_, _, _, c)| (c.surface_normal, c.surface_normal));

        // Pass 2: When sliding nearly parallel to a touching zero-gap coplanar seam where two
        // adjacent primitives meet at the same seam witness, align backward-kicking ghost edge
        // normals to the shared geometric plane normal.
        if replacement.is_none()
            && let Some(vel) = movement_hint
            && hint_len > 1.0e-4
            && abs_f32(vel.dot(edge_sn)) <= 0.15 * hint_len
            && edge_n.dot(edge_sn) > 0.7
            && edge_n.dot(vel) < -1.0e-4 * hint_len
        {
            let has_coplanar_neighbor = hits.iter().enumerate().any(|(j, &other)| {
                if j == i
                    || !other.confirmed()
                    || other.contact.is_sensor
                    || !other.contact.can_push_character
                    || other.contact.peer.is_some()
                    || other.contact.separation > band_tol
                    || (other.contact.shape == edge.contact.shape
                        && other.contact.subshape == edge.contact.subshape)
                    || other.contact.surface_normal.dot(edge_sn) < 0.999
                    || (other.contact.velocity - edge.contact.velocity).length_squared() > 1.0e-6
                {
                    return false;
                }
                let d = other.contact.position.difference(edge.contact.position);
                let dn = d.dot(edge_sn);
                if !d.finite() || abs_f32(dn) > plane_tol {
                    return false;
                }
                let dt = (d - edge_sn * dn).clean();
                dt.length_squared() <= max_pass2_dist_sq
            });
            if has_coplanar_neighbor {
                replacement = Some((edge_sn, edge_sn));
            }
        }
        overrides[i] = replacement;
    }

    for (hit, ov) in hits.iter_mut().zip(overrides.iter()) {
        if let Some((n, sn)) = *ov {
            hit.contact.normal = n;
            hit.contact.surface_normal = sn;
        }
    }
}

fn reduce_and_record_hits<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    raw: &mut [Hit<V, P>],
    reduced: &mut Vec<Hit<V, P>>,
    active: &mut ActiveContacts<V, P>,
) -> bool {
    raw.sort_unstable_by(|a, b| {
        a.contact
            .is_sensor
            .cmp(&b.contact.is_sensor)
            .then_with(|| a.contact.separation.total_cmp(&b.contact.separation))
            .then_with(|| a.contact.identity_key().cmp(&b.contact.identity_key()))
    });
    reduced.clear();
    let mut exceeded = false;
    let mut counts = [1u32; 256];
    let mut delta_sums = [V::ZERO; 256];
    for &hit in raw.iter() {
        if hit.contact.is_sensor {
            if hit.contact.separation <= cfg.band() {
                active.record(hit.contact);
            }
            continue;
        }
        // Pairwise same-body normal reduction BEFORE capping so interleaved multi-body hits
        // never exhaust max_hits or defeat adjacent-only deduplication. For equal-depth coplanar
        // manifold points on the same flat face, compute the contact-patch centroid (P0-8).
        let n = hit.normal();
        let sn = hit.contact.surface_normal;
        if let Some(slot) = reduced.iter().position(|old| {
            old.same_owner(hit)
                && old.contact.can_push_character == hit.contact.can_push_character
                && old.contact.can_receive_impulses == hit.contact.can_receive_impulses
                && old.normal().dot(n) >= cfg.reduction_cos
                && old.contact.surface_normal.dot(sn) >= cfg.reduction_cos
        }) {
            if slot < 256
                && (hit.contact.separation - reduced[slot].contact.separation).abs()
                    <= cfg.tolerance
            {
                let d = hit
                    .contact
                    .position
                    .difference(reduced[slot].contact.position);
                if d.finite() {
                    delta_sums[slot] = (delta_sums[slot] + d).clean();
                    counts[slot] = counts[slot].saturating_add(1);
                }
            }
            continue;
        }
        if reduced.len() < cfg.max_hits {
            reduced.push(hit);
        } else {
            exceeded = true;
        }
    }
    for (slot, hit) in reduced.iter_mut().enumerate().take(256) {
        if counts[slot] > 1 {
            hit.contact.position = hit
                .contact
                .position
                .shifted((delta_sums[slot] * (1.0 / counts[slot] as f32)).clean());
        }
    }
    exceeded
}

fn remove_conflicting_contacts<V: Vector, P: Copy>(
    reduced: &mut Vec<Hit<V, P>>,
    ignored: &mut Vec<ContactKey>,
) {
    let len = reduced.len();
    if len < 2 {
        return;
    }
    // `reduced` is sorted ascending by separation (most penetrating first).
    // For opposing penetrating contacts on the same body (e.g., thin walls), drop the shallower one
    // and ignore its subshape for the remainder of MoveShape so sweeps do not immediately re-hit it.
    let mut keep_mask = [true; 256];
    let limit = len.min(256);
    for i in 0..limit {
        if !keep_mask[i] {
            continue;
        }
        let ci = reduced[i];
        if !ci.contact.can_push_character || ci.contact.separation >= 0. {
            continue;
        }
        let ni = ci.normal();
        for j in (i + 1)..limit {
            if !keep_mask[j] {
                continue;
            }
            let cj = reduced[j];
            if !cj.contact.can_push_character || cj.contact.separation >= 0. {
                continue;
            }
            if ci.same_owner(cj) && ni.dot(cj.normal()) < -1e-3 {
                keep_mask[j] = false;
                let key = cj.key();
                if !ignored.contains(&key) {
                    ignored.push(key);
                }
            }
        }
    }
    let mut write = 0;
    for read in 0..len {
        if read >= limit || keep_mask[read] {
            reduced[write] = reduced[read];
            write += 1;
        }
    }
    reduced.truncate(write);
}

#[allow(clippy::too_many_arguments)]
fn gather_contacts<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    position: P,
    elapsed: f32,
    movement_hint: Option<V>,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
    active: &mut ActiveContacts<V, P>,
) -> Result<bool> {
    scene.contacts(position, cfg.margin(), movement_hint, &mut scratch.hits)?;
    if let Some(carry) = carrier {
        scratch
            .hits
            .retain(|hit| hit.contact.peer.is_some() || hit.contact.body != carry.surface.body);
        let rot = carry
            .motion
            .rotation_at(elapsed)
            .inverse()
            .compose(scene.rotation());
        let hint = movement_hint.map(|h| carry.motion.rotation_at(elapsed).inverse().apply(h));
        scene.contacts_at(
            carry.motion.rewind(position, elapsed),
            rot,
            cfg.margin(),
            hint,
            &mut scratch.carrier_hits,
        )?;
        for &raw in &scratch.carrier_hits {
            if raw.contact.peer.is_none() && raw.contact.body == carry.surface.body {
                let mut hit = raw;
                hit.contact = carry.motion.advance_contact(hit.contact, elapsed);
                scratch.hits.push(hit);
            }
        }
    }
    // Evaluate velocities & listener policy on every candidate hit.
    let mut write = 0;
    for read in 0..scratch.hits.len() {
        let mut hit = scratch.hits[read];
        if scratch.ignored_contacts.contains(&hit.key()) {
            continue;
        }
        // For carrier hits, rewind witness to query frame before point_velocity lookup.
        let mut query_contact = hit.contact;
        if let Some(carry) = carrier
            && query_contact.peer.is_none()
            && query_contact.body == carry.surface.body
        {
            query_contact.position = carry.motion.rewind(query_contact.position, elapsed);
        }
        let mut evaluated = match evaluate_contact(
            scene,
            listener,
            Hit {
                contact: query_contact,
                ..hit
            },
            dt,
        )? {
            Some(h) => h,
            None => continue,
        };
        evaluated.contact.position = hit.contact.position;
        evaluated.contact.normal = hit.contact.normal;
        evaluated.contact.surface_normal = hit.contact.surface_normal;
        hit = evaluated;
        scratch.hits[write] = hit;
        write += 1;
    }
    scratch.hits.truncate(write);
    if cfg.enhanced_internal_edge_removal {
        let contact_radius = if cfg.up != V::ZERO {
            min_f32(scene.shape_radius(), scene.shape_horiz_extent(cfg.up))
        } else {
            scene.shape_radius()
        };
        filter_enhanced_internal_edges(
            cfg,
            contact_radius,
            movement_hint,
            &mut scratch.hits,
            &mut scratch.edge_overrides,
        );
    }
    let exceeded = reduce_and_record_hits(cfg, &mut scratch.hits, &mut scratch.reduced, active);
    remove_conflicting_contacts(&mut scratch.reduced, &mut scratch.ignored_contacts);
    Ok(exceeded)
}

pub(crate) fn refresh_velocity<V: Vector, P: Position<V>>(
    state: &mut Runtime<V, P>,
    velocity_at: impl FnOnce(CharacterContact<V, P>) -> Result<Option<V>>,
) -> Result {
    let mut next = *state;
    if let Some(contact) = &mut next.support {
        if let Some(velocity) = velocity_at(*contact)? {
            finite(velocity.finite())?;
            contact.velocity = velocity.clean();
        } else {
            next.velocity = (state.velocity + state.carry()).clean();
            next.detach();
        }
    }
    finite((next.velocity + next.carry()).finite())?;
    *state = next;
    Ok(())
}

/// Basic preconditions shared by manual `walk_stairs` and automatic stair climbing.
pub(crate) fn stair_preconditions<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: Runtime<V, P>,
    motion: V,
) -> bool {
    matches!(
        state.ground,
        GroundState::OnGround | GroundState::OnSteepGround
    ) && state.velocity.dot(cfg.up) <= DEPART_DEADBAND
        && cfg.up != V::ZERO
        && cfg.step_up.dot(cfg.up) > cfg.tolerance
        && motion.lateral(cfg.up).length() > cfg.tolerance
}

/// Contact-driven stair check (`P1-8`): returns true only when grounded, not jumping,
/// desiring horizontal movement, AND touching a steep or rounded contact opposing it.
pub(crate) fn can_step<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: Runtime<V, P>,
    active: &[CharacterContact<V, P>],
    motion: V,
) -> bool {
    if !stair_preconditions(cfg, state, motion) {
        return false;
    }
    let desired = motion.lateral(cfg.up);
    let desired_len = desired.length();
    active.iter().any(|c| {
        if c.is_sensor || !c.can_push_character {
            return false;
        }
        if !c.had_collision && c.separation > cfg.band() {
            return false;
        }
        let n = if c.normal.dot(c.surface_normal) >= 0.99999 {
            c.surface_normal
        } else {
            c.normal
        };
        let is_riser_or_steep =
            cfg.steep(c.surface_normal) || c.normal.dot(c.surface_normal) < 0.99999;
        is_riser_or_steep && n.dot(desired) < -1e-4 * desired_len
    })
}

/// Refreshes active contacts and ground support without moving the character (`P1-7`).
pub(crate) fn refresh_contacts<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    active: &mut ActiveContacts<V, P>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result {
    scratch.ignored_contacts.clear();
    active.clear();
    let world_vel = (state.velocity + state.carry()).clean();
    let exceeded = gather_contacts(
        cfg,
        state.position,
        0.,
        None,
        None,
        None,
        scene,
        listener,
        scratch,
        active,
    )?;
    state.max_hits_exceeded = exceeded;
    let was_grounded = state.ground == GroundState::OnGround;
    let initial_jumping = state.velocity.dot(cfg.up) > DEPART_DEADBAND;
    classify_ground(
        cfg,
        state,
        world_vel,
        was_grounded,
        initial_jumping,
        scene,
        scratch,
        None,
        active,
    );
    active.canonicalize();
    finite((state.velocity + state.carry()).finite())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    mut state: Runtime<V, P>,
    active: &mut ActiveContacts<V, P>,
    dt: f32,
    gravity: V,
    assists: UpdateSettings,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<Runtime<V, P>> {
    finite(dt.is_finite() && gravity.finite() && (gravity * dt).finite())?;
    check((1e-8..=1e3).contains(&dt))?;
    scratch.impacts.clear();
    scratch.pushes.clear();
    scratch.ignored_contacts.clear();
    scratch.knocked_bodies.clear();
    active.clear();

    let previous_support = state
        .support
        .filter(|_| state.ground == GroundState::OnGround);
    let mut inherited = if let Some(contact) = previous_support {
        let base_vel = scene
            .predicted_contact_velocity(contact, dt)?
            .unwrap_or(contact.velocity);
        let adj = adjusted_contact_velocity(scene, listener, contact, base_vel, Some(dt))?;
        if contact.peer.is_none()
            && let Some(motion) = scene.step_motion(contact.body, dt)?
        {
            let chord = if adj.angular_adjusted
                && let Some(origin) = adj.body_origin
            {
                S::step_motion_from_velocities(
                    origin,
                    adj.adjusted_linear,
                    adj.adjusted_angular,
                    dt,
                )
                .displacement(state.position, 1.)
                    * (1. / dt)
            } else {
                motion.displacement(state.position, 1.) * (1. / dt) + adj.delta_linear
            };
            (chord + scene.conveyor_velocity(contact)).clean()
        } else {
            adj.point_velocity
        }
    } else {
        V::ZERO
    };
    let pre_ground_carry = state.carry();
    let start_world_vel = (state.velocity + pre_ground_carry).clean();
    let start_grounded = state.ground == GroundState::OnGround;
    let start_jumping = state.velocity.dot(cfg.up) > DEPART_DEADBAND;
    scene.track_passages(state.position, None)?;

    // Sweep-validated penetration recovery decoupled from predictive_contact_distance (P0-2, P1-2).
    let (recovered_pos, recover_exceeded) =
        recover(cfg, state.position, dt, scene, listener, scratch, active)?;
    state.position = recovered_pos;
    let mut max_hits_exceeded = recover_exceeded;

    // Initial ground classification at post-recovery position.
    let init_exceeded = gather_contacts(
        cfg,
        state.position,
        0.,
        Some(start_world_vel),
        None,
        Some(dt),
        scene,
        listener,
        scratch,
        active,
    )?;
    max_hits_exceeded |= init_exceeded;
    classify_ground(
        cfg,
        &mut state,
        start_world_vel,
        start_grounded,
        start_jumping,
        scene,
        scratch,
        None,
        active,
    );

    if cfg.knockback.enable_dynamic_knockback {
        let departure_handled = apply_dynamic_knockback(
            cfg,
            dt,
            &mut state,
            start_world_vel,
            pre_ground_carry,
            scene,
            listener,
            scratch,
        )?;
        if departure_handled {
            inherited = V::ZERO;
        }
    }

    let initial = state;
    let grounded = state.ground == GroundState::OnGround;
    let support = state.support.filter(|_| grounded);
    let surface = support
        .or(previous_support)
        .filter(|c| c.peer.is_none())
        .map(|contact| contact.surface())
        .or(state.departed);
    let mut virtual_support_carry: Option<(BodyId, V)> = None;
    let carrier = if let Some(surface) = surface
        && let Some(motion) = scene.step_motion(surface.body, dt)?
    {
        let phys_vel = (motion.displacement(state.position, 1.) * (1. / dt)).clean();
        let shape_conv = support
            .filter(|c| c.peer.is_none() && c.body == surface.body)
            .map_or(V::ZERO, |c| scene.conveyor_velocity(c));
        let mut total_velocity = (phys_vel + shape_conv).clean();
        let mut follow_rotation = motion.rotation;
        if let Some(contact) = support.filter(|c| c.peer.is_none() && c.body == surface.body) {
            let base_vel = scene
                .predicted_contact_velocity(contact, dt)?
                .unwrap_or(V::ZERO);
            let adj = adjusted_contact_velocity(scene, listener, contact, base_vel, Some(dt))?;
            if adj.angular_adjusted
                && let Some(origin) = adj.body_origin
            {
                let combined = S::step_motion_from_velocities(
                    origin,
                    adj.adjusted_linear,
                    adj.adjusted_angular,
                    dt,
                );
                let combined_vel = (combined.displacement(state.position, 1.) * (1. / dt)).clean();
                total_velocity = (combined_vel + shape_conv).clean();
                follow_rotation = combined.rotation;
            } else if adj.delta_linear != V::ZERO {
                total_velocity = (total_velocity + adj.delta_linear).clean();
            }
        }
        Some(Carrier {
            surface,
            motion,
            phys_velocity: phys_vel,
            total_velocity,
            follow_rotation,
        })
    } else {
        if let Some(contact) = support.filter(|c| c.peer.is_none()) {
            let base_vel = scene
                .predicted_contact_velocity(contact, dt)?
                .unwrap_or(V::ZERO);
            let adj = adjusted_contact_velocity(scene, listener, contact, base_vel, Some(dt))?;
            if adj.angular_adjusted
                && !V::angular_is_zero(adj.adjusted_angular)
                && let Some(origin) = adj.body_origin
            {
                let shape_conv = scene.conveyor_velocity(contact);
                let combined = S::step_motion_from_velocities(
                    origin,
                    adj.adjusted_linear,
                    adj.adjusted_angular,
                    dt,
                );
                let chord =
                    (combined.displacement(state.position, 1.) * (1. / dt) + shape_conv).clean();
                virtual_support_carry = Some((contact.body, chord));
            }
        }
        None
    };
    let carry_velocity = if let Some(carry) = carrier.filter(|_| grounded) {
        carry.total_velocity
    } else if let Some((_, chord)) = virtual_support_carry {
        chord
    } else if let Some(contact) = support {
        contact.velocity
    } else {
        V::ZERO
    };
    let wish = if let Some(contact) = support {
        (if cfg.steep(contact.surface_normal) {
            state.velocity.lateral(cfg.up)
        } else {
            on_slope(state.velocity, cfg.up, contact.surface_normal)
        }) + carry_velocity
    } else {
        state.velocity + gravity * dt + inherited
    }
    .clean();
    finite(wish.finite() && (wish * dt).dot(wish * dt).is_finite())?;

    let travel = Travel {
        wish,
        carrier,
        support,
        dt,
    };
    let (position, solved, slide_exceeded) = move_shape(
        cfg,
        state.position,
        travel,
        scene,
        listener,
        scratch,
        active,
    )?;
    max_hits_exceeded |= slide_exceeded;
    state.position = position;
    state.velocity = solved;
    state.departed = carrier.filter(|_| !grounded).map(|carry| carry.surface);

    // Follow platform rotation BEFORE stairs so rotating staircases preserve yaw on stair ticks (P0-5).
    if let Some(carry) = carrier.filter(|_| grounded) {
        scene.follow_rotation(
            cfg,
            state.position,
            carry.surface.body,
            carry.follow_rotation,
        )?;
    }
    scene.track_passages(state.position, Some((initial.position, dt)))?;

    // Post-slide ground classification using LIVE post-move velocity (P0-9).
    let post_exceeded = gather_contacts(
        cfg,
        state.position,
        1.,
        Some(state.velocity),
        carrier,
        Some(dt),
        scene,
        listener,
        scratch,
        active,
    )?;
    max_hits_exceeded |= post_exceeded;
    let post_velocity = state.velocity;
    classify_ground(
        cfg,
        &mut state,
        post_velocity,
        grounded,
        start_jumping,
        scene,
        scratch,
        carrier,
        active,
    );

    // Stick to floor when grounded initially and not actively jumping upward (P1-6).
    let upward_intent = (initial.velocity + carry_velocity).dot(cfg.up) > DEPART_DEADBAND;

    if assists.stick_to_floor
        && grounded
        && !start_jumping
        && state.ground != GroundState::OnGround
        && let Some((snapped, contact)) = floor(
            cfg,
            state.position,
            state.velocity,
            upward_intent,
            state.departed,
            support,
            scene,
            listener,
            carrier,
            Some(dt),
        )?
    {
        let prev_pos = state.position;
        state.position = snapped;
        set_ground(cfg, &mut state, contact);
        active.record(contact);
        scene.track_passages(snapped, Some((prev_pos, dt)))?;
    }

    // Post-slide WalkStairs on remaining horizontal deficit (P0-5).
    let wanted = ((wish - carry_velocity) * dt).lateral(cfg.up);
    let wanted_len = wanted.length();
    if assists.walk_stairs
        && wanted_len > cfg.tolerance
        && stair_preconditions(cfg, initial, wanted)
    {
        let heading = wanted.unit();
        let achieved_vec =
            (state.position.difference(initial.position) - carry_velocity * dt).lateral(cfg.up);
        let achieved_along = achieved_vec.dot(heading);
        let blocks_heading = |hit: Hit<V, P>| {
            !hit.contact.is_sensor
                && hit.contact.can_push_character
                && (cfg.steep(hit.contact.surface_normal)
                    || hit.contact.normal.dot(hit.contact.surface_normal) < 0.99999)
                && hit.normal().dot(heading) < -1e-4
        };
        if scratch
            .impacts
            .iter()
            .any(|impact| blocks_heading(impact.hit))
            && achieved_along + cfg.tolerance < wanted_len
        {
            let remaining_vec = (wanted - achieved_vec).lateral(cfg.up);
            let remaining_len = remaining_vec.length();
            // The forward probe may look farther, but a successful step cannot
            // consume more than this tick's unspent horizontal motion.
            let max_extra = max_f32(wanted_len - max_f32(achieved_along, 0.), 0.);
            let step_dir = if remaining_len > 1e-6 {
                remaining_vec.unit()
            } else {
                heading
            };
            // Steer forward direction toward opposing steep riser normal without exceeding max_extra.
            let forward = steer_stair_forward(
                cfg,
                step_dir * max_extra,
                heading,
                max_extra,
                &scratch.impacts,
            );
            let pre_stair = state.position;
            if let Some((raised, mut hit)) = stairs_impl(
                cfg,
                pre_stair,
                initial.position,
                forward,
                carrier,
                Some(dt),
                scene,
                listener,
                scratch,
            )? && (raised.difference(initial.position) - carry_velocity * dt).dot(heading)
                > achieved_along + cfg.tolerance * 0.5
                && support.is_none_or(|floor| {
                    (raised.difference(initial.position) - carry_velocity * dt)
                        .dot(floor.surface_normal)
                        > cfg.tolerance
                })
                && scratch.impacts.iter().any(|impact| {
                    // Advancing along a wall is not progress through the riser.
                    let n = impact.hit.normal().lateral(cfg.up);
                    blocks_heading(impact.hit)
                        && n.dot(raised.difference(pre_stair)) < -cfg.tolerance * 0.5
                })
            {
                state.position = raised;
                state.velocity = wish;
                scratch.impacts.clear();
                let base_vel = point_velocity(scene, hit.contact, Some(dt))?;
                let vel =
                    adjusted_contact_velocity(scene, listener, hit.contact, base_vel, Some(dt))?
                        .point_velocity;
                hit.contact.velocity = carrier
                    .filter(|carry| {
                        hit.contact.peer.is_none() && carry.surface.body == hit.contact.body
                    })
                    .map_or(vel, |carry| carry.total_velocity);
                hit.contact.had_collision = true;
                set_ground(cfg, &mut state, hit.contact);
                active.record(hit.contact);
                scene.track_passages(raised, Some((pre_stair, dt)))?;
            }
        }
    }

    // Compute ground-relative velocity using NEW support (P0-9), preserving exact chord carry on same carrier.
    if state.ground == GroundState::OnGround {
        let carried = if let Some(carry) = carrier
            && state
                .support
                .is_some_and(|c| c.peer.is_none() && c.body == carry.surface.body)
        {
            carry.total_velocity
        } else if let Some((v_body, chord)) = virtual_support_carry
            && state
                .support
                .is_some_and(|c| c.peer.is_none() && c.body == v_body)
        {
            chord
        } else {
            state.carry()
        };
        state.velocity = (state.velocity - carried).lateral(cfg.up);
    } else if state.support.is_none()
        && let Some(carry) = carrier
    {
        let proximity = cfg.margin() + (carry.phys_velocity * dt).length();
        scene.contacts_at(
            carry.motion.rewind(state.position, 1.),
            carry.motion.rotation.inverse().compose(scene.rotation()),
            proximity,
            None,
            &mut scratch.carrier_hits,
        )?;
        state.departed = scratch
            .carrier_hits
            .iter()
            .any(|hit| hit.contact.peer.is_none() && hit.contact.surface() == carry.surface)
            .then_some(carry.surface);
    }

    state.max_hits_exceeded = max_hits_exceeded;
    active.canonicalize();
    finite(
        state.position.finite()
            && state.velocity.finite()
            && (state.velocity + state.carry()).finite(),
    )?;
    prepare_pushes(cfg, dt, gravity, state, previous_support, scene, scratch);
    Ok(state)
}

fn steer_stair_forward<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    forward: V,
    heading: V,
    max_total_along: f32,
    impacts: &[Impact<V, P>],
) -> V {
    let mut best_normal = V::ZERO;
    let mut best_cos = cfg.cos_angle_forward_contact;
    for impact in impacts {
        let hit = impact.hit;
        if hit.contact.is_sensor || !hit.contact.can_push_character {
            continue;
        }
        let n_into = -hit.normal().lateral(cfg.up).unit();
        let alignment = n_into.dot(heading);
        if alignment >= best_cos {
            best_cos = alignment;
            best_normal = n_into;
        }
    }
    // Keep the caller's desired lateral component along the stair (so side walls slide cleanly),
    // steering into the opposing riser normal only up to the tick's remaining budget.
    let target_into = min_f32(cfg.min_step_forward, max_total_along);
    if best_normal != V::ZERO && forward.dot(best_normal) < target_into {
        let extra = target_into - forward.dot(best_normal);
        let steered = (forward + best_normal * extra).lateral(cfg.up);
        let along = steered.dot(heading);
        if along > max_total_along && along > 0. {
            steered * (max_total_along / along)
        } else {
            steered
        }
    } else {
        forward
    }
}

fn on_slope<V: Vector>(velocity: V, up: V, slope: V) -> V {
    let lateral = velocity.lateral(up);
    let denom = slope.dot(up);
    if denom <= 1e-4 {
        return lateral;
    }
    (lateral - up * (lateral.dot(slope) / denom)).clean()
}

fn recover<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    mut position: P,
    dt: f32,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
    active: &mut ActiveContacts<V, P>,
) -> Result<(P, bool)> {
    // Decouple recovery cap from predictive_contact_distance (P1-2).
    let recovery = recovery_fraction(cfg.recovery, dt);
    let mut budget = cfg.recovery_budget(scene.shape_radius()) * min_f32(1., dt * REFERENCE_HZ);
    let mut exceeded = false;
    if budget <= 0. {
        return Ok((position, false));
    }
    for _ in 0..cfg.sweeps {
        let hit_overflow = gather_contacts(
            cfg, position, 0., None, None, None, scene, listener, scratch, active,
        )?;
        exceeded |= hit_overflow;
        scratch.constraints.clear();
        for &hit in &scratch.reduced {
            if !hit.contact.can_push_character {
                continue;
            }
            let penetration = -hit.contact.separation - cfg.tolerance;
            if hit.contact.separation <= cfg.tolerance {
                let prio = contact_priority(scene, hit.contact);
                scratch.constraints.add(
                    hit.normal(),
                    min_f32(max_f32(penetration, 0.) * recovery, budget),
                    prio,
                    cfg.constraints,
                    None,
                );
            }
        }
        if scratch.constraints.planes.is_empty() {
            break;
        }
        let correction = scratch.constraints.solve(V::ZERO);
        let distance = correction.length();
        if distance == 0. || !distance.is_finite() {
            break;
        }
        let length = min_f32(distance, budget);
        let delta = (correction * (length / distance)).clean();
        // Sweep-validate recovery displacement so deep depenetration never tunnels through a second thin wall (P1-2).
        let rotation = scene.rotation();
        let validated_delta = if let Some(blocker) = blocking(
            scene,
            listener,
            &scratch.ignored_contacts,
            position,
            rotation,
            delta,
            0.,
            None,
            None,
            |h| !constrained_overlap(h, &scratch.reduced, cfg.tolerance),
        )? {
            let safe = safe_fraction_refined(
                cfg,
                blocker,
                delta,
                position,
                rotation,
                None,
                scene,
                listener,
                &scratch.ignored_contacts,
            )?;
            (delta * safe).clean()
        } else {
            delta
        };
        let corrected = position.shifted(validated_delta);
        let actual = corrected.difference(position).length();
        if actual == 0. {
            break;
        }
        position = corrected;
        budget -= actual;
        if budget <= 0. || recovery < 1. {
            break;
        }
    }
    Ok((position, exceeded))
}

fn in_supporting_volume<V: Vector, P: Position<V>, R: Rotation<V>>(
    cfg: Tuning<V>,
    position: P,
    rotation: R,
    shape_mid_up: f32,
    contact_pos: P,
) -> bool {
    let local_p = rotation.inverse().apply(contact_pos.difference(position));
    if let Some(plane) = cfg.supporting_volume {
        return plane.accepts(local_p, cfg.tolerance);
    }
    if cfg.up == V::ZERO {
        return true;
    }
    let shape_local_p = local_p - cfg.shape_offset;
    let local_up = rotation.inverse().apply(cfg.up);
    shape_local_p.dot(local_up) <= shape_mid_up + cfg.tolerance
}

#[allow(clippy::too_many_arguments)]
fn classify_ground<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    world_vel: V,
    was_grounded_relative: bool,
    initial_jumping: bool,
    scene: &S,
    scratch: &mut Scratch<V, P>,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    active: &mut ActiveContacts<V, P>,
) {
    let previous = state.support.filter(|contact| {
        state.ground == GroundState::OnGround
            && contact.normal.dot(contact.surface_normal) < 0.99999
    });
    let advanced_prev = previous.map(|support| {
        carrier
            .filter(|carry| support.peer.is_none() && carry.surface.body == support.body)
            .map_or(support, |carry| carry.motion.advance_contact(support, 1.))
    });
    state.detach();
    let rotation = scene.rotation();
    let shape_mid = scene.shape_mid_up(cfg.up);

    let mut touching = false;
    let mut best_walkable: Option<CharacterContact<V, P>> = None;
    let mut best_steep: Option<CharacterContact<V, P>> = None;
    let mut walkable_normal_sum = V::ZERO;
    let mut walkable_vel_sum = V::ZERO;
    let mut walkable_count: u32 = 0;
    let mut upward_normal_sum = V::ZERO;
    let mut upward_vel_sum = V::ZERO;
    let mut upward_count: u32 = 0;

    scratch.vgroove_constraints.clear();
    let mut touching_vel_sum = V::ZERO;
    let mut touching_vel_count: u32 = 0;

    // Scan all evaluated non-ignored contacts (`scratch.hits`) rather than the `max_hits`-capped
    // solver buffer so dense overlapping walls can never blind ground detection to the floor.
    for i in 0..scratch.hits.len() {
        let hit = ledge_normal(cfg, scratch.hits[i], advanced_prev);
        let mut contact = hit.contact;
        if let Some(carry) =
            carrier.filter(|c| contact.peer.is_none() && contact.body == c.surface.body)
        {
            contact.velocity = carry.total_velocity;
        }
        if !hit.confirmed() || contact.is_sensor || !contact.can_push_character {
            continue;
        }
        if !cfg.in_support_band(contact.separation) {
            continue;
        }
        let rel_vel = world_vel - contact.velocity;
        let is_departed = state
            .departed
            .is_some_and(|s| contact.peer.is_none() && s.body == contact.body);
        if is_departed && rel_vel.dot(cfg.up) > DEPART_DEADBAND {
            continue;
        }
        // Per-contact live separating check with 1e-4 deadband (P0-9):
        // - If we were already OnGround pre-slide with non-jumping relative velocity, a sudden
        //   platform velocity reversal (e.g. oscillating seesaw/turntable) is NOT a jump.
        // - If airborne/post-slide, do not treat landing on a non-departed descending platform
        //   with world_vel.up <= 0 as jumping away from it.
        let separating = if cfg.up == V::ZERO || (was_grounded_relative && !initial_jumping) {
            false
        } else {
            rel_vel.dot(cfg.up) > DEPART_DEADBAND
                && rel_vel.dot(contact.normal) > DEPART_DEADBAND
                && rel_vel.dot(contact.surface_normal) > DEPART_DEADBAND
                && (world_vel.dot(cfg.up) > DEPART_DEADBAND || initial_jumping || is_departed)
        };
        contact.had_collision = contact.had_collision || !separating;
        active.record(contact);

        if separating {
            continue;
        }
        touching = true;
        let prio = contact_priority(scene, contact);
        let n = hit.normal();
        scratch
            .vgroove_constraints
            .add(n, n.dot(contact.velocity), prio, cfg.constraints, None);
        touching_vel_sum = (touching_vel_sum + contact.velocity).clean();
        touching_vel_count += 1;

        if cfg.up == V::ZERO {
            continue;
        }
        let alignment = contact.surface_normal.dot(cfg.up);
        if alignment <= 1e-3 || contact.normal.dot(cfg.up) <= 1e-3 {
            continue;
        }
        // SupportingVolume rejects upper-hemisphere / chin contacts from ground support (P0-6).
        if !in_supporting_volume(cfg, state.position, rotation, shape_mid, contact.position) {
            continue;
        }
        if alignment >= GROUND_AVG_MIN_COS {
            upward_normal_sum = (upward_normal_sum + contact.surface_normal).clean();
            upward_vel_sum = (upward_vel_sum + contact.velocity).clean();
            upward_count += 1;
        }
        let better_than = |old: CharacterContact<V, P>| {
            alignment
                .total_cmp(&old.surface_normal.dot(cfg.up))
                .then(old.separation.total_cmp(&contact.separation))
                .then(old.shape.raw().cmp(&contact.shape.raw()))
                .then(old.subshape.cmp(&contact.subshape))
                .then(old.peer.cmp(&contact.peer))
                .is_gt()
        };
        if !cfg.steep(contact.surface_normal) {
            if alignment >= GROUND_AVG_MIN_COS {
                walkable_normal_sum = (walkable_normal_sum + contact.surface_normal).clean();
                walkable_vel_sum = (walkable_vel_sum + contact.velocity).clean();
                walkable_count += 1;
            }
            if best_walkable.is_none_or(better_than) {
                best_walkable = Some(contact);
            }
        } else if best_steep.is_none_or(better_than) {
            best_steep = Some(contact);
        }
    }

    if let Some(mut contact) = best_walkable {
        if walkable_count > 1 {
            let avg_n = walkable_normal_sum.unit();
            if avg_n != V::ZERO && !cfg.steep(avg_n) {
                contact.surface_normal = avg_n;
            }
            contact.velocity = (walkable_vel_sum * (1.0 / walkable_count as f32)).clean();
        }
        set_ground(cfg, state, contact);
    } else if let Some(mut contact) = best_steep {
        // V-groove probe (P0-6): if gravity (-up) cannot slide the character down any combination
        // of active touching constraints, promote wedged OnSteepGround -> OnGround.
        let avg_vel = if touching_vel_count > 0 {
            (touching_vel_sum * (1.0 / touching_vel_count as f32)).clean()
        } else {
            contact.velocity
        };
        let promoted = if touching_vel_count >= 2 && !scratch.vgroove_constraints.planes.is_empty()
        {
            let probe = scratch
                .vgroove_constraints
                .solve((avg_vel - cfg.up).clean());
            let rel_slide = (probe - avg_vel).clean();

            rel_slide.dot(cfg.up) >= -1e-3 && rel_slide.length_squared() <= 1e-4
        } else {
            false
        };
        if promoted {
            contact.surface_normal = cfg.up;
            if upward_count > 1 {
                let avg_n = upward_normal_sum.unit();
                if avg_n != V::ZERO && !cfg.steep(avg_n) {
                    contact.surface_normal = avg_n;
                }
                contact.velocity = (upward_vel_sum * (1.0 / upward_count as f32)).clean();
            }
            state.support = Some(contact);
            state.departed = None;
            state.ground = GroundState::OnGround;
        } else {
            set_ground(cfg, state, contact);
        }
    } else if touching {
        state.ground = GroundState::NotSupported;
    }
}

pub(crate) fn install_ground<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    active: &mut ActiveContacts<V, P>,
    hit: Hit<V, P>,
    scene: &S,
    listener: &mut impl CharacterContactListener<V, P>,
) -> Result {
    let mut contact = hit.contact;
    let base_vel = point_velocity(scene, contact, None)?;
    contact.velocity =
        adjusted_contact_velocity(scene, listener, contact, base_vel, None)?.point_velocity;
    contact.had_collision = true;
    land(cfg, state, state.position, contact)?;
    active.record(contact);
    active.canonicalize();
    Ok(())
}

fn land<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    position: P,
    contact: CharacterContact<V, P>,
) -> Result {
    let velocity = state.velocity + state.carry();
    let mut next = *state;
    next.position = position;
    set_ground(cfg, &mut next, contact);
    next.velocity = (velocity - next.carry()).clean();
    finite(
        position.finite()
            && contact.velocity.finite()
            && next.velocity.finite()
            && (next.velocity + next.carry()).finite(),
    )?;
    *state = next;
    Ok(())
}

fn set_ground<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    contact: CharacterContact<V, P>,
) {
    state.support = Some(contact);
    state.departed = None;
    state.ground = if cfg.steep(contact.surface_normal) {
        GroundState::OnSteepGround
    } else {
        GroundState::OnGround
    };
}

fn point_velocity_view<V: Vector, P: Position<V>>(
    scene: &impl SceneVelocity<V, P>,
    contact: CharacterContact<V, P>,
    dt: Option<f32>,
) -> Result<V> {
    let velocity = if let Some(dt) = dt {
        scene
            .predicted_contact_velocity(contact, dt)?
            .unwrap_or(V::ZERO)
    } else {
        scene
            .contact_velocity(contact)
            .ok_or(PhysicsError::NonFinite)?
    };
    finite(velocity.finite())?;
    Ok(velocity.clean())
}

fn point_velocity<V: Vector, P: Position<V>>(
    scene: &impl Scene<V, P>,
    contact: CharacterContact<V, P>,
    dt: Option<f32>,
) -> Result<V> {
    point_velocity_view(scene, contact, dt)
}

#[derive(Clone, Copy)]
struct Steep<V> {
    normal: V,
    horizontal: V,
    carry: V,
    priority: u8,
}

fn record_steep_constraint<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    slopes: &mut Vec<Steep<V>>,
    hit: Hit<V, P>,
    carry: V,
    priority: u8,
) {
    let normal = hit.normal();
    if cfg.steep(hit.contact.surface_normal) && normal.dot(cfg.up) > 1e-3 {
        let horizontal = normal.lateral(cfg.up).unit();
        if horizontal != V::ZERO {
            slopes.push(Steep {
                normal,
                horizontal,
                carry,
                priority,
            });
        }
    }
}

// A wall can redirect an initially separating wish back onto a steep face. Add
// its horizontal plane to the same projection and repeat until no plane activates.
fn solve_slide<V: Vector>(
    constraints: &mut Constraints<V>,
    uphill: &mut Constraints<V>,
    slopes: &[Steep<V>],
    wish: V,
    limit: usize,
) -> V {
    if slopes.is_empty() {
        return constraints.solve(wish);
    }
    // Cancel uphill input before projection so it cannot cancel gravity on a cliff.
    uphill.clear();
    for slope in slopes {
        if (wish - slope.carry).dot(slope.normal) <= 0. {
            uphill.add(
                slope.horizontal,
                slope.horizontal.dot(slope.carry),
                slope.priority,
                limit,
                None,
            );
        }
    }
    let target = uphill.solve(wish);
    let mut v = target;
    for _ in 0..=slopes.len() {
        let mut changed = false;
        for slope in slopes {
            let relative = v - slope.carry;
            if (wish - slope.carry).dot(slope.normal) <= 0.
                || (relative.dot(slope.normal) <= 1e-4 && relative.dot(slope.horizontal) < -1e-5)
            {
                changed |= constraints.add(
                    slope.horizontal,
                    slope.horizontal.dot(slope.carry),
                    slope.priority,
                    limit,
                    None,
                );
            }
        }
        let next = constraints.solve(target);
        if !changed && next == v {
            break;
        }
        v = next;
    }
    v
}

struct KnockbackCandidate<V> {
    unit_normal: V,
    inv_m_body: f32,
    body_into: f32,
    recoil_speed: f32,
}

/// Single shared knockback eligibility & mass-ratio recoil check used across explicit recoil,
/// predictive planes, `dynamic_constraint_offset`, `last_blocker`, and mid-step sweeps.
fn eval_knockback_candidate<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    scene: &S,
    hit: Hit<V, P>,
    body_vel: V,
    char_world_vel: V,
) -> Option<KnockbackCandidate<V>> {
    let kb = cfg.knockback;
    if !kb.enable_dynamic_knockback
        || kb.mass_ratio_scale <= 0.0
        || kb.max_knockback_speed <= 0.0
        || hit.contact.peer.is_some()
        || hit.contact.is_sensor
        || !hit.contact.can_push_character
        || !hit.confirmed()
        || scene.body_type(hit.contact.body) != Some(BodyType::Dynamic)
    {
        return None;
    }
    let unit_normal = hit.normal().unit();
    if unit_normal == V::ZERO {
        return None;
    }
    let body_into = body_vel.dot(unit_normal);
    let v_approach = (body_vel - char_world_vel).dot(unit_normal);
    if !body_into.is_finite()
        || !v_approach.is_finite()
        || body_into < kb.min_impact_speed
        || v_approach < kb.min_impact_speed
    {
        return None;
    }
    let inv_m_body = scene.inverse_mass(hit.contact.body, hit.contact.position, unit_normal)?;
    if inv_m_body <= 0.0 || !inv_m_body.is_finite() {
        return None;
    }
    let m_body = 1.0 / inv_m_body;
    let m_char = 1.0 / cfg.inverse_mass;
    let ratio = (2.0 * m_body) / (m_body + m_char);
    let recoil_speed = min_f32(
        kb.mass_ratio_scale * ratio * v_approach,
        kb.max_knockback_speed,
    );
    if !recoil_speed.is_finite() || recoil_speed <= 0.0 {
        return None;
    }
    Some(KnockbackCandidate {
        unit_normal,
        inv_m_body,
        body_into,
        recoil_speed,
    })
}

/// Computes the constraint-plane offset along `hit.normal()`, moderating knockback-eligible
/// approaching dynamic bodies by mass ratio and `max_knockback_speed` while restoring exact
/// normal contact behavior whenever knockback is ineligible (e.g., `mass_ratio_scale == 0`
/// or `v_approach < min_impact_speed`).
fn dynamic_constraint_offset<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    scene: &S,
    hit: Hit<V, P>,
    carry: V,
    wish: V,
    knocked_bodies: &[BodyId],
) -> f32 {
    let normal = hit.normal();
    let raw_offset = normal.dot(carry);
    let kb = cfg.knockback;
    if !kb.enable_dynamic_knockback
        || kb.mass_ratio_scale <= 0.0
        || kb.max_knockback_speed <= 0.0
        || hit.contact.peer.is_some()
        || scene.body_type(hit.contact.body) != Some(BodyType::Dynamic)
    {
        return raw_offset;
    }
    let already_knocked = knocked_bodies.contains(&hit.contact.body);
    let (unit_n, inv_m_body, body_into) = if let Some(cand) =
        eval_knockback_candidate(cfg, scene, hit, carry, wish)
    {
        (cand.unit_normal, cand.inv_m_body, cand.body_into)
    } else if already_knocked {
        let unit_n = normal.unit();
        if unit_n == V::ZERO {
            return raw_offset;
        }
        let body_into = carry.dot(unit_n);
        if body_into <= 0.0 || !body_into.is_finite() {
            return raw_offset;
        }
        let Some(inv_m_body) = scene.inverse_mass(hit.contact.body, hit.contact.position, unit_n)
        else {
            return raw_offset;
        };
        if inv_m_body <= 0.0 || !inv_m_body.is_finite() {
            return raw_offset;
        }
        (unit_n, inv_m_body, body_into)
    } else {
        return raw_offset;
    };
    let wish_along = wish.dot(unit_n);
    if body_into <= wish_along {
        return min_f32(raw_offset, kb.max_knockback_speed);
    }
    let m_body = 1.0 / inv_m_body;
    let m_char = 1.0 / cfg.inverse_mass;
    let com_vel = (m_char * wish_along + m_body * body_into) / (m_char + m_body);
    min_f32(min_f32(com_vel, raw_offset), kb.max_knockback_speed)
}

/// Unified iterative space-time `MoveShape` solver (P0-2, P0-4, P1-1, P1-2).
fn move_shape<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    mut position: P,
    travel: Travel<V, P, S::Rotation>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
    active: &mut ActiveContacts<V, P>,
) -> Result<(P, V, bool)> {
    let mut wish = travel.wish;
    let mut landed = travel.support.is_some();
    let mut remaining = travel.dt;
    let mut exceeded = false;
    let mut last_blocker: Option<(Hit<V, P>, V, u8)> = None;
    let mut last_velocity = wish;

    let carrier_for = |body: BodyId, is_peer: bool| {
        if is_peer {
            None
        } else {
            travel.carrier.filter(|carry| carry.surface.body == body)
        }
    };

    for outer in 0..cfg.sweeps {
        if remaining <= cfg.min_time {
            return Ok((position, last_velocity, exceeded));
        }
        let elapsed = 1. - remaining / travel.dt;
        // Re-query contacts after moving so passed doorway corners drop out and newly
        // encountered curved segments / moving obstacles enter cleanly (P1-1).
        if outer > 0 {
            let hit_overflow = gather_contacts(
                cfg,
                position,
                elapsed,
                Some(last_velocity),
                travel.carrier,
                Some(travel.dt),
                scene,
                listener,
                scratch,
                active,
            )?;
            exceeded |= hit_overflow;
        }

        scratch.constraints.clear();
        scratch.steep_constraints.clear();

        // Seed constraints from reduced touching + approaching contacts at current position.
        // Touching contacts first so distant candidates never consume constraint slots first.
        for pass in 0..2 {
            for i in 0..scratch.reduced.len() {
                let raw_hit = scratch.reduced[i];
                let is_touching = raw_hit.contact.separation <= cfg.band();
                if (pass == 0) != is_touching {
                    continue;
                }
                if !raw_hit.contact.can_push_character || !raw_hit.confirmed() {
                    continue;
                }
                let hit = ledge_normal(cfg, raw_hit, travel.support);
                let is_peer = hit.contact.peer.is_some();
                let carry = match carrier_for(hit.contact.body, is_peer) {
                    Some(c) => c.total_velocity,
                    None => hit.contact.velocity,
                };
                let prio = contact_priority(scene, hit.contact);
                if !is_touching {
                    // Space-time predictive plane for obstacles moving along `normal` (regardless of
                    // sign of minimum! P1-1) so approaching moving walls never penetrate after world.step().
                    let normal = hit.normal();
                    let normal_carry = dynamic_constraint_offset(
                        cfg,
                        scene,
                        hit,
                        carry,
                        wish,
                        &scratch.knocked_bodies,
                    );
                    let minimum = normal_carry - (hit.contact.separation - cfg.padding) / remaining;
                    let moving_along_normal = normal_carry.abs() > 1e-6;
                    if carrier_for(hit.contact.body, is_peer).is_none()
                        && (minimum > 0. || (moving_along_normal && wish.dot(normal) < minimum))
                    {
                        if wish.dot(normal) < minimum {
                            record_impact(&mut scratch.impacts, hit, wish);
                        }
                        scratch
                            .constraints
                            .add(normal, minimum, prio, cfg.constraints, Some(wish));
                    }
                    continue;
                }
                let normal = hit.normal();
                let plane_offset = dynamic_constraint_offset(
                    cfg,
                    scene,
                    hit,
                    carry,
                    wish,
                    &scratch.knocked_bodies,
                );
                let raw_offset = normal.dot(carry);
                let effective_carry = if plane_offset < raw_offset {
                    (carry + normal * (plane_offset - raw_offset)).clean()
                } else {
                    carry
                };
                let relative = wish - effective_carry;
                if travel
                    .support
                    .is_some_and(|support| scene.grazes_support(hit, support, relative * remaining))
                {
                    continue;
                }
                record_impact(&mut scratch.impacts, hit, wish);
                if !landed && landing(cfg, hit, relative) {
                    wish = on_slope(wish - effective_carry, cfg.up, hit.contact.surface_normal)
                        + effective_carry;
                    landed = true;
                }
                record_steep_constraint(
                    cfg,
                    &mut scratch.steep_constraints,
                    hit,
                    effective_carry,
                    prio,
                );
                let recovery_speed = if outer > 0 && hit.contact.separation < -cfg.tolerance {
                    let depth = -hit.contact.separation - cfg.tolerance;
                    min_f32(
                        depth * recovery_fraction(cfg.recovery, remaining) / remaining,
                        2.,
                    )
                } else {
                    0.
                };
                scratch.constraints.add(
                    normal,
                    plane_offset + recovery_speed,
                    prio,
                    cfg.constraints,
                    Some(wish),
                );
            }
        }
        // Keep the immediate previous sweep blocker so float rounding just outside band() cannot ping-pong.
        if let Some((blocker, carry, prio)) = last_blocker.take() {
            let normal = blocker.normal();
            let plane_offset = dynamic_constraint_offset(
                cfg,
                scene,
                blocker,
                carry,
                wish,
                &scratch.knocked_bodies,
            );
            let raw_offset = normal.dot(carry);
            let effective_carry = if plane_offset < raw_offset {
                (carry + normal * (plane_offset - raw_offset)).clean()
            } else {
                carry
            };
            record_steep_constraint(
                cfg,
                &mut scratch.steep_constraints,
                blocker,
                effective_carry,
                prio,
            );
            scratch
                .constraints
                .add(normal, plane_offset, prio, cfg.constraints, Some(wish));
        }

        // Notify contact listener on active touching contacts that constrain initial velocity (P0-10).
        // Honor listener-overridden velocity directly on the first inner iteration so wall-run and
        // steep-slope overrides survive the first projection.
        let mut listener_override: Option<V> = None;
        if !scratch.constraints.planes.is_empty() {
            let pre_solve = wish;
            let mut solved_touching = solve_slide(
                &mut scratch.constraints,
                &mut scratch.uphill,
                &scratch.steep_constraints,
                wish,
                cfg.constraints,
            );

            let mut overridden = false;
            for &hit in &scratch.reduced {
                if !hit.confirmed()
                    || hit.contact.is_sensor
                    || !hit.contact.can_push_character
                    || hit.contact.separation > cfg.band()
                {
                    continue;
                }
                let is_peer = hit.contact.peer.is_some();
                let carry = match carrier_for(hit.contact.body, is_peer) {
                    Some(c) => c.total_velocity,
                    None => hit.contact.velocity,
                };
                let steep_active = cfg.steep(hit.contact.surface_normal)
                    && (pre_solve - carry).dot(hit.contact.surface_normal) <= 1e-4;
                if (pre_solve - carry).dot(hit.normal()) <= 1e-4 || steep_active {
                    let before = solved_touching;
                    listener.on_contact_solve(&hit.contact, pre_solve, &mut solved_touching);
                    finite(solved_touching.finite())?;
                    if solved_touching != before {
                        overridden = true;
                    }
                }
            }
            if overridden {
                let cleaned = solved_touching.clean();
                wish = cleaned;
                listener_override = Some(cleaned);
            }
        }

        // Inner constraint refinement loop when sweep hits immediately at safe == 0.
        let mut inner_budget = cfg.constraints;
        loop {
            let mut velocity = if let Some(ov) = listener_override.take() {
                ov
            } else {
                let mut v = solve_slide(
                    &mut scratch.constraints,
                    &mut scratch.uphill,
                    &scratch.steep_constraints,
                    wish,
                    cfg.constraints,
                );

                // When walking on a walkable ramp/curb (`travel.support.is_some()`, not jumping),
                // if a vertical wall blocks lateral motion, clamp the synthetic `on_slope` upward
                // velocity back onto the support plane so running into a wall on a ramp never rockets
                // the character straight up the wall into mid-air (P0-5).
                if let Some(sup) = travel.support
                    && cfg.up != V::ZERO
                {
                    let sup_carry = match carrier_for(sup.body, sup.peer.is_some()) {
                        Some(c) => c.total_velocity,
                        None => sup.velocity,
                    };
                    let wish_rel_up = (wish - sup_carry).dot(cfg.up);
                    let rel = (v - sup_carry).clean();
                    if wish_rel_up > 1e-4
                        && rel.dot(sup.surface_normal) > 1e-4
                        && rel.dot(cfg.up) > 1e-4
                    {
                        let grounded_vel = (if cfg.steep(sup.surface_normal) {
                            rel.lateral(cfg.up)
                        } else {
                            on_slope(rel, cfg.up, sup.surface_normal)
                        } + sup_carry)
                            .clean();
                        v = scratch.constraints.solve(grounded_vel);
                    }
                }
                v
            };
            if remaining <= cfg.min_time || (velocity == V::ZERO && travel.carrier.is_none()) {
                return Ok((position, velocity, exceeded));
            }
            let displacement = velocity * remaining;
            let rotation = scene.rotation();
            let ordinary = blocking(
                scene,
                listener,
                &scratch.ignored_contacts,
                position,
                rotation,
                displacement,
                0.,
                travel.support,
                Some(travel.dt),
                |hit| {
                    !constrained_overlap(hit, &scratch.reduced, cfg.band())
                        && (hit.contact.peer.is_some()
                            || travel
                                .carrier
                                .is_none_or(|carry| carry.surface.body != hit.contact.body))
                },
            )?;
            let mut first = ordinary.map(|hit| (hit, displacement, false));
            if let Some(carry) = travel.carrier {
                let frame = carry.motion.rewind(position, elapsed);
                let mut relative = carry.motion.rewind_delta(position, displacement, elapsed);
                if relative.length() <= cfg.tolerance * 0.001 + displacement.length() * 1e-5 {
                    relative = V::ZERO;
                }
                // Always apply carrier inverse rotation at elapsed (P2-3b).
                let carrier_rot = carry
                    .motion
                    .rotation_at(elapsed)
                    .inverse()
                    .compose(rotation);
                if let Some(hit) = blocking(
                    scene,
                    listener,
                    &scratch.ignored_contacts,
                    frame,
                    carrier_rot,
                    relative,
                    0.,
                    travel.support,
                    Some(travel.dt),
                    |hit| {
                        hit.contact.peer.is_none()
                            && hit.contact.body == carry.surface.body
                            && !constrained_overlap(hit, &scratch.reduced, cfg.band())
                    },
                )? && first.is_none_or(|(old, _, _)| {
                    hit.fraction
                        .total_cmp(&old.fraction)
                        .then(hit.contact.shape.raw().cmp(&old.contact.shape.raw()))
                        .is_lt()
                }) {
                    first = Some((hit, relative, true));
                }
            }
            let Some((mut hit, relative, in_carrier_frame)) = first else {
                return Ok((position.shifted(displacement), velocity, exceeded));
            };

            let safe = if in_carrier_frame {
                safe_fraction(cfg, hit, relative)
            } else {
                safe_fraction_refined(
                    cfg,
                    hit,
                    relative,
                    position,
                    rotation,
                    Some(travel.dt),
                    scene,
                    listener,
                    &scratch.ignored_contacts,
                )?
            };
            let prev_position = position;
            position = position.shifted(displacement * safe);
            let mut support = travel.support;
            if in_carrier_frame && let Some(carry) = travel.carrier {
                let at_hit = elapsed + (1. - elapsed) * hit.fraction;
                hit.contact = carry.motion.advance_contact(hit.contact, at_hit);
                support = support.map(|contact| carry.motion.advance_contact(contact, at_hit));
            }
            let mut hit = ledge_normal(cfg, hit, support);
            let is_peer = hit.contact.peer.is_some();
            // Non-carrier sweep hits already ran velocity adjustment, validate, and contact_settings
            // inside `blocking()`; carrier hits use the combined carrier arc velocity.
            let carry = match carrier_for(hit.contact.body, is_peer) {
                Some(c) => c.total_velocity,
                None => hit.contact.velocity,
            };
            hit.contact.velocity = carry;
            hit.contact.had_collision = true;
            active.record(hit.contact);
            record_impact(&mut scratch.impacts, hit, velocity);

            let prio = contact_priority(scene, hit.contact);
            let normal = hit.normal();
            // Mid-step dynamic knockback: unified eligibility + single-fire per BodyId per tick.
            if !scratch.knocked_bodies.contains(&hit.contact.body)
                && let Some(cand) = eval_knockback_candidate(cfg, scene, hit, carry, velocity)
            {
                let target_along = min_f32(
                    velocity.dot(cand.unit_normal) + cand.recoil_speed,
                    cfg.knockback.max_knockback_speed,
                );
                let delta = max_f32(target_along - wish.dot(cand.unit_normal), 0.0);
                if delta > 0.0 {
                    wish = (wish + cand.unit_normal * delta).clean();
                }
                scratch.knocked_bodies.push(hit.contact.body);
            }
            let plane_offset =
                dynamic_constraint_offset(cfg, scene, hit, carry, wish, &scratch.knocked_bodies);
            let raw_offset = normal.dot(carry);
            let effective_carry = if plane_offset < raw_offset {
                (carry + normal * (plane_offset - raw_offset)).clean()
            } else {
                carry
            };
            if !landed && landing(cfg, hit, velocity - effective_carry) {
                wish = on_slope(wish - effective_carry, cfg.up, hit.contact.surface_normal)
                    + effective_carry;
                landed = true;
            }
            record_steep_constraint(
                cfg,
                &mut scratch.steep_constraints,
                hit,
                effective_carry,
                prio,
            );
            let added = scratch.constraints.add(
                normal,
                plane_offset,
                prio,
                cfg.constraints,
                Some(velocity),
            );
            let solved_next = solve_slide(
                &mut scratch.constraints,
                &mut scratch.uphill,
                &scratch.steep_constraints,
                wish,
                cfg.constraints,
            );

            let mut adjusted = solved_next;
            listener.on_contact_solve(&hit.contact, velocity, &mut adjusted);
            finite(adjusted.finite())?;
            if adjusted != solved_next {
                let cleaned = adjusted.clean();
                wish = cleaned;
                velocity = cleaned;
                listener_override = Some(cleaned);
            } else {
                velocity = solved_next;
            }
            last_velocity = velocity;

            let moved_dist = position.difference(prev_position).length();
            remaining *= 1. - safe;
            if moved_dist > cfg.tolerance * 0.05 {
                last_blocker = Some((hit, carry, prio));
                break;
            }
            if !added
                && inner_budget > 0
                && normal.dot(velocity) >= plane_offset - 1e-5 * velocity.length()
            {
                // A duplicate grazing hit can become tangent after projection. Let the
                // next sweep validate that motion against the other fixtures.
                inner_budget -= 1;
                continue;
            }
            if inner_budget == 0 || !added {
                // Re-project tangentially using the moderated `plane_offset` instead of raw
                // `normal.dot(carry)` so iteration fallback never bypasses knockback caps (P0-2).
                let deficit = plane_offset - normal.dot(velocity);
                let projected = if deficit > 0. {
                    (velocity + normal * deficit).clean()
                } else {
                    V::ZERO
                };
                if projected == V::ZERO || projected.dot(normal) < plane_offset - 1e-4 {
                    return Ok((position, V::ZERO, exceeded));
                }
                return Ok((position, projected, exceeded));
            }
            inner_budget -= 1;
        }
    }
    Ok((position, last_velocity, exceeded))
}

fn record_impact<V: Vector, P: Copy>(impacts: &mut Vec<Impact<V, P>>, hit: Hit<V, P>, velocity: V) {
    if hit.confirmed() && !hit.contact.is_sensor {
        impacts.push(Impact {
            hit,
            velocity,
            order: impacts.len(),
        });
    }
}

fn landing<V: Vector, P: Copy>(cfg: Tuning<V>, hit: Hit<V, P>, relative: V) -> bool {
    walkable(cfg, hit) && relative.dot(cfg.up) < 0. && relative.dot(hit.normal()) < 0.
}
fn recovery_fraction(speed: f32, dt: f32) -> f32 {
    if speed == 0. || speed == 1. || dt == 1. / REFERENCE_HZ {
        speed
    } else {
        1. - baryx_foundation::math::powf(1. - speed, dt * REFERENCE_HZ)
    }
}

fn constrained_overlap<V: Vector, P: Copy>(
    hit: Hit<V, P>,
    contacts: &[Hit<V, P>],
    band: f32,
) -> bool {
    hit.status == CastStatus::InitialOverlap
        && hit.fraction == 0.
        && contacts.iter().any(|c| {
            c.key() == hit.key()
                && c.contact.can_push_character
                && c.contact.separation <= band
                && c.normal().dot(hit.normal()) > 0.9999
        })
}
#[allow(clippy::too_many_arguments)]
fn blocking<V: Vector, P: Position<V>, S: Scene<V, P>>(
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    ignored: &[ContactKey],
    position: P,
    rotation: S::Rotation,
    displacement: V,
    extra_radius: f32,
    support: Option<CharacterContact<V, P>>,
    dt: Option<f32>,
    mut include: impl FnMut(Hit<V, P>) -> bool,
) -> Result<Option<Hit<V, P>>> {
    if displacement == V::ZERO {
        return Ok(None);
    }
    let epsilon = displacement.length() * 1e-5;
    scene.cast(
        position,
        rotation,
        displacement,
        extra_radius,
        support,
        dt,
        listener,
        |hit| {
            !hit.contact.is_sensor
                && !ignored.contains(&hit.key())
                && include(hit)
                && displacement.dot(hit.normal()) < -epsilon
        },
    )
}

fn safe_fraction<V: Vector, P: Copy>(cfg: Tuning<V>, hit: Hit<V, P>, displacement: V) -> f32 {
    let approach = -hit.normal().dot(displacement);
    let fraction = if approach > 0. {
        hit.fraction - cfg.padding / approach
    } else {
        0.
    };
    max_f32(fraction, 0.)
}

/// Refines glancing pullbacks (`< 14.5 deg`) with an inflated sweep so grazing curved pillars
/// reaches within `padding` instead of halting early on a plane-approximation force-field (P1-6).
#[allow(clippy::too_many_arguments)]
fn safe_fraction_refined<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    hit: Hit<V, P>,
    displacement: V,
    position: P,
    rotation: S::Rotation,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    ignored: &[ContactKey],
) -> Result<f32> {
    let t_linear = safe_fraction(cfg, hit, displacement);
    let disp_len = displacement.length();
    let approach = -hit.normal().dot(displacement);
    if cfg.padding <= 0.
        || disp_len <= 0.
        || approach >= 0.25 * disp_len
        || (hit.fraction - t_linear) * disp_len <= 2.0 * cfg.padding
    {
        return Ok(t_linear);
    }
    let target_body = hit.contact.body;
    let target_shape = hit.contact.shape;
    let target_peer = hit.contact.peer;
    if let Some(inflated) = blocking(
        scene,
        listener,
        ignored,
        position,
        rotation,
        displacement,
        cfg.padding,
        None,
        dt,
        |h| {
            h.contact.peer == target_peer
                && (target_peer.is_some()
                    || (h.contact.body == target_body && h.contact.shape == target_shape))
        },
    )? && inflated.status == CastStatus::Hit
        && inflated.fraction > t_linear
    {
        return Ok(min_f32(inflated.fraction, hit.fraction));
    }
    Ok(t_linear)
}

#[allow(clippy::too_many_arguments)]
fn sweep_down<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    start: P,
    down: V,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    stair: bool,
) -> Result<Option<(P, Hit<V, P>)>> {
    let rotation = scene.rotation();
    let mut cast_pair = |extra: f32| -> Result<Option<(Hit<V, P>, bool)>> {
        let ordinary = blocking(
            scene,
            listener,
            &[],
            start,
            rotation,
            down,
            extra,
            None,
            dt,
            |hit| {
                hit.contact.peer.is_some()
                    || carrier.is_none_or(|carry| carry.surface.body != hit.contact.body)
            },
        )?;
        let mut best = ordinary.map(|hit| (hit, false));
        if let Some(carry) = carrier {
            let inv = carry.motion.rotation.inverse();
            if let Some(rel_hit) = blocking(
                scene,
                listener,
                &[],
                carry.motion.rewind(start, 1.),
                inv.compose(rotation),
                inv.apply(down),
                extra,
                None,
                dt,
                |hit| hit.contact.peer.is_none() && hit.contact.body == carry.surface.body,
            )? && best.is_none_or(|(old, _)| {
                rel_hit
                    .fraction
                    .total_cmp(&old.fraction)
                    .then(rel_hit.contact.shape.raw().cmp(&old.contact.shape.raw()))
                    .is_lt()
            }) {
                best = Some((rel_hit, true));
            }
        }
        Ok(best)
    };
    // Stair trials keep the inflated lip hit for the subsequent tread probe.
    // At short time steps the bare shape may still miss the lip entirely.
    // Prefer inflated down-sweep (`extra_convex_radius = padding`, P1-6) on genuine walkable
    // flat/sloped faces so landing on slopes keeps full normal padding clearance; fall back to
    // uninflated + lowered when already within padding or when lateral padding inflation grazes
    // a steep riser/ledge corner (`[padding * sin(max_slope), padding]` dead zone).
    if cfg.padding > 0.
        && let Some((mut hit, carried)) = cast_pair(cfg.padding)?
        && hit.confirmed()
        && hit.status == CastStatus::Hit
        && hit.fraction > 0.
        && ((walkable(cfg, hit) && hit.contact.normal.dot(hit.contact.surface_normal) >= 0.9999)
            || (stair && hit.contact.normal.dot(cfg.up) > 1e-3))
    {
        if carried && let Some(carry) = carrier {
            hit.contact = carry.motion.advance_contact(hit.contact, 1.);
        }
        hit.contact.separation = cfg.padding;
        return Ok(Some((start.shifted(down * hit.fraction), hit)));
    }
    let Some((mut hit, carried)) = cast_pair(0.)? else {
        return Ok(None);
    };
    if !hit.confirmed() {
        return Ok(None);
    }
    if carried && let Some(carry) = carrier {
        hit.contact = carry.motion.advance_contact(hit.contact, 1.);
    }
    Ok(Some(lowered(cfg, start, down, hit)))
}

fn lowered<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    start: P,
    down: V,
    mut hit: Hit<V, P>,
) -> (P, Hit<V, P>) {
    let down_len = down.length();
    let fraction = if down_len > 0. {
        max_f32(hit.fraction - cfg.padding / down_len, 0.)
    } else {
        0.
    };
    hit.contact.separation += (hit.fraction - fraction) * -hit.normal().dot(down);
    (start.shifted(down * fraction), hit)
}

fn walkable<V: Vector, P: Copy>(cfg: Tuning<V>, hit: Hit<V, P>) -> bool {
    hit.confirmed()
        && !hit.contact.is_sensor
        && !cfg.steep(hit.contact.surface_normal)
        && hit.contact.normal.dot(cfg.up) > 1e-3
}

fn same_ledge<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    face: CharacterContact<V, P>,
    edge: CharacterContact<V, P>,
) -> bool {
    face.shape == edge.shape
        && face.peer == edge.peer
        && edge.normal.dot(face.surface_normal) > 1e-3
        && edge.normal.dot(cfg.up) > 1e-3
        && edge
            .position
            .difference(face.position)
            .dot(face.surface_normal)
            .abs()
            <= cfg.tolerance
}

fn ledge_normal<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    mut hit: Hit<V, P>,
    previous: Option<CharacterContact<V, P>>,
) -> Hit<V, P> {
    if hit.confirmed()
        && cfg.steep(hit.contact.surface_normal)
        // A rounded edge has a changing normal as the capsule passes over it.
        // A flat steep face in a promoted groove must keep its blocking plane.
        && let Some(face) = previous.filter(|&face|same_ledge(cfg,face,hit.contact))
        && (hit.contact.normal.dot(hit.contact.surface_normal)<0.99999 || hit.contact.normal.dot(face.normal)<0.99999)
    {
        hit.contact.surface_normal = face.surface_normal;
    }
    hit
}

#[allow(clippy::too_many_arguments)]
fn floor<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    position: P,
    velocity: V,
    upward_intent: bool,
    departed: Option<Surface>,
    support: Option<CharacterContact<V, P>>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
) -> Result<Option<(P, CharacterContact<V, P>)>> {
    if cfg.up == V::ZERO || cfg.snap == V::ZERO {
        return Ok(None);
    }
    let Some((mut snapped, mut hit)) =
        sweep_down(cfg, position, cfg.snap, carrier, dt, scene, listener, false)?
    else {
        return Ok(None);
    };
    hit = ledge_normal(cfg, hit, support);
    if !walkable(cfg, hit) {
        return Ok(None);
    }
    // Rewind witness for velocity lookup if hit belonged to the carrier.
    let mut vel_contact = hit.contact;
    if let Some(carry) = carrier
        && vel_contact.peer.is_none()
        && vel_contact.body == carry.surface.body
    {
        vel_contact.position = carry.motion.rewind(vel_contact.position, 1.);
    }
    let base_vel = point_velocity(scene, vel_contact, dt)?;
    hit.contact.velocity =
        adjusted_contact_velocity(scene, listener, hit.contact, base_vel, dt)?.point_velocity;
    hit.contact.had_collision = true;
    if let Some(carry) =
        carrier.filter(|c| hit.contact.peer.is_none() && hit.contact.body == c.surface.body)
    {
        hit.contact.velocity = carry.total_velocity;
    } else if let Some(dt) = dt
        && hit.contact.peer.is_none()
        && scene.body_type(hit.contact.body) == Some(BodyType::Kinematic)
        && let Some(motion) = scene.step_motion(hit.contact.body, dt)?
    {
        let descent = motion.displacement(snapped, 1.).dot(cfg.up);
        if descent < 0. {
            snapped = snapped.shifted(cfg.up * descent);
            hit.contact = motion.advance_contact(hit.contact, 1.);
        }
    }

    let relative = velocity - hit.contact.velocity;
    finite(relative.finite())?;
    // Gate StickToFloor on character jump intent rather than target descent speed (P1-6),
    // while still refusing to re-snap immediately onto a platform the character just jumped off.
    let jumped_off_this = departed
        .is_some_and(|s| hit.contact.peer.is_none() && s.body == hit.contact.body)
        && relative.dot(cfg.up) > DEPART_DEADBAND;
    let upward_jump = upward_intent
        && relative.dot(cfg.up) > DEPART_DEADBAND
        && relative.dot(hit.normal()) > DEPART_DEADBAND;
    Ok(
        (cfg.in_support_band(hit.contact.separation) && !jumped_off_this && !upward_jump)
            .then_some((snapped, hit.contact)),
    )
}

pub(crate) fn stick_to_floor<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    active: &mut ActiveContacts<V, P>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
) -> Result<bool> {
    if state.velocity.dot(cfg.up) > DEPART_DEADBAND {
        return Ok(false);
    }
    let velocity = state.velocity + state.carry();
    let Some((position, contact)) = floor(
        cfg,
        state.position,
        velocity,
        velocity.dot(cfg.up) > DEPART_DEADBAND,
        state.departed,
        state.support,
        scene,
        listener,
        None,
        None,
    )?
    else {
        return Ok(false);
    };
    land(cfg, state, position, contact)?;
    active.record(contact);
    active.canonicalize();
    Ok(true)
}

/// Sliding horizontal sub-move for `WalkStairs` forward legs so stairwell side walls slide cleanly (P0-5).
#[allow(clippy::too_many_arguments)]
fn stairs_slide_forward<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    mut position: P,
    forward: V,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<P> {
    let rotation = scene.rotation();
    let mut remaining = 1.0_f32;
    scratch.constraints.clear();
    let mut wish = forward;
    for _ in 0..4 {
        let step_vec = scratch.constraints.solve(wish).lateral(cfg.up);
        let disp = step_vec * remaining;
        if disp.length() <= cfg.tolerance * 0.1 {
            break;
        }
        let ordinary = blocking(
            scene,
            listener,
            &[],
            position,
            rotation,
            disp,
            0.,
            None,
            dt,
            |hit| {
                hit.contact.peer.is_some()
                    || carrier.is_none_or(|carry| carry.surface.body != hit.contact.body)
            },
        )?;
        let mut first = ordinary.map(|hit| (hit, disp, false));
        if let Some(carry) = carrier {
            let inv = carry.motion.rotation.inverse();
            let rel_disp = inv.apply(disp);
            if let Some(rel_hit) = blocking(
                scene,
                listener,
                &[],
                carry.motion.rewind(position, 1.),
                inv.compose(rotation),
                rel_disp,
                0.,
                None,
                dt,
                |hit| hit.contact.peer.is_none() && hit.contact.body == carry.surface.body,
            )? && first.is_none_or(|(old, _, _)| {
                rel_hit
                    .fraction
                    .total_cmp(&old.fraction)
                    .then(rel_hit.contact.shape.raw().cmp(&old.contact.shape.raw()))
                    .is_lt()
            }) {
                first = Some((rel_hit, rel_disp, true));
            }
        }
        let Some((mut hit, rel_disp, carried)) = first else {
            return Ok(position.shifted(disp));
        };
        let safe = safe_fraction(cfg, hit, rel_disp);
        position = position.shifted(disp * safe);
        remaining *= 1. - safe;
        if carried && let Some(carry) = carrier {
            hit.contact = carry.motion.advance_contact(hit.contact, 1.);
        }
        let normal = hit.normal().lateral(cfg.up).unit();
        if normal == V::ZERO
            || !scratch.constraints.add(
                normal,
                0.,
                contact_priority(scene, hit.contact),
                cfg.constraints,
                Some(step_vec),
            )
        {
            break;
        }
        wish = step_vec;
    }
    Ok(position)
}

pub(crate) fn stairs<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    start: P,
    forward: V,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<Option<(P, Hit<V, P>)>> {
    stairs_impl(
        cfg, start, start, forward, None, None, scene, listener, scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn stairs_impl<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    start: P,
    climb_ref: P,
    forward: V,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<Option<(P, Hit<V, P>)>> {
    let forward = forward.lateral(cfg.up);
    if forward.length() <= cfg.tolerance {
        return Ok(None);
    }
    let rotation = scene.rotation();

    // 1. Lift straight up (respecting carrier frame & ceiling headroom).
    let up_hit = {
        let ordinary = blocking(
            scene,
            listener,
            &[],
            start,
            rotation,
            cfg.step_up,
            0.,
            None,
            dt,
            |hit| {
                hit.contact.peer.is_some()
                    || carrier.is_none_or(|carry| carry.surface.body != hit.contact.body)
            },
        )?;
        let mut best = ordinary.map(|h| (h, cfg.step_up));
        if let Some(carry) = carrier {
            let inv = carry.motion.rotation.inverse();
            let rel_up = inv.apply(cfg.step_up);
            if let Some(rel_hit) = blocking(
                scene,
                listener,
                &[],
                carry.motion.rewind(start, 1.),
                inv.compose(rotation),
                rel_up,
                0.,
                None,
                dt,
                |hit| hit.contact.peer.is_none() && hit.contact.body == carry.surface.body,
            )? && best.is_none_or(|(old, _)| rel_hit.fraction < old.fraction)
            {
                best = Some((rel_hit, rel_up));
            }
        }
        best
    };
    let lift = up_hit.map_or(cfg.step_up, |(hit, rel_up)| {
        cfg.step_up * safe_fraction(cfg, hit, rel_up)
    });
    if lift.dot(cfg.up) <= cfg.tolerance {
        return Ok(None);
    }
    let lifted = start.shifted(lift);

    // 2. Slide forward at lifted height (allows sliding along stairwell side walls, P0-5).
    let moved = stairs_slide_forward(cfg, lifted, forward, carrier, dt, scene, listener, scratch)?;
    let horiz_moved = moved.difference(lifted).lateral(cfg.up);
    if horiz_moved.length() <= cfg.tolerance * 0.5 {
        return Ok(None);
    }

    // 3. Sweep down onto the stair tread.
    let down = -lift + cfg.step_extra;
    let Some((position, mut hit)) =
        sweep_down(cfg, moved, down, carrier, dt, scene, listener, true)?
    else {
        return Ok(None);
    };
    let max_top = scene.foot_offset(cfg.up) + cfg.tolerance;
    let clears_top = |contact: CharacterContact<V, P>| {
        contact.position.difference(lifted).dot(cfg.up) <= max_top
    };
    if !clears_top(hit.contact) {
        return Ok(None);
    }

    // 4. Conditional step_forward_test ONLY when initial landing is steep (P0-5):
    // allows narrow 12 cm treads and curbs right next to walls while still climbing rounded lips.
    if !walkable(cfg, hit) && cfg.step_test > horiz_moved.length() {
        let probe_dir = horiz_moved.unit();
        let probe_moved = stairs_slide_forward(
            cfg,
            lifted,
            probe_dir * cfg.step_test,
            carrier,
            dt,
            scene,
            listener,
            scratch,
        )?;
        if probe_moved.difference(lifted).lateral(cfg.up).length() <= horiz_moved.length() {
            return Ok(None);
        }
        let Some((probe_position, face)) =
            sweep_down(cfg, probe_moved, down, carrier, dt, scene, listener, true)?
        else {
            return Ok(None);
        };
        if !walkable(cfg, face) || !clears_top(face.contact) {
            return Ok(None);
        }
        if probe_position.difference(start).dot(cfg.up) > cfg.tolerance
            && (same_ledge(cfg, face.contact, hit.contact) || face.contact.body == hit.contact.body)
        {
            hit.contact.surface_normal = face.contact.surface_normal;
        }
    }

    // 5. Minimum positive climb-gain guard (P1-8): never step horizontally or downward on flat ground.
    let climbed = position.difference(climb_ref).dot(cfg.up);
    if climbed <= 1.0e-4 {
        return Ok(None);
    }
    Ok(
        (walkable(cfg, hit) && cfg.in_support_band(hit.contact.separation))
            .then_some((position, hit)),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn swap_shape<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    mut candidate: Runtime<V, P>,
    active: Option<&mut ActiveContacts<V, P>>,
    max_penetration_depth: f32,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<Option<Runtime<V, P>>> {
    finite(max_penetration_depth.is_finite())?;
    check(max_penetration_depth >= 0.)?;
    scratch.ignored_contacts.clear();
    let mut temp_active = core::mem::replace(&mut scratch.temp_active, ActiveContacts::empty());
    temp_active.clear();
    let res = (|| -> Result<Option<Runtime<V, P>>> {
        let exceeded = gather_contacts(
            cfg,
            candidate.position,
            0.,
            None,
            None,
            dt,
            scene,
            listener,
            scratch,
            &mut temp_active,
        )?;
        if scratch.reduced.iter().any(|hit| {
            !hit.contact.is_sensor
                && hit.contact.can_push_character
                && hit.contact.separation < -max_penetration_depth
        }) {
            return Ok(None);
        }
        let old_ground = candidate
            .support
            .filter(|_| candidate.ground == GroundState::OnGround);
        let velocity = candidate.velocity + candidate.carry();
        let was_grounded = old_ground.is_some();
        candidate.detach();
        let initial_jumping = candidate.velocity.dot(cfg.up) > DEPART_DEADBAND;
        classify_ground(
            cfg,
            &mut candidate,
            velocity,
            was_grounded,
            initial_jumping,
            scene,
            scratch,
            None,
            &mut temp_active,
        );
        candidate.max_hits_exceeded = exceeded;
        if old_ground.is_none_or(|old| candidate.support.is_none_or(|new| old.body != new.body))
            || candidate.ground != GroundState::OnGround
        {
            candidate.velocity = (velocity - candidate.carry()).clean();
        }
        finite(candidate.velocity.finite() && (candidate.velocity + candidate.carry()).finite())?;
        temp_active.canonicalize();
        let Some(active) = active else {
            return Ok(None);
        };
        core::mem::swap(active, &mut temp_active);

        Ok(Some(candidate))
    })();
    scratch.temp_active = temp_active;
    res
}

#[allow(clippy::too_many_arguments)]
fn prepare_pushes<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    dt: f32,
    gravity: V,
    state: Runtime<V, P>,
    previous_support: Option<CharacterContact<V, P>>,
    scene: &impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) {
    scratch.pushes.clear();

    let budget = min_f64(cfg.max_strength as f64 * dt as f64, f32::MAX as f64) as f32;
    let gravity_len = gravity.length();
    let g_dir = if gravity_len > 0. {
        (gravity * (1.0 / gravity_len)).clean()
    } else {
        V::ZERO
    };

    // Determine whether we will emit a separate downward gravitational support weight impulse (P0-8).
    let weight_push = if state.ground == GroundState::OnGround
        && let Some(support) = state.support
        && support.peer.is_none()
        && support.can_receive_impulses
        && gravity_len > 0.
        && scene.body_type(support.body) == Some(BodyType::Dynamic)
    {
        // Only sleeping supports may omit a stationary load.

        let settled_at_rest = previous_support.is_some_and(|prev| {
            prev.peer.is_none()
                && prev.body == support.body
                && prev.position.difference(support.position).length() <= cfg.tolerance
        }) && state.velocity.length() <= 1e-3
            && scene.is_body_awake(support.body) == Some(false);
        let normal_dot_g = support.surface_normal.dot(g_dir);
        if !settled_at_rest && normal_dot_g < 0. {
            let mass = 1.0 / cfg.inverse_mass;
            let impulse = (gravity * (-mass * normal_dot_g * dt)).clean();
            if impulse.finite() && impulse != V::ZERO {
                Some(Push {
                    body: support.body,
                    point: support.position,
                    impulse,
                })
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    scratch.push_candidates.clear();
    scratch
        .impacts
        .sort_unstable_by_key(|impact| (impact.hit.contact.body.raw(), impact.order));
    for impacts in scratch
        .impacts
        .chunk_by(|lhs, rhs| lhs.hit.contact.body == rhs.hit.contact.body)
    {
        let mut strongest: Option<(f32, Push<V, P>)> = None;
        for &Impact { hit, velocity, .. } in impacts {
            let contact = hit.contact;
            if contact.peer.is_some() || contact.is_sensor || !contact.can_receive_impulses {
                continue;
            }
            let normal = hit.normal().unit();
            if normal == V::ZERO {
                continue;
            }
            let Some(inverse_mass) = scene.inverse_mass(contact.body, contact.position, normal)
            else {
                continue;
            };
            if inverse_mass <= 0. {
                continue;
            }
            // Both sides of the closing speed must refer to the same point.
            // The rider follows a chord, not the instantaneous velocity of the foot.
            let other = if state.ground == GroundState::OnGround
                && state
                    .support
                    .is_some_and(|s| s.peer.is_none() && s.body == contact.body)
            {
                state.carry()
            } else {
                scene.contact_velocity(contact).unwrap_or(V::ZERO)
            };
            let pen = max_f32(-contact.separation - cfg.tolerance, 0.);
            let pen_speed = if pen > 0. {
                min_f32(pen * PENETRATION_PUSH_RATE, 2.)
            } else {
                0.
            };
            let closing_speed = (other - velocity).dot(normal) + pen_speed;
            let impulse_mag = closing_speed / (inverse_mass + cfg.inverse_mass);
            if !impulse_mag.is_finite() || impulse_mag <= 0. {
                continue;
            }
            let mut impulse_vec = (-normal * impulse_mag).clean();
            if g_dir != V::ZERO {
                let down_comp = impulse_vec.dot(g_dir);
                if down_comp > 0. {
                    impulse_vec = (impulse_vec - g_dir * down_comp).clean();
                }
            }
            let mag = impulse_vec.length();
            if mag > 0. && mag.is_finite() && strongest.is_none_or(|(old, _)| mag > old) {
                strongest = Some((
                    mag,
                    Push {
                        body: contact.body,
                        point: contact.position,
                        impulse: impulse_vec,
                    },
                ));
            }
        }
        if let Some(candidate) = strongest {
            scratch.push_candidates.push(candidate);
        }
    }

    // Fair proportional budget distribution instead of BodyId-order starvation (P0-8).
    let total: f32 = scratch.push_candidates.iter().map(|(m, _)| *m).sum();
    let scale = if total > budget && total > 0. {
        budget / total
    } else {
        1.0
    };
    for &(_, mut push) in &scratch.push_candidates {
        if scale < 1.0 {
            push.impulse = (push.impulse * scale).clean();
        }
        if push.impulse != V::ZERO && push.impulse.finite() {
            scratch.pushes.push(push);
        }
    }
    if let Some(weight) = weight_push {
        scratch.pushes.push(weight);
    }
}

/// Applies bidirectional dynamic-body knockback recoil velocity and sweep-validated bounded
/// separation displacement when fast or heavy dynamic bodies strike the character.
///
/// Returns `true` when departure/platform carry inheritance has already been folded into world
/// `state.velocity` so `step()` never double-adds `inherited`.
#[allow(clippy::too_many_arguments)]
fn apply_dynamic_knockback<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    dt: f32,
    state: &mut Runtime<V, P>,
    pre_hit_world_vel: V,
    pre_hit_carry: V,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<bool> {
    let kb = cfg.knockback;
    if !kb.enable_dynamic_knockback || kb.max_knockback_speed <= 0.0 || kb.mass_ratio_scale <= 0.0 {
        return Ok(false);
    }
    let was_grounded = state.ground == GroundState::OnGround;
    let carry_base = pre_hit_carry;
    let current_world_vel = pre_hit_world_vel;
    let mut next_world_vel = current_world_vel;
    let mut total_sep = V::ZERO;
    let mut any_knocked = false;

    // Pass 1: Touching / penetrating dynamic bodies already gathered in `scratch.reduced`.
    for i in 0..scratch.reduced.len() {
        let hit = scratch.reduced[i];
        let contact = hit.contact;
        if contact.separation > cfg.band() || scratch.knocked_bodies.contains(&contact.body) {
            continue;
        }
        let Some(cand) =
            eval_knockback_candidate(cfg, scene, hit, contact.velocity, current_world_vel)
        else {
            continue;
        };
        let target_along = min_f32(
            current_world_vel.dot(cand.unit_normal) + cand.recoil_speed,
            kb.max_knockback_speed,
        );
        let delta = max_f32(target_along - next_world_vel.dot(cand.unit_normal), 0.0);
        if delta > 0.0 && delta.is_finite() {
            next_world_vel = (next_world_vel + cand.unit_normal * delta).clean();
            any_knocked = true;
        }
        let pen = max_f32(-contact.separation + cfg.padding, 0.0);
        if pen > cfg.tolerance {
            let existing_sep = total_sep.dot(cand.unit_normal);
            if pen > existing_sep {
                total_sep = (total_sep + cand.unit_normal * (pen - existing_sep)).clean();
            }
        }
        scratch.knocked_bodies.push(contact.body);
        record_impact(&mut scratch.impacts, hit, current_world_vel);
    }

    // Pass 2: Predictive relative sweep against fast approaching dynamic bodies (including
    // thin high-speed projectiles outside `cfg.margin()` that would otherwise skip a stationary
    // character in one tick).
    let search_margin = max_f32(
        cfg.margin(),
        min_f32(
            max_f32(kb.max_knockback_speed * 4.0, 120.0) * dt,
            max_f32(kb.max_knockback_speed * dt * 4.0, 4.0),
        ),
    );
    scene.dynamic_candidates(state.position, search_margin, &mut scratch.dynamic_hits)?;
    sort_hits_canonical(&mut scratch.dynamic_hits);
    let rotation = scene.rotation();
    for i in 0..scratch.dynamic_hits.len() {
        let raw = scratch.dynamic_hits[i];
        let body = raw.contact.body;
        if raw.contact.peer.is_some()
            || raw.contact.is_sensor
            || scratch.ignored_contacts.contains(&raw.key())
            || scratch.knocked_bodies.contains(&body)
            || scratch.dynamic_hits[..i]
                .iter()
                .any(|prev| prev.contact.body == body)
        {
            continue;
        }
        let Some(evaluated) = evaluate_contact(scene, listener, raw, Some(dt))? else {
            continue;
        };
        if !evaluated.contact.can_push_character {
            continue;
        }
        let body_vel = evaluated.contact.velocity;
        if body_vel.length() < kb.min_impact_speed {
            continue;
        }
        let rel_disp = ((current_world_vel - body_vel) * dt).clean();
        let rel_len = rel_disp.length();
        if rel_len <= cfg.tolerance
            || evaluated.contact.separation > rel_len + cfg.band() + cfg.tolerance
        {
            continue;
        }
        let Some(sweep_hit) = blocking(
            scene,
            listener,
            &scratch.ignored_contacts,
            state.position,
            rotation,
            rel_disp,
            0.0,
            None,
            Some(dt),
            |h| h.contact.peer.is_none() && h.contact.body == body,
        )?
        else {
            continue;
        };
        let Some(cand) = eval_knockback_candidate(
            cfg,
            scene,
            sweep_hit,
            sweep_hit.contact.velocity,
            current_world_vel,
        ) else {
            continue;
        };
        let target_along = min_f32(
            current_world_vel.dot(cand.unit_normal) + cand.recoil_speed,
            kb.max_knockback_speed,
        );
        let delta = max_f32(target_along - next_world_vel.dot(cand.unit_normal), 0.0);
        if delta > 0.0 && delta.is_finite() {
            next_world_vel = (next_world_vel + cand.unit_normal * delta).clean();
            any_knocked = true;
        }
        scratch.knocked_bodies.push(body);
        record_impact(&mut scratch.impacts, sweep_hit, current_world_vel);
    }

    let mut total_dv = (next_world_vel - current_world_vel).clean();
    let dv_len = total_dv.length();
    if dv_len > kb.max_knockback_speed && dv_len > 0.0 {
        total_dv = (total_dv * (kb.max_knockback_speed / dv_len)).clean();
        next_world_vel = (current_world_vel + total_dv).clean();
    }

    let sep_len = total_sep.length();
    let max_sep = max_f32(kb.max_knockback_speed * dt, cfg.padding * 2.0);
    if sep_len > 0.0 && sep_len.is_finite() {
        let clamped_sep = if sep_len > max_sep {
            (total_sep * (max_sep / sep_len)).clean()
        } else {
            total_sep
        };
        let safe_delta = if let Some(blocker) = blocking(
            scene,
            listener,
            &scratch.ignored_contacts,
            state.position,
            rotation,
            clamped_sep,
            0.0,
            None,
            Some(dt),
            |_| true,
        )? {
            let safe = safe_fraction_refined(
                cfg,
                blocker,
                clamped_sep,
                state.position,
                rotation,
                Some(dt),
                scene,
                listener,
                &scratch.ignored_contacts,
            )?;
            (clamped_sep * safe).clean()
        } else {
            clamped_sep
        };
        state.position = state.position.shifted(safe_delta);
    }

    if !any_knocked && total_dv == V::ZERO {
        return Ok(false);
    }
    if was_grounded {
        let rel_after = (next_world_vel - carry_base).clean();
        if cfg.up != V::ZERO && rel_after.dot(cfg.up) > DEPART_DEADBAND {
            state.velocity = next_world_vel;
            state.detach();
            Ok(true)
        } else {
            state.velocity = rel_after;
            Ok(false)
        }
    } else {
        state.velocity = next_world_vel;
        Ok(true)
    }
}

/// Fills a fixed-size stack buffer with deterministic candidate clearance offsets within
/// `max_offset`, sorted ascending by distance (with canonical coordinate tie-breaking).
pub(crate) fn generate_clearance_offsets<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    rotation: impl Rotation<V>,
    max_offset: f32,
    blocking_hits: &[Hit<V, P>],
    out: &mut [V; 64],
) -> usize {
    let mut len = 0usize;
    let max_sq = (max_offset + 1.0e-5) * (max_offset + 1.0e-5);
    let mut push_candidate = |v: V| {
        let v = v.clean();
        let d2 = v.length_squared();
        if !v.finite() || d2 <= 1.0e-10 || d2 > max_sq || len >= out.len() {
            return;
        }
        if out[..len]
            .iter()
            .any(|&old| (old - v).length_squared() <= 1.0e-7)
        {
            return;
        }
        out[len] = v;
        len += 1;
    };

    // 1. Contact-guided depenetration hints from the failed centered shape check.
    let mut sum_hint = V::ZERO;
    let mut blocker_dirs = 0usize;
    for &hit in blocking_hits {
        if hit.contact.is_sensor || !hit.contact.can_push_character || hit.contact.separation >= 0.0
        {
            continue;
        }
        let n = hit.normal().unit();
        if n == V::ZERO {
            continue;
        }
        let depth = -hit.contact.separation + cfg.tolerance;
        sum_hint = (sum_hint + n * depth).clean();
        if blocker_dirs < 4 {
            let lat = if cfg.up == V::ZERO {
                n
            } else {
                n.lateral(cfg.up).unit()
            };
            if lat != V::ZERO {
                let d_exact = min_f32(depth, max_offset);
                push_candidate(lat * d_exact);
                for frac in [0.5_f32, 1.0] {
                    push_candidate(lat * (max_offset * frac));
                }
                blocker_dirs += 1;
            }
        }
    }
    let hint_len = sum_hint.length();
    if hint_len > 1.0e-5 {
        let clamped = if hint_len > max_offset {
            sum_hint * (max_offset / hint_len)
        } else {
            sum_hint
        };
        push_candidate(clamped);
        if cfg.up != V::ZERO {
            let lat = clamped.lateral(cfg.up);
            if lat.length_squared() > 1.0e-10 {
                push_candidate(lat);
            }
        }
    }

    // 2. Canonical orthonormal lateral ring lattice + upward vertical offsets.
    let (a, b) = V::ortho_basis(rotation.inverse().apply(cfg.up));
    let (t1, t2) = (rotation.apply(a), rotation.apply(b));
    let diag = core::f32::consts::FRAC_1_SQRT_2;
    let mut dirs = [V::ZERO; 10];
    let mut dir_count = 0usize;
    if t1 != V::ZERO {
        dirs[dir_count] = t1;
        dir_count += 1;
        dirs[dir_count] = -t1;
        dir_count += 1;
    }
    if t2 != V::ZERO {
        dirs[dir_count] = t2;
        dir_count += 1;
        dirs[dir_count] = -t2;
        dir_count += 1;
        if t1 != V::ZERO {
            for (sx, sy) in [(1.0_f32, 1.0_f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                dirs[dir_count] = (t1 * (sx * diag) + t2 * (sy * diag)).unit();
                dir_count += 1;
            }
        }
    }
    for frac in [0.25_f32, 0.5, 0.75, 1.0] {
        let r = max_offset * frac;
        for &dir in &dirs[..dir_count] {
            push_candidate(dir * r);
        }
    }
    if cfg.up != V::ZERO {
        for frac in [0.25_f32, 0.5, 1.0] {
            push_candidate(cfg.up * (max_offset * frac));
        }
        if t1 != V::ZERO && t2 == V::ZERO {
            // 2D platformer: also include diagonal up-and-away steps.
            for frac in [0.5_f32, 1.0] {
                let r = max_offset * frac;
                push_candidate((t1 * diag + cfg.up * diag) * r);
                push_candidate((-t1 * diag + cfg.up * diag) * r);
            }
        }
    }

    out[..len].sort_unstable_by(|a, b| {
        a.length_squared()
            .total_cmp(&b.length_squared())
            .then_with(|| a.total_cmp_coords(*b))
    });
    len
}

fn sweep_reached<V: Vector, P: Copy>(cfg: Tuning<V>, dist: f32, hit: Option<Hit<V, P>>) -> bool {
    let Some(h) = hit else {
        return true;
    };
    if dist <= 0.0 {
        return true;
    }
    let tol_frac = min_f32(cfg.tolerance / dist, 1.0e-3);
    h.fraction >= 1.0 - tol_frac
}

/// Checks whether displacing the active shape from `start` by `offset` is collision-free
/// using world-meter tolerance derived from `cfg.tolerance` (preventing long sweeps from
/// clipping thin walls).
pub(crate) fn can_reach_offset<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    start: P,
    offset: V,
    scene: &mut S,
) -> Result<bool> {
    let dist = offset.length();
    if dist <= cfg.tolerance * 1.0e-3 {
        return Ok(true);
    }
    let mut listener = crate::state::DefaultContactListener;
    let rotation = scene.rotation();
    let hit = blocking(
        scene,
        &mut listener,
        &[],
        start,
        rotation,
        offset,
        0.0,
        None,
        None,
        |_| true,
    )?;
    Ok(sweep_reached(cfg, dist, hit))
}

/// Verifies collision-free reachability for a stance switch along the true geometric center
/// and foot-alignment displacement (preventing shapes with shifted local centers or offsets
/// from teleporting across thin walls).
///
/// `check_sweep(use_target_shape, start, delta)` tests a single collision-free sweep leg.
pub(crate) fn can_reach_shape_switch<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    orig_pos: P,
    candidate_pos: P,
    total_center_disp: V,
    mut check_sweep: impl FnMut(bool, P, V) -> Result<bool>,
) -> Result<bool> {
    if total_center_disp.length() <= cfg.tolerance * 1.0e-3 {
        return Ok(true);
    }
    if cfg.up == V::ZERO {
        return check_sweep(false, orig_pos, total_center_disp);
    }
    let disp_lat = total_center_disp.lateral(cfg.up);
    let disp_up_mag = total_center_disp.dot(cfg.up);
    let disp_up = (cfg.up * disp_up_mag).clean();

    // Primary path: lateral slide first (clears overhead lips while crouched), then vertical
    // shift (uses the target shape when shifting downward so crouching on a floor does not hit
    // the floor with the taller standing shape).
    if check_sweep(false, orig_pos, disp_lat)? {
        let mid_pos = orig_pos.shifted(disp_lat);
        let vert_ok = if disp_up_mag >= 0.0 {
            check_sweep(false, mid_pos, disp_up)?
        } else {
            let target_start = candidate_pos.shifted(-disp_up);
            check_sweep(true, target_start, disp_up)?
        };
        if vert_ok {
            return Ok(true);
        }
    }
    // Fallback for diagonal upward clearance offsets (e.g., stepping up and over a low lip):
    if disp_lat != V::ZERO && disp_up_mag > 0.0 {
        return check_sweep(false, orig_pos, total_center_disp);
    }
    Ok(false)
}

/// Deterministic 4-stage ledge / mantle query helper (zero heap allocations).
///
/// 1. Sweeps forward for a steep wall face within `settings.forward_reach`.
/// 2. Probes ceiling headroom and downward past the wall lip to locate a walkable top surface in
///    `[min_ledge_height, max_ledge_height]`.
/// 3. Re-probes walkable support & foot coverage at `stand_inset` and computes `stand_position`.
/// 4. Validates overhead ceiling sweep, horizontal lip sweep, and standing shape fit.
pub(crate) fn probe_ledge<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    state: Runtime<V, P>,
    forward: V,
    settings: LedgeProbeSettings,
    scene: &mut S,
    scratch: &mut Scratch<V, P>,
) -> Result<Option<LedgeHit<V, P>>> {
    let settings = settings.validate()?;
    finite(forward.finite())?;
    if cfg.up == V::ZERO {
        return Ok(None);
    }
    let dir = forward.lateral(cfg.up).unit();
    if dir == V::ZERO {
        return Ok(None);
    }
    let up = cfg.up;
    let start = state.position;
    let rotation = scene.rotation();
    let mut listener = crate::state::DefaultContactListener;

    // 1. Forward wall sweep.
    let Some(wall_hit) = blocking(
        scene,
        &mut listener,
        &[],
        start,
        rotation,
        dir * settings.forward_reach,
        0.0,
        None,
        None,
        |_| true,
    )?
    else {
        return Ok(None);
    };
    if !wall_hit.confirmed() || !cfg.steep(wall_hit.contact.surface_normal) {
        return Ok(None);
    }
    let mut wall_normal = wall_hit.contact.surface_normal.lateral(up).unit();
    if wall_normal == V::ZERO {
        wall_normal = wall_hit.normal().lateral(up).unit();
    }
    if wall_normal == V::ZERO || wall_normal.dot(dir) >= -1.0e-3 {
        return Ok(None);
    }
    let into_wall = -wall_normal;

    // 2. Ceiling cap + downward top-surface cast past the wall lip.
    let foot_offset = scene.foot_offset(up);
    let shape_center = scene.shape_center();
    let shape_horiz = shape_center.lateral(up);
    let wall_from_start_horiz = wall_hit.contact.position.difference(start).lateral(up);
    let wall_from_shape_horiz = (wall_from_start_horiz - shape_horiz).clean();
    let inset = max_f32(settings.top_inset, 0.02);
    let probe_horiz = (wall_from_start_horiz + into_wall * inset).clean();
    let probe_radius = 0.01_f32;
    let probe_margin = max_f32(cfg.tolerance * 4.0, 0.02);

    // Probe upward from the character's shape center so a thin high ceiling (e.g. y = 1.7)
    // clamps the Stage 2 downward start below the ceiling instead of landing on top of it,
    // while adding `probe_margin` so a ledge at exact `max_ledge_height` has `fraction > 0`.
    let desired_top_h = settings.max_ledge_height + probe_margin;
    let mut probe_top_h = desired_top_h;
    let mid_h = shape_center.dot(up);
    let up_target_h = foot_offset + desired_top_h + probe_radius;
    let up_dist = up_target_h - mid_h;
    if up_dist > cfg.tolerance {
        let up_origin = start.shifted(shape_horiz + up * mid_h);
        if let Some(ceil_hit) = scene.probe_sphere(up_origin, up * up_dist)?
            && ceil_hit.confirmed()
            && ceil_hit.status != CastStatus::InitialOverlap
            && ceil_hit.contact.surface_normal.dot(up) < -0.1
        {
            let ceil_y = ceil_hit.contact.position.difference(start).dot(up) - foot_offset;
            let ceil_cap = ceil_y - probe_radius - cfg.tolerance;
            probe_top_h = min_f32(probe_top_h, ceil_cap);
        }
    }
    if probe_top_h < settings.min_ledge_height {
        return Ok(None);
    }

    let ledge_slope_cos = match settings.max_ledge_slope_angle {
        Some(angle) => Tuning::<V>::new_slope(angle)?,
        None => cfg.slope_cos,
    };

    // Sample downward starting from `probe_top_h`; step down if an overhang starting only past
    // the wall face causes InitialOverlap or hits a surface above `max_ledge_height`.
    let height_span = max_f32(probe_top_h - settings.min_ledge_height, 0.0);
    let mut top_hit: Option<Hit<V, P>> = None;
    for frac in [1.0_f32, 0.72, 0.45] {
        let probe_h = settings.min_ledge_height + height_span * frac;
        let down_len = (probe_h - settings.min_ledge_height) + 0.05 + probe_radius;
        if down_len <= 0.02 {
            continue;
        }
        let probe_origin = start.shifted(probe_horiz + up * (foot_offset + probe_h + probe_radius));
        let Some(candidate) = scene.probe_sphere(probe_origin, -up * down_len)? else {
            break;
        };
        if !candidate.confirmed() {
            continue;
        }
        if candidate.status == CastStatus::InitialOverlap || candidate.fraction <= 1.0e-5 {
            continue;
        }
        let cand_h = candidate.contact.position.difference(start).dot(up) - foot_offset;
        if cand_h > settings.max_ledge_height + cfg.tolerance {
            continue;
        }
        top_hit = Some(candidate);
        break;
    }
    let Some(ledge) = top_hit else {
        return Ok(None);
    };

    let ledge_point = ledge.contact.position;
    let ledge_normal = ledge.contact.surface_normal.unit();
    let ledge_up_dot = ledge_normal.dot(up);
    if ledge_up_dot <= 1.0e-3 || ledge_up_dot < ledge_slope_cos {
        return Ok(None);
    }
    let ledge_height = ledge_point.difference(start).dot(up) - foot_offset;
    if ledge_height < settings.min_ledge_height - cfg.tolerance
        || ledge_height > settings.max_ledge_height + cfg.tolerance
    {
        return Ok(None);
    }

    // 3. Re-probe downward support AT the final horizontal `stand_inset` (plus back-foot
    // coverage) to reject narrow knife ledges and obtain exact uphill/downhill surface height.
    let horiz_extent = scene.directional_extent(into_wall);
    let stand_inset = max_f32(settings.top_inset, horiz_extent + cfg.padding);
    let stand_world_horiz = (wall_from_start_horiz + into_wall * stand_inset).clean();
    let max_slope_tan = sqrt_f32(max_f32(1.0 - ledge_slope_cos * ledge_slope_cos, 0.0))
        / max_f32(ledge_slope_cos, 1.0e-3);
    let probe_support_at =
        |scene: &mut S, target_horiz: V, dist_from_lip: f32| -> Result<Option<(f32, f32)>> {
            let max_rise = dist_from_lip * max_slope_tan + 0.05;
            let top_h = min_f32(
                probe_top_h,
                max_f32(
                    ledge_height + max_rise + probe_margin,
                    settings.min_ledge_height + probe_margin,
                ),
            );
            let min_h = max_f32(
                settings.min_ledge_height - cfg.tolerance,
                ledge_height - max_rise - 0.05,
            );
            for &h_start in &[
                top_h,
                min_f32(top_h, ledge_height + max_rise * 0.5 + probe_margin),
            ] {
                if h_start <= min_h {
                    continue;
                }
                let down_len = (h_start - min_h) + 0.05 + probe_radius;
                let origin =
                    start.shifted(target_horiz + up * (foot_offset + h_start + probe_radius));
                let Some(cand) = scene.probe_sphere(origin, -up * down_len)? else {
                    return Ok(None);
                };
                if !cand.confirmed()
                    || cand.status == CastStatus::InitialOverlap
                    || cand.fraction <= 1.0e-5
                {
                    continue;
                }
                let n = cand.contact.surface_normal.unit();
                let n_up = n.dot(up);
                if n_up <= 1.0e-3 || n_up < ledge_slope_cos {
                    return Ok(None);
                }
                let h = cand.contact.position.difference(start).dot(up) - foot_offset;
                if h < settings.min_ledge_height - cfg.tolerance
                    || h > settings.max_ledge_height + cfg.tolerance
                    || abs_f32(h - ledge_height) > max_rise + 0.05 + cfg.tolerance
                {
                    return Ok(None);
                }
                return Ok(Some((h, n_up)));
            }
            Ok(None)
        };

    let inset_delta = max_f32(stand_inset - inset, 0.0);
    let Some((stand_h, stand_up_dot)) = probe_support_at(scene, stand_world_horiz, inset_delta)?
    else {
        return Ok(None);
    };
    let back_foot_inset = horiz_extent * 0.35;
    let back_foot_horiz = (stand_world_horiz + into_wall * back_foot_inset).clean();
    if probe_support_at(scene, back_foot_horiz, inset_delta + back_foot_inset)?.is_none() {
        return Ok(None);
    }

    let slope_clearance = (horiz_extent + cfg.padding) / max_f32(stand_up_dot, 0.25) - horiz_extent;
    let stand_lift = stand_h + max_f32(slope_clearance, cfg.padding);
    let sweep_lift = max_f32(ledge_height + cfg.padding, stand_lift);
    let stand_horiz = (wall_from_shape_horiz + into_wall * stand_inset).clean();
    let stand_position = start.shifted(stand_horiz + up * stand_lift);

    // 4. Overhead ceiling sweep + horizontal mantle sweep + settle + standing shape fit test.
    let mut clearance_ok = true;
    if clearance_ok {
        let lift_delta = up * sweep_lift;
        let up_blocked = blocking(
            scene,
            &mut listener,
            &[],
            start,
            rotation,
            lift_delta,
            0.0,
            None,
            None,
            |_| true,
        )?;
        if !sweep_reached(cfg, sweep_lift, up_blocked) {
            clearance_ok = false;
        }
    }
    if clearance_ok {
        let lifted = start.shifted(up * sweep_lift);
        let horiz_dist = stand_horiz.length();
        let horiz_blocked = blocking(
            scene,
            &mut listener,
            &[],
            lifted,
            rotation,
            stand_horiz,
            0.0,
            None,
            None,
            |_| true,
        )?;
        if !sweep_reached(cfg, horiz_dist, horiz_blocked) {
            clearance_ok = false;
        }
    }
    if clearance_ok && sweep_lift > stand_lift + cfg.tolerance {
        let drop_dist = sweep_lift - stand_lift;
        let above_stand = start.shifted(stand_horiz + up * sweep_lift);
        let drop_blocked = blocking(
            scene,
            &mut listener,
            &[],
            above_stand,
            rotation,
            -up * drop_dist,
            0.0,
            None,
            None,
            |_| true,
        )?;
        if !sweep_reached(cfg, drop_dist, drop_blocked) {
            clearance_ok = false;
        }
    }
    if clearance_ok {
        scratch.hits.clear();
        scene.contacts(stand_position, cfg.tolerance, None, &mut scratch.hits)?;
        if scratch.hits.iter().any(|h| {
            !h.contact.is_sensor
                && h.contact.can_push_character
                && h.contact.separation < -settings.max_penetration_depth
        }) {
            clearance_ok = false;
        }
    }

    if !clearance_ok && settings.require_clearance {
        return Ok(None);
    }
    Ok(Some(LedgeHit {
        body: ledge.contact.body,
        shape: ledge.contact.shape,
        ledge_point,
        ledge_normal,
        wall_normal,
        stand_position,
        clearance_ok,
    }))
}
