use crate::state::{
    ActiveContacts, CharacterContact, CharacterContactListener, GroundState, Position, Result,
    Runtime, Surface, Tuning, UpdateSettings, Vector, check, finite,
};
use alloc::vec::Vec;
use baryx_core::solver_sets::BodyType;
use baryx_foundation::{
    error::PhysicsError,
    id::BodyId,
    math::{max_f32, min_f32, min_f64},
};

#[cfg(all(test, feature = "2d"))]
mod tests;

const DEPART_DEADBAND: f32 = 1.0e-4;
const GROUND_AVG_MIN_COS: f32 = 0.087_155_74; // cos(85 deg)
const PRIO_DYNAMIC: u8 = 0;
const PRIO_KINEMATIC: u8 = 1;
const PRIO_STATIC: u8 = 2;
const PENETRATION_PUSH_FACTOR: f32 = 0.2;

type ContactKey = (bool, u64, u64, u64, u32);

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

    fn key(self) -> ContactKey {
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

pub(crate) trait Scene<V: Vector, P: Position<V>> {
    type Rotation: Rotation<V>;

    fn rotation(&self) -> Self::Rotation;
    fn foot_offset(&self, up: V) -> f32;
    fn shape_mid_up(&self, up: V) -> f32;
    fn shape_radius(&self) -> f32;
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
    fn cast(
        &mut self,
        position: P,
        rotation: Self::Rotation,
        delta: V,
        extra_radius: f32,
        support: Option<CharacterContact<V, P>>,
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
    fn predicted_contact_velocity(
        &self,
        contact: CharacterContact<V, P>,
        dt: f32,
    ) -> Result<Option<V>>;
    fn contact_velocity(&self, contact: CharacterContact<V, P>) -> Option<V>;
    fn conveyor_velocity(&self, contact: CharacterContact<V, P>) -> V;
    fn body_type(&self, body: BodyId) -> Option<BodyType>;
    fn is_body_awake(&self, body: BodyId) -> Option<bool>;
    fn inverse_mass(&self, body: BodyId, point: P, direction: V) -> Option<f32>;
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
                if self.entries[i].normal.dot(self.entries[j].normal) < -0.99
                    && self.entries[i].offset + self.entries[j].offset > 1e-4
                {
                    return self.solve_infeasible_fallback(wish);
                }
            }
        }
        let exact = V::solve(&self.planes, wish);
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
        if velocity.length() > bound {
            return false;
        }
        self.entries.iter().all(|c| {
            let scale = 1.0 + c.offset.abs() + wish_len;
            c.normal.dot(velocity) >= c.offset - 1e-4 * scale
        })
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
                    && local[i].normal.dot(local[j].normal) < -0.99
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
        for _ in 0..16 {
            let mut changed = false;
            for c in &local[..count] {
                let deficit = c.offset - c.normal.dot(v);
                if deficit > 0. {
                    v = (v + c.normal * deficit).clean();
                    changed = true;
                }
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
    reduced: Vec<Hit<V, P>>,
    carrier_hits: Vec<Hit<V, P>>,
    ignored_contacts: Vec<ContactKey>,
    constraints: Constraints<V>,
    steep_constraints: Constraints<V>,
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
            ignored_contacts: Vec::new(),
            constraints: Constraints::default(),
            steep_constraints: Constraints::default(),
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
    velocity: V,
    conveyor: V,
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

fn evaluate_contact<V: Vector, P: Position<V>>(
    scene: &impl Scene<V, P>,
    listener: &mut impl CharacterContactListener<V, P>,
    mut hit: Hit<V, P>,
    dt: Option<f32>,
) -> Result<Option<Hit<V, P>>> {
    let mut vel = point_velocity(scene, hit.contact, dt)?;
    hit.contact.velocity = vel;
    listener.adjust_body_velocity(&hit.contact, &mut vel);
    finite(vel.finite())?;
    hit.contact.velocity = vel.clean();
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
    check(dt > 0.)?;
    scratch.impacts.clear();
    scratch.pushes.clear();
    scratch.ignored_contacts.clear();
    active.clear();

    let previous_support = state
        .support
        .filter(|_| state.ground == GroundState::OnGround);
    let inherited = if let Some(contact) = previous_support {
        let mut vel = scene
            .predicted_contact_velocity(contact, dt)?
            .unwrap_or(contact.velocity);
        listener.adjust_body_velocity(&contact, &mut vel);
        finite(vel.finite())?;
        vel.clean()
    } else {
        V::ZERO
    };
    let start_world_vel = (state.velocity + state.carry()).clean();
    let start_grounded = state.ground == GroundState::OnGround;
    let start_jumping = state.velocity.dot(cfg.up) > DEPART_DEADBAND;
    scene.track_passages(state.position, None)?;

    // Sweep-validated penetration recovery decoupled from predictive_contact_distance (P0-2, P1-2).
    let (recovered_pos, recover_exceeded) =
        recover(cfg, state.position, scene, listener, scratch, active)?;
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

    let initial = state;
    let grounded = state.ground == GroundState::OnGround;
    let support = state.support.filter(|_| grounded);
    let surface = support
        .or(previous_support)
        .filter(|c| c.peer.is_none())
        .map(|contact| contact.surface())
        .or(state.departed);
    let carrier = if let Some(surface) = surface
        && let Some(motion) = scene.step_motion(surface.body, dt)?
    {
        let conveyor = support
            .filter(|c| c.peer.is_none() && c.body == surface.body)
            .map_or(V::ZERO, |c| scene.conveyor_velocity(c));
        Some(Carrier {
            surface,
            motion,
            velocity: (motion.displacement(state.position, 1.) * (1. / dt)).clean(),
            conveyor,
        })
    } else {
        None
    };
    let carry_velocity = if let Some(carry) = carrier.filter(|_| grounded) {
        (carry.velocity + carry.conveyor).clean()
    } else if let Some(contact) = support {
        contact.velocity
    } else {
        V::ZERO
    };
    let wish = if let Some(contact) = support {
        on_slope(state.velocity, cfg.up, contact.surface_normal) + carry_velocity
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
            carry.motion.rotation,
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
    let upward_intent = (initial.velocity.dot(cfg.up) > DEPART_DEADBAND)
        || (start_jumping && (state.velocity - carry_velocity).dot(cfg.up) > DEPART_DEADBAND);
    if assists.stick_to_floor
        && grounded
        && !upward_intent
        && state.ground != GroundState::OnGround
        && let Some((snapped, contact)) = floor(
            cfg,
            state.position,
            state.velocity,
            state.departed,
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
        let blocked_riser = scratch.impacts.iter().any(|impact| {
            let hit = impact.hit;
            !hit.contact.is_sensor
                && hit.contact.can_push_character
                && (cfg.steep(hit.contact.surface_normal)
                    || hit.contact.normal.dot(hit.contact.surface_normal) < 0.99999)
                && hit.normal().dot(heading) < -1e-4
        });
        if blocked_riser && achieved_along + cfg.tolerance < wanted_len {
            let remaining_vec = (wanted - achieved_vec).lateral(cfg.up);
            let remaining_len = remaining_vec.length();
            // Apply min_step_forward floor for high-FPS ticks (240 Hz) without exceeding
            // max(wanted_len, min_step_forward) total travel on normal 60 Hz ticks.
            let target_total = max_f32(wanted_len, cfg.min_step_forward);
            let max_extra = max_f32(target_total - max_f32(achieved_along, 0.), 0.);
            let step_len = min_f32(max_f32(remaining_len, max_extra), max_extra);
            let step_dir = if remaining_len > 1e-6 {
                remaining_vec.unit()
            } else {
                heading
            };
            // Steer forward direction toward opposing steep riser normal without exceeding max_extra.
            let forward = steer_stair_forward(
                cfg,
                step_dir * step_len,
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
            {
                state.position = raised;
                state.velocity = wish;
                scratch.impacts.clear();
                let mut vel = point_velocity(scene, hit.contact, Some(dt))?;
                listener.adjust_body_velocity(&hit.contact, &mut vel);
                finite(vel.finite())?;
                hit.contact.velocity = vel.clean();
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
            (carry.velocity + carry.conveyor).clean()
        } else {
            state.carry()
        };
        state.velocity = (state.velocity - carried).lateral(cfg.up);
    } else if state.support.is_none()
        && let Some(carry) = carrier
    {
        let proximity = cfg.margin() + (carry.velocity * dt).length();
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
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
    active: &mut ActiveContacts<V, P>,
) -> Result<(P, bool)> {
    // Decouple recovery cap from predictive_contact_distance (P1-2).
    let mut budget = cfg.recovery_budget(scene.shape_radius());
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
            if penetration > 0. && budget > 0. {
                let prio = contact_priority(scene, hit.contact);
                scratch.constraints.add(
                    hit.normal(),
                    min_f32(penetration * cfg.recovery, budget),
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
            |_| true,
        )? {
            let safe = safe_fraction_refined(
                cfg,
                blocker,
                delta,
                position,
                rotation,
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
        if budget <= 0. {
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
            if upward_count > 1 {
                let avg_n = upward_normal_sum.unit();
                if avg_n != V::ZERO && avg_n.dot(cfg.up) > 1e-3 {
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

pub(crate) fn install_ground<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    active: &mut ActiveContacts<V, P>,
    hit: Hit<V, P>,
    scene: &impl Scene<V, P>,
    listener: &mut impl CharacterContactListener<V, P>,
) -> Result {
    let mut contact = hit.contact;
    let mut vel = point_velocity(scene, contact, None)?;
    listener.adjust_body_velocity(&contact, &mut vel);
    finite(vel.finite())?;
    contact.velocity = vel.clean();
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

fn point_velocity<V: Vector, P: Position<V>>(
    scene: &impl Scene<V, P>,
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

/// Two-stage steep-slope cancellation (P0-4): cancels uphill lateral motion using `contact_normal`
/// across ALL active steep contacts BEFORE Stage 2 slope projection, preserving downward slide.
fn apply_two_stage_steep_cancel<V: Vector>(
    cfg: Tuning<V>,
    wish: V,
    steep_constraints: &Constraints<V>,
) -> V {
    if cfg.up == V::ZERO || steep_constraints.planes.is_empty() {
        return wish;
    }
    let wish_up = cfg.up * wish.dot(cfg.up);
    let wish_lat = wish.lateral(cfg.up);
    let solved_lat = steep_constraints.solve(wish_lat);
    (solved_lat + wish_up).clean()
}

fn record_steep_constraint<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    steep_constraints: &mut Constraints<V>,
    hit: Hit<V, P>,
    carry: V,
    wish: V,
    priority: u8,
) {
    if cfg.up == V::ZERO {
        return;
    }
    let normal = hit.normal();
    let surface = hit.contact.surface_normal;
    if cfg.steep(surface) && normal.dot(cfg.up) > 1e-3 && (wish - carry).dot(surface) <= 0. {
        // Use `contact_normal` (not `surface_normal`) to prevent corner/bevel snags (P0-4).
        let horiz = normal.lateral(cfg.up).unit();
        if horiz != V::ZERO {
            steep_constraints.add(horiz, horiz.dot(carry), priority, cfg.constraints, None);
        }
    }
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
                    Some(c) => (c.velocity + c.conveyor).clean(),
                    None => hit.contact.velocity,
                };
                let prio = contact_priority(scene, hit.contact);
                if !is_touching {
                    // Space-time predictive plane for obstacles moving along `normal` (regardless of
                    // sign of minimum! P1-1) so approaching moving walls never penetrate after world.step().
                    let normal = hit.normal();
                    let normal_carry = normal.dot(carry);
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
                let relative = wish - carry;
                if travel
                    .support
                    .is_some_and(|support| scene.grazes_support(hit, support, relative * remaining))
                {
                    continue;
                }
                record_impact(&mut scratch.impacts, hit, wish);
                if !landed && landing(cfg, hit, relative) {
                    wish = on_slope(wish - carry, cfg.up, hit.contact.surface_normal) + carry;
                    landed = true;
                }
                record_steep_constraint(
                    cfg,
                    &mut scratch.steep_constraints,
                    hit,
                    carry,
                    wish,
                    prio,
                );
                let normal = hit.normal();
                scratch.constraints.add(
                    normal,
                    normal.dot(carry),
                    prio,
                    cfg.constraints,
                    Some(wish),
                );
            }
        }
        // Keep the immediate previous sweep blocker so float rounding just outside band() cannot ping-pong.
        if let Some((blocker, carry, prio)) = last_blocker.take() {
            record_steep_constraint(
                cfg,
                &mut scratch.steep_constraints,
                blocker,
                carry,
                wish,
                prio,
            );
            let normal = blocker.normal();
            scratch
                .constraints
                .add(normal, normal.dot(carry), prio, cfg.constraints, Some(wish));
        }

        // Notify contact listener on active touching contacts that constrain initial velocity (P0-10).
        if !scratch.constraints.planes.is_empty() {
            let pre_solve = wish;
            let stage1 = apply_two_stage_steep_cancel(cfg, wish, &scratch.steep_constraints);
            let mut solved_touching = scratch.constraints.solve(stage1);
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
                    Some(c) => (c.velocity + c.conveyor).clean(),
                    None => hit.contact.velocity,
                };
                if (pre_solve - carry).dot(hit.normal()) < -1e-6 {
                    let before = solved_touching;
                    listener.on_contact_solve(&hit.contact, pre_solve, &mut solved_touching);
                    if solved_touching.finite() && solved_touching != before {
                        overridden = true;
                    }
                }
            }
            if overridden && solved_touching.finite() {
                wish = solved_touching.clean();
            }
        }

        // Inner constraint refinement loop when sweep hits immediately at safe == 0.
        let mut inner_budget = cfg.constraints;
        loop {
            let stage1_wish = apply_two_stage_steep_cancel(cfg, wish, &scratch.steep_constraints);
            let mut velocity = scratch.constraints.solve(stage1_wish);
            // When walking on a walkable ramp/curb (`travel.support.is_some()`, not jumping),
            // if a vertical wall blocks lateral motion, clamp the synthetic `on_slope` upward
            // velocity back onto the support plane so running into a wall on a ramp never rockets
            // the character straight up the wall into mid-air (P0-5).
            if let Some(sup) = travel.support
                && cfg.up != V::ZERO
                && !cfg.steep(sup.surface_normal)
            {
                let sup_carry = match carrier_for(sup.body, sup.peer.is_some()) {
                    Some(c) => (c.velocity + c.conveyor).clean(),
                    None => sup.velocity,
                };
                let wish_rel_up = (stage1_wish - sup_carry).dot(cfg.up);
                let rel = (velocity - sup_carry).clean();
                if wish_rel_up > 1e-4
                    && rel.dot(sup.surface_normal) > 1e-4
                    && rel.dot(cfg.up) > 1e-4
                {
                    let grounded_vel =
                        (on_slope(rel, cfg.up, sup.surface_normal) + sup_carry).clean();
                    velocity = scratch.constraints.solve(grounded_vel);
                }
            }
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
                |hit| {
                    hit.contact.peer.is_some()
                        || travel
                            .carrier
                            .is_none_or(|carry| carry.surface.body != hit.contact.body)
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
                    |hit| hit.contact.peer.is_none() && hit.contact.body == carry.surface.body,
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
            let carry = match carrier_for(hit.contact.body, is_peer) {
                Some(c) => (c.velocity + c.conveyor).clean(),
                None => {
                    let mut v = point_velocity(scene, hit.contact, Some(travel.dt))?;
                    listener.adjust_body_velocity(&hit.contact, &mut v);
                    finite(v.finite())?;
                    v.clean()
                }
            };
            hit.contact.velocity = carry;
            hit.contact.had_collision = true;
            if hit.contact.peer.is_none() {
                let settings = listener.contact_settings(&hit.contact);
                hit.contact.can_push_character = settings.can_push_character;
                hit.contact.can_receive_impulses = settings.can_receive_impulses;
            }
            active.record(hit.contact);
            record_impact(&mut scratch.impacts, hit, velocity);

            if !landed && landing(cfg, hit, velocity - carry) {
                wish = on_slope(wish - carry, cfg.up, hit.contact.surface_normal) + carry;
                landed = true;
            }

            let prio = contact_priority(scene, hit.contact);
            record_steep_constraint(cfg, &mut scratch.steep_constraints, hit, carry, wish, prio);
            let normal = hit.normal();
            let added = scratch.constraints.add(
                normal,
                normal.dot(carry),
                prio,
                cfg.constraints,
                Some(velocity),
            );
            let solved_next = {
                let s1 = apply_two_stage_steep_cancel(cfg, wish, &scratch.steep_constraints);
                scratch.constraints.solve(s1)
            };
            let mut adjusted = solved_next;
            listener.on_contact_solve(&hit.contact, velocity, &mut adjusted);
            if adjusted.finite() && adjusted != solved_next {
                wish = adjusted.clean();
                velocity = adjusted.clean();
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
            if inner_budget == 0 || !added {
                // Re-project tangentially instead of blindly zeroing velocity on grazing near-duplicate seams (P0-2).
                let deficit = normal.dot(carry) - normal.dot(velocity);
                let projected = if deficit > 0. {
                    (velocity + normal * deficit).clean()
                } else {
                    V::ZERO
                };
                if projected == V::ZERO || projected.dot(normal) < normal.dot(carry) - 1e-4 {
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
        |hit| {
            !hit.contact.is_sensor
                && !ignored.contains(&hit.key())
                && include(hit)
                && displacement.dot(hit.normal()) < -epsilon
                && listener.validate(&hit.contact)
                && listener.contact_settings(&hit.contact).can_push_character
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
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    ignored: &[ContactKey],
) -> Result<Option<(P, Hit<V, P>)>> {
    let rotation = scene.rotation();
    let mut cast_pair = |extra: f32| -> Result<Option<(Hit<V, P>, bool)>> {
        let ordinary = blocking(
            scene,
            listener,
            ignored,
            start,
            rotation,
            down,
            extra,
            None,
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
                ignored,
                carry.motion.rewind(start, 1.),
                inv.compose(rotation),
                inv.apply(down),
                extra,
                None,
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
    // Prefer inflated down-sweep (`extra_convex_radius = padding`, P1-6) on genuine walkable
    // flat/sloped faces so landing on slopes keeps full normal padding clearance; fall back to
    // uninflated + lowered when already within padding or when lateral padding inflation grazes
    // a steep riser/ledge corner (`[padding * sin(max_slope), padding]` dead zone).
    if cfg.padding > 0.
        && let Some((mut hit, carried)) = cast_pair(cfg.padding)?
        && hit.confirmed()
        && hit.status == CastStatus::Hit
        && hit.fraction > 0.
        && walkable(cfg, hit)
        && hit.contact.normal.dot(hit.contact.surface_normal) >= 0.9999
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
        && let Some(face) = previous.filter(|&face| same_ledge(cfg, face, hit.contact))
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
    departed: Option<Surface>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
) -> Result<Option<(P, CharacterContact<V, P>)>> {
    if cfg.up == V::ZERO || cfg.snap == V::ZERO {
        return Ok(None);
    }
    let Some((snapped, mut hit)) =
        sweep_down(cfg, position, cfg.snap, carrier, scene, listener, &[])?
    else {
        return Ok(None);
    };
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
    let mut vel = point_velocity(scene, vel_contact, dt)?;
    listener.adjust_body_velocity(&hit.contact, &mut vel);
    finite(vel.finite())?;
    hit.contact.velocity = vel.clean();
    hit.contact.had_collision = true;

    let relative = velocity - hit.contact.velocity;
    finite(relative.finite())?;
    // Gate StickToFloor on character jump intent rather than target descent speed (P1-6),
    // while still refusing to re-snap immediately onto a platform the character just jumped off.
    let jumped_off_this = departed
        .is_some_and(|s| hit.contact.peer.is_none() && s.body == hit.contact.body)
        && relative.dot(cfg.up) > DEPART_DEADBAND;
    let upward_jump = velocity.dot(cfg.up) > DEPART_DEADBAND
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
        state.departed,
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
    _dt: Option<f32>,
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
    let moved = stairs_slide_forward(cfg, lifted, forward, carrier, scene, listener, scratch)?;
    let horiz_moved = moved.difference(lifted).lateral(cfg.up);
    if horiz_moved.length() <= cfg.tolerance * 0.5 {
        return Ok(None);
    }

    // 3. Sweep down onto the stair tread.
    let down = -lift + cfg.step_extra;
    let Some((position, mut hit)) = sweep_down(cfg, moved, down, carrier, scene, listener, &[])?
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
            scene,
            listener,
            scratch,
        )?;
        if probe_moved.difference(lifted).lateral(cfg.up).length() <= horiz_moved.length() {
            return Ok(None);
        }
        let Some((probe_position, face)) =
            sweep_down(cfg, probe_moved, down, carrier, scene, listener, &[])?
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
    active: &mut ActiveContacts<V, P>,
    max_penetration_depth: f32,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<Option<Runtime<V, P>>> {
    finite(max_penetration_depth.is_finite())?;
    check(max_penetration_depth >= 0.)?;
    scratch.ignored_contacts.clear();
    let mut temp_active = core::mem::take(&mut scratch.temp_active);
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
        candidate.detach();
        let was_grounded = candidate.ground == GroundState::OnGround;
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
        active.entries.clear();
        active.entries.extend_from_slice(&temp_active.entries);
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
    if cfg.max_strength <= 0. {
        return;
    }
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
        // Skip redundant downward impulse when the support body is already stationary at rest
        // underneath a stationary character so awake dynamic crates resting on static floors can
        // accumulate sleep_time and go to sleep (P0-3 + P0-8).
        let body_still = scene
            .contact_velocity(support)
            .is_some_and(|v| v.length() <= 1e-3);
        let settled_at_rest = previous_support.is_some_and(|prev| {
            prev.peer.is_none()
                && prev.body == support.body
                && prev.position.difference(support.position).length() <= cfg.tolerance
        }) && state.velocity.length() <= 1e-3
            && (scene.is_body_awake(support.body) == Some(false) || body_still);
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
            let other = scene.contact_velocity(contact).unwrap_or(V::ZERO);
            let pen = max_f32(-contact.separation - cfg.tolerance, 0.);
            let pen_speed = if pen > 0. {
                min_f32(pen * PENETRATION_PUSH_FACTOR / dt, 2.0)
            } else {
                0.
            };
            let closing_speed = (other - velocity).dot(normal) + pen_speed;
            let impulse_mag = closing_speed / (inverse_mass + cfg.inverse_mass);
            if !impulse_mag.is_finite() || impulse_mag <= 0. {
                continue;
            }
            let mut impulse_vec = (-normal * impulse_mag).clean();
            // Cancel downward gravity component on lateral pushes when gravitational weight
            // is applied separately so downward force is never double-counted (P0-8).
            if g_dir != V::ZERO && weight_push.is_some_and(|w| w.body == contact.body) {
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
