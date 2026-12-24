use crate::state::{
    CharacterContact, GroundState, Position, Result, Runtime, Surface, Tuning, UpdateSettings,
    Vector, check, finite,
};
use alloc::vec::Vec;
use baryx_foundation::{
    error::PhysicsError,
    id::BodyId,
    math::{max_f32, min_f32, min_f64},
};

#[cfg(all(test, feature = "2d"))]
mod tests;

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
    fn normal(self) -> V {
        if self.contact.normal.dot(self.contact.surface_normal) >= 0.99999 {
            self.contact.surface_normal
        } else {
            self.contact.normal
        }
    }

    fn confirmed(self) -> bool {
        self.status != CastStatus::IterationCap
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

    fn displacement(self, point: P, fraction: f32) -> V {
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
    fn contacts_at(
        &mut self,
        position: P,
        rotation: Self::Rotation,
        margin: f32,
        out: &mut Vec<Hit<V, P>>,
    ) -> Result;
    fn contacts(&mut self, position: P, margin: f32, out: &mut Vec<Hit<V, P>>) -> Result {
        self.contacts_at(position, self.rotation(), margin, out)
    }
    fn cast(
        &mut self,
        position: P,
        rotation: Self::Rotation,
        delta: V,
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
    fn predicted_velocity(&self, body: BodyId, point: P, dt: f32) -> Result<Option<V>>;
    fn velocity(&self, body: BodyId, point: P) -> Option<V>;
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

struct Constraints<V: Vector> {
    normals: Vec<(V, f32)>,
    planes: Vec<V::Plane>,
}

impl<V: Vector> Constraints<V> {
    fn clear(&mut self) {
        self.normals.clear();
        self.planes.clear();
    }

    fn add(&mut self, normal: V, minimum: f32, limit: usize) -> bool {
        if let Some(index) = self
            .normals
            .iter()
            .position(|&(old, _)| old.dot(normal) >= 0.999999)
        {
            if self.normals[index].1 >= minimum {
                return false;
            }
            self.normals[index] = (normal, minimum);
            self.planes[index] = V::plane(normal, minimum);
        } else {
            if self.planes.len() >= limit || normal == V::ZERO {
                return false;
            }
            self.normals.push((normal, minimum));
            self.planes.push(V::plane(normal, minimum));
        }
        true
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
    #[cfg_attr(not(feature = "2d"), allow(dead_code))]
    pub(crate) point: P,
    pub(crate) impulse: V,
}

pub(crate) struct Scratch<V: Vector, P> {
    hits: Vec<Hit<V, P>>,
    carrier_hits: Vec<Hit<V, P>>,
    constraints: Constraints<V>,
    impacts: Vec<Impact<V, P>>,
    pub(crate) pushes: Vec<Push<V, P>>,
}

impl<V: Vector, P> Default for Scratch<V, P> {
    fn default() -> Self {
        Self {
            hits: Vec::new(),
            carrier_hits: Vec::new(),
            constraints: Constraints {
                normals: Vec::new(),
                planes: Vec::new(),
            },
            impacts: Vec::new(),
            pushes: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct Carrier<V, P, R> {
    surface: Surface,
    motion: StepMotion<V, P, R>,
    velocity: V,
}

#[derive(Clone, Copy)]
struct Travel<V, P, R> {
    wish: V,
    carrier: Option<Carrier<V, P, R>>,
    support: Option<CharacterContact<V, P>>,
    dt: f32,
}

pub(crate) fn refresh_velocity<V: Vector, P: Position<V>>(
    state: &mut Runtime<V, P>,
    velocity_at: impl FnOnce(BodyId, P) -> Result<Option<V>>,
) -> Result {
    let mut next = *state;
    if let Some(contact) = &mut next.support {
        if let Some(velocity) = velocity_at(contact.body, contact.position)? {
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

pub(crate) fn can_step<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: Runtime<V, P>,
    motion: V,
) -> bool {
    matches!(
        state.ground,
        GroundState::OnGround | GroundState::OnSteepGround
    ) && state.velocity.dot(cfg.up) <= 0.
        && cfg.up != V::ZERO
        && cfg.step_up.dot(cfg.up) > cfg.tolerance
        && motion.lateral(cfg.up).length() > cfg.tolerance
}

pub(crate) fn step<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    mut state: Runtime<V, P>,
    dt: f32,
    gravity: V,
    assists: UpdateSettings,
    scene: &mut impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<Runtime<V, P>> {
    finite(dt.is_finite() && gravity.finite() && (gravity * dt).finite())?;
    check(dt > 0.)?;
    scratch.impacts.clear();
    scratch.pushes.clear();

    let previous_support = state
        .support
        .filter(|_| state.ground == GroundState::OnGround);
    let inherited = if let Some(contact) = previous_support {
        scene
            .predicted_velocity(contact.body, contact.position, dt)?
            .unwrap_or(contact.velocity)
    } else {
        V::ZERO
    };
    let jumping = state.velocity.dot(cfg.up) > 0.;
    scene.track_passages(state.position, None)?;
    state.position = recover(cfg, state.position, scene, scratch)?;
    sample_ground(cfg, &mut state, scene, scratch, None, Some(dt), jumping)?;
    let initial = state;
    let grounded = state.ground == GroundState::OnGround;
    let support = state.support.filter(|_| grounded);
    let surface = support
        .or(previous_support)
        .map(|contact| contact.surface())
        .or(state.departed);
    let carrier = if let Some(surface) = surface
        && let Some(motion) = scene.step_motion(surface.body, dt)?
    {
        Some(Carrier {
            surface,
            motion,
            velocity: (motion.displacement(state.position, 1.) * (1. / dt)).clean(),
        })
    } else {
        None
    };
    let carry_velocity = carrier
        .filter(|_| grounded)
        .map_or(V::ZERO, |carry| carry.velocity);
    let mut wish = if let Some(contact) = support {
        on_slope(state.velocity, cfg.up, contact.surface_normal) + carry_velocity
    } else {
        state.velocity + gravity * dt + inherited
    }
    .clean();
    if state.ground == GroundState::OnSteepGround
        && let Some(contact) = state.support
        && (wish - contact.velocity).dot(contact.surface_normal) <= 0.
    {
        let downhill = contact.surface_normal.lateral(cfg.up).unit();
        wish = (wish - downhill * min_f32((wish - contact.velocity).dot(downhill), 0.)).clean();
    }
    finite(wish.finite() && (wish * dt).dot(wish * dt).is_finite())?;
    let travel = Travel {
        wish,
        carrier,
        support,
        dt,
    };
    let (position, solved) = slide(cfg, state.position, travel, scene, scratch)?;
    state.position = position;
    state.velocity = solved;
    state.departed = carrier.filter(|_| !grounded).map(|carry| carry.surface);

    let wanted = ((wish - carry_velocity) * dt).lateral(cfg.up);
    let heading = wanted.unit();
    let progress =
        |point: P| (point.difference(initial.position) - carry_velocity * dt).dot(heading);
    if assists.walk_stairs
        && can_step(cfg, initial, wanted)
        && progress(position) + cfg.tolerance < wanted.length()
        && scratch.impacts.iter().any(|impact| {
            let hit = impact.hit;
            // A rounded stair edge can inherit the walkable top's surface normal
            // while its contact normal still blocks forward motion.
            (cfg.steep(hit.contact.surface_normal)
                || hit.contact.normal.dot(hit.contact.surface_normal) < 0.99999)
                && hit.normal().dot(heading) < 0.
        })
        && let Some((raised, mut hit)) = stairs(cfg, initial.position, wanted, scene)?
        && progress(raised) > progress(position) + cfg.tolerance
    {
        state.position = raised;
        state.velocity = wish;
        scratch.impacts.clear();
        hit.contact.velocity = point_velocity(scene, hit.contact, Some(dt))?;
        set_ground(cfg, &mut state, hit.contact);
        scene.track_passages(raised, Some((initial.position, dt)))?;
    } else {
        if let Some(carry) = carrier.filter(|_| grounded) {
            scene.follow_rotation(cfg, position, carry.surface.body, carry.motion.rotation)?;
        }
        scene.track_passages(position, Some((initial.position, dt)))?;
        sample_ground(cfg, &mut state, scene, scratch, carrier, Some(dt), jumping)?;
        if assists.stick_to_floor
            && grounded
            && !jumping
            && state.ground != GroundState::OnGround
            && let Some((snapped, contact)) = floor(
                cfg,
                state.position,
                state.velocity,
                scene,
                carrier,
                Some(dt),
            )?
        {
            state.position = snapped;
            set_ground(cfg, &mut state, contact);
            scene.track_passages(snapped, Some((position, dt)))?;
        }
    }

    if state.ground == GroundState::OnGround {
        let carried = carrier
            .filter(|carry| {
                state
                    .support
                    .is_some_and(|contact| contact.body == carry.surface.body)
            })
            .map_or(V::ZERO, |carry| carry.velocity);
        state.velocity = (state.velocity - carried).lateral(cfg.up);
    } else if state.support.is_none()
        && let Some(carry) = carrier
    {
        let proximity = cfg.margin() + (carry.velocity * dt).length();
        scene.contacts_at(
            carry.motion.rewind(state.position, 1.),
            carry.motion.rotation.inverse().compose(scene.rotation()),
            proximity,
            &mut scratch.carrier_hits,
        )?;
        state.departed = scratch
            .carrier_hits
            .iter()
            .any(|hit| hit.contact.surface() == carry.surface)
            .then_some(carry.surface);
    }
    finite(
        state.position.finite()
            && state.velocity.finite()
            && (state.velocity + state.carry()).finite(),
    )?;
    prepare_pushes(cfg, dt, scene, scratch);
    Ok(state)
}

fn on_slope<V: Vector>(velocity: V, up: V, slope: V) -> V {
    // Solve only the vertical component so climbing preserves horizontal input speed.
    let lateral = velocity.lateral(up);
    (lateral - up * (lateral.dot(slope) / slope.dot(up))).clean()
}

fn recover<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    mut position: P,
    scene: &mut impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<P> {
    // Share one correction budget across contacts to avoid launching out of corners.
    let mut budget = cfg.margin() * cfg.recovery;
    for _ in 0..cfg.sweeps {
        scene.contacts(position, cfg.margin(), &mut scratch.hits)?;
        scratch.constraints.clear();
        for &hit in scratch.hits.iter().take(cfg.max_hits) {
            let penetration = -hit.contact.separation - cfg.tolerance;
            if penetration > 0. && budget > 0. {
                scratch.constraints.add(
                    hit.normal(),
                    min_f32(penetration * cfg.recovery, budget),
                    cfg.constraints,
                );
            }
        }
        if scratch.constraints.planes.is_empty() {
            break;
        }
        let correction = V::solve(&scratch.constraints.planes, V::ZERO);
        let distance = correction.length();
        if distance == 0. || !distance.is_finite() {
            break;
        }
        let length = min_f32(distance, budget);
        let corrected = position.shifted(correction * (length / distance));
        if corrected.difference(position) == V::ZERO {
            break;
        }
        position = corrected;
        budget -= length;
    }
    Ok(position)
}

fn sample_ground<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    scene: &mut S,
    scratch: &mut Scratch<V, P>,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
    jumping: bool,
) -> Result {
    let previous = state.support.filter(|contact| {
        state.ground == GroundState::OnGround
            && contact.normal.dot(contact.surface_normal) < 0.99999
    });
    state.detach();
    scene.contacts(state.position, cfg.margin(), &mut scratch.hits)?;
    if let Some(carry) = carrier {
        scratch
            .hits
            .retain(|hit| hit.contact.body != carry.surface.body);
        scene.contacts_at(
            carry.motion.rewind(state.position, 1.),
            carry.motion.rotation.inverse().compose(scene.rotation()),
            cfg.margin(),
            &mut scratch.carrier_hits,
        )?;
        scratch.hits.extend(
            scratch
                .carrier_hits
                .iter()
                .copied()
                .filter(|hit| hit.contact.body == carry.surface.body)
                .map(|mut hit| {
                    hit.contact = carry.motion.advance_contact(hit.contact, 1.);
                    hit
                }),
        );
    }
    let mut touching = false;
    let mut best = None;
    for hit in scratch.hits.iter().copied() {
        let hit = ledge_normal(
            cfg,
            hit,
            previous.map(|support| {
                carrier
                    .filter(|carry| carry.surface.body == support.body)
                    .map_or(support, |carry| carry.motion.advance_contact(support, 1.))
            }),
        );
        let mut contact = hit.contact;
        if !hit.confirmed() || contact.separation > cfg.band() {
            continue;
        }
        let velocity = || {
            let mut sample = contact;
            if let Some(carry) = carrier.filter(|carry| carry.surface.body == contact.body) {
                sample.position = carry.motion.rewind(contact.position, 1.);
            }
            point_velocity(scene, sample, dt)
        };
        if state
            .departed
            .is_some_and(|surface| surface.body == contact.body)
            && (state.velocity - velocity()?).dot(cfg.up) > 0.
        {
            continue;
        }
        touching = true;
        let alignment = contact.surface_normal.dot(cfg.up);
        if !jumping
            && cfg.in_support_band(contact.separation)
            && alignment > 1e-3
            && contact.normal.dot(cfg.up) > 1e-3
            && best.is_none_or(|old: CharacterContact<V, P>| {
                alignment
                    .total_cmp(&old.surface_normal.dot(cfg.up))
                    .then(old.separation.total_cmp(&contact.separation))
                    .then(old.shape.raw().cmp(&contact.shape.raw()))
                    .then(old.subshape.cmp(&contact.subshape))
                    .is_gt()
            })
        {
            contact.velocity = velocity()?;
            best = Some(contact);
        }
    }
    if let Some(contact) = best {
        set_ground(cfg, state, contact);
    } else if touching && !jumping {
        state.ground = GroundState::NotSupported;
    }
    Ok(())
}

pub(crate) fn install_ground<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    hit: Hit<V, P>,
    scene: &impl Scene<V, P>,
) -> Result {
    let mut contact = hit.contact;
    contact.velocity = point_velocity(scene, contact, None)?;
    land(cfg, state, state.position, contact)
}

// Manual assists preserve world velocity even when changing moving supports.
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
            .predicted_velocity(contact.body, contact.position, dt)?
            .unwrap_or(V::ZERO)
    } else {
        // A manual sweep has just confirmed this live contact. A missing point
        // velocity here means the angular arm or the velocity overflowed.
        scene
            .velocity(contact.body, contact.position)
            .ok_or(PhysicsError::NonFinite)?
    };
    finite(velocity.finite())?;
    Ok(velocity.clean())
}

fn add_block<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    constraints: &mut Constraints<V>,
    hit: Hit<V, P>,
    carry: V,
    relative: V,
) -> bool {
    let normal = hit.normal();
    let surface = hit.contact.surface_normal;
    let mut added = false;
    if cfg.steep(surface) && normal.dot(cfg.up) > 1e-3 && relative.dot(surface) <= 0. {
        let downhill = surface.lateral(cfg.up).unit();
        added |= constraints.add(downhill, downhill.dot(carry), cfg.constraints);
    }
    added |= constraints.add(normal, normal.dot(carry), cfg.constraints);
    added
}

fn slide<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    mut position: P,
    travel: Travel<V, P, S::Rotation>,
    scene: &mut S,
    scratch: &mut Scratch<V, P>,
) -> Result<(P, V)> {
    scratch.constraints.clear();
    let mut budget = cfg.constraints;
    let mut previous = None;
    let mut wish = travel.wish;
    let mut landed = travel.support.is_some();
    let carrier_for = |body| travel.carrier.filter(|carry| carry.surface.body == body);
    let surface_velocity =
        |scene: &S, contact: CharacterContact<V, P>| match carrier_for(contact.body) {
            Some(carry) => Ok(carry.velocity),
            None => point_velocity(scene, contact, Some(travel.dt)),
        };
    // Distant candidates must not consume the contact budget before touching ones.
    let touching = scratch
        .hits
        .iter()
        .filter(|hit| hit.contact.separation <= cfg.band());
    let approaching = scratch
        .hits
        .iter()
        .filter(|hit| hit.contact.separation > cfg.band());
    for &hit in touching.chain(approaching).take(cfg.max_hits) {
        let hit = ledge_normal(cfg, hit, travel.support);
        let body = hit.contact.body;
        let carry = surface_velocity(scene, hit.contact)?;
        if hit.contact.separation > cfg.band() {
            // Allow an approaching obstacle to close the gap up to the skin.
            // This also runs when the character has no displacement to cast.
            let normal = hit.normal();
            let minimum = normal.dot(carry) - (hit.contact.separation - cfg.padding) / travel.dt;
            if carrier_for(body).is_none() && minimum > 0. && hit.confirmed() {
                scratch.constraints.add(normal, minimum, cfg.constraints);
            }
            continue;
        }
        let relative = travel.wish - carry;
        if travel
            .support
            .is_some_and(|support| scene.grazes_support(hit, support, relative * travel.dt))
        {
            continue;
        }
        record_impact(&mut scratch.impacts, hit, travel.wish);
        if !landed && landing(cfg, hit, relative) {
            wish = on_slope(wish - carry, cfg.up, hit.contact.surface_normal) + carry;
            landed = true;
        }
        let normal = hit.normal();
        if previous.is_some_and(|(owner, direction): (BodyId, V)| {
            owner == body && direction.dot(normal) >= cfg.reduction_cos
        }) {
            continue;
        }
        previous = Some((body, normal));
        add_block(cfg, &mut scratch.constraints, hit, carry, relative);
    }
    let mut remaining = travel.dt;
    for _ in 0..cfg.sweeps {
        let velocity = V::solve(&scratch.constraints.planes, wish);
        if remaining <= cfg.min_time || (velocity == V::ZERO && travel.carrier.is_none()) {
            return Ok((position, velocity));
        }
        let displacement = velocity * remaining;
        let rotation = scene.rotation();
        let ordinary = blocking(
            scene,
            position,
            rotation,
            displacement,
            travel.support,
            |hit| {
                travel
                    .carrier
                    .is_none_or(|carry| carry.surface.body != hit.contact.body)
            },
        )?;
        let mut first = ordinary.map(|hit| (hit, displacement, false));
        let elapsed = 1. - remaining / travel.dt;
        if let Some(carry) = travel.carrier {
            let frame = carry.motion.rewind(position, elapsed);
            let mut relative = carry.motion.rewind_delta(position, displacement, elapsed);
            if relative.length() <= cfg.tolerance * 0.001 + displacement.length() * 1e-5 {
                relative = V::ZERO;
            }
            let rotation = if travel.support.is_some() {
                rotation
            } else {
                carry
                    .motion
                    .rotation_at(elapsed)
                    .inverse()
                    .compose(rotation)
            };
            if let Some(hit) = blocking(scene, frame, rotation, relative, travel.support, |hit| {
                hit.contact.body == carry.surface.body
            })? && first.is_none_or(|(old, _, _)| {
                hit.fraction
                    .total_cmp(&old.fraction)
                    .then(hit.contact.shape.raw().cmp(&old.contact.shape.raw()))
                    .is_lt()
            }) {
                first = Some((hit, relative, true));
            }
        }
        let Some((mut hit, relative, in_carrier_frame)) = first else {
            return Ok((position.shifted(displacement), velocity));
        };

        let safe = safe_fraction(cfg, hit, relative);
        position = position.shifted(displacement * safe);
        let mut support = travel.support;
        if in_carrier_frame && let Some(carry) = travel.carrier {
            let at_hit = elapsed + (1. - elapsed) * hit.fraction;
            hit.contact = carry.motion.advance_contact(hit.contact, at_hit);
            support = support.map(|contact| carry.motion.advance_contact(contact, at_hit));
        }
        let hit = ledge_normal(cfg, hit, support);
        record_impact(&mut scratch.impacts, hit, velocity);
        let carry = surface_velocity(scene, hit.contact)?;
        if !landed && landing(cfg, hit, velocity - carry) {
            wish = on_slope(wish - carry, cfg.up, hit.contact.surface_normal) + carry;
            landed = true;
        }
        let relative = velocity - carry;
        if budget == 0 || !add_block(cfg, &mut scratch.constraints, hit, carry, relative) {
            return Ok((position, V::ZERO));
        }
        budget -= 1;
        remaining *= 1. - safe;
    }
    Ok((position, V::ZERO))
}

fn record_impact<V: Vector, P: Copy>(impacts: &mut Vec<Impact<V, P>>, hit: Hit<V, P>, velocity: V) {
    if hit.confirmed() {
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

fn blocking<V: Vector, P: Position<V>, S: Scene<V, P>>(
    scene: &mut S,
    position: P,
    rotation: S::Rotation,
    displacement: V,
    support: Option<CharacterContact<V, P>>,
    mut include: impl FnMut(Hit<V, P>) -> bool,
) -> Result<Option<Hit<V, P>>> {
    if displacement == V::ZERO {
        return Ok(None);
    }
    let epsilon = displacement.length() * 1e-5;
    scene.cast(position, rotation, displacement, support, |hit| {
        include(hit) && displacement.dot(hit.normal()) < -epsilon
    })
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

fn sweep_down<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    start: P,
    down: V,
    scene: &mut impl Scene<V, P>,
) -> Result<Option<(P, Hit<V, P>)>> {
    let rotation = scene.rotation();
    let Some(hit) = blocking(scene, start, rotation, down, None, |_| true)? else {
        return Ok(None);
    };
    Ok(hit.confirmed().then(|| lowered(cfg, start, down, hit)))
}

fn lowered<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    start: P,
    down: V,
    mut hit: Hit<V, P>,
) -> (P, Hit<V, P>) {
    let fraction = max_f32(hit.fraction - cfg.padding / down.length(), 0.);
    hit.contact.separation += (hit.fraction - fraction) * -hit.normal().dot(down);
    (start.shifted(down * fraction), hit)
}

fn walkable<V: Vector, P: Copy>(cfg: Tuning<V>, hit: Hit<V, P>) -> bool {
    hit.confirmed()
        && !cfg.steep(hit.contact.surface_normal)
        && hit.contact.normal.dot(cfg.up) > 1e-3
}

fn same_ledge<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    face: CharacterContact<V, P>,
    edge: CharacterContact<V, P>,
) -> bool {
    face.shape == edge.shape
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

fn floor<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    position: P,
    velocity: V,
    scene: &mut S,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
) -> Result<Option<(P, CharacterContact<V, P>)>> {
    if cfg.up == V::ZERO {
        return Ok(None);
    }
    let rotation = scene.rotation();
    let mut hit = blocking(scene, position, rotation, cfg.snap, None, |hit| {
        carrier.is_none_or(|carry| carry.surface.body != hit.contact.body)
    })?;
    let mut carried = false;
    if let Some(carry) = carrier {
        let inverse = carry.motion.rotation.inverse();
        let cast = blocking(
            scene,
            carry.motion.rewind(position, 1.),
            inverse.compose(rotation),
            inverse.apply(cfg.snap),
            None,
            |hit| hit.contact.body == carry.surface.body,
        )?;
        if let Some(relative_hit) = cast
            && hit.is_none_or(|old| {
                relative_hit
                    .fraction
                    .total_cmp(&old.fraction)
                    .then(
                        relative_hit
                            .contact
                            .shape
                            .raw()
                            .cmp(&old.contact.shape.raw()),
                    )
                    .is_lt()
            })
        {
            hit = Some(relative_hit);
            carried = true;
        }
    }
    let Some(mut hit) = hit else {
        return Ok(None);
    };
    if !hit.confirmed() {
        return Ok(None);
    }
    hit.contact.velocity = point_velocity(scene, hit.contact, dt)?;
    if carried && let Some(carry) = carrier {
        hit.contact = carry.motion.advance_contact(hit.contact, 1.);
    }
    let (snapped, hit) = lowered(cfg, position, cfg.snap, hit);
    if !walkable(cfg, hit) {
        return Ok(None);
    }
    let relative = velocity - hit.contact.velocity;
    finite(relative.finite())?;
    Ok(
        (cfg.in_support_band(hit.contact.separation) && relative.dot(cfg.up) <= 0.)
            .then_some((snapped, hit.contact)),
    )
}

pub(crate) fn stick_to_floor<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    scene: &mut impl Scene<V, P>,
) -> Result<bool> {
    if state.velocity.dot(cfg.up) > 0. {
        return Ok(false);
    }
    let velocity = state.velocity + state.carry();
    let Some((position, contact)) = floor(cfg, state.position, velocity, scene, None, None)? else {
        return Ok(false);
    };
    land(cfg, state, position, contact)?;
    Ok(true)
}

pub(crate) fn stairs<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    start: P,
    forward: V,
    scene: &mut impl Scene<V, P>,
) -> Result<Option<(P, Hit<V, P>)>> {
    let forward = forward.lateral(cfg.up);
    let rotation = scene.rotation();
    let lift = blocking(scene, start, rotation, cfg.step_up, None, |_| true)?
        .map_or(cfg.step_up, |hit| {
            cfg.step_up * safe_fraction(cfg, hit, cfg.step_up)
        });
    if lift.dot(cfg.up) <= cfg.tolerance {
        return Ok(None);
    }
    let lifted = start.shifted(lift);
    if blocking(scene, lifted, rotation, forward, None, |_| true)?.is_some() {
        return Ok(None);
    }
    // Undo only the lift the ceiling allowed, then search the extra landing band.
    let down = -lift + cfg.step_extra;
    let Some((position, mut hit)) = sweep_down(cfg, lifted.shifted(forward), down, scene)? else {
        return Ok(None);
    };
    let max_top = scene.foot_offset(cfg.up) + cfg.tolerance;
    let clears_top = |contact: CharacterContact<V, P>| {
        contact.position.difference(lifted).dot(cfg.up) <= max_top
    };
    if !clears_top(hit.contact) {
        return Ok(None);
    }
    if cfg.step_test > forward.length() {
        let probe = forward.unit() * cfg.step_test;
        if blocking(scene, lifted, rotation, probe, None, |_| true)?.is_some() {
            return Ok(None);
        }
        let Some((probe_position, face)) = sweep_down(cfg, lifted.shifted(probe), down, scene)?
        else {
            return Ok(None);
        };
        if !walkable(cfg, face) || !clears_top(face.contact) {
            return Ok(None);
        }
        if !walkable(cfg, hit)
            && probe_position.difference(start).dot(cfg.up) > cfg.tolerance
            && same_ledge(cfg, face.contact, hit.contact)
        {
            hit.contact.surface_normal = face.contact.surface_normal;
        }
    }
    Ok(
        (walkable(cfg, hit) && cfg.in_support_band(hit.contact.separation))
            .then_some((position, hit)),
    )
}

pub(crate) fn swap_shape<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    mut candidate: Runtime<V, P>,
    scene: &mut impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<Option<Runtime<V, P>>> {
    scene.contacts(candidate.position, cfg.tolerance, &mut scratch.hits)?;
    if scratch
        .hits
        .iter()
        .any(|hit| hit.contact.separation < -cfg.tolerance)
    {
        return Ok(None);
    }
    let old_ground = candidate
        .support
        .filter(|_| candidate.ground == GroundState::OnGround);
    let velocity = candidate.velocity + candidate.carry();
    let jumping = candidate.velocity.dot(cfg.up) > 0.;
    candidate.detach();
    sample_ground(cfg, &mut candidate, scene, scratch, None, None, jumping)?;
    if old_ground.is_none_or(|old| candidate.support.is_none_or(|new| old.body != new.body))
        || candidate.ground != GroundState::OnGround
    {
        candidate.velocity = (velocity - candidate.carry()).clean();
    }
    finite(candidate.velocity.finite() && (candidate.velocity + candidate.carry()).finite())?;
    Ok(Some(candidate))
}

fn prepare_pushes<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    dt: f32,
    scene: &impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) {
    let mut budget = min_f64(cfg.max_strength as f64 * dt as f64, f32::MAX as f64) as f32;
    scratch
        .impacts
        .sort_unstable_by_key(|impact| (impact.hit.contact.body.raw(), impact.order));
    for impacts in scratch
        .impacts
        .chunk_by(|lhs, rhs| lhs.hit.contact.body == rhs.hit.contact.body)
    {
        if budget <= 0. {
            break;
        }
        let mut strongest = None;
        for &Impact { hit, velocity, .. } in impacts {
            let contact = hit.contact;
            let normal = hit.normal().unit();
            let Some(inverse_mass) = scene.inverse_mass(contact.body, contact.position, normal)
            else {
                continue;
            };
            if inverse_mass <= 0. {
                continue;
            }
            let other = scene
                .velocity(contact.body, contact.position)
                .unwrap_or(V::ZERO);
            let closing_speed = (other - velocity).dot(normal);
            let impulse = closing_speed / (inverse_mass + cfg.inverse_mass);
            if impulse.is_finite() && impulse > 0. && strongest.is_none_or(|(old, _)| impulse > old)
            {
                strongest = Some((
                    impulse,
                    Push {
                        body: contact.body,
                        point: contact.position,
                        impulse: -normal,
                    },
                ));
            }
        }
        if let Some((magnitude, mut push)) = strongest {
            let applied = min_f32(magnitude, budget);
            push.impulse = (push.impulse * applied).clean();
            scratch.pushes.push(push);
            budget -= applied;
        }
    }
}
