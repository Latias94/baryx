use crate::state::{
    CharacterContact, GroundState, Position, Result, Runtime, Tuning, UpdateSettings, Vector,
    check, finite,
};
use alloc::vec::Vec;
use baryx_foundation::{
    id::BodyId,
    math::{max_f32, min_f32, min_f64},
};

#[derive(Clone, Copy)]
pub(crate) struct Hit<V, P> {
    pub(crate) contact: CharacterContact<V, P>,
    pub(crate) fraction: f32,
}

impl<V: Vector, P: Copy> Hit<V, P> {
    fn normal(self) -> V {
        if self.contact.normal.dot(self.contact.surface_normal) >= 0.99999 {
            self.contact.surface_normal
        } else {
            self.contact.normal
        }
    }
}

pub(crate) trait Scene<V: Vector, P: Position<V>> {
    fn contacts(&mut self, position: P, margin: f32, out: &mut Vec<Hit<V, P>>) -> Result;
    fn cast(
        &self,
        position: P,
        delta: V,
        accept: impl FnMut(Hit<V, P>) -> bool,
    ) -> Result<Option<Hit<V, P>>>;
    fn velocity(&self, body: BodyId, point: P) -> Option<V>;
    fn inverse_mass(&self, body: BodyId, point: P, direction: V) -> Option<f32>;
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
    constraints: Constraints<V>,
    impacts: Vec<Impact<V, P>>,
    pub(crate) pushes: Vec<Push<V, P>>,
}

impl<V: Vector, P> Default for Scratch<V, P> {
    fn default() -> Self {
        Self {
            hits: Vec::new(),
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
struct Carrier<V> {
    body: BodyId,
    velocity: V,
}

#[derive(Clone, Copy)]
struct Travel<V, P> {
    wish: V,
    carrier: Option<Carrier<V>>,
    support: Option<CharacterContact<V, P>>,
    dt: f32,
}

pub(crate) fn refresh_velocity<V: Vector, P: Position<V>>(
    state: &mut Runtime<V, P>,
    velocity_at: impl FnOnce(BodyId, P) -> Option<V>,
) {
    if let Some(contact) = &mut state.support {
        if let Some(velocity) = velocity_at(contact.body, contact.position) {
            contact.velocity = velocity.clean();
        } else {
            state.velocity = (state.velocity + state.carry()).clean();
            state.detach();
        }
    }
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

    refresh_velocity(&mut state, |body, point| scene.velocity(body, point));
    let prev_carry = state.carry();
    let previous_support = state
        .support
        .filter(|_| state.ground == GroundState::OnGround);
    let jumping = state.velocity.dot(cfg.up) > 0.;
    state.position = recover(cfg, state.position, scene, scratch)?;
    sample_ground(cfg, &mut state, scene, scratch, None, dt, jumping)?;
    let initial = state;
    let grounded = state.ground == GroundState::OnGround;
    let mut wish = state.velocity;
    if grounded {
        if let Some(contact) = state.support {
            let lateral = wish.lateral(cfg.up);
            let slope = contact.surface_normal;
            wish = (lateral - cfg.up * (lateral.dot(slope) / slope.dot(cfg.up))).clean();
        }
    } else {
        wish = (wish + gravity * dt + prev_carry).clean();
        if state.ground == GroundState::OnSteepGround
            && let Some(contact) = state.support
        {
            let downhill = contact.surface_normal.lateral(cfg.up).unit();
            wish = (wish - downhill * min_f32(wish.dot(downhill), 0.)).clean();
        }
    }
    let support = state.support.filter(|_| grounded);
    let carrier = support
        .or(previous_support.filter(|_| jumping))
        .filter(|contact| contact.velocity != V::ZERO)
        .map(|contact| Carrier {
            body: contact.body,
            velocity: contact.velocity,
        });
    if let Some(carrier) = carrier.filter(|_| grounded) {
        wish = (wish + carrier.velocity).clean();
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

    let wanted = (wish * dt).lateral(cfg.up);
    let heading = wanted.unit();
    let progress = |point: P| point.difference(initial.position).dot(heading);
    if assists.walk_stairs
        && can_step(cfg, initial, wanted)
        && progress(position) + cfg.tolerance < wanted.length()
        && let Some((raised, contact)) = stairs(cfg, initial.position, wanted, scene)?
        && progress(raised) > progress(position) + cfg.tolerance
    {
        state.position = raised;
        state.velocity = wish;
        scratch.impacts.clear();
        install_ground(&mut state, contact, scene);
    } else {
        sample_ground(cfg, &mut state, scene, scratch, carrier, dt, jumping)?;
        if assists.stick_to_floor
            && grounded
            && !jumping
            && state.ground != GroundState::OnGround
            && let Some((snapped, contact)) = floor(cfg, state.position, state.velocity, scene)?
        {
            state.position = snapped;
            install_ground(&mut state, contact, scene);
        }
    }

    if state.ground == GroundState::OnGround {
        let carried = carrier.map_or(V::ZERO, |carry| carry.velocity);
        state.velocity = (state.velocity - carried).lateral(cfg.up);
    }
    finite(
        state.position.finite()
            && state.velocity.finite()
            && (state.velocity + state.carry()).finite(),
    )?;
    prepare_pushes(cfg, dt, scene, scratch);
    Ok(state)
}

fn recover<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    mut position: P,
    scene: &mut impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<P> {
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
        if distance <= cfg.tolerance * 0.125 || !distance.is_finite() {
            break;
        }
        let length = min_f32(distance, budget);
        position = position.shifted(correction * (length / distance));
        budget -= length;
    }
    Ok(position)
}

fn sample_ground<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    scene: &mut impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
    carrier: Option<Carrier<V>>,
    dt: f32,
    jumping: bool,
) -> Result {
    let previous = state.support.filter(|contact| {
        state.ground == GroundState::OnGround
            && contact.normal.dot(contact.surface_normal) < 0.99999
    });
    state.detach();
    scene.contacts(state.position, cfg.margin(), &mut scratch.hits)?;
    let mut touching = false;
    let mut best = None;
    let mut scan = |hits: &[Hit<V, P>], only_carrier: bool| {
        for mut hit in hits.iter().copied() {
            let mut contact = hit.contact;
            let carried_body = carrier.is_some_and(|carried| carried.body == contact.body);
            if only_carrier != carried_body || contact.separation > cfg.band() {
                continue;
            }
            touching = true;
            if cfg.steep(contact.surface_normal)
                && let Some(support) = previous.filter(|&support| same_ledge(cfg, support, contact))
            {
                contact.surface_normal = support.surface_normal;
                hit.contact = contact;
            }
            let alignment = contact.surface_normal.dot(cfg.up);
            if !jumping
                && alignment > 1e-3
                && hit.normal().dot(cfg.up) > 1e-3
                && best.is_none_or(|old: Hit<V, P>| {
                    alignment
                        .total_cmp(&old.contact.surface_normal.dot(cfg.up))
                        .then(old.contact.separation.total_cmp(&contact.separation))
                        .then(old.contact.shape.raw().cmp(&contact.shape.raw()))
                        .then(old.contact.subshape.cmp(&contact.subshape))
                        .is_gt()
                })
            {
                best = Some(hit);
            }
        }
    };
    scan(&scratch.hits, false);
    if let Some(carried) = carrier {
        scene.contacts(
            state.position.shifted(-carried.velocity * dt),
            cfg.margin(),
            &mut scratch.hits,
        )?;
        scan(&scratch.hits, true);
    }
    if let Some(hit) = best {
        install_ground(state, hit, scene);
        if cfg.steep(hit.contact.surface_normal) {
            state.ground = GroundState::OnSteepGround;
        }
    } else if touching && !jumping {
        state.ground = GroundState::NotSupported;
    }
    Ok(())
}

pub(crate) fn install_ground<V: Vector, P: Position<V>>(
    state: &mut Runtime<V, P>,
    hit: Hit<V, P>,
    scene: &impl Scene<V, P>,
) {
    let mut contact = hit.contact;
    contact.velocity = scene
        .velocity(contact.body, contact.position)
        .unwrap_or(V::ZERO)
        .clean();
    state.support = Some(contact);
    state.ground = GroundState::OnGround;
}

fn add_block<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    constraints: &mut Constraints<V>,
    hit: Hit<V, P>,
    carrier: Option<Carrier<V>>,
) -> bool {
    let normal = hit.normal();
    let carry = carrier
        .filter(|carried| carried.body == hit.contact.body)
        .map_or(V::ZERO, |carry| carry.velocity);
    let mut added = constraints.add(normal, normal.dot(carry), cfg.constraints);
    let surface = hit.contact.surface_normal;
    if surface.dot(cfg.up) > 1e-3 && cfg.steep(surface) && normal.dot(cfg.up) > 0. {
        let downhill = surface.lateral(cfg.up).unit();
        added |= constraints.add(downhill, downhill.dot(carry), cfg.constraints);
    }
    added
}

fn slide<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    mut position: P,
    travel: Travel<V, P>,
    scene: &impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<(P, V)> {
    scratch.constraints.clear();
    let mut budget = cfg.constraints;
    let mut previous = None;
    let grazes = |hit, displacement| {
        travel
            .support
            .is_some_and(|support| scene.grazes_support(hit, support, displacement))
    };
    for &hit in scratch
        .hits
        .iter()
        .filter(|hit| hit.contact.separation <= cfg.band())
        .take(cfg.max_hits)
    {
        let body = hit.contact.body;
        let relative = travel.wish
            - travel
                .carrier
                .filter(|carry| carry.body == body)
                .map_or(V::ZERO, |carry| carry.velocity);
        if grazes(hit, relative * travel.dt) {
            continue;
        }
        let normal = hit.normal();
        if previous.is_some_and(|(owner, direction): (BodyId, V)| {
            owner == body && direction.dot(normal) >= cfg.reduction_cos
        }) {
            continue;
        }
        previous = Some((body, normal));
        if add_block(cfg, &mut scratch.constraints, hit, travel.carrier) {
            scratch.impacts.push(Impact {
                hit,
                velocity: travel.wish,
                order: scratch.impacts.len(),
            });
        }
    }
    let mut remaining = travel.dt;
    for _ in 0..cfg.sweeps {
        let velocity = V::solve(&scratch.constraints.planes, travel.wish);
        if remaining <= cfg.min_time || velocity == V::ZERO {
            return Ok((position, velocity));
        }
        let displacement = velocity * remaining;
        let ordinary = blocking(scene, position, displacement, |hit| {
            travel
                .carrier
                .is_none_or(|carry| carry.body != hit.contact.body)
                && !grazes(hit, displacement)
        })?;
        let mut first = ordinary.map(|hit| (hit, displacement));
        if let Some(carry) = travel.carrier {
            let relative = (velocity - carry.velocity) * remaining;
            let frame = position.shifted(-carry.velocity * (travel.dt - remaining));
            if let Some(hit) = blocking(scene, frame, relative, |hit| {
                hit.contact.body == carry.body && !grazes(hit, relative)
            })? && first.is_none_or(|(old, _)| {
                hit.fraction
                    .total_cmp(&old.fraction)
                    .then(hit.contact.shape.raw().cmp(&old.contact.shape.raw()))
                    .is_lt()
            }) {
                first = Some((hit, relative));
            }
        }
        let Some((hit, relative)) = first else {
            return Ok((position.shifted(displacement), velocity));
        };

        position = position.shifted(displacement * safe_fraction(cfg, hit, relative));
        scratch.impacts.push(Impact {
            hit,
            velocity,
            order: scratch.impacts.len(),
        });
        if budget == 0 || !add_block(cfg, &mut scratch.constraints, hit, travel.carrier) {
            return Ok((position, V::ZERO));
        }
        budget -= 1;
        remaining *= 1. - hit.fraction;
    }
    Ok((position, V::ZERO))
}

fn blocking<V: Vector, P: Position<V>>(
    scene: &impl Scene<V, P>,
    position: P,
    displacement: V,
    mut include: impl FnMut(Hit<V, P>) -> bool,
) -> Result<Option<Hit<V, P>>> {
    if displacement == V::ZERO {
        return Ok(None);
    }
    let epsilon = displacement.length() * 1e-5;
    scene.cast(position, displacement, |hit| {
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
    scene: &impl Scene<V, P>,
) -> Result<Option<(P, Hit<V, P>)>> {
    let Some(mut hit) = blocking(scene, start, down, |_| true)? else {
        return Ok(None);
    };
    let fraction = max_f32(hit.fraction - cfg.padding / down.length(), 0.);
    hit.contact.separation += (hit.fraction - fraction) * -hit.normal().dot(down);
    Ok(Some((start.shifted(down * fraction), hit)))
}

fn walkable<V: Vector, P: Copy>(cfg: Tuning<V>, hit: Hit<V, P>) -> bool {
    !cfg.steep(hit.contact.surface_normal) && hit.normal().dot(cfg.up) > 1e-3
}

fn same_ledge<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    face: CharacterContact<V, P>,
    edge: CharacterContact<V, P>,
) -> bool {
    face.shape == edge.shape
        && face.subshape == edge.subshape
        && edge.normal.dot(face.surface_normal) > 1e-3
        && edge.normal.dot(cfg.up) > 1e-3
        && edge
            .position
            .difference(face.position)
            .dot(face.surface_normal)
            .abs()
            <= cfg.tolerance
}

fn floor<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    position: P,
    velocity: V,
    scene: &impl Scene<V, P>,
) -> Result<Option<(P, Hit<V, P>)>> {
    if cfg.up == V::ZERO {
        return Ok(None);
    }
    let Some((snapped, hit)) = sweep_down(cfg, position, cfg.snap, scene)? else {
        return Ok(None);
    };
    if !walkable(cfg, hit) {
        return Ok(None);
    }
    let ground_velocity = scene
        .velocity(hit.contact.body, hit.contact.position)
        .unwrap_or(V::ZERO);
    Ok(((velocity - ground_velocity).dot(cfg.up) <= 0.).then_some((snapped, hit)))
}

pub(crate) fn stick_to_floor<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    scene: &impl Scene<V, P>,
) -> Result<bool> {
    if state.velocity.dot(cfg.up) > 0. {
        return Ok(false);
    }
    let velocity = state.velocity + state.carry();
    let Some((position, contact)) = floor(cfg, state.position, velocity, scene)? else {
        return Ok(false);
    };
    state.position = position;
    install_ground(state, contact, scene);
    Ok(true)
}

pub(crate) fn stairs<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    start: P,
    forward: V,
    scene: &impl Scene<V, P>,
) -> Result<Option<(P, Hit<V, P>)>> {
    let forward = forward.lateral(cfg.up);
    if blocking(scene, start, cfg.step_up, |_| true)?.is_some() {
        return Ok(None);
    }
    let lifted = start.shifted(cfg.step_up);
    if blocking(scene, lifted, forward, |_| true)?.is_some() {
        return Ok(None);
    }
    let down = -cfg.step_up + cfg.step_extra;
    let Some((position, mut hit)) = sweep_down(cfg, lifted.shifted(forward), down, scene)? else {
        return Ok(None);
    };
    if cfg.step_test > forward.length() {
        let probe = forward.unit() * cfg.step_test;
        if blocking(scene, lifted, probe, |_| true)?.is_some() {
            return Ok(None);
        }
        let Some((probe_position, face)) = sweep_down(cfg, lifted.shifted(probe), down, scene)?
        else {
            return Ok(None);
        };
        if !walkable(cfg, face) {
            return Ok(None);
        }
        if !walkable(cfg, hit)
            && probe_position.difference(start).dot(cfg.up) > cfg.tolerance
            && same_ledge(cfg, face.contact, hit.contact)
        {
            hit.contact.surface_normal = face.contact.surface_normal;
        }
    }
    Ok(walkable(cfg, hit).then_some((position, hit)))
}

pub(crate) fn clearance<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    position: P,
    scene: &mut impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<bool> {
    scene.contacts(position, cfg.tolerance, &mut scratch.hits)?;
    Ok(scratch
        .hits
        .iter()
        .all(|hit| hit.contact.separation >= -cfg.tolerance))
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
