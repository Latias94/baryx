use super::contacts::{adjusted_contact_velocity, contact_priority, point_velocity};
use super::slide::blocking;
use super::{
    Carrier, CastStatus, DEPART_DEADBAND, GROUND_AVG_MIN_COS, Hit, Rotation, Scene, Scratch,
};
use crate::state::{
    ActiveContacts, CharacterContact, CharacterContactListener, GroundState, GroundSupport,
    Position, Result, Runtime, Surface, Tuning, Vector, finite,
};
use baryx_core::solver_sets::BodyType;
use baryx_foundation::math::{max_f32, min_f32};

pub(super) fn on_slope<V: Vector>(velocity: V, up: V, slope: V) -> V {
    let lateral = velocity.lateral(up);
    let denom = slope.dot(up);
    if denom <= 1e-4 {
        return lateral;
    }
    (lateral - up * (lateral.dot(slope) / denom)).clean()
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
pub(super) fn classify_ground<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
    let previous = state.support_contact().filter(|contact| {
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

    let departed = state.departed;

    // Scan all evaluated non-ignored contacts (`scratch.hits`) rather than the `max_hits`-capped
    // solver buffer so dense overlapping walls can never blind ground detection to the floor.
    scratch.hits.retain_mut(|raw| {
        let hit = ledge_normal(cfg, *raw, advanced_prev);
        let mut contact = hit.contact;
        if let Some(carry) =
            carrier.filter(|c| contact.peer.is_none() && contact.body == c.surface.body)
        {
            contact.velocity = carry.total_velocity;
        }
        if !hit.confirmed() || contact.is_sensor || !contact.can_push_character {
            return false;
        }
        if !cfg.in_support_band(contact.separation) {
            return false;
        }
        let rel_vel = world_vel - contact.velocity;
        let is_departed =
            departed.is_some_and(|s| contact.peer.is_none() && s.body == contact.body);
        if is_departed && rel_vel.dot(cfg.up) > DEPART_DEADBAND {
            return false;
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
            return false;
        }
        raw.contact = contact;

        true
    });
    let contacts = scratch
        .hits
        .iter()
        .map(|hit| (hit.contact, contact_priority(scene, hit.contact)));
    solve_ground(
        cfg,
        state,
        rotation,
        shape_mid,
        &mut scratch.vgroove_constraints,
        contacts,
    );
}

fn solve_ground<V: Vector, P: Position<V>, R: Rotation<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    rotation: R,
    shape_mid: f32,
    constraints: &mut super::Constraints<V>,
    contacts: impl Iterator<Item = (CharacterContact<V, P>, u8)>,
) {
    let mut touching = false;
    let mut best_walkable: Option<CharacterContact<V, P>> = None;
    let mut best_steep: Option<CharacterContact<V, P>> = None;
    let mut walkable_normal_sum = V::ZERO;
    let mut walkable_vel_sum = V::ZERO;
    let mut walkable_count: u32 = 0;
    let mut upward_normal_sum = V::ZERO;
    let mut upward_vel_sum = V::ZERO;
    let mut upward_count: u32 = 0;

    constraints.clear();
    let mut touching_vel_sum = V::ZERO;
    let mut touching_vel_count: u32 = 0;

    for (contact, priority) in contacts {
        touching = true;
        let n = contact.response_normal();
        constraints.add(n, n.dot(contact.velocity), priority, cfg.constraints, None);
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
        let raw_surface_normal = contact.surface_normal;
        if walkable_count > 1 {
            let avg_n = walkable_normal_sum.unit();
            if avg_n != V::ZERO && !cfg.steep(avg_n) {
                contact.surface_normal = avg_n;
            }
            contact.velocity = (walkable_vel_sum * (1.0 / walkable_count as f32)).clean();
        }
        state.support = Some(GroundSupport {
            contact,
            raw_surface_normal,
        });
        state.departed = None;
        state.ground = GroundState::OnGround;
    } else if let Some(mut contact) = best_steep {
        // V-groove probe (P0-6): if gravity (-up) cannot slide the character down any combination
        // of active touching constraints, promote wedged OnSteepGround -> OnGround.
        let avg_vel = if touching_vel_count > 0 {
            (touching_vel_sum * (1.0 / touching_vel_count as f32)).clean()
        } else {
            contact.velocity
        };
        let promoted = if touching_vel_count >= 2 && !constraints.planes.is_empty() {
            let probe = constraints.solve((avg_vel - cfg.up).clean());
            let rel_slide = (probe - avg_vel).clean();

            rel_slide.dot(cfg.up) >= -1e-3 && rel_slide.length_squared() <= 1e-4
        } else {
            false
        };
        if promoted {
            let raw_surface_normal = contact.surface_normal;
            contact.surface_normal = cfg.up;
            if upward_count > 1 {
                let avg_n = upward_normal_sum.unit();
                if avg_n != V::ZERO && !cfg.steep(avg_n) {
                    contact.surface_normal = avg_n;
                }
                contact.velocity = (upward_vel_sum * (1.0 / upward_count as f32)).clean();
            }
            state.support = Some(GroundSupport {
                contact,
                raw_surface_normal,
            });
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
    let base_vel = point_velocity(&scene.vel_view(), contact, None)?;
    contact.velocity =
        adjusted_contact_velocity(&scene.vel_view(), listener, contact, base_vel, None)?
            .point_velocity;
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

pub(super) fn set_ground<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    contact: CharacterContact<V, P>,
) {
    state.support = Some(GroundSupport {
        contact,
        raw_surface_normal: contact.surface_normal,
    });
    state.departed = None;
    state.ground = if cfg.steep(contact.surface_normal) {
        GroundState::OnSteepGround
    } else {
        GroundState::OnGround
    };
}

pub(super) fn landing<V: Vector, P: Copy>(cfg: Tuning<V>, hit: Hit<V, P>, relative: V) -> bool {
    walkable(cfg, hit) && relative.dot(cfg.up) < 0. && relative.dot(hit.normal()) < 0.
}

type AssistHit<V, P> = (Hit<V, P>, V, bool);

/// Sweep ordinary fixtures in the final frame, then the moving support in its
/// published frame. Lift keeps the ordinary hit on ties. Forward and downward
/// sweeps use the canonical fixture key. Return the displacement in the hit frame.
#[allow(clippy::too_many_arguments)]
pub(super) fn assist_sweep<V: Vector, P: Position<V>, S: Scene<V, P>>(
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
    start: P,
    delta: V,
    extra: f32,
    lift: bool,
) -> Result<Option<AssistHit<V, P>>> {
    let rotation = scene.rotation();
    let ordinary = blocking(
        scene,
        listener,
        &[],
        start,
        rotation,
        delta,
        extra,
        None,
        dt,
        |hit| {
            hit.contact.peer.is_some() || carrier.is_none_or(|c| c.surface.body != hit.contact.body)
        },
    )?;
    if let Some(carry) = carrier {
        let inv = carry.motion.rotation.inverse();
        let relative = inv.apply(delta);
        let hit = blocking(
            scene,
            listener,
            &[],
            carry.motion.rewind(start, 1.),
            inv.compose(rotation),
            relative,
            extra,
            None,
            dt,
            |hit| hit.contact.peer.is_none() && hit.contact.body == carry.surface.body,
        )?;
        if let Some(hit) = hit
            && ordinary.is_none_or(|old| {
                if lift {
                    hit.fraction < old.fraction
                } else {
                    hit.fraction
                        .total_cmp(&old.fraction)
                        .then(hit.contact.shape.raw().cmp(&old.contact.shape.raw()))
                        .is_lt()
                }
            })
        {
            return Ok(Some((hit, relative, true)));
        }
    }
    Ok(ordinary.map(|hit| (hit, delta, false)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sweep_down<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    start: P,
    down: V,
    carrier: Option<Carrier<V, P, S::Rotation>>,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    stair: bool,
) -> Result<Option<(P, Hit<V, P>)>> {
    let mut cast_pair =
        |extra| assist_sweep(scene, listener, carrier, dt, start, down, extra, false);
    // Stair trials keep the inflated lip hit for the subsequent tread probe.
    // At short time steps the bare shape may still miss the lip entirely.
    // Prefer inflated down-sweep (`extra_convex_radius = padding`, P1-6) on genuine walkable
    // flat/sloped faces so landing on slopes keeps full normal padding clearance; fall back to
    // uninflated + lowered when already within padding or when lateral padding inflation grazes
    // a steep riser/ledge corner (`[padding * sin(max_slope), padding]` dead zone).
    if cfg.padding > 0.
        && let Some((mut hit, _, carried)) = cast_pair(cfg.padding)?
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
    let Some((mut hit, _, carried)) = cast_pair(0.)? else {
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

pub(super) fn walkable<V: Vector, P: Copy>(cfg: Tuning<V>, hit: Hit<V, P>) -> bool {
    hit.confirmed()
        && !hit.contact.is_sensor
        && !cfg.steep(hit.contact.surface_normal)
        && hit.contact.normal.dot(cfg.up) > 1e-3
}

pub(super) fn same_ledge<V: Vector, P: Position<V>>(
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

pub(super) fn ledge_normal<V: Vector, P: Position<V>>(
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
pub(super) fn floor<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
    let base_vel = point_velocity(&scene.vel_view(), vel_contact, dt)?;
    hit.contact.velocity =
        adjusted_contact_velocity(&scene.vel_view(), listener, hit.contact, base_vel, dt)?
            .point_velocity;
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
            // The first sweep used the published platform pose. Spend only the
            // remaining snap budget on following it, sweeping past that body.
            let remaining = max_f32(0., (cfg.snap - snapped.difference(position)).dot(-cfg.up));
            let down = cfg.up * -min_f32(-descent, remaining);
            let platform = hit.contact.body;
            if let Some(blocker) = blocking(
                scene,
                listener,
                &[],
                snapped,
                scene.rotation(),
                down,
                0.,
                None,
                Some(dt),
                |h| h.contact.peer.is_some() || h.contact.body != platform,
            )? {
                if !walkable(cfg, blocker) {
                    return Ok(None);
                }
                (snapped, hit) = lowered(cfg, snapped, down, blocker);
                hit.contact.had_collision = true;
            } else if -descent > remaining {
                // The carrier has left the support band. Do not attach mid-air.
                return Ok(None);
            } else {
                snapped = snapped.shifted(down);
                hit.contact = motion.advance_contact(hit.contact, 1.);
            }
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
        state.support_contact(),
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
