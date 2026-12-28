use super::contacts::{adjusted_contact_velocity, contact_priority, point_velocity};
use super::slide::blocking;
use super::{
    Carrier, CastStatus, DEPART_DEADBAND, GROUND_AVG_MIN_COS, Hit, Rotation, Scene, Scratch,
};
use crate::state::{
    ActiveContacts, CharacterContact, CharacterContactListener, GroundState, MAX_ACTIVE_CONTACTS,
    Position, Result, Runtime, SupportHistory, Surface, Tuning, Vector, cmp_active_priority,
    finite,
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

/// Remove a peer from both the collision history and the final support solve.
pub(crate) fn exclude_peer<V: Vector, P: Position<V>, R: Rotation<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    active: &mut ActiveContacts<V, P>,
    peer: u64,
    rotation: R,
    shape_mid: f32,
    scratch: &mut Scratch<V, P>,
) {
    if state.support.is_some_and(|c| c.peer == Some(peer))
        || matches!(state.support_history, SupportHistory::Incomplete)
    {
        state.detach();
    }
    let SupportHistory::Complete {
        mut samples,
        mut refreshed,
    } = state.support_history
    else {
        active.entries.retain(|c| c.peer != Some(peer));
        return;
    };
    let Some(primary) = state.support else {
        return;
    };
    let mut remaining = [(primary, 0); MAX_ACTIVE_CONTACTS];
    let mut count = 0;
    let mut retained = 0;
    let mut codes = 0;
    let mut removed = false;
    let mut secondary_peer = false;
    active.entries.retain(|c| {
        let code = samples & 3;
        samples >>= 2;
        if c.peer == Some(peer) {
            removed |= code != 0;
            return false;
        }
        codes |= code << (2 * retained);
        retained += 1;
        if code != 0 {
            remaining[count] = (*c, (code - 1) as u8);
            count += 1;
            secondary_peer |= c.peer.is_some() && c.peer != primary.peer;
        }
        true
    });
    if removed {
        // Restore the gather order before summing or solving the groove constraints.
        let contacts = &mut remaining[..count];
        contacts.sort_unstable_by(|a, b| cmp_active_priority(&a.0, &b.0));
        state.detach();
        solve_ground(
            cfg,
            state,
            rotation,
            shape_mid,
            &mut scratch.vgroove_constraints,
            contacts.iter().copied(),
        );
        let Some(support) = &mut state.support else {
            return;
        };
        refreshed &= support.identity_key() == primary.identity_key();
        if refreshed {
            support.velocity = primary.velocity;
        }
        secondary_peer = contacts
            .iter()
            .any(|(c, _)| c.peer.is_some() && c.peer != support.peer);
        if !(state.velocity + support.velocity).finite() {
            state.detach();
            return;
        }
    }
    state.support_history = if secondary_peer {
        SupportHistory::Complete {
            samples: codes,
            refreshed,
        }
    } else {
        SupportHistory::Independent
    };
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

    let departed = state.departed;
    let mut has_peer = false;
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
        has_peer |= contact.peer.is_some();
        true
    });
    let contacts = scratch
        .hits
        .iter()
        .map(|hit| (hit.contact, contact_priority(scene, hit.contact)));
    let walkable = solve_ground(
        cfg,
        state,
        rotation,
        shape_mid,
        &mut scratch.vgroove_constraints,
        contacts,
    );
    if !has_peer || scratch.hits.len() < 2 {
        return;
    }
    let Some(primary) = state.support else {
        return;
    };
    // A walkable floor only averages walkable witnesses. A groove can depend
    // on any blocking plane, including vertical walls outside the foot volume.
    if walkable {
        scratch.hits.retain(|hit| {
            let c = hit.contact;
            c.identity_key() == primary.identity_key()
                || (c.surface_normal.dot(cfg.up) >= GROUND_AVG_MIN_COS
                    && c.normal.dot(cfg.up) > 1e-3
                    && !cfg.steep(c.surface_normal)
                    && in_supporting_volume(cfg, state.position, rotation, shape_mid, c.position))
        });
    }
    if !scratch
        .hits
        .iter()
        .any(|h| h.contact.peer.is_some() && h.contact.peer != primary.peer)
    {
        return;
    }
    // A sweep can already have recorded a deeper contact under the same key.
    // Retain the actual final samples and detect eviction or duplicate identities.
    state.support_history = SupportHistory::Incomplete;
    if scratch.hits.len() > MAX_ACTIVE_CONTACTS {
        return;
    }
    active.canonicalize();
    let mut samples = 0;
    for hit in &scratch.hits {
        let contact = hit.contact;
        let priority = contact_priority(scene, contact);
        let Ok(index) = active
            .entries
            .binary_search_by_key(&contact.identity_key(), CharacterContact::identity_key)
        else {
            return;
        };
        let shift = 2 * index;
        if (samples >> shift) & 3 != 0 {
            return;
        }
        samples |= u64::from(priority + 1) << shift;
        active.entries[index] = contact;
    }
    state.support_history = SupportHistory::Complete {
        samples,
        refreshed: false,
    };
}

/// Returns whether a walkable witness won without the groove probe.
fn solve_ground<V: Vector, P: Position<V>, R: Rotation<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    rotation: R,
    shape_mid: f32,
    constraints: &mut super::Constraints<V>,
    contacts: impl Iterator<Item = (CharacterContact<V, P>, u8)>,
) -> bool {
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
        let promoted = if touching_vel_count >= 2 && !constraints.planes.is_empty() {
            let probe = constraints.solve((avg_vel - cfg.up).clean());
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
    best_walkable.is_some()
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

pub(super) fn set_ground<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    contact: CharacterContact<V, P>,
) {
    state.support = Some(contact);
    state.support_history = SupportHistory::Independent;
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
