use super::contacts::{
    adjusted_contact_velocity, contact_priority, gather_contacts, point_velocity,
};
use super::dynamics::{apply_dynamic_knockback, prepare_pushes};
use super::ground::{classify_ground, floor, on_slope, set_ground};
use super::slide::{
    blocking, constrained_overlap, move_shape, recovery_fraction, safe_fraction_refined,
};
use super::stairs::{stair_preconditions, stairs_impl, steer_stair_forward};
use super::{Carrier, DEPART_DEADBAND, Hit, REFERENCE_HZ, Rotation, Scene, Scratch, Travel};
use crate::state::{
    ActiveContacts, CharacterContactListener, GroundState, Position, Result, Runtime, Tuning,
    UpdateSettings, Vector, check, finite,
};
use baryx_foundation::{
    id::BodyId,
    math::{max_f32, min_f32},
};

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
    scratch.crushed = false;
    scratch.impacts.clear();
    scratch.pushes.clear();
    scratch.ignored_contacts.clear();
    scratch.knocked_bodies.clear();
    active.clear();

    let previous_support = state.grounded_support();
    let mut inherited = if let Some(contact) = state.grounded_surface() {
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
    let support = state.grounded_surface();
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
    // Slope projection and travel use the aggregate walkable normal.
    let support = state.grounded_support();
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
    let first_slide_impact = scratch.impacts.len();
    let (position, solved, slide_exceeded) = move_shape(
        cfg,
        state.position,
        travel,
        scene,
        listener,
        scratch,
        active,
    )?;
    scene.set_peer_interval(dt, 0.);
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
            listener,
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
                scratch.impacts.retain(|impact| {
                    let contact = impact.hit.contact;
                    let on_tread = if let Some(peer) = hit.contact.peer {
                        contact.peer == Some(peer)
                    } else {
                        contact.peer.is_none() && contact.surface() == hit.contact.surface()
                    };
                    let normal = impact.hit.normal().lateral(cfg.up);
                    !(impact.order >= first_slide_impact
                        && on_tread
                        && blocks_heading(impact.hit)
                        && normal.dot(raised.difference(pre_stair)) < -cfg.tolerance * 0.5)
                });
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
                .support_contact()
                .is_some_and(|c| c.peer.is_none() && c.body == carry.surface.body)
        {
            carry.total_velocity
        } else if let Some((v_body, chord)) = virtual_support_carry
            && state
                .support_contact()
                .is_some_and(|c| c.peer.is_none() && c.body == v_body)
        {
            chord
        } else {
            state.carry()
        };
        state.velocity = (state.velocity - carried).lateral(cfg.up);
    } else if state.support_contact().is_none()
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
    state.crushed = scratch.crushed;
    active.canonicalize();
    finite(
        state.position.finite()
            && state.velocity.finite()
            && (state.velocity + state.carry()).finite(),
    )?;
    prepare_pushes(cfg, dt, gravity, state, previous_support, scene, scratch);
    Ok(state)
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
        scratch.crushed |= scratch.constraints.pinched();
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
