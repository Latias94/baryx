use super::constraints::{record_steep_constraint, solve_slide};
use super::contacts::{contact_priority, gather_contacts};
use super::dynamics::{dynamic_constraint_offset, eval_knockback_candidate};
use super::ground::{landing, ledge_normal, on_slope};
use super::{CastStatus, ContactKey, Hit, Impact, REFERENCE_HZ, Rotation, Scene, Scratch, Travel};
use crate::state::{
    ActiveContacts, CharacterContact, CharacterContactListener, Position, Result, Tuning, Vector,
    finite,
};
use alloc::vec::Vec;
use baryx_foundation::{
    id::BodyId,
    math::{max_f32, min_f32},
};

/// Unified iterative space-time `MoveShape` solver (P0-2, P0-4, P1-1, P1-2).
pub(super) fn move_shape<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
        scene.set_peer_interval(travel.dt - remaining, remaining);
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
            scratch.crushed |= scratch.constraints.pinched();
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
            if remaining <= cfg.min_time
                || (velocity == V::ZERO && travel.carrier.is_none() && scene.peer_duration() == 0.)
            {
                return Ok((position, velocity, exceeded));
            }
            let displacement = velocity * remaining;
            let rotation = scene.rotation();
            scene.set_peer_interval(travel.dt - remaining, remaining);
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

            let safe = if hit.contact.peer.is_some() {
                safe_fraction(cfg, hit, relative - hit.contact.velocity * remaining)
            } else if in_carrier_frame {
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
            scratch.crushed |= scratch.constraints.pinched();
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

pub(super) fn record_impact<V: Vector, P: Copy>(
    impacts: &mut Vec<Impact<V, P>>,
    hit: Hit<V, P>,
    velocity: V,
) {
    if hit.confirmed() && !hit.contact.is_sensor {
        impacts.push(Impact {
            hit,
            velocity,
            order: impacts.len(),
        });
    }
}

pub(super) fn recovery_fraction(speed: f32, dt: f32) -> f32 {
    if speed == 0. || speed == 1. || dt == 1. / REFERENCE_HZ {
        speed
    } else {
        1. - baryx_foundation::math::powf(1. - speed, dt * REFERENCE_HZ)
    }
}

pub(super) fn constrained_overlap<V: Vector, P: Copy>(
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
pub(super) fn blocking<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
    let duration = scene.peer_duration();
    if displacement == V::ZERO && duration == 0. {
        return Ok(None);
    }

    scene.cast(
        position,
        rotation,
        displacement,
        extra_radius,
        support,
        dt,
        listener,
        |hit| {
            let relative = if hit.contact.peer.is_some() {
                displacement - hit.contact.velocity * duration
            } else {
                displacement
            };
            !hit.contact.is_sensor
                && !ignored.contains(&hit.key())
                && include(hit)
                && relative.dot(hit.normal()) < -relative.length() * 1e-5
        },
    )
}

pub(super) fn safe_fraction<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    hit: Hit<V, P>,
    displacement: V,
) -> f32 {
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
pub(super) fn safe_fraction_refined<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
