use super::contacts::{evaluate_contact, sort_hits_canonical};
use super::slide::{blocking, record_impact, safe_fraction_refined};
use super::{DEPART_DEADBAND, Hit, Impact, PENETRATION_PUSH_RATE, Push, Scene, Scratch};
use crate::state::{
    CharacterContact, CharacterContactListener, GroundState, Position, Result, Runtime, Tuning,
    Vector,
};
use baryx_core::solver_sets::BodyType;
use baryx_foundation::{
    id::BodyId,
    math::{max_f32, min_f32, min_f64},
};

pub(super) struct KnockbackCandidate<V> {
    pub(super) unit_normal: V,
    pub(super) inv_m_body: f32,
    pub(super) body_into: f32,
    pub(super) recoil_speed: f32,
}

/// Single shared knockback eligibility & mass-ratio recoil check used across explicit recoil,
/// predictive planes, `dynamic_constraint_offset`, `last_blocker`, and mid-step sweeps.
pub(super) fn eval_knockback_candidate<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
pub(super) fn dynamic_constraint_offset<V: Vector, P: Position<V>, S: Scene<V, P>>(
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

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_pushes<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    dt: f32,
    gravity: V,
    state: Runtime<V, P>,
    previous_support: Option<CharacterContact<V, P>>,
    scene: &impl Scene<V, P>,
    scratch: &mut Scratch<V, P>,
) {
    scratch.pushes.clear();
    #[cfg(feature = "3d")]
    scratch.deferred.clear();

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
        for impact in impacts {
            let Impact { hit, velocity, .. } = *impact;
            let contact = hit.contact;
            if contact.peer.is_some() || contact.is_sensor || !contact.can_receive_impulses {
                continue;
            }
            let normal = hit.normal().unit();
            if normal == V::ZERO {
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
            } else if V::LINKS && contact.body.generation & 1 == 0 {
                contact.velocity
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
            #[cfg(feature = "3d")]
            if V::LINKS && contact.body.generation & 1 == 0 {
                if closing_speed.is_finite() && closing_speed > 0. {
                    if scratch.deferred.is_empty() {
                        scratch.deferred.reserve(2 * cfg.sweeps as usize);
                    }
                    scratch.deferred.push(super::DeferredPush {
                        body: contact.body,
                        point: contact.position,
                        normal,
                        speed: closing_speed,
                        order: impact.order,
                        down: g_dir,
                    });
                }
                continue;
            }
            let Some(inverse_mass) = scene.inverse_mass(contact.body, contact.position, normal)
            else {
                continue;
            };
            if inverse_mass <= 0. {
                continue;
            }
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
    #[cfg(feature = "3d")]
    {
        scratch.remaining_budget = max_f32(budget - total, 0.);
    }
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
pub(super) fn apply_dynamic_knockback<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
