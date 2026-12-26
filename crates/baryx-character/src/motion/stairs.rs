use super::contacts::contact_priority;
use super::ground::{same_ledge, sweep_down, walkable};
use super::slide::{blocking, safe_fraction};
use super::{Carrier, DEPART_DEADBAND, Hit, Impact, Rotation, Scene, Scratch};
use crate::state::{
    CharacterContact, CharacterContactListener, GroundState, Position, Result, Runtime, Tuning,
    Vector,
};
use baryx_foundation::math::min_f32;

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

pub(super) fn steer_stair_forward<V: Vector, P: Copy>(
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
pub(super) fn stairs_impl<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
