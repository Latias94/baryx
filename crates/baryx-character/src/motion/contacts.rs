use super::ground::classify_ground;
use super::{
    Carrier, ContactKey, DEPART_DEADBAND, Hit, PRIO_DYNAMIC, PRIO_KINEMATIC, PRIO_STATIC, Rotation,
    Scene, SceneVelocity, Scratch,
};
use crate::state::{
    ActiveContacts, CharacterContact, CharacterContactListener, GroundState, Position, Result,
    Runtime, SupportHistory, Tuning, Vector, cmp_active_priority, finite,
};
use alloc::vec::Vec;
use baryx_core::solver_sets::BodyType;
use baryx_foundation::{
    error::PhysicsError,
    math::{abs_f32, max_f32, min_f32, sqrt_f32},
};

pub(super) fn contact_priority<V: Vector, P: Position<V>>(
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

pub(super) struct AdjustedVelocity<V: Vector, P> {
    pub(super) point_velocity: V,
    pub(super) adjusted_linear: V,
    pub(super) adjusted_angular: V::Angular,
    pub(super) delta_linear: V,
    pub(super) angular_adjusted: bool,
    pub(super) body_origin: Option<P>,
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

pub(super) fn adjusted_contact_velocity<V: Vector, P: Position<V>, S: Scene<V, P>>(
    scene: &S,
    listener: &mut impl CharacterContactListener<V, P>,
    contact: CharacterContact<V, P>,
    base_vel: V,
    dt: Option<f32>,
) -> Result<AdjustedVelocity<V, P>> {
    adjusted_contact_velocity_view(scene, listener, contact, base_vel, dt)
}

pub(super) fn evaluate_contact<V: Vector, P: Position<V>, S: Scene<V, P>>(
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

pub(super) fn sort_hits_canonical<V: Vector, P: Position<V>>(hits: &mut [Hit<V, P>]) {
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
pub(super) fn filter_enhanced_internal_edges<V: Vector, P: Position<V>>(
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
                && tangent.dot(delta_tan) < -1.0e-5;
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
    raw.sort_unstable_by(|a, b| cmp_active_priority(&a.contact, &b.contact));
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
    cfg: Tuning<V>,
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
    let threshold = max_f32(cfg.tolerance, cfg.padding * 0.25);
    let mut keep_mask = [true; 256];
    let limit = len.min(256);
    for i in 0..limit {
        if !keep_mask[i] {
            continue;
        }
        let ci = reduced[i];
        if !ci.contact.can_push_character || ci.contact.separation >= -threshold {
            continue;
        }
        let ni = ci.normal();
        for j in (i + 1)..limit {
            if !keep_mask[j] {
                continue;
            }
            let cj = reduced[j];
            if !cj.contact.can_push_character || cj.contact.separation >= -threshold {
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
pub(super) fn gather_contacts<V: Vector, P: Position<V>, S: Scene<V, P>>(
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
    remove_conflicting_contacts(cfg, &mut scratch.reduced, &mut scratch.ignored_contacts);
    Ok(exceeded)
}

pub(crate) fn refresh_velocity<V: Vector, P: Position<V>>(
    state: &mut Runtime<V, P>,
    active: &mut ActiveContacts<V, P>,
    velocity_at: impl FnOnce(CharacterContact<V, P>) -> Result<Option<V>>,
) -> Result {
    // A world query cannot refresh a peer. Its cached support may be an average.
    let mut next = *state;
    let Some(primary) = next
        .support
        .as_mut()
        .filter(|contact| contact.peer.is_none())
    else {
        return Ok(());
    };
    // Always keep `primary`'s current contact position for rotating platforms;
    // only borrow the un-averaged surface normal from `active` when peer
    // averaging recorded the exact final primary sample in `Complete` history.
    let sample = active
        .entries
        .iter_mut()
        .find(|c| c.identity_key() == primary.identity_key());
    let mut surface = *primary;
    if matches!(next.support_history, SupportHistory::Complete { .. })
        && let Some(sample) = sample.as_deref()
    {
        surface.surface_normal = sample.surface_normal;
    }
    if let Some(velocity) = velocity_at(surface)? {
        finite(velocity.finite())?;
        primary.velocity = velocity.clean();
    } else {
        next.velocity = (state.velocity + state.carry()).clean();
        next.detach();
    }
    finite((next.velocity + next.carry()).finite())?;
    if let Some(primary) = next.support {
        if let Some(sample) = sample {
            sample.velocity = primary.velocity;
        }
        if let SupportHistory::Complete { refreshed, .. } = &mut next.support_history {
            *refreshed = true;
        }
    }
    *state = next;
    Ok(())
}

/// Refreshes active contacts and ground support without moving the character.
pub(crate) fn refresh_contacts<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    state: &mut Runtime<V, P>,
    active: &mut ActiveContacts<V, P>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result {
    // Support history indexes the canonical contacts, so publish them together.
    let mut next = *state;
    scratch.stage_contacts(|pending, scratch| {
        scratch.ignored_contacts.clear();
        pending.clear();
        next.max_hits_exceeded = gather_contacts(
            cfg,
            state.position,
            0.,
            None,
            None,
            None,
            scene,
            listener,
            scratch,
            pending,
        )?;
        classify_ground(
            cfg,
            &mut next,
            (state.velocity + state.carry()).clean(),
            state.ground == GroundState::OnGround,
            state.velocity.dot(cfg.up) > DEPART_DEADBAND,
            scene,
            scratch,
            None,
            pending,
        );
        pending.canonicalize();
        finite((next.velocity + next.carry()).finite())
    })?;
    scratch.commit_contacts(active);
    *state = next;
    Ok(())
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

pub(super) fn point_velocity<V: Vector, P: Position<V>>(
    scene: &impl Scene<V, P>,
    contact: CharacterContact<V, P>,
    dt: Option<f32>,
) -> Result<V> {
    point_velocity_view(scene, contact, dt)
}
