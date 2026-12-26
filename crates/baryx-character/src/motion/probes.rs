use super::contacts::gather_contacts;
use super::ground::classify_ground;
use super::slide::blocking;
use super::{CastStatus, DEPART_DEADBAND, Hit, Rotation, Scene, Scratch};
use crate::state::{
    ActiveContacts, CharacterContactListener, GroundState, LedgeHit, LedgeProbeSettings, Position,
    Result, Runtime, Tuning, Vector, check, finite,
};
use baryx_foundation::math::{abs_f32, max_f32, min_f32, sqrt_f32};

#[allow(clippy::too_many_arguments)]
pub(crate) fn swap_shape<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    mut candidate: Runtime<V, P>,
    active: Option<&mut ActiveContacts<V, P>>,
    max_penetration_depth: f32,
    dt: Option<f32>,
    scene: &mut S,
    listener: &mut impl CharacterContactListener<V, P>,
    scratch: &mut Scratch<V, P>,
) -> Result<Option<Runtime<V, P>>> {
    finite(max_penetration_depth.is_finite())?;
    check(max_penetration_depth >= 0.)?;
    scratch.ignored_contacts.clear();
    let mut temp_active = core::mem::replace(&mut scratch.temp_active, ActiveContacts::empty());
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
        let was_grounded = old_ground.is_some();
        candidate.detach();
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
        let Some(active) = active else {
            return Ok(None);
        };
        core::mem::swap(active, &mut temp_active);

        Ok(Some(candidate))
    })();
    scratch.temp_active = temp_active;
    res
}

/// Fills a fixed-size stack buffer with deterministic candidate clearance offsets within
/// `max_offset`, sorted ascending by distance (with canonical coordinate tie-breaking).
pub(crate) fn generate_clearance_offsets<V: Vector, P: Copy>(
    cfg: Tuning<V>,
    rotation: impl Rotation<V>,
    max_offset: f32,
    blocking_hits: &[Hit<V, P>],
    out: &mut [V; 64],
) -> usize {
    let mut len = 0usize;
    let max_sq = (max_offset + 1.0e-5) * (max_offset + 1.0e-5);
    let mut push_candidate = |v: V| {
        let v = v.clean();
        let d2 = v.length_squared();
        if !v.finite() || d2 <= 1.0e-10 || d2 > max_sq || len >= out.len() {
            return;
        }
        if out[..len]
            .iter()
            .any(|&old| (old - v).length_squared() <= 1.0e-7)
        {
            return;
        }
        out[len] = v;
        len += 1;
    };

    // 1. Contact-guided depenetration hints from the failed centered shape check.
    let mut sum_hint = V::ZERO;
    let mut blocker_dirs = 0usize;
    for &hit in blocking_hits {
        if hit.contact.is_sensor || !hit.contact.can_push_character || hit.contact.separation >= 0.0
        {
            continue;
        }
        let n = hit.normal().unit();
        if n == V::ZERO {
            continue;
        }
        let depth = -hit.contact.separation + cfg.tolerance;
        sum_hint = (sum_hint + n * depth).clean();
        if blocker_dirs < 4 {
            let lat = if cfg.up == V::ZERO {
                n
            } else {
                n.lateral(cfg.up).unit()
            };
            if lat != V::ZERO {
                let d_exact = min_f32(depth, max_offset);
                push_candidate(lat * d_exact);
                for frac in [0.5_f32, 1.0] {
                    push_candidate(lat * (max_offset * frac));
                }
                blocker_dirs += 1;
            }
        }
    }
    let hint_len = sum_hint.length();
    if hint_len > 1.0e-5 {
        let clamped = if hint_len > max_offset {
            sum_hint * (max_offset / hint_len)
        } else {
            sum_hint
        };
        push_candidate(clamped);
        if cfg.up != V::ZERO {
            let lat = clamped.lateral(cfg.up);
            if lat.length_squared() > 1.0e-10 {
                push_candidate(lat);
            }
        }
    }

    // 2. Canonical orthonormal lateral ring lattice + upward vertical offsets.
    let (a, b) = V::ortho_basis(rotation.inverse().apply(cfg.up));
    let (t1, t2) = (rotation.apply(a), rotation.apply(b));
    let diag = core::f32::consts::FRAC_1_SQRT_2;
    let mut dirs = [V::ZERO; 10];
    let mut dir_count = 0usize;
    if t1 != V::ZERO {
        dirs[dir_count] = t1;
        dir_count += 1;
        dirs[dir_count] = -t1;
        dir_count += 1;
    }
    if t2 != V::ZERO {
        dirs[dir_count] = t2;
        dir_count += 1;
        dirs[dir_count] = -t2;
        dir_count += 1;
        if t1 != V::ZERO {
            for (sx, sy) in [(1.0_f32, 1.0_f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                dirs[dir_count] = (t1 * (sx * diag) + t2 * (sy * diag)).unit();
                dir_count += 1;
            }
        }
    }
    for frac in [0.25_f32, 0.5, 0.75, 1.0] {
        let r = max_offset * frac;
        for &dir in &dirs[..dir_count] {
            push_candidate(dir * r);
        }
    }
    if cfg.up != V::ZERO {
        for frac in [0.25_f32, 0.5, 1.0] {
            push_candidate(cfg.up * (max_offset * frac));
        }
        if t1 != V::ZERO && t2 == V::ZERO {
            // 2D platformer: also include diagonal up-and-away steps.
            for frac in [0.5_f32, 1.0] {
                let r = max_offset * frac;
                push_candidate((t1 * diag + cfg.up * diag) * r);
                push_candidate((-t1 * diag + cfg.up * diag) * r);
            }
        }
    }

    out[..len].sort_unstable_by(|a, b| {
        a.length_squared()
            .total_cmp(&b.length_squared())
            .then_with(|| a.total_cmp_coords(*b))
    });
    len
}

fn sweep_reached<V: Vector, P: Copy>(cfg: Tuning<V>, dist: f32, hit: Option<Hit<V, P>>) -> bool {
    let Some(h) = hit else {
        return true;
    };
    if dist <= 0.0 {
        return true;
    }
    let tol_frac = min_f32(cfg.tolerance / dist, 1.0e-3);
    h.fraction >= 1.0 - tol_frac
}

/// Checks whether displacing the active shape from `start` by `offset` is collision-free
/// using world-meter tolerance derived from `cfg.tolerance` (preventing long sweeps from
/// clipping thin walls).
pub(crate) fn can_reach_offset<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    start: P,
    offset: V,
    scene: &mut S,
) -> Result<bool> {
    let dist = offset.length();
    if dist <= cfg.tolerance * 1.0e-3 {
        return Ok(true);
    }
    let mut listener = crate::state::DefaultContactListener;
    let rotation = scene.rotation();
    let hit = blocking(
        scene,
        &mut listener,
        &[],
        start,
        rotation,
        offset,
        0.0,
        None,
        None,
        |_| true,
    )?;
    Ok(sweep_reached(cfg, dist, hit))
}

/// Verifies collision-free reachability for a stance switch along the true geometric center
/// and foot-alignment displacement (preventing shapes with shifted local centers or offsets
/// from teleporting across thin walls).
///
/// `check_sweep(use_target_shape, start, delta)` tests a single collision-free sweep leg.
pub(crate) fn can_reach_shape_switch<V: Vector, P: Position<V>>(
    cfg: Tuning<V>,
    orig_pos: P,
    candidate_pos: P,
    total_center_disp: V,
    mut check_sweep: impl FnMut(bool, P, V) -> Result<bool>,
) -> Result<bool> {
    if total_center_disp.length() <= cfg.tolerance * 1.0e-3 {
        return Ok(true);
    }
    if cfg.up == V::ZERO {
        return check_sweep(false, orig_pos, total_center_disp);
    }
    let disp_lat = total_center_disp.lateral(cfg.up);
    let disp_up_mag = total_center_disp.dot(cfg.up);
    let disp_up = (cfg.up * disp_up_mag).clean();

    // Primary path: lateral slide first (clears overhead lips while crouched), then vertical
    // shift (uses the target shape when shifting downward so crouching on a floor does not hit
    // the floor with the taller standing shape).
    if check_sweep(false, orig_pos, disp_lat)? {
        let mid_pos = orig_pos.shifted(disp_lat);
        let vert_ok = if disp_up_mag >= 0.0 {
            check_sweep(false, mid_pos, disp_up)?
        } else {
            let target_start = candidate_pos.shifted(-disp_up);
            check_sweep(true, target_start, disp_up)?
        };
        if vert_ok {
            return Ok(true);
        }
    }
    // Fallback for diagonal upward clearance offsets (e.g., stepping up and over a low lip):
    if disp_lat != V::ZERO && disp_up_mag > 0.0 {
        return check_sweep(false, orig_pos, total_center_disp);
    }
    Ok(false)
}

/// Deterministic 4-stage ledge / mantle query helper (zero heap allocations).
///
/// 1. Sweeps forward for a steep wall face within `settings.forward_reach`.
/// 2. Probes ceiling headroom and downward past the wall lip to locate a walkable top surface in
///    `[min_ledge_height, max_ledge_height]`.
/// 3. Re-probes walkable support & foot coverage at `stand_inset` and computes `stand_position`.
/// 4. Validates overhead ceiling sweep, horizontal lip sweep, and standing shape fit.
pub(crate) fn probe_ledge<V: Vector, P: Position<V>, S: Scene<V, P>>(
    cfg: Tuning<V>,
    state: Runtime<V, P>,
    forward: V,
    settings: LedgeProbeSettings,
    scene: &mut S,
    scratch: &mut Scratch<V, P>,
) -> Result<Option<LedgeHit<V, P>>> {
    let settings = settings.validate()?;
    finite(forward.finite())?;
    if cfg.up == V::ZERO {
        return Ok(None);
    }
    let dir = forward.lateral(cfg.up).unit();
    if dir == V::ZERO {
        return Ok(None);
    }
    let up = cfg.up;
    let start = state.position;
    let rotation = scene.rotation();
    let mut listener = crate::state::DefaultContactListener;

    // 1. Forward wall sweep.
    let Some(wall_hit) = blocking(
        scene,
        &mut listener,
        &[],
        start,
        rotation,
        dir * settings.forward_reach,
        0.0,
        None,
        None,
        |_| true,
    )?
    else {
        return Ok(None);
    };
    if !wall_hit.confirmed() || !cfg.steep(wall_hit.contact.surface_normal) {
        return Ok(None);
    }
    let mut wall_normal = wall_hit.contact.surface_normal.lateral(up).unit();
    if wall_normal == V::ZERO {
        wall_normal = wall_hit.normal().lateral(up).unit();
    }
    if wall_normal == V::ZERO || wall_normal.dot(dir) >= -1.0e-3 {
        return Ok(None);
    }
    let into_wall = -wall_normal;

    // 2. Ceiling cap + downward top-surface cast past the wall lip.
    let foot_offset = scene.foot_offset(up);
    let shape_center = scene.shape_center();
    let shape_horiz = shape_center.lateral(up);
    let wall_from_start_horiz = wall_hit.contact.position.difference(start).lateral(up);
    let wall_from_shape_horiz = (wall_from_start_horiz - shape_horiz).clean();
    let inset = max_f32(settings.top_inset, 0.02);
    let probe_horiz = (wall_from_start_horiz + into_wall * inset).clean();
    let probe_radius = 0.01_f32;
    let probe_margin = max_f32(cfg.tolerance * 4.0, 0.02);

    // Probe upward from the character's shape center so a thin high ceiling (e.g. y = 1.7)
    // clamps the Stage 2 downward start below the ceiling instead of landing on top of it,
    // while adding `probe_margin` so a ledge at exact `max_ledge_height` has `fraction > 0`.
    let desired_top_h = settings.max_ledge_height + probe_margin;
    let mut probe_top_h = desired_top_h;
    let mid_h = shape_center.dot(up);
    let up_target_h = foot_offset + desired_top_h + probe_radius;
    let up_dist = up_target_h - mid_h;
    if up_dist > cfg.tolerance {
        let up_origin = start.shifted(shape_horiz + up * mid_h);
        if let Some(ceil_hit) = scene.probe_sphere(up_origin, up * up_dist)?
            && ceil_hit.confirmed()
            && ceil_hit.status != CastStatus::InitialOverlap
            && ceil_hit.contact.surface_normal.dot(up) < -0.1
        {
            let ceil_y = ceil_hit.contact.position.difference(start).dot(up) - foot_offset;
            let ceil_cap = ceil_y - probe_radius - cfg.tolerance;
            probe_top_h = min_f32(probe_top_h, ceil_cap);
        }
    }
    if probe_top_h < settings.min_ledge_height {
        return Ok(None);
    }

    let ledge_slope_cos = match settings.max_ledge_slope_angle {
        Some(angle) => Tuning::<V>::new_slope(angle)?,
        None => cfg.slope_cos,
    };

    // Sample downward starting from `probe_top_h`; step down if an overhang starting only past
    // the wall face causes InitialOverlap or hits a surface above `max_ledge_height`.
    let height_span = max_f32(probe_top_h - settings.min_ledge_height, 0.0);
    let mut top_hit: Option<Hit<V, P>> = None;
    for frac in [1.0_f32, 0.72, 0.45] {
        let probe_h = settings.min_ledge_height + height_span * frac;
        let down_len = (probe_h - settings.min_ledge_height) + 0.05 + probe_radius;
        if down_len <= 0.02 {
            continue;
        }
        let probe_origin = start.shifted(probe_horiz + up * (foot_offset + probe_h + probe_radius));
        let Some(candidate) = scene.probe_sphere(probe_origin, -up * down_len)? else {
            break;
        };
        if !candidate.confirmed() {
            continue;
        }
        if candidate.status == CastStatus::InitialOverlap || candidate.fraction <= 1.0e-5 {
            continue;
        }
        let cand_h = candidate.contact.position.difference(start).dot(up) - foot_offset;
        if cand_h > settings.max_ledge_height + cfg.tolerance {
            continue;
        }
        top_hit = Some(candidate);
        break;
    }
    let Some(ledge) = top_hit else {
        return Ok(None);
    };

    let ledge_point = ledge.contact.position;
    let ledge_normal = ledge.contact.surface_normal.unit();
    let ledge_up_dot = ledge_normal.dot(up);
    if ledge_up_dot <= 1.0e-3 || ledge_up_dot < ledge_slope_cos {
        return Ok(None);
    }
    let ledge_height = ledge_point.difference(start).dot(up) - foot_offset;
    if ledge_height < settings.min_ledge_height - cfg.tolerance
        || ledge_height > settings.max_ledge_height + cfg.tolerance
    {
        return Ok(None);
    }

    // 3. Re-probe downward support AT the final horizontal `stand_inset` (plus back-foot
    // coverage) to reject narrow knife ledges and obtain exact uphill/downhill surface height.
    let horiz_extent = scene.directional_extent(into_wall);
    let stand_inset = max_f32(settings.top_inset, horiz_extent + cfg.padding);
    let stand_world_horiz = (wall_from_start_horiz + into_wall * stand_inset).clean();
    let max_slope_tan = sqrt_f32(max_f32(1.0 - ledge_slope_cos * ledge_slope_cos, 0.0))
        / max_f32(ledge_slope_cos, 1.0e-3);
    let probe_support_at =
        |scene: &mut S, target_horiz: V, dist_from_lip: f32| -> Result<Option<(f32, f32)>> {
            let max_rise = dist_from_lip * max_slope_tan + 0.05;
            let top_h = min_f32(
                probe_top_h,
                max_f32(
                    ledge_height + max_rise + probe_margin,
                    settings.min_ledge_height + probe_margin,
                ),
            );
            let min_h = max_f32(
                settings.min_ledge_height - cfg.tolerance,
                ledge_height - max_rise - 0.05,
            );
            for &h_start in &[
                top_h,
                min_f32(top_h, ledge_height + max_rise * 0.5 + probe_margin),
            ] {
                if h_start <= min_h {
                    continue;
                }
                let down_len = (h_start - min_h) + 0.05 + probe_radius;
                let origin =
                    start.shifted(target_horiz + up * (foot_offset + h_start + probe_radius));
                let Some(cand) = scene.probe_sphere(origin, -up * down_len)? else {
                    return Ok(None);
                };
                if !cand.confirmed()
                    || cand.status == CastStatus::InitialOverlap
                    || cand.fraction <= 1.0e-5
                {
                    continue;
                }
                let n = cand.contact.surface_normal.unit();
                let n_up = n.dot(up);
                if n_up <= 1.0e-3 || n_up < ledge_slope_cos {
                    return Ok(None);
                }
                let h = cand.contact.position.difference(start).dot(up) - foot_offset;
                if h < settings.min_ledge_height - cfg.tolerance
                    || h > settings.max_ledge_height + cfg.tolerance
                    || abs_f32(h - ledge_height) > max_rise + 0.05 + cfg.tolerance
                {
                    return Ok(None);
                }
                return Ok(Some((h, n_up)));
            }
            Ok(None)
        };

    let inset_delta = max_f32(stand_inset - inset, 0.0);
    let Some((stand_h, stand_up_dot)) = probe_support_at(scene, stand_world_horiz, inset_delta)?
    else {
        return Ok(None);
    };
    let back_foot_inset = horiz_extent * 0.35;
    let back_foot_horiz = (stand_world_horiz + into_wall * back_foot_inset).clean();
    if probe_support_at(scene, back_foot_horiz, inset_delta + back_foot_inset)?.is_none() {
        return Ok(None);
    }

    let slope_clearance = (horiz_extent + cfg.padding) / max_f32(stand_up_dot, 0.25) - horiz_extent;
    let stand_lift = stand_h + max_f32(slope_clearance, cfg.padding);
    let sweep_lift = max_f32(ledge_height + cfg.padding, stand_lift);
    let stand_horiz = (wall_from_shape_horiz + into_wall * stand_inset).clean();
    let stand_position = start.shifted(stand_horiz + up * stand_lift);

    // 4. Overhead ceiling sweep + horizontal mantle sweep + settle + standing shape fit test.
    let mut clearance_ok = true;
    if clearance_ok {
        let lift_delta = up * sweep_lift;
        let up_blocked = blocking(
            scene,
            &mut listener,
            &[],
            start,
            rotation,
            lift_delta,
            0.0,
            None,
            None,
            |_| true,
        )?;
        if !sweep_reached(cfg, sweep_lift, up_blocked) {
            clearance_ok = false;
        }
    }
    if clearance_ok {
        let lifted = start.shifted(up * sweep_lift);
        let horiz_dist = stand_horiz.length();
        let horiz_blocked = blocking(
            scene,
            &mut listener,
            &[],
            lifted,
            rotation,
            stand_horiz,
            0.0,
            None,
            None,
            |_| true,
        )?;
        if !sweep_reached(cfg, horiz_dist, horiz_blocked) {
            clearance_ok = false;
        }
    }
    if clearance_ok && sweep_lift > stand_lift + cfg.tolerance {
        let drop_dist = sweep_lift - stand_lift;
        let above_stand = start.shifted(stand_horiz + up * sweep_lift);
        let drop_blocked = blocking(
            scene,
            &mut listener,
            &[],
            above_stand,
            rotation,
            -up * drop_dist,
            0.0,
            None,
            None,
            |_| true,
        )?;
        if !sweep_reached(cfg, drop_dist, drop_blocked) {
            clearance_ok = false;
        }
    }
    if clearance_ok {
        scratch.hits.clear();
        scene.contacts(stand_position, cfg.tolerance, None, &mut scratch.hits)?;
        if scratch.hits.iter().any(|h| {
            !h.contact.is_sensor
                && h.contact.can_push_character
                && h.contact.separation < -settings.max_penetration_depth
        }) {
            clearance_ok = false;
        }
    }

    if !clearance_ok && settings.require_clearance {
        return Ok(None);
    }
    Ok(Some(LedgeHit {
        body: ledge.contact.body,
        shape: ledge.contact.shape,
        ledge_point,
        ledge_normal,
        wall_normal,
        stand_position,
        clearance_ok,
    }))
}
