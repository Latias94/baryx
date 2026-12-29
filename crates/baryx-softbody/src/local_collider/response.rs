use super::*;

/// Pre-interpolates all local proxy colliders ONCE per substep into a preallocated scratch buffer.
pub(crate) fn prepare_local_colliders(
    colliders: &[LocalColliderState],
    prev_alpha: f32,
    alpha: f32,
    out: &mut Vec<PreparedLocalCollider>,
) {
    out.clear();
    for c in colliders {
        out.push(PreparedLocalCollider::from_state(c, prev_alpha, alpha));
    }
}

/// Pure position clearance pass against substep-prepared local proxy colliders.
pub(crate) fn project_local_colliders_clearance(
    colliders: &[PreparedLocalCollider],
    x: &mut [Vec3],
    w: &[f32],
    radii: &[f32],
    margin: f32,
    collider_mask: impl Fn(usize) -> u32,
) {
    if colliders.is_empty() {
        return;
    }
    for (i, pos) in x.iter_mut().enumerate() {
        if w[i] <= 0.0 {
            continue;
        }
        let mask = collider_mask(i);
        if mask == 0 {
            continue;
        }
        let r = radii[i] + margin;
        for c in colliders {
            if (c.collision_group & mask) == 0 {
                continue;
            }
            if let Some((normal, depth, _)) = c.evaluate_contact(*pos, r) {
                *pos = (*pos + normal * depth).flush_subnormal();
            }
        }
    }
}

/// Single split-impulse projection and Coulomb impulse per particle/collider pair.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_local_colliders_velocity(
    colliders: &[PreparedLocalCollider],
    tick_dt: f32,
    previous: &[Vec3],
    x: &mut [Vec3],
    vel: &mut [Vec3],
    w: &[f32],
    radii: &[f32],
    margin: f32,
    collider_mask: impl Fn(usize) -> u32,
    carried_vel: impl Fn(usize, Vec3) -> Vec3,
) {
    if colliders.is_empty() {
        return;
    }
    let inv_dt = if tick_dt > 1e-12 { 1.0 / tick_dt } else { 0.0 };
    let apply_impulse = |v: &mut Vec3, normal: Vec3, v_surf: Vec3, friction: f32| {
        let v_rel = *v - v_surf;
        let vn = v_rel.dot(normal);
        if vn < 0.0 {
            let v_norm = normal * vn;
            let v_tan = v_rel - v_norm;
            let vt_len = v_tan.length();
            let mut dv = -v_norm;
            if vt_len > 1e-10 && friction > 0.0 {
                let frac = min_f32(1.0, friction * (-vn) / vt_len);
                dv -= v_tan * frac;
            }
            *v = (*v + dv).flush_subnormal();
        }
    };

    for i in 0..x.len() {
        if w[i] <= 0.0 {
            continue;
        }
        let mask = collider_mask(i);
        if mask == 0 {
            continue;
        }
        let r = radii[i] + margin;
        let predicted = x[i];
        let mut hits = 0;
        for c in colliders {
            if (c.collision_group & mask) == 0 {
                continue;
            }
            let discrete = c.evaluate_contact(x[i], r);
            let swept = c.sweep.and_then(|s| s.contact(previous[i], predicted, r));
            // Keep the exact end-pose normal for shallow contacts on the entry side.
            let hit = match (discrete, swept) {
                (Some(d), Some(s)) if d.0.dot(s.0) > 0.0 => Some(d),
                _ => swept
                    .and_then(|(n, d, t)| {
                        let rem = d - (x[i] - predicted).dot(n);
                        (rem > 0.0).then_some((n, rem, t))
                    })
                    .or(discrete),
            };
            if let Some((normal, depth, param_t)) = hit {
                hits += 1;
                x[i] = (x[i] + normal * depth).flush_subnormal();
                let v_surf_local = LocalColliderShape3d::surface_velocity(
                    c.prev_shape,
                    c.curr_shape,
                    param_t,
                    inv_dt,
                );
                let v_surf = (v_surf_local + carried_vel(i, x[i])).flush_subnormal();
                apply_impulse(&mut vel[i], normal, v_surf, c.friction);
            }
        }
        if hits > 1 {
            for c in colliders {
                if c.collision_group & mask != 0
                    && let Some((n, d, _)) = c.evaluate_contact(x[i], r)
                {
                    x[i] = (x[i] + n * d).flush_subnormal();
                }
            }
        }
    }
}
