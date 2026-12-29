use super::*;

/// Applies unilateral LRA clamps ONLY when `anchor` is currently pinned and `vertex` is movable.
pub(super) fn apply_lra<P>(a: &SoftBodyAsset3d, f: &mut Frame<P>, w: &[f32], component: &[u32]) {
    for (i, row) in a.lra.iter().enumerate() {
        for vi in descendants(
            row.vertex,
            f.base_particles,
            f.active_particles,
            &f.split_parent,
        ) {
            if matches!(f.pins[row.anchor], Pin::Free)
                || !matches!(f.pins[vi], Pin::Free)
                || ((vi >= f.base_particles || is_bit_set(&a.lra_graph_connected, i))
                    && (component[row.anchor] == 0 || component[vi] != component[row.anchor]))
                || w[vi] <= 0.0
            {
                continue;
            }
            let anchor_pos = f.x[row.anchor];
            let delta = f.x[vi] - anchor_pos;
            let d2 = delta.length_squared();
            let max_d = row.max_distance;
            if d2 > max_d * max_d {
                let d = sqrt_f32(d2);
                if d > 1e-20 {
                    f.x[vi] = anchor_pos + delta * (max_d / d);
                }
            }
        }
    }
}

/// Applies soft-skinning outer radius clamp and spherical/planar backstop exclusion with linear
/// substep interpolation `prev -> curr`.
pub(super) fn apply_skinned<P>(a: &SoftBodyAsset3d, f: &mut Frame<P>, alpha: f32) {
    let scale = f.skinned_scale;
    for (k, row) in a.skinned.iter().enumerate() {
        for vi in descendants(
            row.vertex,
            f.base_particles,
            f.active_particles,
            &f.split_parent,
        ) {
            if !matches!(f.pins[vi], Pin::Free) {
                continue;
            }
            let skin_pos = f.skinned_prev[k].lerp(f.skinned_curr[k], alpha);
            let max_dist = if row.max_distance >= f32::MAX * 0.5 || scale == 0.0 {
                if scale == 0.0 { 0.0 } else { f32::MAX }
            } else {
                min_f32(row.max_distance * scale, f32::MAX)
            };

            if max_dist <= 0.0 {
                f.x[vi] = skin_pos;
                continue;
            }

            // Backstop exclusion sphere (or exact plane when `backstop_radius >= 1e5`).
            if row.backstop_radius > 0.0 && row.backstop_distance < max_dist {
                let normal = f.skinned_normals[k];
                if normal.length_squared() > 1e-12 {
                    let r = row.backstop_radius;
                    if r >= 1.0e5 {
                        let plane_pt = skin_pos - normal * row.backstop_distance;
                        let sd = (f.x[vi] - plane_pt).dot(normal);
                        if sd < 0.0 {
                            f.x[vi] = (f.x[vi] - normal * sd).flush_subnormal();
                        }
                    } else {
                        let center = skin_pos - normal * (row.backstop_distance + r);
                        let delta = f.x[vi] - center;
                        let d2 = delta.length_squared();
                        if d2 < r * r {
                            let d = sqrt_f32(d2);
                            f.x[vi] = if d > 1e-20 {
                                center + delta * (r / d)
                            } else {
                                center + normal * r
                            };
                        }
                    }
                }
            }

            // Outer max-distance sphere clamp around `skin_pos`.
            if max_dist < f32::MAX {
                let delta = f.x[vi] - skin_pos;
                let d2 = delta.length_squared();
                if d2 > max_dist * max_dist {
                    let d = sqrt_f32(d2);
                    if d > 1e-20 {
                        f.x[vi] = skin_pos + delta * (max_dist / d);
                    }
                }
            }
        }
    }
}

/// Applies per-vertex `AnimDrive` soft attraction toward live skinned targets.
pub(super) fn apply_anim_drive_positions<P>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    anim_alpha: f32,
    skin_alpha: f32,
    h: f32,
) {
    let Some(wm) = &a.weight_map else {
        return;
    };
    let dt_ratio = max_f32(1e-6, h * 60.0);
    if f.anim_targets_active {
        for i in 0..f.active_particles {
            let bi = base_vertex(i, f.base_particles, &f.split_parent);
            let k = wm.anim_drive_stiffness[bi];
            if k <= 0.0 || w[i] <= 0.0 || !matches!(f.pins[i], Pin::Free) {
                continue;
            }
            let target = f.anim_targets_prev[bi].lerp(f.anim_targets_curr[bi], anim_alpha);
            let k_sub = if k >= 1.0 {
                1.0
            } else {
                1.0 - powf(1.0 - k, dt_ratio)
            };
            f.x[i] = f.x[i].lerp(target, k_sub).flush_subnormal();
        }
    } else if f.skinned_initialized {
        for (idx, row) in a.skinned.iter().enumerate() {
            let bi = row.vertex;
            for i in descendants(bi, f.base_particles, f.active_particles, &f.split_parent) {
                let k = wm.anim_drive_stiffness[bi];
                if k <= 0.0 || w[i] <= 0.0 || !matches!(f.pins[i], Pin::Free) {
                    continue;
                }
                let target = f.skinned_prev[idx].lerp(f.skinned_curr[idx], skin_alpha);
                let k_sub = if k >= 1.0 {
                    1.0
                } else {
                    1.0 - powf(1.0 - k, dt_ratio)
                };
                f.x[i] = f.x[i].lerp(target, k_sub).flush_subnormal();
            }
        }
    }
}

/// Applies per-vertex `AnimDrive` velocity damping toward live skinned target velocity,
/// incorporating carried frame velocity in local-space mode so damping matches `v_stored`.
pub(super) fn apply_anim_drive_damping<P>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    frame_delta: SubstepFrameDelta,
    tick_dt: f32,
    h: f32,
) {
    let Some(wm) = &a.weight_map else {
        return;
    };
    let inv_dt = if tick_dt > 1e-12 { 1.0 / tick_dt } else { 0.0 };
    let dt_ratio = max_f32(1e-6, h * 60.0);
    let carried_for = |i: usize, pos: Vec3| -> Vec3 {
        if f.local_frame_active && frame_delta.has_motion {
            frame_delta.carried_velocity(pos, f.local_space, wm.world_transform_influence[i])
        } else {
            Vec3::ZERO
        }
    };
    if f.anim_targets_active {
        for i in 0..f.active_particles {
            let bi = base_vertex(i, f.base_particles, &f.split_parent);
            let kd = wm.anim_drive_damping[bi];
            if kd <= 0.0 || w[i] <= 0.0 || !matches!(f.pins[i], Pin::Free) {
                continue;
            }
            let v_local = if f.anim_targets_has_prev {
                (f.anim_targets_curr[bi] - f.anim_targets_prev[bi]) * inv_dt
            } else {
                Vec3::ZERO
            };
            let v_target = (v_local + carried_for(bi, f.x[i])).flush_subnormal();
            let k_sub = if kd >= 1.0 {
                1.0
            } else {
                1.0 - powf(1.0 - kd, dt_ratio)
            };
            f.velocity[i] = f.velocity[i].lerp(v_target, k_sub).flush_subnormal();
        }
    } else if f.skinned_initialized {
        for (idx, row) in a.skinned.iter().enumerate() {
            let bi = row.vertex;
            for i in descendants(bi, f.base_particles, f.active_particles, &f.split_parent) {
                let kd = wm.anim_drive_damping[bi];
                if kd <= 0.0 || w[i] <= 0.0 || !matches!(f.pins[i], Pin::Free) {
                    continue;
                }
                let v_local = if f.skinned_has_prev {
                    (f.skinned_curr[idx] - f.skinned_prev[idx]) * inv_dt
                } else {
                    Vec3::ZERO
                };
                let v_target = (v_local + carried_for(bi, f.x[i])).flush_subnormal();
                let k_sub = if kd >= 1.0 {
                    1.0
                } else {
                    1.0 - powf(1.0 - kd, dt_ratio)
                };
                f.velocity[i] = f.velocity[i].lerp(v_target, k_sub).flush_subnormal();
            }
        }
    }
}
