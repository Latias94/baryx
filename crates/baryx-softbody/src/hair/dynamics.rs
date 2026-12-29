use super::*;

/// Hamilton product of pure imaginary quaternion `(v.x, v.y, v.z, 0)` with `q`.
#[inline]
fn imag_mul_quat(v: Vec3, q: Quat) -> Quat {
    Quat::from_xyzw(
        v.x * q.w + v.y * q.z - v.z * q.y,
        v.y * q.w + v.z * q.x - v.x * q.z,
        v.z * q.w + v.x * q.y - v.y * q.x,
        -(v.x * q.x + v.y * q.y + v.z * q.z),
    )
}

/// Solves a single Cosserat rod stretch-shear constraint (Kugelstadt & Schoemer Eq. 37, XPBD).
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_one_stretch_shear(
    r_idx: usize,
    rod: &RodStretchShear3d,
    x: &mut [Vec3],
    w: &[f32],
    rod_rot: &mut [Quat],
    lambda_ss: &mut [Vec3],
    inv_hh: f32,
) {
    let [v0, v1] = rod.vertices;
    let w0 = w[v0];
    let w1 = w[v1];
    let w_rod = rod.inv_mass;
    let l = rod.rest_length;
    let alpha_tilde = rod.compliance * inv_hh;
    let denom = w0 + w1 + 4.0 * w_rod * l * l + alpha_tilde;
    if denom <= 1e-30 {
        return;
    }
    let q = rod_rot[r_idx];
    let d3 = q.rotate(Vec3::Z);
    let c = (x[v1] - x[v0]) - d3 * l;
    let dl = (-c - lambda_ss[r_idx] * alpha_tilde) * (1.0 / denom);
    lambda_ss[r_idx] += dl;

    if w0 > 0.0 {
        x[v0] = (x[v0] - dl * w0).flush_subnormal();
    }
    if w1 > 0.0 {
        x[v1] = (x[v1] + dl * w1).flush_subnormal();
    }
    if w_rod > 0.0 {
        // q * e3_bar = q * (0, 0, -1, 0) = (-qy, qx, -qw, qz)
        let q_e3_bar = Quat::from_xyzw(-q.y, q.x, -q.w, q.z);
        let dq = imag_mul_quat(dl, q_e3_bar);
        let s = 2.0 * w_rod * l;
        let next_q = Quat::from_xyzw(
            q.x - s * dq.x,
            q.y - s * dq.y,
            q.z - s * dq.z,
            q.w - s * dq.w,
        )
        .normalize();
        // Keep quaternion sign continuous across updates.
        rod_rot[r_idx] = if next_q.dot(q) < 0.0 { -next_q } else { next_q };
    }
}

/// Solves a single Cosserat rod bend-twist constraint (shortest-arc Lie-group XPBD).
#[inline]
fn solve_one_bend_twist(
    b_idx: usize,
    bt: &RodBendTwist3d,
    rods: &[RodStretchShear3d],
    rod_rot: &mut [Quat],
    lambda_bt: &mut [Vec3],
    inv_hh: f32,
) {
    let [r0, r1] = bt.rods;
    let w0 = rods[r0].inv_mass;
    let w1 = rods[r1].inv_mass;
    let alpha_tilde = bt.compliance * inv_hh;
    let denom = w0 + w1 + alpha_tilde;
    if denom <= 1e-30 || (w0 == 0.0 && w1 == 0.0) {
        return;
    }
    let q0 = rod_rot[r0];
    let q1 = rod_rot[r1];
    let omega = q0.conjugate() * q1;
    let mut q_err = bt.omega0.conjugate() * omega;
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    let c = Vec3::new(q_err.x, q_err.y, q_err.z);
    let dl = (-c - lambda_bt[b_idx] * alpha_tilde) * (1.0 / denom);
    lambda_bt[b_idx] += dl;

    if w0 > 0.0 {
        let d0_body = bt.omega0.rotate(dl);
        let dq0 = q0 * Quat::from_xyzw(d0_body.x, d0_body.y, d0_body.z, 0.0);
        let next0 = Quat::from_xyzw(
            q0.x - w0 * dq0.x,
            q0.y - w0 * dq0.y,
            q0.z - w0 * dq0.z,
            q0.w - w0 * dq0.w,
        )
        .normalize();
        rod_rot[r0] = if next0.dot(q0) < 0.0 { -next0 } else { next0 };
    }
    if w1 > 0.0 {
        let dq1 = q1 * Quat::from_xyzw(dl.x, dl.y, dl.z, 0.0);
        let next1 = Quat::from_xyzw(
            q1.x + w1 * dq1.x,
            q1.y + w1 * dq1.y,
            q1.z + w1 * dq1.z,
            q1.w + w1 * dq1.w,
        )
        .normalize();
        rod_rot[r1] = if next1.dot(q1) < 0.0 { -next1 } else { next1 };
    }
}

/// Solves a single elastic root bend-twist anchor tying `rod_rot[r0]` to fixed scalp frame `q_parent`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_root_bend_twist(
    s_idx: usize,
    r0: usize,
    q_parent: Quat,
    compliance: f32,
    rods: &[RodStretchShear3d],
    rod_rot: &mut [Quat],
    lambda_root_bt: &mut [Vec3],
    inv_hh: f32,
) {
    let w1 = rods[r0].inv_mass;
    let alpha_tilde = compliance * inv_hh;
    let denom = w1 + alpha_tilde;
    if denom <= 1e-30 || w1 <= 0.0 {
        return;
    }
    let q1 = rod_rot[r0];
    let mut q_err = q_parent.conjugate() * q1;
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    let c = Vec3::new(q_err.x, q_err.y, q_err.z);
    let dl = (-c - lambda_root_bt[s_idx] * alpha_tilde) * (1.0 / denom);
    lambda_root_bt[s_idx] += dl;

    let dq1 = q1 * Quat::from_xyzw(dl.x, dl.y, dl.z, 0.0);
    let next1 = Quat::from_xyzw(
        q1.x + w1 * dq1.x,
        q1.y + w1 * dq1.y,
        q1.z + w1 * dq1.z,
        q1.w + w1 * dq1.w,
    )
    .normalize();
    rod_rot[r0] = if next1.dot(q1) < 0.0 { -next1 } else { next1 };
}

/// Substep targets already expressed in simulation coordinates.
#[derive(Clone, Copy)]
pub(crate) struct HairPose<'a> {
    pub rotation: Quat,
    pub targets: Option<&'a [Vec3]>,
}

impl HairPose<'_> {
    pub fn point(self, i: usize) -> Option<Vec3> {
        self.targets.map(|targets| targets[i])
    }

    fn axis(self, a: usize, b: usize) -> Option<Vec3> {
        let dir = (self.point(b)? - self.point(a)?).normalize_or_zero();
        (dir != Vec3::ZERO).then_some(dir)
    }

    pub fn bishop(self, rod: &RodStretchShear3d, target: Quat) -> Quat {
        let rest = (self.rotation * target).normalize();
        let [a, b] = rod.vertices;
        let Some(axis) = self.axis(a, b) else {
            return rest;
        };
        // Transport the modeled tangent, preserving any authored preload offset.
        let base = (self.rotation * rod.bishop).normalize();
        (parallel_transport_bishop(base, axis) * base.conjugate() * rest).normalize()
    }
}

/// Solves Cosserat rod stretch-shear and bend-twist XPBD constraints deterministically.
///
/// For structured [`SoftBodyAsset3d::hair_strands`], uses true Pedersen SIGGRAPH 2022 per-strand
/// stitched traversal (`SS(k+1)` -> `SS(k)` -> `BT(k, k+1)`, matching Jolt `HairUpdateStrands.hlsl`)
/// plus optional elastic root bend-twist anchors so tension and curvature propagate cleanly down
/// hair chains with bit-exact scalar-equivalent results across all SIMD backends and worker counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_cosserat_rods(
    asset: &SoftBodyAsset3d,
    x: &mut [Vec3],
    w: &[f32],
    rod_rot: &mut [Quat],
    lambda_ss: &mut [Vec3],
    lambda_bt: &mut [Vec3],
    lambda_root_bt: &mut [Vec3],
    pose: HairPose<'_>,
    hh: f32,
) {
    let rods = &asset.rods;
    let bends = &asset.rod_bends;
    if rods.is_empty() || hh <= 1e-30 {
        return;
    }
    let inv_hh = 1.0 / hh;

    // Fast structured per-strand stitched path (Pedersen SIGGRAPH 2022 / Jolt HairUpdateStrands).
    if !asset.hair_strands.is_empty() {
        for (s_idx, meta) in asset.hair_strands.iter().enumerate() {
            let r_start = meta.rod_start as usize;
            let rod_count = meta.rod_count as usize;
            let b_start = meta.bend_start as usize;
            let bend_count = meta.bend_count as usize;
            if rod_count == 0 || r_start + rod_count > rods.len() {
                continue;
            }
            if pose.targets.is_some() && rods[r_start].inv_mass == 0.0 {
                rod_rot[r_start] = pose.bishop(&rods[r_start], rods[r_start].bishop);
            }
            if let Some(root_comp) = meta.root_bend_compliance
                && w[rods[r_start].vertices[0]] == 0.0
            {
                let q_parent = pose.bishop(&rods[r_start], meta.root_target_bishop);
                solve_root_bend_twist(
                    s_idx,
                    r_start,
                    q_parent,
                    root_comp,
                    rods,
                    rod_rot,
                    lambda_root_bt,
                    inv_hh,
                );
            }
            if rod_count == 1 {
                solve_one_stretch_shear(r_start, &rods[r_start], x, w, rod_rot, lambda_ss, inv_hh);
            } else {
                let pairs = (rod_count - 1).min(bend_count);
                for k in 0..pairs {
                    let r0 = r_start + k;
                    let r1 = r0 + 1;
                    let b_idx = b_start + k;
                    solve_one_stretch_shear(r1, &rods[r1], x, w, rod_rot, lambda_ss, inv_hh);
                    solve_one_stretch_shear(r0, &rods[r0], x, w, rod_rot, lambda_ss, inv_hh);
                    if b_idx < bends.len() {
                        solve_one_bend_twist(
                            b_idx,
                            &bends[b_idx],
                            rods,
                            rod_rot,
                            lambda_bt,
                            inv_hh,
                        );
                    }
                }
                // Trailing stretch-shear projection keeps segment lengths tight after final bend-twist.
                for k in 0..rod_count {
                    let r_idx = r_start + k;
                    solve_one_stretch_shear(r_idx, &rods[r_idx], x, w, rod_rot, lambda_ss, inv_hh);
                }
            }
        }
        return;
    }

    // Generic fallback for manually constructed arbitrary Cosserat rod graphs (`with_cosserat_rods`).
    for (r_idx, rod) in rods.iter().enumerate() {
        solve_one_stretch_shear(r_idx, rod, x, w, rod_rot, lambda_ss, inv_hh);
    }
    for (b_idx, bt) in bends.iter().enumerate() {
        solve_one_bend_twist(b_idx, bt, rods, rod_rot, lambda_bt, inv_hh);
    }
    for (r_idx, rod) in rods.iter().enumerate() {
        solve_one_stretch_shear(r_idx, rod, x, w, rod_rot, lambda_ss, inv_hh);
    }
}

/// Applies per-bone angular cone limits clamping child bone direction within `max_angle`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_angle_limits(
    limits: &[AngleLimit3d],
    mut lambda: Option<&mut [f32]>,
    x: &mut [Vec3],
    w: &[f32],
    pose: HairPose<'_>,
    hh: f32,
    contact: impl Fn(usize, Vec3) -> Option<(Vec3, f32)>,
) {
    if limits.is_empty() {
        return;
    }
    // A root-to-tip chain must carry a pivot correction to its next endpoint.
    // Otherwise each hard cone correction stretches the following segment.
    for _ in 0..2 {
        let mut pivot_moved = false;
        let mut carry: Option<(usize, Vec3)> = None;
        // Omitting multipliers requests a hard-only split position pass.
        for (index, lim) in limits.iter().enumerate() {
            let mut hard = 0.0;
            let l = if let Some(values) = lambda.as_deref_mut() {
                &mut values[index]
            } else {
                if lim.compliance > 0.0 {
                    carry = None;
                    continue;
                }
                &mut hard
            };
            let inherited = carry.take();
            let wc = w[lim.child];
            if wc <= 0.0 {
                continue;
            }
            let old = x[lim.child];
            if let Some((pivot, offset)) = inherited
                && pivot == lim.vertex
            {
                x[lim.child] = (old + offset).flush_subnormal();
                carry = Some((lim.child, offset));
            }
            let rest_axis = pose
                .axis(lim.vertex, lim.child)
                .unwrap_or_else(|| pose.rotation.rotate(lim.rest_axis).normalize_or_zero());
            let rest_parent_axis = pose.axis(lim.parent, lim.vertex).unwrap_or_else(|| {
                pose.rotation
                    .rotate(lim.rest_parent_axis)
                    .normalize_or_zero()
            });
            let ref_axis = if lim.parent == lim.vertex {
                rest_axis
            } else {
                let cur_parent = (x[lim.vertex] - x[lim.parent]).normalize_or_zero();
                if cur_parent == Vec3::ZERO {
                    rest_axis
                } else {
                    // Rotate rest_axis by minimal rotation from rest_parent_axis to cur_parent.
                    let cross = rest_parent_axis.cross(cur_parent);
                    let sin_a = cross.length();
                    let cos_a = clamp_f32(rest_parent_axis.dot(cur_parent), -1.0, 1.0);
                    if sin_a > 1e-6 {
                        let q = Quat::from_axis_angle(cross * (1.0 / sin_a), atan2(sin_a, cos_a));
                        q.rotate(rest_axis).normalize_or_zero()
                    } else if cos_a < 0.0 {
                        let axis = build_orthonormal_basis(rest_parent_axis).0;
                        axis * (2.0 * axis.dot(rest_axis)) - rest_axis
                    } else {
                        rest_axis
                    }
                }
            };
            if ref_axis == Vec3::ZERO {
                continue;
            }
            let edge = x[lim.child] - x[lim.vertex];
            let len = edge.length();
            if len <= 1e-8 {
                continue;
            }
            let dir = edge * (1.0 / len);
            let cross = ref_axis.cross(dir);
            let sin_t = cross.length();
            let cos_t = clamp_f32(ref_axis.dot(dir), -1.0, 1.0);
            let theta = atan2(sin_t, cos_t);
            let excess = theta - lim.max_angle;
            let w_ang = wc / (len * len);
            let alpha = lim.compliance / max_f32(hh, 1e-20);
            let next = max_f32(0.0, *l + (excess - alpha * *l) / (w_ang + alpha));
            let angle = (next - *l) * w_ang;
            *l = next;
            if angle == 0.0 {
                continue;
            }
            let rot_axis = if sin_t > 1e-6 {
                cross * (1.0 / sin_t)
            } else {
                build_orthonormal_basis(ref_axis).0
            };
            let q = Quat::from_axis_angle(rot_axis, -angle);
            let new_dir = q.rotate(dir).normalize_or_zero();
            x[lim.child] = (x[lim.vertex] + new_dir * len).flush_subnormal();
            // Split an incompatible contact correction between the two adjoining
            // segments. Moving the pivot rotates the parent axis towards the
            // cleared child rather than forcing the child back into the proxy.
            if let Some((normal, depth)) = contact(lim.child, x[lim.child])
                && lim.vertex != lim.parent
                && w[lim.vertex] > 0.0
            {
                let parent_dir = (x[lim.vertex] - x[lim.parent]).normalize_or_zero();
                let lateral = normal - parent_dir * parent_dir.dot(normal);
                // For equal adjacent lengths L, a transverse pivot shift s adds
                // s/L upstream and removes 2s/L here. Equating the two residuals
                // gives s = depth/3. Keep that conservative split for uneven rods.
                let lateral = if lateral.length_squared() < 1e-12 {
                    build_orthonormal_basis(parent_dir).0
                } else {
                    lateral
                };
                let arm = x[lim.vertex] - x[lim.parent];
                let pivot = x[lim.parent]
                    + (arm + lateral * (depth / 3.0)).normalize_or_zero() * arm.length();
                if contact(lim.vertex, pivot).is_none() {
                    pivot_moved |= pivot != x[lim.vertex];
                    x[lim.vertex] = pivot.flush_subnormal();
                }
            }
            // Carry only the cone rotation. Final clearance moves this child independently.
            carry = Some((lim.child, x[lim.child] - old));
        }
        if !pivot_moved {
            break;
        }
    }
}

/// Applies root-to-tip rest-pose global stiffness restoration to hair strands.
pub(crate) fn apply_hair_global_pose(
    asset: &SoftBodyAsset3d,
    rotations: &mut [Quat],
    x: &mut [Vec3],
    w: &[f32],
    pose: HairPose<'_>,
    h: f32,
) {
    if asset.hair_strands.is_empty() {
        return;
    }
    let dt_ratio = max_f32(1e-6, h * 60.0);
    for meta in &asset.hair_strands {
        if meta.global_pose_stiffness.min <= 0.0 && meta.global_pose_stiffness.max <= 0.0 {
            continue;
        }
        let start = meta.vertex_start as usize;
        let end = start + meta.vertex_count as usize;
        let goal = |i: usize| {
            pose.point(i)
                .unwrap_or_else(|| pose.rotation.rotate(asset.rest[i]))
        };
        let root_offset = x[start] - goal(start);
        for i in (start + 1)..end {
            if w[i] <= 0.0 {
                continue;
            }
            let frac = asset.strand_fractions.get(i).copied().unwrap_or(0.0);
            let k = meta
                .global_pose_stiffness
                .sample_step_dependent(frac, dt_ratio);
            if k <= 0.0 {
                continue;
            }
            let rest_p = goal(i) + root_offset;
            x[i] = x[i].lerp(rest_p, k).flush_subnormal();
            let r = meta.rod_start as usize + i - start - 1;
            let bishop = asset.rods[r].bishop;
            let target = pose.bishop(&asset.rods[r], bishop);
            rotations[r] = rotations[r].slerp(target, k);
        }
    }
}

/// Integrates Cosserat rod orientations by angular velocity with damping at the start of a substep.
pub(crate) fn integrate_rods(
    asset: &SoftBodyAsset3d,
    rod_rot: &mut [Quat],
    rod_ang_vel: &mut [Vec3],
    h: f32,
) {
    if rod_rot.is_empty() {
        return;
    }
    for r_idx in 0..rod_rot.len() {
        if asset.rods[r_idx].inv_mass <= 0.0 {
            rod_ang_vel[r_idx] = Vec3::ZERO;
            continue;
        }
        let ang_damp = strand_angular_damping(asset, r_idx);
        let damp = baryx_foundation::math::exp(-ang_damp * h);
        rod_ang_vel[r_idx] = (rod_ang_vel[r_idx] * damp).flush_subnormal();
        let q_old = rod_rot[r_idx];
        let q_new = q_old.integrate_angular_velocity(rod_ang_vel[r_idx], h);
        rod_rot[r_idx] = if q_new.dot(q_old) < 0.0 {
            -q_new
        } else {
            q_new
        };
    }
}

/// Derives Cosserat rod angular velocities from `(prev_rot -> curr_rot)` and clamps max speed.
pub(crate) fn derive_rod_angular_velocities(
    asset: &SoftBodyAsset3d,
    prev_rod_rot: &[Quat],
    rod_rot: &mut [Quat],
    rod_ang_vel: &mut [Vec3],
    h: f32,
) {
    if rod_rot.is_empty() || h <= 1e-20 {
        return;
    }
    let two_div_h = 2.0 / h;
    for r_idx in 0..rod_rot.len() {
        if asset.rods[r_idx].inv_mass <= 0.0 {
            rod_ang_vel[r_idx] = Vec3::ZERO;
            continue;
        }
        let mut q = rod_rot[r_idx].normalize();
        let q_prev = prev_rod_rot[r_idx];
        if q.dot(q_prev) < 0.0 {
            q = -q;
        }
        rod_rot[r_idx] = q;
        let dq = q * q_prev.conjugate();
        let mut omega = Vec3::new(dq.x, dq.y, dq.z) * two_div_h;
        let max_w = strand_max_angular_velocity(asset, r_idx);
        let w2 = omega.length_squared();
        if w2 > max_w * max_w && w2 > 1e-24 {
            omega = omega * (max_w / sqrt_f32(w2));
        }
        rod_ang_vel[r_idx] = omega.flush_subnormal();
    }
}

#[inline]
fn strand_angular_damping(asset: &SoftBodyAsset3d, rod_idx: usize) -> f32 {
    asset
        .rod_to_strand
        .get(rod_idx)
        .and_then(|&s| asset.hair_strands.get(s as usize))
        .map_or(2.0, |meta| meta.angular_damping)
}

#[inline]
fn strand_max_angular_velocity(asset: &SoftBodyAsset3d, rod_idx: usize) -> f32 {
    asset
        .rod_to_strand
        .get(rod_idx)
        .and_then(|&s| asset.hair_strands.get(s as usize))
        .map_or(50.0, |meta| meta.max_angular_velocity)
}

/// Checks if a single rod's world-transform influence should use its endpoints' weight map.
#[inline]
pub(crate) fn rod_world_influence(asset: &SoftBodyAsset3d, rod_idx: usize) -> f32 {
    let Some(wm) = &asset.weight_map else {
        return 1.0;
    };
    let [v0, v1] = asset.rods[rod_idx].vertices;
    0.5 * (wm.world_transform_influence[v0] + wm.world_transform_influence[v1])
}
