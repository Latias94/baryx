use super::*;

impl Joint {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_swing_twist(
        &mut self,
        st: SwingTwistJoint3d,
        a: &mut Rigid,
        b: &mut Rigid,
        qa: Quat,
        qb: Quat,
        angular_k: SymMat3,
        h: f32,
        phase: Phase,
        s: Softness,
    ) {
        let warm = matches!(phase, Phase::Warm);
        let cache_ok = self.st_cache.valid && self.st_cache.h == h;
        let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
        let (q_swing, q_twist) = decompose_swing_twist_x(relative);
        let twist_to_world = qa * q_swing;
        let axis_x = twist_to_world.rotate(Vec3::X);
        let axis_y = twist_to_world.rotate(Vec3::Y);
        let axis_z = twist_to_world.rotate(Vec3::Z);

        // 1. Solve optional angular PositionAndVelocity motor first so hard limits get last word.
        let y_locked = st.plane_half_cone_angle <= 1e-4;
        let z_locked = st.normal_half_cone_angle <= 1e-4;
        let twist_range = normalize_angular_limits(st.twist_min, st.twist_max);
        let m = st.motor.unwrap_or_default();
        let passive = st.max_friction_torque;
        let (e_world, w_target) = if st.motor.is_some() {
            let desired = qa * m.target_orientation;
            (
                desired.rotate(angular_error(desired, qb)),
                qa.rotate(m.target_angular_velocity),
            )
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };

        // Twist motor channel (about axis_x, stored in self.angular.x).
        if m.twist.max_torque > 0.0 {
            let cap = m.twist.max_torque * h;
            if warm {
                self.angular.x = clamp_f32(self.angular.x, -cap, cap);
                torque(a, b, axis_x * self.angular.x);
            } else {
                let den = axis_x.dot(angular_k.mul_vec3(axis_x));
                if den > 1e-20 && den.is_finite() {
                    let (sm, cfm) = if cache_ok {
                        (self.st_cache.twist_soft, self.st_cache.twist_cfm)
                    } else {
                        m.twist.coefficients(h)
                    };
                    let old = self.angular.x;
                    let w_err = (b.state.ang_vel - a.state.ang_vel) - w_target;
                    let v = axis_x.dot(w_err);
                    let err_x = axis_x.dot(e_world);
                    let dp = -sm.mass_scale * (v + sm.bias_rate * err_x + cfm * old) / (den + cfm)
                        - sm.impulse_scale * old;
                    let next = flush_subnormal_f32(clamp_f32(old + dp, -cap, cap));
                    self.angular.x = next;
                    torque(a, b, axis_x * (next - old));
                }
            }
        } else if passive > 0. && !matches!(twist_range, AngularLimitRange3d::Locked(_)) {
            passive_axis(
                a,
                b,
                angular_k,
                axis_x,
                &mut self.angular.x,
                passive * h,
                warm,
            );
        } else {
            self.angular.x = 0.0;
        }

        // Coupled 2x2 swing motor channel (about axis_y & axis_z, stored in self.angular.y/z).
        let driven = m.swing.max_torque > 0.0;
        if driven || (passive > 0. && !y_locked && !z_locked) {
            let cap = if driven { m.swing.max_torque } else { passive } * h;
            if warm {
                let (py, pz) = clamp_disk_2d(self.angular.y, self.angular.z, cap);
                self.angular.y = py;
                self.angular.z = pz;
                torque(a, b, axis_y * py + axis_z * pz);
            } else {
                let ky = angular_k.mul_vec3(axis_y);
                let kz = angular_k.mul_vec3(axis_z);
                let (sm, cfm) = if !driven {
                    (Softness::RIGID, 0.)
                } else if cache_ok {
                    (self.st_cache.swing_soft, self.st_cache.swing_cfm)
                } else {
                    m.swing.coefficients(h)
                };
                let mass = crate::mass::solve_spd2(SymMat2 {
                    xx: axis_y.dot(ky) + cfm,
                    xy: axis_z.dot(ky),
                    yy: axis_z.dot(kz) + cfm,
                });
                let old_y = self.angular.y;
                let old_z = self.angular.z;
                let w_err = (b.state.ang_vel - a.state.ang_vel)
                    - if driven { w_target } else { Vec3::ZERO };
                let rhs_y = axis_y.dot(w_err + e_world * sm.bias_rate) + cfm * old_y;
                let rhs_z = axis_z.dot(w_err + e_world * sm.bias_rate) + cfm * old_z;
                let dy =
                    -(mass.xx * rhs_y + mass.xy * rhs_z) * sm.mass_scale - old_y * sm.impulse_scale;
                let dz =
                    -(mass.xy * rhs_y + mass.yy * rhs_z) * sm.mass_scale - old_z * sm.impulse_scale;
                let (ny, nz) = clamp_disk_2d(old_y + dy, old_z + dz, cap);
                self.angular.y = ny;
                self.angular.z = nz;
                torque(a, b, axis_y * (ny - old_y) + axis_z * (nz - old_z));
            }
        } else {
            // Restrict the disk to the free coordinate before inverting the mass.
            for (axis, locked, impulse) in [
                (axis_y, y_locked, &mut self.angular.y),
                (axis_z, z_locked, &mut self.angular.z),
            ] {
                if !locked && passive > 0. {
                    passive_axis(a, b, angular_k, axis, impulse, passive * h, warm);
                } else {
                    *impulse = 0.;
                }
            }
        }

        let limit = self.limit_softness.unwrap_or(s);
        let compliant = self.limit_softness.is_some();
        // 2. Elliptical swing cone limit (stored in self.rows[0..2]).
        let ay_max = st.plane_half_cone_angle;
        let az_max = st.normal_half_cone_angle;
        let y_free = ay_max >= PI - 1e-5;
        let z_free = az_max >= PI - 1e-5;
        if y_locked && z_locked {
            let (axes_2, errs_2) = hinge_perpendicular_rows(qa, qb);
            let mut pair = [self.rows[0], self.rows[1]];
            solve_angular_pair_2x2(a, b, angular_k, axes_2, errs_2, &mut pair, warm, s);
            self.rows[0] = pair[0];
            self.rows[1] = pair[1];
        } else if y_locked {
            let err_y = locked_swing_error(q_swing.y, q_swing.w);
            solve_angular_bilateral(a, b, angular_k, axis_y, err_y, &mut self.rows[0], warm, s);
            if z_free {
                self.rows[1] = 0.0;
            } else {
                let ang_z = 2.0 * atan2(q_swing.z, q_swing.w);
                solve_angular_limit(
                    a,
                    b,
                    angular_k,
                    axis_z,
                    ang_z,
                    -az_max,
                    az_max,
                    &mut self.rows[1],
                    h,
                    warm,
                    limit,
                    compliant,
                );
            }
        } else if z_locked {
            let err_z = locked_swing_error(q_swing.z, q_swing.w);
            solve_angular_bilateral(a, b, angular_k, axis_z, err_z, &mut self.rows[1], warm, s);
            if y_free {
                self.rows[0] = 0.0;
            } else {
                let ang_y = 2.0 * atan2(q_swing.y, q_swing.w);
                solve_angular_limit(
                    a,
                    b,
                    angular_k,
                    axis_y,
                    ang_y,
                    -ay_max,
                    ay_max,
                    &mut self.rows[0],
                    h,
                    warm,
                    limit,
                    compliant,
                );
            }
        } else if y_free && z_free {
            self.rows[0] = 0.0;
            self.rows[1] = 0.0;
        } else {
            self.rows[1] = 0.0;
            let (a_el, b_el) = if cache_ok {
                (self.st_cache.a_el, self.st_cache.b_el)
            } else {
                (sin(ay_max * 0.5), sin(az_max * 0.5))
            };
            let px = q_swing.y;
            let py = q_swing.z;
            let nx = px / a_el;
            let ny = py / b_el;
            let f = nx * nx + ny * ny;
            if f > 1.0 {
                let (cx, cy) = ellipse_closest_point(a_el, b_el, px, py);
                let cw = sqrt_f32(max_f32(0.0, 1.0 - cx * cx - cy * cy));
                let q_clamped = Quat::from_xyzw(0.0, cx, cy, cw).normalize();
                let cur_x = axis_x;
                let des_x = (qa * q_clamped).rotate(Vec3::X);
                let cross = des_x.cross(cur_x);
                let sin_err = cross.length();
                let cos_err = des_x.dot(cur_x);
                let axis = if sin_err > 1e-6 {
                    cross * (1.0 / sin_err)
                } else {
                    twist_to_world
                        .rotate(Vec3::new(0.0, px / (a_el * a_el), py / (b_el * b_el)))
                        .normalize_or_zero()
                };
                let err = atan2(sin_err, cos_err);
                if axis != Vec3::ZERO {
                    if warm {
                        self.rows[0] = min_f32(self.rows[0], 0.0);
                        torque(a, b, axis * self.rows[0]);
                    } else {
                        let den = axis.dot(angular_k.mul_vec3(axis));
                        if den > 1e-20 && den.is_finite() {
                            let old = self.rows[0];
                            let v = axis.dot(b.state.ang_vel - a.state.ang_vel);
                            let dp = -limit.mass_scale * (v + limit.bias_rate * err) / den
                                - limit.impulse_scale * old;
                            let next = flush_subnormal_f32(min_f32(old + dp, 0.0));
                            self.rows[0] = next;
                            torque(a, b, axis * (next - old));
                        }
                    }
                }
            } else if warm {
                self.rows[0] = 0.0;
            } else if f > 1e-12 && !compliant {
                let gradient = Vec3::new(0.0, px / (a_el * a_el), py / (b_el * b_el));
                let axis = twist_to_world.rotate(gradient).normalize_or_zero();
                if axis != Vec3::ZERO {
                    let margin = if a_el == b_el {
                        // On a circle the normal is radial and its exact angular arc is known.
                        let r = sqrt_f32(px * px + py * py);
                        let bound = min_f32(r / sqrt_f32(f), 1.0);
                        max_f32(0.0, 2.0 * (asin(bound) - asin(min_f32(r, 1.0))))
                    } else {
                        // Positive root along the ellipse normal, rationalized near the rim.
                        let normal = gradient.normalize_or_zero();
                        let dx = normal.y / a_el;
                        let dy = normal.z / b_el;
                        let a2 = dx * dx + dy * dy;
                        let half_b = nx * dx + ny * dy;
                        let t = (1.0 - f) / (half_b + sqrt_f32(half_b * half_b + a2 * (1.0 - f)));
                        2.0 * t / sqrt_f32(max_f32(1e-12, 1.0 - px * px - py * py))
                    };
                    let v = axis.dot(b.state.ang_vel - a.state.ang_vel);
                    let old = self.rows[0];
                    if v * h > margin || old != 0.0 {
                        let den = axis.dot(angular_k.mul_vec3(axis));
                        if den > 1e-20 && den.is_finite() {
                            let dp = -(v - margin / h) / den;
                            let next = flush_subnormal_f32(min_f32(old + dp, 0.0));
                            self.rows[0] = next;
                            torque(a, b, axis * (next - old));
                        }
                    }
                } else {
                    self.rows[0] = 0.0;
                }
            } else {
                self.rows[0] = 0.0;
            }
        }

        // 3. Twist is undefined at antipodal swing. Discard stale stop impulses too.
        if relative.w * relative.w + relative.x * relative.x < 1e-6 {
            self.rows[2] = 0.0;
            return;
        }
        let twist_angle = 2.0 * atan2(q_twist.x, q_twist.w);
        match twist_range {
            AngularLimitRange3d::Free => {
                self.rows[2] = 0.0;
            }
            AngularLimitRange3d::Locked(target) => {
                solve_angular_bilateral(
                    a,
                    b,
                    angular_k,
                    axis_x,
                    wrap(twist_angle - target),
                    &mut self.rows[2],
                    warm,
                    s,
                );
            }
            AngularLimitRange3d::Limited(lo, hi) => {
                solve_angular_limit(
                    a,
                    b,
                    angular_k,
                    axis_x,
                    twist_angle,
                    lo,
                    hi,
                    &mut self.rows[2],
                    h,
                    warm,
                    limit,
                    compliant,
                );
            }
        }
    }
}

/// Rigid zero-speed row shared by twist and the one-dimensional swing disk.
fn passive_axis(
    a: &mut Rigid,
    b: &mut Rigid,
    k: SymMat3,
    axis: Vec3,
    impulse: &mut f32,
    cap: f32,
    warm: bool,
) {
    let old = *impulse;
    let candidate = if warm {
        old
    } else {
        let den = axis.dot(k.mul_vec3(axis));
        if den <= 1e-20 || !den.is_finite() {
            return;
        }
        old - axis.dot(b.state.ang_vel - a.state.ang_vel) / den
    };
    *impulse = flush_subnormal_f32(clamp_f32(candidate, -cap, cap));
    torque(a, b, axis * if warm { *impulse } else { *impulse - old });
}
