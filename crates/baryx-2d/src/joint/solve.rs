//! 2D joint velocity-constraint solving (anchors, motors, limits, springs, and drives).

use crate::body::response;
use baryx_core::solver_sets::Softness;
use baryx_foundation::math::{Vec2, clamp_f32};

use crate::body::BodyState2d;

use super::{
    JointKind2d, PreparedJoint2d, anchor_coefficients, anchor_impulse_f64, anchor_mass,
    angular_limit_gaps, fast_anchor_mass, relative_angle_error, solve_limit, solve_upper_limit,
};
use baryx_foundation::math::flush_subnormal_f32;

impl PreparedJoint2d {
    /// Schur-complement effective angular compliance `k_eff` and coupled anchor
    /// reaction `p_unit` per unit torque keeping the eccentric pivot velocity unchanged.
    pub(super) fn passive_revolute_coupling(&self, ra: Vec2, rb: Vec2) -> (f64, [f64; 2]) {
        let ia = self.inv_i_a as f64;
        let ib = self.inv_i_b as f64;
        let gx = -(ib * rb.y as f64 + ia * ra.y as f64);
        let gy = ib * rb.x as f64 + ia * ra.x as f64;
        let [mxx, mxy, myy] = anchor_coefficients(
            self.inv_mass_a + self.inv_mass_b,
            self.inv_i_a,
            self.inv_i_b,
            ra,
            rb,
        );
        let px = -(mxx * gx + mxy * gy);
        let py = -(mxy * gx + myy * gy);
        let k_eff = (ia + ib) + (gx * px + gy * py);
        (k_eff, [px, py])
    }

    pub(super) fn apply_passive_revolute_impulse(
        &self,
        sa: &mut BodyState2d,
        sb: &mut BodyState2d,
        ra: Vec2,
        rb: Vec2,
        d_tau: f32,
    ) {
        let (_, [px, py]) = self.passive_revolute_coupling(ra, rb);
        let dp = Vec2::new((px * d_tau as f64) as f32, (py * d_tau as f64) as f32);
        sa.lin_vel -= response(dp, self.inv_mass_a);
        sa.ang_vel -= self.inv_i_a * (ra.perp_dot(dp) + d_tau);
        sb.lin_vel += response(dp, self.inv_mass_b);
        sb.ang_vel += self.inv_i_b * (rb.perp_dot(dp) + d_tau);
    }

    fn solve_passive_revolute_friction(
        &mut self,
        sa: &mut BodyState2d,
        sb: &mut BodyState2d,
        ra: Vec2,
        rb: Vec2,
        max_imp: f32,
    ) {
        let (k_eff, [px, py]) = self.passive_revolute_coupling(ra, rb);
        if k_eff <= 1.0e-20 || !k_eff.is_finite() {
            return;
        }
        let cdot = (sb.ang_vel - sa.ang_vel) as f64;
        let old = self.motor_impulse;
        let next = flush_subnormal_f32(clamp_f32(
            (old as f64 - cdot / k_eff) as f32,
            -max_imp,
            max_imp,
        ));
        let d_tau = next - old;
        self.motor_impulse = next;
        if d_tau == 0.0 {
            return;
        }
        let dp = Vec2::new((px * d_tau as f64) as f32, (py * d_tau as f64) as f32);
        sa.lin_vel -= response(dp, self.inv_mass_a);
        sa.ang_vel -= self.inv_i_a * (ra.perp_dot(dp) + d_tau);
        sb.lin_vel += response(dp, self.inv_mass_b);
        sb.ang_vel += self.inv_i_b * (rb.perp_dot(dp) + d_tau);
    }
    fn solve_anchor(
        &mut self,
        sa: &mut BodyState2d,
        sb: &mut BodyState2d,
        ra: Vec2,
        rb: Vec2,
        dc: Vec2,
        use_bias: bool,
    ) {
        let (ia, ib) = (self.inv_i_a, self.inv_i_b);
        let mass = self.inv_mass_a + self.inv_mass_b;
        let va = sa.lin_vel + Vec2::new(-sa.ang_vel * ra.y, sa.ang_vel * ra.x);
        let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * rb.y, sb.ang_vel * rb.x);
        let use_soft = use_bias || self.is_soft;
        let soft = if use_soft {
            self.softness
        } else {
            Softness::RIGID
        };
        let bias = if use_soft {
            ((dc + rb) - ra) * (soft.mass_scale * soft.bias_rate)
        } else {
            Vec2::ZERO
        };
        let rhs = (vb - va) * soft.mass_scale + bias;
        let decay = self.linear_impulse * soft.impulse_scale;
        let (p, ta, tb) = if let Some(k) = fast_anchor_mass(mass, ia, ib, ra, rb) {
            let p = -k.mul_vec2(rhs) - decay;
            (p, ra.perp_dot(p), rb.perp_dot(p))
        } else {
            anchor_impulse_f64(mass, ia, ib, ra, rb, rhs, decay)
        };
        self.linear_impulse += p;
        sa.lin_vel -= response(p, self.inv_mass_a);
        sa.ang_vel -= ia * ta;
        sb.lin_vel += response(p, self.inv_mass_b);
        sb.ang_vel += ib * tb;
    }

    pub fn solve(&mut self, sa: &mut BodyState2d, sb: &mut BodyState2d, h: f32, use_bias: bool) {
        let m_a = self.inv_mass_a;
        let m_b = self.inv_mass_b;
        let along =
            |axis| crate::body::projected_mass(m_a, axis) + crate::body::projected_mass(m_b, axis);
        let i_a = self.inv_i_a;
        let i_b = self.inv_i_b;

        let r_a = sa.delta_rot.rotate(self.r_a0);
        let r_b = sb.delta_rot.rotate(self.r_b0);
        let dc = self.base_delta_c + (sb.delta_pos - sa.delta_pos);

        let limit_response = self.limit_response(use_bias);
        match self.kind {
            JointKind2d::Revolute {
                reference_angle,
                enable_limit,
                lower_angle,
                upper_angle,
                ..
            } => {
                let inv_i_sum = i_a + i_b;
                let axial_mass = if inv_i_sum > 1.0e-20 {
                    1.0 / inv_i_sum
                } else {
                    0.0
                };

                if let Some(sp) = self.spring
                    && sp.hertz > 0.0
                    && axial_mass > 0.0
                {
                    let qa = (sa.delta_rot * self.base_q_a).normalize();
                    let qb = (sb.delta_rot * self.base_q_b).normalize();
                    let c_ang = relative_angle_error(qa, qb, reference_angle + sp.target);
                    let cdot = sb.ang_vel - sa.ang_vel;
                    let soft = self.spring_softness;
                    let mut d_imp = (-axial_mass
                        * (soft.mass_scale * (cdot + (soft.bias_rate * c_ang))))
                        - (soft.impulse_scale * self.spring_impulse);
                    if let Some(max_t) = sp.max_effort {
                        let old = self.spring_impulse;
                        let cap = max_t * h;
                        self.spring_impulse = clamp_f32(old + d_imp, -cap, cap);
                        d_imp = self.spring_impulse - old;
                    } else {
                        self.spring_impulse += d_imp;
                    }
                    sa.ang_vel -= i_a * d_imp;
                    sb.ang_vel += i_b * d_imp;
                }

                let passive_friction = self.kind.is_passive_revolute();
                let (motor_speed, max_motor_torque) = self.kind.revolute_drive();
                if !passive_friction && max_motor_torque > 0. && axial_mass > 0.0 {
                    let cdot = (sb.ang_vel - sa.ang_vel) - motor_speed;
                    let mut impulse = -axial_mass * cdot;
                    let old = self.motor_impulse;
                    let max_imp = max_motor_torque * h;
                    self.motor_impulse = clamp_f32(old + impulse, -max_imp, max_imp);
                    impulse = self.motor_impulse - old;
                    sa.ang_vel -= i_a * impulse;
                    sb.ang_vel += i_b * impulse;
                }

                if enable_limit && axial_mass > 0.0 {
                    let qa = (sa.delta_rot * self.base_q_a).normalize();
                    let qb = (sb.delta_rot * self.base_q_b).normalize();
                    let (gap, upper) = if lower_angle == upper_angle {
                        (
                            relative_angle_error(qa, qb, reference_angle + lower_angle),
                            None,
                        )
                    } else {
                        let angle = relative_angle_error(qa, qb, reference_angle);
                        let (lo, hi) = angular_limit_gaps(angle, lower_angle, upper_angle);
                        (lo, Some(hi))
                    };
                    let impulse = solve_limit(
                        &mut self.limit_impulse,
                        sb.ang_vel - sa.ang_vel,
                        axial_mass,
                        gap,
                        upper,
                        limit_response,
                        h,
                    );
                    sa.ang_vel -= i_a * impulse;
                    sb.ang_vel += i_b * impulse;
                }

                // Point-to-point 2×2 coupled constraint.
                self.solve_anchor(sa, sb, r_a, r_b, dc, use_bias);

                // Passive dry friction acts in the anchor-constrained tangent manifold
                // so eccentric pivots brake with exact parallel-axis inertia I + m r²
                // without polluting `linear_impulse` or injecting warm-start energy.
                if passive_friction && max_motor_torque > 0.0 {
                    self.solve_passive_revolute_friction(sa, sb, r_a, r_b, max_motor_torque * h);
                }
            }
            JointKind2d::Distance {
                length,
                min_length,
                max_length,
                ..
            } => {
                let d = (dc + r_b) - r_a;
                let cur_len = d.length();
                let va = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                let rel_v = vb - va;
                let has_spring = self.spring.is_some_and(|sp| sp.hertz > 0.0);
                let zero_slack = min_length == 0.0 && min_length < max_length;
                let axis = if cur_len > 1.0e-6 {
                    d * (1.0 / cur_len)
                } else if has_spring {
                    (sa.delta_rot * self.base_q_a).normalize().rotate(Vec2::X)
                } else if zero_slack {
                    // Coincident endpoints on a zero-lower-bound slack rope have no radial
                    // direction: stay inactive unless free substep motion exceeds `max_length`,
                    // in which case brake symmetrically along the free relative velocity.
                    let speed = rel_v.length();
                    if max_length <= 0.0 || speed <= 1.0e-20 || speed * h <= max_length - cur_len {
                        self.linear_impulse = Vec2::ZERO;
                        return;
                    }
                    rel_v * (1.0 / speed)
                } else if min_length >= max_length && length == 0.0 {
                    let speed = rel_v.length();
                    if speed <= 1.0e-20 {
                        self.linear_impulse = Vec2::ZERO;
                        return;
                    }
                    rel_v * (1.0 / speed)
                } else {
                    (sa.delta_rot * self.base_q_a).normalize().rotate(Vec2::X)
                };
                let cr_a = r_a.perp_dot(axis);
                let cr_b = r_b.perp_dot(axis);
                let inv_mass = along(axis) + (i_a * cr_a * cr_a) + (i_b * cr_b * cr_b);
                if inv_mass <= 1.0e-20 {
                    return;
                }
                let eff_mass = 1.0 / inv_mass;
                if let Some(sp) = self.spring
                    && sp.hertz > 0.0
                {
                    let c_dist = cur_len - sp.target;
                    let cdot_sp = axis.dot(rel_v);
                    let soft = self.spring_softness;
                    let mut d_imp = (-eff_mass
                        * (soft.mass_scale * (cdot_sp + (soft.bias_rate * c_dist))))
                        - (soft.impulse_scale * self.spring_impulse);
                    if let Some(max_f) = sp.max_effort {
                        let old = self.spring_impulse;
                        let cap = max_f * h;
                        self.spring_impulse = clamp_f32(old + d_imp, -cap, cap);
                        d_imp = self.spring_impulse - old;
                    } else {
                        self.spring_impulse += d_imp;
                    }
                    let p_sp = axis * d_imp;
                    sa.lin_vel -= response(p_sp, m_a);
                    sa.ang_vel -= i_a * r_a.perp_dot(p_sp);
                    sb.lin_vel += response(p_sp, m_b);
                    sb.ang_vel += i_b * r_b.perp_dot(p_sp);
                }
                let va_now = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                let vb_now = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                let cdot = axis.dot(if has_spring { vb_now - va_now } else { rel_v });

                let applied = if zero_slack {
                    solve_upper_limit(
                        &mut self.linear_impulse.x,
                        cdot,
                        eff_mass,
                        max_length - cur_len,
                        limit_response,
                        h,
                    )
                } else {
                    let (gap, upper) = if min_length >= max_length {
                        (cur_len - length, None)
                    } else {
                        (cur_len - min_length, Some(max_length - cur_len))
                    };
                    solve_limit(
                        &mut self.linear_impulse.x,
                        cdot,
                        eff_mass,
                        gap,
                        upper,
                        limit_response,
                        h,
                    )
                };
                let p = axis * applied;
                sa.lin_vel -= response(p, m_a);
                sa.ang_vel -= i_a * r_a.perp_dot(p);
                sb.lin_vel += response(p, m_b);
                sb.ang_vel += i_b * r_b.perp_dot(p);
            }
            JointKind2d::Weld {
                reference_angle, ..
            } => {
                // Angular weld row (branch-cut free at ±PI).
                let inv_i_sum = i_a + i_b;
                if inv_i_sum > 1.0e-20 {
                    let axial_mass = 1.0 / inv_i_sum;
                    let cdot_ang = sb.ang_vel - sa.ang_vel;
                    let use_soft = use_bias || self.is_soft;
                    let (bias, ms, is) = if use_soft {
                        let c_ang = relative_angle_error(
                            (sa.delta_rot * self.base_q_a).normalize(),
                            (sb.delta_rot * self.base_q_b).normalize(),
                            reference_angle,
                        );
                        (
                            self.softness.mass_scale * self.softness.bias_rate * c_ang,
                            self.softness.mass_scale,
                            self.softness.impulse_scale,
                        )
                    } else {
                        (0.0, 1.0, 0.0)
                    };
                    let d_ang =
                        (-axial_mass * (ms * cdot_ang + bias)) - (is * self.angular_impulse);
                    self.angular_impulse += d_ang;
                    sa.ang_vel -= i_a * d_ang;
                    sb.ang_vel += i_b * d_ang;
                }

                // Linear 2×2 weld row.
                self.solve_anchor(sa, sb, r_a, r_b, dc, use_bias);
            }
            JointKind2d::Prismatic {
                local_axis_a,
                reference_angle,
                enable_limit,
                lower_translation,
                upper_translation,
                enable_motor,
                motor_speed,
                max_motor_force,
                ..
            } => {
                let q_a = (sa.delta_rot * self.base_q_a).normalize();
                let axis = q_a.rotate(local_axis_a).normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                let d = (dc + r_b) - r_a;
                let use_soft = use_bias || self.is_soft;
                let (ms, is) = if use_soft {
                    (self.softness.mass_scale, self.softness.impulse_scale)
                } else {
                    (1.0, 0.0)
                };

                // Motor and limits along slide axis.
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let k_axis = along(axis) + (i_a * a1 * a1) + (i_b * a2 * a2);
                if k_axis > 1.0e-20 {
                    let axis_mass = 1.0 / k_axis;
                    if let Some(sp) = self.spring
                        && sp.hertz > 0.0
                    {
                        let trans = axis.dot(d);
                        let c_trans = trans - sp.target;
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel);
                        let soft = self.spring_softness;
                        let mut dp = (-axis_mass
                            * (soft.mass_scale * (cdot + (soft.bias_rate * c_trans))))
                            - (soft.impulse_scale * self.spring_impulse);
                        if let Some(max_f) = sp.max_effort {
                            let old = self.spring_impulse;
                            let cap = max_f * h;
                            self.spring_impulse = clamp_f32(old + dp, -cap, cap);
                            dp = self.spring_impulse - old;
                        } else {
                            self.spring_impulse += dp;
                        }
                        let p = axis * dp;
                        sa.lin_vel -= response(p, m_a);
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += response(p, m_b);
                        sb.ang_vel += i_b * a2 * dp;
                    }
                    if enable_motor {
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel)
                            - motor_speed;
                        let old = self.motor_impulse;
                        let max_imp = max_motor_force * h;
                        self.motor_impulse = clamp_f32(old - axis_mass * cdot, -max_imp, max_imp);
                        let dp = self.motor_impulse - old;
                        let p = axis * dp;
                        sa.lin_vel -= response(p, m_a);
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += response(p, m_b);
                        sb.ang_vel += i_b * a2 * dp;
                    }
                    if enable_limit {
                        let trans = axis.dot(d);
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel);
                        let upper = (lower_translation < upper_translation)
                            .then_some(upper_translation - trans);
                        let dp = solve_limit(
                            &mut self.limit_impulse,
                            cdot,
                            axis_mass,
                            trans - lower_translation,
                            upper,
                            limit_response,
                            h,
                        );
                        let p = axis * dp;
                        sa.lin_vel -= response(p, m_a);
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += response(p, m_b);
                        sb.ang_vel += i_b * a2 * dp;
                    }
                }

                // The two rows share angular degrees of freedom. Eliminate them
                // together, after the axial drive and limits (Box2D slider).
                let s1 = (d + r_a).perp_dot(perp);
                let s2 = r_b.perp_dot(perp);
                let cdot = Vec2::new(
                    perp.dot(sb.lin_vel - sa.lin_vel) + s2 * sb.ang_vel - s1 * sa.ang_vel,
                    sb.ang_vel - sa.ang_vel,
                );
                let bias = if use_soft {
                    Vec2::new(
                        perp.dot(d),
                        relative_angle_error(
                            q_a,
                            (sb.delta_rot * self.base_q_b).normalize(),
                            reference_angle,
                        ),
                    ) * self.softness.bias_rate
                } else {
                    Vec2::ZERO
                };
                // Expand the determinant to avoid cancellation on long arms.
                let (ia, ib, x, y) = (i_a as f64, i_b as f64, s1 as f64, s2 as f64);
                let mass = crate::body::projected_mass(m_a, perp) as f64
                    + crate::body::projected_mass(m_b, perp) as f64;
                let k22 = ia + ib;
                let rhs = cdot + bias;
                let (u, v) = (rhs.x as f64, rhs.y as f64);
                let (dp, da) = if k22 <= 1.0e-20 {
                    // With rotation locked only the perpendicular translation row remains.
                    self.angular_impulse = 0.0;
                    if mass <= 1.0e-20 {
                        return;
                    }
                    (-ms * (u / mass) as f32 - is * self.linear_impulse.x, 0.0)
                } else {
                    let k11 = mass + ia * x * x + ib * y * y;
                    let k12 = ia * x + ib * y;
                    let det = mass * k22 + ia * ib * (x - y) * (x - y);
                    if det <= 1.0e-20 {
                        return;
                    }
                    let dp = -ms * ((k22 * u - k12 * v) / det) as f32 - is * self.linear_impulse.x;
                    let da = -ms * ((k11 * v - k12 * u) / det) as f32 - is * self.angular_impulse;
                    (dp, da)
                };
                self.linear_impulse = Vec2::new(self.linear_impulse.x + dp, 0.);
                self.angular_impulse += da;
                let p = perp * dp;
                sa.lin_vel -= response(p, m_a);
                sa.ang_vel -= i_a * (s1 * dp + da);
                sb.lin_vel += response(p, m_b);
                sb.ang_vel += i_b * (s2 * dp + da);
            }
            JointKind2d::Motor {
                angular_offset,
                max_force,
                max_torque,
                correction_factor,
                ..
            } => {
                // Position/angle drive motors only run on the biased pass; skipping the unbiased
                // relaxation pass prevents the motor from braking its own target velocity to zero.
                if !use_bias {
                    return;
                }
                // Full 2×2 coupled body-origin linear motor with lever arms `r_a` and `r_b`.
                let lin_err = (dc + r_b) - r_a;
                let inv_k = anchor_mass(m_a + m_b, i_a, i_b, r_a, r_b);
                if max_force > 0.0 && (inv_k.xx > 0.0 || inv_k.yy > 0.0) {
                    let bias = lin_err * (correction_factor / h);
                    let va = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                    let vb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                    let cdot = (vb - va) + bias;
                    let old = self.linear_impulse;
                    let mut next = old - inv_k.mul_vec2(cdot);
                    // A rounded diagonal can exceed the cap in the widened reaction
                    // measurement. Project in that same precision and round inward.
                    let cap = f64::from(max_force) * f64::from(h);
                    let norm_sq = |v: Vec2| {
                        let (x, y) = (f64::from(v.x), f64::from(v.y));
                        x * x + y * y
                    };
                    let squared = norm_sq(next);
                    if squared > cap * cap {
                        let scale = cap / baryx_foundation::math::sqrt_f64(squared);
                        next = Vec2::new(
                            (f64::from(next.x) * scale) as f32,
                            (f64::from(next.y) * scale) as f32,
                        );
                        if norm_sq(next) > cap * cap {
                            next = next * (1. - f32::EPSILON);
                        }
                    }
                    let dp = next - old;
                    self.linear_impulse = next;
                    sa.lin_vel -= response(dp, m_a);
                    sa.ang_vel -= i_a * r_a.perp_dot(dp);
                    sb.lin_vel += response(dp, m_b);
                    sb.ang_vel += i_b * r_b.perp_dot(dp);
                }
                let inv_i = i_a + i_b;
                if inv_i > 1.0e-20 && max_torque > 0.0 {
                    let ang_err = relative_angle_error(
                        (sa.delta_rot * self.base_q_a).normalize(),
                        (sb.delta_rot * self.base_q_b).normalize(),
                        angular_offset,
                    );
                    let bias = (correction_factor / h) * ang_err;
                    let cdot = (sb.ang_vel - sa.ang_vel) + bias;
                    let old = self.angular_impulse;
                    let max_imp = max_torque * h;
                    let next = clamp_f32(old - (cdot / inv_i), -max_imp, max_imp);
                    let dp = next - old;
                    self.angular_impulse = next;
                    sa.ang_vel -= i_a * dp;
                    sb.ang_vel += i_b * dp;
                }
            }
            JointKind2d::Wheel {
                local_axis_a,
                enable_limit,
                lower_translation,
                upper_translation,
                enable_motor,
                motor_speed,
                max_motor_torque,
                spring_hertz,
                ..
            } => {
                let q_a = (sa.delta_rot * self.base_q_a).normalize();
                let axis = q_a.rotate(local_axis_a).normalize_or_zero();
                let perp = Vec2::new(-axis.y, axis.x);
                let d = (dc + r_b) - r_a;

                // 1. Rotational wheel motor.
                let inv_i_sum = i_a + i_b;
                if enable_motor && inv_i_sum > 1.0e-20 {
                    let motor_mass = 1.0 / inv_i_sum;
                    let cdot = (sb.ang_vel - sa.ang_vel) - motor_speed;
                    let old = self.motor_impulse;
                    let max_imp = max_motor_torque * h;
                    self.motor_impulse = clamp_f32(old - (motor_mass * cdot), -max_imp, max_imp);
                    let dp = self.motor_impulse - old;
                    sa.ang_vel -= i_a * dp;
                    sb.ang_vel += i_b * dp;
                }

                // 2. Suspension axial spring and optional linear travel limits along `axis`.
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let k_axis = along(axis) + (i_a * a1 * a1) + (i_b * a2 * a2);
                if k_axis > 1.0e-20 {
                    let axis_mass = 1.0 / k_axis;
                    if spring_hertz > 0.0 {
                        // Real suspension spring runs on both Push and Relax (matching Box2D v3).
                        let translation = axis.dot(d);
                        let soft = self.wheel_spring_softness;
                        let bias = soft.bias_rate * translation;
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel);
                        let dp = (-axis_mass * (soft.mass_scale * (cdot + bias)))
                            - (soft.impulse_scale * self.linear_impulse.y);
                        self.linear_impulse.y += dp;
                        let p = axis * dp;
                        sa.lin_vel -= response(p, m_a);
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += response(p, m_b);
                        sb.ang_vel += i_b * a2 * dp;
                    }
                    if enable_limit {
                        let translation = axis.dot(d);
                        let cdot = axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel)
                            - (a1 * sa.ang_vel);
                        let upper = (lower_translation < upper_translation)
                            .then_some(upper_translation - translation);
                        let dp = solve_limit(
                            &mut self.limit_impulse,
                            cdot,
                            axis_mass,
                            translation - lower_translation,
                            upper,
                            limit_response,
                            h,
                        );
                        let p = axis * dp;
                        sa.lin_vel -= response(p, m_a);
                        sa.ang_vel -= i_a * a1 * dp;
                        sb.lin_vel += response(p, m_b);
                        sb.ang_vel += i_b * a2 * dp;
                    }
                }

                // 3. Point-to-line perpendicular suspension axle constraint.
                let s1 = (d + r_a).perp_dot(perp);
                let s2 = r_b.perp_dot(perp);
                let k_perp = along(perp) + (i_a * s1 * s1) + (i_b * s2 * s2);
                if k_perp > 1.0e-20 {
                    let use_soft = use_bias || self.is_soft;
                    let (bias, ms, is) = if use_soft {
                        let c_perp = perp.dot(d);
                        (
                            self.softness.mass_scale * self.softness.bias_rate * c_perp,
                            self.softness.mass_scale,
                            self.softness.impulse_scale,
                        )
                    } else {
                        (0.0, 1.0, 0.0)
                    };
                    let cdot_perp =
                        perp.dot(sb.lin_vel - sa.lin_vel) + (s2 * sb.ang_vel) - (s1 * sa.ang_vel);
                    let old_p = self.linear_impulse.x;
                    let dp = (-(1.0 / k_perp) * ((ms * cdot_perp) + bias)) - (is * old_p);
                    self.linear_impulse.x = old_p + dp;
                    let p = perp * dp;
                    sa.lin_vel -= response(p, m_a);
                    sa.ang_vel -= i_a * s1 * dp;
                    sb.lin_vel += response(p, m_b);
                    sb.ang_vel += i_b * s2 * dp;
                }
            }
            JointKind2d::Filter => {}
            JointKind2d::Mover {
                target_linear_velocity,
                max_force,
            } => {
                let inv_m = m_a + m_b;

                if max_force.x > 0.0 && inv_m.x > 1.0e-20 {
                    let eff_m = 1.0 / inv_m.x;
                    let cdot_x = (sb.lin_vel.x - sa.lin_vel.x) - target_linear_velocity.x;
                    let old = self.linear_impulse.x;
                    let cap = max_force.x * h;
                    let next = clamp_f32(old - (eff_m * cdot_x), -cap, cap);
                    let dx = next - old;
                    self.linear_impulse.x = next;
                    sa.lin_vel.x -= dx * m_a.x;
                    sb.lin_vel.x += dx * m_b.x;
                } else {
                    self.linear_impulse.x = 0.0;
                }
                if max_force.y > 0.0 && inv_m.y > 1.0e-20 {
                    let eff_m = 1.0 / inv_m.y;
                    let cdot_y = (sb.lin_vel.y - sa.lin_vel.y) - target_linear_velocity.y;
                    let old = self.linear_impulse.y;
                    let cap = max_force.y * h;
                    let next = clamp_f32(old - (eff_m * cdot_y), -cap, cap);
                    let dy = next - old;
                    self.linear_impulse.y = next;
                    sa.lin_vel.y -= dy * m_a.y;
                    sb.lin_vel.y += dy * m_b.y;
                } else {
                    self.linear_impulse.y = 0.0;
                }
            }
            JointKind2d::Pogo {
                local_axis_a,
                rest_length,
                spring_hertz,
                ..
            } => {
                let q_a = (sa.delta_rot * self.base_q_a).normalize();
                let axis = q_a.rotate(local_axis_a).normalize_or_zero();
                let d = (dc + r_b) - r_a;
                let a1 = (d + r_a).perp_dot(axis);
                let a2 = r_b.perp_dot(axis);
                let k_axis = along(axis) + (i_a * a1 * a1) + (i_b * a2 * a2);
                if k_axis > 1.0e-20 {
                    let axis_mass = 1.0 / k_axis;
                    let use_soft = use_bias || spring_hertz > 0.0;
                    let soft = if use_soft {
                        self.wheel_spring_softness
                    } else {
                        Softness::RIGID
                    };
                    let c = axis.dot(d) - rest_length;
                    let bias = if use_soft { soft.bias_rate * c } else { 0.0 };
                    let cdot =
                        axis.dot(sb.lin_vel - sa.lin_vel) + (a2 * sb.ang_vel) - (a1 * sa.ang_vel);
                    let old = self.linear_impulse.x;
                    let dp = (-axis_mass * (soft.mass_scale * (cdot + bias)))
                        - (soft.impulse_scale * old);
                    self.linear_impulse.x = old + dp;
                    self.linear_impulse.y = 0.0;
                    let p = axis * dp;
                    sa.lin_vel -= response(p, m_a);
                    sa.ang_vel -= i_a * a1 * dp;
                    sb.lin_vel += response(p, m_b);
                    sb.ang_vel += i_b * a2 * dp;
                }
            }
        }
    }
}
