use super::*;

impl Joint {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_path(
        &mut self,
        pc: PathConstraint3d,
        a: &mut Rigid,
        b: &mut Rigid,
        ra: Vec3,
        rb: Vec3,
        h: f32,
        phase: Phase,
        paths: &PathRegistry,
    ) {
        let Some(path) = paths.get(pc.path_id) else {
            return;
        };
        let warm = matches!(phase, Phase::Warm);
        let relax = matches!(phase, Phase::Relax);
        let qa = a.orientation() * self.frame.local_rot_a;
        let qb = b.orientation() * self.frame.local_rot_b;
        let delta_world = self.base + (b.state.delta_pos - a.state.delta_pos) + (rb - ra);
        let pos_local = qa.inv_rotate(delta_world);
        let frac = path.closest_point(pos_local, self.phase);
        self.phase = frac;
        let sample = path.evaluate(frac);

        let t_world = qa.rotate(sample.tangent).normalize_or_zero();
        let n_world = qa.rotate(sample.normal).normalize_or_zero();
        let b_world = qa.rotate(sample.binormal).normalize_or_zero();
        if t_world == Vec3::ZERO || n_world == Vec3::ZERO || b_world == Vec3::ZERO {
            return;
        }
        // Co-rotating rail lever arm on body A (matches Prismatic):
        // d/dt(n_world · (p_B + rb - p_A - ra_point)) uses ra_eff = ra + delta_world.
        let ra_eff = ra + delta_world;
        let err_world = delta_world - qa.rotate(sample.position);

        // Rigid rails use critically damped high-gain Push (beta = 0.8/h) and bias-free Relax
        // for sub-millimetre curve tracking with zero velocity energy injection.
        let s_lin = if self.is_soft() {
            self.soft
        } else if relax {
            Softness::RIGID
        } else {
            Softness {
                bias_rate: 0.8 / h,
                mass_scale: 1.0,
                impulse_scale: 0.0,
            }
        };
        let s_ang = if relax && !self.is_soft() {
            Softness::RIGID
        } else {
            self.soft
        };

        // 1. Coupled 2x2 perpendicular linear rows locking body B's anchor onto the spline.
        let [dp0, dp1] = if warm {
            [self.rows[0], self.rows[1]]
        } else {
            let rn = response(a, b, ra_eff, rb, n_world);
            let rbi = response(a, b, ra_eff, rb, b_world);
            let mass = crate::mass::solve_spd2(SymMat2 {
                xx: n_world.dot(rn),
                xy: b_world.dot(rn),
                yy: b_world.dot(rbi),
            });
            let v_rel = b.velocity_at(rb) - a.velocity_at(ra_eff);
            let rhs0 = n_world.dot(v_rel) + s_lin.bias_rate * n_world.dot(err_world);
            let rhs1 = b_world.dot(v_rel) + s_lin.bias_rate * b_world.dot(err_world);
            let dp0 = -(mass.xx * rhs0 + mass.xy * rhs1) * s_lin.mass_scale
                - self.rows[0] * s_lin.impulse_scale;
            let dp1 = -(mass.xy * rhs0 + mass.yy * rhs1) * s_lin.mass_scale
                - self.rows[1] * s_lin.impulse_scale;
            let n0 = flush_subnormal_f32(self.rows[0] + dp0);
            let n1 = flush_subnormal_f32(self.rows[1] + dp1);
            let d0 = n0 - self.rows[0];
            let d1 = n1 - self.rows[1];
            self.rows[0] = n0;
            self.rows[1] = n1;
            [d0, d1]
        };
        apply(a, b, ra_eff, rb, n_world * dp0 + b_world * dp1);

        // 2. Along-path motor or passive tangential friction (stored in self.rows[2]).
        // Solved before along-path limits so hard path stops always take precedence.
        if let Some(motor) = pc.motor {
            match motor {
                PathMotor3d::Velocity {
                    target_speed,
                    max_force,
                } => {
                    if max_force > 0.0 {
                        let cap = max_force * h;
                        let p = if warm {
                            self.rows[2] = clamp_f32(self.rows[2], -cap, cap);
                            self.rows[2]
                        } else {
                            let den = t_world.dot(response(a, b, ra_eff, rb, t_world));
                            if den > 1e-20 && den.is_finite() {
                                let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                                let old = self.rows[2];
                                let dp = -(v_t - target_speed) / den;
                                let next = flush_subnormal_f32(clamp_f32(old + dp, -cap, cap));
                                self.rows[2] = next;
                                next - old
                            } else {
                                0.0
                            }
                        };
                        apply(a, b, ra_eff, rb, t_world * p);
                    } else {
                        self.rows[2] = 0.0;
                    }
                }
                PathMotor3d::Position {
                    target_fraction,
                    frequency,
                    damping_ratio,
                    max_force,
                } => {
                    if max_force > 0.0 {
                        let cap = max_force * h;
                        let p = if warm {
                            self.rows[2] = clamp_f32(self.rows[2], -cap, cap);
                            self.rows[2]
                        } else {
                            let den = t_world.dot(response(a, b, ra_eff, rb, t_world));
                            if den > 1e-20 && den.is_finite() {
                                let sm = Softness::from_hertz_zeta(frequency, damping_ratio, h);
                                let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                                let arc_err = path.signed_arc_delta(frac, target_fraction)
                                    + err_world.dot(t_world);
                                let old = self.rows[2];
                                let dp = -sm.mass_scale * (v_t + sm.bias_rate * arc_err) / den
                                    - sm.impulse_scale * old;
                                let next = flush_subnormal_f32(clamp_f32(old + dp, -cap, cap));
                                self.rows[2] = next;
                                next - old
                            } else {
                                0.0
                            }
                        };
                        apply(a, b, ra_eff, rb, t_world * p);
                    } else {
                        self.rows[2] = 0.0;
                    }
                }
            }
        } else if pc.max_friction_force > 0.0 {
            let cap = pc.max_friction_force * h;
            let p = if warm {
                self.rows[2] = clamp_f32(self.rows[2], -cap, cap);
                self.rows[2]
            } else {
                let den = t_world.dot(response(a, b, ra_eff, rb, t_world));
                if den > 1e-20 && den.is_finite() {
                    let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                    let old = self.rows[2];
                    let dp = -v_t / den;
                    let next = flush_subnormal_f32(clamp_f32(old + dp, -cap, cap));
                    self.rows[2] = next;
                    next - old
                } else {
                    0.0
                }
            };
            apply(a, b, ra_eff, rb, t_world * p);
        } else {
            self.rows[2] = 0.0;
        }

        // 3. Along-path fraction limits (stored in self.rows[3]).
        // Open paths automatically enforce [0, max_fraction] when custom limits are None.
        let eff_limits = pc
            .limits
            .or_else(|| (!path.is_loop()).then_some((0.0, path.max_fraction())));
        if let Some((lo_f, hi_f)) = eff_limits {
            let cur_s = path.arc_length_at_fraction_f64(f64::from(frac))
                + f64::from(err_world.dot(t_world));
            let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
            let cache = &mut self.rows[3];
            let mut speculative = false;
            let (error, lo_imp, hi_imp, target, active) = match path
                .classify_limit_arc(cur_s, lo_f, hi_f)
            {
                crate::path::LimitArcClass::Locked(err) => (err, -f32::MAX, f32::MAX, 0.0, true),
                crate::path::LimitArcClass::Inside { dist_lo, dist_hi } => {
                    if warm || self.limit_softness.is_some() {
                        *cache = 0.0;
                        (0.0, 0.0, 0.0, 0.0, false)
                    } else if v_t * h < -dist_lo {
                        speculative = true;
                        (0.0, 0.0, f32::MAX, -dist_lo / h, true)
                    } else if v_t * h > dist_hi {
                        speculative = true;
                        (0.0, -f32::MAX, 0.0, dist_hi / h, true)
                    } else if *cache > 0.0 {
                        speculative = true;
                        (0.0, 0.0, f32::MAX, -dist_lo / h, true)
                    } else if *cache < 0.0 {
                        speculative = true;
                        (0.0, -f32::MAX, 0.0, dist_hi / h, true)
                    } else {
                        (0.0, 0.0, 0.0, 0.0, false)
                    }
                }
                crate::path::LimitArcClass::Below(err) => (err, 0.0, f32::MAX, 0.0, true),
                crate::path::LimitArcClass::Above(err) => (err, -f32::MAX, 0.0, 0.0, true),
            };
            if active {
                if warm {
                    *cache = clamp_f32(*cache, lo_imp, hi_imp);
                }
                let mut p = *cache;
                if !warm {
                    let den = t_world.dot(response(a, b, ra_eff, rb, t_world));
                    if den > 1e-20 && den.is_finite() {
                        let c = if speculative {
                            Softness::RIGID
                        } else if lo_f == hi_f {
                            s_lin
                        } else {
                            self.limit_softness.unwrap_or(s_lin)
                        };
                        let dp = -c.mass_scale * (v_t - target + c.bias_rate * error) / den
                            - c.impulse_scale * p;
                        *cache = flush_subnormal_f32(clamp_f32(p + dp, lo_imp, hi_imp));
                        p = *cache - p;
                    } else {
                        p = 0.0;
                    }
                }
                apply(a, b, ra_eff, rb, t_world * p);
            }
        } else {
            self.rows[3] = 0.0;
        }

        // 4. Optional rotational alignment to path frame (tangent, normal, binormal) with exact
        // curved-path Darboux angular velocity coupling `omega_path(s) * v_tangent` and its
        // coupled linear-angular Jacobian so moving carts track curves without steady-state lag.
        let omega_darboux = if pc.rotation_mode != PathRotationMode3d::Free {
            qa.rotate(path.darboux_rate(frac)).flush_subnormal()
        } else {
            Vec3::ZERO
        };
        // Row 6 records the tangential resultant of the angular Jacobian for reaction().
        self.rows[6] = 0.0;
        let t_lin_inv = t_world.dot(product(t_world, a.inv_mass + b.inv_mass));
        let ra_x_t = ra_eff.cross(t_world);
        let rb_x_t = rb.cross(t_world);
        match pc.rotation_mode {
            PathRotationMode3d::Free => {
                self.angular = Vec3::ZERO;
                self.rows[4] = 0.0;
                self.rows[5] = 0.0;
            }
            PathRotationMode3d::Tangent | PathRotationMode3d::Normal => {
                let q_path = qa * sample.rotation();
                let ([n0, n1], errs_2) = if pc.rotation_mode == PathRotationMode3d::Tangent {
                    hinge_perpendicular_rows(q_path, qb)
                } else {
                    hinge_perpendicular_rows(
                        hinge_frame_for_axis(q_path, 1),
                        hinge_frame_for_axis(qb, 1),
                    )
                };
                let k0 = n0.dot(omega_darboux);
                let k1 = n1.dot(omega_darboux);
                let [dp0, dp1] = if warm {
                    [self.rows[4], self.rows[5]]
                } else {
                    let wa0 = -n0 + ra_x_t * k0;
                    let wa1 = -n1 + ra_x_t * k1;
                    let wb0 = n0 - rb_x_t * k0;
                    let wb1 = n1 - rb_x_t * k1;
                    let ia0 = a.inv_i.mul_vec3(wa0);
                    let ia1 = a.inv_i.mul_vec3(wa1);
                    let ib0 = b.inv_i.mul_vec3(wb0);
                    let ib1 = b.inv_i.mul_vec3(wb1);
                    let mass = crate::mass::solve_spd2(SymMat2 {
                        xx: wa0.dot(ia0) + wb0.dot(ib0) + k0 * k0 * t_lin_inv,
                        xy: wa0.dot(ia1) + wb0.dot(ib1) + k0 * k1 * t_lin_inv,
                        yy: wa1.dot(ia1) + wb1.dot(ib1) + k1 * k1 * t_lin_inv,
                    });
                    let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                    let w = (b.state.ang_vel - a.state.ang_vel) - omega_darboux * v_t;
                    let rhs0 = n0.dot(w) + errs_2[0] * s_ang.bias_rate;
                    let rhs1 = n1.dot(w) + errs_2[1] * s_ang.bias_rate;
                    let dp0 = -(mass.xx * rhs0 + mass.xy * rhs1) * s_ang.mass_scale
                        - self.rows[4] * s_ang.impulse_scale;
                    let dp1 = -(mass.xy * rhs0 + mass.yy * rhs1) * s_ang.mass_scale
                        - self.rows[5] * s_ang.impulse_scale;
                    self.rows[4] = flush_subnormal_f32(self.rows[4] + dp0);
                    self.rows[5] = flush_subnormal_f32(self.rows[5] + dp1);
                    [dp0, dp1]
                };
                self.angular = n0 * self.rows[4] + n1 * self.rows[5];
                torque(a, b, n0 * dp0 + n1 * dp1);
                self.rows[6] = -(k0 * self.rows[4] + k1 * self.rows[5]);
                let lin_couple = -(k0 * dp0 + k1 * dp1);
                if lin_couple != 0.0 {
                    apply(a, b, ra_eff, rb, t_world * lin_couple);
                }
            }
            PathRotationMode3d::FullyConstrained => {
                self.rows[4] = 0.0;
                self.rows[5] = 0.0;
                let q_path = qa * sample.rotation();
                let dp = if warm {
                    self.angular
                } else {
                    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
                    let ks = [omega_darboux.x, omega_darboux.y, omega_darboux.z];
                    let wa = [
                        -axes[0] + ra_x_t * ks[0],
                        -axes[1] + ra_x_t * ks[1],
                        -axes[2] + ra_x_t * ks[2],
                    ];
                    let wb = [
                        axes[0] - rb_x_t * ks[0],
                        axes[1] - rb_x_t * ks[1],
                        axes[2] - rb_x_t * ks[2],
                    ];
                    let ia = wa.map(|v| a.inv_i.mul_vec3(v));
                    let ib = wb.map(|v| b.inv_i.mul_vec3(v));
                    let k_mat = SymMat3 {
                        xx: wa[0].dot(ia[0]) + wb[0].dot(ib[0]) + ks[0] * ks[0] * t_lin_inv,
                        xy: wa[0].dot(ia[1]) + wb[0].dot(ib[1]) + ks[0] * ks[1] * t_lin_inv,
                        xz: wa[0].dot(ia[2]) + wb[0].dot(ib[2]) + ks[0] * ks[2] * t_lin_inv,
                        yy: wa[1].dot(ia[1]) + wb[1].dot(ib[1]) + ks[1] * ks[1] * t_lin_inv,
                        yz: wa[1].dot(ia[2]) + wb[1].dot(ib[2]) + ks[1] * ks[2] * t_lin_inv,
                        zz: wa[2].dot(ia[2]) + wb[2].dot(ib[2]) + ks[2] * ks[2] * t_lin_inv,
                    };
                    let ang_mass = crate::mass::solve_spd3(k_mat);
                    let v_t = t_world.dot(b.velocity_at(rb) - a.velocity_at(ra_eff));
                    let w = (b.state.ang_vel - a.state.ang_vel) - omega_darboux * v_t;
                    let err = angular_error(q_path, qb);
                    let dp = ang_mass.mul_vec3(w + q_path.rotate(err) * s_ang.bias_rate)
                        * (-s_ang.mass_scale)
                        - self.angular * s_ang.impulse_scale;
                    self.angular = (self.angular + dp).flush_subnormal();
                    dp
                };
                torque(a, b, dp);
                self.rows[6] = -omega_darboux.dot(self.angular);
                let lin_couple = -omega_darboux.dot(dp);
                if lin_couple != 0.0 {
                    apply(a, b, ra_eff, rb, t_world * lin_couple);
                }
            }
        }
    }
}
