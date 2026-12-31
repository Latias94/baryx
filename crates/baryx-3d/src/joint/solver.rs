use super::*;

impl Joint {
    /// Creates a constraint between distinct body indices of one island.
    pub fn new(frame: JointFrame3d, kind: JointKind3d) -> Self {
        Self {
            frame,
            kind,
            hertz: 0.0,
            zeta: 1.0,
            soft: Softness::RIGID,
            limit_spring: None,
            limit_softness: None,
            ra: Vec3::ZERO,
            rb: Vec3::ZERO,
            base: Vec3::ZERO,
            mass: SymMat3::ZERO,
            angular_mass: SymMat3::ZERO,
            linear: Vec3::ZERO,
            angular: Vec3::ZERO,
            rows: [0.0; 7],
            phase: 0.,
            previous: [Quat::IDENTITY; 2],
            spans: [Vec3::ZERO; 2],
            cached_arms: [Vec3::ZERO; 2],
            cached_lin_mass: Vec3::ZERO,
            cached_inv_i: [SymMat3::ZERO; 2],
            cached_mass_valid: false,
            st_cache: SwingTwistCache::default(),
        }
    }
    pub(crate) fn is_soft(&self) -> bool {
        self.hertz > 0.0
    }
    pub(crate) fn prepare(&mut self, base: Vec3, a: &Rigid, b: &Rigid, h: f32) {
        self.ra = a.rotation.rotate(self.frame.local_anchor_a);
        self.rb = b.rotation.rotate(self.frame.local_anchor_b);
        self.base = base;
        self.previous = [a.rotation, b.rotation];
        // Spherical batches solve K at the current pose. A positive linear
        // floor bounds the inverse. Keep full PSD validation for locked,
        // extreme or degenerate inputs where that argument does not apply.
        let linear = a.inv_mass + b.inv_mass;
        let bounded = |r: Vec3, m: SymMat3| {
            r.length_squared() < 1e12
                && [m.xx, m.xy, m.xz, m.yy, m.yz, m.zz]
                    .into_iter()
                    .all(|x| abs_f32(x) < 1e12)
        };
        if !matches!(self.kind, JointKind3d::Spherical)
            || ![linear.x, linear.y, linear.z]
                .into_iter()
                .all(|x| (1e-12..1e12).contains(&x))
            || !bounded(self.ra, a.inv_i)
            || !bounded(self.rb, b.inv_i)
        {
            self.mass = anchor_mass(a, b, self.ra, self.rb);
            self.cached_arms = [self.ra, self.rb];
            self.cached_lin_mass = linear;
            self.cached_inv_i = [a.inv_i, b.inv_i];
            self.cached_mass_valid = true;
        } else {
            self.cached_mass_valid = false;
        }
        if matches!(
            self.kind,
            JointKind3d::Fixed | JointKind3d::Prismatic(..) | JointKind3d::Motor(..)
        ) {
            self.angular_mass = crate::mass::solve_spd3(a.inv_i + b.inv_i);
        }
        if let JointKind3d::SwingTwist(st) = self.kind {
            let (twist_soft, twist_cfm, swing_soft, swing_cfm) = if let Some(m) = st.motor {
                let (ts, tc) = m.twist.coefficients(h);
                let (ss, sc) = m.swing.coefficients(h);
                (ts, tc, ss, sc)
            } else {
                (Softness::RIGID, 0.0, Softness::RIGID, 0.0)
            };
            self.st_cache = SwingTwistCache {
                a_el: sin(st.plane_half_cone_angle * 0.5),
                b_el: sin(st.normal_half_cone_angle * 0.5),
                twist_soft,
                twist_cfm,
                swing_soft,
                swing_cfm,
                h,
                valid: true,
            };
        } else {
            self.st_cache.valid = false;
        }
        self.limit_softness = self
            .limit_spring
            .map(|s| Softness::from_hertz_zeta(s.hertz, s.damping_ratio, h));
        self.soft = if self.hertz == 0.0 {
            if matches!(
                self.kind,
                // A rail's angular rows couple translation to the moving
                // tangent frame, as in the other geared mechanisms.
                JointKind3d::Gear(_)
                    | JointKind3d::RackAndPinion(_)
                    | JointKind3d::Pulley(_)
                    | JointKind3d::Path(_)
            ) {
                Softness::from_hertz_zeta_with_cap(30., max_f32(self.zeta, 1.0), h, 0.125)
            } else {
                Softness::rigid_joint(h)
            }
        } else {
            Softness::from_hertz_zeta(self.hertz, self.zeta, h)
        };
    }
    #[inline]
    pub(crate) fn solve(
        &mut self,
        a: &mut Rigid,
        b: &mut Rigid,
        h: f32,
        phase: Phase,
        paths: &PathRegistry,
    ) {
        let ra = a.state.delta_rot.rotate(self.ra);
        let rb = b.state.delta_rot.rotate(self.rb);
        if let JointKind3d::Path(pc) = self.kind {
            return self.solve_path(pc, a, b, ra, rb, h, phase, paths);
        }
        if matches!(
            self.kind,
            JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_) | JointKind3d::Pulley(_)
        ) {
            return self.solve_mechanism(a, b, ra, rb, h, phase);
        }
        let solve_linear_anchor = |joint: &mut Self, a: &mut Rigid, b: &mut Rigid| {
            let p = if matches!(phase, Phase::Warm) {
                joint.linear
            } else {
                let v = b.velocity_at(rb) - a.velocity_at(ra);
                let mass = joint.cached_anchor_mass(a, b, ra, rb);
                let dp = if matches!(phase, Phase::Relax) && !joint.is_soft() {
                    mass.mul_vec3(-v)
                } else {
                    let s = joint.soft;
                    let gap = joint.base + (b.state.delta_pos - a.state.delta_pos) + (rb - ra);
                    mass.mul_vec3(v + gap * s.bias_rate) * (-s.mass_scale)
                        - joint.linear * s.impulse_scale
                };
                joint.linear = (joint.linear + dp).flush_subnormal();
                dp
            };
            apply(a, b, ra, rb, p);
        };
        // An angular impulse changes the velocity at an offset pivot. Close
        // the point constraint last, before integrating the substep.
        self.solve_remaining(a, b, ra, rb, h, phase);
        if matches!(
            self.kind,
            JointKind3d::SwingTwist(_) | JointKind3d::Fixed | JointKind3d::Revolute(..)
        ) {
            solve_linear_anchor(self, a, b);
        }
    }
    #[inline(always)]
    fn cached_anchor_mass(&mut self, a: &Rigid, b: &Rigid, ra: Vec3, rb: Vec3) -> SymMat3 {
        let lin = a.inv_mass + b.inv_mass;
        if self.cached_mass_valid
            && self.cached_arms[0] == ra
            && self.cached_arms[1] == rb
            && self.cached_lin_mass == lin
            && self.cached_inv_i[0] == a.inv_i
            && self.cached_inv_i[1] == b.inv_i
        {
            return self.mass;
        }
        let m = anchor_mass(a, b, ra, rb);
        self.mass = m;
        self.cached_arms = [ra, rb];
        self.cached_lin_mass = lin;
        self.cached_inv_i = [a.inv_i, b.inv_i];
        self.cached_mass_valid = true;
        m
    }
    // Dynamic increments are bounded. Driven shafts can turn many times per substep.
    pub(crate) fn advance_phase(&mut self, a: &Rigid, b: &Rigid, h: f32) {
        let [qa, qb] = self.previous;
        let travel = a.state.delta_pos - self.spans[0];
        let angle = |body: &Rigid, from: Quat, axis: Vec3| {
            if body.inv_mass == Vec3::ZERO
                && body.inv_i == SymMat3::ZERO
                && body.state.ang_vel.length() * h >= PI
            {
                from.rotate(axis).dot(body.state.ang_vel) * h
            } else {
                from.inv_mul(body.orientation()).twist_angle(axis)
            }
        };
        let delta = match self.kind {
            JointKind3d::Gear(g) => angle(a, qa, g.axis_a) + g.ratio * angle(b, qb, g.axis_b),
            JointKind3d::RackAndPinion(r) => {
                travel.dot(qa.rotate(r.slide_axis_a))
                    - r.pitch_radius * angle(b, qb, r.hinge_axis_b)
            }
            _ => return,
        };
        self.spans[0] = a.state.delta_pos;
        self.previous = [a.orientation(), b.orientation()];
        self.phase = flush_subnormal_f32(self.phase + delta);
    }

    fn solve_mechanism(
        &mut self,
        a: &mut Rigid,
        b: &mut Rigid,
        ra: Vec3,
        rb: Vec3,
        h: f32,
        phase: Phase,
    ) {
        use JointKind3d::*;
        let z = Vec3::ZERO;
        let mut collapsed = [false; 2];
        // (u,x) and (v,y) are the two linear/angular Jacobian pairs.
        let (u, x, v, y, error, slack) = match self.kind {
            Gear(g) => (
                z,
                a.orientation().rotate(g.axis_a),
                z,
                b.orientation().rotate(g.axis_b) * g.ratio,
                self.phase,
                false,
            ),
            RackAndPinion(r) => (
                a.orientation().rotate(r.slide_axis_a),
                z,
                z,
                b.orientation().rotate(r.hinge_axis_b) * (-r.pitch_radius),
                self.phase,
                false,
            ),
            Pulley(p) => {
                let da = self.spans[0] + a.state.delta_pos + ra;
                let db = self.spans[1] + b.state.delta_pos + rb;
                // At the pivot the directional derivative of length is |v|.
                collapsed = [da, db].map(|d| d.length_squared() <= 1e-16);
                let u_dir = if collapsed[0] { a.velocity_at(ra) } else { da }.normalize_or_zero();
                let v_dir = if collapsed[1] { b.velocity_at(rb) } else { db }.normalize_or_zero();
                if collapsed.contains(&true) && matches!(phase, Phase::Warm) {
                    self.rows[0] = 0.;
                }
                self.rows[1] = u_dir.x;
                self.rows[2] = u_dir.y;
                self.rows[3] = u_dir.z;
                self.rows[4] = v_dir.x;
                self.rows[5] = v_dir.y;
                self.rows[6] = v_dir.z;
                let v = v_dir * p.ratio;
                (
                    u_dir,
                    ra.cross(u_dir),
                    v,
                    rb.cross(v),
                    da.length() + p.ratio * db.length() - p.max_length,
                    p.allow_slack,
                )
            }
            _ => return,
        };
        let du = product(u, a.inv_mass);
        let dv = product(v, b.inv_mass);
        let dx = a.inv_i.mul_vec3(x);
        let dy = b.inv_i.mul_vec3(y);
        let k = (u.dot(du) + x.dot(dx)) + (v.dot(dv) + y.dot(dy));
        if !k.is_finite() || k <= 1e-20 {
            self.rows[0] = 0.;
            return;
        }
        let old = self.rows[0];
        let impulse = if matches!(phase, Phase::Warm) {
            if slack && error < 0. {
                self.rows[0] = 0.;
            }
            self.rows[0]
        } else {
            let speed = (u.dot(a.state.lin_vel) + x.dot(a.state.ang_vel))
                + (v.dot(b.state.lin_vel) + y.dot(b.state.ang_vel));
            let next = if slack && error < 0. {
                old - (speed + error / h) / k
            } else if self.is_soft() {
                let s = self.soft;
                let dp = -s.mass_scale * (speed + s.bias_rate * error) / k - s.impulse_scale * old;
                old + dp
            } else {
                // Structural rigid mechanism: project velocity rigidly and cap
                // positional drift bias so zeta == 0 never induces undamped Baumgarte.
                let bias = if matches!(phase, Phase::Push) {
                    min_f32(self.soft.bias_rate, 0.2 / h) * error
                } else {
                    0.
                };
                old - (speed + bias) / k
            };
            if !next.is_finite() {
                self.rows[0] = 0.;
                return;
            }
            self.rows[0] = flush_subnormal_f32(if slack { min_f32(0., next) } else { next });
            self.rows[0] - old
        };
        // Clamp a collapsed end at zero outward speed and transfer residual
        // tension to the other end. No impulse can shorten a zero-length leg.
        let ka = u.dot(du) + x.dot(dx);
        let kb = v.dot(dv) + y.dot(dy);
        let floor = |collapsed: bool, speed: f32, k: f32| {
            if collapsed && k > 0. {
                -max_f32(0., speed) / k
            } else {
                -f32::MAX
            }
        };
        let fa = floor(collapsed[0], u.dot(a.velocity_at(ra)), ka);
        let fb = floor(collapsed[1], v.dot(b.velocity_at(rb)), kb);
        let (ia, ib) = if impulse < fa && fa >= fb && kb > 0. {
            (fa, max_f32(fb, impulse + (impulse - fa) * ka / kb))
        } else if impulse < fb && ka > 0. {
            (max_f32(fa, impulse + (impulse - fb) * kb / ka), fb)
        } else {
            (max_f32(impulse, fa), max_f32(impulse, fb))
        };
        if collapsed.contains(&true) {
            self.rows[0] = old + min_f32(ia, ib);
        }
        let d_va = du * ia;
        let d_wa = dx * ia;
        let d_vb = dv * ib;
        let d_wb = dy * ib;
        if !(d_va.is_finite() && d_wa.is_finite() && d_vb.is_finite() && d_wb.is_finite()) {
            self.rows[0] = 0.;
            return;
        }
        a.state.lin_vel += d_va;
        a.state.ang_vel += d_wa;
        b.state.lin_vel += d_vb;
        b.state.ang_vel += d_wb;
    }

    // Reconstruct the final resultant in the same row bases as the solver.
    // A drive and a limit can oppose one another on the same coordinate.
    pub(crate) fn reaction(&self, linear: Vec3, qa: Quat, qb: Quat) -> (f32, f32) {
        use JointKind3d::*;
        let r = self.rows;
        let magnitude = abs_f32(r[0]);
        match self.kind {
            Distance(..) => (magnitude, 0.),
            Gear(g) => (0., magnitude * max_f32(1., abs_f32(g.ratio))),
            RackAndPinion(p) => (magnitude, magnitude * p.pitch_radius),
            Pulley(p) => (magnitude * max_f32(1., p.ratio), 0.),
            Path(pc) => {
                let lin = Vec3::new(r[2] + r[3] + r[6], r[0], r[1]).length();
                let ang = if pc.rotation_mode == PathRotationMode3d::Free {
                    0.
                } else {
                    self.angular.length()
                };
                (lin, ang)
            }
            Prismatic(..) => (
                Vec3::new(r[0] + r[6], r[1], r[2]).length(),
                self.angular.length(),
            ),
            Revolute(..) => {
                let qa = qa * self.frame.local_rot_a;
                let qb = qb * self.frame.local_rot_b;
                let ([n0, n1], _) = hinge_perpendicular_rows(qa, qb);
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let (q_swing, _) = decompose_swing_twist_x(relative);
                let twist_axis = (qa * q_swing).rotate(Vec3::X);
                let angular = n0 * r[4] + n1 * r[5] + twist_axis * (r[3] + r[6]);
                (linear.length(), angular.length())
            }
            SwingTwist(st) => {
                let qa = qa * self.frame.local_rot_a;
                let qb = qb * self.frame.local_rot_b;
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let (q_swing, _) = decompose_swing_twist_x(relative);
                let twist_to_world = qa * q_swing;
                let ax = twist_to_world.rotate(Vec3::X);
                let ay = twist_to_world.rotate(Vec3::Y);
                let az = twist_to_world.rotate(Vec3::Z);
                let mut angular =
                    ax * (self.angular.x + r[2]) + ay * self.angular.y + az * self.angular.z;
                let y_locked = st.plane_half_cone_angle <= 1e-4;
                let z_locked = st.normal_half_cone_angle <= 1e-4;
                if y_locked && z_locked {
                    let ([n0, n1], _) = hinge_perpendicular_rows(qa, qb);
                    angular += n0 * r[0] + n1 * r[1];
                } else if y_locked || z_locked {
                    angular += ay * r[0] + az * r[1];
                } else if r[0] != 0.0 {
                    let axis = swing_cone_axis(qa, twist_to_world, q_swing, st);
                    angular += axis * r[0];
                }
                (linear.length(), angular.length())
            }
            Generic6Dof(spec) => {
                let qa = qa * self.frame.local_rot_a;
                let qb = qb * self.frame.local_rot_b;
                let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
                let (q_swing, _) = decompose_swing_twist_x(relative);
                let basis = [Vec3::X, Vec3::Y, Vec3::Z];
                let locked_count = (0..3)
                    .filter(|&i| matches!(spec[i + 3], JointAxis3d::Locked))
                    .count();
                let mut angular = Vec3::ZERO;
                if locked_count == 2 {
                    let free_i = (0..3)
                        .find(|&i| !matches!(spec[i + 3], JointAxis3d::Locked))
                        .unwrap_or(0);
                    let ([n0, n1], _) = hinge_perpendicular_rows(
                        hinge_frame_for_axis(qa, free_i),
                        hinge_frame_for_axis(qb, free_i),
                    );
                    let locked_indices = [(free_i + 1) % 3, (free_i + 2) % 3];
                    angular += n0 * r[3 + locked_indices[0]] + n1 * r[3 + locked_indices[1]];
                    let e = basis[free_i];
                    let axis = match spec[3 + free_i] {
                        JointAxis3d::Limited(..) => coordinate_axis(qa, q_swing, e).0,
                        _ => qa.rotate(e),
                    };
                    angular += axis * r[3 + free_i];
                } else {
                    for (i, e) in basis.into_iter().enumerate() {
                        let axis = match spec[i + 3] {
                            JointAxis3d::Limited(..) => coordinate_axis(qa, q_swing, e).0,
                            JointAxis3d::Locked if locked_count == 1 => {
                                coordinate_axis(qa, q_swing, e).0
                            }
                            _ => qa.rotate(e),
                        };
                        angular += axis * r[i + 3];
                    }
                }
                let force = Vec3::new(r[0], r[1], r[2]);
                (force.length(), angular.length())
            }
            _ => (linear.length(), self.angular.length()),
        }
    }
    fn solve_remaining(
        &mut self,
        a: &mut Rigid,
        b: &mut Rigid,
        ra: Vec3,
        rb: Vec3,
        h: f32,
        phase: Phase,
    ) {
        use JointKind3d::*;
        let warm = matches!(phase, Phase::Warm);
        let relax = matches!(phase, Phase::Relax);
        let s = if relax && !self.is_soft() {
            Softness::RIGID
        } else {
            self.soft
        };
        let gap = self.base + (b.state.delta_pos - a.state.delta_pos) + (rb - ra);
        let qa = a.orientation() * self.frame.local_rot_a;
        let qb = b.orientation() * self.frame.local_rot_b;
        let err = angular_error(qa, qb);
        let angular_k = a.inv_i + b.inv_i;
        if matches!(self.kind, Fixed | Prismatic(..)) {
            let p = if warm {
                self.angular
            } else {
                let w = b.state.ang_vel - a.state.ang_vel;
                let dp = self.angular_mass.mul_vec3(w + qa.rotate(err) * s.bias_rate)
                    * (-s.mass_scale)
                    - self.angular * s.impulse_scale;
                self.angular = (self.angular + dp).flush_subnormal();
                dp
            };
            torque(a, b, p);
        }
        if let Motor(v, w, f, t) = self.kind {
            let mut p = self.linear;
            let mut l = self.angular;
            if !warm {
                let mass = self.cached_anchor_mass(a, b, ra, rb);
                self.linear = bounded(
                    p + mass.mul_vec3(qa.rotate(v) - (b.velocity_at(rb) - a.velocity_at(ra))),
                    f * h,
                );
                p = self.linear - p;
            }
            apply(a, b, ra, rb, p);
            if !warm {
                self.angular = bounded(
                    l + self
                        .angular_mass
                        .mul_vec3(qa.rotate(w) - (b.state.ang_vel - a.state.ang_vel)),
                    t * h,
                );
                l = self.angular - l;
            }
            torque(a, b, l);
            return;
        }
        if let SwingTwist(st) = self.kind {
            self.solve_swing_twist(st, a, b, qa, qb, angular_k, h, phase, s);
            return;
        }
        // d(n.gap)/dt includes (omega_a x n).gap for axes attached to A.
        let ra = if matches!(self.kind, Prismatic(..) | Generic6Dof(_)) {
            ra + gap
        } else {
            ra
        };
        let basis = [Vec3::X, Vec3::Y, Vec3::Z];
        let relative = qa.inv_mul(if qa.dot(qb) < 0. { -qb } else { qb });
        let (q_swing, q_twist) = decompose_swing_twist_x(relative);
        let twist_to_world = qa * q_swing;
        let swing_twist_angles = [
            2.0 * atan2(q_twist.x, q_twist.w),
            2.0 * atan2(q_swing.y, q_swing.w),
            2.0 * atan2(q_swing.z, q_swing.w),
        ];
        let generic = if let Generic6Dof(mut spec) = self.kind {
            // Locked linear coordinates form a PSD block.
            let lin_cols = from_locked_linear(&mut spec[0..3], qa);
            if lin_cols != [Vec3::ZERO; 3] {
                let [x, y, z] = lin_cols;
                let mut p = Vec3::new(self.rows[0], self.rows[1], self.rows[2]);
                if !warm {
                    let [rx, ry, rz] = lin_cols.map(|n| response(a, b, ra, rb, n));
                    let mass = crate::mass::solve_spd3(SymMat3 {
                        xx: x.dot(rx),
                        xy: y.dot(rx),
                        xz: z.dot(rx),
                        yy: y.dot(ry),
                        yz: z.dot(ry),
                        zz: z.dot(rz),
                    });
                    let v = (b.velocity_at(rb) - a.velocity_at(ra)) + gap * s.bias_rate;
                    let rhs = Vec3::new(x.dot(v), y.dot(v), z.dot(v));
                    let dp = mass.mul_vec3(rhs) * (-s.mass_scale) - p * s.impulse_scale;
                    let next = (p + dp).flush_subnormal();
                    for (i, val) in [next.x, next.y, next.z].into_iter().enumerate() {
                        if lin_cols[i] != Vec3::ZERO {
                            self.rows[i] = val;
                        }
                    }
                    p = dp;
                }
                apply(a, b, ra, rb, x * p.x + y * p.y + z * p.z);
            }
            // Locked angular coordinates: hemisphere-invariant for 2 locked (hinge),
            // unit-axis 3x3 for all 3 locked (weld), or unit swing-twist axis for 1 locked.
            let locked_ang = (0..3)
                .filter(|&i| matches!(spec[i + 3], JointAxis3d::Locked))
                .count();
            if locked_ang == 3 {
                let columns = [qa.rotate(Vec3::X), qa.rotate(Vec3::Y), qa.rotate(Vec3::Z)];
                let [x, y, z] = columns;
                let mut p = Vec3::new(self.rows[3], self.rows[4], self.rows[5]);
                if !warm {
                    let [rx, ry, rz] = columns.map(|n| angular_k.mul_vec3(n));
                    let mass = crate::mass::solve_spd3(SymMat3 {
                        xx: x.dot(rx),
                        xy: y.dot(rx),
                        xz: z.dot(rx),
                        yy: y.dot(ry),
                        yz: z.dot(ry),
                        zz: z.dot(rz),
                    });
                    let v = (b.state.ang_vel - a.state.ang_vel) + qa.rotate(err) * s.bias_rate;
                    let rhs = Vec3::new(x.dot(v), y.dot(v), z.dot(v));
                    let dp = mass.mul_vec3(rhs) * (-s.mass_scale) - p * s.impulse_scale;
                    let next = (p + dp).flush_subnormal();
                    self.rows[3] = next.x;
                    self.rows[4] = next.y;
                    self.rows[5] = next.z;
                    p = dp;
                }
                torque(a, b, x * p.x + y * p.y + z * p.z);
                spec[3..6].fill(JointAxis3d::Free);
            } else if locked_ang == 2 {
                let free_i = (0..3)
                    .find(|&i| !matches!(spec[i + 3], JointAxis3d::Locked))
                    .unwrap_or(0);
                let l0 = (free_i + 1) % 3;
                let l1 = (free_i + 2) % 3;
                let (axes_2, errs_2) = hinge_perpendicular_rows(
                    hinge_frame_for_axis(qa, free_i),
                    hinge_frame_for_axis(qb, free_i),
                );
                let mut pair = [self.rows[3 + l0], self.rows[3 + l1]];
                solve_angular_pair_2x2(a, b, angular_k, axes_2, errs_2, &mut pair, warm, s);
                self.rows[3 + l0] = pair[0];
                self.rows[3 + l1] = pair[1];
                spec[3 + l0] = JointAxis3d::Free;
                spec[3 + l1] = JointAxis3d::Free;
            } else if locked_ang == 1 {
                let idx = (0..3)
                    .find(|&i| matches!(spec[i + 3], JointAxis3d::Locked))
                    .unwrap_or(0);
                let (n, scale) = coordinate_axis(qa, q_swing, basis[idx]);
                let x = swing_twist_angles[idx] * scale;
                let cache = &mut self.rows[3 + idx];
                let mut p = *cache;
                if !warm {
                    let den = n.dot(angular_k.mul_vec3(n));
                    if den > 0.0 {
                        let speed = n.dot(b.state.ang_vel - a.state.ang_vel);
                        let dp =
                            -s.mass_scale * (speed + s.bias_rate * x) / den - s.impulse_scale * p;
                        *cache = flush_subnormal_f32(p + dp);
                        p = *cache - p;
                    } else {
                        p = 0.0;
                    }
                }
                torque(a, b, n * p);
                spec[3 + idx] = JointAxis3d::Free;
            }
            spec
        } else {
            [JointAxis3d::Free; 6]
        };
        let coincident = if matches!(self.kind, Distance(..)) && gap.length() <= 1e-8 {
            Some(b.velocity_at(rb) - a.velocity_at(ra))
        } else {
            None
        };
        let mut axes = [JointAxis3d::Free; 6];
        let mut drive = None;
        let mut distance_args = None;
        match self.kind {
            Distance(min, max) => {
                let len = gap.length();
                let mut min = min;
                let n = if let Some(dv) = coincident {
                    let travel = dv.length() * h;
                    if travel >= min {
                        min = 0.;
                    }
                    if travel <= max && min == 0. {
                        self.rows[0] = 0.;
                        return;
                    }
                    if dv.length_squared() > 1e-16 {
                        dv.normalize_or_zero()
                    } else {
                        qa.rotate(Vec3::X)
                    }
                } else {
                    gap * (1. / len)
                };
                distance_args = Some((n, len, min, max));
            }
            Revolute(r) => {
                let bounds = r.limits;
                let (axes_2, errs_2) = hinge_perpendicular_rows(qa, qb);
                let mut pair = [self.rows[4], self.rows[5]];
                solve_angular_pair_2x2(a, b, angular_k, axes_2, errs_2, &mut pair, warm, s);
                self.rows[4] = pair[0];
                self.rows[5] = pair[1];
                if let Some((l, u)) = bounds {
                    axes[3] = JointAxis3d::Limited(l, u);
                }
                let effective_drive = r.drive.filter(|d| d.max_effort > 0.0).or_else(|| {
                    (r.max_friction_torque > 0.0).then_some(JointDrive3d {
                        speed: 0.0,
                        max_effort: r.max_friction_torque,
                    })
                });
                drive = effective_drive.map(|d| (true, d));
                if drive.is_none() {
                    self.rows[6] = 0.0;
                }
            }
            Prismatic(bounds, motor) => {
                axes[1..3].fill(JointAxis3d::Locked);
                if let Some((l, u)) = bounds {
                    axes[0] = JointAxis3d::Limited(l, u);
                }
                drive = motor.map(|d| (false, d));
            }
            Generic6Dof(_) => axes = generic,
            _ => return,
        }
        let mut row =
            |index: usize, n: Vec3, angular: bool, x: f32, axis: JointAxis3d, scale: f32| {
                let cache = &mut self.rows[index];
                let relative = if angular {
                    b.state.ang_vel - a.state.ang_vel
                } else {
                    b.velocity_at(rb) - a.velocity_at(ra)
                };
                let speed = n.dot(relative);
                let mut speculative = false;
                let mut unilateral = false;
                let (error, lo, hi, target) = match axis {
                    JointAxis3d::Free => return,
                    JointAxis3d::Locked => (x, -f32::MAX, f32::MAX, 0.0),
                    JointAxis3d::Motorized(d) => {
                        (0.0, -d.max_effort * h, d.max_effort * h, d.speed)
                    }
                    JointAxis3d::Limited(min, max) => {
                        if min == max {
                            (
                                if angular {
                                    wrap(x - min) * scale
                                } else {
                                    x - min
                                },
                                -f32::MAX,
                                f32::MAX,
                                0.0,
                            )
                        } else {
                            unilateral = true;
                            let (lower, upper) = limit_gaps(x, min, max, angular);
                            let (lower, upper) = (lower * scale, upper * scale);
                            if lower >= 0. && upper <= 0. {
                                if warm {
                                    *cache = 0.;
                                    return;
                                }
                                if self.limit_softness.is_some() {
                                    // Push has already moved the bodies. Relax must not undo it.
                                    *cache = 0.;
                                    return;
                                }
                                speculative = true;
                                if speed * h < -lower {
                                    (0., 0., f32::MAX, -lower / h)
                                } else if speed * h > -upper {
                                    (0., -f32::MAX, 0., -upper / h)
                                } else if *cache > 0.0 {
                                    (0., 0., f32::MAX, -lower / h)
                                } else if *cache < 0.0 {
                                    (0., -f32::MAX, 0., -upper / h)
                                } else {
                                    return;
                                }
                            } else if lower < 0. {
                                (lower, 0., f32::MAX, 0.)
                            } else {
                                (upper, -f32::MAX, 0., 0.)
                            }
                        }
                    }
                };
                // The sign of a unilateral impulse encodes its active side.
                if warm {
                    *cache = clamp_f32(*cache, lo, hi);
                }
                let mut p = *cache;
                if !warm {
                    let k = if angular {
                        angular_k.mul_vec3(n)
                    } else {
                        response(a, b, ra, rb, n)
                    };
                    let den = n.dot(k);
                    if den <= 0.0 {
                        return;
                    }
                    let c = if speculative || matches!(axis, JointAxis3d::Motorized(_)) {
                        Softness::RIGID
                    } else if unilateral {
                        self.limit_softness.unwrap_or(s)
                    } else {
                        s
                    };
                    let dp = -c.mass_scale * (speed - target + c.bias_rate * error) / den
                        - c.impulse_scale * p;
                    *cache = flush_subnormal_f32(clamp_f32(p + dp, lo, hi));
                    p = *cache - p;
                }
                if angular {
                    torque(a, b, n * p)
                } else {
                    apply(a, b, ra, rb, n * p)
                }
            };
        if let Some((n, len, min, max)) = distance_args {
            row(
                0,
                n,
                false,
                len,
                JointAxis3d::Limited(if min == 0. { -f32::MAX } else { min }, max),
                1.,
            );
            return;
        }
        for axis in &mut axes[3..] {
            if let JointAxis3d::Limited(lo, hi) = *axis {
                *axis = match normalize_angular_limits(lo, hi) {
                    AngularLimitRange3d::Free => JointAxis3d::Free,
                    AngularLimitRange3d::Locked(v) => JointAxis3d::Limited(v, v),
                    AngularLimitRange3d::Limited(l, u) => JointAxis3d::Limited(l, u),
                };
            }
        }
        // Project the servo first. The limit row gets the last word even when
        // a different row couples into this coordinate through the lever arm.
        if let Some((angular, mut d)) = drive {
            let n = if angular {
                twist_to_world.rotate(Vec3::X)
            } else {
                qa.rotate(Vec3::X)
            };
            if let JointAxis3d::Limited(l, u) = axes[if angular { 3 } else { 0 }] {
                let x = if angular {
                    swing_twist_angles[0]
                } else {
                    gap.dot(n)
                };
                let (lo, hi) = limit_gaps(x, l, u, angular);
                d.speed = clamp_f32(d.speed, min_f32(0., -lo / h), max_f32(0., -hi / h));
            }
            row(6, n, angular, 0., JointAxis3d::Motorized(d), 1.);
        }
        let last = match self.kind {
            Prismatic(..) => 0,
            Revolute(..) => 3,
            _ => 6,
        };
        for i in (0..6)
            .filter(|&i| i != last)
            .chain((last < 6).then_some(last))
        {
            let axis = axes[i];
            if matches!(axis, JointAxis3d::Free) {
                continue;
            }
            let e = basis[i % 3];
            let (n, x, scale) = if i < 3 {
                let n = qa.rotate(e);
                (n, gap.dot(n), 1.)
            } else if matches!(axis, JointAxis3d::Limited(..)) {
                let (n, scale) = if matches!(self.kind, Generic6Dof(_)) {
                    coordinate_axis(qa, q_swing, e)
                } else {
                    (twist_to_world.rotate(e), 1.)
                };
                (n, swing_twist_angles[i - 3], scale)
            } else {
                (qa.rotate(e), err.dot(e), 1.)
            };
            row(i, n, i >= 3, x, axis, scale);
        }
    }
}

#[test]
fn compliant_stop_keeps_push_after_coupled_translation() {
    let mut a = Rigid {
        rotation: Quat::IDENTITY,
        state: Default::default(),
        inv_mass: Vec3::ZERO,
        inv_i: SymMat3::ZERO,
    };
    let mut b = Rigid {
        inv_mass: Vec3::splat(1.),
        ..a
    };
    let h = 1. / 60.;
    let mut j = Joint::new(
        Default::default(),
        JointKind3d::Prismatic(Some((0., 1.)), None),
    );
    j.limit_spring = Some(LimitSpring3d::new(4., 1.));
    j.prepare(Vec3::X * 1.01, &a, &b, h);
    let paths = PathRegistry::default();
    j.solve(&mut a, &mut b, h, Phase::Push, &paths);
    assert!(b.state.lin_vel.x < 0.);
    // Another row pulls the slider inside during integration.
    b.state.lin_vel.x -= 2.;
    b.state.delta_pos = b.state.lin_vel * h;
    let before = b.state.lin_vel;
    j.solve(&mut a, &mut b, h, Phase::Relax, &paths);
    assert_eq!(b.state.lin_vel, before);
}
