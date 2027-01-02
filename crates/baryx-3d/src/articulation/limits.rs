use super::*;

const MAX_LIMIT_ITERS: usize = 256;

// A scalar row uses the first component in constraint space. A spherical
// drive or friction row uses the full three-dimensional Delassus block.
#[derive(Clone, Copy, Default)]
pub(super) struct LimitRow {
    pub(super) link: usize,
    pub(super) axis: Six,
    pub(super) target: Six,
    pub(super) compliance: f64,
    pub(super) lo: f64,
    pub(super) hi: f64,
    pub(super) lambda: Six,
    pub(super) k: [[f64; 3]; 3],
    pub(super) eig: [f64; 3],
    pub(super) inv_eig: [f64; 3],
    pub(super) q: [[f64; 3]; 3],
    pub(super) eig_valid: bool,
}
impl LimitRow {
    pub(super) fn scalar(axis: Six, lo: f64, hi: f64) -> Self {
        Self {
            axis,
            lo,
            hi,
            ..Self::default()
        }
    }
    pub(super) fn bounded(link: usize, n: usize, cap: f64) -> Self {
        Self {
            link,
            axis: if n == 1 { rates(Vec3::X) } else { ZERO },
            lo: -cap,
            hi: cap,
            ..Self::default()
        }
    }
    pub(super) fn factor_3x3(&mut self) {
        self.eig_valid = false;
        let mut a = self.k;
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += self.compliance;
        }
        // Symmetrize off-diagonals and validate finite positive diagonal entries.
        for i in 0..3 {
            if !a[i][i].is_finite() || a[i][i] <= 0.0 {
                return;
            }
            for j in (i + 1)..3 {
                if !a[i][j].is_finite() || !a[j][i].is_finite() {
                    return;
                }
                let sym = 0.5 * (a[i][j] + a[j][i]);
                a[i][j] = sym;
                a[j][i] = sym;
            }
        }
        // Check equilibrated positive-definiteness (matching SpatialMat6::inverse(3)).
        let s0 = 1.0 / sqrt_f64(a[0][0]);
        let s1 = 1.0 / sqrt_f64(a[1][1]);
        let s2 = 1.0 / sqrt_f64(a[2][2]);
        let e01 = a[0][1] * s0 * s1;
        let e02 = a[0][2] * s0 * s2;
        let e12 = a[1][2] * s1 * s2;
        let min_tol = 64.0 * f64::EPSILON;
        if 1.0 - e01 * e01 <= min_tol || 1.0 - e02 * e02 <= min_tol || 1.0 - e12 * e12 <= min_tol {
            return;
        }
        let eq_det = 1.0 + 2.0 * e01 * e02 * e12 - e01 * e01 - e02 * e02 - e12 * e12;
        if !eq_det.is_finite() || eq_det <= min_tol {
            return;
        }
        // 3x3 symmetric Jacobi eigendecomposition: A = Q * diag(eig) * Q^T.
        let mut q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        for _ in 0..16 {
            let mut rotated = false;
            for (p, r) in PAIRS {
                let apr = a[p][r];
                let scale = sqrt_f64(abs_f64(a[p][p] * a[r][r]));
                if abs_f64(apr) <= 1e-15 * scale {
                    continue;
                }
                rotated = true;
                let tau = (a[r][r] - a[p][p]) / (2.0 * apr);
                let t = if abs_f64(tau) > 1e100 {
                    0.5 / tau
                } else if tau >= 0.0 {
                    1.0 / (tau + sqrt_f64(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
                };
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = t * c;
                let app = a[p][p];
                let arr = a[r][r];
                a[p][p] = app - t * apr;
                a[r][r] = arr + t * apr;
                a[p][r] = 0.0;
                a[r][p] = 0.0;
                let k = 3 - p - r;
                let apk = a[p][k];
                let ark = a[r][k];
                a[p][k] = c * apk - s * ark;
                a[k][p] = a[p][k];
                a[r][k] = s * apk + c * ark;
                a[k][r] = a[r][k];
                for row in &mut q {
                    let qp = row[p];
                    let qr = row[r];
                    row[p] = c * qp - s * qr;
                    row[r] = s * qp + c * qr;
                }
            }
            if !rotated {
                break;
            }
        }
        let eig = [a[0][0], a[1][1], a[2][2]];
        if !eig.iter().all(|&v| v.is_finite() && v > 0.0) {
            return;
        }
        let inv_eig = [1.0 / eig[0], 1.0 / eig[1], 1.0 / eig[2]];
        if !inv_eig.iter().all(|&v| v.is_finite()) {
            return;
        }
        self.eig = eig;
        self.inv_eig = inv_eig;
        self.q = q;
        self.eig_valid = true;
    }
    pub(super) fn update(&mut self, velocity: Six) -> Checked<(Six, f64)> {
        if self.axis != ZERO {
            let k = self.k[0][0] + self.compliance;
            if !k.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if k <= 0. {
                return Ok((ZERO, 0.));
            }
            let error =
                self.target[0] - dot(velocity, self.axis) - self.compliance * self.lambda[0];
            let new = min_f64(self.hi, max_f64(self.lo, self.lambda[0] + error / k));
            let delta = new - self.lambda[0];
            self.lambda[0] = new;
            return Ok((self.axis.map(|x| x * delta), abs_f64(delta) * k));
        }
        if !self.eig_valid {
            return Ok((ZERO, 0.));
        }
        // The constrained minimizer solves (K + (compliance + mu) I) lambda = b.
        // In the eigenbasis of M = K + compliance I = Q diag(eig) Q^T, y_i = c_i / (eig_i + mu).
        let lam = [self.lambda[0], self.lambda[1], self.lambda[2]];
        let mut rhs = [0.0; 3];
        for i in 0..3 {
            let k_lam = self.k[i][0] * lam[0] + self.k[i][1] * lam[1] + self.k[i][2] * lam[2];
            rhs[i] = k_lam + self.target[i] - velocity[i];
        }
        let q = &self.q;
        let c_eig = [
            q[0][0] * rhs[0] + q[1][0] * rhs[1] + q[2][0] * rhs[2],
            q[0][1] * rhs[0] + q[1][1] * rhs[1] + q[2][1] * rhs[2],
            q[0][2] * rhs[0] + q[1][2] * rhs[1] + q[2][2] * rhs[2],
        ];
        let mut y = [
            c_eig[0] * self.inv_eig[0],
            c_eig[1] * self.inv_eig[1],
            c_eig[2] * self.inv_eig[2],
        ];
        let cap = self.hi;
        let norm_sq = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
        if norm_sq > cap * cap {
            if cap <= 0.0 {
                y = [0.0; 3];
            } else {
                // Solve phi(mu) = 1 / ||y(mu)|| - 1 / cap = 0 (strictly increasing, concave
                // on [0, inf)) via safeguarded More-Sorensen Newton iterations.
                let r_c = sqrt_f64(c_eig[0] * c_eig[0] + c_eig[1] * c_eig[1] + c_eig[2] * c_eig[2]);
                let l_min = min_f64(self.eig[0], min_f64(self.eig[1], self.eig[2]));
                let l_max = max_f64(self.eig[0], max_f64(self.eig[1], self.eig[2]));
                let mut lo = max_f64(0.0, r_c / cap - l_max);
                let mut hi = max_f64(lo, r_c / cap - l_min);
                let mut mu = lo;
                for _ in 0..24 {
                    let mut s2 = 0.0;
                    let mut s3 = 0.0;
                    for i in 0..3 {
                        let d = self.eig[i] + mu;
                        let yi = c_eig[i] / d;
                        y[i] = yi;
                        let yi2 = yi * yi;
                        s2 += yi2;
                        s3 += yi2 / d;
                    }
                    let r = sqrt_f64(s2);
                    if abs_f64(r - cap) <= 1e-14 * cap || hi - lo <= 1e-15 * max_f64(1.0, hi) {
                        break;
                    }
                    if r > cap {
                        lo = mu;
                    } else {
                        hi = mu;
                    }
                    let step = if s3 > 0.0 {
                        (s2 / s3) * ((r - cap) / cap)
                    } else {
                        0.0
                    };
                    let cand = mu + step;
                    mu = if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    };
                }
                for i in 0..3 {
                    y[i] = c_eig[i] / (self.eig[i] + mu);
                }
            }
        }
        let next3 = [
            q[0][0] * y[0] + q[0][1] * y[1] + q[0][2] * y[2],
            q[1][0] * y[0] + q[1][1] * y[1] + q[1][2] * y[2],
            q[2][0] * y[0] + q[2][1] * y[1] + q[2][2] * y[2],
        ];
        let delta3 = [next3[0] - lam[0], next3[1] - lam[1], next3[2] - lam[2]];
        self.lambda = [next3[0], next3[1], next3[2], 0.0, 0.0, 0.0];
        let mut change_sq = 0.0;
        for i in 0..3 {
            let ci = self.k[i][0] * delta3[0]
                + self.k[i][1] * delta3[1]
                + self.k[i][2] * delta3[2]
                + self.compliance * delta3[i];
            change_sq += ci * ci;
        }
        let delta = [delta3[0], delta3[1], delta3[2], 0.0, 0.0, 0.0];
        Ok((delta, sqrt_f64(change_sq)))
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Work {
    pub(super) ia: SpatialMat6,
    pub(super) p: Six,
    pub(super) c: Six,
    pub(super) ut: SpatialMat6,
    pub(super) inv: SpatialMat6,
    pub(super) u: Six,
    pub(super) u_scale: f64,
    pub(super) a: Six,
    pub(super) qdd: Six,
    pub(super) passive_tau: Six,
    pub(super) passive_gamma: f64,
    pub(super) stops: [Vec3; 3],
}
pub(super) fn rates(axis: Vec3) -> Six {
    [axis.x as f64, axis.y as f64, axis.z as f64, 0., 0., 0.]
}
pub(super) fn stop_normals(joint: ArticulationJoint, q: JointState) -> [Vec3; 3] {
    let mut candidates = [Vec3::ZERO; 3];
    let (range, pos, axis) = match joint {
        Fixed => return candidates,
        Revolute { limits, .. } | Prismatic { limits, .. } => (limits, q.position, Vec3::X),
        Spherical {
            swing_limit,
            twist_limit,
            ..
        } => {
            let (swing, raw) = swing_twist_parts(q.orientation);
            if swing_limit.is_some_and(|lim| lim > 0. && swing.length() >= lim - 1e-6) {
                candidates[1] = q.orientation.inv_rotate(swing.normalize_or_zero());
            }
            (
                twist_limit,
                bounded_twist(raw, twist_limit),
                safe_twist_axis(q.orientation).unwrap_or(Vec3::ZERO),
            )
        }
    };
    if let Some((lo, hi)) = range
        && lo < hi
    {
        if pos <= lo + 1e-6 {
            candidates[0] = -axis;
        } else if pos >= hi - 1e-6 {
            candidates[0] = axis;
        }
    }
    candidates
}
pub(super) fn locks(joint: ArticulationJoint, q: JointState) -> [Vec3; 3] {
    let mut axes = [Vec3::ZERO; 3];
    match joint {
        Revolute { limits, .. } | Prismatic { limits, .. }
            if limits.is_some_and(|(a, b)| a == b) =>
        {
            axes[0] = Vec3::X
        }
        Spherical {
            swing_limit,
            twist_limit,
            ..
        } => {
            if swing_limit == Some(0.) {
                axes[1] = Vec3::Y;
                axes[2] = Vec3::Z;
            }
            if twist_limit.is_some_and(|(a, b)| a == b) {
                axes[0] = safe_twist_axis(q.orientation).unwrap_or(Vec3::ZERO);
            }
        }
        _ => {}
    }
    axes
}
pub(super) fn restrict(inv: &mut SpatialMat6, n: usize, axes: [Vec3; 3]) {
    for axis in axes {
        if axis == Vec3::ZERO {
            continue;
        }
        if n == 1 {
            *inv = SpatialMat6::default();
            break;
        }
        let dir = rates(axis);
        let col = inv.mul(dir);
        let k = dot(dir, col);
        if k > 0. {
            for (row, x) in inv.0.iter_mut().zip(col) {
                add_scaled(row, col, -x / k);
            }
        }
    }
}
impl Work {
    // Implicit armature and viscous damping in the free ABA solve.
    pub(super) fn passive(&mut self, link: &Link, q: JointState, h: f32) {
        self.passive_gamma = link.armature as f64;
        if link.damping > 0. && h > 0. {
            let damp = link.damping as f64;
            for (i, axis) in AXES.into_iter().enumerate().take(link.n.min(3)) {
                self.passive_tau[i] = -(q.velocity.dot(axis) as f64) * damp;
            }
            self.passive_gamma += h as f64 * damp;
        }
    }
    pub(super) fn soft_limit(
        &mut self,
        joint: ArticulationJoint,
        q: JointState,
        h: f32,
        soft: ArticulationSoftLimit,
        soft_twist_branch: Option<f32>,
    ) -> [Option<LimitRow>; 3] {
        let mut rows = [None; 3];
        let k = soft.stiffness as f64;
        let h = h as f64;
        let damp = h * k + soft.damping as f64;
        let mut push = |i: usize, axis: Six, gap: f64| {
            // Outward speed is bounded by free travel up to impact. Inside
            // the stop, backward Euler gives lambda = h(k gap - damp v').
            let mut row = LimitRow::scalar(axis, -f64::INFINITY, 0.);
            row.compliance = 1. / (h * damp);
            let spring = k * min_f64(0., gap);
            add_scaled(&mut self.passive_tau, axis, spring);
            row.target[0] = max_f64(0., gap) / h + spring / damp;
            rows[i] = Some(row);
        };
        match joint {
            Revolute {
                limits: Some((lo, hi)),
                ..
            }
            | Prismatic {
                limits: Some((lo, hi)),
                ..
            } if lo < hi => {
                push(0, rates(-Vec3::X), q.position as f64 - lo as f64);
                push(1, rates(Vec3::X), hi as f64 - q.position as f64);
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                let (swing, raw) = swing_twist_parts(q.orientation);
                if let Some((lo, hi)) = twist_limit
                    && lo < hi
                    && let Some([x, y, z]) = safe_twist_gradient(q.orientation)
                {
                    let twist = soft_twist_branch.unwrap_or(raw) as f64;
                    push(0, [-x, -y, -z, 0., 0., 0.], twist - lo as f64);
                    push(1, [x, y, z, 0., 0., 0.], hi as f64 - twist);
                }
                if let Some(limit) = swing_limit
                    && limit > 0.
                {
                    let axis = if swing.length() > 1e-7 {
                        q.orientation.inv_rotate(swing.normalize_or_zero())
                    } else {
                        Vec3::new(0., q.velocity.y, q.velocity.z).normalize_or_zero()
                    };
                    if axis != Vec3::ZERO {
                        push(2, rates(axis), limit as f64 - swing.length() as f64);
                    }
                }
            }
            _ => {}
        }
        rows
    }
    pub(super) fn motor(
        link: &Link,
        drive: Option<Drive>,
        index: usize,
        q: JointState,
        h: f32,
        soft_twist_branch: Option<f32>,
    ) -> Checked<Option<LimitRow>> {
        let joint = link.joint;
        let Some(d) = drive else {
            return Ok(None);
        };
        let damp = d.damping as f64 + h as f64 * d.stiffness as f64;
        if d.max_force == 0. || damp == 0. {
            return Ok(None);
        }
        let (error, target) = if let Spherical { twist_limit, .. } = joint {
            let goal = match d.target_orientation {
                Some(ori) => ori,
                None => exp(d.target_pos)?,
            };
            let error = if let Some((lo, hi)) = twist_limit
                && hi - lo < 2. * PI - 1e-5
                && let Some(axis) = safe_twist_axis(q.orientation)
            {
                let from = soft_twist_branch.unwrap_or_else(|| swing_twist_parts(q.orientation).1);
                let from = bounded_twist(from, twist_limit);
                let to = bounded_twist(swing_twist_parts(goal).1, twist_limit);
                let delta = clamp_f32(to, lo, hi) - from;
                // Follow the admissible interval across a wide cone. Compare
                // swings at equal twist, then add the unwrapped child-X turn.
                let aligned = goal * Quat::from_axis_angle(Vec3::X, from - to);
                let swing = log(q.orientation.inv_mul(aligned));
                swing - axis * axis.dot(swing) + Vec3::X * delta
            } else {
                log(q.orientation.inv_mul(goal))
            };
            // Locked directions must not consume the shared motor torque budget.
            let mut error = error;
            let mut target = q.orientation.inv_rotate(d.target_vel);
            for axis in locks(joint, q) {
                if axis != Vec3::ZERO {
                    error -= axis * axis.dot(error);
                    target -= axis * axis.dot(target);
                }
            }
            (error, target)
        } else {
            (
                Vec3::X * (d.target_pos.x - q.position),
                Vec3::X * d.target_vel.x,
            )
        };
        let mut row = LimitRow::bounded(index, link.n, h as f64 * d.max_force as f64);
        row.compliance = 1. / (h as f64 * damp);
        add_scaled(&mut row.target, rates(error), d.stiffness as f64 / damp);
        add_scaled(&mut row.target, rates(target), d.damping as f64 / damp);
        Ok(Some(row))
    }
    pub(super) fn factor(&mut self, link: &Link) -> Checked<()> {
        let gamma = self.passive_gamma;
        if link.n == 0 {
            self.inv = SpatialMat6::default();
            return Ok(());
        }
        if link.n == 1 {
            let s = link.st.0[0];
            let (ut0, sp, d00) = match link.joint {
                Revolute { .. } => {
                    let ut0 = self.ia.mul_angular([s[0], s[1], s[2]]);
                    let sp = s[0] * self.p[0] + s[1] * self.p[1] + s[2] * self.p[2];
                    let d00 = ut0[0] * s[0] + ut0[1] * s[1] + ut0[2] * s[2] + gamma;
                    (ut0, sp, d00)
                }
                Prismatic { .. } => {
                    let ut0 = self.ia.mul_linear([s[3], s[4], s[5]]);
                    let sp = s[3] * self.p[3] + s[4] * self.p[4] + s[5] * self.p[5];
                    let d00 = ut0[3] * s[3] + ut0[4] * s[4] + ut0[5] * s[5] + gamma;
                    (ut0, sp, d00)
                }
                _ => {
                    let ut0 = self.ia.mul(s);
                    let sp = dot(s, self.p);
                    let d00 = dot(ut0, s) + gamma;
                    (ut0, sp, d00)
                }
            };
            self.ut.0[0] = ut0;
            self.u[0] = self.passive_tau[0] - sp;
            // Match equilibrated SpatialMat6::inverse(1): reject non-finite, non-positive,
            // and subnormal pivots. Normal positive f64 has exact power-of-2 equilibration,
            // so 1.0 / d00 is bit-identical to inverse(1).
            if !d00.is_finite() || d00 < f64::MIN_POSITIVE {
                return Err(INVALID);
            }
            let inv00 = if self.stops != [Vec3::ZERO; 3] {
                0.0
            } else {
                let inv = 1.0 / d00;
                if !inv.is_finite() {
                    return Err(INVALID);
                }
                inv
            };
            self.inv.0[0][0] = inv00;
            return Ok(());
        }
        let mut d = SpatialMat6::default();
        for i in 0..link.n {
            let s = link.st.0[i];
            self.ut.0[i] = self.ia.mul(s);
            self.u[i] = self.passive_tau[i] - dot(s, self.p);
            for j in 0..link.n {
                d.0[i][j] = dot(self.ut.0[i], link.st.0[j]);
            }
            d.0[i][i] += gamma;
        }
        self.inv = d.inverse(link.n)?;
        // Restrict D^-1 to the tangent space of the active stops before
        // propagating child inertia. Swing and twist need not be principal axes.
        restrict(&mut self.inv, link.n, self.stops);
        Ok(())
    }
    // Outward normals. A negative multiplier indicates a stop pulling the
    // joint toward the boundary, which violates complementarity.
    pub(super) fn update_stops(
        &mut self,
        joint: ArticulationJoint,
        q: JointState,
        soft: bool,
    ) -> bool {
        if soft {
            return false;
        }
        let candidates = stop_normals(joint, q);
        let qdd_tol = 64. * f64::EPSILON * sqrt_f64(dot(self.qdd, self.qdd));
        let u_tol = 64. * f64::EPSILON * max_f64(sqrt_f64(dot(self.u, self.u)), self.u_scale);
        for (i, axis) in candidates.into_iter().enumerate() {
            if axis == Vec3::ZERO || q.velocity.dot(axis) < 0. {
                continue;
            }
            if self.stops[i] == Vec3::ZERO {
                if dot(self.qdd, rates(axis)) > qdd_tol {
                    self.stops[i] = axis;
                    return true;
                }
            } else if dot(self.u, rates(axis)) < -u_tol {
                self.stops[i] = Vec3::ZERO;
                return true;
            }
        }
        false
    }
    pub(super) fn propagate(&self, n: usize, x: &SpatialMat6, parent: &mut Work) {
        // Ia = IA - U D^-1 Uᵀ, pa = pA + Ia c + U D^-1 u.
        let mut reduced = self.ia;
        let mut pa = self.p;
        if n == 1 {
            let inv00 = self.inv.0[0][0];
            if inv00 != 0.0 {
                let ut0 = self.ut.0[0];
                let column = ut0.map(|v| v * inv00);
                for r in 0..6 {
                    let wr = column[r];
                    reduced.0[r][r] -= wr * ut0[r];
                    for c in (r + 1)..6 {
                        let val = reduced.0[r][c] - wr * ut0[c];
                        reduced.0[r][c] = val;
                        reduced.0[c][r] = val;
                    }
                }
                add_scaled(&mut pa, column, self.u[0]);
            }
        } else {
            for i in 0..n {
                let column = self.ut.transpose_mul(self.inv.0[i]);
                for (row, w) in reduced.0.iter_mut().zip(column) {
                    add_scaled(row, self.ut.0[i], -w);
                }
                add_scaled(&mut pa, column, self.u[i]);
            }
        }
        if self.c != ZERO {
            add_scaled(&mut pa, reduced.mul(self.c), 1.);
        }
        parent.ia.accumulate(x, &reduced);
        add_scaled(&mut parent.p, x.transpose_mul_plucker(pa), 1.);
    }
    pub(super) fn recover(&mut self, link: &Link, mut a: Six) -> Checked<()> {
        add_scaled(&mut a, self.c, 1.);
        if link.n == 0 {
            self.qdd = ZERO;
            self.a = a;
            if !a.iter().all(|x| x.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            return Ok(());
        }
        if link.n == 1 {
            let ut0 = self.ut.0[0];
            let s0 = link.st.0[0];
            let rhs0 = self.u[0] - dot(ut0, a);
            let qdd0 = self.inv.0[0][0] * rhs0;
            self.qdd = [qdd0, 0., 0., 0., 0., 0.];
            if self.stops != [Vec3::ZERO; 3] {
                self.u_scale = abs_f64(rhs0);
                self.u = [
                    rhs0 - dot(ut0, s0) * qdd0 - self.passive_gamma * qdd0,
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                ];
            }
            add_scaled(&mut a, s0, qdd0);
            self.a = a;
            if !a.iter().all(|x| x.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            return Ok(());
        }
        let mut rhs = ZERO;
        for r in 0..link.n {
            rhs[r] = self.u[r] - dot(self.ut.0[r], a);
        }
        self.qdd = self.inv.mul(rhs);
        // Save D qdd residual and rhs scale for the impulse active set only when stops are active.
        if self.stops != [Vec3::ZERO; 3] {
            self.u_scale = sqrt_f64(dot(rhs, rhs));
            self.u = rhs;
            let st_qdd = link.st.transpose_mul(self.qdd);
            for r in 0..link.n {
                self.u[r] -= dot(self.ut.0[r], st_qdd) + self.passive_gamma * self.qdd[r];
            }
        }
        add_scaled(&mut a, link.st.transpose_mul(self.qdd), 1.);
        self.a = a;
        if !a.iter().all(|x| x.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        Ok(())
    }
}

impl ArticulationTree {
    // Generate constraints on the free velocity, including all external
    // loads. Retain accumulated impulses across the world's push phase.
    pub(super) fn build_rows(&mut self, h: f32) -> Checked<()> {
        self.limit_rows.clear();
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let q = self.next[i].joint;
            let locked = locks(link.joint, q);
            if link.n == 0 || locked.iter().filter(|&&x| x != Vec3::ZERO).count() == link.n {
                continue;
            }
            let rows = &mut self.limit_rows;
            let soft = self.soft_limits[i];
            if h > 0. {
                if let Some(row) =
                    Work::motor(link, self.drives[i], i, q, h, self.soft_twist_branch[i])?
                {
                    rows.push(row);
                }
                if link.friction > 0. {
                    rows.push(LimitRow::bounded(
                        i,
                        link.n,
                        h as f64 * link.friction as f64,
                    ));
                }
                if soft.is_soft() {
                    for mut row in Work::default()
                        .soft_limit(link.joint, q, h, soft, self.soft_twist_branch[i])
                        .into_iter()
                        .flatten()
                    {
                        row.link = i;
                        rows.push(row);
                    }
                }
            }
            if soft.is_soft() {
                continue;
            }
            for axis in stop_normals(link.joint, q) {
                if axis != Vec3::ZERO {
                    let mut row = LimitRow::scalar(rates(axis), -f64::INFINITY, 0.);
                    row.link = i;
                    rows.push(row);
                }
            }
        }
        Ok(())
    }
    pub(super) fn row_response(&mut self, link: usize, impulse: Six) -> Checked<()> {
        for w in &mut self.work {
            w.p = ZERO;
            w.passive_tau = ZERO;
        }
        self.work[link].passive_tau = impulse;
        Self::solve_rhs_cached(&self.links, &self.next, &self.ab_cache, &mut self.work)
    }
    pub(super) fn resolve_limits(&mut self, h: f32, resume: bool) -> Checked<bool> {
        // Reproject moving twist locks onto their new tangent before FK.
        let mut any_lock = false;
        for (i, l) in self.links.iter().enumerate().skip(1) {
            let locked = locks(l.joint, self.next[i].joint);
            if locked != [Vec3::ZERO; 3] {
                any_lock = true;
                let q = &mut self.next[i].joint;
                for axis in locked {
                    if axis != Vec3::ZERO {
                        q.velocity = vector(q.velocity - axis * q.velocity.dot(axis))?;
                    }
                }
            }
            if any_lock {
                let parent = self.next[l.parent].v;
                self.next[i].refresh_velocity(l, parent)?;
            }
        }
        if !resume {
            self.build_rows(h)?;
        }
        if self.limit_rows.is_empty() {
            return Ok(false);
        }
        if !resume {
            Self::build_ab_cache_for(&self.links, &self.next, &mut self.ab_cache)?;
            let n = self.links.len();
            self.limit_scratch.active_links.clear();
            self.limit_scratch.col_base.resize(n, usize::MAX);
            self.limit_scratch.col_base.fill(usize::MAX);
            self.limit_scratch.link_slot.resize(n, usize::MAX);
            self.limit_scratch.link_slot.fill(usize::MAX);
            for row in &self.limit_rows {
                if self.limit_scratch.link_slot[row.link] == usize::MAX {
                    let slot = self.limit_scratch.active_links.len();
                    self.limit_scratch.link_slot[row.link] = slot;
                    self.limit_scratch.active_links.push(row.link);
                }
            }
            let mut total_cols = 0usize;
            for &link in &self.limit_scratch.active_links {
                self.limit_scratch.col_base[link] = total_cols;
                total_cols += self.links[link].n;
            }
            let active_count = self.limit_scratch.active_links.len();
            self.limit_scratch
                .basis
                .resize(total_cols * active_count, [0.0; 3]);
            for a_idx in 0..active_count {
                let link = self.limit_scratch.active_links[a_idx];
                let base = self.limit_scratch.col_base[link];
                let dof = self.links[link].n;
                for (j, &axis) in AXES.iter().enumerate().take(dof) {
                    self.row_response(link, rates(axis))?;
                    let col_start = (base + j) * active_count;
                    for (other_slot, &other_link) in
                        self.limit_scratch.active_links.iter().enumerate()
                    {
                        let q = self.work[other_link].qdd;
                        self.limit_scratch.basis[col_start + other_slot] = [q[0], q[1], q[2]];
                    }
                }
            }
            for idx in 0..self.limit_rows.len() {
                let row = self.limit_rows[idx];
                let link = row.link;
                let base = self.limit_scratch.col_base[link];
                let slot = self.limit_scratch.link_slot[link];
                let dof = self.links[link].n;
                if row.axis != ZERO {
                    let mut resp = [0.0; 3];
                    for j in 0..dof {
                        let aj = row.axis[j];
                        if aj != 0.0 {
                            let q = self.limit_scratch.basis[(base + j) * active_count + slot];
                            resp[0] += q[0] * aj;
                            resp[1] += q[1] * aj;
                            resp[2] += q[2] * aj;
                        }
                    }
                    self.limit_rows[idx].k[0][0] =
                        row.axis[0] * resp[0] + row.axis[1] * resp[1] + row.axis[2] * resp[2];
                } else {
                    for (j, axis) in AXES.into_iter().enumerate() {
                        let mut col = self.limit_scratch.basis[(base + j) * active_count + slot];
                        // Complete the null space of locked directions. The
                        // added block never acts on a feasible friction rate.
                        if row.compliance == 0. {
                            for n_axis in locks(self.links[link].joint, self.next[link].joint) {
                                let d = axis.dot(n_axis) as f64;
                                col[0] += n_axis.x as f64 * d;
                                col[1] += n_axis.y as f64 * d;
                                col[2] += n_axis.z as f64 * d;
                            }
                        }
                        self.limit_rows[idx].k[j] = col;
                    }
                    self.limit_rows[idx].factor_3x3();
                }
            }
        }
        self.work[0].c = self.next[0].v.wide();
        for i in 1..self.links.len() {
            self.work[i].c = rates(self.next[i].joint.velocity);
        }
        self.limit_scratch
            .acc_tau
            .resize(self.links.len(), [0.0; 3]);
        self.limit_scratch.acc_tau.fill([0.0; 3]);
        let active_count = self.limit_scratch.active_links.len();
        let mut any_impulse = false;
        let mut best_error = f64::INFINITY;
        for iter in 0..MAX_LIMIT_ITERS {
            let mut residual = 0.;
            for idx in 0..self.limit_rows.len() {
                let row = &mut self.limit_rows[idx];
                let link = row.link;
                let velocity = self.work[link].c;
                let scale = if row.axis != ZERO {
                    max_f64(abs_f64(row.target[0]), abs_f64(dot(velocity, row.axis)))
                } else {
                    sqrt_f64(max_f64(
                        dot(row.target, row.target),
                        dot(velocity, velocity),
                    ))
                };
                let (delta, error) = row.update(velocity)?;
                if !error.is_finite() || !delta.iter().all(|x| x.is_finite()) {
                    return Err(PhysicsError::NonFinite);
                }
                residual = max_f64(residual, error / max_f64(1., scale));
                if delta == ZERO {
                    continue;
                }
                any_impulse = true;
                let acc = &mut self.limit_scratch.acc_tau[link];
                acc[0] += delta[0];
                acc[1] += delta[1];
                acc[2] += delta[2];
                let base = self.limit_scratch.col_base[link];
                let dof = self.links[link].n;
                for j in 0..dof {
                    let dj = delta[j];
                    if dj == 0.0 {
                        continue;
                    }
                    let col = &self.limit_scratch.basis
                        [(base + j) * active_count..(base + j + 1) * active_count];
                    for (other_slot, &other_link) in
                        self.limit_scratch.active_links.iter().enumerate()
                    {
                        let q = col[other_slot];
                        let c = &mut self.work[other_link].c;
                        c[0] += q[0] * dj;
                        c[1] += q[1] * dj;
                        c[2] += q[2] * dj;
                    }
                }
            }
            if residual <= 1e-9 {
                break;
            }
            // Each sweep projects its accumulated impulses onto the row bounds.
            // Keep the feasible sweep with the smallest relative update if capped.
            if residual < best_error {
                best_error = residual;
                self.limit_scratch
                    .best_tau
                    .copy_from_slice(&self.limit_scratch.acc_tau);
                self.limit_scratch.best_lambda.clear();
                self.limit_scratch
                    .best_lambda
                    .extend(self.limit_rows.iter().map(|row| row.lambda));
            }
            if iter + 1 == MAX_LIMIT_ITERS {
                self.limit_scratch
                    .acc_tau
                    .copy_from_slice(&self.limit_scratch.best_tau);
                for (row, &lambda) in self
                    .limit_rows
                    .iter_mut()
                    .zip(&self.limit_scratch.best_lambda)
                {
                    row.lambda = lambda;
                }
            }
        }
        if any_impulse {
            for (i, w) in self.work.iter_mut().enumerate() {
                w.p = ZERO;
                w.passive_tau = if i > 0 {
                    let t = self.limit_scratch.acc_tau[i];
                    [t[0], t[1], t[2], 0., 0., 0.]
                } else {
                    ZERO
                };
            }
            Self::solve_rhs_cached(&self.links, &self.next, &self.ab_cache, &mut self.work)?;
            let qdd0 = self.work[0].qdd;
            self.work[0].c = self.next[0].v.wide();
            add_scaled(&mut self.work[0].c, qdd0, 1.);
            for i in 1..self.links.len() {
                let qdd = self.work[i].qdd;
                self.work[i].c = rates(self.next[i].joint.velocity);
                add_scaled(&mut self.work[i].c, qdd, 1.);
            }
        }
        self.next[0].v = narrow(self.work[0].c)?;
        for i in 1..self.links.len() {
            self.next[i].joint.velocity = narrow(self.work[i].c)?.angular;
        }
        for row in &self.limit_rows {
            if row.compliance == 0. && row.axis != ZERO && row.lambda[0] != 0. {
                let axis = narrow(row.axis)?.angular;
                let v = &mut self.next[row.link].joint.velocity;
                if abs_f32(v.dot(axis)) < 1e-6 {
                    *v = vector(*v - axis * v.dot(axis))?;
                }
            }
        }
        for (i, l) in self.links.iter().enumerate().skip(1) {
            let parent = self.next[l.parent].v;
            self.next[i].refresh_velocity(l, parent)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod secular_tests {
    use super::*;

    #[test]
    fn eigen_secular_matches_direct_inverse_bisection_on_tilted_spd_matrices() {
        // Anisotropic tilted 3x3 SPD matrices across varied condition numbers and caps.
        let cases = [
            (
                [[2.5, 0.7, -0.4], [0.7, 1.3, 0.5], [-0.4, 0.5, 3.8]],
                0.0,
                [4.2, -3.1, 2.7],
                0.8,
            ),
            (
                [[10.0, 2.5, -1.5], [2.5, 0.9, 0.3], [-1.5, 0.3, 4.0]],
                0.05,
                [-12.0, 5.0, 9.0],
                1.5,
            ),
            (
                [[1.0, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1.0]],
                0.0,
                [0.2, 0.01, -0.3],
                10.0,
            ),
        ];
        for (k, compliance, target3, cap) in cases {
            let mut row = LimitRow::bounded(1, 3, cap);
            row.k = k;
            row.compliance = compliance;
            row.target = [target3[0], target3[1], target3[2], 0.0, 0.0, 0.0];
            row.factor_3x3();
            assert!(row.eig_valid);
            let vel = [0.5, -0.2, 0.1, 0.0, 0.0, 0.0];
            let (delta, err) = row.update(vel).unwrap();

            // Reference: direct SpatialMat6::inverse(3) + 60-step bisection.
            let mut km = SpatialMat6::default();
            for i in 0..3 {
                km.0[i][..3].copy_from_slice(&k[i]);
                km.0[i][i] += compliance;
            }
            let rhs = [
                target3[0] - vel[0],
                target3[1] - vel[1],
                target3[2] - vel[2],
                0.0,
                0.0,
                0.0,
            ];
            let solve_ref = |shift: f64| -> Six {
                let mut d = km;
                for (i, r) in d.0.iter_mut().enumerate().take(3) {
                    r[i] += shift;
                }
                d.inverse(3).unwrap().mul(rhs)
            };
            let mut expected = solve_ref(0.0);
            if dot(expected, expected) > cap * cap {
                let mut lo = 0.0;
                let mut hi = sqrt_f64(dot(rhs, rhs)) / cap;
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    let x = solve_ref(mid);
                    if dot(x, x) > cap * cap {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                expected = solve_ref(hi);
            }
            for i in 0..3 {
                assert!(
                    abs_f64(delta[i] - expected[i]) < 1e-11,
                    "lane {i} mismatch: got {} expected {}",
                    delta[i],
                    expected[i]
                );
            }
            let ref_change = km.mul(expected);
            let ref_err = sqrt_f64(dot(ref_change, ref_change));
            assert!(abs_f64(err - ref_err) < 1e-10);
        }

        // Singular / rank-deficient 3x3 matrix must be rejected cleanly.
        let mut singular = LimitRow::bounded(1, 3, 1.0);
        singular.k = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        singular.factor_3x3();
        assert!(!singular.eig_valid);
        assert_eq!(singular.update(ZERO), Ok((ZERO, 0.)));
    }

    #[test]
    fn update_stops_ignores_roundoff_tangent_qdd_and_zero_reaction_noise() {
        let joint = ArticulationJoint::Revolute {
            axis: Vec3::X,
            limits: Some((-0.5, 0.5)),
            drive: None,
        };
        let q = JointState {
            position: 0.5,
            velocity: Vec3::ZERO,
            orientation: Quat::IDENTITY,
        };
        // Roundoff-level positive qdd along the stop normal must not activate the stop.
        let mut w = Work {
            qdd: [3e-16, 0.0, -0.15, 0.0, 0.0, 0.0],
            ..Work::default()
        };
        assert!(!w.update_stops(joint, q, false));
        assert_eq!(w.stops[0], Vec3::ZERO);

        // Once active, cancellation-noise residual u ~ -1e-18 against O(1e-3) rhs must not drop.
        w.stops[0] = Vec3::X;
        w.u = [-1.1e-18, -1.9e-18, -5.5e-17, 0.0, 0.0, 0.0];
        w.u_scale = 1.06e-3;
        assert!(!w.update_stops(joint, q, false));
        assert_eq!(w.stops[0], Vec3::X);

        // Genuine pulling reaction must still drop immediately.
        w.u[0] = -1e-6;
        assert!(w.update_stops(joint, q, false));
        assert_eq!(w.stops[0], Vec3::ZERO);
    }
}
