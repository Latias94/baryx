use super::*;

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
    pub(super) fn update(&mut self, velocity: Six) -> Checked<(Six, f64)> {
        if self.axis != ZERO {
            let k = self.k[0][0] + self.compliance;
            if k <= 0. || !k.is_finite() {
                return Err(INVALID);
            }
            let error =
                self.target[0] - dot(velocity, self.axis) - self.compliance * self.lambda[0];
            let new = min_f64(self.hi, max_f64(self.lo, self.lambda[0] + error / k));
            let delta = new - self.lambda[0];
            self.lambda[0] = new;
            return Ok((self.axis.map(|x| x * delta), abs_f64(delta) * k));
        }
        // The constrained minimizer solves (K + mu I) lambda = b. The
        // norm decreases monotonically in mu, even for a tilted inertia.
        let mut k = SpatialMat6::default();
        for i in 0..3 {
            k.0[i][..3].copy_from_slice(&self.k[i]);
        }
        let mut rhs = k.mul(self.lambda);
        add_scaled(&mut rhs, self.target, 1.);
        add_scaled(&mut rhs, velocity, -1.);
        for (i, row) in k.0.iter_mut().enumerate().take(3) {
            row[i] += self.compliance;
        }
        let solve = |shift: f64| -> Checked<Six> {
            let mut d = k;
            for (i, row) in d.0.iter_mut().enumerate().take(3) {
                row[i] += shift;
            }
            Ok(d.inverse(3)?.mul(rhs))
        };
        let cap = self.hi;
        let mut next = solve(0.)?;
        if dot(next, next) > cap * cap {
            let mut lo = 0.;
            let mut hi = sqrt_f64(dot(rhs, rhs)) / cap;
            for _ in 0..48 {
                let mid = (lo + hi) * 0.5;
                let x = solve(mid)?;
                if dot(x, x) > cap * cap {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            next = solve(hi)?;
        }
        let mut delta = next;
        add_scaled(&mut delta, self.lambda, -1.);
        self.lambda = next;
        let change = k.mul(delta);
        Ok((delta, sqrt_f64(dot(change, change))))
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
        index: usize,
        q: JointState,
        h: f32,
        soft_twist_branch: Option<f32>,
    ) -> Checked<Option<LimitRow>> {
        let joint = link.joint;
        let Some(d) = joint.drive() else {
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
            (error, q.orientation.inv_rotate(d.target_vel))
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
        let mut d = SpatialMat6::default();
        let gamma = self.passive_gamma;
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
        for (i, axis) in candidates.into_iter().enumerate() {
            if axis == Vec3::ZERO || q.velocity.dot(axis) < 0. {
                continue;
            }
            if self.stops[i] == Vec3::ZERO {
                if dot(self.qdd, rates(axis)) > 0. {
                    self.stops[i] = axis;
                    return true;
                }
            } else if dot(self.u, rates(axis)) < -64. * f64::EPSILON * sqrt_f64(dot(self.u, self.u))
            {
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
        for i in 0..n {
            let column = self.ut.transpose_mul(self.inv.0[i]);
            for (row, w) in reduced.0.iter_mut().zip(column) {
                add_scaled(row, self.ut.0[i], -w);
            }
            add_scaled(&mut pa, column, self.u[i]);
        }
        add_scaled(&mut pa, reduced.mul(self.c), 1.);
        parent.ia.accumulate(x, &reduced);
        add_scaled(&mut parent.p, x.transpose_mul(pa), 1.);
    }
    pub(super) fn recover(&mut self, link: &Link, mut a: Six) -> Checked<()> {
        add_scaled(&mut a, self.c, 1.);
        let mut rhs = self.u;
        add_scaled(&mut rhs, self.ut.mul(a), -1.);
        self.qdd = self.inv.mul(rhs);
        // Save D qdd residual for the impulse active set (only armature
        // contributes to the joint-space diagonal in an impulse solve).
        if self.stops != [Vec3::ZERO; 3] {
            self.u = rhs;
            add_scaled(
                &mut self.u,
                self.ut.mul(link.st.transpose_mul(self.qdd)),
                -1.,
            );
            add_scaled(&mut self.u, self.qdd, -self.passive_gamma);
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
                if let Some(row) = Work::motor(link, i, q, h, self.soft_twist_branch[i])? {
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
        for (i, l) in self.links.iter().enumerate().skip(1) {
            let q = &mut self.next[i].joint;
            for axis in locks(l.joint, *q) {
                if axis != Vec3::ZERO {
                    q.velocity = vector(q.velocity - axis * q.velocity.dot(axis))?;
                }
            }
            let parent = self.next[l.parent].v;
            self.next[i].refresh_velocity(l, parent)?;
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
        let mut converged = false;
        let mut any_impulse = false;
        for _ in 0..256 {
            let mut residual = 0.;
            for idx in 0..self.limit_rows.len() {
                let row = &mut self.limit_rows[idx];
                let link = row.link;
                let (delta, error) = row.update(self.work[link].c)?;
                residual = max_f64(residual, error);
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
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(INVALID);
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
