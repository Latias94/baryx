use super::*;
use crate::body::{MAX_LINEAR_SPEED_3D, QUARANTINE_VELOCITY_LIMIT, clamp_vec3_speed};

const MAX_SUBDIVISIONS: usize = 16;

// The shared clamp leaves overflow-scale inputs for the quarantine path.
fn bounded_speed(v: Vec3, cap: f32) -> Checked<Vec3> {
    if max_f32(abs_f32(v.x), max_f32(abs_f32(v.y), abs_f32(v.z))) > QUARANTINE_VELOCITY_LIMIT {
        return Err(PhysicsError::NonFinite);
    }
    vector(clamp_vec3_speed(v, cap))
}

impl ArticulationTree {
    // Backward factorization and forward substitution are identical for
    // accelerations and impulsive velocity changes. Only the RHS differs.
    pub(super) fn solve(&mut self) -> Checked<()> {
        Self::solve_at(&self.links, &self.states, &mut self.work)
    }
    pub(super) fn solve_at(links: &[Link], states: &[State], work: &mut [Work]) -> Checked<()> {
        let fixed_base = links[0].n == 0;
        for i in (0..links.len()).rev() {
            let link = &links[i];
            if i == 0 && fixed_base {
                continue;
            }
            let (parents, children) = work.split_at_mut(i);
            let w = &mut children[0];
            w.factor(link)?;
            if i > 0 && !(fixed_base && link.parent == 0) {
                w.propagate(link.n, &states[i].x, &mut parents[link.parent]);
            }
        }
        for (i, link) in links.iter().enumerate() {
            if i == 0 && fixed_base {
                work[0].qdd = ZERO;
                work[0].a = ZERO;
                continue;
            }
            let a = if i == 0 || (fixed_base && link.parent == 0) {
                ZERO
            } else {
                states[i].x.mul_plucker(work[link.parent].a)
            };
            work[i].recover(link, a)?;
        }
        Ok(())
    }

    // Factorize base-state ABA (permanent locks and armature included) once per pose.
    pub(super) fn build_ab_cache_for(
        links: &[Link],
        states: &[State],
        cache: &mut [CachedAbLink],
    ) -> Checked<()> {
        let fixed_base = links[0].n == 0;
        for (c, l) in cache.iter_mut().zip(links) {
            c.ia = l.inertia;
        }
        for i in (0..links.len()).rev() {
            let link = &links[i];
            if i == 0 && fixed_base {
                continue;
            }
            let (parents, children) = cache.split_at_mut(i);
            let c = &mut children[0];
            let propagate_parent = i > 0 && !(fixed_base && link.parent == 0);
            if link.n == 1 {
                let s = link.st.0[0];
                let ut0 = c.ia.mul(s);
                c.ut.0[0] = ut0;
                let d00 = dot(ut0, s) + link.armature as f64;
                if !d00.is_finite() || d00 < f64::MIN_POSITIVE {
                    return Err(INVALID);
                }
                let locked = locks(link.joint, states[i].joint) != [Vec3::ZERO; 3];
                let inv00 = if locked {
                    0.0
                } else {
                    let inv = 1.0 / d00;
                    if !inv.is_finite() {
                        return Err(INVALID);
                    }
                    inv
                };
                c.inv = SpatialMat6::default();
                c.inv.0[0][0] = inv00;
                let column = ut0.map(|v| v * inv00);
                c.u_inv[0] = column;
                if propagate_parent {
                    let mut reduced = c.ia;
                    if inv00 != 0.0 {
                        for r in 0..6 {
                            let wr = column[r];
                            reduced.0[r][r] -= wr * ut0[r];
                            for col in (r + 1)..6 {
                                let val = reduced.0[r][col] - wr * ut0[col];
                                reduced.0[r][col] = val;
                                reduced.0[col][r] = val;
                            }
                        }
                    }
                    parents[link.parent].ia.accumulate(&states[i].x, &reduced);
                }
                continue;
            }
            let mut d = SpatialMat6::default();
            let armature = link.armature as f64;
            for r in 0..link.n {
                let s = link.st.0[r];
                c.ut.0[r] = c.ia.mul(s);
                for j in 0..link.n {
                    d.0[r][j] = dot(c.ut.0[r], link.st.0[j]);
                }
                d.0[r][r] += armature;
            }
            c.inv = d.inverse(link.n)?;
            restrict(&mut c.inv, link.n, locks(link.joint, states[i].joint));
            let mut reduced = c.ia;
            for r in 0..link.n {
                let column = c.ut.transpose_mul(c.inv.0[r]);
                c.u_inv[r] = column;
                if propagate_parent {
                    for (row, w) in reduced.0.iter_mut().zip(column) {
                        add_scaled(row, c.ut.0[r], -w);
                    }
                }
            }
            if propagate_parent {
                parents[link.parent].ia.accumulate(&states[i].x, &reduced);
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_ab_cache(&mut self) -> Checked<()> {
        if !self.ab_cache_valid {
            Self::build_ab_cache_for(&self.links, &self.states, &mut self.ab_cache)?;
            self.ab_cache_valid = true;
        }
        Ok(())
    }

    // Vector-only backward RHS propagation + forward recovery using cached ABA factors.
    // Bit-identical to `solve_at` when c == ZERO and no stops are active.
    pub(super) fn solve_rhs_cached(
        links: &[Link],
        states: &[State],
        cache: &[CachedAbLink],
        work: &mut [Work],
    ) -> Checked<()> {
        let fixed_base = links[0].n == 0;
        for i in (0..links.len()).rev() {
            let link = &links[i];
            if i == 0 && fixed_base {
                continue;
            }
            let c = &cache[i];
            let (parents, children) = work.split_at_mut(i);
            let w = &mut children[0];
            let propagate_parent = i > 0 && !(fixed_base && link.parent == 0);
            let mut pa = w.p;
            for r in 0..link.n {
                let u = w.passive_tau[r] - dot(link.st.0[r], w.p);
                w.u[r] = u;
                if propagate_parent {
                    add_scaled(&mut pa, c.u_inv[r], u);
                }
            }
            if propagate_parent {
                add_scaled(
                    &mut parents[link.parent].p,
                    states[i].x.transpose_mul_plucker(pa),
                    1.,
                );
            }
        }
        for (i, link) in links.iter().enumerate() {
            if i == 0 && fixed_base {
                work[0].qdd = ZERO;
                work[0].a = ZERO;
                continue;
            }
            let c = &cache[i];
            let mut a = if i == 0 || (fixed_base && link.parent == 0) {
                ZERO
            } else {
                states[i].x.mul_plucker(work[link.parent].a)
            };
            let w = &mut work[i];
            if link.n == 1 {
                let rhs0 = w.u[0] - dot(c.ut.0[0], a);
                let qdd0 = c.inv.0[0][0] * rhs0;
                w.qdd = [qdd0, 0., 0., 0., 0., 0.];
                add_scaled(&mut a, link.st.0[0], qdd0);
                w.a = a;
            } else {
                let mut rhs = ZERO;
                for r in 0..link.n {
                    rhs[r] = w.u[r] - dot(c.ut.0[r], a);
                }
                w.qdd = c.inv.mul(rhs);
                add_scaled(&mut a, link.st.transpose_mul(w.qdd), 1.);
                w.a = a;
            }
            if !a.iter().all(|x| x.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
        }
        Ok(())
    }

    // Pass 1 uses the kinematics cached on insertion or the preceding commit.
    // Also collect the target momentum about the old root, including external loads.
    pub(super) fn prepare(&mut self, h: f32, gravity: Vec3, midpoint: bool) -> Checked<Six> {
        let mut momentum = ZERO;
        let use_grav_comp = self.gravity_compensation > 0. && gravity != Vec3::ZERO;
        let fixed_base = self.links[0].n == 0;
        if use_grav_comp {
            for (i, (&link, &s)) in self.links.iter().zip(&self.states).enumerate() {
                if i == 0 && fixed_base {
                    self.rnea_f[0] = ZERO;
                    continue;
                }
                let g = s.world.q.conjugate().rotate(gravity);
                let g_arr = [g.x as f64, g.y as f64, g.z as f64];
                self.rnea_f[i] = link.inertia.mul_linear(g_arr).map(|x| -x);
            }
            for i in (1..self.links.len()).rev() {
                let parent = self.links[i].parent;
                if fixed_base && parent == 0 {
                    continue;
                }
                let f_child = self.rnea_f[i];
                add_scaled(
                    &mut self.rnea_f[parent],
                    self.states[i].x.transpose_mul_plucker(f_child),
                    1.,
                );
            }
        }
        let g_scale = self.gravity_compensation as f64;
        let has_gravity = gravity != Vec3::ZERO;
        for (i, (&link, &s)) in self.links.iter().zip(&self.states).enumerate() {
            let w = &mut self.work[i];
            if i == 0 && fixed_base {
                w.c = ZERO;
                w.a = ZERO;
                w.qdd = ZERO;
                continue;
            }
            w.ia = link.inertia;
            let inv = s.world.q.conjugate();
            let mut load = if has_gravity {
                let g = inv.rotate(gravity);
                link.inertia
                    .mul_linear([g.x as f64, g.y as f64, g.z as f64])
            } else {
                ZERO
            };
            let wrench = self.wrenches[i];
            if wrench.linear != Vec3::ZERO || wrench.angular != Vec3::ZERO {
                add_scaled(&mut load, wrench.rotate(inv).wide(), 1.);
            }
            let v_wide = s.v.wide();
            let mut mv = link.inertia.mul(v_wide);
            w.p = cross_force_6(v_wide, mv);
            add_scaled(&mut w.p, load, -1.);
            w.c = if i > 0 {
                cross_motion_6(v_wide, s.joint_motion(&link)?.wide())
            } else {
                ZERO
            };
            if !midpoint && !fixed_base {
                add_scaled(&mut mv, load, h as f64);
                let x = about(s.world, self.states[0].world.p);
                add_scaled(&mut momentum, x.transpose_mul_plucker(mv), 1.);
            }
            w.stops = locks(link.joint, s.joint);
            w.passive_tau = ZERO;
            w.passive(&link, s.joint, h);
            if i > 0 {
                if use_grav_comp {
                    for r in 0..link.n {
                        w.passive_tau[r] += g_scale * dot(link.st.0[r], self.rnea_f[i]);
                    }
                }
                let ff = self.feedforward_tau[i];
                if ff != Vec3::ZERO {
                    let ff_arr = [ff.x as f64, ff.y as f64, ff.z as f64];
                    for (r, &val) in ff_arr.iter().enumerate().take(link.n.min(3)) {
                        w.passive_tau[r] += val;
                    }
                }
            }
        }
        Ok(momentum)
    }
    // Estimate the fast transverse mode of a loaded, anchored chain.
    // Tension T ≈ M g, radius of gyration r = sqrt(I/m), ω² ≈ T/(m r).
    // Use (h ω)^4 to avoid a square root. This conservative scale estimate
    // is a heuristic, not a stability guarantee for arbitrary forcing.
    pub(crate) fn subdivisions(&self, h: f32, gravity: Vec3) -> Checked<usize> {
        let load = h as f64 * h as f64 * self.max_mass;
        let mut ratio = if self.is_floating() {
            0.
        } else {
            load * load * finite(gravity.length_squared())? as f64 / self.min_mass_moment
        };
        // Bound angular travel, scaled by inertia conditioning. A heavy
        // distal load can have a fast mode even without gravity.
        let mut angular = 0.;
        for (l, s) in self.links.iter().zip(&self.states) {
            if s.v.angular == Vec3::ZERO
                || !(l.n == 6 || matches!(l.joint, Spherical { .. } | Revolute { .. }))
            {
                continue;
            }
            let speed2 = finite(s.v.angular.length_squared())? as f64;
            let inertia = l.min_com_inertia + l.armature as f64;
            let peak = (0..3).fold(0., |v, j| max_f64(v, l.inertia.0[j][j]));
            let mass = l.inertia.0[3][3];
            let condition = max_f64(peak / inertia, self.max_mass / mass);
            angular = max_f64(
                angular,
                speed2 * h as f64 * h as f64 * min_f64(condition, 1024.),
            );
        }
        ratio = max_f64(ratio, min_f64(65536., angular * angular * 16.));
        let mut count = 1;
        while ratio > 1. && count < MAX_SUBDIVISIONS {
            ratio *= 1. / 16.;
            count *= 2;
        }
        Ok(count)
    }
    // Free velocity products are evaluated at the coupled midpoint. A hard
    // stop is still resolved at either end of the interval.
    pub(super) fn free_motion(&self, gravity: Vec3) -> bool {
        gravity == Vec3::ZERO
            && !self.has_external_wrench()
            && self.links.iter().enumerate().all(|(i, l)| {
                self.drives[i].is_none_or(|d| d.max_force == 0.)
                    && self.feedforward_tau[i] == Vec3::ZERO
                    && !self.soft_limits[i].is_soft()
                    && l.damping == 0.
                    && l.friction == 0.
            })
    }
    /// Advances one positive substep under world gravity. Free motion uses
    /// midpoint ABA with energy-controlled bisection. A failed solve leaves
    /// the committed tree unchanged.
    pub fn substep(&mut self, h: f32, gravity: Vec3) -> Checked<()> {
        let h = finite(h)?;
        if h <= 0. {
            return Err(INVALID);
        }
        let gravity = vector(gravity)?;
        let count = self.subdivisions(h, gravity)?;
        self.advance_interval(h, gravity, count)
    }
    pub(crate) fn advance_interval(&mut self, h: f32, gravity: Vec3, count: usize) -> Checked<()> {
        self.checkpoint_step();
        self.advance_interval_from_checkpoint(h, gravity, count)
    }

    pub(crate) fn step_independent_batch(
        &mut self,
        h: f32,
        gravity: Vec3,
        steps: u32,
        track_moved: bool,
        moved: &mut bool,
    ) -> Checked<()> {
        let fast_fixed = !self.is_floating() && gravity != Vec3::ZERO && {
            let (has_pre, has_limits) = self.scan_joint_constraints(h);
            !has_pre && !has_limits
        };
        if fast_fixed {
            self.has_midpoint = false;
            for _ in 0..steps {
                self.checkpoint_step();
                let res = (|| {
                    self.prepare(h, gravity, false)?;
                    self.solve()?;
                    self.integrate_fixed_in_place(h)?;
                    self.ab_cache_valid = false;
                    Ok(())
                })();
                if let Err(err) = res {
                    self.restore_step_checkpoint();
                    return Err(err);
                }
                if track_moved && !*moved {
                    *moved = self.poses_changed_since_checkpoint();
                }
            }
            return Ok(());
        }
        for _ in 0..steps {
            self.step_independent(h, gravity)?;
            if track_moved && !*moved {
                *moved = self.poses_changed_since_checkpoint();
            }
        }
        Ok(())
    }

    pub(crate) fn step_independent(&mut self, h: f32, gravity: Vec3) -> Checked<()> {
        self.checkpoint_step();
        self.step_independent_no_checkpoint(h, gravity)
    }

    pub(crate) fn step_independent_no_checkpoint(&mut self, h: f32, gravity: Vec3) -> Checked<()> {
        let guard =
            self.free_motion(gravity) && self.states.iter().any(|s| s.v.angular != Vec3::ZERO);
        if guard {
            return self.advance_interval_from_checkpoint(h, gravity, 1);
        }
        let result = self.step_independent_core(h, gravity);
        if result.is_err() {
            self.restore_step_checkpoint();
        }
        result
    }

    fn advance_interval_from_checkpoint(
        &mut self,
        h: f32,
        gravity: Vec3,
        mut count: usize,
    ) -> Checked<()> {
        let guard =
            self.free_motion(gravity) && self.states.iter().any(|s| s.v.angular != Vec3::ZERO);
        let energy = if guard {
            self.total_mechanical_energy(Vec3::ZERO)?
        } else {
            0.
        };
        loop {
            let dt = h / count as f32;
            let result = (|| {
                for _ in 0..count {
                    if guard {
                        let target = self.begin_contacts(dt, gravity)?;
                        self.finish(dt, target)?;
                        let next = self.total_mechanical_energy(Vec3::ZERO)?;
                        if next > energy * (1. + 2e-5) {
                            if count < MAX_SUBDIVISIONS {
                                return Ok(false);
                            }
                            self.scale_velocities(sqrt_f64(energy / next) as f32)?;
                        }
                    } else {
                        self.step_independent_core(dt, gravity)?;
                    }
                }
                Ok(true)
            })();
            if matches!(result, Ok(true)) {
                return Ok(());
            }
            self.restore_step_checkpoint();
            if result.is_err() {
                return result.map(|_| ());
            }
            count *= 2;
        }
    }

    fn scan_joint_constraints(&self, h: f32) -> (bool, bool) {
        let mut has_pre = false;
        let mut has_limits = false;
        for (i, link) in self.links.iter().enumerate().skip(1) {
            if link.n == 0 {
                continue;
            }
            let joint_has_limits = match link.joint {
                Fixed => false,
                Revolute { limits, .. } | Prismatic { limits, .. } => limits.is_some(),
                Spherical {
                    swing_limit,
                    twist_limit,
                    ..
                } => swing_limit.is_some() || twist_limit.is_some(),
            };
            if joint_has_limits {
                has_limits = true;
                if !has_pre
                    && (self.soft_limits[i].is_soft()
                        || locks(link.joint, self.states[i].joint) != [Vec3::ZERO; 3]
                        || stop_normals(link.joint, self.states[i].joint) != [Vec3::ZERO; 3])
                {
                    has_pre = true;
                }
            }
            if !has_pre {
                if link.friction > 0. {
                    has_pre = true;
                } else if let Some(d) = self.drives[i]
                    && d.max_force > 0.
                    && d.damping as f64 + h as f64 * d.stiffness as f64 > 0.
                {
                    has_pre = true;
                }
            }
        }
        (has_pre, has_limits)
    }

    // Fused non-midpoint independent substep: cuts State copies from 4x -> 0x (fixed base)
    // or 1x (floating base) and FK velocity sweeps from 4x -> 1x when no pre-pose
    // constraints (drives, friction, soft limits, locks, or active stops) are present.
    fn step_independent_core(&mut self, h: f32, gravity: Vec3) -> Checked<()> {
        let target = self.prepare(h, gravity, false)?;
        self.solve()?;
        self.has_midpoint = false;
        if self.is_floating() {
            let v = self.states[0].v;
            let transport = cross_vec3_f64(
                [v.angular.x as f64, v.angular.y as f64, v.angular.z as f64],
                [v.linear.x as f64, v.linear.y as f64, v.linear.z as f64],
            );
            for (component, x) in self.work[0].qdd[3..].iter_mut().zip(transport) {
                *component += x;
            }
        }
        let (has_pre_constraints, has_any_limits) = self.scan_joint_constraints(h);
        if !has_pre_constraints {
            if !self.is_floating() && !has_any_limits {
                self.integrate_fixed_in_place(h)?;
                self.ab_cache_valid = false;
                return Ok(());
            }
            self.integrate(h, true)?;
            let cache_ready = if has_any_limits {
                self.resolve_limits(0., false)?
            } else {
                false
            };
            if self.is_floating() {
                self.translate_com(target, h)?;
                self.balance(target, h)?;
            }
            core::mem::swap(&mut self.states, &mut self.next);
            core::mem::swap(
                &mut self.soft_twist_branch,
                &mut self.next_soft_twist_branch,
            );
            self.ab_cache_valid = cache_ready;
            return Ok(());
        }
        self.integrate(h, false)?;
        self.ab_cache_valid = self.resolve_limits(h, false)?;
        self.rnea_f.fill(ZERO);
        core::mem::swap(&mut self.states, &mut self.next);
        self.finish(h, target)
    }

    fn integrate_fixed_in_place(&mut self, scale: f32) -> Checked<()> {
        let angular_cap = core::f32::consts::FRAC_PI_2 / scale;
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let parent = self.states[link.parent];
            let s = &mut self.states[i];
            let dv = narrow(self.work[i].qdd)?.angular;
            s.joint.velocity = vector(s.joint.velocity + dv * scale)?;
            let cap = if matches!(link.joint, Prismatic { .. }) {
                MAX_LINEAR_SPEED_3D
            } else {
                angular_cap
            };
            s.joint.velocity = bounded_speed(s.joint.velocity, cap)?;
            link.joint.advance(&mut s.joint, scale, false)?;
            s.refresh(link, parent)?;
        }
        Ok(())
    }

    pub(crate) fn poses_changed_since_checkpoint(&self) -> bool {
        self.states
            .iter()
            .zip(&self.checkpoint)
            .any(|(now, before)| now.world != before.world)
    }

    pub(crate) fn checkpoint_step(&mut self) {
        self.checkpoint.copy_from_slice(&self.states);
        self.checkpoint_soft_twist_branch
            .copy_from_slice(&self.soft_twist_branch);
    }

    pub(crate) fn restore_step_checkpoint(&mut self) {
        self.states.copy_from_slice(&self.checkpoint);
        self.soft_twist_branch
            .copy_from_slice(&self.checkpoint_soft_twist_branch);
        self.ab_cache_valid = false;
    }

    fn scale_velocities(&mut self, scale: f32) -> Checked<()> {
        self.states[0].v.angular = self.states[0].v.angular * scale;
        self.states[0].v.linear = self.states[0].v.linear * scale;
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let parent = self.states[link.parent].v;
            self.states[i].joint.velocity = self.states[i].joint.velocity * scale;
            self.states[i].refresh_velocity(link, parent)?;
        }
        Ok(())
    }
    // The world inserts contact impulses between velocity and pose integration.
    pub(crate) fn begin_contacts(&mut self, h: f32, gravity: Vec3) -> Checked<Six> {
        let target = self.prepare(h, gravity, false)?;
        self.solve()?;
        let midpoint = self.free_motion(gravity)
            && !self.at_unilateral_stop()
            && self.states.iter().any(|s| s.v.angular != Vec3::ZERO);
        self.has_midpoint = false;
        if midpoint {
            // Fixed point for q_mid=q0+h/2 v_mid, v_mid=v0+h/2 a_mid.
            for _ in 0..10 {
                self.integrate(h * 0.5, true)?;
                for (dst, w) in self.rnea_f.iter_mut().zip(&self.work) {
                    *dst = w.qdd;
                }
                core::mem::swap(&mut self.states, &mut self.next);
                let solved = self.prepare(h, gravity, true).and_then(|_| self.solve());
                core::mem::swap(&mut self.states, &mut self.next);
                solved?;
                if self.rnea_f.iter().zip(&self.work).all(|(old, w)| {
                    old.iter()
                        .zip(w.qdd)
                        .all(|(a, b)| abs_f64(*a - b) * (h as f64) < 1e-7)
                }) {
                    break;
                }
            }
            for (dst, w) in self.rnea_a.iter_mut().zip(&self.work) {
                *dst = w.qdd.map(|x| -0.5 * h as f64 * x);
            }
            self.has_midpoint = true;
        }
        if self.is_floating() {
            // ABA differentiates body components. Contacts use a frozen
            // basis, so add the transport term before exposing velocities.
            let v = if midpoint {
                self.next[0].v
            } else {
                self.states[0].v
            };
            let transport = cross_vec3_f64(
                [v.angular.x as f64, v.angular.y as f64, v.angular.z as f64],
                [v.linear.x as f64, v.linear.y as f64, v.linear.z as f64],
            );
            for (component, x) in self.work[0].qdd[3..].iter_mut().zip(transport) {
                *component += x;
            }
        }
        self.integrate(h, false)?;
        self.ab_cache_valid = self.resolve_limits(h, false)?;
        // The force scratch is now available for accumulated unilateral
        // reactions until the end of this contact substep.
        self.rnea_f.fill(ZERO);
        core::mem::swap(&mut self.states, &mut self.next);
        Ok(target)
    }
    pub(crate) fn integrate_poses(&mut self, h: f32, target: Six) -> Checked<()> {
        if !self.limit_rows.is_empty() {
            self.next.copy_from_slice(&self.states);
            self.resolve_limits(h, true)?;
            core::mem::swap(&mut self.states, &mut self.next);
        }
        self.finish(h, target)
    }
    pub(super) fn finish(&mut self, h: f32, target: Six) -> Checked<()> {
        for w in &mut self.work {
            w.qdd = ZERO;
        }
        self.integrate(h, true)?;
        let cache_ready = self.resolve_limits(0., false)?;
        if self.links[0].n == 6 {
            self.translate_com(target, h)?;
            self.balance(target, h)?;
        }
        core::mem::swap(&mut self.states, &mut self.next);
        core::mem::swap(
            &mut self.soft_twist_branch,
            &mut self.next_soft_twist_branch,
        );
        // `translate_com` shifts world origins uniformly (preserving relative `x`)
        // and `balance` only adjusts velocities, so the cache built on `self.next`
        // remains valid for `self.states` during `Pass::Relax` and `Pass::Finish`.
        self.ab_cache_valid = cache_ready;
        Ok(())
    }

    pub(super) fn integrate(&mut self, scale: f32, advance: bool) -> Checked<()> {
        self.next.copy_from_slice(&self.states);
        if advance {
            self.next_soft_twist_branch
                .copy_from_slice(&self.soft_twist_branch);
        }
        let root = &mut self.next[0];
        let angular_cap = core::f32::consts::FRAC_PI_2 / scale;
        if self.links[0].n == 6 {
            let mut v = root.v.wide();
            add_scaled(&mut v, self.work[0].qdd, scale as f64);
            root.v = narrow(v)?;
            if advance {
                root.v.linear = bounded_speed(root.v.linear, MAX_LINEAR_SPEED_3D)?;
                root.v.angular = bounded_speed(root.v.angular, angular_cap)?;
                // ABA gives the time derivative of body-frame components.
                let ang_rate = if self.has_midpoint {
                    root.v.angular + narrow(self.rnea_a[0])?.angular
                } else {
                    root.v.angular
                };
                let delta = exp(clamp_vec3_speed(ang_rate, angular_cap) * scale)?;
                root.world.q = rotation(root.world.q * delta)?;
                // Translation follows total linear momentum after updating all joint poses.
            }
        }
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let parent = self.next[link.parent];
            let s = &mut self.next[i];
            let dv = narrow(self.work[i].qdd)?.angular;
            s.joint.velocity = vector(s.joint.velocity + dv * scale)?;
            let cap = if matches!(link.joint, Prismatic { .. }) {
                MAX_LINEAR_SPEED_3D
            } else {
                angular_cap
            };
            if advance {
                s.joint.velocity = bounded_speed(s.joint.velocity, cap)?;
                let soft = self.soft_limits[i].is_soft();
                let rate = s.joint.velocity;
                if self.has_midpoint {
                    s.joint.velocity =
                        clamp_vec3_speed(vector(rate + narrow(self.rnea_a[i])?.angular)?, cap);
                }
                link.joint.advance(&mut s.joint, scale, soft)?;
                s.joint.velocity = rate;
                if soft
                    && let Spherical {
                        twist_limit: Some((lo, hi)),
                        ..
                    } = link.joint
                    && lo < hi
                {
                    if safe_twist_axis(s.joint.orientation).is_some() {
                        let (_, raw) = swing_twist_parts(s.joint.orientation);
                        let next_ang = match self.soft_twist_branch[i] {
                            Some(prev) => unwrap_twist_f64(prev as f64, raw as f64) as f32,
                            None => raw,
                        };
                        self.next_soft_twist_branch[i] = Some(finite(next_ang)?);
                    } else {
                        self.next_soft_twist_branch[i] = None;
                    }
                }
                s.refresh(link, parent)?;
            } else {
                s.refresh_velocity(link, parent.v)?;
            }
        }
        Ok(())
    }
    // Both sets of poses are relative to the old root translation.
    pub(super) fn translate_com(&mut self, momentum: Six, h: f32) -> Checked<()> {
        let mut delta = [momentum[3], momentum[4], momentum[5]].map(|p| p * h as f64);
        let mut mass = 0.;
        for ((old, new), link) in self.states.iter().zip(&self.next).zip(self.links.iter()) {
            let m = link.inertia.0[3][3];
            let d = (old.world.p - new.world.p)
                + (old.world.q.rotate(link.com) - new.world.q.rotate(link.com));
            for (x, v) in delta.iter_mut().zip([d.x, d.y, d.z]) {
                *x += m * v as f64;
            }
            mass += m;
        }
        let [x, y, z] = delta.map(|x| (x / mass) as f32);
        let translation = bounded_speed(Vec3::new(x, y, z), MAX_LINEAR_SPEED_3D * h)?;
        for s in &mut self.next {
            s.world.p = vector(s.world.p + translation)?;
        }
        Ok(())
    }
    // After a finite configuration change even exact instantaneous qdd
    // incurs O(h²) momentum error. Solve one locked-body 6x6 system for
    // a rigid velocity correction, preserving every relative joint rate.
    pub(super) fn balance(&mut self, target: Six, h: f32) -> Checked<()> {
        let origin = self.next[0].world.p;
        let shift = about(
            Transform3 {
                p: self.states[0].world.p,
                q: Quat::IDENTITY,
            },
            origin,
        );
        self.balance_about_root(shift.transpose_mul(target), Some(h))
    }
    pub(super) fn balance_about_root(
        &mut self,
        mut residual: Six,
        step: Option<f32>,
    ) -> Checked<()> {
        let origin = self.next[0].world.p;
        let mut locked = SpatialMat6::default();
        for (s, link) in self.next.iter().zip(self.links.iter()) {
            let x = about(s.world, origin);
            locked.accumulate(&x, &link.inertia);
            add_scaled(
                &mut residual,
                x.transpose_mul(link.inertia.mul(s.v.wide())),
                -1.,
            );
        }
        let correction = locked.inverse(6)?.mul(residual);
        let mut v = self.next[0].v.wide();
        add_scaled(
            &mut v,
            about(self.next[0].world, origin).mul(correction),
            1.,
        );
        // The momentum correction can reintroduce the pre-clamp speed.
        let mut corrected = narrow(v)?;
        if let Some(h) = step {
            corrected.linear = bounded_speed(corrected.linear, MAX_LINEAR_SPEED_3D)?;
            corrected.angular = bounded_speed(corrected.angular, core::f32::consts::FRAC_PI_2 / h)?;
        }
        self.next[0].v = corrected;
        for (i, link) in self.links.iter().enumerate().skip(1) {
            let parent = self.next[link.parent].v;
            self.next[i].refresh_velocity(link, parent)?;
        }
        Ok(())
    }

    /// Exact Recursive Newton-Euler Algorithm (RNEA) inverse dynamics in internal `f64` precision.
    ///
    /// Computes `out_tau = M(q) * qdd + C(q, qdot) * qdot + g(q)` (including joint rotor `armature`
    /// on the diagonal of `M(q)`), with `gravity` in `m/s²`, generalized accelerations `qdd` in
    /// `rad/s²` (revolute/spherical) or `m/s²` (prismatic), and output generalized efforts
    /// `out_tau` in `N·m` (revolute/spherical) or `N` (prismatic). `out_tau` must have length
    /// [`Self::dof_count`]. Zero heap allocations in steady state.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidParameter`] if `out_tau.len() != self.dof_count()` or
    ///   `qdd` is `Some(acc)` with `acc.len() != self.dof_count()`.
    /// - [`PhysicsError::NonFinite`] if `gravity`, any entry of `qdd`, or any computed generalized
    ///   effort is `NaN` or infinite.
    pub fn compute_inverse_dynamics(
        &mut self,
        gravity: Vec3,
        qdd: Option<&[f32]>,
        out_tau: &mut [f32],
    ) -> Checked<()> {
        self.rnea_solve(gravity, qdd, true, out_tau)
    }

    /// Computes the generalized gravitational torque/force vector `g(q)` (`N·m` for rotary DOFs,
    /// `N` for prismatic DOFs) needed to hold the current configuration stationary against
    /// `gravity` (`m/s²`, with `qdot = 0`, `qdd = 0`).
    ///
    /// `out_tau` must have length [`Self::dof_count`]. Zero heap allocations in steady state.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidParameter`] if `out_tau.len() != self.dof_count()`.
    /// - [`PhysicsError::NonFinite`] if `gravity` or any computed generalized effort is `NaN` or
    ///   infinite.
    pub fn compute_generalized_gravity_force(
        &mut self,
        gravity: Vec3,
        out_tau: &mut [f32],
    ) -> Checked<()> {
        self.rnea_solve(gravity, None, false, out_tau)
    }

    /// Computes the generalized Coriolis and centrifugal velocity-product vector
    /// `C(q, qdot) * qdot` (`N·m` for rotary DOFs, `N` for prismatic DOFs) at the current
    /// configuration and velocities (`gravity = 0`, `qdd = 0`).
    ///
    /// `out_tau` must have length [`Self::dof_count`]. Zero heap allocations in steady state.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidParameter`] if `out_tau.len() != self.dof_count()`.
    /// - [`PhysicsError::NonFinite`] if any computed generalized effort is `NaN` or infinite.
    pub fn compute_coriolis_and_centrifugal_force(&mut self, out_tau: &mut [f32]) -> Checked<()> {
        self.rnea_solve(Vec3::ZERO, None, true, out_tau)
    }

    pub(super) fn rnea_solve(
        &mut self,
        gravity: Vec3,
        qdd: Option<&[f32]>,
        include_velocity: bool,
        out_tau: &mut [f32],
    ) -> Checked<()> {
        Self::rnea_into(
            &self.links,
            &self.states,
            gravity,
            qdd,
            include_velocity,
            out_tau,
            (&mut self.rnea_a, &mut self.rnea_f),
        )
    }

    pub(crate) fn read_bias(&self, gravity: Vec3, velocity: bool, out: &mut [f32]) -> Checked<()> {
        with_bias_scratch(self.link_count(), |work| {
            let (a, f) = work.split_at_mut(self.link_count());
            Self::rnea_into(
                &self.links,
                &self.states,
                gravity,
                None,
                velocity,
                out,
                (a, f),
            )
        })
    }

    fn rnea_into(
        links: &[Link],
        states: &[State],
        gravity: Vec3,
        qdd: Option<&[f32]>,
        include_velocity: bool,
        out_tau: &mut [f32],
        (accelerations, forces): (&mut [Six], &mut [Six]),
    ) -> Checked<()> {
        let gravity = vector(gravity)?;
        let total_dofs = links.iter().map(|l| l.n).sum::<usize>();
        if out_tau.len() != total_dofs {
            return Err(INVALID);
        }
        if let Some(acc) = qdd {
            if acc.len() != total_dofs {
                return Err(INVALID);
            }
            for &x in acc {
                finite(x)?;
            }
        }
        let mut dof_offset = 0usize;
        for (i, (&link, &s)) in links.iter().zip(states).enumerate() {
            let mut qdd_i = ZERO;
            if let Some(acc) = qdd {
                for r in 0..link.n {
                    qdd_i[r] = acc[dof_offset + r] as f64;
                }
            }
            let a_i = if i == 0 {
                if link.n == 6 { qdd_i } else { ZERO }
            } else {
                let mut a = s.x.mul(accelerations[link.parent]);
                add_scaled(&mut a, link.st.transpose_mul(qdd_i), 1.);
                if include_velocity {
                    let v_i = s.v.wide();
                    let vj = s.joint_motion(&link)?.wide();
                    add_scaled(&mut a, cross_motion_6(v_i, vj), 1.);
                }
                a
            };
            if !a_i.iter().all(|x| x.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            accelerations[i] = a_i;

            let mut f_i = link.inertia.mul(a_i);
            if include_velocity {
                let v_i = s.v.wide();
                let iv = link.inertia.mul(v_i);
                add_scaled(&mut f_i, cross_force_6(v_i, iv), 1.);
            }
            if gravity != Vec3::ZERO {
                let g_local = SpatialVec6 {
                    angular: Vec3::ZERO,
                    linear: s.world.q.conjugate().rotate(gravity),
                };
                add_scaled(&mut f_i, link.inertia.mul(g_local.wide()), -1.);
            }
            if !f_i.iter().all(|x| x.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            forces[i] = f_i;
            dof_offset += link.n;
        }
        for i in (0..links.len()).rev() {
            let link = &links[i];
            dof_offset -= link.n;
            let f_i = forces[i];
            for r in 0..link.n {
                let mut tau = dot(link.st.0[r], f_i);
                if i > 0
                    && let Some(acc) = qdd
                {
                    tau += link.armature as f64 * acc[dof_offset + r] as f64;
                }
                out_tau[dof_offset + r] = finite(tau as f32)?;
            }
            if i > 0 {
                add_scaled(&mut forces[link.parent], states[i].x.transpose_mul(f_i), 1.);
            }
        }
        Ok(())
    }

    /// Total mechanical energy (kinetic + gravitational potential) of the tree in Joules (`f64`).
    pub fn total_mechanical_energy(&self, gravity: Vec3) -> Checked<f64> {
        let gravity = vector(gravity)?;
        let g64 = [gravity.x as f64, gravity.y as f64, gravity.z as f64];
        let mut energy = 0.0f64;
        for (i, (link, s)) in self.links.iter().zip(&self.states).enumerate() {
            let m = link.inertia.0[3][3];
            if m == 0. {
                continue;
            }
            let v = s.v.wide();
            energy += 0.5 * dot(v, link.inertia.mul(v));
            if i > 0 && link.armature > 0. {
                let qd = s.joint.velocity;
                let qd_sq = (qd.x as f64) * (qd.x as f64)
                    + (qd.y as f64) * (qd.y as f64)
                    + (qd.z as f64) * (qd.z as f64);
                energy += 0.5 * link.armature as f64 * qd_sq;
            }
            let com_w = s.world.transform_point(link.com);
            let h_dot = com_w.x as f64 * g64[0] + com_w.y as f64 * g64[1] + com_w.z as f64 * g64[2];
            energy -= m * h_dot;
        }
        if !energy.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok(energy)
    }

    /// Total spatial momentum `(angular about origin, linear)` of the tree in world coordinates.
    pub fn total_spatial_momentum(&self, origin: Vec3) -> Checked<SpatialVec6> {
        narrow(self.momentum_about(vector(origin)?))
    }
    pub(super) fn momentum_about(&self, origin: Vec3) -> Six {
        let mut total = ZERO;
        for (link, s) in self.links.iter().zip(&self.states) {
            if link.inertia.0[3][3] == 0. {
                continue;
            }
            let mv = link.inertia.mul(s.v.wide());
            let x = about(s.world, origin);
            add_scaled(&mut total, x.transpose_mul(mv), 1.);
        }
        total
    }
}

// Most rigs fit on the stack. Larger models reuse a per-thread buffer so
// simultaneous read-only queries never contend for live ABA scratch.
fn with_bias_scratch(n: usize, solve: impl FnOnce(&mut [Six]) -> Checked<()>) -> Checked<()> {
    const INLINE: usize = 128;
    if n <= INLINE {
        return solve(&mut [ZERO; INLINE * 2]);
    }
    let run = |work: &mut Vec<Six>| {
        work.try_reserve((2 * n).saturating_sub(work.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        work.resize(2 * n, ZERO);
        solve(work)
    };
    #[cfg(feature = "std")]
    {
        extern crate std;
        std::thread_local! { static WORK: core::cell::RefCell<Vec<Six>> = const {core::cell::RefCell::new(Vec::new())}; }
        WORK.with_borrow_mut(run)
    }
    #[cfg(not(feature = "std"))]
    run(&mut Vec::new())
}
