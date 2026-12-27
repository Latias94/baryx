use super::*;

impl ArticulationTree {
    // Assemble J^T p first, independently of the mass factorization. The
    // same guarded projection drives both response queries and application.
    pub(super) fn project_wrench(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<()> {
        if second.is_some_and(|(i, _)| i == first.0) {
            return Err(INVALID);
        }
        let wide = |v: Vec3| DVec3::new(v.x as f64, v.y as f64, v.z as f64);
        let force = wide(vector(linear)?);
        let torque = wide(vector(angular)?);
        for w in &mut self.work {
            w.p = ZERO;
            w.passive_tau = ZERO;
        }
        for ((i, p), sign) in [(Some(first), 1.), (second, -1.)]
            .into_iter()
            .filter_map(|(x, k)| x.map(|v| (v, k)))
        {
            let frame = self.get(i)?.world;
            let arm = wide(vector(p)?) - wide(frame.p);
            let rotation = DQuat::from_f32(frame.q).normalize_or_identity();
            let m = rotation.inv_rotate_vec3(torque + arm.cross(force)) * sign;
            let f = rotation.inv_rotate_vec3(force) * sign;
            self.work[i].p = [m.x, m.y, m.z, f.x, f.y, f.z];
        }
        for i in (0..self.links.len()).rev() {
            let l = &self.links[i];
            let s = self.states[i];
            let p = self.work[i].p;
            let mut tau = l.st.mul(p);
            // Bound rotation cancellation separately for torques and forces.
            for (r, x) in tau.iter_mut().enumerate().take(l.n) {
                let j = if r >= 3 || matches!(l.joint, Prismatic { .. }) {
                    3
                } else {
                    0
                };
                let scale = p[j] * p[j] + p[j + 1] * p[j + 1] + p[j + 2] * p[j + 2];
                if *x * *x <= (64. * f32::EPSILON as f64 * f32::EPSILON as f64) * scale {
                    *x = 0.;
                }
            }
            self.work[i].passive_tau = tau;
            self.work[i].p = ZERO;
            self.work[i].stops = locks(l.joint, s.joint);
            if i > 0 {
                add_scaled(&mut self.work[l.parent].p, s.x.transpose_mul(p), 1.);
            }
        }
        Ok(())
    }
    pub(super) fn solve_impulse(&mut self) -> Checked<()> {
        self.ensure_ab_cache()?;
        Self::solve_rhs_cached(&self.links, &self.states, &self.ab_cache, &mut self.work)?;
        for _ in 0..(self.links.len() * 2).min(32) {
            let changed = self.work.iter_mut().enumerate().any(|(i, w)| {
                w.update_stops(
                    self.links[i].joint,
                    self.states[i].joint,
                    self.soft_limits[i].is_soft(),
                )
            });
            if !changed {
                return Ok(());
            }
            self.solve_with_stops()?;
        }
        for (i, (w, l)) in self.work.iter_mut().zip(self.links.iter()).enumerate() {
            if !self.soft_limits[i].is_soft() {
                for (stop, candidate) in w
                    .stops
                    .iter_mut()
                    .zip(stop_normals(l.joint, self.states[i].joint))
                {
                    if candidate != Vec3::ZERO {
                        *stop = candidate;
                    }
                }
            }
        }
        self.solve_with_stops()
    }

    fn solve_with_stops(&mut self) -> Checked<()> {
        for (w, l) in self.work.iter_mut().zip(self.links.iter()) {
            *w = Work {
                ia: l.inertia,
                passive_gamma: l.armature as f64,
                passive_tau: w.passive_tau,
                stops: w.stops,
                ..Work::default()
            };
        }
        self.solve()
    }
    pub(super) fn response(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<f32> {
        self.project_wrench(first, second, linear, angular)?;
        self.solve_impulse()?;
        let k = self
            .work
            .iter()
            .fold(0., |sum, w| sum + dot(w.passive_tau, w.qdd));
        finite(max_f64(k, 0.) as f32)
    }
    // Apply contact deltas against the accumulated stop reaction. A negative
    // delta first unloads that reaction before it can accelerate the joint.
    // Store the reaction in joint space so paired and single contacts share it.
    pub(crate) fn apply_contact_impulse(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<()> {
        self.project_wrench(first, second, linear, angular)?;
        for (i, (w, previous)) in self.work.iter_mut().zip(&self.rnea_f).enumerate() {
            if *previous == ZERO {
                continue;
            }
            for axis in stop_normals(self.links[i].joint, self.states[i].joint) {
                if axis != Vec3::ZERO && axis.dot(self.states[i].joint.velocity) >= 0. {
                    let n = rates(axis);
                    add_scaled(
                        &mut w.passive_tau,
                        n,
                        max_f64(0., dot(n, *previous)) / dot(n, n),
                    );
                }
            }
        }
        self.solve_impulse()?;
        for (i, (w, previous)) in self.work.iter().zip(&mut self.rnea_f).enumerate() {
            *previous = ZERO;
            if w.stops == [Vec3::ZERO; 3] {
                continue;
            }
            let locked = locks(self.links[i].joint, self.states[i].joint);
            for (axis, lock) in w.stops.into_iter().zip(locked) {
                if axis != Vec3::ZERO && lock == Vec3::ZERO {
                    let n = rates(axis);
                    add_scaled(previous, n, max_f64(0., dot(n, w.u)) / dot(n, n));
                }
            }
        }
        self.integrate(1., false)?;
        core::mem::swap(&mut self.states, &mut self.next);
        Ok(())
    }
    pub(crate) fn angular_response(&mut self, link: usize, axis: Vec3) -> Checked<f32> {
        self.response((link, Vec3::ZERO), None, Vec3::ZERO, axis)
    }
    /// Directional inverse effective mass nᵀ J M⁻¹ Jᵀ n. Mutates scratch only.
    /// This instantaneous response excludes drives and gravity and respects active joint stops.
    pub fn link_impulse_response(
        &mut self,
        link: usize,
        world_point: Vec3,
        unit_dir: Vec3,
    ) -> Checked<f32> {
        let n = vector(unit_dir)?;
        if abs_f32(n.length_squared() - 1.) > 1e-5 {
            return Err(INVALID);
        }
        self.response((link, world_point), None, n, Vec3::ZERO)
    }
    /// Applies a world point impulse and an additional pure angular impulse.
    /// Updates the base and every coupled joint rate without advancing time.
    pub fn apply_external_impulse(
        &mut self,
        link: usize,
        world_point: Vec3,
        linear_impulse: Vec3,
        angular_impulse: Vec3,
    ) -> Checked<()> {
        self.project_wrench((link, world_point), None, linear_impulse, angular_impulse)?;
        self.solve_impulse()?;
        self.integrate(1., false)?;
        core::mem::swap(&mut self.states, &mut self.next);
        Ok(())
    }
    /// Exact paired self-collision inverse effective mass `(J_a - J_b) M⁻¹ (J_a - J_b)ᵀ` along `unit_dir`
    /// computed in one ABA pass with `+n` on `link_a` and `-n` on `link_b`.
    pub fn paired_impulse_response(
        &mut self,
        link_a: usize,
        p_a: Vec3,
        link_b: usize,
        p_b: Vec3,
        unit_dir: Vec3,
    ) -> Checked<f32> {
        let n = vector(unit_dir)?;
        if abs_f32(n.length_squared() - 1.) > 1e-5 {
            return Err(INVALID);
        }
        self.response((link_a, p_a), Some((link_b, p_b)), n, Vec3::ZERO)
    }
    pub(crate) fn paired_angular_response(
        &mut self,
        link_a: usize,
        link_b: usize,
        axis: Vec3,
    ) -> Checked<f32> {
        self.response(
            (link_a, Vec3::ZERO),
            Some((link_b, Vec3::ZERO)),
            Vec3::ZERO,
            axis,
        )
    }
    /// Applies equal-and-opposite internal impulses (`+linear_a, +angular_a` at `p_a` on `link_a`
    /// and `-linear_a, -angular_a` at `p_b` on `link_b`) in one coupled ABA pass.
    pub fn apply_paired_impulse(
        &mut self,
        link_a: usize,
        p_a: Vec3,
        link_b: usize,
        p_b: Vec3,
        linear_a: Vec3,
        angular_a: Vec3,
    ) -> Checked<()> {
        self.project_wrench((link_a, p_a), Some((link_b, p_b)), linear_a, angular_a)?;
        self.solve_impulse()?;
        self.integrate(1., false)?;
        core::mem::swap(&mut self.states, &mut self.next);
        Ok(())
    }
    /// Exact 6x6 symmetric positive-semidefinite inverse effective mass/inertia matrix
    /// `J M⁻¹ Jᵀ` at `world_point` on `link` in linear-first world coordinates
    /// `[vx, vy, vz, wx, wy, wz]` per `[px, py, pz, tx, ty, tz]`.
    pub fn link_spatial_impulse_response(
        &mut self,
        link: usize,
        world_point: Vec3,
    ) -> Checked<[[f64; 6]; 6]> {
        self.spatial_response((link, world_point), None)
    }
    /// Exact 6x6 paired inverse effective mass/inertia matrix `(J_a - J_b) M⁻¹ (J_a - J_b)ᵀ`
    /// between `link_a` at `p_a` and `link_b` at `p_b` in linear-first world coordinates.
    pub fn paired_spatial_impulse_response(
        &mut self,
        link_a: usize,
        p_a: Vec3,
        link_b: usize,
        p_b: Vec3,
    ) -> Checked<[[f64; 6]; 6]> {
        self.spatial_response((link_a, p_a), Some((link_b, p_b)))
    }
    // The backward pass transforms each wrench column to the block diagonal
    // ABA basis. Accumulate its Gram matrix directly, without rounding a
    // world-space response or solving unrelated rows independently.
    pub(super) fn spatial_response(
        &mut self,
        a: (usize, Vec3),
        b: Option<(usize, Vec3)>,
    ) -> Checked<[Six; 6]> {
        self.ensure_ab_cache()?;
        let mut out = [ZERO; 6];
        for col in 0..6 {
            let (f, m) = if col < 3 {
                (AXES[col], Vec3::ZERO)
            } else {
                (Vec3::ZERO, AXES[col - 3])
            };
            self.project_wrench(a, b, f, m)?;
            Self::solve_rhs_cached(&self.links, &self.states, &self.ab_cache, &mut self.work)?;
            for (w, cache) in self.work.iter_mut().zip(&self.ab_cache) {
                w.ia.0[col] = w.u;
                let x = cache.inv.mul(w.u);
                for row in 0..=col {
                    out[col][row] += dot(w.ia.0[row], x);
                    out[row][col] = out[col][row];
                }
            }
        }
        Ok(out)
    }
}
