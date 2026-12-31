use super::*;

/// Reusable caller-owned scratch for read-only articulation impulse-response queries.
///
/// Reuse across ticks to avoid steady-state heap allocations.
#[derive(Clone, Default)]
pub struct ArticulationResponseScratch {
    work: Vec<Work>,
    cache: Vec<CachedAbLink>,
}

impl core::fmt::Debug for ArticulationResponseScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ArticulationResponseScratch")
            .field("links", &self.work.len())
            .finish()
    }
}

fn spatial_axis(col: usize) -> (Vec3, Vec3) {
    if col < 3 {
        (AXES[col], Vec3::ZERO)
    } else {
        (Vec3::ZERO, AXES[col - 3])
    }
}

fn local_load(basis: &DMat3, v: DVec3) -> DVec3 {
    DVec3::new(
        basis.x_axis.dot(v),
        basis.y_axis.dot(v),
        basis.z_axis.dot(v),
    )
}

impl ArticulationTree {
    // Assemble J^T p first, independently of the mass factorization. The
    // same linear projection drives both response queries and application.
    fn project_wrench_into(
        links: &[Link],
        states: &[State],
        first: (usize, DVec3),
        second: Option<(usize, DVec3)>,
        linear: Vec3,
        angular: Vec3,
        work: &mut [Work],
    ) -> Checked<()> {
        if second.is_some_and(|(i, _)| i == first.0) {
            return Err(INVALID);
        }
        Self::project_arms(
            links,
            states,
            (first.0, first.1, linear, angular),
            second.map(|(i, p)| (i, p, -linear, -angular)),
            work,
        )
    }
    fn pivot_arm(states: &[State], (i, p): (usize, Vec3)) -> Checked<(usize, DVec3)> {
        let pivot = states.get(i).ok_or(PhysicsError::InvalidHandle)?.world.p;
        Ok((i, DVec3::from(vector(p)?) - DVec3::from(pivot)))
    }
    fn project_arms(
        links: &[Link],
        states: &[State],
        first: (usize, DVec3, Vec3, Vec3),
        second: Option<(usize, DVec3, Vec3, Vec3)>,
        work: &mut [Work],
    ) -> Checked<()> {
        Self::project_loads(links, states, core::iter::once(first).chain(second), work)
    }
    pub(super) fn project_loads(
        links: &[Link],
        states: &[State],
        loads: impl Iterator<Item = (usize, DVec3, Vec3, Vec3)>,
        work: &mut [Work],
    ) -> Checked<()> {
        for w in work.iter_mut() {
            w.p = ZERO;
            w.passive_tau = ZERO;
        }
        for (i, arm, linear, angular) in loads {
            let force = DVec3::from(vector(linear)?);
            let torque = DVec3::from(vector(angular)?);
            let frame = states.get(i).ok_or(PhysicsError::InvalidHandle)?.world;
            if !arm.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let basis = DQuat::from_f32(frame.q).normalize_or_identity().to_mat3();
            let m = local_load(&basis, torque + arm.cross(force));
            let f = local_load(&basis, force);
            add_scaled(&mut work[i].p, [m.x, m.y, m.z, f.x, f.y, f.z], 1.);
        }
        for i in (0..links.len()).rev() {
            let l = &links[i];
            let s = states[i];
            let p = work[i].p;
            work[i].passive_tau = l.st.mul(p);
            work[i].p = ZERO;
            work[i].stops = locks(l.joint, s.joint);
            if i > 0 {
                add_scaled(&mut work[l.parent].p, s.x.transpose_mul(p), 1.);
            }
        }
        Ok(())
    }

    fn solve_with_stops_at(links: &[Link], states: &[State], work: &mut [Work]) -> Checked<()> {
        for (w, l) in work.iter_mut().zip(links.iter()) {
            *w = Work {
                ia: l.inertia,
                passive_gamma: l.armature as f64,
                passive_tau: w.passive_tau,
                stops: w.stops,
                ..Work::default()
            };
        }
        Self::solve_at(links, states, work)
    }

    fn solve_impulse_with(
        links: &[Link],
        states: &[State],
        soft_limits: &[ArticulationSoftLimit],
        ab_cache: &[CachedAbLink],
        work: &mut [Work],
    ) -> Checked<()> {
        Self::solve_rhs_cached(links, states, ab_cache, work)?;
        for _ in 0..(links.len() * 2).min(32) {
            let changed = work.iter_mut().enumerate().any(|(i, w)| {
                w.update_stops(links[i].joint, states[i].joint, soft_limits[i].is_soft())
            });
            if !changed {
                return Ok(());
            }
            Self::solve_with_stops_at(links, states, work)?;
        }
        for (i, (w, l)) in work.iter_mut().zip(links.iter()).enumerate() {
            if !soft_limits[i].is_soft() {
                for (stop, candidate) in w
                    .stops
                    .iter_mut()
                    .zip(stop_normals(l.joint, states[i].joint))
                {
                    if candidate != Vec3::ZERO {
                        *stop = candidate;
                    }
                }
            }
        }
        Self::solve_with_stops_at(links, states, work)
    }

    pub(super) fn solve_impulse(&mut self) -> Checked<()> {
        self.ensure_ab_cache()?;
        Self::solve_impulse_with(
            &self.links,
            &self.states,
            &self.soft_limits,
            &self.ab_cache,
            &mut self.work,
        )
    }

    pub(super) fn response(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<f32> {
        self.response_at_arms(
            Self::pivot_arm(&self.states, first)?,
            second
                .map(|p| Self::pivot_arm(&self.states, p))
                .transpose()?,
            linear,
            angular,
        )
    }

    fn response_at_arms(
        &mut self,
        first: (usize, DVec3),
        second: Option<(usize, DVec3)>,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<f32> {
        Self::project_wrench_into(
            &self.links,
            &self.states,
            first,
            second,
            linear,
            angular,
            &mut self.work,
        )?;
        self.solve_impulse()?;
        let k = self
            .work
            .iter()
            .fold(0., |sum, w| sum + dot(w.passive_tau, w.qdd));
        finite(max_f64(k, 0.) as f32)
    }

    fn unit_direction(dir: Vec3) -> Checked<Vec3> {
        let n = vector(dir)?;
        if abs_f32(n.length_squared() - 1.) > 1e-5 {
            return Err(INVALID);
        }
        Ok(n)
    }
    pub(crate) fn directional_at_arms(
        &mut self,
        first: (usize, DVec3),
        second: Option<(usize, DVec3)>,
        unit_dir: Vec3,
    ) -> Checked<f32> {
        let n = Self::unit_direction(unit_dir)?;
        self.response_at_arms(first, second, n, Vec3::ZERO)
    }
    pub(crate) fn directional_at_arm_with_scratch(
        &self,
        first: (usize, DVec3),
        unit_dir: Vec3,
        scratch: &mut ArticulationResponseScratch,
    ) -> Checked<f32> {
        let linear = Self::unit_direction(unit_dir)?;
        let n = self.links.len();
        scratch.work.resize(n, Work::default());
        Self::project_wrench_into(
            &self.links,
            &self.states,
            first,
            None,
            linear,
            Vec3::ZERO,
            &mut scratch.work,
        )?;
        let ab_cache: &[CachedAbLink] = if self.ab_cache_valid {
            &self.ab_cache
        } else {
            scratch.cache.resize(n, CachedAbLink::default());
            Self::build_ab_cache_for(&self.links, &self.states, &mut scratch.cache)?;
            &scratch.cache
        };
        Self::solve_impulse_with(
            &self.links,
            &self.states,
            &self.soft_limits,
            ab_cache,
            &mut scratch.work,
        )?;
        let k = scratch
            .work
            .iter()
            .fold(0., |sum, w| sum + dot(w.passive_tau, w.qdd));
        finite(max_f64(k, 0.) as f32)
    }
    // Apply contact deltas against the accumulated stop reaction. A negative
    // delta first unloads that reaction before it can accelerate the joint.
    // Store the reaction in joint space so paired and single contacts share it.
    fn solve_contact_load(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<()> {
        if second.is_some_and(|(i, _)| i == first.0) {
            return Err(INVALID);
        }
        self.solve_contact_loads(
            core::iter::once((first.0, first.1, linear, angular))
                .chain(second.map(|(i, p)| (i, p, -linear, -angular))),
        )
    }
    pub(super) fn solve_contact_loads(
        &mut self,
        loads: impl Iterator<Item = (usize, Vec3, Vec3, Vec3)>,
    ) -> Checked<()> {
        Self::project_loads(
            &self.links,
            &self.states,
            loads.map(|(i, p, j, k)| (i, DVec3::from(p), j, k)),
            &mut self.work,
        )?;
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
        self.solve_impulse()
    }
    pub(crate) fn contact_response(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        n: Vec3,
        angular: bool,
    ) -> Checked<f32> {
        let (j, k) = if angular {
            (Vec3::ZERO, n)
        } else {
            (n, Vec3::ZERO)
        };
        self.solve_contact_load(first, second, j, k)?;
        let velocity = |(i, arm): (usize, Vec3)| -> Checked<f64> {
            let w = &self.work[i];
            let q = self.states[i].world.q;
            let force = DVec3::from(j);
            let torque = DVec3::from(k) + DVec3::from(arm).cross(force);
            let basis = DQuat::from_f32(q).normalize_or_identity().to_mat3();
            let f = local_load(&basis, force);
            let t = local_load(&basis, torque);
            Ok(dot([t.x, t.y, t.z, f.x, f.y, f.z], w.a))
        };
        finite(max_f64(
            0.,
            velocity(first)? - second.map(velocity).transpose()?.unwrap_or(0.),
        ) as f32)
    }
    pub(crate) fn velocity_at_arm(&self, link: usize, arm: Vec3) -> Checked<Vec3> {
        let v = self.link_velocity(link)?;
        vector(v.linear + v.angular.cross(arm))
    }
    #[cfg(test)]
    pub(crate) fn stage_contact(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<()> {
        self.solve_contact_load(first, second, linear, angular)?;
        self.integrate(1., false)
    }
    pub(crate) fn commit_contact(&mut self) {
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
        self.commit_impulses();
    }
    #[cfg(test)]
    pub(crate) fn apply_contact_impulse(
        &mut self,
        first: (usize, Vec3),
        second: Option<(usize, Vec3)>,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<()> {
        self.stage_contact(first, second, linear, angular)?;
        self.commit_contact();
        Ok(())
    }
    pub(crate) fn angular_response(&mut self, link: usize, axis: Vec3) -> Checked<f32> {
        self.response((link, Vec3::ZERO), None, Vec3::ZERO, axis)
    }
    // Keep a TOI arm independent of the absolute pivot. Adding a small arm
    // to a large f32 pivot and subtracting it again can erase the torque.
    pub(crate) fn lever_response(&mut self, link: usize, lever: Vec3, axis: Vec3) -> Checked<f32> {
        let pivot = self.link_world_pose(link)?.p;
        self.response((link, pivot), None, axis, lever.cross(axis))
    }
    // Project the full link twist after a trial load without committing the impulse twice.
    pub(crate) fn lever_velocity_delta(
        &mut self,
        link: usize,
        lever: Vec3,
        impulse: Vec3,
    ) -> Checked<Vec3> {
        self.response_at_arms((link, lever.into()), None, impulse, Vec3::ZERO)?;
        let [wx, wy, wz, x, y, z] = self.work[link].a;
        let q = DQuat::from_f32(self.states[link].world.q).normalize_or_identity();
        let dv = q.rotate_vec3(DVec3::new(x, y, z))
            + q.rotate_vec3(DVec3::new(wx, wy, wz)).cross(lever.into());
        vector(dv.sub_to_f32(DVec3::ZERO))
    }
    /// Directional inverse effective mass nᵀ J M⁻¹ Jᵀ n. Mutates scratch only.
    /// This instantaneous response excludes drives and gravity and respects active joint stops.
    pub fn link_impulse_response(
        &mut self,
        link: usize,
        world_point: Vec3,
        unit_dir: Vec3,
    ) -> Checked<f32> {
        self.directional_at_arms(
            Self::pivot_arm(&self.states, (link, world_point))?,
            None,
            unit_dir,
        )
    }
    /// Read-only directional inverse effective mass `nᵀ J M⁻¹ Jᵀ n` using caller-owned scratch.
    ///
    /// Uses the tree's pre-factored ABA cache when valid (for example after `World3dCore::sync_queries`)
    /// and otherwise factors into `scratch` without mutating `self`. Respects active joint stops.
    pub fn link_impulse_response_with_scratch(
        &self,
        link: usize,
        world_point: Vec3,
        unit_dir: Vec3,
        scratch: &mut ArticulationResponseScratch,
    ) -> Checked<f32> {
        self.directional_at_arm_with_scratch(
            Self::pivot_arm(&self.states, (link, world_point))?,
            unit_dir,
            scratch,
        )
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
        let (_, arm) = Self::pivot_arm(&self.states, (link, world_point))?;
        self.apply_at_arm(link, arm, linear_impulse, angular_impulse)
    }
    pub(crate) fn apply_at_arm(
        &mut self,
        link: usize,
        arm: DVec3,
        linear: Vec3,
        angular: Vec3,
    ) -> Checked<()> {
        self.stage_at_arms((link, arm, linear, angular), None)?;
        self.commit_impulses();
        Ok(())
    }
    // Leave live velocities untouched until every tree and rigid wake succeeds.
    pub(crate) fn stage_at_arms(
        &mut self,
        first: (usize, DVec3, Vec3, Vec3),
        second: Option<(usize, DVec3, Vec3, Vec3)>,
    ) -> Checked<()> {
        Self::project_arms(&self.links, &self.states, first, second, &mut self.work)?;
        self.solve_impulse()?;
        self.integrate(1., false)
    }
    pub(crate) fn commit_impulses(&mut self) {
        core::mem::swap(&mut self.states, &mut self.next);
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
        self.directional_at_arms(
            Self::pivot_arm(&self.states, (link_a, p_a))?,
            Some(Self::pivot_arm(&self.states, (link_b, p_b))?),
            unit_dir,
        )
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
        self.apply_paired_at_arms(
            Self::pivot_arm(&self.states, (link_a, p_a))?,
            Self::pivot_arm(&self.states, (link_b, p_b))?,
            linear_a,
            angular_a,
        )
    }
    pub(crate) fn apply_paired_at_arms(
        &mut self,
        (link_a, p_a): (usize, DVec3),
        (link_b, p_b): (usize, DVec3),
        linear_a: Vec3,
        angular_a: Vec3,
    ) -> Checked<()> {
        if link_a == link_b {
            return Err(INVALID);
        }
        self.stage_at_arms(
            (link_a, p_a, linear_a, angular_a),
            Some((link_b, p_b, -linear_a, -angular_a)),
        )?;
        self.commit_impulses();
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
    /// Read-only 6x6 symmetric positive-semidefinite inverse effective mass/inertia matrix
    /// `J M⁻¹ Jᵀ` at `world_point` on `link` using caller-owned scratch.
    pub fn link_spatial_impulse_response_with_scratch(
        &self,
        link: usize,
        world_point: Vec3,
        scratch: &mut ArticulationResponseScratch,
    ) -> Checked<[[f64; 6]; 6]> {
        self.spatial_response_with_scratch(
            Self::pivot_arm(&self.states, (link, world_point))?,
            scratch,
        )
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
    /// Directed J_b M^-1 J_a^T in linear-first world coordinates. Rows are
    /// velocity components at B and columns are unit impulse components at A.
    pub fn cross_spatial_impulse_response(
        &mut self,
        link_a: usize,
        p_a: Vec3,
        link_b: usize,
        p_b: Vec3,
    ) -> Checked<[[f64; 6]; 6]> {
        let a = Self::pivot_arm(&self.states, (link_a, p_a))?;
        let b = Self::pivot_arm(&self.states, (link_b, p_b))?;
        self.cross_at_arms(a, b)
    }
    pub(crate) fn cross_at_arms(
        &mut self,
        (link_a, p_a): (usize, DVec3),
        (link_b, p_b): (usize, DVec3),
    ) -> Checked<[Six; 6]> {
        // Canonicalize the product order so reciprocity holds even at the last bit.
        let key = |i, p: DVec3| (i, p.x.to_bits(), p.y.to_bits(), p.z.to_bits());
        let reverse = key(link_a, p_a) > key(link_b, p_b);
        let (a, b) = if reverse {
            ((link_b, p_b), (link_a, p_a))
        } else {
            ((link_a, p_a), (link_b, p_b))
        };
        self.ensure_ab_cache()?;
        if a == b {
            return Self::spatial_response_at(
                &self.links,
                &self.states,
                &self.ab_cache,
                &mut self.work,
                a,
                None,
            );
        }
        let mut out = [ZERO; 6];
        for (source, point) in [(true, a), (false, b)] {
            for axis in 0..6 {
                let (f, m) = spatial_axis(axis);
                Self::project_arms(
                    &self.links,
                    &self.states,
                    (point.0, point.1, f, m),
                    None,
                    &mut self.work,
                )?;
                Self::solve_rhs_cached(&self.links, &self.states, &self.ab_cache, &mut self.work)?;
                for (w, cache) in self.work.iter_mut().zip(&self.ab_cache) {
                    if source {
                        w.ia.0[axis] = cache.inv.mul(w.u);
                    } else {
                        for (col, x) in w.ia.0.iter().enumerate() {
                            let (i, j) = if reverse { (col, axis) } else { (axis, col) };
                            out[i][j] += dot(w.u, *x);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
    // The backward pass transforms each wrench column to the block diagonal
    // ABA basis. Accumulate its Gram matrix directly, without rounding a
    // world-space response or solving unrelated rows independently.
    fn spatial_response_at(
        links: &[Link],
        states: &[State],
        ab_cache: &[CachedAbLink],
        work: &mut [Work],
        a: (usize, DVec3),
        b: Option<(usize, DVec3)>,
    ) -> Checked<[Six; 6]> {
        if b.is_some_and(|(i, _)| i == a.0) {
            return Err(INVALID);
        }
        let mut out = [ZERO; 6];
        for col in 0..6 {
            let (f, m) = spatial_axis(col);
            Self::project_arms(
                links,
                states,
                (a.0, a.1, f, m),
                b.map(|(i, arm)| (i, arm, -f, -m)),
                work,
            )?;
            Self::solve_rhs_cached(links, states, ab_cache, work)?;
            for (w, cache) in work.iter_mut().zip(ab_cache) {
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
    pub(super) fn spatial_response(
        &mut self,
        a: (usize, Vec3),
        b: Option<(usize, Vec3)>,
    ) -> Checked<[Six; 6]> {
        self.spatial_at_arms(
            Self::pivot_arm(&self.states, a)?,
            b.map(|p| Self::pivot_arm(&self.states, p)).transpose()?,
        )
    }
    pub(crate) fn spatial_at_arms(
        &mut self,
        a: (usize, DVec3),
        b: Option<(usize, DVec3)>,
    ) -> Checked<[Six; 6]> {
        self.ensure_ab_cache()?;
        Self::spatial_response_at(
            &self.links,
            &self.states,
            &self.ab_cache,
            &mut self.work,
            a,
            b,
        )
    }
    pub(crate) fn spatial_response_with_scratch(
        &self,
        a: (usize, DVec3),
        scratch: &mut ArticulationResponseScratch,
    ) -> Checked<[Six; 6]> {
        let n = self.links.len();
        scratch.work.resize(n, Work::default());
        let ab_cache: &[CachedAbLink] = if self.ab_cache_valid {
            &self.ab_cache
        } else {
            scratch.cache.resize(n, CachedAbLink::default());
            Self::build_ab_cache_for(&self.links, &self.states, &mut scratch.cache)?;
            &scratch.cache
        };
        Self::spatial_response_at(
            &self.links,
            &self.states,
            ab_cache,
            &mut scratch.work,
            a,
            None,
        )
    }
}
