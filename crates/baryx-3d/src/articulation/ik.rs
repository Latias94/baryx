use super::*;

impl ArticulationTree {
    /// Deterministic Damped Least-Squares (Levenberg-Marquardt) multibody IK solver.
    ///
    /// Computes joint coordinate deltas (`rad` for revolute/spherical DOFs, `m` for prismatic
    /// DOFs) pulling `target.local_point` (`m` in link-local space) on `target.link` toward
    /// `target.target_position` (`m` in tree-root space, and optionally
    /// `target.target_orientation`) while respecting all joint limits. If `out_deltas` is `Some`,
    /// it must have length [`Self::dof_count`] and receives the net generalized displacement per
    /// DOF. Zero heap allocations in steady state.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidParameter`] if `target.link >= self.link_count()`, if
    ///   `target.target_orientation` is not a unit quaternion, if `settings` has invalid damping,
    ///   tolerance, step clamp, or iteration bounds, or if `out_deltas` length does not equal
    ///   [`Self::dof_count`].
    /// - [`PhysicsError::NonFinite`] if any target vector, weight, setting, or intermediate solve
    ///   result is `NaN` or infinite.
    pub fn solve_ik_target(
        &mut self,
        target: IkTarget3d,
        settings: IkSettings3d,
        out_deltas: Option<&mut [f32]>,
    ) -> Checked<IkResult3d> {
        let target = target.validated(self.links.len())?;
        let settings = settings.validated()?;
        let total_dofs = self.dof_count();
        if let Some(out) = out_deltas.as_deref()
            && out.len() != total_dofs
        {
            return Err(INVALID);
        }

        // Trace the kinematic branch from target.link to root in parent-first order.
        self.ik_chain.clear();
        let mut cursor = target.link;
        loop {
            self.ik_chain.push(cursor);
            if cursor == 0 {
                break;
            }
            cursor = self.links[cursor].parent;
        }
        self.ik_chain.reverse();

        self.next.copy_from_slice(&self.states);
        // Project constrained IK joints strictly inside hard limits and refresh FK before
        // checking initial convergence so an out-of-limit soft-limit overshoot never reports
        // `converged = true` without projecting back into limits.
        let mut projected_any = false;
        for &idx in &self.ik_chain {
            if idx == 0 {
                continue;
            }
            let link = &self.links[idx];
            match link.joint {
                Fixed => (),
                Revolute {
                    limits: Some((lo, hi)),
                    ..
                }
                | Prismatic {
                    limits: Some((lo, hi)),
                    ..
                } => {
                    let clamped = finite(clamp_f32(self.next[idx].joint.position, lo, hi))?;
                    if clamped != self.next[idx].joint.position {
                        self.next[idx].joint.position = clamped;
                        projected_any = true;
                    }
                }
                Spherical { .. } => {
                    let before = self.next[idx].joint.orientation;
                    let previous = self.soft_twist_branch[idx]
                        .or_else(|| safe_twist_axis(before).map(|_| swing_twist_parts(before).1));
                    link.joint
                        .limit_ball_pose(&mut self.next[idx].joint, previous, false)?;
                    if self.next[idx].joint.orientation != before {
                        projected_any = true;
                    }
                }
                _ => (),
            }
            if projected_any {
                let parent = self.next[link.parent];
                self.next[idx].refresh(link, parent)?;
            }
        }
        // Keep column assembly, escape probes and delta application in the
        // same reduced coordinate space. Fixed links still participate in FK.
        let active_joint = |joint| match joint {
            Revolute {
                limits: Some((lo, hi)),
                ..
            }
            | Prismatic {
                limits: Some((lo, hi)),
                ..
            } if lo == hi => Fixed,
            _ => joint,
        };
        let has_ori = target.target_orientation.is_some() && target.orientation_weight > 0.;
        let dim = if has_ori { 6 } else { 3 };
        let w_p = target.position_weight as f64;
        let w_r = target.orientation_weight as f64;
        let lam2 = settings.damping as f64 * settings.damping as f64;
        let mut result = IkResult3d::default();
        let mut escape_probe = 0usize;

        for iter in 0..settings.max_iterations {
            let eff_world = self.next[target.link].world;
            let p_eff = eff_world.transform_point(target.local_point);
            let e_p = target.target_position - p_eff;
            let e_r = if let Some(goal_q) = target.target_orientation {
                log(goal_q * eff_world.q.conjugate())
            } else {
                Vec3::ZERO
            };
            let pos_err = finite(e_p.length())?;
            let ori_err = if has_ori { finite(e_r.length())? } else { 0. };
            result.position_error = pos_err;
            result.orientation_error = ori_err;
            if (target.position_weight == 0. || pos_err <= settings.position_tolerance)
                && (!has_ori || ori_err <= settings.orientation_tolerance)
            {
                result.converged = true;
                break;
            }
            result.iterations = iter + 1;

            // Assemble weighted geometric Jacobian columns along `ik_chain`.
            self.ik_jac.clear();
            for &idx in &self.ik_chain {
                let link = &self.links[idx];
                if idx == 0 {
                    if link.n == 6 && settings.allow_floating_base {
                        let q0 = self.next[0].world.q;
                        let r = p_eff - self.next[0].world.p;
                        for axis in AXES {
                            let w = q0.rotate(axis);
                            let jl = w.cross(r);
                            self.ik_jac.push([
                                w_p * jl.x as f64,
                                w_p * jl.y as f64,
                                w_p * jl.z as f64,
                                w_r * w.x as f64,
                                w_r * w.y as f64,
                                w_r * w.z as f64,
                            ]);
                        }
                        for axis in AXES {
                            let u = q0.rotate(axis);
                            self.ik_jac.push([
                                w_p * u.x as f64,
                                w_p * u.y as f64,
                                w_p * u.z as f64,
                                0.,
                                0.,
                                0.,
                            ]);
                        }
                    }
                    continue;
                }
                let t_k = self.next[idx].world;
                let r = p_eff - t_k.p;
                match active_joint(link.joint) {
                    Fixed => (),
                    Revolute { axis, .. } => {
                        let w = t_k.q.rotate(axis);
                        let jl = w.cross(r);
                        self.ik_jac.push([
                            w_p * jl.x as f64,
                            w_p * jl.y as f64,
                            w_p * jl.z as f64,
                            w_r * w.x as f64,
                            w_r * w.y as f64,
                            w_r * w.z as f64,
                        ]);
                    }
                    Prismatic { axis, .. } => {
                        let u = t_k.q.rotate(axis);
                        self.ik_jac.push([
                            w_p * u.x as f64,
                            w_p * u.y as f64,
                            w_p * u.z as f64,
                            0.,
                            0.,
                            0.,
                        ]);
                    }
                    Spherical { .. } => {
                        for axis in AXES {
                            let w = t_k.q.rotate(axis);
                            let jl = w.cross(r);
                            self.ik_jac.push([
                                w_p * jl.x as f64,
                                w_p * jl.y as f64,
                                w_p * jl.z as f64,
                                w_r * w.x as f64,
                                w_r * w.y as f64,
                                w_r * w.z as f64,
                            ]);
                        }
                    }
                }
            }
            if self.ik_jac.is_empty() {
                break;
            }

            // Solve (J J^T + lambda^2 I) y = e, then dq = J^T y.
            let mut a = SpatialMat6::default();
            for (r, row) in a.0.iter_mut().enumerate().take(dim) {
                row[r] = lam2;
            }
            for col in &self.ik_jac {
                for r in 0..dim {
                    let cr = col[r];
                    for c in 0..dim {
                        a.0[r][c] += cr * col[c];
                    }
                }
            }
            let rhs = [
                w_p * e_p.x as f64,
                w_p * e_p.y as f64,
                w_p * e_p.z as f64,
                if has_ori { w_r * e_r.x as f64 } else { 0. },
                if has_ori { w_r * e_r.y as f64 } else { 0. },
                if has_ori { w_r * e_r.z as f64 } else { 0. },
            ];
            let y = a.inverse(dim)?.mul(rhs);
            self.ik_delta.clear();
            let mut max_abs = 0.0f64;
            for col in &self.ik_jac {
                let dq = dot(*col, y);
                max_abs = max_f64(max_abs, abs_f64(dq));
                self.ik_delta.push(dq);
            }

            // Deterministic collinear singularity escape: skip when position is unweighted,
            // and probe available `+` and `-` directions across DOFs that have limit headroom.
            if max_abs <= 1e-10 {
                if target.position_weight > 0. && pos_err > settings.position_tolerance {
                    let kick = min_f64(0.05, settings.max_step as f64);
                    let total_probes = self.ik_jac.len() * 2;
                    let mut escaped = false;
                    while escape_probe < total_probes {
                        let target_col = escape_probe / 2;
                        let sign = if escape_probe.is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        };
                        escape_probe += 1;
                        let mut col_cursor = 0usize;
                        let mut candidate_step = None;
                        for &idx in &self.ik_chain {
                            let link = &self.links[idx];
                            if idx == 0 {
                                if link.n == 6 && settings.allow_floating_base {
                                    if target_col < col_cursor + 6 {
                                        candidate_step = Some(sign * kick);
                                        break;
                                    }
                                    col_cursor += 6;
                                }
                                continue;
                            }
                            match active_joint(link.joint) {
                                Fixed => (),
                                Revolute { limits, .. } | Prismatic { limits, .. } => {
                                    if target_col == col_cursor {
                                        let q = self.next[idx].joint.position as f64;
                                        let room = match limits {
                                            None => kick,
                                            Some((lo, hi)) => {
                                                if sign > 0. {
                                                    hi as f64 - q
                                                } else {
                                                    q - lo as f64
                                                }
                                            }
                                        };
                                        if room > 1e-5 {
                                            candidate_step = Some(sign * min_f64(kick, room));
                                        }
                                        break;
                                    }
                                    col_cursor += 1;
                                }
                                Spherical { .. } => {
                                    if target_col < col_cursor + 3 {
                                        let axis = AXES[target_col - col_cursor];
                                        let before = self.next[idx].joint.orientation;
                                        let mut cand = self.next[idx].joint;
                                        cand.orientation =
                                            rotation(before * exp(axis * (sign * kick) as f32)?)?;
                                        let prev = safe_twist_axis(before)
                                            .map(|_| swing_twist_parts(before).1);
                                        link.joint.limit_ball_pose(&mut cand, prev, false)?;
                                        if log(before.inv_mul(cand.orientation)).length() > 1e-5 {
                                            candidate_step = Some(sign * kick);
                                        }
                                        break;
                                    }
                                    col_cursor += 3;
                                }
                            }
                        }
                        if let Some(step) = candidate_step {
                            self.ik_delta.fill(0.0);
                            self.ik_delta[target_col] = step;
                            max_abs = abs_f64(step);
                            escaped = true;
                            break;
                        }
                    }
                    if !escaped {
                        break;
                    }
                } else {
                    break;
                }
            }
            let scale = if max_abs > settings.max_step as f64 {
                settings.max_step as f64 / max_abs
            } else {
                1.0
            };

            // Apply generalized deltas and clamp strictly to joint limits.
            let mut col_cursor = 0usize;
            for &idx in &self.ik_chain {
                let link = &self.links[idx];
                if idx == 0 {
                    if link.n == 6 && settings.allow_floating_base {
                        let d_ang = Vec3::new(
                            (self.ik_delta[col_cursor] * scale) as f32,
                            (self.ik_delta[col_cursor + 1] * scale) as f32,
                            (self.ik_delta[col_cursor + 2] * scale) as f32,
                        );
                        let d_lin = Vec3::new(
                            (self.ik_delta[col_cursor + 3] * scale) as f32,
                            (self.ik_delta[col_cursor + 4] * scale) as f32,
                            (self.ik_delta[col_cursor + 5] * scale) as f32,
                        );
                        col_cursor += 6;
                        let q0 = self.next[0].world.q;
                        self.next[0].world.p = vector(self.next[0].world.p + q0.rotate(d_lin))?;
                        self.next[0].world.q = rotation(q0 * exp(d_ang)?)?;
                    }
                    continue;
                }
                match active_joint(link.joint) {
                    Fixed => (),
                    Revolute { limits, .. } | Prismatic { limits, .. } => {
                        let dq = (self.ik_delta[col_cursor] * scale) as f32;
                        col_cursor += 1;
                        let mut q = finite(self.next[idx].joint.position + dq)?;
                        if let Some((lo, hi)) = limits {
                            q = finite(clamp_f32(q, lo, hi))?;
                        }
                        self.next[idx].joint.position = q;
                    }
                    Spherical { .. } => {
                        let dq = Vec3::new(
                            (self.ik_delta[col_cursor] * scale) as f32,
                            (self.ik_delta[col_cursor + 1] * scale) as f32,
                            (self.ik_delta[col_cursor + 2] * scale) as f32,
                        );
                        col_cursor += 3;
                        let previous = safe_twist_axis(self.next[idx].joint.orientation)
                            .map(|_| swing_twist_parts(self.next[idx].joint.orientation).1);
                        self.next[idx].joint.orientation =
                            rotation(self.next[idx].joint.orientation * exp(dq)?)?;
                        link.joint
                            .limit_ball_pose(&mut self.next[idx].joint, previous, false)?;
                    }
                }
                let parent = self.next[link.parent];
                self.next[idx].refresh(link, parent)?;
            }
        }

        // Compute final post-iteration error.
        let eff_world = self.next[target.link].world;
        let p_eff = eff_world.transform_point(target.local_point);
        let pos_err = finite((target.target_position - p_eff).length())?;
        let ori_err = if let Some(goal_q) = target.target_orientation
            && has_ori
        {
            finite(log(goal_q * eff_world.q.conjugate()).length())?
        } else {
            0.
        };
        result.position_error = pos_err;
        result.orientation_error = ori_err;
        result.converged = (target.position_weight == 0. || pos_err <= settings.position_tolerance)
            && (!has_ori || ori_err <= settings.orientation_tolerance);

        if let Some(out) = out_deltas {
            let mut offset = 0usize;
            for (i, link) in self.links.iter().enumerate() {
                if i == 0 {
                    if link.n == 6 {
                        let d_ang = log(self.states[0].world.q.inv_mul(self.next[0].world.q));
                        let d_lin = self.states[0]
                            .world
                            .q
                            .inv_rotate(self.next[0].world.p - self.states[0].world.p);
                        out[0] = finite(d_ang.x)?;
                        out[1] = finite(d_ang.y)?;
                        out[2] = finite(d_ang.z)?;
                        out[3] = finite(d_lin.x)?;
                        out[4] = finite(d_lin.y)?;
                        out[5] = finite(d_lin.z)?;
                    }
                    offset += link.n;
                    continue;
                }
                match link.joint {
                    Fixed => (),
                    Revolute { .. } | Prismatic { .. } => {
                        out[offset] =
                            finite(self.next[i].joint.position - self.states[i].joint.position)?;
                    }
                    Spherical { .. } => {
                        let d_ang = log(self.states[i]
                            .joint
                            .orientation
                            .inv_mul(self.next[i].joint.orientation));
                        out[offset] = finite(d_ang.x)?;
                        out[offset + 1] = finite(d_ang.y)?;
                        out[offset + 2] = finite(d_ang.z)?;
                    }
                }
                offset += link.n;
            }
        }

        if settings.apply_to_tree {
            for j in 1..self.links.len() {
                let l = &self.links[j];
                let parent = self.next[l.parent];
                self.next[j].refresh(l, parent)?;
            }
            core::mem::swap(&mut self.states, &mut self.next);
            for &idx in &self.ik_chain {
                if idx > 0 {
                    self.soft_twist_branch[idx] = init_soft_twist_branch(
                        self.links[idx].joint,
                        self.states[idx].joint.orientation,
                        self.soft_limits[idx],
                    );
                }
            }
            self.ab_cache_valid = false;
        }
        Ok(result)
    }
}
