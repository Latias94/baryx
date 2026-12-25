//! Scalar rows use the rigid pack's color occupancy and substep clock.
use super::*;
use rollback::reserve;

struct Velocities<'a, P> {
    entries: &'a mut [Entry<P>],
    targets: &'a mut [[f64; 6]],
    awake: &'a mut [BodyState3d],
    late: &'a mut [(BodyId, BodyState3d)],
}
impl<P: WorldPos3> Velocities<'_, P> {
    fn state(&mut self, i: usize) -> &mut BodyState3d {
        if i < self.awake.len() {
            &mut self.awake[i]
        } else {
            &mut self.late[i - self.awake.len()].1
        }
    }
    fn velocity(&mut self, end: End, angular: bool) -> Res<Vec3> {
        match end {
            End::Link {
                tree, link, point, ..
            } => {
                let t = &self.entries[tree].tree;
                if angular {
                    Ok(t.link_velocity(link)?.angular)
                } else {
                    t.link_velocity_at_point(link, point)
                }
            }
            End::Body { index, arm, .. } => {
                let Some(i) = index else {
                    return Ok(Vec3::ZERO);
                };
                let v = self.state(i);
                Ok(if angular {
                    v.ang_vel
                } else {
                    v.lin_vel + v.ang_vel.cross(arm)
                })
            }
        }
    }
    fn inverse(&mut self, end: End, n: Vec3, angular: bool) -> Res<f32> {
        match end {
            End::Link {
                tree, link, point, ..
            } => {
                let t = &mut self.entries[tree].tree;
                if angular {
                    t.angular_response(link, n)
                } else {
                    t.link_impulse_response(link, point, n)
                }
            }
            End::Body {
                arm, mass, inertia, ..
            } => {
                let torque = if angular { n } else { arm.cross(n) };
                Ok(torque.dot(inertia.mul_vec3(torque))
                    + if angular { 0. } else { n.dot(product(mass, n)) })
            }
        }
    }
    fn apply(&mut self, end: End, p: Vec3, t: Vec3) -> Res {
        if p == Vec3::ZERO && t == Vec3::ZERO {
            return Ok(());
        }
        match end {
            End::Link {
                tree, link, point, ..
            } => {
                let model = &mut self.entries[tree].tree;
                model.apply_external_impulse(link, point, p, t)?;
                let m = t + (point - model.link_world_pose(0)?.p).cross(p);
                for (x, v) in self.targets[tree]
                    .iter_mut()
                    .zip([m.x, m.y, m.z, p.x, p.y, p.z])
                {
                    *x += v as f64;
                }
            }
            End::Body {
                index: Some(i),
                arm,
                mass,
                inertia,
                ..
            } => {
                let v = self.state(i);
                v.lin_vel += product(mass, p);
                v.ang_vel += inertia.mul_vec3(arm.cross(p) + t);
                finite(v.lin_vel.is_finite() && v.ang_vel.is_finite())?;
            }
            _ => {}
        }
        Ok(())
    }
}
fn capped(v: Vec3, limit: f32) -> Vec3 {
    if v.length_squared() > limit * limit {
        v.normalize_or_zero() * limit
    } else {
        v
    }
}
impl Row {
    fn step_budget<P: WorldPos3>(&self, entries: &[Entry<P>]) -> (u32, f32) {
        let mut steps = 0u32;
        let mut h = 0.0f32;
        for end in self.ends {
            if let End::Link { tree, .. } = end {
                let e = &entries[tree];
                if e.steps > steps {
                    steps = e.steps;
                    h = e.h;
                }
            }
        }
        (steps, h)
    }
    fn relative<P: WorldPos3>(&self, v: &mut Velocities<'_, P>, angular: bool) -> Res<Vec3> {
        Ok(v.velocity(self.ends[0], angular)? - v.velocity(self.ends[1], angular)?)
    }
    fn inverse<P: WorldPos3>(&self, v: &mut Velocities<'_, P>, n: Vec3, angular: bool) -> Res<f32> {
        if let [
            End::Link {
                tree: ta,
                link: la,
                point: pa,
                ..
            },
            End::Link {
                tree: tb,
                link: lb,
                point: pb,
                ..
            },
        ] = self.ends
            && ta == tb
        {
            let t = &mut v.entries[ta].tree;
            return if angular {
                t.paired_angular_response(la, lb, n)
            } else {
                t.paired_impulse_response(la, pa, lb, pb, n)
            };
        }
        Ok(v.inverse(self.ends[0], n, angular)? + v.inverse(self.ends[1], -n, angular)?)
    }
    fn apply<P: WorldPos3>(&self, v: &mut Velocities<'_, P>, p: Vec3, t: Vec3) -> Res {
        if p == Vec3::ZERO && t == Vec3::ZERO {
            return Ok(());
        }
        if let [
            End::Link {
                tree: ta,
                link: la,
                point: pa,
                ..
            },
            End::Link {
                tree: tb,
                link: lb,
                point: pb,
                ..
            },
        ] = self.ends
            && ta == tb
        {
            // Self-collision is internal to tree `ta`: equal-and-opposite impulses
            // at the same contact point preserve total tree momentum automatically.
            return v.entries[ta]
                .tree
                .apply_paired_impulse(la, pa, lb, pb, p, t);
        }
        v.apply(self.ends[0], p, t)?;
        v.apply(self.ends[1], -p, -t)
    }
    fn warm<P: WorldPos3>(&mut self, v: &mut Velocities<'_, P>, cfg: SolverConfig, h: f32) -> Res {
        let n = self.cache.n;
        // Baumgarte push or speculative margin only; restitution runs in Pass::Finish
        // after Integrate and zero-bias Relax (CPR-P0-5 / M8-A1).
        self.target = if self.gap > 0. {
            -self.gap / h
        } else {
            min_f32(
                cfg.max_contact_push_speed,
                max_zero_f32(-self.gap - cfg.linear_slop) * 0.2 / h,
            )
        };
        if (self.gap <= cfg.linear_slop || self.gap - self.incoming * h <= 0.0)
            && self.incoming > 0.0
            && let Some((_, approach)) = &mut self.hit
        {
            *approach = max_f32(*approach, self.incoming);
        }
        self.apply(
            v,
            n * self.cache.lambda + self.cache.tangent,
            self.cache.angular,
        )
    }
    fn solve_propagate<P: WorldPos3>(
        &mut self,
        v: &mut Velocities<'_, P>,
        cfg: SolverConfig,
        h: f32,
        iter: u32,
    ) -> Res<bool> {
        if iter == 0 {
            self.propagate_lambda = 0.0;
        }
        if self.bounce <= 0.0 {
            return Ok(false);
        }
        let n = self.cache.n;
        let vn = self.relative(v, false)?.dot(n);
        let speed = -vn;
        if speed <= cfg.restitution_threshold || self.gap + vn * h > 0.0 {
            return Ok(false);
        }
        let k = self.inverse(v, n, false)?;
        if k <= 0.0 || !k.is_finite() {
            return Ok(false);
        }
        let dp = flush_subnormal_f32((1.0 + self.bounce) * speed / k);
        if dp <= 0.0 || !dp.is_finite() {
            return Ok(false);
        }
        self.apply(v, n * dp, Vec3::ZERO)?;
        self.propagate_lambda = flush_subnormal_f32(self.propagate_lambda + dp);
        self.peak_lambda = max_f32(self.peak_lambda, self.propagate_lambda);
        if let Some((_, approach)) = &mut self.hit {
            *approach = max_f32(*approach, speed);
        }
        self.cache.lambda = 0.0;
        self.cache.tangent = Vec3::ZERO;
        self.cache.angular = Vec3::ZERO;
        self.bounced = true;
        Ok(true)
    }
    fn solve_velocity<P: WorldPos3>(&mut self, v: &mut Velocities<'_, P>, push: bool) -> Res {
        if !push && self.gap > 0. && self.cache.lambda == 0. && self.propagate_lambda == 0. {
            return Ok(());
        }
        let n = self.cache.n;
        let target = if push { self.target } else { 0. };
        let k = self.inverse(v, n, false)?;
        if k <= 0. {
            return Ok(());
        }
        let old = self.cache.lambda;
        let new = max_zero_f32(old + (target - self.relative(v, false)?.dot(n)) / k);
        self.apply(v, n * (new - old), Vec3::ZERO)?;
        self.cache.lambda = new;
        self.peak_lambda = max_f32(self.peak_lambda, new);
        if new > 0. {
            for end in self.ends {
                if let End::Link { tree, .. } = end {
                    v.entries[tree].supported = true;
                }
            }
        }
        let friction_load = if !push {
            max_f32(new, self.propagate_lambda)
        } else {
            new
        };
        let slip = self.relative(v, false)? + self.conveyor;
        let t = slip - n * n.dot(slip);
        let dir = (-t).normalize_or_zero();
        let mut next = self.cache.tangent;
        if dir != Vec3::ZERO
            && let k = self.inverse(v, dir, false)?
            && k > 0.
        {
            next -= t * (1. / k);
        }
        next = capped(next, friction_load * self.friction);
        self.apply(v, next - self.cache.tangent, Vec3::ZERO)?;
        self.cache.tangent = next;
        if self.roll > 0. || self.spin > 0. || self.cache.angular != Vec3::ZERO {
            let w = self.relative(v, true)?;
            let twist = w.dot(n);
            let roll = w - n * twist;
            let mut spin = self.cache.angular.dot(n);
            let mut drag = self.cache.angular - n * spin;
            let dir = (-roll).normalize_or_zero();
            if self.roll > 0.
                && dir != Vec3::ZERO
                && let k = self.inverse(v, dir, true)?
                && k > 0.
            {
                drag -= roll * (1. / k);
            }
            if self.spin > 0.
                && let k = self.inverse(v, if twist > 0. { -n } else { n }, true)?
                && k > 0.
            {
                spin -= twist / k;
            }
            let next = capped(drag, friction_load * self.roll)
                + n * clamp_f32(spin, -friction_load * self.spin, friction_load * self.spin);
            self.apply(v, Vec3::ZERO, next - self.cache.angular)?;
            self.cache.angular = next;
        }
        Ok(())
    }
    fn solve_finish<P: WorldPos3>(
        &mut self,
        v: &mut Velocities<'_, P>,
        cfg: SolverConfig,
        iter: u32,
    ) -> Res<bool> {
        let n = self.cache.n;
        if iter == 0 {
            if cfg.enable_restitution_propagation {
                return Ok(false);
            }
            if self.gap <= cfg.linear_slop
                && self.incoming > cfg.restitution_threshold
                && self.bounce > 0.
            {
                let target_v = self.incoming * self.bounce;
                let vn = self.relative(v, false)?.dot(n);
                if vn < target_v {
                    let k = self.inverse(v, n, false)?;
                    if k > 0. {
                        let delta = (target_v - vn) / k;
                        self.apply(v, n * delta, Vec3::ZERO)?;
                        self.peak_lambda = max_f32(self.peak_lambda, self.cache.lambda + delta);
                        self.cache.lambda = 0.;
                        self.cache.tangent = Vec3::ZERO;
                        self.cache.angular = Vec3::ZERO;
                        self.bounced = true;
                        return Ok(true);
                    }
                }
            }
            return Ok(false);
        }
        // Pass::Finish iter == 1: propagate pure inelastic non-penetration across stacked contacts.
        if self.gap <= cfg.linear_slop {
            let vn = self.relative(v, false)?.dot(n);
            if vn < 0. {
                let k = self.inverse(v, n, false)?;
                if k > 0. {
                    let delta = -vn / k;
                    self.apply(v, n * delta, Vec3::ZERO)?;
                    self.peak_lambda = max_f32(self.peak_lambda, self.cache.lambda + delta);
                }
            }
        }
        if cfg.enable_restitution_propagation && self.propagate_lambda > 0.0 {
            if self.cache.lambda <= 0.0 {
                self.cache.tangent = Vec3::ZERO;
                self.cache.angular = Vec3::ZERO;
            }
            self.propagate_lambda = 0.0;
        }
        Ok(false)
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn preflight_trees(&mut self, dt: f32) -> Res {
        self.s.trees.late.clear();
        let cfg = self.s.config;
        let base = cfg.substeps + cfg.extra_substeps;
        let gravity = self.s.gravity;
        let mut max_steps = 0u32;
        for e in &mut self.s.trees.entries {
            e.supported = false;
            if e.sleeping {
                e.steps = 0;
                e.h = 0.;
                continue;
            }
            let split = e.tree.subdivisions(dt / base as f32, gravity)? as u32;
            e.steps = base * split;
            e.h = dt / e.steps as f32;
            max_steps = max_steps.max(e.steps);
        }
        // Unify step counts across pairs of trees that directly contact each other.
        for r in &self.s.trees.rows {
            if let [End::Link { tree: ta, .. }, End::Link { tree: tb, .. }] = r.ends
                && ta != tb
            {
                let unified = self.s.trees.entries[ta]
                    .steps
                    .max(self.s.trees.entries[tb].steps);
                for idx in [ta, tb] {
                    if unified > 0 {
                        self.s.trees.entries[idx].steps = unified;
                        self.s.trees.entries[idx].h = dt / unified as f32;
                    }
                }
                max_steps = max_steps.max(unified);
            }
        }
        let t = &mut self.s.trees;
        t.steps = max_steps;
        t.h = if max_steps > 0 {
            dt / max_steps as f32
        } else {
            0.
        };
        reserve(&mut t.targets, t.entries.len())?;
        Ok(())
    }
    pub(in crate::world) fn wake_tree_contacts(&mut self) -> Res {
        let cfg = self.s.config;
        let lin_sq = cfg.sleep_linear_threshold * cfg.sleep_linear_threshold;
        let ang_sq = cfg.sleep_angular_threshold * cfg.sleep_angular_threshold;
        for i in 0..self.s.trees.rows.len() {
            let gap = self.s.trees.rows[i].gap;
            let ends = self.s.trees.rows[i].ends;
            // Only wake a sleeping rigid body if the touching tree is awake AND either
            // moving/driven/loaded or penetrating beyond linear slop.
            let mut active_tree = false;
            for end in ends {
                if let End::Link { tree, .. } = end {
                    let e = &self.s.trees.entries[tree];
                    if !e.sleeping
                        && (gap < -cfg.linear_slop
                            || !e.tree.can_sleep(lin_sq, ang_sq)
                            || (e.tree.is_floating() && self.s.gravity != Vec3::ZERO))
                    {
                        active_tree = true;
                    }
                }
            }
            if !active_tree {
                continue;
            }
            for end in ends {
                if let End::Body { id, .. } = end
                    && self.s.slot(id)?.set_index >= FIRST_SLEEPING_SET
                {
                    self.wake_body(id)?;
                }
            }
        }
        Ok(())
    }
    // Late arrivals use scratch velocities until the verified rigid pack releases
    // its dense indices. Migrate their islands before CCD and sleep evaluation.
    pub(in crate::world) fn commit_tree_wakes(&mut self) -> Res {
        for i in 0..self.s.trees.late.len() {
            let (id, v) = self.s.trees.late[i];
            self.wake_body(id)?;
            let j = self.s.slot(id)?.local_index as usize;
            self.s.sets.awake_set.states[j] = v;
        }
        self.s.trees.late.clear();
        Ok(())
    }
}
impl<P: WorldPos3> State<P> {
    pub(in crate::world) fn prepare_trees(&mut self, step: u32, graph: &ConstraintGraph) -> Res {
        let t = &mut self.trees;
        t.order.clear();
        t.targets.clear();
        t.any_bounced = false;
        reserve(&mut t.order, t.rows.len())?;
        reserve(&mut t.cache, t.rows.len())?;
        if !t.rows.is_empty() {
            graph.copy_into(&mut t.graph);
        }
        t.late
            .try_reserve(t.rows.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let count = self.sets.awake_set.states.len();
        for (i, r) in t.rows.iter_mut().enumerate() {
            let (row_steps, row_h) = r.step_budget(&t.entries);
            if step >= row_steps || row_h <= 0. {
                continue;
            }
            let mut owners = [SolverOwner::Rigid(0); 2];
            let mut len = 0;
            for end in &mut r.ends {
                let owner = match end {
                    End::Link { tree, .. } => t.entries[*tree].id.solver_owner(),
                    End::Body { id, index, .. } => {
                        let slot = *self.slots.get(id.index as usize).ok_or(BAD)?;
                        if slot.set_index == SET_AWAKE {
                            *index = Some(slot.local_index as usize);
                            if slot.body_type() != BodyType::Dynamic {
                                continue;
                            }
                            SolverOwner::Rigid(slot.local_index)
                        } else if slot.set_index >= FIRST_SLEEPING_SET {
                            let j = if let Some(j) = t.late.iter().position(|v| v.0 == *id) {
                                j
                            } else {
                                t.late.push((*id, BodyState3d::default()));
                                t.late.len() - 1
                            };
                            *index = Some(count + j);
                            SolverOwner::Rigid((count + j) as u32)
                        } else {
                            continue;
                        }
                    }
                };
                if len == 0 || owners[0] != owner {
                    owners[len] = owner;
                    len += 1;
                }
            }
            let color = t.graph.try_reserve_color_owners(&owners[..len])?;
            let stage = match color {
                OVERFLOW_COLOR_INDEX if len == 2 => DYNAMIC_COLOR_COUNT,
                c if c >= DYNAMIC_COLOR_COUNT => c + 1,
                c => c,
            };
            t.order.push((stage, i));
            // Capture pre-gravity, pre-warm incoming approach velocity for Pass::Finish restitution.
            let v0 = match r.ends[0] {
                End::Link {
                    tree, link, point, ..
                } => t.entries[tree].tree.link_velocity_at_point(link, point)?,
                End::Body {
                    index: Some(idx),
                    arm,
                    ..
                } => {
                    let s_v = if idx < count {
                        self.sets.awake_set.states[idx]
                    } else {
                        t.late[idx - count].1
                    };
                    s_v.lin_vel + s_v.ang_vel.cross(arm)
                }
                _ => Vec3::ZERO,
            };
            let v1 = match r.ends[1] {
                End::Link {
                    tree, link, point, ..
                } => t.entries[tree].tree.link_velocity_at_point(link, point)?,
                End::Body {
                    index: Some(idx),
                    arm,
                    ..
                } => {
                    let s_v = if idx < count {
                        self.sets.awake_set.states[idx]
                    } else {
                        t.late[idx - count].1
                    };
                    s_v.lin_vel + s_v.ang_vel.cross(arm)
                }
                _ => Vec3::ZERO,
            };
            r.incoming = max_zero_f32(-(v0 - v1).dot(r.cache.n));
            r.propagate_lambda = 0.;
            r.peak_lambda = 0.;
            r.bounced = false;
            r.cache.last_h = row_h;
            if self.config.enable_warm_starting
                && let Ok(k) = t.cache.binary_search_by_key(&r.cache.key, |c| c.key)
                && t.cache[k].n.dot(r.cache.n) > 0.99
            {
                let old = t.cache[k];
                let scale = if old.last_h > 0. {
                    min_f32(row_h / old.last_h, 4.0)
                } else {
                    1.0
                };
                let lambda = old.lambda * scale;
                r.cache.lambda = lambda;
                r.cache.tangent = capped(
                    (old.tangent - r.cache.n * old.tangent.dot(r.cache.n)) * scale,
                    r.friction * lambda,
                );
                r.cache.angular = old.angular * scale;
            }
        }
        t.order.sort_unstable();
        for e in &mut t.entries {
            if !e.sleeping && step < e.steps {
                t.targets.push(e.tree.begin_contacts(e.h, self.gravity)?);
            } else {
                t.targets.push([0.; 6]);
            }
        }
        Ok(())
    }
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn has_bounce(&self) -> bool {
        self.rows.iter().any(|r| r.bounce > 0.0)
    }
    pub(in crate::world) fn sync_body_budgets(
        &self,
        cfg: SolverConfig,
        mut request: impl FnMut(BodyId, u32),
    ) {
        for r in &self.rows {
            let (steps, _) = r.step_budget(&self.entries);
            if steps > cfg.substeps {
                let extra = steps - cfg.substeps;
                for end in r.ends {
                    if let End::Body { id, .. } = end {
                        request(id, extra);
                    }
                }
            }
        }
    }
    pub(in crate::world) fn run_until(
        &mut self,
        cursor: &mut usize,
        stage: usize,
        states: &mut [BodyState3d],
        cfg: SolverConfig,
        pass: solver::Pass,
        iter: u32,
    ) -> Res {
        let mut v = Velocities {
            entries: &mut self.entries,
            targets: &mut self.targets,
            awake: states,
            late: &mut self.late,
        };
        while let Some(&(s, i)) = self.order.get(*cursor)
            && s < stage
        {
            let row = &mut self.rows[i];
            let (_, h) = row.step_budget(v.entries);
            match pass {
                solver::Pass::Warm => row.warm(&mut v, cfg, h)?,
                solver::Pass::Push => row.solve_velocity(&mut v, true)?,
                solver::Pass::Relax => row.solve_velocity(&mut v, false)?,
                solver::Pass::Finish => {
                    if row.solve_finish(&mut v, cfg, iter)? {
                        self.any_bounced = true;
                    }
                }
                solver::Pass::Propagate => {
                    if row.solve_propagate(&mut v, cfg, h, iter)? {
                        self.any_bounced = true;
                    }
                }
            }
            *cursor += 1;
        }
        Ok(())
    }
    // Integrates articulation poses + FK + coupled joint limits at the rigid Integrate
    // boundary (BEFORE Pass::Relax), then updates row gaps and contact lever arms.
    pub(in crate::world) fn integrate_poses(&mut self, step: u32, states: &[BodyState3d]) -> Res {
        for (e, &target) in self.entries.iter_mut().zip(&self.targets) {
            if !e.sleeping && step < e.steps {
                e.tree.integrate_poses(e.h, target)?;
            }
        }
        let h_late = self.h;
        for (_, v) in &mut self.late {
            v.delta_pos += v.lin_vel * h_late;
            let speed = v.ang_vel.length();
            if speed > 0. {
                v.delta_rot = (Quat::from_axis_angle(v.ang_vel * (1. / speed), speed * h_late)
                    * v.delta_rot)
                    .normalize();
            }
        }
        let awake_len = states.len();
        for &(_, i) in &self.order {
            let r = &mut self.rows[i];
            let mut dp = [Vec3::ZERO; 2];
            for (side, end) in r.ends.iter_mut().enumerate() {
                match end {
                    End::Link {
                        tree,
                        link,
                        point,
                        local_point,
                    } => {
                        let new_pose = self.entries[*tree].tree.link_world_pose(*link)?;
                        let new_p = new_pose.transform_point(*local_point);
                        dp[side] = new_p - *point;
                        *point = new_p;
                    }
                    End::Body {
                        index: Some(idx),
                        arm,
                        local_arm,
                        prev_delta_pos,
                        base_rot,
                        ..
                    } => {
                        let st = if *idx < awake_len {
                            states[*idx]
                        } else {
                            self.late[*idx - awake_len].1
                        };
                        let new_rot = st.delta_rot * *base_rot;
                        let new_arm = new_rot.rotate(*local_arm);
                        dp[side] = (st.delta_pos - *prev_delta_pos) + (new_arm - *arm);
                        *arm = new_arm;
                        *prev_delta_pos = st.delta_pos;
                    }
                    End::Body { index: None, .. } => {}
                }
            }
            r.gap += (dp[0] - dp[1]).dot(r.cache.n);
        }
        Ok(())
    }
    pub(in crate::world) fn commit_substep(
        &mut self,
        cfg: SolverConfig,
        events: &mut StepEvents,
    ) -> Res {
        self.cache.clear();
        for r in &self.rows {
            self.cache.push(r.cache);
            if let Some(([body_a, body_b], approach_speed)) = r.hit
                && r.peak_lambda > 0.
                && solver::meets_hit_event_threshold(cfg, approach_speed)
            {
                let [shape_a, shape_b] = r.cache.key.0;
                events.contacts.push(ContactEvent {
                    body_a,
                    body_b,
                    shape_a,
                    shape_b,
                    kind: ContactEventKind::Hit {
                        normal_impulse: r.peak_lambda,
                        approach_speed,
                    },
                });
            }
        }
        Ok(())
    }
    // Absorb large floating-base root displacements (> 16 m) into high-precision `entry.origin`
    // and evaluate per-tree sleep state once per tick.
    pub(in crate::world) fn finish_tick(
        &mut self,
        dt: f32,
        cfg: SolverConfig,
        gravity: Vec3,
    ) -> Res {
        let pad = cfg.speculative_distance;
        let lin_sq = cfg.sleep_linear_threshold * cfg.sleep_linear_threshold;
        let ang_sq = cfg.sleep_angular_threshold * cfg.sleep_angular_threshold;
        for e in &mut self.entries {
            if e.sleeping {
                continue;
            }
            if e.tree.is_floating() {
                let root_p = e.tree.link_world_pose(0)?.p;
                if root_p.length_squared() > 16.0 * 16.0 {
                    let new_origin = e.origin.add_f32(root_p);
                    finite(valid_pos(new_origin))?;
                    let actual = new_origin.sub_to_f32(e.origin);
                    if actual != Vec3::ZERO {
                        e.origin = new_origin;
                        e.tree.shift_world_origin(actual)?;
                    }
                }
            }
            if cfg.enable_sleeping
                && e.tree.can_sleep(lin_sq, ang_sq)
                && (!e.tree.is_floating() || gravity == Vec3::ZERO || e.supported)
            {
                e.sleep_time = flush_subnormal_f32(e.sleep_time + dt);
                if e.sleep_time >= cfg.sleep_time_threshold {
                    e.sleeping = true;
                    e.tree.zero_velocities();
                }
            } else {
                e.sleep_time = 0.;
            }
            e.refresh_aabb(pad)?;
        }
        Ok(())
    }
}
