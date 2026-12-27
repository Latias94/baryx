//! Scalar rows use the rigid pack's color occupancy and substep clock.
use super::*;
use rollback::reserve;

struct Velocities<'a, P> {
    entries: &'a mut [Entry<P>],
    targets: &'a mut [TreeStep],
    awake: &'a mut [BodyState3d],
    late: &'a mut [(BodyId, BodyState3d, u32)],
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
                model.apply_contact_impulse((link, point), None, p, t)?;
                let m = t + (point - model.link_world_pose(0)?.p).cross(p);
                let TreeStep::Coupled(target) = &mut self.targets[tree] else {
                    return Err(BAD);
                };
                for (x, v) in target.iter_mut().zip([m.x, m.y, m.z, p.x, p.y, p.z]) {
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
    // Link responses are already reduced to a point or angular constraint.
    // Rigid endpoints carry their scaled tensor and linear mass directly.
    fn link_scale(&self, side: usize, angular: bool) -> f32 {
        if matches!(self.ends[side], End::Body { .. }) {
            1.
        } else if angular {
            self.scale.inv_inertia[side]
        } else {
            self.scale.inv_mass[side]
        }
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
            let response = if angular {
                t.paired_angular_response(la, lb, n)
            } else {
                t.paired_impulse_response(la, pa, lb, pb, n)
            }?;
            return Ok(response * self.paired_scale(angular));
        }
        Ok(
            v.inverse(self.ends[0], n, angular)? * self.link_scale(0, angular)
                + v.inverse(self.ends[1], -n, angular)? * self.link_scale(1, angular),
        )
    }
    // Self-collision has a single internal impulse and must preserve momentum.
    fn paired_scale(&self, angular: bool) -> f32 {
        self.link_scale(0, angular) * 0.5 + self.link_scale(1, angular) * 0.5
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
            return v.entries[ta].tree.apply_contact_impulse(
                (la, pa),
                Some((lb, pb)),
                p * self.paired_scale(false),
                t * self.paired_scale(true),
            );
        }
        v.apply(
            self.ends[0],
            p * self.link_scale(0, false),
            t * self.link_scale(0, true),
        )?;
        v.apply(
            self.ends[1],
            -p * self.link_scale(1, false),
            -t * self.link_scale(1, true),
        )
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
            // Both the relative velocity and normal are reversed from canonical order.
            let twist = twist - self.spin_speed;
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
    /// Sets a persistent world-space external wrench (`wrench.angular` torque in `N·m` and
    /// `wrench.linear` force in `N`, about the moving link origin) on an articulation link in
    /// O(1) time without invalidating the ABA cache, recomputing AABBs, or dirtying spatial
    /// queries.
    ///
    /// Wakes a sleeping tree if the wrench changes or is non-zero.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidHandle`] if `link` does not name a live articulation tree and link
    ///   index.
    /// - [`PhysicsError::NonFinite`] if any component of `wrench.linear` or `wrench.angular` is
    ///   `NaN` or infinite.
    pub fn set_articulation_link_external_wrench(
        &mut self,
        link: ArticulationLinkId,
        wrench: SpatialVec6,
    ) -> Res {
        let e = self.s.trees.get_mut(link.0)?;
        let prev = e
            .tree
            .links
            .get(link.1)
            .ok_or(PhysicsError::InvalidHandle)?
            .wrench;
        e.tree.set_external_wrench(link.1, wrench)?;
        let next = e.tree.links[link.1].wrench;
        if next != prev || next.linear != Vec3::ZERO || next.angular != Vec3::ZERO {
            e.wake();
        }
        Ok(())
    }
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
        // The first preflight precedes narrow phase. Only consume fresh rows
        // on the second call, after rigid wake migration and contact rebuild.
        let ready = self.s.trees.rows_ready;
        if ready {
            self.s.trees.rows_ready = false;
            self.s.collect_tree_clocks(cfg)?;
        }
        let t = &mut self.s.trees;
        t.dt = dt;
        if !ready {
            t.sweeps.clear();
            if cfg.enable_dynamic_ccd {
                t.sample_sweeps(true)?;
            }
        }
        t.steps = max_steps;
        if ready {
            t.converge();
        }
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
            let (id, v, _) = self.s.trees.late[i];
            self.wake_body(id)?;
            let j = self.s.slot(id)?.local_index as usize;
            self.s.sets.awake_set.states[j] = v;
        }
        self.s.trees.late.clear();
        Ok(())
    }
}
impl<P: WorldPos3> State<P> {
    // Mirror the rigid connectivity for the callback-only solver interface.
    // Static and kinematic supports do not join independent dynamic islands.
    fn collect_tree_clocks(&mut self, cfg: SolverConfig) -> Res {
        let mut components = ::core::mem::take(&mut self.trees.components);
        components.try_begin_frame(self.slots.len())?;
        for b in &self.sets.awake_set.sims {
            if self.slot(b.id)?.body_type() == BodyType::Dynamic {
                components.try_register_dynamic(b.id.index, true, false)?;
            }
        }
        for p in &self.contacts.pairs {
            if p.sensor.is_none() {
                components.union_dynamic(p.bodies[0].index, p.bodies[1].index);
            }
        }
        for l in &self.links {
            components.union_dynamic(l.desc.body_a.index, l.desc.body_b.index);
        }
        for (a, b) in self.custom.edges(self) {
            components.union_dynamic(a, b);
        }
        components.finalize(false);
        let clocks = &mut self.trees.clocks;
        reserve(clocks, self.slots.len())?;
        clocks.clear();
        clocks.resize(self.slots.len(), 0);
        for b in &self.sets.awake_set.sims {
            if let Some(x) = clocks.get_mut(components.island_root(b.id.index) as usize) {
                *x = (*x).max(cfg.substeps + cfg.extra_substeps.max(b.steps));
            }
        }
        self.trees.components = components;
        Ok(())
    }
    pub(in crate::world) fn prepare_trees(&mut self, step: u32, graph: &ConstraintGraph) -> Res {
        let t = &mut self.trees;
        t.order.clear();
        t.targets.clear();
        t.targets
            .resize(t.entries.len(), TreeStep::Independent(self.gravity));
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
            // A contact discovered mid-frame can join only synchronized clocks.
            // Otherwise defer it until the next common frame boundary.
            if step >= row_steps
                || row_h <= 0.
                || r.ends.iter().any(|end| match end {
                    End::Link { tree, .. } => t.entries[*tree].steps != row_steps,
                    End::Body { id, .. } => {
                        t.clocks
                            .get(t.components.island_root(id.index) as usize)
                            .is_some_and(|&steps| steps != row_steps)
                            || t.late
                                .iter()
                                .any(|(body, _, steps)| body == id && *steps != row_steps)
                    }
                })
            {
                continue;
            }
            let mut owners = [SolverOwner::Rigid(0); 2];
            let mut len = 0;
            for end in &mut r.ends {
                let owner = match end {
                    End::Link { tree, .. } => {
                        t.targets[*tree] = TreeStep::Coupled([0.; 6]);
                        t.entries[*tree].id.solver_owner()
                    }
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
                                t.late.push((*id, BodyState3d::default(), row_steps));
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
        for (e, target) in t.entries.iter_mut().zip(&mut t.targets) {
            if let TreeStep::Coupled(momentum) = target {
                *momentum = e.tree.begin_contacts(e.h, self.gravity)?;
            }
        }
        Ok(())
    }
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn has_bounce(&self) -> bool {
        self.rows.iter().any(|r| r.bounce > 0.0)
    }
    // Monotone max propagation over both kinds of vertex. The number of
    // distinct budgets is finite, so the fixed point is order independent.
    fn converge(&mut self) {
        loop {
            let mut changed = false;
            for row in &self.rows {
                let (mut steps, _) = row.step_budget(&self.entries);
                for end in row.ends {
                    if let End::Body { id, .. } = end
                        && let Some(x) = self
                            .clocks
                            .get(self.components.island_root(id.index) as usize)
                    {
                        steps = steps.max(*x);
                    }
                }
                if steps == 0 {
                    continue;
                }
                for end in row.ends {
                    match end {
                        End::Link { tree, .. } => {
                            let e = &mut self.entries[tree];
                            if e.steps < steps {
                                changed = true;
                                e.steps = steps;
                                e.h = self.dt / steps as f32;
                            }
                        }
                        End::Body { id, .. } => {
                            if let Some(x) = self
                                .clocks
                                .get_mut(self.components.island_root(id.index) as usize)
                                && *x < steps
                            {
                                changed = true;
                                *x = steps;
                            }
                        }
                    }
                }
                self.steps = self.steps.max(steps);
            }
            if !changed {
                break;
            }
        }
    }
    pub(in crate::world) fn sync_connected_budgets(
        &mut self,
        cfg: SolverConfig,
        g: &mut PersistentIslandGraph,
    ) {
        loop {
            for r in &self.rows {
                for end in r.ends {
                    if let End::Body { id, .. } = end
                        && let Some(island) = g.island_of(id.index)
                        && let Some((_, _, extra, _)) = g.state(island)
                        && let Some(x) = self
                            .clocks
                            .get_mut(self.components.island_root(id.index) as usize)
                    {
                        *x = (*x).max(cfg.substeps + extra);
                    }
                }
            }
            let mut changed = false;
            self.converge();
            self.sync_body_budgets(cfg, |body, extra| {
                if let Some(id) = g.island_of(body.index)
                    && let Some((awake, time, old, iters)) = g.state(id)
                    && extra > old
                {
                    g.set_state(id, awake, time, extra, iters);
                    changed = true;
                }
            });
            if !changed {
                break;
            }
        }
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
                match target {
                    TreeStep::Independent(gravity) => e.tree.advance_interval(e.h, gravity, 1)?,
                    TreeStep::Coupled(momentum) => e.tree.integrate_poses(e.h, momentum)?,
                }
            }
        }
        if !self.sweeps.is_empty() {
            self.sample_sweeps(false)?;
        }
        for (_, v, steps) in &mut self.late {
            if step >= *steps {
                continue;
            }
            let h_late = self.dt / *steps as f32;
            v.delta_pos += v.lin_vel * h_late;
            solver::integrate_rotation(v, h_late, false);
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

#[cfg(test)]
mod coupling_oracles {
    use super::*;
    use crate::{Base, LinkBody, World3d};
    fn ball(r: f32) -> ShapeDesc3d {
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
    }
    fn world() -> World3d {
        World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 1,
                enable_sleeping: false,
                enable_dynamic_ccd: true,
                ..Default::default()
            },
        )
        .unwrap()
    }
    #[test]
    fn late_wake_caps_rotation_and_skips_nonfinite_speed() {
        let mut trees = Trees::<Vec3> {
            dt: 1.,
            ..Default::default()
        };
        for speed in [100., f32::MAX, f32::INFINITY] {
            trees.late.push((
                BodyId::NULL,
                BodyState3d {
                    ang_vel: Vec3::new(speed, 0., 0.),
                    ..Default::default()
                },
                1,
            ));
        }
        trees.integrate_poses(0, &[]).unwrap();
        assert!((trees.late[0].1.delta_rot.rotate(Vec3::Y) - Vec3::Z).length() < 1e-5);
        assert!((trees.late[1].1.delta_rot.rotate(Vec3::Y) - Vec3::Z).length() < 1e-5);
        assert_eq!(trees.late[2].1.delta_rot, Quat::IDENTITY);
    }
    #[test]
    fn p1_12_tree_island_tree_fixed_point() {
        let mut w = world();
        for x in [0., 2., 4.] {
            let tree = ArticulationTree::new(
                Base::Fixed,
                Transform3 {
                    p: Vec3::X * x,
                    q: Quat::IDENTITY,
                },
            )
            .unwrap();
            let id = w.create_articulation(tree).unwrap();
            let link = w.articulation_link(id, 0).unwrap();
            w.attach_articulation_shape(link, ball(0.5)).unwrap();
        }
        let bodies = [1., 3.].map(|x| {
            let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::X * x)).unwrap();
            w.attach_shape(b, ball(0.5)).unwrap();
            b
        });
        w.step(0.0125).unwrap();
        let g = &mut w.islands;
        let ids = bodies.map(|b| g.island_of(b.index).unwrap());
        assert_ne!(ids[0], ids[1]);
        g.set_state(ids[1], true, 0., 4, 2);
        let t = &mut w.s.trees;
        assert_eq!(t.rows.len(), 4);
        t.sync_connected_budgets(w.s.config, g);
        assert_eq!(t.steps, 5);
        for e in &t.entries {
            assert_eq!(e.steps, 5);
            assert_eq!(e.h, 0.0125 / 5.);
        }
        for id in ids {
            assert_eq!(g.state(id).unwrap().2, 4);
        }
        assert_eq!(g.state(ids[1]).unwrap().3, 2);
    }
    #[test]
    fn p2_6_ccd_link_sweeps_include_crossing_and_offset_rotation() {
        for rotating in [false, true] {
            let mut w = world();
            let start = Transform3 {
                p: if rotating { Vec3::ZERO } else { -Vec3::Y },
                q: Quat::IDENTITY,
            };
            let mut tree = ArticulationTree::new(
                Base::Floating(LinkBody::from_diagonal(1.25, Vec3::ZERO, Vec3::splat(0.75))),
                start,
            )
            .unwrap();
            let v = if rotating {
                SpatialVec6 {
                    linear: Vec3::ZERO,
                    angular: Vec3::Z * (60. * ::core::f32::consts::PI),
                }
            } else {
                SpatialVec6 {
                    linear: Vec3::Y * 120.,
                    angular: Vec3::ZERO,
                }
            };
            tree.set_base_state(start, v).unwrap();
            let id = w.create_articulation(tree).unwrap();
            let l = w.articulation_link(id, 0).unwrap();
            let mut d = ball(0.1);
            if rotating {
                d.local_transform.p = Vec3::X;
            }
            let local = d.local_transform;
            w.attach_articulation_shape(l, d).unwrap();
            w.step(1. / 60.).unwrap();
            let center = if rotating { Vec3::Y } else { Vec3::ZERO };
            let extent = Vec3::splat(0.125);
            let area = Aabb3::new(center - extent, center + extent);
            assert!(!area.intersects(w.s.trees.entries[0].cached_aabb));
            let origin = Vec3::new(0.25, -0.375, 0.125);
            let mut seen = 0;
            w.s.trees
                .ccd_link_sweeps(area, origin.to_dvec3(), |link, _, _, a, b| {
                    seen += 1;
                    assert_eq!(link, l);
                    assert_eq!(a.p, (start * local).p - origin);
                    assert_eq!(a.q, start.q);
                    let end = w.articulation_link_pose(l)?;
                    assert_eq!(b.q, end.q);
                    assert!((b.p - (end.p + end.q.rotate(local.p) - origin)).length() < 1e-6);
                    if !rotating {
                        assert_eq!(b.p, Vec3::Y - origin);
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(seen, 1);
        }
    }
}
