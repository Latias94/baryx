//! Scalar rows use the rigid pack's color occupancy and substep clock.
use super::*;
use rollback::reserve;

impl<P> Entry<P> {
    pub(super) fn quarantine(&mut self, events: &mut StepEvents) {
        if self.quarantined {
            return;
        }
        self.tree.restore_step_checkpoint();
        self.tree.zero_velocities();
        self.tree.clear_wrenches();
        self.quarantined = true;
        events.quarantined.push(QuarantineEvent {
            body_id: self.id.body(),
            reason: PhysicsError::NonFinite,
        });
    }
}

pub(super) fn numerical_tree_error(error: PhysicsError) -> bool {
    matches!(
        error,
        PhysicsError::NonFinite | PhysicsError::InvalidParameter
    )
}

impl<P: WorldPos3> Trees<P> {
    // CCD runs after pose integration. Keep the committed pose and any earlier
    // successful CCD hits when a later contact fails.
    pub(in crate::world) fn solve_ccd_contact(
        &mut self,
        id: ArticulationLinkId,
        time: f32,
        lever: Vec3,
        events: &mut StepEvents,
        solve: impl FnOnce(&mut ArticulationTree, Vec3) -> Res<Option<Vec3>>,
    ) -> Res<bool> {
        let index = self.index(id.0)?;
        let e = &mut self.entries[index];
        if e.quarantined {
            return Ok(false);
        }
        e.tree.checkpoint_step();
        let path = self.motions.get_mut(index).filter(|m| m.steps() > 0);
        let result = (|| {
            if let Some(path) = path.as_deref() {
                path.commit_at(&mut e.tree, time)?;
            }
            if let Some(impulse) = solve(&mut e.tree, lever)? {
                let pivot = e.tree.link_world_pose(id.1)?.p;
                e.tree
                    .apply_external_impulse(id.1, pivot, impulse, lever.cross(impulse))?;
                if let Some(path) = path {
                    path.stop.get_or_insert(time);
                }
                self.links_dirty = true;
                e.wake();
                return Ok(true);
            }
            if path.is_some() {
                e.tree.restore_step_checkpoint();
            }
            // A successful probe with zero effective mass committed no impulse.
            Ok(false)
        })();
        match result {
            Err(error) if numerical_tree_error(error) => {
                e.quarantine(events);
                Ok(false)
            }
            Err(error) => {
                e.tree.restore_step_checkpoint();
                Err(error)
            }
            other => other,
        }
    }
}

struct Velocities<'a, P> {
    entries: &'a mut [Entry<P>],
    targets: &'a mut [TreeStep],
    awake: &'a mut [BodyState3d],
    late: &'a mut [(BodyId, BodyState3d, u32)],
    failed_tree: Option<usize>,
}
impl<P: WorldPos3> Velocities<'_, P> {
    fn check_tree<T>(&mut self, tree: usize, result: Res<T>) -> Res<T> {
        if matches!(&result, Err(e) if numerical_tree_error(*e)) {
            self.failed_tree = Some(tree);
        }
        result
    }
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
                tree, link, arm, ..
            } => {
                let t = &self.entries[tree].tree;
                let result = if angular {
                    t.link_velocity(link).map(|v| v.angular)
                } else {
                    t.velocity_at_arm(link, arm)
                };
                self.check_tree(tree, result)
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
                tree, link, arm, ..
            } => {
                let t = &mut self.entries[tree].tree;
                let result = t.contact_response((link, arm), None, n, angular);
                self.check_tree(tree, result)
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
                tree, link, arm, ..
            } => {
                let model = &mut self.entries[tree].tree;
                let result = model
                    .apply_contact_impulse((link, arm), None, p, t)
                    .and_then(|_| model.link_world_pose(0));
                let root = self.check_tree(tree, result)?.p;
                let pivot = self.entries[tree].tree.link_world_pose(link)?.p;
                self.targets[tree].add_load(pivot, root, arm, p, t)?;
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
    fn normal_speed<P: WorldPos3>(
        &self,
        entries: &mut [Entry<P>],
        awake_states: &[BodyState3d],
        late: &[(BodyId, BodyState3d, u32)],
        events: &mut StepEvents,
    ) -> Res<f32> {
        let count = awake_states.len();
        let mut incoming = [Vec3::ZERO; 2];
        for (value, end) in incoming.iter_mut().zip(self.ends) {
            *value = match end {
                End::Link {
                    tree, link, arm, ..
                } => {
                    let e = &mut entries[tree];
                    match e.tree.velocity_at_arm(link, arm) {
                        Ok(v) => v,
                        Err(error) if numerical_tree_error(error) => {
                            e.quarantine(events);
                            Vec3::ZERO
                        }
                        Err(error) => return Err(error),
                    }
                }
                End::Body {
                    index: Some(idx),
                    arm,
                    ..
                } => {
                    let state = if idx < count {
                        awake_states[idx]
                    } else {
                        late[idx - count].1
                    };
                    state.lin_vel + state.ang_vel.cross(arm)
                }
                _ => Vec3::ZERO,
            };
        }
        Ok((incoming[0] - incoming[1]).dot(self.cache.n))
    }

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
                arm: pa,
                ..
            },
            End::Link {
                tree: tb,
                link: lb,
                arm: pb,
                ..
            },
        ] = self.ends
            && ta == tb
        {
            let t = &mut v.entries[ta].tree;
            let response = t.contact_response((la, pa), Some((lb, pb)), n, angular);
            return Ok(v.check_tree(ta, response)? * self.paired_scale(angular));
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
                arm: pa,
                ..
            },
            End::Link {
                tree: tb,
                link: lb,
                arm: pb,
                ..
            },
        ] = self.ends
            && ta == tb
        {
            // Self-collision is internal to tree `ta`: equal-and-opposite impulses
            // at the same contact point preserve total tree momentum automatically.
            let result = v.entries[ta].tree.apply_contact_impulse(
                (la, pa),
                Some((lb, pb)),
                p * self.paired_scale(false),
                t * self.paired_scale(true),
            );
            return v.check_tree(ta, result);
        }
        // Independent trees have distinct ABA scratch. Stage both solves and
        // both momentum targets before publishing either side of the row.
        if let [End::Link { tree: a, .. }, End::Link { tree: b, .. }] = self.ends {
            let mut targets = [v.targets[a], v.targets[b]];
            for (side, end) in self.ends.iter().enumerate() {
                if let End::Link {
                    tree, link, arm, ..
                } = *end
                {
                    let sign = if side == 0 { 1. } else { -1. };
                    let j = p * (sign * self.link_scale(side, false));
                    let k = t * (sign * self.link_scale(side, true));
                    let model = &mut v.entries[tree].tree;
                    let result = model.stage_contact((link, arm), None, j, k).and_then(|()| {
                        targets[side].add_load(
                            model.link_world_pose(link)?.p,
                            model.link_world_pose(0)?.p,
                            arm,
                            j,
                            k,
                        )
                    });
                    v.check_tree(tree, result)?;
                }
            }
            for (tree, target) in [a, b].into_iter().zip(targets) {
                v.entries[tree].tree.commit_contact();
                v.targets[tree] = target;
            }
            return Ok(());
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
        let speed = solver::policy::link_impact_speed(vn, self.force_delta);
        if !solver::policy::can_bounce(speed, cfg) || self.gap + vn * h > 0.0 {
            return Ok(false);
        }
        let k = self.inverse(v, n, false)?;
        if k <= 0.0 || !k.is_finite() {
            return Ok(false);
        }
        let dp = flush_subnormal_f32(solver::policy::link_bounce_delta(vn, self.bounce, speed) / k);
        if dp <= 0.0 || !dp.is_finite() {
            return Ok(false);
        }
        self.apply(v, n * dp, Vec3::ZERO)?;
        // Propagation precedes warm starting. The cached load was never applied.
        self.extra_load += dp;
        self.propagate_lambda = flush_subnormal_f32(self.propagate_lambda + dp);
        if let Some((_, approach)) = &mut self.hit {
            *approach = max_f32(*approach, speed);
        }
        self.cache.lambda = 0.0;
        self.cache.tangent = Vec3::ZERO;
        self.cache.angular = Vec3::ZERO;
        self.bounced = true;
        Ok(true)
    }
    fn solve_velocity<P: WorldPos3>(
        &mut self,
        v: &mut Velocities<'_, P>,
        cfg: SolverConfig,
        push: bool,
    ) -> Res {
        if !push && self.gap > 0. && self.cache.lambda == 0. && self.propagate_lambda == 0. {
            return Ok(());
        }
        let n = self.cache.n;
        let k = self.inverse(v, n, false)?;
        if k <= 0. {
            self.cache.lambda = 0.;
            self.cache.tangent = Vec3::ZERO;
            self.cache.angular = Vec3::ZERO;
            return Ok(());
        }
        let old = self.cache.lambda;
        let new = solver::policy::link_load(
            self.soft,
            cfg,
            self.cache.last_h,
            self.gap,
            self.relative(v, false)?.dot(n),
            k,
            old,
            push,
        );
        finite(new.is_finite())?;
        self.apply(v, n * (new - old), Vec3::ZERO)?;
        self.cache.lambda = new;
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
                && solver::policy::can_bounce(self.incoming, cfg)
                && self.bounce > 0.
            {
                let target_v = self.incoming * self.bounce;
                let vn = self.relative(v, false)?.dot(n);
                if vn < target_v {
                    let k = self.inverse(v, n, false)?;
                    if k > 0. {
                        let delta = (target_v - vn) / k;
                        self.apply(v, n * delta, Vec3::ZERO)?;

                        self.extra_load += self.cache.lambda + delta;
                        self.applied_tangent += self.cache.tangent;
                        self.applied_angular += self.cache.angular;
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
                    self.extra_load += delta;
                    self.apply(v, n * delta, Vec3::ZERO)?;
                }
            }
        }
        if cfg.enable_restitution_propagation && self.propagate_lambda > 0.0 {
            if self.cache.lambda <= 0.0 {
                self.applied_tangent += self.cache.tangent;
                self.applied_angular += self.cache.angular;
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
        let i = self.s.trees.live_link(link)?;
        let e = &mut self.s.trees.entries[i];
        let prev = e.tree.wrenches[link.1];
        e.tree.set_external_wrench(link.1, wrench)?;
        let next = e.tree.wrenches[link.1];
        if next != prev || next.linear != Vec3::ZERO || next.angular != Vec3::ZERO {
            e.wake();
        }
        Ok(())
    }
    pub(in crate::world) fn preflight_trees(&mut self, dt: f32, first: bool) -> Res {
        self.s.trees.late.clear();
        let cfg = self.s.config;
        let base = cfg.substeps + cfg.extra_substeps;
        let gravity = self.s.gravity;
        let mut max_steps = 0u32;
        reserve(&mut self.events.quarantined, self.s.trees.entries.len())?;
        if first {
            self.s.trees.solved.clear();
        }
        for e in &mut self.s.trees.entries {
            e.supported = false;
            if e.sleeping || e.quarantined {
                e.steps = 0;
                e.h = 0.;
                continue;
            }
            let split = match e.tree.subdivisions(dt / base as f32, gravity) {
                Ok(split) => split as u32,
                Err(error) if numerical_tree_error(error) => {
                    e.tree.checkpoint_step();
                    e.quarantine(&mut self.events);
                    e.steps = 0;
                    continue;
                }
                Err(error) => return Err(error),
            };
            e.steps = base * split;
            e.h = dt / e.steps as f32;
            max_steps = max_steps.max(e.steps);
        }
        // The first preflight precedes narrow phase. Only consume fresh rows
        // on the second call, after rigid wake migration and contact rebuild.
        let ready = self.s.trees.rows_ready;
        if ready {
            self.s.trees.rows_ready = false;
        }
        let t = &mut self.s.trees;
        t.dt = dt;
        if !ready {
            t.sampling = cfg.enable_dynamic_ccd || !self.s.passage.surfaces.is_empty();
            if t.sampling {
                t.sample_sweeps(None)?;
            }
        }
        t.steps = max_steps;
        reserve(&mut t.targets, t.entries.len())?;
        Ok(())
    }
    pub(in crate::world) fn wake_tree_contacts(&mut self) -> Res {
        self.broad.wakes.clear();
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
                    self.broad.wakes.bodies.push(id);
                }
            }
        }
        self.preflight_wakes()?;
        self.commit_wakes()
    }
    // Late arrivals use scratch velocities until the verified rigid pack releases
    // its dense indices. Migrate their islands before CCD and sleep evaluation.
    pub(in crate::world) fn commit_tree_wakes(&mut self) -> Res {
        if self.s.trees.late.is_empty() {
            return Ok(());
        }
        self.broad.wakes.clear();
        self.broad
            .wakes
            .bodies
            .extend(self.s.trees.late.iter().map(|(id, _, _)| *id));
        self.preflight_wakes()?;
        self.commit_wakes()?;
        let start = self
            .s
            .trees
            .transaction
            .rigid
            .len()
            .saturating_sub(self.s.trees.late.len());
        for &(id, v, _) in &self.s.trees.late {
            let j = self.s.slot(id)?.local_index as usize;
            self.s.trees.transaction.publish_late(start, j);
            self.s.sets.awake_set.states[j] = v;
        }
        self.s.trees.late.clear();
        Ok(())
    }
}
impl<P: WorldPos3> Trees<P> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::world) fn prepare_trees(
        &mut self,
        step: u32,
        graph: &ConstraintGraph,
        custom: &Custom,
        rigid: &RigidBodies<'_, P>,
        awake_states: &[BodyState3d],
        budgets: &[solver::Budget],
        gravity: Vec3,
        events: &mut StepEvents,
    ) -> Res {
        let t = self;
        if step == 0 {
            t.hit_start = events.contacts.len();
            t.completed.clear();
        }
        for e in &mut t.entries {
            if !e.sleeping && !e.quarantined && step < e.steps {
                e.tree.checkpoint_step();
            }
        }
        t.order.clear();
        t.targets.clear();
        t.targets
            .resize(t.entries.len(), TreeStep::Independent(gravity));
        t.keep_awake.resize(t.entries.len(), false);
        if step == 0 {
            t.keep_awake.fill(false);
        }
        for (tree, prevent) in custom.active_trees(step) {
            t.targets[tree] = TreeStep::Coupled([0.; 6]);
            t.keep_awake[tree] |= prevent;
        }
        t.any_bounced = false;
        reserve(&mut t.order, t.rows.len())?;
        reserve(&mut t.cache, t.rows.len())?;
        if !t.rows.is_empty() {
            graph.copy_into(&mut t.graph);
        }
        t.late
            .try_reserve(t.rows.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let count = awake_states.len();
        for (i, r) in t.rows.iter_mut().enumerate() {
            let (row_steps, row_h) = r.step_budget(&t.entries);
            // A contact discovered mid-frame can join only synchronized clocks.
            // Otherwise defer it until the next common frame boundary.
            if step >= row_steps
                || row_h <= 0.
                || r.ends.iter().any(|end| match end {
                    End::Link { tree, .. } => {
                        t.entries[*tree].quarantined || t.entries[*tree].steps != row_steps
                    }
                    End::Body { id, .. } => {
                        rigid
                            .slots
                            .get(id.index as usize)
                            .and_then(|slot| {
                                (slot.set_index == SET_AWAKE)
                                    .then(|| budgets[slot.local_index as usize].steps)
                            })
                            .is_some_and(|steps| steps != row_steps)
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
                        let slot = *rigid.slots.get(id.index as usize).ok_or(BAD)?;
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
            let vn = r.normal_speed(&mut t.entries, awake_states, &t.late, events)?;
            r.incoming = max_zero_f32(-vn);
            r.force_delta = vn;
            r.propagate_lambda = 0.;
            r.bounced = false;
            r.cache.last_h = row_h;
            // Nominal masses select compliance only. The actual solve uses ABA.
            let mass = |end| -> Res<f32> {
                Ok(match end {
                    End::Link { tree, link, .. } => {
                        let model = &t.entries[tree].tree;
                        if link == 0 && !model.is_floating() {
                            0.
                        } else {
                            1. / model.links[link].inertia.0[3][3] as f32
                        }
                    }
                    End::Body { id, .. } => rigid.sim(rigid.slot(id)?).inv_mass,
                })
            };
            let [a, b] = r.ends;
            let (a, b) = (mass(a)?, mass(b)?);
            r.soft = solver::policy::pair_softness(
                solver::policy::contact_softness(rigid.config, row_h),
                a == 0. || b == 0.,
                a,
                b,
                rigid.config.contact_hertz,
            );
            if rigid.config.enable_warm_starting
                && r.scale.is_identity()
                && let Ok(k) = t.cache.binary_search_by_key(&r.cache.key, |c| c.key)
                && t.cache[k].last_h > 0.
                && t.cache[k].n.dot(r.cache.n) > 0.99
            {
                let old = t.cache[k];
                let scale = solver::policy::warm_scale(row_h, old.last_h);
                let lambda = old.lambda * scale;
                r.cache.lambda = lambda;
                r.cache.tangent = capped(
                    (old.tangent - r.cache.n * old.tangent.dot(r.cache.n)) * scale,
                    r.friction * lambda,
                );
                r.cache.angular = old.angular * scale;
            }
        }
        t.transaction.begin(
            t.entries.len(),
            count + t.late.len(),
            &t.rows,
            &t.order,
            custom,
            step,
        );
        t.order.sort_unstable();
        for (e, target) in t.entries.iter_mut().zip(&mut t.targets) {
            if !e.quarantined
                && let TreeStep::Coupled(momentum) = target
            {
                match e.tree.begin_contacts(e.h, gravity) {
                    Ok(value) => *momentum = value,
                    Err(error) if numerical_tree_error(error) => e.quarantine(events),
                    Err(error) => return Err(error),
                }
            }
        }
        for i in 0..t.entries.len() {
            if t.entries[i].quarantined && matches!(t.targets[i], TreeStep::Coupled(_)) {
                t.transaction
                    .rollback(i, &mut t.entries, &mut [], &mut t.late);
            }
        }
        Ok(())
    }
    // Sample before the first propagation pass, once both ABA and rigid forces
    // have been integrated and before any row can transfer momentum.
    pub(in crate::world) fn measure_force_delta(
        &mut self,
        states: &[BodyState3d],
        events: &mut StepEvents,
    ) -> Res {
        for &(_, i) in &self.order {
            let row = &mut self.rows[i];
            if row.bounce > 0. {
                row.force_delta =
                    row.normal_speed(&mut self.entries, states, &self.late, events)?
                        - row.force_delta;
            }
        }
        Ok(())
    }
    pub(in crate::world) fn has_bounce(&self) -> bool {
        self.rows.iter().any(|r| r.bounce > 0.0)
    }
    // Monotone max propagation over both kinds of vertex. The number of
    // distinct budgets is finite, so the fixed point is order independent.
    pub(in crate::world) fn sync_connected_budgets(
        &mut self,
        cfg: SolverConfig,
        budgets: &mut solver::SolveBudgets,
        slots: &PagedCowVec<BodySlot, 256>,
    ) {
        let awake = |id: BodyId| {
            slots
                .get(id.index as usize)
                .filter(|s| s.set_index == SET_AWAKE)
                .map(|s| s.local_index as usize)
        };
        loop {
            let mut changed = false;
            for row in &self.rows {
                let (mut steps, _) = row.step_budget(&self.entries);
                for end in row.ends {
                    if let End::Body { id, .. } = end
                        && let Some(i) = awake(id)
                    {
                        steps = steps.max(cfg.substeps + budgets.get(i).0);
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
                            if let Some(i) = awake(id) {
                                changed |= budgets.raise(i, steps - cfg.substeps, 0);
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
    #[allow(clippy::too_many_arguments)]
    pub(in crate::world) fn run_until(
        &mut self,
        cursor: &mut usize,
        stage: usize,
        states: &mut [BodyState3d],
        cfg: SolverConfig,
        pass: solver::Pass,
        iter: u32,
        events: &mut StepEvents,
    ) -> Res {
        let mut v = Velocities {
            entries: &mut self.entries,
            targets: &mut self.targets,
            awake: states,
            late: &mut self.late,
            failed_tree: None,
        };
        while let Some(&(s, i)) = self.order.get(*cursor)
            && s < stage
        {
            let row = &mut self.rows[i];
            *cursor += 1;
            if row
                .ends
                .iter()
                .any(|end| matches!(end, End::Link { tree, .. } if v.entries[*tree].quarantined || self.transaction.blocked(*tree)))
            {
                continue;
            }
            for end in row.ends {
                if let End::Body { index: Some(i), .. } = end
                    && end.is_movable()
                {
                    self.transaction.rigid[i].get_or_insert(*v.state(i));
                }
            }
            let (_, h) = row.step_budget(v.entries);
            let result = match pass {
                solver::Pass::Warm => row.warm(&mut v, cfg, h).map(|()| false),
                solver::Pass::Push => row.solve_velocity(&mut v, cfg, true).map(|()| false),
                solver::Pass::Relax => row.solve_velocity(&mut v, cfg, false).map(|()| false),
                solver::Pass::Finish => row.solve_finish(&mut v, cfg, iter),
                solver::Pass::Propagate => row.solve_propagate(&mut v, cfg, h, iter),
            };
            match result {
                Ok(bounced) => self.any_bounced |= bounced,
                Err(error) if numerical_tree_error(error) => {
                    if let Some(tree) = v.failed_tree.take() {
                        v.entries[tree].quarantine(events);
                        self.transaction.rollback(tree, v.entries, v.awake, v.late);
                        continue;
                    } else {
                        for end in row.ends {
                            if let End::Body { index: Some(i), .. } = end
                                && end.is_movable()
                            {
                                *v.state(i) = BodyState3d {
                                    flags: 1,
                                    ..Default::default()
                                };
                            }
                        }
                    }
                    row.cache.lambda = 0.;
                    row.cache.tangent = Vec3::ZERO;
                    row.cache.angular = Vec3::ZERO;
                    row.hit = None;
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    // Integrates articulation poses + FK + coupled joint limits at the rigid Integrate
    // boundary (BEFORE Pass::Relax), then updates row gaps and contact lever arms.
    pub(in crate::world) fn integrate_poses(
        &mut self,
        step: u32,
        states: &mut [BodyState3d],
        events: &mut StepEvents,
    ) -> Res {
        for (tree, (e, &target)) in self.entries.iter_mut().zip(&self.targets).enumerate() {
            if !e.sleeping && !e.quarantined && step < e.steps && !self.transaction.blocked(tree) {
                let result = match target {
                    TreeStep::Independent(gravity) => e.tree.advance_interval(e.h, gravity, 1),
                    TreeStep::Coupled(momentum) => e.tree.integrate_poses(e.h, momentum),
                };
                match result {
                    Ok(()) => {
                        if !self.links_dirty && !e.shapes.is_empty() {
                            self.links_dirty = e.tree.poses_changed_since_checkpoint();
                        }
                    }
                    Err(error) if numerical_tree_error(error) => {
                        e.quarantine(events);
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        for tree in 0..self.entries.len() {
            if self.entries[tree].quarantined && !self.transaction.blocked(tree) {
                self.transaction
                    .rollback(tree, &mut self.entries, states, &mut self.late);
            }
        }
        if self.sampling {
            self.sample_sweeps(Some(step))?;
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
                        arm,
                        local_arm,
                        pivot,
                    } => {
                        let pose = self.entries[*tree].tree.link_world_pose(*link)?;
                        let next = pose.q.rotate(*local_arm);
                        dp[side] = (pose.p - *pivot) + (next - *arm);
                        *pivot = pose.p;
                        *arm = next;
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
    // Later islands can regather a finished manifold with zero loads. Only
    // rows prepared for this substep have a clock and can publish a result.
    fn can_publish(&self, row: &Row) -> bool {
        row.cache.last_h > 0.
            && row.ends.iter().all(|end| match end {
                End::Link { tree, .. } => {
                    !self.entries[*tree].quarantined && !self.transaction.blocked(*tree)
                }
                End::Body { .. } => true,
            })
    }
    pub(in crate::world) fn commit_substep(
        &mut self,
        step: u32,
        steps: u32,
        events: &mut StepEvents,
    ) -> Res {
        self.cache.clear();
        for r in &self.rows {
            if !self.can_publish(r) {
                continue;
            }
            // Keep the live row clock for publication, but never seed a later
            // identity solve with an impulse computed using scaled mobility.
            let mut warm = r.cache;
            if !r.scale.is_identity() {
                warm.last_h = 0.;
            }
            if step + 1 < steps && step + 1 == r.step_budget(&self.entries).0 {
                // Keep finished rows apart from the warm starts for the next substep.
                self.completed
                    .try_reserve(1)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                self.completed.push(warm);
            } else {
                self.cache.push(warm);
            }
            let normal_impulse = r.cache.lambda + r.extra_load;
            if let Some(([body_a, body_b], approach_speed)) = r.hit
                && normal_impulse > 0.
            {
                let [shape_a, shape_b] = r.cache.key.0;
                events.contacts.push(ContactEvent {
                    body_a,
                    body_b,
                    shape_a,
                    shape_b,
                    kind: ContactEventKind::Hit {
                        normal_impulse,
                        approach_speed,
                    },
                });
            }
        }
        if step + 1 == steps && !self.completed.is_empty() {
            let total = self.cache.len() + self.completed.len();
            reserve(&mut self.cache, total)?;
            self.cache.append(&mut self.completed);
            self.cache.sort_unstable_by_key(|c| c.key);
        }
        Ok(())
    }
    pub(in crate::world) fn failed_pair(&self, bodies: [BodyId; 2]) -> bool {
        bodies.into_iter().any(|id| {
            id.generation & 1 == 0
                && self
                    .index(ArticulationId(id.index, !id.generation))
                    .is_ok_and(|i| self.entries[i].quarantined || self.transaction.blocked(i))
        })
    }
    pub(in crate::world) fn collect_solved(&self, cache: &mut hooks::HookCache) {
        for &(shapes, bodies, patch, impulse) in &self.solved {
            if !self.failed_pair(bodies) {
                cache.record(shapes, bodies, patch, false, impulse);
            }
        }
    }
    pub(in crate::world) fn capture_solved(&mut self) {
        if self.pairs_emitted == 0
            || !self
                .bounds
                .as_ref()
                .is_some_and(|b| b.edits.reports_solved())
        {
            return;
        }
        // Rows are sorted by canonical pair, primitive, then feature. Restore the
        // original manifold slots even when individual points were disabled.
        for group in self
            .rows
            .chunk_by(|a, b| a.cache.key.0 == b.cache.key.0 && a.cache.key.1 == b.cache.key.1)
        {
            let first = &group[0];
            if !first.report_solved || !self.can_publish(first) {
                continue;
            }
            let bodies = first.ends.map(|end| match end {
                End::Link { tree, .. } => self.entries[tree].id.body(),
                End::Body { id, .. } => id,
            });
            let mut result = ContactImpulse3d {
                normal: -first.cache.n,
                point_loads: [0.; 4],
                load: 0.,
                friction: Vec3::ZERO,
                rolling: Vec3::ZERO,
                twist: 0.,
            };
            for row in group {
                result.point_loads[row.point_index] = row.cache.lambda + row.extra_load;
                result.friction -= row.applied_tangent + row.cache.tangent;
                let angular = row.applied_angular + row.cache.angular;
                let twist = angular.dot(row.cache.n);
                result.twist += twist;
                result.rolling -= angular - row.cache.n * twist;
            }
            result.load = result.point_loads.iter().sum();
            if result.load > 0. || group.iter().any(|row| row.gap <= 0.) {
                // One notification per patch, accumulated in substep order even
                // when the patch vanishes before the final substep.
                let shapes = first.cache.key.0;
                let patch = first.cache.key.1 as usize;
                match self
                    .solved
                    .binary_search_by_key(&(shapes, patch), |r| (r.0, r.2))
                {
                    Ok(i) => {
                        let total = &mut self.solved[i].3;
                        for (dst, load) in total.point_loads.iter_mut().zip(result.point_loads) {
                            *dst += load;
                        }
                        total.load = total.point_loads.iter().sum();
                        total.friction += result.friction;
                        total.rolling += result.rolling;
                        total.twist += result.twist;
                    }
                    Err(i) => self.solved.insert(i, (shapes, bodies, patch, result)),
                }
            }
        }
    }
    pub(in crate::world) fn dedup_hits(&self, cfg: SolverConfig, events: &mut StepEvents) {
        let contacts = &mut events.contacts;
        let hits = &mut contacts[self.hit_start..];
        hits.sort_unstable_by(|a, b| {
            let hit = |e: &ContactEvent| match e.kind {
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => (normal_impulse, approach_speed),
                _ => (0., 0.),
            };
            let a_hit = hit(a);
            let b_hit = hit(b);
            (a.shape_a, a.shape_b)
                .cmp(&(b.shape_a, b.shape_b))
                .then(b_hit.0.total_cmp(&a_hit.0))
                .then(b_hit.1.total_cmp(&a_hit.1))
        });
        let mut end = self.hit_start;
        for i in self.hit_start..contacts.len() {
            let e = contacts[i];
            if self.failed_pair([e.body_a, e.body_b]) {
                continue;
            }
            if end == self.hit_start
                || (e.shape_a, e.shape_b) != (contacts[end - 1].shape_a, contacts[end - 1].shape_b)
            {
                contacts[end] = e;
                end += 1;
            } else if let (
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                },
                ContactEventKind::Hit {
                    normal_impulse: load,
                    approach_speed: speed,
                },
            ) = (&mut contacts[end - 1].kind, e.kind)
            {
                *normal_impulse += load;
                *approach_speed = max_f32(*approach_speed, speed);
            }
        }
        let mut i = self.hit_start;
        for j in self.hit_start..end {
            if let ContactEventKind::Hit { approach_speed, .. } = contacts[j].kind
                && !solver::meets_hit_event_threshold(cfg, approach_speed)
            {
                continue;
            }
            contacts[i] = contacts[j];
            i += 1;
        }
        contacts.truncate(i);
    }

    pub(in crate::world) fn restored_rigids(&self) -> &[usize] {
        &self.transaction.restored
    }
    // Absorb large floating-base root displacements (> 16 m) into high-precision `entry.origin`
    // and evaluate per-tree sleep state once per tick.
    pub(in crate::world) fn finish_tick(
        &mut self,
        dt: f32,
        cfg: SolverConfig,
        gravity: Vec3,
        events: &mut StepEvents,
        states: &mut [BodyState3d],
    ) -> Res {
        let first_failure = events.quarantined.len();
        let pad = cfg.speculative_distance;
        let lin_sq = cfg.sleep_linear_threshold * cfg.sleep_linear_threshold;
        let ang_sq = cfg.sleep_angular_threshold * cfg.sleep_angular_threshold;
        self.transaction.restored.clear();
        self.finish_origins.clear();
        self.finish_origins
            .extend(self.entries.iter().map(|e| e.origin));
        for (tree, e) in self.entries.iter_mut().enumerate() {
            if e.sleeping || e.quarantined || self.transaction.blocked(tree) {
                continue;
            }
            let validated_bounds = Entry::bounds(&e.tree, &e.shapes, e.origin, pad);
            if let Err(error) = validated_bounds {
                if !numerical_tree_error(error) {
                    return Err(error);
                }
                e.quarantine(events);
                continue;
            }
            let old_origin = e.origin;
            if e.tree.is_floating() {
                let root_p = e.tree.link_world_pose(0)?.p;
                if root_p.length_squared() > 16.0 * 16.0 {
                    let new_origin = e.origin.add_f32(root_p);
                    if !valid_pos(new_origin) {
                        e.quarantine(events);
                        continue;
                    }
                    let actual = new_origin.sub_to_f32(e.origin);
                    if actual != Vec3::ZERO {
                        if let Err(error) = e.tree.shift_world_origin(actual) {
                            if !numerical_tree_error(error) {
                                return Err(error);
                            }
                            e.quarantine(events);
                            continue;
                        }
                        e.origin = new_origin;
                        self.links_dirty |= !e.shapes.is_empty();
                    }
                }
            }
            let bounds = if e.origin == old_origin {
                validated_bounds
            } else {
                Entry::bounds(&e.tree, &e.shapes, e.origin, pad)
            };
            match bounds {
                Ok(bounds) => e.cached_aabb = bounds,
                Err(error) if numerical_tree_error(error) => {
                    e.origin = old_origin;
                    e.quarantine(events);
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        // Bounds validation and origin rebasing can still reject the last substep.
        for failure in &events.quarantined[first_failure..] {
            let id = failure.body_id;
            let tree = self.index(ArticulationId(id.index, !id.generation))?;
            self.transaction
                .rollback(tree, &mut self.entries, states, &mut self.late);
        }
        if events.quarantined.len() != first_failure {
            events.contacts.retain(|e| {
                !matches!(e.kind, ContactEventKind::Hit { .. })
                    || !self.failed_pair([e.body_a, e.body_b])
            });
        }
        self.transaction.rigid.fill(None);
        // Healthy peers may have rebased before a later tree failed.
        for (tree, e) in self.entries.iter_mut().enumerate() {
            if self.transaction.blocked(tree) && events.quarantined.len() != first_failure {
                e.origin = self.finish_origins[tree];
                self.links_dirty |= !e.shapes.is_empty();
            }
            if e.quarantined || self.transaction.blocked(tree) {
                e.refresh_aabb(pad)?;
                continue;
            }
            if e.sleeping {
                continue;
            }
            if cfg.enable_sleeping
                && !self.keep_awake.get(tree).copied().unwrap_or(false)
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
        }
        if self.links_dirty {
            self.rebuild_links()?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "coupling_tests.rs"]
mod coupling_oracles;
