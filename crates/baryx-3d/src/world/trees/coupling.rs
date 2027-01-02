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

#[path = "response.rs"]
pub(super) mod response;
pub(super) use response::Velocities;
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
            t.sampling = (cfg.enable_dynamic_ccd && !self.s.continuous.is_empty())
                || !self.s.passage.surfaces.is_empty();
            if t.sampling {
                t.sample_sweeps(None)?;
            }
        }
        t.steps = max_steps;
        reserve(&mut t.targets, t.entries.len())?;
        reserve(&mut t.step_errors, t.entries.len())?;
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
    pub(in crate::world) fn can_run_fused_independent(&self) -> bool {
        !self.any_collidable_links
            && self.rows.is_empty()
            && self.loops.joints_len() == 0
            && !self.sampling
            && self.late.is_empty()
    }

    pub(in crate::world) fn run_fused_independent(
        &mut self,
        scheduler: &dyn TaskScheduler,
        gravity: Vec3,
        events: &mut StepEvents,
    ) -> Res {
        self.hit_start = events.contacts.len();
        self.completed.clear();
        self.cache.clear();
        self.any_bounced = false;
        self.transaction.clear();
        self.keep_awake.resize(self.entries.len(), false);
        self.keep_awake.fill(false);
        let len = self.entries.len();
        if len == 0 || self.steps == 0 {
            return Ok(());
        }
        self.step_errors.resize(len, (None, false));
        let chunk = if len >= 32 { 2 } else { 1 };
        let entries = &mut self.entries;
        let outcomes = &mut self.step_errors;
        baryx_core::disjoint::run_solver_gang(scheduler, |gang| {
            gang.for_each_dense_pair(entries, outcomes, chunk, |_, ents, errs| {
                for (e, outcome) in ents.iter_mut().zip(errs.iter_mut()) {
                    *outcome = (None, false);
                    if e.sleeping || e.quarantined || e.steps == 0 {
                        continue;
                    }
                    let has_shapes = !e.shapes.is_empty();
                    if let Err(err) = e.tree.step_independent_batch(
                        e.h,
                        gravity,
                        e.steps,
                        has_shapes,
                        &mut outcome.1,
                    ) {
                        outcome.0 = Some(err);
                    }
                }
            })
        })?;
        for (e, &(err, moved)) in self.entries.iter_mut().zip(&self.step_errors) {
            if moved {
                self.links_dirty = true;
            }
            if let Some(error) = err {
                if numerical_tree_error(error) {
                    e.quarantine(events);
                } else {
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::world) fn prepare_trees_with_gang(
        &mut self,
        gang: &mut baryx_core::disjoint::SolverGang<'_>,
        step: u32,
        graph: &ConstraintGraph,
        custom: &Custom,
        rigid: &RigidBodies<'_, P>,
        awake_states: &[BodyState3d],
        budgets: &[solver::Budget],
        rigid_edges: impl Iterator<Item = (usize, usize)>,
        gravity: Vec3,
        events: &mut StepEvents,
    ) -> Res {
        if self.entries.len() >= 16 {
            let entries = &mut self.entries;
            gang.for_each_dense(entries, 4, |_, ents| {
                for e in ents {
                    if !e.sleeping && !e.quarantined && step < e.steps {
                        e.tree.checkpoint_step();
                    }
                }
            })?;
        }
        let mut coupled_count = 0usize;
        gang.serial(|| {
            if self.entries.len() < 16 {
                for e in &mut self.entries {
                    if !e.sleeping && !e.quarantined && step < e.steps {
                        e.tree.checkpoint_step();
                    }
                }
            }
            self.prepare_trees_rows(
                step,
                graph,
                custom,
                rigid,
                awake_states,
                budgets,
                rigid_edges,
                gravity,
                events,
            )?;
            coupled_count = self
                .entries
                .iter()
                .zip(&self.targets)
                .filter(|(e, tgt)| !e.quarantined && matches!(tgt, TreeStep::Coupled(_)))
                .count();
            Ok(())
        })?;
        if coupled_count >= 2 {
            let len = self.entries.len();
            self.step_errors.resize(len, (None, false));
            let entries = &mut self.entries;
            let targets = &mut self.targets;
            let outcomes = &mut self.step_errors;
            gang.for_each_dense_triple(entries, targets, outcomes, 1, |_, ents, tgts, errs| {
                for ((e, target), outcome) in ents.iter_mut().zip(tgts).zip(errs) {
                    *outcome = (None, false);
                    if !e.quarantined
                        && let TreeStep::Coupled(momentum) = target
                    {
                        match e.tree.begin_contacts(e.h, gravity) {
                            Ok(value) => *momentum = value,
                            Err(error) => outcome.0 = Some(error),
                        }
                    }
                }
            })?;
            gang.serial(|| {
                for (e, &(err, _)) in self.entries.iter_mut().zip(&self.step_errors) {
                    if let Some(error) = err {
                        if numerical_tree_error(error) {
                            e.quarantine(events);
                        } else {
                            return Err(error);
                        }
                    }
                }
                for i in 0..self.entries.len() {
                    if self.entries[i].quarantined
                        && matches!(self.targets[i], TreeStep::Coupled(_))
                    {
                        self.transaction
                            .rollback(i, &mut self.entries, &mut [], &mut self.late);
                    }
                }
                Ok(())
            })?;
        } else if coupled_count == 1 {
            gang.serial(|| self.begin_coupled_contacts_serial(gravity, events))?;
        }
        Ok(())
    }

    fn begin_coupled_contacts_serial(&mut self, gravity: Vec3, events: &mut StepEvents) -> Res {
        for (e, target) in self.entries.iter_mut().zip(&mut self.targets) {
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
        for i in 0..self.entries.len() {
            if self.entries[i].quarantined && matches!(self.targets[i], TreeStep::Coupled(_)) {
                self.transaction
                    .rollback(i, &mut self.entries, &mut [], &mut self.late);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_trees_rows(
        &mut self,
        step: u32,
        graph: &ConstraintGraph,
        custom: &Custom,
        rigid: &RigidBodies<'_, P>,
        awake_states: &[BodyState3d],
        budgets: &[solver::Budget],
        rigid_edges: impl Iterator<Item = (usize, usize)>,
        gravity: Vec3,
        events: &mut StepEvents,
    ) -> Res {
        let t = self;
        if step == 0 {
            t.hit_start = events.contacts.len();
            t.completed.clear();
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
        reserve(&mut t.order, t.rows.len() + t.loops.joints_len())?;
        reserve(&mut t.cache, t.rows.len())?;
        if !t.rows.is_empty() || t.loops.joints_len() != 0 {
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
                && let Ok(k) = t.cache.binary_search_by_key(&r.cache.key, |c| c.key)
                && r.scale.permits_cached_impulses(t.cache[k].last_h)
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
        t.transaction.response.begin(
            &t.rows,
            &t.entries,
            budgets,
            1 + rigid.config.extra_solver_iterations,
            t.loops.joints_len() != 0,
        )?;
        t.prepare_loops(step, rigid, awake_states, budgets)?;
        t.transaction.begin(
            t.entries.len(),
            count + t.late.len(),
            t.order.iter().map(|&(_, i)| {
                if i < t.rows.len() {
                    t.rows[i].ends
                } else {
                    t.loops.ends(i - t.rows.len())
                }
            }),
            rigid_edges,
            custom,
            step,
        );
        t.order.sort_unstable();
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
            if i >= self.rows.len() {
                continue;
            }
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
            let mut changed = self.sync_loops(cfg, budgets, slots);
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
        while let Some(&(s, i)) = self.order.get(*cursor)
            && s < stage
        {
            *cursor += 1;
            if matches!(pass, solver::Pass::Push | solver::Pass::Relax)
                && iter >= self.transaction.response.rows[i].iters
            {
                continue;
            }
            if i >= self.rows.len() {
                if !matches!(pass, solver::Pass::Propagate | solver::Pass::Finish) {
                    self.visit_loop(i, states, events, Some((pass, cfg.enable_warm_starting)))?;
                }
                continue;
            }
            let row = &mut self.rows[i];
            if row
                .ends
                .iter()
                .any(|end| matches!(end, End::Link { tree, .. } if self.entries[*tree].quarantined || self.transaction.blocked(*tree)))
            {
                continue;
            }
            let mut v = Velocities {
                entries: &mut self.entries,
                targets: &mut self.targets,
                awake: states,
                late: &mut self.late,
                failed_tree: None,
                scratch: &mut self.transaction.response,
                row: i,
            };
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
                        self.transaction
                            .rollback(tree, &mut self.entries, states, &mut self.late);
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
    fn integrate_late(&mut self, step: u32) {
        for (_, v, steps) in &mut self.late {
            if step >= *steps {
                continue;
            }
            let h_late = self.dt / *steps as f32;
            v.delta_pos += v.lin_vel * h_late;
            solver::integrate_rotation(v, h_late, false);
        }
    }
    // Integrates articulation poses + FK + coupled joint limits at the rigid Integrate
    // boundary (BEFORE Pass::Relax), then updates row gaps and contact lever arms.
    pub(in crate::world) fn integrate_poses_with_gang(
        &mut self,
        gang: &mut baryx_core::disjoint::SolverGang<'_>,
        step: u32,
        states: &mut [BodyState3d],
        events: &mut StepEvents,
        rigid: &RigidBodies<'_, P>,
    ) -> Res {
        let len = self.entries.len();
        if len >= 2 {
            self.step_errors.resize(len, (None, false));
            let chunk = if len >= 32 { 2 } else { 1 };
            let entries = &mut self.entries;
            let targets = &mut self.targets;
            let outcomes = &mut self.step_errors;
            let failed = self.transaction.failed_slice();
            gang.for_each_dense_triple(
                entries,
                targets,
                outcomes,
                chunk,
                |base, ents, tgts, errs| {
                    for (local_i, ((e, &target), outcome)) in ents
                        .iter_mut()
                        .zip(tgts.iter())
                        .zip(errs.iter_mut())
                        .enumerate()
                    {
                        *outcome = (None, false);
                        let tree = base + local_i;
                        let blocked = failed.get(tree).copied().unwrap_or(false);
                        if !e.sleeping && !e.quarantined && step < e.steps && !blocked {
                            let result = match target {
                                TreeStep::Independent(gravity) => {
                                    e.tree.step_independent_no_checkpoint(e.h, gravity)
                                }
                                TreeStep::Coupled(momentum) => {
                                    e.tree.integrate_poses(e.h, momentum)
                                }
                            };
                            match result {
                                Ok(()) => {
                                    if !e.shapes.is_empty() {
                                        outcome.1 = e.tree.poses_changed_since_checkpoint();
                                    }
                                }
                                Err(error) => outcome.0 = Some(error),
                            }
                        }
                    }
                },
            )?;
            gang.serial(|| {
                for (e, &(err, moved)) in self.entries.iter_mut().zip(&self.step_errors) {
                    if moved {
                        self.links_dirty = true;
                    }
                    if let Some(error) = err {
                        if numerical_tree_error(error) {
                            e.quarantine(events);
                        } else {
                            return Err(error);
                        }
                    }
                }
                self.finish_integrate_poses(step, states, rigid)
            })
        } else {
            gang.serial(|| {
                for (tree, (e, &target)) in self.entries.iter_mut().zip(&self.targets).enumerate() {
                    if !e.sleeping
                        && !e.quarantined
                        && step < e.steps
                        && !self.transaction.blocked(tree)
                    {
                        let result = match target {
                            TreeStep::Independent(gravity) => {
                                e.tree.step_independent_no_checkpoint(e.h, gravity)
                            }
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
                self.finish_integrate_poses(step, states, rigid)
            })
        }
    }

    fn finish_integrate_poses(
        &mut self,
        step: u32,
        states: &mut [BodyState3d],
        rigid: &RigidBodies<'_, P>,
    ) -> Res {
        for tree in 0..self.entries.len() {
            if self.entries[tree].quarantined && !self.transaction.blocked(tree) {
                self.transaction
                    .rollback(tree, &mut self.entries, states, &mut self.late);
            }
        }
        if self.sampling {
            self.sample_sweeps(Some(step))?;
        }
        self.integrate_late(step);
        self.transaction
            .response
            .invalidate_and_refresh(&self.entries);
        self.refresh_loops(rigid, states)?;
        let awake_len = states.len();
        for &(_, i) in &self.order {
            if i >= self.rows.len() {
                continue;
            }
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
                        id,
                        inertia,
                        ..
                    } => {
                        let st = if *idx < awake_len {
                            states[*idx]
                        } else {
                            self.late[*idx - awake_len].1
                        };
                        let new_rot = st.delta_rot * *base_rot;
                        let slot = rigid.slot(*id)?;
                        let mut body = Rigid {
                            inv_i: rigid.sim(slot).world_inv_i(slot.locked_axes().0, new_rot),
                            ..Default::default()
                        };
                        hooks::apply_mass_scale(r.scale, &mut body, side);
                        *inertia = body.inv_i;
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
    pub(in crate::world) fn snapshot_coupled_rigid(&mut self, states: &[BodyState3d]) {
        self.transaction.snapshot_coupled_rigid(states);
    }
    pub(in crate::world) fn any_body_failed(&self) -> bool {
        self.transaction.any_body_failed()
    }
    pub(in crate::world) fn body_failed(&self, i: usize) -> bool {
        self.transaction.body_failed(i)
    }
    pub(in crate::world) fn restore_failed_bodies(&self, states: &mut [BodyState3d]) {
        self.transaction.restore_failed_bodies(states);
    }
    pub(in crate::world) fn commit_substep(
        &mut self,
        step: u32,
        steps: u32,
        cfg: SolverConfig,
        events: &mut StepEvents,
    ) -> Res {
        self.store_loops(cfg);
        self.cache.clear();
        for r in &self.rows {
            if !self.can_publish(r) {
                continue;
            }
            // Keep the live row clock for publication, but never seed a later
            // identity solve with an impulse computed using scaled mobility.
            let mut warm = r.cache;
            warm.last_h = r.scale.cache_step(warm.last_h);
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
}

mod finish;
mod scope;

#[cfg(test)]
#[path = "coupling_tests.rs"]
mod coupling_oracles;
