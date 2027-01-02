//! Persistent native constraints and their per-substep solver storage.
use super::*;
use ArticulationLoopEndpoint3d::{Body, Link};
mod block;
mod lifecycle;
mod wire;
use block::Block;

/// World-local monotonic closed-loop handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArticulationLoopId(u64);

impl ArticulationLoopId {
    /// Returns the raw monotonic handle value.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// A local attachment frame belongs to a link pivot or a rigid body origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ArticulationLoopEndpoint3d {
    /// Reduced-coordinate link, including the base.
    Link(ArticulationLinkId),
    /// Dynamic, kinematic or static body.
    Body(BodyId),
}
/// Degrees of freedom constrained by a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArticulationLoopKind3d {
    /// Coincident anchor points.
    Spherical,
    /// Coincident points and aligned frames.
    Weld,
}
/// Implicit spring and damper between two local frames. At least one endpoint
/// must be a link. A zero cap or two zero gains disables that group of axes.
/// Collision filtering remains independent of the attachment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArticulationLoopDesc3d {
    /// Ordered endpoints.
    pub endpoints: [ArticulationLoopEndpoint3d; 2],
    /// Local anchors and orientations in endpoint order.
    pub frames: [Transform3; 2],
    /// Spherical or six-axis weld.
    pub kind: ArticulationLoopKind3d,
    /// Linear stiffness in N/m.
    pub linear_stiffness: f32,
    /// Linear damping in N s/m.
    pub linear_damping: f32,
    /// Maximum resultant force in N.
    pub max_force: f32,
    /// Weld stiffness in N m/rad.
    pub angular_stiffness: f32,
    /// Weld damping in N m s/rad.
    pub angular_damping: f32,
    /// Maximum resultant torque in N m.
    pub max_torque: f32,
}
impl ArticulationLoopDesc3d {
    /// Constructs a spherical (3-DOF anchor) closed-loop descriptor.
    #[inline]
    pub const fn spherical(
        endpoints: [ArticulationLoopEndpoint3d; 2],
        frames: [Transform3; 2],
        linear_stiffness: f32,
        linear_damping: f32,
        max_force: f32,
    ) -> Self {
        Self {
            endpoints,
            frames,
            kind: ArticulationLoopKind3d::Spherical,
            linear_stiffness,
            linear_damping,
            max_force,
            angular_stiffness: 0.0,
            angular_damping: 0.0,
            max_torque: 0.0,
        }
    }

    /// Constructs a 6-DOF weld closed-loop descriptor.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn weld(
        endpoints: [ArticulationLoopEndpoint3d; 2],
        frames: [Transform3; 2],
        linear_stiffness: f32,
        linear_damping: f32,
        max_force: f32,
        angular_stiffness: f32,
        angular_damping: f32,
        max_torque: f32,
    ) -> Self {
        Self {
            endpoints,
            frames,
            kind: ArticulationLoopKind3d::Weld,
            linear_stiffness,
            linear_damping,
            max_force,
            angular_stiffness,
            angular_damping,
            max_torque,
        }
    }

    fn gains(self) -> [f32; 6] {
        [
            self.linear_stiffness,
            self.linear_damping,
            self.max_force,
            self.angular_stiffness,
            self.angular_damping,
            self.max_torque,
        ]
    }
    fn validate<P: WorldPos3>(&self, s: &State<P>, creating: bool) -> Res {
        let [a, b] = self.endpoints;
        check(a != b && !matches!((a, b), (Body(_), Body(_))))?;
        for end in self.endpoints {
            match end {
                Link(id) => {
                    if creating {
                        s.trees.live_link(id)?;
                    } else if id.1 >= s.trees.get(id.0)?.tree.link_count() {
                        return Err(BAD);
                    }
                }
                Body(id) => {
                    let slot = s.slot(id)?;
                    if creating {
                        check(
                            slot.set_index != SET_DISABLED
                                && slot.flags() & body_flags::QUARANTINED == 0,
                        )?;
                    }
                }
            }
        }
        for frame in self.frames {
            finite(frame.p.is_finite() && frame.q.is_finite())?;
            check(abs_f32(frame.q.dot(frame.q) - 1.) < 1e-4)?;
        }
        finite(self.gains().into_iter().all(f32::is_finite))?;
        check(self.gains().into_iter().all(|v| v >= 0.))
    }
    pub(super) fn is_linear_active(self) -> bool {
        (self.linear_stiffness > 0. || self.linear_damping > 0.) && self.max_force > 0.
    }
    pub(super) fn is_angular_active(self) -> bool {
        self.kind == ArticulationLoopKind3d::Weld
            && (self.angular_stiffness > 0. || self.angular_damping > 0.)
            && self.max_torque > 0.
    }
    pub(super) fn is_active(self) -> bool {
        self.is_linear_active() || self.is_angular_active()
    }
    fn limits(self, h: f32) -> [f64; 2] {
        let cap = |k: f32, c: f32, m: f32| {
            if k > 0. || c > 0. {
                min_f64(m as f64 * h as f64, f32::MAX as f64)
            } else {
                0.
            }
        };
        [
            cap(self.linear_stiffness, self.linear_damping, self.max_force),
            if self.kind == ArticulationLoopKind3d::Weld {
                cap(
                    self.angular_stiffness,
                    self.angular_damping,
                    self.max_torque,
                )
            } else {
                0.
            },
        ]
    }
}
#[derive(Default, Clone, Copy)]
struct Warm {
    lambda: [Vec3; 2],
    h: f32,
}
#[derive(Clone, Copy)]
pub(super) struct Joint {
    id: ArticulationLoopId,
    pub(super) desc: ArticulationLoopDesc3d,
    warm: Warm,
}
#[derive(Default)]
pub(super) struct Loops {
    last: u64,
    pub(super) joints: Vec<Joint>,
    // Solver indices, responses and candidate loads never enter snapshots.
    blocks: Vec<Block>,
}
impl Loops {
    pub(super) fn bytes(&self) -> usize {
        self.joints.len() * size_of::<Joint>()
    }
    pub(super) fn copy_to(&self, d: &mut Self) {
        d.last = self.last;
        d.joints.clone_from(&self.joints);
        d.blocks.clear();
    }
    pub(super) fn bodies(&self) -> impl Iterator<Item = BodyId> + '_ {
        self.joints
            .iter()
            .filter(|j| j.desc.is_active())
            .flat_map(|j| j.desc.endpoints)
            .filter_map(|e| if let Body(id) = e { Some(id) } else { None })
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Registers a loop in the world substep solver. Invalid handles, duplicate
    /// endpoints, non-unit frames and invalid gains are rejected before waking.
    pub fn create_articulation_loop(
        &mut self,
        mut desc: ArticulationLoopDesc3d,
    ) -> Res<ArticulationLoopId> {
        desc.validate(&self.s, true)?;
        for frame in &mut desc.frames {
            frame.p = frame.p.flush_subnormal();
            frame.q = frame.q.canonical_hemisphere();
        }
        for gain in [
            &mut desc.linear_stiffness,
            &mut desc.linear_damping,
            &mut desc.max_force,
            &mut desc.angular_stiffness,
            &mut desc.angular_damping,
            &mut desc.max_torque,
        ] {
            *gain = flush_subnormal_f32(*gain);
        }
        if desc.endpoints[1] < desc.endpoints[0] {
            desc.endpoints.swap(0, 1);
            desc.frames.swap(0, 1);
        }
        let loops = &mut self.s.trees.loops;
        let id = ArticulationLoopId(
            loops
                .last
                .checked_add(1)
                .ok_or(PhysicsError::CapacityExceeded)?,
        );
        loops
            .joints
            .try_reserve(1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.wake_attachment(desc)?;
        let loops = &mut self.s.trees.loops;
        loops.last = id.0;
        loops.joints.push(Joint {
            id,
            desc,
            warm: Warm::default(),
        });
        self.solver.invalidate_plan();
        Ok(id)
    }
    /// Removes a live attachment and wakes its connected owners.
    pub fn destroy_articulation_loop(&mut self, id: ArticulationLoopId) -> Res {
        let i = self
            .s
            .trees
            .loops
            .joints
            .binary_search_by_key(&id, |j| j.id)
            .map_err(|_| BAD)?;
        self.wake_attachment(self.s.trees.loops.joints[i].desc)?;
        self.s.trees.loops.joints.remove(i);
        self.solver.invalidate_plan();
        Ok(())
    }
    /// Number of live native closed loops.
    pub fn articulation_loop_count(&self) -> usize {
        self.s.trees.loops.joints.len()
    }
}

impl<P: WorldPos3> Trees<P> {
    pub(super) fn sync_loops(
        &mut self,
        cfg: SolverConfig,
        budgets: &mut solver::SolveBudgets,
        slots: &PagedCowVec<BodySlot, 256>,
    ) -> bool {
        let mut changed = false;
        for index in 0..self.loops.joints.len() {
            let joint = self.loops.joints[index];
            if !joint.desc.is_active() {
                continue;
            }
            let mut steps = 0;
            let mut indices = [None; 2];
            let mut body = None;
            for (i, e) in joint.desc.endpoints.into_iter().enumerate() {
                match e {
                    Link(l) => {
                        if let Ok(tree) = self.index(l.0) {
                            indices[i] = Some(tree);
                            steps = steps.max(self.entries[tree].steps);
                        }
                    }
                    Body(b) => {
                        if let Some(slot) = slots.get(b.index as usize)
                            && slot.set_index == SET_AWAKE
                        {
                            body = Some(slot.local_index as usize);
                        }
                    }
                }
            }
            if steps == 0
                || indices
                    .iter()
                    .flatten()
                    .any(|&i| self.entries[i].steps == 0 || self.entries[i].quarantined)
            {
                continue;
            }
            if let Some(i) = body {
                steps = steps.max(cfg.substeps + budgets.get(i).0);
                changed |= budgets.raise(i, steps - cfg.substeps, 0);
            }
            for i in indices.into_iter().flatten() {
                changed |= self.raise_support_steps(i, steps);
            }
        }
        changed
    }
    pub(super) fn prepare_loops(
        &mut self,
        step: u32,
        rigid: &RigidBodies<'_, P>,
        states: &[BodyState3d],
        budgets: &[solver::Budget],
    ) -> Res {
        self.loops.blocks.clear();
        rollback::reserve(&mut self.loops.blocks, self.loops.joints.len())?;
        for (i, &j) in self.loops.joints.iter().enumerate() {
            if !j.desc.is_active() {
                continue;
            }
            if j.desc.endpoints.iter().any(|&e| match e {
                Link(l) => self
                    .get(l.0)
                    .is_ok_and(|t| t.quarantined || t.sleeping || step >= t.steps),
                Body(b) => rigid.slot(b).is_ok_and(|s| {
                    s.set_index == SET_DISABLED
                        || s.set_index >= FIRST_SLEEPING_SET
                        || s.flags() & body_flags::QUARANTINED != 0
                }),
            }) {
                continue;
            }
            self.loops
                .blocks
                .push(Block::new(i, j, &self.entries, rigid, states)?);
        }
        // Coloring and iteration order are independent of registration order.
        let canonical_f32 = |x: f32| if x == 0.0 { 0u32 } else { x.to_bits() };
        self.loops.blocks.sort_unstable_by_key(|b| {
            let d = self.loops.joints[b.joint].desc;
            let frame_bits = d.frames.map(|f| {
                [
                    canonical_f32(f.p.x),
                    canonical_f32(f.p.y),
                    canonical_f32(f.p.z),
                    canonical_f32(f.q.x),
                    canonical_f32(f.q.y),
                    canonical_f32(f.q.z),
                    canonical_f32(f.q.w),
                ]
            });
            let gain_bits = d.gains().map(canonical_f32);
            (d.endpoints, d.kind as u8, frame_bits, gain_bits, b.joint)
        });
        for (i, b) in self.loops.blocks.iter().enumerate() {
            let mut owners = [SolverOwner::Rigid(0); 2];
            let mut count = 0;
            let mut iters = 1 + rigid.config.extra_solver_iterations;
            for end in b.ends {
                let owner = match end {
                    End::Link { tree, .. } => {
                        self.targets[tree] = TreeStep::Coupled([0.; 6]);
                        self.entries[tree].id.solver_owner()
                    }
                    End::Body { index: Some(k), .. } if end.is_movable() => {
                        iters = iters.max(budgets[k].iters);
                        SolverOwner::Rigid(k as u32)
                    }
                    _ => continue,
                };
                if count == 0 || owners[0] != owner {
                    owners[count] = owner;
                    count += 1;
                }
            }
            let color = self.graph.try_reserve_color_owners(&owners[..count])?;
            let stage = match color {
                OVERFLOW_COLOR_INDEX if count == 2 => DYNAMIC_COLOR_COUNT,
                c if c >= DYNAMIC_COLOR_COUNT => c + 1,
                c => c,
            };
            self.order.push((stage, self.rows.len() + i));
            self.transaction
                .response
                .add_loop(b.ends, &self.entries, iters, b.weld())?;
        }
        Ok(())
    }
    pub(super) fn refresh_loops(
        &mut self,
        rigid: &RigidBodies<'_, P>,
        states: &[BodyState3d],
    ) -> Res {
        for b in &mut self.loops.blocks {
            b.refresh(
                self.loops.joints[b.joint].desc,
                &self.entries,
                rigid,
                states,
            )?;
        }
        Ok(())
    }
    // Prepare the Gram matrices once at each pose. A projected stop can still
    // change active set during scatter, so only linear owners cache columns.
    pub(in crate::world) fn prepare_loop_responses(
        &mut self,
        states: &mut [BodyState3d],
        events: &mut StepEvents,
    ) -> Res {
        for index in 0..self.loops.blocks.len() {
            self.visit_loop(self.rows.len() + index, states, events, None)?;
        }
        Ok(())
    }
    pub(super) fn visit_loop(
        &mut self,
        i: usize,
        states: &mut [BodyState3d],
        events: &mut StepEvents,
        solve: Option<(solver::Pass, bool)>,
    ) -> Res {
        let b = &mut self.loops.blocks[i - self.rows.len()];
        if b.blocked(&self.entries, &self.transaction) {
            return Ok(());
        }
        if solve.is_some() {
            for end in b.ends {
                if let End::Body { index: Some(k), .. } = end
                    && end.is_movable()
                {
                    self.transaction.rigid[k].get_or_insert(states[k]);
                }
            }
        }
        let mut v = coupling::Velocities {
            entries: &mut self.entries,
            targets: &mut self.targets,
            awake: states,
            late: &mut self.late,
            failed_tree: None,
            scratch: &mut self.transaction.response,
            row: i,
        };
        let result = match solve {
            Some((pass, warm)) => b.solve(&mut v, pass, warm),
            None => b.prepare(&mut v),
        };
        match result {
            Err(e) if coupling::numerical_tree_error(e) => {
                let End::Link { tree, .. } = b.ends[0] else {
                    return Err(BAD);
                };
                let failed = v.failed_tree.unwrap_or(tree);
                self.entries[failed].quarantine(events);
                self.transaction
                    .rollback(failed, &mut self.entries, states, &mut self.late);
            }
            other => other?,
        }
        Ok(())
    }
    pub(super) fn store_loops(&mut self, cfg: SolverConfig) {
        let lin_sq = cfg.sleep_linear_threshold * cfg.sleep_linear_threshold;
        let ang_sq = cfg.sleep_angular_threshold * cfg.sleep_angular_threshold;
        for b in &self.loops.blocks {
            let failed = b.blocked(&self.entries, &self.transaction);
            self.loops.joints[b.joint].warm = if failed { b.before } else { b.warm };
            if !failed {
                let prevent_sleep = b.prevents_sleep(lin_sq, ang_sq);
                let supported = b.warm.lambda[0] != Vec3::ZERO;
                for end in b.ends {
                    if let End::Link { tree, .. } = end {
                        if supported {
                            self.entries[tree].supported = true;
                        }
                        if prevent_sleep && tree < self.keep_awake.len() {
                            self.keep_awake[tree] = true;
                        }
                    }
                }
            }
        }
    }
}
impl Loops {
    pub(super) fn joints_len(&self) -> usize {
        self.joints.len()
    }
    pub(super) fn ends(&self, i: usize) -> [End; 2] {
        self.blocks[i].ends
    }
}

#[cfg(test)]
mod tests;
