use super::*;

// Only topology and committed state participate in rollback. Scratch is overwritten
// by the first factorization and never needs to be copied between timelines.
impl Clone for ArticulationTree {
    fn clone(&self) -> Self {
        let n = self.states.len();
        let dofs = self.dof_count();
        Self {
            saved_world_state: self.saved_world_state,
            links: self.links.clone(),
            states: self.states.clone(),
            drives: self.drives.clone(),
            wrenches: self.wrenches.clone(),
            next: vec![State::default(); n],
            checkpoint: vec![State::default(); n],
            work: vec![Work::default(); n],
            ab_cache: vec![CachedAbLink::default(); n],
            ab_cache_valid: false,
            has_midpoint: false,
            limit_rows: Vec::with_capacity(n.saturating_sub(1) * 5),
            limit_scratch: {
                let mut scratch = LimitSolverScratch::default();
                scratch.reserve_for(&self.links);
                scratch
            },
            targets: vec![None; n - 1],
            soft_limits: self.soft_limits.clone(),
            gravity_compensation: self.gravity_compensation,
            feedforward_tau: self.feedforward_tau.clone(),
            soft_twist_branch: self.soft_twist_branch.clone(),
            next_soft_twist_branch: vec![None; n],
            checkpoint_soft_twist_branch: vec![None; n],
            rnea_a: vec![ZERO; n],
            rnea_f: vec![ZERO; n],
            ik_chain: Vec::with_capacity(n),
            ik_jac: Vec::with_capacity(dofs),
            ik_delta: Vec::with_capacity(dofs),
            max_mass: self.max_mass,
            min_mass_moment: self.min_mass_moment,
            self_collision: self.self_collision,
            disabled_pairs: self.disabled_pairs.clone(),
        }
    }
    fn clone_from(&mut self, src: &Self) {
        self.links.clone_from(&src.links);
        self.saved_world_state = src.saved_world_state;
        self.states.clone_from(&src.states);
        self.drives.clone_from(&src.drives);
        self.wrenches.clone_from(&src.wrenches);
        let n = self.states.len();
        self.next.resize(n, State::default());
        self.checkpoint.resize(n, State::default());
        self.work.resize(n, Work::default());
        self.ab_cache.resize(n, CachedAbLink::default());
        self.ab_cache_valid = false;
        self.has_midpoint = false;
        self.limit_rows.clear();
        self.limit_rows.reserve(n.saturating_sub(1) * 5);
        self.limit_scratch.reserve_for(&self.links);
        self.targets.resize(n - 1, None);
        self.soft_limits.clone_from(&src.soft_limits);
        self.gravity_compensation = src.gravity_compensation;
        self.feedforward_tau.clone_from(&src.feedforward_tau);
        self.soft_twist_branch.clone_from(&src.soft_twist_branch);
        self.next_soft_twist_branch.resize(n, None);
        self.checkpoint_soft_twist_branch.resize(n, None);
        self.rnea_a.resize(n, ZERO);
        self.rnea_f.resize(n, ZERO);
        self.ik_chain.clear();
        self.ik_jac.clear();
        self.ik_delta.clear();
        self.max_mass = src.max_mass;
        self.min_mass_moment = src.min_mass_moment;
        self.self_collision = src.self_collision;
        self.disabled_pairs.clone_from(&src.disabled_pairs);
    }
}

impl ArticulationTree {
    pub(crate) fn shift_world_origin(&mut self, shift: Vec3) -> Checked<()> {
        for s in &mut self.states {
            s.world.p = vector(s.world.p - shift)?;
        }
        Ok(())
    }
    pub(crate) fn clear_wrenches(&mut self) {
        self.wrenches.fill(SpatialVec6::default());
        self.feedforward_tau.fill(Vec3::ZERO);
    }
    pub(crate) fn zero_velocities(&mut self) {
        for s in &mut self.states {
            s.v = SpatialVec6::default();
            s.joint.velocity = Vec3::ZERO;
        }
    }
    pub(crate) fn can_sleep(&self, lin_sq: f32, ang_sq: f32) -> bool {
        for (i, (l, s)) in self.links.iter().zip(&self.states).enumerate() {
            if s.v.linear.length_squared() > lin_sq || s.v.angular.length_squared() > ang_sq {
                return false;
            }
            if self.wrenches[i].linear != Vec3::ZERO
                || self.wrenches[i].angular != Vec3::ZERO
                || self.feedforward_tau[i] != Vec3::ZERO
            {
                return false;
            }
            if i == 0 {
                continue;
            }
            if self.soft_limits[i].is_soft() {
                const SOFT_OVERSHOOT_TOL: f32 = 1e-6;
                match l.joint {
                    Fixed => (),
                    Revolute {
                        limits: Some((lo, hi)),
                        ..
                    }
                    | Prismatic {
                        limits: Some((lo, hi)),
                        ..
                    } if lo < hi => {
                        if s.joint.position < lo - SOFT_OVERSHOOT_TOL
                            || s.joint.position > hi + SOFT_OVERSHOOT_TOL
                        {
                            return false;
                        }
                    }
                    Spherical {
                        swing_limit,
                        twist_limit,
                        ..
                    } => {
                        let (swing, raw_twist) = swing_twist_parts(s.joint.orientation);
                        if let Some(limit) = swing_limit
                            && limit > 0.
                            && limit < PI - 1e-5
                            && swing.length() > limit + SOFT_OVERSHOOT_TOL
                        {
                            return false;
                        }
                        if let Some((lo, hi)) = twist_limit
                            && lo < hi
                            && safe_twist_axis(s.joint.orientation).is_some()
                        {
                            let twist = self.soft_twist_branch[i].unwrap_or(raw_twist);
                            if twist < lo - SOFT_OVERSHOOT_TOL || twist > hi + SOFT_OVERSHOOT_TOL {
                                return false;
                            }
                        }
                    }
                    _ => (),
                }
            }
            if let Some(d) = self.drives[i]
                && d.max_force > 0.
            {
                if d.target_vel != Vec3::ZERO {
                    return false;
                }
                if d.stiffness > 0. {
                    let err_sq = match l.joint {
                        Fixed => 0.,
                        Revolute { .. } | Prismatic { .. } => {
                            let e = d.target_pos.x - s.joint.position;
                            e * e
                        }
                        Spherical { .. } => {
                            let goal = match d.target_orientation {
                                Some(q) => q,
                                None => match exp(d.target_pos) {
                                    Ok(q) => q,
                                    Err(_) => return false,
                                },
                            };
                            log(s.joint.orientation.inv_mul(goal)).length_squared()
                        }
                    };
                    if err_sq > 1e-8 {
                        return false;
                    }
                }
            }
        }
        true
    }
    pub(crate) fn at_unilateral_stop(&self) -> bool {
        self.links
            .iter()
            .zip(&self.states)
            .enumerate()
            .any(|(i, (l, s))| {
                !self.soft_limits[i].is_soft() && stop_normals(l.joint, s.joint) != [Vec3::ZERO; 3]
            })
    }
    pub(crate) fn has_external_wrench(&self) -> bool {
        self.wrenches
            .iter()
            .any(|w| w.linear != Vec3::ZERO || w.angular != Vec3::ZERO)
    }
    pub(crate) fn is_floating(&self) -> bool {
        self.links[0].n == 6
    }

    // Copy committed tree state without sharing `Arc<Vec<Link>>`, so subsequent in-place
    // mutations (`set_targets`, `set_joint_drive`) never trigger `Arc::make_mut` heap clones.
    pub(crate) fn copy_state_uniquely_from(&mut self, src: &Self) {
        if let Some(dst_links) = Arc::get_mut(&mut self.links) {
            dst_links.clone_from(&src.links);
        } else {
            self.links = Arc::new((*src.links).clone());
        }
        self.saved_world_state = src.saved_world_state;
        self.states.clone_from(&src.states);
        self.drives.clone_from(&src.drives);
        self.wrenches.clone_from(&src.wrenches);
        let n = self.states.len();
        self.next.resize(n, State::default());
        self.checkpoint.resize(n, State::default());
        self.work.resize(n, Work::default());
        self.ab_cache.resize(n, CachedAbLink::default());
        self.ab_cache_valid = false;
        self.has_midpoint = false;
        self.limit_rows.clear();
        self.limit_rows.reserve(n.saturating_sub(1) * 5);
        self.limit_scratch.reserve_for(&self.links);
        self.targets.resize(n.saturating_sub(1), None);
        self.soft_limits.clone_from(&src.soft_limits);
        self.gravity_compensation = src.gravity_compensation;
        self.feedforward_tau.clone_from(&src.feedforward_tau);
        self.soft_twist_branch.clone_from(&src.soft_twist_branch);
        self.next_soft_twist_branch.resize(n, None);
        self.checkpoint_soft_twist_branch.resize(n, None);
        self.rnea_a.resize(n, ZERO);
        self.rnea_f.resize(n, ZERO);
        self.ik_chain.clear();
        self.ik_jac.clear();
        self.ik_delta.clear();
        self.max_mass = src.max_mass;
        self.min_mass_moment = src.min_mass_moment;
        self.self_collision = src.self_collision;
        self.disabled_pairs.clone_from(&src.disabled_pairs);
    }
    pub(crate) fn state_bytes(&self) -> usize {
        self.states.len()
            * (size_of::<State>()
                + size_of::<Option<Drive>>()
                + size_of::<SpatialVec6>()
                + size_of::<ArticulationSoftLimit>()
                + size_of::<Vec3>()
                + size_of::<Option<f32>>())
            + size_of::<f32>()
    }
    /// Number of frames, including the base.
    pub fn link_count(&self) -> usize {
        self.links.len()
    }
    /// Replaces all child motors in link order, excluding the base. Supply one result
    /// per child, including an empty drive for fixed joints. Any error leaves the tree intact.
    pub fn set_targets(
        &mut self,
        targets: impl IntoIterator<Item = Checked<Option<Drive>>>,
    ) -> Checked<()> {
        let mut targets = targets.into_iter();
        for (slot, link) in self.targets.iter_mut().zip(&self.links[1..]) {
            let value = targets.next().ok_or(INVALID)??;
            if value.is_some() && matches!(link.joint, Fixed) {
                return Err(INVALID);
            }
            *slot = value.map(Drive::validated).transpose()?;
        }
        if targets.next().is_some() {
            return Err(INVALID);
        }
        // Motors live outside the shared topology array, so updating targets
        // never triggers Arc::make_mut even while rollback snapshots exist.
        self.drives[1..].copy_from_slice(&self.targets);
        Ok(())
    }

    /// Replaces the motor drive on child link `i` without re-projecting joint coordinates,
    /// so drive gains can be updated while a soft-limited joint is compliantly overshooting.
    pub(crate) fn set_joint_drive(&mut self, i: usize, value: Option<Drive>) -> Checked<()> {
        self.joint_state(i)?;
        if matches!(self.links[i].joint, Fixed) {
            return Err(INVALID);
        }
        self.drives[i] = value.map(Drive::validated).transpose()?;
        Ok(())
    }

    pub(crate) fn configure(
        &mut self,
        i: usize,
        change: impl FnOnce(&mut ArticulationJoint) -> Checked<()>,
    ) -> Checked<()> {
        let mut state = self.joint_state(i)?;
        let mut joint = self.links[i].joint;
        change(&mut joint)?;
        if self.soft_limits[i].is_soft() {
            joint.validate_soft(&mut state)?;
        } else {
            joint.validate(&mut state)?;
        }
        let mut link = self.links[i];
        link.joint = joint;
        link.configure_motion();
        self.next.copy_from_slice(&self.states);
        self.next[i].joint = state;
        for j in i..self.links.len() {
            let l = if j == i { &link } else { &self.links[j] };
            let parent = self.next[l.parent];
            self.next[j].refresh(l, parent)?;
        }
        Arc::make_mut(&mut self.links)[i] = link;
        core::mem::swap(&mut self.states, &mut self.next);
        self.soft_twist_branch[i] =
            init_soft_twist_branch(joint, self.states[i].joint.orientation, self.soft_limits[i]);
        self.ab_cache_valid = false;
        Ok(())
    }
    pub(crate) fn hash(
        &self,
        h: &mut baryx_foundation::hash::CanonicalHasher,
        exact: bool,
    ) -> Checked<()> {
        h.push_u64(self.states.len() as u64);
        for (i, (s, l)) in self.states.iter().zip(self.links.iter()).enumerate() {
            h.push_vec3(s.world.p)?;
            h.push_quat(s.world.q)?;
            h.push_vec3(s.v.linear)?;
            h.push_vec3(s.v.angular)?;
            h.push_f32(s.joint.position)?;
            h.push_quat(s.joint.orientation)?;
            h.push_vec3(s.joint.velocity)?;
            if !exact {
                continue;
            }
            h.push_u64(l.parent as u64);
            h.push_u64(l.n as u64);
            h.push_vec3(l.rest.p)?;
            h.push_quat(l.rest.q)?;
            for &x in l.inertia.0.iter().flatten().chain(l.st.0.iter().flatten()) {
                h.push_f64(x)?;
            }
            h.push_vec3(l.com)?;
            h.push_vec3(self.wrenches[i].linear)?;
            h.push_vec3(self.wrenches[i].angular)?;
            h.push_f32(l.armature)?;
            h.push_f32(l.damping)?;
            h.push_f32(l.friction)?;
            let bounds = match l.joint {
                Fixed => {
                    h.push_u32(0);
                    None
                }
                Revolute { axis, limits, .. } => {
                    h.push_u32(1);
                    h.push_vec3(axis)?;
                    limits
                }
                Prismatic { axis, limits, .. } => {
                    h.push_u32(2);
                    h.push_vec3(axis)?;
                    limits
                }
                Spherical {
                    swing_limit,
                    twist_limit,
                    ..
                } => {
                    h.push_u32(3);
                    h.push_f32(swing_limit.unwrap_or(-1.))?;
                    twist_limit
                }
            };
            h.push_u32(bounds.is_some() as u32);
            if let Some((lo, hi)) = bounds {
                h.push_f32(lo)?;
                h.push_f32(hi)?;
            }
            let drive = self.drives[i];
            h.push_u32(drive.is_some() as u32);
            if let Some(d) = drive {
                h.push_vec3(d.target_pos)?;
                h.push_vec3(d.target_vel)?;
                h.push_f32(d.max_force)?;
                h.push_f32(d.damping)?;
                h.push_f32(d.stiffness)?;
                h.push_u32(d.target_orientation.is_some() as u32);
                if let Some(q) = d.target_orientation {
                    h.push_quat(q)?;
                }
            }
        }
        if exact {
            h.push_f64(self.max_mass)?;
            h.push_f64(self.min_mass_moment)?;
            h.push_u32(self.self_collision as u32);
            h.push_u64(self.disabled_pairs.len() as u64);
            for &(a, b) in &self.disabled_pairs {
                h.push_u64(a as u64);
                h.push_u64(b as u64);
            }
            let has_soft = self.soft_limits.iter().any(|s| s.is_soft());
            let has_ff = self.feedforward_tau.iter().any(|&t| t != Vec3::ZERO);
            let has_twist_branch = self.soft_twist_branch.iter().any(|b| b.is_some());
            if self.gravity_compensation != 0. || has_soft || has_ff || has_twist_branch {
                h.push_u32(0x5733_534C);
                h.push_f32(self.gravity_compensation)?;
                for s in &self.soft_limits {
                    h.push_f32(s.stiffness)?;
                    h.push_f32(s.damping)?;
                }
                for &t in &self.feedforward_tau {
                    h.push_vec3(t)?;
                }
                if has_twist_branch {
                    h.push_u32(0x5457_4252);
                    for &b in &self.soft_twist_branch {
                        h.push_u32(b.is_some() as u32);
                        if let Some(ang) = b {
                            h.push_f32(ang)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Total number of generalized degrees of freedom across all links (including 6 for a floating base).
    pub fn dof_count(&self) -> usize {
        self.links.iter().map(|l| l.n).sum()
    }

    /// Returns `(offset, dof_count)` for `link` inside a full-tree generalized slice of length [`Self::dof_count`].
    pub fn link_dof_range(&self, link: usize) -> Checked<(usize, usize)> {
        if link >= self.links.len() {
            return Err(PhysicsError::InvalidHandle);
        }
        let offset = self.links[..link].iter().map(|l| l.n).sum();
        Ok((offset, self.links[link].n))
    }

    /// Returns the parent index of `link`, or `None` for root link `0`.
    pub fn link_parent(&self, link: usize) -> Checked<Option<usize>> {
        if link >= self.links.len() {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok((link > 0).then_some(self.links[link].parent))
    }

    /// Returns the soft-limit parameters for a child link (`ArticulationSoftLimit::HARD` by default).
    pub fn joint_soft_limit(&self, link: usize) -> Checked<ArticulationSoftLimit> {
        if link == 0 {
            return Err(INVALID);
        }
        self.soft_limits
            .get(link)
            .copied()
            .ok_or(PhysicsError::InvalidHandle)
    }

    /// Configures optional compliant soft-limit spring-damper parameters on a child link.
    ///
    /// Pass [`ArticulationSoftLimit::HARD`] (`stiffness = 0.0`) to restore hard stops; any
    /// compliant overshoot on `link` is projected cleanly back inside hard limits and FK refreshed.
    pub fn set_joint_soft_limit(
        &mut self,
        link: usize,
        soft_limit: ArticulationSoftLimit,
    ) -> Checked<()> {
        if link == 0 {
            return Err(INVALID);
        }
        let cur = *self.links.get(link).ok_or(PhysicsError::InvalidHandle)?;
        let soft_limit = soft_limit.validated()?;
        if matches!(cur.joint, Fixed) && soft_limit.is_soft() {
            return Err(INVALID);
        }
        if soft_limit.is_soft() {
            let prev = self.soft_twist_branch[link];
            self.soft_limits[link] = soft_limit;
            self.soft_twist_branch[link] = prev.or_else(|| {
                init_soft_twist_branch(cur.joint, self.states[link].joint.orientation, soft_limit)
            });
            return Ok(());
        }
        let mut state = self.states[link].joint;
        match cur.joint {
            Fixed => (),
            Revolute {
                limits: Some((lo, hi)),
                ..
            }
            | Prismatic {
                limits: Some((lo, hi)),
                ..
            } => {
                if lo == hi {
                    state.position = lo;
                    state.velocity = Vec3::ZERO;
                } else if state.position < lo {
                    state.position = lo;
                    if state.velocity.x < 0. {
                        state.velocity.x = 0.;
                    }
                } else if state.position > hi {
                    state.position = hi;
                    if state.velocity.x > 0. {
                        state.velocity.x = 0.;
                    }
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                let prev_twist = self.soft_twist_branch[link];
                cur.joint.limit_ball_pose(&mut state, prev_twist, true)?;
                if swing_limit == Some(0.) {
                    state.velocity = Vec3::X * state.velocity.x;
                }
                if twist_limit.is_some_and(|(a, b)| a == b)
                    && let Some(axis) = safe_twist_axis(state.orientation)
                {
                    state.velocity -= axis * state.velocity.dot(axis);
                }
            }
            _ => (),
        }
        if state != self.states[link].joint {
            self.next.copy_from_slice(&self.states);
            self.next[link].joint = state;
            for j in link..self.links.len() {
                let l = &self.links[j];
                let parent = self.next[l.parent];
                self.next[j].refresh(l, parent)?;
            }
            core::mem::swap(&mut self.states, &mut self.next);
            self.ab_cache_valid = false;
        }
        self.soft_limits[link] = soft_limit;
        self.soft_twist_branch[link] = None;
        Ok(())
    }

    /// Returns the active RNEA gravity-compensation fraction in `0.0..=1.0`.
    pub fn gravity_compensation(&self) -> f32 {
        self.gravity_compensation
    }

    /// Sets the RNEA inverse-dynamics gravity-compensation fraction in `0.0..=1.0` applied on
    /// every substep to child joints (`0.0` = disabled, `1.0` = exact gravity cancellation).
    pub fn set_gravity_compensation(&mut self, factor: f32) -> Checked<()> {
        let factor = finite(factor)?;
        if !(0.0..=1.0).contains(&factor) {
            return Err(INVALID);
        }
        self.gravity_compensation = factor;
        Ok(())
    }

    /// Returns the persistent generalized feedforward torque/force vector on a child link.
    pub fn joint_feedforward_torque(&self, link: usize) -> Checked<Vec3> {
        if link == 0 {
            return Err(INVALID);
        }
        self.feedforward_tau
            .get(link)
            .copied()
            .ok_or(PhysicsError::InvalidHandle)
    }

    /// Sets a persistent generalized feedforward torque/force on a child link (1-DOF joints use `.x`).
    pub fn set_joint_feedforward_torque(&mut self, link: usize, torque: Vec3) -> Checked<()> {
        if link == 0 {
            return Err(INVALID);
        }
        let cur = self.links.get(link).ok_or(PhysicsError::InvalidHandle)?;
        let torque = vector(torque)?;
        match cur.joint {
            Fixed => {
                if torque != Vec3::ZERO {
                    return Err(INVALID);
                }
            }
            Revolute { .. } | Prismatic { .. } => {
                if torque.y != 0. || torque.z != 0. {
                    return Err(INVALID);
                }
            }
            Spherical { .. } => (),
        }
        self.feedforward_tau[link] = torque;
        Ok(())
    }

    /// Directly updates a child joint's generalized coordinates and velocities and refreshes FK.
    pub fn set_joint_state(&mut self, link: usize, mut state: JointState) -> Checked<()> {
        if link == 0 {
            return Err(INVALID);
        }
        let mut joint = self
            .links
            .get(link)
            .ok_or(PhysicsError::InvalidHandle)?
            .joint;
        if self.soft_limits[link].is_soft() {
            joint.validate_soft(&mut state)?;
        } else {
            joint.validate(&mut state)?;
        }
        self.next.copy_from_slice(&self.states);
        self.next[link].joint = state;
        for j in link..self.links.len() {
            let l = &self.links[j];
            let parent = self.next[l.parent];
            self.next[j].refresh(l, parent)?;
        }
        core::mem::swap(&mut self.states, &mut self.next);
        self.soft_twist_branch[link] = init_soft_twist_branch(
            joint,
            self.states[link].joint.orientation,
            self.soft_limits[link],
        );
        self.ab_cache_valid = false;
        Ok(())
    }

    /// Updates the root base pose and world-space twist and refreshes all descendant link kinematics.
    pub fn set_base_state(
        &mut self,
        world: Transform3,
        world_velocity: SpatialVec6,
    ) -> Checked<()> {
        let world = pose(world)?;
        let world_velocity = world_velocity.checked()?;
        if self.links[0].n == 0
            && (world_velocity.linear != Vec3::ZERO || world_velocity.angular != Vec3::ZERO)
        {
            return Err(INVALID);
        }
        self.next.copy_from_slice(&self.states);
        self.next[0].world = world;
        self.next[0].v = world_velocity.rotate(world.q.conjugate()).checked()?;
        for j in 1..self.links.len() {
            let l = &self.links[j];
            let parent = self.next[l.parent];
            self.next[j].refresh(l, parent)?;
        }
        core::mem::swap(&mut self.states, &mut self.next);
        self.ab_cache_valid = false;
        Ok(())
    }
}

/// Reusable storage for read-only articulated dynamics. Buffers grow to fit
/// the largest model seen. Topology is shared only for the duration of a call.
#[derive(Default)]
pub struct ArticulationPredictScratch {
    model: Option<ArticulationTree>,
    base_states: Vec<State>,
    base_soft_twist: Vec<Option<f32>>,
    velocities: Vec<(Vec3, Vec3)>,
}
impl ArticulationPredictScratch {
    fn evaluate<T>(
        &mut self,
        source: &ArticulationTree,
        f: impl FnOnce(&mut ArticulationTree, &mut Vec<(Vec3, Vec3)>) -> Checked<T>,
    ) -> Checked<T> {
        if self.model.is_none() {
            self.model = Some(ArticulationTree::new(Base::Fixed, Transform3::IDENTITY)?);
        }
        let model = self.model.as_mut().ok_or(INVALID)?;
        let old = core::mem::replace(&mut model.links, source.links.clone());
        model.states.clone_from(&source.states);
        model.drives.clone_from(&source.drives);
        model.wrenches.clone_from(&source.wrenches);
        model.soft_limits.clone_from(&source.soft_limits);
        model.feedforward_tau.clone_from(&source.feedforward_tau);
        model
            .soft_twist_branch
            .clone_from(&source.soft_twist_branch);
        model.gravity_compensation = source.gravity_compensation;
        model.max_mass = source.max_mass;
        model.min_mass_moment = source.min_mass_moment;
        model.reset_binary_scratch();
        let result = f(model, &mut self.velocities);
        model.links = old;
        result
    }
    fn evaluate_prepared<T>(
        &mut self,
        source: &ArticulationTree,
        f: impl FnOnce(
            &mut ArticulationTree,
            &mut Vec<State>,
            &mut Vec<Option<f32>>,
            &mut Vec<(Vec3, Vec3)>,
        ) -> Checked<T>,
    ) -> Checked<T> {
        if self.base_states.len() != source.link_count()
            || self.base_soft_twist.len() != source.link_count()
        {
            return Err(INVALID);
        }
        if self.model.is_none() {
            self.model = Some(ArticulationTree::new(Base::Fixed, Transform3::IDENTITY)?);
        }
        let model = self.model.as_mut().ok_or(INVALID)?;
        let old = core::mem::replace(&mut model.links, source.links.clone());
        model.states.clone_from(&self.base_states);
        model.drives.clone_from(&source.drives);
        model.wrenches.clone_from(&source.wrenches);
        model.soft_limits.clone_from(&source.soft_limits);
        model.feedforward_tau.clone_from(&source.feedforward_tau);
        model.soft_twist_branch.clone_from(&self.base_soft_twist);
        model.gravity_compensation = source.gravity_compensation;
        model.max_mass = source.max_mass;
        model.min_mass_moment = source.min_mass_moment;
        model.reset_binary_scratch();
        let result = f(
            model,
            &mut self.base_states,
            &mut self.base_soft_twist,
            &mut self.velocities,
        );
        model.links = old;
        result
    }
    fn write_com_velocity_delta(
        links: &[Link],
        before: &[State],
        after: &[State],
        velocities: &mut Vec<(Vec3, Vec3)>,
        out: &mut [(Vec3, Vec3)],
    ) -> Checked<bool> {
        velocities.clear();
        let mut changed = false;
        for (i, l) in links.iter().enumerate() {
            let b = before[i].v.rotate(before[i].world.q).checked()?;
            let a = after[i].v.rotate(after[i].world.q).checked()?;
            let dw = a.angular - b.angular;
            let arm = before[i].world.q.rotate(l.com);
            let dv = vector(a.linear - b.linear + dw.cross(arm))?;
            changed |= dv != Vec3::ZERO || dw != Vec3::ZERO;
            velocities.push((dv, vector(dw)?));
        }
        out[..velocities.len()].copy_from_slice(velocities);
        Ok(changed)
    }
    pub(crate) fn solve_ik(
        &mut self,
        tree: &ArticulationTree,
        target: IkTarget3d,
        mut settings: IkSettings3d,
        out: &mut [Transform3],
    ) -> Checked<IkResult3d> {
        if out.len() < tree.link_count() {
            return Err(INVALID);
        }
        self.evaluate(tree, |model, _| {
            // Commit only to scratch to refresh FK on branches off the target chain.
            settings.apply_to_tree = true;
            let result = model.solve_ik_target(target, settings, None)?;
            for (pose, state) in out.iter_mut().zip(&model.states) {
                *pose = state.world;
            }
            Ok(result)
        })
    }
    pub(crate) fn predict(
        &mut self,
        tree: &ArticulationTree,
        dt: f32,
        gravity: Vec3,
        out: &mut [Transform3],
    ) -> Checked<()> {
        if out.len() < tree.link_count() {
            return Err(INVALID);
        }
        self.evaluate(tree, |model, _| {
            model.substep(dt, gravity)?;
            for (dst, state) in out.iter_mut().zip(&model.states) {
                *dst = state.world;
            }
            Ok(())
        })
    }
    pub(crate) fn prepare_trial(
        &mut self,
        tree: &ArticulationTree,
        dt: f32,
        gravity: Vec3,
        prior: &[(usize, Vec3, Vec3)],
    ) -> Checked<()> {
        if !dt.is_finite() || dt < 0. {
            return Err(INVALID);
        }
        vector(gravity)?;
        for &(i, j, l) in prior {
            tree.link_world_pose(i)?;
            vector(j)?;
            vector(l)?;
        }
        if self.model.is_none() {
            self.model = Some(ArticulationTree::new(Base::Fixed, Transform3::IDENTITY)?);
        }
        let model = self.model.as_mut().ok_or(INVALID)?;
        let old = core::mem::replace(&mut model.links, tree.links.clone());
        model.states.clone_from(&tree.states);
        model.drives.clone_from(&tree.drives);
        model.wrenches.clone_from(&tree.wrenches);
        model.soft_limits.clone_from(&tree.soft_limits);
        model.feedforward_tau.clone_from(&tree.feedforward_tau);
        model.soft_twist_branch.clone_from(&tree.soft_twist_branch);
        model.gravity_compensation = tree.gravity_compensation;
        model.max_mass = tree.max_mass;
        model.min_mass_moment = tree.min_mass_moment;
        model.reset_binary_scratch();
        let res = (|| -> Checked<()> {
            if dt > 0. {
                model.substep(dt, gravity)?;
            }
            for &(i, j, l) in prior {
                let arm = model.states[i].world.q.rotate(model.links[i].com);
                ArticulationTree::project_loads(
                    &model.links,
                    &model.states,
                    core::iter::once((i, DVec3::from(arm), j, l)),
                    &mut model.work,
                )?;
                model.solve_impulse()?;
                model.integrate(1., false)?;
                model.commit_impulses();
            }
            self.base_states.clone_from(&model.states);
            self.base_soft_twist.clone_from(&model.soft_twist_branch);
            Ok(())
        })();
        model.links = old;
        res
    }
    pub(crate) fn trial_prepared(
        &mut self,
        tree: &ArticulationTree,
        link: usize,
        linear: Vec3,
        angular: Vec3,
        commit_scratch: bool,
        out: &mut [(Vec3, Vec3)],
    ) -> Checked<bool> {
        if out.len() < tree.link_count() {
            return Err(INVALID);
        }
        tree.link_world_pose(link)?;
        vector(linear)?;
        vector(angular)?;
        self.evaluate_prepared(tree, |model, base_states, base_soft_twist, velocities| {
            let arm = model.states[link].world.q.rotate(model.links[link].com);
            ArticulationTree::project_loads(
                &model.links,
                &model.states,
                core::iter::once((link, DVec3::from(arm), linear, angular)),
                &mut model.work,
            )?;
            model.solve_impulse()?;
            model.integrate(1., false)?;
            model.commit_impulses();
            let changed = Self::write_com_velocity_delta(
                &model.links,
                base_states,
                &model.states,
                velocities,
                out,
            )?;
            if commit_scratch && changed {
                base_states.clone_from(&model.states);
                base_soft_twist.clone_from(&model.soft_twist_branch);
            }
            Ok(changed)
        })
    }
    pub(crate) fn apply_prepared_to_tree(
        &mut self,
        tree: &mut ArticulationTree,
        link: usize,
        linear: Vec3,
        angular: Vec3,
        out: &mut [(Vec3, Vec3)],
    ) -> Checked<bool> {
        if out.len() < tree.link_count() {
            return Err(INVALID);
        }
        tree.link_world_pose(link)?;
        vector(linear)?;
        vector(angular)?;
        if self.base_states.len() != tree.link_count()
            || self.base_soft_twist.len() != tree.link_count()
        {
            return Err(INVALID);
        }
        if self.model.is_none() {
            self.model = Some(ArticulationTree::new(Base::Fixed, Transform3::IDENTITY)?);
        }
        let model = self.model.as_mut().ok_or(INVALID)?;
        let old = core::mem::replace(&mut model.links, tree.links.clone());
        model.states.clone_from(&self.base_states);
        model.drives.clone_from(&tree.drives);
        model.wrenches.clone_from(&tree.wrenches);
        model.soft_limits.clone_from(&tree.soft_limits);
        model.feedforward_tau.clone_from(&tree.feedforward_tau);
        model.soft_twist_branch.clone_from(&self.base_soft_twist);
        model.gravity_compensation = tree.gravity_compensation;
        model.max_mass = tree.max_mass;
        model.min_mass_moment = tree.min_mass_moment;
        model.reset_binary_scratch();
        let res = (|| -> Checked<bool> {
            let arm = model.states[link].world.q.rotate(model.links[link].com);
            ArticulationTree::project_loads(
                &model.links,
                &model.states,
                core::iter::once((link, DVec3::from(arm), linear, angular)),
                &mut model.work,
            )?;
            model.solve_impulse()?;
            model.integrate(1., false)?;
            model.commit_impulses();
            let changed = Self::write_com_velocity_delta(
                &model.links,
                &self.base_states,
                &model.states,
                &mut self.velocities,
                out,
            )?;
            if !changed {
                return Ok(false);
            }
            // Transfer the momentum-conserving velocity delta from the prepared
            // configuration onto the live tree atomically before committing scratch.
            tree.next.copy_from_slice(&tree.states);
            if tree.is_floating() {
                let (dv_com_w, dw0_w) = self.velocities[0];
                let q0_live = tree.next[0].world.q;
                let arm0_live = q0_live.rotate(tree.links[0].com);
                let dv_origin_w = vector(dv_com_w - dw0_w.cross(arm0_live))?;
                let dv_local = q0_live.inv_rotate(dv_origin_w);
                let dw_local = q0_live.inv_rotate(dw0_w);
                tree.next[0].v.linear = vector(tree.next[0].v.linear + dv_local)?;
                tree.next[0].v.angular = vector(tree.next[0].v.angular + dw_local)?;
            }
            for i in 1..tree.links.len() {
                let dqdot = model.states[i].joint.velocity - self.base_states[i].joint.velocity;
                tree.next[i].joint.velocity = vector(tree.next[i].joint.velocity + dqdot)?;
                let parent_v = tree.next[tree.links[i].parent].v;
                tree.next[i].refresh_velocity(&tree.links[i], parent_v)?;
            }
            core::mem::swap(&mut tree.states, &mut tree.next);
            self.base_states.clone_from(&model.states);
            self.base_soft_twist.clone_from(&model.soft_twist_branch);
            Ok(true)
        })();
        model.links = old;
        res
    }
    pub(crate) fn prepared_velocity_delta(
        &mut self,
        tree: &ArticulationTree,
        out: &mut [(Vec3, Vec3)],
    ) -> Checked<bool> {
        if out.len() < tree.link_count() || self.base_states.len() != tree.link_count() {
            return Err(INVALID);
        }
        Self::write_com_velocity_delta(
            &tree.links,
            &tree.states,
            &self.base_states,
            &mut self.velocities,
            out,
        )
    }
    pub(crate) fn trial(
        &mut self,
        tree: &ArticulationTree,
        impulses: &[(usize, Vec3, Vec3)],
        out: &mut [(Vec3, Vec3)],
    ) -> Checked<bool> {
        if out.len() < tree.link_count() {
            return Err(INVALID);
        }
        for &(i, j, k) in impulses {
            tree.link_world_pose(i)?;
            vector(j)?;
            vector(k)?;
        }
        self.evaluate(tree, |model, velocities| {
            let loads = impulses.iter().map(|&(i, j, k)| {
                let arm = model.states[i].world.q.rotate(model.links[i].com);
                (i, DVec3::from(arm), j, k)
            });
            ArticulationTree::project_loads(&model.links, &model.states, loads, &mut model.work)?;
            model.solve_impulse()?;
            model.integrate(1., false)?;
            model.commit_impulses();
            Self::write_com_velocity_delta(
                &tree.links,
                &tree.states,
                &model.states,
                velocities,
                out,
            )
        })
    }
}
