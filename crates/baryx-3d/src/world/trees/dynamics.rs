//! Read-only generalized dynamics and pose queries.
use super::*;
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world) fn rebase(&mut self, delta: DVec3, pad: f32) -> Res {
        for entry in &mut self.entries {
            entry.origin = P::from_dvec3(host::subtract(entry.origin.to_dvec3(), delta));
            finite(valid_pos(entry.origin))?;
            entry.refresh_aabb(pad)?;
        }
        self.rebuild_links()
    }
}

impl<P: WorldPos3> World3dCore<P> {
    fn live_tree(&self, id: ArticulationId) -> Res<&ArticulationTree> {
        let e = self.s.trees.get(id)?;
        check(!e.quarantined)?;
        Ok(&e.tree)
    }

    /// Number of generalized coordinates, including six for a floating base.
    pub fn articulation_dof_count(&self, id: ArticulationId) -> Res<usize> {
        Ok(self.live_tree(id)?.dof_count())
    }

    /// Offset and count of this link's coordinates in a generalized force vector.
    pub fn articulation_link_dof_range(&self, link: ArticulationLinkId) -> Res<(usize, usize)> {
        self.live_tree(link.0)?.link_dof_range(link.1)
    }

    /// Write the full static holding effort for the supplied gravity, independent of the
    /// configured compensation fraction. Supply one output element per DOF.
    pub fn articulation_generalized_gravity_force(
        &self,
        id: ArticulationId,
        gravity: Vec3,
        out_tau: &mut [f32],
    ) -> Res {
        self.live_tree(id)?.read_bias(gravity, false, out_tau)
    }

    /// Write the velocity-dependent bias at the current pose, one value per DOF.
    pub fn articulation_coriolis_and_centrifugal_force(
        &self,
        id: ArticulationId,
        out_tau: &mut [f32],
    ) -> Res {
        self.live_tree(id)?.read_bias(Vec3::ZERO, true, out_tau)
    }

    /// Solve in the tree frame and write link poses including the base. The solution is
    /// applied only to scratch regardless of `settings.apply_to_tree`. Reuse scratch across ticks.
    pub fn articulation_solve_ik(
        &self,
        id: ArticulationId,
        target: IkTarget3d,
        settings: IkSettings3d,
        scratch: &mut ArticulationPredictScratch,
        out_poses: &mut [Transform3],
    ) -> Res<IkResult3d> {
        scratch.solve_ik(self.live_tree(id)?, target, settings, out_poses)
    }
    /// Predict one constrained substep without publishing changes. Poses are in
    /// the tree frame, in link order, including the base at index zero.
    pub fn predict_articulation_substep_poses(
        &self,
        id: ArticulationId,
        dt: f32,
        gravity: Vec3,
        scratch: &mut crate::ArticulationPredictScratch,
        out_poses: &mut [Transform3],
    ) -> Res {
        scratch.predict(self.live_tree(id)?, dt, gravity, out_poses)
    }
    /// Apply simultaneous (link index, linear impulse at COM, angular impulse)
    /// loads to scratch. Write world-axis (COM linear, angular) velocity changes
    /// for every link and return whether any velocity changed.
    pub fn trial_articulation_impulses(
        &self,
        id: ArticulationId,
        impulses: &[(usize, Vec3, Vec3)],
        scratch: &mut crate::ArticulationPredictScratch,
        out_velocities: &mut [(Vec3, Vec3)],
    ) -> Res<bool> {
        scratch.trial(self.live_tree(id)?, impulses, out_velocities)
    }

    /// Seed `scratch` from `id`, optionally advance by `(dt, gravity)`, and apply
    /// `prior` impulses sequentially so subsequent trials and commits evaluate at
    /// the exact predicted configuration without merging unilateral impulses.
    pub fn prepare_articulation_trial(
        &self,
        id: ArticulationId,
        dt: f32,
        gravity: Vec3,
        prior: &[(usize, Vec3, Vec3)],
        scratch: &mut crate::ArticulationPredictScratch,
    ) -> Res {
        scratch.prepare_trial(self.live_tree(id)?, dt, gravity, prior)
    }

    /// Test one candidate `(linear, angular)` COM impulse on `link` against the
    /// prepared scratch configuration without mutating `scratch` or the world.
    #[allow(clippy::too_many_arguments)]
    pub fn trial_prepared_articulation_impulse(
        &self,
        id: ArticulationId,
        link: usize,
        linear: Vec3,
        angular: Vec3,
        scratch: &mut crate::ArticulationPredictScratch,
        out_velocities: &mut [(Vec3, Vec3)],
    ) -> Res<bool> {
        scratch.trial_prepared(
            self.live_tree(id)?,
            link,
            linear,
            angular,
            false,
            out_velocities,
        )
    }

    /// Incrementally commit one `(linear, angular)` COM impulse to the prepared
    /// scratch configuration only (leaving the host world unchanged).
    #[allow(clippy::too_many_arguments)]
    pub fn advance_prepared_articulation_impulse(
        &self,
        id: ArticulationId,
        link: usize,
        linear: Vec3,
        angular: Vec3,
        scratch: &mut crate::ArticulationPredictScratch,
        out_velocities: &mut [(Vec3, Vec3)],
    ) -> Res<bool> {
        scratch.trial_prepared(
            self.live_tree(id)?,
            link,
            linear,
            angular,
            true,
            out_velocities,
        )
    }

    /// Commit one `(linear, angular)` COM impulse at the prepared configuration,
    /// transferring the resulting velocity delta onto the live tree and waking it.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_prepared_articulation_impulse(
        &mut self,
        id: ArticulationId,
        link: usize,
        linear: Vec3,
        angular: Vec3,
        scratch: &mut crate::ArticulationPredictScratch,
        out_velocities: &mut [(Vec3, Vec3)],
    ) -> Res<bool> {
        let index = self.s.trees.index(id)?;
        check(!self.s.trees.entries[index].quarantined)?;
        let e = &mut self.s.trees.entries[index];
        let changed =
            scratch.apply_prepared_to_tree(&mut e.tree, link, linear, angular, out_velocities)?;
        if changed {
            e.wake();
        }
        Ok(changed)
    }

    /// Write net world-axis (COM linear, angular) velocity changes between the
    /// live tree and the prepared scratch state.
    pub fn prepared_articulation_velocity_delta(
        &self,
        id: ArticulationId,
        scratch: &mut crate::ArticulationPredictScratch,
        out_velocities: &mut [(Vec3, Vec3)],
    ) -> Res<bool> {
        scratch.prepared_velocity_delta(self.live_tree(id)?, out_velocities)
    }
}
