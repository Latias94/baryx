//! Read-only generalized dynamics and pose queries.
use super::*;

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
}
