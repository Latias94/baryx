//! Gather solver-local peaks, then retire links only after the trial commits.
use super::*;
use baryx_core::events::JointBrokenEvent;
impl World2d {
    /// Set optional positive force and torque limits. Wakes both endpoints.
    pub fn set_joint_break_limits(
        &mut self,
        id: JointId,
        force: Option<f32>,
        torque: Option<f32>,
    ) -> Result<(), PhysicsError> {
        let mut d = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        d.break_force = force;
        d.break_torque = torque;
        d.validate_limits()?;
        self.joints[id.index as usize].desc = d;
        self.wake_body_internal(d.body_a.index as usize);
        self.wake_body_internal(d.body_b.index as usize);
        Ok(())
    }
    /// Reactions that broke joints on the last committed tick, ordered by handle.
    pub fn broken_joints(&self) -> &[JointBrokenEvent] {
        &self.events.broken_joints
    }
    pub(super) fn collect_breakage(&mut self) {
        self.solver_scratch.visit_reactions(|i, p| {
            let d = self.joints[i as usize].desc;
            if p.force.is_finite()
                && (d.break_force.is_some_and(|x| p.force > x)
                    || d.break_torque.is_some_and(|x| p.torque > x))
                && let Some(g) = self.joint_ids.generation_of(i)
            {
                self.events.broken_joints.push(JointBrokenEvent {
                    joint_id: JointId::from_raw(i, g),
                    body_a: d.body_a,
                    body_b: d.body_b,
                    force: p.force,
                    torque: p.torque,
                });
            }
        });
    }
    pub(super) fn commit_breakage(&mut self) -> Result<(), PhysicsError> {
        if self.events.broken_joints.is_empty() {
            return Ok(());
        }
        self.events.broken_joints.retain(|e| {
            ![e.body_a, e.body_b]
                .iter()
                .any(|id| self.bodies[id.index as usize].quarantined)
        });
        // StepEvents already canonicalized both colored and overflow results.
        for i in 0..self.events.broken_joints.len() {
            self.destroy_joint(self.events.broken_joints[i].joint_id)?;
        }
        self.pairs_dirty = true;
        self.refresh_joints();
        Ok(())
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Read the live joint and its reaction limits.
    pub fn joint_desc(&self, id: JointId) -> Option<&BreakableJointDesc2d> {
        self.inner.joint_desc(id)
    }
    /// Set the optional positive reaction limits, waking both endpoints.
    pub fn set_joint_break_limits(
        &mut self,
        id: JointId,
        force: Option<f32>,
        torque: Option<f32>,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_break_limits(id, force, torque)
    }
    /// Joints retired by the last step.
    pub fn broken_joints(&self) -> &[JointBrokenEvent] {
        self.inner.broken_joints()
    }
}
