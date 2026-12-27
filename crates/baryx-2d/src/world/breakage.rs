//! Gather solver-local peaks, then retire links only after the trial commits.
use super::*;
use baryx_core::events::JointBrokenEvent;
use baryx_foundation::math::min_f64;
impl World2d {
    /// Set optional positive force and torque limits. Wakes both endpoints.
    pub fn set_joint_break_limits(
        &mut self,
        id: JointId,
        force: Option<f32>,
        torque: Option<f32>,
    ) -> Result<(), PhysicsError> {
        let mut d = *self
            .breakable_joint_desc(id)
            .ok_or(PhysicsError::InvalidHandle)?;
        d.break_force = force;
        d.break_torque = torque;
        d.validate_limits()?;
        self.joints[id.index as usize].desc.descriptor = d;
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
            if (d
                .break_impulse
                .is_some_and(|x| p.force_impulse > f64::from(x))
                || d.break_force.is_some_and(|x| p.exceeds_force(x))
                || d.break_torque.is_some_and(|x| p.exceeds_torque(x)))
                && let Some(g) = self.joint_ids.generation_of(i)
            {
                self.events.broken_joints.push(JointBrokenEvent {
                    joint_id: JointId::from_raw(i, g),
                    body_a: d.body_a,
                    body_b: d.body_b,
                    force: min_f64(p.force, f64::from(f32::MAX)) as f32,
                    torque: min_f64(p.torque, f64::from(f32::MAX)) as f32,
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
    /// Borrow the live joint descriptor.
    pub fn joint_desc(&self, id: JointId) -> Option<&JointDesc2d> {
        self.inner.joint_desc(id)
    }
    /// Borrow the live descriptor including its optional reaction limits.
    pub fn breakable_joint_desc(&self, id: JointId) -> Option<&BreakableJointDesc2d> {
        self.inner.breakable_joint_desc(id)
    }
    /// Return the force and torque limits, or None for a stale handle.
    pub fn joint_break_limits(&self, id: JointId) -> Option<(Option<f32>, Option<f32>)> {
        self.inner.joint_break_limits(id)
    }
    /// Visit every live joint in slot order.
    pub fn visit_joints(&self, f: impl FnMut(JointId, &JointDesc2d)) {
        self.inner.visit_joints(f)
    }
    /// Visit every live joint with its optional reaction limits, in slot order.
    pub fn visit_breakable_joints(&self, f: impl FnMut(JointId, &BreakableJointDesc2d)) {
        self.inner.visit_breakable_joints(f)
    }
    /// Replace joint parameters while preserving both reaction limits.
    pub fn set_joint_parameters(
        &mut self,
        id: JointId,
        joint: JointDesc2d,
    ) -> Result<(), PhysicsError> {
        self.inner.set_joint_parameters(id, joint)
    }
    /// Replace joint parameters and both optional reaction limits together.
    pub fn set_breakable_joint_parameters(
        &mut self,
        id: JointId,
        d: BreakableJointDesc2d,
    ) -> Result<(), PhysicsError> {
        self.inner.set_breakable_joint_parameters(id, d)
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
