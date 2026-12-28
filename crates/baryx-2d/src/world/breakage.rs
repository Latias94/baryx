//! Gather solver-local peaks, then retire links only after the trial commits.
use super::*;
use baryx_core::events::JointBrokenEvent;
use baryx_foundation::math::min_f64;
impl<Pos: WorldPos2> storage::World2d<Pos> {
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

        self.refresh_joints();
        Ok(())
    }
}
