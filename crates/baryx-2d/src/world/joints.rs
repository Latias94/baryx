//! 2D joint lifecycle management and descriptor validation.

use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Creates a 2D constraint joint connecting `desc.body_a` and `desc.body_b`.
    pub fn create_joint(&mut self, mut desc: JointDesc2d) -> Result<JointId, PhysicsError> {
        desc.validate_limits()?;
        if desc.body_a == desc.body_b
            || !self
                .body_ids
                .is_valid(desc.body_a.index, desc.body_a.generation)
            || !self
                .body_ids
                .is_valid(desc.body_b.index, desc.body_b.generation)
        {
            return Err(PhysicsError::InvalidHandle);
        }
        if !desc.hertz.is_finite() || !desc.damping_ratio.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if desc.hertz < 0.0 || desc.damping_ratio < 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        if matches!(desc.kind, JointKind2d::Filter) && desc.collide_connected {
            return Err(PhysicsError::InvalidParameter);
        }
        normalize_joint_kind(&mut desc.kind)?;

        let (index, generation) = self.joint_ids.try_alloc()?;
        let j_idx = index as usize;
        if self.joints.len() <= j_idx {
            self.joints.resize(j_idx + 1, JointRecord2d::default());
        }
        self.removals.invalidate();
        self.joints[j_idx] = JointRecord2d {
            last_h: 0.0,
            alive: true,
            desc,
            linear_impulse: Vec2::ZERO,
            angular_impulse: 0.0,
            motor_impulse: 0.0,
            limit_impulse: 0.0,
            spring: None,
            spring_impulse: 0.0,
        };
        if !desc.collide_connected {
            self.bodies[desc.body_a.index as usize].non_colliding_joint_count += 1;
            self.bodies[desc.body_b.index as usize].non_colliding_joint_count += 1;
        }
        self.joints_dirty = true;
        // Wake joined dynamic bodies.
        self.wake_body_internal(desc.body_a.index as usize);
        self.wake_body_internal(desc.body_b.index as usize);
        Ok(JointId::from_raw(index, generation))
    }

    /// Destroys a previously created joint.
    pub fn destroy_joint(&mut self, joint_id: JointId) -> Result<(), PhysicsError> {
        if !self.joint_ids.is_valid(joint_id.index, joint_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let j_idx = joint_id.index as usize;
        let ba = self.joints[j_idx].desc.body_a.index as usize;
        let bb = self.joints[j_idx].desc.body_b.index as usize;
        if !self.joints[j_idx].desc.collide_connected {
            self.bodies[ba].non_colliding_joint_count =
                self.bodies[ba].non_colliding_joint_count.saturating_sub(1);
            self.bodies[bb].non_colliding_joint_count =
                self.bodies[bb].non_colliding_joint_count.saturating_sub(1);
        }
        self.joints_dirty = true;
        self.joints[j_idx].alive = false;
        self.joint_ids.free(joint_id.index, joint_id.generation);
        // Both push and pull stepping retire broken links after sleep publication.
        // Waking one endpoint can move its entire component into the awake BVH.
        let before = self.active.len();
        self.wake_body_internal(ba);
        self.wake_body_internal(bb);
        if self.active.len() > before
            && self
                .events
                .broken_joints
                .binary_search_by_key(&joint_id, |e| e.joint_id)
                .is_ok()
        {
            self.profile.sleeping_bodies = self
                .profile
                .sleeping_bodies
                .saturating_sub(self.active.len() - before);
        }
        Ok(())
    }
}

pub(super) fn normalize_joint_kind(kind: &mut JointKind2d) -> Result<(), PhysicsError> {
    validate_joint_kind(kind)?;
    if let JointKind2d::Revolute {
        max_friction_torque,
        ..
    } = kind
    {
        *max_friction_torque = flush_subnormal_f32(*max_friction_torque);
    }
    Ok(())
}

pub(super) fn validate_joint_kind(kind: &JointKind2d) -> Result<(), PhysicsError> {
    match *kind {
        JointKind2d::Revolute {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
            enable_limit,
            lower_angle,
            upper_angle,
            motor_speed,
            max_motor_torque,
            max_friction_torque,
            ..
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !reference_angle.is_finite()
                || !lower_angle.is_finite()
                || !upper_angle.is_finite()
                || !motor_speed.is_finite()
                || !max_motor_torque.is_finite()
                || !max_friction_torque.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if max_motor_torque < 0.0
                || max_friction_torque < 0.
                || (enable_limit
                    && (lower_angle > upper_angle
                        || abs_f32(lower_angle) > core::f32::consts::PI
                        || abs_f32(upper_angle) > core::f32::consts::PI))
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Distance {
            local_anchor_a,
            local_anchor_b,
            length,
            min_length,
            max_length,
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !length.is_finite()
                || !min_length.is_finite()
                || !max_length.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if length < 0.0
                || min_length < 0.0
                || max_length < min_length
                || (min_length == max_length && min_length != length)
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Weld {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !reference_angle.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
        }
        JointKind2d::Prismatic {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            reference_angle,
            enable_limit,
            lower_translation,
            upper_translation,
            motor_speed,
            max_motor_force,
            ..
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !local_axis_a.is_finite()
                || !reference_angle.is_finite()
                || !lower_translation.is_finite()
                || !upper_translation.is_finite()
                || !motor_speed.is_finite()
                || !max_motor_force.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if local_axis_a.length_squared() < 1.0e-8
                || max_motor_force < 0.0
                || (enable_limit && lower_translation > upper_translation)
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Motor {
            linear_offset,
            angular_offset,
            max_force,
            max_torque,
            correction_factor,
        } => {
            if !linear_offset.is_finite()
                || !angular_offset.is_finite()
                || !max_force.is_finite()
                || !max_torque.is_finite()
                || !correction_factor.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if max_force < 0.0 || max_torque < 0.0 || !(0.0..=1.0).contains(&correction_factor) {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Wheel {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            enable_limit,
            lower_translation,
            upper_translation,
            motor_speed,
            max_motor_torque,
            spring_hertz,
            spring_damping_ratio,
            ..
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !local_axis_a.is_finite()
                || !lower_translation.is_finite()
                || !upper_translation.is_finite()
                || !motor_speed.is_finite()
                || !max_motor_torque.is_finite()
                || !spring_hertz.is_finite()
                || !spring_damping_ratio.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if local_axis_a.length_squared() < 1.0e-8
                || max_motor_torque < 0.0
                || spring_hertz < 0.0
                || spring_damping_ratio < 0.0
                || (enable_limit && lower_translation > upper_translation)
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Filter => {}
        JointKind2d::Mover {
            target_linear_velocity,
            max_force,
        } => {
            if !target_linear_velocity.is_finite() || !max_force.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if max_force.x < 0.0 || max_force.y < 0.0 {
                return Err(PhysicsError::InvalidParameter);
            }
        }
        JointKind2d::Pogo {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            rest_length,
            spring_hertz,
            spring_damping_ratio,
        } => {
            if !local_anchor_a.is_finite()
                || !local_anchor_b.is_finite()
                || !local_axis_a.is_finite()
                || !rest_length.is_finite()
                || !spring_hertz.is_finite()
                || !spring_damping_ratio.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            if local_axis_a.length_squared() < 1.0e-8
                || rest_length < 0.0
                || spring_hertz < 0.0
                || spring_damping_ratio < 0.0
            {
                return Err(PhysicsError::InvalidParameter);
            }
        }
    }
    Ok(())
}
