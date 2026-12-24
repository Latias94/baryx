use baryx_3d::{Quat, Vec3};
use baryx_foundation::math::{Mat3, SymMat3, atan2, max_f32};
use core::f32::consts::PI;

use crate::{
    RagdollDrive3d, RagdollJointDesc3d, RagdollJointLimits3d,
    math::{Res, finite, rotvec, wrap_pi},
};

#[derive(Clone, Copy)]
pub(crate) struct AngularMotion {
    body_rotation: Quat,
    angular_velocity: Vec3,
    inverse_inertia: SymMat3,
}

impl AngularMotion {
    pub(crate) fn new(
        body_rotation: Quat,
        angular_velocity: Vec3,
        local_inverse_inertia: SymMat3,
    ) -> Self {
        Self {
            body_rotation,
            angular_velocity,
            inverse_inertia: SymMat3::rotate_sym(
                Mat3::from_quat(body_rotation),
                local_inverse_inertia,
            ),
        }
    }

    pub(crate) fn apply_impulse(&mut self, impulse: Vec3) {
        self.angular_velocity += self.inverse_inertia.mul_vec3(impulse);
    }
}

// Factor q = swing * twist and choose the branch centered on the joint limits.
pub(crate) fn swing_and_twist(q: Quat, (lo, hi): (f32, f32)) -> (Quat, f32) {
    let angle = q.twist_angle(Vec3::X);
    let mid = 0.5 * (lo + hi);
    let swing = (q * Quat::from_axis_angle(Vec3::X, -angle)).normalize();
    (swing, mid + wrap_pi(angle - mid))
}

pub(crate) fn joint_impulse(
    joint: RagdollJointDesc3d,
    [parent, child]: [AngularMotion; 2],
    drive: Option<(RagdollDrive3d, Quat)>,
    dt: f32,
) -> Res<Vec3> {
    let parent_frame = (parent.body_rotation * joint.parent_frame.q).normalize();
    let child_frame = (child.body_rotation * joint.child_frame.q).normalize();
    let relative_velocity = child.angular_velocity - parent.angular_velocity;
    let response = parent.inverse_inertia + child.inverse_inertia;
    let mut impulse = Vec3::ZERO;
    if let Some((gains, target)) =
        drive.map(|(gains, target)| (gains.limited_by(joint.drive), target))
        && gains.max_torque > 0.0
    {
        let relative = parent_frame.inv_mul(child_frame).normalize();
        let (hinge, error) = match joint.limits {
            RagdollJointLimits3d::Revolute { angle }
            | RagdollJointLimits3d::SwingTwist {
                swing: 0.0,
                twist: angle,
            } => {
                let axis = parent_frame.rotate(Vec3::X);
                let mid = 0.5 * (angle.0 + angle.1);
                let unwrap = |q: Quat| mid + wrap_pi(q.twist_angle(Vec3::X) - mid);
                (Some(axis), axis * (unwrap(target) - unwrap(relative)))
            }
            RagdollJointLimits3d::SwingTwist { twist, .. } => {
                let (swing, angle) = swing_and_twist(relative, twist);
                let (goal, desired) = swing_and_twist(target, twist);
                let swing_error = rotvec(goal * swing.conjugate());
                let twist_error = swing.rotate(Vec3::X) * (desired - angle);
                (None, parent_frame.rotate(swing_error + twist_error))
            }
        };
        // Evaluating the spring at the end of the tick adds h*k to implicit damping.
        let damping = gains.damping + dt * gains.stiffness;
        let rhs = error * gains.stiffness - relative_velocity * damping;
        let scale = dt * damping;
        finite(rhs.is_finite() && scale.is_finite())?;
        let torque = if let Some(axis) = hinge {
            let denom = 1.0 + scale * axis.dot(response.mul_vec3(axis));
            finite(denom.is_finite())?;
            axis * (axis.dot(rhs) / denom)
        } else {
            let matrix = Mat3 {
                x_axis: Vec3::X + response.mul_vec3(Vec3::X) * scale,
                y_axis: Vec3::Y + response.mul_vec3(Vec3::Y) * scale,
                z_axis: Vec3::Z + response.mul_vec3(Vec3::Z) * scale,
            };
            finite(
                matrix.x_axis.is_finite() && matrix.y_axis.is_finite() && matrix.z_axis.is_finite(),
            )?;
            matrix.solve_or_zero(rhs)
        };
        finite(torque.is_finite())?;
        impulse = cap_torque(torque, gains.max_torque) * dt;
    }
    if let RagdollJointLimits3d::SwingTwist { swing, .. } = joint.limits
        && swing > 0.0
        && swing < PI
    {
        // Limit the post-drive outward speed so the motor cannot push through the cone.
        let velocity = relative_velocity + response.mul_vec3(impulse);
        let axis_a = parent_frame.rotate(Vec3::X);
        let axis_b = child_frame.rotate(Vec3::X);
        let cross = axis_a.cross(axis_b);
        let sine = cross.length();
        let cosine = axis_a.dot(axis_b);
        let angle = atan2(sine, cosine);
        let axis = if sine > 1e-6 {
            cross * (1.0 / sine)
        } else if cosine >= 0.0 {
            (velocity - axis_a * axis_a.dot(velocity)).normalize_or_zero()
        } else {
            parent_frame.rotate(Vec3::Y)
        };
        let gap = swing - angle;
        let goal = (if gap < 0.0 { 0.25 * gap } else { gap }) / dt;
        let excess = velocity.dot(axis) - goal;
        let inverse_mass = axis.dot(response.mul_vec3(axis));
        if excess > 0.0 && inverse_mass > 0.0 {
            impulse -= axis * (excess / inverse_mass);
        }
    }
    finite(impulse.is_finite())?;
    Ok(impulse.flush_subnormal())
}

fn cap_torque(torque: Vec3, cap: f32) -> Vec3 {
    let a = torque.abs();
    let scale = max_f32(a.x, max_f32(a.y, a.z));
    if scale <= 0.5 * cap {
        return torque;
    }
    // Divide components directly so even f32::MAX needs no subnormal reciprocal.
    let scaled = Vec3::new(torque.x / scale, torque.y / scale, torque.z / scale);
    let limit = cap / scaled.length();
    if scale > limit {
        scaled * limit
    } else {
        torque
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_3d::Transform3;

    fn motion(q: Quat) -> AngularMotion {
        AngularMotion::new(q, Vec3::ZERO, SymMat3::from_diagonal(Vec3::splat(1.0)))
    }

    #[test]
    fn diagonal_swing_triggers_the_radial_limit() {
        let joint = RagdollJointDesc3d {
            parent_frame: Transform3::IDENTITY,
            child_frame: Transform3::IDENTITY,
            limits: RagdollJointLimits3d::SwingTwist {
                swing: 0.2,
                twist: (-0.9, 0.9),
            },
            drive: RagdollDrive3d::default(),
        };
        let diagonal = (Vec3::Y + Vec3::Z).normalize_or_zero();
        let poses = |angle| {
            [
                motion(Quat::IDENTITY),
                motion(Quat::from_axis_angle(diagonal, angle)),
            ]
        };
        assert_eq!(
            joint_impulse(joint, poses(0.18), None, 0.01).unwrap(),
            Vec3::ZERO
        );
        let impulse = joint_impulse(joint, poses(0.28), None, 0.01).unwrap();
        assert!(
            (impulse + diagonal).length() < 1e-5,
            "cone impulse {impulse:?}"
        );
    }

    #[test]
    fn hinge_pd_matches_implicit_scalar_oracle_and_caps_effort() {
        let gains = RagdollDrive3d {
            stiffness: 80.0,
            damping: 12.0,
            max_torque: 100.0,
        };
        let joint = RagdollJointDesc3d {
            parent_frame: Transform3::IDENTITY,
            child_frame: Transform3::IDENTITY,
            limits: RagdollJointLimits3d::Revolute { angle: (-1.0, 1.0) },
            drive: gains,
        };
        let dt = 0.02;
        let target = Quat::from_axis_angle(Vec3::X, 0.6);
        let poses = || [motion(Quat::IDENTITY), motion(Quat::IDENTITY)];
        let expected = dt * 48.0 / (1.0 + dt * 2.0 * (12.0 + dt * 80.0));
        let result = joint_impulse(joint, poses(), Some((gains, target)), dt).unwrap();
        assert!((result - Vec3::X * expected).length() < 1e-5);
        let capped = RagdollDrive3d {
            max_torque: 1.0,
            ..gains
        };
        let result = joint_impulse(joint, poses(), Some((capped, target)), dt).unwrap();
        assert!((result - Vec3::X * dt).length() < 1e-6);
    }
}
