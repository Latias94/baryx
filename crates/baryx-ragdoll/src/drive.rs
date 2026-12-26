use crate::{
    RagdollDrive3d, RagdollJointDesc3d,
    math::{clamp_angle, rotvec, wrap_pi},
};
use baryx_3d::{
    AngularLimitRange3d, AngularMotor3d, AngularMotorSpring3d, Quat, Vec3, normalize_angular_limits,
};
use baryx_foundation::math::{abs_f32, clamp_f32};
use core::f32::consts::PI;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Target {
    pub orientation: Quat,
    pub velocity: Vec3,
}

impl RagdollJointDesc3d {
    pub(crate) fn sample(self, previous: Option<Quat>, current: Quat, dt: f32) -> Target {
        let orientation = self.target(current);
        // Left delta: relative angular velocity in the parent's joint frame.
        let velocity = previous.map_or(Vec3::ZERO, |q| {
            let prev = self.target(q);
            if prev == orientation {
                Vec3::ZERO
            } else {
                let mut delta = rotvec(orientation * prev.conjugate());
                let st = self.limits.settings();
                if let AngularLimitRange3d::Limited(lo, hi) =
                    normalize_angular_limits(st.twist_min, st.twist_max)
                    && hi - lo >= PI - 1e-5
                {
                    let from = clamp_angle(prev.twist_angle(Vec3::X), lo, hi);
                    let to = clamp_angle(orientation.twist_angle(Vec3::X), lo, hi);
                    if abs_f32(to - from) >= PI - 1e-5 {
                        // Remove the twist first, then add the admissible unwrapped turn
                        // around the swung child axis in the parent frame.
                        let aligned = orientation * Quat::from_axis_angle(Vec3::X, from - to);
                        delta = rotvec(aligned * prev.conjugate())
                            + orientation.rotate(Vec3::X) * (to - from);
                    }
                }
                (delta * (1. / dt)).flush_subnormal()
            }
        });
        Target {
            orientation,
            velocity,
        }
    }

    // Unwrap an overextended joint beside its nearest stop, then limit the
    // signed step continuously so the quaternion servo follows the legal arc.
    pub(crate) fn legal_goal(self, current: Quat, goal: Quat) -> Quat {
        let st = self.limits.settings();
        let AngularLimitRange3d::Limited(lo, hi) =
            normalize_angular_limits(st.twist_min, st.twist_max)
        else {
            return goal;
        };
        let angle = current.twist_angle(Vec3::X);
        let nearest = clamp_angle(angle, lo, hi);
        let from = nearest + wrap_pi(angle - nearest);
        let to = clamp_angle(goal.twist_angle(Vec3::X), lo, hi);
        let step = to - from;
        let turn = clamp_f32(step, -PI + 1e-4, PI - 1e-4);
        if turn == step {
            return goal;
        }
        (goal * Quat::from_axis_angle(Vec3::X, turn - step))
            .normalize()
            .canonical_hemisphere()
    }
}

pub(crate) fn motor(g: RagdollDrive3d, target: Target, hinge: bool) -> Option<AngularMotor3d> {
    let spring = AngularMotorSpring3d::stiffness_damping(g.stiffness, g.damping, g.max_torque);
    if spring.max_torque <= 0.0 {
        return None;
    }
    Some(AngularMotor3d::position_and_velocity(
        target.orientation,
        target.velocity,
        if hinge {
            AngularMotorSpring3d::OFF
        } else {
            spring
        },
        spring,
    ))
}
