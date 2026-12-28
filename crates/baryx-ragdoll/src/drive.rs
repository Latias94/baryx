use crate::{HitReactionBlend3d, RagdollAsset3d, state::ControlStorage};
use crate::{
    RagdollDrive3d, RagdollJointDesc3d,
    math::{clamp_angle, rotvec, wrap_pi},
};
use baryx_3d::{
    AngularLimitRange3d, AngularMotor3d, AngularMotorSpring3d, Quat, Vec3, normalize_angular_limits,
};
use baryx_foundation::math::{abs_f32, clamp_f32, flush_subnormal_f32};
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

pub(crate) fn controlled_gains(
    mut gains: RagdollDrive3d,
    asset: &RagdollAsset3d,
    bone: usize,
    control: &ControlStorage,
    hit: HitReactionBlend3d,
) -> RagdollDrive3d {
    if control.control_enabled() {
        let scale = control.bone_control(bone);
        gains.stiffness = flush_subnormal_f32(gains.stiffness * scale.stiffness_scale);
        gains.damping = flush_subnormal_f32(gains.damping * scale.damping_scale);
        gains.max_torque = flush_subnormal_f32(gains.max_torque * scale.max_torque_scale);
    }
    if hit.is_active() && asset.is_in_subtree(bone, hit.bone_index) {
        gains.stiffness = flush_subnormal_f32(gains.stiffness * hit.stiffness_scale());
        gains.damping = flush_subnormal_f32(gains.damping * hit.damping_scale());
    }
    gains
}

#[cfg(feature = "articulation")]
pub(crate) fn twist_limits(limits: crate::RagdollJointLimits3d) -> Option<(f32, f32)> {
    let settings = limits.settings();
    match normalize_angular_limits(settings.twist_min, settings.twist_max) {
        AngularLimitRange3d::Free => None,
        AngularLimitRange3d::Locked(angle) => Some((angle, angle)),
        AngularLimitRange3d::Limited(lo, hi) => Some((lo, hi)),
    }
}

#[cfg(feature = "articulation")]
pub(crate) fn articulation_drive(
    joint: RagdollJointDesc3d,
    gains: RagdollDrive3d,
    target: Target,
) -> Option<baryx_3d::Drive> {
    if gains.max_torque <= 0. {
        return None;
    }
    let (target_pos, target_orientation) = if let Some((lo, hi)) = twist_limits(joint.limits)
        && joint.limits.settings().normal_half_cone_angle == 0.
    {
        (
            Vec3::X * clamp_angle(target.orientation.twist_angle(Vec3::X), lo, hi),
            None,
        )
    } else {
        (Vec3::ZERO, Some(target.orientation))
    };
    Some(baryx_3d::Drive {
        stiffness: gains.stiffness,
        damping: gains.damping,
        max_force: gains.max_torque,
        target_pos,
        target_orientation,
        target_vel: target.velocity,
    })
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
