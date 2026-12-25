use crate::{
    RagdollAsset3d, RagdollDrive3d, RagdollJointDesc3d,
    math::{clamp_angle, rotvec},
};
use baryx_3d::{
    AngularLimitRange3d, AngularMotor3d, AngularMotorSpring3d, Quat, Vec3, normalize_angular_limits,
};
use baryx_foundation::math::{abs_f32, min_f64, sqrt_f64};
use core::f32::consts::{PI, TAU};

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

    // Native quaternion servos choose the short arc. For a bounded interval wider
    // than pi, route through an interior waypoint if the short arc crosses a stop.
    pub(crate) fn legal_goal(self, current: Quat, goal: Quat) -> Quat {
        let st = self.limits.settings();
        let AngularLimitRange3d::Limited(lo, hi) =
            normalize_angular_limits(st.twist_min, st.twist_max)
        else {
            return goal;
        };
        if hi - lo < PI - 1e-5 {
            return goal;
        }
        let from = clamp_angle(current.twist_angle(Vec3::X), lo, hi);
        let to = clamp_angle(goal.twist_angle(Vec3::X), lo, hi);
        if abs_f32(to - from) < PI - 1e-5 {
            return goal;
        }
        (goal * Quat::from_axis_angle(Vec3::X, (from - to) * 0.5))
            .normalize()
            .canonical_hemisphere()
    }
}

// Joint-space inverse moments at bind. Convert physical PD coefficients to
// natural frequencies once per channel without depending on the current pose.
#[derive(Clone, Copy)]
pub(crate) struct MotorMass {
    twist: f32,
    swing: f32,
}
impl MotorMass {
    pub(crate) fn new(
        asset: &RagdollAsset3d,
        parent: usize,
        child: usize,
        joint: RagdollJointDesc3d,
    ) -> Self {
        let inverse = |axis| {
            let a = joint.parent_frame.q.rotate(axis);
            let b = joint.child_frame.q.rotate(axis);
            let m = asset.mass_properties();
            a.dot(m[parent].inv_inertia.mul_vec3(a)) + b.dot(m[child].inv_inertia.mul_vec3(b))
        };
        Self {
            twist: inverse(Vec3::X),
            swing: 0.5 * (inverse(Vec3::Y) + inverse(Vec3::Z)),
        }
    }
    pub(crate) fn motor(
        self,
        g: RagdollDrive3d,
        target: Target,
        hinge: bool,
    ) -> Option<AngularMotor3d> {
        if g.max_torque == 0. || (g.stiffness == 0. && g.damping == 0.) {
            return None;
        }
        let spring = |inv: f32| {
            let omega = sqrt_f64(g.stiffness as f64 * inv as f64);
            let ratio = if omega > 0. {
                g.damping as f64 * inv as f64 / (2. * omega)
            } else {
                0.
            };
            AngularMotorSpring3d::new(
                (omega / TAU as f64) as f32,
                min_f64(ratio, f32::MAX as f64) as f32,
                g.max_torque,
            )
        };
        Some(AngularMotor3d::position_and_velocity(
            target.orientation,
            target.velocity,
            if hinge {
                AngularMotorSpring3d::OFF
            } else {
                spring(self.swing)
            },
            spring(self.twist),
        ))
    }
}
