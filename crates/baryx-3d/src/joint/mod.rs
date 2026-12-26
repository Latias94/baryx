//! Scalar soft constraints. Joint-frame X is the hinge or slide axis.
use crate::{
    BodyId, PhysicsError,
    body::*,
    path::{PathConstraint3d, PathMotor3d, PathRegistry, PathRotationMode3d},
};
use baryx_core::solver_sets::Softness;
use baryx_foundation::math::*;
use core::f32::consts::{PI, TAU};

mod desc;
mod math;
mod path_solver;
mod solver;
mod swing_twist;
#[cfg(test)]
mod tests;
mod types;

pub use desc::JointDesc3d;
use math::*;
pub(crate) use math::{
    angular_error, decompose_swing_twist_x, ellipse_closest_point, hinge_perpendicular_rows,
};
pub use types::{
    AngularLimitRange3d, AngularMotor3d, AngularMotorSpring3d, GearJoint3d, JointAxis3d,
    JointDrive3d, JointFrame3d, JointKind3d, PulleyJoint3d, RackAndPinionJoint3d,
    SwingTwistJoint3d, normalize_angular_limits,
};

/// Persistent warm-start impulses and tick-local Jacobians for one joint.
#[derive(Clone, Copy)]
pub(crate) struct Joint {
    pub(crate) frame: JointFrame3d,
    pub(crate) kind: JointKind3d,
    /// Frequency in Hz, capped at one eighth of the substep rate.
    pub hertz: f32,
    /// Damping ratio.
    pub zeta: f32,
    pub(crate) soft: Softness,
    pub(crate) ra: Vec3,
    pub(crate) rb: Vec3,
    pub(crate) base: Vec3,
    pub(crate) mass: SymMat3,
    pub(crate) angular_mass: SymMat3,
    pub(crate) linear: Vec3,
    pub(crate) angular: Vec3,
    pub(crate) rows: [f32; 7],
    // Unwrapped combined coordinate. Accumulate small increments instead of
    // subtracting two ever-growing angles, which loses low bits after many turns.
    pub(crate) phase: f32,
    previous: [Quat; 2],
    // Pulley COM offsets from fixed supports. Rack uses slot A for the
    // previous substep translation when integrating travel along its rail.
    pub(crate) spans: [Vec3; 2],
}

#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Warm,
    Push,
    Relax,
}

impl Default for Joint {
    fn default() -> Self {
        Self::new(Default::default(), JointKind3d::Spherical)
    }
}
