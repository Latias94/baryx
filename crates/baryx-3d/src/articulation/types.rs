use super::*;

/// Passive per-joint dynamical properties in generalized joint coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArticulationJointDynamics {
    /// Reflected rotor inertia added to the joint's generalized diagonal (`>= 0`).
    pub armature: f32,
    /// Passive viscous joint damping (`>= 0`, implicit backward-Euler).
    pub damping: f32,
    /// Dry Coulomb joint friction force or torque limit (`>= 0`).
    pub friction: f32,
}
impl ArticulationJointDynamics {
    pub(crate) fn validated(mut self) -> Checked<Self> {
        self.armature = finite(self.armature)?;
        self.damping = finite(self.damping)?;
        self.friction = finite(self.friction)?;
        if self.armature < 0. || self.damping < 0. || self.friction < 0. {
            return Err(INVALID);
        }
        Ok(self)
    }
}

/// Optional compliant spring-damper parameters for soft joint limits on an [`ArticulationTree`].
///
/// When [`Self::stiffness`] is `0.0` (the default), joint limits act as hard unilateral stops.
/// When [`Self::stiffness`] is strictly positive, exceeding a non-locked anatomical limit engages
/// an implicit backward-Euler restoring spring-damper without discontinuous velocity spikes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArticulationSoftLimit {
    /// Restoring spring stiffness in N m/rad (or N/m for prismatic). `0.0` selects a hard stop.
    pub stiffness: f32,
    /// Viscous damping active past the limit in N m s/rad (or N s/m). Must be `>= 0.0`.
    pub damping: f32,
}
impl ArticulationSoftLimit {
    /// Default hard stop (`stiffness = 0.0`, `damping = 0.0`).
    pub const HARD: Self = Self {
        stiffness: 0.0,
        damping: 0.0,
    };
    /// Constructs a soft-limit spring-damper descriptor.
    pub const fn new(stiffness: f32, damping: f32) -> Self {
        Self { stiffness, damping }
    }
    /// Returns `true` when compliant soft-limit spring dynamics are enabled.
    pub const fn is_soft(self) -> bool {
        self.stiffness > 0.0
    }
    pub(crate) fn validated(mut self) -> Checked<Self> {
        self.stiffness = finite(self.stiffness)?;
        self.damping = finite(self.damping)?;
        if self.stiffness < 0. || self.damping < 0. {
            return Err(INVALID);
        }
        if self.stiffness == 0. && self.damping > 0. {
            return Err(INVALID);
        }
        Ok(self)
    }
}

/// End-effector target for deterministic Damped Least-Squares multibody inverse kinematics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkTarget3d {
    /// Link index in the [`ArticulationTree`] (`0..link_count()`).
    pub link: usize,
    /// Material point in `link`'s local inboard frame to drive toward [`Self::target_position`].
    pub local_point: Vec3,
    /// Desired world-space position of [`Self::local_point`].
    pub target_position: Vec3,
    /// Optional desired world-space orientation of `link`.
    pub target_orientation: Option<Quat>,
    /// Linear error weight (`>= 0.0`).
    pub position_weight: f32,
    /// Angular error weight (`>= 0.0`, used when [`Self::target_orientation`] is `Some`).
    pub orientation_weight: f32,
}
impl IkTarget3d {
    /// Creates a position-only IK target for `local_point` on `link`.
    pub const fn position(link: usize, local_point: Vec3, target_position: Vec3) -> Self {
        Self {
            link,
            local_point,
            target_position,
            target_orientation: None,
            position_weight: 1.0,
            orientation_weight: 0.0,
        }
    }
    /// Creates a combined position-and-orientation IK target for `link`.
    pub const fn pose(
        link: usize,
        local_point: Vec3,
        target_position: Vec3,
        target_orientation: Quat,
    ) -> Self {
        Self {
            link,
            local_point,
            target_position,
            target_orientation: Some(target_orientation),
            position_weight: 1.0,
            orientation_weight: 1.0,
        }
    }
    pub(super) fn validated(mut self, link_count: usize) -> Checked<Self> {
        if self.link >= link_count {
            return Err(PhysicsError::InvalidHandle);
        }
        self.local_point = vector(self.local_point)?;
        self.target_position = vector(self.target_position)?;
        if let Some(q) = &mut self.target_orientation {
            *q = rotation(*q)?;
        }
        self.position_weight = finite(self.position_weight)?;
        self.orientation_weight = finite(self.orientation_weight)?;
        if self.position_weight < 0. || self.orientation_weight < 0. {
            return Err(INVALID);
        }
        if self.position_weight == 0.
            && (self.target_orientation.is_none() || self.orientation_weight == 0.)
        {
            return Err(INVALID);
        }
        Ok(self)
    }
}

/// Solver settings for [`ArticulationTree::solve_ik_target`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkSettings3d {
    /// Levenberg-Marquardt singular-value damping factor (`> 0.0`).
    pub damping: f32,
    /// Maximum number of DLS iterations (`>= 1`).
    pub max_iterations: u32,
    /// Maximum per-iteration coordinate step in radians or metres (`> 0.0`).
    pub max_step: f32,
    /// Linear convergence threshold in metres (`>= 0.0`).
    pub position_tolerance: f32,
    /// Angular convergence threshold in radians (`>= 0.0`).
    pub orientation_tolerance: f32,
    /// Whether a floating root (`Base::Floating`) may move during IK.
    pub allow_floating_base: bool,
    /// When `true`, commits the solved configuration to the tree; when `false`, leaves the tree untouched.
    pub apply_to_tree: bool,
}
impl Default for IkSettings3d {
    fn default() -> Self {
        Self {
            damping: 0.05,
            max_iterations: 32,
            max_step: 0.5,
            position_tolerance: 1e-4,
            orientation_tolerance: 1e-3,
            allow_floating_base: false,
            apply_to_tree: true,
        }
    }
}
impl IkSettings3d {
    pub(crate) fn validated(mut self) -> Checked<Self> {
        self.damping = finite(self.damping)?;
        self.max_step = finite(self.max_step)?;
        self.position_tolerance = finite(self.position_tolerance)?;
        self.orientation_tolerance = finite(self.orientation_tolerance)?;
        if self.damping <= 0.
            || self.max_iterations == 0
            || self.max_step <= 0.
            || self.position_tolerance < 0.
            || self.orientation_tolerance < 0.
        {
            return Err(INVALID);
        }
        Ok(self)
    }
}

/// Convergence report returned by [`ArticulationTree::solve_ik_target`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IkResult3d {
    /// Number of iterations executed.
    pub iterations: u32,
    /// Final Euclidean distance error in metres.
    pub position_error: f32,
    /// Final shortest-arc angular error in radians (`0.0` for position-only targets).
    pub orientation_error: f32,
    /// `true` when all enabled tolerances were met.
    pub converged: bool,
}

/// Backward-Euler PD parameters. Scalar joints use x. Ball joints use
/// [`Self::target_orientation`] when set, otherwise the rotation vector [`Self::target_pos`],
/// and angular rates in the zero-pose joint frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Drive {
    /// Spring coefficient.
    pub stiffness: f32,
    /// Viscous coefficient.
    pub damping: f32,
    /// Desired displacement or rotation vector (ignored on spherical joints when `target_orientation` is `Some`).
    pub target_pos: Vec3,
    /// Desired velocity.
    pub target_vel: Vec3,
    /// Force or torque magnitude cap, in N or N m.
    pub max_force: f32,
    /// Optional explicit target orientation for [`ArticulationJoint::Spherical`] drives.
    /// Avoids `±π` logarithm wrapping even when [`Self::damping`] is zero.
    pub target_orientation: Option<Quat>,
}

impl Drive {
    pub(crate) fn validated(mut self) -> Checked<Self> {
        self.stiffness = finite(self.stiffness)?;
        self.damping = finite(self.damping)?;
        self.max_force = finite(self.max_force)?;
        if self.stiffness < 0. || self.damping < 0. || self.max_force < 0. {
            return Err(INVALID);
        }
        self.target_pos = vector(self.target_pos)?;
        self.target_vel = vector(self.target_vel)?;
        if let Some(q) = &mut self.target_orientation {
            *q = rotation(*q)?;
        }
        Ok(self)
    }
}

/// Child mobilizer. Limits are inclusive, in radians or meters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ArticulationJoint {
    /// Weld.
    #[default]
    Fixed,
    /// One angular degree of freedom.
    Revolute {
        /// Local hinge direction.
        axis: Vec3,
        /// Unwrapped angle bounds.
        limits: Option<(f32, f32)>,
        /// Optional torque drive.
        drive: Option<Drive>,
    },
    /// One linear degree of freedom.
    Prismatic {
        /// Local translation direction.
        axis: Vec3,
        /// Distance bounds.
        limits: Option<(f32, f32)>,
        /// Optional force drive.
        drive: Option<Drive>,
    },
    /// Three angular degrees of freedom, integrated as a quaternion.
    Spherical {
        /// Maximum tilt of local X relative to rest.
        swing_limit: Option<f32>,
        /// Signed twist interval around local X.
        twist_limit: Option<(f32, f32)>,
        /// Optional torque drive.
        drive: Option<Drive>,
    },
}

/// Generalized joint coordinates. Unused components must be zero or identity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointState {
    /// Scalar angle or displacement.
    pub position: f32,
    /// Ball joint orientation relative to rest.
    pub orientation: Quat,
    /// Scalar rate in x or ball joint angular velocity in child coordinates.
    pub velocity: Vec3,
}

/// Link zero is either a stationary support or a free rigid body.
#[derive(Clone, Copy, Debug)]
pub enum Base {
    /// Massless world anchor.
    Fixed,
    /// Six unconstrained degrees of freedom at the root frame.
    Floating(LinkBody),
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Link {
    pub(crate) parent: usize,
    pub(crate) rest: Transform3,
    pub(crate) joint: ArticulationJoint,
    pub(crate) inertia: SpatialMat6,
    pub(crate) com: Vec3,
    // Active rows of Sᵀ. Generalized vectors use the first n lanes.
    pub(crate) st: SpatialMat6,
    pub(crate) n: usize,
    pub(crate) armature: f32,
    pub(crate) damping: f32,
    pub(crate) friction: f32,
    pub(crate) min_com_inertia: f64,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct State {
    pub(crate) joint: JointState,
    pub(crate) world: Transform3,
    pub(crate) x: SpatialMat6,
    pub(crate) v: SpatialVec6,
}

#[derive(Clone, Copy, Default)]
pub(super) struct CachedAbLink {
    pub(super) ia: SpatialMat6,
    pub(super) ut: SpatialMat6,
    pub(super) inv: SpatialMat6,
    // Precomputed columns of U D^-1 (first link.n entries are populated).
    pub(super) u_inv: [Six; 6],
}

// A transaction can drop its reference to the live topology without discarding
// the per-link state and work buffers needed by the next clone_from.
#[derive(Default)]
pub(crate) struct EmptyLinks(pub(super) Arc<Vec<Link>>);

#[derive(Default)]
pub(super) struct LimitSolverScratch {
    pub(super) active_links: Vec<usize>,
    pub(super) col_base: Vec<usize>,
    pub(super) link_slot: Vec<usize>,
    pub(super) basis: Vec<[f64; 3]>,
    pub(super) acc_tau: Vec<[f64; 3]>,
    pub(super) best_tau: Vec<[f64; 3]>,
    pub(super) best_lambda: Vec<Six>,
}

impl LimitSolverScratch {
    pub(super) fn reserve_for(&mut self, links: &[Link]) {
        let n = links.len();
        self.active_links.clear();
        self.basis.clear();
        if n <= 1 {
            self.col_base.clear();
            self.link_slot.clear();
            self.acc_tau.clear();
            self.best_tau.clear();
            self.best_lambda.clear();
            return;
        }
        let active_cap = n - 1;
        let dofs: usize = links.iter().skip(1).map(|l| l.n).sum();
        self.active_links.reserve(active_cap);
        self.col_base.resize(n, usize::MAX);
        self.link_slot.resize(n, usize::MAX);
        self.basis.reserve(dofs.saturating_mul(active_cap));
        self.acc_tau.resize(n, [0.0; 3]);
        self.best_tau.resize(n, [0.0; 3]);
        self.best_lambda.clear();
        self.best_lambda.reserve(active_cap * 5);
    }
}
