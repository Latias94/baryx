use super::*;

/// Compliance for unilateral joint stops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimitSpring3d {
    /// Stop frequency in hertz.
    pub hertz: f32,
    /// Nonnegative damping ratio.
    pub damping_ratio: f32,
}
impl LimitSpring3d {
    /// Creates a spring acting when a joint crosses its lower or upper limit.
    pub const fn new(hertz: f32, damping_ratio: f32) -> Self {
        Self {
            hertz,
            damping_ratio,
        }
    }

    pub(crate) fn validate(self) -> Result<(), PhysicsError> {
        finite(self.hertz.is_finite() && self.damping_ratio.is_finite())?;
        check(self.hertz > 0. && self.damping_ratio >= 0.)
    }
}

/// Configurable 3D joint descriptor, including unilateral stops and break thresholds.
pub type JointOptions3d = JointDesc3d;
/// 3D joint descriptor with optional force, torque, and impulse break thresholds.
pub type BreakableJointDesc3d = JointDesc3d;

/// Describes how two bodies may move relative to one another.
///
/// Each [JointFrame3d] anchor is local to its body. The frame's X axis is the
/// hinge axis for [Self::revolute] and the direction of travel for [Self::prismatic].
/// Create the joint once and keep its handle across ticks. Connected bodies
/// ignore one another in collision detection by default.
///
/// ```rust
/// use baryx_3d::{BodyDesc3d, JointDesc3d, JointFrame3d, PhysicsError, Vec3, World3d};
/// # fn main() -> Result<(), PhysicsError> {
/// let mut world = World3d::new();
/// let rail = world.create_body(BodyDesc3d::static_at(Vec3::ZERO))?;
/// let slider = world.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))?;
/// let travel = Some((0.0, 1.5));
/// let joint = JointDesc3d::prismatic(rail, slider, JointFrame3d::default(), travel, None);
/// let id = world.create_joint(joint)?;
/// world.step(1.0 / 60.0)?;
/// world.destroy_joint(id)?;
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Constructors only build the descriptor. [crate::World3dCore::create_joint]
/// rejects stale or identical handles, non-finite data, degenerate axes,
/// invalid ratios or limits, nonpositive failure thresholds and negative
/// motor effort budgets with [PhysicsError].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct JointDesc3d {
    /// First endpoint.
    pub body_a: BodyId,
    /// Second endpoint.
    pub body_b: BodyId,
    /// Joint coordinates.
    pub frame: JointFrame3d,
    /// Equation set.
    pub kind: JointKind3d,
    /// Allow endpoint collisions.
    pub collide_connected: bool,
    /// Break when the peak linear reaction strictly exceeds this positive force (N).
    pub break_force: Option<f32>,
    /// Break when the peak angular reaction strictly exceeds this positive torque (N m).
    pub break_torque: Option<f32>,
    /// Break when the peak linear or angular reaction impulse exceeds this threshold.
    pub break_impulse: Option<f32>,
    /// Compliance of unilateral limits, independent of structural joint softness.
    pub limit_spring: Option<LimitSpring3d>,
    /// Positive frequencies configure a compliant user spring (retained in both Push and Relax).
    /// Zero selects the shared structural joint preset in Push and rigid velocity
    /// projection in Relax.
    pub hertz: f32,
    /// Damping ratio.
    pub zeta: f32,
    /// Additional component substeps.
    pub extra_substeps: u32,
    /// Extra sweeps per phase.
    pub extra_solver_iterations: u32,
    /// Opaque host tag persisted through snapshots and binary archives.
    pub user_data: u64,
}
impl JointDesc3d {
    /// Build a rigid joint with collision suppression (`hertz = 0.0`).
    pub fn new(body_a: BodyId, body_b: BodyId, frame: JointFrame3d, kind: JointKind3d) -> Self {
        Self {
            body_a,
            body_b,
            frame,
            kind,
            hertz: 0.0,
            zeta: 1.0,
            collide_connected: false,
            break_force: None,
            break_torque: None,
            break_impulse: None,
            limit_spring: None,
            extra_substeps: 0,
            extra_solver_iterations: 0,
            user_data: 0,
        }
    }
    /// Attach an opaque host tag to this joint.
    pub fn with_user_data(mut self, user_data: u64) -> Self {
        self.user_data = user_data;
        self
    }
    /// Set a positive linear failure threshold in newtons.
    pub fn with_break_force(mut self, force: f32) -> Self {
        self.break_force = Some(force);
        self
    }
    /// Set a positive angular failure threshold in newton metres.
    pub fn with_break_torque(mut self, torque: f32) -> Self {
        self.break_torque = Some(torque);
        self
    }
    /// Set a positive reaction impulse threshold.
    pub fn with_break_impulse(mut self, impulse: f32) -> Self {
        self.break_impulse = Some(impulse);
        self
    }
    /// Set the compliance of unilateral limit stops.
    pub fn with_limit_spring(mut self, spring: LimitSpring3d) -> Self {
        self.limit_spring = Some(spring);
        self
    }
    /// Couple shaft velocities so that omega_a + ratio * omega_b = 0.
    pub fn gear(body_a: BodyId, body_b: BodyId, axis_a: Vec3, axis_b: Vec3, ratio: f32) -> Self {
        Self::new(
            body_a,
            body_b,
            Default::default(),
            JointKind3d::Gear(GearJoint3d {
                axis_a,
                axis_b,
                ratio,
            }),
        )
    }
    /// Couple rack travel to pinion angle with pitch radius in metres per radian.
    pub fn rack_and_pinion(
        rack_body: BodyId,
        pinion_body: BodyId,
        rack_axis: Vec3,
        pinion_axis: Vec3,
        pitch_radius: f32,
    ) -> Self {
        Self::new(
            rack_body,
            pinion_body,
            Default::default(),
            JointKind3d::RackAndPinion(RackAndPinionJoint3d {
                slide_axis_a: rack_axis,
                hinge_axis_b: pinion_axis,
                pitch_radius,
            }),
        )
    }
    /// Attach two local points to a cable via world supports (Vec3 or DVec3).
    /// With slack enabled the cable can pull but never push.
    #[allow(clippy::too_many_arguments)]
    pub fn pulley(
        body_a: BodyId,
        body_b: BodyId,
        ground_anchor_a: impl Into<DVec3>,
        ground_anchor_b: impl Into<DVec3>,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        ratio: f32,
        max_length: f32,
        allow_slack: bool,
    ) -> Self {
        Self::new(
            body_a,
            body_b,
            JointFrame3d {
                local_anchor_a,
                local_anchor_b,
                ..Default::default()
            },
            JointKind3d::Pulley(PulleyJoint3d {
                ground_anchor_a: ground_anchor_a.into(),
                ground_anchor_b: ground_anchor_b.into(),
                ratio,
                max_length,
                allow_slack,
            }),
        )
    }
    /// Construct a Spherical joint.
    pub fn spherical(a: BodyId, b: BodyId, frame: JointFrame3d) -> Self {
        Self::new(a, b, frame, JointKind3d::Spherical)
    }
    /// Construct a Fixed joint.
    pub fn fixed(a: BodyId, b: BodyId, frame: JointFrame3d) -> Self {
        Self::new(a, b, frame, JointKind3d::Fixed)
    }
    /// Construct a Distance joint.
    pub fn distance(a: BodyId, b: BodyId, frame: JointFrame3d, min: f32, max: f32) -> Self {
        Self::new(a, b, frame, JointKind3d::Distance(min, max))
    }
    /// Set passive friction for hinges and swing-twist joints. Other kinds are unchanged.
    pub const fn with_max_friction_torque(mut self, torque: f32) -> Self {
        match &mut self.kind {
            JointKind3d::Revolute(r) => r.max_friction_torque = torque,
            JointKind3d::SwingTwist(st) => st.max_friction_torque = torque,
            _ => {}
        }
        self
    }
    /// Construct a Revolute joint.
    pub fn revolute(
        a: BodyId,
        b: BodyId,
        frame: JointFrame3d,
        limits: Option<(f32, f32)>,
        drive: Option<JointDrive3d>,
    ) -> Self {
        Self::new(
            a,
            b,
            frame,
            JointKind3d::Revolute(RevoluteJoint3d {
                limits,
                drive,
                max_friction_torque: 0.0,
            }),
        )
    }
    /// Construct a Prismatic joint.
    pub fn prismatic(
        a: BodyId,
        b: BodyId,
        frame: JointFrame3d,
        limits: Option<(f32, f32)>,
        drive: Option<JointDrive3d>,
    ) -> Self {
        Self::new(a, b, frame, JointKind3d::Prismatic(limits, drive))
    }
    /// Construct a Motor joint.
    pub fn motor(
        a: BodyId,
        b: BodyId,
        frame: JointFrame3d,
        linear: Vec3,
        angular: Vec3,
        force: f32,
        torque: f32,
    ) -> Self {
        Self::new(
            a,
            b,
            frame,
            JointKind3d::Motor(linear, angular, force, torque),
        )
    }
    /// Construct a Generic6Dof joint.
    pub fn generic_6dof(a: BodyId, b: BodyId, frame: JointFrame3d, axes: [JointAxis3d; 6]) -> Self {
        Self::new(a, b, frame, JointKind3d::Generic6Dof(axes))
    }
    /// Construct a native SwingTwist joint from an explicit joint frame.
    pub fn swing_twist(
        a: BodyId,
        b: BodyId,
        frame: JointFrame3d,
        settings: SwingTwistJoint3d,
    ) -> Self {
        Self::new(a, b, frame, JointKind3d::SwingTwist(settings))
    }
    /// Construct a [`PathConstraint3d`] binding body B's joint anchor onto a spline registered in
    /// the world and expressed in body A's joint frame.
    pub fn path(a: BodyId, b: BodyId, frame: JointFrame3d, settings: PathConstraint3d) -> Self {
        Self::new(a, b, frame, JointKind3d::Path(settings))
    }
    /// Construct a native SwingTwist joint from local anchors and `(twist, plane)` axis pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn swing_twist_from_axes(
        body_a: BodyId,
        body_b: BodyId,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        local_twist_axis_a: Vec3,
        local_plane_axis_a: Vec3,
        local_twist_axis_b: Vec3,
        local_plane_axis_b: Vec3,
        settings: SwingTwistJoint3d,
    ) -> Self {
        let frame = JointFrame3d {
            local_anchor_a,
            local_anchor_b,
            local_rot_a: basis_quat_from_twist_plane(local_twist_axis_a, local_plane_axis_a),
            local_rot_b: basis_quat_from_twist_plane(local_twist_axis_b, local_plane_axis_b),
        };
        Self::new(body_a, body_b, frame, JointKind3d::SwingTwist(settings))
    }
    /// Whether any force, torque, or impulse threshold is configured.
    pub fn breakable(&self) -> bool {
        self.break_force.is_some() || self.break_torque.is_some() || self.break_impulse.is_some()
    }
    pub(crate) fn validate(&mut self) -> Result<(), PhysicsError> {
        if self.body_a == self.body_b {
            return Err(PhysicsError::InvalidHandle);
        }
        if let Some(spring) = self.limit_spring {
            spring.validate()?;
        }
        for threshold in [self.break_force, self.break_torque, self.break_impulse]
            .into_iter()
            .flatten()
        {
            finite(threshold.is_finite())?;
            check(threshold > 0.)?;
        }
        if let Revolute(RevoluteJoint3d {
            max_friction_torque: t,
            ..
        })
        | SwingTwist(SwingTwistJoint3d {
            max_friction_torque: t,
            ..
        }) = &mut self.kind
        {
            finite(t.is_finite())?;
            check(*t >= 0.0)?;
            *t = flush_subnormal_f32(*t);
        }
        let normalize = |axis: &mut Vec3| {
            finite(axis.is_finite())?;
            *axis = axis.normalize_or_zero();
            check(*axis != Vec3::ZERO)
        };
        match &mut self.kind {
            Gear(g) => {
                normalize(&mut g.axis_a)?;
                normalize(&mut g.axis_b)?;
            }
            RackAndPinion(r) => {
                normalize(&mut r.slide_axis_a)?;
                normalize(&mut r.hinge_axis_b)?;
            }
            SwingTwist(st) => {
                if let Some(m) = &mut st.motor {
                    m.target_orientation = rotation(m.target_orientation)?;
                }
            }
            Path(pc) => {
                pc.validate_basic()?;
            }
            _ => {}
        }
        self.frame.local_rot_a = rotation(self.frame.local_rot_a)?;
        self.frame.local_rot_b = rotation(self.frame.local_rot_b)?;
        finite(
            self.frame.local_anchor_a.is_finite()
                && self.frame.local_anchor_b.is_finite()
                && self.hertz.is_finite()
                && self.zeta.is_finite(),
        )?;
        check(
            self.hertz >= 0.0
                && self.zeta >= 0.0
                && self.extra_substeps <= 64
                && self.extra_solver_iterations <= 64,
        )?;
        let drive = |d: JointDrive3d| {
            d.speed.is_finite() && d.max_effort.is_finite() && d.max_effort >= 0.0
        };
        let bounds = |(l, u): (f32, f32), ang: bool| {
            l.is_finite()
                && u.is_finite()
                && if ang {
                    abs_f32(l) <= PI && abs_f32(u) <= PI
                } else {
                    l <= u
                }
        };
        let spring_finite = |sp: AngularMotorSpring3d| {
            sp.frequency.is_finite() && sp.damping_ratio.is_finite() && sp.max_torque.is_finite()
        };
        let spring_valid = |sp: AngularMotorSpring3d| {
            ((sp.frequency >= 0.0 && sp.damping_ratio >= 0.0)
                || (sp.frequency <= 0.0 && sp.damping_ratio <= 0.0))
                && sp.max_torque >= 0.0
        };
        use JointKind3d::*;
        let drive_finite = |d: JointDrive3d| d.speed.is_finite() && d.max_effort.is_finite();
        finite(match self.kind {
            Gear(g) => g.ratio.is_finite(),
            RackAndPinion(r) => r.pitch_radius.is_finite(),
            Pulley(p) => {
                p.ground_anchor_a.is_finite()
                    && p.ground_anchor_b.is_finite()
                    && p.ratio.is_finite()
                    && p.max_length.is_finite()
            }
            Spherical | Fixed => true,
            Distance(l, u) => l.is_finite() && u.is_finite(),
            Prismatic(b, d)
            | Revolute(RevoluteJoint3d {
                limits: b,
                drive: d,
                ..
            }) => {
                b.is_none_or(|(l, u)| l.is_finite() && u.is_finite()) && d.is_none_or(drive_finite)
            }
            Motor(v, w, f, t) => v.is_finite() && w.is_finite() && f.is_finite() && t.is_finite(),
            Generic6Dof(spec) => spec.into_iter().all(|a| match a {
                JointAxis3d::Limited(l, u) => l.is_finite() && u.is_finite(),
                JointAxis3d::Motorized(d) => drive_finite(d),
                _ => true,
            }),
            SwingTwist(st) => {
                st.normal_half_cone_angle.is_finite()
                    && st.plane_half_cone_angle.is_finite()
                    && st.twist_min.is_finite()
                    && st.twist_max.is_finite()
                    && st.motor.is_none_or(|m| {
                        m.target_orientation.is_finite()
                            && m.target_angular_velocity.is_finite()
                            && spring_finite(m.swing)
                            && spring_finite(m.twist)
                    })
            }
            Path(_) => true,
        })?;
        check(match self.kind {
            Gear(g) => g.ratio != 0.,
            RackAndPinion(r) => r.pitch_radius > 0.,
            Pulley(p) => p.ratio > 0. && p.max_length >= 0.,
            Spherical | Fixed | Path(_) => true,
            Distance(l, u) => l >= 0.0 && u > 0.0 && bounds((l, u), false),
            Revolute(RevoluteJoint3d {
                limits: b,
                drive: d,
                ..
            })
            | Prismatic(b, d) => {
                b.is_none_or(|v| bounds(v, matches!(self.kind, Revolute(..))))
                    && d.is_none_or(drive)
            }
            Motor(v, w, f, t) => {
                v.is_finite()
                    && w.is_finite()
                    && f.is_finite()
                    && t.is_finite()
                    && f >= 0.0
                    && t >= 0.0
            }
            Generic6Dof(spec) => spec.into_iter().enumerate().all(|(i, a)| match a {
                JointAxis3d::Limited(l, u) => bounds((l, u), i >= 3),
                JointAxis3d::Motorized(d) => drive(d),
                _ => true,
            }),
            SwingTwist(st) => {
                st.normal_half_cone_angle >= 0.0
                    && st.normal_half_cone_angle <= PI
                    && st.plane_half_cone_angle >= 0.0
                    && st.plane_half_cone_angle <= PI
                    && abs_f32(st.twist_min) <= PI
                    && abs_f32(st.twist_max) <= PI
                    && st
                        .motor
                        .is_none_or(|m| spring_valid(m.swing) && spring_valid(m.twist))
            }
        })
    }
}

impl JointDesc3d {
    pub(crate) fn prevents_sleep<P: WorldPos3>(
        &self,
        body_a: &BodySim3d<P>,
        body_b: &BodySim3d<P>,
        phase: f32,
        tol: f32,
        paths: &PathRegistry,
    ) -> bool {
        let (qa, qb) = (body_a.rotation, body_b.rotation);
        let gap = body_b.position.sub_to_f32(body_a.position);
        use JointKind3d::*;
        let f = self.frame;
        let gap = gap + qb.rotate(f.local_anchor_b) - qa.rotate(f.local_anchor_a);
        let frames = || (qa * f.local_rot_a, qb * f.local_rot_b);
        let swing_twist = |a: Quat, b: Quat| {
            let q = a.inv_mul(if a.dot(b) < 0. { -b } else { b });
            decompose_swing_twist_x(q)
        };
        let angles = |s: Quat, t: Quat| {
            [
                2. * atan2(t.x, t.w),
                2. * atan2(s.y, s.w),
                2. * atan2(s.z, s.w),
            ]
        };
        let drive = |d: JointDrive3d| d.max_effort > 0. && d.speed != 0.;
        let angular_tolerance = || max_f32(tol, baryx_core::solver_sets::ANGULAR_SLEEP_TOLERANCE);
        let outside = |v, l, u, angular| {
            if angular {
                match normalize_angular_limits(l, u) {
                    AngularLimitRange3d::Free => false,
                    AngularLimitRange3d::Locked(target) => abs_f32(wrap(v - target)) > tol,
                    AngularLimitRange3d::Limited(lo, hi) => {
                        let ang_tol = angular_tolerance();
                        let (dl, du) = limit_gaps(v, lo, hi, true);
                        self.limit_spring.is_none() && (dl < -ang_tol || du > ang_tol)
                    }
                }
            } else {
                let (lo, hi) = limit_gaps(v, l, u, false);
                (l == u || self.limit_spring.is_none()) && (lo < -tol || hi > tol)
            }
        };
        let anchor = gap.length_squared() > tol * tol;
        match self.kind {
            // Mechanical coordinates have independent world references. The
            // endpoint gap alone does not indicate an unsupported load.
            Gear(_) | RackAndPinion(_) => abs_f32(phase) > tol,
            Pulley(p) => {
                let da = body_a.position.to_dvec3().sub_to_f32(p.ground_anchor_a)
                    + qa.rotate(f.local_anchor_a);
                let db = body_b.position.to_dvec3().sub_to_f32(p.ground_anchor_b)
                    + qb.rotate(f.local_anchor_b);
                let error = da.length() + p.ratio * db.length() - p.max_length;
                error > tol || (!p.allow_slack && error < -tol)
            }
            Spherical => anchor,
            Fixed => {
                let (a, b) = frames();
                anchor || angular_error(a, b).length_squared() > tol * tol
            }
            Distance(l, u) => outside(gap.length(), l, u, false),
            Motor(v, w, f, t) => (f > 0. && v != Vec3::ZERO) || (t > 0. && w != Vec3::ZERO),
            Revolute(RevoluteJoint3d {
                limits: bounds,
                drive: d,
                ..
            }) => {
                let (a, b) = frames();
                let (_, [c0, c1]) = hinge_perpendicular_rows(a, b);
                anchor
                    || d.is_some_and(drive)
                    || c0 * c0 + c1 * c1 > tol * tol
                    || bounds.is_some_and(|(l, u)| {
                        let (_, twist) = swing_twist(a, b);
                        outside(2. * atan2(twist.x, twist.w), l, u, true)
                    })
            }
            Prismatic(bounds, d) => {
                let (a, b) = frames();
                let x = a.inv_rotate(gap);
                let err = angular_error(a, b);
                x.y * x.y + x.z * x.z > tol * tol
                    || err.length_squared() > tol * tol
                    || d.is_some_and(drive)
                    || bounds.is_some_and(|(l, u)| outside(x.x, l, u, false))
            }
            SwingTwist(st) => {
                let (a, b) = frames();
                let (q_swing, q_twist) = swing_twist(a, b);
                let st_angles = angles(q_swing, q_twist);
                if anchor || outside(st_angles[0], st.twist_min, st.twist_max, true) {
                    return true;
                }
                if let Some(m) = st.motor {
                    let q_desired = a * m.target_orientation;
                    let motor_frame = a * q_swing;
                    let me = motor_frame.inv_rotate(q_desired.rotate(angular_error(q_desired, b)));
                    let target = motor_frame.inv_rotate(a.rotate(m.target_angular_velocity));
                    if m.twist.max_torque > 0.0
                        && (target.x != 0.0 || (m.twist.drives_position() && abs_f32(me.x) > tol))
                    {
                        return true;
                    }
                    if m.swing.max_torque > 0.0
                        && (target.y != 0.0
                            || target.z != 0.0
                            || (m.swing.drives_position() && me.y * me.y + me.z * me.z > tol * tol))
                    {
                        return true;
                    }
                }
                let ay = st.plane_half_cone_angle;
                let az = st.normal_half_cone_angle;
                let ang_tol = angular_tolerance();
                if self.limit_spring.is_some() && (ay > 1e-4 || az > 1e-4) {
                    return (ay <= 1e-4 && abs_f32(st_angles[1]) > tol)
                        || (az <= 1e-4 && abs_f32(st_angles[2]) > tol);
                }
                if ay <= 1e-4 && az <= 1e-4 {
                    let (_, [c0, c1]) = hinge_perpendicular_rows(a, b);
                    c0 * c0 + c1 * c1 > tol * tol
                } else if ay <= 1e-4 {
                    abs_f32(st_angles[1]) > tol
                        || (az < PI - 1e-5 && abs_f32(st_angles[2]) > az + ang_tol)
                } else if az <= 1e-4 {
                    abs_f32(st_angles[2]) > tol
                        || (ay < PI - 1e-5 && abs_f32(st_angles[1]) > ay + ang_tol)
                } else if ay >= PI - 1e-5 && az >= PI - 1e-5 {
                    false
                } else {
                    let a_el = sin(min_f32(ay + ang_tol, PI) * 0.5);
                    let b_el = sin(min_f32(az + ang_tol, PI) * 0.5);
                    let nx = q_swing.y / a_el;
                    let ny = q_swing.z / b_el;
                    nx * nx + ny * ny > 1.0
                }
            }
            Generic6Dof(axes) => {
                let (a, b) = frames();
                let x = a.inv_rotate(gap);
                let (s, t) = swing_twist(a, b);
                let st_angles = angles(s, t);
                axes.into_iter().enumerate().any(|(i, axis)| {
                    let e = [Vec3::X, Vec3::Y, Vec3::Z][i % 3];
                    match axis {
                        JointAxis3d::Free => false,
                        JointAxis3d::Motorized(d) => drive(d),
                        JointAxis3d::Locked => {
                            abs_f32(if i < 3 { x.dot(e) } else { st_angles[i - 3] }) > tol
                        }
                        JointAxis3d::Limited(l, u) => outside(
                            if i < 3 { x.dot(e) } else { st_angles[i - 3] },
                            l,
                            u,
                            i >= 3,
                        ),
                    }
                })
            }
            Path(pc) => {
                let (a, b) = frames();
                let x = a.inv_rotate(gap);
                let Some(path) = paths.get(pc.path_id) else {
                    return false;
                };
                let frac = path.closest_point(x, phase);
                let sample = path.evaluate(frac);
                let off = x - sample.position;
                let perp_sq = off.dot(sample.normal) * off.dot(sample.normal)
                    + off.dot(sample.binormal) * off.dot(sample.binormal);
                if perp_sq > tol * tol {
                    return true;
                }
                if let Some(motor) = pc.motor {
                    match motor {
                        PathMotor3d::Velocity {
                            target_speed,
                            max_force,
                        } if max_force > 0.0 && target_speed != 0.0 => return true,
                        PathMotor3d::Position {
                            target_fraction,
                            max_force,
                            ..
                        } if max_force > 0.0
                            && abs_f32(path.signed_arc_delta(frac, target_fraction)) > tol =>
                        {
                            return true;
                        }
                        _ => {}
                    }
                }
                let eff_limits = pc
                    .limits
                    .or_else(|| (!path.is_loop()).then_some((0.0, path.max_fraction())));
                if let Some((lo_f, hi_f)) = eff_limits {
                    let cur_s = path.arc_length_at_fraction_f64(f64::from(frac))
                        + f64::from(off.dot(sample.tangent));
                    let violates = match path.classify_limit_arc(cur_s, lo_f, hi_f) {
                        crate::path::LimitArcClass::Locked(err) => abs_f32(err) > tol,
                        crate::path::LimitArcClass::Inside { .. } => false,
                        crate::path::LimitArcClass::Below(err) => {
                            self.limit_spring.is_none() && -err > tol
                        }
                        crate::path::LimitArcClass::Above(err) => {
                            self.limit_spring.is_none() && err > tol
                        }
                    };
                    if violates {
                        return true;
                    }
                }
                let q_path = a * sample.rotation();
                match pc.rotation_mode {
                    PathRotationMode3d::Free => false,
                    PathRotationMode3d::Tangent => {
                        let (_, [c0, c1]) = hinge_perpendicular_rows(q_path, b);
                        c0 * c0 + c1 * c1 > tol * tol
                    }
                    PathRotationMode3d::Normal => {
                        let (_, [c0, c1]) = hinge_perpendicular_rows(
                            hinge_frame_for_axis(q_path, 1),
                            hinge_frame_for_axis(b, 1),
                        );
                        c0 * c0 + c1 * c1 > tol * tol
                    }
                    PathRotationMode3d::FullyConstrained => {
                        angular_error(q_path, b).length_squared() > tol * tol
                    }
                }
            }
        }
    }
}
