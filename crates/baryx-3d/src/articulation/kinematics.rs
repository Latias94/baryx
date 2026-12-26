use super::*;

pub(super) fn exp(v: Vec3) -> Checked<Quat> {
    let angle = finite(v.length())?;
    if angle == 0. {
        Ok(Quat::IDENTITY)
    } else {
        rotation(Quat::from_axis_angle(v.normalize_or_zero(), angle))
    }
}
pub(super) fn log(q: Quat) -> Vec3 {
    let q = q.canonical_hemisphere();
    let v = Vec3::new(q.x, q.y, q.z);
    v.normalize_or_zero() * (2. * atan2(v.length(), q.w))
}
// Gradient of 2 atan2(q.x, q.w) with respect to child-frame rotation.
// Returns None near the 180-degree swing singularity (q.w^2 + q.x^2 < 1e-6)
// where twist angle is ill-conditioned.
pub(super) fn safe_twist_axis(q: Quat) -> Option<Vec3> {
    if q.w * q.w + q.x * q.x < 1e-6 {
        return None;
    }
    let axis = Vec3::new(
        q.w * q.w + q.x * q.x,
        q.x * q.y - q.w * q.z,
        q.w * q.y + q.x * q.z,
    )
    .normalize_or_zero();
    if axis == Vec3::ZERO { None } else { Some(axis) }
}
// Exact unnormalized gradient d(twist)/d(r_child) with magnitude 1 / sqrt(q.w^2 + q.x^2).
// Used for spherical soft-limit springs and implicit damping so potential energy and
// Rayleigh dissipation are exact even at large swing angles (e.g. 120 deg).
pub(super) fn safe_twist_gradient(q: Quat) -> Option<[f64; 3]> {
    let qw = q.w as f64;
    let qx = q.x as f64;
    let qy = q.y as f64;
    let qz = q.z as f64;
    let s = qw * qw + qx * qx;
    if s < 1e-6 {
        return None;
    }
    Some([1.0, (qx * qy - qw * qz) / s, (qw * qy + qx * qz) / s])
}
pub(super) fn floor_f64_int(x: f64) -> f64 {
    if abs_f64(x) >= 4_503_599_627_370_496.0 {
        return x;
    }
    let i = x as i64;
    let f = i as f64;
    if x < f { (i - 1) as f64 } else { f }
}
pub(super) fn unwrap_twist_f64(prev_unwrapped: f64, raw: f64) -> f64 {
    const PI_64: f64 = core::f64::consts::PI;
    const TAU_64: f64 = core::f64::consts::TAU;
    let diff = raw - prev_unwrapped;
    let turns = floor_f64_int((diff + PI_64) / TAU_64);
    raw - turns * TAU_64
}
pub(crate) fn init_soft_twist_branch(
    joint: ArticulationJoint,
    q: Quat,
    soft: ArticulationSoftLimit,
) -> Option<f32> {
    if !soft.is_soft() {
        return None;
    }
    if let Spherical {
        twist_limit: Some((lo, hi)),
        ..
    } = joint
        && lo < hi
        && safe_twist_axis(q).is_some()
    {
        let (_, raw) = swing_twist_parts(q);
        Some(flush_subnormal_f32(raw))
    } else {
        None
    }
}
pub(crate) fn verify_soft_twist_branch_matches(q: Quat, branch: f32) -> bool {
    if !branch.is_finite() || safe_twist_axis(q).is_none() {
        return false;
    }
    let (_, raw) = swing_twist_parts(q);
    let expected = unwrap_twist_f64(branch as f64, raw as f64);
    abs_f64(expected - branch as f64) <= 1e-4
}
pub(super) fn swing_twist_parts(q: Quat) -> (Vec3, f32) {
    let (q_swing, q_twist) = crate::joint::decompose_swing_twist_x(q);
    let swing = log(q_swing);
    let twist = 2. * atan2(q_twist.x, q_twist.w);
    (swing, twist)
}
pub(super) fn validate_stored_axis(axis: Vec3) -> Checked<()> {
    if abs_f32(vector(axis)?.length_squared() - 1.) > 8. * f32::EPSILON {
        return Err(INVALID);
    }
    Ok(())
}
// Equivalent half-turn quaternions can have either sign after canonicalization.
pub(super) fn bounded_twist(raw: f32, range: Option<(f32, f32)>) -> f32 {
    match range {
        Some((_, hi)) if hi == PI && raw < -PI + 1e-6 => PI,
        Some((lo, _)) if lo == -PI && raw > PI - 1e-6 => -PI,
        _ => raw,
    }
}
pub(super) fn bounds(range: &mut Option<(f32, f32)>) -> Checked<()> {
    if let Some((lo, hi)) = range {
        *lo = finite(*lo)?;
        *hi = finite(*hi)?;
        if *lo > *hi {
            return Err(INVALID);
        }
    }
    Ok(())
}
impl ArticulationJoint {
    pub(super) fn drive_mut(&mut self) -> Option<&mut Option<Drive>> {
        match self {
            Fixed => None,
            Revolute { drive, .. } | Prismatic { drive, .. } | Spherical { drive, .. } => {
                Some(drive)
            }
        }
    }
    pub(crate) fn drive(self) -> Option<Drive> {
        match self {
            Fixed => None,
            Revolute { drive, .. } | Prismatic { drive, .. } | Spherical { drive, .. } => drive,
        }
    }
    pub(crate) fn validate(&mut self, state: &mut JointState) -> Checked<()> {
        state.position = finite(state.position)?;
        state.velocity = vector(state.velocity)?;
        state.orientation = rotation(state.orientation)?;
        if let Some(Some(d)) = self.drive_mut() {
            *d = d.validated()?;
        }
        match self {
            Fixed => {
                if *state != JointState::default() {
                    return Err(INVALID);
                }
            }
            Revolute { axis, limits, .. } | Prismatic { axis, limits, .. } => {
                bounds(limits)?;
                validate_stored_axis(*axis)?;
                if *axis == Vec3::ZERO
                    || state.orientation != Quat::IDENTITY
                    || state.velocity.y != 0.
                    || state.velocity.z != 0.
                    || limits.is_some_and(|(a, b)| state.position < a || state.position > b)
                {
                    return Err(INVALID);
                }
                if limits.is_some_and(|(a, b)| a == b) {
                    state.velocity = Vec3::ZERO;
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                bounds(twist_limit)?;
                if state.position != 0. || twist_limit.is_some_and(|(a, b)| a < -PI || b > PI) {
                    return Err(INVALID);
                }
                if let Some((lo, hi)) = *twist_limit {
                    match crate::joint::normalize_angular_limits(lo, hi) {
                        crate::joint::AngularLimitRange3d::Free => *twist_limit = None,
                        crate::joint::AngularLimitRange3d::Locked(a) => *twist_limit = Some((a, a)),
                        crate::joint::AngularLimitRange3d::Limited(a, b) => {
                            *twist_limit = Some((a, b))
                        }
                    }
                }
                if let Some(angle) = swing_limit {
                    *angle = finite(*angle)?;
                    if !(0.0..=PI).contains(angle) {
                        return Err(INVALID);
                    }
                    if *angle >= PI - 1e-5 {
                        *swing_limit = None;
                    }
                }
                let lock_swing = *swing_limit == Some(0.);
                let lock_twist = twist_limit.is_some_and(|(a, b)| a == b);
                self.limit_ball_pose(state, None, true)?;
                if lock_swing {
                    state.velocity = Vec3::X * state.velocity.x;
                }
                if lock_twist && let Some(axis) = safe_twist_axis(state.orientation) {
                    state.velocity -= axis * state.velocity.dot(axis);
                }
            }
        }
        Ok(())
    }
    // Validate joint descriptor and state when compliant soft limits are enabled:
    // enforces finiteness, unit orientation, drive validity, and locked axes (`lo == hi`,
    // `swing_limit == Some(0.)`, `twist_limit == Some((a, a))`) without clamping compliant
    // overshoot on non-locked axes.
    pub(crate) fn validate_soft(&mut self, state: &mut JointState) -> Checked<()> {
        state.position = finite(state.position)?;
        state.velocity = vector(state.velocity)?;
        state.orientation = rotation(state.orientation)?;
        if let Some(Some(d)) = self.drive_mut() {
            *d = d.validated()?;
        }
        match self {
            Fixed => {
                if *state != JointState::default() {
                    return Err(INVALID);
                }
            }
            Revolute { axis, limits, .. } | Prismatic { axis, limits, .. } => {
                bounds(limits)?;
                validate_stored_axis(*axis)?;
                if *axis == Vec3::ZERO
                    || state.orientation != Quat::IDENTITY
                    || state.velocity.y != 0.
                    || state.velocity.z != 0.
                    || limits.is_some_and(|(a, b)| a == b && state.position != a)
                {
                    return Err(INVALID);
                }
                if limits.is_some_and(|(a, b)| a == b) {
                    state.velocity = Vec3::ZERO;
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                bounds(twist_limit)?;
                if state.position != 0. || twist_limit.is_some_and(|(a, b)| a < -PI || b > PI) {
                    return Err(INVALID);
                }
                if let Some((lo, hi)) = *twist_limit {
                    match crate::joint::normalize_angular_limits(lo, hi) {
                        crate::joint::AngularLimitRange3d::Free => *twist_limit = None,
                        crate::joint::AngularLimitRange3d::Locked(a) => *twist_limit = Some((a, a)),
                        crate::joint::AngularLimitRange3d::Limited(a, b) => {
                            *twist_limit = Some((a, b))
                        }
                    }
                }
                if let Some(angle) = swing_limit {
                    *angle = finite(*angle)?;
                    if !(0.0..=PI).contains(angle) {
                        return Err(INVALID);
                    }
                    if *angle >= PI - 1e-5 {
                        *swing_limit = None;
                    }
                }
                let lock_swing = *swing_limit == Some(0.);
                let lock_twist = twist_limit.is_some_and(|(a, b)| a == b);
                if lock_swing || lock_twist {
                    Spherical {
                        swing_limit: lock_swing.then_some(0.),
                        twist_limit: twist_limit.filter(|&(lo, hi)| lo == hi),
                        drive: None,
                    }
                    .limit_ball_pose(state, None, true)?;
                }
                if lock_swing {
                    state.velocity = Vec3::X * state.velocity.x;
                }
                if lock_twist && let Some(axis) = safe_twist_axis(state.orientation) {
                    state.velocity -= axis * state.velocity.dot(axis);
                }
            }
        }
        Ok(())
    }
    pub(super) fn limit_ball_pose(
        self,
        state: &mut JointState,
        previous: Option<f32>,
        clamp_velocity: bool,
    ) -> Checked<()> {
        let Spherical {
            swing_limit,
            twist_limit,
            ..
        } = self
        else {
            return Ok(());
        };
        if swing_limit.is_none() && twist_limit.is_none() {
            return Ok(());
        }
        let q = state.orientation;
        let (swing, mut twist) = swing_twist_parts(q);
        let tilt = swing.length();
        twist = bounded_twist(twist, twist_limit);
        if let Some(start) = previous {
            twist = unwrap_twist_f64(start as f64, twist as f64) as f32;
        }
        let t = twist_limit.map_or(twist, |(a, b)| clamp_f32(twist, a, b));
        let s = min_f32(tilt, swing_limit.unwrap_or(PI));
        if s < tilt || twist != t {
            state.orientation =
                rotation(exp(swing.normalize_or_zero() * s)? * Quat::from_axis_angle(Vec3::X, t))?;
            if clamp_velocity {
                let mut w = state.velocity;
                if s < tilt {
                    let outward = q.inv_rotate(swing.normalize_or_zero());
                    w -= outward * max_zero_f32(w.dot(outward));
                }
                if let Some(axis) = safe_twist_axis(q)
                    && (twist - t) * axis.dot(w) > 0.
                {
                    w -= axis * axis.dot(w);
                }
                state.velocity = vector(w)?;
            }
        }
        Ok(())
    }
    pub(super) fn advance(self, state: &mut JointState, h: f32, soft: bool) -> Checked<()> {
        match self {
            Fixed => (),
            Revolute { limits, .. } | Prismatic { limits, .. } => {
                let q = finite(state.position + h * state.velocity.x)?;
                state.position = q;
                if let Some((lo, hi)) = limits
                    && (!soft || lo == hi)
                {
                    // The tree projects all coupled rates via ABA after advancing poses.
                    state.position = finite(clamp_f32(q, lo, hi))?;
                }
            }
            Spherical {
                swing_limit,
                twist_limit,
                ..
            } => {
                let previous = safe_twist_axis(state.orientation)
                    .map(|_| bounded_twist(swing_twist_parts(state.orientation).1, twist_limit));
                state.orientation = rotation(state.orientation * exp(state.velocity * h)?)?;
                if !soft {
                    // Clamp orientation only; coupled ABA PGS in resolve_limits projects velocities.
                    self.limit_ball_pose(state, previous, false)?;
                } else {
                    // Soft limits keep locked axes pinned while allowing compliant overshoot on non-locked limits.
                    let locked_swing = swing_limit.filter(|&l| l == 0.);
                    let locked_twist = twist_limit.filter(|&(a, b)| a == b);
                    if locked_swing.is_some() || locked_twist.is_some() {
                        Spherical {
                            swing_limit: locked_swing,
                            twist_limit: locked_twist,
                            drive: None,
                        }
                        .limit_ball_pose(state, previous, false)?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Link {
    pub(super) fn configure_motion(&mut self) {
        let link = self;
        match link.joint {
            Fixed => (),
            Revolute { axis, .. } | Prismatic { axis, .. } => {
                link.n = 1;
                let angular = matches!(link.joint, Revolute { .. });
                link.st.0[0] = SpatialVec6 {
                    angular: if angular { axis } else { Vec3::ZERO },
                    linear: if angular { Vec3::ZERO } else { axis },
                }
                .wide();
            }
            Spherical { .. } => {
                link.n = 3;
                for (i, row) in link.st.0.iter_mut().enumerate().take(3) {
                    row[i] = 1.;
                }
            }
        }
    }
    pub(crate) fn verify_state(&self, state: State, parent: Option<State>) -> Checked<()> {
        let mut expected = Link {
            joint: self.joint,
            ..Link::default()
        };
        expected.configure_motion();
        if parent.is_none() && self.n == 6 {
            expected.n = 6;
            for (i, row) in expected.st.0.iter_mut().enumerate().take(6) {
                row[i] = 1.;
            }
        }
        if expected.n != self.n || expected.st.0 != self.st.0 {
            return Err(INVALID);
        }
        if let Some(p) = parent {
            let mut fk = state;
            fk.refresh(self, p)?;
            // Recentring translates world positions independently.
            let scale = 1. + p.world.p.length() + self.rest.p.length() + state.world.p.length();
            let error = (fk.world.p - state.world.p).length();
            if fk.x.0 != state.x.0
                || fk.world.q != state.world.q
                || !error.is_finite()
                || error > 16. * f32::EPSILON * scale
                || fk.v != state.v
            {
                return Err(INVALID);
            }
        } else {
            if state.x.0 != SpatialMat6::default().0 {
                return Err(INVALID);
            }
            if self.n == 0 {
                return if self.inertia.0 == SpatialMat6::default().0
                    && state.v == SpatialVec6::default()
                {
                    Ok(())
                } else {
                    Err(INVALID)
                };
            }
        }
        // Symmetric elimination with strictly positive pivots.
        let mut m = self.inertia.0;
        for k in 0..6 {
            if !m[k][k].is_finite() || m[k][k] <= 0. {
                return Err(INVALID);
            }
            for i in k + 1..6 {
                if self.inertia.0[i][k] != self.inertia.0[k][i] {
                    return Err(INVALID);
                }
                for j in k + 1..6 {
                    m[i][j] -= m[i][k] / m[k][k] * m[k][j];
                }
            }
        }
        self.inertia.inverse(6)?;
        link_min_inertia_at_com(self)?;
        Ok(())
    }
}
impl State {
    pub(super) fn point_velocity(self, p: Vec3, v: SpatialVec6) -> Checked<Vec3> {
        let w = v.rotate(self.world.q);
        vector(w.linear + w.angular.cross(p - self.world.p))
    }
    pub(super) fn joint_motion(self, link: &Link) -> Checked<SpatialVec6> {
        let rate = SpatialVec6 {
            angular: self.joint.velocity,
            linear: Vec3::ZERO,
        };
        narrow(link.st.transpose_mul(rate.wide()))
    }
    pub(super) fn refresh(&mut self, link: &Link, parent: Self) -> Checked<()> {
        let mut local = link.rest;
        match link.joint {
            Fixed => (),
            Revolute { axis, .. } => {
                local.q = rotation(local.q * Quat::from_axis_angle(axis, self.joint.position))?
            }
            Prismatic { axis, .. } => {
                local.p = vector(local.transform_point(axis * self.joint.position))?
            }
            Spherical { .. } => local.q = rotation(local.q * self.joint.orientation)?,
        }
        self.world = pose(parent.world * local)?;
        self.x = SpatialMat6::x(local);
        self.refresh_velocity(link, parent.v)
    }
    pub(super) fn refresh_velocity(&mut self, link: &Link, parent: SpatialVec6) -> Checked<()> {
        let mut v = self.x.mul(parent.wide());
        add_scaled(&mut v, self.joint_motion(link)?.wide(), 1.);
        self.v = narrow(v)?;
        Ok(())
    }
}
