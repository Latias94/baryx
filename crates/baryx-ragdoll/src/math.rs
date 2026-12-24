use baryx_3d::{BodyPose3d, DVec3, PhysicsError, Quat, Transform3, Vec3, WorldPos3};
use baryx_foundation::math::{abs_f32, atan2};
use core::f32::consts::{PI, TAU};

pub(crate) type Res<T = ()> = Result<T, PhysicsError>;

pub(crate) fn check(ok: bool) -> Res {
    if ok {
        Ok(())
    } else {
        Err(PhysicsError::InvalidParameter)
    }
}

pub(crate) fn finite(ok: bool) -> Res {
    if ok {
        Ok(())
    } else {
        Err(PhysicsError::NonFinite)
    }
}

pub(crate) fn unit(q: Quat) -> Res {
    let norm = q.dot(q);
    finite(q.is_finite() && norm.is_finite())?;
    check(abs_f32(norm - 1.0) <= 1e-4)
}

pub(crate) fn rotation(q: Quat) -> Res<Quat> {
    unit(q)?;
    Ok(q.normalize().canonical_hemisphere())
}

pub(crate) fn transform(mut pose: Transform3) -> Res<Transform3> {
    finite(pose.p.is_finite())?;
    pose.q = rotation(pose.q)?;
    pose.p = pose.p.flush_subnormal();
    Ok(pose)
}

pub(crate) fn validate_position<P: WorldPos3>(p: P) -> Res {
    finite(p.to_dvec3().sub_to_f32(DVec3::ZERO).is_finite())
}

pub(crate) fn timestep(dt: f32) -> Res {
    finite(dt.is_finite())?;
    check((1e-8..=1e3).contains(&dt))
}

pub(crate) fn compose<P: WorldPos3>(world: BodyPose3d<P>, local: Transform3) -> BodyPose3d<P> {
    BodyPose3d::new(
        world.p.add_f32(world.q.rotate(local.p)),
        (world.q * local.q).normalize().canonical_hemisphere(),
    )
}

pub(crate) fn relative<P: WorldPos3>(parent: BodyPose3d<P>, child: BodyPose3d<P>) -> Transform3 {
    Transform3 {
        p: parent.q.inv_rotate(child.p.sub_to_f32(parent.p)),
        q: parent.q.inv_mul(child.q).normalize().canonical_hemisphere(),
    }
}

pub(crate) fn rotvec(q: Quat) -> Vec3 {
    let q = q.canonical_hemisphere();
    let imaginary = Vec3::new(q.x, q.y, q.z);
    let sine = imaginary.length();
    let scale = if sine > 1e-8 {
        2.0 * atan2(sine, q.w) / sine
    } else {
        2.0
    };
    (imaginary * scale).flush_subnormal()
}

pub(crate) fn swing_twist(q: Quat) -> (Vec3, f32) {
    let twist = q.twist_angle(Vec3::X);
    let swing = rotvec(q * Quat::from_axis_angle(Vec3::X, -twist));
    (swing, twist)
}

// Differences of two principal angles are at most one turn apart.
pub(crate) fn wrap_pi(delta: f32) -> f32 {
    if delta > PI {
        delta - TAU
    } else if delta < -PI {
        delta + TAU
    } else {
        delta
    }
}

pub(crate) fn clamp_angle(angle: f32, lo: f32, hi: f32) -> f32 {
    if (lo..=hi).contains(&angle) {
        angle
    } else if abs_f32(wrap_pi(angle - lo)) <= abs_f32(wrap_pi(angle - hi)) {
        lo
    } else {
        hi
    }
}

pub(crate) fn sample_velocity<P: WorldPos3>(
    previous: BodyPose3d<P>,
    current: BodyPose3d<P>,
    center: Vec3,
    dt: f32,
) -> Res<(Vec3, Vec3)> {
    validate_position(previous.p)?;
    validate_position(current.p)?;
    let previous_q = rotation(previous.q)?;
    let current_q = rotation(current.q)?;
    // Subtract world origins before narrowing, then undo the integrator's COM correction.
    let offset_delta = current_q.rotate(center) - previous_q.rotate(center);
    let linear = ((current.p.sub_to_f32(previous.p) + offset_delta) * (1.0 / dt)).flush_subnormal();
    let angular = (rotvec(current_q * previous_q.conjugate()) * (1.0 / dt)).flush_subnormal();
    finite(linear.is_finite() && angular.is_finite())?;
    Ok((linear, angular))
}

pub(crate) fn read_poses<P: WorldPos3>(
    bone_count: usize,
    out: &mut [Transform3],
    mut pose_at: impl FnMut(usize) -> Res<BodyPose3d<P>>,
    mut parent_at: impl FnMut(usize) -> Option<usize>,
    origin: P,
) -> Res {
    check(out.len() == bone_count)?;
    validate_position(origin)?;
    for (index, output) in out.iter_mut().enumerate() {
        let pose = pose_at(index)?;
        let local = if let Some(parent) = parent_at(index) {
            relative(pose_at(parent)?, pose)
        } else {
            Transform3 {
                p: pose.p.sub_to_f32(origin),
                q: pose.q,
            }
        };
        finite(local.p.is_finite() && local.q.is_finite())?;
        *output = local;
    }
    Ok(())
}
