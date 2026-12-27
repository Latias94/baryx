use crate::{
    RagdollDrive3d, RagdollMode, RagdollPool3d,
    math::{Res, check, finite, rotation, validate_position},
};
use baryx_3d::{
    BodyPose3d, Capsule3d, Quat, QueryFilter3d, Shape3d, Transform3, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::math::{Mat3, flush_subnormal_f32, min_f32};

/// Pelvis axes are +Z anterior, +X right and +Y toward the head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LyingOrientation3d {
    /// Face up.
    Supine,
    /// Face down.
    Prone,
    /// Left side against the ground.
    LeftSide,
    /// Right side against the ground.
    RightSide,
}
/// Choose the dominant axis. Equal projections favor the facing direction.
pub fn classify_lying_orientation(pelvis_rotation: Quat, up: Vec3) -> LyingOrientation3d {
    let local = pelvis_rotation.inv_rotate(up);
    if local.z.abs() >= local.x.abs() {
        if local.z >= 0. {
            LyingOrientation3d::Supine
        } else {
            LyingOrientation3d::Prone
        }
    } else if local.x >= 0. {
        LyingOrientation3d::LeftSide
    } else {
        LyingOrientation3d::RightSide
    }
}
/// Project facing onto the ground, retaining the right axis when facing vertically.
/// A degenerate up direction falls back to world Y.
pub fn compute_aligned_root(pelvis_pose: Transform3, up: Vec3) -> Transform3 {
    let pose = compute_aligned_root_pose(pelvis_pose.into(), up);
    Transform3 {
        p: pose.p,
        q: pose.q,
    }
}
/// Align a world-space pelvis without narrowing its position. Near vertical
/// facing, use pelvis right throughout a dead zone to avoid unstable yaw.
pub fn compute_aligned_root_pose<P: WorldPos3>(
    pelvis_pose: BodyPose3d<P>,
    up: Vec3,
) -> BodyPose3d<P> {
    let mut y = up.normalize_or_zero();
    if y == Vec3::ZERO || !y.is_finite() {
        y = Vec3::Y;
    }
    let q = pelvis_pose.q.normalize_or_identity_eps(1e-12);
    let mut x = y.cross(q.rotate(Vec3::Z));
    if x.length_squared() < 0.04 {
        x = y.cross(q.rotate(Vec3::X).cross(y));
    }
    x = x.normalize_or_zero();
    let z = x.cross(y).normalize_or_zero();
    BodyPose3d::new(
        pelvis_pose.p,
        Quat::from_mat3(Mat3 {
            x_axis: x,
            y_axis: y,
            z_axis: z,
        })
        .normalize()
        .canonical_hemisphere(),
    )
}
/// Test a root-local standing capsule in the published query epoch. Exclude
/// the character's own bodies in the supplied filter. Floor tangency is allowed.
pub fn check_stand_clearance<P: WorldPos3>(
    world: &World3dCore<P>,
    root_pose: impl Into<BodyPose3d<P>>,
    capsule: Capsule3d,
    filter: QueryFilter3d,
) -> Res<bool> {
    let mut pose = root_pose.into();
    validate_position(pose.p)?;
    pose.q = rotation(pose.q)?;
    let shape = Shape3d::Capsule(capsule);
    shape.validate()?;
    Ok(world
        .query_view()?
        .cast_shape_with_collector(&shape, pose, Vec3::ZERO, filter, |hit| {
            hit.separation < -1e-5
        })?
        .is_none())
}

/// Fixed-tick transition clock. Save its two words with the world snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GetUpTransition3d {
    elapsed: f32,
    duration: f32,
}
impl GetUpTransition3d {
    /// Start in dynamic mode. Duration is in seconds.
    pub fn new(duration: f32) -> Res<Self> {
        Self::from_bits([0, duration.to_bits()])
    }
    /// Exact elapsed and duration bits, in that order.
    pub fn to_bits(self) -> [u32; 2] {
        [self.elapsed.to_bits(), self.duration.to_bits()]
    }
    /// Validate and restore a saved transition clock.
    pub fn from_bits(words: [u32; 2]) -> Res<Self> {
        let [elapsed, duration] = words.map(f32::from_bits);
        finite(elapsed.is_finite() && duration.is_finite())?;
        check(duration > 0. && (0.0..=duration).contains(&elapsed))?;
        let duration = flush_subnormal_f32(duration);
        check(duration > 0.)?;
        Ok(Self {
            elapsed: flush_subnormal_f32(elapsed),
            duration,
        })
    }
    /// Smoothstep animation weight with zero derivative at both handoffs.
    pub fn blend_alpha(self) -> f32 {
        let t = self.elapsed / self.duration;
        t * t * (3. - 2. * t)
    }
    /// Hold the clock while the capsule is blocked.
    pub fn advance(&mut self, dt: f32, clear: bool) -> Res {
        finite(dt.is_finite())?;
        check(dt >= 0.)?;
        if clear {
            self.elapsed = flush_subnormal_f32(min_f32(
                self.duration,
                self.elapsed + flush_subnormal_f32(dt),
            ));
        }
        Ok(())
    }
    /// Gradually enable the authored drives, then hand off to animation.
    pub fn mode(self, drive: RagdollDrive3d) -> Res<RagdollMode> {
        let drive = drive.validated()?;
        let a = self.blend_alpha();
        Ok(if self.elapsed == 0. {
            RagdollMode::Dynamic
        } else if self.elapsed == self.duration {
            RagdollMode::Kinematic
        } else {
            RagdollMode::ActiveDrive {
                stiffness: a * drive.stiffness,
                damping: a * drive.damping,
                max_torque: a * drive.max_torque,
            }
        })
    }
    /// Set animation targets on the pool before calling. The pool migrates live
    /// linear and angular velocities at handoff. No pose or velocity is reset.
    pub fn step_pool<P: WorldPos3>(
        &mut self,
        pool: &mut RagdollPool3d<P>,
        world: &mut World3dCore<P>,
        slot: usize,
        drive: RagdollDrive3d,
        dt: f32,
        clear: bool,
    ) -> Res {
        let mut next = *self;
        next.advance(dt, clear)?;
        pool.set_mode(world, slot, next.mode(drive)?)?;
        *self = next;
        Ok(())
    }
}
