//! Ergonomic articulated tractor-trailer coupling helpers built on native `baryx-3d` joints.

use alloc::vec::Vec;
use baryx_3d::{
    BodyId, JointDesc3d, JointFrame3d, JointId, PhysicsError, SwingTwistJoint3d, Vec3, World3dCore,
    WorldPos3,
};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{atan2, clamp_f32},
};

use crate::{
    Result, VehicleController3d,
    desc::{nonnegative, positive},
    finite, require,
};

/// Coupling joint topology for an articulated tractor-trailer hitch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrailerHitchKind {
    /// Elliptical swing-twist ball or fifth-wheel hitch with anti-jackknife yaw, pitch, and
    /// roll limits.
    #[default]
    SwingTwist,
    /// Unconstrained spherical ball hitch without angular limits.
    Spherical,
}

/// Configuration for coupling a towed trailer chassis to a tractor chassis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrailerHitchDesc3d {
    /// Hitch anchor in tractor chassis-local metres (typically behind the rear axle, `-Z`).
    pub tractor_anchor: Vec3,
    /// Hitch anchor in trailer chassis-local metres (typically at the front tongue, `+Z`).
    pub trailer_anchor: Vec3,
    /// Joint topology (`SwingTwist` with anti-jackknife limits or free `Spherical`).
    pub kind: TrailerHitchKind,
    /// Maximum articulation yaw half-angle in radians (anti-jackknife limit, default `1.05` rad).
    /// Used when `kind == TrailerHitchKind::SwingTwist`.
    pub max_yaw_angle: f32,
    /// Maximum articulation pitch half-angle in radians over crests and dips (default `0.45` rad).
    /// Used when `kind == TrailerHitchKind::SwingTwist`.
    pub max_pitch_angle: f32,
    /// Maximum relative roll twist half-angle in radians (default `0.25` rad).
    /// Used when `kind == TrailerHitchKind::SwingTwist`.
    pub max_roll_angle: f32,
    /// Optional joint compliance frequency in Hz (`0.0` = hard constraint, default `0.0`).
    pub hertz: f32,
    /// Damping ratio when `hertz > 0.0` (default `1.0`).
    pub zeta: f32,
    /// Optional break force threshold in newtons (`None` = unbreakable).
    pub break_force: Option<f32>,
    /// Optional break torque threshold in N·m (`None` = unbreakable).
    pub break_torque: Option<f32>,
    /// Whether the tractor and trailer chassis bodies should collide with each other (default `false`).
    pub collide_connected: bool,
}

impl Default for TrailerHitchDesc3d {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, 0.0, -1.6), Vec3::new(0.0, 0.0, 2.0))
    }
}

impl TrailerHitchDesc3d {
    /// Creates a `SwingTwist` hitch descriptor with sensible anti-jackknife yaw (`~60°`),
    /// pitch (`~26°`), and roll (`~14°`) limits.
    pub const fn new(tractor_anchor: Vec3, trailer_anchor: Vec3) -> Self {
        Self {
            tractor_anchor,
            trailer_anchor,
            kind: TrailerHitchKind::SwingTwist,
            max_yaw_angle: 1.05,
            max_pitch_angle: 0.45,
            max_roll_angle: 0.25,
            hertz: 0.0,
            zeta: 1.0,
            break_force: None,
            break_torque: None,
            collide_connected: false,
        }
    }

    /// Validates anchors, angular limits, compliance parameters, and break thresholds.
    pub fn validate(&self) -> Result {
        finite(
            self.tractor_anchor.length_squared().is_finite()
                && self.trailer_anchor.length_squared().is_finite(),
        )?;
        nonnegative(&[
            self.max_yaw_angle,
            self.max_pitch_angle,
            self.max_roll_angle,
            self.hertz,
            self.zeta,
        ])?;
        require(
            self.max_yaw_angle <= core::f32::consts::PI
                && self.max_pitch_angle <= core::f32::consts::PI
                && self.max_roll_angle <= core::f32::consts::PI,
        )?;
        for threshold in [self.break_force, self.break_torque].into_iter().flatten() {
            positive(&[threshold])?;
        }
        Ok(())
    }
}

/// Attaches a towed trailer chassis body to a tractor chassis body using a deterministic
/// `SwingTwist` or `Spherical` joint.
///
/// The created joint is native `baryx-3d` state and participates automatically in rollback
/// snapshots, floating-origin rebasing, binary serialization, and `f64-world` precision.
///
/// In `SwingTwist` mode, the joint frame maps vehicle `+Z` (forward) to twist (roll),
/// vehicle `+Y` (up) to the plane swing axis (anti-jackknife yaw limit `max_yaw_angle`), and
/// vehicle `-X` (left) to the normal swing axis (crest/dip pitch limit `max_pitch_angle`).
pub fn attach_trailer_hitch<P: WorldPos3 + 'static>(
    world: &mut World3dCore<P>,
    tractor: BodyId,
    trailer: BodyId,
    desc: TrailerHitchDesc3d,
) -> Result<JointId> {
    let _fp = DeterministicFpGuard::enter();
    require(tractor != trailer)?;
    desc.validate()?;
    let mut joint = match desc.kind {
        TrailerHitchKind::SwingTwist => JointDesc3d::swing_twist_from_axes(
            tractor,
            trailer,
            desc.tractor_anchor,
            desc.trailer_anchor,
            Vec3::Z,
            -Vec3::X,
            Vec3::Z,
            -Vec3::X,
            SwingTwistJoint3d::new(
                desc.max_pitch_angle,
                desc.max_yaw_angle,
                -desc.max_roll_angle,
                desc.max_roll_angle,
            ),
        ),
        TrailerHitchKind::Spherical => JointDesc3d::spherical(
            tractor,
            trailer,
            JointFrame3d {
                local_anchor_a: desc.tractor_anchor,
                local_anchor_b: desc.trailer_anchor,
                ..JointFrame3d::default()
            },
        ),
    };
    joint.hertz = desc.hertz;
    joint.zeta = desc.zeta;
    joint.break_force = desc.break_force;
    joint.break_torque = desc.break_torque;
    joint.collide_connected = desc.collide_connected;
    world.create_joint(joint)
}

// Plan both updates before creating a joint so a failed lookup or allocation
// cannot leave the hitch attached with only one filter updated.
fn with_partner<P: WorldPos3 + 'static>(
    world: &World3dCore<P>,
    vehicle: &VehicleController3d<P>,
    partner: BodyId,
) -> Result<Vec<BodyId>> {
    let current = &vehicle.core.frame(world)?.excluded;
    let mut ids = Vec::new();
    ids.try_reserve_exact(current.len() + 1)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    ids.extend_from_slice(current);
    if let Err(pos) = ids.binary_search(&partner) {
        ids.insert(pos, partner);
    }
    Ok(ids)
}

/// Couples a tractor [`VehicleController3d`] and a towed trailer [`VehicleController3d`] via
/// [`attach_trailer_hitch`] and appends each chassis to the other controller's excluded wheel-probe
/// body list (preserving and deduplicating existing exclusions, and preflighting capacity before
/// creating the joint).
pub fn couple_trailer_controllers<P: WorldPos3 + 'static>(
    world: &mut World3dCore<P>,
    tractor: &mut VehicleController3d<P>,
    trailer: &mut VehicleController3d<P>,
    desc: TrailerHitchDesc3d,
) -> Result<JointId> {
    let _fp = DeterministicFpGuard::enter();
    require(tractor.chassis() != trailer.chassis())?;
    desc.validate()?;
    let tractor_excluded = with_partner(world, tractor, trailer.chassis())?;
    let trailer_excluded = with_partner(world, trailer, tractor.chassis())?;
    let joint = attach_trailer_hitch(world, tractor.chassis(), trailer.chassis(), desc)?;
    tractor.store_excluded_bodies(world, tractor_excluded)?;
    trailer.store_excluded_bodies(world, trailer_excluded)?;
    Ok(joint)
}

/// Computes the signed relative articulation yaw angle (in radians, `[-PI, PI]`) of `trailer`
/// relative to `tractor` in the tractor's horizontal (`XZ`) plane.
pub fn trailer_yaw_angle<P: WorldPos3>(
    world: &World3dCore<P>,
    tractor: BodyId,
    trailer: BodyId,
) -> Result<f32> {
    let _fp = DeterministicFpGuard::enter();
    let qa = world
        .body_transform(tractor)
        .ok_or(PhysicsError::InvalidHandle)?
        .q;
    let qb = world
        .body_transform(trailer)
        .ok_or(PhysicsError::InvalidHandle)?
        .q;
    let trailer_fwd_in_tractor = qa.inv_rotate(qb.rotate(Vec3::Z));
    let yaw = atan2(
        clamp_f32(trailer_fwd_in_tractor.x, -1.0, 1.0),
        clamp_f32(trailer_fwd_in_tractor.z, -1.0, 1.0),
    );
    Ok(yaw)
}
