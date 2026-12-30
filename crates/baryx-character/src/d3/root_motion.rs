use super::{
    CharacterPeer3d, CharacterVirtual3d,
    geometry::{validate_peers_3d, validate_rotation},
};
use crate::state::*;
use baryx_3d::{CommandBuffer3d, Quat, QueryView3d, Transform3, Vec3, WorldPos3};
use baryx_foundation::math::atan2;

/// Animation input for one simulation tick. Translation uses world axes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterMotionInput3d {
    /// Caller-owned replay key.
    pub tick: u64,
    /// Ground-relative locomotion excluding animation and carrier velocity.
    pub wish_velocity: Vec3,
    /// Displacement in meters and incremental local rotation.
    pub root_delta: Transform3,
    /// Optional foot-preserving shape change before movement.
    pub target_shape: Option<CharacterShapeId>,
    /// Application tags passed through to the result.
    pub flags: u32,
}

/// Animation contribution after collision response.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterMotionResult3d {
    /// Actual added translation and local rotation.
    pub applied_delta: Transform3,
    /// Unconsumed translation and rotation relative to the applied orientation.
    pub residual_delta: Transform3,
    /// Whether the requested profile was installed.
    pub shape_switched: bool,
    /// Material of the resulting support, or zero.
    pub ground_material: u32,
    /// Caller tags from the input.
    pub flags: u32,
}

impl<P: WorldPos3> CharacterVirtual3d<P> {
    /// Include virtual peers and listener filtering in stance, rotation and both
    /// translation solves. Listener callbacks may run during the dry solve too.
    #[allow(clippy::too_many_arguments)]
    pub fn update_with_root_motion_with(
        &mut self,
        dt: f32,
        gravity: Vec3,
        input: CharacterMotionInput3d,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result<CharacterMotionResult3d> {
        let (root, delta) = crate::motion::RootMotion::new(
            dt,
            gravity,
            input.wish_velocity,
            input.root_delta.p,
            input.root_delta.q,
            validate_rotation,
        )?;
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        let mut initial = self.state;
        if let Some(id) = input.target_shape.filter(|id| *id != initial.profile) {
            let depth = self.static_cfg.tolerance;
            initial = self
                .current_motion(query, peers)?
                .stage_shape(id, depth, Some(dt), listener)?
                .unwrap_or(initial);
        }
        let shape_switched = initial.profile != self.state.profile;
        let proxy = self.prepare_proxy_sync(query, initial.profile)?;
        let q = self.rotation;
        let mut applied = Transform3::IDENTITY;
        if delta != Quat::IDENTITY {
            let mut motion = self.motion(query, peers, initial.profile, q)?;
            let axis = Vec3::new(delta.x, delta.y, delta.z);
            let angular = q.rotate(axis.normalize_or_zero()) * (2. * atan2(axis.length(), delta.w));
            let fraction =
                motion
                    .scene
                    .rotation_fraction(initial.position, angular, None, listener)?;
            applied.q = Quat::IDENTITY.slerp(delta, fraction);
        }
        let (solved, translation, residual_translation) =
            root.solve(initial, |state, combined| {
                let rotation = if combined && applied.q != Quat::IDENTITY {
                    validate_rotation(q * applied.q)?
                } else {
                    q
                };
                self.motion(query, peers, state.profile, rotation)?.solve(
                    state,
                    dt,
                    gravity,
                    UpdateSettings::default(),
                    listener,
                )
            })?;
        applied.p = translation;
        let residual = Transform3 {
            p: residual_translation,
            q: validate_rotation(applied.q.inv_mul(delta))?,
        };
        finite(applied.p.is_finite() && residual.p.is_finite())?;
        self.commit_motion(solved, query, proxy, commands);
        if self.state.crushed {
            listener.on_crushed();
        }
        Ok(CharacterMotionResult3d {
            applied_delta: applied,
            residual_delta: residual,
            shape_switched,
            ground_material: self.ground_material(),
            flags: input.flags,
        })
    }
}
