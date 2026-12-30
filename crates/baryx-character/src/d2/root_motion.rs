use super::{
    CharacterPeer2d, CharacterVirtual2d,
    geometry::{validate_peers_2d, validate_rotation},
};
use crate::state::*;
use baryx_2d::CommandBuffer2d;
use baryx_2d::WorldPos2;
use baryx_2d::{QueryView2d, World2dCore};

use baryx_foundation::math::{Rot2, Vec2, atan2};

/// Animation and locomotion input for one 2D character tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterMotionInput2d {
    /// Caller-owned replay key.
    pub tick: u64,
    /// Ground-relative locomotion velocity.
    pub wish_velocity: Vec2,
    /// Animation displacement in world axes.
    pub root_delta: Vec2,
    /// Incremental local collision-shape rotation.
    pub root_rotation: Rot2,
    /// Optional foot-preserving profile change.
    pub target_shape: Option<CharacterShapeId>,
    /// Application tags copied into the result.
    pub flags: u32,
}

/// Collision-adjusted animation contribution after one 2D tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterMotionResult2d {
    /// Applied animation displacement.
    pub applied_delta: Vec2,
    /// Unconsumed animation displacement.
    pub residual_delta: Vec2,
    /// Applied incremental rotation.
    pub applied_rotation: Rot2,
    /// Unconsumed local rotation relative to the applied orientation.
    pub residual_rotation: Rot2,
    /// Whether the requested profile was installed.
    pub shape_switched: bool,
    /// Material of the resulting support.
    pub ground_material: u32,
    /// Application tags from the input.
    pub flags: u32,
}

impl<P: WorldPos2> CharacterVirtual2d<P> {
    /// Includes peers and listener filtering in every sweep. The listener may
    /// also run during the wish-only solve. Only a successful combined solve
    /// publishes controller state, pushes and proxy commands.
    #[allow(clippy::too_many_arguments)]
    pub fn update_with_root_motion_with(
        &mut self,
        dt: f32,
        gravity: Vec2,
        input: CharacterMotionInput2d,
        query: &QueryView2d<'_, World2dCore<P>>,
        peers: &[CharacterPeer2d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec2, P>,
        commands: &mut CommandBuffer2d<P>,
    ) -> Result<CharacterMotionResult2d> {
        let (root, delta) = crate::motion::RootMotion::new(
            dt,
            gravity,
            input.wish_velocity,
            input.root_delta,
            input.root_rotation,
            validate_rotation,
        )?;
        self.validate_proxy(query)?;
        validate_peers_2d(peers)?;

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
        let mut applied_rotation = delta;
        if delta != Rot2::IDENTITY {
            let mut motion = self.motion(query, peers, initial.profile, q, false)?;
            let angle = atan2(delta.sin, delta.cos);
            let fraction =
                motion
                    .scene
                    .rotation_fraction(initial.position, angle, None, listener)?;
            if fraction != 1. {
                applied_rotation = Rot2::from_radians(angle * fraction);
            }
        }
        let rotation = if applied_rotation == Rot2::IDENTITY {
            q
        } else {
            validate_rotation(q * applied_rotation)?
        };

        let (solved, applied_delta, residual_delta) = root.solve(initial, |state, combined| {
            let rotation = if combined { rotation } else { q };
            self.motion(query, peers, state.profile, rotation, true)?
                .solve(state, dt, gravity, UpdateSettings::default(), listener)
        })?;
        finite(applied_delta.is_finite() && residual_delta.is_finite())?;
        let residual_rotation = validate_rotation(applied_rotation.inv_mul(delta))?;
        self.commit_motion(solved, proxy, commands);
        if self.state.crushed {
            listener.on_crushed();
        }
        Ok(CharacterMotionResult2d {
            applied_delta,
            residual_delta,
            applied_rotation,
            residual_rotation,
            shape_switched,
            ground_material: self.ground_material(),
            flags: input.flags,
        })
    }
}
