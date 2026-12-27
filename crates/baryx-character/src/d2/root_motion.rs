use super::{
    CharacterPeer2d, CharacterVirtual2d,
    geometry::{validate_peers_2d, validate_rotation},
    scene::Scene2d,
};
use crate::state::*;
use baryx_2d::CommandBuffer2d;
use baryx_2d::{QueryFilter2d, QueryView2d, World2d};
use baryx_core::SensorMode;
use baryx_foundation::{
    error::PhysicsError,
    math::{Rot2, Transform2, Vec2, atan2},
};
#[cfg(feature = "f64-world")]
use {
    super::{CharacterVirtual2dF64, scene::Scene2dF64},
    baryx_2d::{DVec2, World2dF64},
};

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
    /// Whether the requested profile was installed.
    pub shape_switched: bool,
    /// Material of the resulting support.
    pub ground_material: u32,
    /// Application tags from the input.
    pub flags: u32,
}

macro_rules! controller2d_root_motion {
    ($controller:ident, $scene:ident, $world:ty, $point:ty) => {
        impl $controller {
            /// Applies a foot-preserving stance request, swept rotation and combined
            /// locomotion. A blocked stance leaves the original profile in use.
            pub fn update_with_root_motion(
                &mut self,
                dt: f32,
                gravity: Vec2,
                input: CharacterMotionInput2d,
                query: &QueryView2d<'_, $world>,
                commands: &mut CommandBuffer2d<$point>,
            ) -> Result<CharacterMotionResult2d> {
                self.update_with_root_motion_with(
                    dt,
                    gravity,
                    input,
                    query,
                    &[],
                    &mut DefaultContactListener,
                    commands,
                )
            }

            /// Includes peers and listener filtering in every sweep. The listener may
            /// also run during the wish-only solve. Only a successful combined solve
            /// publishes controller state, pushes and proxy commands.
            #[allow(clippy::too_many_arguments)]
            pub fn update_with_root_motion_with(
                &mut self,
                dt: f32,
                gravity: Vec2,
                input: CharacterMotionInput2d,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
                commands: &mut CommandBuffer2d<$point>,
            ) -> Result<CharacterMotionResult2d> {
                finite(
                    dt.is_finite()
                        && gravity.is_finite()
                        && input.wish_velocity.is_finite()
                        && input.root_delta.is_finite(),
                )?;
                check((1e-8..=1e3).contains(&dt))?;
                let delta = validate_rotation(input.root_rotation)?;
                let combined =
                    (input.wish_velocity + input.root_delta * (1. / dt)).flush_subnormal();
                finite(
                    (combined * dt).length_squared().is_finite()
                        && (input.wish_velocity * dt).length_squared().is_finite()
                        && (gravity * dt).is_finite(),
                )?;
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;

                let mut initial = self.state;
                if let Some(id) = input.target_shape
                    && id != initial.profile
                {
                    initial = self
                        .stage_shape(
                            id,
                            self.static_cfg.tolerance,
                            Some(dt),
                            query,
                            peers,
                            listener,
                        )?
                        .unwrap_or(initial);
                }
                let shape_switched = initial.profile != self.state.profile;
                let proxy = self.prepare_proxy_sync(query, initial.profile)?;
                let q = self.rotation;
                let mut applied_rotation = delta;
                if delta != Rot2::IDENTITY {
                    let cfg = initial.tuning(self.static_cfg);
                    let mut scene = bind_scene!(
                        self,
                        $scene,
                        query,
                        initial.profile,
                        q,
                        cfg,
                        passages,
                        peers
                    );
                    let angle = atan2(delta.sin, delta.cos);
                    let fraction =
                        scene.rotation_fraction(initial.position, angle, None, listener)?;
                    if fraction != 1. {
                        applied_rotation = Rot2::from_radians(angle * fraction);
                    }
                }
                let rotation = if applied_rotation == Rot2::IDENTITY {
                    q
                } else {
                    validate_rotation(q * applied_rotation)?
                };

                // Both solves start from the same stance and one-way passage history.
                // The second replaces all staged contacts, passages and pushes.
                let mut solve = |velocity, rotation| {
                    initial.velocity = velocity;
                    self.solve_motion(
                        (initial, rotation),
                        dt,
                        gravity,
                        UpdateSettings::default(),
                        query,
                        peers,
                        listener,
                    )
                };
                let baseline = if input.root_delta != Vec2::ZERO {
                    Some(solve(input.wish_velocity, q)?.state.position)
                } else {
                    None
                };
                let solved = solve(combined, rotation)?;
                let applied_delta = baseline.map_or(Vec2::ZERO, |start| {
                    solved.state.position.difference(start).flush_subnormal()
                });
                let residual_delta = (input.root_delta - applied_delta).flush_subnormal();
                finite(applied_delta.is_finite() && residual_delta.is_finite())?;
                self.commit_motion(solved, proxy, commands);
                if self.state.crushed {
                    listener.on_crushed();
                }
                Ok(CharacterMotionResult2d {
                    applied_delta,
                    residual_delta,
                    applied_rotation,
                    shape_switched,
                    ground_material: self.ground_material(),
                    flags: input.flags,
                })
            }
        }
    };
}

controller2d_root_motion!(CharacterVirtual2d, Scene2d, World2d, Vec2);
#[cfg(feature = "f64-world")]
controller2d_root_motion!(CharacterVirtual2dF64, Scene2dF64, World2dF64, DVec2);
