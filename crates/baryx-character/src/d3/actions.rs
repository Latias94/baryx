use super::geometry::{head_submerged_3d, validate_peers_3d, validate_rotation};
use super::{CharacterPeer3d, CharacterVirtual3d, LedgeHit3d, SwimmingState3d};
use crate::{motion, state::*};
use baryx_3d::{
    BuoyancySurface3d, CommandBuffer3d, Quat, QueryView3d, Transform3, Vec3, WorldPos3,
};

impl<P: WorldPos3> CharacterVirtual3d<P> {
    controller_accessors!(@actions
        Vec3, QueryView3d<'_, P>, CharacterPeer3d, CommandBuffer3d, validate_peers_3d,
        LedgeHit3d, BuoyancySurface3d, SwimmingState3d;
        /// Samples the character's current submersion fraction, swimming status, head submersion,
        /// and fluid velocity against a [`BuoyancySurface3d`] without modifying velocity.
        sample_swimming_state;
        /// Integrates deterministic Archimedes buoyancy acceleration, passive implicit linear +
        /// quadratic water drag, and fluid current drift against a [`BuoyancySurface3d`].
        ///
        /// Call before [`Self::extended_update`] on each fixed tick. Equilibrium depth satisfies
        /// `submerged_fraction == body_density / fluid_density` (where `body_density` defaults to
        /// `mass / active_shape_volume`).
        apply_buoyancy;
        /// Tries a registered shape at the same foot height using `collision_tolerance` as max penetration depth.
        /// A blocked swap changes no state. After success, call [Self::sync_inner_body] if using a proxy.
        set_shape;
        /// Tries a registered shape at the same foot height allowing up to `max_penetration_depth`
        /// overlap and optional `dt` for predicted moving-platform velocity refresh.
        set_shape_with_tolerance;
        /// Attempts to switch to registered shape `id`, preserving foot height along `up`.
        ///
        /// If the centered pose is blocked beyond `max_penetration_depth`, deterministically searches
        /// bounded lateral and vertical clearance offsets within `max_offset` meters (verifying
        /// collision-free reachability so stance transitions never tunnel through thin walls) and
        /// commits the nearest valid pose. Returns `Ok(Some(applied_offset))` on success (`Vec3::ZERO`
        /// when centered succeeded), or `Ok(None)` without mutating state if no valid pose exists
        /// (for example, inside a low tunnel).
        try_switch_shape_with_offset;
        /// Deterministic 4-stage ledge / mantle probe: sweeps forward wall, probes downward past the
        /// lip for a walkable top surface, validates overhead ceiling and standing capsule fit, and
        /// returns exact climbable ledge geometry without mutating character state.
        probe_ledge;
    );

    fn immersion(
        &self,
        surface: &BuoyancySurface3d<P>,
        settings: SwimmingSettings,
    ) -> Result<motion::Immersion<Vec3>> {
        surface.validate()?;
        let settings = settings.validate()?;
        let (state, rotation) = (self.state, self.rotation);
        let shape = self.shape();
        let rel_tf = Transform3 {
            p: rotation.rotate(state.params.shape_offset),
            q: rotation,
        };
        let sub = baryx_geom3d::submerged_volume_relative_3d(
            shape,
            state.position.to_dvec3(),
            rel_tf,
            surface.surface_point.to_dvec3(),
            surface.surface_normal,
        )?;
        let head_submerged = head_submerged_3d(
            shape,
            state.position,
            rotation,
            state.params.shape_offset,
            state.params.up,
            surface,
            settings.head_height_fraction,
        );
        Ok(motion::Immersion {
            swimming: SwimmingState::sample(
                sub.submerged_fraction,
                head_submerged,
                surface.fluid_velocity,
                settings,
            ),
            total: sub.total_volume,
            submerged: sub.submerged_volume,
            density: surface.fluid_density,
            scale: surface.buoyancy_scale,
            drag: surface.linear_drag,
            settings,
        })
    }

    /// Clearance-checked rotation update rejecting orientations that penetrate beyond `max_penetration_depth`.
    pub fn set_rotation_checked(
        &mut self,
        rotation: Quat,
        max_penetration_depth: f32,
        query: &QueryView3d<'_, P>,
    ) -> Result<bool> {
        let rotation = validate_rotation(rotation)?;
        finite(max_penetration_depth.is_finite())?;
        check(max_penetration_depth >= 0.)?;
        self.validate_proxy(query)?;
        if !self
            .motion(query, &[], self.state.profile, rotation)?
            .check_rotation(max_penetration_depth)?
        {
            return Ok(false);
        }
        self.rotation = rotation;
        Ok(true)
    }
}
