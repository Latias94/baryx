use super::geometry::{head_submerged_2d, validate_peers_2d, validate_rotation};
use super::precision::Precision;
use super::{CharacterPeer2d, CharacterVirtual2d, LedgeHit2d, SwimmingState2d};
use crate::{motion, state::*};
use baryx_2d::CommandBuffer2d;
use baryx_2d::{BuoyancySurface2d, QueryView2d, World2dCore, geom::submerged_area_relative_2d};
use baryx_foundation::math::{Rot2, Transform2, Vec2};

#[allow(private_bounds)]
impl<P: Precision> CharacterVirtual2d<P> {
    controller_accessors!(@actions
        Vec2, QueryView2d<'_, World2dCore<P>>, CharacterPeer2d, CommandBuffer2d, validate_peers_2d,
        LedgeHit2d, BuoyancySurface2d, SwimmingState2d;
        /// Samples the character's current submersion fraction, swimming status, head submersion,
        /// and fluid velocity against a [`BuoyancySurface2d`] without modifying velocity.
        sample_swimming_state;
        /// Integrates deterministic Archimedes buoyancy acceleration, passive implicit linear +
        /// quadratic water drag, and fluid current drift against a [`BuoyancySurface2d`].
        ///
        /// Call before [`Self::extended_update`] on each fixed tick. Equilibrium depth satisfies
        /// `submerged_fraction == body_density / fluid_density` (where `body_density` defaults to
        /// `mass / active_shape_area`).
        apply_buoyancy;
        /// Tries a registered shape, preserving foot height in platformer mode.
        /// Returns whether clearance was sufficient for the swap.
        set_shape;
        /// Tries a registered shape allowing up to `max_penetration_depth` overlap and optional `dt`.
        set_shape_with_tolerance;
        /// Attempts to switch to registered shape `id`, preserving foot height in platformer mode.
        ///
        /// If the centered pose is blocked beyond `max_penetration_depth`, deterministically
        /// searches bounded lateral and vertical clearance offsets within `max_offset` meters
        /// (rejecting offsets that cannot be reached without tunneling through walls) and
        /// commits the nearest collision-free pose. Returns `Ok(Some(applied_offset))` on
        /// success (`Vec2::ZERO` if centered succeeded), or `Ok(None)` without mutating state
        /// when no valid offset exists (such as inside a low tunnel).
        try_switch_shape_with_offset;
        /// Deterministic 4-stage ledge / mantle probe: sweeps forward wall, probes downward
        /// past the lip for a walkable top surface, validates overhead ceiling and standing
        /// capsule clearance, and returns exact climbable ledge geometry without mutating state.
        probe_ledge;
    );

    fn immersion(
        &self,
        surface: &BuoyancySurface2d<P>,
        settings: SwimmingSettings,
    ) -> Result<motion::Immersion<Vec2>> {
        surface.validate()?;
        let settings = settings.validate()?;
        let (state, rotation) = (self.state, self.rotation);
        let shape = self.shape();
        let rel_tf = Transform2 {
            p: rotation.rotate(state.params.shape_offset),
            q: rotation,
        };
        let sub = submerged_area_relative_2d(
            shape,
            state.position.into(),
            rel_tf,
            surface.surface_point.into(),
            surface.surface_normal,
        )?;
        let head_submerged = head_submerged_2d(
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
            total: sub.total_area,
            submerged: sub.submerged_area,
            density: surface.fluid_density,
            scale: surface.buoyancy_scale,
            drag: surface.linear_drag,
            settings,
        })
    }

    /// Clearance-checked rotation update rejecting orientations penetrating beyond `max_penetration_depth`.
    pub fn set_rotation_checked(
        &mut self,
        rotation: Rot2,
        max_penetration_depth: f32,
        query: &QueryView2d<'_, World2dCore<P>>,
    ) -> Result<bool> {
        let rotation = validate_rotation(rotation)?;
        finite(max_penetration_depth.is_finite())?;
        check(max_penetration_depth >= 0.)?;
        self.validate_proxy(query)?;
        if !self
            .motion(query, &[], self.state.profile, rotation, false)?
            .check_rotation(max_penetration_depth)?
        {
            return Ok(false);
        }
        self.rotation = rotation;
        Ok(true)
    }
}
