use super::{CharacterVirtual3d, geometry::validate_rotation};
use crate::state::*;
use baryx_3d::{
    BodyPose3d, CommandBuffer3d, Quat, QueryView3d, ShapeCastStatus, Transform3, Vec3, WorldPos3,
};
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
    pub stance: Option<CharacterShapeId>,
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
    /// Material of the resulting support, or zero.
    pub ground_material: u32,
    /// Caller tags from the input.
    pub flags: u32,
}

impl<P: WorldPos3> CharacterVirtual3d<P> {
    /// Sweeps animation and wish motion together. A dry solve from the same initial
    /// state isolates the animation contribution when a wall clips platform carry
    /// or wish motion. Only the combined solve publishes pushes. A blocked stance
    /// request leaves the current shape in place.
    pub fn update_with_root_motion(
        &mut self,
        dt: f32,
        gravity: Vec3,
        input: CharacterMotionInput3d,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result<CharacterMotionResult3d> {
        finite(
            dt.is_finite()
                && gravity.is_finite()
                && input.wish_velocity.is_finite()
                && input.root_delta.p.is_finite(),
        )?;
        check((1e-8..=1e3).contains(&dt))?;
        let delta = validate_rotation(input.root_delta.q)?;
        let combined = (input.wish_velocity + input.root_delta.p * (1. / dt)).flush_subnormal();
        finite(
            (combined * dt).length_squared().is_finite()
                && (input.wish_velocity * dt).length_squared().is_finite()
                && (gravity * dt).is_finite(),
        )?;
        self.validate_proxy(query)?;
        if let Some(id) = input.stance
            && id != self.shape_id()
        {
            self.set_shape_with_tolerance(id, self.static_cfg.tolerance, Some(dt), query)?;
        }
        self.sync_from_shared();
        let mut initial = self.state;
        let q = self.rotation;
        let mut applied = Transform3::IDENTITY;
        if delta != Quat::IDENTITY {
            let cfg = initial.tuning(self.static_cfg);
            let shape = &self.profiles[initial.profile.0 as usize].shape;
            let scene = self.query_scratch.bind(
                query,
                shape,
                q,
                cfg.shape_offset,
                self.filter,
                self.back_face_mode,
                cfg.enhanced_internal_edge_removal,
                self.proxy,
                &[],
                self.peer_id,
            );
            let axis = Vec3::new(delta.x, delta.y, delta.z);
            let angular = q.rotate(axis.normalize_or_zero()) * (2. * atan2(axis.length(), delta.w));
            let offset = q.rotate(cfg.shape_offset);
            let hit = query.cast_shape_nonlinear_with_scratch(
                shape,
                BodyPose3d::new(initial.position.shifted(offset), q),
                (q * delta).rotate(cfg.shape_offset) - offset,
                angular,
                scene.solid_filter,
                &mut scene.scratch.casts,
                |h| {
                    scene.overflow_excluded != Some(h.body)
                        && !matches!(
                            h.status,
                            ShapeCastStatus::Separating | ShapeCastStatus::ZeroMotion
                        )
                },
            )?;
            applied.q = Quat::IDENTITY.slerp(delta, hit.map_or(1., |h| h.fraction));
        }
        let mut solve = |velocity, rotation| {
            initial.velocity = velocity;
            self.solve_motion(
                (initial, rotation),
                dt,
                gravity,
                UpdateSettings::default(),
                query,
                &[],
                &mut DefaultContactListener,
            )
        };
        let baseline = if input.root_delta.p != Vec3::ZERO {
            Some(solve(input.wish_velocity, q)?.0.position)
        } else {
            None
        };
        let (state, rotation) = solve(
            combined,
            if applied.q == Quat::IDENTITY {
                q
            } else {
                validate_rotation(q * applied.q)?
            },
        )?;
        if let Some(start) = baseline {
            applied.p = state.position.difference(start).flush_subnormal();
        }
        let residual = Transform3 {
            p: (input.root_delta.p - applied.p).flush_subnormal(),
            q: validate_rotation(applied.q.inv_mul(delta))?,
        };
        finite(applied.p.is_finite() && residual.p.is_finite())?;
        self.commit_motion(state, rotation, query, commands)?;
        Ok(CharacterMotionResult3d {
            applied_delta: applied,
            residual_delta: residual,
            ground_material: self.ground_material(),
            flags: input.flags,
        })
    }
}
