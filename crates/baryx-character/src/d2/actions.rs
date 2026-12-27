#[cfg(feature = "f64-world")]
use super::CharacterVirtual2dF64;
use super::geometry::{
    bottom, head_submerged_2d, shape_center_local_2d, validate_peers_2d, validate_rotation,
};
use super::scene::Scene2d;
#[cfg(feature = "f64-world")]
use super::scene::Scene2dF64;
use super::{
    CharacterCommands2d, CharacterPeer2d, CharacterVirtual2d, LedgeHit2d, SwimmingState2d,
};
use crate::{motion, state::*};
#[cfg(feature = "f64-world")]
use baryx_2d::World2dF64;
use baryx_2d::{
    BuoyancySurface2d, QueryFilter2d, QueryView2d, World2d, geom::submerged_area_relative_2d,
};
use baryx_core::SensorMode;
#[cfg(feature = "f64-world")]
use baryx_foundation::math::DVec2;
use baryx_foundation::{
    error::PhysicsError,
    math::{Rot2, Transform2, Vec2, min_f32},
};

macro_rules! controller2d_actions {
    ($controller:ident, $scene:ident, $world:ty, $point:ty) => {
        impl $controller {
            /// Tries a registered shape, preserving foot height in platformer mode.
            /// Returns whether clearance was sufficient for the swap.
            pub fn set_shape(
                &mut self,
                id: CharacterShapeId,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                self.set_shape_with_tolerance(id, self.static_cfg.tolerance, None, query)
            }

            /// Tries a registered shape allowing up to `max_penetration_depth` overlap and optional `dt`.
            pub fn set_shape_with_tolerance(
                &mut self,
                id: CharacterShapeId,
                max_penetration_depth: f32,
                dt: Option<f32>,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                self.set_shape_with_listener(
                    id,
                    max_penetration_depth,
                    dt,
                    query,
                    &[],
                    &mut DefaultContactListener,
                )
            }
            /// Applies the same peer filtering and contact listener as an extended update.
            pub fn set_shape_with_listener(
                &mut self,
                id: CharacterShapeId,
                max_penetration_depth: f32,
                dt: Option<f32>,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<bool> {
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
                if let Some(dt) = dt {
                    finite(dt.is_finite())?;
                    check((1e-8..=1e3).contains(&dt))?;
                }
                self.sync_from_shared();
                let Some(state) =
                    self.stage_shape(id, max_penetration_depth, dt, query, peers, listener)?
                else {
                    return Ok(false);
                };
                self.scratch.commit_contacts(&mut self.active_contacts);
                self.state = state;
                self.publish_shared();
                Ok(true)
            }

            pub(super) fn stage_shape(
                &mut self,
                id: CharacterShapeId,
                max_penetration_depth: f32,
                dt: Option<f32>,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<Option<Runtime<Vec2, $point>>> {
                let cfg = self.state.tuning(self.static_cfg);
                let shape = &self
                    .profiles
                    .get(id.0 as usize)
                    .ok_or(PhysicsError::InvalidHandle)?
                    .shape;
                let current_shape = &self.profiles[self.state.profile.0 as usize].shape;
                let position = if cfg.up == Vec2::ZERO {
                    self.state.position
                } else {
                    let change = bottom(current_shape, self.rotation, cfg.up)
                        - bottom(shape, self.rotation, cfg.up);
                    self.state.position.shifted(cfg.up * change)
                };
                let mut scene =
                    bind_scene!(self, $scene, query, id, self.rotation, cfg, passages, peers);
                let candidate = Runtime {
                    position,
                    profile: id,
                    proxy_shape_dirty: self.state.proxy_shape_dirty || id != self.state.profile,
                    ..self.state
                };

                motion::swap_shape(
                    cfg,
                    candidate,
                    None,
                    max_penetration_depth,
                    dt,
                    &mut scene,
                    listener,
                    &mut self.scratch,
                )
            }

            /// Tries a registered shape and immediately queues inner-body `Pose` + `SetShape` commands on success.
            pub fn set_shape_with_commands(
                &mut self,
                id: CharacterShapeId,
                max_penetration_depth: f32,
                dt: Option<f32>,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result<bool> {
                self.validate_proxy(query)?;
                self.sync_from_shared();
                let proxy = self.prepare_proxy_sync(query, id)?;
                let swapped =
                    self.set_shape_with_tolerance(id, max_penetration_depth, dt, query)?;
                if swapped {
                    self.emit_proxy_sync(proxy, commands);
                    self.publish_shared();
                }
                Ok(swapped)
            }

            /// Attempts to switch to registered shape `id`, preserving foot height in platformer mode.
            ///
            /// If the centered pose is blocked beyond `max_penetration_depth`, deterministically
            /// searches bounded lateral and vertical clearance offsets within `max_offset` meters
            /// (rejecting offsets that cannot be reached without tunneling through walls) and
            /// commits the nearest collision-free pose. Returns `Ok(Some(applied_offset))` on
            /// success (`Vec2::ZERO` if centered succeeded), or `Ok(None)` without mutating state
            /// when no valid offset exists (such as inside a low tunnel).
            pub fn try_switch_shape_with_offset(
                &mut self,
                id: CharacterShapeId,
                max_offset: f32,
                max_penetration_depth: f32,
                query: &QueryView2d<'_, $world>,
            ) -> Result<Option<Vec2>> {
                finite(max_offset.is_finite() && max_penetration_depth.is_finite())?;
                check(max_offset >= 0.0 && max_penetration_depth >= 0.0)?;
                self.validate_proxy(query)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let target_shape = &self
                    .profiles
                    .get(id.0 as usize)
                    .ok_or(PhysicsError::InvalidHandle)?
                    .shape;
                let current_id = self.state.profile;
                let current_shape = &self.profiles[current_id.0 as usize].shape;
                let foot_delta = if cfg.up == Vec2::ZERO {
                    Vec2::ZERO
                } else {
                    let change = bottom(current_shape, self.rotation, cfg.up)
                        - bottom(target_shape, self.rotation, cfg.up);
                    (cfg.up * change).flush_subnormal()
                };
                let center_shift = self
                    .rotation
                    .rotate(
                        shape_center_local_2d(target_shape) - shape_center_local_2d(current_shape),
                    )
                    .flush_subnormal();
                let orig_pos = self.state.position;
                let base_pos = orig_pos.shifted(foot_delta);
                let mut listener = DefaultContactListener;
                let centered_disp = (foot_delta + center_shift).flush_subnormal();
                let centered_reachable = motion::can_reach_shape_switch(
                    cfg,
                    orig_pos,
                    base_pos,
                    centered_disp,
                    |use_target, start, delta| {
                        let sweep_id = if use_target { id } else { current_id };
                        let mut sweep_scene = bind_scene!(
                            self,
                            $scene,
                            query,
                            sweep_id,
                            self.rotation,
                            cfg,
                            passages,
                            &[]
                        );
                        motion::can_reach_offset(cfg, start, delta, &mut sweep_scene)
                    },
                )?;
                let centered_candidate = Runtime {
                    position: base_pos,
                    profile: id,
                    proxy_shape_dirty: self.state.proxy_shape_dirty || id != current_id,
                    ..self.state
                };
                {
                    let mut scene =
                        bind_scene!(self, $scene, query, id, self.rotation, cfg, passages, &[]);
                    let centered_fit = motion::swap_shape(
                        cfg,
                        centered_candidate,
                        centered_reachable.then_some(&mut self.active_contacts),
                        max_penetration_depth,
                        None,
                        &mut scene,
                        &mut listener,
                        &mut self.scratch,
                    )?;
                    if centered_reachable && let Some(state) = centered_fit {
                        self.state = state;
                        self.publish_shared();
                        return Ok(Some(Vec2::ZERO));
                    }
                }
                if max_offset <= cfg.tolerance * 0.5 {
                    return Ok(None);
                }
                let mut offsets = [Vec2::ZERO; 64];
                let count = motion::generate_clearance_offsets(
                    cfg,
                    self.rotation,
                    max_offset,
                    &self.scratch.reduced,
                    &mut offsets,
                );
                for &offset in &offsets[..count] {
                    let cand_pos = base_pos.shifted(offset);
                    let total_disp = (foot_delta + offset + center_shift).flush_subnormal();
                    let reachable = motion::can_reach_shape_switch(
                        cfg,
                        orig_pos,
                        cand_pos,
                        total_disp,
                        |use_target, start, delta| {
                            let sweep_id = if use_target { id } else { current_id };
                            let mut sweep_scene = bind_scene!(
                                self,
                                $scene,
                                query,
                                sweep_id,
                                self.rotation,
                                cfg,
                                passages,
                                &[]
                            );
                            motion::can_reach_offset(cfg, start, delta, &mut sweep_scene)
                        },
                    )?;
                    if !reachable {
                        continue;
                    }
                    let candidate = Runtime {
                        position: cand_pos,
                        profile: id,
                        proxy_shape_dirty: self.state.proxy_shape_dirty || id != current_id,
                        ..self.state
                    };
                    let mut target_scene =
                        bind_scene!(self, $scene, query, id, self.rotation, cfg, passages, &[]);
                    if let Some(state) = motion::swap_shape(
                        cfg,
                        candidate,
                        Some(&mut self.active_contacts),
                        max_penetration_depth,
                        None,
                        &mut target_scene,
                        &mut listener,
                        &mut self.scratch,
                    )? {
                        self.state = state;
                        self.publish_shared();
                        return Ok(Some(offset));
                    }
                }
                Ok(None)
            }

            /// Deterministic 4-stage ledge / mantle probe: sweeps forward wall, probes downward
            /// past the lip for a walkable top surface, validates overhead ceiling and standing
            /// capsule clearance, and returns exact climbable ledge geometry without mutating state.
            pub fn probe_ledge(
                &mut self,
                forward: Vec2,
                settings: LedgeProbeSettings,
                query: &QueryView2d<'_, $world>,
            ) -> Result<Option<LedgeHit2d<$point>>> {
                self.validate_proxy(query)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    self.rotation,
                    cfg,
                    passages,
                    &[]
                );
                motion::probe_ledge(
                    cfg,
                    self.state,
                    forward,
                    settings,
                    &mut scene,
                    &mut self.scratch,
                )
            }

            /// Samples the character's current submersion fraction, swimming status, head submersion,
            /// and fluid velocity against a [`BuoyancySurface2d`] without modifying velocity.
            pub fn sample_swimming_state(
                &self,
                surface: &BuoyancySurface2d<$point>,
                settings: SwimmingSettings,
            ) -> Result<SwimmingState2d> {
                surface.validate()?;
                let settings = settings.validate()?;
                let (state, rotation) = self.live_state();
                let shape = &self.profiles[state.profile.0 as usize].shape;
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
                let frac = sub.submerged_fraction;
                Ok(SwimmingState {
                    submerged_fraction: frac,
                    is_swimming: frac >= settings.swim_submersion_threshold,
                    head_submerged,
                    fluid_velocity: if frac > 0.0 {
                        surface.fluid_velocity
                    } else {
                        Vec2::ZERO
                    },
                })
            }

            /// Integrates deterministic Archimedes buoyancy acceleration, passive implicit linear +
            /// quadratic water drag, and fluid current drift against a [`BuoyancySurface2d`].
            ///
            /// Call before [`Self::extended_update`] on each fixed tick. Equilibrium depth satisfies
            /// `submerged_fraction == body_density / fluid_density` (where `body_density` defaults to
            /// `mass / active_shape_area`).
            pub fn apply_buoyancy(
                &mut self,
                dt: f32,
                gravity: Vec2,
                surface: &BuoyancySurface2d<$point>,
                settings: SwimmingSettings,
            ) -> Result<SwimmingState2d> {
                finite(dt.is_finite() && gravity.is_finite())?;
                check((1e-8..=1e3).contains(&dt))?;
                surface.validate()?;
                let settings = settings.validate()?;
                self.sync_from_shared();
                let shape = &self.profiles[self.state.profile.0 as usize].shape;
                let rotation = self.rotation;
                let rel_tf = Transform2 {
                    p: rotation.rotate(self.state.params.shape_offset),
                    q: rotation,
                };
                let sub = submerged_area_relative_2d(
                    shape,
                    self.state.position.into(),
                    rel_tf,
                    surface.surface_point.into(),
                    surface.surface_normal,
                )?;
                let head_submerged = head_submerged_2d(
                    shape,
                    self.state.position,
                    rotation,
                    self.state.params.shape_offset,
                    self.state.params.up,
                    surface,
                    settings.head_height_fraction,
                );
                let frac = sub.submerged_fraction;
                let swim_state = SwimmingState {
                    submerged_fraction: frac,
                    is_swimming: frac >= settings.swim_submersion_threshold,
                    head_submerged,
                    fluid_velocity: if frac > 0.0 {
                        surface.fluid_velocity
                    } else {
                        Vec2::ZERO
                    },
                };
                if frac <= 0.0 {
                    return Ok(swim_state);
                }
                let ratio = if let Some(rho_body) = settings.body_density {
                    (f64::from(surface.fluid_density) / f64::from(rho_body)) * f64::from(frac)
                } else if sub.total_area > 0.0 {
                    (sub.submerged_area * f64::from(surface.fluid_density))
                        / f64::from(self.state.params.mass)
                } else {
                    0.0
                };
                let upthrust_scale = (ratio
                    * f64::from(surface.buoyancy_scale)
                    * f64::from(settings.buoyancy_scale)) as f32;
                finite(upthrust_scale.is_finite())?;
                let a_buoy = (-gravity * upthrust_scale).flush_subnormal();
                let carry = self.state.carry();
                let v_world = (self.state.velocity + carry).flush_subnormal();
                let v_rel = (v_world - surface.fluid_velocity).flush_subnormal();
                let k_lin = (settings.linear_drag + surface.linear_drag) * frac;
                let k_quad = settings.quadratic_drag * v_rel.length() * frac;
                let alpha = (k_lin + k_quad) * dt;
                finite(alpha.is_finite())?;
                let v_rel_damped = (v_rel * (1.0 / (1.0 + alpha))).flush_subnormal();
                let v_next_world =
                    (surface.fluid_velocity + v_rel_damped + a_buoy * dt).flush_subnormal();
                let mut relative = (v_next_world - carry).flush_subnormal();
                finite(v_next_world.is_finite() && relative.is_finite())?;
                let up = self.state.params.up;
                if self.state.ground == GroundState::OnGround && up != Vec2::ZERO {
                    let prev_rel_up = self.state.velocity.dot(up);
                    let free_rel_up = (v_next_world + gravity * dt - carry).dot(up);
                    if prev_rel_up <= 1.0e-4 && free_rel_up <= 1.0e-6 {
                        let cap_up = min_f32(prev_rel_up, 0.0);
                        let excess = relative.dot(up) - cap_up;
                        if excess > 0.0 {
                            relative = (relative - up * excess).flush_subnormal();
                        }
                    }
                }
                self.state.velocity = relative;
                self.publish_shared();
                Ok(swim_state)
            }

            /// Clearance-checked rotation update rejecting orientations penetrating beyond `max_penetration_depth`.
            pub fn set_rotation_checked(
                &mut self,
                rotation: Rot2,
                max_penetration_depth: f32,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                let rotation = validate_rotation(rotation)?;
                finite(max_penetration_depth.is_finite())?;
                check(max_penetration_depth >= 0.)?;
                self.validate_proxy(query)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    rotation,
                    cfg,
                    passages,
                    &[]
                );
                let mut listener = DefaultContactListener;
                let Some(state) = motion::swap_shape(
                    cfg,
                    self.state,
                    Some(&mut self.active_contacts),
                    max_penetration_depth,
                    None,
                    &mut scene,
                    &mut listener,
                    &mut self.scratch,
                )?
                else {
                    return Ok(false);
                };
                self.rotation = rotation;
                self.state = state;
                self.publish_shared();
                Ok(true)
            }
        }
    };
}

controller2d_actions!(CharacterVirtual2d, Scene2d, World2d, Vec2);

#[cfg(feature = "f64-world")]
controller2d_actions!(CharacterVirtual2dF64, Scene2dF64, World2dF64, DVec2);
