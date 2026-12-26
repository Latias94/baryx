#[cfg(feature = "f64-world")]
use super::CharacterVirtual2dF64;
use super::geometry::{conveyor_velocity_2d, validate_peers_2d};
use super::scene::{Scene2d, VelView2d};
#[cfg(feature = "f64-world")]
use super::scene::{Scene2dF64, VelView2dF64};
use super::{CharacterCommands2d, CharacterPeer2d, CharacterUpdateSettings2d, CharacterVirtual2d};
use crate::{
    motion::{self, StepMotion},
    state::*,
};
use baryx_2d::{QueryFilter2d, QueryView2d, World2d};
use baryx_core::{SensorMode, solver_sets::BodyType};
use baryx_foundation::{
    error::PhysicsError,
    id::{BodyId, ShapeId},
    math::{Rot2, Transform2, Vec2},
};
#[cfg(feature = "f64-world")]
use {
    baryx_2d::World2dF64,
    baryx_foundation::math::{DVec2, WorldTransform2F64},
};

macro_rules! controller2d_update {
    ($controller:ident, $scene:ident, $vel_view:ident, $world:ty, $point:ty, $transform:ident) => {
        impl $controller {
            pub(super) fn validate_proxy(&self, query: &QueryView2d<'_, $world>) -> Result {
                if let Some(body) = self.proxy {
                    let kind = query.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
                    check(
                        kind == BodyType::Kinematic && query.is_body_enabled(body) == Some(true),
                    )?;
                }
                if let Some(shape) = self.proxy_shape
                    && query.shape(shape).is_none()
                {
                    return Err(PhysicsError::InvalidHandle);
                }
                Ok(())
            }

            pub(super) fn proxy_pose_for(
                state: Runtime<Vec2, $point>,
                rotation: Rot2,
            ) -> ($point, Rot2) {
                let pos = if state.params.shape_offset == Vec2::ZERO {
                    state.position
                } else {
                    state
                        .position
                        .shifted(rotation.rotate(state.params.shape_offset))
                };
                (pos, rotation)
            }

            pub(super) fn probe_proxy_shape(
                &mut self,
                query: &QueryView2d<'_, $world>,
                proxy: BodyId,
            ) -> Result<Option<ShapeId>> {
                let Some(tf) = query.body_transform(proxy) else {
                    return Ok(None);
                };
                let filter = QueryFilter2d {
                    body_types: 1 << (BodyType::Kinematic as u8),
                    sensor_mode: SensorMode::Exclude,
                    ..QueryFilter2d::ALL
                };
                let probe_shape = &self.profiles[self.state.profile.0 as usize].shape;
                query.collide_shape(
                    probe_shape,
                    $transform { p: tf.p, q: tf.q },
                    0.01,
                    filter,
                    &mut self.query_scratch.hits,
                )?;
                Ok(self
                    .query_scratch
                    .hits
                    .iter()
                    .find(|hit| hit.body == proxy)
                    .map(|hit| hit.shape))
            }

            pub(super) fn emit_proxy_sync(
                &mut self,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
                sync_shape: bool,
            ) -> Result {
                let Some(proxy) = self.proxy else {
                    return Ok(());
                };
                let (pos, rot) = Self::proxy_pose_for(self.state, self.rotation);
                // Always emit Pose (not Target!) for 2D/3D InnerBody parity (P0-7).
                commands.push_proxy_pose(proxy, pos, rot);
                if sync_shape && self.state.proxy_shape_dirty {
                    let target_shape_id = if let Some(sid) = self.proxy_shape {
                        Some(sid)
                    } else {
                        self.probe_proxy_shape(query, proxy)?
                    };
                    if let Some(sid) = target_shape_id
                        && let Some(mut desc) = query.shape(sid)
                    {
                        desc.shape = self.profiles[self.state.profile.0 as usize].shape.clone();
                        commands.push_proxy_shape(proxy, sid, desc);
                    }
                    self.state.proxy_shape_dirty = false;
                    self.publish_shared();
                }
                Ok(())
            }

            /// Queues the current inner-body pose (`Pose`) and any pending shape change (`SetShape`)
            /// into either [`CharacterCommandBuffer2d`](super::CharacterCommandBuffer2d) or [`CommandBuffer2d`](baryx_2d::CommandBuffer2d) (`P0-7`).
            pub fn sync_inner_body(
                &mut self,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.validate_proxy(query)?;
                self.sync_from_shared();
                self.emit_proxy_sync(query, commands, true)
            }

            /// Refreshes the cached support point velocity plus conveyor tangent speed from this query epoch.
            pub fn update_ground_velocity(&mut self, query: &QueryView2d<'_, $world>) -> Result {
                self.sync_from_shared();
                motion::refresh_velocity(&mut self.state, |contact| {
                    if contact.peer.is_some() {
                        return Ok(Some(contact.velocity));
                    }
                    if query.is_body_enabled(contact.body) == Some(true) {
                        let base = query
                            .velocity_at_point(contact.body, contact.position)
                            .ok_or(PhysicsError::NonFinite)?;
                        let conv = conveyor_velocity_2d(query, contact);
                        Ok(Some((base + conv).flush_subnormal()))
                    } else {
                        Ok(None)
                    }
                })?;
                self.publish_shared();
                Ok(())
            }

            /// Refreshes the cached support velocity matching `step()`'s carrier chord at the character origin
            /// plus conveyor tangent speed (`P1-3`).
            pub fn update_ground_velocity_for_step(
                &mut self,
                query: &QueryView2d<'_, $world>,
                dt: f32,
            ) -> Result {
                finite(dt.is_finite())?;
                check((1e-8..=1e3).contains(&dt))?;
                self.sync_from_shared();
                let position = self.state.position;
                motion::refresh_velocity(&mut self.state, |contact| {
                    if contact.peer.is_some() {
                        return Ok(Some(contact.velocity));
                    }
                    if query.is_body_enabled(contact.body) != Some(true) {
                        return Ok(None);
                    }
                    let conv = conveyor_velocity_2d(query, contact);
                    match query.body_type(contact.body) {
                        Some(BodyType::Kinematic) => {
                            let start = query
                                .body_transform(contact.body)
                                .ok_or(PhysicsError::InvalidHandle)?;
                            let end = query.predicted_step_pose(contact.body, dt)?;
                            let motion = StepMotion::new(start.p, end.p, start.q, end.q);
                            let chord = motion.displacement(position, 1.) * (1. / dt);
                            Ok(Some((chord + conv).flush_subnormal()))
                        }
                        Some(BodyType::Dynamic) => {
                            let view = $vel_view { query, peers: &[] };
                            let base = if let Some(motion) = view.dynamic_motion(contact.body, dt) {
                                motion.displacement(position, 1.) * (1. / dt)
                            } else {
                                query
                                    .velocity_at_point(contact.body, position)
                                    .ok_or(PhysicsError::NonFinite)?
                            };

                            Ok(Some((base + conv).flush_subnormal()))
                        }
                        Some(BodyType::Static) => Ok(Some(conv.flush_subnormal())),
                        None => Ok(None),
                    }
                })?;
                self.publish_shared();
                Ok(())
            }

            /// Re-queries active contacts and ground support at the current pose without moving (`P1-7`).
            pub fn refresh_contacts(&mut self, query: &QueryView2d<'_, $world>) -> Result {
                self.refresh_contacts_with(query, &[], &mut DefaultContactListener)
            }

            /// Re-queries active contacts and ground support with optional peer characters and a contact listener.
            pub fn refresh_contacts_with(
                &mut self,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result {
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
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
                    peers
                );
                motion::refresh_contacts(
                    cfg,
                    &mut self.state,
                    &mut self.active_contacts,
                    &mut scene,
                    listener,
                    &mut self.scratch,
                )?;
                self.publish_shared();
                Ok(())
            }

            /// Runs recovery, sliding and pushing without stair or floor assists.
            pub fn update(
                &mut self,
                dt: f32,
                gravity: Vec2,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.extended_update(
                    dt,
                    gravity,
                    UpdateSettings {
                        walk_stairs: false,
                        stick_to_floor: false,
                    },
                    query,
                    commands,
                )
            }

            /// Runs recovery, sliding and pushing with optional peer characters and a contact listener.
            #[allow(clippy::too_many_arguments)]
            pub fn update_with(
                &mut self,
                dt: f32,
                gravity: Vec2,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.extended_update_with(
                    dt,
                    gravity,
                    UpdateSettings {
                        walk_stairs: false,
                        stick_to_floor: false,
                    },
                    query,
                    peers,
                    listener,
                    commands,
                )
            }

            /// Runs one fixed-duration motion tick and appends ordered pushes and proxy commands.
            pub fn extended_update(
                &mut self,
                dt: f32,
                gravity: Vec2,
                settings: CharacterUpdateSettings2d,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.extended_update_with(
                    dt,
                    gravity,
                    settings,
                    query,
                    &[],
                    &mut DefaultContactListener,
                    commands,
                )
            }

            /// Runs one fixed-duration motion tick with character-vs-character peers and a contact listener.
            #[allow(clippy::too_many_arguments)]
            pub fn extended_update_with(
                &mut self,
                dt: f32,
                gravity: Vec2,
                settings: CharacterUpdateSettings2d,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                finite(dt.is_finite() && gravity.is_finite())?;
                check((1e-8..=1e3).contains(&dt))?;
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                self.next_passages.clone_from(&self.passages);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    self.rotation,
                    cfg,
                    next_passages,
                    peers
                );
                let state = motion::step(
                    cfg,
                    self.state,
                    &mut self.active_contacts,
                    dt,
                    gravity,
                    settings,
                    &mut scene,
                    listener,
                    &mut self.scratch,
                )?;
                let ignored = scene.retained_drop_through(state.position, dt)?;
                self.rotation = scene.rotation;
                for push in &self.scratch.pushes {
                    commands.push_impulse_at_point(push.body, push.impulse, push.point);
                }
                self.state = state;
                self.ignored_surface = ignored;
                core::mem::swap(&mut self.passages, &mut self.next_passages);
                self.emit_proxy_sync(query, commands, true)?;
                self.publish_shared();
                Ok(())
            }

            /// Tries an upward, forward and downward sweep from the current pose.
            pub fn walk_stairs(
                &mut self,
                displacement: Vec2,
                query: &QueryView2d<'_, $world>,
            ) -> Result<bool> {
                self.walk_stairs_with(displacement, query, &[], &mut DefaultContactListener)
            }
            /// Applies the same peer filtering and contact listener as an extended update.
            pub fn walk_stairs_with(
                &mut self,
                displacement: Vec2,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<bool> {
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
                finite(displacement.length_squared().is_finite())?;
                self.sync_from_shared();
                let cfg = self.state.tuning(self.static_cfg);
                if !motion::stair_preconditions(cfg, self.state, displacement) {
                    return Ok(false);
                }
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    self.state.profile,
                    self.rotation,
                    cfg,
                    passages,
                    peers
                );

                let Some((position, contact)) = motion::stairs(
                    cfg,
                    self.state.position,
                    displacement,
                    &mut scene,
                    listener,
                    &mut self.scratch,
                )?
                else {
                    return Ok(false);
                };
                let mut state = self.state;
                state.position = position;
                motion::install_ground(
                    cfg,
                    &mut state,
                    &mut self.active_contacts,
                    contact,
                    &scene,
                    listener,
                )?;
                self.state = state;
                self.publish_shared();
                Ok(true)
            }

            /// Tries a downward support sweep. Does nothing in top-down mode or during a jump.
            pub fn stick_to_floor(&mut self, query: &QueryView2d<'_, $world>) -> Result<bool> {
                self.stick_to_floor_with(query, &[], &mut DefaultContactListener)
            }
            /// Applies the same peer filtering and contact listener as an extended update.
            pub fn stick_to_floor_with(
                &mut self,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<bool> {
                self.validate_proxy(query)?;
                validate_peers_2d(peers)?;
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
                    peers
                );

                let snapped = motion::stick_to_floor(
                    cfg,
                    &mut self.state,
                    &mut self.active_contacts,
                    &mut scene,
                    listener,
                )?;
                if snapped {
                    self.publish_shared();
                }
                Ok(snapped)
            }
        }
    };
}

controller2d_update!(
    CharacterVirtual2d,
    Scene2d,
    VelView2d,
    World2d,
    Vec2,
    Transform2
);

#[cfg(feature = "f64-world")]
controller2d_update!(
    CharacterVirtual2dF64,
    Scene2dF64,
    VelView2dF64,
    World2dF64,
    DVec2,
    WorldTransform2F64
);
