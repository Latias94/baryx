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
use baryx_2d::{QueryFilter2d, QueryView2d, ShapeDesc2d, World2d};
use baryx_core::{SensorMode, solver_sets::BodyType};
use baryx_foundation::{
    error::PhysicsError,
    math::{Rot2, Transform2, Vec2},
};
#[cfg(feature = "f64-world")]
use {
    baryx_2d::World2dF64,
    baryx_foundation::math::{DVec2, WorldTransform2F64},
};

pub(super) type Proxy2d<T> = Option<ProxySync<T, ShapeDesc2d>>;

pub(super) struct SolvedMotion2d<P> {
    pub(super) state: Runtime<Vec2, P>,
    rotation: Rot2,
    ignored: Option<Surface>,
}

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
                if let Some(shape) = self.proxy_shape {
                    super::controller::validate_owner(
                        query,
                        self.proxy.ok_or(PhysicsError::InvalidHandle)?,
                        shape,
                    )?;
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

            pub(super) fn prepare_proxy_sync(
                &mut self,
                query: &QueryView2d<'_, $world>,
                profile: CharacterShapeId,
            ) -> Result<Proxy2d<$transform>> {
                let Some(body) = self.proxy else {
                    return Ok(None);
                };
                let current = query
                    .body_transform(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let mut replacement = None;
                if self.state.proxy_shape_dirty || profile != self.state.profile {
                    let shape = &self
                        .profiles
                        .get(profile.0 as usize)
                        .ok_or(PhysicsError::InvalidHandle)?
                        .shape;
                    let target = if let Some(sid) = self.proxy_shape {
                        Some(sid)
                    } else {
                        let filter = QueryFilter2d {
                            body_types: 1 << (BodyType::Kinematic as u8),
                            sensor_mode: SensorMode::Exclude,
                            ..QueryFilter2d::ALL
                        };
                        query.collide_shape(
                            shape,
                            current,
                            0.01,
                            filter,
                            &mut self.query_scratch.hits,
                        )?;
                        self.query_scratch
                            .hits
                            .iter()
                            .find(|hit| hit.body == body)
                            .map(|hit| hit.shape)
                    };
                    if let Some(sid) = target {
                        let mut desc = query.shape(sid).ok_or(PhysicsError::InvalidHandle)?;
                        desc.shape = shape.clone();
                        super::controller::validate_proxy_shape(query, body, sid, &desc)?;
                        replacement = Some((sid, desc));
                    }
                }
                Ok(Some(ProxySync {
                    body,
                    current,
                    replacement,
                }))
            }

            pub(super) fn emit_proxy_sync(
                &mut self,
                proxy: Proxy2d<$transform>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) {
                let Some(ProxySync {
                    body,
                    current,
                    replacement,
                }) = proxy
                else {
                    return;
                };
                let (pos, rot) = Self::proxy_pose_for(self.state, self.rotation);
                let bits = |q: Rot2| [q.cos, q.sin].map(f32::to_bits);
                if !Position::total_cmp_coords(current.p, pos).is_eq()
                    || bits(current.q) != bits(rot)
                {
                    commands.push_proxy_pose(body, pos, rot);
                }
                if let Some((sid, desc)) = replacement {
                    commands.push_proxy_shape(body, sid, desc);
                }
                self.state.proxy_shape_dirty = false;
            }

            /// Queues the current inner-body pose (`Pose`) and any pending shape change (`SetShape`)
            /// into either [`CharacterCommandBuffer2d`](super::CharacterCommandBuffer2d) or [`CommandBuffer2d`](baryx_2d::CommandBuffer2d).
            pub fn sync_inner_body(
                &mut self,
                query: &QueryView2d<'_, $world>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) -> Result {
                self.validate_proxy(query)?;
                self.sync_from_shared();
                let proxy = self.prepare_proxy_sync(query, self.state.profile)?;
                self.emit_proxy_sync(proxy, commands);
                self.publish_shared();
                Ok(())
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
            /// plus conveyor tangent speed.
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

            /// Re-queries active contacts and ground support at the current pose without moving.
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
                let proxy = self.prepare_proxy_sync(query, self.state.profile)?;
                let solved = self.solve_motion(
                    (self.state, self.rotation),
                    dt,
                    gravity,
                    settings,
                    query,
                    peers,
                    listener,
                )?;
                self.commit_motion(solved, proxy, commands);
                Ok(())
            }

            #[allow(clippy::too_many_arguments)]
            pub(super) fn solve_motion(
                &mut self,
                (state, rotation): (Runtime<Vec2, $point>, Rot2),
                dt: f32,
                gravity: Vec2,
                settings: CharacterUpdateSettings2d,
                query: &QueryView2d<'_, $world>,
                peers: &[CharacterPeer2d<'_, $point>],
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<SolvedMotion2d<$point>> {
                let cfg = state.tuning(self.static_cfg);
                self.next_passages.clone_from(&self.passages);
                let mut scene = bind_scene!(
                    self,
                    $scene,
                    query,
                    state.profile,
                    rotation,
                    cfg,
                    next_passages,
                    peers
                );
                let state = self.scratch.stage_contacts(|pending, scratch| {
                    motion::step(
                        cfg, state, pending, dt, gravity, settings, &mut scene, listener, scratch,
                    )
                })?;
                let ignored = scene.retained_drop_through(state.position, dt)?;
                Ok(SolvedMotion2d {
                    state,
                    rotation: scene.rotation,
                    ignored,
                })
            }

            pub(super) fn commit_motion(
                &mut self,
                solved: SolvedMotion2d<$point>,
                proxy: Proxy2d<$transform>,
                commands: &mut impl CharacterCommands2d<$point>,
            ) {
                self.scratch.commit_contacts(&mut self.active_contacts);
                self.rotation = solved.rotation;
                for push in &self.scratch.pushes {
                    commands.push_impulse_at_point(push.body, push.impulse, push.point);
                }
                self.state = solved.state;
                self.ignored_surface = solved.ignored;
                core::mem::swap(&mut self.passages, &mut self.next_passages);
                self.emit_proxy_sync(proxy, commands);
                self.publish_shared();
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
