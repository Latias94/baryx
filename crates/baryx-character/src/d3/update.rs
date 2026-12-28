use super::geometry::{conveyor_velocity_3d, link_id, validate_peers_3d};
use super::scene::VelView3d;
use super::{CharacterPeer3d, CharacterUpdateSettings3d, CharacterVirtual3d};
use crate::{
    motion::{self, SceneVelocity, StepMotion},
    state::*,
};
use baryx_3d::{
    ArticulationWrite3d, BodyPose3d, BodyType, BodyWrite3d, CommandBuffer3d, PhysicsError, Quat,
    QueryFilter3d, QueryView3d, Shape3d, Vec3, WorldPos3,
};
use baryx_core::SensorMode;

pub(super) type Proxy3d<P> = Option<ProxySync<BodyPose3d<P>, Shape3d>>;

impl<P: WorldPos3> CharacterVirtual3d<P> {
    pub(super) fn validate_proxy(&self, query: &QueryView3d<'_, P>) -> Result {
        if let Some(body) = self.proxy {
            let kind = query.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
            check(kind == BodyType::Kinematic && query.is_body_enabled(body) == Some(true))?;
        }
        if let Some(shape) = self.proxy_shape {
            let body = self.proxy.ok_or(PhysicsError::InvalidHandle)?;
            if query.shape_owner(shape) != Some(body) {
                return Err(PhysicsError::InvalidHandle);
            }
        }
        Ok(())
    }

    pub(super) fn proxy_pose_for(state: Runtime<Vec3, P>, rotation: Quat) -> (P, Quat) {
        let pos = if state.params.shape_offset == Vec3::ZERO {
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
        query: &QueryView3d<'_, P>,
        profile: CharacterShapeId,
    ) -> Result<Proxy3d<P>> {
        let Some(body) = self.proxy else {
            return Ok(None);
        };
        let current = query
            .body_transform(body)
            .ok_or(PhysicsError::InvalidHandle)?;
        let replacement = if self.state.proxy_shape_dirty || profile != self.state.profile {
            let shape = &self
                .profiles
                .get(profile.0 as usize)
                .ok_or(PhysicsError::InvalidHandle)?
                .shape;
            let target = if let Some(sid) = self.proxy_shape {
                if query.shape_owner(sid) != Some(body) {
                    return Err(PhysicsError::InvalidHandle);
                }
                Some(sid)
            } else {
                // Fixture-less proxies are valid.
                let filter = QueryFilter3d {
                    body_types: 1 << (BodyType::Kinematic as u8),
                    sensor_mode: SensorMode::Exclude,
                    ..QueryFilter3d::ALL
                };
                query.collide_shape_with_collector(
                    shape,
                    current,
                    0.01,
                    filter,
                    &mut self.query_scratch.collector,
                    &mut self.query_scratch.hits,
                )?;
                self.query_scratch
                    .hits
                    .iter()
                    .find(|hit| hit.body == body)
                    .map(|hit| hit.shape)
            };
            target.map(|id| (id, shape.clone()))
        } else {
            None
        };
        Ok(Some(ProxySync {
            body,
            current,
            replacement,
        }))
    }

    pub(super) fn emit_proxy_sync(
        &mut self,
        proxy: Proxy3d<P>,
        commands: &mut CommandBuffer3d<P>,
        during_step: bool,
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
        let bits = |q: Quat| [q.x, q.y, q.z, q.w].map(f32::to_bits);
        if !current.p.total_cmp_coords(pos).is_eq() || bits(current.q) != bits(rot) {
            commands.push(
                body,
                if during_step {
                    BodyWrite3d::Target(pos, rot)
                } else {
                    BodyWrite3d::Pose(pos, rot)
                },
            );
        }
        if let Some((sid, shape)) = replacement {
            commands.push(
                body,
                BodyWrite3d::SetShape {
                    shape_id: Some(sid),
                    shape,
                },
            );
        }
        self.state.proxy_shape_dirty = false;
    }

    /// Queues the current pose (`BodyWrite3d::Pose`) and any pending shape change (`BodyWrite3d::SetShape`)
    /// after manual stairs, floor snap, teleport, or shape changes. Without an inner body this is a no-op.
    pub fn sync_inner_body(
        &mut self,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        self.validate_proxy(query)?;
        let proxy = self.prepare_proxy_sync(query, self.state.profile)?;
        self.emit_proxy_sync(proxy, commands, false);
        Ok(())
    }

    /// Refreshes the cached support velocity using the platform's instantaneous velocity plus conveyor tangent speed.
    pub fn update_ground_velocity(&mut self, query: &QueryView3d<'_, P>) -> Result {
        motion::refresh_velocity(&mut self.state, |contact| {
            if contact.peer.is_some() {
                return Ok(Some(contact.velocity));
            }
            if link_id(query, contact.body).is_some() {
                return Ok(VelView3d { query, peers: &[] }.contact_velocity(contact));
            }
            if query.is_body_enabled(contact.body) == Some(true) {
                let base = query.try_velocity_at_point(contact.body, contact.position)?;
                let conv = conveyor_velocity_3d(query, contact);
                Ok(Some((base + conv).flush_subnormal()))
            } else {
                Ok(None)
            }
        })?;
        Ok(())
    }

    /// Refreshes the cached support velocity matching `step()`'s exact carrier chord at the character origin
    /// (for target-driven or rotating platforms) plus conveyor tangent speed.
    pub fn update_ground_velocity_for_step(
        &mut self,
        query: &QueryView3d<'_, P>,
        dt: f32,
    ) -> Result {
        finite(dt.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        let position = self.state.position;
        motion::refresh_velocity(&mut self.state, |contact| {
            if contact.peer.is_some() {
                return Ok(Some(contact.velocity));
            }
            if link_id(query, contact.body).is_some() {
                let view = VelView3d { query, peers: &[] };
                if let Some(motion) = view.dynamic_motion(contact.body, dt) {
                    return Ok(Some(
                        (motion.displacement(position, 1.) * (1. / dt)
                            + conveyor_velocity_3d(query, contact))
                        .flush_subnormal(),
                    ));
                }
                return Ok(view.contact_velocity(contact));
            }
            if query.is_body_enabled(contact.body) != Some(true) {
                return Ok(None);
            }
            let conv = conveyor_velocity_3d(query, contact);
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
                    let view = VelView3d { query, peers: &[] };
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
        Ok(())
    }

    /// Re-queries active contacts and ground support at the current pose without moving.
    /// Call immediately after `set_position` or a teleporting `reconcile_state` to re-ground before `update`.
    pub fn refresh_contacts(&mut self, query: &QueryView3d<'_, P>) -> Result {
        self.refresh_contacts_with(query, &[], &mut DefaultContactListener)
    }

    /// Re-queries active contacts and ground support with optional peer characters and contact listener.
    pub fn refresh_contacts_with(
        &mut self,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result {
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        let cfg = self.state.tuning(self.static_cfg);
        let shape = &self.profiles[self.state.profile.0 as usize].shape;
        let mut scene = self.query_scratch.bind(
            query,
            shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.state.peer_id,
        );
        motion::refresh_contacts(
            cfg,
            &mut self.state,
            &mut self.active_contacts,
            &mut scene,
            listener,
            &mut self.scratch,
        )?;
        Ok(())
    }

    /// Runs recovery, swept sliding, ground selection and pushing without stair or floor assists.
    pub fn update(
        &mut self,
        dt: f32,
        gravity: Vec3,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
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
        gravity: Vec3,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
        commands: &mut CommandBuffer3d<P>,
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

    /// Runs one fixed-duration motion tick and appends ordered `ImpulseAtPoint` pushes and proxy `Target`.
    /// Pass a finite positive duration and external gravity for airborne and steep-slope motion.
    pub fn extended_update(
        &mut self,
        dt: f32,
        gravity: Vec3,
        settings: CharacterUpdateSettings3d,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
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
        gravity: Vec3,
        settings: CharacterUpdateSettings3d,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        finite(dt.is_finite() && gravity.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        let (state, rotation) = self.solve_motion(
            (self.state, self.rotation),
            dt,
            gravity,
            settings,
            query,
            peers,
            listener,
        )?;
        self.commit_motion(state, rotation, query, commands)?;
        if self.state.crushed {
            listener.on_crushed();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_motion(
        &mut self,
        (state, rotation): (Runtime<Vec3, P>, Quat),
        dt: f32,
        gravity: Vec3,
        settings: CharacterUpdateSettings3d,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result<(Runtime<Vec3, P>, Quat)> {
        let cfg = state.tuning(self.static_cfg);
        let shape = &self.profiles[state.profile.0 as usize].shape;
        let mut scene = self.query_scratch.bind(
            query,
            shape,
            rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.state.peer_id,
        );
        self.scratch.reserve_impacts(cfg.sweeps);
        let state = self.scratch.stage_contacts(|pending, scratch| {
            motion::step(
                cfg, state, pending, dt, gravity, settings, &mut scene, listener, scratch,
            )
        })?;
        let rotation = scene.rotation;
        Ok((state, rotation))
    }

    pub(super) fn commit_motion(
        &mut self,
        state: Runtime<Vec3, P>,
        rotation: Quat,
        query: &QueryView3d<'_, P>,
        commands: &mut CommandBuffer3d<P>,
    ) -> Result {
        let proxy = self.prepare_proxy_sync(query, state.profile)?;
        self.scratch.commit_contacts(&mut self.active_contacts);
        for push in &self.scratch.pushes {
            if let Some(link) = link_id(query, push.body) {
                commands.push_articulation(
                    link,
                    ArticulationWrite3d::ImpulseAtPoint {
                        linear: push.impulse,
                        angular: Vec3::ZERO,
                        point: push.point,
                    },
                );
            } else {
                commands.push(
                    push.body,
                    BodyWrite3d::ImpulseAtPoint {
                        impulse: push.impulse,
                        point: push.point,
                    },
                );
            }
        }
        self.rotation = rotation;
        self.state = state;
        self.emit_proxy_sync(proxy, commands, true);
        Ok(())
    }

    /// Tries a swept stair transition from the current pose. Returns false if blocked or climb gain is zero.
    /// After success, call [Self::sync_inner_body] if using a proxy.
    pub fn walk_stairs(&mut self, displacement: Vec3, query: &QueryView3d<'_, P>) -> Result<bool> {
        self.walk_stairs_with(displacement, query, &[], &mut DefaultContactListener)
    }
    /// Applies the same peer filtering and contact listener as an extended update.
    pub fn walk_stairs_with(
        &mut self,
        displacement: Vec3,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result<bool> {
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        finite(displacement.length_squared().is_finite())?;
        let cfg = self.state.tuning(self.static_cfg);
        if !motion::stair_preconditions(cfg, self.state, displacement) {
            return Ok(false);
        }
        let mut scene = self.query_scratch.bind(
            query,
            &self.profiles[self.state.profile.0 as usize].shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.state.peer_id,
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
        Ok(true)
    }

    /// Tries a downward support sweep, preserving world-space velocity and active jumps.
    /// After success, call [Self::sync_inner_body] if using a proxy.
    pub fn stick_to_floor(&mut self, query: &QueryView3d<'_, P>) -> Result<bool> {
        self.stick_to_floor_with(query, &[], &mut DefaultContactListener)
    }
    /// Applies the same peer filtering and contact listener as an extended update.
    pub fn stick_to_floor_with(
        &mut self,
        query: &QueryView3d<'_, P>,
        peers: &[CharacterPeer3d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result<bool> {
        self.validate_proxy(query)?;
        validate_peers_3d(peers)?;
        let cfg = self.state.tuning(self.static_cfg);
        let mut scene = self.query_scratch.bind(
            query,
            &self.profiles[self.state.profile.0 as usize].shape,
            self.rotation,
            cfg.shape_offset,
            self.filter,
            self.back_face_mode,
            cfg.enhanced_internal_edge_removal,
            self.proxy,
            peers,
            self.state.peer_id,
        );

        let snapped = motion::stick_to_floor(
            cfg,
            &mut self.state,
            &mut self.active_contacts,
            &mut scene,
            listener,
        )?;

        Ok(snapped)
    }
}
