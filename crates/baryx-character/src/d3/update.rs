use super::geometry::{bottom, link_id, shape_center_local_3d, validate_peers_3d};
use super::scene::{Scene3d, VelView3d};
use super::{CharacterPeer3d, CharacterUpdateSettings3d, CharacterVirtual3d};
use crate::{
    motion::{self, SceneVelocity},
    state::*,
};
use baryx_3d::{
    ArticulationWrite3d, BodyPose3d, BodyType, BodyWrite3d, CommandBuffer3d, PhysicsError, Quat,
    QueryFilter3d, QueryView3d, Shape3d, Vec3, WorldPos3,
};
use baryx_core::SensorMode;

pub(super) type Proxy3d<P> = Option<ProxySync<BodyPose3d<P>, Shape3d>>;

impl<'a, P: WorldPos3> motion::CharacterSpace<'a, Vec3, P> for Scene3d<'a, P> {
    type Shape = Shape3d;
    type Effects = ();
    fn finish(&mut self, _: P, _: f32) -> Result {
        Ok(())
    }
    fn select(&mut self, shape: &'a Shape3d) {
        self.shape = shape;
    }
    fn bottom(&self, shape: &Shape3d, up: Vec3) -> f32 {
        bottom(shape, self.rotation, up)
    }
    fn center(shape: &Shape3d) -> Vec3 {
        shape_center_local_3d(shape)
    }
}
impl<P: WorldPos3> CharacterVirtual3d<P> {
    controller_accessors!(@update
        Vec3, QueryView3d<'_, P>, CharacterPeer3d, CommandBuffer3d, validate_peers_3d,
        CharacterUpdateSettings3d, VelView3d, super::CharacterMotionInput3d, super::CharacterMotionResult3d;
        /// Refreshes the cached support velocity using the platform's instantaneous velocity plus conveyor tangent speed.
        update_ground_velocity;
        /// Refreshes the cached support velocity matching `step()`'s exact carrier chord at the character origin
        /// (for target-driven or rotating platforms) plus conveyor tangent speed.
        update_ground_velocity_for_step;
        /// Sweeps animation and wish motion together. A dry solve from the same initial
        /// state isolates the animation contribution when a wall clips platform carry
        /// or wish motion. Only the combined solve publishes pushes. A blocked stance
        /// request leaves the current shape in place.
        update_with_root_motion;
        /// Queues the current pose (`BodyWrite3d::Pose`) and any pending shape change (`BodyWrite3d::SetShape`)
        /// after manual stairs, floor snap, teleport, or shape changes. Without an inner body this is a no-op.
        sync_inner_body;
        /// Re-queries active contacts and ground support at the current pose without moving.
        /// Call immediately after `set_position` or a teleporting `reconcile_state` to re-ground before `update`.
        refresh_contacts;
        /// Re-queries active contacts and ground support with optional peer characters and contact listener.
        refresh_contacts_with;
        /// Runs recovery, swept sliding, ground selection and pushing without stair or floor assists.
        update;
        /// Runs one fixed-duration motion tick and appends ordered `ImpulseAtPoint` pushes and proxy `Target`.
        /// Pass a finite positive duration and external gravity for airborne and steep-slope motion.
        extended_update;
        /// Tries a swept stair transition from the current pose. Returns false if blocked or climb gain is zero.
        /// After success, call [Self::sync_inner_body] if using a proxy.
        walk_stairs;
        /// Tries a downward support sweep, preserving world-space velocity and active jumps.
        /// After success, call [Self::sync_inner_body] if using a proxy.
        stick_to_floor;
    );

    pub(super) fn motion<'a>(
        &'a mut self,
        query: &'a QueryView3d<'_, P>,
        peers: &'a [CharacterPeer3d<'a, P>],
        profile: CharacterShapeId,
        rotation: Quat,
    ) -> Result<motion::Motion<'a, Vec3, P, Scene3d<'a, P>>> {
        let cfg = self.state.tuning(self.static_cfg);
        let shape = profile.resolve(&self.profiles)?;
        let mut filter = self.filter.exclude_bodies(&self.excluded_bodies);
        filter.back_face_mode = self.back_face_mode;
        let scene = Scene3d {
            query,
            shape,
            rotation,
            filter,
            shape_offset: cfg.shape_offset,
            solid_filter: QueryFilter3d {
                sensor_mode: SensorMode::Exclude,
                ..filter
            },
            back_face_mode: self.back_face_mode,
            enhanced_internal_edge_removal: cfg.enhanced_internal_edge_removal,
            scratch: &mut self.query_scratch,
            peers,
            self_peer_id: self.state.peer_id,
            peer_elapsed: 0.,
            peer_duration: 0.,
        };
        Ok(motion::Motion {
            cfg,
            state: &mut self.state,
            scene,
            profiles: &self.profiles,
            active: &mut self.active_contacts,
            scratch: &mut self.scratch,
        })
    }
    pub(super) fn current_motion<'a>(
        &'a mut self,
        query: &'a QueryView3d<'_, P>,
        peers: &'a [CharacterPeer3d<'a, P>],
    ) -> Result<motion::Motion<'a, Vec3, P, Scene3d<'a, P>>> {
        self.motion(query, peers, self.state.profile, self.rotation)
    }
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
            let shape = profile.resolve(&self.profiles)?;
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
            if let Some(id) = target {
                let local = query
                    .shape(id)
                    .ok_or(PhysicsError::InvalidHandle)?
                    .local_transform;
                // Keep the translation in world precision until the bounds are rounded.
                let center = current.p.add_f32(current.q.rotate(local.p));
                let bounds =
                    center.conservative_world_aabb(shape.compute_aabb(baryx_3d::Transform3 {
                        p: Vec3::ZERO,
                        q: current.q * local.q,
                    }));
                finite(bounds.min.is_finite() && bounds.max.is_finite())?;
                Some((id, shape.clone()))
            } else {
                None
            }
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
        let rot = self.rotation;
        let pos = motion::shape_position(self.state.position, rot, self.state.params.shape_offset);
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
        let proxy = self.prepare_proxy_sync(query, self.state.profile)?;
        let state = self.state;
        let solved = self
            .motion(query, peers, state.profile, self.rotation)?
            .solve(state, dt, gravity, settings, listener)?;
        self.commit_motion(solved, query, proxy, commands);
        if self.state.crushed {
            listener.on_crushed();
        }
        Ok(())
    }

    pub(super) fn commit_motion(
        &mut self,
        solved: motion::Solved<Vec3, P, Quat>,
        query: &QueryView3d<'_, P>,
        proxy: Proxy3d<P>,
        commands: &mut CommandBuffer3d<P>,
    ) {
        solved.publish(
            &mut self.state,
            &mut self.rotation,
            &mut self.scratch,
            &mut self.active_contacts,
        );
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
        self.emit_proxy_sync(proxy, commands, true);
    }
}
