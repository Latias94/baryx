use super::geometry::{bottom, shape_center_local_2d, validate_peers_2d};
use super::precision::Precision;
use super::scene::{Scene2d, VelView2d};
use super::{CharacterPeer2d, CharacterUpdateSettings2d, CharacterVirtual2d};
use crate::{
    motion::{self, SceneVelocity},
    state::*,
};
use baryx_2d::CommandBuffer2d;
use baryx_2d::geom::Shape2d;
use baryx_2d::{BodyWrite2d, QueryFilter2d, QueryView2d, ShapeDesc2d, World2dCore};
use baryx_core::{SensorMode, solver_sets::BodyType};
use baryx_foundation::{
    error::PhysicsError,
    math::{Rot2, Transform2, Vec2},
};

pub(super) type Proxy2d<T> = Option<ProxySync<T, ShapeDesc2d>>;

impl<'a, P: Precision> motion::CharacterSpace<'a, Vec2, P> for Scene2d<'a, P> {
    type Shape = Shape2d;
    type Effects = Option<Surface>;
    fn finish(&mut self, position: P, dt: f32) -> Result<Self::Effects> {
        self.retained_drop_through(position, dt)
    }
    fn select(&mut self, shape: &'a Shape2d) {
        self.shape = shape;
        self.radius = radius(shape, self.rotation);
    }
    fn bottom(&self, shape: &Shape2d, up: Vec2) -> f32 {
        bottom(shape, self.rotation, up)
    }
    fn center(shape: &Shape2d) -> Vec2 {
        shape_center_local_2d(shape)
    }
}
fn radius(shape: &Shape2d, rotation: Rot2) -> f32 {
    let bounds = shape.compute_aabb(Transform2 {
        p: Vec2::ZERO,
        q: rotation,
    });
    (bounds.max - bounds.min).length() * 0.5
}
#[allow(private_bounds)]
impl<P: Precision> CharacterVirtual2d<P> {
    controller_accessors!(@update
        Vec2, QueryView2d<'_, World2dCore<P>>, CharacterPeer2d, CommandBuffer2d, validate_peers_2d,
        CharacterUpdateSettings2d, VelView2d, super::CharacterMotionInput2d, super::CharacterMotionResult2d;
        /// Refreshes the cached support point velocity plus conveyor tangent speed from this query epoch.
        update_ground_velocity;
        /// Refreshes the cached support velocity matching `step()`'s carrier chord at the character origin
        /// plus conveyor tangent speed.
        update_ground_velocity_for_step;
        /// Applies a foot-preserving stance request, swept rotation and combined
        /// locomotion. A blocked stance leaves the original profile in use.
        update_with_root_motion;
        /// Queues the current inner-body pose (`Pose`) and any pending shape change (`SetShape`)
        /// into [`CommandBuffer2d`](baryx_2d::CommandBuffer2d).
        sync_inner_body;
        /// Re-queries active contacts and ground support at the current pose without moving.
        refresh_contacts;
        /// Re-queries active contacts and ground support with optional peer characters and a contact listener.
        refresh_contacts_with;
        /// Runs recovery, sliding and pushing without stair or floor assists.
        update;
        /// Runs one fixed-duration motion tick and appends ordered pushes and proxy commands.
        extended_update;
        /// Tries an upward, forward and downward sweep from the current pose.
        walk_stairs;
        /// Tries a downward support sweep. Does nothing in top-down mode or during a jump.
        stick_to_floor;
    );

    pub(super) fn motion<'a>(
        &'a mut self,
        query: &'a QueryView2d<'_, World2dCore<P>>,
        peers: &'a [CharacterPeer2d<'a, P>],
        profile: CharacterShapeId,
        rotation: Rot2,
        staged: bool,
    ) -> Result<motion::Motion<'a, Vec2, P, Scene2d<'a, P>>> {
        let cfg = self.state.tuning(self.static_cfg);
        let shape = profile.resolve(&self.profiles)?;
        let filter = self.filter.exclude_bodies(&self.excluded_bodies);
        let passages = if staged {
            self.next_passages.clone_from(&self.passages);
            &mut self.next_passages
        } else {
            &mut self.passages
        };
        let scene = Scene2d {
            query,
            shape,
            rotation,
            start_rotation: rotation,
            shape_offset: cfg.shape_offset,
            filter,
            solid_filter: QueryFilter2d {
                sensor_mode: SensorMode::Exclude,
                ..filter
            },
            back_face_mode: self.back_face_mode,
            follow_platform_rotation: self.follow_platform_rotation,
            enhanced_internal_edge_removal: cfg.enhanced_internal_edge_removal,
            scratch: &mut self.query_scratch,
            surfaces: &self.surfaces,
            ignored: self.ignored_surface,
            passages,
            peers,
            self_peer_id: self.state.peer_id,
            peer_elapsed: 0.,
            peer_duration: 0.,
            margin: cfg.margin(),
            radius: radius(shape, rotation),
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
        query: &'a QueryView2d<'_, World2dCore<P>>,
        peers: &'a [CharacterPeer2d<'a, P>],
    ) -> Result<motion::Motion<'a, Vec2, P, Scene2d<'a, P>>> {
        self.motion(query, peers, self.state.profile, self.rotation, false)
    }
    pub(super) fn validate_proxy(&self, query: &QueryView2d<'_, World2dCore<P>>) -> Result {
        if let Some(body) = self.proxy {
            let kind = query.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
            check(kind == BodyType::Kinematic && query.is_body_enabled(body) == Some(true))?;
        }
        if let Some(shape) = self.proxy_shape
            && query.shape_owner(shape) != self.proxy
        {
            return Err(PhysicsError::InvalidHandle);
        }
        Ok(())
    }

    pub(super) fn prepare_proxy_sync(
        &mut self,
        query: &QueryView2d<'_, World2dCore<P>>,
        profile: CharacterShapeId,
    ) -> Result<Proxy2d<P::Transform>> {
        let Some(body) = self.proxy else {
            return Ok(None);
        };
        let current = query
            .body_transform(body)
            .ok_or(PhysicsError::InvalidHandle)?;
        let mut replacement = None;
        if self.state.proxy_shape_dirty || profile != self.state.profile {
            let shape = profile.resolve(&self.profiles)?;
            let target = if let Some(sid) = self.proxy_shape {
                Some(sid)
            } else {
                let filter = QueryFilter2d {
                    body_types: 1 << (BodyType::Kinematic as u8),
                    sensor_mode: SensorMode::Exclude,
                    ..QueryFilter2d::ALL
                };
                P::overlap(
                    query,
                    shape,
                    current,
                    0.01,
                    filter,
                    None,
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
                super::controller::validate_proxy_shape(query, body, &desc)?;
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
        proxy: Proxy2d<P::Transform>,
        commands: &mut CommandBuffer2d<P>,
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
        let bits = |q: Rot2| [q.cos, q.sin].map(f32::to_bits);
        let (p, q) = P::pose_parts(current);
        if !Position::total_cmp_coords(p, pos).is_eq() || bits(q) != bits(rot) {
            commands.push(
                body,
                if during_step {
                    BodyWrite2d::Target(pos, rot)
                } else {
                    BodyWrite2d::Pose(pos, rot)
                },
            );
        }
        if let Some((sid, desc)) = replacement {
            commands.push(body, BodyWrite2d::SetShape(sid, desc.shape));
        }
        self.state.proxy_shape_dirty = false;
    }

    /// Runs one fixed-duration motion tick with character-vs-character peers and a contact listener.
    #[allow(clippy::too_many_arguments)]
    pub fn extended_update_with(
        &mut self,
        dt: f32,
        gravity: Vec2,
        settings: CharacterUpdateSettings2d,
        query: &QueryView2d<'_, World2dCore<P>>,
        peers: &[CharacterPeer2d<'_, P>],
        listener: &mut impl CharacterContactListener<Vec2, P>,
        commands: &mut CommandBuffer2d<P>,
    ) -> Result {
        finite(dt.is_finite() && gravity.is_finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        self.validate_proxy(query)?;
        validate_peers_2d(peers)?;
        let proxy = self.prepare_proxy_sync(query, self.state.profile)?;
        let state = self.state;
        let solved = self
            .motion(query, peers, state.profile, self.rotation, true)?
            .solve(state, dt, gravity, settings, listener)?;
        self.commit_motion(solved, proxy, commands);
        if self.state.crushed {
            listener.on_crushed();
        }
        Ok(())
    }

    pub(super) fn commit_motion(
        &mut self,
        solved: motion::Solved<Vec2, P, Rot2, Option<Surface>>,
        proxy: Proxy2d<P::Transform>,
        commands: &mut CommandBuffer2d<P>,
    ) {
        self.ignored_surface = solved.publish(
            &mut self.state,
            &mut self.rotation,
            &mut self.scratch,
            &mut self.active_contacts,
        );
        for push in &self.scratch.pushes {
            commands.push(
                push.body,
                BodyWrite2d::ImpulseAtPoint(push.impulse, push.point),
            );
        }
        core::mem::swap(&mut self.passages, &mut self.next_passages);
        self.emit_proxy_sync(proxy, commands, true);
    }
}
