use super::geometry::{
    QueryScratch2d, bottom, conveyor_velocity_2d, horiz_extent_2d, inflate_shape_2d, lift, mid_up,
    shape_center_local_2d, shape_radius_2d,
};
use super::{CharacterPeer2d, OneWaySurfaces2d};
use crate::{
    motion::{self, ContactKey, Hit, Rotation, Scene, SceneVelocity, StepMotion},
    state::*,
};
use alloc::vec::Vec;
use baryx_2d::{
    BackFaceMode2d, QueryFilter2d, QueryView2d, ShapeCastOptions2d, ShapeCastStatus2d, World2d,
    WorldShapeCastHit2d,
    geom::{
        Circle2d, Shape2d, ShapeCastHit2d, cast_relative_2d, collide_shape_2d, target_surface_2d,
    },
};
use baryx_core::solver_sets::BodyType;
use baryx_foundation::math::DVec2;
use baryx_foundation::{
    error::PhysicsError,
    id::{BodyId, ShapeId},
    math::{Rot2, Transform2, Vec2, abs_f32, atan2},
};
#[cfg(feature = "f64-world")]
use {baryx_2d::World2dF64, baryx_foundation::math::WorldTransform2F64};

macro_rules! bind_scene {
    ($owner:ident, $scene:ident, $query:ident, $id:expr, $rotation:expr, $cfg:expr, $passages:ident, $peers:expr) => {{
        let shape = &$owner
            .profiles
            .get($id.0 as usize)
            .ok_or(PhysicsError::InvalidHandle)?
            .shape;
        let bounds = shape.compute_aabb(Transform2 {
            p: Vec2::ZERO,
            q: $rotation,
        });
        let radius = (bounds.max - bounds.min).length() * 0.5;
        let (effective_filter, overflow_excluded) =
            super::geometry::merge_proxy_filter_2d($owner.filter, $owner.proxy);
        let solid_filter = QueryFilter2d {
            sensor_mode: SensorMode::Exclude,
            ..effective_filter
        };
        $scene {
            query: $query,
            shape,
            rotation: $rotation,
            start_rotation: $rotation,
            shape_offset: $cfg.shape_offset,
            filter: effective_filter,
            solid_filter,
            back_face_mode: $owner.back_face_mode,
            follow_platform_rotation: $owner.follow_platform_rotation,
            enhanced_internal_edge_removal: $cfg.enhanced_internal_edge_removal,
            overflow_excluded,
            scratch: &mut $owner.query_scratch,
            surfaces: &$owner.surfaces,
            ignored: $owner.ignored_surface,
            passages: &mut $owner.$passages,
            peers: $peers,
            self_peer_id: $owner.state.peer_id,
            peer_elapsed: 0.,
            peer_duration: 0.,
            margin: $cfg.margin(),
            radius,
        }
    }};
}

fn peer_sweep_hit<P: Position<Vec2>>(
    h: ShapeCastHit2d,
    shape_pos: P,
    peer: &CharacterPeer2d<'_, P>,
) -> Hit<Vec2, P> {
    Hit {
        fraction: h.fraction,
        status: h.status.into(),
        contact: CharacterContact {
            body: BodyId::NULL,
            shape: ShapeId::NULL,
            peer: Some(peer.id),
            subshape: h.subshape,
            material: 0,
            position: shape_pos.shifted(h.witness_target),
            normal: h.contact_normal,
            surface_normal: h.surface_normal,
            velocity: peer.linear_velocity,
            separation: h.separation,
            is_sensor: false,
            can_push_character: true,
            can_receive_impulses: false,
            had_collision: false,
        },
    }
}

macro_rules! scene2d {
    ($scene:ident, $vel_view:ident, $world:ty, $point:ty, $transform:ident) => {
        pub(super) struct $scene<'a> {
            pub(super) query: &'a QueryView2d<'a, $world>,
            pub(super) shape: &'a Shape2d,
            pub(super) rotation: Rot2,
            pub(super) start_rotation: Rot2,
            pub(super) shape_offset: Vec2,
            pub(super) filter: QueryFilter2d,
            pub(super) solid_filter: QueryFilter2d,
            pub(super) back_face_mode: BackFaceMode2d,
            pub(super) follow_platform_rotation: bool,
            pub(super) enhanced_internal_edge_removal: bool,
            pub(super) overflow_excluded: Option<BodyId>,
            pub(super) scratch: &'a mut QueryScratch2d<$point>,
            pub(super) surfaces: &'a OneWaySurfaces2d,
            pub(super) ignored: Option<Surface>,
            pub(super) passages: &'a mut Vec<Surface>,
            pub(super) peers: &'a [CharacterPeer2d<'a, $point>],
            pub(super) self_peer_id: Option<u64>,
            pub(super) peer_elapsed: f32,
            pub(super) peer_duration: f32,
            pub(super) margin: f32,
            pub(super) radius: f32,
        }

        impl $scene<'_> {
            fn shape_pos(&self, position: $point, rotation: Rot2) -> $point {
                if self.shape_offset == Vec2::ZERO {
                    position
                } else {
                    position.shifted(rotation.rotate(self.shape_offset))
                }
            }

            // The enclosing disk covers the whole arc. Cast in the pivot frame to
            // retain small offsets when the world position is double precision.
            pub(super) fn rotation_fraction(
                &mut self,
                position: $point,
                angle: f32,
                support: Option<(BodyId, Vec2, f32)>,
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result<f32> {
                let arm = self.rotation.rotate(self.shape_offset);
                let bounds = Shape2d::Circle(Circle2d {
                    center: Vec2::ZERO,
                    radius: arm.length()
                        + shape_center_local_2d(self.shape).length()
                        + shape_radius_2d(self.shape),
                });
                self.query.collide_shape(
                    &bounds,
                    $transform {
                        p: position,
                        q: Rot2::IDENTITY,
                    },
                    0.,
                    self.solid_filter,
                    &mut self.scratch.hits,
                )?;
                self.scratch.hits.sort_unstable_by_key(|h| h.shape.raw());
                self.scratch.hits.dedup_by_key(|h| h.shape);
                let view = self.vel_view();
                let mut fraction = 1.;
                let mut consider = |mut hit: Hit<Vec2, $point>| -> Result {
                    if motion::evaluate_sweep_hit(&view, listener, &mut hit, None)?
                        && hit.fraction < fraction
                    {
                        fraction = hit.fraction;
                    }
                    Ok(())
                };
                let sweep = |target: &Shape2d, offset, q| {
                    // cast_relative_2d rotates the local arm by start.q itself.
                    cast_relative_2d(
                        self.shape,
                        Transform2 {
                            p: Vec2::ZERO,
                            q: self.rotation,
                        },
                        self.shape_offset,
                        Vec2::ZERO,
                        angle,
                        target,
                        offset,
                        q,
                        Vec2::ZERO,
                        0.,
                        1.,
                        64,
                    )
                    .filter(|h| {
                        !matches!(
                            h.status,
                            ShapeCastStatus2d::Separating | ShapeCastStatus2d::ZeroMotion
                        )
                    })
                };
                for &candidate in &self.scratch.hits {
                    let desc = self
                        .query
                        .shape(candidate.shape)
                        .ok_or(PhysicsError::InvalidHandle)?;
                    let tf = self
                        .query
                        .body_transform(candidate.body)
                        .ok_or(PhysicsError::InvalidHandle)?;
                    let offset = (DVec2::from(tf.p) - DVec2::from(position))
                        .offset(tf.q.rotate(desc.local_transform.p));
                    let Some(h) = sweep(&desc.shape, offset, tf.q * desc.local_transform.q) else {
                        continue;
                    };
                    if support.is_some_and(|(body, up, slope)| {
                        candidate.body == body && h.surface_normal.dot(up) >= slope
                    }) {
                        continue;
                    }
                    // Retain fixture identity/material, replacing the disk witnesses
                    // with those of the actual rotating shape before one-way checks.
                    let mut hit = candidate;
                    hit.fraction = h.fraction;
                    hit.status = h.status;
                    hit.subshape = h.subshape;
                    hit.witness_query = position.shifted(h.witness_query);
                    hit.witness_target = position.shifted(h.witness_target);
                    hit.contact_normal = h.contact_normal;
                    hit.surface_normal = h.surface_normal;
                    hit.separation = h.separation;
                    hit.back_face = h.back_face;
                    if self.solid(position, self.rotation, &hit, None) {
                        consider(lift(self.query, hit))?;
                    }
                }
                for peer in self.peers {
                    if self.self_peer_id == Some(peer.id) {
                        continue;
                    }
                    let padded =
                        (peer.padding > 0.).then(|| inflate_shape_2d(peer.shape, peer.padding));
                    if let Some(h) = sweep(
                        padded.as_ref().unwrap_or(peer.shape),
                        DVec2::from(peer.position) - DVec2::from(position),
                        peer.rotation,
                    ) {
                        consider(peer_sweep_hit(h, position, peer))?;
                    }
                }
                Ok(fraction)
            }

            fn collect_raw(&mut self, position: $point, rotation: Rot2, margin: f32) -> Result {
                let shape_pos = self.shape_pos(position, rotation);
                self.query.collide_shape(
                    self.shape,
                    $transform {
                        p: shape_pos,
                        q: rotation,
                    },
                    margin,
                    self.solid_filter,
                    &mut self.scratch.hits,
                )
            }

            fn published_pose(
                &self,
                position: $point,
                body: BodyId,
                dt: Option<f32>,
            ) -> Result<($point, Rot2)> {
                if let Some(dt) = dt
                    && let Some(motion) = self.step_motion(body, dt)?
                {
                    Ok((
                        motion.rewind(position, 1.),
                        motion.rotation.inverse().compose(self.rotation),
                    ))
                } else {
                    Ok((position, self.rotation))
                }
            }

            pub(super) fn retained_drop_through(
                &mut self,
                position: $point,
                dt: f32,
            ) -> Result<Option<Surface>> {
                let Some(ignored) = self.ignored else {
                    return Ok(None);
                };
                if self.query.body_transform(ignored.body).is_none() {
                    return Ok(None);
                }
                let (p, q) = self.published_pose(position, ignored.body, Some(dt))?;
                self.collect_raw(p, q, self.margin)?;
                Ok(self
                    .scratch
                    .hits
                    .iter()
                    .any(|hit| hit.shape == ignored.shape && hit.body == ignored.body)
                    .then_some(ignored))
            }

            fn foot(&self, position: $point, rotation: Rot2, witness: $point, normal: Vec2) -> f32 {
                let shape_pos = self.shape_pos(position, rotation);
                shape_pos.difference(witness).dot(normal) + bottom(self.shape, rotation, normal)
            }

            fn solid(
                &self,
                position: $point,
                rotation: Rot2,
                hit: &WorldShapeCastHit2d<$point>,
                sweep: Option<Vec2>,
            ) -> bool {
                let surface = Surface {
                    body: hit.body,
                    shape: hit.shape,
                };
                if self.overflow_excluded == Some(hit.body)
                    || (self.back_face_mode == BackFaceMode2d::IgnoreBackFaces && hit.back_face)
                    || self.ignored == Some(surface)
                    || self.passages.binary_search(&surface).is_ok()
                {
                    return false;
                }
                let Some(rule) = self.surfaces.get(hit.shape) else {
                    return true;
                };
                let Some(body) = self.query.body_transform(hit.body) else {
                    return false;
                };
                let normal = body.q.rotate(rule.normal);
                if hit.surface_normal.dot(normal) <= 0.5
                    || sweep.is_some_and(|delta| delta.dot(normal) >= 0.)
                {
                    return false;
                }
                let foot = self.foot(position, rotation, hit.witness_target, normal);
                foot >= -rule.tolerance
            }

            fn solid_probe(
                &self,
                origin: $point,
                probe_radius: f32,
                hit: &WorldShapeCastHit2d<$point>,
                delta: Vec2,
            ) -> bool {
                let surface = Surface {
                    body: hit.body,
                    shape: hit.shape,
                };
                if self.overflow_excluded == Some(hit.body)
                    || (self.back_face_mode == BackFaceMode2d::IgnoreBackFaces && hit.back_face)
                    || self.ignored == Some(surface)
                    || self.passages.binary_search(&surface).is_ok()
                {
                    return false;
                }
                let Some(rule) = self.surfaces.get(hit.shape) else {
                    return true;
                };
                let Some(body) = self.query.body_transform(hit.body) else {
                    return false;
                };
                let normal = body.q.rotate(rule.normal);
                if hit.surface_normal.dot(normal) <= 0.5 || delta.dot(normal) >= 0. {
                    return false;
                }
                let foot = origin.difference(hit.witness_target).dot(normal) - probe_radius;
                foot >= -rule.tolerance
            }

            fn vel_view(&self) -> $vel_view<'_> {
                $vel_view {
                    query: self.query,
                    peers: self.peers,
                }
            }
        }

        #[derive(Clone, Copy)]
        pub(super) struct $vel_view<'a> {
            pub(super) query: &'a QueryView2d<'a, $world>,
            pub(super) peers: &'a [CharacterPeer2d<'a, $point>],
        }

        impl $vel_view<'_> {
            pub(super) fn dynamic_motion(
                &self,
                body: BodyId,
                dt: f32,
            ) -> Option<StepMotion<Vec2, $point, Rot2>> {
                let (origin, lin, ang) = self.body_motion_state(body, None)?;
                if ang == 0. {
                    return None;
                }
                Some($scene::step_motion_from_velocities(origin, lin, ang, dt))
            }
            fn peer_by_id(&self, id: u64) -> Option<&CharacterPeer2d<'_, $point>> {
                let idx = self.peers.binary_search_by_key(&id, |p| p.id).ok()?;
                self.peers.get(idx)
            }
        }

        impl SceneVelocity<Vec2, $point> for $vel_view<'_> {
            fn predicted_contact_velocity(
                &self,
                contact: CharacterContact<Vec2, $point>,
                dt: f32,
            ) -> Result<Option<Vec2>> {
                if let Some(peer_id) = contact.peer {
                    return Ok(self.peer_by_id(peer_id).map(|p| p.linear_velocity));
                }
                if self.query.is_body_enabled(contact.body) != Some(true) {
                    return Ok(None);
                }
                let conv = conveyor_velocity_2d(self.query, contact);
                match self.query.body_type(contact.body) {
                    Some(BodyType::Static) => Ok(Some(conv)),
                    Some(BodyType::Kinematic) => {
                        let base = self.query.try_predicted_velocity_at_point(
                            contact.body,
                            contact.position,
                            dt,
                        )?;
                        Ok(Some((base + conv).flush_subnormal()))
                    }
                    Some(BodyType::Dynamic) => {
                        let base = self
                            .query
                            .velocity_at_point(contact.body, contact.position)
                            .ok_or(PhysicsError::NonFinite)?;
                        Ok(Some((base + conv).flush_subnormal()))
                    }
                    None => Ok(None),
                }
            }

            fn contact_velocity(&self, contact: CharacterContact<Vec2, $point>) -> Option<Vec2> {
                if let Some(peer_id) = contact.peer {
                    return self.peer_by_id(peer_id).map(|p| p.linear_velocity);
                }
                let base = self
                    .query
                    .velocity_at_point(contact.body, contact.position)?;
                let conv = conveyor_velocity_2d(self.query, contact);
                Some((base + conv).flush_subnormal())
            }

            fn conveyor_velocity(&self, contact: CharacterContact<Vec2, $point>) -> Vec2 {
                conveyor_velocity_2d(self.query, contact)
            }

            fn body_motion_state(
                &self,
                body: BodyId,
                dt: Option<f32>,
            ) -> Option<($point, Vec2, f32)> {
                let tf = self.query.body_transform(body)?;
                let (lin, ang) = match self.query.body_type(body)? {
                    BodyType::Static => (Vec2::ZERO, 0.0),
                    BodyType::Kinematic => {
                        if let Some(dt) = dt {
                            self.query
                                .try_predicted_step_velocity(body, dt)
                                .ok()
                                .or_else(|| self.query.body_velocity(body))?
                        } else {
                            self.query.body_velocity(body)?
                        }
                    }
                    BodyType::Dynamic => self.query.body_velocity(body)?,
                };
                let mut origin = tf.p;
                if self.query.body_type(body) == Some(BodyType::Dynamic) && ang.abs() > 1e-8 {
                    // At the body origin v - v_com = omega x (origin - com). The component
                    // parallel to omega cancels in both the chord and the point velocity.
                    let dv = self.query.velocity_at_point(body, tf.p)? - lin;
                    origin = tf.p.shifted(Vec2::new(-dv.y, dv.x) * (1. / ang));
                }
                Some((origin, lin, ang))
            }

            fn adjusted_origin(&self, body: BodyId, origin: $point) -> $point {
                // A listener can supply a different rotation axis, including on a stationary
                // body. The public query view exposes inverse effective mass, whose sum over
                // orthogonal directions is a quadratic centered on the world COM. Recover
                // its minimum from symmetric samples only when the angular hook changes it.
                if self.query.body_type(body) != Some(BodyType::Dynamic) {
                    return origin;
                }
                let estimate = (|| {
                    let component = |axis: Vec2, normal: Vec2| -> Option<f32> {
                        let m = |delta| {
                            self.query
                                .inverse_mass_at_point(body, origin.shifted(delta), normal)
                        };
                        let plus = m(axis)?;
                        let minus = m(-axis)?;
                        let curvature = plus + minus - 2. * m(Vec2::ZERO)?;
                        (curvature > 0.).then(|| 0.5 * (minus - plus) / curvature)
                    };
                    Some(Vec2::new(
                        component(Vec2::X, Vec2::Y)?,
                        component(Vec2::Y, Vec2::X)?,
                    ))
                })();
                estimate
                    .filter(|delta| delta.is_finite())
                    .map_or(origin, |delta| origin.shifted(delta))
            }
            fn point_velocity_from_body(
                origin: $point,
                point: $point,
                linear: Vec2,
                angular: f32,
            ) -> Vec2 {
                let arm = point.difference(origin);
                (linear + Vec2::new(-arm.y, arm.x) * angular).flush_subnormal()
            }
        }

        impl SceneVelocity<Vec2, $point> for $scene<'_> {
            fn predicted_contact_velocity(
                &self,
                contact: CharacterContact<Vec2, $point>,
                dt: f32,
            ) -> Result<Option<Vec2>> {
                self.vel_view().predicted_contact_velocity(contact, dt)
            }

            fn contact_velocity(&self, contact: CharacterContact<Vec2, $point>) -> Option<Vec2> {
                self.vel_view().contact_velocity(contact)
            }

            fn conveyor_velocity(&self, contact: CharacterContact<Vec2, $point>) -> Vec2 {
                self.vel_view().conveyor_velocity(contact)
            }

            fn body_motion_state(
                &self,
                body: BodyId,
                dt: Option<f32>,
            ) -> Option<($point, Vec2, f32)> {
                self.vel_view().body_motion_state(body, dt)
            }

            fn adjusted_origin(&self, body: BodyId, origin: $point) -> $point {
                self.vel_view().adjusted_origin(body, origin)
            }
            fn point_velocity_from_body(
                origin: $point,
                point: $point,
                linear: Vec2,
                angular: f32,
            ) -> Vec2 {
                $vel_view::point_velocity_from_body(origin, point, linear, angular)
            }
        }

        impl Scene<Vec2, $point> for $scene<'_> {
            type Rotation = Rot2;

            fn rotation(&self) -> Rot2 {
                self.rotation
            }

            fn set_peer_interval(&mut self, elapsed: f32, remaining: f32) {
                self.peer_elapsed = elapsed;
                self.peer_duration = remaining;
            }
            fn peer_duration(&self) -> f32 {
                if self.peers.is_empty() {
                    0.
                } else {
                    self.peer_duration
                }
            }
            fn foot_offset(&self, up: Vec2) -> f32 {
                bottom(self.shape, self.rotation, up)
                    + self.rotation.rotate(self.shape_offset).dot(up)
            }

            fn shape_mid_up(&self, up: Vec2) -> f32 {
                mid_up(self.shape, self.rotation, up)
            }

            fn shape_radius(&self) -> f32 {
                shape_radius_2d(self.shape)
            }

            fn shape_center(&self) -> Vec2 {
                self.rotation
                    .rotate(self.shape_offset + shape_center_local_2d(self.shape))
                    .flush_subnormal()
            }

            fn dynamic_candidates(
                &mut self,
                position: $point,
                margin: f32,
                out: &mut Vec<Hit<Vec2, $point>>,
            ) -> Result {
                out.clear();
                let dyn_bit = 1u8 << (BodyType::Dynamic as u8);
                let body_types = self.solid_filter.body_types & dyn_bit;
                if body_types == 0 {
                    return Ok(());
                }
                let dyn_filter = QueryFilter2d {
                    body_types,
                    ..self.solid_filter
                };
                let shape_pos = self.shape_pos(position, self.rotation);
                self.query.collide_shape(
                    self.shape,
                    $transform {
                        p: shape_pos,
                        q: self.rotation,
                    },
                    margin,
                    dyn_filter,
                    &mut self.scratch.hits,
                )?;
                for &hit in &self.scratch.hits {
                    if self.overflow_excluded == Some(hit.body) {
                        continue;
                    }
                    if self.solid(position, self.rotation, &hit, None) {
                        out.push(lift(self.query, hit));
                    }
                }
                Ok(())
            }

            fn contacts_at(
                &mut self,
                position: $point,
                rotation: Rot2,
                margin: f32,
                _movement_hint: Option<Vec2>,
                out: &mut Vec<Hit<Vec2, $point>>,
            ) -> Result {
                let shape_pos = self.shape_pos(position, rotation);
                self.query.collide_shape_with_collector(
                    self.shape,
                    $transform {
                        p: shape_pos,
                        q: rotation,
                    },
                    margin,
                    self.filter,
                    &mut self.scratch.edges,
                    self.radius,
                    &mut self.scratch.hits,
                )?;
                out.clear();
                for &hit in &self.scratch.hits {
                    if self.overflow_excluded == Some(hit.body) {
                        continue;
                    }
                    let lifted = lift(self.query, hit);
                    if lifted.contact.is_sensor {
                        out.push(lifted);
                    } else if self.solid(position, rotation, &hit, None) {
                        out.push(lifted);
                    }
                }

                // Pure read-only peer character-vs-character contacts with combined padding (P0-7).
                if self.peers.is_empty() {
                    return Ok(());
                }
                let simd_mode = self.query.config().simd_mode;
                let ta = Transform2 {
                    p: Vec2::ZERO,
                    q: rotation,
                };
                let bounds = self.shape.compute_aabb(ta);
                for peer in self.peers {
                    if self.self_peer_id == Some(peer.id) {
                        continue;
                    }
                    let rel_p = peer.position.difference(shape_pos)
                        + peer.linear_velocity * self.peer_elapsed;
                    if !rel_p.is_finite() {
                        continue;
                    }
                    let tb = Transform2 {
                        p: rel_p,
                        q: peer.rotation,
                    };
                    let pad = Vec2::splat(margin + peer.padding);
                    let mut padded = bounds;
                    padded.min -= pad;
                    padded.max += pad;
                    if !padded.intersects(peer.shape.compute_aabb(tb)) {
                        continue;
                    }

                    let m = collide_shape_2d(
                        self.shape,
                        ta,
                        peer.shape,
                        tb,
                        margin + peer.padding,
                        simd_mode,
                    );
                    for i in 0..m.points().len() {
                        if let Some(h) = ShapeCastHit2d::from_manifold(&m, i, ta, tb, 0) {
                            let (sn, _) = target_surface_2d(peer.shape, tb, h.contact_normal);
                            out.push(Hit {
                                fraction: 0.,
                                status: h.status.into(),
                                contact: CharacterContact {
                                    body: BodyId::NULL,
                                    shape: ShapeId::NULL,
                                    peer: Some(peer.id),
                                    subshape: 0,
                                    material: 0,
                                    position: shape_pos.shifted(h.witness_target),
                                    normal: h.contact_normal,
                                    surface_normal: sn,
                                    velocity: peer.linear_velocity,
                                    separation: h.separation - peer.padding,
                                    is_sensor: false,
                                    can_push_character: true,
                                    can_receive_impulses: false,
                                    had_collision: false,
                                },
                            });
                        }
                    }
                }
                Ok(())
            }

            fn cast(
                &mut self,
                position: $point,
                rotation: Rot2,
                delta: Vec2,
                extra_radius: f32,
                support: Option<CharacterContact<Vec2, $point>>,
                dt: Option<f32>,
                listener: &mut impl CharacterContactListener<Vec2, $point>,
                mut accept: impl FnMut(Hit<Vec2, $point>) -> bool,
            ) -> Result<Option<Hit<Vec2, $point>>> {
                let shape_pos = self.shape_pos(position, rotation);
                let vel_view = $vel_view {
                    query: self.query,
                    peers: self.peers,
                };
                let options = ShapeCastOptions2d {
                    extra_convex_radius: extra_radius,
                    back_face_mode: self.back_face_mode,
                    weld_internal_edges: true,
                };
                let mut callback_err: Option<PhysicsError> = None;
                let mut best_world_eval: Option<(f32, ContactKey, Vec2, bool, bool)> = None;
                let raw_world = self.query.cast_shape_with_options(
                    self.shape,
                    $transform {
                        p: shape_pos,
                        q: rotation,
                    },
                    delta,
                    self.solid_filter,
                    options,
                    |hit| {
                        if callback_err.is_some()
                            || !self.solid(position, rotation, hit, Some(delta))
                        {
                            return false;
                        }
                        let mut lifted = lift(self.query, *hit);
                        if support.is_some_and(|s| self.grazes_support(lifted, s, delta))
                            || !accept(lifted)
                        {
                            return false;
                        }
                        match motion::evaluate_sweep_hit(&vel_view, listener, &mut lifted, dt) {
                            Ok(true) => {
                                if best_world_eval
                                    .is_none_or(|(f, _, _, _, _)| lifted.fraction <= f)
                                {
                                    best_world_eval = Some((
                                        lifted.fraction,
                                        lifted.key(),
                                        lifted.contact.velocity,
                                        lifted.contact.can_push_character,
                                        lifted.contact.can_receive_impulses,
                                    ));
                                }
                                true
                            }
                            Ok(false) => false,
                            Err(e) => {
                                callback_err = Some(e);
                                false
                            }
                        }
                    },
                )?;
                if let Some(err) = callback_err {
                    return Err(err);
                }
                let mut best = match raw_world {
                    Some(h) => {
                        let mut winner = lift(self.query, h);
                        if let Some((f, k, v, cp, cr)) = best_world_eval
                            && winner.key() == k
                            && winner.fraction.to_bits() == f.to_bits()
                        {
                            winner.contact.velocity = v;
                            winner.contact.can_push_character = cp;
                            winner.contact.can_receive_impulses = cr;
                            Some(winner)
                        } else if motion::evaluate_sweep_hit(&vel_view, listener, &mut winner, dt)?
                        {
                            Some(winner)
                        } else {
                            None
                        }
                    }
                    None => None,
                };

                // Pure read-only peer sweeps with combined padding (P0-7).
                if !self.peers.is_empty() {
                    let ta = Transform2 {
                        p: Vec2::ZERO,
                        q: rotation,
                    };
                    let bounds = self.shape.compute_aabb(ta);
                    for peer in self.peers {
                        if self.self_peer_id == Some(peer.id) {
                            continue;
                        }

                        // Sweep in the translating peer frame, then move the witness back to world space.
                        let advance = peer.linear_velocity * self.peer_elapsed;
                        let travel = peer.linear_velocity * self.peer_duration;
                        let relative = delta - travel;
                        let pad = Vec2::splat(extra_radius + peer.padding);
                        let mut swept = bounds;
                        swept.min += relative.min(Vec2::ZERO) - pad;
                        swept.max += relative.max(Vec2::ZERO) + pad;
                        let target = Transform2 {
                            p: peer.position.difference(shape_pos) + advance,
                            q: peer.rotation,
                        };
                        if !swept.intersects(peer.shape.compute_aabb(target)) {
                            continue;
                        }
                        let offset =
                            (DVec2::from(peer.position) - DVec2::from(shape_pos)).offset(advance);
                        if !offset.is_finite() {
                            continue;
                        }
                        let inflated_storage;
                        let query_shape = if extra_radius + peer.padding > 0. {
                            inflated_storage =
                                inflate_shape_2d(self.shape, extra_radius + peer.padding);
                            &inflated_storage
                        } else {
                            self.shape
                        };
                        if let Some(h) = cast_relative_2d(
                            query_shape,
                            ta,
                            Vec2::ZERO,
                            relative,
                            0.,
                            peer.shape,
                            offset,
                            peer.rotation,
                            Vec2::ZERO,
                            0.,
                            1.,
                            64,
                        ) {
                            let mut candidate =
                                peer_sweep_hit(h, shape_pos.shifted(travel * h.fraction), peer);
                            if accept(candidate)
                                && motion::evaluate_sweep_hit(
                                    &vel_view,
                                    listener,
                                    &mut candidate,
                                    dt,
                                )?
                                && best.is_none_or(|old| {
                                    candidate
                                        .fraction
                                        .total_cmp(&old.fraction)
                                        .then(candidate.contact.peer.cmp(&old.contact.peer))
                                        .is_lt()
                                })
                            {
                                best = Some(candidate);
                            }
                        }
                    }
                }
                Ok(best)
            }

            fn step_motion(
                &self,
                body: BodyId,
                dt: f32,
            ) -> Result<Option<StepMotion<Vec2, $point, Rot2>>> {
                if self.query.is_body_enabled(body) != Some(true) {
                    return Ok(None);
                }
                match self.query.body_type(body) {
                    Some(BodyType::Dynamic) => return Ok(self.vel_view().dynamic_motion(body, dt)),
                    Some(BodyType::Kinematic) => {}
                    _ => return Ok(None),
                }

                let start = self
                    .query
                    .body_transform(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let end = self.query.predicted_step_pose(body, dt)?;
                Ok(Some(StepMotion::new(start.p, end.p, start.q, end.q)))
            }

            fn follow_rotation(
                &mut self,
                cfg: Tuning<Vec2>,
                position: $point,
                body: BodyId,
                rotation: Rot2,
                listener: &mut impl CharacterContactListener<Vec2, $point>,
            ) -> Result {
                // Keep 2D platformer capsules upright unless explicitly opted in (P1-5).
                if cfg.up != Vec2::ZERO && !self.follow_platform_rotation {
                    return Ok(());
                }
                let angle = atan2(rotation.sin, rotation.cos);
                if angle != 0. {
                    let fraction = self.rotation_fraction(
                        position,
                        angle,
                        Some((body, cfg.up, cfg.slope_cos)),
                        listener,
                    )?;
                    let applied = if fraction == 1. {
                        rotation
                    } else {
                        Rot2::from_radians(angle * fraction)
                    };
                    self.rotation = applied.compose(self.rotation);
                }
                Ok(())
            }

            fn track_passages(
                &mut self,
                position: $point,
                travel: Option<($point, f32)>,
            ) -> Result {
                if self.surfaces.entries.is_empty() {
                    return Ok(());
                }
                self.collect_raw(position, self.rotation, self.margin)?;
                if travel.is_none() {
                    self.passages
                        .retain(|surface| self.query.body_transform(surface.body).is_some());
                    self.scratch.candidates.clear();
                    self.scratch
                        .candidates
                        .extend(self.passages.iter().copied());
                }
                let ignored = self.ignored;
                self.scratch
                    .candidates
                    .extend(self.scratch.hits.iter().filter_map(|hit| {
                        let surface = Surface {
                            body: hit.body,
                            shape: hit.shape,
                        };
                        (self.overflow_excluded != Some(hit.body)
                            && ignored != Some(surface)
                            && self.surfaces.get(hit.shape).is_some())
                        .then_some(surface)
                    }));
                self.scratch.candidates.sort_unstable();
                self.scratch.candidates.dedup();
                for i in 0..self.scratch.candidates.len() {
                    let surface = self.scratch.candidates[i];
                    let Some(rule) = self.surfaces.get(surface.shape) else {
                        continue;
                    };
                    let Some(body) = self.query.body_transform(surface.body) else {
                        continue;
                    };
                    let (p, q) =
                        self.published_pose(position, surface.body, travel.map(|(_, dt)| dt))?;
                    self.collect_raw(p, q, 0.)?;
                    let normal = body.q.rotate(rule.normal);
                    let mut overlapping = false;
                    let mut blocking_side = false;
                    for hit in self
                        .scratch
                        .hits
                        .iter()
                        .filter(|hit| hit.shape == surface.shape && hit.body == surface.body)
                    {
                        overlapping = true;
                        let foot = self.foot(p, q, hit.witness_target, normal);
                        let before = travel.map_or(foot, |(start, _)| {
                            self.foot(start, self.start_rotation, hit.witness_target, normal)
                        });
                        blocking_side |= hit.surface_normal.dot(normal) > 0.5
                            && before >= -rule.tolerance
                            && !(before < 0. && foot > before);
                    }
                    match self.passages.binary_search(&surface) {
                        Ok(index) if !overlapping => {
                            self.passages.remove(index);
                        }
                        Err(index) if overlapping && !blocking_side => {
                            self.passages.insert(index, surface)
                        }
                        _ => {}
                    }
                }
                Ok(())
            }

            fn body_type(&self, body: BodyId) -> Option<BodyType> {
                self.query.body_type(body)
            }

            fn is_body_awake(&self, body: BodyId) -> Option<bool> {
                self.query.is_body_awake(body)
            }

            fn inverse_mass(
                &mut self,
                body: BodyId,
                point: $point,
                direction: Vec2,
            ) -> Option<f32> {
                self.query.inverse_mass_at_point(body, point, direction)
            }

            fn step_motion_from_velocities(
                origin: $point,
                linear: Vec2,
                angular: f32,
                dt: f32,
            ) -> StepMotion<Vec2, $point, Rot2> {
                let end_p = origin.shifted(linear * dt);
                let end_q = Rot2::from_radians(angular * dt);
                StepMotion::new(origin, end_p, Rot2::IDENTITY, end_q)
            }

            fn directional_extent(&self, dir: Vec2) -> f32 {
                let d = self.rotation.inv_rotate(dir).unit();
                match self.shape.primitive() {
                    Shape2d::Circle(c) => c.radius,
                    Shape2d::Box(b) => {
                        abs_f32(d.x) * b.half_extents.x + abs_f32(d.y) * b.half_extents.y
                    }
                    Shape2d::Capsule(c) => abs_f32((c.b - c.a).dot(d)) * 0.5 + c.radius,
                    Shape2d::Polygon(poly) => {
                        let support = |n: Vec2| {
                            poly.vertices()
                                .iter()
                                .map(|p| p.dot(n))
                                .fold(f32::MIN, baryx_foundation::math::max_f32)
                        };
                        (support(d) + support(-d)) * 0.5 + poly.radius
                    }
                    _ => {
                        -(bottom(self.shape, self.rotation, dir)
                            + bottom(self.shape, self.rotation, -dir))
                            * 0.5
                    }
                }
            }
            fn shape_horiz_extent(&self, up: Vec2) -> f32 {
                horiz_extent_2d(self.shape, self.rotation, up)
            }

            fn probe_sphere(
                &mut self,
                origin: $point,
                delta: Vec2,
            ) -> Result<Option<Hit<Vec2, $point>>> {
                const PROBE_RADIUS: f32 = 0.01;
                let probe = Shape2d::Circle(Circle2d {
                    center: Vec2::ZERO,
                    radius: PROBE_RADIUS,
                });
                let options = ShapeCastOptions2d {
                    extra_convex_radius: 0.0,
                    back_face_mode: self.back_face_mode,
                    weld_internal_edges: true,
                };
                let hit = self.query.cast_shape_with_options(
                    &probe,
                    $transform {
                        p: origin,
                        q: Rot2::IDENTITY,
                    },
                    delta,
                    self.solid_filter,
                    options,
                    |h| self.solid_probe(origin, PROBE_RADIUS, h, delta),
                )?;
                Ok(hit.map(|h| lift(self.query, h)))
            }

            fn grazes_support(
                &self,
                hit: Hit<Vec2, $point>,
                support: CharacterContact<Vec2, $point>,
                displacement: Vec2,
            ) -> bool {
                let contact = hit.contact;
                if contact.peer.is_some() || support.peer.is_some() {
                    return false;
                }
                let n = support.surface_normal;
                let cos = n.dot(contact.normal);
                let height = abs_f32(contact.position.difference(support.position).dot(n));
                let aligned = n.dot(contact.surface_normal);
                let tangent = displacement.dot(n);
                let length = displacement.length();
                let enhanced = self.enhanced_internal_edge_removal
                    && aligned >= 0.999
                    && cos > 0.7
                    && cos < 0.99999
                    && height <= 2e-3
                    && tangent >= -1e-4 * length;
                let seam = || {
                    contact.material == support.material
                        && aligned >= 0.99999
                        && n.dot(support.normal) >= 0.99999
                        && (0.999..0.99999).contains(&cos)
                        && height <= 1e-4
                        && tangent >= -1e-5 * length
                        && self.query.shape(contact.shape).is_some_and(|target| {
                            target.shape.is_surface()
                                && self.query.shape(support.shape).is_some_and(|floor| {
                                    floor.filter.memberships == target.filter.memberships
                                })
                        })
                };
                (enhanced || seam())
                    && (contact.body == support.body
                        || (support.velocity == Vec2::ZERO
                            && self.query.velocity_at_point(contact.body, contact.position)
                                == Some(Vec2::ZERO)))
            }
        }
    };
}

scene2d!(Scene2d, VelView2d, World2d, Vec2, Transform2);

#[cfg(feature = "f64-world")]
scene2d!(
    Scene2dF64,
    VelView2dF64,
    World2dF64,
    DVec2,
    WorldTransform2F64
);
