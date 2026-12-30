use super::geometry::{
    QueryScratch2d, bottom, conveyor_velocity_2d, horiz_extent_2d, inflate_shape_2d, lift, mid_up,
    shape_center_local_2d, shape_radius_2d,
};
use super::{CharacterPeer2d, OneWaySurfaces2d};
use crate::{
    motion::{self, Hit, Rotation, Scene, SceneVelocity, StepMotion},
    state::*,
};
use alloc::vec::Vec;
use baryx_2d::WorldPos2;
use baryx_2d::{
    BackFaceMode2d, QueryFilter2d, QueryView2d, ShapeCastOptions2d, ShapeCastStatus2d, World2dCore,
    WorldShapeCastHit2d,
    geom::{
        Circle2d, Shape2d, ShapeCastHit2d, cast_relative_2d, collide_shape_2d, target_surface_2d,
    },
};
use baryx_core::solver_sets::BodyType;

use baryx_foundation::{
    error::PhysicsError,
    id::{BodyId, ShapeId},
    math::{Rot2, Transform2, Vec2, abs_f32, atan2},
};

fn peer_sweep_hit<P: WorldPos2>(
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

pub(super) struct Scene2d<'a, P: WorldPos2> {
    pub(super) query: &'a QueryView2d<'a, World2dCore<P>>,
    pub(super) shape: &'a Shape2d,
    pub(super) rotation: Rot2,
    pub(super) start_rotation: Rot2,
    pub(super) shape_offset: Vec2,
    pub(super) filter: QueryFilter2d<'a>,
    pub(super) solid_filter: QueryFilter2d<'a>,
    pub(super) back_face_mode: BackFaceMode2d,
    pub(super) follow_platform_rotation: bool,
    pub(super) enhanced_internal_edge_removal: bool,
    pub(super) scratch: &'a mut QueryScratch2d<P>,
    pub(super) surfaces: &'a OneWaySurfaces2d,
    pub(super) ignored: Option<Surface>,
    pub(super) passages: &'a mut Vec<Surface>,
    pub(super) peers: &'a [CharacterPeer2d<'a, P>],
    pub(super) self_peer_id: Option<u64>,
    pub(super) peer_elapsed: f32,
    pub(super) peer_duration: f32,
    pub(super) margin: f32,
    pub(super) radius: f32,
}

impl<P: WorldPos2> Scene2d<'_, P> {
    fn shape_pos(&self, position: P, rotation: Rot2) -> P {
        motion::shape_position(position, rotation, self.shape_offset)
    }

    // The enclosing disk covers the whole arc. Cast in the pivot frame to
    // retain small offsets when the world position is double precision.
    pub(super) fn rotation_fraction(
        &mut self,
        position: P,
        angle: f32,
        support: Option<(BodyId, Vec2, f32)>,
        listener: &mut impl CharacterContactListener<Vec2, P>,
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
            P::pose_from_parts(position, Rot2::IDENTITY),
            0.,
            self.solid_filter,
            &mut self.scratch.hits,
        )?;
        self.scratch.hits.sort_unstable_by_key(|h| h.shape.raw());
        self.scratch.hits.dedup_by_key(|h| h.shape);
        let view = self.vel_view();
        let mut fraction = 1.;
        let mut consider = |mut hit: Hit<Vec2, P>| -> Result {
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
            let (p, q) = P::pose_parts(tf);
            let offset =
                (p.to_dvec2() - position.to_dvec2()).offset(q.rotate(desc.local_transform.p));
            let Some(h) = sweep(&desc.shape, offset, q * desc.local_transform.q) else {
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
            let padded = (peer.padding > 0.).then(|| inflate_shape_2d(peer.shape, peer.padding));
            if let Some(h) = sweep(
                padded.as_ref().unwrap_or(peer.shape),
                peer.position.to_dvec2() - position.to_dvec2(),
                peer.rotation,
            ) {
                consider(peer_sweep_hit(h, position, peer))?;
            }
        }
        Ok(fraction)
    }

    fn collect_raw(&mut self, position: P, rotation: Rot2, margin: f32) -> Result {
        let shape_pos = self.shape_pos(position, rotation);
        self.query.collide_shape(
            self.shape,
            P::pose_from_parts(shape_pos, rotation),
            margin,
            self.solid_filter,
            &mut self.scratch.hits,
        )
    }

    fn published_pose(&self, position: P, body: BodyId, dt: Option<f32>) -> Result<(P, Rot2)> {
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
        position: P,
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

    fn foot(&self, position: P, rotation: Rot2, witness: P, normal: Vec2) -> f32 {
        let shape_pos = self.shape_pos(position, rotation);
        shape_pos.difference(witness).dot(normal) + bottom(self.shape, rotation, normal)
    }

    fn solid(
        &self,
        position: P,
        rotation: Rot2,
        hit: &WorldShapeCastHit2d<P>,
        sweep: Option<Vec2>,
    ) -> bool {
        self.blocks(hit, sweep, |normal| {
            self.foot(position, rotation, hit.witness_target, normal)
        })
    }

    fn blocks(
        &self,
        hit: &WorldShapeCastHit2d<P>,
        sweep: Option<Vec2>,
        foot: impl FnOnce(Vec2) -> f32,
    ) -> bool {
        let surface = Surface {
            body: hit.body,
            shape: hit.shape,
        };
        if (self.back_face_mode == BackFaceMode2d::IgnoreBackFaces && hit.back_face)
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
        let normal = P::pose_parts(body).1.rotate(rule.normal);
        if hit.surface_normal.dot(normal) <= 0.5
            || sweep.is_some_and(|delta| delta.dot(normal) >= 0.)
        {
            return false;
        }
        foot(normal) >= -rule.tolerance
    }
}

#[derive(Clone, Copy)]
pub(super) struct VelView2d<'a, P: WorldPos2> {
    pub(super) query: &'a QueryView2d<'a, World2dCore<P>>,
    pub(super) peers: &'a [CharacterPeer2d<'a, P>],
}

impl<P: WorldPos2> VelView2d<'_, P> {
    fn dynamic_motion(&self, body: BodyId, dt: f32) -> Option<StepMotion<Vec2, P, Rot2>> {
        let (origin, lin, ang) = self.body_motion_state(body, None)?;
        (ang != 0.).then(|| Scene2d::<P>::step_motion_from_velocities(origin, lin, ang, dt))
    }
}

impl<P: WorldPos2> SceneVelocity<Vec2, P> for VelView2d<'_, P> {
    type Rotation = Rot2;
    fn kind(&self, body: BodyId) -> Option<BodyType> {
        self.query
            .body_type(body)
            .filter(|_| self.query.is_body_enabled(body) == Some(true))
    }
    fn velocity(&self, body: BodyId, position: P) -> Result<Vec2> {
        self.query
            .velocity_at_point(body, position)
            .ok_or(PhysicsError::NonFinite)
    }
    fn step_motion(&self, body: BodyId, dt: f32) -> Result<Option<StepMotion<Vec2, P, Rot2>>> {
        match self.kind(body) {
            Some(BodyType::Dynamic) => return Ok(self.dynamic_motion(body, dt)),
            Some(BodyType::Kinematic) => {}
            _ => return Ok(None),
        }

        let start = self
            .query
            .body_transform(body)
            .ok_or(PhysicsError::InvalidHandle)?;
        let end = self.query.predicted_step_pose(body, dt)?;
        let (p, q) = P::pose_parts(start);
        let (next, rot) = P::pose_parts(end);
        Ok(Some(StepMotion::new(p, next, q, rot)))
    }
    fn peer_velocity(&self, id: u64) -> Option<Vec2> {
        let index = self.peers.binary_search_by_key(&id, |p| p.id).ok()?;
        Some(self.peers[index].linear_velocity)
    }
    fn kinematic_velocity(&self, body: BodyId, point: P, dt: f32) -> Result<Vec2> {
        self.query.try_predicted_velocity_at_point(body, point, dt)
    }

    fn conveyor_velocity(&self, contact: CharacterContact<Vec2, P>) -> Vec2 {
        conveyor_velocity_2d(self.query, contact)
    }

    fn body_motion_state(&self, body: BodyId, dt: Option<f32>) -> Option<(P, Vec2, f32)> {
        let (p, _) = P::pose_parts(self.query.body_transform(body)?);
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
        let mut origin = p;
        if self.query.body_type(body) == Some(BodyType::Dynamic) && ang.abs() > 1e-8 {
            // At the body origin v - v_com = omega x (origin - com). The component
            // parallel to omega cancels in both the chord and the point velocity.
            let dv = self.query.velocity_at_point(body, p)? - lin;
            origin = p.shifted(Vec2::new(-dv.y, dv.x) * (1. / ang));
        }
        Some((origin, lin, ang))
    }

    fn adjusted_origin(&self, body: BodyId, origin: P) -> P {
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
    fn point_velocity_from_body(origin: P, point: P, linear: Vec2, angular: f32) -> Vec2 {
        let arm = point.difference(origin);
        (linear + Vec2::new(-arm.y, arm.x) * angular).flush_subnormal()
    }
}

impl<'a, P: WorldPos2> Scene<Vec2, P> for Scene2d<'a, P> {
    type Velocity = VelView2d<'a, P>;
    fn vel_view(&self) -> Self::Velocity {
        VelView2d {
            query: self.query,
            peers: self.peers,
        }
    }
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
        bottom(self.shape, self.rotation, up) + self.rotation.rotate(self.shape_offset).dot(up)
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
        position: P,
        margin: f32,
        out: &mut Vec<Hit<Vec2, P>>,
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
            P::pose_from_parts(shape_pos, self.rotation),
            margin,
            dyn_filter,
            &mut self.scratch.hits,
        )?;
        for &hit in &self.scratch.hits {
            if self.solid(position, self.rotation, &hit, None) {
                out.push(lift(self.query, hit));
            }
        }
        Ok(())
    }

    fn contacts_at(
        &mut self,
        position: P,
        rotation: Rot2,
        margin: f32,
        _movement_hint: Option<Vec2>,
        out: &mut Vec<Hit<Vec2, P>>,
    ) -> Result {
        let shape_pos = self.shape_pos(position, rotation);
        self.query.collide_shape_with_collector(
            self.shape,
            P::pose_from_parts(shape_pos, rotation),
            margin,
            self.filter,
            &mut self.scratch.edges,
            self.radius,
            &mut self.scratch.hits,
        )?;
        out.clear();
        for &hit in &self.scratch.hits {
            let lifted = lift(self.query, hit);
            if lifted.contact.is_sensor || self.solid(position, rotation, &hit, None) {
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
            let rel_p =
                peer.position.difference(shape_pos) + peer.linear_velocity * self.peer_elapsed;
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
                    let mut hit = peer_sweep_hit(h, shape_pos, peer);
                    hit.fraction = 0.;
                    hit.contact.subshape = 0;
                    hit.contact.surface_normal = sn;
                    hit.contact.separation -= peer.padding;
                    out.push(hit);
                }
            }
        }
        Ok(())
    }

    fn cast(
        &mut self,
        position: P,
        rotation: Rot2,
        delta: Vec2,
        extra_radius: f32,
        support: Option<CharacterContact<Vec2, P>>,
        dt: Option<f32>,
        listener: &mut impl CharacterContactListener<Vec2, P>,
        mut accept: impl FnMut(Hit<Vec2, P>) -> bool,
    ) -> Result<Option<Hit<Vec2, P>>> {
        let shape_pos = self.shape_pos(position, rotation);
        let vel_view = self.vel_view();
        let options = ShapeCastOptions2d {
            extra_convex_radius: extra_radius,
            back_face_mode: self.back_face_mode,
            weld_internal_edges: true,
        };
        let mut callback_err: Option<PhysicsError> = None;
        let mut best_world_eval: Option<Hit<Vec2, P>> = None;
        let raw_world = self.query.cast_shape_with_options(
            self.shape,
            P::pose_from_parts(shape_pos, rotation),
            delta,
            self.solid_filter,
            options,
            |hit| {
                if callback_err.is_some() || !self.solid(position, rotation, hit, Some(delta)) {
                    return false;
                }
                let mut lifted = lift(self.query, *hit);
                if support.is_some_and(|s| self.grazes_support(lifted, s, delta)) || !accept(lifted)
                {
                    return false;
                }
                match motion::evaluate_sweep_hit(&vel_view, listener, &mut lifted, dt) {
                    Ok(true) => {
                        if best_world_eval.is_none_or(|old| lifted.fraction <= old.fraction) {
                            best_world_eval = Some(lifted);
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
                if let Some(old) = best_world_eval
                    && winner.key() == old.key()
                    && winner.fraction.to_bits() == old.fraction.to_bits()
                {
                    winner.contact.velocity = old.contact.velocity;
                    winner.contact.can_push_character = old.contact.can_push_character;
                    winner.contact.can_receive_impulses = old.contact.can_receive_impulses;
                    Some(winner)
                } else if motion::evaluate_sweep_hit(&vel_view, listener, &mut winner, dt)? {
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
                let offset = (peer.position.to_dvec2() - shape_pos.to_dvec2()).offset(advance);
                if !offset.is_finite() {
                    continue;
                }
                let inflated_storage;
                let query_shape = if extra_radius + peer.padding > 0. {
                    inflated_storage = inflate_shape_2d(self.shape, extra_radius + peer.padding);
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
                    let point = shape_pos.shifted(travel * h.fraction);
                    let candidate = peer_sweep_hit(h, point, peer);
                    motion::consider_peer(
                        &vel_view,
                        listener,
                        dt,
                        candidate,
                        &mut accept,
                        &mut best,
                    )?;
                }
            }
        }
        Ok(best)
    }

    fn follow_rotation(
        &mut self,
        cfg: Tuning<Vec2>,
        position: P,
        body: BodyId,
        rotation: Rot2,
        listener: &mut impl CharacterContactListener<Vec2, P>,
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

    fn track_passages(&mut self, position: P, travel: Option<(P, f32)>) -> Result {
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
                (ignored != Some(surface) && self.surfaces.get(hit.shape).is_some())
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
            let (p, q) = self.published_pose(position, surface.body, travel.map(|(_, dt)| dt))?;
            self.collect_raw(p, q, 0.)?;
            let normal = P::pose_parts(body).1.rotate(rule.normal);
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
                Err(index) if overlapping && !blocking_side => self.passages.insert(index, surface),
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

    fn inverse_mass(&mut self, body: BodyId, point: P, direction: Vec2) -> Option<f32> {
        self.query.inverse_mass_at_point(body, point, direction)
    }

    fn step_motion_from_velocities(
        origin: P,
        linear: Vec2,
        angular: f32,
        dt: f32,
    ) -> StepMotion<Vec2, P, Rot2> {
        let end_p = origin.shifted(linear * dt);
        let end_q = Rot2::from_radians(angular * dt);
        StepMotion::new(origin, end_p, Rot2::IDENTITY, end_q)
    }

    fn directional_extent(&self, dir: Vec2) -> f32 {
        let d = self.rotation.inv_rotate(dir).unit();
        match self.shape.primitive() {
            Shape2d::Circle(c) => c.radius,
            Shape2d::Box(b) => abs_f32(d.x) * b.half_extents.x + abs_f32(d.y) * b.half_extents.y,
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
                -(bottom(self.shape, self.rotation, dir) + bottom(self.shape, self.rotation, -dir))
                    * 0.5
            }
        }
    }
    fn shape_horiz_extent(&self, up: Vec2) -> f32 {
        horiz_extent_2d(self.shape, self.rotation, up)
    }

    fn probe_sphere(&mut self, origin: P, delta: Vec2) -> Result<Option<Hit<Vec2, P>>> {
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
            P::pose_from_parts(origin, Rot2::IDENTITY),
            delta,
            self.solid_filter,
            options,
            |h| {
                self.blocks(h, Some(delta), |normal| {
                    origin.difference(h.witness_target).dot(normal) - PROBE_RADIUS
                })
            },
        )?;
        Ok(hit.map(|h| lift(self.query, h)))
    }

    fn grazes_support(
        &self,
        hit: Hit<Vec2, P>,
        support: CharacterContact<Vec2, P>,
        displacement: Vec2,
    ) -> bool {
        let contact = hit.contact;
        motion::grazes_support(
            contact,
            support,
            displacement,
            self.enhanced_internal_edge_removal,
            || self.query.velocity_at_point(contact.body, contact.position) == Some(Vec2::ZERO),
            || {
                self.query.shape(contact.shape).is_some_and(|target| {
                    target.shape.is_surface()
                        && self.query.shape(support.shape).is_some_and(|floor| {
                            floor.filter.memberships == target.filter.memberships
                        })
                })
            },
        )
    }
}
