use super::CharacterPeer3d;
use super::geometry::{
    QueryScratch3d, bottom, conveyor_velocity_3d, horiz_extent_3d, inflate_shape_3d, lift, mid_up,
    shape_center_local_3d, shape_radius_3d,
};
use crate::{
    motion::{self, ContactKey, Hit, Rotation, Scene, SceneVelocity, StepMotion},
    state::*,
};
use alloc::vec::Vec;
use baryx_3d::{
    BackFaceMode, BodyId, BodyPose3d, BodyType, DVec3, PhysicsError, Quat, QueryFilter3d,
    QueryView3d, Shape3d, ShapeCastHit3d, ShapeId, ShapeQueryOptions3d, Sphere3d, Transform3, Vec3,
    WorldPos3,
};
use baryx_foundation::math::abs_f32;

pub(super) struct Scene3d<'a, P: WorldPos3> {
    pub(super) query: &'a QueryView3d<'a, P>,
    pub(super) shape: &'a Shape3d,
    pub(super) rotation: Quat,
    pub(super) shape_offset: Vec3,
    pub(super) filter: QueryFilter3d,
    pub(super) solid_filter: QueryFilter3d,
    pub(super) back_face_mode: BackFaceMode,
    pub(super) enhanced_internal_edge_removal: bool,
    pub(super) overflow_excluded: Option<BodyId>,
    pub(super) peers: &'a [CharacterPeer3d<'a, P>],
    pub(super) self_peer_id: Option<u64>,
    pub(super) scratch: &'a mut QueryScratch3d<P>,
}

impl<P: WorldPos3> Scene3d<'_, P> {
    fn shape_pos(&self, position: P, rotation: Quat) -> P {
        if self.shape_offset == Vec3::ZERO {
            position
        } else {
            position.shifted(rotation.rotate(self.shape_offset))
        }
    }

    /// Use pivot-local coordinates so the rotated arm traces an arc even in wide worlds.
    pub(super) fn rotation_fraction(
        &mut self,
        position: P,
        angular: Vec3,
        support: Option<(BodyId, Vec3, f32)>,
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result<f32> {
        use baryx_3d::ShapeCastStatus::{Separating, ZeroMotion};
        let arm = self.rotation.rotate(self.shape_offset);
        let query = self.query;
        let view = VelView3d {
            query,
            peers: self.peers,
        };
        let mut fraction = 1.;
        let mut error = None;
        let mut consider = |mut hit: Hit<Vec3, P>| {
            if error.is_some()
                || hit.fraction >= fraction
                || support.is_some_and(|(body, up, slope)| {
                    hit.contact.body == body && hit.contact.surface_normal.dot(up) >= slope
                })
            {
                return false;
            }
            match motion::evaluate_sweep_hit(&view, listener, &mut hit, None) {
                Ok(true) => {
                    fraction = hit.fraction;
                    true
                }
                Ok(false) => false,
                Err(e) => {
                    error = Some(e);
                    false
                }
            }
        };
        if arm == Vec3::ZERO {
            query.cast_shape_nonlinear_with_scratch(
                self.shape,
                BodyPose3d::new(position, self.rotation),
                Vec3::ZERO,
                angular,
                self.solid_filter,
                &mut self.scratch.casts,
                |h| {
                    if self.overflow_excluded != Some(h.body)
                        && !matches!(h.status, Separating | ZeroMotion)
                    {
                        return consider(lift(query, *h));
                    }
                    false
                },
            )?;
        }
        let start = Transform3 {
            p: arm,
            q: self.rotation,
        };
        let mut used = 0;
        let mut sweep =
            |target: &Shape3d, pose: Transform3, body, shape, peer, padding: f32| -> Result {
                let emit = |h: baryx_geom3d::ShapeCastHit3d| {
                    if matches!(h.status, Separating | ZeroMotion)
                        || (h.back_face
                            && self.solid_filter.back_face_mode == BackFaceMode::IgnoreBackFaces)
                    {
                        return;
                    }
                    consider(Hit {
                        fraction: h.fraction,
                        status: h.status.into(),
                        contact: CharacterContact {
                            body,
                            shape,
                            peer,
                            subshape: h.subshape,
                            material: match target.baked() {
                                Shape3d::HeightField(grid) => grid
                                    .decode_subshape_id(h.subshape)
                                    .map_or(0, |(x, z, _)| u32::from(grid.cell_material(x, z))),
                                Shape3d::Voxels(grid) => grid
                                    .decode_subshape_id(h.subshape)
                                    .map_or(0, |(x, y, z, _, _)| {
                                        u32::from(grid.cell_material(x, y, z))
                                    }),
                                _ => 0,
                            },
                            position: position.shifted(h.witness_target),
                            normal: h.contact_normal,
                            surface_normal: h.surface_normal,
                            velocity: Vec3::ZERO,
                            separation: h.separation,
                            is_sensor: false,
                            can_push_character: true,
                            can_receive_impulses: peer.is_none(),
                            had_collision: false,
                        },
                    });
                };
                let mode = query.config().simd_mode;
                if arm == Vec3::ZERO {
                    baryx_geom3d::visit_cast_hits_3d_with_options(
                        self.shape,
                        start,
                        Vec3::ZERO,
                        angular,
                        target,
                        pose,
                        1.,
                        128,
                        ShapeQueryOptions3d {
                            extra_convex_radius: padding,
                            ..Default::default()
                        },
                        mode,
                        emit,
                    );
                } else {
                    let mut moving = None;
                    let mut padded = None;
                    if padding > 0. {
                        padded = inflate_shape_3d(target, padding);
                        if padded.is_none() {
                            moving = inflate_shape_3d(self.shape, padding);
                            if moving.is_none() {
                                padded = Some(super::geometry::padded_pivot_peer(
                                    target,
                                    padding,
                                    &mut self.scratch.padded_hulls,
                                    &mut used,
                                )?);
                            }
                        }
                    }
                    baryx_geom3d::visit_pivot_hits_3d(
                        moving.as_ref().unwrap_or(self.shape),
                        start,
                        Vec3::ZERO,
                        angular,
                        arm,
                        padded.as_ref().unwrap_or(target),
                        pose,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        1.,
                        mode,
                        emit,
                    );
                }
                Ok(())
            };
        if arm != Vec3::ZERO {
            // A sphere about the pivot encloses every orientation, including the
            // part of the arc outside the swept chord. Visit each fixture once.
            let radius = arm.length()
                + shape_center_local_3d(self.shape).length()
                + shape_radius_3d(self.shape);
            let bounds = Shape3d::Sphere(Sphere3d {
                center: Vec3::ZERO,
                radius,
            });
            query.collide_shape_with_collector(
                &bounds,
                BodyPose3d::new(position, Quat::IDENTITY),
                0.,
                QueryFilter3d {
                    back_face_mode: BackFaceMode::CollideWithBackFaces,
                    ..self.solid_filter
                },
                &mut self.scratch.collector,
                &mut self.scratch.hits,
            )?;
            self.scratch.excluded.clear();
            for h in &self.scratch.hits {
                if self.overflow_excluded == Some(h.body)
                    || self.scratch.excluded.contains(&h.shape)
                {
                    continue;
                }
                self.scratch.excluded.push(h.shape);
                let desc = query.shape(h.shape).ok_or(PhysicsError::InvalidHandle)?;
                let tf = query
                    .body_transform(h.body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let pose = Transform3 {
                    p: tf.p.difference(position),
                    q: tf.q,
                } * desc.local_transform;
                sweep(&desc.shape, pose, h.body, h.shape, None, 0.)?;
            }
        }
        for peer in self.peers {
            if self.self_peer_id == Some(peer.id) {
                continue;
            }
            let pose = Transform3 {
                p: peer.position.difference(position),
                q: peer.rotation,
            };
            sweep(
                peer.shape,
                pose,
                BodyId::NULL,
                ShapeId::NULL,
                Some(peer.id),
                peer.padding,
            )?;
        }
        self.scratch.padded_hulls.truncate(used);
        error.map_or(Ok(fraction), Err)
    }

    fn vel_view(&self) -> VelView3d<'_, P> {
        VelView3d {
            query: self.query,
            peers: self.peers,
        }
    }
}

pub(super) struct VelView3d<'a, P: WorldPos3> {
    pub(super) query: &'a QueryView3d<'a, P>,
    pub(super) peers: &'a [CharacterPeer3d<'a, P>],
}

impl<P: WorldPos3> Clone for VelView3d<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: WorldPos3> Copy for VelView3d<'_, P> {}

impl<P: WorldPos3> VelView3d<'_, P> {
    pub(super) fn dynamic_motion(
        &self,
        body: BodyId,
        dt: f32,
    ) -> Option<StepMotion<Vec3, P, Quat>> {
        let (origin, lin, ang) = self.body_motion_state(body, None)?;
        if ang == Vec3::ZERO {
            return None;
        }
        Some(Scene3d::<P>::step_motion_from_velocities(
            origin, lin, ang, dt,
        ))
    }
    fn peer_by_id(&self, id: u64) -> Option<&CharacterPeer3d<'_, P>> {
        let idx = self.peers.binary_search_by_key(&id, |p| p.id).ok()?;
        self.peers.get(idx)
    }
}

impl<P: WorldPos3> SceneVelocity<Vec3, P> for VelView3d<'_, P> {
    fn predicted_contact_velocity(
        &self,
        contact: CharacterContact<Vec3, P>,
        dt: f32,
    ) -> Result<Option<Vec3>> {
        if let Some(peer_id) = contact.peer {
            return Ok(self.peer_by_id(peer_id).map(|p| p.linear_velocity));
        }
        if self.query.is_body_enabled(contact.body) != Some(true) {
            return Ok(None);
        }
        let conv = conveyor_velocity_3d(self.query, contact);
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
                // Instantaneous velocity for Dynamic supports (P0-3): no unconstrained gravity fall!
                let base = self
                    .query
                    .try_velocity_at_point(contact.body, contact.position)?;
                Ok(Some((base + conv).flush_subnormal()))
            }
            None => Ok(None),
        }
    }

    fn contact_velocity(&self, contact: CharacterContact<Vec3, P>) -> Option<Vec3> {
        if let Some(peer_id) = contact.peer {
            return self.peer_by_id(peer_id).map(|p| p.linear_velocity);
        }
        let base = self
            .query
            .velocity_at_point(contact.body, contact.position)?;
        let conv = conveyor_velocity_3d(self.query, contact);
        Some((base + conv).flush_subnormal())
    }

    fn conveyor_velocity(&self, contact: CharacterContact<Vec3, P>) -> Vec3 {
        conveyor_velocity_3d(self.query, contact)
    }

    fn body_motion_state(&self, body: BodyId, dt: Option<f32>) -> Option<(P, Vec3, Vec3)> {
        let tf = self.query.body_transform(body)?;
        let (lin, ang) = match self.query.body_type(body)? {
            BodyType::Static => (Vec3::ZERO, Vec3::ZERO),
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
        if self.query.body_type(body) == Some(BodyType::Dynamic) && ang.length_squared() > 1e-16 {
            // At the body origin v - v_com = omega x (origin - com). The component
            // parallel to omega cancels in both the chord and the point velocity.
            let dv = self.query.velocity_at_point(body, tf.p)? - lin;
            origin = tf.p.shifted(ang.cross(dv) * (1. / ang.length_squared()));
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
            let mass = |delta: Vec3| -> Option<f32> {
                let p = origin.shifted(delta);
                Some(
                    self.query.inverse_mass_at_point(body, p, Vec3::X)?
                        + self.query.inverse_mass_at_point(body, p, Vec3::Y)?
                        + self.query.inverse_mass_at_point(body, p, Vec3::Z)?,
                )
            };
            let base = mass(Vec3::ZERO)?;
            let plus = [mass(Vec3::X)?, mass(Vec3::Y)?, mass(Vec3::Z)?];
            let minus = [mass(-Vec3::X)?, mass(-Vec3::Y)?, mass(-Vec3::Z)?];
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let diagonal = |i: usize| plus[i] + minus[i] - 2. * base;
            let mixed = |i: usize, j: usize| -> Option<f32> {
                Some(mass(axes[i] + axes[j])? - plus[i] - plus[j] + base)
            };
            let xy = mixed(0, 1)?;
            let xz = mixed(0, 2)?;
            let yz = mixed(1, 2)?;
            let a = Vec3::new(diagonal(0), xy, xz);
            let b = Vec3::new(xy, diagonal(1), yz);
            let c = Vec3::new(xz, yz, diagonal(2));
            let det = a.dot(b.cross(c));
            if det <= 0. {
                return None;
            }
            Some(
                (b.cross(c) * (minus[0] - plus[0])
                    + c.cross(a) * (minus[1] - plus[1])
                    + a.cross(b) * (minus[2] - plus[2]))
                    * (0.5 / det),
            )
        })();
        estimate
            .filter(|delta| delta.is_finite())
            .map_or(origin, |delta| origin.shifted(delta))
    }
    fn point_velocity_from_body(origin: P, point: P, linear: Vec3, angular: Vec3) -> Vec3 {
        let arm = point.difference(origin);
        (linear + angular.cross(arm)).flush_subnormal()
    }
}

impl<P: WorldPos3> SceneVelocity<Vec3, P> for Scene3d<'_, P> {
    fn predicted_contact_velocity(
        &self,
        contact: CharacterContact<Vec3, P>,
        dt: f32,
    ) -> Result<Option<Vec3>> {
        self.vel_view().predicted_contact_velocity(contact, dt)
    }

    fn contact_velocity(&self, contact: CharacterContact<Vec3, P>) -> Option<Vec3> {
        self.vel_view().contact_velocity(contact)
    }

    fn conveyor_velocity(&self, contact: CharacterContact<Vec3, P>) -> Vec3 {
        self.vel_view().conveyor_velocity(contact)
    }

    fn body_motion_state(&self, body: BodyId, dt: Option<f32>) -> Option<(P, Vec3, Vec3)> {
        self.vel_view().body_motion_state(body, dt)
    }

    fn adjusted_origin(&self, body: BodyId, origin: P) -> P {
        self.vel_view().adjusted_origin(body, origin)
    }
    fn point_velocity_from_body(origin: P, point: P, linear: Vec3, angular: Vec3) -> Vec3 {
        VelView3d::<P>::point_velocity_from_body(origin, point, linear, angular)
    }
}

impl<P: WorldPos3> Scene<Vec3, P> for Scene3d<'_, P> {
    type Rotation = Quat;

    fn rotation(&self) -> Quat {
        self.rotation
    }

    fn foot_offset(&self, up: Vec3) -> f32 {
        bottom(self.shape, self.rotation, up) + self.rotation.rotate(self.shape_offset).dot(up)
    }

    fn shape_mid_up(&self, up: Vec3) -> f32 {
        mid_up(self.shape, self.rotation, up)
    }

    fn shape_radius(&self) -> f32 {
        shape_radius_3d(self.shape)
    }

    fn shape_center(&self) -> Vec3 {
        self.rotation
            .rotate(self.shape_offset + shape_center_local_3d(self.shape))
            .flush_subnormal()
    }

    fn dynamic_candidates(
        &mut self,
        position: P,
        margin: f32,
        out: &mut Vec<Hit<Vec3, P>>,
    ) -> Result {
        out.clear();
        let dyn_bit = 1u8 << (BodyType::Dynamic as u8);
        let body_types = self.solid_filter.body_types & dyn_bit;
        if body_types == 0 {
            return Ok(());
        }
        let dyn_filter = QueryFilter3d {
            body_types,
            ..self.solid_filter
        };
        let shape_pos = self.shape_pos(position, self.rotation);
        let options = ShapeQueryOptions3d {
            back_face_mode: Some(self.back_face_mode),
            extra_convex_radius: 0.0,
            active_edge_movement_direction: None,
        };
        self.query.collide_shape_with_options(
            self.shape,
            BodyPose3d::new(shape_pos, self.rotation),
            margin,
            dyn_filter,
            options,
            &mut self.scratch.collector,
            &mut self.scratch.hits,
        )?;
        let query = self.query;
        out.extend(
            self.scratch
                .hits
                .iter()
                .copied()
                .filter(|hit| self.overflow_excluded != Some(hit.body))
                .map(|hit| lift(query, hit)),
        );
        Ok(())
    }

    fn contacts_at(
        &mut self,
        position: P,
        rotation: Quat,
        margin: f32,
        movement_hint: Option<Vec3>,
        out: &mut Vec<Hit<Vec3, P>>,
    ) -> Result {
        let shape_pos = self.shape_pos(position, rotation);
        let options = ShapeQueryOptions3d {
            back_face_mode: Some(self.back_face_mode),
            extra_convex_radius: 0.0,
            active_edge_movement_direction: movement_hint.filter(|v| *v != Vec3::ZERO),
        };
        self.query.collide_shape_with_options(
            self.shape,
            BodyPose3d::new(shape_pos, rotation),
            margin,
            self.filter,
            options,
            &mut self.scratch.collector,
            &mut self.scratch.hits,
        )?;
        out.clear();
        let query = self.query;
        out.extend(
            self.scratch
                .hits
                .iter()
                .copied()
                .filter(|hit| self.overflow_excluded != Some(hit.body))
                .map(|hit| lift(query, hit)),
        );

        // Pure read-only peer character-vs-character contacts with combined padding (P0-7).
        let simd_mode = self.query.config().simd_mode;
        let ta = Transform3 {
            p: Vec3::ZERO,
            q: rotation,
        };
        for peer in self.peers {
            if self.self_peer_id == Some(peer.id) {
                continue;
            }
            let rel_p = peer.position.difference(shape_pos);
            if !rel_p.is_finite() {
                continue;
            }
            let tb = Transform3 {
                p: rel_p,
                q: peer.rotation,
            };
            baryx_geom3d::manifold::visit_oriented_patches_3d_with_options(
                self.shape,
                ta,
                peer.shape,
                tb,
                margin + peer.padding,
                ShapeQueryOptions3d::default(),
                simd_mode,
                |sub, m, n, _back| {
                    for i in 0..m.point_count as usize {
                        if let Some(h) = ShapeCastHit3d::from_manifold(&m, i, ta, tb, sub) {
                            out.push(Hit {
                                fraction: 0.,
                                status: h.status.into(),
                                contact: CharacterContact {
                                    body: BodyId::NULL,
                                    shape: ShapeId::NULL,
                                    peer: Some(peer.id),
                                    subshape: sub,
                                    material: 0,
                                    position: shape_pos.shifted(h.witness_target),
                                    normal: h.contact_normal,
                                    surface_normal: -n,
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
                },
            );
        }
        Ok(())
    }

    fn cast(
        &mut self,
        position: P,
        rotation: Quat,
        delta: Vec3,
        extra_radius: f32,
        support: Option<CharacterContact<Vec3, P>>,
        dt: Option<f32>,
        listener: &mut impl CharacterContactListener<Vec3, P>,
        mut accept: impl FnMut(Hit<Vec3, P>) -> bool,
    ) -> Result<Option<Hit<Vec3, P>>> {
        let shape_pos = self.shape_pos(position, rotation);
        let query = self.query;
        let vel_view = VelView3d {
            query: self.query,
            peers: self.peers,
        };
        let overflow = self.overflow_excluded;
        let enhanced = self.enhanced_internal_edge_removal;
        let mut best: Option<Hit<Vec3, P>> = None;
        let mut callback_err: Option<PhysicsError> = None;
        let mut best_world_eval: Option<(f32, ContactKey, Vec3, bool, bool)> = None;

        // World solid sweep (sensors excluded via solid_filter).
        let world_hit = if extra_radius > 0. {
            if let Some(inflated) = inflate_shape_3d(self.shape, extra_radius) {
                let raw = query.cast_shape_with_scratch(
                    &inflated,
                    BodyPose3d::new(shape_pos, rotation),
                    delta,
                    self.solid_filter,
                    &mut self.scratch.casts,
                    |hit| {
                        if callback_err.is_some() {
                            return false;
                        }
                        let mut lifted = lift(query, *hit);
                        if overflow == Some(lifted.contact.body)
                            || support
                                .is_some_and(|s| grazes_support(query, lifted, s, delta, enhanced))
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
                match raw {
                    Some(h) => {
                        let mut winner = lift(query, h);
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
                }
            } else {
                let options = ShapeQueryOptions3d {
                    back_face_mode: Some(self.back_face_mode),
                    extra_convex_radius: extra_radius,
                    active_edge_movement_direction: (delta != Vec3::ZERO).then_some(delta),
                };
                let mut found = None;
                let pose = BodyPose3d::new(shape_pos, rotation);
                let mut eligible = |hit: &mut Hit<Vec3, P>| -> Result<bool> {
                    Ok(overflow != Some(hit.contact.body)
                        && !support
                            .is_some_and(|s| grazes_support(query, *hit, s, delta, enhanced))
                        && accept(*hit)
                        && motion::evaluate_sweep_hit(&vel_view, listener, hit, dt)?)
                };
                if let Some(raw) = query.cast_shape_with_options(
                    self.shape,
                    pose,
                    delta,
                    self.solid_filter,
                    options,
                )? {
                    let mut first = lift(query, raw);
                    if eligible(&mut first)? {
                        found = Some(first);
                    } else {
                        // The options API accepts only one excluded shape. Enumerate nearby
                        // fixtures once and sweep each remaining shape with the same padding.
                        // A possible hit must be within the length of the cast at t=0.
                        let scratch = &mut self.scratch;
                        scratch.excluded.clear();
                        scratch.excluded.push(raw.shape);
                        query.collide_shape_with_options(
                            self.shape,
                            pose,
                            delta.length() + extra_radius,
                            self.solid_filter,
                            ShapeQueryOptions3d {
                                extra_convex_radius: 0.,
                                ..options
                            },
                            &mut scratch.collector,
                            &mut scratch.hits,
                        )?;
                        for &candidate in &scratch.hits {
                            if scratch.excluded.contains(&candidate.shape)
                                || overflow == Some(candidate.body)
                            {
                                continue;
                            }
                            scratch.excluded.push(candidate.shape);
                            let Some(desc) = query.shape(candidate.shape) else {
                                continue;
                            };
                            let Some(tf) = query.body_transform(candidate.body) else {
                                continue;
                            };
                            let rel = tf.p.to_dvec3();
                            let origin = shape_pos.to_dvec3();
                            let offset = tf.q.rotate(desc.local_transform.p);
                            let target = DVec3::new(
                                rel.x - origin.x + f64::from(offset.x),
                                rel.y - origin.y + f64::from(offset.y),
                                rel.z - origin.z + f64::from(offset.z),
                            );
                            baryx_geom3d::visit_wide_cast_hits_3d_with_options(
                                self.shape,
                                Transform3 {
                                    p: Vec3::ZERO,
                                    q: rotation,
                                },
                                delta,
                                Vec3::ZERO,
                                &desc.shape,
                                target,
                                tf.q * desc.local_transform.q,
                                options,
                                query.config().simd_mode,
                                |h| {
                                    if callback_err.is_some() {
                                        return;
                                    }
                                    let mut hit = lift(query, candidate);
                                    hit.status = h.status.into();
                                    hit.fraction = h.fraction;
                                    hit.contact.subshape = h.subshape;
                                    hit.contact.normal = h.contact_normal;
                                    hit.contact.surface_normal = h.surface_normal;
                                    hit.contact.separation = h.separation;
                                    hit.contact.position = shape_pos.shifted(h.witness_target);
                                    match eligible(&mut hit) {
                                        Ok(true)
                                            if found.is_none_or(|old| {
                                                hit.fraction
                                                    .total_cmp(&old.fraction)
                                                    .then(hit.key().cmp(&old.key()))
                                                    .is_lt()
                                            }) =>
                                        {
                                            found = Some(hit)
                                        }
                                        Err(e) => callback_err = Some(e),
                                        _ => {}
                                    }
                                },
                            );
                            if let Some(e) = callback_err {
                                return Err(e);
                            }
                        }
                    }
                }
                found
            }
        } else {
            let raw = query.cast_shape_with_scratch(
                self.shape,
                BodyPose3d::new(shape_pos, rotation),
                delta,
                self.solid_filter,
                &mut self.scratch.casts,
                |hit| {
                    if callback_err.is_some() {
                        return false;
                    }
                    let mut lifted = lift(query, *hit);
                    if overflow == Some(lifted.contact.body)
                        || support
                            .is_some_and(|s| grazes_support(query, lifted, s, delta, enhanced))
                        || !accept(lifted)
                    {
                        return false;
                    }
                    match motion::evaluate_sweep_hit(&vel_view, listener, &mut lifted, dt) {
                        Ok(true) => {
                            if best_world_eval.is_none_or(|(f, _, _, _, _)| lifted.fraction <= f) {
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
            match raw {
                Some(h) => {
                    let mut winner = lift(query, h);
                    if let Some((f, k, v, cp, cr)) = best_world_eval
                        && winner.key() == k
                        && winner.fraction.to_bits() == f.to_bits()
                    {
                        winner.contact.velocity = v;
                        winner.contact.can_push_character = cp;
                        winner.contact.can_receive_impulses = cr;
                        Some(winner)
                    } else if motion::evaluate_sweep_hit(&vel_view, listener, &mut winner, dt)? {
                        Some(winner)
                    } else {
                        None
                    }
                }
                None => None,
            }
        };
        if let Some(h) = world_hit {
            best = Some(h);
        }

        // Pure read-only peer sweeps with combined padding (`extra_radius + peer.padding`, P0-7).
        if !self.peers.is_empty() {
            let simd_mode = query.config().simd_mode;
            let ta = Transform3 {
                p: Vec3::ZERO,
                q: rotation,
            };
            let origin = shape_pos.to_dvec3();
            let mut peer_err: Option<PhysicsError> = None;
            for peer in self.peers {
                if self.self_peer_id == Some(peer.id) || peer_err.is_some() {
                    continue;
                }
                let peer_origin = peer.position.to_dvec3();
                let rel_d = DVec3::new(
                    peer_origin.x - origin.x,
                    peer_origin.y - origin.y,
                    peer_origin.z - origin.z,
                );
                let opts = ShapeQueryOptions3d {
                    back_face_mode: None,
                    extra_convex_radius: extra_radius + peer.padding,
                    active_edge_movement_direction: None,
                };
                baryx_geom3d::visit_wide_cast_hits_3d_with_options(
                    self.shape,
                    ta,
                    delta,
                    Vec3::ZERO,
                    peer.shape,
                    rel_d,
                    peer.rotation,
                    opts,
                    simd_mode,
                    |h| {
                        if peer_err.is_some() {
                            return;
                        }
                        let mut candidate = Hit {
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
                        };
                        if !accept(candidate) {
                            return;
                        }
                        match motion::evaluate_sweep_hit(&vel_view, listener, &mut candidate, dt) {
                            Ok(true) => {
                                if best.is_none_or(|old| {
                                    candidate
                                        .fraction
                                        .total_cmp(&old.fraction)
                                        .then(candidate.contact.peer.cmp(&old.contact.peer))
                                        .is_lt()
                                }) {
                                    best = Some(candidate);
                                }
                            }
                            Ok(false) => {}
                            Err(e) => peer_err = Some(e),
                        }
                    },
                );
            }
            if let Some(err) = peer_err {
                return Err(err);
            }
        }
        Ok(best)
    }

    fn step_motion(&self, body: BodyId, dt: f32) -> Result<Option<StepMotion<Vec3, P, Quat>>> {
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
        cfg: Tuning<Vec3>,
        position: P,
        body: BodyId,
        rotation: Quat,
        listener: &mut impl CharacterContactListener<Vec3, P>,
    ) -> Result {
        let angle = rotation.twist_angle(cfg.up);
        if angle != 0. {
            let fraction = self.rotation_fraction(
                position,
                cfg.up * angle,
                Some((body, cfg.up, cfg.slope_cos)),
                listener,
            )?;
            self.rotation = Quat::from_axis_angle(cfg.up, angle * fraction).compose(self.rotation);
        }
        Ok(())
    }

    fn body_type(&self, body: BodyId) -> Option<BodyType> {
        self.query.body_type(body)
    }

    fn is_body_awake(&self, body: BodyId) -> Option<bool> {
        self.query.is_body_awake(body)
    }

    fn inverse_mass(&self, body: BodyId, point: P, direction: Vec3) -> Option<f32> {
        self.query.inverse_mass_at_point(body, point, direction)
    }

    fn step_motion_from_velocities(
        origin: P,
        linear: Vec3,
        angular: Vec3,
        dt: f32,
    ) -> StepMotion<Vec3, P, Quat> {
        let end_p = origin.shifted(linear * dt);
        let ang_len = angular.length();
        let end_q = if ang_len > 1.0e-8 {
            Quat::from_axis_angle(angular * (1.0 / ang_len), ang_len * dt)
                .normalize()
                .canonical_hemisphere()
        } else {
            Quat::IDENTITY
        };
        StepMotion::new(origin, end_p, Quat::IDENTITY, end_q)
    }

    fn directional_extent(&self, dir: Vec3) -> f32 {
        use baryx_geom3d::ConvexSupport3d;
        let axis = self.rotation.inverse().apply(dir).unit();
        let core: &dyn ConvexSupport3d = match self.shape.baked() {
            Shape3d::Box(b) => b,
            Shape3d::Capsule(c) => c,
            Shape3d::Sphere(s) => s,
            Shape3d::Cylinder(c) => c,
            Shape3d::ConvexHull(h) => h.as_ref(),
            Shape3d::TaperedCapsule(c) => c,
            Shape3d::TaperedCylinder(c) => c,
            _ => {
                return -(bottom(self.shape, self.rotation, dir)
                    + bottom(self.shape, self.rotation, -dir))
                    * 0.5;
            }
        };
        (core.support(axis) - core.support(-axis)).dot(axis) * 0.5 + core.radius()
    }
    fn shape_horiz_extent(&self, up: Vec3) -> f32 {
        horiz_extent_3d(self.shape, self.rotation, up)
    }

    fn probe_sphere(&mut self, origin: P, delta: Vec3) -> Result<Option<Hit<Vec3, P>>> {
        let probe = Shape3d::Sphere(Sphere3d {
            center: Vec3::ZERO,
            radius: 0.01,
        });
        let query = self.query;
        let overflow = self.overflow_excluded;
        let hit = query.cast_shape_with_scratch(
            &probe,
            BodyPose3d::new(origin, Quat::IDENTITY),
            delta,
            self.solid_filter,
            &mut self.scratch.casts,
            |h| overflow != Some(h.body),
        )?;
        Ok(hit.map(|h| lift(query, h)))
    }

    fn grazes_support(
        &self,
        hit: Hit<Vec3, P>,
        support: CharacterContact<Vec3, P>,
        displacement: Vec3,
    ) -> bool {
        grazes_support(
            self.query,
            hit,
            support,
            displacement,
            self.enhanced_internal_edge_removal,
        )
    }
}

fn grazes_support<P: WorldPos3>(
    query: &QueryView3d<'_, P>,
    hit: Hit<Vec3, P>,
    support: CharacterContact<Vec3, P>,
    displacement: Vec3,
    enhanced: bool,
) -> bool {
    let contact = hit.contact;
    if contact.peer.is_some() || support.peer.is_some() {
        return false;
    }
    let normal = support.surface_normal;
    if enhanced {
        let cos_normal = normal.dot(contact.normal);
        if normal.dot(contact.surface_normal) >= 0.999
            && cos_normal > 0.7
            && cos_normal < 0.99999
            && abs_f32(contact.position.difference(support.position).dot(normal)) <= 2.0e-3
            && displacement.dot(normal) >= -1.0e-4 * displacement.length()
            && (contact.body == support.body
                || (support.velocity == Vec3::ZERO
                    && query.velocity_at_point(contact.body, contact.position) == Some(Vec3::ZERO)))
        {
            return true;
        }
    }
    contact.material == support.material
        && normal.dot(contact.surface_normal) >= 0.99999
        && normal.dot(support.normal) >= 0.99999
        && (0.999..0.99999).contains(&normal.dot(contact.normal))
        && contact
            .position
            .difference(support.position)
            .dot(normal)
            .abs()
            <= 1e-4
        && displacement.dot(normal) >= -1e-5 * displacement.length()
        && (contact.body == support.body
            || support.velocity == Vec3::ZERO
                && query.velocity_at_point(contact.body, contact.position) == Some(Vec3::ZERO))
        && query.shape(contact.shape).is_some_and(|target| {
            target.shape.is_concave()
                && query
                    .shape(support.shape)
                    .is_some_and(|floor| floor.filter.memberships == target.filter.memberships)
        })
}
