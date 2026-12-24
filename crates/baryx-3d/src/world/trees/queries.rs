//! Link queries return generational link handles and preserve rigid query types.
use super::*;
impl<P: WorldPos3> World3dCore<P> {
    fn visit_links(
        &self,
        origin: P,
        filter: CollisionFilter,
        mut visit: impl FnMut(ArticulationLinkId, &Shape3d, Transform3),
    ) -> Res {
        finite(valid_pos(origin))?;
        self.filtered_links(origin, filter.into(), |id, c, t, _| {
            visit(id, &c.desc.shape, t)
        })
    }
    /// Closest ray hit on a link, with witnesses in world coordinates.
    pub fn cast_ray_articulation(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
    ) -> Res<Option<(ArticulationLinkId, geom::ShapeRayHit3d)>> {
        finite(ray.origin.is_finite() && ray.dir.is_finite() && ray.max_t.is_finite())?;
        check(ray.dir != Vec3::ZERO && ray.max_t >= 0.)?;
        let mut best: Option<(ArticulationLinkId, geom::ShapeRayHit3d)> = None;
        self.visit_links(P::default(), filter, |id, shape, t| {
            if let Some(hit) = geom::raycast_shape_3d(shape, t, ray, self.s.config.simd_mode)
                && best.is_none_or(|(_, old)| hit.t < old.t)
            {
                best = Some((id, hit));
            }
        })?;
        Ok(best)
    }
    /// Sweep a convex shape against links. Witnesses are relative to the cast origin.
    pub fn cast_shape_articulation(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        delta: Vec3,
        filter: CollisionFilter,
    ) -> Res<Option<(ArticulationLinkId, ShapeCastHit3d)>> {
        shape.validate()?;
        check(!shape.is_concave())?;
        finite(delta.is_finite())?;
        let start = start.into();
        let a = Transform3 {
            p: Vec3::ZERO,
            q: rotation(start.q)?,
        };
        let mut best: Option<(ArticulationLinkId, ShapeCastHit3d)> = None;
        self.visit_links(start.p, filter, |id, b, t| {
            if let Some(hit) =
                geom::cast_shape_3d(shape, a, delta, b, t, 1., self.s.config.simd_mode)
                && best.is_none_or(|(_, old)| hit.precise_fraction < old.precise_fraction)
            {
                best = Some((id, hit));
            }
        })?;
        Ok(best)
    }
    /// Replace output with overlapping links in handle order, once per link.
    pub fn overlap_shape_articulation(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        filter: CollisionFilter,
        out: &mut Vec<ArticulationLinkId>,
    ) -> Res {
        shape.validate()?;
        let start = start.into();
        let a = Transform3 {
            p: Vec3::ZERO,
            q: rotation(start.q)?,
        };
        out.clear();
        self.visit_links(start.p, filter, |id, b, t| {
            if geom::overlap_shape_3d(shape, a, b, t, self.s.config.simd_mode) {
                out.push(id);
            }
        })?;
        out.sort_unstable();
        out.dedup();
        Ok(())
    }
}

/// Target identity for mixed queries. Rigid bodies precede links on exact ties.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum QueryTarget3d {
    /// Generational rigid-body handle.
    RigidBody(BodyId),
    /// Generational tree handle and link index.
    ArticulationLink(ArticulationLinkId),
}
/// Closest ray intersection across rigid and articulated colliders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnifiedRayHit3d<P = Vec3> {
    /// Owner identity.
    pub target: QueryTarget3d,
    /// Parameter along the supplied direction.
    pub t: f64,
    /// World witness.
    pub point: P,
    /// Surface normal or a fallback direction for inside starts.
    pub normal: Vec3,
    /// Origin belongs to the solid, including its boundary.
    pub started_inside: bool,
    /// Collider identity, including link callback handles.
    pub shape_id: ShapeId,
    /// Collider metadata.
    pub user_data: u64,
}
/// Closest linear sweep across rigid and articulated colliders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnifiedShapeCastHit3d<P = Vec3> {
    /// Owner identity.
    pub target: QueryTarget3d,
    /// Fraction of the displacement before narrowing.
    pub fraction: f64,
    /// World witness on the moving shape.
    pub witness_query: P,
    /// World witness on the target.
    pub witness_target: P,
    /// Separating direction toward the query shape.
    pub contact_normal: Vec3,
    /// Collider identity.
    pub shape_id: ShapeId,
}
impl<P: WorldPos3> World3dCore<P> {
    fn filtered_links(
        &self,
        origin: P,
        f: QueryFilter3d,
        mut visit: impl FnMut(ArticulationLinkId, &Collider, Transform3, DVec3),
    ) -> Res {
        if f.body_types & 4 == 0 || !f.sensor_mode.accepts(false) {
            return Ok(());
        }
        for e in &self.s.trees.entries {
            for c in e
                .shapes
                .iter()
                .filter(|c| Some(c.id) != f.exclude_shape && f.collision.matches(c.desc.filter))
            {
                let mut t = e.tree.link_world_pose(c.link)? * c.desc.local_transform;
                let relative = host::subtract(e.origin.to_dvec3(), origin.to_dvec3()).offset(t.p);
                t.p = relative.sub_to_f32(DVec3::ZERO);
                visit(ArticulationLinkId(e.id, c.link), c, t, relative);
            }
        }
        Ok(())
    }
    /// Cast against all targets, breaking equal times by owner then collider. Links use the dynamic mask.
    pub fn cast_ray_all_targets(
        &self,
        ray: Ray3d,
        filter: impl Into<QueryFilter3d>,
    ) -> Res<Option<UnifiedRayHit3d<P>>> {
        let f = filter.into();
        let mut best = None;
        let mut record = |h: UnifiedRayHit3d<P>| {
            if best.as_ref().is_none_or(|old: &UnifiedRayHit3d<P>| {
                (h.t, h.target, h.shape_id) < (old.t, old.target, old.shape_id)
            }) {
                best = Some(h);
            }
        };
        self.cast_ray_with_collector(ray, f, |h| {
            record(UnifiedRayHit3d {
                target: QueryTarget3d::RigidBody(h.body_id),
                t: h.t,
                point: h.point,
                normal: h.normal,
                started_inside: h.started_inside,
                shape_id: h.shape_id,
                user_data: h.user_data,
            });
            true
        })?;
        let origin = P::from_dvec3(ray.origin.to_dvec3());
        self.filtered_links(origin, f, |id, c, t, _| {
            let target = QueryTarget3d::ArticulationLink(id);
            if let Some(h) = geom::raycast_shape_3d(
                &c.desc.shape,
                t,
                Ray3d {
                    origin: Vec3::ZERO,
                    ..ray
                },
                self.s.config.simd_mode,
            ) {
                record(UnifiedRayHit3d {
                    target,
                    t: h.t.into(),
                    point: origin.add_f32(h.point),
                    normal: h.normal,
                    started_inside: geom::point_in_shape_3d(&c.desc.shape, t, Vec3::ZERO),
                    shape_id: c.id,
                    user_data: c.desc.user_data,
                });
            }
        })?;
        Ok(best)
    }
    /// Sweep a convex shape against all targets. Equal fractions use owner then collider order.
    pub fn cast_shape_all_targets(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        delta: Vec3,
        filter: impl Into<QueryFilter3d>,
    ) -> Res<Option<UnifiedShapeCastHit3d<P>>> {
        let f = filter.into();
        let start = start.into();
        let mut scratch = ShapeCastScratch3d::default();
        scratch.order_by_body = true;
        let mut best = self
            .cast_shape_with_scratch(shape, start, delta, f, &mut scratch, |_| true)?
            .map(|h| UnifiedShapeCastHit3d {
                target: QueryTarget3d::RigidBody(h.body),
                fraction: h.precise_fraction,
                witness_query: h.witness_query,
                witness_target: h.witness_target,
                contact_normal: h.contact_normal,
                shape_id: h.shape,
            });
        let a = Transform3 {
            p: Vec3::ZERO,
            q: rotation(start.q)?,
        };
        let origin = start.p.to_dvec3();
        let point =
            |v: DVec3| P::from_dvec3(DVec3::new(origin.x + v.x, origin.y + v.y, origin.z + v.z));
        self.filtered_links(start.p, f, |id, c, t, relative| {
            let target = QueryTarget3d::ArticulationLink(id);
            geom::visit_wide_cast_hits_3d(
                shape,
                a,
                delta,
                Vec3::ZERO,
                &c.desc.shape,
                relative,
                t.q,
                self.s.config.simd_mode,
                |h| {
                    if best.is_none_or(|old| {
                        (h.precise_fraction, target, c.id)
                            < (old.fraction, old.target, old.shape_id)
                    }) {
                        best = Some(UnifiedShapeCastHit3d {
                            target,
                            fraction: h.precise_fraction,
                            witness_query: point(h.precise_witnesses[0]),
                            witness_target: point(h.precise_witnesses[1]),
                            contact_normal: h.contact_normal,
                            shape_id: c.id,
                        });
                    }
                },
            );
        })?;
        Ok(best)
    }
}
