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
        for e in &self.s.trees.entries {
            for c in e.shapes.iter().filter(|c| filter.matches(c.desc.filter)) {
                let mut t = e.tree.link_world_pose(c.link)? * c.desc.local_transform;
                t.p += e.origin.sub_to_f32(origin);
                visit(ArticulationLinkId(e.id, c.link), &c.desc.shape, t);
            }
        }
        Ok(())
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
