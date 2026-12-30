use super::*;
impl<P: WorldPos3> World3dCore<P> {
    /// Replace the output with exact shape AABB overlaps in handle order.
    pub fn query_aabb<'a>(
        &self,
        a: Aabb3,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.query_context().query_aabb(a, f, out)
    }
    /// Replace output with instances containing a point.
    pub fn overlap_point<'a>(
        &self,
        p: P,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.query_context().overlap_point(p, f, out)
    }
    /// Cast a single-precision world ray.
    pub fn cast_ray<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.query_context().cast_ray(ray, f)
    }
    /// Cast a global ray, clipping at each chunk in double precision.
    pub fn cast_ray_f64<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.query_context().cast_ray_f64(o, dir, max_t, f)
    }
    /// Reject individual ray hits, including primitives of the same instance.
    pub fn cast_ray_with_collector<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.query_context().cast_ray_with_collector(ray, f, accept)
    }
    /// Visit global ray intersections before selecting the nearest accepted hit.
    pub fn cast_ray_f64_with_collector<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.query_context()
            .cast_ray_f64_with_collector(o, dir, max_t, f, accept)
    }
    /// Cast a single-precision ray with explicit BVH pruning and early-out control.
    pub fn cast_ray_with_control<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
        on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        self.query_context().cast_ray_with_control(ray, f, on_hit)
    }
    /// Cast a global `f64` ray with explicit BVH pruning (`Clip`) and AnyHit (`Stop`) control.
    pub fn cast_ray_f64_with_control<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
        on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        self.query_context()
            .cast_ray_f64_with_control(o, dir, max_t, f, on_hit)
    }
    /// Linear convex sweep over the entire displacement.
    pub fn cast_shape<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context().cast_shape(a, t, d, f)
    }
    /// Linear convex sweep honoring extra convex radius, active-edge movement direction, and back-face mode.
    pub fn cast_shape_with_options<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        options: ShapeQueryOptions3d,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_with_options(a, t, d, f, options)
    }
    /// Reject individual hits, including triangles of the same mesh, before internal-edge removal.
    pub fn cast_shape_with_collector<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_with_collector(a, t, d, f, accept)
    }
    /// Filter a linear sweep, reusing storage for accepted hits beyond the inline buffer.
    /// The predicate runs once per raw hit, before internal-edge removal.
    pub fn cast_shape_with_scratch<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        scratch: &mut ShapeCastScratch3d,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_with_scratch(a, t, d, f, scratch, accept)
    }
    /// Sweep with a world rotation vector in radians about the query origin.
    pub fn cast_shape_nonlinear<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_nonlinear(a, t, d, angular, f)
    }
    /// Rotating sweep honoring extra convex radius, active-edge movement direction, and back-face mode.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape_nonlinear_with_options<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        options: ShapeQueryOptions3d,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_nonlinear_with_options(a, t, d, angular, f, options)
    }
    /// Reject individual primitives during a rotating sweep, before internal-edge removal.
    pub fn cast_shape_nonlinear_with_collector<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_nonlinear_with_collector(a, t, d, angular, f, accept)
    }
    /// Filter a rotating sweep, reusing the same storage as a linear sweep.
    /// The predicate runs once per raw hit, before internal-edge removal.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape_nonlinear_with_scratch<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        scratch: &mut ShapeCastScratch3d,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_nonlinear_with_scratch(a, t, d, angular, f, scratch, accept)
    }
    /// Gather predictive and penetrating manifold points, removing hidden internal edges.
    pub fn collide_shape<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        margin: f32,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<WorldShapeCastHit3d<P>>,
    ) -> Res {
        self.query_context().collide_shape(a, t, margin, f, out)
    }
    /// Reuse contact scratch across queries to avoid allocations after warm-up.
    pub fn collide_shape_with_collector<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        margin: f32,
        f: impl Into<QueryFilter3d<'a>>,
        scratch: &mut ContactCollector3d,
        out: &mut Vec<WorldShapeCastHit3d<P>>,
    ) -> Res {
        self.query_context()
            .collide_shape_with_collector(a, t, margin, f, scratch, out)
    }
    /// Gather contacts honoring extra convex radius, active-edge movement direction, and back-face mode.
    #[allow(clippy::too_many_arguments)]
    pub fn collide_shape_with_options<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        margin: f32,
        f: impl Into<QueryFilter3d<'a>>,
        options: ShapeQueryOptions3d,
        scratch: &mut ContactCollector3d,
        out: &mut Vec<WorldShapeCastHit3d<P>>,
    ) -> Res {
        self.query_context()
            .collide_shape_with_options(a, t, margin, f, options, scratch, out)
    }
    /// Gather touching or penetrating shapes in handle order.
    pub fn overlap_shape<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.query_context().overlap_shape(a, t, f, out)
    }
    /// Nearest boundary within a search radius (infinity is unbounded) (best-first BVH pruned, zero alloc).
    pub fn project_point<'a>(
        &self,
        p: P,
        radius: f32,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldPointProjection3d<P>>> {
        self.query_context().project_point(p, radius, f)
    }
}
impl<P: WorldPos3> ReadOnlyQuerySnapshot3d<P> {
    /// Replace the output with exact shape AABB overlaps in handle order.
    pub fn query_aabb<'a>(
        &self,
        a: Aabb3,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.query_context().query_aabb(a, f, out)
    }
    /// Replace output with instances containing a point.
    pub fn overlap_point<'a>(
        &self,
        p: P,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.query_context().overlap_point(p, f, out)
    }
    /// Cast a single-precision world ray.
    pub fn cast_ray<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.query_context().cast_ray(ray, f)
    }
    /// Cast a global ray, clipping at each chunk in double precision.
    pub fn cast_ray_f64<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.query_context().cast_ray_f64(o, dir, max_t, f)
    }
    /// Reject individual ray hits, including primitives of the same instance.
    pub fn cast_ray_with_collector<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.query_context().cast_ray_with_collector(ray, f, accept)
    }
    /// Visit global ray intersections before selecting the nearest accepted hit.
    pub fn cast_ray_f64_with_collector<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.query_context()
            .cast_ray_f64_with_collector(o, dir, max_t, f, accept)
    }
    /// Cast a single-precision ray with explicit BVH pruning and early-out control.
    pub fn cast_ray_with_control<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
        on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        self.query_context().cast_ray_with_control(ray, f, on_hit)
    }
    /// Cast a global `f64` ray with explicit BVH pruning (`Clip`) and AnyHit (`Stop`) control.
    pub fn cast_ray_f64_with_control<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
        on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        self.query_context()
            .cast_ray_f64_with_control(o, dir, max_t, f, on_hit)
    }
    /// Linear convex sweep over the entire displacement.
    pub fn cast_shape<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context().cast_shape(a, t, d, f)
    }
    /// Linear convex sweep honoring extra convex radius, active-edge movement direction, and back-face mode.
    pub fn cast_shape_with_options<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        options: ShapeQueryOptions3d,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_with_options(a, t, d, f, options)
    }
    /// Reject individual hits, including triangles of the same mesh, before internal-edge removal.
    pub fn cast_shape_with_collector<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_with_collector(a, t, d, f, accept)
    }
    /// Filter a linear sweep, reusing storage for accepted hits beyond the inline buffer.
    /// The predicate runs once per raw hit, before internal-edge removal.
    pub fn cast_shape_with_scratch<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        scratch: &mut ShapeCastScratch3d,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_with_scratch(a, t, d, f, scratch, accept)
    }
    /// Sweep with a world rotation vector in radians about the query origin.
    pub fn cast_shape_nonlinear<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_nonlinear(a, t, d, angular, f)
    }
    /// Rotating sweep honoring extra convex radius, active-edge movement direction, and back-face mode.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape_nonlinear_with_options<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        options: ShapeQueryOptions3d,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_nonlinear_with_options(a, t, d, angular, f, options)
    }
    /// Reject individual primitives during a rotating sweep, before internal-edge removal.
    pub fn cast_shape_nonlinear_with_collector<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_nonlinear_with_collector(a, t, d, angular, f, accept)
    }
    /// Filter a rotating sweep, reusing the same storage as a linear sweep.
    /// The predicate runs once per raw hit, before internal-edge removal.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape_nonlinear_with_scratch<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
        scratch: &mut ShapeCastScratch3d,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_nonlinear_with_scratch(a, t, d, angular, f, scratch, accept)
    }
    /// Gather predictive and penetrating manifold points, removing hidden internal edges.
    pub fn collide_shape<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        margin: f32,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<WorldShapeCastHit3d<P>>,
    ) -> Res {
        self.query_context().collide_shape(a, t, margin, f, out)
    }
    /// Reuse contact scratch across queries to avoid allocations after warm-up.
    pub fn collide_shape_with_collector<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        margin: f32,
        f: impl Into<QueryFilter3d<'a>>,
        scratch: &mut ContactCollector3d,
        out: &mut Vec<WorldShapeCastHit3d<P>>,
    ) -> Res {
        self.query_context()
            .collide_shape_with_collector(a, t, margin, f, scratch, out)
    }
    /// Gather contacts honoring extra convex radius, active-edge movement direction, and back-face mode.
    #[allow(clippy::too_many_arguments)]
    pub fn collide_shape_with_options<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        margin: f32,
        f: impl Into<QueryFilter3d<'a>>,
        options: ShapeQueryOptions3d,
        scratch: &mut ContactCollector3d,
        out: &mut Vec<WorldShapeCastHit3d<P>>,
    ) -> Res {
        self.query_context()
            .collide_shape_with_options(a, t, margin, f, options, scratch, out)
    }
    /// Gather touching or penetrating shapes in handle order.
    pub fn overlap_shape<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.query_context().overlap_shape(a, t, f, out)
    }
    /// Nearest boundary within a search radius (infinity is unbounded) (best-first BVH pruned, zero alloc).
    pub fn project_point<'a>(
        &self,
        p: P,
        radius: f32,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldPointProjection3d<P>>> {
        self.query_context().project_point(p, radius, f)
    }
}
#[cfg(feature = "articulation")]
impl<P: WorldPos3> World3dCore<P> {
    /// Resolve a live link collider in constant time, including its generation.
    pub fn articulation_shape(&self, id: ShapeId) -> Option<(ArticulationLinkId, &ShapeDesc3d)> {
        self.query_context().articulation_shape(id)
    }
    /// Visit link shapes overlapping a world-space AABB. Poses are relative to origin.
    pub fn visit_articulation_shapes_in_aabb<'a>(
        &self,
        origin: P,
        area: Aabb3,
        filter: impl Into<QueryFilter3d<'a>>,
        visit: impl FnMut(ArticulationLinkId, ShapeId, &ShapeDesc3d, Transform3),
    ) -> Res {
        self.query_context()
            .visit_articulation_shapes_in_aabb(origin, area, filter, visit)
    }
    /// Closest ray hit on a link, with witnesses in world coordinates.
    pub fn cast_ray_articulation(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
    ) -> Res<Option<(ArticulationLinkId, geom::ShapeRayHit3d)>> {
        self.query_context().cast_ray_articulation(ray, filter)
    }
    /// Sweep a convex shape against links. Witnesses are relative to the cast origin.
    pub fn cast_shape_articulation(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        delta: Vec3,
        filter: CollisionFilter,
    ) -> Res<Option<(ArticulationLinkId, ShapeCastHit3d)>> {
        self.query_context()
            .cast_shape_articulation(shape, start, delta, filter)
    }
    /// Replace output with overlapping links in handle order, once per link.
    pub fn overlap_shape_articulation(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        filter: CollisionFilter,
        out: &mut Vec<ArticulationLinkId>,
    ) -> Res {
        self.query_context()
            .overlap_shape_articulation(shape, start, filter, out)
    }
    /// Replace output with unique rigid and link owners in canonical order.
    pub fn query_aabb_all_targets<'a>(
        &self,
        a: Aabb3,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        self.query_context().query_aabb_all_targets(a, f, out)
    }
    /// Replace output with unique owners whose solids contain the point.
    pub fn overlap_point_all_targets<'a>(
        &self,
        p: P,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        self.query_context().overlap_point_all_targets(p, f, out)
    }
    /// Replace output with unique owners intersecting a convex query shape.
    pub fn overlap_shape_all_targets<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        self.query_context().overlap_shape_all_targets(a, t, f, out)
    }
    /// Cast against all targets, breaking equal times by owner then collider. Links use the dynamic mask.
    pub fn cast_ray_all_targets<'a>(
        &self,
        ray: Ray3d,
        filter: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<UnifiedRayHit3d<P>>> {
        self.query_context().cast_ray_all_targets(ray, filter)
    }
    /// Cast a global ray against rigid bodies and links. The ray parameter and
    /// world-space reconstruction stay in double precision, including long casts.
    /// Exact ties use target identity followed by shape identity.
    pub fn cast_ray_f64_all_targets<'a>(
        &self,
        origin: DVec3,
        dir: Vec3,
        max_t: f64,
        filter: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<UnifiedRayHit3d<P>>> {
        self.query_context()
            .cast_ray_f64_all_targets(origin, dir, max_t, filter)
    }
    /// Sweep a convex shape against all targets. Equal fractions use owner then collider order.
    /// Supply a double-precision start pose in a hybrid world to preserve both world witnesses.
    pub fn cast_shape_all_targets<'a>(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        delta: Vec3,
        filter: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<UnifiedShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_all_targets(shape, start, delta, filter)
    }
}
#[cfg(feature = "articulation")]
impl<P: WorldPos3> ReadOnlyQuerySnapshot3d<P> {
    /// Resolve a live link collider in constant time, including its generation.
    pub fn articulation_shape(&self, id: ShapeId) -> Option<(ArticulationLinkId, &ShapeDesc3d)> {
        self.query_context().articulation_shape(id)
    }
    /// Visit link shapes overlapping a world-space AABB. Poses are relative to origin.
    pub fn visit_articulation_shapes_in_aabb<'a>(
        &self,
        origin: P,
        area: Aabb3,
        filter: impl Into<QueryFilter3d<'a>>,
        visit: impl FnMut(ArticulationLinkId, ShapeId, &ShapeDesc3d, Transform3),
    ) -> Res {
        self.query_context()
            .visit_articulation_shapes_in_aabb(origin, area, filter, visit)
    }
    /// Closest ray hit on a link, with witnesses in world coordinates.
    pub fn cast_ray_articulation(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
    ) -> Res<Option<(ArticulationLinkId, geom::ShapeRayHit3d)>> {
        self.query_context().cast_ray_articulation(ray, filter)
    }
    /// Sweep a convex shape against links. Witnesses are relative to the cast origin.
    pub fn cast_shape_articulation(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        delta: Vec3,
        filter: CollisionFilter,
    ) -> Res<Option<(ArticulationLinkId, ShapeCastHit3d)>> {
        self.query_context()
            .cast_shape_articulation(shape, start, delta, filter)
    }
    /// Replace output with overlapping links in handle order, once per link.
    pub fn overlap_shape_articulation(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        filter: CollisionFilter,
        out: &mut Vec<ArticulationLinkId>,
    ) -> Res {
        self.query_context()
            .overlap_shape_articulation(shape, start, filter, out)
    }
    /// Replace output with unique rigid and link owners in canonical order.
    pub fn query_aabb_all_targets<'a>(
        &self,
        a: Aabb3,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        self.query_context().query_aabb_all_targets(a, f, out)
    }
    /// Replace output with unique owners whose solids contain the point.
    pub fn overlap_point_all_targets<'a>(
        &self,
        p: P,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        self.query_context().overlap_point_all_targets(p, f, out)
    }
    /// Replace output with unique owners intersecting a convex query shape.
    pub fn overlap_shape_all_targets<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        self.query_context().overlap_shape_all_targets(a, t, f, out)
    }
    /// Cast against all targets, breaking equal times by owner then collider. Links use the dynamic mask.
    pub fn cast_ray_all_targets<'a>(
        &self,
        ray: Ray3d,
        filter: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<UnifiedRayHit3d<P>>> {
        self.query_context().cast_ray_all_targets(ray, filter)
    }
    /// Cast a global ray against rigid bodies and links. The ray parameter and
    /// world-space reconstruction stay in double precision, including long casts.
    /// Exact ties use target identity followed by shape identity.
    pub fn cast_ray_f64_all_targets<'a>(
        &self,
        origin: DVec3,
        dir: Vec3,
        max_t: f64,
        filter: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<UnifiedRayHit3d<P>>> {
        self.query_context()
            .cast_ray_f64_all_targets(origin, dir, max_t, filter)
    }
    /// Sweep a convex shape against all targets. Equal fractions use owner then collider order.
    /// Supply a double-precision start pose in a hybrid world to preserve both world witnesses.
    pub fn cast_shape_all_targets<'a>(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        delta: Vec3,
        filter: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<UnifiedShapeCastHit3d<P>>> {
        self.query_context()
            .cast_shape_all_targets(shape, start, delta, filter)
    }
}
