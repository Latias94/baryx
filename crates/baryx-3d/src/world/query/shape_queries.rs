use super::*;
impl<P> BodyPose3d<P> {
    /// Constructs a pose validated at query submission.
    pub fn new(p: P, q: Quat) -> Self {
        Self { p, q }
    }
}
impl From<Transform3> for BodyPose3d<Vec3> {
    fn from(t: Transform3) -> Self {
        Self::new(t.p, t.q)
    }
}
/// A cast or contact sample in world position precision.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct WorldShapeCastHit3d<P = Vec3> {
    /// Target body.
    pub body: BodyId,
    /// Target instance.
    pub shape: ShapeId,
    /// Surface primitive ID.
    pub subshape: u32,
    /// Contact feature.
    pub feature: FeatureId3d,
    /// Terrain material, zero for untagged surfaces.
    pub material: u16,
    /// Fraction of the whole displacement.
    pub fraction: f32,
    /// World point on the query.
    pub witness_query: P,
    /// World point on the target.
    pub witness_target: P,
    /// Separating direction toward the query.
    pub contact_normal: Vec3,
    /// Supporting surface direction.
    pub surface_normal: Vec3,
    /// Signed gap in meters.
    pub separation: f32,
    /// Convergence or initial contact status.
    pub status: ShapeCastStatus,
    /// Reverse side of an oriented surface.
    pub back_face: bool,
}
fn sample<P: WorldPos3>(p: P, sh: &ShapeSlot3d, h: ShapeCastHit3d) -> WorldShapeCastHit3d<P> {
    let material = match sh.data().shape.baked() {
        Shape3d::HeightField(grid) => grid
            .decode_subshape_id(h.subshape)
            .map_or(0, |(x, z, _)| grid.cell_material(x, z)),
        _ => 0,
    };
    WorldShapeCastHit3d {
        body: sh.owner,
        shape: sh.id,
        subshape: h.subshape,
        feature: h.feature,
        material,
        fraction: h.fraction,
        witness_query: p.add_f32(h.witness_query),
        witness_target: p.add_f32(h.witness_target),
        contact_normal: h.contact_normal,
        surface_normal: h.surface_normal,
        separation: h.separation,
        status: h.status,
        back_face: h.back_face,
    }
}
/// Nearest boundary in the world's position precision.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct WorldPointProjection3d<P = Vec3> {
    /// Target body.
    pub body: BodyId,
    /// Target instance.
    pub shape: ShapeId,
    /// Surface primitive ID.
    pub subshape: u32,
    /// Projected point.
    pub point: P,
    /// Outward unit normal.
    pub normal: Vec3,
    /// Unsigned distance to boundary.
    pub distance: f32,
    /// Input lies inside a solid.
    pub inside: bool,
}
/// Reusable workspace for a moving query. Flush once across all instances.
#[derive(Default)]
pub struct ContactCollector3d {
    edges: InternalEdgeRemovingCollector3d,
    hits: Vec<ShapeCastHit3d>,
}
fn start<P: WorldPos3>(a: &Shape3d, t: BodyPose3d<P>) -> Res<Transform3> {
    a.validate()?;
    check(!a.is_concave())?;
    finite(valid_pos(t.p))?;
    Ok(Transform3 {
        p: Vec3::ZERO,
        q: rotation(t.q)?,
    })
}
impl<P: WorldPos3> World3dCore<P> {
    /// Linear convex sweep over the entire displacement.
    pub fn cast_shape(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_shape_with_collector(a, t, d, f, |_| true)
    }
    /// Reject individual hits, including triangles of the same mesh, during traversal.
    pub fn cast_shape_with_collector(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d>,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_filtered(a, t.into(), d, Vec3::ZERO, f.into(), accept)
    }
    /// Sweep with a world rotation vector in radians about the query origin.
    pub fn cast_shape_nonlinear(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_filtered(a, t.into(), d, angular, f.into(), |_| true)
    }
    fn cast_filtered(
        &self,
        a: &Shape3d,
        t: BodyPose3d<P>,
        d: Vec3,
        angular: Vec3,
        f: QueryFilter3d,
        mut accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        let ta = start(a, t)?;
        finite(d.is_finite() && angular.length_squared().is_finite())?;
        let mut bounds = a.compute_aabb(ta);
        if angular != Vec3::ZERO {
            let r = Vec3::splat(bounds.min.abs().max(bounds.max.abs()).length());
            bounds = Aabb3::new(-r, r);
        }
        let area =
            t.p.conservative_world_aabb(bounds.union(Aabb3::new(bounds.min + d, bounds.max + d)));
        finite(area.min.is_finite() && area.max.is_finite())?;
        let mut best = None;
        let mut result = None;
        self.visit(area, f.validated()?, true, |sh, b| {
            let desc = sh.data();
            geom::visit_cast_hits_3d(
                a,
                ta,
                d,
                angular,
                &desc.shape,
                pose(b, t.p, desc),
                1.,
                64,
                self.s.config.simd_mode,
                |mut hit| {
                    hit.target_id = sh.id.raw();
                    let world = sample(t.p, sh, hit);
                    if accept(&world)
                        && best
                            .as_ref()
                            .is_none_or(|old| geom::cmp_cast_hit_3d(&hit, old).is_lt())
                    {
                        best = Some(hit);
                        result = Some(world);
                    }
                },
            );
        });
        Ok(result)
    }
    /// Gather predictive and penetrating manifold points, removing hidden internal edges.
    pub fn collide_shape(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        margin: f32,
        f: impl Into<QueryFilter3d>,
        out: &mut Vec<WorldShapeCastHit3d<P>>,
    ) -> Res {
        self.collide_shape_with_collector(a, t, margin, f, &mut ContactCollector3d::default(), out)
    }
    /// Reuse contact scratch across queries to avoid allocations after warm-up.
    pub fn collide_shape_with_collector(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        margin: f32,
        f: impl Into<QueryFilter3d>,
        scratch: &mut ContactCollector3d,
        out: &mut Vec<WorldShapeCastHit3d<P>>,
    ) -> Res {
        let t = t.into();
        let ta = start(a, t)?;
        finite(margin.is_finite())?;
        check(margin >= 0.)?;
        let bounds = a.compute_aabb(ta);
        let pad = Vec3::splat(margin);
        let area =
            t.p.conservative_world_aabb(Aabb3::new(bounds.min - pad, bounds.max + pad));
        self.visit(area, f.into().validated()?, true, |sh, b| {
            let desc = sh.data();
            let tb = pose(b, t.p, desc);
            geom::manifold::visit_contact_patches_3d(
                a,
                ta,
                &desc.shape,
                tb,
                margin,
                self.s.config.simd_mode,
                |sub, m, n| {
                    for i in 0..m.point_count as usize {
                        if let Some(mut hit) = ShapeCastHit3d::from_manifold(&m, i, ta, tb, sub) {
                            hit.target_id = sh.id.raw();
                            hit.surface_normal = -n;
                            let mat = sample(t.p, sh, hit).material;
                            let layer = desc.filter.memberships;
                            if hit.contact_normal.dot(-n) < 0.99999 {
                                scratch.edges.add_edge(hit, mat, layer)
                            } else {
                                scratch.edges.add_face(hit, mat, layer)
                            }
                        }
                    }
                },
            );
        });
        scratch
            .edges
            .flush((bounds.max - bounds.min).length() * 0.5, &mut scratch.hits);
        out.clear();
        for &hit in &scratch.hits {
            out.push(sample(
                t.p,
                self.s.by_index((hit.target_id >> 32) as u32),
                hit,
            ));
        }
        Ok(())
    }
    /// Gather touching or penetrating shapes in handle order.
    pub fn overlap_shape(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        f: impl Into<QueryFilter3d>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        let t = t.into();
        let ta = start(a, t)?;
        let f = f.into().validated()?;
        out.clear();
        self.visit(
            t.p.conservative_world_aabb(a.compute_aabb(ta)),
            f,
            true,
            |sh, b| {
                let desc = sh.data();
                if geom::overlap_shape_3d(
                    a,
                    ta,
                    &desc.shape,
                    pose(b, t.p, desc),
                    self.s.config.simd_mode,
                ) {
                    out.push(sh.id)
                }
            },
        );
        out.sort_unstable();
        Ok(())
    }
    /// Nearest boundary within a finite search radius.
    pub fn project_point(
        &self,
        p: P,
        radius: f32,
        f: impl Into<QueryFilter3d>,
    ) -> Res<Option<WorldPointProjection3d<P>>> {
        finite(valid_pos(p) && radius.is_finite())?;
        check(radius >= 0.)?;
        let pad = Vec3::splat(radius);
        let mut best = None;
        self.visit(
            p.conservative_world_aabb(Aabb3::new(-pad, pad)),
            f.into().validated()?,
            true,
            |sh, b| {
                let desc = sh.data();
                let x = geom::project_point_3d(
                    &desc.shape,
                    pose(b, p, desc),
                    Vec3::ZERO,
                    self.s.config.simd_mode,
                );
                if x.distance <= radius
                    && best.as_ref().is_none_or(|old: &WorldPointProjection3d<P>| {
                        (x.distance, sh.id, x.subshape) < (old.distance, old.shape, old.subshape)
                    })
                {
                    best = Some(WorldPointProjection3d {
                        body: sh.owner,
                        shape: sh.id,
                        subshape: x.subshape,
                        point: p.add_f32(x.point),
                        normal: x.normal,
                        distance: x.distance,
                        inside: x.inside,
                    });
                }
            },
        );
        Ok(best)
    }
}
