//! Link queries return generational link handles and preserve rigid query types.
use super::*;
enum LinkSearch {
    Area(Aabb3),
    Ray(Vec3, f64),
}
fn sweep_area<P: WorldPos3>(origin: P, shape: &Shape3d, t: Transform3, delta: Vec3) -> Aabb3 {
    let b = shape.compute_aabb(t);
    let start = origin.to_dvec3();
    Aabb3::from_f64_offset(b, start).union(Aabb3::from_f64_offset(b, start.offset(delta)))
}
type LinkRayHit<P> = (UnifiedRayHit3d<P>, Option<u32>, u32);
impl<P: WorldPos3> QueryContext3d<'_, P> {
    /// Closest ray hit on a link, with witnesses in world coordinates.
    pub fn cast_ray_articulation(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
    ) -> Res<Option<(ArticulationLinkId, geom::ShapeRayHit3d)>> {
        finite(ray.origin.is_finite() && ray.dir.is_finite() && ray.max_t.is_finite())?;
        check(ray.dir != Vec3::ZERO && ray.max_t >= 0.)?;
        let hit = self.ray_links(
            ray.origin.to_dvec3(),
            ray.dir,
            ray.max_t as f64,
            filter.into(),
        )?;
        Ok(
            hit.and_then(|(hit, triangle_index, subshape_id)| match hit.target {
                QueryTarget3d::ArticulationLink(id) => Some((
                    id,
                    geom::ShapeRayHit3d {
                        t: hit.t as f32,
                        point: hit.point.to_dvec3().sub_to_f32(DVec3::ZERO),
                        normal: hit.normal,
                        back_face: hit.back_face,
                        triangle_index,
                        subshape_id,
                    },
                )),
                _ => None,
            }),
        )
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
        finite(valid_pos(start.p))?;
        self.filtered_links(
            start.p.to_dvec3(),
            LinkSearch::Area(sweep_area(start.p, shape, a, delta)),
            filter.into(),
            |id, c, t, relative| {
                geom::visit_wide_cast_hits_3d(
                    shape,
                    a,
                    delta,
                    Vec3::ZERO,
                    &c.desc.shape,
                    relative,
                    t.q,
                    self.s.config.simd_mode,
                    |hit| {
                        if best.is_none_or(|(old_id, old)| {
                            (hit.precise_fraction, id) < (old.precise_fraction, old_id)
                        }) {
                            best = Some((id, hit));
                        }
                    },
                );
            },
        )?;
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
        finite(valid_pos(start.p))?;
        self.filtered_links(
            start.p.to_dvec3(),
            LinkSearch::Area(sweep_area(start.p, shape, a, Vec3::ZERO)),
            filter.into(),
            |id, c, t, _| {
                let b = &c.desc.shape;
                if geom::overlap_shape_3d(shape, a, b, t, self.s.config.simd_mode) {
                    out.push(id);
                }
            },
        )?;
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
    /// True when the ray struck the reverse side of a surface or exited a convex solid.
    pub back_face: bool,
    /// Collider identity, including link callback handles.
    pub shape_id: ShapeId,
    /// Whether the hit collider is a sensor.
    pub is_sensor: bool,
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
    /// Whether the hit collider is a sensor.
    pub is_sensor: bool,
}
impl<'a, P: WorldPos3> QueryContext3d<'a, P> {
    /// Resolve a live link collider in constant time, including its generation.
    pub fn articulation_shape(&self, id: ShapeId) -> Option<(ArticulationLinkId, &'a ShapeDesc3d)> {
        let (tree, c) = match self.links {
            LinkView::Live(t) => {
                let &(i, j) = t.link_indices.get(id.index as usize)?;
                let e = t.entries.get(i)?;
                if e.quarantined {
                    return None;
                }
                (e.id, e.shapes.get(j)?)
            }
            LinkView::Frozen(t) => {
                let (tree, _, c, _) = t.poses.get(id.index as usize)?.as_ref()?;
                (*tree, c)
            }
        };
        (c.id == id).then_some((ArticulationLinkId(tree, c.link), &c.desc))
    }
    /// Visit link shapes overlapping a world-space AABB. Poses are relative to origin.
    pub fn visit_articulation_shapes_in_aabb<'f>(
        &self,
        origin: P,
        area: Aabb3,
        filter: impl Into<QueryFilter3d<'f>>,
        visit: impl FnMut(ArticulationLinkId, ShapeId, &ShapeDesc3d, Transform3),
    ) -> Res {
        finite(valid_pos(origin) && area.min.is_finite() && area.max.is_finite())?;
        check(area.intersects(area))?;
        self.visit_link_area(origin, area, filter.into().validated()?, visit)
    }
    fn filtered_links(
        &self,
        origin: DVec3,
        search: LinkSearch,
        f: QueryFilter3d<'_>,
        mut visit: impl FnMut(ArticulationLinkId, &Collider, Transform3, DVec3),
    ) -> Res {
        if f.body_types & 4 == 0 {
            return Ok(());
        }
        let trees = &self.links;
        let mut error = None;
        let mut test = |index: u32| {
            if !trees.live(index) {
                return;
            }
            let (id, base, c, frame) = match trees.get(index) {
                Ok(v) => v,
                Err(err) => {
                    error = Some(err);
                    return;
                }
            };
            if !f.sensor_mode.accepts(c.desc.is_sensor)
                || f.excluded_bodies.contains(&id.body())
                || f.exclude_body == Some(id.body())
                || Some(c.id) == f.exclude_shape
                || !f.collision.matches(c.desc.filter)
            {
                return;
            }
            let local = c.desc.local_transform;
            let relative =
                compensated_offset2_3d(base.to_dvec3(), frame.p, frame.q.rotate(local.p), origin);
            let t = Transform3 {
                p: relative.sub_to_f32(DVec3::ZERO),
                q: frame.q * local.q,
            };
            visit(ArticulationLinkId(id, c.link), c, t, relative);
        };
        match search {
            LinkSearch::Area(a) => {
                trees
                    .bvh()
                    .query_aabb_with(a, f.collision, self.s.config.simd_mode, test)
            }
            LinkSearch::Ray(dir, mut limit) => query::visit_bvh4_ray_f64(
                trees.bvh(),
                origin,
                dir,
                f.collision,
                self.s.config.simd_mode,
                &mut limit,
                &mut false,
                |leaf, _, _, _| test(leaf.leaf_id),
            ),
        }
        error.map_or(Ok(()), Err)
    }

    pub(in crate::world) fn visit_link_area(
        &self,
        origin: P,
        area: Aabb3,
        f: QueryFilter3d<'_>,
        mut visit: impl FnMut(ArticulationLinkId, ShapeId, &ShapeDesc3d, Transform3),
    ) -> Res {
        self.filtered_links(
            origin.to_dvec3(),
            LinkSearch::Area(area),
            f,
            |id, c, t, _| visit(id, c.id, &c.desc, t),
        )
    }

    /// Replace output with unique rigid and link owners in canonical order.
    pub fn query_aabb_all_targets<'f>(
        &self,
        a: Aabb3,
        f: impl Into<QueryFilter3d<'f>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        let f = f.into();
        self.collect_query_aabb(a, f, out, |id, _| QueryTarget3d::RigidBody(id))?;
        self.filtered_links(DVec3::ZERO, LinkSearch::Area(a), f, |id, _, _, _| {
            out.push(QueryTarget3d::ArticulationLink(id))
        })?;
        out.sort_unstable();
        out.dedup();
        Ok(())
    }
    /// Replace output with unique owners whose solids contain the point.
    pub fn overlap_point_all_targets<'f>(
        &self,
        p: P,
        f: impl Into<QueryFilter3d<'f>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        let f = f.into();
        self.collect_overlap_point(p, f, out, |id, _| QueryTarget3d::RigidBody(id))?;
        self.visit_link_area(
            p,
            p.conservative_world_aabb(Aabb3::new(Vec3::ZERO, Vec3::ZERO)),
            f,
            |id, _, d, t| {
                if geom::point_in_shape_3d(&d.shape, t, Vec3::ZERO) {
                    out.push(QueryTarget3d::ArticulationLink(id));
                }
            },
        )?;
        out.sort_unstable();
        out.dedup();
        Ok(())
    }
    /// Replace output with unique owners intersecting a convex query shape.
    pub fn overlap_shape_all_targets<'f>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        f: impl Into<QueryFilter3d<'f>>,
        out: &mut Vec<QueryTarget3d>,
    ) -> Res {
        let t = t.into();
        let f = f.into();
        self.collect_overlap_shape(a, t, f, out, |id, _| QueryTarget3d::RigidBody(id))?;
        let ta = Transform3 {
            p: Vec3::ZERO,
            q: rotation(t.q)?,
        };
        self.visit_link_area(
            t.p,
            sweep_area(t.p, a, ta, Vec3::ZERO),
            f,
            |id, _, d, tb| {
                if geom::overlap_shape_3d(a, ta, &d.shape, tb, self.s.config.simd_mode) {
                    out.push(QueryTarget3d::ArticulationLink(id));
                }
            },
        )?;
        out.sort_unstable();
        out.dedup();
        Ok(())
    }
    /// Cast against all targets, breaking equal times by owner then collider. Links use the dynamic mask.
    pub fn cast_ray_all_targets<'f>(
        &self,
        ray: Ray3d,
        filter: impl Into<QueryFilter3d<'f>>,
    ) -> Res<Option<UnifiedRayHit3d<P>>> {
        self.cast_ray_f64_all_targets(ray.origin.to_dvec3(), ray.dir, f64::from(ray.max_t), filter)
    }
    /// Cast a global ray against rigid bodies and links. The ray parameter and
    /// world-space reconstruction stay in double precision, including long casts.
    /// Exact ties use target identity followed by shape identity.
    pub fn cast_ray_f64_all_targets<'f>(
        &self,
        origin: DVec3,
        dir: Vec3,
        max_t: f64,
        filter: impl Into<QueryFilter3d<'f>>,
    ) -> Res<Option<UnifiedRayHit3d<P>>> {
        let f = filter.into();
        let mut best: Option<UnifiedRayHit3d<P>> = None;
        fn record_unified<P: WorldPos3>(
            best: &mut Option<UnifiedRayHit3d<P>>,
            h: UnifiedRayHit3d<P>,
        ) {
            if best
                .as_ref()
                .is_none_or(|old| (h.t, h.target, h.shape_id) < (old.t, old.target, old.shape_id))
            {
                *best = Some(h);
            }
        }
        self.cast_ray_f64_with_control(origin, dir, max_t, f, |h| {
            record_unified(
                &mut best,
                UnifiedRayHit3d {
                    target: QueryTarget3d::RigidBody(h.body_id),
                    t: h.t,
                    point: h.point,
                    normal: h.normal,
                    started_inside: h.started_inside,
                    back_face: h.back_face,
                    shape_id: h.shape_id,
                    is_sensor: self.s.shape(h.shape_id).is_ok_and(|s| s.data().is_sensor),
                    user_data: h.user_data,
                },
            );
            CastControl3d::Clip(h.t)
        })?;
        if let Some((hit, _, _)) = self.ray_links(origin, dir, best.map_or(max_t, |h| h.t), f)? {
            record_unified(&mut best, hit);
        }
        Ok(best)
    }
    fn ray_links(
        &self,
        origin: DVec3,
        dir: Vec3,
        max_t: f64,
        f: QueryFilter3d<'_>,
    ) -> Res<Option<LinkRayHit<P>>> {
        let mut best: Option<LinkRayHit<P>> = None;
        let record = |best: &mut Option<LinkRayHit<P>>, h: UnifiedRayHit3d<P>, triangle, sub| {
            if best.is_none_or(|(old, _, _)| {
                (h.t, h.target, h.shape_id) < (old.t, old.target, old.shape_id)
            }) {
                *best = Some((h, triangle, sub));
            }
        };
        let ray_opts = RayCastOptions3d {
            back_face_mode: f.back_face_mode,
            treat_convex_as_solid: f.treat_convex_as_solid,
        };
        let fallback_normal = -query::dir_unit(dir);
        self.filtered_links(
            origin,
            LinkSearch::Ray(dir, max_t),
            f,
            |id, c, tf, relative| {
                let cur_limit = best.map_or(max_t, |(old, _, _)| old.t);
                let target = QueryTarget3d::ArticulationLink(id);
                let local = Transform3 {
                    p: Vec3::ZERO,
                    q: tf.q,
                };
                let exact = match c.desc.shape.baked() {
                    Shape3d::Box(cube) if tf.q == Quat::IDENTITY => {
                        Some(Aabb3::new(-cube.half_extents, cube.half_extents))
                    }
                    _ => None,
                };
                let bounds = exact.unwrap_or_else(|| c.desc.shape.compute_aabb(local));
                let Some((entry, enter_n, exit, exit_n, inside)) =
                    query::slab_interval(DVec3::ZERO, dir, cur_limit, relative, bounds)
                else {
                    return;
                };
                if exact.is_some() {
                    let (t, normal, started_inside, back_face) = if inside {
                        if f.treat_convex_as_solid {
                            (
                                0.0,
                                if enter_n == Vec3::ZERO {
                                    fallback_normal
                                } else {
                                    enter_n
                                },
                                true,
                                false,
                            )
                        } else if exit <= cur_limit {
                            (exit, exit_n, true, true)
                        } else {
                            return;
                        }
                    } else {
                        (
                            entry,
                            if enter_n == Vec3::ZERO {
                                fallback_normal
                            } else {
                                enter_n
                            },
                            false,
                            false,
                        )
                    };
                    record(
                        &mut best,
                        UnifiedRayHit3d {
                            target,
                            t,
                            point: P::from_dvec3(origin + dir.to_dvec3() * t),
                            normal,
                            started_inside,
                            back_face,
                            shape_id: c.id,
                            is_sensor: c.desc.is_sensor,
                            user_data: c.desc.user_data,
                        },
                        None,
                        0,
                    );
                    return;
                }
                // Back off in the local frame only after the exact range test.
                let span = bounds.max - bounds.min;
                let radius = max_f32(span.x, max_f32(span.y, span.z));
                let speed = dir.abs();
                let max_speed = max_f32(speed.x, max_f32(speed.y, speed.z));
                let offset = if inside {
                    0.0
                } else {
                    max_f64(
                        0.,
                        entry - f64::from(radius * (16. * f32::EPSILON)) / f64::from(max_speed),
                    )
                };
                let along = |t| {
                    DVec3::new(
                        f64::from(dir.x) * t,
                        f64::from(dir.y) * t,
                        f64::from(dir.z) * t,
                    )
                };
                let ray = Ray3d {
                    origin: along(offset).sub_to_f32(relative),
                    dir,
                    max_t: min_f32(((cur_limit - offset) as f32).next_up(), f32::MAX),
                };
                if let Some(h) = geom::raycast_shape_3d_with_options(
                    &c.desc.shape,
                    local,
                    ray,
                    ray_opts,
                    self.s.config.simd_mode,
                ) {
                    let t = offset + f64::from(h.t);
                    if t > cur_limit {
                        return;
                    }
                    let d = along(t);
                    record(
                        &mut best,
                        UnifiedRayHit3d {
                            target,
                            t,
                            point: P::from_dvec3(DVec3::new(
                                origin.x + d.x,
                                origin.y + d.y,
                                origin.z + d.z,
                            )),
                            normal: h.normal,
                            started_inside: inside
                                && (!f.treat_convex_as_solid || t == 0.)
                                && geom::point_in_shape_3d(&c.desc.shape, local, ray.origin),
                            back_face: h.back_face,
                            shape_id: c.id,
                            is_sensor: c.desc.is_sensor,
                            user_data: c.desc.user_data,
                        },
                        h.triangle_index,
                        h.subshape_id,
                    );
                }
            },
        )?;
        Ok(best)
    }
    /// Sweep a convex shape against all targets. Equal fractions use owner then collider order.
    /// Supply a double-precision start pose in a hybrid world to preserve both world witnesses.
    pub fn cast_shape_all_targets<'f>(
        &self,
        shape: &Shape3d,
        start: impl Into<BodyPose3d<P>>,
        delta: Vec3,
        filter: impl Into<QueryFilter3d<'f>>,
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
                is_sensor: self.s.shape(h.shape).is_ok_and(|s| s.data().is_sensor),
            });
        let a = Transform3 {
            p: Vec3::ZERO,
            q: rotation(start.q)?,
        };
        let origin = start.p.to_dvec3();
        let point =
            |v: DVec3| P::from_dvec3(DVec3::new(origin.x + v.x, origin.y + v.y, origin.z + v.z));
        self.filtered_links(
            origin,
            LinkSearch::Area(sweep_area(start.p, shape, a, delta)),
            f,
            |id, c, t, relative| {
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
                                is_sensor: c.desc.is_sensor,
                            });
                        }
                    },
                );
            },
        )?;
        Ok(best)
    }
}

type CapturedCollider<P> = (ArticulationId, P, Collider, Res<Transform3>);
#[derive(Clone, Default)]
pub(in crate::world) struct LinkSnapshot<P> {
    tree: Arc<Bvh4Tree3d>,
    poses: Vec<Option<CapturedCollider<P>>>,
}
impl<P: WorldPos3> LinkSnapshot<P> {
    pub(in crate::world) fn capture(&mut self, t: &Trees<P>) {
        self.tree = t.link_bvh.clone();
        self.poses.clear();
        self.poses.resize(t.shape_owners.len(), None);
        for e in t.entries.iter().filter(|e| !e.quarantined) {
            for c in e.shapes.iter() {
                self.poses[c.id.index as usize] =
                    Some((e.id, e.origin, c.clone(), e.tree.link_world_pose(c.link)));
            }
        }
    }
}
pub(in crate::world) enum LinkView<'a, P> {
    Live(&'a Trees<P>),
    Frozen(&'a LinkSnapshot<P>),
}
impl<P: WorldPos3> LinkView<'_, P> {
    fn live(&self, index: u32) -> bool {
        match self {
            Self::Live(t) => t
                .link_indices
                .get(index as usize)
                .and_then(|&(i, _)| t.entries.get(i))
                .is_some_and(|e| !e.quarantined),
            Self::Frozen(t) => t.poses.get(index as usize).is_some_and(Option::is_some),
        }
    }
    fn bvh(&self) -> &Bvh4Tree3d {
        match self {
            Self::Live(t) => &t.link_bvh,
            Self::Frozen(t) => &t.tree,
        }
    }
    pub(in crate::world) fn owner(&self, id: ShapeId) -> Option<BodyId> {
        match self {
            Self::Live(t) => self.live(id.index).then(|| t.collider_body(id)).flatten(),
            Self::Frozen(t) => {
                let (tree, _, c, _) = t.poses.get(id.index as usize)?.as_ref()?;
                (c.id == id).then(|| tree.body())
            }
        }
    }
    fn get(&self, index: u32) -> Res<(ArticulationId, P, &Collider, Transform3)> {
        match self {
            Self::Live(t) => {
                let (i, j) = t.link_indices[index as usize];
                let e = &t.entries[i];
                let c = &e.shapes[j];
                Ok((e.id, e.origin, c, e.tree.link_world_pose(c.link)?))
            }
            Self::Frozen(t) => {
                let (id, p, c, tf) = t.poses[index as usize].as_ref().ok_or(BAD)?;
                Ok((*id, *p, c, (*tf)?))
            }
        }
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Visit all live (non-quarantined) articulation link shapes regardless of collision filter.
    pub fn visit_articulation_shapes(
        &self,
        mut f: impl FnMut(ShapeId, ArticulationLinkId, &ShapeDesc3d),
    ) {
        for e in &self.s.trees.entries {
            if e.quarantined {
                continue;
            }
            for c in e.shapes.iter() {
                f(c.id, ArticulationLinkId(e.id, c.link), &c.desc);
            }
        }
    }
}
