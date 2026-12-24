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
    /// Advancement time before narrowing.
    pub precise_fraction: f64,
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
    WorldShapeCastHit3d {
        body: sh.owner,
        shape: sh.id,
        subshape: h.subshape,
        feature: h.feature,
        material: material(&sh.data().shape, h.subshape),
        fraction: h.fraction,
        precise_fraction: h.precise_fraction,
        witness_query: p.add_f32(h.witness_query),
        witness_target: p.add_f32(h.witness_target),
        contact_normal: h.contact_normal,
        surface_normal: h.surface_normal,
        separation: h.separation,
        status: h.status,
        back_face: h.back_face,
    }
}
impl<P: WorldPos3> WorldRayHit3d<P> {
    /// Resolves this hit's terrain material against the world that produced it.
    /// Use before replacing the shape. A removed shape returns None.
    pub fn material(&self, world: &World3dCore<P>) -> Option<u16> {
        Some(material(
            &world.shape(self.shape_id)?.shape,
            self.subshape_id,
        ))
    }
}
fn material(shape: &Shape3d, subshape: u32) -> u16 {
    match shape.baked() {
        Shape3d::Voxels(grid) => grid
            .decode_subshape_id(subshape)
            .map_or(0, |(x, y, z, _, _)| grid.cell_material(x, y, z)),
        Shape3d::HeightField(grid) => grid
            .decode_subshape_id(subshape)
            .map_or(0, |(x, z, _)| grid.cell_material(x, z)),
        _ => 0,
    }
}
fn cast_sample<P: WorldPos3>(
    p: P,
    origin: DVec3,
    sh: &ShapeSlot3d,
    hit: ShapeCastHit3d,
) -> WorldShapeCastHit3d<P> {
    let mut world = sample(p, sh, hit);
    if size_of::<P>() == size_of::<DVec3>() {
        let point =
            |v: DVec3| P::from_dvec3(DVec3::new(origin.x + v.x, origin.y + v.y, origin.z + v.z));
        world.witness_query = point(hit.precise_witnesses[0]);
        world.witness_target = point(hit.precise_witnesses[1]);
    }
    world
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
/// Reusable spill storage for linear and rotating sweeps with more than 16 accepted hits.
#[derive(Default, Clone)]
pub struct ShapeCastScratch3d {
    pub(in crate::world) order_by_body: bool,
    spill: Vec<(ShapeCastHit3d, u16, u32)>,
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

fn primitive_overlap(a: &Shape3d, ta: Transform3, b: &Shape3d, tb: Transform3) -> Option<bool> {
    match (a.baked(), b.baked()) {
        (Shape3d::Box(a), Shape3d::Box(b)) if ta.q == Quat::IDENTITY && tb.q == Quat::IDENTITY => {
            let delta = (tb.p - ta.p).abs();
            let gap = delta - a.half_extents - b.half_extents;
            let pad = (delta + a.half_extents + b.half_extents) * (8. * f32::EPSILON);
            if gap.x > pad.x || gap.y > pad.y || gap.z > pad.z {
                Some(false)
            } else if gap.x < -pad.x && gap.y < -pad.y && gap.z < -pad.z {
                Some(true)
            } else {
                None
            }
        }
        (Shape3d::Box(b), Shape3d::Sphere(s)) => box_ball_overlap(*b, ta, *s, tb),
        (Shape3d::Sphere(s), Shape3d::Box(b)) => box_ball_overlap(*b, tb, *s, ta),
        _ => None,
    }
}

fn box_ball_overlap(b: Box3d, tb: Transform3, s: Sphere3d, ts: Transform3) -> Option<bool> {
    let h = b.half_extents;
    let p = tb.q.inv_rotate(ts.p - tb.p + ts.q.rotate(s.center)).abs();
    let offset = (p - h).max(Vec3::ZERO);
    let distance = offset.length_squared();
    let radius = s.radius * s.radius;
    // Preserve the general witness test at the contact boundary.
    let pad = 16. * f32::EPSILON * (distance + radius + (p + h).dot(offset));
    let gap = distance - radius;
    (gap.abs() > pad).then_some(gap < 0.)
}

struct AxialCapsule {
    axis: usize,
    cap: u8,
    normal: Vec3,
    speed: f64,
    tip: [f64; 3],
    radius: f64,
}

impl AxialCapsule {
    fn new(shape: &Shape3d, q: Quat, d: Vec3, angular: Vec3) -> Option<Self> {
        let Shape3d::Capsule(c) = shape.baked() else {
            return None;
        };
        if q != Quat::IDENTITY || angular != Vec3::ZERO || c.a == c.b {
            return None;
        }
        let (axis, unit, v) = match (d.x == 0., d.y == 0., d.z == 0.) {
            (false, true, true) => (0, Vec3::X, d.x),
            (true, false, true) => (1, Vec3::Y, d.y),
            (true, true, false) => (2, Vec3::Z, d.z),
            _ => return None,
        };
        let segment = c.b - c.a;
        if segment != unit * segment.dot(unit) {
            return None;
        }
        let normal = if v < 0. { unit } else { -unit };
        let cap = u8::from(c.b.dot(normal) < c.a.dot(normal));
        let tip = if cap == 0 { c.a } else { c.b };
        Some(Self {
            axis,
            cap,
            normal,
            speed: v.abs() as f64,
            tip: [tip.x as f64, tip.y as f64, tip.z as f64],
            radius: c.radius as f64,
        })
    }

    /// A leading cap within the face footprint has an exact axial contact.
    /// The general cast handles rim contacts and bodies already touching.
    fn cast(&self, cube: Box3d, delta: DVec3) -> Option<Option<ShapeCastHit3d>> {
        let k = self.axis;
        let h = [
            cube.half_extents.x,
            cube.half_extents.y,
            cube.half_extents.z,
        ]
        .map(f64::from);
        let p = [delta.x, delta.y, delta.z];
        let positive = self.normal.dot(Vec3::splat(1.)) > 0.;
        let sign = if positive { 1. } else { -1. };
        let gap = sign * (self.tip[k] - p[k]) - (h[k] + self.radius);
        let error =
            8. * f32::EPSILON as f64 * (h[k] + self.radius + p[k].abs() + self.tip[k].abs() + 1.);
        if !gap.is_finite() || gap <= error {
            return None;
        }
        if gap > self.speed + error {
            return Some(None);
        }
        for j in [(k + 1) % 3, (k + 2) % 3] {
            let dist = (self.tip[j] - p[j]).abs();
            let pad = 8. * f32::EPSILON as f64 * (h[j] + self.tip[j].abs() + p[j].abs() + 1.);
            if dist >= h[j] - pad {
                return None;
            }
        }
        let time = (gap / self.speed).next_down();
        if time > 1. {
            return None;
        }
        let mut witness = self.tip;
        witness[k] = p[k] + sign * h[k];
        let witness = DVec3::new(witness[0], witness[1], witness[2]);
        let point = witness.sub_to_f32(DVec3::ZERO);
        let mut m = Manifold3d {
            normal: -self.normal,
            point_count: 1,
            ..Manifold3d::default()
        };
        m.points[0].local_anchor_a = point;
        m.points[0].local_anchor_b = point;
        m.points[0].feature_id =
            FeatureId3d::new(4, 2 * k as u8 + u8::from(positive), self.cap, true);
        let mut hit =
            ShapeCastHit3d::from_manifold(&m, 0, Transform3::default(), Transform3::default(), 0)?;
        hit.status = ShapeCastStatus::Hit;
        hit.fraction = narrow_down_f32(time);
        hit.precise_fraction = time;
        hit.precise_witnesses = [witness; 2];
        Some(Some(hit))
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Closest hit on a triangle mesh, including scaled and streamed meshes.
    /// Other shape types do not occlude this query. Use [Self::cast_ray] for
    /// an unrestricted scene query and [Self::cast_ray_with_collector] when
    /// individual primitives may be rejected.
    pub fn cast_ray_trimesh(
        &self,
        ray: Ray3d,
        filter: impl Into<QueryFilter3d>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.cast_ray_trimesh_f64(ray.origin.to_dvec3(), ray.dir, ray.max_t as f64, filter)
    }

    /// Mesh-only closest ray with a double-precision origin and parameter limit.
    /// Equal parameters are ordered by shape handle and original triangle ID.
    pub fn cast_ray_trimesh_f64(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        filter: impl Into<QueryFilter3d>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        finite(o.is_finite() && dir.is_finite() && max_t.is_finite())?;
        check(dir.length_squared() > 0. && max_t >= 0. && max_t <= f32::MAX as f64)?;
        let area = segment(o, dir, max_t);
        finite(area.min.is_finite() && area.max.is_finite())?;
        let mut best: Option<WorldRayHit3d<P>> = None;
        self.visit(area, filter.into().validated()?, true, |sh, b| {
            let d = sh.data();
            let Shape3d::TriMesh(mesh) = d.shape.baked() else {
                return;
            };
            let origin = instance(b, d);
            let tf = Transform3 {
                p: Vec3::ZERO,
                q: b.rotation * d.local_transform.q,
            };
            let local = DVec3::new(o.x - origin.x, o.y - origin.y, o.z - origin.z);
            let limit = best.as_ref().map_or(max_t, |h| h.t);
            if let Some((t, normal, subshape_id)) =
                mesh.closest_ray_f64(tf, local, dir, limit, self.s.config.simd_mode)
                && best
                    .as_ref()
                    .is_none_or(|h| (t, sh.id, subshape_id) < (h.t, h.shape_id, h.subshape_id))
            {
                best = Some(WorldRayHit3d {
                    t,
                    normal,
                    subshape_id,
                    point: P::from_dvec3(end(o, dir, t)),
                    started_inside: false,
                    shape_id: sh.id,
                    body_id: sh.owner,
                    user_data: d.user_data,
                });
            }
        });
        Ok(best)
    }
    /// Linear convex sweep over the entire displacement.
    pub fn cast_shape(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_shape_impl(
            a,
            t.into(),
            d,
            Vec3::ZERO,
            f.into(),
            &mut ShapeCastScratch3d::default(),
            None::<fn(&WorldShapeCastHit3d<P>) -> bool>,
        )
    }
    /// Reject individual hits, including triangles of the same mesh, before internal-edge removal.
    pub fn cast_shape_with_collector(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d>,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_shape_with_scratch(a, t, d, f, &mut ShapeCastScratch3d::default(), accept)
    }
    /// Filter a linear sweep, reusing storage for accepted hits beyond the inline buffer.
    /// The predicate runs once per raw hit, before internal-edge removal.
    pub fn cast_shape_with_scratch(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d>,
        scratch: &mut ShapeCastScratch3d,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_shape_nonlinear_with_scratch(a, t, d, Vec3::ZERO, f, scratch, accept)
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
        self.cast_shape_nonlinear_with_collector(a, t, d, angular, f, |_| true)
    }
    /// Reject individual primitives during a rotating sweep, before internal-edge removal.
    pub fn cast_shape_nonlinear_with_collector(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d>,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_shape_nonlinear_with_scratch(
            a,
            t,
            d,
            angular,
            f,
            &mut ShapeCastScratch3d::default(),
            accept,
        )
    }
    /// Filter a rotating sweep, reusing the same storage as a linear sweep.
    /// The predicate runs once per raw hit, before internal-edge removal.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_shape_nonlinear_with_scratch(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        angular: Vec3,
        f: impl Into<QueryFilter3d>,
        scratch: &mut ShapeCastScratch3d,
        accept: impl FnMut(&WorldShapeCastHit3d<P>) -> bool,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_shape_impl(a, t.into(), d, angular, f.into(), scratch, Some(accept))
    }

    #[allow(clippy::too_many_arguments)]
    fn cast_shape_impl(
        &self,
        a: &Shape3d,
        t: BodyPose3d<P>,
        d: Vec3,
        angular: Vec3,
        f: QueryFilter3d,
        scratch: &mut ShapeCastScratch3d,
        mut accept: Option<impl FnMut(&WorldShapeCastHit3d<P>) -> bool>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        let ta = start(a, t)?;
        finite(d.is_finite() && angular.length_squared().is_finite())?;
        let capsule = AxialCapsule::new(a, ta.q, d, angular);
        let mut bounds = a.compute_aabb(ta);
        if angular != Vec3::ZERO {
            let r = Vec3::splat(bounds.min.abs().max(bounds.max.abs()).length());
            bounds = Aabb3::new(-r, r);
        }
        let area =
            t.p.conservative_world_aabb(bounds)
                .union(Aabb3::from_f64_offset(bounds, t.p.to_dvec3().offset(d)));
        finite(area.min.is_finite() && area.max.is_finite())?;
        const INLINE: usize = 16;
        let mut first = None;
        let mut local = None;
        let spill = &mut scratch.spill;
        spill.clear();
        let mut len = 0;
        let origin = t.p.to_dvec3();
        self.visit(area, f.validated()?, true, |sh, b| {
            let desc = sh.data();
            let target = instance(b, desc);
            let delta = DVec3::new(
                target.x - origin.x,
                target.y - origin.y,
                target.z - origin.z,
            );
            let q = b.rotation * desc.local_transform.q;
            let mut record = |mut hit: ShapeCastHit3d| {
                hit.target_id = sh.id.raw();
                if matches!(desc.shape.baked(), Shape3d::Box(_)) {
                    let n = q.inv_rotate(hit.contact_normal);
                    let v = n.abs();
                    let axis = if v.x >= v.y && v.x >= v.z {
                        Vec3::X
                    } else if v.y >= v.z {
                        Vec3::Y
                    } else {
                        Vec3::Z
                    };
                    hit.surface_normal = q.rotate(if n.dot(axis) < 0. { -axis } else { axis });
                }
                if let Some(accept) = &mut accept
                    && !accept(&cast_sample(t.p, origin, sh, hit))
                {
                    return;
                }
                let item = (
                    hit,
                    material(&desc.shape, hit.subshape),
                    desc.filter.memberships,
                );
                match len {
                    0 => first = Some(item),
                    1 => {
                        let items = local.insert([item; INLINE]);
                        items[0] = first.unwrap_or(item);
                    }
                    i if i < INLINE => {
                        if let Some(items) = &mut local {
                            items[i] = item;
                        }
                    }
                    _ => spill.push(item),
                }
                len += 1;
            };
            if q == Quat::IDENTITY
                && let (Some(capsule), Shape3d::Box(cube)) = (&capsule, desc.shape.baked())
                && let Some(hit) = capsule.cast(*cube, delta)
            {
                if let Some(hit) = hit {
                    record(hit);
                }
                return;
            }
            let tb = Transform3 { p: Vec3::ZERO, q };
            let other = desc.shape.compute_aabb(tb);
            if !swept_interval(delta, d, bounds, other) {
                return;
            }
            geom::visit_wide_cast_hits_3d(
                a,
                ta,
                d,
                angular,
                &desc.shape,
                delta,
                q,
                self.s.config.simd_mode,
                record,
            );
        });
        let sample = |hit: ShapeCastHit3d| {
            let sh = self.s.by_index((hit.target_id >> 32) as u32);
            cast_sample(t.p, origin, sh, hit)
        };
        let Some(local) = local else {
            return Ok(first.map(|(hit, _, _)| sample(hit)));
        };
        let radius = match a.baked() {
            Shape3d::Sphere(s) => s.radius,
            _ => (bounds.max - bounds.min).length() * 0.5,
        };
        let hits = || local[..len.min(INLINE)].iter().chain(spill.iter()).copied();
        let mut best = None;
        for (hit, m, l) in hits() {
            if hit.contact_normal.dot(hit.surface_normal) < 0.99999
                && hits().any(|(mut face, mat, layer)| {
                    if m != mat
                        || l != layer
                        || face.contact_normal.dot(face.surface_normal) < 0.99999
                    {
                        return false;
                    }
                    // Axial face hits carry the same linear displacement as
                    // the general casts. Check support at the later time
                    // before handing their original witnesses to the seam test.
                    let dt = hit.fraction - face.fraction;
                    if capsule.is_some() && dt > 0. {
                        let shift = d * dt;
                        let n = face.surface_normal;
                        let centers = hit.witness_query - face.witness_query
                            + (hit.contact_normal - face.contact_normal) * radius;
                        if shift.dot(n) <= 0.
                            && shift.length_squared() <= radius * radius
                            && (centers - shift).length_squared() <= 1e-8
                        {
                            face.fraction = hit.fraction;
                        }
                    }
                    InternalEdgeRemovingCollector3d::hides(face, hit, radius, true)
                })
            {
                continue;
            }
            if best.as_ref().is_none_or(|old: &ShapeCastHit3d| {
                hit.precise_fraction
                    .total_cmp(&old.precise_fraction)
                    .then_with(|| {
                        if scratch.order_by_body {
                            let owner = |h: &ShapeCastHit3d| {
                                self.s.by_index((h.target_id >> 32) as u32).owner
                            };
                            owner(&hit).cmp(&owner(old))
                        } else {
                            ::core::cmp::Ordering::Equal
                        }
                    })
                    .then_with(|| geom::cmp_cast_hit_3d(&hit, old))
                    .is_lt()
            }) {
                best = Some(hit);
            }
        }
        Ok(best.map(sample))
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
            geom::manifold::visit_oriented_patches_3d(
                a,
                ta,
                &desc.shape,
                tb,
                margin,
                self.s.config.simd_mode,
                |sub, m, n, back| {
                    for i in 0..m.point_count as usize {
                        if let Some(mut hit) = ShapeCastHit3d::from_manifold(&m, i, ta, tb, sub) {
                            hit.target_id = sh.id.raw();
                            hit.surface_normal = -n;
                            hit.back_face = back;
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
                let tb = pose(b, t.p, desc);
                if primitive_overlap(a, ta, &desc.shape, tb).unwrap_or_else(|| {
                    geom::overlap_shape_3d(a, ta, &desc.shape, tb, self.s.config.simd_mode)
                }) {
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

// Minkowski slab interval. Expanding the box in f32 first can lose an
// inclusive endpoint even when both shapes are close to their local origins.
fn swept_interval(delta: DVec3, d: Vec3, a: Aabb3, b: Aabb3) -> bool {
    let (mut enter, mut exit) = (0., 1.);
    for (o, v, lo, hi, x, y) in [
        (delta.x, d.x, b.min.x, b.max.x, a.min.x, a.max.x),
        (delta.y, d.y, b.min.y, b.max.y, a.min.y, a.max.y),
        (delta.z, d.z, b.min.z, b.max.z, a.min.z, a.max.z),
    ] {
        let l = (o + (lo as f64 - y as f64)).next_down();
        let h = (o + (hi as f64 - x as f64)).next_up();
        if v == 0. {
            if l > 0. || h < 0. {
                return false;
            }
        } else {
            let (start, end) = (l / v as f64, h / v as f64);
            enter = max_f64(enter, min_f64(start, end).next_down());
            exit = min_f64(exit, max_f64(start, end).next_up());
            if enter > exit {
                return false;
            }
        }
    }
    true
}

impl From<BodyPose3d> for Transform3 {
    fn from(pose: BodyPose3d) -> Self {
        Self {
            p: pose.p,
            q: pose.q,
        }
    }
}

#[cfg(feature = "glam")]
impl<V, Q> From<(V, Q)> for BodyPose3d
where
    Transform3: From<(V, Q)>,
{
    fn from(pair: (V, Q)) -> Self {
        Transform3::from(pair).into()
    }
}
#[cfg(feature = "glam")]
impl<V, Q> From<BodyPose3d> for (V, Q)
where
    (V, Q): From<Transform3>,
{
    fn from(pose: BodyPose3d) -> Self {
        Transform3::from(pose).into()
    }
}
