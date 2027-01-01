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
        material: subshape_material(sh.data(), h.subshape),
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
        Some(subshape_material(
            world.shape(self.shape_id)?,
            self.subshape_id,
        ))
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
    /// Effective material at the projection.
    pub material: u16,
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
    candidates: Vec<(ShapeCastHit3d, u16, u32)>,
    hits: Vec<ShapeCastHit3d>,
}
fn start<P: WorldPos3>(a: &Shape3d, t: BodyPose3d<P>) -> Res<Transform3> {
    a.validate()?;
    check(!a.is_concave() && !matches!(a.baked(), Shape3d::HalfSpace(_)) && !a.is_empty())?;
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
            box_box_gap(delta, a.half_extents, b.half_extents)
        }
        (Shape3d::Box(b), Shape3d::Sphere(s)) => box_ball_overlap(*b, ta, *s, tb),
        (Shape3d::Sphere(s), Shape3d::Box(b)) => box_ball_overlap(*b, tb, *s, ta),
        _ => None,
    }
}

fn box_ball_overlap(b: Box3d, tb: Transform3, s: Sphere3d, ts: Transform3) -> Option<bool> {
    let h = b.half_extents;
    let center = if s.center == Vec3::ZERO {
        ts.p - tb.p
    } else {
        ts.p - tb.p + ts.q.rotate(s.center)
    };
    let p = if tb.q == Quat::IDENTITY {
        center.abs()
    } else {
        tb.q.inv_rotate(center).abs()
    };
    box_ball_gap(p, h, s.radius)
}
#[inline(always)]
fn box_box_gap(delta: Vec3, a: Vec3, b: Vec3) -> Option<bool> {
    let gap = delta - a - b;
    let pad = (delta + a + b) * (8. * f32::EPSILON);
    if gap.x > pad.x || gap.y > pad.y || gap.z > pad.z {
        Some(false)
    } else if gap.x < -pad.x && gap.y < -pad.y && gap.z < -pad.z {
        Some(true)
    } else {
        None
    }
}
#[inline(always)]
fn box_ball_gap(p: Vec3, h: Vec3, r: f32) -> Option<bool> {
    let offset = (p - h).max(Vec3::ZERO);
    let distance = offset.length_squared();
    let radius = r * r;
    // Preserve the general witness test at the contact boundary.
    let pad = 16. * f32::EPSILON * (distance + radius + (p + h).dot(offset));
    let gap = distance - radius;
    (gap.abs() > pad).then_some(gap < 0.)
}

struct SweepAcc<'a> {
    first: Option<(ShapeCastHit3d, u16, u32)>,
    local: Option<[(ShapeCastHit3d, u16, u32); 16]>,
    spill: &'a mut Vec<(ShapeCastHit3d, u16, u32)>,
    len: usize,
    limit_f32: f32,
    leaf_max_t: f64,
}

impl<'a> SweepAcc<'a> {
    #[inline(always)]
    fn new(spill: &'a mut Vec<(ShapeCastHit3d, u16, u32)>) -> Self {
        spill.clear();
        Self {
            first: None,
            local: None,
            spill,
            len: 0,
            limit_f32: 1.0,
            leaf_max_t: 1.0,
        }
    }

    #[inline(always)]
    fn push(
        &mut self,
        hit: ShapeCastHit3d,
        mat: u16,
        layer: u32,
        closest_linear: bool,
        tightened: &mut Option<f32>,
    ) {
        const INLINE: usize = 16;
        let is_face = ContactWelder::is_face(&hit);
        if closest_linear {
            let next_limit = if is_face {
                narrow_up_f32(hit.precise_fraction)
            } else {
                let cap = if hit.fraction == 0.0 {
                    f32::MIN_POSITIVE
                } else {
                    hit.fraction.next_up()
                };
                max_f32(narrow_up_f32(hit.precise_fraction), cap)
            };
            if next_limit < self.limit_f32 {
                self.limit_f32 = next_limit;
                self.leaf_max_t = min_f64(1.0, f64::from(self.limit_f32).next_up().next_up());
                *tightened = Some(self.limit_f32);
            }
        }
        let item = (hit, mat, layer);
        if closest_linear
            && self.len == 1
            && self.local.is_none()
            && let Some((prev, _, _)) = self.first
        {
            let prev_is_face = ContactWelder::is_face(&prev);
            if prev_is_face && hit.fraction > prev.fraction {
                return;
            }
            if is_face && hit.fraction < prev.fraction {
                self.first = Some(item);
                return;
            }
        }
        match self.len {
            0 => self.first = Some(item),
            1 => {
                let items = self.local.insert([item; INLINE]);
                items[0] = self.first.unwrap_or(item);
            }
            i if i < INLINE => {
                if let Some(items) = &mut self.local {
                    items[i] = item;
                }
            }
            _ => self.spill.push(item),
        }
        self.len += 1;
    }
}

fn resolve_shape_options(
    f: QueryFilter3d<'_>,
    mut options: ShapeQueryOptions3d,
) -> Res<ShapeQueryOptions3d> {
    finite(options.extra_convex_radius.is_finite())?;
    check(options.extra_convex_radius >= 0.0)?;
    if let Some(mv) = options.active_edge_movement_direction {
        finite(mv.is_finite())?;
    }
    if options.back_face_mode.is_none() && f.back_face_mode == BackFaceMode::IgnoreBackFaces {
        options.back_face_mode = Some(BackFaceMode::IgnoreBackFaces);
    }
    Ok(options)
}
impl<P: WorldPos3> QueryContext3d<'_, P> {
    /// Linear convex sweep over the entire displacement.
    pub fn cast_shape<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        d: Vec3,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        self.cast_shape_with_options(a, t, d, f, ShapeQueryOptions3d::default())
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
        let t = t.into();
        let f = f.into();
        let mut options = resolve_shape_options(f, options)?;
        options.active_edge_movement_direction.get_or_insert(d);
        if !self.dirty
            && [d.x, d.y, d.z].iter().all(|&v| {
                v == 0.0 || (abs_f32(v) > 1.0e-20 && abs_f32(v) <= 1.0 / f32::MIN_POSITIVE)
            })
        {
            return self.cast_shape_closest_linear(a, t, d, f, options);
        }
        self.cast_shape_impl(
            a,
            t,
            d,
            Vec3::ZERO,
            f,
            options,
            &mut ShapeCastScratch3d::default(),
            None::<fn(&WorldShapeCastHit3d<P>) -> bool>,
        )
    }

    fn cast_shape_closest_linear(
        &self,
        a: &Shape3d,
        t: BodyPose3d<P>,
        d: Vec3,
        f: QueryFilter3d<'_>,
        options: ShapeQueryOptions3d,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        let ta = start(a, t)?;
        finite(d.is_finite())?;
        let f = f.validated()?;
        let rounded_box =
            geom::LinearRoundedBoxSweep3d::new_with_extra(a, ta, d, options.extra_convex_radius);
        let raw_bounds = match a.baked() {
            Shape3d::Sphere(s) if ta.q == Quat::IDENTITY => {
                let r = Vec3::splat(s.radius);
                Aabb3::new(s.center - r, s.center + r)
            }
            Shape3d::Capsule(c) if ta.q == Quat::IDENTITY => {
                let r = Vec3::splat(c.radius);
                Aabb3::new(c.a.min(c.b) - r, c.a.max(c.b) + r)
            }
            _ => a.compute_aabb(ta),
        };
        let extra_pad = Vec3::splat(options.extra_convex_radius);
        let bounds = Aabb3::new(raw_bounds.min - extra_pad, raw_bounds.max + extra_pad);
        let origin = t.p.to_dvec3();
        let q0 = t.p.conservative_world_aabb(bounds);
        let q1 = Aabb3::from_f64_offset(bounds, origin.offset(d));
        finite(
            q0.min.is_finite() && q0.max.is_finite() && q1.min.is_finite() && q1.max.is_finite(),
        )?;
        let fast_all = f.unrestricted();
        let simd_mode = self.s.config.simd_mode;
        let mut acc = ClosestLinearAcc {
            best: None,
            limit_f32: 1.0,
            leaf_max_t: 1.0,
            need_seam_pass: false,
        };

        let test_leaf =
            |acc: &mut ClosestLinearAcc, sh: &ShapeSlot3d, b: &BodySim3d<P>| -> Option<f32> {
                let desc = sh.data();
                let delta = instance_offset(b, desc, origin);
                let q = if desc.local_transform.q == Quat::IDENTITY {
                    b.rotation
                } else {
                    b.rotation * desc.local_transform.q
                };
                let leaf_max_t = acc.leaf_max_t;
                let mut tightened = None;
                if let (Some(sweep), Shape3d::Box(cube)) = (&rounded_box, desc.shape.baked())
                    && let Some(hit) = sweep.cast_box(*cube, delta, q, leaf_max_t)
                {
                    if let Some(mut hit) = hit {
                        hit.target_id = sh.id.raw();
                        hit.surface_normal = ContactWelder::box_normal(hit.contact_normal, q);
                        acc.record(hit, &mut tightened);
                    }
                    return tightened;
                }
                test_leaf_general(
                    a,
                    ta,
                    d,
                    bounds,
                    sh,
                    desc,
                    delta,
                    q,
                    leaf_max_t,
                    options,
                    simd_mode,
                    acc,
                    &mut tightened,
                );
                tightened
            };

        if f.body_types & 1 != 0 {
            for &id in self.planes(f) {
                let sh = self.s.by_index(id.index);
                if let Ok(slot) = self.s.slot(sh.owner)
                    && f.accepts(sh, slot)
                {
                    let _ = test_leaf(&mut acc, sh, self.s.sim(slot));
                }
            }
        }
        for tree in self.trees(f) {
            if tree.node_count() == 0 {
                continue;
            }
            tree.visit_aabb_sweep_closest(q0, d, acc.limit_f32, f.collision, simd_mode, |i| {
                let mut limit = None;
                self.committed_members(i, |sh| {
                    if let Some(&slot) = self.s.slots.get(sh.owner.index as usize)
                        && f.accepts_candidate(sh, slot, fast_all)
                        && let Some(t) = test_leaf(&mut acc, sh, self.s.sim(slot))
                    {
                        limit = Some(t);
                    }
                });
                limit
            });
        }
        if f.body_types & 1 != 0 && !self.s.chunks.entries.is_empty() && !acc.need_seam_pass {
            self.s.chunks.tree.visit_aabb_sweep_closest(
                q0,
                d,
                acc.limit_f32,
                f.collision,
                simd_mode,
                |chunk_idx| {
                    let c = &self.s.chunks.entries[chunk_idx as usize];
                    let o = c.blas.origin;
                    let q0_local = Aabb3::from_f64_offset(
                        bounds,
                        DVec3::new(origin.x - o.x, origin.y - o.y, origin.z - o.z),
                    );
                    let prev_limit = acc.limit_f32;
                    c.blas.tree.visit_aabb_sweep_closest(
                        q0_local,
                        d,
                        prev_limit,
                        f.collision,
                        simd_mode,
                        |leaf_k| {
                            let id = c.shape(leaf_k)?;
                            let sh = self.s.by_index(id.index);
                            let slot = self.s.slot(sh.owner).ok()?;
                            if !f.accepts(sh, slot) {
                                return None;
                            }
                            test_leaf(&mut acc, sh, self.s.sim(slot))
                        },
                    );
                    (acc.limit_f32 < prev_limit).then_some(acc.limit_f32)
                },
            );
        }
        if acc.need_seam_pass {
            return self.cast_shape_impl(
                a,
                t,
                d,
                Vec3::ZERO,
                f,
                options,
                &mut ShapeCastScratch3d::default(),
                None::<fn(&WorldShapeCastHit3d<P>) -> bool>,
            );
        }
        Ok(acc.best.map(|hit| {
            let sh = self.s.by_index((hit.target_id >> 32) as u32);
            cast_sample(t.p, origin, sh, hit)
        }))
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
        self.cast_shape_with_scratch(a, t, d, f, &mut ShapeCastScratch3d::default(), accept)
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
        self.cast_shape_nonlinear_with_scratch(a, t, d, Vec3::ZERO, f, scratch, accept)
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
        self.cast_shape_nonlinear_with_collector(a, t, d, angular, f, |_| true)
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
        let f = f.into();
        let options = resolve_shape_options(f, options)?;
        self.cast_shape_impl(
            a,
            t.into(),
            d,
            angular,
            f,
            options,
            &mut ShapeCastScratch3d::default(),
            None::<fn(&WorldShapeCastHit3d<P>) -> bool>,
        )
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
        let f = f.into();
        let options = resolve_shape_options(f, ShapeQueryOptions3d::default())?;
        self.cast_shape_impl(a, t.into(), d, angular, f, options, scratch, Some(accept))
    }

    #[allow(clippy::too_many_arguments)]
    fn cast_shape_impl(
        &self,
        a: &Shape3d,
        t: BodyPose3d<P>,
        d: Vec3,
        angular: Vec3,
        f: QueryFilter3d<'_>,
        options: ShapeQueryOptions3d,
        scratch: &mut ShapeCastScratch3d,
        mut accept: Option<impl FnMut(&WorldShapeCastHit3d<P>) -> bool>,
    ) -> Res<Option<WorldShapeCastHit3d<P>>> {
        let ta = start(a, t)?;
        finite(d.is_finite() && angular.length_squared().is_finite())?;
        let mut options = options;
        options.active_edge_movement_direction.get_or_insert(d);
        let rounded_box = (angular == Vec3::ZERO)
            .then(|| {
                geom::LinearRoundedBoxSweep3d::new_with_extra(a, ta, d, options.extra_convex_radius)
            })
            .flatten();
        let mut bounds = a.compute_aabb(ta);
        if options.extra_convex_radius > 0.0 {
            let pad = Vec3::splat(options.extra_convex_radius);
            bounds = Aabb3::new(bounds.min - pad, bounds.max + pad);
        }
        if angular != Vec3::ZERO {
            let r = Vec3::splat(bounds.min.abs().max(bounds.max.abs()).length());
            bounds = Aabb3::new(-r, r);
        }
        let origin = t.p.to_dvec3();
        let q0 = t.p.conservative_world_aabb(bounds);
        let area = q0.union(Aabb3::from_f64_offset(bounds, origin.offset(d)));
        finite(area.min.is_finite() && area.max.is_finite())?;
        let f = f.validated()?;
        let closest_linear = accept.is_none()
            && angular == Vec3::ZERO
            && !self.dirty
            && [d.x, d.y, d.z].iter().all(|&v| {
                v == 0.0 || (abs_f32(v) > 1.0e-20 && abs_f32(v) <= 1.0 / f32::MIN_POSITIVE)
            });
        let mut acc = SweepAcc::new(&mut scratch.spill);
        let simd_mode = self.s.config.simd_mode;
        let mut test_shape =
            |acc: &mut SweepAcc<'_>, sh: &ShapeSlot3d, b: &BodySim3d<P>| -> Option<f32> {
                let desc = sh.data();
                let delta = instance_offset(b, desc, origin);
                let q = if desc.local_transform.q == Quat::IDENTITY {
                    b.rotation
                } else {
                    b.rotation * desc.local_transform.q
                };
                let leaf_max_t = acc.leaf_max_t;
                let mut tightened = None;
                let mut record = |mut hit: ShapeCastHit3d| {
                    hit.target_id = sh.id.raw();
                    if let Some(sn) =
                        ContactWelder::normal(&desc.shape, hit.subshape, hit.contact_normal, q)
                    {
                        hit.surface_normal = sn;
                    }
                    if let Some(accept) = &mut accept
                        && !accept(&cast_sample(t.p, origin, sh, hit))
                    {
                        return;
                    }
                    acc.push(
                        hit,
                        subshape_material(desc, hit.subshape),
                        desc.filter.memberships,
                        closest_linear,
                        &mut tightened,
                    );
                };
                if let (Some(sweep), Shape3d::Box(cube)) = (&rounded_box, desc.shape.baked())
                    && let Some(hit) = sweep.cast_box(*cube, delta, q, leaf_max_t)
                {
                    if let Some(hit) = hit {
                        record(hit);
                    }
                    return tightened;
                }
                let tb = Transform3 { p: Vec3::ZERO, q };
                let other = desc.shape.compute_aabb(tb);
                if !matches!(desc.shape.baked(), Shape3d::HalfSpace(_))
                    && !swept_interval(delta, d, bounds, other, leaf_max_t)
                {
                    return None;
                }
                geom::visit_wide_cast_hits_3d_with_options(
                    a,
                    ta,
                    d,
                    angular,
                    &desc.shape,
                    delta,
                    q,
                    options,
                    simd_mode,
                    record,
                );
                tightened
            };
        if closest_linear {
            for &id in self.planes(f) {
                let sh = self.s.by_index(id.index);
                if let Ok(slot) = self.s.slot(sh.owner)
                    && f.accepts(sh, slot)
                {
                    let _ = test_shape(&mut acc, sh, self.s.sim(slot));
                }
            }
            for tree in self.trees(f) {
                tree.visit_aabb_sweep_closest(q0, d, acc.limit_f32, f.collision, simd_mode, |i| {
                    let mut limit = None;
                    self.committed_members(i, |sh| {
                        if let Some(&slot) = self.s.slots.get(sh.owner.index as usize)
                            && f.accepts(sh, slot)
                            && let Some(t) = test_shape(&mut acc, sh, self.s.sim(slot))
                        {
                            limit = Some(t);
                        }
                    });
                    limit
                });
            }
            if f.body_types & 1 != 0 && !self.s.chunks.entries.is_empty() {
                self.s.chunks.tree.visit_aabb_sweep_closest(
                    q0,
                    d,
                    acc.limit_f32,
                    f.collision,
                    simd_mode,
                    |chunk_idx| {
                        let c = &self.s.chunks.entries[chunk_idx as usize];
                        let o = c.blas.origin;
                        let q0_local = Aabb3::from_f64_offset(
                            bounds,
                            DVec3::new(origin.x - o.x, origin.y - o.y, origin.z - o.z),
                        );
                        let prev_limit = acc.limit_f32;
                        c.blas.tree.visit_aabb_sweep_closest(
                            q0_local,
                            d,
                            acc.limit_f32,
                            f.collision,
                            simd_mode,
                            |leaf_k| {
                                let id = c.shape(leaf_k)?;
                                let sh = self.s.by_index(id.index);
                                let slot = self.s.slot(sh.owner).ok()?;
                                if !f.accepts(sh, slot) {
                                    return None;
                                }
                                test_shape(&mut acc, sh, self.s.sim(slot))
                            },
                        );
                        (acc.limit_f32 < prev_limit).then_some(acc.limit_f32)
                    },
                );
            }
        } else {
            self.visit(area, f, true, |sh, b| {
                let _ = test_shape(&mut acc, sh, b);
            });
        }
        let sample = |hit: ShapeCastHit3d| {
            let sh = self.s.by_index((hit.target_id >> 32) as u32);
            cast_sample(t.p, origin, sh, hit)
        };
        let Some(local) = acc.local else {
            return Ok(acc.first.map(|(hit, _, _)| sample(hit)));
        };
        let radius = match a.baked() {
            Shape3d::Sphere(s) => s.radius,
            _ => (bounds.max - bounds.min).length() * 0.5,
        };
        const INLINE: usize = 16;
        let hits = || {
            local[..acc.len.min(INLINE)]
                .iter()
                .chain(acc.spill.iter())
                .copied()
        };
        let mut best = None;
        let welder = ContactWelder {
            radius,
            movement: options.active_edge_movement_direction,
        };
        for candidate @ (hit, _, _) in hits() {
            if self.hidden(&welder, origin, candidate, hits()) {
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
    fn hidden(
        &self,
        welder: &ContactWelder,
        origin: DVec3,
        (hit, mat, layer): (ShapeCastHit3d, u16, u32),
        mut hits: impl Iterator<Item = (ShapeCastHit3d, u16, u32)>,
    ) -> bool {
        let target = |h: ShapeCastHit3d| {
            let sh = self.s.by_index((h.target_id >> 32) as u32);
            let body = self.s.sim(self.s.slot(sh.owner).ok()?);
            Some((
                &sh.data().shape,
                relative_instance(body, sh.data(), origin),
                sh.data().filter,
            ))
        };
        hits.any(|(face, m, l)| {
            if m != mat
                || l != layer
                || (face.target_id == hit.target_id && face.subshape == hit.subshape)
                || !ContactWelder::is_face(&face)
            {
                return false;
            }
            let (Some((a, ta, fa)), Some((b, tb, fb))) = (target(face), target(hit)) else {
                return false;
            };
            fa == fb && welder.hides(face, hit, (a, ta), (b, tb))
        })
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
        self.collide_shape_with_collector(a, t, margin, f, &mut ContactCollector3d::default(), out)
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
        self.collide_shape_with_options(
            a,
            t,
            margin,
            f,
            ShapeQueryOptions3d::default(),
            scratch,
            out,
        )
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
        let t = t.into();
        let ta = start(a, t)?;
        finite(margin.is_finite())?;
        check(margin >= 0.)?;
        let f = f.into().validated()?;
        let options = resolve_shape_options(f, options)?;
        let bounds = match a.baked() {
            Shape3d::Sphere(s) if ta.q == Quat::IDENTITY => {
                let r = Vec3::splat(s.radius);
                Aabb3::new(s.center - r, s.center + r)
            }
            Shape3d::Capsule(c) if ta.q == Quat::IDENTITY => {
                let r = Vec3::splat(c.radius);
                Aabb3::new(c.a.min(c.b) - r, c.a.max(c.b) + r)
            }
            _ => a.compute_aabb(ta),
        };
        let pad = Vec3::splat(margin + options.extra_convex_radius);
        let area =
            t.p.conservative_world_aabb(Aabb3::new(bounds.min - pad, bounds.max + pad));
        scratch.candidates.clear();
        self.visit(area, f, true, |sh, b| {
            let desc = sh.data();
            let plane = planes::relative(b, desc, t.p.to_dvec3());
            let (shape, tb) = relative_shape(b, t.p, desc, plane.as_ref());
            geom::manifold::visit_oriented_patches_3d_with_options(
                a,
                ta,
                shape,
                tb,
                margin,
                options,
                self.s.config.simd_mode,
                |sub, m, n, back| {
                    for i in 0..m.point_count as usize {
                        if let Some(mut hit) = ShapeCastHit3d::from_manifold(&m, i, ta, tb, sub) {
                            hit.target_id = sh.id.raw();
                            hit.surface_normal = -n;
                            hit.back_face = back;
                            ContactWelder::recover(&mut hit, shape, tb);
                            scratch.candidates.push((
                                hit,
                                subshape_material(desc, sub),
                                desc.filter.memberships,
                            ));
                        }
                    }
                },
            );
        });
        let welder = ContactWelder {
            radius: (bounds.max - bounds.min).length() * 0.5 + options.extra_convex_radius,
            movement: options.active_edge_movement_direction,
        };
        scratch.hits.clear();
        for &candidate in &scratch.candidates {
            if !self.hidden(
                &welder,
                t.p.to_dvec3(),
                candidate,
                scratch.candidates.iter().copied(),
            ) {
                scratch.hits.push(candidate.0);
            }
        }
        scratch.hits.sort_unstable_by(geom::cmp_cast_hit_3d);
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
    pub fn overlap_shape<'a>(
        &self,
        a: &Shape3d,
        t: impl Into<BodyPose3d<P>>,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<ShapeId>,
    ) -> Res {
        self.collect_overlap_shape(a, t.into(), f, out, |_, id| id)?;
        if out.len() > 1 {
            out.sort_unstable();
        }
        Ok(())
    }
    pub(in crate::world) fn collect_overlap_shape<'a, T>(
        &self,
        a: &Shape3d,
        t: BodyPose3d<P>,
        f: impl Into<QueryFilter3d<'a>>,
        out: &mut Vec<T>,
        map: impl Fn(BodyId, ShapeId) -> T,
    ) -> Res {
        let ta = start(a, t)?;
        let f = f.into().validated()?;

        out.clear();
        let bounds = match a.baked() {
            Shape3d::Box(b) if ta.q == Quat::IDENTITY => {
                Aabb3::new(-b.half_extents, b.half_extents)
            }
            _ => a.compute_aabb(ta),
        };
        let origin = t.p.to_dvec3();
        let area = t.p.conservative_world_aabb(bounds);
        if !self.static_leaves.is_empty()
            && f.unrestricted()
            && ta.q == Quat::IDENTITY
            && let Shape3d::Box(bx) = a.baked()
            && self.planes(f).is_empty()
            && self.s.chunks.entries.is_empty()
            && let Some(tree) = self.static_only_tree()
        {
            let mut fallback = false;
            tree.visit_aabb_slots_with(area, f.collision, self.s.config.simd_mode, |slot| {
                let leaf = &self.static_leaves[slot as usize];
                if leaf.kind == LEAF_NONE {
                    fallback = true;
                    return;
                }
                let p = leaf.position.to_dvec3().sub_to_f32(origin).abs();
                let hit = if leaf.kind == LEAF_BOX {
                    box_box_gap(p, bx.half_extents, leaf.half)
                } else {
                    box_ball_gap(p, bx.half_extents, leaf.radius)
                };
                match hit {
                    Some(true) => out.push(map(leaf.body, leaf.id)),
                    Some(false) => {}
                    None => fallback = true,
                }
            });
            if !fallback {
                return Ok(());
            }
            out.clear();
        }
        self.visit(area, f, true, |sh, b| {
            let desc = sh.data();
            let plane;
            let (shape, tb) = if desc.local_transform == Transform3::IDENTITY
                && matches!(desc.shape.baked(), Shape3d::Box(_) | Shape3d::Sphere(_))
            {
                (
                    &desc.shape,
                    Transform3 {
                        p: b.position.to_dvec3().sub_to_f32(origin),
                        q: b.rotation,
                    },
                )
            } else {
                plane = planes::relative(b, desc, origin);
                relative_shape(b, t.p, desc, plane.as_ref())
            };
            if primitive_overlap(a, ta, shape, tb).unwrap_or_else(|| {
                geom::overlap_shape_3d(a, ta, shape, tb, self.s.config.simd_mode)
            }) {
                out.push(map(b.id, sh.id))
            }
        });

        Ok(())
    }
    /// Nearest boundary within a search radius (infinity is unbounded) (best-first BVH pruned, zero alloc).
    pub fn project_point<'a>(
        &self,
        p: P,
        radius: f32,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldPointProjection3d<P>>> {
        finite(valid_pos(p) && !radius.is_nan())?;
        check(radius >= 0.)?;
        let f = f.into().validated()?;
        let p_dvec = p.to_dvec3();
        let mode = self.s.config.simd_mode;
        let mut best: Option<WorldPointProjection3d<P>> = None;
        let mut best_dist = radius;

        let mut test_shape = |sh: &ShapeSlot3d, b: &BodySim3d<P>, limit: &mut f32| {
            let desc = sh.data();
            let plane = planes::relative(b, desc, p_dvec);
            let (shape, tf) = relative_shape(b, p, desc, plane.as_ref());
            let x = geom::project_point_bounded_3d(shape, tf, Vec3::ZERO, *limit, mode);
            if x.distance.is_finite()
                && x.distance <= *limit
                && best.as_ref().is_none_or(|old| {
                    (x.distance, sh.id, x.subshape) < (old.distance, old.shape, old.subshape)
                })
            {
                *limit = x.distance;
                best = Some(WorldPointProjection3d {
                    body: sh.owner,
                    shape: sh.id,
                    subshape: x.subshape,
                    material: subshape_material(desc, x.subshape),
                    point: p.add_f32(x.point),
                    normal: x.normal,
                    distance: x.distance,
                    inside: x.inside,
                });
            }
        };

        for &id in self.planes(f) {
            let sh = self.s.by_index(id.index);
            if let Ok(slot) = self.s.slot(sh.owner)
                && f.accepts(sh, slot)
            {
                test_shape(sh, self.s.sim(slot), &mut best_dist);
            }
        }

        if self.dirty {
            for i in self.pending_ids() {
                let sh = self.s.by_index(i);
                if sh.proxy_owner != ProxyOwner::Disabled
                    && aabb_dist_sq_f64(p_dvec, self.s.bounds(sh))
                        <= f64::from(best_dist).next_up() * f64::from(best_dist).next_up()
                    && let Ok(slot) = self.s.slot(sh.owner)
                    && f.accepts(sh, slot)
                {
                    test_shape(sh, self.s.sim(slot), &mut best_dist);
                }
            }
        }
        {
            for tree in self.trees(f) {
                visit_bvh4_closest_point(tree, p_dvec, f.collision, &mut best_dist, |leaf, lim| {
                    self.committed_members(leaf.leaf_id, |sh| {
                        if let Some(&slot) = self.s.slots.get(sh.owner.index as usize)
                            && f.accepts(sh, slot)
                        {
                            test_shape(sh, self.s.sim(slot), lim);
                        }
                    });
                });
            }
        }

        if f.body_types & 1 != 0 && !self.s.chunks.entries.is_empty() {
            visit_bvh4_closest_point(
                &self.s.chunks.tree,
                p_dvec,
                f.collision,
                &mut best_dist,
                |chunk_leaf, lim| {
                    let c = &self.s.chunks.entries[chunk_leaf.leaf_id as usize];
                    let local_p = DVec3::new(
                        p_dvec.x - c.blas.origin.x,
                        p_dvec.y - c.blas.origin.y,
                        p_dvec.z - c.blas.origin.z,
                    );
                    visit_bvh4_closest_point(
                        &c.blas.tree,
                        local_p,
                        f.collision,
                        lim,
                        |leaf, lim| {
                            let Some(id) = c.shape(leaf.leaf_id) else {
                                return;
                            };
                            let sh = self.s.by_index(id.index);
                            if let Ok(slot) = self.s.slot(sh.owner)
                                && f.accepts(sh, slot)
                            {
                                test_shape(sh, self.s.sim(slot), lim);
                            }
                        },
                    );
                },
            );
        }

        Ok(best)
    }
}

#[inline(always)]
fn aabb_dist_sq_f64(p: DVec3, a: Aabb3) -> f64 {
    let dx = max_f64(max_f64(a.min.x as f64 - p.x, 0.0), p.x - a.max.x as f64);
    let dy = max_f64(max_f64(a.min.y as f64 - p.y, 0.0), p.y - a.max.y as f64);
    let dz = max_f64(max_f64(a.min.z as f64 - p.z, 0.0), p.z - a.max.z as f64);
    dx * dx + dy * dy + dz * dz
}

fn visit_bvh4_closest_point<F>(
    tree: &Bvh4Tree3d,
    origin: DVec3,
    filter: CollisionFilter,
    limit: &mut f32,
    mut visit_leaf: F,
) where
    F: FnMut(&Bvh4Leaf3d, &mut f32),
{
    let point = origin.sub_to_f32(DVec3::ZERO);
    // Bound point rounding by the L1 residual. Allow for subtraction, squaring
    // and summation in the visitor, then refine against the original f64 point.
    let residual = abs_f64(origin.x - f64::from(point.x))
        + abs_f64(origin.y - f64::from(point.y))
        + abs_f64(origin.z - f64::from(point.z));
    let squared_limit = |r: f32| {
        let padded = (f64::from(r) + residual) * (1. + 8. * f64::from(f32::EPSILON));
        narrow_up_f32(padded * padded)
    };
    tree.visit_closest_point(point, squared_limit(*limit), filter, |leaf, _, current| {
        let radius = f64::from(*limit).next_up();
        if aabb_dist_sq_f64(origin, leaf.bounds) <= radius * radius {
            visit_leaf(leaf, limit);
            let bound = squared_limit(*limit);
            if bound < current {
                return VisitControl::Clip(bound);
            }
        }
        VisitControl::Continue
    });
}

// Minkowski slab interval. Expanding the box in f32 first can lose an
// inclusive endpoint even when both shapes are close to their local origins.
fn swept_interval(delta: DVec3, d: Vec3, a: Aabb3, b: Aabb3, max_t: f64) -> bool {
    let (mut enter, mut exit) = (0., max_t);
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

struct ClosestLinearAcc {
    best: Option<ShapeCastHit3d>,
    limit_f32: f32,
    leaf_max_t: f64,
    need_seam_pass: bool,
}

impl ClosestLinearAcc {
    #[inline(always)]
    fn record(&mut self, hit: ShapeCastHit3d, tightened: &mut Option<f32>) {
        let is_face = ContactWelder::is_face(&hit);
        let next_limit = if is_face {
            narrow_up_f32(hit.precise_fraction)
        } else {
            let cap = if hit.fraction == 0.0 {
                f32::MIN_POSITIVE
            } else {
                hit.fraction.next_up()
            };
            max_f32(narrow_up_f32(hit.precise_fraction), cap)
        };
        if next_limit < self.limit_f32 {
            self.limit_f32 = next_limit;
            self.leaf_max_t = min_f64(1.0, f64::from(self.limit_f32).next_up().next_up());
            *tightened = Some(self.limit_f32);
        }
        if let Some(prev) = self.best {
            let prev_is_face = ContactWelder::is_face(&prev);
            if prev_is_face && hit.fraction > prev.fraction {
                return;
            }
            if is_face && hit.fraction < prev.fraction {
                self.best = Some(hit);
                return;
            }
            self.need_seam_pass = true;
        } else {
            self.best = Some(hit);
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn test_leaf_general(
    a: &Shape3d,
    ta: Transform3,
    d: Vec3,
    bounds: Aabb3,
    sh: &ShapeSlot3d,
    desc: &ShapeDesc3d,
    delta: DVec3,
    q: Quat,
    leaf_max_t: f64,
    options: ShapeQueryOptions3d,
    simd_mode: SimdMode,
    acc: &mut ClosestLinearAcc,
    tightened: &mut Option<f32>,
) {
    let tb = Transform3 { p: Vec3::ZERO, q };
    let other = desc.shape.compute_aabb(tb);
    if !matches!(desc.shape.baked(), Shape3d::HalfSpace(_))
        && !swept_interval(delta, d, bounds, other, leaf_max_t)
    {
        return;
    }
    geom::visit_wide_cast_hits_3d_with_options(
        a,
        ta,
        d,
        Vec3::ZERO,
        &desc.shape,
        delta,
        q,
        options,
        simd_mode,
        |mut hit| {
            hit.target_id = sh.id.raw();
            if let Some(sn) =
                ContactWelder::normal(&desc.shape, hit.subshape, hit.contact_normal, q)
            {
                hit.surface_normal = sn;
            }
            acc.record(hit, tightened);
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rf(state: &mut u64, lo: f32, hi: f32) -> f32 {
        let u = ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    #[test]
    fn closest_linear_sweep_matches_collector_and_simd_modes_on_multi_layer_grid() {
        let build_world = |mode: SimdMode| {
            let mut w = World3d::try_with_config(
                Vec3::ZERO,
                SolverConfig {
                    simd_mode: mode,
                    ..Default::default()
                },
            )
            .unwrap();
            let unit = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
            for layer in 0..3 {
                for z in 0..5 {
                    for x in 0..5 {
                        let mut b = BodyDesc3d::static_at(Vec3::new(
                            x as f32 * 2.0,
                            layer as f32 * 4.0,
                            z as f32 * 2.0,
                        ));
                        if (x + z + layer) % 7 == 0 {
                            b.rotation = Quat::from_axis_angle(Vec3::Y, 0.45);
                        }
                        let id = w.create_body(b).unwrap();
                        let mut desc = ShapeDesc3d::new(unit.clone());
                        desc.filter = CollisionFilter::new(1 << ((x + z) % 3), 0b111);
                        w.attach_shape(id, desc).unwrap();
                    }
                }
            }
            // Add an adjacent coplanar box seam pair.
            for sx in [-0.5_f32, 0.5_f32] {
                let id = w
                    .create_body(BodyDesc3d::static_at(Vec3::new(sx, -5.5, 0.0)))
                    .unwrap();
                w.attach_shape(id, ShapeDesc3d::new(unit.clone())).unwrap();
            }
            w.sync_queries().unwrap();
            w
        };

        let w_s = build_world(SimdMode::Scalar4);
        let w_w = build_world(SimdMode::Wide4);
        let w_a = build_world(SimdMode::Auto);
        #[cfg(target_arch = "x86_64")]
        let w_avx = build_world(SimdMode::Avx2);

        let capsule = Shape3d::Capsule(Capsule3d::try_vertical(0.25, 0.2).unwrap());
        let sphere = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
        let mut rng = 0xB4A9_50E3_0001_u64;

        for i in 0..96 {
            let shape = if i % 3 == 0 { &sphere } else { &capsule };
            let pose = if i < 8 {
                // Seam overlap and rim queries on the coplanar box pair.
                BodyPose3d::new(
                    Vec3::new(0.05 * (i as f32 - 3.0), -4.51, 0.0),
                    Quat::IDENTITY,
                )
            } else {
                BodyPose3d::new(
                    Vec3::new(
                        rf(&mut rng, -0.5, 9.0),
                        rf(&mut rng, 6.0, 11.5),
                        rf(&mut rng, -0.5, 9.0),
                    ),
                    Quat::IDENTITY,
                )
            };
            let d = match i % 4 {
                0 => Vec3::new(0.0, -12.0, 0.0),
                1 => Vec3::new(0.0, -4.0, 0.0),
                2 => Vec3::new(rf(&mut rng, -3.0, 3.0), -10.0, rf(&mut rng, -3.0, 3.0)),
                _ => Vec3::new(
                    rf(&mut rng, -4.0, 4.0),
                    rf(&mut rng, -8.0, 2.0),
                    rf(&mut rng, -4.0, 4.0),
                ),
            };
            let filter = if i % 5 == 0 {
                QueryFilter3d::from(CollisionFilter::new(0b111, 0b011))
            } else {
                QueryFilter3d::ALL
            };
            let fast = w_s.cast_shape(shape, pose, d, filter).unwrap();
            let collector = w_s
                .cast_shape_with_collector(shape, pose, d, filter, |_| true)
                .unwrap();
            assert_eq!(fast, collector, "fast vs collector mismatch on query {i}");
            assert_eq!(
                fast,
                w_w.cast_shape(shape, pose, d, filter).unwrap(),
                "Scalar4 vs Wide4 mismatch on query {i}"
            );
            assert_eq!(
                fast,
                w_a.cast_shape(shape, pose, d, filter).unwrap(),
                "Scalar4 vs Auto mismatch on query {i}"
            );
            #[cfg(target_arch = "x86_64")]
            assert_eq!(
                fast,
                w_avx.cast_shape(shape, pose, d, filter).unwrap(),
                "Scalar4 vs Avx2 mismatch on query {i}"
            );
        }
    }

    #[cfg(feature = "f64-world")]
    #[test]
    fn closest_linear_sweep_f64_world_preserves_submillimeter_order() {
        let mut w = World3dF64::new();
        let base = 100_000_000.0_f64;
        let unit = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
        let mut shapes = Vec::new();
        for dx in [0.001_f64, 0.0_f64] {
            let b = w
                .create_body(BodyDesc3d::static_at(DVec3::new(base + dx, 0.0, 0.0)))
                .unwrap();
            shapes.push(w.attach_shape(b, ShapeDesc3d::new(unit.clone())).unwrap());
        }
        w.sync_queries().unwrap();
        let cap = Shape3d::Capsule(Capsule3d::try_vertical(0.25, 0.2).unwrap());
        let hit = w
            .cast_shape(
                &cap,
                BodyPose3d::new(DVec3::new(base - 3.0, 0.0, 0.0), Quat::IDENTITY),
                Vec3::X * 5.0,
                QueryFilter3d::ALL,
            )
            .unwrap()
            .unwrap();
        assert_eq!(hit.shape, shapes[1]);
        assert!(abs_f64(hit.witness_target.x - (base - 0.5)) < 1.0e-6);
    }
}
