use super::*;
pub(super) fn end(o: DVec3, d: Vec3, t: f64) -> DVec3 {
    DVec3::new(
        o.x + d.x as f64 * t,
        o.y + d.y as f64 * t,
        o.z + d.z as f64 * t,
    )
}
#[inline]
fn validate_ray<P: WorldPos3>(
    o: DVec3,
    dir: Vec3,
    max_t: f64,
    f: QueryFilter3d<'_>,
) -> Res<QueryFilter3d<'_>> {
    finite(o.is_finite() && dir.is_finite() && max_t.is_finite())?;
    check(dir != Vec3::ZERO && max_t >= 0.0 && max_t <= f32::MAX as f64)?;
    let end_p = end(o, dir, max_t);
    finite(end_p.is_finite() && valid_pos(P::from_dvec3(o)) && valid_pos(P::from_dvec3(end_p)))?;
    f.validated()
}
#[derive(Clone, Copy)]
struct RaySample {
    t: f64,
    shape_id: ShapeId,
    subshape_id: u32,
    normal: Vec3,
    back_face: bool,
    started_inside: bool,
}
impl RaySample {
    fn finish<P: WorldPos3>(self, sh: &ShapeSlot3d, o: DVec3, dir: Vec3) -> WorldRayHit3d<P> {
        WorldRayHit3d {
            t: self.t,
            point: P::from_dvec3(end(o, dir, self.t)),
            started_inside: self.started_inside,
            back_face: self.back_face,
            normal: self.normal,
            shape_id: self.shape_id,
            body_id: sh.owner,
            subshape_id: self.subshape_id,
            material: subshape_material(sh.data(), self.subshape_id),
            user_data: sh.data().user_data,
        }
    }
}
#[inline(always)]
fn rotate_dvec3(q: Quat, v: DVec3) -> DVec3 {
    let u = DVec3::new(f64::from(q.x), f64::from(q.y), f64::from(q.z));
    let t = u.cross(v) * 2.0;
    v + t * f64::from(q.w) + u.cross(t)
}

#[inline(always)]
fn box_ray_hit_rotated(
    local: DVec3,
    q: Quat,
    half: Vec3,
    dir: Vec3,
    limit: f64,
    treat_convex_as_solid: bool,
) -> Option<(f64, Vec3, bool, bool)> {
    let inv_q = q.conjugate();
    let local_o = rotate_dvec3(inv_q, local);
    let local_d = rotate_dvec3(inv_q, dir.to_dvec3());
    let (enter, enter_n, exit, exit_n, inside) =
        slab_interval_dvec3(local_o, local_d, limit, Aabb3::new(-half, half))?;
    let world_normal = |local_n: Vec3| {
        let n = if local_n == Vec3::ZERO {
            Vec3::ZERO
        } else {
            q.rotate(local_n).normalize_or_zero()
        };
        if n == Vec3::ZERO { -dir_unit(dir) } else { n }
    };
    if inside {
        if treat_convex_as_solid {
            Some((0.0, world_normal(enter_n), false, true))
        } else if exit <= limit {
            Some((exit, world_normal(exit_n), true, true))
        } else {
            None
        }
    } else {
        Some((enter, world_normal(enter_n), false, false))
    }
}

#[inline(always)]
fn box_ray_hit(
    local: DVec3,
    half: Vec3,
    dir: Vec3,
    axial: Option<(usize, f64)>,
    limit: f64,
    treat_convex_as_solid: bool,
) -> Option<(f64, Vec3, bool, bool)> {
    if let Some((axis, speed)) = axial {
        let (x, extent, direction) = match axis {
            0 if local.y.abs() <= f64::from(half.y) && local.z.abs() <= f64::from(half.z) => {
                (local.x, half.x, Vec3::X)
            }
            1 if local.x.abs() <= f64::from(half.x) && local.z.abs() <= f64::from(half.z) => {
                (local.y, half.y, Vec3::Y)
            }
            2 if local.x.abs() <= f64::from(half.x) && local.y.abs() <= f64::from(half.y) => {
                (local.z, half.z, Vec3::Z)
            }
            _ => return None,
        };
        let extent = f64::from(extent);
        let inside = x.abs() <= extent;
        let exit = inside && !treat_convex_as_solid;
        let positive = (speed > 0.) == exit;
        let face = if positive { extent } else { -extent };
        let n = if inside && !exit && x != face {
            -dir_unit(dir)
        } else if positive {
            direction
        } else {
            -direction
        };
        let t = if inside && !exit {
            0.
        } else {
            (face - x) / speed
        };
        return (t >= 0.).then_some((t, n, exit, inside));
    }
    let (enter, enter_n, exit, exit_n, inside) =
        slab_interval(local, dir, limit, DVec3::ZERO, Aabb3::new(-half, half))?;
    if inside {
        if treat_convex_as_solid {
            let n = if enter_n == Vec3::ZERO {
                -dir_unit(dir)
            } else {
                enter_n
            };
            Some((0.0, n, false, true))
        } else if exit <= limit {
            Some((exit, exit_n, true, true))
        } else {
            None
        }
    } else {
        let n = if enter_n == Vec3::ZERO {
            -dir_unit(dir)
        } else {
            enter_n
        };
        Some((enter, n, false, false))
    }
}

#[derive(Clone, Copy)]
struct StaticBest {
    t: f64,
    shape_id: ShapeId,
    subshape_id: u32,
    normal: Vec3,
    back_face: bool,
    started_inside: bool,
    body_id: BodyId,
    material: u16,
    user_data: u64,
}
impl StaticBest {
    #[inline(always)]
    fn record(best: &mut Option<Self>, limit: &mut f64, candidate: Self) {
        if candidate.t <= *limit
            && best.is_none_or(|b| {
                (candidate.t, candidate.shape_id, candidate.subshape_id)
                    < (b.t, b.shape_id, b.subshape_id)
            })
        {
            *best = Some(candidate);
            if candidate.t < *limit {
                *limit = max_f64(0.0, candidate.t);
            }
        }
    }
}
impl<P: WorldPos3> QueryContext3d<'_, P> {
    /// Cast a single-precision world ray.
    pub fn cast_ray<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.cast_ray_f64(ray.origin.to_dvec3(), ray.dir, ray.max_t as f64, f)
    }
    /// Cast a global ray, clipping at each chunk in double precision.
    pub fn cast_ray_f64<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        let f = f.into();
        if let Some(id) = self.single_mesh
            && self.static_only_tree().is_some()
            && self.s.ids.planes.is_empty()
            && self.s.chunks.entries.is_empty()
        {
            let f = validate_ray::<P>(o, dir, max_t, f)?;
            let sh = self.s.by_index(id.index);
            let slot = self.s.slot(sh.owner)?;
            if !f.accepts(sh, slot) {
                return Ok(None);
            }
            let d = sh.data();
            if let Shape3d::TriMesh(mesh) = d.shape.baked() {
                let (local, tf) = ray_frame(self.s.sim(slot), d, o);
                return Ok(mesh
                    .closest_ray_f64_with_mode(
                        tf,
                        local,
                        dir,
                        max_t,
                        f.back_face_mode,
                        self.s.config.simd_mode,
                    )
                    .map(|(t, normal, subshape_id, back_face)| {
                        RaySample {
                            t,
                            normal,
                            subshape_id,
                            back_face,
                            started_inside: false,
                            shape_id: id,
                        }
                        .finish(sh, o, dir)
                    }));
            }
        }
        if !self.static_leaves.is_empty()
            && !self.dirty
            && f.exclude_body.is_none()
            && f.excluded_bodies.is_empty()
            && f.exclude_shape.is_none()
            && f.sensor_mode == SensorMode::Include
            && (f.body_types & 1) != 0
            && self.planes(f).is_empty()
            && self.s.chunks.entries.is_empty()
            && let Some(tree) = self.static_only_tree()
        {
            return self.cast_ray_static_fast(tree, o, dir, max_t, f);
        }
        let mut best: Option<RaySample> = None;
        self.cast_ray_impl::<true, _>(o, dir, max_t, f, |hit, _| {
            if best.as_ref().is_none_or(|b| {
                (hit.t, hit.shape_id, hit.subshape_id) < (b.t, b.shape_id, b.subshape_id)
            }) {
                best = Some(hit);
            }
            CastControl3d::Clip(hit.t)
        })?;
        Ok(best.map(|h| h.finish(self.s.by_index(h.shape_id.index), o, dir)))
    }
    fn cast_ray_static_fast(
        &self,
        tree: &Bvh4Tree3d,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: QueryFilter3d<'_>,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        let f = validate_ray::<P>(o, dir, max_t, f)?;
        let mode = self.s.config.simd_mode;
        let axial = match (dir.x != 0., dir.y != 0., dir.z != 0.) {
            (true, false, false) => Some((0, f64::from(dir.x))),
            (false, true, false) => Some((1, f64::from(dir.y))),
            (false, false, true) => Some((2, f64::from(dir.z))),
            _ => None,
        };
        let d_f64 = dir.to_dvec3();
        let dd = d_f64.dot(d_f64);
        let fallback_normal = || -dir_unit(dir);
        let origin = ray_bounds(o);
        let mut limit_f64 = max_t;
        let mut best: Option<StaticBest> = None;

        tree.visit_aabb_sweep_closest_slots(
            origin,
            dir,
            narrow_up_f32(limit_f64),
            f.collision,
            mode,
            |slot| {
                let old = limit_f64;
                let leaf = &self.static_leaves[slot as usize];
                match leaf.kind {
                    LEAF_BOX => {
                        let local = -(leaf.position.to_dvec3() - o);
                        if let Some((t, n, back_face, started_inside)) = box_ray_hit(
                            local,
                            leaf.half,
                            dir,
                            axial,
                            limit_f64,
                            f.treat_convex_as_solid,
                        ) && (!back_face
                            || f.back_face_mode == BackFaceMode::CollideWithBackFaces)
                        {
                            StaticBest::record(
                                &mut best,
                                &mut limit_f64,
                                StaticBest {
                                    t,
                                    shape_id: leaf.id,
                                    subshape_id: 0,
                                    normal: n,
                                    back_face,
                                    started_inside,
                                    body_id: leaf.body,
                                    material: leaf.material,
                                    user_data: leaf.user_data,
                                },
                            );
                        }
                    }
                    LEAF_SPHERE => {
                        let local = -(leaf.position.to_dvec3() - o);
                        let radius = f64::from(leaf.radius);
                        let inside = local.length_squared() <= radius * radius;
                        if inside && f.treat_convex_as_solid {
                            StaticBest::record(
                                &mut best,
                                &mut limit_f64,
                                StaticBest {
                                    t: 0.0,
                                    shape_id: leaf.id,
                                    subshape_id: 0,
                                    normal: fallback_normal(),
                                    back_face: false,
                                    started_inside: true,
                                    body_id: leaf.body,
                                    material: leaf.material,
                                    user_data: leaf.user_data,
                                },
                            );
                        } else if !inside || f.back_face_mode == BackFaceMode::CollideWithBackFaces
                        {
                            let mid = -local.dot(d_f64) / dd;
                            let rem = radius * radius - (local + d_f64 * mid).length_squared();
                            if rem >= 0.0 {
                                let half = sqrt_f64(rem / dd);
                                let t = if inside { mid + half } else { mid - half };
                                if t >= 0.0 && t <= limit_f64 {
                                    let normal = (local + d_f64 * t)
                                        .sub_to_f32(DVec3::ZERO)
                                        .normalize_or_zero();
                                    StaticBest::record(
                                        &mut best,
                                        &mut limit_f64,
                                        StaticBest {
                                            t,
                                            shape_id: leaf.id,
                                            subshape_id: 0,
                                            normal,
                                            back_face: inside && !f.treat_convex_as_solid,
                                            started_inside: inside,
                                            body_id: leaf.body,
                                            material: leaf.material,
                                            user_data: leaf.user_data,
                                        },
                                    );
                                }
                            }
                        }
                    }
                    _ => {
                        self.refine_static_fallback(
                            tree,
                            slot,
                            o,
                            dir,
                            f,
                            axial,
                            mode,
                            &mut limit_f64,
                            &mut best,
                        );
                    }
                }
                (limit_f64 < old).then(|| narrow_up_f32(limit_f64))
            },
        );
        Ok(best.map(|h| WorldRayHit3d {
            t: h.t,
            point: P::from_dvec3(end(o, dir, h.t)),
            started_inside: h.started_inside,
            back_face: h.back_face,
            normal: h.normal,
            shape_id: h.shape_id,
            body_id: h.body_id,
            subshape_id: h.subshape_id,
            material: h.material,
            user_data: h.user_data,
        }))
    }
    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn refine_static_fallback(
        &self,
        tree: &Bvh4Tree3d,
        slot: u32,
        o: DVec3,
        dir: Vec3,
        f: QueryFilter3d<'_>,
        axial: Option<(usize, f64)>,
        mode: SimdMode,
        limit_f64: &mut f64,
        best: &mut Option<StaticBest>,
    ) {
        let leaf_id = tree.leaves()[slot as usize].leaf_id;
        let Some(sh) = self.s.shapes.get(leaf_id as usize) else {
            return;
        };
        let Some(&body_slot) = self.s.slots.get(sh.owner.index as usize) else {
            return;
        };
        if !f.accepts(sh, body_slot) {
            return;
        }
        let ray_opts = RayCastOptions3d {
            back_face_mode: f.back_face_mode,
            treat_convex_as_solid: f.treat_convex_as_solid,
        };
        let mut stopped = false;
        let mut on_hit = |sample: RaySample, slot_sh: &ShapeSlot3d| {
            if best.is_none_or(|b| {
                (sample.t, sample.shape_id, sample.subshape_id) < (b.t, b.shape_id, b.subshape_id)
            }) {
                let d = slot_sh.data();
                *best = Some(StaticBest {
                    t: sample.t,
                    shape_id: sample.shape_id,
                    subshape_id: sample.subshape_id,
                    normal: sample.normal,
                    back_face: sample.back_face,
                    started_inside: sample.started_inside,
                    body_id: slot_sh.owner,
                    material: subshape_material(d, sample.subshape_id),
                    user_data: d.user_data,
                });
            }
            CastControl3d::Clip(sample.t)
        };
        self.refine_shape::<true, _>(
            sh,
            self.s.sim(body_slot),
            true,
            o,
            dir,
            f,
            ray_opts,
            axial,
            mode,
            limit_f64,
            &mut stopped,
            &mut on_hit,
        );
    }
    /// Reject individual ray hits, including primitives of the same instance.
    pub fn cast_ray_with_collector<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
        accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        self.cast_ray_f64_with_collector(
            ray.origin.to_dvec3(),
            ray.dir,
            ray.max_t as f64,
            f,
            accept,
        )
    }
    /// Visit global ray intersections before selecting the nearest accepted hit.
    pub fn cast_ray_f64_with_collector<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
        mut accept: impl FnMut(&WorldRayHit3d<P>) -> bool,
    ) -> Res<Option<WorldRayHit3d<P>>> {
        let mut best: Option<WorldRayHit3d<P>> = None;
        self.cast_ray_impl::<false, _>(o, dir, max_t, f.into(), |sample, sh| {
            let hit = sample.finish(sh, o, dir);
            if accept(&hit)
                && best.as_ref().is_none_or(|b| {
                    (hit.t, hit.shape_id, hit.subshape_id) < (b.t, b.shape_id, b.subshape_id)
                })
            {
                best = Some(hit);
            }
            CastControl3d::Continue
        })?;
        Ok(best)
    }
    /// Cast a single-precision ray with explicit BVH pruning and early-out control.
    pub fn cast_ray_with_control<'a>(
        &self,
        ray: Ray3d,
        f: impl Into<QueryFilter3d<'a>>,
        on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        self.cast_ray_f64_with_control(ray.origin.to_dvec3(), ray.dir, ray.max_t as f64, f, on_hit)
    }
    /// Cast a global `f64` ray with explicit BVH pruning (`Clip`) and AnyHit (`Stop`) control.
    pub fn cast_ray_f64_with_control<'a>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: impl Into<QueryFilter3d<'a>>,
        mut on_hit: impl FnMut(&WorldRayHit3d<P>) -> CastControl3d,
    ) -> Res {
        self.cast_ray_impl::<false, _>(o, dir, max_t, f.into(), |h, sh| {
            on_hit(&h.finish(sh, o, dir))
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn refine_shape<const CLOSEST: bool, F>(
        &self,
        sh: &ShapeSlot3d,
        b: &BodySim3d<P>,
        proxy: bool,
        o: DVec3,
        dir: Vec3,
        f: QueryFilter3d<'_>,
        ray_opts: RayCastOptions3d,
        axial: Option<(usize, f64)>,
        mode: SimdMode,
        limit: &mut f64,
        stop: &mut bool,
        on_hit: &mut F,
    ) where
        F: FnMut(RaySample, &ShapeSlot3d) -> CastControl3d,
    {
        if *stop {
            return;
        }
        let fallback_normal = || -dir_unit(dir);
        let emit = |on_hit: &mut F,
                    sh: &ShapeSlot3d,
                    t: f64,
                    normal: Vec3,
                    subshape_id: u32,
                    back_face: bool,
                    started_inside: bool,
                    limit: &mut f64,
                    stop: &mut bool| {
            if *stop
                || t > *limit
                || (back_face && f.back_face_mode == BackFaceMode::IgnoreBackFaces)
            {
                return;
            }
            let hit = RaySample {
                t,
                started_inside,
                back_face,
                normal,
                shape_id: sh.id,
                subshape_id,
            };
            match on_hit(hit, sh) {
                CastControl3d::Continue => {}
                CastControl3d::Clip(next) => {
                    if next.is_finite() && next < *limit {
                        *limit = max_f64(0.0, next);
                    }
                }
                CastControl3d::Stop => {
                    *stop = true;
                }
            }
        };
        let d = sh.data();
        let shape = d.shape.baked();
        if let Shape3d::HalfSpace(h) = *shape {
            let n = (b.rotation * d.local_transform.q)
                .rotate(h.normal)
                .normalize_or_zero();
            let gap = (-instance_offset(b, d, o)).dot(n.to_dvec3()) - h.offset as f64;
            let speed = dir.to_dvec3().dot(n.to_dvec3());
            if gap <= 0.0 {
                if f.treat_convex_as_solid {
                    emit(
                        on_hit,
                        sh,
                        0.0,
                        fallback_normal(),
                        0,
                        false,
                        true,
                        limit,
                        stop,
                    );
                } else if speed > 0.0 {
                    let t = -gap / speed;
                    if t <= *limit {
                        emit(on_hit, sh, t, n, 0, true, true, limit, stop);
                    }
                }
            } else if speed < 0.0 {
                let t = -gap / speed;
                if t <= *limit {
                    emit(on_hit, sh, t, n, 0, false, false, limit, stop);
                }
            }
            return;
        }
        if !proxy && sh.proxy_owner == ProxyOwner::Disabled && !d.shape.is_concave() {
            return;
        }
        let (local, tf) = ray_frame(b, d, o);
        if d.shape.is_concave() {
            if CLOSEST && let Shape3d::TriMesh(mesh) = shape {
                if let Some((t, n, i, back)) =
                    mesh.closest_ray_f64_with_mode(tf, local, dir, *limit, f.back_face_mode, mode)
                {
                    emit(on_hit, sh, t, n, i, back, false, limit, stop);
                }
                return;
            }
            geom::visit_surface_ray_3d_with_simd_mode(
                &d.shape,
                tf,
                local,
                dir,
                *limit,
                f.back_face_mode,
                mode,
                |t, n, i, back| {
                    emit(on_hit, sh, t, n, i, back, false, limit, stop);
                },
            );
            return;
        }
        if matches!(shape, Shape3d::Sphere(_) | Shape3d::Capsule(_)) {
            if let Some((t, n, inside)) =
                round_ray(shape, tf.q, local, dir, f.treat_convex_as_solid)
            {
                emit(
                    on_hit,
                    sh,
                    t,
                    n,
                    0,
                    inside && !f.treat_convex_as_solid,
                    inside,
                    limit,
                    stop,
                );
            }
            return;
        }
        if let Shape3d::Box(cube) = shape {
            let hit = if tf.q == Quat::IDENTITY {
                box_ray_hit(
                    local,
                    cube.half_extents,
                    dir,
                    axial,
                    *limit,
                    f.treat_convex_as_solid,
                )
            } else {
                box_ray_hit_rotated(
                    local,
                    tf.q,
                    cube.half_extents,
                    dir,
                    *limit,
                    f.treat_convex_as_solid,
                )
            };
            if let Some((t, n, back_face, started_inside)) = hit {
                emit(on_hit, sh, t, n, 0, back_face, started_inside, limit, stop);
            }
            return;
        }
        let bounds = d.shape.compute_aabb(tf);
        let Some((entry, _, _, _, inside)) = slab_interval(local, dir, *limit, DVec3::ZERO, bounds)
        else {
            return;
        };
        // Back off by a few local ulps to keep the ray outside convex solids.
        let span = (bounds.max - bounds.min).abs();
        let radius = max_f32(span.x, max_f32(span.y, span.z));
        let speed = max_f32(abs_f32(dir.x), max_f32(abs_f32(dir.y), abs_f32(dir.z)));
        let offset = if inside {
            0.0
        } else {
            max_f64(
                0.0,
                entry - f64::from(radius * (16.0 * f32::EPSILON)) / f64::from(speed),
            )
        };
        let cur_limit = *limit;
        let ray = Ray3d {
            origin: end(local, dir, offset).sub_to_f32(DVec3::ZERO),
            dir,
            max_t: min_f32(((cur_limit - offset) as f32).next_up(), f32::MAX),
        };
        if let Some(hit) = geom::raycast_shape_3d_with_options(&d.shape, tf, ray, ray_opts, mode) {
            let t = offset + f64::from(hit.t);
            if t <= *limit {
                let started_inside = inside
                    && (!f.treat_convex_as_solid || t == 0.0)
                    && geom::point_in_shape_3d(&d.shape, tf, ray.origin);
                emit(
                    on_hit,
                    sh,
                    t,
                    hit.normal,
                    hit.subshape_id,
                    hit.back_face,
                    started_inside,
                    limit,
                    stop,
                );
            }
        }
    }
    fn cast_ray_impl<const CLOSEST: bool, F>(
        &self,
        o: DVec3,
        dir: Vec3,
        max_t: f64,
        f: QueryFilter3d<'_>,
        mut on_hit: F,
    ) -> Res
    where
        F: FnMut(RaySample, &ShapeSlot3d) -> CastControl3d,
    {
        let f = validate_ray::<P>(o, dir, max_t, f)?;
        let mode = self.s.config.simd_mode;
        let ray_opts = RayCastOptions3d {
            back_face_mode: f.back_face_mode,
            treat_convex_as_solid: f.treat_convex_as_solid,
        };
        let axial = match (dir.x != 0., dir.y != 0., dir.z != 0.) {
            (true, false, false) => Some((0, f64::from(dir.x))),
            (false, true, false) => Some((1, f64::from(dir.y))),
            (false, false, true) => Some((2, f64::from(dir.z))),
            _ => None,
        };
        let fallback_normal = || -dir_unit(dir);
        let mut limit_f64 = max_t;
        let mut stopped = false;

        let emit = |on_hit: &mut F,
                    sh: &ShapeSlot3d,
                    t: f64,
                    normal: Vec3,
                    subshape_id: u32,
                    back_face: bool,
                    started_inside: bool,
                    limit: &mut f64,
                    stop: &mut bool| {
            if *stop
                || t > *limit
                || (back_face && f.back_face_mode == BackFaceMode::IgnoreBackFaces)
            {
                return;
            }
            let hit = RaySample {
                t,
                started_inside,
                back_face,
                normal,
                shape_id: sh.id,
                subshape_id,
            };
            match on_hit(hit, sh) {
                CastControl3d::Continue => {}
                CastControl3d::Clip(next) => {
                    if next.is_finite() && next < *limit {
                        *limit = max_f64(0.0, next);
                    }
                }
                CastControl3d::Stop => {
                    *stop = true;
                }
            }
        };

        let refine = |on_hit: &mut F,
                      sh: &ShapeSlot3d,
                      b: &BodySim3d<P>,
                      proxy: bool,
                      limit: &mut f64,
                      stop: &mut bool| {
            self.refine_shape::<CLOSEST, _>(
                sh, b, proxy, o, dir, f, ray_opts, axial, mode, limit, stop, on_hit,
            );
        };

        for &id in self.planes(f) {
            if stopped {
                return Ok(());
            }
            let sh = self.s.by_index(id.index);
            if let Ok(slot) = self.s.slot(sh.owner)
                && f.accepts(sh, slot)
            {
                refine(
                    &mut on_hit,
                    sh,
                    self.s.sim(slot),
                    false,
                    &mut limit_f64,
                    &mut stopped,
                );
            }
        }

        if self.dirty {
            for i in self.pending_ids() {
                if stopped {
                    return Ok(());
                }
                let sh = self.s.by_index(i);
                if sh.proxy_owner != ProxyOwner::Disabled
                    && slab_interval(o, dir, limit_f64, DVec3::ZERO, self.s.bounds(sh)).is_some()
                    && let Ok(slot) = self.s.slot(sh.owner)
                    && f.accepts(sh, slot)
                {
                    refine(
                        &mut on_hit,
                        sh,
                        self.s.sim(slot),
                        true,
                        &mut limit_f64,
                        &mut stopped,
                    );
                }
            }
        }
        let origin = ray_bounds(o);
        let all = !self.dirty && f.unrestricted();
        for tree in self.trees(f) {
            if stopped {
                return Ok(());
            }
            let mut test = |i, limit: &mut f64, stop: &mut bool| {
                self.committed_members(i, |sh| {
                    if *stop {
                        return;
                    }
                    let Some(&slot) = self.s.slots.get(sh.owner.index as usize) else {
                        return;
                    };
                    if f.accepts_candidate(sh, slot, all) {
                        refine(&mut on_hit, sh, self.s.sim(slot), true, limit, stop);
                    }
                });
            };
            if CLOSEST && axial.is_some() {
                // A point for exactly representable origins, otherwise the
                // outward f32 enclosure. Every leaf still refines in f64.
                tree.visit_aabb_sweep_closest(
                    origin,
                    dir,
                    narrow_up_f32(limit_f64),
                    f.collision,
                    mode,
                    |i| {
                        let old = limit_f64;
                        test(i, &mut limit_f64, &mut stopped);
                        (limit_f64 < old).then(|| narrow_up_f32(limit_f64))
                    },
                );
            } else {
                visit_prepared_ray(
                    tree,
                    origin,
                    dir,
                    f.collision,
                    mode,
                    &mut limit_f64,
                    &mut stopped,
                    |leaf, _, limit, stop| test(leaf.leaf_id, limit, stop),
                );
            }
        }

        if !stopped && f.body_types & 1 != 0 && !self.s.chunks.entries.is_empty() {
            visit_prepared_ray(
                &self.s.chunks.tree,
                origin,
                dir,
                f.collision,
                mode,
                &mut limit_f64,
                &mut stopped,
                |chunk_leaf, _chunk_t, limit, stop| {
                    let c = &self.s.chunks.entries[chunk_leaf.leaf_id as usize];
                    let local_o = DVec3::new(
                        o.x - c.blas.origin.x,
                        o.y - c.blas.origin.y,
                        o.z - c.blas.origin.z,
                    );
                    if c.stream.is_none() {
                        if f.body_types & 1 == 0 || f.exclude_body == Some(c.body) {
                            return;
                        }
                        visit_bvh4_ray_f64(
                            &c.blas.tree,
                            local_o,
                            dir,
                            f.collision,
                            mode,
                            limit,
                            stop,
                            |leaf, _entry_t, limit, stop| {
                                let Some((enter, enter_n, exit, exit_n, inside)) =
                                    slab_interval(local_o, dir, *limit, DVec3::ZERO, leaf.bounds)
                                else {
                                    return;
                                };
                                let Some(id) = c.shape(leaf.leaf_id) else {
                                    return;
                                };
                                let Ok(sh) = self.s.shape(id) else {
                                    return;
                                };
                                let Ok(slot) = self.s.slot(sh.owner) else {
                                    return;
                                };
                                if !f.accepts(sh, slot) {
                                    return;
                                }
                                if inside {
                                    if f.treat_convex_as_solid {
                                        let n = if enter_n == Vec3::ZERO {
                                            fallback_normal()
                                        } else {
                                            enter_n
                                        };
                                        emit(
                                            &mut on_hit,
                                            sh,
                                            0.0,
                                            n,
                                            leaf.leaf_id,
                                            false,
                                            true,
                                            limit,
                                            stop,
                                        );
                                    } else if exit <= *limit {
                                        emit(
                                            &mut on_hit,
                                            sh,
                                            exit,
                                            exit_n,
                                            leaf.leaf_id,
                                            true,
                                            true,
                                            limit,
                                            stop,
                                        );
                                    }
                                } else {
                                    let n = if enter_n == Vec3::ZERO {
                                        fallback_normal()
                                    } else {
                                        enter_n
                                    };
                                    emit(
                                        &mut on_hit,
                                        sh,
                                        enter,
                                        n,
                                        leaf.leaf_id,
                                        false,
                                        false,
                                        limit,
                                        stop,
                                    );
                                }
                            },
                        );
                    } else {
                        visit_bvh4_ray_f64(
                            &c.blas.tree,
                            local_o,
                            dir,
                            f.collision,
                            mode,
                            limit,
                            stop,
                            |leaf, _entry_t, limit, stop| {
                                let Some(id) = c.shape(leaf.leaf_id) else {
                                    return;
                                };
                                let sh = self.s.by_index(id.index);
                                let Ok(slot) = self.s.slot(sh.owner) else {
                                    return;
                                };
                                if f.accepts(sh, slot) {
                                    refine(&mut on_hit, sh, self.s.sim(slot), false, limit, stop);
                                }
                            },
                        );
                    }
                },
            );
        }
        Ok(())
    }
}
pub(in crate::world) fn dir_unit(dir: Vec3) -> Vec3 {
    let a = dir.abs();
    let m = max_f32(a.x, max_f32(a.y, a.z));
    if m == 0.0 {
        Vec3::ZERO
    } else {
        Vec3::new(dir.x / m, dir.y / m, dir.z / m).normalize_or_zero()
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::world) fn visit_bvh4_ray_f64<F>(
    tree: &Bvh4Tree3d,
    origin: DVec3,
    dir: Vec3,
    filter: CollisionFilter,
    mode: SimdMode,
    limit_f64: &mut f64,
    stopped: &mut bool,
    visit_leaf: F,
) where
    F: FnMut(&Bvh4Leaf3d, f64, &mut f64, &mut bool),
{
    if !*stopped && tree.node_count() != 0 {
        visit_prepared_ray(
            tree,
            ray_bounds(origin),
            dir,
            filter,
            mode,
            limit_f64,
            stopped,
            visit_leaf,
        );
    }
}

fn ray_bounds(origin: DVec3) -> Aabb3 {
    let exact = origin.sub_to_f32(DVec3::ZERO);
    if exact.to_dvec3() == origin {
        return Aabb3::new(exact, exact);
    }
    let lo = Vec3::new(
        narrow_down_f32(origin.x),
        narrow_down_f32(origin.y),
        narrow_down_f32(origin.z),
    );
    let hi = Vec3::new(
        narrow_up_f32(origin.x),
        narrow_up_f32(origin.y),
        narrow_up_f32(origin.z),
    );
    Aabb3::new(lo, hi)
}

#[allow(clippy::too_many_arguments)]
fn visit_prepared_ray(
    tree: &Bvh4Tree3d,
    bounds: Aabb3,
    dir: Vec3,
    filter: CollisionFilter,
    mode: SimdMode,
    limit_f64: &mut f64,
    stopped: &mut bool,
    mut visit_leaf: impl FnMut(&Bvh4Leaf3d, f64, &mut f64, &mut bool),
) {
    let (lo, hi) = (bounds.min, bounds.max);
    let max_t = narrow_up_f32(*limit_f64);
    let mut refine = |leaf: &Bvh4Leaf3d, entry: f32, current: f32| {
        if !*stopped {
            visit_leaf(leaf, f64::from(entry), limit_f64, stopped);
        }
        let bound = narrow_up_f32(*limit_f64);
        if *stopped {
            VisitControl::Stop
        } else if bound < current {
            VisitControl::Clip(bound)
        } else {
            VisitControl::Continue
        }
    };
    if lo == hi {
        tree.visit_ray_candidates(
            Ray3d {
                origin: lo,
                dir,
                max_t,
            },
            filter,
            mode,
            refine,
        );
    } else {
        // A rounded origin can miss a grazing slab. Sweep the enclosing interval
        // through the same ordered visitor and keep the exact f64 clip at the leaf.
        tree.cast_aabb_sweep(
            Aabb3::new(lo, hi),
            dir,
            max_t,
            filter,
            mode,
            |leaf, entry, current| match refine(leaf, entry, current) {
                VisitControl::Continue => None,
                VisitControl::Clip(t) => Some(t),
                VisitControl::Stop => Some(0.),
            },
        );
    }
}

#[inline]
fn ray_frame<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d, o: DVec3) -> (DVec3, Transform3) {
    let local = -instance_offset(b, d, o);
    let tf = Transform3 {
        p: Vec3::ZERO,
        q: if d.local_transform.q == Quat::IDENTITY {
            b.rotation
        } else {
            b.rotation * d.local_transform.q
        },
    };
    (local, tf)
}
pub(in crate::world) fn instance<P: WorldPos3>(b: &BodySim3d<P>, d: &ShapeDesc3d) -> DVec3 {
    b.position
        .to_dvec3()
        .offset(b.rotation.rotate(d.local_transform.p))
}
pub(in crate::world) fn instance_offset<P: WorldPos3>(
    b: &BodySim3d<P>,
    d: &ShapeDesc3d,
    anchor: DVec3,
) -> DVec3 {
    if d.local_transform.p == Vec3::ZERO {
        return b.position.to_dvec3() - anchor;
    }
    compensated_offset_3d(
        b.position.to_dvec3(),
        b.rotation.rotate(d.local_transform.p),
        anchor,
    )
}
pub(in crate::world) fn relative_instance<P: WorldPos3>(
    b: &BodySim3d<P>,
    d: &ShapeDesc3d,
    origin: DVec3,
) -> Transform3 {
    Transform3 {
        p: instance_offset(b, d, origin).sub_to_f32(DVec3::ZERO),
        q: b.rotation * d.local_transform.q,
    }
}
pub(super) fn relative_shape<'a, P: WorldPos3>(
    body: &BodySim3d<P>,
    origin: P,
    desc: &'a ShapeDesc3d,
    plane: Option<&'a Shape3d>,
) -> (&'a Shape3d, Transform3) {
    match plane {
        Some(h) => (h, Transform3::IDENTITY),
        None => (&desc.shape, pose(body, origin.to_dvec3(), desc)),
    }
}
// Solve both hemispheres and the finite cylindrical band in the instance
// frame, keeping the origin and root parameters in double precision.
fn round_ray(
    shape: &Shape3d,
    q: Quat,
    o: DVec3,
    dir: Vec3,
    solid: bool,
) -> Option<(f64, Vec3, bool)> {
    let (a, b, r) = match shape {
        Shape3d::Sphere(s) => (s.center, s.center, s.radius),
        Shape3d::Capsule(c) => (c.a, c.b, c.radius),
        _ => return None,
    };
    let p = o - q.rotate(a).to_dvec3();
    let axis = q.rotate(b - a).to_dvec3();
    let d = dir.to_dvec3();
    let len = axis.length();
    let u = if len > 0. { axis / len } else { DVec3::ZERO };
    let radius = f64::from(r);
    let inside = (p - u * clamp_f64(p.dot(u), 0., len)).length_squared() <= radius * radius;
    if inside && solid {
        return Some((0., -dir_unit(dir), true));
    }
    let mut best = f64::INFINITY;
    let mut normal = Vec3::ZERO;
    for region in 0..if len == 0. { 1 } else { 3 } {
        let (v, w) = match region {
            0 => (p, d),
            1 => (p - axis, d),
            _ => (p - u * p.dot(u), d - u * d.dot(u)),
        };
        let dd = w.dot(w);
        if dd == 0. {
            continue;
        }
        let mid = -v.dot(w) / dd;
        let rem = radius * radius - (v + w * mid).length_squared();
        if rem < 0. {
            continue;
        }
        let half = sqrt_f64(rem / dd);
        let t = if inside { mid + half } else { mid - half };
        if !(0.0..best).contains(&t) {
            continue;
        }
        let h = (p + d * t).dot(u);
        if match region {
            0 => h <= 0.,
            1 => h >= len,
            _ => (0.0..=len).contains(&h),
        } {
            best = t;
            normal = (v + w * t).sub_to_f32(DVec3::ZERO).normalize_or_zero();
        }
    }
    best.is_finite().then_some((best, normal, inside))
}

#[inline(always)]
fn slab_interval_dvec3(
    o: DVec3,
    d: DVec3,
    limit: f64,
    a: Aabb3,
) -> Option<(f64, Vec3, f64, Vec3, bool)> {
    let mut enter = 0.0_f64;
    let mut exit = f64::INFINITY;
    let mut enter_n = Vec3::ZERO;
    let mut exit_n = Vec3::ZERO;
    let mut inside = true;
    for (offset, speed, lo, hi, axis) in [
        (o.x, d.x, a.min.x as f64, a.max.x as f64, Vec3::X),
        (o.y, d.y, a.min.y as f64, a.max.y as f64, Vec3::Y),
        (o.z, d.z, a.min.z as f64, a.max.z as f64, Vec3::Z),
    ] {
        if offset < lo || offset > hi {
            inside = false;
        }
        if speed == 0.0 {
            if offset < lo || offset > hi {
                return None;
            }
            continue;
        }
        let l = (lo - offset) / speed;
        let h = (hi - offset) / speed;
        let (t0, n0, t1, n1) = if speed > 0.0 {
            (l, -axis, h, axis)
        } else {
            (h, axis, l, -axis)
        };
        if t0 >= enter {
            enter = t0;
            enter_n = n0;
        }
        if t1 <= exit {
            exit = t1;
            exit_n = n1;
        }
        if enter > min_f64(exit, limit) {
            return None;
        }
    }
    (enter <= limit && exit >= 0.0).then_some((enter, enter_n, exit, exit_n, inside))
}

pub(in crate::world) fn slab_interval(
    o: DVec3,
    d: Vec3,
    limit: f64,
    origin: DVec3,
    a: Aabb3,
) -> Option<(f64, Vec3, f64, Vec3, bool)> {
    slab_interval_dvec3(o - origin, d.to_dvec3(), limit, a)
}

#[cfg(all(test, feature = "f64-world"))]
mod ray_bvh_tests {
    use super::*;

    #[test]
    fn m4_p0_5_bvh_leaf_visit_count_is_logarithmic_at_100km() {
        let base = 100_000.123_456_7_f64;
        let mut w = World3dF64::new();
        let unit = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        for iz in 0..100 {
            for ix in 0..100 {
                let p = DVec3::new(base + (ix as f64) * 2.0, 0.0, base + (iz as f64) * 2.0);
                let b = w.create_body(BodyDesc3d::static_at(p)).unwrap();
                w.attach_shape(b, unit.clone()).unwrap();
            }
        }
        w.sync_queries().unwrap();

        let o = DVec3::new(base - 5.0, 0.0, base - 5.0);
        let dir = Vec3::new(1.0, 0.0, 1.0);
        let mut limit = 300.0_f64;
        let mut stopped = false;
        let mut leaves_visited = 0usize;
        visit_bvh4_ray_f64(
            w.layers.static_tree.committed(),
            o,
            dir,
            CollisionFilter::ALL,
            SimdMode::Scalar4,
            &mut limit,
            &mut stopped,
            |leaf, _entry, lim, _stop| {
                leaves_visited += 1;
                if let Some((enter, _, _, _, _)) =
                    slab_interval(o, dir, *lim, DVec3::ZERO, leaf.bounds)
                {
                    *lim = min_f64(*lim, enter);
                }
            },
        );
        assert!(
            leaves_visited > 0 && leaves_visited < 64,
            "expected O(log N) BVH leaf visits on 10k grid at 100km, got {leaves_visited}"
        );
    }
}

#[test]
fn rounded_query_origin_keeps_grazing_hits_and_stops_collector() {
    let mut w = World3d::new();
    // The exact gap is 4 mm, but rounding to the nearest f32 yields 7.8125 mm.
    // Identical unpadded leaves exercise the inclusive clip and early termination.
    let leaves = (0..2)
        .map(|leaf_id| Bvh4Leaf3d {
            bounds: Aabb3::new(
                Vec3::new(99_999.5, 0.5, -0.5),
                Vec3::new(100_000.5, 1.5, 0.5),
            ),
            leaf_id,
            filter: CollisionFilter::ALL,
            tie_key: u64::from(leaf_id),
        })
        .collect();
    w.mount_static_chunk(StaticChunkBvh4_3d::prepare(DVec3::ZERO, leaves))
        .unwrap();
    w.sync_queries().unwrap();
    let x = 100_000.504;
    let mut count = 0;
    w.cast_ray_f64_with_control(
        DVec3::new(x, 0., 0.),
        Vec3::new(-0.003, 1., 0.),
        1.5,
        QueryFilter3d::ALL,
        |_| {
            count += 1;
            CastControl3d::Stop
        },
    )
    .unwrap();
    assert_eq!(count, 1);
    #[cfg(feature = "f64-world")]
    {
        let mut precise = World3dF64::new();
        let id = precise
            .create_body(BodyDesc3d::static_at(DVec3::new(100_000., 1., 0.)))
            .unwrap();
        precise
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
            )
            .unwrap();
        precise.sync_queries().unwrap();
        assert!(
            precise
                .project_point(DVec3::new(x, 1., 0.), 0.005, QueryFilter3d::ALL)
                .unwrap()
                .is_some()
        );
    }
}

#[cfg(all(test, feature = "f64-world"))]
#[test]
fn ray_and_overlap_preserve_both_fixture_cancellation_orders() {
    let large = (1u64 << 54) as f64;
    for (body, offset, origin, dir) in [
        (large, 1., large, Vec3::X),
        (-large, large as f32, 1., -Vec3::X),
    ] {
        for shape in [
            Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()),
            Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()),
        ] {
            let mut w = World3dF64::new();
            let id = w
                .create_body(BodyDesc3d::static_at(DVec3::X * body))
                .unwrap();
            let mut d = ShapeDesc3d::new(shape);
            d.local_transform.p = Vec3::X * offset;
            w.attach_shape(id, d).unwrap();
            w.sync_queries().unwrap();
            let o = DVec3::X * origin;
            let hit = w
                .cast_ray_f64(o, dir, 2., QueryFilter3d::ALL)
                .unwrap()
                .unwrap();
            assert_eq!((hit.t, hit.started_inside), (0.5, false));
            let mut out = Vec::new();
            w.overlap_point(o, QueryFilter3d::ALL, &mut out).unwrap();
            assert!(out.is_empty());
        }
    }
}

#[test]
fn static_raycast_fast_path_respects_partial_open_query_filter() {
    let mut w = World3d::new();
    let b0 = w
        .create_body(BodyDesc3d::static_at(Vec3::new(2.0, 2.0, 0.0)))
        .unwrap();
    let mut d0 = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    d0.filter = CollisionFilter::new(1, 0);
    let _s0 = w.attach_shape(b0, d0).unwrap();

    let b1 = w
        .create_body(BodyDesc3d::static_at(Vec3::new(4.0, 4.0, 0.0)))
        .unwrap();
    let mut d1 = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    d1.filter = CollisionFilter::new(1, 1);
    let s1 = w.attach_shape(b1, d1).unwrap();

    w.sync_queries().unwrap();

    let qf = QueryFilter3d {
        collision: CollisionFilter::new(u32::MAX, 1),
        ..QueryFilter3d::ALL
    };
    let ray = Ray3d {
        origin: Vec3::ZERO,
        dir: Vec3::new(1.0, 1.0, 0.0),
        max_t: 10.0,
    };
    let hit = w
        .cast_ray(ray, qf)
        .unwrap()
        .expect("should hit b1 and skip b0");
    assert_eq!(hit.body_id, b1);
    assert_eq!(hit.shape_id, s1);

    let collector_hit = w
        .cast_ray_with_collector(ray, qf, |_| true)
        .unwrap()
        .expect("collector hit");
    assert_eq!(collector_hit.shape_id, s1);
    assert_eq!(collector_hit.body_id, b1);
}
