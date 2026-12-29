//! Deterministic radial 3D explosions with surface-area scaling, distance falloff, and static occlusion.
use super::*;
use ::core::f32::consts::PI;

/// Radial explosion parameters for [`World3dCore::explode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExplosionDesc3d<'a, P = Vec3> {
    /// World-space explosion center.
    pub position: P,
    /// Inner full-strength blast radius in metres (`>= 0.0`).
    pub radius: f32,
    /// Linear distance falloff width beyond `radius` in metres (`>= 0.0`).
    pub falloff: f32,
    /// Peak radial impulse per unit projected surface area (`N·s / m²`).
    pub impulse_per_area: f32,
    /// Spatial query filter controlling eligible target shapes and collision layers.
    pub filter: QueryFilter3d<'a>,
    /// When `true`, cast a static occlusion ray from `position` to each target and shield bodies
    /// behind static geometry.
    pub occlusion: bool,
}

/// Radial explosion parameters in double-precision world coordinates.
#[cfg(feature = "f64-world")]
pub type ExplosionDesc3dF64<'a> = ExplosionDesc3d<'a, DVec3>;

/// Summary of a radial blast.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExplosionReport3d {
    /// Number of distinct rigid bodies and links receiving a nonzero impulse.
    pub affected_bodies: usize,
    /// Number of localized samples collected.
    pub damage_samples: usize,
}

/// Per-shape blast impulse before rigid-body aggregation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExplosionDamageSample3d<P = Vec3> {
    /// Shape owner.
    pub body: BodyId,
    /// Shape receiving the impulse.
    pub shape: ShapeId,
    /// World-space application point.
    pub point: P,
    /// World-space impulse.
    pub impulse: Vec3,
    /// Application point relative to the body origin, in body axes.
    pub local_point: Vec3,
    /// Impulse in body axes, including projected area and distance attenuation.
    pub local_impulse: Vec3,
    /// Linear attenuation multiplier, one inside the blast radius.
    pub falloff: f32,
    /// Distance from the blast origin.
    pub distance: f32,
}

/// Reusable blast storage. Sample collection is opt-in.
#[derive(Default)]
pub struct ExplosionScratch3d<P = Vec3> {
    candidates: Vec<(BodyId, ShapeId)>,
    impulses: Vec<(BodyId, Vec3, Vec3)>,
    samples: Vec<ExplosionDamageSample3d<P>>,
    collect_damage: bool,
    #[cfg(feature = "articulation")]
    links: Vec<(ArticulationLinkId, ShapeId, P, Vec3)>,
    #[cfg(feature = "articulation")]
    trial: Option<ArticulationTree>,
}

impl<P> ExplosionScratch3d<P> {
    /// Reserves storage for a maximum number of shapes and dynamic bodies per blast.
    pub fn reserve(&mut self, shapes: usize, bodies: usize) -> Res {
        rollback::reserve(&mut self.candidates, shapes)?;
        rollback::reserve(&mut self.impulses, bodies)?;
        #[cfg(feature = "articulation")]
        rollback::reserve(&mut self.links, shapes)?;
        rollback::reserve(&mut self.samples, shapes)
    }

    /// Enables samples from eligible dynamic and static shapes.
    pub fn set_collect_damage(&mut self, enabled: bool) {
        self.collect_damage = enabled;
    }

    /// Returns samples from the last completed blast in body and shape ID order.
    pub fn damage_samples(&self) -> &[ExplosionDamageSample3d<P>] {
        &self.samples
    }
}

impl<'a, P> ExplosionDesc3d<'a, P> {
    /// Constructs an explosion descriptor with [`QueryFilter3d::ALL`] and static occlusion enabled.
    #[inline]
    pub const fn new(position: P, radius: f32, falloff: f32, impulse_per_area: f32) -> Self {
        Self {
            position,
            radius,
            falloff,
            impulse_per_area,
            filter: QueryFilter3d::ALL,
            occlusion: true,
        }
    }
}

impl<P: Default> Default for ExplosionDesc3d<'static, P> {
    fn default() -> Self {
        Self::new(P::default(), 0.0, 0.0, 0.0)
    }
}

/// Exact 2D convex-hull area of two disks with radii `r1`, `r2` separated by distance `d`.
fn two_disk_hull_area(r1: f32, r2: f32, d: f32) -> f32 {
    let big = max_f32(r1, r2);
    let small = min_f32(r1, r2);
    let dr = big - small;
    if d <= dr {
        return PI * big * big;
    }
    let chord = sqrt_f32(max_f32(0.0, d * d - dr * dr));
    let alpha = atan2(dr, chord);
    let half_pi = ::core::f32::consts::FRAC_PI_2;
    big * big * (half_pi + alpha) + small * small * (half_pi - alpha) + (big + small) * chord
}

/// Exact projected silhouette area of a sharp or Minkowski-rounded frustum along unit `u`.
fn tapered_cylinder_projected_area(c: &TaperedCylinder3d, u: Vec3) -> f32 {
    let cos_t = abs_f32(u.y);
    let sin_t = sqrt_f32(max_f32(0.0, u.x * u.x + u.z * u.z));
    let r_cvx = c.convex_radius;
    // Compute shrunken core frustum dimensions (matching `TaperedCylinder3d::core_frustum`).
    let (h_core, rt_core, rb_core) = if r_cvx <= 0.0 {
        (c.half_height, c.top_radius, c.bottom_radius)
    } else {
        let h = c.half_height;
        let rt = c.top_radius;
        let rb = c.bottom_radius;
        let height = 2.0 * h;
        let dr = rt - rb;
        let side_len = sqrt_f32(dr * dr + height * height);
        let n_r = height / side_len;
        let n_y = -dr / side_len;
        let mut y_top = h - r_cvx;
        let mut r_top = rt - r_cvx * (1.0 - n_y) / n_r;
        if r_top < 0.0 {
            r_top = 0.0;
            if n_y > 0.0 {
                y_top = h + (rt * n_r - r_cvx) / n_y;
            }
        }
        let mut y_bot = -h + r_cvx;
        let mut r_bot = rb - r_cvx * (1.0 + n_y) / n_r;
        if r_bot < 0.0 {
            r_bot = 0.0;
            if n_y < 0.0 {
                y_bot = -h + (rb * n_r - r_cvx) / n_y;
            }
        }
        (max_f32(0.0, 0.5 * (y_top - y_bot)), r_top, r_bot)
    };

    let big = max_f32(rt_core, rb_core);
    let small = min_f32(rt_core, rb_core);
    let dr = big - small;
    let d_proj = 2.0 * h_core * sin_t;

    let (core_area, core_perim) = if cos_t <= 1.0e-7 {
        // Pure side silhouette: trapezoid of width 2*big .. 2*small and height 2*h_core.
        let area = d_proj * (big + small);
        let slant = sqrt_f32(dr * dr + d_proj * d_proj);
        let perim = 2.0 * (big + small + slant);
        (area, perim)
    } else if d_proj <= cos_t * dr {
        // Smaller cap projects strictly inside larger cap ellipse.
        let area = PI * big * big * cos_t;
        // Ramanujan ellipse perimeter approximation (accurate to < 0.005% for all cos_t in [0, 1]).
        let perim = if r_cvx > 0.0 {
            PI * big * (3.0 * (1.0 + cos_t) - sqrt_f32((3.0 + cos_t) * (1.0 + 3.0 * cos_t)))
        } else {
            0.0
        };
        (area, perim)
    } else {
        // Affine stretch by 1/cos_t maps both coaxial cap ellipses into circles (big, small)
        // separated by d_proj / cos_t.
        let c_dr = cos_t * dr;
        let chord = sqrt_f32(max_f32(0.0, d_proj * d_proj - c_dr * c_dr));
        let alpha = atan2(c_dr, chord);
        let half_pi = ::core::f32::consts::FRAC_PI_2;
        let area = cos_t * (big * big * (half_pi + alpha) + small * small * (half_pi - alpha))
            + (big + small) * chord;
        let perim = if r_cvx > 0.0 {
            let sin_a = c_dr / d_proj;
            let cos_a = chord / d_proj;
            let tx = dr * cos_a;
            let ty = d_proj - dr * cos_t * sin_a;
            let tangent_seg = sqrt_f32(tx * tx + ty * ty);
            let ell_factor = 3.0 * (1.0 + cos_t) - sqrt_f32((3.0 + cos_t) * (1.0 + 3.0 * cos_t));
            let big_arc = big * ell_factor * (half_pi + alpha);
            let small_arc = small * ell_factor * (half_pi - alpha);
            2.0 * tangent_seg + big_arc + small_arc
        } else {
            0.0
        };
        (area, perim)
    };
    if r_cvx > 0.0 {
        core_area + core_perim * r_cvx + PI * r_cvx * r_cvx
    } else {
        core_area
    }
}

// Streamed terrain is a surface, not a convex solid. Sample the projected
// area of the closest primitive selected by the point query.
fn surface_triangle(shape: &Shape3d, index: u32) -> Option<[Vec3; 3]> {
    match shape.baked() {
        Shape3d::TriMesh(mesh) => Some(
            mesh.indices()
                .get(index as usize)?
                .map(|i| mesh.vertices()[i as usize]),
        ),
        Shape3d::HeightField(grid) => {
            let (x, z, tri) = grid.decode_subshape_id(index)?;
            grid.triangle(x, z, tri)
        }
        Shape3d::Voxels(grid) => {
            let (x, y, z, face, tri) = grid.decode_subshape_id(index)?;
            grid.face_triangle(x, y, z, face, tri)
        }
        _ => None,
    }
}

/// Analytic projected cross-sectional area of a convex shape along a unit local direction `u`.
pub(super) fn projected_area_3d(shape: &Shape3d, u: Vec3) -> f32 {
    let au = u.abs();
    let area = match shape.baked() {
        Shape3d::Sphere(s) => PI * s.radius * s.radius,
        Shape3d::Box(b) => {
            let h = b.half_extents;
            4.0 * (h.y * h.z * au.x + h.x * h.z * au.y + h.x * h.y * au.z)
        }
        Shape3d::Capsule(c) => {
            let axis = c.b - c.a;
            PI * c.radius * c.radius + 2.0 * c.radius * axis.cross(u).length()
        }
        Shape3d::TaperedCapsule(c) => {
            let d = (c.b - c.a).cross(u).length();
            two_disk_hull_area(c.radius_a, c.radius_b, d)
        }
        Shape3d::Cylinder(c) => {
            let sin_theta = sqrt_f32(max_f32(0.0, u.x * u.x + u.z * u.z));
            PI * c.radius * c.radius * au.y + 4.0 * c.radius * c.half_height * sin_theta
        }
        Shape3d::TaperedCylinder(c) => tapered_cylinder_projected_area(c, u),
        Shape3d::ConvexHull(h) => {
            let verts = h.vertices();
            let planes = h.planes();
            let mut sum = 0.0_f32;
            for (fi, plane) in planes.iter().enumerate() {
                let mut it = h.face_vertex_indices(fi);
                let Some(i0) = it.next() else { continue };
                let Some(mut prev) = it.next() else { continue };
                let v0 = verts[i0 as usize];
                let mut face_area = 0.0_f32;
                for cur in it {
                    let e1 = verts[prev as usize] - v0;
                    let e2 = verts[cur as usize] - v0;
                    face_area += 0.5 * e1.cross(e2).length();
                    prev = cur;
                }
                sum += face_area * abs_f32(plane.normal.dot(u));
            }
            let r = h.radius();
            let mut perim = 0.0_f32;
            if r > 0.0 {
                // Exact 2D Steiner perimeter term: sum projected lengths of silhouette edges
                // separating front-facing and back-facing faces along `u`.
                let edges = h.half_edges();
                for (ei, e) in edges.iter().enumerate() {
                    let twin_idx = e.twin as usize;
                    if ei >= twin_idx {
                        continue;
                    }
                    let t = edges[twin_idx];
                    let front_a = planes[e.face as usize].normal.dot(u) > 0.0;
                    let front_b = planes[t.face as usize].normal.dot(u) > 0.0;
                    if front_a != front_b {
                        let ev = verts[t.origin as usize] - verts[e.origin as usize];
                        perim += ev.cross(u).length();
                    }
                }
            }
            0.5 * sum + perim * r + PI * r * r
        }
        Shape3d::HalfSpace(_)
        | Shape3d::Empty(_)
        | Shape3d::TriMesh(_)
        | Shape3d::HeightField(_)
        | Shape3d::Voxels(_)
        | Shape3d::Scaled(_)
        | Shape3d::OffsetCenterOfMass(_) => 0.0,
    };
    flush_subnormal_f32(max_f32(0.0, area))
}

fn shape_local_center_3d(shape: &Shape3d) -> Vec3 {
    match shape.baked() {
        Shape3d::Sphere(s) => s.center,
        Shape3d::Capsule(c) => (c.a + c.b) * 0.5,
        Shape3d::TaperedCapsule(c) => (c.a + c.b) * 0.5,
        Shape3d::TaperedCylinder(c) => Vec3::new(0.0, c.center_of_mass_y() as f32, 0.0),
        Shape3d::ConvexHull(h) => h.centroid(),
        _ => Vec3::ZERO,
    }
}

/// A blast contribution in world axes before aggregation by owner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExplosionSample3d {
    /// Application point relative to the explosion center.
    pub offset: Vec3,
    /// Linear impulse after attenuation and projected area scaling.
    pub impulse: Vec3,
    /// Fraction of full pressure at the sampled distance.
    pub falloff: f32,
    /// Distance to the solid, zero if the blast starts inside.
    pub distance: f32,
}

impl<'a, P: WorldPos3> ExplosionDesc3d<'a, P> {
    /// Evaluate one solid in the blast-centered frame. Returns the relative application
    /// point, world impulse, attenuation and surface distance. The owner cannot occlude itself.
    pub fn evaluate_sample(
        &self,
        query: &World3dCore<P>,
        shape: &Shape3d,
        rel_tf: Transform3,
        owner: Option<BodyId>,
    ) -> Res<Option<ExplosionSample3d>> {
        let desc = self;
        let extent = self.radius + self.falloff;
        finite(
            extent.is_finite()
                && valid_pos(self.position)
                && self.impulse_per_area.is_finite()
                && rel_tf.p.is_finite(),
        )?;
        check(self.radius >= 0. && self.falloff >= 0.)?;
        let filter = self.filter.validated()?;
        if extent == 0. || self.impulse_per_area == 0. {
            return Ok(None);
        }
        let mode = query.s.config.simd_mode;
        let blast_d = self.position.to_dvec3();
        let proj = geom::project_point_3d(shape, rel_tf, Vec3::ZERO, mode);
        if !proj.distance.is_finite() {
            return Ok(None);
        }
        let dist = if proj.inside { 0.0 } else { proj.distance };
        if dist > extent {
            return Ok(None);
        }
        let shape_center_rel = rel_tf.transform_point(shape_local_center_3d(shape));

        if desc.occlusion && !proj.inside {
            let target_rel = proj.point;
            let target_len = target_rel.length();
            if target_len > 1.0e-4 {
                let ray_dir = target_rel * (1.0 / target_len);
                let occ_filter = QueryFilter3d {
                    sensor_mode: SensorMode::Exclude,
                    body_types: 1 << BodyType::Static as u8,
                    back_face_mode: BackFaceMode::CollideWithBackFaces,
                    treat_convex_as_solid: true,
                    ..filter
                };
                let max_t = max_f32(0.0, target_len - 1.0e-4) as f64;
                if max_t > 0.0
                    && query
                        .cast_ray_f64_with_collector(blast_d, ray_dir, max_t, occ_filter, |hit| {
                            Some(hit.body_id) != owner
                        })?
                        .is_some()
                {
                    return Ok(None);
                }
            }
        }

        let apply_pt = if proj.inside {
            shape_center_rel
        } else {
            proj.point
        };
        let dir = if apply_pt.length_squared() > 100.0 * f32::EPSILON * f32::EPSILON {
            apply_pt.normalize_or_zero()
        } else if shape_center_rel.length_squared() > 100.0 * f32::EPSILON * f32::EPSILON {
            shape_center_rel.normalize_or_zero()
        } else {
            Vec3::X
        };
        let local_dir = rel_tf.q.inv_rotate(dir).normalize_or_zero();
        let area =
            if let Some([a, b, c]) = proj.triangle_index.and_then(|i| surface_triangle(shape, i)) {
                0.5 * abs_f32((b - a).cross(c - a).dot(local_dir))
            } else {
                projected_area_3d(shape, local_dir)
            };
        if area <= 0.0 {
            return Ok(None);
        }
        let scale = if dist <= desc.radius {
            1.0
        } else if desc.falloff > 0.0 {
            clamp_f32((extent - dist) / desc.falloff, 0.0, 1.0)
        } else {
            0.0
        };
        if scale <= 0.0 {
            return Ok(None);
        }
        let mag = flush_subnormal_f32(desc.impulse_per_area * area * scale);
        finite(mag.is_finite())?;
        if mag == 0.0 {
            return Ok(None);
        }
        let j = (dir * mag).flush_subnormal();
        Ok(Some(ExplosionSample3d {
            offset: apply_pt,
            impulse: j,
            falloff: scale,
            distance: dist,
        }))
    }
}
impl<P: WorldPos3> World3dCore<P> {
    /// Applies a deterministic radial blast impulse to dynamic bodies within `radius + falloff`
    /// in canonical [`BodyId`] order, optionally casting static occlusion rays to shield targets
    /// behind thick static geometry.
    ///
    /// Wakes every affected sleeping dynamic body and returns the number of bodies that received
    /// a non-zero impulse.
    pub fn explode(&mut self, desc: ExplosionDesc3d<'_, P>) -> Res<usize> {
        Ok(self
            .explode_with_scratch(desc, &mut ExplosionScratch3d::default())?
            .affected_bodies)
    }

    /// Applies a blast with caller-owned scratch and optional per-shape damage samples.
    /// Mounted terrain contributes the projected area of its nearest triangle.
    pub fn explode_with_scratch(
        &mut self,
        desc: ExplosionDesc3d<'_, P>,
        scratch: &mut ExplosionScratch3d<P>,
    ) -> Res<ExplosionReport3d> {
        scratch.samples.clear();
        let result = self.explode_impl(desc, scratch);
        if result.is_err() {
            scratch.samples.clear();
        }
        result.map(|affected_bodies| ExplosionReport3d {
            affected_bodies,
            damage_samples: scratch.samples.len(),
        })
    }

    fn explode_impl(
        &mut self,
        desc: ExplosionDesc3d<'_, P>,
        scratch: &mut ExplosionScratch3d<P>,
    ) -> Res<usize> {
        finite(
            valid_pos(desc.position)
                && desc.radius.is_finite()
                && desc.falloff.is_finite()
                && desc.impulse_per_area.is_finite(),
        )?;
        check(desc.radius >= 0.0 && desc.falloff >= 0.0)?;
        let extent = desc.radius + desc.falloff;
        finite(extent.is_finite())?;
        let filter = desc.filter.validated()?;
        let mut eligible = 1 << BodyType::Dynamic as u8;
        if scratch.collect_damage {
            eligible |= 1 << BodyType::Static as u8;
        }
        if extent == 0.0
            || desc.impulse_per_area == 0.0
            || filter.sensor_mode == SensorMode::Only
            || filter.body_types & eligible == 0
        {
            return Ok(0);
        }

        let dyn_filter = QueryFilter3d {
            body_types: filter.body_types & eligible,
            sensor_mode: SensorMode::Exclude,
            ..filter
        };
        let search_aabb = desc
            .position
            .conservative_world_aabb(Aabb3::new(Vec3::splat(-extent), Vec3::splat(extent)));
        finite(search_aabb.min.is_finite() && search_aabb.max.is_finite())?;

        // Collect all eligible shapes in canonical (BodyId, ShapeId) order.
        let candidates = &mut scratch.candidates;
        candidates.clear();
        self.query_context()
            .visit(search_aabb, dyn_filter, scratch.collect_damage, |sh, b| {
                let shape = &sh.data().shape;
                if !shape.is_empty()
                    && (!shape.is_concave()
                        || (scratch.collect_damage
                            && self
                                .s
                                .slot(b.id)
                                .is_ok_and(|slot| slot.flags() & MOUNTED != 0)))
                {
                    candidates.push((b.id, sh.id));
                }
            });
        #[cfg(feature = "articulation")]
        {
            let links = &mut scratch.links;
            links.clear();
            let mut result: Res = Ok(());
            self.query_context().visit_link_area(
                desc.position,
                search_aabb,
                dyn_filter,
                |id, shape, d, tf| {
                    if result.is_err() {
                        return;
                    }
                    result = (|| {
                        if !self.s.trees.accepts_area_load(id)? {
                            return Ok(());
                        }
                        if let Some(ExplosionSample3d {
                            offset, impulse: j, ..
                        }) = desc.evaluate_sample(self, &d.shape, tf, None)?
                        {
                            let point = desc.position.add_f32(offset);
                            finite(valid_pos(point))?;
                            links.push((id, shape, point, j));
                        }
                        Ok(())
                    })();
                },
            )?;
            result?;
            links.sort_unstable_by_key(|x| (x.0, x.1));
        }
        candidates.sort_unstable();
        candidates.dedup();

        // Compute per-body impulses before mutating/waking any bodies.

        let blast_d = desc.position.to_dvec3();
        let impulses = &mut scratch.impulses;
        impulses.clear();
        let mut cur_body = BodyId::NULL;
        let mut cur_lin = Vec3::ZERO;
        let mut cur_ang = Vec3::ZERO;
        let mut cur_hit = false;

        let flush_body = |impulses: &mut Vec<(BodyId, Vec3, Vec3)>,
                          body: BodyId,
                          lin: Vec3,
                          ang: Vec3,
                          hit: bool| {
            if hit && (lin != Vec3::ZERO || ang != Vec3::ZERO) {
                impulses.push((body, lin, ang));
            }
        };

        for &(body_id, shape_id) in candidates.iter() {
            if body_id != cur_body {
                flush_body(impulses, cur_body, cur_lin, cur_ang, cur_hit);
                cur_body = body_id;
                cur_lin = Vec3::ZERO;
                cur_ang = Vec3::ZERO;
                cur_hit = false;
            }
            let Ok(slot) = self.s.slot(body_id) else {
                continue;
            };
            if slot.set_index == SET_DISABLED {
                continue;
            }
            let Ok(sh) = self.s.shape(shape_id) else {
                continue;
            };
            let d = sh.data();
            let b = self.s.sim(slot);
            let rel_tf = pose(b, desc.position.to_dvec3(), d);
            let Some(ExplosionSample3d {
                offset: apply_pt,
                impulse: j,
                falloff: scale,
                distance: dist,
            }) = desc.evaluate_sample(self, &d.shape, rel_tf, Some(body_id))?
            else {
                continue;
            };
            if scratch.collect_damage {
                let point = desc.position.add_f32(apply_pt);
                finite(valid_pos(point) && j.is_finite())?;
                scratch.samples.push(ExplosionDamageSample3d {
                    body: body_id,
                    shape: shape_id,
                    point,
                    impulse: j,
                    local_point: b
                        .rotation
                        .inv_rotate(apply_pt - b.position.to_dvec3().sub_to_f32(blast_d))
                        .flush_subnormal(),
                    local_impulse: b.rotation.inv_rotate(j).flush_subnormal(),
                    falloff: scale,
                    distance: dist,
                });
            }
            if slot.body_type() != BodyType::Dynamic {
                continue;
            }
            let com_rel = b.com_relative_to(desc.position.to_dvec3());
            let arm = apply_pt - com_rel;
            let torque = arm.cross(j).flush_subnormal();
            finite(j.is_finite() && torque.is_finite())?;
            cur_lin = (cur_lin + j).flush_subnormal();
            cur_ang = (cur_ang + torque).flush_subnormal();
            finite(cur_lin.is_finite() && cur_ang.is_finite())?;
            cur_hit = true;
        }
        flush_body(impulses, cur_body, cur_lin, cur_ang, cur_hit);

        // Pre-validate resulting velocities against actual inverse mass & inertia AND wake
        // capacity limits for ALL affected bodies BEFORE waking or mutating ANY body.
        for &(body_id, lin_j, ang_j) in impulses.iter() {
            let slot = self.s.editable(body_id)?;
            check(slot.body_type() == BodyType::Dynamic && slot.set_index != SET_DISABLED)?;
            let sim = self.s.sim(slot);
            let st = self.s.state(slot);
            let r = sim.rigid(slot.locked_axes().0);
            let next_lin = (st.lin_vel + product(lin_j, r.inv_mass)).flush_subnormal();
            let next_ang = (st.ang_vel + r.inv_i.mul_vec3(ang_j)).flush_subnormal();
            finite(next_lin.is_finite() && next_ang.is_finite())?;
        }
        if self.limits.is_some() {
            let mut plan = ::core::mem::take(&mut self.pools.plan);
            plan.clear();
            let mut plan_err = Ok(());
            for &(body_id, _, _) in impulses.iter() {
                if let Ok(slot) = self.s.slot(body_id) {
                    if let Err(e) = plan.wake(&self.s, slot) {
                        plan_err = Err(e);
                        break;
                    }
                    if let Err(e) = plan.body(&self.s, self.s.sim(slot)) {
                        plan_err = Err(e);
                        break;
                    }
                }
            }
            let result = plan_err.and_then(|()| plan.check(self));
            self.pools.plan = plan;
            result?;
        }

        #[cfg(feature = "articulation")]
        self.s.trees.validate_impulses(
            &mut scratch.trial,
            scratch
                .links
                .iter()
                .map(|&(id, _, p, j)| (id, p, j, Vec3::ZERO)),
        )?;
        // Apply deterministically in canonical BodyId order, waking sleeping bodies.
        let mut affected = 0usize;
        for &(body_id, lin_j, ang_j) in impulses.iter() {
            self.load(body_id, lin_j, ang_j, None, true)?;
            affected += 1;
        }
        #[cfg(feature = "articulation")]
        for group in scratch.links.chunk_by(|a, b| a.0 == b.0) {
            for &(id, _, point, j) in group {
                self.apply_articulation_link_impulse(id, point, j, Vec3::ZERO)?;
            }
            affected += 1;
        }
        Ok(affected)
    }
}
