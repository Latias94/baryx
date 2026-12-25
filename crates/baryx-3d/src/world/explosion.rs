//! Deterministic radial 3D explosions with surface-area scaling, distance falloff, and static occlusion.
use super::*;
use ::core::f32::consts::PI;

/// Radial explosion parameters for [`World3dCore::explode`].
#[derive(Clone, Copy, Debug)]
pub struct ExplosionDesc3d<P = Vec3> {
    /// World-space explosion center.
    pub position: P,
    /// Inner full-strength blast radius in metres (`>= 0.0`).
    pub radius: f32,
    /// Linear distance falloff width beyond `radius` in metres (`>= 0.0`).
    pub falloff: f32,
    /// Peak radial impulse per unit projected surface area (`N·s / m²`).
    pub impulse_per_area: f32,
    /// Spatial query filter controlling eligible target shapes and collision layers.
    pub filter: QueryFilter3d,
    /// When `true`, cast a static occlusion ray from `position` to each target and shield bodies
    /// behind static geometry.
    pub occlusion: bool,
}

/// Radial explosion parameters in double-precision world coordinates.
#[cfg(feature = "f64-world")]
pub type ExplosionDesc3dF64 = ExplosionDesc3d<DVec3>;

impl<P: WorldPos3> ExplosionDesc3d<P> {
    /// Constructs an explosion descriptor with [`QueryFilter3d::ALL`] and static occlusion enabled.
    #[inline]
    pub fn new(position: P, radius: f32, falloff: f32, impulse_per_area: f32) -> Self {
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

/// Analytic projected cross-sectional area of a convex shape along a unit local direction `u`.
fn projected_area_3d(shape: &Shape3d, u: Vec3) -> f32 {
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
            let axis = c.b - c.a;
            0.5 * PI * (c.radius_a * c.radius_a + c.radius_b * c.radius_b)
                + (c.radius_a + c.radius_b) * axis.cross(u).length()
        }
        Shape3d::Cylinder(c) => {
            let sin_theta = sqrt_f32(max_f32(0.0, u.x * u.x + u.z * u.z));
            PI * c.radius * c.radius * au.y + 4.0 * c.radius * c.half_height * sin_theta
        }
        Shape3d::TaperedCylinder(c) => {
            let sin_theta = sqrt_f32(max_f32(0.0, u.x * u.x + u.z * u.z));
            let r_max = max_f32(c.top_radius, c.bottom_radius);
            PI * r_max * r_max * au.y
                + 2.0 * (c.top_radius + c.bottom_radius) * c.half_height * sin_theta
        }
        Shape3d::ConvexHull(h) => {
            let verts = h.vertices();
            let mut sum = 0.0_f32;
            for (fi, plane) in h.planes().iter().enumerate() {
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
            0.5 * sum + PI * h.radius() * h.radius()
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

impl<P: WorldPos3> World3dCore<P> {
    /// Applies a deterministic radial blast impulse to dynamic bodies within `radius + falloff`
    /// in canonical [`BodyId`] order, optionally casting static occlusion rays to shield targets
    /// behind thick static geometry.
    ///
    /// Wakes every affected sleeping dynamic body and returns the number of bodies that received
    /// a non-zero impulse.
    pub fn explode(&mut self, desc: ExplosionDesc3d<P>) -> Res<usize> {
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
        if extent == 0.0
            || desc.impulse_per_area == 0.0
            || filter.sensor_mode == SensorMode::Only
            || filter.body_types & (1 << BodyType::Dynamic as u8) == 0
        {
            return Ok(0);
        }

        let dyn_filter = QueryFilter3d {
            body_types: 1 << BodyType::Dynamic as u8,
            sensor_mode: SensorMode::Exclude,
            ..filter
        };
        let search_aabb = desc
            .position
            .conservative_world_aabb(Aabb3::new(Vec3::splat(-extent), Vec3::splat(extent)));
        finite(search_aabb.min.is_finite() && search_aabb.max.is_finite())?;

        // Collect all candidate dynamic shapes in canonical (BodyId, ShapeId) order.
        let mut candidates: Vec<(BodyId, ShapeId)> = Vec::new();
        self.visit(search_aabb, dyn_filter, false, |sh, b| {
            if !sh.data().shape.is_empty() && !sh.data().shape.is_concave() {
                candidates.push((b.id, sh.id));
            }
        });
        if candidates.is_empty() {
            return Ok(0);
        }
        candidates.sort_unstable();
        candidates.dedup();

        // Compute per-body impulses before mutating/waking any bodies.
        let mode = self.s.config.simd_mode;
        let blast_d = desc.position.to_dvec3();
        let mut impulses: Vec<(BodyId, Vec3, Vec3)> = Vec::new();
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

        for (body_id, shape_id) in candidates {
            if body_id != cur_body {
                flush_body(&mut impulses, cur_body, cur_lin, cur_ang, cur_hit);
                cur_body = body_id;
                cur_lin = Vec3::ZERO;
                cur_ang = Vec3::ZERO;
                cur_hit = false;
            }
            let Ok(slot) = self.s.slot(body_id) else {
                continue;
            };
            if slot.body_type() != BodyType::Dynamic || slot.set_index == SET_DISABLED {
                continue;
            }
            let Ok(sh) = self.s.shape(shape_id) else {
                continue;
            };
            let d = sh.data();
            let b = self.s.sim(slot);
            let rel_tf = Transform3 {
                p: b.position.sub_to_f32(desc.position) + b.rotation.rotate(d.local_transform.p),
                q: b.rotation * d.local_transform.q,
            };
            let proj = geom::project_point_3d(&d.shape, rel_tf, Vec3::ZERO, mode);
            if !proj.distance.is_finite() {
                continue;
            }
            let dist = if proj.inside { 0.0 } else { proj.distance };
            if dist > extent {
                continue;
            }
            let shape_center_rel = rel_tf.transform_point(shape_local_center_3d(&d.shape));

            if desc.occlusion {
                let to_center_len = shape_center_rel.length();
                if to_center_len > 1.0e-4 {
                    let ray_dir = shape_center_rel * (1.0 / to_center_len);
                    let occ_filter = QueryFilter3d {
                        collision: filter.collision,
                        exclude_body: Some(body_id),
                        excluded_bodies: [None; 4],
                        exclude_shape: None,
                        sensor_mode: SensorMode::Exclude,
                        body_types: 1 << BodyType::Static as u8,
                        back_face_mode: BackFaceMode::CollideWithBackFaces,
                        treat_convex_as_solid: true,
                    };
                    let max_t = max_f32(0.0, to_center_len - 1.0e-4) as f64;
                    if max_t > 0.0
                        && self
                            .cast_ray_f64(blast_d, ray_dir, max_t, occ_filter)?
                            .is_some()
                    {
                        continue;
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
            let area = projected_area_3d(&d.shape, local_dir);
            if area <= 0.0 {
                continue;
            }
            let scale = if dist <= desc.radius {
                1.0
            } else if desc.falloff > 0.0 {
                clamp_f32((extent - dist) / desc.falloff, 0.0, 1.0)
            } else {
                0.0
            };
            if scale <= 0.0 {
                continue;
            }
            let mag = flush_subnormal_f32(desc.impulse_per_area * area * scale);
            finite(mag.is_finite())?;
            if mag == 0.0 {
                continue;
            }
            let j = (dir * mag).flush_subnormal();
            let com_rel = b.com().sub_to_f32(desc.position);
            let arm = apply_pt - com_rel;
            let torque = arm.cross(j).flush_subnormal();
            finite(j.is_finite() && torque.is_finite())?;
            cur_lin = (cur_lin + j).flush_subnormal();
            cur_ang = (cur_ang + torque).flush_subnormal();
            cur_hit = true;
        }
        flush_body(&mut impulses, cur_body, cur_lin, cur_ang, cur_hit);

        // Apply deterministically in canonical BodyId order, waking sleeping bodies.
        let mut affected = 0usize;
        for (body_id, lin_j, ang_j) in impulses {
            self.load(body_id, lin_j, ang_j, None, true)?;
            affected += 1;
        }
        Ok(affected)
    }
}
