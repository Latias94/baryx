//! Radial 2D explosions (`explode`) and aerodynamic drag/lift (`apply_wind` / `apply_wind_to_body`).

use super::*;
use baryx_core::SensorMode;
use baryx_foundation::math::{
    abs_f64, clamp_f32, max_f32, max_f64, min_f32, narrow_down_f32, narrow_up_f32,
};
use baryx_geom2d::project_point_2d;

/// Summary of a completed radial blast.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExplosionReport2d {
    /// Distinct dynamic bodies receiving impulses.
    pub affected_bodies: usize,
    /// Number of collected shape samples.
    pub damage_samples: usize,
}
/// Impulse incident on one fixture before body aggregation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExplosionDamageSample2d<P = Vec2> {
    /// Fixture owner.
    pub body: BodyId,
    /// Fixture handle.
    pub shape: ShapeId,
    /// Absolute point of application.
    pub point: P,
    /// Impulse in world axes.
    pub impulse: Vec2,
    /// Application point in body coordinates.
    pub local_point: Vec2,
    /// Impulse in body axes.
    pub local_impulse: Vec2,
    /// Attenuation factor.
    pub falloff: f32,
    /// Distance to the blast origin.
    pub distance: f32,
}
/// Reusable storage for radial impulse queries and optional damage collection.
#[derive(Default)]
pub struct ExplosionScratch2d<P = Vec2> {
    candidates: Vec<(u64, u64, u32)>,
    pending: Vec<(BodyId, Vec2, Vec2)>,
    committed: Vec<(BodyId, Vec2, f32)>,
    samples: Vec<ExplosionDamageSample2d<P>>,
    collect_damage: bool,
}
impl<P> ExplosionScratch2d<P> {
    /// Ensure room for the indicated numbers of candidate shapes and bodies.
    pub fn reserve(&mut self, shapes: usize, bodies: usize) -> Result<(), PhysicsError> {
        fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<(), PhysicsError> {
            v.try_reserve(n.saturating_sub(v.len()))
                .map_err(|_| PhysicsError::CapacityExceeded)
        }
        reserve(&mut self.candidates, shapes)?;
        reserve(&mut self.pending, shapes)?;
        reserve(&mut self.committed, bodies)?;
        reserve(&mut self.samples, shapes)
    }
    /// Include damage samples for eligible static and dynamic fixtures.
    pub fn set_collect_damage(&mut self, enabled: bool) {
        self.collect_damage = enabled;
    }
    /// Samples from the last successful blast in body and shape order. Empty on error.
    pub fn damage_samples(&self) -> &[ExplosionDamageSample2d<P>] {
        &self.samples
    }
    fn finish(
        &mut self,
        result: Result<usize, PhysicsError>,
    ) -> Result<ExplosionReport2d, PhysicsError> {
        if result.is_err() {
            self.samples.clear();
        }
        result.map(|affected_bodies| ExplosionReport2d {
            affected_bodies,
            damage_samples: self.samples.len(),
        })
    }
}

/// Parameters for a deterministic radial 2D explosion impulse query.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ExplosionDesc2d<P = Vec2> {
    /// Center of the explosion in world coordinates (`Vec2` for [`World2d`], `DVec2` for
    /// `World2dF64`).
    pub position: P,
    /// Full-strength inner blast radius in meters (`>= 0.0`).
    pub radius: f32,
    /// Additional linear falloff distance beyond [`Self::radius`] in meters (`>= 0.0`).
    pub falloff: f32,
    /// Peak linear impulse per unit of exposed projected shape width (`N * s / m`).
    pub impulse_per_length: f32,
    /// Shape/body selection filter (defaults to [`QueryFilter2d::ALL`]).
    pub filter: QueryFilter2d,
    /// When `true`, static solid shapes blocking the line of sight from [`Self::position`] shield
    /// the target shape from the blast.
    pub occlusion: bool,
}

/// Double-precision explosion descriptor for `World2dF64`.
#[cfg(feature = "f64-world")]
pub type ExplosionDesc2dF64 = ExplosionDesc2d<DVec2>;

impl<P> ExplosionDesc2d<P> {
    /// Creates an explosion descriptor with [`QueryFilter2d::ALL`] and static occlusion enabled.
    #[inline]
    pub const fn new(position: P, radius: f32, falloff: f32, impulse_per_length: f32) -> Self {
        Self {
            position,
            radius,
            falloff,
            impulse_per_length,
            filter: QueryFilter2d::ALL,
            occlusion: true,
        }
    }
}

/// Parameters for aerodynamic drag and lift forces applied to a 2D shape or body.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WindDesc2d {
    /// Ambient world wind velocity (m/s).
    pub velocity: Vec2,
    /// Dimensionless drag coefficient `C_D >= 0.0` (default `1.0`).
    pub drag: f32,
    /// Dimensionless lift coefficient `C_L` (default `0.0`).
    pub lift: f32,
    /// Fluid mass density `rho >= 0.0` in kg/m³ assuming unit 2D depth (default `1.225`).
    pub air_density: f32,
    /// If `true`, wakes sleeping dynamic bodies affected by wind (default `true`).
    pub wake: bool,
}

impl Default for WindDesc2d {
    fn default() -> Self {
        Self {
            velocity: Vec2::ZERO,
            drag: 1.0,
            lift: 0.0,
            air_density: 1.225,
            wake: true,
        }
    }
}

impl WindDesc2d {
    /// Creates a wind descriptor with standard sea-level air density (`1.225` kg/m³) and `wake = true`.
    #[inline]
    pub const fn new(velocity: Vec2, drag: f32, lift: f32) -> Self {
        Self {
            velocity,
            drag,
            lift,
            air_density: 1.225,
            wake: true,
        }
    }

    fn validate(&self) -> Result<(), PhysicsError> {
        if !self.velocity.is_finite()
            || !self.drag.is_finite()
            || !self.lift.is_finite()
            || !self.air_density.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if self.drag < 0.0 || self.air_density < 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }
}

/// Computes the local-space centroid of a 2D shape primitive.
fn shape_local_centroid_2d(shape: &Shape2d) -> Vec2 {
    match *shape.primitive() {
        Shape2d::Circle(c) => c.center,
        Shape2d::Box(_) => Vec2::ZERO,
        Shape2d::Capsule(c) => (c.a + c.b) * 0.5,
        Shape2d::Segment(s) => (s.a + s.b) * 0.5,
        Shape2d::ChainSegment(c) => (c.a + c.b) * 0.5,
        Shape2d::Polygon(_) => {
            let mp = shape.compute_mass_properties(1.0);
            mp.center
        }
        Shape2d::Scaled(_) => Vec2::ZERO,
    }
}

/// Computes the projected width of `shape` (placed at `tf`) along unit axis `perp`.
fn projected_width_2d(shape: &Shape2d, tf: Transform2, perp: Vec2) -> f32 {
    match *shape.primitive() {
        Shape2d::Circle(c) => 2.0 * c.radius,
        Shape2d::Box(b) => {
            let ax = tf.q.rotate(Vec2::X);
            let ay = tf.q.rotate(Vec2::Y);
            2.0 * (abs_f32(ax.dot(perp)) * b.half_extents.x
                + abs_f32(ay.dot(perp)) * b.half_extents.y)
        }
        Shape2d::Capsule(c) => {
            let d = tf.q.rotate(c.b - c.a);
            (2.0 * c.radius) + abs_f32(d.dot(perp))
        }
        Shape2d::Segment(s) => abs_f32(tf.q.rotate(s.b - s.a).dot(perp)),
        Shape2d::ChainSegment(c) => abs_f32(tf.q.rotate(c.b - c.a).dot(perp)),
        Shape2d::Polygon(poly) => {
            let verts = poly.vertices();
            if verts.is_empty() {
                return 0.0;
            }
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &v in verts {
                let w = tf.p + tf.q.rotate(v);
                let proj = w.dot(perp);
                lo = min_f32(lo, proj);
                hi = max_f32(hi, proj);
            }
            (hi - lo) + (2.0 * poly.radius)
        }
        Shape2d::Scaled(_) => 0.0,
    }
}

impl World2d {
    /// Applies a radial blast impulse to all dynamic bodies matching `desc.filter` within
    /// `desc.radius + desc.falloff`, returning the number of distinct bodies affected.
    ///
    /// Shapes are evaluated in canonical `(BodyId, ShapeId)` order for strict determinism.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsError::NonFinite`] if any numeric parameter or resulting velocity is
    /// non-finite, or [`PhysicsError::InvalidParameter`] if `radius < 0.0`, `falloff < 0.0`,
    /// or `desc.filter.body_types` contains unknown bits.
    pub fn explode(&mut self, desc: ExplosionDesc2d<Vec2>) -> Result<usize, PhysicsError> {
        Ok(self
            .explode_with_scratch(desc, &mut ExplosionScratch2d::default())?
            .affected_bodies)
    }
    /// Apply a blast with reusable buffers and optional per-fixture samples.
    pub fn explode_with_scratch(
        &mut self,
        desc: ExplosionDesc2d,
        scratch: &mut ExplosionScratch2d,
    ) -> Result<ExplosionReport2d, PhysicsError> {
        let result = self.explode_core(
            desc.position.into(),
            None,
            desc.position,
            None,
            desc,
            scratch,
            |v| desc.position + v,
        );
        scratch.finish(result)
    }
    #[allow(clippy::too_many_arguments)]
    fn explode_core<P>(
        &mut self,
        blast_world: DVec2,
        world_origin: Option<DVec2>,
        blast_local: Vec2,
        world_positions: Option<&[DVec2]>,
        desc: ExplosionDesc2d<P>,
        scratch: &mut ExplosionScratch2d<P>,
        point: impl Fn(Vec2) -> P,
    ) -> Result<usize, PhysicsError> {
        scratch.samples.clear();
        scratch.candidates.clear();
        scratch.pending.clear();
        scratch.committed.clear();
        if !blast_world.is_finite()
            || !blast_local.is_finite()
            || !desc.radius.is_finite()
            || !desc.falloff.is_finite()
            || !desc.impulse_per_length.is_finite()
        {
            return Err(PhysicsError::NonFinite);
        }
        if desc.radius < 0.0 || desc.falloff < 0.0 || (desc.filter.body_types & !7) != 0 {
            return Err(PhysicsError::InvalidParameter);
        }
        let extent = desc.radius + desc.falloff;
        if !extent.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if desc.filter.sensor_mode == SensorMode::Only
            || extent == 0.0
            || desc.impulse_per_length == 0.0
        {
            return Ok(0);
        }

        // Gather candidate dynamic solid shapes overlapping the explosion AABB in canonical order.
        let mut filter = desc.filter;
        filter.sensor_mode = SensorMode::Exclude;
        filter.body_types &= if scratch.collect_damage { 5 } else { 4 };
        if filter.body_types == 0 {
            return Ok(0);
        }
        let blast_local_f64 = if let Some(orig) = world_origin {
            DVec2::new(blast_world.x - orig.x, blast_world.y - orig.y)
        } else {
            DVec2::new(f64::from(blast_local.x), f64::from(blast_local.y))
        };
        if !blast_local_f64.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        // In `World2dF64`, use a conservative outward-rounded `f32` broadphase query AABB so
        // far-origin explosions (e.g. `1e8 m` from local origin) never lose candidates to ULP
        // rounding before exact `f64`-rebased distance evaluation.
        let query_box = if world_origin.is_some() {
            let ext64 = f64::from(extent);
            let min_x = blast_local_f64.x - ext64;
            let max_x = blast_local_f64.x + ext64;
            let min_y = blast_local_f64.y - ext64;
            let max_y = blast_local_f64.y + ext64;
            let eps64 = 2.0 * f64::from(f32::EPSILON);
            let pad_x = max_f64(abs_f64(min_x), abs_f64(max_x)) * eps64;
            let pad_y = max_f64(abs_f64(min_y), abs_f64(max_y)) * eps64;
            Aabb2::new(
                Vec2::new(
                    narrow_down_f32(min_x - pad_x),
                    narrow_down_f32(min_y - pad_y),
                ),
                Vec2::new(narrow_up_f32(max_x + pad_x), narrow_up_f32(max_y + pad_y)),
            )
        } else {
            Aabb2::new(
                blast_local - Vec2::splat(extent),
                blast_local + Vec2::splat(extent),
            )
        };
        if !query_box.min.is_finite() || !query_box.max.is_finite() {
            return Err(PhysicsError::NonFinite);
        }

        let candidates = &mut scratch.candidates;
        let dirty = self.static_bvh_dirty || self.sleeping_bvh_dirty || self.awake_bvh_dirty;
        let mut collect = |s_idx: u32| {
            let Some(srec) = self.shapes.get(s_idx as usize) else {
                return;
            };
            if !srec.alive || !filter.accepts(self, s_idx, srec) {
                return;
            }
            let b_idx = srec.body_id.index as usize;
            let b = &self.bodies[b_idx];
            if b.quarantined || b.disabled || (b.inv_mass <= 0.0 && !scratch.collect_damage) {
                return;
            }
            let bounds = if dirty {
                srec.shape
                    .compute_aabb(compose_transform_2d(b.transform, srec.local_transform))
            } else {
                srec.aabb
            };
            if !bounds.intersects(query_box) {
                return;
            }
            if let Some(gen_val) = self.shape_ids.generation_of(s_idx) {
                let sid = ShapeId::from_raw(s_idx, gen_val);
                candidates.push((srec.body_id.raw(), sid.raw(), s_idx));
            }
        };

        if dirty {
            for i in 0..self.shapes.len() {
                collect(i as u32);
            }
        } else {
            if scratch.collect_damage {
                self.static_bvh.query_aabb_with(
                    query_box,
                    filter.collision,
                    self.config.simd_mode,
                    &mut collect,
                );
            }
            self.sleeping_bvh.query_aabb_with(
                query_box,
                filter.collision,
                self.config.simd_mode,
                &mut collect,
            );
            self.awake_bvh.query_aabb_with(
                query_box,
                filter.collision,
                self.config.simd_mode,
                &mut collect,
            );
        }
        candidates.sort_unstable();
        candidates.dedup_by_key(|c| c.2);

        let pending = &mut scratch.pending; // (body_id, impulse, lever_r)

        for &(_, _, s_idx) in candidates.iter() {
            let srec = &self.shapes[s_idx as usize];
            let body_id = srec.body_id;
            let b_idx = body_id.index as usize;
            let b = &self.bodies[b_idx];

            // Rebase body origin into the explosion-centered frame for far-origin invariance.
            let body_p_rel = if let Some(positions) = world_positions {
                positions[b_idx].sub_to_f32(blast_world)
            } else {
                b.transform.p - blast_local
            };
            let body_tf_rel = Transform2 {
                p: body_p_rel,
                q: b.transform.q,
            };
            let shape_tf_rel = compose_transform_2d(body_tf_rel, srec.local_transform);

            let proj =
                project_point_2d(&srec.shape, shape_tf_rel, Vec2::ZERO, self.config.simd_mode);
            let (distance, closest_rel) = if proj.inside {
                let centroid_local = shape_local_centroid_2d(&srec.shape);
                let centroid_rel = shape_tf_rel.p + shape_tf_rel.q.rotate(centroid_local);
                (0.0, centroid_rel)
            } else {
                (proj.distance, proj.point)
            };
            if !distance.is_finite() || distance > extent {
                continue;
            }

            if desc.occlusion && distance > 1.0e-5 {
                let ray_len = closest_rel.length();
                if ray_len > 1.0e-4 {
                    let ray_dir = closest_rel * (1.0 / ray_len);
                    let mut occ_filter = QueryFilter2d {
                        sensor_mode: SensorMode::Exclude,
                        body_types: 1, // Static walls only.
                        ..desc.filter
                    };
                    let extra = if let Some(slot) = core::iter::once(&mut occ_filter.exclude_body)
                        .chain(&mut occ_filter.excluded_bodies)
                        .find(|slot| slot.is_none())
                    {
                        *slot = Some(body_id);
                        None
                    } else {
                        Some(body_id)
                    };
                    let max_t = max_f32(ray_len - 1.0e-4, 0.0);
                    let occluded = self.cast_occlusion_ray(
                        blast_world,
                        blast_local_f64,
                        blast_local,
                        world_positions,
                        ray_dir,
                        max_t,
                        occ_filter,
                        extra,
                    );
                    if occluded {
                        continue;
                    }
                }
            }

            let com_rel = body_p_rel + b.transform.q.rotate(b.local_center);
            let dir = if closest_rel.length_squared() > 100.0 * f32::EPSILON * f32::EPSILON {
                closest_rel.normalize_or_zero()
            } else if com_rel.length_squared() > 100.0 * f32::EPSILON * f32::EPSILON {
                com_rel.normalize_or_zero()
            } else {
                Vec2::X
            };
            let perp = Vec2::new(-dir.y, dir.x);
            let width = projected_width_2d(&srec.shape, shape_tf_rel, perp);
            if width <= 0.0 || !width.is_finite() {
                continue;
            }
            let scale = if distance <= desc.radius || desc.falloff <= 0.0 {
                1.0
            } else {
                clamp_f32((extent - distance) / desc.falloff, 0.0, 1.0)
            };
            let magnitude = desc.impulse_per_length * width * scale;
            let impulse = (dir * magnitude).flush_subnormal();
            if impulse == Vec2::ZERO {
                continue;
            }
            let lever = closest_rel - com_rel;
            if !impulse.is_finite() || !lever.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            if scratch.collect_damage {
                let generation = self
                    .shape_ids
                    .generation_of(s_idx)
                    .ok_or(PhysicsError::InvalidHandle)?;
                scratch.samples.push(ExplosionDamageSample2d {
                    body: body_id,
                    shape: ShapeId::from_raw(s_idx, generation),
                    point: point(closest_rel),
                    impulse,
                    local_point: b.transform.q.inv_rotate(closest_rel - body_p_rel),
                    local_impulse: b.transform.q.inv_rotate(impulse),
                    falloff: scale,
                    distance,
                });
            }
            if b.inv_mass > 0.0 {
                pending.push((body_id, impulse, lever));
            }
        }

        // Accumulate per-body cumulative `(sum_v, sum_w)` across all shapes of the same body and
        // validate finiteness for EVERY affected body BEFORE waking or committing ANY body.
        // (`candidates` is sorted by `(body_id.raw(), shape_id.raw())`, so shapes per body are
        // contiguous.)
        let committed = &mut scratch.committed;
        for &(body_id, impulse, lever) in pending.iter() {
            let b = &self.bodies[body_id.index as usize];
            let (cur_v, cur_w) = if let Some(last) = committed.last_mut().filter(|e| e.0 == body_id)
            {
                (&mut last.1, &mut last.2)
            } else {
                committed.push((body_id, b.lin_vel, b.ang_vel));
                let last = committed.last_mut().unwrap();
                (&mut last.1, &mut last.2)
            };
            let dv = impulse * b.inv_mass;
            let next_v = (*cur_v + dv).flush_subnormal();
            let next_w = if b.inv_inertia > 0.0 {
                let dw = lever.perp_dot(impulse) * b.inv_inertia;
                if !dw.is_finite() {
                    return Err(PhysicsError::NonFinite);
                }
                flush_subnormal_f32(*cur_w + dw)
            } else {
                *cur_w
            };
            if !dv.is_finite() || !next_v.is_finite() || !next_w.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            *cur_v = next_v;
            *cur_w = next_w;
        }

        for &(body_id, final_v, final_w) in committed.iter() {
            let idx = body_id.index as usize;
            self.wake_body_internal(idx);
            let b = &mut self.bodies[idx];
            b.lin_vel = final_v;
            b.ang_vel = final_w;
        }
        Ok(committed.len())
    }

    #[allow(clippy::too_many_arguments)]
    fn cast_occlusion_ray(
        &self,
        blast_world: DVec2,
        blast_local_f64: DVec2,
        blast_local: Vec2,
        world_positions: Option<&[DVec2]>,
        dir: Vec2,
        max_t: f32,
        filter: QueryFilter2d,
        extra: Option<BodyId>,
    ) -> bool {
        if let Some(positions) = world_positions {
            let direction = RayDirection2d::new(dir);
            let max_t_f64 = f64::from(max_t);
            let test = |s_idx: u32| -> bool {
                let Some(s) = self.shapes.get(s_idx as usize) else {
                    return false;
                };
                if !s.alive || Some(s.body_id) == extra || !filter.accepts(self, s_idx, s) {
                    return false;
                }
                let bi = s.body_id.index as usize;
                let b = &self.bodies[bi];
                if b.quarantined {
                    return false;
                }
                let tf = Transform2 {
                    p: Vec2::ZERO,
                    q: b.transform.q * s.local_transform.q,
                };
                let pos = positions[bi].offset(b.transform.q.rotate(s.local_transform.p));
                let rel_origin = Vec2::new(
                    (blast_world.x - pos.x) as f32,
                    (blast_world.y - pos.y) as f32,
                );
                if !rel_origin.is_finite() {
                    return false;
                }
                direction
                    .cast(&s.shape, tf, rel_origin, max_t)
                    .is_some_and(|h| f64::from(h.t) < max_t_f64)
            };
            if self.static_bvh_dirty {
                for i in 0..self.shapes.len() {
                    if test(i as u32) {
                        return true;
                    }
                }
                false
            } else {
                let mut hit = false;
                let rel_pad = 8.0 * f64::from(f32::EPSILON);
                self.static_bvh.cast_ray_slab(
                    blast_local_f64,
                    dir,
                    max_t_f64,
                    rel_pad,
                    filter.collision,
                    |leaf, _, _| {
                        if !hit && test(leaf.leaf_id) {
                            hit = true;
                            return Some(0.0);
                        }
                        None
                    },
                );
                hit
            }
        } else {
            let ray = Ray2d {
                origin: blast_local,
                dir,
                max_t,
            };
            match extra {
                Some(id) => self.cast_ray_with_predicate(ray, filter, |_, body| body != id),
                None => self.cast_ray(ray, filter),
            }
            .is_some()
        }
    }

    fn wind_inv_dt(&self) -> f32 {
        if self.prev_substep_h > 0.0 {
            let total_substeps = self
                .config
                .substeps
                .saturating_add(self.config.extra_substeps)
                .max(1);
            1.0 / (self.prev_substep_h * total_substeps as f32)
        } else {
            60.0
        }
    }

    fn compute_shape_wind_raw(
        b: &BodyData2d,
        srec: &ShapeRecord2d,
        desc: WindDesc2d,
    ) -> Result<(Vec2, f32, Vec2, f32), PhysicsError> {
        // Compute shape centroid lever strictly in body-local space so far-origin coordinates
        // never suffer `f32` cancellation (`world_centroid - world_center`).
        let shape_q = b.transform.q * srec.local_transform.q;
        let centroid_local = shape_local_centroid_2d(&srec.shape);
        let centroid_body_local =
            srec.local_transform.p + srec.local_transform.q.rotate(centroid_local);
        let lever = b.transform.q.rotate(centroid_body_local - b.local_center);
        let point_vel = b.lin_vel + Vec2::new(-b.ang_vel * lever.y, b.ang_vel * lever.x);
        let v_rel = desc.velocity - point_vel;
        let speed = v_rel.length();
        if !speed.is_finite() || !lever.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if speed <= 1.0e-12 {
            return Ok((Vec2::ZERO, 0.0, lever, 0.0));
        }
        let dir = v_rel * (1.0 / speed);
        let perp_dir = Vec2::new(-dir.y, dir.x);
        let q_dyn = 0.5 * desc.air_density * speed * speed;
        if !q_dyn.is_finite() {
            return Err(PhysicsError::NonFinite);
        }

        let mut force = Vec2::ZERO;
        let mut torque = 0.0f32;

        match *srec.shape.primitive() {
            Shape2d::Circle(c) => {
                let area_perp = 2.0 * c.radius;
                force = dir * (q_dyn * desc.drag * area_perp);
                torque = lever.perp_dot(force);
            }
            Shape2d::Capsule(c) => {
                let d = shape_q.rotate(c.b - c.a);
                let shaft_perp = abs_f32(d.perp_dot(dir));
                let area_perp = (2.0 * c.radius) + shaft_perp;
                let mut normal = Vec2::new(-d.y, d.x).normalize_or_zero();
                if normal.dot(dir) > 0.0 {
                    normal = -normal;
                }
                let lift_scale = normal.perp_dot(dir);
                let f_drag = dir * (q_dyn * desc.drag * area_perp);
                let f_lift = perp_dir * (q_dyn * desc.lift * shaft_perp * lift_scale);
                force = f_drag + f_lift;
                let edge_lever = lever + normal * c.radius;
                torque = edge_lever.perp_dot(force);
            }
            Shape2d::Box(rect) => {
                let poly = rect.to_polygon();
                accumulate_polygon_wind(
                    poly.vertices(),
                    b.transform.q,
                    b.local_center,
                    srec.local_transform,
                    dir,
                    perp_dir,
                    q_dyn,
                    desc.drag,
                    desc.lift,
                    &mut force,
                    &mut torque,
                );
            }
            Shape2d::Polygon(poly) => {
                accumulate_polygon_wind(
                    poly.vertices(),
                    b.transform.q,
                    b.local_center,
                    srec.local_transform,
                    dir,
                    perp_dir,
                    q_dyn,
                    desc.drag,
                    desc.lift,
                    &mut force,
                    &mut torque,
                );
            }
            Shape2d::Segment(seg) => {
                let d = shape_q.rotate(seg.b - seg.a);
                let area_perp = abs_f32(d.perp_dot(dir));
                let mut normal = Vec2::new(-d.y, d.x).normalize_or_zero();
                if normal.dot(dir) > 0.0 {
                    normal = -normal;
                }
                let lift_scale = normal.perp_dot(dir);
                force = dir * (q_dyn * desc.drag * area_perp)
                    + perp_dir * (q_dyn * desc.lift * area_perp * lift_scale);
                torque = lever.perp_dot(force);
            }
            Shape2d::ChainSegment(seg) => {
                let d = shape_q.rotate(seg.b - seg.a);
                let area_perp = d.perp_dot(dir);
                if area_perp > 0.0 {
                    let normal = shape_q.rotate(seg.outward_normal());
                    let lift_scale = normal.perp_dot(dir);
                    force = dir * (q_dyn * desc.drag * area_perp)
                        + perp_dir * (q_dyn * desc.lift * area_perp * lift_scale);
                    torque = lever.perp_dot(force);
                }
            }
            Shape2d::Scaled(_) => {}
        }

        if !force.is_finite() || !torque.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        Ok((force, torque, lever, speed))
    }

    fn clamp_wind_force_torque(
        b: &BodyData2d,
        force: &mut Vec2,
        torque: &mut f32,
        lever: Vec2,
        max_lever_len: f32,
        speed: f32,
        inv_dt: f32,
    ) {
        if speed <= 0.0 {
            return;
        }
        // Clamp BOTH drag and lift (via full `force.length()`) as well as angular lever-arm
        // acceleration contribution at the application point so neither drag nor lift nor spin
        // torque can reverse or overshoot relative velocity in a single step.
        let lever_sq = lever.length_squared();
        let k = b.inv_mass + b.inv_inertia * lever_sq;
        let force_len = force.length();
        let push_force = k * force_len;
        let dv_lin = *force * b.inv_mass;
        let dw_ang = *torque * b.inv_inertia;
        let dv_at_lever = (dv_lin + Vec2::new(-lever.y, lever.x) * dw_ang).length();
        let ref_arm = max_f32(max_lever_len, b.max_extent);
        let dv_bound = dv_lin.length() + abs_f32(dw_ang) * ref_arm;
        let push = max_f32(push_force, max_f32(dv_at_lever, dv_bound));
        let limit = speed * inv_dt;
        if push > limit && push > 0.0 {
            let scale = limit / push;
            *force = *force * scale;
            *torque *= scale;
        }
    }

    /// Computes aerodynamic drag and lift forces on a single shape using projected cross-sectional
    /// areas relative to `v_rel = desc.velocity - v_point`, applying stability clamping across
    /// both drag and lift so high winds cannot reverse relative velocity in a single step.
    pub fn apply_wind(&mut self, shape_id: ShapeId, desc: WindDesc2d) -> Result<(), PhysicsError> {
        desc.validate()?;
        if !self.shape_ids.is_valid(shape_id.index, shape_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let s_idx = shape_id.index as usize;
        let srec = &self.shapes[s_idx];
        if !srec.alive {
            return Err(PhysicsError::InvalidHandle);
        }
        if srec.is_sensor || desc.air_density == 0.0 {
            return Ok(());
        }
        let body_id = srec.body_id;
        let b_idx = body_id.index as usize;
        let slot = self
            .body_slots
            .get(b_idx)
            .copied()
            .ok_or(PhysicsError::InvalidHandle)?;
        if slot.body_type() != BodyType::Dynamic {
            return Ok(());
        }
        let b = self.bodies[b_idx];
        if b.disabled || b.quarantined || b.inv_mass <= 0.0 {
            return Ok(());
        }
        if !b.awake && !desc.wake {
            return Ok(());
        }

        let (mut force, mut torque, lever, speed) = Self::compute_shape_wind_raw(&b, srec, desc)?;
        if speed <= 0.0 {
            return Ok(());
        }
        let inv_dt = self.wind_inv_dt();
        Self::clamp_wind_force_torque(
            &b,
            &mut force,
            &mut torque,
            lever,
            lever.length(),
            speed,
            inv_dt,
        );

        let next_force = (b.force + force).flush_subnormal();
        let next_torque = flush_subnormal_f32(b.torque + torque);
        if !next_force.is_finite() || !next_torque.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if force != Vec2::ZERO || torque != 0.0 {
            if desc.wake {
                self.wake_body_internal(b_idx);
            }
            self.bodies[b_idx].force = next_force;
            self.bodies[b_idx].torque = next_torque;
        }
        Ok(())
    }

    /// Applies aerodynamic wind drag and lift to every solid shape attached to `body_id` in
    /// canonical shape-ID order, accumulating total force and torque before clamping once so
    /// multi-fixture compounds cannot overshoot stability bounds.
    pub fn apply_wind_to_body(
        &mut self,
        body_id: BodyId,
        desc: WindDesc2d,
    ) -> Result<(), PhysicsError> {
        desc.validate()?;
        if !self.body_ids.is_valid(body_id.index, body_id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        let b_idx = body_id.index as usize;
        let slot = self
            .body_slots
            .get(b_idx)
            .copied()
            .ok_or(PhysicsError::InvalidHandle)?;
        if slot.body_type() != BodyType::Dynamic || desc.air_density == 0.0 {
            return Ok(());
        }
        let b = self.bodies[b_idx];
        if b.disabled || b.quarantined || b.inv_mass <= 0.0 {
            return Ok(());
        }
        if !b.awake && !desc.wake {
            return Ok(());
        }
        let shapes = &mut self.wind_shapes;
        shapes.clear();
        let mut cursor = b.first_shape;
        while let Some(s) = self.shapes.get(cursor as usize) {
            if s.alive
                && !s.is_sensor
                && let Some(gen_val) = self.shape_ids.generation_of(cursor)
            {
                shapes.push(ShapeId::from_raw(cursor, gen_val));
            }
            cursor = s.next_body_shape;
        }
        shapes.sort_unstable_by_key(|s| s.raw());

        let mut total_force = Vec2::ZERO;
        let mut total_torque = 0.0f32;
        let mut max_speed = 0.0f32;
        let mut max_lever_len = 0.0f32;
        let mut dominant_lever = Vec2::ZERO;
        for sid in shapes {
            let srec = &self.shapes[sid.index as usize];
            let (f, tau, lever, speed) = Self::compute_shape_wind_raw(&b, srec, desc)?;
            total_force += f;
            total_torque += tau;
            if !total_force.is_finite() || !total_torque.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let lever_len = lever.length();
            if lever_len > max_lever_len {
                max_lever_len = lever_len;
                dominant_lever = lever;
            }
            max_speed = max_f32(max_speed, speed);
        }
        if max_speed <= 0.0 {
            return Ok(());
        }
        let inv_dt = self.wind_inv_dt();
        Self::clamp_wind_force_torque(
            &b,
            &mut total_force,
            &mut total_torque,
            dominant_lever,
            max_lever_len,
            max_speed,
            inv_dt,
        );

        let next_force = (b.force + total_force).flush_subnormal();
        let next_torque = flush_subnormal_f32(b.torque + total_torque);
        if !next_force.is_finite() || !next_torque.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if total_force != Vec2::ZERO || total_torque != 0.0 {
            if desc.wake {
                self.wake_body_internal(b_idx);
            }
            self.bodies[b_idx].force = next_force;
            self.bodies[b_idx].torque = next_torque;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_polygon_wind(
    vertices: &[Vec2],
    body_q: Rot2,
    body_local_center: Vec2,
    shape_local_tf: Transform2,
    dir: Vec2,
    perp_dir: Vec2,
    q_dyn: f32,
    drag: f32,
    lift: f32,
    total_force: &mut Vec2,
    total_torque: &mut f32,
) {
    let count = vertices.len();
    if count < 3 {
        return;
    }
    let shape_q = body_q * shape_local_tf.q;
    let mut v1 = vertices[count - 1];
    for &v2 in vertices {
        let edge_local = v2 - v1;
        let edge_center_local = (v1 + v2) * 0.5;
        v1 = v2;

        let d = shape_q.rotate(edge_local);
        let area_perp = d.perp_dot(dir);
        if area_perp <= 0.0 {
            continue; // Leeward / back-facing edge.
        }
        let normal = Vec2::new(d.y, -d.x).normalize_or_zero();
        // Projected area along wind weighted by windward sine (`area_perp * cos(alpha)`) gives
        // smooth zero lift at 0 deg and 90 deg and peak aerodynamic deflection at 45 deg.
        let lift_proj = area_perp * normal.perp_dot(dir);
        let f_edge = dir * (q_dyn * drag * area_perp) + perp_dir * (q_dyn * lift * lift_proj);
        let edge_body_local = shape_local_tf.p + shape_local_tf.q.rotate(edge_center_local);
        let edge_lever = body_q.rotate(edge_body_local - body_local_center);
        *total_force += f_edge;
        *total_torque += edge_lever.perp_dot(f_edge);
    }
}

#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Applies a radial blast impulse in authoritative `f64` world coordinates, returning the
    /// number of distinct dynamic bodies affected.
    pub fn explode(&mut self, desc: ExplosionDesc2d<DVec2>) -> Result<usize, PhysicsError> {
        Ok(self
            .explode_with_scratch(desc, &mut ExplosionScratch2d::default())?
            .affected_bodies)
    }
    /// Apply a blast in absolute coordinates using reusable buffers.
    pub fn explode_with_scratch(
        &mut self,
        desc: ExplosionDesc2d<DVec2>,
        scratch: &mut ExplosionScratch2d<DVec2>,
    ) -> Result<ExplosionReport2d, PhysicsError> {
        let result = self.inner.explode_core(
            desc.position,
            Some(self.origin),
            desc.position.sub_to_f32(self.origin),
            Some(&self.world_positions),
            desc,
            scratch,
            |v| desc.position.offset(v),
        );
        scratch.finish(result)
    }

    /// Applies aerodynamic drag and lift to a single shape.
    #[inline]
    pub fn apply_wind(&mut self, shape_id: ShapeId, desc: WindDesc2d) -> Result<(), PhysicsError> {
        self.inner.apply_wind(shape_id, desc)
    }

    /// Applies aerodynamic drag and lift to every solid shape on `body_id`.
    #[inline]
    pub fn apply_wind_to_body(
        &mut self,
        body_id: BodyId,
        desc: WindDesc2d,
    ) -> Result<(), PhysicsError> {
        self.inner.apply_wind_to_body(body_id, desc)
    }
}

#[test]
fn chain_lift_uses_rotated_left_normal() {
    let chain =
        crate::ChainSegment2d::try_new(-Vec2::X, Vec2::ZERO, Vec2::X * 1.7, Vec2::X * 3.).unwrap();
    for angle in [0., 0.63] {
        let q = Rot2::from_radians(angle);
        let s = ShapeRecord2d {
            shape: Shape2d::ChainSegment(chain),
            local_transform: Transform2 { p: Vec2::ZERO, q },
            ..Default::default()
        };
        let wind = WindDesc2d::new(q.rotate(Vec2::new(3., 4.)), 0., 0.7);
        let (force, _, _, _) =
            World2d::compute_shape_wind_raw(&BodyData2d::default(), &s, wind).unwrap();
        let expected =
            q.rotate(Vec2::new(0.8, -0.6)) * (0.5 * wind.air_density * 25. * 0.7 * 1.7 * 0.8 * 0.6);
        assert!((force - expected).length() < 1e-4);
    }
}
