use baryx_3d::{
    Aabb3, BodyId, BodyPose3d, BodyType, DVec3, ImpulseTarget3d, PointImpulse3d, Quat,
    QueryFilter3d, QueryTarget3d, ResolvedQueryTarget3d, Shape3d, ShapeCastScratch3d,
    ShapeCastStatus, ShapeId, Transform3, Vec3, World3dCore, WorldPos3,
    geom::{PointProjection3d, project_point_3d},
};
use baryx_foundation::math::{
    Vec2, abs_f32, abs_f64, atan2, clamp_f32, flush_subnormal_f32, max_f32, max_f64, max_zero_f32,
    min_f64, narrow_down_f32, sin_cos,
};

use crate::{
    FrictionCombiner, Result, SteeringSettings, WheelDesc3d, WheelState3d, WheelSurfaceContact,
    drivetrain::WheelSpin,
    finite,
    mobility::Mobility,
    require,
    state::{Corner, CornerExt, MAX_COMPRESSION, SupportKind},
};

// A near-vertical witness is a curb face rather than a support. Rounded edge
// witnesses with an upward component can still lift the wheel over the curb.

const TREAD_PLANE_TOLERANCE: f32 = 1.0e-3;

pub(crate) struct Probe {
    shape: Option<Shape3d>,
}

pub(crate) struct ProbeContext<'a, P: WorldPos3> {
    pub world: &'a World3dCore<P>,
    pub chassis: BodyId,
    pub pose: BodyPose3d<P>,
    pub dt: f32,
    pub filter: QueryFilter3d,
    pub vertical: Vec3,
    pub min_dot: f32,
    pub com: P,
    pub predict: bool,
    pub has_gravity_override: bool,
    pub grip: [f32; 2],
    pub wheel_index: usize,
    pub chassis_mobility: Mobility,
    pub rubble_mass_ratio_threshold: f32,
    pub surfaces: Option<&'a crate::VehicleSurfaceTable3d>,
    pub friction_combiner: Option<&'a dyn FrictionCombiner>,
}

#[derive(Clone, Copy)]
pub(crate) struct Hit<P> {
    pub shape_id: ShapeId,
    subshape_id: u32,
    point: P,
    normal: Vec3,
    pub body: BodyId,
    length: f32,
}

#[derive(Clone, Copy)]
struct ProbeRay<P> {
    t: f64,
    body_id: BodyId,
    shape_id: ShapeId,
    subshape_id: u32,
    point: P,
    normal: Vec3,
}

// Published leaves can survive quarantine. Test participation before ranking
// a hit or running any material callbacks, just like soft-body coupling.
pub(crate) fn live_link_pose<P: WorldPos3>(
    world: &World3dCore<P>,
    link: baryx_3d::ArticulationLinkId,
) -> Option<BodyPose3d<P>> {
    let pose = world.articulation_link_pose(link).ok()?;
    world
        .point_velocity_target(ImpulseTarget3d::Link(link), pose.p)
        .ok()?;
    Some(pose)
}

// Keep the filtered rigid collector for backfaces, rejected walls and terrain IDs.
// Mixed queries break exact ties in favor of rigid bodies.
fn probe_ray<P: WorldPos3>(
    world: &World3dCore<P>,
    origin: DVec3,
    dir: Vec3,
    limit: f64,
    filter: QueryFilter3d,
    mut accept: impl FnMut(&ProbeRay<P>) -> bool,
) -> Result<Option<ProbeRay<P>>> {
    let convert = |h: &baryx_3d::WorldRayHit3d<P>| ProbeRay {
        t: h.t,
        body_id: h.body_id,
        shape_id: h.shape_id,
        subshape_id: h.subshape_id,
        point: h.point,
        normal: h.normal,
    };
    let mut best = world
        .cast_ray_f64_with_collector(origin, dir, limit, filter, |h| accept(&convert(h)))?
        .as_ref()
        .map(convert);
    // The nearest unfiltered hit can be a rejected curb above a valid link. Keep the
    // same predicate and retain the triangle ID for every candidate on the segment.
    let mut owner = best.map(|h| QueryTarget3d::RigidBody(h.body_id));
    let local_origin = P::from_dvec3(origin);
    let ray = baryx_3d::Ray3d {
        origin: origin.sub_to_f32(local_origin.to_dvec3()),
        dir,
        max_t: limit as f32,
    };
    let end = dir * ray.max_t;
    let bounds = Aabb3::new(end.min(Vec3::ZERO), end.max(Vec3::ZERO));
    let options = baryx_3d::RayCastOptions3d {
        back_face_mode: filter.back_face_mode,
        treat_convex_as_solid: filter.treat_convex_as_solid,
    };
    world.visit_articulation_shapes_in_aabb(
        local_origin,
        Aabb3::from_f64_offset(bounds, origin),
        filter,
        |link, sid, desc, tf| {
            if live_link_pose(world, link).is_none() {
                return;
            }
            let Some(h) = baryx_geom3d::raycast_shape_3d_with_options(
                &desc.shape,
                tf,
                ray,
                options,
                world.config().simd_mode,
            ) else {
                return;
            };
            let target = QueryTarget3d::ArticulationLink(link);
            let t = f64::from(h.t);
            if let (Some(old), Some(old_owner)) = (best, owner)
                && (old.t, old_owner, old.shape_id, old.subshape_id)
                    <= (t, target, sid, h.subshape_id)
            {
                return;
            }
            let Some(body_id) = world.shape_owner(sid) else {
                return;
            };
            let sample = ProbeRay {
                t,
                body_id,
                shape_id: sid,
                subshape_id: h.subshape_id,
                point: P::from_dvec3(origin + dir.to_dvec3() * t),
                normal: h.normal,
            };
            if accept(&sample) {
                best = Some(sample);
                owner = Some(target);
            }
        },
    )?;
    Ok(best)
}

struct ProbeCast<P> {
    target: QueryTarget3d,
    shape: ShapeId,
    subshape: u32,
    fraction: f64,
    witness_target: P,
    contact_normal: Vec3,
    surface_normal: Vec3,
}

// Support of a smaller cylindrical core dilated by the shoulder radius.
fn cylinder_support(wheel: WheelDesc3d, axle: Vec3, normal: Vec3) -> f32 {
    let bevel = wheel.shoulder_radius;
    (wheel.radius - bevel) * axle.cross(normal).length()
        + (0.5 * wheel.width - bevel) * abs_f32(axle.dot(normal))
        + bevel
}

fn steering_orientation(chassis: Quat, desc: WheelDesc3d, angle: f32) -> Quat {
    chassis * Quat::from_axis_angle(desc.steering_axis, angle) * desc.orientation
}

impl Probe {
    pub fn new(wheel: WheelDesc3d) -> Result<Self> {
        Ok(Self {
            shape: wheel.shape()?,
        })
    }

    // Offset of the supporting point from the wheel center. A smaller sphere
    // starts lower along the suspension, while a ray follows that axis all the way.
    fn support_offset(&self, wheel: WheelDesc3d, up: Vec3, axle: Vec3, n: Vec3) -> Vec3 {
        match &self.shape {
            Some(Shape3d::Sphere(s)) => up * (wheel.radius - s.radius) + n * s.radius,
            Some(Shape3d::Cylinder(c)) => {
                let bevel = wheel.shoulder_radius;
                let dot = axle.dot(n);
                let radial = (n - axle * dot).normalize_or_zero();
                if abs_f32(dot) * wheel.width <= TREAD_PLANE_TOLERANCE {
                    // The median witness retains the full geometric support height.
                    return n * cylinder_support(wheel, axle, n);
                }
                let cap = if dot > 0. {
                    c.half_height - bevel
                } else {
                    bevel - c.half_height
                };
                radial * (c.radius - bevel) + axle * cap + n * bevel
            }
            _ => up * wheel.radius,
        }
    }

    fn sweep<P: WorldPos3>(
        &self,
        context: &ProbeContext<'_, P>,
        mount: BodyPose3d<P>,
        up: Vec3,
        wheel: WheelDesc3d,
        scratch: &mut ShapeCastScratch3d,
    ) -> Result<Option<Hit<P>>> {
        let query = context.world;
        let filter = context.filter;
        let support_normal =
            |n: Vec3| n.dot(context.vertical) >= context.min_dot && n.dot(up) > 0.05;
        let offset = if matches!(self.shape, Some(Shape3d::Sphere(_))) {
            wheel.radius - wheel.probe_radius.unwrap_or(wheel.radius)
        } else {
            0.
        };
        let droop = wheel.suspension.max_length + offset;
        if let Some(shape) = &self.shape {
            let pose = BodyPose3d::new(mount.p, mount.q * axle_orientation());
            let mut best = query
                .cast_shape_with_scratch(shape, pose, -up * droop, filter, scratch, |hit| {
                    matches!(
                        hit.status,
                        ShapeCastStatus::Hit | ShapeCastStatus::InitialOverlap
                    ) && support_normal(hit.contact_normal)
                })?
                .map(|h| ProbeCast {
                    target: QueryTarget3d::RigidBody(h.body),
                    shape: h.shape,
                    subshape: h.subshape,
                    fraction: h.precise_fraction,
                    witness_target: h.witness_target,
                    contact_normal: h.contact_normal,
                    surface_normal: h.surface_normal,
                });
            // Unified closest-only sweeps cannot reject vertical walls or retain per-triangle IDs.
            // Visit link leaves in the swept bounds and compare accepted witnesses without a spill buffer.
            let start = Transform3 {
                p: Vec3::ZERO,
                q: pose.q.normalize(),
            };
            let delta = -up * droop;
            let bounds = shape.compute_aabb(start);
            let origin = pose.p.to_dvec3();
            let area = pose
                .p
                .conservative_world_aabb(bounds)
                .union(Aabb3::from_f64_offset(bounds, origin.offset(delta)));
            query.visit_articulation_shapes_in_aabb(
                pose.p,
                area,
                filter,
                |link, sid, desc, tf| {
                    let target = QueryTarget3d::ArticulationLink(link);
                    let Some(link_pose) = live_link_pose(query, link) else {
                        return;
                    };
                    let relative = (link_pose.p.to_dvec3() - origin)
                        .offset(link_pose.q.rotate(desc.local_transform.p));
                    baryx_geom3d::visit_wide_cast_hits_3d(
                        shape,
                        start,
                        delta,
                        Vec3::ZERO,
                        &desc.shape,
                        relative,
                        tf.q,
                        query.config().simd_mode,
                        |h| {
                            if matches!(
                                h.status,
                                ShapeCastStatus::Hit | ShapeCastStatus::InitialOverlap
                            ) && support_normal(h.contact_normal)
                                && best.as_ref().is_none_or(|old| {
                                    (h.precise_fraction, target, sid, h.subshape)
                                        < (old.fraction, old.target, old.shape, old.subshape)
                                })
                            {
                                best = Some(ProbeCast {
                                    target,
                                    shape: sid,
                                    subshape: h.subshape,
                                    fraction: h.precise_fraction,
                                    witness_target: P::from_dvec3(origin + h.precise_witnesses[1]),
                                    contact_normal: h.contact_normal,
                                    surface_normal: h.surface_normal,
                                });
                            }
                        },
                    );
                },
            )?;
            let Some(hit) = best else {
                // A parallel barrel can make the convex cast degenerate.
                // Confirm the projected median on the same supporting fixture.
                let Shape3d::Cylinder(cylinder) = shape else {
                    return Ok(None);
                };
                let axle = mount.q.rotate(Vec3::X);
                let Some(ray) = probe_ray(
                    query,
                    mount.p.to_dvec3(),
                    -up,
                    f64::from(droop + cylinder.radius * 2.),
                    filter,
                    |r| r.t > 0. && support_normal(r.normal) && abs_f32(axle.dot(r.normal)) <= 1e-4,
                )?
                else {
                    return Ok(None);
                };
                let n = ray.normal;
                let length = ray.t as f32 - cylinder.radius / up.dot(n);
                if length > droop {
                    return Ok(None);
                }
                let center = mount.p.to_dvec3().offset(-up * length);
                let Some(surface) = probe_ray(
                    query,
                    center,
                    -n,
                    f64::from(cylinder.radius + TREAD_PLANE_TOLERANCE),
                    filter,
                    |h| {
                        h.shape_id == ray.shape_id
                            && h.normal.dot(n) >= 0.99999
                            && abs_f64(h.t - f64::from(cylinder.radius))
                                <= f64::from(TREAD_PLANE_TOLERANCE)
                    },
                )?
                else {
                    return Ok(None);
                };
                return Ok(Some(Hit {
                    point: surface.point,
                    normal: n,
                    body: surface.body_id,
                    shape_id: surface.shape_id,
                    subshape_id: surface.subshape_id,
                    length,
                }));
            };
            // Strip the conservative cast tolerance from the travel.
            // A convex sweep reports contact as soon as its separation
            // is within the manifold margin, not at geometric touch.
            let normal = hit.contact_normal.normalize_or_zero();
            let alignment = normal.dot(up);
            let center_from_surface = mount.p.sub_to_f32(hit.witness_target);
            let support = match shape {
                Shape3d::Sphere(sphere) => sphere.radius,
                Shape3d::Cylinder(_) => cylinder_support(wheel, mount.q.rotate(Vec3::X), normal),
                _ => 0.0,
            };
            let length = (center_from_surface.dot(normal) - support) / alignment;
            if length - offset > wheel.suspension.max_length {
                return Ok(None);
            }
            // Coalesce nearly planar treads to their median patch.
            // A convex cylinder witness flips between cap edges at
            // zero camber. Treating that discontinuity as a point
            // force instead of a distributed patch excites body roll.
            let (point, subshape_id) = if matches!(shape, Shape3d::Cylinder(_))
                && normal.dot(hit.surface_normal) >= 0.99999
                && abs_f32(mount.q.rotate(Vec3::X).dot(normal)) * wheel.width
                    <= TREAD_PLANE_TOLERANCE
            {
                let center_offset = -up * length;
                let distance = (center_from_surface + center_offset).dot(normal);
                let center = mount.p.add_f32(center_offset - normal * distance);
                // The median plane point is a valid witness only if the
                // same support actually passes through that part of the tread.
                let tolerance = baryx_foundation::math::min_f32(
                    max_f32(
                        TREAD_PLANE_TOLERANCE,
                        center.sub_to_f32(P::default()).length() * f32::EPSILON * 2.,
                    ),
                    0.02,
                );
                let origin = center.to_dvec3().offset(normal * tolerance);
                probe_ray(
                    query,
                    origin,
                    -normal,
                    f64::from(2.0 * tolerance),
                    filter,
                    |surface| {
                        surface.shape_id == hit.shape
                            && surface.t > 0.0
                            && surface.normal.dot(normal) >= 0.99999
                    },
                )?
                .map_or((hit.witness_target, hit.subshape), |surface| {
                    (surface.point, surface.subshape_id)
                })
            } else {
                (hit.witness_target, hit.subshape)
            };
            Ok(Some(Hit {
                point,
                normal,
                body: query
                    .shape_owner(hit.shape)
                    .ok_or(baryx_3d::PhysicsError::InvalidHandle)?,
                shape_id: hit.shape,
                subshape_id,
                length: length - offset,
            }))
        } else {
            let max_t = droop + wheel.radius + wheel.probe_clearance;
            let hit = probe_ray(
                query,
                mount.p.to_dvec3().offset(up * wheel.probe_clearance),
                -up,
                f64::from(max_t),
                filter,
                |hit| {
                    support_normal(interior_boundary(query, hit).map_or(hit.normal, |p| p.normal))
                },
            )?;
            hit.map(|hit| {
                let (point, normal, t) =
                    interior_boundary(query, &hit).map_or((hit.point, hit.normal, hit.t), |p| {
                        (
                            hit.point.add_f32(p.point),
                            p.normal,
                            -f64::from(p.distance) / f64::from(p.normal.dot(up)),
                        )
                    });
                Ok(Hit {
                    shape_id: hit.shape_id,
                    subshape_id: hit.subshape_id,
                    point,
                    normal,
                    body: hit.body_id,
                    length: (t - f64::from(wheel.radius) - f64::from(wheel.probe_clearance)) as f32,
                })
            })
            .transpose()
        }
    }

    pub fn locate<P: WorldPos3>(
        &self,
        context: &ProbeContext<'_, P>,
        desc: WheelDesc3d,
        wheel: &WheelState3d<P>,
        scratch: &mut ShapeCastScratch3d,
    ) -> Result<Option<Hit<P>>> {
        let world = context.world;
        let pose = context.pose;
        let old = *wheel;
        let suspension = desc.suspension;
        let up = pose.q.rotate(-desc.suspension_direction);
        // A centerline ray has no axle-dependent geometry.
        let steered = if self.shape.is_some() {
            steering_orientation(pose.q, desc, wheel.steer_angle)
        } else {
            pose.q
        };
        let mount = BodyPose3d::new(pose.p.add_f32(pose.q.rotate(desc.mount)), steered);
        let predicted = if context.predict
            && let (Some(body), Some(shape_id)) = (old.contact_body, old.shape_id)
            && world.shape_owner(shape_id) == Some(body)
            && world.body_type(body) == Some(BodyType::Static)
            && world.is_body_enabled(body) == Some(true)
            && world.shape(shape_id).is_some_and(|s| !s.is_sensor)
            && !context.filter.excluded_bodies.contains(&Some(body))
            && old.contact_normal.dot(up) > 0.2
            && old.contact_normal.dot(context.vertical) >= context.min_dot
        {
            let n = old.contact_normal;
            let delta = mount.p.sub_to_f32(old.contact_point);
            let support = self.support_offset(desc, up, steered.rotate(Vec3::X), n);
            let length = (delta - support).dot(n) / up.dot(n);
            let point = mount.p.add_f32(-up * length - support);
            (length <= suspension.max_length
                && point.sub_to_f32(old.contact_point).length() < desc.width * 0.5)
                .then_some(Hit {
                    point,
                    normal: n,
                    length,
                    body,
                    shape_id,
                    subshape_id: old.subshape_id,
                })
        } else {
            None
        };
        match predicted {
            Some(hit) => Ok(Some(hit)),
            None => self.sweep(context, mount, up, desc, scratch),
        }
    }

    pub fn sample<P: WorldPos3>(
        context: &ProbeContext<'_, P>,
        desc: WheelDesc3d,
        wheel: &mut WheelState3d<P>,
        hit: Option<Hit<P>>,
        history: &mut crate::state::WheelHistory,
    ) -> Result<(Corner, CornerExt, Vec2)> {
        let world = context.world;
        let pose = context.pose;
        let old = *wheel;
        let suspension = desc.suspension;
        *wheel = WheelState3d {
            was_grounded: old.grounded,
            was_slipping: crate::feedback::slipping(&old),
            was_bottomed: crate::feedback::bottomed(&old, desc),
            material_id: if old.grounded { old.material_id } else { 0 },
            effect_id: if old.grounded { old.effect_id } else { 0 },
            suspension_length: suspension.max_length,
            angular_velocity: old.angular_velocity,
            spin_angle: old.spin_angle,
            steer_angle: old.steer_angle,
            ..Default::default()
        };
        let Some(hit) = hit else {
            return Ok((Corner::default(), CornerExt::default(), Vec2::ZERO));
        };
        let normal = hit.normal.normalize_or_zero();
        let target = world
            .resolve_query_target(hit.shape_id)
            .ok_or(baryx_3d::PhysicsError::InvalidHandle)?;
        let shape = match target {
            ResolvedQueryTarget3d::Rigid { shape, .. } => world.shape(shape),
            ResolvedQueryTarget3d::ArticulationLink { shape, .. } => {
                world.articulation_shape(shape).map(|(_, desc)| desc)
            }
        }
        .ok_or(baryx_3d::PhysicsError::InvalidHandle)?;
        let material = world
            .shape_sub_material_id(hit.shape_id, hit.subshape_id)
            .ok_or(baryx_3d::PhysicsError::InvalidHandle)?;
        let id = u32::from(material);
        let surface = context.surfaces.map(|s| s.lookup(id)).unwrap_or_default();
        let length = hit.length + surface.sinkage;
        finite(length.is_finite())?;
        if length > suspension.max_length {
            return Ok((Corner::default(), CornerExt::default(), Vec2::ZERO));
        }
        wheel.contact_point = hit.point;
        wheel.contact_normal = normal;
        let (mut c, force_point) = contact_corner(
            desc,
            pose,
            context.chassis_mobility,
            context.com,
            wheel,
            length,
        )?;
        wheel.compression = max_zero_f32(c.compression);
        history.travel = length;
        let load = c.load;
        let road_friction = world
            .material(material)
            .map_or(shape.friction, |m| m.friction);
        let (wheel_friction, grip) = if let Some(combiner) = context.friction_combiner {
            let contact = WheelSurfaceContact {
                wheel_index: context.wheel_index,
                tire_longitudinal_friction: desc.tire.friction * desc.tire.longitudinal.peak,
                tire_lateral_friction: desc.tire.friction * desc.tire.lateral.peak,
                ground_friction: road_friction,
                ground_body: hit.body,
                ground_shape: hit.shape_id,
                ground_material_id: u16::try_from(id).unwrap_or(u16::MAX),
                subshape_id: hit.subshape_id,
            };
            let (comb_long, comb_lat) = combiner.combine(&contact);
            finite(comb_long.is_finite() && comb_lat.is_finite())?;
            require(comb_long >= 0.0 && comb_lat >= 0.0)?;
            let avg =
                flush_subnormal_f32((0.5 * (f64::from(comb_long) + f64::from(comb_lat))) as f32);
            let g = [
                flush_subnormal_f32(comb_long * context.grip[0]),
                flush_subnormal_f32(comb_lat * context.grip[1]),
            ];
            let max_mu = max_f32(max_f32(comb_long, comb_lat), max_f32(g[0], g[1]));
            let nominal_load = f64::from(max_zero_f32(suspension.preload))
                + f64::from(c.stiffness) * f64::from(suspension.max_length);
            let load_scale = max_f64(f64::from(max_zero_f32(load)), min_f64(nominal_load, 1.0e6));
            finite(
                avg.is_finite()
                    && g.iter().all(|v| v.is_finite())
                    && ((f64::from(max_mu) * load_scale) as f32).is_finite()
                    && ((f64::from(max_mu) * (load_scale * f64::from(context.dt))) as f32)
                        .is_finite(),
            )?;
            (avg, g)
        } else {
            let combined = baryx_foundation::math::sqrt_f32(road_friction)
                * baryx_foundation::math::sqrt_f32(desc.tire.friction);
            let g = [
                combined * desc.tire.longitudinal.peak * context.grip[0],
                combined * desc.tire.lateral.peak * context.grip[1],
            ];
            finite(
                (desc.tire.friction * (max_zero_f32(load) * context.dt)).is_finite()
                    && g.iter().all(|v| v.is_finite()),
            )?;
            (combined, g)
        };
        wheel.grounded = true;
        wheel.contact_body = Some(hit.body);

        wheel.shape_id = Some(hit.shape_id);
        wheel.subshape_id = hit.subshape_id;
        wheel.friction = wheel_friction;
        wheel.material_id = id;
        wheel.effect_id = surface.effect_id;
        wheel.grip = [
            grip[0] * surface.longitudinal_grip,
            grip[1] * surface.lateral_grip,
        ];
        finite(wheel.grip.iter().all(|g| g.is_finite()))?;
        wheel.suspension_length = clamp_f32(length, suspension.min_length, suspension.max_length);
        let mut ext = CornerExt::default();
        let ground_v = target_velocity(world, target, hit.point, context.dt)?;
        let v = world.try_velocity_at_point(context.chassis, force_point)? - ground_v;
        if let ResolvedQueryTarget3d::Rigid { body, .. } = target {
            let support = RigidSupport::sample(
                world,
                body,
                wheel,
                ground_v,
                v,
                c.load,
                context.has_gravity_override,
            )?;
            support.apply_to_corner(
                &mut c,
                &mut ext,
                context.chassis_mobility,
                normal,
                context.rubble_mass_ratio_threshold,
            );
        }
        let patch_velocity = Vec2::new(v.dot(c.forward), v.dot(c.right));
        if old.shape_id == wheel.shape_id
            && old.subshape_id == wheel.subshape_id
            && old.contact_body == wheel.contact_body
            && old.contact_normal.dot(normal) > 0.99
            && old.contact_point.sub_to_f32(hit.point).length() <= 2. * desc.radius
        {
            history.warm = true;
        }
        Ok((c, ext, patch_velocity))
    }
}

pub(crate) fn contact_corner<P: WorldPos3>(
    desc: WheelDesc3d,
    pose: BodyPose3d<P>,
    mass: Mobility,
    com: P,
    wheel: &WheelState3d<P>,
    length: f32,
) -> Result<(Corner, P)> {
    let suspension = desc.suspension;
    require(length <= suspension.max_length)?;
    let up = pose.q.rotate(-desc.suspension_direction);
    let steered = steering_orientation(pose.q, desc, wheel.steer_angle);
    let normal = wheel.contact_normal;
    let heading = steered.rotate(Vec3::Z);
    let mut forward = steered.rotate(Vec3::X).cross(normal).normalize_or_zero();
    if forward == Vec3::ZERO {
        forward = (heading - normal * normal.dot(heading)).normalize_or_zero();
    }
    if forward.dot(heading) < 0. {
        forward = -forward;
    }
    let right = normal.cross(forward).normalize_or_zero();
    require(forward != Vec3::ZERO && right != Vec3::ZERO)?;
    let compression = suspension.rest_length - length;
    require(compression <= MAX_COMPRESSION)?;
    let force_point = desc
        .force_point
        .map_or(wheel.contact_point, |p| pose.p.add_f32(pose.q.rotate(p)));
    let (rates, load) = suspension_response(desc, mass, com, force_point, up, compression)?;
    let c = Corner {
        arm: force_point.sub_to_f32(com).flush_subnormal(),
        forward,
        right,
        alignment: max_f32(0.5, normal.dot(up)),
        compression,
        load,
        stiffness: rates.stiffness,
        bump: rates.bump,
        rebound: rates.rebound,
        stop: suspension.min_length - length,
        ..Default::default()
    };
    Ok((c, force_point))
}

pub(crate) fn suspension_response<P: WorldPos3>(
    desc: WheelDesc3d,
    chassis: Mobility,
    com: P,
    force_point: P,
    up: Vec3,
    compression: f32,
) -> Result<(crate::desc::SpringRates, f32)> {
    let inverse = chassis.inverse_mass_at_point(com, force_point, up)?;
    let rates = desc
        .suspension
        .spring
        .at_mass(if inverse > 0. { 1. / inverse } else { 1. })?;
    let load = desc.suspension.preload + rates.stiffness * compression;
    Ok((rates, load))
}

/// Wake policy is independent of mass and axis locks.
pub(crate) struct RigidSupport {
    pub arm: Vec3,
    pub kind: SupportKind,
    pub mobility: Mobility,
    pub prescribed: Vec3,
}

impl RigidSupport {
    pub fn rubble_attenuation(&self, chassis: Mobility, normal: Vec3, threshold: f32) -> f32 {
        if threshold <= 0. {
            return 0.;
        }
        let chassis_inv = normal.dot(chassis.translate(normal));
        let ground_inv = normal.dot(self.mobility.translate(normal));
        if chassis_inv > 0. && ground_inv > 0. {
            let ratio = ground_inv / chassis_inv;
            if ratio > threshold {
                return flush_subnormal_f32(1. - clamp_f32(threshold / ratio, 0., 1.));
            }
        }
        0.
    }

    pub fn apply_to_corner(
        &self,
        c: &mut Corner,
        ext: &mut CornerExt,
        chassis: Mobility,
        normal: Vec3,
        threshold: f32,
    ) {
        c.ground_arm = self.arm;
        c.support = self.kind;
        c.ground = self.mobility;
        c.prescribed = self.prescribed;
        ext.rubble_attenuation = self.rubble_attenuation(chassis, normal, threshold);
    }

    pub fn sample<P: WorldPos3>(
        world: &World3dCore<P>,
        body: BodyId,
        wheel: &WheelState3d<P>,
        ground_velocity: Vec3,
        relative_velocity: Vec3,
        load: f32,
        has_gravity_override: bool,
    ) -> Result<Self> {
        let (mobility, com) = Mobility::sample(world, body, wheel.contact_point)?;
        let arm = wheel.contact_point.sub_to_f32(com).flush_subnormal();
        finite(arm.is_finite())?;
        let kind = world
            .body_type(body)
            .ok_or(baryx_3d::PhysicsError::InvalidHandle)?;
        let can_be_passive = kind == BodyType::Dynamic
            && load <= 0.
            && relative_velocity.dot(wheel.contact_normal) >= 0.
            && world.gravity() == Vec3::ZERO
            && !has_gravity_override;
        let unloaded_sleeping = can_be_passive && world.is_body_awake(body) == Some(false);
        let coupled = kind == BodyType::Dynamic && !unloaded_sleeping;
        Ok(Self {
            arm,
            kind: if kind == BodyType::Dynamic {
                SupportKind::DynamicDeck { wake: coupled }
            } else {
                SupportKind::StaticOrKinematic
            },
            // Retain the response even when another constraint must wake this body.
            mobility: if kind == BodyType::Dynamic {
                mobility
            } else {
                Mobility::default()
            },
            prescribed: if kind == BodyType::Kinematic {
                ground_velocity
            } else {
                Vec3::ZERO
            },
        })
    }
}

impl Corner {
    /// Refresh speed-dependent rows after both the probe and drivetrain solve.
    pub(crate) fn update_speed(&mut self, desc: WheelDesc3d, spin: f32, velocity: Vec2) -> Result {
        let speed = max_f32(abs_f32(velocity.x), abs_f32(spin * desc.radius));
        self.reference_speed = max_f32(speed, desc.tire.static_speed);
        self.blend = rolling_blend(max_f32(speed, abs_f32(velocity.y)), desc.tire.static_speed);
        finite(velocity.is_finite() && self.reference_speed.is_finite() && self.blend.is_finite())
    }
}

pub(crate) fn link_motion<P: WorldPos3>(
    world: &World3dCore<P>,
    link: baryx_3d::ArticulationLinkId,
    point: P,
) -> Result<(Vec3, Vec3)> {
    let pose = world.articulation_link_pose(link)?;
    let v = world.articulation_link_velocity(link)?;
    Ok((
        v.linear + v.angular.cross(point.sub_to_f32(pose.p)),
        v.angular,
    ))
}

pub(crate) fn support_velocity<P: WorldPos3>(
    world: &World3dCore<P>,
    w: &WheelState3d<P>,
    point: P,
    dt: f32,
) -> Result<Vec3> {
    let target = w
        .shape_id
        .and_then(|shape| world.resolve_query_target(shape))
        .ok_or(baryx_3d::PhysicsError::InvalidHandle)?;
    target_velocity(world, target, point, dt)
}

fn target_velocity<P: WorldPos3>(
    world: &World3dCore<P>,
    target: ResolvedQueryTarget3d,
    point: P,
    dt: f32,
) -> Result<Vec3> {
    match target {
        ResolvedQueryTarget3d::ArticulationLink { link, .. } => {
            Ok(link_motion(world, link, point)?.0)
        }
        ResolvedQueryTarget3d::Rigid { body, .. } => {
            world.try_predicted_velocity_at_point(body, point, dt)
        }
    }
}

pub(crate) fn shape_material<P: WorldPos3>(
    world: &World3dCore<P>,
    id: ShapeId,
    subshape: u32,
) -> u32 {
    u32::from(
        world
            .shape_sub_material_id(id, subshape)
            .unwrap_or_default(),
    )
}
// The host can return a synthetic upward ray normal when the hardpoint is
// inside a solid. Use the actual penetration direction for that same shape.
fn interior_boundary<P: WorldPos3>(
    world: &World3dCore<P>,
    hit: &ProbeRay<P>,
) -> Option<PointProjection3d> {
    if hit.t != 0.0 {
        return None;
    }
    let (pose, shape) = match world.resolve_query_target(hit.shape_id)? {
        ResolvedQueryTarget3d::ArticulationLink { link, shape } => (
            world.articulation_link_pose(link).ok()?,
            world.articulation_shape(shape)?.1,
        ),
        ResolvedQueryTarget3d::Rigid { body, shape } => {
            (world.body_transform(body)?, world.shape(shape)?)
        }
    };
    if shape.shape.is_concave() {
        return None;
    }

    let origin = pose
        .p
        .to_dvec3()
        .offset(pose.q.rotate(shape.local_transform.p));
    let transform = Transform3 {
        p: origin.sub_to_f32(hit.point.to_dvec3()),
        q: pose.q * shape.local_transform.q,
    };
    let boundary = project_point_3d(
        &shape.shape,
        transform,
        Vec3::ZERO,
        world.config().simd_mode,
    );
    boundary.inside.then_some(boundary)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Patch {
    tangents: TangentMass,
    static_inverse: TangentMass,
    rolling_inverse: TangentMass,
    brush_blend: f32,
    reference_speed: f32,
    pub normal_inverse: f32,
    pub spring: f32,
    pub stop: f32,
    pub tire: Vec2,
    pub travel: f32,
    pub normal_speed: f32,
    pub total: Vec3,
    pub total_stop: f32,
    pub speed: Vec2,
}
impl Patch {
    pub fn with_response(
        c: Corner,
        n: Vec3,
        radius: f32,
        inertia: f32,
        response: impl Fn(Vec3) -> Vec3,
    ) -> Self {
        let xx = f64::from(max_zero_f32(c.forward.dot(response(c.forward))));
        let xy = f64::from(c.right.dot(response(c.forward)));
        let yy = f64::from(max_zero_f32(c.right.dot(response(c.right))));
        let cross_error = (xx + yy) * 4. * f64::from(f32::EPSILON);
        let tangents = TangentMass { xx, xy, yy };
        let rolling = TangentMass {
            xx: xx + f64::from(radius) * f64::from(radius) / f64::from(inertia),
            xy,
            yy,
        };
        Self {
            normal_inverse: max_zero_f32(n.dot(response(n))),
            tangents,
            static_inverse: tangents.pseudoinverse(cross_error),
            rolling_inverse: rolling.pseudoinverse(cross_error),
            brush_blend: c.blend,
            reference_speed: c.reference_speed,
            ..Default::default()
        }
    }
    pub fn normal(&self) -> f32 {
        self.spring + self.stop
    }
    #[allow(clippy::too_many_arguments)]
    pub fn suspension(
        &mut self,
        c: Corner,
        speed: f32,
        transfer: f32,
        h: f32,
        push: bool,
        limit: f32,
        compliance: f32,
        damping_scale: f32,
        max_normal_impulse: f32,
    ) -> f32 {
        let old = self.normal();
        let k = self.normal_inverse;
        let free = speed - old * k;
        let damper = (if speed < 0. { c.bump } else { c.rebound }) * damping_scale;
        let d = (damper + c.stiffness * h) * h / c.alignment;
        let load = max_zero_f32(c.load - c.stiffness * self.travel) + transfer;
        let penetration = (c.stop - self.travel) * c.alignment;
        let spring_free = if penetration > 0. {
            free + self.stop * k
        } else {
            free
        };
        self.spring = max_zero_f32((load * h / c.alignment - d * spring_free) / (1. + d * k));
        if penetration <= 0. {
            // Speculate to the travel limit without resisting earlier motion.
            self.stop = if k > 0. {
                max_zero_f32((penetration / h - free) / k - self.spring)
            } else {
                0.
            };
        } else if push && k > 0. {
            // Predict depth without the stop's own reaction. Compliance is in
            // m/N, so k*h² has the same units. The resulting impulse is elastic
            // and must survive Relax, just like the main spring's momentum.
            let depth = penetration - h * (free + k * self.spring);
            let target = clamp_f32(depth * h * k / (k * h * h + compliance), 0., limit);
            self.stop = target / k;
        }
        if max_normal_impulse > 0.0 {
            let total = self.spring + self.stop;
            if total > max_normal_impulse {
                let excess = total - max_normal_impulse;
                let stop_cut = baryx_foundation::math::min_f32(self.stop, excess);
                self.stop -= stop_cut;
                let rem = excess - stop_cut;
                if rem > 0.0 {
                    self.spring = max_zero_f32(self.spring - rem);
                }
            }
        }
        self.normal_speed = free + k * self.normal();
        self.normal() - old
    }
    pub fn solve_tire(
        &mut self,
        velocity: Vec2,
        desc: WheelDesc3d,
        axis: &mut WheelSpin,
        radius: f32,
        budget: Vec2,
        surface: Option<Vec2>,
    ) -> Result<Vec2> {
        let old = self.tire;
        let mut target = Vec2::ZERO;
        if budget.x > 0. || budget.y > 0. {
            let stop = self.static_inverse.mul_vec2(-velocity);
            let stop_brake = axis.stop_impulse(stop.x * radius);
            let rolling_stop = if axis.can_hold(stop_brake) {
                stop
            } else {
                let spin = axis.spin_at_limit(stop_brake);
                // At the selected brake limit, the tire and wheel inertia both
                // contribute to the longitudinal row.
                let rhs = Vec2::new(spin * radius - velocity.x, -velocity.y);
                self.rolling_inverse.mul_vec2(rhs)
            };
            target = old + rolling_stop;
            if surface.is_none() && self.brush_blend > 0.0 {
                let radius = f64::from(radius);
                let long_speed = f64::from(velocity.x);
                let longitudinal = self.tangents.xx;
                let long = if budget.x > 0.0 {
                    brush_impulse(
                        f64::from(old.x) + axis.zero_slip_delta(radius, long_speed, longitudinal),
                        longitudinal + radius * radius / f64::from(axis.inertia),
                        self.reference_speed,
                        budget.x,
                        |j| {
                            let delta = j - f64::from(old.x);
                            let spin = axis.spin_after(delta * radius);
                            let slip = (spin * radius - (long_speed + longitudinal * delta))
                                / f64::from(self.reference_speed);
                            budget.x
                                * response(
                                    desc.tire.longitudinal,
                                    desc.tire.longitudinal_stiffness,
                                    slip as f32,
                                )
                        },
                    )
                } else {
                    0.0
                };
                let lat_speed = f64::from(velocity.y);
                let lateral = self.tangents.yy;
                let lat_stop = if lateral > 0.0 {
                    f64::from(old.y) - lat_speed / lateral
                } else if lat_speed > 0.0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                let lat = if budget.y > 0.0 {
                    brush_impulse(lat_stop, lateral, self.reference_speed, budget.y, |j| {
                        let speed = (lat_speed + lateral * (j - f64::from(old.y))) as f32;
                        if speed == 0.0 {
                            0.0
                        } else {
                            budget.y
                                * response(
                                    desc.tire.lateral,
                                    desc.tire.lateral_stiffness,
                                    -atan2(speed, self.reference_speed),
                                )
                        }
                    })
                } else {
                    0.0
                };
                target = ellipse(target, budget) * (1.0 - self.brush_blend)
                    + Vec2::new(long, lat) * self.brush_blend;
            }
        }
        finite(target.is_finite())?;
        let next = project_tire(target, budget, surface);
        let delta = next - old;
        axis.angular_velocity = (f64::from(axis.angular_velocity)
            - f64::from(delta.x) * f64::from(radius) / f64::from(axis.inertia))
            as f32;
        axis.solve_brake()?;
        self.tire = next;
        self.speed = velocity
            + Vec2::new(
                (self.tangents.xx * f64::from(delta.x) + self.tangents.xy * f64::from(delta.y))
                    as f32,
                (self.tangents.yy * f64::from(delta.y) + self.tangents.xy * f64::from(delta.x))
                    as f32,
            );
        Ok(delta)
    }
}

pub(crate) fn rolling_blend(speed: f32, static_speed: f32) -> f32 {
    let t = clamp_f32(speed / static_speed - 1., 0., 1.);
    t * t * (3. - 2. * t)
}

pub(crate) fn budget(grip: [f32; 2], load: f32) -> Vec2 {
    Vec2::new(grip[0] * load, grip[1] * load)
}
pub(crate) fn project_tire(j: Vec2, bounds: Vec2, surface: Option<Vec2>) -> Vec2 {
    if let Some(capacity) = surface {
        // Slip curves constrain each axis separately. Only the road capacity
        // couples them, so saturated lateral demand cannot erase drive grip.
        ellipse(
            Vec2::new(
                clamp_f32(j.x, -bounds.x, bounds.x),
                clamp_f32(j.y, -bounds.y, bounds.y),
            ),
            capacity,
        )
    } else {
        ellipse(j, bounds)
    }
}
fn ellipse(mut j: Vec2, limit: Vec2) -> Vec2 {
    if limit.x == limit.y {
        return circle(j, f64::from(limit.x));
    }
    if limit.x <= 0. {
        return Vec2::new(0., clamp_f32(j.y, -limit.y, limit.y));
    }
    if limit.y <= 0. {
        return Vec2::new(clamp_f32(j.x, -limit.x, limit.x), 0.);
    }
    let x = f64::from(j.x) / f64::from(limit.x);
    let y = f64::from(j.y) / f64::from(limit.y);
    if x * x + y * y > 1. {
        j = j * ((1. - 4. * f32::EPSILON) / baryx_foundation::math::sqrt_f64(x * x + y * y) as f32);
    }
    j
}
fn response(curve: crate::SlipCurve, stiffness: f32, slip: f32) -> f32 {
    let x = abs_f32(slip);
    let grip = if x < curve.peak_slip {
        let t = x / curve.peak_slip;
        let a = clamp_f32(stiffness * curve.peak_slip, 0., 3.);
        t * (a + t * (3. - 2. * a + t * (a - 2.)))
    } else {
        1. - (1. - curve.sliding)
            * clamp_f32(
                (x - curve.peak_slip) / (curve.slide_slip - curve.peak_slip),
                0.,
                1.,
            )
    };
    if slip < 0. { -grip } else { grip }
}

#[derive(Clone, Copy, Default)]
struct TangentMass {
    xx: f64,
    xy: f64,
    yy: f64,
}

impl TangentMass {
    fn mul_vec2(self, rhs: Vec2) -> Vec2 {
        let (x, y) = (f64::from(rhs.x), f64::from(rhs.y));
        Vec2::new(
            (self.xx * x + self.xy * y) as f32,
            (self.xy * x + self.yy * y) as f32,
        )
    }

    /// Tests PSD and conditioning after diagonal equilibration. The cross
    /// term has f32 reconstruction error proportional to the original trace,
    /// even when one diagonal is tiny. A rank-one block is inverted only
    /// on its movable direction, recovered from its dominant column.
    fn pseudoinverse(self, cross_error: f64) -> Self {
        let Self { xx, xy, yy } = self;
        let product = xx * yy;
        let cross_bound = abs_f64(xy) + cross_error;
        if product - cross_bound * cross_bound > product * (16.0 * f64::from(f32::EPSILON)) {
            let determinant = product - xy * xy;
            return Self {
                xx: yy / determinant,
                xy: -xy / determinant,
                yy: xx / determinant,
            };
        }
        let trace = xx + yy;
        if trace == 0.0 {
            return Self::default();
        }
        let (x, y) = if xx >= yy { (xx, xy) } else { (xy, yy) };
        let scale = 1.0 / (trace * (x * x + y * y));
        Self {
            xx: x * x * scale,
            xy: x * y * scale,
            yy: y * y * scale,
        }
    }
}

fn circle(impulse: Vec2, limit: f64) -> Vec2 {
    let x = f64::from(impulse.x);
    let y = f64::from(impulse.y);
    if x * x + y * y <= limit * limit {
        return impulse;
    }
    let scale = max_f32(abs_f32(impulse.x), abs_f32(impulse.y));
    let scaled = Vec2::new(impulse.x / scale, impulse.y / scale);
    // Leave enough room for rounding both projected components to f32.
    let radius = (limit / f64::from(scaled.length())) * (1.0 - 4.0 * f64::from(f32::EPSILON));
    Vec2::new(
        flush_subnormal_f32((f64::from(scaled.x) * radius) as f32),
        flush_subnormal_f32((f64::from(scaled.y) * radius) as f32),
    )
}

fn brush_impulse(
    zero_slip: f64,
    slope: f64,
    speed: f32,
    peak: f32,
    demand: impl Fn(f64) -> f32,
) -> f32 {
    // Bracket by peak grip and the zero-slip impulse. The descending branch
    // can exceed the initial demand, so only the sign comes from free slip.
    let free = f64::from(demand(0.0));
    let sign = if free < 0.0 { -1.0 } else { 1.0 };
    let mut low = 0.0;
    let mut high = max_f64(0.0, min_f64(f64::from(peak), sign * zero_slip));
    let tol_v = f64::from(speed) * 1.0e-7;
    if (high - low) * slope <= tol_v && high - low <= high * 1.0e-7 {
        return sign as f32 * narrow_down_f32(low);
    }
    let mut w_lo = -sign * free;
    let mut w_hi = high - sign * f64::from(demand(sign * high));
    let mut last_side: i8 = 0;
    // Safeguarded Illinois (Regula-Falsi) with periodic bisection converges in ~4-6
    // evaluations on smooth tire curves and falls back to pure bisection after 24 steps
    // to guarantee full 52-bit worst-case bracket convergence.
    for iter in 0..76 {
        let span = high - low;
        let tol_rel = high * 1.0e-7;
        if span * slope <= tol_v && span <= tol_rel {
            break;
        }
        let mut mid = 0.5 * (low + high);
        let mut used_secant = false;
        if iter < 24 && (iter & 3) != 3 && w_lo <= 0.0 && w_hi >= 0.0 {
            let denom = w_hi - w_lo;
            if denom > 0.0 && denom.is_finite() {
                let frac = -w_lo / denom;
                if frac.is_finite() {
                    let tol = if slope > 0.0 {
                        min_f64(tol_rel, tol_v / slope)
                    } else {
                        tol_rel
                    };
                    let min_step = min_f64(0.05 * span, max_f64(0.5 * tol, 1.0e-12 * span));
                    let candidate = low + span * frac;
                    let clamped = min_f64(max_f64(candidate, low + min_step), high - min_step);
                    if clamped > low && clamped < high {
                        mid = clamped;
                        used_secant = true;
                    }
                }
            }
        }
        if !(mid > low && mid < high) {
            break;
        }
        let rhs = sign * f64::from(demand(sign * mid));
        let g = mid - rhs;
        if g == 0.0 {
            low = mid;
            break;
        }
        if mid <= rhs {
            low = mid;
            w_lo = g;
            if used_secant && last_side == -1 {
                w_hi *= 0.5;
            }
            last_side = if used_secant { -1 } else { 0 };
        } else {
            high = mid;
            w_hi = g;
            if used_secant && last_side == 1 {
                w_lo *= 0.5;
            }
            last_side = if used_secant { 1 } else { 0 };
        }
    }
    // Keep the narrowed impulse on the zero side of the root as well.
    sign as f32 * narrow_down_f32(low)
}

pub(crate) fn steer(desc: WheelDesc3d, settings: SteeringSettings, steer_input: f32) -> f32 {
    if !desc.steer {
        return 0.0;
    }
    match settings {
        SteeringSettings::Direct { max_angle } => steer_input * max_angle,
        SteeringSettings::Ackermann {
            max_angle,
            wheelbase,
        } => {
            let (sin, cos) = sin_cos(steer_input * max_angle);
            atan2(wheelbase * sin, wheelbase * cos - desc.mount.x * sin)
        }
    }
}

fn axle_orientation() -> Quat {
    Quat::from_axis_angle(-Vec3::Z, core::f32::consts::FRAC_PI_2)
}

pub(crate) fn mesh_pose<P: WorldPos3>(
    chassis: BodyPose3d<P>,
    desc: WheelDesc3d,
    wheel: &WheelState3d<P>,
) -> Result<BodyPose3d<P>> {
    let center = desc.mount + desc.suspension_direction * wheel.suspension_length;
    let p = chassis.p.add_f32(chassis.q.rotate(center));
    let steer = Quat::from_axis_angle(desc.steering_axis, wheel.steer_angle) * desc.orientation;
    let spin = Quat::from_axis_angle(Vec3::X, wheel.spin_angle);
    let q = (chassis.q * steer * spin * axle_orientation())
        .normalize()
        .canonical_hemisphere();
    finite(p.to_dvec3().is_finite() && q.is_finite())?;
    Ok(BodyPose3d::new(p, q))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SlipCurve;
    use core::cell::Cell;

    fn reference_bisection(
        zero_slip: f64,
        slope: f64,
        speed: f32,
        peak: f32,
        demand: impl Fn(f64) -> f32,
    ) -> f32 {
        let free = f64::from(demand(0.0));
        let sign = if free < 0.0 { -1.0 } else { 1.0 };
        let mut low = 0.0;
        let mut high = max_f64(0.0, min_f64(f64::from(peak), sign * zero_slip));
        for _ in 0..52 {
            if (high - low) * slope <= f64::from(speed) * 1.0e-7 && high - low <= high * 1.0e-7 {
                break;
            }
            let mid = 0.5 * (low + high);
            if mid <= sign * f64::from(demand(sign * mid)) {
                low = mid;
            } else {
                high = mid;
            }
        }
        sign as f32 * narrow_down_f32(low)
    }

    #[test]
    fn illinois_brush_impulse_matches_bisection_with_fewer_evaluations() {
        let curves = [
            SlipCurve {
                peak: 1.0,
                peak_slip: 0.12,
                sliding: 0.72,
                slide_slip: 0.45,
            },
            SlipCurve {
                peak: 1.0,
                peak_slip: 0.10,
                sliding: 1.0,
                slide_slip: 0.50,
            },
        ];
        let mut illinois_evals = 0u32;
        let mut bisection_evals = 0u32;
        let mut cases = 0u32;
        for curve in curves {
            for &lat_speed in &[-18.0f64, -4.5, -0.4, 0.0, 0.35, 3.2, 14.0] {
                for &peak in &[0.0f32, 25.0, 220.0, 1800.0] {
                    let ref_speed = 8.0f32;
                    let lateral = 0.008f64;
                    let zero_slip = -lat_speed / lateral;
                    let eval = |j: f64| {
                        let speed = (lat_speed + lateral * j) as f32;
                        if speed == 0.0 {
                            0.0
                        } else {
                            peak * response(curve, 12.0, -atan2(speed, ref_speed))
                        }
                    };
                    let c_fast = Cell::new(0u32);
                    let fast = brush_impulse(zero_slip, lateral, ref_speed, peak, |j| {
                        c_fast.set(c_fast.get() + 1);
                        eval(j)
                    });
                    let c_ref = Cell::new(0u32);
                    let exact = reference_bisection(zero_slip, lateral, ref_speed, peak, |j| {
                        c_ref.set(c_ref.get() + 1);
                        eval(j)
                    });
                    let tol = max_f32(1.0e-5, abs_f32(exact) * 2.0e-6);
                    assert!(
                        abs_f32(fast - exact) <= tol,
                        "mismatch for speed={lat_speed} peak={peak} sliding={}: fast={fast} exact={exact}",
                        curve.sliding
                    );
                    if peak > 0.0 && lat_speed != 0.0 {
                        illinois_evals += c_fast.get();
                        bisection_evals += c_ref.get();
                        cases += 1;
                    }
                }
            }
        }
        // Illinois should cut evaluations by > 60% compared to pure bisection.
        assert!(
            illinois_evals * 3 < bisection_evals,
            "expected large reduction over {cases} cases: illinois={illinois_evals}, bisection={bisection_evals}"
        );
    }
}
