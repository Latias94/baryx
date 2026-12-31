mod solver;
pub(crate) use solver::{Patch, budget, project_tire, rolling_blend};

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
    FrictionCombiner, Result, SteeringSettings, WheelDesc3d, WheelProbeMode, WheelState3d,
    WheelSurfaceContact,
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
    pub filter: QueryFilter3d<'a>,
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
    // The primary contact has unit weight. Only multi-ray probes add contributors.
    contributors: [Option<Contributor>; 4],
}

#[derive(Clone, Copy)]
struct Contributor {
    shape: ShapeId,
    subshape: u32,
    weight: f32,
}

#[derive(Clone, Copy)]
struct ProbeRay<P> {
    t: f64,
    target: QueryTarget3d,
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
        target: QueryTarget3d::RigidBody(h.body_id),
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
    // Keep the world origin in P. Both the link transform and the ray passed
    // to geometry are local to this origin, including in double-precision worlds.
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
            if let Some(old) = best
                && (old.t, old.target, old.shape_id, old.subshape_id)
                    <= (t, target, sid, h.subshape_id)
            {
                return;
            }
            let Some(body_id) = world.shape_owner(sid) else {
                return;
            };
            let sample = ProbeRay {
                t,
                target,
                body_id,
                shape_id: sid,
                subshape_id: h.subshape_id,
                point: P::from_dvec3(origin + dir.to_dvec3() * t),
                normal: h.normal,
            };
            if accept(&sample) {
                best = Some(sample);
            }
        },
    )?;
    Ok(best)
}

#[derive(Clone, Copy)]
struct ProbeHit<P> {
    ray: ProbeRay<P>,
    travel: f64,
    index: u8,
}

impl<P> ProbeHit<P> {
    fn contact(self) -> Hit<P> {
        Hit {
            shape_id: self.ray.shape_id,
            subshape_id: self.ray.subshape_id,
            point: self.ray.point,
            normal: self.ray.normal,
            body: self.ray.body_id,
            length: self.travel as f32,
            contributors: [None; 4],
        }
    }
}

fn merge_patch<P: WorldPos3>(
    mut hits: [Option<ProbeHit<P>>; 5],
    wheel: WheelDesc3d,
) -> Option<Hit<P>> {
    hits.sort_unstable_by(|a, b| match (a, b) {
        (Some(a), Some(b)) => a.travel.total_cmp(&b.travel).then_with(|| {
            let key = |h: &ProbeHit<P>| (h.ray.target, h.ray.shape_id, h.ray.subshape_id, h.index);
            key(a).cmp(&key(b))
        }),
        _ => b.is_some().cmp(&a.is_some()),
    });
    let first = hits[0]?;
    let mut contact = first.contact();
    let mut offset = Vec3::ZERO;
    let mut sum = 1.;
    // Fade out over 10% of the tire radius. Compare every sample to the
    // first support so a chain of small steps cannot bridge a large drop.
    let depth = f64::from(wheel.radius) * 0.1;
    for (slot, sample) in contact
        .contributors
        .iter_mut()
        .zip(hits[1..].iter().flatten())
    {
        let ray = sample.ray;
        let gap = sample.travel - first.travel;
        if ray.target != first.ray.target
            || ray.normal.dot(first.ray.normal) < 0.95
            || gap >= depth
            || sample.travel > f64::from(wheel.suspension.max_length)
        {
            continue;
        }
        let weight = (1. - gap / depth) as f32;
        offset += ray.point.sub_to_f32(first.ray.point) * weight;
        contact.normal += ray.normal * weight;
        sum += weight;
        *slot = Some(Contributor {
            shape: ray.shape_id,
            subshape: ray.subshape_id,
            weight,
        });
    }
    contact.point = first.ray.point.add_f32(offset * (1. / sum));
    Some(contact)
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
            _ if wheel.probe == WheelProbeMode::CylinderCast => {
                let bevel = wheel.shoulder_radius;
                let dot = axle.dot(n);
                let radial = (n - axle * dot).normalize_or_zero();
                if abs_f32(dot) * wheel.width <= TREAD_PLANE_TOLERANCE {
                    // The median witness retains the full geometric support height.
                    return n * cylinder_support(wheel, axle, n);
                }
                let cap = if dot > 0. {
                    0.5 * wheel.width - bevel
                } else {
                    bevel - 0.5 * wheel.width
                };
                radial * (wheel.radius - bevel) + axle * cap + n * bevel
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
                if wheel.probe != WheelProbeMode::CylinderCast {
                    return Ok(None);
                };
                let axle = mount.q.rotate(Vec3::X);
                let Some(ray) = probe_ray(
                    query,
                    mount.p.to_dvec3(),
                    -up,
                    f64::from(droop + wheel.radius * 2.),
                    filter,
                    |r| r.t > 0. && support_normal(r.normal) && abs_f32(axle.dot(r.normal)) <= 1e-4,
                )?
                else {
                    return Ok(None);
                };
                let n = ray.normal;
                let reach = if wheel.shoulder_radius == 0. {
                    wheel.radius
                } else {
                    cylinder_support(wheel, axle, n)
                };
                let length = ray.t as f32 - reach / up.dot(n);
                if length > droop {
                    return Ok(None);
                }
                let center = mount.p.to_dvec3().offset(-up * length);
                let Some(surface) = probe_ray(
                    query,
                    center,
                    -n,
                    f64::from(reach + TREAD_PLANE_TOLERANCE),
                    filter,
                    |h| {
                        h.shape_id == ray.shape_id
                            && h.normal.dot(n) >= 0.99999
                            && abs_f64(h.t - f64::from(reach)) <= f64::from(TREAD_PLANE_TOLERANCE)
                    },
                )?
                else {
                    return Ok(None);
                };
                return Ok(Some(Hit {
                    contributors: [None; 4],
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
                _ if wheel.probe == WheelProbeMode::CylinderCast => {
                    cylinder_support(wheel, mount.q.rotate(Vec3::X), normal)
                }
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
            let (point, subshape_id) = if wheel.probe == WheelProbeMode::CylinderCast
                && normal.dot(hit.surface_normal) >= 0.99999
                && abs_f32(mount.q.rotate(Vec3::X).dot(normal)) * wheel.width
                    <= TREAD_PLANE_TOLERANCE
            {
                let center_offset = -up * length;
                let distance = (center_from_surface + center_offset).dot(normal);
                let center = mount.p.add_f32(center_offset - normal * distance);
                // The median plane point is a valid witness only if the
                // same support actually passes through that part of the tread.
                // Local support math is f32 in either world. Only single-precision
                // positions need the wider allowance for rounding a distant point.
                let tolerance = if P::IS_F64 {
                    let scale = max_f32(wheel.radius, max_f32(wheel.width, droop));
                    clamp_f32(32.0 * f32::EPSILON * scale, 1.0e-5, 5.0e-4)
                } else {
                    baryx_foundation::math::min_f32(
                        max_f32(
                            TREAD_PLANE_TOLERANCE,
                            center.sub_to_f32(P::default()).length() * f32::EPSILON * 2.,
                        ),
                        0.02,
                    )
                };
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
                contributors: [None; 4],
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
            let origin = mount.p.to_dvec3().offset(up * wheel.probe_clearance);
            let max_t = droop + wheel.radius + wheel.probe_clearance;
            let cast = |start, reach: f64, index| -> Result<Option<ProbeHit<P>>> {
                let Some(mut ray) =
                    probe_ray(query, start, -up, f64::from(max_t), filter, |hit| {
                        support_normal(
                            interior_boundary(query, hit).map_or(hit.normal, |p| p.normal),
                        )
                    })?
                else {
                    return Ok(None);
                };
                if let Some(p) = interior_boundary(query, &ray) {
                    ray.point = ray.point.add_f32(p.point);
                    ray.normal = p.normal;
                    ray.t = -f64::from(p.distance) / f64::from(p.normal.dot(up));
                }
                let travel = ray.t - reach - f64::from(wheel.probe_clearance);
                Ok(Some(ProbeHit { ray, travel, index }))
            };
            let radius = f64::from(wheel.radius);
            let center = cast(origin, radius, 0)?;
            if wheel.probe == WheelProbeMode::Raycast {
                return Ok(center.map(ProbeHit::contact));
            }
            let axle = mount.q.rotate(Vec3::X);
            let side = axle * (0.4 * max_zero_f32(wheel.width));
            let dx = 0.35 * wheel.radius;
            // Construct forward orthogonal to suspension `up` and wheel `axle` so axial
            // wheel rotation in `mount.q` never tilts the front/rear patch rays.
            let ortho = axle.cross(up);
            let fore_axis = if ortho.length_squared() > 1e-8 {
                ortho.normalize_or_zero()
            } else {
                let z = mount.q.rotate(Vec3::Z);
                let proj = z - up * z.dot(up);
                if proj.length_squared() > 1e-8 {
                    proj.normalize_or_zero()
                } else {
                    z
                }
            };
            let fore = fore_axis * dx;
            // Subtract the arc height from the effective reach. Only the first
            // touch sets travel, so the shorter end rays cannot preload a flat road.
            let reach =
                baryx_foundation::math::sqrt_f64(radius * radius - f64::from(dx) * f64::from(dx));
            let hits: [Option<ProbeHit<P>>; 5] = [
                center,
                cast(origin.offset(-side), radius, 1)?,
                cast(origin.offset(side), radius, 2)?,
                cast(origin.offset(fore), reach, 3)?,
                cast(origin.offset(-fore), reach, 4)?,
            ];
            Ok(merge_patch(hits, wheel))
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
        let steered = if desc.probe != WheelProbeMode::Raycast {
            steering_orientation(pose.q, desc, wheel.steer_angle)
        } else {
            pose.q
        };
        let mount = BodyPose3d::new(pose.p.add_f32(pose.q.rotate(desc.mount)), steered);
        let predicted = if context.predict
            && desc.probe != WheelProbeMode::MultiRayPatch
            && let (Some(body), Some(shape_id)) = (old.contact_body, old.shape_id)
            && world.shape_owner(shape_id) == Some(body)
            && world.body_type(body) == Some(BodyType::Static)
            && world.is_body_enabled(body) == Some(true)
            && world.shape(shape_id).is_some_and(|s| !s.is_sensor)
            && !context.filter.excluded_bodies.contains(&body)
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
                    contributors: [None; 4],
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
        let primary = Contributor {
            shape: hit.shape_id,
            subshape: hit.subshape_id,
            weight: 1.,
        };
        let mut response = friction(context, desc, hit.body, primary, material, surface, &c)?;
        if desc.probe == WheelProbeMode::MultiRayPatch {
            let mut totals = response.map(f64::from);
            let mut weight = 1.;
            for sample in hit.contributors.into_iter().flatten() {
                let material = world
                    .shape_sub_material_id(sample.shape, sample.subshape)
                    .ok_or(baryx_3d::PhysicsError::InvalidHandle)?;
                let surface = context
                    .surfaces
                    .map(|s| s.lookup(u32::from(material)))
                    .unwrap_or_default();
                let values = friction(context, desc, hit.body, sample, material, surface, &c)?;
                let w = f64::from(sample.weight);
                for (sum, value) in totals.iter_mut().zip(values) {
                    *sum += f64::from(value) * w;
                }
                weight += w;
            }
            response = totals.map(|v| (v / weight) as f32);
        }
        let [wheel_friction, longitudinal, lateral] = response;
        wheel.grounded = true;
        wheel.contact_body = Some(hit.body);

        wheel.shape_id = Some(hit.shape_id);
        wheel.subshape_id = hit.subshape_id;
        wheel.friction = wheel_friction;
        wheel.material_id = id;
        wheel.effect_id = surface.effect_id;
        wheel.grip = [longitudinal, lateral];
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

// Combine each surface before averaging. A nonlinear friction combiner or
// anisotropic material cannot be applied to an averaged road coefficient.
fn friction<P: WorldPos3>(
    context: &ProbeContext<'_, P>,
    desc: WheelDesc3d,
    body: BodyId,
    sample: Contributor,
    material: u16,
    surface: crate::VehicleSurface3d,
    c: &Corner,
) -> Result<[f32; 3]> {
    let world = context.world;
    let suspension = desc.suspension;
    let load = c.load;
    let road_friction = if let Some(m) = world.material(material) {
        m.friction
    } else {
        world
            .shape(sample.shape)
            .or_else(|| world.articulation_shape(sample.shape).map(|(_, desc)| desc))
            .ok_or(baryx_3d::PhysicsError::InvalidHandle)?
            .friction
    };
    let (wheel_friction, grip) = if let Some(combiner) = context.friction_combiner {
        let contact = WheelSurfaceContact {
            wheel_index: context.wheel_index,
            tire_longitudinal_friction: desc.tire.friction * desc.tire.longitudinal.peak,
            tire_lateral_friction: desc.tire.friction * desc.tire.lateral.peak,
            ground_friction: road_friction,
            ground_body: body,
            ground_shape: sample.shape,
            ground_material_id: material,
            subshape_id: sample.subshape,
        };
        let (comb_long, comb_lat) = combiner.combine(&contact);
        finite(comb_long.is_finite() && comb_lat.is_finite())?;
        require(comb_long >= 0.0 && comb_lat >= 0.0)?;
        let avg = flush_subnormal_f32((0.5 * (f64::from(comb_long) + f64::from(comb_lat))) as f32);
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
                && ((f64::from(max_mu) * (load_scale * f64::from(context.dt))) as f32).is_finite(),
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
    Ok([
        wheel_friction,
        grip[0] * surface.longitudinal_grip,
        grip[1] * surface.lateral_grip,
    ])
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
mod multi_ray_patch_tests {
    use super::*;
    use baryx_3d::{BodyDesc3d, Box3d, Shape3d, ShapeDesc3d, World3d};

    #[test]
    fn multi_ray_patch_flat_road_travel_is_invariant_to_axial_wheel_orientation() {
        let mut world = World3d::new();
        let floor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        world
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(20.0, 0.5, 20.0)).unwrap(),
                )),
            )
            .unwrap();
        let chassis = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.7, 0.0)))
            .unwrap();
        world
            .attach_shape(
                chassis,
                ShapeDesc3d::new(Shape3d::Box(
                    Box3d::try_new(Vec3::new(0.5, 0.2, 1.0)).unwrap(),
                )),
            )
            .unwrap();
        world.sync_queries().unwrap();
        let pose = BodyPose3d::new(Vec3::new(0.0, 0.7, 0.0), Quat::IDENTITY);
        let filter = QueryFilter3d {
            excluded_bodies: &[chassis],
            ..Default::default()
        };
        let ctx = ProbeContext {
            world: &world,
            chassis,
            pose,
            dt: 1.0 / 60.0,
            filter,
            vertical: Vec3::Y,
            min_dot: 0.2,
            com: Vec3::new(0.0, 0.7, 0.0),
            predict: false,
            has_gravity_override: false,
            grip: [1.0, 1.0],
            wheel_index: 0,
            chassis_mobility: Mobility {
                linear: Vec3::ONE,
                angular: baryx_foundation::math::SymMat3::from_diagonal(Vec3::ONE),
            },
            rubble_mass_ratio_threshold: 0.0,
            surfaces: None,
            friction_combiner: None,
        };
        let wheel_state = WheelState3d::<Vec3>::default();
        let mut scratch = ShapeCastScratch3d::default();
        let base_desc = WheelDesc3d {
            probe: WheelProbeMode::MultiRayPatch,
            radius: 0.35,
            mount: Vec3::ZERO,
            ..WheelDesc3d::new(Vec3::ZERO)
        };
        let tilted_desc = WheelDesc3d {
            orientation: Quat::from_axis_angle(Vec3::X, core::f32::consts::FRAC_PI_6),
            ..base_desc
        };
        let probe = Probe { shape: None };
        let h0 = probe
            .locate(&ctx, base_desc, &wheel_state, &mut scratch)
            .unwrap()
            .expect("flat ground hit");
        let h1 = probe
            .locate(&ctx, tilted_desc, &wheel_state, &mut scratch)
            .unwrap()
            .expect("flat ground hit with 30 deg axial orientation");
        assert!(
            abs_f32(h0.length - 0.35) < 1e-4,
            "expected 0.35 m travel, got {}",
            h0.length
        );
        assert!(
            abs_f32(h0.length - h1.length) < 1e-5,
            "axial spin in orientation shifted MultiRayPatch travel: {} vs {}",
            h0.length,
            h1.length
        );
    }
}
