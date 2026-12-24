use baryx_3d::{
    BodyId, BodyPose3d, BodyType, Quat, QueryFilter3d, Shape3d, ShapeCastScratch3d,
    ShapeCastStatus, Transform3, Vec3, World3dCore, WorldPos3, WorldRayHit3d,
    geom::{PointProjection3d, project_point_3d},
};
use baryx_foundation::math::{
    Vec2, abs_f32, abs_f64, atan2, clamp_f32, clamp_f64, flush_subnormal_f32, max_f32, max_f64,
    max_zero_f32, min_f64, narrow_down_f32, sin_cos,
};

use crate::{
    Result, SteeringSettings, WheelDesc3d, WheelState3d, desc::SpringRates, drivetrain::WheelSpin,
    finite, require,
};

// A near-vertical witness is a curb face rather than a support. Rounded edge
// witnesses with an upward component can still lift the wheel over the curb.
const MIN_SUPPORT_DOT: f32 = 0.15;
const TREAD_PLANE_TOLERANCE: f32 = 1.0e-3;

pub(crate) struct Probe {
    shape: Option<Shape3d>,
    rates: SpringRates,
    spin_inverse: f64,
}

pub(crate) struct ProbeContext<'a, P: WorldPos3> {
    pub world: &'a World3dCore<P>,
    pub chassis: BodyId,
    pub pose: BodyPose3d<P>,
    pub dt: f32,
    pub filter: QueryFilter3d,
}

#[derive(Clone, Copy)]
struct Hit<P> {
    point: P,
    normal: Vec3,
    body: BodyId,
    length: f32,
}

impl Probe {
    pub fn new(wheel: WheelDesc3d, spin_inertia: f32) -> Result<Self> {
        Ok(Self {
            shape: wheel.shape()?,
            rates: wheel.suspension.spring.rates()?,
            spin_inverse: f64::from(wheel.radius) * f64::from(wheel.radius)
                / f64::from(spin_inertia),
        })
    }

    fn sweep<P: WorldPos3>(
        &self,
        query: &World3dCore<P>,
        mount: BodyPose3d<P>,
        up: Vec3,
        wheel: WheelDesc3d,
        filter: QueryFilter3d,
        scratch: &mut ShapeCastScratch3d,
    ) -> Result<Option<Hit<P>>> {
        let droop = wheel.suspension.max_length;
        if let Some(shape) = &self.shape {
            let pose = BodyPose3d::new(mount.p, mount.q * axle_orientation());
            let Some(hit) = query.cast_shape_with_scratch(
                shape,
                pose,
                -up * droop,
                filter,
                scratch,
                |hit| {
                    matches!(
                        hit.status,
                        ShapeCastStatus::Hit | ShapeCastStatus::InitialOverlap
                    ) && hit.contact_normal.dot(up) >= MIN_SUPPORT_DOT
                },
            )?
            else {
                return Ok(None);
            };
            // Strip the conservative cast tolerance from the travel.
            // A convex sweep reports contact as soon as its separation
            // is within the manifold margin, not at geometric touch.
            let normal = hit.contact_normal.normalize_or_zero();
            let alignment = normal.dot(up);
            let center_from_surface = mount.p.sub_to_f32(hit.witness_target);
            let support = match shape {
                Shape3d::Sphere(sphere) => sphere.radius,
                Shape3d::Cylinder(cylinder) => {
                    let axle = mount.q.rotate(Vec3::X);
                    cylinder.radius * axle.cross(normal).length()
                        + cylinder.half_height * abs_f32(axle.dot(normal))
                }
                _ => 0.0,
            };
            let length = (center_from_surface.dot(normal) - support) / alignment;
            // Coalesce nearly planar treads to their median patch.
            // A convex cylinder witness flips between cap edges at
            // zero camber. Treating that discontinuity as a point
            // force instead of a distributed patch excites body roll.
            let point = if matches!(shape, Shape3d::Cylinder(_))
                && normal.dot(hit.surface_normal) >= 0.99999
                && alignment >= 0.995
            {
                let center_offset = -up * length;
                let distance = (center_from_surface + center_offset).dot(normal);
                let center = mount.p.add_f32(center_offset - normal * distance);
                // The median plane point is a valid witness only if the
                // same support actually passes through that part of the tread.
                let origin = center.to_dvec3().offset(normal * TREAD_PLANE_TOLERANCE);
                query
                    .cast_ray_f64_with_collector(
                        origin,
                        -normal,
                        f64::from(2.0 * TREAD_PLANE_TOLERANCE),
                        filter,
                        |surface| {
                            surface.shape_id == hit.shape
                                && surface.t > 0.0
                                && surface.normal.dot(normal) >= 0.99999
                        },
                    )?
                    .map_or(hit.witness_target, |surface| surface.point)
            } else {
                hit.witness_target
            };
            Ok(Some(Hit {
                point,
                normal,
                body: hit.body,
                length,
            }))
        } else {
            let max_t = droop + wheel.radius;
            let hit = query.cast_ray_f64_with_collector(
                mount.p.to_dvec3(),
                -up,
                f64::from(max_t),
                filter,
                |hit| {
                    interior_boundary(query, hit)
                        .map_or(hit.normal, |p| p.normal)
                        .dot(up)
                        >= MIN_SUPPORT_DOT
                },
            )?;
            Ok(hit.map(|hit| {
                let (point, normal, t) =
                    interior_boundary(query, &hit).map_or((hit.point, hit.normal, hit.t), |p| {
                        (
                            hit.point.add_f32(p.point),
                            p.normal,
                            -f64::from(p.distance) / f64::from(p.normal.dot(up)),
                        )
                    });
                Hit {
                    point,
                    normal,
                    body: hit.body_id,
                    length: (t - f64::from(wheel.radius)) as f32,
                }
            }))
        }
    }

    pub fn sample<P: WorldPos3>(
        &self,
        context: &ProbeContext<'_, P>,
        desc: WheelDesc3d,
        wheel: &mut WheelState3d<P>,
        scratch: &mut ShapeCastScratch3d,
    ) -> Result<Option<Patch<P>>> {
        let ProbeContext {
            world,
            chassis,
            pose,
            dt,
            filter,
        } = *context;
        let suspension = desc.suspension;
        *wheel = WheelState3d {
            suspension_length: suspension.max_length,
            angular_velocity: wheel.angular_velocity,
            spin_angle: wheel.spin_angle,
            steer_angle: wheel.steer_angle,
            ..WheelState3d::default()
        };
        let up = pose.q.rotate(Vec3::Y);
        let steered = pose.q * Quat::from_axis_angle(Vec3::Y, wheel.steer_angle);
        let mount = BodyPose3d::new(pose.p.add_f32(pose.q.rotate(desc.mount)), steered);
        let Some(hit) = self.sweep(world, mount, up, desc, filter, scratch)? else {
            return Ok(None);
        };
        let normal = hit.normal.normalize_or_zero();
        let right = steered.rotate(Vec3::X);
        let forward = right.cross(normal).normalize_or_zero();
        let right = normal.cross(forward).normalize_or_zero();
        let alignment = normal.dot(up);
        require(alignment > 0.0 && forward != Vec3::ZERO && right != Vec3::ZERO)?;

        let compression = suspension.rest_length - hit.length;
        let bump_travel = suspension.min_length - hit.length;
        let bump_rate = 1.0 / suspension.bump_stop_compliance;
        let load = suspension.preload + self.rates.stiffness * compression;
        finite(
            (load + bump_rate * max_zero_f32(bump_travel)).is_finite() && compression.is_finite(),
        )?;
        wheel.grounded = true;
        wheel.contact_body = Some(hit.body);
        wheel.contact_point = hit.point;
        wheel.contact_normal = normal;
        wheel.suspension_length =
            clamp_f32(hit.length, suspension.min_length, suspension.max_length);
        wheel.compression = max_zero_f32(compression);

        let inverse = |direction| -> Result<(f32, f32)> {
            let car = world.try_inverse_mass_at_point(chassis, hit.point, direction)?;
            let ground = world.try_inverse_mass_at_point(hit.body, hit.point, direction)?;
            let total = max_zero_f32(car) + max_zero_f32(ground);
            finite(total.is_finite())?;
            Ok((total, ground))
        };
        let (normal_inverse, ground_n) = inverse(normal)?;
        let (long_inverse, ground_x) = inverse(forward)?;
        let (lat_inverse, ground_y) = inverse(right)?;
        let xx = f64::from(long_inverse);
        let yy = f64::from(lat_inverse);
        let (xy, cross_error) = if xx > 0.0 && yy > 0.0 {
            let (diagonal, _) = inverse(forward + right)?;
            (
                f64::from(diagonal) - 0.5 * (xx + yy),
                (xx + yy) * 4.0 * f64::from(f32::EPSILON),
            )
        } else {
            (0.0, 0.0)
        };
        let tangents = TangentMass { xx, xy, yy };
        let rolling_tangents = TangentMass {
            xx: tangents.xx + self.spin_inverse,
            ..tangents
        };
        let velocity = relative(world, chassis, hit.body, hit.point, dt)?;
        let speed = max_f32(
            abs_f32(velocity.dot(forward)),
            abs_f32(wheel.angular_velocity * desc.radius),
        );
        let lateral_speed = abs_f32(velocity.dot(right));
        finite(speed.is_finite() && lateral_speed.is_finite())?;
        let roll = max_f32(speed, lateral_speed);
        let blend = clamp_f32(roll / desc.tire.static_speed - 1.0, 0.0, 1.0);
        Ok(Some(Patch {
            body: hit.body,
            point: hit.point,
            dynamic_ground: world.body_type(hit.body) == Some(BodyType::Dynamic)
                && (ground_n > 0.0 || ground_x > 0.0 || ground_y > 0.0),
            normal,
            forward,
            right,
            alignment,
            rates: self.rates,
            bump_travel,
            bump_rate,
            compression,
            load,
            normal_inverse,
            tangents,
            static_inverse: tangents.pseudoinverse(cross_error),
            rolling_inverse: rolling_tangents.pseudoinverse(cross_error),
            brush_blend: blend * blend * (3.0 - 2.0 * blend),
            reference_speed: max_f32(speed, desc.tire.static_speed),
            normal_impulse: 0.0,
            tire_impulse: Vec2::ZERO,
        }))
    }
}

// The host can return a synthetic upward ray normal when the hardpoint is
// inside a solid. Use the actual penetration direction for that same shape.
fn interior_boundary<P: WorldPos3>(
    world: &World3dCore<P>,
    hit: &WorldRayHit3d<P>,
) -> Option<PointProjection3d> {
    if hit.t != 0.0 {
        return None;
    }
    let shape = world.shape(hit.shape_id)?;
    if shape.shape.is_concave() {
        return None;
    }
    let pose = world.body_transform(hit.body_id)?;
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

fn relative<P: WorldPos3>(
    world: &World3dCore<P>,
    chassis: BodyId,
    ground: BodyId,
    point: P,
    dt: f32,
) -> Result<Vec3> {
    let v = world.try_free_velocity_at_point(chassis, point, dt)?
        - world.try_free_velocity_at_point(ground, point, dt)?;
    finite(v.is_finite())?;
    Ok(v)
}

pub(crate) struct Patch<P> {
    pub body: BodyId,
    pub point: P,
    pub dynamic_ground: bool,
    normal: Vec3,
    forward: Vec3,
    right: Vec3,
    alignment: f32,
    rates: SpringRates,
    bump_travel: f32,
    bump_rate: f32,
    pub compression: f32,
    pub load: f32,
    normal_inverse: f32,
    tangents: TangentMass,
    static_inverse: TangentMass,
    rolling_inverse: TangentMass,
    brush_blend: f32,
    reference_speed: f32,
    normal_impulse: f32,
    tire_impulse: Vec2,
}

impl<P: WorldPos3> Patch<P> {
    pub fn supporting(&self) -> bool {
        self.normal_impulse > 0.0
    }

    pub fn available_load(&self) -> f32 {
        max_zero_f32(self.load + self.bump_rate * max_zero_f32(self.bump_travel))
    }

    // The host submits the converged load as a force across all substeps.
    // Apply only each row's delta in the trial, with the same damping history.
    fn trial_load(
        &self,
        world: &mut World3dCore<P>,
        chassis: BodyId,
        delta: Vec3,
        dt: f32,
    ) -> Result {
        if delta != Vec3::ZERO {
            let force = delta * (1. / dt);
            world.apply_force_at_point(chassis, force, self.point)?;
            if self.dynamic_ground {
                world.apply_force_at_point(self.body, -force, self.point)?;
            }
        }
        Ok(())
    }

    pub fn solve_suspension(
        &mut self,
        world: &mut World3dCore<P>,
        chassis: BodyId,
        dt: f32,
        push_limit: f32,
    ) -> Result {
        let speed = relative(world, chassis, self.body, self.point, dt)?.dot(self.normal);
        let old = self.normal_impulse;
        let damper = if speed < 0.0 {
            self.rates.bump
        } else {
            self.rates.rebound
        };
        // Backward Euler for the spring and damper at the end-of-tick speed.
        // d(length)/dt = relative normal speed / alignment, and virtual work
        // maps the axial force back to the normal with the same factor.
        let h = f64::from(dt);
        let alignment = f64::from(self.alignment);
        let inverse = f64::from(self.normal_inverse);
        let free_speed = f64::from(speed) - f64::from(old) * inverse;
        let cap = if inverse > 0.0 {
            max_f64(0.0, (f64::from(push_limit) - free_speed) / inverse)
        } else {
            f64::INFINITY
        };
        let solve = |load: f64, stiffness: f64| {
            let compliance = (f64::from(damper) + stiffness * h) * h / (alignment * alignment);
            let target = load * h / alignment;
            clamp_f64(
                (target - compliance * free_speed) / (1.0 + compliance * inverse),
                0.0,
                cap,
            )
        };
        let bump_travel = f64::from(self.bump_travel);
        let end_bump = |impulse| bump_travel - (free_speed + impulse * inverse) * h / alignment;
        let load = f64::from(self.load);
        let stiffness = f64::from(self.rates.stiffness);
        let normal = solve(load, stiffness);
        let next = if end_bump(normal) > 0.0 {
            let bump_rate = f64::from(self.bump_rate);
            let stopped = solve(load + bump_rate * bump_travel, stiffness + bump_rate);
            if end_bump(stopped) < 0.0 && inverse > 0.0 {
                // Round-off at the branch boundary can put the active solution
                // just past min_length. In that case use the boundary itself.
                clamp_f64(
                    (bump_travel * alignment / h - free_speed) / inverse,
                    normal,
                    cap,
                )
            } else {
                stopped
            }
        } else {
            normal
        } as f32;
        finite(next.is_finite())?;
        if inverse > 0.0 {
            self.trial_load(world, chassis, self.normal * (next - old), dt)?;
        }
        self.normal_impulse = next;
        Ok(())
    }

    pub fn solve_tire(
        &mut self,
        world: &mut World3dCore<P>,
        chassis: BodyId,
        dt: f32,
        desc: WheelDesc3d,
        axis: &mut WheelSpin,
        lateral_fraction: f32,
    ) -> Result {
        let budget = desc.tire.friction * self.normal_impulse;
        finite(budget.is_finite())?;
        let old = self.tire_impulse;
        let v = relative(world, chassis, self.body, self.point, dt)?;
        let velocity = Vec2::new(v.dot(self.forward), v.dot(self.right));
        let mut target = Vec2::ZERO;
        if budget > 0.0 {
            let stop = self.static_inverse.mul_vec2(-velocity);
            let stop_brake = axis.stop_impulse(stop.x * desc.radius);
            let rolling_stop = if axis.can_hold(stop_brake) {
                stop
            } else {
                let spin = axis.spin_at_limit(stop_brake);
                // At the selected brake limit, the tire and wheel inertia both
                // contribute to the longitudinal row.
                let rhs = Vec2::new(spin * desc.radius - velocity.x, -velocity.y);
                self.rolling_inverse.mul_vec2(rhs)
            };
            target = old + rolling_stop;
            if self.brush_blend > 0.0 {
                let radius = f64::from(desc.radius);
                let long_speed = f64::from(velocity.x);
                let longitudinal = self.tangents.xx;
                let long = brush_impulse(
                    f64::from(old.x) + axis.zero_slip_delta(radius, long_speed, longitudinal),
                    longitudinal + radius * radius / f64::from(axis.inertia),
                    self.reference_speed,
                    |j| {
                        let delta = j - f64::from(old.x);
                        let spin = axis.spin_after(delta * radius);
                        let slip = (spin * radius - (long_speed + longitudinal * delta))
                            / f64::from(self.reference_speed);
                        budget * brush(desc.tire.longitudinal_stiffness * slip as f32)
                    },
                );
                let lat_speed = f64::from(velocity.y);
                let lateral = self.tangents.yy;
                let lat_stop = if lateral > 0.0 {
                    f64::from(old.y) - lat_speed / lateral
                } else if lat_speed > 0.0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                let lat = brush_impulse(lat_stop, lateral, self.reference_speed, |j| {
                    let speed = (lat_speed + lateral * (j - f64::from(old.y))) as f32;
                    budget
                        * brush(-desc.tire.lateral_stiffness * atan2(speed, self.reference_speed))
                });
                target = circle(target, f64::from(budget)) * (1.0 - self.brush_blend)
                    + Vec2::new(long, lat) * self.brush_blend;
            }
        }
        finite(target.is_finite())?;
        // Limit lateral scrub on tracks before projecting onto the grip circle.
        if lateral_fraction < 1.0 {
            let limit = lateral_fraction * budget;
            target.y = clamp_f32(target.y, -limit, limit);
        }
        let next = circle(target, f64::from(budget));
        let delta = next - old;
        self.trial_load(
            world,
            chassis,
            self.forward * delta.x + self.right * delta.y,
            dt,
        )?;
        axis.angular_velocity = (f64::from(axis.angular_velocity)
            - f64::from(delta.x) * f64::from(desc.radius) / f64::from(axis.inertia))
            as f32;
        axis.solve_brake()?;
        self.tire_impulse = next;
        Ok(())
    }

    pub fn finish(
        &self,
        world: &World3dCore<P>,
        chassis: BodyId,
        desc: WheelDesc3d,
        wheel: &mut WheelState3d<P>,
        dt: f32,
    ) -> Result {
        let velocity = relative(world, chassis, self.body, self.point, dt)?;
        let contact_speed = velocity.dot(self.forward);
        let wheel_speed = wheel.angular_velocity * desc.radius;
        let speed = max_f32(
            desc.tire.static_speed,
            max_f32(abs_f32(contact_speed), abs_f32(wheel_speed)),
        );
        wheel.longitudinal_slip = (wheel_speed - contact_speed) / speed;
        wheel.lateral_slip = atan2(
            velocity.dot(self.right),
            max_f32(desc.tire.static_speed, abs_f32(contact_speed)),
        );
        wheel.suspension_force = self.normal_impulse / dt;
        let tire_force = self.tire_impulse * (1.0 / dt);
        finite(tire_force.is_finite() && wheel.suspension_force.is_finite())?;
        let force = circle(
            tire_force,
            f64::from(desc.tire.friction) * f64::from(wheel.suspension_force),
        );
        wheel.longitudinal_force = force.x;
        wheel.lateral_force = force.y;
        finite(
            force.is_finite()
                && wheel.longitudinal_slip.is_finite()
                && wheel.lateral_slip.is_finite(),
        )
    }

    pub fn force(&self, wheel: &WheelState3d<P>) -> Vec3 {
        self.normal * wheel.suspension_force
            + self.forward * wheel.longitudinal_force
            + self.right * wheel.lateral_force
    }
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

fn brush(value: f32) -> f32 {
    let x = clamp_f32(value * (1.0 / 3.0), -1.0, 1.0);
    x * (3.0 - 3.0 * abs_f32(x) + x * x)
}

fn brush_impulse(zero_slip: f64, slope: f64, speed: f32, demand: impl Fn(f64) -> f32) -> f32 {
    // The zero-impulse demand is already in the Coulomb budget. Intersect
    // that bound with the impulse at which the relative slip reverses.
    let free = f64::from(demand(0.0));
    let sign = if free < 0.0 { -1.0 } else { 1.0 };
    let mut low = 0.0;
    let mut high = max_f64(0.0, min_f64(sign * free, sign * zero_slip));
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
    let center = desc.mount - Vec3::Y * wheel.suspension_length;
    let p = chassis.p.add_f32(chassis.q.rotate(center));
    let steer = Quat::from_axis_angle(Vec3::Y, wheel.steer_angle);
    let spin = Quat::from_axis_angle(Vec3::X, wheel.spin_angle);
    let q = (chassis.q * steer * spin * axle_orientation())
        .normalize()
        .canonical_hemisphere();
    finite(p.to_dvec3().is_finite() && q.is_finite())?;
    Ok(BodyPose3d::new(p, q))
}
