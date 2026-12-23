use baryx_3d::{
    BodyId, BodyPose3d, Quat, QueryFilter3d, QueryView3d, Ray3d, Shape3d, ShapeCastStatus, Vec3,
    World3dCore, WorldPos3, WorldRayHit3d,
};
use baryx_foundation::math::{
    SymMat2, Vec2, abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_f32, max_zero_f32, min_f32,
    min_f64, sin_cos,
};

use crate::{
    Result, SteeringSettings, WheelDesc3d, WheelState3d, desc::SpringRates, drivetrain::WheelSpin,
    finite, require,
};

// A near-vertical witness is a curb face rather than a support. Rounded edge
// witnesses with an upward component can still lift the wheel over the curb.
const MIN_SUPPORT_DOT: f32 = 0.15;

pub(crate) struct Probe {
    shape: Option<Shape3d>,
    rates: SpringRates,
    spin_inverse: f32,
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
            spin_inverse: wheel.radius * wheel.radius / spin_inertia,
        })
    }

    fn sweep<P: WorldPos3>(
        &self,
        query: &QueryView3d<'_, P>,
        mount: BodyPose3d<P>,
        up: Vec3,
        wheel: WheelDesc3d,
        filter: QueryFilter3d,
    ) -> Result<Option<Hit<P>>> {
        let droop = wheel.suspension.max_length;
        if let Some(shape) = &self.shape {
            let pose = BodyPose3d::new(mount.p, mount.q * axle_orientation());
            Ok(query
                .cast_shape_with_collector(shape, pose, -up * droop, filter, |hit| {
                    !hit.back_face
                        && matches!(
                            hit.status,
                            ShapeCastStatus::Hit | ShapeCastStatus::InitialOverlap
                        )
                        && hit.contact_normal.dot(up) >= MIN_SUPPORT_DOT
                })?
                .map(|hit| {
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
                    let point = if normal.dot(hit.surface_normal) >= 0.99999 && alignment >= 0.995 {
                        let center_offset = -up * length;
                        let distance = (center_from_surface + center_offset).dot(normal);
                        mount.p.add_f32(center_offset - normal * distance)
                    } else {
                        hit.witness_target
                    };
                    Hit {
                        point,
                        normal,
                        body: hit.body,
                        length,
                    }
                }))
        } else {
            let max_t = droop + wheel.radius;
            let accept = |hit: &WorldRayHit3d<P>| hit.normal.dot(up) >= MIN_SUPPORT_DOT;
            let hit = if size_of::<P>() == size_of::<Vec3>() {
                let ray = Ray3d {
                    origin: mount.p.sub_to_f32(P::default()),
                    dir: -up,
                    max_t,
                };
                query.cast_ray_with_collector(ray, filter, accept)?
            } else {
                query.cast_ray_f64_with_collector(
                    mount.p.to_dvec3(),
                    -up,
                    f64::from(max_t),
                    filter,
                    accept,
                )?
            };
            Ok(hit.map(|hit| Hit {
                point: hit.point,
                normal: hit.normal,
                body: hit.body_id,
                length: (hit.t - f64::from(wheel.radius)) as f32,
            }))
        }
    }

    pub fn sample<P: WorldPos3>(
        &self,
        query: &QueryView3d<'_, P>,
        chassis: BodyId,
        pose: BodyPose3d<P>,
        desc: WheelDesc3d,
        filter: QueryFilter3d,
        wheel: &mut WheelState3d<P>,
    ) -> Result<Option<Patch<P>>> {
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
        let Some(hit) = self.sweep(query, mount, up, desc, filter)? else {
            return Ok(None);
        };
        let normal = hit.normal.normalize_or_zero();
        let right = steered.rotate(Vec3::X);
        let forward = right.cross(normal).normalize_or_zero();
        let right = normal.cross(forward).normalize_or_zero();
        let alignment = normal.dot(up);
        require(alignment > 0.0 && forward != Vec3::ZERO && right != Vec3::ZERO)?;

        let compression = suspension.rest_length - hit.length;
        let bump = max_zero_f32(suspension.min_length - hit.length);
        let bump_rate = 1.0 / suspension.bump_stop_compliance;
        let load = suspension.preload + self.rates.stiffness * compression + bump_rate * bump;
        finite(load.is_finite() && compression.is_finite())?;
        let stiffness = self.rates.stiffness + if bump > 0.0 { bump_rate } else { 0.0 };
        wheel.grounded = true;
        wheel.contact_body = Some(hit.body);
        wheel.contact_point = hit.point;
        wheel.contact_normal = normal;
        wheel.suspension_length =
            clamp_f32(hit.length, suspension.min_length, suspension.max_length);
        wheel.compression = max_zero_f32(compression);

        let inverse = |direction| -> Result<(f32, f32)> {
            let car = query.try_inverse_mass_at_point(chassis, hit.point, direction)?;
            let ground = query.try_inverse_mass_at_point(hit.body, hit.point, direction)?;
            let total = max_zero_f32(car) + max_zero_f32(ground);
            finite(total.is_finite())?;
            Ok((total, ground))
        };
        let (normal_inverse, ground_n) = inverse(normal)?;
        let (long_inverse, ground_x) = inverse(forward)?;
        let (lat_inverse, ground_y) = inverse(right)?;
        let (diagonal, _) = inverse(forward + right)?;
        let tangents = SymMat2 {
            xx: long_inverse,
            xy: diagonal - (0.5 * long_inverse + 0.5 * lat_inverse),
            yy: lat_inverse,
        };
        let rolling_tangents = SymMat2 {
            xx: tangents.xx + self.spin_inverse,
            ..tangents
        };
        finite(rolling_tangents.xx.is_finite())?;
        let static_inverse = tangents.inverse_or_zero();
        let rolling_inverse = rolling_tangents.inverse_or_zero();
        let velocity = query.try_velocity_at_point(chassis, hit.point)?
            - query.try_velocity_at_point(hit.body, hit.point)?;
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
            dynamic_ground: ground_n > 0.0 || ground_x > 0.0 || ground_y > 0.0,
            normal,
            forward,
            right,
            alignment,
            stiffness,
            bump: self.rates.bump,
            rebound: self.rates.rebound,
            load,
            normal_inverse,
            tangents,
            rolling_tangents,
            static_inverse,
            rolling_inverse,
            brush_blend: blend * blend * (3.0 - 2.0 * blend),
            reference_speed: max_f32(speed, desc.tire.static_speed),
            normal_impulse: 0.0,
            tire_impulse: Vec2::ZERO,
        }))
    }
}

pub(crate) struct Patch<P> {
    pub body: BodyId,
    point: P,
    pub dynamic_ground: bool,
    normal: Vec3,
    forward: Vec3,
    right: Vec3,
    alignment: f32,
    stiffness: f32,
    bump: f32,
    rebound: f32,
    pub load: f32,
    normal_inverse: f32,
    tangents: SymMat2,
    rolling_tangents: SymMat2,
    static_inverse: SymMat2,
    rolling_inverse: SymMat2,
    brush_blend: f32,
    reference_speed: f32,
    normal_impulse: f32,
    tire_impulse: Vec2,
}

impl<P: WorldPos3> Patch<P> {
    fn relative(&self, world: &World3dCore<P>, chassis: BodyId) -> Result<Vec3> {
        let v = world.try_velocity_at_point(chassis, self.point)?
            - world.try_velocity_at_point(self.body, self.point)?;
        finite(v.is_finite())?;
        Ok(v)
    }

    fn impulse(&self, world: &mut World3dCore<P>, chassis: BodyId, value: Vec3) -> Result {
        if value != Vec3::ZERO {
            world.apply_impulse_at_point(chassis, value, self.point)?;
            if self.dynamic_ground {
                world.apply_impulse_at_point(self.body, -value, self.point)?;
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
        if self.normal_inverse <= 0.0 {
            return Ok(());
        }
        let speed = self.relative(world, chassis)?.dot(self.normal);
        let old = self.normal_impulse;
        let damper = if speed < 0.0 { self.bump } else { self.rebound };
        // Backward Euler for the spring and damper at the end-of-tick speed.
        // d(length)/dt = relative normal speed / alignment, and virtual work
        // maps the axial force back to the normal with the same factor.
        let h = f64::from(dt);
        let alignment = f64::from(self.alignment);
        let compliance =
            (f64::from(damper) + f64::from(self.stiffness) * h) * h / (alignment * alignment);
        let target = f64::from(self.load) * h / alignment;
        let velocity = f64::from(speed);
        let inverse = f64::from(self.normal_inverse);
        let delta =
            (target - f64::from(old) - compliance * velocity) / (1.0 + compliance * inverse);
        let capped = min_f64(delta, (f64::from(push_limit) - velocity) / inverse);
        let next = max_zero_f32((f64::from(old) + capped) as f32);
        finite(next.is_finite())?;
        self.impulse(world, chassis, self.normal * (next - old))?;
        self.normal_impulse = next;
        Ok(())
    }

    pub fn solve_tire(
        &mut self,
        world: &mut World3dCore<P>,
        chassis: BodyId,
        desc: WheelDesc3d,
        axis: &mut WheelSpin,
    ) -> Result {
        let budget = desc.tire.friction * self.normal_impulse;
        finite(budget.is_finite())?;
        let old = self.tire_impulse;
        let v = self.relative(world, chassis)?;
        let velocity = Vec2::new(v.dot(self.forward), v.dot(self.right));
        let mut target = Vec2::ZERO;
        if budget > 0.0 {
            let stop = solve_tangent(self.tangents, self.static_inverse, -velocity);
            let stop_brake = axis.stop_impulse(stop.x * desc.radius);
            let rolling_stop = if axis.can_hold(stop_brake) {
                stop
            } else {
                let spin = axis.spin_at_limit(stop_brake);
                // At the selected brake limit, the tire and wheel inertia both
                // contribute to the longitudinal row.
                let rhs = Vec2::new(spin * desc.radius - velocity.x, -velocity.y);
                solve_tangent(self.rolling_tangents, self.rolling_inverse, rhs)
            };
            target = old + rolling_stop;
            if self.brush_blend > 0.0 {
                let long = brush_impulse(|j| {
                    let delta = j - old.x;
                    let spin = axis.spin_after(delta * desc.radius);
                    let slip = (spin * desc.radius - (velocity.x + self.tangents.xx * delta))
                        / self.reference_speed;
                    budget * brush(desc.tire.longitudinal_stiffness * slip)
                });
                let lat = brush_impulse(|j| {
                    let speed = velocity.y + self.tangents.yy * (j - old.y);
                    budget
                        * brush(-desc.tire.lateral_stiffness * atan2(speed, self.reference_speed))
                });
                target = circle(target, f64::from(budget)) * (1.0 - self.brush_blend)
                    + Vec2::new(long, lat) * self.brush_blend;
            }
        }
        finite(target.is_finite())?;
        let next = circle(target, f64::from(budget));
        let delta = next - old;
        self.impulse(
            world,
            chassis,
            self.forward * delta.x + self.right * delta.y,
        )?;
        axis.angular_velocity -= delta.x * desc.radius * (1.0 / axis.inertia);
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
        let velocity = self.relative(world, chassis)?;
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

    pub fn submit(
        &self,
        world: &mut World3dCore<P>,
        chassis: BodyId,
        wheel: &WheelState3d<P>,
    ) -> Result {
        let force = self.normal * wheel.suspension_force
            + self.forward * wheel.longitudinal_force
            + self.right * wheel.lateral_force;
        if force != Vec3::ZERO {
            world.apply_force_at_point(chassis, force, self.point)?;
            if self.dynamic_ground {
                world.apply_force_at_point(self.body, -force, self.point)?;
            }
        }
        Ok(())
    }
}

fn solve_tangent(matrix: SymMat2, inverse: SymMat2, rhs: Vec2) -> Vec2 {
    if inverse == SymMat2::default() {
        // A locked axis can make the block rank deficient. A relaxed diagonal
        // solve still applies grip to the directions the bodies can move in.
        Vec2::new(
            if matrix.xx > 0.0 {
                0.5 * rhs.x / matrix.xx
            } else {
                0.0
            },
            if matrix.yy > 0.0 {
                0.5 * rhs.y / matrix.yy
            } else {
                0.0
            },
        )
    } else {
        inverse.mul_vec2(rhs)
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

fn brush_impulse(demand: impl Fn(f32) -> f32) -> f32 {
    // The brush request decreases monotonically with its own impulse. Solve
    // the implicit scalar row so stiff tires do not overshoot at speed.
    let free = demand(0.0);
    let mut low = min_f32(0.0, free);
    let mut high = max_f32(0.0, free);
    for _ in 0..14 {
        let mid = 0.5 * low + 0.5 * high;
        if mid < demand(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * low + 0.5 * high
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
