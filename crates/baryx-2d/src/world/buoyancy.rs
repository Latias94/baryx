//! Host-driven hydrostatic and drag impulses. No persistent fluid state.
use super::*;
use baryx_geom2d as geom;
type Res<T = ()> = Result<T, PhysicsError>;
fn finite(ok: bool) -> Res {
    if ok {
        Ok(())
    } else {
        Err(PhysicsError::NonFinite)
    }
}
fn check(ok: bool) -> Res {
    if ok {
        Ok(())
    } else {
        Err(PhysicsError::InvalidParameter)
    }
}
fn valid_pos(p: impl Into<DVec2>) -> bool {
    p.into().is_finite()
}

/// Host-owned fluid surface. Use local coordinates for World2d and absolute
/// coordinates for World2dF64. Rebasing the latter preserves absolute positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuoyancySurface2d<P = Vec2> {
    /// World position on the free surface, in metres.
    pub surface_point: P,
    /// Unit normal pointing out of the fluid.
    pub surface_normal: Vec2,
    /// Nonnegative fluid density in kg/m².
    pub fluid_density: f32,
    /// World-space current in m/s.
    pub fluid_velocity: Vec2,
    /// Nonnegative dimensionless coefficient for drag at the buoyancy center.
    /// Also scales the normal dynamic pressure on newly immersed fluid at entry.
    pub linear_drag: f32,
    /// Nonnegative dimensionless coefficient for spin damping.
    pub angular_drag: f32,
    /// Nonnegative multiplier on the hydrostatic impulse only, initially one.
    pub buoyancy_scale: f32,
}

/// Fluid surface with double-precision world coordinates.
#[cfg(feature = "f64-world")]
pub type BuoyancySurface2dF64 = BuoyancySurface2d<DVec2>;

impl<P: Copy + Into<DVec2> + core::ops::Sub<Output = P>> BuoyancySurface2d<P> {
    /// Creates a still fluid with zero drag and unit buoyancy scale.
    pub fn try_new(surface_point: P, surface_normal: Vec2, fluid_density: f32) -> Res<Self> {
        let surface = Self {
            surface_point,
            surface_normal,
            fluid_density,
            fluid_velocity: Vec2::ZERO,
            linear_drag: 0.,
            angular_drag: 0.,
            buoyancy_scale: 1.,
        };
        surface.validate()?;
        Ok(surface)
    }
    /// Validates all fields. Both world operations repeat these checks.
    pub fn validate(&self) -> Res {
        finite(valid_pos(self.surface_point) && self.fluid_velocity.is_finite())?;
        geom::FluidLine2d::try_new(self.surface_point.into(), self.surface_normal)?;
        for x in [
            self.fluid_density,
            self.linear_drag,
            self.angular_drag,
            self.buoyancy_scale,
        ] {
            finite(x.is_finite())?;
            check(x >= 0.)?;
        }
        Ok(())
    }
    /// Subtracts a world origin displacement in position precision. The world
    /// never shifts host-owned surfaces automatically.
    pub fn shift_origin(&mut self, delta: P) -> Res {
        finite(valid_pos(delta))?;
        let p = self.surface_point - delta;
        finite(valid_pos(p))?;
        self.surface_point = p;
        Ok(())
    }
}

/// Displacement and actual impulses for one body. Queries leave all impulses zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BuoyancyResult2d<P = Vec2> {
    /// Sum of solid areas in m².
    pub total_area: f64,
    /// Sum of displaced areas in m².
    pub submerged_area: f64,
    /// Sum of free-surface cuts across solid fixtures, in m.
    pub waterline_width: f64,
    /// Displaced fraction, zero for an empty body.
    pub submerged_fraction: f32,
    /// World centroid of displaced fluid, or body COM when dry.
    pub center_of_buoyancy: P,
    /// Upthrust impulse in N s at the center of buoyancy.
    pub buoyancy_impulse: Vec2,
    /// Net linear drag impulse in N s.
    pub linear_drag_impulse: Vec2,
    /// Spin damping impulse in N m s, excluding any moment of point drag.
    pub angular_drag_impulse: f32,
    /// Whether any nonzero impulse was submitted.
    pub applied: bool,
    /// World-oriented offset from the body origin before world-position rounding.
    pub relative_center_of_buoyancy: Vec2,
}

pub use baryx_core::BuoyancyWakePolicy;

fn narrow(v: DVec2) -> Vec2 {
    v.sub_to_f32(DVec2::ZERO).flush_subnormal()
}
fn dot(a: DVec2, b: DVec2) -> f64 {
    a.x * b.x + a.y * b.y
}

// Eliminate the point rows in the normal/tangent eigenbasis, then
// solve the remaining scalar Schur complement for the final spin.
fn coupled_drag(
    b: &BodyData2d,
    arm: Vec2,
    flow: Vec2,
    linear: f64,
    angular: f64,
    normal: Vec2,
    normal_drag: f64,
) -> Res<(Vec2, f32, Vec2, f32)> {
    finite(linear.is_finite() && angular.is_finite())?;
    let u = DVec2::new(-f64::from(arm.y), arm.x as f64);
    let v = DVec2::from(b.lin_vel) - DVec2::from(flow);
    let w = b.ang_vel as f64;
    let response = |x: f64| x / (1. + x * b.inv_mass as f64);
    let kt = response(linear);
    let kn = response(linear + normal_drag);
    let n = DVec2::from(normal);
    // Eliminate translation with (I + D M)^-1 D, where M is the
    // diagonal mobility and D = linear I + normal_drag n n^T. Retain the
    // scalar eigenbasis path for unconstrained bodies.
    let mobility = b.mobility();
    let (mx, my) = (mobility.x as f64, mobility.y as f64);
    let xx = linear + normal_drag * n.x * n.x;
    let yy = linear + normal_drag * n.y * n.y;
    let xy = normal_drag * n.x * n.y;
    let det = linear * (linear + normal_drag);
    let denom = 1. + xx * mx + yy * my + det * mx * my;
    let damp = |x: DVec2| {
        if b.linear_locks == LockedAxes2d::NONE {
            x * kt + n * ((kn - kt) * dot(n, x))
        } else {
            DVec2::new(
                ((xx + det * my) * x.x + xy * x.y) / denom,
                (xy * x.x + (yy + det * mx) * x.y) / denom,
            )
        }
    };
    let ii = b.inv_inertia as f64;
    let spin = (w - ii * dot(u, damp(v))) / (1. + ii * (angular + dot(u, damp(u))));
    let drag = damp(v + u * spin) * -1.;
    let torque = -angular * spin;
    finite(drag.is_finite() && torque.is_finite())?;
    // Validate the actual rounded state. Near cancellation an ulp of point
    // impulse can reverse the work sign. Back off before committing either row.
    let energy = |v: DVec2, w: f64| dot(v, v) * b.mass as f64 + w * w * b.inertia as f64;
    let mut scale = 1.;
    for _ in 0..16 {
        let j = narrow(drag * scale);
        let t = flush_subnormal_f32((torque * scale) as f32);
        let next_v = (b.lin_vel + b.linear_locks.mask(j) * b.inv_mass).flush_subnormal();
        let next_w = flush_subnormal_f32(b.ang_vel + (arm.perp_dot(j) + t) * b.inv_inertia);
        let vn = DVec2::from(next_v) - DVec2::from(flow);
        let wn = next_w as f64;
        let delta = b.mass as f64 * dot(vn - v, vn + v) + b.inertia as f64 * (wn - w) * (wn + w);
        // A pinned axis can transfer current work into spin without a
        // corresponding drop in translational energy in the fluid frame.
        let work = 2. * dot(DVec2::from(j - b.linear_locks.mask(j)), DVec2::from(flow));
        if delta <= work && energy(vn, wn) <= energy(v, w) + work {
            return Ok((j, t, next_v, next_w));
        }
        scale *= 0.5;
    }
    Ok((Vec2::ZERO, 0., b.lin_vel, b.ang_vel))
}
impl<Pos: WorldPos2> storage::World2d<Pos> {
    fn solid_fixtures(&self, i: usize) -> impl Iterator<Item = &ShapeRecord2d> {
        core::iter::successors(self.shapes.get(self.bodies[i].first_shape as usize), |s| {
            self.shapes.get(s.next_body_shape as usize)
        })
        .filter(|s| !s.is_sensor && !s.shape.is_surface())
    }
    fn displacement<P: Copy + Default + Into<DVec2> + core::ops::Sub<Output = P>>(
        &self,
        i: usize,
        origin: DVec2,
        surface: &BuoyancySurface2d<P>,
        position: impl FnOnce(DVec2) -> P,
    ) -> Res<BuoyancyResult2d<P>> {
        surface.validate()?;
        let b = &self.bodies[i];
        let q = b.transform.q;
        let mut result = BuoyancyResult2d::default();
        let mut moment = DVec2::ZERO;
        let line = surface.surface_point.into();
        for s in self.solid_fixtures(i) {
            // Clip in the fixture frame so subtracting the body origin first
            // cannot erase a small surface coordinate. Accumulate in body space.
            let (base, offset, point, arm) = if Pos::DOUBLE {
                (
                    self.fixture_offset(s, line),
                    Vec2::ZERO,
                    DVec2::ZERO,
                    self.fixture_offset(s, origin),
                )
            } else {
                (origin, q.rotate(s.local_transform.p), line, DVec2::ZERO)
            };
            let tf = Transform2 {
                p: offset,
                q: q * s.local_transform.q,
            };
            let part = geom::submerged_area_relative_2d(
                &s.shape,
                base,
                tf,
                point,
                surface.surface_normal,
            )?;
            result.waterline_width += part.waterline_width;
            result.total_area += part.total_area;
            result.submerged_area += part.submerged_area;
            moment += arm.offset(part.center_of_buoyancy) * part.submerged_area;
        }
        let center = if result.submerged_area > 0. {
            result.submerged_fraction = (result.submerged_area / result.total_area) as f32;
            moment * (1. / result.submerged_area)
        } else {
            q.rotate(b.local_center).into()
        };
        result.relative_center_of_buoyancy = narrow(center);
        result.center_of_buoyancy = position(origin + center);
        finite(
            valid_pos(result.center_of_buoyancy) && result.relative_center_of_buoyancy.is_finite(),
        )?;
        Ok(result)
    }
    fn apply_sample<P: Copy + Into<DVec2> + core::ops::Sub<Output = P>>(
        &mut self,
        body: BodyId,
        mut result: BuoyancyResult2d<P>,
        surface: &BuoyancySurface2d<P>,
        dt: f32,
        wake: BuoyancyWakePolicy,
        quadratic_drag: f32,
    ) -> Res<BuoyancyResult2d<P>> {
        surface.validate()?;
        finite(
            dt.is_finite()
                && quadratic_drag.is_finite()
                && result.total_area.is_finite()
                && result.waterline_width.is_finite()
                && result.submerged_area.is_finite()
                && result.relative_center_of_buoyancy.is_finite()
                && valid_pos(result.center_of_buoyancy)
                && result.submerged_fraction.is_finite(),
        )?;
        check(
            dt > 0.
                && quadratic_drag >= 0.
                && result.waterline_width >= 0.
                && (0.0..=result.total_area).contains(&result.submerged_area)
                && (0.0..=1.).contains(&result.submerged_fraction),
        )?;
        result.applied = false;
        result.linear_drag_impulse = Vec2::ZERO;
        result.angular_drag_impulse = 0.;
        result.buoyancy_impulse = Vec2::ZERO;
        let kind = self.body_type(body).ok_or(PhysicsError::InvalidHandle)?;
        let i = body.index as usize;
        let b = &self.bodies[i];
        if kind != BodyType::Dynamic
            || b.disabled
            || b.quarantined
            || b.inv_mass == 0.
            || (!b.awake && wake == BuoyancyWakePolicy::PreserveSleep)
            || result.submerged_area == 0.
            || surface.fluid_density == 0.
        {
            return Ok(result);
        }
        let arm = result.relative_center_of_buoyancy - b.transform.q.rotate(b.local_center);
        let displaced = result.submerged_area * surface.fluid_density as f64;
        let force = narrow(
            DVec2::from(self.gravity)
                * (-displaced * surface.buoyancy_scale as f64 * b.gravity_scale as f64),
        );
        result.buoyancy_impulse = (force * dt).flush_subnormal();
        let mut total_force = (b.force + b.linear_locks.mask(force)).flush_subnormal();
        let mut total_torque = flush_subnormal_f32(b.torque + arm.perp_dot(force));
        finite(
            arm.is_finite()
                && total_force.is_finite()
                && total_torque.is_finite()
                && result.buoyancy_impulse.is_finite(),
        )?;
        let mass_dt = displaced * dt as f64;
        let mut linear = mass_dt * surface.linear_drag as f64;
        let point = b.lin_vel - surface.fluid_velocity + Vec2::new(-arm.y, arm.x) * b.ang_vel;
        let normal = surface.surface_normal;
        // The pressure derivative contributes k_h dt² to the normal
        // impulse row. Entering water also accelerates newly displaced
        // fluid (dynamic pressure on the cut, only on entry).
        let entry = max_f32(-point.dot(normal), 0.);
        let g = self.gravity.dot(normal).abs() * b.gravity_scale.abs() * surface.buoyancy_scale;
        let normal_drag = result.waterline_width
            * f64::from(surface.fluid_density)
            * f64::from(dt)
            * (f64::from(g) * f64::from(dt)
                + 0.5 * f64::from(surface.linear_drag) * f64::from(entry));
        if quadratic_drag > 0. {
            let bounds = self.solid_fixtures(i).fold(Aabb2::EMPTY, |a, s| {
                a.union(s.shape.compute_aabb(s.local_transform))
            });
            let size = bounds.max - bounds.min;
            let local = b.transform.q.inv_rotate(point);
            let width_speed =
                abs_f32(local.x) as f64 * size.y as f64 + abs_f32(local.y) as f64 * size.x as f64;
            linear += 0.5 * mass_dt * quadratic_drag as f64 * width_speed / result.total_area;
        }
        let angular = mass_dt * b.inv_mass as f64 * surface.angular_drag as f64 * b.inertia as f64;
        let (mut v, mut w) = (b.lin_vel, b.ang_vel);
        if linear != 0. || angular != 0. || normal_drag != 0. {
            let mut predicted = *b;
            if force != Vec2::ZERO {
                predicted.lin_vel += b
                    .linear_locks
                    .mask(force * b.inv_mass + self.gravity * b.gravity_scale)
                    * dt;
                predicted.ang_vel += arm.perp_dot(force) * b.inv_inertia * dt;
            }
            let (j, t, next_v, next_w) = coupled_drag(
                &predicted,
                arm,
                surface.fluid_velocity,
                linear,
                angular,
                normal,
                normal_drag,
            )?;
            result.linear_drag_impulse = j;
            result.angular_drag_impulse = t;
            if force == Vec2::ZERO {
                (v, w) = (next_v, next_w);
            } else {
                // Integrate the correction alongside its driving force. Applying
                // it upfront would change the substep displacement at turnaround.
                total_force += b.linear_locks.mask(j) * (1. / dt);
                total_torque += (arm.perp_dot(j) + t) / dt;
                finite(total_force.is_finite() && total_torque.is_finite())?;
            }
        }
        result.applied = force != Vec2::ZERO
            || result.linear_drag_impulse != Vec2::ZERO
            || result.angular_drag_impulse != 0.;
        if result.applied {
            if wake == BuoyancyWakePolicy::Wake {
                self.wake_body_internal(i);
            }
            let b = &mut self.bodies[i];
            b.force = total_force.flush_subnormal();
            b.torque = flush_subnormal_f32(total_torque);
            b.lin_vel = v;
            b.ang_vel = w;
        }
        Ok(result)
    }
}

impl World2d {
    /// Measure solid fixtures without waking the body. Overlapping areas add independently.
    pub fn query_buoyancy(
        &self,
        body: BodyId,
        surface: &BuoyancySurface2d<Vec2>,
    ) -> Res<BuoyancyResult2d<Vec2>> {
        let origin = self
            .body_transform(body)
            .ok_or(PhysicsError::InvalidHandle)?
            .p;
        self.displacement(body.index as usize, DVec2::from(origin), surface, narrow)
    }
    /// Sample and submit buoyancy for the next tick, preserving sleeping bodies.
    pub fn apply_buoyancy_impulse(
        &mut self,
        body: BodyId,
        surface: &BuoyancySurface2d<Vec2>,
        dt: f32,
    ) -> Res<BuoyancyResult2d<Vec2>> {
        let result = self.query_buoyancy(body, surface)?;
        self.apply_buoyancy_impulse_from_area(body, result, surface, dt)
    }
    /// Apply a sample from the current pose without repeating shape clipping.
    pub fn apply_buoyancy_impulse_from_area(
        &mut self,
        body: BodyId,
        result: BuoyancyResult2d<Vec2>,
        surface: &BuoyancySurface2d<Vec2>,
        dt: f32,
    ) -> Res<BuoyancyResult2d<Vec2>> {
        self.apply_buoyancy_with_options(
            body,
            result,
            surface,
            dt,
            BuoyancyWakePolicy::PreserveSleep,
            0.,
        )
    }
    /// Integrate hydrostatic force and coupled drag together. Pure drag is immediate.
    /// Quadratic drag uses the projected width of the local bounding box.
    pub fn apply_buoyancy_with_options(
        &mut self,
        body: BodyId,
        result: BuoyancyResult2d<Vec2>,
        surface: &BuoyancySurface2d<Vec2>,
        dt: f32,
        wake: BuoyancyWakePolicy,
        quadratic_drag: f32,
    ) -> Res<BuoyancyResult2d<Vec2>> {
        self.apply_sample(body, result, surface, dt, wake, quadratic_drag)
    }
}
#[cfg(feature = "f64-world")]
impl World2dF64 {
    /// Measure solid fixtures without waking the body. Overlapping areas add independently.
    pub fn query_buoyancy(
        &self,
        body: BodyId,
        surface: &BuoyancySurface2d<DVec2>,
    ) -> Res<BuoyancyResult2d<DVec2>> {
        let origin = self
            .body_transform_f64(body)
            .ok_or(PhysicsError::InvalidHandle)?
            .p;
        self.displacement(
            body.index as usize,
            origin,
            surface,
            core::convert::identity,
        )
    }
    /// Sample and submit buoyancy for the next tick, preserving sleeping bodies.
    pub fn apply_buoyancy_impulse(
        &mut self,
        body: BodyId,
        surface: &BuoyancySurface2d<DVec2>,
        dt: f32,
    ) -> Res<BuoyancyResult2d<DVec2>> {
        let result = self.query_buoyancy(body, surface)?;
        self.apply_buoyancy_impulse_from_area(body, result, surface, dt)
    }
    /// Apply a sample from the current pose without repeating shape clipping.
    pub fn apply_buoyancy_impulse_from_area(
        &mut self,
        body: BodyId,
        result: BuoyancyResult2d<DVec2>,
        surface: &BuoyancySurface2d<DVec2>,
        dt: f32,
    ) -> Res<BuoyancyResult2d<DVec2>> {
        self.apply_buoyancy_with_options(
            body,
            result,
            surface,
            dt,
            BuoyancyWakePolicy::PreserveSleep,
            0.,
        )
    }
    /// Integrate hydrostatic force and coupled drag together. Pure drag is immediate.
    /// Quadratic drag uses the projected width of the local bounding box.
    pub fn apply_buoyancy_with_options(
        &mut self,
        body: BodyId,
        result: BuoyancyResult2d<DVec2>,
        surface: &BuoyancySurface2d<DVec2>,
        dt: f32,
        wake: BuoyancyWakePolicy,
        quadratic_drag: f32,
    ) -> Res<BuoyancyResult2d<DVec2>> {
        self.apply_sample(body, result, surface, dt, wake, quadratic_drag)
    }
}
