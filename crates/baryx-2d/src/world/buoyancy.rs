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

/// How a host fluid sample interacts with a parked island.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BuoyancyWakePolicy {
    /// Leave equilibrated bodies parked until their environment changes.
    #[default]
    PreserveSleep,
    /// Wake a submerged body after a change of level or current.
    Wake,
}

fn narrow(v: DVec2) -> Vec2 {
    v.sub_to_f32(DVec2::ZERO).flush_subnormal()
}
fn dot(a: DVec2, b: DVec2) -> f64 {
    a.x * b.x + a.y * b.y
}

// Eliminate the two translational rows of backward Euler exactly. With
// u = perp(arm), point drag is -L(v' + u w') and spin drag is -A w'.
// The Schur complement for w' is I + A + L/(1 + L/m) |u|².
fn coupled_drag(
    b: &BodyData2d,
    arm: Vec2,
    flow: Vec2,
    linear: f64,
    angular: f64,
) -> Res<(Vec2, f32, Vec2, f32)> {
    finite(linear.is_finite() && angular.is_finite())?;
    let u = DVec2::new(-f64::from(arm.y), arm.x as f64);
    let v = DVec2::from(b.lin_vel) - DVec2::from(flow);
    let w = b.ang_vel as f64;
    let k = linear / (1. + linear * b.inv_mass as f64);
    let ii = b.inv_inertia as f64;
    let spin = (w - ii * k * dot(u, v)) / (1. + ii * (angular + k * dot(u, u)));
    let drag = (v + u * spin) * (-k);
    let torque = -angular * spin;
    finite(drag.is_finite() && torque.is_finite())?;
    // Validate the actual rounded state. Near cancellation an ulp of point
    // impulse can reverse the work sign. Back off before committing either row.
    let energy = |v: DVec2, w: f64| dot(v, v) * b.mass as f64 + w * w * b.inertia as f64;
    let mut scale = 1.;
    for _ in 0..16 {
        let j = narrow(drag * scale);
        let t = flush_subnormal_f32((torque * scale) as f32);
        let next_v = (b.lin_vel + j * b.inv_mass).flush_subnormal();
        let next_w = flush_subnormal_f32(b.ang_vel + (arm.perp_dot(j) + t) * b.inv_inertia);
        let vn = DVec2::from(next_v) - DVec2::from(flow);
        let wn = next_w as f64;
        let delta = b.mass as f64 * dot(vn - v, vn + v) + b.inertia as f64 * (wn - w) * (wn + w);
        if delta <= 0. && energy(vn, wn) <= energy(v, w) {
            return Ok((j, t, next_v, next_w));
        }
        scale *= 0.5;
    }
    Ok((Vec2::ZERO, 0., b.lin_vel, b.ang_vel))
}
impl World2d {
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
        for s in self.solid_fixtures(i) {
            let tf = Transform2 {
                p: q.rotate(s.local_transform.p),
                q: q * s.local_transform.q,
            };
            let part = geom::submerged_area_relative_2d(
                &s.shape,
                origin,
                tf,
                surface.surface_point.into(),
                surface.surface_normal,
            )?;
            result.total_area += part.total_area;
            result.submerged_area += part.submerged_area;
            moment += DVec2::from(part.center_of_buoyancy) * part.submerged_area;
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
        self.reject_if_stepping()?;
        surface.validate()?;
        finite(
            dt.is_finite()
                && quadratic_drag.is_finite()
                && result.total_area.is_finite()
                && result.submerged_area.is_finite()
                && result.relative_center_of_buoyancy.is_finite()
                && valid_pos(result.center_of_buoyancy)
                && result.submerged_fraction.is_finite(),
        )?;
        check(
            dt > 0.
                && quadratic_drag >= 0.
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
        let total_force = (b.force + force).flush_subnormal();
        let total_torque = flush_subnormal_f32(b.torque + arm.perp_dot(force));
        finite(
            arm.is_finite()
                && total_force.is_finite()
                && total_torque.is_finite()
                && result.buoyancy_impulse.is_finite(),
        )?;
        let mass_dt = displaced * dt as f64;
        let mut linear = mass_dt * surface.linear_drag as f64;
        if quadratic_drag > 0. {
            let v = b.lin_vel - surface.fluid_velocity + Vec2::new(-arm.y, arm.x) * b.ang_vel;
            let mut width_speed = 0.;
            for s in self.solid_fixtures(i) {
                let bounds = s.shape.compute_aabb(Transform2::IDENTITY);
                let size = bounds.max - bounds.min;
                let local = (b.transform.q * s.local_transform.q).inv_rotate(v);
                width_speed += abs_f32(local.x) as f64 * size.y as f64
                    + abs_f32(local.y) as f64 * size.x as f64;
            }
            linear += 0.5 * mass_dt * quadratic_drag as f64 * width_speed / result.total_area;
        }
        let angular = mass_dt * b.inv_mass as f64 * surface.angular_drag as f64 * b.inertia as f64;
        let (mut v, mut w) = (b.lin_vel, b.ang_vel);
        if linear != 0. || angular != 0. {
            (
                result.linear_drag_impulse,
                result.angular_drag_impulse,
                v,
                w,
            ) = coupled_drag(b, arm, surface.fluid_velocity, linear, angular)?;
        }
        result.applied = force != Vec2::ZERO
            || result.linear_drag_impulse != Vec2::ZERO
            || result.angular_drag_impulse != 0.;
        if result.applied {
            if !b.awake {
                self.wake_body_internal(i);
            }
            let b = &mut self.bodies[i];
            b.force = total_force;
            b.torque = total_torque;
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
    /// Queue hydrostatic force for all substeps and apply implicit point and spin
    /// drag immediately. Nonnegative quadratic drag uses projected fixture widths.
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
        self.inner.displacement(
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
    /// Queue hydrostatic force for all substeps and apply implicit point and spin
    /// drag immediately. Nonnegative quadratic drag uses projected fixture widths.
    pub fn apply_buoyancy_with_options(
        &mut self,
        body: BodyId,
        result: BuoyancyResult2d<DVec2>,
        surface: &BuoyancySurface2d<DVec2>,
        dt: f32,
        wake: BuoyancyWakePolicy,
        quadratic_drag: f32,
    ) -> Res<BuoyancyResult2d<DVec2>> {
        self.inner
            .apply_sample(body, result, surface, dt, wake, quadratic_drag)
    }
}
