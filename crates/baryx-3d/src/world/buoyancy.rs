//! Host-driven hydrostatic and drag impulses. No persistent fluid state.
use super::*;

/// A planar fluid in the host's current world frame. The host owns this
/// value. After shifting the world, shift a retained surface exactly once by
/// the same displacement, or recreate it directly in the new frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuoyancySurface3d<P = Vec3> {
    /// World position on the free surface, in metres.
    pub surface_point: P,
    /// Unit normal pointing out of the fluid.
    pub surface_normal: Vec3,
    /// Nonnegative fluid density in kg/m³ (fresh water is about 1000).
    pub fluid_density: f32,
    /// World-space current in m/s.
    pub fluid_velocity: Vec3,
    /// Nonnegative dimensionless coefficient for drag at the buoyancy center.
    pub linear_drag: f32,
    /// Nonnegative dimensionless coefficient for spin damping.
    pub angular_drag: f32,
    /// Nonnegative multiplier on the hydrostatic impulse only, initially one.
    pub buoyancy_scale: f32,
}

/// Fluid surface with double-precision world coordinates.
#[cfg(feature = "f64-world")]
pub type BuoyancySurface3dF64 = BuoyancySurface3d<DVec3>;

impl<P: WorldPos3> BuoyancySurface3d<P> {
    /// Creates a still fluid with zero drag and unit buoyancy scale.
    pub fn try_new(surface_point: P, surface_normal: Vec3, fluid_density: f32) -> Res<Self> {
        let surface = Self {
            surface_point,
            surface_normal,
            fluid_density,
            fluid_velocity: Vec3::ZERO,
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
        geom::FluidPlane3d::try_new(self.surface_point.to_dvec3(), self.surface_normal)?;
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
        let p = P::from_dvec3(host::subtract(
            self.surface_point.to_dvec3(),
            delta.to_dvec3(),
        ));
        finite(valid_pos(p))?;
        self.surface_point = p;
        Ok(())
    }
}

/// Displacement and actual impulses for one body. Queries leave all impulses zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BuoyancyResult3d<P = Vec3> {
    /// Sum of solid volumes in m³.
    pub total_volume: f64,
    /// Sum of displaced volumes in m³.
    pub submerged_volume: f64,
    /// Displaced fraction, zero for an empty body.
    pub submerged_fraction: f32,
    /// World centroid of displaced fluid, or body COM when dry.
    pub center_of_buoyancy: P,
    /// Upthrust impulse in N s at the center of buoyancy.
    pub buoyancy_impulse: Vec3,
    /// Net linear drag impulse in N s.
    pub linear_drag_impulse: Vec3,
    /// Spin damping impulse in N m s, excluding any moment of point drag.
    pub angular_drag_impulse: Vec3,
    /// Whether any nonzero impulse was submitted.
    pub applied: bool,
}

fn scaled_impulse(v: Vec3, scale: f64) -> Res<Vec3> {
    let j = (v.to_dvec3() * scale)
        .sub_to_f32(DVec3::ZERO)
        .flush_subnormal();
    finite(j.is_finite())?;
    Ok(j)
}

// Backward Euler removes k/(1+k) of the relative speed in the uncoupled
// case. Leave enough headroom for rounding when the impulse almost stops it.
fn damping(k: f64) -> f64 {
    min_f64(k / (1. + k), 1. - 8. * f32::EPSILON as f64)
}

// Use the actual locked world-space inverse mass and inertia. For a common
// scale t the change in kinetic energy in the fluid frame is
// -t * work + t² * response / 2. Stop at the minimum, or sooner if either
// velocity would cross zero along its original direction.
fn drag_scale(rigid: &Rigid, arm: Vec3, v: Vec3, spin: Vec3, j: Vec3, torque: Vec3) -> Res<f64> {
    let angular = arm.cross(j) + torque;
    let dw = rigid.inv_i.mul_vec3(angular);
    let dv = product(j, rigid.inv_mass);
    let point = dv + dw.cross(arm);
    finite(dw.is_finite() && dv.is_finite() && point.is_finite())?;
    let dot = |a: Vec3, b: Vec3| a.to_dvec3().dot(b.to_dvec3());
    let work = -(dot(v, j) + dot(spin, torque));
    let response = dot(j, dv) + dot(angular, dw);
    if work <= 0. || response <= 0. {
        return Ok(0.);
    }
    let mut limit = work / response;
    for (u, delta) in [(v, point), (spin, dw)] {
        let closing = -dot(u, delta);
        if closing > 0. {
            limit = min_f64(limit, dot(u, u) / closing);
        }
    }
    Ok(min_f64(1., limit * (1. - 8. * f32::EPSILON as f64)))
}

// Check the rounded velocity updates too. Near cancellation the point velocity
// can be much smaller than either the translational or rotational component.
fn passive(
    before: &Rigid,
    after: &Rigid,
    arm: Vec3,
    flow: Vec3,
    inv_mass: f32,
    inertia: SymMat3,
) -> bool {
    let point = |r: &Rigid| (r.velocity_at(arm) - flow).to_dvec3();
    let linear = |r: &Rigid| r.state.lin_vel.to_dvec3() - flow.to_dvec3();
    let (v, next_v) = (linear(before), linear(after));
    let (w, next_w) = (
        before.state.ang_vel.to_dvec3(),
        after.state.ang_vel.to_dvec3(),
    );
    let column = |axis| inertia.mul_vec3(axis).to_dvec3();
    let tensor = DMat3::from_cols(column(Vec3::X), column(Vec3::Y), column(Vec3::Z));
    let twice_delta = (next_v + v).dot(next_v - v) / inv_mass as f64
        + (next_w + w).dot(tensor.mul_vec3(next_w - w));
    twice_delta <= 0. && point(before).dot(point(after)) >= 0. && w.dot(next_w) >= 0.
}

impl<P: WorldPos3> World3dCore<P> {
    /// Measures all attached non-sensor convex shapes without waking the body.
    /// Intersecting shapes contribute independently. Rounded hulls use their
    /// cores. Concave surfaces and sensors displace no fluid.
    pub fn query_buoyancy(
        &self,
        body: BodyId,
        surface: &BuoyancySurface3d<P>,
    ) -> Res<BuoyancyResult3d<P>> {
        surface.validate()?;
        let b = self.s.sim(self.s.slot(body)?);
        // Project before narrowing. A distant point along a tilted surface
        // can have large components even when the body is millimetres away.
        let delta = surface.surface_point.to_dvec3() - b.position.to_dvec3();
        let n = surface.surface_normal.to_dvec3();
        let plane = (n * (delta.dot(n) / n.dot(n))).sub_to_f32(DVec3::ZERO);
        let mut result = BuoyancyResult3d {
            center_of_buoyancy: b.com(),
            ..Default::default()
        };
        let mut moment = DVec3::ZERO;
        let mut next = b.head;
        while let Some(id) = next {
            let slot = self.s.shape(id)?;
            next = slot.next;
            let desc = slot.data();
            if desc.is_sensor || desc.shape.is_concave() {
                continue;
            }
            if matches!(desc.shape, Shape3d::HalfSpace(_)) {
                continue;
            }
            let part = geom::submerged_volume_3d(
                &desc.shape,
                pose(b, b.position, desc),
                plane,
                surface.surface_normal,
            )?;
            result.total_volume += part.total_volume;
            result.submerged_volume += part.submerged_volume;
            moment += part.center_of_buoyancy.to_dvec3() * part.submerged_volume;
        }
        if result.submerged_volume > 0. {
            result.submerged_fraction = (result.submerged_volume / result.total_volume) as f32;
            result.center_of_buoyancy =
                P::from_dvec3(b.position.to_dvec3() + moment / result.submerged_volume);
            finite(valid_pos(result.center_of_buoyancy))?;
        }
        Ok(result)
    }

    /// Applies fluid impulses once before a fixed tick of positive duration.
    /// Static, kinematic, disabled and dry bodies are left untouched.
    ///
    /// Drag uses the initial point velocity relative to the current. The rate
    /// per second is the coefficient times displaced mass divided by body mass.
    /// A shared limit accounts for torque from off-center drag. If the coupled
    /// impulse would reverse spin and both damping modes are active, uniformly
    /// damp the relative rigid velocity field at the lesser rate. Hydrostatic
    /// impulse is independent of drag and opposes world gravity.
    pub fn apply_buoyancy_impulse(
        &mut self,
        body: BodyId,
        surface: &BuoyancySurface3d<P>,
        dt: f32,
    ) -> Res<BuoyancyResult3d<P>> {
        finite(dt.is_finite())?;
        check(dt > 0.)?;
        let mut result = self.query_buoyancy(body, surface)?;
        let slot = self.s.slot(body)?;
        if slot.body_type() != BodyType::Dynamic
            || slot.set_index == SET_DISABLED
            || result.submerged_volume == 0.
            || surface.fluid_density == 0.
        {
            return Ok(result);
        }
        let b = self.s.sim(slot);
        let center = result.center_of_buoyancy;
        let arm = center.sub_to_f32(b.com());
        let mut drag_arm = arm;
        let mut rigid = b.rigid(slot.locked_axes().0);
        rigid.state = self.s.state(slot);
        let mass_dt = surface.fluid_density as f64 * result.submerged_volume * dt as f64;
        result.buoyancy_impulse =
            scaled_impulse(self.gravity(), -mass_dt * surface.buoyancy_scale as f64)?;
        if b.inv_mass > 0. && (surface.linear_drag > 0. || surface.angular_drag > 0.) {
            let v = rigid.velocity_at(arm) - surface.fluid_velocity;
            let spin = rigid.state.ang_vel;
            let k = mass_dt * b.inv_mass as f64;
            let linear = damping(k * surface.linear_drag as f64);
            let angular = damping(k * surface.angular_drag as f64);
            let mut j = scaled_impulse(v, -linear / b.inv_mass as f64)?;
            let inertia = SymMat3::rotate_sym(Mat3::from_quat(b.rotation), b.inertia);
            let momentum = inertia.mul_vec3(spin);
            let mut torque = scaled_impulse(momentum, -angular)?;
            let dw = rigid.inv_i.mul_vec3(arm.cross(j) + torque);
            let mut relative = v;
            if linear > 0. && angular > 0. && spin.dot(spin + dw) < 0. {
                // A spin-limited point impulse can stall translation as spin
                // approaches zero. Scaling both COM velocity and spin by the
                // same factor scales every point velocity by that factor too.
                let fraction = min_f64(linear, angular);
                drag_arm = Vec3::ZERO;
                relative = rigid.state.lin_vel - surface.fluid_velocity;
                j = scaled_impulse(relative, -fraction / b.inv_mass as f64)?;
                torque = scaled_impulse(momentum, -fraction)?;
            }
            let mut scale = drag_scale(&rigid, drag_arm, relative, spin, j, torque)?;
            // Preflight in submission order. Back off on rounding overshoot,
            // leaving drag zero if neither candidate is passive.
            for _ in 0..2 {
                let linear = scaled_impulse(j, scale)?;
                let angular = scaled_impulse(torque, scale)?;
                let mut trial = rigid;
                trial.impulse(drag_arm, linear);
                trial.state.ang_vel += trial.inv_i.mul_vec3(angular);
                if passive(
                    &rigid,
                    &trial,
                    arm,
                    surface.fluid_velocity,
                    b.inv_mass,
                    inertia,
                ) {
                    result.linear_drag_impulse = linear;
                    result.angular_drag_impulse = angular;
                    rigid = trial;
                    break;
                }
                scale *= 0.5;
            }
        }
        // Check buoyancy before editing the live body as well.
        let j = result.linear_drag_impulse;
        let t = result.angular_drag_impulse;
        let up = result.buoyancy_impulse;
        rigid.impulse(arm, up);
        finite(rigid.state.lin_vel.is_finite() && rigid.state.ang_vel.is_finite())?;
        if j != Vec3::ZERO {
            if drag_arm == Vec3::ZERO {
                self.apply_impulse(body, j)?;
            } else {
                self.apply_impulse_at_point(body, j, center)?;
            }
        }
        if t != Vec3::ZERO {
            self.apply_angular_impulse(body, t)?;
        }
        if up != Vec3::ZERO {
            self.apply_impulse_at_point(body, up, center)?;
        }
        result.applied = j != Vec3::ZERO || t != Vec3::ZERO || up != Vec3::ZERO;
        Ok(result)
    }
}
