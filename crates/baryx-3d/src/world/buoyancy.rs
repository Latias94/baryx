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
    /// Also scales the normal dynamic pressure on newly immersed fluid at entry.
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
    /// Sum of free-surface cuts across solid fixtures, in m².
    pub waterplane_area: f64,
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
    /// World-oriented offset from the body origin before world-position rounding.
    pub relative_center_of_buoyancy: Vec3,
}

pub(super) fn scaled_impulse(v: Vec3, scale: f64) -> Res<Vec3> {
    let j = (v.to_dvec3() * scale)
        .sub_to_f32(DVec3::ZERO)
        .flush_subnormal();
    finite(j.is_finite())?;
    Ok(j)
}

pub use baryx_core::BuoyancyWakePolicy;

// Solve (I + D J M^-1 J^T) impulse = -D velocity in point/spin coordinates.
// Locked rows of M^-1 vanish. No matrix inverse or heap scratch is needed.
pub(super) fn coupled_drag(
    r: &Rigid,
    arm: Vec3,
    v: Vec3,
    inertia: SymMat3,
    linear: f64,
    angular: f64,
    waterline: (Vec3, f64),
) -> Res<(Vec3, Vec3)> {
    let mut rows = [[0f64; 7]; 6];
    let scaled = |u: Vec3, w: Vec3| {
        let t = inertia.mul_vec3(w).to_dvec3() * angular;
        let n = waterline.0.to_dvec3();
        let j = u.to_dvec3() * linear + n * (waterline.1 * n.dot(u.to_dvec3()));
        [j.x, j.y, j.z, t.x, t.y, t.z]
    };
    for (col, axis) in [Vec3::X, Vec3::Y, Vec3::Z]
        .into_iter()
        .cycle()
        .take(6)
        .enumerate()
    {
        let (j, t) = if col < 3 {
            (axis, arm.cross(axis))
        } else {
            (Vec3::ZERO, axis)
        };
        let dw = r.inv_i.mul_vec3(t);
        let dv = product(j, r.inv_mass) + dw.cross(arm);
        for (row, x) in rows.iter_mut().zip(scaled(dv, dw)) {
            row[col] = x;
        }
        rows[col][col] += 1.;
    }
    for (row, x) in rows.iter_mut().zip(scaled(v, r.state.ang_vel)) {
        row[6] = -x;
    }
    for k in 0..6 {
        let mut pivot = k;
        for i in k + 1..6 {
            if rows[i][k].abs() > rows[pivot][k].abs() {
                pivot = i;
            }
        }
        rows.swap(k, pivot);
        let d = rows[k][k];
        finite(d.is_finite() && d != 0.)?;
        for x in &mut rows[k][k..] {
            *x /= d;
        }
        let row = rows[k];
        for (i, r) in rows.iter_mut().enumerate() {
            if i != k {
                let f = r[k];
                for j in k..7 {
                    r[j] -= f * row[j];
                }
            }
        }
    }
    let out = |i: usize| {
        Vec3::new(
            rows[i][6] as f32,
            rows[i + 1][6] as f32,
            rows[i + 2][6] as f32,
        )
    };
    Ok((out(0), out(3)))
}

// Use the actual locked world-space inverse mass and inertia. For a common
// scale t the change in kinetic energy in the fluid frame is
// -t * work + t² * response / 2. Only the combined kinetic energy must decrease.
pub(super) fn drag_scale(
    rigid: &Rigid,
    arm: Vec3,
    v: Vec3,
    spin: Vec3,
    j: Vec3,
    torque: Vec3,
) -> Res<f64> {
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
    let limit = work / response;
    Ok(min_f64(1., limit * (1. - 8. * f32::EPSILON as f64)))
}

// Check the rounded velocity updates too. Near cancellation the point velocity
// can be much smaller than either the translational or rotational component.
fn passive(
    before: &Rigid,
    after: &Rigid,
    flow: Vec3,
    inv_mass: f32,
    inertia: SymMat3,
    drag: Vec3,
) -> bool {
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
    // A mooring transfers the current's work on locked translations to
    // rotation. Subtract that external work before testing the free DOFs.
    let locked = Vec3::new(
        if before.inv_mass.x == 0. { flow.x } else { 0. },
        if before.inv_mass.y == 0. { flow.y } else { 0. },
        if before.inv_mass.z == 0. { flow.z } else { 0. },
    );
    let work = locked.to_dvec3().dot(drag.to_dvec3());
    twice_delta <= 2. * work
}

/// Integrate independent convex fixtures relative to a common origin. The dry
/// center is an offset in world axes. Fallible iterators can traverse live slots.
pub fn sample_submerged_shapes<'a, P: WorldPos3>(
    position: P,
    rotation: Quat,
    center: Vec3,
    shapes: impl IntoIterator<Item = Res<&'a ShapeDesc3d>>,
    surface: &BuoyancySurface3d<P>,
) -> Res<BuoyancyResult3d<P>> {
    surface.validate()?;
    finite(valid_pos(position) && rotation.is_finite() && center.is_finite())?;
    // Project before narrowing. A distant point along a tilted surface
    // can have large components even when the body is millimetres away.
    let mut result = BuoyancyResult3d {
        center_of_buoyancy: position.add_f32(center),
        relative_center_of_buoyancy: center,
        ..Default::default()
    };
    let mut moment = DVec3::ZERO;
    for desc in shapes {
        let desc = desc?;
        if desc.is_sensor || desc.shape.is_concave() || desc.shape.is_empty() {
            continue;
        }
        if matches!(desc.shape.baked(), Shape3d::HalfSpace(_)) {
            continue;
        }
        let (part, waterplane_area) = geom::submerged::submerged_volume_and_waterplane_relative_3d(
            &desc.shape,
            position.to_dvec3(),
            Transform3 {
                p: rotation.rotate(desc.local_transform.p),
                q: rotation * desc.local_transform.q,
            },
            surface.surface_point.to_dvec3(),
            surface.surface_normal,
        )?;
        result.waterplane_area += waterplane_area;
        result.total_volume += part.total_volume;
        result.submerged_volume += part.submerged_volume;
        moment += part.center_of_buoyancy.to_dvec3() * part.submerged_volume;
    }
    if result.submerged_volume > 0. {
        result.submerged_fraction = (result.submerged_volume / result.total_volume) as f32;
        let relative = (moment / result.submerged_volume).sub_to_f32(DVec3::ZERO);
        result.relative_center_of_buoyancy = relative;
        result.center_of_buoyancy =
            P::from_dvec3(position.to_dvec3() + moment / result.submerged_volume);
        finite(valid_pos(result.center_of_buoyancy))?;
    }
    Ok(result)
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
        let mut next = b.head;
        let shapes = ::core::iter::from_fn(|| {
            let slot = self.s.shape(next.take()?);
            Some(slot.map(|sh| {
                next = sh.next;
                sh.data()
            }))
        });
        sample_submerged_shapes(
            b.position,
            b.rotation,
            b.rotation.rotate(b.center),
            shapes,
            surface,
        )
    }

    #[cfg(feature = "articulation")]
    /// Measure all solids attached to one link without waking it.
    pub fn query_articulation_buoyancy(
        &self,
        id: ArticulationLinkId,
        surface: &BuoyancySurface3d<P>,
    ) -> Res<BuoyancyResult3d<P>> {
        let pose = self.articulation_link_pose(id)?;
        let (link, shapes) = self.s.trees.link_solids(id)?;
        sample_submerged_shapes(
            pose.p,
            pose.q,
            pose.q.rotate(link.com),
            shapes.map(Ok),
            surface,
        )
    }

    #[cfg(feature = "articulation")]
    /// Apply lift and implicit current and spin drag at the displaced centroid.
    pub fn apply_articulation_buoyancy(
        &mut self,
        id: ArticulationLinkId,
        surface: &BuoyancySurface3d<P>,
        dt: f32,
    ) -> Res<BuoyancyResult3d<P>> {
        finite(dt.is_finite())?;
        check(dt > 0.)?;
        let mut result = self.query_articulation_buoyancy(id, surface)?;
        let displaced = result.submerged_volume * f64::from(surface.fluid_density);
        if displaced == 0. || self.s.trees.fixed_base(id)? {
            return Ok(result);
        }
        let (body, rigid) = self.link_rigid(id)?;
        let arm = result.relative_center_of_buoyancy - body.rotation.rotate(body.center);
        let relative = rigid.velocity_at(arm) - surface.fluid_velocity;
        let k = displaced * f64::from(dt);
        result.buoyancy_impulse =
            scaled_impulse(self.gravity(), -k * f64::from(surface.buoyancy_scale))?;
        let (j, t) = coupled_drag(
            &rigid,
            arm,
            relative,
            SymMat3::rotate_sym(Mat3::from_quat(body.rotation), body.inertia),
            k * f64::from(surface.linear_drag),
            k * f64::from(surface.angular_drag) * f64::from(body.inv_mass),
            (surface.surface_normal, 0.),
        )?;
        result.linear_drag_impulse = j;
        result.angular_drag_impulse = t;
        let linear = result.buoyancy_impulse + j;
        if self.is_articulation_sleeping(id.0) == Some(true)
            && !areas::wakes_load(
                self.s.config,
                self.gravity() * body.gravity_scale,
                product(linear, rigid.inv_mass) * (1. / dt),
                rigid.inv_i.mul_vec3(arm.cross(linear) + t) * (1. / dt),
                dt,
            )
        {
            return Ok(result);
        }
        if linear != Vec3::ZERO || t != Vec3::ZERO {
            self.apply_articulation_link_impulse(id, result.center_of_buoyancy, linear, t)?;
            result.applied = true;
        }
        Ok(result)
    }

    /// Submit a measured displacement for the next tick, preserving sleeping islands.
    pub fn apply_buoyancy_impulse_from_volume(
        &mut self,
        body: BodyId,
        result: BuoyancyResult3d<P>,
        surface: &BuoyancySurface3d<P>,
        dt: f32,
    ) -> Res<BuoyancyResult3d<P>> {
        self.apply_buoyancy_with_options(
            body,
            result,
            surface,
            dt,
            BuoyancyWakePolicy::PreserveSleep,
            0.,
        )
    }
    /// Submit continuous hydrostatic loads and implicit drag together. Pure drag
    /// is applied immediately. A positive dimensionless
    /// quadratic drag coefficient uses the projected area of the aggregate local bounding box.
    pub fn apply_buoyancy_with_options(
        &mut self,
        body: BodyId,
        mut result: BuoyancyResult3d<P>,
        surface: &BuoyancySurface3d<P>,
        dt: f32,
        wake: BuoyancyWakePolicy,
        quadratic_drag: f32,
    ) -> Res<BuoyancyResult3d<P>> {
        surface.validate()?;
        finite(
            dt.is_finite()
                && quadratic_drag.is_finite()
                && valid_pos(result.center_of_buoyancy)
                && result.submerged_fraction.is_finite()
                && result.relative_center_of_buoyancy.is_finite()
                && result.waterplane_area.is_finite()
                && result.submerged_volume.is_finite()
                && result.total_volume.is_finite(),
        )?;
        check(
            quadratic_drag >= 0.
                && (0.0..=1.0).contains(&result.submerged_fraction)
                && result.waterplane_area >= 0.
                && (0.0..=result.total_volume).contains(&result.submerged_volume),
        )?;
        result.applied = false;
        result.linear_drag_impulse = Vec3::ZERO;
        result.angular_drag_impulse = Vec3::ZERO;
        result.buoyancy_impulse = Vec3::ZERO;
        check(dt > 0.)?;
        let slot = self.s.slot(body)?;
        if slot.body_type() != BodyType::Dynamic
            || slot.set_index == SET_DISABLED
            || (slot.set_index >= FIRST_SLEEPING_SET && wake == BuoyancyWakePolicy::PreserveSleep)
            || result.submerged_volume == 0.
            || surface.fluid_density == 0.
        {
            return Ok(result);
        }
        let b = self.s.sim(slot);
        let arm = result.relative_center_of_buoyancy - b.rotation.rotate(b.center);

        let mut rigid = b.rigid(slot.locked_axes().0);
        if rigid.inv_mass == Vec3::ZERO && rigid.inv_i == SymMat3::ZERO {
            return Ok(result);
        }
        rigid.state = self.s.state(slot);
        let displaced = surface.fluid_density as f64 * result.submerged_volume;
        let mass_dt = displaced * dt as f64;
        let force = scaled_impulse(
            self.gravity(),
            -displaced * surface.buoyancy_scale as f64 * b.gravity_scale as f64,
        )?;
        let moment = arm.cross(force);
        result.buoyancy_impulse = scaled_impulse(force, dt as f64)?;
        let point = rigid.velocity_at(arm) - surface.fluid_velocity;
        let normal = surface.surface_normal;
        // The pressure derivative contributes k_h dt² to the normal
        // impulse row. Entering water also accelerates newly displaced
        // fluid (dynamic pressure on the cut, only on entry).
        let entry = max_f32(-point.dot(normal), 0.);
        let g = self.gravity().dot(normal).abs() * b.gravity_scale.abs() * surface.buoyancy_scale;
        let normal_drag = result.waterplane_area
            * f64::from(surface.fluid_density)
            * f64::from(dt)
            * (f64::from(g) * f64::from(dt)
                + 0.5 * f64::from(surface.linear_drag) * f64::from(entry));
        let original = rigid;
        if b.inv_mass > 0.
            && (surface.linear_drag > 0.
                || surface.angular_drag > 0.
                || quadratic_drag > 0.
                || normal_drag > 0.)
        {
            if force != Vec3::ZERO {
                // Combine accelerations before rounding the velocity update so
                // a neutrally buoyant body retains its exact zero velocity.
                rigid.state.lin_vel += mask(
                    (force * b.inv_mass + self.gravity() * b.gravity_scale) * dt,
                    slot.locked_axes().0,
                );
                rigid.state.ang_vel += rigid.inv_i.mul_vec3(moment) * dt;
            }
            let v = rigid.velocity_at(arm) - surface.fluid_velocity;
            let spin = rigid.state.ang_vel;
            let inertia = SymMat3::rotate_sym(Mat3::from_quat(b.rotation), b.inertia);
            let mut linear = mass_dt * surface.linear_drag as f64;
            if quadratic_drag > 0. {
                let mut cursor = b.head;
                let mut bounds = Aabb3::EMPTY;
                while let Some(id) = cursor {
                    let sh = self.s.shape(id)?;
                    cursor = sh.next;
                    let d = sh.data();
                    if d.is_sensor
                        || d.shape.is_concave()
                        || d.shape.is_empty()
                        || matches!(d.shape.baked(), Shape3d::HalfSpace(_))
                    {
                        continue;
                    }
                    bounds = bounds.union(d.shape.compute_aabb(d.local_transform));
                }
                if bounds != Aabb3::EMPTY {
                    let size = bounds.max - bounds.min;
                    let u = b.rotation.inv_rotate(point).abs();
                    let area_speed =
                        u.dot(Vec3::new(size.y * size.z, size.z * size.x, size.x * size.y));
                    linear += 0.5
                        * surface.fluid_density as f64
                        * dt as f64
                        * quadratic_drag as f64
                        * area_speed as f64
                        * result.submerged_volume
                        / result.total_volume;
                }
            }
            let (j, torque) = coupled_drag(
                &rigid,
                arm,
                v,
                inertia,
                linear,
                mass_dt * b.inv_mass as f64 * surface.angular_drag as f64,
                (normal, normal_drag),
            )?;
            let mut scale = drag_scale(&rigid, arm, v, spin, j, torque)?;
            // Preflight in submission order. Back off on rounding overshoot,
            // leaving drag zero if neither candidate is passive.
            for _ in 0..2 {
                let linear = scaled_impulse(j, scale)?;
                let angular = scaled_impulse(torque, scale)?;
                let mut trial = rigid;
                trial.impulse(arm, linear);
                trial.state.ang_vel += trial.inv_i.mul_vec3(angular);
                // The external current can perform work against a mooring.
                // drag_scale already uses the projected free-DOF response.
                if passive(
                    &rigid,
                    &trial,
                    surface.fluid_velocity,
                    b.inv_mass,
                    inertia,
                    linear,
                ) {
                    result.linear_drag_impulse = linear;
                    result.angular_drag_impulse = angular;
                    rigid = trial;
                    break;
                }
                scale *= 0.5;
            }
        }
        let mut total_force = b.force + force;
        let mut total_torque = b.torque + moment;
        if force != Vec3::ZERO {
            // Distribute the correction across the same substeps as the load.
            rigid = original;
            total_force += result.linear_drag_impulse * (1. / dt);
            total_torque +=
                (arm.cross(result.linear_drag_impulse) + result.angular_drag_impulse) * (1. / dt);
        }
        finite(
            total_force.is_finite()
                && total_torque.is_finite()
                && rigid.state.lin_vel.is_finite()
                && rigid.state.ang_vel.is_finite(),
        )?;
        result.applied = result.linear_drag_impulse != Vec3::ZERO
            || result.angular_drag_impulse != Vec3::ZERO
            || force != Vec3::ZERO;
        if result.applied {
            if slot.set_index >= FIRST_SLEEPING_SET {
                let dv = product(total_force - b.force, rigid.inv_mass)
                    + (rigid.state.lin_vel - original.state.lin_vel) * (1. / dt);
                let dw = rigid.inv_i.mul_vec3(total_torque - b.torque)
                    + (rigid.state.ang_vel - original.state.ang_vel) * (1. / dt);
                if !areas::wakes_load(self.s.config, self.gravity() * b.gravity_scale, dv, dw, dt) {
                    result.applied = false;
                    return Ok(result);
                }
                self.wake_body(body)?;
            }
            let slot = self.s.slot(body)?;
            let sim = self.s.sim_mut(slot);
            sim.force = total_force.flush_subnormal();
            sim.torque = total_torque.flush_subnormal();
            rigid.state.lin_vel = rigid.state.lin_vel.flush_subnormal();
            rigid.state.ang_vel = rigid.state.ang_vel.flush_subnormal();
            self.s.sets.awake_set.states[slot.local_index as usize] = rigid.state;
        }
        Ok(result)
    }

    /// Queries the displaced volume and applies the corresponding hydrostatic and drag impulses.
    pub fn apply_buoyancy_impulse(
        &mut self,
        body: BodyId,
        surface: &BuoyancySurface3d<P>,
        dt: f32,
    ) -> Res<BuoyancyResult3d<P>> {
        let sample = self.query_buoyancy(body, surface)?;
        self.apply_buoyancy_impulse_from_volume(body, sample, surface, dt)
    }
}
