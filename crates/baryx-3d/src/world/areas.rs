//! Host-owned persistent force volumes.
use super::*;
use ::core::cmp::Reverse;
use buoyancy::{coupled_drag, drag_scale, scaled_impulse};
use explosion::projected_area_3d;

/// Stable within an area system and its rollback history.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct PhysicsAreaId(pub u32);

/// Local volume used for exact overlap queries against solid dynamic fixtures.
#[derive(Clone, Debug)]
pub enum PhysicsAreaShape3d {
    /// Centered box.
    Box {
        /// Positive half sizes in metres.
        half_extents: Vec3,
    },
    /// Centered ball.
    Sphere {
        /// Radius in metres.
        radius: f32,
    },
    /// Swept ball between local endpoints.
    Capsule {
        /// First cap center.
        a: Vec3,
        /// Second cap center.
        b: Vec3,
        /// Radius in metres.
        radius: f32,
    },
    /// Cylinder along local Y.
    Cylinder {
        /// Distance to either cap.
        half_height: f32,
        /// Radius in metres.
        radius: f32,
    },
    /// Any finite, nonempty convex query shape, including a cooked hull.
    Shape(Shape3d),
}

impl PhysicsAreaShape3d {
    fn geometry(&self) -> Res<Shape3d> {
        Ok(match *self {
            Self::Box { half_extents } => Shape3d::Box(Box3d::try_new(half_extents)?),
            Self::Sphere { radius } => Shape3d::Sphere(Sphere3d::try_new(radius)?),
            Self::Capsule { a, b, radius } => {
                Shape3d::Capsule(Capsule3d::try_from_segment(a, b, radius)?)
            }
            Self::Cylinder {
                half_height,
                radius,
            } => Shape3d::Cylinder(Cylinder3d::try_new(half_height, radius)?),
            Self::Shape(ref s) => s.clone(),
        })
    }
}

/// Gravity composition in world axes. The first override replaces scaled world
/// gravity. All admitted additive and point fields stack on that base.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AreaGravityMode3d {
    /// Leave gravity alone.
    #[default]
    Inherit,
    /// Absolute acceleration in m/s², including zero for weightlessness.
    Override(Vec3),
    /// Extra acceleration in m/s².
    Additive(Vec3),
    /// Inverse-square attraction, zero exactly at the center.
    PointGravity {
        /// Attraction center in area coordinates.
        center_local: Vec3,
        /// Acceleration at the reference radius, before clamping.
        acceleration: f32,
        /// Positive reference radius in metres.
        falloff_radius: f32,
        /// Upper bound in m/s².
        max_acceleration: f32,
    },
}

/// Quadratic aerodynamic drag in world axes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AreaWind3d {
    /// Mean air velocity in m/s.
    pub velocity: Vec3,
    /// Air density in kg/m³.
    pub air_density: f32,
    /// Dimensionless drag multiplier.
    pub drag_coefficient: f32,
    /// Sinusoidal velocity amplitude in m/s, with a period of 256 world ticks.
    pub gust_amplitude: Vec3,
}

/// A free surface active for fixtures overlapping the area volume.
/// Each overlapping fixture is clipped against the free surface. At the sides
/// and bottom of the area, the overlap test gates the entire fixture sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaBuoyancy3d {
    /// Fluid density in kg/m³.
    pub fluid_density: f32,
    /// Point drag coefficient.
    pub linear_drag: f32,
    /// Spin drag coefficient.
    pub angular_drag: f32,
    /// Quadratic drag coefficient based on projected fixture area.
    pub quadratic_drag: f32,
    /// World-space current in m/s.
    pub fluid_velocity: Vec3,
    /// Local unit normal pointing out of the fluid.
    pub surface_normal: Vec3,
    /// Signed distance along the normal from the area origin, in metres.
    pub surface_offset_local: f32,
}

impl Default for AreaBuoyancy3d {
    fn default() -> Self {
        Self {
            fluid_density: 1000.,
            linear_drag: 0.,
            angular_drag: 0.,
            quadratic_drag: 0.,
            fluid_velocity: Vec3::ZERO,
            surface_normal: Vec3::Y,
            surface_offset_local: 0.,
        }
    }
}

/// Persistent volume descriptor. By default a unit-radius sphere with no loads.
#[derive(Clone, Debug)]
pub struct PhysicsAreaDesc3d<P = Vec3> {
    /// Area frame in world coordinates.
    pub pose: BodyPose3d<P>,
    /// Local overlap geometry.
    pub shape: PhysicsAreaShape3d,
    /// Bilateral collision masks.
    pub filter: CollisionFilter,
    /// Higher priorities are considered first, ties by ascending ID.
    pub priority: i32,
    /// Suppress strictly lower priorities on each overlapping body.
    pub exclusive: bool,
    /// Disabled areas retain their ID and pose.
    pub enabled: bool,
    /// Gravity contribution.
    pub gravity: AreaGravityMode3d,
    /// Constant world force in newtons per body.
    pub linear_force: Vec3,
    /// Additional translational damping rate in 1/s.
    pub linear_damping: f32,
    /// Additional rotational damping rate in 1/s.
    pub angular_damping: f32,
    /// Optional air flow.
    pub wind: Option<AreaWind3d>,
    /// Optional bounded fluid.
    pub buoyancy: Option<AreaBuoyancy3d>,
    /// Application metadata.
    pub user_data: u64,
}

impl<P: Default> Default for PhysicsAreaDesc3d<P> {
    fn default() -> Self {
        Self {
            pose: BodyPose3d::new(P::default(), Quat::IDENTITY),
            shape: PhysicsAreaShape3d::Sphere { radius: 1. },
            filter: CollisionFilter::ALL,
            priority: 0,
            exclusive: false,
            enabled: true,
            gravity: AreaGravityMode3d::Inherit,
            linear_force: Vec3::ZERO,
            linear_damping: 0.,
            angular_damping: 0.,
            wind: None,
            buoyancy: None,
            user_data: 0,
        }
    }
}

fn nonnegative(values: &[f32]) -> Res {
    finite(values.iter().all(|x| x.is_finite()))?;
    check(values.iter().all(|&x| x >= 0.))
}

impl<P: WorldPos3> PhysicsAreaDesc3d<P> {
    fn validate_pose(&self, pose: BodyPose3d<P>) -> Res {
        finite(valid_pos(pose.p))?;
        let shape = self.shape.geometry()?;
        let bounds = pose
            .p
            .conservative_world_aabb(shape.compute_aabb(Transform3 {
                p: Vec3::ZERO,
                q: pose.q,
            }));
        finite(bounds.min.is_finite() && bounds.max.is_finite())?;
        if let Some(water) = self.buoyancy {
            finite(valid_pos(pose.p.add_f32(
                pose.q.rotate(water.surface_normal) * water.surface_offset_local,
            )))?;
        }
        Ok(())
    }

    fn validate(&mut self) -> Res {
        let shape = self.shape.geometry()?;
        shape.validate()?;
        check(
            !shape.is_concave()
                && !shape.is_empty()
                && !matches!(shape.baked(), Shape3d::HalfSpace(_)),
        )?;
        self.pose.q = rotation(self.pose.q)?;
        finite(self.linear_force.is_finite())?;
        nonnegative(&[self.linear_damping, self.angular_damping])?;
        match self.gravity {
            AreaGravityMode3d::Inherit => (),
            AreaGravityMode3d::Additive(v) | AreaGravityMode3d::Override(v) => {
                finite(v.is_finite())?
            }
            AreaGravityMode3d::PointGravity {
                center_local,
                acceleration,
                falloff_radius,
                max_acceleration,
            } => {
                finite(center_local.is_finite())?;
                nonnegative(&[acceleration, falloff_radius, max_acceleration])?;
                check(falloff_radius > 0.)?;
            }
        }
        if let Some(w) = self.wind {
            finite(w.velocity.is_finite() && w.gust_amplitude.is_finite())?;
            nonnegative(&[w.air_density, w.drag_coefficient])?;
        }
        if let Some(w) = self.buoyancy {
            finite(w.fluid_velocity.is_finite() && w.surface_offset_local.is_finite())?;
            FluidPlane3d::try_new(DVec3::ZERO, w.surface_normal)?;
            nonnegative(&[
                w.fluid_density,
                w.linear_drag,
                w.angular_drag,
                w.quadratic_drag,
            ])?;
        }
        self.validate_pose(self.pose)
    }
}

/// Reusable rollback slot including the ID cursor. Scratch is never captured.
#[derive(Clone, Default)]
pub struct PhysicsAreaState3d<P: WorldPos3 = Vec3> {
    areas: Vec<(PhysicsAreaId, PhysicsAreaDesc3d<P>)>,
    next: u32,
}

/// Persistent force volumes evaluated once before each world step. Reuse the
/// system and command buffers to retain their high-water capacities.
#[derive(Default)]
pub struct PhysicsAreaSystem3d<P: WorldPos3 = Vec3> {
    state: PhysicsAreaState3d<P>,
    shapes: Vec<ShapeId>,
    hits: Vec<AreaHit>,
    loads: Vec<(BodyId, Vec3, Vec3)>,
}

/// Persistent volumes for a double-precision position world.
#[cfg(feature = "f64-world")]
pub type PhysicsAreaSystem3dF64 = PhysicsAreaSystem3d<DVec3>;

type AreaHit = (BodyId, usize, ShapeId);

impl<P: WorldPos3> PhysicsAreaSystem3d<P> {
    /// Create an empty system.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserve space for area descriptors.
    pub fn with_capacity(cap: usize) -> Self {
        let mut system = Self::new();
        let _ = system.state.areas.try_reserve(cap);
        system
    }

    /// Validate and insert a volume in evaluation order.
    pub fn add_area(&mut self, mut desc: PhysicsAreaDesc3d<P>) -> Res<PhysicsAreaId> {
        desc.validate()?;
        let id = PhysicsAreaId(self.state.next);
        let next = self
            .state
            .next
            .checked_add(1)
            .ok_or(PhysicsError::CapacityExceeded)?;
        let areas = &mut self.state.areas;
        areas
            .try_reserve(1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let index = areas
            .partition_point(|(key, a)| (Reverse(a.priority), *key) < (Reverse(desc.priority), id));
        areas.insert(index, (id, desc));
        self.state.next = next;
        Ok(id)
    }

    fn index(&self, id: PhysicsAreaId) -> Res<usize> {
        self.state
            .areas
            .iter()
            .position(|(key, _)| *key == id)
            .ok_or(BAD)
    }

    /// Remove a volume without reusing its ID.
    pub fn remove_area(&mut self, id: PhysicsAreaId) -> Res {
        self.state.areas.remove(self.index(id)?);
        Ok(())
    }

    /// Validate and replace the descriptor, retaining its ID.
    pub fn set_area_desc(&mut self, id: PhysicsAreaId, mut desc: PhysicsAreaDesc3d<P>) -> Res {
        let index = self.index(id)?;
        desc.validate()?;
        let areas = &mut self.state.areas;
        areas.remove(index);
        let index = areas.partition_point(|(key, area)| {
            (Reverse(area.priority), *key) < (Reverse(desc.priority), id)
        });
        areas.insert(index, (id, desc));
        Ok(())
    }

    /// Validate and replace the area frame atomically.
    pub fn set_area_pose(&mut self, id: PhysicsAreaId, mut pose: BodyPose3d<P>) -> Res {
        let index = self.index(id)?;
        let area = &mut self.state.areas[index].1;
        pose.q = rotation(pose.q)?;
        area.validate_pose(pose)?;
        area.pose = pose;
        Ok(())
    }

    /// Enable or disable an existing volume.
    pub fn set_area_enabled(&mut self, id: PhysicsAreaId, enabled: bool) -> Res {
        let index = self.index(id)?;
        self.state.areas[index].1.enabled = enabled;
        Ok(())
    }

    /// Look up an existing volume.
    pub fn area(&self, id: PhysicsAreaId) -> Option<&PhysicsAreaDesc3d<P>> {
        Some(&self.state.areas[self.index(id).ok()?].1)
    }

    /// Number of registered volumes, including disabled ones.
    pub fn area_count(&self) -> usize {
        self.state.areas.len()
    }

    /// Remove all areas, retaining capacity and invalidating their handles.
    pub fn clear(&mut self) {
        self.state.areas.clear();
    }

    /// Subtract the same origin shift as the world, including disabled areas.
    pub fn shift_origin(&mut self, delta: P) -> Res {
        finite(valid_pos(delta))?;
        let shift = |p: P| P::from_dvec3(host::subtract(p.to_dvec3(), delta.to_dvec3()));
        for (_, area) in &self.state.areas {
            area.validate_pose(BodyPose3d::new(shift(area.pose.p), area.pose.q))?;
        }
        for (_, area) in &mut self.state.areas {
            area.pose.p = shift(area.pose.p);
        }
        Ok(())
    }

    /// Capture descriptors and ID sequence into a reusable slot.
    pub fn capture_state(&self, out: &mut PhysicsAreaState3d<P>) {
        out.areas.clone_from(&self.state.areas);
        out.next = self.state.next;
    }

    /// Restore a previously captured slot, retaining evaluation scratch.
    pub fn restore_state(&mut self, state: &PhysicsAreaState3d<P>) -> Res {
        self.state
            .areas
            .try_reserve(state.areas.len().saturating_sub(self.state.areas.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.state.areas.clone_from(&state.areas);
        self.state.next = state.next;
        Ok(())
    }

    /// Accumulate area forces and torques for the next step. Returns the number
    /// of bodies receiving a load. A sleeping body receives loads only if their
    /// predicted change in linear or angular speed exceeds its sleep threshold.
    pub fn apply(&mut self, world: &mut World3dCore<P>, dt: f32) -> Res<usize> {
        self.evaluate(world, world.gravity(), dt)?;
        for &(id, _, _) in &self.loads {
            world.preflight_wake(id)?;
        }
        for &(id, force, torque) in &self.loads {
            if force != Vec3::ZERO {
                world.apply_force(id, force)?;
            }
            if torque != Vec3::ZERO {
                world.apply_torque(id, torque)?;
            }
        }
        Ok(self.loads.len())
    }

    /// Append the same loads as [Self::apply] in body-handle order. Pass the
    /// gravity that will be used for the next step and reuse the command buffer
    /// across ticks. The query view and command submission must refer to the
    /// same world state for bit-exact equivalence to direct application.
    pub fn evaluate_to_commands(
        &mut self,
        query: &QueryView3d<'_, P>,
        world_gravity: Vec3,
        dt: f32,
        commands: &mut CommandBuffer3d<P>,
    ) -> Res<usize> {
        self.evaluate(query, world_gravity, dt)?;
        for &(id, force, torque) in &self.loads {
            if force != Vec3::ZERO {
                commands.push(id, BodyWrite3d::Force(force));
            }
            if torque != Vec3::ZERO {
                commands.push(id, BodyWrite3d::Torque(torque));
            }
        }
        Ok(self.loads.len())
    }

    fn evaluate(&mut self, world: &World3dCore<P>, gravity: Vec3, dt: f32) -> Res {
        finite(gravity.is_finite() && dt.is_finite())?;
        check(dt > 0.)?;
        self.hits.clear();
        self.loads.clear();
        for (index, (_, area)) in self.state.areas.iter().enumerate() {
            if !area.enabled {
                continue;
            }
            let filter = QueryFilter3d {
                body_types: 1 << BodyType::Dynamic as u8,
                sensor_mode: SensorMode::Exclude,
                ..QueryFilter3d::from(area.filter)
            };
            world.overlap_shape(&area.shape.geometry()?, area.pose, filter, &mut self.shapes)?;
            for &shape in &self.shapes {
                self.hits.push((world.s.shape(shape)?.owner, index, shape));
            }
        }
        self.hits.sort_unstable();
        self.hits.dedup();
        for hits in self.hits.chunk_by(|a, b| a.0 == b.0) {
            let id = hits[0].0;
            let slot = world.s.editable(id)?;
            let body = world.s.sim(slot);
            let mut rigid = body.rigid(slot.locked_axes().0);
            if rigid.inv_mass == Vec3::ZERO && rigid.inv_i == SymMat3::ZERO {
                continue;
            }
            rigid.state = world.s.state(slot);
            let (force, torque) =
                body_load(world, body, rigid, hits, &self.state.areas, gravity, dt)?;
            if force == Vec3::ZERO && torque == Vec3::ZERO {
                continue;
            }
            let dv = product(force, rigid.inv_mass);
            let dw = rigid.inv_i.mul_vec3(torque);
            finite(dv.is_finite() && dw.is_finite())?;
            if slot.set_index >= FIRST_SLEEPING_SET {
                let below = |v: Vec3, limit: f32| {
                    let delta = v.to_dvec3() * f64::from(dt);
                    delta.length_squared() <= f64::from(limit) * f64::from(limit)
                };
                if below(dv, world.s.config.sleep_linear_threshold)
                    && below(dw, world.s.config.sleep_angular_threshold)
                {
                    continue;
                }
            }
            finite((body.force + force).is_finite() && (body.torque + torque).is_finite())?;
            self.loads.push((id, force, torque));
        }
        Ok(())
    }
}

fn point_gravity<P: WorldPos3>(
    pose: BodyPose3d<P>,
    body: &BodySim3d<P>,
    center_local: Vec3,
    acceleration: f32,
    radius: f32,
    limit: f32,
) -> DVec3 {
    // Keep local offsets separate from world positions until after subtraction.
    let delta = host::subtract(pose.p.to_dvec3(), body.position.to_dvec3())
        + pose.q.rotate(center_local).to_dvec3()
        - body.rotation.rotate(body.center).to_dvec3();
    let distance_sq = delta.length_squared();
    if distance_sq == 0. {
        return DVec3::ZERO;
    }
    let distance = sqrt_f64(distance_sq);
    let ratio = f64::from(radius) / distance;
    let magnitude = min_f64(f64::from(acceleration) * ratio * ratio, f64::from(limit));
    delta * (magnitude / distance)
}

fn body_load<P: WorldPos3>(
    world: &World3dCore<P>,
    body: &BodySim3d<P>,
    rigid: Rigid,
    hits: &[AreaHit],
    areas: &[(PhysicsAreaId, PhysicsAreaDesc3d<P>)],
    gravity: Vec3,
    dt: f32,
) -> Res<(Vec3, Vec3)> {
    let groups = hits.chunk_by(|a, b| a.1 == b.1);
    let mut exclusive = i32::MIN;
    let baseline = gravity * body.gravity_scale;
    let mut gravity_base = None;
    let mut extra_gravity = DVec3::ZERO;
    let mut force = DVec3::ZERO;
    let mut linear_damping = 0.;
    let mut angular_damping = 0.;
    for group in groups.clone() {
        let area = &areas[group[0].1].1;
        if area.priority < exclusive {
            break;
        }
        if area.exclusive {
            exclusive = area.priority;
        }
        match area.gravity {
            AreaGravityMode3d::Inherit => (),
            AreaGravityMode3d::Override(g) => {
                gravity_base.get_or_insert(g);
            }
            AreaGravityMode3d::Additive(g) => extra_gravity += g.to_dvec3(),
            AreaGravityMode3d::PointGravity {
                center_local,
                acceleration,
                falloff_radius,
                max_acceleration,
            } => {
                extra_gravity += point_gravity(
                    area.pose,
                    body,
                    center_local,
                    acceleration,
                    falloff_radius,
                    max_acceleration,
                );
            }
        }
        force += area.linear_force.to_dvec3();
        linear_damping += f64::from(area.linear_damping);
        angular_damping += f64::from(area.angular_damping);
    }
    let base = gravity_base.unwrap_or(baseline).to_dvec3();
    let effective_gravity = base + extra_gravity;
    let mass = 1. / f64::from(body.inv_mass);
    force += (base - baseline.to_dvec3() + extra_gravity) * mass;

    let dt = f64::from(dt);
    let mut drag = BodyDrag {
        rigid,
        inertia: SymMat3::rotate_sym(Mat3::from_quat(body.rotation), body.inertia),
        dt,
        force: DVec3::ZERO,
        torque: DVec3::ZERO,
    };
    if linear_damping > 0. || angular_damping > 0. {
        let decay = |rate: f64| {
            let x = dt * rate;
            // Avoid cancellation in 1 - exp(-x) for very small rates.
            if x < 1e-4 {
                x * (1. - 0.5 * x)
            } else {
                f64::from(1. - exp(-x as f32))
            }
        };
        let j = scaled_impulse(rigid.state.lin_vel, -mass * decay(linear_damping))?;
        let t = scaled_impulse(
            drag.inertia.mul_vec3(rigid.state.ang_vel),
            -decay(angular_damping),
        )?;
        drag.add(j, t);
    }
    for group in groups {
        let area = &areas[group[0].1].1;
        if area.priority < exclusive {
            break;
        }
        if let Some(wind) = area.wind
            && wind.air_density > 0.
            && wind.drag_coefficient > 0.
        {
            wind_drag(world, body, &mut drag, group, wind)?;
        }
        if let Some(water) = area.buoyancy
            && water.fluid_density > 0.
        {
            let (lift, moment) = water_load(
                world,
                body,
                &mut drag,
                group,
                area.pose,
                water,
                effective_gravity,
            )?;
            force += lift;
            // Hydrostatic torque does not change the drag predictor.
            drag.torque += moment;
        }
    }
    let force = (force + drag.force)
        .sub_to_f32(DVec3::ZERO)
        .flush_subnormal();
    let torque = drag.torque.sub_to_f32(DVec3::ZERO).flush_subnormal();
    finite(
        force.is_finite()
            && torque.is_finite()
            && drag.rigid.state.lin_vel.is_finite()
            && drag.rigid.state.ang_vel.is_finite(),
    )?;
    Ok((force, torque))
}

// Feed the free-DOF response of each drag impulse into the next one, so
// stacked passive damping does not sum several full velocity corrections.
struct BodyDrag {
    rigid: Rigid,
    inertia: SymMat3,
    dt: f64,
    force: DVec3,
    torque: DVec3,
}

impl BodyDrag {
    fn add(&mut self, impulse: Vec3, angular_impulse: Vec3) {
        self.force += impulse.to_dvec3() * (1. / self.dt);
        self.torque += angular_impulse.to_dvec3() * (1. / self.dt);
        self.rigid.impulse(Vec3::ZERO, impulse);
        self.rigid.state.ang_vel += self.rigid.inv_i.mul_vec3(angular_impulse);
    }
}

fn wind_drag<P: WorldPos3>(
    world: &World3dCore<P>,
    body: &BodySim3d<P>,
    drag: &mut BodyDrag,
    hits: &[AreaHit],
    wind: AreaWind3d,
) -> Res {
    let phase = (world.s.tick % 256) as f32 * (::core::f32::consts::TAU / 256.);
    let flow = wind.velocity + wind.gust_amplitude * sin(phase) - drag.rigid.state.lin_vel;
    finite(flow.is_finite())?;
    let speed = sqrt_f64(flow.to_dvec3().length_squared());
    if speed == 0. {
        return Ok(());
    }
    let direction = scaled_impulse(flow, 1. / speed)?;
    let mut area = 0.;
    for &(_, _, id) in hits {
        let desc = world.s.shape(id)?.data();
        let rotation = body.rotation * desc.local_transform.q;
        area += f64::from(projected_area_3d(
            &desc.shape,
            rotation.inv_rotate(direction),
        ));
    }
    let k = 0.5
        * f64::from(wind.air_density)
        * f64::from(wind.drag_coefficient)
        * area
        * speed
        * drag.dt;
    // Backward-Euler response with the drag coefficient frozen at the start
    // of the sample. The free axes cannot overshoot the air velocity.
    let j = scaled_impulse(flow, k / (1. + k * f64::from(body.inv_mass)))?;
    drag.add(j, Vec3::ZERO);
    Ok(())
}

fn water_load<P: WorldPos3>(
    world: &World3dCore<P>,
    body: &BodySim3d<P>,
    drag: &mut BodyDrag,
    hits: &[AreaHit],
    pose: BodyPose3d<P>,
    water: AreaBuoyancy3d,
    gravity: DVec3,
) -> Res<(DVec3, DVec3)> {
    let normal = pose.q.rotate(water.surface_normal).normalize_or_zero();
    // Work in the body's local world-aligned frame so a small surface offset
    // survives even far from the world origin.
    let surface = host::subtract(pose.p.to_dvec3(), body.position.to_dvec3())
        + normal.to_dvec3() * f64::from(water.surface_offset_local);
    let mut volume = 0.;
    let mut waterplane = 0.;
    let mut moment = DVec3::ZERO;
    for &(_, _, id) in hits {
        let desc = world.s.shape(id)?.data();
        let (part, cut) = geom::submerged::submerged_volume_and_waterplane_relative_3d(
            &desc.shape,
            DVec3::ZERO,
            Transform3 {
                p: body.rotation.rotate(desc.local_transform.p),
                q: body.rotation * desc.local_transform.q,
            },
            surface,
            normal,
        )?;
        volume += part.submerged_volume;
        waterplane += cut;
        moment += part.center_of_buoyancy.to_dvec3() * part.submerged_volume;
    }
    if volume == 0. {
        return Ok((DVec3::ZERO, DVec3::ZERO));
    }
    let arm = (moment * (1. / volume)).sub_to_f32(DVec3::ZERO) - body.rotation.rotate(body.center);
    let density = f64::from(water.fluid_density);
    let displaced = density * volume;
    let lift = gravity * -displaced;
    let moment = arm.to_dvec3().cross(lift);
    let relative = drag.rigid.velocity_at(arm) - water.fluid_velocity;
    let spin = drag.rigid.state.ang_vel;
    let speed = sqrt_f64(relative.to_dvec3().length_squared());
    let mass_dt = displaced * drag.dt;
    let mut linear = mass_dt * f64::from(water.linear_drag);
    if water.quadratic_drag > 0. && speed > 0. {
        let direction = scaled_impulse(relative, 1. / speed)?;
        for &(_, _, id) in hits {
            let desc = world.s.shape(id)?.data();
            let rotation = body.rotation * desc.local_transform.q;
            let area = projected_area_3d(&desc.shape, rotation.inv_rotate(direction));
            linear +=
                0.5 * density * drag.dt * f64::from(water.quadratic_drag) * f64::from(area) * speed;
        }
    }
    let angular = mass_dt * f64::from(body.inv_mass) * f64::from(water.angular_drag);
    let entry = f64::from(max_f32(-relative.dot(normal), 0.));
    let normal_drag = waterplane
        * density
        * drag.dt
        * (gravity.dot(normal.to_dvec3()).abs() * drag.dt
            + 0.5 * f64::from(water.linear_drag) * entry);
    if linear > 0. || angular > 0. || normal_drag > 0. {
        let (j, t) = coupled_drag(
            &drag.rigid,
            arm,
            relative,
            drag.inertia,
            linear,
            angular,
            (normal, normal_drag),
        )?;
        let scale = drag_scale(&drag.rigid, arm, relative, spin, j, t)?;
        let j = scaled_impulse(j, scale)?;
        let t = scaled_impulse(t, scale)?;
        drag.add(j, arm.cross(j) + t);
    }
    Ok((lift, moment))
}
