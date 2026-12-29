//! Chassis setup, aerodynamic loads and assists.
use super::*;
#[derive(Clone, Copy)]
pub(super) struct ChassisAssistLoads<P> {
    drag: Vec3,
    downforce: Option<(Vec3, P)>,
    self_righting_torque: Vec3,
}

impl<P: WorldPos3> ChassisAssistLoads<P> {
    const fn none() -> Self {
        Self {
            drag: Vec3::ZERO,
            downforce: None,
            self_righting_torque: Vec3::ZERO,
        }
    }

    pub(super) fn apply(&self, world: &mut World3dCore<P>, chassis: BodyId) -> Result {
        if self.drag != Vec3::ZERO {
            world.apply_force(chassis, self.drag)?;
        }
        if let Some((downforce, cp)) = self.downforce {
            world.apply_force_at_point(chassis, downforce, cp)?;
        }
        if self.self_righting_torque != Vec3::ZERO {
            world.apply_torque(chassis, self.self_righting_torque)?;
        }
        Ok(())
    }
}

pub(super) fn has_damped_support<P: WorldPos3>(
    world: &World3dCore<P>,
    chassis: BodyId,
    pose: BodyPose3d<P>,
    desc: &VehicleDesc3d,
    frame: &Frame<P>,
) -> Result<bool> {
    let dt = frame.drive.dt;
    for (i, d) in desc.wheels.iter().enumerate() {
        let w = frame.wheels[i];
        if !w.grounded {
            continue;
        }
        let point = d
            .force_point
            .map_or(w.contact_point, |p| pose.p.add_f32(pose.q.rotate(p)));
        let v = world.try_velocity_at_point(chassis, point)?
            - patch::support_velocity(world, &w, w.contact_point, dt)?;
        let speed = v.dot(w.contact_normal);
        let c = frame.corners[i];
        let damper = if speed < 0. { c.bump } else { c.rebound };
        let load = w.suspension_force - damper * speed;
        finite(load.is_finite())?;
        if load > 0. {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn compute_chassis_assists<P: WorldPos3>(
    world: &World3dCore<P>,
    chassis: BodyId,
    pose: BodyPose3d<P>,
    vertical: Vec3,
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
    input: VehicleInput,
) -> Result<(ChassisAssistLoads<P>, bool)> {
    let mass = frame.setup.chassis;
    let dt = frame.drive.dt;
    let air = desc.air_control.enabled && !has_damped_support(world, chassis, pose, desc, frame)?;
    let aero_on = desc.aero.is_enabled();
    let sr_on = desc.self_righting.is_enabled();
    if !aero_on && !sr_on && !air && desc.surface_table.is_none() {
        return Ok((ChassisAssistLoads::none(), false));
    }
    let (lin_vel, ang_vel) = world
        .body_velocity(chassis)
        .ok_or(PhysicsError::InvalidHandle)?;
    let mut loads = ChassisAssistLoads::none();
    let mut wake = false;
    if aero_on {
        let aero = desc.aero;
        let q = 0.5 * f64::from(aero.air_density) * f64::from(aero.frontal_area);
        if aero.drag_coefficient > 0.0 {
            let speed = f64::from(lin_vel.length());
            if speed > 0.0 {
                // Implicitly stabilized quadratic drag:
                // f_eff = f_raw / (1 + f_raw * dt * inv_mass / speed),
                // so drag asymptotically brakes velocity toward 0 without reversing or adding KE.
                let k_drag = q * f64::from(aero.drag_coefficient);
                let inv_mass = f64::from(max_f32(
                    mass.linear.x,
                    max_f32(mass.linear.y, mass.linear.z),
                ));
                let coeff = (k_drag * speed) / (1.0 + k_drag * speed * f64::from(dt) * inv_mass);
                let drag = -lin_vel * (coeff as f32);
                finite(drag.length_squared().is_finite())?;
                if drag != Vec3::ZERO {
                    loads.drag = drag;
                }
            }
        }
        if aero.downforce_coefficient > 0.0 {
            let forward = pose.q.rotate(Vec3::Z);
            let up = pose.q.rotate(Vec3::Y);
            let v_fwd = f64::from(lin_vel.dot(forward));
            let mag = (q * f64::from(aero.downforce_coefficient) * v_fwd * v_fwd) as f32;
            finite(mag.is_finite())?;
            if mag > 0.0 {
                let downforce = -up * mag;
                finite(downforce.length_squared().is_finite())?;
                let cp = pose.p.add_f32(pose.q.rotate(aero.pressure_center_local));
                loads.downforce = Some((downforce, cp));
            }
        }
    }
    if sr_on {
        let sr = desc.self_righting;
        let up = pose.q.rotate(Vec3::Y);
        let cross = up.cross(vertical);
        let tilt = atan2(cross.length(), up.dot(vertical));
        if tilt > sr.trigger_angle && lin_vel.length() <= sr.max_speed {
            let axis = if cross.length_squared() > 1.0e-6 {
                cross.normalize_or_zero()
            } else {
                let roll = pose.q.rotate(Vec3::Z);
                if roll.length_squared() > 1.0e-6 {
                    roll.normalize_or_zero()
                } else {
                    Vec3::Z
                }
            };
            let strength = clamp_f32((tilt - sr.trigger_angle) / 0.35, 0.25, 1.0);
            let spin = ang_vel.dot(axis);
            let torque_mag = clamp_f32(
                sr.torque * strength - sr.damping * spin,
                -sr.torque,
                sr.torque,
            );
            let torque = axis * torque_mag;
            finite(torque.length_squared().is_finite())?;
            if torque != Vec3::ZERO {
                loads.self_righting_torque = torque;
                wake = true;
            }
        }
    }
    loads.drag = crate::surface::resistance(desc, frame, world, chassis, lin_vel, loads.drag)?;
    if air {
        let torque = desc.air_control.torque(input, pose.q, mass, ang_vel, dt)?;
        wake |= torque != Vec3::ZERO;
        loads.self_righting_torque += torque;
        finite(loads.self_righting_torque.is_finite())?;
    }
    Ok((loads, wake))
}

pub(super) fn setup_chassis<P: WorldPos3>(
    world: &World3dCore<P>,
    chassis: BodyId,
    pose: BodyPose3d<P>,
    desc: &VehicleDesc3d,
    mass: Mobility,
    frame: &mut Frame<P>,
) -> Result<Vec3> {
    frame.setup = crate::state::Setup {
        ready: true,
        ..Default::default()
    };
    let gravity = world.gravity()
        * world
            .body_gravity_scale(chassis)
            .ok_or(PhysicsError::InvalidHandle)?;
    let g = desc.gravity_override.unwrap_or(gravity);
    let vertical = if g.length_squared() > 1e-12 {
        -g.normalize_or_zero()
    } else {
        Vec3::Y
    };
    frame.setup.gravity_delta = g - gravity;

    frame.setup.chassis = mass;
    frame.setup.push_limit = world.config().max_contact_push_speed;
    if let Some(angle) = desc.max_pitch_roll_angle {
        let up = pose.q.rotate(Vec3::Y);
        let cross = up.cross(vertical);
        let excess = atan2(cross.length(), up.dot(vertical)) - angle;
        frame.setup.cone_axis = if excess > 0. {
            if cross == Vec3::ZERO {
                pose.q.rotate(Vec3::X)
            } else {
                cross.normalize_or_zero()
            }
        } else {
            Vec3::ZERO
        };
        frame.setup.cone_error = max_zero_f32(excess);
    }

    Ok(vertical)
}
