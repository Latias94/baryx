//! Contact sampling, drivetrain feedback and tire callbacks.
use super::*;
impl HookStage<'_> {
    pub(super) fn refresh_contacts<P: WorldPos3>(
        &self,
        world: &World3dCore<P>,
        pose: BodyPose3d<P>,
        frame: &mut Frame<P>,
        resample_velocity: bool,
    ) -> Result {
        for (i, (&d, w)) in self.desc.wheels.iter().zip(&frame.wheels).enumerate() {
            if !w.grounded {
                continue;
            }
            let force_point = d
                .force_point
                .map_or(w.contact_point, |p| pose.p.add_f32(pose.q.rotate(p)));
            let ground_v = patch::support_velocity(world, w, w.contact_point, self.dt)?;
            let v = world.try_velocity_at_point(self.chassis, force_point)? - ground_v;
            let c = &mut frame.corners[i];
            if frame.links[i].is_none()
                && let Some(body) = w.contact_body
            {
                let support = patch::RigidSupport::sample(
                    world,
                    body,
                    w,
                    ground_v,
                    v,
                    c.load,
                    self.desc.gravity_override.is_some_and(|g| g != Vec3::ZERO),
                )?;
                support.apply_to_corner(
                    c,
                    &mut frame.ext_corners[i],
                    frame.setup.chassis,
                    w.contact_normal,
                    self.desc.rubble_mass_ratio_threshold,
                );
            }
            // Rebuilding support mobility must not resample an already prepared tire.
            let velocity = &mut frame.history[i].patch_velocity;
            if resample_velocity {
                *velocity = Vec2::new(v.dot(c.forward), v.dot(c.right)).flush_subnormal();
            }
            c.update_speed(d, w.angular_velocity, *velocity)?;
        }
        Ok(())
    }
}
// A crest can unload a driven wheel on the shift tick. Use both epochs for
// traction, including when the post-collide hook requests a second solve.
pub(super) fn advance_after_probes<P: WorldPos3>(
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
    previous: &Frame<P>,
    input: VehicleInput,
    drivetrain: &mut Drivetrain,
    modulation: Option<DrivetrainModulation<'_>>,
) -> Result {
    let dt = frame.drive.dt;
    let mut drive_frame = DriveFrame {
        drivetrain: previous.drivetrain,
        shift_time: previous.shift_time,
        previous_rpm: previous.drive.previous_rpm,
        clutch: frame.drive.clutch,
        wheels: core::array::from_fn(|i| {
            let old = previous.wheels[i];
            DriveWheel {
                angular_velocity: old.angular_velocity,
                longitudinal_slip: old.longitudinal_slip,
                grounded: old.grounded && frame.wheels[i].grounded,
            }
        }),
    };
    if let Some(modulation) = modulation {
        drivetrain::advance_modulated(desc, &mut drive_frame, input, dt, drivetrain, modulation)?;
    } else {
        drivetrain::advance(desc, &mut drive_frame, input, dt, drivetrain)?;
    }
    frame.drivetrain = drive_frame.drivetrain;
    frame.shift_time = drive_frame.shift_time;
    frame.drive.previous_rpm = drive_frame.previous_rpm;
    frame.drive.drive_active = (input.throttle > 0. || frame.shift_time > 0.) as u8 as f32;
    for (i, d) in desc.wheels.iter().enumerate() {
        let w = &mut frame.wheels[i];
        w.angular_velocity = drive_frame.wheels[i].angular_velocity;
        w.longitudinal_slip = 0.;
        let c = &mut frame.corners[i];
        let axis = drivetrain.wheel(i);
        frame.history[i].brake = axis.limit;
        frame.history[i].brake_used = axis.impulse;
        if w.grounded {
            c.update_speed(*d, w.angular_velocity, frame.history[i].patch_velocity)?;
        }
    }
    Ok(())
}

// Compare final brake limits and grip after hook modulation in both preparation paths.
pub(super) fn contact_controls_changed<P>(frame: &Frame<P>, previous: &Frame<P>, n: usize) -> bool {
    (0..n).any(|i| {
        frame.wheels[i].grounded
            && (frame.history[i].brake < previous.history[i].brake
                || frame.wheels[i].grip != previous.wheels[i].grip)
    })
}

pub(super) fn estimate_bar_loads<P>(desc: &VehicleDesc3d, frame: &mut Frame<P>) {
    for bar in &desc.anti_roll_bars {
        let (l, r) = (bar.left, bar.right);
        if frame.wheels[l].grounded && frame.wheels[r].grounded {
            let delta =
                bar.stiffness * (frame.corners[l].compression - frame.corners[r].compression);
            frame.wheels[l].suspension_force =
                max_zero_f32(frame.wheels[l].suspension_force + delta);
            frame.wheels[r].suspension_force =
                max_zero_f32(frame.wheels[r].suspension_force - delta);
        }
    }
}

pub(super) fn contact_samples<P: WorldPos3>(
    desc: &VehicleDesc3d,
    frame: &Frame<P>,
    previous: &Frame<P>,
) -> [WheelState3d<P>; MAX_WHEELS] {
    let mut samples = frame.wheels;
    for (i, (&d, w)) in desc.wheels.iter().zip(&mut samples).enumerate() {
        if w.grounded {
            (w.longitudinal_slip, w.lateral_slip) = pre_solve_slip(
                d,
                previous.wheels[i].angular_velocity,
                frame.history[i].patch_velocity,
            );
        }
    }
    samples
}

fn pre_solve_slip(desc: crate::WheelDesc3d, angular_velocity: f32, patch_vel: Vec2) -> (f32, f32) {
    let speed = angular_velocity * desc.radius;
    let reference = max_f32(abs_f32(patch_vel.x), desc.tire.static_speed);
    let long_slip = (speed - patch_vel.x) / max_f32(reference, abs_f32(speed));
    let lat_slip = atan2(patch_vel.y, reference);
    (long_slip, lat_slip)
}

pub(super) fn validate_frame_finiteness<P: WorldPos3>(
    frame: &Frame<P>,
    n: usize,
    dt: f32,
) -> Result {
    for i in 0..n {
        let w = &frame.wheels[i];
        let c = &frame.corners[i];
        let ext = &frame.ext_corners[i];
        finite(
            w.friction.is_finite()
                && w.grip[0].is_finite()
                && w.grip[1].is_finite()
                && w.suspension_length.is_finite()
                && w.compression.is_finite()
                && w.bump_impulse.is_finite()
                && w.suspension_force.is_finite()
                && w.longitudinal_slip.is_finite()
                && w.lateral_slip.is_finite()
                && w.angular_velocity.is_finite()
                && w.steer_angle.is_finite()
                && w.spin_angle.is_finite()
                && w.longitudinal_force.is_finite()
                && w.lateral_force.is_finite()
                && w.aligning_torque.is_finite()
                && (w.grip[0] * w.suspension_force).is_finite()
                && (w.grip[1] * w.suspension_force).is_finite()
                && (w.grip[0] * (w.suspension_force * dt)).is_finite()
                && (w.grip[1] * (w.suspension_force * dt)).is_finite()
                && c.load.is_finite()
                && frame.history[i].brake.is_finite()
                && frame.history[i].brake_used.is_finite()
                && c.reference_speed.is_finite()
                && c.blend.is_finite()
                && ext.rubble_attenuation.is_finite()
                && ext.custom_tire_active.is_finite()
                && ext.custom_long_impulse.is_finite()
                && ext.custom_lat_impulse.is_finite()
                && ext.custom_ref_suspension_impulse.is_finite()
                && ext.custom_aligning_torque.is_finite(),
        )?;
    }
    Ok(())
}

pub(super) fn apply_tire_callback<P: WorldPos3>(
    callback: Option<&dyn TireForceCallback>,
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
    dt: f32,
) -> Result {
    let Some(cb) = callback else {
        return Ok(());
    };
    for (i, (&d, w)) in desc
        .wheels
        .iter()
        .zip(&mut frame.wheels[..desc.wheels.len()])
        .enumerate()
    {
        if !w.grounded {
            continue;
        }
        let patch_v = frame.history[i].patch_velocity;
        let omega = frame.history[i].initial_spin;
        let (long_slip, lat_slip) = pre_solve_slip(d, omega, patch_v);
        let ls = d.tire.load_sensitivity_scale(w.suspension_force);
        let susp_imp = w.suspension_force * dt;
        let long_mu = w.grip[0] * ls;
        let lat_mu = w.grip[1] * ls;
        finite(
            susp_imp.is_finite()
                && long_mu.is_finite()
                && lat_mu.is_finite()
                && long_slip.is_finite()
                && lat_slip.is_finite(),
        )?;
        let speed = max_f32(
            abs_f32(omega * d.radius),
            max_f32(abs_f32(patch_v.x), abs_f32(patch_v.y)),
        );
        let out = cb.evaluate_with_speed(
            &TireForceInput {
                wheel_index: i,
                suspension_impulse: susp_imp,
                longitudinal_friction: long_mu,
                lateral_friction: lat_mu,
                longitudinal_slip: long_slip,
                lateral_slip: lat_slip,
                dt,
            },
            speed,
            d.tire.static_speed,
        );
        finite(
            out.max_longitudinal_impulse.is_finite()
                && out.max_lateral_impulse.is_finite()
                && out.aligning_torque.is_finite()
                && (out.max_longitudinal_impulse / dt).is_finite()
                && (out.max_lateral_impulse / dt).is_finite(),
        )?;
        require(out.max_longitudinal_impulse >= 0.0 && out.max_lateral_impulse >= 0.0)?;
        let ext = &mut frame.ext_corners[i];
        ext.custom_tire_active = 1.0;
        ext.custom_long_impulse = flush_subnormal_f32(out.max_longitudinal_impulse);
        ext.custom_lat_impulse = flush_subnormal_f32(out.max_lateral_impulse);
        ext.custom_ref_suspension_impulse = flush_subnormal_f32(susp_imp);
        ext.custom_aligning_torque = flush_subnormal_f32(out.aligning_torque);
        w.aligning_torque = ext.custom_aligning_torque;
    }
    Ok(())
}

pub(super) fn sample_links<P: WorldPos3>(
    world: &mut World3dCore<P>,
    frame: &mut Frame<P>,
    link_ids: &[Option<ArticulationLinkId>; MAX_WHEELS],
    pairs: &mut Vec<LinkPair>,
) -> Result {
    for (i, &id) in link_ids.iter().enumerate() {
        frame.links[i] = if let Some(id) = id {
            let (support, arm) = LinkSupport::sample(world, id, frame.wheels[i].contact_point)?;
            frame.corners[i].ground_arm = arm;
            frame.corners[i].support = crate::state::SupportKind::ArticulationLink;
            Some(support)
        } else {
            None
        };
    }
    pairs.clear();
    visit_pairs(&frame.links, |wheels, a, b| {
        pairs.push(LinkPair::sample(world, wheels, a, b)?);
        Ok(())
    })
}
