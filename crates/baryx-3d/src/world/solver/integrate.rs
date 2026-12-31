use super::*;

#[derive(Clone, Copy, Default)]
pub(in crate::world) struct Budget {
    pub(super) h: f32,
    pub(in crate::world) steps: u32,
    pub(in crate::world) iters: u32,
    pub(super) initial_travel_sq: f32,
    pub(super) linear: Vec3,
    pub(super) angular: Vec3,
    pub(super) inv_i: SymMat3,
    pub(super) local_inv_i: SymMat3,
    pub(super) inertia: SymMat3,
    pub(super) torque: Vec3,
    pub(super) rotation: Quat,
    pub(super) inv_mass: f32,
    pub(super) linear_damping: f32,
    pub(super) angular_damping: f32,
    pub(super) rot_epoch: u32,
    pub(super) bits: u8,
    pub(super) kinematic: bool,
    pub(super) bullet: bool,
    pub(super) sample: bool,
    pub(super) motion: MotionLimits,
    pub(super) rotating: bool,
}
pub(super) fn linear_cap(motion: MotionLimits, bullet: bool) -> f32 {
    if motion.linear != f32::MAX {
        motion.linear
    } else if bullet {
        MAX_BULLET_LINEAR_SPEED_3D
    } else {
        MAX_LINEAR_SPEED_3D
    }
}
impl Budget {
    #[inline]
    pub(super) fn refresh_inertia(&mut self, v: &BodyState3d, rot_epoch: u32) -> bool {
        let r = self;
        let q = v.delta_rot * r.rotation;
        let inv_i = if r.bits & 56 == 0 {
            SymMat3::rotate_sym(Mat3::from_quat(q), r.local_inv_i)
        } else {
            crate::body::compute_world_inv_i(r.inv_mass, r.inertia, r.bits, q)
        };
        if inv_i != r.inv_i {
            r.inv_i = inv_i;
            r.angular = inv_i.mul_vec3(r.torque);
            r.rot_epoch = rot_epoch;
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub(super) fn integrate_velocity(&mut self, v: &mut BodyState3d) {
        let h = self.h;
        v.lin_vel = mask(
            ((v.lin_vel + self.linear * h) * (1.0 / (1.0 + h * self.linear_damping)))
                .flush_subnormal(),
            self.bits,
        );
        v.ang_vel = self.angular_velocity(v.ang_vel, v.delta_rot);
        self.motion.clamp(v);
    }

    #[inline]
    pub(super) fn angular_velocity(&self, velocity: Vec3, rotation: Quat) -> Vec3 {
        let h = self.h;
        let mut w = mask(
            (velocity + self.angular * h) * (1.0 / (1.0 + h * self.angular_damping)),
            self.bits >> 3,
        );
        let cap = self.angular_cap();
        w = clamp_vec3_speed(w, cap);
        let w_max = max_f32(abs_f32(w.x), max_f32(abs_f32(w.y), abs_f32(w.z)));
        let m = self.inertia;
        if self.precesses() && w != Vec3::ZERO && w_max <= QUARANTINE_VELOCITY_LIMIT {
            let q = rotation * self.rotation;
            if self.bits & 56 == 0 {
                w = q.rotate(gyro(m, q.inv_rotate(w), h));
            } else {
                w = gyro_locked(
                    SymMat3::rotate_sym(Mat3::from_quat(q), m),
                    self.bits >> 3,
                    w,
                    h,
                );
            }
        }
        w.flush_subnormal()
    }

    pub(super) fn precesses(&self) -> bool {
        let m = self.inertia;
        self.motion.gyro
            && (self.bits >> 3).count_ones() < 2
            && m.xx > 0.
            && m.yy > 0.
            && m.zz > 0.
            && !isotropic(m)
    }

    // Only an explicit override can exceed the default quarter turn per
    // increment. Reserve for impulses from constraints, not just free spin.
    pub(super) fn multipart(&self) -> bool {
        !self.kinematic
            && self.bits & 56 != 56
            && self.motion.angular != f32::MAX
            && self.motion.angular * self.h > ::core::f32::consts::FRAC_PI_2
    }

    #[inline]
    pub(super) fn angular_cap(&self) -> f32 {
        if self.motion.angular == f32::MAX {
            ::core::f32::consts::FRAC_PI_2 / self.h
        } else {
            self.motion.angular
        }
    }
    #[inline]
    pub(super) fn bounded_linear(&self, velocity: Vec3) -> Vec3 {
        let cap = linear_cap(self.motion, self.bullet);
        clamp_vec3_speed(velocity, cap)
    }

    // Apply the same final guard to predictions and both solve paths before CCD.
    #[inline]
    pub(super) fn finish_motion(&self, v: &mut BodyState3d) {
        if step::invalid_state(v)
            || (!self.kinematic
                && (exceeds_velocity_limit(v.lin_vel) || exceeds_velocity_limit(v.ang_vel)))
        {
            step::quarantine(v);
        } else if !self.kinematic && extreme_linear_velocity(v.lin_vel) {
            v.lin_vel = self.bounded_linear(v.lin_vel);
        }
    }

    #[inline(always)]
    pub(super) fn integrate_position(&self, v: &mut BodyState3d) -> bool {
        if !self.kinematic {
            // Let constraints resolve large finite momenta across all substeps before
            // `finish_motion` quarantines any residual overflow velocity. Prescribed
            // kinematic motion has no dynamic cap.
            if !v.lin_vel.is_finite() || !v.ang_vel.is_finite() {
                step::quarantine(v);
                return false;
            }
            if exceeds_velocity_limit(v.lin_vel) || exceeds_velocity_limit(v.ang_vel) {
                return false;
            }
            let travel_velocity = self.bounded_linear(v.lin_vel);
            // Preserve representable extreme momentum through Relax for joint
            // reaction measurements. Bound travel now and published speed at writeback.
            if !extreme_linear_velocity(v.lin_vel) {
                v.lin_vel = travel_velocity;
            }
            v.ang_vel = clamp_vec3_speed(v.ang_vel, self.angular_cap());
            if self.multipart() && rotation_parts(v.ang_vel.length() * self.h).is_err() {
                step::quarantine(v);
                return false;
            }
            v.delta_pos += travel_velocity * self.h;
        } else {
            v.delta_pos += v.lin_vel * self.h;
        }
        integrate_rotation(v, self.h, self.kinematic || self.motion.angular != f32::MAX)
    }
}

#[inline]
pub(in crate::world) fn integrate_rotation(
    v: &mut BodyState3d,
    h: f32,
    unrestricted: bool,
) -> bool {
    let w = v.ang_vel;
    let speed = w.length();
    if speed > 1e-20 && speed.is_finite() {
        let prev = v.delta_rot;
        let dq = Quat::from_axis_angle(
            w * (1. / speed),
            if unrestricted {
                speed * h
            } else {
                min_f32(speed * h, ::core::f32::consts::FRAC_PI_2)
            },
        );
        v.delta_rot = (dq * v.delta_rot).normalize();
        v.delta_rot != prev
    } else {
        false
    }
}

pub(super) fn rotation_parts(angle: f32) -> Res<usize> {
    finite(angle.is_finite())?;
    let mut parts = 1;
    while angle > ::core::f32::consts::FRAC_PI_2 * parts as f32 {
        if parts >= 4096 {
            return Err(PhysicsError::CapacityExceeded);
        }
        parts *= 2;
    }
    Ok(parts)
}

pub(in crate::world) fn target_velocity<P: WorldPos3>(
    b: &BodySim3d<P>,
    p: P,
    q: Quat,
    dt: f32,
) -> (Vec3, Vec3) {
    (
        p.sub_to_f32(b.position) * (1. / dt),
        b.rotation.rotate(angular_error(b.rotation, q)) * (1. / dt),
    )
}

impl<P: WorldPos3> World3dCore<P> {
    pub(in crate::world) fn kinematic_spin_may_exceed_parts(&self, dt: f32) -> bool {
        let h = dt / self.s.config.substeps.max(1) as f32;
        for &id in &self.s.continuous {
            let Ok(slot) = self.s.slot(id) else {
                continue;
            };
            if slot.body_type() != BodyType::Kinematic || self.s.sim(slot).target.is_some() {
                continue;
            }
            if rotation_parts(self.s.state(slot).ang_vel.length() * h).is_err() {
                return true;
            }
        }
        false
    }

    pub(in crate::world) fn preflight_trajectories(&self, dt: f32) -> Res {
        // Detection may merge islands. Reject tracks that cannot fit even
        // with the maximum permitted extra budget, before publishing pairs.
        let h = dt / (self.s.config.substeps + 64) as f32;
        for &id in &self.s.continuous {
            let slot = self.s.slot(id)?;
            if slot.body_type() != BodyType::Kinematic {
                continue;
            }
            // Pose targets use the shortest arc (at most pi). Leave overflow
            // in their derived velocities to the normal quarantine path.
            if self.s.sim(slot).target.is_some() {
                continue;
            }
            let w = self.s.state(slot).ang_vel;
            rotation_parts(w.length() * h)?;
        }
        Ok(())
    }

    pub(in crate::world) fn predict_free(
        &self,
        b: &BodySim3d<P>,
        mut v: BodyState3d,
        bits: u8,
        h: f32,
        steps: u32,
    ) -> BodyState3d {
        let rigid = b.rigid(bits);
        let mut r = Budget {
            bits,
            h,
            motion: b.motion,
            inertia: b.inertia,
            torque: b.torque,
            rotation: b.rotation,
            inv_mass: b.inv_mass,
            linear_damping: b.linear_damping,
            angular_damping: b.angular_damping,
            linear: self.s.gravity * (if b.inv_mass > 0. { b.gravity_scale } else { 0. })
                + product(b.force, rigid.inv_mass),
            angular: rigid.inv_i.mul_vec3(b.torque),
            ..Default::default()
        };
        for step in 0..steps {
            if step != 0 && b.rotating_inertia(bits) {
                r.angular = b
                    .world_inv_i(bits, v.delta_rot * b.rotation)
                    .mul_vec3(b.torque);
            }
            r.integrate_velocity(&mut v);
            r.integrate_position(&mut v);
        }
        r.finish_motion(&mut v);
        v.finish_velocities(bits);
        v
    }
    pub(in crate::world) fn predict_unconstrained(
        &self,
        b: &BodySim3d<P>,
        mut v: BodyState3d,
        slot: BodySlot,
        dt: f32,
    ) -> Res<BodyState3d> {
        let cfg = self.s.config;
        let steps = cfg.substeps + cfg.extra_substeps.max(b.steps);
        let mut r = Budget {
            h: dt / steps as f32,
            motion: b.motion,
            inertia: b.inertia,
            torque: b.torque,
            rotation: b.rotation,
            inv_mass: b.inv_mass,
            linear_damping: 0.,
            angular_damping: 0.,
            linear: self.s.gravity * (if b.inv_mass > 0. { b.gravity_scale } else { 0. })
                + Vec3::ZERO,
            bits: slot.locked_axes().0,
            kinematic: slot.body_type() == BodyType::Kinematic,
            bullet: slot.flags() & body_flags::IS_BULLET != 0,
            ..Default::default()
        };
        for _ in 0..steps {
            if !r.kinematic {
                r.integrate_velocity(&mut v);
            }
            r.integrate_position(&mut v);
        }
        r.finish_motion(&mut v);
        finite(v.flags == 0 && v.lin_vel.is_finite() && v.ang_vel.is_finite())?;
        v.finish_velocities(r.bits);
        Ok(v)
    }
}
