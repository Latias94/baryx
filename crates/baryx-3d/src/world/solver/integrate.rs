use super::*;

pub(super) const MAX_LINEAR_SPEED_3D: f32 = 400.0;
pub(super) const MAX_BULLET_LINEAR_SPEED_3D: f32 = 5000.0;
pub(super) const QUARANTINE_VELOCITY_LIMIT: f32 = 1e15;

#[inline(always)]
pub(super) fn clamp_vec3_speed(v: Vec3, max_speed: f32) -> Vec3 {
    if !v.is_finite() {
        return v;
    }
    let m = max_f32(abs_f32(v.x), max_f32(abs_f32(v.y), abs_f32(v.z)));
    // Leave extreme velocities above QUARANTINE_VELOCITY_LIMIT untouched so the
    // quarantine firewall catches numerical overflow bombs, while rescaling via
    // infinity-norm so clamping never overflows intermediate squares.
    if m <= max_speed * 0.577_350_26 || m > QUARANTINE_VELOCITY_LIMIT {
        return v;
    }
    let inv_m = 1.0 / m;
    let sx = v.x * inv_m;
    let sy = v.y * inv_m;
    let sz = v.z * inv_m;
    let norm = sqrt_f32(sx * sx + sy * sy + sz * sz);
    if m * norm > max_speed {
        let scale = max_speed / norm;
        Vec3::new(sx * scale, sy * scale, sz * scale).flush_subnormal()
    } else {
        v
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Budget {
    pub(super) h: f32,
    pub(super) steps: u32,
    pub(super) iters: u32,
    pub(super) linear: Vec3,
    pub(super) angular: Vec3,
    pub(super) inv_i: SymMat3,
    pub(super) local_inv_i: SymMat3,
    pub(super) rot_epoch: u32,
    pub(super) bits: u8,
    pub(super) kinematic: bool,
    pub(super) bullet: bool,
    pub(super) rotating: bool,
}
impl Budget {
    #[inline]
    pub(super) fn refresh_inertia<P: WorldPos3>(
        &mut self,
        b: &BodySim3d<P>,
        v: &BodyState3d,
        rot_epoch: u32,
    ) -> bool {
        let r = self;
        let q = v.delta_rot * b.rotation;
        let inv_i = if r.bits & 56 == 0 {
            SymMat3::rotate_sym(Mat3::from_quat(q), r.local_inv_i)
        } else {
            b.world_inv_i(r.bits, q)
        };
        if inv_i != r.inv_i {
            r.inv_i = inv_i;
            r.angular = inv_i.mul_vec3(b.torque);
            r.rot_epoch = rot_epoch;
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub(super) fn integrate_velocity<P: WorldPos3>(
        &mut self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
    ) {
        let h = self.h;
        v.lin_vel = mask(
            ((v.lin_vel + self.linear * h) * (1.0 / (1.0 + h * b.linear_damping)))
                .flush_subnormal(),
            self.bits,
        );
        let mut w = mask(
            (v.ang_vel + self.angular * h) * (1.0 / (1.0 + h * b.angular_damping)),
            self.bits >> 3,
        );
        let cap = ::core::f32::consts::FRAC_PI_2 / h;
        w = clamp_vec3_speed(w, cap);
        let w_max = max_f32(abs_f32(w.x), max_f32(abs_f32(w.y), abs_f32(w.z)));
        let m = b.inertia;
        if w != Vec3::ZERO
            && w_max <= QUARANTINE_VELOCITY_LIMIT
            && self.bits & 56 != 56
            && m.xx > 0.
            && m.yy > 0.
            && m.zz > 0.
            && (m.xx != m.yy || m.yy != m.zz || m.xy != 0. || m.xz != 0. || m.yz != 0.)
        {
            let q = v.delta_rot * b.rotation;
            let w0 = q.inv_rotate(w);
            if self.bits & 56 == 0 {
                w = q.rotate(gyro(m, w0, h));
            } else {
                // Project the gyroscopic torque through the restricted world inertia.
                let momentum = q.rotate(m.mul_vec3(w0));
                w += b.world_inv_i(self.bits, q).mul_vec3(momentum.cross(w)) * h;
            }
        }
        v.ang_vel = w.flush_subnormal();
    }

    #[inline(always)]
    pub(super) fn integrate_position(&self, v: &mut BodyState3d) -> bool {
        let max_rot = ::core::f32::consts::FRAC_PI_2;
        if !self.kinematic {
            let lin_cap = if self.bullet {
                MAX_BULLET_LINEAR_SPEED_3D
            } else {
                MAX_LINEAR_SPEED_3D
            };
            v.lin_vel = clamp_vec3_speed(v.lin_vel, lin_cap);
            v.ang_vel = clamp_vec3_speed(v.ang_vel, max_rot / self.h);
        }
        v.delta_pos += v.lin_vel * self.h;
        integrate_rotation(v, self.h, self.kinematic)
    }
}

#[inline]
pub(in crate::world) fn integrate_rotation(v: &mut BodyState3d, h: f32, kinematic: bool) -> bool {
    let w = v.ang_vel;
    let speed = w.length();
    if speed > 1e-20 && speed.is_finite() {
        let prev = v.delta_rot;
        let dq = Quat::from_axis_angle(
            w * (1. / speed),
            if kinematic {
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
            r.integrate_velocity(b, &mut v);
            r.integrate_position(&mut v);
        }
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
            linear: self.s.gravity * (if b.inv_mass > 0. { b.gravity_scale } else { 0. })
                + Vec3::ZERO,
            bits: slot.locked_axes().0,
            kinematic: slot.body_type() == BodyType::Kinematic,
            bullet: slot.flags() & body_flags::IS_BULLET != 0,
            ..Default::default()
        };
        let gravity_only = BodySim3d {
            linear_damping: 0.,
            angular_damping: 0.,
            ..*b
        };
        for _ in 0..steps {
            if !r.kinematic {
                r.integrate_velocity(&gravity_only, &mut v);
            }
            r.integrate_position(&mut v);
        }
        finite(v.flags == 0 && v.lin_vel.is_finite() && v.ang_vel.is_finite())?;
        v.finish_velocities(r.bits);
        Ok(v)
    }
}
