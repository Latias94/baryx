//! Principal-axis rigid bodies and torque-free integration experiments.
use baryx_foundation::math::*;

/// One cache line of mutable solver state. Deltas are in the world frame.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub struct BodyState3d {
    /// Centre-of-mass velocity in m/s.
    pub lin_vel: Vec3,
    /// Reserved solver flags.
    pub flags: u32,
    /// World angular velocity in rad/s.
    pub ang_vel: Vec3,
    /// Reserved padding.
    pub pad0: u32,
    /// Translation since preparation.
    pub delta_pos: Vec3,
    /// Reserved padding.
    pub pad1: u32,
    /// Left-multiplying rotation since preparation.
    pub delta_rot: Quat,
}
const _: () = assert!(size_of::<BodyState3d>() == 64 && align_of::<BodyState3d>() == 64);

/// Local Euler equation discretization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GyroMode {
    /// Backward Euler with one Newton step.
    ImplicitEuler1Iter,
    /// Backward Euler with a final angular momentum norm projection.
    ImplicitEulerMomentumRestore,
    /// Two Newton steps at the midpoint and an exponential rotation increment.
    #[default]
    ImplicitMidpoint,
}

fn reciprocal(x: f32) -> f32 {
    if x > 0.0 { 1.0 / x } else { 0.0 }
}

fn gyro(i: Vec3, w0: Vec3, h: f32, mode: GyroMode) -> Vec3 {
    let inertia = SymMat3::from_diagonal(i * (1.0 / (i.x + i.y + i.z)));
    let mid = mode == GyroMode::ImplicitMidpoint;
    let t = if mid { 0.5 } else { 1.0 };
    let mut w = w0;
    for _ in 0..if mid { 2 } else { 1 } {
        let u = if mid { (w0 + w) * 0.5 } else { w };
        let l = inertia.mul_vec3(u);
        let residual = inertia.mul_vec3(w - w0) + u.cross(l) * h;
        // D(u x Iu)[v] = t (v x Iu + u x Iv).
        let column = |v: Vec3| {
            let iv = inertia.mul_vec3(v);
            iv + (v.cross(l) + u.cross(iv)) * (t * h)
        };
        let jac = Mat3 {
            x_axis: column(Vec3::X),
            y_axis: column(Vec3::Y),
            z_axis: column(Vec3::Z),
        };
        w -= jac.solve_or_zero(residual);
    }
    if mode == GyroMode::ImplicitEulerMomentumRestore {
        let new = inertia.mul_vec3(w).length();
        if new > 0.0 {
            w = w * (inertia.mul_vec3(w0).length() / new);
        }
    }
    w.flush_subnormal()
}

/// Integrator inputs and per-body iteration requests. Zero moments disable gyro.
#[derive(Clone, Debug)]
pub struct BodySim3d {
    /// Centre of mass at tick start.
    pub position: Vec3,
    /// Principal frame at tick start.
    pub rotation: Quat,
    /// Velocities and working pose.
    pub state: BodyState3d,
    /// Scalar inverse mass, zero for static bodies.
    pub inv_mass: f32,
    /// Principal moments in kg m².
    pub inertia: Vec3,
    /// Shared linear and angular Padé damping coefficient.
    pub damping: f32,
    /// Minimum substep count requested by this body.
    pub substeps: u32,
    /// Minimum solver sweeps per phase requested by this body.
    pub iterations: u32,
    pub(crate) inv_i: SymMat3,
    midpoint_offset: Vec3,
}

impl BodySim3d {
    /// Constructs a body at rest. Use zero mass for a static support.
    pub fn new(position: Vec3, mass: f32, inertia: Vec3) -> Self {
        let mut b = Self {
            position,
            rotation: Quat::IDENTITY,
            state: BodyState3d::default(),
            inv_mass: reciprocal(mass),
            inertia,
            damping: 0.0,
            substeps: 0,
            iterations: 0,
            inv_i: SymMat3::ZERO,
            midpoint_offset: Vec3::ZERO,
        };
        b.prepare();
        b
    }
    /// Uniform box with half-extents measured from its centre.
    pub fn cuboid(position: Vec3, mass: f32, half: Vec3) -> Self {
        let Vec3 { x, y, z } = half;
        Self::new(
            position,
            mass,
            Vec3::new(y * y + z * z, x * x + z * z, x * x + y * y) * (mass / 3.0),
        )
    }
    /// Kinetic energy in joules.
    pub fn energy(&self) -> f32 {
        let w = self.orientation().inv_rotate(self.state.ang_vel);
        0.5 * (self.state.lin_vel.length_squared() * reciprocal(self.inv_mass)
            + w.dot(SymMat3::from_diagonal(self.inertia).mul_vec3(w)))
    }
    /// Current orientation including substep deltas.
    pub fn orientation(&self) -> Quat {
        self.state.delta_rot * self.rotation
    }
    pub(crate) fn prepare(&mut self) {
        self.rotation = self.rotation.normalize().canonical_hemisphere();
        let Vec3 { x, y, z } = self.inertia;
        self.inv_i = if self.inv_mass == 0.0 {
            SymMat3::ZERO
        } else if x == y && y == z {
            SymMat3::from_diagonal(Vec3::splat(reciprocal(x)))
        } else {
            SymMat3::rotate_diagonal(
                Mat3::from_quat(self.rotation),
                Vec3::new(reciprocal(x), reciprocal(y), reciprocal(z)),
            )
        };
    }
    pub(crate) fn velocities(&mut self, g: Vec3, h: f32, mode: GyroMode) {
        if self.inv_mass == 0.0 {
            return;
        }
        let damp = 1.0 / (1.0 + h * self.damping);
        self.state.lin_vel = ((self.state.lin_vel + g * h) * damp).flush_subnormal();
        let mut w = self.state.ang_vel * damp;
        let speed = w.length();
        let cap = core::f32::consts::FRAC_PI_2 / h;
        if speed > cap {
            w = w * (cap / speed);
        }
        let Vec3 { x, y, z } = self.inertia;
        if x > 0.0 && y > 0.0 && z > 0.0 && (x != y || y != z) && w != Vec3::ZERO {
            let q = self.orientation();
            let w0 = q.inv_rotate(w);
            let w1 = gyro(self.inertia, w0, h, mode);
            self.midpoint_offset = if mode == GyroMode::ImplicitMidpoint {
                q.rotate((w0 - w1) * 0.5)
            } else {
                Vec3::ZERO
            };
            w = q.rotate(w1);
        } else {
            self.midpoint_offset = Vec3::ZERO;
        }
        self.state.ang_vel = w.flush_subnormal();
    }
    pub(crate) fn positions(&mut self, h: f32) {
        if self.inv_mass == 0.0 {
            return;
        }
        self.state.delta_pos += self.state.lin_vel * h;
        let w = self.state.ang_vel + self.midpoint_offset;
        let speed = w.length();
        if speed > 1.0e-20 {
            // Left multiplication in world coordinates equals q * exp(h w_local / 2).
            let dq = Quat::from_axis_angle(
                w * (1.0 / speed),
                min_f32(speed * h, core::f32::consts::FRAC_PI_2),
            );
            self.state.delta_rot = (dq * self.state.delta_rot).normalize();
            // Transport the endpoint local velocity with the principal frame.
            if self.midpoint_offset != Vec3::ZERO {
                self.state.ang_vel = dq.rotate(self.state.ang_vel).flush_subnormal();
            }
        }
    }
    pub(crate) fn finish(&mut self) {
        self.position = (self.position + self.state.delta_pos).flush_subnormal();
        self.rotation = self.orientation().normalize().canonical_hemisphere();
        self.state.delta_pos = Vec3::ZERO;
        self.state.delta_rot = Quat::IDENTITY;
        self.state.lin_vel = self.state.lin_vel.flush_subnormal();
        self.state.ang_vel = self.state.ang_vel.flush_subnormal();
    }
    pub(crate) fn velocity_at(&self, r: Vec3) -> Vec3 {
        self.state.lin_vel + self.state.ang_vel.cross(r)
    }
    pub(crate) fn impulse(&mut self, r: Vec3, p: Vec3) {
        self.state.lin_vel += p * self.inv_mass;
        self.state.ang_vel += self.inv_i.mul_vec3(r.cross(p));
    }
}

/// Velocity response to an impulse at a pair of frozen lever arms.
pub(crate) fn response(a: &BodySim3d, b: &BodySim3d, ra: Vec3, rb: Vec3, p: Vec3) -> Vec3 {
    p * (a.inv_mass + b.inv_mass)
        + a.inv_i.mul_vec3(ra.cross(p)).cross(ra)
        + b.inv_i.mul_vec3(rb.cross(p)).cross(rb)
}

pub(crate) fn anchor_mass(a: &BodySim3d, b: &BodySim3d, ra: Vec3, rb: Vec3) -> SymMat3 {
    let x = response(a, b, ra, rb, Vec3::X);
    let y = response(a, b, ra, rb, Vec3::Y);
    let z = response(a, b, ra, rb, Vec3::Z);
    crate::mass::solve_spd3(SymMat3 {
        xx: x.x,
        xy: x.y,
        xz: x.z,
        yy: y.y,
        yz: y.z,
        zz: z.z,
    })
}
