//! Ordered vehicle blocks. The extension owns tick-boundary state, including
//! prepared contacts. Only the host row cache survives between solves here.
use crate::{
    Result, VehicleDesc3d,
    desc::MAX_WHEELS,
    drivetrain::Drivetrain,
    mobility::Motion,
    patch::{Patch, budget, project_tire},
    require,
    state::{Controls, CornerExt, Frame, SharedState},
};
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_3d::{
    BodyId, ConstraintStageContext, CustomConstraintRegistry3d, DecodedConstraint3d,
    UserConstraint, UserConstraint3d, UserConstraintCodec3d, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{
        Vec2, abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_f32, max_zero_f32, min_f32,
        narrow_down_f32, sin_cos, sqrt_f32,
    },
};
use core::{
    any::Any,
    sync::atomic::{AtomicU32, Ordering},
};

const BATCH: usize = 14;
const STRIDE: usize = 4;
// Roll, three linear pivot/gravity components, and cone.
const BODY_ROWS: usize = 5;

#[derive(Clone)]
pub(crate) struct Binding<P> {
    pub shared: Arc<SharedState<P>>,
    pub chassis: BodyId,
    pub desc: Arc<VehicleDesc3d>,
    pub drive: Drivetrain,
    pub tracks: bool,
    pub lean_stiffness: f32,
}
impl<P: WorldPos3 + 'static> Binding<P> {
    pub fn install(&self, w: &mut World3dCore<P>) -> Result {
        for first in (0..self.desc.wheels.len()).step_by(BATCH) {
            w.register_user_constraint(self.block(first))?;
        }
        Ok(())
    }
    pub fn register(&self, r: &mut CustomConstraintRegistry3d) -> Result {
        r.register(self.clone())
    }
    fn block(&self, first: usize) -> VehicleConstraint<P> {
        VehicleConstraint {
            binding: self.clone(),
            first,
            end: (first + BATCH).min(self.desc.wheels.len()),
            work: Box::new(Work {
                frame: Frame::new(self.desc.engine.idle_rpm),
                drive: self.drive,
                patches: [Patch::default(); MAX_WHEELS],
                velocity: [0.; 64],
                support: [0; MAX_WHEELS],
                live: AtomicU32::new(0),
                active: false,
            }),
        }
    }
}
// A receiving controller supplies its own local binding. The model fingerprint
// is verified before any detached block may refer to the receiving extension.
impl<P: WorldPos3 + 'static> UserConstraintCodec3d for Binding<P> {
    fn codec_id(&self) -> u32 {
        self.shared.id
    }
    fn schema_version(&self) -> u32 {
        u32::from_le_bytes(*b"VEH1")
    }
    fn validate_payload(&self, b: &[u8]) -> Result {
        require(
            b.len() == 33
                && b[..32] == self.shared.config
                && usize::from(b[32]) < self.desc.wheels.len()
                && usize::from(b[32]).is_multiple_of(BATCH),
        )
    }
    fn encode_payload(&self, object: &dyn Any, out: &mut Vec<u8>) -> Result<bool> {
        let Some(v) = object.downcast_ref::<VehicleConstraint<P>>() else {
            return Ok(false);
        };
        if !Arc::ptr_eq(&self.shared, &v.binding.shared) {
            return Ok(false);
        }
        out.extend_from_slice(&self.shared.config);
        out.push(v.first as u8);
        Ok(true)
    }
    fn decode_payload(&self, bodies: &[BodyId], b: &[u8]) -> Result<DecodedConstraint3d> {
        self.validate_payload(b)?;
        require(bodies == [self.chassis])?;
        Ok(DecodedConstraint3d::new(self.block(usize::from(b[32]))))
    }
}
struct Work<P> {
    frame: Frame<P>,
    drive: Drivetrain,
    patches: [Patch; MAX_WHEELS],
    velocity: [f32; 64],
    support: [usize; MAX_WHEELS],
    // The host filters stale dynamic IDs between probing and island binding.
    // Its Jacobian visits identify the actual participants before solve_rows.
    live: AtomicU32,
    active: bool,
}
struct VehicleConstraint<P> {
    binding: Binding<P>,
    first: usize,
    end: usize,
    work: Box<Work<P>>,
}
impl<P: WorldPos3 + 'static> Clone for VehicleConstraint<P> {
    fn clone(&self) -> Self {
        self.binding.block(self.first)
    }
    fn clone_from(&mut self, src: &Self) {
        self.binding = src.binding.clone();
        self.first = src.first;
        self.end = src.end;
        self.work.active = false;
    }
}
impl<P: WorldPos3 + 'static> UserConstraint3d for VehicleConstraint<P> {
    fn row_count(&self) -> usize {
        self.base() + if self.first == 0 { BODY_ROWS } else { 0 }
    }
    fn block_order(&self) -> u32 {
        self.binding.shared.id
    }
    fn prevents_sleep(&self) -> bool {
        let Ok(f) = self.binding.shared.load() else {
            return true;
        };
        f.setup.drive_active > 0.
            || f.shift_time > 0.
            || f.drivetrain.engine_rpm > self.binding.desc.engine.idle_rpm + 1.
            || f.wheels[..self.binding.desc.wheels.len()]
                .iter()
                .any(|w| abs_f32(w.angular_velocity) > 0.17)
    }
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        // All batches share one island and time grid, even with split terrain.
        if let Ok(f) = self.binding.shared.load() {
            for (c, w) in f
                .corners
                .iter()
                .zip(f.wheels)
                .take(self.binding.desc.wheels.len())
            {
                if c.dynamic > 0.
                    && let Some(id) = w.contact_body
                    && !out.contains(&id)
                {
                    out.push(id);
                }
            }
        }
    }
    fn jacobian(&self, row: usize, body: BodyId) -> (Vec3, Vec3) {
        let zero = (Vec3::ZERO, Vec3::ZERO);
        if !self.work.active {
            return zero;
        }
        let chassis = body == self.binding.chassis;
        let f = &self.work.frame;
        if row >= self.base() {
            return if !chassis {
                zero
            } else {
                match row - self.base() {
                    0 => (Vec3::ZERO, f.setup.roll_axis),
                    1 => (Vec3::X, Vec3::ZERO),
                    2 => (Vec3::Y, Vec3::ZERO),
                    3 => (Vec3::Z, Vec3::ZERO),
                    _ => (Vec3::ZERO, f.setup.cone_axis),
                }
            };
        }
        let i = self.first + row / STRIDE;
        let c = f.corners[i];
        let w = f.wheels[i];
        if !w.grounded || (!chassis && w.contact_body != Some(body)) {
            return zero;
        }
        if !chassis && row.is_multiple_of(STRIDE) {
            self.work.live.fetch_or(1 << i, Ordering::Relaxed);
        }
        let n = match row % STRIDE {
            0 | 1 => w.contact_normal,
            2 => c.forward,
            _ => c.right,
        };
        if chassis {
            (n, c.arm.cross(n))
        } else {
            (-n, c.ground_arm.cross(-n))
        }
    }
    fn row_velocity(&mut self, i: usize, v: f32) {
        self.work.velocity[i] = v;
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result {
        h.push_u32(self.binding.shared.id);
        h.push_u32(self.first as u32);
        Ok(())
    }
}
impl<P: WorldPos3 + 'static> UserConstraint for VehicleConstraint<P> {
    fn bodies(&self) -> &[BodyId] {
        core::slice::from_ref(&self.binding.chassis)
    }
    fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        self.work.active = false;
        let Ok(f) = self.binding.shared.load() else {
            ctx.rows_mut()[0].bias = f32::NAN;
            return;
        };
        if f.prepared_tick != Some(ctx.step) || f.setup.dt <= 0. {
            ctx.rows_mut().fill(Default::default());
            return;
        }
        self.work.active = true;
        *self.work.live.get_mut() = 0;
        self.work.frame = f;
        self.work.drive = self.binding.drive;
        self.work
            .import_spin(self.binding.tracks, self.binding.desc.wheels.len());
        // A cross-block bar needs both endpoint mobilities, even before its
        // partner's first sweep. Only the owner integrates and exports travel.
        let local = self.first..self.end;
        let indices = if self.binding.desc.anti_roll_bars.is_empty() {
            local.clone()
        } else {
            0..self.binding.desc.wheels.len()
        };
        for i in indices {
            let f = &self.work.frame;
            let c = f.corners[i];
            let w = f.wheels[i];
            let r = if self.binding.tracks {
                1.
            } else {
                self.binding.desc.wheels[i].radius
            };
            self.work.patches[i] = Patch::new(
                c,
                f.setup.chassis,
                w.contact_normal,
                r,
                self.work.drive.wheel(i).inertia,
            );
            if !local.contains(&i) {
                continue;
            }
            if self.split() && !self.binding.desc.anti_roll_bars.is_empty() {
                self.binding.shared.bar_travel[i].store(0, Ordering::Relaxed);
            }
            self.work.support[i] = (self.first..i)
                .find(|&j| f.wheels[j].contact_body == w.contact_body)
                .unwrap_or(i);
        }
    }
    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if !self.work.active {
            return;
        }
        let step = ctx.substep;
        let h = ctx.h;
        let rows = ctx.rows_mut();
        for (k, i) in (self.first..self.end).enumerate() {
            let p = &mut self.work.patches[i];
            let w = self.work.frame.wheels[i];
            let c = self.work.frame.corners[i];
            let row = &mut rows[k * STRIDE..][..STRIDE];
            if !w.grounded || (step == 0 && (c.warm == 0. || c.dynamic > 0.)) {
                row.fill(Default::default());
            }
            // Never replay impact, motor or brake impulses. Only the persistent
            // spring and projected passive lateral impulse are safe to seed.
            row[1].impulse = 0.;
            row[2].impulse = 0.;
            let ext = self.work.frame.ext_corners[i];
            let d = self.binding.desc.wheels[i];
            let warm_budget = if ext.custom_tire_active > 0.0 {
                custom_substep_budget(ext, row[0].impulse, h, self.work.frame.setup.dt)
            } else if d.tire.load_sensitivity > 0.0 {
                let ls = d.tire.load_sensitivity_scale(row[0].impulse / h);
                budget([w.grip[0] * ls, w.grip[1] * ls], row[0].impulse)
            } else {
                budget(w.grip, row[0].impulse)
            };
            row[3].impulse = project_tire(
                Vec2::new(0., row[3].impulse),
                warm_budget,
                surface_budget(ext, w.grip, d.tire, row[0].impulse, h),
            )
            .y;
            p.spring = 0.;
            p.stop = 0.;
            p.tire = Vec2::ZERO;
        }
        rows[self.base()..].fill(Default::default());
    }
    fn warm_start(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if !self.work.active {
            return;
        }
        for (k, i) in (self.first..self.end).enumerate() {
            let p = &mut self.work.patches[i];
            p.spring = ctx.rows()[k * STRIDE].impulse;
            p.tire.y = ctx.rows()[k * STRIDE + 3].impulse;
        }
    }
    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        if self.work.active && self.solve(ctx).is_err() {
            ctx.rows_mut()[0].bias = f32::NAN;
        }
    }
    fn store_impulses(&mut self, ctx: &ConstraintStageContext<'_>) {
        if !self.work.active {
            return;
        }
        let dt = self.work.frame.setup.dt;
        let final_step = (ctx.substep as f32 + 1.5) * ctx.h > dt;
        for i in self.first..self.end {
            let p = &mut self.work.patches[i];
            let c = self.work.frame.corners[i];
            if c.alignment > 0. {
                p.travel += p.normal_speed * ctx.h / c.alignment;
            }
            p.total_stop += p.stop;
            p.total += Vec3::new(p.tire.x, p.normal(), p.tire.y);
        }
        if !final_step {
            return;
        }
        if self.split()
            && let Ok(f) = self.binding.shared.load()
        {
            self.work.frame = f;
        }
        let base = self.base();
        let frame = &mut self.work.frame;
        for i in self.first..self.end {
            let p = self.work.patches[i];
            let w = &mut frame.wheels[i];
            let d = self.binding.desc.wheels[i];
            // export_spin already wrote all shared axes after the last solve.
            w.bump_impulse = p.total_stop;
            let angle = w.spin_angle + w.angular_velocity * dt;
            w.spin_angle = if abs_f32(angle) > core::f32::consts::PI {
                let (s, c) = sin_cos(angle);
                atan2(s, c)
            } else {
                angle
            };
            if w.grounded {
                let ext = frame.ext_corners[i];
                let speed = w.angular_velocity * d.radius;
                let reference = max_f32(abs_f32(p.speed.x), d.tire.static_speed);
                w.longitudinal_slip = (speed - p.speed.x) / max_f32(reference, abs_f32(speed));
                w.lateral_slip = atan2(p.speed.y, reference);
                w.suspension_force = p.total.y / dt;
                let force_budget = if ext.custom_tire_active > 0.0 {
                    custom_tick_budget(ext, p.total.y, dt)
                } else if d.tire.load_sensitivity > 0.0 {
                    let ls = d.tire.load_sensitivity_scale(w.suspension_force);
                    budget([w.grip[0] * ls, w.grip[1] * ls], w.suspension_force)
                } else {
                    budget(w.grip, w.suspension_force)
                };
                let j = project_tire(
                    Vec2::new(p.total.x / dt, p.total.z / dt),
                    force_budget,
                    surface_budget(ext, w.grip, d.tire, w.suspension_force, 1.),
                );
                w.longitudinal_force = j.x;
                w.lateral_force = j.y;
                w.aligning_torque = if ext.custom_tire_active > 0.0 {
                    if p.total.y > 0.0 {
                        ext.custom_aligning_torque
                    } else {
                        0.0
                    }
                } else if d.tire.pneumatic_trail > 0.0 {
                    flush_subnormal_f32(-d.tire.pneumatic_trail * w.lateral_force)
                } else {
                    0.0
                };
            } else {
                w.aligning_torque = 0.0;
            }
        }
        if self.first == 0
            && let Controls::Motorcycle(_, ref mut lean) = frame.controls
        {
            lean.active = frame.setup.lean_limit > 0.
                && self.work.patches[..2].iter().all(|p| p.normal() > 0.);
            lean.torque = ctx.rows()[base].impulse / ctx.h;
        }
        self.binding.shared.store(frame);
    }
}
impl<P: WorldPos3> Work<P> {
    fn import_spin(&mut self, tracks: bool, n: usize) {
        let f = &self.frame;
        for i in 0..n {
            let axis = self.drive.wheel_mut(i);
            axis.angular_velocity = if tracks {
                if i < n / 2 {
                    f.setup.belt_left
                } else {
                    f.setup.belt_right
                }
            } else {
                f.wheels[i].angular_velocity
            };
            axis.limit = f.corners[i].brake;
            axis.impulse = f.corners[i].brake_used;
        }
    }
    fn export_spin(&mut self, desc: &VehicleDesc3d, tracks: bool) {
        let n = desc.wheels.len();
        if tracks {
            self.frame.setup.belt_left = self.drive.wheel(0).angular_velocity;
            self.frame.setup.belt_right = self.drive.wheel(n / 2).angular_velocity;
        }
        for (i, d) in desc.wheels.iter().enumerate() {
            let axis = self.drive.wheel(i);
            self.frame.wheels[i].angular_velocity = if tracks {
                axis.angular_velocity / d.radius
            } else {
                axis.angular_velocity
            };
            self.frame.corners[i].brake_used = axis.impulse;
        }
    }
}
impl<P: WorldPos3 + 'static> VehicleConstraint<P> {
    fn base(&self) -> usize {
        (self.end - self.first) * STRIDE
    }
    fn split(&self) -> bool {
        self.binding.desc.wheels.len() > BATCH
    }
    fn solve(&mut self, ctx: &mut ConstraintStageContext<'_>) -> Result {
        let base = self.base();
        let split = self.split();
        let desc = &self.binding.desc;
        let n = desc.wheels.len();
        let tracks = self.binding.tracks;
        let work = &mut *self.work;
        if split {
            work.frame = self.binding.shared.load()?;
            work.import_spin(tracks, n);
        }
        let live = *work.live.get_mut();
        for i in self.first..self.end {
            if work.frame.corners[i].dynamic > 0. && live & (1 << i) == 0 {
                let wheel = &mut work.frame.wheels[i];
                *wheel = crate::WheelState3d {
                    angular_velocity: wheel.angular_velocity,
                    spin_angle: wheel.spin_angle,
                    steer_angle: wheel.steer_angle,
                    world_wheel_transform: wheel.world_wheel_transform,
                    suspension_length: desc.wheels[i].suspension.max_length,
                    ..Default::default()
                };
                work.frame.corners[i] = Default::default();
                work.frame.ext_corners[i] = Default::default();
            }
        }
        let f = &work.frame;
        let setup = f.setup;
        let mass = setup.chassis;
        let push = ctx.use_bias;
        let h = ctx.h;
        let rows = ctx.rows_mut();
        let mut chassis = Motion::default();
        let mut supports = [Motion::default(); MAX_WHEELS];
        let mut transfer = [0.; MAX_WHEELS];
        let sweeps = if desc.min_solver_substeps > 0 {
            let host_steps = ((setup.dt / h) + 0.5) as u32;
            let host_steps = if host_steps == 0 { 1 } else { host_steps };
            let ratio = desc.min_solver_substeps.div_ceil(host_steps);
            let ratio = if ratio == 0 { 1 } else { ratio };
            (6usize * ratio as usize).min(48)
        } else {
            6usize
        };
        let max_normal_substep = desc
            .max_wheel_impulse
            .map_or(0.0, |limit| limit * (h / setup.dt));

        // In-block PGS updates use the current host Jv. Accumulate only this
        // pass's changes locally, then let the host scatter the row deltas.
        for sweep in 0..sweeps {
            for bar in &desc.anti_roll_bars {
                let (l, r) = (bar.left, bar.right);
                let local = self.first..self.end;
                if !local.contains(&l) && !local.contains(&r) {
                    continue;
                }
                if !f.wheels[l].grounded || !f.wheels[r].grounded {
                    continue;
                }
                let diff = |i: usize| {
                    let p = work.patches[i];
                    let c = f.corners[i];
                    let travel = if local.contains(&i) {
                        p.travel + h * p.normal_speed / c.alignment
                    } else {
                        f32::from_bits(self.binding.shared.bar_travel[i].load(Ordering::Relaxed))
                    };
                    c.compression - travel
                };
                let inverse = work.patches[l].normal_inverse + work.patches[r].normal_inverse;
                let rate = bar.stiffness / (1. + bar.stiffness * h * h * inverse);
                let t = rate * (diff(l) - diff(r));
                transfer[l] = t;
                transfer[r] = -t;
            }
            let mut pivot = Vec3::ZERO;
            let mut load = 0.;
            for (k, i) in (self.first..self.end).enumerate() {
                let wheel = f.wheels[i];
                if !wheel.grounded {
                    continue;
                }
                let c = f.corners[i];
                let atten = f.ext_corners[i].rubble_attenuation;
                let normal = wheel.contact_normal;
                let ground = &mut supports[work.support[i]];
                let speed = work.velocity[k * STRIDE]
                    + normal.dot(chassis.at(c.arm) - ground.at(c.ground_arm) - c.prescribed);
                let mut compliance = desc.wheels[i].suspension.bump_stop_compliance;
                let mut damping_scale = 1.0;
                let mut max_normal = max_normal_substep;
                let p = &mut work.patches[i];
                if atten > 0.0 {
                    // Keep the suspension damping ratio consistent with the true two-body
                    // effective mass `1 / K_full` so chassis-tuned dampers do not overdamp
                    // a light dynamic rubble support into zero lift, soften bump-stop push,
                    // and bound the pairwise normal impulse by the light support's mass.
                    let chassis_k = max_zero_f32(normal.dot(mass.response(c.arm, normal)));
                    if p.normal_inverse > chassis_k && chassis_k > 0.0 {
                        damping_scale = sqrt_f32(clamp_f32(chassis_k / p.normal_inverse, 0.0, 1.0));
                    }
                    let softened = compliance * (1.0 + 2.0 * atten);
                    if softened.is_finite() {
                        compliance = softened;
                    }
                    let ground_inv = normal.dot(c.ground.translate(normal));
                    if ground_inv > 0.0 {
                        let rubble_cap = (1.0 / ground_inv) * (720.0 * h);
                        if rubble_cap.is_finite() && rubble_cap > 0.0 {
                            max_normal = if max_normal > 0.0 {
                                min_f32(max_normal, rubble_cap)
                            } else {
                                rubble_cap
                            };
                        }
                    }
                }
                let j = normal
                    * p.suspension(
                        c,
                        speed,
                        transfer[i],
                        h,
                        push,
                        setup.push_limit,
                        compliance,
                        damping_scale,
                        max_normal,
                    );
                chassis.add(mass, c.arm, j);
                ground.add(c.ground, c.ground_arm, -j);
                pivot += c.arm * p.normal();
                load += p.normal();
            }
            if self.first == 0 {
                let roll = setup.roll_axis;
                let inertia = mass.angular.mul_vec3(roll);
                let mobility = roll.dot(inertia);
                let old = rows[base].impulse;
                let rate = work.velocity[base] + roll.dot(chassis.w) - mobility * old;
                let limit =
                    if setup.lean_limit > 0. && work.patches[..2].iter().all(|p| p.normal() > 0.) {
                        setup.lean_limit * h
                    } else {
                        0.
                    };
                let damping = setup.lean_damping + h * self.binding.lean_stiffness;
                let j = clamp_f32(
                    (setup.lean_spring - damping * rate) * h / (1. + damping * h * mobility),
                    -limit,
                    limit,
                );
                rows[base].impulse = j;
                chassis.w += inertia * (j - old);
                // Cancel the roll-induced motion of the loaded contact line.
                let dv = if load > 0. {
                    setup.gravity_delta * h - (inertia * j).cross(pivot * (1. / load))
                } else {
                    setup.gravity_delta * h
                };
                for (index, (delta, inv, axis)) in [
                    (dv.x, mass.linear.x, Vec3::X),
                    (dv.y, mass.linear.y, Vec3::Y),
                    (dv.z, mass.linear.z, Vec3::Z),
                ]
                .into_iter()
                .enumerate()
                {
                    let row = &mut rows[base + 1 + index];
                    let next = if inv > 0. { delta / inv } else { 0. };
                    chassis.v += axis * ((next - row.impulse) * inv);
                    row.impulse = next;
                }
                let axis = setup.cone_axis;
                let inv = mass.angular.mul_vec3(axis);
                let k = axis.dot(inv);
                if k > 0. {
                    let row = &mut rows[base + 4];
                    let target = if push {
                        baryx_foundation::math::min_f32(setup.cone_error * 0.25 / h, 4.)
                    } else {
                        0.
                    };
                    let next = max_zero_f32(
                        row.impulse + (target - work.velocity[base + 4] - axis.dot(chassis.w)) / k,
                    );
                    chassis.w += inv * (next - row.impulse);
                    row.impulse = next;
                }
            }
            for ordinal in 0..self.end - self.first {
                let k = if sweep % 2 == 0 {
                    ordinal
                } else {
                    self.end - self.first - 1 - ordinal
                };
                let i = self.first + k;
                let w = f.wheels[i];
                if !w.grounded {
                    continue;
                }
                let c = f.corners[i];
                let ext = f.ext_corners[i];
                let ground = &mut supports[work.support[i]];
                let delta = chassis.at(c.arm) - ground.at(c.ground_arm) - c.prescribed;
                let velocity = Vec2::new(
                    work.velocity[k * STRIDE + 2] + delta.dot(c.forward),
                    work.velocity[k * STRIDE + 3] + delta.dot(c.right),
                );
                let p = &mut work.patches[i];
                let d = desc.wheels[i];
                let wheel_budget = if ext.custom_tire_active > 0.0 {
                    custom_substep_budget(ext, p.normal(), h, setup.dt)
                } else if d.tire.load_sensitivity > 0.0 {
                    let ls = d.tire.load_sensitivity_scale(p.normal() / h);
                    budget([w.grip[0] * ls, w.grip[1] * ls], p.normal())
                } else {
                    budget(w.grip, p.normal())
                };
                let change = p.solve_tire(
                    velocity,
                    d,
                    work.drive.wheel_mut(i),
                    if tracks { 1. } else { d.radius },
                    wheel_budget,
                    surface_budget(ext, w.grip, d.tire, p.normal(), h),
                )?;
                let j = c.forward * change.x + c.right * change.y;
                chassis.add(mass, c.arm, j);
                ground.add(c.ground, c.ground_arm, -j);
                if tracks {
                    work.drive
                        .sync(n / 2, [setup.shaft_left, setup.shaft_right]);
                }
            }
        }
        for (k, i) in (self.first..self.end).enumerate() {
            let p = &mut work.patches[i];
            let c = f.corners[i];
            if !f.wheels[i].grounded {
                continue;
            }
            let v = chassis.at(c.arm) - supports[work.support[i]].at(c.ground_arm) - c.prescribed;
            p.speed = Vec2::new(
                work.velocity[k * STRIDE + 2] + v.dot(c.forward),
                work.velocity[k * STRIDE + 3] + v.dot(c.right),
            );
            p.normal_speed = work.velocity[k * STRIDE] + v.dot(f.wheels[i].contact_normal);
            if split && !desc.anti_roll_bars.is_empty() {
                let predicted = p.travel + h * p.normal_speed / c.alignment;
                self.binding.shared.bar_travel[i].store(predicted.to_bits(), Ordering::Relaxed);
            }
            for (row, j) in rows[k * STRIDE..]
                .iter_mut()
                .zip([p.spring, p.stop, p.tire.x, p.tire.y])
            {
                row.impulse = j;
            }
        }
        work.export_spin(desc, tracks);
        if split {
            self.binding.shared.store(&work.frame);
        }
        Ok(())
    }
}

fn surface_budget(
    ext: CornerExt,
    grip: [f32; 2],
    tire: crate::TireSettings,
    load: f32,
    h: f32,
) -> Option<Vec2> {
    (ext.custom_tire_active > 0.).then(|| {
        let ls = tire.load_sensitivity_scale(load / h);
        budget([grip[0] * ls, grip[1] * ls], load)
    })
}

fn custom_substep_budget(ext: CornerExt, normal_impulse: f32, h: f32, dt: f32) -> Vec2 {
    if normal_impulse <= 0.0 || h <= 0.0 || dt <= 0.0 {
        return Vec2::ZERO;
    }
    let max_scale = clamp_f32(narrow_down_f32(f64::from(h) / f64::from(dt)), 0.0, 1.0);
    let scale = if ext.custom_ref_suspension_impulse > 0.0
        && f64::from(normal_impulse)
            < f64::from(ext.custom_ref_suspension_impulse) * f64::from(max_scale)
    {
        clamp_f32(
            (f64::from(normal_impulse) / f64::from(ext.custom_ref_suspension_impulse)) as f32,
            0.0,
            max_scale,
        )
    } else {
        max_scale
    };
    Vec2::new(
        flush_subnormal_f32(ext.custom_long_impulse * scale),
        flush_subnormal_f32(ext.custom_lat_impulse * scale),
    )
}

fn custom_tick_budget(ext: CornerExt, total_normal_impulse: f32, dt: f32) -> Vec2 {
    if total_normal_impulse <= 0.0 || dt <= 0.0 {
        return Vec2::ZERO;
    }
    let scale = if ext.custom_ref_suspension_impulse > 0.0
        && total_normal_impulse < ext.custom_ref_suspension_impulse
    {
        clamp_f32(
            (f64::from(total_normal_impulse) / f64::from(ext.custom_ref_suspension_impulse)) as f32,
            0.0,
            1.0,
        )
    } else {
        1.0
    };
    Vec2::new(
        flush_subnormal_f32((ext.custom_long_impulse / dt) * scale),
        flush_subnormal_f32((ext.custom_lat_impulse / dt) * scale),
    )
}
