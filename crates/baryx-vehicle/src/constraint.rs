//! World-owned vehicle constraint and deterministic solver work buffers.
use crate::{
    Result, VehicleDesc3d,
    desc::MAX_WHEELS,
    drivetrain::Drivetrain,
    mobility::{LinkPair, Mobility, Motion},
    patch::{Patch, budget, project_tire},
    state::{Controls, CornerExt, Frame, FrameCodec},
};
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_3d::{
    ArticulationLinkId, BodyId, ConstraintStageContext, MAX_USER_CONSTRAINT_ROWS_3D,
    UserConstraint, UserConstraint3d, Vec3, WorldPos3,
};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{
        Vec2, abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_f32, max_zero_f32, min_f32,
        narrow_down_f32, sin_cos, sqrt_f32,
    },
};
const STRIDE: usize = 4;
// Roll, three linear pivot/gravity components, and cone.
const BODY_ROWS: usize = 5;
pub(crate) const MAX_VEHICLE_ROWS: usize = MAX_WHEELS * STRIDE + BODY_ROWS;
const _: () = assert!(MAX_VEHICLE_ROWS <= MAX_USER_CONSTRAINT_ROWS_3D);

#[derive(Clone)]
pub(crate) struct Binding {
    pub block_order: u32,
    pub config: [u8; 32],
    pub kind: Kind,
    pub chassis: BodyId,
    pub desc: Arc<VehicleDesc3d>,
    pub tracks: bool,
    pub lean_stiffness: f32,
}
#[derive(Clone)]
pub(crate) enum Kind {
    Car,
    Motorcycle(Arc<crate::MotorcycleDesc3d>),
    Tracked(Arc<crate::TrackedVehicleDesc3d>),
}
impl Binding {
    // Both local registration and binary import derive the same solver topology.
    pub(crate) fn new(
        block_order: u32,
        chassis: BodyId,
        kind: Kind,
        desc: VehicleDesc3d,
    ) -> Result<(Self, Drivetrain)> {
        desc.validate()?;
        let (config, drive, lean_stiffness) = match &kind {
            Kind::Car => (desc.fingerprint(chassis)?, Drivetrain::new(&desc), 0.),
            Kind::Motorcycle(d) => (
                d.fingerprint(&desc, chassis)?,
                Drivetrain::new(&desc),
                d.lean_stiffness,
            ),
            Kind::Tracked(d) => (
                d.fingerprint(&desc, chassis)?,
                Drivetrain::tracks(&desc, d.roadwheels_per_side)?,
                0.,
            ),
        };
        Ok((
            Self {
                block_order,
                config,
                chassis,
                tracks: matches!(kind, Kind::Tracked(_)),
                kind,
                desc: Arc::new(desc),
                lean_stiffness,
            },
            drive,
        ))
    }

    pub fn block<P: WorldPos3>(&self, frame: Frame<P>, drive: Drivetrain) -> VehicleConstraint<P> {
        VehicleConstraint {
            binding: self.clone(),
            // Specialized controllers can restore an inline checkpoint into
            // a fresh constraint before it has prepared any contacts.
            pairs: if matches!(self.kind, Kind::Car) {
                Vec::new()
            } else {
                let n = self.desc.wheels.len();
                Vec::with_capacity(n * (n - 1) / 2)
            },
            frame,
            work: Box::new(Work {
                drive,
                patches: [Patch::default(); MAX_WHEELS],
                velocity: [0.; MAX_VEHICLE_ROWS],
                support: [0; MAX_WHEELS],
                coupled: [false; MAX_WHEELS],
                active: false,
            }),
        }
    }
}
struct Work {
    drive: Drivetrain,
    patches: [Patch; MAX_WHEELS],
    velocity: [f32; MAX_VEHICLE_ROWS],
    support: [usize; MAX_WHEELS],
    coupled: [bool; MAX_WHEELS],
    active: bool,
}
pub(crate) struct VehicleConstraint<P> {
    pub binding: Binding,
    pub(crate) pairs: Vec<LinkPair>,
    pub(crate) frame: Frame<P>,
    work: Box<Work>,
}
impl<P: WorldPos3 + 'static> Clone for VehicleConstraint<P> {
    fn clone(&self) -> Self {
        let mut block = self.binding.block(self.frame.clone(), self.work.drive);
        block.pairs.clone_from(&self.pairs);
        block
    }
    fn clone_from(&mut self, src: &Self) {
        self.binding = src.binding.clone();
        self.pairs.clone_from(&src.pairs);
        self.frame.clone_from(&src.frame);
        self.work.drive = src.work.drive;
        self.work.active = false;
    }
}
impl<P: WorldPos3 + 'static> UserConstraint3d for VehicleConstraint<P> {
    fn quarantine_on_solver_error(&self) -> bool {
        true
    }

    fn row_count(&self) -> usize {
        self.base() + BODY_ROWS
    }
    fn block_order(&self) -> u32 {
        self.binding.block_order
    }
    fn prevents_sleep(&self) -> bool {
        self.frame.setup.drive_active > 0.
            || self.frame.shift_time > 0.
            || self.frame.drivetrain.engine_rpm > self.binding.desc.engine.idle_rpm + 1.
            || self.frame.wheels[..self.binding.desc.wheels.len()]
                .iter()
                .any(|w| abs_f32(w.angular_velocity) > 0.17)
    }
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        for (c, w) in self.frame.corners[..self.binding.desc.wheels.len()]
            .iter()
            .zip(&self.frame.wheels)
        {
            if c.dynamic > 0.
                && let Some(id) = w.contact_body
                && !out.contains(&id)
            {
                out.push(id);
            }
        }
    }
    fn passive_dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        let f = &self.frame;
        for i in 0..self.binding.desc.wheels.len() {
            let c = f.corners[i];
            if c.dynamic == 0.
                && f.links[i].is_none()
                && c.ground != Mobility::default()
                && let Some(id) = f.wheels[i].contact_body
                && !out.contains(&id)
            {
                out.push(id);
            }
        }
    }
    fn articulation_support_links(&self, out: &mut Vec<ArticulationLinkId>) {
        out.extend(self.frame.links.iter().zip(&self.frame.wheels).filter_map(
            |(support, wheel)| {
                support
                    .filter(|_| wheel.grounded)
                    .and_then(|support| support.id)
            },
        ));
    }

    fn sync_live_articulation_supports(&mut self, live: &[ArticulationLinkId]) {
        // A current-tick import still needs explicit rebind. Leave its unbound
        // witnesses in place so prepare_step suppresses the entire block.
        self.retain_supports(|id| id.is_none_or(|id| live.contains(&id)));
    }

    fn link_jacobian(&self, row: usize, link: ArticulationLinkId) -> (Vec3, Vec3) {
        let i = row / STRIDE;
        if !self.work.active
            || row >= self.base()
            || !self.frame.wheels[i].grounded
            || self.frame.links[i].and_then(|support| support.id) != Some(link)
        {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let axis = -self.wheel_row_axis(row);
        (axis, self.frame.corners[i].ground_arm.cross(axis))
    }

    fn jacobian(&self, row: usize, body: BodyId) -> (Vec3, Vec3) {
        let zero = (Vec3::ZERO, Vec3::ZERO);
        if !self.work.active {
            return zero;
        }
        let chassis = body == self.binding.chassis;
        let f = &self.frame;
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
        let i = row / STRIDE;
        let c = f.corners[i];
        let w = f.wheels[i];
        if !w.grounded || (!chassis && (!self.work.coupled[i] || w.contact_body != Some(body))) {
            return zero;
        }
        let n = self.wheel_row_axis(row);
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
        h.push_u32(self.binding.block_order);
        FrameCodec::new(self.binding.config, &self.binding.desc, self.frame.controls).visit(
            &self.frame,
            &self.pairs,
            |word| h.push_u32(word),
        );
        Ok(())
    }
}
impl<P: WorldPos3 + 'static> UserConstraint for VehicleConstraint<P> {
    fn bodies(&self) -> &[BodyId] {
        core::slice::from_ref(&self.binding.chassis)
    }
    fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        self.work.active = false;
        if self.frame.prepared_tick != Some(ctx.step) {
            self.retain_supports(|id| id.is_some());
            ctx.rows_mut().fill(Default::default());
            return;
        }
        let f = &self.frame;
        if f.setup.dt <= 0. || f.links.iter().flatten().any(|support| support.id.is_none()) {
            ctx.rows_mut().fill(Default::default());
            return;
        }
        self.work.active = true;
        self.work.drive.import_spin(
            &self.frame,
            self.binding.tracks,
            self.binding.desc.wheels.len(),
        );
        let live = ctx.live_supports();
        let sleeping = ctx.sleeping_supports();
        for i in 0..self.binding.desc.wheels.len() {
            // The host has closed all wakes for the tick. Passive contacts use the
            // same response as active ones only when their deck is now live, stay
            // uncoupled if the deck is still alive and sleeping, and detach if the
            // deck was destroyed or disabled before the solve.
            let body = self.frame.wheels[i].contact_body;
            let has_dynamic_deck = self.frame.links[i].is_none()
                && self.frame.corners[i].ground != Mobility::default();
            let coupled =
                self.frame.links[i].is_none() && body.is_some_and(|id| live.contains(&id));
            let sleeping_passive = has_dynamic_deck
                && self.frame.corners[i].dynamic == 0.
                && body.is_some_and(|id| sleeping.contains(&id));
            self.work.coupled[i] = coupled;
            if (self.frame.corners[i].dynamic > 0. && !coupled)
                || (has_dynamic_deck
                    && self.frame.corners[i].dynamic == 0.
                    && !coupled
                    && !sleeping_passive)
            {
                let axis = self.work.drive.wheel(i);
                self.frame.detach(
                    i,
                    self.binding.desc.wheels[i].suspension.max_length,
                    axis.limit,
                    axis.impulse,
                );
            }
            let f = &self.frame;
            let c = f.corners[i];
            let ground = if coupled {
                c.ground
            } else {
                Mobility::default()
            };
            let w = f.wheels[i];
            let r = if self.binding.tracks {
                1.
            } else {
                self.binding.desc.wheels[i].radius
            };
            let link = f.links[i].as_ref();
            self.work.patches[i] = Patch::with_response(
                c,
                w.contact_normal,
                r,
                self.work.drive.wheel(i).inertia,
                |axis| {
                    let support = link.map_or_else(
                        || ground.response(c.ground_arm, axis),
                        |link| link.response(c.ground_arm, axis).at(c.ground_arm),
                    );
                    f.setup.chassis.response(c.arm, axis) + support
                },
            );
            self.work.support[i] = (0..i)
                .find(|&j| match link {
                    Some(link) => f.links[j].is_some_and(|other| other.id == link.id),
                    None => f.links[j].is_none() && f.wheels[j].contact_body == w.contact_body,
                })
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
        for i in 0..self.binding.desc.wheels.len() {
            let p = &mut self.work.patches[i];
            let w = self.frame.wheels[i];
            let c = self.frame.corners[i];
            let row = &mut rows[i * STRIDE..][..STRIDE];
            if !w.grounded || (step == 0 && (c.warm == 0. || self.work.coupled[i])) {
                row.fill(Default::default());
            }
            // Never replay impact, motor or brake impulses. Only the persistent
            // spring and projected passive lateral impulse are safe to seed.
            row[1].impulse = 0.;
            row[2].impulse = 0.;
            let ext = self.frame.ext_corners[i];
            let d = self.binding.desc.wheels[i];
            let warm_budget = if ext.custom_tire_active > 0.0 {
                custom_substep_budget(ext, row[0].impulse, h, self.frame.setup.dt)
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
        for i in 0..self.binding.desc.wheels.len() {
            let p = &mut self.work.patches[i];
            p.spring = ctx.rows()[i * STRIDE].impulse;
            p.tire.y = ctx.rows()[i * STRIDE + 3].impulse;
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
        let dt = self.frame.setup.dt;
        let final_step = (ctx.substep as f32 + 1.5) * ctx.h > dt;
        for i in 0..self.binding.desc.wheels.len() {
            let p = &mut self.work.patches[i];
            let c = self.frame.corners[i];
            if c.alignment > 0. {
                p.travel += p.normal_speed * ctx.h / c.alignment;
            }
            p.total_stop += p.stop;
            p.total += Vec3::new(p.tire.x, p.normal(), p.tire.y);
        }
        if !final_step {
            return;
        }
        let base = self.base();
        let frame = &mut self.frame;
        for i in 0..self.binding.desc.wheels.len() {
            let p = self.work.patches[i];
            let w = &mut frame.wheels[i];
            let d = self.binding.desc.wheels[i];
            // export_spin already wrote all shared axes after the last solve.
            let angle = w.spin_angle + w.angular_velocity * dt;
            w.spin_angle = if abs_f32(angle) > core::f32::consts::PI {
                let (s, c) = sin_cos(angle);
                atan2(s, c)
            } else {
                angle
            };
            w.bump_impulse = p.total_stop;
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
        if let Controls::Motorcycle(_, ref mut lean) = frame.controls {
            lean.active = frame.setup.lean_limit > 0.
                && self.work.patches[..2].iter().all(|p| p.normal() > 0.);
            lean.torque = ctx.rows()[base].impulse / ctx.h;
        }
    }
}
impl Drivetrain {
    fn import_spin<P: WorldPos3>(&mut self, f: &Frame<P>, tracks: bool, n: usize) {
        for i in 0..n {
            let axis = self.wheel_mut(i);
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
    fn export_spin<P: WorldPos3>(
        &mut self,
        frame: &mut Frame<P>,
        desc: &VehicleDesc3d,
        tracks: bool,
    ) {
        let n = desc.wheels.len();
        if tracks {
            frame.setup.belt_left = self.wheel(0).angular_velocity;
            frame.setup.belt_right = self.wheel(n / 2).angular_velocity;
        }
        for (i, d) in desc.wheels.iter().enumerate() {
            let axis = self.wheel(i);
            frame.wheels[i].angular_velocity = if tracks {
                axis.angular_velocity / d.radius
            } else {
                axis.angular_velocity
            };
            frame.corners[i].brake_used = axis.impulse;
        }
    }
}
impl<P: WorldPos3 + 'static> VehicleConstraint<P> {
    // A pair is valid only while both of its wheel witnesses survive.
    pub(crate) fn retain_supports(&mut self, keep: impl Fn(Option<ArticulationLinkId>) -> bool) {
        self.frame.retain_supports(&self.binding.desc, keep);
        self.pairs
            .retain(|pair| pair.wheels.iter().all(|&i| self.frame.links[i].is_some()));
    }

    pub(crate) fn drivetrain(&self) -> Drivetrain {
        self.work.drive
    }

    fn wheel_row_axis(&self, row: usize) -> Vec3 {
        let i = row / STRIDE;
        match row % STRIDE {
            0 | 1 => self.frame.wheels[i].contact_normal,
            2 => self.frame.corners[i].forward,
            _ => self.frame.corners[i].right,
        }
    }

    fn base(&self) -> usize {
        self.binding.desc.wheels.len() * STRIDE
    }
    fn solve(&mut self, ctx: &mut ConstraintStageContext<'_>) -> Result {
        let base = self.base();
        let desc = &self.binding.desc;
        let n = desc.wheels.len();
        let tracks = self.binding.tracks;
        let work = &mut *self.work;
        let f = &self.frame;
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
                if !f.wheels[l].grounded || !f.wheels[r].grounded {
                    continue;
                }
                let diff = |i: usize| {
                    let p = work.patches[i];
                    let c = f.corners[i];
                    let travel = p.travel + h * p.normal_speed / c.alignment;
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
            for i in 0..n {
                let wheel = f.wheels[i];
                if !wheel.grounded {
                    continue;
                }
                let c = f.corners[i];
                let atten = if work.coupled[i] {
                    f.ext_corners[i].rubble_attenuation
                } else {
                    0.
                };
                let normal = wheel.contact_normal;
                let ground = supports[work.support[i]];
                let speed = work.velocity[i * STRIDE]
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
                if work.coupled[i] || f.links[i].is_some() {
                    f.scatter_support(&mut supports, &self.pairs, work.support[i], c, -j);
                }
                pivot += c.arm * p.normal();
                load += p.normal();
            }
            {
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
                let denominator = 1. + damping * h * mobility;
                let numerator = (setup.lean_spring - damping * rate) * h;
                let j = if denominator > 0. && denominator.is_finite() && numerator.is_finite() {
                    clamp_f32(numerator / denominator, -limit, limit)
                } else {
                    0.
                };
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
            for ordinal in 0..n {
                let i = if sweep % 2 == 0 {
                    ordinal
                } else {
                    n - 1 - ordinal
                };

                let w = f.wheels[i];
                if !w.grounded {
                    continue;
                }
                let c = f.corners[i];
                let ext = f.ext_corners[i];
                let ground = supports[work.support[i]];
                let delta = chassis.at(c.arm) - ground.at(c.ground_arm) - c.prescribed;
                let velocity = Vec2::new(
                    work.velocity[i * STRIDE + 2] + delta.dot(c.forward),
                    work.velocity[i * STRIDE + 3] + delta.dot(c.right),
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
                if work.coupled[i] || f.links[i].is_some() {
                    f.scatter_support(&mut supports, &self.pairs, work.support[i], c, -j);
                }
                if tracks {
                    work.drive
                        .sync(n / 2, [setup.shaft_left, setup.shaft_right]);
                }
            }
        }
        for i in 0..n {
            let p = &mut work.patches[i];
            let c = f.corners[i];
            if !f.wheels[i].grounded {
                continue;
            }
            let v = chassis.at(c.arm) - supports[work.support[i]].at(c.ground_arm) - c.prescribed;
            p.speed = Vec2::new(
                work.velocity[i * STRIDE + 2] + v.dot(c.forward),
                work.velocity[i * STRIDE + 3] + v.dot(c.right),
            );
            p.normal_speed = work.velocity[i * STRIDE] + v.dot(f.wheels[i].contact_normal);
            for (row, j) in rows[i * STRIDE..]
                .iter_mut()
                .zip([p.spring, p.stop, p.tire.x, p.tire.y])
            {
                row.impulse = j;
            }
        }
        work.drive.export_spin(&mut self.frame, desc, tracks);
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

impl<P: WorldPos3> Frame<P> {
    pub(crate) fn retain_supports(
        &mut self,
        desc: &VehicleDesc3d,
        keep: impl Fn(Option<ArticulationLinkId>) -> bool,
    ) {
        for (i, desc) in desc.wheels.iter().enumerate() {
            if let Some(link) = self.links[i]
                && !keep(link.id)
            {
                let c = self.corners[i];
                self.detach(i, desc.suspension.max_length, c.brake, c.brake_used);
            }
        }
    }

    fn scatter_support(
        &self,
        supports: &mut [Motion; MAX_WHEELS],
        pairs: &[LinkPair],
        source: usize,
        corner: crate::state::Corner,
        j: Vec3,
    ) {
        let Some(link) = self.links[source].as_ref() else {
            supports[source].add(corner.ground, corner.ground_arm, j);
            return;
        };
        let delta = link.response(corner.ground_arm, j);
        supports[source].v += delta.v;
        supports[source].w += delta.w;
        for pair in pairs {
            let [a, b] = pair.wheels;
            let destination = if a == source {
                b
            } else if b == source {
                a
            } else {
                continue;
            };
            let delta = pair.response(source, corner.ground_arm, j);
            supports[destination].v += delta.v;
            supports[destination].w += delta.w;
        }
    }
    fn detach(&mut self, i: usize, max_length: f32, brake: f32, brake_used: f32) {
        let wheel = &mut self.wheels[i];
        *wheel = crate::WheelState3d {
            angular_velocity: wheel.angular_velocity,
            spin_angle: wheel.spin_angle,
            steer_angle: wheel.steer_angle,
            world_wheel_transform: wheel.world_wheel_transform,
            suspension_length: max_length,
            ..Default::default()
        };
        // A lost contact leaves its axle (possibly shared by a belt) braking.
        self.corners[i] = crate::state::Corner {
            brake,
            brake_used,
            ..Default::default()
        };
        self.ext_corners[i] = Default::default();
        self.links[i] = None;
    }
}

#[test]
fn eccentric_hinge_transfers_wheel_impulses_reciprocally_without_adding_energy() {
    use crate::{SpringSettings, VehicleController3d, WheelDesc3d};
    use baryx_3d::*;
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    // Izz = 2 * 0.25 + 0.125 * 2^2 = 1 about the hinge.
    let body = LinkBody::from_diagonal(0.125, Vec3::ZERO, Vec3::splat(0.25));
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: None,
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    tree.add_link(
        1,
        Transform3 {
            p: Vec3::X * 2.,
            q: Quat::IDENTITY,
        },
        body,
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    let tree = w.create_articulation(tree).unwrap();
    let points = [-0.5, 0.5].map(|z| Vec3::new(1., 0., z));
    for (i, p) in points.into_iter().enumerate() {
        let link = w.articulation_link(tree, i + 1).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.4, 0.1, 0.4)).unwrap(),
        ));
        shape.local_transform.p = p - w.articulation_link_pose(link).unwrap().p - Vec3::Y * 0.1;
        w.attach_articulation_shape(link, shape).unwrap();
    }
    let mut chassis = BodyDesc3d::dynamic_at(Vec3::new(1., 0.75, 0.));
    chassis.fixed_rotation = true;
    chassis.linear_velocity = -Vec3::Y;
    let chassis = w.create_body(chassis).unwrap();
    let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()));
    hull.density = 80.; // 10 kg
    w.attach_shape(chassis, hull).unwrap();
    let wheels = points.map(|p| {
        let mut wheel = WheelDesc3d::new(p - Vec3::X);
        wheel.suspension.spring = SpringSettings::Rates {
            stiffness: 100.,
            bump_damping: 1e7,
            rebound_damping: 1e7,
        };
        wheel
    });
    let mut car =
        VehicleController3d::register(&mut w, 1, chassis, VehicleDesc3d::new(wheels.into()))
            .unwrap();
    let dt = 1. / 60.;
    car.prepare_step(&mut w, dt, Default::default()).unwrap();
    let block = w
        .user_constraint::<VehicleConstraint<Vec3>>(car.constraint_id())
        .unwrap();
    let [pair] = block.pairs.as_slice() else {
        panic!("expected one support pair")
    };
    // Wheel 1 is B. The stored B -> A block has [vy,wz] rows [[0,0],[2,1]].
    assert_eq!(pair.wheels, [1, 0]);
    assert_eq!([pair.cross[1][5], pair.cross[5][1]], [0., 2.]);
    // The singular diagonal at A makes a transposed wire block fail PSD validation.
    let codec = FrameCodec::new(
        block.binding.config,
        &block.binding.desc,
        block.frame.controls,
    );
    let mut bytes = Vec::new();
    codec.visit(&block.frame, &block.pairs, |x| {
        bytes.extend_from_slice(&x.to_le_bytes())
    });
    let (decoded, pairs) = codec.decode(&bytes).unwrap();
    assert_eq!(pairs, block.pairs);
    let block = w
        .user_constraint_mut::<VehicleConstraint<Vec3>>(car.constraint_id())
        .unwrap();
    block.frame = decoded;
    block.pairs = pairs;
    car.restore_prepared_supports(&mut w).unwrap();
    let block = w
        .user_constraint::<VehicleConstraint<Vec3>>(car.constraint_id())
        .unwrap();
    let frame = &block.frame;
    for source in 0..2 {
        let mut supports = [Motion::default(); MAX_WHEELS];
        frame.scatter_support(
            &mut supports,
            &block.pairs,
            source,
            frame.corners[source],
            Vec3::Y,
        );
        for i in 0..2 {
            let motion = supports[i];
            assert_eq!(motion.w, Vec3::Z);
            assert_eq!(motion.v, Vec3::Y * (2. * i as f32));
            assert_eq!(motion.at(frame.corners[i].ground_arm).y, 1.);
        }
    }
    w.step(dt).unwrap();
    let omega = w
        .articulation_link_velocity(w.articulation_link(tree, 1).unwrap())
        .unwrap()
        .angular
        .z;
    let v = w.body_velocity(chassis).unwrap().0;
    let energy = 5. * v.length_squared() + 0.5 * omega * omega;
    assert!(omega < -0.8 && energy <= 5. + 1e-5, "{omega}, {energy} J");
}

#[test]
fn eccentric_wheel_jacobian_matches_com_response_at_large_origins() {
    use crate::{VehicleController3d, WheelDesc3d};
    use baryx_3d::*;
    let run = |origin: Vec3| {
        let mut world = World3d::new();
        let body = LinkBody::from_diagonal(1., Vec3::X * 0.5, Vec3::ONE);
        let tree = ArticulationTree::new(Base::Floating(body), Transform3::IDENTITY).unwrap();
        let tree = world.create_articulation_at(tree, origin).unwrap();
        let link = world.articulation_link(tree, 0).unwrap();
        let mut road = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()));
        road.local_transform.p = Vec3::X - Vec3::Y * 0.25;
        world.attach_articulation_shape(link, road).unwrap();
        let chassis = world
            .create_body(BodyDesc3d::dynamic_at(origin + Vec3::Y * 0.7))
            .unwrap();
        world
            .attach_shape(
                chassis,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap())),
            )
            .unwrap();
        let mut car = VehicleController3d::register(
            &mut world,
            1,
            chassis,
            VehicleDesc3d::new(alloc::vec![WheelDesc3d::new(Vec3::X)]),
        )
        .unwrap();
        car.prepare_step(&mut world, 1. / 60., Default::default())
            .unwrap();
        let block = world
            .user_constraint_mut::<VehicleConstraint<Vec3>>(car.constraint_id())
            .unwrap();
        let c = block.frame.corners[0];
        let mut supports = [Motion::default(); MAX_WHEELS];
        block
            .frame
            .scatter_support(&mut supports, &block.pairs, 0, c, Vec3::Y);
        assert_eq!(supports[0].at(c.ground_arm).y, 1.25);
        block.work.active = true;
        let (j, l) = block.link_jacobian(0, link);
        world
            .apply_articulation_link_impulse_at_com_offset(link, Vec3::ZERO, -j, -l)
            .unwrap();
        let v = world.articulation_link_velocity(link).unwrap();
        assert_eq!(v.angular, Vec3::Z * 0.5);
        assert_eq!(v.linear + v.angular.cross(Vec3::X), Vec3::Y * 1.25);
        (v.linear, v.angular)
    };
    assert_eq!(run(Vec3::ZERO), run(Vec3::X * 8_388_608.));
}
