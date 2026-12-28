use baryx_foundation::math::{abs_f32, abs_f64, clamp_f32, clamp_f64, max_f64, max_zero_f32};

use crate::{
    DifferentialKind, DrivetrainState, Gear, Result, TransmissionMode, VehicleDesc3d, VehicleInput,
    desc::MAX_WHEELS, finite,
};

#[derive(Clone, Copy, Default)]
pub(crate) struct WheelSpin {
    pub inertia: f32,
    pub angular_velocity: f32,
    pub limit: f32,
    pub impulse: f32,
}

impl WheelSpin {
    pub fn solve_brake(&mut self) -> Result {
        let stop = self.stop_impulse(0.0);
        finite(stop.is_finite())?;
        let next = clamp_f32(stop, -self.limit, self.limit);
        self.angular_velocity = if next == stop {
            0.0
        } else {
            self.angular_velocity + (next - self.impulse) * (1.0 / self.inertia)
        };
        self.impulse = next;
        finite(self.angular_velocity.is_finite())
    }

    pub fn stop_impulse(&self, tire_delta: f32) -> f32 {
        self.impulse + tire_delta - self.angular_velocity * self.inertia
    }

    pub fn can_hold(&self, stop: f32) -> bool {
        self.limit > 0.0 && abs_f32(stop) <= self.limit
    }

    pub fn spin_after(&self, tire_delta: f64) -> f64 {
        let inertia = f64::from(self.inertia);
        let limit = f64::from(self.limit);
        let stop =
            f64::from(self.impulse) + tire_delta - f64::from(self.angular_velocity) * inertia;
        (clamp_f64(stop, -limit, limit) - stop) / inertia
    }

    /// Exact zero of spin speed minus contact speed, including brake saturation.
    pub fn zero_slip_delta(&self, radius: f64, speed: f64, inverse: f64) -> f64 {
        let inertia = f64::from(self.inertia);
        let stop = f64::from(self.impulse) - f64::from(self.angular_velocity) * inertia;
        let limit = f64::from(self.limit);
        let rolling = inverse + radius * radius / inertia;
        for brake in [-limit, limit] {
            let delta = ((brake - stop) * radius / inertia - speed) / rolling;
            let required = stop + delta * radius;
            if (brake == -limit && required <= -limit) || (brake == limit && required >= limit) {
                return delta;
            }
        }
        if inverse > 0.0 {
            -speed / inverse
        } else {
            (clamp_f64(stop, -limit, limit) - stop) / radius
        }
    }

    pub fn spin_at_limit(&self, stop: f32) -> f32 {
        let next = clamp_f32(stop, -self.limit, self.limit);
        self.angular_velocity + (next - self.impulse) * (1.0 / self.inertia)
    }
}

/// Per-tick rotational rows. Both wheels of a locked axle address the same
/// angular degree of freedom, including its inertia and combined brake budget.
#[derive(Clone, Copy)]
pub(crate) struct Drivetrain {
    pub banks: [crate::tracked::TrackBank; 2],
    wheel_axes: [usize; MAX_WHEELS],
    axes: [WheelSpin; MAX_WHEELS],
}

impl Drivetrain {
    pub fn new(desc: &VehicleDesc3d) -> Self {
        let mut wheel_axes = core::array::from_fn(|index| index);
        for diff in &desc.differentials {
            if diff.kind == DifferentialKind::Locked {
                wheel_axes[diff.right] = diff.left;
            }
        }
        let mut axes = [WheelSpin::default(); MAX_WHEELS];
        for (&axis, wheel) in wheel_axes.iter().zip(&desc.wheels) {
            axes[axis].inertia += wheel.inertia;
        }
        Self {
            wheel_axes,
            axes,
            banks: Default::default(),
        }
    }

    // All roadwheels of a bank act on the same spin row, even at partial support.
    pub fn tracks(desc: &VehicleDesc3d, per_side: usize) -> Result<Self> {
        let mut drive = Self::new(desc);
        drive.axes.fill(WheelSpin::default());
        for (side, wheels) in desc.wheels.chunks_exact(per_side).enumerate() {
            let start = side * per_side;
            drive.wheel_axes[start..start + per_side].fill(start);
            drive.banks[side] = crate::tracked::TrackBank::resolve(wheels)?;
            drive.axes[start].inertia = drive.banks[side].inertia;
        }
        Ok(drive)
    }

    pub fn sync(&mut self, n: usize, ratios: [f32; 2]) {
        let [l, r] = ratios;
        let a = self.axes[0];
        let b = self.axes[n];
        let (il, ir) = (f64::from(a.inertia), f64::from(b.inertia));
        let (l, r) = (f64::from(l), f64::from(r));
        // J = [r,-l]. Project onto its nullspace in the belt mass metric.
        // The factored form avoids cancellation on a stationary or braked side.
        let denom = l * l * il + r * r * ir;
        if denom > 0. {
            let speed = (l * il * f64::from(a.angular_velocity)
                + r * ir * f64::from(b.angular_velocity))
                / denom;
            let energy = |x: f32, y: f32| {
                il * f64::from(x) * f64::from(x) + ir * f64::from(y) * f64::from(y)
            };
            let (mut x, mut y) = ((l * speed) as f32, (r * speed) as f32);
            // Nearest rounding can inject a few ulps on repeated projection.
            if energy(x, y) > energy(a.angular_velocity, b.angular_velocity) {
                let toward_zero = |v: f64| {
                    let m = baryx_foundation::math::narrow_down_f32(abs_f64(v));
                    if v < 0. { -m } else { m }
                };
                x = toward_zero(l * speed);
                y = toward_zero(r * speed);
            }
            self.axes[0].angular_velocity = x;
            self.axes[n].angular_velocity = y;
        }
    }
    /// Motor torque falls to zero at no-load speed, even on an unloaded bank.
    pub fn motor(
        &mut self,
        index: usize,
        speed: f32,
        torque: f32,
        max_speed: f32,
        brake: f32,
        dt: f32,
    ) -> Result {
        let axis = self.wheel_mut(index);
        let along_drive = if torque < 0.0 { -speed } else { speed };
        let scale = clamp_f32(1.0 - along_drive / max_speed, 0.0, 1.0);
        let delta = f64::from(torque) * f64::from(scale) * f64::from(dt) / f64::from(axis.inertia);
        let next = f64::from(speed) + delta;
        axis.angular_velocity = if delta > 0.0 && next > f64::from(max_speed) {
            max_speed
        } else if delta < 0.0 && next < -f64::from(max_speed) {
            -max_speed
        } else {
            next as f32
        };
        axis.limit = brake * dt;
        axis.impulse = 0.0;
        finite(axis.limit.is_finite())?;
        axis.solve_brake()
    }

    pub fn wheel(&self, index: usize) -> &WheelSpin {
        &self.axes[self.wheel_axes[index]]
    }

    pub fn wheel_mut(&mut self, index: usize) -> &mut WheelSpin {
        &mut self.axes[self.wheel_axes[index]]
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct DriveWheel {
    pub angular_velocity: f32,
    pub longitudinal_slip: f32,
    pub grounded: bool,
}

pub(crate) struct DriveFrame {
    pub drivetrain: DrivetrainState,
    pub shift_time: f32,
    pub previous_rpm: f32,
    pub clutch: f32,
    pub wheels: [DriveWheel; MAX_WHEELS],
}

#[cfg(test)]
impl DriveFrame {
    fn new(idle_rpm: f32) -> Self {
        Self {
            drivetrain: DrivetrainState {
                gear: Gear::Forward(1),
                engine_rpm: idle_rpm,
            },
            shift_time: 0.,
            previous_rpm: 0.,
            clutch: 0.,
            wheels: [DriveWheel::default(); MAX_WHEELS],
        }
    }
}

pub(crate) struct DrivetrainModulation<'a> {
    pub drive_scales: &'a [f32],
    pub brake_scales: &'a [f32],
    pub extra_brakes: &'a [f32],
}

pub(crate) fn advance(
    desc: &VehicleDesc3d,
    frame: &mut DriveFrame,
    input: VehicleInput,
    dt: f32,
    drivetrain: &mut Drivetrain,
) -> Result {
    advance_with_modulation(desc, frame, input, dt, drivetrain, None)
}

pub(crate) fn advance_modulated(
    desc: &VehicleDesc3d,
    frame: &mut DriveFrame,
    input: VehicleInput,
    dt: f32,
    drivetrain: &mut Drivetrain,
    modulation: DrivetrainModulation<'_>,
) -> Result {
    advance_with_modulation(desc, frame, input, dt, drivetrain, Some(modulation))
}

fn advance_with_modulation(
    desc: &VehicleDesc3d,
    frame: &mut DriveFrame,
    input: VehicleInput,
    dt: f32,
    drivetrain: &mut Drivetrain,
    modulation: Option<DrivetrainModulation<'_>>,
) -> Result {
    let engine = &desc.engine;
    let transmission = &desc.transmission;
    let mut gear = frame.drivetrain.gear;
    let previous = frame.drivetrain.engine_rpm;
    frame.shift_time = max_zero_f32(frame.shift_time - dt);
    if let Some(selection) = input.gear
        && !(transmission.mode == TransmissionMode::Automatic
            && matches!(selection, Gear::Forward(_))
            && matches!(gear, Gear::Forward(_)))
    {
        if gear != selection {
            frame.shift_time = transmission.shift_interval;
        }
        gear = selection;
    }

    let carrier = carrier_speed(desc, frame);
    let mut ratio = gear_ratio(desc, gear);
    let mut rpm = shaft_rpm(carrier, ratio);
    finite(rpm.is_finite())?;
    if transmission.mode == TransmissionMode::Automatic
        && frame.shift_time == 0.0
        && let Gear::Forward(number) = gear
    {
        let traction = desc
            .differentials
            .iter()
            .flat_map(|d| [d.left, d.right])
            .all(|i| {
                let w = frame.wheels[i];
                w.grounded
                    && abs_f32(w.longitudinal_slip) <= desc.wheels[i].tire.longitudinal.peak_slip
            });
        let next = if traction
            && rpm >= frame.previous_rpm
            && rpm >= transmission.upshift_rpm
            && usize::from(number) < transmission.forward_ratios.len()
        {
            number + 1
        } else if rpm <= transmission.downshift_rpm && number > 1 {
            number - 1
        } else {
            number
        };
        if next != number {
            let next_gear = Gear::Forward(next);
            let next_ratio = gear_ratio(desc, next_gear);
            let next_rpm = shaft_rpm(carrier, next_ratio);
            // A gear must put the carrier on the safe side of the threshold
            // for shifting back at the same wheel speed.
            let stays = if next > number {
                next_rpm > transmission.downshift_rpm
            } else {
                next_rpm < transmission.upshift_rpm
            };
            if next_rpm.is_finite() && stays {
                gear = next_gear;
                ratio = next_ratio;
                rpm = next_rpm;
                frame.shift_time = transmission.shift_interval;
            }
        }
    }
    frame.previous_rpm = clamp_f32(rpm, engine.idle_rpm, engine.redline_rpm);
    frame.drivetrain.gear = gear;
    finite(rpm.is_finite())?;

    // The first tenth of a shift interrupts torque, then the clutch ramps
    // to full strength over the next quarter. The remainder is shift latency.
    let phase = if transmission.shift_interval > 0. {
        1. - frame.shift_time / transmission.shift_interval
    } else {
        1.
    };
    let engagement = clamp_f32((phase - 0.1) / 0.25, 0., 1.) * (1. - frame.clutch);
    let rpm = clamp_f32(previous, engine.idle_rpm, engine.redline_rpm);
    let motor = if rpm >= engine.redline_rpm {
        0.
    } else {
        let curve = &engine.torque_curve;
        let upper = curve.partition_point(|p| p.rpm <= rpm);
        let a = curve[upper.saturating_sub(1)];
        let b = curve[upper];
        (a.torque + (b.torque - a.torque) * ((rpm - a.rpm) / (b.rpm - a.rpm))) * input.throttle
    };
    // Project angular momentum and implicit viscous damping onto each spin
    // degree of freedom once. A locked pair shares both contributions.
    let mut sums = [[0.0f64; 3]; MAX_WHEELS];
    for (index, wheel) in desc.wheels.iter().enumerate() {
        let inertia = f64::from(wheel.inertia);
        let sum = &mut sums[drivetrain.wheel_axes[index]];
        sum[0] += inertia * f64::from(frame.wheels[index].angular_velocity);
        sum[1] += inertia;
        sum[2] += inertia * f64::from(wheel.angular_damping);
    }
    for (axis, [momentum, inertia, damping]) in drivetrain.axes.iter_mut().zip(sums) {
        if inertia > 0. {
            axis.angular_velocity = (momentum / (inertia + f64::from(dt) * damping)) as f32;
            axis.impulse = 0.;
            axis.limit = 0.;
        }
    }
    let mut weights = [0.0f64; MAX_WHEELS];
    let center = |d: &crate::DifferentialDesc| {
        let speed =
            abs_f32(frame.wheels[d.left].angular_velocity + frame.wheels[d.right].angular_velocity)
                * 0.5;
        let loaded = frame.wheels[d.left].grounded || frame.wheels[d.right].grounded;
        let bias = if loaded {
            1. + (desc.center_bias_ratio - 1.) / (1. + speed * 0.02)
        } else {
            1.
        };
        f64::from(d.torque_share) * f64::from(bias)
    };
    let total: f64 = desc.differentials.iter().map(center).sum();
    for diff in &desc.differentials {
        let left = frame.wheels[diff.left].angular_velocity;
        let right = frame.wheels[diff.right].angular_velocity;
        let share = center(diff) / total;
        let (left_fraction, right_fraction) = match diff.kind {
            DifferentialKind::Locked => {
                weights[diff.left] = share;
                continue;
            }
            DifferentialKind::Open => (0.5, 0.5),
            DifferentialKind::LimitedSlip { max_bias_ratio } => {
                let left = f64::from(abs_f32(left));
                let right = f64::from(abs_f32(right));
                let difference = abs_f64(right - left) / max_f64(1.0, max_f64(left, right));
                let minority =
                    (1.0 - difference) * 0.5 + difference / (1.0 + f64::from(max_bias_ratio));
                let majority = 1.0 - minority;
                if left <= right {
                    (majority, minority)
                } else {
                    (minority, majority)
                }
            }
        };
        weights[diff.left] += share * left_fraction;
        weights[diff.right] += share * right_fraction;
    }
    let drive_scale_total = if let Some(m) = &modulation {
        let mut axis_drive_scale = [1.0f32; MAX_WHEELS];
        for (index, &s) in m.drive_scales.iter().enumerate().take(desc.wheels.len()) {
            let ax = drivetrain.wheel_axes[index];
            axis_drive_scale[ax] = baryx_foundation::math::min_f32(axis_drive_scale[ax], s);
        }
        let mut scale_sum = 0.0f64;
        for (w, &drive_scale) in weights.iter_mut().zip(&axis_drive_scale) {
            *w *= f64::from(drive_scale);
            scale_sum += *w;
        }
        if scale_sum > 0.0 {
            for w in &mut weights {
                *w /= scale_sum;
            }
        } else {
            weights.fill(0.0);
        }
        scale_sum
    } else {
        1.0
    };
    let h = f64::from(dt);
    let scale = 60. / core::f64::consts::TAU;
    let idle = f64::from(engine.idle_rpm);
    let red = f64::from(engine.redline_rpm);
    let previous = f64::from(previous);
    if ratio == 0. {
        let target = idle + f64::from(input.throttle) * (red - idle);
        frame.drivetrain.engine_rpm = (previous + (target - previous) * h / (0.15 + h)) as f32;
    } else {
        // Eliminate all wheel unknowns from the implicit clutch equation.
        // The same modulated torque weights appear on both sides of the power port.
        let inv = 1. / f64::from(engine.inertia);
        let damping = 1. + h * f64::from(engine.angular_damping);
        let torque_scale =
            if transmission.mode == TransmissionMode::Automatic && frame.shift_time > 0. {
                engagement
            } else {
                1.
            };
        let motor_eff = f64::from(motor) * drive_scale_total * f64::from(torque_scale);
        let free = (previous / scale + h * inv * motor_eff) / damping;
        let mut shaft = 0.;
        let mut mobility = inv / damping;
        for (axis, w) in drivetrain.axes.iter().zip(weights) {
            if w > 0. {
                let j = w * f64::from(ratio);
                shaft += j * f64::from(axis.angular_velocity);
                mobility += j * j / f64::from(axis.inertia);
            }
        }
        let k = h * f64::from(engine.clutch_strength) * f64::from(engagement);
        let mut impulse = if total > 0. && drive_scale_total > 0. {
            k * (free - shaft) / (1. + k * mobility)
        } else {
            0.
        };
        // Slip at launch without driving a stopped vehicle from idle alone.
        let available = h * motor_eff + (previous - idle) / scale / inv;
        if impulse > available {
            impulse = available;
        }
        frame.drivetrain.engine_rpm =
            clamp_f64((free - impulse * inv / damping) * scale, idle, red) as f32;
        for (axis, w) in drivetrain.axes.iter_mut().zip(weights) {
            if w > 0. {
                axis.angular_velocity +=
                    (impulse * f64::from(ratio) * w / f64::from(axis.inertia)) as f32;
            }
        }
    }
    for (index, wheel) in desc.wheels.iter().enumerate() {
        let axis = drivetrain.wheel_mut(index);
        if let Some(m) = &modulation {
            axis.limit += (wheel.brake_torque * input.brake * m.brake_scales[index]
                + wheel.handbrake_torque * input.handbrake
                + m.extra_brakes[index])
                * dt;
        } else {
            axis.limit +=
                (wheel.brake_torque * input.brake + wheel.handbrake_torque * input.handbrake) * dt;
        }
        finite(axis.limit.is_finite())?;
    }
    for axis in drivetrain.axes.iter_mut().filter(|axis| axis.inertia > 0.0) {
        axis.solve_brake()?;
    }
    for (index, wheel) in frame.wheels[..desc.wheels.len()].iter_mut().enumerate() {
        wheel.angular_velocity = drivetrain.wheel(index).angular_velocity;
    }
    Ok(())
}

fn gear_ratio(desc: &VehicleDesc3d, gear: Gear) -> f32 {
    let t = &desc.transmission;
    let ratio = match gear {
        Gear::Neutral => 0.0,
        Gear::Reverse => -t.reverse_ratio,
        Gear::Forward(number) => t.forward_ratios[usize::from(number) - 1],
    };
    ratio * t.final_drive
}

fn shaft_rpm(carrier: f32, ratio: f32) -> f32 {
    (carrier * ratio) * (60.0 / core::f32::consts::TAU)
}

fn total_share(desc: &VehicleDesc3d) -> f32 {
    desc.differentials
        .iter()
        .map(|diff| diff.torque_share)
        .sum()
}

fn carrier_speed(desc: &VehicleDesc3d, frame: &DriveFrame) -> f32 {
    let total = total_share(desc);
    desc.differentials
        .iter()
        .map(|diff| {
            let left = frame.wheels[diff.left].angular_velocity;
            let right = frame.wheels[diff.right].angular_velocity;
            (0.5 * left + 0.5 * right) * (diff.torque_share / total)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::{DifferentialDesc, TorquePoint, WheelDesc3d};
    use baryx_3d::Vec3;

    fn driven_axle() -> VehicleDesc3d {
        let mut wheel = WheelDesc3d::new(Vec3::ZERO);
        wheel.inertia = 1.0;
        let mut desc = VehicleDesc3d::new(vec![wheel; 2]);
        desc.differentials.push(DifferentialDesc {
            left: 0,
            right: 1,
            kind: DifferentialKind::Open,
            torque_share: 1.0,
        });
        desc.transmission.final_drive = 1.0;
        desc.transmission.forward_ratios = vec![4.0, 1.0];
        desc
    }

    #[test]
    fn automatic_shifts_cannot_reverse_at_constant_carrier_speed() {
        let desc = driven_axle();
        desc.validate().unwrap();
        for (initial_gear, rpm, expected) in [
            (1, 1500.0, 1),
            (2, 1500.0, 2),
            (1, 2400.0, 2),
            (2, 500.0, 1),
        ] {
            let mut frame = DriveFrame::new(desc.engine.idle_rpm);
            let mut drivetrain = Drivetrain::new(&desc);
            frame.drivetrain.gear = Gear::Forward(initial_gear);
            let speed = rpm * (core::f32::consts::TAU / 60.0);
            for wheel in &mut frame.wheels[..2] {
                wheel.grounded = true;
                wheel.angular_velocity = speed;
            }
            for _ in 0..120 {
                for w in &mut frame.wheels[..2] {
                    w.angular_velocity = speed;
                }
                advance(
                    &desc,
                    &mut frame,
                    VehicleInput::default(),
                    1.0 / 60.0,
                    &mut drivetrain,
                )
                .unwrap();
                assert_eq!(
                    frame.drivetrain.gear,
                    Gear::Forward(expected),
                    "initial gear={initial_gear}, carrier rpm={rpm}"
                );
                assert_eq!(
                    frame.wheels[0].angular_velocity,
                    frame.wheels[1].angular_velocity
                );
            }
        }
    }

    #[test]
    fn huge_limited_slip_bias_preserves_minority_torque_and_axle_symmetry() {
        let mut desc = driven_axle();
        for w in &mut desc.wheels {
            w.angular_damping = 0.;
        }
        desc.engine.angular_damping = 0.;
        desc.engine.clutch_strength = 64.;
        let bias = 1.0e8;
        desc.differentials[0].kind = DifferentialKind::LimitedSlip {
            max_bias_ratio: bias,
        };
        desc.transmission.mode = TransmissionMode::Manual;
        desc.engine.torque_curve = vec![
            TorquePoint {
                rpm: desc.engine.idle_rpm,
                torque: 256.0,
            },
            TorquePoint {
                rpm: desc.engine.redline_rpm,
                torque: 256.0,
            },
        ];
        desc.validate().unwrap();
        let run = |slow: usize, fast: usize| {
            let mut frame = DriveFrame::new(desc.engine.idle_rpm);
            frame.drivetrain.gear = Gear::Forward(2);
            frame.wheels[fast].angular_velocity = 2.0;
            let mut drivetrain = Drivetrain::new(&desc);
            advance(
                &desc,
                &mut frame,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                0.25,
                &mut drivetrain,
            )
            .unwrap();
            let minority = 1.0 / (1.0 + f64::from(bias));
            let expected = [
                (64.0 * (1.0 - minority)) as f32,
                (2.0 + 64.0 * minority) as f32,
            ];
            let result = [
                frame.wheels[slow].angular_velocity,
                frame.wheels[fast].angular_velocity,
            ];
            assert!(result[1] > 2.0);
            assert_eq!(result, expected);
            result
        };
        assert_eq!(run(0, 1), run(1, 0));
    }

    #[test]
    fn advance_modulated_zero_drive_scale_disconnects_wheel_from_clutch_backdrive() {
        let mut desc = driven_axle();
        for w in &mut desc.wheels {
            w.angular_damping = 0.0;
        }
        desc.engine.angular_damping = 0.0;
        desc.engine.clutch_strength = 40.0;
        desc.transmission.mode = TransmissionMode::Manual;
        desc.validate().unwrap();

        let dt = 1.0 / 60.0;
        // 1. Both wheels disconnected (`drive_scales = [0.0, 0.0]`): fast-spinning wheel 0
        //    must neither back-drive the engine nor be braked by the clutch.
        let mut frame = DriveFrame::new(desc.engine.idle_rpm);
        frame.drivetrain.gear = Gear::Forward(1);
        frame.wheels[0].angular_velocity = 50.0;
        frame.wheels[1].angular_velocity = 0.0;
        let mut drive = Drivetrain::new(&desc);
        advance_modulated(
            &desc,
            &mut frame,
            VehicleInput::default(),
            dt,
            &mut drive,
            DrivetrainModulation {
                drive_scales: &[0.0, 0.0],
                brake_scales: &[1.0, 1.0],
                extra_brakes: &[0.0, 0.0],
            },
        )
        .unwrap();
        assert_eq!(frame.wheels[0].angular_velocity, 50.0);
        assert_eq!(frame.wheels[1].angular_velocity, 0.0);
        assert_eq!(frame.drivetrain.engine_rpm, desc.engine.idle_rpm);

        // 2. Single wheel disconnected (`drive_scales = [0.0, 1.0]`): wheel 0 (50 rad/s) is
        //    completely decoupled from shaft speed, mobility, engine RPM, and impulse, while
        //    wheel 1 (0 rad/s) and the engine share one passive bidirectional clutch port.
        let mut frame_one = DriveFrame::new(desc.engine.idle_rpm);
        frame_one.drivetrain.gear = Gear::Forward(1);
        frame_one.drivetrain.engine_rpm = 3000.0;
        frame_one.wheels[0].angular_velocity = 50.0;
        frame_one.wheels[1].angular_velocity = 0.0;
        let mut drive_one = Drivetrain::new(&desc);
        let ke_before = 0.5
            * f64::from(desc.engine.inertia)
            * (f64::from(frame_one.drivetrain.engine_rpm) * core::f64::consts::TAU / 60.0).powi(2);
        advance_modulated(
            &desc,
            &mut frame_one,
            VehicleInput::default(),
            dt,
            &mut drive_one,
            DrivetrainModulation {
                drive_scales: &[0.0, 1.0],
                brake_scales: &[1.0, 1.0],
                extra_brakes: &[0.0, 0.0],
            },
        )
        .unwrap();
        assert_eq!(frame_one.wheels[0].angular_velocity, 50.0);
        assert!(frame_one.wheels[1].angular_velocity > 0.0);
        assert!(frame_one.drivetrain.engine_rpm < 3000.0);
        let ke_after = 0.5
            * f64::from(desc.engine.inertia)
            * (f64::from(frame_one.drivetrain.engine_rpm) * core::f64::consts::TAU / 60.0).powi(2)
            + 0.5
                * f64::from(desc.wheels[1].inertia)
                * f64::from(frame_one.wheels[1].angular_velocity).powi(2);
        assert!(
            ke_after <= ke_before + 1.0e-5,
            "passive modulated clutch port injected energy: {ke_before} -> {ke_after}"
        );
    }
}
