use baryx_3d::WorldPos3;
use baryx_foundation::math::{
    abs_f32, abs_f64, clamp_f32, clamp_f64, max_f32, max_f64, max_zero_f32,
};

use crate::{
    DifferentialKind, Gear, Result, TransmissionMode, VehicleDesc3d, VehicleInput,
    desc::MAX_WHEELS, finite, require, state::Frame,
};

#[derive(Clone, Copy, Default)]
pub(crate) struct WheelSpin {
    pub inertia: f32,
    pub angular_velocity: f32,
    limit: f32,
    impulse: f32,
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
pub(crate) struct Drivetrain {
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
        Self { wheel_axes, axes }
    }

    // All roadwheels of a bank act on the same spin row, even at partial support.
    pub fn tracks(desc: &VehicleDesc3d, per_side: usize) -> Result<Self> {
        let mut drive = Self::new(desc);
        drive.axes.fill(WheelSpin::default());
        for (index, wheel) in desc.wheels.iter().enumerate() {
            let start = index / per_side * per_side;
            drive.wheel_axes[index] = start;
            drive.axes[start].inertia += wheel.inertia;
            finite(drive.axes[start].inertia.is_finite())?;
        }
        Ok(drive)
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

pub(crate) fn advance<P: WorldPos3>(
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
    input: VehicleInput,
    dt: f32,
    drivetrain: &mut Drivetrain,
) -> Result {
    let engine = &desc.engine;
    let transmission = &desc.transmission;
    let mut gear = frame.drivetrain.gear;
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
        let next = if rpm >= transmission.upshift_rpm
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
    frame.drivetrain.gear = gear;
    finite(rpm.is_finite())?;

    // A slipping launch clutch permits idle torque when the wheels are stopped.
    // Neutral free-revs the engine and transmits no torque to the wheels.
    let rpm = if ratio == 0.0 {
        let idle = f64::from(engine.idle_rpm);
        let unloaded = idle + f64::from(input.throttle) * (f64::from(engine.redline_rpm) - idle);
        let previous = f64::from(frame.drivetrain.engine_rpm);
        let dt = f64::from(dt);
        (previous + (unloaded - previous) * (dt / (0.15 + dt))) as f32
    } else {
        max_f32(engine.idle_rpm, rpm)
    };
    finite(rpm.is_finite())?;
    require(rpm > 0.0)?;
    frame.drivetrain.engine_rpm = rpm;
    let torque = if rpm >= engine.redline_rpm {
        0.0
    } else {
        let curve = &engine.torque_curve;
        let upper = curve.partition_point(|point| point.rpm <= rpm);
        let a = curve[upper.saturating_sub(1)];
        let b = curve[upper];
        let fraction = (rpm - a.rpm) / (b.rpm - a.rpm);
        (a.torque + (b.torque - a.torque) * fraction) * input.throttle * ratio
    };
    // Rebuild per-tick impulses and spin from the restored wheel state.
    for (axis, wheel) in drivetrain.axes.iter_mut().zip(&frame.wheels) {
        axis.angular_velocity = wheel.angular_velocity;
        axis.impulse = 0.0;
        axis.limit = 0.0;
    }
    let total_share = total_share(desc);
    for diff in &desc.differentials {
        let left = frame.wheels[diff.left].angular_velocity;
        let right = frame.wheels[diff.right].angular_velocity;
        let drive = torque * (diff.torque_share / total_share) * dt;
        let (left_fraction, right_fraction) = match diff.kind {
            DifferentialKind::Locked => {
                let axis = drivetrain.wheel_mut(diff.left);
                axis.angular_velocity += drive * (1.0 / axis.inertia);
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
        let left = drivetrain.wheel_mut(diff.left);
        left.angular_velocity +=
            (f64::from(drive) * left_fraction / f64::from(left.inertia)) as f32;
        let right = drivetrain.wheel_mut(diff.right);
        right.angular_velocity +=
            (f64::from(drive) * right_fraction / f64::from(right.inertia)) as f32;
    }
    for (index, wheel) in desc.wheels.iter().enumerate() {
        let axis = drivetrain.wheel_mut(index);
        axis.limit +=
            (wheel.brake_torque * input.brake + wheel.handbrake_torque * input.handbrake) * dt;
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

pub(crate) fn refresh_rpm<P>(desc: &VehicleDesc3d, frame: &mut Frame<P>) -> Result {
    let ratio = gear_ratio(desc, frame.drivetrain.gear);
    if ratio != 0.0 {
        let rpm = shaft_rpm(carrier_speed(desc, frame), ratio);
        finite(rpm.is_finite())?;
        frame.drivetrain.engine_rpm = max_f32(desc.engine.idle_rpm, rpm);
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
    abs_f32(carrier * ratio) * (60.0 / core::f32::consts::TAU)
}

fn total_share(desc: &VehicleDesc3d) -> f32 {
    desc.differentials
        .iter()
        .map(|diff| diff.torque_share)
        .sum()
}

fn carrier_speed<P>(desc: &VehicleDesc3d, frame: &Frame<P>) -> f32 {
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

    use baryx_3d::Vec3;

    use super::*;
    use crate::{DifferentialDesc, TorquePoint, WheelDesc3d};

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
            let mut frame = Frame::<Vec3>::new(desc.engine.idle_rpm);
            let mut drivetrain = Drivetrain::new(&desc);
            frame.drivetrain.gear = Gear::Forward(initial_gear);
            let speed = rpm * (core::f32::consts::TAU / 60.0);
            for wheel in &mut frame.wheels[..2] {
                wheel.angular_velocity = speed;
            }
            for _ in 0..120 {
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
                assert_eq!(frame.wheels[0].angular_velocity, speed);
                assert_eq!(frame.wheels[1].angular_velocity, speed);
            }
        }
    }

    #[test]
    fn huge_limited_slip_bias_preserves_minority_torque_and_axle_symmetry() {
        let mut desc = driven_axle();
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
            let mut frame = Frame::<Vec3>::new(desc.engine.idle_rpm);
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
}
