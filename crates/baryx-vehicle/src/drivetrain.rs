use baryx_3d::WorldPos3;
use baryx_foundation::math::{abs_f32, clamp_f32, max_f32, max_zero_f32};

use crate::{
    DifferentialKind, Gear, Result, TransmissionMode, VehicleDesc3d, VehicleInput,
    desc::MAX_WHEELS, finite, state::Frame,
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

    pub fn spin_after(&self, tire_delta: f32) -> f32 {
        let stop = self.stop_impulse(tire_delta);
        let next = clamp_f32(stop, -self.limit, self.limit);
        (next - stop) * (1.0 / self.inertia)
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
            gear = Gear::Forward(next);
            ratio = gear_ratio(desc, gear);
            rpm = shaft_rpm(carrier, ratio);
            frame.shift_time = transmission.shift_interval;
        }
    }
    frame.drivetrain.gear = gear;
    finite(rpm.is_finite())?;

    // A slipping launch clutch permits idle torque when the wheels are stopped.
    // Neutral free-revs the engine and transmits no torque to the wheels.
    let rpm = if ratio == 0.0 {
        let unloaded = engine.idle_rpm + input.throttle * (engine.redline_rpm - engine.idle_rpm);
        frame.drivetrain.engine_rpm + (unloaded - frame.drivetrain.engine_rpm) * (dt / (0.15 + dt))
    } else {
        max_f32(engine.idle_rpm, rpm)
    };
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
        let left_fraction = match diff.kind {
            DifferentialKind::Locked => {
                let axis = drivetrain.wheel_mut(diff.left);
                axis.angular_velocity += drive * (1.0 / axis.inertia);
                continue;
            }
            DifferentialKind::Open => 0.5,
            DifferentialKind::LimitedSlip { max_bias_ratio } => {
                let left = abs_f32(left);
                let right = abs_f32(right);
                let speed_difference = (right - left) / max_f32(1.0, max_f32(left, right));
                let bias = (max_bias_ratio - 1.0) / (max_bias_ratio + 1.0);
                0.5 + 0.5 * bias * speed_difference
            }
        };
        let left = drivetrain.wheel_mut(diff.left);
        left.angular_velocity += drive * left_fraction * (1.0 / left.inertia);
        let right = drivetrain.wheel_mut(diff.right);
        right.angular_velocity += drive * (1.0 - left_fraction) * (1.0 / right.inertia);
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
