use crate::{Result, VehicleInput, finite, mobility::Mobility, require};
use baryx_foundation::math::{Quat, Vec3, clamp_f32, max_zero_f32};

/// Optional airborne torque limits around chassis-local axes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AirControl3d {
    /// Maximum X torque in N m.
    pub pitch_torque: f32,
    /// Maximum Z torque in N m.
    pub roll_torque: f32,
    /// Maximum Y torque in N m.
    pub yaw_torque: f32,
    /// Speed ceiling for assist acceleration in radians per second.
    pub max_angular_speed: f32,
    /// Enable only when no wheels carry a load.
    pub enabled: bool,
}
impl AirControl3d {
    pub(crate) fn values(self) -> [f32; 4] {
        [
            self.pitch_torque,
            self.roll_torque,
            self.yaw_torque,
            self.max_angular_speed,
        ]
    }
    pub(crate) fn validate(self) -> Result {
        finite(self.values().into_iter().all(f32::is_finite))?;
        require(
            self.values().into_iter().all(|x| x >= 0.)
                && (!self.enabled || self.max_angular_speed > 0.),
        )
    }
    pub(crate) fn torque(
        self,
        input: VehicleInput,
        q: Quat,
        mass: Mobility,
        omega: Vec3,
        dt: f32,
    ) -> Result<Vec3> {
        let axis = |x| clamp_f32(x, -1., 1.);
        let torque = q.rotate(Vec3::new(
            axis(input.air_pitch) * self.pitch_torque,
            axis(input.air_yaw) * self.yaw_torque,
            axis(input.air_roll) * self.roll_torque,
        ));
        let delta = mass.angular.mul_vec3(torque) * dt;
        let speed = omega.length();
        let amount = delta.length();
        finite(amount.is_finite() && speed.is_finite() && torque.is_finite())?;
        if amount == 0. {
            return Ok(Vec3::ZERO);
        }
        // Leave externally acquired spin intact. Permit braking at the limit.
        let budget = if omega.dot(delta) < 0. && (omega + delta).length() <= speed {
            return Ok(torque);
        } else {
            max_zero_f32(self.max_angular_speed - speed)
        };
        Ok(torque * (budget / (budget + amount)))
    }
}
